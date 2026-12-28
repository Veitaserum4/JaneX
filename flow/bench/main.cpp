// SPDX-License-Identifier: BSD-3-Clause
// Headless benchmark and still renderer for Flow: fixed scenes, a fixed time
// step and per-pass GPU times, so that a change to the solver can be measured
// and looked at without a game.
//
//   nvflowbench <scene> [key=value ...]
//     scene     explosion | fire | plume | sprites (a game's explosion: many small sources; sprites=N, bursts=N)
//               | <file>.emitters (what OpenRemix recorded of a game with REMIX_FLOW_PROFILE=1; from=step, floor=cm)
//   keys (defaults in Options below)
//     frames, cell (cm), blocks, skip (frames left out of the averages)
//     shots=30,90   frames rendered to <out>_<frame>.ppm
//     out, size     the stills' path and width
//     passes=1      GPU time by pass
//     dump=30,90    those frames' smoke and temperature to <out>_<frame>.vol (bench/compare.py)
//   and any solver setting listed in Options::set.
#include "NvFlowExt.h"
#include "NvFlowBrickVolume.h"
#define PNANOVDB_C
#include "PNanoVDB.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace
{
    void logPrint(NvFlowLogLevel level, const char* format, ...)
    {
        if (level == eNvFlowLogLevel_info)
        {
            return;
        }
        va_list args;
        va_start(args, format);
        fprintf(stderr, "flow: ");
        vfprintf(stderr, format, args);
        fprintf(stderr, "\n");
        va_end(args);
    }

    struct Options
    {
        std::string scene = "fire", out = "flow";
        std::vector<int> shots, dumps;
        int frames = 240, skip = 30, size = 640, passes = 0;
        std::map<std::string, float> values;
        std::vector<std::vector<NvFlowEmitterSphereParams>> replay;

        float get(const char* key, float fallback) const
        {
            auto it = values.find(key);
            return it != values.end() ? it->second : fallback;
        }
    };

    struct Profile
    {
        std::map<std::string, double> gpu;
        std::vector<double> frames;
    };

    void reportEntries(void* userdata, NvFlowUint64 captureID, NvFlowUint numEntries, NvFlowProfilerEntry* entries)
    {
        auto profile = (Profile*)userdata;
        double total = 0.0;
        for (NvFlowUint i = 0u; i < numEntries; i++)
        {
            total += entries[i].gpuDeltaTime;
            profile->gpu[entries[i].label] += entries[i].gpuDeltaTime;
        }
        profile->frames.push_back(total);
    }

    // The exported grids as one dense box: enough for a still.
    struct Volume
    {
        int lo[3] = {}, n[3] = {};
        float cell = 1.f, origin[3] = {};
        std::vector<float> smoke, temperature, sun; // sun: only with bricks
        double visible = 1.0;                       // share of the box's cells in bricks

        size_t index(int x, int y, int z) const { return (size_t(z) * n[1] + y) * n[0] + x; }
    };

    template <class F>
    void forLeaves(const NvFlowUint8* data, NvFlowUint64 size, F f)
    {
        pnanovdb_buf_t buf = pnanovdb_make_buf((uint32_t*)data, size / 4u);
        pnanovdb_grid_handle_t grid = {pnanovdb_address_null()};
        pnanovdb_tree_handle_t tree = pnanovdb_grid_get_tree(buf, grid);
        uint32_t type = pnanovdb_grid_get_grid_type(buf, grid);
        uint32_t count = pnanovdb_tree_get_node_count_leaf(buf, tree);
        uint64_t first = pnanovdb_tree_get_node_offset_leaf(buf, tree);
        for (uint32_t i = 0u; i < count; i++)
        {
            pnanovdb_leaf_handle_t leaf = {
                pnanovdb_address_offset64(tree.address, first + uint64_t(i) * PNANOVDB_GRID_TYPE_GET(type, leaf_size))};
            pnanovdb_coord_t o = pnanovdb_leaf_get_bbox_min(buf, leaf);
            f(buf, type, leaf, o.x & ~7, o.y & ~7, o.z & ~7);
        }
    }

    Volume readVolume(const NvFlowGridRenderDataNanoVdbReadback& r)
    {
        Volume v;
        int lo[3] = {INT32_MAX, INT32_MAX, INT32_MAX}, hi[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
        forLeaves(r.smokeNanoVdbReadback, r.smokeNanoVdbReadbackSize,
                  [&](pnanovdb_buf_t, uint32_t, pnanovdb_leaf_handle_t, int x, int y, int z) {
                      int o[3] = {x, y, z};
                      for (int a = 0; a < 3; a++)
                      {
                          lo[a] = std::min(lo[a], o[a]);
                          hi[a] = std::max(hi[a], o[a] + 8);
                      }
                  });
        if (lo[0] > hi[0])
        {
            return v;
        }
        for (int a = 0; a < 3; a++)
        {
            v.lo[a] = lo[a];
            v.n[a] = hi[a] - lo[a];
        }
        size_t cells = size_t(v.n[0]) * v.n[1] * v.n[2];
        v.smoke.assign(cells, 0.f);
        v.temperature.assign(cells, 0.f);
        auto fill = [&](const NvFlowUint8* data, NvFlowUint64 size, std::vector<float>& out) {
            forLeaves(data, size, [&](pnanovdb_buf_t buf, uint32_t type, pnanovdb_leaf_handle_t leaf, int x, int y, int z) {
                if (x < lo[0] || y < lo[1] || z < lo[2] || x >= hi[0] || y >= hi[1] || z >= hi[2])
                {
                    return;
                }
                for (int i = 0; i < 512; i++)
                {
                    pnanovdb_address_t a = pnanovdb_leaf_get_table_address(type, buf, leaf, i);
                    out[v.index(x - lo[0] + (i >> 6), y - lo[1] + ((i >> 3) & 7), z - lo[2] + (i & 7))] =
                        type == PNANOVDB_GRID_TYPE_FLOAT ? pnanovdb_read_float(buf, a) : pnanovdb_read_half(buf, a);
                }
            });
        };
        fill(r.smokeNanoVdbReadback, r.smokeNanoVdbReadbackSize, v.smoke);
        fill(r.temperatureNanoVdbReadback, r.temperatureNanoVdbReadbackSize, v.temperature);
        pnanovdb_buf_t buf = pnanovdb_make_buf((uint32_t*)r.smokeNanoVdbReadback, r.smokeNanoVdbReadbackSize / 4u);
        pnanovdb_grid_handle_t grid = {pnanovdb_address_null()};
        pnanovdb_vec3_t zero = {0, 0, 0}, one = {1, 1, 1};
        pnanovdb_map_handle_t map = pnanovdb_grid_get_map(buf, grid);
        pnanovdb_vec3_t a = pnanovdb_map_apply(buf, map, &zero), b = pnanovdb_map_apply(buf, map, &one);
        v.cell = b.x - a.x;
        v.origin[0] = a.x + (lo[0] - .5f) * v.cell;
        v.origin[1] = a.y + (lo[1] - .5f) * v.cell;
        v.origin[2] = a.z + (lo[2] - .5f) * v.cell;
        return v;
    }

    Volume readBricks(const NvFlowGridRenderDataBrickReadback& r, float cell)
    {
        Volume v;
        int complete = 0;
        const uint32_t count = NvFlowBricks_count(r.data, r.count, &complete);
        if (!complete)
        {
            fprintf(stderr, "bricks left out of the readback\n");
        }
        int lo[3] = {INT32_MAX, INT32_MAX, INT32_MAX}, hi[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
        for (uint32_t i = 0u; i < count; i++)
        {
            const NvFlowBrick b = NvFlowBricks_get(r.data, i);
            const int o[3] = {b.x * 8, b.y * 8, b.z * 8};
            for (int a = 0; a < 3; a++)
            {
                lo[a] = std::min(lo[a], o[a]);
                hi[a] = std::max(hi[a], o[a] + 8);
            }
        }
        if (!count)
        {
            return v;
        }
        for (int a = 0; a < 3; a++)
        {
            v.lo[a] = lo[a];
            v.n[a] = hi[a] - lo[a];
            v.origin[a] = lo[a] * cell;
        }
        v.cell = cell;
        const size_t cells = size_t(v.n[0]) * v.n[1] * v.n[2];
        v.visible = double(count) * 512 / cells;
        v.smoke.assign(cells, 0.f);
        v.temperature.assign(cells, 0.f);
        v.sun.assign(cells, 1.f);
        for (uint32_t i = 0u; i < count; i++)
        {
            const NvFlowBrick b = NvFlowBricks_get(r.data, i);
            for (int n = 0; n < 512; n++)
            {
                const NvFlowBrickCell c = NvFlowBrick_unpack(b.cells[n], b.maxSmoke, b.maxTemperature);
                const size_t at = v.index(b.x * 8 - lo[0] + (n & 7), b.y * 8 - lo[1] + ((n >> 3) & 7), b.z * 8 - lo[2] + (n >> 6));
                v.smoke[at] = c.smoke;
                v.temperature[at] = c.temperature;
                v.sun[at] = c.sun;
            }
        }
        return v;
    }

    // Mean gradient per unit of mean value, in 1/m: how sharply the field is
    // drawn, whatever its cell size and total.
    double definition(const Volume& v, const std::vector<float>& f)
    {
        double gradient = 0.0, sum = 0.0;
        for (int z = 1; z + 1 < v.n[2]; z++)
            for (int y = 1; y + 1 < v.n[1]; y++)
                for (int x = 1; x + 1 < v.n[0]; x++)
                {
                    float gx = f[v.index(x + 1, y, z)] - f[v.index(x - 1, y, z)];
                    float gy = f[v.index(x, y + 1, z)] - f[v.index(x, y - 1, z)];
                    float gz = f[v.index(x, y, z + 1)] - f[v.index(x, y, z - 1)];
                    gradient += sqrt(gx * gx + gy * gy + gz * gz) * .5;
                    sum += f[v.index(x, y, z)];
                }
        return sum > 0.0 ? gradient / sum / (v.cell * .01) : 0.0;
    }

    // Emission and absorption along parallel rays, lit from above: a still to
    // compare solvers by, not a renderer. cubic: B-spline reconstruction.
    void render(const Volume& v, const Options& o, const char* path)
    {
        const int size = o.size;
        const bool cubic = o.get("cubic", 0.f) != 0.f;
        const float view = o.get("view", o.scene == "fire" ? 150.f : 700.f);
        const float sigma = o.get("sigma", o.scene == "fire" ? .6f : .92f) * .01f;
        const float glow = o.get("glow", 1.f), scaleT = o.get("scaleT", 1.f), power = o.get("contrast", 1.f);
        std::vector<unsigned char> image(size_t(size) * size * 3);
        if (v.smoke.empty())
        {
            return;
        }
        std::vector<float> shade = v.sun;
        shade.resize(v.smoke.size());
        for (int y = 0; v.sun.empty() && y < v.n[1]; y++)
            for (int x = 0; x < v.n[0]; x++)
            {
                float depth = 0.f;
                for (int z = v.n[2] - 1; z >= 0; z--)
                {
                    depth += v.smoke[v.index(x, y, z)] * sigma * v.cell;
                    shade[v.index(x, y, z)] = expf(-depth);
                }
            }
        auto sample = [&](const std::vector<float>& f, const float p[3]) {
            int base[3];
            float w[3][4];
            int first = cubic ? -1 : 0, taps = cubic ? 4 : 2;
            for (int a = 0; a < 3; a++)
            {
                float q = (p[a] - v.origin[a]) / v.cell - .5f;
                base[a] = int(floorf(q));
                float t = q - base[a];
                if (cubic)
                {
                    w[a][0] = (1 - t) * (1 - t) * (1 - t) / 6;
                    w[a][1] = (3 * t * t * t - 6 * t * t + 4) / 6;
                    w[a][2] = (-3 * t * t * t + 3 * t * t + 3 * t + 1) / 6;
                    w[a][3] = t * t * t / 6;
                }
                else
                {
                    w[a][0] = 1 - t;
                    w[a][1] = t;
                }
            }
            float sum = 0.f;
            for (int k = 0; k < taps; k++)
                for (int j = 0; j < taps; j++)
                    for (int i = 0; i < taps; i++)
                    {
                        int x = base[0] + i + first, y = base[1] + j + first, z = base[2] + k + first;
                        if (x < 0 || y < 0 || z < 0 || x >= v.n[0] || y >= v.n[1] || z >= v.n[2])
                            continue;
                        sum += f[v.index(x, y, z)] * w[0][i] * w[1][j] * w[2][k];
                    }
            return sum;
        };
        auto rows = [&](int begin, int step) {
            for (int j = begin; j < size; j += step)
                for (int i = 0; i < size; i++)
                {
                    float px = (float(i) + .5f) / size * view - view * .5f, pz = view * .92f - (float(j) + .5f) / size * view;
                    float light[3] = {}, through = 1.f;
                    float dt = v.cell * .5f;
                    for (float y = v.origin[1]; y < v.origin[1] + v.n[1] * v.cell && through > .003f; y += dt)
                    {
                        float p[3] = {px, y, pz};
                        float s = sample(v.smoke, p), t = sample(v.temperature, p);
                        float x = powf(std::max(t * scaleT, 0.f), power);
                        x = std::min(std::max(x - .05f, 0.f), 1.f);
                        float e = glow * 30.f * x * x * x * x * dt * .01f;
                        float alpha = 1.f - expf(-s * sigma * dt);
                        float lit = alpha > 1e-5f ? sample(shade, p) : 0.f;
                        float c[3] = {e * 1.f, e * (.22f + .35f * x), e * (.02f + .16f * x * x)};
                        for (int a = 0; a < 3; a++)
                            light[a] += through * (c[a] + alpha * (.1f + .55f * lit));
                        through *= 1.f - alpha;
                    }
                    float back = .16f;
                    for (int a = 0; a < 3; a++)
                    {
                        float c = light[a] + through * back;
                        c = c * (2.51f * c + .03f) / (c * (2.43f * c + .59f) + .14f);
                        image[(size_t(j) * size + i) * 3 + a] = (unsigned char)(255.f * powf(std::min(c, 1.f), 1 / 2.2f));
                    }
                }
        };
        std::vector<std::thread> threads;
        int count = std::max(1u, std::thread::hardware_concurrency());
        for (int t = 0; t < count; t++)
            threads.emplace_back(rows, t, count);
        for (auto& t : threads)
            t.join();
        if (FILE* f = fopen(path, "wb"))
        {
            fprintf(f, "P6\n%d %d\n255\n", size, size);
            fwrite(image.data(), 1, image.size(), f);
            fclose(f);
        }
    }

    NvFlowEmitterSphereParams sphere(NvFlowUint64 luid, float x, float y, float z, float radius)
    {
        NvFlowEmitterSphereParams p = NvFlowEmitterSphereParams_default;
        p.luid = luid;
        p.velocityIsWorldSpace = NV_FLOW_TRUE;
        p.allocationScale = 1.5f;
        p.position = {x, y, z};
        p.radius = radius;
        p.velocity = {0.f, 0.f, 0.f};
        p.temperature = p.fuel = p.smoke = p.divergence = 0.f;
        p.coupleRateVelocity = p.coupleRateTemperature = p.coupleRateFuel = p.coupleRateSmoke = p.coupleRateDivergence = 0.f;
        return p;
    }

    // The scenes: a grenade on the ground, a camp fire, a tall smoke plume.
    void emitters(const Options& o, float time, float cell, std::vector<NvFlowEmitterSphereParams>& out)
    {
        if (o.scene == "explosion")
        {
            const float radius = 200.f, duration = .15f;
            auto p = sphere(10, 0, 0, radius * .35f, radius * .4f);
            p.enabled = time < duration;
            p.divergence = 6.f * radius / duration * .05f;
            p.coupleRateDivergence = 10;
            p.temperature = 1.1f;
            p.fuel = .8f;
            p.smoke = .3f;
            p.coupleRateVelocity = 4;
            p.coupleRateTemperature = p.coupleRateFuel = 10;
            p.coupleRateSmoke = 4;
            out.push_back(p);
            for (int i = 0; i < 8; i++)
            {
                float a = 6.2831853f * (i + .3f) / 8, c = cosf(a), s = sinf(a), speed = radius / .3f;
                auto r = sphere(11 + i, c * radius * .3f, s * radius * .3f, std::max(cell * 2.5f, radius * .12f),
                                std::max(radius * .16f, cell * 2));
                r.enabled = time < duration * 2;
                r.velocity = {c * speed, s * speed, speed * .08f};
                r.smoke = 1.5f;
                r.coupleRateVelocity = 8;
                r.coupleRateSmoke = 6;
                out.push_back(r);
            }
            auto k = sphere(20, 0, 0, radius * .25f, radius * .22f);
            k.enabled = time < duration * 3;
            k.velocity = {0, 0, radius / .25f};
            k.smoke = 1.2f;
            k.temperature = .35f;
            k.coupleRateVelocity = 6;
            k.coupleRateSmoke = 5;
            k.coupleRateTemperature = 3;
            out.push_back(k);
        }
        else if (o.scene == "fire")
        {
            float wave = .5f + .25f * float(sin(time * 13) + sin(time * 21.7));
            float strength = 1 - .7f * (1 - wave);
            auto p = sphere(10, 0, 0, 12, std::max(o.get("radius", 18.f) * .7f, cell * 1.5f));
            p.temperature = o.get("heat", 1.f) * strength;
            p.fuel = o.get("fuel", 2.f) * strength;
            p.coupleRateTemperature = p.coupleRateFuel = 10;
            out.push_back(p);
        }
        else if (o.scene == "sprites")
        {
            // What a game's explosion hands over each frame: its fire and smoke
            // sprites, each a small source that couples to heat or smoke alone.
            const int bursts = std::max(1, int(o.get("bursts", 1.f))), count = int(o.get("sprites", 160.f)) / bursts;
            for (int b = 0; b < bursts; b++)
            {
                const float since = time - .25f * b;
                if (since < 0.f)
                    continue;
                for (int i = 0; i < count; i++)
                {
                    auto h = [&](int k) {
                        uint32_t x = uint32_t(i * 7 + k + b * 7919) * 2654435769u;
                        x ^= x >> 15;
                        x *= 0x2c1b3c6du;
                        return float((x ^ (x >> 12)) & 0xffff) / 65536.f;
                    };
                    const bool hot = i % 3 == 0;
                    const float life = hot ? .5f : 2.5f;
                    if (since > life)
                        continue;
                    const float a = 6.2831853f * h(0), up = h(1), out_ = 40.f + 160.f * h(2) * (1.f - expf(-4.f * since));
                    auto p = sphere(NvFlowUint64(1000 + b * 1000 + i), 150.f * b + cosf(a) * out_ * (1.f - up * .6f), sinf(a) * out_ * (1.f - up * .6f),
                                    20.f + up * (80.f + 90.f * since), std::max((hot ? 14.f : 20.f) + 25.f * h(3), cell * 1.5f));
                    const float fade = 1.f - since / life;
                    if (hot)
                    {
                        p.temperature = 4.f * fade;
                        p.fuel = 2.4f * fade;
                        p.coupleRateTemperature = p.coupleRateFuel = 8;
                    }
                    else
                    {
                        p.smoke = 4.f * fade * h(4);
                        p.coupleRateSmoke = 5;
                    }
                    out.push_back(p);
                }
            }
        }
        else if (!o.replay.empty())
        {
            static size_t step = 0;
            const size_t at = size_t(o.get("from", 0.f)) + step++;
            if (at < o.replay.size())
                out = o.replay[at];
        }
        else
        {
            auto p = sphere(10, 0, 0, 30, 30);
            p.temperature = .8f;
            p.smoke = 4;
            p.velocity = {0, 0, 150};
            p.coupleRateTemperature = p.coupleRateSmoke = 8;
            p.coupleRateVelocity = 4;
            out.push_back(p);
        }
    }
}

int main(int argc, char** argv)
{
    Options o;
    if (argc > 1)
    {
        o.scene = argv[1];
    }
    if (o.scene.size() > 9 && o.scene.substr(o.scene.size() - 9) == ".emitters")
    {
        if (FILE* f = fopen(o.scene.c_str(), "rb"))
        {
            NvFlowUint head[2];
            while (fread(head, sizeof(head), 1, f) == 1 && head[0] < 100000u)
            {
                std::vector<NvFlowEmitterSphereParams> step(head[0]);
                if (fread(step.data(), sizeof(step[0]), step.size(), f) != step.size())
                    break;
                o.replay.push_back(std::move(step));
            }
            fclose(f);
        }
        printf("%zu steps recorded\n", o.replay.size());
        o.scene = "replay";
    }
    if (o.scene != "replay" && o.scene != "explosion" && o.scene != "fire" && o.scene != "plume" && o.scene != "sprites")
    {
        fprintf(stderr, "usage: nvflowbench explosion|fire|plume|sprites [key=value ...]\n");
        return 1;
    }
    for (int i = 2; i < argc; i++)
    {
        const char* equals = strchr(argv[i], '=');
        if (!equals)
        {
            fprintf(stderr, "not key=value: %s\n", argv[i]);
            return 1;
        }
        std::string key(argv[i], equals - argv[i]), value(equals + 1);
        if (key == "out")
            o.out = value;
        else if (key == "frames")
            o.frames = atoi(value.c_str());
        else if (key == "skip")
            o.skip = atoi(value.c_str());
        else if (key == "size")
            o.size = atoi(value.c_str());
        else if (key == "passes")
            o.passes = atoi(value.c_str());
        else if (key == "shots" || key == "dump")
            for (size_t at = 0; at < value.size();)
            {
                (key == "dump" ? o.dumps : o.shots).push_back(atoi(value.c_str() + at));
                size_t comma = value.find(',', at);
                at = comma == std::string::npos ? value.size() : comma + 1;
            }
        else
            o.values[key] = float(atof(value.c_str()));
    }

    auto device = NvFlowGetDeviceInterface(eNvFlowContextApi_vulkan);
    auto gridInterface = NvFlowGetGridInterface();
    auto manager = device->createDeviceManager(NV_FLOW_FALSE, nullptr, 0u);
    NvFlowPhysicalDeviceDesc physical = {};
    if (!manager || !device->enumerateDevices(manager, 0u, &physical))
    {
        fprintf(stderr, "no Vulkan device\n");
        return 1;
    }
    NvFlowDeviceDesc deviceDesc = {};
    deviceDesc.logPrint = logPrint;
    deviceDesc.computeQueue = o.get("computeQueue", 0.f) != 0.f;
    auto flowDevice = device->createDevice(manager, &deviceDesc);
    if (!flowDevice)
    {
        fprintf(stderr, "no Flow device\n");
        return 1;
    }
    auto queue = device->getDeviceQueue(flowDevice);
    NvFlowContextInterface contextInterface = {};
    NvFlowContextInterface_duplicate(&contextInterface, device->getContextInterface(queue));
    auto context = device->getContext(queue);
    Profile profile;

    const bool fire = o.scene == "fire", explosion = o.scene == "explosion" || o.scene == "sprites" || o.scene == "replay";
    const float cell = o.get("cell", fire ? 2.f : 4.5f);
    NvFlowGridDesc gridDesc = NvFlowGridDesc_default;
    gridDesc.maxLocations = NvFlowUint(o.get("blocks", fire ? 1024.f : 1536.f));
    gridDesc.maxLocationsGrown = NvFlowUint(o.get("grown", 0.f));
    auto grid = gridInterface->createGrid(&contextInterface, context, NvFlowGetOpList(), NvFlowGetExtOpList(), &gridDesc);

    if (o.get("keep", 0.f) > 0.f)
    {
        // Two pools, each with its own.
        gridInterface->setResourceMinLifetime(context, grid, NvFlowUint64(o.get("keep", 0.f)));
        device->setResourceMinLifetime(context, NvFlowUint64(o.get("keep", 0.f)));
    }

    double cpu = 0.0, blocks = 0.0, readback = 0.0;
    int measured = 0;
    NvFlowUint peakBlocks = 0u;
    const float dt = 1.f / 60.f;
    float time = 0.f;
    std::vector<NvFlowEmitterSphereParams> spheres;
    for (int frame = 0; frame <= o.frames; frame++)
    {
        NvFlowGridSimulateLayerParams layer = NvFlowGridSimulateLayerParams_default;
        layer.luid = 1;
        layer.densityCellSize = cell;
        layer.forceClear = frame == 0;
        // OpenRemix's settings (rtx.native.physics.flow.*).
        auto& a = layer.advection;
        a.smoke.fade = o.get("smokeFade", fire ? .6f : .25f);
        a.coolingRate = o.get("coolingRate", fire ? 3.f : explosion ? 20.f : 1.f);
        a.buoyancyPerTemp = o.get("buoyancy", fire ? 13.f : 2.f);
        a.buoyancyPerSmoke = explosion ? -.5f : 0.f;
        layer.summaryAllocate.neighborReach = o.get("reach", 0.f);
        layer.summaryAllocate.smokeThreshold = o.get("keepSmoke", .02f);
        layer.blockMinLifetime = NvFlowUint(o.get("lifetime", 4.f));
        a.buoyancyMaxSmoke = 1.f;
        a.smokePerBurn = o.get("smokePerBurn", fire ? 1.5f : 3.f);
        a.fuelPerBurn = o.get("burnRate", fire ? 1.f : 1.2f);
        a.tempPerBurn = o.get("heatPerBurn", fire ? 2.f : 2.18f);
        a.velocity.damping = o.get("velocityDamping", .25f);
        a.velocity.fade = o.get("velocityFade", 1.f);
        a.velocity.secondOrderBlendFactor = o.get("velocityMac", .5f);
        a.cubicDensity = o.get("cubicDensity", 1.f) != 0.f;
        a.cubicVelocity = o.get("cubicVelocity", 1.f) != 0.f;
        a.cubicSharpness = o.get("cubicSharpness", .5f);
        if (o.get("mac", -1.f) >= 0.f)
            a.smoke.secondOrderBlendFactor = a.temperature.secondOrderBlendFactor = a.fuel.secondOrderBlendFactor =
                a.burn.secondOrderBlendFactor = o.get("mac", .9f);
        a.smoke.damping = o.get("smokeDamping", .3f);
        layer.pressure.enabled = o.get("pressure", 1.f) != 0.f;
        layer.vorticity.enabled = o.get("vorticity", 1.f) != 0.f || o.get("turbulence", 1.f) != 0.f;
        a.gravity = {0.f, 0.f, -100.f};
        layer.vorticity.forceScale = o.get("vorticity", 5.f);
        layer.vorticity.isotropic = o.get("isotropic", 1.f) != 0.f;
        layer.vorticity.gridFilter = o.get("gridFilter", .5f);
        layer.vorticity.turbulenceForce = o.get("turbulence", fire ? 1200.f : 1000.f);
        layer.vorticity.turbulenceSize = o.get("turbulenceSize", fire ? 20.f : 80.f);
        layer.vorticity.turbulenceRate = o.get("turbulenceRate", 1.5f);
        layer.vorticity.turbulenceSmokeMask = o.get("turbulenceSmoke", fire ? .2f : .5f);
        const bool bricks = o.get("bricks", 1.f) != 0.f;
        layer.brickExport.enabled = bricks;
        layer.brickExport.smokeExtinction = o.get("sigma", fire ? .6f : .92f) * .01f;
        layer.brickExport.fuelDarkening = o.get("fuelDarkening", 0.f);
        layer.brickExport.lightSteps = NvFlowUint(o.get("lightSteps", 1.f));
        layer.brickExport.toSun = {.36f, -.48f, .8f};
        layer.nanoVdbExport.enabled = !bricks;
        layer.nanoVdbExport.readbackEnabled = NV_FLOW_TRUE;
        layer.nanoVdbExport.statisticsEnabled = NV_FLOW_FALSE;
        layer.nanoVdbExport.temperatureEnabled = NV_FLOW_TRUE;
        layer.nanoVdbExport.smokeEnabled = NV_FLOW_TRUE;

        spheres.clear();
        emitters(o, time, cell, spheres);
        for (auto& e : spheres)
            e.multisample = o.get("multisample", 1.f) != 0.f;
        for (auto& e : spheres)
            e.allocationScale *= o.get("allocation", 1.f);
        std::vector<NvFlowUint8*> sphereData;
        for (auto& s : spheres)
            sphereData.push_back((NvFlowUint8*)&s);
        NvFlowEmitterBoxParams ground = NvFlowEmitterBoxParams_default;
        ground.luid = 5;
        ground.position = {0.f, 0.f, o.get("floor", 0.f) - 100.f};
        ground.halfSize = {20000.f, 20000.f, 100.f};
        ground.allocationScale = 0.f;
        ground.velocity = {0.f, 0.f, 0.f};
        ground.divergence = 0.f;
        ground.temperature = ground.fuel = ground.smoke = 0.f;
        ground.coupleRateVelocity = ground.coupleRateDivergence = 200.f;
        ground.coupleRateTemperature = ground.coupleRateFuel = ground.coupleRateSmoke = 0.f;
        ground.applyPostPressure = NV_FLOW_TRUE;

        // mesh=<triangles>: bumpy ground and pillars of that many, which stand
        // still; meshStill=0: told as if they might have changed.
        static std::vector<NvFlowFloat3> meshPositions;
        static std::vector<int> meshIndices, meshCounts;
        const int meshSide = int(std::sqrt(o.get("mesh", 0.f) / 2.f));
        if (meshSide > 0 && meshPositions.empty())
        {
            const float extent = o.get("meshExtent", 1600.f);
            for (int y = 0; y <= meshSide; ++y)
                for (int x = 0; x <= meshSide; ++x)
                {
                    const float px = (float(x) / meshSide - .5f) * extent, py = (float(y) / meshSide - .5f) * extent;
                    const bool pillar = (x / 6) % 4 == 1 && (y / 6) % 4 == 1;
                    meshPositions.push_back({px, py, 12.f * std::sin(px * .031f) * std::cos(py * .023f) + (pillar ? 160.f : 0.f)});
                }
            for (int y = 0; y < meshSide; ++y)
                for (int x = 0; x < meshSide; ++x)
                {
                    const int a = y * (meshSide + 1) + x, b = a + 1, c = a + meshSide + 1, d = c + 1;
                    for (int i : {a, b, d, a, d, c})
                        meshIndices.push_back(i);
                    meshCounts.push_back(3), meshCounts.push_back(3);
                }
        }
        const NvFlowUint64 meshVersion = o.get("meshStill", 1.f) != 0.f ? 1u : 0u;
        NvFlowEmitterMeshParams mesh = NvFlowEmitterMeshParams_default;
        mesh.luid = 6;
        mesh.allocateMask = NV_FLOW_FALSE;
        mesh.minDistance = -cell, mesh.maxDistance = cell;
        mesh.velocity = {0.f, 0.f, 0.f};
        mesh.temperature = mesh.fuel = mesh.smoke = mesh.divergence = 0.f;
        mesh.coupleRateVelocity = mesh.coupleRateDivergence = 200.f;
        mesh.coupleRateTemperature = mesh.coupleRateFuel = mesh.coupleRateSmoke = 0.f;
        mesh.applyPostPressure = NV_FLOW_TRUE;
        mesh.meshPositions = meshPositions.data(), mesh.meshPositionCount = meshPositions.size(), mesh.meshPositionVersion = meshVersion;
        mesh.meshFaceVertexIndices = meshIndices.data(), mesh.meshFaceVertexIndexCount = meshIndices.size(), mesh.meshFaceVertexIndexVersion = meshVersion;
        mesh.meshFaceVertexCounts = meshCounts.data(), mesh.meshFaceVertexCountCount = meshCounts.size(), mesh.meshFaceVertexCountVersion = meshVersion;
        NvFlowUint8* meshData[1] = {(NvFlowUint8*)&mesh};

        NvFlowUint8* layerData[1] = {(NvFlowUint8*)&layer};
        NvFlowUint8* boxData[1] = {(NvFlowUint8*)&ground};
        NvFlowUint64 version = NvFlowUint64(frame) + 1u;
        NvFlowDatabaseTypeSnapshot types[4] = {
            {version, &NvFlowGridSimulateLayerParams_NvFlowReflectDataType, layerData, 1u},
            {version, &NvFlowGridEmitterSphereParams_NvFlowReflectDataType, sphereData.data(), sphereData.size()},
            {version, &NvFlowGridEmitterBoxParams_NvFlowReflectDataType, boxData, o.get("ground", 1.f) != 0.f ? 1u : 0u},
            {version, &NvFlowGridEmitterMeshParams_NvFlowReflectDataType, meshData, meshSide > 0 ? 1u : 0u},
        };
        NvFlowGridParamsDescSnapshot snapshot = {};
        snapshot.snapshot.version = version;
        snapshot.snapshot.typeSnapshots = types;
        snapshot.snapshot.typeSnapshotCount = 4u;
        snapshot.absoluteSimTime = double(frame + 1) * dt;
        snapshot.deltaTime = dt;
        snapshot.globalForceClear = frame == 0;
        NvFlowGridParamsDesc params = {&snapshot, 1u};
        if (frame == o.skip)
        {
            device->enableProfiler(context, &profile, reportEntries);
        }

        auto begin = std::chrono::steady_clock::now();
        gridInterface->simulate(context, grid, &params, NV_FLOW_FALSE);
        NvFlowGridRenderData render_ = {};
        gridInterface->getRenderData(context, grid, &render_);
        NvFlowUint64 flushed = 0u;
        device->flush(queue, &flushed, nullptr, nullptr);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        device->waitForFrame(queue, flushed);
        if (o.get("memory", 0.f) != 0.f)
        {
            // Each change of the memory held: when, how much, and what that step cost.
            static NvFlowUint64 held = 0u;
            NvFlowDeviceMemoryStats now = {};
            device->getMemoryStats(flowDevice, &now);
            if (now.deviceMemoryBytes > held + (1u << 20u) || now.deviceMemoryBytes + (1u << 20u) < held)
            {
                printf("step %d: %.0f MB, %u blocks, cpu %.2f ms, with the gpu %.2f ms\n", frame, now.deviceMemoryBytes / 1048576.0,
                       gridInterface->getActiveBlockCount(grid), ms,
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
            }
            held = now.deviceMemoryBytes;
        }
        time += dt;

        NvFlowUint64 bytes = 0u;
        const NvFlowGridRenderDataNanoVdbReadback* newest = nullptr;
        for (NvFlowUint64 i = 0u; i < render_.nanoVdb.readbackCount; i++)
        {
            auto& r = render_.nanoVdb.readbacks[i];
            if (r.smokeNanoVdbReadback && (!newest || r.globalFrameCompleted > newest->globalFrameCompleted))
                newest = &r;
        }
        if (newest)
            bytes = newest->smokeNanoVdbReadbackSize + newest->temperatureNanoVdbReadbackSize;
        const NvFlowGridRenderDataBrickReadback* newestBricks = nullptr;
        if (render_.bricks.readbackCount)
        {
            newestBricks = &render_.bricks.readbacks[render_.bricks.readbackCount - 1u];
            bytes = newestBricks->count * 4u;
        }
        NvFlowUint active = gridInterface->getActiveBlockCount(grid);
        peakBlocks = std::max(peakBlocks, active);
        if (frame >= o.skip)
        {
            cpu += ms;
            blocks += active;
            readback += double(bytes);
            measured++;
        }
        if (newestBricks && std::find(o.dumps.begin(), o.dumps.end(), frame) != o.dumps.end())
        {
            Volume v = readBricks(*newestBricks, cell);
            std::string path = o.out + "_" + std::to_string(frame) + ".vol";
            if (FILE* f = fopen(path.c_str(), "wb"))
            {
                fwrite(v.lo, 4, 3, f);
                fwrite(v.n, 4, 3, f);
                fwrite(v.smoke.data(), 4, v.smoke.size(), f);
                fwrite(v.temperature.data(), 4, v.temperature.size(), f);
                fclose(f);
            }
        }
        if ((newest || newestBricks) && std::find(o.shots.begin(), o.shots.end(), frame) != o.shots.end())
        {
            Volume v = newestBricks ? readBricks(*newestBricks, cell) : readVolume(*newest);
            std::string path = o.out + "_" + std::to_string(frame) + ".ppm";
            render(v, o, path.c_str());
            double smoke = 0.0, heat = 0.0;
            for (float s : v.smoke)
                smoke += s;
            for (float t : v.temperature)
                heat += t;
            double m3 = pow(v.cell * .01, 3);
            printf("%u blocks, ", active);
            printf("frame %d: %dx%dx%d cells, smoke %.3f heat %.3f, definition smoke %.2f heat %.2f /m, %.0f%% of the box\n", frame, v.n[0],
                   v.n[1], v.n[2], smoke * m3, heat * m3, definition(v, v.smoke), definition(v, v.temperature), v.visible * 100);
        }
    }

    device->waitIdle(queue);
    std::sort(profile.frames.begin(), profile.frames.end());
    double sum = 0.0;
    for (double f : profile.frames)
        sum += f;
    const size_t n = profile.frames.size();
    NvFlowDeviceMemoryStats memory = {};
    device->getMemoryStats(flowDevice, &memory);
    printf("%s cell %.2f cm\n", o.scene.c_str(), cell);
    if (n)
        printf("gpu %.3f ms mean, %.3f median, %.3f p95 | cpu %.3f ms | blocks %.0f mean %u peak | readback %.2f MB | "
               "device memory %.0f MB\n",
               sum / n * 1000.0, profile.frames[n / 2] * 1000.0, profile.frames[size_t(n * .95)] * 1000.0, cpu / measured,
               blocks / measured, peakBlocks, readback / measured / 1048576.0, memory.deviceMemoryBytes / 1048576.0);
    if (o.passes && n)
    {
        std::vector<std::pair<double, std::string>> order;
        for (auto& [label, gpu] : profile.gpu)
            order.push_back({gpu / n * 1000.0, label});
        std::sort(order.rbegin(), order.rend());
        for (size_t i = 0; i < order.size() && i < 24; i++)
            printf("  %7.4f ms  %s\n", order[i].first, order[i].second.c_str());
    }
    gridInterface->destroyGrid(context, grid);
    device->waitIdle(queue);
    device->destroyDevice(manager, flowDevice);
    device->destroyDeviceManager(manager);
    return 0;
}
