// SPDX-License-Identifier: BSD-3-Clause

// The density grid as compact 8^3 bricks for a path tracer: one pass finds
// what each brick holds, claims a slot for those with anything to see, lights
// the smoke by itself and packs it, four bytes a cell (NvFlowBrickExportParams.h).

#include "NvFlowShader.hlsli"

#include "NvFlowBrickExportParams.h"

ConstantBuffer<BrickExportCS_GlobalParams> gParams;
StructuredBuffer<BrickExportCS_LayerParams> gLayerParams;

StructuredBuffer<uint> gTable;

Texture3D<float4> densityIn;
SamplerState valueSampler;

RWStructuredBuffer<uint> bricksOut;
RWStructuredBuffer<uint> recordsOut;

// Each brick's light as it was last found: which brick's (2 words), its largest
// smoke then, the light's version, and the 125 and 27 points, a byte each.
RWStructuredBuffer<uint> lightInOut;

groupshared uint sMaxSmoke;
groupshared uint sMaxTemperature;
groupshared float sLight[152];
groupshared float sDepth[358];
groupshared uint sBins[16];
groupshared uint sSmoke;
groupshared uint sSlot;

float hash(int3 p)
{
    uint h = uint(p.x) * 73856093u ^ uint(p.y) * 19349663u ^ uint(p.z) * 83492791u;
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    return float(h & 0xFFFFu) * (1.f / 65536.f);
}

// Smoke times cells along a ray from p: steps that lengthen by `growth`.
float opticalDepth(float3 p, float3 direction, float jitter, uint steps, float begin, float first, float growth, float most, int layerAndLevel, inout NvFlowGlobalAccessor accessor)
{
    float depth = 0.f;
    float t = begin;
    float dt = first;
    for (uint i = 0u; i < steps; i++)
    {
        float3 q = p + direction * (t + dt * jitter);
        float4 value = NvFlowGlobalAccessorReadLinear4f(densityIn, valueSampler, gTable, gParams.table, q, layerAndLevel, accessor);
        depth += max(value.w, 0.f) * dt;
        if (depth > most) // (dark: how dark does not show)
        {
            break;
        }
        t += dt;
        dt *= growth;
    }
    return depth;
}

uint packUnorm(float value, uint bits, float dither)
{
    float top = float((1u << bits) - 1u);
    return uint(clamp(value, 0.f, 1.f) * top + dither);
}

[numthreads(512, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID)
{
    uint threadIdx1D = dispatchThreadID.x;
    uint subBlockIdx1D = dispatchThreadID.y;
    uint blockIdx = groupID.z + gParams.blockIdxOffset;

    if (threadIdx1D == 0u)
    {
        sMaxSmoke = 0u;
        sMaxTemperature = 0u;
        sSlot = ~0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (blockIdx == 0u && subBlockIdx1D == 0u && threadIdx1D == 0u)
    {
        recordsOut[1] = gParams.maxBricks;
        recordsOut[2] = gParams.targetId;
    }

    int3 subBlockIdx = int3(
        int(subBlockIdx1D & gParams.subGridDimLessOne.x),
        int((subBlockIdx1D >> gParams.subGridDimBits.x) & gParams.subGridDimLessOne.y),
        int((subBlockIdx1D >> (gParams.subGridDimBits.x + gParams.subGridDimBits.y)) & gParams.subGridDimLessOne.z)
    );
    int3 threadIdx = (subBlockIdx << 3) + int3(int(threadIdx1D & 7u), int((threadIdx1D >> 3u) & 7u), int((threadIdx1D >> 6u) & 7u));

    uint layerParamIdx = NvFlowGetLayerParamIdx(gTable, gParams.table, blockIdx);
    BrickExportCS_LayerParams layerParams = gLayerParams[layerParamIdx];

    int4 location;
    NvFlowBlockIdxToLocation(gTable, gParams.table, blockIdx, location);

    // can ignore .w, since this block will always be valid
    int3 readIdx = NvFlowSingleVirtualToReal(gTable, gParams.table, blockIdx, threadIdx).xyz;

    float4 density = densityIn[readIdx];
    // gas that has yet to burn does not glow: the flame is the sheet around it
    float temperature = max(density.x, 0.f) * exp(-layerParams.fuelDarkening * max(density.y, 0.f));
    float smoke = max(density.w, 0.f);
    if (layerParams.fuelDarkening < 0.f)
    {
        // not a fire: fuel marks the smoke, and its share is told in place of heat
        temperature = smoke > 0.001f ? clamp(max(density.y, 0.f) / smoke, 0.f, 1.f) : 0.f;
    }

    // positive floats order as their bits
    InterlockedMax(sMaxSmoke, asuint(smoke));
    InterlockedMax(sMaxTemperature, asuint(temperature));
    GroupMemoryBarrierWithGroupSync();

    float maxSmoke = asfloat(sMaxSmoke);
    float maxTemperature = asfloat(sMaxTemperature);
    if (threadIdx1D == 0u)
    {
        if (layerParams.enabled != 0u && blockIdx < gParams.table.numLocations &&
            (maxSmoke > layerParams.smokeThreshold || maxTemperature > layerParams.temperatureThreshold))
        {
            uint slot;
            InterlockedAdd(recordsOut[0], 1u, slot);
            uint before;
            InterlockedAdd(bricksOut[0], 1u, before);
            sSlot = slot;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint slot = sSlot;
    if (slot >= gParams.maxBricks)
    {
        return;
    }

    // what the temperatures glow as: the hottest, and each cell's share of it
    float hottest = pow(maxTemperature, layerParams.glowContrast) * layerParams.glowScale;

    int3 vidx = (location.xyz << int3(gParams.table.blockDimBits)) + threadIdx;
    uint base = NV_FLOW_BRICK_HEADER_WORDS + slot * NV_FLOW_BRICK_STRIDE_WORDS;
    if (threadIdx1D == 0u)
    {
        int3 brick = vidx >> 3;
        bricksOut[base + 0u] = (uint(brick.x) & 0xFFFFu) | (uint(brick.y) << 16u);
        bricksOut[base + 1u] = (uint(brick.z) & 0xFFFFu) | (layerParamIdx << 16u);
        bricksOut[base + 2u] = asuint(maxSmoke);
        bricksOut[base + 3u] = asuint(hottest);
    }

    // The smoke's own light: the sun's at every second cell each way, the sky's
    // (from all around: smoother) at every fourth, and interpolated between.
    // The outer points are on the brick's faces, where the next brick has the
    // same ones: no edge shows between them.
    int3 local = threadIdx & 7;

    // It is kept from step to step at the brick's place in the texture, and
    // found again in its turn, or at once where the smoke is another.
    uint3 place = uint3(readIdx - local) >> gParams.table.blockDimBits;
    uint3 places = (gParams.table.dim + gParams.table.blockDimLessOne) >> gParams.table.blockDimBits;
    uint bricksPerBlock = (gParams.subGridDimLessOne.x + 1u) * (gParams.subGridDimLessOne.y + 1u) * (gParams.subGridDimLessOne.z + 1u);
    uint kept = (((place.z * places.y + place.y) * places.x + place.x) * bricksPerBlock + subBlockIdx1D) * NV_FLOW_BRICK_LIGHT_WORDS;
    int3 brickIdx = vidx >> 3;
    uint2 key = uint2((uint(brickIdx.x) & 0xFFFFu) | (uint(brickIdx.y) << 16u), (uint(brickIdx.z) & 0xFFFFu) | (layerParamIdx << 16u));
    bool isKept = false;
    if (gParams.lightSteps > 1u)
    {
        float smokeThen = asfloat(lightInOut[kept + 2u]);
        uint turn = (uint(brickIdx.x) + 3u * uint(brickIdx.y) + 5u * uint(brickIdx.z) + gParams.step) % gParams.lightSteps;
        isKept = turn != 0u && lightInOut[kept] == key.x && lightInOut[kept + 1u] == key.y && lightInOut[kept + 3u] == gParams.lightVersion &&
            abs(maxSmoke - smokeThen) < 0.04f * max(maxSmoke, smokeThen);
        // (Every thread has read it before any writes.)
        GroupMemoryBarrierWithGroupSync();
    }
    if (isKept)
    {
        if (threadIdx1D < 152u)
        {
            uint word = lightInOut[kept + 4u + (threadIdx1D >> 2u)];
            sLight[threadIdx1D] = float((word >> ((threadIdx1D & 3u) << 3u)) & 255u) * (1.f / 255.f);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    else
    {
        // Each ray is a thread's, and the sun's two: all of them short, and
        // none that the others wait for.
        const uint sunThreads = 250u, skyThreads = 108u;
        if (threadIdx1D < sunThreads + skyThreads)
        {
            const bool isSky = threadIdx1D >= sunThreads;
            uint ray = isSky ? threadIdx1D - sunThreads : threadIdx1D;
            uint i = isSky ? ray >> 2u : ray >> 1u;
            uint part = isSky ? ray & 3u : ray & 1u;
            int3 at = isSky ? int3(int(i % 3u), int((i / 3u) % 3u), int(i / 9u)) : int3(int(i % 5u), int((i / 5u) % 5u), int(i / 25u));
            int3 lit = vidx - local + (isSky ? 4 : 2) * at;
            float depth = 0.f;
            if (maxSmoke > 0.25f * layerParams.smokeThreshold && layerParams.extinctionPerCell > 0.f)
            {
                float jitter = hash(lit);
                float3 p = float3(lit);
                float most = 5.f / layerParams.extinctionPerCell;
                NvFlowGlobalAccessor accessor;
                NvFlowGlobalAccessorInit(accessor);
                accessor.location = int4(0x7FFFFFFF, 0, 0, 0);
                float3 direction = layerParams.toSun;
                // the sun's far half: from where the near one's five steps end
                float begin = part == 0u ? 0.75f : 12.771593f;
                float step_ = part == 0u ? 1.f : 6.409734f;
                float growth = 1.45f;
                if (isSky)
                {
                    // straight up and three directions leaning 60 degrees
                    float3 up = layerParams.up;
                    float3 side = abs(up.x) < 0.5f ? float3(1.f, 0.f, 0.f) : float3(0.f, 1.f, 0.f);
                    float3 u = normalize(cross(up, side));
                    float3 v = cross(up, u);
                    float angle = 6.2831853f * (float(part) - 1.f + jitter) * (1.f / 3.f);
                    direction = part == 0u ? up : 0.5f * up + 0.8660254f * (cos(angle) * u + sin(angle) * v);
                    begin = 0.75f;
                    step_ = growth = 2.f;
                }
                if (dot(direction, direction) > 0.f)
                {
                    depth = layerParams.extinctionPerCell * opticalDepth(p, direction, jitter, 5u, begin, step_, growth, most, location.w, accessor);
                }
            }
            sDepth[threadIdx1D] = depth;
        }
        GroupMemoryBarrierWithGroupSync();
        if (threadIdx1D < 125u)
        {
            sLight[threadIdx1D] = exp(-sDepth[2u * threadIdx1D] - sDepth[2u * threadIdx1D + 1u]);
        }
        else if (threadIdx1D < 152u)
        {
            uint first = sunThreads + 4u * (threadIdx1D - 125u);
            sLight[threadIdx1D] = 0.4f * exp(-sDepth[first]) + 0.2f * (exp(-sDepth[first + 1u]) + exp(-sDepth[first + 2u]) + exp(-sDepth[first + 3u]));
        }
        GroupMemoryBarrierWithGroupSync();
        if (gParams.lightSteps > 1u && threadIdx1D < NV_FLOW_BRICK_LIGHT_WORDS)
        {
            uint value = threadIdx1D == 0u ? key.x : threadIdx1D == 1u ? key.y : threadIdx1D == 2u ? asuint(maxSmoke) : gParams.lightVersion;
            if (threadIdx1D >= 4u)
            {
                value = 0u;
                for (uint c = 0u; c < 4u; c++)
                {
                    value |= uint(clamp(sLight[min(4u * (threadIdx1D - 4u) + c, 151u)], 0.f, 1.f) * 255.f + 0.5f) << (8u * c);
                }
            }
            lightInOut[kept + threadIdx1D] = value;
        }
    }

    float3 q = (float3(local) + 0.5f) * 0.5f;
    int3 first = min(int3(q), 3);
    float3 w = q - float3(first);
    float3 qSky = (float3(local) + 0.5f) * 0.25f;
    int3 firstSky = min(int3(qSky), 1);
    float3 wSky = qSky - float3(firstSky);
    float2 light = float2(0.f, 0.f);
    for (uint corner = 0u; corner < 8u; corner++)
    {
        int3 o = int3(int(corner & 1u), int((corner >> 1u) & 1u), int(corner >> 2u));
        float3 w3 = float3(o.x != 0 ? w.x : 1.f - w.x, o.y != 0 ? w.y : 1.f - w.y, o.z != 0 ? w.z : 1.f - w.z);
        int3 at = first + o;
        light.x += w3.x * w3.y * w3.z * sLight[at.z * 25 + at.y * 5 + at.x];
        w3 = float3(o.x != 0 ? wSky.x : 1.f - wSky.x, o.y != 0 ? wSky.y : 1.f - wSky.y, o.z != 0 ? wSky.z : 1.f - wSky.z);
        at = firstSky + o;
        light.y += w3.x * w3.y * w3.z * sLight[125 + at.z * 9 + at.y * 3 + at.x];
    }
    float sun = clamp(light.x, 0.f, 1.f);
    float sky = clamp(light.y, 0.f, 1.f);

    float dither = hash(vidx + int3(17, 59, 83));
    uint word = packUnorm(maxSmoke > 0.f ? sqrt(smoke / maxSmoke) : 0.f, 10u, 0.5f);
    word |= packUnorm(maxTemperature > 0.f ? temperature / maxTemperature : 0.f, 8u, 0.5f) << 10u;
    // (Their roots: most levels to the dark, where a step of one showed.)
    word |= packUnorm(sqrt(sun), 7u, dither) << 18u;
    word |= packUnorm(sqrt(sky), 7u, dither) << 25u;
    bricksOut[base + NV_FLOW_BRICK_CELL_OFFSET + threadIdx1D] = word;

    // The brick's record.
    if (threadIdx1D < 16u)
    {
        sBins[threadIdx1D] = 0u;
    }
    if (threadIdx1D == 0u)
    {
        sSmoke = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (maxTemperature > 0.f && temperature > 0.f)
    {
        float x = saturate(pow(temperature / maxTemperature, layerParams.glowContrast) * hottest / max(layerParams.glowMaximum, 1e-6f)) * 15.f;
        uint bin = min(uint(x), 14u);
        uint upper = uint((x - float(bin)) * 64.f + 0.5f);
        InterlockedAdd(sBins[bin], 64u - upper);
        InterlockedAdd(sBins[bin + 1u], upper);
    }
    else
    {
        InterlockedAdd(sBins[0], 64u);
    }
    if (maxSmoke > 0.f)
    {
        InterlockedAdd(sSmoke, uint(smoke / maxSmoke * 1023.f + 0.5f));
    }
    GroupMemoryBarrierWithGroupSync();
    if (threadIdx1D < NV_FLOW_BRICK_RECORD_WORDS)
    {
        int3 brick = vidx >> 3; // (of threads 0 to 7: the same)
        uint value = 0u;
        if (threadIdx1D == 0u) { value = (uint(brick.x) & 0xFFFFu) | (uint(brick.y) << 16u); }
        else if (threadIdx1D == 1u) { value = (uint(brick.z) & 0xFFFFu) | (layerParamIdx << 16u); }
        else if (threadIdx1D == 2u) { value = asuint(maxSmoke); }
        else if (threadIdx1D == 3u) { value = asuint(hottest); }
        else if (threadIdx1D < 12u) { value = sBins[2u * (threadIdx1D - 4u)] | (sBins[2u * (threadIdx1D - 4u) + 1u] << 16u); }
        else if (threadIdx1D == 12u) { value = sSmoke; }
        recordsOut[NV_FLOW_BRICK_RECORD_HEADER_WORDS + slot * NV_FLOW_BRICK_RECORD_WORDS + threadIdx1D] = value;
    }
}
