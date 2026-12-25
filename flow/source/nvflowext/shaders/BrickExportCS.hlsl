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

groupshared uint sMaxSmoke;
groupshared uint sMaxTemperature;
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
float opticalDepth(float3 p, float3 direction, float jitter, uint steps, float first, float growth, int layerAndLevel, inout NvFlowGlobalAccessor accessor)
{
    float depth = 0.f;
    float t = 0.75f;
    float dt = first;
    for (uint i = 0u; i < steps; i++)
    {
        float3 q = p + direction * (t + dt * jitter);
        float4 value = NvFlowGlobalAccessorReadLinear4f(densityIn, valueSampler, gTable, gParams.table, q, layerAndLevel, accessor);
        depth += max(value.w, 0.f) * dt;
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
            InterlockedAdd(bricksOut[0], 1u, slot);
            sSlot = slot;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint slot = sSlot;
    if (slot >= gParams.maxBricks)
    {
        return;
    }

    int3 vidx = (location.xyz << int3(gParams.table.blockDimBits)) + threadIdx;
    uint base = NV_FLOW_BRICK_HEADER_WORDS + slot * NV_FLOW_BRICK_STRIDE_WORDS;
    if (threadIdx1D == 0u)
    {
        int3 brick = vidx >> 3;
        bricksOut[base + 0u] = (uint(brick.x) & 0xFFFFu) | (uint(brick.y) << 16u);
        bricksOut[base + 1u] = (uint(brick.z) & 0xFFFFu) | (layerParamIdx << 16u);
        bricksOut[base + 2u] = asuint(maxSmoke);
        bricksOut[base + 3u] = asuint(maxTemperature);
    }

    float jitter = hash(vidx);
    float sun = 1.f;
    float sky = 1.f;
    if (smoke > 0.25f * layerParams.smokeThreshold && layerParams.extinctionPerCell > 0.f)
    {
        float3 p = float3(vidx) + float3(0.5f, 0.5f, 0.5f);
        NvFlowGlobalAccessor accessor;
        NvFlowGlobalAccessorInit(accessor);
        accessor.location = int4(0x7FFFFFFF, 0, 0, 0);

        if (dot(layerParams.toSun, layerParams.toSun) > 0.f)
        {
            sun = exp(-layerParams.extinctionPerCell * opticalDepth(p, layerParams.toSun, jitter, 10u, 1.f, 1.45f, location.w, accessor));
        }

        // the sky: straight up and three directions leaning 60 degrees
        float3 up = layerParams.up;
        float3 side = abs(up.x) < 0.5f ? float3(1.f, 0.f, 0.f) : float3(0.f, 1.f, 0.f);
        float3 u = normalize(cross(up, side));
        float3 v = cross(up, u);
        sky = 0.4f * exp(-layerParams.extinctionPerCell * opticalDepth(p, up, jitter, 5u, 2.f, 2.f, location.w, accessor));
        for (uint i = 0u; i < 3u; i++)
        {
            float angle = 6.2831853f * (float(i) + jitter) * (1.f / 3.f);
            float3 direction = 0.5f * up + 0.8660254f * (cos(angle) * u + sin(angle) * v);
            sky += 0.2f * exp(-layerParams.extinctionPerCell * opticalDepth(p, direction, jitter, 5u, 2.f, 2.f, location.w, accessor));
        }
    }

    float dither = hash(vidx + int3(17, 59, 83));
    uint word = packUnorm(maxSmoke > 0.f ? sqrt(smoke / maxSmoke) : 0.f, 10u, 0.5f);
    word |= packUnorm(maxTemperature > 0.f ? temperature / maxTemperature : 0.f, 8u, 0.5f) << 10u;
    word |= packUnorm(sun, 7u, dither) << 18u;
    word |= packUnorm(sky, 7u, dither) << 25u;
    bricksOut[base + NV_FLOW_BRICK_CELL_OFFSET + threadIdx1D] = word;
}
