// SPDX-FileCopyrightText: Copyright (c) 2014-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "NvFlowShader.hlsli"

#include "VorticityParams.h"

ConstantBuffer<VorticityCS_GlobalParams> globalParamsIn;
StructuredBuffer<VorticityCS_LayerParams> layerParamsIn;

StructuredBuffer<uint> tableIn;

Texture3D<float4> velocityIn;
Texture3D<float4> curlIn;
Texture3D<float4> lowpassIn;
Texture3D<float4> coarseDensityIn;
SamplerState valueSampler;

RWTexture3D<float4> velocityOut;

float3 crossProduct(float3 a, float3 b)
{
    return float3(a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

// Gradient noise and its derivatives (value in w), after Perlin with a
// quintic fade: smooth enough to take a curl of.
float3 latticeGradient(int3 p, uint seed)
{
    uint h = uint(p.x) * 73856093u ^ uint(p.y) * 19349663u ^ uint(p.z) * 83492791u ^ seed * 0x9e3779b9u;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return float3(float(h & 1023u), float((h >> 10u) & 1023u), float((h >> 20u) & 1023u)) * (2.f / 1023.f) - float3(1.f, 1.f, 1.f);
}

float4 gradientNoise(float3 x, uint seed)
{
    int3 i = NvFlowFloor_i(x);
    float3 f = x - float3(i);
    float3 u = f * f * f * (f * (f * 6.f - 15.f) + 10.f);
    float3 du = 30.f * f * f * (f * (f - 2.f) + 1.f);

    float4 sum = float4(0.f, 0.f, 0.f, 0.f);
    for (uint corner = 0u; corner < 8u; corner++)
    {
        int3 o = int3(int(corner & 1u), int((corner >> 1u) & 1u), int(corner >> 2u));
        float3 g = latticeGradient(i + o, seed);
        float d = dot(g, f - float3(o));
        float3 w = float3(o.x != 0 ? u.x : 1.f - u.x, o.y != 0 ? u.y : 1.f - u.y, o.z != 0 ? u.z : 1.f - u.z);
        float3 dw = float3(o.x != 0 ? du.x : -du.x, o.y != 0 ? du.y : -du.y, o.z != 0 ? du.z : -du.z);
        sum.x += w.x * w.y * w.z * g.x + dw.x * w.y * w.z * d;
        sum.y += w.x * w.y * w.z * g.y + w.x * dw.y * w.z * d;
        sum.z += w.x * w.y * w.z * g.z + w.x * w.y * dw.z * d;
        sum.w += w.x * w.y * w.z * d;
    }
    return sum;
}

float3 curlNoise(float3 x, uint seed)
{
    float3 a = gradientNoise(x, seed).xyz;
    float3 b = gradientNoise(x + float3(31.4f, 17.2f, 5.7f), seed + 1u).xyz;
    float3 c = gradientNoise(x + float3(-11.9f, 43.1f, 27.3f), seed + 2u).xyz;
    return float3(c.y - b.z, a.z - c.x, b.x - a.y);
}

// Eddies of three sizes that fade from one pattern into the next.
float3 turbulence(float3 x, float phase)
{
    float3 sum = float3(0.f, 0.f, 0.f);
    float amplitude = 1.f;
    for (uint octave = 0u; octave < 3u; octave++)
    {
        float p = phase + 0.37f * float(octave);
        float whole = floor(p);
        float t = p - whole;
        uint seed = (uint(int(whole)) * 16u + octave) * 8u;
        sum += amplitude * (cos(1.5707963f * t) * curlNoise(x, seed) + sin(1.5707963f * t) * curlNoise(x, seed + 128u));
        x *= 2.03f;
        phase *= 1.6f;
        amplitude *= 0.6f;
    }
    return sum;
}

[numthreads(128, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID)
{
    int3 threadIdx = NvFlowComputeThreadIdx(globalParamsIn.table, dispatchThreadID.x);
    uint blockIdx = groupID.y + globalParamsIn.blockIdxOffset;

    uint layerParamIdx = NvFlowGetLayerParamIdx(tableIn, globalParamsIn.table, blockIdx);

    // can ignore .w, since this block will always be valid
    int3 readIdx = NvFlowSingleVirtualToReal(tableIn, globalParamsIn.table, blockIdx, threadIdx).xyz;

    float4 n = float4(0.f, 0.f, 0.f, 0.f);
    if (layerParamsIn[layerParamIdx].isotropic != 0u)
    {
        float mean = 0.f;
        for (uint corner = 0u; corner < 8u; corner++)
        {
            float3 side = float3(
                (corner & 1u) != 0u ? 1.f : -1.f,
                (corner & 2u) != 0u ? 1.f : -1.f,
                (corner & 4u) != 0u ? 1.f : -1.f
            );
            float w = curlIn.SampleLevel(valueSampler, (float3(readIdx) + float3(0.5f, 0.5f, 0.5f) + 0.5f * side) * globalParamsIn.table.dimInv, 0.0).w;
            n.xyz += 0.25f * w * side;
            mean += 0.125f * w;
        }
        // where the vorticity hardly changes, its gradient points anywhere
        n.xyz /= length(n.xyz) + 0.1f * mean + 1e-6f;
    }
    else
    {
    n.x -= curlIn[readIdx + int3(-1, 0, 0)].w;
    n.x += curlIn[readIdx + int3(+1, 0, 0)].w;
    n.y -= curlIn[readIdx + int3(0, -1, 0)].w;
    n.y += curlIn[readIdx + int3(0, +1, 0)].w;
    n.z -= curlIn[readIdx + int3(0, 0, -1)].w;
    n.z += curlIn[readIdx + int3(0, 0, +1)].w;

    n.w = sqrt(n.x*n.x + n.y*n.y + n.z*n.z);
    if (n.w > 0.f)
    {
        n.x /= n.w;
        n.y /= n.w;
        n.z /= n.w;
    }
    }

    float4 curl = curlIn[readIdx];

    float3 impulse = crossProduct(n.xyz, curl.xyz);
    float impulseWeight = layerParamsIn[layerParamIdx].forceScale;

    float speedLog = 0.f;
    float speed = 0.f;
    if (layerParamsIn[layerParamIdx].velocityLogMask != 0.f || layerParamsIn[layerParamIdx].velocityLinearMask != 0.f)
    {
        float4 velocityLowpass = lowpassIn[readIdx];
        velocityLowpass += lowpassIn[readIdx + int3(-1, 0, 0)];
        velocityLowpass += lowpassIn[readIdx + int3(+1, 0, 0)];
        velocityLowpass += lowpassIn[readIdx + int3(0, -1, 0)];
        velocityLowpass += lowpassIn[readIdx + int3(0, +1, 0)];
        velocityLowpass += lowpassIn[readIdx + int3(0, 0, -1)];
        velocityLowpass += lowpassIn[readIdx + int3(0, 0, +1)];

        velocityLowpass *= (1.f / 7.f);

        velocityLowpass.w = length(velocityLowpass.xyz);
        speed = velocityLowpass.w;
        speedLog = speed;
        if (speedLog > 0.f)
        {
            speedLog = log2(layerParamsIn[layerParamIdx].velocityLogScale * speed + 1.f);
        }
    }

    float4 velocity = velocityIn[readIdx];

    if (layerParamsIn[layerParamIdx].gridFilter > 0.f)
    {
        // v - 2 L v + L L v: L is the mean over the cell's corners, nothing of
        // a velocity that alternates and nearly all of a smooth one
        float3 twice = float3(0.f, 0.f, 0.f);
        for (uint corner = 0u; corner < 8u; corner++)
        {
            float3 side = float3(
                (corner & 1u) != 0u ? 0.5f : -0.5f,
                (corner & 2u) != 0u ? 0.5f : -0.5f,
                (corner & 4u) != 0u ? 0.5f : -0.5f
            );
            twice += lowpassIn.SampleLevel(valueSampler, (float3(readIdx) + float3(0.5f, 0.5f, 0.5f) + side) * globalParamsIn.table.dimInv, 0.0).xyz;
        }
        velocity.xyz -= layerParamsIn[layerParamIdx].gridFilter * (velocity.xyz - 2.f * lowpassIn[readIdx].xyz + 0.125f * twice);
    }

    float4 density4 = coarseDensityIn[readIdx];

    impulseWeight *= max(0.f, (
        layerParamsIn[layerParamIdx].velocityLogMask * speedLog +
        layerParamsIn[layerParamIdx].velocityLinearMask * speed +
        layerParamsIn[layerParamIdx].densityMask * (velocity.w) +
        layerParamsIn[layerParamIdx].constantMask +
        layerParamsIn[layerParamIdx].temperatureMask * density4.x +
        layerParamsIn[layerParamIdx].fuelMask * density4.y +
        layerParamsIn[layerParamIdx].burnMask * density4.z +
        layerParamsIn[layerParamIdx].smokeMask * density4.w
        ));

    velocity.xyz += impulseWeight * impulse;

    if (layerParamsIn[layerParamIdx].turbulenceForce != 0.f)
    {
        float weight = layerParamsIn[layerParamIdx].turbulenceTemperatureMask * clamp(density4.x, 0.f, 1.f) +
            layerParamsIn[layerParamIdx].turbulenceSmokeMask * clamp(density4.w, 0.f, 1.f);
        if (weight > 0.001f)
        {
            int4 vidx;
            NvFlowRealToVirtual(tableIn, globalParamsIn.table, blockIdx, threadIdx, vidx);
            float3 x = (float3(vidx.xyz) + float3(0.5f, 0.5f, 0.5f)) * layerParamsIn[layerParamIdx].noisePerCell;
            velocity.xyz += layerParamsIn[layerParamIdx].turbulenceForce * weight * turbulence(x, layerParamsIn[layerParamIdx].turbulencePhase);
        }
    }

    NvFlowLocalWrite4f(velocityOut, tableIn, globalParamsIn.table, blockIdx, threadIdx, velocity);
}
