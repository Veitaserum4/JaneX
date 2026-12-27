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

#include "EmitterParams.h"

// Every sphere emitter that is a plain ball, in one visit to each block they
// touch: EmitterSimpleCS applied twice for each, in their order, cell by cell.
// gParams.copyPass: the result back from the temporary texture.

ConstantBuffer<EmitterSpheresCS_Params> gParams;
StructuredBuffer<EmitterSpheresCS_Sphere> gSpheres;
StructuredBuffer<EmitterSpheresCS_Block> gBlocks;
StructuredBuffer<uint> gSphereIdx;

StructuredBuffer<uint> gTable;

Texture3D<float4> valueIn;

RWTexture3D<float4> valueOut;

// Which of the block's spheres reach the group's cells: bits, to keep their order.
groupshared uint sReach[EMITTER_SPHERES_PER_BLOCK / 32u];

[numthreads(128, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID, uint groupThreadIdx : SV_GroupIndex)
{
    EmitterSpheresCS_Block block = gBlocks[groupID.y + gParams.blockIdxOffset];
    uint blockIdx = NvFlowLocationToBlockIdx(gTable, gParams.table, block.location);
    bool valid = blockIdx < gParams.table.numLocations;

    int3 threadIdx = NvFlowComputeThreadIdx(gParams.table, dispatchThreadID.x);
    if (gParams.copyPass != 0u)
    {
        if (valid)
        {
            float4 copied = NvFlowLocalRead4f(valueIn, gTable, gParams.table, blockIdx, threadIdx);
            NvFlowLocalWrite4f(valueOut, gTable, gParams.table, blockIdx, threadIdx, copied);
        }
        return;
    }

    if (groupThreadIdx < EMITTER_SPHERES_PER_BLOCK / 32u)
    {
        sReach[groupThreadIdx] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    int3 blockBase = block.location.xyz << gParams.table.blockDimBits;
    // The group's cells are whole rows: a box from its first to its last.
    float3 low = gParams.vidxToWorld * (float3(blockBase + NvFlowComputeThreadIdx(gParams.table, groupID.x * 128u)) + 0.25f);
    float3 high = gParams.vidxToWorld * (float3(blockBase + NvFlowComputeThreadIdx(gParams.table, groupID.x * 128u + 127u)) + 0.75f);
    for (uint i = groupThreadIdx; i < block.sphereCount; i += 128u)
    {
        EmitterSpheresCS_Sphere s = gSpheres[gSphereIdx[block.sphereBegin + i]];
        float3 off = s.position - clamp(s.position, low, high);
        if (dot(off, off) < s.radius * s.radius)
        {
            InterlockedOr(sReach[i >> 5u], 1u << (i & 31u));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!valid)
    {
        return;
    }
    float4 value = NvFlowLocalRead4f(valueIn, gTable, gParams.table, blockIdx, threadIdx);
    float3 worldPos = gParams.vidxToWorld * (float3(blockBase + threadIdx) + 0.5f);
    float3 quarter = 0.25f * gParams.vidxToWorld;
    float corner = length(quarter);

    for (uint wordIdx = 0u; wordIdx * 32u < block.sphereCount; wordIdx++)
    {
        for (uint bits = sReach[wordIdx]; bits != 0u; bits &= bits - 1u)
        {
            EmitterSpheresCS_Sphere s = gSpheres[gSphereIdx[block.sphereBegin + wordIdx * 32u + firstbitlow(bits)]];
            float3 d = worldPos - s.position;
            float d2 = dot(d, d);
            float radius2 = s.radius * s.radius;
            float coverage = d2 < radius2 ? 1.f : 0.f;
            // (All eight samples agree but near the surface.)
            if (s.multisample != 0u && abs(sqrt(d2) - s.radius) <= corner * 1.001f)
            {
                coverage = 0.f;
                for (uint k = 0u; k < 8u; k++)
                {
                    float3 q = d + quarter * float3((k & 1u) != 0u ? 1.f : -1.f, (k & 2u) != 0u ? 1.f : -1.f, (k & 4u) != 0u ? 1.f : -1.f);
                    coverage += dot(q, q) < radius2 ? 0.125f : 0.f;
                }
            }
            if (coverage > 0.f)
            {
                float4 rate = clamp(gParams.deltaTime * s.coupleRate * coverage, 0.f, 1.f);
                value += rate * (s.targetValue - value);
                value += rate * (s.targetValue - value);
            }
        }
    }
    NvFlowLocalWrite4f(valueOut, gTable, gParams.table, blockIdx, threadIdx, value);
}
