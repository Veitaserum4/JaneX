// SPDX-License-Identifier: BSD-3-Clause

#include "NvFlowShader.hlsli"

#include "NvFlowBrickExportParams.h"

RWStructuredBuffer<uint> bricksOut;

[numthreads(NV_FLOW_BRICK_HEADER_WORDS, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    bricksOut[dispatchThreadID.x] = 0u;
}
