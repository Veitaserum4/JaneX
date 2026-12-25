// SPDX-License-Identifier: BSD-3-Clause

#ifndef NV_FLOW_BRICK_EXPORT_PARAMS_H
#define NV_FLOW_BRICK_EXPORT_PARAMS_H

#include "NvFlowShaderTypes.h"

// The exported buffer (NvFlowGridRenderDataBricks), in 32-bit words:
//
//   header   NV_FLOW_BRICK_HEADER_WORDS; word 0: bricks the grid holds
//   bricks   NV_FLOW_BRICK_STRIDE_WORDS each:
//     0      x | y << 16      the brick's place, in bricks (signed 16 bits)
//     1      z | layer index << 16
//     2      the brick's largest smoke (float)
//     3      its largest temperature (float)
//     4..    512 cells, x fastest
//
// A cell, from the low bits:
//   10 bits  sqrt(smoke / largest smoke)
//    8 bits  temperature / largest temperature
//    7 bits  the sun's transmittance through the smoke
//    7 bits  the sky's
#define NV_FLOW_BRICK_DIM 8
#define NV_FLOW_BRICK_CELLS 512
#define NV_FLOW_BRICK_HEADER_WORDS 16
#define NV_FLOW_BRICK_CELL_OFFSET 4
#define NV_FLOW_BRICK_STRIDE_WORDS 516

struct BrickExportCS_GlobalParams
{
    NvFlowUint blockIdxOffset;
    NvFlowUint maxBricks;
    NvFlowUint pad1;
    NvFlowUint pad2;
    NvFlowSparseLevelParams table;
    NvFlowUint3 subGridDimLessOne;
    NvFlowUint pad3;
    NvFlowUint3 subGridDimBits;
    NvFlowUint pad4;
};

struct BrickExportCS_LayerParams
{
    NvFlowUint enabled;
    float smokeThreshold;
    float temperatureThreshold;
    float extinctionPerCell;    // at smoke 1
    NvFlowFloat3 toSun;            // unit; zero: no sun
    float fuelDarkening;
    NvFlowFloat3 up;            // unit, to the sky
    float pad0;
};

#endif
