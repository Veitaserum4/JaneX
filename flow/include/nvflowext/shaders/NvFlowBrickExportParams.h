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
//    7 bits  the sun's transmittance through the smoke, its square root
//    7 bits  the sky's, likewise
#define NV_FLOW_BRICK_DIM 8
#define NV_FLOW_BRICK_CELLS 512
#define NV_FLOW_BRICK_HEADER_WORDS 16
#define NV_FLOW_BRICK_CELL_OFFSET 4
#define NV_FLOW_BRICK_STRIDE_WORDS 516

// The records: a header (0: how many bricks the step held; 1: of these, how
// many had room; 2: the target's id), then one for each brick, in its order:
//   0-3  as the brick's own header
//   4-11 a histogram of its cells' temperatures, 16 bits a bin, 16 bins from 0
//        to glowMaximum: a cell adds 64 in all, to the two bins around it
//   12   the sum of its smoke over maxSmoke, times 1023
#define NV_FLOW_BRICK_RECORD_HEADER_WORDS 4
#define NV_FLOW_BRICK_RECORD_WORDS 16
#define NV_FLOW_BRICK_RECORD_BINS 16

#define NV_FLOW_BRICK_LIGHT_WORDS 41u

struct BrickExportCS_GlobalParams
{
    NvFlowUint blockIdxOffset;
    NvFlowUint maxBricks;
    NvFlowUint targetId;
    NvFlowUint step;
    NvFlowSparseLevelParams table;
    NvFlowUint3 subGridDimLessOne;
    NvFlowUint lightSteps;        // each brick's light is found anew every so many exports; 1: always
    NvFlowUint3 subGridDimBits;
    NvFlowUint lightVersion;    // another when the light itself is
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
    float glowContrast;
    float glowScale;
    float glowMaximum;
    float pad0;
    float pad1;
};

#endif
