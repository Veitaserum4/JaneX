// SPDX-License-Identifier: BSD-3-Clause

// Reads the brick export (NvFlowBrickExportParams) on the CPU. Header only,
// and needs nothing else of Flow, so a renderer can use it alone.

#ifndef NV_FLOW_BRICK_VOLUME_H
#define NV_FLOW_BRICK_VOLUME_H

#include <stdint.h>
#include <string.h>

// As shaders/NvFlowBrickExportParams.h describes the layout.
#ifndef NV_FLOW_BRICK_EXPORT_PARAMS_H
#define NV_FLOW_BRICK_DIM 8
#define NV_FLOW_BRICK_CELLS 512
#define NV_FLOW_BRICK_HEADER_WORDS 16
#define NV_FLOW_BRICK_CELL_OFFSET 4
#define NV_FLOW_BRICK_STRIDE_WORDS 516
#endif

typedef struct NvFlowBrick
{
    int32_t x, y, z;        // in bricks: its first cell is 8 times this
    uint32_t layerParamIdx;
    float maxSmoke, maxTemperature;
    const uint32_t* cells;    // NV_FLOW_BRICK_CELLS, x fastest
}NvFlowBrick;

typedef struct NvFlowBrickCell
{
    float smoke, temperature;
    float sun, sky;            // transmittance through the smoke, 0 to 1
}NvFlowBrickCell;

// Bricks in the readback. *complete: 0 when the step held more than were read
// back (it grew faster than Flow expected); show the previous one instead.
static inline uint32_t NvFlowBricks_count(const uint32_t* data, uint64_t words, int* complete)
{
    uint64_t held, fit;
    if (!data || words < NV_FLOW_BRICK_HEADER_WORDS)
    {
        if (complete) { *complete = 0; }
        return 0u;
    }
    held = data[0];
    fit = (words - NV_FLOW_BRICK_HEADER_WORDS) / NV_FLOW_BRICK_STRIDE_WORDS;
    if (complete) { *complete = held <= fit; }
    return (uint32_t)(held <= fit ? held : fit);
}

static inline NvFlowBrick NvFlowBricks_get(const uint32_t* data, uint32_t index)
{
    const uint32_t* b = data + NV_FLOW_BRICK_HEADER_WORDS + (uint64_t)index * NV_FLOW_BRICK_STRIDE_WORDS;
    NvFlowBrick brick;
    brick.x = (int16_t)(b[0] & 0xFFFFu);
    brick.y = (int16_t)(b[0] >> 16u);
    brick.z = (int16_t)(b[1] & 0xFFFFu);
    brick.layerParamIdx = b[1] >> 16u;
    memcpy(&brick.maxSmoke, b + 2, 4);
    memcpy(&brick.maxTemperature, b + 3, 4);
    brick.cells = b + NV_FLOW_BRICK_CELL_OFFSET;
    return brick;
}

static inline NvFlowBrickCell NvFlowBrick_unpack(uint32_t cell, float maxSmoke, float maxTemperature)
{
    const float root = (float)(cell & 1023u) * (1.f / 1023.f);
    NvFlowBrickCell out;
    out.smoke = root * root * maxSmoke;
    out.temperature = (float)((cell >> 10u) & 255u) * (1.f / 255.f) * maxTemperature;
    out.sun = (float)((cell >> 18u) & 127u) * (1.f / 127.f);
    out.sky = (float)(cell >> 25u) * (1.f / 127.f);
    return out;
}

#endif
