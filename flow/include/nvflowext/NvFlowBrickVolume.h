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
#define NV_FLOW_BRICK_RECORD_HEADER_WORDS 4
#define NV_FLOW_BRICK_RECORD_WORDS 16
#define NV_FLOW_BRICK_RECORD_BINS 16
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

// A brick's record (NvFlowGridRenderDataBricks::records), which tells enough
// to place it and to light by it; its cells may be on the GPU alone.
typedef struct NvFlowBrickRecord
{
    int32_t x, y, z;
    uint32_t layerParamIdx;
    float maxSmoke, maxTemperature;
    float smoke;            // the mean over its cells
    const uint32_t* bins;    // NvFlowBrickRecord_bin
}NvFlowBrickRecord;

// As NvFlowBricks_count. *targetId: the buffer the bricks are in (its low bits).
static inline uint32_t NvFlowBrickRecords_count(const uint32_t* data, uint64_t words, uint32_t* targetId, int* complete)
{
    uint64_t held, fit;
    if (!data || words < NV_FLOW_BRICK_RECORD_HEADER_WORDS)
    {
        if (complete) { *complete = 0; }
        return 0u;
    }
    held = data[0];
    fit = (words - NV_FLOW_BRICK_RECORD_HEADER_WORDS) / NV_FLOW_BRICK_RECORD_WORDS;
    if (targetId) { *targetId = data[2]; }
    if (complete) { *complete = held <= fit && held <= data[1]; }
    return (uint32_t)(held <= fit ? held : fit);
}

static inline NvFlowBrickRecord NvFlowBrickRecords_get(const uint32_t* data, uint32_t index)
{
    const uint32_t* b = data + NV_FLOW_BRICK_RECORD_HEADER_WORDS + (uint64_t)index * NV_FLOW_BRICK_RECORD_WORDS;
    NvFlowBrickRecord record;
    record.x = (int16_t)(b[0] & 0xFFFFu);
    record.y = (int16_t)(b[0] >> 16u);
    record.z = (int16_t)(b[1] & 0xFFFFu);
    record.layerParamIdx = b[1] >> 16u;
    memcpy(&record.maxSmoke, b + 2, 4);
    memcpy(&record.maxTemperature, b + 3, 4);
    record.smoke = (float)b[12] * (1.f / (1023.f * NV_FLOW_BRICK_CELLS)) * record.maxSmoke;
    record.bins = b + 4;
    return record;
}

// How many of its cells are at a bin's temperature, shares of cells between two.
static inline float NvFlowBrickRecord_bin(const NvFlowBrickRecord* record, uint32_t bin)
{
    return (float)((record->bins[bin >> 1u] >> ((bin & 1u) * 16u)) & 0xFFFFu) * (1.f / 64.f);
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
