// SPDX-License-Identifier: BSD-3-Clause

#include "BrickExport.h"

#include "NvFlowArray.h"
#include "NvFlowMath.h"
#include "NvFlowReadbackBuffer.h"
#include "NvFlowUploadBuffer.h"

#include "shaders/NvFlowBrickExportParams.h"
#include "shaders/BrickExportCS.hlsl.h"
#include "shaders/BrickExportClearCS.hlsl.h"

struct BrickExport
{
    NvFlowContextInterface contextInterface = {};

    BrickExportCS_Pipeline brickExportCS = {};
    BrickExportClearCS_Pipeline brickExportClearCS = {};

    NvFlowSampler* samplerLinear = nullptr;

    NvFlowUploadBuffer globalBuffer = {};
    NvFlowUploadBuffer layerBuffer = {};

    NvFlowReadbackBuffer readbackBuffer = {};
    NvFlowArray<NvFlowGridRenderDataBrickReadback, 8u> readbacks;

    // the last steps' block counts: more than any readback is late by
    static const NvFlowUint historySize = 8u;
    NvFlowUint history[historySize] = {};
    NvFlowUint historyIdx = 0u;
};

BrickExport* BrickExport_create(NvFlowContextInterface* contextInterface, NvFlowContext* context)
{
    auto ptr = new BrickExport();

    NvFlowContextInterface_duplicate(&ptr->contextInterface, contextInterface);

    BrickExportCS_init(&ptr->contextInterface, context, &ptr->brickExportCS);
    BrickExportClearCS_init(&ptr->contextInterface, context, &ptr->brickExportClearCS);

    NvFlowSamplerDesc samplerDesc = {};
    samplerDesc.filterMode = eNvFlowSamplerFilterMode_linear;
    samplerDesc.addressModeU = eNvFlowSamplerAddressMode_border;
    samplerDesc.addressModeV = eNvFlowSamplerAddressMode_border;
    samplerDesc.addressModeW = eNvFlowSamplerAddressMode_border;
    ptr->samplerLinear = ptr->contextInterface.createSampler(context, &samplerDesc);

    NvFlowUploadBuffer_init(&ptr->contextInterface, context, &ptr->globalBuffer, eNvFlowBufferUsage_constantBuffer, eNvFlowFormat_unknown, 0u);
    NvFlowUploadBuffer_init(&ptr->contextInterface, context, &ptr->layerBuffer, eNvFlowBufferUsage_structuredBuffer, eNvFlowFormat_unknown, sizeof(BrickExportCS_LayerParams));

    NvFlowReadbackBuffer_init(&ptr->contextInterface, context, &ptr->readbackBuffer);

    return ptr;
}

void BrickExport_destroy(NvFlowContext* context, BrickExport* ptr)
{
    NvFlowReadbackBuffer_destroy(context, &ptr->readbackBuffer);

    NvFlowUploadBuffer_destroy(context, &ptr->globalBuffer);
    NvFlowUploadBuffer_destroy(context, &ptr->layerBuffer);

    ptr->contextInterface.destroySampler(context, ptr->samplerLinear);

    BrickExportCS_destroy(context, &ptr->brickExportCS);
    BrickExportClearCS_destroy(context, &ptr->brickExportClearCS);

    delete ptr;
}

void BrickExport_execute(
    NvFlowContext* context,
    BrickExport* ptr,
    const NvFlowGridSimulateLayerParams* const* params,
    NvFlowUint64 paramCount,
    const NvFlowSparseTexture* density,
    NvFlowGridRenderDataBricks* bricksOut
)
{
    NvFlowReadbackBuffer_flush(context, &ptr->readbackBuffer);

    NvFlowBufferTransient* brickTransient = nullptr;

    NvFlowSparseLevelParams* levelParams = density->sparseParams.levelCount > 0u ? &density->sparseParams.levels[density->levelIdx] : nullptr;
    NvFlowUint numLayers = density->sparseParams.layerCount;

    NvFlowBool32 anyEnabled = NV_FLOW_FALSE;
    for (NvFlowUint64 layerParamIdx = 0u; layerParamIdx < paramCount; layerParamIdx++)
    {
        if (params[layerParamIdx]->brickExport.enabled)
        {
            anyEnabled = NV_FLOW_TRUE;
        }
    }

    if (anyEnabled && levelParams && density->textureTransient && levelParams->numLocations > 0u && numLayers > 0u)
    {
        const NvFlowUint bricksPerBlock = levelParams->threadsPerBlock / NV_FLOW_BRICK_CELLS;
        const NvFlowUint worstBricks = levelParams->numLocations * bricksPerBlock;

        // The bricks used are the first ones of the buffer, but only the GPU
        // knows how many: copy back what the newest finished step held and
        // room to grow. A step that held more says so in its header.
        NvFlowUint copyBricks = worstBricks;
        NvFlowUint activeCount = NvFlowReadbackBuffer_getActiveCount(context, &ptr->readbackBuffer);
        NvFlowUint64 lastCompleted = ptr->contextInterface.getLastGlobalFrameCompleted(context);
        for (NvFlowUint activeIdx = activeCount; activeIdx > 0u; activeIdx--)
        {
            if (NvFlowReadbackBuffer_getCompletedGlobalFrame(context, &ptr->readbackBuffer, activeIdx - 1u) <= lastCompleted)
            {
                auto mapped = (const NvFlowUint*)NvFlowReadbackBuffer_map(context, &ptr->readbackBuffer, activeIdx - 1u, nullptr, nullptr);
                if (mapped)
                {
                    // what it held, a half more, and all of the blocks added since
                    // (a new emitter's: a step cut short is a step not shown)
                    NvFlowUint fewest = levelParams->numLocations;
                    for (NvFlowUint i = 0u; i < BrickExport::historySize; i++)
                    {
                        fewest = ptr->history[i] < fewest ? ptr->history[i] : fewest;
                    }
                    copyBricks = mapped[0] + mapped[0] / 2u + 128u + (levelParams->numLocations - fewest) * bricksPerBlock;
                }
                break;
            }
        }
        if (copyBricks > worstBricks)
        {
            copyBricks = worstBricks;
        }

        ptr->history[ptr->historyIdx++ % BrickExport::historySize] = levelParams->numLocations;

        NvFlowBufferDesc bufDesc = {};
        bufDesc.usageFlags = eNvFlowBufferUsage_rwStructuredBuffer | eNvFlowBufferUsage_structuredBuffer | eNvFlowBufferUsage_bufferCopySrc;
        bufDesc.format = eNvFlowFormat_unknown;
        bufDesc.structureStride = sizeof(NvFlowUint);
        // sizes in powers of two, so that the buffer is reused from step to step
        bufDesc.sizeInBytes = 65536u;
        const NvFlowUint64 worstBytes = sizeof(NvFlowUint) * (NV_FLOW_BRICK_HEADER_WORDS + NvFlowUint64(worstBricks) * NV_FLOW_BRICK_STRIDE_WORDS);
        while (bufDesc.sizeInBytes < worstBytes)
        {
            bufDesc.sizeInBytes *= 2u;
        }
        brickTransient = ptr->contextInterface.getBufferTransient(context, &bufDesc);

        {
            BrickExportClearCS_PassParams passParams = {};
            passParams.bricksOut = brickTransient;
            BrickExportClearCS_addPassCompute(context, &ptr->brickExportClearCS, NvFlowUint3{ 1u, 1u, 1u }, &passParams);
        }

        auto mappedLayer = (BrickExportCS_LayerParams*)NvFlowUploadBuffer_map(context, &ptr->layerBuffer, numLayers * sizeof(BrickExportCS_LayerParams));
        for (NvFlowUint layerParamIdx = 0u; layerParamIdx < numLayers; layerParamIdx++)
        {
            BrickExportCS_LayerParams layerParams = {};
            if (layerParamIdx < paramCount)
            {
                const NvFlowBrickExportParams* src = &params[layerParamIdx]->brickExport;
                const NvFlowFloat3 blockSizeWorld = density->sparseParams.layers[layerParamIdx].blockSizeWorld;
                layerParams.enabled = src->enabled;
                layerParams.smokeThreshold = src->smokeThreshold;
                layerParams.fuelDarkening = src->fuelDarkening;
                layerParams.temperatureThreshold = src->temperatureThreshold;
                layerParams.extinctionPerCell = src->smokeExtinction * blockSizeWorld.x / float(levelParams->blockDimLessOne.x + 1u);
                layerParams.toSun = src->toSun;
                layerParams.up = src->up;
            }
            mappedLayer[layerParamIdx] = layerParams;
        }
        NvFlowBufferTransient* layerTransient = NvFlowUploadBuffer_unmap(context, &ptr->layerBuffer);

        NvFlowDispatchBatches batches;
        NvFlowDispatchBatches_init(&batches, levelParams->numLocations);
        for (NvFlowUint64 batchIdx = 0u; batchIdx < batches.size; batchIdx++)
        {
            auto mapped = (BrickExportCS_GlobalParams*)NvFlowUploadBuffer_map(context, &ptr->globalBuffer, sizeof(BrickExportCS_GlobalParams));
            BrickExportCS_GlobalParams globalParams = {};
            globalParams.blockIdxOffset = batches[batchIdx].blockIdxOffset;
            globalParams.maxBricks = worstBricks;
            globalParams.table = *levelParams;
            globalParams.subGridDimLessOne.x = ((levelParams->blockDimLessOne.x + 1u) / NV_FLOW_BRICK_DIM) - 1u;
            globalParams.subGridDimLessOne.y = ((levelParams->blockDimLessOne.y + 1u) / NV_FLOW_BRICK_DIM) - 1u;
            globalParams.subGridDimLessOne.z = ((levelParams->blockDimLessOne.z + 1u) / NV_FLOW_BRICK_DIM) - 1u;
            globalParams.subGridDimBits.x = levelParams->blockDimBits.x - 3u;
            globalParams.subGridDimBits.y = levelParams->blockDimBits.y - 3u;
            globalParams.subGridDimBits.z = levelParams->blockDimBits.z - 3u;
            *mapped = globalParams;
            NvFlowBufferTransient* globalTransient = NvFlowUploadBuffer_unmap(context, &ptr->globalBuffer);

            BrickExportCS_PassParams passParams = {};
            passParams.gParams = globalTransient;
            passParams.gLayerParams = layerTransient;
            passParams.gTable = density->sparseBuffer;
            passParams.densityIn = density->textureTransient;
            passParams.valueSampler = ptr->samplerLinear;
            passParams.bricksOut = brickTransient;

            NvFlowUint3 gridDim = {};
            gridDim.x = 1u;
            gridDim.y = bricksPerBlock;
            gridDim.z = batches[batchIdx].blockCount;
            BrickExportCS_addPassCompute(context, &ptr->brickExportCS, gridDim, &passParams);
        }

        const NvFlowUint64 copyBytes = sizeof(NvFlowUint) * (NV_FLOW_BRICK_HEADER_WORDS + NvFlowUint64(copyBricks) * NV_FLOW_BRICK_STRIDE_WORDS);
        NvFlowReadbackBuffer_copy(context, &ptr->readbackBuffer, copyBytes, brickTransient, nullptr);
    }

    ptr->readbacks.size = 0u;
    NvFlowUint activeCount = NvFlowReadbackBuffer_getActiveCount(context, &ptr->readbackBuffer);
    for (NvFlowUint activeIdx = 0u; activeIdx < activeCount; activeIdx++)
    {
        NvFlowUint64 numBytes = 0u;
        NvFlowGridRenderDataBrickReadback readback = {};
        readback.globalFrameCompleted = NvFlowReadbackBuffer_getCompletedGlobalFrame(context, &ptr->readbackBuffer, activeIdx);
        readback.data = (const NvFlowUint*)NvFlowReadbackBuffer_map(context, &ptr->readbackBuffer, activeIdx, nullptr, &numBytes);
        readback.count = numBytes / sizeof(NvFlowUint);
        ptr->readbacks.pushBack(readback);
    }

    bricksOut->buffer = brickTransient;
    bricksOut->readbacks = ptr->readbacks.data;
    bricksOut->readbackCount = ptr->readbacks.size;
}
