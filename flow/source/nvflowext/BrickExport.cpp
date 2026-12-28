// SPDX-License-Identifier: BSD-3-Clause

#include "BrickExport.h"

#include "NvFlowArray.h"
#include "NvFlowDynamicBuffer.h"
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

    // the bricks' records, read back when the bricks themselves are not
    NvFlowReadbackBuffer recordReadback = {};
    NvFlowArray<NvFlowGridRenderDataBrickReadback, 8u> records;

    // the host's buffers, from their handles (NvFlowBrickExportParams::targetId)
    struct Target
    {
        NvFlowUint64 id;
        NvFlowUint64 used;
        NvFlowBuffer* buffer;
    };
    static const NvFlowUint maxTargets = 16u;
    NvFlowArray<Target> targets;
    NvFlowArray<NvFlowUint64> targetIds;
    NvFlowUint64 steps = 0u;

    // the last steps' block counts: more than any readback is late by
    static const NvFlowUint historySize = 8u;
    NvFlowUint history[historySize] = {};
    NvFlowUint historyIdx = 0u;

    // each brick's light as it was last found, and what light that was of
    NvFlowDynamicBuffer lights = {};
    NvFlowUint lightVersion = 1u;
    NvFlowArray<float> lightKey;
    NvFlowArray<float> lightKeyTmp;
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

    NvFlowDynamicBuffer_init(&ptr->contextInterface, context, &ptr->lights, eNvFlowBufferUsage_rwStructuredBuffer | eNvFlowBufferUsage_structuredBuffer, eNvFlowFormat_unknown, sizeof(NvFlowUint));

    NvFlowReadbackBuffer_init(&ptr->contextInterface, context, &ptr->readbackBuffer);
    NvFlowReadbackBuffer_init(&ptr->contextInterface, context, &ptr->recordReadback);

    return ptr;
}

void BrickExport_destroy(NvFlowContext* context, BrickExport* ptr)
{
    NvFlowReadbackBuffer_destroy(context, &ptr->readbackBuffer);
    NvFlowReadbackBuffer_destroy(context, &ptr->recordReadback);
    for (NvFlowUint i = 0u; i < ptr->targets.size; i++)
    {
        ptr->contextInterface.destroyBuffer(context, ptr->targets[i].buffer);
    }

    NvFlowDynamicBuffer_destroy(context, &ptr->lights);

    NvFlowUploadBuffer_destroy(context, &ptr->globalBuffer);
    NvFlowUploadBuffer_destroy(context, &ptr->layerBuffer);

    ptr->contextInterface.destroySampler(context, ptr->samplerLinear);

    BrickExportCS_destroy(context, &ptr->brickExportCS);
    BrickExportClearCS_destroy(context, &ptr->brickExportClearCS);

    delete ptr;
}

// The host's buffer of that id, imported at its first use; null: not to be had.
NvFlowBuffer* BrickExport_target(NvFlowContext* context, BrickExport* ptr, const NvFlowBrickExportParams* params)
{
    for (NvFlowUint i = 0u; i < ptr->targets.size; i++)
    {
        if (ptr->targets[i].id == params->targetId)
        {
            ptr->targets[i].used = ptr->steps;
            return ptr->targets[i].buffer;
        }
    }
    if (params->targetHandle == 0u || params->targetBytes < 65536u || !ptr->contextInterface.createBufferFromExternalHandle)
    {
        return nullptr;
    }
    // the one longest unused makes room (freed once the GPU is done with it)
    if (ptr->targets.size == BrickExport::maxTargets)
    {
        NvFlowUint oldest = 0u;
        for (NvFlowUint i = 1u; i < ptr->targets.size; i++)
        {
            oldest = ptr->targets[i].used < ptr->targets[oldest].used ? i : oldest;
        }
        ptr->contextInterface.destroyBuffer(context, ptr->targets[oldest].buffer);
        ptr->targets[oldest] = ptr->targets[ptr->targets.size - 1u];
        ptr->targets.size--;
    }
    NvFlowBufferDesc bufDesc = {};
    bufDesc.usageFlags = eNvFlowBufferUsage_rwStructuredBuffer | eNvFlowBufferUsage_structuredBuffer | eNvFlowBufferUsage_bufferCopySrc;
    bufDesc.format = eNvFlowFormat_unknown;
    bufDesc.structureStride = sizeof(NvFlowUint);
    bufDesc.sizeInBytes = params->targetBytes;
    NvFlowInteropHandle handle = {};
#if defined(_WIN32)
    handle.type = eNvFlowInteropHandleType_opaqueWin32;
#else
    handle.type = eNvFlowInteropHandleType_opaqueFd;
#endif
    handle.value = params->targetHandle;
    handle.resourceSizeInBytes = params->targetBytes;
    BrickExport::Target target = { params->targetId, ptr->steps, ptr->contextInterface.createBufferFromExternalHandle(context, &bufDesc, &handle) };
    if (target.buffer)
    {
        ptr->targets.pushBack(target);
    }
    return target.buffer;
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
    NvFlowReadbackBuffer_flush(context, &ptr->recordReadback);
    ptr->steps++;

    NvFlowBufferTransient* brickTransient = nullptr;
    NvFlowUint64 targetWritten = 0u;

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

        // The bricks go to a buffer of the host's, where it gives one.
        const NvFlowBrickExportParams* target = nullptr;
        for (NvFlowUint64 layerParamIdx = 0u; layerParamIdx < paramCount && !target; layerParamIdx++)
        {
            if (params[layerParamIdx]->brickExport.enabled && params[layerParamIdx]->brickExport.targetId != 0u)
            {
                target = &params[layerParamIdx]->brickExport;
            }
        }
        NvFlowBuffer* targetBuffer = target ? BrickExport_target(context, ptr, target) : nullptr;
        targetWritten = targetBuffer ? target->targetId : 0u;
        NvFlowUint maxBricks = worstBricks;
        if (targetBuffer)
        {
            const NvFlowUint64 room = (target->targetBytes / sizeof(NvFlowUint) - NV_FLOW_BRICK_HEADER_WORDS) / NV_FLOW_BRICK_STRIDE_WORDS;
            maxBricks = room < maxBricks ? NvFlowUint(room) : maxBricks;
        }

        // The bricks used are the first ones of the buffer, but only the GPU
        // knows how many: copy back what the newest finished step held and
        // room to grow. A step that held more says so in its header.
        NvFlowUint copyBricks = worstBricks;
        NvFlowReadbackBuffer* counted = targetBuffer ? &ptr->recordReadback : &ptr->readbackBuffer;
        NvFlowUint activeCount = NvFlowReadbackBuffer_getActiveCount(context, counted);
        NvFlowUint64 lastCompleted = ptr->contextInterface.getLastGlobalFrameCompleted(context);
        for (NvFlowUint activeIdx = activeCount; activeIdx > 0u; activeIdx--)
        {
            if (NvFlowReadbackBuffer_getCompletedGlobalFrame(context, counted, activeIdx - 1u) <= lastCompleted)
            {
                auto mapped = (const NvFlowUint*)NvFlowReadbackBuffer_map(context, counted, activeIdx - 1u, nullptr, nullptr);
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
        auto getTransient = [&](NvFlowUint64 bytes) {
            bufDesc.sizeInBytes = 65536u;
            while (bufDesc.sizeInBytes < bytes)
            {
                bufDesc.sizeInBytes *= 2u;
            }
            return ptr->contextInterface.getBufferTransient(context, &bufDesc);
        };
        brickTransient = targetBuffer ? ptr->contextInterface.registerBufferAsTransient(context, targetBuffer) :
            getTransient(sizeof(NvFlowUint) * (NV_FLOW_BRICK_HEADER_WORDS + NvFlowUint64(worstBricks) * NV_FLOW_BRICK_STRIDE_WORDS));
        NvFlowBufferTransient* recordTransient = getTransient(sizeof(NvFlowUint) * (NV_FLOW_BRICK_HEADER_WORDS + NvFlowUint64(worstBricks) * NV_FLOW_BRICK_RECORD_WORDS));

        for (NvFlowBufferTransient* cleared : { brickTransient, recordTransient })
        {
            BrickExportClearCS_PassParams passParams = {};
            passParams.bricksOut = cleared;
            BrickExportClearCS_addPassCompute(context, &ptr->brickExportClearCS, NvFlowUint3{ 1u, 1u, 1u }, &passParams);
        }

        NvFlowUint lightSteps = 1u;
        ptr->lightKeyTmp.size = 0u;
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
                layerParams.glowContrast = src->glowContrast;
                layerParams.glowScale = src->glowScale;
                layerParams.glowMaximum = src->glowMaximum;
                lightSteps = src->lightSteps > lightSteps ? src->lightSteps : lightSteps;
                for (float value : { layerParams.extinctionPerCell, src->toSun.x, src->toSun.y, src->toSun.z, src->up.x, src->up.y, src->up.z })
                {
                    ptr->lightKeyTmp.pushBack(value);
                }
            }
            mappedLayer[layerParamIdx] = layerParams;
        }
        NvFlowBufferTransient* layerTransient = NvFlowUploadBuffer_unmap(context, &ptr->layerBuffer);

        // Bricks are known by their places in the texture: another one, or another
        // light (a sun that moves is let go a little way), is another version.
        for (NvFlowUint value : { levelParams->dim.x, levelParams->dim.y, levelParams->dim.z })
        {
            ptr->lightKeyTmp.pushBack(float(value));
        }
        NvFlowBool32 isSameLight = ptr->lightKey.size == ptr->lightKeyTmp.size;
        for (NvFlowUint64 i = 0u; isSameLight && i < ptr->lightKey.size; i++)
        {
            isSameLight = fabsf(ptr->lightKey[i] - ptr->lightKeyTmp[i]) <= 0.01f * fabsf(ptr->lightKey[i]) + 1e-6f;
        }
        if (!isSameLight)
        {
            ptr->lightVersion++;
            ptr->lightKey.size = 0u;
            for (NvFlowUint64 i = 0u; i < ptr->lightKeyTmp.size; i++)
            {
                ptr->lightKey.pushBack(ptr->lightKeyTmp[i]);
            }
        }
        NvFlowUint64 places = 1u;
        places *= (levelParams->dim.x + levelParams->blockDimLessOne.x) >> levelParams->blockDimBits.x;
        places *= (levelParams->dim.y + levelParams->blockDimLessOne.y) >> levelParams->blockDimBits.y;
        places *= (levelParams->dim.z + levelParams->blockDimLessOne.z) >> levelParams->blockDimBits.z;
        NvFlowDynamicBuffer_resize(context, &ptr->lights, lightSteps > 1u ? places * bricksPerBlock * NV_FLOW_BRICK_LIGHT_WORDS * sizeof(NvFlowUint) : 65536u);
        NvFlowBufferTransient* lightTransient = NvFlowDynamicBuffer_getTransient(context, &ptr->lights);

        NvFlowDispatchBatches batches;
        NvFlowDispatchBatches_init(&batches, levelParams->numLocations);
        for (NvFlowUint64 batchIdx = 0u; batchIdx < batches.size; batchIdx++)
        {
            auto mapped = (BrickExportCS_GlobalParams*)NvFlowUploadBuffer_map(context, &ptr->globalBuffer, sizeof(BrickExportCS_GlobalParams));
            BrickExportCS_GlobalParams globalParams = {};
            globalParams.blockIdxOffset = batches[batchIdx].blockIdxOffset;
            globalParams.maxBricks = maxBricks;
            globalParams.targetId = targetBuffer ? NvFlowUint(target->targetId) : 0u;
            globalParams.step = NvFlowUint(ptr->steps);
            globalParams.lightSteps = lightSteps;
            globalParams.lightVersion = ptr->lightVersion;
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
            passParams.recordsOut = recordTransient;
            passParams.lightInOut = lightTransient;

            NvFlowUint3 gridDim = {};
            gridDim.x = 1u;
            gridDim.y = bricksPerBlock;
            gridDim.z = batches[batchIdx].blockCount;
            BrickExportCS_addPassCompute(context, &ptr->brickExportCS, gridDim, &passParams);
        }

        if (targetBuffer)
        {
            const NvFlowUint64 copyBytes = sizeof(NvFlowUint) * (NV_FLOW_BRICK_RECORD_HEADER_WORDS + NvFlowUint64(copyBricks) * NV_FLOW_BRICK_RECORD_WORDS);
            NvFlowReadbackBuffer_copy(context, &ptr->recordReadback, copyBytes, recordTransient, nullptr);
        }
        else
        {
            const NvFlowUint64 copyBytes = sizeof(NvFlowUint) * (NV_FLOW_BRICK_HEADER_WORDS + NvFlowUint64(copyBricks) * NV_FLOW_BRICK_STRIDE_WORDS);
            NvFlowReadbackBuffer_copy(context, &ptr->readbackBuffer, copyBytes, brickTransient, nullptr);
        }
    }

    auto collect = [&](NvFlowReadbackBuffer* buffer, NvFlowArray<NvFlowGridRenderDataBrickReadback, 8u>& readbacks) {
        readbacks.size = 0u;
        NvFlowUint activeCount = NvFlowReadbackBuffer_getActiveCount(context, buffer);
        for (NvFlowUint activeIdx = 0u; activeIdx < activeCount; activeIdx++)
        {
            NvFlowUint64 numBytes = 0u;
            NvFlowGridRenderDataBrickReadback readback = {};
            readback.globalFrameCompleted = NvFlowReadbackBuffer_getCompletedGlobalFrame(context, buffer, activeIdx);
            readback.data = (const NvFlowUint*)NvFlowReadbackBuffer_map(context, buffer, activeIdx, nullptr, &numBytes);
            readback.count = numBytes / sizeof(NvFlowUint);
            readbacks.pushBack(readback);
        }
    };
    collect(&ptr->readbackBuffer, ptr->readbacks);
    collect(&ptr->recordReadback, ptr->records);

    bricksOut->buffer = brickTransient;
    bricksOut->readbacks = ptr->readbacks.data;
    bricksOut->readbackCount = ptr->readbacks.size;
    bricksOut->records = ptr->records.data;
    bricksOut->recordCount = ptr->records.size;

    // Targets not used lately are let go, so that their memory can be.
    for (NvFlowUint i = 0u; i < ptr->targets.size;)
    {
        if (!anyEnabled || ptr->steps - ptr->targets[i].used > 12u)
        {
            ptr->contextInterface.destroyBuffer(context, ptr->targets[i].buffer);
            ptr->targets[i] = ptr->targets[ptr->targets.size - 1u];
            ptr->targets.size--;
        }
        else
        {
            i++;
        }
    }
    ptr->targetIds.size = 0u;
    for (NvFlowUint i = 0u; i < ptr->targets.size; i++)
    {
        ptr->targetIds.pushBack(ptr->targets[i].id);
    }
    bricksOut->targetIds = ptr->targetIds.data;
    bricksOut->targetIdCount = ptr->targetIds.size;
    bricksOut->targetWritten = targetWritten;
}
