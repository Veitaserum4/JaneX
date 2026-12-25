// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "NvFlowContext.h"
#include "NvFlowExt.h"

struct BrickExport;

BrickExport* BrickExport_create(NvFlowContextInterface* contextInterface, NvFlowContext* context);

void BrickExport_destroy(NvFlowContext* context, BrickExport* ptr);

// Exports the density of the layers that ask for it; bricksOut is valid until
// the next call.
void BrickExport_execute(
    NvFlowContext* context,
    BrickExport* ptr,
    const NvFlowGridSimulateLayerParams* const* params,
    NvFlowUint64 paramCount,
    const NvFlowSparseTexture* density,
    NvFlowGridRenderDataBricks* bricksOut
);
