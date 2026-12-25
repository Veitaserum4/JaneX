# Changelog

## [2.2.0-janex.1] - 2026-12-25

* Brick export: visible bricks only, four bytes a cell, lit by the sun and the sky.
* Isotropic vorticity confinement, grid frequency filter and curl noise turbulence.
* Clamped cubic advection of density and velocity.
* Headless benchmark that builds without packman.
* Block pool: when nearly full, the faintest blocks are dropped first, so new emitters are never cut off.
* `NvFlowSummaryAllocateParams::neighborReach`: allocate only the neighbors the smoke is about to enter.
* Brick export: the readback grows with sudden new blocks instead of being cut short.

## [2.2.0] - 2025-03-10

* Better interpolation in point emitter.
* Texture Emitter SDF.
* NanoVDB RGB export.
* Persistent voxelization context.
* Support for AABB on velocity voxelization.
* Support for FP32 precision mode.
* Voxelization CUDA interop support.
* Support for computing speed in NanoVDB emitter.
* Vec4 interpolation support.
* Support for computing speed in NanoVDB emitter.
* Support for debug volume to run before shadow.
* Dense SDF to NanoVDB.
* Sphere emitter trace support.
* NanoVDB readback lite when interop enabled but readback disabled.

## [2.1.0] - 2024-05-30

* Fixes in point emitter:
  * Reduce flickering and artifacts when restreaming the same points.
  * Smoother level transitions.
* Force clear on rescale parameter. If cell size is changed, clear instead of migrating.
* Flow LOD layer support.
* UsdVol support. Vec4 NanoVDB support. Reduce NanoVDB emitter VRAM usage.
* Support for aliasing resources.
* Flow shaders are compiled by the Slang compiler. DXC replaced FXC.

## [2.0.2] - 2022-10-31

* Initial Flow 2.0.2 SDK Docs creation.
