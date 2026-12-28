# NVIDIA Flow SDK

## Getting Started

Platforms supported: Windows, Linux, Linux ARM64


## Building the SDK

### Build Requirements

Windows: Visual Studio 2017 and higher. VsWhere will select the latest version.

Linux: GMake

After cloning this repository onto your local drive:

### Windows
```bat
cd flow
.\build.bat
```
To run Flow editor: `_build\windows-x86_64\release\nvfloweditor.exe` (release), `_build\windows-x86_64\debug\nvfloweditor.exe` (debug) 

### Linux
```sh
cd flow
./build.sh
```
To run Flow editor: `_build/linux-x86_64/release/nvfloweditor` (release), `_build/linux-x86_64/debug/nvfloweditor` (debug) 

Note: If build fails, might need to install xrandr-dev. On Ubuntu:
```sh
sudo apt install libxrandr-dev
```

## Documentation

The documentation is available on [GitHub Pages](https://nvidia-omniverse.github.io/PhysX/flow/index.html).

## Acknowledgements

This depot references packages of third party open source software copyright their respective owners.
For copyright details, please refer to the license files included in the packages.


| Software              | Copyright Holder                                  | Package |
| --------------------- | ------------------------------------------------- | ------- |
| DXC                   | Microsoft Corporation                             | dxc     |
| GLFW                  | Marcus Geelnard and Camilla Löwy                  | glfw    |
| Dear ImGui            | Omar Cornut                                       | imgui   |
| Premake               | Jason Perkins and individual contributors         | premake |
| Slang                 | Carnegie Mellon University and NVIDIA Corporation | slang   |
| Visual Studio Locator | Microsoft Corporation                             | VsWhere |


## JaneX: Flow for path tracers

This fork extends Flow 2.2 for renderers that march its smoke and fire themselves, such as
OpenRemix. Everything is opt-in: with the parameters left at their defaults the simulation
does what NVIDIA's does. One exception: a grid that runs out of blocks (past three quarters
of `maxLocations`) lets go of those with the least smoke and heat, where Flow 2.2 refused new
ones and cut new emitters off.

### Brick export (`NvFlowGridSimulateLayerParams::brickExport`)

Instead of NanoVDB grids, only the 8x8x8 bricks that hold something to see are read back, four
bytes a cell: smoke, temperature, and how much of the sun and the sky reaches the cell through
the smoke. Finding, lighting and packing them is one compute pass.

* Results: `NvFlowGridRenderData::bricks`.
* Layout: `include/nvflowext/shaders/NvFlowBrickExportParams.h`.
* CPU reader, one header without other dependencies: `include/nvflowext/NvFlowBrickVolume.h`.
* When a step holds more bricks than the readback had room for, `NvFlowBricks_count` says it is
  not complete. Keep showing the previous one; the next has room.
* `targetId`, `targetHandle`, `targetBytes`: write the bricks into a buffer of the host's, on
  another device of the same GPU, instead of reading them back. Only a record of 64 bytes a brick
  (`NvFlowBrickRecords_*`: its place, its smoke, a histogram of its heat) comes back. A handle is
  needed when `bricks.targetIds` does not list the target; `bricks.targetWritten` says whether
  the step wrote it (one with nothing to show does not).
* `fuelDarkening` makes gas that has yet to burn glow less, so that a flame is the sheet where
  fuel burns, not a solid lump. Negative, for a layer that does not burn (`burnPerTemp` 0): the
  bricks tell fuel over smoke in place of the temperature, so that smoke can carry a colour.

Turn `nanoVdbExport.enabled` off when using it: moving those grids was most of Flow's GPU time.

### Many emitters, small grids

* Plain sphere emitters are applied together, one dispatch for all blocks, in the order they are
  given: hundreds of sprites cost about what a dozen did.
* `NvFlowGridDesc::maxLocationsGrown`: the grid starts with `maxLocations` blocks, grows up to
  this many in the step that needs them, before anything is refused, and shrinks after ten
  seconds of little use. Its contents move along. Call `setResourceMinLifetime` on the grid and on
  the device (they pool separately) with a few steps, or the old textures stay for 60.
* `NvFlowDeviceDesc::computeQueue`: a compute queue, where the device has one.

### Solver options

| Parameter | |
|---|---|
| `vorticity.isotropic` | Curl over the whole 2x2x2 neighbourhood, and no force where its gradient is only noise. Without it, a strong force prints streaks along the grid's axes. |
| `vorticity.gridFilter` | Removes velocities that alternate from cell to cell, which the pressure solver cannot see. |
| `vorticity.turbulenceForce`, `turbulenceSize`, `turbulenceRate`, `turbulence*Mask` | Divergence free curl noise that stirs the hot gas and the smoke. |
| `advection.cubicDensity`, `cubicVelocity`, `cubicSharpness` | Clamped cubic interpolation in one pass, in place of the two pass MacCormack correction and its stripes one cell wide. |
| `summaryAllocate.neighborReach` | Seconds. Allocates only the neighbours that what is in a block could enter this soon, not all six: about a fifth fewer blocks for an explosion at 0.1. |

A good start: all three switches on, `vorticity.forceScale` 5, `turbulenceForce` 1000 for an
explosion (`turbulenceSize` 80) or 900 for a fire (`turbulenceSize` 20), in centimetres.

### Measured

GPU time a step, mean of 210 steps at 60 a second, `flow/bench` on a NVIDIA GeForce RTX 5070.
Bricks include the smoke's lighting, which NanoVDB leaves to the renderer.

| Scene | Flow 2.2, NanoVDB | JaneX | Read back |
|---|---|---|---|
| Explosion, 4 cm cells | 0.92 ms | 0.40 ms | 13.6 MB to 1.6 MB |
| Fire, 2 cm cells | 0.60 ms | 0.24 ms | 8.1 MB to 0.7 MB |

Video memory goes by `NvFlowGridDesc::maxLocations`, taken at the start: about 0.36 MB a block.
An explosion of 2 m at 4 cm fills 100 to 200 blocks.

### Shaders ready to use

`prebuilt/vulkan-shaders.tar.xz` holds the headers that `nvflowshadertool` makes for Vulkan (SPIR-V and binding
layouts), for builds that cannot run it, such as a cross build. `python3 flow/prebuilt/pack.py --check` tells whether
they match the shaders.

### Benchmark

`bench/build.py` builds Flow and a headless benchmark on Linux without packman or premake:

```sh
python3 flow/bench/build.py --slang <slang release folder> --out <folder>
<folder>/nvflowbench explosion frames=240 passes=1 shots=20,45,110 out=explosion
```

It runs fixed scenes (`explosion`, `fire`, `plume`) with a fixed time step, prints GPU times and
writes stills. The keys are listed at the top of `bench/main.cpp`.
