# Simulation Kernel Benchmark & Bit-Exact Determinism Gate

Ported from [tuzuminami/symplect3d](https://github.com/tuzuminami/symplect3d) PR #72 (`13f59e6`, MIT License).

## Immutable Scene Convention

Every kernel in `tools/kernel_bench_scenes.hpp` is a fixed, self-contained small scene.
**Once committed, existing kernel names, parameters, and initial states must never be changed** so that timings and 64-bit raw IEEE-754 state hashes remain comparable across commits.
To benchmark a new solver or scenario, append a new kernel name rather than modifying an existing one.

## Kernels

| Kernel | Solver | Unit | Multi-threaded |
|---|---|---|---|
| `banded_cloth` | `BandedClothSim` (32x32 + wind) | `vertex` | Yes (`WorkerPool`) |
| `banded_strand` | `BandedStrandSim` (32x32 + fiber drag) | `vertex` | Yes (`WorkerPool`) |
| `falling_leaves` | `FallingLeaves` (128 maple leaves + wind/ground) | `leaf` | Yes (`WorkerPool`) |
| `shallow_water` | `ShallowWater2D` (64x64 finite-volume) | `cell` | No |
| `pbmpm2d` | `PbMpm2D` (48x48 Liquid/Elastic/Sand + collider) | `particle` | No |
| `heightfield_ccd` | `HeightfieldCCD` (64x64 + 256 raycasts + 256 CCD sweeps) | `query` | No |
| `water_caustics` | `WaterSurfaceExport` + `CausticsFieldCPU` (64x64 strips) | `cell` | Yes (strip pool) |
| `softbody_plasticity` | `XPBDTetSoftBody` (320 tets, P5 plasticity) | `tet` | No |
| `cloth_untangle` | `BandedClothSim` (16x16, P6 GIA untangle) | `vertex` | Yes (`WorkerPool`) |

## Usage

### Run `kernel_bench` directly
```bash
./build/kernel_bench --list
./build/kernel_bench --items banded_cloth,water_caustics --steps 20 --threads 4
```

### Dual-build comparison & determinism gate (`scripts/bench.py`)
```bash
# Same-build A/A noise baseline
python3 scripts/bench.py --bin ./build/kernel_bench --noise --rounds 5 --threads 1 2 4

# Compare baseline vs candidate build with alternating round order
python3 scripts/bench.py \
  --baseline /path/to/old/kernel_bench \
  --bin ./build/kernel_bench \
  --rounds 5 --threads 1 2 4 \
  --json results/bench.json --csv results/bench.csv
```

Any state hash mismatch across builds or thread counts prints `RESULT CHANGED` and exits with code `1`.
Kernels present in only one build are reported as `only_in` and do not fail the gate.

### Android `arm64-v8a` cross-compile
```bash
cmake -S . -B build-android \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DCMAKE_BUILD_TYPE=Release -DMPHYS_BUILD_TESTS=OFF
cmake --build build-android --target kernel_bench -j
adb push build-android/kernel_bench /data/local/tmp/
adb shell /data/local/tmp/kernel_bench --threads 4
```
