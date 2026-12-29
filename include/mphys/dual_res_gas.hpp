#pragma once

// F1: Dual-resolution 3D Eulerian fire / smoke aerodynamic solver.
//
// Ported from lejrimostfa/force-field-vfx-threejs (https://github.com/lejrimostfa/force-field-vfx-threejs),
// src/gas/{grid,params,fields,flow,sources,forces,advect,project,solver}.js.
//
// MIT License
//
// Copyright (c) 2026 lejrimostfa
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Design:
//   - Scalars (temperature, soot, dust, fuel) live on the full-resolution gas grid.
//     Velocity and pressure live on a grid with half the resolution per axis
//     (1/8 of the voxels), so the 3D pressure Poisson solve is about 8x cheaper.
//   - Fixed ping-pong pass chain. Every step starts and ends with the active
//     state in buffer 0 of each pair; buffers are never swapped or rebound.
//       gas: advect (forward) -> MacCormack correct -> sources
//       vel: advect -> sources -> curl -> confine -> divergence -> jacobi x N -> project
//   - Gas: RK2 backtrace + 8-corner-clamped MacCormack + speed-scaled subgrid
//     divergence-free turbulence baked once in init().
//     Velocity: semi-Lagrangian RK2 (MacCormack clamping would leave grid-aligned creases).
//   - Warm-started Jacobi (0.96 * previous pressure), free-slip sphere and floor,
//     open faces at zero pressure, vorticity confinement, buoyancy.
//   - Pure C++17, no third-party dependencies. All buffers are allocated in init();
//     step() performs 0 heap allocations. Transcendentals use the portable
//     det_simd scalar functions and every cell writes only its own output, so the
//     state is bit-identical for any WorkerPool thread count.

#include "mphys/scheduling.hpp"
#include "mphys/snapshot.hpp"

#include <cstdint>
#include <vector>

namespace mphys {

struct GasVec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

// Live tuning values. Defaults match src/gas/params.js and src/config.js.
struct DualResGasParams {
    float dt = 1.0f / 60.0f;

    // Beam (jet) from nozzle to target.
    GasVec3 nozzle{9.4f, 1.5f, 0.0f};
    GasVec3 target{-1.2f, 2.0f, 0.0f};
    float beamOn = 1.0f;
    float beamSpeed = 34.0f;
    float beamR0 = 0.3f;
    float beamR1 = 0.8f;

    // Spherical barrier the gas cannot enter.
    GasVec3 shieldC{-2.2f, 2.0f, 0.0f};
    float shieldR = 2.1f;
    float wrap = 42.0f;

    // Combustion and fire-to-smoke thermodynamics.
    float burnRate = 2.2f;
    float heat = 0.85f;
    float sootYield = 1.3f;
    float expansion = 1.5f;
    float cool = 1.1f;
    float sootFade = 0.45f;
    float dustFade = 0.35f;

    // Forces.
    float buoyancy = 2.8f;
    float weight = 0.0f;
    float drag = 0.7f;
    float wind = 8.0f;
    float push = 5.0f;
    float confine = 24.0f;
    float subgrid = 8.0f;
    float viscosity = 0.03f;
    float turbulence = 55.0f;

    // Solver controls.
    int jacobiIterations = 16;      // rounded up to even so the ping-pong ends in prs[1]
    float warmStart = 0.96f;        // pressure guess = warmStart * previous pressure
    bool macCormack = true;         // false: plain semi-Lagrangian gas advection (comparison only)
    bool sourcesEnabled = true;     // false: skip beam / combustion / thermodynamics / forces on gas and vel
};

struct DualResGasDesc {
    int nx = 64;  // full-resolution gas grid; each axis must be a positive multiple of 4
    int ny = 64;
    int nz = 64;
    GasVec3 worldMin{-12.0f, 0.0f, -6.0f};
    GasVec3 worldSize{24.0f, 12.0f, 12.0f};
    int flowSize = 48;
    int flowModes = 64;
};

// Read-only, zero-copy view of an interleaved 4-channel field. Index of cell (x, y, z):
// ((z * ny + y) * nx + x) * 4. Valid until the next non-const call that reallocates (init()).
struct GasFieldView {
    const float* data = nullptr;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    int channels = 4;
    std::size_t cellCount() const { return static_cast<std::size_t>(nx) * ny * nz; }
    const float* at(int x, int y, int z) const {
        return data + (static_cast<std::size_t>(z) * ny + y) * nx * 4 + static_cast<std::size_t>(x) * 4;
    }
};

// Per-step diagnostics (computed only when requested; never allocates).
struct GasDivergenceStats {
    double beforeProjection = 0.0;  // RMS of div(u) - expansion on fluid cells, velocity grid, before projection
    double afterProjection = 0.0;   // same, after projection
};

class DualResGasSolver {
public:
    DualResGasSolver() = default;

    // Allocates every buffer and bakes the noise and divergence-free flow textures.
    // Returns false (and leaves the solver uninitialised) for invalid dimensions.
    bool init(const DualResGasDesc& desc, const DualResGasParams& params = {});

    bool initialized() const { return nx_ > 0; }

    // One simulation step. pool == nullptr runs serially. Non-finite or negative dt is treated as 0.
    void step(WorkerPool* pool = nullptr);

    void reset();  // clears all fields, time and step counter; keeps baked textures

    DualResGasParams& params() { return params_; }
    const DualResGasParams& params() const { return params_; }

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int nz() const { return nz_; }
    int velNx() const { return hnx_; }
    int velNy() const { return hny_; }
    int velNz() const { return hnz_; }
    float time() const { return time_; }
    std::uint64_t stepCount() const { return steps_; }
    int effectiveJacobiIterations() const;

    // Active buffer indices. Always 0 after init(), reset() and step().
    int activeGasIndex() const { return 0; }
    int activeVelIndex() const { return 0; }
    int activePrsIndex() const { return 0; }

    // gas: r temperature, g soot, b dust, a fuel.
    GasFieldView gasView() const { return {gas_[0].data(), nx_, ny_, nz_, 4}; }
    // vel: xyz velocity (units / s), w expansion rate.
    GasFieldView velView() const { return {vel_[0].data(), hnx_, hny_, hnz_, 4}; }
    // prs: r pressure, g divergence, b solid flag.
    GasFieldView prsView() const { return {prs_[0].data(), hnx_, hny_, hnz_, 4}; }
    // Baked divergence-free flow texture decoded to float xyz in about [-1, 1] (size^3 * 3).
    const std::vector<float>& bakedFlow() const { return flowDecoded_; }
    int flowSize() const { return flowSize_; }

    // Raw IEEE-754 FNV-1a 64 state hash of gas[0], vel[0], prs[0], time and step count.
    std::uint64_t stateHash() const;

    // World position of a cell centre.
    GasVec3 gasCellWorld(int x, int y, int z) const;
    GasVec3 velCellWorld(int x, int y, int z) const;
    float gasCellSize() const { return hGas_; }
    float velCellSize() const { return hVel_; }

    // Test / coupling setters (write the active buffer 0).
    void setGas(int x, int y, int z, float temperature, float soot, float dust, float fuel);
    void setVelocity(int x, int y, int z, float vx, float vy, float vz);
    void setPressure(int x, int y, int z, float p);

    // RMS divergence diagnostics of the last step() (0 if not requested).
    const GasDivergenceStats& lastDivergence() const { return lastDiv_; }
    void setCollectDivergence(bool on) { collectDiv_ = on; }

    // Runs only the pressure solve on the current velocity (vel[0]) with the given
    // warm-start factor, leaving vel[0] projected and prs[0] holding the pressure.
    // jacobiIterations < 0 uses params. Returns RMS |div(u) - expansion| after projection.
    double projectOnly(float warmStart, int jacobiIterations = -1, WorkerPool* pool = nullptr);

    // RMS of div(u) - expansion over fluid velocity cells of vel[0].
    double divergenceRms() const;

    // Benchmark helper: times `iters` Jacobi sweeps on the half-resolution pressure grid and on a
    // full-resolution pressure grid with the same stencil (allocated on demand, outside step()).
    void benchmarkPressure(int iters, int repeats, double& halfMs, double& fullMs);

private:
    using Field = std::vector<float>;

    template <class F>
    void forCells(int count, WorkerPool* pool, F&& fn) const;

    int gi(int x, int y, int z) const { return ((z * ny_ + y) * nx_ + x) * 4; }
    int vi(int x, int y, int z) const { return ((z * hny_ + y) * hnx_ + x) * 4; }
    static int clampi(int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); }

    void sampleGasGrid(const float* f, int nx, int ny, int nz, float u, float v, float w, float out[4]) const;
    void sampleFlow(float wx, float wy, float wz, float period, float sx, float sy, float sz, float out[3]) const;
    float sampleNoise(float u, float v, float w, int channel) const;
    void beamAt(float wx, float wy, float wz, float& core, float& pulse, float& t, GasVec3& dir) const;
    void windAt(GasVec3& wind, GasVec3& ahead) const;
    float spongeAt(float u, float v, float w) const;
    bool solidAt(float wx, float wy, float wz) const;

    void backtrace(const float* vel, float u, float v, float w, float sizeX, float sizeY, float sizeZ, float dt,
                   float out[3]) const;
    void gasBacktrace(float u, float v, float w, float out[3]) const;

    void advectGasForward(WorkerPool* pool);
    void advectGasCorrect(WorkerPool* pool);
    void gasSources(WorkerPool* pool);
    void advectVel(WorkerPool* pool);
    void velSources(WorkerPool* pool);
    void curlPass(WorkerPool* pool);
    void confinePass(WorkerPool* pool);
    void divergencePass(float warm, WorkerPool* pool);
    void jacobiPass(const float* src, float* dst, int nx, int ny, int nz, float h, WorkerPool* pool);
    void projectPass(WorkerPool* pool);
    void solvePressure(float warm, int jacobi, WorkerPool* pool);
    double divergenceRmsOf(const float* vel) const;

    void bakeFlow(int modes);
    void bakeNoise();

    DualResGasDesc desc_{};
    DualResGasParams params_{};
    int nx_ = 0, ny_ = 0, nz_ = 0;
    int hnx_ = 0, hny_ = 0, hnz_ = 0;
    float hGas_ = 0.0f, hVel_ = 0.0f;
    float time_ = 0.0f;
    std::uint64_t steps_ = 0;

    Field gas_[2];
    Field gasTmp_;   // MacCormack forward-advected field (gasHat)
    Field vel_[2];
    Field prs_[2];
    Field curl_;
    std::vector<std::uint8_t> flowTex_;
    std::vector<float> flowDecoded_;
    std::vector<std::uint8_t> noiseTex_;
    int flowSize_ = 0;

    // Full-resolution pressure benchmark scratch (empty until benchmarkPressure()).
    Field fullPrs_[2];
    Field fullVel_;

    bool collectDiv_ = false;
    GasDivergenceStats lastDiv_{};
};

}  // namespace mphys
