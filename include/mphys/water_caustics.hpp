#pragma once

// S6: zero-copy read-only water surface / bed export views and an optional lightweight
// CPU caustics operator, bridging S4 (HeightfieldCCD) and ShallowWater2D with the
// rendering side (which consumes the views; no rendering code lives here).
//
// The caustics operator is ported from symplect3d (https://github.com/tuzuminami/symplect3d),
// src/caustics.rs, PR #56 (commit e0eeaa7, merged in 7164c3e).
// MIT License
//
// Copyright (c) 2026 tuzumi minami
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
// Caustics model: a regular lattice of sun beams (four per receiver cell, four points of
// the solar disc) hits the water surface, is refracted once (Snell, with the Fresnel
// transmittance), travels down to the bed and splats its flux onto 3x3 receiver cells with
// quadratic B-spline weights. The same beams also pass through flat water at the mean
// surface level; the output is the ratio wavy / calm, which divides out the bed slope and
// the pattern a stretched lattice leaves on the cells (grid Moire), so calm water gives 1.
// Not modelled: a second refraction or reflection, wave shadows, absorption, scattering.

#include "mphys/heightfield_ccd.hpp"
#include "mphys/shallow_water.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace mphys {

// ---------------------------------------------------------------------------------------
// Read-only views. Non-owning: the pointers stay valid while the owner lives and keeps its
// size. Sample (i, j) is at (originX + i * cellSize, originZ + j * cellSize), index
// j * stride + i. All buffers are float32, row-major, directly uploadable to a texture or
// bindable as a storage buffer.
// ---------------------------------------------------------------------------------------
struct HeightfieldReadView {
    const float* data = nullptr;
    int width = 0;    // samples along x
    int depth = 0;    // samples along z
    int stride = 0;   // floats between consecutive rows (>= width)
    float cellSize = 0.0f;
    double originX = 0.0;
    double originZ = 0.0;
    bool valid() const { return data != nullptr && width > 0 && depth > 0; }
    float at(int i, int j) const { return data[static_cast<std::size_t>(j) * stride + i]; }
};

// Water surface height, its gradient (dh/dx, dh/dz), its unit normal (-gx, 1, -gz)/|.| and
// the bed. Gradient and normal share the layout of surfaceHeights. Bed may be a full grid
// (same layout) or absent (data == nullptr, constantBed holds the flat bed height).
struct WaterSurfaceReadView {
    HeightfieldReadView surfaceHeights;
    const float* gradientX = nullptr;
    const float* gradientZ = nullptr;
    const float* normalX = nullptr;
    const float* normalY = nullptr;
    const float* normalZ = nullptr;
    HeightfieldReadView bedHeights;
    float constantBed = 0.0f;
    bool hasBedGrid() const { return bedHeights.valid(); }
    float bedAt(int i, int j) const { return hasBedGrid() ? bedHeights.at(i, j) : constantBed; }
};

// Zero-copy accessors of the S4 heightfield: the height pointer is the internal array.
HeightfieldReadView heightfieldReadView(const HeightfieldCCD& field);

// ---------------------------------------------------------------------------------------
// Owner of the derived gradient / normal (and, for double sources, float32) buffers.
// All buffers are allocated in configure()/bind(); refresh() updates them in place, O(N),
// and never allocates.
// ---------------------------------------------------------------------------------------
class WaterSurfaceExport {
public:
    WaterSurfaceExport() = default;

    // Allocates buffers for a width x depth sample grid. Returns false for invalid shapes.
    bool configure(double originX, double originZ, double cellSize, int width, int depth);
    // Configures from the S4 field and binds it as the (zero-copy) surface source.
    bool bindHeightfield(const HeightfieldCCD& field);
    // Configures from a ShallowWater2D grid (cell-centred samples at ((i + 0.5) dx, (j + 0.5) dx),
    // origin 0) and binds it; refresh() converts its double heights to the float32 buffer.
    bool bindShallowWater(const ShallowWater2D& water);

    // Bed: a non-owning grid with the same width/depth (float32), or a constant height.
    bool setBed(const float* bed, int stride = 0);
    bool setBed(const HeightfieldCCD& bed);
    void setConstantBed(float height);

    // Recomputes gradient and normal (and the float32 copy for ShallowWater2D) in place.
    // Returns false if the bound source changed size or holds non-finite values (the
    // previous derived buffers are kept in that case).
    bool refresh();

    WaterSurfaceReadView view() const;
    bool configured() const { return width_ > 0; }
    int width() const { return width_; }
    int depth() const { return depth_; }
    std::size_t bufferBytes() const;

private:
    const float* surfaceData(int& stride) const;
    bool refreshFrom(const float* h, int stride);

    double originX_ = 0.0, originZ_ = 0.0, cell_ = 1.0;
    int width_ = 0, depth_ = 0;
    const HeightfieldCCD* field_ = nullptr;
    const ShallowWater2D* shallow_ = nullptr;
    std::vector<float> surfaceCopy_; // only used for ShallowWater2D
    std::vector<float> gx_, gz_, nx_, ny_, nz_;
    const float* bed_ = nullptr;
    int bedStride_ = 0;
    float constantBed_ = 0.0f;
};

// ---------------------------------------------------------------------------------------
// Caustics output view: receiver cell (ix, iz) has its centre at
// origin + (ix + 0.5, iz + 0.5) * cellSize, index iz * width + ix.
// ---------------------------------------------------------------------------------------
struct CausticsReadView {
    const float* intensity = nullptr; // wavy / calm, 1 = same light as under flat water
    int width = 0;
    int depth = 0;
    float cellSize = 0.0f;
    double originX = 0.0;
    double originZ = 0.0;
    float minVal = 0.0f;
    float maxVal = 0.0f;
    bool valid() const { return intensity != nullptr && width > 0 && depth > 0; }
};

struct CausticsConfig {
    double originX = 0.0;
    double originZ = 0.0;
    double cellSize = 0.05;
    int width = 64;  // receiver cells along x
    int depth = 64;  // receiver cells along z
    float ior = 1.333f;
    Vec3 sunDirection{0.0, 1.0, 0.0}; // toward the sun, need not be normalized
    int threads = 1;                 // worker threads incl. the caller; pool built in configure()
    int maxBands = 64;               // upper bound on strip count (memory)
    // Upper bound on the beam lattice; exceeding it fails the evaluation (output = 1).
    std::size_t maxLatticeCells = std::size_t(1) << 24;
};

class CausticsFieldCPU {
public:
    CausticsFieldCPU() = default;
    ~CausticsFieldCPU();
    CausticsFieldCPU(const CausticsFieldCPU&) = delete;
    CausticsFieldCPU& operator=(const CausticsFieldCPU&) = delete;

    // Validates the config and preallocates every buffer and worker thread. Returns false
    // (and leaves the object unconfigured) for invalid input.
    bool configure(const CausticsConfig& cfg);
    bool configured() const { return cfg_.width > 0 && !intensity_.empty(); }
    const CausticsConfig& config() const { return cfg_; }

    // Changes light / IOR without allocating. The calm baseline is recomputed on the next
    // evaluate() only if the light, the IOR or the bed changed. Returns false for invalid input.
    bool setSunDirection(const Vec3& towardSun);
    bool setIor(float ior);
    // Marks the cached calm baseline stale (call after changing an external bed grid in place).
    void invalidateCalmBaseline() { calmDirty_ = true; }

    // Full evaluation from an exported water view: wavy and calm accumulation, ratio,
    // min/max. threadsOverride > 0 replaces cfg.threads (clamped to the pool size).
    // Returns false if the view is invalid or the light moves too far sideways; the
    // intensity is then filled with 1.
    bool evaluate(const WaterSurfaceReadView& water, int threadsOverride = 0);

    CausticsReadView view() const;
    const std::vector<float>& intensity() const { return intensity_; }
    const std::vector<float>& wavySums() const { return wavy_; }
    const std::vector<float>& calmSums() const { return calm_; }
    float meanLevel() const { return level_; }
    int bandCount() const { return bands_; }
    int workerThreads() const { return static_cast<int>(workers_.size()) + 1; }
    std::uint64_t calmBaselineUpdates() const { return calmUpdates_; }
    std::size_t bufferBytes() const;

private:
    struct Sun {
        Vec3 toward{0.0, 1.0, 0.0};
        float flatFlux = 0.0f;
        double flatRunX = 0.0, flatRunZ = 0.0;
    };
    struct Reach {
        long long x0 = 0, x1 = 0, z0 = 0, z1 = 0;
        long long back = 0, forward = 0;
    };
    struct Sampler;

    bool buildSuns();
    void stopPool();
    void runBands(int threads);
    void bandJob(int band);
    void workerLoop(int index);
    void mergeAndNormalize(int threads);
    void mergeRows(int firstThread, int threads);
    void dispatch(int threads, int kind);
    void joinWorkers();
    void fillOnes();

    CausticsConfig cfg_;
    Sun suns_[4];
    float level_ = 0.0f;
    int bands_ = 0;
    bool calmDirty_ = true;
    bool calmPass_ = true;
    std::uint64_t bedHash_ = 0;
    std::uint64_t calmUpdates_ = 0;
    bool lastOk_ = false;

    WaterSurfaceReadView water_;
    Sampler* sampler_ = nullptr; // points to samplerStorage_
    alignas(16) unsigned char samplerStorage_[256];

    std::vector<float> intensity_, wavy_, calm_;
    std::vector<float> stripCalm_;          // calm accumulation per strip (maxBands * cells)
    std::vector<float> stripWavy_;          // wavy accumulation per strip
    std::vector<int> stripFirst_, stripLast_;
    std::vector<unsigned char> stripOk_;
    Reach reach_;
    float dark_ = 0.0f;
    float minVal_ = 1.0f, maxVal_ = 1.0f;

    // Persistent worker pool (created in configure, joined in the destructor).
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable workCv_, doneCv_;
    std::uint64_t generation_ = 0;
    int activeWorkers_ = 0;
    int pending_ = 0;
    int jobKind_ = 0; // 0 bands, 1 merge rows
    bool stop_ = false;
};

} // namespace mphys
