#pragma once

// Dynamic heightfield (water / terrain) exact ray intersection and high-speed particle CCD.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), src/heightmap.rs,
// commit 7164c3e; S17 coarse-level leap and far-edge fix from PR #126 (32d26ae / c70ea1f9).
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
// A height is not a distance, so sphere tracing needs a bound on the steepest slope.
// This query needs none. It walks the cells under the ray, skips 16x16 super-blocks and
// 4x4 blocks whose largest height lies below the ray, and solves the quadratic of each
// bilinear cell for the crossing (split at the parabola vertex, stable Citardauq roots,
// "above" state carried across cell seams).
//
// S17: on larger maps the maxima continue over 32x32, 64x64 and so on, up to half of the
// shorter side and at most MAX_COARSE = 8 levels. Where the ray stays above a 16x16 block
// all the way to its far side, leap() climbs to the largest coarse block that leaves the
// walk in the same state, so a ray over low ground jumps many 16x16 blocks at once and
// every hit keeps its bits. A "below" cache skips re-reading a bound the ray already
// reached without rising, and a "failed" cache skips coarse blocks already rejected.
//
// Sample (i, j) lies at origin + cell * (i, j), x from i and z from j. The map covers
// cell * (nx - 1) by cell * (nz - 1). There is no surface outside that rectangle: rays
// pass, and neither the sides nor the underside are walls.

#include "mphys/det_simd.hpp"
#include "mphys/math.hpp"

#include <cstddef>
#include <utility>
#include <cstdint>
#include <vector>

namespace mphys {

// Traversal counters of one query, for benchmarking against sphere tracing.
struct HeightfieldQueryStats {
    std::uint32_t cellsVisited = 0;    // bilinear cells whose quadratic was solved
    std::uint32_t blocksSkipped = 0;   // 4x4 / 16x16 blocks jumped over entirely
    std::uint32_t superBlocksSkipped = 0; // subset of blocksSkipped that were 16x16
    std::uint32_t boundReads = 0;      // block-maximum reads
    std::uint32_t heightReads = 0;     // height samples read (4 per visited cell)
    std::uint32_t steps = 0;           // DDA iterations
    std::uint32_t coarseLeaps = 0;     // S17: jumps over a coarse block (> 16 cells)
    std::uint32_t memoryReads() const { return boundReads + heightReads; }
};

struct HeightfieldHit {
    float t = 0.0f;        // raycast: origin + dir * t. segmentCCD: fraction along p0 -> p1
    float distance = 0.0f; // distance from the ray origin / from p0, in metres
    Vec3 position;         // point on the ray / segment centre path
    Vec3 surfacePoint;     // contact point on the surface (position lowered by the radius)
    Vec3 normal{0.0, 1.0, 0.0}; // analytic normal of the bilinear patch, pointing up
    int ix = 0;            // cell containing the hit
    int iz = 0;
    bool startedOverlapping = false; // segmentCCD: the particle already touched at p0
    HeightfieldQueryStats stats;
};

class HeightfieldCCD {
public:
    HeightfieldCCD() = default;

    // Allocates the height array, both pyramid levels and the coarse levels once. Returns false (and leaves
    // the object empty) for invalid input: fewer than 2 samples per axis, more than 2^26
    // samples, cell outside [1e-4, 1e4], origin or heights beyond 1e6, non-finite values.
    bool initialize(double originX, double originZ, double cell, int nx, int nz, const float* heights);
    // Same, sampling a function at every grid point.
    template <class F, class = decltype(std::declval<F&>()(0.0, 0.0))>
    bool initialize(double originX, double originZ, double cell, int nx, int nz, F&& height) {
        std::vector<float> tmp;
        if (!validShape(originX, originZ, cell, nx, nz)) { clear(); return false; }
        tmp.resize(static_cast<std::size_t>(nx) * static_cast<std::size_t>(nz));
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nx; ++i)
                tmp[static_cast<std::size_t>(j) * nx + i] =
                    static_cast<float>(height(originX + i * cell, originZ + j * cell));
        return initialize(originX, originZ, cell, nx, nz, tmp.data());
    }

    // Dynamic update: copies nx*nz heights and refreshes the pyramid in place, O(N), no
    // allocation. Returns false and keeps the previous state if any height is invalid.
    bool updateHeights(const float* heights, std::size_t count);
    template <class F, class = decltype(std::declval<F&>()(0.0, 0.0))>
    bool updateHeights(F&& height) {
        if (heights_.empty()) return false;
        // Validate first so a bad sample cannot leave a half-updated map.
        for (int j = 0; j < nz_; ++j)
            for (int i = 0; i < nx_; ++i) {
                const float h = static_cast<float>(height(originX_ + i * cell_, originZ_ + j * cell_));
                if (!validHeight(h)) return false;
            }
        for (int j = 0; j < nz_; ++j)
            for (int i = 0; i < nx_; ++i)
                heights_[static_cast<std::size_t>(j) * nx_ + i] =
                    static_cast<float>(height(originX_ + i * cell_, originZ_ + j * cell_));
        refreshMaxima();
        return true;
    }
    // Rebuilds both pyramid levels, the coarse levels, the global min/max and the max slope
    // from heights_. No allocation once initialize() has sized the levels.
    void refreshMaxima();
    // Direct access for callers that write heights themselves, then call refreshMaxima().
    // The caller must keep every value finite and within 1e6.
    std::vector<float>& heights() { return heights_; }
    const std::vector<float>& heights() const { return heights_; }

    bool empty() const { return heights_.empty(); }
    int nx() const { return nx_; }
    int nz() const { return nz_; }
    double cellSize() const { return cell_; }
    double originX() const { return originX_; }
    double originZ() const { return originZ_; }
    float minHeight() const { return low_; }
    float maxHeight() const { return high_; }
    // Largest gradient magnitude of the bilinear surface (used by the sphere-trace baseline
    // and by the conservative radius offset of segmentCCD).
    float maxSlope() const { return maxSlope_; }

    std::size_t heightBytes() const { return heights_.size() * sizeof(float); }
    std::size_t auxiliaryBytes() const {
        std::size_t n = level1_.size() + level2_.size();
        for (const auto& c : coarse_) n += c.size();
        return n * sizeof(float);
    }
    // S17: number of coarse levels above the 16x16 super-blocks (0..kMaxCoarse).
    int coarseLevels() const { return static_cast<int>(coarse_.size()); }
    std::size_t coarseBlocks(int level) const {
        return level >= 0 && level < coarseLevels() ? coarse_[static_cast<std::size_t>(level)].size() : 0;
    }
    static constexpr int kMaxCoarse = 8;
    // S17 verification / benchmark switch. false walks only the 16x16 and 4x4 bounds (the
    // S4 traversal); results are bit-identical either way. Default true.
    void setCoarseLeapEnabled(bool enabled) { leapEnabled_ = enabled; }
    bool coarseLeapEnabled() const { return leapEnabled_; }
    std::size_t level1Blocks() const { return level1_.size(); } // 4x4 blocks
    std::size_t level2Blocks() const { return level2_.size(); } // 16x16 super-blocks

    // Bilinear height. Outside the map the nearest edge is repeated. NaN if x or z is not finite.
    float sampleHeight(double x, double z) const;
    // Smooth normal from interpolated central differences (reference behaviour), +Y if not finite.
    Vec3 sampleNormal(double x, double z) const;
    // Analytic normal of the bilinear patch at (x, z), pointing up.
    Vec3 sampleBilinearNormal(double x, double z) const;

    // First point in [tMin, tMax] where the ray origin + dir * t passes from above the
    // surface to on or below it. dir need not be normalized; t is in units of |dir|.
    // A ray that starts or enters below the surface finds nothing until it comes out on
    // top. Returns false for non-finite rays, zero direction, tMin < 0 or not finite,
    // tMax < tMin. tMax may be infinite.
    bool raycast(const Vec3& origin, const Vec3& dir, float tMin, float tMax, HeightfieldHit& out,
                 HeightfieldQueryStats* stats = nullptr) const;

    // Particle of the given radius moving on the segment p0 -> p1. out.t is the fraction
    // of the segment. radius == 0 is the exact point crossing. radius > 0 lifts the surface
    // by radius * sqrt(1 + maxSlope^2), the largest vertical gap at which a sphere of that
    // radius can touch the surface, so contact is never missed (it may be reported slightly
    // early on gentle slopes when the global slope is much steeper elsewhere). A particle
    // already touching at p0 returns t = 0 with startedOverlapping = true.
    bool segmentCCD(const Vec3& p0, const Vec3& p1, float radius, HeightfieldHit& out,
                    HeightfieldQueryStats* stats = nullptr) const;

    // Conservative vertical clearance of a sphere of radius r: r * sqrt(1 + maxSlope^2).
    double radiusClearance(float radius) const;

    // Lipschitz sphere-tracing baseline on the same bilinear surface, for benchmarks.
    // Counts one height evaluation (4 sample reads) per step and per finite-difference tap.
    bool sphereTrace(const Vec3& origin, const Vec3& dir, float tMin, float tMax, int maxSteps,
                     float tolerance, HeightfieldHit& out, HeightfieldQueryStats* stats = nullptr) const;

    // S10: Branchless 4-lane bilinear height sampling, bit-identical to 4x sampleHeight().
    det::Float4 sampleHeightBatch4(det::Float4 x, det::Float4 z) const noexcept;
    // Arbitrary-N batch height sampling using loadPadded4 + storeMasked4 (0 heap allocs).
    void sampleHeightBatch(const float* xs, const float* zs, std::size_t count,
                           float* outHeights) const noexcept;

    // S10: 4-lane batch raycast with branchless SIMD AABB/height-envelope early skip and
    // noinline exact crossing path. Returns a 4-bit hitMask (bit i set iff lane i hit);
    // every hit is bit-identical to scalar raycast().
    std::uint32_t queryBatch4(const Vec3 origins[4], const Vec3 dirs[4], float tMin, float tMax,
                              HeightfieldHit outHits[4],
                              HeightfieldQueryStats* stats = nullptr) const noexcept;
    // Arbitrary-N batch raycast in groups of 4 with tail-lane repetition (0 heap allocs).
    void queryBatchRays(const Vec3* origins, const Vec3* dirs, std::size_t count,
                        float tMin, float tMax, HeightfieldHit* outHits,
                        std::uint8_t* outHitFlags) const noexcept;

private:
    static bool validShape(double originX, double originZ, double cell, int nx, int nz);
    static bool validHeight(float h);
    void clear();
    bool crossing(const Vec3& origin, const Vec3& dir, double tMin, double tMax, double yShift,
                  double& tHit, int& hitI, int& hitJ, HeightfieldQueryStats* stats) const;
    // S17: 0 = go on with the walk, 1 = landed at (t, i, j), 2 = left the map or the range.
    int leap(double u0, double v0, double du, double dv, double y0, double dy, double end, double t,
             int i, int j, std::size_t* failed, double& outT, int& outI, int& outJ,
             HeightfieldQueryStats& st) const;
    void locate(double x, double z, int& i, int& j, double& fx, double& fz) const;
    bool insideXZ(double x, double z) const;

    double originX_ = 0.0, originZ_ = 0.0, cell_ = 1.0;
    int nx_ = 0, nz_ = 0;
    std::vector<float> heights_;
    std::vector<float> level1_; // max over each 4x4 block of cells, far edges included
    std::vector<float> level2_; // max over each 16x16 super-block
    int l1Cols_ = 0, l2Cols_ = 0;
    std::vector<std::vector<float>> coarse_; // S17: maxima of 32, 64, ... cell blocks
    std::vector<int> coarseCols_;
    std::vector<int> coarseSize_;            // cells along an edge of each coarse level
    bool leapEnabled_ = true;
    float low_ = 0.0f, high_ = 0.0f;
    float maxSlope_ = 0.0f;
};

} // namespace mphys
