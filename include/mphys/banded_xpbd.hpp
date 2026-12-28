#pragma once

// Banded direct XPBD solver for chains of particles, shared by cloth yarns and 1D strands.
//
// Ported from the yarn / cloth / strand kernels of symplect3d (https://github.com/tuzuminami/symplect3d).
//
// MIT License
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

#include "mphys/cloth_untangle.hpp"
#include "mphys/fiber_drag.hpp"
#include "mphys/simd_neon.hpp"
#include "mphys/snapshot.hpp"

#include <cstdint>
#include <vector>

namespace mphys {

class WorkerPool;

// Four chains are solved in lockstep. The width is fixed so that the result does not
// depend on the host or on the number of threads.
constexpr int kBandedLanes = 4;
// Smallest compliance as a multiple of the inverse vertex mass. Below it, rounding can
// cancel the pivots of a chain held at both ends.
constexpr float kBandedMinCompliance = 1e-4f;

// Name of the backend used by the banded solver on this build.
const char* bandedBackendName(bool useNeon);

struct alignas(16) Lane4 {
    float v[kBandedLanes] = {0.0f, 0.0f, 0.0f, 0.0f};
};

struct Lane4x3 {
    Lane4 x, y, z;
};

// Four chains of equal node count. Unused lanes keep invMass = 0 and are left alone.
class BandedChainBatch {
public:
    BandedChainBatch() = default;
    explicit BandedChainBatch(int nodes) { resize(nodes); }
    void resize(int nodes);
    int nodes() const { return nodes_; }

    // stretch / bend are XPBD compliances already divided by the substep squared.
    void setLane(int lane, float rest, float stretch, float bend);

    // Factors the pentadiagonal bending system. Only masses, bend compliance and
    // damping enter it, so one factorization serves a whole step.
    void factorBending(float damping, bool useNeon);
    // One bending step followed by one tridiagonal stretch step.
    void solve(float damping, bool useNeon);
    // Like solve(), but repeats the stretch step per lane until lengths settle within
    // 'tolerance' (relative). Used for free strands whose segments turn far in a substep.
    void settle(float damping, float tolerance, bool useNeon);

    std::vector<Lane4x3> now;
    std::vector<Lane4x3> old;
    std::vector<Lane4> invMass;

    template <class Ops> friend struct BandedKernel;

private:
    struct ChainRow {
        Lane4x3 dir;
        Lane4 upper;
        Lane4 load;
    };
    struct BendRow {
        Lane4 near;
        Lane4 far;
        Lane4 pivot;
    };
    int nodes_ = 0;
    std::vector<ChainRow> chain_;
    std::vector<BendRow> bend_;
    std::vector<Lane4> tension_;
    Lane4 rest_, stretch_, bendC_;
};

// Per-substep coefficients of a rectangular grid, in XPBD units (compliance / h^2).
struct BandedGridCoeffs {
    float spacingX = 0.05f;   // along a row (weft)
    float spacingY = 0.05f;   // along a column (warp)
    float weftStretch = 1.0f;
    float warpStretch = 1.0f;
    float weftBend = 1.0f;
    float warpBend = 1.0f;
    float shear = 1.0f;
    float damping = 0.0f;     // constraint damping time in substeps
    bool halfEdgeYarns = false;
    bool useNeon = true;
    float settleTolerance = 1e-3f; // relative length error that triggers extra stretch passes
};

// Solves the warp and weft yarns of a row-major grid stored in a ParticleSoA.
// Uses px/py/pz as the current positions and prevX/prevY/prevZ as the substep start.
class BandedGridSolver {
public:
    void configure(int rows, int cols);
    int rows() const { return rows_; }
    int cols() const { return cols_; }

    // Loads masses and coefficients and factors bending. Call once per step.
    void prepare(const ParticleSoA& p, const BandedGridCoeffs& c, WorkerPool* pool);
    // One Gauss-Seidel shear pass, then both yarn families. The family with more pinned
    // yarns goes first, so the other family can clean up the lateral error it leaves.
    void solve(ParticleSoA& p, WorkerPool* pool);

private:
    void shearRow(ParticleSoA& p, int row) const;
    void solveWefts(ParticleSoA& p, WorkerPool* pool);
    void solveWarps(ParticleSoA& p, WorkerPool* pool);

    int rows_ = 0, cols_ = 0;
    BandedGridCoeffs c_;
    float shearRest_ = 0.0f;
    bool warpFirst_ = true;
    std::vector<BandedChainBatch> wefts_;
    std::vector<BandedChainBatch> warps_;
};

// Fabric in SI units, independent of the grid resolution.
struct BandedFabric {
    float areaDensity = 0.14f;        // kg/m^2
    float weftStiffness = 2500.0f;    // N/m along rows
    float warpStiffness = 3500.0f;    // N/m along columns
    float shearStiffness = 60.0f;     // N/m
    float bendingRigidity = 8e-6f;    // N*m
    float damping = 2e-3f;            // s
};

struct BandedClothConfig {
    int rows = 32;
    int cols = 32;
    float width = 1.0f;    // m along x
    float height = 1.0f;   // m along the rows
    BandedFabric fabric;
    int substeps = 4;
    float gravityX = 0.0f, gravityY = -9.81f, gravityZ = 0.0f;
    float velocityDamping = 1.0f;   // per-substep velocity multiplier
    bool pinTopRow = true;
    bool hangVertical = true;       // false: start horizontal in the xz plane
    float originY = 1.0f;
    bool useNeon = true;
};

// Standalone cloth driven by the banded direct solver.
class BandedClothSim {
public:
    explicit BandedClothSim(const BandedClothConfig& cfg = {});

    void step(float dt);
    void setWorkerPool(WorkerPool* pool) { pool_ = pool; }
    void setSubsteps(int n) { cfg_.substeps = n < 1 ? 1 : n; }
    void pin(int row, int col);
    void unpin(int row, int col);
    void setPosition(int row, int col, float x, float y, float z);
    // Sheet drag from a shared wind field. dragCoefficient 0 or airDensity 0 disables it.
    void setWindField(const WindField3D& field, float dragCoefficient = 1.1f, float airDensity = 1.2f);
    void clearWindField() { drag_ = 0.0f; }

    int index(int row, int col) const { return row * cfg_.cols + col; }
    const ParticleSoA& particles() const { return p_; }
    const BandedClothConfig& config() const { return cfg_; }
    double maxStretch() const;      // largest relative extension of a structural edge
    double maxDropStretch() const;  // largest relative extension of a column
    // Raw bits of positions, previous positions, velocities, inverse masses and time.
    uint64_t stateHash() const;
    // Bit-exact snapshot (symplect3d PR #52 design); reuses the buffer capacity.
    void exportSnapshot(std::vector<uint8_t>& out) const;
    // Validates everything first; on failure the cloth is left bit-identical. The grid size
    // must match. Wind field and drag settings are configuration and stay as they are.
    SnapshotError restoreSnapshot(const uint8_t* data, size_t size);

    // ---- P6 GIA self-intersection untangling (opt-in, off by default) ----
    void enableSelfIntersectionUntangle(const ClothUntangleParams& params = ClothUntangleParams{});
    void disableSelfIntersectionUntangle() { untangleOn_ = false; }
    bool selfIntersectionUntangleEnabled() const { return untangleOn_; }
    const ClothUntangleStats& untangleStats() const { return untangler_.lastStats(); }
    int countSelfPiercings();

private:
    float invMassAt(int row, int col) const;
    BandedClothConfig cfg_;
    ParticleSoA p_;
    BandedGridSolver solver_;
    WorkerPool* pool_ = nullptr;
    WindField3D wind_;
    float drag_ = 0.0f; // 0.5 * rho * Cd / areaDensity
    float time_ = 0.0f;
    std::vector<float> normalX_, normalY_, normalZ_, draft_;
    bool untangleOn_ = false;
    ClothUntangleParams untangleParams_;
    ClothUntangler untangler_;
    std::vector<int> untangleTris_;
};

// Round fiber or thread in SI units.
struct BandedFiber {
    float radius = 0.125e-3f;          // m
    float linearDensity = 30e-6f;      // kg/m
    float stretchStiffness = 100.0f;   // N per unit strain
    float bendingRigidity = 4e-9f;     // N*m^2
    float damping = 2e-3f;             // s

    static BandedFiber solid(float radius, float density, float youngsModulus);
    static BandedFiber hair();
    static BandedFiber thread();
    static BandedFiber ribbon();
};

struct BandedStrandConfig {
    int count = 8;
    int nodes = 32;
    float length = 0.5f;        // m
    BandedFiber fiber = BandedFiber::thread();
    int substeps = 4;
    float gravityX = 0.0f, gravityY = -9.81f, gravityZ = 0.0f;
    float velocityDamping = 1.0f;
    float settleTolerance = 2e-3f;
    float rootSpacing = 0.01f;  // m between neighbouring roots along x
    float rootY = 1.0f;
    bool pinRoots = true;
    bool hangVertical = true;
    bool useNeon = true;
};

// Bundle of 1D strands (threads, ribbons, hair) sharing the banded solver.
class BandedStrandSim {
public:
    explicit BandedStrandSim(const BandedStrandConfig& cfg = {});

    void step(float dt);
    void setWorkerPool(WorkerPool* pool) { pool_ = pool; }
    void setSubsteps(int n) { cfg_.substeps = n < 1 ? 1 : n; }
    void pin(int strand, int node);
    void unpin(int strand, int node);
    void setPosition(int strand, int node, float x, float y, float z);
    void setVelocity(int strand, int node, float x, float y, float z);
    void position(int strand, int node, float& x, float& y, float& z) const;
    void velocity(int strand, int node, float& x, float& y, float& z) const;
    bool isPinned(int strand, int node) const;

    // Reynolds-dependent cylindrical fiber drag driven by a shared wind field.
    // Off by default. The field is sampled once per frame at every free vertex.
    void enableFiberDrag(const WindField3D& field = WindField3D{}, const FiberAir& air = FiberAir{});
    void disableFiberDrag() { dragOn_ = false; }
    bool fiberDragEnabled() const { return dragOn_; }
    void setWindField(const WindField3D& field) { wind_ = field; }
    // Drag state of one vertex for the current velocity and wind.
    FiberDragSample dragAt(int strand, int node) const;
    float time() const { return time_; }

    int count() const { return cfg_.count; }
    int nodes() const { return cfg_.nodes; }
    float spacing() const { return spacing_; }
    const BandedStrandConfig& config() const { return cfg_; }
    double maxStretch() const;
    // Raw bits of positions, previous positions, velocities, inverse masses, cached air and time.
    uint64_t stateHash() const;
    void exportSnapshot(std::vector<uint8_t>& out) const;
    // Validates everything first; on failure the strands are left bit-identical. Strand count
    // and node count must match.
    SnapshotError restoreSnapshot(const uint8_t* data, size_t size);

private:
    struct Bundle {
        BandedChainBatch chain;
        std::vector<Lane4x3> vel;
        std::vector<Lane4x3> air;
    };
    bool valid(int s, int n) const { return s >= 0 && s < cfg_.count && n >= 0 && n < cfg_.nodes; }
    float invMassAt(int node) const;
    void stepBundle(Bundle& b, float h, float damping);

    BandedStrandConfig cfg_;
    float spacing_ = 0.0f;
    std::vector<Bundle> bundles_;
    WorkerPool* pool_ = nullptr;
    bool dragOn_ = false;
    WindField3D wind_;
    FiberAir air_;
    float time_ = 0.0f;
};

} // namespace mphys
