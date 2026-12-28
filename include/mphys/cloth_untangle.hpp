#pragma once

// P6: Global Intersection Analysis (GIA) cloth self-intersection untangling.
//
// Ported to C++17 from the untangle / clearance stage of Physika v0.4.0
// (engine/solvers/deformable/untangle.h, clearance.h, commit 35bc9d1), which follows
// Baraff, Witkin & Kass, "Untangling cloth", ACM SIGGRAPH 2003.
//
// Physika is dual-licensed under the MIT licence or the Apache License, Version 2.0,
// at your option (SPDX-License-Identifier: MIT OR Apache-2.0).
//
// Pipeline:
//   1. Broadphase: uniform grid over triangle AABBs (flat linked lists, preallocated).
//   2. Narrowphase: strict edge-triangle piercing test between non-adjacent primitives.
//      With no piercing the call returns here (zero-work fast path).
//   3. Partition: pierced edges are removed from the mesh adjacency graph and the
//      remaining vertices are split into connected components (union-find). Undirected,
//      so the result does not depend on triangle winding.
//   4. Area: rest area of each component, clipping triangles crossed by the cut at the
//      crossing fractions (affine invariant).
//   5. Side: for every pierced triangle the side holding more material area is the
//      correct side; the smaller region is the tangled pocket.
//   6. Push-back: pocket vertices on the wrong side are projected back across the
//      pierced plane (+ gap), clamped per pass, pinned vertices (invMass == 0) never move.
//      A few edge-length relaxation sweeps limit stretch. Previous positions follow the
//      correction so it injects no velocity (no jitter).

#include <cstdint>
#include <vector>

namespace mphys {

struct ClothUntangleParams {
    int maxPasses = 3;                 // detect + project passes per resolve() call
    float gapRatio = 0.02f;            // separation gap as a fraction of the mean edge length
    float maxStepRatio = 6.0f;         // per-pass displacement clamp, in mean edge lengths
    int relaxIterations = 4;           // edge relaxation sweeps after each projection
    float relaxStrength = 0.5f;        // 0..1
    float pocketAreaRatio = 0.5f;      // a region is a pocket when its area <= ratio * total area
};

struct ClothUntangleStats {
    int piercingCount = 0;       // edge-triangle piercings found by the first detection of the call
    int remainingPiercings = 0;  // piercings left after the call
    int untangledVertices = 0;   // distinct vertices moved by the call
    int passes = 0;              // projection passes executed
    bool didTrigger = false;     // true when the first detection found a piercing
};

// Reusable untangler for one indexed triangle mesh. build() allocates; resolve() and
// countPiercings() do not allocate once built (unless the mesh produces more piercings
// than any earlier call, which grows the piercing list once).
class ClothUntangler {
public:
    void build(int vertexCount, const int* triangles, int indexCount,
               const float* restX, const float* restY, const float* restZ);
    bool built() const { return vertexCount_ > 0; }
    void setParams(const ClothUntangleParams& p) { params_ = p; }
    const ClothUntangleParams& params() const { return params_; }

    // Positions are SoA. prev* (optional) receive the same displacement as the positions.
    ClothUntangleStats resolve(float* px, float* py, float* pz, const float* invMass,
                               float* prevX = nullptr, float* prevY = nullptr, float* prevZ = nullptr);
    // Detection only; does not modify positions.
    int countPiercings(const float* px, const float* py, const float* pz);

    int edgeCount() const { return static_cast<int>(edgeA_.size()); }
    int triangleCount() const { return triCount_; }
    const ClothUntangleStats& lastStats() const { return last_; }

private:
    struct Pierce {
        int edge = 0;
        int tri = 0;
        float frac = 0.5f; // crossing parameter from the lower to the higher vertex index
    };
    bool detect(const float* px, const float* py, const float* pz);
    void buildGrid(const float* px, const float* py, const float* pz);
    void partition();
    void computeAreas();
    int project(float* px, float* py, float* pz, const float* invMass);
    void relax(float* px, float* py, float* pz, const float* invMass);
    int find(int i);
    bool finiteVertex(const float* px, const float* py, const float* pz, int v) const;

    ClothUntangleParams params_;
    ClothUntangleStats last_;
    int vertexCount_ = 0;
    int triCount_ = 0;
    std::vector<int> tris_;
    std::vector<int> edgeA_, edgeB_;
    std::vector<int> vertEdgeOff_, vertEdges_;   // CSR vertex -> incident edges
    std::vector<int> triEdges_;                  // 3 edge ids per triangle
    std::vector<double> restArea_;
    std::vector<float> restX_, restY_, restZ_;
    double meanEdge_ = 1.0;

    // broadphase
    int nx_ = 1, ny_ = 1, nz_ = 1;
    double gmin_[3] = {0, 0, 0};
    double cell_ = 1.0;
    std::vector<int> cellHead_;
    std::vector<int> entryTri_, entryNext_;
    std::vector<int> cellStart_, cellFill_;
    std::vector<float> triPos_, triN_;
    std::vector<int> overflow_;
    std::vector<int> stamp_;
    int stampId_ = 0;
    std::vector<float> tlo_, thi_;  // triangle AABB, 3 per triangle

    std::vector<Pierce> pierces_;
    std::vector<uint8_t> edgePierced_;
    std::vector<float> fracLo_, fracHi_;
    std::vector<int> parent_, compSize_;
    std::vector<double> compArea_;
    std::vector<uint8_t> moved_;
    std::vector<float> dispX_, dispY_, dispZ_;
    std::vector<uint8_t> triActive_;
    std::vector<double> pulled_;
    std::vector<uint8_t> accum_;
    std::vector<float> startX_, startY_, startZ_;
    std::vector<int> edgeTri_;
};

} // namespace mphys
