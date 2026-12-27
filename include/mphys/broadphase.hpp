#pragma once

#include "mphys/frame_arena.hpp"

#include "mphys/math3d.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace mphys {

struct AABB3D {
    Vec3 min{0.0, 0.0, 0.0};
    Vec3 max{0.0, 0.0, 0.0};

    double surfaceArea() const {
        Vec3 d = max - min;
        return 2.0 * (d.x * d.y + d.y * d.z + d.z * d.x);
    }

    bool overlaps(const AABB3D& o) const {
        return (min.x <= o.max.x && max.x >= o.min.x) &&
               (min.y <= o.max.y && max.y >= o.min.y) &&
               (min.z <= o.max.z && max.z >= o.min.z);
    }

    bool contains(const AABB3D& o) const {
        return (min.x <= o.min.x && max.x >= o.max.x) &&
               (min.y <= o.min.y && max.y >= o.max.y) &&
               (min.z <= o.min.z && max.z >= o.max.z);
    }

    AABB3D expanded(double margin) const {
        Vec3 m{margin, margin, margin};
        return {min - m, max + m};
    }

    static AABB3D merged(const AABB3D& a, const AABB3D& b) {
        return {
            {std::min(a.min.x, b.min.x), std::min(a.min.y, b.min.y), std::min(a.min.z, b.min.z)},
            {std::max(a.max.x, b.max.x), std::max(a.max.y, b.max.y), std::max(a.max.z, b.max.z)}
        };
    }

    static AABB3D fromOBB(const Vec3& pos, const Vec3& halfExtents, const Quat& rot) {
        Mat3 R = rot.toMat3();
        Vec3 ext{
            std::abs(R.m[0][0]) * halfExtents.x + std::abs(R.m[0][1]) * halfExtents.y + std::abs(R.m[0][2]) * halfExtents.z,
            std::abs(R.m[1][0]) * halfExtents.x + std::abs(R.m[1][1]) * halfExtents.y + std::abs(R.m[1][2]) * halfExtents.z,
            std::abs(R.m[2][0]) * halfExtents.x + std::abs(R.m[2][1]) * halfExtents.y + std::abs(R.m[2][2]) * halfExtents.z
        };
        return {pos - ext, pos + ext};
    }
};

struct BroadphasePair {
    int a = 0;
    int b = 0;

    BroadphasePair() = default;
    BroadphasePair(int i, int j) : a(std::min(i, j)), b(std::max(i, j)) {}

    bool operator==(const BroadphasePair& o) const { return a == o.a && b == o.b; }
    bool operator<(const BroadphasePair& o) const { return (a != o.a) ? (a < o.a) : (b < o.b); }
};

// Brute-force O(N^2) ground-truth reference
std::vector<BroadphasePair> queryPairsBruteForce(const std::vector<AABB3D>& boxes);

// ============================================================================
// 1. Dynamic AABB Tree (BVH) with SAH insertion, fat AABBs, and AVL balancing
// ============================================================================
class DynamicBVH {
public:
    struct Node {
        AABB3D fatBox;
        AABB3D tightBox;
        int objectId = -1; // >= 0 for leaf
        int parent = -1;
        int left = -1;
        int right = -1;
        int height = 0;    // 0 for leaf, -1 for free

        bool isLeaf() const { return left == -1; }
    };

    explicit DynamicBVH(double fatMargin = 0.1);

    void clear();
    int insert(int objectId, const AABB3D& tightBox);
    void remove(int nodeId);
    bool update(int nodeId, const AABB3D& newTightBox);

    // Rebuild / sync convenience for a full object array
    void buildFromBoxes(const std::vector<AABB3D>& boxes);

    // Query all overlapping leaf pairs (checked against tight AABBs for 0 false positives)
    std::vector<BroadphasePair> queryPairs() const;
    // Same result as queryPairs(), reusing caller storage and arena scratch.
    void queryPairsInto(std::vector<BroadphasePair>& out, FrameArena& scratch) const;

    // Query all objectIds whose tightBox overlaps queryBox
    void queryAABB(const AABB3D& queryBox, std::vector<int>& outObjectIds) const;

    int root() const { return root_; }
    const std::vector<Node>& nodes() const { return nodes_; }

private:
    int allocateNode();
    void freeNode(int nodeId);
    void insertLeaf(int leaf);
    void removeLeaf(int leaf);
    int balance(int index);
    void fixUpwards(int index);

    double fatMargin_ = 0.1;
    int root_ = -1;
    std::vector<Node> nodes_;
    std::vector<int> freeList_;
    std::vector<int> leafNodes_;
};

// ============================================================================
// 2. Sweep-and-Prune (1D SAP on best-variance axis with insertion sort)
// ============================================================================
class SweepAndPrune3D {
public:
    void update(const std::vector<AABB3D>& boxes);
    std::vector<BroadphasePair> queryPairs() const;
    void queryPairsInto(std::vector<BroadphasePair>& out, FrameArena& scratch) const;

private:
    struct Endpoint {
        double value = 0.0;
        int objectId = 0;
        bool isMin = true;
    };

    int axis_ = 0;
    std::vector<AABB3D> boxes_;
    std::vector<Endpoint> endpoints_;
};

// ============================================================================
// 3. Uniform Spatial Hash Grid (3D)
// ============================================================================
class SpatialHash3D {
public:
    explicit SpatialHash3D(double cellSize = 1.0, int tableSize = 4096);

    void setCellSize(double cellSize) { cellSize_ = std::max(1e-4, cellSize); }
    void update(const std::vector<AABB3D>& boxes);
    std::vector<BroadphasePair> queryPairs() const;

private:
    size_t hashCell(int ix, int iy, int iz) const;

    double cellSize_ = 1.0;
    int tableSize_ = 4096;
    std::vector<AABB3D> boxes_;
    std::vector<std::vector<int>> buckets_;
    std::vector<int> activeBuckets_;
};

} // namespace mphys
