#pragma once

#include "mphys/isosurface.hpp"
#include "mphys/math3d.hpp"
#include <vector>

namespace mphys {

enum class SdfNodeType {
    Sphere, Box, Capsule, Torus, Plane,
    Union, Subtract, Intersect, SmoothUnion, SmoothSubtract
};

struct SdfAabb {
    Vec3 mn{0, 0, 0};
    Vec3 mx{0, 0, 0};
    bool valid = false;
};

struct SdfNode {
    SdfNodeType type = SdfNodeType::Sphere;
    Vec3 translation{0, 0, 0};
    Quat rotation = Quat::identity();
    double scale = 1.0;

    // primitive params (local, before scale)
    Vec3 halfExtents{0.5, 0.5, 0.5};
    double radius = 0.5;
    double rounding = 0.0;     // rounded box
    Vec3 capsuleA{0, -0.4, 0};
    Vec3 capsuleB{0, 0.4, 0};
    double torusMajor = 0.6;
    double torusMinor = 0.2;
    Vec3 planeNormal{0, 1, 0};
    double planeOffset = 0.0;

    double smoothK = 0.1;
    int left = -1;
    int right = -1;
};

class SdfScene {
public:
    int addNode(const SdfNode& node);
    SdfNode& node(int id) { return nodes_[static_cast<size_t>(id)]; }
    const SdfNode& node(int id) const { return nodes_[static_cast<size_t>(id)]; }
    int nodeCount() const { return static_cast<int>(nodes_.size()); }

    void setRoot(int id) { root_ = id; }
    int root() const { return root_; }

    // Change a node transform and remember the previous world AABB for dirty updates.
    void setTransform(int id, const Vec3& translation, const Quat& rotation, double scale);

    double eval(const Vec3& p) const;
    Vec3 evalNormal(const Vec3& p, double eps = 1e-4) const;
    SdfAabb worldAabb(int id) const;

    // Grid binding
    void configureGrid(int nx, int ny, int nz, const Vec3& origin, double dx);
    void rebuildFull();
    // Process dirty samples. maxCellsPerUpdate <= 0 means process all pending cells.
    // Returns true when the dirty queue is empty.
    bool updateDirtyRegion(int maxCellsPerUpdate = -1);

    const ScalarField3D& field() const { return field_; }
    IsoMesh extractMesh() const;

    long long lastUpdatedCells() const { return lastUpdatedCells_; }
    long long pendingCells() const { return static_cast<long long>(pending_.size() - pendingHead_); }
    long long totalCells() const { return static_cast<long long>(field_.values.size()); }

private:
    double evalNode(int id, const Vec3& p) const;
    Vec3 toLocal(const SdfNode& n, const Vec3& p) const;
    SdfAabb worldAabbDepth(int id, int depth) const;
    void markDirtyAabb(const SdfAabb& a, const SdfAabb& b, double expand);
    double influenceExpand(int id) const;

    std::vector<SdfNode> nodes_;
    std::vector<SdfAabb> lastAabb_;
    int root_ = -1;
    ScalarField3D field_;
    std::vector<int> pending_;
    size_t pendingHead_ = 0;
    std::vector<uint8_t> queued_;
    long long lastUpdatedCells_ = 0;
};

// Convenience constructors
SdfNode makeSdfSphere(const Vec3& c, double radius);
SdfNode makeSdfBox(const Vec3& c, const Vec3& halfExtents, double rounding = 0.0);
SdfNode makeSdfCapsule(const Vec3& a, const Vec3& b, double radius);
SdfNode makeSdfTorus(const Vec3& c, double majorR, double minorR);
SdfNode makeSdfPlane(const Vec3& normal, double offset);
SdfNode makeSdfOp(SdfNodeType op, int left, int right, double k = 0.1);

double sdfSmoothMin(double a, double b, double k);

} // namespace mphys
