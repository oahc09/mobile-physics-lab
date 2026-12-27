#pragma once
#include "mphys/math3d.hpp"
#include "mphys/physics_events.hpp"
#include <cstdint>
#include <vector>

namespace mphys {

struct FractureTriangle {
    Vec3 v0, v1, v2;
    Vec3 normal;
    double uv0[2] = {0.0, 0.0};
    double uv1[2] = {0.0, 0.0};
    double uv2[2] = {0.0, 0.0};
    int materialId = 0; // 0 = outer surface, 1 = interior fracture cut surface
};

struct ConvexHullProxy {
    std::vector<Vec3> vertices;    // simplified local convex hull vertices
    std::vector<Vec3> faceNormals; // outward unit normals
    std::vector<double> faceD;     // plane offsets: dot(n, x) <= d
    Vec3 aabbMin{0.0, 0.0, 0.0};
    Vec3 aabbMax{0.0, 0.0, 0.0};
    double boundingRadius = 0.1;
};

struct FractureShard {
    int id = 0;
    int subClusterId = 0;
    Vec3 restCentroid{0.0, 0.0, 0.0};
    double volume = 0.0;
    double mass = 1.0;
    Vec3 inertiaDiag{0.1, 0.1, 0.1};
    std::vector<FractureTriangle> triangles; // centered at restCentroid
    ConvexHullProxy proxy;
};

// Build simplified convex hull proxy from local-space triangles
ConvexHullProxy buildConvexHullProxy(const std::vector<FractureTriangle>& tris);

// Offline pre-fracture: clip an initial box [-hx,hx]x[-hy,hy]x[-hz,hz] into
// subClusterCount * shardsPerSubCluster watertight convex shards with dual materials & UVs.
std::vector<FractureShard> generatePreFracturedBox(
    const Vec3& halfExtents,
    double density,
    int subClusterCount = 3,
    int shardsPerSubCluster = 3,
    uint32_t seed = 42);

struct FractureBody {
    int nodeId = 0;
    int level = 0; // 0 = RootCluster, 1 = SubCluster, 2 = LeafShard
    bool active = true;
    bool sleeping = false;
    int sleepCounter = 0;

    Vec3 pos{0.0, 0.0, 0.0};
    Vec3 vel{0.0, 0.0, 0.0};
    Quat rot{Quat::identity()};
    Vec3 omega{0.0, 0.0, 0.0};

    double mass = 1.0;
    Vec3 inertiaDiag{0.1, 0.1, 0.1};
    double breakImpulseThreshold = 10.0;
    ConvexHullProxy proxy;

    // Descendant leaf shard indices & their local offset relative to this body's COM
    std::vector<int> shardIndices;
    std::vector<Vec3> shardLocalOffsets;
    std::vector<int> childNodeIds;
};

struct FractureProjectile {
    Vec3 pos{0.0, 1.0, 0.0};
    Vec3 vel{0.0, 0.0, 0.0};
    double radius = 0.28;
    double mass = 6.0;
    bool active = false;
};

struct NestedFractureConfig {
    Vec3 boxHalfExtents{0.65, 1.15, 0.65};
    Vec3 boxCenter{0.0, 1.15, 0.0};
    double density = 12.0;
    int subClusterCount = 3;
    int shardsPerSubCluster = 3;
    double rootBreakImpulse = 18.0;
    double subBreakImpulse = 32.0;
    int debrisBudget = 16;
    double gravity = 9.81;
    double sleepSpeedThreshold = 0.14;
    uint32_t seed = 1337;
};

class NestedFractureWorld {
public:
    explicit NestedFractureWorld(const NestedFractureConfig& cfg = {});

    void reset();
    void launchProjectile(const Vec3& startPos, const Vec3& vel, double radius = 0.28, double mass = 6.0);
    void applyImpactImpulse(int bodyIdx, const Vec3& worldPoint, const Vec3& impulse);
    void step(double dt);

    void setBreakThresholds(double rootTh, double subTh);

    // Optional physics event sink (P3). When attached, every cluster split emits
    // FractureCrack (root -> sub-clusters) or FractureShatter (sub-cluster -> leaves)
    // with persistent node ids, impulse direction, and deterministic rim sites.
    // nullptr (default) leaves behavior unchanged.
    void setEventBuffer(PhysicsEventBuffer* sink) { events_ = sink; }
    PhysicsEventBuffer* eventBuffer() const { return events_; }
    uint64_t stepCount() const { return stepCount_; }

    const NestedFractureConfig& config() const { return cfg_; }
    const std::vector<FractureShard>& shards() const { return shards_; }
    const std::vector<FractureBody>& bodies() const { return bodies_; }
    const FractureProjectile& projectile() const { return projectile_; }

    int activeBodyCount() const;
    int activeLeafCount() const;
    int sleepingBodyCount() const;
    double totalShardVolume() const;
    double maxGroundPenetration() const { return maxGroundPen_; }
    bool isFinite() const;

private:
    void unbindBody(int bodyIdx, const Vec3& impactPoint, const Vec3& impulse);
    void enforceDebrisBudget();
    void emitFractureEvent(int bodyIdx, int level, const Vec3& impactPoint, const Vec3& impulse);

    NestedFractureConfig cfg_;
    std::vector<FractureShard> shards_;
    std::vector<FractureBody> bodies_;
    FractureProjectile projectile_;
    double maxGroundPen_ = 0.0;
    PhysicsEventBuffer* events_ = nullptr;
    uint64_t stepCount_ = 0;
};

} // namespace mphys
