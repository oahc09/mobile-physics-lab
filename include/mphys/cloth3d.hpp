#pragma once

#include "mphys/simd_neon.hpp"
#include <algorithm>
#include <vector>

namespace mphys {

struct Cloth3DConfig {
    int rows = 16;
    int cols = 16;
    float spacing = 0.1f;
    float massPerVertex = 0.02f;
    float gravityY = -9.81f;
    float windX = 2.5f;
    float windZ = 0.8f;
    float damping = 0.994f;
    float distCompliance = 0.0f;
    float bendCompliance = 0.002f;
    int substeps = 1;
    int iterations = 2;
    bool pinTopRow = true;
    bool enableLRA = true;
    float lraMaxStretchRatio = 1.02f;
    bool enableCapsule = true;
    bool enableFloor = false;
    float floorY = 0.0f;
    bool enableSelfCollision = false;
    float selfThickness = 0.055f;
    float maxSelfCorrVel = 3.0f;
    bool startFolded = false;
    bool useNeon = true;
};

struct Cloth3DLRA {
    int anchorIdx = 0;
    int particleIdx = 0;
    float maxDist = 0.0f;
};

struct Cloth3DMetrics {
    double maxDropStretchRatio = 0.0;
    double maxEdgeStretchRatio = 0.0;
    double maxCapsulePenetration = 0.0;
    double avgFrameMicros = 0.0;
};

// 3D Cloth Simulator backed by SoA layout, ARM NEON SIMD batches & spatial-hash self-collision.
class Cloth3DSim {
public:
    Cloth3DSim(const Cloth3DConfig& cfg, const Capsule3Df& capsule);

    void step(float dt);

    // Runtime solver budget (used by PhysicsBudgetController); clamped to >= 1.
    void setSolverBudget(int substeps, int iterations) {
        cfg_.substeps = std::max(1, substeps);
        cfg_.iterations = std::max(1, iterations);
    }

    double maxEdgeStretch() const;
    double maxDropStretch() const;
    double maxCapsulePenetration() const;
    double minNonAdjacentDistance() const;

    const ParticleSoA& particles() const { return p_; }
    const Cloth3DConfig& config() const { return cfg_; }
    int batchCount() const { return static_cast<int>(batches_.size()); }

private:
    int idx(int r, int c) const { return r * cfg_.cols + c; }
    void solveSelfCollision(float h);

    Cloth3DConfig cfg_;
    Capsule3Df capsule_;
    ParticleSoA p_;
    std::vector<DistBatchSoA> batches_; // Graph-colored independent constraint batches
    std::vector<Cloth3DLRA> lra_;
};

} // namespace mphys
