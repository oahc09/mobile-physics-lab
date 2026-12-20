#pragma once

#include "mphys/simd_neon.hpp"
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
    bool enableLRA = true;
    float lraMaxStretchRatio = 1.02f;
    bool enableCapsule = true;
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

// 3D Cloth Simulator backed by SoA layout & graph-colored ARM NEON SIMD batches.
class Cloth3DSim {
public:
    Cloth3DSim(const Cloth3DConfig& cfg, const Capsule3Df& capsule);

    void step(float dt);

    double maxEdgeStretch() const;
    double maxDropStretch() const;
    double maxCapsulePenetration() const;

    const ParticleSoA& particles() const { return p_; }
    const Cloth3DConfig& config() const { return cfg_; }
    int batchCount() const { return static_cast<int>(batches_.size()); }

private:
    int idx(int r, int c) const { return r * cfg_.cols + c; }

    Cloth3DConfig cfg_;
    Capsule3Df capsule_;
    ParticleSoA p_;
    std::vector<DistBatchSoA> batches_; // Graph-colored independent constraint batches
    std::vector<Cloth3DLRA> lra_;
};

} // namespace mphys
