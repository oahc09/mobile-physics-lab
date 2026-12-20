#pragma once

#include "mphys/math.hpp"
#include <vector>

namespace mphys {

struct Capsule3D {
    Vec3 a{0.0, 0.0, 0.0};
    Vec3 b{0.0, 1.0, 0.0};
    double radius = 0.2;

    // Signed distance from point p to capsule surface (< 0 means penetration).
    double signedDistance(const Vec3& p, Vec3* closestOnAxis = nullptr, Vec3* outNormal = nullptr) const;
};

struct ClothConfig {
    int rows = 16;
    int cols = 16;
    double spacing = 0.1;         // 1.5m x 1.5m cloth
    double massPerVertex = 0.02;  // ~5.1 kg total or light fabric
    double gravity = -9.81;
    double damping = 0.995;
    double distCompliance = 0.0;      // Stiff structural/shear distance constraints
    double bendCompliance = 0.002;    // Soft bending constraints
    int substeps = 2;
    int iterations = 2;               // Low mobile budget: 2x2 = 4 sweeps/frame
    bool enableLRA = true;
    double lraMaxStretchRatio = 1.02; // Allow at most +2% stretch from pinned top row
    bool enableCapsule = true;
};

struct DistanceConstraint {
    int i = 0;
    int j = 0;
    double restLen = 0.0;
    double compliance = 0.0;
};

struct LRAConstraint {
    int anchorIdx = 0;
    int particleIdx = 0;
    double maxDist = 0.0;
};

struct ClothMetrics {
    double maxStructuralStretchRatio = 0.0; // max((len - rest) / rest)
    double maxHeightDropRatio = 0.0;        // (actualBottomDrop - restHeight) / restHeight
    double maxCapsulePenetration = 0.0;     // max(0, radius - distToAxis)
    double avgFrameMicros = 0.0;
};

class ClothSim {
public:
    ClothSim(const ClothConfig& cfg, const Capsule3D& capsule);

    void step(double dt);

    double maxStructuralStretch() const;
    double bottomDropStretchRatio() const;
    double maxCapsulePenetration() const;

    const ClothConfig& config() const { return cfg_; }
    const std::vector<Vec3>& positions() const { return pos_; }
    int vertexCount() const { return static_cast<int>(pos_.size()); }

private:
    int idx(int r, int c) const { return r * cfg_.cols + c; }

    ClothConfig cfg_;
    Capsule3D capsule_;

    std::vector<Vec3> pos_;
    std::vector<Vec3> prevPos_;
    std::vector<Vec3> vel_;
    std::vector<double> invMass_;

    std::vector<DistanceConstraint> distCons_;
    std::vector<DistanceConstraint> bendCons_;
    std::vector<LRAConstraint> lraCons_;

    // Pre-allocated XPBD Lagrange multipliers (zero heap alloc per step)
    std::vector<double> distLambda_;
    std::vector<double> bendLambda_;
};

} // namespace mphys
