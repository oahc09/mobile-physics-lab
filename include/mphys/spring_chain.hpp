#pragma once

#include "mphys/cosserat.hpp"
#include "mphys/math3d.hpp"
#include <vector>

namespace mphys {

// Lightweight distance-projection spring chain for distant LOD.
// Semi-implicit Euler + iterative distance constraints. No twist quaternions / Darboux terms.
struct SpringChainConfig {
    int numSegments = 12;
    double segmentLength = 0.15;
    double gravityY = -9.81;
    Vec3 wind{0.0, 0.0, 0.0};
    double damping = 0.992;
    int constraintIterations = 6;
    bool pinRoot = true;
};

class SpringChainSim {
public:
    SpringChainSim(const SpringChainConfig& cfg = {},
                   const Vec3& rootPos = {0.0, 2.0, 0.0},
                   const Vec3& initialDir = {1.0, 0.0, 0.0});

    void reset(const Vec3& rootPos, const Vec3& initialDir = {1.0, 0.0, 0.0});
    void setWind(const Vec3& wind) { cfg_.wind = wind; }
    void step(double dt, int substeps = 1);

    // Copy node positions from / to a Cosserat rod (sizes must match or are resized to source).
    void syncFromCosserat(const CosseratRodSim& rod);
    std::vector<Vec3> exportPositions() const { return pos_; }

    const std::vector<Vec3>& positions() const { return pos_; }
    // Scripted-scene state access (dragging, external contacts). Keep the node count unchanged.
    std::vector<Vec3>& mutablePositions() { return pos_; }
    std::vector<Vec3>& mutableVelocities() { return vel_; }
    const std::vector<Vec3>& velocities() const { return vel_; }
    const SpringChainConfig& config() const { return cfg_; }

    // Unit tangent at node i (central difference, endpoints one-sided).
    Vec3 tangent(int i) const;
    double maxSegmentLengthError() const;
    bool isFinite() const;

private:
    void projectConstraints();

    SpringChainConfig cfg_;
    std::vector<Vec3> pos_;
    std::vector<Vec3> vel_;
    std::vector<Vec3> before_; // scratch for constraint velocity feedback
};

} // namespace mphys
