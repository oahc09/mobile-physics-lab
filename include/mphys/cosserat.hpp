#pragma once

#include "mphys/math3d.hpp"
#include <vector>

namespace mphys {

// ============================================================================
// 5.4 XPBD Cosserat Rod (Positions + Unit Quaternion Frames + Darboux Bend-Twist)
// ============================================================================
struct CosseratConfig {
    int numSegments = 12;
    double segmentLength = 0.15;
    double massPerNode = 0.05;
    double inertiaPerSeg = 0.002;
    double stretchCompliance = 1e-6;
    double bendCompliance = 1e-3;
    double twistCompliance = 1e-3;
    double damping = 0.992;
    double gravityY = -9.81;
    bool pinRoot = true;
    bool pinRootOrientation = true;
};

class CosseratRodSim {
public:
    CosseratRodSim(const CosseratConfig& cfg,
                   const Vec3& rootPos = {0.0, 2.0, 0.0},
                   const Vec3& initialDir = {1.0, 0.0, 0.0});

    // Optional external twist angle applied to the tip quaternion (rad)
    void setTipTwistPin(bool enable, double twistAngleRad = 0.0);

    // Optional rest curvature Darboux vector (e.g., curly hair / coiled rod)
    void setRestDarboux(const Vec3& omega0);

    void step(double dt, int substeps = 4, int iterations = 8);

    const std::vector<Vec3>& positions() const { return pos_; }
    const std::vector<Quat>& orientations() const { return q_; }
    const CosseratConfig& config() const { return cfg_; }

    double maxQuatNormError() const;
    double tipDroopY() const { return pos_.front().y - pos_.back().y; }
    // Twist angle (rad) of segment k relative to root frame around local tangent e3
    double segmentTwistRad(int segIdx) const;

private:
    CosseratConfig cfg_;
    std::vector<Vec3> pos_;
    std::vector<Vec3> vel_;
    std::vector<double> invMass_;

    std::vector<Quat> q_;       // Unit quaternion per segment (local +Z = tangent d3)
    std::vector<Vec3> omega_;   // Angular velocity per segment
    std::vector<double> invI_;
    std::vector<Vec3> restDarboux_;

    Quat rootQ0_ = Quat::identity();
    bool pinTipTwist_ = false;
    Quat tipTargetQ_ = Quat::identity();
};

} // namespace mphys
