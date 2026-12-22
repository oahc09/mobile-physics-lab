#pragma once
#include "mphys/math3d.hpp"
#include <array>

namespace mphys {

enum class RoadProfile {
    Flat = 0,
    SpeedBumps = 1,
    RampAndBumps = 2
};

struct VehicleConfig {
    double mass = 1200.0;
    Vec3 inertiaDiag{580.0, 1450.0, 1320.0}; // +X fwd, +Y up, +Z right
    double gravity = 9.81;

    // 4 wheel mount points in chassis local frame: FL, FR, RL, RR
    std::array<Vec3, 4> wheelLocalPos{{
        { 1.35, -0.20, -0.82},
        { 1.35, -0.20,  0.82},
        {-1.35, -0.20, -0.82},
        {-1.35, -0.20,  0.82}
    }};

    double restLength = 0.55;
    double wheelRadius = 0.34;
    double maxTravel = 0.38;
    double springStiffness = 42000.0;   // N/m
    double bumpDamping = 3800.0;        // N*s/m
    double reboundDamping = 4400.0;     // N*s/m
    double antiRollStiffness = 22000.0; // N/m lateral differential stiffness
    bool enableAntiRoll = true;

    double tireMu = 1.05;
    double lateralStiffness = 8.5;
    double targetSpeed = 8.0;           // m/s longitudinal cruise speed
    double steerAngleRad = 0.0;         // front wheel steer angle (+Z right turn)
    int substeps = 8;                   // 8 substeps @ 60Hz = 480Hz
    RoadProfile roadProfile = RoadProfile::SpeedBumps;
};

struct WheelState {
    Vec3 mountWorld{0.0, 0.0, 0.0};
    Vec3 contactWorld{0.0, 0.0, 0.0};
    Vec3 wheelCenterWorld{0.0, 0.0, 0.0};
    double compression = 0.0;
    double prevCompression = 0.0;
    double suspensionForce = 0.0;
    bool grounded = false;
};

class VehicleSuspensionSim {
public:
    explicit VehicleSuspensionSim(const VehicleConfig& cfg = {});

    void reset(const Vec3& pos = {0.0, 0.92, 0.0},
               const Vec3& vel = {0.0, 0.0, 0.0},
               const Quat& rot = Quat::identity());

    void step(double dt);

    double roadHeightAt(double x, double z) const;

    // Runtime tuning
    void setSubsteps(int n) { cfg_.substeps = (n < 1) ? 1 : n; }
    void setEnableAntiRoll(bool e) { cfg_.enableAntiRoll = e; }
    void setSpringStiffness(double k) { cfg_.springStiffness = k; }
    void setTargetSpeed(double v) { cfg_.targetSpeed = v; }
    void setSteerAngleRad(double r) { cfg_.steerAngleRad = r; }
    void setRoadProfile(RoadProfile p) { cfg_.roadProfile = p; }

    // Accessors
    const VehicleConfig& config() const { return cfg_; }
    const Vec3& position() const { return pos_; }
    const Vec3& velocity() const { return vel_; }
    const Quat& orientation() const { return rot_; }
    const Vec3& angularVelocity() const { return omega_; }
    const std::array<WheelState, 4>& wheels() const { return wheels_; }

    double rollAngleRad() const;
    double pitchAngleRad() const;
    double maxChassisPenetration() const { return maxPenetration_; }
    double maxAbsVerticalAccel() const { return maxAbsVertAccel_; }
    bool isFinite() const;

private:
    VehicleConfig cfg_;
    Vec3 pos_{0.0, 0.92, 0.0};
    Vec3 vel_{0.0, 0.0, 0.0};
    Quat rot_{Quat::identity()};
    Vec3 omega_{0.0, 0.0, 0.0};
    std::array<WheelState, 4> wheels_{};
    double maxPenetration_ = 0.0;
    double maxAbsVertAccel_ = 0.0;
};

} // namespace mphys
