#pragma once
#include "mphys/math3d.hpp"
#include <vector>

namespace mphys {

struct AeroSurface {
    Vec3 localPos{0.0, 0.0, 0.0};      // center of pressure in body frame
    Vec3 localForward{1.0, 0.0, 0.0};  // chord direction (+X nose)
    Vec3 localNormal{0.0, 1.0, 0.0};   // lifting normal (+Y up for wings, +Z for vertical fin)
    double area = 1.0;                 // m^2
    double aspectRatio = 8.0;
    double oswaldE = 0.85;
    double cd0 = 0.02;
    double zeroLiftAoA = 0.04;         // rad (camber)
    double stallAngleRad = 0.28;       // ~16 deg
    bool isElevator = false;
};

struct GliderAeroConfig {
    double mass = 2.5;
    Vec3 inertiaDiag{0.45, 0.85, 0.55};
    double gravity = 9.81;
    double airDensity = 1.225;

    Vec3 windVel{0.0, 0.0, 0.0};
    Vec3 thermalCenter{12.0, 0.0, 0.0};
    double thermalRadius = 7.0;
    double thermalStrength = 0.0;      // m/s vertical updraft
    double curlTurbulence = 0.0;       // m/s curl-noise gust amplitude
    double pitchTrimDeg = 0.0;         // elevator trim in degrees
    int substeps = 4;
};

class GliderAeroSim {
public:
    explicit GliderAeroSim(const GliderAeroConfig& cfg = {});

    void reset(const Vec3& pos = {0.0, 8.0, 0.0},
               const Vec3& vel = {12.0, 0.0, 0.0},
               const Quat& rot = Quat::identity());

    void step(double dt);

    Vec3 windAt(const Vec3& worldPos, double timeSec) const;

    // Runtime tuning
    void setPitchTrimDeg(double deg) { cfg_.pitchTrimDeg = deg; }
    void setWindVel(const Vec3& w) { cfg_.windVel = w; }
    void setThermalStrength(double s) { cfg_.thermalStrength = s; }
    void setCurlTurbulence(double c) { cfg_.curlTurbulence = c; }

    // Accessors
    const GliderAeroConfig& config() const { return cfg_; }
    const Vec3& position() const { return pos_; }
    const Vec3& velocity() const { return vel_; }
    const Quat& orientation() const { return rot_; }
    const Vec3& angularVelocity() const { return omega_; }
    const std::vector<AeroSurface>& surfaces() const { return surfaces_; }
    const std::vector<Vec3>& trail() const { return trail_; }

    double time() const { return time_; }
    double lastLift() const { return lastLift_; }
    double lastDrag() const { return lastDrag_; }
    double glideRatio() const { return (lastDrag_ > 1e-6) ? (lastLift_ / lastDrag_) : 0.0; }
    double pitchAngleRad() const;
    double lastAoARad() const { return lastAoA_; }

private:
    GliderAeroConfig cfg_;
    std::vector<AeroSurface> surfaces_;
    Vec3 pos_{0.0, 8.0, 0.0};
    Vec3 vel_{12.0, 0.0, 0.0};
    Quat rot_{Quat::identity()};
    Vec3 omega_{0.0, 0.0, 0.0};
    double time_ = 0.0;
    double lastLift_ = 0.0;
    double lastDrag_ = 0.0;
    double lastAoA_ = 0.0;
    std::vector<Vec3> trail_;
};

} // namespace mphys
