#pragma once
#include "mphys/math3d.hpp"
#include <vector>

namespace mphys {

struct GrassFieldConfig {
    int nx = 24;
    int nz = 24;
    double cellSize = 0.28;
    double originX = -3.22;
    double originZ = -3.22;
    double bladeHeight = 0.55;
    double stiffness = 26.0;    // angular spring stiffness k (s^-2)
    double damping = 5.2;       // angular damping c (s^-1)
    double windStrength = 3.5;  // travelling wind torque amplitude
    double windSpeed = 2.6;     // m/s wave propagation speed
    double windDirX = 0.92;
    double windDirZ = 0.39;
    double maxBendRad = 1.28;   // ~73 deg max lean
    int substeps = 2;
};

struct GrassCollider2D {
    double x = 0.0;
    double z = 0.0;
    double vx = 0.0;
    double vz = 0.0;
    double radius = 0.85;
    double pushStrength = 48.0;
};

struct GrassBladeState {
    double thetaX = 0.0; // lean angle along +X (rad)
    double thetaZ = 0.0; // lean angle along +Z (rad)
    double omegaX = 0.0;
    double omegaZ = 0.0;
};

class GrassFieldSim {
public:
    explicit GrassFieldSim(const GrassFieldConfig& cfg = {});

    void reset();
    void step(double dt, const std::vector<GrassCollider2D>& colliders);

    // Runtime tuning
    void setStiffness(double k) { cfg_.stiffness = k; }
    void setDamping(double c) { cfg_.damping = c; }
    void setWindStrength(double w) { cfg_.windStrength = w; }

    int nx() const { return cfg_.nx; }
    int nz() const { return cfg_.nz; }
    const GrassFieldConfig& config() const { return cfg_; }
    const std::vector<GrassBladeState>& blades() const { return blades_; }

    Vec3 bladeBasePos(int ix, int iz) const;
    Vec3 bladeTipPos(int ix, int iz) const;
    double bladeBendMag(int ix, int iz) const;

    // Quantitative metrics
    double meanBendInDisk(double cx, double cz, double radius) const;
    double meanBendOutsideDisk(double cx, double cz, double radius) const;
    double maxBend() const;
    double totalSpringEnergy() const;

private:
    GrassFieldConfig cfg_;
    std::vector<GrassBladeState> blades_;
    double time_ = 0.0;
};

} // namespace mphys
