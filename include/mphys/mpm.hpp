#pragma once

#include "mphys/math.hpp"
#include <vector>

namespace mphys {

// ============================================================================
// 6.3 2D MLS-MPM (Moving Least Squares Material Point Method + APIC + Neo-Hookean)
// ============================================================================
struct MPMConfig2D {
    int gridRes = 40;          // Domain is [0, 1] x [0, 1]
    double youngsModulus = 600.0;
    double poissonRatio = 0.25;
    double gravityY = -9.81;
    bool enablePlasticity = false; // Optional snow-style singular value clamping
    double critCompression = 0.025;
    double critStretch = 0.0075;
};

struct MPMParticle2D {
    Vec2 pos{0.5, 0.5};
    Vec2 vel{0.0, 0.0};
    double mass = 1.0;
    double vol0 = 1.0;
    double F[2][2] = {{1.0, 0.0}, {0.0, 1.0}};
    double C[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
};

class MLSMPM2DSim {
public:
    explicit MLSMPM2DSim(const MPMConfig2D& cfg = {});

    void addElasticBlock(const Vec2& minCorner, const Vec2& size, int nx, int ny,
                         const Vec2& initVel = {0.0, 0.0});

    void step(double dt);

    const std::vector<MPMParticle2D>& particles() const { return p_; }
    const MPMConfig2D& config() const { return cfg_; }

    double totalParticleMass() const;
    double lastGridMass() const { return lastGridMass_; }
    double centerOfMassY() const;
    bool hasNaN() const;

private:
    MPMConfig2D cfg_;
    double dx_ = 0.025;
    double invDx_ = 40.0;
    double mu_ = 0.0;
    double lambda_ = 0.0;

    std::vector<MPMParticle2D> p_;
    std::vector<double> gridM_;
    std::vector<Vec2> gridV_;
    double lastGridMass_ = 0.0;
};

} // namespace mphys
