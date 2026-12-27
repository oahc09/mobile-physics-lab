#pragma once

#include "mphys/math.hpp"
#include <vector>

namespace mphys {

enum class FluidSolverType {
    PBF,
    WCSPH,
    DFSPH
};

struct Fluid2DConfig {
    FluidSolverType solver = FluidSolverType::PBF;
    double domainWidth = 3.0;
    double domainHeight = 2.4;
    double h = 0.11;               // Smoothing radius
    double restDensity = 1000.0;
    double particleMass = 1.0;     // Auto-calibrated in constructor if <= 0
    double gravityY = -9.81;
    int pbfIterations = 4;
    double pbfEpsilon = 200.0;
    double xsphViscosity = 0.015;
    double vorticityEps = 0.002;
    // WCSPH params
    double wcsphStiffness = 350.0;
    double wcsphViscosity = 0.08;
    // DFSPH params
    int dfsphMaxIters = 12;
    double dfsphDensityErrTol = 0.002;
};

struct FluidParticle2D {
    Vec2 pos{0.0, 0.0};
    Vec2 predPos{0.0, 0.0};
    Vec2 vel{0.0, 0.0};
    double density = 1000.0;
    double lambda = 0.0;
    double alpha = 0.0; // DFSPH factor
};

class Fluid2DSim {
public:
    Fluid2DSim(const Fluid2DConfig& cfg, int cols = 14, int rows = 14);

    void step(double dt);

    const std::vector<FluidParticle2D>& particles() const { return p_; }
    // Scripted-scene state access (Physics Gym events). Keep the particle count unchanged.
    std::vector<FluidParticle2D>& mutableParticles() { return p_; }
    const Fluid2DConfig& config() const { return cfg_; }

    // Metrics
    double avgPositiveDensityError() const;
    double maxSpeed() const;
    bool hasNaN() const;
    bool allInsideDomain() const;

private:
    void buildNeighbors();
    double poly6(double rSq) const;
    Vec2 spikyGrad(const Vec2& rVec, double r) const;
    void enforceBoundary(FluidParticle2D& pt, double restitution = 0.2) const;

    void stepPBF(double dt);
    void stepWCSPH(double dt);
    void stepDFSPH(double dt);

    Fluid2DConfig cfg_;
    double h2_ = 0.0;
    double poly6Coeff_ = 0.0;
    double spikyGradCoeff_ = 0.0;
    double wDq_ = 0.0;

    std::vector<FluidParticle2D> p_;
    std::vector<std::vector<int>> neighbors_;
};

} // namespace mphys
