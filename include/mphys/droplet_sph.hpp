#pragma once

#include "mphys/math.hpp"
#include <vector>

namespace mphys {

enum class DropletMode {
    ZeroGravityBlob,
    MicroplateWell
};

struct DropletSphConfig {
    DropletMode mode = DropletMode::MicroplateWell;
    double smoothingH = 0.095;
    double restDensity = 1000.0;
    double particleMass = 1.65;
    double stiffness = 12.0;
    double viscosity = 0.14;
    double surfaceTension = 2.6;     // Akinci cohesion + curvature gamma
    double adhesionStrength = 4.2;   // > 0 hydrophilic (concave meniscus), <= 0 hydrophobic (flat/convex)
    double gravityY = -9.81;

    // 96-well microplate cross-section bounds (world units)
    double wellLeft = -0.55;
    double wellRight = 0.55;
    double wellBottom = 0.0;
    double wellTop = 1.45;
};

struct DropletParticle2D {
    Vec2 pos{0.0, 0.0};
    Vec2 vel{0.0, 0.0};
    Vec2 force{0.0, 0.0};
    Vec2 normal{0.0, 0.0};
    double density = 1000.0;
    double pressure = 0.0;
};

class DropletSph2D {
public:
    explicit DropletSph2D(const DropletSphConfig& cfg = {});

    void reset();
    void step(double dt, int substeps = 4);
    void emitPipetteDroplet();

    void setSurfaceTension(double gamma) { cfg_.surfaceTension = gamma; }
    void setAdhesionStrength(double beta) { cfg_.adhesionStrength = beta; }

    const DropletSphConfig& config() const { return cfg_; }
    const std::vector<DropletParticle2D>& particles() const { return particles_; }
    // Scripted-scene state access (e.g. screen-glass droplets).
    std::vector<DropletParticle2D>& mutableParticles() { return particles_; }
    const std::vector<Vec2>& boundaryParticles() const { return boundary_; }

    // Shape circularity diagnostics (for zero-gravity blob test)
    double boundingAspectRatio() const;
    double radiusStdDevRatio() const;

    // Meniscus height diagnostics in MicroplateWell mode: wallY - centerY
    // Positive => concave meniscus (hydrophilic wall); <= 0 => flat/convex meniscus
    double wallSurfaceY() const;
    double centerSurfaceY() const;
    double meniscusDeltaY() const { return wallSurfaceY() - centerSurfaceY(); }
    bool hasNaN() const;

private:
    void buildWellBoundary();
    void stepSub(double sdt);

    DropletSphConfig cfg_;
    std::vector<DropletParticle2D> particles_;
    std::vector<Vec2> boundary_;
};

} // namespace mphys
