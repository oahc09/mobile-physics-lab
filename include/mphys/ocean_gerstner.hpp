#pragma once

#include "mphys/math3d.hpp"
#include "mphys/shallow_water.hpp"

#include <vector>

namespace mphys {

// ---------------------------------------------------------------------------
// Multi-directional Gerstner ocean (deep-water dispersion by default)
// ---------------------------------------------------------------------------
struct GerstnerWave {
    double wavelength = 8.0;
    double amplitude = 0.2;
    double steepness = 0.5;     // Q in [0, 1]
    double dirX = 1.0;
    double dirZ = 0.0;
    double phase = 0.0;
    double speed = 0.0;         // angular speed; <= 0 means sqrt(g * k)
};

struct GerstnerSample {
    Vec3 position{0, 0, 0};     // displaced position of rest point (x0, 0, z0)
    Vec3 velocity{0, 0, 0};     // orbital velocity
    Vec3 normal{0, 1, 0};       // analytic unit normal
    double jacobian = 1.0;      // horizontal Jacobian determinant (> 0: no folding)
};

struct OceanHeightSample {
    double height = 0.0;
    Vec3 normal{0, 1, 0};
    Vec3 velocity{0, 0, 0};
    double restX = 0.0;         // recovered phase-space coordinate
    double restZ = 0.0;
    double residual = 0.0;      // horizontal inversion residual (m)
};

class GerstnerOceanSim {
public:
    explicit GerstnerOceanSim(double gravity = 9.81, double seaLevel = 0.0, double maxSteepnessSum = 0.95);

    void clearWaves() { waves_.clear(); prepared_.clear(); }
    void addWave(const GerstnerWave& w);
    const std::vector<GerstnerWave>& waves() const { return waves_; }

    double steepnessSum() const;        // sum Q_i k_i A_i after normalization
    double maxSteepnessSum() const { return qMax_; }
    double seaLevel() const { return seaLevel_; }
    double gravity() const { return gravity_; }

    // Analytic evaluation at rest (phase-space) coordinates.
    GerstnerSample evalSurface(double x0, double z0, double t) const;

    // Invert the horizontal displacement: world (x, z) -> rest (x0, z0), 4 fixed-point steps.
    OceanHeightSample evalHeightAtXZ(double x, double z, double t, int iterations = 4) const;

private:
    void normalizeSteepness();
    // Rebuild the per-wave precomputed cache (k, omega, Q*A, direction products).
    void rebuildCache();
    GerstnerSample evalCached(double x0, double z0, double t, double j[4]) const;

    double gravity_;
    double seaLevel_;
    double qMax_;
    std::vector<GerstnerWave> waves_;

    struct PreparedWave {
        double k = 0.0;
        double omega = 0.0;
        double amplitude = 0.0;
        double qa = 0.0;       // steepness * amplitude
        double dirX = 1.0;
        double dirZ = 0.0;
        double phase = 0.0;
        double kdx = 0.0;      // k * dirX
        double kdz = 0.0;      // k * dirZ
        double qaKdx2 = 0.0;   // Q*A*k*dirX*dirX
        double qaKdxdz = 0.0;  // Q*A*k*dirX*dirZ
        double qaKdz2 = 0.0;   // Q*A*k*dirZ*dirZ
    };
    std::vector<PreparedWave> prepared_;
};

// ---------------------------------------------------------------------------
// Layered surface: infinite Gerstner swell + local ShallowWater2D window
// ---------------------------------------------------------------------------
struct OceanWindowConfig {
    int nx = 64;
    int ny = 64;
    double dx = 0.25;
    double originX = -8.0;      // world position of cell (0, 0)
    double originZ = -8.0;
    double baseDepth = 1.0;
    double edgeFade = 0.2;      // fraction of window width used for edge fade
    double damping = 0.995;
    bool includeLocalFlow = false; // add the windowed shallow-water velocity to evalHeightAtXZ
};

class OceanLayeredSurface {
public:
    explicit OceanLayeredSurface(const GerstnerOceanSim& ocean = GerstnerOceanSim{},
                                 const OceanWindowConfig& window = {});

    GerstnerOceanSim& ocean() { return ocean_; }
    const GerstnerOceanSim& ocean() const { return ocean_; }
    ShallowWater2D& shallowWater() { return sw_; }
    const ShallowWater2D& shallowWater() const { return sw_; }
    const OceanWindowConfig& window() const { return win_; }

    double time() const { return time_; }
    void setTime(double t) { time_ = t; }

    // Window weight in [0, 1]; exactly 0 outside the window and on its border.
    double windowWeight(double worldX, double worldZ) const;
    // Windowed shallow-water deviation (bilinear), 0 outside.
    double localDeviation(double worldX, double worldZ) const;
    // Windowed shallow-water velocity in world (x, 0, z), 0 outside.
    Vec3 localFlow(double worldX, double worldZ) const;

    OceanHeightSample evalHeightAtXZ(double worldX, double worldZ, double t) const;
    OceanHeightSample evalHeightAtXZ(double worldX, double worldZ) const { return evalHeightAtXZ(worldX, worldZ, time_); }

    void injectWake(double worldX, double worldZ, double radius, double impulse);
    void step(double dt);

    double maxLocalDisturbance() const;
    // Max |deviation| on the outermost ring of cells.
    double maxBoundaryDisturbance() const;

private:
    double sampleDeviation(double worldX, double worldZ) const;

    GerstnerOceanSim ocean_;
    OceanWindowConfig win_;
    ShallowWater2D sw_;
    double time_ = 0.0;
};

// ---------------------------------------------------------------------------
// Multi-probe rigid-body buoyancy
// ---------------------------------------------------------------------------
struct BuoyancyProbe {
    Vec3 localPos{0, 0, 0};
    double radius = 0.1;        // half-height of the represented vertical column
    double volume = 0.0;        // represented volume
};

struct BuoyancyBody {
    double mass = 1.0;
    Vec3 inertiaDiag{1, 1, 1};  // body-frame principal inertia
    Vec3 position{0, 0, 0};
    Quat orientation = Quat::identity();
    Vec3 linearVelocity{0, 0, 0};
    Vec3 angularVelocity{0, 0, 0};
    Vec3 halfExtents{0.5, 0.25, 0.5};
    std::vector<BuoyancyProbe> probes;
    double lastSubmergedFraction = 0.0;

    Vec3 worldPoint(const Vec3& local) const { return position + orientation.rotate(local); }
    double pitchDeg() const;    // rotation about local X mapped to world
    double rollDeg() const;
    bool isFinite() const;
};

struct BuoyancyConfig {
    double waterDensity = 1000.0;
    double gravity = 9.81;
    double linearDrag = 1.2;     // coefficient on probe relative velocity
    double angularDrag = 0.6;
    bool writeWake = true;
    double wakeGain = 0.35;
    double maxWakeImpulse = 0.08;
};

class BuoyancyWorld {
public:
    explicit BuoyancyWorld(OceanLayeredSurface* surface, const BuoyancyConfig& cfg = {});

    // Box hull with nx*ny*nz probes laid out on a regular lattice inside the box.
    static BuoyancyBody makeBoxHull(const Vec3& halfExtents, double density,
                                    int nx = 2, int ny = 2, int nz = 2);

    int addBody(const BuoyancyBody& body);
    BuoyancyBody& body(int i) { return bodies_[static_cast<size_t>(i)]; }
    const BuoyancyBody& body(int i) const { return bodies_[static_cast<size_t>(i)]; }
    int bodyCount() const { return static_cast<int>(bodies_.size()); }

    void step(double dt);

    OceanLayeredSurface* surface() { return surface_; }
    double maxInjectedWake() const { return maxInjectedWake_; }
    const BuoyancyConfig& config() const { return cfg_; }

private:
    OceanLayeredSurface* surface_;
    BuoyancyConfig cfg_;
    std::vector<BuoyancyBody> bodies_;
    double maxInjectedWake_ = 0.0;

    struct WakeReq { double x, z, r, impulse; };
    std::vector<WakeReq> wakes_; // scratch reused across step() calls
};

} // namespace mphys
