#pragma once

#include "mphys/math.hpp"
#include "mphys/snapshot.hpp"
#include <cstdint>
#include <vector>

namespace mphys {

// ============================================================================
// 6.4A 2D Shallow Water Equations (Conservative Heightfield h, hu, hv)
// ============================================================================
struct ShallowWaterConfig {
    int nx = 48;
    int ny = 48;
    double dx = 0.1;
    double gravity = 9.81;
    double baseHeight = 1.0;
    double damping = 0.998;
};

class ShallowWater2D {
public:
    explicit ShallowWater2D(const ShallowWaterConfig& cfg = {});

    // Inject a smooth Gaussian droplet / wave impulse centered at (cx, cy)
    void addDrop(int cx, int cy, double radiusCells, double amplitude);

    // Conservative Lax-Friedrichs finite-volume step with reflective boundaries
    void step(double dt);

    int nx() const { return cfg_.nx; }
    int ny() const { return cfg_.ny; }
    const std::vector<double>& height() const { return h_; }
    const ShallowWaterConfig& config() const { return cfg_; }

    // Cell-centred depth-averaged velocity (x, y) of cell (x, y); clamped to the grid.
    Vec2 cellVelocity(int x, int y) const;
    // Add depth-averaged momentum (hu, hv) to one cell. Out-of-range cells are ignored.
    void addMomentum(int x, int y, double dhu, double dhv);
    // Add a height increment to one cell (used for volume displacement).
    void addHeight(int x, int y, double dh);

    double totalVolume() const;
    double maxHeightDeviation() const;
    bool hasNaN() const;

    const std::vector<double>& momentumX() const { return hu_; }
    const std::vector<double>& momentumY() const { return hv_; }
    double time() const { return time_; }
    std::uint64_t stepCount() const { return steps_; }
    // Raw bits of h, hu, hv, the swapped-out previous buffers, time and step count.
    std::uint64_t stateHash() const;
    // Bit-exact snapshot (symplect3d PR #52 design); reuses the buffer capacity.
    void exportSnapshot(std::vector<std::uint8_t>& out) const;
    // Validates everything first; on failure the grid is left bit-identical. nx and ny must match.
    SnapshotError restoreSnapshot(const std::uint8_t* data, std::size_t size);

private:
    int idx(int x, int y) const { return y * cfg_.nx + x; }

    ShallowWaterConfig cfg_;
    std::vector<double> h_, hu_, hv_;
    std::vector<double> hNext_, huNext_, hvNext_;
    std::vector<double> fhX_, fuX_, fvX_;
    std::vector<double> fhY_, fuY_, fvY_;
    double time_ = 0.0;
    std::uint64_t steps_ = 0;
};

// ============================================================================
// 6.4B 2D Interactive Ground Fog (Semi-Lagrangian Advection + Character Wake)
// ============================================================================
struct InteractiveFogConfig {
    int nx = 48;
    int ny = 48;
    double dx = 0.1;
    double ambientDensity = 0.85;
    double refillRate = 0.15;
    double velocityDecay = 0.96;
};

class InteractiveFog2D {
public:
    explicit InteractiveFog2D(const InteractiveFogConfig& cfg = {});

    // Inject character movement wake at world position (wx, wy) with velocity (vx, vy)
    void addCharacterWake(double wx, double wy, double vx, double vy, double radiusWorld);

    void step(double dt);

    int nx() const { return cfg_.nx; }
    int ny() const { return cfg_.ny; }
    const std::vector<double>& density() const { return rho_; }
    const std::vector<double>& velX() const { return vx_; }
    const std::vector<double>& velY() const { return vy_; }
    const InteractiveFogConfig& config() const { return cfg_; }

    double sampleDensity(double wx, double wy) const;
    double minDensity() const;
    bool hasNaN() const;

private:
    int idx(int x, int y) const { return y * cfg_.nx + x; }
    double bilerp(const std::vector<double>& field, double gx, double gy) const;

    InteractiveFogConfig cfg_;
    std::vector<double> rho_, rhoTmp_;
    std::vector<double> vx_, vy_, vxTmp_, vyTmp_;
};

} // namespace mphys
