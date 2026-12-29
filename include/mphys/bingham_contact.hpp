#pragma once

// S11: quasi-static Bingham yield-stress stick-slip analytic contact solver, terrain-bent
// SDF with exact slope Lipschitz scaling, and one-way mover-to-thin-film deposition.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), src/slug.rs, PR #105
// (merged in 0498661).
// MIT License
//
// Copyright (c) 2026 tuzumi minami
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Model (Denny 1980 mucus): below a yield stress the film under a contact holds like a
// solid, above it it flows like a viscous liquid. A contact node moving over the ground at
// speed v drags with area * (yieldStress * sign(v) + drag * v); at rest it can hold any
// stress up to the yield stress. Inertia is negligible, so the body speed is the root of a
// piecewise-linear, strictly increasing force balance. Sorting the node speeds and sweeping
// once finds the piece (or the stuck breakpoint) that holds the root: O(N log N), no
// iteration, hence no divergence.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mphys {

// ---------------------------------------------------------------------------------------
// Bingham stick-slip balance
// ---------------------------------------------------------------------------------------

// One contact node. relativeSpeed is the speed of the node against the body along the
// motion axis (m/s); area is its contact area (m^2, >= 0).
struct BinghamNode {
    double relativeSpeed = 0.0;
    double area = 0.0;
};

enum class BinghamState : std::uint8_t {
    SlipBackward = 0,  // node moves backward over the ground
    Stick = 1,         // node is at rest over the ground
    SlipForward = 2,   // node moves forward over the ground
};

struct BinghamBalanceResult {
    double speed = 0.0;        // body drift speed (m/s)
    std::size_t stuck = 0;     // nodes at rest
    std::size_t forward = 0;   // nodes slipping forward
    std::size_t backward = 0;  // nodes slipping backward
    bool ok = false;           // false: invalid input, speed = 0
};

class BinghamBalanceSolver {
public:
    // Reserves scratch for up to maxNodes nodes. Call again to grow.
    void reserve(std::size_t maxNodes);

    // Body speed at which the drag of all nodes balances `force` (N, positive pushes the
    // body forward). drag = viscosity / filmThickness (Pa s / m). The input is not modified.
    // states, if non-null, receives one BinghamState per input node (same order).
    BinghamBalanceResult balance(const BinghamNode* nodes, std::size_t count, double yieldStress,
                                 double drag, double force, BinghamState* states = nullptr);

    // Force-balance residual of a candidate speed, relative to the force scale:
    // |force - dragSum - stuckForce| / scale, where stuckForce is the yield force the stuck
    // nodes must supply, clamped to their capacity +-yieldStress * stuckArea. 0 means the
    // candidate is an equilibrium. Uses the scratch buffer (no allocation after reserve).
    double residual(const BinghamNode* nodes, std::size_t count, double yieldStress, double drag,
                    double force, double speed);

    std::size_t capacity() const { return scratch_.capacity(); }

private:
    std::vector<BinghamNode> scratch_;
};

// ---------------------------------------------------------------------------------------
// Terrain-bent SDF
// ---------------------------------------------------------------------------------------

// Scale that keeps the gradient of a field warped by (x, y, z) -> (x, y - ground(x, z), z)
// at or below 1 when |grad ground| <= maxSlope: 2 / (s + sqrt(s^2 + 4)).
// It is the reciprocal of the largest singular value of the warp Jacobian.
double terrainLipschitzScale(double maxSlope);

// Distance to a shape defined in height-above-ground space. `liftedDistance` is a
// 1-Lipschitz signed distance of the shape in (x, height above ground, z); the result is
// never above the true distance and is 1-Lipschitz while the ground slope <= maxSlope.
// clipBelowGround cuts the shape at the ground (foot resting on the terrain).
float terrainBentSdf(float liftedDistance, float heightAboveGround, float maxSlope,
                     bool clipBelowGround = true);

// ---------------------------------------------------------------------------------------
// Thin-film deposition (one-way mover -> film)
// ---------------------------------------------------------------------------------------

// Trail left by one mover step, between two ground points in world x and z.
struct ThinFilmDeposit {
    double fromX = 0.0, fromZ = 0.0;
    double toX = 0.0, toZ = 0.0;
    double width = 0.0;   // m
    double volume = 0.0;  // m^3, >= 0
};

// Thickness grid of square cells. Cell (x, y) covers [origin + x*cell, origin + (x+1)*cell).
class ThinFilmGrid {
public:
    bool initialize(double originX, double originZ, std::size_t columns, std::size_t rows, double cell);

    // Spreads the volume over a strip with round ends, thickest in the middle, weights
    // normalized over all covered cell centres (inside and outside the grid), so the share
    // outside the grid is lost and nothing is created. Returns false (grid unchanged) for
    // invalid input. No allocation.
    bool depositToThinFilm(const ThinFilmDeposit& d);

    // Volume accepted by the last successful deposit (m^3), for conservation checks.
    double lastAcceptedVolume() const { return lastAccepted_; }

    double thickness(std::size_t x, std::size_t y) const;
    // Thickness at a world position, 0 outside.
    double sample(double x, double z) const;
    double volume() const;
    bool allNonNegative() const;
    void clear();

    std::size_t columns() const { return columns_; }
    std::size_t rows() const { return rows_; }
    double cell() const { return cell_; }
    const std::vector<double>& data() const { return thickness_; }

    std::uint64_t stateHash() const;

private:
    double originX_ = 0.0, originZ_ = 0.0, cell_ = 1.0;
    std::size_t columns_ = 0, rows_ = 0;
    double lastAccepted_ = 0.0;
    std::vector<double> thickness_;
};

// ---------------------------------------------------------------------------------------
// Bingham crawler (slug gait), optional driver that exercises balance() every step
// ---------------------------------------------------------------------------------------

struct BinghamCrawlerParams {
    float length = 0.06f;
    float width = 0.012f;
    float mass = 0.004f;
    std::size_t segments = 240;
    float yieldStress = 200.0f;
    float viscosity = 1.0f;
    float mucusThickness = 15e-6f;
    float wavelength = 0.012f;
    float waveSpeed = 0.012f;
    float contraction = 0.4f;
    float duty = 0.3f;
    float gravity = 9.81f;

    static BinghamCrawlerParams garden() { return BinghamCrawlerParams{}; }
    bool valid() const;
    double footArea() const;
    // Strain between the waves; body speed / wave speed when those parts do not move.
    float stretch() const;
};

using GroundFn = float (*)(double x, double z, void* user);
using HeadingFn = float (*)(float crawled, void* user);

class BinghamCrawler {
public:
    // Ground and heading callbacks are not stored; pass the same ones to every step.
    bool initialize(const BinghamCrawlerParams& p, double headX, double headZ, GroundFn ground,
                    void* groundUser, HeadingFn heading, void* headingUser);

    // Advances by dt. Fails (state unchanged) for invalid dt or a move beyond one body length.
    bool step(float dt, GroundFn ground, void* groundUser, HeadingFn heading, void* headingUser,
              ThinFilmDeposit* deposit = nullptr);

    double time() const { return time_; }
    double speed() const { return speed_; }
    double distance() const { return head_; }
    double secreted() const { return secreted_; }
    void headPosition(double& x, double& y, double& z) const;
    const BinghamCrawlerParams& params() const { return params_; }

    std::uint64_t stateHash() const;

private:
    struct PathNode {
        double distance;
        double x, y, z;
    };
    void along(double distance, double& x, double& y, double& z, double& tx, double& ty, double& tz) const;
    bool extend(double head, GroundFn ground, void* user, HeadingFn heading, void* headingUser);

    BinghamCrawlerParams params_;
    double time_ = 0.0, head_ = 0.0, speed_ = 0.0, secreted_ = 0.0;
    double behindX_ = -1.0, behindZ_ = 0.0;
    std::vector<PathNode> path_;  // ring-free: kept compact by erase at front into scratch
    std::vector<PathNode> ahead_, back_, savedPath_;
    std::vector<BinghamNode> segments_;
    BinghamBalanceSolver solver_;
    bool ready_ = false;
};

}  // namespace mphys
