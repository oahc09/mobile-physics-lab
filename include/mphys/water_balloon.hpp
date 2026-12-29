#pragma once

// Water balloons: a closed rubber membrane around an incompressible fluid,
// with Neo-Hookean + Tension Field Theory (TFT) elasticity, water-area lumped mass,
// 2 ms smoothed inertial hydrostatic pressure gradient, 2-pass volume projection,
// SDF contact with Coulomb friction, adaptive stability substepping, 4-way orthogonal
// great-circle progressive rupture, and volume/momentum-conserving water particle export.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #107 (0498661),
// src/balloon.rs and tests/balloon.rs.
//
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
// Design guarantees:
//   - Pure C++17, zero third-party dependencies.
//   - All solver scratch, atomic-rollback backup, crack topology and split vertex capacity
//     are pre-allocated in init(); stepWith() (including rupture & progressive crack opening)
//     performs 0 heap allocations.
//   - Bit-exact determinism: uses only +, -, *, / and sqrt in the stepping loop; output bits
//     are identical regardless of WorkerPool thread count.

#include "mphys/pbmpm2d.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/snapshot.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mphys {

// Lightweight 32-bit float 3-vector matching symplect3d's f32 solver arithmetic.
struct BalloonVec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr BalloonVec3() = default;
    constexpr BalloonVec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    BalloonVec3 operator+(const BalloonVec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    BalloonVec3 operator-(const BalloonVec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    BalloonVec3 operator-() const { return {-x, -y, -z}; }
    BalloonVec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    BalloonVec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    BalloonVec3& operator+=(const BalloonVec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    BalloonVec3& operator-=(const BalloonVec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    BalloonVec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
    BalloonVec3& operator/=(float s) { x /= s; y /= s; z /= s; return *this; }

    bool operator==(const BalloonVec3& o) const { return x == o.x && y == o.y && z == o.z; }
    bool operator!=(const BalloonVec3& o) const { return !(*this == o); }

    float dot(const BalloonVec3& o) const { return x * o.x + y * o.y + z * o.z; }
    BalloonVec3 cross(const BalloonVec3& o) const {
        return {
            y * o.z - z * o.y,
            z * o.x - x * o.z,
            x * o.y - y * o.x
        };
    }
    float lengthSquared() const { return x * x + y * y + z * z; }
    float length() const { return std::sqrt(lengthSquared()); }
    bool isFinite() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
};

inline BalloonVec3 operator*(float s, const BalloonVec3& v) { return {v.x * s, v.y * s, v.z * s}; }

// Physical properties of a balloon skin in SI units, independent of the mesh.
struct BalloonMembrane {
    float radius = 0.025f;         // unstretched sphere radius (m)
    float thickness = 0.25e-3f;    // unstretched thickness h0 (m)
    float shearModulus = 0.4e6f;   // shear modulus mu (Pa)
    float density = 930.0f;        // skin density (kg/m^3)
    float breakStretch = 6.0f;     // largest principal stretch that the skin survives
    float damping = 1e-3f;         // internal edge-length friction time constant (s)
    float friction = 0.6f;         // Coulomb friction coefficient against colliders

    static constexpr BalloonMembrane naturalRubber() {
        return BalloonMembrane{0.025f, 0.25e-3f, 0.4e6f, 930.0f, 6.0f, 1e-3f, 0.6f};
    }

    bool isValid() const;
};

// Time step and environment for WaterBalloon::stepWith(). Default is one frame at 30 fps.
struct BalloonStep {
    float dt = 1.0f / 30.0f;                        // duration of the whole step (s)
    std::uint32_t substeps = 1;                     // minimum substeps within dt
    BalloonVec3 gravity = {0.0f, -9.81f, 0.0f};     // gravity (m/s^2)
    float crackSpeed = 50.0f;                       // crack tip speed along stretched skin (m/s)
};

// A parcel of the released water. See WaterBalloon::waterPoints().
struct WaterPoint {
    BalloonVec3 position; // m
    BalloonVec3 velocity; // m/s
    float volume = 0.0f;  // m^3

    bool operator==(const WaterPoint& o) const {
        return position == o.position && velocity == o.velocity && volume == o.volume;
    }
    bool operator!=(const WaterPoint& o) const { return !(*this == o); }
};

enum class BalloonError : std::uint32_t {
    Ok = 0,
    InvalidMembrane,
    InvalidSubdivisions,
    InvalidPlacement,
    InvalidTriangles,
    InvalidMasses,
    InvalidStep,
    InvalidState,
    TooManySubsteps,
    NonFiniteUpdate,
    NonFiniteContact,
    InvalidWaterSpacing,
    WaterSpacingTooFine,
    WaterSpacingTooCoarse,
    WaterVolumeOutOfRange,
    WaterVelocityOutOfRange,
};

const char* balloonErrorName(BalloonError err);

// General SDF query callback: returns signed distance in meters (+inf for open space).
using BalloonSdfFn = float (*)(const BalloonVec3& p, void* ctx);

// Closed Neo-Hookean + TFT rubber membrane filled with incompressible water.
class WaterBalloon {
public:
    static constexpr float kWaterDensity = 1000.0f;       // kg/m^3
    static constexpr std::uint32_t kMaxSubdivisions = 6;  // up to 40,962 vertices
    static constexpr std::size_t kParallelTriangles = 4096;
    static constexpr std::size_t kBlockSize = 512;
    static constexpr std::uint64_t kMaxSubsteps = 1ULL << 20;
    static constexpr std::size_t kMaxWaterPoints = 1ULL << 24;
    static constexpr float kAccelerationTime = 2e-3f;     // 2 ms inertial hydrostatic smoothing
    static constexpr float kArmEnd = -0.8f;               // crack arm stop cosine

    // Initializes a spherical balloon of radius (stretch * membrane.radius) around centre,
    // at rest, on an icosphere subdivided 'subdivisions' times (0..6).
    // Pre-allocates all runtime scratch, backup, and rupture split buffers.
    BalloonError init(const BalloonMembrane& membrane,
                      std::uint32_t subdivisions,
                      const BalloonVec3& centre,
                      float stretch);

    // Advances the balloon by step.dt using a function pointer + context (0 heap allocs).
    // Optional WorkerPool parallelizes triangle evaluation for meshes >= kParallelTriangles;
    // output bits are identical regardless of thread count.
    // On any error, the balloon state is atomically rolled back (0 heap allocs).
    BalloonError stepWith(const BalloonStep& step,
                          BalloonSdfFn collider,
                          void* colliderCtx = nullptr,
                          WorkerPool* pool = nullptr);

    // Template convenience overload for any callable float(const BalloonVec3&) (0 heap allocs).
    template <class ColliderFn>
    BalloonError stepWith(const BalloonStep& step,
                          const ColliderFn& collider,
                          WorkerPool* pool = nullptr) {
        auto tramp = [](const BalloonVec3& p, void* ctx) -> float {
            return (*static_cast<const ColliderFn*>(ctx))(p);
        };
        return stepWith(step, tramp, const_cast<void*>(static_cast<const void*>(&collider)), pool);
    }

    // Convenience: open space (no collider).
    BalloonError stepFree(const BalloonStep& step, WorkerPool* pool = nullptr);

    // Exports the enclosed water (or the snapshot captured at rupture) as volume- and
    // linear-momentum-conserving grid parcels with 'spacing' meters.
    BalloonError waterPoints(float spacing, std::vector<WaterPoint>& out) const;

    // FNV-1a 64-bit hash of raw IEEE-754 position and velocity bits (SoA order: px, py, pz, vx, vy, vz).
    std::uint64_t stateHash() const;

    // Vertex accessors (SoA layout).
    std::size_t vertexCount() const { return unit_.size(); }
    std::size_t triangleCount() const { return triangles_.size(); }

    BalloonVec3 position(std::size_t i) const { return {posX_[i], posY_[i], posZ_[i]}; }
    BalloonVec3 velocity(std::size_t i) const { return {velX_[i], velY_[i], velZ_[i]}; }
    void setPosition(std::size_t i, const BalloonVec3& p) { posX_[i] = p.x; posY_[i] = p.y; posZ_[i] = p.z; }
    void setVelocity(std::size_t i, const BalloonVec3& v) { velX_[i] = v.x; velY_[i] = v.y; velZ_[i] = v.z; }

    // Direct SoA spans for zero-copy rendering / inspection.
    const std::vector<float>& posX() const { return posX_; }
    const std::vector<float>& posY() const { return posY_; }
    const std::vector<float>& posZ() const { return posZ_; }
    const std::vector<float>& velX() const { return velX_; }
    const std::vector<float>& velY() const { return velY_; }
    const std::vector<float>& velZ() const { return velZ_; }

    // Triangles wound outward.
    const std::vector<std::array<std::uint32_t, 3>>& triangles() const { return triangles_; }

    const BalloonMembrane& membrane() const { return membrane_; }
    float volume() const { return static_cast<float>(signedVolume()); }
    float waterVolume() const { return static_cast<float>(waterVolume_); }
    double waterVolumeDouble() const { return waterVolume_; }

    // Mass carried by vertex i in kg (skin + water share while intact, skin only after rupture).
    float vertexMass(std::size_t i) const {
        return ruptured_ ? skinMass_[i] : (skinMass_[i] + waterMass_[i]);
    }

    float pressure() const { return pressure_; }
    BalloonVec3 contactForce() const { return contactForce_; }
    bool isRuptured() const { return ruptured_; }

    void pin(std::size_t vertex) {
        pinned_[vertex] = 1;
        velX_[vertex] = velY_[vertex] = velZ_[vertex] = 0.0f;
    }
    void unpin(std::size_t vertex) { pinned_[vertex] = 0; }
    bool isPinned(std::size_t vertex) const { return pinned_[vertex] != 0; }

private:
    struct Rest {
        float inv00 = 0.0f;
        float inv01 = 0.0f;
        float inv11 = 0.0f;
        float area = 0.0f;
    };

    struct Element {
        BalloonVec3 force[3] = {};
        BalloonVec3 cross = {};
        float stretch2 = 0.0f;
    };

    struct CutEvent {
        std::uint32_t triangle = 0;
        std::uint8_t edge = 0;
        float time = 0.0f;
    };

    struct EdgeEntry {
        std::uint32_t u = 0;
        std::uint32_t v = 0;
        std::uint32_t tri = 0;
        std::uint8_t edge = 0;
    };

    struct ReleasedSnapshot {
        std::vector<BalloonVec3> positions;
        std::vector<BalloonVec3> velocities;
        std::vector<float> waterMass;
        std::vector<std::array<std::uint32_t, 3>> triangles;
    };

    struct BackupState {
        std::vector<float> posX, posY, posZ;
        std::vector<float> velX, velY, velZ;
        std::vector<std::array<std::uint32_t, 3>> triangles;
        std::vector<float> skinMass;
        std::vector<float> waterMass;
        std::vector<std::uint8_t> pinned;
        std::vector<BalloonVec3> unit;
        std::vector<std::array<std::uint8_t, 3>> cut;
        float pressure = 0.0f;
        BalloonVec3 contactForce = {};
        bool hasAcceleration = false;
        BalloonVec3 acceleration = {};
        bool ruptured = false;
        std::size_t cutCount = 0;
        std::size_t cutNext = 0;
        float tearAge = 0.0f;
    };

    void saveBackup();
    void restoreBackup();

    BalloonError checkState() const;
    float stableSubstep();
    BalloonError advance(const BalloonStep& step,
                         BalloonSdfFn collider,
                         void* colliderCtx,
                         WorkerPool* pool);
    void evaluate(const BalloonVec3& gradientField, float h, WorkerPool* pool);
    BalloonError substep(float h,
                         const BalloonVec3& gravity,
                         const BalloonVec3& gradientField,
                         BalloonSdfFn collider,
                         void* colliderCtx,
                         BalloonVec3& outMomentumDelta,
                         double& outMultiplier,
                         double outNormalImpulse[3]);

    double signedVolume() const;
    double volumeOfScratchPos() const;

    void captureReleasedSnapshot();
    void rupture(std::size_t seed, float crackSpeed);
    void planCracks(std::size_t seed, float crackSpeed);
    bool openCracks(float h);
    void splitVertex(std::uint32_t vertex);

    static Element membraneElement(const Rest& rest, const BalloonVec3 x[3], float sheet);
    static std::size_t mostStretched(const std::vector<Element>& elements, float limit, bool& found);

    // Primary simulation state
    BalloonMembrane membrane_{};
    std::vector<float> posX_, posY_, posZ_;
    std::vector<float> velX_, velY_, velZ_;
    std::vector<std::array<std::uint32_t, 3>> triangles_;
    std::vector<Rest> rest_;
    std::vector<float> skinMass_;
    std::vector<float> waterMass_;
    std::vector<std::uint8_t> pinned_;
    std::vector<BalloonVec3> unit_;
    std::vector<std::array<std::uint8_t, 3>> cut_;

    double waterVolume_ = 0.0;
    float pressure_ = 0.0f;
    BalloonVec3 contactForce_ = {};
    bool hasAcceleration_ = false;
    BalloonVec3 acceleration_ = {};

    // Rupture state (all pre-allocated in init())
    bool ruptured_ = false;
    ReleasedSnapshot released_;
    std::vector<CutEvent> cuts_;
    std::size_t cutNext_ = 0;
    float tearAge_ = 0.0f;

    // Pre-built intact-mesh CSR adjacency & sorted edge table for 0-alloc planCracks()
    std::vector<std::uint32_t> nbrOffsets_;
    std::vector<std::uint32_t> nbrTargets_;
    std::vector<EdgeEntry> edgeTable_;

    // Pre-allocated scratch buffers (0 heap allocations in stepWith / rupture / openCracks)
    std::vector<Element> scratchElements_;
    std::vector<float> scratchSpring_;
    std::vector<float> scratchDashpot_;
    std::vector<float> scratchIncident_;
    std::vector<float> scratchShare_;
    std::vector<BalloonVec3> scratchForce_;
    std::vector<BalloonVec3> scratchGrad_;
    std::vector<float> scratchMass_;
    std::vector<float> scratchInvMass_;
    std::vector<BalloonVec3> scratchOldPos_;
    std::vector<BalloonVec3> scratchBeforeVel_;
    std::vector<BalloonVec3> scratchPos_;
    std::vector<BalloonVec3> scratchVel_;
    std::vector<std::uint8_t> scratchTaken_;
    std::vector<std::uint32_t> scratchTouched_;
    std::vector<std::uint32_t> scratchAround_;
    std::vector<std::uint32_t> scratchFan_;
    std::vector<std::uint32_t> scratchStack_;
    std::vector<float> scratchShares_;

    // Pre-allocated atomic rollback buffer
    BackupState backup_;
};

// ============================================================================
// Bridge: WaterBalloon released water -> PB-MPM 2D (M1) Liquid handoff
// ============================================================================
struct PbMpm2DHandoffConfig {
    float originX = 0.0f;          // world X (m) mapped to gridOffsetX
    float originY = 0.0f;          // world Y (m) mapped to gridOffsetY
    float gridOffsetX = 32.0f;     // PB-MPM grid cell X for world originX
    float gridOffsetY = 6.0f;      // PB-MPM grid cell Y for world originY
    float cellsPerMeter = 160.0f;  // world meters -> PB-MPM grid cells
    float subDt = 1.0f / 60.0f;    // PB-MPM substep dt for velocity -> displacement scaling
    float zSliceHalfWidth = 0.0f;  // if > 0, only inject points within |z - zCenter| <= halfWidth
    float zCenter = 0.0f;
    float particleMass = 1.0f;
};

struct PbMpm2DHandoffResult {
    int injectedCount = 0;
    float totalWorldVolume = 0.0f; // m^3 of injected parcels
    float totalWorldMass = 0.0f;   // kg of injected parcels (density = 1000 kg/m^3)
    float meanVelX = 0.0f;         // m/s
    float meanVelY = 0.0f;         // m/s
};

// Projects WaterPoint parcels into a pre-initialized PbMpm2D liquid solver (0 heap allocs).
PbMpm2DHandoffResult handoffToPbMpm2D(const std::vector<WaterPoint>& points,
                                      PbMpm2D& mpm,
                                      const PbMpm2DHandoffConfig& cfg = {});

} // namespace mphys
