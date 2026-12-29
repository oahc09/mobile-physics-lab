#pragma once

// 6-DoF aerodynamic falling-leaf / thin-plate solver.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), src/leaf.rs and src/field.rs.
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
// The air acts through the quasi-steady falling-plate model of Andersen, Pesavento and Wang
// (J. Fluid Mech. 541, 2005), extended to three dimensions:
//   - potential-flow added mass and added inertia of an elliptical disc (Lamb, ch. 5);
//     the added-mass moment turns the blade broadside to the flow;
//   - anisotropic drag, strong through the blade and weak along it;
//   - Kutta-Joukowski circulation lift from translation and from rotation;
//   - angular damping from the drag of the spinning rim and the wake.
// Light plates (low I*) flutter and dense plates (high I*) tumble without any random noise.
//
// Blade frame: X along the length, Y along the normal, Z along the width.

#include "mphys/frame_arena.hpp"
#include "mphys/math3d.hpp"
#include "mphys/simd_neon.hpp"
#include "mphys/snapshot.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mphys {

class SdfScene;
class WorkerPool;
struct MobilePerfConfig;
struct PhysicsLODDecision;

// Physical properties of a plate of size 1, in SI units.
struct LeafSpec {
    float length = 0.055f;        // m, along blade X
    float width = 0.050f;         // m, along blade Z
    float thickness = 0.15e-3f;   // m
    float areaDensity = 0.05f;    // kg/m^2
    float normalDrag = 1.2f;      // drag coefficient through the blade
    float edgeDrag = 0.12f;       // drag coefficient along the blade
    float spinLift = 1.1f;        // rotational circulation lift coefficient C_R
    float translationalLift = 0.1f; // translational circulation lift coefficient C_T
    float angularDamping = 1.0f;  // scale on the aerodynamic spin damping
    float friction = 0.5f;        // Coulomb friction against colliders

    static LeafSpec maple();
    static LeafSpec ginkgo();
    static LeafSpec camphor();
    static LeafSpec bamboo();
    static LeafSpec petal();
    static LeafSpec confetti();
    static LeafSpec snowflake();
    // Circular disc with dimensionless moment of inertia I* = I / (rho_air * d^5).
    static LeafSpec disc(float diameter, float dimensionlessInertia, float airDensity = 1.2f);

    bool valid() const;
    // Speed in m/s at which the plate sinks flat through still air.
    float terminalSpeed(float gravity = 9.81f, float airDensity = 1.2f) const;
    // I* = I / (rho_air * d^5), with d the mean diameter.
    float dimensionlessInertia(float airDensity = 1.2f) const;
};

struct LeafStep {
    float dt = 1.0f / 60.0f;
    int substeps = 8;             // 2.08 ms substeps by default
    Vec3 gravity{0.0, -9.81, 0.0};
    float airDensity = 1.2f;      // kg/m^3; 0 is vacuum
};

// Added mass of an elliptical disc with semi-axes a and b in a fluid of unit density.
struct EllipticAddedMass {
    double broadside = 0.0;   // m^3
    double aboutA = 0.0;      // m^5
    double aboutB = 0.0;      // m^5
};
EllipticAddedMass ellipticDiscAddedMass(double a, double b);

// Rankine-like vortex in the ambient air.
struct LeafVortex {
    Vec3 center{0, 0, 0};
    Vec3 axis{0, 1, 0};
    float radius = 0.5f;      // m, core radius
    float strength = 0.0f;    // m/s peak tangential speed
    float lift = 0.0f;        // m/s axial updraft inside the core
};

// Time-evolving 3D wind: directional base flow, gusts, divergence-free curl turbulence and vortices.
struct LeafWindField {
    static constexpr int kMaxVortices = 4;
    Vec3 base{0, 0, 0};           // m/s
    float gustAmplitude = 0.0f;   // m/s
    float gustFrequency = 0.2f;   // Hz
    float turbulence = 0.0f;      // m/s, amplitude of the curl-like ambient flow
    float turbulenceScale = 1.0f; // 1/m
    float turbulenceDrift = 0.3f; // rad/s evolution of the curl pattern
    LeafVortex vortices[kMaxVortices];
    int vortexCount = 0;

    bool valid() const;
    Vec3 sample(const Vec3& p, double t) const;
};

// Finger / gesture disturbance.
struct LeafGesture {
    Vec3 center{0, 0, 0};
    Vec3 axis{0, 0, 1};           // swirl axis, usually the view direction
    Vec3 drag{0, 0, 0};           // m/s, velocity imparted along the finger motion
    float radius = 0.3f;          // m
    float repel = 0.0f;           // m/s outward (negative attracts)
    float swirl = 0.0f;           // m/s tangential around axis
    float spin = 0.0f;            // rad/s spin imparted around axis
    float duration = 0.0f;        // s; > 0 keeps a decaying air disturbance instead of an instant impulse
};

struct LeafBounds {
    bool groundEnabled = false;
    Vec3 groundNormal{0, 1, 0};
    float groundOffset = 0.0f;    // plane: dot(n, p) = offset
    bool containerEnabled = false;
    Vec3 containerMin{-1, -1, -1};
    Vec3 containerMax{1, 1, 1};
    const SdfScene* sdf = nullptr; // obstacles; not owned
};

using LeafAirSampler = Vec3 (*)(const Vec3& p, double t, void* user);
using LeafDistanceSampler = double (*)(const Vec3& p, void* user);
// Optional batched signed-distance evaluator (symplect3d PR #110). Evaluates `count` points given
// as three contiguous coordinate arrays and writes `count` distances. It stands for the same
// field as LeafDistanceSampler and is unioned with the bounds like it. While it is set it takes
// the place of the scalar distance sampler, and single-point queries (sweep, normals) call it
// with count == 1. Arrays are 64-byte aligned
// and, for count > 2, padded to a multiple of 4 by repeating the last point.
using LeafBatchDistanceSampler = void (*)(const float* x, const float* y, const float* z, float* dist,
                                          int count, void* user);

// Read-only view of the 16-byte aligned SoA state. Each array holds paddedCount floats.
struct LeafSoAView {
    int count = 0;
    int paddedCount = 0;
    const float *px = nullptr, *py = nullptr, *pz = nullptr;
    const float *vx = nullptr, *vy = nullptr, *vz = nullptr;
    const float *wx = nullptr, *wy = nullptr, *wz = nullptr;
    const float *qx = nullptr, *qy = nullptr, *qz = nullptr, *qw = nullptr;
    const float* size = nullptr;
};

class FallingLeaves {
public:
    static constexpr int kLanes = 4;
    static constexpr int kMaxGestures = 4;

    explicit FallingLeaves(const LeafSpec& spec = LeafSpec::maple(), int capacity = 256);
    FallingLeaves(const FallingLeaves&) = delete;
    FallingLeaves& operator=(const FallingLeaves&) = delete;
    FallingLeaves(FallingLeaves&&) noexcept = default;
    FallingLeaves& operator=(FallingLeaves&&) noexcept = default;

    bool valid() const { return valid_; }
    const LeafSpec& spec() const { return spec_; }
    int count() const { return count_; }
    int capacity() const { return capacity_; }
    int paddedCapacity() const { return padded_; }

    // Returns the index, or -1 on invalid input or when full. size in [0.01, 100] scales the outline.
    int add(const Vec3& position, const Vec3& velocity = {}, const Quat& orientation = Quat::identity(),
            float size = 1.0f, const Vec3& spin = {});
    void clear();

    bool setState(int i, const Vec3& position, const Vec3& velocity, const Quat& orientation, const Vec3& spin);
    Vec3 position(int i) const;
    Vec3 velocity(int i) const;
    Vec3 spin(int i) const;        // world-space angular velocity, rad/s
    Quat orientation(int i) const; // blade -> world
    Vec3 normal(int i) const;
    float size(int i) const;
    LeafSoAView view() const;

    bool setWind(const LeafWindField& wind);
    const LeafWindField& wind() const { return wind_; }
    bool setBounds(const LeafBounds& bounds);
    const LeafBounds& bounds() const { return bounds_; }
    // Optional external samplers. Air is added to the wind field; distance is unioned with bounds.
    void setAirSampler(LeafAirSampler fn, void* user = nullptr) { airFn_ = fn; airUser_ = user; }
    void setDistanceSampler(LeafDistanceSampler fn, void* user = nullptr) { distFn_ = fn; distUser_ = user; wakeAll(); }
    void setBatchDistanceSampler(LeafBatchDistanceSampler fn, void* user = nullptr) { batchFn_ = fn; batchUser_ = user; wakeAll(); }
    // Batched contact (default on) resolves the contacts of up to 64 leaves per block together:
    // one branchless list of the leaves near the collider, one wide distance evaluation per
    // contact point of the blade, and the center distance measured once per substep.
    // Turning it off selects the scalar reference path with the same arithmetic (tests).
    void setBatchContact(bool on) { batchContact_ = on; }
    bool batchContact() const { return batchContact_; }
    static constexpr int kContactBatch = 64;

    // Applies a gesture. Returns the number of leaves inside the radius, or -1 on invalid input.
    int applyGesture(const LeafGesture& g);
    int activeGestures() const;

    // Settled leaves in contact are frozen until the air, gravity, bounds or a gesture disturbs them.
    void setSleeping(bool on);
    bool sleeping() const { return sleeping_; }
    int sleepingCount() const;
    void wakeAll();

    void setUseNeon(bool on) { useNeon_ = on; }
    bool useNeon() const { return useNeon_; }
    void setWorkerPool(WorkerPool* pool) { pool_ = pool; }
    void configure(const MobilePerfConfig& cfg, WorkerPool* pool = nullptr);
    // Coarsens the substep count for lower LOD tiers (LOD0 full, LOD1 3/4, LOD2+ 1/2).
    static LeafStep withLOD(LeafStep step, const PhysicsLODDecision& lod);
    const char* backendName() const;

    // Advances all leaves. On failure the state is unchanged and false is returned.
    bool step(const LeafStep& s = LeafStep{});

    double time() const { return time_; }
    Vec3 airVelocity(const Vec3& p) const;
    double colliderDistance(const Vec3& p) const;
    // Kinetic energy per unit mass relative to the local air, including added mass.
    double relativeEnergy(int i, float airDensity = 1.2f) const;

    // FNV-1a 64 over the raw bits of every dynamic field: leaf SoA lanes (including the sleep
    // bookkeeping lanes), count, time, sleep flag, last step environment and active gusts.
    std::uint64_t stateHash() const;

    // Bit-exact snapshot of the dynamic state (symplect3d PR #52 design). The buffer keeps its
    // capacity, so a preallocated buffer is reused without allocating.
    void exportSnapshot(std::vector<std::uint8_t>& out) const;
    // Validates the whole snapshot before touching any live state; on failure the solver is
    // left bit-identical. Orientations are checked to have length in [0.9999, 1.0001] and are
    // stored without re-normalizing. The leaf count may differ but must fit the capacity.
    // Configuration (spec, wind, bounds, samplers) is not part of the snapshot.
    SnapshotError restoreSnapshot(const std::uint8_t* data, std::size_t size);
    bool allFinite() const;
    std::size_t memoryBytes() const;
    bool aligned16() const { return state_.aligned16() && next_.aligned16(); }

private:
    struct Gust {
        LeafGesture g;
        float remaining = 0.0f;
    };
    float* lane(int k) { return state_.lane(k); }
    const float* lane(int k) const { return const_cast<SoAStorage&>(state_).lane(k); }
    Vec3 airAt(const Vec3& p, const Vec3& frozenBase) const;
    bool hasCollider() const;
    bool writeState(int i, const Vec3& position, const Vec3& velocity, const Quat& orientation, const Vec3& spin);

    LeafSpec spec_;
    bool valid_ = false;
    int count_ = 0;
    int capacity_ = 0;
    int padded_ = 0;
    SoAStorage state_;
    SoAStorage next_;
    FrameArena arena_;
    EllipticAddedMass added_;
    LeafWindField wind_;
    LeafBounds bounds_;
    Gust gusts_[kMaxGestures];
    LeafAirSampler airFn_ = nullptr;
    void* airUser_ = nullptr;
    LeafDistanceSampler distFn_ = nullptr;
    void* distUser_ = nullptr;
    LeafBatchDistanceSampler batchFn_ = nullptr;
    void* batchUser_ = nullptr;
    bool batchContact_ = true;
    WorkerPool* pool_ = nullptr;
    bool useNeon_ = true;
    bool sleeping_ = true;
    Vec3 lastGravity_{0.0, -9.81, 0.0};
    float lastAir_ = 1.2f;
    double time_ = 0.0;
};

} // namespace mphys
