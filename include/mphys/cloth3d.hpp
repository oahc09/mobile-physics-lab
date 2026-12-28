#pragma once

#include "mphys/banded_xpbd.hpp"
#include "mphys/cloth_untangle.hpp"
#include "mphys/simd_neon.hpp"
#include <algorithm>
#include <functional>
#include <utility>
#include <vector>

namespace mphys {

struct Cloth3DConfig {
    int rows = 16;
    int cols = 16;
    float spacing = 0.1f;
    float massPerVertex = 0.02f;
    float gravityY = -9.81f;
    float windX = 2.5f;
    float windZ = 0.8f;
    float damping = 0.994f;
    float distCompliance = 0.0f;
    float bendCompliance = 0.002f;
    int substeps = 1;
    int iterations = 2;
    bool pinTopRow = true;
    bool enableLRA = true;
    float lraMaxStretchRatio = 1.02f;
    bool enableCapsule = true;
    bool enableFloor = false;
    float floorY = 0.0f;
    bool enableSelfCollision = false;
    float selfThickness = 0.055f;
    float maxSelfCorrVel = 3.0f;
    bool startFolded = false;
    bool useNeon = true;
};

struct Cloth3DLRA {
    int anchorIdx = 0;
    int particleIdx = 0;
    float maxDist = 0.0f;
};

struct Cloth3DMetrics {
    double maxDropStretchRatio = 0.0;
    double maxEdgeStretchRatio = 0.0;
    double maxCapsulePenetration = 0.0;
    double avgFrameMicros = 0.0;
};

// ---------------------------------------------------------------------------
// B2 extensions: runtime pins, multiple moving colliders, spatiotemporal wind.
// All of these are opt-in; a Cloth3DSim that never calls them follows the legacy path.
// ---------------------------------------------------------------------------

enum class ClothColliderType { Sphere = 0, Capsule = 1, Plane = 2, Box = 3 };

// Kinematic collider for cloth. Pose fields in use per type:
//   Sphere : (ax, ay, az) = center, radius
//   Capsule: (ax, ay, az)-(bx, by, bz) = segment, radius
//   Plane  : (ax, ay, az) = a point on the plane, (bx, by, bz) = outward normal (cloth stays on +normal side)
//   Box    : (ax, ay, az) = center, (bx, by, bz) = half extents, (qx, qy, qz, qw) = orientation quaternion
// Colliders are kinematic: the cloth never pushes them back.
struct ClothCollider3D {
    ClothColliderType type = ClothColliderType::Sphere;
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    float bx = 0.0f, by = 1.0f, bz = 0.0f;
    float radius = 0.2f;
    float qx = 0.0f, qy = 0.0f, qz = 0.0f, qw = 1.0f;
    float friction = 0.4f;   // Coulomb coefficient against cloth (position-level)
    float thickness = 0.0f;  // extra contact offset added to the surface (cloth half-thickness)
    bool enabled = true;
};

// Spatiotemporal wind velocity (m/s) at world position (x, y, z) and simulation time t (s).
using ClothWindFieldFn = WindFieldFn;

struct ClothAeroParams {
    float airDensity = 1.225f;   // kg/m^3
    float normalDrag = 1.2f;     // coefficient of the normal pressure term
    float tangentDrag = 0.03f;   // skin-friction coefficient along the surface
};


// Node-level LRA configuration (P1).
struct ClothNodeLRAParams {
    bool enabled = true;
    bool geodesic = true;          // true: shortest path over structural edges; false: straight rest distance
    float slack = 0.02f;           // allowed stretch ratio beyond the rest span (0.02 = 2%)
    float compliance = 0.0f;       // XPBD compliance (m/N); 0 = hard tether. Scaled by path length in edges.
    bool attachFarthestPin = false;// also tether to the farthest reachable pin
};

// Air entrainment & drag configuration (P1).
struct ClothAirCoupling {
    // Multiplier on the cloth velocity inside the aerodynamic relative velocity:
    // relative = wind - entrainment * v. 1 = existing behaviour, 0 = cloth motion ignored.
    float entrainment = 1.0f;
    // Fluid-like implicit relaxation of the cloth velocity toward the local ambient wind (1/s).
    float couplingRate = 0.0f;
    // Implicit isotropic drag relative to the ambient wind: linear (1/s) and quadratic (1/m).
    float linearDrag = 0.0f;
    float quadraticDrag = 0.0f;
    // Ambient wind (m/s) used when no spatiotemporal wind field is set.
    float ambientX = 0.0f, ambientY = 0.0f, ambientZ = 0.0f;
    // Per-substep cap on the aerodynamic velocity change, as a multiple of |relative wind|.
    // Stops explicit aero forces from overshooting the flow under strong gusts / large dt. 0 = no cap.
    float maxAeroDeltaVRatio = 1.0f;
};

// Opt-in banded direct XPBD solver (S1). Compliances are XPBD compliances in m/N;
// a negative value derives them from the Cloth3DConfig.
struct ClothBandedParams {
    float stretchCompliance = -1.0f;  // default: cfg.distCompliance
    float bendCompliance = -1.0f;     // curvature compliance; default: cfg.bendCompliance
    float shearCompliance = -1.0f;    // default: 0.05 * inverse vertex mass per substep at 240 Hz
    float damping = 0.0f;             // constraint damping time (s)
    int passes = 1;                   // banded passes per substep (capped by cfg.iterations)
};

// 3D Cloth Simulator backed by SoA layout, ARM NEON SIMD batches & spatial-hash self-collision.
class Cloth3DSim {
public:
    Cloth3DSim(const Cloth3DConfig& cfg, const Capsule3Df& capsule);

    void step(float dt);

    // Runtime solver budget (used by PhysicsBudgetController); clamped to >= 1.
    void setSolverBudget(int substeps, int iterations) {
        cfg_.substeps = std::max(1, substeps);
        cfg_.iterations = std::max(1, iterations);
    }

    double maxEdgeStretch() const;
    double maxDropStretch() const;
    double maxCapsulePenetration() const;
    double minNonAdjacentDistance() const;

    const ParticleSoA& particles() const { return p_; }
    const Cloth3DConfig& config() const { return cfg_; }
    int batchCount() const { return static_cast<int>(batches_.size()); }

    // ---- Arbitrary vertex pins (runtime add / move / release) ----
    // Pins vertex v at (x, y, z); the vertex becomes kinematic and is moved there.
    // Pinning an already pinned vertex moves it (same as movePin).
    void pinVertex(int v, float x, float y, float z);
    // Pins vertex v where it is now.
    void pinVertex(int v);
    // Moves an existing pin target; the pin travels there linearly over the next step()
    // (spread across substeps). Returns false if v is not pinned.
    bool movePin(int v, float x, float y, float z);
    // Releases a pin; the vertex becomes dynamic again and keeps its current velocity
    // (for a pin moved during the last step, the pin's own travel velocity).
    bool releasePin(int v);
    bool isPinned(int v) const;
    int pinCount() const;
    // Direct state access for initialization / scripted scenes (resets prev = current).
    void setVertexPosition(int v, float x, float y, float z);
    void setVertexVelocity(int v, float vx, float vy, float vz);

    // ---- Multiple kinematic colliders ----
    // Returns the collider id. Pose updates are interpolated across the substeps of the next step().
    int addCollider(const ClothCollider3D& c);
    // Moves/reshapes collider id; keeps friction/thickness/enabled unless changed separately.
    bool updateCollider(int id, const ClothCollider3D& pose);
    bool setColliderEnabled(int id, bool enabled);
    bool setColliderFriction(int id, float friction);
    int colliderCount() const { return static_cast<int>(colliders_.size()); }
    const ClothCollider3D& collider(int id) const { return colliders_.at(static_cast<size_t>(id)).cur; }
    // Signed distance from point to collider surface (negative = inside). Unknown id -> +inf.
    double colliderSignedDistance(int id, float x, float y, float z) const;
    // Minimum clearance of any cloth vertex (including pinned) to any enabled extra collider
    // (negative = penetration). No colliders -> +inf.
    double minColliderClearance() const;
    // Edge (segment) vs collider contact, catches thin colliders slipping between vertices. Default on.
    void setEdgeCollision(bool on) { edgeCollision_ = on; }

    // ---- Spatiotemporal wind ----
    // Enables aerodynamic wind: per-triangle force from the triangle normal and the wind
    // relative to the triangle velocity. Replaces the legacy constant windX/windZ acceleration.
    void setWindField(ClothWindFieldFn field, const ClothAeroParams& aero = ClothAeroParams{});
    // Same as setWindField, taking the wind field shared with BandedStrandSim.
    void setWindField3D(const WindField3D& field, const ClothAeroParams& aero = ClothAeroParams{}) {
        setWindField(field.callback(), aero);
    }
    // Returns to the legacy constant-acceleration wind (windX, windZ).
    void clearWindField();
    bool hasWindField() const { return static_cast<bool>(windField_); }
    float time() const { return time_; }

    // ---- P1 cloth upgrade (physika-inspired). All opt-in; defaults keep every legacy path bit-identical. ----
    // tensionOnly: XPBD distance constraints resist extension only (len > rest); compressed edges
    // (len < rest) are not pushed apart, which reduces buckling / wrinkling / crushing at low
    // iteration counts. Applies to structural + shear edges; bend edges (skip-one) stay bilateral
    // unless includeBend is true. Uses the accumulated XPBD multiplier clamped to the tensile side.
    void setTensionOnly(bool on, bool includeBend = false);
    bool tensionOnly() const { return tensionOnly_; }

    // Node-level Long-Range Attachments: one unilateral tether per free particle to its nearest pin
    // (shortest material path over structural edges = geodesic rest span, or straight rest distance),
    // optionally a second tether to its farthest reachable pin. |x_p - x_pin| <= span * (1 + slack).
    // Rebuilt automatically when runtime pins are added / released.
    void enableNodeLRA(const ClothNodeLRAParams& params = ClothNodeLRAParams{});
    void disableNodeLRA();
    bool nodeLRAEnabled() const { return nodeLRA_.enabled; }
    // Recomputes rest spans from the current positions and current pin set.
    void rebuildNodeLRA();
    int nodeLRACount() const { return static_cast<int>(tethers_.size()); }
    // Anchor pin and rest span of the nearest-pin tether of particle v (-1 / 0 if none).
    int nodeLRAAnchor(int v) const;
    float nodeLRASpan(int v) const;

    // Air entrainment + aerodynamic drag, complementary to the triangle aerodynamic wind.
    void setAirCoupling(const ClothAirCoupling& air);
    void clearAirCoupling();
    bool airCouplingEnabled() const { return airOn_; }

    // ---- Opt-in external contact (e.g. SDF obstacles) and rotational friction ----
    // positionFn runs each substep after the built-in colliders, before velocities are
    // reconstructed; velocityFn runs after the built-in velocity-level friction.
    using ExternalContactFn = std::function<void(ParticleSoA& p, float alpha, float h)>;
    void setExternalContact(ExternalContactFn positionFn, ExternalContactFn velocityFn = {}) {
        extPos_ = std::move(positionFn);
        extVel_ = std::move(velocityFn);
        if (extPos_ || extVel_) extended_ = true;
    }
    // Include the angular motion of box / sphere colliders in their friction surface velocity.
    void setRotationalFriction(bool on) { rotationalFriction_ = on; }

    // ---- S1 banded direct solver (opt-in) ----
    // Replaces the per-edge Gauss-Seidel structural and bend constraints with a direct
    // solve along every warp and weft yarn, plus one Gauss-Seidel shear pass per substep.
    // While enabled, tensionOnly does not apply to these constraints.
    void enableBandedSolver(const ClothBandedParams& params = ClothBandedParams{});
    void disableBandedSolver() { bandedOn_ = false; }
    bool bandedSolverEnabled() const { return bandedOn_; }

    // ---- P6 GIA self-intersection untangling (opt-in, off by default) ----
    // Runs once at the end of every step() as a post-process. Frames without an
    // edge-triangle piercing only pay the detection broadphase.
    void enableSelfIntersectionUntangle(const ClothUntangleParams& params = ClothUntangleParams{});
    void disableSelfIntersectionUntangle() { untangleOn_ = false; }
    bool selfIntersectionUntangleEnabled() const { return untangleOn_; }
    const ClothUntangleStats& untangleStats() const { return untangler_.lastStats(); }
    // Detection only (builds the workspace on first use); does not move vertices.
    int countSelfPiercings();
    // Optional worker pool for the banded solver; results do not depend on it.
    void setBandedWorkerPool(WorkerPool* pool) { bandedPool_ = pool; }

private:
    void prepareBanded(float h);
    void solveBanded(int iteration);
    int idx(int r, int c) const { return r * cfg_.cols + c; }
    void solveSelfCollision(float h);
    void stepExtended(float dt);
    void applyAeroWind(float h, float tMid);
    void applyPins(float alpha);
    void solveExtraColliders(float alpha, float h, bool applyFriction);
    void applyContactFrictionVelocity(float h);

    Cloth3DConfig cfg_;
    Capsule3Df capsule_;
    ParticleSoA p_;
    std::vector<DistBatchSoA> batches_; // Graph-colored independent constraint batches
    std::vector<Cloth3DLRA> lra_;

    struct Pin {
        int v = -1;
        float sx = 0, sy = 0, sz = 0; // position at the start of the step
        float tx = 0, ty = 0, tz = 0; // target at the end of the step
        bool active = false;
    };
    struct ColliderState {
        ClothCollider3D cur;   // pose at the end of the last step
        ClothCollider3D prev;  // pose at the start of the current step
        ClothCollider3D target;
    };
    std::vector<Pin> pins_;
    std::vector<float> baseInvM_;
    std::vector<ColliderState> colliders_;
    std::vector<int> tris_;          // triangle vertex indices, 3 per triangle
    std::vector<float> aeroAx_, aeroAy_, aeroAz_;
    std::vector<float> fricNX_, fricNY_, fricNZ_, fricD_; // accumulated contact normal * depth
    std::vector<uint8_t> contactOn_;
    std::vector<float> contactN_, contactMu_, contactVs_;
    ClothWindFieldFn windField_;
    ClothAeroParams aero_;
    bool edgeCollision_ = true;
    bool extended_ = false;
    float time_ = 0.0f;
    float lastDt_ = 0.0f;

    void solveDistanceTension(DistBatchSoA& b, float invH2);
    void solveNodeLRA(float invH2);
    void applyAirCoupling(float h, float tMid);
    void limitAeroDeltaV(float h, float tMid);
    void sampleAmbientWind(float x, float y, float z, float t, float& wx, float& wy, float& wz) const;

    bool tensionOnly_ = false;
    bool tensionOnlyBend_ = false;
    ClothNodeLRAParams nodeLRA_{false}; // off until enableNodeLRA()
    struct Tether {
        int particle = 0;
        int anchor = -1;
        int farAnchor = -1;
        float span = 0.0f;
        float farSpan = 0.0f;
        float pathScale = 1.0f;
    };
    std::vector<Tether> tethers_;
    std::vector<float> restX_, restY_, restZ_;
    bool airOn_ = false;
    ClothAirCoupling air_;
    std::vector<float> velBeforeX_, velBeforeY_, velBeforeZ_;
    ExternalContactFn extPos_;
    ExternalContactFn extVel_;
    bool rotationalFriction_ = false;
    bool bandedOn_ = false;
    ClothBandedParams bandedParams_;
    BandedGridSolver banded_;
    WorkerPool* bandedPool_ = nullptr;
    void applyUntangle();
    void buildUntangler();
    bool untangleOn_ = false;
    ClothUntangleParams untangleParams_;
    ClothUntangler untangler_;
    std::vector<int> untangleTris_;
};

} // namespace mphys
