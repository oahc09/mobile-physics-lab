#pragma once

#include "mphys/rigid3d.hpp"
#include "mphys/timestep_budget.hpp"
#include <cstdint>
#include <vector>

namespace mphys {

// ============================================================================
// C3: 3D phone-box interactive theme world + automatic 3-tier quality fallback.
//
// Coordinate convention: the phone box is axis aligned and centred at the origin.
//   x: left (-) .. right (+),  y: bottom (-) .. top (+),  z: back wall (-) .. front glass (+).
// Dynamic bodies are boxes, spheres and capsules (capsule axis = body local +Y).
// The six enclosure walls are static RigidBody3D boxes.
// ============================================================================

using Theme3DEventCallback = void (*)(void* userData);

enum class ThemeShape3D : uint8_t { Box = 0, Sphere = 1, Capsule = 2 };

struct ThemeRigid3DConfig {
    double width = 3.6;          // interior size along x (m)
    double height = 6.4;         // interior size along y (m)
    double depth = 1.2;          // interior size along z (front glass .. back wall) (m)
    double wallThickness = 0.6;  // static wall thickness (m)
    Vec3 initialGravity{0.0, -10.0, 0.0};

    // Solver tuning (sequential-impulse TGS-style soft contacts, fixed-capacity storage)
    int substeps = 6;
    int solverIters = 3;
    double contactHertz = 30.0;
    double contactZeta = 10.0;
    double friction = 0.45;
    double restitution = 0.05;
    double restitutionThreshold = 1.0;   // m/s closing speed below which no bounce
    double linearDamping = 0.35;         // 1/s
    double angularDamping = 1.2;         // 1/s

    // Sleep (whole-world: every dynamic body below thresholds for timeToSleep)
    bool sleepEnabled = true;
    double sleepLinearThreshold = 0.10;  // m/s
    double sleepAngularThreshold = 0.25; // rad/s
    double timeToSleep = 0.40;           // s

    // Tilt low-pass filter & dead zone
    double tiltFilterAlpha = 0.18;
    double tiltDeadZone = 0.45;          // m/s^2

    // Shake threshold & cooldown
    double shakeThreshold = 14.0;        // m/s^2
    double shakeCooldownSec = 0.45;
    double shakeImpulseScale = 0.30;
    double maxShakeSpeed = 7.0;          // m/s

    // Drag (spring-damper on a target plane, force clamped)
    double dragPickRadius = 0.25;        // extra pick margin (m)
    double dragStiffness = 220.0;        // 1/s^2 (per unit mass)
    double dragDamping = 24.0;           // 1/s
    double maxDragForce = 80.0;          // N
    double maxFlingSpeed = 10.0;         // m/s

    // Safety
    double maxBodySpeed = 16.0;          // m/s
    double maxAngularSpeed = 30.0;       // rad/s
    double boundsEpsilon = 1e-3;         // tolerated penetration past the interior faces (m)
};

struct ThemeBody3DDesc {
    ThemeShape3D shape = ThemeShape3D::Box;
    Vec3 pos{0.0, 0.0, 0.0};
    Quat rot = Quat::identity();
    Vec3 halfExtents{0.2, 0.2, 0.2};  // Box
    double radius = 0.2;              // Sphere / Capsule
    double halfHeight = 0.2;          // Capsule cylindrical half length (local Y)
    double density = 1.0;
    uint32_t tag = 0;
};

struct ThemeBody3DTransform {
    int id = -1;
    ThemeShape3D shape = ThemeShape3D::Box;
    Vec3 pos{0.0, 0.0, 0.0};
    Quat rot = Quat::identity();
    Vec3 halfExtents{0.0, 0.0, 0.0};
    double radius = 0.0;
    double halfHeight = 0.0;
    uint32_t tag = 0;
    bool sleeping = false;
    bool active = true;   // false when frozen by the quality body cap
};

struct Theme3DStepStats {
    double maxPenetration = 0.0;
    int dynamicCount = 0;
    int activeCount = 0;
    int sleepingCount = 0;
    int outOfBoundsCount = 0;
    int nonFiniteCount = 0;
    int contactCount = 0;
    bool allAsleep = false;
    bool vatPlayback = false;
};

// Rigid-transform VAT clip: per frame, per body position + quaternion (playback fallback).
struct ThemeVatClip3D {
    int bodyCount = 0;
    int frameCount = 0;
    double fps = 30.0;
    bool loop = true;
    std::vector<Vec3> positions;  // frame * bodyCount + body
    std::vector<Quat> rotations;

    bool valid() const;
};

class ThemeRigid3DWorld {
public:
    explicit ThemeRigid3DWorld(const ThemeRigid3DConfig& cfg = {});

    // Pre-allocate all internal storage (bodies, contacts, warm-start cache).
    void reserve(size_t maxDynamicBodies, size_t maxContacts = 0);

    // Body management (setup-time; may allocate unless reserved). Returns dynamic id or -1.
    int addBody(const ThemeBody3DDesc& desc);
    int dynamicBodyCount() const { return static_cast<int>(dyn_.size()); }
    bool getBodyTransform(int dynamicId, ThemeBody3DTransform& out) const;
    int copyTransforms(ThemeBody3DTransform* outBuf, int maxCount) const;
    const RigidBody3D& body(int dynamicId) const;

    // Runtime solver quality (driven by ThemeQualityController).
    void setSolverQuality(int substeps, int solverIterations);
    void setActiveBodyCap(int cap);   // bodies with id >= cap are frozen in place (<= 0: no cap)
    int activeBodyCap() const { return bodyCap_; }
    int substeps() const { return substeps_; }
    int solverIterations() const { return solverIters_; }

    // Sensor inputs
    void setTiltInput(double gx, double gy, double gz);
    void setTiltInput(const Vec3& g) { setTiltInput(g.x, g.y, g.z); }
    Vec3 appliedGravity() const { return appliedGravity_; }
    Vec3 filteredGravity() const { return filteredGravity_; }
    bool feedShakeAccel(double ax, double ay, double az);
    bool triggerShake(const Vec3& dir, double magnitude);

    // Touch drag.
    // Ray variant: picks the nearest body hit by the ray; the drag target moves on the plane
    // through the grab point perpendicular to the initial ray direction.
    int beginDragRay(const Vec3& rayOrigin, const Vec3& rayDir);
    void moveDragRay(const Vec3& rayOrigin, const Vec3& rayDir);
    // Target-plane variant: picks the body nearest to worldPoint (within bounding radius + margin);
    // the target is worldTarget projected onto the plane through the grab point with normal planeNormal.
    int beginDragPoint(const Vec3& worldPoint, const Vec3& planeNormal = Vec3{0.0, 0.0, 1.0});
    void moveDragTarget(const Vec3& worldTarget);
    void endDrag();
    int draggedBodyId() const { return dragId_; }
    Vec3 dragTarget() const { return dragTarget_; }

    void applyImpulse(int dynamicId, const Vec3& impulse);

    // Sleep / wake
    void setCallbacks(Theme3DEventCallback onAllAsleep, Theme3DEventCallback onWake, void* userData);
    bool allAsleep() const { return isAllAsleep_; }
    void wakeAll();

    // VAT playback fallback (Tier2). Clip is copied at setup; playback itself does not allocate.
    bool setVatClip(const ThemeVatClip3D& clip);
    bool hasVatClip() const { return vat_.valid(); }
    void setVatPlayback(bool enable);
    bool vatPlayback() const { return vatPlayback_; }
    double vatTime() const { return vatTime_; }

    // Advance by dt seconds (zero heap allocation after setup).
    void step(double dt);

    Theme3DStepStats computeStats() const;
    const ThemeRigid3DConfig& config() const { return cfg_; }
    Vec3 interiorHalfSize() const { return half_; }

private:
    struct DynBody {
        RigidBody3D body;
        ThemeShape3D shape = ThemeShape3D::Box;
        double radius = 0.0;
        double halfHeight = 0.0;
        uint32_t tag = 0;
        bool sleeping = false;
        bool frozen = false;
        bool allowSleep = true;
        double sleepTimer = 0.0;
        double friction = 0.45;
        Vec3 lastGoodPos{0.0, 0.0, 0.0};
        Quat lastGoodRot = Quat::identity();
    };

    struct Contact {
        int a = -1;   // index into all_ (0..5 walls, 6.. dynamic)
        int b = -1;
        Vec3 n{0.0, 1.0, 0.0};  // from B to A
        Vec3 rA{0.0, 0.0, 0.0}; // world offsets from body centres (refreshed each substep)
        Vec3 rB{0.0, 0.0, 0.0};
        Vec3 lA{0.0, 0.0, 0.0}; // local anchors
        Vec3 lB{0.0, 0.0, 0.0};
        double sep = 0.0;
        double pn = 0.0, pt1 = 0.0, pt2 = 0.0;
        double bounce = 0.0;
        uint64_t key = 0;
        bool rotA = true;   // false for spheres: anchors translate with the centre only
        bool rotB = true;
    };

    struct CachedImpulse {
        uint64_t key = 0;
        double pn = 0.0, pt1 = 0.0, pt2 = 0.0;
        uint32_t stamp = 0;
    };

    void rebuildWalls();
    void generateContacts();
    void solve(double dt);
    void updateSleep(double dt);
    void enforceSafety();
    void applyDrag(double h);
    void stepVat(double dt);
    void notifyWakeIfNeeded();
    void notifySleepIfNeeded();
    int pickBody(const Vec3& origin, const Vec3& dir, bool useRay, double& tHit, Vec3& hitPoint) const;
    double boundingRadius(const DynBody& d) const;
    bool isMovable(const DynBody& d) const { return !d.body.isStatic && !d.sleeping && !d.frozen; }

    ThemeRigid3DConfig cfg_;
    Vec3 half_{1.8, 3.2, 0.6};
    std::vector<RigidBody3D> all_;   // [0..5] walls: -x,+x,-y,+y,-z(back),+z(front)
    std::vector<DynBody> dyn_;
    std::vector<Contact> contacts_;
    size_t contactCapacity_ = 0;
    std::vector<CachedImpulse> cache_;  // open-addressed hash table, power-of-two size
    uint32_t cacheStamp_ = 0;
    std::vector<int> islandParent_;

    int substeps_ = 6;
    int solverIters_ = 3;
    int bodyCap_ = 0;

    Vec3 filteredGravity_{0.0, -10.0, 0.0};
    Vec3 appliedGravity_{0.0, -10.0, 0.0};
    double shakeCooldown_ = 0.0;
    uint32_t shakeCounter_ = 0;

    int dragId_ = -1;
    Vec3 dragLocalAnchor_{0.0, 0.0, 0.0};
    Vec3 dragPlanePoint_{0.0, 0.0, 0.0};
    Vec3 dragPlaneNormal_{0.0, 0.0, 1.0};
    Vec3 dragTarget_{0.0, 0.0, 0.0};
    Vec3 dragPrevTarget_{0.0, 0.0, 0.0};
    Vec3 dragVel_{0.0, 0.0, 0.0};

    bool isAllAsleep_ = false;
    Theme3DEventCallback onAllAsleep_ = nullptr;
    Theme3DEventCallback onWake_ = nullptr;
    void* callbackUserData_ = nullptr;

    ThemeVatClip3D vat_;
    bool vatPlayback_ = false;
    double vatTime_ = 0.0;
};

// ============================================================================
// Automatic 3-tier fallback controller
// ============================================================================
enum class QualityTier : uint8_t { Tier0_High = 0, Tier1_Standard = 1, Tier2_Fallback = 2 };
enum class ThermalState : uint8_t { Nominal = 0, Fair = 1, Serious = 2, Critical = 3 };

const char* qualityTierName(QualityTier t);

struct ThemeQualityConfig {
    double highHz = 120.0;        // Tier0 target (120 or 90)
    double standardHz = 60.0;     // Tier1 target
    double fallbackHz = 30.0;     // Tier2 target

    int tier0Substeps = 6;
    int tier0Iterations = 3;
    int tier1Substeps = 4;
    int tier1Iterations = 2;
    int tier2Substeps = 2;
    int tier2Iterations = 1;
    int tier0BodyCap = 0;         // 0 = unlimited
    int tier1BodyCap = 16;
    int tier2BodyCap = 8;

    double emaAlpha = 0.10;       // EMA smoothing of observed frame/step time
    // Load thresholds as a fraction of the *current tier's* frame budget (1 / targetHz).
    double downgradeLoad = 0.90;  // EMA above this fraction -> overloaded
    double upgradeLoad = 0.55;    // EMA below this fraction -> headroom (hysteresis band)
    int downgradeFrames = 12;     // consecutive overloaded evaluations before dropping a tier
    int upgradeFrames = 90;       // consecutive headroom evaluations before raising a tier
    double cooldownSec = 1.0;     // minimum time between tier changes

    bool allowVatFallback = true; // Tier2 reports useVatFallback() when a VAT clip is available
};

struct ThemeQualityDecision {
    QualityTier tier = QualityTier::Tier0_High;
    double targetHz = 120.0;
    int substeps = 6;
    int solverIterations = 3;
    int bodyCap = 0;
    bool useVatFallback = false;
    bool tierChanged = false;
};

class ThemeQualityController {
public:
    explicit ThemeQualityController(const ThemeQualityConfig& cfg = {});

    void reset(QualityTier initial = QualityTier::Tier0_High);
    void setVatAvailable(bool available) { vatAvailable_ = available; }
    bool vatAvailable() const { return vatAvailable_; }

    // Feed one observation. frameMs: observed frame or step time (ms); dt: seconds since last call.
    ThemeQualityDecision update(double frameMs, ThermalState thermal, double dt, bool batteryLow = false);

    // Apply the current decision to a world (solver quality, body cap, VAT playback).
    void apply(ThemeRigid3DWorld& world) const;

    QualityTier tier() const { return tier_; }
    double targetHz() const;
    int substeps() const;
    int solverIterations() const;
    int bodyCap() const;
    bool useVatFallback() const;
    double emaMs() const { return emaMs_; }
    int tierChangeCount() const { return tierChanges_; }
    ThemeQualityDecision decision() const;
    const ThemeQualityConfig& config() const { return cfg_; }

private:
    ThemeQualityConfig cfg_;
    QualityTier tier_ = QualityTier::Tier0_High;
    double emaMs_ = 0.0;
    bool hasEma_ = false;
    int overCount_ = 0;
    int underCount_ = 0;
    double cooldown_ = 0.0;
    bool vatAvailable_ = false;
    int tierChanges_ = 0;
    bool lastChanged_ = false;
};

} // namespace mphys
