#pragma once

#include "mphys/rigid_body.hpp"
#include "mphys/solvers.hpp"
#include "mphys/physics_events.hpp"
#include <cstdint>
#include <vector>

namespace mphys {

// C-ABI-friendly callback signature (no std::function, zero heap allocation).
using ThemeEventCallback = void (*)(void* userData);

struct ThemeRigid2DConfig {
    double width = 3.6;               // Screen world width (m)
    double height = 6.4;              // Screen world height (m)
    double wallThickness = 1.0;       // Static boundary wall thickness (m)
    Vec2 initialGravity{0.0, -10.0};

    // Solver tuning (primary solver: TGSSolver)
    int substeps = 4;
    int solverIters = 2;
    double softHertz = 30.0;
    double softZeta = 10.0;

    // Sleep tuning (target <= 1.5 s to all-asleep after settling input stops)
    SleepConfig2D sleep{true, 0.14, 0.28, 0.35, 0.45};

    // Tilt low-pass filter & dead zone
    double tiltFilterAlpha = 0.18;    // Exponential smoothing factor in (0, 1]
    double tiltDeadZone = 0.45;       // m/s^2 change required to update gravity

    // Shake detection & debounce
    double shakeThreshold = 14.0;     // m/s^2 magnitude required to fire shake
    double shakeCooldownSec = 0.45;   // Debounce cooldown (s)
    double shakeImpulseScale = 0.35;  // Velocity delta per m/s^2
    double maxShakeSpeed = 7.5;       // Cap on velocity added by shake (m/s)

    // Drag (soft spring-damper with force cap) & fling (velocity clamp)
    double dragPickRadius = 0.35;     // Extra pick margin (m)
    double dragStiffness = 180.0;     // Spring stiffness (N/m per unit mass)
    double dragDamping = 22.0;        // Damping (N*s/m per unit mass)
    double maxDragForce = 65.0;       // Force cap (N)
    double maxFlingSpeed = 12.0;      // Fling velocity cap (m/s)

    // Global safety limits
    double maxBodySpeed = 14.0;       // Hard linear speed cap (m/s)
    double maxPushOutSpeed = 3.0;     // Speed cap when pushed out of moving avoidance region (m/s)
    double defaultLinearDamping = 0.65;
    double defaultAngularDamping = 2.0;
    double defaultRestitution = 0.10;
    double defaultFriction = 0.45;
};

struct ThemeBodyDesc {
    ShapeType2D shape = ShapeType2D::Box;
    double x = 0.0;
    double y = 0.0;
    double th = 0.0;
    double width = 0.45;              // Box / RoundedRect width (m)
    double height = 0.45;             // Box / RoundedRect height (m)
    double radius = 0.22;             // Circle radius or RoundedRect corner radius (m)
    double density = 1.0;
    double friction = -1.0;           // < 0 uses config.defaultFriction
    double restitution = -1.0;        // < 0 uses config.defaultRestitution
    uint32_t tag = 0;                 // Caller-defined visual/widget tag
};

struct ThemeBodyTransform {
    int id = -1;
    ShapeType2D shape = ShapeType2D::Box;
    double x = 0.0;
    double y = 0.0;
    double th = 0.0;
    double hx = 0.0;
    double hy = 0.0;
    double radius = 0.0;
    uint32_t tag = 0;
    bool sleeping = false;
};

struct ThemeAvoidanceRegion {
    double cx = 0.0;
    double cy = 0.0;
    double halfW = 0.5;
    double halfH = 0.25;
    double cornerRadius = 0.08;
    bool enabled = true;
};

struct ThemeStepStats {
    double maxPenetration = 0.0;
    int awakeCount = 0;
    int dynamicCount = 0;
    int outOfBoundsCount = 0;
    int avoidanceOverlapCount = 0;
    bool allAsleep = false;
};

class ThemeRigid2DWorld {
public:
    explicit ThemeRigid2DWorld(const ThemeRigid2DConfig& cfg = {});

    // Pre-allocate internal arrays so step() performs zero heap allocations.
    void reserve(size_t maxDynamicBodies, size_t maxAvoidanceRegions = 8);

    // Dynamic body management (returns handle 0..N-1).
    int addBody(const ThemeBodyDesc& desc);
    int dynamicBodyCount() const { return static_cast<int>(dynamicIndices_.size()); }
    bool getBodyTransform(int dynamicId, ThemeBodyTransform& out) const;
    // Bulk copy into caller-provided buffer (C-ABI friendly, zero allocation).
    int copyTransforms(ThemeBodyTransform* outBuf, int maxCount) const;

    // Screen bounds (rotation / fold / unfold). Wakes all bodies.
    void setBounds(double width, double height);
    double width() const { return cfg_.width; }
    double height() const { return cfg_.height; }

    // Runtime-movable static avoidance regions (clock, notch, widgets).
    int addAvoidanceRegion(const ThemeAvoidanceRegion& region);
    bool updateAvoidanceRegion(int regionId, double cx, double cy,
                               double halfW, double halfH, double cornerRadius = 0.08);
    bool setAvoidanceEnabled(int regionId, bool enabled);
    int avoidanceRegionCount() const { return static_cast<int>(avoidanceIndices_.size()); }
    bool getAvoidanceRegion(int regionId, ThemeAvoidanceRegion& out) const;

    // Sensor inputs
    void setTiltInput(double gx, double gy);
    Vec2 appliedGravity() const { return appliedGravity_; }
    bool feedShakeAccel(double ax, double ay);
    bool triggerShake(double dirX, double dirY, double magnitude);

    // Touch drag (soft spring with force cap) & fling (velocity clamp)
    int beginDrag(double worldX, double worldY);
    void moveDrag(double worldX, double worldY, double dt = 1.0 / 60.0);
    void endDrag();
    int draggedBodyId() const { return dragDynamicId_; }

    // Direct impulse on a dynamic body (wakes its island)
    void applyImpulse(int dynamicId, double ix, double iy);

    // Sleep / wake control & callbacks
    void setCallbacks(ThemeEventCallback onAllAsleep, ThemeEventCallback onWake, void* userData);
    bool allAsleep() const { return isAllAsleep_; }
    void wakeAll();

    // Advance simulation by dt seconds (zero heap allocation after warm-up).
    void step(double dt);

    // Optional physics event sink (B5), forwarded to the internal TGS solver.
    // nullptr (default) leaves behavior unchanged. Body ids in events are raw
    // body indices (walls occupy 0..3), not dynamic ids.
    void setEventBuffer(PhysicsEventBuffer* sink) { solver_.setEventBuffer(sink); }
    PhysicsEventBuffer* eventBuffer() const { return solver_.eventBuffer(); }

    // Diagnostics (zero allocation)
    ThemeStepStats computeStats() const;
    const ThemeRigid2DConfig& config() const { return cfg_; }
    const std::vector<RigidBody2D>& rawBodies() const { return bodies_; }

private:
    void rebuildWalls();
    void notifyWakeIfNeeded();
    void notifySleepIfNeeded();
    void resolveAvoidanceOverlaps();
    void enforceBoundsSafety();
    int dynamicToBodyIndex(int dynamicId) const;

    ThemeRigid2DConfig cfg_;
    TGSSolver solver_;
    std::vector<RigidBody2D> bodies_; // [0..3] = walls, then avoidance & dynamic bodies
    std::vector<int> dynamicIndices_;
    std::vector<uint32_t> dynamicTags_;
    std::vector<int> avoidanceIndices_;
    std::vector<ThemeAvoidanceRegion> avoidanceRegions_;
    std::vector<RevoluteJoint2D> emptyJoints_;
    std::vector<std::pair<int, int>> emptyIgnore_;
    std::vector<Contact2D> scratchContacts_;

    // Tilt / shake state
    Vec2 filteredGravity_{0.0, -10.0};
    Vec2 appliedGravity_{0.0, -10.0};
    double shakeCooldown_ = 0.0;
    uint32_t shakeCounter_ = 0;

    // Drag state
    int dragDynamicId_ = -1;
    Vec2 dragLocalAnchor_{0.0, 0.0};
    Vec2 dragTarget_{0.0, 0.0};
    Vec2 dragVel_{0.0, 0.0};

    // Sleep / wake callback state
    bool isAllAsleep_ = false;
    ThemeEventCallback onAllAsleep_ = nullptr;
    ThemeEventCallback onWake_ = nullptr;
    void* callbackUserData_ = nullptr;
};

} // namespace mphys
