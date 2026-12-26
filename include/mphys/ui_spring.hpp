#pragma once

// ============================================================================
// ui_spring: interruptible, velocity-inheriting damped springs for theme /
// lockscreen / desktop UI motion.
//
//  - Closed-form (analytic) solution of m x'' + c x' + k (x - target) = 0 for
//    the under-, critically and over-damped regimes, so the result depends only
//    on elapsed time, never on the frame rate or on how dt is split.
//  - Parameterize by stiffness / damping / mass, or by response (seconds per
//    undamped oscillation) / damping ratio (Apple / Android springMotion style).
//  - Retarget at any time: position and velocity stay continuous.
//  - Direct gesture tracking (finger drives the value) followed by release with
//    the gesture velocity; optional rubber-band resistance while dragging.
//  - 1D, 2D and fixed-size N-D (up to 4) values; batches with no heap
//    allocation after reserve().
//  - Settle detection with a flag and an optional callback so the host can stop
//    requesting frames (0 Hz idle).
//  - All inputs are sanitized: NaN / Inf, dt <= 0, huge dt, invalid parameters
//    and near-critical damping are handled without producing NaN.
//
// Zero third-party dependencies, no render / platform code. The types are
// standard-layout and trivially copyable, and a flat C ABI (extern "C",
// pointers + counts, no STL across the boundary) is provided for android_bridge.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mphys {

// ---------------- Parameters ----------------
struct UiSpringParams {
    double stiffness = 170.0;  // k > 0
    double damping = 26.0;     // c >= 0
    double mass = 1.0;         // m > 0

    // SwiftUI / UIKit style: response = period of the undamped oscillation (s),
    // dampingRatio zeta = c / (2 sqrt(k m)). omega0 = 2 pi / response.
    static UiSpringParams fromResponse(double response, double dampingRatio, double mass = 1.0);
    // Android dynamicanimation style: stiffness + dampingRatio.
    static UiSpringParams fromStiffness(double stiffness, double dampingRatio, double mass = 1.0);
    // Task-brief naming: dampingFraction is the same quantity as dampingRatio (zeta).
    static UiSpringParams fromResponseDampingFraction(double response, double dampingFraction, double mass = 1.0) {
        return fromResponse(response, dampingFraction, mass);
    }
    static UiSpringParams fromStiffnessDampingFraction(double stiffness, double dampingFraction, double mass = 1.0) {
        return fromStiffness(stiffness, dampingFraction, mass);
    }

    double omega0() const;         // sqrt(k / m)
    double dampingRatio() const;   // c / (2 sqrt(k m))
    double dampingFraction() const { return dampingRatio(); }  // alias of dampingRatio()
    double response() const;       // 2 pi / omega0
};

// Settle thresholds (absolute, in value units and value units per second).
// Settling is latched: once settled, a spring stays settled until setTarget /
// setVelocity / retarget / tracking / reset moves it out of tolerance again.
struct UiSpringSettle {
    double positionTolerance = 1.0e-3;
    double velocityTolerance = 1.0e-3;
};

enum class UiSpringMode : std::int32_t { Animating = 0, Tracking = 1 };

// Called once when a spring (or a whole batch) transitions to settled.
typedef void (*UiSpringSettleCallback)(void* userData, std::int32_t index);

// Evaluate the analytic solution: advances displacement u (relative to target)
// and velocity v by dt. Exposed for testing / tools. Inputs must be finite.
void uiSpringEvaluate(double u0, double v0, double dt, double omega0, double dampingRatio,
                      double& uOut, double& vOut);

// iOS-style rubber-band resistance: maps a drag offset beyond a bound to a
// diminishing offset. dimension > 0, coefficient typically 0.55.
double uiSpringRubberBand(double offset, double dimension, double coefficient = 0.55);

// ---------------- 1D spring ----------------
struct UiSpring {
    UiSpringParams params;
    UiSpringSettle settle;
    double position = 0.0;
    double velocity = 0.0;
    double target = 0.0;
    std::int32_t settled = 1;
    std::int32_t mode = static_cast<std::int32_t>(UiSpringMode::Animating);
    UiSpringSettleCallback onSettled = nullptr;
    void* callbackUser = nullptr;
    std::int32_t callbackIndex = 0;

    UiSpring() = default;
    explicit UiSpring(const UiSpringParams& p) : params(p) {}

    void setParams(const UiSpringParams& p);          // keeps position / velocity
    void reset(double pos, double vel = 0.0);         // jump (no animation); target unchanged
    void snapTo(double pos);                          // jump and retarget to pos, velocity 0
    void setTarget(double newTarget);                 // interrupt: continuous position + velocity
    void setVelocity(double vel);                     // e.g. inject a gesture velocity
    void retarget(double newTarget, double vel);      // setTarget + setVelocity

    // Direct gesture tracking: beginTracking() detaches the spring; track(pos)
    // moves it with the finger; the velocity is estimated from successive
    // track() calls (or supplied explicitly with trackWithVelocity).
    void beginTracking();
    void track(double pos, double dtSinceLastTrack);
    void trackWithVelocity(double pos, double vel);
    // Release back to the spring: animate toward releaseTarget using the
    // tracked velocity (useVelocity = false) or an explicit gesture velocity.
    void endTracking(double releaseTarget);
    void endTracking(double releaseTarget, double releaseVelocity);
    bool isTracking() const { return mode == static_cast<std::int32_t>(UiSpringMode::Tracking); }

    // Advance by dt seconds. Returns true if settled afterwards.
    bool update(double dt);

    bool isSettled() const { return settled != 0; }
    void setSettleCallback(UiSpringSettleCallback cb, void* user, std::int32_t index = 0);
};

// ---------------- 2D / N-D springs ----------------
// Components share parameters and advance independently.
constexpr int kUiSpringMaxDims = 4;

struct UiSpringND {
    std::int32_t dims = 2;
    UiSpring axis[kUiSpringMaxDims];

    UiSpringND() = default;
    UiSpringND(int dimensions, const UiSpringParams& p);

    void setParams(const UiSpringParams& p);
    void reset(const double* pos, const double* vel = nullptr);
    void snapTo(const double* pos);
    void setTarget(const double* newTarget);
    void setVelocity(const double* vel);
    void retarget(const double* newTarget, const double* vel);
    void beginTracking();
    void track(const double* pos, double dtSinceLastTrack);
    void trackWithVelocity(const double* pos, const double* vel);
    void endTracking(const double* releaseTarget);
    void endTracking(const double* releaseTarget, const double* releaseVelocity);
    bool isTracking() const { return axis[0].isTracking(); }
    bool update(double dt);
    bool isSettled() const;
    void position(double* out) const;
    void velocity(double* out) const;
    void target(double* out) const;
};

struct UiSpring2D {
    UiSpringND nd;
    UiSpring2D() : nd(2, UiSpringParams{}) {}
    explicit UiSpring2D(const UiSpringParams& p) : nd(2, p) {}

    void setParams(const UiSpringParams& p) { nd.setParams(p); }
    void reset(double x, double y, double vx = 0.0, double vy = 0.0);
    void snapTo(double x, double y);
    void setTarget(double x, double y);
    void setVelocity(double vx, double vy);
    void retarget(double x, double y, double vx, double vy);
    void beginTracking();
    void track(double x, double y, double dtSinceLastTrack);
    void trackWithVelocity(double x, double y, double vx, double vy);
    void endTracking(double tx, double ty);
    void endTracking(double tx, double ty, double vx, double vy);
    bool isTracking() const { return nd.isTracking(); }
    bool update(double dt) { return nd.update(dt); }
    bool isSettled() const { return nd.isSettled(); }
    double x() const { return nd.axis[0].position; }
    double y() const { return nd.axis[1].position; }
    double vx() const { return nd.axis[0].velocity; }
    double vy() const { return nd.axis[1].velocity; }
};

// ---------------- Batches (no heap allocation in update) ----------------
class UiSpringBatch {
public:
    void reserve(std::size_t n) { springs_.reserve(n); }
    std::int32_t add(const UiSpring& s = UiSpring{});   // may allocate; call reserve first
    void clear() { springs_.clear(); allSettledFired_ = false; }
    std::size_t size() const { return springs_.size(); }
    UiSpring& operator[](std::size_t i) { return springs_[i]; }
    const UiSpring& operator[](std::size_t i) const { return springs_[i]; }

    // Advances all springs. Returns the number of springs still active
    // (not settled). Never allocates.
    std::int32_t update(double dt);
    bool allSettled() const;
    std::int32_t activeCount() const;
    // Fired once each time the batch goes from "some active" to "all settled".
    void setAllSettledCallback(UiSpringSettleCallback cb, void* user);

private:
    std::vector<UiSpring> springs_;
    UiSpringSettleCallback allCb_ = nullptr;
    void* allUser_ = nullptr;
    bool allSettledFired_ = false;
};

class UiSpringNDBatch {
public:
    void reserve(std::size_t n) { springs_.reserve(n); }
    std::int32_t add(const UiSpringND& s);
    void clear() { springs_.clear(); allSettledFired_ = false; }
    std::size_t size() const { return springs_.size(); }
    UiSpringND& operator[](std::size_t i) { return springs_[i]; }
    const UiSpringND& operator[](std::size_t i) const { return springs_[i]; }
    std::int32_t update(double dt);
    bool allSettled() const;
    std::int32_t activeCount() const;
    void setAllSettledCallback(UiSpringSettleCallback cb, void* user);

private:
    std::vector<UiSpringND> springs_;
    UiSpringSettleCallback allCb_ = nullptr;
    void* allUser_ = nullptr;
    bool allSettledFired_ = false;
};

} // namespace mphys

// ============================================================================
// Flat C ABI (for android_bridge / JNI). Springs are caller-owned PODs.
// ============================================================================
extern "C" {

typedef mphys::UiSpring MphysUiSpring;
typedef mphys::UiSpringND MphysUiSpringND;

void mphys_ui_spring_init(MphysUiSpring* s);
void mphys_ui_spring_set_params(MphysUiSpring* s, double stiffness, double damping, double mass);
void mphys_ui_spring_set_response(MphysUiSpring* s, double response, double dampingRatio, double mass);
// Alias: dampingFraction == dampingRatio.
void mphys_ui_spring_set_response_damping_fraction(MphysUiSpring* s, double response, double dampingFraction, double mass);
void mphys_ui_spring_set_settle_tolerances(MphysUiSpring* s, double positionTolerance, double velocityTolerance);
void mphys_ui_spring_reset(MphysUiSpring* s, double position, double velocity);
void mphys_ui_spring_snap_to(MphysUiSpring* s, double position);
void mphys_ui_spring_set_target(MphysUiSpring* s, double target);
void mphys_ui_spring_set_velocity(MphysUiSpring* s, double velocity);
void mphys_ui_spring_retarget(MphysUiSpring* s, double target, double velocity);
void mphys_ui_spring_begin_tracking(MphysUiSpring* s);
void mphys_ui_spring_track(MphysUiSpring* s, double position, double dtSinceLastTrack);
void mphys_ui_spring_track_with_velocity(MphysUiSpring* s, double position, double velocity);
void mphys_ui_spring_end_tracking(MphysUiSpring* s, double releaseTarget);
void mphys_ui_spring_end_tracking_with_velocity(MphysUiSpring* s, double releaseTarget, double releaseVelocity);
int mphys_ui_spring_update(MphysUiSpring* s, double dt);
double mphys_ui_spring_position(const MphysUiSpring* s);
double mphys_ui_spring_velocity(const MphysUiSpring* s);
int mphys_ui_spring_is_settled(const MphysUiSpring* s);
int mphys_ui_spring_is_tracking(const MphysUiSpring* s);
void mphys_ui_spring_set_settle_callback(MphysUiSpring* s, mphys::UiSpringSettleCallback cb, void* user, int index);

// Batch over a caller-owned array.
int mphys_ui_spring_batch_update(MphysUiSpring* springs, int count, double dt);
int mphys_ui_spring_batch_active_count(const MphysUiSpring* springs, int count);

// N-D (dims 1..4)
void mphys_ui_spring_nd_init(MphysUiSpringND* s, int dims);
int mphys_ui_spring_nd_update(MphysUiSpringND* s, double dt);

double mphys_ui_spring_rubber_band(double offset, double dimension, double coefficient);

} // extern "C"
