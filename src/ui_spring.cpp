#include "mphys/ui_spring.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kMaxDt = 60.0;          // seconds; larger dt is clamped (damped springs are at rest long before)
constexpr double kMinPositive = 1.0e-9;

inline bool fin(double v) { return std::isfinite(v); }

UiSpringParams sanitizeParams(const UiSpringParams& p, const UiSpringParams& fallback) {
    UiSpringParams o = p;
    if (!fin(o.mass) || o.mass <= 0.0) o.mass = fin(fallback.mass) && fallback.mass > 0.0 ? fallback.mass : 1.0;
    if (!fin(o.stiffness) || o.stiffness <= 0.0) o.stiffness = fin(fallback.stiffness) && fallback.stiffness > 0.0 ? fallback.stiffness : 170.0;
    if (!fin(o.damping) || o.damping < 0.0) o.damping = fin(fallback.damping) && fallback.damping >= 0.0 ? fallback.damping : 26.0;
    // keep omega0 in a sane range so omega0 * dt never overflows
    o.mass = std::max(o.mass, 1.0e-12);
    const double w = std::sqrt(o.stiffness / o.mass);
    if (!fin(w) || w > 1.0e6) {
        o.stiffness = fallback.stiffness;
        o.mass = fallback.mass;
    }
    if (o.damping / o.mass > 1.0e9) o.damping = fallback.damping;
    return o;
}

// Re-evaluate settled state after a state / target change (without advancing time).
void refreshSettled(UiSpring& s, bool latch = false) {
    const bool at = std::fabs(s.position - s.target) <= s.settle.positionTolerance &&
                    std::fabs(s.velocity) <= s.settle.velocityTolerance;
    if (s.isTracking()) { s.settled = 0; return; }
    // Latched: once settled, stay settled until a target / velocity / tracking change.
    // An under-damped spring can leave and re-enter the tolerance window while its
    // envelope keeps shrinking; without the latch the callback would fire twice.
    if (latch && s.settled) return;
    if (at) {
        if (!s.settled) {
            s.settled = 1;
            if (s.onSettled) s.onSettled(s.callbackUser, s.callbackIndex);
        }
    } else {
        s.settled = 0;
    }
}

} // namespace

// ---------------- Parameters ----------------
UiSpringParams UiSpringParams::fromResponse(double response, double dampingRatio, double mass) {
    UiSpringParams p;
    if (!fin(mass) || mass <= 0.0) mass = 1.0;
    if (!fin(response) || response <= 0.0) response = 0.5;
    response = std::max(response, 1.0e-4);
    if (!fin(dampingRatio) || dampingRatio < 0.0) dampingRatio = 1.0;
    const double w = kTwoPi / response;
    p.mass = mass;
    p.stiffness = mass * w * w;
    p.damping = 2.0 * dampingRatio * w * mass;
    return sanitizeParams(p, UiSpringParams{});
}

UiSpringParams UiSpringParams::fromStiffness(double stiffness, double dampingRatio, double mass) {
    UiSpringParams p;
    if (!fin(mass) || mass <= 0.0) mass = 1.0;
    if (!fin(stiffness) || stiffness <= 0.0) stiffness = 170.0;
    if (!fin(dampingRatio) || dampingRatio < 0.0) dampingRatio = 1.0;
    p.mass = mass;
    p.stiffness = stiffness;
    p.damping = 2.0 * dampingRatio * std::sqrt(stiffness * mass);
    return sanitizeParams(p, UiSpringParams{});
}

double UiSpringParams::omega0() const {
    if (!fin(stiffness) || !fin(mass) || stiffness <= 0.0 || mass <= 0.0) return 0.0;
    return std::sqrt(stiffness / mass);
}

double UiSpringParams::dampingRatio() const {
    if (!fin(stiffness) || !fin(mass) || !fin(damping) || stiffness <= 0.0 || mass <= 0.0) return 0.0;
    return damping / (2.0 * std::sqrt(stiffness * mass));
}

double UiSpringParams::response() const {
    const double w = omega0();
    return w > 0.0 ? kTwoPi / w : 0.0;
}

// ---------------- Analytic solution ----------------
// u'' + 2 zeta w u' + w^2 u = 0
//   u(t) = e^{-a t} [ u0 psi(t) + (v0 + a u0) phi(t) ]
//   v(t) = (v0 + a u0) e^{-a t} psi - q u0 e^{-a t} phi - a u(t)
// with a = zeta w, q = w^2 (1 - zeta^2), and
//   q > 0: psi = cos(sqrt(q) t),  phi = sin(sqrt(q) t)/sqrt(q)
//   q < 0: psi = cosh(sqrt(-q) t), phi = sinh(sqrt(-q) t)/sqrt(-q)
//   q = 0: psi = 1, phi = t
void uiSpringEvaluate(double u0, double v0, double dt, double omega0, double zeta,
                      double& uOut, double& vOut) {
    if (dt <= 0.0) { uOut = u0; vOut = v0; return; }
    const double a = zeta * omega0;
    const double q = omega0 * omega0 * (1.0 - zeta) * (1.0 + zeta); // avoids cancellation near zeta = 1
    double ePsi, ePhi; // e^{-a t} psi, e^{-a t} phi
    const double qt2 = q * dt * dt;
    if (std::fabs(qt2) < 1.0e-4) {
        // Near-critical (or very small step): Taylor series in (q t^2), error < 1e-18 relative.
        const double e = std::exp(-a * dt);
        const double psi = 1.0 + qt2 * (-0.5 + qt2 * (1.0 / 24.0 - qt2 / 720.0));
        const double phi = dt * (1.0 + qt2 * (-1.0 / 6.0 + qt2 * (1.0 / 120.0 - qt2 / 5040.0)));
        ePsi = e * psi;
        ePhi = e * phi;
    } else if (q > 0.0) {
        const double wd = std::sqrt(q);
        const double e = std::exp(-a * dt);
        ePsi = e * std::cos(wd * dt);
        ePhi = e * std::sin(wd * dt) / wd;
    } else {
        const double beta = std::sqrt(-q);
        // e^{-a t} cosh(beta t) and e^{-a t} sinh(beta t) overflow if computed separately;
        // use a - beta = w^2 / (a + beta) for the slow root to avoid cancellation.
        const double slow = (omega0 * omega0) / (a + beta);
        const double eSlow = std::exp(-slow * dt);
        const double eFast = std::exp(-(a + beta) * dt);
        ePsi = 0.5 * (eSlow + eFast);
        ePhi = 0.5 * (eSlow - eFast) / beta;
    }
    const double b = v0 + a * u0;
    const double u = u0 * ePsi + b * ePhi;
    const double v = b * ePsi - q * u0 * ePhi - a * u;
    uOut = u;
    vOut = v;
}

double uiSpringRubberBand(double offset, double dimension, double coefficient) {
    if (!fin(offset)) return 0.0;
    if (!fin(dimension) || dimension <= 0.0) return offset;
    if (!fin(coefficient) || coefficient <= 0.0) coefficient = 0.55;
    const double x = std::fabs(offset);
    const double r = (1.0 - 1.0 / (x * coefficient / dimension + 1.0)) * dimension;
    return offset < 0.0 ? -r : r;
}

// ---------------- 1D spring ----------------
void UiSpring::setSettleCallback(UiSpringSettleCallback cb, void* user, std::int32_t index) {
    onSettled = cb;
    callbackUser = user;
    callbackIndex = index;
}

void UiSpring::setParams(const UiSpringParams& p) {
    params = sanitizeParams(p, sanitizeParams(params, UiSpringParams{}));
}

void UiSpring::reset(double pos, double vel) {
    if (fin(pos)) position = pos;
    velocity = fin(vel) ? vel : 0.0;
    if (!fin(position)) position = fin(target) ? target : 0.0;
    if (!fin(target)) target = position;
    refreshSettled(*this);
}

void UiSpring::snapTo(double pos) {
    if (!fin(pos)) return;
    position = pos;
    target = pos;
    velocity = 0.0;
    mode = static_cast<std::int32_t>(UiSpringMode::Animating);
    refreshSettled(*this);
}

void UiSpring::setTarget(double newTarget) {
    if (!fin(newTarget)) return;
    if (!fin(position)) position = newTarget;
    if (!fin(velocity)) velocity = 0.0;
    if (!fin(target)) target = newTarget;
    target = newTarget;
    if (isTracking()) { settled = 0; return; }
    refreshSettled(*this);
}

void UiSpring::setVelocity(double vel) {
    if (!fin(vel)) return;
    velocity = vel;
    refreshSettled(*this);
}

void UiSpring::retarget(double newTarget, double vel) {
    if (fin(vel)) velocity = vel;
    if (fin(newTarget)) {
        if (!fin(position)) position = newTarget;
        target = newTarget;
    }
    if (!fin(velocity)) velocity = 0.0;
    if (isTracking()) { settled = 0; return; }
    refreshSettled(*this);
}

void UiSpring::beginTracking() {
    mode = static_cast<std::int32_t>(UiSpringMode::Tracking);
    if (!fin(position)) position = fin(target) ? target : 0.0;
    velocity = 0.0;
    settled = 0;
}

void UiSpring::track(double pos, double dtSinceLastTrack) {
    if (!fin(pos)) return;
    if (!isTracking()) beginTracking();
    if (!fin(position)) position = pos;
    if (fin(dtSinceLastTrack) && dtSinceLastTrack > kMinPositive) {
        const double v = (pos - position) / dtSinceLastTrack;
        velocity = fin(v) ? v : 0.0;
    }
    position = pos;
    settled = 0;
}

void UiSpring::trackWithVelocity(double pos, double vel) {
    if (!fin(pos)) return;
    if (!isTracking()) beginTracking();
    position = pos;
    if (fin(vel)) velocity = vel;
    settled = 0;
}

void UiSpring::endTracking(double releaseTarget) {
    mode = static_cast<std::int32_t>(UiSpringMode::Animating);
    if (fin(releaseTarget)) target = releaseTarget;
    else if (!fin(target)) target = fin(position) ? position : 0.0;
    if (!fin(position)) position = target;
    if (!fin(velocity)) velocity = 0.0;
    refreshSettled(*this);
}

void UiSpring::endTracking(double releaseTarget, double releaseVelocity) {
    if (fin(releaseVelocity)) velocity = releaseVelocity;
    endTracking(releaseTarget);
}

bool UiSpring::update(double dt) {
    // Repair corrupt state.
    if (!fin(target)) target = fin(position) ? position : 0.0;
    if (!fin(position)) position = target;
    if (!fin(velocity)) velocity = 0.0;
    if (!fin(settle.positionTolerance) || settle.positionTolerance < 0.0) settle.positionTolerance = 1.0e-3;
    if (!fin(settle.velocityTolerance) || settle.velocityTolerance < 0.0) settle.velocityTolerance = 1.0e-3;

    if (isTracking()) { settled = 0; return false; }

    if (!fin(dt)) {
        if (dt > 0.0) dt = kMaxDt;   // +Inf: jump to rest
        else return isSettled();      // NaN / -Inf: ignore
    }
    if (dt <= 0.0) return isSettled();
    dt = std::min(dt, kMaxDt);

    params = sanitizeParams(params, UiSpringParams{});
    const double w = params.omega0();
    const double zeta = params.dampingRatio();

    double u = position - target;
    double v = velocity;
    if (u == 0.0 && v == 0.0) {
        refreshSettled(*this, true);
        return isSettled();
    }
    uiSpringEvaluate(u, v, dt, w, zeta, u, v);
    if (!fin(u) || !fin(v)) { u = 0.0; v = 0.0; }
    position = target + u;
    velocity = v;
    refreshSettled(*this, true);
    return isSettled();
}

// ---------------- N-D ----------------
UiSpringND::UiSpringND(int dimensions, const UiSpringParams& p) {
    dims = std::max(1, std::min(dimensions, kUiSpringMaxDims));
    for (int i = 0; i < kUiSpringMaxDims; ++i) axis[i].setParams(p);
}

void UiSpringND::setParams(const UiSpringParams& p) { for (auto& a : axis) a.setParams(p); }

void UiSpringND::reset(const double* pos, const double* vel) {
    if (!pos) return;
    for (int i = 0; i < dims; ++i) axis[i].reset(pos[i], vel ? vel[i] : 0.0);
}
void UiSpringND::snapTo(const double* pos) { if (pos) for (int i = 0; i < dims; ++i) axis[i].snapTo(pos[i]); }
void UiSpringND::setTarget(const double* t) { if (t) for (int i = 0; i < dims; ++i) axis[i].setTarget(t[i]); }
void UiSpringND::setVelocity(const double* v) { if (v) for (int i = 0; i < dims; ++i) axis[i].setVelocity(v[i]); }
void UiSpringND::retarget(const double* t, const double* v) {
    for (int i = 0; i < dims; ++i) axis[i].retarget(t ? t[i] : axis[i].target, v ? v[i] : axis[i].velocity);
}
void UiSpringND::beginTracking() { for (int i = 0; i < dims; ++i) axis[i].beginTracking(); }
void UiSpringND::track(const double* pos, double dt) { if (pos) for (int i = 0; i < dims; ++i) axis[i].track(pos[i], dt); }
void UiSpringND::trackWithVelocity(const double* pos, const double* vel) {
    if (pos) for (int i = 0; i < dims; ++i) axis[i].trackWithVelocity(pos[i], vel ? vel[i] : 0.0);
}
void UiSpringND::endTracking(const double* t) { for (int i = 0; i < dims; ++i) axis[i].endTracking(t ? t[i] : axis[i].position); }
void UiSpringND::endTracking(const double* t, const double* rv) {
    for (int i = 0; i < dims; ++i) {
        if (rv) axis[i].endTracking(t ? t[i] : axis[i].position, rv[i]);
        else axis[i].endTracking(t ? t[i] : axis[i].position);
    }
}
bool UiSpringND::update(double dt) {
    bool all = true;
    for (int i = 0; i < dims; ++i) all = axis[i].update(dt) && all;
    return all;
}
bool UiSpringND::isSettled() const {
    for (int i = 0; i < dims; ++i) if (!axis[i].isSettled()) return false;
    return true;
}
void UiSpringND::position(double* out) const { if (out) for (int i = 0; i < dims; ++i) out[i] = axis[i].position; }
void UiSpringND::velocity(double* out) const { if (out) for (int i = 0; i < dims; ++i) out[i] = axis[i].velocity; }
void UiSpringND::target(double* out) const { if (out) for (int i = 0; i < dims; ++i) out[i] = axis[i].target; }

void UiSpring2D::reset(double x, double y, double vx, double vy) { nd.axis[0].reset(x, vx); nd.axis[1].reset(y, vy); }
void UiSpring2D::snapTo(double x, double y) { nd.axis[0].snapTo(x); nd.axis[1].snapTo(y); }
void UiSpring2D::setTarget(double x, double y) { nd.axis[0].setTarget(x); nd.axis[1].setTarget(y); }
void UiSpring2D::setVelocity(double vx, double vy) { nd.axis[0].setVelocity(vx); nd.axis[1].setVelocity(vy); }
void UiSpring2D::retarget(double x, double y, double vx, double vy) { nd.axis[0].retarget(x, vx); nd.axis[1].retarget(y, vy); }
void UiSpring2D::beginTracking() { nd.beginTracking(); }
void UiSpring2D::track(double x, double y, double dt) { nd.axis[0].track(x, dt); nd.axis[1].track(y, dt); }
void UiSpring2D::trackWithVelocity(double x, double y, double vx, double vy) {
    nd.axis[0].trackWithVelocity(x, vx);
    nd.axis[1].trackWithVelocity(y, vy);
}
void UiSpring2D::endTracking(double tx, double ty) { nd.axis[0].endTracking(tx); nd.axis[1].endTracking(ty); }
void UiSpring2D::endTracking(double tx, double ty, double vx, double vy) {
    nd.axis[0].endTracking(tx, vx);
    nd.axis[1].endTracking(ty, vy);
}

// ---------------- Batches ----------------
std::int32_t UiSpringBatch::add(const UiSpring& s) {
    springs_.push_back(s);
    springs_.back().params = sanitizeParams(springs_.back().params, UiSpringParams{});
    allSettledFired_ = false;
    return static_cast<std::int32_t>(springs_.size() - 1);
}

std::int32_t UiSpringBatch::update(double dt) {
    std::int32_t active = 0;
    for (auto& s : springs_) {
        if (!s.update(dt)) ++active;
    }
    if (active == 0 && !springs_.empty()) {
        if (!allSettledFired_) {
            allSettledFired_ = true;
            if (allCb_) allCb_(allUser_, -1);
        }
    } else if (active > 0) {
        allSettledFired_ = false;
    }
    return active;
}

bool UiSpringBatch::allSettled() const {
    for (const auto& s : springs_) if (!s.isSettled()) return false;
    return true;
}

std::int32_t UiSpringBatch::activeCount() const {
    std::int32_t n = 0;
    for (const auto& s : springs_) if (!s.isSettled()) ++n;
    return n;
}

void UiSpringBatch::setAllSettledCallback(UiSpringSettleCallback cb, void* user) { allCb_ = cb; allUser_ = user; }

std::int32_t UiSpringNDBatch::add(const UiSpringND& s) {
    springs_.push_back(s);
    allSettledFired_ = false;
    return static_cast<std::int32_t>(springs_.size() - 1);
}

std::int32_t UiSpringNDBatch::update(double dt) {
    std::int32_t active = 0;
    for (auto& s : springs_) {
        if (!s.update(dt)) ++active;
    }
    if (active == 0 && !springs_.empty()) {
        if (!allSettledFired_) {
            allSettledFired_ = true;
            if (allCb_) allCb_(allUser_, -1);
        }
    } else if (active > 0) {
        allSettledFired_ = false;
    }
    return active;
}

bool UiSpringNDBatch::allSettled() const {
    for (const auto& s : springs_) if (!s.isSettled()) return false;
    return true;
}

std::int32_t UiSpringNDBatch::activeCount() const {
    std::int32_t n = 0;
    for (const auto& s : springs_) if (!s.isSettled()) ++n;
    return n;
}

void UiSpringNDBatch::setAllSettledCallback(UiSpringSettleCallback cb, void* user) { allCb_ = cb; allUser_ = user; }

} // namespace mphys

// ---------------- C ABI ----------------
extern "C" {

void mphys_ui_spring_init(MphysUiSpring* s) { if (s) *s = MphysUiSpring{}; }
void mphys_ui_spring_set_params(MphysUiSpring* s, double k, double c, double m) {
    if (s) s->setParams(mphys::UiSpringParams{k, c, m});
}
void mphys_ui_spring_set_response(MphysUiSpring* s, double response, double dampingRatio, double m) {
    if (s) s->setParams(mphys::UiSpringParams::fromResponse(response, dampingRatio, m));
}
void mphys_ui_spring_set_response_damping_fraction(MphysUiSpring* s, double response, double dampingFraction, double m) {
    mphys_ui_spring_set_response(s, response, dampingFraction, m);
}
void mphys_ui_spring_set_settle_tolerances(MphysUiSpring* s, double pt, double vt) {
    if (!s) return;
    if (std::isfinite(pt) && pt >= 0.0) s->settle.positionTolerance = pt;
    if (std::isfinite(vt) && vt >= 0.0) s->settle.velocityTolerance = vt;
}
void mphys_ui_spring_reset(MphysUiSpring* s, double p, double v) { if (s) s->reset(p, v); }
void mphys_ui_spring_snap_to(MphysUiSpring* s, double p) { if (s) s->snapTo(p); }
void mphys_ui_spring_set_target(MphysUiSpring* s, double t) { if (s) s->setTarget(t); }
void mphys_ui_spring_set_velocity(MphysUiSpring* s, double v) { if (s) s->setVelocity(v); }
void mphys_ui_spring_retarget(MphysUiSpring* s, double t, double v) { if (s) s->retarget(t, v); }
void mphys_ui_spring_begin_tracking(MphysUiSpring* s) { if (s) s->beginTracking(); }
void mphys_ui_spring_track(MphysUiSpring* s, double p, double dt) { if (s) s->track(p, dt); }
void mphys_ui_spring_track_with_velocity(MphysUiSpring* s, double p, double v) { if (s) s->trackWithVelocity(p, v); }
void mphys_ui_spring_end_tracking(MphysUiSpring* s, double t) { if (s) s->endTracking(t); }
void mphys_ui_spring_end_tracking_with_velocity(MphysUiSpring* s, double t, double v) { if (s) s->endTracking(t, v); }
int mphys_ui_spring_update(MphysUiSpring* s, double dt) { return s ? (s->update(dt) ? 1 : 0) : 1; }
double mphys_ui_spring_position(const MphysUiSpring* s) { return s ? s->position : 0.0; }
double mphys_ui_spring_velocity(const MphysUiSpring* s) { return s ? s->velocity : 0.0; }
int mphys_ui_spring_is_settled(const MphysUiSpring* s) { return s ? (s->isSettled() ? 1 : 0) : 1; }
int mphys_ui_spring_is_tracking(const MphysUiSpring* s) { return s ? (s->isTracking() ? 1 : 0) : 0; }
void mphys_ui_spring_set_settle_callback(MphysUiSpring* s, mphys::UiSpringSettleCallback cb, void* user, int index) {
    if (s) s->setSettleCallback(cb, user, index);
}

int mphys_ui_spring_batch_update(MphysUiSpring* springs, int count, double dt) {
    if (!springs || count <= 0) return 0;
    int active = 0;
    for (int i = 0; i < count; ++i) if (!springs[i].update(dt)) ++active;
    return active;
}
int mphys_ui_spring_batch_active_count(const MphysUiSpring* springs, int count) {
    if (!springs || count <= 0) return 0;
    int active = 0;
    for (int i = 0; i < count; ++i) if (!springs[i].isSettled()) ++active;
    return active;
}

void mphys_ui_spring_nd_init(MphysUiSpringND* s, int dims) { if (s) *s = mphys::UiSpringND(dims, mphys::UiSpringParams{}); }
int mphys_ui_spring_nd_update(MphysUiSpringND* s, double dt) { return s ? (s->update(dt) ? 1 : 0) : 1; }

double mphys_ui_spring_rubber_band(double offset, double dimension, double coefficient) {
    return mphys::uiSpringRubberBand(offset, dimension, coefficient);
}

} // extern "C"
