// Reynolds-dependent cylindrical fiber drag. See include/mphys/fiber_drag.hpp.

#include "mphys/fiber_drag.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

namespace {
inline float finiteOr0(float v) { return std::isfinite(v) ? v : 0.0f; }
inline bool positive(float v) { return std::isfinite(v) && v > 0.0f; }

// Bounds that keep every product below representable in float.
constexpr float kMaxSpeed = 1e4f;
constexpr float kMinRadius = 1e-7f;
constexpr float kMaxRadius = 1.0f;
} // namespace

void WindField3D::sample(float x, float y, float z, float t, float& wx, float& wy, float& wz) const {
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    if (field_) field_(x, y, z, t, cx, cy, cz);
    wx = finiteOr0(finiteOr0(x_) + finiteOr0(cx));
    wy = finiteOr0(finiteOr0(y_) + finiteOr0(cy));
    wz = finiteOr0(finiteOr0(z_) + finiteOr0(cz));
}

WindFieldFn WindField3D::callback() const {
    WindField3D copy = *this;
    return [copy](float x, float y, float z, float t, float& wx, float& wy, float& wz) {
        copy.sample(x, y, z, t, wx, wy, wz);
    };
}

FiberAir sanitizeFiberAir(const FiberAir& air) {
    FiberAir out;
    out.density = positive(air.density) ? std::min(air.density, 1e4f) : 0.0f;
    out.kinematicViscosity = positive(air.kinematicViscosity)
                                 ? std::min(std::max(air.kinematicViscosity, 1e-9f), 1.0f)
                                 : FiberAir{}.kinematicViscosity;
    return out;
}

float fiberReynolds(float radius, float speed, float kinematicViscosity) {
    if (!positive(radius) || !positive(kinematicViscosity) || !std::isfinite(speed)) return 0.0f;
    const float re = std::fabs(speed) * (2.0f * radius) / kinematicViscosity;
    return std::isfinite(re) ? re : 3.0e38f;
}

float fiberDragCoefficient(float reynolds) {
    float re = std::isnan(reynolds) ? kFiberReMin : std::fabs(reynolds);
    re = std::min(std::max(re, kFiberReMin), kFiberReMax);
    return kFiberDragA + (kFiberDragB / std::sqrt(re) + kFiberDragC / re);
}

namespace {
struct Eval {
    float re = 0, cd = 0, rate = 0, viscous = 0, speed = 0, diameter = 0;
};

// rate and viscous are 0.5 * rho * D * Cd * speed, in kg/(m*s).
bool evaluate(float radius, float speed, const FiberAir& in, Eval& e) {
    const FiberAir air = sanitizeFiberAir(in);
    if (!positive(radius) || air.density <= 0.0f) return false;
    const float r = std::min(std::max(radius, kMinRadius), kMaxRadius);
    e.diameter = 2.0f * r;
    e.speed = std::isfinite(speed) ? std::min(std::fabs(speed), kMaxSpeed) : 0.0f;
    e.re = fiberReynolds(r, e.speed, air.kinematicViscosity);
    const float rc = std::min(std::max(e.re, kFiberReMin), kFiberReMax);
    const float visc = kFiberDragB / std::sqrt(rc) + kFiberDragC / rc;
    e.cd = kFiberDragA + visc;
    const float k = 0.5f * air.density * e.diameter * e.speed;
    e.rate = k * e.cd;
    e.viscous = k * visc;
    return true;
}
} // namespace

FiberDragSample fiberDrag(float radius, float crossSpeed, const FiberAir& air) {
    FiberDragSample s;
    Eval e;
    if (!evaluate(radius, crossSpeed, air, e)) return s;
    s.reynolds = e.re;
    s.cd = e.cd;
    s.forcePerLength = e.rate * e.speed;
    return s;
}

FiberDragRates fiberDragRates(float radius, float linearDensity, float crossSpeed, const FiberAir& air) {
    FiberDragRates out;
    Eval e;
    if (!positive(linearDensity) || !evaluate(radius, crossSpeed, air, e)) return out;
    const float inv = 1.0f / std::max(linearDensity, 1e-9f);
    out.across = std::min(e.rate * inv, 1e9f);
    // Skin friction acts half as strongly along a slender rod as across it.
    out.along = std::min(0.5f * e.viscous * inv, 1e9f);
    return out;
}

} // namespace mphys
