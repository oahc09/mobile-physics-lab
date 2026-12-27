#pragma once

// Reynolds-dependent drag of a cylindrical fiber and a shared 3D wind field.
//
// The drag fit is ported from the strand kernel of symplect3d
// (https://github.com/tuzuminami/symplect3d), Copyright (c) 2026 tuzumi minami, MIT License.
// The full license text is in include/mphys/banded_xpbd.hpp.

#include <functional>
#include <utility>

namespace mphys {

// Wind velocity (m/s) at world position (x, y, z) and simulation time t (s).
using WindFieldFn = std::function<void(float x, float y, float z, float t, float& wx, float& wy, float& wz)>;

// Wind field shared by cloth and strands. The sampled velocity is the uniform base
// velocity plus the optional spatiotemporal callback.
class WindField3D {
public:
    WindField3D() = default;
    WindField3D(float x, float y, float z) : x_(x), y_(y), z_(z) {}
    explicit WindField3D(WindFieldFn field) : field_(std::move(field)) {}

    void setUniform(float x, float y, float z) { x_ = x; y_ = y; z_ = z; }
    void setCallback(WindFieldFn field) { field_ = std::move(field); }
    bool hasCallback() const { return static_cast<bool>(field_); }

    // Non-finite components are replaced by 0.
    void sample(float x, float y, float z, float t, float& wx, float& wy, float& wz) const;
    // Adapter for APIs that take a callback.
    WindFieldFn callback() const;

private:
    float x_ = 0.0f, y_ = 0.0f, z_ = 0.0f;
    WindFieldFn field_;
};

// Sucker & Brauer (1975) cylinder drag, fitted as Cd = a + b / sqrt(Re) + c / Re.
constexpr float kFiberDragA = 1.05f;
constexpr float kFiberDragB = 3.5f;
constexpr float kFiberDragC = 5.0f;
constexpr float kFiberReMin = 0.1f;
constexpr float kFiberReMax = 300.0f;

struct FiberAir {
    float density = 1.2f;               // kg/m^3; 0 disables drag
    float kinematicViscosity = 1.5e-5f; // m^2/s
};

// Reynolds number Re = |speed| * 2r / nu. Returns 0 for invalid or zero input.
float fiberReynolds(float radius, float speed, float kinematicViscosity);
// Drag coefficient with Re clamped to [kFiberReMin, kFiberReMax].
float fiberDragCoefficient(float reynolds);

struct FiberDragSample {
    float reynolds = 0.0f;        // unclamped Reynolds number
    float cd = 0.0f;              // clamped drag coefficient
    float forcePerLength = 0.0f;  // N/m across the fiber
};

// Drag per unit length for a cross-flow speed.
FiberDragSample fiberDrag(float radius, float crossSpeed, const FiberAir& air = FiberAir{});

// Implicit drag rates (1/s) for a fiber of the given linear density.
struct FiberDragRates {
    float across = 0.0f;  // normal to the fiber
    float along = 0.0f;   // skin friction along the fiber
};
FiberDragRates fiberDragRates(float radius, float linearDensity, float crossSpeed, const FiberAir& air);

// Returns a sanitized copy of the air parameters.
FiberAir sanitizeFiberAir(const FiberAir& air);

} // namespace mphys
