#pragma once

#include "mphys/math3d.hpp"
#include <vector>

namespace mphys {

class ConvexShape3D {
public:
    virtual ~ConvexShape3D() = default;
    virtual Vec3 center() const = 0;
    virtual Vec3 support(const Vec3& dir) const = 0;
};

struct OBB3D final : public ConvexShape3D {
    Vec3 pos{0.0, 0.0, 0.0};
    Vec3 halfExtents{0.5, 0.5, 0.5};
    Quat rot = Quat::identity();
    OBB3D() = default;
    OBB3D(const Vec3& p, const Vec3& h, const Quat& r = Quat::identity()) : pos(p), halfExtents(h), rot(r) {}

    Vec3 center() const override { return pos; }
    Vec3 support(const Vec3& dir) const override;
};

struct Sphere3D final : public ConvexShape3D {
    Vec3 pos{0.0, 0.0, 0.0};
    double radius = 0.5;
    Sphere3D() = default;
    Sphere3D(const Vec3& p, double r) : pos(p), radius(r) {}

    Vec3 center() const override { return pos; }
    Vec3 support(const Vec3& dir) const override;
};

struct CapsuleShape3D final : public ConvexShape3D {
    Vec3 a{0.0, -0.5, 0.0};
    Vec3 b{0.0,  0.5, 0.0};
    double radius = 0.25;
    CapsuleShape3D() = default;
    CapsuleShape3D(const Vec3& a_, const Vec3& b_, double r) : a(a_), b(b_), radius(r) {}

    Vec3 center() const override { return (a + b) * 0.5; }
    Vec3 support(const Vec3& dir) const override;
};

struct CollisionResult3D {
    bool colliding = false;
    double depth = 0.0;
    Vec3 normal{0.0, 0.0, 0.0}; // Unit normal pointing from A to B
};

// 3D GJK intersection test (outputs terminating simplex if requested).
bool gjkIntersect3D(const ConvexShape3D& A, const ConvexShape3D& B,
                    std::vector<Vec3>* simplexOut = nullptr);

// 3D GJK + 3D EPA penetration depth & contact normal.
CollisionResult3D gjkEpaCollide3D(const ConvexShape3D& A, const ConvexShape3D& B);

} // namespace mphys
