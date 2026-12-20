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

// 3D GJK minimum distance & closest points between two convex shapes (0 if overlapping).
double gjkDistance3D(const ConvexShape3D& A, const ConvexShape3D& B,
                     Vec3* closestA = nullptr, Vec3* closestB = nullptr,
                     Vec3* sepNormalAB = nullptr);

// 3D Continuous Collision Detection via Conservative Advancement (TOI in [0, 1]).
struct Motion3D {
    Vec3 vel{0.0, 0.0, 0.0};
    Vec3 omega{0.0, 0.0, 0.0};
};

struct CCDResult3D {
    bool hit = false;
    double toi = 1.0;
    Vec3 normal{0.0, 0.0, 0.0}; // Unit normal from A to B at impact
    Vec3 hitPoint{0.0, 0.0, 0.0};
    int iterations = 0;
};

CCDResult3D ccdConservativeAdvancement3D(const OBB3D& A, const Motion3D& motA,
                                         const OBB3D& B, const Motion3D& motB,
                                         double dt, double tol = 1e-4, int maxIter = 64);

// 3D Box-Box Multi-Point Contact Manifold via SAT + Sutherland-Hodgman Face Clipping
struct ContactPoint3D {
    Vec3 posA{0.0, 0.0, 0.0};
    Vec3 posB{0.0, 0.0, 0.0};
    double depth = 0.0;
    int featureId = 0;
};

struct ContactManifold3D {
    Vec3 normal{0.0, 0.0, 0.0}; // Unit normal pointing from A to B
    std::vector<ContactPoint3D> points;
};

ContactManifold3D collideBoxBoxManifold3D(const OBB3D& A, const OBB3D& B);

} // namespace mphys
