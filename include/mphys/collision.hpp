#pragma once

#include "mphys/math.hpp"
#include <vector>

namespace mphys {

struct ConvexPoly2D {
    std::vector<Vec2> verts; // Counter-clockwise world-space vertices

    Vec2 centroid() const;
    Vec2 support(const Vec2& dir) const;
};

ConvexPoly2D makeBoxPoly(const Vec2& center, double hx, double hy, double angleRad = 0.0);
ConvexPoly2D makeRegularPoly(const Vec2& center, double radius, int sides, double angleRad = 0.0);

struct CollisionResult {
    bool colliding = false;
    double depth = 0.0;
    Vec2 normal{0.0, 0.0}; // Unit normal pointing from A to B (push B along +normal, A along -normal)
};

// 2D GJK intersection test (optionally outputs terminating simplex for EPA).
bool gjkIntersect(const ConvexPoly2D& A, const ConvexPoly2D& B, std::vector<Vec2>* simplexOut = nullptr);

// 2D GJK + EPA penetration depth & contact normal.
CollisionResult gjkEpaCollide(const ConvexPoly2D& A, const ConvexPoly2D& B);

// 2D SAT (Separating Axis Theorem) for ground-truth cross-validation.
CollisionResult satCollide(const ConvexPoly2D& A, const ConvexPoly2D& B);

// High-speed tunneling test: moving AABB vs static thin wall AABB.
struct AABB2D {
    Vec2 center;
    Vec2 halfExtents;
};

struct CCDResult {
    bool hit = false;
    double toi = 1.0;        // Normalized time of impact in [0, 1]
    Vec2 finalCenter{0.0, 0.0};
    Vec2 normal{0.0, 0.0};   // Points from wall to moving body
};

// Naive discrete step: advance by v*dt then test AABB overlap.
CCDResult stepDiscreteAABB(const AABB2D& mover, const Vec2& vel, const AABB2D& wall, double dt);

// Speculative contact: clamp closing velocity by gap / dt before integrating.
CCDResult stepSpeculativeAABB(const AABB2D& mover, const Vec2& vel, const AABB2D& wall, double dt);

// Exact swept AABB (Minkowski sum raycast) continuous collision detection.
CCDResult stepSweptCCDAABB(const AABB2D& mover, const Vec2& vel, const AABB2D& wall, double dt);

} // namespace mphys
