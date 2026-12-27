#include "mphys/collision.hpp"

#include <cmath>
#include <limits>

namespace mphys {

Vec2 ConvexPoly2D::centroid() const {
    Vec2 c{0.0, 0.0};
    if (verts.empty()) return c;
    for (const auto& v : verts) c += v;
    return c / static_cast<double>(verts.size());
}

Vec2 ConvexPoly2D::support(const Vec2& dir) const {
    double best = -std::numeric_limits<double>::infinity();
    Vec2 res = verts.empty() ? Vec2{} : verts[0];
    for (const auto& v : verts) {
        double d = v.dot(dir);
        if (d > best) {
            best = d;
            res = v;
        }
    }
    return res;
}

ConvexPoly2D makeBoxPoly(const Vec2& center, double hx, double hy, double angleRad) {
    ConvexPoly2D p;
    const Vec2 local[4] = {{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}};
    p.verts.reserve(4);
    for (int i = 0; i < 4; ++i) {
        p.verts.push_back(center + rotate2D(angleRad, local[i]));
    }
    return p;
}

ConvexPoly2D makeRegularPoly(const Vec2& center, double radius, int sides, double angleRad) {
    ConvexPoly2D p;
    p.verts.reserve(sides);
    for (int i = 0; i < sides; ++i) {
        double a = angleRad + 2.0 * kPi * static_cast<double>(i) / static_cast<double>(sides);
        p.verts.push_back({center.x + radius * std::cos(a), center.y + radius * std::sin(a)});
    }
    return p;
}

namespace {

Vec2 minkowskiSupport(const ConvexPoly2D& A, const ConvexPoly2D& B, const Vec2& dir) {
    return A.support(dir) - B.support(-dir);
}

// Triple product (a x b) x c in 2D = b*(a.c) - a*(b.c)
Vec2 tripleProd(const Vec2& a, const Vec2& b, const Vec2& c) {
    return b * a.dot(c) - a * b.dot(c);
}

bool handleSimplex(std::vector<Vec2>& simplex, Vec2& dir) {
    if (simplex.size() == 2) {
        const Vec2& B = simplex[0];
        const Vec2& A = simplex[1];
        Vec2 AB = B - A;
        Vec2 AO = -A;
        Vec2 abPerp = tripleProd(AB, AO, AB);
        if (abPerp.lenSq() < 1e-18) {
            // Origin lies on line AB; pick a perpendicular normal.
            abPerp = AB.perp();
        }
        dir = abPerp;
        return false;
    }

    // Triangle case: simplex = {C, B, A} where A is newest.
    const Vec2& C = simplex[0];
    const Vec2& B = simplex[1];
    const Vec2& A = simplex[2];

    Vec2 AB = B - A;
    Vec2 AC = C - A;
    Vec2 AO = -A;

    Vec2 abPerp = tripleProd(AC, AB, AB); // Points away from C
    Vec2 acPerp = tripleProd(AB, AC, AC); // Points away from B

    if (abPerp.dot(AO) > 0.0) {
        simplex.erase(simplex.begin()); // Remove C
        dir = abPerp;
        return false;
    }
    if (acPerp.dot(AO) > 0.0) {
        simplex.erase(simplex.begin() + 1); // Remove B
        dir = acPerp;
        return false;
    }
    return true; // Origin is inside triangle ABC
}

} // namespace

bool gjkIntersect(const ConvexPoly2D& A, const ConvexPoly2D& B, std::vector<Vec2>* simplexOut) {
    Vec2 dir = B.centroid() - A.centroid();
    if (dir.lenSq() < 1e-12) dir = {1.0, 0.0};

    std::vector<Vec2> simplex;
    simplex.reserve(4);

    Vec2 p = minkowskiSupport(A, B, dir);
    simplex.push_back(p);
    dir = -p;

    if (dir.lenSq() < 1e-18) {
        if (simplexOut) *simplexOut = simplex;
        return true;
    }

    for (int iter = 0; iter < 64; ++iter) {
        Vec2 a = minkowskiSupport(A, B, dir);
        if (a.dot(dir) < 0.0) {
            return false; // Separating axis found
        }
        simplex.push_back(a);
        if (handleSimplex(simplex, dir)) {
            if (simplexOut) *simplexOut = simplex;
            return true;
        }
    }
    return false;
}

CollisionResult gjkEpaCollide(const ConvexPoly2D& A, const ConvexPoly2D& B) {
    CollisionResult res;
    std::vector<Vec2> poly;
    if (!gjkIntersect(A, B, &poly)) {
        return res;
    }

    // Ensure EPA starts with a valid 3-vertex simplex enclosing the origin.
    const Vec2 fallbackDirs[4] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    int fb = 0;
    while (poly.size() < 3 && fb < 4) {
        Vec2 cand = minkowskiSupport(A, B, fallbackDirs[fb++]);
        bool dup = false;
        for (const auto& v : poly) {
            if ((v - cand).lenSq() < 1e-12) { dup = true; break; }
        }
        if (!dup) poly.push_back(cand);
    }
    if (poly.size() < 3) {
        return res;
    }

    // Compute winding: ensure CCW so outward edge normal of edge (i -> j) is (e.y, -e.x).
    double area2 = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const Vec2& p = poly[i];
        const Vec2& q = poly[(i + 1) % poly.size()];
        area2 += p.cross(q);
    }
    if (area2 < 0.0) {
        std::reverse(poly.begin(), poly.end());
    }

    for (int iter = 0; iter < 64; ++iter) {
        double minDist = std::numeric_limits<double>::infinity();
        size_t bestIdx = 0;
        Vec2 bestNormal{0.0, 0.0};

        for (size_t i = 0; i < poly.size(); ++i) {
            const Vec2& a = poly[i];
            const Vec2& b = poly[(i + 1) % poly.size()];
            Vec2 e = b - a;
            // Outward normal for CCW polygon
            Vec2 n = Vec2{e.y, -e.x}.normalized();
            double d = n.dot(a);
            if (d < 0.0) {
                d = -d;
                n = -n;
            }
            if (d < minDist) {
                minDist = d;
                bestIdx = i;
                bestNormal = n;
            }
        }

        Vec2 sup = minkowskiSupport(A, B, bestNormal);
        double sDist = sup.dot(bestNormal);
        if (sDist - minDist < 1e-7) {
            res.colliding = true;
            res.depth = minDist;
            // Outward normal of (A - B) points from A to B (shifting B by +depth*n separates them).
            res.normal = bestNormal;
            return res;
        }
        poly.insert(poly.begin() + static_cast<std::ptrdiff_t>(bestIdx + 1), sup);
    }

    return res;
}

CollisionResult satCollide(const ConvexPoly2D& A, const ConvexPoly2D& B) {
    CollisionResult res;
    double minOverlap = std::numeric_limits<double>::infinity();
    Vec2 bestAxis{0.0, 0.0};
    bool axisOriented = false;

    auto project = [](const ConvexPoly2D& poly, const Vec2& axis, double& outMin, double& outMax) {
        outMin = std::numeric_limits<double>::infinity();
        outMax = -std::numeric_limits<double>::infinity();
        for (const auto& v : poly.verts) {
            double p = v.dot(axis);
            outMin = std::min(outMin, p);
            outMax = std::max(outMax, p);
        }
    };

    auto testAxes = [&](const ConvexPoly2D& poly) -> bool {
        const size_t n = poly.verts.size();
        for (size_t i = 0; i < n; ++i) {
            Vec2 e = poly.verts[(i + 1) % n] - poly.verts[i];
            Vec2 axis = Vec2{e.y, -e.x}.normalized();
            if (axis.lenSq() < 1e-12) continue;

            double minA, maxA, minB, maxB;
            project(A, axis, minA, maxA);
            project(B, axis, minB, maxB);

            double overlap = std::min(maxA, maxB) - std::max(minA, minB);
            if (overlap <= 0.0) {
                return false; // Separating axis
            }
            // Minimum translation of B along this axis. The intersection length
            // underestimates the separation when one interval fully contains the
            // other; the true distance is the shorter of the two exit shifts:
            //   +axis: maxA - minB,   -axis: maxB - minA.
            // For a proper partial overlap this equals the intersection length.
            const double sepPos = maxA - minB;
            const double sepNeg = maxB - minA;
            const double sep = std::min(sepPos, sepNeg);
            if (sep < minOverlap) {
                minOverlap = sep;
                if (sepPos < sepNeg) {
                    bestAxis = axis;       // push B along +axis
                    axisOriented = true;
                } else if (sepNeg < sepPos) {
                    bestAxis = -axis;      // push B along -axis
                    axisOriented = true;
                } else {
                    bestAxis = axis;       // tie: orient by centroids below
                    axisOriented = false;
                }
            }
        }
        return true;
    };

    if (!testAxes(A) || !testAxes(B)) {
        return res;
    }

    // Orient normal from A to B. When the shorter exit direction was unique it
    // is already encoded in bestAxis; only a tie falls back to the centroids.
    if (!axisOriented && bestAxis.dot(B.centroid() - A.centroid()) < 0.0) {
        bestAxis = -bestAxis;
    }
    res.colliding = true;
    res.depth = minOverlap;
    res.normal = bestAxis;
    return res;
}

namespace {

bool aabbOverlap(const AABB2D& a, const AABB2D& b) {
    return std::abs(a.center.x - b.center.x) <= (a.halfExtents.x + b.halfExtents.x) &&
           std::abs(a.center.y - b.center.y) <= (a.halfExtents.y + b.halfExtents.y);
}

} // namespace

CCDResult stepDiscreteAABB(const AABB2D& mover, const Vec2& vel, const AABB2D& wall, double dt) {
    CCDResult out;
    AABB2D next = mover;
    next.center += vel * dt;
    out.finalCenter = next.center;
    if (aabbOverlap(next, wall)) {
        out.hit = true;
        out.toi = 1.0;
    }
    return out;
}

CCDResult stepSpeculativeAABB(const AABB2D& mover, const Vec2& vel, const AABB2D& wall, double dt) {
    CCDResult out;
    // Generate speculative contact along the dominant approach axis (here X-axis thin wall).
    Vec2 v = vel;
    double sumHx = mover.halfExtents.x + wall.halfExtents.x;
    double sumHy = mover.halfExtents.y + wall.halfExtents.y;
    bool yOverlaps = std::abs(mover.center.y - wall.center.y) <= sumHy;

    if (yOverlaps && v.x > 0.0 && mover.center.x < wall.center.x) {
        double gap = (wall.center.x - mover.center.x) - sumHx;
        if (gap >= 0.0 && v.x * dt > gap) {
            // Speculative constraint: v_n <= gap / dt
            v.x = gap / dt;
            out.hit = true;
            out.toi = (vel.x > 1e-12) ? (gap / (vel.x * dt)) : 0.0;
            out.normal = {-1.0, 0.0};
        }
    } else if (yOverlaps && v.x < 0.0 && mover.center.x > wall.center.x) {
        double gap = (mover.center.x - wall.center.x) - sumHx;
        if (gap >= 0.0 && (-v.x) * dt > gap) {
            v.x = -gap / dt;
            out.hit = true;
            out.toi = (vel.x < -1e-12) ? (gap / (-vel.x * dt)) : 0.0;
            out.normal = {1.0, 0.0};
        }
    }

    out.finalCenter = mover.center + v * dt;
    return out;
}

CCDResult stepSweptCCDAABB(const AABB2D& mover, const Vec2& vel, const AABB2D& wall, double dt) {
    CCDResult out;
    // Raycast from mover.center with delta d = vel * dt against Minkowski-expanded wall AABB.
    Vec2 d = vel * dt;
    Vec2 ext = wall.halfExtents + mover.halfExtents;
    Vec2 minB = wall.center - ext;
    Vec2 maxB = wall.center + ext;

    double tmin = 0.0;
    double tmax = 1.0;
    Vec2 hitNormal{0.0, 0.0};

    // X slab
    if (std::abs(d.x) < 1e-12) {
        if (mover.center.x < minB.x || mover.center.x > maxB.x) {
            out.finalCenter = mover.center + d;
            return out;
        }
    } else {
        double invD = 1.0 / d.x;
        double t1 = (minB.x - mover.center.x) * invD;
        double t2 = (maxB.x - mover.center.x) * invD;
        Vec2 n{-1.0, 0.0};
        if (t1 > t2) { std::swap(t1, t2); n = {1.0, 0.0}; }
        if (t1 > tmin) { tmin = t1; hitNormal = n; }
        tmax = std::min(tmax, t2);
        if (tmin > tmax) {
            out.finalCenter = mover.center + d;
            return out;
        }
    }

    // Y slab
    if (std::abs(d.y) < 1e-12) {
        if (mover.center.y < minB.y || mover.center.y > maxB.y) {
            out.finalCenter = mover.center + d;
            return out;
        }
    } else {
        double invD = 1.0 / d.y;
        double t1 = (minB.y - mover.center.y) * invD;
        double t2 = (maxB.y - mover.center.y) * invD;
        Vec2 n{0.0, -1.0};
        if (t1 > t2) { std::swap(t1, t2); n = {0.0, 1.0}; }
        if (t1 > tmin) { tmin = t1; hitNormal = n; }
        tmax = std::min(tmax, t2);
        if (tmin > tmax) {
            out.finalCenter = mover.center + d;
            return out;
        }
    }

    out.hit = true;
    out.toi = tmin;
    out.normal = hitNormal;
    out.finalCenter = mover.center + d * tmin;
    return out;
}

} // namespace mphys
