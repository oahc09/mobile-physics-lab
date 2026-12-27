#include "mphys/collision3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace mphys {

Vec3 OBB3D::support(const Vec3& dir) const {
    Vec3 localDir = rot.conjugate().rotate(dir);
    Vec3 localSup{
        (localDir.x >= 0.0) ? halfExtents.x : -halfExtents.x,
        (localDir.y >= 0.0) ? halfExtents.y : -halfExtents.y,
        (localDir.z >= 0.0) ? halfExtents.z : -halfExtents.z
    };
    return pos + rot.rotate(localSup);
}

Vec3 Sphere3D::support(const Vec3& dir) const {
    double l = dir.len();
    return (l > 1e-12) ? (pos + dir * (radius / l)) : Vec3{pos.x + radius, pos.y, pos.z};
}

Vec3 CapsuleShape3D::support(const Vec3& dir) const {
    Vec3 endPt = (a.dot(dir) >= b.dot(dir)) ? a : b;
    double l = dir.len();
    return (l > 1e-12) ? (endPt + dir * (radius / l)) : Vec3{endPt.x + radius, endPt.y, endPt.z};
}

namespace {

Vec3 minkowskiSupport3D(const ConvexShape3D& A, const ConvexShape3D& B, const Vec3& dir) {
    return A.support(dir) - B.support(-dir);
}

Vec3 anyOrthogonal(const Vec3& v) {
    Vec3 axis = (std::abs(v.x) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    return cross3(v, axis).normalized();
}

bool sameDir(const Vec3& a, const Vec3& b) { return a.dot(b) > 0.0; }

bool handleLine3D(std::vector<Vec3>& s, Vec3& dir) {
    // s = {B, A} where A is newest
    const Vec3 B = s[0];
    const Vec3 A = s[1];
    Vec3 AB = B - A;
    Vec3 AO = -A;
    if (sameDir(AB, AO)) {
        dir = cross3(cross3(AB, AO), AB);
        if (dir.lenSq() < 1e-18) dir = anyOrthogonal(AB);
    } else {
        s = {A};
        dir = AO;
    }
    return false;
}

bool handleTriangle3D(std::vector<Vec3>& s, Vec3& dir) {
    // s = {C, B, A} where A is newest
    const Vec3 C = s[0];
    const Vec3 B = s[1];
    const Vec3 A = s[2];
    Vec3 AB = B - A;
    Vec3 AC = C - A;
    Vec3 AO = -A;
    Vec3 ABC = cross3(AB, AC);

    if (sameDir(cross3(ABC, AC), AO)) {
        if (sameDir(AC, AO)) {
            s = {C, A};
            dir = cross3(cross3(AC, AO), AC);
            if (dir.lenSq() < 1e-18) dir = anyOrthogonal(AC);
        } else {
            s = {B, A};
            return handleLine3D(s, dir);
        }
    } else if (sameDir(cross3(AB, ABC), AO)) {
        s = {B, A};
        return handleLine3D(s, dir);
    } else {
        if (sameDir(ABC, AO)) {
            dir = ABC;
        } else {
            s = {B, C, A}; // Flip winding so ABC faces origin
            dir = -ABC;
        }
    }
    return false;
}

bool handleTetrahedron3D(std::vector<Vec3>& s, Vec3& dir) {
    // s = {D, C, B, A} where A is newest
    const Vec3 D = s[0];
    const Vec3 C = s[1];
    const Vec3 B = s[2];
    const Vec3 A = s[3];

    Vec3 AB = B - A;
    Vec3 AC = C - A;
    Vec3 AD = D - A;
    Vec3 AO = -A;

    Vec3 ABC = cross3(AB, AC);
    if (ABC.dot(AD) > 0.0) ABC = -ABC; // Ensure outward normal (away from D)
    Vec3 ACD = cross3(AC, AD);
    if (ACD.dot(AB) > 0.0) ACD = -ACD; // Away from B
    Vec3 ADB = cross3(AD, AB);
    if (ADB.dot(AC) > 0.0) ADB = -ADB; // Away from C

    if (sameDir(ABC, AO)) {
        s = {C, B, A};
        return handleTriangle3D(s, dir);
    }
    if (sameDir(ACD, AO)) {
        s = {D, C, A};
        return handleTriangle3D(s, dir);
    }
    if (sameDir(ADB, AO)) {
        s = {B, D, A};
        return handleTriangle3D(s, dir);
    }
    return true; // Origin enclosed inside tetrahedron
}

bool handleSimplex3D(std::vector<Vec3>& s, Vec3& dir) {
    if (s.size() == 2) return handleLine3D(s, dir);
    if (s.size() == 3) return handleTriangle3D(s, dir);
    return handleTetrahedron3D(s, dir);
}

struct EPAFace {
    int a, b, c;
    Vec3 normal;
    double dist;
};

EPAFace makeFace(const std::vector<Vec3>& verts, int a, int b, int c, const Vec3& interiorPt) {
    Vec3 n = cross3(verts[b] - verts[a], verts[c] - verts[a]);
    double len = n.len();
    if (len > 1e-12) {
        n = n / len;
    } else {
        n = {0.0, 1.0, 0.0};
    }
    if (n.dot(verts[a] - interiorPt) < 0.0) {
        std::swap(b, c);
        n = -n;
    }
    double d = n.dot(verts[a]);
    return {a, b, c, n, d};
}

// Fallback when EPA cannot finish: GJK has already proven intersection.
CollisionResult3D degenerateOverlap(const ConvexShape3D& A, const ConvexShape3D& B) {
    CollisionResult3D res;
    res.colliding = true;
    Vec3 n = B.center() - A.center();
    const double l = n.len();
    n = (l > 1e-12) ? n / l : Vec3{1.0, 0.0, 0.0};
    res.normal = n;
    const double depth = minkowskiSupport3D(A, B, n).dot(n);
    res.depth = (std::isfinite(depth) && depth > 0.0) ? depth : 1e-9;
    return res;
}

CollisionResult3D bestFaceResult(const std::vector<EPAFace>& faces,
                                 const ConvexShape3D& A, const ConvexShape3D& B) {
    int bestIdx = -1;
    double bestDist = std::numeric_limits<double>::infinity();
    int bestNonNeg = -1;
    double bestNonNegDist = std::numeric_limits<double>::infinity();
    for (int i = 0; i < static_cast<int>(faces.size()); ++i) {
        const double d = faces[i].dist;
        if (!std::isfinite(d)) continue;
        if (d < bestDist) { bestDist = d; bestIdx = i; }
        if (d >= -1e-9 && d < bestNonNegDist) { bestNonNegDist = d; bestNonNeg = i; }
    }
    const int use = (bestNonNeg >= 0) ? bestNonNeg : bestIdx;
    if (use < 0) return degenerateOverlap(A, B);

    CollisionResult3D res;
    res.colliding = true;
    Vec3 n = faces[use].normal;
    const double nl = n.len();
    if (nl > 1e-12 && std::isfinite(nl)) {
        n = n / nl;
    } else {
        n = B.center() - A.center();
        const double cl = n.len();
        n = (cl > 1e-12) ? n / cl : Vec3{1.0, 0.0, 0.0};
    }
    res.normal = n;
    double depth = faces[use].dist;

    // The closest polytope face is only a lower bound. On smooth shapes the
    // iteration cap can leave that bound loose and the face normal tilted.
    // Penetration depth is min over unit directions of h(u) = support(u)·u
    // (origin inside the Minkowski difference). Descend h from the face normal.
    Vec3 u = n;
    double h = minkowskiSupport3D(A, B, u).dot(u);
    if (std::isfinite(h)) {
        const double steps[7] = {0.5, 0.25, 0.1, 0.02, 0.005, 0.001, 0.0002};
        for (int it = 0; it < 200; ++it) {
            Vec3 w = minkowskiSupport3D(A, B, u);
            const double wu = w.dot(u);
            Vec3 g = w - u * wu;
            const double gl = g.len();
            if (!(gl > 1e-12)) break;
            bool improved = false;
            for (double alpha : steps) {
                Vec3 cand = u - g * alpha;
                const double cl = cand.len();
                if (!(cl > 1e-12)) continue;
                cand = cand / cl;
                const double hc = minkowskiSupport3D(A, B, cand).dot(cand);
                if (std::isfinite(hc) && hc < h - 1e-15) {
                    u = cand;
                    h = hc;
                    improved = true;
                    break;
                }
            }
            if (!improved) break;
        }
    }

    if (std::isfinite(h) && h > 0.0) {
        depth = h;
        n = u;
        res.normal = n;
    } else if (!std::isfinite(depth) || depth <= 0.0) {
        depth = minkowskiSupport3D(A, B, n).dot(n);
    }
    if (!std::isfinite(depth) || depth <= 0.0) depth = 1e-9;
    res.depth = depth;
    return res;
}

} // namespace

bool gjkIntersect3D(const ConvexShape3D& A, const ConvexShape3D& B,
                    std::vector<Vec3>* simplexOut) {
    Vec3 dir = B.center() - A.center();
    if (dir.lenSq() < 1e-12) dir = {1.0, 0.0, 0.0};

    std::vector<Vec3> simplex;
    simplex.reserve(4);

    Vec3 p = minkowskiSupport3D(A, B, dir);
    simplex.push_back(p);
    dir = -p;

    if (dir.lenSq() < 1e-18) {
        if (simplexOut) *simplexOut = simplex;
        return true;
    }

    for (int iter = 0; iter < 64; ++iter) {
        if (dir.lenSq() < 1e-18) {
            if (simplexOut) *simplexOut = simplex;
            return true;
        }
        Vec3 a = minkowskiSupport3D(A, B, dir);
        if (a.dot(dir) < 0.0) {
            return false;
        }
        simplex.push_back(a);
        if (handleSimplex3D(simplex, dir)) {
            if (simplexOut) *simplexOut = simplex;
            return true;
        }
    }
    return false;
}

CollisionResult3D gjkEpaCollide3D(const ConvexShape3D& A, const ConvexShape3D& B) {
    CollisionResult3D res;
    std::vector<Vec3> verts;
    if (!gjkIntersect3D(A, B, &verts)) {
        return res;
    }

    // Expand to a non-degenerate 4-vertex tetrahedron if GJK terminated early.
    const Vec3 fallbackDirs[6] = {
        {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}
    };
    int fb = 0;
    while (verts.size() < 4 && fb < 6) {
        Vec3 cand = minkowskiSupport3D(A, B, fallbackDirs[fb++]);
        bool dup = false;
        for (const auto& v : verts) {
            if ((v - cand).lenSq() < 1e-10) { dup = true; break; }
        }
        if (!dup) verts.push_back(cand);
    }
    if (verts.size() < 4) {
        // GJK already proved intersection, but the Minkowski difference is
        // degenerate (fewer than 4 affinely independent support points), so EPA
        // cannot build a polytope. Still report the overlap.
        return degenerateOverlap(A, B);
    }

    Vec3 interior = (verts[0] + verts[1] + verts[2] + verts[3]) * 0.25;
    std::vector<EPAFace> faces;
    faces.reserve(128);
    faces.push_back(makeFace(verts, 0, 1, 2, interior));
    faces.push_back(makeFace(verts, 0, 3, 1, interior));
    faces.push_back(makeFace(verts, 0, 2, 3, interior));
    faces.push_back(makeFace(verts, 1, 3, 2, interior));

    for (int iter = 0; iter < 64; ++iter) {
        int bestIdx = -1;
        double minDist = std::numeric_limits<double>::infinity();
        for (int i = 0; i < static_cast<int>(faces.size()); ++i) {
            if (faces[i].dist < minDist) {
                minDist = faces[i].dist;
                bestIdx = i;
            }
        }
        if (bestIdx < 0) break;

        Vec3 bestNormal = faces[bestIdx].normal;
        Vec3 sup = minkowskiSupport3D(A, B, bestNormal);
        double sDist = sup.dot(bestNormal);

        if (sDist - minDist < 1e-6) {
            res.colliding = true;
            res.depth = std::max(0.0, minDist);
            res.normal = bestNormal;
            return res;
        }

        // A support point that is already a polytope vertex cannot expand the
        // hull (curved shapes repeat vertices once the face is nearly tangent).
        bool duplicate = false;
        for (const auto& v : verts) {
            if ((v - sup).lenSq() < 1e-14) { duplicate = true; break; }
        }
        if (duplicate) {
            return bestFaceResult(faces, A, B);
        }

        int newIdx = static_cast<int>(verts.size());
        verts.push_back(sup);

        // Identify visible faces and extract horizon edge loop
        std::vector<std::pair<int, int>> uniqueEdges;
        auto addEdge = [&](int u, int v) {
            for (auto it = uniqueEdges.begin(); it != uniqueEdges.end(); ++it) {
                if (it->first == v && it->second == u) {
                    uniqueEdges.erase(it);
                    return;
                }
            }
            uniqueEdges.emplace_back(u, v);
        };

        std::vector<EPAFace> kept;
        kept.reserve(faces.size() + 8);
        for (const auto& f : faces) {
            if (f.normal.dot(sup - verts[f.a]) > 1e-9) {
                addEdge(f.a, f.b);
                addEdge(f.b, f.c);
                addEdge(f.c, f.a);
            } else {
                kept.push_back(f);
            }
        }
        if (uniqueEdges.empty()) {
            res.colliding = true;
            res.depth = std::max(0.0, minDist);
            res.normal = bestNormal;
            return res;
        }

        for (const auto& e : uniqueEdges) {
            kept.push_back(makeFace(verts, e.first, e.second, newIdx, interior));
        }
        faces = std::move(kept);
    }

    // Iteration cap reached (typical for smooth shapes: the polytope keeps
    // growing while sDist - minDist stays above the absolute tolerance).
    // GJK proved the shapes intersect, so return the closest polytope face
    // instead of falsely reporting separation.
    return bestFaceResult(faces, A, B);
}


// ============================================================================
// 3D GJK Minimum Distance (Voronoi Region Simplex Projection)
// ============================================================================
namespace {

struct GjkVert {
    Vec3 v;  // sA - sB
    Vec3 sA;
    Vec3 sB;
};

// Closest point on triangle ABC to origin; returns barycentric weights (u,v,w)
void closestPointTriangleToOrigin(const Vec3& a, const Vec3& b, const Vec3& c,
                                  double& outU, double& outV, double& outW) {
    Vec3 ab = b - a;
    Vec3 ac = c - a;
    Vec3 ap = -a;
    double d1 = ab.dot(ap);
    double d2 = ac.dot(ap);
    if (d1 <= 0.0 && d2 <= 0.0) { outU = 1.0; outV = 0.0; outW = 0.0; return; }

    Vec3 bp = -b;
    double d3 = ab.dot(bp);
    double d4 = ac.dot(bp);
    if (d3 >= 0.0 && d4 <= d3) { outU = 0.0; outV = 1.0; outW = 0.0; return; }

    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double v = d1 / (d1 - d3);
        outU = 1.0 - v; outV = v; outW = 0.0; return;
    }

    Vec3 cp = -c;
    double d5 = ab.dot(cp);
    double d6 = ac.dot(cp);
    if (d6 >= 0.0 && d5 <= d6) { outU = 0.0; outV = 0.0; outW = 1.0; return; }

    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double w = d2 / (d2 - d6);
        outU = 1.0 - w; outV = 0.0; outW = w; return;
    }

    double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        outU = 0.0; outV = 1.0 - w; outW = w; return;
    }

    double denom = 1.0 / (va + vb + vc);
    outV = vb * denom;
    outW = vc * denom;
    outU = 1.0 - outV - outW;
}

bool pointOutsidePlane(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) {
    Vec3 n = cross3(b - a, c - a);
    double signP = (p - a).dot(n);
    double signD = (d - a).dot(n);
    return signP * signD < 0.0;
}

Vec3 reduceSimplexClosestToOrigin(std::vector<GjkVert>& s, Vec3& outA, Vec3& outB) {
    if (s.size() == 1) {
        outA = s[0].sA;
        outB = s[0].sB;
        return s[0].v;
    }
    if (s.size() == 2) {
        Vec3 ab = s[1].v - s[0].v;
        double lenSq = ab.lenSq();
        double t = (lenSq > 1e-18) ? clampVal((-s[0].v).dot(ab) / lenSq, 0.0, 1.0) : 0.0;
        outA = s[0].sA * (1.0 - t) + s[1].sA * t;
        outB = s[0].sB * (1.0 - t) + s[1].sB * t;
        Vec3 cp = s[0].v * (1.0 - t) + s[1].v * t;
        if (t <= 1e-12) { s = {s[0]}; }
        else if (t >= 1.0 - 1e-12) { s = {s[1]}; }
        return cp;
    }
    if (s.size() == 3) {
        double u, v, w;
        closestPointTriangleToOrigin(s[0].v, s[1].v, s[2].v, u, v, w);
        outA = s[0].sA * u + s[1].sA * v + s[2].sA * w;
        outB = s[0].sB * u + s[1].sB * v + s[2].sB * w;
        Vec3 cp = s[0].v * u + s[1].v * v + s[2].v * w;
        std::vector<GjkVert> next;
        if (u > 1e-12) next.push_back(s[0]);
        if (v > 1e-12) next.push_back(s[1]);
        if (w > 1e-12) next.push_back(s[2]);
        if (!next.empty()) s = std::move(next);
        return cp;
    }

    // 4-vertex tetrahedron: check if origin is inside
    const Vec3 zero{0.0, 0.0, 0.0};
    const int faces[4][4] = {
        {0, 1, 2, 3},
        {0, 2, 3, 1},
        {0, 3, 1, 2},
        {1, 2, 3, 0}
    };
    bool outsideAny = false;
    double bestDistSq = std::numeric_limits<double>::infinity();
    Vec3 bestP{0.0, 0.0, 0.0}, bestA{0.0, 0.0, 0.0}, bestB{0.0, 0.0, 0.0};
    std::vector<GjkVert> bestSimplex;

    for (int f = 0; f < 4; ++f) {
        int i0 = faces[f][0], i1 = faces[f][1], i2 = faces[f][2], iOpp = faces[f][3];
        if (pointOutsidePlane(zero, s[i0].v, s[i1].v, s[i2].v, s[iOpp].v)) {
            outsideAny = true;
            double u, v, w;
            closestPointTriangleToOrigin(s[i0].v, s[i1].v, s[i2].v, u, v, w);
            Vec3 cp = s[i0].v * u + s[i1].v * v + s[i2].v * w;
            double dSq = cp.lenSq();
            if (dSq < bestDistSq) {
                bestDistSq = dSq;
                bestP = cp;
                bestA = s[i0].sA * u + s[i1].sA * v + s[i2].sA * w;
                bestB = s[i0].sB * u + s[i1].sB * v + s[i2].sB * w;
                bestSimplex.clear();
                if (u > 1e-12) bestSimplex.push_back(s[i0]);
                if (v > 1e-12) bestSimplex.push_back(s[i1]);
                if (w > 1e-12) bestSimplex.push_back(s[i2]);
            }
        }
    }

    if (!outsideAny) {
        outA = s[0].sA;
        outB = s[0].sB;
        return zero;
    }

    if (!bestSimplex.empty()) s = std::move(bestSimplex);
    outA = bestA;
    outB = bestB;
    return bestP;
}

} // namespace

double gjkDistance3D(const ConvexShape3D& A, const ConvexShape3D& B,
                     Vec3* closestA, Vec3* closestB, Vec3* sepNormalAB) {
    Vec3 dir = A.center() - B.center();
    if (dir.lenSq() < 1e-12) dir = {1.0, 0.0, 0.0};

    auto sample = [&](const Vec3& d) -> GjkVert {
        Vec3 sA = A.support(d);
        Vec3 sB = B.support(-d);
        return {sA - sB, sA, sB};
    };

    std::vector<GjkVert> simplex;
    simplex.reserve(4);
    simplex.push_back(sample(dir));

    Vec3 cA = simplex[0].sA;
    Vec3 cB = simplex[0].sB;
    Vec3 closest = simplex[0].v;

    for (int iter = 0; iter < 64; ++iter) {
        closest = reduceSimplexClosestToOrigin(simplex, cA, cB);
        double dSq = closest.lenSq();
        if (dSq < 1e-14) {
            if (closestA) *closestA = cA;
            if (closestB) *closestB = cB;
            if (sepNormalAB) *sepNormalAB = {0.0, 1.0, 0.0};
            return 0.0;
        }

        Vec3 searchDir = -closest;
        GjkVert next = sample(searchDir);
        double progress = (next.v - closest).dot(searchDir);
        if (progress <= 1e-10 * std::sqrt(dSq)) {
            break;
        }

        bool duplicate = false;
        for (const auto& sv : simplex) {
            if ((sv.v - next.v).lenSq() < 1e-14) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) break;

        simplex.push_back(next);
    }

    double dist = closest.len();
    if (closestA) *closestA = cA;
    if (closestB) *closestB = cB;
    if (sepNormalAB) {
        // closest = cA - cB, so normal from A to B is (cB - cA) / dist = -closest / dist
        *sepNormalAB = (dist > 1e-12) ? (-closest / dist) : Vec3{0.0, 1.0, 0.0};
    }
    return dist;
}

// ============================================================================
// 3D Continuous Collision Detection (Conservative Advancement TOI)
// ============================================================================
CCDResult3D ccdConservativeAdvancement3D(const OBB3D& A, const Motion3D& motA,
                                         const OBB3D& B, const Motion3D& motB,
                                         double dt, double tol, int maxIter) {
    CCDResult3D res;
    if (dt <= 0.0) return res;

    const double rMaxA = A.halfExtents.len();
    const double rMaxB = B.halfExtents.len();
    const double wMaxA = motA.omega.len();
    const double wMaxB = motB.omega.len();

    double t = 0.0;
    for (int iter = 0; iter < maxIter; ++iter) {
        res.iterations = iter + 1;
        OBB3D At(A.pos + motA.vel * (t * dt), A.halfExtents, A.rot.integrateOmega(motA.omega, t * dt));
        OBB3D Bt(B.pos + motB.vel * (t * dt), B.halfExtents, B.rot.integrateOmega(motB.omega, t * dt));

        Vec3 pA, pB, nAB;
        double d = gjkDistance3D(At, Bt, &pA, &pB, &nAB);

        if (d <= tol) {
            res.hit = true;
            res.toi = clampVal(t, 0.0, 1.0);
            res.normal = nAB;
            res.hitPoint = (pA + pB) * 0.5;
            return res;
        }

        // Upper bound on closing speed along separating axis nAB (pointing A -> B)
        double vRelProj = (motA.vel - motB.vel).dot(nAB);
        double maxClosingSpeed = vRelProj + wMaxA * rMaxA + wMaxB * rMaxB;
        if (maxClosingSpeed <= 1e-9) {
            res.hit = false;
            res.toi = 1.0;
            return res;
        }

        double stepT = (d - 0.5 * tol) / (maxClosingSpeed * dt);
        if (stepT < 1e-6) stepT = 1e-6;
        t += stepT;
        if (t > 1.0) {
            res.hit = false;
            res.toi = 1.0;
            return res;
        }
    }

    return res;
}

// ============================================================================
// 3D Box-Box Multi-Point Contact Manifold (SAT + Sutherland-Hodgman Clipping)
// ============================================================================
namespace {

std::vector<Vec3> clipPolygonAgainstPlane(const std::vector<Vec3>& poly,
                                          const Vec3& planeNormal,
                                          double planeOffset) {
    // Keep points with dot(p, planeNormal) <= planeOffset
    std::vector<Vec3> out;
    if (poly.empty()) return out;
    out.reserve(poly.size() + 2);

    const size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const Vec3& a = poly[i];
        const Vec3& b = poly[(i + 1) % n];
        double da = a.dot(planeNormal) - planeOffset;
        double db = b.dot(planeNormal) - planeOffset;
        bool inA = (da <= 1e-9);
        bool inB = (db <= 1e-9);

        if (inA && inB) {
            out.push_back(b);
        } else if (inA && !inB) {
            double t = da / (da - db);
            out.push_back(a + (b - a) * clampVal(t, 0.0, 1.0));
        } else if (!inA && inB) {
            double t = da / (da - db);
            out.push_back(a + (b - a) * clampVal(t, 0.0, 1.0));
            out.push_back(b);
        }
    }
    return out;
}

void reduceManifoldTo4(std::vector<ContactPoint3D>& pts, const Vec3& normal) {
    if (pts.size() <= 4) return;

    // 1. Deepest point
    int idx0 = 0;
    for (int i = 1; i < static_cast<int>(pts.size()); ++i) {
        if (pts[i].depth > pts[idx0].depth) idx0 = i;
    }

    // 2. Farthest from idx0
    int idx1 = idx0;
    double maxDistSq = -1.0;
    for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
        double d2 = (pts[i].posB - pts[idx0].posB).lenSq();
        if (d2 > maxDistSq) { maxDistSq = d2; idx1 = i; }
    }

    // 3. Maximize triangle area (idx0, idx1, idx2)
    int idx2 = idx0;
    double maxArea = -1.0;
    for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
        Vec3 c = cross3(pts[idx1].posB - pts[idx0].posB, pts[i].posB - pts[idx0].posB);
        double a = std::abs(c.dot(normal));
        if (a > maxArea) { maxArea = a; idx2 = i; }
    }

    // 4. Maximize quad area by checking opposite side of each triangle edge
    int idx3 = idx0;
    double maxQuad = -1.0;
    for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
        if (i == idx0 || i == idx1 || i == idx2) continue;
        double a0 = std::abs(cross3(pts[idx1].posB - pts[idx0].posB, pts[i].posB - pts[idx0].posB).dot(normal));
        double a1 = std::abs(cross3(pts[idx2].posB - pts[idx1].posB, pts[i].posB - pts[idx1].posB).dot(normal));
        double a2 = std::abs(cross3(pts[idx0].posB - pts[idx2].posB, pts[i].posB - pts[idx2].posB).dot(normal));
        double score = std::max({a0, a1, a2});
        if (score > maxQuad) { maxQuad = score; idx3 = i; }
    }

    std::vector<ContactPoint3D> reduced;
    int chosen[4] = {idx0, idx1, idx2, idx3};
    for (int k = 0; k < 4; ++k) {
        bool dup = false;
        for (int j = 0; j < k; ++j) if (chosen[j] == chosen[k]) dup = true;
        if (!dup) reduced.push_back(pts[chosen[k]]);
    }
    pts = std::move(reduced);
}

double projectOBB(const Vec3 axes[3], const Vec3& halfExt, const Vec3& axis) {
    return halfExt.x * std::abs(axes[0].dot(axis)) +
           halfExt.y * std::abs(axes[1].dot(axis)) +
           halfExt.z * std::abs(axes[2].dot(axis));
}

} // namespace

ContactManifold3D collideBoxBoxManifold3D(const OBB3D& A, const OBB3D& B) {
    ContactManifold3D manifold;
    Mat3 RA = A.rot.toMat3();
    Mat3 RB = B.rot.toMat3();
    Vec3 axA[3] = {RA.col(0), RA.col(1), RA.col(2)};
    Vec3 axB[3] = {RB.col(0), RB.col(1), RB.col(2)};
    Vec3 d = B.pos - A.pos;

    double bestPen = std::numeric_limits<double>::infinity();
    int bestAxisIdx = -1; // 0..2: face A, 3..5: face B, 6..14: edge-edge
    Vec3 bestNormal{0.0, 1.0, 0.0};

    auto testAxis = [&](Vec3 axis, int idx, double bias) -> bool {
        double lenSq = axis.lenSq();
        if (lenSq < 1e-10) return true; // Parallel edges: skip
        axis = axis / std::sqrt(lenSq);
        double rA = projectOBB(axA, A.halfExtents, axis);
        double rB = projectOBB(axB, B.halfExtents, axis);
        double dist = std::abs(d.dot(axis));
        double pen = (rA + rB) - dist;
        if (pen < 0.0) return false; // Separating axis found
        if (pen * bias < bestPen) {
            bestPen = pen * bias;
            bestAxisIdx = idx;
            bestNormal = (d.dot(axis) >= 0.0) ? axis : -axis;
        }
        return true;
    };

    // 3 face axes of A
    for (int i = 0; i < 3; ++i) {
        if (!testAxis(axA[i], i, 1.0)) return manifold;
    }
    // 3 face axes of B
    for (int i = 0; i < 3; ++i) {
        if (!testAxis(axB[i], 3 + i, 1.0)) return manifold;
    }
    // 9 edge-edge cross axes (slight bias > 1.0 prefers face contacts when nearly equal)
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (!testAxis(cross3(axA[i], axB[j]), 6 + i * 3 + j, 1.05)) return manifold;
        }
    }

    if (bestAxisIdx < 0) return manifold;
    manifold.normal = bestNormal;

    // Edge-edge fallback (single contact point along bestNormal)
    if (bestAxisIdx >= 6) {
        double truePen = projectOBB(axA, A.halfExtents, bestNormal) +
                         projectOBB(axB, B.halfExtents, bestNormal) -
                         std::abs(d.dot(bestNormal));
        Vec3 sA = A.support(bestNormal);
        Vec3 sB = B.support(-bestNormal);
        ContactPoint3D cp;
        cp.posA = sA;
        cp.posB = sB;
        cp.depth = std::max(0.0, truePen);
        cp.featureId = bestAxisIdx;
        manifold.points.push_back(cp);
        return manifold;
    }

    // Face-face contact: Sutherland-Hodgman clipping
    bool refIsA = (bestAxisIdx < 3);
    const OBB3D& refBox = refIsA ? A : B;
    const OBB3D& incBox = refIsA ? B : A;
    const Vec3* refAxes = refIsA ? axA : axB;
    const Vec3* incAxes = refIsA ? axB : axA;
    int refAxis = refIsA ? bestAxisIdx : (bestAxisIdx - 3);

    // Outward normal of reference face pointing toward incident box
    Vec3 refNormal = refIsA ? bestNormal : -bestNormal;
    double refHalf[3] = {refBox.halfExtents.x, refBox.halfExtents.y, refBox.halfExtents.z};
    double incHalf[3] = {incBox.halfExtents.x, incBox.halfExtents.y, incBox.halfExtents.z};

    // Find incident face whose outward normal is most anti-parallel to refNormal
    int incAxis = 0;
    double minDot = std::numeric_limits<double>::infinity();
    Vec3 incFaceNormal{0.0, 1.0, 0.0};
    for (int i = 0; i < 3; ++i) {
        double dp = incAxes[i].dot(refNormal);
        if (dp < minDot) { minDot = dp; incAxis = i; incFaceNormal = incAxes[i]; }
        if (-dp < minDot) { minDot = -dp; incAxis = i; incFaceNormal = -incAxes[i]; }
    }

    int iu = (incAxis + 1) % 3;
    int iv = (incAxis + 2) % 3;
    Vec3 incCenter = incBox.pos + incFaceNormal * incHalf[incAxis];
    Vec3 incU = incAxes[iu] * incHalf[iu];
    Vec3 incV = incAxes[iv] * incHalf[iv];

    std::vector<Vec3> poly = {
        incCenter - incU - incV,
        incCenter + incU - incV,
        incCenter + incU + incV,
        incCenter - incU + incV
    };

    // Clip incident face polygon against the 4 side planes of the reference face
    int ru = (refAxis + 1) % 3;
    int rv = (refAxis + 2) % 3;
    Vec3 refCenter = refBox.pos + refNormal * refHalf[refAxis];

    poly = clipPolygonAgainstPlane(poly,  refAxes[ru],  refCenter.dot(refAxes[ru]) + refHalf[ru]);
    poly = clipPolygonAgainstPlane(poly, -refAxes[ru], -refCenter.dot(refAxes[ru]) + refHalf[ru]);
    poly = clipPolygonAgainstPlane(poly,  refAxes[rv],  refCenter.dot(refAxes[rv]) + refHalf[rv]);
    poly = clipPolygonAgainstPlane(poly, -refAxes[rv], -refCenter.dot(refAxes[rv]) + refHalf[rv]);

    double refPlaneOffset = refCenter.dot(refNormal);
    for (size_t i = 0; i < poly.size(); ++i) {
        double pen = refPlaneOffset - poly[i].dot(refNormal);
        if (pen >= -1e-4) {
            double depth = std::max(0.0, pen);
            ContactPoint3D cp;
            if (refIsA) {
                cp.posB = poly[i];
                cp.posA = poly[i] + refNormal * depth;
            } else {
                cp.posA = poly[i];
                cp.posB = poly[i] + refNormal * depth;
            }
            cp.depth = depth;
            cp.featureId = static_cast<int>(i);
            manifold.points.push_back(cp);
        }
    }

    reduceManifoldTo4(manifold.points, bestNormal);
    return manifold;
}

} // namespace mphys
