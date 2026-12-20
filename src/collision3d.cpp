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
    if (verts.size() < 4) return res;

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

    return res;
}

} // namespace mphys
