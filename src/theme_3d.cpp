#include "mphys/theme_3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mphys {

namespace {

constexpr double kMargin = 0.01;
constexpr int kWallCount = 6;

bool finite3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool finiteQ(const Quat& q) {
    return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
}

double comp(const Vec3& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
void setComp(Vec3& v, int i, double x) { if (i == 0) v.x = x; else if (i == 1) v.y = x; else v.z = x; }

uint64_t mixKey(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

uint64_t qbin(double v) {
    return static_cast<uint64_t>(static_cast<int64_t>(std::llround(v * 20.0)) + 1024) & 0x7FF;
}

void tangentBasis(const Vec3& n, Vec3& t1, Vec3& t2) {
    const Vec3 ref = (std::abs(n.x) < 0.8) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 0.0, 1.0};
    t1 = cross3(n, ref).normalized();
    t2 = cross3(n, t1).normalized();
}

// ---------------------------------------------------------------------------
// Shape proxy: unified access to box / sphere / capsule geometry.
// ---------------------------------------------------------------------------
struct Proxy {
    ThemeShape3D shape = ThemeShape3D::Box;
    Vec3 pos;
    Quat rot = Quat::identity();
    Vec3 h{0.5, 0.5, 0.5};
    double radius = 0.0;
    double halfHeight = 0.0;

    Vec3 axis() const { return rot.rotate(Vec3{0.0, 1.0, 0.0}); }
    Vec3 segA() const { return pos - axis() * halfHeight; }
    Vec3 segB() const { return pos + axis() * halfHeight; }

    double boundRadius() const {
        if (shape == ThemeShape3D::Sphere) return radius;
        if (shape == ThemeShape3D::Capsule) return radius + halfHeight;
        return h.len();
    }
};

struct RawContact {
    Vec3 n{0.0, 1.0, 0.0}; // from B to A
    Vec3 pA;               // world point on A
    Vec3 pB;               // world point on B
    double sep = 0.0;
    uint32_t feature = 0;
};

// Fixed polygon buffer for face clipping.
struct Poly {
    Vec3 v[16];
    int n = 0;
};

void clipPoly(const Poly& in, const Vec3& pn, double off, Poly& out) {
    out.n = 0;
    if (in.n == 0) return;
    for (int i = 0; i < in.n; ++i) {
        const Vec3& a = in.v[i];
        const Vec3& b = in.v[(i + 1) % in.n];
        const double da = a.dot(pn) - off;
        const double db = b.dot(pn) - off;
        if (da <= 0.0 && out.n < 16) out.v[out.n++] = a;
        if (((da <= 0.0 && db > 0.0) || (da > 0.0 && db <= 0.0)) && out.n < 16) {
            const double t = da / (da - db);
            out.v[out.n++] = a + (b - a) * t;
        }
    }
}

// Box-box manifold via SAT + face clipping (same construction as rigid3d collideOBB3D).
int collideBoxBox(const Proxy& A, const Proxy& B, RawContact* out, int maxOut) {
    const Mat3 RA = A.rot.toMat3();
    const Mat3 RB = B.rot.toMat3();
    const Vec3 aAxes[3] = {RA.col(0), RA.col(1), RA.col(2)};
    const Vec3 bAxes[3] = {RB.col(0), RB.col(1), RB.col(2)};
    const double hA[3] = {A.h.x, A.h.y, A.h.z};
    const double hB[3] = {B.h.x, B.h.y, B.h.z};
    const Vec3 dp = B.pos - A.pos;

    auto projectExtent = [](const Vec3 axes[3], const double h[3], const Vec3& axis) {
        return std::abs(axes[0].dot(axis)) * h[0] + std::abs(axes[1].dot(axis)) * h[1] +
               std::abs(axes[2].dot(axis)) * h[2];
    };

    double bestSep = -std::numeric_limits<double>::infinity();
    int bestAxisIdx = -1;
    Vec3 bestNormal{0.0, 1.0, 0.0};

    for (int i = 0; i < 3; ++i) {
        Vec3 ax = aAxes[i];
        double dist = dp.dot(ax);
        if (dist < 0.0) { ax = -ax; dist = -dist; }
        const double sep = dist - (hA[i] + projectExtent(bAxes, hB, ax));
        if (sep > kMargin) return 0;
        if (sep > bestSep) { bestSep = sep; bestAxisIdx = i; bestNormal = ax; }
    }
    for (int i = 0; i < 3; ++i) {
        Vec3 ax = bAxes[i];
        double dist = dp.dot(ax);
        if (dist < 0.0) { ax = -ax; dist = -dist; }
        const double sep = dist - (hB[i] + projectExtent(aAxes, hA, ax));
        if (sep > kMargin) return 0;
        if (sep > bestSep + 1e-4) { bestSep = sep; bestAxisIdx = 3 + i; bestNormal = ax; }
    }
    if (bestAxisIdx < 0) return 0;

    const bool refIsA = bestAxisIdx < 3;
    const int refFaceAxis = refIsA ? bestAxisIdx : bestAxisIdx - 3;
    const Proxy& refB = refIsA ? A : B;
    const Proxy& incB = refIsA ? B : A;
    const Vec3* refAxes = refIsA ? aAxes : bAxes;
    const Vec3* incAxes = refIsA ? bAxes : aAxes;
    const double* refH = refIsA ? hA : hB;
    const double* incH = refIsA ? hB : hA;

    const Vec3 refN = refIsA ? bestNormal : -bestNormal;
    const double refPlaneOff = (refB.pos + refN * refH[refFaceAxis]).dot(refN);

    int incFaceAxis = 0;
    double minDot = std::numeric_limits<double>::infinity();
    double incSign = 1.0;
    for (int i = 0; i < 3; ++i) {
        const double d = incAxes[i].dot(refN);
        if (d < minDot) { minDot = d; incFaceAxis = i; incSign = 1.0; }
        if (-d < minDot) { minDot = -d; incFaceAxis = i; incSign = -1.0; }
    }
    const int incU = (incFaceAxis + 1) % 3;
    const int incV = (incFaceAxis + 2) % 3;
    const Vec3 incCenter = incB.pos + incAxes[incFaceAxis] * (incSign * incH[incFaceAxis]);
    const Vec3 uVec = incAxes[incU] * incH[incU];
    const Vec3 vVec = incAxes[incV] * incH[incV];

    Poly p0, p1;
    p0.n = 4;
    p0.v[0] = incCenter - uVec - vVec;
    p0.v[1] = incCenter + uVec - vVec;
    p0.v[2] = incCenter + uVec + vVec;
    p0.v[3] = incCenter - uVec + vVec;

    const int refU = (refFaceAxis + 1) % 3;
    const int refV = (refFaceAxis + 2) % 3;
    clipPoly(p0,  refAxes[refU],  refB.pos.dot(refAxes[refU]) + refH[refU], p1);
    clipPoly(p1, -refAxes[refU], -refB.pos.dot(refAxes[refU]) + refH[refU], p0);
    clipPoly(p0,  refAxes[refV],  refB.pos.dot(refAxes[refV]) + refH[refV], p1);
    clipPoly(p1, -refAxes[refV], -refB.pos.dot(refAxes[refV]) + refH[refV], p0);

    struct Cand { Vec3 p; double sep; };
    Cand cands[16];
    int nc = 0;
    for (int i = 0; i < p0.n; ++i) {
        const double s = p0.v[i].dot(refN) - refPlaneOff;
        if (s <= kMargin) cands[nc++] = {p0.v[i], s};
    }
    // Keep up to 4 deepest (insertion sort, tiny n).
    for (int i = 1; i < nc; ++i) {
        Cand c = cands[i];
        int j = i - 1;
        while (j >= 0 && cands[j].sep > c.sep) { cands[j + 1] = cands[j]; --j; }
        cands[j + 1] = c;
    }
    if (nc > 4) nc = 4;

    const Vec3 cn = -bestNormal; // from B to A
    int count = 0;
    for (int k = 0; k < nc && count < maxOut; ++k) {
        RawContact c;
        c.n = cn;
        if (refIsA) {
            c.pA = cands[k].p - refN * cands[k].sep;
            c.pB = cands[k].p;
        } else {
            c.pA = cands[k].p;
            c.pB = cands[k].p - refN * cands[k].sep;
        }
        c.sep = cands[k].sep;
        c.feature = static_cast<uint32_t>(k);
        out[count++] = c;
    }
    return count;
}

// Closest point on box B to point p. Returns squared distance; 'inside' set if p is inside B.
Vec3 closestPointOnBox(const Proxy& B, const Vec3& p, bool& inside, Vec3& localOut) {
    Vec3 l = B.rot.conjugate().rotate(p - B.pos);
    inside = std::abs(l.x) <= B.h.x && std::abs(l.y) <= B.h.y && std::abs(l.z) <= B.h.z;
    Vec3 c{clampVal(l.x, -B.h.x, B.h.x), clampVal(l.y, -B.h.y, B.h.y), clampVal(l.z, -B.h.z, B.h.z)};
    localOut = l;
    return B.pos + B.rot.rotate(c);
}

// Sphere (centre c, radius r) vs box. Normal points from box to sphere.
bool collideSphereBox(const Vec3& c, double r, const Proxy& box, Vec3& nOut, Vec3& pSphere, Vec3& pBox, double& sep) {
    bool inside = false;
    Vec3 local;
    const Vec3 cp = closestPointOnBox(box, c, inside, local);
    if (!inside) {
        const Vec3 d = c - cp;
        const double dist = d.len();
        if (dist > r + kMargin) return false;
        nOut = dist > 1e-9 ? d / dist : Vec3{0.0, 1.0, 0.0};
        pBox = cp;
        pSphere = c - nOut * r;
        sep = dist - r;
        return true;
    }
    // Inside: push out through the nearest face.
    int best = 0;
    double bestPen = std::numeric_limits<double>::infinity();
    double sign = 1.0;
    for (int i = 0; i < 3; ++i) {
        const double hi = comp(box.h, i);
        const double li = comp(local, i);
        const double pp = hi - li;
        const double pn = hi + li;
        if (pp < bestPen) { bestPen = pp; best = i; sign = 1.0; }
        if (pn < bestPen) { bestPen = pn; best = i; sign = -1.0; }
    }
    Vec3 localN{0.0, 0.0, 0.0};
    setComp(localN, best, sign);
    nOut = box.rot.rotate(localN);
    Vec3 surf = local;
    setComp(surf, best, sign * comp(box.h, best));
    pBox = box.pos + box.rot.rotate(surf);
    pSphere = c - nOut * r;
    sep = -(bestPen + r);
    return true;
}

// Squared distance between point p and segment [a, b]; outputs closest point.
Vec3 closestPointOnSegment(const Vec3& a, const Vec3& b, const Vec3& p) {
    const Vec3 ab = b - a;
    const double len2 = ab.lenSq();
    if (len2 < 1e-18) return a;
    const double t = clampVal((p - a).dot(ab) / len2, 0.0, 1.0);
    return a + ab * t;
}

// Closest points between segments p1q1 and p2q2 (Ericson, Real-Time Collision Detection).
void closestSegmentSegment(const Vec3& p1, const Vec3& q1, const Vec3& p2, const Vec3& q2, Vec3& c1, Vec3& c2) {
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const double a = d1.dot(d1);
    const double e = d2.dot(d2);
    const double f = d2.dot(r);
    double s = 0.0, t = 0.0;
    constexpr double eps = 1e-12;
    if (a <= eps && e <= eps) {
        c1 = p1; c2 = p2; return;
    }
    if (a <= eps) {
        t = clampVal(f / e, 0.0, 1.0);
    } else {
        const double c = d1.dot(r);
        if (e <= eps) {
            s = clampVal(-c / a, 0.0, 1.0);
        } else {
            const double b = d1.dot(d2);
            const double denom = a * e - b * b;
            s = denom > eps ? clampVal((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
            t = (b * s + f) / e;
            if (t < 0.0) { t = 0.0; s = clampVal(-c / a, 0.0, 1.0); }
            else if (t > 1.0) { t = 1.0; s = clampVal((b - c) / a, 0.0, 1.0); }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}

// Closest point on capsule axis segment to a box (distance to convex set is convex -> ternary search).
Vec3 closestSegmentPointToBox(const Proxy& cap, const Proxy& box) {
    const Vec3 a = cap.segA();
    const Vec3 b = cap.segB();
    auto dist2 = [&](double t) {
        const Vec3 p = a + (b - a) * t;
        bool inside = false;
        Vec3 local;
        const Vec3 cp = closestPointOnBox(box, p, inside, local);
        return inside ? 0.0 : (p - cp).lenSq();
    };
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 40; ++i) {
        const double m1 = lo + (hi - lo) / 3.0;
        const double m2 = hi - (hi - lo) / 3.0;
        if (dist2(m1) < dist2(m2)) hi = m2; else lo = m1;
    }
    return a + (b - a) * (0.5 * (lo + hi));
}

// Dispatch. Normal of each raw contact points from B to A.
int collideProxies(const Proxy& A, const Proxy& B, RawContact* out, int maxOut) {
    if (A.shape == ThemeShape3D::Box && B.shape == ThemeShape3D::Box) {
        return collideBoxBox(A, B, out, maxOut);
    }
    if (A.shape == ThemeShape3D::Sphere && B.shape == ThemeShape3D::Sphere) {
        const Vec3 d = A.pos - B.pos;
        const double dist = d.len();
        const double rr = A.radius + B.radius;
        if (dist > rr + kMargin) return 0;
        RawContact c;
        c.n = dist > 1e-9 ? d / dist : Vec3{0.0, 1.0, 0.0};
        c.pA = A.pos - c.n * A.radius;
        c.pB = B.pos + c.n * B.radius;
        c.sep = dist - rr;
        out[0] = c;
        return 1;
    }
    if (A.shape == ThemeShape3D::Sphere && B.shape == ThemeShape3D::Box) {
        RawContact c;
        if (!collideSphereBox(A.pos, A.radius, B, c.n, c.pA, c.pB, c.sep)) return 0;
        out[0] = c;
        return 1;
    }
    if (A.shape == ThemeShape3D::Box && B.shape == ThemeShape3D::Sphere) {
        Vec3 n; // from A(box) to B(sphere)
        RawContact c;
        if (!collideSphereBox(B.pos, B.radius, A, n, c.pB, c.pA, c.sep)) return 0;
        c.n = -n;
        out[0] = c;
        return 1;
    }
    if (A.shape == ThemeShape3D::Capsule && B.shape == ThemeShape3D::Sphere) {
        const Vec3 p = closestPointOnSegment(A.segA(), A.segB(), B.pos);
        const Vec3 d = p - B.pos;
        const double dist = d.len();
        const double rr = A.radius + B.radius;
        if (dist > rr + kMargin) return 0;
        RawContact c;
        c.n = dist > 1e-9 ? d / dist : Vec3{0.0, 1.0, 0.0};
        c.pA = p - c.n * A.radius;
        c.pB = B.pos + c.n * B.radius;
        c.sep = dist - rr;
        out[0] = c;
        return 1;
    }
    if (A.shape == ThemeShape3D::Sphere && B.shape == ThemeShape3D::Capsule) {
        const int n = collideProxies(B, A, out, maxOut);
        for (int i = 0; i < n; ++i) {
            std::swap(out[i].pA, out[i].pB);
            out[i].n = -out[i].n;
        }
        return n;
    }
    if (A.shape == ThemeShape3D::Capsule && B.shape == ThemeShape3D::Capsule) {
        Vec3 c1, c2;
        closestSegmentSegment(A.segA(), A.segB(), B.segA(), B.segB(), c1, c2);
        const Vec3 d = c1 - c2;
        const double dist = d.len();
        const double rr = A.radius + B.radius;
        if (dist > rr + kMargin) return 0;
        RawContact c;
        c.n = dist > 1e-9 ? d / dist : Vec3{0.0, 1.0, 0.0};
        c.pA = c1 - c.n * A.radius;
        c.pB = c2 + c.n * B.radius;
        c.sep = dist - rr;
        out[0] = c;
        return 1;
    }
    if (A.shape == ThemeShape3D::Capsule && B.shape == ThemeShape3D::Box) {
        const Vec3 p = closestSegmentPointToBox(A, B);
        RawContact c;
        if (!collideSphereBox(p, A.radius, B, c.n, c.pA, c.pB, c.sep)) return 0;
        out[0] = c;
        return 1;
    }
    if (A.shape == ThemeShape3D::Box && B.shape == ThemeShape3D::Capsule) {
        const int n = collideProxies(B, A, out, maxOut);
        for (int i = 0; i < n; ++i) {
            std::swap(out[i].pA, out[i].pB);
            out[i].n = -out[i].n;
        }
        return n;
    }
    return 0;
}

// Ray vs proxy (bounding test refined per shape). Returns true and hit distance.
bool rayHitsProxy(const Proxy& p, const Vec3& o, const Vec3& d, double margin, double& tHit) {
    const double R = p.boundRadius() + margin;
    const Vec3 oc = o - p.pos;
    const double b = oc.dot(d);
    const double c = oc.lenSq() - R * R;
    const double disc = b * b - c;
    if (disc < 0.0) return false;
    const double sq = std::sqrt(disc);
    double t = -b - sq;
    if (t < 0.0) t = -b + sq;
    if (t < 0.0) return false;
    tHit = t;
    return true;
}

} // namespace

// ============================================================================
// ThemeVatClip3D
// ============================================================================
bool ThemeVatClip3D::valid() const {
    if (bodyCount <= 0 || frameCount <= 0 || !(fps > 0.0)) return false;
    const size_t n = static_cast<size_t>(bodyCount) * static_cast<size_t>(frameCount);
    return positions.size() == n && rotations.size() == n;
}

// ============================================================================
// ThemeRigid3DWorld
// ============================================================================
ThemeRigid3DWorld::ThemeRigid3DWorld(const ThemeRigid3DConfig& cfg) : cfg_(cfg) {
    cfg_.width = std::max(0.3, cfg_.width);
    cfg_.height = std::max(0.3, cfg_.height);
    cfg_.depth = std::max(0.2, cfg_.depth);
    cfg_.wallThickness = std::max(0.1, cfg_.wallThickness);
    half_ = {0.5 * cfg_.width, 0.5 * cfg_.height, 0.5 * cfg_.depth};
    substeps_ = std::max(1, cfg_.substeps);
    solverIters_ = std::max(1, cfg_.solverIters);
    filteredGravity_ = cfg_.initialGravity;
    appliedGravity_ = cfg_.initialGravity;
    all_.resize(kWallCount);
    rebuildWalls();
    reserve(32);
}

void ThemeRigid3DWorld::reserve(size_t maxDynamicBodies, size_t maxContacts) {
    all_.reserve(kWallCount + maxDynamicBodies);
    dyn_.reserve(maxDynamicBodies);
    if (maxContacts == 0) maxContacts = std::max<size_t>(128, maxDynamicBodies * 12);
    contactCapacity_ = std::max(contactCapacity_, maxContacts);
    contacts_.reserve(contactCapacity_);
    size_t tableSize = 64;
    while (tableSize < contactCapacity_ * 3) tableSize *= 2;
    if (cache_.size() < tableSize) cache_.assign(tableSize, CachedImpulse{});
}

void ThemeRigid3DWorld::rebuildWalls() {
    const double t = cfg_.wallThickness;
    const double ht = 0.5 * t;
    const double W = cfg_.width + 2.0 * t;
    const double H = cfg_.height + 2.0 * t;
    const double D = cfg_.depth + 2.0 * t;
    // 0: -x, 1: +x, 2: -y (bottom), 3: +y (top), 4: -z (back), 5: +z (front glass)
    all_[0] = RigidBody3D::makeBox(t, H, D, 0.0, {-half_.x - ht, 0.0, 0.0});
    all_[1] = RigidBody3D::makeBox(t, H, D, 0.0, { half_.x + ht, 0.0, 0.0});
    all_[2] = RigidBody3D::makeBox(W, t, D, 0.0, {0.0, -half_.y - ht, 0.0});
    all_[3] = RigidBody3D::makeBox(W, t, D, 0.0, {0.0,  half_.y + ht, 0.0});
    all_[4] = RigidBody3D::makeBox(W, H, t, 0.0, {0.0, 0.0, -half_.z - ht});
    all_[5] = RigidBody3D::makeBox(W, H, t, 0.0, {0.0, 0.0,  half_.z + ht});
}

int ThemeRigid3DWorld::addBody(const ThemeBody3DDesc& desc) {
    if (!finite3(desc.pos) || !finiteQ(desc.rot)) return -1;
    DynBody d;
    d.shape = desc.shape;
    d.tag = desc.tag;
    d.friction = cfg_.friction;
    const double density = std::max(1e-3, desc.density);
    RigidBody3D& b = d.body;
    b.pos = desc.pos;
    b.rot = desc.rot.normalized();
    if (desc.shape == ThemeShape3D::Box) {
        const Vec3 h{std::max(0.01, desc.halfExtents.x), std::max(0.01, desc.halfExtents.y), std::max(0.01, desc.halfExtents.z)};
        b = RigidBody3D::makeBox(2.0 * h.x, 2.0 * h.y, 2.0 * h.z, density, desc.pos, desc.rot);
    } else if (desc.shape == ThemeShape3D::Sphere) {
        d.radius = std::max(0.01, desc.radius);
        const double r = d.radius;
        b.halfExtents = {r, r, r};
        b.mass = 4.0 / 3.0 * kPi * r * r * r * density;
        b.invMass = 1.0 / b.mass;
        const double I = 0.4 * b.mass * r * r;
        b.inertiaBody = {I, I, I};
        b.invInertiaBody = {1.0 / I, 1.0 / I, 1.0 / I};
    } else {
        d.radius = std::max(0.01, desc.radius);
        d.halfHeight = std::max(0.0, desc.halfHeight);
        const double r = d.radius;
        const double hc = 2.0 * d.halfHeight;
        b.halfExtents = {r, d.halfHeight + r, r};
        const double mc = kPi * r * r * hc * density;
        const double ms = 4.0 / 3.0 * kPi * r * r * r * density;
        b.mass = mc + ms;
        b.invMass = 1.0 / b.mass;
        // Cylinder about Y plus two hemispheres (approx: sphere shifted by halfHeight).
        const double Iy = 0.5 * mc * r * r + 0.4 * ms * r * r;
        const double Ix = mc * (3.0 * r * r + hc * hc) / 12.0 +
                          ms * (0.4 * r * r + 0.5 * hc * hc + 0.375 * hc * r);
        b.inertiaBody = {Ix, Iy, Ix};
        b.invInertiaBody = {1.0 / Ix, 1.0 / Iy, 1.0 / Ix};
    }
    d.lastGoodPos = b.pos;
    d.lastGoodRot = b.rot;
    const int id = static_cast<int>(dyn_.size());
    dyn_.push_back(d);
    all_.push_back(d.body);
    if (bodyCap_ > 0 && id >= bodyCap_) dyn_.back().frozen = true;
    notifyWakeIfNeeded();
    return id;
}

double ThemeRigid3DWorld::boundingRadius(const DynBody& d) const {
    if (d.shape == ThemeShape3D::Sphere) return d.radius;
    if (d.shape == ThemeShape3D::Capsule) return d.radius + d.halfHeight;
    return d.body.halfExtents.len();
}

const RigidBody3D& ThemeRigid3DWorld::body(int dynamicId) const {
    static const RigidBody3D kEmpty{};
    if (dynamicId < 0 || dynamicId >= static_cast<int>(dyn_.size())) return kEmpty;
    return dyn_[static_cast<size_t>(dynamicId)].body;
}

bool ThemeRigid3DWorld::getBodyTransform(int dynamicId, ThemeBody3DTransform& out) const {
    if (dynamicId < 0 || dynamicId >= static_cast<int>(dyn_.size())) return false;
    const DynBody& d = dyn_[static_cast<size_t>(dynamicId)];
    out.id = dynamicId;
    out.shape = d.shape;
    out.pos = d.body.pos;
    out.rot = d.body.rot;
    out.halfExtents = d.body.halfExtents;
    out.radius = d.radius;
    out.halfHeight = d.halfHeight;
    out.tag = d.tag;
    out.sleeping = d.sleeping || d.frozen;
    out.active = !d.frozen;
    return true;
}

int ThemeRigid3DWorld::copyTransforms(ThemeBody3DTransform* outBuf, int maxCount) const {
    if (!outBuf || maxCount <= 0) return 0;
    const int n = std::min(maxCount, static_cast<int>(dyn_.size()));
    for (int i = 0; i < n; ++i) getBodyTransform(i, outBuf[i]);
    return n;
}

void ThemeRigid3DWorld::setSolverQuality(int substeps, int solverIterations) {
    substeps_ = std::max(1, substeps);
    solverIters_ = std::max(1, solverIterations);
}

void ThemeRigid3DWorld::setActiveBodyCap(int cap) {
    bodyCap_ = std::max(0, cap);
    for (size_t i = 0; i < dyn_.size(); ++i) {
        const bool frozen = bodyCap_ > 0 && static_cast<int>(i) >= bodyCap_;
        if (dyn_[i].frozen && !frozen) {
            dyn_[i].sleeping = false;
            dyn_[i].sleepTimer = 0.0;
        }
        dyn_[i].frozen = frozen;
        if (frozen) { dyn_[i].body.vel = Vec3{}; dyn_[i].body.omega = Vec3{}; }
    }
}

// ---------------------------------------------------------------- inputs
void ThemeRigid3DWorld::setTiltInput(double gx, double gy, double gz) {
    if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz)) return;
    const double alpha = clampVal(cfg_.tiltFilterAlpha, 0.01, 1.0);
    filteredGravity_.x += alpha * (gx - filteredGravity_.x);
    filteredGravity_.y += alpha * (gy - filteredGravity_.y);
    filteredGravity_.z += alpha * (gz - filteredGravity_.z);
    if ((filteredGravity_ - appliedGravity_).len() >= cfg_.tiltDeadZone) {
        appliedGravity_ = filteredGravity_;
        wakeAll();
    }
}

bool ThemeRigid3DWorld::feedShakeAccel(double ax, double ay, double az) {
    if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(az)) return false;
    const Vec3 a{ax, ay, az};
    const double mag = a.len();
    if (mag < cfg_.shakeThreshold || shakeCooldown_ > 0.0) return false;
    return triggerShake(a, mag);
}

bool ThemeRigid3DWorld::triggerShake(const Vec3& dir, double magnitude) {
    if (!finite3(dir) || !std::isfinite(magnitude)) return false;
    if (magnitude < cfg_.shakeThreshold || shakeCooldown_ > 0.0) return false;
    const double len = dir.len();
    const Vec3 base = len > 1e-9 ? dir / len : Vec3{0.0, 1.0, 0.0};
    const double baseSpeed = std::min(cfg_.maxShakeSpeed, magnitude * cfg_.shakeImpulseScale);
    wakeAll();
    ++shakeCounter_;
    for (size_t i = 0; i < dyn_.size(); ++i) {
        DynBody& d = dyn_[i];
        if (d.frozen) continue;
        const uint32_t hsh = static_cast<uint32_t>((i + 1) * 2654435761u ^ (shakeCounter_ * 2246822519u));
        auto unit = [](uint32_t v) { return static_cast<double>(v & 0xFFFFu) / 65535.0 - 0.5; };
        Vec3 jitter{unit(hsh), unit(hsh >> 7), unit(hsh >> 13)};
        const double magJitter = 0.75 + 0.5 * (static_cast<double>((hsh >> 16) & 0xFFFFu) / 65535.0);
        const Vec3 dv = base + jitter * 0.9;
        const double dl = dv.len();
        const Vec3 nd = dl > 1e-9 ? dv / dl : base;
        d.body.vel += nd * std::min(cfg_.maxShakeSpeed, baseSpeed * magJitter);
        d.body.omega += jitter * 4.0;
    }
    shakeCooldown_ = cfg_.shakeCooldownSec;
    return true;
}

// ---------------------------------------------------------------- drag
int ThemeRigid3DWorld::pickBody(const Vec3& origin, const Vec3& dir, bool useRay, double& tHit, Vec3& hitPoint) const {
    int best = -1;
    double bestScore = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < dyn_.size(); ++i) {
        const DynBody& d = dyn_[i];
        if (d.frozen) continue;
        Proxy p;
        p.shape = d.shape; p.pos = d.body.pos; p.rot = d.body.rot; p.h = d.body.halfExtents;
        p.radius = d.radius; p.halfHeight = d.halfHeight;
        if (useRay) {
            double t = 0.0;
            if (rayHitsProxy(p, origin, dir, cfg_.dragPickRadius, t) && t < bestScore) {
                bestScore = t;
                best = static_cast<int>(i);
            }
        } else {
            const double dist = (d.body.pos - origin).len();
            if (dist <= boundingRadius(d) + cfg_.dragPickRadius && dist < bestScore) {
                bestScore = dist;
                best = static_cast<int>(i);
            }
        }
    }
    if (best >= 0) {
        hitPoint = useRay ? origin + dir * bestScore : origin;
        tHit = bestScore;
    }
    return best;
}

int ThemeRigid3DWorld::beginDragRay(const Vec3& rayOrigin, const Vec3& rayDir) {
    if (!finite3(rayOrigin) || !finite3(rayDir) || rayDir.lenSq() < 1e-18) return -1;
    endDrag();
    const Vec3 dir = rayDir.normalized();
    double t = 0.0;
    Vec3 hit;
    const int id = pickBody(rayOrigin, dir, true, t, hit);
    if (id < 0) return -1;
    DynBody& d = dyn_[static_cast<size_t>(id)];
    dragId_ = id;
    dragPlaneNormal_ = dir;
    dragPlanePoint_ = hit;
    // Intersect ray with plane through the hit point to get the initial target.
    dragTarget_ = hit;
    dragPrevTarget_ = hit;
    dragVel_ = Vec3{};
    const Vec3 anchorWorld = hit - d.body.pos;
    dragLocalAnchor_ = d.body.rot.conjugate().rotate(anchorWorld);
    const double maxR = boundingRadius(d) * 0.8;
    if (dragLocalAnchor_.len() > maxR && maxR > 1e-9) dragLocalAnchor_ = dragLocalAnchor_.normalized() * maxR;
    d.allowSleep = false;
    d.sleeping = false;
    d.sleepTimer = 0.0;
    notifyWakeIfNeeded();
    return id;
}

void ThemeRigid3DWorld::moveDragRay(const Vec3& rayOrigin, const Vec3& rayDir) {
    if (dragId_ < 0 || !finite3(rayOrigin) || !finite3(rayDir)) return;
    const double denom = rayDir.dot(dragPlaneNormal_);
    if (std::abs(denom) < 1e-9) return;
    const double t = (dragPlanePoint_ - rayOrigin).dot(dragPlaneNormal_) / denom;
    if (t < 0.0 || !std::isfinite(t)) return;
    moveDragTarget(rayOrigin + rayDir * t);
}

int ThemeRigid3DWorld::beginDragPoint(const Vec3& worldPoint, const Vec3& planeNormal) {
    if (!finite3(worldPoint) || !finite3(planeNormal)) return -1;
    endDrag();
    double t = 0.0;
    Vec3 hit;
    const int id = pickBody(worldPoint, Vec3{0.0, 0.0, -1.0}, false, t, hit);
    if (id < 0) return -1;
    DynBody& d = dyn_[static_cast<size_t>(id)];
    dragId_ = id;
    dragPlaneNormal_ = planeNormal.lenSq() > 1e-18 ? planeNormal.normalized() : Vec3{0.0, 0.0, 1.0};
    dragPlanePoint_ = worldPoint;
    dragTarget_ = worldPoint;
    dragPrevTarget_ = worldPoint;
    dragVel_ = Vec3{};
    dragLocalAnchor_ = d.body.rot.conjugate().rotate(worldPoint - d.body.pos);
    const double maxR = boundingRadius(d) * 0.8;
    if (dragLocalAnchor_.len() > maxR && maxR > 1e-9) dragLocalAnchor_ = dragLocalAnchor_.normalized() * maxR;
    d.allowSleep = false;
    d.sleeping = false;
    d.sleepTimer = 0.0;
    notifyWakeIfNeeded();
    return id;
}

void ThemeRigid3DWorld::moveDragTarget(const Vec3& worldTarget) {
    if (dragId_ < 0 || !finite3(worldTarget)) return;
    // Project onto the drag plane, then clamp inside the enclosure.
    Vec3 p = worldTarget - dragPlaneNormal_ * (worldTarget - dragPlanePoint_).dot(dragPlaneNormal_);
    p.x = clampVal(p.x, -half_.x, half_.x);
    p.y = clampVal(p.y, -half_.y, half_.y);
    p.z = clampVal(p.z, -half_.z, half_.z);
    dragPrevTarget_ = dragTarget_;
    dragTarget_ = p;
    DynBody& d = dyn_[static_cast<size_t>(dragId_)];
    d.sleeping = false;
    d.sleepTimer = 0.0;
}

void ThemeRigid3DWorld::endDrag() {
    if (dragId_ < 0) return;
    DynBody& d = dyn_[static_cast<size_t>(dragId_)];
    d.allowSleep = true;
    const double speed = dragVel_.len();
    if (speed > 0.25) {
        Vec3 fling = dragVel_;
        if (speed > cfg_.maxFlingSpeed) fling = fling * (cfg_.maxFlingSpeed / speed);
        d.body.vel = fling;
    }
    d.sleeping = false;
    d.sleepTimer = 0.0;
    dragId_ = -1;
    dragVel_ = Vec3{};
}

void ThemeRigid3DWorld::applyImpulse(int dynamicId, const Vec3& impulse) {
    if (dynamicId < 0 || dynamicId >= static_cast<int>(dyn_.size()) || !finite3(impulse)) return;
    DynBody& d = dyn_[static_cast<size_t>(dynamicId)];
    if (d.frozen) return;
    d.body.vel += impulse * d.body.invMass;
    d.sleeping = false;
    d.sleepTimer = 0.0;
    notifyWakeIfNeeded();
}

// ---------------------------------------------------------------- sleep
void ThemeRigid3DWorld::setCallbacks(Theme3DEventCallback onAllAsleep, Theme3DEventCallback onWake, void* userData) {
    onAllAsleep_ = onAllAsleep;
    onWake_ = onWake;
    callbackUserData_ = userData;
}

void ThemeRigid3DWorld::wakeAll() {
    for (auto& d : dyn_) {
        d.sleeping = false;
        d.sleepTimer = 0.0;
    }
    notifyWakeIfNeeded();
}

void ThemeRigid3DWorld::notifyWakeIfNeeded() {
    if (isAllAsleep_) {
        isAllAsleep_ = false;
        if (onWake_) onWake_(callbackUserData_);
    }
}

void ThemeRigid3DWorld::notifySleepIfNeeded() {
    bool asleep = !dyn_.empty();
    for (const auto& d : dyn_) {
        if (d.frozen) continue;
        if (!d.sleeping) { asleep = false; break; }
    }
    if (dyn_.empty()) asleep = true;
    if (vatPlayback_) asleep = false;
    if (asleep && !isAllAsleep_) {
        isAllAsleep_ = true;
        if (onAllAsleep_) onAllAsleep_(callbackUserData_);
    } else if (!asleep && isAllAsleep_) {
        isAllAsleep_ = false;
        if (onWake_) onWake_(callbackUserData_);
    }
}

// ---------------------------------------------------------------- VAT
bool ThemeRigid3DWorld::setVatClip(const ThemeVatClip3D& clip) {
    if (!clip.valid()) return false;
    vat_ = clip;
    vatTime_ = 0.0;
    return true;
}

void ThemeRigid3DWorld::setVatPlayback(bool enable) {
    const bool next = enable && vat_.valid();
    if (next != vatPlayback_) {
        vatPlayback_ = next;
        if (!vatPlayback_) wakeAll();
    }
}

void ThemeRigid3DWorld::stepVat(double dt) {
    vatTime_ += dt;
    const double duration = static_cast<double>(vat_.frameCount) / vat_.fps;
    double t = vatTime_;
    if (vat_.loop && duration > 0.0) {
        t = std::fmod(t, duration);
        if (t < 0.0) t += duration;
    }
    const double f = t * vat_.fps;
    int f0 = static_cast<int>(std::floor(f));
    double alpha = f - std::floor(f);
    int f1 = f0 + 1;
    if (vat_.loop) {
        f0 = ((f0 % vat_.frameCount) + vat_.frameCount) % vat_.frameCount;
        f1 = f1 % vat_.frameCount;
    } else {
        f0 = std::min(std::max(f0, 0), vat_.frameCount - 1);
        f1 = std::min(std::max(f1, 0), vat_.frameCount - 1);
    }
    const size_t n = std::min(dyn_.size(), static_cast<size_t>(vat_.bodyCount));
    for (size_t i = 0; i < n; ++i) {
        const size_t i0 = static_cast<size_t>(f0) * static_cast<size_t>(vat_.bodyCount) + i;
        const size_t i1 = static_cast<size_t>(f1) * static_cast<size_t>(vat_.bodyCount) + i;
        DynBody& d = dyn_[i];
        d.body.pos = blendVec3(vat_.positions[i0], vat_.positions[i1], alpha);
        d.body.rot = blendQuat(vat_.rotations[i0], vat_.rotations[i1], alpha);
        d.body.vel = Vec3{};
        d.body.omega = Vec3{};
        d.sleeping = false;
    }
}

// ---------------------------------------------------------------- contacts
namespace {
Proxy makeProxyWall(const RigidBody3D& b) {
    Proxy p;
    p.shape = ThemeShape3D::Box;
    p.pos = b.pos;
    p.rot = b.rot;
    p.h = b.halfExtents;
    return p;
}
} // namespace

void ThemeRigid3DWorld::generateContacts() {
    contacts_.clear();
    const size_t n = dyn_.size();
    RawContact raw[4];

    auto proxyOf = [&](size_t i) {
        Proxy p;
        const DynBody& d = dyn_[i];
        p.shape = d.shape;
        p.pos = d.body.pos;
        p.rot = d.body.rot;
        p.h = d.body.halfExtents;
        p.radius = d.radius;
        p.halfHeight = d.halfHeight;
        return p;
    };

    auto dynShapeOf = [&](int idx) {
        if (idx < kWallCount) return ThemeShape3D::Box;
        return dyn_[static_cast<size_t>(idx - kWallCount)].shape;
    };

    auto pushContacts = [&](int ia, int ib, const RawContact* rc, int cnt, bool wakeA, bool wakeB) {
        for (int k = 0; k < cnt; ++k) {
            if (contacts_.size() >= contactCapacity_) return;
            Contact c;
            c.a = ia;
            c.b = ib;
            c.n = rc[k].n;
            c.rA = rc[k].pA - all_[static_cast<size_t>(ia)].pos;
            c.rB = rc[k].pB - all_[static_cast<size_t>(ib)].pos;
            c.lA = all_[static_cast<size_t>(ia)].rot.conjugate().rotate(c.rA);
            c.lB = all_[static_cast<size_t>(ib)].rot.conjugate().rotate(c.rB);
            c.sep = rc[k].sep;
            c.rotA = dynShapeOf(ia) != ThemeShape3D::Sphere;
            c.rotB = dynShapeOf(ib) != ThemeShape3D::Sphere;
            const Vec3 lA = c.lA;
            c.key = (static_cast<uint64_t>(ia) << 40) | (static_cast<uint64_t>(ib) << 24) |
                    (static_cast<uint64_t>(rc[k].feature & 0xF) << 20) |
                    ((qbin(lA.x) & 0x3F) << 12) | ((qbin(lA.y) & 0x3F) << 6) | (qbin(lA.z) & 0x3F);
            contacts_.push_back(c);
        }
        (void)wakeA; (void)wakeB;
    };

    for (size_t i = 0; i < n; ++i) {
        DynBody& d = dyn_[i];
        if (d.frozen) continue;
        const Proxy pa = proxyOf(i);
        // Walls (B = wall)
        for (int w = 0; w < kWallCount; ++w) {
            const int cnt = collideProxies(pa, makeProxyWall(all_[static_cast<size_t>(w)]), raw, 4);
            pushContacts(kWallCount + static_cast<int>(i), w, raw, cnt, false, false);
        }
        for (size_t j = i + 1; j < n; ++j) {
            DynBody& e = dyn_[j];
            const Proxy pb = proxyOf(j);
            const double rr = pa.boundRadius() + pb.boundRadius() + kMargin;
            if ((pb.pos - pa.pos).lenSq() > rr * rr) continue;
            const int cnt = collideProxies(pa, pb, raw, 4);
            if (cnt > 0) {
                // Wake sleeping bodies touched by a moving body.
                if (d.sleeping && !e.sleeping && !e.frozen && (e.body.vel.len() > cfg_.sleepLinearThreshold)) {
                    d.sleeping = false; d.sleepTimer = 0.0;
                }
                if (e.sleeping && !d.sleeping && (d.body.vel.len() > cfg_.sleepLinearThreshold)) {
                    e.sleeping = false; e.sleepTimer = 0.0;
                }
            }
            pushContacts(kWallCount + static_cast<int>(i), kWallCount + static_cast<int>(j), raw, cnt, false, false);
        }
    }
}

void ThemeRigid3DWorld::applyDrag(double h) {
    if (dragId_ < 0) return;
    DynBody& d = dyn_[static_cast<size_t>(dragId_)];
    if (d.frozen) return;
    RigidBody3D& b = all_[kWallCount + static_cast<size_t>(dragId_)];
    const Vec3 r = b.rot.rotate(dragLocalAnchor_);
    const Vec3 p = b.pos + r;
    const Vec3 vp = b.vel + cross3(b.omega, r);
    Vec3 F = (dragTarget_ - p) * (cfg_.dragStiffness * b.mass) - vp * (cfg_.dragDamping * b.mass);
    const double fm = F.len();
    if (fm > cfg_.maxDragForce && fm > 1e-12) F = F * (cfg_.maxDragForce / fm);
    b.vel += F * (b.invMass * h);
    b.omega += b.invInertiaWorld() * cross3(r, F * h);
    d.sleeping = false;
}

void ThemeRigid3DWorld::solve(double dt) {
    // The solver works on all_ (walls + dynamic copies); sync dynamic state in first.
    for (size_t i = 0; i < dyn_.size(); ++i) all_[kWallCount + i] = dyn_[i].body;
    generateContacts();

    // Warm start from cache.
    const size_t mask = cache_.size() - 1;
    ++cacheStamp_;
    if (cacheStamp_ == 0) {
        for (auto& e : cache_) e.stamp = 0;
        cacheStamp_ = 1;
    }
    auto lookup = [&](uint64_t key, CachedImpulse*& found) {
        size_t idx = static_cast<size_t>(mixKey(key)) & mask;
        for (size_t probe = 0; probe <= mask; ++probe) {
            CachedImpulse& e = cache_[idx];
            if (e.stamp == 0) { found = &e; return false; }
            if (e.key == key && e.stamp != cacheStamp_) { found = &e; return true; }
            if (e.key == key) { found = &e; return false; }
            idx = (idx + 1) & mask;
        }
        found = nullptr;
        return false;
    };
    for (auto& c : contacts_) {
        CachedImpulse* e = nullptr;
        if (lookup(c.key, e) && e) {
            c.pn = e->pn; c.pt1 = e->pt1; c.pt2 = e->pt2;
        }
    }

    auto movable = [&](int idx) -> bool {
        if (idx < kWallCount) return false;
        return isMovable(dyn_[static_cast<size_t>(idx - kWallCount)]);
    };
    auto invMassOf = [&](int idx) { return movable(idx) ? all_[static_cast<size_t>(idx)].invMass : 0.0; };
    auto invI = [&](int idx) {
        return movable(idx) ? all_[static_cast<size_t>(idx)].invInertiaWorld() : Mat3::diagonal(0, 0, 0);
    };
    auto applyP = [&](Contact& c, const Vec3& P) {
        RigidBody3D& A = all_[static_cast<size_t>(c.a)];
        RigidBody3D& B = all_[static_cast<size_t>(c.b)];
        if (movable(c.a)) {
            A.vel += P * A.invMass;
            A.omega += invI(c.a) * cross3(c.rA, P);
        }
        if (movable(c.b)) {
            B.vel -= P * B.invMass;
            B.omega -= invI(c.b) * cross3(c.rB, P);
        }
    };
    auto relVel = [&](const Contact& c) {
        const RigidBody3D& A = all_[static_cast<size_t>(c.a)];
        const RigidBody3D& B = all_[static_cast<size_t>(c.b)];
        const Vec3 vA = movable(c.a) ? A.vel + cross3(A.omega, c.rA) : Vec3{};
        const Vec3 vB = movable(c.b) ? B.vel + cross3(B.omega, c.rB) : Vec3{};
        return vA - vB;
    };
    auto effMass = [&](const Contact& c, const Vec3& dir) {
        const Vec3 rnA = cross3(c.rA, dir);
        const Vec3 rnB = cross3(c.rB, dir);
        const double k = invMassOf(c.a) + invMassOf(c.b) + rnA.dot(invI(c.a) * rnA) + rnB.dot(invI(c.b) * rnB);
        return k > 1e-12 ? 1.0 / k : 0.0;
    };

    // Restitution bias from pre-solve closing speed.
    for (auto& c : contacts_) {
        const double vn = relVel(c).dot(c.n);
        c.bounce = (vn < -cfg_.restitutionThreshold) ? -cfg_.restitution * vn : 0.0;
    }

    const int substeps = std::max(1, substeps_);
    const double h = dt / static_cast<double>(substeps);
    const double omega = 2.0 * kPi * cfg_.contactHertz;
    const double zeta = cfg_.contactZeta;
    const double a1 = 2.0 * zeta + omega * h;
    const double a2 = h * omega * a1;
    const double a3 = 1.0 / (1.0 + a2);
    const double ms = a2 * a3;
    const double isc = a3;
    const double br = omega / a1;
    const double linDamp = 1.0 / (1.0 + h * cfg_.linearDamping);
    const double angDamp = 1.0 / (1.0 + h * cfg_.angularDamping);

    for (int s = 0; s < substeps; ++s) {
        for (size_t i = 0; i < dyn_.size(); ++i) {
            DynBody& d = dyn_[i];
            if (!isMovable(d)) continue;
            RigidBody3D& sb = all_[kWallCount + i];
            sb.vel += appliedGravity_ * h;
            sb.vel = sb.vel * linDamp;
            sb.omega = sb.omega * angDamp;
        }
        applyDrag(h);

        // Warm-start impulses
        for (auto& c : contacts_) {
            Vec3 t1, t2;
            tangentBasis(c.n, t1, t2);
            applyP(c, c.n * c.pn + t1 * c.pt1 + t2 * c.pt2);
        }

        for (int it = 0; it < solverIters_; ++it) {
            for (auto& c : contacts_) {
                if (invMassOf(c.a) == 0.0 && invMassOf(c.b) == 0.0) continue;
                Vec3 t1, t2;
                tangentBasis(c.n, t1, t2);
                const double maxF = cfg_.friction * c.pn;

                double vt1 = relVel(c).dot(t1);
                double newPt1 = clampVal(c.pt1 - effMass(c, t1) * vt1, -maxF, maxF);
                applyP(c, t1 * (newPt1 - c.pt1));
                c.pt1 = newPt1;

                double vt2 = relVel(c).dot(t2);
                double newPt2 = clampVal(c.pt2 - effMass(c, t2) * vt2, -maxF, maxF);
                applyP(c, t2 * (newPt2 - c.pt2));
                c.pt2 = newPt2;

                // Separation evolves with motion; approximate from current anchor positions.
                const RigidBody3D& A = all_[static_cast<size_t>(c.a)];
                const RigidBody3D& B = all_[static_cast<size_t>(c.b)];
                // Anchors are stored as world offsets at contact generation; rotate them with bodies.
                // Simpler: use stored separation plus relative displacement along normal since generation.
                (void)A; (void)B;
                const double vn = relVel(c).dot(c.n);
                double bias = 0.0;
                if (c.sep < 0.0) bias = std::max(br * c.sep, -3.0);  // push-out speed cap 3 m/s
                else bias = c.sep / h * 0.0;
                if (c.bounce > 0.0 && c.sep <= 0.0) bias = -c.bounce;
                double dPn = -ms * effMass(c, c.n) * (vn + bias) - isc * c.pn;
                if (c.sep > 0.0) {
                    // Speculative: allow approach only up to closing the gap.
                    dPn = -effMass(c, c.n) * (vn + c.sep / h) - c.pn;
                }
                const double newPn = std::max(0.0, c.pn + dPn);
                applyP(c, c.n * (newPn - c.pn));
                c.pn = newPn;
            }
        }

        for (size_t i = 0; i < dyn_.size(); ++i) {
            DynBody& d = dyn_[i];
            if (!isMovable(d)) continue;
            RigidBody3D& b = all_[kWallCount + i];
            const double sp = b.vel.len();
            if (sp > cfg_.maxBodySpeed) b.vel = b.vel * (cfg_.maxBodySpeed / sp);
            const double ws = b.omega.len();
            if (ws > cfg_.maxAngularSpeed) b.omega = b.omega * (cfg_.maxAngularSpeed / ws);
            b.pos += b.vel * h;
            b.rot = b.rot.integrateOmega(b.omega, h);
        }

        // Refresh world anchors and separation from local anchors for the next substep.
        for (auto& c : contacts_) {
            const RigidBody3D& A = all_[static_cast<size_t>(c.a)];
            const RigidBody3D& B = all_[static_cast<size_t>(c.b)];
            if (c.rotA) c.rA = A.rot.rotate(c.lA);
            if (c.rotB) c.rB = B.rot.rotate(c.lB);
            c.sep = ((A.pos + c.rA) - (B.pos + c.rB)).dot(c.n);
        }
    }

    // Store cache.
    for (auto& e : cache_) e.stamp = 0;
    for (const auto& c : contacts_) {
        size_t idx = static_cast<size_t>(mixKey(c.key)) & mask;
        for (size_t probe = 0; probe <= mask; ++probe) {
            CachedImpulse& e = cache_[idx];
            if (e.stamp == 0) {
                e.key = c.key; e.pn = c.pn; e.pt1 = c.pt1; e.pt2 = c.pt2; e.stamp = 1;
                break;
            }
            idx = (idx + 1) & mask;
        }
    }

    for (size_t i = 0; i < dyn_.size(); ++i) dyn_[i].body = all_[kWallCount + i];
}

void ThemeRigid3DWorld::updateSleep(double dt) {
    if (!cfg_.sleepEnabled) return;
    bool allQuiet = dragId_ < 0;
    for (auto& d : dyn_) {
        if (d.frozen) continue;
        const double lin = d.body.vel.len();
        const double ang = d.body.omega.len() * boundingRadius(d);
        if (d.allowSleep && lin < cfg_.sleepLinearThreshold && ang < cfg_.sleepAngularThreshold) {
            d.sleepTimer += dt;
        } else {
            d.sleepTimer = 0.0;
            d.sleeping = false;
            allQuiet = false;
        }
        if (d.sleepTimer < cfg_.timeToSleep) allQuiet = false;
    }
    if (allQuiet) {
        for (auto& d : dyn_) {
            if (d.frozen) continue;
            d.sleeping = true;
            d.body.vel = Vec3{};
            d.body.omega = Vec3{};
        }
    }
}

void ThemeRigid3DWorld::enforceSafety() {
    for (auto& d : dyn_) {
        RigidBody3D& b = d.body;
        if (!finite3(b.pos) || !finiteQ(b.rot) || !finite3(b.vel) || !finite3(b.omega) || b.rot.norm() < 1e-6) {
            b.pos = d.lastGoodPos;
            b.rot = d.lastGoodRot;
            b.vel = Vec3{};
            b.omega = Vec3{};
            continue;
        }
        b.rot = b.rot.normalized();
        if (d.frozen) continue;

        // Support extent of the shape along each world axis.
        Vec3 ext;
        if (d.shape == ThemeShape3D::Sphere) {
            ext = {d.radius, d.radius, d.radius};
        } else if (d.shape == ThemeShape3D::Capsule) {
            const Vec3 ax = b.rot.rotate(Vec3{0.0, 1.0, 0.0});
            ext = {std::abs(ax.x) * d.halfHeight + d.radius, std::abs(ax.y) * d.halfHeight + d.radius,
                   std::abs(ax.z) * d.halfHeight + d.radius};
        } else {
            const Mat3 R = b.rot.toMat3();
            const Vec3 h = b.halfExtents;
            for (int i = 0; i < 3; ++i) {
                setComp(ext, i, std::abs(R.m[i][0]) * h.x + std::abs(R.m[i][1]) * h.y + std::abs(R.m[i][2]) * h.z);
            }
        }
        for (int i = 0; i < 3; ++i) {
            const double lim = std::max(0.0, comp(half_, i) - comp(ext, i));
            const double p = comp(b.pos, i);
            if (p < -lim) {
                setComp(b.pos, i, -lim);
                if (comp(b.vel, i) < 0.0) setComp(b.vel, i, -comp(b.vel, i) * cfg_.restitution);
            } else if (p > lim) {
                setComp(b.pos, i, lim);
                if (comp(b.vel, i) > 0.0) setComp(b.vel, i, -comp(b.vel, i) * cfg_.restitution);
            }
        }
        d.lastGoodPos = b.pos;
        d.lastGoodRot = b.rot;
    }
    for (size_t i = 0; i < dyn_.size(); ++i) all_[kWallCount + i] = dyn_[i].body;
}

void ThemeRigid3DWorld::step(double dt) {
    if (!std::isfinite(dt) || dt <= 0.0) return;
    dt = std::min(dt, 0.1);
    if (shakeCooldown_ > 0.0) shakeCooldown_ -= dt;

    if (vatPlayback_) {
        stepVat(dt);
        enforceSafety();
        notifySleepIfNeeded();
        return;
    }

    if (dragId_ >= 0) {
        dragVel_ = (dragTarget_ - dragPrevTarget_) / dt * 0.5 + dragVel_ * 0.5;
        dragPrevTarget_ = dragTarget_;
    }

    bool anyAwake = dragId_ >= 0;
    for (const auto& d : dyn_) {
        if (!d.frozen && !d.sleeping) { anyAwake = true; break; }
    }
    if (anyAwake) {
        solve(dt);
        enforceSafety();
        updateSleep(dt);
    }
    notifySleepIfNeeded();
}

Theme3DStepStats ThemeRigid3DWorld::computeStats() const {
    Theme3DStepStats st;
    st.dynamicCount = static_cast<int>(dyn_.size());
    st.contactCount = static_cast<int>(contacts_.size());
    st.allAsleep = isAllAsleep_;
    st.vatPlayback = vatPlayback_;
    for (const auto& d : dyn_) {
        if (!d.frozen) ++st.activeCount;
        if (d.sleeping || d.frozen) ++st.sleepingCount;
        const RigidBody3D& b = d.body;
        if (!finite3(b.pos) || !finiteQ(b.rot)) { ++st.nonFiniteCount; continue; }
        Vec3 ext;
        if (d.shape == ThemeShape3D::Sphere) {
            ext = {d.radius, d.radius, d.radius};
        } else if (d.shape == ThemeShape3D::Capsule) {
            const Vec3 ax = b.rot.rotate(Vec3{0.0, 1.0, 0.0});
            ext = {std::abs(ax.x) * d.halfHeight + d.radius, std::abs(ax.y) * d.halfHeight + d.radius,
                   std::abs(ax.z) * d.halfHeight + d.radius};
        } else {
            const Mat3 R = b.rot.toMat3();
            const Vec3 h = b.halfExtents;
            for (int i = 0; i < 3; ++i) {
                setComp(ext, i, std::abs(R.m[i][0]) * h.x + std::abs(R.m[i][1]) * h.y + std::abs(R.m[i][2]) * h.z);
            }
        }
        const double eps = cfg_.boundsEpsilon;
        if (std::abs(b.pos.x) + ext.x > half_.x + eps || std::abs(b.pos.y) + ext.y > half_.y + eps ||
            std::abs(b.pos.z) + ext.z > half_.z + eps) {
            ++st.outOfBoundsCount;
        }
    }
    for (const auto& c : contacts_) st.maxPenetration = std::max(st.maxPenetration, -c.sep);
    return st;
}

// ============================================================================
// ThemeQualityController
// ============================================================================
const char* qualityTierName(QualityTier t) {
    switch (t) {
        case QualityTier::Tier0_High: return "Tier0_High";
        case QualityTier::Tier1_Standard: return "Tier1_Standard";
        case QualityTier::Tier2_Fallback: return "Tier2_Fallback";
    }
    return "Unknown";
}

ThemeQualityController::ThemeQualityController(const ThemeQualityConfig& cfg) : cfg_(cfg) {
    cfg_.highHz = clampVal(cfg_.highHz, 1.0, 1000.0);
    cfg_.emaAlpha = clampVal(cfg_.emaAlpha, 0.001, 1.0);
    cfg_.downgradeFrames = std::max(1, cfg_.downgradeFrames);
    cfg_.upgradeFrames = std::max(1, cfg_.upgradeFrames);
}

void ThemeQualityController::reset(QualityTier initial) {
    tier_ = initial;
    emaMs_ = 0.0;
    hasEma_ = false;
    overCount_ = 0;
    underCount_ = 0;
    cooldown_ = 0.0;
    tierChanges_ = 0;
    lastChanged_ = false;
}

double ThemeQualityController::targetHz() const {
    switch (tier_) {
        case QualityTier::Tier0_High: return cfg_.highHz;
        case QualityTier::Tier1_Standard: return cfg_.standardHz;
        case QualityTier::Tier2_Fallback: return cfg_.fallbackHz;
    }
    return cfg_.standardHz;
}

int ThemeQualityController::substeps() const {
    switch (tier_) {
        case QualityTier::Tier0_High: return cfg_.tier0Substeps;
        case QualityTier::Tier1_Standard: return cfg_.tier1Substeps;
        case QualityTier::Tier2_Fallback: return cfg_.tier2Substeps;
    }
    return cfg_.tier1Substeps;
}

int ThemeQualityController::solverIterations() const {
    switch (tier_) {
        case QualityTier::Tier0_High: return cfg_.tier0Iterations;
        case QualityTier::Tier1_Standard: return cfg_.tier1Iterations;
        case QualityTier::Tier2_Fallback: return cfg_.tier2Iterations;
    }
    return cfg_.tier1Iterations;
}

int ThemeQualityController::bodyCap() const {
    switch (tier_) {
        case QualityTier::Tier0_High: return cfg_.tier0BodyCap;
        case QualityTier::Tier1_Standard: return cfg_.tier1BodyCap;
        case QualityTier::Tier2_Fallback: return cfg_.tier2BodyCap;
    }
    return 0;
}

bool ThemeQualityController::useVatFallback() const {
    return tier_ == QualityTier::Tier2_Fallback && cfg_.allowVatFallback && vatAvailable_;
}

ThemeQualityDecision ThemeQualityController::decision() const {
    ThemeQualityDecision d;
    d.tier = tier_;
    d.targetHz = targetHz();
    d.substeps = substeps();
    d.solverIterations = solverIterations();
    d.bodyCap = bodyCap();
    d.useVatFallback = useVatFallback();
    d.tierChanged = lastChanged_;
    return d;
}

ThemeQualityDecision ThemeQualityController::update(double frameMs, ThermalState thermal, double dt, bool batteryLow) {
    lastChanged_ = false;
    if (!std::isfinite(dt) || dt < 0.0) dt = 0.0;
    if (std::isfinite(frameMs) && frameMs >= 0.0) {
        if (!hasEma_) { emaMs_ = frameMs; hasEma_ = true; }
        else emaMs_ += cfg_.emaAlpha * (frameMs - emaMs_);
    }
    if (cooldown_ > 0.0) cooldown_ = std::max(0.0, cooldown_ - dt);

    const QualityTier before = tier_;
    int tierIdx = static_cast<int>(tier_);

    // Thermal / battery floor: minimum tier allowed.
    int floorTier = 0;
    if (thermal == ThermalState::Serious || batteryLow) floorTier = 1;
    if (thermal == ThermalState::Critical) floorTier = 2;

    if (tierIdx < floorTier) {
        tierIdx = floorTier;  // thermal pressure drops immediately (no oscillation: floor only releases after cooldown)
        overCount_ = 0;
        underCount_ = 0;
    } else {
        const double budgetMs = 1000.0 / targetHz();
        const bool overloaded = hasEma_ && emaMs_ > cfg_.downgradeLoad * budgetMs;
        const bool headroom = hasEma_ && emaMs_ < cfg_.upgradeLoad * budgetMs;
        if (overloaded) { ++overCount_; underCount_ = 0; } 
        else if (headroom) { ++underCount_; overCount_ = 0; }
        else { overCount_ = 0; underCount_ = 0; }

        if (cooldown_ <= 0.0) {
            if (overCount_ >= cfg_.downgradeFrames && tierIdx < 2) {
                ++tierIdx;
                overCount_ = 0;
            } else if (underCount_ >= cfg_.upgradeFrames && tierIdx > floorTier &&
                       thermal != ThermalState::Serious && thermal != ThermalState::Critical && !batteryLow) {
                // Upgrade one tier only if the load would also fit the higher tier's budget.
                const double higherHz = tierIdx == 2 ? cfg_.standardHz : cfg_.highHz;
                if (emaMs_ < cfg_.upgradeLoad * 1000.0 / higherHz || tierIdx == 2) {
                    // For tier2 -> tier1 the fallback budget is larger; require headroom vs tier1 budget.
                    if (emaMs_ < cfg_.upgradeLoad * 1000.0 / higherHz) {
                        --tierIdx;
                        underCount_ = 0;
                    }
                }
            }
        }
    }

    if (tierIdx != static_cast<int>(before)) {
        tier_ = static_cast<QualityTier>(tierIdx);
        cooldown_ = cfg_.cooldownSec;
        ++tierChanges_;
        lastChanged_ = true;
        overCount_ = 0;
        underCount_ = 0;
    }
    return decision();
}

void ThemeQualityController::apply(ThemeRigid3DWorld& world) const {
    world.setSolverQuality(substeps(), solverIterations());
    world.setActiveBodyCap(bodyCap());
    world.setVatPlayback(useVatFallback());
}

} // namespace mphys
