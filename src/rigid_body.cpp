#include "mphys/rigid_body.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

RigidBody2D RigidBody2D::makeBox(double sx, double sy, double density,
                                 double x, double y, double th) {
    RigidBody2D b;
    b.shape = ShapeType2D::Box;
    b.x = x;
    b.y = y;
    b.th = th;
    b.hx = sx * 0.5;
    b.hy = sy * 0.5;
    b.radius = 0.0;
    b.m = sx * sy * density;
    b.I = b.m * (sx * sx + sy * sy) / 12.0;
    b.isStatic = (density <= 0.0);
    if (b.isStatic) {
        b.im = 0.0;
        b.iI = 0.0;
    } else {
        b.im = 1.0 / b.m;
        b.iI = 1.0 / b.I;
    }
    return b;
}

RigidBody2D RigidBody2D::makeCircle(double radius, double density,
                                    double x, double y, double th) {
    RigidBody2D b;
    b.shape = ShapeType2D::Circle;
    b.x = x;
    b.y = y;
    b.th = th;
    const double r = std::max(1e-4, radius);
    b.radius = r;
    b.hx = r;
    b.hy = r;
    const double area = kPi * r * r;
    b.m = area * density;
    b.I = 0.5 * b.m * r * r;
    b.isStatic = (density <= 0.0);
    if (b.isStatic) {
        b.im = 0.0;
        b.iI = 0.0;
    } else {
        b.im = 1.0 / b.m;
        b.iI = 1.0 / b.I;
    }
    return b;
}

RigidBody2D RigidBody2D::makeRoundedRect(double sx, double sy, double cornerRadius,
                                         double density, double x, double y, double th) {
    RigidBody2D b;
    b.shape = ShapeType2D::RoundedRect;
    b.x = x;
    b.y = y;
    b.th = th;
    b.hx = std::max(1e-4, sx * 0.5);
    b.hy = std::max(1e-4, sy * 0.5);
    const double r = clampVal(cornerRadius, 0.0, std::min(b.hx, b.hy));
    b.radius = r;

    const double a = b.hx - r;
    const double bb = b.hy - r;
    const double area = 4.0 * a * bb + 4.0 * r * (a + bb) + kPi * r * r;

    // Exact second moment of area J = integral(x^2 + y^2 dA) by decomposition:
    // 1. Center rect 2a x 2bb
    const double Jc = (4.0 / 3.0) * a * bb * (a * a + bb * bb);
    // 2. Top + bottom strips: two 2a x r rectangles centered at y = +-(bb + r/2)
    const double yStrip = bb + 0.5 * r;
    const double Jtb = 4.0 * a * r * ((4.0 * a * a + r * r) / 12.0 + yStrip * yStrip);
    // 3. Left + right strips: two r x 2bb rectangles centered at x = +-(a + r/2)
    const double xStrip = a + 0.5 * r;
    const double Jlr = 4.0 * bb * r * ((r * r + 4.0 * bb * bb) / 12.0 + xStrip * xStrip);
    // 4. Four quarter-circles at (+-a, +-bb)
    const double Jcorners = kPi * r * r * (a * a + bb * bb)
                          + (8.0 / 3.0) * r * r * r * (a + bb)
                          + 0.5 * kPi * r * r * r * r;

    b.m = area * density;
    b.I = (Jc + Jtb + Jlr + Jcorners) * density;
    b.isStatic = (density <= 0.0);
    if (b.isStatic) {
        b.im = 0.0;
        b.iI = 0.0;
    } else {
        b.im = 1.0 / b.m;
        b.iI = 1.0 / std::max(1e-12, b.I);
    }
    return b;
}

double RigidBody2D::boundingRadius() const {
    if (shape == ShapeType2D::Circle) return radius;
    if (shape == ShapeType2D::RoundedRect) {
        const double cx = std::max(0.0, hx - radius);
        const double cy = std::max(0.0, hy - radius);
        return std::hypot(cx, cy) + radius;
    }
    return std::hypot(hx, hy);
}

Bounds2D RigidBody2D::computeAABB(double margin) const {
    if (shape == ShapeType2D::Circle) {
        const double r = radius + margin;
        return {x - r, y - r, x + r, y + r};
    }
    const double c = std::abs(std::cos(th));
    const double s = std::abs(std::sin(th));
    if (shape == ShapeType2D::RoundedRect) {
        const double cx = std::max(0.0, hx - radius);
        const double cy = std::max(0.0, hy - radius);
        const double ex = c * cx + s * cy + radius + margin;
        const double ey = s * cx + c * cy + radius + margin;
        return {x - ex, y - ey, x + ex, y + ey};
    }
    const double ex = c * hx + s * hy + margin;
    const double ey = s * hx + c * hy + margin;
    return {x - ex, y - ey, x + ex, y + ey};
}

void RevoluteJoint2D::anchors(const std::vector<RigidBody2D>& bodies,
                              Vec2& pA, Vec2& pB, Vec2& rAw, Vec2& rBw) const {
    if (bodyA < 0) {
        pA = rA;
        rAw = {0.0, 0.0};
    } else {
        const auto& A = bodies[bodyA];
        rAw = rotate2D(A.th, rA);
        pA = {A.x + rAw.x, A.y + rAw.y};
    }
    const auto& B = bodies[bodyB];
    rBw = rotate2D(B.th, rB);
    pB = {B.x + rBw.x, B.y + rBw.y};
}

Vec2 RevoluteJoint2D::error(const std::vector<RigidBody2D>& bodies) const {
    Vec2 pA, pB, rAw, rBw;
    anchors(bodies, pA, pB, rAw, rBw);
    return pA - pB;
}

// ============================================================================
// Broadphase2D (1D Sweep-and-Prune on X-axis, zero alloc after warm-up)
// ============================================================================
void Broadphase2D::reserve(size_t maxBodies, size_t maxPairs) {
    proxies_.reserve(maxBodies);
    pairs_.reserve(maxPairs > 0 ? maxPairs : maxBodies * 8);
}

void Broadphase2D::update(const std::vector<RigidBody2D>& bodies, double margin) {
    const int n = static_cast<int>(bodies.size());
    const double halfMargin = 0.5 * margin;
    proxies_.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const Bounds2D box = bodies[static_cast<size_t>(i)].computeAABB(halfMargin);
        proxies_[static_cast<size_t>(i)] = {i, bodies[static_cast<size_t>(i)].isStatic,
                                            box.minX, box.maxX, box.minY, box.maxY};
    }

    // Insertion sort (zero allocation, fast on small/coherent 2D worlds)
    for (int i = 1; i < n; ++i) {
        Proxy key = proxies_[static_cast<size_t>(i)];
        int j = i - 1;
        while (j >= 0 && proxies_[static_cast<size_t>(j)].minX > key.minX) {
            proxies_[static_cast<size_t>(j + 1)] = proxies_[static_cast<size_t>(j)];
            --j;
        }
        proxies_[static_cast<size_t>(j + 1)] = key;
    }

    pairs_.clear();
    for (int i = 0; i < n; ++i) {
        const Proxy& pa = proxies_[static_cast<size_t>(i)];
        for (int j = i + 1; j < n; ++j) {
            const Proxy& pb = proxies_[static_cast<size_t>(j)];
            if (pb.minX > pa.maxX) break;
            if (pa.isStatic && pb.isStatic) continue;
            if (pa.minY <= pb.maxY && pa.maxY >= pb.minY) {
                const int a = std::min(pa.id, pb.id);
                const int b = std::max(pa.id, pb.id);
                pairs_.push_back({a, b});
            }
        }
    }
}

void Broadphase2D::queryBruteForce(const std::vector<RigidBody2D>& bodies,
                                   double margin,
                                   std::vector<Pair>& out) {
    out.clear();
    const int n = static_cast<int>(bodies.size());
    const double halfMargin = 0.5 * margin;
    for (int i = 0; i < n; ++i) {
        const Bounds2D boxA = bodies[static_cast<size_t>(i)].computeAABB(halfMargin);
        for (int j = i + 1; j < n; ++j) {
            if (bodies[static_cast<size_t>(i)].isStatic &&
                bodies[static_cast<size_t>(j)].isStatic) {
                continue;
            }
            const Bounds2D boxB = bodies[static_cast<size_t>(j)].computeAABB(halfMargin);
            if (boxA.overlaps(boxB)) {
                out.push_back({i, j});
            }
        }
    }
}

namespace {

struct ClipVertex {
    Vec2 v;
    FeatureID fp;
};

int clipSegmentToLine(ClipVertex vOut[2], const ClipVertex vIn[2],
                      const Vec2& normal, double offset, uint8_t clipEdge) {
    int numOut = 0;
    double d0 = normal.dot(vIn[0].v) - offset;
    double d1 = normal.dot(vIn[1].v) - offset;

    if (d0 <= 0.0) vOut[numOut++] = vIn[0];
    if (d1 <= 0.0) vOut[numOut++] = vIn[1];

    if (d0 * d1 < 0.0) {
        double t = d0 / (d0 - d1);
        ClipVertex cv;
        cv.v = vIn[0].v + (vIn[1].v - vIn[0].v) * t;
        if (d0 > 0.0) {
            cv.fp = vIn[0].fp;
            cv.fp.inEdge1 = clipEdge;
            cv.fp.inEdge2 = 0;
        } else {
            cv.fp = vIn[1].fp;
            cv.fp.outEdge1 = clipEdge;
            cv.fp.outEdge2 = 0;
        }
        vOut[numOut++] = cv;
    }
    return numOut;
}

void computeIncidentEdge(ClipVertex c[2], const Vec2& h, const Vec2& pos,
                         double ang, const Vec2& normal) {
    Vec2 n = -rotate2D(-ang, normal);
    Vec2 absN{std::abs(n.x), std::abs(n.y)};

    if (absN.x > absN.y) {
        if (n.x > 0.0) {
            c[0] = {{h.x, -h.y}, {0, 3, 0, 4}};
            c[1] = {{h.x,  h.y}, {0, 4, 0, 1}};
        } else {
            c[0] = {{-h.x,  h.y}, {0, 1, 0, 2}};
            c[1] = {{-h.x, -h.y}, {0, 2, 0, 3}};
        }
    } else {
        if (n.y > 0.0) {
            c[0] = {{ h.x, h.y}, {0, 4, 0, 1}};
            c[1] = {{-h.x, h.y}, {0, 1, 0, 2}};
        } else {
            c[0] = {{-h.x, -h.y}, {0, 2, 0, 3}};
            c[1] = {{ h.x, -h.y}, {0, 3, 0, 4}};
        }
    }
    c[0].v = pos + rotate2D(ang, c[0].v);
    c[1].v = pos + rotate2D(ang, c[1].v);
}

bool isIgnored(int i, int j, const std::vector<std::pair<int, int>>& ignorePairs) {
    for (const auto& p : ignorePairs) {
        if ((p.first == i && p.second == j) || (p.first == j && p.second == i)) {
            return true;
        }
    }
    return false;
}

Vec2 closestPointOnBoxWorld(const Vec2& pWorld, const Vec2& boxPos, double boxTh, const Vec2& h) {
    Vec2 loc = rotate2D(-boxTh, pWorld - boxPos);
    Vec2 clamped{clampVal(loc.x, -h.x, h.x), clampVal(loc.y, -h.y, h.y)};
    return boxPos + rotate2D(boxTh, clamped);
}

void collideCircleCircleInto(int idxA, const RigidBody2D& A,
                             int idxB, const RigidBody2D& B,
                             std::vector<Contact2D>& out) {
    const Vec2 posA{A.x, A.y};
    const Vec2 posB{B.x, B.y};
    const Vec2 d = posA - posB; // B -> A
    const double rSum = A.radius + B.radius;
    const double maxDist = rSum + kContactMargin;
    const double d2 = d.lenSq();
    if (d2 > maxDist * maxDist) return;

    const double dist = std::sqrt(d2);
    const Vec2 n = (dist > 1e-12) ? (d / dist) : Vec2{0.0, 1.0};
    const Vec2 wA = posA - n * A.radius;
    const Vec2 wB = posB + n * B.radius;

    Contact2D c;
    c.idxA = idxA;
    c.idxB = idxB;
    c.n = n;
    c.rA = rotate2D(-A.th, wA - posA);
    c.rB = rotate2D(-B.th, wB - posB);
    c.feat = {1, 0, 1, 0};
    out.push_back(c);
}

// Circle (radius rC) vs CoreBox (half-extents hBox, rounding rBox)
void collideCircleWithBoxLikeInto(int idxCircle, const RigidBody2D& C,
                                  int idxBox, const RigidBody2D& B,
                                  bool circleIsA,
                                  std::vector<Contact2D>& out) {
    const Vec2 pC{C.x, C.y};
    const Vec2 pB{B.x, B.y};
    const double rB = (B.shape == ShapeType2D::RoundedRect) ? B.radius : 0.0;
    const Vec2 hB{std::max(0.0, B.hx - rB), std::max(0.0, B.hy - rB)};
    const double rSum = C.radius + rB;

    const Vec2 cl = rotate2D(-B.th, pC - pB);
    Vec2 ql{clampVal(cl.x, -hB.x, hB.x), clampVal(cl.y, -hB.y, hB.y)};
    const Vec2 diff = cl - ql;
    const double d2 = diff.lenSq();

    Vec2 nLoc{0.0, 1.0};
    if (d2 > 1e-24) {
        const double d = std::sqrt(d2);
        if (d > rSum + kContactMargin) return;
        nLoc = diff / d; // box -> circle
    } else {
        // Circle center is inside core box: push out along nearest face
        const double dx = hB.x - std::abs(cl.x);
        const double dy = hB.y - std::abs(cl.y);
        if (dx < dy) {
            const double sx = (cl.x >= 0.0) ? 1.0 : -1.0;
            ql.x = sx * hB.x;
            nLoc = {sx, 0.0};
        } else {
            const double sy = (cl.y >= 0.0) ? 1.0 : -1.0;
            ql.y = sy * hB.y;
            nLoc = {0.0, sy};
        }
    }

    const Vec2 nBoxToCircle = rotate2D(B.th, nLoc);
    const Vec2 wBox = pB + rotate2D(B.th, ql) + nBoxToCircle * rB;
    const Vec2 wCircle = pC - nBoxToCircle * C.radius;

    Contact2D c;
    if (circleIsA) {
        c.idxA = idxCircle;
        c.idxB = idxBox;
        c.n = nBoxToCircle; // B -> A
        c.rA = rotate2D(-C.th, wCircle - pC);
        c.rB = rotate2D(-B.th, wBox - pB);
        c.feat = {2, 0, 1, 0};
    } else {
        c.idxA = idxBox;
        c.idxB = idxCircle;
        c.n = -nBoxToCircle; // B -> A
        c.rA = rotate2D(-B.th, wBox - pB);
        c.rB = rotate2D(-C.th, wCircle - pC);
        c.feat = {1, 0, 2, 0};
    }
    out.push_back(c);
}

void collideCoreBoxesInto(int idxA, const RigidBody2D& A, const Vec2& hA, double rA,
                          int idxB, const RigidBody2D& B, const Vec2& hB, double rB,
                          std::vector<Contact2D>& out) {
    const double rSum = rA + rB;
    const double margin = rSum + kContactMargin;

    const Vec2 posA{A.x, A.y};
    const Vec2 posB{B.x, B.y};

    const Vec2 dp = posB - posA;
    const Vec2 dA = rotate2D(-A.th, dp);
    const Vec2 dB = rotate2D(-B.th, dp);

    const double rel = B.th - A.th;
    const double cc = std::cos(rel);
    const double ss = std::sin(rel);
    const double a00 = std::abs(cc), a01 = std::abs(ss);
    const double a10 = std::abs(ss), a11 = std::abs(cc);

    const double faceAx = std::abs(dA.x) - hA.x - (a00 * hB.x + a01 * hB.y);
    if (faceAx > margin) return;
    const double faceAy = std::abs(dA.y) - hA.y - (a10 * hB.x + a11 * hB.y);
    if (faceAy > margin) return;
    const double faceBx = std::abs(dB.x) - hB.x - (a00 * hA.x + a10 * hA.y);
    if (faceBx > margin) return;
    const double faceBy = std::abs(dB.y) - hB.y - (a01 * hA.x + a11 * hA.y);
    if (faceBy > margin) return;

    int axis = 0; // 0: Ax, 1: Ay, 2: Bx, 3: By
    double sep = faceAx;
    const Vec2 nA0{std::cos(A.th), std::sin(A.th)};
    const Vec2 nA1{-std::sin(A.th), std::cos(A.th)};
    const Vec2 nB0{std::cos(B.th), std::sin(B.th)};
    const Vec2 nB1{-std::sin(B.th), std::cos(B.th)};

    Vec2 normal = (dA.x > 0.0) ? nA0 : -nA0;

    constexpr double relTol = 0.95;
    constexpr double absTol = 0.01;
    if (faceAy > relTol * sep + absTol * hA.y) {
        axis = 1;
        sep = faceAy;
        normal = (dA.y > 0.0) ? nA1 : -nA1;
    }
    if (faceBx > relTol * sep + absTol * hB.x) {
        axis = 2;
        sep = faceBx;
        normal = (dB.x > 0.0) ? nB0 : -nB0;
    }
    if (faceBy > relTol * sep + absTol * hB.y) {
        axis = 3;
        sep = faceBy;
        normal = (dB.y > 0.0) ? nB1 : -nB1;
    }

    Vec2 frontN, sideN;
    double front = 0.0, negSide = 0.0, posSide = 0.0;
    uint8_t negEdge = 0, posEdge = 0;
    ClipVertex incident[2];

    if (axis == 0) {
        frontN = normal;
        front = posA.dot(frontN) + hA.x;
        sideN = nA1;
        const double side = posA.dot(sideN);
        negSide = -side + hA.y;
        posSide =  side + hA.y;
        negEdge = 3;
        posEdge = 1;
        computeIncidentEdge(incident, hB, posB, B.th, frontN);
    } else if (axis == 1) {
        frontN = normal;
        front = posA.dot(frontN) + hA.y;
        sideN = nA0;
        const double side = posA.dot(sideN);
        negSide = -side + hA.x;
        posSide =  side + hA.x;
        negEdge = 2;
        posEdge = 4;
        computeIncidentEdge(incident, hB, posB, B.th, frontN);
    } else if (axis == 2) {
        frontN = -normal;
        front = posB.dot(frontN) + hB.x;
        sideN = nB1;
        const double side = posB.dot(sideN);
        negSide = -side + hB.y;
        posSide =  side + hB.y;
        negEdge = 3;
        posEdge = 1;
        computeIncidentEdge(incident, hA, posA, A.th, frontN);
    } else {
        frontN = -normal;
        front = posB.dot(frontN) + hB.y;
        sideN = nB0;
        const double side = posB.dot(sideN);
        negSide = -side + hB.x;
        posSide =  side + hB.x;
        negEdge = 2;
        posEdge = 4;
        computeIncidentEdge(incident, hA, posA, A.th, frontN);
    }

    ClipVertex clip1[2], clip2[2];
    int np = clipSegmentToLine(clip1, incident, -sideN, negSide, negEdge);
    if (np >= 2) {
        np = clipSegmentToLine(clip2, clip1, sideN, posSide, posEdge);
    }

    const size_t beforeSize = out.size();
    if (np >= 2) {
        const Vec2 cNormal = -normal; // Points from B to A
        for (int i = 0; i < 2; ++i) {
            const double s = frontN.dot(clip2[i].v) - front;
            if (s <= margin) {
                Contact2D c;
                c.idxA = idxA;
                c.idxB = idxB;
                c.n = cNormal;
                Vec2 wCoreA, wCoreB;
                if (axis == 0 || axis == 1) {
                    wCoreA = clip2[i].v - frontN * s;
                    wCoreB = clip2[i].v;
                    c.feat = clip2[i].fp;
                } else {
                    wCoreA = clip2[i].v;
                    wCoreB = clip2[i].v - frontN * s;
                    c.feat = {clip2[i].fp.inEdge2, clip2[i].fp.outEdge2,
                              clip2[i].fp.inEdge1, clip2[i].fp.outEdge1};
                }
                const Vec2 wA = wCoreA - cNormal * rA;
                const Vec2 wB = wCoreB + cNormal * rB;
                c.rA = rotate2D(-A.th, wA - posA);
                c.rB = rotate2D(-B.th, wB - posB);
                out.push_back(c);
            }
        }
    }

    // Corner-to-corner Voronoi region for rounded shapes when core boxes are separated
    if (out.size() == beforeSize && rSum > 0.0 && sep > 0.0) {
        const Vec2 cornersA[4] = {
            posA + rotate2D(A.th, { hA.x,  hA.y}),
            posA + rotate2D(A.th, {-hA.x,  hA.y}),
            posA + rotate2D(A.th, {-hA.x, -hA.y}),
            posA + rotate2D(A.th, { hA.x, -hA.y})
        };
        const Vec2 cornersB[4] = {
            posB + rotate2D(B.th, { hB.x,  hB.y}),
            posB + rotate2D(B.th, {-hB.x,  hB.y}),
            posB + rotate2D(B.th, {-hB.x, -hB.y}),
            posB + rotate2D(B.th, { hB.x, -hB.y})
        };

        double bestD2 = margin * margin + 1.0;
        Vec2 bestA{0.0, 0.0}, bestB{0.0, 0.0};
        for (int i = 0; i < 4; ++i) {
            const Vec2 qB = closestPointOnBoxWorld(cornersA[i], posB, B.th, hB);
            const double d2 = (cornersA[i] - qB).lenSq();
            if (d2 < bestD2) { bestD2 = d2; bestA = cornersA[i]; bestB = qB; }

            const Vec2 qA = closestPointOnBoxWorld(cornersB[i], posA, A.th, hA);
            const double d2b = (qA - cornersB[i]).lenSq();
            if (d2b < bestD2) { bestD2 = d2b; bestA = qA; bestB = cornersB[i]; }
        }

        if (bestD2 <= margin * margin) {
            const double dist = std::sqrt(bestD2);
            const Vec2 n = (dist > 1e-12) ? ((bestA - bestB) / dist) : (-normal);
            const Vec2 wA = bestA - n * rA;
            const Vec2 wB = bestB + n * rB;
            Contact2D c;
            c.idxA = idxA;
            c.idxB = idxB;
            c.n = n;
            c.rA = rotate2D(-A.th, wA - posA);
            c.rB = rotate2D(-B.th, wB - posB);
            c.feat = {5, 0, 5, 0};
            out.push_back(c);
        }
    }
}

} // namespace

void collideBoxesInto(int idxA, const RigidBody2D& A,
                      int idxB, const RigidBody2D& B,
                      std::vector<Contact2D>& out) {
    collideCoreBoxesInto(idxA, A, {A.hx, A.hy}, 0.0,
                         idxB, B, {B.hx, B.hy}, 0.0, out);
}

void collideBodiesInto(int idxA, const RigidBody2D& A,
                       int idxB, const RigidBody2D& B,
                       std::vector<Contact2D>& out) {
    const bool aCircle = (A.shape == ShapeType2D::Circle) ||
                         (A.shape == ShapeType2D::RoundedRect &&
                          A.hx - A.radius <= 1e-9 && A.hy - A.radius <= 1e-9);
    const bool bCircle = (B.shape == ShapeType2D::Circle) ||
                         (B.shape == ShapeType2D::RoundedRect &&
                          B.hx - B.radius <= 1e-9 && B.hy - B.radius <= 1e-9);

    if (aCircle && bCircle) {
        collideCircleCircleInto(idxA, A, idxB, B, out);
        return;
    }
    if (aCircle && !bCircle) {
        collideCircleWithBoxLikeInto(idxA, A, idxB, B, true, out);
        return;
    }
    if (!aCircle && bCircle) {
        collideCircleWithBoxLikeInto(idxB, B, idxA, A, false, out);
        return;
    }

    const double rA = (A.shape == ShapeType2D::RoundedRect) ? A.radius : 0.0;
    const double rB = (B.shape == ShapeType2D::RoundedRect) ? B.radius : 0.0;
    const Vec2 hA{std::max(0.0, A.hx - rA), std::max(0.0, A.hy - rA)};
    const Vec2 hB{std::max(0.0, B.hx - rB), std::max(0.0, B.hy - rB)};
    collideCoreBoxesInto(idxA, A, hA, rA, idxB, B, hB, rB, out);
}

std::vector<Contact2D> collideBoxes(int idxA, const RigidBody2D& A,
                                    int idxB, const RigidBody2D& B) {
    std::vector<Contact2D> out;
    out.reserve(2);
    collideBoxesInto(idxA, A, idxB, B, out);
    return out;
}

std::vector<Contact2D> collideBodies(int idxA, const RigidBody2D& A,
                                     int idxB, const RigidBody2D& B) {
    std::vector<Contact2D> out;
    out.reserve(2);
    collideBodiesInto(idxA, A, idxB, B, out);
    return out;
}

void generateContactsInto(const std::vector<RigidBody2D>& bodies,
                          const std::vector<std::pair<int, int>>& ignorePairs,
                          std::vector<Contact2D>& out,
                          Broadphase2D* broadphase) {
    out.clear();
    if (broadphase != nullptr) {
        broadphase->update(bodies, kContactMargin);
        for (const auto& pair : broadphase->pairs()) {
            const int i = pair.a;
            const int j = pair.b;
            if (!ignorePairs.empty() && isIgnored(i, j, ignorePairs)) continue;
            collideBodiesInto(i, bodies[static_cast<size_t>(i)],
                              j, bodies[static_cast<size_t>(j)], out);
        }
        return;
    }

    const int n = static_cast<int>(bodies.size());
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const auto& A = bodies[static_cast<size_t>(i)];
            const auto& B = bodies[static_cast<size_t>(j)];
            if (A.isStatic && B.isStatic) continue;
            if (!ignorePairs.empty() && isIgnored(i, j, ignorePairs)) continue;

            const double dx = B.x - A.x;
            const double dy = B.y - A.y;
            const double rr = A.boundingRadius() + B.boundingRadius() + 2.0 * kContactMargin;
            if (dx * dx + dy * dy > rr * rr) continue;

            collideBodiesInto(i, A, j, B, out);
        }
    }
}

std::vector<Contact2D> generateContacts(const std::vector<RigidBody2D>& bodies,
                                        const std::vector<std::pair<int, int>>& ignorePairs) {
    std::vector<Contact2D> contacts;
    generateContactsInto(bodies, ignorePairs, contacts, nullptr);
    return contacts;
}

double contactSeparation(const std::vector<RigidBody2D>& bodies, const Contact2D& c) {
    const auto& A = bodies[c.idxA];
    const auto& B = bodies[c.idxB];
    Vec2 rA = rotate2D(A.th, c.rA);
    Vec2 rB = rotate2D(B.th, c.rB);
    Vec2 d{(A.x + rA.x) - (B.x + rB.x), (A.y + rA.y) - (B.y + rB.y)};
    return d.dot(c.n);
}

double maxPenetration(const std::vector<RigidBody2D>& bodies,
                      const std::vector<std::pair<int, int>>& ignorePairs) {
    double m = 0.0;
    auto contacts = generateContacts(bodies, ignorePairs);
    for (const auto& c : contacts) {
        double pen = -contactSeparation(bodies, c);
        if (pen > m) m = pen;
    }
    return m;
}

double totalMechanicalEnergy(const std::vector<RigidBody2D>& bodies) {
    double E = 0.0;
    for (const auto& b : bodies) {
        if (b.isStatic) continue;
        E += 0.5 * b.m * (b.vx * b.vx + b.vy * b.vy) + 0.5 * b.I * b.w * b.w - b.m * kGravity * b.y;
    }
    return E;
}

} // namespace mphys
