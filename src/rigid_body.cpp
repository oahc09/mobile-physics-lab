#include "mphys/rigid_body.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

RigidBody2D RigidBody2D::makeBox(double sx, double sy, double density,
                                 double x, double y, double th) {
    RigidBody2D b;
    b.x = x;
    b.y = y;
    b.th = th;
    b.hx = sx * 0.5;
    b.hy = sy * 0.5;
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

} // namespace

std::vector<Contact2D> collideBoxes(int idxA, const RigidBody2D& A,
                                    int idxB, const RigidBody2D& B) {
    Vec2 hA{A.hx, A.hy};
    Vec2 hB{B.hx, B.hy};
    Vec2 posA{A.x, A.y};
    Vec2 posB{B.x, B.y};

    Vec2 dp = posB - posA;
    Vec2 dA = rotate2D(-A.th, dp);
    Vec2 dB = rotate2D(-B.th, dp);

    double rel = B.th - A.th;
    double cc = std::cos(rel);
    double ss = std::sin(rel);
    double a00 = std::abs(cc), a01 = std::abs(ss);
    double a10 = std::abs(ss), a11 = std::abs(cc);

    // Face separations
    double faceAx = std::abs(dA.x) - hA.x - (a00 * hB.x + a01 * hB.y);
    if (faceAx > kContactMargin) return {};
    double faceAy = std::abs(dA.y) - hA.y - (a10 * hB.x + a11 * hB.y);
    if (faceAy > kContactMargin) return {};

    double faceBx = std::abs(dB.x) - hB.x - (a00 * hA.x + a10 * hA.y);
    if (faceBx > kContactMargin) return {};
    double faceBy = std::abs(dB.y) - hB.y - (a01 * hA.x + a11 * hA.y);
    if (faceBy > kContactMargin) return {};

    // Choose axis of least penetration
    int axis = 0; // 0: Ax, 1: Ay, 2: Bx, 3: By
    double sep = faceAx;
    Vec2 nA0{std::cos(A.th), std::sin(A.th)};
    Vec2 nA1{-std::sin(A.th), std::cos(A.th)};
    Vec2 nB0{std::cos(B.th), std::sin(B.th)};
    Vec2 nB1{-std::sin(B.th), std::cos(B.th)};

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
        double side = posA.dot(sideN);
        negSide = -side + hA.y;
        posSide =  side + hA.y;
        negEdge = 3;
        posEdge = 1;
        computeIncidentEdge(incident, hB, posB, B.th, frontN);
    } else if (axis == 1) {
        frontN = normal;
        front = posA.dot(frontN) + hA.y;
        sideN = nA0;
        double side = posA.dot(sideN);
        negSide = -side + hA.x;
        posSide =  side + hA.x;
        negEdge = 2;
        posEdge = 4;
        computeIncidentEdge(incident, hB, posB, B.th, frontN);
    } else if (axis == 2) {
        frontN = -normal;
        front = posB.dot(frontN) + hB.x;
        sideN = nB1;
        double side = posB.dot(sideN);
        negSide = -side + hB.y;
        posSide =  side + hB.y;
        negEdge = 3;
        posEdge = 1;
        computeIncidentEdge(incident, hA, posA, A.th, frontN);
    } else {
        frontN = -normal;
        front = posB.dot(frontN) + hB.y;
        sideN = nB0;
        double side = posB.dot(sideN);
        negSide = -side + hB.x;
        posSide =  side + hB.x;
        negEdge = 2;
        posEdge = 4;
        computeIncidentEdge(incident, hA, posA, A.th, frontN);
    }

    ClipVertex clip1[2], clip2[2];
    int np = clipSegmentToLine(clip1, incident, -sideN, negSide, negEdge);
    if (np < 2) return {};
    np = clipSegmentToLine(clip2, clip1, sideN, posSide, posEdge);
    if (np < 2) return {};

    std::vector<Contact2D> out;
    out.reserve(2);
    for (int i = 0; i < 2; ++i) {
        double s = frontN.dot(clip2[i].v) - front;
        if (s <= kContactMargin) {
            Contact2D c;
            c.idxA = idxA;
            c.idxB = idxB;
            c.n = -normal; // Points from B to A
            Vec2 wA, wB;
            if (axis == 0 || axis == 1) {
                wA = clip2[i].v - frontN * s;
                wB = clip2[i].v;
                c.feat = clip2[i].fp;
            } else {
                wA = clip2[i].v;
                wB = clip2[i].v - frontN * s;
                c.feat = {clip2[i].fp.inEdge2, clip2[i].fp.outEdge2,
                          clip2[i].fp.inEdge1, clip2[i].fp.outEdge1};
            }
            c.rA = rotate2D(-A.th, wA - posA);
            c.rB = rotate2D(-B.th, wB - posB);
            out.push_back(c);
        }
    }
    return out;
}

std::vector<Contact2D> generateContacts(const std::vector<RigidBody2D>& bodies,
                                        const std::vector<std::pair<int, int>>& ignorePairs) {
    std::vector<Contact2D> contacts;
    const int n = static_cast<int>(bodies.size());
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const auto& A = bodies[i];
            const auto& B = bodies[j];
            if (A.isStatic && B.isStatic) continue;
            if (isIgnored(i, j, ignorePairs)) continue;

            double dx = B.x - A.x;
            double dy = B.y - A.y;
            double ra = std::hypot(A.hx, A.hy) + kContactMargin;
            double rb = std::hypot(B.hx, B.hy) + kContactMargin;
            double rr = ra + rb;
            if (dx * dx + dy * dy > rr * rr) continue;

            auto pairContacts = collideBoxes(i, A, j, B);
            for (auto& c : pairContacts) contacts.push_back(c);
        }
    }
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
