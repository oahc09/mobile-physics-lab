#include "mphys/rigid3d.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <utility>

namespace mphys {

namespace {

constexpr double kGravity3D = -10.0;
constexpr double kMargin3D = 0.01;
constexpr double kFriction3D = 0.5;
constexpr double kAVBDMargin3D = 0.0005;
constexpr double kPenMin3D = 1.0;
constexpr double kPenMax3D = 1e9;

void computeTangentBasis(const Vec3& n, Vec3& t1, Vec3& t2) {
    Vec3 ref = (std::abs(n.x) < 0.8) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 0.0, 1.0};
    t1 = cross3(n, ref).normalized();
    t2 = cross3(n, t1).normalized();
}

// Small-angle world-space rotation delta from q0 to q1: dTheta ~ 2 * vec(q1 * conj(q0))
Vec3 quatDeltaWorld(const Quat& q0, const Quat& q1) {
    Quat dq = q1 * q0.conjugate();
    double sign = (dq.w < 0.0) ? -1.0 : 1.0;
    return {2.0 * sign * dq.x, 2.0 * sign * dq.y, 2.0 * sign * dq.z};
}

// Clip 3D polygon against half-space: dot(p, planeNormal) <= planeOffset
std::vector<Vec3> clipPolyToPlane(const std::vector<Vec3>& poly,
                                  const Vec3& planeN, double planeOffset) {
    std::vector<Vec3> out;
    if (poly.empty()) return out;
    const size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const Vec3& a = poly[i];
        const Vec3& b = poly[(i + 1) % n];
        double da = a.dot(planeN) - planeOffset;
        double db = b.dot(planeN) - planeOffset;
        if (da <= 0.0) out.push_back(a);
        if ((da <= 0.0 && db > 0.0) || (da > 0.0 && db <= 0.0)) {
            double t = da / (da - db);
            out.push_back(a + (b - a) * t);
        }
    }
    return out;
}

// Generate up to 4 face-clipped contact points between OBB A and OBB B.
// Stored contact normal points from B to A.
void collideOBB3D(int idxA, const RigidBody3D& A,
                  int idxB, const RigidBody3D& B,
                  std::vector<Contact3D>& out) {
    Mat3 RA = A.rot.toMat3();
    Mat3 RB = B.rot.toMat3();
    Vec3 aAxes[3] = {RA.col(0), RA.col(1), RA.col(2)};
    Vec3 bAxes[3] = {RB.col(0), RB.col(1), RB.col(2)};
    double hA[3] = {A.halfExtents.x, A.halfExtents.y, A.halfExtents.z};
    double hB[3] = {B.halfExtents.x, B.halfExtents.y, B.halfExtents.z};

    Vec3 dp = B.pos - A.pos;

    auto projectExtent = [](const Vec3 axes[3], const double h[3], const Vec3& axis) -> double {
        return std::abs(axes[0].dot(axis)) * h[0] +
               std::abs(axes[1].dot(axis)) * h[1] +
               std::abs(axes[2].dot(axis)) * h[2];
    };

    double bestSep = -std::numeric_limits<double>::infinity();
    int bestAxisIdx = -1; // 0..2: A faces, 3..5: B faces
    Vec3 bestNormal{0.0, 1.0, 0.0}; // Points from A to B during SAT

    for (int i = 0; i < 3; ++i) {
        Vec3 ax = aAxes[i];
        double dist = dp.dot(ax);
        if (dist < 0.0) { ax = -ax; dist = -dist; }
        double sep = dist - (hA[i] + projectExtent(bAxes, hB, ax));
        if (sep > kMargin3D) return;
        if (sep > bestSep) {
            bestSep = sep;
            bestAxisIdx = i;
            bestNormal = ax;
        }
    }
    for (int i = 0; i < 3; ++i) {
        Vec3 ax = bAxes[i];
        double dist = dp.dot(ax);
        if (dist < 0.0) { ax = -ax; dist = -dist; }
        double sep = dist - (hB[i] + projectExtent(aAxes, hA, ax));
        if (sep > kMargin3D) return;
        if (sep > bestSep + 1e-4) {
            bestSep = sep;
            bestAxisIdx = 3 + i;
            bestNormal = ax;
        }
    }
    if (bestAxisIdx < 0) return;

    // Reference body vs incident body
    const bool refIsA = (bestAxisIdx < 3);
    const int refFaceAxis = refIsA ? bestAxisIdx : (bestAxisIdx - 3);
    const RigidBody3D& refB = refIsA ? A : B;
    const RigidBody3D& incB = refIsA ? B : A;
    const Vec3* refAxes = refIsA ? aAxes : bAxes;
    const Vec3* incAxes = refIsA ? bAxes : aAxes;
    const double* refH = refIsA ? hA : hB;
    const double* incH = refIsA ? hB : hA;

    // Reference outward normal points from refB toward incB
    Vec3 refN = refIsA ? bestNormal : -bestNormal;
    Vec3 refFaceCenter = refB.pos + refN * refH[refFaceAxis];
    double refPlaneOff = refFaceCenter.dot(refN);

    // Pick incident face most anti-parallel to refN
    int incFaceAxis = 0;
    double minDot = std::numeric_limits<double>::infinity();
    double incSign = 1.0;
    for (int i = 0; i < 3; ++i) {
        double d = incAxes[i].dot(refN);
        if (d < minDot) { minDot = d; incFaceAxis = i; incSign = 1.0; }
        if (-d < minDot) { minDot = -d; incFaceAxis = i; incSign = -1.0; }
    }

    int incU = (incFaceAxis + 1) % 3;
    int incV = (incFaceAxis + 2) % 3;
    Vec3 incCenter = incB.pos + incAxes[incFaceAxis] * (incSign * incH[incFaceAxis]);
    Vec3 uVec = incAxes[incU] * incH[incU];
    Vec3 vVec = incAxes[incV] * incH[incV];

    std::vector<Vec3> poly = {
        incCenter - uVec - vVec,
        incCenter + uVec - vVec,
        incCenter + uVec + vVec,
        incCenter - uVec + vVec
    };

    // Clip incident quad against the 4 side planes of the reference face
    int refU = (refFaceAxis + 1) % 3;
    int refV = (refFaceAxis + 2) % 3;
    poly = clipPolyToPlane(poly,  refAxes[refU],  refB.pos.dot(refAxes[refU]) + refH[refU]);
    poly = clipPolyToPlane(poly, -refAxes[refU], -refB.pos.dot(refAxes[refU]) + refH[refU]);
    poly = clipPolyToPlane(poly,  refAxes[refV],  refB.pos.dot(refAxes[refV]) + refH[refV]);
    poly = clipPolyToPlane(poly, -refAxes[refV], -refB.pos.dot(refAxes[refV]) + refH[refV]);

    // Keep up to 4 deepest contact points
    struct Cand { Vec3 p; double sep; };
    std::vector<Cand> cands;
    for (const auto& pt : poly) {
        double s = pt.dot(refN) - refPlaneOff;
        if (s <= kMargin3D) {
            cands.push_back({pt, s});
        }
    }
    if (cands.size() > 4) {
        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.sep < y.sep; });
        cands.resize(4);
    }

    Vec3 cn = -bestNormal; // Points from B to A
    for (size_t k = 0; k < cands.size(); ++k) {
        Vec3 wA, wB;
        if (refIsA) {
            wA = cands[k].p - refN * cands[k].sep;
            wB = cands[k].p;
        } else {
            wA = cands[k].p;
            wB = cands[k].p - refN * cands[k].sep;
        }
        Contact3D c;
        c.idxA = idxA;
        c.idxB = idxB;
        c.n = cn;
        c.rA = A.rot.conjugate().rotate(wA - A.pos);
        c.rB = B.rot.conjugate().rotate(wB - B.pos);
        // Quantized local anchor key for stable warm-starting
        auto qbin = [](double v) -> uint64_t {
            return static_cast<uint64_t>(static_cast<int>(std::round(v * 20.0)) + 1024) & 0xFFF;
        };
        c.featKey = (static_cast<uint64_t>(bestAxisIdx) << 36) |
                    (qbin(c.rA.x) << 24) | (qbin(c.rA.y) << 12) | qbin(c.rA.z);
        out.push_back(c);
    }
}

} // namespace

RigidBody3D RigidBody3D::makeBox(double sx, double sy, double sz, double density,
                                 const Vec3& pos_, const Quat& rot_) {
    RigidBody3D b;
    b.pos = pos_;
    b.rot = rot_.normalized();
    b.halfExtents = {sx * 0.5, sy * 0.5, sz * 0.5};
    b.mass = sx * sy * sz * density;
    b.isStatic = (density <= 0.0);
    if (b.isStatic) {
        b.invMass = 0.0;
        b.inertiaBody = {0.0, 0.0, 0.0};
        b.invInertiaBody = {0.0, 0.0, 0.0};
    } else {
        b.invMass = 1.0 / b.mass;
        b.inertiaBody = {
            b.mass * (sy * sy + sz * sz) / 12.0,
            b.mass * (sx * sx + sz * sz) / 12.0,
            b.mass * (sx * sx + sy * sy) / 12.0
        };
        b.invInertiaBody = {
            1.0 / b.inertiaBody.x,
            1.0 / b.inertiaBody.y,
            1.0 / b.inertiaBody.z
        };
    }
    return b;
}

void RigidBody3D::stepFreeRotation(double dt) {
    if (isStatic) return;
    // Euler's torque-free equation in body frame: I_b * dw_b/dt = -(w_b x (I_b * w_b))
    // Integrate with midpoint (RK2) in body frame for accurate energy & angular momentum conservation.
    auto bodyAlpha = [&](const Vec3& wb) -> Vec3 {
        Vec3 L{inertiaBody.x * wb.x, inertiaBody.y * wb.y, inertiaBody.z * wb.z};
        Vec3 tau = -cross3(wb, L);
        return {tau.x * invInertiaBody.x, tau.y * invInertiaBody.y, tau.z * invInertiaBody.z};
    };

    Vec3 wb0 = rot.conjugate().rotate(omega);
    Vec3 k1 = bodyAlpha(wb0);
    Vec3 wbMid = wb0 + k1 * (0.5 * dt);
    Vec3 k2 = bodyAlpha(wbMid);
    Vec3 wb1 = wb0 + k2 * dt;

    Quat qMid = rot.integrateOmega(rot.rotate(wb0), 0.5 * dt);
    Vec3 wMidWorld = qMid.rotate(wbMid);
    rot = rot.integrateOmega(wMidWorld, dt);
    omega = rot.rotate(wb1);
}

std::vector<Contact3D> generateContacts3D(const std::vector<RigidBody3D>& bodies) {
    std::vector<Contact3D> contacts;
    const int n = static_cast<int>(bodies.size());
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const auto& A = bodies[i];
            const auto& B = bodies[j];
            if (A.isStatic && B.isStatic) continue;

            double rA = A.halfExtents.len() + kMargin3D;
            double rB = B.halfExtents.len() + kMargin3D;
            if ((B.pos - A.pos).lenSq() > (rA + rB) * (rA + rB)) continue;

            collideOBB3D(i, A, j, B, contacts);
        }
    }
    return contacts;
}

double contactSeparation3D(const std::vector<RigidBody3D>& bodies, const Contact3D& c) {
    const auto& A = bodies[c.idxA];
    const auto& B = bodies[c.idxB];
    Vec3 wA = A.pos + A.rot.rotate(c.rA);
    Vec3 wB = B.pos + B.rot.rotate(c.rB);
    return (wA - wB).dot(c.n);
}

double maxPenetration3D(const std::vector<RigidBody3D>& bodies) {
    double m = 0.0;
    for (const auto& c : generateContacts3D(bodies)) {
        double pen = -contactSeparation3D(bodies, c);
        if (pen > m) m = pen;
    }
    return m;
}

std::vector<RigidBody3D> makeStack3DScene(int layers, double heavyTopRatio) {
    std::vector<RigidBody3D> bs;
    // Ground box top surface at y = 0.0 (center y = -0.5, sy = 1.0)
    bs.push_back(RigidBody3D::makeBox(40.0, 1.0, 40.0, 0.0, {0.0, -0.5, 0.0}));
    for (int i = 0; i < layers; ++i) {
        double dens = (i == layers - 1) ? heavyTopRatio : 1.0;
        bs.push_back(RigidBody3D::makeBox(1.0, 1.0, 1.0, dens, {0.0, 0.5 + static_cast<double>(i), 0.0}));
    }
    return bs;
}

namespace {

double effMass3D(const RigidBody3D& A, const RigidBody3D& B,
                 const Vec3& rA, const Vec3& rB, const Vec3& dir) {
    Vec3 rnA = cross3(rA, dir);
    Vec3 rnB = cross3(rB, dir);
    Mat3 iIA = A.invInertiaWorld();
    Mat3 iIB = B.invInertiaWorld();
    double k = A.invMass + B.invMass + rnA.dot(iIA * rnA) + rnB.dot(iIB * rnB);
    return (k > 1e-12) ? (1.0 / k) : 0.0;
}

void applyImpulse3D(RigidBody3D& A, RigidBody3D& B,
                    const Vec3& rA, const Vec3& rB, const Vec3& P) {
    if (!A.isStatic) {
        A.vel += P * A.invMass;
        A.omega += A.invInertiaWorld() * cross3(rA, P);
    }
    if (!B.isStatic) {
        B.vel -= P * B.invMass;
        B.omega -= B.invInertiaWorld() * cross3(rB, P);
    }
}

Vec3 relVel3D(const RigidBody3D& A, const RigidBody3D& B, const Vec3& rA, const Vec3& rB) {
    Vec3 vA = A.vel + cross3(A.omega, rA);
    Vec3 vB = B.vel + cross3(B.omega, rB);
    return vA - vB;
}

struct CacheKey3D {
    int a, b;
    uint64_t feat;
    bool operator<(const CacheKey3D& o) const {
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        return feat < o.feat;
    }
};

struct CachedImp3D { double pn = 0, pt1 = 0, pt2 = 0; };

void stepTGS3D(std::vector<RigidBody3D>& bodies,
               std::map<CacheKey3D, CachedImp3D>& cache,
               double dt, int substeps, int iters) {
    auto contacts = generateContacts3D(bodies);
    for (auto& c : contacts) {
        auto it = cache.find({c.idxA, c.idxB, c.featKey});
        if (it != cache.end()) {
            c.Pn = it->second.pn;
            c.Pt1 = it->second.pt1;
            c.Pt2 = it->second.pt2;
        }
    }

    const double h = dt / static_cast<double>(substeps);
    const double omega = 2.0 * kPi * 30.0;
    const double zeta = 10.0;
    const double a1 = 2.0 * zeta + omega * h;
    const double a2 = h * omega * a1;
    const double a3 = 1.0 / (1.0 + a2);
    const double ms = a2 * a3;
    const double isc = a3;
    const double br = omega / a1;

    for (int s = 0; s < substeps; ++s) {
        for (auto& b : bodies) {
            if (!b.isStatic) b.vel.y += kGravity3D * h;
        }
        for (auto& c : contacts) {
            auto& A = bodies[c.idxA];
            auto& B = bodies[c.idxB];
            Vec3 rA = A.rot.rotate(c.rA);
            Vec3 rB = B.rot.rotate(c.rB);
            Vec3 t1, t2;
            computeTangentBasis(c.n, t1, t2);
            applyImpulse3D(A, B, rA, rB, c.n * c.Pn + t1 * c.Pt1 + t2 * c.Pt2);
        }

        for (int it = 0; it < iters; ++it) {
            for (auto& c : contacts) {
                auto& A = bodies[c.idxA];
                auto& B = bodies[c.idxB];
                Vec3 rA = A.rot.rotate(c.rA);
                Vec3 rB = B.rot.rotate(c.rB);
                Vec3 t1, t2;
                computeTangentBasis(c.n, t1, t2);

                // Friction (2 tangent axes)
                double maxF = kFriction3D * c.Pn;
                double mt1 = effMass3D(A, B, rA, rB, t1);
                double vt1 = relVel3D(A, B, rA, rB).dot(t1);
                double newPt1 = clampVal(c.Pt1 - mt1 * vt1, -maxF, maxF);
                applyImpulse3D(A, B, rA, rB, t1 * (newPt1 - c.Pt1));
                c.Pt1 = newPt1;

                double mt2 = effMass3D(A, B, rA, rB, t2);
                double vt2 = relVel3D(A, B, rA, rB).dot(t2);
                double newPt2 = clampVal(c.Pt2 - mt2 * vt2, -maxF, maxF);
                applyImpulse3D(A, B, rA, rB, t2 * (newPt2 - c.Pt2));
                c.Pt2 = newPt2;

                // Normal (soft constraint)
                double mn = effMass3D(A, B, rA, rB, c.n);
                double vn = relVel3D(A, B, rA, rB).dot(c.n);
                double sep = contactSeparation3D(bodies, c);
                double bias = (sep > 0.0) ? 0.0 : (br * sep);
                double dPn = -ms * mn * (vn + bias) - isc * c.Pn;
                double newPn = std::max(0.0, c.Pn + dPn);
                applyImpulse3D(A, B, rA, rB, c.n * (newPn - c.Pn));
                c.Pn = newPn;
            }
        }

        for (auto& b : bodies) {
            if (!b.isStatic) {
                b.pos += b.vel * h;
                b.rot = b.rot.integrateOmega(b.omega, h);
            }
        }
    }

    cache.clear();
    for (const auto& c : contacts) {
        cache[{c.idxA, c.idxB, c.featKey}] = {c.Pn, c.Pt1, c.Pt2};
    }
}

void stepXPBD3D(std::vector<RigidBody3D>& bodies, bool& flip,
                double dt, int substeps, int iters) {
    const double h = dt / static_cast<double>(substeps);
    std::vector<Vec3> prevPos(bodies.size());
    std::vector<Quat> prevRot(bodies.size());

    for (int s = 0; s < substeps; ++s) {
        for (size_t i = 0; i < bodies.size(); ++i) {
            prevPos[i] = bodies[i].pos;
            prevRot[i] = bodies[i].rot;
            if (bodies[i].isStatic) continue;
            bodies[i].vel.y += kGravity3D * h;
            bodies[i].pos += bodies[i].vel * h;
            bodies[i].rot = bodies[i].rot.integrateOmega(bodies[i].omega, h);
        }

        auto contacts = generateContacts3D(bodies);
        flip = !flip;
        if (flip) std::reverse(contacts.begin(), contacts.end());
        for (auto& c : contacts) c.ln = 0.0;

        for (int it = 0; it < iters; ++it) {
            for (auto& c : contacts) {
                auto& A = bodies[c.idxA];
                auto& B = bodies[c.idxB];
                Vec3 rA = A.rot.rotate(c.rA);
                Vec3 rB = B.rot.rotate(c.rB);
                double sep = ((A.pos + rA) - (B.pos + rB)).dot(c.n);
                double invW = effMass3D(A, B, rA, rB, c.n);
                if (invW <= 0.0) continue;

                double dl = -sep * invW;
                double nextLn = std::max(0.0, c.ln + dl);
                dl = nextLn - c.ln;
                c.ln = nextLn;

                Vec3 P = c.n * dl;
                if (!A.isStatic) {
                    A.pos += P * A.invMass;
                    Vec3 dThA = A.invInertiaWorld() * cross3(rA, P);
                    A.rot = A.rot.integrateOmega(dThA, 1.0);
                }
                if (!B.isStatic) {
                    B.pos -= P * B.invMass;
                    Vec3 dThB = -(B.invInertiaWorld() * cross3(rB, P));
                    B.rot = B.rot.integrateOmega(dThB, 1.0);
                }
            }
        }

        for (size_t i = 0; i < bodies.size(); ++i) {
            if (bodies[i].isStatic) continue;
            bodies[i].vel = (bodies[i].pos - prevPos[i]) / h;
            bodies[i].omega = quatDeltaWorld(prevRot[i], bodies[i].rot) / h;
        }

        // Velocity-level Coulomb friction
        for (const auto& c : contacts) {
            auto& A = bodies[c.idxA];
            auto& B = bodies[c.idxB];
            Vec3 rA = A.rot.rotate(c.rA);
            Vec3 rB = B.rot.rotate(c.rB);
            Vec3 t1, t2;
            computeTangentBasis(c.n, t1, t2);
            double lim = kFriction3D * c.ln / h;

            double mt1 = effMass3D(A, B, rA, rB, t1);
            double dp1 = clampVal(-relVel3D(A, B, rA, rB).dot(t1) * mt1, -lim, lim);
            applyImpulse3D(A, B, rA, rB, t1 * dp1);

            double mt2 = effMass3D(A, B, rA, rB, t2);
            double dp2 = clampVal(-relVel3D(A, B, rA, rB).dot(t2) * mt2, -lim, lim);
            applyImpulse3D(A, B, rA, rB, t2 * dp2);
        }
    }
}

struct AVBDContact3D {
    Vec3 rA, rB, n, t1, t2;
    uint64_t feat = 0;
    double pen[3] = {kPenMin3D, kPenMin3D, kPenMin3D};
    double lam[3] = {0.0, 0.0, 0.0};
    double JA[3][6] = {};
    double JB[3][6] = {};
    double C0[3] = {0.0, 0.0, 0.0};
};

struct AVBDManifold3D {
    int idxA = -1;
    int idxB = -1;
    std::vector<AVBDContact3D> contacts;
};

void stepAVBD3D(std::vector<RigidBody3D>& bodies,
                std::map<std::pair<int, int>, AVBDManifold3D>& manifolds,
                double dt, int substeps, int iters,
                double beta = 1e5, double alpha = 0.99, double gamma = 0.99) {
    const double h = dt / static_cast<double>(substeps);
    const double invH2 = 1.0 / (h * h);
    const int n = static_cast<int>(bodies.size());

    for (int s = 0; s < substeps; ++s) {
        auto rawAll = generateContacts3D(bodies);
        std::map<std::pair<int, int>, std::vector<Contact3D>> byPair;
        for (const auto& c : rawAll) byPair[{c.idxA, c.idxB}].push_back(c);

        std::map<std::pair<int, int>, AVBDManifold3D> nextM;
        for (const auto& kv : byPair) {
            AVBDManifold3D m;
            m.idxA = kv.first.first;
            m.idxB = kv.first.second;
            const auto& A = bodies[m.idxA];
            const auto& B = bodies[m.idxB];
            auto oldIt = manifolds.find(kv.first);

            for (const auto& rc : kv.second) {
                AVBDContact3D c;
                c.rA = rc.rA;
                c.rB = rc.rB;
                c.n = rc.n;
                computeTangentBasis(c.n, c.t1, c.t2);
                c.feat = rc.featKey;
                if (oldIt != manifolds.end()) {
                    for (const auto& oc : oldIt->second.contacts) {
                        if (oc.feat == c.feat) {
                            for (int r = 0; r < 3; ++r) { c.pen[r] = oc.pen[r]; c.lam[r] = oc.lam[r]; }
                            break;
                        }
                    }
                }
                Vec3 rAw = A.rot.rotate(c.rA);
                Vec3 rBw = B.rot.rotate(c.rB);
                Vec3 dirs[3] = {c.n, c.t1, c.t2};
                Vec3 diff = (A.pos + rAw) - (B.pos + rBw);
                for (int r = 0; r < 3; ++r) {
                    Vec3 rnA = cross3(rAw, dirs[r]);
                    Vec3 rnB = cross3(rBw, dirs[r]);
                    c.JA[r][0] =  dirs[r].x; c.JA[r][1] =  dirs[r].y; c.JA[r][2] =  dirs[r].z;
                    c.JA[r][3] =  rnA.x;     c.JA[r][4] =  rnA.y;     c.JA[r][5] =  rnA.z;
                    c.JB[r][0] = -dirs[r].x; c.JB[r][1] = -dirs[r].y; c.JB[r][2] = -dirs[r].z;
                    c.JB[r][3] = -rnB.x;     c.JB[r][4] = -rnB.y;     c.JB[r][5] = -rnB.z;
                    c.C0[r] = diff.dot(dirs[r]) + (r == 0 ? kAVBDMargin3D : 0.0);
                }
                m.contacts.push_back(c);
            }
            nextM[kv.first] = std::move(m);
        }
        manifolds = std::move(nextM);

        // Warmstart constraints
        for (auto& kv : manifolds) {
            for (auto& c : kv.second.contacts) {
                for (int r = 0; r < 3; ++r) {
                    c.lam[r] *= alpha * gamma;
                    c.pen[r] = clampVal(c.pen[r] * gamma, kPenMin3D, kPenMax3D);
                }
            }
        }

        // Warmstart bodies
        std::vector<Vec3> inertPos(n);
        std::vector<Quat> inertRot(n);
        for (int i = 0; i < n; ++i) {
            auto& b = bodies[i];
            inertPos[i] = b.pos + b.vel * h + (b.isStatic ? Vec3{0, 0, 0} : Vec3{0.0, kGravity3D * h * h, 0.0});
            inertRot[i] = b.isStatic ? b.rot : b.rot.integrateOmega(b.omega, h);
            double accel = (b.vel.y - b.pvy) / h;
            double aw = clampVal(accel * (-1.0) / std::abs(kGravity3D), 0.0, 1.0);
            if (!std::isfinite(aw)) aw = 0.0;

            b.iniPos = b.pos;
            b.iniRot = b.rot;
            if (!b.isStatic) {
                b.pos += b.vel * h + Vec3{0.0, kGravity3D * aw * h * h, 0.0};
                b.rot = b.rot.integrateOmega(b.omega, h);
            }
        }

        auto evalC = [&](const AVBDManifold3D& m, const AVBDContact3D& c, double C_out[3]) {
            const auto& A = bodies[m.idxA];
            const auto& B = bodies[m.idxB];
            Vec3 dpA = A.isStatic ? Vec3{} : (A.pos - A.iniPos);
            Vec3 dqA = A.isStatic ? Vec3{} : quatDeltaWorld(A.iniRot, A.rot);
            Vec3 dpB = B.isStatic ? Vec3{} : (B.pos - B.iniPos);
            Vec3 dqB = B.isStatic ? Vec3{} : quatDeltaWorld(B.iniRot, B.rot);
            double dA[6] = {dpA.x, dpA.y, dpA.z, dqA.x, dqA.y, dqA.z};
            double dB[6] = {dpB.x, dpB.y, dpB.z, dqB.x, dqB.y, dqB.z};
            for (int r = 0; r < 3; ++r) {
                double val = c.C0[r] * (1.0 - alpha);
                for (int k = 0; k < 6; ++k) val += c.JA[r][k] * dA[k] + c.JB[r][k] * dB[k];
                C_out[r] = val;
            }
        };

        for (int it = 0; it < iters; ++it) {
            // Primal 6x6 block descent per body
            for (int bi = 0; bi < n; ++bi) {
                auto& b = bodies[bi];
                if (b.isStatic) continue;

                Mat3 Iw = b.inertiaWorld();
                double lhs[6][6] = {};
                double rhs[6] = {};
                for (int k = 0; k < 3; ++k) lhs[k][k] = b.mass * invH2;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        lhs[3 + r][3 + c] = Iw.m[r][c] * invH2;

                Vec3 dpInert = b.pos - inertPos[bi];
                Vec3 dqInert = quatDeltaWorld(inertRot[bi], b.rot);
                Vec3 angRhs = Iw * dqInert;
                rhs[0] = b.mass * invH2 * dpInert.x;
                rhs[1] = b.mass * invH2 * dpInert.y;
                rhs[2] = b.mass * invH2 * dpInert.z;
                rhs[3] = invH2 * angRhs.x;
                rhs[4] = invH2 * angRhs.y;
                rhs[5] = invH2 * angRhs.z;

                for (const auto& kv : manifolds) {
                    const auto& m = kv.second;
                    if (m.idxA != bi && m.idxB != bi) continue;
                    bool isA = (m.idxA == bi);
                    for (const auto& c : m.contacts) {
                        double C[3];
                        evalC(m, c, C);
                        double fn = std::min(0.0, c.pen[0] * C[0] + c.lam[0]);
                        double fb = std::abs(c.lam[0]) * kFriction3D;
                        double ft1 = clampVal(c.pen[1] * C[1] + c.lam[1], -fb, fb);
                        double ft2 = clampVal(c.pen[2] * C[2] + c.lam[2], -fb, fb);
                        double f[3] = {fn, ft1, ft2};
                        for (int row = 0; row < 3; ++row) {
                            const double* J = isA ? c.JA[row] : c.JB[row];
                            for (int r1 = 0; r1 < 6; ++r1) {
                                rhs[r1] += J[r1] * f[row];
                                for (int c1 = 0; c1 < 6; ++c1) {
                                    lhs[r1][c1] += J[r1] * J[c1] * c.pen[row];
                                }
                            }
                        }
                    }
                }

                double d[6] = {};
                solveNxN<6>(lhs, rhs, d);
                b.pos.x -= d[0];
                b.pos.y -= d[1];
                b.pos.z -= d[2];
                b.rot = b.rot.integrateOmega({-d[3], -d[4], -d[5]}, 1.0);
            }

            // Dual update
            for (auto& kv : manifolds) {
                auto& m = kv.second;
                for (auto& c : m.contacts) {
                    double C[3];
                    evalC(m, c, C);
                    double fn = std::min(0.0, c.pen[0] * C[0] + c.lam[0]);
                    c.lam[0] = fn;
                    double fb = std::abs(fn) * kFriction3D;
                    double ft1 = clampVal(c.pen[1] * C[1] + c.lam[1], -fb, fb);
                    double ft2 = clampVal(c.pen[2] * C[2] + c.lam[2], -fb, fb);
                    c.lam[1] = ft1;
                    c.lam[2] = ft2;
                    if (fn < 0.0) c.pen[0] = std::min(c.pen[0] + beta * std::abs(C[0]), kPenMax3D);
                    if (ft1 > -fb && ft1 < fb) c.pen[1] = std::min(c.pen[1] + beta * std::abs(C[1]), kPenMax3D);
                    if (ft2 > -fb && ft2 < fb) c.pen[2] = std::min(c.pen[2] + beta * std::abs(C[2]), kPenMax3D);
                }
            }
        }

        for (auto& b : bodies) {
            b.pvy = b.vel.y;
            if (!b.isStatic) {
                b.vel = (b.pos - b.iniPos) / h;
                b.omega = quatDeltaWorld(b.iniRot, b.rot) / h;
            }
        }
    }
}

} // namespace


struct Solver3DStepper::Impl {
    Solver3DType type;
    int substeps;
    int iters;
    std::map<CacheKey3D, CachedImp3D> tgsCache;
    std::map<std::pair<int, int>, AVBDManifold3D> avbdManifolds;
    bool xpbdFlip = false;
};

Solver3DStepper::Solver3DStepper(Solver3DType type, int substeps, int iters)
    : impl_(std::make_unique<Impl>()) {
    impl_->type = type;
    impl_->substeps = substeps;
    impl_->iters = iters;
}

Solver3DStepper::~Solver3DStepper() = default;
Solver3DStepper::Solver3DStepper(Solver3DStepper&&) noexcept = default;
Solver3DStepper& Solver3DStepper::operator=(Solver3DStepper&&) noexcept = default;

void Solver3DStepper::reset() {
    impl_->tgsCache.clear();
    impl_->avbdManifolds.clear();
    impl_->xpbdFlip = false;
}

Solver3DType Solver3DStepper::type() const { return impl_->type; }

void Solver3DStepper::step(std::vector<RigidBody3D>& bodies, double dt) {
    if (impl_->type == Solver3DType::TGS)       stepTGS3D(bodies, impl_->tgsCache, dt, impl_->substeps, impl_->iters);
    else if (impl_->type == Solver3DType::XPBD) stepXPBD3D(bodies, impl_->xpbdFlip, dt, impl_->substeps, impl_->iters);
    else                                        stepAVBD3D(bodies, impl_->avbdManifolds, dt, impl_->substeps, impl_->iters);
}

Stack3DBenchResult runStack3DBench(Solver3DType type, int layers, double heavyTopRatio,
                                   int frames, double dt) {
    auto bodies = makeStack3DScene(layers, heavyTopRatio);
    const double idealTop = bodies.back().pos.y;

    Stack3DBenchResult res;
    if (type == Solver3DType::TGS)  res.solverName = "3D TGS (4x2)";
    if (type == Solver3DType::XPBD) res.solverName = "3D XPBD (4x2)";
    if (type == Solver3DType::AVBD) res.solverName = "3D AVBD (4x2)";

    std::map<CacheKey3D, CachedImp3D> tgsCache;
    std::map<std::pair<int, int>, AVBDManifold3D> avbdManifolds;
    bool xpbdFlip = false;

    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < frames; ++f) {
        if (type == Solver3DType::TGS)       stepTGS3D(bodies, tgsCache, dt, 4, 2);
        else if (type == Solver3DType::XPBD) stepXPBD3D(bodies, xpbdFlip, dt, 4, 2);
        else                                 stepAVBD3D(bodies, avbdManifolds, dt, 4, 2);

        double pen = maxPenetration3D(bodies);
        if (pen > res.maxPen) res.maxPen = pen;

        for (size_t i = 1; i < bodies.size(); ++i) {
            res.maxQuatNormErr = std::max(res.maxQuatNormErr, std::abs(bodies[i].rot.norm() - 1.0));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    res.avgFrameMicros = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(frames);

    double finalTilt = 0.0;
    double finalMaxHoriz = 0.0;
    for (size_t i = 1; i < bodies.size(); ++i) {
        finalTilt = std::max(finalTilt, bodies[i].rot.tiltDeg());
        finalMaxHoriz = std::max(finalMaxHoriz, std::hypot(bodies[i].pos.x, bodies[i].pos.z));
    }
    res.topDrop = idealTop - bodies.back().pos.y;
    res.maxTiltDeg = finalTilt;
    res.collapsed = (finalTilt > 20.0) || (finalMaxHoriz > 0.6) || (bodies.back().pos.y < idealTop - 1.0);
    return res;
}

} // namespace mphys
