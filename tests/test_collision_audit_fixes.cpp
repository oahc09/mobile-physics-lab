#include "mphys/cloth3d.hpp"
#include "mphys/collision.hpp"
#include "mphys/collision3d.hpp"
#include "mphys/rigid_body.hpp"
#include "mphys/simd_neon.hpp"
#include "mphys/solvers.hpp"
#include "mphys/test_framework.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace mphys;

namespace {

bool withinTol(double err, double tol) {
    return std::isfinite(err) && err <= tol;
}

double distToCapsule(const Capsule3Df& c, float x, float y, float z) {
    const double abx = double(c.bx) - c.ax;
    const double aby = double(c.by) - c.ay;
    const double abz = double(c.bz) - c.az;
    const double l2 = abx * abx + aby * aby + abz * abz;
    double t = (l2 > 1e-12) ? ((x - c.ax) * abx + (y - c.ay) * aby + (z - c.az) * abz) / l2 : 0.0;
    t = std::max(0.0, std::min(1.0, t));
    const double dx = x - (c.ax + abx * t);
    const double dy = y - (c.ay + aby * t);
    const double dz = z - (c.az + abz * t);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

bool finiteParticle(const ParticleSoA& p, int i) {
    return std::isfinite(p.px[i]) && std::isfinite(p.py[i]) && std::isfinite(p.pz[i]);
}

void runAvbd(TestSuite& suite) {
    auto simulate = [](ISolver& solver, std::vector<RigidBody2D> bodies, int steps) {
        solver.setGravity({0.0, 0.0});
        std::vector<RevoluteJoint2D> joints;
        for (int s = 0; s < steps; ++s) solver.step(bodies, joints, {}, 1.0 / 60.0);
        return bodies;
    };

    // Circle vs circle corner gap: AABB corners overlap, circles do not.
    {
        auto a = RigidBody2D::makeCircle(1.0, 1.0, 0.0, 0.0);
        a.isStatic = true;
        auto b = RigidBody2D::makeCircle(1.0, 1.0, 1.5, 1.5);
        std::vector<RigidBody2D> bodies{a, b};
        const auto boxes = collideBoxes(0, bodies[0], 1, bodies[1]);
        const auto shapes = collideBodies(0, bodies[0], 1, bodies[1]);
        AVBDSolver avbd;
        auto out = simulate(avbd, bodies, 8);
        const double moved = std::hypot(out[1].x - 1.5, out[1].y - 1.5);
        suite.check("AVBD circle-circle corner gap is not a collision",
                    !boxes.empty() && shapes.empty() && withinTol(moved, 1e-9),
                    "boxContacts=" + std::to_string(boxes.size()) +
                        " shapeContacts=" + std::to_string(shapes.size()) +
                        " moved=" + fmtDouble(moved, 8));
    }

    // Circle vs box corner gap.
    {
        auto box = RigidBody2D::makeBox(2.0, 2.0, 1.0, 0.0, 0.0);
        box.isStatic = true;
        auto cir = RigidBody2D::makeCircle(0.5, 1.0, 1.45, 1.45);
        std::vector<RigidBody2D> bodies{box, cir};
        const auto boxes = collideBoxes(0, bodies[0], 1, bodies[1]);
        const auto shapes = collideBodies(0, bodies[0], 1, bodies[1]);
        AVBDSolver avbd;
        auto out = simulate(avbd, bodies, 8);
        const double moved = std::hypot(out[1].x - 1.45, out[1].y - 1.45);
        suite.check("AVBD circle-box corner gap is not a collision",
                    !boxes.empty() && shapes.empty() && withinTol(moved, 1e-9),
                    "boxContacts=" + std::to_string(boxes.size()) +
                        " shapeContacts=" + std::to_string(shapes.size()) +
                        " moved=" + fmtDouble(moved, 8));
    }

    // RoundedRect vs box corner gap. Outer half-extents 1, corner radius 0.3.
    {
        auto rr = RigidBody2D::makeRoundedRect(2.0, 2.0, 0.3, 1.0, 0.0, 0.0);
        rr.isStatic = true;
        auto box = RigidBody2D::makeBox(0.6, 0.6, 1.0, 1.25, 1.25);
        std::vector<RigidBody2D> bodies{rr, box};
        const auto boxes = collideBoxes(0, bodies[0], 1, bodies[1]);
        const auto shapes = collideBodies(0, bodies[0], 1, bodies[1]);
        AVBDSolver avbd;
        auto out = simulate(avbd, bodies, 8);
        const double moved = std::hypot(out[1].x - 1.25, out[1].y - 1.25);
        suite.check("AVBD rounded-rect-box corner gap is not a collision",
                    shapes.empty() && withinTol(moved, 1e-6),
                    "boxContacts=" + std::to_string(boxes.size()) +
                        " shapeContacts=" + std::to_string(shapes.size()) +
                        " moved=" + fmtDouble(moved, 8));
    }

    // True circle-circle overlap must be resolved.
    {
        auto a = RigidBody2D::makeCircle(1.0, 1.0, 0.0, 0.0);
        a.isStatic = true;
        auto b = RigidBody2D::makeCircle(1.0, 1.0, 1.2, 0.0);
        std::vector<RigidBody2D> bodies{a, b};
        const auto shapes = collideBodies(0, bodies[0], 1, bodies[1]);
        AVBDSolver avbd;
        auto out = simulate(avbd, bodies, 30);
        const double dist = std::hypot(out[1].x - out[0].x, out[1].y - out[0].y);
        suite.check("AVBD circle-circle true overlap is detected and separated",
                    !shapes.empty() && std::isfinite(dist) && dist > 1.2 + 0.2,
                    "shapeContacts=" + std::to_string(shapes.size()) +
                        " dist=" + fmtDouble(dist, 5));
    }

    // True circle-box overlap.
    {
        auto box = RigidBody2D::makeBox(2.0, 2.0, 1.0, 0.0, 0.0);
        box.isStatic = true;
        auto cir = RigidBody2D::makeCircle(0.5, 1.0, 1.2, 0.0);
        std::vector<RigidBody2D> bodies{box, cir};
        const auto shapes = collideBodies(0, bodies[0], 1, bodies[1]);
        AVBDSolver avbd;
        auto out = simulate(avbd, bodies, 30);
        suite.check("AVBD circle-box true overlap is detected and pushed out",
                    !shapes.empty() && std::isfinite(out[1].x) && out[1].x > 1.35,
                    "shapeContacts=" + std::to_string(shapes.size()) +
                        " x=" + fmtDouble(out[1].x, 5));
    }
}

bool separatedAfterPush(const ConvexPoly2D& A, ConvexPoly2D B, const CollisionResult& r) {
    for (auto& v : B.verts) v = v + r.normal * (r.depth + 1e-6);
    return !satCollide(A, B).colliding;
}

void runSat(TestSuite& suite) {
    auto small = makeBoxPoly({0.0, 0.0}, 0.5, 0.5);   // width 1
    auto big = makeBoxPoly({0.0, 0.0}, 2.0, 2.0);     // width 4
    auto r = satCollide(small, big);
    suite.check("SAT containment: width-1 box inside width-4 box has depth 2.5 (not 1.0)",
                r.colliding && withinTol(std::abs(r.depth - 2.5), 1e-9) &&
                    withinTol(std::abs(r.normal.len() - 1.0), 1e-9),
                "depth=" + fmtDouble(r.depth, 6) + " n=(" + fmtDouble(r.normal.x, 4) + "," +
                    fmtDouble(r.normal.y, 4) + ")");
    suite.check("SAT containment: translating B by depth along normal separates the boxes",
                r.colliding && separatedAfterPush(small, big, r),
                "depth=" + fmtDouble(r.depth, 6));

    auto bigShift = makeBoxPoly({0.3, 0.0}, 2.0, 2.0);
    auto r2 = satCollide(small, bigShift);
    // A [-0.5,0.5], B [-1.7,2.3]: exit +x costs 2.2, exit -x costs 2.8.
    suite.check("SAT offset containment picks the shorter exit (depth 2.2, normal +X)",
                r2.colliding && withinTol(std::abs(r2.depth - 2.2), 1e-9) &&
                    withinTol((r2.normal - Vec2{1.0, 0.0}).len(), 1e-9) &&
                    separatedAfterPush(small, bigShift, r2),
                "depth=" + fmtDouble(r2.depth, 6) + " n=(" + fmtDouble(r2.normal.x, 4) + "," +
                    fmtDouble(r2.normal.y, 4) + ")");

    auto bigLeft = makeBoxPoly({-0.3, 0.0}, 2.0, 2.0);
    auto r3 = satCollide(small, bigLeft);
    suite.check("SAT offset containment on the other side exits along -X (depth 2.2)",
                r3.colliding && withinTol(std::abs(r3.depth - 2.2), 1e-9) &&
                    withinTol((r3.normal - Vec2{-1.0, 0.0}).len(), 1e-9) &&
                    separatedAfterPush(small, bigLeft, r3),
                "depth=" + fmtDouble(r3.depth, 6) + " n=(" + fmtDouble(r3.normal.x, 4) + "," +
                    fmtDouble(r3.normal.y, 4) + ")");

    auto swapped = satCollide(bigShift, small);
    suite.check("SAT swapped containment keeps depth and reverses the normal",
                swapped.colliding && withinTol(std::abs(swapped.depth - 2.2), 1e-9) &&
                    withinTol((swapped.normal + r2.normal).len(), 1e-9) &&
                    separatedAfterPush(bigShift, small, swapped),
                "depth=" + fmtDouble(swapped.depth, 6));

    // Partial overlap must keep the historical intersection depth.
    auto pA = makeBoxPoly({0.0, 0.0}, 1.0, 1.0);
    auto pB = makeBoxPoly({1.6, 0.0}, 1.0, 1.0);
    auto rp = satCollide(pA, pB);
    suite.check("SAT partial overlap depth stays the intersection length (0.4) along +X",
                rp.colliding && withinTol(std::abs(rp.depth - 0.4), 1e-9) &&
                    withinTol((rp.normal - Vec2{1.0, 0.0}).len(), 1e-9) &&
                    separatedAfterPush(pA, pB, rp),
                "depth=" + fmtDouble(rp.depth, 6));
}

void checkEpaHit(TestSuite& suite, const std::string& name, const CollisionResult3D& r,
                 double expectedDepth, double depthTol, const Vec3* expectedNormal) {
    const double nlen = r.normal.len();
    bool ok = r.colliding && std::isfinite(r.depth) && r.depth > 0.0 &&
              std::isfinite(nlen) && std::abs(nlen - 1.0) < 1e-6;
    if (expectedDepth >= 0.0) ok = ok && withinTol(std::abs(r.depth - expectedDepth), depthTol);
    if (expectedNormal) ok = ok && withinTol((r.normal - *expectedNormal).len(), 2e-2);
    suite.check(name, ok,
                "colliding=" + std::to_string(r.colliding ? 1 : 0) +
                    " depth=" + fmtDouble(r.depth, 6) +
                    " n=(" + fmtDouble(r.normal.x, 4) + "," + fmtDouble(r.normal.y, 4) + "," +
                    fmtDouble(r.normal.z, 4) + ")");
}

void runEpa(TestSuite& suite) {
    Sphere3D a({0.0, 0.0, 0.0}, 1.0);
    Sphere3D same({0.0, 0.0, 0.0}, 1.0);
    auto conc = gjkEpaCollide3D(a, same);
    checkEpaHit(suite, "EPA concentric equal spheres report intersection with depth ~2",
                conc, 2.0, 1e-3, nullptr);

    const double offsets[] = {0.05, 0.25, 0.6, 1.0, 1.4, 1.8};
    for (double d : offsets) {
        Vec3 delta{d, 0.3 * d, 0.2 * d};
        Sphere3D b(delta, 1.0);
        const double dist = delta.len();
        auto r = gjkEpaCollide3D(a, b);
        Vec3 expectN = delta * (1.0 / dist);
        const bool gjk = gjkIntersect3D(a, b);
        checkEpaHit(suite, "EPA offset spheres d=" + fmtDouble(d, 2) + " stay intersecting",
                    r, 2.0 - dist, 2e-3, &expectN);
        suite.check("EPA offset spheres d=" + fmtDouble(d, 2) + " agree with GJK intersection",
                    gjk && r.colliding, gjk ? "gjk hit" : "gjk miss");
    }

    Sphere3D sep({3.0, 0.0, 0.0}, 0.5);
    auto rs = gjkEpaCollide3D(a, sep);
    suite.check("EPA separated spheres remain non-intersecting",
                !rs.colliding && !gjkIntersect3D(a, sep), "no false positive");

    OBB3D box{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, Quat::identity()};
    Sphere3D onFace({1.25, 0.0, 0.0}, 0.5); // depth = 1.5 - 1.25 = 0.25
    auto rb = gjkEpaCollide3D(box, onFace);
    Vec3 nx{1.0, 0.0, 0.0};
    checkEpaHit(suite, "EPA box-sphere face overlap reports depth 0.25", rb, 0.25, 1e-3, &nx);

    Sphere3D inside({0.1, -0.05, 0.02}, 0.4);
    auto rin = gjkEpaCollide3D(box, inside);
    checkEpaHit(suite, "EPA sphere contained in box reports positive depth", rin, -1.0, 0.0, nullptr);

    CapsuleShape3D c1({-0.6, 0.0, 0.0}, {0.6, 0.0, 0.0}, 0.4);
    CapsuleShape3D c2({0.0, 0.35, -0.5}, {0.0, 0.35, 0.5}, 0.4);
    auto rc = gjkEpaCollide3D(c1, c2);
    checkEpaHit(suite, "EPA crossing capsules report intersection", rc, -1.0, 0.0, nullptr);

    CapsuleShape3D c3({0.0, 0.0, -0.7}, {0.0, 0.0, 0.7}, 0.35);
    CapsuleShape3D c4({0.2, 0.1, 0.0}, {0.2, 0.1, 0.0}, 0.35); // degenerate capsule = sphere
    auto rc2 = gjkEpaCollide3D(c3, c4);
    checkEpaHit(suite, "EPA capsule-capsule (one degenerate) reports intersection", rc2, -1.0, 0.0, nullptr);
}

void runCapsule(TestSuite& suite) {
    struct Case {
        const char* name;
        Capsule3Df cap;
        float px, py, pz;
    };
    const Case cases[] = {
        {"horizontal midpoint", {-1, 0, 0, 1, 0, 0, 0.5f}, 0, 0, 0},
        {"vertical Y midpoint", {0, -1, 0, 0, 1, 0, 0.5f}, 0, 0, 0},
        {"vertical Z midpoint", {0, 0, -1, 0, 0, 1, 0.5f}, 0, 0, 0},
        {"vertical Z endpoint A", {0, 0, -1, 0, 0, 1, 0.5f}, 0, 0, -1},
        {"vertical Z endpoint B", {0, 0, -1, 0, 0, 1, 0.5f}, 0, 0, 1},
        {"diagonal midpoint", {-1, -1, -1, 1, 1, 1, 0.5f}, 0, 0, 0},
        {"diagonal endpoint", {-1, -1, -1, 1, 1, 1, 0.5f}, -1, -1, -1},
        {"degenerate sphere center", {0.2f, -0.3f, 0.4f, 0.2f, -0.3f, 0.4f, 0.5f}, 0.2f, -0.3f, 0.4f},
    };

    for (const auto& cs : cases) {
        ParticleSoA ps, pn;
        ps.resize(1);
        pn.resize(1);
        ps.px[0] = pn.px[0] = cs.px;
        ps.py[0] = pn.py[0] = cs.py;
        ps.pz[0] = pn.pz[0] = cs.pz;
        ps.invM[0] = pn.invM[0] = 1.0f;
        solveCapsulePushoutScalar(ps, cs.cap);
        solveCapsulePushoutNeon(pn, cs.cap);
        const double ds = distToCapsule(cs.cap, ps.px[0], ps.py[0], ps.pz[0]);
        const double dn = distToCapsule(cs.cap, pn.px[0], pn.py[0], pn.pz[0]);
        const double parity = std::sqrt(double(ps.px[0] - pn.px[0]) * (ps.px[0] - pn.px[0]) +
                                        double(ps.py[0] - pn.py[0]) * (ps.py[0] - pn.py[0]) +
                                        double(ps.pz[0] - pn.pz[0]) * (ps.pz[0] - pn.pz[0]));
        const bool ok = finiteParticle(ps, 0) && finiteParticle(pn, 0) &&
                        ds >= double(cs.cap.radius) - 1e-5 &&
                        dn >= double(cs.cap.radius) - 1e-5 &&
                        withinTol(parity, 1e-5);
        suite.check(std::string("Capsule axis push-out: ") + cs.name,
                    ok,
                    "scalarDist=" + fmtDouble(ds, 6) + " neonDist=" + fmtDouble(dn, 6) +
                        " parity=" + fmtDouble(parity, 8));
    }

    // Extended cloth collider: query on a vertical capsule axis must land on the surface.
    {
        Cloth3DConfig cfg;
        cfg.rows = 2;
        cfg.cols = 2;
        cfg.enableCapsule = false;
        Cloth3DSim sim(cfg, Capsule3Df{});
        ClothCollider3D col;
        col.type = ClothColliderType::Capsule;
        col.ax = 0; col.ay = 0; col.az = -1;
        col.bx = 0; col.by = 0; col.bz = 1;
        col.radius = 0.5f;
        const int id = sim.addCollider(col);
        const double sd = sim.colliderSignedDistance(id, 0.0f, 0.0f, 0.0f);
        suite.check("Extended capsule collider reports a point on the Z axis as inside",
                    std::isfinite(sd) && sd < 0.0,
                    "sd=" + fmtDouble(sd, 6));
    }
}

void runNanAndBackend(TestSuite& suite) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    suite.check("NaN error is rejected by finite tolerance check",
                !withinTol(nan, 1e-4) && !withinTol(inf, 1e-4) && withinTol(0.0, 1e-4) &&
                    withinTol(1e-4, 1e-4) && !withinTol(1.1e-4, 1e-4),
                "NaN and Inf fail; finite values within tolerance pass");

    // A max-reduction that ignores NaN would leave the accumulator at 0.
    double maxDiff = 0.0;
    bool finite = true;
    const double samples[] = {0.0, nan, 1e-8};
    for (double v : samples) {
        if (!std::isfinite(v)) finite = false;
        if (v > maxDiff) maxDiff = v;
    }
    suite.check("NaN hidden by a max-reduction is still reported as failure",
                !finite && maxDiff < 1e-4,
                "accumulator stayed " + fmtDouble(maxDiff, 8) + " but finite flag is false");

    if (kHasArmNeon) {
        std::cout << "  [INFO] backend=ARM-NEON\n";
    } else {
        std::cout << "  [INFO] backend=scalar-fallback (non-ARM host; real NEON requires arm64 target)\n";
    }
    suite.check("NEON backend mode is reported explicitly",
                true,
                kHasArmNeon ? "backend=ARM-NEON" : "backend=scalar-fallback");
}

} // namespace

int main() {
    TestSuite suite("collision_audit_fixes");
    runAvbd(suite);
    runSat(suite);
    runEpa(suite);
    runCapsule(suite);
    runNanAndBackend(suite);
    std::cout << "collision_audit_fixes: " << suite.passedCount() << "/" << suite.totalCount() << "\n";
    return suite.allPassed() ? 0 : 1;
}
