// S2: 6-DoF aerodynamic falling-leaf solver (Andersen-Pesavento-Wang) regression tests.
#include "mphys/falling_leaf.hpp"
#include "mphys/mobile_perf.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/sdf_scene.hpp"
#include "mphys/test_framework.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {
std::atomic<bool> gTrack{false};
std::atomic<long long> gAllocs{0};
} // namespace

#if !defined(__SANITIZE_ADDRESS__)
namespace {
void note() { if (gTrack.load(std::memory_order_relaxed)) gAllocs.fetch_add(1, std::memory_order_relaxed); }
void* countedAlloc(std::size_t n) { note(); return std::malloc(n ? n : 1); }
void (*volatile gFree)(void*) = &std::free;
} // namespace
void* operator new(std::size_t n) { void* p = countedAlloc(n); if (!p) throw std::bad_alloc(); return p; }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    note();
    void* p = nullptr;
    const std::size_t al = std::max(static_cast<std::size_t>(a), sizeof(void*));
    if (posix_memalign(&p, al, n ? n : 1) != 0) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { gFree(p); }
void operator delete[](void* p) noexcept { gFree(p); }
void operator delete(void* p, std::size_t) noexcept { gFree(p); }
void operator delete[](void* p, std::size_t) noexcept { gFree(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { gFree(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { gFree(p); }
void operator delete(void* p, std::align_val_t) noexcept { gFree(p); }
void operator delete[](void* p, std::align_val_t) noexcept { gFree(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { gFree(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { gFree(p); }
#endif

using namespace mphys;

namespace {

std::string f(double v, int p = 4) { return fmtDouble(v, p); }
bool le(double v, double tol) { return std::isfinite(v) && v <= tol; }
bool rel(double a, double b, double tol) { return std::isfinite(a) && std::fabs(a / b - 1.0) <= tol; }
Quat qz(double a) { return Quat::fromAxisAngle({0, 0, 1}, a); }
Quat qx(double a) { return Quat::fromAxisAngle({1, 0, 0}, a); }
void run(FallingLeaves& L, int n, const LeafStep& s = LeafStep{}) { for (int i = 0; i < n; ++i) L.step(s); }

void testAddedMass(TestSuite& t) {
    bool disc = true;
    for (double r : {0.02, 1.0, 3.0}) {
        for (double b : {r, r * (1.0 - 1e-9), r * (1.0 + 1e-7)}) {
            const EllipticAddedMass m = ellipticDiscAddedMass(r, b);
            const double r3 = r * r * r, r5 = r3 * r * r;
            disc = disc && rel(m.broadside, 8.0 / 3.0 * r3, 1e-6) && rel(m.aboutA, 16.0 / 45.0 * r5, 1e-6) &&
                   rel(m.aboutB, 16.0 / 45.0 * r5, 1e-6);
        }
    }
    t.check("added mass: circular disc matches Lamb 8/3 and 16/45", disc, f(ellipticDiscAddedMass(1, 1).broadside, 6));
    const double a = 1.0, b = 1e-4;
    const EllipticAddedMass m = ellipticDiscAddedMass(a, b);
    const EllipticAddedMass s = ellipticDiscAddedMass(b, a);
    t.check("added mass: long strip limit",
            rel(m.broadside, 4.0 / 3.0 * kPi * a * b * b, 1e-5) && rel(m.aboutA, 2.0 / 15.0 * kPi * a * b * b * b * b, 1e-5) &&
                rel(m.aboutB, 4.0 / 15.0 * kPi * a * a * a * b * b, 1e-5) && s.aboutA == m.aboutB && s.aboutB == m.aboutA);
}

void testDrag(TestSuite& t) {
    const LeafSpec leaf = LeafSpec::camphor();
    LeafSpec edge = leaf;
    edge.normalDrag = leaf.edgeDrag;
    for (int k = 0; k < 3; ++k) {
        const Vec3 down = k == 0 ? Vec3{0, -1, 0} : k == 1 ? Vec3{1, 0, 0} : Vec3{0, 0, -1};
        FallingLeaves L(leaf, 1);
        L.add({0, 0, 0});
        LeafStep s;
        s.gravity = down * 9.81;
        run(L, 180, s);
        const double v = L.velocity(0).dot(down);
        const double expect = (k == 0 ? leaf : edge).terminalSpeed();
        t.check(std::string("drag: terminal speed ") + (k == 0 ? "broadside" : k == 1 ? "along length" : "along width"),
                rel(v, expect, 2e-3) && L.spin(0).len() == 0.0, f(v) + " vs " + f(expect));
    }
    FallingLeaves L(leaf, 1);
    L.add({0, 0, 0});
    LeafStep s;
    s.dt = 1e-4f;
    L.step(s);
    const double a = 0.045, b = 0.021;
    const double mass = 1.0 + 1.2 / 0.14 * ellipticDiscAddedMass(a, b).broadside / (kPi * a * b);
    t.check("added mass slows the initial acceleration", rel(-L.velocity(0).y, 9.81e-4 / mass, 2e-3), f(-L.velocity(0).y, 7));

    // Angular damping removes spin.
    FallingLeaves D(LeafSpec::maple(), 1);
    D.add({0, 0, 0}, {}, Quat::identity(), 1.0f, {0, 0, 20});
    LeafStep z;
    z.gravity = {0, 0, 0};
    run(D, 60, z);
    LeafSpec none = LeafSpec::maple();
    none.angularDamping = 0.0f;
    FallingLeaves N(none, 1);
    N.add({0, 0, 0}, {}, Quat::identity(), 1.0f, {0, 0, 20});
    run(N, 60, z);
    t.check("angular damping decays free spin", le(D.spin(0).len(), 5.0) && N.spin(0).len() > 19.0,
            f(D.spin(0).len()) + " vs undamped " + f(N.spin(0).len()));
}

void testLift(TestSuite& t) {
    // Rotational lift deflects a spinning plate sideways.
    LeafSpec on = LeafSpec::maple();
    on.translationalLift = 0.0f;
    LeafSpec off = on;
    off.spinLift = 0.0f;
    auto lateral = [](const LeafSpec& spec) {
        FallingLeaves L(spec, 1);
        L.add({0, 0, 0}, {0, -1, 0}, Quat::identity(), 1.0f, {0, 0, 30});
        LeafStep s;
        s.gravity = {0, 0, 0};
        s.dt = 0.002f;
        s.substeps = 1;
        L.step(s);
        return L.velocity(0).x;
    };
    const double dOn = lateral(on), dOff = lateral(off);
    t.check("rotational lift deflects a spinning plate", std::fabs(dOn - dOff) > 1e-3, f(dOn - dOff, 6));

    // Translational circulation turns the relative velocity toward the plate plane.
    LeafSpec tl = off;
    tl.translationalLift = 1.0f;
    auto normalShare = [](const LeafSpec& spec) {
        FallingLeaves L(spec, 1);
        L.add({0, 0, 0}, {1.0, -1.0, 0});
        LeafStep s;
        s.gravity = {0, 0, 0};
        s.dt = 0.002f;
        s.substeps = 1;
        L.step(s);
        const Vec3 u = L.orientation(0).conjugate().rotate(L.velocity(0));
        return std::fabs(u.y) / std::fabs(u.x);
    };
    const double a = normalShare(tl), b = normalShare(off);
    t.check("translational lift reduces the angle of attack of the flow", a < b - 1e-4, f(a, 6) + " < " + f(b, 6));
    // Same for the other in-plane axis.
    auto normalShareZ = [](const LeafSpec& spec) {
        FallingLeaves L(spec, 1);
        L.add({0, 0, 0}, {0, -1.0, 1.0});
        LeafStep s;
        s.gravity = {0, 0, 0};
        s.dt = 0.002f;
        s.substeps = 1;
        L.step(s);
        const Vec3 u = L.orientation(0).conjugate().rotate(L.velocity(0));
        return std::fabs(u.y) / std::fabs(u.z);
    };
    const double c = normalShareZ(tl), d = normalShareZ(off);
    t.check("translational lift acts symmetrically about the length axis", c < d - 1e-4, f(c, 6) + " < " + f(d, 6));
}

void testConservation(TestSuite& t) {
    FallingLeaves L(LeafSpec::camphor(), 1);
    L.add({0, 0, 0}, {3, 4, -1}, Quat{0.8, 0.3, -0.2, 0.5}, 1.0f, {9, 14, -6});
    LeafStep s;
    s.airDensity = 0.0f;
    auto momentum = [&]() {
        const Quat q = L.orientation(0);
        const Vec3 w = q.conjugate().rotate(L.spin(0));
        const double a2 = 0.045 * 0.045, b2 = 0.021 * 0.021;
        return q.rotate({b2 * w.x, (a2 + b2) * w.y, a2 * w.z});
    };
    const Vec3 m0 = momentum();
    const double e0 = L.relativeEnergy(0, 0.0f) - 0.5 * L.velocity(0).lenSq();
    run(L, 120, s);
    const double e1 = L.relativeEnergy(0, 0.0f) - 0.5 * L.velocity(0).lenSq();
    const double dm = (momentum() - m0).len() / m0.len();
    t.check("vacuum: angular momentum conserved", le(dm, 2e-4), f(dm, 7));
    t.check("vacuum: rotational energy conserved", rel(e1, e0, 0.01), f(e1 / e0, 5));
    const Vec3 expect{6.0, 8.0 - 0.5 * 9.81 * 4.0, -2.0};
    t.check("vacuum: ballistic parabola", le((L.position(0) - expect).len(), 0.03), f((L.position(0) - expect).len()));
    t.check("quaternion stays unit length", le(std::fabs(L.orientation(0).norm() - 1.0), 1e-5));

    for (double speed : {3.0, 30.0, 100.0}) {
        FallingLeaves W(LeafSpec::maple(), 24);
        for (int i = 0; i < 24; ++i) {
            const double k = i;
            W.add({k, 0, 0}, {}, Quat{0.4, 0.3 - 0.1 * k, 0.7, 0.05 * k}, float(0.6 + 0.05 * k), {30 - 3 * k, 5, 2 * k});
        }
        LeafWindField wind;
        wind.base = Vec3{0.8, 0, 0.6} * speed;
        W.setWind(wind);
        LeafStep z;
        z.gravity = {0, 0, 0};
        auto energy = [&]() { double e = 0; for (int i = 0; i < W.count(); ++i) e += W.relativeEnergy(i); return e; };
        const double start = energy();
        double last = start;
        bool mono = true;
        for (int i = 0; i < 60; ++i) {
            W.step(z);
            const double now = energy();
            mono = mono && now < last;
            last = now;
        }
        t.check("steady wind never adds relative energy at " + f(speed, 0) + " m/s", mono && last < 0.1 * start,
                f(last / start, 5));
    }

    FallingLeaves A(LeafSpec::ginkgo(), 1), B(LeafSpec::ginkgo(), 1);
    const Quat q{1.0, 0.1, 0.0, 0.05};
    const Vec3 wind{8, 0, -4};
    A.add({0, 0, 0}, {}, q);
    B.add({0, 0, 0}, wind, q);
    LeafWindField wf;
    wf.base = wind;
    B.setWind(wf);
    run(A, 30);
    run(B, 30);
    const double drift = (B.position(0) - A.position(0) - wind * 0.5).len();
    t.check("uniform wind only carries the flight along", le(drift, 1e-3) && le((A.normal(0) - B.normal(0)).len(), 1e-2), f(drift, 6));
}

struct Regime {
    int flips = 0;
    int reversals = 0;
    double rotation = 0.0;     // net rotation about the tilt axis, rad
    double maxTiltDeg = 0.0;
    double drift = 0.0;        // net lateral displacement, m
    double sway = 0.0;         // peak-to-peak lateral sway around the trend, m
    double meanLateral = 0.0;  // mean |vx|, m/s
    double fall = 0.0;
};

Regime measure(float istar, double tilt) {
    FallingLeaves L(LeafSpec::disc(0.05f, istar), 1);
    L.add({0, 0, 0}, {}, qz(tilt));
    LeafStep s;
    Regime r;
    const int N = 480;
    bool up = true;
    double prev = 0.0, lo = 1e9, hi = -1e9, lat = 0.0;
    for (int i = 0; i < N; ++i) {
        L.step(s);
        const Vec3 n = L.normal(0);
        const bool u = n.y > 0.0;
        if (u != up) ++r.flips;
        up = u;
        r.maxTiltDeg = std::max(r.maxTiltDeg, std::acos(clampVal(n.y, -1, 1)) * 180.0 / kPi);
        r.rotation += L.spin(0).z * s.dt;
        const double vx = L.velocity(0).x;
        if (i >= N / 4) {
            if (prev * vx < 0.0) ++r.reversals;
            lo = std::min(lo, vx);
            hi = std::max(hi, vx);
            lat += std::fabs(vx);
        }
        if (std::fabs(vx) > 1e-3) prev = vx;
    }
    r.sway = hi - lo;
    r.meanLateral = lat / (N - N / 4);
    r.drift = L.position(0).x;
    r.fall = -L.position(0).y;
    return r;
}

void testRegimes(TestSuite& t) {
    const double tilt = 0.1;
    const Regime fl = measure(0.003f, tilt);
    const Regime tu = measure(0.3f, tilt);
    auto desc = [](const Regime& r) {
        return "flips=" + std::to_string(r.flips) + " vxReversals=" + std::to_string(r.reversals) + " netRot=" + f(r.rotation, 2) +
               "rad maxTilt=" + f(r.maxTiltDeg, 1) + "deg drift=" + f(r.drift, 3) + "m vxRange=" + f(r.sway, 3) +
               "m/s mean|vx|=" + f(r.meanLateral, 3) + " fall=" + f(r.fall, 3) + "m";
    };
    std::printf("REGIME flutter I*=0.003 %s\n", desc(fl).c_str());
    std::printf("REGIME tumble  I*=0.300 %s\n", desc(tu).c_str());
    t.check("flutter: low I* never flips", fl.flips == 0 && fl.maxTiltDeg < 90.0, desc(fl));
    t.check("flutter: periodic side-to-side oscillation", fl.reversals >= 8 && fl.maxTiltDeg > 20.0 && fl.sway > 0.05);
    t.check("flutter: no net rotation and small drift", std::fabs(fl.rotation) < kPi && std::fabs(fl.drift) < 1.0);
    t.check("tumble: high I* rotates end over end continuously", tu.flips > 20 && std::fabs(tu.rotation) > 10.0 * 2.0 * kPi, desc(tu));
    t.check("tumble: strong lateral drift", std::fabs(tu.drift) > 3.0 && std::fabs(tu.drift) > 5.0 * std::fabs(fl.drift));
    const Regime mid = measure(0.04f, tilt);
    t.check("transition I*=0.04 enters chaotic flipping", mid.flips > 10, desc(mid));
    t.check("I* round trip", rel(LeafSpec::disc(0.05f, 0.003f).dimensionlessInertia(), 0.003, 1e-5));
}

void testWaterPlates(TestSuite& t) {
    // Andersen et al. tables 1 and 4, with the reference coefficients.
    const double rows[3][7] = {{1.62, 5, 1.4, 0.28, 14.2, 8.1, 25.5}, {0.81, 8, 1.0, 0.13, 15.9, 11.5, 14.5},
                               {0.81, 14, 1.1, 0.08, 19.8, 9.0, 6.8}};
    for (const auto& r : rows) {
        const float th = float(r[0] * 1e-3), ratio = float(r[1]);
        LeafSpec p;
        p.length = th * ratio * 40.0f;
        p.width = th * ratio * 2.0f / std::sqrt(3.0f);
        p.thickness = th;
        p.areaDensity = 2700.0f * th;
        p.normalDrag = 2.0f;
        p.edgeDrag = float(r[3]);
        p.spinLift = float(r[2]);
        p.translationalLift = 0.0f;
        p.friction = 0.0f;
        LeafStep s;
        s.dt = 0.01f;
        s.substeps = 16;
        s.gravity = {0, -9.81 * (1.0 - 1.0 / 2.7), 0};
        s.airDensity = 1000.0f;
        FallingLeaves L(p, 1);
        L.add({0, 0, 0}, {}, qx(0.7));
        run(L, 200, s);
        double m[3] = {0, 0, 0};
        for (int i = 0; i < 400; ++i) {
            L.step(s);
            m[0] += std::fabs(L.velocity(0).z) / 400;
            m[1] += -L.velocity(0).y / 400;
            m[2] += std::fabs(L.spin(0).x) / 400;
        }
        const double across = 100 * m[0], down = 100 * m[1], spin = m[2];
        t.check("APW water plate ratio " + f(r[1], 0),
                rel(across, r[4], 0.2) && down / r[5] > 0.5 && down / r[5] < 2.0 && spin / r[6] > 0.5 && spin / r[6] < 2.0,
                f(across, 2) + " " + f(down, 2) + " cm/s " + f(spin, 2) + " rad/s");
    }
}

void testWindAndGesture(TestSuite& t) {
    LeafWindField w;
    w.base = {2, 0, 0};
    w.gustAmplitude = 1.0f;
    w.gustFrequency = 0.5f;
    double lo = 1e9, hi = -1e9;
    for (int i = 0; i < 200; ++i) {
        const double v = w.sample({0, 0, 0}, i * 0.05).x;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    t.check("wind: gusts modulate the base flow", hi - lo > 0.5 && lo > 0.9 && hi < 3.1, f(lo, 3) + ".." + f(hi, 3));

    LeafWindField c;
    c.turbulence = 1.0f;
    c.turbulenceScale = 1.3f;
    const Vec3 p{0.3, 0.7, -0.2};
    const double e = 1e-3;
    const double div = (c.sample(p + Vec3{e, 0, 0}, 1.0).x - c.sample(p - Vec3{e, 0, 0}, 1.0).x +
                        c.sample(p + Vec3{0, e, 0}, 1.0).y - c.sample(p - Vec3{0, e, 0}, 1.0).y +
                        c.sample(p + Vec3{0, 0, e}, 1.0).z - c.sample(p - Vec3{0, 0, e}, 1.0).z) / (2 * e);
    t.check("wind: curl turbulence is divergence free", le(std::fabs(div), 1e-2) && c.sample(p, 1.0).len() > 0.01, f(div, 6));
    t.check("wind: curl turbulence evolves in time", (c.sample(p, 1.0) - c.sample(p, 3.0)).len() > 0.05);

    LeafWindField v;
    v.vortexCount = 1;
    v.vortices[0].radius = 0.5f;
    v.vortices[0].strength = 2.0f;
    v.vortices[0].lift = 0.5f;
    const Vec3 vs = v.sample({0.5, 0, 0}, 0.0);
    t.check("wind: vortex swirls around its axis", rel(vs.z, -2.0, 1e-4) && std::fabs(vs.x) < 1e-6 && vs.y > 0.0, f(vs.z));

    FallingLeaves L(LeafSpec::maple(), 3);
    L.add({0.1, 0, 0});
    L.add({-0.1, 0, 0});
    L.add({5, 0, 0});
    LeafGesture g;
    g.radius = 0.4f;
    g.repel = 2.0f;
    g.swirl = 1.5f;
    g.spin = 10.0f;
    const int hits = L.applyGesture(g);
    const Vec3 v0 = L.velocity(0), v1 = L.velocity(1);
    t.check("gesture: repel pushes leaves outward", hits == 2 && v0.x > 0.5 && v1.x < -0.5 && L.velocity(2).len() == 0.0, f(v0.x));
    t.check("gesture: swirl is tangential and imparts spin", v0.y > 0.3 && v1.y < -0.3 && L.spin(0).z > 1.0, f(v0.y));

    FallingLeaves G(LeafSpec::petal(), 1);
    G.add({0.05, 0, 0});
    LeafGesture d;
    d.radius = 0.3f;
    d.drag = {0, 3, 0};
    d.duration = 0.5f;
    G.applyGesture(d);
    const bool active = G.activeGestures() == 1 && G.airVelocity(G.position(0)).y > 1.0;
    LeafStep z;
    z.gravity = {0, 0, 0};
    run(G, 10, z);
    const double vy = G.velocity(0).y;
    run(G, 30, z);
    t.check("gesture: sustained air disturbance drags and decays", active && vy > 0.3 && G.activeGestures() == 0, f(vy));

    FallingLeaves T(LeafSpec::snowflake(), 1);
    T.add({0, 0, 0});
    LeafStep tilt;
    const Vec3 gdir{std::sin(0.5), -std::cos(0.5), 0};
    tilt.gravity = gdir * 9.81;
    run(T, 120, tilt);
    const Vec3 tp = T.position(0);
    t.check("tilted gravity carries leaves along its direction", tp.dot(gdir) > 0.3 && tp.normalized().dot(gdir) > 0.99,
            f(tp.normalized().dot(gdir), 5));

    FallingLeaves X(LeafSpec::snowflake(), 1);
    X.add({0, 0, 0});
    Vec3 ext{1.5, 0, 0};
    X.setAirSampler([](const Vec3&, double, void* u) { return *static_cast<Vec3*>(u); }, &ext);
    run(X, 120);
    t.check("external air sampler drives the swarm", X.position(0).x > 1.0, f(X.position(0).x));
}

void testCollision(TestSuite& t) {
    for (int k = 0; k < 2; ++k) {
        const double slope = k == 0 ? 0.35 : 0.7;
        const Quat q = qz(-slope);
        const Vec3 up = q.rotate({0, 1, 0});
        const LeafSpec leaf = LeafSpec::maple();
        FallingLeaves L(leaf, 1);
        L.add(up * (0.5 * leaf.thickness), {}, q);
        LeafBounds b;
        b.groundEnabled = true;
        b.groundNormal = up;
        L.setBounds(b);
        LeafStep s;
        s.airDensity = 0.0f;
        run(L, 60, s);
        const double sp = L.velocity(0).len();
        if (k == 0) t.check("friction holds a leaf on a gentle slope", le(sp, 1e-3) && le(L.position(0).len(), 2e-3), f(sp, 6));
        else t.check("leaf slides on a steep slope", rel(sp, 9.81 * (std::sin(slope) - 0.5 * std::cos(slope)), 0.02), f(sp));
        t.check("resting leaf stays aligned with the slope", L.normal(0).dot(up) > 0.999);
    }

    // Fast drop onto the ground.
    FallingLeaves F(LeafSpec::disc(0.05f, 0.3f), 1);
    F.add({0, 0.5, 0}, {0, -40, 0}, qz(0.3));
    LeafBounds gb;
    gb.groundEnabled = true;
    F.setBounds(gb);
    double minY = 1e9;
    for (int i = 0; i < 120; ++i) { F.step(); minY = std::min(minY, F.position(0).y); }
    t.check("ground: fast impact does not tunnel", minY >= 0.0 && F.position(0).y < 0.03, f(minY, 6));

    // Thin SDF slab crossed at high speed in vacuum.
    SdfScene slab;
    slab.setRoot(slab.addNode(makeSdfBox({0, 0, 0}, {2.0, 0.002, 2.0})));
    FallingLeaves S(LeafSpec::maple(), 1);
    S.add({0, 0.3, 0}, {0, -60, 0});
    LeafBounds sb;
    sb.sdf = &slab;
    S.setBounds(sb);
    LeafStep vac;
    vac.airDensity = 0.0f;
    vac.substeps = 2;
    run(S, 30, vac);
    t.check("SDF: swept contact stops a fast leaf on a thin slab", S.position(0).y > 0.0 && S.position(0).y < 0.01, f(S.position(0).y, 6));

    // Leaves blown against an SDF post settle on the ground.
    SdfScene scene;
    const int ground = scene.addNode(makeSdfPlane({0, 1, 0}, 0.0));
    const int post = scene.addNode(makeSdfCapsule({0, -1, 0}, {0, 2, 0}, 0.12));
    scene.setRoot(scene.addNode(makeSdfOp(SdfNodeType::Union, ground, post)));
    FallingLeaves P(LeafSpec::ginkgo(), 20);
    for (int i = 0; i < 20; ++i) {
        const double k = i;
        P.add({-0.5, 0.3 + 0.03 * k, 0.01 * (k - 10)}, {4, 0, 0}, Quat{0.5, 0.2 * k - 1.0, 0.3, 0.1});
    }
    LeafBounds pb;
    pb.sdf = &scene;
    P.setBounds(pb);
    LeafWindField wind;
    wind.base = {8, 0, 0};
    P.setWind(wind);
    double worst = 1e9;
    int hits = 0;
    for (int fr = 0; fr < 480; ++fr) {
        if (fr == 60) P.setWind(LeafWindField{});
        P.step();
        for (int i = 0; i < P.count(); ++i) {
            const Vec3 c = P.position(i);
            const Quat q = P.orientation(i);
            for (const Vec3& e : {Vec3{0, 0, 0}, Vec3{0.0275, 0, 0}, Vec3{-0.0275, 0, 0}, Vec3{0, 0, 0.0375}, Vec3{0, 0, -0.0375}})
                worst = std::min(worst, scene.eval(c + q.rotate(e)));
            hits += std::hypot(c.x, c.z) - 0.12 < 0.03 ? 1 : 0;
        }
    }
    bool settled = true;
    for (int i = 0; i < P.count(); ++i) settled = settled && P.position(i).y < 0.01 && P.velocity(i).len() < 0.02;
    t.check("SDF: leaves stay outside the post and ground", worst > -2e-3 && hits > 10, f(worst, 6) + " hits=" + std::to_string(hits));
    t.check("SDF: leaves settle on the ground", settled);

    // Container box under strong wind.
    FallingLeaves C(LeafSpec::confetti(), 32);
    for (int i = 0; i < 32; ++i) C.add({0.01 * (i % 8) - 0.04, 0.01 * (i / 8), 0}, {3, 2, -2}, Quat{1, 0.1 * i, 0.2, 0.3});
    LeafBounds cb;
    cb.containerEnabled = true;
    cb.containerMin = {-0.3, -0.5, -0.2};
    cb.containerMax = {0.3, 0.5, 0.2};
    C.setBounds(cb);
    LeafWindField storm;
    storm.base = {6, 1, 3};
    storm.gustAmplitude = 3;
    storm.turbulence = 2;
    C.setWind(storm);
    double inside = 1e9;
    for (int fr = 0; fr < 240; ++fr) {
        C.step();
        for (int i = 0; i < C.count(); ++i) inside = std::min(inside, C.colliderDistance(C.position(i)));
    }
    t.check("container: leaves remain inside the box", inside >= -1e-5 && C.allFinite(), f(inside, 7));
}

void populate(FallingLeaves& L, int n, bool interactive) {
    for (int i = 0; i < n; ++i) {
        const double k = i;
        L.add({(i % 10) * 0.08 - 0.4, 0.5 + (i / 10) * 0.01, (i % 7) * 0.05 - 0.15}, {0.1, -0.2, 0.05},
              Quat{1.0, 0.01 * (i % 13), 0.02 * (i % 5), 0.15 + 0.001 * (i % 50)}, float(0.8 + 0.004 * (i % 100)),
              {0.5 * (i % 3), 0.1 * k / 100.0, 1.0});
    }
    if (!interactive) return;
    LeafWindField w;
    w.base = {0.6, 0, 0.2};
    w.gustAmplitude = 0.4f;
    w.turbulence = 0.3f;
    w.vortexCount = 1;
    w.vortices[0].center = {0, 0.5, 0};
    w.vortices[0].strength = 0.8f;
    L.setWind(w);
    LeafBounds b;
    b.groundEnabled = true;
    b.containerEnabled = true;
    b.containerMin = {-2, -0.1, -2};
    b.containerMax = {2, 10, 2};
    L.setBounds(b);
}

void script(FallingLeaves& L, int frames) {
    for (int i = 0; i < frames; ++i) {
        if (i == 10) {
            LeafGesture g;
            g.center = {0, 0.6, 0};
            g.radius = 0.5f;
            g.swirl = 2.0f;
            g.repel = 1.0f;
            g.duration = 0.3f;
            L.applyGesture(g);
        }
        L.step();
    }
}

void testDeterminism(TestSuite& t) {
    FallingLeaves a(LeafSpec::maple(), 203), b(LeafSpec::maple(), 203), c(LeafSpec::maple(), 203);
    populate(a, 203, true);
    populate(b, 203, true);
    populate(c, 203, true);
    WorkerPoolConfig pc;
    pc.threads = 3;
    pc.adaptive = false;
    WorkerPool pool(pc);
    c.configure(MobilePerfConfig::optimized(3), &pool);
    script(a, 90);
    script(b, 90);
    script(c, 90);
    t.check("deterministic replay", a.stateHash() == b.stateHash() && a.allFinite());
    t.check("parallel stepping is bit-identical", a.stateHash() == c.stateHash() && pool.parallelDispatches() > 0,
            std::to_string(pool.parallelDispatches()));

    FallingLeaves n(LeafSpec::maple(), 203), s(LeafSpec::maple(), 203);
    populate(n, 203, true);
    populate(s, 203, true);
    n.setUseNeon(true);
    s.setUseNeon(false);
    script(n, 90);
    script(s, 90);
    double err = 0.0;
    for (int i = 0; i < n.count(); ++i) err = std::max(err, (n.position(i) - s.position(i)).len());
    std::printf("BACKEND %s vs %s maxPosErr=%.3g\n", n.backendName(), s.backendName(), err);
    t.check(std::string("SIMD parity (") + n.backendName() + " vs scalar)", le(err, 1e-4) && n.allFinite(), f(err, 8));

    const LeafSoAView v = a.view();
    bool aligned = a.aligned16() && v.paddedCount == 204 && v.count == 203;
    for (const float* p : {v.px, v.vy, v.wz, v.qx, v.qw, v.size}) aligned = aligned && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
    t.check("SoA state is 16-byte aligned and padded to 4 lanes", aligned);

    PhysicsLODDecision lod;
    lod.tier = PhysicsLOD::LOD2;
    t.check("LOD coarsens substeps", FallingLeaves::withLOD(LeafStep{}, lod).substeps == 4);
    FallingLeaves m(LeafSpec::maple(), 4);
    m.configure(MobilePerfConfig::baseline());
    t.check("mobile perf config toggles SIMD and sleeping", !m.useNeon() && !m.sleeping());

    FallingLeaves Z(LeafSpec::maple(), 8);
    for (int i = 0; i < 8; ++i) Z.add({0.1 * i, 0.05, 0}, {}, qz(0.1));
    LeafBounds gb;
    gb.groundEnabled = true;
    Z.setBounds(gb);
    run(Z, 120);
    const int asleep = Z.sleepingCount();
    // stateHash() also covers the simulation clock, which keeps advancing while leaves sleep,
    // so "stay put" compares the raw leaf state bits instead.
    const LeafSoAView vz = Z.view();
    std::vector<float> before;
    for (const float* a : {vz.px, vz.py, vz.pz, vz.vx, vz.vy, vz.vz, vz.wx, vz.wy, vz.wz, vz.qx, vz.qy, vz.qz, vz.qw}) {
        before.insert(before.end(), a, a + vz.count);
    }
    run(Z, 10);
    const LeafSoAView za = Z.view();
    std::vector<float> after;
    for (const float* a : {za.px, za.py, za.pz, za.vx, za.vy, za.vz, za.wx, za.wy, za.wz, za.qx, za.qy, za.qz, za.qw}) {
        after.insert(after.end(), a, a + za.count);
    }
    const bool stay = before.size() == after.size() && std::memcmp(before.data(), after.data(), before.size() * sizeof(float)) == 0;
    t.check("settled leaves sleep and stay put", asleep == 8 && stay, std::to_string(asleep));
    LeafGesture g;
    g.center = {0, 0, 0};
    g.radius = 0.05f;
    g.drag = {0, 3, 0};
    Z.applyGesture(g);
    run(Z, 5);
    t.check("gesture wakes a sleeping leaf", Z.sleepingCount() == 7 && Z.position(0).y > 0.01, f(Z.position(0).y));
    LeafStep flip;
    flip.gravity = {0, 9.81, 0};
    run(Z, 30, flip);
    t.check("gravity change wakes sleeping leaves", Z.sleepingCount() == 0 && Z.position(7).y > 0.05, f(Z.position(7).y));
}

void testPresets(TestSuite& t) {
    const LeafSpec specs[] = {LeafSpec::maple(), LeafSpec::ginkgo(), LeafSpec::camphor(), LeafSpec::bamboo(),
                              LeafSpec::petal(), LeafSpec::confetti(), LeafSpec::snowflake()};
    const char* names[] = {"maple", "ginkgo", "camphor", "bamboo", "petal", "confetti", "snowflake"};
    for (int k = 0; k < 7; ++k) {
        FallingLeaves L(specs[k], 16);
        populate(L, 16, true);
        script(L, 180);
        double maxV = 0;
        for (int i = 0; i < L.count(); ++i) maxV = std::max(maxV, L.velocity(i).len());
        t.check(std::string("preset ") + names[k] + " stays finite and bounded", L.allFinite() && maxV < 10.0,
                "vt=" + f(specs[k].terminalSpeed(), 3) + " I*=" + f(specs[k].dimensionlessInertia(), 4) + " vmax=" + f(maxV, 3));
    }
}

void testSafety(TestSuite& t) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    LeafSpec bad = LeafSpec::maple();
    bad.length = 0.0f;
    t.check("invalid spec rejected", !FallingLeaves(bad, 4).valid() && !FallingLeaves(bad, 4).step());
    bad = LeafSpec::maple();
    bad.areaDensity = std::numeric_limits<float>::quiet_NaN();
    t.check("NaN density rejected", !bad.valid());

    FallingLeaves L(LeafSpec::maple(), 8);
    t.check("invalid leaf rejected", L.add({nan, 0, 0}) == -1 && L.add({0, 0, 0}, {}, Quat{0, 0, 0, 0}) == -1 &&
                                         L.add({0, 0, 0}, {}, Quat::identity(), 0.0f) == -1 && L.count() == 0);
    for (int i = 0; i < 8; ++i) L.add({double(i), 0, 0});
    t.check("capacity is enforced", L.add({0, 0, 0}) == -1 && L.count() == 8);
    const auto h0 = L.stateHash();
    LeafStep s;
    s.dt = -1;
    bool rej = !L.step(s);
    s = LeafStep{};
    s.substeps = 0;
    rej = rej && !L.step(s);
    s = LeafStep{};
    s.airDensity = std::numeric_limits<float>::infinity();
    rej = rej && !L.step(s);
    s = LeafStep{};
    s.gravity = {0, nan, 0};
    rej = rej && !L.step(s);
    L.setAirSampler([](const Vec3& p, double, void*) { return p.x > 6.5 ? Vec3{std::numeric_limits<double>::quiet_NaN(), 0, 0} : Vec3{1, 0, 0}; });
    rej = rej && !L.step();
    L.setAirSampler(nullptr);
    L.setDistanceSampler([](const Vec3& p, void*) { return p.x > 6.5 ? std::numeric_limits<double>::quiet_NaN() : 1.0; });
    rej = rej && !L.step();
    L.setDistanceSampler([](const Vec3& p, void*) { return p.x > 6.5 ? -std::numeric_limits<double>::infinity() : 1.0; });
    rej = rej && !L.step();
    L.setDistanceSampler(nullptr);
    LeafWindField w;
    w.base = {nan, 0, 0};
    rej = rej && !L.setWind(w);
    LeafGesture g;
    g.radius = 0;
    rej = rej && L.applyGesture(g) == -1;
    LeafBounds b;
    b.containerEnabled = true;
    b.containerMax = {-2, 0, 0};
    rej = rej && !L.setBounds(b);
    rej = rej && !L.setState(0, {nan, 0, 0}, {}, Quat::identity(), {});
    t.check("invalid inputs fail without changing state", rej && L.stateHash() == h0 && L.time() == 0.0);
    s = LeafStep{};
    s.dt = 0;
    t.check("zero dt is a no-op", L.step(s) && L.stateHash() == h0);

    // Extreme but finite inputs must not leak NaN into the state.
    FallingLeaves E(LeafSpec::snowflake(), 4);
    for (int i = 0; i < 4; ++i) E.add({0, 0, 0}, {1e3, -1e3, 1e3}, Quat{1, 0.2, 0.3, 0.4}, 0.01f + i, {1e4, -1e4, 1e4});
    for (int i = 0; i < 20; ++i) E.step();
    t.check("extreme inputs keep the state finite", E.allFinite());
    L.clear();
    t.check("clear resets the swarm", L.count() == 0 && L.step());
}

void bench(TestSuite& t, int n, int scene) {
    FallingLeaves L(LeafSpec::maple(), n);
    populate(L, n, scene != 0);
    const char* name = scene == 0 ? "open-air" : scene == 1 ? "wind+bounds-airborne" : "wind+bounds-landing";
    if (scene == 1) {
        for (int i = 0; i < n; ++i) L.setState(i, L.position(i) + Vec3{0, 6, 0}, L.velocity(i), L.orientation(i), L.spin(i));
        LeafBounds b = L.bounds();
        b.containerMin = {-20, -0.1, -20};
        b.containerMax = {20, 20, 20};
        L.setBounds(b);
    }
    for (int i = 0; i < 20; ++i) L.step();
#if defined(__SANITIZE_ADDRESS__)
    const int frames = 10;
#else
    const int frames = 200;
#endif
    std::vector<double> us(frames);
    gAllocs.store(0);
    gTrack.store(true);
    bool ok = true;
    for (int i = 0; i < frames; ++i) {
        if (scene != 0 && i % 50 == 0) {
            LeafGesture g;
            g.center = L.position(i % n);
            g.radius = 0.4f;
            g.swirl = 1.5f;
            g.duration = 0.25f;
            L.applyGesture(g);
        }
        const auto t0 = std::chrono::steady_clock::now();
        ok = L.step() && ok;
        const auto t1 = std::chrono::steady_clock::now();
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    gTrack.store(false);
    const long long allocs = gAllocs.load();
    double mean = 0;
    for (double u : us) mean += u;
    mean /= frames;
    std::sort(us.begin(), us.end());
    const double p50 = us[frames / 2], p95 = us[(frames * 95) / 100];
    std::printf("BENCH leaves=%d scene=%s substeps=8 backend=%s P50=%.1f P95=%.1f Mean=%.1f us/step allocs=%lld mem=%zu B\n", n,
                name, L.backendName(), p50, p95, mean, allocs, L.memoryBytes());
    t.check("bench " + std::to_string(n) + " " + name + ": zero steady-state allocations",
            ok && allocs == 0 && L.allFinite(), "P50=" + f(p50, 1) + "us allocs=" + std::to_string(allocs));
}

} // namespace

int main() {
    TestSuite suite("falling_leaf");
    testAddedMass(suite);
    testDrag(suite);
    testLift(suite);
    testConservation(suite);
    testRegimes(suite);
    testWaterPlates(suite);
    testWindAndGesture(suite);
    testCollision(suite);
    testDeterminism(suite);
    testPresets(suite);
    testSafety(suite);
#if !defined(__SANITIZE_ADDRESS__)
    {
        gAllocs.store(0);
        gTrack.store(true);
        void* p = ::operator new(64, std::align_val_t(16));
        ::operator delete(p, std::align_val_t(16));
        void* q = ::operator new(64);
        ::operator delete(q);
        gTrack.store(false);
        suite.check("allocation counter observes heap allocations", gAllocs.load() == 2);
    }
#endif
    for (int scene = 0; scene < 3; ++scene) {
        bench(suite, 500, scene);
        bench(suite, 1000, scene);
    }
    std::cout << "falling_leaf: " << suite.passedCount() << "/" << suite.totalCount() << "\n";
    return suite.allPassed() ? 0 : 1;
}
