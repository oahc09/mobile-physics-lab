// S3 Reynolds-dependent cylindrical fiber drag and the shared wind field.
#include "../tools/alloc_counter.hpp"

#include "mphys/banded_xpbd.hpp"
#include "mphys/cloth3d.hpp"
#include "mphys/fiber_drag.hpp"
#include "mphys/scheduling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
int gPass = 0, gTotal = 0;
void check(const char* name, bool ok, const std::string& detail = "") {
    ++gTotal;
    if (ok) ++gPass;
    std::printf("  [%s] %s", ok ? "PASS" : "FAIL", name);
    if (!detail.empty()) std::printf(" | %s", detail.c_str());
    std::printf("\n");
}
std::string f(double v, const char* fmt = "%.5g") { char b[64]; std::snprintf(b, sizeof(b), fmt, v); return b; }

using namespace mphys;

// Limp fiber of a common material density, so only the radius changes the response.
BandedFiber limpFiber(float radius) {
    BandedFiber fb = BandedFiber::solid(radius, 1320.0f, 4e9f);
    fb.bendingRigidity = 1e-9f;
    fb.damping = 2e-3f;
    return fb;
}

struct Lean {
    double angleDeg = 0, stretch = 0;
    FiberDragSample drag;
};

Lean lean(float radius, const WindField3D& wind, int frames = 600) {
    BandedStrandConfig c;
    c.count = 1; c.nodes = 33; c.length = 0.4f; c.substeps = 4;
    c.fiber = limpFiber(radius);
    BandedStrandSim s(c);
    s.enableFiberDrag(wind);
    Lean out;
    for (int i = 0; i < frames; ++i) { s.step(1.0f / 60.0f); out.stretch = std::max(out.stretch, s.maxStretch()); }
    float x, y, z;
    s.position(0, 32, x, y, z);
    out.angleDeg = std::atan2(double(x), double(c.rootY - y)) * 180.0 / 3.14159265358979;
    out.drag = s.dragAt(0, 16);
    return out;
}

bool finiteStrands(const BandedStrandSim& s) {
    for (int i = 0; i < s.count(); ++i)
        for (int n = 0; n < s.nodes(); ++n) {
            float a, b, c, d, e, g;
            s.position(i, n, a, b, c);
            s.velocity(i, n, d, e, g);
            if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
                !std::isfinite(d) || !std::isfinite(e) || !std::isfinite(g)) return false;
        }
    return true;
}

std::vector<float> clothState(const Cloth3DSim& c) {
    const auto& p = c.particles();
    std::vector<float> out;
    for (int i = 0; i < p.count; ++i) {
        out.push_back(p.px[i]); out.push_back(p.py[i]); out.push_back(p.pz[i]);
        out.push_back(p.vx[i]); out.push_back(p.vy[i]); out.push_back(p.vz[i]);
    }
    return out;
}
} // namespace

int main() {
    std::printf("== test_fiber_drag (S3 Reynolds-dependent fiber drag) ==\n");
    const float dt = 1.0f / 60.0f;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    // 1. Fit against the published Sucker & Brauer correlation.
    {
        double worst = 0.0;
        for (int i = 0; i <= 69; ++i) {
            const double re = std::pow(10.0, i * 0.05 - 1.0);
            const double ref = 1.18 + 6.8 / std::pow(re, 0.89) + 1.96 / std::sqrt(re) -
                               0.0004 * re / (1.0 + 3.64e-7 * re * re);
            worst = std::max(worst, std::fabs(fiberDragCoefficient(float(re)) / ref - 1.0));
        }
        check("Cd fit stays within 6% of Sucker & Brauer for 0.1 <= Re <= 300", worst < 0.06,
              "worst=" + f(worst * 100.0, "%.2f") + "%");
        const float expect = 1.05f + 3.5f / std::sqrt(10.0f) + 5.0f / 10.0f;
        check("Cd(Re=10) equals a + b/sqrt(Re) + c/Re", std::fabs(fiberDragCoefficient(10.0f) - expect) < 1e-5f,
              "Cd=" + f(fiberDragCoefficient(10.0f)));
        check("Re = speed * 2r / nu", std::fabs(fiberReynolds(1e-4f, 3.0f, 1.5e-5f) - 40.0f) < 1e-3f,
              "Re=" + f(fiberReynolds(1e-4f, 3.0f, 1.5e-5f)));
        check("Cd clamps below Re 0.1 and above Re 300",
              fiberDragCoefficient(0.0f) == fiberDragCoefficient(0.1f) &&
              fiberDragCoefficient(1e6f) == fiberDragCoefficient(300.0f));
        const FiberDragSample d = fiberDrag(1e-4f, 3.0f);
        const double force = 0.5 * 1.2 * 2e-4 * 9.0 * d.cd;
        check("drag force per length = 0.5 rho D Cd u^2", std::fabs(d.forcePerLength / force - 1.0) < 1e-4,
              "F=" + f(d.forcePerLength));
        FiberAir thick;
        thick.kinematicViscosity = 3e-5f;
        const FiberDragSample d2 = fiberDrag(1e-4f, 3.0f, thick);
        check("higher kinematic viscosity lowers Re and raises Cd",
              std::fabs(d2.reynolds / d.reynolds - 0.5f) < 1e-4f && d2.cd > d.cd);
    }

    // 2. Extreme inputs.
    {
        const float vals[] = {0.0f, -1.0f, 1e-30f, 1e-6f, 1.0f, 1e6f, 1e30f, 3e38f, inf, -inf, nan};
        bool ok = true;
        int n = 0;
        for (float r : vals) for (float u : vals) for (float nu : vals) {
            FiberAir air;
            air.kinematicViscosity = nu;
            const FiberDragSample s = fiberDrag(r, u, air);
            const FiberDragRates k = fiberDragRates(r, 1e-5f, u, air);
            const FiberDragRates k2 = fiberDragRates(1e-4f, r, u, air);
            FiberAir dense;
            dense.density = r;
            const FiberDragSample s2 = fiberDrag(1e-4f, u, dense);
            ok = ok && std::isfinite(fiberReynolds(r, u, nu)) && std::isfinite(fiberDragCoefficient(u)) &&
                 std::isfinite(s.reynolds) && std::isfinite(s.cd) && std::isfinite(s.forcePerLength) &&
                 std::isfinite(k.across) && std::isfinite(k.along) && std::isfinite(k2.across) &&
                 std::isfinite(k2.along) && std::isfinite(s2.forcePerLength) && s.forcePerLength >= 0.0f;
            ++n;
        }
        check("extreme, zero, NaN and Inf inputs give finite drag", ok, "cases=" + std::to_string(n));
        const FiberDragSample z = fiberDrag(1e-4f, 0.0f);
        check("zero speed gives zero drag force", z.forcePerLength == 0.0f && z.reynolds == 0.0f);
        FiberAir vac; vac.density = 0.0f;
        check("vacuum gives zero drag", fiberDrag(1e-4f, 5.0f, vac).forcePerLength == 0.0f);
    }

    // 3. Thin hair versus thick cord in the same wind.
    {
        const WindField3D wind(2.0f, 0.0f, 0.0f);
        const float hairR = 50e-6f, cordR = 4e-3f;
        const Lean hair = lean(hairR, wind);
        const Lean cord = lean(cordR, wind);
        const FiberDragSample h0 = fiberDrag(hairR, 2.0f), c0 = fiberDrag(cordR, 2.0f);
        std::printf("  [INFO] wind 2 m/s: hair r=50um angle=%.2f deg Re=%.2f Cd=%.3f (cross-flow Re=%.2f Cd=%.3f)\n",
                    hair.angleDeg, hair.drag.reynolds, hair.drag.cd, h0.reynolds, h0.cd);
        std::printf("  [INFO] wind 2 m/s: cord r=4mm angle=%.2f deg Re=%.2f Cd=%.3f (cross-flow Re=%.2f Cd=%.3f)\n",
                    cord.angleDeg, cord.drag.reynolds, cord.drag.cd, c0.reynolds, c0.cd);
        check("thin hair deflects far more than thick cord", hair.angleDeg > 45.0 && cord.angleDeg < 10.0 && cord.angleDeg > 0.0,
              "hair=" + f(hair.angleDeg, "%.2f") + "deg cord=" + f(cord.angleDeg, "%.2f") + "deg");
        check("thin hair has lower Re and higher Cd than thick cord",
              h0.reynolds < c0.reynolds && h0.cd > 1.5f * c0.cd,
              "CdRatio=" + f(h0.cd / c0.cd, "%.3f"));
        check("strands in wind keep stretch < 1%", hair.stretch < 0.01 && cord.stretch < 0.01,
              "hair=" + f(hair.stretch * 100, "%.3f") + "% cord=" + f(cord.stretch * 100, "%.3f") + "%");

        // Equilibrium: cross-flow drag balances the weight component across the strand.
        const double th = hair.angleDeg * 3.14159265358979 / 180.0;
        const FiberDragSample eq = fiberDrag(hairR, float(2.0 * std::cos(th)));
        const double weight = limpFiber(hairR).linearDensity * 9.81 * std::sin(th);
        check("hair lean angle balances drag and weight", std::fabs(eq.forcePerLength / weight - 1.0) < 0.05,
              "drag=" + f(eq.forcePerLength) + " weight=" + f(weight));

        double prev = 1e9;
        bool mono = true;
        std::string list;
        for (float r : {50e-6f, 0.1e-3f, 0.3e-3f, 3e-3f, 5e-3f}) {
            const double a = lean(r, wind, 480).angleDeg;
            mono = mono && a < prev;
            prev = a;
            list += f(a, "%.1f") + " ";
        }
        check("deflection decreases monotonically with fiber radius", mono, list);
    }

    // 4. Terminal velocity of a falling horizontal strand.
    {
        BandedStrandConfig c;
        c.count = 1; c.nodes = 9; c.length = 0.1f; c.pinRoots = false; c.hangVertical = false; c.substeps = 8;
        c.fiber = limpFiber(0.1e-3f);
        BandedStrandSim s(c);
        s.enableFiberDrag();
        for (int i = 0; i < 180; ++i) s.step(dt);
        float vx, vy, vz;
        s.velocity(0, 4, vx, vy, vz);
        const double drag = fiberDrag(c.fiber.radius, -vy).forcePerLength;
        const double weight = c.fiber.linearDensity * 9.81;
        check("falling strand reaches the terminal speed where drag equals weight",
              vy < 0.0f && std::fabs(drag / weight - 1.0) < 0.03, "v=" + f(-vy) + " m/s drag/weight=" + f(drag / weight));
    }

    // 5. Shared wind field.
    {
        const WindFieldFn gust = [](float x, float y, float, float t, float& wx, float& wy, float& wz) {
            wx = 1.5f + 0.5f * x; wy = 0.1f * y; wz = 0.2f * t;
        };
        WindField3D field(gust);
        auto run = [&](int mode) {
            Cloth3DConfig cfg;
            cfg.rows = 12; cfg.cols = 12; cfg.spacing = 0.05f; cfg.substeps = 4; cfg.enableCapsule = false;
            Cloth3DSim c(cfg, Capsule3Df{});
            if (mode == 0) c.setWindField(gust);
            if (mode == 1) c.setWindField3D(field);
            if (mode == 2) c.setWindField3D(WindField3D{});
            ClothAirCoupling a;
            a.entrainment = 0.8f; a.couplingRate = 0.5f; a.linearDrag = 0.4f; a.quadraticDrag = 0.05f;
            c.setAirCoupling(a);
            for (int i = 0; i < 60; ++i) c.step(dt);
            return clothState(c);
        };
        const auto legacy = run(0), shared = run(1), still = run(2);
        check("P1 cloth: WindField3D matches the legacy callback bit for bit", legacy == shared);
        check("P1 cloth: shared wind changes the cloth motion", shared != still);

        BandedStrandConfig sc;
        sc.count = 4; sc.nodes = 24; sc.length = 0.3f; sc.fiber = limpFiber(0.1e-3f);
        BandedStrandSim s(sc);
        s.enableFiberDrag(field);
        for (int i = 0; i < 180; ++i) s.step(dt);
        float x, y, z;
        s.position(0, 23, x, y, z);
        check("strands follow the same WindField3D", x > 0.05f && finiteStrands(s), "tipX=" + f(x));

        BandedClothConfig cc;
        cc.rows = 16; cc.cols = 16;
        BandedClothSim cloth(cc);
        cloth.setWindField(WindField3D(0.0f, 0.0f, 3.0f));
        for (int i = 0; i < 120; ++i) cloth.step(dt);
        const float bz = cloth.particles().pz[cloth.index(15, 8)];
        check("BandedClothSim follows WindField3D", bz > 0.05f && cloth.maxStretch() < 0.02, "bottomZ=" + f(bz));

        WindField3D bad(1.0f, nan, 0.0f);
        bad.setCallback([&](float, float, float, float, float& wx, float& wy, float& wz) { wx = inf; wy = 2.0f; wz = nan; });
        float wx, wy, wz;
        bad.sample(0, 0, 0, 0, wx, wy, wz);
        check("WindField3D sanitizes non-finite components", wx == 1.0f && wy == 2.0f && wz == 0.0f);
    }

    // 6. Robustness in simulation.
    {
        BandedStrandConfig sc;
        sc.count = 3; sc.nodes = 16; sc.fiber = limpFiber(50e-6f);
        BandedStrandSim still(sc);
        still.enableFiberDrag(WindField3D{});
        for (int i = 0; i < 60; ++i) still.step(dt);
        float x, y, z;
        still.position(0, 15, x, y, z);
        check("zero wind keeps the strand vertical and finite", finiteStrands(still) && std::fabs(x) < 1e-5f);

        BandedStrandConfig g = sc;
        g.gravityY = 0.0f;
        BandedStrandSim rest(g);
        rest.enableFiberDrag(WindField3D{});
        for (int i = 0; i < 30; ++i) rest.step(dt);
        float vx, vy, vz;
        rest.velocity(0, 15, vx, vy, vz);
        check("zero wind and zero velocity stay at rest", finiteStrands(rest) && std::fabs(vx) + std::fabs(vy) + std::fabs(vz) < 1e-4f);

        BandedStrandSim storm(sc);
        storm.enableFiberDrag(WindField3D(40.0f, 0.0f, 10.0f));
        double pk = 0.0;
        for (int i = 0; i < 120; ++i) { storm.step(dt); pk = std::max(pk, storm.maxStretch()); }
        check("storm wind stays finite with bounded stretch", finiteStrands(storm) && pk < 0.02, "peak=" + f(pk * 100, "%.3f") + "%");

        BandedStrandSim huge(sc);
        FiberAir odd; odd.density = inf; odd.kinematicViscosity = 0.0f;
        huge.enableFiberDrag(WindField3D(1e30f, nan, -1e30f), odd);
        for (int i = 0; i < 30; ++i) huge.step(dt);
        huge.enableFiberDrag(WindField3D(1e30f, nan, -1e30f));
        for (int i = 0; i < 30; ++i) huge.step(dt);
        check("extreme wind and invalid air stay finite", finiteStrands(huge));

        BandedStrandSim off(sc), plain(sc);
        off.enableFiberDrag(WindField3D(5, 0, 0));
        off.disableFiberDrag();
        for (int i = 0; i < 30; ++i) { off.step(dt); plain.step(dt); }
        check("disabled fiber drag leaves the S1 trajectory unchanged", off.stateHash() == plain.stateHash());
    }

    // 7. Determinism and allocation.
    {
        WorkerPoolConfig wc; wc.threads = 4;
        WorkerPool pool(wc);
        WindField3D field(1.0f, 0.0f, 0.0f);
        field.setCallback([](float x, float y, float, float t, float& wx, float& wy, float& wz) {
            wx = 0.5f * y; wy = 0.0f; wz = 0.3f * x + 0.1f * t;
        });
        auto run = [&](WorkerPool* wp, bool neon) {
            BandedStrandConfig sc;
            sc.count = 21; sc.nodes = 24; sc.fiber = limpFiber(0.1e-3f); sc.useNeon = neon;
            BandedStrandSim s(sc);
            s.enableFiberDrag(field);
            s.setWorkerPool(wp);
            for (int i = 0; i < 60; ++i) s.step(dt);
            return s.stateHash();
        };
        const uint64_t a = run(nullptr, true);
        check("fiber drag: 1 thread == 4 threads", a == run(&pool, true));
        check("fiber drag: SIMD == scalar", a == run(nullptr, false));

        BandedStrandConfig sc;
        sc.count = 8;
        BandedStrandSim s(sc);
        s.enableFiberDrag(field);
        BandedClothConfig cc; cc.rows = 12; cc.cols = 12;
        BandedClothSim cloth(cc);
        cloth.setWindField(field);
        s.step(dt); cloth.step(dt);
        mphys_alloc::begin();
        for (int i = 0; i < 30; ++i) { s.step(dt); cloth.step(dt); }
        mphys_alloc::end();
        check("fiber drag: zero heap allocations in steady state", mphys_alloc::count.load() == 0);
    }

    std::printf("== %d / %d passed ==\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
