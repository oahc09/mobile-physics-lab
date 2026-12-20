#pragma once

#include "mphys/cloth.hpp"
#include "mphys/collision.hpp"
#include "mphys/integrators.hpp"
#include "mphys/solvers.hpp"
#include "mphys/test_framework.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace mphys {

inline void runIntegratorsSuite(TestSuite& suite) {
    std::cout << "\n====================================================================\n";
    std::cout << "[Module 1] Numerical Integrators Theory Verification\n";
    std::cout << "====================================================================\n";

    const OscillatorParams base{1.0, 100.0, 0.0}; // omega = 10 rad/s
    const OscillatorState init{1.0, 0.0};
    const double dt = 0.05; // omega * h = 0.5 < 2
    const int steps = 400;

    auto expTraj = simulateOscillator(IntegratorType::ExplicitEuler, init, base, dt, steps);
    auto symTraj = simulateOscillator(IntegratorType::SymplecticEuler, init, base, dt, steps);
    auto impTraj = simulateOscillator(IntegratorType::ImplicitBackwardEuler, init, base, dt, steps);

    // High-stiffness / large-step regime: omega = 100 rad/s, h = 0.03 => omega*h = 3.0 > 2
    const OscillatorParams stiff{1.0, 10000.0, 0.0};
    const double dtStiff = 0.03;
    auto symUnstable = simulateOscillator(IntegratorType::SymplecticEuler, init, stiff, dtStiff, 100);
    auto impStiff    = simulateOscillator(IntegratorType::ImplicitBackwardEuler, init, stiff, dtStiff, 100);

    std::cout << std::left << std::setw(26) << "Integrator / Regime"
              << std::setw(10) << "omega*h"
              << std::setw(14) << "E_init"
              << std::setw(14) << "E_final"
              << std::setw(14) << "E_max/E0"
              << "Behavior\n";
    std::cout << std::string(88, '-') << "\n";
    auto printRow = [](const char* label, double wh, const OscillatorParams&, const IntegratorTrajectory& t, const char* note) {
        std::cout << std::left << std::setw(26) << label
                  << std::setw(10) << fmtDouble(wh, 2)
                  << std::setw(14) << fmtDouble(t.initialEnergy, 2)
                  << std::setw(14) << (t.finalEnergy > 1e6 ? ">1e6" : fmtDouble(t.finalEnergy, 4))
                  << std::setw(14) << (t.maxEnergy / t.initialEnergy > 1e4 ? ">1e4" : fmtDouble(t.maxEnergy / t.initialEnergy, 4))
                  << note << "\n";
    };
    printRow("Explicit Euler", 0.5, base, expTraj, "Monotonic energy blow-up");
    printRow("Symplectic Euler", 0.5, base, symTraj, "Bounded energy oscillation");
    printRow("Implicit Backward Euler", 0.5, base, impTraj, "Monotonic numerical damping");
    printRow("Symplectic (stiff)", 3.0, stiff, symUnstable, "Diverges outside omega*h<2");
    printRow("Implicit (stiff)", 3.0, stiff, impStiff, "Unconditionally stable, damped");
    std::cout << "\n";

    suite.check("Explicit Euler energy monotonically diverges (omega*h=0.5)",
                expTraj.monotonicIncrease && (expTraj.finalEnergy > expTraj.initialEnergy * 100.0),
                "E_final/E0 = " + fmtDouble(expTraj.finalEnergy / expTraj.initialEnergy, 2));

    // Analytical amplification factor per step for Explicit Euler: E_{n+1}/E_n = 1 + (omega*h)^2
    double expectedRatio = std::pow(1.0 + 0.5 * 0.5, 10);
    auto exp10 = simulateOscillator(IntegratorType::ExplicitEuler, init, base, dt, 10);
    double actualRatio = exp10.finalEnergy / exp10.initialEnergy;
    suite.check("Explicit Euler matches exact growth (1 + (omega*h)^2)^N",
                std::abs(actualRatio - expectedRatio) < 1e-9,
                "actual=" + fmtDouble(actualRatio, 6) + " exact=" + fmtDouble(expectedRatio, 6));

    // Symplectic Euler bounded energy for omega*h < 2
    double symBound = (symTraj.maxEnergy - symTraj.minEnergy) / symTraj.initialEnergy;
    suite.check("Symplectic Euler keeps energy bounded for omega*h=0.5 < 2",
                symTraj.finite && symTraj.maxEnergy < symTraj.initialEnergy * 1.4 &&
                symTraj.minEnergy > symTraj.initialEnergy * 0.7,
                "E_range/E0 = " + fmtDouble(symBound, 4));

    suite.check("Symplectic Euler diverges beyond stability boundary (omega*h=3.0 > 2)",
                !symUnstable.finite || (symUnstable.finalEnergy > symUnstable.initialEnergy * 1e6),
                "E_final/E0 > 1e6");

    suite.check("Implicit Backward Euler unconditionally stable at omega*h=3.0 with numerical damping",
                impStiff.finite && impStiff.monotonicDecrease &&
                impStiff.finalEnergy < impStiff.initialEnergy * 0.01,
                "E_final/E0 = " + fmtDouble(impStiff.finalEnergy / impStiff.initialEnergy, 6));

    suite.check("Implicit Backward Euler exhibits monotonic numerical damping at omega*h=0.5",
                impTraj.finite && impTraj.monotonicDecrease &&
                impTraj.finalEnergy < impTraj.initialEnergy * 0.05,
                "E_final/E0 = " + fmtDouble(impTraj.finalEnergy / impTraj.initialEnergy, 6));
}

inline void runCollisionSuite(TestSuite& suite) {
    std::cout << "\n====================================================================\n";
    std::cout << "[Module 2] Collision Detection (GJK / EPA / SAT / CCD) Verification\n";
    std::cout << "====================================================================\n";

    // Case 1: Axis-aligned overlapping boxes with exact analytical depth = 0.35, normal = (1, 0)
    auto boxA = makeBoxPoly({0.0, 0.0}, 1.0, 1.0, 0.0);
    auto boxB = makeBoxPoly({1.65, 0.1}, 1.0, 1.0, 0.0);
    auto epa1 = gjkEpaCollide(boxA, boxB);
    auto sat1 = satCollide(boxA, boxB);

    suite.check("AA Box overlap: GJK+EPA matches analytical depth (0.35) & normal (1,0)",
                epa1.colliding && std::abs(epa1.depth - 0.35) < 1e-4 &&
                (epa1.normal - Vec2{1.0, 0.0}).len() < 1e-4,
                "depth=" + fmtDouble(epa1.depth, 5) + " n=(" + fmtDouble(epa1.normal.x, 4) + "," + fmtDouble(epa1.normal.y, 4) + ")");

    suite.check("AA Box overlap: GJK+EPA agrees with SAT (< 1e-4)",
                sat1.colliding && std::abs(epa1.depth - sat1.depth) < 1e-4 &&
                (epa1.normal - sat1.normal).len() < 1e-4,
                "|d_epa - d_sat|=" + fmtDouble(std::abs(epa1.depth - sat1.depth), 6));

    // Case 2: Separated boxes
    auto boxSep = makeBoxPoly({2.5, 0.0}, 1.0, 1.0, 0.3);
    suite.check("Separated boxes: both GJK and SAT report non-colliding",
                !gjkIntersect(boxA, boxSep) && !satCollide(boxA, boxSep).colliding,
                "no false positive");

    // Case 3: Rotated arbitrary convex polygons (pentagon vs rotated box)
    auto pent = makeRegularPoly({0.0, 0.0}, 1.0, 5, 0.25);
    auto rotBox = makeBoxPoly({1.15, 0.35}, 0.7, 0.5, 0.65);
    auto epa3 = gjkEpaCollide(pent, rotBox);
    auto sat3 = satCollide(pent, rotBox);
    double depthErr3 = std::abs(epa3.depth - sat3.depth);
    double normErr3 = (epa3.normal - sat3.normal).len();
    suite.check("Rotated pentagon vs OBB: GJK+EPA matches SAT (< 1e-4)",
                epa3.colliding && sat3.colliding && depthErr3 < 1e-4 && normErr3 < 1e-4,
                "epa_d=" + fmtDouble(epa3.depth, 5) + " sat_d=" + fmtDouble(sat3.depth, 5) + " norm_err=" + fmtDouble(normErr3, 6));

    // Case 4: Hexagon vs Triangle deep overlap
    auto hex = makeRegularPoly({-0.2, 0.1}, 1.2, 6, 0.4);
    auto tri = makeRegularPoly({0.8, 0.3}, 0.9, 3, -0.5);
    auto epa4 = gjkEpaCollide(hex, tri);
    auto sat4 = satCollide(hex, tri);
    double depthErr4 = std::abs(epa4.depth - sat4.depth);
    double normErr4 = (epa4.normal - sat4.normal).len();
    suite.check("Hexagon vs Triangle overlap: GJK+EPA matches SAT (< 1e-4)",
                epa4.colliding && sat4.colliding && depthErr4 < 1e-4 && normErr4 < 1e-4,
                "epa_d=" + fmtDouble(epa4.depth, 5) + " sat_d=" + fmtDouble(sat4.depth, 5));

    // Case 5: High-speed tunneling vs Speculative Contact & Swept CCD
    // Bullet at x=0.0, hx=0.1, moving at vx=120 m/s, dt=1/60s => dx=2.0m/frame
    // Thin wall at x=1.0, hx=0.05 => gap = 1.0 - 0.0 - (0.1 + 0.05) = 0.85m, exact TOI = 0.85 / 2.0 = 0.425
    AABB2D bullet{{0.0, 0.0}, {0.1, 0.1}};
    AABB2D wall{{1.0, 0.0}, {0.05, 5.0}};
    Vec2 vel{120.0, 0.0};
    double dt = 1.0 / 60.0;

    auto disc = stepDiscreteAABB(bullet, vel, wall, dt);
    auto spec = stepSpeculativeAABB(bullet, vel, wall, dt);
    auto ccd  = stepSweptCCDAABB(bullet, vel, wall, dt);

    std::cout << "\n  High-Speed Tunneling Test (vx=120 m/s, dt=1/60s, wall@x=1.0):\n";
    std::cout << "    Discrete   : hit=" << (disc.hit ? "YES" : "NO ") << " final_x=" << fmtDouble(disc.finalCenter.x, 4) << " (tunneled!)\n";
    std::cout << "    Speculative: hit=" << (spec.hit ? "YES" : "NO ") << " final_x=" << fmtDouble(spec.finalCenter.x, 4) << " toi=" << fmtDouble(spec.toi, 4) << "\n";
    std::cout << "    Swept CCD  : hit=" << (ccd.hit  ? "YES" : "NO ") << " final_x=" << fmtDouble(ccd.finalCenter.x, 4)  << " toi=" << fmtDouble(ccd.toi, 4)  << "\n\n";

    suite.check("High-speed discrete step misses thin wall (demonstrates tunneling)",
                !disc.hit && disc.finalCenter.x > wall.center.x + wall.halfExtents.x,
                "final_x=" + fmtDouble(disc.finalCenter.x, 3) + " > wall_x=1.05");

    suite.check("Speculative contact intercepts high-speed bullet at wall surface (x=0.85)",
                spec.hit && std::abs(spec.finalCenter.x - 0.85) < 1e-6 && std::abs(spec.toi - 0.425) < 1e-6,
                "final_x=" + fmtDouble(spec.finalCenter.x, 4) + " toi=" + fmtDouble(spec.toi, 4));

    suite.check("Swept CCD computes exact TOI (0.425) and blocks tunneling",
                ccd.hit && std::abs(ccd.finalCenter.x - 0.85) < 1e-6 && std::abs(ccd.toi - 0.425) < 1e-6,
                "final_x=" + fmtDouble(ccd.finalCenter.x, 4) + " toi=" + fmtDouble(ccd.toi, 4));
}

inline void runSolversSuite(TestSuite& suite) {
    std::cout << "\n====================================================================\n";
    std::cout << "[Module 3] Equal-Budget Rigid Body Solvers (60fps, 8 sweeps/frame)\n";
    std::cout << "====================================================================\n";

    auto printStackTable = [](const char* title, const std::vector<StackBenchResult>& rows) {
        std::cout << "\n  --- " << title << " ---\n";
        std::cout << "  " << std::left << std::setw(18) << "Solver"
                  << std::setw(10) << "MaxPen"
                  << std::setw(10) << "TopDrop"
                  << std::setw(11) << "JitterRMS"
                  << std::setw(10) << "Tilt(deg)"
                  << std::setw(11) << "Collapsed"
                  << "us/frame\n";
        std::cout << "  " << std::string(78, '-') << "\n";
        for (const auto& r : rows) {
            std::cout << "  " << std::left << std::setw(18) << r.solverName
                      << std::setw(10) << fmtDouble(r.maxPen, 4)
                      << std::setw(10) << fmtDouble(r.topDrop, 4)
                      << std::setw(11) << fmtDouble(r.jitterRms, 4)
                      << std::setw(10) << fmtDouble(r.finalMaxTiltDeg, 1)
                      << std::setw(11) << (r.collapsed ? "YES" : "NO")
                      << fmtDouble(r.avgFrameMicros, 1) << "\n";
        }
    };

    // 3.1 Uniform 10-box stack
    PGSSolver  pgsU(8);
    TGSSolver  tgsU(4, 2, 30.0, 10.0, false);
    XPBDSolver xpbd8U(8, 1);
    XPBDSolver xpbd4U(4, 2);
    AVBDSolver avbdU(4, 2, 1e5, 0.99, 0.99, false);

    auto sPgsU   = runStackBench(pgsU, false);
    auto sTgsU   = runStackBench(tgsU, false);
    auto sXpbd8U = runStackBench(xpbd8U, false);
    auto sXpbd4U = runStackBench(xpbd4U, false);
    auto sAvbdU  = runStackBench(avbdU, false);
    printStackTable("Exp 3.1: 10-Box Equal-Mass Stack (180 frames)", {sPgsU, sTgsU, sXpbd8U, sXpbd4U, sAvbdU});

    // 3.2 Heavy 100:1 top box stack
    PGSSolver  pgsH(8);
    TGSSolver  tgsH(4, 2, 30.0, 10.0, false);
    XPBDSolver xpbd8H(8, 1);
    XPBDSolver xpbd4H(4, 2);
    AVBDSolver avbdH(4, 2, 1e5, 0.99, 0.99, false);

    auto sPgsH   = runStackBench(pgsH, true);
    auto sTgsH   = runStackBench(tgsH, true);
    auto sXpbd8H = runStackBench(xpbd8H, true);
    auto sXpbd4H = runStackBench(xpbd4H, true);
    auto sAvbdH  = runStackBench(avbdH, true);
    printStackTable("Exp 3.2: 10-Box + 100:1 Heavy Top Stack (180 frames)", {sPgsH, sTgsH, sXpbd8H, sXpbd4H, sAvbdH});

    // 3.3 20-link pendulum chain (1:1 and 100:1)
    auto printChainTable = [](const char* title, const std::vector<ChainBenchResult>& rows) {
        std::cout << "\n  --- " << title << " ---\n";
        std::cout << "  " << std::left << std::setw(18) << "Solver"
                  << std::setw(13) << "MaxStretch"
                  << std::setw(13) << "FinalStretch"
                  << std::setw(11) << "E_final/E0"
                  << "us/frame\n";
        std::cout << "  " << std::string(64, '-') << "\n";
        for (const auto& r : rows) {
            std::cout << "  " << std::left << std::setw(18) << r.solverName
                      << std::setw(13) << fmtDouble(r.maxStretch, 4)
                      << std::setw(13) << fmtDouble(r.finalStretch, 4)
                      << std::setw(11) << fmtDouble(r.energyFinal, 4)
                      << fmtDouble(r.avgFrameMicros, 1) << "\n";
        }
    };

    PGSSolver  pgsC1(8), pgsC100(8);
    TGSSolver  tgsC1(4, 2, 30.0, 10.0, false), tgsC100(4, 2, 30.0, 10.0, false);
    XPBDSolver xpbd8C1(8, 1), xpbd8C100(8, 1);
    XPBDSolver xpbd4C1(4, 2), xpbd4C100(4, 2);
    AVBDSolver avbdC1(4, 2, 1e5, 0.99, 0.99, false), avbdC100(4, 2, 1e5, 0.99, 0.99, false);

    auto cPgs1    = runChainBench(pgsC1, 1.0);
    auto cTgs1    = runChainBench(tgsC1, 1.0);
    auto cXpbd8_1 = runChainBench(xpbd8C1, 1.0);
    auto cXpbd4_1 = runChainBench(xpbd4C1, 1.0);
    auto cAvbd1   = runChainBench(avbdC1, 1.0);
    printChainTable("Exp 3.3a: 20-Link Pendulum Chain (1:1 Mass Ratio)", {cPgs1, cTgs1, cXpbd8_1, cXpbd4_1, cAvbd1});

    auto cPgs100    = runChainBench(pgsC100, 100.0);
    auto cTgs100    = runChainBench(tgsC100, 100.0);
    auto cXpbd8_100 = runChainBench(xpbd8C100, 100.0);
    auto cXpbd4_100 = runChainBench(xpbd4C100, 100.0);
    auto cAvbd100   = runChainBench(avbdC100, 100.0);
    printChainTable("Exp 3.3b: 20-Link Pendulum Chain (100:1 Heavy Tip)", {cPgs100, cTgs100, cXpbd8_100, cXpbd4_100, cAvbd100});

    // 3.4 AVBD beta & gamma sensitivity
    std::cout << "\n  --- Exp 3.4: AVBD beta / gamma Sensitivity (100:1 Stack & Chain) ---\n";
    const double betas[] = {1e2, 1e4, 1e5, 1e6};
    StackBenchResult avbdBetaLow, avbdBetaHigh;
    ChainBenchResult avbdChainBetaLow, avbdChainBetaHigh;
    for (double beta : betas) {
        AVBDSolver s1(4, 2, beta, 0.99, 0.99, false);
        AVBDSolver s2(4, 2, beta, 0.99, 0.99, false);
        auto st = runStackBench(s1, true);
        auto ch = runChainBench(s2, 100.0);
        if (beta == 1e2) { avbdBetaLow = st; avbdChainBetaLow = ch; }
        if (beta == 1e6) { avbdBetaHigh = st; avbdChainBetaHigh = ch; }
        std::cout << "    beta=" << std::setw(7) << beta
                  << " | stack maxPen=" << fmtDouble(st.maxPen, 4)
                  << " collapsed=" << (st.collapsed ? "YES" : "NO ")
                  << " | chain maxStretch=" << fmtDouble(ch.maxStretch, 4)
                  << " E=" << fmtDouble(ch.energyFinal, 3) << "\n";
    }

    const double gammas[] = {0.5, 0.9, 0.99};
    StackBenchResult avbdGammaLow, avbdGammaGood;
    for (double gamma : gammas) {
        AVBDSolver s1(4, 2, 1e5, 0.99, gamma, false);
        AVBDSolver s2(4, 2, 1e5, 0.99, gamma, false);
        auto st = runStackBench(s1, true);
        auto ch = runChainBench(s2, 100.0);
        if (gamma == 0.5)  avbdGammaLow = st;
        if (gamma == 0.99) avbdGammaGood = st;
        std::cout << "    gamma=" << std::setw(6) << gamma
                  << " | stack maxPen=" << fmtDouble(st.maxPen, 4)
                  << " jitter=" << fmtDouble(st.jitterRms, 4)
                  << " collapsed=" << (st.collapsed ? "YES" : "NO ")
                  << " | chain maxStretch=" << fmtDouble(ch.maxStretch, 4) << "\n";
    }
    std::cout << "\n";

    // Quantitative theory assertions
    suite.check("Equal-mass 10-box stack: all 5 solver configs remain standing",
                !sPgsU.collapsed && !sTgsU.collapsed && !sXpbd8U.collapsed && !sXpbd4U.collapsed && !sAvbdU.collapsed,
                "TGS jitter=" + fmtDouble(sTgsU.jitterRms, 4) + " XPBD(8x1) maxPen=" + fmtDouble(sXpbd8U.maxPen, 4));

    suite.check("Equal-mass stack: TGS Soft Step achieves lowest steady-state jitter (< 0.01)",
                sTgsU.jitterRms < 0.01 && sTgsU.jitterRms < sPgsU.jitterRms,
                "TGS=" + fmtDouble(sTgsU.jitterRms, 4) + " vs PGS=" + fmtDouble(sPgsU.jitterRms, 4));

    suite.check("100:1 Heavy-top stack: PGS/TGS/XPBD collapse under 8-sweep budget while AVBD holds upright",
                sPgsH.collapsed && sTgsH.collapsed && sXpbd8H.collapsed && !sAvbdH.collapsed,
                "AVBD topDrop=" + fmtDouble(sAvbdH.topDrop, 4) + " tilt=" + fmtDouble(sAvbdH.finalMaxTiltDeg, 1) + "deg");

    suite.check("20-link chain (100:1): TGS & AVBD vastly outperform PGS on stretch",
                cTgs100.maxStretch < 0.15 && cAvbd100.maxStretch < 0.2 && cPgs100.maxStretch > 1.0,
                "PGS=" + fmtDouble(cPgs100.maxStretch, 4) + " TGS=" + fmtDouble(cTgs100.maxStretch, 4) + " AVBD=" + fmtDouble(cAvbd100.maxStretch, 4));

    suite.check("20-link chain: XPBD 4x2 avoids 8x1 single-pass energy drift & cuts 100:1 stretch (>2x)",
                cXpbd4_100.maxStretch < cXpbd8_100.maxStretch * 0.5 &&
                cXpbd4_100.energyFinal < 1.05 && cXpbd8_100.energyFinal > 1.3,
                "4x2 stretch=" + fmtDouble(cXpbd4_100.maxStretch, 4) + " E=" + fmtDouble(cXpbd4_100.energyFinal, 3) +
                " vs 8x1 stretch=" + fmtDouble(cXpbd8_100.maxStretch, 4) + " E=" + fmtDouble(cXpbd8_100.energyFinal, 3));

    suite.check("AVBD beta sensitivity: low beta (1e2) collapses 100:1 stack, high beta (1e6) tightens pen & stretch",
                avbdBetaLow.collapsed && !avbdBetaHigh.collapsed &&
                avbdBetaHigh.maxPen < avbdBetaLow.maxPen * 0.1 &&
                avbdChainBetaHigh.maxStretch < avbdChainBetaLow.maxStretch * 0.1,
                "pen: " + fmtDouble(avbdBetaLow.maxPen, 4) + " -> " + fmtDouble(avbdBetaHigh.maxPen, 4));

    suite.check("AVBD gamma sensitivity: aggressive decay (0.5) loses warm-start & collapses, gamma=0.99 stabilizes",
                avbdGammaLow.collapsed && !avbdGammaGood.collapsed,
                "pen: " + fmtDouble(avbdGammaLow.maxPen, 4) + " -> " + fmtDouble(avbdGammaGood.maxPen, 4));
}

inline void runClothSuite(TestSuite& suite) {
    std::cout << "\n====================================================================\n";
    std::cout << "[Module 4] Mobile Cloth (16x16 XPBD + Bending + LRA + Capsule Proxy)\n";
    std::cout << "====================================================================\n";

    // Horizontal limb capsule positioned directly in the dynamic swing path of the 16x16 cloth
    Capsule3D capsule{{-0.55, 0.90, 0.15}, {0.55, 0.90, 0.15}, 0.22};
    const int frames = 180;
    const double dt = 1.0 / 60.0;

    auto runClothCase = [&](bool enableLRA, bool enableCapsule) -> ClothMetrics {
        ClothConfig cfg;
        cfg.rows = 16;
        cfg.cols = 16;
        cfg.spacing = 0.1;
        cfg.substeps = 1;
        cfg.iterations = 2; // Tight mobile budget: 2 sweeps/frame
        cfg.enableLRA = enableLRA;
        cfg.lraMaxStretchRatio = 1.02;
        cfg.enableCapsule = enableCapsule;

        ClothSim sim(cfg, capsule);
        ClothMetrics m;

        auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < frames; ++f) {
            sim.step(dt);
            m.maxStructuralStretchRatio = std::max(m.maxStructuralStretchRatio, sim.maxStructuralStretch());
            m.maxHeightDropRatio = std::max(m.maxHeightDropRatio, sim.bottomDropStretchRatio());
            m.maxCapsulePenetration = std::max(m.maxCapsulePenetration, sim.maxCapsulePenetration());
        }
        auto t1 = std::chrono::steady_clock::now();
        m.avgFrameMicros = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(frames);
        return m;
    };

    auto noLraNoCap = runClothCase(false, false);
    auto withLraNoCap = runClothCase(true, false);
    auto noLraWithCap = runClothCase(false, true);
    auto fullMobile = runClothCase(true, true);

    std::cout << "  " << std::left << std::setw(26) << "Cloth Configuration"
              << std::setw(14) << "MaxDropStr%"
              << std::setw(15) << "MaxEdgeStr%"
              << std::setw(14) << "MaxCapPen"
              << std::setw(11) << "us/frame"
              << "% of 16.67ms\n";
    std::cout << "  " << std::string(90, '-') << "\n";
    auto printCloth = [](const char* label, const ClothMetrics& m) {
        std::cout << "  " << std::left << std::setw(26) << label
                  << std::setw(14) << fmtDouble(m.maxHeightDropRatio * 100.0, 2)
                  << std::setw(15) << fmtDouble(m.maxStructuralStretchRatio * 100.0, 2)
                  << std::setw(14) << fmtDouble(m.maxCapsulePenetration, 6)
                  << std::setw(11) << fmtDouble(m.avgFrameMicros, 1)
                  << fmtDouble(m.avgFrameMicros / 16666.7 * 100.0, 2) << "%\n";
    };
    printCloth("XPBD only (no LRA/Cap)", noLraNoCap);
    printCloth("XPBD + LRA (no Cap)", withLraNoCap);
    printCloth("XPBD + Capsule (no LRA)", noLraWithCap);
    printCloth("XPBD + LRA + Capsule", fullMobile);
    std::cout << "\n";

    suite.check("LRA significantly suppresses over-stretching under low 1x2 mobile budget",
                withLraNoCap.maxHeightDropRatio < noLraNoCap.maxHeightDropRatio * 0.5 &&
                withLraNoCap.maxHeightDropRatio <= 0.025,
                "dropStretch: " + fmtDouble(noLraNoCap.maxHeightDropRatio * 100.0, 2) + "% -> " +
                fmtDouble(withLraNoCap.maxHeightDropRatio * 100.0, 2) + "%");

    suite.check("Without capsule push-out, cloth penetrates capsule proxy (confirms active collision)",
                withLraNoCap.maxCapsulePenetration > 0.1,
                "unconstrained pen=" + fmtDouble(withLraNoCap.maxCapsulePenetration, 4) + "m");

    suite.check("Capsule proxy push-out eliminates penetration (< 1e-5) for all 256 vertices",
                fullMobile.maxCapsulePenetration < 1e-5,
                "maxPen=" + fmtDouble(fullMobile.maxCapsulePenetration, 7) + "m");

    suite.check("Full 16x16 mobile cloth runs well within mobile CPU physics budget (< 1000 us/frame)",
                fullMobile.avgFrameMicros < 1000.0,
                fmtDouble(fullMobile.avgFrameMicros, 1) + " us/frame (" +
                fmtDouble(fullMobile.avgFrameMicros / 16666.7 * 100.0, 2) + "% of 60fps budget)");
}

} // namespace mphys
