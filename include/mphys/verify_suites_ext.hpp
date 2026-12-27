#pragma once

#include "mphys/cloth3d.hpp"
#include "mphys/collision3d.hpp"
#include "mphys/rigid3d.hpp"
#include "mphys/simd_neon.hpp"
#include "mphys/test_framework.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace mphys {

inline void runNeonSuite(TestSuite& suite) {
    std::cout << "\n====================================================================\n";
    std::cout << "[Module 5] ARM NEON SIMD & SoA Batch Kernel Verification\n";
    std::cout << "====================================================================\n";
    std::cout << "  Compile target: " << (kHasArmNeon ? "ARM64/NEON Hardware Intrinsics ACTIVE (<arm_neon.h>)"
                                                   : "Non-ARM Host (Scalar fallback active; cross-compile arm64-v8a for NEON)")
              << "\n";
    if (kHasArmNeon) {
        std::cout << "  [INFO] backend=ARM-NEON\n\n";
    } else {
        std::cout << "  [INFO] backend=scalar-fallback (non-ARM host; real NEON requires arm64 target)\n\n";
    }

    Capsule3Df cap{-0.8f, 0.85f, 0.20f, 0.8f, 1.05f, 0.35f, 0.25f};

    auto benchGrid = [&](int side, int frames) {
        Cloth3DConfig cfgS;
        cfgS.rows = side;
        cfgS.cols = side;
        cfgS.spacing = 1.5f / static_cast<float>(side - 1);
        cfgS.substeps = 1;
        cfgS.iterations = 2;
        cfgS.enableLRA = true;
        cfgS.enableCapsule = true;
        cfgS.useNeon = false;

        Cloth3DConfig cfgN = cfgS;
        cfgN.useNeon = true;

        Cloth3DSim simS(cfgS, cap);
        Cloth3DSim simN(cfgN, cap);

        const float dt = 1.0f / 60.0f;

        auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < frames; ++f) simS.step(dt);
        auto t1 = std::chrono::steady_clock::now();
        double usScalar = std::chrono::duration<double, std::micro>(t1 - t0).count() / frames;

        auto t2 = std::chrono::steady_clock::now();
        for (int f = 0; f < frames; ++f) simN.step(dt);
        auto t3 = std::chrono::steady_clock::now();
        double usNeon = std::chrono::duration<double, std::micro>(t3 - t2).count() / frames;

        double maxPosDiff = 0.0;
        double maxVelDiff = 0.0;
        bool finiteDiff = true;
        const auto& pS = simS.particles();
        const auto& pN = simN.particles();
        for (int i = 0; i < pS.count; ++i) {
            double dp = std::sqrt(
                double(pS.px[i] - pN.px[i]) * (pS.px[i] - pN.px[i]) +
                double(pS.py[i] - pN.py[i]) * (pS.py[i] - pN.py[i]) +
                double(pS.pz[i] - pN.pz[i]) * (pS.pz[i] - pN.pz[i]));
            double dv = std::sqrt(
                double(pS.vx[i] - pN.vx[i]) * (pS.vx[i] - pN.vx[i]) +
                double(pS.vy[i] - pN.vy[i]) * (pS.vy[i] - pN.vy[i]) +
                double(pS.vz[i] - pN.vz[i]) * (pS.vz[i] - pN.vz[i]));
            // NaN compares false against '>', so a plain max would silently drop it.
            if (!std::isfinite(dp) || !std::isfinite(dv)) finiteDiff = false;
            if (dp > maxPosDiff) maxPosDiff = dp;
            if (dv > maxVelDiff) maxVelDiff = dv;
        }
        const double pen = simN.maxCapsulePenetration();
        if (!std::isfinite(pen)) finiteDiff = false;
        return std::tuple<double, double, double, double, double, bool>{
            usScalar, usNeon, maxPosDiff, maxVelDiff, pen, finiteDiff};
    };

    auto [s1024, n1024, dp1024, dv1024, pen1024, fin1024] = benchGrid(32, 60);
    auto [s4096, n4096, dp4096, dv4096, pen4096, fin4096] = benchGrid(64, 20);

    std::cout << "  " << std::left << std::setw(18) << "SoA Grid Size"
              << std::setw(14) << "Scalar (us)"
              << std::setw(14) << "NEON (us)"
              << std::setw(12) << "Speedup"
              << std::setw(14) << "MaxPosDiff"
              << "MaxCapPen\n";
    std::cout << "  " << std::string(82, '-') << "\n";
    std::cout << "  " << std::left << std::setw(18) << "32x32 (1024 vtx)"
              << std::setw(14) << fmtDouble(s1024, 1)
              << std::setw(14) << fmtDouble(n1024, 1)
              << std::setw(12) << (fmtDouble(s1024 / std::max(1e-6, n1024), 2) + "x")
              << std::setw(14) << fmtDouble(dp1024, 7)
              << fmtDouble(pen1024, 7) << "\n";
    std::cout << "  " << std::left << std::setw(18) << "64x64 (4096 vtx)"
              << std::setw(14) << fmtDouble(s4096, 1)
              << std::setw(14) << fmtDouble(n4096, 1)
              << std::setw(12) << (fmtDouble(s4096 / std::max(1e-6, n4096), 2) + "x")
              << std::setw(14) << fmtDouble(dp4096, 7)
              << fmtDouble(pen4096, 7) << "\n\n";

    const char* pairName = kHasArmNeon ? "NEON vs Scalar" : "scalar-fallback vs Scalar";
    suite.check(std::string("SoA 1024-vertex ") + pairName + " numerical equivalence (pos diff < 1e-4)",
                fin1024 && std::isfinite(dp1024) && dp1024 <= 1e-4 &&
                    std::isfinite(dv1024) && dv1024 <= 1e-2,
                "maxPosDiff=" + fmtDouble(dp1024, 7) + " maxVelDiff=" + fmtDouble(dv1024, 6));

    suite.check(std::string("SoA 4096-vertex ") + pairName + " numerical equivalence (pos diff < 1e-4)",
                fin4096 && std::isfinite(dp4096) && dp4096 <= 1e-4 &&
                    std::isfinite(dv4096) && dv4096 <= 1e-2,
                "maxPosDiff=" + fmtDouble(dp4096, 7));

    suite.check(std::string("SoA ") + (kHasArmNeon ? "NEON" : "scalar-fallback") +
                    " batch capsule push-out achieves zero penetration (< 1e-5)",
                fin1024 && fin4096 && std::isfinite(pen1024) && pen1024 <= 1e-5 &&
                    std::isfinite(pen4096) && pen4096 <= 1e-5,
                "pen1024=" + fmtDouble(pen1024, 7) + " pen4096=" + fmtDouble(pen4096, 7));
}

inline void run3DSuite(TestSuite& suite) {
    std::cout << "\n====================================================================\n";
    std::cout << "[Module 6] 3D Physics (GJK/EPA 3D, Rigid Body Stack 3D, Cloth 3D)\n";
    std::cout << "====================================================================\n";

    // --- 6.1 3D Collision Detection (GJK + EPA) ---
    Quat qY = Quat::fromAxisAngle({0.0, 1.0, 0.0}, 35.0 * kPi / 180.0);
    Vec3 axisX = qY.rotate({1.0, 0.0, 0.0});
    OBB3D obbA{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, qY};
    OBB3D obbB{axisX * 1.65, {1.0, 1.0, 1.0}, qY};
    auto rObb = gjkEpaCollide3D(obbA, obbB);
    suite.check("3D GJK+EPA: Rotated OBB vs OBB matches analytical depth (0.35) & normal (< 1e-4)",
                rObb.colliding && std::abs(rObb.depth - 0.35) < 1e-4 &&
                (rObb.normal - axisX).len() < 1e-4,
                "depth=" + fmtDouble(rObb.depth, 5) + " normErr=" + fmtDouble((rObb.normal - axisX).len(), 6));

    Quat qTilt = Quat::fromAxisAngle(Vec3{1.0, 2.0, 1.0}.normalized(), 0.7);
    Vec3 faceN = qTilt.rotate({0.0, 1.0, 0.0});
    OBB3D obbC{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, qTilt};
    Sphere3D sph{faceN * 1.25, 0.5}; // exact penetration = (1.0 + 0.5) - 1.25 = 0.25
    auto rSph = gjkEpaCollide3D(obbC, sph);
    suite.check("3D GJK+EPA: Rotated OBB vs Sphere matches analytical depth (0.25) & normal (< 1e-4)",
                rSph.colliding && std::abs(rSph.depth - 0.25) < 1e-4 &&
                (rSph.normal - faceN).len() < 1e-4,
                "depth=" + fmtDouble(rSph.depth, 5) + " normErr=" + fmtDouble((rSph.normal - faceN).len(), 6));

    OBB3D obbD{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, Quat::identity()};
    CapsuleShape3D cap3d{{1.10, -0.4, 0.0}, {1.10, 0.4, 0.0}, 0.25}; // exact depth = (1.0+0.25)-1.10 = 0.15
    auto rCap = gjkEpaCollide3D(obbD, cap3d);
    suite.check("3D GJK+EPA: OBB vs Capsule matches analytical depth (0.15) & normal (1,0,0) (< 1e-4)",
                rCap.colliding && std::abs(rCap.depth - 0.15) < 1e-4 &&
                (rCap.normal - Vec3{1.0, 0.0, 0.0}).len() < 1e-4,
                "depth=" + fmtDouble(rCap.depth, 5));

    Sphere3D sphSep{{3.0, 0.0, 0.0}, 0.5};
    suite.check("3D GJK: Separated OBB vs Sphere reports non-colliding",
                !gjkIntersect3D(obbD, sphSep),
                "no false positive");

    // --- 6.2 Free-Rotating Asymmetric 3D Rigid Body (Conservation & Quat Norm) ---
    RigidBody3D freeBox = RigidBody3D::makeBox(2.0, 1.0, 0.5, 1.0, {0.0, 0.0, 0.0});
    freeBox.omega = {2.0, 3.0, 1.5};
    double T0 = 0.5 * freeBox.omega.dot(freeBox.inertiaWorld() * freeBox.omega);
    double L0 = (freeBox.inertiaWorld() * freeBox.omega).len();
    double maxQErr = 0.0;
    for (int i = 0; i < 600; ++i) {
        freeBox.stepFreeRotation(1.0 / 240.0);
        maxQErr = std::max(maxQErr, std::abs(freeBox.rot.norm() - 1.0));
    }
    double T1 = 0.5 * freeBox.omega.dot(freeBox.inertiaWorld() * freeBox.omega);
    double L1 = (freeBox.inertiaWorld() * freeBox.omega).len();
    double relT = std::abs(T1 - T0) / T0;
    double relL = std::abs(L1 - L0) / L0;
    suite.check("3D Free-rotating body: unit quat (< 1e-5) & rotational energy/momentum conserved (< 1e-3)",
                maxQErr < 1e-5 && relT < 1e-3 && relL < 1e-3,
                "qErr=" + fmtDouble(maxQErr, 7) + " dT/T0=" + fmtDouble(relT, 6) + " dL/L0=" + fmtDouble(relL, 6));

    // --- 6.3 3D Rigid Body 5-Layer Stacking (Equal-Mass & 50:1 Heavy Top) ---
    auto printStack3D = [](const char* title, const std::vector<Stack3DBenchResult>& rows) {
        std::cout << "\n  --- " << title << " ---\n";
        std::cout << "  " << std::left << std::setw(18) << "3D Solver"
                  << std::setw(10) << "MaxPen"
                  << std::setw(10) << "TopDrop"
                  << std::setw(11) << "Tilt(deg)"
                  << std::setw(11) << "Collapsed"
                  << std::setw(12) << "QuatErr"
                  << "us/frame\n";
        std::cout << "  " << std::string(80, '-') << "\n";
        for (const auto& r : rows) {
            std::cout << "  " << std::left << std::setw(18) << r.solverName
                      << std::setw(10) << fmtDouble(r.maxPen, 4)
                      << std::setw(10) << fmtDouble(r.topDrop, 4)
                      << std::setw(11) << fmtDouble(r.maxTiltDeg, 2)
                      << std::setw(11) << (r.collapsed ? "YES" : "NO")
                      << std::setw(12) << fmtDouble(r.maxQuatNormErr, 7)
                      << fmtDouble(r.avgFrameMicros, 1) << "\n";
        }
    };

    auto uTgs  = runStack3DBench(Solver3DType::TGS,  5, 1.0);
    auto uXpbd = runStack3DBench(Solver3DType::XPBD, 5, 1.0);
    auto uAvbd = runStack3DBench(Solver3DType::AVBD, 5, 1.0);
    printStack3D("Exp 6.1: 3D 5-Layer Equal-Mass Box Stack (150 frames)", {uTgs, uXpbd, uAvbd});

    auto hTgs  = runStack3DBench(Solver3DType::TGS,  5, 50.0);
    auto hXpbd = runStack3DBench(Solver3DType::XPBD, 5, 50.0);
    auto hAvbd = runStack3DBench(Solver3DType::AVBD, 5, 50.0);
    printStack3D("Exp 6.2: 3D 5-Layer + 50:1 Heavy Top Box Stack (150 frames)", {hTgs, hXpbd, hAvbd});

    suite.check("3D 5-layer equal-mass stack: TGS, XPBD, AVBD all stand with unit quats (< 1e-5)",
                !uTgs.collapsed && !uXpbd.collapsed && !uAvbd.collapsed &&
                uTgs.maxQuatNormErr < 1e-5 && uXpbd.maxQuatNormErr < 1e-5 && uAvbd.maxQuatNormErr < 1e-5,
                "topDrop: TGS=" + fmtDouble(uTgs.topDrop, 4) + " XPBD=" + fmtDouble(uXpbd.topDrop, 4) + " AVBD=" + fmtDouble(uAvbd.topDrop, 4));

    suite.check("3D 5-layer 50:1 heavy-top stack: 3D AVBD holds upright with minimal drop & tilt",
                !hAvbd.collapsed && hAvbd.maxTiltDeg < 5.0 && hAvbd.topDrop < 0.35,
                "AVBD topDrop=" + fmtDouble(hAvbd.topDrop, 4) + " tilt=" + fmtDouble(hAvbd.maxTiltDeg, 2) + "deg");

    // --- 6.4 3D Cloth + Wind + LRA + Tilted 3D Capsule ---
    Capsule3Df tiltedCap{-0.55f, 0.78f, 0.08f, 0.55f, 1.05f, 0.28f, 0.22f};
    auto runCloth3D = [&](bool enableLRA, bool enableCap) -> Cloth3DMetrics {
        Cloth3DConfig cfg;
        cfg.rows = 16;
        cfg.cols = 16;
        cfg.substeps = 1;
        cfg.iterations = 2;
        cfg.enableLRA = enableLRA;
        cfg.enableCapsule = enableCap;
        cfg.useNeon = true;
        Cloth3DSim sim(cfg, tiltedCap);
        Cloth3DMetrics m;
        auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < 180; ++f) {
            sim.step(1.0f / 60.0f);
            m.maxDropStretchRatio = std::max(m.maxDropStretchRatio, sim.maxDropStretch());
            m.maxEdgeStretchRatio = std::max(m.maxEdgeStretchRatio, sim.maxEdgeStretch());
            m.maxCapsulePenetration = std::max(m.maxCapsulePenetration, sim.maxCapsulePenetration());
        }
        auto t1 = std::chrono::steady_clock::now();
        m.avgFrameMicros = std::chrono::duration<double, std::micro>(t1 - t0).count() / 180.0;
        return m;
    };

    auto c3NoLra = runCloth3D(false, false);
    auto c3Lra   = runCloth3D(true,  false);
    auto c3Full  = runCloth3D(true,  true);

    std::cout << "\n  --- Exp 6.3: 3D Cloth (16x16 SoA/NEON, Wind + Tilted 3D Capsule) ---\n";
    std::cout << "  " << std::left << std::setw(26) << "Configuration"
              << std::setw(14) << "MaxDropStr%"
              << std::setw(14) << "MaxEdgeStr%"
              << std::setw(14) << "MaxCapPen"
              << "us/frame\n";
    std::cout << "  " << std::string(78, '-') << "\n";
    auto printC3 = [](const char* label, const Cloth3DMetrics& m) {
        std::cout << "  " << std::left << std::setw(26) << label
                  << std::setw(14) << fmtDouble(m.maxDropStretchRatio * 100.0, 2)
                  << std::setw(14) << fmtDouble(m.maxEdgeStretchRatio * 100.0, 2)
                  << std::setw(14) << fmtDouble(m.maxCapsulePenetration, 6)
                  << fmtDouble(m.avgFrameMicros, 1) << "\n";
    };
    printC3("3D Cloth (no LRA/Cap)", c3NoLra);
    printC3("3D Cloth + LRA",        c3Lra);
    printC3("3D Cloth + LRA + Cap",  c3Full);
    std::cout << "\n";

    suite.check("3D Cloth (gravity + wind): LRA significantly suppresses dynamic over-stretching",
                c3Lra.maxDropStretchRatio < c3NoLra.maxDropStretchRatio * 0.5 &&
                c3Lra.maxDropStretchRatio <= 0.025,
                "dropStretch: " + fmtDouble(c3NoLra.maxDropStretchRatio * 100.0, 2) + "% -> " +
                fmtDouble(c3Lra.maxDropStretchRatio * 100.0, 2) + "%");

    suite.check("3D Cloth: Tilted 3D capsule proxy eliminates penetration (< 1e-5) for all 256 vertices",
                c3Lra.maxCapsulePenetration > 0.05 && c3Full.maxCapsulePenetration < 1e-5,
                "unconstrained=" + fmtDouble(c3Lra.maxCapsulePenetration, 4) + "m -> pushed=" + fmtDouble(c3Full.maxCapsulePenetration, 7) + "m");
}

} // namespace mphys
