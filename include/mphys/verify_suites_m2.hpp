#pragma once

#include "mphys/cloth3d.hpp"
#include "mphys/cosserat.hpp"
#include "mphys/softbody.hpp"
#include "mphys/test_framework.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

namespace mphys {

inline void runSoftBodyCosseratSuite(TestSuite& suite) {
    std::cout << "\n[Suite 8] Soft Bodies (Projective Dynamics, VBD & XPBD 3D Tet), Cosserat Rod & Cloth Self-Collision\n";

    // 8.1 Projective Dynamics (Cholesky Local-Global) vs Explicit Springs at large dt
    const int nNodes = 8;
    std::vector<Vec3> pdPos(nNodes);
    std::vector<double> pdInvM(nNodes, 1.0 / 0.2);
    pdInvM[0] = 0.0;
    std::vector<PDSpring> springs;
    for (int i = 0; i < nNodes; ++i) {
        pdPos[i] = {static_cast<double>(i) * 0.2, 2.0, 0.0};
        if (i + 1 < nNodes) springs.push_back({i, i + 1, 0.2, 4000.0});
    }

    const double largeDt = 1.0 / 20.0;
    ProjectiveDynamicsSim pd(pdPos, pdInvM, springs, largeDt, -10.0);
    for (int f = 0; f < 40; ++f) pd.step(10, -9.81);

    std::vector<Vec3> exPos = pdPos;
    std::vector<Vec3> exVel(nNodes, Vec3{0.0, 0.0, 0.0});
    bool explicitBlewUp = false;
    for (int f = 0; f < 40; ++f) {
        std::vector<Vec3> forces(nNodes, Vec3{0.0, -9.81 * 0.2, 0.0});
        for (const auto& sp : springs) {
            Vec3 d = exPos[sp.a] - exPos[sp.b];
            double l = d.len();
            if (l > 1e-12) {
                Vec3 fvec = (d / l) * (-sp.weight * (l - sp.restLen));
                forces[sp.a] += fvec;
                forces[sp.b] -= fvec;
            }
        }
        for (int i = 1; i < nNodes; ++i) {
            exVel[i] += forces[i] * (pdInvM[i] * largeDt);
            exPos[i] += exVel[i] * largeDt;
            if (!std::isfinite(exPos[i].y) || exPos[i].len() > 1e4) {
                explicitBlewUp = true;
            }
        }
        if (explicitBlewUp) break;
    }

    suite.check("Projective Dynamics stays unconditionally stable at large dt=50ms (explicit blows up)",
                !pd.hasNaN() && pd.maxSpringStrain() < 0.08 && explicitBlewUp,
                "pdMaxStrain=" + fmtDouble(pd.maxSpringStrain() * 100.0, 2) +
                "%, explicitExploded=" + std::string(explicitBlewUp ? "true" : "false"));

    // 8.2 XPBD & VBD 3D Tetrahedral Soft Body Drop + Bounce + Volume Preservation
    TetMesh3D mesh = makeTetCubeMesh(2, 2, 2, 0.8, {0.0, 1.3, 0.0}, 2.0);
    XPBDTetSoftBody xpbdSoft(mesh, 2.5e-3, 1e-4, 0.0);
    VBDTetSoftBody  vbdSoft(mesh, 1400.0, 22000.0, 0.0);

    const double dt = 1.0 / 60.0;
    double xpbdMinY = 1e9, xpbdReboundY = -1e9, xpbdMinDet = 1e9;
    double vbdMinY  = 1e9, vbdReboundY  = -1e9, vbdMinDet  = 1e9;
    bool xpbdHitLow = false, vbdHitLow = false;

    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < 90; ++f) {
        xpbdSoft.step(dt, 4, 5, -9.81);
        double cy = xpbdSoft.centerOfMassY();
        xpbdMinDet = std::min(xpbdMinDet, xpbdSoft.minTetDetF());
        if (cy < xpbdMinY) xpbdMinY = cy;
        if (f > 20 && cy < 0.48) xpbdHitLow = true;
        if (xpbdHitLow && cy > xpbdReboundY) xpbdReboundY = cy;
    }
    auto t1 = std::chrono::steady_clock::now();

    auto t2 = std::chrono::steady_clock::now();
    for (int f = 0; f < 90; ++f) {
        vbdSoft.step(dt, 4, 6, -9.81);
        double cy = vbdSoft.centerOfMassY();
        vbdMinDet = std::min(vbdMinDet, vbdSoft.minTetDetF());
        if (cy < vbdMinY) vbdMinY = cy;
        if (f > 20 && cy < 0.48) vbdHitLow = true;
        if (vbdHitLow && cy > vbdReboundY) vbdReboundY = cy;
    }
    auto t3 = std::chrono::steady_clock::now();

    double xpbdMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / 90.0;
    double vbdMs  = std::chrono::duration<double, std::milli>(t3 - t2).count() / 90.0;

    suite.check("XPBD 3D Tet SoftBody preserves positive volume (detF>0) and rebounds elastically",
                xpbdMinDet > 0.2 && std::abs(xpbdSoft.totalVolumeRatio() - 1.0) < 0.08 &&
                (xpbdReboundY - xpbdMinY) > 0.08,
                "minDetF=" + fmtDouble(xpbdMinDet, 3) +
                ", volRatio=" + fmtDouble(xpbdSoft.totalVolumeRatio(), 3) +
                ", bounce=" + fmtDouble(xpbdReboundY - xpbdMinY, 3) + "m, " + fmtDouble(xpbdMs, 3) + "ms/f");

    suite.check("VBD 3D Tet SoftBody (3x3 Newton + graph colors) preserves volume & rebounds",
                vbdSoft.colorCount() >= 4 && vbdMinDet > 0.2 &&
                std::abs(vbdSoft.totalVolumeRatio() - 1.0) < 0.12 &&
                (vbdReboundY - vbdMinY) > 0.08,
                "colors=" + std::to_string(vbdSoft.colorCount()) +
                ", minDetF=" + fmtDouble(vbdMinDet, 3) +
                ", volRatio=" + fmtDouble(vbdSoft.totalVolumeRatio(), 3) +
                ", bounce=" + fmtDouble(vbdReboundY - vbdMinY, 3) + "m, " + fmtDouble(vbdMs, 3) + "ms/f");

    // 8.3 Cosserat Rod: Bend Stiffness Control + Twist Propagation + Unit Quats
    CosseratConfig stiffCfg;
    stiffCfg.numSegments = 10;
    stiffCfg.bendCompliance = 1e-4;
    stiffCfg.twistCompliance = 2e-5;
    CosseratRodSim stiffRod(stiffCfg, {0.0, 2.0, 0.0}, {1.0, 0.0, 0.0});

    CosseratConfig flexCfg = stiffCfg;
    flexCfg.bendCompliance = 2.0;
    CosseratRodSim flexRod(flexCfg, {0.0, 2.0, 0.0}, {1.0, 0.0, 0.0});

    for (int f = 0; f < 60; ++f) {
        stiffRod.step(dt, 4, 10);
        flexRod.step(dt, 4, 10);
    }

    suite.check("Cosserat Rod cantilever droop responds to bend compliance (stiff < flexible)",
                stiffRod.tipDroopY() < flexRod.tipDroopY() * 0.65 &&
                stiffRod.maxQuatNormError() < 1e-6 && flexRod.maxQuatNormError() < 1e-6,
                "stiffDroop=" + fmtDouble(stiffRod.tipDroopY(), 3) +
                "m vs flexDroop=" + fmtDouble(flexRod.tipDroopY(), 3) +
                "m, maxQuatErr=" + fmtDouble(std::max(stiffRod.maxQuatNormError(), flexRod.maxQuatNormError()), 8));

    CosseratConfig twistCfg = stiffCfg;
    twistCfg.gravityY = 0.0;
    twistCfg.twistCompliance = 1e-5;
    CosseratRodSim twistRod(twistCfg, {0.0, 2.0, 0.0}, {1.0, 0.0, 0.0});
    twistRod.setTipTwistPin(true, kPi * 0.5);
    for (int f = 0; f < 40; ++f) twistRod.step(dt, 4, 12);

    double midTwist = twistRod.segmentTwistRad(twistCfg.numSegments / 2);
    double tipTwist = twistRod.segmentTwistRad(twistCfg.numSegments - 1);
    suite.check("Cosserat Rod transmits torsional twist smoothly along quaternion frames",
                midTwist > 0.35 && midTwist < tipTwist && twistRod.maxQuatNormError() < 1e-6,
                "midTwist=" + fmtDouble(midTwist * 180.0 / kPi, 1) +
                "deg, tipTwist=" + fmtDouble(tipTwist * 180.0 / kPi, 1) + "deg");

    // 8.4 Cloth Self-Collision (Spatial Hash + Velocity Clamping)
    Capsule3Df dummyCap{0.0f, -10.0f, 0.0f, 0.0f, -9.0f, 0.0f, 0.1f};
    Cloth3DConfig scOff;
    scOff.rows = 12; scOff.cols = 6; scOff.spacing = 0.08f;
    scOff.pinTopRow = false; scOff.enableLRA = false; scOff.enableCapsule = false;
    scOff.enableFloor = true; scOff.floorY = 0.0f;
    scOff.windX = 0.0f; scOff.windZ = 0.0f;
    scOff.startFolded = true;
    scOff.substeps = 2; scOff.iterations = 4;
    scOff.enableSelfCollision = false;
    scOff.selfThickness = 0.05f;

    Cloth3DConfig scOn = scOff;
    scOn.enableSelfCollision = true;

    Cloth3DSim clothNoSC(scOff, dummyCap);
    Cloth3DSim clothSC(scOn, dummyCap);
    for (int f = 0; f < 45; ++f) {
        clothNoSC.step(1.0f / 60.0f);
        clothSC.step(1.0f / 60.0f);
    }

    double minDistOff = clothNoSC.minNonAdjacentDistance();
    double minDistOn  = clothSC.minNonAdjacentDistance();
    suite.check("Cloth Self-Collision prevents folded-layer interpenetration (minDist >= thickness)",
                minDistOff < scOn.selfThickness * 0.5 && minDistOn >= scOn.selfThickness * 0.90,
                "noSC=" + fmtDouble(minDistOff, 4) + "m vs withSC=" + fmtDouble(minDistOn, 4) +
                "m (thickness=" + fmtDouble(scOn.selfThickness, 3) + "m)");
}

} // namespace mphys
