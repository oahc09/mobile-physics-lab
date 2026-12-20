#pragma once

#include "mphys/fluid.hpp"
#include "mphys/mpm.hpp"
#include "mphys/shallow_water.hpp"
#include "mphys/test_framework.hpp"

#include <chrono>
#include <cmath>
#include <iostream>

namespace mphys {

inline void runFluidsMPMSuite(TestSuite& suite) {
    std::cout << "\n[Suite 9] Fluids & Particles (PBF, WCSPH vs DFSPH, 2D MLS-MPM, Shallow Water & Interactive Fog)\n";

    // ------------------------------------------------------------------------
    // 9.1 PBF (Position Based Fluids) 2D Dam Break (120 frames)
    // ------------------------------------------------------------------------
    Fluid2DConfig pbfCfg;
    pbfCfg.solver = FluidSolverType::PBF;
    pbfCfg.pbfIterations = 4;
    Fluid2DSim pbf(pbfCfg, 12, 12);

    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < 120; ++f) {
        pbf.step(1.0 / 60.0);
    }
    auto t1 = std::chrono::steady_clock::now();
    double pbfMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / 120.0;

    suite.check("PBF 2D Dam Break (120 frames) keeps density error bounded, no NaN, inside domain",
                !pbf.hasNaN() && pbf.allInsideDomain() && pbf.avgPositiveDensityError() < 0.08,
                "avgDensErr=" + fmtDouble(pbf.avgPositiveDensityError() * 100.0, 2) +
                "%, maxSpd=" + fmtDouble(pbf.maxSpeed(), 2) + "m/s, " + fmtDouble(pbfMs, 3) + "ms/f");

    // ------------------------------------------------------------------------
    // 9.2 WCSPH vs DFSPH: larger timestep stability & density error comparison
    // ------------------------------------------------------------------------
    Fluid2DConfig wcCfg;
    wcCfg.solver = FluidSolverType::WCSPH;
    wcCfg.wcsphStiffness = 260.0;
    Fluid2DSim wcsph(wcCfg, 10, 10);

    Fluid2DConfig dfCfg;
    dfCfg.solver = FluidSolverType::DFSPH;
    dfCfg.dfsphMaxIters = 12;
    Fluid2DSim dfsph(dfCfg, 10, 10);

    // Run 60 steps at larger dt = 1/120s (sub-frame step where WCSPH compresses noticeably)
    double wcMaxErr = 0.0, dfMaxErr = 0.0;
    for (int f = 0; f < 60; ++f) {
        wcsph.step(1.0 / 120.0);
        dfsph.step(1.0 / 120.0);
        if (f >= 10) {
            wcMaxErr = std::max(wcMaxErr, wcsph.avgPositiveDensityError());
            dfMaxErr = std::max(dfMaxErr, dfsph.avgPositiveDensityError());
        }
    }

    suite.check("DFSPH achieves lower density error than WCSPH at larger timestep (dt=8.3ms)",
                !dfsph.hasNaN() && dfsph.allInsideDomain() &&
                dfMaxErr < wcMaxErr && dfMaxErr < 0.06,
                "DFSPH err=" + fmtDouble(dfMaxErr * 100.0, 2) +
                "% vs WCSPH err=" + fmtDouble(wcMaxErr * 100.0, 2) + "%");

    // ------------------------------------------------------------------------
    // 9.3 2D MLS-MPM Elastic Block Drop & Bounce + Strict Mass Conservation
    // ------------------------------------------------------------------------
    MPMConfig2D mpmCfg;
    mpmCfg.gridRes = 40;
    mpmCfg.youngsModulus = 250.0;
    mpmCfg.poissonRatio = 0.25;
    mpmCfg.gravityY = -9.81;
    MLSMPM2DSim mpm(mpmCfg);
    mpm.addElasticBlock({0.38, 0.42}, {0.24, 0.24}, 10, 10, {0.0, -1.2});

    double initMass = mpm.totalParticleMass();
    double minY = 1e9, reboundY = -1e9;
    bool hitBottom = false;
    double maxMassErr = 0.0;

    // 240 substeps at dt = 0.002s (0.48s total)
    for (int s = 0; s < 650; ++s) {
        mpm.step(0.0008);
        maxMassErr = std::max(maxMassErr, std::abs(mpm.lastGridMass() - initMass));
        double cy = mpm.centerOfMassY();
        if (cy < minY) minY = cy;
        if (s > 20 && cy < 0.25) hitBottom = true;
        if (hitBottom && cy > reboundY) reboundY = cy;
    }

    suite.check("2D MLS-MPM elastic block conserves mass exactly and rebounds without explosion",
                !mpm.hasNaN() && maxMassErr < 1e-9 && (reboundY - minY) > 0.05,
                "massErr=" + fmtDouble(maxMassErr, 10) +
                ", minY=" + fmtDouble(minY, 3) + ", bounce=" + fmtDouble(reboundY - minY, 3));

    // ------------------------------------------------------------------------
    // 9.4A 2D Shallow Water Heightfield: Volume Conservation + Mobile Timing
    // ------------------------------------------------------------------------
    ShallowWaterConfig sweCfg;
    sweCfg.nx = 40; sweCfg.ny = 40; sweCfg.dx = 0.1;
    ShallowWater2D swe(sweCfg);
    swe.addDrop(20, 20, 3.0, 0.35);
    double initVol = swe.totalVolume();
    double centerBefore = swe.height()[20 * 40 + 20];

    auto ts0 = std::chrono::steady_clock::now();
    for (int f = 0; f < 100; ++f) {
        swe.step(0.005);
    }
    auto ts1 = std::chrono::steady_clock::now();
    double sweMs = std::chrono::duration<double, std::milli>(ts1 - ts0).count() / 100.0;
    double volErrPct = std::abs(swe.totalVolume() - initVol) / initVol * 100.0;
    double centerAfter = swe.height()[20 * 40 + 20];

    suite.check("2D Shallow Water conserves total volume (<1% err) with wave propagation & mobile speed",
                !swe.hasNaN() && volErrPct < 1.0 && std::abs(centerAfter - centerBefore) > 0.05 && sweMs < 2.0,
                "volErr=" + fmtDouble(volErrPct, 4) + "%, maxDev=" + fmtDouble(swe.maxHeightDeviation(), 3) +
                "m, " + fmtDouble(sweMs, 3) + "ms/step");

    // ------------------------------------------------------------------------
    // 9.4B 2D Interactive Ground Fog: Semi-Lagrangian Advection + Character Wake
    // ------------------------------------------------------------------------
    InteractiveFogConfig fogCfg;
    fogCfg.nx = 40; fogCfg.ny = 40; fogCfg.dx = 0.1;
    InteractiveFog2D fog(fogCfg);

    // Move character horizontally across y = 2.0 from x = 0.6 to x = 3.4
    for (int f = 0; f < 40; ++f) {
        double cx = 0.6 + (2.8 * f / 39.0);
        fog.addCharacterWake(cx, 2.0, 2.5, 0.0, 0.35);
        fog.step(1.0 / 60.0);
    }

    double wakeRho = fog.sampleDensity(2.6, 2.0);
    double ambientRho = fog.sampleDensity(2.6, 0.4);
    suite.check("2D Interactive Fog keeps density >= 0 and forms clear character wake trough",
                !fog.hasNaN() && fog.minDensity() >= 0.0 && wakeRho < ambientRho * 0.65,
                "wakeRho=" + fmtDouble(wakeRho, 3) + " vs ambient=" + fmtDouble(ambientRho, 3) +
                ", minRho=" + fmtDouble(fog.minDensity(), 4));
}

} // namespace mphys
