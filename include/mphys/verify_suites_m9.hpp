#pragma once
#include "mphys/test_framework.hpp"
#include "mphys/ocean_gerstner.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>

namespace mphys {

inline GerstnerOceanSim makeSwellOcean(bool steep) {
    GerstnerOceanSim o;
    const double dirs[5][2] = {{1, 0}, {0.8, 0.6}, {0.3, -0.95}, {-0.7, 0.7}, {0.5, 0.85}};
    const double wl[5] = {9.0, 6.0, 4.0, 3.0, 2.2};
    const double amp[5] = {0.35, 0.22, 0.14, 0.09, 0.06};
    for (int i = 0; i < 5; ++i) {
        GerstnerWave w;
        w.wavelength = wl[i];
        w.amplitude = amp[i] * (steep ? 3.0 : 1.0);
        w.steepness = 1.0;
        w.dirX = dirs[i][0];
        w.dirZ = dirs[i][1];
        w.phase = 0.7 * i;
        o.addWave(w);
    }
    return o;
}

inline void runOceanSuite(TestSuite& suite) {
    // 1. steepness, normals, inversion
    {
        GerstnerOceanSim o = makeSwellOcean(true);
        double minJac = 1e9;
        double maxNErr = 0.0;
        double maxRes = 0.0;
        const double e = 1e-4;
        for (int ti = 0; ti < 6; ++ti) {
            const double t = ti * 0.37;
            for (int i = 0; i < 40; ++i) {
                for (int j = 0; j < 40; ++j) {
                    const double x0 = -10.0 + 20.0 * i / 39.0;
                    const double z0 = -10.0 + 20.0 * j / 39.0;
                    const GerstnerSample s = o.evalSurface(x0, z0, t);
                    minJac = std::min(minJac, s.jacobian);

                    const Vec3 px = o.evalSurface(x0 + e, z0, t).position;
                    const Vec3 mx = o.evalSurface(x0 - e, z0, t).position;
                    const Vec3 pz = o.evalSurface(x0, z0 + e, t).position;
                    const Vec3 mz = o.evalSurface(x0, z0 - e, t).position;
                    Vec3 n = cross3((pz - mz), (px - mx));
                    if (n.y < 0) n = n * -1.0;
                    n = n.normalized();
                    maxNErr = std::max(maxNErr, (n - s.normal).len());

                    const OceanHeightSample h = o.evalHeightAtXZ(s.position.x, s.position.z, t, 4);
                    maxRes = std::max(maxRes, h.residual);
                    maxRes = std::max(maxRes, std::abs(h.height - s.position.y));
                }
            }
        }
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(3)
            << "steepSum=" << o.steepnessSum() << " minJacobian=" << minJac
            << " maxNormalErr=" << maxNErr << " maxInvResidual=" << maxRes;
        suite.check("Gerstner: steepness clamp keeps Jacobian > 0, analytic normals, height inversion",
                    o.steepnessSum() <= o.maxSteepnessSum() + 1e-12 && minJac > 0.0 &&
                    maxNErr < 1e-3 && maxRes < 1e-4, oss.str());
    }

    // 2. Archimedes calm draft
    {
        GerstnerOceanSim calm; // no waves, flat sea level 0
        OceanWindowConfig wc;
        wc.originX = -8; wc.originZ = -8;
        OceanLayeredSurface surf(calm, wc);
        BuoyancyConfig bc;
        bc.writeWake = false;
        bc.linearDrag = 3.0;
        bc.angularDrag = 2.0;
        BuoyancyWorld world(&surf, bc);
        BuoyancyBody hull = BuoyancyWorld::makeBoxHull({0.6, 0.3, 0.4}, 500.0, 3, 1, 3);
        hull.position = {0.0, 0.25, 0.0};
        const int id = world.addBody(hull);
        for (int f = 0; f < 60 * 20; ++f) world.step(1.0 / 60.0);
        const double frac = world.body(id).lastSubmergedFraction;
        const double relErr = std::abs(frac - 0.5) / 0.5;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(5)
            << "submergedFraction=" << frac << " relErr=" << relErr * 100.0 << "%"
            << " y=" << world.body(id).position.y;
        suite.check("Buoyancy: calm-water draft of 50% density hull converges to 50% submersion",
                    relErr < 0.01 && world.body(id).isFinite(), oss.str());
    }

    // 3. swell tracking 300+ frames
    {
        GerstnerOceanSim ocean = makeSwellOcean(false);
        OceanWindowConfig wc;
        OceanLayeredSurface surf(ocean, wc);
        BuoyancyConfig bc;
        bc.writeWake = false;
        bc.linearDrag = 8.0;
        BuoyancyWorld world(&surf, bc);
        BuoyancyBody hull = BuoyancyWorld::makeBoxHull({0.6, 0.3, 0.4}, 400.0, 3, 1, 3);
        hull.position = {0, 0.1, 0};
        hull.orientation = Quat::fromAxisAngle({1, 0, 0.3}, 0.08);
        const int id = world.addBody(hull);
        double minY = 1e9, maxY = -1e9;
        double maxPitch = 0, maxRoll = 0;
        bool finite = true;
        double minSub = 1e9;
        const int frames = 360;
        for (int f = 0; f < frames; ++f) {
            world.step(1.0 / 60.0);
            const auto& b = world.body(id);
            if (!b.isFinite()) finite = false;
            if (f > 60) {
                minY = std::min(minY, b.position.y);
                maxY = std::max(maxY, b.position.y);
                maxPitch = std::max(maxPitch, std::abs(b.pitchDeg()));
                maxRoll = std::max(maxRoll, std::abs(b.rollDeg()));
                minSub = std::min(minSub, b.lastSubmergedFraction);
            }
        }
        const double heave = maxY - minY;
        const auto& b = world.body(id);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "frames=" << frames << " heave=" << heave
            << " maxPitchDeg=" << maxPitch << " maxRollDeg=" << maxRoll
            << " minSubmerged=" << minSub << " finalY=" << b.position.y
            << " finite=" << finite;
        suite.check("Buoyancy: 360-frame swell tracking heaves and pitches/rolls without NaN, divergence or sinking",
                    finite && heave > 0.02 && (maxPitch > 0.2 || maxRoll > 0.2) &&
                    minSub > 0.0 && b.lastSubmergedFraction > 0.02 && b.lastSubmergedFraction < 0.98 && std::abs(b.position.y) < 5.0,
                    oss.str());
    }

    // 4. two-way wake
    {
        GerstnerOceanSim ocean = makeSwellOcean(false);
        OceanWindowConfig wc;
        wc.nx = 64; wc.ny = 64; wc.dx = 0.25; wc.originX = -8; wc.originZ = -8;
        OceanLayeredSurface surf(ocean, wc);
        BuoyancyConfig bc;
        bc.writeWake = true;
        BuoyancyWorld world(&surf, bc);
        BuoyancyBody hull = BuoyancyWorld::makeBoxHull({0.5, 0.25, 0.4}, 500.0, 2, 1, 2);
        hull.position = {0.0, 0.9, 0.0}; // drop in
        hull.linearVelocity = {1.2, -1.5, 0.3};
        world.addBody(hull);
        double maxWake = 0.0;
        for (int f = 0; f < 180; ++f) {
            // drag horizontally
            auto& b = world.body(0);
            b.linearVelocity.x += 0.02;
            world.step(1.0 / 60.0);
            maxWake = std::max(maxWake, surf.maxLocalDisturbance());
        }
        const double boundary = surf.maxBoundaryDisturbance();
        // outside window, layered height equals Gerstner
        double outsideDiff = 0.0;
        const double probes[4][2] = {{9.0, 0.0}, {-9.0, 1.0}, {0.0, 9.0}, {3.0, -9.5}};
        for (auto& p : probes) {
            const double layered = surf.evalHeightAtXZ(p[0], p[1]).height;
            const double gerst = ocean.evalHeightAtXZ(p[0], p[1], surf.time()).height;
            outsideDiff = std::max(outsideDiff, std::abs(layered - gerst));
        }
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(4)
            << "maxWake=" << maxWake << " boundaryDisturbance=" << boundary
            << " outsideDiff=" << outsideDiff
            << " injected=" << world.maxInjectedWake();
        suite.check("OceanLayeredSurface: body motion excites local wake that vanishes outside the window",
                    maxWake > 1e-5 && boundary == 0.0 && outsideDiff == 0.0, oss.str());
    }

    // 5. Regression: degenerate inputs (zero mass, NaN dt, inverted hull, negative gravity)
    {
        GerstnerOceanSim ocean; // calm water: equilibrium submersion is well defined
        OceanLayeredSurface surf(ocean, OceanWindowConfig{});
        BuoyancyConfig bc;
        bc.writeWake = false;
        BuoyancyWorld world(&surf, bc);
        BuoyancyBody zero = BuoyancyWorld::makeBoxHull({0.5, 0.25, 0.4}, 0.0);
        const int iz = world.addBody(zero);
        BuoyancyBody inv = BuoyancyWorld::makeBoxHull({0.6, 0.3, 0.4}, 500.0, 3, 1, 3);
        inv.position = {2.0, 0.0, 0.0};
        inv.orientation = Quat::fromAxisAngle({1, 0, 0}, 3.14159265358979);
        const int ii = world.addBody(inv);
        world.step(std::nan(""));
        world.step(-0.1);
        const bool nanDtSafe = world.body(iz).isFinite() && std::isfinite(surf.time()) && surf.time() == 0.0;
        for (int f = 0; f < 1800; ++f) world.step(1.0 / 60.0);
        const bool zeroSafe = world.body(iz).isFinite();
        const double invFrac = world.body(ii).lastSubmergedFraction;
        GerstnerOceanSim negG(-9.81);
        GerstnerWave w;
        negG.addWave(w);
        const bool gravitySafe = std::isfinite(negG.waves()[0].speed) && std::isfinite(negG.evalSurface(0.3, 0.2, 0.1).position.y);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4) << "zeroMassFinite=" << zeroSafe << " nanDtSafe=" << nanDtSafe
            << " invertedFrac=" << invFrac << " negGravitySafe=" << gravitySafe;
        suite.check("Buoyancy/Gerstner regression: zero mass, NaN/negative dt, inverted hull and negative gravity stay finite",
                    zeroSafe && nanDtSafe && std::abs(invFrac - 0.5) < 0.05 && gravitySafe, oss.str());
    }
}
} // namespace mphys
