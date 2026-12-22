#pragma once
#include "mphys/test_framework.hpp"
#include "mphys/vehicle_suspension.hpp"
#include "mphys/fracture.hpp"
#include <cmath>
#include <iomanip>
#include <sstream>

namespace mphys {

inline void runVehicleFractureSuite(TestSuite& suite) {
    // 1. Vehicle 480Hz (8 substeps) vs 60Hz (1 substep) under stiff suspension over speed bumps
    {
        VehicleConfig cfg480;
        cfg480.springStiffness = 1400000.0;
        cfg480.bumpDamping = 65000.0;
        cfg480.reboundDamping = 65000.0;
        cfg480.targetSpeed = 8.0;
        cfg480.roadProfile = RoadProfile::SpeedBumps;
        cfg480.substeps = 8; // 480Hz

        VehicleConfig cfg60 = cfg480;
        cfg60.substeps = 1; // 60Hz

        VehicleSuspensionSim v480(cfg480);
        VehicleSuspensionSim v60(cfg60);
        // Start near static equilibrium height (rest + radius + mountOffset - mg/(4k) ~ 1.08 m)
        v480.reset({0.0, 1.075, 0.0}, {8.0, 0.0, 0.0});
        v60.reset({0.0, 1.075, 0.0}, {8.0, 0.0, 0.0});

        double maxY480 = 0.0, maxY60 = 0.0;
        for (int f = 0; f < 150; ++f) {
            v480.step(1.0 / 60.0);
            v60.step(1.0 / 60.0);
            if (v480.isFinite()) maxY480 = std::max(maxY480, v480.position().y);
            if (v60.isFinite())  maxY60  = std::max(maxY60,  v60.position().y);
        }
        const bool ok480 = v480.isFinite() && v480.maxChassisPenetration() < 0.05 && maxY480 < 1.55;
        const bool bad60 = (!v60.isFinite()) || (v60.maxAbsVerticalAccel() > 2.5 * v480.maxAbsVerticalAccel()) || (maxY60 > 2.2);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "480Hz(maxY=" << maxY480 << ", pen=" << v480.maxChassisPenetration()
            << ", maxAy=" << v480.maxAbsVerticalAccel()
            << ") vs 60Hz(finite=" << (v60.isFinite() ? 1 : 0)
            << ", maxY=" << maxY60 << ", maxAy=" << v60.maxAbsVerticalAccel() << ")";
        suite.check("Vehicle480Hz: 8-substep stays stable over bumps while 60Hz diverges/oscillates",
                    ok480 && bad60, oss.str());
    }

    // 2. Vehicle Anti-Roll Bar reduces body roll during realistic 0.55g cornering
    {
        VehicleConfig cfgOn;
        cfgOn.roadProfile = RoadProfile::Flat;
        cfgOn.springStiffness = 26000.0;
        cfgOn.bumpDamping = 3400.0;
        cfgOn.reboundDamping = 3800.0;
        cfgOn.antiRollStiffness = 48000.0;
        cfgOn.enableAntiRoll = true;
        cfgOn.targetSpeed = 8.5;
        cfgOn.steerAngleRad = 0.14;
        cfgOn.substeps = 8;

        VehicleConfig cfgOff = cfgOn;
        cfgOff.enableAntiRoll = false;

        VehicleSuspensionSim vOn(cfgOn);
        VehicleSuspensionSim vOff(cfgOff);
        vOn.reset({0.0, 0.98, 0.0}, {8.5, 0.0, 0.0});
        vOff.reset({0.0, 0.98, 0.0}, {8.5, 0.0, 0.0});

        double maxRollOn = 0.0, maxRollOff = 0.0;
        for (int f = 0; f < 100; ++f) {
            vOn.step(1.0 / 60.0);
            vOff.step(1.0 / 60.0);
            maxRollOn = std::max(maxRollOn, std::abs(vOn.rollAngleRad()));
            maxRollOff = std::max(maxRollOff, std::abs(vOff.rollAngleRad()));
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "maxRoll(ARB=ON)=" << maxRollOn << " rad vs (ARB=OFF)=" << maxRollOff << " rad";
        suite.check("Vehicle480Hz: Anti-Roll Bar significantly reduces cornering body roll",
                    vOn.isFinite() && vOff.isFinite() && maxRollOn < 0.72 * maxRollOff && maxRollOff > 0.02 && maxRollOff < 0.5,
                    oss.str());
    }

    // 3. Pre-Fracture volume conservation, dual materials (0=outer, 1=cut), valid UVs & convex proxies
    {
        const Vec3 he{0.65, 1.15, 0.65};
        const double expectedVol = 8.0 * he.x * he.y * he.z;
        auto shards = generatePreFracturedBox(he, 12.0, 3, 3, 1337);
        double sumVol = 0.0;
        bool dualMatOk = !shards.empty();
        bool uvProxyOk = !shards.empty();
        for (const auto& s : shards) {
            sumVol += s.volume;
            bool hasOuter = false, hasInner = false;
            for (const auto& t : s.triangles) {
                if (t.materialId == 0) hasOuter = true;
                if (t.materialId == 1) hasInner = true;
                if (!std::isfinite(t.uv0[0]) || !std::isfinite(t.uv0[1]) ||
                    !std::isfinite(t.uv1[0]) || !std::isfinite(t.uv2[1])) uvProxyOk = false;
            }
            if (!hasOuter || !hasInner) dualMatOk = false;
            if (s.proxy.vertices.size() < 4 || s.proxy.faceNormals.size() < 4) uvProxyOk = false;
        }
        const double volErrPct = std::abs(sumVol - expectedVol) / expectedVol * 100.0;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "shards=" << shards.size() << ", vol=" << sumVol << "/" << expectedVol
            << " (err=" << volErrPct << "%), dualMat=" << (dualMatOk ? "YES" : "NO");
        suite.check("Fracture: pre-fracture volume conserved (<1%), dual-material & convex proxies valid",
                    volErrPct < 1.0 && dualMatOk && uvProxyOk, oss.str());
    }

    // 4. Nested Cluster 3-stage impulse unbinding (intact -> Sub-Clusters -> Leaf Shards + sleep)
    {
        NestedFractureConfig fcfg;
        fcfg.subClusterCount = 3;
        fcfg.shardsPerSubCluster = 3;
        fcfg.rootBreakImpulse = 18.0;
        fcfg.subBreakImpulse = 32.0;

        NestedFractureWorld wLow(fcfg);
        wLow.applyImpactImpulse(0, {0.0, 1.15, 0.0}, {8.0, 0.0, 0.0});
        const int lowCount = wLow.activeBodyCount();

        NestedFractureWorld wMed(fcfg);
        wMed.applyImpactImpulse(0, {0.0, 1.15, 0.0}, {24.0, 0.0, 0.0});
        const int medCount = wMed.activeBodyCount();
        const int medLeaves = wMed.activeLeafCount();

        NestedFractureWorld wHigh(fcfg);
        wHigh.launchProjectile({-2.2, 1.25, 0.0}, {28.0, 0.2, 0.0}, 0.30, 8.0);
        for (int f = 0; f < 300; ++f) wHigh.step(1.0 / 60.0);
        const int highCount = wHigh.activeBodyCount();
        const int highLeaves = wHigh.activeLeafCount();
        const int highSleep = wHigh.sleepingBodyCount();
        const double maxPen = wHigh.maxGroundPenetration();

        std::ostringstream oss;
        oss << "low=" << lowCount << ", med=" << medCount << "(leaves=" << medLeaves
            << "), high=" << highCount << "(leaves=" << highLeaves
            << ", sleep=" << highSleep << ", pen=" << maxPen << ")";
        suite.check("Fracture: 3-stage nested cluster unbinding (intact -> sub -> leaf) & sleep",
                    lowCount == 1 && medCount == 3 && medLeaves == 0 &&
                    highLeaves >= 3 && highCount <= fcfg.debrisBudget &&
                    highSleep >= 1 && maxPen < 1e-4 && wHigh.isFinite(),
                    oss.str());
    }
}

} // namespace mphys
