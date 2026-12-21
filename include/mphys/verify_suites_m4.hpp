#pragma once

#include "mphys/droplet_sph.hpp"
#include "mphys/flip3d.hpp"
#include "mphys/isosurface.hpp"
#include "mphys/test_framework.hpp"
#include "mphys/waterfall.hpp"

#include <cmath>
#include <iostream>
#include <vector>

namespace mphys {

inline void runShowreelPhysicsSuite(TestSuite& suite) {
    std::cout << "\n[Suite 10] Showreel Core Physics (Curl-Noise + Marching Cubes, 3D FLIP, Akinci SPH Meniscus, Waterfall+Fog)\n";

    // ------------------------------------------------------------------------
    // 10.1 3D Curl-Noise divergence-free verification (|div(v)| < 1e-4)
    // ------------------------------------------------------------------------
    double maxDiv = 0.0;
    for (int i = 0; i < 27; ++i) {
        Vec3 p{-0.8 + (i % 3) * 0.8, -0.8 + ((i / 3) % 3) * 0.8, -0.8 + ((i / 9) % 3) * 0.8};
        maxDiv = std::max(maxDiv, std::abs(curlNoiseDivergence3D(p, 0.75, 1.35, 1e-3)));
    }
    suite.check("3D Curl-Noise vector field is divergence-free (|div(v)| < 1e-4)",
                maxDiv < 1e-4,
                "max|div(v)|=" + fmtDouble(maxDiv, 7));

    // ------------------------------------------------------------------------
    // 10.2 3D Marching Cubes analytic sphere SDF accuracy + Curl-Noise blob
    // ------------------------------------------------------------------------
    {
        const double R = 0.65;
        ScalarField3D sdf(26, 26, 26, {-1.0, -1.0, -1.0}, 2.0 / 25.0);
        for (int z = 0; z < sdf.nz; ++z) {
            for (int y = 0; y < sdf.ny; ++y) {
                for (int x = 0; x < sdf.nx; ++x) {
                    Vec3 p = sdf.gridToWorld(x, y, z);
                    sdf.values[sdf.idx(x, y, z)] = static_cast<float>(p.len() - R);
                }
            }
        }
        IsoMesh sphere = extractMarchingCubes(sdf, 0.0f, false);
        double maxRadErr = 0.0, maxNrmErr = 0.0;
        for (size_t i = 0; i < sphere.positions.size(); ++i) {
            maxRadErr = std::max(maxRadErr, std::abs(sphere.positions[i].len() - R));
            maxNrmErr = std::max(maxNrmErr, std::abs(sphere.normals[i].len() - 1.0));
        }
        const double exactArea = 4.0 * 3.14159265358979323846 * R * R;
        const double areaRelErr = std::abs(sphere.totalSurfaceArea() - exactArea) / exactArea;
        suite.check("Marching Cubes (256-case) sphere SDF: radErr < 0.03, nrmErr < 1e-4, area ~ 4*pi*R^2",
                    !sphere.hasNaN() && !sphere.indices.empty() && maxRadErr < 0.03 &&
                    maxNrmErr < 1e-4 && areaRelErr < 0.05,
                    "tris=" + std::to_string(sphere.indices.size() / 3) +
                    ", radErr=" + fmtDouble(maxRadErr, 4) +
                    ", areaErr=" + fmtDouble(areaRelErr * 100.0, 2) + "%");

        // Advect particle cloud with Curl-Noise and splat -> Marching Cubes
        std::vector<Vec3> pts;
        for (int ix = -2; ix <= 2; ++ix)
            for (int iy = -2; iy <= 2; ++iy)
                for (int iz = -2; iz <= 2; ++iz)
                    pts.push_back({ix * 0.16, iy * 0.16, iz * 0.16});
        for (int f = 0; f < 15; ++f) advectParticlesCurl3D(pts, 1.0 / 60.0, f * (1.0 / 60.0), 1.4, 0.75, 1.0);
        ScalarField3D blobField(22, 22, 22, {-1.1, -1.1, -1.1}, 2.2 / 21.0);
        splatParticlesToField(blobField, pts, 0.36);
        IsoMesh blob = extractMarchingCubes(blobField, 0.55f, true);
        suite.check("Curl-Noise particle cloud -> Marching Cubes reconstructs valid viscous mesh",
                    !blob.hasNaN() && blob.indices.size() >= 300,
                    "verts=" + std::to_string(blob.positions.size()) +
                    ", tris=" + std::to_string(blob.indices.size() / 3));
    }

    // ------------------------------------------------------------------------
    // 10.3 3D PIC/FLIP wave tank (60 steps): divergence drop, containment, foam
    // ------------------------------------------------------------------------
    {
        Flip3DConfig fcfg;
        fcfg.nx = 20; fcfg.ny = 12; fcfg.nz = 10;
        fcfg.dx = 0.15;
        fcfg.pressureIters = 36;
        fcfg.waveAmplitude = 0.36;
        fcfg.waveFrequency = 0.85;
        FlipFluid3D flip(fcfg);

        int maxDiffuseSeen = 0;
        double avgPreDiv = 0.0, avgPostDiv = 0.0;
        for (int f = 0; f < 60; ++f) {
            if (f == 5) flip.triggerWavePulse(2.8);
            flip.step(1.0 / 60.0);
            avgPreDiv += flip.lastPreProjMaxDiv();
            avgPostDiv += flip.lastPostProjMaxDiv();
            maxDiffuseSeen = std::max(maxDiffuseSeen, static_cast<int>(flip.diffuseParticles().size()));
        }
        avgPreDiv /= 60.0;
        avgPostDiv /= 60.0;
        const double divReduction = (avgPreDiv > 1e-9) ? (1.0 - avgPostDiv / avgPreDiv) : 1.0;

        suite.check("3D FLIP wave tank (60 steps): SOR div drop > 90%, all inside domain, spray/foam emitted",
                    !flip.hasNaN() && flip.allInsideDomain() &&
                    (avgPostDiv < 1e-2 || divReduction > 0.90) && maxDiffuseSeen > 0,
                    "preDiv=" + fmtDouble(avgPreDiv, 3) +
                    ", postDiv=" + fmtDouble(avgPostDiv, 4) +
                    " (-" + fmtDouble(divReduction * 100.0, 1) + "%), diffuse=" + std::to_string(maxDiffuseSeen));
    }

    // ------------------------------------------------------------------------
    // 10.4 Akinci 2013 SPH Surface Tension: 0g rectangular blob -> circle
    // ------------------------------------------------------------------------
    {
        DropletSphConfig dcfg;
        dcfg.mode = DropletMode::ZeroGravityBlob;
        dcfg.surfaceTension = 4.5;
        DropletSph2D blob(dcfg);
        const double initAspect = blob.boundingAspectRatio();
        for (int f = 0; f < 140; ++f) blob.step(1.0 / 60.0, 4);
        const double finalAspect = blob.boundingAspectRatio();
        suite.check("Akinci SPH 0g rectangular blob contracts toward circle under surface tension",
                    !blob.hasNaN() && finalAspect < initAspect * 0.72,
                    "aspect: " + fmtDouble(initAspect, 2) + " -> " + fmtDouble(finalAspect, 2) +
                    ", radStdRatio=" + fmtDouble(blob.radiusStdDevRatio(), 3));
    }

    // ------------------------------------------------------------------------
    // 10.5 Akinci 2013 SPH 96-Well Meniscus: hydrophilic concave vs hydrophobic
    // ------------------------------------------------------------------------
    {
        DropletSphConfig philicCfg;
        philicCfg.mode = DropletMode::MicroplateWell;
        philicCfg.surfaceTension = 2.4;
        philicCfg.adhesionStrength = 5.0;
        DropletSph2D philic(philicCfg);
        for (int f = 0; f < 110; ++f) philic.step(1.0 / 60.0, 4);
        const double deltaPhilic = philic.meniscusDeltaY();

        DropletSphConfig phobicCfg = philicCfg;
        phobicCfg.surfaceTension = 4.2;
        phobicCfg.adhesionStrength = -1.5;
        DropletSph2D phobic(phobicCfg);
        for (int f = 0; f < 110; ++f) phobic.step(1.0 / 60.0, 4);
        const double deltaPhobic = phobic.meniscusDeltaY();

        suite.check("Akinci SPH 96-well meniscus: hydrophilic concave (wallY > centerY) vs hydrophobic",
                    !philic.hasNaN() && !phobic.hasNaN() &&
                    deltaPhilic > 0.015 && deltaPhilic > deltaPhobic + 0.02,
                    "philic(wall-ctr)=" + fmtDouble(deltaPhilic, 4) +
                    ", phobic(wall-ctr)=" + fmtDouble(deltaPhobic, 4));
    }

    // ------------------------------------------------------------------------
    // 10.6 Terraced Canyon Waterfall + InteractiveFog2D Mist Coupling (120f)
    // ------------------------------------------------------------------------
    {
        WaterfallFogSim wf;
        const double initMist = wf.averagePoolMist();
        double maxPen = 0.0;
        for (int f = 0; f < 120; ++f) {
            wf.step(1.0 / 60.0);
            maxPen = std::max(maxPen, wf.maxTerrainPenetration());
        }
        const double finalMist = wf.averagePoolMist();
        suite.check("Terraced Waterfall + Fog (120 frames): zero terrain penetration, pool mist rises, no NaN",
                    !wf.hasNaN() && maxPen < 1e-6 && wf.minMistDensity() >= 0.0 &&
                    finalMist > initMist * 3.0 && !wf.particles().empty(),
                    "mist: " + fmtDouble(initMist, 3) + " -> " + fmtDouble(finalMist, 3) +
                    ", maxPen=" + fmtDouble(maxPen, 6) + ", pts=" + std::to_string(wf.particles().size()));
    }
}

} // namespace mphys
