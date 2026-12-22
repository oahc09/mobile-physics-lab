#pragma once
#include "mphys/test_framework.hpp"
#include "mphys/spring_chain.hpp"
#include "mphys/sdf_scene.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace mphys {

inline void runCurveSdfSuite(TestSuite& suite) {
    // Spring chain vs Cosserat
    {
        CosseratConfig cc;
        cc.numSegments = 16;
        cc.segmentLength = 0.12;
        CosseratRodSim rod(cc, {0, 2.0, 0}, {1, 0, 0});
        SpringChainConfig sc;
        sc.numSegments = 16;
        sc.segmentLength = 0.12;
        sc.constraintIterations = 16;
        SpringChainSim chain(sc, {0, 2.0, 0}, {1, 0, 0});
        chain.syncFromCosserat(rod);

        const int frames = 240;
        bool finite = true;
        double maxLenErr = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < frames; ++f) {
            const double wind = 4.0 * std::sin(f * 0.07);
            chain.setWind({wind, 0.0, 1.5 * std::cos(f * 0.05)});
            chain.step(1.0 / 60.0, 1);
            if (!chain.isFinite()) finite = false;
            maxLenErr = std::max(maxLenErr, chain.maxSegmentLengthError());
        }
        const double springMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        const auto t1 = std::chrono::steady_clock::now();
        for (int f = 0; f < frames; ++f) rod.step(1.0 / 60.0, 4, 8);
        const double rodMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        const double speedup = springMs > 1e-9 ? rodMs / springMs : 0.0;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "springMs=" << springMs << " cosseratMs=" << rodMs
            << " speedup=" << std::setprecision(2) << speedup << "x"
            << " maxLenErr=" << std::setprecision(6) << maxLenErr
            << " finite=" << finite;
        suite.check("SpringChain: finite, bounded segment length, faster than CosseratRodSim",
                    finite && maxLenErr < 0.01 && speedup > 1.2, oss.str());
    }

    // SDF primitives, smooth union, normals
    {
        SdfScene scene;
        const int sph = scene.addNode(makeSdfSphere({0, 0, 0}, 0.5));
        scene.setRoot(sph);
        const double dCenter = scene.eval({0, 0, 0});
        const double dSurf = scene.eval({0.5, 0, 0});
        const double dOut = scene.eval({1.0, 0, 0});
        Vec3 n = scene.evalNormal({0.5, 0, 0});
        const double nlen = n.len();

        SdfScene blend;
        const int a = blend.addNode(makeSdfSphere({-0.25, 0, 0}, 0.4));
        const int b = blend.addNode(makeSdfSphere({0.25, 0, 0}, 0.4));
        const int u = blend.addNode(makeSdfOp(SdfNodeType::SmoothUnion, a, b, 0.25));
        blend.setRoot(u);
        // continuity: sample along x across the blend
        double maxJump = 0.0;
        double prev = blend.eval({-0.8, 0, 0});
        for (int i = 1; i <= 80; ++i) {
            const double x = -0.8 + 1.6 * i / 80.0;
            const double v = blend.eval({x, 0, 0});
            maxJump = std::max(maxJump, std::abs(v - prev));
            prev = v;
        }
        Vec3 bn = blend.evalNormal({0.0, 0.45, 0.0});
        const bool nOk = std::abs(nlen - 1.0) < 1e-6 && std::abs(bn.len() - 1.0) < 1e-6;
        const bool analytic = std::abs(dCenter + 0.5) < 1e-9 && std::abs(dSurf) < 1e-9 && std::abs(dOut - 0.5) < 1e-9;

        // box / capsule / torus / plane sanity
        SdfScene prim;
        const int box = prim.addNode(makeSdfBox({0, 0, 0}, {0.4, 0.3, 0.2}, 0.0));
        prim.setRoot(box);
        const bool boxOk = prim.eval({0, 0, 0}) < 0.0 && std::abs(prim.eval({0.4, 0, 0})) < 1e-9;
        prim.setRoot(prim.addNode(makeSdfCapsule({0, -0.3, 0}, {0, 0.3, 0}, 0.2)));
        const bool capOk = prim.eval({0, 0, 0}) < 0.0 && std::abs(prim.eval({0.2, 0, 0})) < 1e-6;
        prim.setRoot(prim.addNode(makeSdfTorus({0, 0, 0}, 0.5, 0.15)));
        const bool torOk = std::abs(prim.eval({0.5, 0, 0})) < 1e-6 || prim.eval({0.5, 0, 0}) < 0.0;
        prim.setRoot(prim.addNode(makeSdfPlane({0, 1, 0}, 0.0)));
        const bool planeOk = std::abs(prim.eval({0, 0.25, 0}) - 0.25) < 1e-9;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6)
            << "sphere(center=" << dCenter << ", surf=" << dSurf << ", out=" << dOut << ")"
            << " nlen=" << nlen << " smoothJump=" << maxJump
            << " box=" << boxOk << " cap=" << capOk << " tor=" << torOk << " plane=" << planeOk;
        suite.check("SdfScene: analytic primitives, smooth-union continuity, unit gradient normals",
                    analytic && nOk && maxJump < 0.05 && boxOk && capOk && torOk && planeOk, oss.str());
    }

    // Dirty region equals full rebuild
    {
        SdfScene scene;
        const int a = scene.addNode(makeSdfSphere({-0.35, 0.0, 0.0}, 0.38));
        const int b = scene.addNode(makeSdfSphere({0.35, 0.0, 0.0}, 0.32));
        const int u = scene.addNode(makeSdfOp(SdfNodeType::SmoothUnion, a, b, 0.18));
        scene.setRoot(u);
        scene.configureGrid(40, 40, 40, {-1.4, -1.4, -1.4}, 2.8 / 39.0);
        scene.rebuildFull();

        scene.setTransform(b, {0.55, 0.18, 0.05}, Quat::identity(), 1.0);

        SdfScene full = scene;
        // full rebuild of moved scene: copy then rebuild
        full.rebuildFull();

        const auto t0 = std::chrono::steady_clock::now();
        const bool done = scene.updateDirtyRegion(-1);
        const double dirtyMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const auto t1 = std::chrono::steady_clock::now();
        full.rebuildFull();
        const double fullMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

        double maxFieldErr = 0.0;
        const auto& fa = scene.field().values;
        const auto& fb = full.field().values;
        for (size_t i = 0; i < fa.size(); ++i) maxFieldErr = std::max(maxFieldErr, std::abs(static_cast<double>(fa[i] - fb[i])));

        IsoMesh ma = scene.extractMesh();
        IsoMesh mb = full.extractMesh();
        const bool meshSame = ma.positions.size() == mb.positions.size() && ma.indices == mb.indices;
        double maxMeshErr = 0.0;
        if (ma.positions.size() == mb.positions.size()) {
            for (size_t i = 0; i < ma.positions.size(); ++i) {
                maxMeshErr = std::max(maxMeshErr, (ma.positions[i] - mb.positions[i]).len());
            }
        } else {
            maxMeshErr = 1.0;
        }
        const double ratio = scene.totalCells() > 0 ? static_cast<double>(scene.lastUpdatedCells()) / scene.totalCells() : 1.0;
        const double speedup = dirtyMs > 1e-9 ? fullMs / dirtyMs : 0.0;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6)
            << "done=" << done << " fieldErr=" << maxFieldErr << " meshErr=" << maxMeshErr
            << " meshSame=" << meshSame
            << " updated=" << scene.lastUpdatedCells() << "/" << scene.totalCells()
            << " ratio=" << std::setprecision(3) << ratio
            << " dirtyMs=" << dirtyMs << " fullMs=" << fullMs
            << " speedup=" << std::setprecision(2) << speedup << "x";
        suite.check("SdfScene: dirty AABB update matches full rebuild",
                    done && maxFieldErr < 1e-6 && maxMeshErr < 1e-6 && meshSame && ratio < 0.85, oss.str());
    }

    // Budgeted dirty queue converges
    {
        SdfScene scene;
        const int a = scene.addNode(makeSdfSphere({-0.2, 0, 0}, 0.35));
        const int b = scene.addNode(makeSdfBox({0.35, 0, 0}, {0.25, 0.25, 0.25}, 0.04));
        scene.setRoot(scene.addNode(makeSdfOp(SdfNodeType::Union, a, b)));
        scene.configureGrid(32, 32, 32, {-1.2, -1.2, -1.2}, 2.4 / 31.0);
        scene.rebuildFull();
        scene.setTransform(a, {-0.45, 0.1, 0.0}, Quat::identity(), 1.0);
        int calls = 0;
        int maxChunk = 0;
        bool done = false;
        while (!done && calls < 10000) {
            done = scene.updateDirtyRegion(64);
            maxChunk = std::max(maxChunk, static_cast<int>(scene.lastUpdatedCells()));
            ++calls;
        }
        SdfScene full = scene;
        full.rebuildFull();
        double err = 0.0;
        for (size_t i = 0; i < scene.field().values.size(); ++i) {
            err = std::max(err, std::abs(static_cast<double>(scene.field().values[i] - full.field().values[i])));
        }
        std::ostringstream oss;
        oss << "calls=" << calls << " maxChunk=" << maxChunk << " err=" << err << " done=" << done;
        suite.check("SdfScene: maxCellsPerUpdate advances dirty queue with bounded work until converged",
                    done && maxChunk <= 64 && err < 1e-6 && calls > 1, oss.str());
    }

    // Regression: SDF cyclic graph / degenerate grid, spring chain NaN dt
    {
        SdfScene cyc;
        const int a = cyc.addNode(makeSdfSphere({0, 0, 0}, 0.5));
        const int u = cyc.addNode(makeSdfOp(SdfNodeType::Union, a, a));
        cyc.node(u).left = u; // cyclic reference
        cyc.setRoot(u);
        const double v = cyc.eval({0.2, 0.1, 0.0});
        cyc.configureGrid(8, 8, 8, {-1, -1, -1}, 0.3);
        cyc.setTransform(a, {0.1, 0, 0}, Quat::identity(), 1.0); // worldAabb walks the cyclic parents
        const SdfAabb cb = cyc.worldAabb(u);
        const bool cycleAabbOk = std::isfinite(cb.mn.x) && std::isfinite(cb.mx.x);
        SdfScene bad;
        bad.addNode(makeSdfSphere({0, 0, 0}, 0.5));
        bad.configureGrid(0, -3, 1, {-1, -1, -1}, 0.0);
        bad.rebuildFull();
        const bool gridOk = bad.field().nx >= 2 && bad.field().ny >= 2 && bad.field().nz >= 2 && bad.field().dx > 0.0;
        SdfScene mir;
        const int ms = mir.addNode(makeSdfSphere({0, 0, 0}, 0.5));
        mir.setRoot(ms);
        mir.setTransform(ms, {0, 0, 0}, Quat::identity(), -2.0);
        const bool mirrorOk = std::abs(mir.eval({1.0, 0, 0})) < 1e-9 && mir.eval({0, 0, 0}) < 0.0;
        SpringChainSim ch;
        ch.step(std::nan(""));
        ch.step(-0.1);
        std::ostringstream oss;
        oss << "cycleAabbOk=" << cycleAabbOk << " cycleEval=" << v << " gridOk=" << gridOk << " mirrorOk=" << mirrorOk << " springFinite=" << ch.isFinite();
        suite.check("SdfScene/SpringChain regression: cyclic graph, degenerate grid, negative scale, NaN dt",
                    std::isfinite(v) && cycleAabbOk && gridOk && mirrorOk && ch.isFinite(), oss.str());
    }
}
} // namespace mphys
