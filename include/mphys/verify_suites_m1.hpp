#pragma once

#include "mphys/broadphase.hpp"
#include "mphys/collision3d.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/test_framework.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace mphys {

inline void runBroadphaseSchedulingSuite(TestSuite& suite) {
    std::cout << "\n[Suite 7] Broadphase (BVH / SAP / SpatialHash), 3D CCD, Manifold Clipping & Scheduling\n";

    // ------------------------------------------------------------------------
    // 7.1 Broadphase: 240 random 3D AABBs vs Brute-Force O(N^2) ground truth
    // ------------------------------------------------------------------------
    std::mt19937 rng(20261220);
    std::uniform_real_distribution<double> posDist(-10.0, 10.0);
    std::uniform_real_distribution<double> extDist(0.25, 1.1);

    const int N = 240;
    std::vector<AABB3D> boxes;
    boxes.reserve(N);
    for (int i = 0; i < N; ++i) {
        Vec3 c{posDist(rng), posDist(rng), posDist(rng)};
        Vec3 h{extDist(rng), extDist(rng), extDist(rng)};
        boxes.push_back({c - h, c + h});
    }

    auto t0 = std::chrono::steady_clock::now();
    auto refPairs = queryPairsBruteForce(boxes);
    auto t1 = std::chrono::steady_clock::now();

    DynamicBVH bvh(0.15);
    auto t2 = std::chrono::steady_clock::now();
    bvh.buildFromBoxes(boxes);
    auto bvhPairs = bvh.queryPairs();
    auto t3 = std::chrono::steady_clock::now();

    SweepAndPrune3D sap;
    auto t4 = std::chrono::steady_clock::now();
    sap.update(boxes);
    auto sapPairs = sap.queryPairs();
    auto t5 = std::chrono::steady_clock::now();

    SpatialHash3D sh(1.6, 8192);
    auto t6 = std::chrono::steady_clock::now();
    sh.update(boxes);
    auto shPairs = sh.queryPairs();
    auto t7 = std::chrono::steady_clock::now();

    auto us = [](auto a, auto b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    };

    suite.check("Broadphase DynamicBVH 100% recall & 0 false positives (N=240)",
                bvhPairs == refPairs && !refPairs.empty(),
                "pairs=" + std::to_string(bvhPairs.size()) + "/" + std::to_string(refPairs.size()) +
                ", bvh=" + fmtDouble(us(t2, t3), 1) + "us vs bf=" + fmtDouble(us(t0, t1), 1) + "us");

    suite.check("Broadphase SweepAndPrune 100% recall & 0 false positives (N=240)",
                sapPairs == refPairs,
                "pairs=" + std::to_string(sapPairs.size()) + "/" + std::to_string(refPairs.size()) +
                ", sap=" + fmtDouble(us(t4, t5), 1) + "us");

    suite.check("Broadphase SpatialHash 100% recall & 0 false positives (N=240)",
                shPairs == refPairs,
                "pairs=" + std::to_string(shPairs.size()) + "/" + std::to_string(refPairs.size()) +
                ", hash=" + fmtDouble(us(t6, t7), 1) + "us");

    // ------------------------------------------------------------------------
    // 7.2 3D CCD (Conservative Advancement TOI) — high-speed 120 m/s vs thin wall
    // ------------------------------------------------------------------------
    const double dt = 1.0 / 60.0;
    OBB3D bullet({-1.0, 0.0, 0.0}, {0.1, 0.1, 0.1});
    Motion3D bulletMot{{120.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    OBB3D thinWall({0.0, 0.0, 0.0}, {0.05, 2.0, 2.0});
    Motion3D wallMot{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};

    // Analytic TOI: gap = 1.0 - 0.1 - 0.05 = 0.85m; frame displacement = 120/60 = 2.0m -> toi = 0.425
    CCDResult3D ccdHit = ccdConservativeAdvancement3D(bullet, bulletMot, thinWall, wallMot, dt);
    suite.check("3D CCD Conservative Advancement catches 120m/s bullet vs thin wall",
                ccdHit.hit && std::abs(ccdHit.toi - 0.425) < 0.003 && ccdHit.normal.x > 0.99,
                "toi=" + fmtDouble(ccdHit.toi, 4) + " (analytic=0.4250), iters=" +
                std::to_string(ccdHit.iterations) + ", nx=" + fmtDouble(ccdHit.normal.x, 3));

    OBB3D missBullet({-1.0, 3.0, 0.0}, {0.1, 0.1, 0.1});
    CCDResult3D ccdMiss = ccdConservativeAdvancement3D(missBullet, bulletMot, thinWall, wallMot, dt);
    suite.check("3D CCD reports no hit on non-intersecting high-speed trajectory",
                !ccdMiss.hit && ccdMiss.toi == 1.0,
                "hit=" + std::string(ccdMiss.hit ? "true" : "false"));

    // ------------------------------------------------------------------------
    // 7.3 3D Box-Box Multi-Point Contact Manifold (Sutherland-Hodgman Clipping)
    // ------------------------------------------------------------------------
    OBB3D botBox({0.0, 0.0, 0.0}, {0.5, 0.5, 0.5});
    OBB3D topBox({0.0, 0.96, 0.0}, {0.5, 0.5, 0.5});
    ContactManifold3D man = collideBoxBoxManifold3D(botBox, topBox);

    double minDepth = 1e9, maxDepth = -1e9;
    double minX = 1e9, maxX = -1e9, minZ = 1e9, maxZ = -1e9;
    for (const auto& pt : man.points) {
        minDepth = std::min(minDepth, pt.depth);
        maxDepth = std::max(maxDepth, pt.depth);
        minX = std::min(minX, pt.posB.x);
        maxX = std::max(maxX, pt.posB.x);
        minZ = std::min(minZ, pt.posB.z);
        maxZ = std::max(maxZ, pt.posB.z);
    }
    double contactArea = (man.points.size() == 4) ? ((maxX - minX) * (maxZ - minZ)) : 0.0;

    suite.check("3D Box-Box Sutherland-Hodgman clipping yields stable 4-point manifold",
                man.points.size() == 4 && man.normal.y > 0.999 &&
                std::abs(minDepth - 0.04) < 1e-3 && std::abs(maxDepth - 0.04) < 1e-3 &&
                std::abs(contactArea - 1.0) < 1e-2,
                "pts=" + std::to_string(man.points.size()) +
                ", ny=" + fmtDouble(man.normal.y, 3) +
                ", depth=" + fmtDouble(maxDepth, 4) + "m, area=" + fmtDouble(contactArea, 3) + "m^2");

    // ------------------------------------------------------------------------
    // 7.4 Island Builder & Sleeping (3 separate stacks + wake on impulse)
    // ------------------------------------------------------------------------
    IslandWorld3D world(2);
    world.addBox({0.0, -0.5, 0.0}, {12.0, 0.5, 12.0}, 0.0); // static ground
    int stackTop[3] = {-1, -1, -1};
    for (int s = 0; s < 3; ++s) {
        double sx = (s - 1) * 4.0;
        world.addBox({sx, 0.45, 0.0}, {0.45, 0.45, 0.45}, 1.0);
        stackTop[s] = world.addBox({sx, 1.35, 0.0}, {0.45, 0.45, 0.45}, 1.0);
    }

    // Step 120 frames (2.0s) so all 3 islands settle and enter sleep
    for (int f = 0; f < 120; ++f) {
        world.step(dt, 10, true, true);
    }
    int sleepingBefore = world.sleepingBodyCount();
    int solvedBefore = world.solvedIslandCount();
    int islandCount = static_cast<int>(world.islands().size());

    // Measure sleeping step time vs awake step time
    auto ts0 = std::chrono::steady_clock::now();
    for (int f = 0; f < 20; ++f) world.step(dt, 10, true, true);
    auto ts1 = std::chrono::steady_clock::now();
    double sleepStepUs = us(ts0, ts1) / 20.0;

    // Wake island 0 with an impulse; islands 1 and 2 must stay asleep
    world.applyImpulse(stackTop[0], {1.5, 0.0, 0.0});
    world.step(dt, 10, true, true);
    int awakeAfterImpulse = world.awakeBodyCount();
    int sleepingAfterImpulse = world.sleepingBodyCount();

    suite.check("Island Builder & Sleeping puts 3 calm islands to sleep and wakes only hit island",
                islandCount == 3 && sleepingBefore == 6 && solvedBefore == 0 &&
                awakeAfterImpulse == 2 && sleepingAfterImpulse == 4,
                "islands=" + std::to_string(islandCount) +
                ", asleep=" + std::to_string(sleepingBefore) + "/6" +
                ", sleepStep=" + fmtDouble(sleepStepUs, 1) + "us" +
                ", afterHitAwake=" + std::to_string(awakeAfterImpulse) +
                "/asleep=" + std::to_string(sleepingAfterImpulse));

    // ------------------------------------------------------------------------
    // 7.5 JobPool Multi-Threaded Determinism
    // ------------------------------------------------------------------------
    const int M = 4096;
    std::vector<double> serialOut(M, 0.0), parallelOut(M, 0.0);
    auto computeItem = [](int i) -> double {
        double x = static_cast<double>(i) * 0.0013 + 0.1;
        return std::sin(x) * std::cos(x * 1.7) + std::sqrt(x * x + 1.0);
    };
    for (int i = 0; i < M; ++i) serialOut[i] = computeItem(i);

    JobPool pool(4);
    pool.parallelFor(M, [&](int i) { parallelOut[i] = computeItem(i); });

    double maxDiff = 0.0;
    for (int i = 0; i < M; ++i) {
        maxDiff = std::max(maxDiff, std::abs(serialOut[i] - parallelOut[i]));
    }
    suite.check("JobPool parallelFor matches single-threaded output deterministically",
                maxDiff == 0.0,
                "threads=" + std::to_string(pool.threadCount() + 1) +
                ", items=" + std::to_string(M) + ", maxDiff=" + fmtDouble(maxDiff, 8));
}

} // namespace mphys
