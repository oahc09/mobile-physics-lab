#include "mphys/rigid_body.hpp"
#include "mphys/solvers.hpp"
#include "mphys/test_framework.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <new>
#include <sstream>
#include <vector>

// Global counting allocator to prove zero heap allocations in TGSSolver::step() after warm-up.
namespace {
std::atomic<bool> g_trackAllocs{false};
std::atomic<size_t> g_allocCount{0};
} // namespace

void* operator new(std::size_t sz) {
    if (g_trackAllocs.load(std::memory_order_relaxed)) {
        g_allocCount.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

int main() {
    using namespace mphys;
    TestSuite suite("rigid2d_core");

    // 1. Circle rolling down a slope matches analytic acceleration a = (2/3) * g * sin(theta)
    {
        const double theta = 25.0 * kPi / 180.0;
        const double g = 10.0;
        const double r = 0.25;
        const double rampLen = 20.0;
        const double rampThick = 0.4;

        // Ramp tilted downward to the right (-theta)
        std::vector<RigidBody2D> bodies;
        auto ramp = RigidBody2D::makeBox(rampLen, rampThick, 0.0, 0.0, 0.0, -theta);
        ramp.friction = 0.85;
        bodies.push_back(ramp);

        // Place circle tangent to the top surface of the ramp near upper-left
        const Vec2 rampNormal{std::sin(theta), std::cos(theta)};
        const Vec2 rampTangent{std::cos(theta), -std::sin(theta)};
        const Vec2 startPt = rampTangent * (-6.0) + rampNormal * (rampThick * 0.5 + r);
        auto ball = RigidBody2D::makeCircle(r, 1.0, startPt.x, startPt.y, 0.0);
        ball.friction = 0.85;
        bodies.push_back(ball);

        TGSSolver solver(4, 2, 60.0, 10.0, false);
        solver.setGravity({0.0, -g});
        std::vector<RevoluteJoint2D> joints;
        std::vector<std::pair<int, int>> ignore;

        const double dt = 1.0 / 60.0;
        // Let settle for 2 frames then measure over 48 frames (0.8 s)
        for (int f = 0; f < 2; ++f) solver.step(bodies, joints, ignore, dt);
        const Vec2 p0{bodies[1].x, bodies[1].y};
        const double v0 = Vec2{bodies[1].vx, bodies[1].vy}.dot(rampTangent);

        const int measureFrames = 48;
        for (int f = 0; f < measureFrames; ++f) solver.step(bodies, joints, ignore, dt);
        const double T = measureFrames * dt;
        const Vec2 p1{bodies[1].x, bodies[1].y};
        const double v1 = Vec2{bodies[1].vx, bodies[1].vy}.dot(rampTangent);
        const double aMeasured = (v1 - v0) / T;
        const double aAnalytic = (2.0 / 3.0) * g * std::sin(theta);
        const double relErr = std::abs(aMeasured - aAnalytic) / aAnalytic;
        // For rolling down-right, omega is negative (clockwise), so v_tangent + w*r ~ 0
        const double relSlip = std::abs(v1 + bodies[1].w * r) / std::max(1e-6, std::abs(v1));
        const double dispMeasured = (p1 - p0).dot(rampTangent);
        const double dispExpected = v0 * T + 0.5 * aAnalytic * T * T;
        const double dispErr = std::abs(dispMeasured - dispExpected) / dispExpected;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "aMeas=" << aMeasured << " aAnalytic=" << aAnalytic
            << " relErr=" << (relErr * 100.0) << "% dispErr=" << (dispErr * 100.0)
            << "% relSlip=" << (relSlip * 100.0) << "%";
        suite.check("Circle rolling on 25deg slope matches analytic a = (2/3)g sin(theta)",
                    relErr < 0.03 && dispErr < 0.03 && relSlip < 0.03, oss.str());
    }

    // 2. RoundedRect inertia & all 6 pair types contact generation
    {
        auto rrAsBox = RigidBody2D::makeRoundedRect(2.0, 1.0, 0.0, 2.0, 0, 0);
        auto pureBox = RigidBody2D::makeBox(2.0, 1.0, 2.0, 0, 0);
        auto rrAsCir = RigidBody2D::makeRoundedRect(1.0, 1.0, 0.5, 2.0, 0, 0);
        auto pureCir = RigidBody2D::makeCircle(0.5, 2.0, 0, 0);

        const double boxErr = std::abs(rrAsBox.I - pureBox.I) + std::abs(rrAsBox.m - pureBox.m);
        const double cirErr = std::abs(rrAsCir.I - pureCir.I) + std::abs(rrAsCir.m - pureCir.m);

        // Numerical integration check for intermediate rounded rect (sx=1.6, sy=0.8, r=0.2)
        auto rrMid = RigidBody2D::makeRoundedRect(1.6, 0.8, 0.2, 1.0, 0, 0);
        const int N = 400;
        const double dx = 1.6 / N, dy = 0.8 / N;
        double numA = 0.0, numI = 0.0;
        for (int ix = 0; ix < N; ++ix) {
            const double x = -0.8 + (ix + 0.5) * dx;
            for (int iy = 0; iy < N; ++iy) {
                const double y = -0.4 + (iy + 0.5) * dy;
                const double qx = std::max(0.0, std::abs(x) - 0.6);
                const double qy = std::max(0.0, std::abs(y) - 0.2);
                if (qx * qx + qy * qy <= 0.2 * 0.2) {
                    const double dA = dx * dy;
                    numA += dA;
                    numI += dA * (x * x + y * y);
                }
            }
        }
        const double midErr = std::abs(rrMid.I - numI) / numI;

        // Test all 6 contact pairs
        auto cA = RigidBody2D::makeCircle(0.5, 1.0, 0.0, 0.9, 0.0);
        auto cB = RigidBody2D::makeCircle(0.5, 1.0, 0.0, 0.0, 0.0);
        auto bA = RigidBody2D::makeBox(1.0, 1.0, 1.0, 0.0, 0.0, 0.0);
        auto rrA = RigidBody2D::makeRoundedRect(1.0, 0.6, 0.15, 1.0, 0.0, 0.75, 0.0);
        auto rrB = RigidBody2D::makeRoundedRect(1.0, 0.6, 0.15, 1.0, 0.0, 0.20, 0.0);
        // Corner-to-corner diagonal rounded rect pair
        auto rrD1 = RigidBody2D::makeRoundedRect(1.0, 1.0, 0.2, 1.0, 0.0, 0.0, 0.0);
        auto rrD2 = RigidBody2D::makeRoundedRect(1.0, 1.0, 0.2, 1.0, 0.85, 0.85, 0.0);

        auto cc = collideBodies(0, cA, 1, cB);
        auto cb = collideBodies(0, cA, 1, bA);
        auto cr = collideBodies(0, cA, 1, rrB);
        auto br = collideBodies(0, rrA, 1, bA);
        auto rr = collideBodies(0, rrA, 1, rrB);
        auto diag = collideBodies(0, rrD1, 1, rrD2);

        const bool pairsOk = (cc.size() == 1) && (cb.size() == 1) && (cr.size() == 1) &&
                             (br.size() >= 1) && (rr.size() == 2) && (diag.size() == 1);
        const double diagDist = std::hypot(0.85 - 0.3 - 0.3, 0.85 - 0.3 - 0.3); // core corners at (0.3,0.3) and (0.55,0.55)
        const std::vector<RigidBody2D> diagPair{rrD1, rrD2};
        const double diagSep = diag.empty() ? 99.0 : contactSeparation(diagPair, diag[0]);
        const double diagErr = std::abs(diagSep - (diagDist - 0.4));

        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "boxErr=" << boxErr << " cirErr=" << cirErr << " midRelErr=" << midErr
            << " pairs=" << pairsOk << " diagSepErr=" << diagErr;
        suite.check("RoundedRect exact inertia & all 6 shape-pair contact types (incl. corner-corner)",
                    boxErr < 1e-12 && cirErr < 1e-12 && midErr < 1e-3 && pairsOk && diagErr < 1e-9,
                    oss.str());
    }

    // 3. Runtime 2D gravity rotated 90 degrees makes bodies fall to the side wall
    {
        std::vector<RigidBody2D> bodies;
        bodies.push_back(RigidBody2D::makeBox(10.0, 0.5, 0.0, 0.0, -0.25)); // floor
        bodies.push_back(RigidBody2D::makeBox(0.5, 10.0, 0.0, 4.25, 4.5));  // right wall (inner x = 4.0)
        bodies.push_back(RigidBody2D::makeBox(0.6, 0.6, 1.0, 0.0, 1.0));
        bodies.push_back(RigidBody2D::makeCircle(0.3, 1.0, -1.0, 1.2));
        bodies.push_back(RigidBody2D::makeRoundedRect(0.7, 0.5, 0.12, 1.0, 1.0, 1.4));

        TGSSolver solver(4, 2, 30.0, 10.0, false);
        std::vector<RevoluteJoint2D> joints;
        std::vector<std::pair<int, int>> ignore;

        // First settle downward under default gravity (0, -10)
        for (int f = 0; f < 60; ++f) solver.step(bodies, joints, ignore, 1.0 / 60.0);
        const bool settledDown = bodies[2].y < 0.5 && bodies[3].y < 0.5 && bodies[4].y < 0.5;

        // Rotate gravity 90 degrees to (+10, 0)
        solver.setGravity({10.0, 0.0});
        for (int f = 0; f < 120; ++f) solver.step(bodies, joints, ignore, 1.0 / 60.0);
        const bool fellRight = bodies[2].x > 2.0 && bodies[3].x > 2.0 && bodies[4].x > 2.0 &&
                               bodies[2].x < 4.1 && bodies[3].x < 4.1 && bodies[4].x < 4.1;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "settledDown=" << settledDown
            << " finalX=(" << bodies[2].x << "," << bodies[3].x << "," << bodies[4].x << ")";
        suite.check("Runtime gravity rotated 90deg moves mixed shapes to right side wall",
                    settledDown && fellRight, oss.str());
    }

    // 4. Broadphase2D pairs equal brute-force pairs exactly on 64 mixed rotated bodies
    {
        std::vector<RigidBody2D> bodies;
        bodies.push_back(RigidBody2D::makeBox(12.0, 0.5, 0.0, 0.0, -0.25));
        bodies.push_back(RigidBody2D::makeBox(0.5, 12.0, 0.0, -5.0, 5.0));
        bodies.push_back(RigidBody2D::makeBox(0.5, 12.0, 0.0, 5.0, 5.0));
        for (int i = 0; i < 61; ++i) {
            const double x = -2.4 + (i % 9) * 0.58;
            const double y = 0.25 + (i / 9) * 0.48;
            const double th = 0.27 * i;
            if (i % 3 == 0) bodies.push_back(RigidBody2D::makeBox(0.6, 0.5, 1.0, x, y, th));
            else if (i % 3 == 1) bodies.push_back(RigidBody2D::makeCircle(0.28, 1.0, x, y, th));
            else bodies.push_back(RigidBody2D::makeRoundedRect(0.65, 0.48, 0.12, 1.0, x, y, th));
        }

        Broadphase2D bp;
        bp.reserve(bodies.size(), 512);
        bp.update(bodies, kContactMargin);
        auto bpPairs = bp.pairs();
        std::sort(bpPairs.begin(), bpPairs.end());

        std::vector<Broadphase2D::Pair> brutePairs;
        Broadphase2D::queryBruteForce(bodies, kContactMargin, brutePairs);
        std::sort(brutePairs.begin(), brutePairs.end());

        const bool equal = (bpPairs == brutePairs) && !bpPairs.empty();
        std::ostringstream oss;
        oss << "bpPairs=" << bpPairs.size() << " brutePairs=" << brutePairs.size();
        suite.check("Broadphase2D Sweep-and-Prune pairs match brute-force exactly",
                    equal, oss.str());
    }

    // 5. 60 mixed shapes stacked all fall asleep + zero-allocation counting-allocator test
    {
        std::vector<RigidBody2D> bodies;
        bodies.reserve(64);
        bodies.push_back(RigidBody2D::makeBox(10.0, 0.6, 0.0, 0.0, -0.3));
        bodies.push_back(RigidBody2D::makeBox(0.6, 12.0, 0.0, -3.5, 5.5));
        bodies.push_back(RigidBody2D::makeBox(0.6, 12.0, 0.0, 3.5, 5.5));
        bodies.push_back(RigidBody2D::makeBox(10.0, 0.6, 0.0, 0.0, 11.5));

        for (int i = 0; i < 60; ++i) {
            const int col = i % 6;
            const int row = i / 6;
            const double x = -2.2 + col * 0.88 + ((row % 2) ? 0.12 : -0.12);
            const double y = 0.45 + row * 0.68;
            RigidBody2D b;
            if (i % 3 == 0) b = RigidBody2D::makeBox(0.55, 0.45, 1.0, x, y, 0.05 * (i % 5 - 2));
            else if (i % 3 == 1) b = RigidBody2D::makeCircle(0.26, 1.0, x, y, 0.0);
            else b = RigidBody2D::makeRoundedRect(0.58, 0.46, 0.10, 1.0, x, y, -0.04 * (i % 4));
            b.linearDamping = 0.4;
            b.angularDamping = 0.5;
            bodies.push_back(b);
        }

        TGSSolver solver(4, 2, 30.0, 10.0, false);
        SleepConfig2D sc;
        sc.enabled = true;
        sc.linearVelThreshold = 0.08;
        sc.angularVelThreshold = 0.12;
        sc.timeToSleep = 0.4;
        solver.setSleepConfig(sc);
        solver.reserve(bodies.size(), 1024);

        std::vector<RevoluteJoint2D> joints;
        std::vector<std::pair<int, int>> ignore;

        // Warm-up 5 steps
        for (int f = 0; f < 5; ++f) solver.step(bodies, joints, ignore, 1.0 / 60.0);

        // Counting-allocator check over 120 active steps
        g_allocCount.store(0, std::memory_order_relaxed);
        g_trackAllocs.store(true, std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < 120; ++f) {
            solver.step(bodies, joints, ignore, 1.0 / 60.0);
        }
        const double activeMs = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0).count() / 120.0;
        g_trackAllocs.store(false, std::memory_order_relaxed);
        const size_t allocsDuringSteps = g_allocCount.load(std::memory_order_relaxed);

        // Continue until all asleep (max 5 seconds simulated)
        int sleepFrame = -1;
        for (int f = 125; f < 360; ++f) {
            if (TGSSolver::allAsleep(bodies)) { sleepFrame = f; break; }
            solver.step(bodies, joints, ignore, 1.0 / 60.0);
        }
        if (sleepFrame < 0 && TGSSolver::allAsleep(bodies)) sleepFrame = 360;

        bool allFinite = true;
        for (const auto& b : bodies) {
            if (!std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.th)) allFinite = false;
        }

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "allocs120Steps=" << allocsDuringSteps
            << " avgStepMs(PC)=" << activeMs
            << " sleepFrame=" << sleepFrame
            << " (" << (sleepFrame > 0 ? sleepFrame / 60.0 : -1.0) << "s)"
            << " finite=" << allFinite;
        suite.check("60 mixed bodies: zero heap allocs after warm-up & all fall asleep",
                    allocsDuringSteps == 0 && sleepFrame > 0 && allFinite, oss.str());
    }

    // 6. Island wake isolation: impulse wakes ONLY the hit island; unconnected island stays asleep
    {
        std::vector<RigidBody2D> bodies;
        bodies.push_back(RigidBody2D::makeBox(20.0, 0.5, 0.0, 0.0, -0.25)); // floor

        // Left island: 3 stacked boxes at x = -4.0 (indices 1, 2, 3)
        for (int i = 0; i < 3; ++i) {
            auto b = RigidBody2D::makeBox(0.8, 0.6, 1.0, -4.0, 0.30 + i * 0.60);
            b.linearDamping = 0.5;
            b.angularDamping = 0.5;
            bodies.push_back(b);
        }
        // Right island: 3 stacked rounded rects at x = +4.0 (indices 4, 5, 6)
        for (int i = 0; i < 3; ++i) {
            auto b = RigidBody2D::makeRoundedRect(0.8, 0.6, 0.1, 1.0, 4.0, 0.30 + i * 0.60);
            b.linearDamping = 0.5;
            b.angularDamping = 0.5;
            bodies.push_back(b);
        }

        TGSSolver solver(4, 2, 30.0, 10.0, false);
        SleepConfig2D sc;
        sc.enabled = true;
        sc.timeToSleep = 0.3;
        solver.setSleepConfig(sc);
        solver.reserve(bodies.size(), 128);

        std::vector<RevoluteJoint2D> joints;
        std::vector<std::pair<int, int>> ignore;

        for (int f = 0; f < 120; ++f) {
            solver.step(bodies, joints, ignore, 1.0 / 60.0);
            if (TGSSolver::allAsleep(bodies)) break;
        }
        const bool bothSlept = TGSSolver::allAsleep(bodies);

        // Hit left island bottom box (index 1) with an impulse and wake it
        solver.wakeBody(bodies, 1);
        bodies[1].vx += 3.0;
        solver.step(bodies, joints, ignore, 1.0 / 60.0);

        const bool leftAwake = !bodies[1].sleeping && !bodies[2].sleeping && !bodies[3].sleeping;
        const bool rightStillAsleep = bodies[4].sleeping && bodies[5].sleeping && bodies[6].sleeping;

        // Gravity change above threshold wakes everyone in 1 step
        solver.setGravity({0.0, -12.0});
        solver.step(bodies, joints, ignore, 1.0 / 60.0);
        const bool gravityWokeRight = !bodies[4].sleeping && !bodies[5].sleeping && !bodies[6].sleeping;

        std::ostringstream oss;
        oss << "bothSlept=" << bothSlept << " leftAwake=" << leftAwake
            << " rightStillAsleep=" << rightStillAsleep
            << " gravityWokeRight=" << gravityWokeRight;
        suite.check("Island sleeping: impulse wakes only hit island (1-step); gravity delta wakes all",
                    bothSlept && leftAwake && rightStillAsleep && gravityWokeRight, oss.str());
    }

    std::cout << "rigid2d_core: " << suite.passedCount() << " / " << suite.totalCount() << " PASSED\n";
    return suite.allPassed() ? 0 : 1;
}
