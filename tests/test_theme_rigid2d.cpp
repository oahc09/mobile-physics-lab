#include "mphys/theme_rigid2d.hpp"
#include "mphys/test_framework.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <new>
#include <sstream>
#include <vector>

namespace {
std::atomic<bool> g_trackAllocs{false};
std::atomic<size_t> g_allocCount{0};

struct CallbackLog {
    int sleepCount = 0;
    int wakeCount = 0;
};

void onSleepCb(void* ud) { static_cast<CallbackLog*>(ud)->sleepCount++; }
void onWakeCb(void* ud)  { static_cast<CallbackLog*>(ud)->wakeCount++; }

void populate60Mixed(mphys::ThemeRigid2DWorld& world) {
    using namespace mphys;
    for (int i = 0; i < 60; ++i) {
        const int col = i % 6;
        const int row = i / 6;
        ThemeBodyDesc d;
        d.x = 0.45 + col * 0.54 + ((row % 2) ? 0.08 : -0.08);
        d.y = 0.35 + row * 0.42;
        d.th = 0.08 * ((i % 5) - 2);
        d.tag = static_cast<uint32_t>(i);
        if (i % 3 == 0) {
            d.shape = ShapeType2D::Box;
            d.width = 0.36;
            d.height = 0.30;
        } else if (i % 3 == 1) {
            d.shape = ShapeType2D::Circle;
            d.radius = 0.16;
        } else {
            d.shape = ShapeType2D::RoundedRect;
            d.width = 0.38;
            d.height = 0.30;
            d.radius = 0.07;
        }
        world.addBody(d);
    }
}
} // namespace

#if !defined(__SANITIZE_ADDRESS__)
void* operator new(std::size_t sz) {
    if (g_trackAllocs.load(std::memory_order_relaxed)) {
        g_allocCount.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

int main() {
    using namespace mphys;
    TestSuite suite("theme_rigid2d");

    // 1. 60 mixed bodies: zero heap allocs after warm-up, per-step timing, time-to-all-asleep,
    //    noisy stationary sensor stays asleep, tilt & shake wake within 1 step with debounce.
    {
        ThemeRigid2DConfig cfg;
        cfg.width = 3.6;
        cfg.height = 6.4;
        ThemeRigid2DWorld world(cfg);
        world.reserve(64, 4);
        world.addAvoidanceRegion({1.8, 5.2, 1.05, 0.38, 0.12, true}); // clock widget
        populate60Mixed(world);

        CallbackLog cb;
        world.setCallbacks(onSleepCb, onWakeCb, &cb);

        const double dt = 1.0 / 60.0;
        // Warm-up 5 steps
        for (int f = 0; f < 5; ++f) world.step(dt);

        // Zero-allocation proof + PC per-step timing over 90 active steps
        g_allocCount.store(0, std::memory_order_relaxed);
        g_trackAllocs.store(true, std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < 90; ++f) {
            // Feed noisy stationary gravity (noise +-0.25 m/s^2 < deadzone 0.45)
            const double nx = 0.22 * std::sin(f * 1.7);
            const double ny = 0.22 * std::cos(f * 2.3);
            world.setTiltInput(nx, -10.0 + ny);
            world.step(dt);
        }
        const double avgStepMs = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - t0).count() / 90.0;
        g_trackAllocs.store(false, std::memory_order_relaxed);
        const size_t allocs = g_allocCount.load(std::memory_order_relaxed);

        // Continue with noisy stationary sensor until all asleep
        int sleepFrame = -1;
        for (int f = 95; f < 300; ++f) {
            const double nx = 0.22 * std::sin(f * 1.7);
            const double ny = 0.22 * std::cos(f * 2.3);
            world.setTiltInput(nx, -10.0 + ny);
            world.step(dt);
            if (world.allAsleep()) { sleepFrame = f; break; }
        }
        const double timeToSleepSec = (sleepFrame > 0) ? (sleepFrame * dt) : -1.0;

        // Verify noisy stationary sequence keeps it asleep for 60 more frames
        const int wakesBeforeNoise = cb.wakeCount;
        bool stayedAsleep = world.allAsleep();
        for (int f = 0; f < 60; ++f) {
            const double nx = 0.25 * std::sin(f * 3.1);
            const double ny = 0.25 * std::cos(f * 2.7);
            world.setTiltInput(nx, -10.0 + ny);
            world.step(dt);
            if (!world.allAsleep()) stayedAsleep = false;
        }
        const bool noSpuriousWake = (cb.wakeCount == wakesBeforeNoise);

        // Feed real tilt (30 deg -> gx=5.0, gy=-8.66) -> wakes within 1 step once filtered delta crosses deadzone
        int tiltWakeSteps = 0;
        for (int f = 0; f < 10; ++f) {
            world.setTiltInput(5.0, -8.66);
            world.step(dt);
            ++tiltWakeSteps;
            if (!world.allAsleep()) break;
        }
        const bool tiltWoke = !world.allAsleep() && (cb.wakeCount == wakesBeforeNoise + 1);

        // Return gravity to vertical and let settle again; measure settling time after input stops
        for (int f = 0; f < 30; ++f) {
            world.setTiltInput(0.0, -10.0);
            world.step(dt);
        }
        int reSleepFrames = 0;
        while (!world.allAsleep() && reSleepFrames < 240) {
            world.step(dt);
            ++reSleepFrames;
        }
        const double reSleepSec = reSleepFrames * dt;

        // Shake test: below threshold -> no wake; above threshold -> wake in 1 step; cooldown -> debounced
        const bool subThreshFired = world.feedShakeAccel(8.0, 6.0); // mag = 10 < 14
        const bool stillAsleepAfterSub = world.allAsleep();

        const bool shakeFired = world.feedShakeAccel(15.0, 12.0); // mag = 19.2 >= 14
        world.step(dt);
        const bool shakeWokeIn1Step = !world.allAsleep();
        const bool debouncedDuringCooldown = !world.feedShakeAccel(20.0, 15.0);

        // Advance past cooldown (0.45 s = 27 frames)
        for (int f = 0; f < 30; ++f) world.step(dt);
        const bool shakeFiredAfterCooldown = world.feedShakeAccel(18.0, 10.0);

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "allocs=" << allocs << " avgStepMs(PC)=" << avgStepMs
            << " initSleep=" << timeToSleepSec << "s reSleep=" << reSleepSec << "s"
            << " stayedAsleep=" << stayedAsleep << " noSpurious=" << noSpuriousWake
            << " tiltWoke=" << tiltWoke << "(" << tiltWakeSteps << "f)"
            << " shake=" << (shakeFired && shakeWokeIn1Step && !subThreshFired && stillAsleepAfterSub &&
                             debouncedDuringCooldown && shakeFiredAfterCooldown);
        suite.check("60 mixed bodies: 0-alloc, noisy stationary stays asleep, tilt & shake wake + debounce",
                    allocs == 0 && sleepFrame > 0 && stayedAsleep && noSpuriousWake &&
                    tiltWoke && !subThreshFired && stillAsleepAfterSub &&
                    shakeFired && shakeWokeIn1Step && debouncedDuringCooldown && shakeFiredAfterCooldown,
                    oss.str());
    }

    // 2. Drag (soft constraint with force cap) & fast fling (speed clamp, never leaves bounds)
    {
        ThemeRigid2DConfig cfg;
        cfg.width = 3.6;
        cfg.height = 6.4;
        cfg.maxDragForce = 50.0;
        cfg.maxFlingSpeed = 12.0;
        ThemeRigid2DWorld world(cfg);
        world.reserve(8, 2);

        ThemeBodyDesc d;
        d.shape = ShapeType2D::Circle;
        d.radius = 0.22;
        d.x = 1.8;
        d.y = 1.0;
        const int id = world.addBody(d);

        const int picked = world.beginDrag(1.8, 1.0);
        // Pull very far in one step to verify drag force is capped
        world.moveDrag(3.5, 6.0, 1.0 / 60.0);
        world.step(1.0 / 60.0);
        // Compute velocity after 1 step of max force: dv <= (maxDragForce / m + |g|) * dt
        const auto& rb = world.rawBodies()[4]; // 0..3 walls, 4 is first dynamic body
        const double maxExpectedDv = (cfg.maxDragForce / rb.m + 10.5) * (1.0 / 60.0) + 0.05;
        const double actualSpeed = std::hypot(rb.vx, rb.vy);
        const bool dragForceCapped = (actualSpeed <= maxExpectedDv);

        // Extreme fling pointer motion (100+ m/s) -> release -> verify speed <= maxFlingSpeed and never OOB
        world.moveDrag(0.1, 0.1, 1.0 / 60.0);
        world.moveDrag(3.5, 6.3, 1.0 / 60.0); // > 400 m/s pointer velocity
        world.endDrag();
        const double flingSpeed = std::hypot(rb.vx, rb.vy);
        const bool flingCapped = (flingSpeed <= cfg.maxFlingSpeed + 1e-6) && (flingSpeed > 5.0);

        int maxOob = 0;
        for (int f = 0; f < 120; ++f) {
            world.step(1.0 / 60.0);
            const auto st = world.computeStats();
            maxOob = std::max(maxOob, st.outOfBoundsCount);
        }

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "picked=" << picked << " dragSpd=" << actualSpeed << "<=" << maxExpectedDv
            << " flingSpd=" << flingSpeed << " maxOob=" << maxOob;
        suite.check("Drag force cap & fast fling speed clamp with zero out-of-bounds",
                    picked == id && dragForceCapped && flingCapped && maxOob == 0, oss.str());
    }

    // 3. Moving avoidance region pushes bodies out smoothly without velocity blow-up
    {
        ThemeRigid2DConfig cfg;
        cfg.width = 3.6;
        cfg.height = 6.4;
        ThemeRigid2DWorld world(cfg);
        world.reserve(24, 2);

        const int regId = world.addAvoidanceRegion({1.8, 5.2, 0.9, 0.35, 0.1, true});
        for (int i = 0; i < 18; ++i) {
            ThemeBodyDesc d;
            d.shape = (i % 3 == 0) ? ShapeType2D::Box : ((i % 3 == 1) ? ShapeType2D::Circle : ShapeType2D::RoundedRect);
            d.x = 0.6 + (i % 6) * 0.48;
            d.y = 0.35 + (i / 6) * 0.45;
            d.width = 0.36; d.height = 0.30; d.radius = (d.shape == ShapeType2D::Circle) ? 0.16 : 0.07;
            world.addBody(d);
        }

        // Let settle at bottom
        for (int f = 0; f < 90; ++f) world.step(1.0 / 60.0);

        // Move avoidance region smoothly down directly onto the stacked bodies
        double maxSpeedSeen = 0.0;
        int maxOob = 0;
        for (int f = 0; f < 45; ++f) {
            const double cy = 5.2 - (4.4 * f / 44.0); // sweeps from y=5.2 down to y=0.8
            world.updateAvoidanceRegion(regId, 1.8, cy, 0.9, 0.35, 0.1);
            world.step(1.0 / 60.0);
            for (size_t i = 5; i < world.rawBodies().size(); ++i) {
                const auto& b = world.rawBodies()[i];
                maxSpeedSeen = std::max(maxSpeedSeen, std::hypot(b.vx, b.vy));
            }
            maxOob = std::max(maxOob, world.computeStats().outOfBoundsCount);
        }
        // Let settle for 30 frames after avoidance stops
        for (int f = 0; f < 30; ++f) world.step(1.0 / 60.0);
        const auto finalStats = world.computeStats();

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "maxSpeed=" << maxSpeedSeen << " finalOverlap=" << finalStats.avoidanceOverlapCount
            << " maxOob=" << maxOob << " maxPen=" << finalStats.maxPenetration;
        suite.check("Moving avoidance region pushes bodies out smoothly with no velocity blow-up",
                    maxSpeedSeen < 6.0 && finalStats.avoidanceOverlapCount == 0 && maxOob == 0,
                    oss.str());
    }

    // 4. Screen bounds change (rotation / fold) wakes sleeping bodies and keeps all in bounds
    {
        ThemeRigid2DConfig cfg;
        cfg.width = 3.6;
        cfg.height = 6.4;
        ThemeRigid2DWorld world(cfg);
        world.reserve(16, 1);

        CallbackLog cb;
        world.setCallbacks(onSleepCb, onWakeCb, &cb);

        for (int i = 0; i < 12; ++i) {
            ThemeBodyDesc d;
            d.shape = (i % 2 == 0) ? ShapeType2D::RoundedRect : ShapeType2D::Circle;
            d.x = 0.6 + (i % 4) * 0.7;
            d.y = 0.4 + (i / 4) * 0.5;
            d.width = 0.4; d.height = 0.32; d.radius = (d.shape == ShapeType2D::Circle) ? 0.18 : 0.08;
            world.addBody(d);
        }

        for (int f = 0; f < 180 && !world.allAsleep(); ++f) world.step(1.0 / 60.0);
        const bool sleptFirst = world.allAsleep();
        const int wakesBefore = cb.wakeCount;

        // Rotate screen: portrait (3.6 x 6.4) -> landscape (6.4 x 3.6)
        world.setBounds(6.4, 3.6);
        const bool wokeOnResize = !world.allAsleep() && (cb.wakeCount == wakesBefore + 1);
        const int oobAfterResize = world.computeStats().outOfBoundsCount;

        for (int f = 0; f < 180 && !world.allAsleep(); ++f) world.step(1.0 / 60.0);
        const bool reslept = world.allAsleep();

        std::ostringstream oss;
        oss << "sleptFirst=" << sleptFirst << " wokeOnResize=" << wokeOnResize
            << " oob=" << oobAfterResize << " reslept=" << reslept;
        suite.check("Boundary change (rotation/fold) wakes bodies immediately and keeps in bounds",
                    sleptFirst && wokeOnResize && oobAfterResize == 0 && reslept, oss.str());
    }

    std::cout << "theme_rigid2d: " << suite.passedCount() << " / " << suite.totalCount() << " PASSED\n";
    return suite.allPassed() ? 0 : 1;
}
