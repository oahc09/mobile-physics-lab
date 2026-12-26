// C3: 3D phone-box interactive theme world + 3-tier quality fallback tests.
// Includes a counting global allocator (this binary only) to prove zero heap allocation in step().
#include "mphys/theme_3d.hpp"
#include "mphys/test_framework.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

namespace {
std::atomic<bool> g_trackAllocs{false};
std::atomic<size_t> g_allocCount{0};

struct CallbackLog {
    int sleepCount = 0;
    int wakeCount = 0;
};
void onSleepCb(void* ud) { static_cast<CallbackLog*>(ud)->sleepCount++; }
void onWakeCb(void* ud) { static_cast<CallbackLog*>(ud)->wakeCount++; }

} // namespace

#if !defined(__SANITIZE_ADDRESS__)
namespace {
void* countedAlloc(std::size_t n) {
    if (g_trackAllocs.load(std::memory_order_relaxed)) g_allocCount.fetch_add(1, std::memory_order_relaxed);
    return std::malloc(n ? n : 1);
}
void countedFree(void* p) noexcept { std::free(p); }
} // namespace
void* operator new(std::size_t n) { void* p = countedAlloc(n); if (!p) throw std::bad_alloc(); return p; }
void* operator new[](std::size_t n) { void* p = countedAlloc(n); if (!p) throw std::bad_alloc(); return p; }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    if (g_trackAllocs.load(std::memory_order_relaxed)) g_allocCount.fetch_add(1, std::memory_order_relaxed);
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(a), n ? n : 1) != 0) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { countedFree(p); }
void operator delete[](void* p) noexcept { countedFree(p); }
void operator delete(void* p, std::size_t) noexcept { countedFree(p); }
void operator delete[](void* p, std::size_t) noexcept { countedFree(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { countedFree(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { countedFree(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
#endif

namespace {

using namespace mphys;

constexpr double kDt = 1.0 / 60.0;

// Representative 3D phone-box scene: mixed boxes, spheres and capsules.
void populateScene(ThemeRigid3DWorld& w, int count) {
    for (int i = 0; i < count; ++i) {
        ThemeBody3DDesc d;
        const int col = i % 4;
        const int row = (i / 4) % 4;
        const int layer = i / 16;
        d.pos = {-1.2 + col * 0.75, -2.6 + row * 0.75 + layer * 3.0, -0.25 + ((i % 3) * 0.25)};
        d.rot = Quat::fromAxisAngle(Vec3{0.3, 1.0, 0.2}, 0.35 * (i % 5));
        d.tag = static_cast<uint32_t>(i);
        if (i % 5 == 0) {
            d.shape = ThemeShape3D::Sphere;
            d.radius = 0.2;
        } else if (i % 7 == 0) {
            d.shape = ThemeShape3D::Capsule;
            d.radius = 0.12;
            d.halfHeight = 0.2;
        } else {
            d.shape = ThemeShape3D::Box;
            d.halfExtents = {0.22, 0.22, 0.18};
        }
        w.addBody(d);
    }
}

// Feed a constant tilt sensor value for several frames (the low-pass filter needs repeated samples).
void holdTilt(ThemeRigid3DWorld& w, const Vec3& g, int frames, double dt = kDt) {
    for (int f = 0; f < frames; ++f) {
        w.setTiltInput(g);
        w.step(dt);
    }
}

int settle(ThemeRigid3DWorld& w, int maxFrames, double dt = kDt) {
    for (int f = 0; f < maxFrames; ++f) {
        w.step(dt);
        if (w.allAsleep()) return f + 1;
    }
    return -1;
}

bool finiteTransform(const ThemeBody3DTransform& t) {
    return std::isfinite(t.pos.x) && std::isfinite(t.pos.y) && std::isfinite(t.pos.z) &&
           std::isfinite(t.rot.w) && std::isfinite(t.rot.x) && std::isfinite(t.rot.y) && std::isfinite(t.rot.z);
}

} // namespace

int main() {
    TestSuite suite("theme_3d");
    std::cout << "=== C3 theme_3d: 3D phone-box theme world + quality fallback tiers ===\n";

    // ------------------------------------------------------------------
    // 1. Tilt settle -> sleep -> wake on tilt / shake / drag
    // ------------------------------------------------------------------
    {
        ThemeRigid3DWorld w;
        w.reserve(32);
        populateScene(w, 16);
        CallbackLog log;
        w.setCallbacks(onSleepCb, onWakeCb, &log);

        const int framesToSleep = settle(w, 900);
        suite.check("scene settles and allAsleep() after drop", framesToSleep > 0,
                    "frames=" + std::to_string(framesToSleep) + " (" + fmtDouble(framesToSleep * kDt, 2) + " s)");
        suite.check("onAllAsleep callback fired once", log.sleepCount == 1, "count=" + std::to_string(log.sleepCount));

        // Bodies rest on the bottom wall.
        double maxY = -1e9;
        for (int i = 0; i < w.dynamicBodyCount(); ++i) {
            ThemeBody3DTransform t;
            w.getBodyTransform(i, t);
            maxY = std::max(maxY, t.pos.y);
        }
        suite.check("bodies settled on the bottom of the box", maxY < -1.5, "maxY=" + fmtDouble(maxY, 3));

        // Noisy static sensor input inside the dead zone must not wake.
        for (int f = 0; f < 120; ++f) {
            const double noise = ((f % 2) ? 1.0 : -1.0) * 0.15;
            w.setTiltInput(noise, -10.0 + noise, -noise);
            w.step(kDt);
        }
        suite.check("dead zone: noisy static sensor keeps sleeping", w.allAsleep() && log.wakeCount == 0,
                    "wakeCount=" + std::to_string(log.wakeCount));

        // Tilt toward +x: bodies slide and settle against the +x wall, then sleep again.
        const int wakeBefore = log.wakeCount;
        holdTilt(w, Vec3{9.0, -4.0, 0.0}, 30);
        suite.check("tilt beyond dead zone wakes sleeping bodies", !w.allAsleep() && log.wakeCount == wakeBefore + 1,
                    "wakeCount=" + std::to_string(log.wakeCount));
        int tiltSleep = -1;
        for (int f = 0; f < 900; ++f) {
            w.setTiltInput(9.0, -4.0, 0.0);
            w.step(kDt);
            if (w.allAsleep()) { tiltSleep = f + 1; break; }
        }
        double meanX = 0.0, maxX = -1e9;
        int oob = w.computeStats().outOfBoundsCount;
        for (int i = 0; i < w.dynamicBodyCount(); ++i) {
            ThemeBody3DTransform t;
            w.getBodyTransform(i, t);
            meanX += t.pos.x;
            maxX = std::max(maxX, t.pos.x);
        }
        meanX /= std::max(1, w.dynamicBodyCount());
        // Right wall inner face at x = +1.8; bodies touching it have centres within ~0.3 m of it.
        suite.check("tilted scene settles against the +x side wall and sleeps", tiltSleep > 0 && meanX > 0.6 && maxX > 1.4,
                    "sleepFrames=" + std::to_string(tiltSleep) + " meanX=" + fmtDouble(meanX, 3) +
                        " maxX=" + fmtDouble(maxX, 3) + " oob=" + std::to_string(oob));

        // Shake wake + cooldown.
        const bool shook = w.feedShakeAccel(0.0, 22.0, 0.0);
        const bool shookAgain = w.feedShakeAccel(0.0, 22.0, 0.0);
        suite.check("shake above threshold wakes, second shake within cooldown ignored",
                    shook && !shookAgain && !w.allAsleep());
        suite.check("shake below threshold ignored", !w.triggerShake(Vec3{1, 0, 0}, 3.0));

        const int s2 = settle(w, 1200);
        suite.check("scene sleeps again after shake", s2 > 0, "frames=" + std::to_string(s2));

        // Drag wake: pick a body with a ray from the front.
        int topId = 0;
        double topY = -1e9;
        ThemeBody3DTransform tt;
        for (int i = 0; i < w.dynamicBodyCount(); ++i) {
            w.getBodyTransform(i, tt);
            if (tt.pos.y > topY) { topY = tt.pos.y; topId = i; }
        }
        w.getBodyTransform(topId, tt);
        const Vec3 start = tt.pos;
        const int dragId = w.beginDragRay(start + Vec3{0.0, 0.0, 5.0}, Vec3{0.0, 0.0, -1.0});
        suite.check("ray drag picks a body and wakes the world", dragId >= 0 && !w.allAsleep(),
                    "dragId=" + std::to_string(dragId));
        for (int f = 0; f < 90; ++f) {
            const double a = static_cast<double>(f + 1) / 90.0;
            const Vec3 tgt = start + Vec3{-1.2 * a, 2.2 * a, 0.0};
            w.moveDragRay(tgt + Vec3{0.0, 0.0, 5.0}, Vec3{0.0, 0.0, -1.0});
            w.step(kDt);
        }
        ThemeBody3DTransform after;
        w.getBodyTransform(dragId, after);
        const double moved = (after.pos - start).len();
        suite.check("ray drag moves the picked body toward the target", moved > 0.3, "moved=" + fmtDouble(moved, 3) + " m");
        w.endDrag();
        suite.check("drag released", w.draggedBodyId() == -1);
        const int s3 = settle(w, 1200);
        suite.check("scene sleeps again after drag", s3 > 0, "frames=" + std::to_string(s3));

        // Target-plane point drag.
        w.getBodyTransform(topId, tt);
        const int pid = w.beginDragPoint(tt.pos, Vec3{0.0, 0.0, 1.0});
        suite.check("point drag picks nearest body", pid >= 0 && !w.allAsleep(), "id=" + std::to_string(pid));
        w.endDrag();
    }

    // ------------------------------------------------------------------
    // 2. Bounds & finite state over multi-second tilt + shake + drag
    // ------------------------------------------------------------------
    {
        ThemeRigid3DWorld w;
        w.reserve(32);
        populateScene(w, 20);
        int oobTotal = 0, nonFinite = 0, dragStarts = 0;
        double maxPen = 0.0;
        int dragId = -1;
        const int frames = 60 * 12;
        for (int f = 0; f < frames; ++f) {
            const double t = f * kDt;
            // Sweeping tilt including flips and depth tilt.
            const Vec3 g{10.0 * std::sin(t * 1.7), -10.0 * std::cos(t * 1.1), 6.0 * std::sin(t * 2.3)};
            w.setTiltInput(g);
            if (f % 45 == 10) w.feedShakeAccel(25.0 * std::sin(t), 25.0 * std::cos(t * 1.3), 18.0 * std::sin(t * 0.7));
            if (f % 150 == 60) {
                ThemeBody3DTransform bt;
                w.getBodyTransform((f / 150) % w.dynamicBodyCount(), bt);
                dragId = w.beginDragRay(bt.pos + Vec3{0.0, 0.0, 5.0}, Vec3{0.0, 0.0, -1.0});
                if (dragId >= 0) ++dragStarts;
            }
            if (dragId >= 0) {
                // Fast, wide pointer motion, including targets beyond the box.
                const Vec3 o{3.0 * std::sin(t * 9.0), 4.0 * std::cos(t * 7.0), 5.0};
                w.moveDragRay(o, Vec3{0.0, 0.0, -1.0});
            }
            if (f % 150 == 120 && dragId >= 0) { w.endDrag(); dragId = -1; }
            // Occasional tier changes (quality switches) during interaction.
            if (f == 300) w.setSolverQuality(2, 1);
            if (f == 500) w.setSolverQuality(6, 3);

            w.step(kDt);
            const Theme3DStepStats st = w.computeStats();
            oobTotal += st.outOfBoundsCount;
            nonFinite += st.nonFiniteCount;
            maxPen = std::max(maxPen, st.maxPenetration);
            for (int i = 0; i < w.dynamicBodyCount(); ++i) {
                ThemeBody3DTransform bt;
                w.getBodyTransform(i, bt);
                if (!finiteTransform(bt)) ++nonFinite;
            }
        }
        suite.check("zero out-of-bounds escapes over 12 s tilt+shake+drag", oobTotal == 0, "oob=" + std::to_string(oobTotal));
        suite.check("all positions/orientations finite", nonFinite == 0, "nonFinite=" + std::to_string(nonFinite));
        suite.check("drag engaged during stress sequence", dragStarts > 0, "dragStarts=" + std::to_string(dragStarts));
        suite.check("transient penetration during violent shake/drag stays below body size and recovers", maxPen < 0.35, "maxPen=" + fmtDouble(maxPen, 4));

        // Non-finite inputs are ignored.
        w.setTiltInput(std::nan(""), 0.0, 0.0);
        w.feedShakeAccel(std::nan(""), 0.0, 0.0);
        w.moveDragTarget(Vec3{std::nan(""), 0, 0});
        w.step(std::nan(""));
        w.step(kDt);
        int nf = 0;
        for (int i = 0; i < w.dynamicBodyCount(); ++i) {
            ThemeBody3DTransform bt;
            w.getBodyTransform(i, bt);
            if (!finiteTransform(bt)) ++nf;
        }
        suite.check("NaN inputs do not corrupt state", nf == 0 && std::isfinite(w.appliedGravity().x));
    }

    // ------------------------------------------------------------------
    // 3. Quality tier controller
    // ------------------------------------------------------------------
    {
        ThemeQualityController q;
        suite.check("controller starts at Tier0_High 120Hz", q.tier() == QualityTier::Tier0_High && q.targetHz() == 120.0);

        int seq = 0;
        auto run = [&](double ms, ThermalState th, int frames, bool battery = false) {
            for (int f = 0; f < frames; ++f) { q.update(ms, th, kDt, battery); ++seq; }
        };
        run(4.0, ThermalState::Nominal, 120);
        suite.check("light load stays Tier0", q.tier() == QualityTier::Tier0_High);

        run(12.0, ThermalState::Nominal, 60);
        suite.check("sustained high frame time downgrades Tier0 -> Tier1", q.tier() == QualityTier::Tier1_Standard,
                    std::string(qualityTierName(q.tier())));
        suite.check("Tier1 exposes 60Hz, reduced substeps/iterations",
                    q.targetHz() == 60.0 && q.substeps() < 6 && q.solverIterations() < 3 && q.bodyCap() > 0,
                    "hz=" + fmtDouble(q.targetHz(), 0) + " sub=" + std::to_string(q.substeps()) +
                        " it=" + std::to_string(q.solverIterations()) + " cap=" + std::to_string(q.bodyCap()));
        run(12.0, ThermalState::Nominal, 300);
        suite.check("Tier1 holds when 12 ms fits the 60Hz budget", q.tier() == QualityTier::Tier1_Standard);

        run(24.0, ThermalState::Nominal, 60);
        suite.check("sustained higher frame time downgrades Tier1 -> Tier2", q.tier() == QualityTier::Tier2_Fallback,
                    std::string(qualityTierName(q.tier())));
        suite.check("Tier2 exposes 30Hz simplified physics", q.targetHz() == 30.0 && q.substeps() <= 2 && !q.useVatFallback());

        // Recovery
        run(3.0, ThermalState::Nominal, 60);
        const bool stillLow = q.tier() == QualityTier::Tier2_Fallback;
        run(3.0, ThermalState::Nominal, 600);
        suite.check("recovery waits for sustained low load (no instant jump)", stillLow);
        suite.check("recovers Tier2 -> Tier0 once load drops", q.tier() == QualityTier::Tier0_High,
                    std::string(qualityTierName(q.tier())));
    }

    // Hysteresis: oscillating around the Tier0 downgrade boundary must not flap.
    {
        ThemeQualityController q;
        for (int f = 0; f < 60; ++f) q.update(4.0, ThermalState::Nominal, kDt);
        // Boundary for Tier0: 0.9 * 1000/120 = 7.5 ms. Oscillate 6.8 .. 8.2 ms.
        for (int f = 0; f < 1200; ++f) {
            const double ms = (f % 2 == 0) ? 6.8 : 8.2;
            q.update(ms, ThermalState::Nominal, kDt);
        }
        const int changesA = q.tierChangeCount();
        suite.check("hysteresis: oscillation around Tier0 boundary causes at most one change", changesA <= 1,
                    "changes=" + std::to_string(changesA) + " tier=" + qualityTierName(q.tier()));

        // Around the upgrade boundary of Tier1 (0.55 * 1000/120 = 4.58 ms): oscillate 4.2..5.0
        ThemeQualityController q2;
        for (int f = 0; f < 40; ++f) q2.update(12.0, ThermalState::Nominal, kDt);
        const bool atT1 = q2.tier() == QualityTier::Tier1_Standard;
        const int base = q2.tierChangeCount();
        for (int f = 0; f < 1200; ++f) q2.update((f % 2 == 0) ? 4.2 : 5.0, ThermalState::Nominal, kDt);
        suite.check("hysteresis: oscillation around Tier1 upgrade boundary changes tier at most once (no flapping)",
                    atT1 && q2.tierChangeCount() - base <= 1,
                    "changes=" + std::to_string(q2.tierChangeCount() - base) + " tier=" + qualityTierName(q2.tier()));

        // Short spikes shorter than downgradeFrames must not downgrade.
        ThemeQualityController q3;
        for (int f = 0; f < 60; ++f) q3.update(4.0, ThermalState::Nominal, kDt);
        for (int f = 0; f < 600; ++f) {
            const double ms = (f % 30 == 0) ? 20.0 : 4.0;
            q3.update(ms, ThermalState::Nominal, kDt);
        }
        suite.check("isolated frame spikes do not downgrade", q3.tier() == QualityTier::Tier0_High && q3.tierChangeCount() == 0,
                    "changes=" + std::to_string(q3.tierChangeCount()));
    }

    // Thermal hints.
    {
        ThemeQualityController q;
        for (int f = 0; f < 30; ++f) q.update(3.0, ThermalState::Nominal, kDt);
        q.update(3.0, ThermalState::Serious, kDt);
        suite.check("Serious thermal state downgrades to Tier1", q.tier() == QualityTier::Tier1_Standard);
        for (int f = 0; f < 600; ++f) q.update(3.0, ThermalState::Serious, kDt);
        suite.check("Serious thermal holds Tier1 despite low load", q.tier() == QualityTier::Tier1_Standard);
        q.update(3.0, ThermalState::Critical, kDt);
        suite.check("Critical thermal state downgrades to Tier2", q.tier() == QualityTier::Tier2_Fallback);
        q.setVatAvailable(true);
        suite.check("Tier2 reports VAT fallback when a clip is available", q.useVatFallback());

        int changes = 0;
        QualityTier prev = q.tier();
        for (int f = 0; f < 600; ++f) {
            // Thermal flapping between Serious and Critical.
            q.update(3.0, (f / 5) % 2 ? ThermalState::Serious : ThermalState::Critical, kDt);
            if (q.tier() != prev) ++changes;
            prev = q.tier();
        }
        suite.check("thermal flapping does not oscillate rapidly", changes <= 1, "changes=" + std::to_string(changes));

        for (int f = 0; f < 900; ++f) q.update(3.0, ThermalState::Nominal, kDt);
        suite.check("recovers to Tier0 after thermal state returns to Nominal", q.tier() == QualityTier::Tier0_High,
                    std::string(qualityTierName(q.tier())));

        ThemeQualityController qb;
        qb.update(3.0, ThermalState::Nominal, kDt, true);
        suite.check("low battery hint downgrades to Tier1", qb.tier() == QualityTier::Tier1_Standard);
    }

    // Apply tiers to the world + VAT playback.
    {
        ThemeRigid3DWorld w;
        w.reserve(32);
        populateScene(w, 20);
        ThemeQualityController q;
        q.setVatAvailable(true);

        // Record a VAT clip from a short real-time run.
        ThemeVatClip3D clip;
        clip.bodyCount = w.dynamicBodyCount();
        clip.frameCount = 30;
        clip.fps = 30.0;
        for (int f = 0; f < clip.frameCount; ++f) {
            w.setTiltInput(8.0 * std::sin(f * 0.3), -8.0, 2.0);
            w.step(1.0 / 30.0);
            for (int i = 0; i < clip.bodyCount; ++i) {
                ThemeBody3DTransform t;
                w.getBodyTransform(i, t);
                clip.positions.push_back(t.pos);
                clip.rotations.push_back(t.rot);
            }
        }
        suite.check("VAT clip accepted", w.setVatClip(clip) && w.hasVatClip());

        for (int f = 0; f < 150; ++f) q.update(30.0, ThermalState::Nominal, kDt);
        q.apply(w);
        suite.check("Tier2 applies simplified solver + VAT playback",
                    q.tier() == QualityTier::Tier2_Fallback && w.vatPlayback() && w.substeps() == q.substeps(),
                    std::string(qualityTierName(q.tier())));
        int bad = 0;
        for (int f = 0; f < 120; ++f) {
            w.step(kDt);
            const auto st = w.computeStats();
            bad += st.outOfBoundsCount + st.nonFiniteCount;
        }
        suite.check("VAT playback stays in bounds and finite", bad == 0 && w.computeStats().vatPlayback);

        for (int f = 0; f < 900; ++f) q.update(2.0, ThermalState::Nominal, kDt);
        q.apply(w);
        suite.check("recovery disables VAT playback and restores Tier0 solver",
                    q.tier() == QualityTier::Tier0_High && !w.vatPlayback() && w.substeps() == 6 && w.activeBodyCap() == 0);
    }

    // ------------------------------------------------------------------
    // 4. Zero heap allocations during step() and tier evaluation
    // ------------------------------------------------------------------
#if !defined(__SANITIZE_ADDRESS__)
    {
        ThemeRigid3DWorld w;
        w.reserve(32);
        populateScene(w, 20);
        ThemeQualityController q;
        for (int f = 0; f < 30; ++f) { w.setTiltInput(3.0, -9.0, 1.0); w.step(kDt); q.update(5.0, ThermalState::Nominal, kDt); }
        ThemeBody3DTransform t0;
        w.getBodyTransform(0, t0);
        w.beginDragRay(t0.pos + Vec3{0, 0, 5}, Vec3{0, 0, -1});

        g_allocCount.store(0);
        g_trackAllocs.store(true);
        for (int f = 0; f < 600; ++f) {
            w.setTiltInput(6.0 * std::sin(f * 0.05), -8.0, 2.0 * std::cos(f * 0.03));
            if (f % 100 == 50) w.feedShakeAccel(0.0, 20.0, 0.0);
            w.moveDragRay(Vec3{0.5 * std::sin(f * 0.1), 0.5 * std::cos(f * 0.1), 5.0}, Vec3{0, 0, -1});
            q.update(f < 300 ? 14.0 : 3.0, ThermalState::Nominal, kDt);
            q.apply(w);
            w.step(kDt);
            ThemeBody3DTransform tmp;
            w.getBodyTransform(f % 20, tmp);
        }
        w.endDrag();
        g_trackAllocs.store(false);
        const size_t allocs = g_allocCount.load();
        suite.check("zero heap allocations during step() + tier evaluation after setup", allocs == 0,
                    "allocs=" + std::to_string(allocs));
    }
#else
    std::cout << "  [SKIP] allocation counting disabled under ASan\n";
#endif

    // ------------------------------------------------------------------
    // 5. PC timing (NOT phone performance)
    // ------------------------------------------------------------------
    {
        ThemeRigid3DWorld w;
        w.reserve(32);
        populateScene(w, 16);
        // Warm up (awake phase).
        for (int f = 0; f < 20; ++f) w.step(kDt);
        const int frames = 600;
        double worst = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < frames; ++f) {
            w.setTiltInput(7.0 * std::sin(f * 0.04), -7.0 * std::cos(f * 0.03), 3.0 * std::sin(f * 0.07));
            if (f % 90 == 0) w.feedShakeAccel(0.0, 20.0, 0.0);
            const auto a = std::chrono::steady_clock::now();
            w.step(kDt);
            const auto b = std::chrono::steady_clock::now();
            worst = std::max(worst, std::chrono::duration<double, std::micro>(b - a).count());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double avgUs = std::chrono::duration<double, std::micro>(t1 - t0).count() / frames;
        std::printf("  [TIMING][PC Linux x86_64 GCC -O2, NOT phone] 16-body mixed 3D box scene, Tier0 (6 substeps x 3 iters):"
                    " avg %.1f us/step, max %.1f us/step\n", avgUs, worst);

        // Tier2 simplified settings on the same scene.
        w.wakeAll();
        w.setSolverQuality(2, 1);
        const auto t2 = std::chrono::steady_clock::now();
        for (int f = 0; f < frames; ++f) {
            w.setTiltInput(7.0 * std::sin(f * 0.04), -7.0 * std::cos(f * 0.03), 3.0 * std::sin(f * 0.07));
            if (f % 90 == 0) w.feedShakeAccel(0.0, 20.0, 0.0);
            w.step(1.0 / 30.0);
        }
        const auto t3 = std::chrono::steady_clock::now();
        const double avg2 = std::chrono::duration<double, std::micro>(t3 - t2).count() / frames;
        std::printf("  [TIMING][PC Linux x86_64 GCC -O2, NOT phone] same scene, Tier2 simplified (2 substeps x 1 iter):"
                    " avg %.1f us/step\n", avg2);
        suite.check("PC timing run completed", avgUs > 0.0);
    }

    std::cout << "theme_3d: " << suite.passedCount() << "/" << suite.totalCount() << " passed\n";
    return suite.allPassed() ? 0 : 1;
}
