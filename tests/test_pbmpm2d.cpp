// Tests for the 2D unified multi-material PB-MPM solver (EA SEED SIGGRAPH 2024 port).

#include "mphys/pbmpm2d.hpp"
#include "mphys/test_framework.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

namespace {
std::atomic<bool> gTrack{false};
std::atomic<long long> gAllocs{0};
} // namespace

#if !defined(__SANITIZE_ADDRESS__)
namespace {
void note() { if (gTrack.load(std::memory_order_relaxed)) gAllocs.fetch_add(1, std::memory_order_relaxed); }
void* countedAlloc(std::size_t n) { note(); return std::malloc(n ? n : 1); }
void (*volatile gFree)(void*) = &std::free;
} // namespace
void* operator new(std::size_t n) { void* p = countedAlloc(n); if (!p) throw std::bad_alloc(); return p; }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    note();
    void* p = nullptr;
    const std::size_t al = std::max(static_cast<std::size_t>(a), sizeof(void*));
    if (posix_memalign(&p, al, n ? n : 1) != 0) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { gFree(p); }
void operator delete[](void* p) noexcept { gFree(p); }
void operator delete(void* p, std::size_t) noexcept { gFree(p); }
void operator delete[](void* p, std::size_t) noexcept { gFree(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { gFree(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { gFree(p); }
void operator delete(void* p, std::align_val_t) noexcept { gFree(p); }
void operator delete[](void* p, std::align_val_t) noexcept { gFree(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { gFree(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { gFree(p); }
#endif

using namespace mphys;

namespace {

constexpr float kDt = 1.0f / 60.0f;

struct Bounds {
    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
    float w() const { return x1 - x0; }
    float h() const { return y1 - y0; }
};

Bounds boundsOf(const PbMpm2D& s, PbMpmMaterial m, int begin = 0, int end = -1) {
    Bounds b;
    if (end < 0) end = s.particleCount();
    for (int i = begin; i < end; ++i) {
        if (s.material(i) != m) continue;
        b.x0 = std::min(b.x0, s.positionX(i));
        b.y0 = std::min(b.y0, s.positionY(i));
        b.x1 = std::max(b.x1, s.positionX(i));
        b.y1 = std::max(b.y1, s.positionY(i));
    }
    return b;
}

void centroid(const PbMpm2D& s, PbMpmMaterial m, float& cx, float& cy, int& n) {
    double sx = 0, sy = 0;
    n = 0;
    for (int i = 0; i < s.particleCount(); ++i) {
        if (s.material(i) != m) continue;
        sx += s.positionX(i);
        sy += s.positionY(i);
        ++n;
    }
    cx = n ? static_cast<float>(sx / n) : 0.0f;
    cy = n ? static_cast<float>(sy / n) : 0.0f;
}

// ---------------------------------------------------------------- mixed scene
void testMixed(TestSuite& t, int iterations) {
    PbMpm2DParams p;
    p.gridX = 64;
    p.gridY = 64;
    p.iterations = iterations;
    p.substeps = iterations >= 4 ? 2 : 3;
    p.maxParticles = 8192;
    PbMpm2D s;
    s.initialize(p);
    s.addBlock(6, 6, 26, 30, PbMpmMaterial::Liquid);
    s.addBlock(30, 36, 42, 48, PbMpmMaterial::Elastic);
    s.addBlock(44, 36, 56, 48, PbMpmMaterial::Visco);
    s.addBlock(30, 14, 46, 34, PbMpmMaterial::Sand);
    PbMpmCollider2D circle;
    circle.shape = PbMpmShape::Circle;
    circle.cx = 40;
    circle.cy = 8;
    circle.radius = 3;
    s.addCollider(circle);

    int nanFrames = 0, escaped = 0, insideSolid = 0;
    float maxKE = 0, peakEarlyKE = 0;
    float keEnd = 0;
    for (int f = 0; f < 240; ++f) {
        // Alternate lateral gravity to keep the mixture shearing / sloshing for the first half.
        if (f < 120) s.setGravity((f / 30) % 2 == 0 ? 0.6f : -0.6f, -1.0f);
        else s.setGravity(0.0f, -1.0f);
        s.step(kDt);
        const PbMpm2DStats st = s.stats(kDt);
        if (st.finiteFailures) ++nanFrames;
        escaped += st.escaped;
        maxKE = std::max(maxKE, st.kineticEnergy);
        if (f < 120) peakEarlyKE = std::max(peakEarlyKE, st.kineticEnergy);
        keEnd = st.kineticEnergy;
        for (int i = 0; i < s.particleCount(); ++i) {
            const float ddx = s.positionX(i) - circle.cx, ddy = s.positionY(i) - circle.cy;
            if (ddx * ddx + ddy * ddy < (circle.radius - 0.05f) * (circle.radius - 0.05f)) ++insideSolid;
        }
    }
    bool counts[4] = {false, false, false, false};
    for (int i = 0; i < s.particleCount(); ++i) counts[static_cast<int>(s.material(i))] = true;
    char buf[256];
    std::snprintf(buf, sizeof buf, "iters=%d particles=%d nanFrames=%d escaped=%d insideSolid=%d maxKE=%.1f endKE=%.3f",
                  iterations, s.particleCount(), nanFrames, escaped, insideSolid, maxKE, keEnd);
    std::printf("MIXED %s\n", buf);
    t.check("mixed 4-material scene at dt=1/60: finite, bounded, contained (iters=" + std::to_string(iterations) + ")",
            counts[0] && counts[1] && counts[2] && counts[3] && nanFrames == 0 && escaped == 0 && insideSolid == 0 &&
                std::isfinite(maxKE) && maxKE < 1e7f && keEnd < 0.05f * std::max(peakEarlyKE, 1.0f),
            buf);
}

// ---------------------------------------------------------------- fluid volume
struct FluidDrift {
    float lateMean = 0;     // average of mean density over the last 120 frames
    float earlyLate = 0;    // average over frames [120,240)
    float worst = 0;        // worst instantaneous |mean rho - 1| after frame 30
    float endMean = 0;
};

FluidDrift fluidDrift(bool remix) {
    PbMpm2DParams p;
    p.iterations = 4;
    p.substeps = 4;
    p.useGridVolumeForLiquid = remix;
    p.maxParticles = 8192;
    PbMpm2D s;
    s.initialize(p);
    s.addBlock(6, 6, 30, 34, PbMpmMaterial::Liquid);
    FluidDrift r;
    double late = 0, early = 0;
    int nLate = 0, nEarly = 0;
    for (int f = 0; f < 600; ++f) {
        const int phase = (f / 40) % 4;
        const float gx = phase == 0 ? 1.0f : (phase == 2 ? -1.0f : 0.0f);
        s.setGravity(gx, -1.0f);
        s.step(kDt);
        const PbMpm2DStats st = s.stats(kDt);
        if (f > 30) r.worst = std::max(r.worst, std::fabs(st.meanLiquidDensity - 1.0f));
        if (f >= 120 && f < 240) { early += st.meanLiquidDensity; ++nEarly; }
        if (f >= 480) { late += st.meanLiquidDensity; ++nLate; }
        r.endMean = st.meanLiquidDensity;
    }
    r.lateMean = static_cast<float>(late / nLate);
    r.earlyLate = static_cast<float>(early / nEarly);
    return r;
}

void testFluidVolume(TestSuite& t) {
    const FluidDrift on = fluidDrift(true);
    const FluidDrift off = fluidDrift(false);
    char buf[300];
    std::snprintf(buf, sizeof buf,
                  "remix on: last-120-frame avg mean rho=%.4f (drift %.2f%%), frames120-240 avg=%.4f, worst instantaneous |rho-1|=%.4f | "
                  "remix off: last-120 avg=%.4f, worst=%.4f",
                  on.lateMean, 100.0f * std::fabs(on.lateMean - 1.0f), on.earlyLate, on.worst, off.lateMean, off.worst);
    std::printf("FLUID %s\n", buf);
    t.check("fluid under prolonged shear: long-term mean density drift < 5% with grid volume remix",
            std::fabs(on.lateMean - 1.0f) < 0.05f && std::fabs(on.lateMean - on.earlyLate) < 0.05f, buf);
}

// ---------------------------------------------------------------- jelly vs slime
struct ShapeResult {
    float w0, h0, wEnd, hEnd, wAfter, hAfter;
    float meanJ, minJ;
};

ShapeResult pressShape(PbMpmMaterial m, float plasticity) {
    PbMpm2DParams p;
    p.iterations = 4;
    p.substeps = 4;
    p.plasticity = plasticity;
    p.maxParticles = 4096;
    PbMpm2D s;
    s.initialize(p);
    s.addBlock(24, 4, 40, 20, m);
    for (int f = 0; f < 90; ++f) s.step(kDt);
    const Bounds b0 = boundsOf(s, m);
    // Press down with a kinematic box from above... use a moving collider.
    PbMpmCollider2D box;
    box.shape = PbMpmShape::Box;
    box.hx = 20.0f;
    box.hy = 2.0f;
    box.cx = 32.0f;
    const int ci = [&] { box.cy = 40.0f; return s.addCollider(box); }();
    (void)ci;
    // Colliders are static in this API; emulate a press by strong downward gravity instead.
    s.clearColliders();
    s.setGravity(0.0f, -12.0f);
    for (int f = 0; f < 60; ++f) s.step(kDt);
    const Bounds bp = boundsOf(s, m);
    s.setGravity(0.0f, -1.0f);
    for (int f = 0; f < 240; ++f) s.step(kDt);
    const Bounds be = boundsOf(s, m);
    double sumJ = 0;
    float minJ = 1e30f;
    int n = 0;
    for (int i = 0; i < s.particleCount(); ++i) {
        const float J = s.volumeRatio(i);
        sumJ += J;
        minJ = std::min(minJ, J);
        ++n;
    }
    ShapeResult r;
    r.w0 = b0.w(); r.h0 = b0.h();
    r.wAfter = bp.w(); r.hAfter = bp.h();
    r.wEnd = be.w(); r.hEnd = be.h();
    r.meanJ = n ? static_cast<float>(sumJ / n) : 0.0f;
    r.minJ = minJ;
    return r;
}

void testPlasticity(TestSuite& t) {
    const ShapeResult jelly = pressShape(PbMpmMaterial::Elastic, 0.9f);
    const ShapeResult slime = pressShape(PbMpmMaterial::Visco, 0.9f);
    char bj[256], bs[256];
    std::snprintf(bj, sizeof bj, "jelly rest %.2fx%.2f pressed %.2fx%.2f end %.2fx%.2f meanJ=%.4f minJ=%.4f", jelly.w0,
                  jelly.h0, jelly.wAfter, jelly.hAfter, jelly.wEnd, jelly.hEnd, jelly.meanJ, jelly.minJ);
    std::snprintf(bs, sizeof bs, "slime rest %.2fx%.2f pressed %.2fx%.2f end %.2fx%.2f meanJ=%.4f minJ=%.4f", slime.w0,
                  slime.h0, slime.wAfter, slime.hAfter, slime.wEnd, slime.hEnd, slime.meanJ, slime.minJ);
    std::printf("PLASTIC %s\nPLASTIC %s\n", bj, bs);
    const float jellyErr = std::fabs(jelly.hEnd / jelly.h0 - 1.0f) + std::fabs(jelly.wEnd / jelly.w0 - 1.0f);
    const float slimeChange = (slime.wEnd / slime.w0 - 1.0f) + (1.0f - slime.hEnd / slime.h0);
    t.check("jelly recovers its rest shape after strong compression", jellyErr < 0.15f, bj);
    t.check("slime keeps a permanent plastic deformation", slimeChange > 0.15f && slimeChange > 2.0f * jellyErr, bs);
    t.check("slime preserves area (mean J within 5% of 1)", std::fabs(slime.meanJ - 1.0f) < 0.05f, bs);
}

// ---------------------------------------------------------------- sand
struct PileResult {
    float angleDeg = 0;
    float height = 0;
    float halfWidth = 0;
    float maxLogJp = 0;
    float minLogJp = 0;
    int escaped = 0;
    int nan = 0;
    float endKE = 0;
};

PileResult dropPile(PbMpmMaterial m) {
    PbMpm2DParams p;
    p.gridX = 96;
    p.gridY = 64;
    p.iterations = 4;
    p.substeps = 2;
    p.maxParticles = 8192;
    p.frictionAngleDeg = 35.0f;
    PbMpm2D s;
    s.initialize(p);
    s.addBlock(42, 4, 54, 36, m);  // tall column standing on the floor
    PileResult r;
    for (int f = 0; f < 600; ++f) {
        s.step(kDt);
        const PbMpm2DStats st = s.stats(kDt);
        r.escaped += st.escaped;
        if (st.finiteFailures) ++r.nan;
        r.endKE = st.kineticEnergy;
    }
    // Column-height profile.
    const float floor = p.guardianSize;
    std::vector<float> top(static_cast<std::size_t>(p.gridX) + 1, floor);
    float cx = 0;
    for (int i = 0; i < s.particleCount(); ++i) cx += s.positionX(i);
    cx /= static_cast<float>(s.particleCount());
    for (int i = 0; i < s.particleCount(); ++i) {
        const int c = static_cast<int>(std::floor(s.positionX(i)));
        if (c < 0 || c >= static_cast<int>(top.size())) continue;
        top[static_cast<std::size_t>(c)] = std::max(top[static_cast<std::size_t>(c)], s.positionY(i));
        r.maxLogJp = std::max(r.maxLogJp, s.logJp(i));
        r.minLogJp = std::min(r.minLogJp, s.logJp(i));
    }
    const int cc = static_cast<int>(std::floor(cx));
    float peak = floor;
    for (int c = cc - 2; c <= cc + 2; ++c) peak = std::max(peak, top[static_cast<std::size_t>(c)]);
    r.height = peak - floor;
    int left = cc, right = cc;
    while (left > 0 && top[static_cast<std::size_t>(left)] > floor + 0.75f) --left;
    while (right < p.gridX && top[static_cast<std::size_t>(right)] > floor + 0.75f) ++right;
    r.halfWidth = 0.5f * static_cast<float>(right - left);
    // Slope from peak to toe on both sides via linear fit of the profile between 20% and 80% of height.
    double sumAng = 0;
    int nAng = 0;
    for (int dir = -1; dir <= 1; dir += 2) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int n = 0;
        for (int c = cc; c >= 0 && c <= p.gridX; c += dir) {
            const float h = top[static_cast<std::size_t>(c)] - floor;
            if (h < 0.2f * r.height) break;
            if (h <= 0.85f * r.height) {
                const double x = c + 0.5, y = h;
                sx += x; sy += y; sxx += x * x; sxy += x * y;
                ++n;
            }
        }
        if (n >= 2) {
            const double slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
            sumAng += std::atan(std::fabs(slope)) * 180.0 / 3.14159265358979;
            ++nAng;
        }
    }
    r.angleDeg = nAng ? static_cast<float>(sumAng / nAng) : 0.0f;
    return r;
}

void testSand(TestSuite& t) {
    const PileResult sand = dropPile(PbMpmMaterial::Sand);
    const PileResult fluid = dropPile(PbMpmMaterial::Liquid);
    char buf[300];
    std::snprintf(buf, sizeof buf,
                  "sand angle=%.1f deg height=%.2f halfWidth=%.2f logJp[%.3f, %.3f] endKE=%.3f | fluid angle=%.1f deg height=%.2f halfWidth=%.2f",
                  sand.angleDeg, sand.height, sand.halfWidth, sand.minLogJp, sand.maxLogJp, sand.endKE, fluid.angleDeg,
                  fluid.height, fluid.halfWidth);
    std::printf("SAND %s\n", buf);
    t.check("sand column settles into a pile with a nonzero angle of repose",
            sand.nan == 0 && sand.escaped == 0 && sand.angleDeg > 8.0f && sand.angleDeg < 60.0f &&
                sand.height > 1.3f * fluid.height,
            buf);
    t.check("sand logJp stays finite and non-negative", std::isfinite(sand.maxLogJp) && sand.minLogJp >= 0.0f, buf);
}

// ---------------------------------------------------------------- pointer + collision
void testPointerAndCollision(TestSuite& t) {
    PbMpm2DParams p;
    p.iterations = 4;
    p.substeps = 4;
    p.maxParticles = 8192;
    p.maxColliders = 8;
    PbMpm2D s;
    s.initialize(p);
    s.addBlock(26, 26, 38, 38, PbMpmMaterial::Elastic);
    s.setGravity(0, 0);
    for (int f = 0; f < 10; ++f) s.step(kDt);
    float cx0, cy0, cx1, cy1;
    int n;
    centroid(s, PbMpmMaterial::Elastic, cx0, cy0, n);

    // Grab: drag to the right at constant speed, starting from the middle of the domain.
    centroid(s, PbMpmMaterial::Elastic, cx0, cy0, n);
    float gx = cx0, gy = cy0;
    float maxStep = 0;
    float prevCx = cx0;
    maxStep = 0;
    prevCx = cx0;
    for (int f = 0; f < 40; ++f) {
        s.setPointerTool(PbMpmPointerTool::Grab, gx, gy, 12.0f, 0.0f, 8.0f, 1.0f);
        gx += 12.0f * kDt;
        s.step(kDt);
        centroid(s, PbMpmMaterial::Elastic, cx1, cy1, n);
        maxStep = std::max(maxStep, std::fabs(cx1 - prevCx));
        prevCx = cx1;
    }
    s.clearPointerTool();
    const float grabDx = cx1 - cx0;
    char bg[200];
    std::snprintf(bg, sizeof bg, "grab centroid dx=%.3f (pointer moved %.3f) max per-frame shift=%.3f", grabDx,
                  12.0f * kDt * 40, maxStep);
    std::printf("POINTER %s\n", bg);
    t.check("grab tool drags targeted particles along with the pointer", grabDx > 3.0f && maxStep < 2.0f, bg);

    // Push from the left side of the blob (gentle, stays away from the right wall).
    centroid(s, PbMpmMaterial::Elastic, cx0, cy0, n);
    maxStep = 0;
    prevCx = cx0;
    for (int f = 0; f < 30; ++f) {
        s.setPointerTool(PbMpmPointerTool::Push, cx0 - 8.0f, cy0, 0, 0, 10.0f, 0.05f);
        s.step(kDt);
        centroid(s, PbMpmMaterial::Elastic, cx1, cy1, n);
        maxStep = std::max(maxStep, std::fabs(cx1 - prevCx));
        prevCx = cx1;
    }
    s.clearPointerTool();
    const float pushDx = cx1 - cx0;
    char bp[200];
    std::snprintf(bp, sizeof bp, "push centroid dx=%.3f max per-frame shift=%.3f", pushDx, maxStep);
    std::printf("POINTER %s\n", bp);
    t.check("push tool moves targeted particles away from the pointer smoothly", pushDx > 0.5f && maxStep < 2.0f, bp);

    // Obstacles: circle, rotated box, capsule. Drive particles into them with gravity + push.
    PbMpm2D o;
    p.gridX = 64;
    o.initialize(p);
    PbMpmCollider2D c;
    c.shape = PbMpmShape::Circle;
    c.cx = 20; c.cy = 20; c.radius = 4;
    o.addCollider(c);
    PbMpmCollider2D b;
    b.shape = PbMpmShape::Box;
    b.cx = 42; b.cy = 20; b.hx = 5; b.hy = 2; b.rotation = 0.5f;
    o.addCollider(b);
    PbMpmCollider2D cap;
    cap.shape = PbMpmShape::Capsule;
    cap.ax = 26; cap.ay = 10; cap.bx = 38; cap.by = 12; cap.radius = 1.5f;
    o.addCollider(cap);
    o.addBlock(8, 30, 56, 56, PbMpmMaterial::Liquid);
    o.addBlock(20, 40, 30, 50, PbMpmMaterial::Sand);
    int inside = 0, escaped = 0, nan = 0;
    auto depthInside = [&](const PbMpmCollider2D& s, float x, float y) {
        if (s.shape == PbMpmShape::Circle) {
            const float d = std::sqrt((x - s.cx) * (x - s.cx) + (y - s.cy) * (y - s.cy));
            return s.radius - d;
        }
        if (s.shape == PbMpmShape::Capsule) {
            const float ex = s.bx - s.ax, ey = s.by - s.ay;
            float tt = ((x - s.ax) * ex + (y - s.ay) * ey) / (ex * ex + ey * ey);
            tt = std::max(0.0f, std::min(1.0f, tt));
            const float qx = s.ax + tt * ex, qy = s.ay + tt * ey;
            return s.radius - std::sqrt((x - qx) * (x - qx) + (y - qy) * (y - qy));
        }
        const float ct = std::cos(s.rotation), st = std::sin(s.rotation);
        const float ox = x - s.cx, oy = y - s.cy;
        const float rx = ct * ox + st * oy, ry = -st * ox + ct * oy;
        return std::min(s.hx - std::fabs(rx), s.hy - std::fabs(ry));
    };
    float worstDepth = 0;
    for (int f = 0; f < 300; ++f) {
        o.setGravity(f < 150 ? 0.3f : -0.3f, -1.0f);
        if (f % 60 < 20) o.setPointerTool(PbMpmPointerTool::Push, 32, 58, 0, 0, 30, 0.2f);
        else o.clearPointerTool();
        o.step(kDt);
        const PbMpm2DStats st = o.stats(kDt);
        escaped += st.escaped;
        if (st.finiteFailures) ++nan;
        for (int i = 0; i < o.particleCount(); ++i) {
            for (const PbMpmCollider2D* s : {&c, &b, &cap}) {
                const float d = depthInside(*s, o.positionX(i), o.positionY(i));
                worstDepth = std::max(worstDepth, d);
                if (d > 0.1f) ++inside;
            }
        }
    }
    char bo[200];
    std::snprintf(bo, sizeof bo, "particles=%d inside=%d worstDepth=%.4f escaped=%d nanFrames=%d", o.particleCount(),
                  inside, worstDepth, escaped, nan);
    std::printf("COLLIDE %s\n", bo);
    t.check("dual-layer collision: no particle ends inside circle/box/capsule or leaves the domain",
            inside == 0 && escaped == 0 && nan == 0, bo);
}

// ---------------------------------------------------------------- allocs + timing
void testAllocAndTiming(TestSuite& t) {
    PbMpm2DParams p;
    p.iterations = 4;
    p.substeps = 4;
    p.maxParticles = 8192;
    PbMpm2D s;
    s.initialize(p);
    s.addBlock(6, 6, 26, 30, PbMpmMaterial::Liquid);
    s.addBlock(30, 36, 42, 48, PbMpmMaterial::Elastic);
    s.addBlock(44, 36, 56, 48, PbMpmMaterial::Visco);
    s.addBlock(30, 14, 46, 34, PbMpmMaterial::Sand);
    for (int f = 0; f < 30; ++f) s.step(kDt); // warm-up
    const int n = s.particleCount();
    gAllocs.store(0);
    gTrack.store(true);
    for (int f = 0; f < 120; ++f) s.step(kDt);
    gTrack.store(false);
    const long long allocs = gAllocs.load();
#if !defined(__SANITIZE_ADDRESS__)
    t.check("steady-state stepping performs zero heap allocations", allocs == 0,
            "allocs=" + std::to_string(allocs) + " over 120 frames");
#else
    t.check("steady-state allocation check skipped under ASan (allocator replaced)", true, "");
#endif
    std::vector<double> ms;
    for (int f = 0; f < 200; ++f) {
        const auto t0 = std::chrono::steady_clock::now();
        s.step(kDt);
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    double mean = 0;
    for (double v : ms) mean += v;
    mean /= static_cast<double>(ms.size());
    std::printf("BENCH PC x86_64 GCC Release: particles=%d grid=64x64 iterations=%d substeps=%d dt=1/60 "
                "P50=%.3f ms P95=%.3f ms mean=%.3f ms/frame allocs=%lld mem=%zu B\n",
                n, p.iterations, p.substeps, ms[ms.size() / 2], ms[ms.size() * 95 / 100], mean, allocs, s.reservedBytes());
    t.check("timing run stays finite", s.stats(kDt).finiteFailures == 0, "");
}

} // namespace

int main() {
    TestSuite suite("pbmpm2d");
    testMixed(suite, 2);
    testMixed(suite, 4);
    testFluidVolume(suite);
    testPlasticity(suite);
    testSand(suite);
    testPointerAndCollision(suite);
    testAllocAndTiming(suite);
    std::cout << "pbmpm2d: " << suite.passedCount() << "/" << suite.totalCount() << "\n";
    return suite.allPassed() ? 0 : 1;
}
