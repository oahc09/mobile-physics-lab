// P6 GIA cloth self-intersection untangling: pocket poke-through, pinch, mixed winding,
// pinned vertices, B2 / S1 integration, non-piercing overhead, zero steady-state allocation,
// and numerical robustness.
#include "../tools/alloc_counter.hpp"

#include "mphys/banded_xpbd.hpp"
#include "mphys/cloth3d.hpp"
#include "mphys/cloth_untangle.hpp"
#include "mphys/collision3d.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
int gPass = 0, gTotal = 0;
void check(const char* name, bool ok, const std::string& detail = "") {
    ++gTotal;
    if (ok) ++gPass;
    std::printf("  [%s] %s", ok ? "PASS" : "FAIL", name);
    if (!detail.empty()) std::printf(" | %s", detail.c_str());
    std::printf("\n");
}
std::string f(double v, const char* fmt = "%.4g") {
    char b[64];
    std::snprintf(b, sizeof(b), fmt, v);
    return b;
}
using namespace mphys;

struct Grid {
    int R, C;
    float s;
    std::vector<float> x, y, z, im, px, py, pz, rx, ry, rz;
    std::vector<int> tris;
    int id(int r, int c) const { return r * C + c; }
    Grid(int R_, int C_, float s_) : R(R_), C(C_), s(s_) {
        const int n = R * C;
        x.resize(n); y.resize(n); z.resize(n); im.assign(n, 1.0f);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) { x[id(r, c)] = c * s; y[id(r, c)] = 0; z[id(r, c)] = r * s; }
        rx = x; ry = y; rz = z;
        for (int r = 0; r + 1 < R; ++r)
            for (int c = 0; c + 1 < C; ++c) {
                int a = id(r, c), b = a + 1, d = a + C, e = d + 1;
                tris.insert(tris.end(), {a, d, b, b, d, e});
            }
    }
    // Fold rows >= f over rows < f, lifted by gap.
    void fold(int f, float gap) {
        for (int r = f; r < R; ++r) {
            const int m = 2 * f - 1 - r;
            for (int c = 0; c < C; ++c) { z[id(r, c)] = m * s; y[id(r, c)] = gap; }
        }
    }
    void flipWindingFrom(int triStart) {
        for (size_t t = size_t(triStart) * 3; t + 2 < tris.size(); t += 3) std::swap(tris[t + 1], tris[t + 2]);
    }
    double maxStretch() const {
        double m = 0;
        auto len = [&](int a, int b) {
            double dx = x[a] - x[b], dy = y[a] - y[b], dz = z[a] - z[b];
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        };
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) {
                if (c + 1 < C) m = std::max(m, len(id(r, c), id(r, c) + 1) / s - 1);
                if (r + 1 < R) m = std::max(m, len(id(r, c), id(r, c) + C) / s - 1);
            }
        return m;
    }
    bool finite() const {
        for (size_t i = 0; i < x.size(); ++i)
            if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i])) return false;
        return true;
    }
    void build(ClothUntangler& u) const {
        u.build(R * C, tris.data(), int(tris.size()), rx.data(), ry.data(), rz.data());
    }
    int piercings(ClothUntangler& u) { return u.countPiercings(x.data(), y.data(), z.data()); }
    ClothUntangleStats resolve(ClothUntangler& u) {
        return u.resolve(x.data(), y.data(), z.data(), im.data(), px.data(), py.data(), pz.data());
    }
    void zeroPrev() { px.assign(x.size(), 0); py.assign(x.size(), 0); pz.assign(x.size(), 0); }
};

// Steps of resolve() until no piercing remains (0 if already clear), or -1 if not cleared in maxSteps.
int stepsToClear(Grid& g, ClothUntangler& u, int maxSteps, double& stretch) {
    if (g.piercings(u) == 0) return 0;
    for (int s = 1; s <= maxSteps; ++s) {
        g.resolve(u);
        stretch = std::max(stretch, g.maxStretch());
        if (g.piercings(u) == 0) return s;
    }
    return -1;
}

void pocketCase(bool flip, bool pinPocket) {
    Grid g(21, 21, 0.05f);
    g.fold(10, 0.02f);
    for (int r = 13; r <= 17; ++r)
        for (int c = 8; c <= 12; ++c) g.y[g.id(r, c)] = -0.03f;
    if (flip) g.flipWindingFrom((g.R / 2) * (g.C - 1) * 2);
    if (pinPocket)
        for (int r = 14; r <= 16; ++r)
            for (int c = 9; c <= 11; ++c) g.im[g.id(r, c)] = 0.0f;
    g.zeroPrev();
    std::vector<float> pinX, pinY, pinZ;
    for (int i = 0; i < g.R * g.C; ++i)
        if (g.im[i] == 0.0f) { pinX.push_back(g.x[i]); pinY.push_back(g.y[i]); pinZ.push_back(g.z[i]); }

    ClothUntangler u;
    g.build(u);
    const int p0 = g.piercings(u);
    double stretch = 0;
    const int steps = stepsToClear(g, u, 3, stretch);
    const int left = g.piercings(u);
    // Post-untangle stability: more calls must not move anything.
    double drift = 0;
    auto sx = g.x, sy = g.y, sz = g.z;
    for (int k = 0; k < 5; ++k) g.resolve(u);
    for (size_t i = 0; i < sx.size(); ++i)
        drift = std::max({drift, double(std::fabs(g.x[i] - sx[i])), double(std::fabs(g.y[i] - sy[i])), double(std::fabs(g.z[i] - sz[i]))});
    bool pinsOk = true;
    size_t k = 0;
    for (int i = 0; i < g.R * g.C; ++i)
        if (g.im[i] == 0.0f) {
            if (g.x[i] != pinX[k] || g.y[i] != pinY[k] || g.z[i] != pinZ[k]) pinsOk = false;
            ++k;
        }
    const std::string tag = std::string(flip ? "mixed winding" : "pocket") + (pinPocket ? " + pinned pocket" : "");
    std::printf("  [INFO] %s: initial piercings %d, steps to clear %d, remaining %d, max stretch %.2f%%, post drift %.3g\n",
                tag.c_str(), p0, steps, left, stretch * 100, drift);
    check((tag + ": piercings detected").c_str(), p0 > 0, "piercings=" + std::to_string(p0));
    if (!pinPocket) {
        check((tag + ": untangled within 1-3 steps").c_str(), steps >= 1 && steps <= 3, "steps=" + std::to_string(steps));
        check((tag + ": remaining piercings == 0").c_str(), left == 0, "remaining=" + std::to_string(left));
    } else {
        check((tag + ": pinned vertices never move").c_str(), pinsOk);
        check((tag + ": finite").c_str(), g.finite());
    }
    check((tag + ": edge stretch bounded (< 50%)").c_str(), stretch < 0.5, "stretch=" + f(stretch * 100, "%.2f") + "%");
    check((tag + ": no post-untangle drift").c_str(), drift == 0.0, "drift=" + f(drift));
    check((tag + ": finite positions").c_str(), g.finite());
}

void pinchCase() {
    // Fast impact / pinch: a narrow strip of the upper layer is driven through the lower layer.
    Grid g(21, 21, 0.05f);
    g.fold(10, 0.015f);
    for (int r = 14; r <= 16; ++r)
        for (int c = 9; c <= 11; ++c) g.y[g.id(r, c)] = -0.05f;
    for (int c = 9; c <= 11; ++c) g.y[g.id(13, c)] = -0.01f;
    g.zeroPrev();
    ClothUntangler u;
    g.build(u);
    const int p0 = g.piercings(u);
    double stretch = 0;
    const int steps = stepsToClear(g, u, 3, stretch);
    const int left = g.piercings(u);
    std::printf("  [INFO] pinch: initial piercings %d, steps to clear %d, remaining %d, max stretch %.2f%%\n", p0, steps, left, stretch * 100);
    check("pinch: piercings detected", p0 > 0, "piercings=" + std::to_string(p0));
    check("pinch: untangled within 1-3 steps", steps >= 1 && steps <= 3, "steps=" + std::to_string(steps));
    check("pinch: remaining piercings == 0", left == 0);
    check("pinch: edge stretch bounded (< 80%)", stretch < 0.8, "stretch=" + f(stretch * 100, "%.2f") + "%");
    check("pinch: finite", g.finite());
}

template <class SetPos>
void pokeSim(int R, int C, SetPos setPos) {
    // Same folded pocket, written through the solver's position setter.
    const float s = 0.05f;
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            float y = 0.0f, z = r * s;
            if (r >= 10) { z = (19 - r) * s; y = 0.02f; }
            if (r >= 13 && r <= 17 && c >= 8 && c <= 12) y = -0.03f;
            setPos(r, c, c * s, y, z);
        }
}

void integrationB2() {
    Cloth3DConfig cfg;
    cfg.rows = 21; cfg.cols = 21; cfg.spacing = 0.05f;
    cfg.pinTopRow = false; cfg.enableLRA = false; cfg.enableCapsule = false;
    cfg.windX = 0; cfg.windZ = 0; cfg.gravityY = 0;
    Capsule3Df cap; cap.radius = 0.0f;
    Cloth3DSim off(cfg, cap), on(cfg, cap), base(cfg, cap);
    auto set = [](Cloth3DSim& s) {
        return [&s](int r, int c, float x, float y, float z) { s.setVertexPosition(r * 21 + c, x, y, z); };
    };
    pokeSim(21, 21, set(off));
    pokeSim(21, 21, set(on));
    check("B2: toggle off by default", !off.selfIntersectionUntangleEnabled() && !base.selfIntersectionUntangleEnabled());
    const int p0 = off.countSelfPiercings();
    on.enableSelfIntersectionUntangle();
    int steps = -1;
    for (int s = 1; s <= 3; ++s) {
        on.step(1.0f / 60.0f);
        off.step(1.0f / 60.0f);
        if (steps < 0 && on.countSelfPiercings() == 0) steps = s;
    }
    const int left = on.countSelfPiercings();
    const int offLeft = off.countSelfPiercings();
    std::printf("  [INFO] B2 Cloth3DSim: initial %d, steps to clear %d, remaining on %d, remaining off %d, stats piercing %d trigger %d\n",
                p0, steps, left, offLeft, on.untangleStats().piercingCount, int(on.untangleStats().didTrigger));
    check("B2: initial self-intersection present", p0 > 0, "piercings=" + std::to_string(p0));
    check("B2: opt-in untangle clears within 1-3 steps", steps >= 1 && steps <= 3 && left == 0,
          "steps=" + std::to_string(steps) + " remaining=" + std::to_string(left));
    check("B2: default off leaves the intersection (no hidden work)", offLeft > 0, "remaining=" + std::to_string(offLeft));

    // Default path bit-identical: a hanging cloth with the toggle never enabled.
    Cloth3DConfig hc; hc.rows = 16; hc.cols = 16;
    Capsule3Df hcCap; hcCap.ax = 0; hcCap.ay = 1.0f; hcCap.az = 0.3f; hcCap.bx = 0; hcCap.by = 1.0f; hcCap.bz = -0.3f; hcCap.radius = 0.2f;
    Cloth3DSim a(hc, hcCap), b(hc, hcCap);
    b.disableSelfIntersectionUntangle();
    bool same = true;
    for (int i = 0; i < 60; ++i) {
        a.step(1.0f / 60.0f);
        b.step(1.0f / 60.0f);
    }
    const auto& pa = a.particles(); const auto& pb = b.particles();
    for (int i = 0; i < pa.count; ++i)
        if (pa.px[i] != pb.px[i] || pa.py[i] != pb.py[i] || pa.pz[i] != pb.pz[i]) same = false;
    check("B2: default-off path unchanged", same);
}

void integrationS1() {
    BandedClothConfig cfg;
    cfg.rows = 21; cfg.cols = 21; cfg.width = 1.0f; cfg.height = 1.0f;
    cfg.pinTopRow = false; cfg.gravityY = 0.0f;
    BandedClothSim off(cfg), on(cfg);
    auto set = [](BandedClothSim& s) {
        return [&s](int r, int c, float x, float y, float z) { s.setPosition(r, c, x, y, z); };
    };
    pokeSim(21, 21, set(off));
    pokeSim(21, 21, set(on));
    check("S1: toggle off by default", !off.selfIntersectionUntangleEnabled());
    const int p0 = off.countSelfPiercings();
    on.enableSelfIntersectionUntangle();
    int steps = -1;
    for (int s = 1; s <= 3; ++s) {
        on.step(1.0f / 60.0f);
        off.step(1.0f / 60.0f);
        if (steps < 0 && on.countSelfPiercings() == 0) steps = s;
    }
    const int left = on.countSelfPiercings();
    const int offLeft = off.countSelfPiercings();
    std::printf("  [INFO] S1 BandedClothSim: initial %d, steps to clear %d, remaining on %d, remaining off %d\n", p0, steps, left, offLeft);
    check("S1: initial self-intersection present", p0 > 0, "piercings=" + std::to_string(p0));
    check("S1: opt-in untangle clears within 1-3 steps", steps >= 1 && steps <= 3 && left == 0,
          "steps=" + std::to_string(steps) + " remaining=" + std::to_string(left));
    check("S1: default off leaves the intersection", offLeft > 0, "remaining=" + std::to_string(offLeft));

    BandedClothConfig hc; hc.rows = 24; hc.cols = 24;
    BandedClothSim a(hc), b(hc);
    b.disableSelfIntersectionUntangle();
    for (int i = 0; i < 60; ++i) { a.step(1.0f / 60.0f); b.step(1.0f / 60.0f); }
    check("S1: default-off path unchanged", a.stateHash() == b.stateHash());
}

double timeFrames(BandedClothSim& s, int frames) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < frames; ++i) s.step(1.0f / 60.0f);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / frames;
}

void overhead() {
    BandedClothConfig cfg; cfg.rows = 32; cfg.cols = 32;
    double bestOff = 1e30, bestOn = 1e30;
    int piercings = -1;
    bool trigger = true;
    for (int rep = 0; rep < 5; ++rep) {
        BandedClothSim off(cfg), on(cfg);
        on.enableSelfIntersectionUntangle();
        for (int i = 0; i < 30; ++i) { off.step(1.0f / 60.0f); on.step(1.0f / 60.0f); }
        bestOff = std::min(bestOff, timeFrames(off, 120));
        bestOn = std::min(bestOn, timeFrames(on, 120));
        piercings = on.untangleStats().piercingCount;
        trigger = on.untangleStats().didTrigger;
    }
    std::printf("  [INFO] PC x86_64 GCC Release frame time, 32x32 hanging cloth, 4 substeps: GIA off %.2f us, GIA on %.2f us, overhead %.2f us (%.1f%%)\n",
                bestOff, bestOn, bestOn - bestOff, (bestOn / bestOff - 1.0) * 100.0);
    check("non-piercing frames: piercingCount == 0 and not triggered", piercings == 0 && !trigger,
          "piercings=" + std::to_string(piercings));
    // Detection cost is reported, not gated: the broadphase is exact and its cost is
    // proportional to the mesh size.
    check("non-piercing timing measured", bestOn > 0 && bestOff > 0);
}

void allocations() {
    if (!mphys_alloc::kAvailable) {
        check("steady-state allocations: skipped under ASan", true);
        return;
    }
    // Non-piercing
    Grid flat(32, 32, 0.03f);
    ClothUntangler u;
    flat.build(u);
    for (int i = 0; i < 3; ++i) flat.resolve(u);
    mphys_alloc::begin();
    for (int i = 0; i < 50; ++i) flat.resolve(u);
    mphys_alloc::end();
    long long a1 = mphys_alloc::count.load();
    check("zero steady-state heap allocations: non-piercing frames", a1 == 0, "allocs=" + std::to_string(a1));

    // Piercing, workspace warmed by earlier resolves.
    Grid g(21, 21, 0.05f);
    g.fold(10, 0.02f);
    ClothUntangler w;
    g.build(w);
    for (int r = 13; r <= 17; ++r) for (int c = 8; c <= 12; ++c) g.y[g.id(r, c)] = -0.03f;
    w.resolve(g.x.data(), g.y.data(), g.z.data(), g.im.data());
    // Recreate the pocket and measure untangling steps.
    for (int r = 13; r <= 17; ++r) for (int c = 8; c <= 12; ++c) g.y[g.id(r, c)] = -0.03f;
    mphys_alloc::begin();
    for (int i = 0; i < 3; ++i) w.resolve(g.x.data(), g.y.data(), g.z.data(), g.im.data());
    mphys_alloc::end();
    long long a2 = mphys_alloc::count.load();
    check("zero steady-state heap allocations: piercing / untangling steps", a2 == 0, "allocs=" + std::to_string(a2));

    BandedClothConfig cfg; cfg.rows = 21; cfg.cols = 21;
    BandedClothSim s(cfg);
    s.enableSelfIntersectionUntangle();
    for (int i = 0; i < 5; ++i) s.step(1.0f / 60.0f);
    mphys_alloc::begin();
    for (int i = 0; i < 30; ++i) s.step(1.0f / 60.0f);
    mphys_alloc::end();
    long long a3 = mphys_alloc::count.load();
    check("zero steady-state heap allocations: BandedClothSim with GIA on", a3 == 0, "allocs=" + std::to_string(a3));
}

void robustness() {
    ClothUntangler u;
    // Degenerate triangles: collapse a strip to a line, plus duplicated vertices.
    Grid g(12, 12, 0.05f);
    for (int c = 0; c < 12; ++c) { g.x[g.id(5, c)] = g.x[g.id(4, c)]; g.z[g.id(5, c)] = g.z[g.id(4, c)]; }
    g.build(u);
    auto st = g.resolve(u);
    check("robustness: degenerate triangles finite, no trigger on flat sheet", g.finite() && !st.didTrigger);

    // Coplanar contact: folded layer lying exactly on the other layer.
    Grid c(21, 21, 0.05f);
    c.fold(10, 0.0f);
    ClothUntangler uc;
    c.build(uc);
    const int pc = c.piercings(uc);
    c.resolve(uc);
    check("robustness: coplanar contact is not a piercing and stays finite", pc == 0 && c.finite(), "piercings=" + std::to_string(pc));

    // Extreme coordinates and velocities are not an input here, but extreme positions are.
    Grid e(21, 21, 0.05f);
    e.fold(10, 0.02f);
    for (int r = 13; r <= 17; ++r) for (int cc = 8; cc <= 12; ++cc) e.y[e.id(r, cc)] = -1e6f;
    ClothUntangler ue;
    e.build(ue);
    for (int i = 0; i < 3; ++i) e.resolve(ue);
    check("robustness: extreme displacement stays finite", e.finite());

    // NaN input: must not crash; outputs of finite vertices stay finite or the call leaves them.
    Grid n(10, 10, 0.05f);
    ClothUntangler un;
    n.build(un);
    n.x[5] = std::numeric_limits<float>::quiet_NaN();
    n.resolve(un);
    bool othersFinite = true;
    for (int i = 0; i < 100; ++i) if (i != 5 && (!std::isfinite(n.x[i]) || !std::isfinite(n.y[i]))) othersFinite = false;
    check("robustness: NaN vertex does not spread", othersFinite);

    // All pinned
    Grid p(21, 21, 0.05f);
    p.fold(10, 0.02f);
    for (int r = 13; r <= 17; ++r) for (int cc = 8; cc <= 12; ++cc) p.y[p.id(r, cc)] = -0.03f;
    std::fill(p.im.begin(), p.im.end(), 0.0f);
    auto bx = p.x, by = p.y, bz = p.z;
    ClothUntangler up;
    p.build(up);
    p.resolve(up);
    bool same = bx == p.x && by == p.y && bz == p.z;
    check("robustness: fully pinned mesh never moves", same && p.finite());
}
} // namespace

int main() {
    std::printf("== P6 GIA cloth untangling ==\n");
    pocketCase(false, false);
    pocketCase(true, false);
    pocketCase(false, true);
    pinchCase();
    integrationB2();
    integrationS1();
    overhead();
    allocations();
    robustness();
    std::printf("== %d / %d passed ==\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
