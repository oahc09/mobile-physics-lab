// P1 cloth upgrade tests: tensionOnly XPBD distance constraints, node-level LRA,
// air entrainment + aerodynamic drag, determinism, zero hot-path allocation,
// 4-substep hanging droop/stretch and gusty-wind stability.
#include "mphys/cloth3d.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

namespace {
long long gAllocCount = 0;
bool gCountAlloc = false;
int gPass = 0, gTotal = 0;

void check(const char* name, bool ok, const std::string& detail = "") {
    ++gTotal;
    if (ok) ++gPass;
    std::printf("  [%s] %s", ok ? "PASS" : "FAIL", name);
    if (!detail.empty()) std::printf(" | %s", detail.c_str());
    std::printf("\n");
}
std::string f(double v, const char* fmt = "%.5g") { char b[64]; std::snprintf(b, sizeof(b), fmt, v); return b; }

using namespace mphys;

bool allFinite(const Cloth3DSim& c) {
    const auto& p = c.particles();
    for (int i = 0; i < p.count; ++i) {
        if (!std::isfinite(p.px[i]) || !std::isfinite(p.py[i]) || !std::isfinite(p.pz[i])) return false;
        if (!std::isfinite(p.vx[i]) || !std::isfinite(p.vy[i]) || !std::isfinite(p.vz[i])) return false;
    }
    return true;
}

double bottomY(const Cloth3DSim& c) {
    const auto& p = c.particles();
    const int rows = c.config().rows, cols = c.config().cols;
    double y = 0;
    for (int k = 0; k < cols; ++k) y += p.py[(rows - 1) * cols + k];
    return y / cols;
}

double minHorizontalEdgeRatio(const Cloth3DSim& c) {
    const auto& p = c.particles();
    const int rows = c.config().rows, cols = c.config().cols;
    double m = 1e9;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k + 1 < cols; ++k) {
            const int i = r * cols + k, j = i + 1;
            const double dx = p.px[i] - p.px[j], dy = p.py[i] - p.py[j], dz = p.pz[i] - p.pz[j];
            m = std::min(m, std::sqrt(dx * dx + dy * dy + dz * dz) / c.config().spacing);
        }
    }
    return m;
}

// Horizontal sheet whose left and right columns are pinned; the right side is pushed inward.
double compressedMinEdgeRatio(bool tensionOnly) {
    const int rows = 12, cols = 12;
    Cloth3DConfig cfg;
    cfg.rows = rows; cfg.cols = cols; cfg.spacing = 0.05f;
    cfg.substeps = 4; cfg.iterations = 2;
    cfg.pinTopRow = false; cfg.enableLRA = false; cfg.enableCapsule = false;
    cfg.gravityY = 0; cfg.windX = 0; cfg.windZ = 0;
    Cloth3DSim c(cfg, Capsule3Df{});
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < cols; ++k)
            c.setVertexPosition(r * cols + k, k * cfg.spacing, 1.0f, r * cfg.spacing);
    for (int r = 0; r < rows; ++r) { c.pinVertex(r * cols); c.pinVertex(r * cols + cols - 1); }
    if (tensionOnly) c.setTensionOnly(true);
    const float x1 = (cols - 1) * cfg.spacing;
    for (int fr = 0; fr < 60; ++fr) {
        const float u = std::min(1.0f, (fr + 1) / 30.0f);
        for (int r = 0; r < rows; ++r) c.movePin(r * cols + cols - 1, x1 - 0.15f * u, 1.0f, r * cfg.spacing);
        c.step(1.f / 60);
    }
    for (int fr = 0; fr < 60; ++fr) c.step(1.f / 60);
    return minHorizontalEdgeRatio(c);
}

struct HangResult {
    double peakEdge = 0, finalEdge = 0, peakDrop = 0, finalDrop = 0, peakDroop = 0, finalDroop = 0;
    bool finite = true;
};

// Cloth starts horizontal, pinned along the top row, swings down and hangs. 4 substeps.
HangResult hang(bool upgraded, int iterations, int rows = 32, int cols = 16, bool ribbon = false) {
    Cloth3DConfig cfg;
    cfg.rows = rows; cfg.cols = ribbon ? 3 : cols; cfg.spacing = 0.05f;
    cfg.substeps = 4; cfg.iterations = iterations;
    cfg.enableCapsule = false; cfg.enableLRA = false; // isolate the new node-level LRA
    cfg.windX = 0; cfg.windZ = 0;
    Cloth3DSim c(cfg, Capsule3Df{});
    if (upgraded) {
        c.setTensionOnly(true);
        ClothNodeLRAParams lp;
        lp.slack = 0.02f;
        c.enableNodeLRA(lp);
    }
    HangResult h;
    const double ideal = 1.6 - (cfg.rows - 1) * cfg.spacing;
    for (int fr = 0; fr < 300; ++fr) {
        c.step(1.f / 60);
        h.peakEdge = std::max(h.peakEdge, c.maxEdgeStretch());
        h.peakDrop = std::max(h.peakDrop, c.maxDropStretch());
        h.peakDroop = std::max(h.peakDroop, ideal - bottomY(c));
        h.finite = h.finite && allFinite(c);
    }
    h.finalEdge = c.maxEdgeStretch();
    h.finalDrop = c.maxDropStretch();
    h.finalDroop = ideal - bottomY(c);
    return h;
}

ClothWindFieldFn gusty(float gust) {
    return [gust](float x, float, float z, float t, float& wx, float& wy, float& wz) {
        const float g = gust * (0.5f + 0.5f * std::sin(2.0f * 3.14159265f * t * 3.0f));
        const float pulse = (std::fmod(t, 0.5f) < 0.05f) ? 2.0f : 1.0f;
        wx = g * pulse;
        wy = 0.3f * gust * std::sin(5.0f * t + x);
        wz = 0.4f * g * std::sin(3.0f * z + t);
    };
}

struct WindResult { bool finite = true; double maxSpeed = 0, maxStretch = 0, maxStepJump = 0; };

WindResult windRun(float gust, float dt, bool upgraded, int frames = 300) {
    Cloth3DConfig cfg;
    cfg.rows = 24; cfg.cols = 24; cfg.spacing = 0.05f;
    cfg.substeps = 4; cfg.iterations = 2; cfg.enableCapsule = false;
    cfg.windX = 0; cfg.windZ = 0;
    Cloth3DSim c(cfg, Capsule3Df{});
    c.setWindField(gusty(gust));
    if (upgraded) {
        c.setTensionOnly(true);
        ClothNodeLRAParams lp; lp.slack = 0.02f;
        c.enableNodeLRA(lp);
        ClothAirCoupling a;
        a.entrainment = 1.0f;
        a.couplingRate = 0.5f;
        a.linearDrag = 0.4f;
        a.quadraticDrag = 0.05f;
        a.maxAeroDeltaVRatio = 1.0f;
        c.setAirCoupling(a);
    }
    WindResult w;
    std::vector<float> prev;
    for (int fr = 0; fr < frames; ++fr) {
        c.step(dt);
        const auto& p = c.particles();
        w.finite = w.finite && allFinite(c);
        if (prev.empty()) prev.assign(static_cast<size_t>(p.count) * 3, 0.0f);
        for (int i = 0; i < p.count; ++i) {
            const size_t k = static_cast<size_t>(i);
            const double s = std::sqrt(double(p.vx[i]) * p.vx[i] + double(p.vy[i]) * p.vy[i] + double(p.vz[i]) * p.vz[i]);
            w.maxSpeed = std::max(w.maxSpeed, s);
            if (fr > 0) {
                const double dx = p.px[k] - prev[3 * k], dy = p.py[k] - prev[3 * k + 1], dz = p.pz[k] - prev[3 * k + 2];
                w.maxStepJump = std::max(w.maxStepJump, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
            prev[3 * k] = p.px[k]; prev[3 * k + 1] = p.py[k]; prev[3 * k + 2] = p.pz[k];
        }
        w.maxStretch = std::max(w.maxStretch, c.maxEdgeStretch());
    }
    return w;
}

std::vector<float> snapshot(const Cloth3DSim& c) {
    const auto& p = c.particles();
    std::vector<float> v;
    for (int i = 0; i < p.count; ++i) { v.push_back(p.px[i]); v.push_back(p.py[i]); v.push_back(p.pz[i]); }
    return v;
}

void upgradedScene(Cloth3DSim& c) {
    c.setTensionOnly(true);
    ClothNodeLRAParams lp; lp.slack = 0.02f; lp.attachFarthestPin = true;
    c.enableNodeLRA(lp);
    c.setWindField(gusty(12.0f));
    ClothAirCoupling a; a.couplingRate = 0.5f; a.linearDrag = 0.4f; a.quadraticDrag = 0.05f;
    c.setAirCoupling(a);
}
} // namespace

void* operator new(std::size_t n) {
    if (gCountAlloc) ++gAllocCount;
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    std::printf("== test_cloth_lra_drag (P1 cloth: tensionOnly + node LRA + entrainment/drag) ==\n");

    // 1. tensionOnly: compressed edges are not pushed apart.
    {
        const double bi = compressedMinEdgeRatio(false);
        const double to = compressedMinEdgeRatio(true);
        check("tensionOnly: compressed sheet keeps shorter edges than bilateral XPBD (no push-apart)",
              to < bi - 0.02 && to > 0.3, "minEdgeRatio bilateral=" + f(bi) + " tensionOnly=" + f(to));

        // Stretched sheet: tensionOnly still resists extension like the bilateral solve.
        auto stretched = [](bool tension) {
            Cloth3DConfig cfg;
            cfg.rows = 12; cfg.cols = 12; cfg.spacing = 0.05f; cfg.substeps = 4; cfg.iterations = 2;
            cfg.pinTopRow = false; cfg.enableLRA = false; cfg.enableCapsule = false; cfg.gravityY = 0; cfg.windX = 0; cfg.windZ = 0;
            Cloth3DSim c(cfg, Capsule3Df{});
            for (int r = 0; r < 12; ++r) for (int k = 0; k < 12; ++k) c.setVertexPosition(r * 12 + k, k * 0.05f, 1.0f, r * 0.05f);
            for (int r = 0; r < 12; ++r) { c.pinVertex(r * 12); c.pinVertex(r * 12 + 11); }
            if (tension) c.setTensionOnly(true);
            for (int fr = 0; fr < 60; ++fr) {
                const float u = std::min(1.0f, (fr + 1) / 30.0f);
                for (int r = 0; r < 12; ++r) c.movePin(r * 12 + 11, 11 * 0.05f + 0.08f * u, 1.0f, r * 0.05f);
                c.step(1.f / 60);
            }
            return c.maxEdgeStretch();
        };
        const double sb = stretched(false), st = stretched(true);
        check("tensionOnly: stretched sheet is still pulled back (extension resisted)",
              st < 0.30 && st <= sb + 0.05, "maxEdgeStretch bilateral=" + f(sb) + " tensionOnly=" + f(st));
    }

    // 2. Node-level LRA construction.
    {
        Cloth3DConfig cfg;
        cfg.rows = 10; cfg.cols = 6; cfg.spacing = 0.1f; cfg.enableCapsule = false;
        Cloth3DSim c(cfg, Capsule3Df{});
        ClothNodeLRAParams lp;
        c.enableNodeLRA(lp);
        const int bottomMid = 9 * 6 + 3;
        const bool anchorOk = c.nodeLRAAnchor(bottomMid) == 3;
        const bool spanOk = std::fabs(c.nodeLRASpan(bottomMid) - 0.9f) < 1e-5f;
        check("nodeLRA: geodesic tether to nearest top-row pin with material-path span",
              c.nodeLRAEnabled() && c.nodeLRACount() == 9 * 6 && anchorOk && spanOk,
              "count=" + std::to_string(c.nodeLRACount()) + " anchor=" + std::to_string(c.nodeLRAAnchor(bottomMid)) +
              " span=" + f(c.nodeLRASpan(bottomMid)));

        // Euclidean mode: straight rest distance.
        Cloth3DSim e(cfg, Capsule3Df{});
        ClothNodeLRAParams ep; ep.geodesic = false;
        e.enableNodeLRA(ep);
        check("nodeLRA: euclidean rest span matches geodesic on a flat grid",
              std::fabs(e.nodeLRASpan(bottomMid) - 0.9f) < 1e-5f, "span=" + f(e.nodeLRASpan(bottomMid)));

        // Runtime pin added: rebuilt, particles attach to the closer pin.
        Cloth3DConfig fc = cfg; fc.pinTopRow = false; fc.enableLRA = false;
        Cloth3DSim r(fc, Capsule3Df{});
        r.enableNodeLRA(lp);
        const bool none = r.nodeLRACount() == 0;
        r.pinVertex(9 * 6 + 0);
        const bool rebuilt = r.nodeLRACount() > 0 && r.nodeLRAAnchor(9 * 6 + 5) == 9 * 6 + 0;
        r.releasePin(9 * 6 + 0);
        const bool cleared = r.nodeLRACount() == 0;
        check("nodeLRA: rebuilt when runtime pins are added or released", none && rebuilt && cleared,
              "none=" + std::to_string(none) + " rebuilt=" + std::to_string(rebuilt) + " cleared=" + std::to_string(cleared));

        // Farthest pin option adds a second tether without breaking the nearest one.
        Cloth3DSim fp(cfg, Capsule3Df{});
        ClothNodeLRAParams fpp; fpp.attachFarthestPin = true;
        fp.enableNodeLRA(fpp);
        for (int i = 0; i < 120; ++i) fp.step(1.f / 60);
        check("nodeLRA: farthest-pin tether runs finite", fp.nodeLRACount() == 9 * 6 && allFinite(fp));
    }

    // 3. 4-substep hanging cloth / ribbon: droop and stretch with vs without LRA + tensionOnly.
    {
        for (int it : {1, 2}) {
            const HangResult b = hang(false, it);
            const HangResult u = hang(true, it);
            const std::string d = "iters=" + std::to_string(it) +
                " peakEdge base=" + f(b.peakEdge * 100) + "% up=" + f(u.peakEdge * 100) + "%" +
                " finalDrop base=" + f(b.finalDrop * 100) + "% up=" + f(u.finalDrop * 100) + "%" +
                " peakDroop base=" + f(b.peakDroop) + "m up=" + f(u.peakDroop) + "m" +
                " finalDroop base=" + f(b.finalDroop) + "m up=" + f(u.finalDroop) + "m";
            const bool ok = u.finite && b.finite && u.peakEdge < b.peakEdge && u.peakEdge <= 0.05 &&
                            u.finalDrop <= 0.02 &&
                            u.peakDroop <= b.peakDroop + 1e-4 && u.finalDroop <= 0.03;
            check("4 substeps: hanging cloth peak stretch <= 5%, drop stretch <= 2%, droop not worse", ok, d);
        }
        const HangResult rb = hang(false, 1, 40, 3, true);
        const HangResult ru = hang(true, 1, 40, 3, true);
        check("4 substeps: hanging ribbon (40x3, 1 iteration) stretch and droop reduced",
              ru.finite && ru.peakEdge < rb.peakEdge && ru.peakEdge <= 0.07 && ru.peakDroop <= rb.peakDroop + 1e-4,
              "peakEdge base=" + f(rb.peakEdge * 100) + "% up=" + f(ru.peakEdge * 100) + "% peakDroop base=" +
              f(rb.peakDroop) + "m up=" + f(ru.peakDroop) + "m");
    }

    // 4. Entrainment and drag.
    {
        auto freeSpeed = [](ClothAirCoupling a, bool useAir, float seconds) {
            Cloth3DConfig cfg;
            cfg.rows = 6; cfg.cols = 6; cfg.spacing = 0.05f; cfg.substeps = 4; cfg.iterations = 2;
            cfg.pinTopRow = false; cfg.enableLRA = false; cfg.enableCapsule = false;
            cfg.gravityY = 0; cfg.windX = 0; cfg.windZ = 0; cfg.damping = 1.0f;
            Cloth3DSim c(cfg, Capsule3Df{});
            if (useAir) c.setAirCoupling(a);
            const int frames = static_cast<int>(std::lround(seconds * 60));
            for (int i = 0; i < frames; ++i) c.step(1.f / 60);
            return double(c.particles().vx[14]);
        };
        ClothAirCoupling lin; lin.ambientX = 10; lin.linearDrag = 2.0f;
        const double vLin = freeSpeed(lin, true, 1.0f);
        const double expect = 10.0 * (1.0 - std::exp(-2.0));
        check("drag: linear implicit drag relaxes free cloth toward ambient wind",
              std::fabs(vLin - expect) < 0.15, "vx=" + f(vLin) + " expected~" + f(expect));
        ClothAirCoupling quad; quad.ambientX = 10; quad.quadraticDrag = 0.5f;
        const double vQuad = freeSpeed(quad, true, 1.0f);
        // dv/dt = -k (v-w)|v-w| -> |v-w| = v0rel / (1 + k v0rel t)
        const double expectQ = 10.0 - 10.0 / (1.0 + 0.5 * 10.0 * 1.0);
        check("drag: quadratic implicit drag relaxes free cloth toward ambient wind",
              std::fabs(vQuad - expectQ) < 0.2 && vQuad < 10.0, "vx=" + f(vQuad) + " expected~" + f(expectQ));
        ClothAirCoupling none;
        check("drag: zero coefficients leave free cloth unmoved", std::fabs(freeSpeed(none, true, 0.5f)) < 1e-6);

        // Entrainment changes the aerodynamic relative velocity.
        auto windSpeed = [](float entrain, bool air) {
            Cloth3DConfig cfg;
            cfg.rows = 8; cfg.cols = 8; cfg.spacing = 0.1f; cfg.substeps = 4; cfg.iterations = 2;
            cfg.pinTopRow = false; cfg.enableLRA = false; cfg.enableCapsule = false; cfg.gravityY = 0; cfg.windX = 0; cfg.windZ = 0;
            Cloth3DSim c(cfg, Capsule3Df{});
            for (int r = 0; r < 8; ++r) for (int k = 0; k < 8; ++k) c.setVertexPosition(r * 8 + k, (k - 3.5f) * 0.1f, 0.0f, (r - 3.5f) * 0.1f);
            c.setWindField([](float, float, float, float, float& wx, float& wy, float& wz) { wx = 0; wy = 6.0f; wz = 0; });
            if (air) { ClothAirCoupling a; a.entrainment = entrain; a.maxAeroDeltaVRatio = 0.0f; c.setAirCoupling(a); }
            for (int i = 0; i < 6; ++i) c.step(1.f / 60);
            double vy = 0; const auto& p = c.particles();
            for (int i = 0; i < p.count; ++i) vy += p.vy[i];
            return vy / p.count;
        };
        const double vDefault = windSpeed(1.0f, false);
        const double vE1 = windSpeed(1.0f, true);
        const double vE0 = windSpeed(0.0f, true);
        check("entrainment: coefficient 1 reproduces the existing aerodynamic response",
              std::fabs(vDefault - vE1) < 1e-5, "vy default=" + f(vDefault) + " entrainment=1 " + f(vE1));
        check("entrainment: coefficient 0 ignores cloth velocity (stronger push on a co-moving sheet)",
              vE0 > vE1 + 1e-3, "vy entrainment=1 " + f(vE1) + " entrainment=0 " + f(vE0));
    }

    // 5. Gusty / strong wind stability.
    {
        bool allOk = true;
        std::string detail;
        for (float gust : {10.0f, 40.0f, 150.0f}) {
            for (float dt : {1.f / 60, 1.f / 15}) {
                const WindResult w = windRun(gust, dt, true);
                const bool ok = w.finite && w.maxSpeed < 4.0 * gust + 20.0 && w.maxStepJump < 0.5 * (4.0 * gust + 20.0) * dt + 0.05;
                allOk = allOk && ok;
                detail += " [gust=" + f(gust) + " dt=" + f(dt) + " finite=" + std::to_string(w.finite) +
                          " maxSpeed=" + f(w.maxSpeed) + " maxStretch=" + f(w.maxStretch) + " maxJump=" + f(w.maxStepJump) + "]";
            }
        }
        check("wind: gusty/strong wind with entrainment+drag stays finite, bounded speed, no frame jumps", allOk, detail);

        // Huge dt and absurd gust must not produce NaN/Inf.
        const WindResult big = windRun(1000.0f, 0.2f, true, 60);
        check("wind: extreme gust (1000 m/s) and dt=0.2 s remain finite", big.finite,
              "maxSpeed=" + f(big.maxSpeed) + " maxStretch=" + f(big.maxStretch));
    }

    // 6. Determinism.
    {
        auto run = []() {
            Cloth3DConfig cfg; cfg.enableCapsule = false; cfg.substeps = 4;
            Cloth3DSim c(cfg, Capsule3Df{});
            upgradedScene(c);
            for (int i = 0; i < 180; ++i) c.step(1.f / 60);
            return snapshot(c);
        };
        const auto a = run();
        const auto b = run();
        check("determinism: two identical upgraded runs match bit-exactly", a == b && !a.empty());
    }

    // 7. Zero hot-path heap allocation.
    {
        Cloth3DConfig cfg; cfg.enableCapsule = false; cfg.substeps = 4;
        Cloth3DSim c(cfg, Capsule3Df{});
        upgradedScene(c);
        for (int i = 0; i < 5; ++i) c.step(1.f / 60); // warm up
        gAllocCount = 0;
        gCountAlloc = true;
        for (int i = 0; i < 120; ++i) c.step(1.f / 60);
        gCountAlloc = false;
        // The wind field lambda itself does not allocate; aero buffers are reused by assign().
        check("allocation: upgraded step performs no heap allocation after warm-up", gAllocCount == 0,
              "allocations=" + std::to_string(gAllocCount));
    }

    // 8. PC CPU single-frame timing, same mesh and substep config.
    {
        auto timeIt = [](bool upgraded) {
            Cloth3DConfig cfg;
            cfg.rows = 32; cfg.cols = 32; cfg.spacing = 0.04f;
            cfg.substeps = 4; cfg.iterations = 2; cfg.enableCapsule = false;
            Cloth3DSim c(cfg, Capsule3Df{});
            if (upgraded) {
                c.setTensionOnly(true);
                ClothNodeLRAParams lp; lp.slack = 0.02f;
                c.enableNodeLRA(lp);
                ClothAirCoupling a; a.couplingRate = 0.5f; a.linearDrag = 0.4f; a.quadraticDrag = 0.05f;
                c.setAirCoupling(a);
            }
            for (int i = 0; i < 30; ++i) c.step(1.f / 60);
            double best = 1e30;
            for (int rep = 0; rep < 9; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 200; ++i) c.step(1.f / 60);
                const auto t1 = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0);
            }
            return best;
        };
        timeIt(false); timeIt(true);
        const double base = timeIt(false);
        const double up = timeIt(true);
        const double delta = (up / base - 1.0) * 100.0;
        std::printf("  [INFO] PC CPU single-frame time (32x32 cloth, 4 substeps, 2 iterations, legacy wind): baseline=%.2f us upgraded=%.2f us delta=%+.2f%%\n",
                    base, up, delta);
        check("performance: upgraded PC CPU frame time <= baseline + 15%", delta <= 15.0,
              "delta=" + f(delta) + "%");
    }


    // No-op air coupling must preserve the legacy trajectory bit-for-bit.
    {
        auto run = [](bool setNoop) {
            Cloth3DConfig cfg;
            cfg.rows = 10; cfg.cols = 8; cfg.spacing = 0.05f; cfg.substeps = 4; cfg.iterations = 2;
            cfg.enableCapsule = false;
            Cloth3DSim c(cfg, Capsule3Df{});
            if (setNoop) {
                ClothAirCoupling a;  // rates 0, entrainment 1
                c.setAirCoupling(a);
            }
            for (int i = 0; i < 40; ++i) c.step(1.f / 60.f);
            const auto& p = c.particles();
            std::vector<float> out;
            for (int i = 0; i < p.count; ++i) {
                out.push_back(p.px[i]); out.push_back(p.py[i]); out.push_back(p.pz[i]);
                out.push_back(p.vx[i]); out.push_back(p.vy[i]); out.push_back(p.vz[i]);
            }
            return out;
        };
        const auto a = run(false);
        const auto b = run(true);
        check("setAirCoupling with zero rates and entrainment 1 keeps the legacy trajectory bit-identical",
              a == b && !a.empty(), "samples=" + std::to_string(a.size()));
    }

    std::printf("== %d / %d passed ==\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
