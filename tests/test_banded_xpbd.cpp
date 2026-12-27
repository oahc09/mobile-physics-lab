// S1 banded direct XPBD solver: kernel accuracy, hanging cloth and strand stretch,
// single/multi-thread determinism, zero steady-state allocation and PC timing.
#include "../tools/alloc_counter.hpp"

#include "mphys/banded_xpbd.hpp"
#include "mphys/cloth3d.hpp"
#include "mphys/scheduling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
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
std::string f(double v, const char* fmt = "%.5g") { char b[64]; std::snprintf(b, sizeof(b), fmt, v); return b; }
std::string pct(double v) { return f(v * 100.0, "%.4f") + "%"; }

using namespace mphys;

// Dense Gaussian elimination reference.
std::vector<double> denseSolve(std::vector<std::vector<double>> A, std::vector<double> b) {
    const int n = static_cast<int>(b.size());
    for (int i = 0; i < n; ++i) {
        int piv = i;
        for (int r = i + 1; r < n; ++r) if (std::fabs(A[r][i]) > std::fabs(A[piv][i])) piv = r;
        std::swap(A[i], A[piv]);
        std::swap(b[i], b[piv]);
        for (int r = i + 1; r < n; ++r) {
            const double q = A[r][i] / A[i][i];
            for (int c = i; c < n; ++c) A[r][c] -= q * A[i][c];
            b[r] -= q * b[i];
        }
    }
    std::vector<double> x(n);
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int c = i + 1; c < n; ++c) s -= A[i][c] * x[c];
        x[i] = s / A[i][i];
    }
    return x;
}

struct D3 { double x, y, z; };
D3 operator-(D3 a, D3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D3 operator+(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D3 operator*(D3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Reference bend + stretch step for one chain in double precision.
std::vector<D3> referenceStep(std::vector<D3> p, const std::vector<double>& w, double rest, double cs, double cb) {
    const int N = static_cast<int>(p.size());
    const int M = N - 2;
    std::vector<std::vector<double>> B(M, std::vector<double>(M, 0.0));
    for (int i = 0; i < M; ++i) {
        B[i][i] = w[i] + 4 * w[i + 1] + w[i + 2] + cb;
        if (i + 1 < M) B[i][i + 1] = B[i + 1][i] = -2 * (w[i + 1] + w[i + 2]);
        if (i + 2 < M) B[i][i + 2] = B[i + 2][i] = w[i + 2];
    }
    std::vector<D3> m(M);
    for (int c = 0; c < 3; ++c) {
        std::vector<double> rhs(M);
        for (int i = 0; i < M; ++i) {
            const D3 s = (p[i] - p[i + 1]) + (p[i + 2] - p[i + 1]);
            rhs[i] = -(c == 0 ? s.x : c == 1 ? s.y : s.z);
        }
        const auto x = denseSolve(B, rhs);
        for (int i = 0; i < M; ++i) (c == 0 ? m[i].x : c == 1 ? m[i].y : m[i].z) = x[i];
    }
    for (int i = 0; i < M; ++i) {
        p[i] = p[i] + m[i] * w[i];
        p[i + 1] = p[i + 1] - m[i] * (2 * w[i + 1]);
        p[i + 2] = p[i + 2] + m[i] * w[i + 2];
    }
    const int S = N - 1;
    std::vector<std::vector<double>> A(S, std::vector<double>(S, 0.0));
    std::vector<double> rhs(S);
    std::vector<D3> dir(S);
    for (int k = 0; k < S; ++k) {
        const D3 d = p[k + 1] - p[k];
        const double len = std::sqrt(dot(d, d));
        dir[k] = d * (1.0 / len);
        rhs[k] = rest - len;
        A[k][k] = w[k] + w[k + 1] + cs;
        if (k > 0) A[k][k - 1] = A[k - 1][k] = -w[k] * dot(dir[k - 1], dir[k]);
    }
    const auto lam = denseSolve(A, rhs);
    for (int k = 0; k < S; ++k) {
        p[k] = p[k] - dir[k] * (w[k] * lam[k]);
        p[k + 1] = p[k + 1] + dir[k] * (w[k + 1] * lam[k]);
    }
    return p;
}

bool finiteCloth(const ParticleSoA& p) {
    for (int i = 0; i < p.count; ++i)
        if (!std::isfinite(p.px[i]) || !std::isfinite(p.py[i]) || !std::isfinite(p.pz[i]) ||
            !std::isfinite(p.vx[i]) || !std::isfinite(p.vy[i]) || !std::isfinite(p.vz[i])) return false;
    return true;
}

uint64_t hashParticles(const ParticleSoA& p) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](float v) { uint32_t u; std::memcpy(&u, &v, 4); h = (h ^ u) * 1099511628211ull; };
    for (int i = 0; i < p.count; ++i) {
        mix(p.px[i]); mix(p.py[i]); mix(p.pz[i]); mix(p.vx[i]); mix(p.vy[i]); mix(p.vz[i]);
    }
    return h;
}

Cloth3DConfig hangConfig(int rows, int cols, int substeps) {
    Cloth3DConfig c;
    c.rows = rows; c.cols = cols;
    c.spacing = 1.0f / float(rows - 1);
    c.substeps = substeps; c.iterations = 2;
    c.enableCapsule = false; c.enableLRA = false;
    c.windX = c.windZ = 0.0f;
    return c;
}
} // namespace

int main() {
    std::printf("== test_banded_xpbd (S1 banded direct XPBD) backend=%s ==\n", bandedBackendName(true));
    const float dt = 1.0f / 60.0f;

    // 1. Kernel matches a dense double-precision solve.
    {
        const int N = 12;
        BandedChainBatch b(N);
        std::vector<std::vector<D3>> ref(3);
        for (int l = 0; l < 3; ++l) {
            const float rest = 0.1f + 0.01f * l, cs = 0.05f * (l + 1), cb = 0.5f * (l + 1);
            b.setLane(l, rest, cs, cb);
            std::vector<D3> p(N);
            std::vector<double> w(N);
            for (int i = 0; i < N; ++i) {
                const float x = 0.11f * i + 0.01f * std::sin(0.7f * i + l);
                const float y = 0.03f * std::cos(0.5f * i + 2 * l);
                const float z = 0.02f * std::sin(1.1f * i);
                const float wi = (i == 0 || (l == 2 && i == N - 1)) ? 0.0f : 1.0f + 0.1f * (i % 3);
                b.now[i].x.v[l] = x; b.now[i].y.v[l] = y; b.now[i].z.v[l] = z;
                b.invMass[i].v[l] = wi;
                p[i] = {x, y, z}; w[i] = wi;
            }
            ref[l] = referenceStep(p, w, rest, cs, cb);
        }
        b.old = b.now;
        BandedChainBatch s = b;
        b.factorBending(0.0f, true); b.solve(0.0f, true);
        s.factorBending(0.0f, false); s.solve(0.0f, false);
        double err = 0.0;
        bool same = true, pad = true;
        for (int i = 0; i < N; ++i) {
            for (int l = 0; l < 3; ++l) {
                err = std::max(err, std::fabs(b.now[i].x.v[l] - ref[l][i].x));
                err = std::max(err, std::fabs(b.now[i].y.v[l] - ref[l][i].y));
                err = std::max(err, std::fabs(b.now[i].z.v[l] - ref[l][i].z));
            }
            same = same && std::memcmp(&b.now[i], &s.now[i], sizeof(Lane4x3)) == 0;
            pad = pad && b.now[i].x.v[3] == 0.0f && b.now[i].y.v[3] == 0.0f && b.now[i].z.v[3] == 0.0f;
        }
        check("kernel: banded bend + stretch matches dense reference", err < 2e-5, "maxErr=" + f(err));
        check("kernel: SIMD path is bit-identical to scalar fallback", same);
        check("kernel: unused lane stays untouched", pad);
    }

    // 2. Compliant cloth and strand reproduce the analytic elongation.
    {
        BandedClothConfig c;
        c.rows = 17; c.cols = 10; c.width = 0.2f; c.height = 1.0f; c.substeps = 16;
        c.fabric.warpStiffness = 60.0f; c.fabric.shearStiffness = 0.1f; c.fabric.damping = 0.02f;
        BandedClothSim s(c);
        for (int i = 0; i < 60; ++i) s.step(1.0f / 30.0f);
        const double expect = c.fabric.areaDensity * 9.81 / (2.0 * 60.0);
        check("cloth: soft sheet elongation matches analytic value", std::fabs(s.maxDropStretch() / expect - 1.0) < 0.05,
              "got=" + f(s.maxDropStretch()) + " expected=" + f(expect));

        BandedStrandConfig sc;
        sc.count = 3; sc.nodes = 40; sc.length = 0.5f; sc.substeps = 16;
        sc.fiber.stretchStiffness = 0.05f; sc.fiber.damping = 0.02f;
        BandedStrandSim st(sc);
        for (int i = 0; i < 120; ++i) st.step(1.0f / 30.0f);
        float x, y, z;
        st.position(1, 39, x, y, z);
        const double grown = (sc.rootY - y) - sc.length;
        const double e2 = sc.fiber.linearDensity * 9.81 * 0.25 / 0.1;
        check("strand: soft strand elongation matches analytic value", std::fabs(grown / e2 - 1.0) < 0.05,
              "got=" + f(grown) + " expected=" + f(e2));
    }

    // 3. High-resolution hanging cloth at 2-4 substeps.
    for (int sub : {2, 3, 4}) {
        BandedClothConfig c;
        c.rows = 64; c.cols = 61; c.substeps = sub;
        BandedClothSim s(c);
        double peak = 0.0;
        for (int i = 0; i < 120; ++i) { s.step(dt); peak = std::max(peak, s.maxStretch()); }
        check(("cloth 64x61 hanging, " + std::to_string(sub) + " substeps: stretch < 1%").c_str(),
              peak < 0.01 && s.maxDropStretch() < 0.01 && finiteCloth(s.particles()),
              "peakEdge=" + pct(peak) + " finalEdge=" + pct(s.maxStretch()) + " drop=" + pct(s.maxDropStretch()));

        c.hangVertical = false;
        BandedClothSim sw(c);
        double pk2 = 0.0;
        for (int i = 0; i < 150; ++i) { sw.step(dt); pk2 = std::max(pk2, sw.maxStretch()); }
        check(("cloth 64x61 swing-down, " + std::to_string(sub) + " substeps: stretch < 1%").c_str(),
              pk2 < 0.01 && finiteCloth(sw.particles()),
              "peakEdge=" + pct(pk2) + " finalEdge=" + pct(sw.maxStretch()));
    }

    // 4. Cloth3DSim opt-in path versus the legacy solver.
    for (int sub : {2, 4}) {
        const Cloth3DConfig cfg = hangConfig(64, 64, sub);
        Cloth3DSim legacy(cfg, Capsule3Df{}), banded(cfg, Capsule3Df{});
        banded.enableBandedSolver();
        double pl = 0.0, pb = 0.0;
        for (int i = 0; i < 150; ++i) {
            legacy.step(dt); banded.step(dt);
            pl = std::max(pl, legacy.maxEdgeStretch());
            pb = std::max(pb, banded.maxEdgeStretch());
        }
        check(("Cloth3DSim banded 64x64, " + std::to_string(sub) + " substeps: stretch < 1%").c_str(),
              pb < 0.01 && banded.maxDropStretch() < 0.01 && finiteCloth(banded.particles()),
              "bandedPeak=" + pct(pb) + " bandedFinal=" + pct(banded.maxEdgeStretch()) +
              " legacyPeak=" + pct(pl) + " legacyFinal=" + pct(legacy.maxEdgeStretch()));
    }
    {
        Cloth3DConfig cfg = hangConfig(40, 40, 4);
        cfg.pinTopRow = false;
        Cloth3DSim c(cfg, Capsule3Df{});
        for (int r = 0; r < 40; ++r) c.pinVertex(r * 40);
        c.enableBandedSolver();
        double pk = 0.0;
        for (int i = 0; i < 120; ++i) { c.step(dt); pk = std::max(pk, c.maxEdgeStretch()); }
        check("Cloth3DSim banded with B2 runtime side pins: stretch < 1%", pk < 0.01 && finiteCloth(c.particles()),
              "peakEdge=" + pct(pk));
        Cloth3DSim copy = c;
        c.step(dt); copy.step(dt);
        check("Cloth3DSim banded copy stays identical", hashParticles(c.particles()) == hashParticles(copy.particles()));
        copy.disableBandedSolver();
        copy.step(dt);
        check("Cloth3DSim banded can be disabled again", !copy.bandedSolverEnabled() && finiteCloth(copy.particles()));
    }

    // 5. Hanging strands.
    for (int sub : {2, 3, 4}) {
        BandedStrandConfig sc;
        sc.count = 7; sc.nodes = 64; sc.length = 1.0f; sc.substeps = sub;
        BandedStrandSim st(sc);
        double pk = 0.0;
        for (int i = 0; i < 120; ++i) { st.step(dt); pk = std::max(pk, st.maxStretch()); }
        float x, y, z;
        st.position(3, 63, x, y, z);
        const double drop = (sc.rootY - y - sc.length) / sc.length;
        sc.hangVertical = false;
        BandedStrandSim sw(sc);
        double pk2 = 0.0;
        for (int i = 0; i < 150; ++i) { sw.step(dt); pk2 = std::max(pk2, sw.maxStretch()); }
        check(("strand 64 nodes, " + std::to_string(sub) + " substeps: stretch < 1%").c_str(),
              pk < 0.01 && pk2 < 0.01 && std::fabs(drop) < 0.01,
              "hangPeak=" + pct(pk) + " drop=" + pct(drop) + " swingPeak=" + pct(pk2));
    }
    for (const BandedFiber& fb : {BandedFiber::hair(), BandedFiber::ribbon()}) {
        BandedStrandConfig sc;
        sc.fiber = fb; sc.count = 5; sc.nodes = 48; sc.substeps = 2; sc.hangVertical = false;
        BandedStrandSim st(sc);
        double pk = 0.0;
        for (int i = 0; i < 120; ++i) { st.step(dt); pk = std::max(pk, st.maxStretch()); }
        check(("strand preset r=" + f(fb.radius) + " m: stretch < 1%").c_str(), pk < 0.01, "peak=" + pct(pk));
    }
    {
        // A strand behaves the same alone and inside a bundle.
        BandedStrandConfig sc;
        sc.count = 1; sc.nodes = 24; sc.hangVertical = false;
        BandedStrandSim one(sc);
        sc.count = 6;
        BandedStrandSim many(sc);
        for (int i = 0; i < 60; ++i) { one.step(dt); many.step(dt); }
        bool same = true;
        for (int n = 0; n < 24; ++n) {
            float a[3], b[3];
            one.position(0, n, a[0], a[1], a[2]);
            many.position(0, n, b[0], b[1], b[2]);
            same = same && std::memcmp(a, b, sizeof(a)) == 0;
        }
        check("strand: lanes are independent", same);
        many.unpin(0, 0);
        for (int i = 0; i < 20; ++i) many.step(dt);
        float x, y, z;
        many.position(0, 0, x, y, z);
        check("strand: released root falls", !many.isPinned(0, 0) && y < sc.rootY - 0.1f, "y=" + f(y));
    }

    // 6. Determinism across thread counts and SIMD/scalar parity.
    {
        WorkerPoolConfig wc;
        wc.threads = 4;
        WorkerPool pool(wc);
        auto clothRun = [&](WorkerPool* wp, bool neon) {
            BandedClothConfig c;
            c.rows = 37; c.cols = 29; c.hangVertical = false; c.gravityZ = 1.5f; c.useNeon = neon;
            BandedClothSim s(c);
            s.setWorkerPool(wp);
            for (int i = 0; i < 60; ++i) s.step(dt);
            return s.stateHash();
        };
        auto strandRun = [&](WorkerPool* wp, bool neon) {
            BandedStrandConfig c;
            c.count = 23; c.nodes = 32; c.hangVertical = false; c.gravityX = 2.0f; c.useNeon = neon;
            BandedStrandSim s(c);
            s.setWorkerPool(wp);
            for (int i = 0; i < 60; ++i) s.step(dt);
            return s.stateHash();
        };
        auto c3dRun = [&](WorkerPool* wp) {
            Cloth3DConfig c = hangConfig(33, 27, 4);
            c.windX = 1.0f;
            Cloth3DSim s(c, Capsule3Df{});
            s.pinVertex(0);
            s.enableBandedSolver();
            s.setBandedWorkerPool(wp);
            for (int i = 0; i < 60; ++i) s.step(dt);
            return hashParticles(s.particles());
        };
        const long long before = pool.parallelDispatches();
        const uint64_t c1 = clothRun(nullptr, true), c4 = clothRun(&pool, true);
        const uint64_t s1 = strandRun(nullptr, true), s4 = strandRun(&pool, true);
        const uint64_t k1 = c3dRun(nullptr), k4 = c3dRun(&pool);
        const long long dispatched = pool.parallelDispatches() - before;
        char hb[32];
        std::snprintf(hb, sizeof(hb), "%016llx", static_cast<unsigned long long>(c1));
        check("determinism: BandedClothSim 1 thread == 4 threads", c1 == c4 && dispatched > 0,
              std::string("hash=") + hb + " parallelDispatches=" + std::to_string(dispatched));
        std::snprintf(hb, sizeof(hb), "%016llx", static_cast<unsigned long long>(s1));
        check("determinism: BandedStrandSim 1 thread == 4 threads", s1 == s4, std::string("hash=") + hb);
        check("determinism: Cloth3DSim banded 1 thread == 4 threads", k1 == k4);
        check("parity: BandedStrandSim SIMD == scalar", strandRun(nullptr, false) == s1);
        check("parity: BandedClothSim SIMD == scalar", clothRun(nullptr, false) == c1);
    }

    // 7. No heap allocation in steady state.
    {
        BandedClothConfig c; c.rows = 24; c.cols = 24;
        BandedClothSim cloth(c);
        BandedStrandConfig sc; sc.count = 16;
        BandedStrandSim strand(sc);
        Cloth3DSim c3d(hangConfig(24, 24, 4), Capsule3Df{});
        c3d.enableBandedSolver();
        cloth.step(dt); strand.step(dt); c3d.step(dt);
        mphys_alloc::begin();
        for (int i = 0; i < 30; ++i) { cloth.step(dt); strand.step(dt); c3d.step(dt); }
        mphys_alloc::end();
        const long long allocs = mphys_alloc::count.load();
        check("steady state: zero heap allocations per frame", allocs == 0,
              mphys_alloc::kAvailable ? "allocs=" + std::to_string(allocs) : std::string("skipped under ASan"));
    }

    // 8. Robustness to degenerate input.
    {
        BandedStrandConfig sc; sc.count = 2; sc.nodes = 8;
        BandedStrandSim s(sc);
        for (int n = 0; n < 8; ++n) s.setPosition(0, n, 0, 1, 0);
        s.step(dt); s.step(0.0f); s.step(-1.0f);
        float x, y, z;
        s.position(0, 7, x, y, z);
        check("degenerate coincident strand stays finite", std::isfinite(x) && std::isfinite(y) && std::isfinite(z));
        BandedStrandConfig e; e.count = 0;
        BandedStrandSim empty(e);
        empty.step(dt);
        check("empty strand bundle is a no-op", empty.count() == 0 && empty.maxStretch() == 0.0);
        BandedClothConfig c; c.rows = 2; c.cols = 2;
        BandedClothSim tiny(c);
        for (int i = 0; i < 10; ++i) tiny.step(dt);
        check("2x2 cloth stays finite", finiteCloth(tiny.particles()));
    }

    // 9. PC timing against the B2 Cloth3DSim baseline on the same mesh and substeps.
    {
        auto timeIt = [&](bool banded) {
            Cloth3DConfig cfg;
            cfg.rows = 48; cfg.cols = 48; cfg.spacing = 0.02f;
            cfg.substeps = 4; cfg.iterations = 2; cfg.enableCapsule = false;
            Cloth3DSim c(cfg, Capsule3Df{});
            c.pinVertex(0); // enter the B2 extended step path
            if (banded) c.enableBandedSolver();
            for (int i = 0; i < 20; ++i) c.step(dt);
            double best = 1e30;
            for (int rep = 0; rep < 5; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 60; ++i) c.step(dt);
                const auto t1 = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count() / 60.0);
            }
            return best;
        };
        const double base = timeIt(false);
        const double band = timeIt(true);
        std::printf("  [INFO] host CPU frame time (48x48 cloth, 4 substeps, B2 path, 2 iterations): B2=%.2f us banded=%.2f us ratio=%.3f\n",
                    base, band, band / base);
#if defined(__SANITIZE_ADDRESS__)
        check("performance: timing check skipped under ASan", band > 0.0 && base > 0.0);
#else
        check("performance: banded frame time not above B2 baseline (+10% noise margin)", band <= base * 1.10,
              "ratio=" + f(band / base, "%.3f"));
#endif
    }

    std::printf("== %d / %d passed ==\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
