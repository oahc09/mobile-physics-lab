// F1: dual-resolution 3D Eulerian fire / smoke solver tests.
#include "mphys/dual_res_gas.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/test_framework.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {
std::atomic<bool> gTrack{false};
std::atomic<long long> gAllocs{0};
}  // namespace

#if !defined(__SANITIZE_ADDRESS__)
namespace {
void noteAlloc() {
    if (gTrack.load(std::memory_order_relaxed)) gAllocs.fetch_add(1, std::memory_order_relaxed);
}
void* countedAlloc(std::size_t n) {
    noteAlloc();
    return std::malloc(n ? n : 1);
}
}  // namespace
void* operator new(std::size_t n) {
    void* p = countedAlloc(n);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    noteAlloc();
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(a), n ? n : 1) != 0) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
#endif

using namespace mphys;

namespace {

std::string hex(std::uint64_t h) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(h));
    return buf;
}

bool allFinite(const GasFieldView& v) {
    const std::size_t n = v.cellCount() * 4;
    for (std::size_t i = 0; i < n; ++i)
        if (!std::isfinite(v.data[i])) return false;
    return true;
}

DualResGasParams quietParams() {
    DualResGasParams p;
    p.sourcesEnabled = false;
    p.beamOn = 0.0f;
    p.confine = 0.0f;
    p.turbulence = 0.0f;
    p.subgrid = 0.0f;
    p.viscosity = 0.0f;
    return p;
}

}  // namespace

int main() {
    TestSuite suite("dual_res_gas");

    // ---- dimensions and ping-pong invariant
    {
        DualResGasSolver s;
        DualResGasDesc d;
        const bool ok = s.init(d);
        suite.check("init 64^3", ok);
        suite.check("dual-res dimensions: gas 64^3, vel/prs 32^3",
                    s.nx() == 64 && s.ny() == 64 && s.nz() == 64 && s.velNx() == 32 && s.velNy() == 32 && s.velNz() == 32,
                    "gas cells " + std::to_string(s.gasView().cellCount()) + ", vel cells " +
                        std::to_string(s.velView().cellCount()));
        suite.check("half-res voxel count is 1/8", s.gasView().cellCount() == 8 * s.velView().cellCount());
        bool idx0 = true;
        for (int i = 0; i < 20; ++i) {
            s.step();
            idx0 = idx0 && s.activeGasIndex() == 0 && s.activeVelIndex() == 0 && s.activePrsIndex() == 0;
        }
        suite.check("active buffers stay at index 0 after every step", idx0);
        DualResGasDesc bad;
        bad.nx = 62;
        DualResGasSolver b;
        suite.check("rejects non-multiple-of-4 resolution", !b.init(bad));
        DualResGasParams odd;
        odd.jacobiIterations = 15;
        DualResGasSolver o;
        o.init(d, odd);
        suite.check("odd Jacobi count rounded up to even (ping-pong lands in prs[0])", o.effectiveJacobiIterations() == 16);
    }

    // ---- divergence reduction and warm start
    {
        DualResGasDesc d;
        d.nx = d.ny = d.nz = 32;
        auto run = [&](float warm, std::vector<double>& before, std::vector<double>& after, int frames) {
            DualResGasSolver s;
            DualResGasParams p;  // full demo sources: jet hitting the shield
            p.warmStart = warm;
            s.init(d, p);
            s.setCollectDivergence(true);
            for (int i = 0; i < frames; ++i) {
                s.step();
                before.push_back(s.lastDivergence().beforeProjection);
                after.push_back(s.lastDivergence().afterProjection);
            }
            return s.stateHash();
        };
        std::vector<double> wb, wa, cb, ca;
        run(0.96f, wb, wa, 60);
        run(0.0f, cb, ca, 60);
        double sumB = 0, sumA = 0, sumBc = 0, sumAc = 0;
        int reduced = 0;
        for (int i = 10; i < 60; ++i) {
            sumB += wb[i];
            sumA += wa[i];
            sumBc += cb[i];
            sumAc += ca[i];
            if (wa[i] < wb[i]) ++reduced;
        }
        const double ratio = sumA / sumB;
        std::printf("  [metric] divergence RMS before/after projection (frames 10..59, warm 0.96): %.5f -> %.5f (ratio %.4f), reduced in %d/50 frames\n",
                    sumB / 50, sumA / 50, ratio, reduced);
        std::printf("  [metric] cold start residual after projection (frames 10..59): %.5f vs warm %.5f; before %.5f vs %.5f\n",
                    sumAc / 50, sumA / 50, sumBc / 50, sumB / 50);
        suite.check("projection reduces velocity divergence", ratio < 0.8 && reduced >= 45,
                    "mean ratio " + fmtDouble(ratio, 4));

        // Same smooth divergent field, same Jacobi count. Warm start begins from the pressure a
        // well-converged solve of this field produced on the previous projection (0.96 * prsPrev).
        auto setup = [&](DualResGasSolver& s) {
            DualResGasParams p = quietParams();
            s.init(d, p);
            for (int z = 0; z < s.velNz(); ++z)
                for (int y = 0; y < s.velNy(); ++y)
                    for (int x = 0; x < s.velNx(); ++x) {
                        const GasVec3 w = s.velCellWorld(x, y, z);
                        s.setVelocity(x, y, z, 2.0f * std::sin(0.3f * w.x), 1.5f * std::sin(0.4f * w.y),
                                      std::cos(0.5f * w.z));
                    }
        };
        std::vector<float> vel0, prsConv;
        {
            DualResGasSolver s;
            setup(s);
            const auto vv = s.velView();
            vel0.assign(vv.data, vv.data + vv.cellCount() * 4);
            s.projectOnly(0.0f, 400);
            const auto pv = s.prsView();
            prsConv.assign(pv.data, pv.data + pv.cellCount() * 4);
        }
        auto trial = [&](bool warm, int iters) {
            DualResGasSolver s;
            setup(s);
            for (int z = 0; z < s.velNz(); ++z)
                for (int y = 0; y < s.velNy(); ++y)
                    for (int x = 0; x < s.velNx(); ++x) {
                        const std::size_t o = (std::size_t(z) * s.velNy() + y) * s.velNx() + x;
                        s.setVelocity(x, y, z, vel0[o * 4], vel0[o * 4 + 1], vel0[o * 4 + 2]);
                        if (warm) s.setPressure(x, y, z, prsConv[o * 4]);
                    }
            return s.projectOnly(warm ? 0.96f : 0.0f, iters);
        };
        const double warm8 = trial(true, 8), cold8 = trial(false, 8);
        const double warm16 = trial(true, 16), cold16 = trial(false, 16);
        std::printf("  [metric] warm-start residual (smooth divergent field): 8 Jacobi warm %.6f cold %.6f; 16 Jacobi warm %.6f cold %.6f\n",
                    warm8, cold8, warm16, cold16);
        suite.check("warm start (0.96) gives lower residual than cold start at equal iterations",
                    warm8 < cold8 && warm16 < cold16,
                    "8: " + fmtDouble(warm8, 6) + " vs " + fmtDouble(cold8, 6) + ", 16: " + fmtDouble(warm16, 6) + " vs " +
                        fmtDouble(cold16, 6));
    }

    // ---- free-slip boundaries
    {
        DualResGasDesc d;
        d.nx = d.ny = d.nz = 48;
        DualResGasSolver s;
        DualResGasParams p = quietParams();
        p.jacobiIterations = 60;
        s.init(d, p);
        // Uniform flow toward -x into the sphere; step with the jet, wind and confinement off so only
        // the shield skin, advection and projection act.
        s.params().sourcesEnabled = true;
        s.params().beamOn = 0.0f;
        s.params().wind = 0.0f;
        s.params().drag = 0.0f;
        s.params().push = 0.0f;
        s.params().buoyancy = 0.0f;
        s.params().jacobiIterations = 16;
        for (int z = 0; z < s.velNz(); ++z)
            for (int y = 0; y < s.velNy(); ++y)
                for (int x = 0; x < s.velNx(); ++x) s.setVelocity(x, y, z, -6.0f, 0.0f, 0.0f);
        for (int i = 0; i < 30; ++i) s.step();

        double insideMax = 0.0;
        int insideCount = 0;
        double radialNear = 0.0, tangNear = 0.0;
        int nearCount = 0;
        double sideSpeed = 0.0;
        int sideCount = 0;
        double floorMin = 1e9;
        for (int z = 0; z < s.velNz(); ++z)
            for (int y = 0; y < s.velNy(); ++y)
                for (int x = 0; x < s.velNx(); ++x) {
                    const GasVec3 w = s.velCellWorld(x, y, z);
                    const float* v = s.velView().at(x, y, z);
                    const float dx = w.x - p.shieldC.x, dy = w.y - p.shieldC.y, dz = w.z - p.shieldC.z;
                    const float r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double speed = std::sqrt(double(v[0]) * v[0] + double(v[1]) * v[1] + double(v[2]) * v[2]);
                    if (r < p.shieldR) {
                        insideMax = std::max(insideMax, speed);
                        ++insideCount;
                    } else if (r < p.shieldR + 1.5f * s.velCellSize()) {
                        const double radial = (v[0] * dx + v[1] * dy + v[2] * dz) / r;
                        radialNear += std::fabs(radial);
                        tangNear += std::sqrt(std::max(0.0, speed * speed - radial * radial));
                        ++nearCount;
                        if (std::fabs(dx) < 0.5f * r) {  // beside the sphere: flow should pass around it
                            sideSpeed += std::sqrt(double(v[1]) * v[1] + double(v[2]) * v[2]);
                            ++sideCount;
                        }
                    }
                    if (y == 0) floorMin = std::min(floorMin, double(v[1]));
                }
        const double mr = radialNear / std::max(1, nearCount), mt = tangNear / std::max(1, nearCount);
        std::printf("  [metric] sphere: inside cells %d max speed %.3e; shell cells %d mean |radial| %.4f mean tangential %.4f; side cells %d mean transverse speed %.4f\n",
                    insideCount, insideMax, nearCount, mr, mt, sideCount, sideSpeed / std::max(1, sideCount));
        suite.check("no flow inside the spherical barrier", insideCount > 0 && insideMax < 1e-6,
                    "max speed " + fmtDouble(insideMax, 8));
        suite.check("flow wraps tangentially around the sphere (shell |radial| < 0.4 * tangential)",
                    nearCount > 0 && mr < 0.4 * mt, "radial " + fmtDouble(mr, 4) + " tangential " + fmtDouble(mt, 4));
        suite.check("floor: vertical velocity never points into the floor", floorMin >= 0.0,
                    "min vy " + fmtDouble(floorMin, 6));

        // Open boundary: Dirichlet p = 0 outside the open faces. Checked on the demo jet scene, where the
        // interior pressure is large; the outermost open-face cells must stay far below the interior peak.
        {
            DualResGasSolver o;
            o.init(d);
            for (int i = 0; i < 60; ++i) o.step();
            double openMax = 0, interiorMax = 0;
            const auto pv2 = o.prsView();
            for (int z = 0; z < pv2.nz; ++z)
                for (int y = 0; y < pv2.ny; ++y)
                    for (int x = 0; x < pv2.nx; ++x) {
                        const double ap = std::fabs(double(pv2.at(x, y, z)[0]));
                        const bool open = x == 0 || x == pv2.nx - 1 || z == 0 || z == pv2.nz - 1 || y == pv2.ny - 1;
                        if (open) openMax = std::max(openMax, ap);
                        else interiorMax = std::max(interiorMax, ap);
                    }
        std::printf("  [metric] demo pressure |p| max: open faces %.5f, interior %.5f\n", openMax, interiorMax);
        suite.check("open boundary pressure stays well below interior pressure", interiorMax > 0 && openMax < 0.5 * interiorMax,
                    "open " + fmtDouble(openMax, 5) + " interior " + fmtDouble(interiorMax, 5));
        }
    }

    // ---- hybrid advection: MacCormack sharpness and clamp
    {
        DualResGasDesc d;
        d.nx = d.ny = d.nz = 48;
        auto peakAfter = [&](bool mc, double& peak, double& mass, double& lo, double& hi, bool& bounded) {
            DualResGasSolver s;
            DualResGasParams p = quietParams();
            p.macCormack = mc;
            p.jacobiIterations = 8;
            s.init(d, p);
            // Uniform upward + sideways flow, and a narrow Gaussian blob of soot.
            for (int z = 0; z < s.velNz(); ++z)
                for (int y = 0; y < s.velNy(); ++y)
                    for (int x = 0; x < s.velNx(); ++x) s.setVelocity(x, y, z, 1.5f, 2.0f, 0.7f);
            const GasVec3 c0{2.0f, 3.0f, 0.0f};
            for (int z = 0; z < s.nz(); ++z)
                for (int y = 0; y < s.ny(); ++y)
                    for (int x = 0; x < s.nx(); ++x) {
                        const GasVec3 w = s.gasCellWorld(x, y, z);
                        const float r2 = (w.x - c0.x) * (w.x - c0.x) + (w.y - c0.y) * (w.y - c0.y) + (w.z - c0.z) * (w.z - c0.z);
                        s.setGas(x, y, z, 0.0f, std::exp(-r2 / (2.0f * 0.35f * 0.35f)), 0.0f, 0.0f);
                    }
            for (int i = 0; i < 40; ++i) s.step();
            peak = 0;
            mass = 0;
            lo = 1e9;
            hi = -1e9;
            const auto g = s.gasView();
            for (std::size_t i = 0; i < g.cellCount(); ++i) {
                const double v = g.data[i * 4 + 1];
                peak = std::max(peak, v);
                mass += v;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            bounded = lo >= -1e-6 && hi <= 1.0 + 1e-5;
        };
        double pm, mm, lm, hm, ps, ms, ls, hs;
        bool bm, bs;
        peakAfter(true, pm, mm, lm, hm, bm);
        peakAfter(false, ps, ms, ls, hs, bs);
        std::printf("  [metric] soot blob peak after 40 frames: MacCormack %.4f, semi-Lagrangian %.4f (initial 1.0); mass %.2f vs %.2f\n",
                    pm, ps, mm, ms);
        suite.check("MacCormack keeps a sharper scalar peak than semi-Lagrangian", pm > ps * 1.05,
                    "MC " + fmtDouble(pm, 4) + " vs SL " + fmtDouble(ps, 4));
        suite.check("MacCormack stays within the source bounds (no overshoot)", bm,
                    "range [" + fmtDouble(lm, 6) + ", " + fmtDouble(hm, 6) + "]");

        // Baked flow texture is divergence free.
        DualResGasSolver s;
        s.init(d);
        const auto& f = s.bakedFlow();
        const int n = s.flowSize();
        auto at = [&](int x, int y, int z, int c) {
            x = (x + n) % n; y = (y + n) % n; z = (z + n) % n;
            return double(f[(std::size_t(z) * n + y) * n * 3 + std::size_t(x) * 3 + c]);
        };
        double maxDiv = 0, sumDiv2 = 0, maxMag = 0;
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    const double dv = (at(x + 1, y, z, 0) - at(x - 1, y, z, 0) + at(x, y + 1, z, 1) - at(x, y - 1, z, 1) +
                                       at(x, y, z + 1, 2) - at(x, y, z - 1, 2)) * 0.5;
                    maxDiv = std::max(maxDiv, std::fabs(dv));
                    sumDiv2 += dv * dv;
                    maxMag = std::max(maxMag, std::fabs(at(x, y, z, 0)) + std::fabs(at(x, y, z, 1)) + std::fabs(at(x, y, z, 2)));
                }
        const double rms = std::sqrt(sumDiv2 / (double(n) * n * n));
        std::printf("  [metric] baked flow divergence (per cell): max %.5f, rms %.5f, max |v|_1 %.3f\n", maxDiv, rms, maxMag);
        suite.check("pre-baked flow.js turbulence is divergence free (|div| small vs |v|)", maxMag > 0.1 && maxDiv < 0.05 * maxMag,
                    "max div " + fmtDouble(maxDiv, 5));
    }

    // ---- fire-to-smoke thermodynamics
    {
        DualResGasDesc d;
        d.nx = 64; d.ny = 32; d.nz = 32;
        DualResGasSolver s;
        s.init(d);
        double sootEarly = 0, tempEarly = 0;
        bool finite = true, bounded = true;
        double sootLate = 0, tempLate = 0;
        for (int i = 0; i < 240; ++i) {
            s.step();
            const auto g = s.gasView();
            finite = finite && allFinite(g) && allFinite(s.velView()) && allFinite(s.prsView());
            double soot = 0, temp = 0;
            for (std::size_t c = 0; c < g.cellCount(); ++c) {
                temp += g.data[c * 4];
                soot += g.data[c * 4 + 1];
                bounded = bounded && g.data[c * 4] >= 0 && g.data[c * 4] <= 4 && g.data[c * 4 + 1] >= 0 &&
                          g.data[c * 4 + 1] <= 4 && g.data[c * 4 + 3] >= 0 && g.data[c * 4 + 3] <= 1;
            }
            if (i == 29) { sootEarly = soot; tempEarly = temp; }
            if (i == 239) { sootLate = soot; tempLate = temp; }
        }
        std::printf("  [metric] thermodynamics: total T frame 30 %.2f -> frame 240 %.2f; total soot %.2f -> %.2f\n", tempEarly,
                    tempLate, sootEarly, sootLate);
        suite.check("fire produces soot/smoke over time", sootLate > 0 && sootEarly > 0);
        suite.check("240-frame demo run stays finite and bounded", finite && bounded);

        // Hostile parameters.
        DualResGasSolver h;
        DualResGasParams hp;
        h.init(d, hp);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const float dts[] = {nan, inf, -1.0f, 0.0f, 100.0f, 1.0f / 60.0f};
        bool hf = true;
        for (int i = 0; i < 60; ++i) {
            h.params().dt = dts[i % 6];
            h.params().warmStart = (i % 7 == 0) ? nan : 0.96f;
            h.params().jacobiIterations = (i % 5) - 2;
            h.step();
            h.params().dt = 1.0f / 60.0f;
            hf = hf && allFinite(h.gasView()) && allFinite(h.velView()) && allFinite(h.prsView());
        }
        suite.check("hostile dt / warm-start / Jacobi params never produce NaN or Inf", hf);
    }

    // ---- determinism
    std::uint64_t hashes[3] = {0, 0, 0};
    {
        DualResGasDesc d;
        auto run = [&](int threads) {
            DualResGasSolver s;
            s.init(d);
            WorkerPoolConfig cfg;
            cfg.threads = threads;
            WorkerPool pool(cfg);
            for (int i = 0; i < 45; ++i) s.step(threads > 1 ? &pool : nullptr);
            return s.stateHash();
        };
        hashes[0] = run(1);
        const std::uint64_t again = run(1);
        hashes[1] = run(2);
        hashes[2] = run(4);
        std::printf("  [metric] stateHash 1T %s (repeat %s) 2T %s 4T %s\n", hex(hashes[0]).c_str(), hex(again).c_str(),
                    hex(hashes[1]).c_str(), hex(hashes[2]).c_str());
        suite.check("repeated runs are bit-identical", hashes[0] == again);
        suite.check("1T == 2T == 4T bit-identical stateHash", hashes[0] == hashes[1] && hashes[0] == hashes[2]);
    }

    // ---- steady-state allocations
    {
        DualResGasSolver s;
        s.init(DualResGasDesc{});
        WorkerPoolConfig cfg;
        cfg.threads = 4;
        WorkerPool pool(cfg);
        for (int i = 0; i < 5; ++i) s.step(&pool);
#if !defined(__SANITIZE_ADDRESS__)
        gAllocs.store(0);
        gTrack.store(true);
        for (int i = 0; i < 30; ++i) s.step(&pool);
        for (int i = 0; i < 30; ++i) s.step(nullptr);
        gTrack.store(false);
        const long long n = gAllocs.load();
        suite.check("steady-state step performs 0 heap allocations", n == 0, "allocations " + std::to_string(n));
#else
        suite.check("steady-state allocation check skipped under ASan (allocator replaced)", true);
#endif
    }

    // ---- benchmark (PC x86_64)
    {
        DualResGasDesc d;
        auto bench = [&](int threads) {
            DualResGasSolver s;
            s.init(d);
            WorkerPoolConfig cfg;
            cfg.threads = threads;
            WorkerPool pool(cfg);
            for (int i = 0; i < 5; ++i) s.step(threads > 1 ? &pool : nullptr);
            const auto t0 = std::chrono::steady_clock::now();
            const int N = 30;
            for (int i = 0; i < N; ++i) s.step(threads > 1 ? &pool : nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / N;
        };
        const double t1 = bench(1);
        const double t4 = bench(4);
        DualResGasSolver s;
        s.init(d);
        double half = 0, full = 0;
        s.benchmarkPressure(16, 10, half, full);
        std::printf("  [bench][PC x86_64] 64x64x64 gas / 32x32x32 vel+prs, 16 Jacobi: 1T %.3f ms/step, 4T %.3f ms/step\n", t1, t4);
        std::printf("  [bench][PC x86_64] one Jacobi sweep: half-res %.4f ms, full-res %.4f ms, ratio %.2fx\n", half, full,
                    full / std::max(half, 1e-9));
        suite.check("half-resolution pressure sweep is cheaper than full resolution", half < full);
    }

    std::printf("dual_res_gas: %d/%d passed\n", suite.passedCount(), suite.totalCount());
    return suite.allPassed() ? 0 : 1;
}
