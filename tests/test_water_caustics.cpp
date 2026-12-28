// S6 zero-copy water surface / bed export views and CPU caustics operator tests.
#include "../tools/alloc_counter.hpp"

#include "mphys/heightfield_ccd.hpp"
#include "mphys/shallow_water.hpp"
#include "mphys/water_caustics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
std::string fmt(double v, const char* f = "%.5g") {
    char b[64];
    std::snprintf(b, sizeof(b), f, v);
    return b;
}
using namespace mphys;
using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
const float kNaN = std::numeric_limits<float>::quiet_NaN();
const float kInf = std::numeric_limits<float>::infinity();
constexpr double kTau = 6.283185307179586;

// Reference wave of symplect3d caustics tests: amplitude 4 mm, wavelength 32 cm along x.
float waveH(double x, double) { return float(0.004 * std::cos(kTau / 0.32 * x)); }

struct Stats {
    double maxDev = 0, minV = 1e30, maxV = -1e30, mean = 0;
    bool finiteNonNeg = true;
};
Stats interiorStats(const CausticsReadView& v, int margin) {
    Stats s;
    double sum = 0;
    int cnt = 0;
    for (int j = margin; j < v.depth - margin; ++j) {
        for (int i = margin; i < v.width - margin; ++i) {
            const float x = v.intensity[static_cast<std::size_t>(j) * v.width + i];
            if (!std::isfinite(x) || x < 0.0f) s.finiteNonNeg = false;
            s.maxDev = std::max(s.maxDev, std::fabs(double(x) - 1.0));
            s.minV = std::min(s.minV, double(x));
            s.maxV = std::max(s.maxV, double(x));
            sum += x;
            ++cnt;
        }
    }
    s.mean = cnt ? sum / cnt : 0.0;
    return s;
}

HeightfieldCCD makeField(double ox, double oz, double cell, int nx, int nz, float (*fn)(double, double)) {
    HeightfieldCCD f;
    f.initialize(ox, oz, cell, nx, nz, [&](double x, double z) { return fn(x, z); });
    return f;
}
float zeroH(double, double) { return 0.0f; }
} // namespace

int main() {
    std::printf("== S6 water surface export views + CPU caustics ==\n");

    // ------------------------------------------------------------------
    // 1. Zero-copy read-only views
    // ------------------------------------------------------------------
    std::printf("-- zero-copy views --\n");
    {
        HeightfieldCCD water = makeField(-0.3, 0.2, 0.01, 65, 65, waveH);
        HeightfieldCCD bed;
        bed.initialize(-0.3, 0.2, 0.01, 65, 65, [](double x, double) { return float(-0.8 + 0.1 * x); });
        HeightfieldReadView hv = heightfieldReadView(water);
        check("HeightfieldCCD view points at the internal height array", hv.data == water.heights().data() &&
              hv.width == 65 && hv.depth == 65 && hv.stride == 65 && hv.originX == -0.3 && hv.originZ == 0.2);

        WaterSurfaceExport ex;
        check("bind S4 heightfield", ex.bindHeightfield(water));
        check("bind S4 bed", ex.setBed(bed));
        WaterSurfaceReadView v = ex.view();
        check("surfaceHeights is zero-copy (pointer identity with HeightfieldCCD)",
              v.surfaceHeights.data == water.heights().data());
        check("bedHeights is zero-copy (pointer identity with bed HeightfieldCCD)",
              v.bedHeights.data == bed.heights().data() && v.hasBedGrid());
        const float* gx = v.gradientX;
        const float* ny = v.normalY;
        // Gradient correctness: wave slope -0.004 k sin(kx) at interior samples.
        double maxErr = 0;
        const double k = kTau / 0.32;
        for (int j = 1; j < 64; ++j)
            for (int i = 1; i < 64; ++i) {
                const double x = -0.3 + i * 0.01;
                const double expect = -0.004 * k * std::sin(k * x);
                maxErr = std::max(maxErr, std::fabs(v.gradientX[j * 65 + i] - expect));
                const double len = std::sqrt(double(v.normalX[j * 65 + i]) * v.normalX[j * 65 + i] +
                                             double(v.normalY[j * 65 + i]) * v.normalY[j * 65 + i] +
                                             double(v.normalZ[j * 65 + i]) * v.normalZ[j * 65 + i]);
                maxErr = std::max(maxErr, std::fabs(len - 1.0) * 0.01);
            }
        check("gradient matches analytic wave slope (central differences)", maxErr < 1e-3, "max err " + fmt(maxErr));
        water.updateHeights([](double x, double z) { return float(0.01 * std::sin(3.0 * x + z)); });
        check("refresh after dynamic height update", ex.refresh());
        WaterSurfaceReadView v2 = ex.view();
        check("derived buffers keep their address across refreshes (in-place update)",
              v2.gradientX == gx && v2.normalY == ny && v2.surfaceHeights.data == water.heights().data());
        check("gradient changed with the surface", std::fabs(v2.gradientX[33 * 65 + 10]) > 0.0);

        // ShallowWater2D bridge (double -> preallocated float32 copy).
        ShallowWaterConfig sc;
        sc.nx = 48;
        sc.ny = 40;
        sc.dx = 0.05;
        ShallowWater2D sw(sc);
        sw.addDrop(20, 20, 4.0, 0.3);
        WaterSurfaceExport se;
        check("bind ShallowWater2D", se.bindShallowWater(sw));
        WaterSurfaceReadView sv = se.view();
        const float* copyPtr = sv.surfaceHeights.data;
        bool same = sv.surfaceHeights.width == 48 && sv.surfaceHeights.depth == 40;
        for (int j = 0; j < 40 && same; ++j)
            for (int i = 0; i < 48; ++i)
                if (sv.surfaceHeights.at(i, j) != float(sw.height()[static_cast<std::size_t>(j) * 48 + i])) same = false;
        check("ShallowWater2D float32 export matches its double heights", same);
        sw.step(0.005);
        check("refresh ShallowWater2D export", se.refresh());
        check("ShallowWater2D export buffer is stable (zero-copy view of the preallocated copy)",
              se.view().surfaceHeights.data == copyPtr);
        check("constant bed exposed when no bed grid is set", !se.view().hasBedGrid());
    }

    // ------------------------------------------------------------------
    // 2. Calm water: ratio normalization removes grid Moire
    // ------------------------------------------------------------------
    std::printf("-- calm water --\n");
    {
        struct Case { Vec3 sun; double bedSlope; double cell; const char* name; };
        const Case cases[] = {
            {Vec3{0.0, 1.0, 0.0}, 0.0, 0.01, "overhead sun, flat bed"},
            {Vec3{0.4, 0.8, 0.2}, 0.0, 0.01, "oblique sun, flat bed"},
            {Vec3{0.788, 0.1736, 0.591}, 0.0, 0.0137, "low sun (10 deg), flat bed, non-integer cell"},
            {Vec3{0.4, 0.8, 0.2}, 0.2, 0.0137, "oblique sun, tilted bed, non-integer cell"},
            {Vec3{0.788, 0.1736, 0.591}, -0.15, 0.01, "low sun, tilted bed"},
        };
        for (const Case& c : cases) {
            HeightfieldCCD water = makeField(-0.3, 0.2, 0.01, 65, 65, zeroH);
            WaterSurfaceExport ex;
            ex.bindHeightfield(water);
            ex.setConstantBed(-0.6f);
            // Tilted bed on the export grid.
            std::vector<float> bed(65 * 65);
            for (int j = 0; j < 65; ++j)
                for (int i = 0; i < 65; ++i) bed[j * 65 + i] = float(-0.6 + c.bedSlope * (-0.3 + i * 0.01));
            if (c.bedSlope != 0.0) ex.setBed(bed.data());
            CausticsConfig cc;
            cc.originX = -0.3;
            cc.originZ = 0.2;
            cc.cellSize = c.cell;
            cc.width = 46;
            cc.depth = 46;
            cc.sunDirection = c.sun;
            cc.threads = 4;
            CausticsFieldCPU cf;
            const bool cfgOk = cf.configure(cc);
            const bool ok = cfgOk && cf.evaluate(ex.view());
            Stats s = interiorStats(cf.view(), 3);
            // Raw (un-normalized) calm accumulation shows the lattice pattern that the ratio removes.
            double rawDev = 0, rawMean = 0;
            for (float x : cf.calmSums()) rawMean += x;
            rawMean /= double(cf.calmSums().size());
            for (int j = 3; j < 43; ++j)
                for (int i = 3; i < 43; ++i)
                    rawDev = std::max(rawDev, std::fabs(cf.calmSums()[j * 46 + i] / rawMean - 1.0));
            check((std::string("calm water I_norm ~= 1: ") + c.name).c_str(), ok && s.maxDev < 1e-3,
                  "max |I-1| = " + fmt(s.maxDev, "%.3g") + ", raw calm map max dev " + fmt(rawDev, "%.3g"));
            std::printf("  METRIC calm [%s] max deviation from 1.0 = %.3g (un-normalized calm sum deviation %.3g)\n",
                        c.name, s.maxDev, rawDev);
        }
    }

    // ------------------------------------------------------------------
    // 3. Waves: focusing, dark troughs, mean near 1, thin-lens peak
    // ------------------------------------------------------------------
    std::printf("-- waves --\n");
    {
        HeightfieldCCD water;
        water.initialize(-0.3, 0.2, 0.01, 193, 65, [](double x, double) { return waveH(x, 0); });
        WaterSurfaceExport ex;
        ex.bindHeightfield(water);
        CausticsConfig cc;
        cc.originX = -0.3;
        cc.originZ = 0.2;
        cc.cellSize = 0.01;
        cc.width = 192;
        cc.depth = 64;
        cc.threads = 4;
        const double k = kTau / 0.32;
        const double curvature = 0.004 * k * k;
        for (double depth : {0.5, 0.8, 1.2}) {
            ex.setConstantBed(float(-depth));
            CausticsFieldCPU cf;
            cf.configure(cc);
            const bool ok = cf.evaluate(ex.view());
            Stats s = interiorStats(cf.view(), 2);
            const double focus = 1.0 / (1.0 - (1.0 - 1.0 / 1.333) * depth * curvature);
            check(("wave caustics evaluated, depth " + fmt(depth)).c_str(), ok && s.finiteNonNeg);
            if (depth >= 1.2) {
                check(("bright focal bands max > 1.3, depth " + fmt(depth)).c_str(), s.maxV > 1.3, "max " + fmt(s.maxV));
                check(("dark troughs min < 0.7, depth " + fmt(depth)).c_str(), s.minV < 0.7, "min " + fmt(s.minV));
            } else {
                check(("contrast grows with depth, depth " + fmt(depth)).c_str(), s.maxV > 1.2 && s.minV < 0.85,
                      "min " + fmt(s.minV) + " max " + fmt(s.maxV));
            }
            check(("mean intensity near 1, depth " + fmt(depth)).c_str(), std::fabs(s.mean - 1.0) < 0.02,
                  "mean " + fmt(s.mean, "%.6f"));
            check(("peak matches thin-lens focus within 5%, depth " + fmt(depth)).c_str(),
                  std::fabs(s.maxV / focus - 1.0) < 0.05, "peak " + fmt(s.maxV) + " lens " + fmt(focus));
            std::printf("  METRIC wave depth %.1f: min %.4f max %.4f mean %.6f (thin-lens %.4f)\n", depth, s.minV,
                        s.maxV, s.mean, focus);
        }
    }

    // ------------------------------------------------------------------
    // 4. Strip parallel determinism
    // ------------------------------------------------------------------
    std::printf("-- determinism --\n");
    {
        HeightfieldCCD water;
        water.initialize(-0.3, 0.2, 0.01, 129, 129, [](double x, double z) {
            return float(0.004 * std::cos(kTau / 0.32 * x) + 0.003 * std::sin(kTau / 0.21 * z + 0.7 * x));
        });
        HeightfieldCCD bed;
        bed.initialize(-0.3, 0.2, 0.01, 129, 129, [](double, double z) { return float(-0.6 + 0.1 * z); });
        WaterSurfaceExport ex;
        ex.bindHeightfield(water);
        ex.setBed(bed);
        CausticsConfig cc;
        cc.originX = -0.3;
        cc.originZ = 0.2;
        cc.cellSize = 0.01;
        cc.width = 128;
        cc.depth = 128;
        cc.sunDirection = Vec3{0.4, 0.8, 0.2};
        cc.threads = 4;
        CausticsFieldCPU cf;
        cf.configure(cc);
        cf.evaluate(ex.view(), 1);
        std::vector<float> one = cf.intensity();
        const int bands = cf.bandCount();
        bool allSame = true;
        for (int th : {2, 3, 4, 8}) {
            cf.invalidateCalmBaseline();
            cf.evaluate(ex.view(), th);
            const bool same = std::memcmp(one.data(), cf.intensity().data(), one.size() * sizeof(float)) == 0;
            allSame = allSame && same;
            check(("1 thread == " + std::to_string(th) + " threads bit-identical (memcmp == 0)").c_str(), same);
        }
        Stats s = interiorStats(cf.view(), 4);
        check("determinism scene has real caustic contrast", s.maxV > 1.3 && s.minV < 0.7,
              "min " + fmt(s.minV) + " max " + fmt(s.maxV));
        std::printf("  METRIC strip bands = %d, pool workers = %d, 1T==MT identical: %s\n", bands, cf.workerThreads(),
                    allSame ? "yes" : "no");

        // Repeated frames with cached calm baseline stay identical too.
        cf.evaluate(ex.view(), 4);
        std::vector<float> a = cf.intensity();
        const std::uint64_t updates = cf.calmBaselineUpdates();
        cf.evaluate(ex.view(), 1);
        check("cached calm baseline reused when bed/light/level unchanged", cf.calmBaselineUpdates() == updates);
        check("cached-baseline frame equals recomputed frame bit-for-bit",
              std::memcmp(a.data(), cf.intensity().data(), a.size() * sizeof(float)) == 0);
    }

    // ------------------------------------------------------------------
    // 5. Numerical robustness
    // ------------------------------------------------------------------
    std::printf("-- robustness --\n");
    {
        CausticsConfig cc;
        cc.originX = -0.3;
        cc.originZ = 0.2;
        cc.cellSize = 0.01;
        cc.width = 64;
        cc.depth = 64;
        cc.threads = 4;
        auto run = [&](const char* name, float (*fn)(double, double), float bedH, Vec3 sun, bool expectOk) {
            HeightfieldCCD water = makeField(-0.3, 0.2, 0.01, 65, 65, fn);
            WaterSurfaceExport ex;
            ex.bindHeightfield(water);
            ex.setConstantBed(bedH);
            CausticsConfig c = cc;
            c.sunDirection = sun;
            CausticsFieldCPU cf;
            const bool cfgOk = cf.configure(c);
            const bool ok = cfgOk && cf.evaluate(ex.view());
            Stats s = interiorStats(cf.view(), 0);
            check(name, cfgOk && s.finiteNonNeg && (ok || !expectOk),
                  std::string("evaluate ") + (ok ? "ok" : "rejected") + ", min " + fmt(s.minV) + " max " + fmt(s.maxV));
        };
        run("steep waves stay finite and non-negative",
            [](double x, double z) { return float(0.05 * std::sin(kTau / 0.12 * x) * std::cos(kTau / 0.15 * z)); },
            -0.5f, Vec3{0.3, 0.9, 0.1}, true);
        run("near-grazing sun (3 deg) stays finite and non-negative", waveH, -0.3f,
            Vec3{0.9986, 0.0523, 0.0}, false);
        run("dry bed above the water gives finite output", waveH, 0.1f, Vec3{0.4, 0.8, 0.2}, true);
        run("shallow bed just below the surface", waveH, -0.0045f, Vec3{0.4, 0.8, 0.2}, true);

        // Dry ground: waves over dry ground change nothing, ratio 1.
        {
            HeightfieldCCD water = makeField(-0.3, 0.2, 0.01, 65, 65, waveH);
            WaterSurfaceExport ex;
            ex.bindHeightfield(water);
            ex.setConstantBed(0.1f);
            CausticsFieldCPU cf;
            cc.sunDirection = Vec3{0.4, 0.8, 0.2};
            cf.configure(cc);
            cf.evaluate(ex.view());
            Stats s = interiorStats(cf.view(), 0);
            check("waves over dry ground leave the ratio at 1", s.maxDev < 1e-3, "max dev " + fmt(s.maxDev));
        }
        // NaN / Inf guards.
        {
            HeightfieldCCD water = makeField(-0.3, 0.2, 0.01, 65, 65, waveH);
            WaterSurfaceExport ex;
            ex.bindHeightfield(water);
            CausticsFieldCPU cf;
            cf.configure(cc);
            water.heights()[100] = kNaN;
            check("refresh rejects NaN heights and keeps previous gradients", !ex.refresh());
            water.heights()[100] = waveH(-0.3 + 35 * 0.01, 0.2 + 1 * 0.01);
            ex.refresh();
            water.heights()[200] = kInf;
            const bool ok = cf.evaluate(ex.view());
            Stats s = interiorStats(cf.view(), 0);
            check("Inf surface sample: finite non-negative output", s.finiteNonNeg, ok ? "ok" : "rejected");
            water.heights()[200] = 0.0f;
            WaterSurfaceReadView bad = ex.view();
            bad.surfaceHeights.data = nullptr;
            check("null view rejected, output filled with 1", !cf.evaluate(bad) && cf.view().minVal == 1.0f);
            CausticsConfig badCfg = cc;
            badCfg.sunDirection = Vec3{1.0, -0.1, 0.0};
            CausticsFieldCPU cf2;
            check("sun below horizon rejected at configure", !cf2.configure(badCfg));
            badCfg = cc;
            badCfg.ior = 0.5f;
            check("ior < 1 rejected at configure", !cf2.configure(badCfg));
            badCfg = cc;
            badCfg.sunDirection = Vec3{kNaN, 1.0, 0.0};
            check("NaN sun rejected at configure", !cf2.configure(badCfg));
            cf.configure(cc);
            check("setSunDirection rejects sun below horizon and keeps state",
                  !cf.setSunDirection(Vec3{0.0, -1.0, 0.0}) && cf.evaluate(ex.view()));
        }
    }

    // ------------------------------------------------------------------
    // 6. Zero steady-state allocations + timing
    // ------------------------------------------------------------------
    std::printf("-- allocations and timing (PC x86_64 GCC Release) --\n");
    for (int n : {128, 256}) {
        HeightfieldCCD water;
        water.initialize(0.0, 0.0, 1.0 / n, n + 1, n + 1, [](double x, double z) {
            return float(0.004 * std::cos(kTau / 0.32 * x * 4) + 0.002 * std::sin(kTau / 0.25 * z * 4));
        });
        WaterSurfaceExport ex;
        ex.bindHeightfield(water);
        ex.setConstantBed(-0.6f);
        CausticsConfig cc;
        cc.originX = 0.0;
        cc.originZ = 0.0;
        cc.cellSize = 1.0 / n;
        cc.width = n;
        cc.depth = n;
        cc.sunDirection = Vec3{0.4, 0.8, 0.2};
        cc.threads = 4;
        CausticsFieldCPU cf;
        cf.configure(cc);
        for (int f = 0; f < 3; ++f) {
            ex.refresh();
            cf.evaluate(ex.view());
        }
        long long allocs = -1;
        if (mphys_alloc::kAvailable) {
            mphys_alloc::begin();
            for (int f = 0; f < 10; ++f) {
                ex.refresh();
                WaterSurfaceReadView v = ex.view();
                cf.evaluate(v, 4);
                CausticsReadView cv = cf.view();
                HeightfieldReadView hv = heightfieldReadView(water);
                if (!cv.valid() || !hv.valid()) allocs = -2;
            }
            mphys_alloc::end();
            if (allocs != -2) allocs = mphys_alloc::count.load();
            check(("steady-state refresh + view export + caustics: 0 heap allocations (" + std::to_string(n) + ")").c_str(),
                  allocs == 0, "allocations = " + std::to_string(allocs));
        } else {
            check("steady-state allocation check skipped under ASan (allocator replaced)", true);
        }
        const int frames = 20;
        auto t0 = Clock::now();
        for (int f = 0; f < frames; ++f) ex.refresh();
        const double refreshMs = msSince(t0) / frames;
        t0 = Clock::now();
        for (int f = 0; f < frames; ++f) cf.evaluate(ex.view(), 1);
        const double c1 = msSince(t0) / frames;
        t0 = Clock::now();
        for (int f = 0; f < frames; ++f) cf.evaluate(ex.view(), 4);
        const double c4 = msSince(t0) / frames;
        std::printf("  METRIC PC x86_64 GCC Release %dx%d: gradient/normal refresh %.3f ms, caustics 1T %.3f ms, "
                    "caustics 4T %.3f ms, buffers %.2f MB, steady allocs %lld\n",
                    n, n, refreshMs, c1, c4, cf.bufferBytes() / 1048576.0, allocs);
    }

    std::printf("S6 water caustics: %d/%d checks passed\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
