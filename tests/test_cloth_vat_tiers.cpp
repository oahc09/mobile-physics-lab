#include "mphys_ext/vat/cloth_vat.hpp"
#include "mphys_ext/vat/vat_baker.hpp"

#include <atomic>
#include <chrono>
#include <limits>
#include <new>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// Counting allocator: proves VAT playback / LOD update do not allocate after setup.
namespace {
std::atomic<bool> g_trackAllocs{false};
std::atomic<size_t> g_allocCount{0};
} // namespace

#if !defined(__SANITIZE_ADDRESS__)
void* operator new(std::size_t sz) {
    if (g_trackAllocs.load(std::memory_order_relaxed)) g_allocCount.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
#endif

namespace {
int gPass = 0, gTotal = 0;
void check(const char* name, bool ok, const std::string& detail = "") {
    ++gTotal;
    if (ok) ++gPass;
    std::printf("  [%s] %s", ok ? "PASS" : "FAIL", name);
    if (!detail.empty()) std::printf(" | %s", detail.c_str());
    std::printf("\n");
}
std::string f(double v, int prec = 5) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.*g", prec, v);
    return b;
}

bool allFinite(const std::vector<mphys::Vec3>& v) {
    for (const auto& p : v)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
    return true;
}
double maxDist(const std::vector<mphys::Vec3>& a, const std::vector<mphys::Vec3>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, (a[i] - b[i]).len());
    return m;
}
} // namespace

int main() {
    using namespace mphys_ext;
    std::printf("== test_cloth_vat_tiers (B3 dense cloth 16-bit VAT + 3-tier LOD) ==\n");

    // 1. Small grid: analytic frames, quantization bound, binary round-trip, texture layout parity.
    {
        const int rows = 12, cols = 10, frames = 16;
        ClothVatBaker baker;
        baker.begin(rows, cols, 30.0, true);
        std::vector<std::vector<mphys::Vec3>> src;
        for (int k = 0; k < frames; ++k) {
            std::vector<mphys::Vec3> p(static_cast<size_t>(rows * cols));
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c)
                    p[static_cast<size_t>(r * cols + c)] = {0.03 * c + 0.002 * k, -0.05 * r, 0.08 * std::sin(0.4 * k + 0.3 * r) + 0.01 * c};
            baker.addFrame(p);
            src.push_back(p);
        }
        ClothVatClip clip = baker.bake(true);
        const auto e = measureClothVatError(clip, src);
        check("small: clip valid (12x10, 16 frames)", clip.valid() && clip.vertexCount == 120 && clip.frameCount == 16);
        check("small: max decode error within 16-bit Euclidean bound", e.samples == 120 * 16 && e.maxError <= e.boundEuclidean * (1.0 + 1e-9),
              "maxErr=" + f(e.maxError * 1000.0) + "mm bound=" + f(e.boundEuclidean * 1000.0) + "mm maxAxis=" + f(e.maxAxisError * 1000.0) + "mm");

        std::vector<uint8_t> bytes;
        const bool ser = serializeClothVat(clip, bytes);
        ClothVatClip loaded;
        std::string err;
        const bool de = deserializeClothVat(bytes.data(), bytes.size(), loaded, &err);
        bool same = de && loaded.posQ == clip.posQ && loaded.normalQ == clip.normalQ && loaded.vertexCount == clip.vertexCount &&
                    loaded.frameCount == clip.frameCount && loaded.loop == clip.loop &&
                    loaded.bboxMin.x == clip.bboxMin.x && loaded.bboxMax.z == clip.bboxMax.z && loaded.fps == clip.fps;
        check("small: binary serialize/deserialize round-trip is bit-exact", ser && same,
              "bytes=" + std::to_string(bytes.size()) + " payload=" + std::to_string(clip.payloadBytes()));
        ClothVatClip bad;
        const bool rej = !deserializeClothVat(bytes.data(), bytes.size() / 2, bad, &err);
        check("small: truncated binary rejected", rej, err);

        // Same quantized values as the existing VatBaker RGBA8 hi/lo texture layout.
        VatBakedData tex = clothVatToTextureData(clip);
        double maxDiff = 0.0;
        for (int fr = 0; fr < clip.frameCount; ++fr)
            for (int v = 0; v < clip.vertexCount; ++v)
                maxDiff = std::max(maxDiff, (VatBaker::decodeVatPosition(tex, v, fr, true) - decodeClothVatPosition(clip, fr, v)).len());
        check("small: hi/lo RGBA8 texture decode matches compact decode (shared 16-bit convention)", tex.valid() && maxDiff < 1e-12,
              "maxDiff=" + f(maxDiff));
    }

    // 2. Dense scarf bake: 96 x 78 = 7,488 vertices.
    DenseScarfBakeDesc desc;
    desc.frameCount = 24;
    DenseScarfBakeResult dense = bakeDenseScarfVat(desc);
    const auto de = measureClothVatError(dense.clip, dense.sourceFrames, &dense.sourceNormals);
    const auto seamClosed = measureClothVatLoopSeam(dense.clip);
    {
        DenseScarfBakeDesc rawDesc = desc;
        rawDesc.closeLoop = false;
        const auto raw = bakeDenseScarfVat(rawDesc);
        const auto seamRaw = measureClothVatLoopSeam(raw.clip);
        std::printf("  [INFO] dense bake: %d verts (%dx%d), %d frames @ %.0f fps, sim %.2fs (PC)\n",
                    dense.clip.vertexCount, dense.clip.rows, dense.clip.cols, dense.clip.frameCount, dense.clip.fps, dense.simSeconds);
        std::printf("  [INFO] VAT payload: positions %zu B (6 B/vert/frame) + normals %zu B = %zu B; binary file %zu B\n",
                    dense.clip.posQ.size() * 2, dense.clip.normalQ.size(), dense.clip.payloadBytes(), dense.clip.payloadBytes() + 88);
        std::printf("  [INFO] decode error: max %.5f mm, rms %.5f mm, max axis %.5f mm, axis bound %.5f mm, euclid bound %.5f mm, %.6f%% of AABB diagonal; max normal angle %.3f deg\n",
                    de.maxError * 1000, de.rmsError * 1000, de.maxAxisError * 1000, de.boundAxis * 1000, de.boundEuclidean * 1000, de.maxErrorPctDiag, de.maxNormalAngleDeg);
        std::printf("  [INFO] loop seam: raw max %.3f mm (ratio to max frame step %.2f) -> closed max %.3f mm, mean %.3f mm; typical step max %.3f mm, mean %.3f mm; ratio %.3f\n",
                    seamRaw.seamMax * 1000, seamRaw.seamToStepRatio, seamClosed.seamMax * 1000, seamClosed.seamMean * 1000,
                    seamClosed.typicalStepMax * 1000, seamClosed.typicalStepMean * 1000, seamClosed.seamToStepRatio);
        check("dense: 7,488 vertices baked", dense.clip.valid() && dense.clip.vertexCount == 7488 && dense.clip.rows == 96 && dense.clip.cols == 78 && dense.finite);
        check("dense: max decode error within 16-bit Euclidean bound", de.samples == size_t(7488) * 24 && de.maxError <= de.boundEuclidean * (1.0 + 1e-9),
              "maxErr=" + f(de.maxError * 1000.0) + "mm bound=" + f(de.boundEuclidean * 1000.0) + "mm");
        check("dense: normals baked and within 8-bit angular tolerance (< 1 deg)", dense.clip.hasNormals() && de.maxNormalAngleDeg < 1.0,
              "maxAngle=" + f(de.maxNormalAngleDeg) + "deg");
        check("dense: loop closure reduces seam below the largest frame-to-frame step",
              seamClosed.seamMax < seamRaw.seamMax && seamClosed.seamToStepRatio < 1.0,
              "raw=" + f(seamRaw.seamMax * 1000) + "mm closed=" + f(seamClosed.seamMax * 1000) + "mm ratio=" + f(seamClosed.seamToStepRatio));

        std::vector<uint8_t> bytes;
        serializeClothVat(dense.clip, bytes);
        ClothVatClip loaded;
        const bool ok = deserializeClothVat(bytes.data(), bytes.size(), loaded, nullptr);
        check("dense: binary round-trip bit-exact", ok && loaded.posQ == dense.clip.posQ && loaded.normalQ == dense.clip.normalQ,
              "fileBytes=" + std::to_string(bytes.size()));
    }

    // 3. Playback: interpolation, looping, clamping, finiteness, zero allocation, PC timing.
    {
        ClothVatPlayer player(dense.clip);
        const int V = dense.clip.vertexCount;
        std::vector<float> pos(static_cast<size_t>(V) * 3), nrm(static_cast<size_t>(V) * 3);
        const double dur = player.duration();
        check("playback: loop duration = frameCount / fps", std::fabs(dur - 24.0 / 30.0) < 1e-12, "dur=" + f(dur));

        // Exact frame time reproduces decoded frame.
        player.sample(5.0 / 30.0, pos.data(), V, nrm.data());
        double exact = 0.0;
        for (int v = 0; v < V; ++v) {
            const auto p = decodeClothVatPosition(dense.clip, 5, v);
            exact = std::max({exact, std::fabs(p.x - pos[3 * v]), std::fabs(p.y - pos[3 * v + 1]), std::fabs(p.z - pos[3 * v + 2])});
        }
        check("playback: integer frame time returns decoded frame", exact < 1e-6, "maxDiff=" + f(exact));

        // Halfway interpolation.
        player.sample(5.5 / 30.0, pos.data(), V, nullptr);
        double mid = 0.0;
        for (int v = 0; v < V; ++v) {
            const auto a = decodeClothVatPosition(dense.clip, 5, v);
            const auto b = decodeClothVatPosition(dense.clip, 6, v);
            const auto m = a + (b - a) * 0.5;
            mid = std::max({mid, std::fabs(m.x - pos[3 * v]), std::fabs(m.y - pos[3 * v + 1]), std::fabs(m.z - pos[3 * v + 2])});
        }
        check("playback: half-frame linear interpolation", mid < 1e-6, "maxDiff=" + f(mid));

        // Loop wrap: t = duration + x equals t = x; negative time wraps too.
        std::vector<float> p2(pos.size());
        player.sample(0.123, pos.data(), V, nrm.data());
        player.sample(0.123 + 3.0 * dur, p2.data(), V, nullptr);
        double wrap = 0.0;
        for (size_t i = 0; i < pos.size(); ++i) wrap = std::max(wrap, double(std::fabs(pos[i] - p2[i])));
        player.sample(0.123 - dur, p2.data(), V, nullptr);
        for (size_t i = 0; i < pos.size(); ++i) wrap = std::max(wrap, double(std::fabs(pos[i] - p2[i])));
        check("playback: looping wraps seamlessly across periods (incl. negative time)", wrap < 1e-5, "maxDiff=" + f(wrap));

        // Wrap interpolation between last frame and frame 0.
        int f0, f1; float a;
        player.locate(dur - 0.5 / 30.0, f0, f1, a);
        const bool wrapPair = f0 == 23 && f1 == 0 && std::fabs(a - 0.5f) < 1e-4f;
        player.sample(dur - 0.5 / 30.0, pos.data(), V, nullptr);
        double wl = 0.0;
        for (int v = 0; v < V; ++v) {
            const auto p = decodeClothVatPosition(dense.clip, 23, v);
            const auto q = decodeClothVatPosition(dense.clip, 0, v);
            const auto m = p + (q - p) * 0.5;
            wl = std::max({wl, std::fabs(m.x - pos[3 * v]), std::fabs(m.y - pos[3 * v + 1]), std::fabs(m.z - pos[3 * v + 2])});
        }
        check("playback: loop seam interpolates last frame -> frame 0", wrapPair && wl < 1e-6, "maxDiff=" + f(wl));

        // Clamped mode.
        player.setLoop(false);
        player.locate(100.0, f0, f1, a);
        const bool clampEnd = f0 == 23 && f1 == 23;
        player.locate(-5.0, f0, f1, a);
        const bool clampStart = f0 == 0 && a == 0.0f;
        player.locate(std::nan(""), f0, f1, a);
        const bool nanOk = f0 == 0;
        player.setLoop(true);
        player.locate(std::numeric_limits<double>::infinity(), f0, f1, a);
        const bool infOk = f0 == 0 && f1 == 1;
        check("playback: clamped mode holds ends; NaN/Inf time stays finite", clampEnd && clampStart && nanOk && infOk);

        bool finite = true;
        for (int i = 0; i < 600; ++i) {
            player.sample(i * 0.0137, pos.data(), V, nrm.data());
            for (float x : pos) finite = finite && std::isfinite(x);
            for (float x : nrm) finite = finite && std::isfinite(x);
        }
        check("playback: 600 samples finite (positions + normals)", finite);
        check("playback: rejects undersized output buffer", !player.sample(0.0, pos.data(), V - 1, nullptr));

#if !defined(__SANITIZE_ADDRESS__)
        g_allocCount.store(0);
        g_trackAllocs.store(true);
        for (int i = 0; i < 1000; ++i) player.sample(i / 120.0, pos.data(), V, nrm.data());
        g_trackAllocs.store(false);
        const size_t allocs = g_allocCount.load();
        check("playback: 1000 dense samples with zero heap allocations", allocs == 0, "allocs=" + std::to_string(allocs));
#else
        std::printf("  [SKIP] allocation counting disabled under ASan\n");
#endif

        // PC timing.
        const int iters = 2000;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) player.sample(i / 120.0, pos.data(), V, nullptr);
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) player.sample(i / 120.0, pos.data(), V, nrm.data());
        auto t2 = std::chrono::steady_clock::now();
        const double usPos = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        const double usBoth = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
        volatile float sink = pos[7] + nrm[7];
        (void)sink;
        std::printf("  [INFO] PC Linux x86_64 GCC -O2 VAT frame interpolation, 7,488 verts: positions %.2f us/sample, positions+normals %.2f us/sample (PC, NOT phone)\n",
                    usPos, usBoth);
        check("playback: PC timing measured", usPos > 0.0 && std::isfinite(usPos));
    }

    // 4. Three-tier LOD switching.
    {
        ClothLodConfig cfg;
        cfg.transitionSeconds = 0.25f;
        ClothLodSwitcher sw(cfg, dense.clip);
        check("lod: starts in RealTimeHigh", sw.tier() == ClothLodTier::RealTimeHigh && sw.vertexCount() == 7488);
        check("lod: device mapping High->RealTimeHigh, Mid->BakedVAT, Low->RealTimeLow",
              clothLodForDevice(ClothDeviceTier::High) == ClothLodTier::RealTimeHigh &&
              clothLodForDevice(ClothDeviceTier::Mid) == ClothLodTier::BakedVAT &&
              clothLodForDevice(ClothDeviceTier::Low) == ClothLodTier::RealTimeLow);
        check("lod: budget mapping picks affordable tier",
              clothLodForBudget(2.0f, 1.5f, 0.3f, 0.05f) == ClothLodTier::RealTimeHigh &&
              clothLodForBudget(0.5f, 1.5f, 0.3f, 0.05f) == ClothLodTier::BakedVAT &&
              clothLodForBudget(0.1f, 1.5f, 0.3f, 0.05f) == ClothLodTier::RealTimeLow);

        for (int i = 0; i < 60; ++i) sw.update(1.f / 60);

        const ClothLodTier seq[] = {ClothLodTier::BakedVAT, ClothLodTier::RealTimeLow, ClothLodTier::RealTimeHigh,
                                    ClothLodTier::RealTimeLow, ClothLodTier::BakedVAT, ClothLodTier::RealTimeHigh};
        double maxJump = 0.0;
        double maxStepDuring = 0.0;
        double maxStepSteady = 0.0;
        bool finite = true, reached = true;
        std::vector<mphys::Vec3> prev = sw.positions();
        for (ClothLodTier t : seq) {
            double jump = -1.0;
            sw.setTier(t, &jump);
            maxJump = std::max(maxJump, jump);
            for (int i = 0; i < 45; ++i) {
                sw.update(1.f / 60);
                const double step = maxDist(prev, sw.positions());
                if (sw.inTransition()) maxStepDuring = std::max(maxStepDuring, step);
                else maxStepSteady = std::max(maxStepSteady, step);
                prev = sw.positions();
                finite = finite && allFinite(sw.positions()) && allFinite(sw.normals());
            }
            reached = reached && sw.tier() == t && !sw.inTransition();
        }
        std::printf("  [INFO] LOD switches: max switch jump %.6f mm; max displayed step during transitions %.3f mm; steady %.3f mm\n",
                    maxJump * 1000, maxStepDuring * 1000, maxStepSteady * 1000);
        check("lod: all three tiers reached and transitions finished", reached);
        check("lod: switch jump below threshold (0.01 mm)", maxJump < 1e-5, "maxJump=" + f(maxJump * 1000.0) + "mm");
        check("lod: transition frames continuous (step < 3x steady step + 1 mm)", maxStepDuring < 3.0 * maxStepSteady + 1e-3,
              "during=" + f(maxStepDuring * 1000) + "mm steady=" + f(maxStepSteady * 1000) + "mm");
        check("lod: displayed dense mesh finite through switches", finite);

        // Device tier API.
        double j = 0;
        sw.setTierForDevice(ClothDeviceTier::Low, &j);
        const bool low = sw.tier() == ClothLodTier::RealTimeLow;
        for (int i = 0; i < 20; ++i) sw.update(1.f / 60);
        sw.setTierForDevice(ClothDeviceTier::Mid, &j);
        check("lod: setTierForDevice switches Low -> Mid(BakedVAT)", low && sw.tier() == ClothLodTier::BakedVAT && j < 1e-5);

        // Switch during a transition stays continuous.
        sw.update(1.f / 60);
        sw.setTier(ClothLodTier::RealTimeHigh, &j);
        const double j2 = j;
        check("lod: switch mid-transition is continuous", j2 < 1e-5, "jump=" + f(j2 * 1000) + "mm");

        // Hard switch (transition 0) reports the raw tier mismatch but stays finite.
        for (int i = 0; i < 30; ++i) sw.update(1.f / 60);
        sw.setTransitionSeconds(0.0f);
        sw.setTier(ClothLodTier::BakedVAT, &j);
        std::printf("  [INFO] hard switch (no transition) RealTimeHigh -> BakedVAT jump %.3f mm\n", j * 1000);
        check("lod: hard switch finite", allFinite(sw.positions()) && std::isfinite(j));

#if !defined(__SANITIZE_ADDRESS__)
        sw.setTransitionSeconds(0.25f);
        sw.setTier(ClothLodTier::BakedVAT);
        for (int i = 0; i < 30; ++i) sw.update(1.f / 60);
        g_allocCount.store(0);
        g_trackAllocs.store(true);
        for (int i = 0; i < 300; ++i) sw.update(1.f / 60);
        g_trackAllocs.store(false);
        const size_t a1 = g_allocCount.load();
        check("lod: 300 VAT-tier updates with zero heap allocations", a1 == 0 && sw.tier() == ClothLodTier::BakedVAT, "allocs=" + std::to_string(a1));
#endif
    }

    // 5. Missing VAT clip: BakedVAT request falls back to RealTimeLow.
    {
        ClothLodSwitcher sw(ClothLodConfig{}, ClothVatClip{});
        sw.setTier(ClothLodTier::BakedVAT);
        for (int i = 0; i < 30; ++i) sw.update(1.f / 60);
        check("lod: BakedVAT without clip falls back to RealTimeLow and stays finite",
              sw.tier() == ClothLodTier::RealTimeLow && allFinite(sw.positions()));
    }

    std::printf("== %d / %d passed ==\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
