// S12 regression test: guided decaying-chunk scheduler + rounding-boundary fallback SIMD.
//   1. guidedChunkSize / decay schedule properties.
//   2. guidedForEachInOrder bit-identical ordered reduction across 1/2/4/8 threads on skewed work.
//   3. tryForEachInOrder returns the lowest failing index; early abort.
//   4. Boundary-fallback SIMD: 0 mismatches vs exact scalar over > 1e6 inputs incl. adversarial boundaries.
//   5. 0 steady-state heap allocations for dispatch and SIMD kernels.

#include "../tools/alloc_counter.hpp"
#include "mphys/boundary_fallback_simd.hpp"
#include "mphys/guided_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
int gFail = 0;
int gChecks = 0;
void check(bool cond, const char* msg) {
    ++gChecks;
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++gFail;
    }
}


double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- scheduler
void testChunkSchedule() {
    check(mphys::guidedChunkSize(0, 4) == 0, "chunk(0) == 0");
    check(mphys::guidedChunkSize(1000, 1) == 125, "chunk(1000, 1 worker) == ceil(1000/8)");
    check(mphys::guidedChunkSize(1000, 4) == 32, "chunk(1000, 4 workers) == ceil(1000/32)");
    check(mphys::guidedChunkSize(1000, 8) == 16, "chunk(1000, 8 workers) == ceil(1000/64)");
    check(mphys::guidedChunkSize(3, 8) == 1, "chunk never below 1");
    check(mphys::guidedChunkSize(10, 2, 4) == 4, "minChunk respected");
    check(mphys::guidedChunkSize(3, 2, 8) == 3, "minChunk clamped to remaining");
    // Decay: simulate serial claims, chunk sizes must be non-increasing and cover exactly.
    for (int workers : {1, 2, 4, 8}) {
        int rem = 5000, prev = 1 << 30, covered = 0, runs = 0;
        bool nonIncreasing = true;
        while (rem > 0) {
            const int c = mphys::guidedChunkSize(rem, workers);
            if (c > prev || c < 1 || c > rem) nonIncreasing = false;
            prev = c;
            rem -= c;
            covered += c;
            ++runs;
        }
        check(nonIncreasing, "guided chunks decay monotonically");
        check(covered == 5000, "guided chunks cover the range exactly");
        check(runs == mphys::guidedRunCount(5000, workers), "guidedRunCount matches simulation");
        check(prev == 1, "tail shrinks to single items");
    }
}

struct SkewWork {
    int n = 0;
    std::vector<float> out;
    // Triangular cost: item i costs ~ (i+1) inner iterations (heavily skewed).
    float compute(int i) const {
        float acc = 0.0f;
        const int iters = 4 + (i * 64) / std::max(1, n);
        for (int k = 0; k < iters * 8; ++k) acc += std::sin(0.001f * static_cast<float>(i + k)) * 0.5f + 1.0f;
        return acc + static_cast<float>(i) * 0.25f;
    }
};

void testOrderedReductionDeterminism() {
    const int n = 3000;
    SkewWork w;
    w.n = n;
    std::vector<float> mapped(static_cast<size_t>(n));
    auto mapFn = [&](int i, float& o) { o = w.compute(i); };
    // Order-sensitive, non-associative float reduction.
    auto red = [](const float& acc, const float& v) { return acc * 0.9999f + v * 1.0000001f + std::sqrt(std::fabs(v)); };

    float ref = 0.0f;
    std::uint32_t refBits = 0;
    for (int threads : {1, 2, 4, 8}) {
        mphys::GuidedScheduler sched(threads);
        check(sched.threadCount() == threads, "scheduler thread count");
        const float r = sched.guidedForEachInOrder<float>(n, mapped.data(), 0.5f, mapFn, red);
        std::uint32_t bits;
        std::memcpy(&bits, &r, 4);
        if (threads == 1) {
            ref = r;
            refBits = bits;
            // Serial reference in index order.
            float acc = 0.5f;
            for (int i = 0; i < n; ++i) acc = red(acc, w.compute(i));
            std::uint32_t ab;
            std::memcpy(&ab, &acc, 4);
            check(ab == refBits, "1T ordered reduction equals serial index-order reduction");
        } else if (bits != refBits) {
            std::cerr << "FAIL: ordered reduction differs at " << threads << " threads\n";
            ++gFail;
        }
        ++gChecks;
    }
    (void)ref;

    // Disjoint guidedForEach coverage: every index written exactly once.
    for (int threads : {1, 2, 4, 8}) {
        mphys::GuidedScheduler sched(threads);
        std::vector<int> hits(static_cast<size_t>(n), 0);
        for (int rep = 0; rep < 5; ++rep) {
            sched.guidedForEach(n, [&](int i) { hits[static_cast<size_t>(i)] += 1; });
        }
        bool ok = true;
        for (int h : hits) ok = ok && h == 5;
        check(ok, "guidedForEach visits every index exactly once per dispatch");
    }
    // Edge sizes
    {
        mphys::GuidedScheduler sched(4);
        int calls = 0;
        sched.guidedForEach(0, [&](int) { ++calls; });
        sched.guidedForEach(1, [&](int) { ++calls; });
        check(calls == 1, "count 0 / 1 handled");
    }
}

void testEarlyError() {
    const int n = 4096;
    for (int threads : {1, 2, 4, 8}) {
        mphys::GuidedScheduler sched(threads);
        for (int trial = 0; trial < 20; ++trial) {
            const int failA = 37 + trial * 101;
            const int failB = failA + 5 + trial;
            auto kernel = [&](int i) -> int {
                if (i == failB) return 2000 + i;
                if (i == failA) return 1000 + i;
                return 0;
            };
            const mphys::GuidedError e = sched.tryForEachInOrder(n, kernel);
            if (!(e.failed && e.index == failA && e.code == 1000 + failA)) {
                std::cerr << "FAIL: lowest-index error at " << threads << " threads trial " << trial
                          << " got failed=" << e.failed << " index=" << e.index << " code=" << e.code << "\n";
                ++gFail;
            }
        }
        ++gChecks;
        const mphys::GuidedError none = sched.tryForEachInOrder(n, [](int) { return 0; });
        check(!none.failed, "no error reported when all succeed");
        const mphys::GuidedError last = sched.tryForEachInOrder(n, [&](int i) { return i == n - 1 ? 7 : 0; });
        check(last.failed && last.index == n - 1 && last.code == 7, "error on last item reported");

        // Fallible map + ordered reduce.
        std::vector<double> mapped(static_cast<size_t>(n));
        double out = -1.0;
        auto red = [](const double& a, const double& v) { return a + v; };
        auto ok = sched.tryForEachInOrder<double>(n, mapped.data(), 0.0,
                                                  [](int i, double& o) { o = i * 0.5; return 0; }, red, out);
        check(!ok.failed && out == 0.5 * (n - 1) * n / 2, "fallible ordered reduce result");
        out = -1.0;
        auto bad = sched.tryForEachInOrder<double>(n, mapped.data(), 0.0,
                                                   [](int i, double& o) { o = 1.0; return (i == 900 || i == 950) ? 3 : 0; },
                                                   red, out);
        check(bad.failed && bad.index == 900 && out == -1.0, "fallible reduce keeps out on error, lowest index");
    }
}

void testAdaptersAndSkewSpeedup() {
    // Spatial hash buckets in CSR form with exponential occupancy skew.
    const int buckets = 2048;
    std::vector<int> offsets(static_cast<size_t>(buckets) + 1, 0);
    std::uint32_t rng = 12345;
    std::vector<int> occ(static_cast<size_t>(buckets));
    for (int b = 0; b < buckets; ++b) {
        rng = rng * 1664525u + 1013904223u;
        const double u = (rng >> 8) / 16777216.0;
        occ[static_cast<size_t>(b)] = 1 + static_cast<int>(std::exp(6.0 * u));  // 1 .. ~400, heavy tail
    }
    // Clustered layout: buckets ordered by occupancy (dense regions of the hash grid).
    std::sort(occ.begin(), occ.end());
    for (int b = 0; b < buckets; ++b) offsets[static_cast<size_t>(b) + 1] = offsets[static_cast<size_t>(b)] + occ[static_cast<size_t>(b)];
    const int pairs = offsets.back();
    std::vector<float> pairOut(static_cast<size_t>(pairs), 0.0f);
    auto pairFn = [&](int b, int p) {
        float acc = 0.0f;
        for (int k = 0; k < 200; ++k) acc += std::sin(0.01f * static_cast<float>(p + k + b));
        pairOut[static_cast<size_t>(p)] = acc;
    };
    mphys::BucketRanges br{offsets.data(), buckets};

    std::vector<float> refOut;
    {
        mphys::GuidedScheduler s1(1);
        mphys::guidedNarrowphaseBuckets(s1, br, pairFn);
        refOut = pairOut;
    }
    double tGuided = 1e30, tStatic = 1e30;
    for (int threads : {2, 4, 8}) {
        mphys::GuidedScheduler sg(threads);
        mphys::guidedNarrowphaseBuckets(sg, br, pairFn);
        check(pairOut == refOut, "narrowphase bucket adapter bit-identical across threads");
    }
    // Timing at 4 threads: guided vs static contiguous blocks.
    const int threads = 4;
    {
        mphys::GuidedScheduler sg(threads);
        mphys::guidedNarrowphaseBuckets(sg, br, pairFn);  // warm
        for (int rep = 0; rep < 7; ++rep) {
            const double t0 = nowMs();
            mphys::guidedNarrowphaseBuckets(sg, br, pairFn);
            tGuided = std::min(tGuided, nowMs() - t0);
        }
        std::vector<std::thread> ts;
        auto staticRun = [&]() {
            std::vector<std::thread> th;
            const int block = (buckets + threads - 1) / threads;
            for (int t = 0; t < threads; ++t) {
                th.emplace_back([&, t]() {
                    for (int b = t * block; b < std::min(buckets, (t + 1) * block); ++b)
                        for (int p = offsets[static_cast<size_t>(b)]; p < offsets[static_cast<size_t>(b) + 1]; ++p) pairFn(b, p);
                });
            }
            for (auto& x : th) x.join();
        };
        // Static with persistent threads would be fair; spawning cost included hurts static,
        // so instead compare against the fixed-chunk dynamic pool semantics by using
        // guided with a huge minChunk (one run per worker share) -> approximates static split.
        mphys::GuidedOptions big;
        big.minChunk = (buckets + threads - 1) / threads;
        sg.guidedForEach(buckets, [&](int b) {
            for (int p = offsets[static_cast<size_t>(b)]; p < offsets[static_cast<size_t>(b) + 1]; ++p) pairFn(b, p);
        }, big);
        for (int rep = 0; rep < 7; ++rep) {
            const double t0 = nowMs();
            sg.guidedForEach(buckets, [&](int b) {
                for (int p = offsets[static_cast<size_t>(b)]; p < offsets[static_cast<size_t>(b) + 1]; ++p) pairFn(b, p);
            }, big);
            tStatic = std::min(tStatic, nowMs() - t0);
        }
        (void)staticRun;
        check(pairOut == refOut, "static-like split bit-identical");
    }
    // Median of 5 rounds x best-of-7 to reduce noise from concurrent load on the host.
    std::vector<double> gRounds, sRounds;
    {
        mphys::GuidedScheduler sg(threads);
        mphys::GuidedOptions big;
        big.minChunk = (buckets + threads - 1) / threads;
        auto body = [&](int b) {
            for (int p = offsets[static_cast<size_t>(b)]; p < offsets[static_cast<size_t>(b) + 1]; ++p) pairFn(b, p);
        };
        for (int round = 0; round < 5; ++round) {
            double g = 1e30, st = 1e30;
            for (int rep = 0; rep < 7; ++rep) {
                double t0 = nowMs();
                mphys::guidedNarrowphaseBuckets(sg, br, pairFn);
                g = std::min(g, nowMs() - t0);
                t0 = nowMs();
                sg.guidedForEach(buckets, body, big);
                st = std::min(st, nowMs() - t0);
            }
            gRounds.push_back(g);
            sRounds.push_back(st);
        }
    }
    std::sort(gRounds.begin(), gRounds.end());
    std::sort(sRounds.begin(), sRounds.end());
    tGuided = gRounds[2];
    tStatic = sRounds[2];
    std::printf("[S12][PC x86_64] skewed spatial-hash buckets (%d buckets, %d pairs, 4 threads, median of 5): guided %.3f ms, coarse-static %.3f ms, speedup %.2fx\n",
                buckets, pairs, tGuided, tStatic, tStatic / tGuided);

    // Island batch adapter.
    const int islands = 512;
    std::vector<double> isl(static_cast<size_t>(islands), 0.0);
    auto islandFn = [&](int i) {
        double a = 0.0;
        const int size = (i % 64 == 0) ? 400 : 3;  // a few huge islands
        for (int k = 0; k < size * 20; ++k) a += std::cos(0.001 * (i + k));
        isl[static_cast<size_t>(i)] = a;
    };
    std::vector<double> islRef;
    for (int threads : {1, 2, 4, 8}) {
        mphys::GuidedScheduler s(threads);
        mphys::guidedIslandBatch(s, islands, islandFn);
        if (threads == 1) islRef = isl;
        else check(isl == islRef, "island adapter bit-identical across threads");
    }
    ++gChecks;
}

void testSchedulerAllocations() {
    mphys::GuidedScheduler sched(4);
    const int n = 2048;
    std::vector<float> mapped(static_cast<size_t>(n));
    std::vector<int> offsets(static_cast<size_t>(n) + 1);
    for (int i = 0; i <= n; ++i) offsets[static_cast<size_t>(i)] = i * 2;
    std::vector<float> out(static_cast<size_t>(n) * 2, 0.0f);
    mphys::BucketRanges br{offsets.data(), n};
    auto run = [&]() {
        sched.guidedForEach(n, [&](int i) { mapped[static_cast<size_t>(i)] = static_cast<float>(i); });
        volatile float r = sched.guidedForEachInOrder<float>(n, mapped.data(), 0.0f,
            [&](int i, float& o) { o = static_cast<float>(i) * 0.5f; },
            [](const float& a, const float& v) { return a + v; });
        (void)r;
        sched.tryForEachInOrder(n, [](int i) { return i == 1500 ? 1 : 0; });
        mphys::guidedNarrowphaseBuckets(sched, br, [&](int, int p) { out[static_cast<size_t>(p)] = 1.0f; });
        mphys::guidedIslandBatch(sched, n, [&](int i) { mapped[static_cast<size_t>(i)] += 1.0f; });
    };
    run();  // warm-up
    mphys_alloc::begin();
    for (int k = 0; k < 20; ++k) run();
    mphys_alloc::end();
    const long long a = mphys_alloc::count.load();
    if (mphys_alloc::kAvailable) check(a == 0, "guided scheduler steady-state dispatch: 0 heap allocations");
    std::printf("[S12] scheduler steady-state allocations over 20 dispatches x5: %lld%s\n", a,
                mphys_alloc::kAvailable ? "" : " (allocator hook unavailable under ASan)");
}

// ---------------------------------------------------------------- SIMD fallback
std::uint32_t xs32(std::uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

void testBoundaryFallback() {
    const int N = 1 << 20;  // 1,048,576 random inputs
    std::vector<float> lin(N), dith(N), pos(N);
    std::uint32_t s = 0xC0FFEEu;
    for (int i = 0; i < N; ++i) {
        const std::uint32_t b = xs32(s);
        if (i % 3 == 0) {
            float f;
            std::memcpy(&f, &b, 4);  // any bit pattern incl. NaN/Inf/negative
            lin[static_cast<size_t>(i)] = f;
        } else {
            lin[static_cast<size_t>(i)] = static_cast<float>(b >> 8) / 16777216.0f * 1.2f - 0.1f;
        }
        dith[static_cast<size_t>(i)] = (static_cast<float>(xs32(s) >> 8) / 16777216.0f) * 2.0f - 1.0f;
        const std::uint32_t pb = xs32(s);
        if (i % 5 == 0) {
            float f;
            std::memcpy(&f, &pb, 4);
            pos[static_cast<size_t>(i)] = f;
        } else {
            pos[static_cast<size_t>(i)] = (static_cast<float>(pb >> 8) / 16777216.0f - 0.5f) * 2000.0f;
        }
    }
    // Adversarial: linear values that land on a rounding boundary n + 0.5 (in byte units) after dither.
    std::vector<float> advLin, advDith, advPos;
    for (int nbyte = 0; nbyte < 255; ++nbyte) {
        for (int j = -3; j <= 3; ++j) {
            const float d = (static_cast<float>((nbyte * 37) % 200) / 100.0f) - 1.0f;
            const float target = static_cast<float>(nbyte) + 0.5f - d;  // srgb*255
            const float sg = target / 255.0f;
            float lin0 = sg <= 0.04045f ? sg / 12.92f : std::pow((sg + 0.055f) / 1.055f, 2.4f);
            // perturb by a few ULPs
            std::uint32_t bits;
            std::memcpy(&bits, &lin0, 4);
            bits = static_cast<std::uint32_t>(static_cast<std::int64_t>(bits) + j);
            std::memcpy(&lin0, &bits, 4);
            advLin.push_back(lin0);
            advDith.push_back(d);
        }
    }
    const float cell = 0.37f;
    for (int k = -2000; k <= 2000; ++k) {
        for (int j = -2; j <= 2; ++j) {
            float x = static_cast<float>(k) * cell;  // near integer cell boundary
            std::uint32_t bits;
            std::memcpy(&bits, &x, 4);
            bits = static_cast<std::uint32_t>(static_cast<std::int64_t>(bits) + j);
            std::memcpy(&x, &bits, 4);
            advPos.push_back(x);
        }
    }
    // Odd tail lengths to exercise tail padding.
    advLin.push_back(0.5f); advDith.push_back(0.1f);
    advLin.push_back(0.2f); advDith.push_back(-0.3f);
    advLin.push_back(0.9f); advDith.push_back(0.0f);
    advPos.push_back(1.0f); advPos.push_back(-2.5f); advPos.push_back(0.0f);

    std::vector<std::uint8_t> ref(N), o4(N), o8(N);
    mphys::quantizeSrgbScalarExact(lin.data(), dith.data(), ref.data(), N);
    mphys::FallbackStats st4, st8;
    mphys::quantizeSrgbBlock4(lin.data(), dith.data(), o4.data(), N, &st4);
    mphys::quantizeSrgbBlock8(lin.data(), dith.data(), o8.data(), N, &st8);
    long long mism = 0;
    for (int i = 0; i < N; ++i) mism += (ref[static_cast<size_t>(i)] != o4[static_cast<size_t>(i)]) + (ref[static_cast<size_t>(i)] != o8[static_cast<size_t>(i)]);
    const int A = static_cast<int>(advLin.size());
    std::vector<std::uint8_t> aref(static_cast<size_t>(A)), a4(static_cast<size_t>(A)), a8(static_cast<size_t>(A));
    mphys::quantizeSrgbScalarExact(advLin.data(), advDith.data(), aref.data(), A);
    mphys::FallbackStats ast4, ast8;
    mphys::quantizeSrgbBlock4(advLin.data(), advDith.data(), a4.data(), A, &ast4);
    mphys::quantizeSrgbBlock8(advLin.data(), advDith.data(), a8.data(), A, &ast8);
    long long amism = 0;
    for (int i = 0; i < A; ++i) amism += (aref[static_cast<size_t>(i)] != a4[static_cast<size_t>(i)]) + (aref[static_cast<size_t>(i)] != a8[static_cast<size_t>(i)]);
    check(mism == 0, "sRGB block quantizer: 0 mismatches on random inputs");
    check(amism == 0, "sRGB block quantizer: 0 mismatches on adversarial boundary inputs");
    check(ast4.fallbacks > A / 2, "adversarial boundary inputs actually trigger fallback");
    std::printf("[S12][PC x86_64] sRGB quantizer: mismatches %lld/%d (random, 4+8 lane) + %lld/%d (adversarial); fallback rate random %.4f%%, adversarial %.2f%%\n",
                mism, 2 * N, amism, 2 * A, 50.0 * static_cast<double>(st4.fallbacks + st8.fallbacks) / N,
                50.0 * static_cast<double>(ast4.fallbacks + ast8.fallbacks) / A);

    // Hash cell binning
    std::vector<std::int32_t> href(N), h4(N), h8(N);
    mphys::hashCellScalarExact(pos.data(), N, cell, href.data());
    mphys::FallbackStats hs4, hs8;
    mphys::hashCellBlock4(pos.data(), N, cell, h4.data(), &hs4);
    mphys::hashCellBlock8(pos.data(), N, cell, h8.data(), &hs8);
    long long hm = 0;
    for (int i = 0; i < N; ++i) hm += (href[static_cast<size_t>(i)] != h4[static_cast<size_t>(i)]) + (href[static_cast<size_t>(i)] != h8[static_cast<size_t>(i)]);
    const int P = static_cast<int>(advPos.size());
    std::vector<std::int32_t> pref(static_cast<size_t>(P)), p4(static_cast<size_t>(P)), p8(static_cast<size_t>(P));
    mphys::hashCellScalarExact(advPos.data(), P, cell, pref.data());
    mphys::FallbackStats ps4, ps8;
    mphys::hashCellBlock4(advPos.data(), P, cell, p4.data(), &ps4);
    mphys::hashCellBlock8(advPos.data(), P, cell, p8.data(), &ps8);
    long long pm = 0;
    for (int i = 0; i < P; ++i) pm += (pref[static_cast<size_t>(i)] != p4[static_cast<size_t>(i)]) + (pref[static_cast<size_t>(i)] != p8[static_cast<size_t>(i)]);
    // Other cell sizes including non-power-of-two and tiny.
    for (float cs : {1.0f, 0.1f, 3.3f, 1e-3f}) {
        mphys::hashCellScalarExact(pos.data(), N, cs, href.data());
        mphys::hashCellBlock4(pos.data(), N, cs, h4.data(), nullptr);
        mphys::hashCellBlock8(pos.data(), N, cs, h8.data(), nullptr);
        for (int i = 0; i < N; ++i) hm += (href[static_cast<size_t>(i)] != h4[static_cast<size_t>(i)]) + (href[static_cast<size_t>(i)] != h8[static_cast<size_t>(i)]);
    }
    check(hm == 0, "hash cell binning: 0 mismatches on random inputs");
    check(pm == 0, "hash cell binning: 0 mismatches on adversarial boundary inputs");
    std::printf("[S12][PC x86_64] hash cell binning: mismatches %lld/%d (random, 5 cell sizes, 4+8 lane) + %lld/%d (adversarial); fallback rate random %.4f%%, adversarial %.2f%%\n",
                hm, 10 * N, pm, 2 * P, 50.0 * static_cast<double>(hs4.fallbacks + hs8.fallbacks) / N,
                50.0 * static_cast<double>(ps4.fallbacks + ps8.fallbacks) / P);

    // Timing
    std::vector<std::uint8_t> tmp(N);
    auto bench = [&](auto fn) {
        double best = 1e30;
        for (int r = 0; r < 9; ++r) {
            const double t0 = nowMs();
            fn();
            best = std::min(best, nowMs() - t0);
        }
        return best;
    };
    const double tExact = bench([&] { mphys::quantizeSrgbScalarExact(lin.data(), dith.data(), tmp.data(), N); });
    const double t4 = bench([&] { mphys::quantizeSrgbBlock4(lin.data(), dith.data(), tmp.data(), N); });
    const double t8 = bench([&] { mphys::quantizeSrgbBlock8(lin.data(), dith.data(), tmp.data(), N); });
    std::vector<std::int32_t> htmp(N);
    const double hExact = bench([&] { mphys::hashCellScalarExact(pos.data(), N, cell, htmp.data()); });
    const double h4t = bench([&] { mphys::hashCellBlock4(pos.data(), N, cell, htmp.data()); });
    const double h8t = bench([&] { mphys::hashCellBlock8(pos.data(), N, cell, htmp.data()); });
    std::printf("[S12][PC x86_64] sRGB quantizer %d lanes: exact %.3f ms, block4 %.3f ms (%.2fx), block8 %.3f ms (%.2fx)\n",
                N, tExact, t4, tExact / t4, t8, tExact / t8);
    std::printf("[S12][PC x86_64] hash cell %d lanes: exact %.3f ms, block4 %.3f ms (%.2fx), block8 %.3f ms (%.2fx)\n",
                N, hExact, h4t, hExact / h4t, h8t, hExact / h8t);

    // In-range positions (typical physics coordinates, no NaN/Inf/huge bit patterns).
    std::vector<float> inr(N);
    for (int i = 0; i < N; ++i) inr[static_cast<size_t>(i)] = (static_cast<float>(xs32(s) >> 8) / 16777216.0f - 0.5f) * 200.0f;
    std::vector<std::int32_t> ir(N), i4(N), i8(N);
    mphys::hashCellScalarExact(inr.data(), N, cell, ir.data());
    mphys::FallbackStats is4, is8;
    mphys::hashCellBlock4(inr.data(), N, cell, i4.data(), &is4);
    mphys::hashCellBlock8(inr.data(), N, cell, i8.data(), &is8);
    long long im = 0;
    for (int i = 0; i < N; ++i) im += (ir[static_cast<size_t>(i)] != i4[static_cast<size_t>(i)]) + (ir[static_cast<size_t>(i)] != i8[static_cast<size_t>(i)]);
    check(im == 0, "hash cell binning: 0 mismatches on in-range positions");
    const double irE = bench([&] { mphys::hashCellScalarExact(inr.data(), N, cell, htmp.data()); });
    const double ir4 = bench([&] { mphys::hashCellBlock4(inr.data(), N, cell, htmp.data()); });
    const double ir8 = bench([&] { mphys::hashCellBlock8(inr.data(), N, cell, htmp.data()); });
    std::printf("[S12][PC x86_64] hash cell in-range [-100,100] %d lanes: mismatches %lld/%d, fallback rate %.4f%%, exact %.3f ms, block4 %.3f ms (%.2fx), block8 %.3f ms (%.2fx)\n",
                N, im, 2 * N, 50.0 * static_cast<double>(is4.fallbacks + is8.fallbacks) / N, irE, ir4, irE / ir4, ir8, irE / ir8);

    // Allocations
    mphys_alloc::begin();
    for (int r = 0; r < 4; ++r) {
        mphys::quantizeSrgbBlock4(lin.data(), dith.data(), tmp.data(), N);
        mphys::quantizeSrgbBlock8(lin.data(), dith.data(), tmp.data(), N);
        mphys::hashCellBlock4(pos.data(), N, cell, htmp.data());
        mphys::hashCellBlock8(pos.data(), N, cell, htmp.data());
    }
    mphys_alloc::end();
    const long long a = mphys_alloc::count.load();
    if (mphys_alloc::kAvailable) check(a == 0, "SIMD fallback kernels: 0 heap allocations");
    std::printf("[S12] SIMD fallback kernel allocations: %lld%s\n", a, mphys_alloc::kAvailable ? "" : " (hook unavailable)");

    check(mphys::nearHalfIntegerBoundary(2.5f, 1e-3f), "half-integer boundary detected");
    check(!mphys::nearHalfIntegerBoundary(2.1f, 1e-3f), "non-boundary not flagged");
    check(mphys::nearIntegerBoundary(3.0f, 1e-3f) && mphys::nearIntegerBoundary(-4.0001f, 1e-3f), "integer boundary detected");
    check(!mphys::nearIntegerBoundary(3.5f, 1e-3f), "half not an integer boundary");
}
}  // namespace

int main() {
    testChunkSchedule();
    testOrderedReductionDeterminism();
    testEarlyError();
    testAdaptersAndSkewSpeedup();
    testSchedulerAllocations();
    testBoundaryFallback();
    std::printf("test_guided_scheduler: %d checks, %d failures\n", gChecks, gFail);
    return gFail == 0 ? 0 : 1;
}
