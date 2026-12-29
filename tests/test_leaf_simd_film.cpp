// S9: batched 64-leaf contact (symplect3d PR #110) and big.LITTLE film parallel patterns.
#include "mphys/falling_leaf.hpp"
#include "mphys/film_parallel.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/sdf_scene.hpp"
#include "mphys/test_framework.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <string>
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
void operator delete(void* p, std::align_val_t) noexcept { gFree(p); }
void operator delete[](void* p, std::align_val_t) noexcept { gFree(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { gFree(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { gFree(p); }
#endif

using namespace mphys;

namespace {

struct Counter {
    long long calls = 0;
    long long batchCalls = 0;
    long long batchPoints = 0;
    double bad = 0.0;       // value returned for points with x > badX
    float badX = 1e30f;
    bool nanBeyond = false;
};

double groundDist(const Vec3& p, void* user) {
    Counter* c = static_cast<Counter*>(user);
    ++c->calls;
    if (p.x > c->badX) return c->nanBeyond ? std::numeric_limits<double>::quiet_NaN() : c->bad;
    return p.y;
}

void groundBatch(const float* x, const float* y, const float*, float* d, int count, void* user) {
    Counter* c = static_cast<Counter*>(user);
    ++c->batchCalls;
    c->batchPoints += count;
    for (int i = 0; i < count; ++i) {
        if (x[i] > c->badX) d[i] = c->nanBeyond ? std::numeric_limits<float>::quiet_NaN() : float(c->bad);
        else d[i] = y[i];
    }
}

Quat tilt(int i) {
    const float a = 0.07f * float(i % 11) - 0.3f;
    const float b = 0.05f * float(i % 7) - 0.15f;
    Quat q{std::sin(a) * 0.5f, std::sin(b), std::cos(a) * 0.3f, 1.0f};
    return q;
}

void fillLeaves(FallingLeaves& L, int n, float height, float spread) {
    for (int i = 0; i < n; ++i) {
        const float x = spread * (float(i % 16) / 16.0f - 0.5f);
        const float z = spread * (float((i / 16) % 16) / 16.0f - 0.5f);
        const float y = height + 0.004f * float(i % 9);
        L.add({x, y, z}, {0.1f * float(i % 3), -0.2f, 0.05f}, tilt(i), 0.8f + 0.05f * float(i % 5),
              {0.3f, 0.1f * float(i % 4), -0.2f});
    }
}

std::string hex(std::uint64_t h) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

bool sameBits(const FallingLeaves& a, const FallingLeaves& b) {
    if (a.count() != b.count() || a.stateHash() != b.stateHash()) return false;
    std::vector<std::uint8_t> sa, sb;
    a.exportSnapshot(sa);
    b.exportSnapshot(sb);
    return sa == sb;
}

} // namespace

int main() {
    TestSuite t("leaf_simd_film");

    // ---- capped(): same bits as a clamped magnitude, NaN preserved, no requirement on the bound.
    {
        bool ok = true;
        const float vals[] = {0.0f, -0.0f, 0.5f, -0.5f, 2.0f, -2.0f, 1.0f, -1.0f,
                              std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        for (float v : vals) {
            const float most = 1.0f;
            const float expect = std::max(-most, std::min(most, v));
            const float got = capped(v, most);
            ok = ok && (std::memcmp(&expect, &got, 4) == 0 || (expect == 0.0f && got == 0.0f));
        }
        const float nan = std::numeric_limits<float>::quiet_NaN();
        ok = ok && std::isnan(capped(nan, 1.0f));
        ok = ok && capped(3.0f, -1.0f) == -1.0f;  // no precondition on the bound
        t.check("capped matches clamp bits, keeps NaN, tolerates a negative bound", ok);
    }

    // ---- 64-leaf batch contact matches the scalar reference bit for bit.
    for (int mode = 0; mode < 3; ++mode) {
        const int n = mode == 2 ? 1000 : 300;
        FallingLeaves A(LeafSpec::maple(), n), B(LeafSpec::maple(), n);
        fillLeaves(A, n, mode == 1 ? 0.004f : 0.02f, 1.2f);
        fillLeaves(B, n, mode == 1 ? 0.004f : 0.02f, 1.2f);
        LeafWindField wind;
        wind.base = {0.6, 0, 0.2};
        wind.turbulence = 0.3f;
        A.setWind(wind); B.setWind(wind);
        Counter ca, cb;
        if (mode == 2) {
            LeafBounds b;
            b.groundEnabled = true;
            A.setBounds(b); B.setBounds(b);
        } else {
            A.setDistanceSampler(groundDist, &ca);
            B.setDistanceSampler(groundDist, &cb);
            B.setBatchDistanceSampler(groundBatch, &cb);
        }
        A.setBatchContact(false);
        B.setBatchContact(true);
        A.setSleeping(false); B.setSleeping(false);
        bool ok = true;
        for (int f = 0; f < 240 && ok; ++f) {
            ok = A.step() && B.step() && sameBits(A, B);
        }
        const char* names[] = {"sampled ground, falling", "sampled ground, near contact", "plane bounds, 1000 leaves"};
        t.check(std::string("batch contact == scalar reference: ") + names[mode], ok,
                hex(A.stateHash()) + " vs " + hex(B.stateHash()));
        if (mode != 2) {
            t.check(std::string("batch sampler used: ") + names[mode], cb.batchCalls > 0,
                    "batchCalls=" + std::to_string(cb.batchCalls));
        }
    }

    // ---- One center distance query per substep for a leaf near the surface.
    {
        auto countCalls = [&](float height, bool batch, long long& calls, long long& points) {
            FallingLeaves L(LeafSpec::maple(), 4);
            L.add({0, height, 0}, {}, Quat::identity(), 1.0f);
            L.setSleeping(false);
            L.setBatchContact(batch);
            Counter c;
            L.setDistanceSampler(groundDist, &c);
            if (batch) L.setBatchDistanceSampler(groundBatch, &c);
            LeafStep s;
            s.gravity = {0, 0, 0};
            L.step(s);
            calls = c.calls;
            points = c.batchPoints;
            return s.substeps;
        };
        long long scalarNear = 0, batchNear = 0, pts = 0, scalarFar = 0, batchFar = 0, ptsFar = 0;
        const int sub = countCalls(0.02f, false, scalarNear, pts);
        countCalls(0.02f, true, batchNear, pts);
        countCalls(0.03f, false, scalarFar, ptsFar);
        countCalls(0.03f, true, batchFar, ptsFar);
        std::printf("QUERY leaf near ground (0.02 m), %d substeps: scalar sampler calls=%lld, batch path scalar calls=%lld + batch points=%lld\n",
                    sub, scalarNear, batchNear, pts);
        std::printf("QUERY leaf far (0.03 m): scalar calls=%lld, batch path scalar calls=%lld + batch points=%lld\n",
                    scalarFar, batchFar, ptsFar);
        // Initial gap query once per step, then the center plus the four blade ends per substep.
        t.check("near leaf: 1 initial + 5 queries per substep (center measured once)",
                scalarNear == 1 + 5 * sub && batchNear + pts == 1 + 5 * sub,
                "scalar=" + std::to_string(scalarNear) + " batch=" + std::to_string(batchNear + pts));
        t.check("far leaf: one query per substep at most", scalarFar <= 1 + sub && batchFar + ptsFar <= 1 + sub);
    }

    // ---- Abnormal distance / degenerate input: the step fails and leaves the state untouched.
    {
        for (int kind = 0; kind < 3; ++kind) {
            FallingLeaves L(LeafSpec::maple(), 200);
            fillLeaves(L, 200, 0.01f, 1.0f);
            L.setSleeping(false);
            Counter c;
            c.badX = kind == 2 ? 1e29f : 0.2f;
            c.nanBeyond = kind == 0;
            c.bad = kind == 1 ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
            L.setDistanceSampler(groundDist, &c);
            if (kind != 2) L.setBatchDistanceSampler(groundBatch, &c);
            // Let leaves reach the surface first with a clean sampler.
            Counter clean;
            L.setDistanceSampler(groundDist, &clean);
            L.setBatchDistanceSampler(nullptr);
            for (int f = 0; f < 30; ++f) L.step();
            L.setDistanceSampler(groundDist, &c);
            if (kind != 2) L.setBatchDistanceSampler(groundBatch, &c);
            const auto h0 = L.stateHash();
            std::vector<std::uint8_t> s0;
            L.exportSnapshot(s0);
            const bool r = L.step();
            std::vector<std::uint8_t> s1;
            L.exportSnapshot(s1);
            const bool expectFail = kind != 2;  // +inf is a valid "far away" distance
            const bool unchanged = !r ? (s0 == s1 && L.stateHash() == h0) : true;
            t.check(std::string("abnormal distance kind ") + std::to_string(kind) + (expectFail ? " fails safely" : " is accepted"),
                    (expectFail ? !r : r) && unchanged && L.allFinite(),
                    std::string("step=") + (r ? "ok" : "fail"));
        }
    }

    // ---- FallingLeaves: 1/2/4 threads give identical bits, batch and scalar.
    {
        std::uint64_t hashes[2][3] = {};
        const int threads[3] = {1, 2, 4};
        for (int mode = 0; mode < 2; ++mode) {
            for (int k = 0; k < 3; ++k) {
                FallingLeaves L(LeafSpec::maple(), 1000);
                fillLeaves(L, 1000, 0.03f, 1.5f);
                LeafBounds b;
                b.groundEnabled = true;
                L.setBounds(b);
                LeafWindField wind;
                wind.base = {0.8, 0, 0.3};
                wind.turbulence = 0.4f;
                L.setWind(wind);
                L.setBatchContact(mode == 1);
                WorkerPoolConfig pc;
                pc.threads = threads[k];
                pc.adaptive = false;
                WorkerPool pool(pc);
                if (threads[k] > 1) L.setWorkerPool(&pool);
                for (int f = 0; f < 180; ++f) L.step();
                hashes[mode][k] = L.stateHash();
            }
        }
        const bool same = hashes[0][0] == hashes[0][1] && hashes[0][0] == hashes[0][2] &&
                          hashes[1][0] == hashes[1][1] && hashes[1][0] == hashes[1][2];
        t.check("FallingLeaves 1T/2T/4T bit-exact (scalar and batch)", same,
                hex(hashes[1][0]) + " " + hex(hashes[1][1]) + " " + hex(hashes[1][2]));
        t.check("FallingLeaves batch == scalar across threads", hashes[0][0] == hashes[1][0],
                hex(hashes[0][0]) + " vs " + hex(hashes[1][0]));
        std::printf("HASH falling leaves 1000: scalar %s batch %s (1T/2T/4T)\n", hex(hashes[0][0]).c_str(), hex(hashes[1][0]).c_str());
    }

    // ---- Snapshot round trip still bit-exact after the upgrade.
    {
        FallingLeaves L(LeafSpec::ginkgo(), 300);
        fillLeaves(L, 300, 0.05f, 1.0f);
        LeafBounds b;
        b.groundEnabled = true;
        L.setBounds(b);
        for (int f = 0; f < 60; ++f) L.step();
        std::vector<std::uint8_t> snap;
        L.exportSnapshot(snap);
        FallingLeaves R(LeafSpec::ginkgo(), 300);
        fillLeaves(R, 300, 0.2f, 1.0f);
        R.setBounds(b);
        const bool restored = R.restoreSnapshot(snap.data(), snap.size()) == SnapshotError::Ok;
        bool ok = restored && sameBits(L, R);
        for (int f = 0; f < 60 && ok; ++f) ok = L.step() && R.step() && sameBits(L, R);
        t.check("snapshot restore continues bit-exactly", ok);
    }

    // ---- Thin film: capped, upwind preload, single dispatch, row-block stealing.
    {
        auto setup = [](ThinFilmPatch& f) {
            f.fill(0.2e-3f);
            for (int y = 20; y < 40; ++y)
                for (int x = 10; x < 30; ++x) f.set(x, y, 1.0e-3f);
            f.setGravity(2.0f, -3.0f);
        };
        ThinFilmPatch ref(96, 80);
        setup(ref);
        const double v0 = ref.volume();
        bool ok = ref.valid();
        for (int s = 0; s < 20; ++s) ok = ok && ref.step(2.0e-4f, 6, 1);
        const std::uint64_t h1 = ref.stateHash();
        bool same = true;
        for (int threads : {2, 3, 4, 8}) {
            ThinFilmPatch f(96, 80);
            setup(f);
            for (int s = 0; s < 20; ++s) f.step(2.0e-4f, 6, threads);
            same = same && f.stateHash() == h1;
            std::printf("HASH film threads=%d team=%d blocks=%d hash=%s\n", threads, f.lastTeam(), f.lastBlocks(),
                        hex(f.stateHash()).c_str());
        }
        // Same total substeps split differently across calls.
        ThinFilmPatch split(96, 80);
        setup(split);
        for (int s = 0; s < 120; ++s) split.step(2.0e-4f, 1, 4);
        t.check("film 1T == 2T/3T/4T/8T bit-exact", ok && same, hex(h1));
        t.check("film result independent of substeps per call", split.stateHash() == h1);
        t.check("film stays finite and non-negative", ref.allFinite() && ref.thickness(0, 0) >= 0.0f);
        const double v1 = ref.volume();
        t.check("film volume conserved within 1%", std::fabs(v1 - v0) <= 0.01 * v0,
                std::to_string(v0) + " -> " + std::to_string(v1));
        std::printf("HASH film 1T %s volume %.6e -> %.6e\n", hex(h1).c_str(), v0, v1);

        ThinFilmPatch bad(8, 8);
        const auto hb = bad.stateHash();
        t.check("film rejects invalid steps", !bad.step(-1.0f, 1, 1) && !bad.step(1e-4f, 0, 1) &&
                                               !bad.step(1e-4f, 1, 0) && bad.stateHash() == hb);
    }

    // ---- Rounds: every block of every round runs exactly once, for any thread count.
    {
        bool ok = true;
        for (int threads : {1, 2, 4, 7}) {
            for (int blocks : {1, 3, 10}) {
                FilmRounds rounds(blocks);
                const int roundCount = 5;
                std::vector<std::atomic<int>> hits(std::size_t(blocks * roundCount));
                for (auto& h : hits) h.store(0);
                std::vector<std::thread> ts;
                for (int th = 0; th < threads; ++th) {
                    ts.emplace_back([&, th]() {
                        rounds.help(th * blocks / threads,
                                    [&](int round, int block) { hits[std::size_t(round * blocks + block)].fetch_add(1); },
                                    [&](int round) { return round + 1 < roundCount; });
                    });
                }
                for (auto& th : ts) th.join();
                for (auto& h : hits) ok = ok && h.load() == 1;
            }
        }
        t.check("row-progress rounds run every block exactly once", ok);
    }

#if !defined(__SANITIZE_ADDRESS__)
    // ---- Steady-state allocations.
    {
        FallingLeaves L(LeafSpec::maple(), 1000);
        fillLeaves(L, 1000, 0.03f, 1.5f);
        LeafBounds b;
        b.groundEnabled = true;
        L.setBounds(b);
        for (int f = 0; f < 10; ++f) L.step();
        gAllocs.store(0);
        gTrack.store(true);
        for (int f = 0; f < 60; ++f) L.step();
        gTrack.store(false);
        const long long leafAllocs = gAllocs.load();
        t.check("FallingLeaves batch contact: 0 steady-state heap allocations", leafAllocs == 0,
                "allocs=" + std::to_string(leafAllocs));

        ThinFilmPatch f(96, 80);
        f.fill(0.3e-3f);
        f.step(2.0e-4f, 4, 4);  // starts the helper threads once
        gAllocs.store(0);
        gTrack.store(true);
        for (int s = 0; s < 30; ++s) f.step(2.0e-4f, 4, 4);
        gTrack.store(false);
        const long long filmAllocs = gAllocs.load();
        t.check("film fused row-block solver: 0 steady-state heap allocations", filmAllocs == 0,
                "allocs=" + std::to_string(filmAllocs));
    }
#endif

    // ---- Timing, PC x86_64 GCC Release.
    {
        for (int n : {500, 1000}) {
            for (int scene = 0; scene < 2; ++scene) {
                double ms[2] = {0, 0};
                std::uint64_t hs[2] = {0, 0};
                for (int mode = 0; mode < 2; ++mode) {
                    FallingLeaves L(LeafSpec::maple(), n);
                    fillLeaves(L, n, scene == 0 ? 0.5f : 0.02f, 1.5f);
                    LeafBounds b;
                    b.groundEnabled = true;
                    L.setBounds(b);
                    LeafWindField wind;
                    wind.base = {0.8, 0, 0.3};
                    wind.turbulence = 0.3f;
                    L.setWind(wind);
                    L.setBatchContact(mode == 1);
                    for (int f = 0; f < 120; ++f) L.step();
                    std::vector<double> samples;
                    for (int rep = 0; rep < 9; ++rep) {
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int f = 0; f < 30; ++f) L.step();
                        const auto t1 = std::chrono::steady_clock::now();
                        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / 30.0);
                    }
                    std::sort(samples.begin(), samples.end());
                    ms[mode] = samples[samples.size() / 2];
                    hs[mode] = L.stateHash();
                }
                std::printf("TIMING PC x86_64 leaves=%d scene=%s scalar=%.1f us/step batch64=%.1f us/step ratio=%.2fx hash %s/%s\n",
                            n, scene == 0 ? "airborne" : "landing", ms[0], ms[1], ms[0] / ms[1],
                            hex(hs[0]).c_str(), hex(hs[1]).c_str());
            }
        }
    }

    std::cout << "leaf_simd_film: " << t.passedCount() << "/" << t.totalCount() << "\n";
    return t.allPassed() ? 0 : 1;
}
