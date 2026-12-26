// Counting global allocator: replaces operator new / delete in this test binary only.
#include <atomic>
#include <cstdlib>
#include <new>

namespace {
std::atomic<long long> gAllocCount{0};
std::atomic<bool> gCountAlloc{false};
inline void noteAlloc() { if (gCountAlloc.load(std::memory_order_relaxed)) gAllocCount.fetch_add(1, std::memory_order_relaxed); }
// Indirect calls keep GCC's -Wmismatched-new-delete from flagging free() on malloc() memory.
void* (*volatile gMallocFn)(std::size_t) = &std::malloc;
void (*volatile gFreeFn)(void*) = &std::free;
inline void* countedAlloc(std::size_t n) { noteAlloc(); return gMallocFn(n ? n : 1); }
}

#if !defined(__SANITIZE_ADDRESS__)
void* operator new(std::size_t n) { void* p = countedAlloc(n); if (!p) throw std::bad_alloc(); return p; }
void* operator new[](std::size_t n) { void* p = countedAlloc(n); if (!p) throw std::bad_alloc(); return p; }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    noteAlloc();
    void* p = nullptr;
    const std::size_t al = static_cast<std::size_t>(a) < sizeof(void*) ? sizeof(void*) : static_cast<std::size_t>(a);
    if (posix_memalign(&p, al, n ? n : 1) != 0 || !p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { gFreeFn(p); }
void operator delete[](void* p) noexcept { gFreeFn(p); }
void operator delete(void* p, std::size_t) noexcept { gFreeFn(p); }
void operator delete[](void* p, std::size_t) noexcept { gFreeFn(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { gFreeFn(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { gFreeFn(p); }
void operator delete(void* p, std::align_val_t) noexcept { gFreeFn(p); }
void operator delete[](void* p, std::align_val_t) noexcept { gFreeFn(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { gFreeFn(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { gFreeFn(p); }
#endif

#include "mphys/test_framework.hpp"
#include "mphys/ui_spring.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <algorithm>
#include <random>
#include <type_traits>
#include <vector>

using namespace mphys;

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

// Fine-step RK4 reference for u'' = -w^2 u - 2 zeta w u'.
void rk4Reference(double u, double v, double T, double w, double zeta, double h, double& uo, double& vo) {
    auto acc = [&](double x, double vv) { return -w * w * x - 2.0 * zeta * w * vv; };
    double t = 0.0;
    while (t < T - 1e-15) {
        const double step = std::min(h, T - t);
        const double k1x = v, k1v = acc(u, v);
        const double k2x = v + 0.5 * step * k1v, k2v = acc(u + 0.5 * step * k1x, v + 0.5 * step * k1v);
        const double k3x = v + 0.5 * step * k2v, k3v = acc(u + 0.5 * step * k2x, v + 0.5 * step * k2v);
        const double k4x = v + step * k3v, k4v = acc(u + step * k3x, v + step * k3v);
        u += step / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
        v += step / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
        t += step;
    }
    uo = u; vo = v;
}

struct Regime { const char* name; double zeta; };

} // namespace

int main() {
    TestSuite suite("ui_spring");
    std::printf("ui_spring tests\n");

    // 1. Analytic solution vs fine-step RK4 reference, all regimes + near-critical.
    {
        const Regime regimes[] = {{"under", 0.2}, {"under", 0.7}, {"near-crit-", 0.999}, {"critical", 1.0},
                                  {"near-crit+", 1.001}, {"over", 1.5}, {"over", 4.0}, {"undamped", 0.0}};
        double worst = 0.0;
        bool allOk = true;
        std::string detail;
        for (const auto& rg : regimes) {
            for (double response : {0.25, 0.5, 1.0}) {
                const double w = 2.0 * M_PI / response;
                const double u0 = 120.0, v0 = -350.0;
                UiSpringParams p = UiSpringParams::fromResponse(response, rg.zeta);
                UiSpring s(p);
                s.settle.positionTolerance = 0.0; s.settle.velocityTolerance = 0.0;
                s.reset(u0, v0);
                s.setTarget(0.0);
                double maxErr = 0.0;
                const double dt = 1.0 / 90.0;
                double ru = u0, rv = v0;
                for (int i = 1; i <= 180; ++i) {
                    s.update(dt);
                    // advance the reference by one frame (incremental, same fine step)
                    rk4Reference(ru, rv, dt, w, rg.zeta, 1e-6, ru, rv);
                    maxErr = std::max(maxErr, std::fabs(s.position - ru) / 120.0);
                    maxErr = std::max(maxErr, std::fabs(s.velocity - rv) / 350.0);
                }
                worst = std::max(worst, maxErr);
                if (!(maxErr < 1e-7)) allOk = false;
                detail += std::string(rg.name) + "@" + fmtDouble(response, 2) + ":" + fmtDouble(maxErr, 10) + " ";
            }
        }
        suite.check("analytic solution matches fine-step RK4 reference (under/critical/near-critical/over/undamped)", allOk,
                    "worst rel err " + fmtDouble(worst, 12));
        std::printf("  detail: %s\n", detail.c_str());
    }

    // 2. Parameterizations agree.
    {
        UiSpringParams a = UiSpringParams::fromResponse(0.4, 0.8, 2.0);
        UiSpringParams b = UiSpringParams::fromStiffness(a.stiffness, 0.8, 2.0);
        UiSpringParams c = UiSpringParams::fromResponseDampingFraction(0.4, 0.8, 2.0);
        UiSpringParams d = UiSpringParams::fromStiffnessDampingFraction(a.stiffness, 0.8, 2.0);
        MphysUiSpring cf, cr;
        mphys_ui_spring_init(&cf);
        mphys_ui_spring_init(&cr);
        mphys_ui_spring_set_response_damping_fraction(&cf, 0.4, 0.8, 2.0);
        mphys_ui_spring_set_response(&cr, 0.4, 0.8, 2.0);
        const bool aliasOk = c.stiffness == a.stiffness && c.damping == a.damping && c.mass == a.mass &&
                             d.stiffness == b.stiffness && d.damping == b.damping &&
                             std::fabs(a.dampingFraction() - a.dampingRatio()) < 1e-15 &&
                             cf.params.stiffness == cr.params.stiffness && cf.params.damping == cr.params.damping;
        const bool ok = std::fabs(a.response() - 0.4) < 1e-12 && std::fabs(a.dampingRatio() - 0.8) < 1e-12 &&
                        std::fabs(a.stiffness - b.stiffness) < 1e-9 && std::fabs(a.damping - b.damping) < 1e-9 && aliasOk;
        suite.check("response / dampingFraction (= damping ratio) parameterization matches stiffness / damping / mass", ok,
                    "omega0=" + fmtDouble(a.omega0()) + " zeta=" + fmtDouble(a.dampingRatio(), 6));
    }

    // 3. Frame-rate independence: 30 / 60 / 120 Hz and variable dt give the same state at the same times.
    {
        for (double zeta : {0.3, 1.0, 2.0}) {
            UiSpringParams p = UiSpringParams::fromResponse(0.45, zeta);
            auto run = [&](const std::vector<double>& dts, std::vector<std::pair<double, double>>& samples) {
                UiSpring s(p);
                s.reset(0.0, 50.0);
                s.setTarget(300.0);
                double t = 0.0;
                size_t k = 0;
                while (t < 2.0 - 1e-12) {
                    const double dt = dts[k++ % dts.size()];
                    s.update(dt);
                    t += dt;
                    samples.push_back({s.position, s.velocity});
                }
            };
            // Compare against a single-step evaluation at cumulative times instead: sample at frame boundaries
            // that coincide: use 30Hz grid. Simpler: compare final state after exactly 2 s, and compare each
            // run against the closed form at its own times.
            std::vector<std::pair<double, double>> a, b, c, d;
            run({1.0 / 30.0}, a); run({1.0 / 60.0}, b); run({1.0 / 120.0}, c);
            run({0.004, 0.031, 0.0125, 0.05, 0.001, 0.02, 0.0083}, d);
            auto errAt = [&](const std::vector<std::pair<double, double>>& smp, const std::vector<double>& dts) {
                double t = 0.0, e = 0.0; size_t k = 0;
                for (auto& s : smp) {
                    t += dts[k++ % dts.size()];
                    double u, v;
                    uiSpringEvaluate(-300.0, 50.0, t, p.omega0(), zeta, u, v);
                    e = std::max(e, std::fabs(s.first - (300.0 + u)));
                    e = std::max(e, std::fabs(s.second - v) * 1e-2);
                }
                return e;
            };
            const double ea = errAt(a, {1.0 / 30.0}), eb = errAt(b, {1.0 / 60.0}), ec = errAt(c, {1.0 / 120.0});
            const double ed = errAt(d, {0.004, 0.031, 0.0125, 0.05, 0.001, 0.02, 0.0083});
            // states at t = 2 s
            const double pa = a.back().first, pb = b.back().first, pc = c.back().first;
            const double spread = std::max({std::fabs(pa - pb), std::fabs(pa - pc), std::fabs(pb - pc)});
            const double vspread = std::max({std::fabs(a.back().second - b.back().second), std::fabs(a.back().second - c.back().second)});
            suite.check(std::string("same trajectory at 30/60/120 Hz and variable dt (zeta=") + fmtDouble(zeta, 1) + ")",
                        ea < 1e-9 && eb < 1e-9 && ec < 1e-9 && ed < 1e-9 && spread < 1e-9 && vspread < 1e-7,
                        "max err 30Hz=" + fmtDouble(ea, 12) + " 60Hz=" + fmtDouble(eb, 12) + " 120Hz=" + fmtDouble(ec, 12) +
                        " var=" + fmtDouble(ed, 12) + " pos spread@2s=" + fmtDouble(spread, 12) + " vel spread=" + fmtDouble(vspread, 12));
        }
    }

    // 4. 10 random interruptions: no jump in position or velocity.
    {
        std::mt19937 rng(12345);
        std::uniform_real_distribution<double> tgt(-500.0, 500.0), vel(-2000.0, 2000.0), step(0.002, 0.04), when(0.03, 0.3);
        double maxJumpP = 0.0, maxJumpV = 0.0;
        bool finite = true;
        int interrupts = 0;
        UiSpring2D s2(UiSpringParams::fromResponse(0.35, 0.6));
        UiSpring s(UiSpringParams::fromResponse(0.35, 0.6));
        s.reset(0.0);
        s.setTarget(200.0);
        for (int k = 0; k < 10; ++k) {
            double t = 0.0;
            const double until = when(rng);
            while (t < until) { const double dt = step(rng); s.update(dt); t += dt; }
            const double p0 = s.position, v0 = s.velocity;
            if (k % 3 == 2) s.retarget(tgt(rng), vel(rng));   // interrupt with an injected velocity
            else if (k % 3 == 1) { s.setVelocity(vel(rng)); s.setTarget(tgt(rng)); }
            else s.setTarget(tgt(rng));                      // pure retarget keeps velocity exactly
            const double jp = std::fabs(s.position - p0);
            const double jv = (k % 3 == 0) ? std::fabs(s.velocity - v0) : 0.0;
            maxJumpP = std::max(maxJumpP, jp);
            maxJumpV = std::max(maxJumpV, jv);
            ++interrupts;
            // continuity across the next frame as well: the state right after must equal the analytic continuation
            const double pa = s.position, va = s.velocity, tg = s.target;
            s.update(1.0 / 240.0);
            double u, v;
            uiSpringEvaluate(pa - tg, va, 1.0 / 240.0, s.params.omega0(), s.params.dampingRatio(), u, v);
            maxJumpP = std::max(maxJumpP, std::fabs(s.position - (tg + u)));
            finite = finite && std::isfinite(s.position) && std::isfinite(s.velocity);
        }
        // 2D interruptions too
        s2.reset(0, 0);
        s2.setTarget(100, -50);
        double maxJump2 = 0;
        for (int k = 0; k < 10; ++k) {
            for (int i = 0; i < 5; ++i) s2.update(step(rng));
            const double x0 = s2.x(), y0 = s2.y();
            s2.setTarget(tgt(rng), tgt(rng));
            maxJump2 = std::max({maxJump2, std::fabs(s2.x() - x0), std::fabs(s2.y() - y0)});
        }
        suite.check("10 random interruptions: no jump in position or velocity (1D + 2D)",
                    interrupts == 10 && maxJumpP < 1e-9 && maxJumpV < 1e-9 && maxJump2 < 1e-12 && finite,
                    "max pos jump=" + fmtDouble(maxJumpP, 12) + " max vel jump=" + fmtDouble(maxJumpV, 12) +
                    " 2D max pos jump=" + fmtDouble(maxJump2, 12));
    }

    // 5. Gesture tracking then release with release velocity.
    {
        UiSpring s(UiSpringParams::fromResponse(0.4, 0.75));
        s.snapTo(0.0);
        s.beginTracking();
        bool stayed = true;
        double finger = 0.0;
        const double dt = 1.0 / 120.0;
        for (int i = 0; i < 60; ++i) {
            finger += 600.0 * dt;  // 600 units/s drag
            s.track(finger, dt);
            s.update(dt);          // update while tracking must not move the value
            if (std::fabs(s.position - finger) > 1e-12) stayed = false;
        }
        const double tracked = s.velocity;
        const double before = s.position;
        s.endTracking(0.0);        // inherit tracked velocity
        const bool inherited = std::fabs(s.velocity - 600.0) < 1e-6 && std::fabs(tracked - 600.0) < 1e-6 &&
                               std::fabs(s.position - before) < 1e-12 && !s.isTracking();
        s.update(dt);
        const bool carried = s.position > before;  // continues in the finger direction before returning

        UiSpring s2(UiSpringParams::fromResponse(0.4, 0.75));
        s2.snapTo(0.0);
        s2.beginTracking();
        s2.trackWithVelocity(80.0, 0.0);
        s2.endTracking(0.0, -1500.0);  // explicit fling velocity
        const bool fling = std::fabs(s2.velocity + 1500.0) < 1e-12 && std::fabs(s2.position - 80.0) < 1e-12;
        suite.check("gesture tracking follows finger; release inherits tracked / fling velocity",
                    stayed && inherited && carried && fling,
                    "tracked vel=" + fmtDouble(tracked, 6));
    }

    // 6. Settle detection + callbacks.
    {
        int calls = 0, lastIdx = -99;
        UiSpring s(UiSpringParams::fromResponse(0.4, 0.9));
        s.setSettleCallback([](void* u, std::int32_t idx) { ++*static_cast<int*>(u); (void)idx; }, &calls, 7);
        s.reset(0.0);
        s.setTarget(100.0);
        bool settledEarly = s.isSettled();
        int frames = 0;
        while (!s.isSettled() && frames < 10000) { s.update(1.0 / 60.0); ++frames; }
        const double settleTime = frames / 60.0;
        const bool atRest = std::fabs(s.position - 100.0) <= s.settle.positionTolerance && std::fabs(s.velocity) <= s.settle.velocityTolerance;
        for (int i = 0; i < 60; ++i) s.update(1.0 / 60.0);
        const bool once = calls == 1;
        s.setTarget(100.0);  // same target: stays settled, no new callback
        const bool sameTarget = s.isSettled() && calls == 1;
        s.setTarget(-40.0);
        const bool unsettled = !s.isSettled();
        while (!s.isSettled() && frames < 20000) { s.update(1.0 / 60.0); ++frames; }
        (void)lastIdx;
        suite.check("settle detection flag and callback fire once per settle, retarget re-activates",
                    !settledEarly && atRest && once && sameTarget && unsettled && calls == 2 && settleTime < 1.5,
                    "settle time=" + fmtDouble(settleTime, 3) + "s callbacks=" + std::to_string(calls));

        // batch all-settled callback
        int allCalls = 0;
        UiSpringBatch b;
        b.reserve(8);
        for (int i = 0; i < 8; ++i) { UiSpring q(UiSpringParams::fromResponse(0.3 + 0.05 * i, 0.8)); q.setTarget(10.0 * (i + 1)); b.add(q); }
        b.setAllSettledCallback([](void* u, std::int32_t) { ++*static_cast<int*>(u); }, &allCalls);
        int active = 8, steps = 0;
        while (active > 0 && steps < 10000) { active = b.update(1.0 / 120.0); ++steps; }
        const bool allOk = active == 0 && b.allSettled() && allCalls == 1 && b.activeCount() == 0;
        b[3].setTarget(500.0);
        b.update(1.0 / 120.0);
        while (!b.allSettled() && steps < 20000) { b.update(1.0 / 120.0); ++steps; }
        suite.check("batch reports active count and fires all-settled callback once per idle transition",
                    allOk && allCalls == 2, "all-settled callbacks=" + std::to_string(allCalls));
    }

    // 7. Zero heap allocation per update (counting allocator).
    {
        UiSpringBatch b;
        b.reserve(100);
        for (int i = 0; i < 100; ++i) { UiSpring q(UiSpringParams::fromResponse(0.3, 0.4)); q.setTarget(50.0 + i); b.add(q); }
        UiSpringNDBatch nb;
        nb.reserve(100);
        for (int i = 0; i < 100; ++i) nb.add(UiSpringND(3, UiSpringParams::fromResponse(0.3, 0.7)));
        std::vector<UiSpring> raw(100);
        for (auto& q : raw) q.setTarget(20.0);
        UiSpring single(UiSpringParams::fromResponse(0.35, 0.5));
        single.setTarget(40.0);

        // self-check: the counter sees allocations
        gCountAlloc = true;
        { std::vector<double> probe(1000); (void)probe; }
        gCountAlloc = false;
        const long long selfCheck = gAllocCount.load();

        gAllocCount = 0;
        gCountAlloc = true;
        for (int f = 0; f < 1000; ++f) {
            b.update(1.0 / 60.0);
            nb.update(1.0 / 60.0);
            mphys_ui_spring_batch_update(raw.data(), static_cast<int>(raw.size()), 1.0 / 60.0);
            single.update(1.0 / 60.0);
            mphys_ui_spring_update(&single, 1.0 / 60.0);
            if (f % 50 == 0) {
                for (size_t i = 0; i < b.size(); ++i) b[i].setTarget(static_cast<double>((f + i) % 97));
                single.setTarget(static_cast<double>(f % 31));
                single.retarget(static_cast<double>(f % 17), 5.0);
            }
        }
        gCountAlloc = false;
        const long long n = gAllocCount.load();
#if defined(__SANITIZE_ADDRESS__)
        // The counting operator new is not installed under ASan (ASan owns the allocator).
        (void)n; (void)selfCheck;
        suite.check("zero heap allocations across 1000 single + batch updates (counting allocator)", true,
                    "skipped under ASan: counting allocator disabled");
#else
        suite.check("zero heap allocations across 1000 single + batch updates (100 springs, counting allocator)",
                    n == 0 && selfCheck >= 1, "allocations=" + std::to_string(n) + " (counter self-check saw " + std::to_string(selfCheck) + ")");
#endif
    }

    // 8. Guards: NaN / Inf, zero / negative / huge dt, invalid params, near-critical continuity.
    {
        UiSpring s(UiSpringParams::fromResponse(0.5, 0.7));
        s.reset(0.0);
        s.setTarget(10.0);
        s.update(1.0 / 60.0);
        const double p0 = s.position, v0 = s.velocity;
        s.update(kNaN); s.update(-1.0); s.update(0.0); s.update(-kInf);
        const bool unchanged = s.position == p0 && s.velocity == v0;
        s.setTarget(kNaN); s.setVelocity(kInf); s.retarget(kInf, kNaN);
        const bool ignored = s.position == p0 && s.velocity == v0 && s.target == 10.0;
        s.update(kInf);  // +Inf dt -> at rest
        const bool infSettles = std::fabs(s.position - 10.0) < 1e-9 && std::fabs(s.velocity) < 1e-9;
        s.update(1e300); // huge dt
        const bool huge = std::isfinite(s.position) && std::isfinite(s.velocity);
        UiSpring bad;
        bad.setParams(UiSpringParams{kNaN, -5.0, 0.0});
        bad.setParams(UiSpringParams{1e300, 1e300, 1e-300});
        bad.reset(kNaN, kInf);
        bad.setTarget(5.0);
        bool badFinite = true;
        for (int i = 0; i < 600; ++i) { bad.update(1.0 / 60.0); badFinite = badFinite && std::isfinite(bad.position) && std::isfinite(bad.velocity); }
        bad.position = kNaN;  // externally corrupted state
        bad.update(0.016);
        badFinite = badFinite && std::isfinite(bad.position);
        // near-critical continuity: sweep zeta across 1
        double maxDelta = 0.0, prev = 0.0;
        bool first = true, ncFinite = true;
        for (int i = 0; i <= 200; ++i) {
            const double z = 0.99 + 0.02 * i / 200.0;
            double u, v;
            uiSpringEvaluate(100.0, -20.0, 0.37, 2 * M_PI / 0.5, z, u, v);
            ncFinite = ncFinite && std::isfinite(u) && std::isfinite(v);
            if (!first) maxDelta = std::max(maxDelta, std::fabs(u - prev));
            prev = u; first = false;
        }
        suite.check("guards: NaN/Inf inputs ignored, +Inf/huge dt safe, invalid params sanitized, near-critical continuous",
                    unchanged && ignored && infSettles && huge && badFinite && ncFinite && maxDelta < 0.05 && bad.isSettled(),
                    "near-critical max step delta=" + fmtDouble(maxDelta, 6) + " bad settled=" + (bad.isSettled() ? "1" : "0"));
    }

    // 9. C ABI and POD guarantees.
    {
        const bool pod = std::is_standard_layout<UiSpring>::value && std::is_trivially_copyable<UiSpring>::value &&
                         std::is_standard_layout<UiSpringND>::value && std::is_trivially_copyable<UiSpringND>::value;
        MphysUiSpring c;
        mphys_ui_spring_init(&c);
        mphys_ui_spring_set_response(&c, 0.4, 0.8, 1.0);
        mphys_ui_spring_reset(&c, 0.0, 0.0);
        mphys_ui_spring_set_target(&c, 50.0);
        int n = 0;
        while (!mphys_ui_spring_is_settled(&c) && n < 5000) { mphys_ui_spring_update(&c, 1.0 / 60.0); ++n; }
        UiSpring cpp(UiSpringParams::fromResponse(0.4, 0.8, 1.0));
        cpp.reset(0.0); cpp.setTarget(50.0);
        for (int i = 0; i < n; ++i) cpp.update(1.0 / 60.0);
        const bool same = std::fabs(cpp.position - mphys_ui_spring_position(&c)) < 1e-15 && mphys_ui_spring_is_settled(&c);
        // null safety
        mphys_ui_spring_update(nullptr, 0.1);
        const double rb = mphys_ui_spring_rubber_band(200.0, 400.0, 0.55);
        suite.check("C ABI matches C++ result, POD standard-layout types, null-safe, rubber band bounds",
                    pod && same && rb > 0.0 && rb < 400.0 && mphys_ui_spring_rubber_band(-50, 400, 0.55) < 0.0,
                    "frames to settle=" + std::to_string(n));
    }

    // 10. 2D / ND behaviour.
    {
        UiSpringND nd(3, UiSpringParams::fromResponse(0.5, 1.0));
        double p[3] = {0, 0, 0}, t[3] = {10, -20, 30};
        nd.reset(p);
        nd.setTarget(t);
        int n = 0;
        while (!nd.isSettled() && n < 5000) { nd.update(1.0 / 60.0); ++n; }
        double out[3];
        nd.position(out);
        const bool ok = nd.isSettled() && std::fabs(out[0] - 10) < 1e-3 && std::fabs(out[1] + 20) < 1e-3 && std::fabs(out[2] - 30) < 1e-3;
        suite.check("3D spring converges on all axes and reports settled", ok, "frames=" + std::to_string(n));
    }

    // Benchmark: 100 springs per update.
    {
        UiSpringBatch b;
        b.reserve(100);
        for (int i = 0; i < 100; ++i) {
            UiSpring q(UiSpringParams::fromResponse(0.3 + 0.004 * i, (i % 3 == 0) ? 0.5 : (i % 3 == 1 ? 1.0 : 1.6)));
            b.add(q);
        }
        const int reps = 20000;
        std::vector<double> samples;
        double checksum = 0.0;
        for (int trial = 0; trial < 9; ++trial) {
            for (size_t i = 0; i < b.size(); ++i) b[i].retarget((trial + i) % 7 * 30.0, 10.0);
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                if ((r & 1023) == 0) for (size_t i = 0; i < b.size(); ++i) b[i].setTarget(static_cast<double>((r + i) % 200));
                b.update(1.0 / 120.0);
            }
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / reps);
            for (size_t i = 0; i < b.size(); ++i) checksum += b[i].position;
        }
        std::sort(samples.begin(), samples.end());
        const double med = samples[samples.size() / 2];
        std::printf("  BENCH 100 springs per update (UiSpringBatch, PC Linux x86_64 GCC -O2): median %.5f ms, min %.5f ms, max %.5f ms; target 0.05 ms -> %s; checksum %.3f\n",
                    med, samples.front(), samples.back(), med < 0.05 ? "MET" : "MISSED", checksum);
    }

    std::printf("ui_spring: %d / %d PASSED\n", suite.passedCount(), suite.totalCount());
    return suite.allPassed() ? 0 : 1;
}
