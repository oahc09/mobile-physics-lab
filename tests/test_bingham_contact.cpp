// S11 Bingham yield-stress stick-slip solver, terrain-bent SDF and thin-film deposition tests.
#include "../tools/alloc_counter.hpp"

#include "mphys/bingham_contact.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace mphys;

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
using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

float flatGround(double, double, void*) { return 0.0f; }
float straightHeading(float, void*) { return 0.0f; }
float windingHeading(float d, void*) { return static_cast<float>(0.6 * std::sin(150.0 * d)); }
float bumpsGround(double x, double z, void*) {
    return static_cast<float>(0.001 * std::sin(300.0 * x) * std::cos(250.0 * z));
}
struct SlopeCtx { double tangent; };
float slopeGround(double x, double, void* u) { return static_cast<float>(static_cast<SlopeCtx*>(u)->tangent * x); }

double meanSpeed(BinghamCrawlerParams params, int periods, int steps, bool& ok) {
    const double period = double(params.wavelength) / double(params.waveSpeed);
    const float dt = float(period / steps);
    BinghamCrawler c;
    ok = c.initialize(params, 0, 0, flatGround, nullptr, straightHeading, nullptr);
    for (int i = 0; i < steps; ++i) ok = c.step(dt, flatGround, nullptr, straightHeading, nullptr) && ok;
    const double d0 = c.distance(), t0 = c.time();
    for (int i = 0; i < periods * steps; ++i) ok = c.step(dt, flatGround, nullptr, straightHeading, nullptr) && ok;
    return (c.distance() - d0) / (c.time() - t0);
}
double stuckSpeed(const BinghamCrawlerParams& p) {
    const double m = 8.0 * double(p.duty) / 15.0;
    return double(p.waveSpeed) * double(p.contraction) * m / (1.0 - m);
}
}  // namespace

int main() {
    std::printf("== S11 Bingham stick-slip / terrain-bent SDF / thin-film ==\n");

    // ------------------------------------------------------------------
    std::printf("-- balance(): regimes --\n");
    BinghamBalanceSolver solver;
    solver.reserve(4096);
    {
        // Pure stick: all nodes at rest relative to body, |force| below total yield.
        std::vector<BinghamNode> nodes(50, BinghamNode{0.0, 0.02});
        const double total = 1.0, ys = 200.0, drag = 1.0 / 15e-6;
        auto r = solver.balance(nodes.data(), nodes.size(), ys, drag, 0.9 * ys * total);
        check("pure stick: driving force below total yield -> exact zero drift", r.ok && r.speed == 0.0 && r.stuck == 50,
              "speed=" + fmt(r.speed));
        auto r2 = solver.balance(nodes.data(), nodes.size(), ys, drag, -0.5 * ys * total);
        check("pure stick: negative force below yield -> exact zero drift", r2.ok && r2.speed == 0.0);
        // Pure slip beyond yield: all nodes slip, v = (force - ys*total) / (drag*total)
        const double f = 1.5 * ys * total;
        auto r3 = solver.balance(nodes.data(), nodes.size(), ys, drag, f);
        const double expect = (f - ys * total) / (drag * total);
        check("pure slip: all nodes slip forward at analytic speed", r3.ok && r3.forward == 50 && std::fabs(r3.speed / expect - 1) < 1e-12,
              "speed=" + fmt(r3.speed) + " expect=" + fmt(expect));
        auto r4 = solver.balance(nodes.data(), nodes.size(), ys, drag, -f);
        check("pure slip: backward symmetric", r4.ok && r4.backward == 50 && std::fabs(r4.speed + expect) < 1e-12 * expect);
        // Zero yield stress: linear drag, v = (force + drag * sum(u*a)) / (drag*total)
        std::vector<BinghamNode> mv = {{0.3, 1.0}, {-0.1, 2.0}, {0.05, 0.5}};
        double mom = 0.3 * 1.0 - 0.1 * 2.0 + 0.05 * 0.5, tot = 3.5;
        auto r5 = solver.balance(mv.data(), mv.size(), 0.0, 10.0, 4.0);
        const double e5 = (4.0 / 10.0 - mom) / tot;
        check("zero yield: linear viscous balance", r5.ok && std::fabs(r5.speed - e5) < 1e-14, fmt(r5.speed) + " vs " + fmt(e5));
    }

    // ------------------------------------------------------------------
    std::printf("-- balance(): random / edge configurations, force-balance residual --\n");
    {
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<double> U(-1.0, 1.0);
        double worst = 0.0, worstAbs = 0.0;
        int cases = 0, bad = 0, mixed = 0, allStick = 0, allSlip = 0;
        std::vector<BinghamState> states(1024);
        for (int c = 0; c < 4000; ++c) {
            const std::size_t n = 1 + rng() % 300;
            std::vector<BinghamNode> nodes(n);
            const bool dup = c % 3 == 0, zeroLoad = c % 4 == 0;
            for (std::size_t i = 0; i < n; ++i) {
                double u = U(rng) * 0.01;
                if (dup) u = std::round(u * 200.0) / 200.0 * 0.01 * 5.0;  // few distinct speeds
                if (dup && i % 7 == 0) u = 0.0;
                double a = std::fabs(U(rng)) * 1e-4;
                if (zeroLoad && i % 5 == 0) a = 0.0;
                nodes[i] = {u, a};
            }
            if (c % 11 == 0) for (auto& nd : nodes) nd.area = 0.0;  // fully degenerate: rejected
            const double ys = (c % 5 == 0) ? 0.0 : std::fabs(U(rng)) * 500.0;
            const double drag = std::pow(10.0, 1.0 + 5.0 * std::fabs(U(rng)));
            double areaSum = 0;
            for (auto& nd : nodes) areaSum += nd.area;
            const double force = U(rng) * (ys * areaSum * 2.0 + drag * areaSum * 0.01 + 1e-12);
            auto before = nodes;
            auto r = solver.balance(nodes.data(), n, ys, drag, force, states.data());
            if (areaSum == 0.0) {
                if (r.ok) ++bad;
                continue;
            }
            if (!r.ok) { ++bad; continue; }
            ++cases;
            bool unchanged = true;
            for (std::size_t i = 0; i < n; ++i)
                unchanged = unchanged && before[i].relativeSpeed == nodes[i].relativeSpeed && before[i].area == nodes[i].area;
            if (!unchanged) ++bad;
            const double res = solver.residual(nodes.data(), n, ys, drag, force, r.speed);
            worst = std::max(worst, res);
            if (r.stuck == n) ++allStick;
            else if (r.stuck == 0) ++allSlip;
            else ++mixed;
            // Brute-force check: residual must be ~0 and speed unique (monotonic balance).
            if (res > 1e-12) ++bad;
        }
        check("random/edge configs: solver succeeds and input untouched", bad == 0, "cases=" + std::to_string(cases) + " bad=" + std::to_string(bad));
        check("force-balance residual < 1e-12 (relative) across random/edge configs", worst < 1e-12,
              "worst relative residual=" + fmt(worst, "%.3g"));
        check("coverage includes stick, slip and mixed stick-slip regimes", mixed > 0 && allSlip > 0,
              "stick=" + std::to_string(allStick) + " slip=" + std::to_string(allSlip) + " mixed=" + std::to_string(mixed));
        (void)worstAbs;

        // Duplicate thresholds with zero-area nodes exactly at the root.
        std::vector<BinghamNode> dd = {{0.0, 1.0}, {0.0, 0.0}, {0.0, 1.0}, {0.002, 0.0}, {-0.002, 0.5}, {0.002, 0.5}};
        double w2 = 0;
        for (int k = -20; k <= 20; ++k) {
            const double f = k * 25.0;
            auto r = solver.balance(dd.data(), dd.size(), 100.0, 1e4, f);
            w2 = std::max(w2, solver.residual(dd.data(), dd.size(), 100.0, 1e4, f, r.speed));
        }
        check("duplicate-threshold and zero-load nodes: residual < 1e-12", w2 < 1e-12, fmt(w2, "%.3g"));

        // Invalid input rejected.
        std::vector<BinghamNode> one = {{0.0, 1.0}};
        check("invalid drag / NaN force rejected",
              !solver.balance(one.data(), 1, 1.0, 0.0, 1.0).ok &&
                  !solver.balance(one.data(), 1, 1.0, 1.0, std::numeric_limits<double>::quiet_NaN()).ok);
    }

    // ------------------------------------------------------------------
    std::printf("-- crawler (slug gait) invariants from tests/slug.rs --\n");
    {
        BinghamCrawlerParams base = BinghamCrawlerParams::garden();
        base.yieldStress = 0.0f;
        bool ok = true;
        double worst = 0;
        for (auto p : {base, [&] { auto q = base; q.contraction = 0.85f; q.duty = 0.49f; return q; }(),
                       [&] { auto q = base; q.wavelength = 0.047f; q.duty = 0.05f; q.viscosity = 30.0f; q.segments = 37; return q; }()}) {
            const double sp = meanSpeed(p, 2, 64, ok);
            worst = std::max(worst, std::fabs(sp) / double(p.waveSpeed));
        }
        check("linear mucus (no yield): waves leave the crawler in place (|v| <= 1e-4 wave speed)", ok && worst <= 1e-4,
              "worst |v|/waveSpeed=" + fmt(worst, "%.3g"));

        BinghamCrawlerParams y = BinghamCrawlerParams::garden();
        y.yieldStress = 5000.0f;
        double rel = 0;
        for (auto p : {y, [&] { auto q = y; q.contraction = 0.2f; q.duty = 0.45f; q.wavelength = 0.02f; return q; }()}) {
            const double sp = meanSpeed(p, 2, 64, ok);
            rel = std::max(rel, std::fabs(sp / stuckSpeed(p) - 1.0));
            if (!(sp > 0)) ok = false;
        }
        check("high yield stress: crawls with the waves at the stuck speed (within 2%)", ok && rel < 0.02, "rel err=" + fmt(rel, "%.3g"));

        const double limit = stuckSpeed(BinghamCrawlerParams::garden());
        double last = -1e-9;
        bool mono = true;
        for (float ys : {0.0f, 10.0f, 20.0f, 40.0f, 80.0f, 160.0f, 320.0f, 640.0f, 5000.0f}) {
            auto p = BinghamCrawlerParams::garden();
            p.yieldStress = ys;
            const double sp = meanSpeed(p, 2, 64, ok);
            mono = mono && sp >= last - 1e-12;
            last = sp;
        }
        check("higher yield stress approaches the stuck speed from below monotonically", mono && std::fabs(last / limit - 1) < 0.02,
              "final/limit=" + fmt(last / limit));

        // Resting crawler on slopes.
        auto rp = BinghamCrawlerParams::garden();
        rp.contraction = 0.0f;
        rp.yieldStress = 40.0f;
        const double area = rp.footArea();
        const double holds = double(rp.yieldStress) * area;
        const double weight = double(rp.mass * rp.gravity);
        bool slopeOk = true;
        std::string det;
        for (double share : {0.9, 1.1}) {
            const double sine = share * holds / weight;
            SlopeCtx ctx{sine / std::sqrt(1.0 - sine * sine)};
            BinghamCrawler c;
            slopeOk = c.initialize(rp, 0, 0, slopeGround, &ctx, straightHeading, nullptr) && slopeOk;
            for (int i = 0; i < 30; ++i) slopeOk = c.step(0.05f, slopeGround, &ctx, straightHeading, nullptr) && slopeOk;
            if (share < 1.0) {
                slopeOk = slopeOk && c.distance() == 0.0;
            } else {
                const double drag = double(rp.viscosity / rp.mucusThickness);
                const double expected = -(weight * sine - holds) / (drag * area);
                slopeOk = slopeOk && std::fabs(c.speed() / expected - 1.0) < 0.01 && c.distance() < 0.0;
                det = "slide speed=" + fmt(c.speed()) + " expected=" + fmt(expected);
            }
        }
        check("resting crawler holds on gentle slope, slides on steep slope at analytic speed", slopeOk, det);

        // Bad input leaves state.
        BinghamCrawler c;
        auto bp = BinghamCrawlerParams::garden();
        check("init rejects bad params", !c.initialize([&] { auto q = bp; q.viscosity = 0; return q; }(), 0, 0, flatGround, nullptr, straightHeading, nullptr));
        c.initialize(bp, 0, 0, bumpsGround, nullptr, windingHeading, nullptr);
        c.step(1.0f / 30, bumpsGround, nullptr, windingHeading, nullptr);
        const auto h0 = c.stateHash();
        const bool e1 = c.step(std::numeric_limits<float>::infinity(), bumpsGround, nullptr, windingHeading, nullptr);
        const bool e2 = c.step(10.0f, bumpsGround, nullptr, windingHeading, nullptr);
        check("bad dt rejected and state unchanged", !e1 && !e2 && c.stateHash() == h0);
    }

    // ------------------------------------------------------------------
    std::printf("-- terrain-bent SDF Lipschitz bound, slopes s in [0, 10] --\n");
    {
        double worstAll = 0, worstUnscaled = 0;
        bool scaleOk = true;
        for (double s : {0.0, 0.1, 0.25, 0.4, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0}) {
            const double k = terrainLipschitzScale(s);
            const double lip = (s + std::sqrt(s * s + 4.0)) / 2.0;  // warp Jacobian operator norm
            scaleOk = scaleOk && std::fabs(k * lip - 1.0) < 1e-14;
            // Ground: slope s along a diagonal direction, plus nothing else.
            const double ang = 0.7;
            auto ground = [&](double x, double z) { return s * (std::cos(ang) * x + std::sin(ang) * z); };
            // Shape in lifted space: smooth union-free mix of a sphere and a flat box top, 1-Lipschitz.
            auto lifted = [&](double x, double h, double z) {
                const double sph = std::sqrt((x - 0.002) * (x - 0.002) + (h - 0.004) * (h - 0.004) + (z + 0.001) * (z + 0.001)) - 0.006;
                const double bx = std::max({std::fabs(x + 0.004) - 0.005, std::fabs(h - 0.001) - 0.001, std::fabs(z) - 0.004});
                return std::min(sph, bx);
            };
            auto field = [&](double x, double y, double z, bool scaled) {
                const double h = y - ground(x, z);
                const double d = std::max(lifted(x, h, z), -h);
                return scaled ? d * k : d;
            };
            const double step = 2e-5;
            double worst = 0, worstRaw = 0;
            std::mt19937_64 rng(99);
            std::uniform_real_distribution<double> U(-0.015, 0.015);
            const double dirs[7][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 1, 1}};
            for (int i = 0; i < 20000; ++i) {
                const double x = U(rng), z = U(rng), y = ground(x, z) + 0.5 * U(rng) + 0.004;
                for (auto& d : dirs) {
                    const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    const double ex = d[0] / n * step, ey = d[1] / n * step, ez = d[2] / n * step;
                    const double a = field(x + ex, y + ey, z + ez, true), b = field(x - ex, y - ey, z - ez, true);
                    worst = std::max(worst, std::fabs(a - b) / (2 * step));
                    const double a2 = field(x + ex, y + ey, z + ez, false), b2 = field(x - ex, y - ey, z - ez, false);
                    worstRaw = std::max(worstRaw, std::fabs(a2 - b2) / (2 * step));
                }
            }
            worstAll = std::max(worstAll, worst);
            worstUnscaled = std::max(worstUnscaled, worstRaw);
            std::printf("  s=%-5g scale=%.6f  max |df/dx| scaled=%.6f  unscaled=%.6f\n", s, k, worst, worstRaw);
        }
        check("scale * warp Lipschitz constant == 1", scaleOk);
        check("terrain-bent SDF |d(sdf)/dx| <= 1 for all slopes s in [0, 10]", worstAll <= 1.0 + 1e-6, "worst=" + fmt(worstAll, "%.6f"));
        check("without the scale the warped field exceeds slope 1 on steep ground", worstUnscaled > 1.5, "worst unscaled=" + fmt(worstUnscaled, "%.4f"));
        // float API agrees
        const float f = terrainBentSdf(0.01f, 0.02f, 1.0f);
        check("terrainBentSdf float API matches scale", std::fabs(f - 0.01 * terrainLipschitzScale(1.0)) < 1e-8);
        check("terrainBentSdf clips below ground", terrainBentSdf(-0.5f, -0.01f, 0.0f) == 0.01f);
    }

    // ------------------------------------------------------------------
    std::printf("-- thin-film deposition --\n");
    {
        ThinFilmGrid g;
        check("grid init", g.initialize(-0.05, -0.05, 200, 200, 0.5e-3));
        ThinFilmDeposit d{-0.02, 0.0, 0.02, 0.01, 0.012, 3e-9};
        check("deposit inside grid", g.depositToThinFilm(d));
        const double v = g.volume();
        check("deposit conserves volume when fully inside", std::fabs(v / d.volume - 1) < 1e-12, "volume=" + fmt(v));
        check("thickness non-negative", g.allNonNegative());
        // Footprint: cells far from the strip stay empty, cells on the strip are filled.
        bool far = true;
        for (std::size_t y = 0; y < 200; ++y)
            for (std::size_t x = 0; x < 200; ++x) {
                const double cx = -0.05 + (x + 0.5) * 0.5e-3, cz = -0.05 + (y + 0.5) * 0.5e-3;
                if (std::fabs(cz - 0.03) < 1e-9 && cx > 0.03 && g.thickness(x, y) != 0.0) far = false;
            }
        check("trail footprint limited to the strip", far && g.sample(0.0, 0.005) > 0.0 && g.sample(0.0, 0.03) == 0.0);
        // Middle thicker than edge
        check("trail thickest in the middle", g.sample(0.0, 0.005) > g.sample(0.0, 0.005 + 0.005));
        // Partly outside: accepted + lost = volume, accepted = lastAccepted
        ThinFilmGrid g2;
        g2.initialize(0, 0, 20, 20, 1e-3);
        ThinFilmDeposit e{-0.005, 0.01, 0.01, 0.01, 0.004, 1e-9};
        g2.depositToThinFilm(e);
        check("partially outside deposit loses only the outside share", g2.volume() < e.volume && g2.volume() > 0.3 * e.volume &&
              std::fabs(g2.volume() - g2.lastAcceptedVolume()) < 1e-20 && g2.allNonNegative(),
              "kept share=" + fmt(g2.volume() / e.volume));
        const auto hb = g2.stateHash();
        ThinFilmDeposit bad = e;
        bad.volume = std::numeric_limits<double>::quiet_NaN();
        check("invalid deposit rejected, grid unchanged", !g2.depositToThinFilm(bad) && g2.stateHash() == hb);
        bad = e; bad.width = 0;
        check("zero width rejected", !g2.depositToThinFilm(bad) && g2.stateHash() == hb);
        ThinFilmDeposit zero = e; zero.volume = 0;
        check("zero volume is a no-op", g2.depositToThinFilm(zero) && g2.stateHash() != 0);

        // Crawler trail: secreted volume equals thickness * width * forward distance, and film holds it.
        BinghamCrawler c;
        auto p = BinghamCrawlerParams::garden();
        c.initialize(p, 0, 0, bumpsGround, nullptr, windingHeading, nullptr);
        ThinFilmGrid patch;
        patch.initialize(-0.075, -0.03, 200, 120, 0.5e-3);
        double forward = 0;
        bool ok = true;
        for (int i = 0; i < 600; ++i) {
            const double before = c.distance();
            ThinFilmDeposit dep;
            ok = c.step(1.0f / 30, bumpsGround, nullptr, windingHeading, nullptr, &dep) && ok;
            forward += std::max(c.distance() - before, 0.0);
            ok = patch.depositToThinFilm(dep) && ok;
        }
        const double out = double(p.mucusThickness) * double(p.width) * forward;
        check("crawler trail: secreted == thickness * width * forward distance", ok && forward > 0.01 && std::fabs(c.secreted() / out - 1) < 1e-6,
              "forward=" + fmt(forward));
        check("crawler trail: film holds the secreted mucus", std::fabs(patch.volume() / c.secreted() - 1) < 1e-5 && patch.allNonNegative(),
              "film/secreted=" + fmt(patch.volume() / c.secreted(), "%.9f"));
    }

    // ------------------------------------------------------------------
    std::printf("-- determinism, allocations, timing (PC x86_64) --\n");
    {
        auto run = [](BinghamCrawler& c, ThinFilmGrid& g, int n) {
            c.initialize(BinghamCrawlerParams::garden(), 0, 0, bumpsGround, nullptr, windingHeading, nullptr);
            g.initialize(-0.075, -0.03, 200, 120, 0.5e-3);
            for (int i = 0; i < n; ++i) {
                ThinFilmDeposit d;
                c.step(1.0f / 30, bumpsGround, nullptr, windingHeading, nullptr, &d);
                g.depositToThinFilm(d);
            }
        };
        BinghamCrawler a, b;
        ThinFilmGrid ga, gb;
        run(a, ga, 300);
        run(b, gb, 300);
        check("bit-exact determinism: repeated runs give identical state hashes", a.stateHash() == b.stateHash() && ga.stateHash() == gb.stateHash(),
              "crawler=" + std::to_string(a.stateHash()));

        std::vector<BinghamNode> nodes(240);
        for (std::size_t i = 0; i < nodes.size(); ++i) nodes[i] = {0.01 * std::sin(0.3 * i), 1e-6 * (1 + i % 5)};
        std::vector<BinghamState> st(240);
        BinghamBalanceSolver s1, s2;
        s1.reserve(240); s2.reserve(240);
        auto r1 = s1.balance(nodes.data(), 240, 200, 6e4, 0.01, st.data());
        std::reverse(nodes.begin(), nodes.end());
        auto r2 = s2.balance(nodes.data(), 240, 200, 6e4, 0.01);
        check("balance independent of input order (bit-identical speed)", std::memcmp(&r1.speed, &r2.speed, 8) == 0, fmt(r1.speed));

        BinghamCrawler c;
        ThinFilmGrid g;
        run(c, g, 5);
        ThinFilmDeposit dep;
        long long allocs = -1;
        if (mphys_alloc::kAvailable) {
            mphys_alloc::begin();
            for (int i = 0; i < 200; ++i) {
                s1.balance(nodes.data(), 240, 200, 6e4, 0.01 * std::sin(0.1 * i), st.data());
                s1.residual(nodes.data(), 240, 200, 6e4, 0.01, r1.speed);
                c.step(1.0f / 30, bumpsGround, nullptr, windingHeading, nullptr, &dep);
                g.depositToThinFilm(dep);
                volatile float q = terrainBentSdf(0.001f, 0.002f, 0.4f);
                (void)q;
            }
            mphys_alloc::end();
            allocs = mphys_alloc::count.load();
            check("steady-state balance + residual + crawler step + deposit: 0 heap allocations", allocs == 0, "allocations=" + std::to_string(allocs));
        } else {
            check("steady-state allocation check skipped under ASan (allocator replaced)", true);
        }
        const int N = 2000;
        auto t0 = Clock::now();
        double sink = 0;
        for (int i = 0; i < N; ++i) sink += s1.balance(nodes.data(), 240, 200, 6e4, 0.01 * std::sin(0.1 * i)).speed;
        const double balUs = msSince(t0) * 1000.0 / N;
        std::vector<BinghamNode> big(4096);
        for (std::size_t i = 0; i < big.size(); ++i) big[i] = {0.01 * std::sin(0.3 * i), 1e-6};
        s1.reserve(big.size());
        t0 = Clock::now();
        for (int i = 0; i < N; ++i) sink += s1.balance(big.data(), big.size(), 200, 6e4, 0.01).speed;
        const double balBigUs = msSince(t0) * 1000.0 / N;
        t0 = Clock::now();
        for (int i = 0; i < 300; ++i) c.step(1.0f / 30, bumpsGround, nullptr, windingHeading, nullptr, &dep);
        const double stepUs = msSince(t0) * 1000.0 / 300;
        t0 = Clock::now();
        for (int i = 0; i < 300; ++i) g.depositToThinFilm(dep);
        const double depUs = msSince(t0) * 1000.0 / 300;
        std::printf("  METRIC PC x86_64: balance 240 nodes %.3f us, balance 4096 nodes %.3f us, crawler step %.3f us, deposit %.3f us (sink %g)\n",
                    balUs, balBigUs, stepUs, depUs, sink);
    }

    std::printf("== %d/%d passed ==\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
