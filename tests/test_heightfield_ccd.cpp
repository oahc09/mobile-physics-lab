// S4 dynamic heightfield exact raycast and particle CCD tests.
#include "../tools/alloc_counter.hpp"

#include "mphys/heightfield_ccd.hpp"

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
std::string fmt(double v, const char* fmt = "%.5g") { char b[64]; std::snprintf(b, sizeof(b), fmt, v); return b; }

using namespace mphys;
using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

const float kNaN = std::numeric_limits<float>::quiet_NaN();
const float kInf = std::numeric_limits<float>::infinity();

// Deterministic hash in [0, 1).
double hash01(std::uint32_t i, std::uint32_t k) {
    std::uint32_t h = i * 0x9E3779B1u ^ (k + 0x7F4A7C15u) * 0x85EBCA77u;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return (h & 0xFFFFFFu) / double(0x1000000u);
}

// Samples from (-4, -3) to (6, 5) m, cell 0.25 (reference test map).
HeightfieldCCD makeMap(float (*fn)(double, double)) {
    HeightfieldCCD m;
    m.initialize(-4.0, -3.0, 0.25, 41, 33, [&](double x, double z) { return fn(x, z); });
    return m;
}
float ramp(double x, double z) { return float(0.2 * x - 0.1 * z + 0.5); }
bool cast(const HeightfieldCCD& m, Vec3 o, Vec3 d, HeightfieldHit& h) { return m.raycast(o, d, 0.0f, 100.0f, h); }

// Independent dense reference: march in small steps, detect above -> below, bisect.
struct DenseRef {
    const HeightfieldCCD* m;
    double step;
    double tMax;
    bool inside(const Vec3& p) const {
        const double u = (p.x - m->originX()) / m->cellSize();
        const double v = (p.z - m->originZ()) / m->cellSize();
        return u >= 0.0 && u <= m->nx() - 1 && v >= 0.0 && v <= m->nz() - 1;
    }
    // Returns t of first crossing from above, or -1.
    double march(const Vec3& o, const Vec3& d) const {
        bool above = false;
        const int n = int(tMax / step);
        double prevT = 0.0;
        for (int k = 0; k <= n; ++k) {
            const double t = k * step;
            const Vec3 p = o + d * t;
            if (!inside(p)) { above = false; prevT = t; continue; }
            const double h = m->sampleHeight(p.x, p.z);
            if (p.y > h) { above = true; prevT = t; continue; }
            if (above) {
                double a = prevT, b = t;
                for (int it = 0; it < 60; ++it) {
                    const double mid = 0.5 * (a + b);
                    const Vec3 q = o + d * mid;
                    if (q.y > m->sampleHeight(q.x, q.z)) a = mid; else b = mid;
                }
                return b;
            }
            prevT = t;
        }
        return -1.0;
    }
};

double waves(double x, double z) { return 0.6 * std::sin(2.3 * x) * std::sin(1.7 * z) + 0.2 * std::sin(5.0 * x + z); }
} // namespace

int main() {
    std::printf("== S4 heightfield CCD ==\n");

    // ---- reference: invalid construction ----
    {
        HeightfieldCCD m;
        std::vector<float> h(64, 0.0f);
        check("rejects < 2 samples", !m.initialize(0, 0, 0.1, 1, 5, h.data()) && !m.initialize(0, 0, 0.1, 5, 0, h.data()));
        bool badCell = true;
        for (float c : {0.0f, -0.1f, 9e-5f, 1.1e4f, kNaN, kInf}) badCell &= !m.initialize(0, 0, c, 4, 4, h.data());
        check("rejects invalid cell sizes", badCell);
        check("rejects far origins", !m.initialize(-2e6, 0, 0.1, 4, 4, h.data()) && !m.initialize(0, kNaN, 0.1, 4, 4, h.data()));
        bool badH = true;
        for (float bad : {kNaN, kInf, -kInf, 2e6f}) {
            std::vector<float> hh(16, 0.0f);
            hh[5] = bad;
            badH &= !m.initialize(0, 0, 0.1, 4, 4, hh.data());
        }
        check("rejects non-finite / huge heights", badH);
        check("accepts minimal 2x2", m.initialize(0, 0, 0.1, 2, 2, h.data()));
    }

    // ---- reference: heights and normals ----
    {
        HeightfieldCCD plane = makeMap(ramp);
        Vec3 n = Vec3{-0.2, 1.0, 0.1}.normalized();
        bool ok = true;
        for (auto p : {Vec2{-4.0, -3.0}, Vec2{0.13, 1.71}, Vec2{6.0, 5.0}}) {
            ok &= std::fabs(plane.sampleHeight(p.x, p.y) - ramp(p.x, p.y)) < 1e-6;
            ok &= (plane.sampleNormal(p.x, p.y) - n).len() < 1e-6;
            ok &= (plane.sampleBilinearNormal(p.x, p.y) - n).len() < 1e-6;
        }
        check("heights and normals follow the samples", ok);
        check("outside repeats the nearest edge", std::fabs(plane.sampleHeight(100.0, -100.0) - ramp(6.0, -3.0)) < 1e-6);
        check("NaN coordinate gives NaN height and +Y normal", std::isnan(plane.sampleHeight(kNaN, 0.0)) &&
              plane.sampleNormal(kNaN, 0.0).y == 1.0);
        HeightfieldCCD saddle;
        saddle.initialize(0, 0, 1.0, 2, 2, [](double x, double z) { return float(x * z); });
        check("bilinear patch reproduces x*z", std::fabs(saddle.sampleHeight(0.3, 0.6) - 0.18) < 1e-7);
    }

    // ---- reference: plane hit ----
    {
        HeightfieldCCD plane = makeMap(ramp);
        Vec3 o{-3.0, 4.0, -2.0}, d{0.5, -0.6, 0.4};
        HeightfieldHit h;
        bool hit = cast(plane, o, d, h);
        Vec3 n{-0.2, 1.0, 0.1};
        double t = (0.5 - n.dot(o)) / n.dot(d);
        check("plane hit matches analytic t", hit && std::fabs(h.t - t) < 1e-5, "t=" + fmt(h.t) + " ref=" + fmt(t));
        check("plane hit normal", hit && (h.normal - n.normalized()).len() < 1e-6);
        check("hit position = origin + dir t", hit && (h.position - (o + d * double(h.t))).len() < 1e-6);
    }

    // ---- reference: straight down, axes, edges ----
    {
        HeightfieldCCD plane = makeMap(ramp);
        bool ok = true;
        for (auto p : {Vec2{0, 0}, Vec2{1.13, -0.77}, Vec2{-4, -3}, Vec2{6, 5}, Vec2{6, -3}}) {
            HeightfieldHit h;
            ok &= cast(plane, Vec3{p.x, 5.0, p.y}, Vec3{0, -1, 0}, h) && std::fabs(h.t - (5.0 - ramp(p.x, p.y))) < 1e-5;
        }
        check("vertical rays down hit at the sampled height", ok);
        HeightfieldCCD hill = makeMap([](double x, double z) { return float(std::max(0.0, 1.0 - (x * x + z * z) / 4.0)); });
        bool ax = true;
        for (Vec3 d : {Vec3{1, 0, 0}, Vec3{-1, 0, 0}, Vec3{0, 0, 1}, Vec3{0, 0, -1}}) {
            Vec3 from = d * -2.9 + Vec3{0, 0.5, 0};
            HeightfieldHit h;
            bool hit = cast(hill, from, d, h);
            ax &= hit && std::fabs(h.t - (2.9 - std::sqrt(2.0))) < 0.01;
            if (hit) ax &= std::fabs(h.position.y - hill.sampleHeight(h.position.x, h.position.z)) < 1e-5;
        }
        check("horizontal axis-aligned rays hit the hill", ax);
        HeightfieldHit h;
        check("level ray above the summit misses", !cast(hill, Vec3{-2.9, 1.01, 0.0}, Vec3{1, 0, 0}, h));
    }

    // ---- reference: two crossings inside one cell ----
    {
        HeightfieldCCD saddle;
        saddle.initialize(0, 0, 1.0, 2, 2, [](double x, double z) { return float(-x * z); });
        Vec3 o{0.0, 0.24, 0.0}, d{1.0, -1.0, 1.0};
        HeightfieldHit h;
        bool hit = saddle.raycast(o, d, 0.0f, 10.0f, h);
        check("two crossings in one cell: first root 0.4", hit && std::fabs(h.t - 0.4) < 1e-6, hit ? fmt(h.t) : "miss");
        check("start between the roots is below: no hit", !saddle.raycast(o, d, 0.5f, 10.0f, h));
    }

    // ---- reference: sharp peak, grazing ----
    {
        HeightfieldCCD peak;
        peak.initialize(-4.0, -3.0, 0.25, 41, 33, [](double x, double z) { return (x == 1.0 && z == 1.0) ? 1.0f : 0.0f; });
        HeightfieldHit h;
        bool hit = cast(peak, Vec3{-4.0, 0.9, 1.0}, Vec3{1, 0, 0}, h);
        check("grazing ray finds a single sharp peak", hit && std::fabs(h.position.x - 0.975) < 1e-5, hit ? fmt(h.position.x) : "miss");
    }

    // ---- reference: upwards and from below ----
    {
        HeightfieldCCD flat = makeMap([](double, double) { return 0.0f; });
        HeightfieldHit h;
        bool ok = true;
        for (Vec3 d : {Vec3{0, 1, 0}, Vec3{1, 0.1, 0}, Vec3{1, 0, 0}}) {
            ok &= !cast(flat, Vec3{0, 1, 0}, d, h);
            ok &= !cast(flat, Vec3{0, -1, 0}, d, h);
        }
        for (Vec3 d : {Vec3{0, -1, 0}, Vec3{0.3, -0.2, 0.1}, Vec3{0.3, 1.0, 0.1}}) ok &= !cast(flat, Vec3{0, -1, 0}, d, h);
        ok &= !cast(flat, Vec3{0, 0, 0}, Vec3{0.5, 0.5, 0}, h);
        check("rays upwards and from below pass", ok);
        HeightfieldCCD ridges = makeMap([](double x, double) { return (std::fabs(x) < 0.3 || std::fabs(x - 3.0) < 0.3) ? 2.0f : 0.0f; });
        bool rh = cast(ridges, Vec3{0.0, 1.0, 0.0}, Vec3{1, 0, 0}, h);
        check("from under a ridge, out on top, into the next ridge", rh && h.position.x > 2.5 && h.position.x < 3.0,
              rh ? fmt(h.position.x) : "miss");
    }

    // ---- reference: outside, range ----
    {
        HeightfieldCCD flat = makeMap([](double, double) { return 0.0f; });
        HeightfieldHit h;
        bool ok = true;
        for (auto p : {Vec2{-4.01, 0}, Vec2{6.01, 0}, Vec2{0, -3.01}, Vec2{0, 5.01}, Vec2{1e9, 1e9}})
            ok &= !cast(flat, Vec3{p.x, 1.0, p.y}, Vec3{0, -1, 0}, h);
        check("no surface outside the map", ok);
        Vec3 from{-10, 4, 1}, target{1, 0, 1};
        bool fh = cast(flat, from, target - from, h);
        check("from outside into the map hits", fh && (h.position - target).len() < 1e-5);
        check("crossing below before reaching the map: side is no wall", !cast(flat, Vec3{-10, 1, 1}, Vec3{1, -0.5, 0}, h));
        check("over the map and away misses", !cast(flat, Vec3{-10, 4, 1}, Vec3{1, -0.1, 0}, h));

        Vec3 o{0, 2, 0}, d{0, -1, 0};
        ok = !flat.raycast(o, d, 0.0f, 1.9f, h) && !flat.raycast(o, d, 2.1f, 9.0f, h);
        for (auto r : {Vec2{0, 2}, Vec2{1, 3}, Vec2{0, kInf}}) ok &= flat.raycast(o, d, float(r.x), float(r.y), h) && h.t == 2.0f;
        check("distance range respected", ok);
        ok = true;
        for (auto r : {Vec2{-1, 9}, Vec2{kNaN, 9}, Vec2{kInf, kInf}, Vec2{0, kNaN}, Vec2{3, 2}})
            ok &= !flat.raycast(o, d, float(r.x), float(r.y), h);
        check("invalid ranges rejected", ok);
    }

    // ---- reference: extreme rays never crash ----
    {
        HeightfieldCCD w;
        w.initialize(-4.0, -3.0, 0.25, 41, 33, [](double x, double z) { return float(std::sin(3.0 * x) * std::sin(2.0 * z)); });
        const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.25f, 1e-45f, -1e-30f, 1e30f, std::numeric_limits<float>::max(),
                              std::numeric_limits<float>::lowest(), kNaN, kInf, -kInf};
        int hits = 0, bad = 0;
        for (int a = 0; a < 6; ++a)
            for (int b = 0; b < 6; ++b)
                for (float x : vals)
                    for (float y : vals) {
                        float r[6] = {0.3f, 2.0f, 0.4f, 0.3f, -1.0f, 0.2f};
                        r[a] = x; r[b] = y;
                        Vec3 o{r[0], r[1], r[2]}, d{r[3], r[4], r[5]};
                        HeightfieldHit h;
                        bool hit = w.raycast(o, d, 0.0f, kInf, h);
                        const bool fin = std::isfinite(o.x) && std::isfinite(o.y) && std::isfinite(o.z) &&
                                         std::isfinite(d.x) && std::isfinite(d.y) && std::isfinite(d.z);
                        if ((!fin || (d.x == 0 && d.y == 0 && d.z == 0)) && hit) ++bad;
                        if (hit) {
                            if (!(h.t >= 0.0f) || !std::isfinite(h.normal.x + h.normal.y + h.normal.z)) ++bad;
                            ++hits;
                        }
                        HeightfieldHit s;
                        w.segmentCCD(o, o + d, 0.1f, s);
                    }
        check("invalid and extreme rays never crash and stay valid", bad == 0 && hits > 0,
              "hits=" + std::to_string(hits) + " bad=" + std::to_string(bad));
        HeightfieldCCD step;
        step.initialize(-4.0, -3.0, 0.25, 41, 33, [](double x, double) { return x > 0.0 ? 1.0f : 0.0f; });
        HeightfieldHit h;
        check("denormal creeping ray terminates", !step.raycast(Vec3{-1, 0.5, 0}, Vec3{1e-45, 0, 0}, 0.0f, kInf, h));
    }

    // ---- reference: rays in all directions vs fine march ----
    {
        HeightfieldCCD bumps;
        bumps.initialize(-4.0, -3.0, 0.25, 41, 33, [](double x, double z) { return float(waves(x, z)); });
        DenseRef ref{&bumps, 2e-5, 12.0};
        int found = 0, mismatch = 0, rays = 600;
        double maxErr = 0;
        for (int i = 0; i < rays; ++i) {
            auto r = [&](int k) { return hash01(i, k) * 2.0 - 1.0; };
            Vec3 o{1.0 + 7.0 * r(0), 1.5 * r(1), 1.0 + 6.0 * r(2)};
            Vec3 target{1.0 + 4.0 * r(3), 0.3 * r(4), 1.0 + 3.0 * r(5)};
            Vec3 d = target - o;
            HeightfieldHit h;
            bool hit = bumps.raycast(o, d, 0.0f, 12.0f, h);
            double rt = ref.march(o, d);
            if (rt >= 0 && hit) {
                if (!(h.t <= rt + 1e-4 && rt - h.t < 0.01)) ++mismatch;
                maxErr = std::max(maxErr, std::fabs(rt - h.t));
                ++found;
            } else if ((rt >= 0) != hit) ++mismatch;
        }
        check("rays in all directions match a fine march", mismatch == 0 && found > rays / 5,
              "found=" + std::to_string(found) + " mismatch=" + std::to_string(mismatch) + " maxErr=" + fmt(maxErr));
    }

    // ---- grazing-angle and seam sweep ----
    {
        // Steep cliffs and wave crests on a grid whose seams include integer lines.
        const int N = 129;
        HeightfieldCCD hf;
        hf.initialize(0, 0, 0.5, N, N, [](double x, double z) {
            double cliff = x > 20.0 ? 3.0 : 0.0;          // cliff along a grid line x = 20
            double crest = 1.2 * std::sin(0.9 * x) * std::cos(0.7 * z);
            double spike = (std::fabs(x - 40.0) < 0.26 && std::fabs(z - 33.0) < 0.26) ? 4.0 : 0.0;
            return float(cliff + crest + spike + 0.4 * std::sin(3.1 * z + x));
        });
        int total = 0, marchHits = 0, missed = 0, falseHits = 0;
        double maxErr = 0;
        // Horizontal and near-horizontal rays at many heights, along axes, diagonals and seam lines.
        for (int a = 0; a < 360; ++a) {
            const double ang = a * (2 * kPi / 360.0);
            for (int k = 0; k < 12; ++k) {
                const double y = -1.5 + 0.5 * k + 0.013;
                const double slope = (k % 3 == 0) ? 0.0 : ((k % 3 == 1) ? -0.002 : 0.001);
                // start outside, pass through; offset so some rays run exactly on seams / corners
                const double off = (k % 4 == 0) ? 0.0 : ((k % 4 == 1) ? 0.5 : 0.1234 * k);
                Vec3 d{std::cos(ang), slope, std::sin(ang)};
                Vec3 c{32.0 + off, y, 32.0 - off * 0.5};
                Vec3 o = c - d * 60.0;
                ++total;
                HeightfieldHit h;
                bool hit = hf.raycast(o, d, 0.0f, 120.0f, h);
                DenseRef ref{&hf, 2e-3, 120.0};
                double rt = ref.march(o, d);
                if (rt >= 0) {
                    ++marchHits;
                    if (!hit) ++missed;
                    else maxErr = std::max(maxErr, std::fabs(rt - h.t));
                } else if (hit) {
                    // The march can miss a thin graze the exact solver finds; verify the hit is real.
                    const Vec3 p = h.position;
                    if (std::fabs(p.y - hf.sampleHeight(p.x, p.z)) > 1e-3) ++falseHits;
                }
                if (hit) {
                    const Vec3 p = h.position;
                    if (std::fabs(p.y - hf.sampleHeight(p.x, p.z)) > 1e-3) ++falseHits;
                }
            }
        }
        // Rays travelling exactly along cell seams and diagonals, straight down onto seams and corners.
        int seamMiss = 0, seamRays = 0;
        for (int i = 0; i <= 128; ++i) {
            for (int mode = 0; mode < 3; ++mode) {
                const double x = i * 0.5, z = mode == 0 ? i * 0.5 : (mode == 1 ? 17.0 : 17.25);
                HeightfieldHit h;
                ++seamRays;
                if (!hf.raycast(Vec3{x, 10.0, z}, Vec3{0, -1, 0}, 0.0f, 20.0f, h)) ++seamMiss;
                else if (std::fabs(h.position.y - hf.sampleHeight(x, z)) > 1e-4) ++seamMiss;
                ++seamRays;
                if (!hf.raycast(Vec3{z, 10.0, x}, Vec3{0, -1, 0}, 0.0f, 20.0f, h)) ++seamMiss;
            }
        }
        check("grazing sweep: zero missed hits vs dense march", missed == 0 && marchHits > 500,
              "rays=" + std::to_string(total) + " marchHits=" + std::to_string(marchHits) + " missed=" + std::to_string(missed) +
              " falseHits=" + std::to_string(falseHits) + " maxErr=" + fmt(maxErr));
        check("grazing sweep: zero false hits", falseHits == 0);
        check("seam/corner vertical rays: zero holes", seamMiss == 0, "rays=" + std::to_string(seamRays) + " miss=" + std::to_string(seamMiss));
        std::printf("  METRIC grazing/seam misses = %d (of %d grazing rays, %d seam rays)\n", missed + seamMiss, total, seamRays);
    }

    // ---- dense reference agreement ----
    {
        const int N = 257;
        HeightfieldCCD hf;
        hf.initialize(0, 0, 0.25, N, N, [](double x, double z) {
            return float(1.5 * std::sin(0.35 * x) * std::cos(0.27 * z) + 0.5 * std::sin(1.3 * x + 0.7 * z) +
                         (x > 40 ? 2.5 : 0.0));
        });
        DenseRef ref{&hf, 1e-3, 200.0};
        int rays = 4000, both = 0, agree = 0, holes = 0, falseHits = 0, refHits = 0;
        double maxErr = 0;
        for (int i = 0; i < rays; ++i) {
            auto r = [&](int k) { return hash01(std::uint32_t(i), std::uint32_t(k)); };
            Vec3 o{70.0 * r(0) - 3.0, 6.0 * r(1) - 1.0, 70.0 * r(2) - 3.0};
            Vec3 tgt{64.0 * r(3), 3.0 * r(4) - 1.5, 64.0 * r(5)};
            Vec3 d = tgt - o;
            if (i % 3 == 0) o.y = 4.0 + 3.0 * r(1); // many from above
            HeightfieldHit h;
            bool hit = hf.raycast(o, d, 0.0f, 200.0f, h);
            double rt = ref.march(o, d);
            bool rh = rt >= 0 && rt <= 200.0;
            if (rh) ++refHits;
            if (rh && hit) {
                ++both;
                double err = std::fabs(rt - h.t);
                if (err <= 2e-3 + 1e-4 * rt) { ++agree; maxErr = std::max(maxErr, err); }
                else {
                    // The 1 mm march can step over a graze that touches and lifts off again.
                    DenseRef fine{&hf, 1e-6, 200.0};
                    double ft = fine.march(o, d);
                    double ferr = ft >= 0 ? std::fabs(ft - h.t) : 1e9;
                    maxErr = std::max(maxErr, ferr);
                    if (ferr <= 2e-3 + 1e-4 * rt) ++agree;
                }
            } else if (rh && !hit) ++holes;
            else if (!rh && hit) {
                const Vec3 p = h.position;
                // exact solver may catch a graze the march steps over; count as false only if not on surface
                if (std::fabs(p.y - hf.sampleHeight(p.x, p.z)) > 1e-3) ++falseHits;
                else { ++both; ++agree; }
            } else ++agree; // both miss: counted separately below
        }
        int bothMiss = agree - both;
        (void)bothMiss;
        double pct = 100.0 * agree / rays;
        check("dense reference agreement > 99.9%", pct > 99.9 && holes == 0,
              "agreement=" + fmt(pct, "%.4f") + "% rays=" + std::to_string(rays) + " refHits=" + std::to_string(refHits) +
              " holes=" + std::to_string(holes) + " falseHits=" + std::to_string(falseHits) + " maxTErr=" + fmt(maxErr));
        std::printf("  METRIC dense-reference agreement = %.4f%%, max t error (grazes re-checked at 1e-6) = %.3g, holes = %d\n", pct, maxErr, holes);

        // segment CCD vs dense reference on the same rays, radius 0, t as fraction.
        int sAgree = 0, sHoles = 0;
        double sMax = 0;
        for (int i = 0; i < rays; ++i) {
            auto r = [&](int k) { return hash01(std::uint32_t(i + 77), std::uint32_t(k)); };
            Vec3 o{70.0 * r(0) - 3.0, 4.0 + 3.0 * r(1), 70.0 * r(2) - 3.0};
            Vec3 p1{64.0 * r(3), 3.0 * r(4) - 2.5, 64.0 * r(5)};
            HeightfieldHit h;
            bool hit = hf.segmentCCD(o, p1, 0.0f, h);
            Vec3 d = p1 - o;
            double rt = ref.march(o, d);
            bool rh = rt >= 0 && rt <= 1.0;
            if (hit && h.startedOverlapping) {
                // Particle semantics: a centre that starts on or below the surface is a contact at t = 0.
                if (h.t == 0.0f && o.y <= hf.sampleHeight(o.x, o.z)) ++sAgree;
            } else if (rh && hit) {
                double err = std::fabs(rt - h.t);
                if (err <= 2e-3) { ++sAgree; sMax = std::max(sMax, err); }
                else {
                    DenseRef fine{&hf, 1e-6, 1.0};
                    double ft = fine.march(o, d);
                    double ferr = ft >= 0 ? std::fabs(ft - h.t) : 1e9;
                    sMax = std::max(sMax, ferr);
                    if (ferr <= 2e-3) ++sAgree;
                }
            }
            else if (rh && !hit) ++sHoles;
            else if (!rh && !hit) ++sAgree;
            else if (std::fabs(h.position.y - hf.sampleHeight(h.position.x, h.position.z)) <= 1e-3) ++sAgree;
        }
        double spct = 100.0 * sAgree / rays;
        check("segmentCCD agreement with dense reference > 99.9%", spct > 99.9 && sHoles == 0,
              "agreement=" + fmt(spct, "%.4f") + "% holes=" + std::to_string(sHoles) + " maxFracErr=" + fmt(sMax));
    }

    // ---- memory ratio and dynamic refresh ----
    {
        const int N = 256;
        HeightfieldCCD hf;
        hf.initialize(0, 0, 0.5, N, N, [](double x, double z) { return float(0.5 * std::sin(0.2 * x) + 0.3 * std::cos(0.3 * z)); });
        double ratio = 100.0 * double(hf.auxiliaryBytes()) / double(hf.heightBytes());
        check("auxiliary pyramid memory ~6.6% on 256x256", ratio > 6.0 && ratio < 7.2,
              "ratio=" + fmt(ratio, "%.3f") + "% level1=" + std::to_string(hf.level1Blocks()) + " level2=" + std::to_string(hf.level2Blocks()));
        std::printf("  METRIC aux memory ratio (256x256 samples) = %.3f%%\n", ratio);

        // Raise a bump; a downward ray that missed before must hit after refresh.
        HeightfieldCCD flat;
        flat.initialize(0, 0, 0.25, 128, 128, [](double, double) { return 0.0f; });
        HeightfieldHit h;
        bool before = flat.raycast(Vec3{10.0, 3.0, 10.0}, Vec3{0, -1, 0}, 0, 10, h);
        std::vector<float> nh = flat.heights();
        for (int j = 0; j < 128; ++j)
            for (int i = 0; i < 128; ++i) {
                double x = i * 0.25, z = j * 0.25;
                nh[j * 128 + i] = float(2.0 * std::exp(-((x - 10) * (x - 10) + (z - 10) * (z - 10)) / 4.0));
            }
        long long allocs = -1;
        mphys_alloc::begin();
        bool upd = flat.updateHeights(nh.data(), nh.size());
        mphys_alloc::end();
        allocs = mphys_alloc::count.load();
        bool after = flat.raycast(Vec3{10.0, 3.0, 10.0}, Vec3{0, -1, 0}, 0, 10, h);
        check("dynamic refresh updates hits", upd && before && after && std::fabs(h.t - 1.0) < 1e-3,
              "t after=" + fmt(h.t));
        if (mphys_alloc::kAvailable)
            check("dynamic refresh: zero heap allocations", allocs == 0, "allocs=" + std::to_string(allocs));

        // Animated waves: refresh each frame, queries stay correct, no allocation.
        HeightfieldCCD sea;
        const int M = 256;
        sea.initialize(0, 0, 0.5, M, M, [](double, double) { return 0.0f; });
        long long qalloc = 0;
        int wrong = 0;
        double refreshTotal = 0, queryTotal = 0;
        int queries = 0;
        const int frames = 60;
        for (int fr = 0; fr < frames; ++fr) {
            double time = fr / 60.0;
            auto tr = Clock::now();
            mphys_alloc::begin();
            sea.updateHeights([&](double x, double z) { return 0.6 * std::sin(0.5 * x - 2.0 * time) + 0.3 * std::cos(0.4 * z + 1.3 * time); });
            mphys_alloc::end();
            refreshTotal += msSince(tr);
            qalloc += mphys_alloc::count.load();
            auto tq = Clock::now();
            mphys_alloc::begin();
            for (int q = 0; q < 500; ++q) {
                double x = 127.0 * hash01(fr * 1000 + q, 1), z = 127.0 * hash01(fr * 1000 + q, 2);
                HeightfieldHit hh;
                bool hit = sea.raycast(Vec3{x, 5.0, z}, Vec3{0.1, -1, 0.05}, 0, 20, hh);
                ++queries;
                if (!hit) {
                    // Near the +x/+z border the slanted ray may leave the map before reaching the surface.
                    DenseRef ref{&sea, 1e-3, 20.0};
                    if (ref.march(Vec3{x, 5.0, z}, Vec3{0.1, -1, 0.05}) >= 0.0) ++wrong;
                    continue;
                }
                if (std::fabs(hh.position.y - sea.sampleHeight(hh.position.x, hh.position.z)) > 1e-4) ++wrong;
            }
            mphys_alloc::end();
            queryTotal += msSince(tq);
            qalloc += mphys_alloc::count.load();
        }
        check("animated wave refresh keeps hits on the surface", wrong == 0, "wrong=" + std::to_string(wrong));
        if (mphys_alloc::kAvailable)
            check("steady state: zero heap allocations (refresh + queries)", qalloc == 0, "allocs=" + std::to_string(qalloc));
        std::printf("  METRIC [PC x86_64 GCC Release] refresh 256x256 = %.4f ms/frame, raycast = %.4f us/query\n",
                    refreshTotal / frames, 1000.0 * queryTotal / queries);
        std::printf("  METRIC steady-state allocations = %lld%s\n", qalloc, mphys_alloc::kAvailable ? "" : " (counter unavailable under ASan)");

        // Reject bad update, keep old state.
        std::vector<float> bad = sea.heights();
        float keep = sea.sampleHeight(3.0, 3.0);
        bad[10] = kNaN;
        check("update with NaN rejected, state kept", !sea.updateHeights(bad.data(), bad.size()) && sea.sampleHeight(3.0, 3.0) == keep);
    }

    // ---- block skipping count and sphere-trace comparison ----
    {
        // Reference unit test: a ray over low ground reads one bound per coarse block.
        HeightfieldCCD peak;
        peak.initialize(0, 0, 1.0, 257, 33, [](double x, double z) { return (x == 8.0 && z == 32.0) ? 1.0f : 0.0f; });
        HeightfieldQueryStats st;
        HeightfieldHit h;
        bool hit = peak.raycast(Vec3{0.0, 0.5, 4.5}, Vec3{1, 0, 0}, 0.0f, kInf, h, &st);
        check("ray over low ground reads one bound per 16-cell block", !hit && st.boundReads == 256 / 16,
              "boundReads=" + std::to_string(st.boundReads));
    }
    {
        // Grazing camera-like rays over a sea and over rocky terrain.
        const int N = 512;
        for (int scene = 0; scene < 2; ++scene) {
            HeightfieldCCD hf;
            hf.initialize(0, 0, 0.6, N, N, [&](double x, double z) {
                if (scene == 0) return float(0.8 * std::sin(2 * kPi * (0.3 * x - z) / 12.0 + 0.75) + 0.3 * std::sin(0.9 * x + 0.4 * z));
                double r = std::sin(0.05 * x) * std::cos(0.04 * z) + 0.5 * std::sin(0.11 * z + 0.03 * x);
                double ridge = 1.0 - std::fabs(r);
                return float(26.0 * ridge * ridge - 13.0);
            });
            const double eye = scene == 0 ? 2.5 : 6.0;
            // camera near the edge, looking slightly down
            double bestH = -1e9, cx = 0, cz = 0;
            for (int i = 0; i < 1540; ++i) {
                double x = 120.0 + 2.0 * (i % 35), z = 2.0 + (i / 35);
                double hh = hf.sampleHeight(x, z);
                if (hh > bestH) { bestH = hh; cx = x; cz = z; }
            }
            Vec3 cam{cx, std::max(0.0, bestH) + eye, cz};
            Vec3 fwd = Vec3{0.0, -0.08, 1.0}.normalized();
            Vec3 right{1, 0, 0};
            Vec3 up = Vec3{fwd.z * 0 - fwd.y * 0, 0, 0}; // placeholder
            (void)up;
            // build camera basis
            Vec3 f = fwd;
            Vec3 rr = Vec3{f.z, 0, -f.x}.normalized();
            Vec3 uu{rr.y * f.z - rr.z * f.y, rr.z * f.x - rr.x * f.z, rr.x * f.y - rr.y * f.x};
            const int W = 64, H = 36;
            const double tanHalf = std::tan(36.0 * kPi / 360.0);
            double ours = 0, oursReads = 0, traced = 0, tracedReads = 0, tracedLost = 0, hits = 0;
            int rays = 0;
            double tOurs = 0, tTrace = 0;
            for (int py = 0; py < H; ++py)
                for (int px = 0; px < W; ++px) {
                    double sx = (2.0 * (px + 0.5) / W - 1.0) * tanHalf * double(W) / H;
                    double sy = (1.0 - 2.0 * (py + 0.5) / H) * tanHalf;
                    Vec3 d = (f + rr * sx + uu * sy).normalized();
                    ++rays;
                    HeightfieldQueryStats s1, s2;
                    HeightfieldHit h1, h2;
                    auto t0 = Clock::now();
                    bool a = hf.raycast(cam, d, 0.0f, 280.0f, h1, &s1);
                    tOurs += msSince(t0);
                    auto t1 = Clock::now();
                    bool b = hf.sphereTrace(cam, d, 0.0f, 280.0f, 256, 1e-3f, h2, &s2);
                    tTrace += msSince(t1);
                    ours += s1.boundReads + s1.cellsVisited;
                    oursReads += s1.memoryReads();
                    traced += s2.cellsVisited;
                    tracedReads += s2.heightReads;
                    if (a) ++hits;
                    if (a && !b) tracedLost += 1;
                    (void)right;
                }
            double qOurs = ours / rays, qTrace = traced / rays;
            check(scene == 0 ? "sea: block-skipping DDA uses fewer queries than sphere trace" : "rock: block-skipping DDA uses fewer queries than sphere trace",
                  qOurs < qTrace, "dda=" + fmt(qOurs) + " sphere=" + fmt(qTrace) + " hits=" + fmt(hits) + " sphereLost=" + fmt(tracedLost));
            std::printf("  METRIC [PC x86_64 GCC Release] %s: DDA queries/ray %.2f (reads %.2f), sphere trace steps/ray %.2f (reads %.2f), reduction %.2fx; time DDA %.3f us, sphere %.3f us per ray\n",
                        scene == 0 ? "sea" : "rock", qOurs, oursReads / rays, qTrace, tracedReads / rays, qTrace / qOurs,
                        1000.0 * tOurs / rays, 1000.0 * tTrace / rays);
        }
    }

    // ---- high-speed particle CCD ----
    {
        HeightfieldCCD sea;
        const int M = 200;
        sea.initialize(0, 0, 0.5, M, M, [](double x, double z) { return float(0.7 * std::sin(0.4 * x) * std::cos(0.3 * z)); });
        int missed = 0, tested = 0;
        double maxErr = 0;
        for (int fr = 0; fr < 20; ++fr) {
            double time = fr * 0.05;
            sea.updateHeights([&](double x, double z) { return 0.7 * std::sin(0.4 * x - 1.5 * time) * std::cos(0.3 * z + time); });
            for (int p = 0; p < 300; ++p) {
                auto r = [&](int k) { return hash01(std::uint32_t(fr * 1000 + p), std::uint32_t(k)); };
                Vec3 p0{5.0 + 85.0 * r(0), 3.0 + 4.0 * r(1), 5.0 + 85.0 * r(2)};
                // fast: crosses many cells in one step (up to ~30 m)
                double speed = 5.0 + 25.0 * r(3);
                Vec3 dir{(r(4) - 0.5) * 1.5, -0.3 - r(5), (r(6) - 0.5) * 1.5};
                dir = dir.normalized();
                Vec3 p1 = p0 + dir * speed;
                float radius = (p % 3 == 0) ? 0.0f : ((p % 3 == 1) ? 0.05f : 0.3f); // raindrop, leaf, debris
                HeightfieldHit h;
                bool hit = sea.segmentCCD(p0, p1, radius, h);
                // dense reference on the centre path against the lifted surface
                const double off = sea.radiusClearance(radius);
                DenseRef ref{&sea, 1e-4, 1.0};
                // march manually with offset
                double rt = -1;
                {
                    bool above = false;
                    double prev = 0;
                    Vec3 d = p1 - p0;
                    for (int k = 0; k <= 10000; ++k) {
                        double t = k * 1e-4;
                        Vec3 q = p0 + d * t;
                        double u = q.x / 0.5, v = q.z / 0.5;
                        bool in = u >= 0 && u <= M - 1 && v >= 0 && v <= M - 1;
                        if (!in) { above = false; prev = t; continue; }
                        double hh = sea.sampleHeight(q.x, q.z) + off;
                        if (q.y > hh) { above = true; prev = t; continue; }
                        if (above || (k == 0)) { rt = t; break; }
                        prev = t;
                    }
                    (void)prev; (void)ref;
                }
                ++tested;
                if (rt >= 0) {
                    if (!hit) ++missed;
                    else maxErr = std::max(maxErr, std::fabs(rt - h.t) * speed);
                }
            }
        }
        check("high-speed particle CCD: no missed contacts on dynamic waves", missed == 0 && tested > 1000,
              "tested=" + std::to_string(tested) + " missed=" + std::to_string(missed) + " maxDistErr=" + fmt(maxErr));

        // Particle already touching at p0.
        HeightfieldHit h;
        bool s = sea.segmentCCD(Vec3{20, -5, 20}, Vec3{21, -6, 20}, 0.1f, h);
        check("particle starting below the surface reports overlap at t=0", s && h.t == 0.0f && h.startedOverlapping);
        check("negative radius rejected", !sea.segmentCCD(Vec3{20, 5, 20}, Vec3{21, -6, 20}, -1.0f, h));
        // radius lifts contact: drop straight down
        HeightfieldHit h0, h1;
        Vec3 a{20.3, 5, 20.2}, b{20.3, -5, 20.2};
        bool c0 = sea.segmentCCD(a, b, 0.0f, h0), c1 = sea.segmentCCD(a, b, 0.5f, h1);
        check("radius makes contact earlier", c0 && c1 && h1.t < h0.t, "t0=" + fmt(h0.t) + " t1=" + fmt(h1.t));
    }


    // ---- S17: far-boundary vertical rays (PR #126) ----
    {
        auto down = [](const HeightfieldCCD& m, double x, double z, HeightfieldHit& h) {
            return m.raycast(Vec3{x, 1.0, z}, Vec3{0, -1, 0}, 0.0f, 10.0f, h);
        };
        HeightfieldHit h;
        // Reference case: 0.3f / 0.1f = 3.0000000745 cells in double, past the last of 3.
        HeightfieldCCD fx, fz;
        fx.initialize(0, 0, double(0.1f), 4, 2, [](double, double) { return 0.0f; });
        fz.initialize(0, 0, double(0.1f), 2, 4, [](double, double) { return 0.0f; });
        bool a = down(fx, double(0.3f), 0.05, h) && h.t == 1.0f;
        bool b = down(fz, 0.05, double(0.3f), h) && h.t == 1.0f;
        check("S17 far edge: vertical ray on x = 0.3f (cell 0.1) hits", a);
        check("S17 far edge: vertical ray on z = 0.3f (cell 0.1) hits", b);
        check("S17 far edge: just past the edge still misses",
              !down(fx, double(0.3001f), 0.05, h) && !down(fz, 0.05, double(0.3001f), h));

        int cases = 0, missScalar = 0, missBatch = 0, mismatchBatch = 0, falseHit = 0, axisMiss = 0;
        const double origins[] = {0.0, -4.0, 0.7, 1000.3, -250.25};
        const double cells[] = {0.0137, 0.1, 0.3, 0.25, 0.7};
        for (double origin : origins) {
            for (double cell : cells) {
                for (int n = 2; n < 40; ++n) {
                    HeightfieldCCD m;
                    m.initialize(origin, origin, cell, n, n, [](double, double) { return 0.25f; });
                    const double inside = origin + 0.5 * cell;
                    // The far edge as f32 arithmetic puts it, and as double arithmetic puts it.
                    const float edgeF = static_cast<float>(origin) + static_cast<float>(n - 1) * static_cast<float>(cell);
                    const double edgeD = origin + double(n - 1) * cell;
                    const double edges[2] = {double(edgeF), edgeD};
                    for (double e : edges) {
                        ++cases;
                        HeightfieldHit hx, hz, hc;
                        bool okx = down(m, e, inside, hx) && std::fabs(hx.t - (1.0f - 0.25f)) < 1e-6f;
                        bool okz = down(m, inside, e, hz) && std::fabs(hz.t - 0.75f) < 1e-6f;
                        bool okc = down(m, e, e, hc) && std::fabs(hc.t - 0.75f) < 1e-6f;
                        // Straight up from below the flat surface never crosses from above.
                        bool up = m.raycast(Vec3{e, -1.0, e}, Vec3{0, 1, 0}, 0.0f, 10.0f, h);
                        if (!okx || !okz || !okc || up) ++missScalar;
                        // Axis-aligned but not vertical: dx == 0 with dz != 0, and dz == 0 with dx != 0.
                        HeightfieldHit ha, hb;
                        bool oka = m.raycast(Vec3{e, 1.0, inside - 0.25 * cell}, Vec3{0, -1, 1e-3 * cell}, 0.0f, 10.0f, ha);
                        bool okb = m.raycast(Vec3{inside - 0.25 * cell, 1.0, e}, Vec3{1e-3 * cell, -1, 0}, 0.0f, 10.0f, hb);
                        if (!oka || !okb) ++axisMiss;
                        // S10 batch path must agree bit for bit.
                        Vec3 os[4] = {Vec3{e, 1.0, inside}, Vec3{inside, 1.0, e}, Vec3{e, 1.0, e}, Vec3{e, 1.0, inside}};
                        Vec3 ds[4] = {Vec3{0, -1, 0}, Vec3{0, -1, 0}, Vec3{0, -1, 0}, Vec3{0, -1, 0}};
                        HeightfieldHit bh[4], sh[4];
                        std::uint8_t flags[4] = {0, 0, 0, 0};
                        m.queryBatch4(os, ds, 0.0f, 10.0f, bh);
                        m.queryBatchRays(os, ds, 4, 0.0f, 10.0f, sh, flags);
                        for (int l = 0; l < 4; ++l) {
                            HeightfieldHit ref;
                            bool hr = m.raycast(os[l], ds[l], 0.0f, 10.0f, ref);
                            if (!hr) ++missBatch;
                            auto same = [](const HeightfieldHit& p, const HeightfieldHit& q) {
                                return std::memcmp(&p.t, &q.t, sizeof(float)) == 0 && p.ix == q.ix && p.iz == q.iz &&
                                       std::memcmp(&p.normal.y, &q.normal.y, sizeof(double)) == 0;
                            };
                            if (!hr || !same(bh[l], ref) || !same(sh[l], ref) || flags[l] != 1) ++mismatchBatch;
                        }
                        // Particle CCD straight down onto the far edge.
                        HeightfieldHit ch;
                        if (!m.segmentCCD(Vec3{e, 1.0, e}, Vec3{e, -1.0, e}, 0.0f, ch)) ++missScalar;
                    }
                    // Beyond the farther of the two edges: no surface.
                    const double far = std::max(double(edgeF), edgeD);
                    const double out = far + 1e-3 * cell; // clearly past both edges
                    if (down(m, out, inside, h) || down(m, inside, out, h) || down(m, out, out, h)) ++falseHit;
                }
            }
        }
        check("S17 far edge: vertical / corner rays hit on f32 and f64 edges", missScalar == 0,
              "cases=" + std::to_string(cases) + " miss=" + std::to_string(missScalar));
        check("S17 far edge: axis-aligned (dx==0 or dz==0) rays on the far edge hit", axisMiss == 0,
              "miss=" + std::to_string(axisMiss));
        check("S17 far edge: queryBatch4 / queryBatchRays bit-identical to scalar and hit",
              mismatchBatch == 0 && missBatch == 0, "mismatch=" + std::to_string(mismatchBatch));
        check("S17 far edge: rays beyond the far edge still miss", falseHit == 0, "falseHits=" + std::to_string(falseHit));
    }

    // ---- S17: 8-level coarse pyramid leap is bit-identical to the 2-level walk ----
    {
        auto towers = [](double x, double z) {
            int i = static_cast<int>(std::floor(x / 4.0)), j = static_cast<int>(std::floor(z / 4.0));
            int a = ((i * 7 + j * 13) % 97 + 97) % 97;
            return a == 0 ? 9.0f : 0.05f * static_cast<float>(((i + j) % 5 + 5) % 5);
        };
        auto bitsEq = [](float p, float q) { return std::memcmp(&p, &q, sizeof(float)) == 0; };
        auto sameHit = [&](bool ha, const HeightfieldHit& a, bool hb, const HeightfieldHit& b) {
            if (ha != hb) return false;
            if (!ha) return true;
            return bitsEq(a.t, b.t) && bitsEq(a.distance, b.distance) && a.ix == b.ix && a.iz == b.iz &&
                   a.startedOverlapping == b.startedOverlapping &&
                   std::memcmp(&a.position, &b.position, sizeof(Vec3)) == 0 &&
                   std::memcmp(&a.normal, &b.normal, sizeof(Vec3)) == 0 &&
                   std::memcmp(&a.surfacePoint, &b.surfacePoint, sizeof(Vec3)) == 0;
        };
        struct Spec { int nx, nz; double cell, ox, oz; int kind; };
        const Spec specs[] = {{64, 64, 0.5, 0.0, 0.0, 0},     {256, 256, 0.25, -10.0, 3.0, 0},
                              {512, 512, 0.2, 5.0, -5.0, 0},  {512, 300, 0.37, -3.0, -7.0, 1},
                              {1024, 1024, 0.1, 0.0, 0.0, 0}, {700, 900, 0.1, -30.0, -41.0, 1}};
        for (const Spec& sp : specs) {
            HeightfieldCCD m;
            m.initialize(sp.ox, sp.oz, sp.cell, sp.nx, sp.nz, [&](double x, double z) {
                if (sp.kind == 1) return towers(x, z);
                return static_cast<float>(0.8 * std::sin(0.11 * x) + 0.5 * std::cos(0.07 * z) + 0.2 * std::sin(0.9 * x + 0.4 * z));
            });
            const double ex = sp.cell * (sp.nx - 1), ez = sp.cell * (sp.nz - 1);
            std::uint64_t s = 0x1234567u + static_cast<std::uint64_t>(sp.nx);
            auto rnd = [&]() {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                return double(s >> 11) / 9007199254740992.0;
            };
            long long rays = 0, diff = 0, hits = 0, leaps = 0, ccdDiff = 0, batchDiff = 0;
            const int count = 30000;
            for (int k = 0; k < count; ++k) {
                double x = sp.ox + (rnd() * 1.3 - 0.15) * ex;
                double z = sp.oz + (rnd() * 1.3 - 0.15) * ez;
                Vec3 o{x, -1.0 + 14.0 * rnd(), z};
                double slope = (k % 4 == 0) ? 0.0 : -0.05 * rnd();
                double tx, tz;
                switch (k % 8) {
                    case 0: tx = 1; tz = 1; break;                 // diagonal
                    case 1: tx = -1; tz = 0; break;                // axis aligned
                    case 2: tx = 0; tz = 0; slope = -1; break;     // vertical
                    case 3: tx = 0; tz = 1; break;                 // dz only
                    case 4: tx = 1; tz = 0; slope = -1e-4 * rnd(); break; // grazing
                    case 5: x = sp.ox + sp.cell * std::floor(rnd() * sp.nx); o.x = x; tx = rnd() - 0.5; tz = rnd() - 0.5; break; // seam
                    case 6: slope = 0.3 * rnd(); tx = rnd() - 0.5; tz = rnd() - 0.5; break; // rising
                    default: tx = rnd() - 0.5; tz = rnd() - 0.5; break;
                }
                if (k % 9 == 0) { // snap onto the far edge
                    if (k % 2) o.x = sp.ox + ex; else o.z = sp.oz + ez;
                    tx = 0; tz = 0; slope = -1;
                }
                Vec3 d{tx, slope * std::sqrt(tx * tx + tz * tz), tz};
                if (d.x == 0 && d.y == 0 && d.z == 0) d.y = -1;
                float tMax = (k % 6 == 0) ? static_cast<float>(rnd() * 20.0) : std::numeric_limits<float>::infinity();
                HeightfieldHit a, b;
                HeightfieldQueryStats sb;
                m.setCoarseLeapEnabled(false);
                bool ha = m.raycast(o, d, 0.0f, tMax, a);
                m.setCoarseLeapEnabled(true);
                bool hb = m.raycast(o, d, 0.0f, tMax, b, &sb);
                ++rays;
                hits += hb;
                leaps += sb.coarseLeaps;
                if (!sameHit(ha, a, hb, b)) ++diff;

                Vec3 p1 = o + d * (0.5 + 4.0 * rnd());
                float radius = (k % 3 == 0) ? 0.0f : 0.05f;
                HeightfieldHit c1, c2;
                m.setCoarseLeapEnabled(false);
                bool s1 = m.segmentCCD(o, p1, radius, c1);
                m.setCoarseLeapEnabled(true);
                bool s2 = m.segmentCCD(o, p1, radius, c2);
                if (!sameHit(s1, c1, s2, c2)) ++ccdDiff;

                if (k % 4 == 0) {
                    Vec3 os[4], ds[4];
                    for (int l = 0; l < 4; ++l) { os[l] = o + Vec3{0.13 * l, 0.01 * l, -0.07 * l}; ds[l] = d; }
                    HeightfieldHit b4[4];
                    m.queryBatch4(os, ds, 0.0f, tMax, b4);
                    for (int l = 0; l < 4; ++l) {
                        HeightfieldHit ref;
                        bool hr = m.raycast(os[l], ds[l], 0.0f, tMax, ref);
                        bool hb4 = std::memcmp(&b4[l].t, &ref.t, sizeof(float)) == 0 && b4[l].ix == ref.ix && b4[l].iz == ref.iz;
                        if (hr ? !hb4 : (b4[l].t != 0.0f)) ++batchDiff;
                    }
                }
            }
            std::string tag = std::to_string(sp.nx) + "x" + std::to_string(sp.nz) + (sp.kind ? " towers" : " waves");
            check(("S17 leap bit-identical to 2-level walk: " + tag).c_str(), diff == 0 && ccdDiff == 0 && hits > 0,
                  "rays=" + std::to_string(rays) + " hits=" + std::to_string(hits) + " rayDiff=" + std::to_string(diff) +
                      " ccdDiff=" + std::to_string(ccdDiff) + " leaps=" + std::to_string(leaps) +
                      " coarseLevels=" + std::to_string(m.coarseLevels()));
            check(("S17 queryBatch4 bit-identical with leap: " + tag).c_str(), batchDiff == 0,
                  "batchDiff=" + std::to_string(batchDiff));
            if (std::min(sp.nx, sp.nz) >= 256)
                check(("S17 coarse levels actually used: " + tag).c_str(), leaps > 0 && m.coarseLevels() > 0,
                      "leaps=" + std::to_string(leaps));
        }
        // Level count: doubling from 32 while size <= min(cells) / 2, capped at 8.
        HeightfieldCCD big;
        big.initialize(0, 0, 1.0, 4097, 4097, [](double, double) { return 0.0f; });
        HeightfieldCCD small;
        small.initialize(0, 0, 1.0, 64, 64, [](double, double) { return 0.0f; });
        check("S17 coarse level count (4096 cells -> 7 levels, 63 cells -> 0)",
              big.coarseLevels() == 7 && small.coarseLevels() == 0,
              "big=" + std::to_string(big.coarseLevels()) + " small=" + std::to_string(small.coarseLevels()));

        // Dynamic rebuild of all levels: no allocation, and maxima follow the heights.
        HeightfieldCCD dyn;
        dyn.initialize(0, 0, 0.5, 512, 512, [](double, double) { return 0.0f; });
        std::vector<float> nh(512 * 512, 0.0f);
        nh[300 * 512 + 300] = 5.0f;
        long long allocs = -1;
        mphys_alloc::begin();
        bool upd = dyn.updateHeights(nh.data(), nh.size());
        for (int f = 0; f < 20; ++f) {
            dyn.refreshMaxima();
            HeightfieldHit h;
            dyn.raycast(Vec3{1.0, 3.0, 1.0}, Vec3{1, -0.01, 0.3}, 0.0f, 1e9f, h);
        }
        mphys_alloc::end();
        allocs = mphys_alloc::count.load();
        HeightfieldHit h;
        bool peak = dyn.raycast(Vec3{150.0, 20.0, 150.0}, Vec3{0, -1, 0}, 0.0f, 100.0f, h) && std::fabs(h.t - 15.0) < 1e-4;
        if (mphys_alloc::kAvailable)
            check("S17 dynamic rebuild of coarse levels: zero heap allocations", allocs == 0, "allocs=" + std::to_string(allocs));
        check("S17 coarse maxima follow dynamic updates", upd && peak, peak ? "t=" + fmt(h.t) : "miss");
    }

    // ---- S17: 2-level vs up-to-8-level leap, PC x86_64 ----
    {
        auto towers = [](double x, double z) {
            int i = static_cast<int>(std::floor(x / 4.0)), j = static_cast<int>(std::floor(z / 4.0));
            int a = ((i * 7 + j * 13) % 97 + 97) % 97;
            return a == 0 ? 9.0f : 0.05f * static_cast<float>(((i + j) % 5 + 5) % 5);
        };
        for (int N : {256, 512}) {
            for (int scene = 0; scene < 2; ++scene) {
                HeightfieldCCD m;
                m.initialize(0, 0, 0.5, N, N, [&](double x, double z) {
                    if (scene == 0) return towers(x, z);
                    return static_cast<float>(0.8 * std::sin(2 * 3.14159265358979323846 * (0.3 * x - z) / 12.0 + 0.75) +
                                              0.3 * std::sin(0.9 * x + 0.4 * z));
                });
                const double ext = 0.5 * (N - 1);
                std::vector<Vec3> os, ds;
                std::uint64_t s = 99;
                auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return double(s >> 11) / 9007199254740992.0; };
                for (int k = 0; k < 20000; ++k) {
                    Vec3 o{rnd() * ext, 0.0, rnd() * ext};
                    double yaw = rnd() * 2 * 3.14159265358979323846;
                    double pitch = -0.02 - 0.25 * rnd() * rnd(); // camera-like, slightly downward
                    o.y = m.sampleHeight(o.x, o.z) + 1.5 + 3.0 * rnd();
                    ds.push_back(Vec3{std::cos(yaw) * std::cos(pitch), std::sin(pitch), std::sin(yaw) * std::cos(pitch)});
                    os.push_back(o);
                }
                double reads[2] = {0, 0}, steps[2] = {0, 0}, cells[2] = {0, 0}, best[2] = {1e300, 1e300};
                long long hits[2] = {0, 0}, leaps = 0;
                for (int mode = 0; mode < 2; ++mode) {
                    m.setCoarseLeapEnabled(mode == 1);
                    for (int rep = 0; rep < 5; ++rep) {
                        HeightfieldQueryStats total;
                        long long hc = 0;
                        auto t0 = Clock::now();
                        for (std::size_t k = 0; k < os.size(); ++k) {
                            HeightfieldHit h;
                            HeightfieldQueryStats st;
                            if (m.raycast(os[k], ds[k], 0.0f, 1e9f, h, &st)) ++hc;
                                                        reads[mode] += rep == 0 ? st.memoryReads() : 0;
                            steps[mode] += rep == 0 ? st.steps : 0;
                            cells[mode] += rep == 0 ? st.cellsVisited : 0;
                            leaps += (rep == 0 && mode == 1) ? st.coarseLeaps : 0;
                        }
                        best[mode] = std::min(best[mode], msSince(t0));
                        hits[mode] = hc;
                    }
                }
                m.setCoarseLeapEnabled(true);
                const double n = double(os.size());
                std::printf("  METRIC [PC x86_64 GCC Release] S17 %dx%d %s: coarseLevels=%d reads/ray 2-level %.2f -> leap %.2f (%.2fx), "
                            "steps/ray %.2f -> %.2f, cells/ray %.2f -> %.2f, leaps/ray %.2f; time %.4f -> %.4f us/ray (%.2fx), hits %lld/%lld\n",
                            N, N, scene == 0 ? "towers" : "sea", m.coarseLevels(), reads[0] / n, reads[1] / n,
                            reads[1] > 0 ? reads[0] / reads[1] : 0.0, steps[0] / n, steps[1] / n, cells[0] / n, cells[1] / n,
                            leaps / n, 1000.0 * best[0] / n, 1000.0 * best[1] / n, best[1] > 0 ? best[0] / best[1] : 0.0,
                            hits[0], hits[1]);
                check("S17 benchmark: same hit count with leap", hits[0] == hits[1]);
            }
            // Horizontal rays just above the low plain, the case the coarse levels target.
            {
                HeightfieldCCD low;
                low.initialize(0, 0, 0.5, N, N, towers);
                const double ext = 0.5 * (N - 1);
                std::vector<Vec3> os, ds;
                std::uint64_t s = 7;
                auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return double(s >> 11) / 9007199254740992.0; };
                for (int k = 0; k < 20000; ++k) {
                    double dir = (k % 2) ? 1.0 : -1.0;
                    os.push_back(Vec3{dir > 0 ? 0.0 : ext, 0.3 + 0.5 * rnd(), rnd() * ext});
                    ds.push_back(Vec3{dir, 0.0, 0.3 * (rnd() - 0.5)});
                }
                double reads[2] = {0, 0}, steps[2] = {0, 0}, best[2] = {1e300, 1e300};
                long long hits[2] = {0, 0}, leaps = 0;
                for (int mode = 0; mode < 2; ++mode) {
                    low.setCoarseLeapEnabled(mode == 1);
                    for (int rep = 0; rep < 5; ++rep) {
                        long long hc = 0;
                        auto t0 = Clock::now();
                        for (std::size_t k = 0; k < os.size(); ++k) {
                            HeightfieldHit h;
                            HeightfieldQueryStats st;
                            if (low.raycast(os[k], ds[k], 0.0f, 1e9f, h, &st)) ++hc;
                            if (rep == 0) {
                                reads[mode] += st.memoryReads();
                                steps[mode] += st.steps;
                                if (mode == 1) leaps += st.coarseLeaps;
                            }
                        }
                        best[mode] = std::min(best[mode], msSince(t0));
                        hits[mode] = hc;
                    }
                }
                const double n = double(os.size());
                std::printf("  METRIC [PC x86_64 GCC Release] S17 %dx%d low plain, horizontal rays: coarseLevels=%d reads/ray 2-level %.2f -> leap %.2f (%.2fx), "
                            "steps/ray %.2f -> %.2f (%.2fx), leaps/ray %.2f; time %.4f -> %.4f us/ray (%.2fx), hits %lld/%lld\n",
                            N, N, low.coarseLevels(), reads[0] / n, reads[1] / n, reads[1] > 0 ? reads[0] / reads[1] : 0.0,
                            steps[0] / n, steps[1] / n, steps[1] > 0 ? steps[0] / steps[1] : 0.0, leaps / n,
                            1000.0 * best[0] / n, 1000.0 * best[1] / n, best[1] > 0 ? best[0] / best[1] : 0.0, hits[0], hits[1]);
                check("S17 benchmark: same hit count with leap (horizontal)", hits[0] == hits[1]);
            }
        }
    }

    std::printf("== %d / %d passed ==\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
