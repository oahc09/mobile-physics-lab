// S13 opt-in cloth weave UV and two-pass orthogonal tangent export tests.
#include "../tools/alloc_counter.hpp"

#include "mphys/banded_xpbd.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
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

struct Metrics {
    double maxLenErr = 0.0;
    double maxAbsDot = 0.0;
    int nonFinite = 0;
    int zeroTangents = 0;
    int count = 0;
};

Metrics measure(const ClothMesh& mesh, const ClothWeave& weave) {
    Metrics m;
    const size_t n = weave.tx.size();
    for (size_t i = 0; i < n; ++i) {
        const float tx = weave.tx[i], ty = weave.ty[i], tz = weave.tz[i];
        const float nx = mesh.nx[i], ny = mesh.ny[i], nz = mesh.nz[i];
        if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) { ++m.nonFinite; continue; }
        if (tx == 0.0f && ty == 0.0f && tz == 0.0f) { ++m.zeroTangents; continue; }
        ++m.count;
        const double len = std::sqrt(double(tx) * tx + double(ty) * ty + double(tz) * tz);
        m.maxLenErr = std::max(m.maxLenErr, std::fabs(len - 1.0));
        const double d = std::fabs(double(tx) * nx + double(ty) * ny + double(tz) * nz);
        m.maxAbsDot = std::max(m.maxAbsDot, d);
    }
    return m;
}

bool sameBits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool sameMesh(const ClothMesh& a, const ClothMesh& b) {
    return a.columns == b.columns && a.rows == b.rows && sameBits(a.px, b.px) && sameBits(a.py, b.py) &&
           sameBits(a.pz, b.pz) && sameBits(a.nx, b.nx) && sameBits(a.ny, b.ny) && sameBits(a.nz, b.nz) &&
           a.triangles == b.triangles;
}

void setGrid(BandedClothSim& sim, int rows, int cols, float (*fn)(int, int, int)) {
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            sim.setPosition(r, c, fn(r, c, 0), fn(r, c, 1), fn(r, c, 2));
}

float flatFn(int r, int c, int k) {
    if (k == 0) return 0.05f * float(c);
    if (k == 1) return 1.0f - 0.05f * float(r);
    return 0.0f;
}
float curvedFn(int r, int c, int k) {
    const float u = float(c) / 15.0f, v = float(r) / 15.0f;
    if (k == 0) return 0.4f * std::sin(3.0f * u) + 0.05f * float(c);
    if (k == 1) return 1.0f - 0.04f * float(r) + 0.15f * std::cos(2.0f * v);
    return 0.25f * std::sin(2.5f * u + 1.7f * v);
}
float foldFn(int r, int c, int k) {
    // Accordion folds along the rows plus a shear, strongly bent.
    const float u = float(c), v = float(r);
    if (k == 0) return 0.02f * u + 0.01f * v;
    if (k == 1) return 1.0f - 0.012f * v;
    return 0.08f * ((r % 2) ? 1.0f : -1.0f) + 0.03f * std::sin(1.3f * u);
}

BandedClothSim makeCloth(int n = 16) {
    BandedClothConfig cfg;
    cfg.rows = n;
    cfg.cols = n;
    cfg.pinTopRow = true;
    cfg.hangVertical = true;
    return BandedClothSim(cfg);
}

void report(const char* label, const Metrics& m) {
    std::printf("    %s: samples %d, zero tangents %d, max |‖T‖-1| %.3g, max |dot(T,N)| %.3g, non-finite %d\n",
                label, m.count, m.zeroTangents, m.maxLenErr, m.maxAbsDot, m.nonFinite);
}
} // namespace

int main() {
    std::printf("== S13 cloth weave export ==\n");

    // 1. UV range, continuity, corners.
    {
        BandedClothSim sim = makeCloth(12);
        setGrid(sim, 12, 12, curvedFn);
        ClothMesh mesh;
        ClothWeave weave;
        const bool ok = sim.refinedMeshWithWeave(4, mesh, weave);
        bool uvOk = ok && weave.u.size() == size_t(mesh.columns) * size_t(mesh.rows);
        double maxStepErr = 0.0;
        if (uvOk) {
            const int fc = mesh.columns, fr = mesh.rows;
            uvOk = weave.u.front() == 0.0f && weave.v.front() == 0.0f &&
                   weave.u.back() == 1.0f && weave.v.back() == 1.0f;
            for (int j = 0; j < fr && uvOk; ++j) {
                for (int k = 0; k < fc; ++k) {
                    const size_t i = size_t(j) * fc + k;
                    if (weave.u[i] < 0.0f || weave.u[i] > 1.0f || weave.v[i] < 0.0f || weave.v[i] > 1.0f) uvOk = false;
                    if (weave.u[i] != float(k) / float(fc - 1) || weave.v[i] != float(j) / float(fr - 1)) uvOk = false;
                    if (k > 0) {
                        const double du = double(weave.u[i]) - double(weave.u[i - 1]);
                        maxStepErr = std::max(maxStepErr, std::fabs(du - 1.0 / double(fc - 1)));
                        if (!(weave.u[i] > weave.u[i - 1])) uvOk = false;
                    }
                    if (j > 0) {
                        const double dv = double(weave.v[i]) - double(weave.v[i - fc]);
                        maxStepErr = std::max(maxStepErr, std::fabs(dv - 1.0 / double(fr - 1)));
                        if (!(weave.v[i] > weave.v[i - fc])) uvOk = false;
                    }
                }
            }
        }
        check("UV spans [0,1], corners (0,0)/(1,1), monotone and evenly spaced", uvOk && maxStepErr < 1e-6,
              "max step error " + fmt(maxStepErr));
    }

    // 2. Flat, curved, folded: unit length and orthogonality.
    {
        struct Case { const char* name; float (*fn)(int, int, int); };
        const Case cases[] = {{"flat", flatFn}, {"curved", curvedFn}, {"folded", foldFn}};
        for (const Case& c : cases) {
            BandedClothSim sim = makeCloth(16);
            setGrid(sim, 16, 16, c.fn);
            ClothMesh mesh;
            ClothWeave weave;
            const bool ok = sim.refinedMeshWithWeave(5, mesh, weave);
            const Metrics m = measure(mesh, weave);
            report(c.name, m);
            check((std::string(c.name) + ": unit tangents |‖T‖-1| < 1e-5").c_str(),
                  ok && m.nonFinite == 0 && m.count > 0 && m.maxLenErr < 1e-5, fmt(m.maxLenErr));
            check((std::string(c.name) + ": two-pass orthogonality |dot(T,N)| < 1e-6").c_str(),
                  ok && m.maxAbsDot < 1e-6, fmt(m.maxAbsDot, "%.3g"));
        }
    }

    // 3. Simulated hanging cloth after dynamics, including wind-like deformation.
    {
        BandedClothSim sim = makeCloth(20);
        for (int s = 0; s < 90; ++s) sim.step(1.0f / 60.0f);
        ClothMesh mesh;
        ClothWeave weave;
        const bool ok = sim.refinedMeshWithWeave(3, mesh, weave);
        const Metrics m = measure(mesh, weave);
        report("simulated", m);
        check("simulated cloth: unit and orthogonal tangents",
              ok && m.nonFinite == 0 && m.maxLenErr < 1e-5 && m.maxAbsDot < 1e-6,
              "len " + fmt(m.maxLenErr) + " dot " + fmt(m.maxAbsDot, "%.3g"));
    }

    // 4. Flat sheet orientation: rows run towards -Y when hanging, tangent follows warp.
    {
        BandedClothSim sim = makeCloth(8);
        ClothMesh mesh;
        ClothWeave weave;
        sim.refinedMeshWithWeave(4, mesh, weave);
        bool orient = true;
        for (size_t i = 0; i < weave.tx.size(); ++i) {
            if (std::fabs(weave.tx[i]) > 1e-5f || std::fabs(weave.ty[i] + 1.0f) > 1e-5f || std::fabs(weave.tz[i]) > 1e-5f)
                orient = false;
            // normal.cross(tangent) points towards larger u (+X).
            const float cx = mesh.ny[i] * weave.tz[i] - mesh.nz[i] * weave.ty[i];
            if (std::fabs(cx - 1.0f) > 1e-5f) orient = false;
        }
        check("flat hanging sheet: tangent is -Y (warp down the rows), N x T is +X", orient);
    }

    // 5. Degenerate cases.
    {
        BandedClothSim sim = makeCloth(6);
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c) sim.setPosition(r, c, 0.3f, 0.5f, 0.7f);
        ClothMesh mesh;
        ClothWeave weave;
        const bool ok = sim.refinedMeshWithWeave(3, mesh, weave);
        bool zeros = ok;
        for (size_t i = 0; i < weave.tx.size(); ++i)
            zeros = zeros && weave.tx[i] == 0.0f && weave.ty[i] == 0.0f && weave.tz[i] == 0.0f &&
                    mesh.nx[i] == 0.0f && mesh.ny[i] == 0.0f && mesh.nz[i] == 0.0f;
        check("collapsed sheet: zero normals give zero tangents, no NaN", zeros);
    }
    {
        // Nearly collinear: rounding decides the normal. Tangents must stay finite.
        bool okAll = true;
        double worstDot = 0.0, worstLen = 0.0;
        int fallbackOrZero = 0;
        for (float bend : {0.0f, 1e-7f, 1e-6f, 1e-4f}) {
            BandedClothSim sim = makeCloth(9);
            for (int r = 0; r < 9; ++r) {
                for (int c = 0; c < 9; ++c) {
                    const float u = float(c) / 8.0f, v = float(r) / 8.0f;
                    sim.setPosition(r, c, 0.3f * (u + 1.3f * v) + bend * v, 0.5f * (u + 1.3f * v), 0.7f * (u + 1.3f * v));
                }
            }
            ClothMesh mesh;
            ClothWeave weave;
            if (!sim.refinedMeshWithWeave(4, mesh, weave)) okAll = false;
            const Metrics m = measure(mesh, weave);
            fallbackOrZero += m.zeroTangents;
            worstDot = std::max(worstDot, m.maxAbsDot);
            worstLen = std::max(worstLen, m.maxLenErr);
            if (m.nonFinite) okAll = false;
            for (size_t i = 0; i < weave.tx.size(); ++i) {
                const bool nZero = mesh.nx[i] == 0.0f && mesh.ny[i] == 0.0f && mesh.nz[i] == 0.0f;
                const bool tZero = weave.tx[i] == 0.0f && weave.ty[i] == 0.0f && weave.tz[i] == 0.0f;
                if (nZero && !tZero) okAll = false;
            }
        }
        check("near-collinear sheets: finite tangents, unit and orthogonal when non-zero",
              okAll && worstLen < 1e-5 && worstDot < 1e-6,
              "len " + fmt(worstLen) + " dot " + fmt(worstDot, "%.3g") + " zero " + std::to_string(fallbackOrZero));
    }
    {
        // Four vertices on one line (symplect3d regression): one projection leaves |dot| ~ 1.5e-5.
        const std::uint32_t bits[4][3] = {
            {0, 0, 0},
            {0xbaff0d5cu, 0x3ec00351u, 0x3ec28afcu},
            {0xbb83897cu, 0x3f460d5au, 0x3f48a963u},
            {0xbc4dd41fu, 0x401af4a0u, 0x401cff4cu},
        };
        BandedClothConfig cfg;
        cfg.rows = 2;
        cfg.cols = 2;
        BandedClothSim sim(cfg);
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 2; ++c) {
                float p[3];
                for (int k = 0; k < 3; ++k) std::memcpy(&p[k], &bits[r * 2 + c][k], 4);
                sim.setPosition(r, c, p[0], p[1], p[2]);
            }
        }
        ClothMesh mesh;
        ClothWeave weave;
        const bool ok = sim.refinedMeshWithWeave(1, mesh, weave);
        const Metrics m = measure(mesh, weave);
        bool anyNormal = false;
        for (size_t i = 0; i < mesh.nx.size(); ++i)
            anyNormal = anyNormal || mesh.nx[i] != 0.0f || mesh.ny[i] != 0.0f || mesh.nz[i] != 0.0f;
        report("rounding-normal", m);
        check("normal made of rounding error: two-pass keeps |dot(T,N)| < 1e-6",
              ok && anyNormal && m.nonFinite == 0 && m.maxAbsDot < 1e-6 && m.maxLenErr < 1e-5,
              "dot " + fmt(m.maxAbsDot, "%.3g"));
    }
    {
        // down exactly collinear with a non-zero normal cannot happen from the cross product
        // except through rounding; force the fallback by a sheet whose row derivative vanishes
        // while the column derivative does not, so the normal is defined but down is zero.
        BandedClothSim sim = makeCloth(6);
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c) sim.setPosition(r, c, 0.1f * float(c), 0.0f, 0.0f);
        ClothMesh mesh;
        ClothWeave weave;
        const bool ok = sim.refinedMeshWithWeave(3, mesh, weave);
        bool finite = ok;
        for (size_t i = 0; i < weave.tx.size(); ++i)
            finite = finite && std::isfinite(weave.tx[i]) && std::isfinite(weave.ty[i]) && std::isfinite(weave.tz[i]);
        const Metrics m = measure(mesh, weave);
        // A line has zero normals, so tangents are zero. Still finite.
        check("line along the columns: degenerate surface stays finite", finite && m.nonFinite == 0);
    }
    {
        // Collinear derivative with non-zero normal: construct by making down parallel to N
        // through extreme scaling? Instead directly check fallback path indirectly:
        // if down is zero and normal is non-zero, flatten returns zero and fallback supplies a unit tangent.
        // A row-constant sheet is a line, normal is zero. So use a cylinder-like fold? 
        // If all rows are identical, down = 0 and right != 0, normal = 0.
        // The fallback is reached when down is parallel to normal but normal != 0.
        // normal = down x right, so down · normal = 0 exactly in exact arithmetic.
        // The searched bit pattern above is the practical case. Additionally verify that a
        // zero tangent never appears together with a non-zero normal on ordinary scenes.
        BandedClothSim sim = makeCloth(10);
        setGrid(sim, 10, 10, foldFn);
        ClothMesh mesh;
        ClothWeave weave;
        sim.refinedMeshWithWeave(4, mesh, weave);
        bool consistent = true;
        for (size_t i = 0; i < weave.tx.size(); ++i) {
            const bool nZero = mesh.nx[i] == 0.0f && mesh.ny[i] == 0.0f && mesh.nz[i] == 0.0f;
            const bool tZero = weave.tx[i] == 0.0f && weave.ty[i] == 0.0f && weave.tz[i] == 0.0f;
            if (nZero != tZero) consistent = false;
            if (!tZero) {
                const double len = std::sqrt(double(weave.tx[i]) * weave.tx[i] + double(weave.ty[i]) * weave.ty[i] +
                                             double(weave.tz[i]) * weave.tz[i]);
                if (!std::isfinite(len) || std::fabs(len - 1.0) >= 1e-5) consistent = false;
            }
        }
        check("folded cloth: tangent is zero exactly where the normal is zero, otherwise unit", consistent);
    }

    // 6. Default mesh and simulation state stay bit-identical.
    {
        BandedClothSim sim = makeCloth(18);
        for (int s = 0; s < 40; ++s) sim.step(1.0f / 60.0f);
        const std::uint64_t h0 = sim.stateHash();
        const std::vector<float> px = sim.particles().px, py = sim.particles().py, pz = sim.particles().pz;
        std::vector<std::uint8_t> snap0;
        sim.exportSnapshot(snap0);

        ClothMesh plain, withWeave;
        ClothWeave weave;
        const bool a = sim.refinedMesh(4, plain);
        const bool b = sim.refinedMeshWithWeave(4, withWeave, weave);
        check("refined mesh with weave is bit-identical to refinedMesh", a && b && sameMesh(plain, withWeave));

        const std::uint64_t h1 = sim.stateHash();
        std::vector<std::uint8_t> snap1;
        sim.exportSnapshot(snap1);
        check("export leaves stateHash, positions and snapshot bit-identical",
              h0 == h1 && sameBits(px, sim.particles().px) && sameBits(py, sim.particles().py) &&
                  sameBits(pz, sim.particles().pz) && snap0 == snap1,
              "hash " + std::to_string(h0));

        // Corners of the mirrored spline stay on the simulation corners.
        bool corners = true;
        const int fc = plain.columns;
        const int factor = 4;
        const int rows = 18, cols = 18;
        const int cr[4] = {0, 0, rows - 1, rows - 1};
        const int cc[4] = {0, cols - 1, 0, cols - 1};
        for (int q = 0; q < 4; ++q) {
            const size_t fine = size_t(cr[q] * factor) * size_t(fc) + size_t(cc[q] * factor);
            const int src = sim.index(cr[q], cc[q]);
            corners = corners && std::fabs(plain.px[fine] - sim.particles().px[src]) < 1e-6f &&
                      std::fabs(plain.py[fine] - sim.particles().py[src]) < 1e-6f &&
                      std::fabs(plain.pz[fine] - sim.particles().pz[src]) < 1e-6f;
        }
        check("mirrored B-spline keeps the four sheet corners", corners);

        bool winding = true;
        for (size_t t = 0; t + 2 < plain.triangles.size(); t += 3) {
            const std::uint32_t ia = plain.triangles[t], ib = plain.triangles[t + 1], ic = plain.triangles[t + 2];
            const float e1x = plain.px[ib] - plain.px[ia], e1y = plain.py[ib] - plain.py[ia], e1z = plain.pz[ib] - plain.pz[ia];
            const float e2x = plain.px[ic] - plain.px[ia], e2y = plain.py[ic] - plain.py[ia], e2z = plain.pz[ic] - plain.pz[ia];
            const float fx = e1y * e2z - e1z * e2y, fy = e1z * e2x - e1x * e2z, fz = e1x * e2y - e1y * e2x;
            const float d = fx * plain.nx[ia] + fy * plain.ny[ia] + fz * plain.nz[ia];
            if (!(d > 0.0f)) winding = false;
        }
        check("triangle winding agrees with vertex normals", winding);
    }

    // 7. Invalid input rejected, outputs unchanged.
    {
        BandedClothSim sim = makeCloth(8);
        ClothMesh mesh;
        ClothWeave weave;
        sim.refinedMeshWithWeave(2, mesh, weave);
        ClothMesh before = mesh;
        ClothWeave wbefore = weave;
        const bool bad0 = !sim.refinedMeshWithWeave(0, mesh, weave);
        const bool badNeg = !sim.refinedMesh( -1, mesh);
        const bool badBig = !sim.refinedMeshWithWeave(1000000, mesh, weave);
        check("factor 0, negative factor and oversized factor are rejected", bad0 && badNeg && badBig);
        check("rejected export leaves previous mesh and weave unchanged",
              sameMesh(before, mesh) && sameBits(wbefore.u, weave.u) && sameBits(wbefore.tx, weave.tx));
        sim.setPosition(3, 3, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f);
        check("non-finite state is rejected", !sim.refinedMeshWithWeave(2, mesh, weave) && sameMesh(before, mesh));
    }

    // 8. Steady-state allocations and timing.
    {
        BandedClothSim sim = makeCloth(32);
        for (int s = 0; s < 30; ++s) sim.step(1.0f / 60.0f);
        ClothMesh mesh;
        ClothWeave weave;
        sim.refinedMeshWithWeave(4, mesh, weave); // warm-up
        sim.refinedMesh(4, mesh);
        long long allocs = -1;
        if (mphys_alloc::kAvailable) {
            mphys_alloc::begin();
            for (int i = 0; i < 20; ++i) {
                sim.refinedMeshWithWeave(4, mesh, weave);
                sim.refinedMesh(4, mesh);
            }
            mphys_alloc::end();
            allocs = mphys_alloc::count.load();
            check("steady-state refined mesh + weave export into preallocated buffers: 0 heap allocations",
                  allocs == 0, "allocations = " + std::to_string(allocs));
        } else {
            check("steady-state allocation check skipped under ASan (allocator replaced)", true);
        }
        const int reps = 50;
        auto t0 = Clock::now();
        for (int i = 0; i < reps; ++i) sim.refinedMesh(4, mesh);
        const double plainMs = msSince(t0) / reps;
        t0 = Clock::now();
        for (int i = 0; i < reps; ++i) sim.refinedMeshWithWeave(4, mesh, weave);
        const double weaveMs = msSince(t0) / reps;
        std::printf("    timing (PC x86_64): 32x32 cloth, factor 4, %dx%d refined vertices: refinedMesh %.3f ms, with weave %.3f ms, steady allocs %lld\n",
                    mesh.columns, mesh.rows, plainMs, weaveMs, allocs);
    }

    std::printf("S13 cloth weave: %d/%d passed\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
