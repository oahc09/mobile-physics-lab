// S16 Tessendorf choppy waves + Jacobian spray seeds, and cloth thin-shell rim tests.
#include "../tools/alloc_counter.hpp"

#include "mphys/banded_xpbd.hpp"
#include "mphys/tessendorf_sea.hpp"
#include "mphys/thin_shell_mesh.hpp"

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
double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

SeaWaveBand band(float wavelength, float rms, float width = 0.3f, float dx = 1.0f, float dz = 0.2f,
                 float spread = 6.0f) {
    SeaWaveBand b;
    b.wavelength = wavelength;
    b.rms = rms;
    b.width = width;
    b.directionX = dx;
    b.directionZ = dz;
    b.spread = spread;
    return b;
}

// Flat sheet n x n cells in the xz plane, facing up.
struct Sheet {
    std::vector<float> px, py, pz, nx, ny, nz, u, v, tx, ty, tz;
    std::vector<std::uint32_t> tris;
};
Sheet flatSheet(int n, float size, float ox = 0.0f) {
    Sheet s;
    for (int r = 0; r <= n; ++r)
        for (int c = 0; c <= n; ++c) {
            s.px.push_back(ox + size * c / n);
            s.py.push_back(0.0f);
            s.pz.push_back(ox + size * r / n);
            s.nx.push_back(0); s.ny.push_back(1); s.nz.push_back(0);
            s.u.push_back(float(c) / n); s.v.push_back(float(r) / n);
            s.tx.push_back(0); s.ty.push_back(0); s.tz.push_back(1);
        }
    for (int r = 1; r <= n; ++r)
        for (int c = 1; c <= n; ++c) {
            std::uint32_t d = r * (n + 1) + c;
            std::uint32_t a = d - n - 2, b = d - n - 1, cc = d - 1;
            s.tris.insert(s.tris.end(), {a, cc, b, b, cc, d});
        }
    return s;
}
SurfaceMeshView viewOf(const Sheet& s) {
    SurfaceMeshView v;
    v.vertexCount = s.px.size();
    v.px = s.px.data(); v.py = s.py.data(); v.pz = s.pz.data();
    v.triangleCount = s.tris.size() / 3;
    v.triangles = s.tris.data();
    v.nx = s.nx.data(); v.ny = s.ny.data(); v.nz = s.nz.data();
    v.u = s.u.data(); v.v = s.v.data();
    v.tx = s.tx.data(); v.ty = s.ty.data(); v.tz = s.tz.data();
    return v;
}
}  // namespace

int main() {
    std::printf("S16 Tessendorf choppy sea + thin shell\n");

    // ---- invalid input ----
    {
        TessendorfSea sea;
        SeaTileDesc t{64, 61.0f};
        SeaWaveBand b = band(8.0f, 0.1f);
        check("reject empty", !sea.init(nullptr, 0, &b, 1, INFINITY, 1));
        SeaTileDesc bad{60, 61.0f};
        check("reject non power-of-two texels", !sea.init(&bad, 1, &b, 1, INFINITY, 1));
        SeaTileDesc two[2] = {{64, 10.0f}, {64, 20.0f}};
        check("reject increasing edges", !sea.init(two, 2, &b, 1, INFINITY, 1));
        check("reject zero depth", !sea.init(&t, 1, &b, 1, 0.0f, 1));
        check("valid init", sea.init(&t, 1, &b, 1, INFINITY, 1));
        check("reject NaN time", !sea.evaluate(std::nanf("")));
    }

    // ---- spectrum energy: rms over the tile ----
    {
        SeaTileDesc t{128, 97.0f};
        SeaWaveBand b = band(8.0f, 0.25f, 0.4f, 1.0f, 0.0f, 0.0f);
        TessendorfSea sea;
        sea.init(&t, 1, &b, 1, INFINITY, 3);
        double acc = 0;
        int frames = 0;
        for (int f = 0; f < 16; ++f) {
            sea.evaluate(0.37f * f);
            const float* nd = sea.tileNodes(0, 0);
            double s2 = 0;
            for (int i = 0; i < 128 * 128; ++i) s2 += double(nd[4 * i]) * nd[4 * i];
            acc += s2 / (128 * 128);
            ++frames;
        }
        const double rms = std::sqrt(acc / frames);
        check("spectrum rms near requested rms", std::fabs(rms - 0.25) < 0.06, "rms=" + fmt(rms));
    }

    // ---- FFT consistency: node slopes are derivatives of node heights (finite diff) ----
    {
        SeaTileDesc t{64, 40.0f};
        SeaWaveBand b = band(6.0f, 0.2f);
        TessendorfSea sea;
        sea.init(&t, 1, &b, 1, 20.0f, 11);
        sea.evaluateChoppy(1.3f);
        const float* nd = sea.tileNodes(0, 0);
        const double step = 40.0 / 64.0;
        double maxErr = 0, maxH = 0;
        for (int z = 0; z < 64; ++z)
            for (int x = 0; x < 64; ++x) {
                auto H = [&](int xx, int zz) { return double(nd[4 * (((zz + 64) % 64) * 64 + ((xx + 64) % 64))]); };
                // Fourth-order central difference of the periodic node heights.
                const double d = (8 * (H(x + 1, z) - H(x - 1, z)) - (H(x + 2, z) - H(x - 2, z))) / (12 * step);
                maxErr = std::max(maxErr, std::fabs(d - nd[4 * (z * 64 + x) + 1]));
                maxH = std::max(maxH, std::fabs(double(nd[4 * (z * 64 + x)])));
            }
        check("packed slope x matches 4th-order difference of height", maxErr < 0.03,
              "maxErr=" + fmt(maxErr));
        // Hermite interpolates nodes exactly.
        double nodeErr = 0;
        for (int z = 0; z < 64; z += 7)
            for (int x = 0; x < 64; x += 5) {
                const float h = sea.height(float(x * step), float(z * step));
                nodeErr = std::max(nodeErr, std::fabs(double(h) - nd[4 * (z * 64 + x)]));
            }
        check("Hermite sampling passes through the nodes", nodeErr < 1e-6, "err=" + fmt(nodeErr));
        // Continuity across cell edges and tile period.
        double jump = 0;
        for (int k = 0; k < 64; ++k) {
            const float x = float(k * step);
            const float e = 1e-4f;
            jump = std::max(jump, double(std::fabs(sea.height(x - e, 3.3f) - sea.height(x + e, 3.3f))));
        }
        check("height continuous across cell edges", jump < 1e-3, "jump=" + fmt(jump));
        check("periodic after one edge", std::fabs(sea.height(2.2f, 5.1f) - sea.height(42.2f, 5.1f)) < 1e-5);
        float sx, sz;
        sea.slope(4.1f, 2.7f, sx, sz);
        const float e = 1e-3f;
        const float fd = (sea.height(4.1f + e, 2.7f) - sea.height(4.1f - e, 2.7f)) / (2 * e);
        check("slope is derivative of Hermite height", std::fabs(sx - fd) < 1e-3, "slope=" + fmt(sx) + " fd=" + fmt(fd));
        bool bound = true;
        for (int i = 0; i < 2000; ++i) {
            const float x = 0.013f * i, z = 0.029f * i;
            if (std::fabs(sea.height(x, z)) > sea.maxHeight()) bound = false;
        }
        check("maxHeight bounds the surface", bound, "bound=" + fmt(sea.maxHeight()));
    }

    // ---- choppy shift moves water towards crests ----
    {
        SeaTileDesc t{64, 31.0f};
        SeaWaveBand b = band(4.0f, 0.1f, 0.2f, 1.0f, 0.0f, 20.0f);
        TessendorfSea sea;
        sea.init(&t, 1, &b, 1, INFINITY, 1);
        sea.evaluateChoppy(2.0f);
        TessendorfSea sea2;
        sea2.init(&t, 1, &b, 1, INFINITY, 1);
        sea2.evaluate(2.0f);
        bool sameBits = true;
        for (int i = 0; i < 500; ++i) {
            const float x = 0.071f * i, z = 0.043f * i;
            if (sea.height(x, z) != sea2.height(x, z)) sameBits = false;
        }
        check("choppy frame keeps the height bits of the plain frame", sameBits);

        WaveGrid g;
        g.originX = g.originZ = 0;
        g.sizeX = g.sizeZ = 10;
        g.cellsX = g.cellsZ = 100;
        g.choppiness = 0.0f;
        g.foldJacobian = 0.0f;
        WaveMesh flat;
        check("wave mesh without choppiness builds", buildWaveMesh(sea, g, flat));
        double maxDiff = 0;
        for (std::size_t i = 0; i < flat.py.size(); ++i) {
            maxDiff = std::max(maxDiff, double(std::fabs(flat.py[i] - sea.height(flat.px[i], flat.pz[i]))));
            maxDiff = std::max(maxDiff, double(std::fabs(flat.jacobians[i] - 1.0f)));
        }
        check("choppiness 0 gives the height field and Jacobian 1", maxDiff < 1e-6, "diff=" + fmt(maxDiff));

        g.choppiness = 0.8f;
        g.foldJacobian = 0.7f;
        g.maxSpray = 500;
        WaveMesh waves;
        check("choppy wave mesh builds", buildWaveMesh(sea, g, waves));
        check("jacobian count", waves.jacobians.size() == 101 * 101);
        // Small jacobians lie on crests: mean height of folding vertices above mean height.
        double meanAll = 0, meanFold = 0;
        std::size_t nf = 0;
        for (std::size_t i = 0; i < waves.jacobians.size(); ++i) {
            meanAll += waves.py[i];
            if (waves.jacobians[i] < g.foldJacobian) { meanFold += waves.py[i]; ++nf; }
        }
        meanAll /= waves.jacobians.size();
        if (nf) meanFold /= nf;
        check("small Jacobians lie on the crests", nf > 0 && meanFold > meanAll,
              "folding=" + std::to_string(nf) + " meanFold=" + fmt(meanFold) + " meanAll=" + fmt(meanAll));
        bool sorted = true, below = true;
        for (std::size_t i = 0; i < waves.spray.size(); ++i) {
            if (waves.spray[i].jacobian >= g.foldJacobian) below = false;
            if (i > 0) {
                const SprayPoint& a = waves.spray[i - 1];
                const SprayPoint& c = waves.spray[i];
                if (a.jacobian > c.jacobian || (a.jacobian == c.jacobian && a.vertex > c.vertex)) sorted = false;
            }
        }
        check("spray seeds sorted by increasing Jacobian", sorted && below,
              "spray=" + std::to_string(waves.spray.size()));
        // No degenerate triangles remain.
        std::size_t degen = 0;
        for (std::size_t t = 0; t < waves.triangles.size(); t += 3) {
            const std::uint32_t a = waves.triangles[t], b = waves.triangles[t + 1], c = waves.triangles[t + 2];
            const double abx = waves.px[b] - waves.px[a], aby = waves.py[b] - waves.py[a], abz = waves.pz[b] - waves.pz[a];
            const double acx = waves.px[c] - waves.px[a], acy = waves.py[c] - waves.py[a], acz = waves.pz[c] - waves.pz[a];
            const double cx = aby * acz - abz * acy, cy = abz * acx - abx * acz, cz = abx * acy - aby * acx;
            if (!(cx * cx + cy * cy + cz * cz > 0)) ++degen;
        }
        check("no zero-area triangles in the wave mesh", degen == 0,
              "culled=" + std::to_string(waves.culledTriangles) + " tris=" + std::to_string(waves.triangles.size() / 3));

        // Strong choppiness folds and culls.
        g.choppiness = 3.0f;
        WaveMesh folded;
        buildWaveMesh(sea, g, folded);
        float minJ = 1e9f;
        for (float j : folded.jacobians) minJ = std::min(minJ, j);
        check("strong choppiness folds the surface (min Jacobian < 0)", minJ < 0.0f,
              "minJ=" + fmt(minJ) + " culled=" + std::to_string(folded.culledTriangles));

        // Shift derivatives against finite differences, and shift towards the crests.
        {
            double mx = 0, dot = 0;
            const float e = 1e-3f;
            for (int i = 0; i < 400; ++i) {
                const float x = 0.037f * i + 0.1f, z = 0.021f * i + 0.2f;
                const ChoppySeaSample a = sea.sampleChoppy(x, z);
                const ChoppySeaSample xp = sea.sampleChoppy(x + e, z), xm = sea.sampleChoppy(x - e, z);
                const ChoppySeaSample zp = sea.sampleChoppy(x, z + e), zm = sea.sampleChoppy(x, z - e);
                mx = std::max(mx, double(std::fabs((xp.shiftX - xm.shiftX) / (2 * e) - a.shiftDxX)));
                mx = std::max(mx, double(std::fabs((xp.shiftZ - xm.shiftZ) / (2 * e) - a.shiftDxZ)));
                mx = std::max(mx, double(std::fabs((zp.shiftX - zm.shiftX) / (2 * e) - a.shiftDzX)));
                mx = std::max(mx, double(std::fabs((zp.shiftZ - zm.shiftZ) / (2 * e) - a.shiftDzZ)));
                dot += double(a.shiftX) * a.slopeX + double(a.shiftZ) * a.slopeZ;
            }
            check("shift derivatives match finite differences", mx < 2e-3, "err=" + fmt(mx));
            check("a wave moves water towards its crest (shift . slope > 0)", dot > 0, "sum=" + fmt(dot));
        }

        // Determinism of state hash.
        const std::uint64_t h1 = sea.stateHash();
        const std::uint64_t m1 = waves.stateHash();
        sea.evaluateChoppy(5.0f);
        sea.evaluateChoppy(2.0f);
        WaveMesh again;
        g.choppiness = 0.8f;
        buildWaveMesh(sea, g, again);
        check("stateHash bit-exact after revisiting a time", sea.stateHash() == h1 && again.stateHash() == m1,
              "hash=" + std::to_string(h1));
        TessendorfSea other;
        other.init(&t, 1, &b, 1, INFINITY, 2);
        other.evaluateChoppy(2.0f);
        check("different seed gives a different hash", other.stateHash() != h1);

        // Steady-state allocations and timing.
        WaveMesh reuse;
        buildWaveMesh(sea, g, reuse);
        sea.evaluateChoppy(0.1f);
        long long allocs = -1;
        auto t0 = Clock::now();
        if (mphys_alloc::kAvailable) mphys_alloc::begin();
        for (int f = 0; f < 20; ++f) {
            sea.evaluateChoppy(0.05f * f);
            buildWaveMesh(sea, g, reuse);
        }
        if (mphys_alloc::kAvailable) { mphys_alloc::end(); allocs = mphys_alloc::count.load(); }
        const double ms = msSince(t0) / 20.0;
        check("sea + wave mesh steady state: 0 heap allocations", !mphys_alloc::kAvailable || allocs == 0,
              "allocs=" + std::to_string(allocs) + " ms/frame=" + fmt(ms));
        std::printf("  [info] 64x64 choppy tile + 100x100 wave mesh: %.3f ms/frame (PC x86_64)\n", ms);
        t0 = Clock::now();
        for (int f = 0; f < 20; ++f) sea.evaluateChoppy(0.05f * f);
        std::printf("  [info] evaluateChoppy 64x64: %.3f ms\n", msSince(t0) / 20.0);
    }

    // ---- thin shell on a flat sheet ----
    MeshTopologyScratch scratch;
    {
        Sheet s = flatSheet(5, 1.0f);
        SurfaceMeshView v = viewOf(s);
        EdgeReport e = analyzeEdges(v, scratch);
        check("open sheet has 4*5 boundary edges", e.boundary == 20 && e.nonManifold == 0 && e.misoriented == 0,
              "boundary=" + std::to_string(e.boundary));
        ThinShellMesh shell;
        const ThinShellStatus st = thinShell(v, 0.02f, shell, scratch);
        check("thin shell builds", st == ThinShellStatus::Ok);
        ClosedMeshReport c = validateClosedMesh(shell.view(), scratch);
        check("thin shell is closed", c.closed(), "boundary=" + std::to_string(c.edges.boundary) +
              " nonmanifold=" + std::to_string(c.edges.nonManifold) + " reversed=" + std::to_string(c.edges.misoriented));
        check("triangle count = 2*sheet + 2*rim", shell.triangleCount() == 2 * 50 + 2 * 20,
              std::to_string(shell.triangleCount()));
        check("flat shell volume = area * thickness", std::fabs(c.signedVolume - 0.02) < 1e-7,
              "volume=" + fmt(c.signedVolume, "%.9g"));
        bool uvOk = true, tanOk = true, nOk = true;
        const std::size_t n = s.px.size();
        for (std::size_t i = 0; i < n; ++i) {
            uvOk = uvOk && shell.u[i] == s.u[i] && shell.v[i] == s.v[i] && shell.u[n + i] == s.u[i];
            tanOk = tanOk && shell.tz[i] == 1.0f && shell.tz[n + i] == 1.0f;
            nOk = nOk && shell.ny[i] == 1.0f && shell.ny[n + i] == -1.0f;
            nOk = nOk && std::fabs(shell.py[i] - 0.01f) < 1e-7f && std::fabs(shell.py[n + i] + 0.01f) < 1e-7f;
        }
        for (std::size_t i = 2 * n; i < shell.vertexCount(); ++i) nOk = nOk && shell.nx[i] == 0 && shell.ny[i] == 0 && shell.nz[i] == 0;
        check("UVs preserved on front and back", uvOk);
        check("tangents preserved on front and back", tanOk);
        check("double-sided normals and half-thickness offsets", nOk);
        check("reject non-positive thickness", thinShell(v, 0.0f, shell, scratch) == ThinShellStatus::InvalidThickness &&
              thinShell(v, -1.0f, shell, scratch) == ThinShellStatus::InvalidThickness &&
              thinShell(v, std::nanf(""), shell, scratch) == ThinShellStatus::InvalidThickness);
        Sheet far = flatSheet(5, 1.0f, 100.0f);
        check("reject thickness too small to move vertices", thinShell(viewOf(far), 1e-9f, shell, scratch) == ThinShellStatus::DegenerateTriangle);

        // Welding: duplicated vertices at the same position, with -0.0.
        Sheet soup;
        for (std::size_t t = 0; t < s.tris.size(); t += 3) {
            for (int k = 0; k < 3; ++k) {
                std::uint32_t i = s.tris[t + k];
                float y = s.py[i];
                if ((t / 3) % 2 == 0) y = -0.0f;
                soup.px.push_back(s.px[i]); soup.py.push_back(y); soup.pz.push_back(s.pz[i]);
                soup.tris.push_back(static_cast<std::uint32_t>(soup.px.size() - 1));
            }
        }
        SurfaceMeshView sv;
        sv.vertexCount = soup.px.size(); sv.px = soup.px.data(); sv.py = soup.py.data(); sv.pz = soup.pz.data();
        sv.triangleCount = soup.tris.size() / 3; sv.triangles = soup.tris.data();
        const std::size_t welded = weldVertices(sv, scratch);
        EdgeReport se = analyzeEdges(sv, scratch);
        check("welding merges duplicated and -0.0 vertices", welded == n && se.boundary == 20,
              "welded=" + std::to_string(welded) + " boundary=" + std::to_string(se.boundary));
        ThinShellMesh soupShell;
        check("soup sheet shell closed", thinShell(sv, 0.02f, soupShell, scratch) == ThinShellStatus::Ok &&
              validateClosedMesh(soupShell.view(), scratch).closed());

        // Reversed edge and non-manifold detection.
        Sheet flip = flatSheet(3, 1.0f);
        std::swap(flip.tris[0], flip.tris[1]);
        EdgeReport fe = analyzeEdges(viewOf(flip), scratch);
        check("reversed edge detected", fe.misoriented > 0, "reversed=" + std::to_string(fe.misoriented));
        ThinShellMesh tmp;
        check("reversed sheet rejected", thinShell(viewOf(flip), 0.02f, tmp, scratch) == ThinShellStatus::NotOrientedSheet);
        Sheet extra = flatSheet(3, 1.0f);
        extra.tris.insert(extra.tris.end(), {extra.tris[0], extra.tris[1], extra.tris[2]});
        EdgeReport xe = analyzeEdges(viewOf(extra), scratch);
        check("non-manifold edge detected", xe.nonManifold > 0, "nonmanifold=" + std::to_string(xe.nonManifold));
    }

    // ---- thin shell on S13 refined BandedClothSim mesh with ClothWeave ----
    {
        BandedClothConfig cfg;
        cfg.rows = 16;
        cfg.cols = 16;
        cfg.pinTopRow = true;
        BandedClothSim sim(cfg);
        for (int s = 0; s < 90; ++s) sim.step(1.0f / 60.0f);
        ClothMesh mesh;
        ClothWeave weave;
        check("S13 refined mesh with weave", sim.refinedMeshWithWeave(2, mesh, weave));
        SurfaceMeshView v = clothSurfaceView(mesh, &weave);
        EdgeReport e = analyzeEdges(v, scratch);
        check("refined cloth is an open sheet", e.boundary > 0 && e.nonManifold == 0 && e.misoriented == 0,
              "boundary=" + std::to_string(e.boundary));
        const float thickness = 0.002f;
        ThinShellMesh shell;
        auto t0 = Clock::now();
        const ThinShellStatus st = thinShell(v, thickness, shell, scratch);
        const double firstMs = msSince(t0);
        check("cloth thin shell builds", st == ThinShellStatus::Ok, "status=" + std::to_string(int(st)));
        ClosedMeshReport c = validateClosedMesh(shell.view(), scratch);
        check("cloth shell: 0 open boundary edges", c.edges.boundary == 0);
        check("cloth shell: 0 non-manifold / reversed edges", c.edges.nonManifold == 0 && c.edges.misoriented == 0);
        double area = 0;
        for (std::size_t t = 0; t < v.triangleCount; ++t) {
            const std::uint32_t a = v.triangles[3 * t], b = v.triangles[3 * t + 1], cc = v.triangles[3 * t + 2];
            const double abx = v.px[b] - v.px[a], aby = v.py[b] - v.py[a], abz = v.pz[b] - v.pz[a];
            const double acx = v.px[cc] - v.px[a], acy = v.py[cc] - v.py[a], acz = v.pz[cc] - v.pz[a];
            const double cx = aby * acz - abz * acy, cy = abz * acx - abx * acz, cz = abx * acy - aby * acx;
            area += 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
        }
        const double expect = area * thickness;
        check("cloth shell volume > 0 and ~ area * thickness", c.signedVolume > 0 && std::fabs(c.signedVolume - expect) < 0.05 * expect,
              "volume=" + fmt(c.signedVolume, "%.6g") + " area*thickness=" + fmt(expect, "%.6g"));
        const std::size_t n = v.vertexCount;
        bool uvOk = shell.u.size() == shell.vertexCount(), tanOk = true;
        double maxDot = 0;
        for (std::size_t at = 0; at < shell.vertexCount(); ++at) {
            const std::size_t src = at < 2 * n ? at % n : std::string::npos;
            (void)src;
        }
        // Map each output vertex back through positions is ambiguous; compare by layout instead.
        for (std::size_t i = 0; i < n; ++i) {
            uvOk = uvOk && shell.u[i] == weave.u[i] && shell.v[i] == weave.v[i] &&
                   shell.u[n + i] == weave.u[i] && shell.v[n + i] == weave.v[i];
        }
        for (std::size_t at = 0; at < shell.vertexCount(); ++at) {
            const double d = double(shell.tx[at]) * shell.nx[at] + double(shell.ty[at]) * shell.ny[at] + double(shell.tz[at]) * shell.nz[at];
            maxDot = std::max(maxDot, std::fabs(d));
        }
        for (std::size_t i = 0; i < n; ++i) {
            tanOk = tanOk && shell.nx[n + i] == -shell.nx[i] && shell.ny[n + i] == -shell.ny[i] && shell.nz[n + i] == -shell.nz[i];
        }
        check("cloth weave UVs preserved on front and back", uvOk);
        check("tangents stay orthogonal to double-sided normals", maxDot < 1e-5, "max|dot(T,N)|=" + fmt(maxDot));
        check("back-face normals are negated front normals", tanOk);
        check("rim vertex count", shell.vertexCount() == 2 * n + 4 * shell.rimEdges,
              "rimEdges=" + std::to_string(shell.rimEdges));

        // Steady state allocations.
        thinShell(v, thickness, shell, scratch);
        long long allocs = -1;
        t0 = Clock::now();
        if (mphys_alloc::kAvailable) mphys_alloc::begin();
        bool okAll = true;
        for (int k = 0; k < 50; ++k) {
            okAll = okAll && thinShell(v, thickness, shell, scratch) == ThinShellStatus::Ok;
            validateClosedMesh(shell.view(), scratch);
        }
        if (mphys_alloc::kAvailable) { mphys_alloc::end(); allocs = mphys_alloc::count.load(); }
        const double ms = msSince(t0) / 50.0;
        check("thin shell steady state on reused buffers: 0 heap allocations", okAll && (!mphys_alloc::kAvailable || allocs == 0),
              "allocs=" + std::to_string(allocs) + " ms=" + fmt(ms) + " first=" + fmt(firstMs));
        std::printf("  [info] cloth thin shell (%zu verts, %zu tris): %.3f ms (PC x86_64)\n", shell.vertexCount(),
                    shell.triangleCount(), ms);
        const std::uint64_t h = shell.stateHash();
        thinShell(v, thickness, shell, scratch);
        check("thin shell stateHash repeatable", shell.stateHash() == h);
    }

    std::printf("%d/%d checks passed\n", gPass, gTotal);
    return gPass == gTotal ? 0 : 1;
}
