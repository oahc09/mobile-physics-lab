// Counting global allocator: replaces operator new / delete in this test binary only.
#include <atomic>
#include <cstdlib>
#include <new>

namespace {
std::atomic<long long> gAllocCount{0};
std::atomic<bool> gCountAlloc{false};
inline void noteAlloc() { if (gCountAlloc.load(std::memory_order_relaxed)) gAllocCount.fetch_add(1, std::memory_order_relaxed); }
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

#include "mphys/metaball2d.hpp"
#include "mphys/test_framework.hpp"
#include "mphys/theme_rigid2d.hpp"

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

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

Metaball2DConfig phoneCfg(int w, int h, MetaballFusionMode mode = MetaballFusionMode::Additive) {
    Metaball2DConfig c;
    c.gridWidth = w;
    c.gridHeight = h;
    c.originX = 0.0;
    c.originY = 0.0;
    c.worldWidth = 1.0;
    c.worldHeight = static_cast<double>(h) / static_cast<double>(w);
    c.fusion = mode;
    return c;
}

// Number of 4-connected components of cells with alpha > 0.5.
int countComponents(const MetaballField2D& f) {
    const int W = f.width(), H = f.height();
    const auto& a = f.alpha();
    std::vector<char> seen(a.size(), 0);
    std::vector<int> stack;
    int comps = 0;
    for (int s = 0; s < W * H; ++s) {
        if (seen[s] || !(a[s] > 0.5f)) continue;
        ++comps;
        stack.push_back(s);
        seen[s] = 1;
        while (!stack.empty()) {
            const int c = stack.back();
            stack.pop_back();
            const int x = c % W, y = c / W;
            const int nb[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (auto& d : nb) {
                const int nx = x + d[0], ny = y + d[1];
                if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
                const int ni = ny * W + nx;
                if (!seen[ni] && a[ni] > 0.5f) { seen[ni] = 1; stack.push_back(ni); }
            }
        }
    }
    return comps;
}

bool allFinite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

bool outputsFinite(const MetaballField2D& f) {
    return allFinite(f.field()) && allFinite(f.alpha()) && allFinite(f.normalX()) && allFinite(f.normalY()) &&
           allFinite(f.normalZ()) && allFinite(f.offsetX()) && allFinite(f.offsetY());
}

// ---------------------------------------------------------------- visual output
struct Img { int w, h; std::vector<uint8_t> rgb; };

void putPx(Img& im, int x, int y, double r, double g, double b) {
    if (x < 0 || y < 0 || x >= im.w || y >= im.h) return;
    auto c = [](double v) { v = std::clamp(v, 0.0, 1.0); return static_cast<uint8_t>(v * 255.0 + 0.5); };
    const size_t i = (static_cast<size_t>(y) * im.w + x) * 3;
    im.rgb[i] = c(r); im.rgb[i + 1] = c(g); im.rgb[i + 2] = c(b);
}

// Procedural "wallpaper": soft diagonal gradient with thin grid lines and dots.
void wallpaper(double u, double v, double& r, double& g, double& b) {
    u = u - std::floor(u);
    v = v - std::floor(v);
    r = 0.16 + 0.30 * u + 0.10 * v;
    g = 0.30 + 0.25 * (1.0 - v) + 0.08 * u;
    b = 0.55 + 0.30 * v - 0.10 * u;
    const double gx = std::fabs(u * 12.0 - std::round(u * 12.0));
    const double gy = std::fabs(v * 12.0 - std::round(v * 12.0));
    if (gx < 0.035 || gy < 0.035) { r *= 0.55; g *= 0.55; b *= 0.6; }
    const double dx = u * 12.0 - std::round(u * 12.0), dy = v * 12.0 - std::round(v * 12.0);
    if (dx * dx + dy * dy < 0.02) { r = 0.98; g = 0.85; b = 0.45; }
}

double bilinear(const std::vector<float>& a, int W, int H, double fx, double fy) {
    fx = std::clamp(fx, 0.0, static_cast<double>(W - 1));
    fy = std::clamp(fy, 0.0, static_cast<double>(H - 1));
    const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
    const int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    const double tx = fx - x0, ty = fy - y0;
    const double v00 = a[y0 * W + x0], v10 = a[y0 * W + x1], v01 = a[y1 * W + x0], v11 = a[y1 * W + x1];
    return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
}

enum class Panel { Mask, Normal, Refract };

// Renders one panel at outW x outH (upsampled from the field grid), mimicking the shader.
void renderPanel(const MetaballField2D& f, Panel p, int outW, int outH, Img& im, int ox, int oy) {
    const int W = f.width(), H = f.height();
    for (int y = 0; y < outH; ++y) {
        for (int x = 0; x < outW; ++x) {
            const double fx = (x + 0.5) / outW * W - 0.5;
            const double fy = (y + 0.5) / outH * H - 0.5;
            const double a = bilinear(f.alpha(), W, H, fx, fy);
            double r, g, b;
            if (p == Panel::Mask) {
                r = g = b = a;
            } else if (p == Panel::Normal) {
                const double nx = bilinear(f.normalX(), W, H, fx, fy);
                const double ny = bilinear(f.normalY(), W, H, fx, fy);
                const double nz = bilinear(f.normalZ(), W, H, fx, fy);
                // light from upper left
                const double lx = -0.45, ly = -0.55, lz = 0.70;
                const double ll = std::sqrt(lx * lx + ly * ly + lz * lz);
                const double nl = std::max(1e-9, std::sqrt(nx * nx + ny * ny + nz * nz));
                const double diff = std::max(0.0, (nx * lx + ny * ly + nz * lz) / (ll * nl));
                const double shade = 0.18 + 0.82 * diff;
                r = (nx / nl * 0.5 + 0.5) * 0.35 + shade * 0.65;
                g = (ny / nl * 0.5 + 0.5) * 0.35 + shade * 0.65;
                b = (nz / nl * 0.5 + 0.5) * 0.35 + shade * 0.65;
                // background outside
                r = r * a + 0.08 * (1 - a); g = g * a + 0.08 * (1 - a); b = b * a + 0.10 * (1 - a);
            } else {
                const double dx = bilinear(f.offsetX(), W, H, fx, fy);
                const double dy = bilinear(f.offsetY(), W, H, fx, fy);
                const double u = (x + 0.5) / outW, v = (y + 0.5) / outH;
                // offsets are UV fractions of the domain; domain aspect = world aspect
                wallpaper(u + dx, v + dy, r, g, b);
                // subtle glass tint + rim highlight from the normal
                const double nx = bilinear(f.normalX(), W, H, fx, fy);
                const double ny = bilinear(f.normalY(), W, H, fx, fy);
                const double rim = std::clamp(std::sqrt(nx * nx + ny * ny) * 1.4, 0.0, 1.0);
                const double spec = std::pow(std::max(0.0, -nx * 0.6 - ny * 0.7), 3.0) * rim;
                r = r * (1 - 0.10 * a) + 0.10 * a + 0.6 * spec * a;
                g = g * (1 - 0.06 * a) + 0.12 * a + 0.6 * spec * a;
                b = b * (1 - 0.02 * a) + 0.14 * a + 0.6 * spec * a;
            }
            putPx(im, ox + x, oy + y, r, g, b);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    TestSuite suite("metaball2d");
    std::string visPath;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--vis=", 6) == 0) visPath = argv[i] + 6;
    }

    // 1. Kernel properties: compact support, C2 boundary, monotone.
    {
        bool ok = metaballKernel(0.0) == 1.0 && metaballKernel(1.0) == 0.0 && metaballKernel(1.5) == 0.0;
        bool mono = true;
        double prev = 1.0;
        for (int i = 1; i <= 100; ++i) {
            const double k = metaballKernel(i / 100.0);
            if (k > prev + 1e-15) mono = false;
            prev = k;
        }
        const double dNear1 = std::fabs(metaballKernelDeriv(0.999));
        suite.check("kernel: k(0)=1, compact support k(q>=1)=0, monotone, flat at boundary",
                    ok && mono && dNear1 < 1e-4, "dk/dq(0.999)=" + fmtDouble(dNear1, 8));
    }

    // 2. Analytic gradient vs central finite differences (additive and smooth union).
    for (MetaballFusionMode mode : {MetaballFusionMode::Additive, MetaballFusionMode::SmoothUnion}) {
        MetaballField2D f(phoneCfg(96, 192, mode));
        std::vector<MetaballBlob2D> blobs = {
            {0.40, 0.90, 0.16, 1.0}, {0.58, 1.02, 0.13, 0.9}, {0.50, 1.25, 0.18, 1.1}, {0.30, 1.40, 0.10, 0.8}};
        f.update(blobs.data(), static_cast<int>(blobs.size()));
        const double h = 1e-5;
        double maxErr = 0.0, maxGrad = 0.0;
        int compared = 0;
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> ux(0.05, 0.95), uy(0.6, 1.7);
        for (int s = 0; s < 4000; ++s) {
            const double x = ux(rng), y = uy(rng);
            double gx, gy;
            f.evaluateFieldGradient(x, y, gx, gy);
            const double fx1 = f.evaluateField(x + h, y), fx0 = f.evaluateField(x - h, y);
            const double fy1 = f.evaluateField(x, y + h), fy0 = f.evaluateField(x, y - h);
            const double dx = (fx1 - fx0) / (2 * h), dy = (fy1 - fy0) / (2 * h);
            // skip samples close to a support boundary or smooth-union kink where FD is unreliable
            maxErr = std::max(maxErr, std::max(std::fabs(dx - gx), std::fabs(dy - gy)));
            maxGrad = std::max(maxGrad, std::max(std::fabs(gx), std::fabs(gy)));
            ++compared;
        }
        // grid gradient equals point evaluation
        double gridErr = 0.0;
        for (int row = 0; row < f.height(); ++row) {
            for (int col = 0; col < f.width(); ++col) {
                double x, y, gx, gy;
                f.cellCenter(col, row, x, y);
                f.evaluateFieldGradient(x, y, gx, gy);
                const size_t i = static_cast<size_t>(row) * f.width() + col;
                gridErr = std::max(gridErr, std::max(std::fabs(gx - f.gradientX()[i]), std::fabs(gy - f.gradientY()[i])));
            }
        }
        const char* name = mode == MetaballFusionMode::Additive ? "additive" : "smooth-union";
        suite.check(std::string("analytic field gradient matches central finite differences (") + name + ")",
                    maxErr < 2e-3 * std::max(1.0, maxGrad) && compared > 0,
                    "max |analytic - FD| = " + fmtDouble(maxErr, 6) + ", max |grad| = " + fmtDouble(maxGrad, 3));
        suite.check(std::string("grid gradient equals point evaluation (") + name + ")", gridErr < 1e-5,
                    "max diff " + fmtDouble(gridErr, 8));

        // Normals: unit length, nz > 0, outward xy opposite to gradient (image space).
        double maxLenErr = 0.0;
        bool orient = true, nzPos = true;
        for (size_t i = 0; i < f.cellCount(); ++i) {
            const double nx = f.normalX()[i], ny = f.normalY()[i], nz = f.normalZ()[i];
            maxLenErr = std::max(maxLenErr, std::fabs(std::sqrt(nx * nx + ny * ny + nz * nz) - 1.0));
            if (nz <= 0.0) nzPos = false;
            const double gx = f.gradientX()[i];
            if (std::fabs(gx) > 1e-3 && std::fabs(nx) > 1e-6 && gx * nx > 0.0) orient = false;
        }
        suite.check(std::string("normals are unit length, face +z, and point outward (") + name + ")",
                    maxLenErr < 1e-5 && orient && nzPos, "max |len-1| = " + fmtDouble(maxLenErr, 8));
    }

    // 2b. Normal from analytic gradient vs normal from FD gradient of the field on the grid.
    {
        MetaballField2D f(phoneCfg(96, 192));
        std::vector<MetaballBlob2D> blobs = {{0.5, 1.0, 0.2, 1.0}, {0.62, 1.2, 0.15, 1.0}};
        f.update(blobs.data(), 2);
        const int W = f.width(), H = f.height();
        double maxAng = 0.0;
        int n = 0;
        for (int row = 2; row < H - 2; ++row) {
            for (int col = 2; col < W - 2; ++col) {
                const size_t i = static_cast<size_t>(row) * W + col;
                if (f.alpha()[i] <= 0.01f) continue;
                const double cw = 1.0 / W, ch = 2.0 / H;
                const double fdx = (f.field()[i + 1] - f.field()[i - 1]) / (2 * cw);
                // rows go downward (topRowFirst): row+1 is lower world y
                const double fdy = -(static_cast<double>(f.field()[i + W]) - f.field()[i - W]) / (2 * ch);
                const double agx = f.gradientX()[i], agy = f.gradientY()[i];
                const double m1 = std::hypot(fdx, fdy), m2 = std::hypot(agx, agy);
                if (m1 < 0.5 || m2 < 0.5) continue; // near the flat top the direction is dominated by float storage noise
                double c = (fdx * agx + fdy * agy) / (m1 * m2);
                c = std::clamp(c, -1.0, 1.0);
                maxAng = std::max(maxAng, std::acos(c) * 180.0 / M_PI);
                ++n;
            }
        }
        suite.check("analytic gradient direction matches grid finite-difference gradient (normal map)",
                    n > 100 && maxAng < 2.5, "max angle " + fmtDouble(maxAng, 4) + " deg over " + std::to_string(n) + " cells");
    }

    // 3. Two blobs approaching: fusion bridge forms, then separates cleanly when pulled apart.
    for (MetaballFusionMode mode : {MetaballFusionMode::Additive, MetaballFusionMode::SmoothUnion}) {
        MetaballField2D f(phoneCfg(96, 192, mode));
        const double r = 0.12;
        std::vector<int> comps;
        std::vector<double> ds;
        // approach from 0.60 down to 0.16, then pull apart back to 0.60
        std::vector<double> seq;
        for (double d = 0.60; d >= 0.16 - 1e-9; d -= 0.02) seq.push_back(d);
        for (double d = 0.18; d <= 0.60 + 1e-9; d += 0.02) seq.push_back(d);
        std::vector<float> midAlpha;
        for (double d : seq) {
            MetaballBlob2D b[2] = {{0.5 - d / 2, 1.0, r, 1.0}, {0.5 + d / 2, 1.0, r, 1.0}};
            f.update(b, 2);
            comps.push_back(countComponents(f));
            ds.push_back(d);
            // alpha at the midpoint between centres
            double best = 1e9; float ma = 0;
            for (int row = 0; row < f.height(); ++row) for (int col = 0; col < f.width(); ++col) {
                double x, y; f.cellCenter(col, row, x, y);
                const double dd = std::hypot(x - 0.5, y - 1.0);
                if (dd < best) { best = dd; ma = f.alpha()[static_cast<size_t>(row) * f.width() + col]; }
            }
            (void)ma;
            midAlpha.push_back(static_cast<float>(f.evaluateField(0.5, 1.0)));
        }
        const size_t half = 22; // index of closest approach (0.60..0.16 step 0.02 -> indices 0..22)
        const bool farSeparated = comps.front() == 2 && comps.back() == 2;
        const bool mergedClose = comps[half] == 1;
        bool monotoneApproach = true, monotoneSeparate = true;
        for (size_t i = 1; i <= half; ++i) if (comps[i] > comps[i - 1]) monotoneApproach = false;
        for (size_t i = half + 1; i < comps.size(); ++i) if (comps[i] < comps[i - 1]) monotoneSeparate = false;
        bool onlyOneOrTwo = true;
        for (int c : comps) if (c != 1 && c != 2) onlyOneOrTwo = false;
        // symmetry of merge/split distance
        double mergeD = -1, splitD = -1;
        for (size_t i = 1; i <= half; ++i) if (comps[i] == 1 && comps[i - 1] == 2) mergeD = ds[i];
        for (size_t i = half + 1; i < comps.size(); ++i) if (comps[i] == 2 && comps[i - 1] == 1) splitD = ds[i];
        // midpoint alpha rises smoothly (no jumps) while approaching
        double maxJump = 0.0;
        for (size_t i = 1; i < midAlpha.size(); ++i) maxJump = std::max(maxJump, std::fabs(double(midAlpha[i]) - midAlpha[i - 1]));
        const char* name = mode == MetaballFusionMode::Additive ? "additive" : "smooth-union";
        suite.check(std::string("two blobs merge into one connected iso-region and separate again (") + name + ")",
                    farSeparated && mergedClose && monotoneApproach && monotoneSeparate && onlyOneOrTwo,
                    "components far=" + std::to_string(comps.front()) + " close=" + std::to_string(comps[half]) +
                        " end=" + std::to_string(comps.back()) + ", merge d=" + fmtDouble(mergeD, 3) +
                        ", split d=" + fmtDouble(splitD, 3));
        suite.check(std::string("fusion bridge grows continuously, midpoint field has no jumps (") + name + ")",
                    maxJump < 0.25 && midAlpha[half] > 0.5f && midAlpha.back() < 0.01f && midAlpha.front() < 0.01f,
                    "max step change " + fmtDouble(maxJump, 4));
    }

    // 4. Refraction offset: zero outside droplet, bounded inside, smooth across boundary.
    {
        Metaball2DConfig c = phoneCfg(96, 192);
        MetaballField2D f(c);
        MetaballBlob2D b{0.5, 1.0, 0.2, 1.0};
        f.update(&b, 1);
        double maxOutside = 0.0, maxInside = 0.0;
        bool outsideIsFar = true;
        for (size_t i = 0; i < f.cellCount(); ++i) {
            const double o = std::hypot(f.offsetX()[i], f.offsetY()[i]);
            if (f.alpha()[i] == 0.0f) maxOutside = std::max(maxOutside, o);
            else maxInside = std::max(maxInside, o);
            if (f.alpha()[i] == 0.0f && f.field()[i] > c.isoThreshold - c.edgeSoftness + 1e-6) outsideIsFar = false;
        }
        suite.check("refraction offset is exactly zero outside the droplet mask", maxOutside == 0.0 && outsideIsFar,
                    "max outside " + fmtDouble(maxOutside, 8));
        suite.check("refraction offset is bounded inside by refractionStrength",
                    maxInside > 0.2 * c.refractionStrength && maxInside <= c.refractionStrength + 1e-6,
                    "max inside " + fmtDouble(maxInside, 5) + " UV, strength " + fmtDouble(c.refractionStrength, 4));

        // radial profile along a horizontal line through the centre: continuous, no spikes
        int rowC = 0; double bestD = 1e9;
        for (int row = 0; row < f.height(); ++row) { double x, y; f.cellCenter(0, row, x, y); if (std::fabs(y - 1.0) < bestD) { bestD = std::fabs(y - 1.0); rowC = row; } }
        double maxStep = 0.0;
        std::vector<double> prof;
        for (int col = 0; col < f.width(); ++col) {
            const size_t i = static_cast<size_t>(rowC) * f.width() + col;
            prof.push_back(f.offsetX()[i]);
        }
        for (size_t i = 1; i < prof.size(); ++i) maxStep = std::max(maxStep, std::fabs(prof[i] - prof[i - 1]));
        // inward: left of centre offset x > 0 (towards centre), right of centre < 0
        const bool inward = prof[f.width() / 2 - 12] > 0.0 && prof[f.width() / 2 + 12] < 0.0;
        suite.check("refraction profile is continuous across the boundary and points inward",
                    maxStep < 0.5 * c.refractionStrength && inward, "max neighbour step " + fmtDouble(maxStep, 5));

        // pixel-space mode scales by grid size
        Metaball2DConfig cp = c;
        cp.offsetSpace = MetaballOffsetSpace::Pixels;
        MetaballField2D fp(cp);
        fp.update(&b, 1);
        double ratioErr = 0.0;
        for (size_t i = 0; i < f.cellCount(); ++i) {
            ratioErr = std::max(ratioErr, std::fabs(double(fp.offsetX()[i]) - double(f.offsetX()[i]) * f.width()));
            ratioErr = std::max(ratioErr, std::fabs(double(fp.offsetY()[i]) - double(f.offsetY()[i]) * f.height()));
        }
        suite.check("pixel-space offsets equal UV offsets times grid size", ratioErr < 1e-5, "max diff " + fmtDouble(ratioErr, 8));

        // packed outputs
        std::vector<uint8_t> rgba(f.cellCount() * 4), rg(f.cellCount() * 2), r8(f.cellCount());
        const bool packed = f.packNormalRGBA8(rgba.data(), rgba.size()) && f.packOffsetRG8(rg.data(), rg.size()) &&
                            f.packAlphaR8(r8.data(), r8.size()) && !f.packAlphaR8(r8.data(), 3) && !f.packNormalRGBA8(nullptr, 0);
        int badOutside = 0;
        for (size_t i = 0; i < f.cellCount(); ++i) {
            if (f.alpha()[i] == 0.0f && (std::abs(int(rg[2 * i]) - 128) > 0 || std::abs(int(rg[2 * i + 1]) - 128) > 0)) ++badOutside;
        }
        suite.check("packed R8/RG8/RGBA8 outputs succeed, reject short buffers, RG8 encodes zero as 128",
                    packed && badOutside == 0, "outside texels not 128: " + std::to_string(badOutside));
    }

    // 5. Degenerate / non-finite inputs.
    {
        MetaballField2D f(phoneCfg(64, 128));
        MetaballBlob2D bad[] = {{kNaN, 0.5, 0.1, 1.0}, {0.5, kInf, 0.1, 1.0}, {0.5, 0.5, 0.0, 1.0},
                                {0.5, 0.5, -0.2, 1.0}, {0.5, 0.5, kNaN, 1.0}, {0.5, 0.5, 0.1, kInf},
                                {0.5, 0.5, 0.1, -1.0}, {1e300, -1e300, 1e300, 1e300}, {0.4, 1.0, 0.15, 1.0}};
        const int active = f.setBlobs(bad, 9);
        f.update();
        const bool finite1 = outputsFinite(f);
        f.update(nullptr, 0);
        bool emptyZero = true;
        for (size_t i = 0; i < f.cellCount(); ++i)
            if (f.alpha()[i] != 0.0f || f.offsetX()[i] != 0.0f || f.offsetY()[i] != 0.0f || f.normalZ()[i] != 1.0f) emptyZero = false;
        f.update(bad, -5);
        const bool finite2 = outputsFinite(f) && f.blobCount() == 0;
        suite.check("NaN/Inf/zero/negative radius or weight blobs are rejected; finite blobs kept",
                    active == 2 && finite1, "active=" + std::to_string(active) + " rejected=" + std::to_string(f.stats().rejectedBlobs));
        suite.check("empty blob list gives zero mask, zero offsets, flat normals", emptyZero);
        suite.check("null/negative-count blob list is safe and finite", finite2);

        Metaball2DConfig badCfg;
        badCfg.gridWidth = 0;
        badCfg.gridHeight = -4;
        badCfg.worldWidth = kNaN;
        badCfg.worldHeight = -1.0;
        badCfg.originX = kInf;
        badCfg.supportScale = kNaN;
        badCfg.domeWidth = 0.0;
        MetaballField2D g;
        const bool sanitized = !g.configure(badCfg);
        MetaballBlob2D one{0.5, 0.5, 0.2, 1.0};
        g.update(&one, 1);
        suite.check("degenerate grid/config is sanitized and produces finite output",
                    sanitized && g.width() >= 1 && g.height() >= 1 && outputsFinite(g),
                    "grid " + std::to_string(g.width()) + "x" + std::to_string(g.height()));

        // C ABI guards
        MphysMetaball2D* m = mphys_metaball2d_create(64, 128, 0, 0, 1, 2);
        double cb[] = {0.5, 1.0, 0.15, 1.0, kNaN, 0.2, 0.1, 1.0};
        const int act = mphys_metaball2d_set_blobs(m, cb, 2);
        const int up = mphys_metaball2d_update(m);
        std::vector<uint8_t> buf(64 * 128 * 4);
        const int pk = mphys_metaball2d_pack_offset_rgba8(m, buf.data(), static_cast<int>(buf.size()));
        const bool nullSafe = mphys_metaball2d_update(nullptr) == -1 && mphys_metaball2d_set_blobs(nullptr, cb, 1) == -1 &&
                              mphys_metaball2d_pack_alpha_r8(m, buf.data(), 4) == -1 && mphys_metaball2d_width(nullptr) == 0;
        mphys_metaball2d_destroy(m);
        mphys_metaball2d_destroy(nullptr);
        suite.check("C ABI: create/set/update/pack work, invalid blobs rejected, null handles safe",
                    m && act == 1 && up == 0 && pk == 0 && nullSafe, "active=" + std::to_string(act));
    }

    // 6. Local bounding-box update touches far fewer cells than blobs * grid.
    {
        MetaballField2D f(phoneCfg(96, 192));
        std::vector<MetaballBlob2D> blobs;
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> ux(0.1, 0.9), uy(0.2, 1.8);
        for (int i = 0; i < 60; ++i) blobs.push_back({ux(rng), uy(rng), 0.05, 1.0});
        f.update(blobs.data(), 60);
        const long long full = 60LL * 96 * 192;
        suite.check("compact support: local bounding boxes visit << blobs * grid cells",
                    f.stats().cellsUpdated < full / 5, std::to_string(f.stats().cellsUpdated) + " visits vs " + std::to_string(full) + " full");
    }

    // 7. Connectable to ThemeRigid2D bodies without coupling: circles -> blobs.
    {
        ThemeRigid2DWorld world;
        for (int i = 0; i < 12; ++i) {
            ThemeBodyDesc d;
            d.shape = ShapeType2D::Circle;
            d.radius = 0.18;
            d.x = 0.6 + (i % 4) * 0.7;
            d.y = 0.5 + (i / 4) * 0.6;
            world.addBody(d);
        }
        for (int s = 0; s < 120; ++s) world.step(1.0 / 60.0);
        std::vector<ThemeBodyTransform> xf(static_cast<size_t>(world.dynamicBodyCount()));
        const int n = world.copyTransforms(xf.data(), static_cast<int>(xf.size()));
        std::vector<MetaballBlob2D> blobs;
        for (int i = 0; i < n; ++i)
            if (xf[i].shape == ShapeType2D::Circle) blobs.push_back({xf[i].x, xf[i].y, xf[i].radius, 1.0});
        Metaball2DConfig c;
        c.gridWidth = 72; c.gridHeight = 128;
        c.worldWidth = world.width(); c.worldHeight = world.height();
        MetaballField2D f(c);
        f.update(blobs.data(), static_cast<int>(blobs.size()));
        suite.check("ThemeRigid2D circle transforms feed metaball blobs directly",
                    blobs.size() == 12 && f.stats().coveredCells > 0 && outputsFinite(f),
                    "blobs=" + std::to_string(blobs.size()) + " covered=" + std::to_string(f.stats().coveredCells));
    }

    // 8. Zero heap allocations during update() after warm-up.
    {
        MetaballField2D f(phoneCfg(96, 192));
        f.reserve(64);
        std::vector<MetaballBlob2D> blobs(60);
        for (int i = 0; i < 60; ++i) blobs[i] = {0.1 + 0.013 * i, 0.3 + 0.025 * i, 0.06, 1.0};
        f.update(blobs.data(), 60);
        MetaballField2D fs(phoneCfg(64, 128, MetaballFusionMode::SmoothUnion));
        fs.reserve(64);
        fs.update(blobs.data(), 60);
        MphysMetaball2D* m = mphys_metaball2d_create(64, 128, 0, 0, 1, 2);
        mphys_metaball2d_reserve(m, 64);
        std::vector<uint8_t> pack(96 * 192 * 4);

#if !defined(__SANITIZE_ADDRESS__)
        gCountAlloc = true;
        { std::vector<double> probe(1000); (void)probe; }
        gCountAlloc = false;
        const long long selfCheck = gAllocCount.load();

        gAllocCount = 0;
        gCountAlloc = true;
        for (int k = 0; k < 200; ++k) {
            for (int i = 0; i < 60; ++i) blobs[i].x += 0.0001 * ((k + i) % 3 - 1);
            f.setBlobs(blobs.data(), 60);
            f.update();
            fs.update(blobs.data(), 60);
            f.packNormalRGBA8(pack.data(), pack.size());
            f.packOffsetAlphaRGBA8(pack.data(), pack.size());
            mphys_metaball2d_update(m);
        }
        gCountAlloc = false;
        const long long allocs = gAllocCount.load();
        suite.check("zero heap allocations during update()/setBlobs()/pack after warm-up",
                    allocs == 0 && selfCheck > 0, "allocations=" + std::to_string(allocs) + ", counter self-check=" + std::to_string(selfCheck));
#else
        suite.check("zero heap allocations during update() (skipped under ASan)", true, "ASan replaces operator new");
#endif
        mphys_metaball2d_destroy(m);
    }

    // 9. Benchmark: 60 blobs on mobile grids (PC Linux x86_64).
    for (auto grid : {std::pair<int, int>{64, 128}, std::pair<int, int>{96, 192}}) {
        for (MetaballFusionMode mode : {MetaballFusionMode::Additive, MetaballFusionMode::SmoothUnion}) {
            MetaballField2D f(phoneCfg(grid.first, grid.second, mode));
            f.reserve(64);
            std::vector<MetaballBlob2D> blobs;
            std::mt19937 rng(11);
            std::uniform_real_distribution<double> ux(0.08, 0.92), uy(0.1, grid.second / double(grid.first) - 0.1), ur(0.04, 0.08);
            for (int i = 0; i < 60; ++i) blobs.push_back({ux(rng), uy(rng), ur(rng), 1.0});
            std::vector<uint8_t> pack(static_cast<size_t>(grid.first) * grid.second * 4);
            f.update(blobs.data(), 60);
            const int reps = 300;
            std::vector<double> samples, samplesPack;
            double checksum = 0;
            for (int trial = 0; trial < 9; ++trial) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < reps; ++k) {
                    for (int i = 0; i < 60; ++i) blobs[i].y += 0.0005 * ((k + i) % 5 - 2);
                    f.update(blobs.data(), 60);
                }
                const auto t1 = std::chrono::steady_clock::now();
                for (int k = 0; k < reps; ++k) {
                    f.update(blobs.data(), 60);
                    f.packNormalRGBA8(pack.data(), pack.size());
                    f.packOffsetAlphaRGBA8(pack.data(), pack.size());
                }
                const auto t2 = std::chrono::steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / reps);
                samplesPack.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count() / reps);
                checksum += f.stats().maxField;
            }
            std::sort(samples.begin(), samples.end());
            std::sort(samplesPack.begin(), samplesPack.end());
            const double med = samples[samples.size() / 2];
            std::printf("  BENCH 60 blobs %dx%d %s (PC Linux x86_64 GCC -O2, NOT phone): update median %.4f ms (min %.4f, max %.4f), update+pack median %.4f ms; target < 1.2 ms is for arm64 and unverified on phone; checksum %.3f\n",
                        grid.first, grid.second, mode == MetaballFusionMode::Additive ? "additive" : "smooth-union",
                        med, samples.front(), samples.back(), samplesPack[samplesPack.size() / 2], checksum);
            suite.check(std::string("benchmark ran and produced finite output ") + std::to_string(grid.first) + "x" + std::to_string(grid.second),
                        outputsFinite(f) && med > 0.0);
        }
    }

    // 10. Visual: fusion sequence x (mask, normal, refraction).
    if (!visPath.empty()) {
        const int GW = 144, GH = 288;
        const int PW = 216, PH = 432, GAP = 12;
        const double seps[5] = {0.62, 0.46, 0.36, 0.26, 0.46};
        Img im;
        im.w = GAP + 5 * (PW + GAP);
        im.h = GAP + 3 * (PH + GAP);
        im.rgb.assign(static_cast<size_t>(im.w) * im.h * 3, 24);
        for (int s = 0; s < 5; ++s) {
            MetaballField2D f(phoneCfg(GW, GH));
            const double d = seps[s];
            std::vector<MetaballBlob2D> blobs = {
                {0.5 - d / 2, 1.12, 0.15, 1.0}, {0.5 + d / 2, 1.12, 0.15, 1.0},
                {0.5, 0.62, 0.11, 1.0}, {0.5 + 0.02 * s, 0.40 + 0.03 * s, 0.09, 1.0}};
            f.update(blobs.data(), static_cast<int>(blobs.size()));
            const int ox = GAP + s * (PW + GAP);
            renderPanel(f, Panel::Mask, PW, PH, im, ox, GAP);
            renderPanel(f, Panel::Normal, PW, PH, im, ox, GAP + (PH + GAP));
            renderPanel(f, Panel::Refract, PW, PH, im, ox, GAP + 2 * (PH + GAP));
        }
        // write binary PPM (converted to PNG by the caller)
        FILE* fp = std::fopen(visPath.c_str(), "wb");
        bool ok = fp != nullptr;
        if (fp) {
            std::fprintf(fp, "P6\n%d %d\n255\n", im.w, im.h);
            ok = std::fwrite(im.rgb.data(), 1, im.rgb.size(), fp) == im.rgb.size();
            std::fclose(fp);
        }
        suite.check("visual PPM written", ok, visPath);
    }

    std::printf("metaball2d: %d / %d PASSED\n", suite.passedCount(), suite.totalCount());
    return suite.allPassed() ? 0 : 1;
}
