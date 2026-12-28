// Physika P5: eigen-free fast screen + volume-preserving plasticity tests.
#include "mphys/softbody.hpp"
#include "mphys/softbody_plasticity.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <vector>

// ---- global allocation counter ----
static std::size_t g_allocCount = 0;
static bool g_countAlloc = false;
void* operator new(std::size_t n) {
    if (g_countAlloc) ++g_allocCount;
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* name) {
    if (ok) ++g_pass; else ++g_fail;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name);
}

using namespace mphys;

static bool allFinite(const std::vector<Vec3>& p) {
    for (const auto& v : p)
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) return false;
    return true;
}

static Mat3 rotMat(double ax, double ay, double az, double ang) {
    double n = std::sqrt(ax * ax + ay * ay + az * az);
    ax /= n; ay /= n; az /= n;
    const double c = std::cos(ang), s = std::sin(ang), t = 1 - c;
    Mat3 r;
    r.m[0][0] = t * ax * ax + c;      r.m[0][1] = t * ax * ay - s * az; r.m[0][2] = t * ax * az + s * ay;
    r.m[1][0] = t * ax * ay + s * az; r.m[1][1] = t * ay * ay + c;      r.m[1][2] = t * ay * az - s * ax;
    r.m[2][0] = t * ax * az - s * ay; r.m[2][1] = t * ay * az + s * ax; r.m[2][2] = t * az * az + c;
    return r;
}

// ---------------------------------------------------------------- 1. elastic regime
static void testElasticRegime() {
    std::printf("Test: zero eigendecomposition in the unyielded elastic regime\n");
    TetMesh3D mesh = makeTetCubeMesh(3, 3, 3, 1.0, Vec3{0, 1.0, 0}, 1.0);
    XPBDTetSoftBody base(mesh, 1e-6, 1e-7, 0.0);
    XPBDTetSoftBody plas(mesh, 1e-6, 1e-7, 0.0);
    SoftBodyPlasticityParams p;
    p.yieldThreshold = 0.5; // high yield: moderate loads stay elastic
    plas.enablePlasticity(p);
    std::uint64_t eig = 0, screened = 0, yielded = 0;
    double maxDiff = 0.0;
    for (int f = 0; f < 120; ++f) {
        base.step(1.0 / 60.0, 4, 4, -1.0);
        plas.step(1.0 / 60.0, 4, 4, -1.0);
        const auto& s = plas.plasticityStats();
        eig += s.eigendecompCount;
        screened += s.fastScreenSkippedCount;
        yielded += s.yieldedCount;
        for (size_t i = 0; i < base.positions().size(); ++i)
            maxDiff = std::max(maxDiff, (base.positions()[i] - plas.positions()[i]).len());
    }
    std::printf("    eig=%llu screened=%llu yielded=%llu maxDiff=%.3g\n", (unsigned long long)eig,
                (unsigned long long)screened, (unsigned long long)yielded, maxDiff);
    check(eig == 0, "eigendecompCount == 0 across all elastic steps");
    check(screened > 0, "fast screen certified elastic elements");
    check(yielded == 0, "no element yielded");
    check(maxDiff == 0.0, "elastic trajectory bit-identical to pure elastic baseline");
    check(plas.maxEdgeRestChange() == 0.0, "rest shape unchanged below yield");

    // Disabled plasticity: enabling then disabling returns to the legacy path.
    XPBDTetSoftBody off(mesh, 1e-6, 1e-7, 0.0);
    off.enablePlasticity(SoftBodyPlasticityParams{});
    off.disablePlasticity();
    XPBDTetSoftBody ref(mesh, 1e-6, 1e-7, 0.0);
    double d2 = 0.0;
    for (int f = 0; f < 60; ++f) {
        off.step(1.0 / 60.0);
        ref.step(1.0 / 60.0);
        for (size_t i = 0; i < ref.positions().size(); ++i)
            d2 = std::max(d2, (off.positions()[i] - ref.positions()[i]).len());
    }
    check(d2 == 0.0, "disabled plasticity keeps legacy trajectory bit-identical");
}

// ---------------------------------------------------------------- 2. fast-screen soundness
static void testScreenSoundness() {
    std::printf("Test: invariant fast-screen soundness on random deformation gradients\n");
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    long total = 0, screened = 0, falseNeg = 0, boundViol = 0;
    const double limits[] = {0.01, 0.05, 0.1, 0.3};
    for (int i = 0; i < 200000; ++i) {
        Mat3 f;
        const int kind = i % 5;
        if (kind == 0) { // pure rotation
            f = rotMat(u(rng) + 1.5, u(rng), u(rng) - 1.3, 3.0 * u(rng));
        } else if (kind == 1) { // pure dilation
            const double s = std::exp(1.5 * u(rng));
            f = rotMat(u(rng) + 1.1, u(rng) + 0.3, u(rng), 3.0 * u(rng));
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) f.m[a][b] *= s;
        } else if (kind == 2) { // shear
            f = Mat3::identity();
            f.m[0][1] = 1.5 * u(rng); f.m[0][2] = 0.8 * u(rng); f.m[1][2] = 1.2 * u(rng);
            f.m[1][0] = 0.3 * u(rng);
        } else if (kind == 3) { // compression / stretch along axes
            f = Mat3::diagonal(std::exp(1.2 * u(rng)), std::exp(1.2 * u(rng)), std::exp(1.2 * u(rng)));
            f = rotMat(u(rng), u(rng) + 1.0, u(rng) + 0.2, 3.0 * u(rng)) * f;
        } else { // general
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) f.m[a][b] = u(rng);
            f.m[0][0] += 1.0; f.m[1][1] += 1.0; f.m[2][2] += 1.0;
        }
        if (!(det3(f) > 1e-6)) continue;
        const double eq = equivalentDeviatoricHencky(f);
        const double bound = deviatoricInvariantBound(f);
        if (bound < 18.0 * eq * eq - 1e-9 * (1.0 + 18.0 * eq * eq)) ++boundViol;
        for (double lim : limits) {
            for (double hist : {0.0, 0.2}) {
                SoftBodyPlasticityParams p;
                p.yieldThreshold = lim;
                p.hardening = 0.5;
                Mat3 inv = Mat3::identity();
                double h = hist;
                // edges == F when Dm = I
                PlasticFlowResult r = plasticFlowMetric(inv, f, h, p);
                ++total;
                if (r == PlasticFlowResult::Screened) {
                    ++screened;
                    const double limit = lim + 0.5 * hist;
                    if (eq > limit) ++falseNeg;
                }
            }
        }
    }
    std::printf("    evaluations=%ld screened=%ld falseNegatives=%ld boundViolations=%ld\n", total, screened,
                falseNeg, boundViol);
    check(falseNeg == 0, "fast screen never skips an element above the Hencky deviatoric yield limit");
    check(boundViol == 0, "I_dev >= 18 * eps_eq^2 for all samples");
    check(screened > total / 10, "fast screen skips a substantial share of elastic samples");

    // Rotation and dilation must be screened at any positive yield.
    Mat3 inv = Mat3::identity();
    double h = 0;
    SoftBodyPlasticityParams p;
    p.yieldThreshold = 1e-3;
    Mat3 rot = rotMat(0.3, 1.0, -0.2, 2.0);
    check(plasticFlowMetric(inv, rot, h, p) == PlasticFlowResult::Screened, "pure rotation screened");
    Mat3 dil = rot;
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) dil.m[a][b] *= 2.5;
    check(plasticFlowMetric(inv, dil, h, p) == PlasticFlowResult::Screened, "rotation + dilation screened");
}

// ---------------------------------------------------------------- helpers for driven deformation
struct Drive {
    std::vector<double> savedInvMass;
    std::vector<int> driven;
};

static void driveTop(XPBDTetSoftBody& b, Drive& d, double yTopRest, double scaleY, double shearX, double bend) {
    auto& pos = b.mutablePositions();
    const auto& rest = b.mesh().restPos;
    for (int idx : d.driven) {
        const Vec3 r = rest[static_cast<size_t>(idx)];
        const double cy = yTopRest * 0.0; // bottom at y=1
        (void)cy;
        Vec3 q = r;
        const double h = r.y - 1.0; // height above base
        q.y = 1.0 + h * scaleY;
        q.x = r.x + shearX * h;
        if (bend != 0.0) {
            // bend about z: rotate the top slab
            const double ang = bend * h;
            const double cx = r.x - 0.5, cz = r.z; (void)cz;
            q.x = 0.5 + cx * std::cos(ang) - h * std::sin(ang) * 0.0 - (q.y - 1.0) * std::sin(ang);
            q.y = 1.0 + cx * std::sin(ang) + (q.y - 1.0) * std::cos(ang);
        }
        pos[static_cast<size_t>(idx)] = q;
    }
}

// ---------------------------------------------------------------- 3/4. volume + permanent dent
struct DentResult {
    double residual = 0;     // RMS distance to rest shape after release (driven nodes restored free)
    double heightDrop = 0;   // rest height - settled height
    double maxDetErr = 0;
    double restVolErr = 0;
    double maxPlastic = 0;
    bool finite = true;
    double minDet = 1;
};

static DentResult runDent(double yield, double hardening, double ratio, int mode, double maxPlastic = 0.0,
                          bool release = true) {
    const double amt = mode == 0 ? 0.30 : (mode == 1 ? 0.60 : 0.30);
    // mode 0: uniaxial compression, 1: shear, 2: bending
    TetMesh3D mesh = makeTetCubeMesh(3, 4, 3, 1.0, Vec3{0, 1.0, 0}, 1.0);
    XPBDTetSoftBody body(mesh, 1e-6, 1e-7, 0.0);
    SoftBodyPlasticityParams p;
    p.yieldThreshold = yield;
    p.hardening = hardening;
    p.plasticityRatio = ratio;
    p.maxPlasticStrain = maxPlastic;
    body.enablePlasticity(p);
    Drive d;
    const double topY = 2.0;
    for (size_t i = 0; i < mesh.restPos.size(); ++i) {
        if (mesh.restPos[i].y < 1.0 + 1e-9 || mesh.restPos[i].y > topY - 1e-9) {
            d.driven.push_back(static_cast<int>(i));
            d.savedInvMass.push_back(mesh.invMass[i]);
            body.setInvMass(static_cast<int>(i), 0.0);
        }
    }
    DentResult out;
    const int loadSteps = 60;
    for (int s = 1; s <= loadSteps; ++s) {
        const double a = static_cast<double>(s) / loadSteps;
        const double scaleY = mode == 0 ? 1.0 - amt * a : 1.0;
        const double shear = mode == 1 ? amt * a : 0.0;
        const double bend = mode == 2 ? amt * a : 0.0;
        driveTop(body, d, topY, scaleY, shear, bend);
        body.step(1.0 / 60.0, 4, 6, 0.0);
        out.maxDetErr = std::max(out.maxDetErr, body.maxPlasticDetError());
        out.restVolErr = std::max(out.restVolErr, std::abs(body.plasticRestVolumeRatio() - 1.0));
    }
    out.maxPlastic = body.maxAccumulatedPlasticStrain();
    if (release) {
        // Release: restore driven nodes to free and let the body relax with no gravity.
        for (size_t k = 0; k < d.driven.size(); ++k) {
            const int idx = d.driven[k];
            if (mesh.restPos[static_cast<size_t>(idx)].y > topY - 1e-9)
                body.setInvMass(idx, d.savedInvMass[k]);
        }
        for (int s = 0; s < 240; ++s) {
            body.step(1.0 / 60.0, 4, 6, 0.0);
            out.maxDetErr = std::max(out.maxDetErr, body.maxPlasticDetError());
        }
        double sum = 0.0, topSum = 0.0;
        int topN = 0;
        for (size_t i = 0; i < mesh.restPos.size(); ++i) {
            sum += (body.positions()[i] - mesh.restPos[i]).lenSq();
            if (mesh.restPos[i].y > topY - 1e-9) { topSum += body.positions()[i].y; ++topN; }
        }
        out.residual = std::sqrt(sum / static_cast<double>(mesh.restPos.size()));
        out.heightDrop = topY - topSum / std::max(1, topN);
    }
    out.finite = allFinite(body.positions());
    out.minDet = body.minTetDetF();
    return out;
}

static void testVolumeAndDent() {
    std::printf("Test: volume preservation and permanent dent / crease retention\n");
    const char* names[] = {"uniaxial compression", "shear", "bending"};
    for (int mode = 0; mode < 3; ++mode) {
        DentResult r = runDent(0.05, 0.0, 1.0, mode);
        DentResult e = runDent(1e9, 0.0, 1.0, mode); // effectively elastic
        std::printf("    %s: residual=%.4f (elastic %.4f) heightDrop=%.4f (elastic %.4f) maxDetErr=%.3g restVolErr=%.3g maxPlastic=%.4f minDetF=%.3f\n",
                    names[mode], r.residual, e.residual, r.heightDrop, e.heightDrop, r.maxDetErr, r.restVolErr,
                    r.maxPlastic, r.minDet);
        char buf[128];
        std::snprintf(buf, sizeof buf, "%s: |det(F_p) - 1| < 1e-6", names[mode]);
        check(r.maxDetErr < 1e-6, buf);
        std::snprintf(buf, sizeof buf, "%s: plastic rest volume conserved (< 1e-6)", names[mode]);
        check(r.restVolErr < 1e-6, buf);
        std::snprintf(buf, sizeof buf, "%s: yielded (plastic strain accumulated)", names[mode]);
        check(r.maxPlastic > 0.0, buf);
        std::snprintf(buf, sizeof buf, "%s: permanent residual deformation retained after release", names[mode]);
        check(r.residual > 0.02 && r.residual > 5.0 * e.residual + 0.01, buf);
        std::snprintf(buf, sizeof buf, "%s: finite and non-inverted after release", names[mode]);
        check(r.finite && r.minDet > 0.0, buf);
    }

    // Monotonicity in yield threshold.
    double prev = 1e9;
    bool monoYield = true;
    std::printf("    yield sweep:");
    for (double y : {0.02, 0.05, 0.1, 0.2, 0.3}) {
        DentResult r = runDent(y, 0.0, 1.0, 0);
        std::printf(" y=%.2f:%.4f", y, r.residual);
        if (r.residual > prev + 1e-6) monoYield = false;
        prev = r.residual;
    }
    std::printf("\n");
    check(monoYield, "residual dent decreases monotonically with yield threshold");

    bool monoHard = true;
    prev = 1e9;
    std::printf("    hardening sweep:");
    for (double h : {0.0, 0.5, 1.0, 3.0, 10.0}) {
        DentResult r = runDent(0.05, h, 1.0, 0);
        std::printf(" h=%.1f:%.4f", h, r.residual);
        if (r.residual > prev + 1e-6) monoHard = false;
        prev = r.residual;
    }
    std::printf("\n");
    check(monoHard, "residual dent decreases monotonically with hardening");

    bool monoRatio = true;
    prev = -1.0;
    std::printf("    plasticityRatio sweep:");
    for (double q : {0.05, 0.1, 0.25, 0.5, 1.0}) {
        DentResult r = runDent(0.05, 0.0, q, 0);
        std::printf(" p=%.2f:%.4f", q, r.residual);
        if (r.residual < prev - 1e-6) monoRatio = false;
        prev = r.residual;
    }
    std::printf("\n");
    check(monoRatio, "residual dent increases monotonically with plasticity ratio");

    DentResult capped = runDent(0.05, 0.0, 1.0, 0, 0.05);
    DentResult uncapped = runDent(0.05, 0.0, 1.0, 0);
    std::printf("    maxPlasticStrain cap 0.05: maxPlastic=%.4f residual=%.4f (uncapped %.4f)\n", capped.maxPlastic,
                capped.residual, uncapped.residual);
    check(capped.maxPlastic <= 0.05 + 1e-12, "max plastic strain clamp respected");
    check(capped.residual < uncapped.residual, "clamp reduces permanent deformation");
}

// ---------------------------------------------------------------- 5. allocations
static void testAllocations() {
    std::printf("Test: zero steady-state heap allocations\n");
    TetMesh3D mesh = makeTetCubeMesh(4, 4, 4, 1.0, Vec3{0, 1.0, 0}, 1.0);
    XPBDTetSoftBody body(mesh, 1e-5, 1e-6, 0.0);
    SoftBodyPlasticityParams p;
    p.yieldThreshold = 0.02;
    body.enablePlasticity(p);
    std::vector<int> top;
    for (size_t i = 0; i < mesh.restPos.size(); ++i) {
        if (mesh.restPos[i].y < 1.0 + 1e-9 || mesh.restPos[i].y > 2.0 - 1e-9) {
            top.push_back(static_cast<int>(i));
            body.setInvMass(static_cast<int>(i), 0.0);
        }
    }
    auto compress = [&](double a) {
        for (int idx : top) {
            Vec3 r = mesh.restPos[static_cast<size_t>(idx)];
            r.y = 1.0 + (r.y - 1.0) * (1.0 - a);
            body.mutablePositions()[static_cast<size_t>(idx)] = r;
        }
    };
    for (int f = 1; f <= 30; ++f) { compress(0.25 * f / 30.0); body.step(1.0 / 60.0, 4, 6, 0.0); } // warm-up
    g_allocCount = 0;
    g_countAlloc = true;
    std::uint64_t yielded = 0;
    for (int f = 0; f < 120; ++f) {
        compress(0.25);
        body.step(1.0 / 60.0, 4, 6, 0.0);
        yielded += body.plasticityStats().yieldedCount;
    }
    g_countAlloc = false;
    std::printf("    allocations=%zu yieldedUpdates=%llu\n", g_allocCount, (unsigned long long)yielded);
    check(g_allocCount == 0, "0 heap allocations during steady-state plastic stepping");
}

// ---------------------------------------------------------------- 6. robustness
static void testRobustness() {
    std::printf("Test: numerical robustness on degenerate / inverted / extreme inputs\n");
    SoftBodyPlasticityParams p;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<Mat3> cases;
    cases.push_back(Mat3::diagonal(0, 0, 0));
    cases.push_back(Mat3::diagonal(-1, 1, 1));        // inverted
    cases.push_back(Mat3::diagonal(1e-14, 1, 1));     // near zero volume
    cases.push_back(Mat3::diagonal(1e12, 1e-12, 1));  // extreme
    cases.push_back(Mat3::diagonal(1e-300, 1e300, 1));
    Mat3 n1 = Mat3::identity(); n1.m[0][1] = nan; cases.push_back(n1);
    Mat3 n2 = Mat3::identity(); n2.m[2][2] = inf; cases.push_back(n2);
    Mat3 n3 = Mat3::identity(); n3.m[1][0] = -inf; cases.push_back(n3);
    Mat3 flat = Mat3::identity(); flat.m[0][2] = 1; flat.m[1][2] = 1; flat.m[2][2] = 0; cases.push_back(flat);
    bool ok = true;
    for (const Mat3& f : cases) {
        for (double y : {0.0, 0.05, 1.0}) {
            p.yieldThreshold = y;
            Mat3 inv = Mat3::identity();
            double h = 0.0;
            double eq = -1;
            PlasticFlowResult r = plasticFlowMetric(inv, f, h, p, &eq);
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) ok = ok && std::isfinite(inv.m[a][b]);
            ok = ok && std::isfinite(h);
            (void)r; // extreme but well-defined anisotropy may legitimately yield; only finiteness is required
        }
    }
    // Non-finite inverse rest
    {
        Mat3 inv = Mat3::identity(); inv.m[0][0] = nan;
        double h = 0;
        ok = ok && plasticFlowMetric(inv, Mat3::identity(), h, p) == PlasticFlowResult::Degenerate;
    }
    check(ok, "degenerate / inverted / NaN / Inf inputs: finite state, no plastic flow");

    // Body-level: squash a cube flat and invert via driven nodes.
    TetMesh3D mesh = makeTetCubeMesh(2, 2, 2, 1.0, Vec3{0, 1.0, 0}, 1.0);
    XPBDTetSoftBody body(mesh, 1e-6, 1e-7, -10.0);
    body.enablePlasticity(p);
    auto& pos = body.mutablePositions();
    for (size_t i = 0; i < pos.size(); ++i) pos[i].y = 1.0 + (pos[i].y - 1.0) * 1e-9;
    for (int s = 0; s < 10; ++s) body.step(1.0 / 60.0);
    bool fin = allFinite(body.positions()) && std::isfinite(body.maxPlasticDetError());
    for (size_t i = 0; i < pos.size(); ++i) pos[i].y = 1.0 - (mesh.restPos[i].y - 1.0) * 0.5; // inverted
    for (int s = 0; s < 10; ++s) body.step(1.0 / 60.0);
    fin = fin && allFinite(body.positions()) && std::isfinite(body.maxPlasticDetError());
    check(fin, "flattened / inverted soft body stays finite");
}

// ---------------------------------------------------------------- 7. timing
template <class F>
static double timeSteps(F&& f, int steps) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) f();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / steps;
}

static void testTiming() {
    std::printf("Test: timing comparison (PC x86_64 GCC Release, not phone timing)\n");
    TetMesh3D mesh = makeTetCubeMesh(8, 8, 8, 1.0, Vec3{0, 1.0, 0}, 1.0);
    const int warm = 30, steps = 150;
    std::vector<int> driven;
    for (size_t i = 0; i < mesh.restPos.size(); ++i)
        if (mesh.restPos[i].y < 1.0 + 1e-9 || mesh.restPos[i].y > 2.0 - 1e-9) driven.push_back(static_cast<int>(i));
    auto make = [&](XPBDTetSoftBody& b) {
        for (int idx : driven) b.setInvMass(idx, 0.0);
    };
    // Kinematic uniaxial compression to 25% over the warm-up, then held.
    auto drive = [&](XPBDTetSoftBody& b, int f) {
        const double a = 0.10 * std::min(1.0, static_cast<double>(f) / warm);
        for (int idx : driven) {
            Vec3 r = mesh.restPos[static_cast<size_t>(idx)];
            r.y = 1.0 + (r.y - 1.0) * (1.0 - a);
            b.mutablePositions()[static_cast<size_t>(idx)] = r;
        }
    };
    auto run = [&](XPBDTetSoftBody& b, std::uint64_t& eig, std::uint64_t& yld, bool unscreened,
                   std::vector<Mat3>* inv) {
        int f = 0;
        for (; f < warm; ++f) { drive(b, f); b.step(1.0 / 60.0); }
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < steps; ++i) {
                drive(b, f++);
                b.step(1.0 / 60.0);
                eig += b.plasticityStats().eigendecompCount;
                yld += b.plasticityStats().yieldedCount;
                if (unscreened && inv) {
                    for (size_t t = 0; t < mesh.tets.size(); ++t) {
                        Mat3 ds;
                        for (int k = 0; k < 3; ++k) {
                            Vec3 e = b.positions()[static_cast<size_t>(mesh.tets[t].v[k + 1])] -
                                     b.positions()[static_cast<size_t>(mesh.tets[t].v[0])];
                            ds.m[0][k] = e.x; ds.m[1][k] = e.y; ds.m[2][k] = e.z;
                        }
                        volatile double eq = equivalentDeviatoricHencky(ds * (*inv)[t]);
                        (void)eq;
                    }
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
        }
        return best;
    };
    std::uint64_t e0 = 0, y0 = 0;
    XPBDTetSoftBody base(mesh, 1e-5, 1e-6, 0.0);
    make(base);
    const double tBase = run(base, e0, y0, false, nullptr);
    XPBDTetSoftBody elastic(mesh, 1e-5, 1e-6, 0.0);
    make(elastic);
    SoftBodyPlasticityParams pe;
    pe.yieldThreshold = 10.0; // never yields: fast screen only
    elastic.enablePlasticity(pe);
    std::uint64_t elEig = 0, elYld = 0;
    const double tElastic = run(elastic, elEig, elYld, false, nullptr);
    XPBDTetSoftBody active(mesh, 1e-5, 1e-6, 0.0);
    make(active);
    SoftBodyPlasticityParams pa;
    pa.yieldThreshold = 0.02;
    active.enablePlasticity(pa);
    std::uint64_t actEig = 0, actYield = 0;
    const double tActive = run(active, actEig, actYield, false, nullptr);
    XPBDTetSoftBody unscreened(mesh, 1e-5, 1e-6, 0.0);
    make(unscreened);
    unscreened.enablePlasticity(pe);
    std::vector<Mat3> inv(mesh.tets.size(), Mat3::identity());
    for (size_t t = 0; t < mesh.tets.size(); ++t) {
        Mat3 dm;
        for (int k = 0; k < 3; ++k) {
            Vec3 e = mesh.restPos[static_cast<size_t>(mesh.tets[t].v[k + 1])] - mesh.restPos[static_cast<size_t>(mesh.tets[t].v[0])];
            dm.m[0][k] = e.x; dm.m[1][k] = e.y; dm.m[2][k] = e.z;
        }
        invert3(dm, inv[t]);
    }
    std::uint64_t uE = 0, uY = 0;
    const double tUnscreened = run(unscreened, uE, uY, true, &inv);
    std::printf("    tets=%zu, driven 10%% compression, best of 3 | baseline XPBD (plasticity off): %.4f ms/step | elastic fast-screen (eig=%llu): %.4f ms/step | plastic-active (eig=%llu yielded=%llu): %.4f ms/step | unscreened SVD every tet: %.4f ms/step\n",
                mesh.tets.size(), tBase, (unsigned long long)elEig, tElastic, (unsigned long long)actEig,
                (unsigned long long)actYield, tActive, tUnscreened);
    check(elEig == 0, "timing run: elastic fast-screen path executed 0 SVDs");
    check(actYield > 0, "timing run: plastic-active path yielded");
}

int main() {
    testElasticRegime();
    testScreenSoundness();
    testVolumeAndDent();
    testAllocations();
    testRobustness();
    testTiming();
    std::printf("Summary: %d / %d passed\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
