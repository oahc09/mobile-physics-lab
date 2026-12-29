// S8: Water-filled closed Neo-Hookean + TFT membrane, progressive rupture & PB-MPM handoff tests.
#include "mphys/water_balloon.hpp"
#include "mphys/pbmpm2d.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/test_framework.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

namespace {
std::atomic<bool> gTrack{false};
std::atomic<long long> gAllocs{0};
} // namespace

#if !defined(__SANITIZE_ADDRESS__)
namespace {
void noteAlloc() {
    if (gTrack.load(std::memory_order_relaxed)) {
        gAllocs.fetch_add(1, std::memory_order_relaxed);
    }
}
void* countedAlloc(std::size_t n) {
    noteAlloc();
    return std::malloc(n ? n : 1);
}
void (*volatile gFree)(void*) = &std::free;
} // namespace
void* operator new(std::size_t n) {
    void* p = countedAlloc(n);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return countedAlloc(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    noteAlloc();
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

float openSpace(const BalloonVec3&, void*) {
    return std::numeric_limits<float>::infinity();
}

float floorSdf(const BalloonVec3& p, void*) {
    return p.y;
}

BalloonStep weightlessStep() {
    BalloonStep s;
    s.gravity = {0.0f, 0.0f, 0.0f};
    return s;
}

double totalMass(const WaterBalloon& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < b.vertexCount(); ++i) {
        m += static_cast<double>(b.vertexMass(i));
    }
    return m;
}

struct Momenta {
    double lin[3] = {0.0, 0.0, 0.0};
    double ang[3] = {0.0, 0.0, 0.0};
};

Momenta computeMomenta(const WaterBalloon& b) {
    Momenta res;
    for (std::size_t i = 0; i < b.vertexCount(); ++i) {
        const BalloonVec3 r = b.position(i);
        const BalloonVec3 v = b.velocity(i);
        const double m = static_cast<double>(b.vertexMass(i));
        const double px = static_cast<double>(v.x) * m;
        const double py = static_cast<double>(v.y) * m;
        const double pz = static_cast<double>(v.z) * m;
        res.lin[0] += px;
        res.lin[1] += py;
        res.lin[2] += pz;
        const double rx = static_cast<double>(r.x);
        const double ry = static_cast<double>(r.y);
        const double rz = static_cast<double>(r.z);
        res.ang[0] += ry * pz - rz * py;
        res.ang[1] += rz * px - rx * pz;
        res.ang[2] += rx * py - ry * px;
    }
    return res;
}

double norm3(const double v[3]) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

double diffNorm3(const double a[3], const double b[3]) {
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// P = 2 * mu * (h0 / r0) * (lambda^-1 - lambda^-7)
double neoHookeanPressureTheory(const BalloonMembrane& skin, double stretch) {
    return 2.0 * static_cast<double>(skin.shearModulus) *
           static_cast<double>(skin.thickness) / static_cast<double>(skin.radius) *
           (std::pow(stretch, -1) - std::pow(stretch, -7));
}

double pressureRatio(std::uint32_t subdivisions, float stretch) {
    BalloonMembrane skin = BalloonMembrane::naturalRubber();
    skin.damping = 0.0f;
    WaterBalloon b;
    b.init(skin, subdivisions, {0.0f, 0.0f, 0.0f}, stretch);
    BalloonStep step = weightlessStep();
    step.dt = 5e-4f;
    b.stepWith(step, &openSpace);
    return static_cast<double>(b.pressure()) / neoHookeanPressureTheory(skin, static_cast<double>(stretch));
}

std::uint64_t burstOnFloorHash(WorkerPool* pool) {
    BalloonMembrane skin = BalloonMembrane::naturalRubber();
    skin.breakStretch = 2.01f;
    skin.damping = 0.0f;
    WaterBalloon b;
    b.init(skin, 4, {0.0f, 0.0502f, 0.0f}, 2.0f);
    for (std::size_t i = 0; i < b.vertexCount(); ++i) {
        b.setVelocity(i, {0.0f, -2.0f, 0.0f});
    }
    BalloonStep step;
    step.dt = 1e-3f;
    for (int f = 0; f < 3; ++f) {
        const BalloonError err = b.stepWith(step, &floorSdf, nullptr, pool);
        if (err != BalloonError::Ok) return 0;
    }
    if (!b.isRuptured()) return 0;
    return b.stateHash();
}

} // namespace

int main() {
    TestSuite suite("S8 WaterBalloon");

    // 1. Neo-Hookean equilibrium pressure & mesh convergence
    {
        const float stretches[6] = {1.1f, 1.25f, 1.383f, 1.6f, 2.0f, 3.0f};
        double measured[6] = {};
        double maxRelErr = 0.0;
        for (int i = 0; i < 6; ++i) {
            const double r = pressureRatio(4, stretches[i]);
            maxRelErr = std::max(maxRelErr, std::fabs(r - 1.0));
            measured[i] = r * neoHookeanPressureTheory(BalloonMembrane::naturalRubber(), stretches[i]);
        }
        const bool peakOk = (measured[2] > measured[1]) && (measured[2] > measured[3]);
        const double e2 = std::fabs(pressureRatio(2, 2.0f) - 1.0);
        const double e3 = std::fabs(pressureRatio(3, 2.0f) - 1.0);
        const double e4 = std::fabs(pressureRatio(4, 2.0f) - 1.0);
        const bool convOk = (e2 > 2.0 * e3) && (e3 > 2.0 * e4);
        suite.check("neo_hookean_pressure_curve_and_peak",
                    maxRelErr < 0.03 && peakOk && convOk,
                    "maxRelErr=" + fmtDouble(maxRelErr, 4) +
                    " e2/e3/e4=" + fmtDouble(e2, 4) + "/" + fmtDouble(e3, 4) + "/" + fmtDouble(e4, 4));
    }

    // 2. Volume conservation through drop, squash, and rebound
    {
        WaterBalloon b;
        b.init(BalloonMembrane::naturalRubber(), 1, {0.0f, 0.3f, 0.0f}, 2.0f);
        float leastHeight = std::numeric_limits<float>::infinity();
        float highestAfter = 0.0f;
        float maxVolErr = 0.0f;
        bool touched = false;
        bool aboveFloor = true;
        for (int f = 0; f < 60; ++f) {
            const BalloonError err = b.stepWith(BalloonStep{}, &floorSdf);
            if (err != BalloonError::Ok) { aboveFloor = false; break; }
            const float volErr = std::fabs(b.volume() / b.waterVolume() - 1.0f);
            maxVolErr = std::max(maxVolErr, volErr);
            float low = std::numeric_limits<float>::infinity();
            float high = -std::numeric_limits<float>::infinity();
            for (std::size_t i = 0; i < b.vertexCount(); ++i) {
                const float y = b.position(i).y;
                low = std::min(low, y);
                high = std::max(high, y);
            }
            touched = touched || (b.contactForce().y > 0.0f);
            if (touched) {
                leastHeight = std::min(leastHeight, high - low);
                highestAfter = std::max(highestAfter, low);
            }
            if (!(low > 0.0f)) aboveFloor = false;
        }
        suite.check("drop_squash_rebound_volume_conservation",
                    maxVolErr < 0.005f && leastHeight < 0.08f && highestAfter > 0.01f && aboveFloor,
                    "maxVolErr=" + fmtDouble(maxVolErr, 5) +
                    " squashH=" + fmtDouble(leastHeight, 4) +
                    " reboundLow=" + fmtDouble(highestAfter, 4));
    }

    // 3. Resting balloon weight & hydrostatic droop
    {
        BalloonMembrane skin = BalloonMembrane::naturalRubber();
        skin.damping = 3e-2f;
        WaterBalloon b;
        b.init(skin, 1, {0.0f, 0.0505f, 0.0f}, 2.0f);
        for (int f = 0; f < 30; ++f) {
            b.stepWith(BalloonStep{}, &floorSdf);
        }
        const double weight = totalMass(b) * 9.81;
        double avgForce = 0.0;
        for (int f = 0; f < 5; ++f) {
            b.stepWith(BalloonStep{}, &floorSdf);
            avgForce += static_cast<double>(b.contactForce().y) / 5.0;
        }
        float maxSpeed = 0.0f;
        float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
        for (std::size_t i = 0; i < b.vertexCount(); ++i) {
            maxSpeed = std::max(maxSpeed, b.velocity(i).length());
            const BalloonVec3 p = b.position(i);
            minX = std::min(minX, p.x); maxX = std::max(maxX, p.x);
            minY = std::min(minY, p.y); maxY = std::max(maxY, p.y);
        }
        const float widthX = maxX - minX;
        const float heightY = maxY - minY;
        const double relWeightErr = std::fabs(avgForce / weight - 1.0);
        suite.check("resting_weight_and_hydrostatic_droop",
                    relWeightErr < 0.03 && maxSpeed < 0.02f && widthX > heightY,
                    "force/weight=" + fmtDouble(avgForce / weight, 4) +
                    " maxSpeed=" + fmtDouble(maxSpeed, 4) +
                    " W/H=" + fmtDouble(widthX / heightY, 3));
    }

    // 4. Coulomb friction slows sliding balloon
    {
        auto speedAfter = [](float friction) {
            BalloonMembrane skin = BalloonMembrane::naturalRubber();
            skin.friction = friction;
            WaterBalloon b;
            b.init(skin, 1, {0.0f, 0.0505f, 0.0f}, 2.0f);
            for (std::size_t i = 0; i < b.vertexCount(); ++i) {
                b.setVelocity(i, {0.3f, 0.0f, 0.0f});
            }
            for (int f = 0; f < 6; ++f) {
                b.stepWith(BalloonStep{}, &floorSdf);
            }
            return computeMomenta(b).lin[0] / totalMass(b);
        };
        const double v0 = speedAfter(0.0f);
        const double vF = speedAfter(0.6f);
        suite.check("coulomb_friction_stops_sliding",
                    std::fabs(v0 - 0.3) < 0.01 && vF < 0.2,
                    "v(mu=0)=" + fmtDouble(v0, 4) + " v(mu=0.6)=" + fmtDouble(vF, 4));
    }

    // 5. Linear and angular momentum conservation in vacuum
    {
        WaterBalloon b;
        b.init(BalloonMembrane::naturalRubber(), 2, {0.0f, 0.0f, 0.0f}, 2.0f);
        for (std::size_t i = 0; i < b.vertexCount(); ++i) {
            const BalloonVec3 r = b.position(i);
            const BalloonVec3 v =
                BalloonVec3{0.3f, 1.0f, 0.2f}.cross(r) * 6.0f +
                BalloonVec3{r.x, -r.y, 0.0f} * 8.0f +
                BalloonVec3{0.4f, 0.1f, -0.2f};
            b.setVelocity(i, v);
        }
        const Momenta m0 = computeMomenta(b);
        float widest = 0.0f;
        for (int f = 0; f < 30; ++f) {
            b.stepWith(weightlessStep(), &openSpace);
            BalloonVec3 c{0.0f, 0.0f, 0.0f};
            for (std::size_t i = 0; i < b.vertexCount(); ++i) c += b.position(i);
            c /= static_cast<float>(b.vertexCount());
            for (std::size_t i = 0; i < b.vertexCount(); ++i) {
                widest = std::max(widest, (b.position(i) - c).length());
            }
        }
        const Momenta m1 = computeMomenta(b);
        const double linErr = diffNorm3(m1.lin, m0.lin) / norm3(m0.lin);
        const double angErr = diffNorm3(m1.ang, m0.ang) / norm3(m0.ang);
        suite.check("vacuum_linear_and_angular_momentum_conservation",
                    widest > 0.052f && linErr < 1e-5 && angErr < 0.01,
                    "widest=" + fmtDouble(widest, 4) +
                    " linErr=" + fmtDouble(linErr, 7) +
                    " angErr=" + fmtDouble(angErr, 5));
    }

    // 6. Break stretch threshold
    {
        BalloonMembrane skin = BalloonMembrane::naturalRubber();
        skin.breakStretch = 3.0f;
        bool ok = true;
        for (std::uint32_t level : {1u, 2u, 3u}) {
            WaterBalloon b1;
            b1.init(skin, level, {0.0f, 0.0f, 0.0f}, 3.0f * 0.99f);
            b1.stepWith(weightlessStep(), &openSpace);
            b1.stepWith(weightlessStep(), &openSpace);
            if (b1.isRuptured()) ok = false;

            WaterBalloon b2;
            b2.init(skin, level, {0.0f, 0.0f, 0.0f}, 3.0f * 1.01f);
            BalloonStep s = weightlessStep();
            s.dt = 1e-5f;
            b2.stepWith(s, &openSpace);
            if (!b2.isRuptured() || b2.pressure() != 0.0f) ok = false;
        }
        suite.check("break_stretch_threshold", ok);
    }

    // 7. Progressive 4-way rupture from most stretched vertex + snap-back stability
    {
        BalloonMembrane skin = BalloonMembrane::naturalRubber();
        skin.breakStretch = 3.0f;
        WaterBalloon b;
        b.init(skin, 3, {0.0f, 0.0f, 0.0f}, 2.5f);
        const std::size_t pulled = 100;
        const BalloonVec3 start = b.position(pulled);
        b.pin(pulled);
        b.setPosition(pulled, start * 1.3f);
        const std::size_t before = b.vertexCount();
        BalloonStep s = weightlessStep();
        s.dt = 2e-4f;
        s.crackSpeed = 20.0f;
        BalloonError err = b.stepWith(s, &openSpace);
        bool ok = (err == BalloonError::Ok) && b.isRuptured();
        for (int f = 0; f < 9; ++f) {
            err = b.stepWith(s, &openSpace);
            if (err != BalloonError::Ok) ok = false;
        }
        const std::size_t early = b.vertexCount();
        ok = ok && (early > before);
        const float reach = 20.0f * 2e-3f + 0.02f;
        for (std::size_t i = before; i < early; ++i) {
            if ((b.position(i) - start).length() >= reach) ok = false;
        }
        for (int f = 0; f < 25; ++f) {
            err = b.stepWith(s, &openSpace);
            if (err != BalloonError::Ok) ok = false;
        }
        const std::size_t finalVerts = b.vertexCount();
        ok = ok && (finalVerts > early);
        for (std::size_t i = 0; i < finalVerts; ++i) {
            if (!b.position(i).isFinite() || !b.velocity(i).isFinite()) ok = false;
        }
        suite.check("progressive_4way_rupture_and_snapback_stability",
                    ok,
                    "verts " + std::to_string(before) + " -> " + std::to_string(early) +
                    " -> " + std::to_string(finalVerts));
    }

    // 8. Released water volume & linear momentum conservation
    {
        BalloonMembrane skin = BalloonMembrane::naturalRubber();
        skin.breakStretch = 2.6f;
        WaterBalloon b;
        b.init(skin, 2, {0.0f, 0.0f, 0.0f}, 2.5f);
        for (std::size_t i = 0; i < b.vertexCount(); ++i) {
            const BalloonVec3 r = b.position(i);
            const BalloonVec3 v =
                BalloonVec3{0.5f, 1.0f, 0.0f} +
                BalloonVec3{0.0f, 1.0f, 0.0f}.cross(r) * 4.0f +
                BalloonVec3{r.x, -r.y, 0.0f} * 12.0f;
            b.setVelocity(i, v);
        }
        const Momenta before = computeMomenta(b);
        const double filledMass = totalMass(b);
        BalloonStep s = weightlessStep();
        s.dt = 1e-3f;
        for (int f = 0; f < 20; ++f) {
            b.stepWith(s, &openSpace);
            if (b.isRuptured()) break;
        }
        std::vector<WaterPoint> pts;
        const BalloonError werr = b.waterPoints(0.008f, pts);
        double volSum = 0.0;
        double waterMom[3] = {0.0, 0.0, 0.0};
        for (const auto& p : pts) {
            volSum += static_cast<double>(p.volume);
            const double pm = static_cast<double>(p.volume) * 1000.0;
            waterMom[0] += static_cast<double>(p.velocity.x) * pm;
            waterMom[1] += static_cast<double>(p.velocity.y) * pm;
            waterMom[2] += static_cast<double>(p.velocity.z) * pm;
        }
        const Momenta afterSkin = computeMomenta(b);
        const double totalAfter[3] = {
            afterSkin.lin[0] + waterMom[0],
            afterSkin.lin[1] + waterMom[1],
            afterSkin.lin[2] + waterMom[2],
        };
        const double volErr = std::fabs(volSum / static_cast<double>(b.waterVolume()) - 1.0);
        const double massErr = std::fabs((totalMass(b) + volSum * 1000.0) / filledMass - 1.0);
        const double momErr = diffNorm3(totalAfter, before.lin) / norm3(before.lin);

        b.stepWith(weightlessStep(), &openSpace);
        std::vector<WaterPoint> ptsLater;
        b.waterPoints(0.008f, ptsLater);
        const bool snapshotFrozen = (ptsLater == pts);

        suite.check("released_water_volume_and_momentum_conservation",
                    b.isRuptured() && werr == BalloonError::Ok &&
                    volErr < 1e-4 && massErr < 1e-4 && momErr < 1e-4 && snapshotFrozen,
                    "pts=" + std::to_string(pts.size()) +
                    " volErr=" + fmtDouble(volErr, 6) +
                    " momErr=" + fmtDouble(momErr, 6));
    }

    // 9. Water points inside mesh and rigid-motion velocity accuracy
    {
        WaterBalloon b;
        const BalloonVec3 centre{0.0f, 0.2f, 0.0f};
        b.init(BalloonMembrane::naturalRubber(), 3, centre, 2.0f);
        const BalloonVec3 turn{1.0f, 2.0f, 3.0f};
        const BalloonVec3 drift{0.3f, -0.2f, 0.1f};
        for (std::size_t i = 0; i < b.vertexCount(); ++i) {
            const BalloonVec3 r = b.position(i) - centre;
            b.setVelocity(i, drift + turn.cross(r));
        }
        std::vector<WaterPoint> pts;
        const BalloonError werr = b.waterPoints(0.006f, pts);
        float maxRad = 0.0f;
        float maxVelErr = 0.0f;
        for (const auto& p : pts) {
            const BalloonVec3 r = p.position - centre;
            maxRad = std::max(maxRad, r.length());
            const BalloonVec3 expected = drift + turn.cross(r);
            maxVelErr = std::max(maxVelErr, (p.velocity - expected).length());
        }
        suite.check("water_points_containment_and_rigid_velocity",
                    werr == BalloonError::Ok &&
                    pts.size() >= 2250 && pts.size() <= 2500 &&
                    maxRad <= 0.05001f && maxVelErr < 2e-3f,
                    "pts=" + std::to_string(pts.size()) +
                    " maxRad=" + fmtDouble(maxRad, 5) +
                    " maxVelErr=" + fmtDouble(maxVelErr, 5));
    }

    // 10. PB-MPM 2D (M1) direct water handoff & post-handoff stability
    {
        BalloonMembrane skin = BalloonMembrane::naturalRubber();
        skin.breakStretch = 2.01f;
        WaterBalloon b;
        b.init(skin, 2, {0.0f, 0.06f, 0.0f}, 2.0f);
        for (std::size_t i = 0; i < b.vertexCount(); ++i) {
            b.setVelocity(i, {0.4f, -2.5f, 0.0f});
        }
        BalloonStep s;
        s.dt = 1e-3f;
        for (int f = 0; f < 10 && !b.isRuptured(); ++f) {
            b.stepWith(s, &floorSdf);
        }
        std::vector<WaterPoint> pts;
        const BalloonError werr = b.waterPoints(0.008f, pts);

        PbMpm2D mpm;
        PbMpm2DParams mp;
        mp.gridX = 64;
        mp.gridY = 64;
        mp.maxParticles = 4096;
        mp.iterations = 3;
        mpm.initialize(mp);

        PbMpm2DHandoffConfig hcfg;
        hcfg.originX = 0.0f;
        hcfg.originY = 0.0f;
        hcfg.gridOffsetX = 32.0f;
        hcfg.gridOffsetY = 6.0f;
        hcfg.cellsPerMeter = 160.0f;
        hcfg.subDt = 1.0f / 60.0f;
        hcfg.zSliceHalfWidth = 0.015f;

        gAllocs.store(0);
        gTrack.store(true);
        const PbMpm2DHandoffResult hres = handoffToPbMpm2D(pts, mpm, hcfg);
        gTrack.store(false);
        const long long handoffAllocs = gAllocs.load();

        for (int f = 0; f < 30; ++f) {
            mpm.step(1.0f / 60.0f);
        }
        const PbMpm2DStats st = mpm.stats(1.0f / 60.0f);
        suite.check("pbmpm2d_handoff_and_fluid_stability",
                    b.isRuptured() && werr == BalloonError::Ok &&
                    hres.injectedCount > 50 && handoffAllocs == 0 &&
                    st.finiteFailures == 0 && st.escaped == 0 &&
                    std::isfinite(st.kineticEnergy) && st.maxSpeed < 500.0f,
                    "injected=" + std::to_string(hres.injectedCount) +
                    " handoffAllocs=" + std::to_string(handoffAllocs) +
                    " meanVy=" + fmtDouble(hres.meanVelY, 3) +
                    " mpmMaxSpd=" + fmtDouble(st.maxSpeed, 2));
    }

    // 11. Bit-exact determinism across serial / 1T / 4T WorkerPool (5120 triangles)
    {
        const std::uint64_t hSerial = burstOnFloorHash(nullptr);
        WorkerPoolConfig c1; c1.threads = 1;
        WorkerPool p1(c1);
        const std::uint64_t h1 = burstOnFloorHash(&p1);
        WorkerPoolConfig c4; c4.threads = 4;
        WorkerPool p4(c4);
        const std::uint64_t h4 = burstOnFloorHash(&p4);
        suite.check("bit_exact_determinism_1t_4t",
                    hSerial != 0 && h1 == hSerial && h4 == hSerial,
                    "hash=0x" + [&]() {
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "%016llx",
                                      static_cast<unsigned long long>(hSerial));
                        return std::string(buf);
                    }());
    }

    // 12. Pinned vertex holds and releases
    {
        WaterBalloon b;
        b.init(BalloonMembrane::naturalRubber(), 1, {0.0f, 0.0f, 0.0f}, 1.5f);
        std::size_t top = 0;
        for (std::size_t i = 1; i < b.vertexCount(); ++i) {
            if (b.position(i).y > b.position(top).y) top = i;
        }
        const BalloonVec3 held = b.position(top);
        b.pin(top);
        for (int f = 0; f < 3; ++f) b.stepWith(BalloonStep{}, &openSpace);
        const bool heldExact = (b.position(top) == held);
        b.unpin(top);
        b.stepWith(BalloonStep{}, &openSpace);
        const bool dropped = (b.position(top).y < held.y);
        suite.check("pinned_vertex_holds_and_releases", heldExact && dropped);
    }

    // 13. Invalid inputs & atomic rollback
    {
        const BalloonMembrane skin = BalloonMembrane::naturalRubber();
        WaterBalloon bad;
        bool ok = true;
        {
            BalloonMembrane m = skin; m.radius = 0.0f;
            ok = ok && (bad.init(m, 1, {0, 0, 0}, 2.0f) != BalloonError::Ok);
            m = skin; m.thickness = std::numeric_limits<float>::quiet_NaN();
            ok = ok && (bad.init(m, 1, {0, 0, 0}, 2.0f) != BalloonError::Ok);
            m = skin; m.damping = -1.0f;
            ok = ok && (bad.init(m, 1, {0, 0, 0}, 2.0f) != BalloonError::Ok);
            ok = ok && (bad.init(skin, 7, {0, 0, 0}, 2.0f) != BalloonError::Ok);
            ok = ok && (bad.init(skin, 1, {0, 0, 0}, 0.0f) != BalloonError::Ok);
        }

        WaterBalloon b;
        b.init(skin, 1, {0.0f, 0.03f, 0.0f}, 2.0f);
        const std::uint64_t h0 = b.stateHash();

        BalloonStep badStep;
        badStep.dt = -1.0f;
        ok = ok && (b.stepWith(badStep, &floorSdf) != BalloonError::Ok);
        badStep = BalloonStep{};
        badStep.substeps = 0;
        ok = ok && (b.stepWith(badStep, &floorSdf) != BalloonError::Ok);
        badStep = BalloonStep{};
        badStep.dt = 1e-23f; // contact force overflows f32
        ok = ok && (b.stepWith(badStep, &floorSdf) != BalloonError::Ok);

        auto nanSdf = [](const BalloonVec3&) {
            return std::numeric_limits<float>::quiet_NaN();
        };
        ok = ok && (b.stepWith(BalloonStep{}, nanSdf) != BalloonError::Ok);

        float low = 1e9f;
        for (std::size_t i = 0; i < b.vertexCount(); ++i) low = std::min(low, b.position(i).y);
        auto nanNormalSdf = [low](const BalloonVec3& p) {
            return (p.y < low - 3e-5f) ? std::numeric_limits<float>::quiet_NaN() : (p.y - low);
        };
        BalloonStep tiny = weightlessStep();
        tiny.dt = 1e-6f;
        ok = ok && (b.stepWith(tiny, nanNormalSdf) != BalloonError::Ok);

        const bool rolledBack = (b.stateHash() == h0) && (b.contactForce() == BalloonVec3{0, 0, 0});

        std::vector<WaterPoint> pts;
        ok = ok && (b.waterPoints(0.0f, pts) != BalloonError::Ok);
        ok = ok && (b.waterPoints(-1.0f, pts) != BalloonError::Ok);
        ok = ok && (b.waterPoints(10.0f, pts) != BalloonError::Ok);

        suite.check("invalid_inputs_and_atomic_rollback", ok && rolledBack);
    }

    // 14. Zero steady-state heap allocations (intact + rupture + crack propagation) & timing
    {
        BalloonMembrane skin = BalloonMembrane::naturalRubber();
        skin.breakStretch = 2.01f;
        WaterBalloon b;
        b.init(skin, 2, {0.0f, 0.052f, 0.0f}, 2.0f);
        for (std::size_t i = 0; i < b.vertexCount(); ++i) {
            b.setVelocity(i, {0.0f, -2.0f, 0.0f});
        }
        BalloonStep s;
        s.dt = 1e-3f;

        gAllocs.store(0);
        gTrack.store(true);
        const auto t0 = std::chrono::steady_clock::now();
        bool stepOk = true;
        for (int f = 0; f < 10; ++f) {
            if (b.stepWith(s, &floorSdf) != BalloonError::Ok) {
                stepOk = false;
                break;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        gTrack.store(false);
        const long long allocs = gAllocs.load();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        suite.check("zero_heap_allocs_through_impact_and_rupture",
                    stepOk && b.isRuptured() && allocs == 0,
                    "allocs=" + std::to_string(allocs) +
                    " verts=" + std::to_string(b.vertexCount()) +
                    " 10steps=" + fmtDouble(ms, 2) + "ms");
    }

    std::cout << "\nSummary: " << suite.passedCount() << "/" << suite.totalCount() << " passed\n";
    return suite.allPassed() ? 0 : 1;
}
