#include "../tools/alloc_counter.hpp"

#include "mphys/broadphase.hpp"
#include "mphys/frame_arena.hpp"
#include "mphys/mobile_perf.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/simd_neon.hpp"
#include "mphys/solvers.hpp"
#include "mphys/test_framework.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace mphys;

namespace {

bool close(float a, float b, float tol = 1e-5f) { return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol; }
std::string f(double v) { return fmtDouble(v, 6); }

void fillRigid(RigidBodySoA2D& b) {
    for (int i = 0; i < b.count; ++i) {
        b.x[i] = 0.3f * i; b.y[i] = 1.0f + 0.1f * (i % 5); b.th[i] = 0.07f * i;
        b.vx[i] = 0.5f - 0.02f * i; b.vy[i] = -0.3f; b.w[i] = 0.2f;
        b.hx[i] = 0.4f; b.hy[i] = 0.25f; b.invM[i] = 1.0f; b.invI[i] = 2.0f;
        b.active[i] = (i % 7 == 0) ? 0.0f : 1.0f;
    }
    rigidRefreshRotation(b, 0, b.count);
}

void testSoANeon(TestSuite& t) {
    const int n = 103;
    RigidBodySoA2D a, b;
    a.resize(n); b.resize(n);
    t.check("RigidBodySoA2D is 16-byte aligned and padded to 4 lanes",
            a.aligned16() && a.paddedCount == 104 && (reinterpret_cast<uintptr_t>(a.vx) & 15) == 0 &&
            a.bytes() == 17u * 104u * sizeof(float), "bytes=" + std::to_string(a.bytes()));
    fillRigid(a); fillRigid(b);
    for (int s = 0; s < 20; ++s) {
        rigidSymplecticEuler(a, 0, n, 0.0f, -9.81f, 0.99f, 0.98f, 1.0f / 60.0f, false);
        rigidSymplecticEuler(b, 0, n, 0.0f, -9.81f, 0.99f, 0.98f, 1.0f / 60.0f, true);
        rigidIntegrateVelocity(a, 3, n, 0.1f, -1.0f, 0.01f, false);
        rigidIntegrateVelocity(b, 3, n, 0.1f, -1.0f, 0.01f, true);
        rigidDampVelocity(a, 0, n, 0.995f, 0.99f, false);
        rigidDampVelocity(b, 0, n, 0.995f, 0.99f, true);
        rigidIntegratePosition(a, 0, n, 0.01f, false);
        rigidIntegratePosition(b, 0, n, 0.01f, true);
    }
    rigidRefreshRotation(a, 0, n); rigidRefreshRotation(b, 0, n);
    rigidBuildAABB(a, 0, n, 0.01f, false); rigidBuildAABB(b, 0, n, 0.01f, true);
    bool same = true, inactiveStill = true;
    for (int i = 0; i < n; ++i) {
        same = same && close(a.x[i], b.x[i]) && close(a.y[i], b.y[i]) && close(a.th[i], b.th[i]) &&
               close(a.vx[i], b.vx[i]) && close(a.w[i], b.w[i]) && close(a.minX[i], b.minX[i]) && close(a.maxY[i], b.maxY[i]);
        if (a.active[i] == 0.0f) inactiveStill = inactiveStill && a.x[i] == 0.3f * i;
    }
    t.check("rigid SoA kernels: NEON and scalar agree", same, kHasArmNeon ? "backend=ARM-NEON" : "backend=scalar-fallback");
    t.check("rigid SoA kernels leave inactive bodies untouched", inactiveStill);
    t.check("rigid SoA state stays finite", rigidSoAFinite(b));

    RigidBodySoA2D c; c.resize(1);
    c.hx[0] = 1.0f; c.hy[0] = 0.5f; c.th[0] = 1.5707963f; c.active[0] = 1.0f;
    rigidRefreshRotation(c, 0, 1); rigidBuildAABB(c, 0, 1, 0.0f, true);
    t.check("rotated box AABB matches analytic extents", close(c.maxX[0], 0.5f) && close(c.maxY[0], 1.0f));
    rigidSymplecticEuler(c, 0, 1, 0.0f, -10.0f, 1.0f, 1.0f, 0.1f, true);
    t.check("symplectic Euler matches v+=g*dt, x+=v*dt", close(c.vy[0], -1.0f) && close(c.y[0], -0.1f));
    c.x[0] = std::numeric_limits<float>::quiet_NaN();
    t.check("rigidSoAFinite detects NaN", !rigidSoAFinite(c));

    const int m = 61;
    ClothParticleSoA p, q;
    p.resize(m); q.resize(m);
    t.check("ClothParticleSoA is 16-byte aligned with a static dummy lane",
            p.aligned16() && p.paddedCount > m && p.invM[p.paddedCount - 1] == 0.0f);
    for (int i = 0; i < m; ++i) {
        for (auto* s : {&p, &q}) {
            s->px[i] = 0.05f * (i % 8); s->py[i] = 0.4f + 0.01f * i; s->pz[i] = 0.05f * (i / 8);
            s->vx[i] = 0.1f; s->invM[i] = (i < 8) ? 0.0f : 50.0f;
        }
    }
    std::vector<int32_t> I, J; std::vector<float> R, C;
    for (int i = 0; i + 1 < m; i += 2) { I.push_back(i); J.push_back(i + 1); R.push_back(0.04f); C.push_back(i % 4 ? 0.001f : 0.0f); }
    ClothConstraintSoA ca, cb;
    ca.build(I, J, R, C, p.paddedCount - 1); cb.build(I, J, R, C, q.paddedCount - 1);
    Capsule3Df cap{0.0f, 0.5f, 0.1f, 0.4f, 0.6f, 0.2f, 0.15f};
    for (int s = 0; s < 10; ++s) {
        clothDampVelocity(p, 0, m, 0.99f, false); clothDampVelocity(q, 0, m, 0.99f, true);
        clothPredict(p, 0, m, 0.5f, -9.81f, 0.2f, 0.01f, false); clothPredict(q, 0, m, 0.5f, -9.81f, 0.2f, 0.01f, true);
        ca.resetLambdas(); cb.resetLambdas();
        clothSolveDistance(p, ca, 0, ca.count, 1e4f, false); clothSolveDistance(q, cb, 0, cb.count, 1e4f, true);
        clothSolveCapsule(p, 0, m, cap, false); clothSolveCapsule(q, 0, m, cap, true);
        clothUpdateVelocity(p, 0, m, 0.01f, false); clothUpdateVelocity(q, 0, m, 0.01f, true);
    }
    bool csame = true;
    for (int i = 0; i < m; ++i)
        csame = csame && close(p.px[i], q.px[i], 1e-4f) && close(p.py[i], q.py[i], 1e-4f) && close(p.pz[i], q.pz[i], 1e-4f) && close(p.vy[i], q.vy[i], 1e-3f);
    t.check("cloth SoA kernels: NEON and scalar agree", csame && clothSoAFinite(q));

    ClothParticleSoA ax; ax.resize(5);
    Capsule3Df zc{0, 0, 0, 0, 0, 2, 0.5f};
    for (int i = 0; i < 5; ++i) { ax.pz[i] = 0.3f * i; ax.invM[i] = 1.0f; }
    clothSolveCapsule(ax, 0, 5, zc, true);
    bool pushed = true;
    for (int i = 0; i < 5; ++i) pushed = pushed && close(std::sqrt(ax.px[i] * ax.px[i] + ax.py[i] * ax.py[i]), 0.5f, 1e-4f);
    t.check("capsule kernel pushes on-axis particles out perpendicular to the axis", pushed);

    ClothParticleSoA dg; dg.resize(4);
    for (int i = 0; i < 4; ++i) dg.invM[i] = 1.0f;
    ClothConstraintSoA dc;
    dc.build({0, 2}, {1, 3}, {0.1f, 0.1f}, {0.0f, 0.0f}, dg.paddedCount - 1);
    clothSolveDistance(dg, dc, 0, dc.paddedCount, 1e4f, true);
    t.check("degenerate distance constraints stay finite", clothSoAFinite(dg));
    dg.vx[0] = std::numeric_limits<float>::infinity();
    t.check("clothSoAFinite detects Inf", !clothSoAFinite(dg));
}

void testScheduling(TestSuite& t) {
    CpuTopology big = classifyCpuTopology({300, 300, 300, 300, 800, 800, 800, 1024});
    t.check("big.LITTLE topology splits performance and efficiency cores",
            big.heterogeneous && big.performanceCores == 4 && big.efficiencyCores == 4 && big.performanceCpuIds[0] == 4);
    CpuTopology flat = classifyCpuTopology({1024, 1024, 1024});
    t.check("homogeneous topology treats every core as performance", !flat.heterogeneous && flat.performanceCores == 3);

    WorkerPoolConfig cfg; cfg.threads = 4; cfg.adaptive = false; cfg.minParallelItems = 32;
    WorkerPool pool(cfg);
    t.check("WorkerPool honours the configured thread count", pool.threadCount() == 4);
    std::vector<int> hits(10000, 0);
    for (int r = 0; r < 50; ++r) pool.parallelFor(10000, [&](int b, int e) { for (int i = b; i < e; ++i) ++hits[i]; });
    bool exact = true;
    for (int h : hits) exact = exact && h == 50;
    t.check("parallelFor visits every index exactly once", exact && pool.parallelDispatches() == 50);
    const long long before = pool.inlineDispatches();
    pool.parallelFor(8, [&](int b, int e) { for (int i = b; i < e; ++i) ++hits[i]; });
    t.check("small batches run inline", pool.inlineDispatches() == before + 1);
    std::atomic<int> nested{0};
    pool.parallelFor(64, [&](int b, int e) { for (int i = b; i < e; ++i) pool.parallelFor(40, [&](int c, int d) { nested += d - c; }); });
    t.check("nested parallelFor runs inline without deadlock", nested.load() == 64 * 40);

    WorkerPoolConfig acfg; acfg.threads = 4; acfg.minParallelItems = 1; acfg.wakeupCostUs = 1e6;
    WorkerPool ap(acfg);
    std::atomic<int> sink{0};
    auto cheap = [&](int b, int e) { sink += e - b; };
    ap.parallelFor(100, cheap);
    ap.parallelFor(100, cheap);
    t.check("adaptive threshold switches cheap work to inline", ap.parallelDispatches() == 1 && ap.inlineDispatches() == 1);

    WorkerPoolConfig autoCfg; autoCfg.maxAutoThreads = 3;
    WorkerPool autoPool(autoCfg);
    t.check("automatic worker count respects the cap", autoPool.threadCount() >= 1 && autoPool.threadCount() <= 3);

    mphys_alloc::begin();
    for (int r = 0; r < 20; ++r) pool.parallelFor(1000, [&](int b, int e) { for (int i = b; i < e; ++i) hits[i] += 1; });
    mphys_alloc::end();
    t.check("parallelFor dispatch performs no heap allocation", mphys_alloc::count.load() == 0);
}

void testArena(TestSuite& t) {
    FrameArena a(4096);
    float* x = a.allocArray<float>(100);
    char* y = a.allocArray<char>(3);
    double* z = a.allocFilled<double>(10, 2.0);
    t.check("FrameArena allocations are aligned", (reinterpret_cast<uintptr_t>(x) & 15) == 0 && (reinterpret_cast<uintptr_t>(z) & 15) == 0 && y && z[9] == 2.0);
    const size_t used = a.used();
    a.reset();
    t.check("FrameArena reset rewinds to zero and keeps the high-water mark", a.used() == 0 && a.highWater() == used);
    t.check("FrameArena reuses the same memory after reset", a.allocArray<float>(100) == x);
    a.reset();
    a.allocate(10000);
    const size_t blocks = a.blockCount();
    a.reset();
    mphys_alloc::begin();
    for (int i = 0; i < 10; ++i) { a.allocate(10000); a.reset(); }
    mphys_alloc::end();
    t.check("FrameArena retains overflow blocks without reallocating", a.blockCount() == blocks && mphys_alloc::count.load() == 0);

    FixedPool<int> pool(4);
    int ids[4];
    for (int& i : ids) i = pool.acquire();
    const bool full = pool.acquire() == -1 && pool.inUse() == 4;
    pool.release(ids[1]);
    t.check("FixedPool acquires, exhausts and releases", full && pool.acquire() == ids[1]);
    pool.clear();
    t.check("FixedPool clear frees every slot", pool.inUse() == 0);

    std::vector<AABB3D> boxes;
    for (int i = 0; i < 40; ++i) boxes.push_back(AABB3D::fromOBB(Vec3{0.7 * (i % 8), 0.7 * (i / 8), 0.0}, Vec3{0.5, 0.5, 0.5}, Quat::identity()));
    DynamicBVH bvh; bvh.buildFromBoxes(boxes);
    SweepAndPrune3D sap; sap.update(boxes);
    std::vector<BroadphasePair> out1, out2;
    FrameArena s(1 << 16);
    bvh.queryPairsInto(out1, s); sap.queryPairsInto(out2, s);
    t.check("arena-backed broadphase queries match the reference", out1 == bvh.queryPairs() && out2 == sap.queryPairs() && !out1.empty());
    mphys_alloc::begin();
    for (int i = 0; i < 5; ++i) { s.reset(); bvh.queryPairsInto(out1, s); sap.queryPairsInto(out2, s); }
    mphys_alloc::end();
    t.check("arena-backed broadphase queries allocate nothing in steady state", mphys_alloc::count.load() == 0);
}

void makeStack(MobileRigidWorld2D& w, float x0, int h) {
    for (int k = 0; k < h; ++k) w.addBox(x0, 0.25f + 0.5f * k, 0.25f, 0.25f, 1.0f);
}

void testSleeping(TestSuite& t) {
    IslandSleepSystem s;
    s.resize(5);
    s.setStatic(0, true);
    FrameArena ar(4096);
    int ea[] = {0, 1, 0}, eb[] = {1, 2, 3};
    s.rebuildIslands(ea, eb, 3, ar);
    t.check("islands join through dynamic contacts but not through static bodies",
            s.state(1).islandId == s.state(2).islandId && s.state(3).islandId != s.state(1).islandId && s.state(0).islandId == -1);
    std::vector<float> z(5, 0.0f);
    for (int i = 0; i < 40; ++i) { ar.reset(); s.update(z.data(), z.data(), z.data(), 1.0f / 60.0f, ar); }
    t.check("resting islands fall asleep after timeToSleep", s.sleepingCount() == 4 && s.state(1).sleepTimer >= 0.5f);
    s.state(3).sleeping = 0;
    int ea2[] = {3, 4}, eb2[] = {4, 2};
    ar.reset();
    const int woken = s.propagateWake(ea2, eb2, 2, ar);
    t.check("wake propagates along the contact graph", woken == 2 && !s.state(4).sleeping && !s.state(2).sleeping && s.state(1).sleeping);
    s.wake(2);
    t.check("wake() wakes the whole island", !s.state(1).sleeping && s.state(1).sleepTimer == 0.0f);

    IslandSleepSystem s2; s2.resize(2);
    int a1[] = {0}, b1[] = {1};
    ar.reset(); s2.rebuildIslands(a1, b1, 1, ar);
    float vx[2] = {0, 0}, vy[2] = {0, 0}, w[2] = {0, 1.0f};
    for (int i = 0; i < 60; ++i) { ar.reset(); s2.update(vx, vy, w, 1.0f / 60.0f, ar); }
    t.check("an island stays awake while one body spins above the angular threshold", s2.sleepingCount() == 0);
    s2.state(0).allowSleep = 0; w[1] = 0;
    for (int i = 0; i < 60; ++i) { ar.reset(); s2.update(vx, vy, w, 1.0f / 60.0f, ar); }
    t.check("allowSleep=false keeps the island awake", s2.sleepingCount() == 0);

    MobileRigidWorld2D world(MobilePerfConfig::optimized(1), MobileRigidParams{});
    world.addBox(0, -0.5f, 10, 0.5f, 0);
    makeStack(world, -3, 4); makeStack(world, 3, 4);
    world.finalize();
    for (int i = 0; i < 180; ++i) world.step(1.0f / 60.0f);
    bool all = true;
    for (int i = 1; i <= 8; ++i) all = all && world.isSleeping(i);
    t.check("stacked boxes fall asleep", all);
    world.step(1.0f / 60.0f);
    t.check("sleeping world skips narrowphase and solver", world.stats().narrowphase == 0 && world.stats().solvedIslands == 0 && world.stats().skippedNarrowphase > 0);
    float x0, y0, a0, x1, y1, a1v;
    world.position(4, x0, y0, a0);
    for (int i = 0; i < 30; ++i) world.step(1.0f / 60.0f);
    world.position(4, x1, y1, a1v);
    t.check("sleeping stack has zero jitter", x0 == x1 && y0 == y1 && a0 == a1v);
    world.applyImpulse(1, 0.5f, 0.0f);
    t.check("external impulse wakes only the hit island", !world.isSleeping(1) && !world.isSleeping(4) && world.isSleeping(5) && world.isSleeping(8));
    world.step(1.0f / 60.0f);
    t.check("only the awake island is solved", world.stats().solvedIslands == 1 && world.stats().skippedNarrowphase > 0);
    world.applyForce(5, 1.0f, 0.0f, 1.0f / 60.0f);
    t.check("external force wakes the island", !world.isSleeping(5) && !world.isSleeping(8));
    for (int i = 0; i < 240; ++i) world.step(1.0f / 60.0f);
    world.setVelocity(2, 0.0f, 1.0f);
    world.step(1.0f / 60.0f);
    t.check("velocity written onto a sleeping body wakes its island", !world.isSleeping(2) && !world.isSleeping(1));

    // Contact wake: drop a body onto a sleeping stack.
    MobileRigidWorld2D w2(MobilePerfConfig::optimized(1), MobileRigidParams{});
    w2.addBox(0, -0.5f, 10, 0.5f, 0);
    makeStack(w2, 0, 3);
    const int drop = w2.addBox(0, 6.0f, 0.25f, 0.25f, 1.0f);
    w2.finalize();
    bool slept = false, rewoke = false;
    for (int i = 0; i < 200; ++i) {
        w2.step(1.0f / 60.0f);
        if (w2.isSleeping(1)) slept = true;
        if (slept && !w2.isSleeping(1) && !w2.isSleeping(drop)) rewoke = true;
    }
    t.check("a falling body wakes a sleeping stack on contact", slept && rewoke);

    // TGSSolver extensions.
    std::vector<RigidBody2D> bodies{RigidBody2D::makeBox(10, 1, 0, 0, -0.5), RigidBody2D::makeBox(1, 1, 1, 0, 0.5), RigidBody2D::makeBox(1, 1, 1, 0, 1.5)};
    for (auto& b : bodies) { b.linearDamping = 0.5; b.angularDamping = 0.5; }
    std::vector<RevoluteJoint2D> joints; std::vector<std::pair<int, int>> ign;
    TGSSolver tgs; SleepConfig2D sc; sc.enabled = true; tgs.setSleepConfig(sc); tgs.reserve(8, 64);
    for (int i = 0; i < 240; ++i) tgs.step(bodies, joints, ign, 1.0 / 60.0);
    const bool tgsSlept = TGSSolver::allAsleep(bodies);
    tgs.applyBodyImpulse(bodies, 1, Vec2{1.0, 0.0});
    t.check("TGSSolver applyBodyImpulse wakes the island", tgsSlept && !bodies[1].sleeping && !bodies[2].sleeping && bodies[1].vx > 0.0);
    for (int i = 0; i < 300; ++i) tgs.step(bodies, joints, ign, 1.0 / 60.0);
    const bool again = TGSSolver::allAsleep(bodies);
    bodies[2].vy = 1.0;
    tgs.step(bodies, joints, ign, 1.0 / 60.0);
    t.check("TGSSolver wakes a sleeping body whose velocity changed", again && !bodies[2].sleeping && !bodies[1].sleeping);
    tgs.applyBodyForce(bodies, 1, Vec2{std::numeric_limits<double>::quiet_NaN(), 0.0}, 1.0 / 60.0);
    t.check("TGSSolver ignores non-finite forces", std::isfinite(bodies[1].vx));
    tgs.setSolverBudget(2, 1);
    t.check("TGSSolver exposes runtime budget and frame arena", tgs.substeps() == 2 && tgs.iterations() == 1 && tgs.frameArena().highWater() > 0);

    IslandWorld3D w3(1);
    w3.addBox(Vec3{0, -0.5, 0}, Vec3{5, 0.5, 5}, 0);
    w3.addBox(Vec3{0, 0.5, 0}, Vec3{0.5, 0.5, 0.5}, 1);
    w3.addBox(Vec3{0, 1.5, 0}, Vec3{0.5, 0.5, 0.5}, 1);
    for (int i = 0; i < 240; ++i) w3.step(1.0 / 60.0, 10, true, false);
    w3.step(1.0 / 60.0, 10, true, false);
    t.check("IslandWorld3D skips narrowphase for sleeping islands", w3.sleepingBodyCount() == 2 && w3.narrowphaseCount() == 0 && w3.skippedNarrowphaseCount() > 0,
            "sleeping=" + std::to_string(w3.sleepingBodyCount()));
    w3.applyForce(1, Vec3{10, 0, 0}, 1.0 / 60.0);
    t.check("IslandWorld3D applyForce wakes the island", w3.sleepingBodyCount() == 0);
}

void testLOD(TestSuite& t) {
    PhysicsLODConfig cfg;
    PhysicsLODManager m(cfg);
    m.resize(4);
    m.beginFrame(1.0f);
    const float d[4] = {2, 15, 27, 50};
    PhysicsLODDecision dec[4];
    for (int i = 0; i < 4; ++i) dec[i] = m.evaluate(i, PhysicsLODInput{d[i], 1.0f, true, false});
    t.check("distance selects LOD0..LOD3", dec[0].tier == PhysicsLOD::LOD0 && dec[1].tier == PhysicsLOD::LOD1 && dec[2].tier == PhysicsLOD::LOD2 && dec[3].tier == PhysicsLOD::LOD3);
    t.check("LOD0 uses full substeps and iterations", dec[0].substeps == cfg.baseSubsteps && dec[0].iterations == cfg.baseIterations && dec[0].shouldUpdate);
    t.check("LOD1 reduces iterations only", dec[1].substeps == cfg.baseSubsteps && dec[1].iterations < cfg.baseIterations);
    t.check("LOD2 updates at half rate", dec[2].updateStride == 2);
    t.check("LOD3 is a non-simulated proxy", !dec[3].simulate && !dec[3].shouldUpdate && dec[3].stepCount == 0);

    int updates = 0, covered = 0; bool sawHalf = false;
    for (int fr = 0; fr < 20; ++fr) {
        m.beginFrame(1.0f);
        auto r = m.evaluate(2, PhysicsLODInput{27, 1.0f, true, false});
        if (r.shouldUpdate) { ++updates; covered += r.stepCount; }
        if (r.interpolation < 1.0f) sawHalf = true;
    }
    t.check("LOD2 covers every fixed step and reports interpolation", updates == 10 && covered >= 19 && covered <= 21 && sawHalf,
            "updates=" + std::to_string(updates) + " covered=" + std::to_string(covered));
    t.check("interpolation helper blends states", close(PhysicsLODManager::interpolate(0, 2, 0.5f), 1.0f));

    PhysicsLODManager cov(cfg); cov.resize(1); cov.beginFrame(0);
    t.check("screen coverage can lower the tier", cov.evaluate(0, PhysicsLODInput{1, 0.01f, true, false}).tier == PhysicsLOD::LOD2);

    PhysicsLODManager mv(cfg); mv.resize(1); mv.beginFrame(0);
    t.check("moving entities are not frozen into LOD3", mv.evaluate(0, PhysicsLODInput{100, 1, false, false}).tier == PhysicsLOD::LOD2);

    PhysicsLODManager hy(cfg); hy.resize(1); hy.beginFrame(0);
    hy.evaluate(0, PhysicsLODInput{9, 1, true, false});
    for (int i = 0; i < 200; ++i) { hy.beginFrame(0); hy.evaluate(0, PhysicsLODInput{i % 2 ? 9.5f : 10.5f, 1, true, false}); }
    t.check("hysteresis prevents thrashing around a threshold", hy.transitions() == 0);
    hy.beginFrame(0);
    t.check("crossing the hysteresis band downgrades immediately", hy.evaluate(0, PhysicsLODInput{12, 1, true, false}).tier == PhysicsLOD::LOD1);
    hy.beginFrame(0);
    t.check("upgrades wait for the dwell time", hy.evaluate(0, PhysicsLODInput{2, 1, true, false}).tier == PhysicsLOD::LOD1);
    PhysicsLODDecision last;
    for (int i = 0; i < cfg.minDwellFrames + 2; ++i) { hy.beginFrame(0); last = hy.evaluate(0, PhysicsLODInput{2, 1, true, false}); }
    t.check("upgrade happens after the dwell time", last.tier == PhysicsLOD::LOD0);
    hy.beginFrame(0);
    t.check("forceFull pins LOD0", hy.evaluate(0, PhysicsLODInput{100, 0, true, true}).tier == PhysicsLOD::LOD0);

    PhysicsLODManager bu(cfg); bu.resize(2); bu.beginFrame(1);
    bu.evaluate(0, PhysicsLODInput{2, 1, true, false}); bu.evaluate(1, PhysicsLODInput{15, 1, true, false});
    bu.beginFrame(cfg.frameBudgetMs * 1.2f);
    auto n0 = bu.evaluate(0, PhysicsLODInput{2, 1, true, false});
    auto n1 = bu.evaluate(1, PhysicsLODInput{15, 1, true, false});
    t.check("budget pressure demotes background entities first", bu.budgetBias() == 1 && n0.tier == PhysicsLOD::LOD0 && n1.tier == PhysicsLOD::LOD2);
    bu.beginFrame(cfg.frameBudgetMs * 0.95f);
    t.check("budget hysteresis holds the pressure level", bu.budgetBias() == 1);
    bu.beginFrame(cfg.frameBudgetMs * 0.5f);
    t.check("budget pressure releases below the band", bu.budgetBias() == 0);

    PhysicsLODManager nan(cfg); nan.resize(1);
    nan.beginFrame(std::numeric_limits<float>::quiet_NaN());
    auto nd = nan.evaluate(0, PhysicsLODInput{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), false, false});
    t.check("non-finite LOD inputs fall back to LOD0", nd.tier == PhysicsLOD::LOD0 && nan.budgetBias() == 0);
}

void testWorlds(TestSuite& t) {
    MobilePerfConfig base = MobilePerfConfig::baseline();
    MobilePerfConfig opt = MobilePerfConfig::optimized(3);
    opt.useSleeping = false;
    WorkerPoolConfig pc; pc.threads = 3; pc.adaptive = false;
    WorkerPool pool(pc);
    MobileRigidWorld2D a(base, MobileRigidParams{}), b(opt, MobileRigidParams{}, &pool);
    for (auto* w : {&a, &b}) {
        w->addBox(0, -0.5f, 20, 0.5f, 0);
        for (int s = 0; s < 12; ++s) for (int k = 0; k < 4; ++k) w->addBox(-12 + 2.0f * s, 0.3f + 0.55f * k, 0.25f, 0.25f, 1.0f, 0.02f * (s % 3));
        w->finalize();
    }
    for (int i = 0; i < 90; ++i) { a.step(1.0f / 60.0f); b.step(1.0f / 60.0f); }
    double err = 0;
    for (int i = 0; i < a.bodyCount(); ++i) {
        float x0, y0, t0, x1, y1, t1; a.position(i, x0, y0, t0); b.position(i, x1, y1, t1);
        err = std::max(err, double(std::hypot(x0 - x1, y0 - y1)));
    }
    t.check("SoA + NEON + parallel rigid world matches the AoS baseline", std::isfinite(err) && err < 1e-3 && b.finite(), "maxErr=" + f(err));
    t.check("rigid world stacks stay stable", b.maxPenetration() < 0.02, "pen=" + f(b.maxPenetration()));

    MobileClothParams cp; cp.rows = cp.cols = 70;
    cp.capsule = Capsule3Df{-1, 1.0f, 1.0f, 1, 1.0f, 1.0f, 0.2f};
    MobileCloth3D ca(base, cp), cb(opt, cp, &pool);
    for (int i = 0; i < 20; ++i) { ca.step(1.0f / 60.0f); cb.step(1.0f / 60.0f); }
    double cerr = 0;
    for (int i = 0; i < ca.particleCount(); ++i) {
        float x0, y0, z0, x1, y1, z1; ca.position(i, x0, y0, z0); cb.position(i, x1, y1, z1);
        cerr = std::max(cerr, double(std::sqrt((x0 - x1) * (x0 - x1) + (y0 - y1) * (y0 - y1) + (z0 - z1) * (z0 - z1))));
    }
    t.check("SoA + NEON + intra-cloth parallel matches the AoS baseline", std::isfinite(cerr) && cerr < 1e-3 && cb.finite(), "maxErr=" + f(cerr));
    t.check("cloth capsule penetration stays negligible", cb.maxCapsulePenetration() < 1e-3);

    const uint64_t h0 = b.checksum(), c0 = cb.checksum();
    b.step(std::numeric_limits<float>::quiet_NaN()); cb.step(-1.0f);
    b.applyImpulse(1, std::numeric_limits<float>::infinity(), 0);
    t.check("non-finite dt and impulses are ignored", b.checksum() == h0 && cb.checksum() == c0);
}

void testWorkloads(TestSuite& t) {
    for (auto k : {MobileWorkloadKind::Rigid2DStack, MobileWorkloadKind::Cloth3DGrid, MobileWorkloadKind::MixedLODWorld}) {
        const std::string name = mobileWorkloadName(k);
        MobileWorkloadKind parsed;
        t.check(name + " name round-trips", parseMobileWorkload(name, parsed) && parsed == k);
        MobileWorkload a(k, MobilePerfConfig::baseline()), b(k, MobilePerfConfig::optimized(2));
        const int steps = k == MobileWorkloadKind::Cloth3DGrid ? 30 : 150;
        for (int i = 0; i < 10; ++i) { a.step(); b.step(); }
        mphys_alloc::begin();
        for (int i = 10; i < steps; ++i) b.step();
        mphys_alloc::end();
        const long long allocs = mphys_alloc::count.load();
        for (int i = 10; i < steps; ++i) a.step();
        t.check(name + ": optimized path has zero steady-state heap allocations", allocs == 0,
                mphys_alloc::kAvailable ? "allocs=" + std::to_string(allocs) : "counter disabled under ASan");
        const MobileQuality qa = a.quality(), qb = b.quality();
        const MobileParity p = compareMobileQuality(qa, qb, defaultMobileThresholds(k));
        t.check(name + ": baseline and optimized meet same-quality thresholds", p.pass,
                "rms=" + f(p.positionRms) + " lodRms=" + f(p.lodPositionRms) + " pen=" + f(p.penetrationDiff) + " stretch=" + f(p.stretchDiff));
        if (k == MobileWorkloadKind::Rigid2DStack) t.check("rigid2d_stack optimized bodies are asleep", b.sleepingCount() > 0 && a.sleepingCount() == 0);
        if (k == MobileWorkloadKind::MixedLODWorld)
            t.check("mixed_lod_world populates reduced LOD tiers", b.lodCount(PhysicsLOD::LOD1) > 0 && b.lodCount(PhysicsLOD::LOD2) + b.lodCount(PhysicsLOD::LOD3) > 0);
        MobileWorkload c(k, MobilePerfConfig::optimized(3));
        for (int i = 0; i < steps; ++i) c.step();
        t.check(name + ": checksum is deterministic across thread counts", c.quality().checksum == qb.checksum);
        MobileQuality bad = qb; bad.positions[0] = std::numeric_limits<float>::quiet_NaN();
        t.check(name + ": NaN fails the parity check", !compareMobileQuality(qa, bad, defaultMobileThresholds(k)).pass);
    }
    if (mphys_alloc::kAvailable) {
        MobileWorkload a(MobileWorkloadKind::Rigid2DStack, MobilePerfConfig::baseline());
        a.step();
        mphys_alloc::begin(); a.step(); mphys_alloc::end();
        t.check("allocation counter observes baseline heap allocations", mphys_alloc::count.load() > 0 && mphys_alloc::bytes.load() > 0);
    }
}

} // namespace

int main() {
    TestSuite t("mobile_perf");
    testSoANeon(t);
    testScheduling(t);
    testArena(t);
    testSleeping(t);
    testLOD(t);
    testWorlds(t);
    testWorkloads(t);
    std::cout << "mobile_perf: " << t.passedCount() << "/" << t.totalCount() << "\n";
    return t.allPassed() ? 0 : 1;
}
