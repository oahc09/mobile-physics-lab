#include "mphys/bond_fracture.hpp"
#include "mphys/test_framework.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <vector>

// Allocation counter hook for proving zero hot-path heap allocations
namespace {
thread_local bool gTrackAllocs = false;
thread_local size_t gAllocCount = 0;
} // namespace

void* operator new(std::size_t sz) {
    if (gTrackAllocs) ++gAllocCount;
    if (void* p = std::malloc(sz == 0 ? 1 : sz)) return p;
    throw std::bad_alloc();
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

namespace {

using namespace mphys;

bool near(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) <= tol * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

void testYieldCriteria2D(TestSuite& t) {
    CrossSectionStrength2D s;
    s.tensileLimit = 100.0;
    s.compressiveLimit = 400.0;
    s.shearLimit = 80.0;
    s.bendingLimit = 20.0;
    const Vec2 n{1.0, 0.0};

    // Pure tension
    auto stT = evaluateCrossSection2D({100.0, 0.0, 0.0}, n, s);
    t.check("2D pure tension reaches yield at N_t", near(stT.yieldRatio, 1.0) && stT.exceeded,
            "Y=" + fmtDouble(stT.yieldRatio));

    // Pure compression (4x stronger than tension)
    auto stC1 = evaluateCrossSection2D({-100.0, 0.0, 0.0}, n, s);
    auto stC2 = evaluateCrossSection2D({-400.0, 0.0, 0.0}, n, s);
    t.check("2D compression below N_c stays intact, at N_c yields",
            !stC1.exceeded && near(stC1.yieldRatio, 0.25) && stC2.exceeded && near(stC2.yieldRatio, 1.0),
            "Y(-100)=" + fmtDouble(stC1.yieldRatio) + " Y(-400)=" + fmtDouble(stC2.yieldRatio));

    // Pure shear
    auto stS = evaluateCrossSection2D({0.0, 80.0, 0.0}, n, s);
    t.check("2D pure shear reaches yield at V_s", near(stS.yieldRatio, 1.0) && stS.exceeded,
            "Y=" + fmtDouble(stS.yieldRatio));

    // Pure bending
    auto stB = evaluateCrossSection2D({0.0, 0.0, 20.0}, n, s);
    t.check("2D pure bending reaches yield at M_b", near(stB.yieldRatio, 1.0) && stB.exceeded,
            "Y=" + fmtDouble(stB.yieldRatio));

    // Combined tension + bending (extreme fiber superposition: 0.6 + 0.5 = 1.1 >= 1)
    auto stTB = evaluateCrossSection2D({60.0, 0.0, 10.0}, n, s);
    t.check("2D tension + bending interaction exceeds yield",
            near(stTB.yieldRatio, 1.1) && stTB.exceeded,
            "Y=" + fmtDouble(stTB.yieldRatio));

    // Prestressed column: compression relieves bending tensile fiber (-50/100 + 20/20 = 0.5)
    auto stCB = evaluateCrossSection2D({-50.0, 0.0, 20.0}, n, s);
    t.check("2D compression relieves bending tension",
            near(stCB.yieldRatio, 0.5) && !stCB.exceeded,
            "Y=" + fmtDouble(stCB.yieldRatio));

    // Combined shear + bending ellipse: sqrt(0.6^2 + 0.8^2) = 1.0
    auto stSB = evaluateCrossSection2D({0.0, 48.0, 16.0}, n, s);
    t.check("2D shear + bending ellipsoidal yield",
            near(stSB.yieldRatio, 1.0) && stSB.exceeded,
            "Y=" + fmtDouble(stSB.yieldRatio));

    // Rectangular section depth inference: M_b = N_t * h / 6
    CrossSectionStrength2D sRect;
    sRect.tensileLimit = 120.0;
    sRect.shearLimit = 120.0;
    sRect.bendingLimit = 0.0;
    sRect.sectionDepth = 0.6; // M_b = 120 * 0.6 / 6 = 12.0
    auto stRect = evaluateCrossSection2D({0.0, 0.0, 12.0}, n, sRect);
    t.check("2D rectangular sectionDepth infers M_b = N_t * h / 6",
            near(sRect.effectiveBendingLimit(), 12.0) && near(stRect.yieldRatio, 1.0),
            "Mb=" + fmtDouble(sRect.effectiveBendingLimit()) + " Y=" + fmtDouble(stRect.yieldRatio));

    // Independent limits mode
    CrossSectionStrength2D sInd = s;
    sInd.independentLimits = true;
    auto stInd = evaluateCrossSection2D({60.0, 64.0, 14.0}, n, sInd); // max(0.6, 0.8, 0.7) = 0.8
    t.check("2D independentLimits takes max component ratio",
            near(stInd.yieldRatio, 0.8) && !stInd.exceeded,
            "Y=" + fmtDouble(stInd.yieldRatio));
}

void testYieldCriteria3D(TestSuite& t) {
    const auto frame = CrossSectionFrame3D::fromNormal({1.0, 2.0, -1.0});
    t.check("3D CrossSectionFrame3D orthonormal",
            near(frame.normal.len(), 1.0) &&
            near(frame.tangentY.len(), 1.0) &&
            near(frame.tangentZ.len(), 1.0) &&
            std::abs(frame.normal.dot(frame.tangentY)) < 1e-10 &&
            std::abs(frame.normal.dot(frame.tangentZ)) < 1e-10 &&
            std::abs(frame.tangentY.dot(frame.tangentZ)) < 1e-10);

    CrossSectionStrength3D s;
    s.tensileLimit = 100.0;
    s.compressiveLimit = 400.0;
    s.shearLimitY = 80.0;
    s.shearLimitZ = 80.0;
    s.torsionLimit = 40.0;
    s.bendingLimitY = 20.0;
    s.bendingLimitZ = 20.0;

    // 6-DoF combined: axial tension 30 (0.3), bending (10, 0) (0.5) => rNormal = 0.8;
    // shearY 24 (0.3), shearZ 32 (0.4), torsion 12 (0.3) => rShear = sqrt(0.09+0.16+0.09) = sqrt(0.34);
    // yieldRatio = sqrt(0.64 + 0.34) = sqrt(0.98) < 1.0
    CrossSectionWrench3D w;
    w.force  = frame.normal * 30.0 + frame.tangentY * 24.0 + frame.tangentZ * 32.0;
    w.torque = frame.normal * 12.0 + frame.tangentY * 10.0;
    auto st = evaluateCrossSection3D(w, frame, s);
    const double expectedY = std::sqrt(0.64 + 0.34);
    t.check("3D 6-DoF combined yield ratio exact",
            near(st.yieldRatio, expectedY, 1e-9) && !st.exceeded,
            "Y=" + fmtDouble(st.yieldRatio, 6) + " expected=" + fmtDouble(expectedY, 6));

    // Add torsion to push over 1.0
    w.torque = frame.normal * 24.0 + frame.tangentY * 10.0; // rTx = 0.6 => rShear^2 = 0.61 => Y = sqrt(1.25)
    auto st2 = evaluateCrossSection3D(w, frame, s);
    t.check("3D 6-DoF torsion pushes bond over yield",
            near(st2.yieldRatio, std::sqrt(1.25), 1e-9) && st2.exceeded,
            "Y=" + fmtDouble(st2.yieldRatio, 6));

    // 6-DoF EquilibriumBlock6 arm + inverse identity
    EquilibriumBlock6 B = EquilibriumBlock6::arm({0.3, -0.4, 0.5});
    EquilibriumBlock6 BtB;
    BtB.addProduct(B.transposed(), B, 1.0);
    for (int i = 0; i < 6; ++i) BtB.m[i][i] += 1.0;
    EquilibriumBlock6 inv = BtB.inverse();
    EquilibriumBlock6 prod;
    prod.addProduct(BtB, inv, 1.0);
    double maxErr = 0.0;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            maxErr = std::max(maxErr, std::abs(prod.m[i][j] - (i == j ? 1.0 : 0.0)));
    t.check("3D EquilibriumBlock6 inverse accurate", maxErr < 1e-11,
            "maxErr=" + fmtDouble(maxErr, 12));
}

void testCantileverBendingFracture(TestSuite& t) {
    // 6 horizontal blocks cantilevered from wall at x=0; each block is 1m x 1m, mass = 2 kg
    // Under gravity g = -10 m/s^2:
    //   Root bond 0 (x=0): shear = -120 N, bending moment = -120 * 3.0 = -360 N*m
    //   Bond 1 (x=1):      shear = -100 N, bending moment = -100 * 2.5 = -250 N*m
    //   Bond 5 (x=5):      shear =  -20 N, bending moment =  -20 * 0.5 =  -10 N*m
    BondFractureConfig cfg;
    cfg.minOverloadSteps = 3;
    cfg.instantBreakMultiplier = 0.0; // test sustained static break
    BondClusterSolver2D solver(cfg);
    solver.reserve(16, 16);

    const int N = 6;
    const double L = 1.0;
    const double m = 2.0;
    const double g = 10.0;

    for (int i = 0; i < N; ++i) {
        BondNode2D nd;
        nd.pos = {(i + 0.5) * L, 0.0};
        nd.mass = m;
        nd.inertia = m * (L * L + L * L) / 12.0;
        solver.addNode(nd);
    }

    // Set bendingLimit = 300 N*m (root sees 360 > 300; bond 1 sees 250 < 300)
    // Set shearLimit = 1000 N (so fracture is strictly bending-moment driven!)
    CrossSectionStrength2D beamStrength;
    beamStrength.tensileLimit = 1000.0;
    beamStrength.compressiveLimit = 2000.0;
    beamStrength.shearLimit = 1000.0;
    beamStrength.bendingLimit = 300.0;

    for (int i = 0; i < N; ++i) {
        RigidBond2D b;
        b.bodyA = (i == 0) ? -1 : (i - 1);
        b.bodyB = i;
        b.rA = (i == 0) ? Vec2{0.0, 0.0} : Vec2{0.5 * L, 0.0};
        b.rB = {-0.5 * L, 0.0};
        b.localNormalA = {1.0, 0.0};
        b.strength = beamStrength;
        solver.addBond(b);
    }

    // Step 1: check exact analytical shear and bending moment before break
    solver.clearExternalLoads();
    solver.addGravity({0.0, -g});
    int b1 = solver.step(1.0 / 60.0);
    const auto& rootW = solver.bond(0).lastWrench;
    const auto& b1W   = solver.bond(1).lastWrench;
    t.check("Cantilever root shear exact (-120 N)", near(rootW.fy, -N * m * g, 1e-9),
            "Fy=" + fmtDouble(rootW.fy));
    t.check("Cantilever root bending moment exact (-360 N*m)", near(rootW.tau, -360.0, 1e-9),
            "tau=" + fmtDouble(rootW.tau));
    t.check("Cantilever bond 1 bending moment exact (-250 N*m)", near(b1W.tau, -250.0, 1e-9),
            "tau1=" + fmtDouble(b1W.tau));
    t.check("Cantilever waits for minOverloadSteps (no break on step 1)", b1 == 0 && solver.bond(0).live);

    // Step 2: still waiting
    solver.clearExternalLoads();
    solver.addGravity({0.0, -g});
    int b2 = solver.step(1.0 / 60.0);
    t.check("Cantilever still intact on step 2", b2 == 0 && solver.bond(0).live);

    // Step 3: root bond 0 breaks cleanly!
    solver.clearExternalLoads();
    solver.addGravity({0.0, -g});
    int b3 = solver.step(1.0 / 60.0);
    t.check("Cantilever breaks strictly at root bond 0 on step 3",
            b3 == 1 && !solver.bond(0).live && solver.lastEvents().size() == 1 &&
            solver.lastEvents()[0].bondIndex == 0,
            "breaks=" + std::to_string(b3));

    // Remaining bonds 1..5 stay intact (detached beam is now a free falling cluster with D'Alembert relief)
    bool othersLive = true;
    double maxFreeYield = 0.0;
    for (int i = 1; i < N; ++i) {
        othersLive = othersLive && solver.bond(i).live;
        maxFreeYield = std::max(maxFreeYield, solver.bond(i).lastStress.yieldRatio);
    }
    t.check("Detached cantilever becomes free component with zero gravity stress",
            othersLive && solver.lastStats().freeComponents == 1 && maxFreeYield < 1e-9,
            "maxFreeYield=" + fmtDouble(maxFreeYield, 9));
}

void testHangingPendantWeakestBond(TestSuite& t) {
    // 5 vertical pendant blocks hanging from ceiling at (0, 0), mass = 1 kg each, g = -10 m/s^2
    // Tension in bond k = (5 - k) * 10 N:
    //   bond 0: 50 N, bond 1: 40 N, bond 2: 30 N, bond 3: 20 N, bond 4: 10 N
    // Make bond 2 a weak link (tensileLimit = 25 N -> Y = 1.20), while all others have tensileLimit = 60 N (Y <= 0.83)
    BondFractureConfig cfg;
    cfg.minOverloadSteps = 2;
    cfg.instantBreakMultiplier = 0.0;
    BondClusterSolver2D solver(cfg);
    solver.reserve(8, 8);

    const int N = 5;
    for (int i = 0; i < N; ++i) {
        BondNode2D nd;
        nd.pos = {0.0, -(i + 0.5)};
        nd.mass = 1.0;
        nd.inertia = 1.0 / 6.0;
        solver.addNode(nd);
    }

    for (int i = 0; i < N; ++i) {
        RigidBond2D b;
        b.bodyA = (i == 0) ? -1 : (i - 1);
        b.bodyB = i;
        b.rA = (i == 0) ? Vec2{0.0, 0.0} : Vec2{0.0, -0.5};
        b.rB = {0.0, 0.5};
        b.localNormalA = {0.0, -1.0}; // points downward from A to B
        b.strength.tensileLimit = (i == 2) ? 25.0 : 60.0;
        b.strength.shearLimit = 60.0;
        b.strength.bendingLimit = 60.0;
        solver.addBond(b);
    }

    solver.clearExternalLoads();
    solver.addGravity({0.0, -10.0});
    solver.step(1.0 / 60.0);

    bool tensionsExact = true;
    for (int i = 0; i < N; ++i) {
        const double expectedT = (N - i) * 10.0;
        if (!near(solver.bond(i).lastStress.axialForce, expectedT, 1e-9)) tensionsExact = false;
    }
    t.check("Pendant chain axial tensions exact (50,40,30,20,10 N)", tensionsExact);

    // Step 2: weak link bond 2 breaks
    solver.clearExternalLoads();
    solver.addGravity({0.0, -10.0});
    int broke = solver.step(1.0 / 60.0);
    t.check("Pendant breaks strictly at weakest link bond 2",
            broke == 1 && !solver.bond(2).live && solver.bond(0).live && solver.bond(1).live &&
            solver.bond(3).live && solver.bond(4).live);

    // Verify component splitting: {0,1} pinned, {2,3,4} free
    const int c0 = solver.componentOf(0);
    const int c1 = solver.componentOf(1);
    const int c2 = solver.componentOf(2);
    const int c3 = solver.componentOf(3);
    const int c4 = solver.componentOf(4);
    t.check("Connected components split cleanly into upper pinned & lower free",
            solver.componentCount() == 2 &&
            solver.lastStats().pinnedComponents == 1 &&
            solver.lastStats().freeComponents == 1 &&
            c0 == c1 && c2 == c3 && c3 == c4 && c0 != c2);
}

void testCyclicCoreEquilibrium(TestSuite& t) {
    // 2x2 cyclic frame anchored at bottom-left (node 0) and bottom-right (node 1) to ground,
    // with top-left (node 2) and top-right (node 3) forming a closed 4-node loop.
    // Every node has degree >= 2 => cyclicCoreNodes == 4 (exercises block LDL^T solver!).
    BondFractureConfig cfg;
    cfg.minOverloadSteps = 1;
    BondClusterSolver2D solver(cfg);
    solver.reserve(8, 12);

    const Vec2 pos[4] = {{0.0, 1.0}, {2.0, 1.0}, {0.0, 2.0}, {2.0, 2.0}};
    for (int i = 0; i < 4; ++i) {
        BondNode2D nd;
        nd.pos = pos[i];
        nd.mass = 2.0;
        nd.inertia = 0.5;
        solver.addNode(nd);
    }

    auto addFrameBond = [&](int a, int b, Vec2 pWorld, Vec2 n, double limit) {
        RigidBond2D bond;
        bond.bodyA = a;
        bond.bodyB = b;
        bond.rA = (a >= 0) ? (pWorld - pos[a]) : pWorld;
        bond.rB = (b >= 0) ? (pWorld - pos[b]) : pWorld;
        bond.localNormalA = n;
        bond.strength.tensileLimit = limit;
        bond.strength.compressiveLimit = limit * 2.0;
        bond.strength.shearLimit = limit;
        bond.strength.bendingLimit = limit;
        bond.stiffness = 1000.0;
        solver.addBond(bond);
    };

    // 2 ground supports + 4 loop edges = 6 bonds
    addFrameBond(-1, 0, {0.0, 0.5}, {0.0, 1.0}, 500.0); // bond 0: ground -> 0
    addFrameBond(-1, 1, {2.0, 0.5}, {0.0, 1.0}, 500.0); // bond 1: ground -> 1
    addFrameBond(0, 1,  {1.0, 1.0}, {1.0, 0.0}, 500.0); // bond 2: 0 -> 1
    addFrameBond(0, 2,  {0.0, 1.5}, {0.0, 1.0}, 500.0); // bond 3: 0 -> 2
    addFrameBond(1, 3,  {2.0, 1.5}, {0.0, 1.0}, 500.0); // bond 4: 1 -> 3
    addFrameBond(2, 3,  {1.0, 2.0}, {1.0, 0.0}, 500.0); // bond 5: 2 -> 3

    solver.clearExternalLoads();
    solver.addGravity({0.0, -10.0});
    solver.addBodyForce(2, {15.0, 0.0}, 0.0); // lateral push on top-left
    solver.step(1.0 / 60.0);

    t.check("Cyclic frame exercises block LDL^T core solver",
            solver.lastStats().cyclicCoreNodes == 4 && solver.lastStats().factorizationsDone == 1,
            "coreNodes=" + std::to_string(solver.lastStats().cyclicCoreNodes));

    // Check global vertical & horizontal reaction balance at ground bonds 0 and 1:
    // Total external force = (15, -80) N; ground bonds carry force exerted by body B onto ground A = (Fx, Fy)
    const Vec2 totalGroundF{
        solver.bond(0).lastWrench.fx + solver.bond(1).lastWrench.fx,
        solver.bond(0).lastWrench.fy + solver.bond(1).lastWrench.fy
    };
    t.check("Cyclic frame ground reactions balance total external force (15, -80 N)",
            near(totalGroundF.x, 15.0, 1e-6) && near(totalGroundF.y, -80.0, 1e-6),
            "Rx=" + fmtDouble(totalGroundF.x) + " Ry=" + fmtDouble(totalGroundF.y));

    // Check local force equilibrium on every node i
    double maxNodeResidual = 0.0;
    for (int i = 0; i < 4; ++i) {
        Vec2 sumF = {0.0, -20.0};
        if (i == 2) sumF.x += 15.0;
        for (int e = 0; e < solver.bondCount(); ++e) {
            const auto& b = solver.bond(e);
            const Vec2 wF{b.lastWrench.fx, b.lastWrench.fy};
            // lastWrench is force exerted by B onto A
            if (b.bodyA == i) sumF += wF;
            if (b.bodyB == i) sumF -= wF;
        }
        maxNodeResidual = std::max(maxNodeResidual, sumF.len());
    }
    t.check("Cyclic frame per-node force equilibrium residual < 1e-9",
            maxNodeResidual < 1e-9,
            "maxResidual=" + fmtDouble(maxNodeResidual, 11));

    // Second step with same topology must reuse cached LDL^T factor (0 factorizations)
    solver.clearExternalLoads();
    solver.addGravity({0.0, -10.0});
    solver.step(1.0 / 60.0);
    t.check("Cyclic frame caches LDL^T factor across steps",
            solver.lastStats().factorizationsDone == 0);
}

void testSpikeImmunityAndImpactOverride(TestSuite& t) {
    BondFractureConfig cfg;
    cfg.minOverloadSteps = 3;
    cfg.instantBreakMultiplier = 4.0;
    cfg.minFractureWork = 5.0; // Joules
    BondClusterSolver2D solver(cfg);
    solver.reserve(4, 4);

    BondNode2D nd;
    nd.pos = {0.0, -0.5};
    nd.mass = 1.0;
    nd.inertia = 1.0 / 6.0;
    solver.addNode(nd);

    RigidBond2D b;
    b.bodyA = -1;
    b.bodyB = 0;
    b.rA = {0.0, 0.0};
    b.rB = {0.0, 0.5};
    b.localNormalA = {0.0, -1.0};
    b.strength.tensileLimit = 100.0;
    b.strength.shearLimit = 100.0;
    b.strength.bendingLimit = 100.0;
    solver.addBond(b);

    const double dt = 1.0 / 60.0;

    // 1. Single-frame collision glitch: impulse J = 3.5 N*s => F_inst = 210 N => Y = 2.1 (> 1, < 4)
    solver.clearExternalLoads();
    solver.addGravity({0.0, -10.0});
    solver.addBodyImpulse(0, {0.0, -3.5});
    int br1 = solver.step(dt);
    t.check("Single-frame spike (Y=2.2) does NOT falsely fracture bond",
            br1 == 0 && solver.bond(0).live && solver.bond(0).lastStress.yieldRatio > 2.0,
            "Y=" + fmtDouble(solver.bond(0).lastStress.yieldRatio));

    // Next quiet frame resets overload counter
    solver.clearExternalLoads();
    solver.addGravity({0.0, -10.0});
    solver.step(dt);
    t.check("Quiet frame resets overloadSteps to 0",
            solver.bond(0).overloadSteps == 0 && solver.bond(0).live);

    // 2. Repeated isolated single-frame spikes separated by quiet frames never cause false fracture
    bool everBroke = false;
    for (int k = 0; k < 10; ++k) {
        solver.clearExternalLoads();
        solver.addGravity({0.0, -10.0});
        if (k % 2 == 0) solver.addBodyImpulse(0, {0.0, -3.5});
        if (solver.step(dt) > 0) everBroke = true;
    }
    t.check("Intermittent 1-frame spikes never trigger false fracture", !everBroke && solver.bond(0).live);

    // 3. Catastrophic impact exceeding instantBreakMultiplier (Y >= 4) AND minFractureWork (>= 5 J)
    // J = 8.0 N*s => F_inst = 480 N => Y = 4.9 >= 4.0, work = 0.5 * 64 / 1 = 32 J >= 5 J
    solver.clearExternalLoads();
    solver.addGravity({0.0, -10.0});
    solver.addBodyImpulse(0, {0.0, -8.0});
    int br2 = solver.step(dt);
    t.check("Catastrophic impact breaks immediately with instantImpact=true",
            br2 == 1 && !solver.bond(0).live &&
            solver.lastEvents().size() == 1 && solver.lastEvents()[0].instantImpact);
}

void testRigidBodyAndJointIntegration(TestSuite& t) {
    std::vector<RigidBody2D> bodies;
    bodies.push_back(RigidBody2D::makeBox(1.0, 1.0, 2.0, 0.0, -0.5, 0.0));
    bodies.push_back(RigidBody2D::makeBox(1.0, 1.0, 2.0, 0.0, -1.5, 0.0));

    std::vector<RevoluteJoint2D> joints(2);
    joints[0].bodyA = -1; joints[0].bodyB = 0; joints[0].rA = {0.0, 0.0};  joints[0].rB = {0.0, 0.5};
    joints[1].bodyA = 0;  joints[1].bodyB = 1; joints[1].rA = {0.0, -0.5}; joints[1].rB = {0.0, 0.5};

    BondFractureConfig cfg;
    cfg.minOverloadSteps = 1;
    BondClusterSolver2D solver(cfg);
    solver.reserve(4, 4);
    solver.setNodesFromRigidBodies(bodies);

    for (int i = 0; i < 2; ++i) {
        RigidBond2D b;
        b.bodyA = joints[i].bodyA;
        b.bodyB = joints[i].bodyB;
        b.rA = joints[i].rA;
        b.rB = joints[i].rB;
        b.localNormalA = {0.0, -1.0};
        b.jointIndex = i;
        b.strength.tensileLimit = 30.0; // top joint carries 40 N > 30 N; lower carries 20 N < 30 N
        b.strength.shearLimit = 50.0;
        b.strength.bendingLimit = 50.0;
        solver.addBond(b);
    }

    solver.syncNodesFromRigidBodies(bodies);
    solver.clearExternalLoads();
    solver.addGravity({0.0, -10.0});
    solver.step(1.0 / 60.0);
    solver.applyBreaksToJoints(joints);

    t.check("applyBreaksToJoints snaps exact overloaded RevoluteJoint2D",
            joints[0].broken && !joints[1].broken);
}

void testDeterminismAndZeroAlloc(TestSuite& t) {
    auto buildGrid = [](BondClusterSolver2D& solver, int rows, int cols, double weakLimit) {
        const int n = rows * cols;
        const int maxB = n * 3;
        solver.reserve(n, maxB);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                BondNode2D nd;
                nd.pos = {static_cast<double>(c), static_cast<double>(r + 1)};
                nd.mass = 1.0;
                nd.inertia = 1.0 / 6.0;
                solver.addNode(nd);
            }
        }
        auto id = [&](int r, int c) { return r * cols + c; };
        // Anchor bottom row to ground
        for (int c = 0; c < cols; ++c) {
            RigidBond2D b;
            b.bodyA = -1;
            b.bodyB = id(0, c);
            b.rA = {static_cast<double>(c), 0.5};
            b.rB = {0.0, -0.5};
            b.localNormalA = {0.0, 1.0};
            b.strength.tensileLimit = 200.0;
            b.strength.compressiveLimit = 400.0;
            b.strength.shearLimit = 200.0;
            b.strength.bendingLimit = (c == 0) ? weakLimit : 200.0;
            solver.addBond(b);
        }
        // Horizontal and vertical bonds
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (c + 1 < cols) {
                    RigidBond2D b;
                    b.bodyA = id(r, c);
                    b.bodyB = id(r, c + 1);
                    b.rA = {0.5, 0.0};
                    b.rB = {-0.5, 0.0};
                    b.localNormalA = {1.0, 0.0};
                    b.strength.tensileLimit = 200.0;
                    b.strength.compressiveLimit = 400.0;
                    b.strength.shearLimit = 200.0;
                    b.strength.bendingLimit = 200.0;
                    solver.addBond(b);
                }
                if (r + 1 < rows) {
                    RigidBond2D b;
                    b.bodyA = id(r, c);
                    b.bodyB = id(r + 1, c);
                    b.rA = {0.0, 0.5};
                    b.rB = {0.0, -0.5};
                    b.localNormalA = {0.0, 1.0};
                    b.strength.tensileLimit = 200.0;
                    b.strength.compressiveLimit = 400.0;
                    b.strength.shearLimit = 200.0;
                    b.strength.bendingLimit = 200.0;
                    solver.addBond(b);
                }
            }
        }
    };

    BondFractureConfig cfg;
    cfg.minOverloadSteps = 2;
    BondClusterSolver2D s1(cfg), s2(cfg);
    buildGrid(s1, 4, 4, 15.0);
    buildGrid(s2, 4, 4, 15.0);

    // Warm-up step 0 triggers initial topology build (still 0 allocs because reserve() was called!)
    gAllocCount = 0;
    gTrackAllocs = true;
    for (int step = 0; step < 50; ++step) {
        s1.clearExternalLoads();
        s1.addGravity({0.0, -9.81});
        s1.addBodyForce(12, {40.0, 0.0});
        s1.step(1.0 / 60.0);
    }
    gTrackAllocs = false;
    const size_t hotAllocs = gAllocCount;

    for (int step = 0; step < 50; ++step) {
        s2.clearExternalLoads();
        s2.addGravity({0.0, -9.81});
        s2.addBodyForce(12, {40.0, 0.0});
        s2.step(1.0 / 60.0);
    }

    bool deterministic = (s1.liveBondCount() == s2.liveBondCount());
    for (int e = 0; e < s1.bondCount(); ++e) {
        if (s1.bond(e).live != s2.bond(e).live ||
            s1.bond(e).lastStress.yieldRatio != s2.bond(e).lastStress.yieldRatio ||
            s1.bond(e).lastWrench.tau != s2.bond(e).lastWrench.tau) {
            deterministic = false;
        }
    }

    t.check("Zero heap allocations during 50 hot-path steps (incl. fracture & re-factor)",
            hotAllocs == 0,
            "allocs=" + std::to_string(hotAllocs));
    t.check("Bit-identical determinism across two independent runs", deterministic);
}

void runBenchmarks(TestSuite& t) {
    std::cout << "\n--- BondClusterSolver2D Microbenchmark (PC CPU, Release) ---\n";

    auto benchChain = [](int nBodies, int iters) -> double {
        BondFractureConfig cfg;
        cfg.minOverloadSteps = 999999; // measure steady-state solve
        BondClusterSolver2D solver(cfg);
        solver.reserve(nBodies, nBodies);
        for (int i = 0; i < nBodies; ++i) {
            BondNode2D nd;
            nd.pos = {(i + 0.5), 0.0};
            nd.mass = 1.0;
            nd.inertia = 1.0 / 6.0;
            solver.addNode(nd);
        }
        for (int i = 0; i < nBodies; ++i) {
            RigidBond2D b;
            b.bodyA = (i == 0) ? -1 : (i - 1);
            b.bodyB = i;
            b.rA = (i == 0) ? Vec2{0.0, 0.0} : Vec2{0.5, 0.0};
            b.rB = {-0.5, 0.0};
            b.localNormalA = {1.0, 0.0};
            b.strength.tensileLimit = 1e6;
            b.strength.shearLimit = 1e6;
            b.strength.bendingLimit = 1e6;
            solver.addBond(b);
        }
        // Warm up
        solver.clearExternalLoads();
        solver.addGravity({0.0, -9.81});
        solver.step(1.0 / 60.0);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            solver.clearExternalLoads();
            solver.addGravity({0.0, -9.81});
            solver.step(1.0 / 60.0);
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    };

    auto benchGrid = [](int rows, int cols, int iters, bool refactorEachStep) -> double {
        const int nBodies = rows * cols;
        BondFractureConfig cfg;
        cfg.minOverloadSteps = 999999;
        BondClusterSolver2D solver(cfg);
        solver.reserve(nBodies, nBodies * 3);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                BondNode2D nd;
                nd.pos = {static_cast<double>(c), static_cast<double>(r + 1)};
                nd.mass = 1.0;
                nd.inertia = 1.0 / 6.0;
                solver.addNode(nd);
            }
        }
        auto id = [&](int r, int c) { return r * cols + c; };
        for (int c = 0; c < cols; ++c) {
            RigidBond2D b;
            b.bodyA = -1; b.bodyB = id(0, c);
            b.rA = {static_cast<double>(c), 0.5}; b.rB = {0.0, -0.5};
            b.localNormalA = {0.0, 1.0};
            b.strength.tensileLimit = 1e6; b.strength.shearLimit = 1e6; b.strength.bendingLimit = 1e6;
            solver.addBond(b);
        }
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (c + 1 < cols) {
                    RigidBond2D b;
                    b.bodyA = id(r, c); b.bodyB = id(r, c + 1);
                    b.rA = {0.5, 0.0}; b.rB = {-0.5, 0.0};
                    b.localNormalA = {1.0, 0.0};
                    b.strength.tensileLimit = 1e6; b.strength.shearLimit = 1e6; b.strength.bendingLimit = 1e6;
                    solver.addBond(b);
                }
                if (r + 1 < rows) {
                    RigidBond2D b;
                    b.bodyA = id(r, c); b.bodyB = id(r + 1, c);
                    b.rA = {0.0, 0.5}; b.rB = {0.0, -0.5};
                    b.localNormalA = {0.0, 1.0};
                    b.strength.tensileLimit = 1e6; b.strength.shearLimit = 1e6; b.strength.bendingLimit = 1e6;
                    solver.addBond(b);
                }
            }
        }
        solver.clearExternalLoads();
        solver.addGravity({0.0, -9.81});
        solver.step(1.0 / 60.0);

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            if (refactorEachStep) solver.invalidateTopology();
            solver.clearExternalLoads();
            solver.addGravity({0.0, -9.81});
            solver.step(1.0 / 60.0);
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    };

    const double chain16 = benchChain(16, 2000);
    const double chain32 = benchChain(32, 2000);
    const double chain64 = benchChain(64, 2000);

    const double grid16Solve  = benchGrid(4, 4, 2000, false);
    const double grid32Solve  = benchGrid(4, 8, 1000, false);
    const double grid64Solve  = benchGrid(8, 8, 500,  false);

    const double grid16Factor = benchGrid(4, 4, 200, true);
    const double grid32Factor = benchGrid(4, 8, 100, true);
    const double grid64Factor = benchGrid(8, 8, 40,  true);

    std::cout << "  Tree chain (16 / 32 / 64 bodies) steady solve: "
              << fmtDouble(chain16, 2) << " / " << fmtDouble(chain32, 2) << " / " << fmtDouble(chain64, 2) << " us/step\n";
    std::cout << "  2D cyclic grid (16 / 32 / 64 bodies) cached solve: "
              << fmtDouble(grid16Solve, 2) << " / " << fmtDouble(grid32Solve, 2) << " / " << fmtDouble(grid64Solve, 2) << " us/step\n";
    std::cout << "  2D cyclic grid (16 / 32 / 64 bodies) full re-factor+solve: "
              << fmtDouble(grid16Factor, 2) << " / " << fmtDouble(grid32Factor, 2) << " / " << fmtDouble(grid64Factor, 2) << " us/step\n";

    t.check("64-body tree solve well under 0.5 ms budget", chain64 < 500.0,
            fmtDouble(chain64, 2) + " us");
    t.check("64-body cyclic grid cached solve well under 0.5 ms budget", grid64Solve < 500.0,
            fmtDouble(grid64Solve, 2) + " us");
}


void testMovedBodyRefactorsCachedGeometry(TestSuite& t) {
    // Same 2x2 cyclic frame as testCyclicCoreEquilibrium. After the factors are cached,
    // one body translates and rotates, which changes bond lever arms. The cached solve
    // must rebuild and match an explicitly invalidated solve.
    auto build = [](BondClusterSolver2D& solver) {
        const Vec2 pos[4] = {{0.0, 1.0}, {2.0, 1.0}, {0.0, 2.0}, {2.0, 2.0}};
        for (int i = 0; i < 4; ++i) {
            BondNode2D nd;
            nd.pos = pos[i];
            nd.mass = 2.0;
            nd.inertia = 0.5;
            solver.addNode(nd);
        }
        auto addFrameBond = [&](int a, int b, Vec2 pWorld, Vec2 n) {
            RigidBond2D bond;
            bond.bodyA = a;
            bond.bodyB = b;
            bond.rA = (a >= 0) ? (pWorld - pos[a]) : pWorld;
            bond.rB = (b >= 0) ? (pWorld - pos[b]) : pWorld;
            bond.localNormalA = n;
            bond.strength.tensileLimit = 1.0e6;
            bond.strength.compressiveLimit = 1.0e6;
            bond.strength.shearLimit = 1.0e6;
            bond.strength.bendingLimit = 1.0e6;
            bond.stiffness = 1000.0;
            solver.addBond(bond);
        };
        addFrameBond(-1, 0, {0.0, 0.5}, {0.0, 1.0});
        addFrameBond(-1, 1, {2.0, 0.5}, {0.0, 1.0});
        addFrameBond(0, 1,  {1.0, 1.0}, {1.0, 0.0});
        addFrameBond(0, 2,  {0.0, 1.5}, {0.0, 1.0});
        addFrameBond(1, 3,  {2.0, 1.5}, {0.0, 1.0});
        addFrameBond(2, 3,  {1.0, 2.0}, {1.0, 0.0});
    };
    auto load = [](BondClusterSolver2D& solver) {
        solver.clearExternalLoads();
        solver.addGravity({0.0, -10.0});
        solver.addBodyForce(2, {15.0, 0.0}, 0.0);
    };

    BondFractureConfig cfg;
    cfg.minOverloadSteps = 100;
    BondClusterSolver2D solver(cfg);
    solver.reserve(8, 12);
    build(solver);

    load(solver);
    solver.step(1.0 / 60.0);
    load(solver);
    solver.step(1.0 / 60.0);
    t.check("Stationary cyclic cluster keeps cached LDL^T factors",
            solver.lastStats().factorizationsDone == 0,
            "factorizations=" + std::to_string(solver.lastStats().factorizationsDone));

    // Move the top-right body relative to the others (translation + rotation).
    solver.node(3).pos = {2.35, 2.20};
    solver.node(3).angle = 0.45;

    gAllocCount = 0;
    gTrackAllocs = true;
    load(solver);
    solver.step(1.0 / 60.0);
    gTrackAllocs = false;
    const size_t movedAllocs = gAllocCount;
    const int movedFactors = solver.lastStats().factorizationsDone;

    std::vector<CrossSectionWrench2D> moved;
    for (int e = 0; e < solver.bondCount(); ++e) moved.push_back(solver.bond(e).lastWrench);

    solver.invalidateTopology();
    load(solver);
    solver.step(1.0 / 60.0);
    double maxDiff = 0.0;
    for (int e = 0; e < solver.bondCount(); ++e) {
        const auto& w = solver.bond(e).lastWrench;
        maxDiff = std::max(maxDiff, std::abs(w.fx - moved[static_cast<size_t>(e)].fx));
        maxDiff = std::max(maxDiff, std::abs(w.fy - moved[static_cast<size_t>(e)].fy));
        maxDiff = std::max(maxDiff, std::abs(w.tau - moved[static_cast<size_t>(e)].tau));
    }
    t.check("Moved body rebuilds cached factors", movedFactors >= 1,
            "factorizations=" + std::to_string(movedFactors));
    t.check("Moved-body wrenches match invalidateTopology() rebuild (< 1e-6)",
            maxDiff < 1e-6, "maxDiff=" + fmtDouble(maxDiff, 12));
    t.check("Geometry-driven refactorization allocates nothing on the hot path",
            movedAllocs == 0, "allocs=" + std::to_string(movedAllocs));

    // After the rebuild, an unchanged pose must hit the cache again.
    load(solver);
    solver.step(1.0 / 60.0);
    t.check("After rebuild, stationary moved pose reuses the new factors",
            solver.lastStats().factorizationsDone == 0,
            "factorizations=" + std::to_string(solver.lastStats().factorizationsDone));

    // syncNodesFromRigidBodies must notice the same relative motion.
    std::vector<RigidBody2D> bodies(4);
    for (int i = 0; i < 4; ++i) {
        bodies[static_cast<size_t>(i)] = RigidBody2D::makeBox(0.4, 0.4, 1.0, 0.0, 0.0);
        bodies[static_cast<size_t>(i)].x = solver.node(i).pos.x;
        bodies[static_cast<size_t>(i)].y = solver.node(i).pos.y;
        bodies[static_cast<size_t>(i)].th = solver.node(i).angle;
        bodies[static_cast<size_t>(i)].isStatic = false;
    }
    solver.syncNodesFromRigidBodies(bodies);
    load(solver);
    solver.step(1.0 / 60.0);
    const int syncSame = solver.lastStats().factorizationsDone;
    bodies[2].x += 0.25;
    bodies[2].th -= 0.3;
    solver.syncNodesFromRigidBodies(bodies);
    load(solver);
    solver.step(1.0 / 60.0);
    t.check("syncNodesFromRigidBodies keeps cache when poses are unchanged", syncSame == 0,
            "factorizations=" + std::to_string(syncSame));
    t.check("syncNodesFromRigidBodies invalidates cache after relative motion",
            solver.lastStats().factorizationsDone >= 1,
            "factorizations=" + std::to_string(solver.lastStats().factorizationsDone));
}

} // namespace

int main() {
    TestSuite t("bond_fracture");
    testYieldCriteria2D(t);
    testYieldCriteria3D(t);
    testCantileverBendingFracture(t);
    testHangingPendantWeakestBond(t);
    testCyclicCoreEquilibrium(t);
    testMovedBodyRefactorsCachedGeometry(t);
    testSpikeImmunityAndImpactOverride(t);
    testRigidBodyAndJointIntegration(t);
    testDeterminismAndZeroAlloc(t);
    runBenchmarks(t);

    std::cout << "\nSummary: " << t.passedCount() << "/" << t.totalCount() << " passed\n";
    return t.allPassed() ? 0 : 1;
}
