#include "mphys/rigid_body.hpp"
#include "mphys/solvers.hpp"
#include "mphys/test_framework.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace mphys;

namespace {

constexpr double kDt = 1.0 / 60.0;

std::vector<std::unique_ptr<ISolver>> makeSolvers() {
    std::vector<std::unique_ptr<ISolver>> v;
    v.push_back(std::make_unique<PGSSolver>(20));
    v.push_back(std::make_unique<TGSSolver>(4, 2));
    v.push_back(std::make_unique<XPBDSolver>(8, 1));
    v.push_back(std::make_unique<AVBDSolver>(4, 2));
    return v;
}

struct HangScene {
    std::vector<RigidBody2D> bodies;
    std::vector<RevoluteJoint2D> joints;
    std::vector<std::pair<int, int>> ignore;
};

// Static world anchor at (0, 0); box of given mass hangs from its top-center,
// optionally offset sideways so the joint also carries a torque transient.
HangScene makeHanging(double mass, double sideways = 0.0) {
    HangScene sc;
    const double density = mass; // 1 x 1 box
    RigidBody2D b = RigidBody2D::makeBox(1.0, 1.0, density, sideways, -0.5, 0.0);
    sc.bodies.push_back(b);
    RevoluteJoint2D j;
    j.bodyA = -1;
    j.bodyB = 0;
    j.rA = {0.0, 0.0};
    j.rB = {-sideways, 0.5};
    sc.joints.push_back(j);
    return sc;
}

// Two dynamic boxes linked by a revolute joint, both moving and spinning.
HangScene makePair() {
    HangScene sc;
    RigidBody2D a = RigidBody2D::makeBox(1.0, 0.6, 2.0, -0.5, 0.0, 0.3);
    RigidBody2D b = RigidBody2D::makeBox(0.8, 0.8, 1.5, 0.45, 0.1, -0.2);
    a.vx = 1.5; a.vy = -0.7; a.w = 2.0;
    b.vx = -0.4; b.vy = 0.9; b.w = -1.3;
    sc.bodies.push_back(a);
    sc.bodies.push_back(b);
    RevoluteJoint2D j;
    j.bodyA = 0;
    j.bodyB = 1;
    j.rA = {0.5, 0.0};
    j.rB = {-0.4, 0.0};
    sc.joints.push_back(j);
    sc.ignore.push_back({0, 1});
    return sc;
}

struct Momentum {
    double px = 0.0, py = 0.0, L = 0.0;
};

Momentum totalMomentum(const std::vector<RigidBody2D>& bodies) {
    Momentum m;
    for (const auto& b : bodies) {
        if (b.isStatic) continue;
        m.px += b.m * b.vx;
        m.py += b.m * b.vy;
        m.L += b.I * b.w + b.m * (b.x * b.vy - b.y * b.vx);
    }
    return m;
}

double weight(const RigidBody2D& b, const ISolver& s) {
    return b.m * s.gravity().len();
}

} // namespace

int main() {
    TestSuite t("breakable_joints");

    // 1. Static hanging body: measured joint force ~= m * |g|.
    for (auto& solver : makeSolvers()) {
        HangScene sc = makeHanging(2.0);
        for (int i = 0; i < 240; ++i) solver->step(sc.bodies, sc.joints, sc.ignore, kDt);
        const double W = weight(sc.bodies[0], *solver);
        const double F = sc.joints[0].lastForce;
        const double rel = std::abs(F - W) / W;
        t.check(solver->name() + " hanging force ~= weight", rel < 0.02,
                "F=" + fmtDouble(F, 5) + " W=" + fmtDouble(W, 5) + " relErr=" + fmtDouble(rel * 100.0, 3) + "%");
        t.check(solver->name() + " default joint stays intact", !sc.joints[0].broken && !sc.joints[0].breakable,
                "broken=" + std::to_string(sc.joints[0].broken));
    }

    // 2a. Threshold slightly above weight -> does not break.
    for (auto& solver : makeSolvers()) {
        HangScene sc = makeHanging(2.0);
        const double W = weight(sc.bodies[0], *solver);
        // Let the solver settle first (AVBD's dual force ramps up over the first steps),
        // then arm the threshold slightly above the static weight.
        for (int i = 0; i < 120; ++i) solver->step(sc.bodies, sc.joints, sc.ignore, kDt);
        sc.joints[0].breakable = true;
        sc.joints[0].breakForce = 1.05 * W;
        for (int i = 0; i < 300; ++i) solver->step(sc.bodies, sc.joints, sc.ignore, kDt);
        t.check(solver->name() + " threshold 1.05*W does not break", !sc.joints[0].broken,
                "lastForce=" + fmtDouble(sc.joints[0].lastForce, 4) + " ratio=" + fmtDouble(sc.joints[0].stressRatio(), 4));
    }

    // 2b. Threshold slightly below weight -> breaks.
    for (auto& solver : makeSolvers()) {
        HangScene sc = makeHanging(2.0);
        const double W = weight(sc.bodies[0], *solver);
        for (int i = 0; i < 120; ++i) solver->step(sc.bodies, sc.joints, sc.ignore, kDt);
        sc.joints[0].breakable = true;
        sc.joints[0].breakForce = 0.95 * W;
        int breakStep = -1;
        for (int i = 0; i < 300; ++i) {
            solver->step(sc.bodies, sc.joints, sc.ignore, kDt);
            if (sc.joints[0].broken) { breakStep = i; break; }
        }
        const double yAtBreak = sc.bodies[0].y;
        for (int i = 0; i < 30; ++i) solver->step(sc.bodies, sc.joints, sc.ignore, kDt);
        t.check(solver->name() + " threshold 0.95*W breaks", breakStep >= 0,
                "breakStep=" + std::to_string(breakStep));
        t.check(solver->name() + " broken body falls afterwards", sc.bodies[0].y < yAtBreak - 0.05 && sc.joints[0].lastForce == 0.0,
                "dy=" + fmtDouble(sc.bodies[0].y - yAtBreak, 4));
    }

    // 2c. breakable == false ignores a low threshold; breakForce <= 0 is unbreakable.
    for (auto& solver : makeSolvers()) {
        HangScene a = makeHanging(2.0);
        a.joints[0].breakable = false;
        a.joints[0].breakForce = 0.1;
        HangScene b = makeHanging(2.0);
        b.joints[0].breakable = true;
        b.joints[0].breakForce = 0.0;
        for (int i = 0; i < 120; ++i) {
            solver->step(a.bodies, a.joints, a.ignore, kDt);
            solver->step(b.bodies, b.joints, b.ignore, kDt);
        }
        t.check(solver->name() + " disabled / non-positive threshold never breaks",
                !a.joints[0].broken && !b.joints[0].broken,
                "ratioA=" + fmtDouble(a.joints[0].stressRatio(), 3));
    }

    // 2d. Consecutive-step option: a single-step spike must not break when N > 1,
    //     sustained overload must break on exactly the N-th consecutive step.
    for (auto& solver : makeSolvers()) {
        // Sustained overload.
        HangScene sc = makeHanging(2.0);
        const double W = weight(sc.bodies[0], *solver);
        for (int i = 0; i < 120; ++i) solver->step(sc.bodies, sc.joints, sc.ignore, kDt);
        sc.joints[0].breakable = true;
        sc.joints[0].breakForce = 0.5 * W;
        sc.joints[0].breakStepsRequired = 5;
        int over = 0;
        int breakStep = -1;
        int overAtBreak = -1;
        for (int i = 0; i < 200; ++i) {
            solver->step(sc.bodies, sc.joints, sc.ignore, kDt);
            if (sc.joints[0].broken) { breakStep = i; overAtBreak = sc.joints[0].breakOverSteps; break; }
            if (sc.joints[0].lastForce > sc.joints[0].breakForce) ++over;
        }
        t.check(solver->name() + " sustained overload breaks after 5 consecutive steps",
                breakStep >= 0 && over == 4 && overAtBreak == 5,
                "breakStep=" + std::to_string(breakStep) + " stepsOverBefore=" + std::to_string(over) +
                " counter=" + std::to_string(overAtBreak));

        // Transient spike: drop the hanging body from a sideways offset is not a spike.
        // Instead apply an impulsive downward velocity for impact loading, with N large,
        // and a threshold between the static weight and the impact peak.
        HangScene sp = makeHanging(2.0);
        sp.joints[0].breakable = true;
        sp.joints[0].breakForce = 1.5 * W;
        sp.joints[0].breakStepsRequired = 1000000; // never break; just observe the counter
        for (int i = 0; i < 180; ++i) solver->step(sp.bodies, sp.joints, sp.ignore, kDt);
        sp.bodies[0].vy -= 3.0; // downward kick
        int spikeSteps = 0;
        int maxCounter = 0;
        bool counterReset = false;
        for (int i = 0; i < 240; ++i) {
            solver->step(sp.bodies, sp.joints, sp.ignore, kDt);
            if (sp.joints[0].lastForce > sp.joints[0].breakForce) ++spikeSteps;
            maxCounter = std::max(maxCounter, sp.joints[0].breakOverSteps);
            if (maxCounter > 0 && sp.joints[0].breakOverSteps == 0) counterReset = true;
        }
        t.check(solver->name() + " impact spike overloads briefly then counter resets",
                spikeSteps > 0 && maxCounter >= 1 && counterReset && !sp.joints[0].broken,
                "spikeSteps=" + std::to_string(spikeSteps) + " maxCounter=" + std::to_string(maxCounter));

        // Same spike with required = maxCounter + 1 -> survives; required = 1 -> breaks.
        auto runSpike = [&](int required) {
            auto s2 = makeSolvers();
            ISolver* sv = nullptr;
            for (auto& c : s2) if (c->name() == solver->name()) sv = c.get();
            HangScene q = makeHanging(2.0);
            q.joints[0].breakable = true;
            q.joints[0].breakForce = 1.5 * W;
            q.joints[0].breakStepsRequired = required;
            for (int i = 0; i < 180; ++i) sv->step(q.bodies, q.joints, q.ignore, kDt);
            q.bodies[0].vy -= 3.0;
            for (int i = 0; i < 240; ++i) sv->step(q.bodies, q.joints, q.ignore, kDt);
            return q.joints[0].broken;
        };
        const bool brokeWithMargin = runSpike(maxCounter + 1);
        const bool brokeImmediate = runSpike(1);
        t.check(solver->name() + " spike breaks only if it lasts breakStepsRequired steps",
                !brokeWithMargin && brokeImmediate,
                "required=" + std::to_string(maxCounter + 1) + " broken=" + std::to_string(brokeWithMargin) +
                " required=1 broken=" + std::to_string(brokeImmediate));
    }

    // 3. Conservation: on the step a joint breaks, both bodies keep their velocities.
    //    Compare against an identical twin whose joint is unbreakable.
    for (auto& solver : makeSolvers()) {
        auto solversB = makeSolvers();
        ISolver* twin = nullptr;
        for (auto& c : solversB) if (c->name() == solver->name()) twin = c.get();

        HangScene br = makePair();
        HangScene un = makePair();
        br.joints[0].breakable = true;
        br.joints[0].breakForce = 1e-6; // breaks on the first loaded step
        un.joints[0].breakable = false;

        int breakStep = -1;
        double maxVelDiff = 0.0;
        double dP = 0.0, dL = 0.0;
        Momentum before{}, after{};
        for (int i = 0; i < 60; ++i) {
            solver->step(br.bodies, br.joints, br.ignore, kDt);
            twin->step(un.bodies, un.joints, un.ignore, kDt);
            if (br.joints[0].broken) {
                breakStep = i;
                before = totalMomentum(un.bodies);
                after = totalMomentum(br.bodies);
                for (size_t k = 0; k < br.bodies.size(); ++k) {
                    maxVelDiff = std::max(maxVelDiff, std::abs(br.bodies[k].vx - un.bodies[k].vx));
                    maxVelDiff = std::max(maxVelDiff, std::abs(br.bodies[k].vy - un.bodies[k].vy));
                    maxVelDiff = std::max(maxVelDiff, std::abs(br.bodies[k].w - un.bodies[k].w));
                }
                dP = std::hypot(after.px - before.px, after.py - before.py);
                dL = std::abs(after.L - before.L);
                break;
            }
        }
        t.check(solver->name() + " pair joint breaks under load", breakStep >= 0, "breakStep=" + std::to_string(breakStep));
        t.check(solver->name() + " break adds zero impulse (velocities identical to unbroken twin)",
                breakStep >= 0 && maxVelDiff == 0.0,
                "maxVelDiff=" + fmtDouble(maxVelDiff, 12));
        t.check(solver->name() + " linear & angular momentum unchanged by break",
                breakStep >= 0 && dP <= 1e-12 && dL <= 1e-12,
                "dP=" + fmtDouble(dP, 14) + " dL=" + fmtDouble(dL, 14) +
                " P=(" + fmtDouble(after.px, 6) + "," + fmtDouble(after.py, 6) + ") L=" + fmtDouble(after.L, 6));

        // Afterwards the broken joint must stop acting: the twin stays linked.
        for (int i = 0; i < 30; ++i) {
            solver->step(br.bodies, br.joints, br.ignore, kDt);
            twin->step(un.bodies, un.joints, un.ignore, kDt);
        }
        const double sepBroken = br.joints[0].error(br.bodies).len();
        const double sepTwin = un.joints[0].error(un.bodies).len();
        t.check(solver->name() + " broken joint is no longer solved", sepBroken > 0.05 && sepTwin < 0.05,
                "sepBroken=" + fmtDouble(sepBroken, 4) + " sepTwin=" + fmtDouble(sepTwin, 4));
    }

    // 4. Stress ratio tracks load monotonically (mass ramp) and is usable for color mapping.
    for (auto& solver : makeSolvers()) {
        double prev = -1.0;
        bool mono = true;
        std::string detail;
        for (double mass : {0.5, 1.0, 1.5, 2.0, 2.5}) {
            HangScene sc = makeHanging(mass);
            sc.joints[0].breakForce = 40.0; // above the heaviest weight (2.5 * 10); readout only
            for (int i = 0; i < 240; ++i) solver->step(sc.bodies, sc.joints, sc.ignore, kDt);
            const double r = sc.joints[0].stressRatio();
            const double expect = weight(sc.bodies[0], *solver) / 40.0;
            if (!(r > prev) || std::abs(r - expect) > 0.03) mono = false;
            prev = r;
            detail += fmtDouble(r, 4) + " ";
        }
        t.check(solver->name() + " stressRatio increases monotonically with load", mono, "ratios: " + detail);

        RevoluteJoint2D unset;
        t.check(solver->name() + " stressRatio is 0 without a threshold", unset.stressRatio() == 0.0);
    }

    std::cout << "breakable_joints: " << t.passedCount() << "/" << t.totalCount() << " passed\n";
    return t.allPassed() ? 0 : 1;
}
