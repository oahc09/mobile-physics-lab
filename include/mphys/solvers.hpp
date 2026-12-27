#pragma once

#include "mphys/frame_arena.hpp"
#include "mphys/rigid_body.hpp"
#include "mphys/physics_events.hpp"
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace mphys {

// 2D island sleeping configuration (supported by primary solver TGSSolver).
struct SleepConfig2D {
    bool enabled = false;             // false by default so legacy benchmarks are unchanged
    double linearVelThreshold = 0.08; // m/s
    double angularVelThreshold = 0.12;// rad/s
    double timeToSleep = 0.5;         // seconds below threshold before island sleeps
    double wakeGravityDelta = 0.5;    // m/s^2 gravity change that wakes all bodies
};

// Reusable open-addressing warm-start contact cache (zero heap allocation after reserve/warm-up).
class FlatContactCache {
public:
    void reserve(size_t minEntries);
    void clear();
    bool find(int a, int b, uint32_t feat, double& outPn, double& outPt) const;
    void insert(int a, int b, uint32_t feat, double Pn, double Pt);
    size_t capacity() const { return table_.size(); }

private:
    struct Entry {
        uint64_t key = 0;
        uint32_t gen = 0;
        double Pn = 0.0;
        double Pt = 0.0;
    };

    static uint64_t makeKey(int a, int b, uint32_t feat);
    static size_t hashKey(uint64_t k);
    void rehash(size_t newCap);

    std::vector<Entry> table_;
    size_t count_ = 0;
    uint32_t gen_ = 1;
};

class ISolver {
public:
    virtual ~ISolver() = default;
    virtual std::string name() const = 0;
    virtual void step(std::vector<RigidBody2D>& bodies,
                      std::vector<RevoluteJoint2D>& joints,
                      const std::vector<std::pair<int, int>>& ignorePairs,
                      double dt) = 0;

    void setGravity(const Vec2& g) { gravity_ = g; }
    Vec2 gravity() const { return gravity_; }

    // Optional physics event sink (B5). nullptr (default) = no events, no overhead.
    // JointBreak events are emitted by every solver; ContactBegin and sleep/wake
    // events are emitted by TGSSolver (the primary 2D solver).
    void setEventBuffer(PhysicsEventBuffer* sink) { events_ = sink; }
    PhysicsEventBuffer* eventBuffer() const { return events_; }

protected:
    Vec2 gravity_{0.0, kGravity};
    PhysicsEventBuffer* events_ = nullptr;
};

// 1. PGS (Sequential Impulses + Baumgarte + Warm Start)
// Note: Benchmark/reference solver. Supports all 2D shapes & runtime 2D gravity,
// does NOT implement island sleeping or zero-allocation contact caching (use TGSSolver).
class PGSSolver final : public ISolver {
public:
    explicit PGSSolver(int iters = 8) : iters_(iters) {}
    std::string name() const override { return "PGS (1x" + std::to_string(iters_) + ")"; }
    void step(std::vector<RigidBody2D>& bodies,
              std::vector<RevoluteJoint2D>& joints,
              const std::vector<std::pair<int, int>>& ignorePairs,
              double dt) override;

private:
    struct CacheKey {
        int a, b;
        uint32_t feat;
        bool operator<(const CacheKey& o) const {
            if (a != o.a) return a < o.a;
            if (b != o.b) return b < o.b;
            return feat < o.feat;
        }
    };
    int iters_;
    std::map<CacheKey, std::pair<double, double>> cache_;
};

// 2. TGS Soft Step (Box2D v3 style sub-stepped soft constraints)
// Primary full-featured 2D solver: supports Box/Circle/RoundedRect, runtime 2D gravity,
// Sweep-and-Prune Broadphase2D, reusable zero-allocation contact/cache buffers,
// per-body friction/restitution/damping, and 2D island sleeping.
class TGSSolver final : public ISolver {
public:
    TGSSolver(int substeps = 4, int iters = 2,
              double hertz = 30.0, double zeta = 10.0, bool relax = false)
        : substeps_(substeps), iters_(iters), hertz_(hertz), zeta_(zeta), relax_(relax) {}
    std::string name() const override {
        return "TGS Soft (" + std::to_string(substeps_) + "x" + std::to_string(iters_) + ")";
    }

    // Pre-allocate internal buffers so subsequent step() calls do zero heap allocations.
    void reserve(size_t maxBodies, size_t maxContacts = 0);

    void setSleepConfig(const SleepConfig2D& cfg) { sleepCfg_ = cfg; }
    const SleepConfig2D& sleepConfig() const { return sleepCfg_; }

    void setUseBroadphase(bool on) { useBroadphase_ = on; }
    bool useBroadphase() const { return useBroadphase_; }

    void wakeAll(std::vector<RigidBody2D>& bodies);
    void wakeBody(std::vector<RigidBody2D>& bodies, int idx);
    // External impulse / force: wakes the body's island, then changes its velocity.
    void applyBodyImpulse(std::vector<RigidBody2D>& bodies, int idx, const Vec2& impulse, double angularImpulse = 0.0);
    void applyBodyForce(std::vector<RigidBody2D>& bodies, int idx, const Vec2& force, double dt, double torque = 0.0);

    // Runtime solver budget (used by PhysicsLODManager); clamped to >= 1.
    void setSolverBudget(int substeps, int iters) {
        substeps_ = substeps > 0 ? substeps : 1;
        iters_ = iters > 0 ? iters : 1;
    }
    int substeps() const { return substeps_; }
    int iterations() const { return iters_; }
    const FrameArena& frameArena() const { return arena_; }
    static bool allAsleep(const std::vector<RigidBody2D>& bodies);

    size_t lastContactCount() const { return contacts_.size(); }

    void step(std::vector<RigidBody2D>& bodies,
              std::vector<RevoluteJoint2D>& joints,
              const std::vector<std::pair<int, int>>& ignorePairs,
              double dt) override;

private:
    int ufFind(int x);
    void ufUnite(int a, int b);

    int substeps_;
    int iters_;
    double hertz_;
    double zeta_;
    bool relax_;

    bool useBroadphase_ = true;
    SleepConfig2D sleepCfg_{};
    Vec2 prevGravity_{0.0, kGravity};
    bool hasPrevGravity_ = false;

    Broadphase2D broadphase_;
    std::vector<Contact2D> contacts_;
    FlatContactCache cachePrev_;
    FlatContactCache cacheCurr_;

    // Per-step island-sleeping scratch lives in a reusable frame arena.
    FrameArena arena_;
    int* ufParent_ = nullptr;
};

// 3. XPBD Rigid Bodies (sub-stepped position solver + velocity-level Coulomb friction)
// Note: Benchmark/reference solver. Supports all 2D shapes & runtime 2D gravity,
// does NOT implement island sleeping or zero-allocation contact caching (use TGSSolver).
class XPBDSolver final : public ISolver {
public:
    XPBDSolver(int substeps = 8, int iters = 1)
        : substeps_(substeps), iters_(iters) {}
    std::string name() const override {
        return "XPBD (" + std::to_string(substeps_) + "x" + std::to_string(iters_) + ")";
    }
    void step(std::vector<RigidBody2D>& bodies,
              std::vector<RevoluteJoint2D>& joints,
              const std::vector<std::pair<int, int>>& ignorePairs,
              double dt) override;

private:
    void solveJoint(std::vector<RigidBody2D>& bodies, RevoluteJoint2D& j);
    void solveContact(std::vector<RigidBody2D>& bodies, Contact2D& c);

    int substeps_;
    int iters_;
    bool flip_ = false;
};

// 4. AVBD (Augmented Vertex Block Descent, serial Gauss-Seidel, dual beta & decay gamma)
// Note: Benchmark/reference solver. Supports all 2D shapes & runtime 2D gravity,
// does NOT implement island sleeping or zero-allocation contact caching (use TGSSolver).
class AVBDSolver final : public ISolver {
public:
    AVBDSolver(int substeps = 4, int iters = 2,
               double beta = 1e5, double alpha = 0.99, double gamma = 0.99, bool post = false)
        : substeps_(substeps), iters_(iters), beta_(beta), alpha_(alpha), gamma_(gamma), post_(post) {}
    std::string name() const override {
        return "AVBD (" + std::to_string(substeps_) + "x" + std::to_string(iters_) + ")";
    }
    void step(std::vector<RigidBody2D>& bodies,
              std::vector<RevoluteJoint2D>& joints,
              const std::vector<std::pair<int, int>>& ignorePairs,
              double dt) override;

private:
    struct AVBDContact {
        Vec2 rA, rB, n;
        uint32_t feat = 0;
        double pen[2] = {1.0, 1.0};
        double lam[2] = {0.0, 0.0};
        double JAn[3] = {0, 0, 0};
        double JBn[3] = {0, 0, 0};
        double JAt[3] = {0, 0, 0};
        double JBt[3] = {0, 0, 0};
        double C0[2] = {0, 0};
    };

    struct AVBDManifold {
        int idxA = -1;
        int idxB = -1;
        std::vector<AVBDContact> contacts;
        void initialize(const std::vector<RigidBody2D>& bodies, const std::vector<Contact2D>& raw);
    };

    void substep(std::vector<RigidBody2D>& bodies,
                 std::vector<RevoluteJoint2D>& joints,
                 const std::vector<std::pair<int, int>>& ignorePairs,
                 double dt);

    std::pair<double, double> manifoldC(const std::vector<RigidBody2D>& bodies,
                                        const AVBDManifold& m,
                                        const AVBDContact& c,
                                        double alpha) const;
    std::pair<double, double> jointC(const std::vector<RigidBody2D>& bodies,
                                     const RevoluteJoint2D& j,
                                     double alpha) const;

    int substeps_;
    int iters_;
    double beta_;
    double alpha_;
    double gamma_;
    bool post_;
    std::map<std::pair<int, int>, AVBDManifold> manifolds_;
};

// ---------------- Benchmark Scenes & Metrics ----------------

struct StackBenchResult {
    std::string solverName;
    double maxPen = 0.0;
    double finalPen = 0.0;
    double jitterRms = 0.0;
    double topDrop = 0.0;
    double finalMaxDx = 0.0;
    double finalMaxTiltDeg = 0.0;
    bool collapsed = false;
    double avgFrameMicros = 0.0;
};

struct ChainBenchResult {
    std::string solverName;
    double maxStretch = 0.0;
    double finalStretch = 0.0;
    double energyFinal = 0.0;
    double energyMax = 0.0;
    double energyMin = 0.0;
    double avgFrameMicros = 0.0;
};

std::vector<RigidBody2D> makeStackScene(bool heavyTop);
void makeChainScene(double tipMassRatio, int nLinks,
                    std::vector<RigidBody2D>& bodies,
                    std::vector<RevoluteJoint2D>& joints,
                    std::vector<std::pair<int, int>>& ignorePairs);

StackBenchResult runStackBench(ISolver& solver, bool heavyTop, int frames = 180, double dt = 1.0 / 60.0);
ChainBenchResult runChainBench(ISolver& solver, double tipMassRatio, int frames = 180, double dt = 1.0 / 60.0);

} // namespace mphys
