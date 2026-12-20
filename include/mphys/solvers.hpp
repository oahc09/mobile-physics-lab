#pragma once

#include "mphys/rigid_body.hpp"
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace mphys {

class ISolver {
public:
    virtual ~ISolver() = default;
    virtual std::string name() const = 0;
    virtual void step(std::vector<RigidBody2D>& bodies,
                      std::vector<RevoluteJoint2D>& joints,
                      const std::vector<std::pair<int, int>>& ignorePairs,
                      double dt) = 0;
};

// 1. PGS (Sequential Impulses + Baumgarte + Warm Start)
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
class TGSSolver final : public ISolver {
public:
    TGSSolver(int substeps = 4, int iters = 2,
              double hertz = 30.0, double zeta = 10.0, bool relax = false)
        : substeps_(substeps), iters_(iters), hertz_(hertz), zeta_(zeta), relax_(relax) {}
    std::string name() const override {
        return "TGS Soft (" + std::to_string(substeps_) + "x" + std::to_string(iters_) + ")";
    }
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
    int substeps_;
    int iters_;
    double hertz_;
    double zeta_;
    bool relax_;
    std::map<CacheKey, std::pair<double, double>> cache_;
};

// 3. XPBD Rigid Bodies (sub-stepped position solver + velocity-level Coulomb friction)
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
