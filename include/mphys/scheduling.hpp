#pragma once

#include "mphys/broadphase.hpp"
#include "mphys/collision3d.hpp"
#include "mphys/math3d.hpp"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace mphys {

// ============================================================================
// Lightweight C++17 Multi-Core Thread Pool (zero external deps, Android Bionic safe)
// ============================================================================
class JobPool {
public:
    explicit JobPool(int numThreads = 0);
    ~JobPool();

    JobPool(const JobPool&) = delete;
    JobPool& operator=(const JobPool&) = delete;

    int threadCount() const { return static_cast<int>(workers_.size()); }

    // Execute fn(i) for i in [0, count) across worker threads + caller thread.
    void parallelFor(int count, const std::function<void(int)>& fn);

    // Execute fn(begin, end) over contiguous chunks of [0, count).
    void parallelForRange(int count, const std::function<void(int, int)>& fn);

private:
    void workerLoop(int workerIdx);

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cvStart_;
    std::condition_variable cvDone_;

    const std::function<void(int, int)>* currentTask_ = nullptr;
    int totalCount_ = 0;
    int chunkSize_ = 1;
    std::atomic<int> nextIndex_{0};
    int generation_ = 0;
    int activeWorkers_ = 0;
    bool stop_ = false;
};

// ============================================================================
// Island Builder (Union-Find / BFS) & Island Sleeping
// ============================================================================
struct IslandBody {
    Vec3 pos{0.0, 0.0, 0.0};
    Vec3 vel{0.0, 0.0, 0.0};
    Vec3 omega{0.0, 0.0, 0.0};
    Vec3 halfExtents{0.5, 0.5, 0.5};
    Quat rot = Quat::identity();
    double invMass = 1.0;
    Vec3 invInertiaBody{1.0, 1.0, 1.0};
    bool sleeping = false;
    double sleepTimer = 0.0;
    int islandId = -1;

    bool isStatic() const { return invMass <= 0.0; }
};

struct IslandEdge {
    int bodyA = -1;
    int bodyB = -1;
};

struct Island {
    int id = 0;
    std::vector<int> bodies;
    std::vector<int> edges;
    bool sleeping = false;
};

struct SleepConfig {
    double linVelThreshold = 0.08;
    double angVelThreshold = 0.08;
    double timeToSleep = 0.45;
};

std::vector<Island> buildIslands(const std::vector<IslandBody>& bodies,
                                 const std::vector<IslandEdge>& edges);

void updateIslandSleeping(std::vector<IslandBody>& bodies,
                          std::vector<Island>& islands,
                          double dt,
                          const SleepConfig& cfg = {});

// Complete 3D Rigid Body Island World combining DynamicBVH + Box-Box Manifold + Sleeping + JobPool
class IslandWorld3D {
public:
    explicit IslandWorld3D(int numThreads = 0);

    int addBox(const Vec3& pos, const Vec3& halfExtents, double mass, const Quat& rot = Quat::identity());
    void applyImpulse(int bodyIdx, const Vec3& velDelta);
    void step(double dt, int solverIters = 10, bool enableSleeping = true, bool parallelIslands = true);

    const std::vector<IslandBody>& bodies() const { return bodies_; }
    std::vector<IslandBody>& bodiesMut() { return bodies_; }
    const std::vector<Island>& islands() const { return islands_; }
    const DynamicBVH& bvh() const { return bvh_; }
    const std::vector<ContactManifold3D>& lastManifolds() const { return manifolds_; }

    int awakeBodyCount() const;
    int sleepingBodyCount() const;
    int solvedIslandCount() const { return lastSolvedIslands_; }

private:
    struct PairContact {
        int a = -1;
        int b = -1;
        ContactManifold3D manifold;
    };

    void solveIsland(const Island& isl, const std::vector<PairContact>& contacts, double dt, int iters);

    std::vector<IslandBody> bodies_;
    std::vector<Island> islands_;
    std::vector<ContactManifold3D> manifolds_;
    DynamicBVH bvh_{0.12};
    SleepConfig sleepCfg_;
    JobPool pool_;
    int lastSolvedIslands_ = 0;
};

} // namespace mphys
