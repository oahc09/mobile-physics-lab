#pragma once

#include "mphys/broadphase.hpp"
#include "mphys/collision3d.hpp"
#include "mphys/math3d.hpp"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <cstdint>
#include <type_traits>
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
// CPU topology (big.LITTLE aware)
// ============================================================================
struct CpuTopology {
    int logicalCores = 1;
    int performanceCores = 1;     // cores whose capacity is close to the fastest core
    int efficiencyCores = 0;
    bool heterogeneous = false;
    std::vector<int> performanceCpuIds;
    std::vector<int> efficiencyCpuIds;
};

// Reads cpu_capacity or cpuinfo_max_freq from sysfs when available.
CpuTopology detectCpuTopology();
// Classifies a list of per-core capacities (exposed for tests and custom platforms).
CpuTopology classifyCpuTopology(const std::vector<long>& capacities);

// ============================================================================
// WorkerPool: persistent workers, lock-free chunk stealing, adaptive inline
// threshold and big.LITTLE-aware sizing. Dispatch performs no heap allocation.
// ============================================================================
struct WorkerPoolConfig {
    int threads = 0;                  // total threads including the caller; 0 = auto
    int maxAutoThreads = 4;           // cap for the automatic big.LITTLE choice
    bool preferPerformanceCores = true;
    bool pinToPerformanceCores = false;
    int minParallelItems = 64;        // below this, run inline on the caller
    bool adaptive = true;             // learn per-call-site cost and skip costly wakeups
    double wakeupCostUs = 20.0;       // estimated cost of waking the workers
    int spinIterations = 4000;        // short spin before sleeping on the condition variable
};

struct ParallelForOptions {
    int grain = 0;        // chunk size; 0 = automatic
    int minItems = -1;    // override minParallelItems for this call
    bool force = false;   // bypass the inline threshold
};

class WorkerPool {
public:
    explicit WorkerPool(const WorkerPoolConfig& cfg = {});
    ~WorkerPool();
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    int threadCount() const { return static_cast<int>(workers_.size()) + 1; }
    const CpuTopology& topology() const { return topo_; }

    // fn(begin, end) over disjoint chunks of [0, count).
    template <class F>
    void parallelFor(int count, F&& fn, const ParallelForOptions& opt = {}) {
        using Fn = typename std::remove_reference<F>::type;
        auto tramp = [](void* ctx, int b, int e) { (*static_cast<Fn*>(ctx))(b, e); };
        dispatch(count, tramp, const_cast<void*>(static_cast<const void*>(&fn)), opt);
    }
    // fn(i) for each i in [0, count).
    template <class F>
    void parallelForEach(int count, F&& fn, const ParallelForOptions& opt = {}) {
        parallelFor(count, [&fn](int b, int e) { for (int i = b; i < e; ++i) fn(i); }, opt);
    }

    long long parallelDispatches() const { return parallelDispatches_; }
    long long inlineDispatches() const { return inlineDispatches_; }
    void setMinParallelItems(int n) { cfg_.minParallelItems = n; }
    void setAdaptive(bool on) { cfg_.adaptive = on; }

private:
    using Trampoline = void (*)(void*, int, int);
    struct CostEntry { Trampoline key = nullptr; double nsPerItem = 0.0; };

    void dispatch(int count, Trampoline fn, void* ctx, const ParallelForOptions& opt);
    void workerLoop(int idx);
    void runChunks();
    CostEntry& costFor(Trampoline fn);

    WorkerPoolConfig cfg_;
    CpuTopology topo_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cvStart_;
    std::condition_variable cvDone_;
    std::atomic<uint32_t> generation_{0};
    // Low 16 bits: workers inside the current job. Bit 16: job open for joining.
    std::atomic<uint32_t> joinState_{0};
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<int> next_{0};
    Trampoline fn_ = nullptr;
    void* ctx_ = nullptr;
    int count_ = 0;
    int chunk_ = 1;
    CostEntry costs_[16];
    int costNext_ = 0;
    long long parallelDispatches_ = 0;
    long long inlineDispatches_ = 0;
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
    void applyForce(int bodyIdx, const Vec3& force, double dt);
    void wakeBody(int bodyIdx);
    int narrowphaseCount() const { return lastNarrowphase_; }
    int skippedNarrowphaseCount() const { return lastSkippedNarrowphase_; }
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
    int lastNarrowphase_ = 0;
    int lastSkippedNarrowphase_ = 0;
    std::vector<AABB3D> boxes_;
    std::vector<BroadphasePair> pairs_;
    std::vector<PairContact> prevContacts_;
    bool havePrevContacts_ = false;
    FrameArena arena_;
};

} // namespace mphys
