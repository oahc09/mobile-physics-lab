#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "mphys/scheduling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <queue>
#if defined(__linux__)
#include <sched.h>
#endif

namespace mphys {

// ============================================================================
// JobPool
// ============================================================================
JobPool::JobPool(int numThreads) {
    int n = numThreads;
    if (n <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        n = static_cast<int>(std::max(1u, std::min(4u, hc == 0 ? 2u : hc)));
    }
    int numWorkers = std::max(0, n - 1);
    workers_.reserve(static_cast<size_t>(numWorkers));
    for (int i = 0; i < numWorkers; ++i) {
        workers_.emplace_back(&JobPool::workerLoop, this, i);
    }
}

JobPool::~JobPool() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        stop_ = true;
        ++generation_;
    }
    cvStart_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void JobPool::workerLoop(int /*workerIdx*/) {
    int localGen = 0;
    while (true) {
        const std::function<void(int, int)>* task = nullptr;
        int count = 0;
        int chunk = 1;
        {
            std::unique_lock<std::mutex> lock(mtx_);
            cvStart_.wait(lock, [&] { return stop_ || generation_ != localGen; });
            if (stop_) return;
            localGen = generation_;
            task = currentTask_;
            count = totalCount_;
            chunk = chunkSize_;
        }

        while (true) {
            int begin = nextIndex_.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= count) break;
            int end = std::min(count, begin + chunk);
            (*task)(begin, end);
        }

        {
            std::lock_guard<std::mutex> lock(mtx_);
            --activeWorkers_;
            if (activeWorkers_ == 0) {
                cvDone_.notify_one();
            }
        }
    }
}

void JobPool::parallelForRange(int count, const std::function<void(int, int)>& fn) {
    if (count <= 0) return;
    if (workers_.empty() || count == 1) {
        fn(0, count);
        return;
    }

    int numTotalThreads = static_cast<int>(workers_.size()) + 1;
    int chunk = std::max(1, count / (numTotalThreads * 4));
    {
        std::lock_guard<std::mutex> lock(mtx_);
        currentTask_ = &fn;
        totalCount_ = count;
        chunkSize_ = chunk;
        nextIndex_.store(0, std::memory_order_relaxed);
        activeWorkers_ = static_cast<int>(workers_.size());
        ++generation_;
    }
    cvStart_.notify_all();

    // Caller thread also participates in work-stealing
    while (true) {
        int begin = nextIndex_.fetch_add(chunk, std::memory_order_relaxed);
        if (begin >= count) break;
        int end = std::min(count, begin + chunk);
        fn(begin, end);
    }

    std::unique_lock<std::mutex> lock(mtx_);
    cvDone_.wait(lock, [&] { return activeWorkers_ == 0; });
    currentTask_ = nullptr;
}

void JobPool::parallelFor(int count, const std::function<void(int)>& fn) {
    parallelForRange(count, [&](int begin, int end) {
        for (int i = begin; i < end; ++i) fn(i);
    });
}

// ============================================================================
// CPU topology
// ============================================================================
CpuTopology classifyCpuTopology(const std::vector<long>& capacities) {
    CpuTopology t;
    if (capacities.empty()) {
        t.performanceCpuIds.push_back(0);
        return t;
    }
    t.logicalCores = static_cast<int>(capacities.size());
    long hi = 0, lo = capacities.front();
    for (long c : capacities) { hi = std::max(hi, c); lo = std::min(lo, c); }
    t.heterogeneous = hi > 0 && lo < hi;
    const long cut = t.heterogeneous ? (lo + (hi - lo) / 2) : lo;
    for (int i = 0; i < t.logicalCores; ++i) {
        if (!t.heterogeneous || capacities[static_cast<size_t>(i)] > cut || capacities[static_cast<size_t>(i)] == hi)
            t.performanceCpuIds.push_back(i);
        else
            t.efficiencyCpuIds.push_back(i);
    }
    t.performanceCores = static_cast<int>(t.performanceCpuIds.size());
    t.efficiencyCores = static_cast<int>(t.efficiencyCpuIds.size());
    return t;
}

namespace {
long readSysLong(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    long v = -1;
    if (std::fscanf(f, "%ld", &v) != 1) v = -1;
    std::fclose(f);
    return v;
}
thread_local bool tInWorker = false;
constexpr uint32_t kOpen = 1u << 16;

inline void cpuRelax() {
#if defined(__aarch64__) || defined(__arm__)
    asm volatile("yield");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause");
#else
    std::this_thread::yield();
#endif
}
} // namespace

CpuTopology detectCpuTopology() {
    const int n = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    std::vector<long> caps;
    caps.reserve(static_cast<size_t>(n));
    char path[128];
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) {
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
        const long v = readSysLong(path);
        if (v <= 0) ok = false; else caps.push_back(v);
    }
    if (!ok) {
        caps.clear();
        ok = true;
        for (int i = 0; i < n && ok; ++i) {
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
            const long v = readSysLong(path);
            if (v <= 0) ok = false; else caps.push_back(v);
        }
    }
    if (!ok) caps.assign(static_cast<size_t>(n), 1);
    return classifyCpuTopology(caps);
}

// ============================================================================
// WorkerPool
// ============================================================================
WorkerPool::WorkerPool(const WorkerPoolConfig& cfg) : cfg_(cfg), topo_(detectCpuTopology()) {
    int n = cfg_.threads;
    if (n <= 0) {
        const int avail = (cfg_.preferPerformanceCores && topo_.heterogeneous) ? topo_.performanceCores : topo_.logicalCores;
        n = std::max(1, std::min(avail, std::max(1, cfg_.maxAutoThreads)));
    }
    workers_.reserve(static_cast<size_t>(n - 1));
    for (int i = 0; i < n - 1; ++i) workers_.emplace_back(&WorkerPool::workerLoop, this, i);
}

WorkerPool::~WorkerPool() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        stop_.store(true, std::memory_order_release);
        generation_.fetch_add(1, std::memory_order_acq_rel);
    }
    cvStart_.notify_all();
    for (auto& t : workers_) if (t.joinable()) t.join();
}

void WorkerPool::runChunks() {
    for (;;) {
        const int b = next_.fetch_add(chunk_, std::memory_order_relaxed);
        if (b >= count_) break;
        fn_(ctx_, b, std::min(count_, b + chunk_));
    }
}

void WorkerPool::workerLoop(int idx) {
    tInWorker = true;
#if defined(__linux__)
    if (cfg_.pinToPerformanceCores && !topo_.performanceCpuIds.empty()) {
        const int cpu = topo_.performanceCpuIds[static_cast<size_t>(idx + 1) % topo_.performanceCpuIds.size()];
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
#else
    (void)idx;
#endif
    uint32_t seen = 0;
    for (;;) {
        for (int s = 0; s < cfg_.spinIterations && generation_.load(std::memory_order_acquire) == seen; ++s) cpuRelax();
        if (generation_.load(std::memory_order_acquire) == seen) {
            std::unique_lock<std::mutex> lock(mtx_);
            cvStart_.wait(lock, [&] { return generation_.load(std::memory_order_acquire) != seen; });
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = generation_.load(std::memory_order_acquire);
        uint32_t st = joinState_.load(std::memory_order_acquire);
        bool joined = false;
        while (st & kOpen) {
            if (joinState_.compare_exchange_weak(st, st + 1, std::memory_order_acq_rel)) { joined = true; break; }
        }
        if (!joined) continue;
        runChunks();
        if (joinState_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lock(mtx_);
            cvDone_.notify_one();
        }
    }
}

WorkerPool::CostEntry& WorkerPool::costFor(Trampoline fn) {
    for (auto& c : costs_) if (c.key == fn) return c;
    CostEntry& c = costs_[costNext_];
    costNext_ = (costNext_ + 1) % 16;
    c.key = fn;
    c.nsPerItem = 0.0;
    return c;
}

void WorkerPool::dispatch(int count, Trampoline fn, void* ctx, const ParallelForOptions& opt) {
    if (count <= 0) return;
    if (tInWorker) {
        fn(ctx, 0, count);
        return;
    }
    if (workers_.empty()) {
        ++inlineDispatches_;
        fn(ctx, 0, count);
        return;
    }
    const int minItems = opt.minItems >= 0 ? opt.minItems : cfg_.minParallelItems;
    CostEntry* cost = cfg_.adaptive ? &costFor(fn) : nullptr;
    bool runInline = false;
    if (!opt.force) {
        if (count < minItems || count == 1) runInline = true;
        else if (cost && cost->nsPerItem > 0.0 && cost->nsPerItem * count < cfg_.wakeupCostUs * 1000.0) runInline = true;
    }
    if (runInline) {
        ++inlineDispatches_;
        if (cost && count >= minItems) {
            const auto t0 = std::chrono::steady_clock::now();
            fn(ctx, 0, count);
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            cost->nsPerItem = 0.8 * cost->nsPerItem + 0.2 * (ns / count);
        } else {
            fn(ctx, 0, count);
        }
        return;
    }

    ++parallelDispatches_;
    const int threads = threadCount();
    int chunk = opt.grain > 0 ? opt.grain : std::max(1, count / (threads * 4));
    fn_ = fn; ctx_ = ctx; count_ = count; chunk_ = chunk;
    next_.store(0, std::memory_order_relaxed);
    joinState_.store(kOpen, std::memory_order_release);
    const auto t0 = cost ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    {
        std::lock_guard<std::mutex> lock(mtx_);
        generation_.fetch_add(1, std::memory_order_acq_rel);
    }
    cvStart_.notify_all();
    tInWorker = true;
    runChunks();
    tInWorker = false;
    // Close the job and wait only for workers that joined it.
    joinState_.fetch_and(~kOpen, std::memory_order_acq_rel);
    for (int s = 0; s < cfg_.spinIterations && joinState_.load(std::memory_order_acquire) != 0; ++s) cpuRelax();
    if (joinState_.load(std::memory_order_acquire) != 0) {
        std::unique_lock<std::mutex> lock(mtx_);
        cvDone_.wait(lock, [&] { return joinState_.load(std::memory_order_acquire) == 0; });
    }
    if (cost) {
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        // Approximate serial cost from the parallel wall time.
        const double est = ns * threads / count;
        cost->nsPerItem = cost->nsPerItem > 0.0 ? 0.8 * cost->nsPerItem + 0.2 * est : est;
    }
}

// ============================================================================
// Island Builder & Sleeping
// ============================================================================
std::vector<Island> buildIslands(const std::vector<IslandBody>& bodies,
                                 const std::vector<IslandEdge>& edges) {
    const int n = static_cast<int>(bodies.size());
    std::vector<std::vector<std::pair<int, int>>> adj(static_cast<size_t>(n));
    for (int eIdx = 0; eIdx < static_cast<int>(edges.size()); ++eIdx) {
        int a = edges[eIdx].bodyA;
        int b = edges[eIdx].bodyB;
        if (a < 0 || a >= n || b < 0 || b >= n) continue;
        // Static bodies do NOT merge separate islands!
        if (!bodies[a].isStatic()) adj[a].push_back({b, eIdx});
        if (!bodies[b].isStatic()) adj[b].push_back({a, eIdx});
    }

    std::vector<bool> visitedBody(static_cast<size_t>(n), false);
    std::vector<bool> visitedEdge(edges.size(), false);
    std::vector<Island> islands;

    std::queue<int> q;
    for (int i = 0; i < n; ++i) {
        if (bodies[i].isStatic() || visitedBody[i]) continue;

        Island isl;
        isl.id = static_cast<int>(islands.size());
        visitedBody[i] = true;
        q.push(i);

        while (!q.empty()) {
            int u = q.front();
            q.pop();
            isl.bodies.push_back(u);

            for (const auto& [v, eIdx] : adj[u]) {
                if (!visitedEdge[eIdx]) {
                    visitedEdge[eIdx] = true;
                    isl.edges.push_back(eIdx);
                }
                if (!bodies[v].isStatic() && !visitedBody[v]) {
                    visitedBody[v] = true;
                    q.push(v);
                }
            }
        }
        std::sort(isl.bodies.begin(), isl.bodies.end());
        std::sort(isl.edges.begin(), isl.edges.end());
        islands.push_back(std::move(isl));
    }

    return islands;
}

void updateIslandSleeping(std::vector<IslandBody>& bodies,
                          std::vector<Island>& islands,
                          double dt,
                          const SleepConfig& cfg) {
    const double linSq = cfg.linVelThreshold * cfg.linVelThreshold;
    const double angSq = cfg.angVelThreshold * cfg.angVelThreshold;

    for (auto& isl : islands) {
        bool anyAwakeHighEnergy = false;
        double minSleepTimer = 1e9;

        for (int bIdx : isl.bodies) {
            IslandBody& b = bodies[bIdx];
            b.islandId = isl.id;
            if (b.vel.lenSq() > linSq || b.omega.lenSq() > angSq) {
                b.sleepTimer = 0.0;
                b.sleeping = false;
                anyAwakeHighEnergy = true;
            } else {
                b.sleepTimer += dt;
                minSleepTimer = std::min(minSleepTimer, b.sleepTimer);
            }
        }

        if (!anyAwakeHighEnergy && minSleepTimer >= cfg.timeToSleep) {
            isl.sleeping = true;
            for (int bIdx : isl.bodies) {
                bodies[bIdx].sleeping = true;
                bodies[bIdx].vel = {0.0, 0.0, 0.0};
                bodies[bIdx].omega = {0.0, 0.0, 0.0};
            }
        } else {
            isl.sleeping = false;
            for (int bIdx : isl.bodies) {
                bodies[bIdx].sleeping = false;
            }
        }
    }
}

// ============================================================================
// IslandWorld3D
// ============================================================================
IslandWorld3D::IslandWorld3D(int numThreads) : pool_(numThreads) {}

int IslandWorld3D::addBox(const Vec3& pos, const Vec3& halfExtents, double mass, const Quat& rot) {
    IslandBody b;
    b.pos = pos;
    b.halfExtents = halfExtents;
    b.rot = rot.normalized();
    if (mass > 0.0) {
        b.invMass = 1.0 / mass;
        double wx = 2.0 * halfExtents.x;
        double wy = 2.0 * halfExtents.y;
        double wz = 2.0 * halfExtents.z;
        b.invInertiaBody = {
            12.0 / (mass * (wy * wy + wz * wz)),
            12.0 / (mass * (wx * wx + wz * wz)),
            12.0 / (mass * (wx * wx + wy * wy))
        };
    } else {
        b.invMass = 0.0;
        b.invInertiaBody = {0.0, 0.0, 0.0};
    }
    bodies_.push_back(b);
    havePrevContacts_ = false;
    return static_cast<int>(bodies_.size()) - 1;
}

void IslandWorld3D::applyImpulse(int bodyIdx, const Vec3& velDelta) {
    if (bodyIdx < 0 || bodyIdx >= static_cast<int>(bodies_.size())) return;
    IslandBody& b = bodies_[bodyIdx];
    if (b.isStatic()) return;
    b.vel += velDelta;
    wakeBody(bodyIdx);
}

void IslandWorld3D::applyForce(int bodyIdx, const Vec3& force, double dt) {
    if (bodyIdx < 0 || bodyIdx >= static_cast<int>(bodies_.size()) || !(dt > 0.0)) return;
    applyImpulse(bodyIdx, force * (bodies_[bodyIdx].invMass * dt));
}

void IslandWorld3D::wakeBody(int bodyIdx) {
    if (bodyIdx < 0 || bodyIdx >= static_cast<int>(bodies_.size())) return;
    IslandBody& b = bodies_[bodyIdx];
    if (b.isStatic()) return;
    const int isl = b.islandId;
    b.sleeping = false;
    b.sleepTimer = 0.0;
    if (isl < 0) return;
    for (auto& o : bodies_) {
        if (!o.isStatic() && o.islandId == isl && o.sleeping) {
            o.sleeping = false;
            o.sleepTimer = 0.0;
        }
    }
}

int IslandWorld3D::awakeBodyCount() const {
    int c = 0;
    for (const auto& b : bodies_) if (!b.isStatic() && !b.sleeping) ++c;
    return c;
}

int IslandWorld3D::sleepingBodyCount() const {
    int c = 0;
    for (const auto& b : bodies_) if (!b.isStatic() && b.sleeping) ++c;
    return c;
}

void IslandWorld3D::solveIsland(const Island& isl, const std::vector<PairContact>& contacts,
                                double dt, int iters) {
    // 1. Apply gravity to awake bodies in this island
    for (int bIdx : isl.bodies) {
        IslandBody& b = bodies_[bIdx];
        b.vel.y -= 9.81 * dt;
        b.vel = b.vel * 0.996;
        b.omega = b.omega * 0.985;
    }

    // 2. Projected Gauss-Seidel velocity + Baumgarte position correction over multi-point manifolds
    struct Constraint {
        int a, b;
        Vec3 normal;
        Vec3 rA, rB;
        Vec3 t1, t2;
        double depth;
        double jn = 0.0;
        double jt1 = 0.0;
        double jt2 = 0.0;
    };

    std::vector<Constraint> cs;
    for (int eIdx : isl.edges) {
        const PairContact& pc = contacts[eIdx];
        Vec3 n = pc.manifold.normal;
        Vec3 up = (std::abs(n.y) < 0.9) ? Vec3{0.0, 1.0, 0.0} : Vec3{1.0, 0.0, 0.0};
        Vec3 t1 = cross3(n, up).normalized();
        Vec3 t2 = cross3(n, t1).normalized();
        for (const auto& pt : pc.manifold.points) {
            Constraint c;
            c.a = pc.a;
            c.b = pc.b;
            c.normal = n;
            c.rA = pt.posA - bodies_[pc.a].pos;
            c.rB = pt.posB - bodies_[pc.b].pos;
            c.t1 = t1;
            c.t2 = t2;
            c.depth = pt.depth;
            cs.push_back(c);
        }
    }

    const double slop = 0.002;
    const double baumgarte = 0.25 / std::max(dt, 1e-4);
    const double mu = 0.5;

    for (int it = 0; it < iters; ++it) {
        for (auto& c : cs) {
            IslandBody& A = bodies_[c.a];
            IslandBody& B = bodies_[c.b];
            Mat3 invIA = worldInvInertia(A.rot, A.invInertiaBody);
            Mat3 invIB = worldInvInertia(B.rot, B.invInertiaBody);

            Vec3 vA = A.vel + cross3(A.omega, c.rA);
            Vec3 vB = B.vel + cross3(B.omega, c.rB);
            Vec3 vRel = vB - vA;

            // Normal impulse (normal points A -> B)
            double vn = vRel.dot(c.normal);
            Vec3 rnA = cross3(c.rA, c.normal);
            Vec3 rnB = cross3(c.rB, c.normal);
            double kN = A.invMass + B.invMass +
                        rnA.dot(invIA * rnA) + rnB.dot(invIB * rnB);
            if (kN > 1e-12) {
                double bias = baumgarte * std::max(0.0, c.depth - slop);
                double dJn = (-vn + bias) / kN;
                double oldJn = c.jn;
                c.jn = std::max(0.0, oldJn + dJn);
                dJn = c.jn - oldJn;
                Vec3 P = c.normal * dJn;
                A.vel -= P * A.invMass;
                A.omega -= invIA * cross3(c.rA, P);
                B.vel += P * B.invMass;
                B.omega += invIB * cross3(c.rB, P);
            }

            // Friction along t1 and t2
            auto applyFriction = [&](const Vec3& t, double& jtAccum) {
                Vec3 vA2 = A.vel + cross3(A.omega, c.rA);
                Vec3 vB2 = B.vel + cross3(B.omega, c.rB);
                double vt = (vB2 - vA2).dot(t);
                Vec3 rtA = cross3(c.rA, t);
                Vec3 rtB = cross3(c.rB, t);
                double kT = A.invMass + B.invMass +
                            rtA.dot(invIA * rtA) + rtB.dot(invIB * rtB);
                if (kT > 1e-12) {
                    double dJt = -vt / kT;
                    double maxF = mu * c.jn;
                    double oldJt = jtAccum;
                    jtAccum = clampVal(oldJt + dJt, -maxF, maxF);
                    dJt = jtAccum - oldJt;
                    Vec3 Pt = t * dJt;
                    A.vel -= Pt * A.invMass;
                    A.omega -= invIA * cross3(c.rA, Pt);
                    B.vel += Pt * B.invMass;
                    B.omega += invIB * cross3(c.rB, Pt);
                }
            };
            applyFriction(c.t1, c.jt1);
            applyFriction(c.t2, c.jt2);
        }
    }

    // 3. Integrate positions & orientations
    for (int bIdx : isl.bodies) {
        IslandBody& b = bodies_[bIdx];
        b.pos += b.vel * dt;
        b.rot = b.rot.integrateOmega(b.omega, dt);
    }
}

void IslandWorld3D::step(double dt, int solverIters, bool enableSleeping, bool parallelIslands) {
    if (enableSleeping) {
        for (int i = 0; i < static_cast<int>(bodies_.size()); ++i) {
            const IslandBody& b = bodies_[i];
            if (!b.isStatic() && b.sleeping && (b.vel.lenSq() > 0.0 || b.omega.lenSq() > 0.0)) wakeBody(i);
        }
    }

    // 1. Rebuild DynamicBVH broadphase
    arena_.reset();
    boxes_.resize(bodies_.size());
    for (size_t i = 0; i < bodies_.size(); ++i) {
        boxes_[i] = AABB3D::fromOBB(bodies_[i].pos, bodies_[i].halfExtents, bodies_[i].rot);
    }
    bvh_.buildFromBoxes(boxes_);
    bvh_.queryPairsInto(pairs_, arena_);
    const std::vector<BroadphasePair>& pairs = pairs_;

    // 2. Narrowphase Box-Box Multi-Point Manifold Clipping.
    // Pairs inside a sleeping island reuse last step's manifold instead of re-running narrowphase.
    std::vector<PairContact> contacts;
    std::vector<IslandEdge> edges;
    manifolds_.clear();
    lastNarrowphase_ = 0;
    lastSkippedNarrowphase_ = 0;
    auto inactive = [&](int i) { return bodies_[i].isStatic() || bodies_[i].sleeping; };
    size_t cursor = 0;
    for (const auto& pr : pairs) {
        if (bodies_[pr.a].isStatic() && bodies_[pr.b].isStatic()) continue;
        ContactManifold3D m;
        if (enableSleeping && havePrevContacts_ && inactive(pr.a) && inactive(pr.b)) {
            ++lastSkippedNarrowphase_;
            while (cursor < prevContacts_.size() &&
                   (prevContacts_[cursor].a < pr.a || (prevContacts_[cursor].a == pr.a && prevContacts_[cursor].b < pr.b))) ++cursor;
            if (cursor < prevContacts_.size() && prevContacts_[cursor].a == pr.a && prevContacts_[cursor].b == pr.b) {
                m = prevContacts_[cursor].manifold;
            }
        } else {
            ++lastNarrowphase_;
            OBB3D obbA(bodies_[pr.a].pos, bodies_[pr.a].halfExtents, bodies_[pr.a].rot);
            OBB3D obbB(bodies_[pr.b].pos, bodies_[pr.b].halfExtents, bodies_[pr.b].rot);
            m = collideBoxBoxManifold3D(obbA, obbB);
        }
        if (!m.points.empty()) {
            manifolds_.push_back(m);
            edges.push_back({pr.a, pr.b});
            contacts.push_back({pr.a, pr.b, std::move(m)});
        }
    }
    if (enableSleeping) prevContacts_ = contacts; else prevContacts_.clear();
    havePrevContacts_ = enableSleeping;

    // 3. Build connected islands
    islands_ = buildIslands(bodies_, edges);

    // 4. Wake any island that contains an awake body (e.g. from external impulse or collision)
    for (auto& isl : islands_) {
        bool anyAwake = false;
        for (int bIdx : isl.bodies) {
            if (!bodies_[bIdx].sleeping) {
                anyAwake = true;
                break;
            }
        }
        if (anyAwake) {
            isl.sleeping = false;
            for (int bIdx : isl.bodies) {
                bodies_[bIdx].sleeping = false;
            }
        } else {
            isl.sleeping = enableSleeping;
        }
    }

    // 5. Solve awake islands (optionally in parallel across JobPool)
    std::vector<int> awakeIslands;
    for (int i = 0; i < static_cast<int>(islands_.size()); ++i) {
        if (!enableSleeping || !islands_[i].sleeping) {
            awakeIslands.push_back(i);
        }
    }
    lastSolvedIslands_ = static_cast<int>(awakeIslands.size());

    if (parallelIslands && awakeIslands.size() > 1) {
        pool_.parallelFor(static_cast<int>(awakeIslands.size()), [&](int idx) {
            solveIsland(islands_[awakeIslands[idx]], contacts, dt, solverIters);
        });
    } else {
        for (int islIdx : awakeIslands) {
            solveIsland(islands_[islIdx], contacts, dt, solverIters);
        }
    }

    // 6. Update sleeping timers
    if (enableSleeping) {
        updateIslandSleeping(bodies_, islands_, dt, sleepCfg_);
    } else {
        for (auto& isl : islands_) {
            isl.sleeping = false;
            for (int bIdx : isl.bodies) {
                bodies_[bIdx].sleeping = false;
                bodies_[bIdx].sleepTimer = 0.0;
            }
        }
    }
}

} // namespace mphys
