// Copyright (c) 2026 oahc09
// Portions ported from tuzuminami/symplect3d (src/backend.rs, PR #108),
// MIT License, Copyright (c) 2026 tuzumi minami.
#pragma once

// S12: heterogeneous-core friendly dynamic decaying-chunk (guided) scheduler.
//
// Workers pull runs from a shared cursor in index order; each run has size
//     chunk = clamp(ceil(remaining / (8 * workers)), minChunk, remaining)
// so runs start at about one eighth of a worker's share and shrink toward
// minChunk. Fast (big) cores simply take more runs than slow (LITTLE) cores,
// and the tail is fine-grained, which balances uneven physics workloads such as
// narrowphase spatial-hash buckets or rigid-body islands of very different size.
//
// Results never depend on which worker ran which run:
//   * guidedForEach writes disjoint outputs, so it is trivially deterministic.
//   * guidedForEachInOrder maps every index into a caller-owned slot and then
//     reduces the slots serially in strict index order, so the reduction is
//     bit-identical for 1, 2, 4, 8 ... threads.
//   * tryForEachInOrder reports the failure with the lowest index.
//
// Steady-state dispatch performs no heap allocation: workers are spawned once,
// callbacks are passed by function pointer + context (no std::function), and the
// ordered map writes into caller-provided storage.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace mphys {

// Guided chunk size for `remaining` items and `workers` participants.
int guidedChunkSize(int remaining, int workers, int minChunk = 1);

// Number of runs a serial guided schedule would take (useful for tests/tuning).
int guidedRunCount(int count, int workers, int minChunk = 1);

struct GuidedOptions {
    int minChunk = 1;     // lower bound on a run (before the tail)
    int minParallel = 0;  // run inline on the caller when count <= this
};

struct GuidedError {
    bool failed = false;
    int index = -1;   // lowest failing index
    int code = 0;     // callback-provided error code
};

namespace guided_detail {
template <class R, class T>
auto applyReduce(R& r, const T& acc, const T& v, int) -> decltype(r(acc, v)) {
    return r(acc, v);
}
template <class R, class T>
auto applyReduce(R& r, const T& acc, const T& v, long) -> decltype(r(std::declval<T&>(), v), T()) {
    T tmp = acc;
    r(tmp, v);
    return tmp;
}
}  // namespace guided_detail

class GuidedScheduler {
public:
    // threads = total participants including the caller; 0 = hardware concurrency.
    explicit GuidedScheduler(int threads = 0);
    ~GuidedScheduler();
    GuidedScheduler(const GuidedScheduler&) = delete;
    GuidedScheduler& operator=(const GuidedScheduler&) = delete;

    int threadCount() const { return static_cast<int>(workers_.size()) + 1; }

    using RangeFn = void (*)(void* ctx, int begin, int end);
    using ItemFn = int (*)(void* ctx, int index);

    // fn(i) for i in [0, count). Ranges are disjoint.
    template <class F>
    void guidedForEach(int count, F&& fn, const GuidedOptions& opt = {}) {
        using Fn = typename std::remove_reference<F>::type;
        guidedForRanges(count, [](void* c, int b, int e) {
            Fn& f = *static_cast<Fn*>(c);
            for (int i = b; i < e; ++i) f(i);
        }, const_cast<void*>(static_cast<const void*>(&fn)), opt);
    }

    // fn(begin, end) for guided runs covering [0, count).
    template <class F>
    void guidedForRanges(int count, F&& fn, const GuidedOptions& opt = {}) {
        using Fn = typename std::remove_reference<F>::type;
        guidedForRanges(count, [](void* c, int b, int e) { (*static_cast<Fn*>(c))(b, e); },
                        const_cast<void*>(static_cast<const void*>(&fn)), opt);
    }

    // Map every index in parallel (guided runs), then reduce in strict index order:
    //   acc = init; for i in 0..count-1: acc = reduce(acc, mapped[i])
    // mapped must hold at least `count` elements (caller owned, reusable).
    // Map: void(int i, T& out). Reduce: T(acc, value) or void(T& acc, value).
    template <class T, class Map, class Reduce>
    T guidedForEachInOrder(int count, T* mapped, T init, Map&& map, Reduce&& reduce,
                           const GuidedOptions& opt = {}) {
        using MapF = typename std::remove_reference<Map>::type;
        if (count > 0) {
            guidedForEach(count, [&](int i) { map(i, mapped[i]); }, opt);
        }
        (void)sizeof(MapF);
        T acc = init;
        for (int i = 0; i < count; ++i) acc = guided_detail::applyReduce(reduce, acc, mapped[i], 0);
        return acc;
    }

    // Fallible version. Kernel: int(int i, T& out), nonzero return = error code.
    // On failure the error with the lowest index is returned and `out` is untouched.
    // Unclaimed runs are dropped once any failure has been recorded.
    template <class T, class Kernel, class Reduce>
    GuidedError tryForEachInOrder(int count, T* mapped, T init, Kernel&& kernel, Reduce&& reduce,
                                  T& out, const GuidedOptions& opt = {}) {
        using KF = typename std::remove_reference<Kernel>::type;
        GuidedError err;
        if (count > 0) {
            struct Ctx { KF* k; T* mapped; } ctx{const_cast<KF*>(&static_cast<const KF&>(kernel)), mapped};
            err = tryRanges(count, [](void* c, int i) -> int {
                Ctx& cc = *static_cast<Ctx*>(c);
                return (*cc.k)(i, cc.mapped[i]);
            }, &ctx, opt);
        }
        if (err.failed) return err;
        T acc = init;
        for (int i = 0; i < count; ++i) acc = guided_detail::applyReduce(reduce, acc, mapped[i], 0);
        out = acc;
        return err;
    }

    // Fallible per-index kernel without stored results.
    // Kernel: int(int i), nonzero return = error code. Lowest failing index wins.
    template <class Kernel>
    GuidedError tryForEachInOrder(int count, Kernel&& kernel, const GuidedOptions& opt = {}) {
        using KF = typename std::remove_reference<Kernel>::type;
        if (count <= 0) return GuidedError{};
        return tryRanges(count, [](void* c, int i) -> int { return (*static_cast<KF*>(c))(i); },
                         const_cast<void*>(static_cast<const void*>(&kernel)), opt);
    }

    long long dispatches() const { return dispatches_; }
    long long runsClaimed() const { return runsClaimed_.load(std::memory_order_relaxed); }

    // Type-erased entry points used by the templates above.
    void guidedForRanges(int count, RangeFn fn, void* ctx, const GuidedOptions& opt);
    GuidedError tryRanges(int count, ItemFn fn, void* ctx, const GuidedOptions& opt);

private:
    void runLoop(int participant);
    void workerLoop(int idx);
    void dispatch(int count, const GuidedOptions& opt, bool fallible, RangeFn rfn, ItemFn ifn, void* ctx);
    bool claim(int& begin, int& end);

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cvStart_;
    std::condition_variable cvDone_;
    std::atomic<uint32_t> generation_{0};
    std::atomic<uint32_t> active_{0};
    std::atomic<bool> stop_{false};

    std::mutex claimMtx_;
    int next_ = 0;
    int count_ = 0;
    int workersForChunk_ = 1;
    int minChunk_ = 1;
    bool fallible_ = false;
    RangeFn rangeFn_ = nullptr;
    ItemFn itemFn_ = nullptr;
    void* ctx_ = nullptr;
    std::atomic<bool> aborted_{false};
    std::vector<int> failIndex_;
    std::vector<int> failCode_;
    std::atomic<long long> runsClaimed_{0};
    long long dispatches_ = 0;
};

// ---------------------------------------------------------------------------
// Physics adapters: uneven workloads dispatched through the guided scheduler.
// ---------------------------------------------------------------------------

// Narrowphase over spatial-hash buckets stored in CSR form: bucket b owns pairs
// [offsets[b], offsets[b + 1]). Buckets hold very different pair counts, so the
// per-bucket cost is skewed. pairFn(bucket, pairIndex) is called for each pair.
// pairFn must only write outputs owned by that pair (disjoint), which keeps the
// result independent of the thread count.
struct BucketRanges {
    const int* offsets = nullptr;  // size bucketCount + 1
    int bucketCount = 0;
};

template <class PairFn>
void guidedNarrowphaseBuckets(GuidedScheduler& sched, const BucketRanges& buckets, PairFn&& pairFn,
                              const GuidedOptions& opt = {}) {
    using Fn = typename std::remove_reference<PairFn>::type;
    Fn& f = pairFn;
    sched.guidedForEach(buckets.bucketCount, [&](int b) {
        const int e = buckets.offsets[b + 1];
        for (int p = buckets.offsets[b]; p < e; ++p) f(b, p);
    }, opt);
}

// Rigid-body islands: islandFn(islandIndex) solves one island. Island sizes vary
// widely (one large pile plus many small stacks), the classic skewed case.
template <class IslandFn>
void guidedIslandBatch(GuidedScheduler& sched, int islandCount, IslandFn&& islandFn,
                       const GuidedOptions& opt = {}) {
    using Fn = typename std::remove_reference<IslandFn>::type;
    Fn& f = islandFn;
    sched.guidedForEach(islandCount, [&](int i) { f(i); }, opt);
}

}  // namespace mphys
