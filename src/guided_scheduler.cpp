// Copyright (c) 2026 oahc09
// Portions ported from tuzuminami/symplect3d (src/backend.rs, PR #108),
// MIT License, Copyright (c) 2026 tuzumi minami.

#include "mphys/guided_scheduler.hpp"

#include <algorithm>

namespace mphys {

namespace {
thread_local bool tInGuidedWorker = false;
}

int guidedChunkSize(int remaining, int workers, int minChunk) {
    if (remaining <= 0) return 0;
    if (workers < 1) workers = 1;
    if (minChunk < 1) minChunk = 1;
    const long long denom = 8LL * workers;
    long long chunk = (static_cast<long long>(remaining) + denom - 1) / denom;
    if (chunk < minChunk) chunk = minChunk;
    if (chunk > remaining) chunk = remaining;
    return static_cast<int>(chunk);
}

int guidedRunCount(int count, int workers, int minChunk) {
    int runs = 0;
    int rem = count;
    while (rem > 0) {
        rem -= guidedChunkSize(rem, workers, minChunk);
        ++runs;
    }
    return runs;
}

GuidedScheduler::GuidedScheduler(int threads) {
    if (threads <= 0) threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads < 1) threads = 1;
    failIndex_.assign(static_cast<size_t>(threads), -1);
    failCode_.assign(static_cast<size_t>(threads), 0);
    workers_.reserve(static_cast<size_t>(threads - 1));
    for (int i = 0; i < threads - 1; ++i) workers_.emplace_back(&GuidedScheduler::workerLoop, this, i + 1);
}

GuidedScheduler::~GuidedScheduler() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        stop_.store(true, std::memory_order_release);
        generation_.fetch_add(1, std::memory_order_acq_rel);
    }
    cvStart_.notify_all();
    for (auto& t : workers_) if (t.joinable()) t.join();
}

bool GuidedScheduler::claim(int& begin, int& end) {
    std::lock_guard<std::mutex> lock(claimMtx_);
    if (fallible_ && aborted_.load(std::memory_order_relaxed)) return false;
    const int rem = count_ - next_;
    if (rem <= 0) return false;
    const int chunk = guidedChunkSize(rem, workersForChunk_, minChunk_);
    begin = next_;
    end = next_ + chunk;
    next_ = end;
    runsClaimed_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void GuidedScheduler::runLoop(int participant) {
    int b = 0, e = 0;
    if (!fallible_) {
        while (claim(b, e)) rangeFn_(ctx_, b, e);
        return;
    }
    while (claim(b, e)) {
        for (int i = b; i < e; ++i) {
            const int code = itemFn_(ctx_, i);
            if (code != 0) {
                // Keep only this participant's lowest failing index; the caller
                // takes the minimum across participants after the join.
                int& fi = failIndex_[static_cast<size_t>(participant)];
                if (fi < 0 || i < fi) {
                    fi = i;
                    failCode_[static_cast<size_t>(participant)] = code;
                }
                // Items before this one are already claimed and may still fail.
                std::lock_guard<std::mutex> lock(claimMtx_);
                aborted_.store(true, std::memory_order_relaxed);
                break;
            }
        }
    }
}

void GuidedScheduler::workerLoop(int idx) {
    tInGuidedWorker = true;
    uint32_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mtx_);
            cvStart_.wait(lock, [&] { return generation_.load(std::memory_order_acquire) != seen; });
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = generation_.load(std::memory_order_acquire);
        runLoop(idx);
        if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lock(mtx_);
            cvDone_.notify_one();
        }
    }
}

void GuidedScheduler::dispatch(int count, const GuidedOptions& opt, bool fallible, RangeFn rfn, ItemFn ifn, void* ctx) {
    ++dispatches_;
    count_ = count;
    next_ = 0;
    minChunk_ = opt.minChunk;
    fallible_ = fallible;
    rangeFn_ = rfn;
    itemFn_ = ifn;
    ctx_ = ctx;
    aborted_.store(false, std::memory_order_relaxed);
    const int total = threadCount();
    const bool inlineRun = workers_.empty() || tInGuidedWorker || count <= opt.minParallel;
    if (inlineRun) {
        workersForChunk_ = 1;
        runLoop(0);
        return;
    }
    workersForChunk_ = std::min(total, count);
    if (fallible_) {
        std::fill(failIndex_.begin(), failIndex_.end(), -1);
    }
    active_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(mtx_);
        generation_.fetch_add(1, std::memory_order_acq_rel);
    }
    cvStart_.notify_all();
    tInGuidedWorker = true;  // nested dispatch from a callback runs inline (no deadlock)
    runLoop(0);
    tInGuidedWorker = false;
    {
        std::unique_lock<std::mutex> lock(mtx_);
        cvDone_.wait(lock, [&] { return active_.load(std::memory_order_acquire) == 0; });
    }
}

void GuidedScheduler::guidedForRanges(int count, RangeFn fn, void* ctx, const GuidedOptions& opt) {
    if (count <= 0) return;
    dispatch(count, opt, false, fn, nullptr, ctx);
}

GuidedError GuidedScheduler::tryRanges(int count, ItemFn fn, void* ctx, const GuidedOptions& opt) {
    GuidedError err;
    if (count <= 0) return err;
    const bool wasInline = workers_.empty() || tInGuidedWorker || count <= opt.minParallel;
    // Reset slots (the inline path uses slot 0 as well).
    std::fill(failIndex_.begin(), failIndex_.end(), -1);
    dispatch(count, opt, true, nullptr, fn, ctx);
    const size_t n = wasInline ? 1 : failIndex_.size();
    for (size_t p = 0; p < n; ++p) {
        const int fi = failIndex_[p];
        if (fi >= 0 && (!err.failed || fi < err.index)) {
            err.failed = true;
            err.index = fi;
            err.code = failCode_[p];
        }
    }
    return err;
}

}  // namespace mphys
