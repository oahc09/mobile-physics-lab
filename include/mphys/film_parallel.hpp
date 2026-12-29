#pragma once

// Mobile ARM big.LITTLE-friendly parallel and vectorization patterns for grid solvers,
// distilled from symplect3d (https://github.com/tuzuminami/symplect3d), src/film.rs, PR #110.
// MIT License
//
// Copyright (c) 2026 tuzumi minami
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Patterns:
//   - capped(): branch-light magnitude limit that never panics or asserts on its bound, so the
//     loop around it can be vectorized (std::clamp checks lo <= hi and may trap);
//   - four-neighbour upwind preloading: the four cells in a line around every face are read
//     from padded rows (edges repeated into the padding), so the flux loop has no branches;
//   - one dispatch for all substeps, fused row-block sweeps and atomic row-progress work
//     stealing: every thread keeps the blocks it started with and then takes over blocks that
//     slower (LITTLE) cores have not reached; a round ends when all blocks are done, and the
//     same threads continue with the next substep without a new launch.
// Every output cell depends only on the previous substep, so the result is bit-exact for any
// thread count.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace mphys {

// Limits a magnitude to `most`. Unlike std::clamp it does not require -most <= most and never
// traps. Keeps NaN (both comparisons are false for NaN).
inline float capped(float v, float most) noexcept {
    const float lo = v < -most ? -most : v;
    return lo > most ? most : lo;
}

// Slope between two differences that never overshoots a neighbour.
inline float limitedSlope(float a, float b) noexcept {
    const float smaller = std::fabs(a) < std::fabs(b) ? a : b;
    return a * b > 0.0f ? smaller : 0.0f;
}

// Liquid that crosses a face at speed v, from the four cells [a, b | c, d] in a line around it.
inline float upwindFlux(float v, float a, float b, float c, float d) noexcept {
    const float before = b + 0.5f * limitedSlope(b - a, c - b);
    const float behind = c - 0.5f * limitedSlope(c - b, d - c);
    return v * (v > 0.0f ? before : behind);
}

// Hands out blocks of rows in rounds. A round starts when every block of the one before is
// finished. Every thread begins with blocks of its own and then takes over those that the
// others have not reached. Any number of threads may help and may arrive late.
class FilmRounds {
public:
    static constexpr std::size_t kOver = ~std::size_t(0);

    explicit FilmRounds(int blocks);
    void reset();
    int blocks() const { return int(started_.size()); }

    // Works until the rounds are over, starting from block `first` in each round.
    // work(round, block) updates one block. Exactly one thread calls proceed(round) at the end
    // of each round; it returns whether another round follows.
    template <class Work, class Proceed>
    void help(int first, Work&& work, Proceed&& proceed) {
        struct Leave {
            std::atomic<std::size_t>& current;
            ~Leave() { current.store(kOver, std::memory_order_release); }
        } leave{current_};
        const int blocks = int(started_.size());
        std::size_t round = 0;
        for (;;) {
            std::size_t current;
            if (!waitFor(round, current)) return;
            round = current;
            for (int k = 0; k < blocks; ++k) {
                const int block = (first + k) % blocks;
                if (!claim(round, block)) continue;
                work(int(round), block);
                if (finished_.fetch_add(1, std::memory_order_acq_rel) + 1 == (round + 1) * std::size_t(blocks)) {
                    if (!proceed(int(round))) return;
                    current_.store(round + 1, std::memory_order_release);
                }
            }
            ++round;
        }
    }

    // Number of blocks claimed so far across all rounds (progress observation).
    std::size_t finished() const { return finished_.load(std::memory_order_relaxed); }

private:
    bool claim(std::size_t round, int block);
    bool waitFor(std::size_t round, std::size_t& current) const;

    std::vector<std::atomic<std::size_t>> started_;
    std::atomic<std::size_t> finished_{0};
    std::atomic<std::size_t> current_{0};
};

// Thin liquid film on a columns x rows grid: thickness advected by a gravity-driven velocity
// with limited upwind fluxes, plus viscous relaxation. Showcase of the patterns above.
class ThinFilmPatch {
public:
    static constexpr int kPad = 2;

    ThinFilmPatch(int columns, int rows, float cell = 1.0e-3f);
    ~ThinFilmPatch();
    ThinFilmPatch(const ThinFilmPatch&) = delete;
    ThinFilmPatch& operator=(const ThinFilmPatch&) = delete;

    bool valid() const { return valid_; }
    int columns() const { return cols_; }
    int rows() const { return rows_; }

    void fill(float thickness);
    bool set(int x, int y, float thickness);
    float thickness(int x, int y) const;
    // In-plane gravity (m/s^2) driving the film along +x and +y.
    void setGravity(float gx, float gy) { gx_ = gx; gy_ = gy; }
    void setViscosity(float nu) { viscosity_ = nu; }

    // Advances `substeps` substeps of `dt` seconds. `threads` is the team size (1 = caller only).
    // One dispatch covers all substeps. Returns false on invalid input; state is unchanged then.
    bool step(float dt, int substeps, int threads = 1);

    std::uint64_t stateHash() const;
    double volume() const;
    bool allFinite() const;
    // Threads actually used by the last step.
    int lastTeam() const { return lastTeam_; }
    // Blocks of rows used by the last step.
    int lastBlocks() const { return lastBlocks_; }
    std::size_t memoryBytes() const;

private:
    int stride() const { return cols_ + 2 * kPad; }
    float* row(std::vector<float>& f, int j) { return f.data() + std::size_t(j + 1) * std::size_t(stride()); }
    const float* row(const std::vector<float>& f, int j) const {
        return f.data() + std::size_t(j + 1) * std::size_t(stride());
    }
    void extend(float* r) const;
    void refreshGhosts(std::vector<float>& f) const;
    void sweepBlock(int block, const std::vector<float>& from, std::vector<float>& to, float dt) const;
    void ensureTeam(int threads);
    void runTeam(int team, int substeps, float dt);

    bool valid_ = false;
    int cols_ = 0, rows_ = 0;
    float cell_ = 1.0e-3f;
    float gx_ = 0.0f, gy_ = -9.81f;
    float viscosity_ = 1.0e-4f;
    // Padded thickness with one ghost row above and below.
    std::vector<float> h_, next_;
    int blockRows_ = 1;
    int blocks_ = 1;
    int lastTeam_ = 1;
    int lastBlocks_ = 1;

    // Persistent helper threads, started on demand and joined in the destructor.
    struct Team;
    Team* team_ = nullptr;
    FilmRounds* rounds_ = nullptr;
};

} // namespace mphys
