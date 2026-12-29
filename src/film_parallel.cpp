// Mobile big.LITTLE parallel patterns, distilled from symplect3d (src/film.rs, PR #110).
// Copyright (c) 2026 tuzumi minami. MIT License.
#include "mphys/film_parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mphys {

namespace {
constexpr int kBlocksPerThread = 3;
constexpr int kFewestRows = 4;
constexpr int kShareCells = 3072;

inline std::uint64_t fnvByte(std::uint64_t h, std::uint8_t b) {
    return (h ^ b) * 1099511628211ull;
}
} // namespace

// ---------------------------------------------------------------------------
// FilmRounds
// ---------------------------------------------------------------------------
FilmRounds::FilmRounds(int blocks) : started_(std::size_t(std::max(blocks, 1))) {
    for (auto& s : started_) s.store(0, std::memory_order_relaxed);
}

void FilmRounds::reset() {
    for (auto& s : started_) s.store(0, std::memory_order_relaxed);
    finished_.store(0, std::memory_order_relaxed);
    current_.store(0, std::memory_order_relaxed);
}

bool FilmRounds::claim(std::size_t round, int block) {
    std::atomic<std::size_t>& started = started_[std::size_t(block)];
    if (started.load(std::memory_order_relaxed) != round) return false;
    std::size_t expected = round;
    return started.compare_exchange_strong(expected, round + 1, std::memory_order_relaxed, std::memory_order_relaxed);
}

bool FilmRounds::waitFor(std::size_t round, std::size_t& current) const {
    // Rounds are short, so threads stay awake and yield only after a short spin.
    int tries = 0;
    for (;;) {
        current = current_.load(std::memory_order_acquire);
        if (current >= round) return current != kOver;
        if (tries < 100) {
            ++tries;
#if defined(__aarch64__)
            __asm__ __volatile__("yield");
#elif defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        } else {
            std::this_thread::yield();
        }
    }
}

// ---------------------------------------------------------------------------
// ThinFilmPatch
// ---------------------------------------------------------------------------
struct ThinFilmPatch::Team {
    struct Shared {
        std::atomic<std::uint64_t> generation{0};
        std::atomic<int> done{0};
        std::atomic<bool> stop{false};
        ThinFilmPatch* owner = nullptr;
        FilmRounds* rounds = nullptr;
        int substeps = 0;
        float dt = 0.0f;
        int team = 1;
        int blocks = 1;
        const std::vector<float>* src = nullptr;
        std::vector<float>* dst = nullptr;
        std::vector<float>* a = nullptr;
        std::vector<float>* b = nullptr;
    } shared;
    std::vector<std::thread> workers;

    ~Team() {
        shared.stop.store(true, std::memory_order_release);
        shared.generation.fetch_add(1, std::memory_order_acq_rel);
        for (std::thread& t : workers) if (t.joinable()) t.join();
    }
};

ThinFilmPatch::ThinFilmPatch(int columns, int rows, float cell) {
    valid_ = columns > 0 && rows > 0 && columns <= 8192 && rows <= 8192 && std::isfinite(cell) && cell > 0.0f;
    if (!valid_) return;
    cols_ = columns;
    rows_ = rows;
    cell_ = cell;
    const std::size_t n = std::size_t(stride()) * std::size_t(rows_ + 2);
    h_.assign(n, 0.0f);
    next_.assign(n, 0.0f);
}

ThinFilmPatch::~ThinFilmPatch() { delete team_; delete rounds_; }

void ThinFilmPatch::refreshGhosts(std::vector<float>& f) const {
    const std::size_t st = std::size_t(stride());
    std::memcpy(f.data(), f.data() + st, sizeof(float) * st);
    std::memcpy(f.data() + std::size_t(rows_ + 1) * st, f.data() + std::size_t(rows_) * st, sizeof(float) * st);
}

void ThinFilmPatch::extend(float* r) const {
    const int end = stride() - kPad;
    const float first = r[kPad], last = r[end - 1];
    for (int i = 0; i < kPad; ++i) r[i] = first;
    for (int i = end; i < stride(); ++i) r[i] = last;
}

void ThinFilmPatch::fill(float thickness) {
    if (!valid_ || !std::isfinite(thickness)) return;
    for (int j = 0; j < rows_; ++j) {
        float* r = row(h_, j);
        for (int i = 0; i < cols_; ++i) r[kPad + i] = thickness;
        extend(r);
    }
    std::memcpy(row(h_, -1), row(h_, 0), sizeof(float) * std::size_t(stride()));
    std::memcpy(row(h_, rows_), row(h_, rows_ - 1), sizeof(float) * std::size_t(stride()));
}

bool ThinFilmPatch::set(int x, int y, float thickness) {
    if (!valid_ || x < 0 || y < 0 || x >= cols_ || y >= rows_ || !std::isfinite(thickness)) return false;
    row(h_, y)[kPad + x] = thickness;
    extend(row(h_, y));
    if (y == 0) std::memcpy(row(h_, -1), row(h_, 0), sizeof(float) * std::size_t(stride()));
    if (y == rows_ - 1) std::memcpy(row(h_, rows_), row(h_, rows_ - 1), sizeof(float) * std::size_t(stride()));
    return true;
}

float ThinFilmPatch::thickness(int x, int y) const {
    if (!valid_ || x < 0 || y < 0 || x >= cols_ || y >= rows_) return 0.0f;
    return row(h_, y)[kPad + x];
}

// One fused sweep over a block of rows: velocities on the faces, then the thickness update.
void ThinFilmPatch::sweepBlock(int block, const std::vector<float>& from, std::vector<float>& to, float dt) const {
    const int j0 = block * blockRows_;
    const int j1 = std::min(rows_, j0 + blockRows_);
    const int n = cols_;
    const float share = dt / cell_;
    const float maxSpeed = 0.25f * cell_ / std::max(dt, 1e-12f);
    for (int j = j0; j < j1; ++j) {
        float* out = to.data() + std::size_t(j + 1) * std::size_t(stride());
        const float* c = row(from, j);
        const float* w = c;          // left neighbour is c[i - 1]
        const float* e = c;          // right neighbour is c[i + 1]
        const float* s = row(from, j - 1);
        const float* m = row(from, j + 1);
        float* dst = out + kPad;
        for (int i = 0; i < n; ++i) {
            const int k = kPad + i;
            // Four-neighbour preload around the cell.
            const float hc = c[k];
            const float hw = w[k - 1];
            const float he = e[k + 1];
            const float hs = s[k];
            const float hm = m[k];
            // Gravity-driven velocity limited to a stable face speed.
            // Upwind fluxes through the four faces, each from four cells in a line.
            const float fxL = upwindFlux(capped(share * gx_ * 0.5f * (hw + hc), maxSpeed), w[k - 2], hw, hc, he);
            const float fxR = upwindFlux(capped(share * gx_ * 0.5f * (hc + he), maxSpeed), hw, hc, he, e[k + 2]);
            const float fyD = upwindFlux(capped(share * gy_ * 0.5f * (hs + hc), maxSpeed),
                                         row(from, std::max(j - 2, -1))[k], hs, hc, hm);
            const float fyU = upwindFlux(capped(share * gy_ * 0.5f * (hc + hm), maxSpeed),
                                         hs, hc, hm, row(from, std::min(j + 2, rows_))[k]);
            const float lap = (hw + he + hs + hm) - 4.0f * hc;
            const float visc = viscosity_ * dt / (cell_ * cell_);
            float hn = hc + (fxL - fxR) + (fyD - fyU) + visc * lap;
            hn = hn < 0.0f ? 0.0f : hn;
            dst[i] = hn;
        }
        extend(out);
    }
}

void ThinFilmPatch::ensureTeam(int threads) {
    if (threads <= 1) return;
    if (!team_) team_ = new Team();
    while (int(team_->workers.size()) < threads - 1) {
        const int index = int(team_->workers.size()) + 1;
        team_->workers.emplace_back([this, index]() {
            Team::Shared& sh = team_->shared;
            std::uint64_t seen = 0;
            for (;;) {
                std::uint64_t g;
                int spins = 0;
                while ((g = sh.generation.load(std::memory_order_acquire)) == seen) {
                    if (sh.stop.load(std::memory_order_acquire)) return;
                    if (spins < 200) ++spins; else std::this_thread::yield();
                }
                seen = g;
                if (sh.stop.load(std::memory_order_acquire)) return;
                if (index < sh.team) {
                    const int blocks = sh.blocks;
                    sh.rounds->help(index * blocks / sh.team,
                        [&](int round, int block) {
                            const std::vector<float>& from = (round % 2 == 0) ? *sh.a : *sh.b;
                            std::vector<float>& to = (round % 2 == 0) ? *sh.b : *sh.a;
                            sh.owner->sweepBlock(block, from, to, sh.dt);
                        },
                        [&](int round) {
                            // Ghost rows are refreshed once per round by whichever thread finishes it.
                            sh.owner->refreshGhosts((round % 2 == 0) ? *sh.b : *sh.a);
                            return round + 1 < sh.substeps;
                        });
                }
                sh.done.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    }
}

void ThinFilmPatch::runTeam(int team, int substeps, float dt) {
    const int cells = cols_ * rows_;
    int members = std::min(team, std::max(1, (cells + kShareCells - 1) / kShareCells));
    members = std::max(1, members);
    int blocks = members == 1 ? 1 : members * kBlocksPerThread;
    blockRows_ = std::max(kFewestRows, (rows_ + blocks - 1) / blocks);
    blocks = (rows_ + blockRows_ - 1) / blockRows_;
    members = std::min(members, blocks);
    lastTeam_ = members;
    lastBlocks_ = blocks;
    blocks_ = blocks;

    if (members == 1) {
        for (int sub = 0; sub < substeps; ++sub) {
            const std::vector<float>& from = (sub % 2 == 0) ? h_ : next_;
            std::vector<float>& to = (sub % 2 == 0) ? next_ : h_;
            for (int b = 0; b < blocks; ++b) sweepBlock(b, from, to, dt);
            // Ghost rows repeat the edge rows.
            std::memcpy(row(to, -1), row(to, 0), sizeof(float) * std::size_t(stride()));
            std::memcpy(row(to, rows_), row(to, rows_ - 1), sizeof(float) * std::size_t(stride()));
        }
        if (substeps % 2 == 1) h_.swap(next_);
        return;
    }

    ensureTeam(members);
    if (!rounds_ || rounds_->blocks() != blocks) {
        delete rounds_;
        rounds_ = new FilmRounds(blocks);
    }
    rounds_->reset();
    FilmRounds& rounds = *rounds_;
    Team::Shared& sh = team_->shared;
    sh.owner = this;
    sh.rounds = &rounds;
    sh.substeps = substeps;
    sh.dt = dt;
    sh.team = members;
    sh.blocks = blocks;
    sh.a = &h_;
    sh.b = &next_;
    sh.done.store(0, std::memory_order_relaxed);
    sh.generation.fetch_add(1, std::memory_order_acq_rel);

    rounds.help(0,
        [&](int round, int block) {
            const std::vector<float>& from = (round % 2 == 0) ? h_ : next_;
            std::vector<float>& to = (round % 2 == 0) ? next_ : h_;
            sweepBlock(block, from, to, dt);
        },
        [&](int round) {
            // Ghost rows are refreshed once per round by the thread that finishes it.
            refreshGhosts((round % 2 == 0) ? next_ : h_);
            return round + 1 < substeps;
        });

    while (sh.done.load(std::memory_order_acquire) < int(team_->workers.size())) std::this_thread::yield();
    if (substeps % 2 == 1) h_.swap(next_);
}

bool ThinFilmPatch::step(float dt, int substeps, int threads) {
    if (!valid_ || !std::isfinite(dt) || dt < 0.0f || substeps <= 0 || threads <= 0) return false;
    if (dt == 0.0f) return true;
    runTeam(std::min(threads, 64), substeps, dt);
    return true;
}

std::uint64_t ThinFilmPatch::stateHash() const {
    std::uint64_t h = 14695981039346656037ull;
    for (int j = 0; j < rows_; ++j) {
        const float* r = row(h_, j);
        for (int i = 0; i < cols_; ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, &r[kPad + i], 4);
            for (int b = 0; b < 4; ++b) h = fnvByte(h, std::uint8_t(bits >> (8 * b)));
        }
    }
    return h;
}

double ThinFilmPatch::volume() const {
    double v = 0.0;
    for (int j = 0; j < rows_; ++j) {
        const float* r = row(h_, j);
        for (int i = 0; i < cols_; ++i) v += double(r[kPad + i]);
    }
    return v * double(cell_) * double(cell_);
}

bool ThinFilmPatch::allFinite() const {
    for (float v : h_) if (!std::isfinite(v)) return false;
    return true;
}

std::size_t ThinFilmPatch::memoryBytes() const {
    return (h_.capacity() + next_.capacity()) * sizeof(float);
}

} // namespace mphys
