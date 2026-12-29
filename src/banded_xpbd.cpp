// Banded direct XPBD solver. See include/mphys/banded_xpbd.hpp for the symplect3d MIT notice.
// The constraint kernels use only +, -, *, / and sqrt.

#include "mphys/banded_xpbd.hpp"
#include "mphys/cloth3d.hpp"
#include "mphys/scheduling.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define MPHYS_BANDED_NEON 1
#else
#define MPHYS_BANDED_NEON 0
#endif

namespace mphys {

const char* bandedBackendName(bool useNeon) {
    if (useNeon && MPHYS_BANDED_NEON) return "ARM-NEON";
    return "scalar";
}

namespace {

constexpr float kMinLength = 1e-9f;
constexpr int kMaxSettlePasses = 8;
constexpr int kReachRounds = 16;

// ---------------------------------------------------------------------------
// 4-wide backends
// ---------------------------------------------------------------------------
struct ScalarOps {
    using V = Lane4;
    static V load(const Lane4& a) { return a; }
    static void store(Lane4& d, V a) { d = a; }
    static V splat(float s) { V r; for (int i = 0; i < 4; ++i) r.v[i] = s; return r; }
    static V add(V a, V b) { V r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] + b.v[i]; return r; }
    static V sub(V a, V b) { V r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] - b.v[i]; return r; }
    static V mul(V a, V b) { V r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] * b.v[i]; return r; }
    static V div(V a, V b) { V r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] / b.v[i]; return r; }
    static V sqrt(V a) { V r; for (int i = 0; i < 4; ++i) r.v[i] = std::sqrt(a.v[i]); return r; }
    static V max(V a, V b) { V r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r; }
    static V min(V a, V b) { V r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i]; return r; }
    static V abs(V a) { V r; for (int i = 0; i < 4; ++i) r.v[i] = std::fabs(a.v[i]); return r; }
    static V neg(V a) { V r; for (int i = 0; i < 4; ++i) r.v[i] = -a.v[i]; return r; }
    // mask lanes are 1 or 0
    static V gate(V mask, V a) { V r; for (int i = 0; i < 4; ++i) r.v[i] = mask.v[i] != 0.0f ? a.v[i] : 0.0f; return r; }
};

#if MPHYS_BANDED_NEON
struct NeonOps {
    using V = float32x4_t;
    static V load(const Lane4& a) { return vld1q_f32(a.v); }
    static void store(Lane4& d, V a) { vst1q_f32(d.v, a); }
    static V splat(float s) { return vdupq_n_f32(s); }
    static V add(V a, V b) { return vaddq_f32(a, b); }
    static V sub(V a, V b) { return vsubq_f32(a, b); }
    static V mul(V a, V b) { return vmulq_f32(a, b); }
    static V div(V a, V b) { return vdivq_f32(a, b); }
    static V sqrt(V a) { return vsqrtq_f32(a); }
    static V max(V a, V b) { return vbslq_f32(vcgtq_f32(a, b), a, b); }
    static V min(V a, V b) { return vbslq_f32(vcltq_f32(a, b), a, b); }
    static V abs(V a) { return vabsq_f32(a); }
    static V neg(V a) { return vnegq_f32(a); }
    static V gate(V mask, V a) {
        const V z = vdupq_n_f32(0.0f);
        return vbslq_f32(vceqq_f32(mask, z), z, a);
    }
};
#endif

template <class O>
struct V3 {
    typename O::V x, y, z;
};

template <class O> inline V3<O> ld3(const Lane4x3& a) { return {O::load(a.x), O::load(a.y), O::load(a.z)}; }
template <class O> inline void st3(Lane4x3& d, const V3<O>& a) { O::store(d.x, a.x); O::store(d.y, a.y); O::store(d.z, a.z); }
template <class O> inline V3<O> zero3() { const auto z = O::splat(0.0f); return {z, z, z}; }
template <class O> inline V3<O> add3(const V3<O>& a, const V3<O>& b) { return {O::add(a.x, b.x), O::add(a.y, b.y), O::add(a.z, b.z)}; }
template <class O> inline V3<O> sub3(const V3<O>& a, const V3<O>& b) { return {O::sub(a.x, b.x), O::sub(a.y, b.y), O::sub(a.z, b.z)}; }
template <class O> inline V3<O> mul3(const V3<O>& a, typename O::V s) { return {O::mul(a.x, s), O::mul(a.y, s), O::mul(a.z, s)}; }
template <class O> inline typename O::V dot3(const V3<O>& a, const V3<O>& b) {
    return O::add(O::add(O::mul(a.x, b.x), O::mul(a.y, b.y)), O::mul(a.z, b.z));
}

template <class F>
void forBlocks(WorkerPool* pool, int n, F&& fn) {
    if (pool && pool->threadCount() > 1 && n > 1) {
        ParallelForOptions opt;
        opt.grain = 1;
        opt.force = true;
        pool->parallelFor(n, fn, opt);
    } else {
        fn(0, n);
    }
}

inline float finitePos(float v, float fallback) { return (std::isfinite(v) && v > 0.0f) ? v : fallback; }
inline float finiteNonNeg(float v, float fallback) { return (std::isfinite(v) && v >= 0.0f) ? v : fallback; }
inline float finiteOr(float v, float fallback) { return std::isfinite(v) ? v : fallback; }


inline double dist3(float ax, float ay, float az, float bx, float by, float bz) {
    const double dx = double(ax) - bx, dy = double(ay) - by, dz = double(az) - bz;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

// ---------------------------------------------------------------------------
// Chain kernels
// ---------------------------------------------------------------------------
template <class O>
struct BandedKernel {
    using V = typename O::V;
    using W = V3<O>;

    // L D L^T of the pentadiagonal curvature system.
    static void factorBending(BandedChainBatch& b, float damping) {
        const V comp = O::div(O::load(b.bendC_), O::splat(1.0f + damping));
        const V one = O::splat(1.0f), zero = O::splat(0.0f);
        const V m2 = O::splat(-2.0f), four = O::splat(4.0f);
        V d1 = one, d2 = one;
        const int last = b.nodes_ - 1;
        for (int k = 1; k < last; ++k) {
            const V w0 = O::load(b.invMass[k - 1]);
            const V w1 = O::load(b.invMass[k]);
            const V w2 = O::load(b.invMass[k + 1]);
            const V near = k > 1 ? one : zero;
            const V far = k > 2 ? one : zero;
            const V before = O::load(b.bend_[k - 1].near);
            const V l2 = O::div(O::mul(far, w0), d2);
            const V l1 = O::div(O::sub(O::mul(O::mul(near, m2), O::add(w0, w1)), O::mul(O::mul(l2, d2), before)), d1);
            const V own = O::add(O::add(O::add(w0, O::mul(four, w1)), w2), comp);
            const V d = O::sub(O::sub(own, O::mul(O::mul(l1, l1), d1)), O::mul(O::mul(l2, l2), d2));
            auto& row = b.bend_[k];
            O::store(row.near, l1);
            O::store(row.far, l2);
            O::store(row.pivot, O::div(one, d));
            d2 = d1;
            d1 = d;
        }
    }

    static W second(const std::vector<Lane4x3>& v, int k) {
        const W a = ld3<O>(v[k - 1]), m = ld3<O>(v[k]), c = ld3<O>(v[k + 1]);
        return add3<O>(sub3<O>(a, m), sub3<O>(c, m));
    }

    static void straighten(BandedChainBatch& b, float damping) {
        const int last = b.nodes_ - 1;
        if (last < 2) return;
        const V scale = O::splat(1.0f / (1.0f + damping));
        const V damp = O::splat(damping);
        const bool damped = damping != 0.0f;
        W y1 = zero3<O>(), y2 = zero3<O>();
        for (int k = 1; k < last; ++k) {
            W e = second(b.now, k);
            if (damped) e = add3<O>(e, mul3<O>(sub3<O>(e, second(b.old, k)), damp));
            const auto& row = b.bend_[k];
            const V near = O::load(row.near), far = O::load(row.far);
            W y;
            y.x = O::sub(O::sub(O::mul(O::neg(e.x), scale), O::mul(near, y1.x)), O::mul(far, y2.x));
            y.y = O::sub(O::sub(O::mul(O::neg(e.y), scale), O::mul(near, y1.y)), O::mul(far, y2.y));
            y.z = O::sub(O::sub(O::mul(O::neg(e.z), scale), O::mul(near, y1.z)), O::mul(far, y2.z));
            st3<O>(b.chain_[k].dir, y);
            y2 = y1;
            y1 = y;
        }
        W m1 = zero3<O>(), m2 = zero3<O>();
        V near = O::splat(0.0f), far0 = near, far1 = near;
        for (int k = last - 1; k >= 0; --k) {
            W m = zero3<O>();
            const auto& row = b.bend_[k];
            if (k > 0) {
                const W y = ld3<O>(b.chain_[k].dir);
                const V piv = O::load(row.pivot);
                m.x = O::sub(O::sub(O::mul(y.x, piv), O::mul(near, m1.x)), O::mul(far1, m2.x));
                m.y = O::sub(O::sub(O::mul(y.y, piv), O::mul(near, m1.y)), O::mul(far1, m2.y));
                m.z = O::sub(O::sub(O::mul(y.z, piv), O::mul(near, m1.z)), O::mul(far1, m2.z));
            }
            const V w = O::load(b.invMass[k + 1]);
            const W p = ld3<O>(b.now[k + 1]);
            const W f = add3<O>(sub3<O>(m, m1), sub3<O>(m2, m1));
            st3<O>(b.now[k + 1], add3<O>(p, mul3<O>(f, w)));
            m2 = m1;
            m1 = m;
            near = O::load(row.near);
            far1 = far0;
            far0 = O::load(row.far);
        }
        st3<O>(b.now[0], add3<O>(ld3<O>(b.now[0]), mul3<O>(m2, O::load(b.invMass[0]))));
    }

    // One Newton step on every spring of each chain. Returns lanes still off (Repeat only).
    template <bool Repeat>
    static bool newton(BandedChainBatch& b, float damping, float tol, Lane4& loose, bool masked) {
        const V scale = O::splat(1.0f / (1.0f + damping));
        const V damp = O::splat(damping);
        const bool damped = damping != 0.0f;
        const V one = O::splat(1.0f);
        const V minLen = O::splat(kMinLength);
        const V comp = O::mul(O::load(b.stretch_), scale);
        const V rest = O::load(b.rest_);
        const int last = b.nodes_ - 1;

        W prevDir = zero3<O>();
        V prevLoad = O::splat(0.0f), pivot = prevLoad, worst = prevLoad;
        W p0 = ld3<O>(b.now[0]);
        W q0 = damped ? ld3<O>(b.old[0]) : p0;
        V w0 = O::load(b.invMass[0]);
        for (int k = 0; k < last; ++k) {
            const W p1 = ld3<O>(b.now[k + 1]);
            const V w1 = O::load(b.invMass[k + 1]);
            const W d = sub3<O>(p1, p0);
            const V len = O::max(O::sqrt(dot3<O>(d, d)), minLen);
            const V inv = O::div(one, len);
            const W dir = mul3<O>(d, inv);
            V err = O::sub(rest, len);
            if (damped) {
                const W q1 = ld3<O>(b.old[k + 1]);
                const W moved = sub3<O>(d, sub3<O>(q1, q0));
                err = O::sub(err, O::mul(damp, dot3<O>(dir, moved)));
                q0 = q1;
            }
            err = O::mul(err, scale);
            const V lower = O::mul(O::neg(w0), dot3<O>(prevDir, dir));
            const V upper = O::mul(lower, pivot);
            pivot = O::div(one, O::sub(O::add(O::add(w0, w1), comp), O::mul(lower, upper)));
            if (Repeat) {
                err = O::sub(err, O::mul(comp, O::load(b.tension_[k])));
                worst = O::max(worst, O::abs(err));
            }
            const V load = O::mul(O::sub(err, O::mul(lower, prevLoad)), pivot);
            auto& row = b.chain_[k];
            st3<O>(row.dir, dir);
            O::store(row.upper, upper);
            O::store(row.load, load);
            prevDir = dir;
            prevLoad = load;
            p0 = p1;
            w0 = w1;
        }

        V active = one;
        if (Repeat && masked) {
            Lane4 wst;
            O::store(wst, worst);
            bool any = false;
            for (int l = 0; l < 4; ++l) {
                const bool on = loose.v[l] != 0.0f && wst.v[l] > tol * b.rest_.v[l];
                loose.v[l] = on ? 1.0f : 0.0f;
                any = any || on;
            }
            if (!any) return false;
            active = O::load(loose);
        }

        W nextPull = zero3<O>(), next = zero3<O>();
        V nextUpper = O::splat(0.0f), tension = nextUpper;
        V shortest = O::splat(3.0e38f), longest = nextUpper;
        auto measure = [&](const W& a, const W& c) {
            const W d = sub3<O>(a, c);
            const V s = dot3<O>(d, d);
            shortest = O::min(shortest, s);
            longest = O::max(longest, s);
        };
        for (int k = last - 1; k >= 0; --k) {
            const auto& row = b.chain_[k];
            tension = O::sub(O::load(row.load), O::mul(nextUpper, tension));
            if (Repeat) {
                tension = O::gate(active, tension);
                O::store(b.tension_[k], O::add(O::load(b.tension_[k]), tension));
            }
            const W pull = mul3<O>(ld3<O>(row.dir), tension);
            const W moved = add3<O>(ld3<O>(b.now[k + 1]), mul3<O>(sub3<O>(pull, nextPull), O::load(b.invMass[k + 1])));
            st3<O>(b.now[k + 1], moved);
            if (Repeat) {
                if (k + 1 < last) measure(next, moved);
                next = moved;
            }
            nextPull = pull;
            nextUpper = O::load(row.upper);
        }
        const W first = sub3<O>(ld3<O>(b.now[0]), mul3<O>(nextPull, O::load(b.invMass[0])));
        st3<O>(b.now[0], first);
        if (!Repeat) return false;
        measure(next, first);
        Lane4 sh, lo;
        O::store(sh, shortest);
        O::store(lo, longest);
        bool any = false;
        for (int l = 0; l < 4; ++l) {
            const float r = b.rest_.v[l];
            const float a = r * (1.0f - tol), c = r * (1.0f + tol);
            const bool on = loose.v[l] != 0.0f && r > 0.0f && (sh.v[l] < a * a || lo.v[l] > c * c);
            loose.v[l] = on ? 1.0f : 0.0f;
            any = any || on;
        }
        return any;
    }

    static bool follow(BandedChainBatch& b, int ia, int ib, float tol, const Lane4& loose) {
        bool moved = false;
        const Lane4x3& from = b.now[ia];
        Lane4x3& to = b.now[ib];
        for (int l = 0; l < 4; ++l) {
            if (loose.v[l] == 0.0f || !(b.invMass[ib].v[l] > 0.0f)) continue;
            const float dx = to.x.v[l] - from.x.v[l];
            const float dy = to.y.v[l] - from.y.v[l];
            const float dz = to.z.v[l] - from.z.v[l];
            const float s = dx * dx + dy * dy + dz * dz;
            float len = std::sqrt(s);
            if (len < kMinLength) len = kMinLength;
            const float r = b.rest_.v[l];
            if (std::fabs(len - r) > tol * r) {
                const float e = 1.0f - r / len;
                to.x.v[l] -= dx * e;
                to.y.v[l] -= dy * e;
                to.z.v[l] -= dz * e;
                moved = true;
            }
        }
        return moved;
    }

    static void settle(BandedChainBatch& b, float damping, float tol) {
        straighten(b, damping);
        const int last = b.nodes_ - 1;
        for (int k = 0; k < last; ++k) b.tension_[k] = Lane4{};
        Lane4 loose;
        for (int l = 0; l < 4; ++l) loose.v[l] = 1.0f;
        bool any = newton<true>(b, damping, tol, loose, false);
        for (int pass = 1; pass < kMaxSettlePasses && any; ++pass)
            any = newton<true>(b, damping, tol, loose, true);
        if (!any) return;
        for (int round = 0; round < kReachRounds; ++round) {
            bool moved = false;
            for (int k = 0; k < last; ++k) moved |= follow(b, k, k + 1, tol, loose);
            for (int k = last - 1; k >= 0; --k) moved |= follow(b, k + 1, k, tol, loose);
            if (!moved) break;
        }
    }

    static void solve(BandedChainBatch& b, float damping) {
        straighten(b, damping);
        Lane4 unused;
        newton<false>(b, damping, 0.0f, unused, false);
    }
};

void BandedChainBatch::resize(int nodes) {
    nodes_ = std::max(2, nodes);
    now.assign(nodes_, Lane4x3{});
    old.assign(nodes_, Lane4x3{});
    invMass.assign(nodes_, Lane4{});
    chain_.assign(nodes_ - 1, ChainRow{});
    bend_.assign(nodes_ - 1, BendRow{});
    tension_.assign(nodes_ - 1, Lane4{});
    rest_ = Lane4{};
    for (int l = 0; l < 4; ++l) { stretch_.v[l] = 1.0f; bendC_.v[l] = 1.0f; }
}

void BandedChainBatch::setLane(int lane, float rest, float stretch, float bend) {
    rest_.v[lane] = rest;
    stretch_.v[lane] = stretch;
    bendC_.v[lane] = bend;
}

void BandedChainBatch::factorBending(float damping, bool useNeon) {
#if MPHYS_BANDED_NEON
    if (useNeon) { BandedKernel<NeonOps>::factorBending(*this, damping); return; }
#endif
    (void)useNeon;
    BandedKernel<ScalarOps>::factorBending(*this, damping);
}

void BandedChainBatch::solve(float damping, bool useNeon) {
#if MPHYS_BANDED_NEON
    if (useNeon) { BandedKernel<NeonOps>::solve(*this, damping); return; }
#endif
    (void)useNeon;
    BandedKernel<ScalarOps>::solve(*this, damping);
}

void BandedChainBatch::settle(float damping, float tolerance, bool useNeon) {
#if MPHYS_BANDED_NEON
    if (useNeon) { BandedKernel<NeonOps>::settle(*this, damping, tolerance); return; }
#endif
    (void)useNeon;
    BandedKernel<ScalarOps>::settle(*this, damping, tolerance);
}

// ---------------------------------------------------------------------------
// Grid solver
// ---------------------------------------------------------------------------
namespace {

inline void put3(Lane4x3& d, int l, float x, float y, float z) { d.x.v[l] = x; d.y.v[l] = y; d.z.v[l] = z; }

void gatherWeft(BandedChainBatch& b, const ParticleSoA& p, int first, int rows, int cols, bool withOld) {
    const int n = std::min(kBandedLanes, rows - first);
    for (int l = 0; l < n; ++l) {
        const int base = (first + l) * cols;
        for (int c = 0; c < cols; ++c) {
            const int i = base + c;
            put3(b.now[c], l, p.px[i], p.py[i], p.pz[i]);
            if (withOld) put3(b.old[c], l, p.prevX[i], p.prevY[i], p.prevZ[i]);
        }
    }
}

void scatterWeft(const BandedChainBatch& b, ParticleSoA& p, int first, int rows, int cols) {
    const int n = std::min(kBandedLanes, rows - first);
    for (int l = 0; l < n; ++l) {
        const int base = (first + l) * cols;
        for (int c = 0; c < cols; ++c) {
            const int i = base + c;
            p.px[i] = b.now[c].x.v[l];
            p.py[i] = b.now[c].y.v[l];
            p.pz[i] = b.now[c].z.v[l];
        }
    }
}

inline void copyIn(Lane4& d, const float* s, int n) {
    if (n == 4) std::memcpy(d.v, s, 16);
    else for (int l = 0; l < n; ++l) d.v[l] = s[l];
}
inline void copyOut(float* d, const Lane4& s, int n) {
    if (n == 4) std::memcpy(d, s.v, 16);
    else for (int l = 0; l < n; ++l) d[l] = s.v[l];
}

void gatherWarp(BandedChainBatch& b, const ParticleSoA& p, int first, int rows, int cols, bool withOld) {
    const int n = std::min(kBandedLanes, cols - first);
    for (int r = 0; r < rows; ++r) {
        const int i = r * cols + first;
        copyIn(b.now[r].x, &p.px[i], n);
        copyIn(b.now[r].y, &p.py[i], n);
        copyIn(b.now[r].z, &p.pz[i], n);
        if (withOld) {
            copyIn(b.old[r].x, &p.prevX[i], n);
            copyIn(b.old[r].y, &p.prevY[i], n);
            copyIn(b.old[r].z, &p.prevZ[i], n);
        }
    }
}

void scatterWarp(const BandedChainBatch& b, ParticleSoA& p, int first, int rows, int cols) {
    const int n = std::min(kBandedLanes, cols - first);
    for (int r = 0; r < rows; ++r) {
        const int i = r * cols + first;
        copyOut(&p.px[i], b.now[r].x, n);
        copyOut(&p.py[i], b.now[r].y, n);
        copyOut(&p.pz[i], b.now[r].z, n);
    }
}

} // namespace

void BandedGridSolver::configure(int rows, int cols) {
    rows_ = rows;
    cols_ = cols;
    wefts_.clear();
    warps_.clear();
    if (rows < 2 || cols < 2) return;
    wefts_.resize((rows + 3) / 4);
    for (auto& b : wefts_) b.resize(cols);
    warps_.resize((cols + 3) / 4);
    for (auto& b : warps_) b.resize(rows);
}

void BandedGridSolver::prepare(const ParticleSoA& p, const BandedGridCoeffs& c, WorkerPool* pool) {
    c_ = c;
    shearRest_ = std::sqrt(c.spacingX * c.spacingX + c.spacingY * c.spacingY);
    int pinnedRows = 0, pinnedCols = 0;
    for (int r = 0; r < rows_; ++r) {
        for (int k = 0; k < cols_; ++k) if (p.invM[r * cols_ + k] <= 0.0f) { ++pinnedRows; break; }
    }
    for (int k = 0; k < cols_; ++k) {
        for (int r = 0; r < rows_; ++r) if (p.invM[r * cols_ + k] <= 0.0f) { ++pinnedCols; break; }
    }
    warpFirst_ = pinnedCols >= pinnedRows;
    forBlocks(pool, static_cast<int>(wefts_.size()), [&](int b0, int b1) {
        for (int bi = b0; bi < b1; ++bi) {
            auto& b = wefts_[bi];
            const int first = bi * 4, n = std::min(4, rows_ - first);
            for (int l = 0; l < n; ++l) {
                const int r = first + l;
                const float soft = (c_.halfEdgeYarns && (r == 0 || r + 1 == rows_)) ? 2.0f : 1.0f;
                b.setLane(l, c_.spacingX, c_.weftStretch * soft, c_.weftBend * soft);
                for (int k = 0; k < cols_; ++k) b.invMass[k].v[l] = p.invM[r * cols_ + k];
            }
            b.factorBending(c_.damping, c_.useNeon);
        }
    });
    forBlocks(pool, static_cast<int>(warps_.size()), [&](int b0, int b1) {
        for (int bi = b0; bi < b1; ++bi) {
            auto& b = warps_[bi];
            const int first = bi * 4, n = std::min(4, cols_ - first);
            for (int l = 0; l < n; ++l) {
                const int k = first + l;
                const float soft = (c_.halfEdgeYarns && (k == 0 || k + 1 == cols_)) ? 2.0f : 1.0f;
                b.setLane(l, c_.spacingY, c_.warpStretch * soft, c_.warpBend * soft);
            }
            for (int r = 0; r < rows_; ++r) copyIn(b.invMass[r], &p.invM[r * cols_ + first], n);
            b.factorBending(c_.damping, c_.useNeon);
        }
    });
}

// Both diagonals of every cell between 'row' and the next. Springs of one diagonal
// direction share no vertex.
void BandedGridSolver::shearRow(ParticleSoA& p, int row) const {
    const float damp = c_.damping;
    const float k1 = 1.0f + damp;
    const float comp = c_.shear;
    const float rest = shearRest_;
    float* x = p.px.data();
    float* y = p.py.data();
    float* z = p.pz.data();
    const float* w = p.invM.data();
    const int base = row * cols_;
    for (int dirn = 0; dirn < 2; ++dirn) {
        const int a0 = dirn == 0 ? base : base + 1;
        const int b0 = dirn == 0 ? base + cols_ + 1 : base + cols_;
        for (int i = 0; i + 1 < cols_; ++i) {
            const int a = a0 + i, b = b0 + i;
            const float wa = w[a], wb = w[b];
            const float dx = x[b] - x[a], dy = y[b] - y[a], dz = z[b] - z[a];
            float len = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (len < kMinLength) len = kMinLength;
            float err = len - rest;
            if (damp != 0.0f) {
                const float mx = dx - (p.prevX[b] - p.prevX[a]);
                const float my = dy - (p.prevY[b] - p.prevY[a]);
                const float mz = dz - (p.prevZ[b] - p.prevZ[a]);
                err += damp * ((dx * mx + dy * my + dz * mz) / len);
            }
            const float pull = err / ((k1 * (wa + wb) + comp) * len);
            const float sa = wa * pull, sb = wb * pull;
            x[a] += sa * dx; y[a] += sa * dy; z[a] += sa * dz;
            x[b] -= sb * dx; y[b] -= sb * dy; z[b] -= sb * dz;
        }
    }
}

void BandedGridSolver::solveWefts(ParticleSoA& p, WorkerPool* pool) {
    const bool withOld = c_.damping != 0.0f;
    forBlocks(pool, static_cast<int>(wefts_.size()), [&](int b0, int b1) {
        for (int bi = b0; bi < b1; ++bi) {
            auto& b = wefts_[bi];
            const int first = bi * 4;
            gatherWeft(b, p, first, rows_, cols_, withOld);
            b.settle(c_.damping, c_.settleTolerance, c_.useNeon);
            scatterWeft(b, p, first, rows_, cols_);
        }
    });
}

void BandedGridSolver::solveWarps(ParticleSoA& p, WorkerPool* pool) {
    const bool withOld = c_.damping != 0.0f;
    forBlocks(pool, static_cast<int>(warps_.size()), [&](int b0, int b1) {
        for (int bi = b0; bi < b1; ++bi) {
            auto& b = warps_[bi];
            const int first = bi * 4;
            gatherWarp(b, p, first, rows_, cols_, withOld);
            b.settle(c_.damping, c_.settleTolerance, c_.useNeon);
            scatterWarp(b, p, first, rows_, cols_);
        }
    });
}

void BandedGridSolver::solve(ParticleSoA& p, WorkerPool* pool) {
    if (wefts_.empty()) return;
    const int nb = static_cast<int>(wefts_.size());
    // Shear goes first so that the direct yarn solves have the last word on lengths.
    forBlocks(pool, nb, [&](int b0, int b1) {
        for (int bi = b0; bi < b1; ++bi) {
            const int first = bi * 4, end = std::min(first + 4, rows_);
            for (int r = first; r + 1 < end; ++r) shearRow(p, r);
        }
    });
    for (int bi = 0; bi < nb; ++bi) {
        const int r = bi * 4 + 3;
        if (r + 1 < rows_) shearRow(p, r);
    }
    if (warpFirst_) {
        solveWarps(p, pool);
        solveWefts(p, pool);
    } else {
        solveWefts(p, pool);
        solveWarps(p, pool);
    }
}

// ---------------------------------------------------------------------------
// BandedClothSim
// ---------------------------------------------------------------------------
BandedClothSim::BandedClothSim(const BandedClothConfig& cfg) : cfg_(cfg) {
    cfg_.rows = std::max(2, cfg_.rows);
    cfg_.cols = std::max(2, cfg_.cols);
    cfg_.width = finitePos(cfg_.width, 1.0f);
    cfg_.height = finitePos(cfg_.height, 1.0f);
    cfg_.substeps = std::max(1, cfg_.substeps);
    BandedFabric d;
    auto& f = cfg_.fabric;
    f.areaDensity = finitePos(f.areaDensity, d.areaDensity);
    f.weftStiffness = finitePos(f.weftStiffness, d.weftStiffness);
    f.warpStiffness = finitePos(f.warpStiffness, d.warpStiffness);
    f.shearStiffness = finitePos(f.shearStiffness, d.shearStiffness);
    f.bendingRigidity = finitePos(f.bendingRigidity, d.bendingRigidity);
    f.damping = finiteNonNeg(f.damping, 0.0f);
    cfg_.gravityX = finiteOr(cfg_.gravityX, 0.0f);
    cfg_.gravityY = finiteOr(cfg_.gravityY, -9.81f);
    cfg_.gravityZ = finiteOr(cfg_.gravityZ, 0.0f);
    cfg_.velocityDamping = finiteNonNeg(cfg_.velocityDamping, 1.0f);

    p_.resize(cfg_.rows * cfg_.cols);
    const float dx = cfg_.width / float(cfg_.cols - 1);
    const float dy = cfg_.height / float(cfg_.rows - 1);
    for (int r = 0; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            const int i = index(r, c);
            p_.px[i] = c * dx - 0.5f * cfg_.width;
            p_.py[i] = cfg_.hangVertical ? cfg_.originY - r * dy : cfg_.originY;
            p_.pz[i] = cfg_.hangVertical ? 0.0f : r * dy;
            p_.prevX[i] = p_.px[i]; p_.prevY[i] = p_.py[i]; p_.prevZ[i] = p_.pz[i];
            p_.invM[i] = (cfg_.pinTopRow && r == 0) ? 0.0f : invMassAt(r, c);
        }
    }
    solver_.configure(cfg_.rows, cfg_.cols);
}

float BandedClothSim::invMassAt(int row, int col) const {
    const float dx = cfg_.width / float(cfg_.cols - 1);
    const float dy = cfg_.height / float(cfg_.rows - 1);
    const float sr = (row == 0 || row + 1 == cfg_.rows) ? 0.5f : 1.0f;
    const float sc = (col == 0 || col + 1 == cfg_.cols) ? 0.5f : 1.0f;
    return 1.0f / (cfg_.fabric.areaDensity * dx * dy * sr * sc);
}

void BandedClothSim::pin(int row, int col) {
    if (row < 0 || col < 0 || row >= cfg_.rows || col >= cfg_.cols) return;
    const int i = index(row, col);
    p_.invM[i] = 0.0f;
    p_.vx[i] = p_.vy[i] = p_.vz[i] = 0.0f;
}

void BandedClothSim::unpin(int row, int col) {
    if (row < 0 || col < 0 || row >= cfg_.rows || col >= cfg_.cols) return;
    p_.invM[index(row, col)] = invMassAt(row, col);
}

void BandedClothSim::setPosition(int row, int col, float x, float y, float z) {
    if (row < 0 || col < 0 || row >= cfg_.rows || col >= cfg_.cols) return;
    const int i = index(row, col);
    p_.px[i] = p_.prevX[i] = x;
    p_.py[i] = p_.prevY[i] = y;
    p_.pz[i] = p_.prevZ[i] = z;
}

void BandedClothSim::setWindField(const WindField3D& field, float dragCoefficient, float airDensity) {
    wind_ = field;
    drag_ = 0.5f * finiteNonNeg(airDensity, 0.0f) * finiteNonNeg(dragCoefficient, 0.0f) / cfg_.fabric.areaDensity;
    if (!std::isfinite(drag_)) drag_ = 0.0f;
    const size_t n = static_cast<size_t>(p_.count);
    normalX_.assign(n, 0.0f); normalY_.assign(n, 0.0f); normalZ_.assign(n, 0.0f); draft_.assign(n, 0.0f);
}


namespace {
void buildGridTriangles(int rows, int cols, std::vector<int>& tris) {
    tris.clear();
    for (int r = 0; r + 1 < rows; ++r) {
        for (int c = 0; c + 1 < cols; ++c) {
            const int a = r * cols + c, b = a + 1, d = a + cols, e = d + 1;
            tris.push_back(a); tris.push_back(d); tris.push_back(b);
            tris.push_back(b); tris.push_back(d); tris.push_back(e);
        }
    }
}
} // namespace

void BandedClothSim::enableSelfIntersectionUntangle(const ClothUntangleParams& params) {
    untangleParams_ = params;
    if (!untangler_.built()) {
        buildGridTriangles(cfg_.rows, cfg_.cols, untangleTris_);
        untangler_.build(p_.count, untangleTris_.data(), static_cast<int>(untangleTris_.size()),
                         p_.px.data(), p_.py.data(), p_.pz.data());
    }
    untangler_.setParams(untangleParams_);
    untangleOn_ = true;
}

int BandedClothSim::countSelfPiercings() {
    if (!untangler_.built()) {
        buildGridTriangles(cfg_.rows, cfg_.cols, untangleTris_);
        untangler_.build(p_.count, untangleTris_.data(), static_cast<int>(untangleTris_.size()),
                         p_.px.data(), p_.py.data(), p_.pz.data());
        untangler_.setParams(untangleParams_);
    }
    return untangler_.countPiercings(p_.px.data(), p_.py.data(), p_.pz.data());
}

void BandedClothSim::step(float dt) {
    if (!(dt > 0.0f) || !std::isfinite(dt)) return;
    const float h = dt / float(cfg_.substeps);
    const float h2 = h * h;
    const auto& f = cfg_.fabric;
    const float dx = cfg_.width / float(cfg_.cols - 1);
    const float dy = cfg_.height / float(cfg_.rows - 1);
    const float stiffest = kBandedMinCompliance / (f.areaDensity * dx * dy);
    BandedGridCoeffs c;
    c.spacingX = dx;
    c.spacingY = dy;
    c.weftStretch = std::max(dx / (f.weftStiffness * dy * h2), stiffest);
    c.warpStretch = std::max(dy / (f.warpStiffness * dx * h2), stiffest);
    c.weftBend = std::max(dx * dx * dx / (f.bendingRigidity * dy * h2), stiffest);
    c.warpBend = std::max(dy * dy * dy / (f.bendingRigidity * dx * h2), stiffest);
    c.shear = std::max(2.0f * dx * dy / (f.shearStiffness * (dx * dx + dy * dy) * h2), stiffest);
    c.damping = f.damping / h;
    c.halfEdgeYarns = true;
    c.useNeon = cfg_.useNeon;
    solver_.prepare(p_, c, pool_);
    const float keep = cfg_.velocityDamping;
    const float gx = cfg_.gravityX * h, gy = cfg_.gravityY * h, gz = cfg_.gravityZ * h;
    const float invH = 1.0f / h;
    const bool windy = drag_ > 0.0f;
    if (windy) {
        const int R = cfg_.rows, C = cfg_.cols;
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < C; ++k) {
                const int i = index(r, k);
                normalX_[i] = normalY_[i] = normalZ_[i] = draft_[i] = 0.0f;
                if (p_.invM[i] <= 0.0f) continue;
                const int a = index(r, std::max(k - 1, 0)), b = index(r, std::min(k + 1, C - 1));
                const int d = index(std::max(r - 1, 0), k), e = index(std::min(r + 1, R - 1), k);
                const float ux = p_.px[b] - p_.px[a], uy = p_.py[b] - p_.py[a], uz = p_.pz[b] - p_.pz[a];
                const float vx = p_.px[e] - p_.px[d], vy = p_.py[e] - p_.py[d], vz = p_.pz[e] - p_.pz[d];
                const float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (!(len > 1e-12f)) continue;
                normalX_[i] = nx / len; normalY_[i] = ny / len; normalZ_[i] = nz / len;
                float wx, wy, wz;
                wind_.sample(p_.px[i], p_.py[i], p_.pz[i], time_, wx, wy, wz);
                draft_[i] = wx * normalX_[i] + wy * normalY_[i] + wz * normalZ_[i];
            }
        }
    }
    for (int s = 0; s < cfg_.substeps; ++s) {
        for (int i = 0; i < p_.count; ++i) {
            p_.prevX[i] = p_.px[i]; p_.prevY[i] = p_.py[i]; p_.prevZ[i] = p_.pz[i];
            if (p_.invM[i] <= 0.0f) continue;
            if (windy) {
                const float nx = normalX_[i], ny = normalY_[i], nz = normalZ_[i];
                const float rel = draft_[i] - (p_.vx[i] * nx + p_.vy[i] * ny + p_.vz[i] * nz);
                const float g = drag_ * h * std::fabs(rel);
                const float gain = std::isfinite(g) ? rel * (g / (1.0f + g)) : 0.0f;
                p_.vx[i] += nx * gain; p_.vy[i] += ny * gain; p_.vz[i] += nz * gain;
            }
            p_.vx[i] = (p_.vx[i] + gx) * keep;
            p_.vy[i] = (p_.vy[i] + gy) * keep;
            p_.vz[i] = (p_.vz[i] + gz) * keep;
            p_.px[i] += p_.vx[i] * h;
            p_.py[i] += p_.vy[i] * h;
            p_.pz[i] += p_.vz[i] * h;
        }
        solver_.solve(p_, pool_);
        for (int i = 0; i < p_.count; ++i) {
            if (p_.invM[i] <= 0.0f) continue;
            p_.vx[i] = (p_.px[i] - p_.prevX[i]) * invH;
            p_.vy[i] = (p_.py[i] - p_.prevY[i]) * invH;
            p_.vz[i] = (p_.pz[i] - p_.prevZ[i]) * invH;
        }
    }
    time_ += dt;
    if (untangleOn_) {
        untangler_.resolve(p_.px.data(), p_.py.data(), p_.pz.data(), p_.invM.data(),
                           p_.prevX.data(), p_.prevY.data(), p_.prevZ.data());
    }
}

double BandedClothSim::maxStretch() const {
    const double dx = double(cfg_.width) / (cfg_.cols - 1);
    const double dy = double(cfg_.height) / (cfg_.rows - 1);
    double m = 0.0;
    auto len = [&](int a, int b) { return dist3(p_.px[a], p_.py[a], p_.pz[a], p_.px[b], p_.py[b], p_.pz[b]); };
    for (int r = 0; r < cfg_.rows; ++r)
        for (int c = 0; c < cfg_.cols; ++c) {
            const int i = index(r, c);
            if (c + 1 < cfg_.cols) m = std::max(m, (len(i, i + 1) - dx) / dx);
            if (r + 1 < cfg_.rows) m = std::max(m, (len(i, i + cfg_.cols) - dy) / dy);
        }
    return m;
}

double BandedClothSim::maxDropStretch() const {
    double m = 0.0;
    for (int c = 0; c < cfg_.cols; ++c) {
        const int a = index(0, c), b = index(cfg_.rows - 1, c);
        const double d = dist3(p_.px[a], p_.py[a], p_.pz[a], p_.px[b], p_.py[b], p_.pz[b]);
        m = std::max(m, (d - cfg_.height) / cfg_.height);
    }
    return m;
}


// ---------------------------------------------------------------------------
// BandedStrandSim
// ---------------------------------------------------------------------------
BandedFiber BandedFiber::solid(float radius, float density, float youngsModulus) {
    BandedFiber f;
    const float area = 3.14159265f * radius * radius;
    f.radius = radius;
    f.linearDensity = density * area;
    f.stretchStiffness = youngsModulus * area;
    f.bendingRigidity = youngsModulus * area * radius * radius / 4.0f;
    f.damping = 1e-3f;
    return f;
}

BandedFiber BandedFiber::hair() { return solid(0.035e-3f, 1320.0f, 4e9f); }
BandedFiber BandedFiber::thread() { return BandedFiber{}; }
BandedFiber BandedFiber::ribbon() {
    BandedFiber f;
    f.radius = 1.0e-3f;
    f.linearDensity = 2.0e-3f;
    f.stretchStiffness = 500.0f;
    f.bendingRigidity = 2e-7f;
    f.damping = 2e-3f;
    return f;
}

BandedStrandSim::BandedStrandSim(const BandedStrandConfig& cfg) : cfg_(cfg) {
    cfg_.count = std::max(0, cfg_.count);
    cfg_.nodes = std::max(2, cfg_.nodes);
    cfg_.length = finitePos(cfg_.length, 0.5f);
    cfg_.substeps = std::max(1, cfg_.substeps);
    const BandedFiber d;
    auto& f = cfg_.fiber;
    f.radius = finitePos(f.radius, d.radius);
    f.linearDensity = finitePos(f.linearDensity, d.linearDensity);
    f.stretchStiffness = finitePos(f.stretchStiffness, d.stretchStiffness);
    f.bendingRigidity = finitePos(f.bendingRigidity, d.bendingRigidity);
    f.damping = finiteNonNeg(f.damping, 0.0f);
    cfg_.gravityX = finiteOr(cfg_.gravityX, 0.0f);
    cfg_.gravityY = finiteOr(cfg_.gravityY, -9.81f);
    cfg_.gravityZ = finiteOr(cfg_.gravityZ, 0.0f);
    cfg_.velocityDamping = finiteNonNeg(cfg_.velocityDamping, 1.0f);
    cfg_.settleTolerance = finitePos(cfg_.settleTolerance, 2e-3f);
    spacing_ = cfg_.length / float(cfg_.nodes - 1);

    bundles_.resize((cfg_.count + 3) / 4);
    for (auto& b : bundles_) {
        b.chain.resize(cfg_.nodes);
        b.vel.assign(cfg_.nodes, Lane4x3{});
    }
    for (int s = 0; s < cfg_.count; ++s) {
        auto& b = bundles_[s / 4];
        const int l = s % 4;
        for (int n = 0; n < cfg_.nodes; ++n) {
            const float x = s * cfg_.rootSpacing;
            const float y = cfg_.hangVertical ? cfg_.rootY - n * spacing_ : cfg_.rootY;
            const float z = cfg_.hangVertical ? 0.0f : n * spacing_;
            put3(b.chain.now[n], l, x, y, z);
            put3(b.chain.old[n], l, x, y, z);
            b.chain.invMass[n].v[l] = (cfg_.pinRoots && n == 0) ? 0.0f : invMassAt(n);
        }
    }
}

float BandedStrandSim::invMassAt(int node) const {
    const float share = (node == 0 || node + 1 == cfg_.nodes) ? 0.5f : 1.0f;
    return 1.0f / (cfg_.fiber.linearDensity * spacing_ * share);
}

void BandedStrandSim::pin(int s, int n) {
    if (!valid(s, n)) return;
    auto& b = bundles_[s / 4];
    b.chain.invMass[n].v[s % 4] = 0.0f;
    put3(b.vel[n], s % 4, 0, 0, 0);
}

void BandedStrandSim::unpin(int s, int n) {
    if (!valid(s, n)) return;
    bundles_[s / 4].chain.invMass[n].v[s % 4] = invMassAt(n);
}

bool BandedStrandSim::isPinned(int s, int n) const {
    return valid(s, n) && bundles_[s / 4].chain.invMass[n].v[s % 4] <= 0.0f;
}

void BandedStrandSim::setPosition(int s, int n, float x, float y, float z) {
    if (!valid(s, n)) return;
    auto& c = bundles_[s / 4].chain;
    put3(c.now[n], s % 4, x, y, z);
    put3(c.old[n], s % 4, x, y, z);
}

void BandedStrandSim::setVelocity(int s, int n, float x, float y, float z) {
    if (!valid(s, n)) return;
    put3(bundles_[s / 4].vel[n], s % 4, x, y, z);
}

void BandedStrandSim::position(int s, int n, float& x, float& y, float& z) const {
    x = y = z = 0.0f;
    if (!valid(s, n)) return;
    const auto& v = bundles_[s / 4].chain.now[n];
    x = v.x.v[s % 4]; y = v.y.v[s % 4]; z = v.z.v[s % 4];
}

void BandedStrandSim::velocity(int s, int n, float& x, float& y, float& z) const {
    x = y = z = 0.0f;
    if (!valid(s, n)) return;
    const auto& v = bundles_[s / 4].vel[n];
    x = v.x.v[s % 4]; y = v.y.v[s % 4]; z = v.z.v[s % 4];
}

void BandedStrandSim::enableFiberDrag(const WindField3D& field, const FiberAir& air) {
    wind_ = field;
    air_ = sanitizeFiberAir(air);
    dragOn_ = air_.density > 0.0f;
    for (auto& b : bundles_) b.air.assign(cfg_.nodes, Lane4x3{});
}

FiberDragSample BandedStrandSim::dragAt(int s, int n) const {
    if (!valid(s, n)) return FiberDragSample{};
    const auto& b = bundles_[s / 4];
    const int l = s % 4;
    const Lane4x3& p = b.chain.now[n];
    const Lane4x3& a = b.chain.now[std::max(n - 1, 0)];
    const Lane4x3& c = b.chain.now[std::min(n + 1, cfg_.nodes - 1)];
    float wx, wy, wz;
    wind_.sample(p.x.v[l], p.y.v[l], p.z.v[l], time_, wx, wy, wz);
    const float rx = wx - b.vel[n].x.v[l], ry = wy - b.vel[n].y.v[l], rz = wz - b.vel[n].z.v[l];
    const float tx = c.x.v[l] - a.x.v[l], ty = c.y.v[l] - a.y.v[l], tz = c.z.v[l] - a.z.v[l];
    const float t2 = std::max(tx * tx + ty * ty + tz * tz, kMinLength * kMinLength);
    const float sh = (rx * tx + ry * ty + rz * tz) / t2;
    const float qx = rx - tx * sh, qy = ry - ty * sh, qz = rz - tz * sh;
    return fiberDrag(cfg_.fiber.radius, std::sqrt(qx * qx + qy * qy + qz * qz), air_);
}

void BandedStrandSim::stepBundle(Bundle& b, float h, float damping) {
    auto& c = b.chain;
    const int N = cfg_.nodes;
    const float keep = cfg_.velocityDamping;
    const float gx = cfg_.gravityX * h, gy = cfg_.gravityY * h, gz = cfg_.gravityZ * h;
    const float invH = 1.0f / h;
    c.factorBending(damping, cfg_.useNeon);
    for (int s = 0; s < cfg_.substeps; ++s) {
        for (int n = 0; n < N; ++n) {
            c.old[n] = c.now[n];
            Lane4x3& p = c.now[n];
            Lane4x3& v = b.vel[n];
            for (int l = 0; l < 4; ++l) {
                if (c.invMass[n].v[l] <= 0.0f) continue;
                if (dragOn_) {
                    // The previous vertex has already moved, so take its substep start.
                    const Lane4x3& before = n > 0 ? c.old[n - 1] : c.old[n];
                    const Lane4x3& after = c.now[std::min(n + 1, N - 1)];
                    const float tx = after.x.v[l] - before.x.v[l];
                    const float ty = after.y.v[l] - before.y.v[l];
                    const float tz = after.z.v[l] - before.z.v[l];
                    const float t2 = std::max(tx * tx + ty * ty + tz * tz, kMinLength * kMinLength);
                    const Lane4x3& w = b.air[n];
                    float rx = w.x.v[l] - v.x.v[l], ry = w.y.v[l] - v.y.v[l], rz = w.z.v[l] - v.z.v[l];
                    float sh = (rx * tx + ry * ty + rz * tz) / t2;
                    const float qx = rx - tx * sh, qy = ry - ty * sh, qz = rz - tz * sh;
                    const float speed = std::sqrt(qx * qx + qy * qy + qz * qz);
                    const FiberDragRates rates = fiberDragRates(cfg_.fiber.radius, cfg_.fiber.linearDensity, speed, air_);
                    const float grip = rates.across * h, slide = rates.along * h;
                    const float ga = grip / (1.0f + grip), gs = slide / (1.0f + slide);
                    // Apply the gains after gravity so a falling strand reaches its terminal speed.
                    rx -= gx; ry -= gy; rz -= gz;
                    sh -= (gx * tx + gy * ty + gz * tz) / t2;
                    const float ax = tx * sh, ay = ty * sh, az = tz * sh;
                    const float dx = (rx - ax) * ga + ax * gs;
                    const float dy = (ry - ay) * ga + ay * gs;
                    const float dz = (rz - az) * ga + az * gs;
                    const bool ok = std::isfinite(dx) && std::isfinite(dy) && std::isfinite(dz);
                    v.x.v[l] = (v.x.v[l] + gx + (ok ? dx : 0.0f)) * keep;
                    v.y.v[l] = (v.y.v[l] + gy + (ok ? dy : 0.0f)) * keep;
                    v.z.v[l] = (v.z.v[l] + gz + (ok ? dz : 0.0f)) * keep;
                    p.x.v[l] += v.x.v[l] * h;
                    p.y.v[l] += v.y.v[l] * h;
                    p.z.v[l] += v.z.v[l] * h;
                    continue;
                }
                v.x.v[l] = (v.x.v[l] + gx) * keep;
                v.y.v[l] = (v.y.v[l] + gy) * keep;
                v.z.v[l] = (v.z.v[l] + gz) * keep;
                p.x.v[l] += v.x.v[l] * h;
                p.y.v[l] += v.y.v[l] * h;
                p.z.v[l] += v.z.v[l] * h;
            }
        }
        c.settle(damping, cfg_.settleTolerance, cfg_.useNeon);
        for (int n = 0; n < N; ++n) {
            Lane4x3& v = b.vel[n];
            for (int l = 0; l < 4; ++l) {
                if (c.invMass[n].v[l] <= 0.0f) continue;
                v.x.v[l] = (c.now[n].x.v[l] - c.old[n].x.v[l]) * invH;
                v.y.v[l] = (c.now[n].y.v[l] - c.old[n].y.v[l]) * invH;
                v.z.v[l] = (c.now[n].z.v[l] - c.old[n].z.v[l]) * invH;
            }
        }
    }
}

void BandedStrandSim::step(float dt) {
    if (!(dt > 0.0f) || !std::isfinite(dt) || bundles_.empty()) return;
    const float h = dt / float(cfg_.substeps);
    const float h2 = h * h;
    const auto& f = cfg_.fiber;
    const float stiffest = kBandedMinCompliance / (f.linearDensity * spacing_);
    const float stretch = std::max(spacing_ / (f.stretchStiffness * h2), stiffest);
    const float bend = std::max(spacing_ * spacing_ * spacing_ / (f.bendingRigidity * h2), stiffest);
    const float damping = f.damping / h;
    if (dragOn_) {
        // Sampled serially so that wind callbacks need not be thread-safe.
        for (int s = 0; s < cfg_.count; ++s) {
            Bundle& b = bundles_[s / 4];
            const int l = s % 4;
            for (int n = 0; n < cfg_.nodes; ++n) {
                if (b.chain.invMass[n].v[l] <= 0.0f) continue;
                const Lane4x3& p = b.chain.now[n];
                float wx, wy, wz;
                wind_.sample(p.x.v[l], p.y.v[l], p.z.v[l], time_, wx, wy, wz);
                put3(b.air[n], l, wx, wy, wz);
            }
        }
    }
    forBlocks(pool_, static_cast<int>(bundles_.size()), [&](int b0, int b1) {
        for (int bi = b0; bi < b1; ++bi) {
            auto& b = bundles_[bi];
            const int n = std::min(4, cfg_.count - bi * 4);
            for (int l = 0; l < n; ++l) b.chain.setLane(l, spacing_, stretch, bend);
            stepBundle(b, h, damping);
        }
    });
    time_ += dt;
}

double BandedStrandSim::maxStretch() const {
    double m = 0.0;
    for (int s = 0; s < cfg_.count; ++s) {
        const auto& c = bundles_[s / 4].chain;
        const int l = s % 4;
        for (int n = 0; n + 1 < cfg_.nodes; ++n) {
            const auto& a = c.now[n];
            const auto& b = c.now[n + 1];
            const double d = dist3(a.x.v[l], a.y.v[l], a.z.v[l], b.x.v[l], b.y.v[l], b.z.v[l]);
            m = std::max(m, (d - spacing_) / spacing_);
        }
    }
    return m;
}


// ---------------------------------------------------------------------------
// Cloth3DSim opt-in
// ---------------------------------------------------------------------------
void Cloth3DSim::enableBandedSolver(const ClothBandedParams& params) {
    bandedParams_ = params;
    bandedParams_.damping = finiteNonNeg(params.damping, 0.0f);
    bandedParams_.passes = std::max(1, params.passes);
    if (banded_.rows() != cfg_.rows || banded_.cols() != cfg_.cols) banded_.configure(cfg_.rows, cfg_.cols);
    bandedOn_ = cfg_.rows >= 2 && cfg_.cols >= 2;
}

void Cloth3DSim::prepareBanded(float h) {
    if (!(h > 0.0f)) return;
    const float invH2 = 1.0f / (h * h);
    const float w = 1.0f / finitePos(cfg_.massPerVertex, 0.02f);
    const float stiffest = kBandedMinCompliance * w;
    auto pick = [](float v, float fallback) { return (std::isfinite(v) && v >= 0.0f) ? v : fallback; };
    const auto& bp = bandedParams_;
    BandedGridCoeffs c;
    c.spacingX = c.spacingY = cfg_.spacing;
    c.weftStretch = c.warpStretch = std::max(pick(bp.stretchCompliance, finiteNonNeg(cfg_.distCompliance, 0.0f)) * invH2, stiffest);
    c.weftBend = c.warpBend = std::max(pick(bp.bendCompliance, finiteNonNeg(cfg_.bendCompliance, 0.0f)) * invH2, stiffest);
    const float shearDefault = 0.05f * w / (240.0f * 240.0f);
    c.shear = std::max(pick(bp.shearCompliance, shearDefault) * invH2, stiffest);
    c.damping = bp.damping / h;
    c.useNeon = cfg_.useNeon;
    banded_.prepare(p_, c, bandedPool_);
}

void Cloth3DSim::solveBanded(int iteration) {
    if (iteration < bandedParams_.passes) banded_.solve(p_, bandedPool_);
}


// ---------------------------------------------------------------------------
// Bit-exact snapshots (design follows symplect3d PR #52, src/leaf.rs and src/film.rs)
// ---------------------------------------------------------------------------
namespace {

// Cloth payload: i32 rows, i32 cols, f32 time, then px py pz prevX prevY prevZ vx vy vz invM
// (count floats each).
constexpr size_t kClothFixedBytes = 4 + 4 + 4;
constexpr int kClothArrays = 10;


} // namespace

void BandedClothSim::exportSnapshot(std::vector<uint8_t>& out) const {
    const size_t n = static_cast<size_t>(p_.count);
    SnapshotWriter w(out);
    w.begin(SnapshotSchema::BandedCloth, kClothFixedBytes + sizeof(float) * kClothArrays * n);
    w.i32(cfg_.rows);
    w.i32(cfg_.cols);
    w.f32(time_);
    const std::vector<float>* arrays[kClothArrays] = {&p_.px, &p_.py, &p_.pz, &p_.prevX, &p_.prevY,
                                                     &p_.prevZ, &p_.vx, &p_.vy, &p_.vz, &p_.invM};
    for (const auto* a : arrays)
        for (size_t i = 0; i < n; ++i) w.f32((*a)[i]);
    w.finish();
}

SnapshotError BandedClothSim::restoreSnapshot(const uint8_t* data, size_t size) {
    SnapshotReader r(nullptr, 0);
    const SnapshotError opened = openSnapshot(data, size, SnapshotSchema::BandedCloth, r);
    if (opened != SnapshotError::Ok) return opened;
    int32_t rows = 0, cols = 0;
    float time = 0.0f;
    if (!r.i32(rows) || !r.i32(cols) || !r.f32(time)) return SnapshotError::MalformedPayload;
    if (rows != cfg_.rows || cols != cfg_.cols) return SnapshotError::DimensionMismatch;
    const size_t n = static_cast<size_t>(p_.count);
    const size_t need = sizeof(float) * kClothArrays * n;
    if (r.remaining() != need) return r.remaining() < need ? SnapshotError::MalformedPayload : SnapshotError::TrailingBytes;
    if (!std::isfinite(time)) return SnapshotError::NonFinite;
    if (time < 0.0f) return SnapshotError::InvalidBoundary;

    const uint8_t* body = data + (size - r.remaining());
    auto at = [&](int a, size_t i) {
        uint32_t bits = 0;
        const uint8_t* p = body + sizeof(float) * (static_cast<size_t>(a) * n + i);
        for (int b = 0; b < 4; ++b) bits |= static_cast<uint32_t>(p[b]) << (8 * b);
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    };
    for (int a = 0; a < kClothArrays; ++a) {
        for (size_t i = 0; i < n; ++i) {
            const float v = at(a, i);
            if (!std::isfinite(v)) return SnapshotError::NonFinite;
            if (a == kClothArrays - 1 && v < 0.0f) return SnapshotError::NegativeMass;
        }
    }
    std::vector<float>* arrays[kClothArrays] = {&p_.px, &p_.py, &p_.pz, &p_.prevX, &p_.prevY,
                                               &p_.prevZ, &p_.vx, &p_.vy, &p_.vz, &p_.invM};
    for (int a = 0; a < kClothArrays; ++a)
        for (size_t i = 0; i < n; ++i) (*arrays[a])[i] = at(a, i);
    time_ = time;
    return SnapshotError::Ok;
}

uint64_t BandedClothSim::stateHash() const {
    uint64_t h = 0xcbf29ce484222325ull;
    hashU32(h, static_cast<uint32_t>(p_.count));
    hashF32(h, time_);
    const std::vector<float>* arrays[kClothArrays] = {&p_.px, &p_.py, &p_.pz, &p_.prevX, &p_.prevY,
                                                     &p_.prevZ, &p_.vx, &p_.vy, &p_.vz, &p_.invM};
    for (const auto* a : arrays)
        for (int i = 0; i < p_.count; ++i) hashF32(h, (*a)[i]);
    return h;
}

namespace {

// Strand payload: i32 count, i32 nodes, i32 bundles, u8 dragOn, u8 hasAir, f32 time,
// then per bundle and per node: now.xyz, old.xyz, vel.xyz (4 lanes each), invMass (4 lanes),
// and when hasAir: air.xyz (4 lanes).
constexpr size_t kStrandFixedBytes = 4 + 4 + 4 + 1 + 1 + 4;

} // namespace

void BandedStrandSim::exportSnapshot(std::vector<uint8_t>& out) const {
    const size_t nb = bundles_.size();
    const size_t nodes = static_cast<size_t>(std::max(cfg_.nodes, 0));
    bool hasAir = nb > 0;
    for (const Bundle& b : bundles_) hasAir = hasAir && b.air.size() == nodes;
    const size_t perNode = sizeof(float) * 4 * (10 + (hasAir ? 3 : 0));
    SnapshotWriter w(out);
    w.begin(SnapshotSchema::BandedStrand, kStrandFixedBytes + perNode * nodes * nb);
    w.i32(cfg_.count);
    w.i32(cfg_.nodes);
    w.i32(static_cast<int32_t>(nb));
    w.u8(dragOn_ ? 1 : 0);
    w.u8(hasAir ? 1 : 0);
    w.f32(time_);
    for (const Bundle& b : bundles_) {
        for (size_t n = 0; n < nodes; ++n) {
            const Lane4x3* v3s[3] = {&b.chain.now[n], &b.chain.old[n], &b.vel[n]};
            for (const Lane4x3* v : v3s)
                for (const Lane4* c : {&v->x, &v->y, &v->z})
                    for (int l = 0; l < 4; ++l) w.f32(c->v[l]);
            for (int l = 0; l < 4; ++l) w.f32(b.chain.invMass[n].v[l]);
            if (hasAir)
                for (const Lane4* c : {&b.air[n].x, &b.air[n].y, &b.air[n].z})
                    for (int l = 0; l < 4; ++l) w.f32(c->v[l]);
        }
    }
    w.finish();
}

SnapshotError BandedStrandSim::restoreSnapshot(const uint8_t* data, size_t size) {
    SnapshotReader r(nullptr, 0);
    const SnapshotError opened = openSnapshot(data, size, SnapshotSchema::BandedStrand, r);
    if (opened != SnapshotError::Ok) return opened;
    int32_t count = 0, nodes = 0, nb = 0;
    uint8_t dragOn = 0, hasAir = 0;
    float time = 0.0f;
    if (!r.i32(count) || !r.i32(nodes) || !r.i32(nb) || !r.u8(dragOn) || !r.u8(hasAir) || !r.f32(time)) {
        return SnapshotError::MalformedPayload;
    }
    if (count != cfg_.count || nodes != cfg_.nodes || nb < 0 || static_cast<size_t>(nb) != bundles_.size()) {
        return SnapshotError::DimensionMismatch;
    }
    if (dragOn > 1 || hasAir > 1) return SnapshotError::MalformedPayload;
    const size_t N = static_cast<size_t>(std::max(nodes, 0));
    bool localAir = !bundles_.empty();
    for (const Bundle& b : bundles_) localAir = localAir && b.air.size() == N;
    // The cached air buffer is allocated when fiber drag is enabled; restoring must not allocate,
    // so the snapshot has to carry air exactly when this solver has the buffer.
    if ((hasAir != 0) != localAir) return SnapshotError::DimensionMismatch;
    const size_t lanesPerNode = 4 * (10 + (hasAir ? 3 : 0));
    const size_t need = sizeof(float) * lanesPerNode * N * static_cast<size_t>(nb);
    if (r.remaining() != need) return r.remaining() < need ? SnapshotError::MalformedPayload : SnapshotError::TrailingBytes;
    if (!std::isfinite(time)) return SnapshotError::NonFinite;
    if (time < 0.0f) return SnapshotError::InvalidBoundary;

    const uint8_t* body = data + (size - r.remaining());
    auto at = [&](size_t k) {
        uint32_t bits = 0;
        const uint8_t* p = body + sizeof(float) * k;
        for (int b = 0; b < 4; ++b) bits |= static_cast<uint32_t>(p[b]) << (8 * b);
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    };
    const size_t perBundle = lanesPerNode * N;
    for (size_t bi = 0; bi < static_cast<size_t>(nb); ++bi) {
        for (size_t n = 0; n < N; ++n) {
            const size_t base = bi * perBundle + n * lanesPerNode;
            for (size_t k = 0; k < lanesPerNode; ++k) {
                if (!std::isfinite(at(base + k))) return SnapshotError::NonFinite;
            }
            for (int l = 0; l < 4; ++l) {
                if (at(base + 36 + static_cast<size_t>(l)) < 0.0f) return SnapshotError::NegativeMass;
            }
        }
    }
    for (size_t bi = 0; bi < static_cast<size_t>(nb); ++bi) {
        Bundle& b = bundles_[bi];
        for (size_t n = 0; n < N; ++n) {
            size_t k = bi * perBundle + n * lanesPerNode;
            Lane4x3* v3s[3] = {&b.chain.now[n], &b.chain.old[n], &b.vel[n]};
            for (Lane4x3* v : v3s)
                for (Lane4* c : {&v->x, &v->y, &v->z})
                    for (int l = 0; l < 4; ++l) c->v[l] = at(k++);
            for (int l = 0; l < 4; ++l) b.chain.invMass[n].v[l] = at(k++);
            if (hasAir)
                for (Lane4* c : {&b.air[n].x, &b.air[n].y, &b.air[n].z})
                    for (int l = 0; l < 4; ++l) c->v[l] = at(k++);
        }
    }
    dragOn_ = dragOn != 0;
    time_ = time;
    return SnapshotError::Ok;
}

uint64_t BandedStrandSim::stateHash() const {
    uint64_t h = 0xcbf29ce484222325ull;
    hashU32(h, static_cast<uint32_t>(cfg_.count));
    hashU32(h, static_cast<uint32_t>(cfg_.nodes));
    hashU32(h, dragOn_ ? 1u : 0u);
    hashF32(h, time_);
    for (const Bundle& b : bundles_) {
        const size_t nodes = b.chain.now.size();
        for (size_t n = 0; n < nodes; ++n) {
            const Lane4x3* v3s[3] = {&b.chain.now[n], &b.chain.old[n], &b.vel[n]};
            for (const Lane4x3* v : v3s)
                for (const Lane4* c : {&v->x, &v->y, &v->z})
                    for (int l = 0; l < 4; ++l) hashF32(h, c->v[l]);
            for (int l = 0; l < 4; ++l) hashF32(h, b.chain.invMass[n].v[l]);
            // b.air is resampled from the wind at the start of every step, so it is not state.
        }
    }
    return h;
}


// ---------------------------------------------------------------------------
// S13: refined drawing mesh and opt-in weave export.
// Ported from symplect3d src/cloth.rs, Cloth::refine / refined_mesh_with_weave
// (commits 26b5318 and 64da466, PR #116). MIT License, Copyright (c) 2026 tuzumi minami.
// ---------------------------------------------------------------------------
namespace {

struct RV3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

// One position of a uniform cubic B-spline: the segment and the weights of four points.
struct SplineSample {
    int segment = 0;
    float w[4] = {0, 0, 0, 0};
    float d[4] = {0, 0, 0, 0};  // derivative of the weights by the segment parameter
};

SplineSample splineSample(int count, int factor, int k) {
    SplineSample s;
    // The last sample ends the last segment instead of starting another.
    s.segment = std::min(k / factor, count - 2);
    const float t = float(k - s.segment * factor) / float(factor);
    const float r = 1.0f - t;
    s.w[0] = r * r * r;
    s.w[1] = (3.0f * t - 6.0f) * t * t + 4.0f;
    s.w[2] = ((3.0f - 3.0f * t) * t + 3.0f) * t + 1.0f;
    s.w[3] = t * t * t;
    for (float& v : s.w) v /= 6.0f;
    s.d[0] = -r * r;
    s.d[1] = (3.0f * t - 4.0f) * t;
    s.d[2] = (2.0f - 3.0f * t) * t + 1.0f;
    s.d[3] = t * t;
    for (float& v : s.d) v *= 0.5f;
    return s;
}

// The four control points, with mirrored ones beyond the ends.
template <class At>
void splinePoints(const SplineSample& s, int count, At at, RV3 p[4]) {
    const int i = s.segment;
    p[1] = at(i);
    p[2] = at(i + 1);
    if (i == 0) {
        const RV3 a = at(0), b = at(1);
        p[0] = RV3{a.x * 2.0f - b.x, a.y * 2.0f - b.y, a.z * 2.0f - b.z};
    } else {
        p[0] = at(i - 1);
    }
    if (i + 2 == count) {
        const RV3 a = at(count - 1), b = at(count - 2);
        p[3] = RV3{a.x * 2.0f - b.x, a.y * 2.0f - b.y, a.z * 2.0f - b.z};
    } else {
        p[3] = at(i + 2);
    }
}

template <class At>
RV3 splineBlend(const SplineSample& s, int count, At at) {
    RV3 p[4];
    splinePoints(s, count, at, p);
    const float* w = s.w;
    return RV3{p[0].x * w[0] + p[1].x * w[1] + p[2].x * w[2] + p[3].x * w[3],
               p[0].y * w[0] + p[1].y * w[1] + p[2].y * w[2] + p[3].y * w[3],
               p[0].z * w[0] + p[1].z * w[1] + p[2].z * w[2] + p[3].z * w[3]};
}

// Value and derivative. The slope weights add up to zero, so differences from one point
// lose less to rounding and give exactly zero for equal points.
template <class At>
void splineEvaluate(const SplineSample& s, int count, At at, RV3& value, RV3& slope) {
    RV3 p[4];
    splinePoints(s, count, at, p);
    const float* w = s.w;
    const float* d = s.d;
    value = RV3{p[0].x * w[0] + p[1].x * w[1] + p[2].x * w[2] + p[3].x * w[3],
                p[0].y * w[0] + p[1].y * w[1] + p[2].y * w[2] + p[3].y * w[3],
                p[0].z * w[0] + p[1].z * w[1] + p[2].z * w[2] + p[3].z * w[3]};
    const RV3 a{p[0].x - p[1].x, p[0].y - p[1].y, p[0].z - p[1].z};
    const RV3 b{p[2].x - p[1].x, p[2].y - p[1].y, p[2].z - p[1].z};
    const RV3 c{p[3].x - p[1].x, p[3].y - p[1].y, p[3].z - p[1].z};
    slope = RV3{a.x * d[0] + b.x * d[2] + c.x * d[3],
                a.y * d[0] + b.y * d[2] + c.y * d[3],
                a.z * d[0] + b.z * d[2] + c.z * d[3]};
}

bool finite3(const RV3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

RV3 normalizeOrZero(const RV3& v) {
    const float len2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (!(len2 > 0.0f) || !std::isfinite(len2)) return RV3{};
    const float inv = 1.0f / std::sqrt(len2);
    const RV3 out{v.x * inv, v.y * inv, v.z * inv};
    return finite3(out) ? out : RV3{};
}

// Removes the component along the unit normal and normalizes; zero if nothing is left.
RV3 flattenOnto(const RV3& t, const RV3& n) {
    const float d = t.x * n.x + t.y * n.y + t.z * n.z;
    return normalizeOrZero(RV3{t.x - n.x * d, t.y - n.y * d, t.z - n.z * d});
}

// Any unit vector orthogonal to the unit normal n.
RV3 anyOrthogonal(const RV3& n) {
    const float ax = std::fabs(n.x), ay = std::fabs(n.y), az = std::fabs(n.z);
    RV3 axis{};
    if (ax <= ay && ax <= az) axis.x = 1.0f;
    else if (ay <= az) axis.y = 1.0f;
    else axis.z = 1.0f;
    const RV3 c{n.y * axis.z - n.z * axis.y, n.z * axis.x - n.x * axis.z, n.x * axis.y - n.y * axis.x};
    return flattenOnto(c, n);
}

constexpr long long kMaxRefinedVertices = 1LL << 26;

bool refinedSize(int cols, int rows, int factor, int& fineCols, int& fineRows) {
    if (factor < 1 || cols < 2 || rows < 2) return false;
    const long long fc = static_cast<long long>(cols - 1) * factor + 1;
    const long long fr = static_cast<long long>(rows - 1) * factor + 1;
    if (fc > kMaxRefinedVertices || fr > kMaxRefinedVertices || fc * fr > kMaxRefinedVertices) return false;
    fineCols = static_cast<int>(fc);
    fineRows = static_cast<int>(fr);
    return true;
}

void fitFloats(std::vector<float>& v, size_t n) {
    if (v.size() != n) v.resize(n);
}

bool buildRefined(const BandedClothSim& sim, int factor, ClothMesh& mesh, ClothWeave* weave) {
    const int cols = sim.config().cols;
    const int rows = sim.config().rows;
    int fc = 0, fr = 0;
    if (!refinedSize(cols, rows, factor, fc, fr)) return false;
    const ParticleSoA& p = sim.particles();
    const size_t n = static_cast<size_t>(cols) * static_cast<size_t>(rows);
    if (p.px.size() < n || p.py.size() < n || p.pz.size() < n) return false;
    auto get = [&](int r, int c) {
        const size_t i = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c);
        return RV3{p.px[i], p.py[i], p.pz[i]};
    };
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p.px[i]) || !std::isfinite(p.py[i]) || !std::isfinite(p.pz[i])) return false;
    }

    // Check mirrored overflow before touching the outputs, so a rejected export leaves them unchanged.
    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < fc; ++k) {
            const SplineSample s = splineSample(cols, factor, k);
            RV3 point, slope;
            splineEvaluate(s, cols, [&](int c) { return get(row, c); }, point, slope);
            if (!finite3(point) || !finite3(slope)) return false;
        }
    }
    for (int j = 0; j < fr; ++j) {
        const SplineSample s = splineSample(rows, factor, j);
        for (int k = 0; k < fc; ++k) {
            auto columnPoint = [&](int r) {
                const SplineSample cs = splineSample(cols, factor, k);
                RV3 pnt, sl;
                splineEvaluate(cs, cols, [&](int c) { return get(r, c); }, pnt, sl);
                return pnt;
            };
            RV3 point, down;
            splineEvaluate(s, rows, columnPoint, point, down);
            if (!finite3(point)) return false;
        }
    }

    // Evaluate the tensor product one direction at a time: first along every row.
    // scratch layout: points xyz then slopes xyz.
    const size_t mid = static_cast<size_t>(rows) * static_cast<size_t>(fc);
    fitFloats(mesh.scratch, mid * 6);
    float* scratch = mesh.scratch.data();
    for (int row = 0; row < rows; ++row) {
        for (int k = 0; k < fc; ++k) {
            const SplineSample s = splineSample(cols, factor, k);
            RV3 point, slope;
            splineEvaluate(s, cols, [&](int c) { return get(row, c); }, point, slope);
            if (!finite3(point) || !finite3(slope)) return false;
            const size_t m = static_cast<size_t>(row) * static_cast<size_t>(fc) + static_cast<size_t>(k);
            scratch[m] = point.x;
            scratch[mid + m] = point.y;
            scratch[2 * mid + m] = point.z;
            scratch[3 * mid + m] = slope.x;
            scratch[4 * mid + m] = slope.y;
            scratch[5 * mid + m] = slope.z;
        }
    }

    const size_t total = static_cast<size_t>(fc) * static_cast<size_t>(fr);
    fitFloats(mesh.px, total); fitFloats(mesh.py, total); fitFloats(mesh.pz, total);
    fitFloats(mesh.nx, total); fitFloats(mesh.ny, total); fitFloats(mesh.nz, total);
    mesh.columns = fc;
    mesh.rows = fr;
    if (weave) {
        fitFloats(weave->u, total); fitFloats(weave->v, total);
        fitFloats(weave->tx, total); fitFloats(weave->ty, total); fitFloats(weave->tz, total);
        weave->columns = fc;
        weave->rows = fr;
    }

    for (int j = 0; j < fr; ++j) {
        const SplineSample s = splineSample(rows, factor, j);
        for (int k = 0; k < fc; ++k) {
            auto pointAt = [&](int r) {
                const size_t m = static_cast<size_t>(r) * static_cast<size_t>(fc) + static_cast<size_t>(k);
                return RV3{scratch[m], scratch[mid + m], scratch[2 * mid + m]};
            };
            auto slopeAt = [&](int r) {
                const size_t m = static_cast<size_t>(r) * static_cast<size_t>(fc) + static_cast<size_t>(k);
                return RV3{scratch[3 * mid + m], scratch[4 * mid + m], scratch[5 * mid + m]};
            };
            RV3 point, down;
            splineEvaluate(s, rows, pointAt, point, down);
            const RV3 right = splineBlend(s, rows, slopeAt);
            if (!finite3(point)) return false;
            const RV3 cr{down.y * right.z - down.z * right.y, down.z * right.x - down.x * right.z,
                         down.x * right.y - down.y * right.x};
            const RV3 normal = normalizeOrZero(cr);
            const size_t o = static_cast<size_t>(j) * static_cast<size_t>(fc) + static_cast<size_t>(k);
            mesh.px[o] = point.x; mesh.py[o] = point.y; mesh.pz[o] = point.z;
            mesh.nx[o] = normal.x; mesh.ny[o] = normal.y; mesh.nz[o] = normal.z;
            if (weave) {
                RV3 t{};
                if (!(normal.x == 0.0f && normal.y == 0.0f && normal.z == 0.0f)) {
                    // Where the weave is all but collapsed, the normal is mostly rounding
                    // error and can lie near 'down'. The second pass removes what the first leaves.
                    t = flattenOnto(flattenOnto(down, normal), normal);
                    if (t.x == 0.0f && t.y == 0.0f && t.z == 0.0f) t = anyOrthogonal(normal);
                }
                weave->tx[o] = t.x; weave->ty[o] = t.y; weave->tz[o] = t.z;
                weave->u[o] = float(k) / float(fc - 1);
                weave->v[o] = float(j) / float(fr - 1);
            }
        }
    }

    const size_t cells = static_cast<size_t>(fc - 1) * static_cast<size_t>(fr - 1);
    if (mesh.triangles.size() != cells * 6) mesh.triangles.resize(cells * 6);
    size_t w = 0;
    for (int j = 1; j < fr; ++j) {
        for (int k = 1; k < fc; ++k) {
            const std::uint32_t d = static_cast<std::uint32_t>(j * fc + k);
            const std::uint32_t a = d - static_cast<std::uint32_t>(fc) - 1;
            const std::uint32_t b = d - static_cast<std::uint32_t>(fc);
            const std::uint32_t c = d - 1;
            mesh.triangles[w++] = a; mesh.triangles[w++] = c; mesh.triangles[w++] = b;
            mesh.triangles[w++] = b; mesh.triangles[w++] = c; mesh.triangles[w++] = d;
        }
    }
    return true;
}

} // namespace

bool BandedClothSim::refinedMesh(int factor, ClothMesh& out) const {
    return buildRefined(*this, factor, out, nullptr);
}

bool BandedClothSim::refinedMeshWithWeave(int factor, ClothMesh& mesh, ClothWeave& weave) const {
    return buildRefined(*this, factor, mesh, &weave);
}

} // namespace mphys
