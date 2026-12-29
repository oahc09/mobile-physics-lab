// Ported from symplect3d (src/leaf.rs, src/field.rs). Copyright (c) 2026 tuzumi minami. MIT License.
#include "mphys/falling_leaf.hpp"

#include "mphys/mobile_perf.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/sdf_scene.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace mphys {

namespace {

constexpr int kLanes = FallingLeaves::kLanes;
constexpr float kPiF = 3.14159265358979323846f;
constexpr float kTauF = 6.28318530717958647692f;
// Mean of |s|^3 over an ellipse divided by the mean of s^2: 32 / (15 pi).
constexpr float kRimSpeed = 0.6790611f;
// Share of the wind speed that adds to the spin damping (fitted in symplect3d).
constexpr float kWakeDamping = 0.1f;
constexpr float kOpen = std::numeric_limits<float>::infinity();

enum Lane : int { PX, PY, PZ, VX, VY, VZ, WX, WY, WZ, QX, QY, QZ, QW, SZ, kStateLanes };
// Sleep bookkeeping lanes follow the state lanes.
enum SleepLane : int { REST = kStateLanes, AX, AY, AZ, kAllLanes };
constexpr float kSleepFrames = 20.0f;
constexpr float kWakeAir = 0.2f;

struct V3 { float x, y, z; };
struct Q4 { float x, y, z, w; };

inline V3 v3(const Vec3& v) { return {float(v.x), float(v.y), float(v.z)}; }
inline Vec3 d3(V3 v) { return {v.x, v.y, v.z}; }
inline V3 plus(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 mul(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline bool finite(V3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline bool finite(Q4 q) { return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w); }
inline bool finiteD(const Vec3& v) { return finite(v3(v)); }
inline Q4 inverse(Q4 q) { return {-q.x, -q.y, -q.z, q.w}; }
inline V3 rotate(Q4 q, V3 v) {
    const V3 axis{q.x, q.y, q.z};
    V3 t = cross(axis, v);
    t = plus(t, t);
    const V3 u = cross(axis, t);
    return {v.x + q.w * t.x + u.x, v.y + q.w * t.y + u.y, v.z + q.w * t.z + u.z};
}
inline bool normalizeQ(const Quat& in, Q4& out) {
    Q4 q{float(in.x), float(in.y), float(in.z), float(in.w)};
    const float n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (!std::isfinite(n) || n < 1e-6f) return false;
    out = {q.x / n, q.y / n, q.z / n, q.w / n};
    return true;
}
inline V3 unitOr(V3 v, V3 fallback) {
    const float l = std::sqrt(dot(v, v));
    return (l > 1e-12f && std::isfinite(l)) ? mul(v, 1.0f / l) : fallback;
}

// Smooth deterministic sine for the ambient wind pattern.
inline float waveSin(float x) {
    float t = x * (1.0f / kTauF);
    t -= std::floor(t + 0.5f);           // [-0.5, 0.5]
    const float a = t * kTauF;           // [-pi, pi]
    // Parabolic approximation with one refinement step.
    const float y = (4.0f / kPiF) * a - (4.0f / (kPiF * kPiF)) * a * std::fabs(a);
    return 0.225f * (y * std::fabs(y) - y) + y;
}
inline float waveCos(float x) { return waveSin(x + 0.5f * kPiF); }

inline float falloff(float d, float r) {
    if (!(d < r)) return 0.0f;
    const float s = 1.0f - d / r;
    return s * s * (3.0f - 2.0f * s);
}

// ---------------------------------------------------------------------------
// 4-wide float vectors. Both backends run the same kernel with the same order
// of operations; the file is compiled with -ffp-contract=off.
// ---------------------------------------------------------------------------
struct Scalar4 {
    float v[4];
    static Scalar4 load(const float* p) { return {{p[0], p[1], p[2], p[3]}}; }
    static Scalar4 splat(float s) { return {{s, s, s, s}}; }
    void store(float* p) const { p[0] = v[0]; p[1] = v[1]; p[2] = v[2]; p[3] = v[3]; }
    friend Scalar4 operator+(Scalar4 a, Scalar4 b) { return {{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}}; }
    friend Scalar4 operator-(Scalar4 a, Scalar4 b) { return {{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3]}}; }
    friend Scalar4 operator*(Scalar4 a, Scalar4 b) { return {{a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]}}; }
    friend Scalar4 operator/(Scalar4 a, Scalar4 b) { return {{a.v[0] / b.v[0], a.v[1] / b.v[1], a.v[2] / b.v[2], a.v[3] / b.v[3]}}; }
    friend Scalar4 operator-(Scalar4 a) { return {{-a.v[0], -a.v[1], -a.v[2], -a.v[3]}}; }
    friend Scalar4 vsqrt(Scalar4 a) { return {{std::sqrt(a.v[0]), std::sqrt(a.v[1]), std::sqrt(a.v[2]), std::sqrt(a.v[3])}}; }
    friend Scalar4 vabs(Scalar4 a) { return {{std::fabs(a.v[0]), std::fabs(a.v[1]), std::fabs(a.v[2]), std::fabs(a.v[3])}}; }
};

#ifdef __ARM_NEON
struct Neon4 {
    float32x4_t v;
    static Neon4 load(const float* p) { return {vld1q_f32(p)}; }
    static Neon4 splat(float s) { return {vdupq_n_f32(s)}; }
    void store(float* p) const { vst1q_f32(p, v); }
    friend Neon4 operator+(Neon4 a, Neon4 b) { return {vaddq_f32(a.v, b.v)}; }
    friend Neon4 operator-(Neon4 a, Neon4 b) { return {vsubq_f32(a.v, b.v)}; }
    friend Neon4 operator*(Neon4 a, Neon4 b) { return {vmulq_f32(a.v, b.v)}; }
    friend Neon4 operator-(Neon4 a) { return {vnegq_f32(a.v)}; }
    friend Neon4 vabs(Neon4 a) { return {vabsq_f32(a.v)}; }
#if defined(__aarch64__) || defined(_M_ARM64)
    friend Neon4 operator/(Neon4 a, Neon4 b) { return {vdivq_f32(a.v, b.v)}; }
    friend Neon4 vsqrt(Neon4 a) { return {vsqrtq_f32(a.v)}; }
#else
    // 32-bit NEON has no exact divide or sqrt; keep IEEE rounding lane by lane.
    friend Neon4 operator/(Neon4 a, Neon4 b) {
        alignas(16) float x[4], y[4];
        a.store(x); b.store(y);
        (Scalar4::load(x) / Scalar4::load(y)).store(x);
        return load(x);
    }
    friend Neon4 vsqrt(Neon4 a) {
        alignas(16) float x[4];
        a.store(x);
        vsqrt(Scalar4::load(x)).store(x);
        return load(x);
    }
#endif
};
#endif

template <class V>
struct VV { V x, y, z; };
template <class V>
struct VQ { V x, y, z, w; };

template <class V> inline V vdot(const VV<V>& a, const VV<V>& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class V> inline VV<V> vcross(const VV<V>& a, const VV<V>& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class V> inline VV<V> vrotate(const VQ<V>& q, const VV<V>& v) {
    const VV<V> axis{q.x, q.y, q.z};
    VV<V> t = vcross(axis, v);
    t = {t.x + t.x, t.y + t.y, t.z + t.z};
    const VV<V> u = vcross(axis, t);
    return {v.x + q.w * t.x + u.x, v.y + q.w * t.y + u.y, v.z + q.w * t.z + u.z};
}

struct alignas(16) L4 { float v[kLanes]; };

// Four leaves in the axes of their blades.
struct alignas(16) Flight {
    L4 velocity[3];   // relative to the air
    L4 spin[3];
    L4 turn[4];
    L4 start[3];
    L4 moved[3];      // displacement since the start of the step, world space
    L4 wind[3];
    L4 size;
    L4 mass;          // 1 + added mass, per leaf mass
    L4 inertia[3];
    L4 gap;
    L4 reach;
};

inline V3 get3(const L4* a, int l) { return {a[0].v[l], a[1].v[l], a[2].v[l]}; }
inline void set3(L4* a, int l, V3 v) { a[0].v[l] = v.x; a[1].v[l] = v.y; a[2].v[l] = v.z; }
inline Q4 getQ(const Flight& f, int l) { return {f.turn[0].v[l], f.turn[1].v[l], f.turn[2].v[l], f.turn[3].v[l]}; }
inline void setQ(Flight& f, int l, Q4 q) { f.turn[0].v[l] = q.x; f.turn[1].v[l] = q.y; f.turn[2].v[l] = q.z; f.turn[3].v[l] = q.w; }

struct Solver {
    float h = 0.0f;
    V3 fall{0, 0, 0};
    float halfA = 0.0f, halfB = 0.0f;
    float clearance = 0.0f;
    float friction = 0.0f;
    V3 inertia{0, 0, 0};
    V3 rim{0, 0, 0};
    V3 added{0, 0, 0};
    float normalDrag = 0.0f;
    float edgeDrag = 0.0f;
    float liftX = 0.0f, liftZ = 0.0f;
    float transLift = 0.0f;
    float damping = 1.0f;
};

bool makeSolver(const LeafSpec& s, const EllipticAddedMass& am, const LeafStep& step, Solver& o) {
    o.h = step.dt / float(step.substeps);
    o.halfA = 0.5f * s.length;
    o.halfB = 0.5f * s.width;
    const double a = o.halfA, b = o.halfB;
    const double air = double(step.airDensity) / double(s.areaDensity);
    const double area = kPi * a * b;
    o.added = {float(am.broadside * air / area), float(am.aboutA * air / area), float(am.aboutB * air / area)};
    const float drag = 0.5f * float(air) * o.h;
    const float lift = s.spinLift * float(air) * o.h;
    o.fall = mul(v3(step.gravity), o.h);
    o.clearance = 0.5f * s.thickness;
    o.friction = s.friction;
    o.inertia = {0.25f * (o.halfB * o.halfB), 0.25f * (o.halfA * o.halfA + o.halfB * o.halfB), 0.25f * (o.halfA * o.halfA)};
    o.rim = {kRimSpeed * o.halfB, kRimSpeed * std::max(o.halfA, o.halfB), kRimSpeed * o.halfA};
    o.normalDrag = drag * s.normalDrag;
    o.edgeDrag = drag * s.edgeDrag;
    o.liftX = lift * o.halfB;
    o.liftZ = lift * o.halfA;
    // Translational circulation Gamma_T = -C_T * l * |v| * sin(2 alpha) = -2 C_T l (u_t u_n / |v|).
    // Per unit area and leaf mass this is independent of the plate size.
    o.transLift = s.translationalLift * float(air) * o.h;
    o.damping = s.angularDamping;
    return std::isfinite(o.normalDrag) && std::isfinite(o.edgeDrag) && finite(o.fall) && finite(o.added) &&
           std::isfinite(o.liftX) && std::isfinite(o.liftZ) && std::isfinite(o.transLift) && o.h > 0.0f;
}

template <class V>
void advance(const Solver& s, Flight& f) {
    const V one = V::splat(1.0f), halfC = V::splat(0.5f), two = V::splat(2.0f);
    const V h = V::splat(s.h);
    const VQ<V> turn{V::load(f.turn[0].v), V::load(f.turn[1].v), V::load(f.turn[2].v), V::load(f.turn[3].v)};
    const VV<V> u{V::load(f.velocity[0].v), V::load(f.velocity[1].v), V::load(f.velocity[2].v)};
    const VV<V> w{V::load(f.spin[0].v), V::load(f.spin[1].v), V::load(f.spin[2].v)};
    const V size = V::load(f.size.v);
    const V mass = V::load(f.mass.v);
    const VV<V> I{V::load(f.inertia[0].v), V::load(f.inertia[1].v), V::load(f.inertia[2].v)};

    const VQ<V> inv{-turn.x, -turn.y, -turn.z, turn.w};
    const VV<V> fall = vrotate(inv, VV<V>{V::splat(s.fall.x), V::splat(s.fall.y), V::splat(s.fall.z)});
    const VV<V> v{u.x + fall.x, u.y + fall.y / mass, u.z + fall.z};

    const V speed = vsqrt(vdot(u, u));

    // Circulation lift: rotational C_R plus translational C_T, applied with the implicit
    // midpoint rule so that the lift does no work.
    V tx = halfC * V::splat(s.liftX) * size * w.x;
    V tz = halfC * V::splat(s.liftZ) * size * w.z;
    if (s.transLift != 0.0f) {
        const V k = halfC * V::splat(s.transLift) / (speed + V::splat(1e-6f));
        tx = tx + k * (u.z * u.y);
        tz = tz - k * (u.x * u.y);
    }
    const VV<V> r{v.x - tz * v.y, mass * v.y + tz * v.x - tx * v.z, v.z + tx * v.y};
    const V tx2 = tx * tx, tz2 = tz * tz, txz = tx * tz;
    const V d = one / (mass + tx2 + tz2);
    V ux = ((mass + tx2) * r.x - tz * r.y + txz * r.z) * d;
    V uy = (tz * r.x + r.y - tx * r.z) * d;
    V uz = (txz * r.x + tx * r.y + (mass + tz2) * r.z) * d;

    // Added-mass (Munk) moment turns the blade broadside to its motion.
    const V moment = h * size * V::splat(s.added.x) * u.y;
    const V ax = I.x * w.x + moment * u.z;
    const V ay = I.y * w.y;
    const V az = I.z * w.z - moment * u.x;

    // Implicit anisotropic drag.
    const V through = V::splat(s.normalDrag), along = V::splat(s.edgeDrag);
    const V slide = one / (one + along * speed);
    ux = ux * slide;
    uz = uz * slide;
    uy = mass * uy / (mass + through * speed);

    // Implicit angular damping.
    const V area = size * size;
    const V calm = V::splat(kWakeDamping) * speed;
    const V damp = V::splat(s.damping);
    const V dThrough = through * damp, dAlong = along * damp;
    const V rimX = V::splat(s.rim.x) * size * vabs(w.x);
    const V rimY = V::splat(s.rim.y) * size * vabs(w.y);
    const V rimZ = V::splat(s.rim.z) * size * vabs(w.z);
    const VV<V> nw{
        ax / (I.x + dThrough * (V::splat(s.inertia.x) * area) * (calm + rimX)),
        ay / (I.y + dAlong * (V::splat(s.inertia.y) * area) * (speed + rimY)),
        az / (I.z + dThrough * (V::splat(s.inertia.z) * area) * (calm + rimZ))};

    // Cayley rotation about the midpoint spin; momenta stay fixed in the world.
    VV<V> p{ux, mass * uy, uz};
    VV<V> A{I.x * nw.x, I.y * nw.y, I.z * nw.z};
    const VV<V> gyro = vcross(A, nw);
    const V hh = halfC * h;
    const VV<V> hs{hh * (nw.x + hh * gyro.x / I.x), hh * (nw.y + hh * gyro.y / I.y), hh * (nw.z + hh * gyro.z / I.z)};
    const V k = two / (one + vdot(hs, hs));
    auto back = [&](const VV<V>& q) -> VV<V> {
        const VV<V> t = vcross(q, hs);
        const VV<V> c = vcross(t, hs);
        return {q.x + k * (t.x + c.x), q.y + k * (t.y + c.y), q.z + k * (t.z + c.z)};
    };
    p = back(p);
    A = back(A);
    const VV<V> nu{p.x, p.y / mass, p.z};
    const VV<V> axis{turn.x, turn.y, turn.z};
    const VV<V> side = vcross(axis, hs);
    VQ<V> nq{turn.w * hs.x + axis.x + side.x, turn.w * hs.y + axis.y + side.y, turn.w * hs.z + axis.z + side.z,
             turn.w - vdot(axis, hs)};
    const V norm = nq.x * nq.x + nq.y * nq.y + nq.z * nq.z;
    const V scale = one / vsqrt(norm + nq.w * nq.w);
    nq = {nq.x * scale, nq.y * scale, nq.z * scale, nq.w * scale};

    const VV<V> world = vrotate(nq, nu);
    const VV<V> way{h * (V::load(f.wind[0].v) + world.x), h * (V::load(f.wind[1].v) + world.y),
                    h * (V::load(f.wind[2].v) + world.z)};
    nu.x.store(f.velocity[0].v); nu.y.store(f.velocity[1].v); nu.z.store(f.velocity[2].v);
    (A.x / I.x).store(f.spin[0].v); (A.y / I.y).store(f.spin[1].v); (A.z / I.z).store(f.spin[2].v);
    (V::load(f.moved[0].v) + way.x).store(f.moved[0].v);
    (V::load(f.moved[1].v) + way.y).store(f.moved[1].v);
    (V::load(f.moved[2].v) + way.z).store(f.moved[2].v);
    nq.x.store(f.turn[0].v); nq.y.store(f.turn[1].v); nq.z.store(f.turn[2].v); nq.w.store(f.turn[3].v);
    (V::load(f.gap.v) - vsqrt(vdot(way, way))).store(f.gap.v);
}

// Combined collider distance in float.
struct Collider {
    bool ground = false;
    V3 gn{0, 1, 0};
    float go = 0.0f;
    bool box = false;
    V3 lo{0, 0, 0}, hi{0, 0, 0};
    const SdfScene* sdf = nullptr;
    LeafDistanceSampler fn = nullptr;
    void* user = nullptr;
    LeafBatchDistanceSampler batch = nullptr;
    void* batchUser = nullptr;

    bool swept() const { return sdf != nullptr || fn != nullptr || batch != nullptr; }
    // Distance of the built-in bounds and SDF scene, without the external samplers.
    float builtin(V3 p) const {
        float d = kOpen;
        if (ground) d = std::min(d, dot(gn, p) - go);
        if (box) {
            const float b = std::min(std::min(std::min(p.x - lo.x, hi.x - p.x), std::min(p.y - lo.y, hi.y - p.y)),
                                     std::min(p.z - lo.z, hi.z - p.z));
            d = std::min(d, b);
        }
        if (sdf) {
            const float s = float(sdf->eval(d3(p)));
            if (std::isnan(s)) return s;
            d = std::min(d, s);
        }
        return d;
    }
    float dist(V3 p) const {
        float d = builtin(p);
        if (batch) {
            alignas(16) float q[3] = {p.x, p.y, p.z};
            float s = kOpen;
            batch(q, q + 1, q + 2, &s, 1, batchUser);
            if (std::isnan(s)) return s;
            d = std::min(d, s);
        } else if (fn) {
            const float s = float(fn(d3(p), user));
            if (std::isnan(s)) return s;
            d = std::min(d, s);
        }
        return d;
    }
    bool nearCorner(V3 p, float reach) const {
        int near = ground && dot(gn, p) - go <= reach ? 1 : 0;
        if (box) {
            const float d[6] = {p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y, p.z - lo.z, hi.z - p.z};
            for (float v : d) near += v <= reach ? 1 : 0;
        }
        return near > 1;
    }
    bool normal(V3 p, V3& out) const {
        if (!swept()) {
            // Analytic normals for the ground plane and the container walls.
            float best = kOpen;
            if (ground) { best = dot(gn, p) - go; out = gn; }
            if (box) {
                const float d[6] = {p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y, p.z - lo.z, hi.z - p.z};
                const V3 n[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
                for (int k = 0; k < 6; ++k) if (d[k] < best) { best = d[k]; out = n[k]; }
            }
            if (best == kOpen) out = {0, 1, 0};
            return true;
        }
        const float e = 5e-4f;
        const V3 k0{1, -1, -1}, k1{-1, -1, 1}, k2{-1, 1, -1}, k3{1, 1, 1};
        V3 n = plus(plus(mul(k0, dist(plus(p, mul(k0, e)))), mul(k1, dist(plus(p, mul(k1, e))))),
                   plus(mul(k2, dist(plus(p, mul(k2, e)))), mul(k3, dist(plus(p, mul(k3, e))))));
        const float l = std::sqrt(dot(n, n));
        if (!std::isfinite(l)) return false;
        out = l > 1e-8f ? mul(n, 1.0f / l) : V3{0, 1, 0};
        return true;
    }
};

inline bool badDist(float d) { return std::isnan(d) || d == -kOpen; }

// Sphere-trace the center along this substep so that thin obstacles are not skipped.
bool sweep(const Solver& s, Flight& f, int l, V3 before, const Collider& c) {
    const V3 start = get3(f.start, l);
    const V3 after = get3(f.moved, l);
    const V3 delta = sub(after, before);
    const float len = std::sqrt(dot(delta, delta));
    if (!(len > 0.0f) || !std::isfinite(len)) return true;
    const V3 dir = mul(delta, 1.0f / len);
    const float stop = std::max(s.clearance, 1e-5f);
    float t = 0.0f;
    float d0 = c.dist(plus(start, before));
    if (badDist(d0)) return false;
    if (d0 <= stop) return true;   // already in contact; touch() resolves it
    float d = d0;
    for (int it = 0; it < 48; ++it) {
        const float next = t + d;
        if (next >= len) return true;
        t = next;
        d = c.dist(plus(start, plus(before, mul(dir, t))));
        if (badDist(d)) return false;
        if (d <= stop) {
            // Sit just inside the clearance so that touch() applies the contact impulse.
            const float into = std::min(len, t + std::max(0.0f, d - s.clearance) + 1e-6f);
            set3(f.moved, l, plus(before, mul(dir, into)));
            f.gap.v[l] = 0.0f;
            return true;
        }
    }
    // Grazing path that did not converge: hold the last safe point.
    set3(f.moved, l, plus(before, mul(dir, t)));
    f.gap.v[l] = 0.0f;
    return true;
}

// Contact response of one blade point. `r` is the point in blade axes, `nw` the world normal out
// of the collider. Pushes the point out, stops its approach and applies Coulomb friction.
void resolvePoint(const Solver& s, Q4 turn, Q4 inv, V3 wind, V3 r, float a, float b, V3 im, V3 ii, V3 nw,
                  float depth, V3& u, V3& w, V3& moved) {
    moved = plus(moved, mul(nw, depth));
    auto gain = [&](V3 d) {
        const V3 arm = cross(r, d);
        return d.x * d.x * im.x + arm.x * arm.x * ii.x + d.y * d.y * im.y + arm.y * arm.y * ii.y +
               d.z * d.z * im.z + arm.z * arm.z * ii.z;
    };
    auto push = [&](V3 d, float j) {
        const V3 arm = cross(r, d);
        u = {u.x + d.x * j * im.x, u.y + d.y * j * im.y, u.z + d.z * j * im.z};
        w = {w.x + arm.x * j * ii.x, w.y + arm.y * j * ii.y, w.z + arm.z * j * ii.z};
        return plus(plus(wind, u), cross(w, r));
    };
    const V3 n = rotate(inv, nw);
    const float approach = -dot(push(n, 0.0f), n);
    if (approach <= 0.0f) return;
    const float impulse = approach / gain(n);
    V3 slip = push(n, impulse);
    // Torsional friction about the contact normal, so a flat leaf does not keep spinning in place.
    const float twist = dot(w, n);
    if (twist != 0.0f && s.friction > 0.0f) {
        const float it = n.x * n.x * ii.x + n.y * n.y * ii.y + n.z * n.z * ii.z;
        const float lever = 0.25f * std::min(a, b);
        const float limit = s.friction * impulse * lever * it;
        const float dw = std::max(-limit, std::min(limit, twist));
        w = sub(w, mul(n, dw));
    }
    slip = sub(slip, mul(n, dot(slip, n)));
    const float speed = std::sqrt(dot(slip, slip));
    if (speed > 0.0f) {
        const V3 dir = mul(slip, 1.0f / speed);
        const float stop = speed / gain(dir);
        const float grip = -std::min(stop, s.friction * impulse);
        push(dir, grip);
        // Undo the slip already integrated this substep so resting leaves do not creep.
        const V3 back{dir.x * grip * im.x * s.h, dir.y * grip * im.y * s.h, dir.z * grip * im.z * s.h};
        moved = plus(moved, rotate(turn, back));
    }
}

// Planar colliders: a blade whose center is clear and whose ends cannot reach the surface, away
// from corners, needs no point tests.
bool planarClear(const Solver& s, const Collider& c, V3 center, float distance, V3 ex, V3 ez, float reach) {
    if (c.swept() || !(distance > s.clearance)) return false;
    V3 n0;
    c.normal(center, n0);
    const float extent = std::max(std::fabs(dot(ex, n0)), std::fabs(dot(ez, n0)));
    return distance - extent > s.clearance && !c.nearCorner(center, reach);
}

// Final guard: keep the center itself outside an analytic collider.
bool guardCenter(const Solver& s, const Collider& c, V3 start, V3& moved) {
    const V3 center = plus(start, moved);
    const float cd = c.dist(center);
    if (badDist(cd)) return false;
    if (cd < s.clearance) {
        V3 n;
        if (!c.normal(center, n)) return false;
        moved = plus(moved, mul(n, s.clearance - cd));
    }
    return true;
}

// Scalar reference contact of one leaf. The center distance is measured once and reused for the
// center point of the blade (symplect3d PR #110); there is no second center query afterwards.
bool touch(const Solver& s, Flight& f, int l, const Collider& c, bool& contact) {
    const V3 start = get3(f.start, l);
    V3 moved = get3(f.moved, l);
    auto position = [&](V3 m, V3 arm) { return plus(start, plus(m, arm)); };
    const float distance = c.dist(position(moved, {0, 0, 0}));
    if (badDist(distance)) return false;
    f.gap.v[l] = distance;
    if (distance > f.reach.v[l]) return true;

    const Q4 turn = getQ(f, l);
    const Q4 inv = inverse(turn);
    const V3 wind = rotate(inv, get3(f.wind, l));
    V3 u = get3(f.velocity, l);
    V3 w = get3(f.spin, l);
    const V3 im{1.0f, 1.0f / f.mass.v[l], 1.0f};
    const V3 I = get3(f.inertia, l);
    const V3 ii{1.0f / I.x, 1.0f / I.y, 1.0f / I.z};
    const float a = f.size.v[l] * s.halfA, b = f.size.v[l] * s.halfB;
    const V3 ex = rotate(turn, {a, 0, 0}), ez = rotate(turn, {0, 0, b});
    if (planarClear(s, c, position(moved, {0, 0, 0}), distance, ex, ez, f.reach.v[l])) return true;
    const V3 points[5] = {{0, 0, 0}, {a, 0, 0}, {-a, 0, 0}, {0, 0, b}, {0, 0, -b}};
    const V3 arms[5] = {{0, 0, 0}, ex, mul(ex, -1.0f), ez, mul(ez, -1.0f)};
    for (int k = 0; k < 5; ++k) {
        const V3 point = position(moved, arms[k]);
        const float dist = k == 0 ? distance : c.dist(point);
        if (!std::isfinite(dist)) return false;
        const float depth = s.clearance - dist;
        if (depth <= 0.0f) continue;
        contact = true;
        V3 nw;
        if (!c.normal(point, nw)) return false;
        resolvePoint(s, turn, inv, wind, points[k], a, b, im, ii, nw, depth, u, w, moved);
    }
    // Analytic bounds (plane, container) are cheap to measure again, so keep the center itself
    // outside. Sampled colliders skip this second center query (one center query per substep).
    if (!c.swept() && !guardCenter(s, c, start, moved)) return false;
    set3(f.velocity, l, u);
    set3(f.spin, l, w);
    set3(f.moved, l, moved);
    return true;
}

// ---------------------------------------------------------------------------
// Batched contact of up to 64 leaves (symplect3d PR #110, src/leaf.rs Landed / Sunk).
// Leaves that may touch the collider are listed without branches, their centers are measured
// together, the landed ones are listed again, and each of the five blade points is evaluated
// for all landed blades before the next point. A leaf that fails ends the lists before it, so
// later leaves are neither pushed nor measured.
// ---------------------------------------------------------------------------
constexpr int kBlock = FallingLeaves::kContactBatch;
constexpr int kBlockFlights = kBlock / kLanes;

struct alignas(64) ContactBatch {
    int leaf[kBlock];
    float turn[4][kBlock];
    float half[2][kBlock];
    float start[3][kBlock];
    float moved[3][kBlock];
    float ends[2][3][kBlock];
    float point[3][kBlock];
    float distance[kBlock];
    std::uint8_t skip[kBlock];
    // Points of the landed leaves that have sunk in.
    int from[kBlock];
    float spoint[3][kBlock];
    float normal[3][kBlock];
    float depth[kBlock];
};

inline int paddedCount(int count) { return count > 2 ? (count + 3) / 4 * 4 : count; }

// Measures the current points of the first `count` entries. Tail lanes repeat the last point.
void measureBatch(ContactBatch& t, int count, const Collider& c) {
    if (count <= 0) return;
    const int lanes = paddedCount(count);
    for (int n = count; n < lanes; ++n)
        for (int k = 0; k < 3; ++k) t.point[k][n] = t.point[k][count - 1];
    if (c.batch) {
        c.batch(t.point[0], t.point[1], t.point[2], t.distance, lanes, c.batchUser);
        if (c.ground || c.box || c.sdf) {
            for (int n = 0; n < count; ++n) {
                const float b = c.builtin({t.point[0][n], t.point[1][n], t.point[2][n]});
                const float s = t.distance[n];
                t.distance[n] = std::isnan(b) ? b : std::min(b, s);
            }
        }
        return;
    }
    // Built-in plane / container / SDF scene, or the scalar sampler. Straight-line per point for
    // the plane, so the loop vectorizes.
    for (int n = 0; n < lanes; ++n) t.distance[n] = c.dist({t.point[0][n], t.point[1][n], t.point[2][n]});
}

bool touchBatch(const Solver& s, Flight* flights, int count, ContactBatch& t, const Collider& c, bool* touched) {
    auto flightOf = [&](int leaf) -> Flight& { return flights[leaf / kLanes]; };
    int near = 0;
    for (int f = 0; f < (count + kLanes - 1) / kLanes; ++f) {
        const Flight& fl = flights[f];
        bool clear = true;
        for (int l = 0; l < kLanes; ++l) clear &= fl.gap.v[l] > fl.reach.v[l];
        if (clear) continue;
        for (int l = 0; l < std::min(kLanes, count - f * kLanes); ++l) {
            const bool c0 = fl.gap.v[l] > fl.reach.v[l];
            t.leaf[near] = f * kLanes + l;
            near += c0 ? 0 : 1;
        }
    }
    if (near == 0) return true;
    for (int n = 0; n < near; ++n) {
        const Flight& fl = flightOf(t.leaf[n]);
        const int l = t.leaf[n] % kLanes;
        for (int k = 0; k < 3; ++k) t.point[k][n] = fl.start[k].v[l] + fl.moved[k].v[l];
    }
    measureBatch(t, near, c);
    bool failed = false;
    int landed = 0;
    for (int n = 0; n < near; ++n) {
        const int leaf = t.leaf[n];
        const float distance = t.distance[n];
        if (badDist(distance)) {
            failed = true;
            break;
        }
        Flight& fl = flightOf(leaf);
        const int l = leaf % kLanes;
        fl.gap.v[l] = distance;
        t.leaf[landed] = leaf;
        t.distance[landed] = distance;
        landed += distance <= fl.reach.v[l] ? 1 : 0;
    }
    if (landed == 0) return !failed;
    for (int n = 0; n < landed; ++n) {
        const Flight& fl = flightOf(t.leaf[n]);
        const int l = t.leaf[n] % kLanes;
        for (int k = 0; k < 3; ++k) {
            t.start[k][n] = fl.start[k].v[l];
            t.moved[k][n] = fl.moved[k].v[l];
        }
        for (int k = 0; k < 4; ++k) t.turn[k][n] = fl.turn[k].v[l];
        t.half[0][n] = fl.size.v[l] * s.halfA;
        t.half[1][n] = fl.size.v[l] * s.halfB;
        const Q4 turn{t.turn[0][n], t.turn[1][n], t.turn[2][n], t.turn[3][n]};
        const V3 ex = rotate(turn, {t.half[0][n], 0, 0}), ez = rotate(turn, {0, 0, t.half[1][n]});
        const V3 center{t.start[0][n] + t.moved[0][n], t.start[1][n] + t.moved[1][n], t.start[2][n] + t.moved[2][n]};
        t.skip[n] = planarClear(s, c, center, t.distance[n], ex, ez, fl.reach.v[l]) ? 1 : 0;
    }
    const int lanes = paddedCount(landed);
    for (int n = 0; n < lanes; ++n) {
        const int m = std::min(n, landed - 1);
        const Q4 turn{t.turn[0][m], t.turn[1][m], t.turn[2][m], t.turn[3][m]};
        const V3 along = rotate(turn, {t.half[0][m], 0, 0});
        const V3 across = rotate(turn, {0, 0, t.half[1][m]});
        t.ends[0][0][n] = along.x; t.ends[0][1][n] = along.y; t.ends[0][2][n] = along.z;
        t.ends[1][0][n] = across.x; t.ends[1][1][n] = across.y; t.ends[1][2][n] = across.z;
    }
    static const float kPoints[5][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (int k = 0; k < 5 && landed > 0; ++k) {
        const float px = kPoints[k][0], pz = kPoints[k][1];
        for (int n = 0; n < lanes; ++n) {
            for (int cc = 0; cc < 3; ++cc) {
                const float arm = px * t.ends[0][cc][n] + pz * t.ends[1][cc][n];
                t.point[cc][n] = t.start[cc][n] + (t.moved[cc][n] + arm);
            }
        }
        // The distance of the center is already known.
        if (k > 0) {
            measureBatch(t, landed, c);
        }
        int deep = 0;
        for (int n = 0; n < landed; ++n) {
            const float dist = t.distance[n];
            if (t.skip[n]) continue;
            if (!std::isfinite(dist)) {
                failed = true;
                landed = n;
                break;
            }
            const float depth = s.clearance - dist;
            t.from[deep] = n;
            t.depth[deep] = depth;
            deep += depth > 0.0f ? 1 : 0;
        }
        if (deep == 0) continue;
        int kept = 0;
        for (int m = 0; m < deep; ++m) {
            const int n = t.from[m];
            const V3 point{t.point[0][n], t.point[1][n], t.point[2][n]};
            V3 nw;
            if (!c.normal(point, nw)) {
                failed = true;
                landed = n;
                break;
            }
            t.from[kept] = n;
            t.depth[kept] = t.depth[m];
            t.normal[0][kept] = nw.x; t.normal[1][kept] = nw.y; t.normal[2][kept] = nw.z;
            ++kept;
        }
        for (int m = 0; m < kept; ++m) {
            const int n = t.from[m];
            Flight& fl = flightOf(t.leaf[n]);
            const int l = t.leaf[n] % kLanes;
            const Q4 turn = getQ(fl, l);
            const Q4 inv = inverse(turn);
            const V3 wind = rotate(inv, get3(fl.wind, l));
            V3 u = get3(fl.velocity, l);
            V3 w = get3(fl.spin, l);
            V3 moved{t.moved[0][n], t.moved[1][n], t.moved[2][n]};
            const float a = t.half[0][n], b = t.half[1][n];
            const V3 im{1.0f, 1.0f / fl.mass.v[l], 1.0f};
            const V3 I = get3(fl.inertia, l);
            const V3 ii{1.0f / I.x, 1.0f / I.y, 1.0f / I.z};
            const V3 r{px * a, 0.0f, pz * b};
            const V3 nw{t.normal[0][m], t.normal[1][m], t.normal[2][m]};
            resolvePoint(s, turn, inv, wind, r, a, b, im, ii, nw, t.depth[m], u, w, moved);
            set3(fl.velocity, l, u);
            set3(fl.spin, l, w);
            t.moved[0][n] = moved.x; t.moved[1][n] = moved.y; t.moved[2][n] = moved.z;
            touched[t.leaf[n]] = true;
        }
        if (failed) break;
    }
    for (int n = 0; n < landed; ++n) {
        V3 moved{t.moved[0][n], t.moved[1][n], t.moved[2][n]};
        if (!c.swept()) {
            const V3 start{t.start[0][n], t.start[1][n], t.start[2][n]};
            if (!guardCenter(s, c, start, moved)) failed = true;
        }
        Flight& fl = flightOf(t.leaf[n]);
        set3(fl.moved, t.leaf[n] % kLanes, moved);
    }
    return !failed;
}

Collider makeCollider(const LeafBounds& b, LeafDistanceSampler fn, void* user) {
    Collider c;
    c.ground = b.groundEnabled;
    c.gn = unitOr(v3(b.groundNormal), {0, 1, 0});
    c.go = b.groundOffset;
    c.box = b.containerEnabled;
    c.lo = v3(b.containerMin);
    c.hi = v3(b.containerMax);
    c.sdf = (b.sdf && b.sdf->root() >= 0) ? b.sdf : nullptr;
    c.fn = fn;
    c.user = user;
    return c;
}

Collider makeCollider(const LeafBounds& b, LeafDistanceSampler fn, void* user, LeafBatchDistanceSampler batch,
                      void* batchUser) {
    Collider c = makeCollider(b, fn, user);
    c.batch = batch;
    c.batchUser = batchUser;
    return c;
}

V3 frozenWind(const LeafWindField& w, double t) {
    const V3 base = v3(w.base);
    if (w.gustAmplitude == 0.0f) return base;
    const double phase = std::fmod(t * double(w.gustFrequency), 1000.0) * 2.0 * kPi;
    const float ph = float(phase);
    const float gust = 0.55f * waveSin(ph) + 0.30f * waveSin(ph * 1.73f + 1.1f) + 0.15f * waveCos(ph * 3.1f);
    return plus(base, mul(unitOr(base, {0, 0, 0}), gust * w.gustAmplitude));
}

V3 sampleWind(const LeafWindField& w, V3 base, V3 p, double t) {
    V3 out = base;
    if (w.turbulence != 0.0f) {
        // Divergence-free ABC-style curl flow advected by the base wind.
        const float s = w.turbulenceScale;
        const V3 b = v3(w.base);
        const float drift = float(std::fmod(t * double(w.turbulenceDrift), 2.0 * kPi * 1000.0));
        const float adv = float(std::fmod(t * 0.15, 1000.0));
        const float x = (p.x - b.x * adv) * s + drift;
        const float y = (p.y - b.y * adv) * s + 0.7f * drift;
        const float z = (p.z - b.z * adv) * s - 0.5f * drift;
        const float A = w.turbulence * 0.5f;
        out.x += A * (waveSin(z) + waveCos(y));
        out.y += 0.35f * A * (waveSin(x) + waveCos(z));
        out.z += A * (waveSin(y) + waveCos(x));
    }
    for (int i = 0; i < w.vortexCount; ++i) {
        const LeafVortex& vx = w.vortices[i];
        const V3 axis = unitOr(v3(vx.axis), {0, 1, 0});
        const V3 rel = sub(p, v3(vx.center));
        const V3 radial = sub(rel, mul(axis, dot(rel, axis)));
        const float r2 = dot(radial, radial);
        const float R2 = vx.radius * vx.radius;
        // Lamb-Oseen-like profile: peak speed near the core radius.
        const float g = 2.0f * vx.radius / (r2 + R2);
        out = plus(out, mul(cross(axis, radial), vx.strength * g));
        out = plus(out, mul(axis, vx.lift * R2 / (r2 + R2)));
    }
    return out;
}

V3 gestureVelocity(const LeafGesture& g, V3 p, float& weight) {
    const V3 rel = sub(p, v3(g.center));
    const float d = std::sqrt(dot(rel, rel));
    weight = falloff(d, g.radius);
    if (weight <= 0.0f) return {0, 0, 0};
    const V3 axis = unitOr(v3(g.axis), {0, 0, 1});
    const V3 radial = d > 1e-6f ? mul(rel, 1.0f / d) : axis;
    const V3 tangent = cross(axis, radial);
    return mul(plus(plus(mul(radial, g.repel), mul(tangent, g.swirl)), v3(g.drag)), weight);
}

bool validGesture(const LeafGesture& g) {
    return finiteD(g.center) && finiteD(g.axis) && finiteD(g.drag) && std::isfinite(g.radius) && g.radius > 0.0f &&
           std::isfinite(g.repel) && std::isfinite(g.swirl) && std::isfinite(g.spin) && std::isfinite(g.duration) &&
           g.duration >= 0.0f;
}

} // namespace

// ---------------------------------------------------------------------------
// LeafSpec
// ---------------------------------------------------------------------------
LeafSpec LeafSpec::maple() { return LeafSpec{}; }
LeafSpec LeafSpec::ginkgo() {
    LeafSpec s; s.length = 0.055f; s.width = 0.075f; s.thickness = 0.3e-3f; s.areaDensity = 0.11f; return s;
}
LeafSpec LeafSpec::camphor() {
    LeafSpec s; s.length = 0.09f; s.width = 0.042f; s.thickness = 0.25e-3f; s.areaDensity = 0.14f; s.friction = 0.4f; return s;
}
LeafSpec LeafSpec::bamboo() {
    LeafSpec s; s.length = 0.12f; s.width = 0.014f; s.thickness = 0.12e-3f; s.areaDensity = 0.06f; return s;
}
LeafSpec LeafSpec::petal() {
    LeafSpec s; s.length = 0.022f; s.width = 0.016f; s.thickness = 0.2e-3f; s.areaDensity = 0.03f;
    s.normalDrag = 1.3f; s.edgeDrag = 0.15f; s.friction = 0.6f; return s;
}
LeafSpec LeafSpec::confetti() {
    LeafSpec s; s.length = 0.02f; s.width = 0.01f; s.thickness = 0.1e-3f; s.areaDensity = 0.08f;
    s.normalDrag = 1.2f; s.edgeDrag = 0.1f; s.spinLift = 1.2f; s.friction = 0.4f; return s;
}
LeafSpec LeafSpec::snowflake() {
    LeafSpec s; s.length = 0.006f; s.width = 0.006f; s.thickness = 0.1e-3f; s.areaDensity = 0.012f;
    s.normalDrag = 1.6f; s.edgeDrag = 0.4f; s.spinLift = 0.8f; s.angularDamping = 2.0f; s.friction = 0.8f; return s;
}
LeafSpec LeafSpec::disc(float diameter, float istar, float airDensity) {
    LeafSpec s; s.length = diameter; s.width = diameter;
    s.areaDensity = istar * 64.0f / kPiF * airDensity * diameter;
    return s;
}

bool LeafSpec::valid() const {
    const float pos[] = {length, width, areaDensity};
    const float nonneg[] = {thickness, normalDrag, edgeDrag, spinLift, translationalLift, angularDamping, friction};
    for (float v : pos) if (!std::isfinite(v) || v <= 0.0f) return false;
    for (float v : nonneg) if (!std::isfinite(v) || v < 0.0f) return false;
    return true;
}
float LeafSpec::terminalSpeed(float gravity, float airDensity) const {
    const float den = airDensity * normalDrag;
    if (!(den > 0.0f)) return kOpen;
    return std::sqrt(2.0f * areaDensity * gravity / den);
}
float LeafSpec::dimensionlessInertia(float airDensity) const {
    const float d = std::sqrt(length * width);
    return areaDensity * kPiF / (64.0f * airDensity * d);
}

EllipticAddedMass ellipticDiscAddedMass(double a, double b) {
    const double lng = std::max(a, b), sht = std::min(a, b);
    const double ratio = sht / lng;
    const double k2 = 1.0 - ratio * ratio;
    double x = 1.0, y = ratio, sum = 0.5 * k2, weight = 0.5;
    for (int i = 0; i < 12; ++i) {
        const double c = 0.5 * (x - y);
        weight *= 2.0;
        sum += weight * c * c;
        const double nx = 0.5 * (x + y);
        y = std::sqrt(x * y);
        x = nx;
    }
    const double K = 0.5 * kPi / x;
    const double E = K * (1.0 - sum);
    const double share = k2 > 1e-12 ? K * sum / k2 : 0.5 * K;
    const double alongLong = 2.0 * sht * share / (lng * lng);
    const double alongShort = 2.0 * E / sht - alongLong;
    const double broadside = 4.0 / 3.0 * kPi * lng * sht * sht / E;
    const double turning = 8.0 / 15.0 * kPi * lng * sht;
    const double aboutLong = turning * sht * sht / (alongLong + 2.0 * alongShort);
    const double aboutShort = turning * lng * lng / (alongShort + 2.0 * alongLong);
    if (a >= b) return {broadside, aboutLong, aboutShort};
    return {broadside, aboutShort, aboutLong};
}

bool LeafWindField::valid() const {
    if (!finiteD(base)) return false;
    const float vals[] = {gustAmplitude, gustFrequency, turbulence, turbulenceScale, turbulenceDrift};
    for (float v : vals) if (!std::isfinite(v)) return false;
    if (gustAmplitude < 0.0f || turbulence < 0.0f || turbulenceScale < 0.0f) return false;
    if (vortexCount < 0 || vortexCount > kMaxVortices) return false;
    for (int i = 0; i < vortexCount; ++i) {
        const LeafVortex& v = vortices[i];
        if (!finiteD(v.center) || !finiteD(v.axis) || !std::isfinite(v.radius) || v.radius <= 0.0f ||
            !std::isfinite(v.strength) || !std::isfinite(v.lift)) return false;
    }
    return true;
}

Vec3 LeafWindField::sample(const Vec3& p, double t) const {
    return d3(sampleWind(*this, frozenWind(*this, t), v3(p), t));
}

// ---------------------------------------------------------------------------
// FallingLeaves
// ---------------------------------------------------------------------------
FallingLeaves::FallingLeaves(const LeafSpec& spec, int capacity) : spec_(spec) {
    valid_ = spec.valid() && capacity > 0 && capacity <= (1 << 24);
    if (!valid_) return;
    capacity_ = capacity;
    padded_ = (capacity + kLanes - 1) / kLanes * kLanes;
    state_.allocate(kAllLanes, padded_);
    next_.allocate(kAllLanes, padded_);
    arena_.reserve(sizeof(float) * 3 * std::size_t(padded_) + 64);
    added_ = ellipticDiscAddedMass(0.5 * double(spec.length), 0.5 * double(spec.width));
}

int FallingLeaves::add(const Vec3& position, const Vec3& velocity, const Quat& orientation, float size, const Vec3& spin) {
    if (!valid_ || count_ >= capacity_) return -1;
    if (!(size >= 0.01f && size <= 100.0f)) return -1;
    const int i = count_;
    if (!writeState(i, position, velocity, orientation, spin)) return -1;
    lane(SZ)[i] = size;
    next_.lane(SZ)[i] = size;
    ++count_;
    return i;
}

void FallingLeaves::clear() {
    count_ = 0;
    time_ = 0.0;
    for (Gust& g : gusts_) g.remaining = 0.0f;
}

bool FallingLeaves::setState(int i, const Vec3& position, const Vec3& velocity, const Quat& orientation, const Vec3& spin) {
    if (!valid_ || i < 0 || i >= count_) return false;
    return writeState(i, position, velocity, orientation, spin);
}

bool FallingLeaves::writeState(int i, const Vec3& position, const Vec3& velocity, const Quat& orientation, const Vec3& spin) {
    const V3 p = v3(position), v = v3(velocity), w = v3(spin);
    Q4 q;
    if (!finite(p) || !finite(v) || !finite(w) || !normalizeQ(orientation, q)) return false;
    lane(PX)[i] = p.x; lane(PY)[i] = p.y; lane(PZ)[i] = p.z;
    lane(VX)[i] = v.x; lane(VY)[i] = v.y; lane(VZ)[i] = v.z;
    lane(WX)[i] = w.x; lane(WY)[i] = w.y; lane(WZ)[i] = w.z;
    lane(QX)[i] = q.x; lane(QY)[i] = q.y; lane(QZ)[i] = q.z; lane(QW)[i] = q.w;
    lane(REST)[i] = 0.0f;
    return true;
}

Vec3 FallingLeaves::position(int i) const { return {lane(PX)[i], lane(PY)[i], lane(PZ)[i]}; }
Vec3 FallingLeaves::velocity(int i) const { return {lane(VX)[i], lane(VY)[i], lane(VZ)[i]}; }
Vec3 FallingLeaves::spin(int i) const { return {lane(WX)[i], lane(WY)[i], lane(WZ)[i]}; }
Quat FallingLeaves::orientation(int i) const { return {lane(QW)[i], lane(QX)[i], lane(QY)[i], lane(QZ)[i]}; }
Vec3 FallingLeaves::normal(int i) const {
    return d3(rotate({lane(QX)[i], lane(QY)[i], lane(QZ)[i], lane(QW)[i]}, {0, 1, 0}));
}
float FallingLeaves::size(int i) const { return lane(SZ)[i]; }

LeafSoAView FallingLeaves::view() const {
    LeafSoAView o;
    o.count = count_;
    o.paddedCount = padded_;
    if (!valid_) return o;
    o.px = lane(PX); o.py = lane(PY); o.pz = lane(PZ);
    o.vx = lane(VX); o.vy = lane(VY); o.vz = lane(VZ);
    o.wx = lane(WX); o.wy = lane(WY); o.wz = lane(WZ);
    o.qx = lane(QX); o.qy = lane(QY); o.qz = lane(QZ); o.qw = lane(QW);
    o.size = lane(SZ);
    return o;
}

bool FallingLeaves::setWind(const LeafWindField& wind) {
    if (!wind.valid()) return false;
    wind_ = wind;
    return true;
}

bool FallingLeaves::setBounds(const LeafBounds& b) {
    if (b.groundEnabled) {
        const V3 n = v3(b.groundNormal);
        if (!finite(n) || dot(n, n) < 1e-12f || !std::isfinite(b.groundOffset)) return false;
    }
    if (b.containerEnabled) {
        const V3 lo = v3(b.containerMin), hi = v3(b.containerMax);
        if (!finite(lo) || !finite(hi) || !(hi.x > lo.x && hi.y > lo.y && hi.z > lo.z)) return false;
    }
    bounds_ = b;
    wakeAll();
    return true;
}

bool FallingLeaves::hasCollider() const {
    return bounds_.groundEnabled || bounds_.containerEnabled || (bounds_.sdf && bounds_.sdf->root() >= 0) || distFn_ || batchFn_;
}

double FallingLeaves::colliderDistance(const Vec3& p) const {
    return makeCollider(bounds_, distFn_, distUser_).dist(v3(p));
}

int FallingLeaves::applyGesture(const LeafGesture& g) {
    if (!valid_ || !validGesture(g)) return -1;
    int hits = 0;
    const V3 axis = unitOr(v3(g.axis), {0, 0, 1});
    for (int i = 0; i < count_; ++i) {
        float wgt;
        const V3 dv = gestureVelocity(g, {lane(PX)[i], lane(PY)[i], lane(PZ)[i]}, wgt);
        if (wgt <= 0.0f) continue;
        ++hits;
        lane(REST)[i] = 0.0f;
        if (g.duration <= 0.0f) {
            lane(VX)[i] += dv.x; lane(VY)[i] += dv.y; lane(VZ)[i] += dv.z;
        }
        const float sp = g.spin * wgt;
        lane(WX)[i] += axis.x * sp; lane(WY)[i] += axis.y * sp; lane(WZ)[i] += axis.z * sp;
    }
    if (g.duration > 0.0f) {
        int slot = 0;
        for (int k = 0; k < kMaxGestures; ++k) {
            if (gusts_[k].remaining <= 0.0f) { slot = k; break; }
            if (gusts_[k].remaining < gusts_[slot].remaining) slot = k;
        }
        gusts_[slot].g = g;
        gusts_[slot].remaining = g.duration;
    }
    return hits;
}

int FallingLeaves::activeGestures() const {
    int n = 0;
    for (const Gust& g : gusts_) n += g.remaining > 0.0f ? 1 : 0;
    return n;
}

Vec3 FallingLeaves::airAt(const Vec3& p, const Vec3& frozenBase) const {
    const V3 pf = v3(p);
    V3 air = sampleWind(wind_, v3(frozenBase), pf, time_);
    for (const Gust& gs : gusts_) {
        if (gs.remaining <= 0.0f) continue;
        float wgt;
        const V3 dv = gestureVelocity(gs.g, pf, wgt);
        air = plus(air, mul(dv, gs.remaining / gs.g.duration));
    }
    Vec3 out = d3(air);
    if (airFn_) out += airFn_(p, time_, airUser_);
    return out;
}

Vec3 FallingLeaves::airVelocity(const Vec3& p) const { return airAt(p, d3(frozenWind(wind_, time_))); }

void FallingLeaves::setSleeping(bool on) {
    sleeping_ = on;
    if (!on) wakeAll();
}
int FallingLeaves::sleepingCount() const {
    int n = 0;
    for (int i = 0; i < count_; ++i) n += lane(REST)[i] >= kSleepFrames ? 1 : 0;
    return n;
}
void FallingLeaves::wakeAll() {
    for (int i = 0; i < count_; ++i) lane(REST)[i] = 0.0f;
}

void FallingLeaves::configure(const MobilePerfConfig& cfg, WorkerPool* pool) {
    useNeon_ = cfg.useNeon;
    setSleeping(cfg.useSleeping);
    pool_ = cfg.useParallel ? pool : nullptr;
}

LeafStep FallingLeaves::withLOD(LeafStep step, const PhysicsLODDecision& lod) {
    const int base = std::max(1, step.substeps);
    switch (lod.tier) {
        case PhysicsLOD::LOD0: step.substeps = base; break;
        case PhysicsLOD::LOD1: step.substeps = std::max(1, (base * 3) / 4); break;
        default: step.substeps = std::max(1, base / 2); break;
    }
    return step;
}

const char* FallingLeaves::backendName() const {
#ifdef __ARM_NEON
    if (useNeon_) return "ARM-NEON";
    return "scalar";
#else
    return "scalar-fallback";
#endif
}

bool FallingLeaves::step(const LeafStep& s) {
    if (!valid_) return false;
    if (!std::isfinite(s.dt) || s.dt < 0.0f || s.substeps <= 0 || s.substeps > 4096) return false;
    if (!finiteD(s.gravity) || !std::isfinite(s.airDensity) || s.airDensity < 0.0f) return false;
    if (s.dt == 0.0f) return true;
    Solver solver;
    if (!makeSolver(spec_, added_, s, solver)) return false;

    arena_.reset();
    float* air = arena_.allocArray<float>(3 * std::size_t(padded_));
    const Vec3 frozen = d3(frozenWind(wind_, time_));
    const Collider col = makeCollider(bounds_, distFn_, distUser_, batchFn_, batchUser_);
    const bool collide = hasCollider();
    const bool doSweep = col.swept();

    const bool sleepOn = sleeping_ && collide;
    const bool envChanged = (s.gravity - lastGravity_).lenSq() > 1e-6 || s.airDensity != lastAir_;

    float* src[kAllLanes];
    float* dst[kAllLanes];
    for (int k = 0; k < kAllLanes; ++k) { src[k] = state_.lane(k); dst[k] = next_.lane(k); }

    std::atomic<bool> ok{true};
    const int blocks = (count_ + kBlock - 1) / kBlock;
    const bool batched = batchContact_;
    auto runBlocks = [&](int b0, int b1) {
        Flight flights[kBlockFlights];
        // Kept off the stack: a stack-resident batch buffer made GCC -O2 spill the flight
        // state of the integration loop and slowed open-air steps by about 2.5x.
        alignas(64) static thread_local ContactBatch contacts;
        for (int b = b0; b < b1; ++b) {
            const int blockFirst = b * kBlock;
            const int blockCount = std::min(kBlock, count_ - blockFirst);
            const int groups = (blockCount + kLanes - 1) / kLanes;
            bool asleep[kBlock] = {};
            bool held[kBlock] = {};   // leaves of groups that sleep as a whole
            std::uint8_t windCached[kBlock] = {};
            V3 windCache[kBlock];
            int awakeBlock = 0;
            for (int g = 0; g < groups; ++g) {
                const int first = blockFirst + g * kLanes;
                const int n = std::min(kLanes, count_ - first);
                int awake = 0;
                for (int l = 0; l < n; ++l) {
                    const int i = first + l;
                    const int k = i - blockFirst;
                    // The first wind sample of a leaf is kept, so a leaf is sampled once per step.
                    V3 wind;
                    if (windCached[k]) {
                        wind = windCache[k];
                    } else {
                        wind = v3(airAt(Vec3{src[PX][i], src[PY][i], src[PZ][i]}, frozen));
                        windCache[k] = wind;
                        windCached[k] = 1;
                    }
                    if (!finite(wind)) { ok.store(false, std::memory_order_relaxed); return; }
                    air[i] = wind.x; air[padded_ + i] = wind.y; air[2 * padded_ + i] = wind.z;
                    if (sleepOn && !envChanged && src[REST][i] >= kSleepFrames) {
                        const V3 dw = sub(wind, {src[AX][i], src[AY][i], src[AZ][i]});
                        asleep[k] = dot(dw, dw) < kWakeAir * kWakeAir;
                    }
                    if (!asleep[k]) ++awake;
                }
                if (awake == 0) {
                    for (int l = 0; l < n; ++l) held[first + l - blockFirst] = true;
                } else {
                    awakeBlock += awake;
                }
            }
            if (awakeBlock == 0) {
                for (int k = 0; k < kAllLanes; ++k)
                    std::memcpy(dst[k] + blockFirst, src[k] + blockFirst, sizeof(float) * std::size_t(blockCount));
                continue;
            }
            bool touched[kBlock] = {};
            for (int g = 0; g < groups; ++g) {
                Flight& f = flights[g];
                const int first = blockFirst + g * kLanes;
                const int n = std::min(kLanes, count_ - first);
                for (int l = 0; l < kLanes; ++l) {
                    const int i = first + (l < n ? l : 0);
                    const int k = first + l - blockFirst;
                    const V3 c{src[PX][i], src[PY][i], src[PZ][i]};
                    const V3 wind{air[i], air[padded_ + i], air[2 * padded_ + i]};
                    const float sz = src[SZ][i];
                    const float area = sz * sz;
                    const V3 I{area * (solver.inertia.x + sz * solver.added.y), area * solver.inertia.y,
                               area * (solver.inertia.z + sz * solver.added.z)};
                    if (!std::isnormal(I.x) || !std::isnormal(I.y) || !std::isnormal(I.z)) {
                        ok.store(false, std::memory_order_relaxed); return;
                    }
                    const Q4 q{src[QX][i], src[QY][i], src[QZ][i], src[QW][i]};
                    const Q4 iq = inverse(q);
                    set3(f.velocity, l, rotate(iq, sub({src[VX][i], src[VY][i], src[VZ][i]}, wind)));
                    set3(f.spin, l, rotate(iq, {src[WX][i], src[WY][i], src[WZ][i]}));
                    set3(f.start, l, c);
                    set3(f.moved, l, {0, 0, 0});
                    set3(f.wind, l, wind);
                    set3(f.inertia, l, I);
                    setQ(f, l, q);
                    f.size.v[l] = sz;
                    f.mass.v[l] = 1.0f + sz * solver.added.x;
                    f.reach.v[l] = sz * std::max(solver.halfA, solver.halfB) + solver.clearance;
                    f.gap.v[l] = kOpen;
                    const bool inactive = l >= n || held[std::min(k, kBlock - 1)];
                    if (inactive) {
                        // Never reaches the collider, so the contact lists skip it.
                        f.gap.v[l] = kOpen;
                        f.reach.v[l] = -kOpen;
                    } else if (collide) {
                        const float d = col.dist(c);
                        if (badDist(d)) { ok.store(false, std::memory_order_relaxed); return; }
                        f.gap.v[l] = d;
                    }
                }
            }
            for (int sub_ = 0; sub_ < s.substeps; ++sub_) {
                L4 prev[kBlockFlights][3];
                L4 prevGap[kBlockFlights];
                for (int g = 0; g < groups; ++g) {
                    Flight& f = flights[g];
                    if (doSweep) {
                        prev[g][0] = f.moved[0]; prev[g][1] = f.moved[1]; prev[g][2] = f.moved[2];
                        prevGap[g] = f.gap;
                    }
#ifdef __ARM_NEON
                    if (useNeon_) advance<Neon4>(solver, f);
                    else advance<Scalar4>(solver, f);
#else
                    advance<Scalar4>(solver, f);
#endif
                }
                if (!collide) continue;
                if (doSweep) {
                    for (int k = 0; k < blockCount; ++k) {
                        if (held[k]) continue;
                        Flight& f = flights[k / kLanes];
                        const int l = k % kLanes;
                        if (f.gap.v[l] > f.reach.v[l]) continue;
                        // Only a substep longer than the free distance can cross an obstacle.
                        if (f.gap.v[l] <= solver.clearance && prevGap[k / kLanes].v[l] > solver.clearance) {
                            if (!sweep(solver, f, l, get3(prev[k / kLanes], l), col)) {
                                ok.store(false, std::memory_order_relaxed); return;
                            }
                        }
                    }
                }
                if (batched) {
                    if (!touchBatch(solver, flights, blockCount, contacts, col, touched)) {
                        ok.store(false, std::memory_order_relaxed); return;
                    }
                } else {
                    for (int k = 0; k < blockCount; ++k) {
                        if (held[k]) continue;
                        Flight& f = flights[k / kLanes];
                        const int l = k % kLanes;
                        if (f.gap.v[l] > f.reach.v[l]) continue;
                        if (!touch(solver, f, l, col, touched[k])) { ok.store(false, std::memory_order_relaxed); return; }
                    }
                }
            }
            for (int k = 0; k < blockCount; ++k) {
                const int i = blockFirst + k;
                if (asleep[k]) {
                    for (int q = 0; q < kAllLanes; ++q) dst[q][i] = src[q][i];
                    continue;
                }
                const Flight& f = flights[k / kLanes];
                const int l = k % kLanes;
                const Q4 q = getQ(f, l);
                const V3 p = plus(get3(f.start, l), get3(f.moved, l));
                const V3 v = plus(rotate(q, get3(f.velocity, l)), get3(f.wind, l));
                const V3 w = rotate(q, get3(f.spin, l));
                if (!finite(q) || !finite(p) || !finite(v) || !finite(w)) { ok.store(false, std::memory_order_relaxed); return; }
                dst[PX][i] = p.x; dst[PY][i] = p.y; dst[PZ][i] = p.z;
                dst[VX][i] = v.x; dst[VY][i] = v.y; dst[VZ][i] = v.z;
                dst[WX][i] = w.x; dst[WY][i] = w.y; dst[WZ][i] = w.z;
                dst[QX][i] = q.x; dst[QY][i] = q.y; dst[QZ][i] = q.z; dst[QW][i] = q.w;
                float rest = 0.0f;
                if (sleepOn && touched[k] && !envChanged && dot(v, v) < 0.03f * 0.03f && dot(w, w) < 1.0f * 1.0f) {
                    const float prevRest = src[REST][i] >= kSleepFrames ? 0.0f : src[REST][i];
                    rest = prevRest + 1.0f;
                    if (rest >= kSleepFrames) {
                        dst[VX][i] = dst[VY][i] = dst[VZ][i] = 0.0f;
                        dst[WX][i] = dst[WY][i] = dst[WZ][i] = 0.0f;
                        dst[AX][i] = air[i]; dst[AY][i] = air[padded_ + i]; dst[AZ][i] = air[2 * padded_ + i];
                    }
                }
                dst[REST][i] = rest;
            }
        }
    };

    if (blocks > 0) {
        if (pool_) {
            ParallelForOptions opt;
            opt.grain = 1;
            opt.minItems = 2;
            pool_->parallelFor(blocks, runBlocks, opt);
        } else {
            runBlocks(0, blocks);
        }
    }
    if (!ok.load(std::memory_order_relaxed)) return false;
    std::swap(state_, next_);
    lastGravity_ = s.gravity;
    lastAir_ = s.airDensity;
    time_ += double(s.dt);
    for (Gust& g : gusts_) if (g.remaining > 0.0f) g.remaining = std::max(0.0f, g.remaining - s.dt);
    return true;
}

double FallingLeaves::relativeEnergy(int i, float airDensity) const {
    LeafStep st;
    st.airDensity = airDensity;
    Solver s;
    if (!valid_ || !makeSolver(spec_, added_, st, s)) return 0.0;
    const Q4 q{lane(QX)[i], lane(QY)[i], lane(QZ)[i], lane(QW)[i]};
    const Q4 iq = inverse(q);
    const float sz = lane(SZ)[i], area = sz * sz;
    const V3 I{area * (s.inertia.x + sz * s.added.y), area * s.inertia.y, area * (s.inertia.z + sz * s.added.z)};
    const float mass = 1.0f + sz * s.added.x;
    const V3 u = rotate(iq, v3(velocity(i) - airVelocity(position(i))));
    const V3 w = rotate(iq, v3(spin(i)));
    return 0.5 * (double(u.x) * u.x + double(mass) * u.y * u.y + double(u.z) * u.z +
                  double(I.x) * w.x * w.x + double(I.y) * w.y * w.y + double(I.z) * w.z * w.z);
}

std::uint64_t FallingLeaves::stateHash() const {
    std::uint64_t h = 0xcbf29ce484222325ull;
    if (!valid_) return h;
    hashU32(h, static_cast<std::uint32_t>(count_));
    hashU32(h, sleeping_ ? 1u : 0u);
    hashF64(h, time_);
    hashF64(h, lastGravity_.x); hashF64(h, lastGravity_.y); hashF64(h, lastGravity_.z);
    hashF32(h, lastAir_);
    for (const Gust& g : gusts_) {
        for (const Vec3* v : {&g.g.center, &g.g.axis, &g.g.drag}) {
            hashF64(h, v->x); hashF64(h, v->y); hashF64(h, v->z);
        }
        hashF32(h, g.g.radius); hashF32(h, g.g.repel); hashF32(h, g.g.swirl);
        hashF32(h, g.g.spin); hashF32(h, g.g.duration); hashF32(h, g.remaining);
    }
    for (int k = 0; k < kAllLanes; ++k) {
        const float* a = lane(k);
        for (int i = 0; i < count_; ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, a + i, 4);
            for (int b = 0; b < 4; ++b) {
                h ^= (bits >> (8 * b)) & 0xffu;
                h *= 0x100000001b3ull;
            }
        }
    }
    return h;
}

bool FallingLeaves::allFinite() const {
    if (!valid_) return false;
    for (int k = 0; k < kStateLanes; ++k) {
        const float* a = lane(k);
        for (int i = 0; i < count_; ++i) if (!std::isfinite(a[i])) return false;
    }
    return true;
}

std::size_t FallingLeaves::memoryBytes() const { return state_.bytes() + next_.bytes() + arena_.capacity(); }


// ---------------------------------------------------------------------------
// Bit-exact snapshots (design follows symplect3d PR #52, src/leaf.rs)
// ---------------------------------------------------------------------------
namespace {

// Payload: u32 count, u8 sleeping, f64 time, f64 lastGravity[3], f32 lastAir,
// kMaxGestures * (f64 center[3], axis[3], drag[3], f32 radius, repel, swirl, spin, duration, remaining),
// then kAllLanes * count floats, lane-major.
constexpr std::size_t kLeafFixedBytes = 4 + 1 + 8 + 3 * 8 + 4;
constexpr std::size_t kLeafGustBytes = 9 * 8 + 6 * 4;

void writeVec3(SnapshotWriter& w, const Vec3& v) { w.f64(v.x); w.f64(v.y); w.f64(v.z); }
bool readVec3(SnapshotReader& r, Vec3& v) { return r.f64(v.x) && r.f64(v.y) && r.f64(v.z); }

} // namespace

void FallingLeaves::exportSnapshot(std::vector<std::uint8_t>& out) const {
    const std::size_t n = valid_ ? static_cast<std::size_t>(count_) : 0;
    SnapshotWriter w(out);
    w.begin(SnapshotSchema::FallingLeaves,
            kLeafFixedBytes + kLeafGustBytes * kMaxGestures + sizeof(float) * kAllLanes * n);
    w.u32(static_cast<std::uint32_t>(n));
    w.u8(sleeping_ ? 1 : 0);
    w.f64(time_);
    writeVec3(w, lastGravity_);
    w.f32(lastAir_);
    for (const Gust& g : gusts_) {
        writeVec3(w, g.g.center); writeVec3(w, g.g.axis); writeVec3(w, g.g.drag);
        w.f32(g.g.radius); w.f32(g.g.repel); w.f32(g.g.swirl); w.f32(g.g.spin); w.f32(g.g.duration);
        w.f32(g.remaining);
    }
    for (int k = 0; k < kAllLanes; ++k) {
        const float* a = lane(k);
        for (std::size_t i = 0; i < n; ++i) w.f32(a[i]);
    }
    w.finish();
}

SnapshotError FallingLeaves::restoreSnapshot(const std::uint8_t* data, std::size_t size) {
    SnapshotReader r(nullptr, 0);
    const SnapshotError opened = openSnapshot(data, size, SnapshotSchema::FallingLeaves, r);
    if (opened != SnapshotError::Ok) return opened;
    if (!valid_) return SnapshotError::DimensionMismatch;

    std::uint32_t count = 0;
    std::uint8_t sleeping = 0;
    double time = 0.0;
    Vec3 lastGravity;
    float lastAir = 0.0f;
    Gust gusts[kMaxGestures];
    if (!r.u32(count) || !r.u8(sleeping) || !r.f64(time) || !readVec3(r, lastGravity) || !r.f32(lastAir)) {
        return SnapshotError::MalformedPayload;
    }
    for (Gust& g : gusts) {
        if (!readVec3(r, g.g.center) || !readVec3(r, g.g.axis) || !readVec3(r, g.g.drag) ||
            !r.f32(g.g.radius) || !r.f32(g.g.repel) || !r.f32(g.g.swirl) || !r.f32(g.g.spin) ||
            !r.f32(g.g.duration) || !r.f32(g.remaining)) {
            return SnapshotError::MalformedPayload;
        }
    }
    if (count > static_cast<std::uint32_t>(capacity_)) return SnapshotError::DimensionMismatch;
    const std::size_t n = count;
    if (r.remaining() != sizeof(float) * kAllLanes * n) {
        return r.remaining() < sizeof(float) * kAllLanes * n ? SnapshotError::MalformedPayload
                                                             : SnapshotError::TrailingBytes;
    }
    if (sleeping > 1) return SnapshotError::InvalidBoundary;
    if (!std::isfinite(time) || time < 0.0) return SnapshotError::InvalidBoundary;
    if (!finiteD(lastGravity) || !std::isfinite(lastAir) || lastAir < 0.0f) return SnapshotError::NonFinite;
    for (const Gust& g : gusts) {
        const LeafGesture& q = g.g;
        if (!finiteD(q.center) || !finiteD(q.axis) || !finiteD(q.drag) || !std::isfinite(q.radius) ||
            !std::isfinite(q.repel) || !std::isfinite(q.swirl) || !std::isfinite(q.spin) ||
            !std::isfinite(q.duration) || !std::isfinite(g.remaining)) {
            return SnapshotError::NonFinite;
        }
        if (g.remaining < 0.0f) return SnapshotError::InvalidBoundary;
        // An active gust divides by its duration.
        if (g.remaining > 0.0f && !(q.duration > 0.0f && q.radius > 0.0f)) return SnapshotError::InvalidBoundary;
    }

    // Validate every lane before writing anything.
    const std::uint8_t* lanes = data + (size - r.remaining());
    auto at = [&](int k, std::size_t i) {
        float v;
        std::uint32_t bits = 0;
        const std::uint8_t* p = lanes + sizeof(float) * (static_cast<std::size_t>(k) * n + i);
        for (int b = 0; b < 4; ++b) bits |= static_cast<std::uint32_t>(p[b]) << (8 * b);
        std::memcpy(&v, &bits, 4);
        return v;
    };
    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k < kAllLanes; ++k) {
            if (!std::isfinite(at(k, i))) return SnapshotError::NonFinite;
        }
        if (!quaternionBitsValid(at(QX, i), at(QY, i), at(QZ, i), at(QW, i))) return SnapshotError::InvalidQuaternion;
        const float sz = at(SZ, i);
        if (!(sz >= 0.01f && sz <= 100.0f)) return SnapshotError::OutOfRange;
        if (at(REST, i) < 0.0f) return SnapshotError::InvalidBoundary;
    }

    // Commit: every check passed.
    for (int k = 0; k < kAllLanes; ++k) {
        float* dst = lane(k);
        for (std::size_t i = 0; i < n; ++i) dst[i] = at(k, i);
    }
    count_ = static_cast<int>(n);
    sleeping_ = sleeping != 0;
    time_ = time;
    lastGravity_ = lastGravity;
    lastAir_ = lastAir;
    for (int k = 0; k < kMaxGestures; ++k) gusts_[k] = gusts[k];
    return SnapshotError::Ok;
}

} // namespace mphys
