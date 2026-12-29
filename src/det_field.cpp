// S15: 4-lane deterministic hash, unbounded discrete fBm, turbulent wind and
// complex phase batches. Compiled with -ffp-contract=off.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #123
// (commits 7409712 / 65e2a6e), MIT License, Copyright (c) 2026 tuzumi minami.

#include "mphys/det_field.hpp"
#include "mphys/snapshot.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

namespace mphys {
namespace det {

namespace {

constexpr float kBias = 12582912.0f;      // 2^23 + 2^22
constexpr float kNearLimit = 4194304.0f;  // 2^22
constexpr float kWholeCell = 8388608.0f;  // 2^23

inline std::int32_t satI32FromFloat(float v) noexcept { return truncSatI32Scalar(v); }

// math.rs split_cell: floor and fractional offset, saturating beyond i32.
inline void splitCell(float x, std::int32_t& cell, float& frac) noexcept {
    if (std::fabs(x) >= kWholeCell) {
        cell = satI32FromFloat(x);
        frac = 0.0f;
        return;
    }
    const float fl = std::floor(x);
    cell = satI32FromFloat(fl);
    frac = x - fl;
}

inline float unitFromHash(std::uint32_t h) noexcept {
    return static_cast<float>(static_cast<std::int32_t>(h & 0x00ffffffu)) * (1.0f / 16777216.0f);
}

inline Float4 unit4(Uint4 h) noexcept {
    return toFloat4(bitcastToInt4(hashU32_4(h) & Uint4::splat(0x00ffffffu))) * Float4::splat(1.0f / 16777216.0f);
}

inline bool nearOrigin2(Float4 x, Float4 y) noexcept {
    const Float4 lim = Float4::splat(kNearLimit);
    return all(cmplt(abs4(x), lim) & cmplt(abs4(y), lim));
}

inline bool nearOrigin3(Float4 x, Float4 y, Float4 z) noexcept {
    const Float4 lim = Float4::splat(kNearLimit);
    return all(cmplt(abs4(x), lim) & cmplt(abs4(y), lim) & cmplt(abs4(z), lim));
}

// split_cells: lattice index bits and smoothed offset. Valid for |x| < 2^22.
inline void splitCells4(Float4 x, Uint4& index, Float4& u) noexcept {
    const Float4 cell = floor4(x);
    const Float4 f = x - cell;
    const Uint4 bits = bitcastToUint4(cell + Float4::splat(kBias));
    index = bits + (~Uint4::splat(floatToBits(kBias)) + Uint4::splat(1u));
    u = f * f * (Float4::splat(3.0f) - Float4::splat(2.0f) * f);
}

MPHYS_NOINLINE Float4 valueNoise2Each(Float4 x, Float4 y) noexcept {
    float a[4], b[4], o[4];
    x.store(a);
    y.store(b);
    for (int i = 0; i < 4; ++i) o[i] = valueNoise2Scalar(a[i], b[i]);
    return Float4::load(o);
}

MPHYS_NOINLINE Float4 valueNoise3Each(Float4 x, Float4 y, Float4 z) noexcept {
    float a[4], b[4], c[4], o[4];
    x.store(a);
    y.store(b);
    z.store(c);
    for (int i = 0; i < 4; ++i) o[i] = valueNoise3Scalar(a[i], b[i], c[i]);
    return Float4::load(o);
}

} // namespace

Uint4 hashU32x4(Uint4 x) noexcept { return hashU32_4(x); }

void hashU32x4(const std::uint32_t in[4], std::uint32_t out[4]) noexcept {
    const Uint4 h = hashU32_4(Uint4::load(in));
#if defined(MPHYS_DET_SIMD_NEON)
    vst1q_u32(out, h.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), h.raw);
#else
    for (int i = 0; i < 4; ++i) out[i] = h.v[i];
#endif
}

float hash3Scalar(std::int32_t ix, std::int32_t iy, std::int32_t iz) noexcept {
    const std::uint32_t h = hashU32(static_cast<std::uint32_t>(ix) * 374761393u ^
                                    static_cast<std::uint32_t>(iy) * 668265263u ^
                                    static_cast<std::uint32_t>(iz) * 2147483647u);
    return unitFromHash(h);
}

float valueNoise3Scalar(float x, float y, float z) noexcept {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return 0.0f;
    std::int32_t ix, iy, iz;
    float fx, fy, fz;
    splitCell(x, ix, fx);
    splitCell(y, iy, fy);
    splitCell(z, iz, fz);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float uz = fz * fz * (3.0f - 2.0f * fz);
    const std::int32_t jx = static_cast<std::int32_t>(static_cast<std::uint32_t>(ix) + 1u);
    const std::int32_t jy = static_cast<std::int32_t>(static_cast<std::uint32_t>(iy) + 1u);
    const std::int32_t jz = static_cast<std::int32_t>(static_cast<std::uint32_t>(iz) + 1u);
    const float n000 = hash3Scalar(ix, iy, iz);
    const float n100 = hash3Scalar(jx, iy, iz);
    const float n010 = hash3Scalar(ix, jy, iz);
    const float n110 = hash3Scalar(jx, jy, iz);
    const float n001 = hash3Scalar(ix, iy, jz);
    const float n101 = hash3Scalar(jx, iy, jz);
    const float n011 = hash3Scalar(ix, jy, jz);
    const float n111 = hash3Scalar(jx, jy, jz);
    const float nx00 = n000 + (n100 - n000) * ux;
    const float nx10 = n010 + (n110 - n010) * ux;
    const float nx01 = n001 + (n101 - n001) * ux;
    const float nx11 = n011 + (n111 - n011) * ux;
    const float nxy0 = nx00 + (nx10 - nx00) * uy;
    const float nxy1 = nx01 + (nx11 - nx01) * uy;
    return nxy0 + (nxy1 - nxy0) * uz;
}

float fbm3Scalar(float x, float y, float z, int octaves) noexcept {
    if (octaves <= 0) return 0.0f;
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    for (int o = 0; o < octaves; ++o) {
        if (amp == 0.0f) break;
        sum += amp * valueNoise3Scalar(x, y, z);
        norm += amp;
        const float nx = x * 2.03f + 13.7f;
        const float ny = y * 2.03f + -7.3f;
        const float nz = z * 2.03f + 5.1f;
        x = nx;
        y = ny;
        z = nz;
        amp *= 0.5f;
    }
    return norm > 0.0f ? sum / norm : 0.0f;
}

Float4 valueNoise2x4(Float4 x, Float4 y) noexcept {
    if (!nearOrigin2(x, y)) return valueNoise2Each(x, y);
    Uint4 ix, iy;
    Float4 ux, uy;
    splitCells4(x, ix, ux);
    splitCells4(y, iy, uy);
    const Uint4 px0 = ix * Uint4::splat(374761393u);
    const Uint4 px1 = px0 + Uint4::splat(374761393u);
    const Uint4 py0 = iy * Uint4::splat(668265263u);
    const Uint4 py1 = py0 + Uint4::splat(668265263u);
    const Float4 a = unit4(px0 ^ py0);
    const Float4 b = unit4(px1 ^ py0);
    const Float4 c = unit4(px0 ^ py1);
    const Float4 d = unit4(px1 ^ py1);
    return lerp4(lerp4(a, b, ux), lerp4(c, d, ux), uy);
}

Float4 valueNoise3x4(Float4 x, Float4 y, Float4 z) noexcept {
    if (!nearOrigin3(x, y, z)) return valueNoise3Each(x, y, z);
    Uint4 ix, iy, iz;
    Float4 ux, uy, uz;
    splitCells4(x, ix, ux);
    splitCells4(y, iy, uy);
    splitCells4(z, iz, uz);
    const Uint4 px0 = ix * Uint4::splat(374761393u);
    const Uint4 px1 = px0 + Uint4::splat(374761393u);
    const Uint4 py0 = iy * Uint4::splat(668265263u);
    const Uint4 py1 = py0 + Uint4::splat(668265263u);
    const Uint4 pz0 = iz * Uint4::splat(2147483647u);
    const Uint4 pz1 = pz0 + Uint4::splat(2147483647u);
    const Uint4 a0 = py0 ^ pz0, b0 = py1 ^ pz0, a1 = py0 ^ pz1, b1 = py1 ^ pz1;
    const Float4 n000 = unit4(px0 ^ a0);
    const Float4 n100 = unit4(px1 ^ a0);
    const Float4 n010 = unit4(px0 ^ b0);
    const Float4 n110 = unit4(px1 ^ b0);
    const Float4 n001 = unit4(px0 ^ a1);
    const Float4 n101 = unit4(px1 ^ a1);
    const Float4 n011 = unit4(px0 ^ b1);
    const Float4 n111 = unit4(px1 ^ b1);
    const Float4 near = lerp4(lerp4(n000, n100, ux), lerp4(n010, n110, ux), uy);
    const Float4 far = lerp4(lerp4(n001, n101, ux), lerp4(n011, n111, ux), uy);
    return lerp4(near, far, uz);
}

Float4 fbm2x4(Float4 x, Float4 y, int octaves) noexcept {
    if (octaves <= 0) return Float4::zero();
    Float4 sum = Float4::zero();
    float amp = 0.5f;
    float norm = 0.0f;
    for (int o = 0; o < octaves; ++o) {
        if (amp == 0.0f) break;
        sum = sum + Float4::splat(amp) * valueNoise2x4(x, y);
        norm += amp;
        const Float4 nx = x * Float4::splat(1.62f) - y * Float4::splat(1.21f);
        const Float4 ny = x * Float4::splat(1.21f) + y * Float4::splat(1.62f);
        x = nx;
        y = ny;
        amp *= 0.5f;
    }
    return norm > 0.0f ? sum / Float4::splat(norm) : Float4::zero();
}

Float4 fbm3x4(Float4 x, Float4 y, Float4 z, int octaves) noexcept {
    if (octaves <= 0) return Float4::zero();
    Float4 sum = Float4::zero();
    float amp = 0.5f;
    float norm = 0.0f;
    for (int o = 0; o < octaves; ++o) {
        if (amp == 0.0f) break;
        sum = sum + Float4::splat(amp) * valueNoise3x4(x, y, z);
        norm += amp;
        const Float4 nx = x * Float4::splat(2.03f) + Float4::splat(13.7f);
        const Float4 ny = y * Float4::splat(2.03f) + Float4::splat(-7.3f);
        const Float4 nz = z * Float4::splat(2.03f) + Float4::splat(5.1f);
        x = nx;
        y = ny;
        z = nz;
        amp *= 0.5f;
    }
    return norm > 0.0f ? sum / Float4::splat(norm) : Float4::zero();
}

TurbulentWindField4::Frozen TurbulentWindField4::frozen(float t) const noexcept {
    constexpr float kTau = 6.28318530717958647692f;
    const float phase = t * gustFrequencyHz * kTau;
    const float gust = 0.55f * sinScalar(phase) + 0.30f * sinScalar(phase * 1.73f + 1.1f) +
                       0.15f * cosScalar(phase * 3.1f);
    const float len = std::sqrt(baseVelocity[0] * baseVelocity[0] + baseVelocity[1] * baseVelocity[1] +
                                baseVelocity[2] * baseVelocity[2]);
    Frozen f;
    for (int i = 0; i < 3; ++i) {
        const float dir = len > 0.0f ? baseVelocity[i] / len : 0.0f;
        f.velocity[i] = baseVelocity[i] + dir * (gust * gustAmplitude);
        f.offset[i] = baseVelocity[i] * (t * 0.15f);
    }
    // normalize_or_zero: a zero or non-finite length yields zero. Rust returns zero when length is 0.
    if (!(len > 0.0f)) {
        for (int i = 0; i < 3; ++i) f.velocity[i] = baseVelocity[i];
    }
    f.scale = turbulenceScale;
    f.turbulence = 0.35f * gustAmplitude;
    return f;
}

void TurbulentWindField4::sample(float x, float y, float z, float t, float out[3]) const noexcept {
    const Frozen air = frozen(t);
    const float px = x * air.scale - air.offset[0];
    const float py = y * air.scale - air.offset[1];
    const float pz = z * air.scale - air.offset[2];
    const float nx = fbm3Scalar(px, py, pz, 2) * 2.0f - 1.0f;
    const float ny = fbm3Scalar(px + 11.3f, py + 4.7f, pz + -8.1f, 2) * 2.0f - 1.0f;
    const float nz = fbm3Scalar(px + -5.2f, py + 17.1f, pz + 3.4f, 2) * 2.0f - 1.0f;
    out[0] = air.velocity[0] + nx * air.turbulence;
    out[1] = air.velocity[1] + (ny * 0.35f) * air.turbulence;
    out[2] = air.velocity[2] + nz * air.turbulence;
}

WindBatch4 sampleWindBatch4(const TurbulentWindField4& wind,
                            Float4 x, Float4 y, Float4 z, float t) noexcept {
    const TurbulentWindField4::Frozen air = wind.frozen(t);
    const Float4 px = x * Float4::splat(air.scale) - Float4::splat(air.offset[0]);
    const Float4 py = y * Float4::splat(air.scale) - Float4::splat(air.offset[1]);
    const Float4 pz = z * Float4::splat(air.scale) - Float4::splat(air.offset[2]);
    const Float4 two = Float4::splat(2.0f);
    const Float4 one = Float4::splat(1.0f);
    const Float4 nx = fbm3x4(px, py, pz, 2) * two - one;
    const Float4 ny = fbm3x4(px + Float4::splat(11.3f), py + Float4::splat(4.7f), pz + Float4::splat(-8.1f), 2) * two - one;
    const Float4 nz = fbm3x4(px + Float4::splat(-5.2f), py + Float4::splat(17.1f), pz + Float4::splat(3.4f), 2) * two - one;
    WindBatch4 out;
    out.x = Float4::splat(air.velocity[0]) + nx * Float4::splat(air.turbulence);
    out.y = Float4::splat(air.velocity[1]) + (ny * Float4::splat(0.35f)) * Float4::splat(air.turbulence);
    out.z = Float4::splat(air.velocity[2]) + nz * Float4::splat(air.turbulence);
    return out;
}

ComplexPhase4 evalComplexPhaseBatch4(const double omega[4], double t, const double* phase0) noexcept {
    constexpr double kTau = 6.283185307179586476925286766559;
    float angle[4];
    for (int i = 0; i < 4; ++i) {
        double turns = omega[i] * t;
        if (phase0) turns = turns + phase0[i];
        turns = turns / kTau;
        const double reduced = turns - std::round(turns);
        angle[i] = static_cast<float>(reduced * kTau);
    }
    const Float4 a = Float4::load(angle);
    const SinCos4 sc = sinCos4(a);
    ComplexPhase4 out;
    out.sin = sc.sin;
    out.cos = sc.cos;
    out.angle = a;
    return out;
}

void rotateComplexBatch4(Float4 re, Float4 im, Float4 s, Float4 c, Float4& reOut, Float4& imOut) noexcept {
    const Float4 r = re * c - im * s;
    const Float4 m = re * s + im * c;
    reOut = r;
    imOut = m;
}

std::uint64_t hashDetFieldRegression() noexcept {
    std::uint64_t h = kFnv1a64Offset;
    std::uint32_t seed = 0x12345678u;
    auto next = [&]() noexcept {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    auto uf = [&](float lo, float hi) noexcept {
        const float u = static_cast<float>(next() >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    };
    for (int i = 0; i < 64; ++i) {
        std::uint32_t in[4], out[4];
        for (int k = 0; k < 4; ++k) in[k] = next();
        hashU32x4(in, out);
        for (int k = 0; k < 4; ++k) mphys::hashU32(h, out[k]);
    }
    const float reaches[4] = {3.0f, 1.0e3f, 4.3e6f, 5.0e9f};
    for (int i = 0; i < 256; ++i) {
        float x[4], y[4], z[4];
        const float reach = reaches[i % 4];
        for (int k = 0; k < 4; ++k) {
            x[k] = uf(-reach, reach);
            y[k] = uf(-reach, reach);
            z[k] = uf(-reach, reach);
        }
        const int oct = 1 + (i % 6);
        const auto n2 = fbm2x4(Float4::load(x), Float4::load(y), oct).toArray();
        const auto n3 = fbm3x4(Float4::load(x), Float4::load(y), Float4::load(z), oct).toArray();
        for (int k = 0; k < 4; ++k) {
            mphys::hashF32(h, n2[k]);
            mphys::hashF32(h, n3[k]);
        }
    }
    const float edges[8] = {0.0f, bitsToFloat(1u), 1.0e30f, std::numeric_limits<float>::infinity(),
                            -0.0f, -bitsToFloat(1u), -1.0e30f, std::numeric_limits<float>::quiet_NaN()};
    for (float e : edges) {
        const float x[4] = {e, 0.3f, -1.7f, 40.2f};
        const float y[4] = {5.5f, e, -3.1f, 8.8f};
        const float z[4] = {-0.4f, 2.2f, e, 1.9f};
        const auto n = fbm3x4(Float4::load(x), Float4::load(y), Float4::load(z), 4).toArray();
        for (int k = 0; k < 4; ++k) mphys::hashF32(h, n[k]);
    }
    TurbulentWindField4 wind;
    wind.baseVelocity[0] = 2.5f;
    wind.baseVelocity[1] = 0.2f;
    wind.baseVelocity[2] = -1.1f;
    wind.gustAmplitude = 1.7f;
    wind.gustFrequencyHz = 0.35f;
    wind.turbulenceScale = 0.8f;
    for (int i = 0; i < 32; ++i) {
        float x[4], y[4], z[4];
        for (int k = 0; k < 4; ++k) {
            x[k] = uf(-50.0f, 50.0f);
            y[k] = uf(-5.0f, 20.0f);
            z[k] = uf(-50.0f, 50.0f);
        }
        const float t = 0.37f * static_cast<float>(i);
        const WindBatch4 w = sampleWindBatch4(wind, Float4::load(x), Float4::load(y), Float4::load(z), t);
        const auto wx = w.x.toArray(), wy = w.y.toArray(), wz = w.z.toArray();
        for (int k = 0; k < 4; ++k) {
            mphys::hashF32(h, wx[k]);
            mphys::hashF32(h, wy[k]);
            mphys::hashF32(h, wz[k]);
        }
    }
    for (int i = 0; i < 32; ++i) {
        double omega[4], phase[4];
        for (int k = 0; k < 4; ++k) {
            omega[k] = static_cast<double>(uf(-20.0f, 20.0f));
            phase[k] = static_cast<double>(uf(-3.0f, 3.0f));
        }
        const double t = static_cast<double>(i) * 0.125 + (i == 31 ? 1.0e12 : 0.0);
        const ComplexPhase4 p = evalComplexPhaseBatch4(omega, t, phase);
        const auto s = p.sin.toArray(), c = p.cos.toArray();
        for (int k = 0; k < 4; ++k) {
            mphys::hashF32(h, s[k]);
            mphys::hashF32(h, c[k]);
        }
    }
    return h;
}

} // namespace det
} // namespace mphys
