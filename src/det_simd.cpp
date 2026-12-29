// Cross-architecture bit-exact 4-lane and 8-lane SIMD primitives implementation.
// Compiled with -ffp-contract=off (enforced in CMakeLists.txt) to prevent FMA contraction
// divergence between x86 SSE2/AVX2 and ARM64 NEON.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #104 & PR #112
// (commit 0498661), MIT License, Copyright (c) 2026 tuzumi minami.

#include "mphys/det_simd.hpp"
#include "mphys/snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace mphys {
namespace det {

namespace {

constexpr double kRound = 6755399441055744.0;
constexpr double kTwoOverPi = 0.63661977236758134308;
constexpr double kHalfPi = 1.57079632679489661923;
constexpr double kSinPoly[3] = {
    -0.16666654943701084,
     0.008332178146138854,
    -0.00019517298981385725
};
constexpr double kCosPoly[4] = {
    -0.49999999725108224,
     0.041666623324344516,
    -0.001388676379437604,
     2.4390450703564542e-5
};

constexpr float kWhole = 8388608.0f; // 2^23

inline float sinModerateScalar(float v) noexcept {
    const double x = static_cast<double>(v);
    const double shifted = x * kTwoOverPi + kRound;
    const std::uint64_t quadrant = doubleToBits(shifted);
    const double r = x - (shifted - kRound) * kHalfPi;
    const double r2 = r * r;
    const double r3 = r * r2;
    const double r4 = r2 * r2;
    const double s = (r + r3 * kSinPoly[0]) + (r3 * r2) * (kSinPoly[1] + r2 * kSinPoly[2]);
    const double c = ((1.0 + r2 * kCosPoly[0]) + r4 * kCosPoly[1]) +
                     (r4 * r2) * (kCosPoly[2] + r2 * kCosPoly[3]);
    const float value = static_cast<float>((quadrant & 1ull) ? c : s);
    std::uint32_t bits = floatToBits(value);
    bits ^= (static_cast<std::uint32_t>(quadrant) & 2u) << 30;
    return bitsToFloat(bits);
}

#if defined(MPHYS_DET_SIMD_NEON)
inline float32x2_t sinModeratePairNeon(float32x2_t v2) noexcept {
    const float64x2_t x = vcvt_f64_f32(v2);
    const float64x2_t roundV = vdupq_n_f64(kRound);
    const float64x2_t shifted = vaddq_f64(vmulq_f64(x, vdupq_n_f64(kTwoOverPi)), roundV);
    const uint64x2_t quadrant = vreinterpretq_u64_f64(shifted);
    const float64x2_t turns = vsubq_f64(shifted, roundV);
    const float64x2_t r = vsubq_f64(x, vmulq_f64(turns, vdupq_n_f64(kHalfPi)));
    const float64x2_t r2 = vmulq_f64(r, r);
    const float64x2_t r3 = vmulq_f64(r, r2);
    const float64x2_t r4 = vmulq_f64(r2, r2);
    const float64x2_t sHigh = vaddq_f64(vdupq_n_f64(kSinPoly[1]), vmulq_f64(r2, vdupq_n_f64(kSinPoly[2])));
    const float64x2_t s = vaddq_f64(vaddq_f64(r, vmulq_f64(r3, vdupq_n_f64(kSinPoly[0]))),
                                    vmulq_f64(vmulq_f64(r3, r2), sHigh));
    const float64x2_t cLow = vaddq_f64(vdupq_n_f64(1.0), vmulq_f64(r2, vdupq_n_f64(kCosPoly[0])));
    const float64x2_t cHigh = vaddq_f64(vdupq_n_f64(kCosPoly[2]), vmulq_f64(r2, vdupq_n_f64(kCosPoly[3])));
    const float64x2_t c = vaddq_f64(vaddq_f64(cLow, vmulq_f64(r4, vdupq_n_f64(kCosPoly[1]))),
                                    vmulq_f64(vmulq_f64(r4, r2), cHigh));
    const uint64x2_t oddMask = vtstq_u64(quadrant, vdupq_n_u64(1ull));
    const float64x2_t chosen = vbslq_f64(oddMask, c, s);
    const float32x2_t fval = vcvt_f32_f64(chosen);
    const uint32x2_t q32 = vmovn_u64(quadrant);
    const uint32x2_t sign = vshl_n_u32(vand_u32(q32, vdup_n_u32(2u)), 30);
    return vreinterpret_f32_u32(veor_u32(vreinterpret_u32_f32(fval), sign));
}
#elif defined(MPHYS_DET_SIMD_SSE2)
inline __m128 sinModeratePairSse2(__m128 v2) noexcept {
    const __m128d x = _mm_cvtps_pd(v2);
    const __m128d roundV = _mm_set1_pd(kRound);
    const __m128d shifted = _mm_add_pd(_mm_mul_pd(x, _mm_set1_pd(kTwoOverPi)), roundV);
    const __m128i quadrant = _mm_castpd_si128(shifted);
    const __m128d turns = _mm_sub_pd(shifted, roundV);
    const __m128d r = _mm_sub_pd(x, _mm_mul_pd(turns, _mm_set1_pd(kHalfPi)));
    const __m128d r2 = _mm_mul_pd(r, r);
    const __m128d r3 = _mm_mul_pd(r, r2);
    const __m128d r4 = _mm_mul_pd(r2, r2);
    const __m128d sHigh = _mm_add_pd(_mm_set1_pd(kSinPoly[1]), _mm_mul_pd(r2, _mm_set1_pd(kSinPoly[2])));
    const __m128d s = _mm_add_pd(_mm_add_pd(r, _mm_mul_pd(r3, _mm_set1_pd(kSinPoly[0]))),
                                 _mm_mul_pd(_mm_mul_pd(r3, r2), sHigh));
    const __m128d cLow = _mm_add_pd(_mm_set1_pd(1.0), _mm_mul_pd(r2, _mm_set1_pd(kCosPoly[0])));
    const __m128d cHigh = _mm_add_pd(_mm_set1_pd(kCosPoly[2]), _mm_mul_pd(r2, _mm_set1_pd(kCosPoly[3])));
    const __m128d c = _mm_add_pd(_mm_add_pd(cLow, _mm_mul_pd(r4, _mm_set1_pd(kCosPoly[1]))),
                                 _mm_mul_pd(_mm_mul_pd(r4, r2), cHigh));
    // Build 64-bit odd mask from bit 0 of each 64-bit lane.
    const __m128i qLow32 = _mm_shuffle_epi32(quadrant, _MM_SHUFFLE(2, 2, 0, 0));
    const __m128i odd32 = _mm_cmpeq_epi32(_mm_and_si128(qLow32, _mm_set1_epi32(1)), _mm_set1_epi32(1));
    const __m128d oddMask = _mm_castsi128_pd(odd32);
    const __m128d chosen = _mm_or_pd(_mm_and_pd(oddMask, c), _mm_andnot_pd(oddMask, s));
    const __m128 fval = _mm_cvtpd_ps(chosen);
    // Extract bit 1 of each 64-bit lane into lanes 0 and 1 of a 32-bit vector.
    const __m128i qPack = _mm_shuffle_epi32(quadrant, _MM_SHUFFLE(3, 1, 2, 0));
    const __m128i sign = _mm_slli_epi32(_mm_and_si128(qPack, _mm_set1_epi32(2)), 30);
    return _mm_xor_ps(fval, _mm_castsi128_ps(sign));
}
#endif

// Cold slow path for sin4 when any lane has |v| >= 120 or non-finite.
// Explicitly NO __attribute__((cold)) — only MPHYS_NOINLINE.
MPHYS_NOINLINE Float4 sin4LargeSlowPath(Float4 v, Float4 moderate) noexcept {
    float x[4], out[4];
    v.store(x);
    moderate.store(out);
    for (int i = 0; i < 4; ++i) {
        if (!(std::fabs(x[i]) < 120.0f)) {
            out[i] = sinLarge(x[i]);
        }
    }
    return Float4::load(out);
}

inline void splitCellScalar(float v, std::int32_t& cell, float& frac) noexcept {
    if (std::fabs(v) >= kWhole) {
        cell = truncSatI32Scalar(v);
        frac = 0.0f;
    } else {
        const float fl = std::floor(v);
        cell = truncSatI32Scalar(fl);
        frac = v - fl;
    }
}

inline void nextOctave2Scalar(float& x, float& y) noexcept {
    const float nx = x * 1.62f - y * 1.21f;
    const float ny = x * 1.21f + y * 1.62f;
    x = nx;
    y = ny;
}

inline void nextOctave2_4(Float4& x, Float4& y) noexcept {
    const Float4 nx = x * Float4::splat(1.62f) - y * Float4::splat(1.21f);
    const Float4 ny = x * Float4::splat(1.21f) + y * Float4::splat(1.62f);
    x = nx;
    y = ny;
}

} // namespace

MPHYS_NOINLINE float sinLarge(float v) noexcept {
    if (!std::isfinite(v)) return std::numeric_limits<float>::quiet_NaN();
    static constexpr std::uint32_t kTwoOverPiBits[24] = {
        0xa2u,       0xa2f9u,     0xa2f983u,   0xa2f9836eu, 0xf9836e4eu, 0x836e4e44u,
        0x6e4e4415u, 0x4e441529u, 0x441529fcu, 0x1529fc27u, 0x29fc2757u, 0xfc2757d1u,
        0x2757d1f5u, 0x57d1f534u, 0xd1f534ddu, 0xf534ddc0u, 0x34ddc0dbu, 0xddc0db62u,
        0xc0db6295u, 0xdb629599u, 0x6295993cu, 0x95993c43u, 0x993c4390u, 0x3c439041u,
    };
    const std::uint32_t bits = floatToBits(v);
    const std::uint32_t* words = &kTwoOverPiBits[(bits >> 26) & 15u];
    const std::uint32_t mantissa = ((bits & 0x00ffffffu) | 0x00800000u) << ((bits >> 23) & 7u);
    auto product = [mantissa](std::uint32_t word) noexcept -> std::uint64_t {
        return static_cast<std::uint64_t>(mantissa) * static_cast<std::uint64_t>(word);
    };
    const std::uint64_t turns =
        ((product(words[8]) >> 32) | (product(words[0]) << 32)) + product(words[4]);
    const std::uint64_t whole = (turns + (std::uint64_t{1} << 61)) >> 62;
    double x = static_cast<double>(static_cast<std::int64_t>(turns - (whole << 62))) *
               (kHalfPi / 4611686018427387904.0);
    std::uint32_t quadrant = static_cast<std::uint32_t>(whole);
    if (v < 0.0f) {
        quadrant = 0u - quadrant;
        x = -x;
    }
    const double x2 = x * x;
    const double x3 = x * x2;
    const double x4 = x2 * x2;
    const double s = (x + x3 * kSinPoly[0]) + (x3 * x2) * (kSinPoly[1] + x2 * kSinPoly[2]);
    const double c = ((1.0 + x2 * kCosPoly[0]) + x4 * kCosPoly[1]) +
                     (x4 * x2) * (kCosPoly[2] + x2 * kCosPoly[3]);
    const float value = static_cast<float>((quadrant & 1u) ? c : s);
    return (quadrant & 2u) ? -value : value;
}

float sinScalar(float v) noexcept {
    const float mag = std::fabs(v);
    if (mag < (1.0f / 4096.0f)) return v;
    if (mag < 120.0f) return sinModerateScalar(v);
    return sinLarge(v);
}

Float4 sin4(Float4 v) noexcept {
    const Float4 size = abs4(v);
    Float4 mod;
#if defined(MPHYS_DET_SIMD_NEON)
    const float32x2_t lo = sinModeratePairNeon(vget_low_f32(v.raw));
    const float32x2_t hi = sinModeratePairNeon(vget_high_f32(v.raw));
    mod.raw = vcombine_f32(lo, hi);
#elif defined(MPHYS_DET_SIMD_SSE2)
    const __m128 lo = sinModeratePairSse2(v.raw);
    const __m128 hi = sinModeratePairSse2(_mm_movehl_ps(v.raw, v.raw));
    mod.raw = _mm_movelh_ps(lo, hi);
#else
    for (int i = 0; i < 4; ++i) mod.v[i] = sinModerateScalar(v.v[i]);
#endif
    const Float4 res = select(cmplt(size, Float4::splat(1.0f / 4096.0f)), v, mod);
    if (all(cmplt(size, Float4::splat(120.0f)))) return res;
    return sin4LargeSlowPath(v, res);
}

Uint4 hashU32_4(Uint4 x) noexcept {
    x = x * Uint4::splat(747796405u) + Uint4::splat(2891336453u);
    const Uint4 shift = shrConst4(x, 28) + Uint4::splat(4u);
    const Uint4 word = (shrVar4(x, shift) ^ x) * Uint4::splat(277803737u);
    return shrConst4(word, 22) ^ word;
}

float valueNoise2Scalar(float x, float y) noexcept {
    if (!std::isfinite(x) || !std::isfinite(y)) return 0.0f;
    std::int32_t ix = 0, iy = 0;
    float fx = 0.0f, fy = 0.0f;
    splitCellScalar(x, ix, fx);
    splitCellScalar(y, iy, fy);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const std::int32_t jx = static_cast<std::int32_t>(static_cast<std::uint32_t>(ix) + 1u);
    const std::int32_t jy = static_cast<std::int32_t>(static_cast<std::uint32_t>(iy) + 1u);
    const float a = hash2Scalar(ix, iy);
    const float b = hash2Scalar(jx, iy);
    const float c = hash2Scalar(ix, jy);
    const float d = hash2Scalar(jx, jy);
    const float near = a + (b - a) * ux;
    const float far = c + (d - c) * ux;
    return near + (far - near) * uy;
}

float fbm2Scalar(float x, float y, int octaves) noexcept {
    if (octaves <= 0) return 0.0f;
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    for (int o = 0; o < octaves; ++o) {
        if (amp == 0.0f) break;
        sum += amp * valueNoise2Scalar(x, y);
        norm += amp;
        nextOctave2Scalar(x, y);
        amp *= 0.5f;
    }
    return norm > 0.0f ? (sum / norm) : 0.0f;
}

Float4 valueNoise2_4(Float4 x, Float4 y) noexcept {
    const Uint4 valid = finiteMask4(x) & finiteMask4(y);
    const Float4 cx = floor4(x);
    const Float4 cy = floor4(y);
    const Uint4 largeX = cmpge(abs4(x), Float4::splat(kWhole));
    const Uint4 largeY = cmpge(abs4(y), Float4::splat(kWhole));
    const Float4 fx = select(largeX, Float4::zero(), x - cx);
    const Float4 fy = select(largeY, Float4::zero(), y - cy);
    const Float4 ux = fade4(fx);
    const Float4 uy = fade4(fy);

    const Uint4 ix = bitcastToUint4(truncSatI32(select(largeX, x, cx)));
    const Uint4 iy = bitcastToUint4(truncSatI32(select(largeY, y, cy)));
    const Uint4 jx = ix + Uint4::splat(1u);
    const Uint4 jy = iy + Uint4::splat(1u);

    const Uint4 px0 = ix * Uint4::splat(374761393u);
    const Uint4 px1 = jx * Uint4::splat(374761393u);
    const Uint4 py0 = iy * Uint4::splat(668265263u);
    const Uint4 py1 = jy * Uint4::splat(668265263u);

    const Float4 inv = Float4::splat(1.0f / 16777216.0f);
    const Uint4 mask24 = Uint4::splat(0x00ffffffu);
    const Float4 a = toFloat4(bitcastToInt4(hashU32_4(px0 ^ py0) & mask24)) * inv;
    const Float4 b = toFloat4(bitcastToInt4(hashU32_4(px1 ^ py0) & mask24)) * inv;
    const Float4 c = toFloat4(bitcastToInt4(hashU32_4(px0 ^ py1) & mask24)) * inv;
    const Float4 d = toFloat4(bitcastToInt4(hashU32_4(px1 ^ py1) & mask24)) * inv;

    const Float4 near = lerp4(a, b, ux);
    const Float4 far = lerp4(c, d, ux);
    const Float4 val = lerp4(near, far, uy);
    return select(valid, val, Float4::zero());
}

Float4 fbm2_4(Float4 x, Float4 y, int octaves) noexcept {
    if (octaves <= 0) return Float4::zero();
    Float4 sum = Float4::zero();
    float amp = 0.5f;
    float norm = 0.0f;
    for (int o = 0; o < octaves; ++o) {
        if (amp == 0.0f) break;
        sum = sum + Float4::splat(amp) * valueNoise2_4(x, y);
        norm += amp;
        nextOctave2_4(x, y);
        amp *= 0.5f;
    }
    return norm > 0.0f ? (sum / Float4::splat(norm)) : Float4::zero();
}

// ============================================================================
// Fbm2Table
// ============================================================================

bool Fbm2Table::initialize(float minX, float minY, float maxX, float maxY,
                           int octaves, std::size_t maxCells) {
    cells_.clear();
    octaves_ = 0;
    usedCells_ = 0;
    mask_ = 0;
    if (!std::isfinite(minX) || !std::isfinite(minY) ||
        !std::isfinite(maxX) || !std::isfinite(maxY) ||
        minX > maxX || minY > maxY ||
        octaves < 1 || octaves > kMaxOctaves || maxCells < 4) {
        return false;
    }

    float cornersX[4] = {minX, maxX, minX, maxX};
    float cornersY[4] = {minY, maxY, maxY, minY};

    struct OctaveBox {
        std::int32_t lowX, lowY, highX, highY;
        std::int32_t width;
    };
    std::array<OctaveBox, kMaxOctaves> boxes{};
    std::size_t totalCells = 0;

    for (int o = 0; o < octaves; ++o) {
        float lx = cornersX[0], hx = cornersX[0];
        float ly = cornersY[0], hy = cornersY[0];
        for (int k = 1; k < 4; ++k) {
            lx = std::min(lx, cornersX[k]);
            hx = std::max(hx, cornersX[k]);
            ly = std::min(ly, cornersY[k]);
            hy = std::max(hy, cornersY[k]);
        }
        const std::int32_t lowX = floorSatI32Scalar(lx) - 1;
        const std::int32_t lowY = floorSatI32Scalar(ly) - 1;
        const std::int32_t highX = floorSatI32Scalar(hx) + 1;
        const std::int32_t highY = floorSatI32Scalar(hy) + 1;
        const std::int64_t w64 = static_cast<std::int64_t>(highX) - lowX + 1;
        const std::int64_t h64 = static_cast<std::int64_t>(highY) - lowY + 1;
        if (w64 <= 0 || h64 <= 0 || w64 > 65536 || h64 > 65536) return false;
        const std::size_t count = static_cast<std::size_t>(w64) * static_cast<std::size_t>(h64);
        if (totalCells + count > maxCells) return false;
        boxes[o] = {lowX, lowY, highX, highY, static_cast<std::int32_t>(w64)};
        totalCells += count;
        for (int k = 0; k < 4; ++k) nextOctave2Scalar(cornersX[k], cornersY[k]);
    }

    // Round capacity up to power of two (bounded by maxCells if maxCells is power of two, else next pow2).
    std::size_t cap = 4;
    while (cap < totalCells) cap <<= 1;
    if (cap > maxCells && (maxCells & (maxCells - 1)) == 0) return false;

    cells_.assign(cap, CellData{0.0f, 0.0f, 0.0f, 0.0f});
    std::size_t cursor = 0;
    float weight = 0.5f;
    float norm = 0.0f;

    for (int o = 0; o < octaves; ++o) {
        const OctaveBox& b = boxes[o];
        const std::int32_t originIdx =
            static_cast<std::int32_t>(cursor) - (b.lowY * b.width + b.lowX);
        octaveMeta_[o].origin = kWhole + static_cast<float>(originIdx);
        octaveMeta_[o].width = static_cast<float>(b.width);

        for (std::int32_t iy = b.lowY; iy <= b.highY; ++iy) {
            const std::int32_t jy = static_cast<std::int32_t>(static_cast<std::uint32_t>(iy) + 1u);
            for (std::int32_t ix = b.lowX; ix <= b.highX; ++ix) {
                const std::int32_t jx = static_cast<std::int32_t>(static_cast<std::uint32_t>(ix) + 1u);
                const float h00 = hash2Scalar(ix, iy);
                const float h10 = hash2Scalar(jx, iy);
                const float h01 = hash2Scalar(ix, jy);
                const float h11 = hash2Scalar(jx, jy);
                cells_[cursor++] = CellData{
                    weight * h00,
                    weight * h01,
                    weight * (h10 - h00),
                    weight * (h11 - h01)
                };
            }
        }
        norm += weight;
        weight *= 0.5f;
    }

    octaves_ = octaves;
    usedCells_ = cursor;
    mask_ = cap - 1;
    invNorm_ = norm > 0.0f ? (1.0f / norm) : 0.0f;
    minX_ = minX;
    minY_ = minY;
    maxX_ = maxX;
    maxY_ = maxY;
    return true;
}

Float4 Fbm2Table::noise4(const TableOctave& oct, Float4 x, Float4 y) const noexcept {
    const Float4 cx = floor4(x);
    const Float4 cy = floor4(y);
    const Float4 ux = fade4(x - cx);
    const Float4 uy = fade4(y - cy);
    const Float4 idxF = cy * Float4::splat(oct.width) + cx + Float4::splat(oct.origin);
    std::uint32_t idxBits[4];
    bitcastToUint4(idxF).store(idxBits);

    const CellData& c0 = cells_[static_cast<std::size_t>(idxBits[0]) & mask_];
    const CellData& c1 = cells_[static_cast<std::size_t>(idxBits[1]) & mask_];
    const CellData& c2 = cells_[static_cast<std::size_t>(idxBits[2]) & mask_];
    const CellData& c3 = cells_[static_cast<std::size_t>(idxBits[3]) & mask_];

    const Float4 a = Float4::set(c0.a, c1.a, c2.a, c3.a);
    const Float4 c = Float4::set(c0.c, c1.c, c2.c, c3.c);
    const Float4 ba = Float4::set(c0.ba, c1.ba, c2.ba, c3.ba);
    const Float4 dc = Float4::set(c0.dc, c1.dc, c2.dc, c3.dc);

    const Float4 near = a + ba * ux;
    const Float4 far = c + dc * ux;
    return near + (far - near) * uy;
}

Float4 Fbm2Table::sample4(Float4 x, Float4 y) const noexcept {
    if (cells_.empty()) return Float4::zero();
    const Uint4 valid = finiteMask4(x) & finiteMask4(y);
    Float4 px = x;
    Float4 py = y;
    Float4 sum = noise4(octaveMeta_[0], px, py);
    for (int o = 1; o < octaves_; ++o) {
        nextOctave2_4(px, py);
        sum = sum + noise4(octaveMeta_[o], px, py);
    }
    const float norm = 1.0f - 1.0f / static_cast<float>(1u << octaves_);
    return select(valid, sum / Float4::splat(norm), Float4::zero());
}

Float8 Fbm2Table::sample8(Float8 x, Float8 y) const noexcept {
    return Float8::fromPair(sample4(x.low(), y.low()), sample4(x.high(), y.high()));
}

float Fbm2Table::sampleScalar(float x, float y) const noexcept {
    if (cells_.empty() || !std::isfinite(x) || !std::isfinite(y)) return 0.0f;
    return sample4(Float4::splat(x), Float4::splat(y)).lane(0);
}

std::uint64_t Fbm2Table::stateHash() const noexcept {
    std::uint64_t h = kFnv1a64Offset;
    mphys::hashU32(h, static_cast<std::uint32_t>(octaves_));
    mphys::hashU64(h, static_cast<std::uint64_t>(usedCells_));
    mphys::hashU64(h, static_cast<std::uint64_t>(cells_.size()));
    mphys::hashF32(h, minX_);
    mphys::hashF32(h, minY_);
    mphys::hashF32(h, maxX_);
    mphys::hashF32(h, maxY_);
    for (std::size_t i = 0; i < usedCells_; ++i) {
        mphys::hashF32(h, cells_[i].a);
        mphys::hashF32(h, cells_[i].c);
        mphys::hashF32(h, cells_[i].ba);
        mphys::hashF32(h, cells_[i].dc);
    }
    return h;
}

std::uint64_t hashDetSimdRegression() noexcept {
    std::uint64_t h = kFnv1a64Offset;

    // 1. float -> int32 saturation across edge cases
    const float satInputs[12] = {
        0.0f, -0.0f, 1.75f, -3.9f,
        2147483520.0f, 2147483648.0f, -2147483648.0f, 1.0e20f,
        -1.0e20f, std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()
    };
    for (int i = 0; i < 12; i += 4) {
        const Float4 v = Float4::load(satInputs + i);
        const auto t = truncSatI32(v).toArray();
        const auto f = floorSatI32(v).toArray();
        for (int k = 0; k < 4; ++k) {
            mphys::hashU32(h, static_cast<std::uint32_t>(t[k]));
            mphys::hashU32(h, static_cast<std::uint32_t>(f[k]));
        }
    }

    // 2. sin4 across subnormals, moderate, large (>120), and negative ranges
    const float sinInputs[16] = {
        0.0f, -0.0f, 1.0e-5f, -1.0e-5f,
        0.5f, -1.234567f, 3.14159265f, -17.3f,
        119.99f, 120.0f, -120.5f, 1000.25f,
        -123456.75f, 1.0e9f, -1.0e12f, 2.5e-40f
    };
    for (int i = 0; i < 16; i += 4) {
        const auto s = sin4(Float4::load(sinInputs + i)).toArray();
        for (int k = 0; k < 4; ++k) mphys::hashF32(h, s[k]);
    }

    // 3. Fbm2Table + fbm2_4 over a deterministic box
    Fbm2Table table;
    if (table.initialize(-4.0f, -4.0f, 4.0f, 4.0f, 3, 16384)) {
        mphys::hashU64(h, table.stateHash());
        const float px[8] = {-3.5f, -1.25f, 0.0f, 0.75f, 1.5f, 2.25f, 3.1f, 3.9f};
        const float py[8] = {-3.8f, -2.1f, -0.5f, 0.0f, 0.85f, 1.9f, 2.75f, 3.6f};
        const auto t8 = table.sample8(Float8::load(px), Float8::load(py)).toArray();
        const auto f8 = fbm2_8(Float8::load(px), Float8::load(py), 3).toArray();
        for (int k = 0; k < 8; ++k) {
            mphys::hashF32(h, t8[k]);
            mphys::hashF32(h, f8[k]);
        }
    }
    return h;
}


// ============================================================================
// S15: portable bit-exact transcendentals (symplect3d PR #123, src/math/portable.rs)
// ============================================================================

namespace {

constexpr double kLn2 = 0.69314718055994530942;
constexpr double kLog2E = 1.44269504088896340736;

constexpr std::uint64_t kExp2Table[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};

constexpr double kExp2Terms[3] = {
    0.05550361559341535, 0.2402284522445722, 0.6931471806916203,
};
constexpr double kExpTerms[3] = {
    kExp2Terms[0] / 32768.0, kExp2Terms[1] / 1024.0, kExp2Terms[2] / 32.0,
};

struct Log2Entry { double inverse; double log; };
constexpr Log2Entry kLog2Table[16] = {
    {1.398907162146528, -0.48430022186289673},
    {1.3403141896637998, -0.42257122959194704},
    {1.286432210124115, -0.3633754347673556},
    {1.2367150214269895, -0.30651309567405577},
    {1.1906977166711752, -0.25180720160537634},
    {1.1479821020556429, -0.19910014943794563},
    {1.1082251448272158, -0.14825100623281615},
    {1.0711297413057381, -0.09913323807318392},
    {1.036437278977283, -0.051632812977629436},
    {1.0, 0.0},
    {0.9492859795739057, 0.07508531937943004},
    {0.8951049428609004, 0.15987125980713107},
    {0.8476821620351103, 0.2384046664317681},
    {0.8050314851692001, 0.31288288605863257},
    {0.7664671008843108, 0.38370422656453185},
    {0.731428603316328, 0.451211048935815},
};

inline double bitsToDouble(std::uint64_t b) noexcept {
    double v = 0.0;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

inline float canonicalNaN() noexcept { return std::numeric_limits<float>::quiet_NaN(); }

// 2^(k/32) times a power near 1 given by 1 + c r + b r^2 + a r^3.
inline double exp2Split(std::uint64_t k, double r, const double (&t)[3]) noexcept {
    const double scale = bitsToDouble(kExp2Table[k % 32u] + (k << 47));
    return ((t[0] * r + t[1]) * (r * r) + (t[2] * r + 1.0)) * scale;
}

inline double expModerate(float v) noexcept {
    const double z = 32.0 * kLog2E * static_cast<double>(v);
    const double k = z + kRound;
    return exp2Split(doubleToBits(k), z - (k - kRound), kExpTerms);
}

inline double log2OfBits(std::uint32_t bits) noexcept {
    const std::uint32_t offset = bits - 0x3f330000u;
    const Log2Entry& e = kLog2Table[(offset >> 19) & 15u];
    const std::uint32_t exponent = offset & 0xff800000u;
    const double r = static_cast<double>(bitsToFloat(bits - exponent)) * e.inverse - 1.0;
    const double r2 = r * r;
    const double high = 0.288457581109214 * r + -0.36092606229713164;
    const double mid = 0.480898481472577 * r + -0.7213474675006291;
    const double whole = static_cast<double>(static_cast<std::int32_t>(exponent) >> 23);
    const double low = 1.4426950408774342 * r + (e.log + whole);
    return high * (r2 * r2) + (mid * r2 + low);
}

inline std::uint32_t normalizedSubnormal(float x) noexcept {
    return floatToBits(x * 8388608.0f) - (23u << 23);
}

inline float exp2ToF32(double x) noexcept {
    if (x >= 128.0) return std::numeric_limits<float>::infinity();
    if (x <= -150.0) return 0.0f;
    const double k = x + kRound / 32.0;
    return static_cast<float>(exp2Split(doubleToBits(k), x - (k - kRound / 32.0), kExp2Terms));
}

// Reduced quadrant (low bits) and the reduced argument, for |x| < 120.
struct Reduced {
    std::uint32_t quadrant;
    double r;
};

inline Reduced reduceModerate(float v) noexcept {
    const double x = static_cast<double>(v);
    const double shifted = x * kTwoOverPi + kRound;
    Reduced out;
    out.quadrant = static_cast<std::uint32_t>(doubleToBits(shifted));
    out.r = x - (shifted - kRound) * kHalfPi;
    return out;
}

inline float evalSine(std::uint32_t quadrant, double r) noexcept {
    const double r2 = r * r;
    const double r3 = r * r2;
    const double r4 = r2 * r2;
    const double s = (r + r3 * kSinPoly[0]) + (r3 * r2) * (kSinPoly[1] + r2 * kSinPoly[2]);
    const double c = ((1.0 + r2 * kCosPoly[0]) + r4 * kCosPoly[1]) +
                     (r4 * r2) * (kCosPoly[2] + r2 * kCosPoly[3]);
    const float value = static_cast<float>((quadrant & 1u) ? c : s);
    std::uint32_t bits = floatToBits(value);
    bits ^= (quadrant & 2u) << 30;
    return bitsToFloat(bits);
}

} // namespace

MPHYS_NOINLINE float reduceLargeQuarter(float v, std::uint32_t quarterTurns) noexcept {
    static constexpr std::uint32_t kTwoOverPiBits[24] = {
        0xa2u,       0xa2f9u,     0xa2f983u,   0xa2f9836eu, 0xf9836e4eu, 0x836e4e44u,
        0x6e4e4415u, 0x4e441529u, 0x441529fcu, 0x1529fc27u, 0x29fc2757u, 0xfc2757d1u,
        0x2757d1f5u, 0x57d1f534u, 0xd1f534ddu, 0xf534ddc0u, 0x34ddc0dbu, 0xddc0db62u,
        0xc0db6295u, 0xdb629599u, 0x6295993cu, 0x95993c43u, 0x993c4390u, 0x3c439041u,
    };
    const std::uint32_t bits = floatToBits(v);
    const std::uint32_t* words = &kTwoOverPiBits[(bits >> 26) & 15u];
    const std::uint32_t mantissa = ((bits & 0x00ffffffu) | 0x00800000u) << ((bits >> 23) & 7u);
    auto product = [mantissa](std::uint32_t word) noexcept -> std::uint64_t {
        return static_cast<std::uint64_t>(mantissa) * static_cast<std::uint64_t>(word);
    };
    const std::uint64_t turns =
        ((product(words[8]) >> 32) | (product(words[0]) << 32)) + product(words[4]);
    const std::uint64_t whole = (turns + (std::uint64_t{1} << 61)) >> 62;
    double x = static_cast<double>(static_cast<std::int64_t>(turns - (whole << 62))) *
               (kHalfPi / 4611686018427387904.0);
    std::uint32_t quadrant = static_cast<std::uint32_t>(whole);
    if (v < 0.0f) {
        quadrant = 0u - quadrant;
        x = -x;
    }
    return evalSine(quadrant + quarterTurns, x);
}

float cosScalar(float v) noexcept {
    const float mag = std::fabs(v);
    if (mag < 120.0f) {
        const Reduced q = reduceModerate(v);
        return evalSine(q.quadrant + 1u, q.r);
    }
    if (!std::isfinite(v)) return canonicalNaN();
    return reduceLargeQuarter(v, 1u);
}

void sinCosScalar(float v, float& s, float& c) noexcept {
    s = sinScalar(v);
    c = cosScalar(v);
}

MPHYS_NOINLINE float expSpecial(float v) noexcept {
    if (std::isnan(v)) return canonicalNaN();
    return v > 0.0f ? std::numeric_limits<float>::infinity() : 0.0f;
}

float expScalar(float v) noexcept {
    if (std::fabs(v) < 150.0f) return static_cast<float>(expModerate(v));
    return expSpecial(v);
}

MPHYS_NOINLINE float lnSpecial(float x) noexcept {
    if (x == 0.0f) return -std::numeric_limits<float>::infinity();
    if (std::isnan(x) || x < 0.0f) return canonicalNaN();
    if (x == std::numeric_limits<float>::infinity()) return x;
    return static_cast<float>(log2OfBits(normalizedSubnormal(x)) * kLn2);
}

float lnScalar(float x) noexcept {
    if (x >= std::numeric_limits<float>::min() && x < std::numeric_limits<float>::infinity()) {
        return static_cast<float>(log2OfBits(floatToBits(x)) * kLn2);
    }
    return lnSpecial(x);
}

MPHYS_NOINLINE float powfSpecial(float x, float y) noexcept {
    if (y == 0.0f || x == 1.0f) return 1.0f;
    if (std::isnan(x) || std::isnan(y)) return canonicalNaN();
    const float magnitude = std::fabs(x);
    if (std::isinf(y)) {
        if (magnitude == 1.0f) return 1.0f;
        return ((magnitude > 1.0f) == (y > 0.0f)) ? std::numeric_limits<float>::infinity() : 0.0f;
    }
    const bool even = std::fabs(y) >= 16777216.0f;
    const bool odd = !even && (static_cast<std::int32_t>(y) & 1) == 1;
    const bool whole = even || static_cast<float>(static_cast<std::int32_t>(y)) == y;
    float result;
    if (magnitude == 0.0f || std::isinf(magnitude)) {
        result = ((magnitude == 0.0f) == (y > 0.0f)) ? 0.0f : std::numeric_limits<float>::infinity();
    } else if (x < 0.0f && !whole) {
        return canonicalNaN();
    } else if (magnitude < std::numeric_limits<float>::min()) {
        result = exp2ToF32(static_cast<double>(y) * log2OfBits(normalizedSubnormal(magnitude)));
    } else {
        result = exp2ToF32(static_cast<double>(y) * log2OfBits(floatToBits(magnitude)));
    }
    if (std::signbit(x) && whole && odd) return -result;
    return result;
}

float powfScalar(float x, float y) noexcept {
    if (x >= std::numeric_limits<float>::min() && x < std::numeric_limits<float>::infinity() &&
        std::isfinite(y)) {
        return exp2ToF32(static_cast<double>(y) * log2OfBits(floatToBits(x)));
    }
    return powfSpecial(x, y);
}

namespace {

inline bool allSmallAngles(Float4 v) noexcept {
    return all(cmplt(abs4(v), Float4::splat(120.0f)));
}

MPHYS_NOINLINE Float4 cos4SlowPath(Float4 v) noexcept {
    float x[4], out[4];
    v.store(x);
    for (int i = 0; i < 4; ++i) out[i] = cosScalar(x[i]);
    return Float4::load(out);
}

MPHYS_NOINLINE SinCos4 sinCos4SlowPath(Float4 v) noexcept {
    float x[4], s[4], c[4];
    v.store(x);
    for (int i = 0; i < 4; ++i) sinCosScalar(x[i], s[i], c[i]);
    SinCos4 out;
    out.sin = Float4::load(s);
    out.cos = Float4::load(c);
    return out;
}

MPHYS_NOINLINE Float4 exp4SlowPath(Float4 v) noexcept {
    float x[4], out[4];
    v.store(x);
    for (int i = 0; i < 4; ++i) out[i] = expScalar(x[i]);
    return Float4::load(out);
}

MPHYS_NOINLINE Float4 ln4SlowPath(Float4 v) noexcept {
    float x[4], out[4];
    v.store(x);
    for (int i = 0; i < 4; ++i) out[i] = lnScalar(x[i]);
    return Float4::load(out);
}

MPHYS_NOINLINE Float4 powf4SlowPath(Float4 x, Float4 y) noexcept {
    float a[4], b[4], out[4];
    x.store(a);
    y.store(b);
    for (int i = 0; i < 4; ++i) out[i] = powfScalar(a[i], b[i]);
    return Float4::load(out);
}

// Fast paths evaluate each lane with the scalar double kernel. The arithmetic is
// identical operation by operation, so every lane keeps the scalar bits, and the
// compiler may still schedule the independent lanes.
inline Float4 cosModerate4(Float4 v) noexcept {
    float x[4], out[4];
    v.store(x);
    for (int i = 0; i < 4; ++i) {
        const Reduced q = reduceModerate(x[i]);
        out[i] = evalSine(q.quadrant + 1u, q.r);
    }
    return Float4::load(out);
}

} // namespace

Float4 cos4(Float4 v) noexcept {
    if (!allSmallAngles(v)) return cos4SlowPath(v);
    return cosModerate4(v);
}

SinCos4 sinCos4(Float4 v) noexcept {
    if (!allSmallAngles(v)) return sinCos4SlowPath(v);
    SinCos4 out;
    out.sin = sin4(v);
    out.cos = cosModerate4(v);
    return out;
}

Float4 exp4(Float4 v) noexcept {
    if (!all(cmplt(abs4(v), Float4::splat(150.0f)))) return exp4SlowPath(v);
    float x[4], out[4];
    v.store(x);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<float>(expModerate(x[i]));
    return Float4::load(out);
}

Float4 ln4(Float4 v) noexcept {
    const Uint4 ok = cmpge(v, Float4::splat(std::numeric_limits<float>::min())) &
                     cmplt(v, Float4::splat(std::numeric_limits<float>::infinity()));
    if (!all(ok)) return ln4SlowPath(v);
    float x[4], out[4];
    v.store(x);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<float>(log2OfBits(floatToBits(x[i])) * kLn2);
    return Float4::load(out);
}

Float4 powf4(Float4 x, Float4 y) noexcept {
    const float kMin = std::numeric_limits<float>::min();
    const float kInf = std::numeric_limits<float>::infinity();
    const Uint4 okBase = cmpge(x, Float4::splat(kMin)) & cmplt(x, Float4::splat(kInf));
    const Uint4 okExp = finiteMask4(y);
    if (!all(okBase & okExp)) return powf4SlowPath(x, y);
    float a[4], b[4], out[4];
    double p[4];
    x.store(a);
    y.store(b);
    bool inside = true;
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<double>(b[i]) * log2OfBits(floatToBits(a[i]));
        if (!(p[i] < 128.0 && p[i] > -150.0)) inside = false;
    }
    if (!inside) return powf4SlowPath(x, y);
    for (int i = 0; i < 4; ++i) out[i] = exp2ToF32(p[i]);
    return Float4::load(out);
}

} // namespace det
} // namespace mphys
