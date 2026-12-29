#pragma once

// Cross-architecture bit-exact 4-lane and 8-lane SIMD primitives for x86 (SSE2/AVX2)
// and ARM64 (NEON), with scalar fallback.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #104 & PR #112
// (commit 0498661), benchmarks/languages/cpp/lanes.cpp and src/math.rs.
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

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if !defined(MPHYS_DET_SIMD_FORCE_SCALAR)
#  if defined(__aarch64__) || defined(_M_ARM64)
#    define MPHYS_DET_SIMD_NEON 1
#    include <arm_neon.h>
#  elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#    define MPHYS_DET_SIMD_SSE2 1
#    include <emmintrin.h>
#    if defined(__SSE4_1__)
#      include <smmintrin.h>
#    endif
#    if defined(__AVX2__)
#      define MPHYS_DET_SIMD_AVX2 1
#      include <immintrin.h>
#    endif
#  else
#    define MPHYS_DET_SIMD_SCALAR 1
#  endif
#else
#  define MPHYS_DET_SIMD_SCALAR 1
#endif

// Explicitly avoid __attribute__((cold)) which causes Clang to degrade hot/split
// codegen to -Os. Use MPHYS_NOINLINE on cold slow paths for register-pressure relief.
#if defined(_MSC_VER)
#  define MPHYS_NOINLINE __declspec(noinline)
#  define MPHYS_ALWAYS_INLINE __forceinline
#else
#  define MPHYS_NOINLINE __attribute__((noinline))
#  define MPHYS_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

namespace mphys {
namespace det {

inline const char* backendName() noexcept {
#if defined(MPHYS_DET_SIMD_NEON)
    return "arm64-neon";
#elif defined(MPHYS_DET_SIMD_AVX2)
    return "x86-avx2";
#elif defined(MPHYS_DET_SIMD_SSE2) && defined(__SSE4_1__)
    return "x86-sse4.1";
#elif defined(MPHYS_DET_SIMD_SSE2)
    return "x86-sse2";
#else
    return "scalar";
#endif
}

inline std::uint32_t floatToBits(float v) noexcept {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline float bitsToFloat(std::uint32_t b) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

inline std::uint64_t doubleToBits(double v) noexcept {
    std::uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// ============================================================================
// Scalar bit-exact reference primitives
// ============================================================================

// Unified x86/ARM64 float -> int32 saturating truncation:
//   NaN        -> 0
//   v >= 2^31  -> INT32_MAX (2147483647)
//   v <= -2^31 -> INT32_MIN (-2147483648)
inline std::int32_t truncSatI32Scalar(float v) noexcept {
    if (!(v == v)) return 0;
    if (v >= 2147483648.0f) return std::numeric_limits<std::int32_t>::max();
    if (v <= -2147483648.0f) return std::numeric_limits<std::int32_t>::min();
    return static_cast<std::int32_t>(v);
}

inline std::int32_t floorSatI32Scalar(float v) noexcept {
    return truncSatI32Scalar(std::floor(v));
}

// Cold slow path for |v| >= 120 or non-finite values (exact Payne-Hanek 2/pi reduction).
// Marked MPHYS_NOINLINE (never cold) to relieve register pressure on the hot path.
MPHYS_NOINLINE float sinLarge(float v) noexcept;

// Bit-exact portable sin(float), identical across x86, ARM64, scalar, 4-lane, and 8-lane.
float sinScalar(float v) noexcept;

// Deterministic PCG-style 32-bit lattice hash and 2D value noise / fBm.
inline std::uint32_t hashU32(std::uint32_t x) noexcept {
    x = x * 747796405u + 2891336453u;
    const std::uint32_t word = ((x >> ((x >> 28) + 4u)) ^ x) * 277803737u;
    return (word >> 22) ^ word;
}

inline float hash2Scalar(std::int32_t ix, std::int32_t iy) noexcept {
    const std::uint32_t h = hashU32(
        static_cast<std::uint32_t>(ix) * 374761393u ^
        static_cast<std::uint32_t>(iy) * 668265263u);
    return static_cast<float>(static_cast<std::int32_t>(h & 0x00ffffffu)) * (1.0f / 16777216.0f);
}

float valueNoise2Scalar(float x, float y) noexcept;
float fbm2Scalar(float x, float y, int octaves) noexcept;

// ============================================================================
// 4-lane SIMD types: Float4, Int4, Uint4
// ============================================================================

struct Uint4;
struct Int4;

struct Float4 {
#if defined(MPHYS_DET_SIMD_NEON)
    float32x4_t raw;
#elif defined(MPHYS_DET_SIMD_SSE2)
    __m128 raw;
#else
    alignas(16) float v[4];
#endif

    MPHYS_ALWAYS_INLINE static Float4 splat(float s) noexcept {
        Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
        r.raw = vdupq_n_f32(s);
#elif defined(MPHYS_DET_SIMD_SSE2)
        r.raw = _mm_set1_ps(s);
#else
        r.v[0] = s; r.v[1] = s; r.v[2] = s; r.v[3] = s;
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Float4 zero() noexcept { return splat(0.0f); }

    MPHYS_ALWAYS_INLINE static Float4 set(float a, float b, float c, float d) noexcept {
        Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
        const float tmp[4] = {a, b, c, d};
        r.raw = vld1q_f32(tmp);
#elif defined(MPHYS_DET_SIMD_SSE2)
        r.raw = _mm_set_ps(d, c, b, a);
#else
        r.v[0] = a; r.v[1] = b; r.v[2] = c; r.v[3] = d;
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Float4 load(const float* ptr) noexcept {
        Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
        r.raw = vld1q_f32(ptr);
#elif defined(MPHYS_DET_SIMD_SSE2)
        r.raw = _mm_loadu_ps(ptr);
#else
        std::memcpy(r.v, ptr, 4 * sizeof(float));
#endif
        return r;
    }

    // Safe tail-lane padding: repeats the last valid element ptr[count - 1].
    MPHYS_ALWAYS_INLINE static Float4 loadPadded(const float* ptr, std::size_t count) noexcept {
        if (count >= 4) return load(ptr);
        if (count == 0) return zero();
        const float last = ptr[count - 1];
        const float tmp[4] = {
            ptr[0],
            count > 1 ? ptr[1] : last,
            count > 2 ? ptr[2] : last,
            last
        };
        return load(tmp);
    }

    MPHYS_ALWAYS_INLINE void store(float* ptr) const noexcept {
#if defined(MPHYS_DET_SIMD_NEON)
        vst1q_f32(ptr, raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
        _mm_storeu_ps(ptr, raw);
#else
        std::memcpy(ptr, v, 4 * sizeof(float));
#endif
    }

    MPHYS_ALWAYS_INLINE void storeMasked(float* ptr, std::size_t count) const noexcept {
        if (count >= 4) {
            store(ptr);
            return;
        }
        float tmp[4];
        store(tmp);
        for (std::size_t i = 0; i < count; ++i) ptr[i] = tmp[i];
    }

    MPHYS_ALWAYS_INLINE std::array<float, 4> toArray() const noexcept {
        std::array<float, 4> out{};
        store(out.data());
        return out;
    }

    MPHYS_ALWAYS_INLINE float lane(int idx) const noexcept {
        float tmp[4];
        store(tmp);
        return tmp[idx];
    }
};

struct Int4 {
#if defined(MPHYS_DET_SIMD_NEON)
    int32x4_t raw;
#elif defined(MPHYS_DET_SIMD_SSE2)
    __m128i raw;
#else
    alignas(16) std::int32_t v[4];
#endif

    MPHYS_ALWAYS_INLINE static Int4 splat(std::int32_t s) noexcept {
        Int4 r;
#if defined(MPHYS_DET_SIMD_NEON)
        r.raw = vdupq_n_s32(s);
#elif defined(MPHYS_DET_SIMD_SSE2)
        r.raw = _mm_set1_epi32(s);
#else
        r.v[0] = s; r.v[1] = s; r.v[2] = s; r.v[3] = s;
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Int4 set(std::int32_t a, std::int32_t b, std::int32_t c, std::int32_t d) noexcept {
        Int4 r;
#if defined(MPHYS_DET_SIMD_NEON)
        const std::int32_t tmp[4] = {a, b, c, d};
        r.raw = vld1q_s32(tmp);
#elif defined(MPHYS_DET_SIMD_SSE2)
        r.raw = _mm_set_epi32(d, c, b, a);
#else
        r.v[0] = a; r.v[1] = b; r.v[2] = c; r.v[3] = d;
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Int4 load(const std::int32_t* ptr) noexcept {
        Int4 r;
#if defined(MPHYS_DET_SIMD_NEON)
        r.raw = vld1q_s32(ptr);
#elif defined(MPHYS_DET_SIMD_SSE2)
        r.raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
#else
        std::memcpy(r.v, ptr, 4 * sizeof(std::int32_t));
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE void store(std::int32_t* ptr) const noexcept {
#if defined(MPHYS_DET_SIMD_NEON)
        vst1q_s32(ptr, raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ptr), raw);
#else
        std::memcpy(ptr, v, 4 * sizeof(std::int32_t));
#endif
    }

    MPHYS_ALWAYS_INLINE std::array<std::int32_t, 4> toArray() const noexcept {
        std::array<std::int32_t, 4> out{};
        store(out.data());
        return out;
    }
};

struct Uint4 {
#if defined(MPHYS_DET_SIMD_NEON)
    uint32x4_t raw;
#elif defined(MPHYS_DET_SIMD_SSE2)
    __m128i raw;
#else
    alignas(16) std::uint32_t v[4];
#endif

    MPHYS_ALWAYS_INLINE static Uint4 splat(std::uint32_t s) noexcept {
        Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
        r.raw = vdupq_n_u32(s);
#elif defined(MPHYS_DET_SIMD_SSE2)
        r.raw = _mm_set1_epi32(static_cast<int>(s));
#else
        r.v[0] = s; r.v[1] = s; r.v[2] = s; r.v[3] = s;
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Uint4 set(std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) noexcept {
        Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
        const std::uint32_t tmp[4] = {a, b, c, d};
        r.raw = vld1q_u32(tmp);
#elif defined(MPHYS_DET_SIMD_SSE2)
        r.raw = _mm_set_epi32(static_cast<int>(d), static_cast<int>(c),
                              static_cast<int>(b), static_cast<int>(a));
#else
        r.v[0] = a; r.v[1] = b; r.v[2] = c; r.v[3] = d;
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Uint4 load(const std::uint32_t* ptr) noexcept {
        Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
        r.raw = vld1q_u32(ptr);
#elif defined(MPHYS_DET_SIMD_SSE2)
        r.raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
#else
        std::memcpy(r.v, ptr, 4 * sizeof(std::uint32_t));
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE void store(std::uint32_t* ptr) const noexcept {
#if defined(MPHYS_DET_SIMD_NEON)
        vst1q_u32(ptr, raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ptr), raw);
#else
        std::memcpy(ptr, v, 4 * sizeof(std::uint32_t));
#endif
    }

    MPHYS_ALWAYS_INLINE std::array<std::uint32_t, 4> toArray() const noexcept {
        std::array<std::uint32_t, 4> out{};
        store(out.data());
        return out;
    }
};

// Bit-casts between 4-lane types
MPHYS_ALWAYS_INLINE Uint4 bitcastToUint4(Float4 a) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vreinterpretq_u32_f32(a.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_castps_si128(a.raw);
#else
    std::memcpy(r.v, a.v, sizeof(r.v));
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Float4 bitcastToFloat4(Uint4 a) noexcept {
    Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vreinterpretq_f32_u32(a.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_castsi128_ps(a.raw);
#else
    std::memcpy(r.v, a.v, sizeof(r.v));
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 bitcastToUint4(Int4 a) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vreinterpretq_u32_s32(a.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = a.raw;
#else
    std::memcpy(r.v, a.v, sizeof(r.v));
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Int4 bitcastToInt4(Uint4 a) noexcept {
    Int4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vreinterpretq_s32_u32(a.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = a.raw;
#else
    std::memcpy(r.v, a.v, sizeof(r.v));
#endif
    return r;
}

// 4-lane arithmetic operators
MPHYS_ALWAYS_INLINE Float4 operator+(Float4 a, Float4 b) noexcept {
    Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vaddq_f32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_add_ps(a.raw, b.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] + b.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Float4 operator-(Float4 a, Float4 b) noexcept {
    Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vsubq_f32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_sub_ps(a.raw, b.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] - b.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Float4 operator*(Float4 a, Float4 b) noexcept {
    Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vmulq_f32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_mul_ps(a.raw, b.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] * b.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Float4 operator/(Float4 a, Float4 b) noexcept {
    Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vdivq_f32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_div_ps(a.raw, b.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] / b.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Float4 operator-(Float4 a) noexcept {
    return bitcastToFloat4(Uint4{
#if defined(MPHYS_DET_SIMD_NEON)
        veorq_u32(vreinterpretq_u32_f32(a.raw), vdupq_n_u32(0x80000000u))
#elif defined(MPHYS_DET_SIMD_SSE2)
        _mm_xor_si128(_mm_castps_si128(a.raw), _mm_set1_epi32(static_cast<int>(0x80000000u)))
#else
        { floatToBits(a.v[0]) ^ 0x80000000u, floatToBits(a.v[1]) ^ 0x80000000u,
          floatToBits(a.v[2]) ^ 0x80000000u, floatToBits(a.v[3]) ^ 0x80000000u }
#endif
    });
}

MPHYS_ALWAYS_INLINE Uint4 operator&(Uint4 a, Uint4 b) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vandq_u32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_and_si128(a.raw, b.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] & b.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 operator|(Uint4 a, Uint4 b) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vorrq_u32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_or_si128(a.raw, b.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] | b.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 operator^(Uint4 a, Uint4 b) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = veorq_u32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_xor_si128(a.raw, b.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] ^ b.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 operator~(Uint4 a) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vmvnq_u32(a.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_xor_si128(a.raw, _mm_set1_epi32(-1));
#else
    for (int i = 0; i < 4; ++i) r.v[i] = ~a.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 operator+(Uint4 a, Uint4 b) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vaddq_u32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_add_epi32(a.raw, b.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] + b.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 operator*(Uint4 a, Uint4 b) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vmulq_u32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2) && defined(__SSE4_1__)
    r.raw = _mm_mullo_epi32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    // SSE2 32x32->32 multiply
    const __m128i lo = _mm_mul_epu32(a.raw, b.raw);
    const __m128i hi = _mm_mul_epu32(_mm_srli_si128(a.raw, 4), _mm_srli_si128(b.raw, 4));
    r.raw = _mm_unpacklo_epi32(_mm_shuffle_epi32(lo, _MM_SHUFFLE(0, 0, 2, 0)),
                               _mm_shuffle_epi32(hi, _MM_SHUFFLE(0, 0, 2, 0)));
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] * b.v[i];
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 shrConst4(Uint4 a, int shift) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vshlq_u32(a.raw, vdupq_n_s32(-shift));
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_srli_epi32(a.raw, shift);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] >> shift;
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 shrVar4(Uint4 a, Uint4 shifts) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vshlq_u32(a.raw, vnegq_s32(vreinterpretq_s32_u32(shifts.raw)));
#elif defined(MPHYS_DET_SIMD_AVX2)
    r.raw = _mm_srlv_epi32(a.raw, shifts.raw);
#else
    std::uint32_t av[4], sv[4], rv[4];
    a.store(av);
    shifts.store(sv);
    for (int i = 0; i < 4; ++i) rv[i] = av[i] >> sv[i];
    r = Uint4::load(rv);
#endif
    return r;
}

// 4-lane comparisons (all-1s for true, 0 for false)
MPHYS_ALWAYS_INLINE Uint4 cmplt(Float4 a, Float4 b) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vcltq_f32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_castps_si128(_mm_cmplt_ps(a.raw, b.raw));
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] < b.v[i] ? 0xffffffffu : 0u;
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 cmple(Float4 a, Float4 b) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vcleq_f32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_castps_si128(_mm_cmple_ps(a.raw, b.raw));
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] <= b.v[i] ? 0xffffffffu : 0u;
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 cmpgt(Float4 a, Float4 b) noexcept { return cmplt(b, a); }
MPHYS_ALWAYS_INLINE Uint4 cmpge(Float4 a, Float4 b) noexcept { return cmple(b, a); }

MPHYS_ALWAYS_INLINE Uint4 cmpeq(Float4 a, Float4 b) noexcept {
    Uint4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vceqq_f32(a.raw, b.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_castps_si128(_mm_cmpeq_ps(a.raw, b.raw));
#else
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] == b.v[i] ? 0xffffffffu : 0u;
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Uint4 select(Uint4 mask, Uint4 yes, Uint4 no) noexcept {
#if defined(MPHYS_DET_SIMD_NEON)
    Uint4 r;
    r.raw = vbslq_u32(mask.raw, yes.raw, no.raw);
    return r;
#else
    return (mask & yes) | (~mask & no);
#endif
}

MPHYS_ALWAYS_INLINE Float4 select(Uint4 mask, Float4 yes, Float4 no) noexcept {
#if defined(MPHYS_DET_SIMD_NEON)
    Float4 r;
    r.raw = vbslq_f32(mask.raw, yes.raw, no.raw);
    return r;
#else
    return bitcastToFloat4(select(mask, bitcastToUint4(yes), bitcastToUint4(no)));
#endif
}

MPHYS_ALWAYS_INLINE Int4 select(Uint4 mask, Int4 yes, Int4 no) noexcept {
    return bitcastToInt4(select(mask, bitcastToUint4(yes), bitcastToUint4(no)));
}

MPHYS_ALWAYS_INLINE std::uint32_t movemask(Uint4 mask) noexcept {
#if defined(MPHYS_DET_SIMD_SSE2)
    return static_cast<std::uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(mask.raw)));
#elif defined(MPHYS_DET_SIMD_NEON)
    const uint32x4_t bits = vshrq_n_u32(mask.raw, 31);
    const uint32_t weights[4] = {1u, 2u, 4u, 8u};
    return vaddvq_u32(vmulq_u32(bits, vld1q_u32(weights)));
#else
    return ((mask.v[0] >> 31) & 1u) |
           (((mask.v[1] >> 31) & 1u) << 1) |
           (((mask.v[2] >> 31) & 1u) << 2) |
           (((mask.v[3] >> 31) & 1u) << 3);
#endif
}

MPHYS_ALWAYS_INLINE bool any(Uint4 mask) noexcept {
#if defined(MPHYS_DET_SIMD_NEON)
    return vmaxvq_u32(mask.raw) != 0u;
#else
    return movemask(mask) != 0u;
#endif
}

MPHYS_ALWAYS_INLINE bool all(Uint4 mask) noexcept {
#if defined(MPHYS_DET_SIMD_NEON)
    return vminvq_u32(mask.raw) != 0u;
#else
    return movemask(mask) == 0xfu;
#endif
}

// 4-lane math (bit-exact across x86/ARM64/scalar, including NaN behavior in min/max)
MPHYS_ALWAYS_INLINE Float4 abs4(Float4 a) noexcept {
    return bitcastToFloat4(bitcastToUint4(a) & Uint4::splat(0x7fffffffu));
}

MPHYS_ALWAYS_INLINE Float4 sqrt4(Float4 a) noexcept {
    Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vsqrtq_f32(a.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_sqrt_ps(a.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = std::sqrt(a.v[i]);
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Float4 min4(Float4 a, Float4 b) noexcept {
    return select(cmplt(a, b), a, b);
}

MPHYS_ALWAYS_INLINE Float4 max4(Float4 a, Float4 b) noexcept {
    return select(cmplt(b, a), a, b);
}

MPHYS_ALWAYS_INLINE Float4 clamp4(Float4 v, Float4 lo, Float4 hi) noexcept {
    return min4(max4(v, lo), hi);
}

MPHYS_ALWAYS_INLINE Uint4 finiteMask4(Float4 a) noexcept {
    return cmplt(abs4(a), Float4::splat(std::numeric_limits<float>::infinity()));
}

MPHYS_ALWAYS_INLINE Float4 floor4(Float4 a) noexcept {
#if defined(MPHYS_DET_SIMD_NEON)
    Float4 r;
    r.raw = vrndmq_f32(a.raw);
    return r;
#elif defined(MPHYS_DET_SIMD_SSE2) && defined(__SSE4_1__)
    Float4 r;
    r.raw = _mm_floor_ps(a.raw);
    return r;
#elif defined(MPHYS_DET_SIMD_SSE2)
    // Exact IEEE-754 floor on SSE2 without SSE4.1:
    // For |a| < 2^23 and a != 0, trunc(a) - (trunc(a) > a ? 1 : 0); else a (preserves -0, Inf, NaN, integers).
    const __m128 absA = _mm_and_ps(a.raw, _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff)));
    const __m128 small = _mm_and_ps(_mm_cmplt_ps(absA, _mm_set1_ps(8388608.0f)),
                                    _mm_cmpneq_ps(a.raw, _mm_setzero_ps()));
    const __m128 truncF = _mm_cvtepi32_ps(_mm_cvttps_epi32(a.raw));
    const __m128 subOne = _mm_and_ps(_mm_cmpgt_ps(truncF, a.raw), _mm_set1_ps(1.0f));
    const __m128 fl = _mm_sub_ps(truncF, subOne);
    Float4 r;
    r.raw = _mm_or_ps(_mm_and_ps(small, fl), _mm_andnot_ps(small, a.raw));
    return r;
#else
    Float4 r;
    for (int i = 0; i < 4; ++i) r.v[i] = std::floor(a.v[i]);
    return r;
#endif
}

// Unified x86/ARM64 float -> int32 saturating truncation (4-lane).
MPHYS_ALWAYS_INLINE Int4 truncSatI32(Float4 a) noexcept {
    Int4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    // ARM64 FCVTZS already saturates: NaN -> 0, >= 2^31 -> INT32_MAX, <= -2^31 -> INT32_MIN.
    r.raw = vcvtq_s32_f32(a.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    const __m128i ints = _mm_cvttps_epi32(a.raw);
    const Uint4 isGeMax = cmpge(a, Float4::splat(2147483648.0f));
    const Uint4 isNan{ _mm_castps_si128(_mm_cmpunord_ps(a.raw, a.raw)) };
    Int4 sat = select(isGeMax, Int4::splat(std::numeric_limits<std::int32_t>::max()), Int4{ints});
    r = select(isNan, Int4::splat(0), sat);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = truncSatI32Scalar(a.v[i]);
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Int4 floorSatI32(Float4 a) noexcept {
    return truncSatI32(floor4(a));
}

MPHYS_ALWAYS_INLINE Float4 toFloat4(Int4 a) noexcept {
    Float4 r;
#if defined(MPHYS_DET_SIMD_NEON)
    r.raw = vcvtq_f32_s32(a.raw);
#elif defined(MPHYS_DET_SIMD_SSE2)
    r.raw = _mm_cvtepi32_ps(a.raw);
#else
    for (int i = 0; i < 4; ++i) r.v[i] = static_cast<float>(a.v[i]);
#endif
    return r;
}

MPHYS_ALWAYS_INLINE Float4 fade4(Float4 f) noexcept {
    return f * f * (Float4::splat(3.0f) - Float4::splat(2.0f) * f);
}

MPHYS_ALWAYS_INLINE Float4 lerp4(Float4 a, Float4 b, Float4 u) noexcept {
    return a + (b - a) * u;
}

// Safe tail-lane padding helpers (free functions matching requirement names).
MPHYS_ALWAYS_INLINE Float4 loadPadded4(const float* ptr, std::size_t count) noexcept {
    return Float4::loadPadded(ptr, count);
}

MPHYS_ALWAYS_INLINE void storeMasked4(float* ptr, std::size_t count, Float4 v) noexcept {
    v.storeMasked(ptr, count);
}

// Bit-exact 4-lane sin, hash, value noise, and fBm (implemented with -ffp-contract=off).
Float4 sin4(Float4 v) noexcept;
Uint4 hashU32_4(Uint4 x) noexcept;
Float4 valueNoise2_4(Float4 x, Float4 y) noexcept;
Float4 fbm2_4(Float4 x, Float4 y, int octaves) noexcept;

// ============================================================================
// 8-lane SIMD types: Float8, Int8, Uint8
// Uses AVX2 __m256/__m256i when available on x86, or paired 4-lane NEON/SSE2
// registers otherwise (bit-exact with Float4 and scalar).
// ============================================================================

struct Float8 {
#if defined(MPHYS_DET_SIMD_AVX2)
    __m256 raw;
#else
    Float4 lo;
    Float4 hi;
#endif

    MPHYS_ALWAYS_INLINE static Float8 splat(float s) noexcept {
        Float8 r;
#if defined(MPHYS_DET_SIMD_AVX2)
        r.raw = _mm256_set1_ps(s);
#else
        r.lo = Float4::splat(s);
        r.hi = Float4::splat(s);
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Float8 zero() noexcept { return splat(0.0f); }

    MPHYS_ALWAYS_INLINE static Float8 fromPair(Float4 a, Float4 b) noexcept {
        Float8 r;
#if defined(MPHYS_DET_SIMD_AVX2)
        r.raw = _mm256_insertf128_ps(_mm256_castps128_ps256(a.raw), b.raw, 1);
#else
        r.lo = a;
        r.hi = b;
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE Float4 low() const noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
        return Float4{_mm256_castps256_ps128(raw)};
#else
        return lo;
#endif
    }

    MPHYS_ALWAYS_INLINE Float4 high() const noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
        return Float4{_mm256_extractf128_ps(raw, 1)};
#else
        return hi;
#endif
    }

    MPHYS_ALWAYS_INLINE static Float8 load(const float* ptr) noexcept {
        Float8 r;
#if defined(MPHYS_DET_SIMD_AVX2)
        r.raw = _mm256_loadu_ps(ptr);
#else
        r.lo = Float4::load(ptr);
        r.hi = Float4::load(ptr + 4);
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Float8 loadPadded(const float* ptr, std::size_t count) noexcept {
        if (count >= 8) return load(ptr);
        if (count == 0) return zero();
        const float last = ptr[count - 1];
        float tmp[8];
        for (std::size_t i = 0; i < 8; ++i) tmp[i] = i < count ? ptr[i] : last;
        return load(tmp);
    }

    MPHYS_ALWAYS_INLINE void store(float* ptr) const noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
        _mm256_storeu_ps(ptr, raw);
#else
        lo.store(ptr);
        hi.store(ptr + 4);
#endif
    }

    MPHYS_ALWAYS_INLINE void storeMasked(float* ptr, std::size_t count) const noexcept {
        if (count >= 8) {
            store(ptr);
            return;
        }
        float tmp[8];
        store(tmp);
        for (std::size_t i = 0; i < count; ++i) ptr[i] = tmp[i];
    }

    MPHYS_ALWAYS_INLINE std::array<float, 8> toArray() const noexcept {
        std::array<float, 8> out{};
        store(out.data());
        return out;
    }
};

struct Int8 {
#if defined(MPHYS_DET_SIMD_AVX2)
    __m256i raw;
#else
    Int4 lo;
    Int4 hi;
#endif

    MPHYS_ALWAYS_INLINE static Int8 splat(std::int32_t s) noexcept {
        Int8 r;
#if defined(MPHYS_DET_SIMD_AVX2)
        r.raw = _mm256_set1_epi32(s);
#else
        r.lo = Int4::splat(s);
        r.hi = Int4::splat(s);
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Int8 fromPair(Int4 a, Int4 b) noexcept {
        Int8 r;
#if defined(MPHYS_DET_SIMD_AVX2)
        r.raw = _mm256_inserti128_si256(_mm256_castsi128_si256(a.raw), b.raw, 1);
#else
        r.lo = a;
        r.hi = b;
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE void store(std::int32_t* ptr) const noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), raw);
#else
        lo.store(ptr);
        hi.store(ptr + 4);
#endif
    }

    MPHYS_ALWAYS_INLINE std::array<std::int32_t, 8> toArray() const noexcept {
        std::array<std::int32_t, 8> out{};
        store(out.data());
        return out;
    }
};

struct Uint8 {
#if defined(MPHYS_DET_SIMD_AVX2)
    __m256i raw;
#else
    Uint4 lo;
    Uint4 hi;
#endif

    MPHYS_ALWAYS_INLINE static Uint8 splat(std::uint32_t s) noexcept {
        Uint8 r;
#if defined(MPHYS_DET_SIMD_AVX2)
        r.raw = _mm256_set1_epi32(static_cast<int>(s));
#else
        r.lo = Uint4::splat(s);
        r.hi = Uint4::splat(s);
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE static Uint8 fromPair(Uint4 a, Uint4 b) noexcept {
        Uint8 r;
#if defined(MPHYS_DET_SIMD_AVX2)
        r.raw = _mm256_inserti128_si256(_mm256_castsi128_si256(a.raw), b.raw, 1);
#else
        r.lo = a;
        r.hi = b;
#endif
        return r;
    }

    MPHYS_ALWAYS_INLINE Uint4 low() const noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
        return Uint4{_mm256_castsi256_si128(raw)};
#else
        return lo;
#endif
    }

    MPHYS_ALWAYS_INLINE Uint4 high() const noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
        return Uint4{_mm256_extracti128_si256(raw, 1)};
#else
        return hi;
#endif
    }

    MPHYS_ALWAYS_INLINE void store(std::uint32_t* ptr) const noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), raw);
#else
        lo.store(ptr);
        hi.store(ptr + 4);
#endif
    }
};

MPHYS_ALWAYS_INLINE Float8 operator+(Float8 a, Float8 b) noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
    return Float8{_mm256_add_ps(a.raw, b.raw)};
#else
    return Float8{a.lo + b.lo, a.hi + b.hi};
#endif
}

MPHYS_ALWAYS_INLINE Float8 operator-(Float8 a, Float8 b) noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
    return Float8{_mm256_sub_ps(a.raw, b.raw)};
#else
    return Float8{a.lo - b.lo, a.hi - b.hi};
#endif
}

MPHYS_ALWAYS_INLINE Float8 operator*(Float8 a, Float8 b) noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
    return Float8{_mm256_mul_ps(a.raw, b.raw)};
#else
    return Float8{a.lo * b.lo, a.hi * b.hi};
#endif
}

MPHYS_ALWAYS_INLINE Float8 operator/(Float8 a, Float8 b) noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
    return Float8{_mm256_div_ps(a.raw, b.raw)};
#else
    return Float8{a.lo / b.lo, a.hi / b.hi};
#endif
}

MPHYS_ALWAYS_INLINE Float8 loadPadded8(const float* ptr, std::size_t count) noexcept {
    return Float8::loadPadded(ptr, count);
}

MPHYS_ALWAYS_INLINE void storeMasked8(float* ptr, std::size_t count, Float8 v) noexcept {
    v.storeMasked(ptr, count);
}

MPHYS_ALWAYS_INLINE Float8 floor8(Float8 a) noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
    return Float8{_mm256_floor_ps(a.raw)};
#else
    return Float8{floor4(a.lo), floor4(a.hi)};
#endif
}

MPHYS_ALWAYS_INLINE Int8 truncSatI32(Float8 a) noexcept {
#if defined(MPHYS_DET_SIMD_AVX2)
    const __m256i ints = _mm256_cvttps_epi32(a.raw);
    const __m256 isGeMax = _mm256_cmp_ps(a.raw, _mm256_set1_ps(2147483648.0f), _CMP_GE_OQ);
    const __m256 isNan = _mm256_cmp_ps(a.raw, a.raw, _CMP_UNORD_Q);
    const __m256i geMask = _mm256_castps_si256(isGeMax);
    const __m256i nanMask = _mm256_castps_si256(isNan);
    const __m256i maxV = _mm256_set1_epi32(std::numeric_limits<std::int32_t>::max());
    const __m256i sat = _mm256_or_si256(_mm256_and_si256(geMask, maxV), _mm256_andnot_si256(geMask, ints));
    return Int8{_mm256_andnot_si256(nanMask, sat)};
#else
    return Int8{truncSatI32(a.lo), truncSatI32(a.hi)};
#endif
}

MPHYS_ALWAYS_INLINE Int8 floorSatI32(Float8 a) noexcept {
    return truncSatI32(floor8(a));
}

MPHYS_ALWAYS_INLINE Float8 sin8(Float8 v) noexcept {
    return Float8::fromPair(sin4(v.low()), sin4(v.high()));
}

MPHYS_ALWAYS_INLINE Float8 fbm2_8(Float8 x, Float8 y, int octaves) noexcept {
    return Float8::fromPair(fbm2_4(x.low(), y.low(), octaves),
                            fbm2_4(x.high(), y.high(), octaves));
}

// ============================================================================
// Bounded Fbm2Table: deterministic 2D fBm lookup table over a known bounding box
// Ported from symplect3d/src/math.rs (Fbm2Table).
// ============================================================================

class Fbm2Table {
public:
    static constexpr int kMaxOctaves = 8;

    Fbm2Table() = default;

    // Precomputes all lattice cells covering [minX, maxX] x [minY, maxY] with a 1-cell
    // margin on all sides in every octave. Allocates once during initialize(); sample*()
    // performs 0 heap allocations and is always memory-safe (power-of-two masked index).
    bool initialize(float minX, float minY, float maxX, float maxY,
                    int octaves = 3, std::size_t maxCells = 65536);

    bool initialized() const noexcept { return !cells_.empty(); }
    int octaves() const noexcept { return octaves_; }
    std::size_t tableCapacity() const noexcept { return cells_.size(); }
    std::size_t usedCells() const noexcept { return usedCells_; }
    float minX() const noexcept { return minX_; }
    float minY() const noexcept { return minY_; }
    float maxX() const noexcept { return maxX_; }
    float maxY() const noexcept { return maxY_; }

    // For points inside [minX, maxX] x [minY, maxY], returns the exact bits of fbm2Scalar().
    // For points outside, indexing remains bounded (no OOB), though values wrap the table.
    float sampleScalar(float x, float y) const noexcept;
    Float4 sample4(Float4 x, Float4 y) const noexcept;
    Float8 sample8(Float8 x, Float8 y) const noexcept;

    std::uint64_t stateHash() const noexcept;

private:
    struct TableOctave {
        float origin = 0.0f; // 2^23 + cellOffset
        float width = 0.0f;
    };

    struct alignas(16) CellData {
        float a;   // weight * h00
        float c;   // weight * h01
        float ba;  // weight * (h10 - h00)
        float dc;  // weight * (h11 - h01)
    };

    Float4 noise4(const TableOctave& oct, Float4 x, Float4 y) const noexcept;

    int octaves_ = 0;
    std::size_t usedCells_ = 0;
    std::size_t mask_ = 0;
    float invNorm_ = 1.0f;
    float minX_ = 0.0f, minY_ = 0.0f, maxX_ = 0.0f, maxY_ = 0.0f;
    std::array<TableOctave, kMaxOctaves> octaveMeta_{};
    std::vector<CellData> cells_;
};

// ============================================================================
// S15: full portable bit-exact 4-lane transcendentals (symplect3d PR #123,
// commits 7409712 / 65e2a6e, src/math/portable.rs). Arm Optimized Routines
// polynomials evaluated in f64 with zero FMA contraction. NaN results always
// carry the canonical quiet-NaN bits. Special / boundary / subnormal lanes send
// the batch through an MPHYS_NOINLINE scalar fallback (never marked cold).
// ============================================================================

// Scalar references (bit-exact with the 4-lane versions on every backend).
float cosScalar(float v) noexcept;
void sinCosScalar(float v, float& s, float& c) noexcept;
float expScalar(float v) noexcept;
float lnScalar(float v) noexcept;
float powfScalar(float x, float y) noexcept;

// 4-lane versions. sin4 already exists from S10 and is unchanged.
Float4 cos4(Float4 v) noexcept;
struct SinCos4 {
    Float4 sin;
    Float4 cos;
};
SinCos4 sinCos4(Float4 v) noexcept;
Float4 exp4(Float4 v) noexcept;
Float4 ln4(Float4 v) noexcept;
Float4 powf4(Float4 x, Float4 y) noexcept;

// Deterministic 64-bit regression hash covering truncSatI32, floorSatI32, sin4/sin8,
// valueNoise2_4, fbm2_4/fbm2_8, and Fbm2Table (using mphys::snapshot FNV-1a 64).
std::uint64_t hashDetSimdRegression() noexcept;

} // namespace det
} // namespace mphys
