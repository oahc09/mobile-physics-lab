// Copyright (c) 2026 oahc09
// Portions ported from tuzuminami/symplect3d (src/color.rs, BlockQuantizer, PR #108),
// MIT License, Copyright (c) 2026 tuzumi minami.

#include "mphys/boundary_fallback_simd.hpp"

#include <cmath>
#include <cstring>

namespace mphys {

const float kSrgbCurveError = 1.7e-4f;
const float kQuantizeMargin = 1.0f / 4096.0f;

namespace {

inline std::uint32_t bitsOf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
inline float floatOf(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Exact linear -> sRGB (IEC 61966-2-1), same as the reference scalar path.
inline float linearToSrgb(float x) {
    if (std::isnan(x)) x = 0.0f;
    x = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
    if (x <= 0.0031308f) return 12.92f * x;
    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

constexpr float kMagic = 12582912.0f;  // 1.5 * 2^23

// Round-to-nearest-even of v (|v| < 2^22) via the magic addition.
inline float magicRound(float v, std::int32_t& asInt) {
    const float shifted = v + kMagic;
    asInt = static_cast<std::int32_t>(bitsOf(shifted) & 0x007FFFFFu) - 0x00400000;
    // Recover the sign correctly for negative v: the low 23 bits hold value + 2^22.
    return shifted - kMagic;
}

// Branchless helpers (selects instead of branches keep the lane loops vectorizable).
inline float clampf(float x, float lo, float hi) {
    x = x < lo ? lo : x;
    return x > hi ? hi : x;
}

inline float srgb255ApproxInline(float x) {
    static const float C[8] = {
        -14.903811f, 31.510908f, 372.69434f, -294.7691f,
        308.36032f, -229.12225f, 100.66636f, -19.436863f,
    };
    const float t = std::sqrt(std::sqrt(x));
    const float high = ((C[7] * t + C[6]) * t + C[5]) * t + C[4];
    const float curve = (((high * t + C[3]) * t + C[2]) * t + C[1]) * t + C[0];
    return x <= 0.0031308f ? 12.92f * 255.0f * x : curve;
}

// Tile size: a multiple of both lane widths; lane loops below are written so the
// compiler turns them into 4-lane (SSE/NEON) vectors.
constexpr int kTile = 64;

template <int Width>
void quantizeBlocks(const float* linear, const float* dither, std::uint8_t* out, int n, FallbackStats* stats) {
    static_assert(kTile % Width == 0, "tile multiple of width");
    long long lanes = 0, fb = 0;
    float xs[kTile], vs[kTile], ds[kTile];
    std::int32_t rs[kTile];
    int unsure[kTile];
    for (int base = 0; base < n; base += kTile) {
        const int len = (n - base < kTile) ? (n - base) : kTile;
        // Pass 1: gather + clamp, tail lanes repeat the last valid element.
        for (int k = 0; k < kTile; ++k) {
            const int src = base + ((k < len) ? k : (len - 1));
            float x = linear[src];
            x = (x != x) ? 0.0f : x;  // NaN -> 0, as in the exact path
            xs[k] = clampf(x, 0.0f, 1.0f);
            ds[k] = dither[src];
        }
        // Pass 2: polynomial approximation + dither, in Width-lane groups.
        {
            for (int k = 0; k < kTile; ++k) {
                vs[k] = clampf(srgb255ApproxInline(xs[k]) + ds[k], 0.0f, 255.0f);
            }
        }
        // Pass 3: magic rounding and boundary test.
        int any = 0;
        {
            for (int k = 0; k < kTile; ++k) {
                const float shifted = vs[k] + kMagic;
                const float rounded = shifted - kMagic;
                rs[k] = static_cast<std::int32_t>(rounded);
                const int u = (std::fabs(vs[k] - rounded) > 0.5f - kQuantizeMargin) ? 1 : 0;
                unsure[k] = u;
                any += u;
            }
        }
        for (int k = 0; k < len; ++k) out[base + k] = static_cast<std::uint8_t>(rs[k]);
        // Pass 4: exact scalar fallback for unsure lanes only.
        if (any != 0) {
            for (int k = 0; k < len; ++k) {
                if (unsure[k]) {
                    out[base + k] = quantizeSrgbExact(linear[base + k], dither[base + k]);
                    ++fb;
                }
            }
        }
        lanes += len;
    }
    if (stats) {
        stats->lanes += lanes;
        stats->fallbacks += fb;
    }
}

// Relative error bound of fastReciprocal: bit estimate + two Newton steps.
// Measured worst case ~6.7e-6 over [1e-6, 1e6]; bound 2^-16 = 1.5e-5.
constexpr float kRecipRelErr = 1.0f / 65536.0f;

template <int Width>
void hashBlocks(const float* x, int n, float cellSize, std::int32_t* out, FallbackStats* stats) {
    static_assert(kTile % Width == 0, "tile multiple of width");
    const float invApprox = fastReciprocal(cellSize);
    long long lanes = 0, fb = 0;
    float ss[kTile];
    std::int32_t cs[kTile];
    int unsure[kTile];
    for (int base = 0; base < n; base += kTile) {
        const int len = (n - base < kTile) ? (n - base) : kTile;
        for (int k = 0; k < kTile; ++k) {
            const int src = base + ((k < len) ? k : (len - 1));
            ss[k] = x[src] * invApprox;
        }
        int any = 0;
        {
            for (int k = 0; k < kTile; ++k) {
                const float s = ss[k];
                // floor(s) = round(s - 0.5), except when s is exactly integral, where
                // s - 0.5 is a tie; exact integers are always inside the boundary
                // margin below and take the scalar fallback.
                const float shifted = (s - 0.5f) + kMagic;
                cs[k] = static_cast<std::int32_t>(shifted - kMagic);
                // Distance of s to the nearest integer.
                const float sh2 = s + kMagic;
                const float dist = std::fabs(s - (sh2 - kMagic));
                // Error bound of s: reciprocal error plus multiply/divide rounding.
                const float a = std::fabs(s);
                const float margin = kRecipRelErr * a + 4.0f * a * 5.9604645e-8f + 1e-6f;
                // Outside |s| < 2^22 the magic rounding is not valid; NaN fails both.
                const bool ok = (dist > margin) && (a < 4194304.0f);
                const int u = ok ? 0 : 1;
                unsure[k] = u;
                any += u;
            }
        }
        for (int k = 0; k < len; ++k) out[base + k] = cs[k];
        if (any != 0) {
            for (int k = 0; k < len; ++k) {
                if (unsure[k]) {
                    out[base + k] = hashCellExact(x[base + k], cellSize);
                    ++fb;
                }
            }
        }
        lanes += len;
    }
    if (stats) {
        stats->lanes += lanes;
        stats->fallbacks += fb;
    }
}

}  // namespace

std::uint8_t quantizeSrgbExact(float linear, float dither) {
    const float s = linearToSrgb(linear);
    float v = (s + dither / 255.0f);
    v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    const float q = std::nearbyint(v * 255.0f);
    return static_cast<std::uint8_t>(q);
}

std::int32_t hashCellExact(float x, float cellSize) {
    const float s = x / cellSize;
    const float f = std::floor(s);
    if (!std::isfinite(f)) return 0;
    if (f >= 2147483647.0f) return 2147483647;
    if (f <= -2147483648.0f) return -2147483647 - 1;
    return static_cast<std::int32_t>(f);
}

float srgb255Approx(float x) {
    // Minimax polynomial in the fourth root of x (symplect3d color.rs).
    static const float C[8] = {
        -14.903811f, 31.510908f, 372.69434f, -294.7691f,
        308.36032f, -229.12225f, 100.66636f, -19.436863f,
    };
    const float t = std::sqrt(std::sqrt(x));
    const float high = ((C[7] * t + C[6]) * t + C[5]) * t + C[4];
    const float curve = (((high * t + C[3]) * t + C[2]) * t + C[1]) * t + C[0];
    if (x <= 0.0031308f) return 12.92f * 255.0f * x;
    return curve;
}

float fastReciprocal(float x) {
    // Initial estimate from the exponent/mantissa bit hack, refined once.
    std::uint32_t u = bitsOf(x);
    u = 0x7EF311C7u - u;
    float y = floatOf(u);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

bool nearHalfIntegerBoundary(float v, float margin) {
    std::int32_t r;
    const float rounded = magicRound(v, r);
    return std::fabs(v - rounded) > 0.5f - margin;
}

bool nearIntegerBoundary(float v, float margin) {
    const float frac = v - std::floor(v);
    const float dist = frac < 0.5f ? frac : 1.0f - frac;
    return !(dist > margin);
}

void quantizeSrgbBlock4(const float* linear, const float* dither, std::uint8_t* out, int n, FallbackStats* stats) {
    quantizeBlocks<4>(linear, dither, out, n, stats);
}
void quantizeSrgbBlock8(const float* linear, const float* dither, std::uint8_t* out, int n, FallbackStats* stats) {
    quantizeBlocks<8>(linear, dither, out, n, stats);
}
void quantizeSrgbScalarExact(const float* linear, const float* dither, std::uint8_t* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = quantizeSrgbExact(linear[i], dither[i]);
}

void hashCellBlock4(const float* x, int n, float cellSize, std::int32_t* out, FallbackStats* stats) {
    hashBlocks<4>(x, n, cellSize, out, stats);
}
void hashCellBlock8(const float* x, int n, float cellSize, std::int32_t* out, FallbackStats* stats) {
    hashBlocks<8>(x, n, cellSize, out, stats);
}
void hashCellScalarExact(const float* x, int n, float cellSize, std::int32_t* out) {
    for (int i = 0; i < n; ++i) out[i] = hashCellExact(x[i], cellSize);
}

}  // namespace mphys
