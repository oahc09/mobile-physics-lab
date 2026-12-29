// Copyright (c) 2026 oahc09
// Portions ported from tuzuminami/symplect3d (src/color.rs, BlockQuantizer, PR #108),
// MIT License, Copyright (c) 2026 tuzumi minami.
#pragma once

// S12: "fast vector approximation + rounding-boundary scalar fallback", bit-exact.
//
// Pattern (from symplect3d BlockQuantizer):
//   1. Evaluate a cheap approximation for a whole block of lanes (auto-vectorized,
//      or NEON on ARM64). The approximation has a known absolute error bound eps.
//   2. Round with the "magic" trick: adding 1.5 * 2^23 rounds a float to the
//      nearest integer (ties to even) and leaves it in the mantissa bits.
//   3. A lane is "unsure" when its approximate value lies within the margin of a
//      rounding boundary (half-integer for round-to-nearest, integer for floor):
//         |v - round(v)| > 0.5 - margin      (nearest)
//         |v - round(v)| < margin            (floor)
//      with margin > eps + rounding slack of the boundary test itself.
//   4. Only unsure lanes are recomputed with the exact scalar function.
// Every lane that is not unsure is provably identical to the exact result, so the
// output is bit-identical to the exact scalar kernel for every input.
//
// All kernels are pure C++17, allocation-free, and compiled with -ffp-contract=off.

#include <cstdint>

namespace mphys {

struct FallbackStats {
    long long lanes = 0;      // lanes processed
    long long fallbacks = 0;  // lanes recomputed exactly
    double rate() const { return lanes ? static_cast<double>(fallbacks) / static_cast<double>(lanes) : 0.0; }
};

// Largest absolute error of the sRGB polynomial (x 255) on [0, 1].
extern const float kSrgbCurveError;
// Boundary margin used by the block quantizer (1/4096, as in the reference).
extern const float kQuantizeMargin;

// ---- Exact scalar references -------------------------------------------------
// Dithered 8-bit quantization of a linear value in [0, 1]:
//   round(clamp(srgb(x) * 255 + dither, 0, 255)), ties handled by IEEE rounding.
std::uint8_t quantizeSrgbExact(float linear, float dither);
// Spatial-hash cell coordinate floor(x / cellSize) (cellSize > 0).
std::int32_t hashCellExact(float x, float cellSize);

// ---- Fast approximations -----------------------------------------------------
float srgb255Approx(float x);          // polynomial in x^(1/4), within kSrgbCurveError
float fastReciprocal(float x);         // bit estimate + 1 Newton step (relative error < 2^-12)

// ---- Block kernels (process n lanes, any n; tails handled safely) -----------
// 4-lane and 8-lane variants use the same algorithm; the width only changes the
// block size of the unsure-mask scan. Both are bit-identical to the exact kernel.
void quantizeSrgbBlock4(const float* linear, const float* dither, std::uint8_t* out, int n,
                        FallbackStats* stats = nullptr);
void quantizeSrgbBlock8(const float* linear, const float* dither, std::uint8_t* out, int n,
                        FallbackStats* stats = nullptr);
void quantizeSrgbScalarExact(const float* linear, const float* dither, std::uint8_t* out, int n);

void hashCellBlock4(const float* x, int n, float cellSize, std::int32_t* out, FallbackStats* stats = nullptr);
void hashCellBlock8(const float* x, int n, float cellSize, std::int32_t* out, FallbackStats* stats = nullptr);
void hashCellScalarExact(const float* x, int n, float cellSize, std::int32_t* out);

// Boundary predicates exposed for tests.
bool nearHalfIntegerBoundary(float v, float margin);
bool nearIntegerBoundary(float v, float margin);

}  // namespace mphys
