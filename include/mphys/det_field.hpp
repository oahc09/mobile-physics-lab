#pragma once

// S15: 4-lane deterministic PCG hash, unbounded discrete 2D/3D fBm and a
// 4-particle turbulent wind sampler, plus the f64 phase accumulation + sinCos4
// complex-phase batch used by spectrum / wave solvers.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #123
// (commits 7409712 / 65e2a6e), src/math/portable.rs, src/math.rs, src/field.rs
// and src/sea.rs.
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

#include "mphys/det_simd.hpp"

namespace mphys {
namespace det {

// hash_u32 in four lanes (identical to hashU32_4 / scalar hashU32).
Uint4 hashU32x4(Uint4 x) noexcept;
void hashU32x4(const std::uint32_t in[4], std::uint32_t out[4]) noexcept;

// Scalar references for the unbounded discrete noise.
float hash3Scalar(std::int32_t ix, std::int32_t iy, std::int32_t iz) noexcept;
float valueNoise3Scalar(float x, float y, float z) noexcept;
float fbm3Scalar(float x, float y, float z, int octaves) noexcept;

// Unbounded discrete-point noise. Lattice cells are extracted with the
// BIAS = 12582912.0f trick while every |coordinate| < 2^22; otherwise each lane
// falls back to the scalar noise. Non-finite coordinates return +0.
Float4 valueNoise2x4(Float4 x, Float4 y) noexcept;
Float4 valueNoise3x4(Float4 x, Float4 y, Float4 z) noexcept;
Float4 fbm2x4(Float4 x, Float4 y, int octaves) noexcept;
Float4 fbm3x4(Float4 x, Float4 y, Float4 z, int octaves) noexcept;

// Turbulent wind field (symplect3d field.rs WindField), sampled 4 particles at a time.
struct TurbulentWindField4 {
    float baseVelocity[3] = {1.0f, 0.0f, 0.0f};
    float gustAmplitude = 0.0f;
    float gustFrequencyHz = 0.0f;
    float turbulenceScale = 1.0f;

    // Time-dependent, position-independent part of the field.
    struct Frozen {
        float velocity[3];
        float offset[3];
        float scale;
        float turbulence;
    };
    Frozen frozen(float t) const noexcept;

    // Scalar reference, bit-identical to one lane of sampleWindBatch4.
    void sample(float x, float y, float z, float t, float out[3]) const noexcept;
};

struct WindBatch4 {
    Float4 x, y, z;
};

// Four particles given by SoA coordinates. No heap allocation.
WindBatch4 sampleWindBatch4(const TurbulentWindField4& wind,
                            Float4 x, Float4 y, Float4 z, float t) noexcept;

// Complex phase of four spectral modes.
//   turns   = (omega[i] * t + phase0[i]) / (2*pi)      (f64)
//   reduced = turns - round(turns)                     (f64, in [-0.5, 0.5])
//   angle   = (float)(reduced * 2*pi)
//   sinOut / cosOut = sinCos4(angle)
// phase0 may be null (treated as 0). Outputs may alias neither input.
struct ComplexPhase4 {
    Float4 sin;
    Float4 cos;
    Float4 angle;
};
ComplexPhase4 evalComplexPhaseBatch4(const double omega[4], double t,
                                     const double* phase0 = nullptr) noexcept;

// (re, im) *= (cos, sin): re' = re*cos - im*sin, im' = re*sin + im*cos.
void rotateComplexBatch4(Float4 re, Float4 im, Float4 s, Float4 c,
                         Float4& reOut, Float4& imOut) noexcept;

// 64-bit regression hash over hashU32x4, noise, fBm, wind and phase batches.
std::uint64_t hashDetFieldRegression() noexcept;

} // namespace det
} // namespace mphys
