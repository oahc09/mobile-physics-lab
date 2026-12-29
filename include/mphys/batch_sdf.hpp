#pragma once

// Branchless 4-lane batch SDF evaluation, sphere tracing, and S4 HeightfieldCCD bridge.
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #104 & PR #112
// (commit 0498661), src/sdf.rs and benchmarks/languages/cpp/lanes.cpp.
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

#include "mphys/det_simd.hpp"
#include "mphys/heightfield_ccd.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mphys {
namespace det {

// ============================================================================
// 4-lane SDF evaluation result (in-place select blending, zero branches)
// ============================================================================

struct SdfBatch4 {
    Float4 dist;
    Float4 surfaceId; // uint16_t stored exactly in IEEE-754 float

    MPHYS_ALWAYS_INLINE static Float4 id(std::uint16_t surfaceId) noexcept {
        return Float4::splat(static_cast<float>(surfaceId));
    }
};

struct SdfRay {
    float origin[3] = {0.0f, 0.0f, 0.0f};
    float dir[3] = {0.0f, -1.0f, 0.0f};
};

struct SdfHit {
    bool hit = false;
    float t = 0.0f;
    float position[3] = {0.0f, 0.0f, 0.0f};
    float normal[3] = {0.0f, 1.0f, 0.0f};
    std::uint16_t surfaceId = 0;
};

// ============================================================================
// Scalar reference SDF primitives (same operation order as 4-lane)
// ============================================================================

constexpr float kMinCapsuleAxisLenSq = 1.0e-8f;

inline float sdSphereScalar(float px, float py, float pz, float r) noexcept {
    return std::sqrt(px * px + py * py + pz * pz) - r;
}

inline float sdBoxScalar(float px, float py, float pz, float bx, float by, float bz) noexcept {
    const float qx = std::fabs(px) - bx;
    const float qy = std::fabs(py) - by;
    const float qz = std::fabs(pz) - bz;
    const float mx = qx > 0.0f ? qx : 0.0f;
    const float my = qy > 0.0f ? qy : 0.0f;
    const float mz = qz > 0.0f ? qz : 0.0f;
    const float maxYZ = qz > qy ? qz : qy;
    const float maxXYZ = maxYZ > qx ? maxYZ : qx;
    const float inside = maxXYZ < 0.0f ? maxXYZ : 0.0f;
    return std::sqrt(mx * mx + my * my + mz * mz) + inside;
}

inline float sdCylinderYScalar(float px, float py, float pz, float r, float h) noexcept {
    const float dx = std::sqrt(px * px + pz * pz) - r;
    const float dy = std::fabs(py) - h;
    const float maxD = dy > dx ? dy : dx;
    const float inside = maxD < 0.0f ? maxD : 0.0f;
    const float ox = dx > 0.0f ? dx : 0.0f;
    const float oy = dy > 0.0f ? dy : 0.0f;
    return inside + std::sqrt(ox * ox + oy * oy);
}

inline float sdCapsuleScalar(float px, float py, float pz,
                             float ax, float ay, float az,
                             float bx, float by, float bz, float r) noexcept {
    const float pax = px - ax, pay = py - ay, paz = pz - az;
    const float bax = bx - ax, bay = by - ay, baz = bz - az;
    const float baLenSq = bax * bax + bay * bay + baz * baz;
    const float denom = baLenSq > kMinCapsuleAxisLenSq ? baLenSq : kMinCapsuleAxisLenSq;
    float h = (pax * bax + pay * bay + paz * baz) / denom;
    h = h > 0.0f ? h : 0.0f;
    h = h < 1.0f ? h : 1.0f;
    const float rx = pax - bax * h;
    const float ry = pay - bay * h;
    const float rz = paz - baz * h;
    return std::sqrt(rx * rx + ry * ry + rz * rz) - r;
}

inline float smoothUnionScalar(float d1, float d2, float k) noexcept {
    if (!(k > 0.0f)) return d1 < d2 ? d1 : d2;
    float h = 0.5f + 0.5f * (d2 - d1) / k;
    h = h > 0.0f ? h : 0.0f;
    h = h < 1.0f ? h : 1.0f;
    return (d2 + (d1 - d2) * h) - k * h * (1.0f - h);
}

// ============================================================================
// Branchless 4-lane SDF primitives (bit-exact with scalar above)
// ============================================================================

MPHYS_ALWAYS_INLINE Float4 sdSphere4(Float4 px, Float4 py, Float4 pz, Float4 r) noexcept {
    return sqrt4(px * px + py * py + pz * pz) - r;
}

MPHYS_ALWAYS_INLINE Float4 sdBox4(Float4 px, Float4 py, Float4 pz,
                                  Float4 bx, Float4 by, Float4 bz) noexcept {
    const Float4 zero = Float4::zero();
    const Float4 qx = abs4(px) - bx;
    const Float4 qy = abs4(py) - by;
    const Float4 qz = abs4(pz) - bz;
    const Float4 mx = max4(qx, zero);
    const Float4 my = max4(qy, zero);
    const Float4 mz = max4(qz, zero);
    const Float4 inside = min4(max4(qx, max4(qy, qz)), zero);
    return sqrt4(mx * mx + my * my + mz * mz) + inside;
}

MPHYS_ALWAYS_INLINE Float4 sdCylinderY4(Float4 px, Float4 py, Float4 pz,
                                        Float4 r, Float4 h) noexcept {
    const Float4 zero = Float4::zero();
    const Float4 dx = sqrt4(px * px + pz * pz) - r;
    const Float4 dy = abs4(py) - h;
    const Float4 inside = min4(max4(dx, dy), zero);
    const Float4 ox = max4(dx, zero);
    const Float4 oy = max4(dy, zero);
    return inside + sqrt4(ox * ox + oy * oy);
}

MPHYS_ALWAYS_INLINE Float4 sdCapsule4(Float4 px, Float4 py, Float4 pz,
                                      Float4 ax, Float4 ay, Float4 az,
                                      Float4 bx, Float4 by, Float4 bz,
                                      Float4 r) noexcept {
    const Float4 pax = px - ax, pay = py - ay, paz = pz - az;
    const Float4 bax = bx - ax, bay = by - ay, baz = bz - az;
    const Float4 baLenSq = bax * bax + bay * bay + baz * baz;
    const Float4 denom = max4(baLenSq, Float4::splat(kMinCapsuleAxisLenSq));
    const Float4 h = clamp4((pax * bax + pay * bay + paz * baz) / denom,
                            Float4::zero(), Float4::splat(1.0f));
    const Float4 rx = pax - bax * h;
    const Float4 ry = pay - bay * h;
    const Float4 rz = paz - baz * h;
    return sqrt4(rx * rx + ry * ry + rz * rz) - r;
}

MPHYS_ALWAYS_INLINE Float4 smoothUnion4(Float4 d1, Float4 d2, float k) noexcept {
    if (!(k > 0.0f)) return min4(d1, d2);
    const Float4 kv = Float4::splat(k);
    const Float4 half = Float4::splat(0.5f);
    const Float4 one = Float4::splat(1.0f);
    const Float4 h = clamp4(half + half * (d2 - d1) / kv, Float4::zero(), one);
    return lerp4(d2, d1, h) - kv * h * (one - h);
}

// Branchless in-place select union: keeps the closer distance and its surfaceId.
MPHYS_ALWAYS_INLINE SdfBatch4 union4(SdfBatch4 a, SdfBatch4 b) noexcept {
    const Uint4 pickB = cmplt(b.dist, a.dist);
    return SdfBatch4{
        select(pickB, b.dist, a.dist),
        select(pickB, b.surfaceId, a.surfaceId)
    };
}

// ============================================================================
// CapsuleBatch4: test 1 point against 4 capsules in 4-lane SIMD
// Ported from symplect3d/src/sdf.rs (CapsuleBatch).
// ============================================================================

struct CapsuleSegment {
    float a[3];
    float b[3];
};

class CapsuleBatch4 {
public:
    CapsuleBatch4() = default;

    // Builds a 4-capsule SoA batch. If any segment has a non-finite squared length,
    // radius is set to NaN so an invalid lane never hides a valid neighbor.
    void initialize(const CapsuleSegment segments[4], float radius) noexcept;

    // Exact bit-for-bit minimum of sdCapsuleScalar over the 4 segments.
    float distance(float px, float py, float pz) const noexcept;

private:
    Float4 startX_{}, startY_{}, startZ_{};
    Float4 axisX_{}, axisY_{}, axisZ_{};
    Float4 lenSq_{};
    float radius_ = 0.0f;
};

// ============================================================================
// Cold noinline tetrahedral normal estimation (relieves register pressure in
// the hot 4-lane sphere-marching loop; explicitly NO __attribute__((cold))).
// ============================================================================

template <class SdfEval>
MPHYS_NOINLINE void estimateNormalBatch4(const float p[3], float eps, const SdfEval& sdf,
                                         float outNormal[3]) noexcept {
    // 4 tetrahedral corners evaluated in a single 4-lane SIMD call.
    const Float4 px = Float4::splat(p[0]) + Float4::set( eps, -eps, -eps,  eps);
    const Float4 py = Float4::splat(p[1]) + Float4::set(-eps, -eps,  eps,  eps);
    const Float4 pz = Float4::splat(p[2]) + Float4::set(-eps,  eps, -eps,  eps);
    const auto d = sdf(px, py, pz).dist.toArray();
    const float nx =  d[0] - d[1] - d[2] + d[3];
    const float ny = -d[0] - d[1] + d[2] + d[3];
    const float nz = -d[0] + d[1] - d[2] + d[3];
    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1.0e-12f && std::isfinite(len)) {
        outNormal[0] = nx / len;
        outNormal[1] = ny / len;
        outNormal[2] = nz / len;
    } else {
        outNormal[0] = 0.0f;
        outNormal[1] = 1.0f;
        outNormal[2] = 0.0f;
    }
}

// ============================================================================
// Branchless 4-lane sphere tracing with in-place select, lane-mask early skip,
// safe tail-lane padding, and noinline cold normal path.
// Zero heap allocations.
// ============================================================================

template <class SdfEval>
void sphereTraceBatch4(const SdfRay* rays, std::size_t count,
                       float tMin, float tMax, int maxSteps, float epsilon,
                       const SdfEval& sdf, SdfHit* outHits) noexcept {
    if (count == 0 || !rays || !outHits) return;
    const Float4 vEps = Float4::splat(epsilon);
    const Float4 vSlope = Float4::splat(0.015f);
    const Float4 vOne = Float4::splat(1.0f);
    const Float4 vEnd = Float4::splat(tMax);

    for (std::size_t base = 0; base < count; base += 4) {
        const std::size_t validCount = (count - base >= 4) ? 4 : (count - base);
        float ox[4], oy[4], oz[4], dx[4], dy[4], dz[4];
        const SdfRay& lastRay = rays[base + validCount - 1];
        for (std::size_t l = 0; l < 4; ++l) {
            const SdfRay& r = (l < validCount) ? rays[base + l] : lastRay;
            ox[l] = r.origin[0]; oy[l] = r.origin[1]; oz[l] = r.origin[2];
            dx[l] = r.dir[0];    dy[l] = r.dir[1];    dz[l] = r.dir[2];
        }
        const Float4 vOx = Float4::load(ox), vOy = Float4::load(oy), vOz = Float4::load(oz);
        const Float4 vDx = Float4::load(dx), vDy = Float4::load(dy), vDz = Float4::load(dz);

        Float4 t = Float4::splat(tMin);
        SdfBatch4 sample{Float4::splat(std::numeric_limits<float>::infinity()), Float4::zero()};
        Uint4 marching = Uint4::splat(0xffffffffu);

        for (int step = 0; step < maxSteps; ++step) {
            const Float4 px = vOx + vDx * t;
            const Float4 py = vOy + vDy * t;
            const Float4 pz = vOz + vDz * t;
            sample = sdf(px, py, pz);
            const Float4 tol = vEps * (vOne + vSlope * t);
            const Float4 next = t + sample.dist;
            marching = cmpge(sample.dist, tol) & cmple(next, vEnd);
            // Finished rays stay in place (branchless select); early exit when all 4 lanes finish.
            t = select(marching, next, t);
            if (!any(marching)) break;
        }

        const auto tArr = t.toArray();
        const auto dArr = sample.dist.toArray();
        const auto idArr = sample.surfaceId.toArray();
        const std::uint32_t stillMarching = movemask(marching);

        for (std::size_t l = 0; l < validCount; ++l) {
            SdfHit& hit = outHits[base + l];
            hit = SdfHit{};
            const float tl = tArr[l];
            const float dl = dArr[l];
            const float tol = epsilon * (1.0f + 0.015f * tl);
            const float px = ox[l] + dx[l] * tl;
            const float py = oy[l] + dy[l] * tl;
            const float pz = oz[l] + dz[l] * tl;
            if (((stillMarching >> l) & 1u) == 0u &&
                dl < tol &&
                std::isfinite(dl) && std::isfinite(tol) &&
                std::isfinite(px) && std::isfinite(py) && std::isfinite(pz)) {
                hit.hit = true;
                hit.t = tl;
                hit.position[0] = px;
                hit.position[1] = py;
                hit.position[2] = pz;
                const float epsN = tol > 1.0e-4f ? tol : 1.0e-4f;
                estimateNormalBatch4(hit.position, epsN, sdf, hit.normal);
                hit.surfaceId = static_cast<std::uint16_t>(idArr[l]);
            }
        }
    }
}

// Evaluate any 4-lane SDF over N arbitrary points using loadPadded4 + storeMasked4 (0 heap allocs).
template <class SdfEval>
void evalSdfPointsBatch4(const float* xs, const float* ys, const float* zs, std::size_t count,
                         const SdfEval& sdf, float* outDist, std::uint16_t* outSurfaceId = nullptr) noexcept {
    if (count == 0 || !xs || !ys || !zs || !outDist) return;
    for (std::size_t i = 0; i < count; i += 4) {
        const std::size_t rem = count - i;
        const Float4 x = loadPadded4(xs + i, rem);
        const Float4 y = loadPadded4(ys + i, rem);
        const Float4 z = loadPadded4(zs + i, rem);
        const SdfBatch4 res = sdf(x, y, z);
        storeMasked4(outDist + i, rem, res.dist);
        if (outSurfaceId) {
            const auto ids = res.surfaceId.toArray();
            const std::size_t n = rem >= 4 ? 4 : rem;
            for (std::size_t l = 0; l < n; ++l) {
                outSurfaceId[i + l] = static_cast<std::uint16_t>(ids[l]);
            }
        }
    }
}

// ============================================================================
// CompoundTerrainSdf: compound scene with lane-mask AABB early skip + Fbm2Table
// Demonstrates branchless 4-lane SDF evaluation with bounded fBm ripple detail.
// ============================================================================

class CompoundTerrainSdf {
public:
    bool initialize(float minXZ = -8.0f, float maxXZ = 8.0f, int fbmOctaves = 3);

    // 4-lane evaluation with lane-mask early skip for the localized rock/detail region.
    SdfBatch4 eval4(Float4 x, Float4 y, Float4 z) const noexcept;
    SdfBatch4 operator()(Float4 x, Float4 y, Float4 z) const noexcept { return eval4(x, y, z); }

    // Scalar reference evaluation (bit-exact with eval4).
    void evalScalar(float x, float y, float z, float& outDist, std::uint16_t& outSurfaceId) const noexcept;

    std::uint64_t stateHash() const noexcept;

private:
    Fbm2Table fbm_;
    float minXZ_ = -8.0f;
    float maxXZ_ = 8.0f;
};

// ============================================================================
// Deterministic 64-bit snapshot hash helpers (mphys::snapshot FNV-1a 64)
// ============================================================================

void hashSdfBatch4(std::uint64_t& h, const SdfBatch4& b) noexcept;
void hashSdfHit(std::uint64_t& h, const SdfHit& hit) noexcept;
void hashHeightfieldHit(std::uint64_t& h, const HeightfieldHit& hit, bool didHit) noexcept;

// Full deterministic 64-bit regression hash covering batch SDF primitives,
// CapsuleBatch4, sphereTraceBatch4, CompoundTerrainSdf, and HeightfieldCCD::queryBatch4.
std::uint64_t hashBatchSdfRegression() noexcept;

} // namespace det
} // namespace mphys
