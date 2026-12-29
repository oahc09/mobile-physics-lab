// Branchless 4-lane batch SDF evaluation and regression hash implementation.
// Compiled with -ffp-contract=off (enforced in CMakeLists.txt).
//
// Ported from symplect3d (https://github.com/tuzuminami/symplect3d), PR #104 & PR #112
// (commit 0498661), MIT License, Copyright (c) 2026 tuzumi minami.

#include "mphys/batch_sdf.hpp"
#include "mphys/snapshot.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

namespace mphys {
namespace det {

void CapsuleBatch4::initialize(const CapsuleSegment segments[4], float radius) noexcept {
    float sx[4], sy[4], sz[4];
    float ax[4], ay[4], az[4];
    float lsq[4];
    bool allValid = std::isfinite(radius);
    for (int i = 0; i < 4; ++i) {
        sx[i] = segments[i].a[0];
        sy[i] = segments[i].a[1];
        sz[i] = segments[i].a[2];
        ax[i] = segments[i].b[0] - segments[i].a[0];
        ay[i] = segments[i].b[1] - segments[i].a[1];
        az[i] = segments[i].b[2] - segments[i].a[2];
        const float len2 = ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i];
        if (!std::isfinite(len2) || !std::isfinite(sx[i]) || !std::isfinite(sy[i]) || !std::isfinite(sz[i])) {
            allValid = false;
        }
        lsq[i] = len2 > kMinCapsuleAxisLenSq ? len2 : kMinCapsuleAxisLenSq;
    }
    startX_ = Float4::load(sx);
    startY_ = Float4::load(sy);
    startZ_ = Float4::load(sz);
    axisX_ = Float4::load(ax);
    axisY_ = Float4::load(ay);
    axisZ_ = Float4::load(az);
    lenSq_ = Float4::load(lsq);
    radius_ = allValid ? radius : std::numeric_limits<float>::quiet_NaN();
}

float CapsuleBatch4::distance(float px, float py, float pz) const noexcept {
    if (!std::isfinite(radius_)) return std::numeric_limits<float>::quiet_NaN();
    const Float4 x = Float4::splat(px) - startX_;
    const Float4 y = Float4::splat(py) - startY_;
    const Float4 z = Float4::splat(pz) - startZ_;
    const Float4 h = clamp4((x * axisX_ + y * axisY_ + z * axisZ_) / lenSq_,
                            Float4::zero(), Float4::splat(1.0f));
    const Float4 rx = x - axisX_ * h;
    const Float4 ry = y - axisY_ * h;
    const Float4 rz = z - axisZ_ * h;
    const auto d2 = (rx * rx + ry * ry + rz * rz).toArray();
    float m = d2[0];
    if (d2[1] < m) m = d2[1];
    if (d2[2] < m) m = d2[2];
    if (d2[3] < m) m = d2[3];
    return std::sqrt(m) - radius_;
}

bool CompoundTerrainSdf::initialize(float minXZ, float maxXZ, int fbmOctaves) {
    minXZ_ = minXZ;
    maxXZ_ = maxXZ;
    return fbm_.initialize(minXZ, minXZ, maxXZ, maxXZ, fbmOctaves, 32768);
}

SdfBatch4 CompoundTerrainSdf::eval4(Float4 x, Float4 y, Float4 z) const noexcept {
    // Ground plane with bounded Fbm2Table micro-height when inside [minXZ_, maxXZ_].
    const Uint4 inBox = cmpge(x, Float4::splat(minXZ_)) & cmple(x, Float4::splat(maxXZ_)) &
                        cmpge(z, Float4::splat(minXZ_)) & cmple(z, Float4::splat(maxXZ_));
    Float4 ripple = Float4::zero();
    if (any(inBox) && fbm_.initialized()) {
        const Float4 cx = clamp4(x, Float4::splat(minXZ_), Float4::splat(maxXZ_));
        const Float4 cz = clamp4(z, Float4::splat(minXZ_), Float4::splat(maxXZ_));
        const Float4 n = fbm_.sample4(cx, cz);
        ripple = select(inBox, (n - Float4::splat(0.5f)) * Float4::splat(0.35f), Float4::zero());
    }
    const Float4 groundD = (y - ripple) * Float4::splat(0.85f);
    SdfBatch4 best{groundD, SdfBatch4::id(1)};

    // Lane-mask early skip for central boulder + pillar cluster within |x|,|z| < 4.5, |y| < 4.0.
    const Uint4 nearCluster = cmplt(abs4(x), Float4::splat(4.5f)) &
                              cmplt(abs4(z), Float4::splat(4.5f)) &
                              cmplt(abs4(y), Float4::splat(4.0f));
    if (any(nearCluster)) {
        const Float4 rockA = sdSphere4(x - Float4::splat(-0.8f), y - Float4::splat(0.55f),
                                       z - Float4::splat(0.4f), Float4::splat(0.85f));
        const Float4 rockB = sdBox4(x - Float4::splat(0.95f), y - Float4::splat(0.45f),
                                    z + Float4::splat(0.35f),
                                    Float4::splat(0.6f), Float4::splat(0.45f), Float4::splat(0.55f));
        const Float4 rockD = smoothUnion4(rockA, rockB, 0.25f);
        const Float4 pillarD = sdCylinderY4(x - Float4::splat(0.0f), y - Float4::splat(0.9f),
                                            z - Float4::splat(-1.4f),
                                            Float4::splat(0.32f), Float4::splat(0.9f));
        const SdfBatch4 rocks = union4(SdfBatch4{rockD, SdfBatch4::id(2)},
                                       SdfBatch4{pillarD, SdfBatch4::id(3)});
        const SdfBatch4 merged = union4(best, rocks);
        best.dist = select(nearCluster, merged.dist, best.dist);
        best.surfaceId = select(nearCluster, merged.surfaceId, best.surfaceId);
    }
    return best;
}

void CompoundTerrainSdf::evalScalar(float x, float y, float z,
                                    float& outDist, std::uint16_t& outSurfaceId) const noexcept {
    const bool inBox = (x >= minXZ_ && x <= maxXZ_ && z >= minXZ_ && z <= maxXZ_);
    float ripple = 0.0f;
    if (inBox && fbm_.initialized()) {
        const float n = fbm_.sampleScalar(x, z);
        ripple = (n - 0.5f) * 0.35f;
    }
    float bestD = (y - ripple) * 0.85f;
    std::uint16_t bestId = 1;

    if (std::fabs(x) < 4.5f && std::fabs(z) < 4.5f && std::fabs(y) < 4.0f) {
        const float rockA = sdSphereScalar(x - (-0.8f), y - 0.55f, z - 0.4f, 0.85f);
        const float rockB = sdBoxScalar(x - 0.95f, y - 0.45f, z + 0.35f, 0.6f, 0.45f, 0.55f);
        const float rockD = smoothUnionScalar(rockA, rockB, 0.25f);
        const float pillarD = sdCylinderYScalar(x, y - 0.9f, z - (-1.4f), 0.32f, 0.9f);
        float cD = rockD;
        std::uint16_t cId = 2;
        if (pillarD < cD) {
            cD = pillarD;
            cId = 3;
        }
        if (cD < bestD) {
            bestD = cD;
            bestId = cId;
        }
    }
    outDist = bestD;
    outSurfaceId = bestId;
}

std::uint64_t CompoundTerrainSdf::stateHash() const noexcept {
    std::uint64_t h = kFnv1a64Offset;
    mphys::hashF32(h, minXZ_);
    mphys::hashF32(h, maxXZ_);
    mphys::hashU64(h, fbm_.stateHash());
    return h;
}

void hashSdfBatch4(std::uint64_t& h, const SdfBatch4& b) noexcept {
    const auto d = b.dist.toArray();
    const auto id = b.surfaceId.toArray();
    for (int i = 0; i < 4; ++i) {
        mphys::hashF32(h, d[i]);
        mphys::hashF32(h, id[i]);
    }
}

void hashSdfHit(std::uint64_t& h, const SdfHit& hit) noexcept {
    mphys::hashU32(h, hit.hit ? 1u : 0u);
    mphys::hashF32(h, hit.t);
    for (int k = 0; k < 3; ++k) mphys::hashF32(h, hit.position[k]);
    for (int k = 0; k < 3; ++k) mphys::hashF32(h, hit.normal[k]);
    mphys::hashU32(h, static_cast<std::uint32_t>(hit.surfaceId));
}

void hashHeightfieldHit(std::uint64_t& h, const HeightfieldHit& hit, bool didHit) noexcept {
    mphys::hashU32(h, didHit ? 1u : 0u);
    if (!didHit) return;
    mphys::hashF32(h, hit.t);
    mphys::hashF32(h, hit.distance);
    mphys::hashF64(h, hit.position.x);
    mphys::hashF64(h, hit.position.y);
    mphys::hashF64(h, hit.position.z);
    mphys::hashF64(h, hit.surfacePoint.x);
    mphys::hashF64(h, hit.surfacePoint.y);
    mphys::hashF64(h, hit.surfacePoint.z);
    mphys::hashF64(h, hit.normal.x);
    mphys::hashF64(h, hit.normal.y);
    mphys::hashF64(h, hit.normal.z);
    mphys::hashU32(h, static_cast<std::uint32_t>(hit.ix));
    mphys::hashU32(h, static_cast<std::uint32_t>(hit.iz));
}

std::uint64_t hashBatchSdfRegression() noexcept {
    std::uint64_t h = kFnv1a64Offset;

    // 1. CompoundTerrainSdf + sphereTraceBatch4 (including non-multiple-of-4 tail)
    CompoundTerrainSdf scene;
    scene.initialize(-6.0f, 6.0f, 3);
    mphys::hashU64(h, scene.stateHash());

    SdfRay rays[7];
    for (int i = 0; i < 7; ++i) {
        const float u = -2.1f + 0.7f * static_cast<float>(i);
        rays[i].origin[0] = u;
        rays[i].origin[1] = 3.2f;
        rays[i].origin[2] = -0.6f + 0.25f * static_cast<float>(i);
        const float dx = 0.05f * static_cast<float>(i - 3);
        const float dy = -1.0f;
        const float dz = 0.08f * static_cast<float>(3 - i);
        const float invL = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
        rays[i].dir[0] = dx * invL;
        rays[i].dir[1] = dy * invL;
        rays[i].dir[2] = dz * invL;
    }
    SdfHit hits[7];
    sphereTraceBatch4(rays, 7, 0.0f, 20.0f, 64, 1.0e-3f, scene, hits);
    for (int i = 0; i < 7; ++i) hashSdfHit(h, hits[i]);

    // 2. CapsuleBatch4
    const CapsuleSegment segs[4] = {
        {{-1.0f, 0.0f, 0.0f}, {1.0f, 0.5f, 0.2f}},
        {{0.0f, -0.5f, -1.0f}, {0.3f, 0.8f, 1.0f}},
        {{-0.7f, 0.2f, 0.7f}, {0.7f, 0.2f, -0.7f}},
        {{0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}} // zero-length degenerate segment
    };
    CapsuleBatch4 cap;
    cap.initialize(segs, 0.15f);
    mphys::hashF32(h, cap.distance(0.2f, 0.3f, -0.1f));
    mphys::hashF32(h, cap.distance(-1.5f, 1.0f, 0.8f));

    // 3. HeightfieldCCD::queryBatch4 + sampleHeightBatch4
    HeightfieldCCD hf;
    hf.initialize(-4.0, -4.0, 0.5, 17, 17, [](double x, double z) {
        return 0.4 * static_cast<double>(sinScalar(static_cast<float>(x * 0.7))) * static_cast<double>(sinScalar(static_cast<float>(z * 0.6 + 1.5707963))) + 0.15 * (x - z) * 0.1;
    });
    const Float4 h4 = hf.sampleHeightBatch4(
        Float4::set(-3.2f, -0.4f, 1.3f, 3.8f),
        Float4::set(-2.5f, 0.1f, 2.2f, -1.7f));
    for (float v : h4.toArray()) mphys::hashF32(h, v);

    const Vec3 hfOrig[4] = {
        {-2.0, 3.0, -1.5},
        { 0.5, 2.5,  0.2},
        { 2.5, 4.0,  1.8},
        { 9.0, 5.0,  9.0} // outside map (miss)
    };
    const Vec3 hfDir[4] = {
        { 0.1, -1.0,  0.05},
        {-0.05, -1.0, 0.1},
        {-0.2, -1.0, -0.15},
        { 0.0,  1.0,  0.0}
    };
    HeightfieldHit hfHits[4];
    const std::uint32_t mask = hf.queryBatch4(hfOrig, hfDir, 0.0f, 20.0f, hfHits);
    mphys::hashU32(h, mask);
    for (int i = 0; i < 4; ++i) {
        hashHeightfieldHit(h, hfHits[i], ((mask >> i) & 1u) != 0u);
    }
    return h;
}

} // namespace det
} // namespace mphys
