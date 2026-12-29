// Exhaustive tests for S10 cross-arch bit-exact 4/8-lane SIMD primitives
// and branchless 4-lane batch SDF & HeightfieldCCD queries.
// Compiled with -ffp-contract=off.

#include "mphys/batch_sdf.hpp"
#include "mphys/det_simd.hpp"
#include "mphys/heightfield_ccd.hpp"
#include "mphys/snapshot.hpp"
#include "../tools/alloc_counter.hpp"

#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace {

int gFail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++gFail;
    }
}

bool sameFloatBits(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return mphys::det::floatToBits(a) == mphys::det::floatToBits(b);
}

bool sameDoubleBits(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return mphys::det::doubleToBits(a) == mphys::det::doubleToBits(b);
}

void testFloatToInt32Saturation() {
    using namespace mphys::det;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float negNan = bitsToFloat(floatToBits(qnan) | 0x80000000u);
    const float posInf = std::numeric_limits<float>::infinity();
    const float negInf = -posInf;
    const float posSub = bitsToFloat(1u);          // smallest positive subnormal (~1.4e-45)
    const float negSub = bitsToFloat(0x80000001u); // smallest negative subnormal

    const float inputs[16] = {
        0.0f, -0.0f, posSub, negSub,
        1.75f, -1.75f, 2147483520.0f, -2147483520.0f,
        2147483648.0f, -2147483648.0f, 1.0e20f, -1.0e20f,
        posInf, negInf, qnan, negNan
    };
    const std::int32_t expectedTrunc[16] = {
        0, 0, 0, 0,
        1, -1, 2147483520, -2147483520,
        INT32_MAX, INT32_MIN, INT32_MAX, INT32_MIN,
        INT32_MAX, INT32_MIN, 0, 0
    };
    const std::int32_t expectedFloor[16] = {
        0, 0, 0, -1,
        1, -2, 2147483520, -2147483520,
        INT32_MAX, INT32_MIN, INT32_MAX, INT32_MIN,
        INT32_MAX, INT32_MIN, 0, 0
    };

    // Scalar check
    for (int i = 0; i < 16; ++i) {
        check(truncSatI32Scalar(inputs[i]) == expectedTrunc[i], "truncSatI32Scalar edge case");
        check(floorSatI32Scalar(inputs[i]) == expectedFloor[i], "floorSatI32Scalar edge case");
    }

    // 4-lane check
    for (int i = 0; i < 16; i += 4) {
        const Float4 v = Float4::load(inputs + i);
        const auto t4 = truncSatI32(v).toArray();
        const auto f4 = floorSatI32(v).toArray();
        for (int k = 0; k < 4; ++k) {
            check(t4[k] == expectedTrunc[i + k], "truncSatI32(Float4) edge case");
            check(f4[k] == expectedFloor[i + k], "floorSatI32(Float4) edge case");
        }
    }

    // 8-lane check
    for (int i = 0; i < 16; i += 8) {
        const Float8 v = Float8::load(inputs + i);
        const auto t8 = truncSatI32(v).toArray();
        const auto f8 = floorSatI32(v).toArray();
        for (int k = 0; k < 8; ++k) {
            check(t8[k] == expectedTrunc[i + k], "truncSatI32(Float8) edge case");
            check(f8[k] == expectedFloor[i + k], "floorSatI32(Float8) edge case");
        }
    }
}

void testSinBitExactAndAccuracy() {
    using namespace mphys::det;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float posSub = bitsToFloat(1u);
    const float negSub = bitsToFloat(0x80000001u);

    const float samples[24] = {
        0.0f, -0.0f, posSub, negSub,
        1.0e-5f, -1.0e-5f, 1.0f / 4096.0f, -1.0f / 4096.0f,
        0.5f, -1.234567f, 1.5707963f, 3.14159265f,
        -6.2831853f, 37.125f, -119.99f, 119.999f,
        120.0f, -120.0f, 1000.25f, -123456.75f,
        1.0e9f, inf, -inf, qnan
    };

    for (int i = 0; i < 24; i += 8) {
        const Float4 lo = Float4::load(samples + i);
        const Float4 hi = Float4::load(samples + i + 4);
        const Float8 v8 = Float8::load(samples + i);

        const auto s4Lo = sin4(lo).toArray();
        const auto s4Hi = sin4(hi).toArray();
        const auto s8 = sin8(v8).toArray();

        for (int k = 0; k < 8; ++k) {
            const float x = samples[i + k];
            const float ref = sinScalar(x);
            const float v4 = (k < 4) ? s4Lo[k] : s4Hi[k - 4];
            check(sameFloatBits(ref, v4), "sin4 bit-exact vs sinScalar");
            check(sameFloatBits(ref, s8[k]), "sin8 bit-exact vs sinScalar");

            if (std::isfinite(x) && std::fabs(x) <= 1.0e6f) {
                const double trueSin = std::sin(static_cast<double>(x));
                const double err = std::fabs(static_cast<double>(ref) - trueSin);
                check(err < 2.0e-6, "sin accuracy vs double std::sin");
            }
        }
    }

    // Dense sweep across [-130, 130] to exercise moderate/large boundary and quadrant transitions.
    float batch[8];
    for (int base = -1300; base < 1300; base += 8) {
        for (int k = 0; k < 8; ++k) batch[k] = static_cast<float>(base + k) * 0.1f;
        const auto r4a = sin4(Float4::load(batch)).toArray();
        const auto r4b = sin4(Float4::load(batch + 4)).toArray();
        const auto r8 = sin8(Float8::load(batch)).toArray();
        for (int k = 0; k < 8; ++k) {
            const float sc = sinScalar(batch[k]);
            const float v4 = (k < 4) ? r4a[k] : r4b[k - 4];
            check(sameFloatBits(sc, v4), "sin4 sweep bit-exact");
            check(sameFloatBits(sc, r8[k]), "sin8 sweep bit-exact");
        }
    }
}

void testFbm2TableDeterminismAndBounds() {
    using namespace mphys::det;

    // Invalid initializations must fail cleanly.
    Fbm2Table bad;
    check(!bad.initialize(5.0f, 0.0f, -5.0f, 1.0f, 3), "reject inverted box");
    check(!bad.initialize(0.0f, 0.0f, 1.0f, 1.0f, 0), "reject 0 octaves");
    check(!bad.initialize(-100.0f, -100.0f, 100.0f, 100.0f, 4, 64), "reject too small maxCells");

    Fbm2Table tbl;
    check(tbl.initialize(-4.0f, -3.0f, 4.0f, 3.0f, 3, 16384), "Fbm2Table initialize");
    check(tbl.initialized(), "Fbm2Table initialized()");
    const std::size_t cap = tbl.tableCapacity();
    check((cap & (cap - 1)) == 0 && cap >= tbl.usedCells(), "Fbm2Table power-of-two capacity");

    // Verify bit-exactness of Fbm2Table vs fbm2Scalar, fbm2_4, fbm2_8 inside the box.
    const float xs[8] = {-3.9f, -2.15f, -0.75f, 0.0f, 0.5f, 1.85f, 2.95f, 3.95f};
    const float ys[8] = {-2.9f, -1.6f, -0.25f, 0.0f, 0.4f, 1.25f, 2.1f, 2.95f};

    const auto tbl8 = tbl.sample8(Float8::load(xs), Float8::load(ys)).toArray();
    const auto fbm8 = fbm2_8(Float8::load(xs), Float8::load(ys), 3).toArray();
    const auto tbl4a = tbl.sample4(Float4::load(xs), Float4::load(ys)).toArray();
    const auto tbl4b = tbl.sample4(Float4::load(xs + 4), Float4::load(ys + 4)).toArray();

    for (int i = 0; i < 8; ++i) {
        const float sc = fbm2Scalar(xs[i], ys[i], 3);
        const float tSc = tbl.sampleScalar(xs[i], ys[i]);
        const float t4 = (i < 4) ? tbl4a[i] : tbl4b[i - 4];
        check(sameFloatBits(sc, fbm8[i]), "fbm2_8 bit-exact vs fbm2Scalar");
        check(sameFloatBits(sc, tSc), "Fbm2Table::sampleScalar bit-exact vs fbm2Scalar");
        check(sameFloatBits(sc, t4), "Fbm2Table::sample4 bit-exact vs fbm2Scalar");
        check(sameFloatBits(sc, tbl8[i]), "Fbm2Table::sample8 bit-exact vs fbm2Scalar");
        check(sc >= 0.0f && sc <= 1.0f, "fbm2 value in [0, 1]");
    }

    // Out-of-box queries must remain bounded and memory-safe (power-of-two mask).
    const auto oob = tbl.sample4(
        Float4::set(-1000.0f, 1000.0f, 500.5f, -500.5f),
        Float4::set(999.0f, -999.0f, 250.25f, -250.25f)).toArray();
    for (float v : oob) check(std::isfinite(v), "Fbm2Table out-of-box stays finite/safe");

    // Non-finite inputs return 0.0f cleanly.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const auto nf = tbl.sample4(Float4::set(qnan, 0.0f, 1.0f, 0.0f),
                                Float4::set(0.0f, qnan, 0.0f, std::numeric_limits<float>::infinity())).toArray();
    check(nf[0] == 0.0f && nf[1] == 0.0f && nf[3] == 0.0f, "Fbm2Table non-finite returns 0");
}

void testTailLanePadding() {
    using namespace mphys::det;
    const std::size_t sizes[] = {1, 2, 3, 5, 7, 9};
    constexpr float kCanary = -9999.5f;

    for (std::size_t n : sizes) {
        std::vector<float> src(n);
        for (std::size_t i = 0; i < n; ++i) src[i] = 1.5f * static_cast<float>(i + 1);

        // Verify loadPadded4 + storeMasked4 with canary guard after index n.
        std::vector<float> dst4(n + 4, kCanary);
        for (std::size_t i = 0; i < n; i += 4) {
            const std::size_t rem = n - i;
            const Float4 v = loadPadded4(src.data() + i, rem);
            const auto arr = v.toArray();
            const float expectedLast = src[i + (rem < 4 ? rem : 4) - 1];
            for (std::size_t l = 0; l < 4; ++l) {
                const float exp = (l < rem) ? src[i + l] : expectedLast;
                check(sameFloatBits(arr[l], exp), "loadPadded4 repeats last valid element");
            }
            storeMasked4(dst4.data() + i, rem, v * Float4::splat(2.0f));
        }
        for (std::size_t i = 0; i < n; ++i) {
            check(sameFloatBits(dst4[i], src[i] * 2.0f), "storeMasked4 valid lanes");
        }
        for (std::size_t i = n; i < n + 4; ++i) {
            check(sameFloatBits(dst4[i], kCanary), "storeMasked4 canary untouched");
        }

        // Verify loadPadded8 + storeMasked8 with canary guard after index n.
        std::vector<float> dst8(n + 8, kCanary);
        for (std::size_t i = 0; i < n; i += 8) {
            const std::size_t rem = n - i;
            const Float8 v = loadPadded8(src.data() + i, rem);
            const auto arr = v.toArray();
            const float expectedLast = src[i + (rem < 8 ? rem : 8) - 1];
            for (std::size_t l = 0; l < 8; ++l) {
                const float exp = (l < rem) ? src[i + l] : expectedLast;
                check(sameFloatBits(arr[l], exp), "loadPadded8 repeats last valid element");
            }
            storeMasked8(dst8.data() + i, rem, v * Float8::splat(3.0f));
        }
        for (std::size_t i = 0; i < n; ++i) {
            check(sameFloatBits(dst8[i], src[i] * 3.0f), "storeMasked8 valid lanes");
        }
        for (std::size_t i = n; i < n + 8; ++i) {
            check(sameFloatBits(dst8[i], kCanary), "storeMasked8 canary untouched");
        }
    }
}

void testBatchSdfPrimitivesAndTracing() {
    using namespace mphys::det;

    const float px[4] = {-1.2f, 0.35f, 2.1f, -0.05f};
    const float py[4] = { 0.8f, -0.4f, 1.5f,  0.15f};
    const float pz[4] = { 0.5f, 1.25f, -0.9f, -1.7f};
    const Float4 vx = Float4::load(px), vy = Float4::load(py), vz = Float4::load(pz);

    const auto sp4 = sdSphere4(vx, vy, vz, Float4::splat(0.75f)).toArray();
    const auto bx4 = sdBox4(vx, vy, vz, Float4::splat(0.5f), Float4::splat(0.6f), Float4::splat(0.7f)).toArray();
    const auto cy4 = sdCylinderY4(vx, vy, vz, Float4::splat(0.45f), Float4::splat(0.9f)).toArray();
    const auto cp4 = sdCapsule4(vx, vy, vz,
                                Float4::splat(-0.5f), Float4::splat(0.0f), Float4::splat(-0.3f),
                                Float4::splat(0.6f),  Float4::splat(0.8f), Float4::splat(0.4f),
                                Float4::splat(0.2f)).toArray();
    const auto su4 = smoothUnion4(Float4::load(sp4.data()), Float4::load(bx4.data()), 0.3f).toArray();

    for (int i = 0; i < 4; ++i) {
        const float spS = sdSphereScalar(px[i], py[i], pz[i], 0.75f);
        const float bxS = sdBoxScalar(px[i], py[i], pz[i], 0.5f, 0.6f, 0.7f);
        const float cyS = sdCylinderYScalar(px[i], py[i], pz[i], 0.45f, 0.9f);
        const float cpS = sdCapsuleScalar(px[i], py[i], pz[i], -0.5f, 0.0f, -0.3f, 0.6f, 0.8f, 0.4f, 0.2f);
        const float suS = smoothUnionScalar(spS, bxS, 0.3f);
        check(sameFloatBits(sp4[i], spS), "sdSphere4 bit-exact vs scalar");
        check(sameFloatBits(bx4[i], bxS), "sdBox4 bit-exact vs scalar");
        check(sameFloatBits(cy4[i], cyS), "sdCylinderY4 bit-exact vs scalar");
        check(sameFloatBits(cp4[i], cpS), "sdCapsule4 bit-exact vs scalar");
        check(sameFloatBits(su4[i], suS), "smoothUnion4 bit-exact vs scalar");
    }

    // CapsuleBatch4: matches min of 4 scalar sdCapsule calls bit-for-bit, and NaN segment poisons batch.
    const CapsuleSegment segs[4] = {
        {{-1.0f, 0.0f, 0.0f}, {1.0f, 0.5f, 0.2f}},
        {{0.0f, -0.5f, -1.0f}, {0.3f, 0.8f, 1.0f}},
        {{-0.7f, 0.2f, 0.7f}, {0.7f, 0.2f, -0.7f}},
        {{0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}}
    };
    CapsuleBatch4 capBatch;
    capBatch.initialize(segs, 0.15f);
    for (int i = 0; i < 4; ++i) {
        float best = std::numeric_limits<float>::infinity();
        for (int s = 0; s < 4; ++s) {
            const float d = sdCapsuleScalar(px[i], py[i], pz[i],
                                            segs[s].a[0], segs[s].a[1], segs[s].a[2],
                                            segs[s].b[0], segs[s].b[1], segs[s].b[2], 0.15f);
            if (d < best) best = d;
        }
        check(sameFloatBits(capBatch.distance(px[i], py[i], pz[i]), best),
              "CapsuleBatch4 bit-exact vs scalar min");
    }
    CapsuleSegment badSegs[4] = {segs[0], segs[1], segs[2], segs[3]};
    badSegs[2].b[0] = std::numeric_limits<float>::infinity();
    CapsuleBatch4 badCap;
    badCap.initialize(badSegs, 0.15f);
    check(std::isnan(badCap.distance(0.0f, 0.0f, 0.0f)),
          "CapsuleBatch4 invalid segment rejects batch to NaN");

    // CompoundTerrainSdf: bit-exact eval4 vs evalScalar including lane-mask early-skip region.
    CompoundTerrainSdf scene;
    check(scene.initialize(-6.0f, 6.0f, 3), "CompoundTerrainSdf initialize");
    const float testX[9] = {-5.5f, -1.0f, 0.9f, 0.0f, 5.2f, 9.0f, -9.0f, 0.1f, -0.8f};
    const float testY[9] = { 0.5f,  0.6f, 0.4f, 0.9f, 2.0f, 5.0f,  5.0f, 0.2f,  1.4f};
    const float testZ[9] = {-5.1f,  0.4f, -0.3f, -1.4f, 5.1f, 9.0f, -9.0f, 0.1f, 0.3f};
    float outD[9];
    std::uint16_t outId[9];
    evalSdfPointsBatch4(testX, testY, testZ, 9, scene, outD, outId);
    for (int i = 0; i < 9; ++i) {
        float refD = 0.0f;
        std::uint16_t refId = 0;
        scene.evalScalar(testX[i], testY[i], testZ[i], refD, refId);
        check(sameFloatBits(outD[i], refD), "CompoundTerrainSdf eval4 dist bit-exact vs scalar");
        check(outId[i] == refId, "CompoundTerrainSdf eval4 surfaceId exact vs scalar");
    }

    // sphereTraceBatch4: hits ground/rock/pillar with finite unit normals.
    SdfRay rays[5];
    for (int i = 0; i < 5; ++i) {
        rays[i].origin[0] = -1.6f + 0.8f * static_cast<float>(i);
        rays[i].origin[1] = 4.0f;
        rays[i].origin[2] = (i == 2) ? -1.4f : 0.2f;
        rays[i].dir[0] = 0.0f;
        rays[i].dir[1] = -1.0f;
        rays[i].dir[2] = 0.0f;
    }
    SdfHit hits[5];
    sphereTraceBatch4(rays, 5, 0.0f, 20.0f, 64, 1.0e-3f, scene, hits);
    for (int i = 0; i < 5; ++i) {
        check(hits[i].hit, "sphereTraceBatch4 downward ray hits");
        const float nLen = std::sqrt(hits[i].normal[0] * hits[i].normal[0] +
                                     hits[i].normal[1] * hits[i].normal[1] +
                                     hits[i].normal[2] * hits[i].normal[2]);
        check(std::fabs(nLen - 1.0f) < 1.0e-4f, "sphereTraceBatch4 unit normal");
    }
}

void testHeightfieldBatch4BitExact() {
    using namespace mphys;
    using namespace mphys::det;

    HeightfieldCCD hf;
    check(hf.initialize(-4.0, -4.0, 0.5, 17, 17, [](double x, double z) {
        return 0.45 * static_cast<double>(sinScalar(static_cast<float>(x * 0.7))) *
               static_cast<double>(sinScalar(static_cast<float>(z * 0.6 + 1.5707963))) +
               0.05 * x;
    }), "HeightfieldCCD initialize");

    // 1. sampleHeightBatch with N = 1, 2, 3, 5, 7, 9 matches sampleHeight bit-for-bit.
    const float qx[9] = {-4.5f, -3.2f, -1.0f, 0.0f, 0.75f, 2.3f, 3.9f, 5.0f, std::numeric_limits<float>::quiet_NaN()};
    const float qz[9] = {-4.2f, -2.5f,  0.1f, 0.0f, 1.4f, -0.8f, 3.8f, 4.5f, 0.0f};
    const std::size_t sizes[] = {1, 2, 3, 5, 7, 9};
    for (std::size_t n : sizes) {
        std::vector<float> out(n, -123.0f);
        hf.sampleHeightBatch(qx, qz, n, out.data());
        for (std::size_t i = 0; i < n; ++i) {
            const float ref = hf.sampleHeight(static_cast<double>(qx[i]), static_cast<double>(qz[i]));
            check(sameFloatBits(out[i], ref), "HeightfieldCCD::sampleHeightBatch bit-exact vs scalar");
        }
    }

    // 2. queryBatch4 all-miss early skip (all 4 rays moving upward above maxHeight)
    const Vec3 skyOrig[4] = {{0.0, 5.0, 0.0}, {1.0, 6.0, 1.0}, {-2.0, 4.0, -2.0}, {2.0, 7.0, 2.0}};
    const Vec3 skyDir[4] = {{0.0, 1.0, 0.0}, {0.1, 1.0, 0.0}, {0.0, 0.5, 0.1}, {-0.1, 1.0, -0.1}};
    HeightfieldHit skyHits[4];
    HeightfieldQueryStats skyStats;
    const std::uint32_t skyMask = hf.queryBatch4(skyOrig, skyDir, 0.0f, 20.0f, skyHits, &skyStats);
    check(skyMask == 0u && skyStats.steps == 0u, "queryBatch4 SIMD early skip performs 0 DDA steps");

    // 3. queryBatchRays with N = 7 (mixed hits, misses, and non-finite ray) bit-exact vs scalar raycast
    const Vec3 origins[7] = {
        {-2.5, 3.0, -2.0},
        { 0.0, 2.5,  0.0},
        { 2.1, 3.5,  1.9},
        {10.0, 5.0, 10.0},
        {-1.2, 4.0,  2.4},
        { 0.5, 5.0, -0.5},
        {std::numeric_limits<double>::quiet_NaN(), 2.0, 0.0}
    };
    const Vec3 dirs[7] = {
        { 0.15, -1.0,  0.10},
        {-0.05, -1.0,  0.05},
        {-0.20, -1.0, -0.15},
        { 0.00,  1.0,  0.00},
        { 0.10, -1.0, -0.25},
        { 0.00,  1.0,  0.00},
        { 0.00, -1.0,  0.00}
    };
    HeightfieldHit batchHits[7];
    std::uint8_t batchFlags[7]{};
    hf.queryBatchRays(origins, dirs, 7, 0.0f, 20.0f, batchHits, batchFlags);

    for (int i = 0; i < 7; ++i) {
        HeightfieldHit refHit;
        const bool refOk = hf.raycast(origins[i], dirs[i], 0.0f, 20.0f, refHit);
        check((batchFlags[i] != 0) == refOk, "queryBatchRays hit flag matches scalar raycast");
        if (refOk) {
            check(sameFloatBits(batchHits[i].t, refHit.t), "queryBatchRays t bit-exact");
            check(sameFloatBits(batchHits[i].distance, refHit.distance), "queryBatchRays distance bit-exact");
            check(sameDoubleBits(batchHits[i].position.x, refHit.position.x) &&
                  sameDoubleBits(batchHits[i].position.y, refHit.position.y) &&
                  sameDoubleBits(batchHits[i].position.z, refHit.position.z),
                  "queryBatchRays position bit-exact");
            check(sameDoubleBits(batchHits[i].normal.x, refHit.normal.x) &&
                  sameDoubleBits(batchHits[i].normal.y, refHit.normal.y) &&
                  sameDoubleBits(batchHits[i].normal.z, refHit.normal.z),
                  "queryBatchRays normal bit-exact");
            check(batchHits[i].ix == refHit.ix && batchHits[i].iz == refHit.iz,
                  "queryBatchRays cell indices match");
        }
    }
}

void testZeroSteadyStateHeapAllocs() {
    using namespace mphys;
    using namespace mphys::det;

    // Pre-initialize all objects outside the allocation-counting window.
    Fbm2Table table;
    check(table.initialize(-6.0f, -6.0f, 6.0f, 6.0f, 3, 32768), "alloc test Fbm2Table init");
    CompoundTerrainSdf scene;
    check(scene.initialize(-6.0f, 6.0f, 3), "alloc test CompoundTerrainSdf init");
    HeightfieldCCD hf;
    check(hf.initialize(-4.0, -4.0, 0.5, 17, 17, [](double x, double z) {
        return 0.3 * static_cast<double>(sinScalar(static_cast<float>(x * 0.5 + z * 0.5)));
    }), "alloc test HeightfieldCCD init");

    float xs[16], ys[16], zs[16], outD[16], outH[16];
    for (int i = 0; i < 16; ++i) {
        xs[i] = -3.0f + 0.4f * static_cast<float>(i);
        ys[i] = 1.0f;
        zs[i] = -2.0f + 0.25f * static_cast<float>(i);
    }
    SdfRay rays[8];
    SdfHit sdfHits[8];
    Vec3 hfOrig[8], hfDir[8];
    HeightfieldHit hfHits[8];
    std::uint8_t hfFlags[8];
    for (int i = 0; i < 8; ++i) {
        rays[i].origin[0] = xs[i]; rays[i].origin[1] = 3.0f; rays[i].origin[2] = zs[i];
        rays[i].dir[0] = 0.0f; rays[i].dir[1] = -1.0f; rays[i].dir[2] = 0.0f;
        hfOrig[i] = Vec3{xs[i], 3.0, zs[i]};
        hfDir[i] = Vec3{0.0, -1.0, 0.0};
    }

    mphys_alloc::begin();
    volatile float sink = 0.0f;
    for (int iter = 0; iter < 16; ++iter) {
        const Float4 s4 = sin4(Float4::load(xs));
        const Float8 s8 = sin8(Float8::load(xs));
        const Float4 f4 = table.sample4(Float4::load(xs), Float4::load(zs));
        evalSdfPointsBatch4(xs, ys, zs, 15, scene, outD);
        sphereTraceBatch4(rays, 7, 0.0f, 15.0f, 48, 1.0e-3f, scene, sdfHits);
        hf.sampleHeightBatch(xs, zs, 15, outH);
        hf.queryBatchRays(hfOrig, hfDir, 7, 0.0f, 15.0f, hfHits, hfFlags);
        sink = sink + s4.lane(0) + s8.low().lane(0) + f4.lane(0) + outD[0] + outH[0];
    }
    mphys_alloc::end();

    const long long allocs = mphys_alloc::count.load();
    if (mphys_alloc::kAvailable) {
        check(allocs == 0, "0 steady-state heap allocations in det_simd + batch_sdf + HeightfieldCCD::queryBatch4");
    }
    (void)sink;
}

void runQuickBenchmark() {
    using namespace mphys::det;
    using Clock = std::chrono::steady_clock;

    constexpr int kCount = 4096;
    std::vector<float> x(kCount), y(kCount), out(kCount);
    for (int i = 0; i < kCount; ++i) {
        x[i] = -3.5f + 7.0f * (static_cast<float>(i % 64) / 63.0f);
        y[i] = -3.5f + 7.0f * (static_cast<float>(i / 64) / 63.0f);
    }

    Fbm2Table tbl;
    tbl.initialize(-4.0f, -4.0f, 4.0f, 4.0f, 3, 16384);

    auto timeMs = [](auto&& fn) -> double {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    constexpr int kRounds = 20;
    const double sinScalarMs = timeMs([&] {
        for (int r = 0; r < kRounds; ++r)
            for (int i = 0; i < kCount; ++i) out[i] = sinScalar(x[i] * 25.0f);
    });
    const double sin4Ms = timeMs([&] {
        for (int r = 0; r < kRounds; ++r)
            for (int i = 0; i < kCount; i += 4)
                sin4(Float4::load(x.data() + i) * Float4::splat(25.0f)).store(out.data() + i);
    });
    const double fbmScalarMs = timeMs([&] {
        for (int r = 0; r < kRounds; ++r)
            for (int i = 0; i < kCount; ++i) out[i] = fbm2Scalar(x[i], y[i], 3);
    });
    const double fbmTable4Ms = timeMs([&] {
        for (int r = 0; r < kRounds; ++r)
            for (int i = 0; i < kCount; i += 4)
                tbl.sample4(Float4::load(x.data() + i), Float4::load(y.data() + i)).store(out.data() + i);
    });

    std::printf("BENCH [%s] sinScalar=%.3fms sin4=%.3fms (%.2fx) | fbm2Scalar=%.3fms Fbm2Table4=%.3fms (%.2fx)\n",
                backendName(),
                sinScalarMs, sin4Ms, sin4Ms > 0.0 ? sinScalarMs / sin4Ms : 0.0,
                fbmScalarMs, fbmTable4Ms, fbmTable4Ms > 0.0 ? fbmScalarMs / fbmTable4Ms : 0.0);
}

} // namespace

int main(int argc, char** argv) {
    testFloatToInt32Saturation();
    testSinBitExactAndAccuracy();
    testFbm2TableDeterminismAndBounds();
    testTailLanePadding();
    testBatchSdfPrimitivesAndTracing();
    testHeightfieldBatch4BitExact();
    testZeroSteadyStateHeapAllocs();

    const std::uint64_t hSimd = mphys::det::hashDetSimdRegression();
    const std::uint64_t hSdf = mphys::det::hashBatchSdfRegression();
    std::printf("BACKEND=%s DET_SIMD_HASH=%016" PRIx64 " BATCH_SDF_HASH=%016" PRIx64 "\n",
                mphys::det::backendName(), hSimd, hSdf);

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        runQuickBenchmark();
    }

    if (gFail > 0) {
        std::cerr << "test_det_simd: " << gFail << " failures\n";
        return 1;
    }
    std::cout << "test_det_simd: ALL PASSED\n";
    return 0;
}
