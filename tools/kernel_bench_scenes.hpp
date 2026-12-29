#pragma once

// Fixed, immutable simulation kernel benchmark scenes for mobile-physics-lab.
//
// Benchmark protocol & immutable scene convention ported from symplect3d
// (https://github.com/tuzuminami/symplect3d), PR #72 (commit 13f59e6),
// examples/kernel_bench.rs.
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
//
// IMMUTABLE SCENE CONVENTION:
//   Once committed, existing kernel names, parameters, and initial states MUST NOT be
//   modified so that timings and 64-bit state hashes remain comparable across commits.
//   To add new benchmark coverage, append a new kernel entry instead of editing old ones.

#include "mphys/banded_xpbd.hpp"
#include "mphys/cloth_untangle.hpp"
#include "mphys/falling_leaf.hpp"
#include "mphys/fiber_drag.hpp"
#include "mphys/batch_sdf.hpp"
#include "mphys/det_simd.hpp"
#include "mphys/heightfield_ccd.hpp"
#include "mphys/pbmpm2d.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/shallow_water.hpp"
#include "mphys/snapshot.hpp"
#include "mphys/softbody.hpp"
#include "mphys/softbody_plasticity.hpp"
#include "mphys/water_caustics.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace mphys_bench {

// Times ONLY the stepping phase of a kernel (excludes scene setup and final hashing).
// Optional hooks (beforeLoop / afterLoop) let tests instrument steady-state allocations
// around the stepping loop without duplicating scene setup.
struct StepClock {
    using Hook = void (*)(void*);

    int steps = 1;
    int threads = 1;
    std::size_t updates = 0;
    std::vector<double> stepTimesMs;
    Hook beforeSteps = nullptr;
    Hook afterSteps = nullptr;
    void* hookUser = nullptr;

    template <class Fn>
    void run(std::size_t updatesPerStep, Fn&& stepFn) {
        updates = updatesPerStep;
        stepTimesMs.reserve(stepTimesMs.size() + static_cast<std::size_t>(steps));
        if (beforeSteps) beforeSteps(hookUser);
        for (int i = 0; i < steps; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            stepFn(i);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            stepTimesMs.push_back(ms);
        }
        if (afterSteps) afterSteps(hookUser);
    }
};

struct KernelDef {
    const char* name;
    const char* unit;
    int defaultSteps;
    bool multiThreaded;
    std::uint64_t (*run)(StepClock& clock);
};

namespace detail {

inline std::unique_ptr<mphys::WorkerPool> makePool(int threads) {
    if (threads <= 1) return nullptr;
    mphys::WorkerPoolConfig wcfg;
    wcfg.threads = threads;
    wcfg.minParallelItems = 1;
    wcfg.adaptive = false;
    return std::make_unique<mphys::WorkerPool>(wcfg);
}

inline std::uint32_t lcgNext(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

inline float lcgUnit(std::uint32_t& state) {
    return static_cast<float>(lcgNext(state) >> 8) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
// 1. banded_cloth: 32x32 BandedClothSim under gusty wind (multi-threaded)
// ---------------------------------------------------------------------------
inline std::uint64_t runBandedCloth(StepClock& clock) {
    mphys::BandedClothConfig cfg;
    cfg.rows = 32;
    cfg.cols = 32;
    cfg.width = 1.0f;
    cfg.height = 1.0f;
    cfg.substeps = 4;
    cfg.pinTopRow = true;
    cfg.hangVertical = true;
    cfg.originY = 1.2f;
    cfg.useNeon = true;

    mphys::BandedClothSim sim(cfg);
    auto pool = makePool(clock.threads);
    sim.setWorkerPool(pool.get());

    mphys::WindField3D wind(1.6f, 0.15f, 0.85f);
    wind.setCallback([](float x, float y, float z, float t, float& wx, float& wy, float& wz) {
        const float g = 0.7f * std::sin(3.7699112f * t + 1.1f * x + 0.7f * y);
        wx = g;
        wy = 0.15f * std::cos(2.5f * t + z);
        wz = 0.5f * g;
    });
    sim.setWindField(wind, 1.1f, 1.2f);

    constexpr float kDt = 1.0f / 60.0f;
    const std::size_t verts = static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.cols);
    clock.run(verts, [&](int) { sim.step(kDt); });
    return sim.stateHash();
}

// ---------------------------------------------------------------------------
// 2. banded_strand: 32x32 BandedStrandSim with Reynolds fiber drag (multi-threaded)
// ---------------------------------------------------------------------------
inline std::uint64_t runBandedStrand(StepClock& clock) {
    mphys::BandedStrandConfig cfg;
    cfg.count = 32;
    cfg.nodes = 32;
    cfg.length = 0.6f;
    cfg.fiber = mphys::BandedFiber::thread();
    cfg.substeps = 4;
    cfg.pinRoots = true;
    cfg.hangVertical = true;
    cfg.rootSpacing = 0.015f;
    cfg.rootY = 1.0f;
    cfg.useNeon = true;

    mphys::BandedStrandSim sim(cfg);
    auto pool = makePool(clock.threads);
    sim.setWorkerPool(pool.get());

    mphys::WindField3D wind(1.4f, 0.0f, 0.5f);
    wind.setCallback([](float x, float y, float, float t, float& wx, float& wy, float& wz) {
        const float g = 0.6f * std::sin(3.1415926f * t + 1.3f * x);
        wx = g;
        wy = 0.1f * std::sin(2.0f * t + y);
        wz = 0.4f * g;
    });
    sim.enableFiberDrag(wind, mphys::FiberAir{});

    constexpr float kDt = 1.0f / 60.0f;
    const std::size_t verts = static_cast<std::size_t>(cfg.count) * static_cast<std::size_t>(cfg.nodes);
    clock.run(verts, [&](int) { sim.step(kDt); });
    return sim.stateHash();
}

// ---------------------------------------------------------------------------
// 3. falling_leaves: 128 6-DoF aerodynamic maple leaves (multi-threaded)
// ---------------------------------------------------------------------------
inline std::uint64_t runFallingLeaves(StepClock& clock) {
    constexpr int kLeaves = 128;
    mphys::FallingLeaves sim(mphys::LeafSpec::maple(), 256);
    auto pool = makePool(clock.threads);
    sim.setWorkerPool(pool.get());

    mphys::LeafWindField wind;
    wind.base = {0.8, 0.0, 0.3};
    wind.gustAmplitude = 0.45f;
    wind.gustFrequency = 0.35f;
    wind.turbulence = 0.35f;
    wind.turbulenceScale = 1.2f;
    sim.setWind(wind);

    mphys::LeafBounds bounds;
    bounds.groundEnabled = true;
    bounds.groundNormal = {0.0, 1.0, 0.0};
    bounds.groundOffset = 0.0f;
    sim.setBounds(bounds);

    std::uint32_t rng = 0x51A7C0DEu;
    for (int i = 0; i < kLeaves; ++i) {
        const double x = -1.5 + 3.0 * static_cast<double>(lcgUnit(rng));
        const double y = 0.8 + 2.2 * static_cast<double>(lcgUnit(rng));
        const double z = -1.5 + 3.0 * static_cast<double>(lcgUnit(rng));
        const double vx = -0.3 + 0.6 * static_cast<double>(lcgUnit(rng));
        const double vy = -0.2 * static_cast<double>(lcgUnit(rng));
        const double vz = -0.3 + 0.6 * static_cast<double>(lcgUnit(rng));
        const double ax = -0.8 + 1.6 * static_cast<double>(lcgUnit(rng));
        const double ay = -0.8 + 1.6 * static_cast<double>(lcgUnit(rng));
        const double az = -0.8 + 1.6 * static_cast<double>(lcgUnit(rng));
        const double angle = 0.2 + 2.5 * static_cast<double>(lcgUnit(rng));
        const mphys::Vec3 axis = mphys::Vec3{ax, ay + 1.2, az}.normalized();
        const mphys::Quat q = mphys::Quat::fromAxisAngle(axis, angle);
        const float size = 0.8f + 0.4f * lcgUnit(rng);
        const mphys::Vec3 spin{
            -2.0 + 4.0 * static_cast<double>(lcgUnit(rng)),
            -2.0 + 4.0 * static_cast<double>(lcgUnit(rng)),
            -2.0 + 4.0 * static_cast<double>(lcgUnit(rng)),
        };
        sim.add({x, y, z}, {vx, vy, vz}, q, size, spin);
    }

    mphys::LeafStep stepCfg;
    stepCfg.dt = 1.0f / 60.0f;
    stepCfg.substeps = 4;
    clock.run(static_cast<std::size_t>(kLeaves), [&](int) { (void)sim.step(stepCfg); });
    return sim.stateHash();
}

// ---------------------------------------------------------------------------
// 4. shallow_water: 64x64 ShallowWater2D finite-volume grid (single-threaded)
// ---------------------------------------------------------------------------
inline std::uint64_t runShallowWater(StepClock& clock) {
    mphys::ShallowWaterConfig cfg;
    cfg.nx = 64;
    cfg.ny = 64;
    cfg.dx = 0.1;
    cfg.gravity = 9.81;
    cfg.baseHeight = 1.0;
    cfg.damping = 0.998;

    mphys::ShallowWater2D sim(cfg);
    sim.addDrop(20, 24, 4.5, 0.28);
    sim.addDrop(44, 38, 3.5, -0.18);

    constexpr double kDt = 0.008;
    const std::size_t cells = static_cast<std::size_t>(cfg.nx) * static_cast<std::size_t>(cfg.ny);
    clock.run(cells, [&](int) { sim.step(kDt); });
    return sim.stateHash();
}

// ---------------------------------------------------------------------------
// 5. pbmpm2d: 48x48 multi-material PB-MPM 2D (Liquid + Elastic + Sand)
// ---------------------------------------------------------------------------
inline std::uint64_t runPbMpm2D(StepClock& clock) {
    mphys::PbMpm2DParams params;
    params.gridX = 48;
    params.gridY = 48;
    params.maxParticles = 2048;
    params.iterations = 3;
    params.substeps = 1;

    mphys::PbMpm2D sim;
    (void)sim.initialize(params);
    (void)sim.addBlock(8.0f, 18.0f, 18.0f, 28.0f, mphys::PbMpmMaterial::Liquid, 0.55f);
    (void)sim.addBlock(20.0f, 22.0f, 28.0f, 30.0f, mphys::PbMpmMaterial::Elastic, 0.55f);
    (void)sim.addBlock(30.0f, 18.0f, 39.0f, 27.0f, mphys::PbMpmMaterial::Sand, 0.55f);

    mphys::PbMpmCollider2D ball;
    ball.shape = mphys::PbMpmShape::Circle;
    ball.cx = 24.0f;
    ball.cy = 10.0f;
    ball.radius = 4.0f;
    (void)sim.addCollider(ball);

    constexpr float kDt = 1.0f / 60.0f;
    const std::size_t n = static_cast<std::size_t>(sim.particleCount());
    clock.run(n, [&](int) { sim.step(kDt); });

    std::uint64_t h = mphys::kFnv1a64Offset;
    mphys::hashU32(h, static_cast<std::uint32_t>(sim.particleCount()));
    for (int i = 0; i < sim.particleCount(); ++i) {
        mphys::hashF32(h, sim.positionX(i));
        mphys::hashF32(h, sim.positionY(i));
        mphys::hashF32(h, sim.displacementX(i));
        mphys::hashF32(h, sim.displacementY(i));
        mphys::hashF32(h, sim.liquidDensity(i));
        mphys::hashF32(h, sim.logJp(i));
        float F[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        sim.deformationGradient(i, F);
        for (int k = 0; k < 4; ++k) mphys::hashF32(h, F[k]);
    }
    return h;
}

// ---------------------------------------------------------------------------
// 6. heightfield_ccd: 64x64 dynamic heightfield + 256 raycasts + 256 CCD sweeps
// ---------------------------------------------------------------------------
inline std::uint64_t runHeightfieldCCD(StepClock& clock) {
    constexpr int kNx = 64;
    constexpr int kNz = 64;
    constexpr double kOriginX = -3.2;
    constexpr double kOriginZ = -3.2;
    constexpr double kCell = 0.1;

    std::vector<float> heights(static_cast<std::size_t>(kNx * kNz), 0.0f);
    auto fillWave = [&](double phase) {
        for (int j = 0; j < kNz; ++j) {
            const double z = kOriginZ + j * kCell;
            for (int i = 0; i < kNx; ++i) {
                const double x = kOriginX + i * kCell;
                const double h = 0.25 * std::sin(1.4 * x + phase) * std::cos(1.1 * z - 0.7 * phase)
                               + 0.12 * std::sin(2.7 * (x + z) + 1.3 * phase);
                heights[static_cast<std::size_t>(j) * kNx + static_cast<std::size_t>(i)] =
                    static_cast<float>(h);
            }
        }
    };
    fillWave(0.0);

    mphys::HeightfieldCCD field;
    (void)field.initialize(kOriginX, kOriginZ, kCell, kNx, kNz, heights.data());

    struct Ray { mphys::Vec3 o; mphys::Vec3 d; };
    struct Seg { mphys::Vec3 p0; mphys::Vec3 p1; float r; };
    constexpr int kRays = 256;
    constexpr int kSegs = 256;
    std::vector<Ray> rays;
    std::vector<Seg> segs;
    rays.reserve(kRays);
    segs.reserve(kSegs);

    std::uint32_t rng = 0xC0FFEE17u;
    for (int i = 0; i < kRays; ++i) {
        const double ox = -2.8 + 5.6 * static_cast<double>(lcgUnit(rng));
        const double oz = -2.8 + 5.6 * static_cast<double>(lcgUnit(rng));
        const double oy = 1.2 + 1.0 * static_cast<double>(lcgUnit(rng));
        const double dx = -0.6 + 1.2 * static_cast<double>(lcgUnit(rng));
        const double dz = -0.6 + 1.2 * static_cast<double>(lcgUnit(rng));
        const mphys::Vec3 dir = mphys::Vec3{dx, -1.0, dz}.normalized();
        rays.push_back({{ox, oy, oz}, dir});
    }
    for (int i = 0; i < kSegs; ++i) {
        const double x0 = -2.6 + 5.2 * static_cast<double>(lcgUnit(rng));
        const double z0 = -2.6 + 5.2 * static_cast<double>(lcgUnit(rng));
        const double y0 = 0.6 + 0.8 * static_cast<double>(lcgUnit(rng));
        const double dx = -0.5 + 1.0 * static_cast<double>(lcgUnit(rng));
        const double dz = -0.5 + 1.0 * static_cast<double>(lcgUnit(rng));
        const float r = 0.03f + 0.04f * lcgUnit(rng);
        segs.push_back({{x0, y0, z0}, {x0 + dx, -0.6, z0 + dz}, r});
    }

    std::uint64_t accHash = mphys::kFnv1a64Offset;
    clock.run(static_cast<std::size_t>(kRays + kSegs), [&](int stepIdx) {
        fillWave(0.15 * static_cast<double>(stepIdx + 1));
        (void)field.updateHeights(heights.data(), heights.size());
        mphys::HeightfieldHit hit;
        for (const auto& r : rays) {
            const bool ok = field.raycast(r.o, r.d, 0.0f, 12.0f, hit);
            mphys::hashU32(accHash, ok ? 1u : 0u);
            if (ok) {
                mphys::hashF32(accHash, hit.t);
                mphys::hashU32(accHash, static_cast<std::uint32_t>(hit.ix));
                mphys::hashU32(accHash, static_cast<std::uint32_t>(hit.iz));
                mphys::hashF64(accHash, hit.normal.x);
                mphys::hashF64(accHash, hit.normal.y);
                mphys::hashF64(accHash, hit.normal.z);
            }
        }
        for (const auto& s : segs) {
            const bool ok = field.segmentCCD(s.p0, s.p1, s.r, hit);
            mphys::hashU32(accHash, ok ? 1u : 0u);
            if (ok) {
                mphys::hashF32(accHash, hit.t);
                mphys::hashU32(accHash, static_cast<std::uint32_t>(hit.ix));
                mphys::hashU32(accHash, static_cast<std::uint32_t>(hit.iz));
                mphys::hashF64(accHash, hit.surfacePoint.y);
            }
        }
    });
    return accHash;
}

// ---------------------------------------------------------------------------
// 7. water_caustics: WaterSurfaceExport + CausticsFieldCPU (multi-threaded)
// ---------------------------------------------------------------------------
inline std::uint64_t runWaterCaustics(StepClock& clock) {
    constexpr int kNx = 48;
    constexpr int kNz = 48;
    constexpr double kOriginX = -1.2;
    constexpr double kOriginZ = -1.2;
    constexpr double kCell = 0.05;

    std::vector<float> heights(static_cast<std::size_t>(kNx * kNz), 0.0f);
    auto fillWave = [&](double phase) {
        for (int j = 0; j < kNz; ++j) {
            const double z = kOriginZ + j * kCell;
            for (int i = 0; i < kNx; ++i) {
                const double x = kOriginX + i * kCell;
                const double h = 0.025 * std::sin(5.0 * x + phase) * std::cos(4.2 * z - 0.8 * phase)
                               + 0.012 * std::sin(8.5 * x - 6.0 * z + 1.4 * phase);
                heights[static_cast<std::size_t>(j) * kNx + static_cast<std::size_t>(i)] =
                    static_cast<float>(h);
            }
        }
    };
    fillWave(0.0);

    mphys::HeightfieldCCD field;
    (void)field.initialize(kOriginX, kOriginZ, kCell, kNx, kNz, heights.data());

    mphys::WaterSurfaceExport exporter;
    (void)exporter.bindHeightfield(field);
    exporter.setConstantBed(-0.45f);
    (void)exporter.refresh();

    mphys::CausticsConfig ccfg;
    ccfg.originX = -0.96;
    ccfg.originZ = -0.96;
    ccfg.cellSize = 0.03;
    ccfg.width = 64;
    ccfg.depth = 64;
    ccfg.ior = 1.333f;
    ccfg.sunDirection = {0.22, 1.0, 0.14};
    ccfg.threads = clock.threads;
    ccfg.maxBands = 64;

    mphys::CausticsFieldCPU caustics;
    (void)caustics.configure(ccfg);
    // Warm up the calm baseline once during setup so timed steps measure steady-state wavy frames.
    (void)caustics.evaluate(exporter.view(), clock.threads);

    const std::size_t cells = static_cast<std::size_t>(ccfg.width) * static_cast<std::size_t>(ccfg.depth);
    clock.run(cells, [&](int stepIdx) {
        fillWave(0.18 * static_cast<double>(stepIdx + 1));
        (void)field.updateHeights(heights.data(), heights.size());
        (void)exporter.refresh();
        (void)caustics.evaluate(exporter.view(), clock.threads);
    });

    std::uint64_t h = mphys::kFnv1a64Offset;
    const auto view = caustics.view();
    mphys::hashU32(h, static_cast<std::uint32_t>(view.width));
    mphys::hashU32(h, static_cast<std::uint32_t>(view.depth));
    mphys::hashF32(h, view.minVal);
    mphys::hashF32(h, view.maxVal);
    mphys::hashF32(h, caustics.meanLevel());
    for (float v : caustics.intensity()) {
        mphys::hashF32(h, v);
    }
    return h;
}

// ---------------------------------------------------------------------------
// 8. softbody_plasticity: 320-tet XPBDTetSoftBody with P5 plasticity
// ---------------------------------------------------------------------------
inline std::uint64_t runSoftbodyPlasticity(StepClock& clock) {
    const mphys::TetMesh3D mesh =
        mphys::makeTetCubeMesh(4, 4, 4, 0.6, mphys::Vec3{-0.3, 0.45, -0.3}, 2.0);
    mphys::XPBDTetSoftBody sim(mesh, 2e-4, 1e-5, 0.0);

    mphys::SoftBodyPlasticityParams pparams;
    pparams.yieldThreshold = 0.05;
    pparams.hardening = 0.1;
    pparams.plasticityRatio = 0.85;
    sim.enablePlasticity(pparams);

    for (auto& v : sim.mutableVelocities()) {
        v = mphys::Vec3{0.4, -4.5, -0.25};
    }

    constexpr double kDt = 1.0 / 60.0;
    const std::size_t tets = mesh.tets.size();
    clock.run(tets, [&](int) { sim.step(kDt, 4, 4, -9.81); });

    std::uint64_t h = mphys::kFnv1a64Offset;
    for (const auto& p : sim.positions()) {
        mphys::hashF64(h, p.x);
        mphys::hashF64(h, p.y);
        mphys::hashF64(h, p.z);
    }
    for (const auto& v : sim.velocities()) {
        mphys::hashF64(h, v.x);
        mphys::hashF64(h, v.y);
        mphys::hashF64(h, v.z);
    }
    mphys::hashF64(h, sim.maxAccumulatedPlasticStrain());
    mphys::hashF64(h, sim.maxEdgeRestChange());
    return h;
}

// ---------------------------------------------------------------------------
// 9. cloth_untangle: 16x16 BandedClothSim with P6 GIA untangle (multi-threaded)
// ---------------------------------------------------------------------------
inline std::uint64_t runClothUntangle(StepClock& clock) {
    mphys::BandedClothConfig cfg;
    cfg.rows = 16;
    cfg.cols = 16;
    cfg.width = 0.8f;
    cfg.height = 0.8f;
    cfg.substeps = 4;
    cfg.pinTopRow = false;
    cfg.hangVertical = false;
    cfg.originY = 1.0f;
    cfg.useNeon = true;

    mphys::BandedClothSim sim(cfg);
    auto pool = makePool(clock.threads);
    sim.setWorkerPool(pool.get());

    // Pin two corners and add a smooth fold + gusty wind so GIA untangling runs every step.
    sim.pin(0, 0);
    sim.pin(0, cfg.cols - 1);
    for (int r = 0; r < cfg.rows; ++r) {
        for (int c = 0; c < cfg.cols; ++c) {
            const float u = static_cast<float>(c) / static_cast<float>(cfg.cols - 1);
            const float v = static_cast<float>(r) / static_cast<float>(cfg.rows - 1);
            const float x = (u - 0.5f) * cfg.width;
            const float z = (v - 0.5f) * cfg.height * (1.0f - 0.35f * v);
            const float y = cfg.originY + 0.06f * std::sin(6.2831853f * u) * std::sin(3.1415926f * v);
            sim.setPosition(r, c, x, y, z);
        }
    }

    mphys::WindField3D wind(0.9f, 0.3f, -1.2f);
    wind.setCallback([](float x, float, float z, float t, float& wx, float& wy, float& wz) {
        const float g = 0.5f * std::sin(4.3982297f * t + 1.5f * (x - z));
        wx = g;
        wy = 0.2f * g;
        wz = -0.6f * g;
    });
    sim.setWindField(wind, 1.1f, 1.2f);
    sim.enableSelfIntersectionUntangle(mphys::ClothUntangleParams{});

    constexpr float kDt = 1.0f / 60.0f;
    const std::size_t verts = static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.cols);
    clock.run(verts, [&](int) { sim.step(kDt); });
    return sim.stateHash();
}


// ---------------------------------------------------------------------------
// 10. batch_sdf_simd: S10 4-lane bit-exact SIMD + CompoundTerrainSdf + HeightfieldCCD::queryBatch4
// ---------------------------------------------------------------------------
inline std::uint64_t runBatchSdfSimd(StepClock& clock) {
    mphys::det::CompoundTerrainSdf scene;
    (void)scene.initialize(-6.0f, 6.0f, 3);

    mphys::HeightfieldCCD hf;
    (void)hf.initialize(-4.0, -4.0, 0.5, 17, 17, [](double x, double z) {
        return 0.4 * static_cast<double>(mphys::det::sinScalar(static_cast<float>(x * 0.7))) *
               static_cast<double>(mphys::det::sinScalar(static_cast<float>(z * 0.6 + 1.5707963)));
    });

    constexpr std::size_t kRays = 256;
    std::vector<mphys::det::SdfRay> rays(kRays);
    std::vector<mphys::det::SdfHit> sdfHits(kRays);
    std::vector<mphys::Vec3> hfOrig(kRays), hfDir(kRays);
    std::vector<mphys::HeightfieldHit> hfHits(kRays);
    std::vector<std::uint8_t> hfFlags(kRays, 0);

    std::uint32_t rng = 0x510BAD01u;
    for (std::size_t i = 0; i < kRays; ++i) {
        const float ox = -3.2f + 6.4f * lcgUnit(rng);
        const float oz = -3.2f + 6.4f * lcgUnit(rng);
        const float oy = 2.4f + 1.5f * lcgUnit(rng);
        const float dx = -0.25f + 0.5f * lcgUnit(rng);
        const float dz = -0.25f + 0.5f * lcgUnit(rng);
        const float dy = -1.0f;
        const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
        rays[i].origin[0] = ox; rays[i].origin[1] = oy; rays[i].origin[2] = oz;
        rays[i].dir[0] = dx * inv; rays[i].dir[1] = dy * inv; rays[i].dir[2] = dz * inv;
        hfOrig[i] = mphys::Vec3{ox, oy, oz};
        hfDir[i] = mphys::Vec3{dx * inv, dy * inv, dz * inv};
    }

    std::uint64_t accHash = mphys::kFnv1a64Offset;
    clock.run(kRays * 2, [&](int) {
        mphys::det::sphereTraceBatch4(rays.data(), kRays, 0.0f, 18.0f, 48, 1.0e-3f, scene, sdfHits.data());
        hf.queryBatchRays(hfOrig.data(), hfDir.data(), kRays, 0.0f, 18.0f, hfHits.data(), hfFlags.data());
        for (std::size_t i = 0; i < kRays; ++i) {
            mphys::det::hashSdfHit(accHash, sdfHits[i]);
            mphys::det::hashHeightfieldHit(accHash, hfHits[i], hfFlags[i] != 0);
        }
    });
    return accHash;
}

} // namespace detail

inline const std::vector<KernelDef>& allKernels() {
    static const std::vector<KernelDef> kKernels = {
        {"banded_cloth",        "vertex",   40, true,  &detail::runBandedCloth},
        {"banded_strand",       "vertex",   50, true,  &detail::runBandedStrand},
        {"falling_leaves",      "leaf",     60, true,  &detail::runFallingLeaves},
        {"shallow_water",       "cell",     60, false, &detail::runShallowWater},
        {"pbmpm2d",             "particle", 40, false, &detail::runPbMpm2D},
        {"heightfield_ccd",     "query",    40, false, &detail::runHeightfieldCCD},
        {"water_caustics",      "cell",     30, true,  &detail::runWaterCaustics},
        {"softbody_plasticity", "tet",      50, false, &detail::runSoftbodyPlasticity},
        {"cloth_untangle",      "vertex",   30, true,  &detail::runClothUntangle},
        {"batch_sdf_simd",      "query",    40, false, &detail::runBatchSdfSimd},
    };
    return kKernels;
}

inline const KernelDef* findKernel(const char* name) {
    for (const auto& k : allKernels()) {
        const char* a = k.name;
        const char* b = name;
        while (*a && *b && *a == *b) { ++a; ++b; }
        if (*a == '\0' && *b == '\0') return &k;
    }
    return nullptr;
}

} // namespace mphys_bench
