#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mphys {

#if defined(__ARM_NEON) || defined(__aarch64__)
constexpr bool kHasArmNeon = true;
#else
constexpr bool kHasArmNeon = false;
#endif

// 16-byte friendly Structure-of-Arrays (SoA) particle buffer for mobile SIMD.
// Arrays are padded to a multiple of 4 with static (invM = 0) dummy lanes.
struct ParticleSoA {
    int count = 0;
    int paddedCount = 0;

    std::vector<float> px, py, pz;
    std::vector<float> prevX, prevY, prevZ;
    std::vector<float> vx, vy, vz;
    std::vector<float> invM;

    void resize(int n);
};

// Graph-colored independent XPBD distance constraint batch (no shared vertex within a batch).
struct DistBatchSoA {
    int count = 0;
    int paddedCount = 0;

    std::vector<int32_t> idxI;
    std::vector<int32_t> idxJ;
    std::vector<float> restLen;
    std::vector<float> compliance;
    std::vector<float> lambda;

    void add(int32_t i, int32_t j, float rest, float comp);
    void finalizePadding(int dummyVertexIdx);
    void resetLambdas();
};

struct Capsule3Df {
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    float bx = 0.0f, by = 1.0f, bz = 0.0f;
    float radius = 0.2f;
};

// 1. Batch Symplectic Euler prediction (4 particles / NEON lane)
void predictPositionsScalar(ParticleSoA& p, float accelX, float accelY, float accelZ,
                            float damping, float dt);
void predictPositionsNeon(ParticleSoA& p, float accelX, float accelY, float accelZ,
                          float damping, float dt);

// 2. Batch XPBD velocity update v = (p - prevP) / dt
void updateVelocitiesScalar(ParticleSoA& p, float dt);
void updateVelocitiesNeon(ParticleSoA& p, float dt);

// 3. Batch XPBD Distance Constraints (4 independent constraints / NEON lane,
//    using vrsqrteq_f32 + 1 Newton-Raphson vrsqrtsq_f32 refinement)
void solveDistanceBatchScalar(ParticleSoA& p, DistBatchSoA& batch, float invDt2);
void solveDistanceBatchNeon(ParticleSoA& p, DistBatchSoA& batch, float invDt2);

// 4. Batch Capsule Proxy Collision Push-Out (4 vertices / NEON lane)
void solveCapsulePushoutScalar(ParticleSoA& p, const Capsule3Df& cap);
void solveCapsulePushoutNeon(ParticleSoA& p, const Capsule3Df& cap);

// Unified dispatch helpers
inline void predictPositions(ParticleSoA& p, float ax, float ay, float az,
                             float damping, float dt, bool useNeon = true) {
    if (useNeon) predictPositionsNeon(p, ax, ay, az, damping, dt);
    else         predictPositionsScalar(p, ax, ay, az, damping, dt);
}

inline void updateVelocities(ParticleSoA& p, float dt, bool useNeon = true) {
    if (useNeon) updateVelocitiesNeon(p, dt);
    else         updateVelocitiesScalar(p, dt);
}

inline void solveDistanceBatch(ParticleSoA& p, DistBatchSoA& batch, float invDt2, bool useNeon = true) {
    if (useNeon) solveDistanceBatchNeon(p, batch, invDt2);
    else         solveDistanceBatchScalar(p, batch, invDt2);
}

inline void solveCapsulePushout(ParticleSoA& p, const Capsule3Df& cap, bool useNeon = true) {
    if (useNeon) solveCapsulePushoutNeon(p, cap);
    else         solveCapsulePushoutScalar(p, cap);
}

} // namespace mphys
