#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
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

// ============================================================================
// 16-byte aligned single-allocation SoA storage.
// Every lane is a contiguous float array padded to a multiple of 4 elements,
// so each lane starts on a 16-byte boundary and no per-element padding exists.
// ============================================================================
class SoAStorage {
public:
    SoAStorage() = default;
    ~SoAStorage() { release(); }
    SoAStorage(const SoAStorage&) = delete;
    SoAStorage& operator=(const SoAStorage&) = delete;
    SoAStorage(SoAStorage&& o) noexcept { swapWith(o); }
    SoAStorage& operator=(SoAStorage&& o) noexcept {
        if (this != &o) { release(); swapWith(o); }
        return *this;
    }

    void allocate(int lanes, int padded) {
        release();
        lanes_ = lanes;
        stride_ = padded;
        const size_t n = static_cast<size_t>(lanes) * static_cast<size_t>(padded);
        if (n == 0) return;
        data_ = static_cast<float*>(::operator new(n * sizeof(float), std::align_val_t(16)));
        for (size_t i = 0; i < n; ++i) data_[i] = 0.0f;
    }
    float* lane(int i) { return data_ ? data_ + static_cast<size_t>(i) * static_cast<size_t>(stride_) : nullptr; }
    size_t bytes() const { return static_cast<size_t>(lanes_) * static_cast<size_t>(stride_) * sizeof(float); }
    bool aligned16() const { return (reinterpret_cast<std::uintptr_t>(data_) & 15u) == 0; }

private:
    void release() {
        if (data_) ::operator delete(data_, std::align_val_t(16));
        data_ = nullptr; lanes_ = 0; stride_ = 0;
    }
    void swapWith(SoAStorage& o) {
        std::swap(data_, o.data_); std::swap(lanes_, o.lanes_); std::swap(stride_, o.stride_);
    }
    float* data_ = nullptr;
    int lanes_ = 0;
    int stride_ = 0;
};

// 2D rigid-body hot state. `active` is 1 for dynamic awake bodies and 0 otherwise.
struct RigidBodySoA2D {
    int count = 0;
    int paddedCount = 0;
    float *x = nullptr, *y = nullptr, *th = nullptr;
    float *vx = nullptr, *vy = nullptr, *w = nullptr;
    float *invM = nullptr, *invI = nullptr;
    float *hx = nullptr, *hy = nullptr;
    float *cosT = nullptr, *sinT = nullptr;
    float *minX = nullptr, *minY = nullptr, *maxX = nullptr, *maxY = nullptr;
    float *active = nullptr;

    void resize(int n);
    size_t bytes() const { return storage_.bytes(); }
    bool aligned16() const { return storage_.aligned16(); }
private:
    SoAStorage storage_;
};

// 3D cloth particle state. Padded lanes are static dummies (invM = 0).
struct ClothParticleSoA {
    int count = 0;
    int paddedCount = 0;
    float *px = nullptr, *py = nullptr, *pz = nullptr;
    float *prevX = nullptr, *prevY = nullptr, *prevZ = nullptr;
    float *vx = nullptr, *vy = nullptr, *vz = nullptr;
    float *invM = nullptr;

    void resize(int n);
    size_t bytes() const { return storage_.bytes(); }
    bool aligned16() const { return storage_.aligned16(); }
private:
    SoAStorage storage_;
};

// Graph-colored XPBD distance constraints in aligned SoA form.
struct ClothConstraintSoA {
    int count = 0;
    int paddedCount = 0;
    int32_t *idxI = nullptr, *idxJ = nullptr;
    float *restLen = nullptr, *compliance = nullptr, *lambda = nullptr;

    void build(const std::vector<int32_t>& i, const std::vector<int32_t>& j,
               const std::vector<float>& rest, const std::vector<float>& comp, int32_t dummyVertex);
    void resetLambdas();
    size_t bytes() const { return storage_.bytes() + indexBytes_; }
    ClothConstraintSoA() = default;
    ~ClothConstraintSoA();
    ClothConstraintSoA(const ClothConstraintSoA&) = delete;
    ClothConstraintSoA& operator=(const ClothConstraintSoA&) = delete;
    ClothConstraintSoA(ClothConstraintSoA&& o) noexcept;
    ClothConstraintSoA& operator=(ClothConstraintSoA&& o) noexcept;
private:
    SoAStorage storage_;
    int32_t* indices_ = nullptr;
    size_t indexBytes_ = 0;
};

// Ranged SoA kernels over [begin, end). `useNeon` selects the 4-wide ARM NEON
// path on ARM targets; elsewhere it runs the scalar reference.
void rigidIntegrateVelocity(RigidBodySoA2D& b, int begin, int end, float gx, float gy, float dt, bool useNeon);
void rigidDampVelocity(RigidBodySoA2D& b, int begin, int end, float linKeep, float angKeep, bool useNeon);
void rigidIntegratePosition(RigidBodySoA2D& b, int begin, int end, float dt, bool useNeon);
// Combined symplectic Euler step (velocity, damping, position).
void rigidSymplecticEuler(RigidBodySoA2D& b, int begin, int end, float gx, float gy,
                          float linKeep, float angKeep, float dt, bool useNeon);
// Builds AABBs from the cached cosT/sinT rotation.
void rigidBuildAABB(RigidBodySoA2D& b, int begin, int end, float margin, bool useNeon);
void rigidRefreshRotation(RigidBodySoA2D& b, int begin, int end);

void clothPredict(ClothParticleSoA& p, int begin, int end, float ax, float ay, float az, float dt, bool useNeon);
void clothDampVelocity(ClothParticleSoA& p, int begin, int end, float keep, bool useNeon);
void clothUpdateVelocity(ClothParticleSoA& p, int begin, int end, float dt, bool useNeon);
void clothSolveDistance(ClothParticleSoA& p, ClothConstraintSoA& c, int begin, int end, float invDt2, bool useNeon);
void clothSolveCapsule(ClothParticleSoA& p, int begin, int end, const Capsule3Df& cap, bool useNeon);

// True when every live element is finite.
bool rigidSoAFinite(const RigidBodySoA2D& b);
bool clothSoAFinite(const ClothParticleSoA& p);

} // namespace mphys
