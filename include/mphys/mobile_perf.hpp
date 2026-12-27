#pragma once

#include "mphys/frame_arena.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/simd_neon.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mphys {

// ============================================================================
// Optimization switches. Baseline turns every switch off; optimized turns all on.
// Both configurations run the same physics algorithm.
// ============================================================================
struct MobilePerfConfig {
    bool useSoA = true;
    bool useNeon = true;
    bool useParallel = true;
    bool useSleeping = true;
    bool useArena = true;
    bool useLOD = true;
    int threads = 0;   // 0 = automatic big.LITTLE-aware choice

    static MobilePerfConfig baseline() {
        MobilePerfConfig c;
        c.useSoA = c.useNeon = c.useParallel = c.useSleeping = c.useArena = c.useLOD = false;
        c.threads = 1;
        return c;
    }
    static MobilePerfConfig optimized(int threads = 0) {
        MobilePerfConfig c;
        c.threads = threads;
        return c;
    }
};

// ============================================================================
// Island sleep / wake system over a contact graph.
// ============================================================================
struct SleepState {
    float sleepTimer = 0.0f;
    int islandId = -1;
    uint8_t sleeping = 0;
    uint8_t allowSleep = 1;
    uint8_t isStatic = 0;
};

struct IslandSleepConfig {
    float linearVelThreshold = 0.08f;   // m/s
    float angularVelThreshold = 0.12f;  // rad/s
    float timeToSleep = 0.5f;           // s
};

class IslandSleepSystem {
public:
    explicit IslandSleepSystem(const IslandSleepConfig& cfg = {}) : cfg_(cfg) {}
    void resize(int n);
    void setStatic(int i, bool s) { state_[static_cast<size_t>(i)].isStatic = s ? 1 : 0; }
    SleepState& state(int i) { return state_[static_cast<size_t>(i)]; }
    const SleepState& state(int i) const { return state_[static_cast<size_t>(i)]; }
    int size() const { return static_cast<int>(state_.size()); }
    const IslandSleepConfig& config() const { return cfg_; }

    bool active(int i) const {
        const SleepState& s = state_[static_cast<size_t>(i)];
        return !s.isStatic && !s.sleeping;
    }

    // Wakes body i and every body in its island.
    void wake(int i);
    void wakeAll();

    // Rebuilds islands from contact edges (pairs of body indices) using arena scratch.
    // Static bodies never join islands. An island containing any awake body is woken.
    void rebuildIslands(const int* edgesA, const int* edgesB, int edgeCount, FrameArena& scratch);
    // Propagates wake-up across the given contact graph without rebuilding island ids.
    int propagateWake(const int* edgesA, const int* edgesB, int edgeCount, FrameArena& scratch);

    // Advances sleep timers. Bodies of an island whose members all stayed below the
    // thresholds for timeToSleep fall asleep. Returns the number of bodies that fell asleep.
    int update(const float* vx, const float* vy, const float* w, float dt, FrameArena& scratch);

    int sleepingCount() const;
    int awakeCount() const;

private:
    IslandSleepConfig cfg_;
    std::vector<SleepState> state_;
};

// ============================================================================
// Physics LOD manager
// ============================================================================
enum class PhysicsLOD : uint8_t { LOD0 = 0, LOD1 = 1, LOD2 = 2, LOD3 = 3 };
const char* physicsLODName(PhysicsLOD l);

struct PhysicsLODConfig {
    // Distance thresholds (m): beyond [0] -> LOD1, [1] -> LOD2, [2] -> LOD3.
    float distance[3] = {10.0f, 20.0f, 35.0f};
    // Screen coverage thresholds (fraction of screen area): below [0] -> LOD1, etc.
    float coverage[3] = {0.05f, 0.015f, 0.004f};
    float hysteresis = 0.15f;        // relative dead band around each threshold
    int minDwellFrames = 15;         // frames an entity must hold a tier before upgrading
    float frameBudgetMs = 4.0f;      // total physics budget
    float budgetHysteresis = 0.15f;  // budget pressure dead band
    int baseSubsteps = 4;
    int baseIterations = 4;
    // When true, LOD3 (frozen proxy) is only entered by entities at rest; moving
    // entities are held at LOD2 so they do not freeze mid-motion.
    bool proxyOnlyAtRest = true;
};

struct PhysicsLODInput {
    float distance = 0.0f;
    float screenCoverage = 1.0f;
    bool atRest = false;
    bool forceFull = false;   // e.g. the object under the user's finger
};

struct PhysicsLODDecision {
    PhysicsLOD tier = PhysicsLOD::LOD0;
    int substeps = 1;
    int iterations = 1;
    int updateStride = 1;
    bool simulate = true;
    bool shouldUpdate = true;
    int stepCount = 1;          // number of fixed steps covered by this update
    float interpolation = 1.0f; // blend factor between the previous and current simulated state
};

class PhysicsLODManager {
public:
    explicit PhysicsLODManager(const PhysicsLODConfig& cfg = {}) : cfg_(cfg) {}
    void resize(int entities);
    int size() const { return static_cast<int>(entities_.size()); }
    const PhysicsLODConfig& config() const { return cfg_; }

    // Updates the global budget pressure from the last frame's physics cost.
    void beginFrame(float lastFrameCostMs);
    PhysicsLODDecision evaluate(int entity, const PhysicsLODInput& in);

    PhysicsLOD tier(int entity) const { return entities_[static_cast<size_t>(entity)].tier; }
    int budgetBias() const { return budgetBias_; }
    long long transitions() const { return transitions_; }
    int countInTier(PhysicsLOD t) const;
    long long frame() const { return frame_; }

    // Linear interpolation helper for LOD2 render state.
    static float interpolate(float prev, float curr, float alpha) { return prev + (curr - prev) * alpha; }

private:
    struct Entity {
        PhysicsLOD tier = PhysicsLOD::LOD0;
        int dwell = 0;
        int pending = 0;
        bool initialized = false;
    };
    int rawTier(const PhysicsLODInput& in, float distScale, float covScale) const;

    PhysicsLODConfig cfg_;
    std::vector<Entity> entities_;
    int budgetBias_ = 0;
    long long frame_ = -1;
    long long transitions_ = 0;
};

// ============================================================================
// Mobile 2D rigid world (boxes) with switchable optimizations.
// ============================================================================
struct MobileRigidParams {
    float gravityX = 0.0f;
    float gravityY = -9.81f;
    float linearDamping = 0.2f;
    float angularDamping = 0.4f;
    float friction = 0.6f;
    int substeps = 4;
    int iterations = 4;
    IslandSleepConfig sleep{};
};

struct MobileRigidStats {
    int narrowphase = 0;
    int skippedNarrowphase = 0;
    int contacts = 0;
    int solvedIslands = 0;
    int sleepingBodies = 0;
};

class MobileRigidWorld2D {
public:
    MobileRigidWorld2D(const MobilePerfConfig& perf, const MobileRigidParams& params, WorkerPool* pool = nullptr);
    ~MobileRigidWorld2D();
    MobileRigidWorld2D(const MobileRigidWorld2D&) = delete;
    MobileRigidWorld2D& operator=(const MobileRigidWorld2D&) = delete;

    // density <= 0 creates a static body.
    int addBox(float x, float y, float hx, float hy, float density, float angle = 0.0f);
    // Finalizes storage after all bodies are added.
    void finalize();
    void step(float dt);
    void setSolverBudget(int substeps, int iterations);

    void applyImpulse(int i, float ix, float iy, float angular = 0.0f);
    void applyForce(int i, float fx, float fy, float dt, float torque = 0.0f);
    void setVelocity(int i, float vx, float vy, float w = 0.0f);

    int bodyCount() const;
    void position(int i, float& x, float& y, float& angle) const;
    void velocity(int i, float& vx, float& vy, float& w) const;
    bool isStatic(int i) const;
    bool isSleeping(int i) const;
    float sleepTimer(int i) const;
    int islandId(int i) const;
    double kineticEnergy() const;
    double maxPenetration();
    bool finite() const;
    uint64_t checksum() const;
    const MobileRigidStats& stats() const;
    const FrameArena& arena() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Mobile 3D cloth with switchable optimizations.
// ============================================================================
struct MobileClothParams {
    int rows = 32;
    int cols = 32;
    float spacing = 0.05f;
    float mass = 0.02f;
    float gravityY = -9.81f;
    float windX = 1.5f;
    float windZ = 0.6f;
    float damping = 0.995f;
    float compliance = 0.0f;
    float bendCompliance = 0.002f;
    int substeps = 2;
    int iterations = 4;
    float originX = 0.0f;
    float originY = 1.5f;
    Capsule3Df capsule{};
    bool useCapsule = true;
};

class MobileCloth3D {
public:
    MobileCloth3D(const MobilePerfConfig& perf, const MobileClothParams& params, WorkerPool* pool = nullptr);
    ~MobileCloth3D();
    MobileCloth3D(const MobileCloth3D&) = delete;
    MobileCloth3D& operator=(const MobileCloth3D&) = delete;

    void step(float dt);
    void setSolverBudget(int substeps, int iterations);
    int particleCount() const;
    void position(int i, float& x, float& y, float& z) const;
    double maxStretch() const;          // max relative edge extension
    double maxCapsulePenetration() const;
    double kineticEnergy() const;
    bool finite() const;
    uint64_t checksum() const;
    int colorCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Benchmark workloads shared by physics_mobile_bench and the tests.
// ============================================================================
enum class MobileWorkloadKind { Rigid2DStack, Cloth3DGrid, MixedLODWorld };
const char* mobileWorkloadName(MobileWorkloadKind k);
bool parseMobileWorkload(const std::string& s, MobileWorkloadKind& out);

struct MobileQuality {
    std::vector<float> positions;   // packed xyz per tracked element
    std::vector<uint8_t> tiers;     // LOD tier per tracked element
    double maxPenetration = 0.0;
    double clothStretch = 0.0;
    double restingEnergy = 0.0;
    uint64_t checksum = 0;
    bool finite = true;
};

struct MobileParityThresholds {
    double positionRms = 0.02;        // m, elements simulated at full quality
    double lodPositionRms = 0.15;     // m, elements simulated at reduced LOD
    double penetrationDiff = 0.01;    // m
    double stretchDiff = 0.01;        // relative stretch
    double energyLimit = 0.05;        // J per element (resting energy ceiling)
    double energyDiff = 0.01;         // J per element, allowed baseline/optimized difference
};

struct MobileParity {
    double positionRms = 0.0;
    double lodPositionRms = 0.0;
    double penetrationDiff = 0.0;
    double stretchDiff = 0.0;
    double baselineEnergy = 0.0;
    double optimizedEnergy = 0.0;
    bool stable = false;
    bool pass = false;
};

MobileParity compareMobileQuality(const MobileQuality& base, const MobileQuality& opt,
                                  const MobileParityThresholds& th);
MobileParityThresholds defaultMobileThresholds(MobileWorkloadKind k);

class MobileWorkload {
public:
    MobileWorkload(MobileWorkloadKind kind, const MobilePerfConfig& perf, int scale = 1);
    ~MobileWorkload();
    MobileWorkload(const MobileWorkload&) = delete;
    MobileWorkload& operator=(const MobileWorkload&) = delete;

    void step(float dt = 1.0f / 60.0f);
    // Re-excites the scene so sustained thermal runs keep a steady load.
    void perturb();
    MobileQuality quality();
    int elementCount() const;
    int threads() const;
    std::string describe() const;
    int lodCount(PhysicsLOD t) const;
    int sleepingCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mphys
