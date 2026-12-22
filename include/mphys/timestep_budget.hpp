#pragma once

#include "mphys/cloth3d.hpp"
#include "mphys/cosserat.hpp"
#include "mphys/math3d.hpp"

#include <functional>
#include <vector>

namespace mphys {

// ============================================================================
// Fixed-timestep accumulator + spiral-of-death guard + slow-frame statistics
// (GPC 2026 #14, Madden high-frame-rate budget strategy)
// ============================================================================
struct FixedTimestepConfig {
    float fixedDt = 1.0f / 60.0f;
    int maxSubstepsPerFrame = 4;
    float maxFrameDt = 0.1f;
    float slowFrameBudgetMs = 16.67f;
};

struct FixedTimestepFrame {
    int steps = 0;            // fixed steps executed this frame
    float alpha = 0.0f;       // render interpolation weight in [0, 1]
    float droppedThisFrameS = 0.0f;
    bool slowFrame = false;
};

class FixedTimestepScheduler {
public:
    explicit FixedTimestepScheduler(const FixedTimestepConfig& cfg = {});

    void reset();

    // Advance one render frame. stepCallback(fixedDt) is invoked at most maxSubstepsPerFrame times.
    // measuredSimMs < 0 means "use frameDt" for the slow-frame test.
    FixedTimestepFrame advance(float frameDt, const std::function<void(float)>& stepCallback,
                               float measuredSimMs = -1.0f);

    const FixedTimestepConfig& config() const { return cfg_; }
    float accumulator() const { return accumulator_; }
    float alpha() const { return alpha_; }
    double droppedTimeS() const { return droppedTimeS_; }
    int totalFrames() const { return totalFrames_; }
    int slowFrames() const { return slowFrames_; }
    double slowFrameRatio() const { return totalFrames_ > 0 ? static_cast<double>(slowFrames_) / totalFrames_ : 0.0; }
    int maxStepsInFrame() const { return maxStepsInFrame_; }
    long long totalSteps() const { return totalSteps_; }
    // stepsHistogram()[k] = number of frames that executed k steps (k clamped to maxSubstepsPerFrame)
    const std::vector<int>& stepsHistogram() const { return histogram_; }

private:
    FixedTimestepConfig cfg_;
    float accumulator_ = 0.0f;
    float alpha_ = 0.0f;
    double droppedTimeS_ = 0.0;
    int totalFrames_ = 0;
    int slowFrames_ = 0;
    int maxStepsInFrame_ = 0;
    long long totalSteps_ = 0;
    std::vector<int> histogram_;
};

// ---------------- Previous/current state interpolation ----------------
Vec3 blendVec3(const Vec3& prev, const Vec3& curr, double alpha);
// Shortest-path normalized lerp.
Quat blendQuat(const Quat& prev, const Quat& curr, double alpha);
// out[i] = lerp(prev[i], curr[i], alpha); sizes are clamped to the shortest input.
void blendPositions(const std::vector<Vec3>& prev, const std::vector<Vec3>& curr, double alpha, std::vector<Vec3>& out);
void blendQuats(const std::vector<Quat>& prev, const std::vector<Quat>& curr, double alpha, std::vector<Quat>& out);
// SoA variant for Cloth3DSim vertices.
void blendPositionsSoA(const std::vector<float>& prevX, const std::vector<float>& prevY, const std::vector<float>& prevZ,
                       const std::vector<float>& currX, const std::vector<float>& currY, const std::vector<float>& currZ,
                       double alpha, std::vector<float>& outX, std::vector<float>& outY, std::vector<float>& outZ);

// ============================================================================
// Continuous budget-tier controller for cloth / Cosserat rods
// ============================================================================
enum class BudgetTier { Full = 0, ReducedSubsteps = 1, HalfRate = 2, SkinOnly = 3 };

const char* budgetTierName(BudgetTier t);

struct BudgetControllerConfig {
    float fullDistanceM = 6.0f;        // <= : Full (if budget allows)
    float reducedDistanceM = 12.0f;    // <= : ReducedSubsteps
    float halfRateDistanceM = 20.0f;   // <= : HalfRate, beyond: SkinOnly
    float nominalBudgetMs = 2.0f;      // handheld cloth budget reference
    float hysteresisM = 0.0f;          // optional distance hysteresis band
};

struct BudgetInput {
    float distanceM = 0.0f;
    float remainingBudgetMs = 2.0f;
    float lastCostMs = 0.0f;
    int frameIndex = 0;
    int baseSubsteps = 4;
    int baseIterations = 4;
};

struct BudgetDecision {
    BudgetTier tier = BudgetTier::Full;
    int substeps = 1;
    int iterations = 1;
    int updateStride = 1;   // 2 = half-rate
    bool simulate = true;   // false = frozen / skin only
    bool shouldUpdate = true;
};

class PhysicsBudgetController {
public:
    explicit PhysicsBudgetController(const BudgetControllerConfig& cfg = {}) : cfg_(cfg) {}

    BudgetDecision evaluate(const BudgetInput& in);

    // Convenience wrappers: evaluate + apply to the concrete solver without changing its public API.
    BudgetDecision scheduleCloth(Cloth3DSim& cloth, const BudgetInput& in, float fixedDt);
    BudgetDecision scheduleCosserat(CosseratRodSim& rod, const BudgetInput& in, double dt);

    const BudgetControllerConfig& config() const { return cfg_; }
    void reset() { lastTier_ = BudgetTier::Full; hasLast_ = false; pendingCatchUp_ = 0; }

private:
    BudgetControllerConfig cfg_;
    BudgetTier lastTier_ = BudgetTier::Full;
    bool hasLast_ = false;
    int pendingCatchUp_ = 0;  // HalfRate updates skipped since the last executed update
};

} // namespace mphys
