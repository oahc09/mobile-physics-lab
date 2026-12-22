#include "mphys/timestep_budget.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace mphys {

FixedTimestepScheduler::FixedTimestepScheduler(const FixedTimestepConfig& cfg) : cfg_(cfg) {
    if (!std::isfinite(cfg_.fixedDt) || !(cfg_.fixedDt > 0.0f)) cfg_.fixedDt = 1.0f / 60.0f;
    if (cfg_.maxSubstepsPerFrame < 1) cfg_.maxSubstepsPerFrame = 1;
    if (!std::isfinite(cfg_.maxFrameDt) || !(cfg_.maxFrameDt > 0.0f)) cfg_.maxFrameDt = 0.1f;
    reset();
}

void FixedTimestepScheduler::reset() {
    accumulator_ = 0.0f;
    alpha_ = 0.0f;
    droppedTimeS_ = 0.0;
    totalFrames_ = 0;
    slowFrames_ = 0;
    maxStepsInFrame_ = 0;
    totalSteps_ = 0;
    histogram_.assign(static_cast<size_t>(cfg_.maxSubstepsPerFrame) + 1, 0);
}

FixedTimestepFrame FixedTimestepScheduler::advance(float frameDt, const std::function<void(float)>& stepCallback,
                                                  float measuredSimMs) {
    FixedTimestepFrame out;
    if (!std::isfinite(frameDt) || frameDt < 0.0f) frameDt = 0.0f;
    if (!std::isfinite(measuredSimMs)) measuredSimMs = -1.0f;
    accumulator_ += std::min(frameDt, cfg_.maxFrameDt);

    const float eps = cfg_.fixedDt * 1e-4f;
    int steps = 0;
    while (accumulator_ >= cfg_.fixedDt - eps && steps < cfg_.maxSubstepsPerFrame) {
        if (stepCallback) stepCallback(cfg_.fixedDt);
        accumulator_ -= cfg_.fixedDt;
        if (accumulator_ < 0.0f) accumulator_ = 0.0f;
        ++steps;
    }
    // Spiral-of-death guard: drop whole leftover steps, keep the sub-step remainder for interpolation.
    if (accumulator_ >= cfg_.fixedDt - eps) {
        const float keep = std::fmod(accumulator_, cfg_.fixedDt);
        const float dropped = accumulator_ - keep;
        droppedTimeS_ += dropped;
        out.droppedThisFrameS = dropped;
        accumulator_ = keep;
    }

    alpha_ = std::clamp(accumulator_ / cfg_.fixedDt, 0.0f, 1.0f);
    out.steps = steps;
    out.alpha = alpha_;

    const float frameMs = frameDt * 1000.0f;
    out.slowFrame = (frameMs > cfg_.slowFrameBudgetMs + 1e-3f) || (measuredSimMs >= 0.0f && measuredSimMs > cfg_.slowFrameBudgetMs);

    ++totalFrames_;
    if (out.slowFrame) ++slowFrames_;
    maxStepsInFrame_ = std::max(maxStepsInFrame_, steps);
    totalSteps_ += steps;
    histogram_[static_cast<size_t>(std::min(steps, cfg_.maxSubstepsPerFrame))] += 1;
    return out;
}

Vec3 blendVec3(const Vec3& prev, const Vec3& curr, double alpha) {
    const double a = std::clamp(alpha, 0.0, 1.0);
    return prev + (curr - prev) * a;
}

Quat blendQuat(const Quat& prev, const Quat& curr, double alpha) {
    const double a = std::clamp(alpha, 0.0, 1.0);
    const double d = prev.w * curr.w + prev.x * curr.x + prev.y * curr.y + prev.z * curr.z;
    const double s = (d < 0.0) ? -1.0 : 1.0;
    Quat q{prev.w + (s * curr.w - prev.w) * a,
           prev.x + (s * curr.x - prev.x) * a,
           prev.y + (s * curr.y - prev.y) * a,
           prev.z + (s * curr.z - prev.z) * a};
    return q.normalized();
}

void blendPositions(const std::vector<Vec3>& prev, const std::vector<Vec3>& curr, double alpha, std::vector<Vec3>& out) {
    const size_t n = std::min(prev.size(), curr.size());
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = blendVec3(prev[i], curr[i], alpha);
}

void blendQuats(const std::vector<Quat>& prev, const std::vector<Quat>& curr, double alpha, std::vector<Quat>& out) {
    const size_t n = std::min(prev.size(), curr.size());
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = blendQuat(prev[i], curr[i], alpha);
}

void blendPositionsSoA(const std::vector<float>& prevX, const std::vector<float>& prevY, const std::vector<float>& prevZ,
                       const std::vector<float>& currX, const std::vector<float>& currY, const std::vector<float>& currZ,
                       double alpha, std::vector<float>& outX, std::vector<float>& outY, std::vector<float>& outZ) {
    const float a = static_cast<float>(std::clamp(alpha, 0.0, 1.0));
    const size_t n = std::min({prevX.size(), prevY.size(), prevZ.size(), currX.size(), currY.size(), currZ.size()});
    outX.resize(n); outY.resize(n); outZ.resize(n);
    for (size_t i = 0; i < n; ++i) {
        outX[i] = prevX[i] + (currX[i] - prevX[i]) * a;
        outY[i] = prevY[i] + (currY[i] - prevY[i]) * a;
        outZ[i] = prevZ[i] + (currZ[i] - prevZ[i]) * a;
    }
}

const char* budgetTierName(BudgetTier t) {
    switch (t) {
        case BudgetTier::Full: return "Full";
        case BudgetTier::ReducedSubsteps: return "ReducedSubsteps";
        case BudgetTier::HalfRate: return "HalfRate";
        case BudgetTier::SkinOnly: return "SkinOnly";
    }
    return "Unknown";
}

BudgetDecision PhysicsBudgetController::evaluate(const BudgetInput& in) {
    const float d = std::max(0.0f, in.distanceM);
    int distTier = 0;
    if (d > cfg_.halfRateDistanceM) distTier = 3;
    else if (d > cfg_.reducedDistanceM) distTier = 2;
    else if (d > cfg_.fullDistanceM) distTier = 1;

    // Optional hysteresis: do not upgrade a tier until distance falls below the boundary by hysteresisM.
    if (hasLast_ && cfg_.hysteresisM > 0.0f && distTier < static_cast<int>(lastTier_)) {
        const float h = cfg_.hysteresisM;
        int held = distTier;
        if (d > cfg_.halfRateDistanceM - h) held = std::max(held, 3);
        else if (d > cfg_.reducedDistanceM - h) held = std::max(held, 2);
        else if (d > cfg_.fullDistanceM - h) held = std::max(held, 1);
        distTier = std::min(held, static_cast<int>(lastTier_));
    }

    const float nominal = std::max(1e-3f, cfg_.nominalBudgetMs);
    const float rem = in.remainingBudgetMs;
    int budgetTier = 0;
    if (rem <= 0.05f) budgetTier = 3;
    else if (rem < 0.40f * nominal) budgetTier = 2;
    else if (rem < 0.85f * nominal) budgetTier = 1;
    // If the previous frame already cost more than what remains, step down one tier (never jump straight to off).
    if (in.lastCostMs > rem && rem > 0.05f) budgetTier = std::min(3, budgetTier + 1);

    const int tier = std::max(distTier, budgetTier);
    lastTier_ = static_cast<BudgetTier>(tier);
    hasLast_ = true;

    const int baseSub = std::max(1, in.baseSubsteps);
    const int baseIt = std::max(1, in.baseIterations);
    BudgetDecision dec;
    dec.tier = static_cast<BudgetTier>(tier);
    switch (dec.tier) {
        case BudgetTier::Full:
            dec.substeps = baseSub;
            dec.iterations = baseIt;
            dec.updateStride = 1;
            dec.simulate = true;
            break;
        case BudgetTier::ReducedSubsteps: {
            // Continuous reduction inside the transition band: scale by how far into the band we are.
            float t = 0.5f;
            if (cfg_.reducedDistanceM > cfg_.fullDistanceM) {
                t = std::clamp((d - cfg_.fullDistanceM) / (cfg_.reducedDistanceM - cfg_.fullDistanceM), 0.0f, 1.0f);
            }
            const float scale = 0.75f - 0.25f * t; // 0.75 -> 0.50 across the band
            dec.substeps = std::max(1, static_cast<int>(std::lround(baseSub * scale)));
            dec.iterations = std::max(1, static_cast<int>(std::lround(baseIt * scale)));
            if (dec.substeps >= baseSub && baseSub > 1) dec.substeps = baseSub - 1;
            dec.updateStride = 1;
            dec.simulate = true;
            break;
        }
        case BudgetTier::HalfRate:
            dec.substeps = std::max(1, baseSub / 2);
            dec.iterations = std::max(1, baseIt / 2);
            dec.updateStride = 2;
            dec.simulate = true;
            break;
        case BudgetTier::SkinOnly:
            dec.substeps = 0;
            dec.iterations = 0;
            dec.updateStride = 0;
            dec.simulate = false;
            break;
    }
    // Use a non-negative phase so negative frame indices keep the same cadence.
    const long long phase = std::llabs(static_cast<long long>(in.frameIndex));
    dec.shouldUpdate = dec.simulate && (dec.updateStride <= 1 || (phase % dec.updateStride) == 0);
    return dec;
}

namespace {
// HalfRate catch-up bookkeeping shared by the schedule* wrappers.
void noteBudgetDecision(const BudgetDecision& dec, int& pending) {
    if (!dec.simulate) { pending = 0; return; }          // frozen: nothing to catch up later
    if (!dec.shouldUpdate) { pending = std::min(pending + 1, 8); }
}

int takeCatchUp(const BudgetDecision& dec, int& pending) {
    if (!dec.shouldUpdate) return 0;
    // Replay skipped steps even if the tier has since returned to Full / Reduced,
    // otherwise the time skipped in HalfRate would be lost on the tier change.
    const int n = pending;
    pending = 0;
    return n;
}
} // namespace

BudgetDecision PhysicsBudgetController::scheduleCloth(Cloth3DSim& cloth, const BudgetInput& in, float fixedDt) {
    BudgetDecision dec = evaluate(in);
    const bool validDt = std::isfinite(fixedDt) && fixedDt > 0.0f;
    if (!dec.shouldUpdate || !validDt) {
        if (validDt) noteBudgetDecision(dec, pendingCatchUp_);
        return dec;
    }
    cloth.setSolverBudget(dec.substeps, dec.iterations);
    // HalfRate: replay the updates skipped since the previous update so simulated
    // time stays continuous and in sync with real time (no slow-motion LOD).
    const int catchUp = takeCatchUp(dec, pendingCatchUp_);
    for (int k = 0; k < catchUp; ++k) cloth.step(fixedDt);
    cloth.step(fixedDt);
    return dec;
}

BudgetDecision PhysicsBudgetController::scheduleCosserat(CosseratRodSim& rod, const BudgetInput& in, double dt) {
    BudgetDecision dec = evaluate(in);
    const bool validDt = std::isfinite(dt) && dt > 0.0;
    if (!dec.shouldUpdate || !validDt) {
        if (validDt) noteBudgetDecision(dec, pendingCatchUp_);
        return dec;
    }
    const int catchUp = takeCatchUp(dec, pendingCatchUp_);
    for (int k = 0; k < catchUp; ++k) rod.step(dt, dec.substeps, dec.iterations);
    rod.step(dt, dec.substeps, dec.iterations);
    return dec;
}

} // namespace mphys
