#pragma once
#include "mphys/test_framework.hpp"
#include "mphys/timestep_budget.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <vector>

namespace mphys {
namespace timestep_detail {

struct TrackedCloth {
    Cloth3DSim cloth;
    std::vector<float> prevX, prevY, prevZ;
    std::vector<float> currX, currY, currZ;

    static Cloth3DConfig makeCfg() {
        Cloth3DConfig c;
        c.rows = 12; c.cols = 12;
        c.substeps = 2; c.iterations = 4;
        c.enableCapsule = false;
        c.windX = 3.0f; c.windZ = 1.0f;
        return c;
    }
    TrackedCloth() : cloth(makeCfg(), Capsule3Df{0.0f, -50.0f, 0.0f, 0.0f, -49.0f, 0.0f, 0.01f}) {
        snapshot(currX, currY, currZ);
        prevX = currX; prevY = currY; prevZ = currZ;
    }
    void snapshot(std::vector<float>& x, std::vector<float>& y, std::vector<float>& z) const {
        const auto& p = cloth.particles();
        x.assign(p.px.begin(), p.px.begin() + p.count);
        y.assign(p.py.begin(), p.py.begin() + p.count);
        z.assign(p.pz.begin(), p.pz.begin() + p.count);
    }
    void step(float dt) {
        prevX = currX; prevY = currY; prevZ = currZ;
        cloth.step(dt);
        snapshot(currX, currY, currZ);
    }
    Vec3 tracked(bool interp, double alpha) const {
        const size_t k = currX.size() - 1;
        if (!interp) return {currX[k], currY[k], currZ[k]};
        const double a = std::clamp(alpha, 0.0, 1.0);
        return {prevX[k] + (currX[k] - prevX[k]) * a,
                prevY[k] + (currY[k] - prevY[k]) * a,
                prevZ[k] + (currZ[k] - prevZ[k]) * a};
    }
    bool finite() const {
        for (float v : currX) if (!std::isfinite(v)) return false;
        for (float v : currY) if (!std::isfinite(v)) return false;
        for (float v : currZ) if (!std::isfinite(v)) return false;
        return true;
    }
};

inline double secondDiffRms(const std::vector<Vec3>& p, size_t begin) {
    double acc = 0.0; int n = 0;
    for (size_t i = std::max<size_t>(begin, 1); i + 1 < p.size(); ++i) {
        Vec3 d = p[i + 1] - p[i] * 2.0 + p[i - 1];
        acc += d.x * d.x + d.y * d.y + d.z * d.z;
        ++n;
    }
    return n > 0 ? std::sqrt(acc / n) : 0.0;
}

} // namespace timestep_detail

inline void runTimestepBudgetSuite(TestSuite& suite) {
    using namespace timestep_detail;
    // 1. Spiral-of-death guard under repeated 100 ms hitches
    {
        FixedTimestepConfig cfg;
        cfg.slowFrameBudgetMs = 16.67f;
        FixedTimestepScheduler sch(cfg);
        TrackedCloth tc;
        int maxSteps = 0;
        for (int f = 0; f < 120; ++f) {
            const float frameDt = (f % 10 == 5) ? 0.100f : (1.0f / 60.0f);
            auto r = sch.advance(frameDt, [&](float h) { tc.step(h); });
            maxSteps = std::max(maxSteps, r.steps);
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4) << "maxSteps=" << maxSteps
            << " droppedTimeS=" << sch.droppedTimeS() << " slowRatio=" << sch.slowFrameRatio()
            << " finite=" << tc.finite();
        suite.check("TimestepBudget: 100ms hitches never exceed maxSubstepsPerFrame and drop excess time",
                    maxSteps <= cfg.maxSubstepsPerFrame && sch.droppedTimeS() > 0.0 && tc.finite(), oss.str());
    }

    // 2. 40 Hz presentation with 1/60 s physics: interpolation removes cadence jitter
    auto run40 = [&](bool interp) {
        FixedTimestepScheduler sch;
        TrackedCloth tc;
        std::vector<Vec3> shown;
        for (int f = 0; f < 90; ++f) {
            auto r = sch.advance(1.0f / 40.0f, [&](float h) { tc.step(h); });
            shown.push_back(tc.tracked(interp, r.alpha));
        }
        return secondDiffRms(shown, 10);
    };
    {
        const double raw = run40(false);
        const double itp = run40(true);
        const double reduction = raw > 1e-12 ? 1.0 - itp / raw : 0.0;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6) << "jitterRMS noInterp=" << raw << " interp=" << itp
            << " reduction=" << std::setprecision(1) << reduction * 100.0 << "%";
        suite.check("TimestepBudget: 40Hz interpolation cuts second-difference jitter RMS by >70%",
                    reduction > 0.70, oss.str());
    }

    // 3. Budget tiers degrade continuously with distance and budget pressure
    {
        PhysicsBudgetController ctl;
        const float distances[] = {3.0f, 9.0f, 16.0f, 25.0f};
        std::vector<int> tiers;
        for (float d : distances) {
            BudgetInput in; in.distanceM = d; in.remainingBudgetMs = 2.0f; in.baseSubsteps = 4; in.baseIterations = 4;
            tiers.push_back(static_cast<int>(ctl.evaluate(in).tier));
        }
        const bool seq = tiers[0] == 0 && tiers[1] == 1 && tiers[2] == 2 && tiers[3] == 3;

        PhysicsBudgetController cb;
        std::vector<int> bt;
        const float budgets[] = {2.0f, 1.2f, 0.6f, 0.0f};
        for (float b : budgets) {
            BudgetInput in; in.distanceM = 2.0f; in.remainingBudgetMs = b; in.baseSubsteps = 4; in.baseIterations = 4;
            bt.push_back(static_cast<int>(cb.evaluate(in).tier));
        }
        const bool bseq = bt[0] == 0 && bt[1] == 1 && bt[2] == 2 && bt[3] == 3;

        bool finite = true;
        int skinFrames = 0;
        PhysicsBudgetController cc;
        TrackedCloth tc;
        CosseratRodSim rod(CosseratConfig{});
        for (int f = 0; f < 160; ++f) {
            BudgetInput in;
            in.distanceM = 2.0f + 26.0f * static_cast<float>(f) / 159.0f;
            in.remainingBudgetMs = 2.0f;
            in.frameIndex = f;
            in.baseSubsteps = 4; in.baseIterations = 4;
            auto dc = cc.scheduleCloth(tc.cloth, in, 1.0f / 60.0f);
            cc.scheduleCosserat(rod, in, 1.0 / 60.0);
            if (dc.tier == BudgetTier::SkinOnly) ++skinFrames;
            tc.snapshot(tc.currX, tc.currY, tc.currZ);
            if (!tc.finite()) finite = false;
            for (const auto& q : rod.positions()) {
                if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) finite = false;
            }
        }
        std::ostringstream oss;
        oss << "distanceTiers=" << tiers[0] << tiers[1] << tiers[2] << tiers[3]
            << " budgetTiers=" << bt[0] << bt[1] << bt[2] << bt[3]
            << " skinFrames=" << skinFrames << " finite=" << finite;
        suite.check("TimestepBudget: cloth/Cosserat budget tiers step Full->Reduced->HalfRate->SkinOnly and stay finite",
                    seq && bseq && finite && skinFrames > 0, oss.str());
    }

    // 4. Regression: HalfRate keeps real-time simulation speed via catch-up; NaN inputs safe
    {
        PhysicsBudgetController full;
        PhysicsBudgetController half;
        TrackedCloth cf;
        TrackedCloth ch;
        const float dt = 1.0f / 60.0f;
        for (int f = 0; f < 120; ++f) {
            BudgetInput a; a.distanceM = 2.0f; a.remainingBudgetMs = 2.0f; a.frameIndex = f;
            full.scheduleCloth(cf.cloth, a, dt);
            BudgetInput b; b.distanceM = 16.0f; b.remainingBudgetMs = 2.0f; b.frameIndex = f;
            half.scheduleCloth(ch.cloth, b, dt);
        }
        cf.snapshot(cf.currX, cf.currY, cf.currZ);
        ch.snapshot(ch.currX, ch.currY, ch.currZ);
        const size_t k = cf.currX.size() - 1;
        const double dy = std::abs(static_cast<double>(cf.currY[k]) - static_cast<double>(ch.currY[k]));
        const double dz = std::abs(static_cast<double>(cf.currZ[k]) - static_cast<double>(ch.currZ[k]));

        FixedTimestepScheduler sch;
        auto r = sch.advance(std::nanf(""), [](float) {}, std::nanf(""));
        BudgetInput neg; neg.distanceM = 16.0f; neg.frameIndex = -3;
        PhysicsBudgetController cn;
        const auto dn = cn.evaluate(neg);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(5) << "tipDiff(full vs halfRateCatchUp) dy=" << dy << " dz=" << dz
            << " nanFrameSteps=" << r.steps << " negIndexUpdate=" << dn.shouldUpdate;
        suite.check("TimestepBudget regression: HalfRate catch-up matches Full-rate tip, NaN frame dt and negative index safe",
                    dy < 0.35 && dz < 0.35 && cf.finite() && ch.finite() && r.steps == 0 && dn.tier == BudgetTier::HalfRate,
                    oss.str());
    }

    // 5. Regression: steps skipped in HalfRate are replayed when the tier returns to Full
    {
        PhysicsBudgetController full;
        PhysicsBudgetController sw;
        TrackedCloth cf;
        TrackedCloth cs;
        const float dt = 1.0f / 60.0f;
        for (int f = 0; f < 60; ++f) {
            BudgetInput a; a.distanceM = 2.0f; a.remainingBudgetMs = 2.0f; a.frameIndex = f;
            full.scheduleCloth(cf.cloth, a, dt);
            BudgetInput b; b.remainingBudgetMs = 2.0f; b.frameIndex = f;
            b.distanceM = (f < 40) ? 16.0f : 2.0f; // HalfRate, then back to Full
            sw.scheduleCloth(cs.cloth, b, dt);
        }
        cf.snapshot(cf.currX, cf.currY, cf.currZ);
        cs.snapshot(cs.currX, cs.currY, cs.currZ);
        double maxDiff = 0.0;
        for (size_t i = 0; i < cf.currX.size(); ++i) {
            maxDiff = std::max(maxDiff, std::abs(static_cast<double>(cf.currX[i]) - cs.currX[i]));
            maxDiff = std::max(maxDiff, std::abs(static_cast<double>(cf.currY[i]) - cs.currY[i]));
            maxDiff = std::max(maxDiff, std::abs(static_cast<double>(cf.currZ[i]) - cs.currZ[i]));
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6) << "maxVertexDiff(full vs halfRateThenFull)=" << maxDiff;
        suite.check("TimestepBudget regression: HalfRate skipped steps replayed after returning to Full",
                    maxDiff < 0.2 && cf.finite() && cs.finite(), oss.str());
    }
}
} // namespace mphys
