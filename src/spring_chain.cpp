#include "mphys/spring_chain.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

SpringChainSim::SpringChainSim(const SpringChainConfig& cfg, const Vec3& rootPos, const Vec3& initialDir)
    : cfg_(cfg) {
    if (cfg_.numSegments < 1) cfg_.numSegments = 1;
    reset(rootPos, initialDir);
}

void SpringChainSim::reset(const Vec3& rootPos, const Vec3& initialDir) {
    const int n = cfg_.numSegments + 1;
    pos_.assign(static_cast<size_t>(n), rootPos);
    vel_.assign(static_cast<size_t>(n), Vec3{0, 0, 0});
    Vec3 dir = initialDir;
    const double l = dir.len();
    dir = (l > 1e-12) ? dir / l : Vec3{1, 0, 0};
    for (int i = 0; i < n; ++i) pos_[static_cast<size_t>(i)] = rootPos + dir * (cfg_.segmentLength * i);
}

void SpringChainSim::syncFromCosserat(const CosseratRodSim& rod) {
    pos_ = rod.positions();
    vel_.assign(pos_.size(), Vec3{0, 0, 0});
    cfg_.numSegments = std::max(1, static_cast<int>(pos_.size()) - 1);
    cfg_.segmentLength = rod.config().segmentLength;
}

void SpringChainSim::projectConstraints() {
    const int n = static_cast<int>(pos_.size());
    const double rest = cfg_.segmentLength;
    for (int it = 0; it < std::max(1, cfg_.constraintIterations); ++it) {
        for (int i = 0; i < n - 1; ++i) {
            Vec3 d = pos_[static_cast<size_t>(i + 1)] - pos_[static_cast<size_t>(i)];
            const double len = d.len();
            if (len < 1e-12) continue;
            const double diff = (len - rest) / len;
            const bool rootFixed = cfg_.pinRoot && i == 0;
            if (rootFixed) {
                pos_[static_cast<size_t>(i + 1)] = pos_[static_cast<size_t>(i + 1)] - d * diff;
            } else {
                pos_[static_cast<size_t>(i)] = pos_[static_cast<size_t>(i)] + d * (0.5 * diff);
                pos_[static_cast<size_t>(i + 1)] = pos_[static_cast<size_t>(i + 1)] - d * (0.5 * diff);
            }
        }
        // Backward sweep propagates the pinned-root correction to the tip in one pass.
        for (int i = n - 2; i >= 0; --i) {
            Vec3 d = pos_[static_cast<size_t>(i + 1)] - pos_[static_cast<size_t>(i)];
            const double len = d.len();
            if (len < 1e-12) continue;
            const double diff = (len - rest) / len;
            const bool rootFixed = cfg_.pinRoot && i == 0;
            if (rootFixed) {
                pos_[static_cast<size_t>(i + 1)] = pos_[static_cast<size_t>(i + 1)] - d * diff;
            } else {
                pos_[static_cast<size_t>(i)] = pos_[static_cast<size_t>(i)] + d * (0.5 * diff);
                pos_[static_cast<size_t>(i + 1)] = pos_[static_cast<size_t>(i + 1)] - d * (0.5 * diff);
            }
        }
    }
}

void SpringChainSim::step(double dt, int substeps) {
    if (!std::isfinite(dt) || dt <= 0.0) return;
    substeps = std::max(1, substeps);
    const double h = dt / substeps;
    const int n = static_cast<int>(pos_.size());
    for (int s = 0; s < substeps; ++s) {
        for (int i = 0; i < n; ++i) {
            if (cfg_.pinRoot && i == 0) {
                vel_[static_cast<size_t>(i)] = {0, 0, 0};
                continue;
            }
            Vec3& v = vel_[static_cast<size_t>(i)];
            v.x += cfg_.wind.x * h;
            v.y += (cfg_.gravityY + cfg_.wind.y) * h;
            v.z += cfg_.wind.z * h;
            v = v * cfg_.damping;
            pos_[static_cast<size_t>(i)] = pos_[static_cast<size_t>(i)] + v * h;
        }
        // Reused scratch buffer (no per-substep heap allocation).
        before_.assign(pos_.begin(), pos_.end());
        projectConstraints();
        // Feed the constraint correction back into velocity. Without this the
        // unconstrained velocity keeps the stretch and the chain drifts apart.
        if (h > 1e-12) {
            for (int i = 0; i < n; ++i) {
                if (cfg_.pinRoot && i == 0) continue;
                vel_[static_cast<size_t>(i)] = (pos_[static_cast<size_t>(i)] - before_[static_cast<size_t>(i)]) / h
                    + vel_[static_cast<size_t>(i)];
            }
        }
    }
}

Vec3 SpringChainSim::tangent(int i) const {
    const int n = static_cast<int>(pos_.size());
    if (n < 2) return {1, 0, 0};
    i = std::clamp(i, 0, n - 1);
    Vec3 t;
    if (i == 0) t = pos_[1] - pos_[0];
    else if (i == n - 1) t = pos_[static_cast<size_t>(n - 1)] - pos_[static_cast<size_t>(n - 2)];
    else t = pos_[static_cast<size_t>(i + 1)] - pos_[static_cast<size_t>(i - 1)];
    const double l = t.len();
    return (l > 1e-12) ? t / l : Vec3{1, 0, 0};
}

double SpringChainSim::maxSegmentLengthError() const {
    double m = 0.0;
    for (size_t i = 0; i + 1 < pos_.size(); ++i) {
        m = std::max(m, std::abs((pos_[i + 1] - pos_[i]).len() - cfg_.segmentLength));
    }
    return m;
}

bool SpringChainSim::isFinite() const {
    for (const auto& p : pos_) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
    }
    return true;
}

} // namespace mphys
