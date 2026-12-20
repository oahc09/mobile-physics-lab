#include "mphys/fluid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace mphys {

Fluid2DSim::Fluid2DSim(const Fluid2DConfig& cfg, int cols, int rows) : cfg_(cfg) {
    h2_ = cfg_.h * cfg_.h;
    double h5 = h2_ * h2_ * cfg_.h;
    double h8 = h2_ * h2_ * h2_ * h2_;
    poly6Coeff_ = 4.0 / (kPi * h8);
    spikyGradCoeff_ = -30.0 / (kPi * h5);
    double dq = 0.2 * cfg_.h;
    wDq_ = poly6(dq * dq);

    const double spacing = cfg_.h * 0.52;
    p_.reserve(static_cast<size_t>(cols * rows));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            FluidParticle2D pt;
            pt.pos = {0.08 + c * spacing, 0.08 + r * spacing};
            pt.predPos = pt.pos;
            pt.vel = {0.0, 0.0};
            pt.density = cfg_.restDensity;
            p_.push_back(pt);
        }
    }

    neighbors_.resize(p_.size());
    cfg_.particleMass = 1.0;
    buildNeighbors();
    double maxW = 0.0;
    for (size_t i = 0; i < p_.size(); ++i) {
        double sumW = poly6(0.0);
        for (int j : neighbors_[i]) {
            Vec2 d = p_[i].predPos - p_[j].predPos;
            sumW += poly6(d.lenSq());
        }
        if (sumW > maxW) maxW = sumW;
    }
    if (maxW > 1e-9) {
        cfg_.particleMass = cfg_.restDensity / maxW;
    }
}

double Fluid2DSim::poly6(double rSq) const {
    if (rSq >= h2_) return 0.0;
    double diff = h2_ - rSq;
    return poly6Coeff_ * diff * diff * diff;
}

Vec2 Fluid2DSim::spikyGrad(const Vec2& rVec, double r) const {
    if (r <= 1e-9 || r >= cfg_.h) return {0.0, 0.0};
    double diff = cfg_.h - r;
    double scale = spikyGradCoeff_ * diff * diff / r;
    return rVec * scale;
}

void Fluid2DSim::enforceBoundary(FluidParticle2D& pt, double restitution) const {
    const double margin = 0.02;
    if (pt.predPos.x < margin) {
        pt.predPos.x = margin;
        if (pt.vel.x < 0.0) pt.vel.x = -pt.vel.x * restitution;
    } else if (pt.predPos.x > cfg_.domainWidth - margin) {
        pt.predPos.x = cfg_.domainWidth - margin;
        if (pt.vel.x > 0.0) pt.vel.x = -pt.vel.x * restitution;
    }
    if (pt.predPos.y < margin) {
        pt.predPos.y = margin;
        if (pt.vel.y < 0.0) pt.vel.y = -pt.vel.y * restitution;
    } else if (pt.predPos.y > cfg_.domainHeight - margin) {
        pt.predPos.y = cfg_.domainHeight - margin;
        if (pt.vel.y > 0.0) pt.vel.y = -pt.vel.y * restitution;
    }
}

void Fluid2DSim::buildNeighbors() {
    const int n = static_cast<int>(p_.size());
    const int tableSize = 2048;
    const double invH = 1.0 / cfg_.h;
    std::vector<std::vector<int>> buckets(static_cast<size_t>(tableSize));

    auto hash2 = [&](int ix, int iy) -> size_t {
        uint32_t hv = (static_cast<uint32_t>(ix) * 73856093u) ^
                      (static_cast<uint32_t>(iy) * 19349663u);
        return static_cast<size_t>(hv % static_cast<uint32_t>(tableSize));
    };

    for (int i = 0; i < n; ++i) {
        int ix = static_cast<int>(std::floor(p_[i].predPos.x * invH));
        int iy = static_cast<int>(std::floor(p_[i].predPos.y * invH));
        buckets[hash2(ix, iy)].push_back(i);
    }

    for (int i = 0; i < n; ++i) {
        neighbors_[i].clear();
        int ix = static_cast<int>(std::floor(p_[i].predPos.x * invH));
        int iy = static_cast<int>(std::floor(p_[i].predPos.y * invH));
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int j : buckets[hash2(ix + dx, iy + dy)]) {
                    if (j == i) continue;
                    Vec2 d = p_[i].predPos - p_[j].predPos;
                    if (d.lenSq() < h2_) {
                        neighbors_[i].push_back(j);
                    }
                }
            }
        }
    }
}

void Fluid2DSim::step(double dt) {
    switch (cfg_.solver) {
        case FluidSolverType::PBF:   stepPBF(dt); break;
        case FluidSolverType::WCSPH: stepWCSPH(dt); break;
        case FluidSolverType::DFSPH: stepDFSPH(dt); break;
    }
}

void Fluid2DSim::stepPBF(double fullDt) {
    const int substeps = 2;
    const double dt = fullDt / static_cast<double>(substeps);
    const int n = static_cast<int>(p_.size());
    const double invRho0 = 1.0 / cfg_.restDensity;

    std::vector<Vec2> deltaP(static_cast<size_t>(n), Vec2{0.0, 0.0});
    std::vector<double> omega(static_cast<size_t>(n), 0.0);
    std::vector<Vec2> newVel(static_cast<size_t>(n));

    for (int sub = 0; sub < substeps; ++sub) {
        for (int i = 0; i < n; ++i) {
            p_[i].vel.y += cfg_.gravityY * dt;
            p_[i].predPos = p_[i].pos + p_[i].vel * dt;
            enforceBoundary(p_[i], 0.1);
        }

        buildNeighbors();

        for (int iter = 0; iter < cfg_.pbfIterations; ++iter) {
            for (int i = 0; i < n; ++i) {
                double rho = cfg_.particleMass * poly6(0.0);
                Vec2 gradI{0.0, 0.0};
                double sumGradSq = 0.0;

                for (int j : neighbors_[i]) {
                    Vec2 rVec = p_[i].predPos - p_[j].predPos;
                    double rSq = rVec.lenSq();
                    rho += cfg_.particleMass * poly6(rSq);
                    double r = std::sqrt(rSq);
                    Vec2 g = spikyGrad(rVec, r) * (cfg_.particleMass * invRho0);
                    gradI += g;
                    sumGradSq += g.lenSq();
                }
                p_[i].density = rho;
                sumGradSq += gradI.lenSq();

                double C = std::max(0.0, rho * invRho0 - 1.0);
                p_[i].lambda = -C / (sumGradSq + cfg_.pbfEpsilon);
            }

            for (int i = 0; i < n; ++i) {
                Vec2 dp{0.0, 0.0};
                for (int j : neighbors_[i]) {
                    Vec2 rVec = p_[i].predPos - p_[j].predPos;
                    double rSq = rVec.lenSq();
                    double r = std::sqrt(rSq);
                    double ratio = (wDq_ > 1e-12) ? (poly6(rSq) / wDq_) : 0.0;
                    double sCorr = -0.0005 * (ratio * ratio * ratio * ratio);
                    Vec2 g = spikyGrad(rVec, r);
                    dp += g * ((p_[i].lambda + p_[j].lambda + sCorr) * cfg_.particleMass * invRho0);
                }
                // Clamp single-iteration displacement to avoid boundary spikes
                double maxDp = cfg_.h * 0.25;
                double dLen = dp.len();
                if (dLen > maxDp) dp = dp * (maxDp / dLen);
                deltaP[i] = dp;
            }

            for (int i = 0; i < n; ++i) {
                p_[i].predPos += deltaP[i];
                enforceBoundary(p_[i], 0.1);
            }
        }

        // Recompute final density for accurate error reporting
        for (int i = 0; i < n; ++i) {
            double rho = cfg_.particleMass * poly6(0.0);
            for (int j : neighbors_[i]) {
                Vec2 d = p_[i].predPos - p_[j].predPos;
                rho += cfg_.particleMass * poly6(d.lenSq());
            }
            p_[i].density = rho;
            p_[i].vel = (p_[i].predPos - p_[i].pos) * (1.0 / dt);
            p_[i].pos = p_[i].predPos;
        }

        // Vorticity Confinement + XSPH Viscosity
        for (int i = 0; i < n; ++i) {
            double w = 0.0;
            for (int j : neighbors_[i]) {
                Vec2 vij = p_[j].vel - p_[i].vel;
                Vec2 rVec = p_[i].pos - p_[j].pos;
                Vec2 g = spikyGrad(rVec, rVec.len());
                w += vij.x * g.y - vij.y * g.x;
            }
            omega[i] = w;
        }

        for (int i = 0; i < n; ++i) {
            Vec2 eta{0.0, 0.0};
            Vec2 xsph{0.0, 0.0};
            for (int j : neighbors_[i]) {
                Vec2 rVec = p_[i].pos - p_[j].pos;
                double rSq = rVec.lenSq();
                Vec2 g = spikyGrad(rVec, std::sqrt(rSq));
                eta += g * std::abs(omega[j]);
                xsph += (p_[j].vel - p_[i].vel) * (poly6(rSq) * cfg_.particleMass / std::max(p_[j].density, 1e-6));
            }
            Vec2 v = p_[i].vel + xsph * cfg_.xsphViscosity;
            double etaLen = eta.len();
            if (etaLen > 1e-9) {
                Vec2 N = eta / etaLen;
                Vec2 fVort{N.y * omega[i], -N.x * omega[i]};
                v += fVort * (cfg_.vorticityEps * dt);
            }
            newVel[i] = v;
        }
        for (int i = 0; i < n; ++i) p_[i].vel = newVel[i];
    }
}

void Fluid2DSim::stepWCSPH(double dt) {
    const int n = static_cast<int>(p_.size());
    for (int i = 0; i < n; ++i) p_[i].predPos = p_[i].pos;
    buildNeighbors();

    std::vector<double> pressure(static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        double rho = cfg_.particleMass * poly6(0.0);
        for (int j : neighbors_[i]) {
            Vec2 d = p_[i].pos - p_[j].pos;
            rho += cfg_.particleMass * poly6(d.lenSq());
        }
        p_[i].density = std::max(rho, cfg_.restDensity * 0.1);
        double ratio = p_[i].density / cfg_.restDensity;
        double pTait = cfg_.wcsphStiffness * (std::pow(ratio, 7.0) - 1.0);
        pressure[i] = std::max(0.0, pTait);
    }

    std::vector<Vec2> acc(static_cast<size_t>(n), Vec2{0.0, cfg_.gravityY});
    for (int i = 0; i < n; ++i) {
        double piOverRho2 = pressure[i] / (p_[i].density * p_[i].density);
        for (int j : neighbors_[i]) {
            Vec2 rVec = p_[i].pos - p_[j].pos;
            double rSq = rVec.lenSq();
            double r = std::sqrt(rSq);
            Vec2 g = spikyGrad(rVec, r);

            double pjOverRho2 = pressure[j] / (p_[j].density * p_[j].density);
            acc[i] -= g * (cfg_.particleMass * (piOverRho2 + pjOverRho2));

            Vec2 vRel = p_[i].vel - p_[j].vel;
            double vr = vRel.dot(rVec);
            if (vr < 0.0) {
                double rhoBar = 0.5 * (p_[i].density + p_[j].density);
                double visc = -cfg_.wcsphViscosity * cfg_.h * vr / (rhoBar * (rSq + 0.01 * h2_));
                acc[i] -= g * (cfg_.particleMass * visc);
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        p_[i].vel += acc[i] * dt;
        p_[i].predPos = p_[i].pos + p_[i].vel * dt;
        enforceBoundary(p_[i], 0.25);
        p_[i].pos = p_[i].predPos;
    }
}

void Fluid2DSim::stepDFSPH(double dt) {
    const int n = static_cast<int>(p_.size());
    const double rho0 = cfg_.restDensity;

    for (int i = 0; i < n; ++i) p_[i].predPos = p_[i].pos;
    buildNeighbors();

    auto computeDensityAndAlpha = [&]() {
        for (int i = 0; i < n; ++i) {
            double rho = cfg_.particleMass * poly6(0.0);
            Vec2 sumGrad{0.0, 0.0};
            double sumGradSq = 0.0;
            for (int j : neighbors_[i]) {
                Vec2 rVec = p_[i].predPos - p_[j].predPos;
                double rSq = rVec.lenSq();
                rho += cfg_.particleMass * poly6(rSq);
                Vec2 g = spikyGrad(rVec, std::sqrt(rSq)) * cfg_.particleMass;
                sumGrad += g;
                sumGradSq += g.lenSq();
            }
            p_[i].density = std::max(rho, rho0 * 0.1);
            double denom = sumGrad.lenSq() + sumGradSq;
            p_[i].alpha = (denom > 1e-6) ? (p_[i].density / denom) : 0.0;
        }
    };

    computeDensityAndAlpha();

    for (int i = 0; i < n; ++i) {
        Vec2 visc{0.0, 0.0};
        for (int j : neighbors_[i]) {
            Vec2 rVec = p_[i].pos - p_[j].pos;
            visc += (p_[j].vel - p_[i].vel) * (poly6(rVec.lenSq()) * cfg_.particleMass / p_[j].density);
        }
        p_[i].vel.y += cfg_.gravityY * dt;
        p_[i].vel += visc * 0.02;
    }

    std::vector<double> kappa(static_cast<size_t>(n), 0.0);
    for (int iter = 0; iter < cfg_.dfsphMaxIters; ++iter) {
        double avgErr = 0.0;
        for (int i = 0; i < n; ++i) {
            double drhoDt = 0.0;
            for (int j : neighbors_[i]) {
                Vec2 rVec = p_[i].pos - p_[j].pos;
                Vec2 g = spikyGrad(rVec, rVec.len());
                drhoDt += cfg_.particleMass * (p_[i].vel - p_[j].vel).dot(g);
            }
            double rhoStar = p_[i].density + dt * drhoDt;
            double err = std::max(0.0, rhoStar - rho0);
            avgErr += err / rho0;
            kappa[i] = (err / (dt * dt)) * p_[i].alpha;
        }
        avgErr /= std::max(1, n);
        if (avgErr < cfg_.dfsphDensityErrTol && iter >= 1) break;

        for (int i = 0; i < n; ++i) {
            Vec2 dv{0.0, 0.0};
            double ki = kappa[i] / p_[i].density;
            for (int j : neighbors_[i]) {
                Vec2 rVec = p_[i].pos - p_[j].pos;
                Vec2 g = spikyGrad(rVec, rVec.len());
                double kj = kappa[j] / p_[j].density;
                dv -= g * (dt * cfg_.particleMass * (ki + kj));
            }
            p_[i].vel += dv;
        }
    }

    for (int i = 0; i < n; ++i) {
        p_[i].predPos = p_[i].pos + p_[i].vel * dt;
        enforceBoundary(p_[i], 0.15);
        p_[i].pos = p_[i].predPos;
    }

    buildNeighbors();
    computeDensityAndAlpha();

    for (int iter = 0; iter < cfg_.dfsphMaxIters; ++iter) {
        double avgDiv = 0.0;
        for (int i = 0; i < n; ++i) {
            if (neighbors_[i].size() < 4) {
                kappa[i] = 0.0;
                continue;
            }
            double drhoDt = 0.0;
            for (int j : neighbors_[i]) {
                Vec2 rVec = p_[i].pos - p_[j].pos;
                Vec2 g = spikyGrad(rVec, rVec.len());
                drhoDt += cfg_.particleMass * (p_[i].vel - p_[j].vel).dot(g);
            }
            double posDiv = std::max(0.0, drhoDt);
            avgDiv += (posDiv * dt) / rho0;
            kappa[i] = (posDiv / dt) * p_[i].alpha;
        }
        avgDiv /= std::max(1, n);
        if (avgDiv < cfg_.dfsphDensityErrTol && iter >= 1) break;

        for (int i = 0; i < n; ++i) {
            Vec2 dv{0.0, 0.0};
            double ki = kappa[i] / p_[i].density;
            for (int j : neighbors_[i]) {
                Vec2 rVec = p_[i].pos - p_[j].pos;
                Vec2 g = spikyGrad(rVec, rVec.len());
                double kj = kappa[j] / p_[j].density;
                dv -= g * (dt * cfg_.particleMass * (ki + kj));
            }
            p_[i].vel += dv;
        }
    }
}

double Fluid2DSim::avgPositiveDensityError() const {
    if (p_.empty()) return 0.0;
    double sum = 0.0;
    for (const auto& pt : p_) {
        sum += std::max(0.0, pt.density - cfg_.restDensity) / cfg_.restDensity;
    }
    return sum / static_cast<double>(p_.size());
}

double Fluid2DSim::maxSpeed() const {
    double m = 0.0;
    for (const auto& pt : p_) m = std::max(m, pt.vel.len());
    return m;
}

bool Fluid2DSim::hasNaN() const {
    for (const auto& pt : p_) {
        if (!std::isfinite(pt.pos.x) || !std::isfinite(pt.pos.y) ||
            !std::isfinite(pt.vel.x) || !std::isfinite(pt.vel.y) ||
            !std::isfinite(pt.density)) return true;
    }
    return false;
}

bool Fluid2DSim::allInsideDomain() const {
    for (const auto& pt : p_) {
        if (pt.pos.x < -1e-3 || pt.pos.x > cfg_.domainWidth + 1e-3 ||
            pt.pos.y < -1e-3 || pt.pos.y > cfg_.domainHeight + 1e-3) return false;
    }
    return true;
}

} // namespace mphys
