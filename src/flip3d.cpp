#include "mphys/flip3d.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

namespace {
constexpr double kTwoPi = 6.28318530717958647692;

inline double nextRand01(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return static_cast<double>(s & 0x00FFFFFFu) / static_cast<double>(0x01000000u);
}
} // namespace

FlipFluid3D::FlipFluid3D(const Flip3DConfig& cfg) : cfg_(cfg) {
    const size_t nU = static_cast<size_t>((cfg_.nx + 1) * cfg_.ny * cfg_.nz);
    const size_t nV = static_cast<size_t>(cfg_.nx * (cfg_.ny + 1) * cfg_.nz);
    const size_t nW = static_cast<size_t>(cfg_.nx * cfg_.ny * (cfg_.nz + 1));
    const size_t nC = static_cast<size_t>(cfg_.nx * cfg_.ny * cfg_.nz);

    u_.assign(nU, 0.0); uPrev_.assign(nU, 0.0); uWeight_.assign(nU, 0.0);
    v_.assign(nV, 0.0); vPrev_.assign(nV, 0.0); vWeight_.assign(nV, 0.0);
    w_.assign(nW, 0.0); wPrev_.assign(nW, 0.0); wWeight_.assign(nW, 0.0);
    cellType_.assign(nC, AIR);
    reset();
}

void FlipFluid3D::setFlipRatio(double r) {
    cfg_.flipRatio = std::clamp(r, 0.0, 1.0);
}

void FlipFluid3D::setWaveParams(double amp, double freq) {
    cfg_.waveAmplitude = std::clamp(amp, 0.0, 0.65);
    cfg_.waveFrequency = std::clamp(freq, 0.1, 2.5);
}

void FlipFluid3D::triggerWavePulse(double impulseSpeed) {
    pulseVel_ = std::clamp(impulseSpeed, 0.5, 5.0);
}

void FlipFluid3D::reset() {
    time_ = 0.0;
    paddleX_ = cfg_.dx;
    paddleVel_ = 0.0;
    pulseVel_ = 0.0;
    lastPreDiv_ = 0.0;
    lastPostDiv_ = 0.0;
    rngState_ = 0x9E3779B9u;

    particles_.clear();
    diffuse_.clear();

    // Fill a rich wave-tank block: left wave crest + resting basin body (~1800 particles)
    const double dx = cfg_.dx;
    const double lx = domainX();
    const double ly = domainY();
    const double lz = domainZ();
    const double step = dx * 0.56;

    for (double x = dx * 1.3; x < lx - dx * 1.25; x += step) {
        // Elevated wave block on the left third to immediately kick off a curling wave
        const double maxH = (x < lx * 0.36) ? (ly * 0.56) : (ly * 0.34);
        for (double y = dx * 1.25; y < maxH; y += step) {
            for (double z = dx * 1.25; z < lz - dx * 1.25; z += step) {
                const double jx = (nextRand01(rngState_) - 0.5) * step * 0.25;
                const double jy = (nextRand01(rngState_) - 0.5) * step * 0.25;
                const double jz = (nextRand01(rngState_) - 0.5) * step * 0.25;
                FlipParticle3D fp;
                fp.pos = {std::clamp(x + jx, dx * 1.05, lx - dx * 1.05),
                          std::clamp(y + jy, dx * 1.05, ly - dx * 1.05),
                          std::clamp(z + jz, dx * 1.05, lz - dx * 1.05)};
                fp.vel = {(x < lx * 0.36) ? 0.85 : 0.0, 0.0, 0.0};
                particles_.push_back(fp);
            }
        }
    }
}

void FlipFluid3D::transferP2G() {
    std::fill(u_.begin(), u_.end(), 0.0); std::fill(uWeight_.begin(), uWeight_.end(), 0.0);
    std::fill(v_.begin(), v_.end(), 0.0); std::fill(vWeight_.begin(), vWeight_.end(), 0.0);
    std::fill(w_.begin(), w_.end(), 0.0); std::fill(wWeight_.begin(), wWeight_.end(), 0.0);
    std::fill(cellType_.begin(), cellType_.end(), AIR);

    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const double invDx = 1.0 / cfg_.dx;

    // Mark outer 1-cell border + wave paddle cells as SOLID
    const int paddleCell = std::clamp(static_cast<int>(std::floor(paddleX_ * invDx)), 1, nx - 3);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                if (i <= paddleCell - 1 || i == nx - 1 || j == 0 || j == ny - 1 || k == 0 || k == nz - 1) {
                    cellType_[cIdx(i, j, k)] = SOLID;
                }
            }
        }
    }

    auto splatAxis = [&](double gx, double gy, double gz, double val,
                         int dimX, int dimY, int dimZ,
                         std::vector<double>& field, std::vector<double>& weight,
                         int axis) {
        gx = std::clamp(gx, 0.0, static_cast<double>(dimX - 1) - 1e-6);
        gy = std::clamp(gy, 0.0, static_cast<double>(dimY - 1) - 1e-6);
        gz = std::clamp(gz, 0.0, static_cast<double>(dimZ - 1) - 1e-6);
        const int i0 = static_cast<int>(gx), j0 = static_cast<int>(gy), k0 = static_cast<int>(gz);
        const double tx = gx - i0, ty = gy - j0, tz = gz - k0;
        const double wx[2] = {1.0 - tx, tx};
        const double wy[2] = {1.0 - ty, ty};
        const double wz[2] = {1.0 - tz, tz};

        for (int dk = 0; dk < 2; ++dk) {
            for (int dj = 0; dj < 2; ++dj) {
                for (int di = 0; di < 2; ++di) {
                    const double wt = wx[di] * wy[dj] * wz[dk];
                    const size_t id = (axis == 0) ? uIdx(i0 + di, j0 + dj, k0 + dk)
                                    : (axis == 1) ? vIdx(i0 + di, j0 + dj, k0 + dk)
                                                  : wIdx(i0 + di, j0 + dj, k0 + dk);
                    field[id] += val * wt;
                    weight[id] += wt;
                }
            }
        }
    };

    for (const auto& p : particles_) {
        const int ci = std::clamp(static_cast<int>(p.pos.x * invDx), 1, nx - 2);
        const int cj = std::clamp(static_cast<int>(p.pos.y * invDx), 1, ny - 2);
        const int ck = std::clamp(static_cast<int>(p.pos.z * invDx), 1, nz - 2);
        if (cellType_[cIdx(ci, cj, ck)] != SOLID) {
            cellType_[cIdx(ci, cj, ck)] = FLUID;
        }
        splatAxis(p.pos.x * invDx, p.pos.y * invDx - 0.5, p.pos.z * invDx - 0.5, p.vel.x,
                  nx + 1, ny, nz, u_, uWeight_, 0);
        splatAxis(p.pos.x * invDx - 0.5, p.pos.y * invDx, p.pos.z * invDx - 0.5, p.vel.y,
                  nx, ny + 1, nz, v_, vWeight_, 1);
        splatAxis(p.pos.x * invDx - 0.5, p.pos.y * invDx - 0.5, p.pos.z * invDx, p.vel.z,
                  nx, ny, nz + 1, w_, wWeight_, 2);
    }

    for (size_t i = 0; i < u_.size(); ++i) if (uWeight_[i] > 1e-9) u_[i] /= uWeight_[i];
    for (size_t i = 0; i < v_.size(); ++i) if (vWeight_[i] > 1e-9) v_[i] /= vWeight_[i];
    for (size_t i = 0; i < w_.size(); ++i) if (wWeight_[i] > 1e-9) w_[i] /= wWeight_[i];

    // Save pre-force/pre-projection grid velocities for FLIP delta
    uPrev_ = u_;
    vPrev_ = v_;
    wPrev_ = w_;
}

double FlipFluid3D::computeMaxFluidDivergence() const {
    double maxDiv = 0.0;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    for (int k = 1; k < nz - 1; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                if (cellType_[cIdx(i, j, k)] != FLUID) continue;
                const double div =
                    (u_[uIdx(i + 1, j, k)] - u_[uIdx(i, j, k)]) +
                    (v_[vIdx(i, j + 1, k)] - v_[vIdx(i, j, k)]) +
                    (w_[wIdx(i, j, k + 1)] - w_[wIdx(i, j, k)]);
                maxDiv = std::max(maxDiv, std::abs(div));
            }
        }
    }
    return maxDiv;
}

void FlipFluid3D::projectIncompressible(double dt) {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const double invDx = 1.0 / cfg_.dx;
    const int paddleCell = std::clamp(static_cast<int>(std::floor(paddleX_ * invDx)), 1, nx - 3);

    // Apply gravity to v faces touching fluid
    for (int k = 1; k < nz - 1; ++k) {
        for (int j = 1; j < ny; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                if (cellType_[cIdx(i, j, k)] == FLUID || cellType_[cIdx(i, j - 1, k)] == FLUID) {
                    v_[vIdx(i, j, k)] += cfg_.gravityY * dt;
                }
            }
        }
    }

    // Enforce solid boundary & moving wave-maker paddle velocities
    auto enforceBoundaries = [&]() {
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i <= paddleCell; ++i) {
                    u_[uIdx(i, j, k)] = (i == paddleCell) ? paddleVel_ : 0.0;
                }
                u_[uIdx(nx - 1, j, k)] = 0.0;
                u_[uIdx(nx, j, k)] = 0.0;
            }
        }
        for (int k = 0; k < nz; ++k) {
            for (int i = 0; i < nx; ++i) {
                v_[vIdx(i, 0, k)] = 0.0;
                v_[vIdx(i, 1, k)] = std::max(0.0, v_[vIdx(i, 1, k)]);
                v_[vIdx(i, ny - 1, k)] = std::min(0.0, v_[vIdx(i, ny - 1, k)]);
                v_[vIdx(i, ny, k)] = 0.0;
            }
        }
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                w_[wIdx(i, j, 0)] = 0.0;
                w_[wIdx(i, j, 1)] = std::max(0.0, w_[wIdx(i, j, 1)]);
                w_[wIdx(i, j, nz - 1)] = std::min(0.0, w_[wIdx(i, j, nz - 1)]);
                w_[wIdx(i, j, nz)] = 0.0;
            }
        }
    };

    enforceBoundaries();
    lastPreDiv_ = computeMaxFluidDivergence();

    // Red-Black Gauss-Seidel / SOR divergence-free pressure projection
    const double omega = std::clamp(cfg_.overRelaxation, 1.0, 1.9);
    for (int iter = 0; iter < cfg_.pressureIters; ++iter) {
        for (int color = 0; color < 2; ++color) {
            for (int k = 1; k < nz - 1; ++k) {
                for (int j = 1; j < ny - 1; ++j) {
                    for (int i = 1; i < nx - 1; ++i) {
                        if (((i + j + k) & 1) != color) continue;
                        if (cellType_[cIdx(i, j, k)] != FLUID) continue;

                        const double sx0 = (cellType_[cIdx(i - 1, j, k)] != SOLID) ? 1.0 : 0.0;
                        const double sx1 = (cellType_[cIdx(i + 1, j, k)] != SOLID) ? 1.0 : 0.0;
                        const double sy0 = (cellType_[cIdx(i, j - 1, k)] != SOLID) ? 1.0 : 0.0;
                        const double sy1 = (cellType_[cIdx(i, j + 1, k)] != SOLID) ? 1.0 : 0.0;
                        const double sz0 = (cellType_[cIdx(i, j, k - 1)] != SOLID) ? 1.0 : 0.0;
                        const double sz1 = (cellType_[cIdx(i, j, k + 1)] != SOLID) ? 1.0 : 0.0;
                        const double sSum = sx0 + sx1 + sy0 + sy1 + sz0 + sz1;
                        if (sSum < 1e-6) continue;

                        const double div =
                            (u_[uIdx(i + 1, j, k)] - u_[uIdx(i, j, k)]) +
                            (v_[vIdx(i, j + 1, k)] - v_[vIdx(i, j, k)]) +
                            (w_[wIdx(i, j, k + 1)] - w_[wIdx(i, j, k)]);
                        const double pCorr = (-div / sSum) * omega;

                        u_[uIdx(i,     j, k)] -= pCorr * sx0;
                        u_[uIdx(i + 1, j, k)] += pCorr * sx1;
                        v_[vIdx(i, j,     k)] -= pCorr * sy0;
                        v_[vIdx(i, j + 1, k)] += pCorr * sy1;
                        w_[wIdx(i, j, k    )] -= pCorr * sz0;
                        w_[wIdx(i, j, k + 1)] += pCorr * sz1;
                    }
                }
            }
        }
    }

    lastPostDiv_ = computeMaxFluidDivergence();
}

Vec3 FlipFluid3D::sampleGridVelocity(const Vec3& p, const std::vector<double>& uF,
                                     const std::vector<double>& vF, const std::vector<double>& wF) const {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const double invDx = 1.0 / cfg_.dx;

    auto trilerp = [&](double gx, double gy, double gz, int dimX, int dimY, int dimZ,
                       const std::vector<double>& f, int axis) -> double {
        gx = std::clamp(gx, 0.0, static_cast<double>(dimX - 1) - 1e-6);
        gy = std::clamp(gy, 0.0, static_cast<double>(dimY - 1) - 1e-6);
        gz = std::clamp(gz, 0.0, static_cast<double>(dimZ - 1) - 1e-6);
        const int i0 = static_cast<int>(gx), j0 = static_cast<int>(gy), k0 = static_cast<int>(gz);
        const double tx = gx - i0, ty = gy - j0, tz = gz - k0;
        const double wx[2] = {1.0 - tx, tx};
        const double wy[2] = {1.0 - ty, ty};
        const double wz[2] = {1.0 - tz, tz};
        double sum = 0.0;
        for (int dk = 0; dk < 2; ++dk) {
            for (int dj = 0; dj < 2; ++dj) {
                for (int di = 0; di < 2; ++di) {
                    const size_t id = (axis == 0) ? uIdx(i0 + di, j0 + dj, k0 + dk)
                                    : (axis == 1) ? vIdx(i0 + di, j0 + dj, k0 + dk)
                                                  : wIdx(i0 + di, j0 + dj, k0 + dk);
                    sum += f[id] * (wx[di] * wy[dj] * wz[dk]);
                }
            }
        }
        return sum;
    };

    return {
        trilerp(p.x * invDx, p.y * invDx - 0.5, p.z * invDx - 0.5, nx + 1, ny, nz, uF, 0),
        trilerp(p.x * invDx - 0.5, p.y * invDx, p.z * invDx - 0.5, nx, ny + 1, nz, vF, 1),
        trilerp(p.x * invDx - 0.5, p.y * invDx - 0.5, p.z * invDx, nx, ny, nz + 1, wF, 2)
    };
}

void FlipFluid3D::transferG2P() {
    const double alpha = cfg_.flipRatio;
    for (auto& p : particles_) {
        const Vec3 vPic = sampleGridVelocity(p.pos, u_, v_, w_);
        const Vec3 vOld = sampleGridVelocity(p.pos, uPrev_, vPrev_, wPrev_);
        const Vec3 vFlip = p.vel + (vPic - vOld);
        p.vel = vPic * (1.0 - alpha) + vFlip * alpha;
    }
}

void FlipFluid3D::step(double dt) {
    time_ += dt;
    const double dx = cfg_.dx;

    // Update oscillating left wave-maker paddle + optional wave pulse
    const double basePad = dx * 1.15;
    const double prevPad = paddleX_;
    paddleX_ = basePad + cfg_.waveAmplitude * 0.5 * (1.0 - std::cos(kTwoPi * cfg_.waveFrequency * time_));
    paddleVel_ = (paddleX_ - prevPad) / std::max(1e-6, dt) + pulseVel_;
    pulseVel_ *= 0.82;

    transferP2G();
    projectIncompressible(dt);
    transferG2P();

    const double minX = std::max(dx * 1.05, paddleX_ + dx * 0.15);
    const double maxX = domainX() - dx * 1.05;
    const double minY = dx * 1.05;
    const double maxY = domainY() - dx * 1.05;
    const double minZ = dx * 1.05;
    const double maxZ = domainZ() - dx * 1.05;
    const double invDx = 1.0 / dx;

    // RK2 advection of fluid particles + spray/foam crest emission
    for (auto& p : particles_) {
        const Vec3 v1 = p.vel;
        const Vec3 mid = p.pos + v1 * (0.5 * dt);
        const Vec3 vMid = sampleGridVelocity(mid, u_, v_, w_);
        const Vec3 vAdv = v1 * 0.5 + vMid * 0.5;
        p.pos = p.pos + vAdv * dt;

        // Clamp against container walls and moving paddle
        if (p.pos.x < minX) { p.pos.x = minX; if (p.vel.x < paddleVel_) p.vel.x = paddleVel_; }
        if (p.pos.x > maxX) { p.pos.x = maxX; if (p.vel.x > 0.0) p.vel.x *= -0.15; }
        if (p.pos.y < minY) { p.pos.y = minY; if (p.vel.y < 0.0) p.vel.y = 0.0; }
        if (p.pos.y > maxY) { p.pos.y = maxY; if (p.vel.y > 0.0) p.vel.y = 0.0; }
        if (p.pos.z < minZ) { p.pos.z = minZ; if (p.vel.z < 0.0) p.vel.z *= -0.15; }
        if (p.pos.z > maxZ) { p.pos.z = maxZ; if (p.vel.z > 0.0) p.vel.z *= -0.15; }

        // Emit spray/foam secondary particles near energetic wave crests bordering AIR
        if (cfg_.enableDiffuse && static_cast<int>(diffuse_.size()) < cfg_.maxDiffuseParticles) {
            const double spd = p.vel.len();
            const int ci = std::clamp(static_cast<int>(p.pos.x * invDx), 1, cfg_.nx - 2);
            const int cj = std::clamp(static_cast<int>(p.pos.y * invDx), 1, cfg_.ny - 2);
            const int ck = std::clamp(static_cast<int>(p.pos.z * invDx), 1, cfg_.nz - 2);
            const bool nearSurface = (cj + 1 < cfg_.ny && cellType_[cIdx(ci, cj + 1, ck)] == AIR);
            if (nearSurface && spd > 0.95 && nextRand01(rngState_) < 0.14) {
                DiffuseParticle3D dp;
                dp.pos = p.pos + Vec3{0.0, dx * 0.25, 0.0};
                dp.vel = p.vel * 1.12 + Vec3{(nextRand01(rngState_) - 0.5) * 0.5,
                                             0.35 + nextRand01(rngState_) * 0.65,
                                             (nextRand01(rngState_) - 0.5) * 0.5};
                dp.maxLife = 0.55f + static_cast<float>(nextRand01(rngState_)) * 0.65f;
                dp.life = dp.maxLife;
                dp.kind = (p.vel.y > 0.25) ? DiffuseKind::Spray : DiffuseKind::Foam;
                diffuse_.push_back(dp);
            }
        }
    }

    // Advect and decay diffuse spray/foam particles
    size_t writeIdx = 0;
    for (size_t i = 0; i < diffuse_.size(); ++i) {
        auto& dp = diffuse_[i];
        dp.life -= static_cast<float>(dt);
        if (dp.life <= 0.0f) continue;
        if (dp.kind == DiffuseKind::Spray) {
            dp.vel.y += cfg_.gravityY * dt * 0.85;
            dp.vel = dp.vel * 0.99;
        } else {
            const Vec3 gv = sampleGridVelocity(dp.pos, u_, v_, w_);
            dp.vel = dp.vel * 0.7 + gv * 0.3;
        }
        dp.pos = dp.pos + dp.vel * dt;
        dp.pos.x = std::clamp(dp.pos.x, minX, maxX);
        dp.pos.y = std::clamp(dp.pos.y, minY, maxY);
        dp.pos.z = std::clamp(dp.pos.z, minZ, maxZ);
        diffuse_[writeIdx++] = dp;
    }
    diffuse_.resize(writeIdx);
}

bool FlipFluid3D::allInsideDomain() const {
    const double lx = domainX(), ly = domainY(), lz = domainZ();
    for (const auto& p : particles_) {
        if (p.pos.x < 0.0 || p.pos.x > lx || p.pos.y < 0.0 || p.pos.y > ly || p.pos.z < 0.0 || p.pos.z > lz) {
            return false;
        }
    }
    return true;
}

bool FlipFluid3D::hasNaN() const {
    for (const auto& p : particles_) {
        if (!std::isfinite(p.pos.x) || !std::isfinite(p.pos.y) || !std::isfinite(p.pos.z) ||
            !std::isfinite(p.vel.x) || !std::isfinite(p.vel.y) || !std::isfinite(p.vel.z)) return true;
    }
    return false;
}

} // namespace mphys
