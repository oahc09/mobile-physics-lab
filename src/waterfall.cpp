#include "mphys/waterfall.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

namespace {
inline InteractiveFogConfig makeWaterfallFogCfg() {
    InteractiveFogConfig fc;
    fc.nx = 36;
    fc.ny = 36;
    fc.dx = 4.8 / 36.0;
    fc.ambientDensity = 0.04;
    fc.refillRate = 0.12;
    fc.velocityDecay = 0.94;
    return fc;
}
} // namespace

WaterfallFogSim::WaterfallFogSim(const WaterfallConfig& cfg)
    : cfg_(cfg), fog_(makeWaterfallFogCfg()) {
    mist_.assign(static_cast<size_t>(fog_.nx() * fog_.ny()), 0.04);
    mistTmp_.assign(mist_.size(), 0.04);
    reset();
}

double WaterfallFogSim::nextRand01() {
    rngState_ ^= rngState_ << 13;
    rngState_ ^= rngState_ >> 17;
    rngState_ ^= rngState_ << 5;
    return static_cast<double>(rngState_ & 0x00FFFFFFu) / static_cast<double>(0x01000000u);
}

double WaterfallFogSim::heightAt(double x, double z) const {
    // 4-step terraced canyon descending along +z (cliff at z < -1.1, plunge pool at z > 0.7)
    double baseH = cfg_.poolY;
    if (z < -1.15)      baseH = 2.45;
    else if (z < -0.45) baseH = 1.75;
    else if (z <  0.20) baseH = 1.05;
    else if (z <  0.75) baseH = 0.52;
    else                baseH = cfg_.poolY;

    // Smooth step transitions slightly so finite-difference normals remain well-behaved
    auto smoothStep = [](double edge0, double edge1, double v) {
        const double t = std::clamp((v - edge0) / (edge1 - edge0), 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    };
    double h = 2.45;
    h -= 0.70 * smoothStep(-1.28, -1.02, z);
    h -= 0.70 * smoothStep(-0.58, -0.32, z);
    h -= 0.53 * smoothStep( 0.08,  0.32, z);
    h -= (0.52 - cfg_.poolY) * smoothStep(0.62, 0.88, z);

    // Canyon gorge walls rising on |x| > 0.75 (also terraced!)
    const double absX = std::abs(x);
    if (absX > 0.65) {
        const double wall = smoothStep(0.65, 1.95, absX) * 1.45;
        // Quantize gently into topographic contour steps
        const double stepped = std::floor(wall * 4.0 + 0.5) / 4.0;
        h += 0.65 * wall + 0.35 * stepped;
    }

    // Subtle rocky contour ripple
    h += 0.03 * std::sin(x * 2.8) * std::cos(z * 2.5);
    (void)baseH;
    return std::max(cfg_.poolY, h);
}

Vec3 WaterfallFogSim::normalAt(double x, double z) const {
    const double e = 0.06;
    const double hx = (heightAt(x + e, z) - heightAt(x - e, z)) / (2.0 * e);
    const double hz = (heightAt(x, z + e) - heightAt(x, z - e)) / (2.0 * e);
    return Vec3{-hx, 1.0, -hz}.normalized();
}

void WaterfallFogSim::reset() {
    particles_.clear();
    fog_ = InteractiveFog2D(makeWaterfallFogCfg());
    std::fill(mist_.begin(), mist_.end(), 0.04);
    std::fill(mistTmp_.begin(), mistTmp_.end(), 0.04);
    rngState_ = 0x13579BDFu;
    emitAccum_ = 0.0;
}

void WaterfallFogSim::step(double dt) {
    // 1. Emit continuous waterfall stream from top cliff lip
    emitAccum_ += cfg_.flowRate * (dt * 60.0);
    const int nEmit = static_cast<int>(emitAccum_);
    emitAccum_ -= nEmit;

    for (int i = 0; i < nEmit; ++i) {
        if (static_cast<int>(particles_.size()) >= cfg_.maxParticles) break;
        WaterfallParticle wp;
        const double rx = (nextRand01() - 0.5) * 0.95;
        const double rz = -1.78 + (nextRand01() - 0.5) * 0.14;
        wp.pos = {rx, heightAt(rx, rz) + 0.06, rz};
        wp.vel = {(nextRand01() - 0.5) * 0.35, 0.15, 1.35 + nextRand01() * 0.55};
        wp.life = 3.2f;
        wp.splashed = false;
        particles_.push_back(wp);
    }

    const int nx = fog_.nx(), nz = fog_.ny();
    const double halfD = cfg_.domainHalf;
    const double span = 2.0 * halfD;

    // 2. Integrate particles, collide with terraced heightfield, inject mist on pool impact
    size_t writeIdx = 0;
    for (size_t i = 0; i < particles_.size(); ++i) {
        auto& p = particles_[i];
        p.life -= static_cast<float>(dt);
        if (p.life <= 0.0f) continue;

        p.vel.y += cfg_.gravityY * dt;
        p.vel = p.vel * (1.0 - 0.18 * dt);
        p.pos = p.pos + p.vel * dt;

        // Keep within canyon bounds
        if (std::abs(p.pos.x) > halfD - 0.05 || std::abs(p.pos.z) > halfD - 0.05) continue;

        const double hSurf = heightAt(p.pos.x, p.pos.z);
        if (p.pos.y < hSurf + 0.02) {
            p.pos.y = hSurf + 0.02;
            const Vec3 n = normalAt(p.pos.x, p.pos.z);
            const double vn = p.vel.dot(n);
            const double impactSpeed = std::max(0.0, -vn);
            if (vn < 0.0) {
                const double e = std::clamp(cfg_.restitution, 0.0, 0.85);
                p.vel = p.vel - n * ((1.0 + e) * vn);
                // Add slight rock-ledge splash scatter
                p.vel.x += (nextRand01() - 0.5) * impactSpeed * 0.25;
                p.vel.z += 0.18 * impactSpeed;
            }
            // Pool impact zone (z > 0.55 and near poolY): inject mist & outward velocity into fog
            if (p.pos.z > 0.45 && hSurf <= cfg_.poolY + 0.15 && impactSpeed > 0.4) {
                const double wx = p.pos.x + halfD;
                const double wz = p.pos.z + halfD;
                const double outX = p.pos.x * 1.4;
                const double outZ = (p.pos.z - 0.85) * 1.4 + 0.8;
                fog_.addCharacterWake(wx, wz, outX, outZ, 0.48);

                const int gx = std::clamp(static_cast<int>((wx / span) * (nx - 1)), 1, nx - 2);
                const int gz = std::clamp(static_cast<int>((wz / span) * (nz - 1)), 1, nz - 2);
                const double addM = std::clamp(impactSpeed * 0.032, 0.015, 0.18);
                for (int dz = -2; dz <= 2; ++dz) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        const int ix = std::clamp(gx + dx, 0, nx - 1);
                        const int iz = std::clamp(gz + dz, 0, nz - 1);
                        const double w = std::exp(-0.45 * (dx * dx + dz * dz));
                        double& mCell = mist_[static_cast<size_t>(iz * nx + ix)];
                        mCell = std::min(1.0, mCell + addM * w);
                    }
                }
                if (!p.splashed) {
                    p.splashed = true;
                    p.life = std::min(p.life, 0.45f);
                }
            }
        }
        particles_[writeIdx++] = p;
    }
    particles_.resize(writeIdx);

    // 3. Step InteractiveFog2D velocity field and semi-Lagrangian advect + diffuse mist_
    fog_.step(dt);
    const auto& vx = fog_.velX();
    const auto& vz = fog_.velY();
    const double invDx = static_cast<double>(nx) / span;
    const double decay = std::clamp(cfg_.fogDissipation, 0.01, 0.8);

    auto sampleMist = [&](double gx, double gz) -> double {
        gx = std::clamp(gx, 0.0, static_cast<double>(nx - 1) - 1e-6);
        gz = std::clamp(gz, 0.0, static_cast<double>(nz - 1) - 1e-6);
        const int x0 = static_cast<int>(gx), z0 = static_cast<int>(gz);
        const double tx = gx - x0, tz = gz - z0;
        const double m00 = mist_[static_cast<size_t>(z0 * nx + x0)];
        const double m10 = mist_[static_cast<size_t>(z0 * nx + x0 + 1)];
        const double m01 = mist_[static_cast<size_t>((z0 + 1) * nx + x0)];
        const double m11 = mist_[static_cast<size_t>((z0 + 1) * nx + x0 + 1)];
        return (m00 * (1.0 - tx) + m10 * tx) * (1.0 - tz) + (m01 * (1.0 - tx) + m11 * tx) * tz;
    };

    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t id = static_cast<size_t>(j * nx + i);
            const double px = static_cast<double>(i) - vx[id] * dt * invDx;
            const double pz = static_cast<double>(j) - vz[id] * dt * invDx;
            double adv = sampleMist(px, pz);
            // Gentle 5-point diffusion so mist billows smoothly across the canyon pool
            const int iL = std::max(0, i - 1), iR = std::min(nx - 1, i + 1);
            const int jD = std::max(0, j - 1), jU = std::min(nz - 1, j + 1);
            const double avgN = 0.25 * (mist_[static_cast<size_t>(j * nx + iL)] +
                                        mist_[static_cast<size_t>(j * nx + iR)] +
                                        mist_[static_cast<size_t>(jD * nx + i)] +
                                        mist_[static_cast<size_t>(jU * nx + i)]);
            adv = adv * 0.92 + avgN * 0.08;
            adv += (0.04 - adv) * decay * dt;
            mistTmp_[id] = std::clamp(adv, 0.0, 1.0);
        }
    }
    mist_.swap(mistTmp_);
}

double WaterfallFogSim::averagePoolMist() const {
    const int nx = fog_.nx(), nz = fog_.ny();
    double sum = 0.0;
    int cnt = 0;
    for (int j = nz / 2; j < nz - 1; ++j) {
        for (int i = nx / 4; i < (3 * nx) / 4; ++i) {
            sum += mist_[static_cast<size_t>(j * nx + i)];
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum / cnt) : 0.0;
}

double WaterfallFogSim::maxTerrainPenetration() const {
    double maxPen = 0.0;
    for (const auto& p : particles_) {
        const double h = heightAt(p.pos.x, p.pos.z);
        if (p.pos.y < h) maxPen = std::max(maxPen, h - p.pos.y);
    }
    return maxPen;
}

double WaterfallFogSim::minMistDensity() const {
    double mn = 1.0;
    for (double v : mist_) mn = std::min(mn, v);
    return mn;
}

bool WaterfallFogSim::hasNaN() const {
    for (const auto& p : particles_) {
        if (!std::isfinite(p.pos.x) || !std::isfinite(p.pos.y) || !std::isfinite(p.pos.z)) return true;
    }
    for (double v : mist_) {
        if (!std::isfinite(v)) return true;
    }
    return fog_.hasNaN();
}

} // namespace mphys
