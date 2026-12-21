#include "mphys/droplet_sph.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

namespace {
constexpr double kPi = 3.14159265358979323846;

// 2D Poly6 kernel
inline double poly6(double r2, double h) {
    const double h2 = h * h;
    if (r2 >= h2) return 0.0;
    const double d = h2 - r2;
    const double coeff = 4.0 / (kPi * std::pow(h, 8));
    return coeff * d * d * d;
}

// 2D Spiky gradient scalar factor: gradW = factor * (r_vec / r)
inline double spikyGradMag(double r, double h) {
    if (r <= 1e-9 || r >= h) return 0.0;
    const double d = h - r;
    const double coeff = -30.0 / (kPi * std::pow(h, 5));
    return coeff * d * d;
}

// Akinci 2013 Cohesion kernel C(r): attractive for h/2 < r <= h, repulsive for 0 < r <= h/2
inline double akinciCohesion(double r, double h) {
    if (r <= 1e-9 || r >= h) return 0.0;
    const double h6 = std::pow(h, 6);
    const double h9 = std::pow(h, 9);
    const double coeff = 32.0 / (kPi * h9);
    const double hr = h - r;
    const double base = hr * hr * hr * r * r * r;
    if (2.0 * r > h) {
        return coeff * base;
    } else {
        return coeff * (2.0 * base - h6 / 64.0);
    }
}

// Akinci 2013 Adhesion kernel A(r): positive attraction near solid boundary for h/2 < r <= h
inline double akinciAdhesion(double r, double h) {
    if (r <= 0.5 * h || r >= h) return 0.0;
    const double coeff = 0.007 / std::pow(h, 3.25);
    const double term = (-4.0 * r * r / h) + 6.0 * r - 2.0 * h;
    if (term <= 0.0) return 0.0;
    return coeff * std::pow(term, 0.25);
}

} // namespace

DropletSph2D::DropletSph2D(const DropletSphConfig& cfg) : cfg_(cfg) {
    reset();
}

void DropletSph2D::buildWellBoundary() {
    boundary_.clear();
    if (cfg_.mode != DropletMode::MicroplateWell) return;
    const double sp = cfg_.smoothingH * 0.42;
    // Left wall, right wall, and bottom wall (2 layers for solid density support)
    for (int layer = 0; layer < 2; ++layer) {
        const double off = layer * sp;
        for (double y = cfg_.wellBottom; y <= cfg_.wellTop; y += sp) {
            boundary_.push_back({cfg_.wellLeft - off, y});
            boundary_.push_back({cfg_.wellRight + off, y});
        }
        for (double x = cfg_.wellLeft; x <= cfg_.wellRight; x += sp) {
            boundary_.push_back({x, cfg_.wellBottom - off});
        }
    }
}

void DropletSph2D::reset() {
    particles_.clear();
    buildWellBoundary();
    const double sp = cfg_.smoothingH * 0.52;

    if (cfg_.mode == DropletMode::ZeroGravityBlob) {
        // Initial elongated 2.6 : 1 rectangular liquid patch in zero gravity
        const int nx = 16, ny = 6;
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                DropletParticle2D p;
                p.pos = {(i - (nx - 1) * 0.5) * sp, (j - (ny - 1) * 0.5) * sp};
                particles_.push_back(p);
            }
        }
    } else {
        // 96-well microplate bottom pool (~130 particles) + suspended pipette droplet
        const double x0 = cfg_.wellLeft + sp * 0.65;
        const double x1 = cfg_.wellRight - sp * 0.65;
        for (int row = 0; row < 6; ++row) {
            const double y = cfg_.wellBottom + sp * (0.65 + row);
            for (double x = x0; x <= x1 + 1e-6; x += sp) {
                DropletParticle2D p;
                p.pos = {x, y};
                particles_.push_back(p);
            }
        }
        emitPipetteDroplet();
    }
}

void DropletSph2D::emitPipetteDroplet() {
    if (cfg_.mode != DropletMode::MicroplateWell) return;
    const double sp = cfg_.smoothingH * 0.50;
    const double cx = 0.0;
    const double cy = cfg_.wellTop - 0.22;
    for (int j = -2; j <= 2; ++j) {
        for (int i = -2; i <= 2; ++i) {
            if (i * i + j * j > 5) continue;
            DropletParticle2D p;
            p.pos = {cx + i * sp, cy + j * sp};
            p.vel = {0.0, -0.55};
            particles_.push_back(p);
        }
    }
}

void DropletSph2D::stepSub(double sdt) {
    const size_t n = particles_.size();
    const double h = cfg_.smoothingH;
    const double h2 = h * h;
    const double m = cfg_.particleMass;
    const double rho0 = cfg_.restDensity;

    // 1. Density & Pressure (Tait-like linear EOS)
    for (size_t i = 0; i < n; ++i) {
        double rho = m * poly6(0.0, h);
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const Vec2 d = particles_[i].pos - particles_[j].pos;
            const double r2 = d.x * d.x + d.y * d.y;
            if (r2 < h2) rho += m * poly6(r2, h);
        }
        // Weak boundary density contribution so fluid doesn't clump into walls
        for (const auto& bp : boundary_) {
            const Vec2 d = particles_[i].pos - bp;
            const double r2 = d.x * d.x + d.y * d.y;
            if (r2 < h2) rho += 0.45 * m * poly6(r2, h);
        }
        particles_[i].density = std::max(rho0 * 0.35, rho);
        particles_[i].pressure = cfg_.stiffness * std::max(0.0, particles_[i].density - rho0);
    }

    // 2. Color-field surface normals for Akinci curvature force
    for (size_t i = 0; i < n; ++i) {
        Vec2 nrm{0.0, 0.0};
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const Vec2 d = particles_[i].pos - particles_[j].pos;
            const double r2 = d.x * d.x + d.y * d.y;
            if (r2 < h2 && r2 > 1e-12) {
                const double r = std::sqrt(r2);
                const double gMag = spikyGradMag(r, h);
                nrm = nrm + d * ((h * (m / particles_[j].density) * gMag) / r);
            }
        }
        particles_[i].normal = nrm;
    }

    // 3. Pressure + Viscosity + Akinci Cohesion + Akinci Curvature + Wall Adhesion
    const double grav = (cfg_.mode == DropletMode::ZeroGravityBlob) ? 0.0 : cfg_.gravityY;
    for (size_t i = 0; i < n; ++i) {
        Vec2 f{0.0, grav * m};
        const auto& pi = particles_[i];

        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const auto& pj = particles_[j];
            const Vec2 d = pi.pos - pj.pos;
            const double r2 = d.x * d.x + d.y * d.y;
            if (r2 >= h2 || r2 < 1e-12) continue;
            const double r = std::sqrt(r2);
            const Vec2 dir = d * (1.0 / r);

            // Symmetric pressure gradient force
            const double pTerm = (pi.pressure / (pi.density * pi.density)) +
                                 (pj.pressure / (pj.density * pj.density));
            const double gMag = spikyGradMag(r, h);
            f = f - dir * (m * m * pTerm * gMag);

            // Artificial viscosity
            const Vec2 dv = pj.vel - pi.vel;
            const double wVis = (h - r) / h;
            f = f + dv * (cfg_.viscosity * m * wVis);

            // Akinci 2013 Surface Tension: Cohesion + Curvature
            const double kCorr = (2.0 * rho0) / (pi.density + pj.density);
            const double coh = akinciCohesion(r, h);
            // Scale factor normalized for 2D unit system
            const double stScale = cfg_.surfaceTension * 0.018;
            const Vec2 fCoh = dir * (-stScale * m * m * coh);
            const Vec2 fCurv = (pi.normal - pj.normal) * (-stScale * 0.12 * m);
            f = f + (fCoh + fCurv) * kCorr;
        }

        // Solid-Liquid Wall Adhesion (Akinci 2013) + capillary wall climb near vertical walls
        if (cfg_.mode == DropletMode::MicroplateWell && !boundary_.empty()) {
            const double adhH = h * 1.45;
            const double adhH2 = adhH * adhH;
            for (const auto& bp : boundary_) {
                const Vec2 d = pi.pos - bp;
                const double r2 = d.x * d.x + d.y * d.y;
                if (r2 >= adhH2 || r2 < 1e-12) continue;
                const double r = std::sqrt(r2);
                const Vec2 dir = d * (1.0 / r);
                const double aVal = akinciAdhesion(r, adhH);
                // Positive adhesionStrength attracts fluid to wall; negative repels (hydrophobic)
                f = f - dir * (cfg_.adhesionStrength * m * aVal * 120.0);
            }
            // Hydrophilic capillary meniscus lift along the vertical side walls when near contact line
            const double distL = pi.pos.x - cfg_.wellLeft;
            const double distR = cfg_.wellRight - pi.pos.x;
            const double minWallDist = std::min(distL, distR);
            if (minWallDist < h * 1.65 && pi.pos.y > cfg_.wellBottom + h * 0.5) {
                const double wFalloff = 1.0 - (minWallDist / (h * 1.65));
                // Pull upward for hydrophilic (adhesion > 0), depress slightly for hydrophobic (adhesion < 0)
                f.y += cfg_.adhesionStrength * m * wFalloff * 2.15;
                // Gentle pull toward the wall for hydrophilic, away for hydrophobic
                const double sideSign = (distL < distR) ? -1.0 : 1.0;
                f.x += sideSign * cfg_.adhesionStrength * m * wFalloff * 0.95;
            }
        }

        particles_[i].force = f;
    }

    // 4. Symplectic Euler integration + Well wall boundary clamp
    const double damp = (cfg_.mode == DropletMode::ZeroGravityBlob) ? 0.985 : 0.992;
    for (auto& p : particles_) {
        p.vel = (p.vel + p.force * (sdt / m)) * damp;
        const double spd = p.vel.len();
        if (spd > 6.5) p.vel = p.vel * (6.5 / spd);
        p.pos = p.pos + p.vel * sdt;

        if (cfg_.mode == DropletMode::MicroplateWell) {
            const double pad = cfg_.smoothingH * 0.22;
            if (p.pos.x < cfg_.wellLeft + pad)  { p.pos.x = cfg_.wellLeft + pad;  if (p.vel.x < 0.0) p.vel.x *= -0.15; }
            if (p.pos.x > cfg_.wellRight - pad) { p.pos.x = cfg_.wellRight - pad; if (p.vel.x > 0.0) p.vel.x *= -0.15; }
            if (p.pos.y < cfg_.wellBottom + pad){ p.pos.y = cfg_.wellBottom + pad; if (p.vel.y < 0.0) p.vel.y *= -0.15; }
            if (p.pos.y > cfg_.wellTop - pad)   { p.pos.y = cfg_.wellTop - pad;   if (p.vel.y > 0.0) p.vel.y = 0.0; }
        }
    }
}

void DropletSph2D::step(double dt, int substeps) {
    const int nSub = std::max(1, substeps);
    const double sdt = dt / nSub;
    for (int s = 0; s < nSub; ++s) {
        stepSub(sdt);
    }
}

double DropletSph2D::boundingAspectRatio() const {
    if (particles_.empty()) return 1.0;
    double minX = particles_[0].pos.x, maxX = minX;
    double minY = particles_[0].pos.y, maxY = minY;
    for (const auto& p : particles_) {
        minX = std::min(minX, p.pos.x); maxX = std::max(maxX, p.pos.x);
        minY = std::min(minY, p.pos.y); maxY = std::max(maxY, p.pos.y);
    }
    const double wx = std::max(1e-6, maxX - minX);
    const double wy = std::max(1e-6, maxY - minY);
    return std::max(wx / wy, wy / wx);
}

double DropletSph2D::radiusStdDevRatio() const {
    if (particles_.empty()) return 0.0;
    Vec2 cm{0.0, 0.0};
    for (const auto& p : particles_) cm = cm + p.pos;
    cm = cm * (1.0 / static_cast<double>(particles_.size()));
    double meanR = 0.0;
    for (const auto& p : particles_) meanR += (p.pos - cm).len();
    meanR /= static_cast<double>(particles_.size());
    if (meanR < 1e-6) return 0.0;
    double var = 0.0;
    for (const auto& p : particles_) {
        const double dr = (p.pos - cm).len() - meanR;
        var += dr * dr;
    }
    return std::sqrt(var / static_cast<double>(particles_.size())) / meanR;
}

double DropletSph2D::wallSurfaceY() const {
    const double band = (cfg_.wellRight - cfg_.wellLeft) * 0.20;
    double maxL = cfg_.wellBottom, maxR = cfg_.wellBottom;
    bool foundL = false, foundR = false;
    for (const auto& p : particles_) {
        if (p.pos.y > cfg_.wellTop - 0.35) continue; // ignore mid-air falling pipette drops
        if (p.pos.x <= cfg_.wellLeft + band)  { maxL = std::max(maxL, p.pos.y); foundL = true; }
        if (p.pos.x >= cfg_.wellRight - band) { maxR = std::max(maxR, p.pos.y); foundR = true; }
    }
    if (foundL && foundR) return 0.5 * (maxL + maxR);
    return foundL ? maxL : maxR;
}

double DropletSph2D::centerSurfaceY() const {
    const double mid = 0.5 * (cfg_.wellLeft + cfg_.wellRight);
    const double halfBand = (cfg_.wellRight - cfg_.wellLeft) * 0.18;
    double maxC = cfg_.wellBottom;
    for (const auto& p : particles_) {
        if (p.pos.y > cfg_.wellTop - 0.35) continue;
        if (std::abs(p.pos.x - mid) <= halfBand) {
            maxC = std::max(maxC, p.pos.y);
        }
    }
    return maxC;
}

bool DropletSph2D::hasNaN() const {
    for (const auto& p : particles_) {
        if (!std::isfinite(p.pos.x) || !std::isfinite(p.pos.y) ||
            !std::isfinite(p.vel.x) || !std::isfinite(p.vel.y)) return true;
    }
    return false;
}

} // namespace mphys
