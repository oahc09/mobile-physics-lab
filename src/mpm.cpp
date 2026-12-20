#include "mphys/mpm.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

namespace {

void clampSingularValues2x2(double F[2][2], double sMin, double sMax) {
    double e = 0.5 * (F[0][0] + F[1][1]);
    double f = 0.5 * (F[0][0] - F[1][1]);
    double g = 0.5 * (F[1][0] + F[0][1]);
    double h = 0.5 * (F[1][0] - F[0][1]);

    double q = std::sqrt(e * e + h * h);
    double r = std::sqrt(f * f + g * g);
    double sx = clampVal(q + r, sMin, sMax);
    double sy = clampVal(q - r, sMin, sMax);

    double a1 = std::atan2(g, f);
    double a2 = std::atan2(h, e);
    double theta = 0.5 * (a2 - a1);
    double phi   = 0.5 * (a2 + a1);

    double cU = std::cos(phi),   sU = std::sin(phi);
    double cV = std::cos(theta), sV = std::sin(theta);

    double t00 = cU * sx, t01 = -sU * sy;
    double t10 = sU * sx, t11 =  cU * sy;

    F[0][0] = t00 * cV + t01 * sV;
    F[0][1] = -t00 * sV + t01 * cV;
    F[1][0] = t10 * cV + t11 * sV;
    F[1][1] = -t10 * sV + t11 * cV;
}

} // namespace

MLSMPM2DSim::MLSMPM2DSim(const MPMConfig2D& cfg) : cfg_(cfg) {
    dx_ = 1.0 / static_cast<double>(cfg_.gridRes);
    invDx_ = static_cast<double>(cfg_.gridRes);
    mu_ = cfg_.youngsModulus / (2.0 * (1.0 + cfg_.poissonRatio));
    lambda_ = cfg_.youngsModulus * cfg_.poissonRatio /
              ((1.0 + cfg_.poissonRatio) * (1.0 - 2.0 * cfg_.poissonRatio));

    const size_t nGrid = static_cast<size_t>(cfg_.gridRes * cfg_.gridRes);
    gridM_.assign(nGrid, 0.0);
    gridV_.assign(nGrid, Vec2{0.0, 0.0});
}

void MLSMPM2DSim::addElasticBlock(const Vec2& minCorner, const Vec2& size, int nx, int ny,
                                  const Vec2& initVel) {
    const double sx = size.x / static_cast<double>(std::max(1, nx));
    const double sy = size.y / static_cast<double>(std::max(1, ny));
    const double pVol = sx * sy;
    const double pMass = pVol * 1.0;

    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            MPMParticle2D pt;
            pt.pos = {minCorner.x + (ix + 0.5) * sx, minCorner.y + (iy + 0.5) * sy};
            pt.vel = initVel;
            pt.mass = pMass;
            pt.vol0 = pVol;
            p_.push_back(pt);
        }
    }
}

void MLSMPM2DSim::step(double dt) {
    const int res = cfg_.gridRes;
    std::fill(gridM_.begin(), gridM_.end(), 0.0);
    std::fill(gridV_.begin(), gridV_.end(), Vec2{0.0, 0.0});

    // 1. P2G (Particle to Grid) with quadratic B-spline weights & APIC affine velocity
    for (const auto& pt : p_) {
        double gx = pt.pos.x * invDx_;
        double gy = pt.pos.y * invDx_;
        int baseX = static_cast<int>(std::floor(gx - 0.5));
        int baseY = static_cast<int>(std::floor(gy - 0.5));
        double fx = gx - static_cast<double>(baseX);
        double fy = gy - static_cast<double>(baseY);

        double wx[3] = {0.5 * (1.5 - fx) * (1.5 - fx), 0.75 - (fx - 1.0) * (fx - 1.0), 0.5 * (fx - 0.5) * (fx - 0.5)};
        double wy[3] = {0.5 * (1.5 - fy) * (1.5 - fy), 0.75 - (fy - 1.0) * (fy - 1.0), 0.5 * (fy - 0.5) * (fy - 0.5)};

        // Neo-Hookean Kirchhoff stress: tau = P * F^T = mu * (F * F^T - I) + lambda * ln(J) * I
        double J = pt.F[0][0] * pt.F[1][1] - pt.F[0][1] * pt.F[1][0];
        J = clampVal(J, 0.15, 5.0);
        double lnJ = std::log(J);

        double fft00 = pt.F[0][0] * pt.F[0][0] + pt.F[0][1] * pt.F[0][1];
        double fft01 = pt.F[0][0] * pt.F[1][0] + pt.F[0][1] * pt.F[1][1];
        double fft11 = pt.F[1][0] * pt.F[1][0] + pt.F[1][1] * pt.F[1][1];

        double tau00 = mu_ * (fft00 - 1.0) + lambda_ * lnJ;
        double tau01 = mu_ * fft01;
        double tau11 = mu_ * (fft11 - 1.0) + lambda_ * lnJ;

        double sFactor = -4.0 * dt * invDx_ * invDx_ * pt.vol0;
        double q00 = sFactor * tau00 + pt.mass * pt.C[0][0];
        double q01 = sFactor * tau01 + pt.mass * pt.C[0][1];
        double q10 = sFactor * tau01 + pt.mass * pt.C[1][0];
        double q11 = sFactor * tau11 + pt.mass * pt.C[1][1];

        for (int i = 0; i < 3; ++i) {
            int ix = baseX + i;
            if (ix < 0 || ix >= res) continue;
            for (int j = 0; j < 3; ++j) {
                int iy = baseY + j;
                if (iy < 0 || iy >= res) continue;
                double w = wx[i] * wy[j];
                double dpx = (static_cast<double>(i) - fx) * dx_;
                double dpy = (static_cast<double>(j) - fy) * dx_;

                size_t idx = static_cast<size_t>(iy * res + ix);
                gridM_[idx] += w * pt.mass;
                gridV_[idx].x += w * (pt.mass * pt.vel.x + q00 * dpx + q01 * dpy);
                gridV_[idx].y += w * (pt.mass * pt.vel.y + q10 * dpx + q11 * dpy);
            }
        }
    }

    // 2. Grid velocity update + boundary conditions
    double sumM = 0.0;
    const int pad = 3;
    for (int iy = 0; iy < res; ++iy) {
        for (int ix = 0; ix < res; ++ix) {
            size_t idx = static_cast<size_t>(iy * res + ix);
            if (gridM_[idx] <= 1e-12) continue;
            sumM += gridM_[idx];
            gridV_[idx] = gridV_[idx] / gridM_[idx];
            gridV_[idx].y += cfg_.gravityY * dt;

            if (ix < pad && gridV_[idx].x < 0.0) gridV_[idx].x = 0.0;
            if (ix > res - 1 - pad && gridV_[idx].x > 0.0) gridV_[idx].x = 0.0;
            if (iy < pad && gridV_[idx].y < 0.0) gridV_[idx].y = 0.0;
            if (iy > res - 1 - pad && gridV_[idx].y > 0.0) gridV_[idx].y = 0.0;
        }
    }
    lastGridMass_ = sumM;

    // 3. G2P + APIC affine C + Deformation Gradient F update
    const double minBound = pad * dx_;
    const double maxBound = (res - 1 - pad) * dx_;

    for (auto& pt : p_) {
        double gx = pt.pos.x * invDx_;
        double gy = pt.pos.y * invDx_;
        int baseX = static_cast<int>(std::floor(gx - 0.5));
        int baseY = static_cast<int>(std::floor(gy - 0.5));
        double fx = gx - static_cast<double>(baseX);
        double fy = gy - static_cast<double>(baseY);

        double wx[3] = {0.5 * (1.5 - fx) * (1.5 - fx), 0.75 - (fx - 1.0) * (fx - 1.0), 0.5 * (fx - 0.5) * (fx - 0.5)};
        double wy[3] = {0.5 * (1.5 - fy) * (1.5 - fy), 0.75 - (fy - 1.0) * (fy - 1.0), 0.5 * (fy - 0.5) * (fy - 0.5)};

        Vec2 newV{0.0, 0.0};
        double newC[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
        double cFactor = 4.0 * invDx_ * invDx_;

        for (int i = 0; i < 3; ++i) {
            int ix = baseX + i;
            if (ix < 0 || ix >= res) continue;
            for (int j = 0; j < 3; ++j) {
                int iy = baseY + j;
                if (iy < 0 || iy >= res) continue;
                double w = wx[i] * wy[j];
                double dpx = (static_cast<double>(i) - fx) * dx_;
                double dpy = (static_cast<double>(j) - fy) * dx_;
                const Vec2& gv = gridV_[static_cast<size_t>(iy * res + ix)];

                newV += gv * w;
                newC[0][0] += w * cFactor * gv.x * dpx;
                newC[0][1] += w * cFactor * gv.x * dpy;
                newC[1][0] += w * cFactor * gv.y * dpx;
                newC[1][1] += w * cFactor * gv.y * dpy;
            }
        }

        pt.vel = newV;
        pt.pos += pt.vel * dt;
        pt.pos.x = clampVal(pt.pos.x, minBound, maxBound);
        pt.pos.y = clampVal(pt.pos.y, minBound, maxBound);

        pt.C[0][0] = newC[0][0]; pt.C[0][1] = newC[0][1];
        pt.C[1][0] = newC[1][0]; pt.C[1][1] = newC[1][1];

        double m00 = 1.0 + dt * pt.C[0][0], m01 = dt * pt.C[0][1];
        double m10 = dt * pt.C[1][0],       m11 = 1.0 + dt * pt.C[1][1];
        double f00 = m00 * pt.F[0][0] + m01 * pt.F[1][0];
        double f01 = m00 * pt.F[0][1] + m01 * pt.F[1][1];
        double f10 = m10 * pt.F[0][0] + m11 * pt.F[1][0];
        double f11 = m10 * pt.F[0][1] + m11 * pt.F[1][1];
        pt.F[0][0] = f00; pt.F[0][1] = f01;
        pt.F[1][0] = f10; pt.F[1][1] = f11;

        if (cfg_.enablePlasticity) {
            clampSingularValues2x2(pt.F, 1.0 - cfg_.critCompression, 1.0 + cfg_.critStretch);
        }
    }
}

double MLSMPM2DSim::totalParticleMass() const {
    double s = 0.0;
    for (const auto& pt : p_) s += pt.mass;
    return s;
}

double MLSMPM2DSim::centerOfMassY() const {
    if (p_.empty()) return 0.0;
    double sy = 0.0;
    for (const auto& pt : p_) sy += pt.pos.y;
    return sy / static_cast<double>(p_.size());
}

bool MLSMPM2DSim::hasNaN() const {
    for (const auto& pt : p_) {
        if (!std::isfinite(pt.pos.x) || !std::isfinite(pt.pos.y) ||
            !std::isfinite(pt.vel.x) || !std::isfinite(pt.vel.y)) return true;
    }
    return false;
}

} // namespace mphys
