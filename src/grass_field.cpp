#include "mphys/grass_field.hpp"
#include <algorithm>
#include <cmath>

namespace mphys {

GrassFieldSim::GrassFieldSim(const GrassFieldConfig& cfg) : cfg_(cfg) {
    reset();
}

void GrassFieldSim::reset() {
    blades_.assign(static_cast<size_t>(cfg_.nx * cfg_.nz), GrassBladeState{});
    time_ = 0.0;
}

Vec3 GrassFieldSim::bladeBasePos(int ix, int iz) const {
    return {
        cfg_.originX + static_cast<double>(ix) * cfg_.cellSize,
        0.0,
        cfg_.originZ + static_cast<double>(iz) * cfg_.cellSize
    };
}

Vec3 GrassFieldSim::bladeTipPos(int ix, int iz) const {
    const Vec3 base = bladeBasePos(ix, iz);
    const auto& b = blades_[static_cast<size_t>(iz * cfg_.nx + ix)];
    const double mag = std::sqrt(b.thetaX * b.thetaX + b.thetaZ * b.thetaZ);
    const double L = cfg_.bladeHeight;
    if (mag < 1e-8) return {base.x, L, base.z};
    const double sinM = std::sin(mag);
    const double cosM = std::cos(mag);
    return {
        base.x + L * sinM * (b.thetaX / mag),
        L * cosM,
        base.z + L * sinM * (b.thetaZ / mag)
    };
}

double GrassFieldSim::bladeBendMag(int ix, int iz) const {
    const auto& b = blades_[static_cast<size_t>(iz * cfg_.nx + ix)];
    return std::sqrt(b.thetaX * b.thetaX + b.thetaZ * b.thetaZ);
}

void GrassFieldSim::step(double dt, const std::vector<GrassCollider2D>& colliders) {
    const int steps = std::max(1, cfg_.substeps);
    const double h = dt / static_cast<double>(steps);
    const double wLen = std::sqrt(cfg_.windDirX * cfg_.windDirX + cfg_.windDirZ * cfg_.windDirZ);
    const double wdx = (wLen > 1e-8) ? (cfg_.windDirX / wLen) : 1.0;
    const double wdz = (wLen > 1e-8) ? (cfg_.windDirZ / wLen) : 0.0;

    for (int s = 0; s < steps; ++s) {
        time_ += h;
        for (int iz = 0; iz < cfg_.nz; ++iz) {
            const double bz = cfg_.originZ + static_cast<double>(iz) * cfg_.cellSize;
            for (int ix = 0; ix < cfg_.nx; ++ix) {
                const double bx = cfg_.originX + static_cast<double>(ix) * cfg_.cellSize;
                auto& b = blades_[static_cast<size_t>(iz * cfg_.nx + ix)];

                // 1. Travelling wind gust wave (primary + harmonic ripple)
                double fx = 0.0;
                double fz = 0.0;
                if (std::abs(cfg_.windStrength) > 1e-8) {
                    const double proj = bx * wdx + bz * wdz;
                    const double crossCoord = -bx * wdz + bz * wdx;
                    const double wave1 = 0.55 + 0.45 * std::sin(1.25 * proj - cfg_.windSpeed * time_ + 0.35 * std::sin(0.8 * crossCoord));
                    const double wave2 = 0.25 * std::sin(2.40 * proj - 1.7 * cfg_.windSpeed * time_);
                    const double gust = cfg_.windStrength * (wave1 + wave2);
                    fx += gust * wdx;
                    fz += gust * wdz;
                }

                // 2. Local 2D collider push + motion wake force field
                for (const auto& col : colliders) {
                    const double dx = bx - col.x;
                    const double dz = bz - col.z;
                    const double distSq = dx * dx + dz * dz;
                    const double r = std::max(0.05, col.radius);
                    if (distSq < r * r) {
                        const double dist = std::sqrt(distSq);
                        const double falloff = 1.0 - dist / r;
                        const double smooth = falloff * falloff * (3.0 - 2.0 * falloff);
                        // Radial parting push
                        double rx = 0.0, rz = 0.0;
                        if (dist > 1e-5) {
                            rx = dx / dist;
                            rz = dz / dist;
                        } else {
                            rx = (std::abs(col.vx) + std::abs(col.vz) > 1e-5) ? col.vx : 1.0;
                            rz = (std::abs(col.vx) + std::abs(col.vz) > 1e-5) ? col.vz : 0.0;
                            const double rl = std::sqrt(rx * rx + rz * rz);
                            rx /= rl; rz /= rl;
                        }
                        fx += col.pushStrength * smooth * rx + 0.45 * col.pushStrength * smooth * col.vx * 0.25;
                        fz += col.pushStrength * smooth * rz + 0.45 * col.pushStrength * smooth * col.vz * 0.25;
                    }
                }

                // 3. Semi-implicit damped angular spring update
                const double ax = fx - cfg_.stiffness * b.thetaX - cfg_.damping * b.omegaX;
                const double az = fz - cfg_.stiffness * b.thetaZ - cfg_.damping * b.omegaZ;
                b.omegaX += ax * h;
                b.omegaZ += az * h;
                b.thetaX += b.omegaX * h;
                b.thetaZ += b.omegaZ * h;

                // Clamp maximum lean angle
                const double mag = std::sqrt(b.thetaX * b.thetaX + b.thetaZ * b.thetaZ);
                if (mag > cfg_.maxBendRad) {
                    const double scale = cfg_.maxBendRad / mag;
                    b.thetaX *= scale;
                    b.thetaZ *= scale;
                    b.omegaX *= 0.5;
                    b.omegaZ *= 0.5;
                }
            }
        }
    }
}

double GrassFieldSim::meanBendInDisk(double cx, double cz, double radius) const {
    double sum = 0.0;
    int count = 0;
    const double r2 = radius * radius;
    for (int iz = 0; iz < cfg_.nz; ++iz) {
        const double bz = cfg_.originZ + static_cast<double>(iz) * cfg_.cellSize;
        for (int ix = 0; ix < cfg_.nx; ++ix) {
            const double bx = cfg_.originX + static_cast<double>(ix) * cfg_.cellSize;
            const double dx = bx - cx;
            const double dz = bz - cz;
            if (dx * dx + dz * dz <= r2) {
                sum += bladeBendMag(ix, iz);
                count++;
            }
        }
    }
    return (count > 0) ? (sum / static_cast<double>(count)) : 0.0;
}

double GrassFieldSim::meanBendOutsideDisk(double cx, double cz, double radius) const {
    double sum = 0.0;
    int count = 0;
    const double r2 = radius * radius;
    for (int iz = 0; iz < cfg_.nz; ++iz) {
        const double bz = cfg_.originZ + static_cast<double>(iz) * cfg_.cellSize;
        for (int ix = 0; ix < cfg_.nx; ++ix) {
            const double bx = cfg_.originX + static_cast<double>(ix) * cfg_.cellSize;
            const double dx = bx - cx;
            const double dz = bz - cz;
            if (dx * dx + dz * dz > r2) {
                sum += bladeBendMag(ix, iz);
                count++;
            }
        }
    }
    return (count > 0) ? (sum / static_cast<double>(count)) : 0.0;
}

double GrassFieldSim::maxBend() const {
    double m = 0.0;
    for (const auto& b : blades_) {
        m = std::max(m, std::sqrt(b.thetaX * b.thetaX + b.thetaZ * b.thetaZ));
    }
    return m;
}

double GrassFieldSim::totalSpringEnergy() const {
    double e = 0.0;
    for (const auto& b : blades_) {
        const double th2 = b.thetaX * b.thetaX + b.thetaZ * b.thetaZ;
        const double om2 = b.omegaX * b.omegaX + b.omegaZ * b.omegaZ;
        e += 0.5 * cfg_.stiffness * th2 + 0.5 * om2;
    }
    return e;
}

} // namespace mphys
