#include "mphys/ocean_gerstner.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {
namespace {

constexpr double kOceanPi = 3.14159265358979323846;

double smoothstep01(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

bool finite3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

// ===========================================================================
// GerstnerOceanSim
// ===========================================================================
GerstnerOceanSim::GerstnerOceanSim(double gravity, double seaLevel, double maxSteepnessSum)
    : gravity_((std::isfinite(gravity) && gravity > 0.0) ? gravity : 9.81),
      seaLevel_(std::isfinite(seaLevel) ? seaLevel : 0.0),
      qMax_((std::isfinite(maxSteepnessSum) && maxSteepnessSum > 0.0) ? maxSteepnessSum : 0.95) {}

void GerstnerOceanSim::addWave(const GerstnerWave& w) {
    GerstnerWave c = w;
    // Non-finite user input falls back to the defaults instead of poisoning the surface.
    if (!std::isfinite(c.wavelength)) c.wavelength = 8.0;
    if (!std::isfinite(c.amplitude)) c.amplitude = 0.0;
    if (!std::isfinite(c.steepness)) c.steepness = 0.0;
    if (!std::isfinite(c.dirX)) c.dirX = 1.0;
    if (!std::isfinite(c.dirZ)) c.dirZ = 0.0;
    if (!std::isfinite(c.phase)) c.phase = 0.0;
    if (!std::isfinite(c.speed)) c.speed = 0.0;
    c.wavelength = std::max(1e-4, c.wavelength);
    c.amplitude = std::max(0.0, c.amplitude);
    c.steepness = std::clamp(c.steepness, 0.0, 1.0);
    const double l = std::sqrt(c.dirX * c.dirX + c.dirZ * c.dirZ);
    if (l > 1e-12) { c.dirX /= l; c.dirZ /= l; } else { c.dirX = 1.0; c.dirZ = 0.0; }
    if (c.speed <= 0.0) {
        const double k = 2.0 * kOceanPi / c.wavelength;
        c.speed = std::sqrt(gravity_ * k);
    }
    waves_.push_back(c);
    normalizeSteepness();
    rebuildCache();
}

double GerstnerOceanSim::steepnessSum() const {
    double s = 0.0;
    for (const auto& w : waves_) {
        const double k = 2.0 * kOceanPi / w.wavelength;
        s += w.steepness * k * w.amplitude;
    }
    return s;
}

void GerstnerOceanSim::normalizeSteepness() {
    const double s = steepnessSum();
    if (s > qMax_ && s > 0.0) {
        const double scale = qMax_ / s;
        for (auto& w : waves_) w.steepness *= scale;
    }
}

void GerstnerOceanSim::rebuildCache() {
    prepared_.resize(waves_.size());
    for (size_t i = 0; i < waves_.size(); ++i) {
        const GerstnerWave& w = waves_[i];
        PreparedWave& c = prepared_[i];
        c.k = 2.0 * kOceanPi / w.wavelength;
        c.omega = w.speed;
        c.amplitude = w.amplitude;
        c.qa = w.steepness * w.amplitude;
        c.dirX = w.dirX;
        c.dirZ = w.dirZ;
        c.phase = w.phase;
        c.kdx = c.k * w.dirX;
        c.kdz = c.k * w.dirZ;
        c.qaKdx2 = c.qa * c.kdx * w.dirX;
        c.qaKdxdz = c.qa * c.kdx * w.dirZ;
        c.qaKdz2 = c.qa * c.kdz * w.dirZ;
    }
}

// Evaluates the surface and, if j != nullptr, the horizontal Jacobian
// j = {dpx/dx0, dpx/dz0, dpz/dx0, dpz/dz0} in the same pass (one sin/cos per wave).
GerstnerSample GerstnerOceanSim::evalCached(double x0, double z0, double t, double j[4]) const {
    GerstnerSample out;
    double px = x0, py = seaLevel_, pz = z0;
    double vx = 0.0, vy = 0.0, vz = 0.0;
    // Derivatives of displacement
    double dxdx = 1.0, dxdz = 0.0, dzdx = 0.0, dzdz = 1.0;
    double dydx = 0.0, dydz = 0.0;

    for (const auto& w : prepared_) {
        const double theta = w.kdx * x0 + w.kdz * z0 - w.omega * t + w.phase;
        const double s = std::sin(theta);
        const double c = std::cos(theta);
        const double QA = w.qa;

        px += QA * w.dirX * c;
        pz += QA * w.dirZ * c;
        py += w.amplitude * s;

        // d/dt theta = -speed
        vx += QA * w.dirX * s * w.omega;
        vz += QA * w.dirZ * s * w.omega;
        vy += -w.amplitude * c * w.omega;

        dxdx -= QA * w.dirX * s * w.kdx;
        dxdz -= QA * w.dirX * s * w.kdz;
        dzdx -= QA * w.dirZ * s * w.kdx;
        dzdz -= QA * w.dirZ * s * w.kdz;
        dydx += w.amplitude * c * w.kdx;
        dydz += w.amplitude * c * w.kdz;
    }

    out.position = {px, py, pz};
    out.velocity = {vx, vy, vz};
    out.jacobian = dxdx * dzdz - dxdz * dzdx;
    if (j) { j[0] = dxdx; j[1] = dxdz; j[2] = dzdx; j[3] = dzdz; }

    // Tangents dP/dx0 and dP/dz0
    const Vec3 tx{dxdx, dydx, dzdx};
    const Vec3 tz{dxdz, dydz, dzdz};
    Vec3 n = cross3(tz, tx);
    const double nl = n.len();
    out.normal = (nl > 1e-12 && std::isfinite(nl)) ? n / nl : Vec3{0, 1, 0};
    if (out.normal.y < 0.0) out.normal = out.normal * -1.0;
    return out;
}

GerstnerSample GerstnerOceanSim::evalSurface(double x0, double z0, double t) const {
    return evalCached(x0, z0, t, nullptr);
}

OceanHeightSample GerstnerOceanSim::evalHeightAtXZ(double x, double z, double t, int iterations) const {
    double x0 = x, z0 = z;
    iterations = std::max(1, iterations);
    for (int it = 0; it < iterations; ++it) {
        double j[4];
        const GerstnerSample s = evalCached(x0, z0, t, j);
        const double fx = s.position.x - x;
        const double fz = s.position.z - z;
        // Newton step using the horizontal Jacobian d(px, pz) / d(x0, z0).
        const double jxx = j[0], jxz = j[1], jzx = j[2], jzz = j[3];
        const double det = jxx * jzz - jxz * jzx;
        double sx, sz;
        if (std::abs(det) > 1e-9 && std::isfinite(det)) {
            sx = ( jzz * fx - jxz * fz) / det;
            sz = (-jzx * fx + jxx * fz) / det;
        } else {
            sx = fx;
            sz = fz;
        }
        // Damped fallback if a Newton step is non-finite or grows without bound.
        if (!std::isfinite(sx) || !std::isfinite(sz)) { sx = fx; sz = fz; }
        x0 -= sx;
        z0 -= sz;
    }
    const GerstnerSample s = evalCached(x0, z0, t, nullptr);
    OceanHeightSample out;
    out.height = s.position.y;
    out.normal = s.normal;
    out.velocity = s.velocity;
    out.restX = x0;
    out.restZ = z0;
    const double ex = s.position.x - x;
    const double ez = s.position.z - z;
    out.residual = std::sqrt(ex * ex + ez * ez);
    return out;
}

// ===========================================================================
// OceanLayeredSurface
// ===========================================================================
OceanLayeredSurface::OceanLayeredSurface(const GerstnerOceanSim& ocean, const OceanWindowConfig& window)
    : ocean_(ocean), win_(window) {
    ShallowWaterConfig cfg;
    cfg.nx = std::max(4, win_.nx);
    cfg.ny = std::max(4, win_.ny);
    cfg.dx = win_.dx;
    cfg.baseHeight = win_.baseDepth;
    cfg.damping = win_.damping;
    win_.nx = cfg.nx;
    win_.ny = cfg.ny;
    sw_ = ShallowWater2D(cfg);
}

double OceanLayeredSurface::windowWeight(double worldX, double worldZ) const {
    const double x0 = win_.originX;
    const double z0 = win_.originZ;
    const double x1 = x0 + win_.dx * (win_.nx - 1);
    const double z1 = z0 + win_.dx * (win_.ny - 1);
    if (worldX <= x0 || worldX >= x1 || worldZ <= z0 || worldZ >= z1) return 0.0;
    const double wx = x1 - x0;
    const double wz = z1 - z0;
    const double fadeX = std::max(1e-6, win_.edgeFade * wx);
    const double fadeZ = std::max(1e-6, win_.edgeFade * wz);
    const double ex = std::min(worldX - x0, x1 - worldX) / fadeX;
    const double ez = std::min(worldZ - z0, z1 - worldZ) / fadeZ;
    return smoothstep01(ex) * smoothstep01(ez);
}

double OceanLayeredSurface::sampleDeviation(double worldX, double worldZ) const {
    const auto& h = sw_.height();
    const double gx = (worldX - win_.originX) / win_.dx;
    const double gz = (worldZ - win_.originZ) / win_.dx;
    const int nx = sw_.nx();
    const int ny = sw_.ny();
    if (gx < 0.0 || gz < 0.0 || gx > nx - 1 || gz > ny - 1) return 0.0;
    const int ix = std::clamp(static_cast<int>(std::floor(gx)), 0, nx - 2);
    const int iz = std::clamp(static_cast<int>(std::floor(gz)), 0, ny - 2);
    const double fx = gx - ix;
    const double fz = gz - iz;
    const double base = sw_.config().baseHeight;
    auto d = [&](int x, int z) { return h[static_cast<size_t>(z * nx + x)] - base; };
    const double a = d(ix, iz) * (1 - fx) + d(ix + 1, iz) * fx;
    const double b = d(ix, iz + 1) * (1 - fx) + d(ix + 1, iz + 1) * fx;
    return a * (1 - fz) + b * fz;
}

double OceanLayeredSurface::localDeviation(double worldX, double worldZ) const {
    return windowWeight(worldX, worldZ) * sampleDeviation(worldX, worldZ);
}

Vec3 OceanLayeredSurface::localFlow(double worldX, double worldZ) const {
    const double w = windowWeight(worldX, worldZ);
    if (w <= 0.0) return {0, 0, 0};
    const int ix = static_cast<int>(std::lround((worldX - win_.originX) / win_.dx));
    const int iz = static_cast<int>(std::lround((worldZ - win_.originZ) / win_.dx));
    const Vec2 v = sw_.cellVelocity(ix, iz);
    return {v.x * w, 0.0, v.y * w};
}

OceanHeightSample OceanLayeredSurface::evalHeightAtXZ(double worldX, double worldZ, double t) const {
    OceanHeightSample s = ocean_.evalHeightAtXZ(worldX, worldZ, t);
    s.height += localDeviation(worldX, worldZ);
    if (win_.includeLocalFlow) s.velocity = s.velocity + localFlow(worldX, worldZ);
    return s;
}

void OceanLayeredSurface::injectWake(double worldX, double worldZ, double radius, double impulse) {
    const double gx = (worldX - win_.originX) / win_.dx;
    const double gz = (worldZ - win_.originZ) / win_.dx;
    if (gx < 0.0 || gz < 0.0 || gx > sw_.nx() - 1 || gz > sw_.ny() - 1) return;
    const double radiusCells = std::max(1.0, radius / win_.dx);
    sw_.addDrop(static_cast<int>(std::lround(gx)), static_cast<int>(std::lround(gz)), radiusCells, impulse);
}

void OceanLayeredSurface::step(double dt) {
    if (!std::isfinite(dt) || dt <= 0.0) return;
    time_ += dt;
    // Shallow water CFL: split into stable substeps.
    const double c = std::sqrt(9.81 * std::max(0.05, win_.baseDepth));
    const double maxDt = 0.4 * win_.dx / std::max(1e-3, c);
    int sub = std::max(1, static_cast<int>(std::ceil(dt / maxDt)));
    sub = std::min(sub, 16);
    const double h = dt / sub;
    for (int i = 0; i < sub; ++i) sw_.step(h);
}

double OceanLayeredSurface::maxLocalDisturbance() const {
    double m = 0.0;
    const auto& h = sw_.height();
    const double base = sw_.config().baseHeight;
    for (int z = 0; z < sw_.ny(); ++z) {
        for (int x = 0; x < sw_.nx(); ++x) {
            const double wx = win_.originX + x * win_.dx;
            const double wz = win_.originZ + z * win_.dx;
            const double v = std::abs(windowWeight(wx, wz) * (h[static_cast<size_t>(z * sw_.nx() + x)] - base));
            m = std::max(m, v);
        }
    }
    return m;
}

double OceanLayeredSurface::maxBoundaryDisturbance() const {
    double m = 0.0;
    const auto& h = sw_.height();
    const double base = sw_.config().baseHeight;
    const int nx = sw_.nx(), ny = sw_.ny();
    for (int z = 0; z < ny; ++z) {
        for (int x = 0; x < nx; ++x) {
            if (x != 0 && z != 0 && x != nx - 1 && z != ny - 1) continue;
            const double wx = win_.originX + x * win_.dx;
            const double wz = win_.originZ + z * win_.dx;
            m = std::max(m, std::abs(windowWeight(wx, wz) * (h[static_cast<size_t>(z * nx + x)] - base)));
        }
    }
    return m;
}

// ===========================================================================
// Buoyancy
// ===========================================================================
double BuoyancyBody::pitchDeg() const {
    const Vec3 f = orientation.rotate({0, 0, 1});
    return std::asin(std::clamp(f.y, -1.0, 1.0)) * 180.0 / kOceanPi;
}

double BuoyancyBody::rollDeg() const {
    const Vec3 r = orientation.rotate({1, 0, 0});
    return std::asin(std::clamp(r.y, -1.0, 1.0)) * 180.0 / kOceanPi;
}

bool BuoyancyBody::isFinite() const {
    return finite3(position) && finite3(linearVelocity) && finite3(angularVelocity) &&
           std::isfinite(orientation.w) && std::isfinite(orientation.x) &&
           std::isfinite(orientation.y) && std::isfinite(orientation.z);
}

BuoyancyWorld::BuoyancyWorld(OceanLayeredSurface* surface, const BuoyancyConfig& cfg)
    : surface_(surface), cfg_(cfg) {}

BuoyancyBody BuoyancyWorld::makeBoxHull(const Vec3& halfExtents, double density, int nx, int ny, int nz) {
    BuoyancyBody b;
    b.halfExtents = halfExtents;
    nx = std::max(1, nx); ny = std::max(1, ny); nz = std::max(1, nz);
    const double volume = 8.0 * halfExtents.x * halfExtents.y * halfExtents.z;
    b.mass = density * volume;
    b.inertiaDiag = {
        b.mass / 3.0 * (halfExtents.y * halfExtents.y + halfExtents.z * halfExtents.z),
        b.mass / 3.0 * (halfExtents.x * halfExtents.x + halfExtents.z * halfExtents.z),
        b.mass / 3.0 * (halfExtents.x * halfExtents.x + halfExtents.y * halfExtents.y)
    };
    const int count = nx * ny * nz;
    const double vEach = volume / count;
    const double colHalf = halfExtents.y; // probes represent full vertical extent of the hull
    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            for (int ix = 0; ix < nx; ++ix) {
                BuoyancyProbe p;
                auto coord = [](int i, int n, double h) {
                    if (n == 1) return 0.0;
                    return -h + 2.0 * h * (i + 0.5) / n;
                };
                p.localPos = {coord(ix, nx, halfExtents.x), coord(iy, ny, halfExtents.y), coord(iz, nz, halfExtents.z)};
                p.radius = colHalf;
                p.volume = vEach;
                b.probes.push_back(p);
            }
        }
    }
    return b;
}

int BuoyancyWorld::addBody(const BuoyancyBody& body) {
    bodies_.push_back(body);
    return static_cast<int>(bodies_.size()) - 1;
}

void BuoyancyWorld::step(double dt) {
    if (!surface_ || !std::isfinite(dt) || dt <= 0.0) return;
    const double t = surface_->time();
    const double rho = cfg_.waterDensity;
    const double g = cfg_.gravity;

    for (auto& body : bodies_) {
        Vec3 force{0, -body.mass * g, 0};
        Vec3 torque{0, 0, 0};
        double submergedVol = 0.0;
        double totalVol = 0.0;

        wakes_.clear(); // reused scratch buffer: no per-body heap allocation in steady state

        for (const auto& probe : body.probes) {
            const Vec3 wp = body.worldPoint(probe.localPos);
            const OceanHeightSample surf = surface_->evalHeightAtXZ(wp.x, wp.z, t);
            const double halfH = std::max(1e-4, probe.radius);
            // Column submersion: bottom of represented column is probe world y - halfH? 
            // Probes are distributed vertically, so use the hull bottom/top through the body center.
            const Vec3 bottomLocal{probe.localPos.x, -body.halfExtents.y, probe.localPos.z};
            const Vec3 topLocal{probe.localPos.x, body.halfExtents.y, probe.localPos.z};
            const double yBot = body.worldPoint(bottomLocal).y;
            const double yTop = body.worldPoint(topLocal).y;
            // Order the column ends in world space so an inverted / rolled hull still
            // measures submersion from its lowest point upward.
            const double yLo = std::min(yBot, yTop);
            const double yHi = std::max(yBot, yTop);
            double frac;
            if (yHi - yLo > 1e-4) {
                frac = std::clamp((surf.height - yLo) / (yHi - yLo), 0.0, 1.0);
            } else {
                // Column axis is (near) horizontal: fall back to the probe's own vertical extent.
                frac = std::clamp((surf.height - (wp.y - halfH)) / (2.0 * halfH), 0.0, 1.0);
            }
            totalVol += probe.volume;
            submergedVol += probe.volume * frac;

            const Vec3 Fb{0.0, rho * g * probe.volume * frac, 0.0};

            // Point velocity = v + omega x r
            const Vec3 r = wp - body.position;
            const Vec3 vp = body.linearVelocity + cross3(body.angularVelocity, r);
            const Vec3 rel = vp - surf.velocity;
            const double areaWeight = probe.volume / std::max(1e-6, 2.0 * body.halfExtents.y);
            const Vec3 Fd = rel * (-cfg_.linearDrag * rho * areaWeight * frac);

            const Vec3 F = Fb + Fd;
            force = force + F;
            torque = torque + cross3(r, F);

            if (cfg_.writeWake && frac > 0.0 && frac < 1.0) {
                const double impact = -vp.y; // downward intrusion
                const double horiz = std::sqrt(vp.x * vp.x + vp.z * vp.z);
                double impulse = cfg_.wakeGain * (0.15 * impact + 0.05 * horiz) * frac;
                impulse = std::clamp(impulse, -cfg_.maxWakeImpulse, cfg_.maxWakeImpulse);
                if (std::abs(impulse) > 1e-6) {
                    wakes_.push_back({wp.x, wp.z, std::max(0.15, body.halfExtents.x * 0.35), impulse});
                }
            }
        }

        body.lastSubmergedFraction = totalVol > 0.0 ? submergedVol / totalVol : 0.0;

        // Static / invalid mass: apply no dynamics (avoid division by zero -> NaN).
        if (!std::isfinite(body.mass) || body.mass <= 1e-9) continue;

        // Linear integration
        body.linearVelocity = body.linearVelocity + force * (dt / body.mass);
        body.position = body.position + body.linearVelocity * dt;

        // Angular: world inertia approx from body diagonal (ignore orientation for stability on small tilt,
        // but apply orientation so axes follow the body).
        const Mat3 R = body.orientation.toMat3();
        Mat3 Ib;
        Ib.m[0][0] = 1.0 / std::max(1e-9, body.inertiaDiag.x);
        Ib.m[1][1] = 1.0 / std::max(1e-9, body.inertiaDiag.y);
        Ib.m[2][2] = 1.0 / std::max(1e-9, body.inertiaDiag.z);
        Ib.m[0][1] = Ib.m[0][2] = Ib.m[1][0] = Ib.m[1][2] = Ib.m[2][0] = Ib.m[2][1] = 0.0;
        const Mat3 IwInv = R * Ib * R.transposed();
        Vec3 alpha = IwInv * torque;
        // Angular drag
        alpha = alpha - body.angularVelocity * cfg_.angularDrag;
        body.angularVelocity = body.angularVelocity + alpha * dt;
        body.orientation = body.orientation.integrateOmega(body.angularVelocity, dt);

        for (const auto& w : wakes_) {
            surface_->injectWake(w.x, w.z, w.r, w.impulse);
            maxInjectedWake_ = std::max(maxInjectedWake_, std::abs(w.impulse));
        }
    }

    surface_->step(dt);
}

} // namespace mphys
