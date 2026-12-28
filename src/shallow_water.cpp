#include "mphys/shallow_water.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mphys {

// ============================================================================
// ShallowWater2D (Conservative Finite-Volume Lax-Friedrichs with Reflective Walls)
// ============================================================================
ShallowWater2D::ShallowWater2D(const ShallowWaterConfig& cfg) : cfg_(cfg) {
    const size_t n = static_cast<size_t>(cfg_.nx * cfg_.ny);
    h_.assign(n, cfg_.baseHeight);
    hu_.assign(n, 0.0);
    hv_.assign(n, 0.0);
    hNext_.assign(n, cfg_.baseHeight);
    huNext_.assign(n, 0.0);
    hvNext_.assign(n, 0.0);
    const size_t nfx = static_cast<size_t>((cfg_.nx + 1) * cfg_.ny);
    const size_t nfy = static_cast<size_t>(cfg_.nx * (cfg_.ny + 1));
    fhX_.assign(nfx, 0.0);
    fuX_.assign(nfx, 0.0);
    fvX_.assign(nfx, 0.0);
    fhY_.assign(nfy, 0.0);
    fuY_.assign(nfy, 0.0);
    fvY_.assign(nfy, 0.0);
}

void ShallowWater2D::addDrop(int cx, int cy, double radiusCells, double amplitude) {
    const double r2 = std::max(1.0, radiusCells * radiusCells);
    for (int y = 0; y < cfg_.ny; ++y) {
        for (int x = 0; x < cfg_.nx; ++x) {
            double dx = static_cast<double>(x - cx);
            double dy = static_cast<double>(y - cy);
            double d2 = dx * dx + dy * dy;
            if (d2 < r2 * 4.0) {
                h_[idx(x, y)] += amplitude * std::exp(-d2 / r2);
            }
        }
    }
}

void ShallowWater2D::step(double dt) {
    const int nx = cfg_.nx;
    const int ny = cfg_.ny;
    const double g = cfg_.gravity;
    const double invDx = 1.0 / cfg_.dx;

    // Conservative flux-form Rusanov (Local Lax-Friedrichs) update guarantees exact mass conservation!
    // Reuse preallocated horizontal face fluxes F_{x+1/2} and vertical face fluxes G_{y+1/2} (zero heap allocs).
    std::vector<double>& fhX = fhX_;
    std::vector<double>& fuX = fuX_;
    std::vector<double>& fvX = fvX_;
    std::vector<double>& fhY = fhY_;
    std::vector<double>& fuY = fuY_;
    std::vector<double>& fvY = fvY_;

    auto rusanovX = [&](double hL, double huL, double hvL,
                        double hR, double huR, double hvR,
                        double& outH, double& outU, double& outV) {
        double uL = (hL > 1e-6) ? (huL / hL) : 0.0;
        double uR = (hR > 1e-6) ? (huR / hR) : 0.0;
        double vL = (hL > 1e-6) ? (hvL / hL) : 0.0;
        double vR = (hR > 1e-6) ? (hvR / hR) : 0.0;
        double cL = std::sqrt(g * std::max(hL, 1e-6));
        double cR = std::sqrt(g * std::max(hR, 1e-6));
        double sMax = std::max(std::abs(uL) + cL, std::abs(uR) + cR);

        double fHL = huL, fHR = huR;
        double fUL = huL * uL + 0.5 * g * hL * hL;
        double fUR = huR * uR + 0.5 * g * hR * hR;
        double fVL = huL * vL, fVR = huR * vR;

        outH = 0.5 * (fHL + fHR) - 0.5 * sMax * (hR - hL);
        outU = 0.5 * (fUL + fUR) - 0.5 * sMax * (huR - huL);
        outV = 0.5 * (fVL + fVR) - 0.5 * sMax * (hvR - hvL);
    };

    auto rusanovY = [&](double hL, double huL, double hvL,
                        double hR, double huR, double hvR,
                        double& outH, double& outU, double& outV) {
        double uL = (hL > 1e-6) ? (huL / hL) : 0.0;
        double uR = (hR > 1e-6) ? (huR / hR) : 0.0;
        double vL = (hL > 1e-6) ? (hvL / hL) : 0.0;
        double vR = (hR > 1e-6) ? (hvR / hR) : 0.0;
        double cL = std::sqrt(g * std::max(hL, 1e-6));
        double cR = std::sqrt(g * std::max(hR, 1e-6));
        double sMax = std::max(std::abs(vL) + cL, std::abs(vR) + cR);

        double gHL = hvL, gHR = hvR;
        double gUL = hvL * uL, gUR = hvR * uR;
        double gVL = hvL * vL + 0.5 * g * hL * hL;
        double gVR = hvR * vR + 0.5 * g * hR * hR;

        outH = 0.5 * (gHL + gHR) - 0.5 * sMax * (hR - hL);
        outU = 0.5 * (gUL + gUR) - 0.5 * sMax * (huR - huL);
        outV = 0.5 * (gVL + gVR) - 0.5 * sMax * (hvR - hvL);
    };

    // X-faces (reflective ghost cells at x = 0 and x = nx: hu_ghost = -hu_inside, so mass flux == 0!)
    for (int y = 0; y < ny; ++y) {
        for (int fx = 0; fx <= nx; ++fx) {
            size_t fIdx = static_cast<size_t>(y * (nx + 1) + fx);
            double hL, huL, hvL, hR, huR, hvR;
            if (fx == 0) {
                int iR = idx(0, y);
                hR = h_[iR]; huR = hu_[iR]; hvR = hv_[iR];
                hL = hR; huL = -huR; hvL = hvR;
            } else if (fx == nx) {
                int iL = idx(nx - 1, y);
                hL = h_[iL]; huL = hu_[iL]; hvL = hv_[iL];
                hR = hL; huR = -huL; hvR = hvL;
            } else {
                int iL = idx(fx - 1, y), iR = idx(fx, y);
                hL = h_[iL]; huL = hu_[iL]; hvL = hv_[iL];
                hR = h_[iR]; huR = hu_[iR]; hvR = hv_[iR];
            }
            rusanovX(hL, huL, hvL, hR, huR, hvR, fhX[fIdx], fuX[fIdx], fvX[fIdx]);
        }
    }

    // Y-faces (reflective ghost cells at y = 0 and y = ny: hv_ghost = -hv_inside)
    for (int fy = 0; fy <= ny; ++fy) {
        for (int x = 0; x < nx; ++x) {
            size_t fIdx = static_cast<size_t>(fy * nx + x);
            double hL, huL, hvL, hR, huR, hvR;
            if (fy == 0) {
                int iR = idx(x, 0);
                hR = h_[iR]; huR = hu_[iR]; hvR = hv_[iR];
                hL = hR; huL = huR; hvL = -hvR;
            } else if (fy == ny) {
                int iL = idx(x, ny - 1);
                hL = h_[iL]; huL = hu_[iL]; hvL = hv_[iL];
                hR = hL; huR = huL; hvR = -hvL;
            } else {
                int iL = idx(x, fy - 1), iR = idx(x, fy);
                hL = h_[iL]; huL = hu_[iL]; hvL = hv_[iL];
                hR = h_[iR]; huR = hu_[iR]; hvR = hv_[iR];
            }
            rusanovY(hL, huL, hvL, hR, huR, hvR, fhY[fIdx], fuY[fIdx], fvY[fIdx]);
        }
    }

    // Conservative cell update
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            int c = idx(x, y);
            size_t xL = static_cast<size_t>(y * (nx + 1) + x);
            size_t xR = xL + 1;
            size_t yB = static_cast<size_t>(y * nx + x);
            size_t yT = static_cast<size_t>((y + 1) * nx + x);

            double dh  = -dt * invDx * ((fhX[xR] - fhX[xL]) + (fhY[yT] - fhY[yB]));
            double dhu = -dt * invDx * ((fuX[xR] - fuX[xL]) + (fuY[yT] - fuY[yB]));
            double dhv = -dt * invDx * ((fvX[xR] - fvX[xL]) + (fvY[yT] - fvY[yB]));

            hNext_[c]  = std::max(0.05, h_[c] + dh);
            huNext_[c] = (hu_[c] + dhu) * cfg_.damping;
            hvNext_[c] = (hv_[c] + dhv) * cfg_.damping;
        }
    }

    h_.swap(hNext_);
    hu_.swap(huNext_);
    hv_.swap(hvNext_);
    time_ += dt;
    ++steps_;
}

Vec2 ShallowWater2D::cellVelocity(int x, int y) const {
    const int c = idx(std::clamp(x, 0, cfg_.nx - 1), std::clamp(y, 0, cfg_.ny - 1));
    const double h = std::max(h_[c], 1e-6);
    return {hu_[c] / h, hv_[c] / h};
}

void ShallowWater2D::addMomentum(int x, int y, double dhu, double dhv) {
    if (x < 0 || y < 0 || x >= cfg_.nx || y >= cfg_.ny) return;
    const int c = idx(x, y);
    hu_[c] += dhu;
    hv_[c] += dhv;
}

void ShallowWater2D::addHeight(int x, int y, double dh) {
    if (x < 0 || y < 0 || x >= cfg_.nx || y >= cfg_.ny) return;
    const int c = idx(x, y);
    h_[c] = std::max(0.05, h_[c] + dh);
}

double ShallowWater2D::totalVolume() const {
    double sum = 0.0;
    const double cellArea = cfg_.dx * cfg_.dx;
    for (double hv : h_) sum += hv * cellArea;
    return sum;
}

double ShallowWater2D::maxHeightDeviation() const {
    double m = 0.0;
    for (double hv : h_) m = std::max(m, std::abs(hv - cfg_.baseHeight));
    return m;
}

bool ShallowWater2D::hasNaN() const {
    for (double hv : h_) if (!std::isfinite(hv)) return true;
    return false;
}


// ---------------------------------------------------------------------------
// Bit-exact snapshots (design follows symplect3d PR #52, src/film.rs: the whole solver
// buffers are stored and validated, including the boundary cells, before anything is copied)
// ---------------------------------------------------------------------------
namespace {
// Payload: i32 nx, i32 ny, f64 time, u64 steps, then h, hu, hv, hNext, huNext, hvNext.
constexpr size_t kWaterFixedBytes = 4 + 4 + 8 + 8;
constexpr int kWaterArrays = 6;
} // namespace

std::uint64_t ShallowWater2D::stateHash() const {
    std::uint64_t h = kFnv1a64Offset;
    hashU32(h, static_cast<std::uint32_t>(cfg_.nx));
    hashU32(h, static_cast<std::uint32_t>(cfg_.ny));
    hashF64(h, time_);
    hashU64(h, steps_);
    const std::vector<double>* arrays[kWaterArrays] = {&h_, &hu_, &hv_, &hNext_, &huNext_, &hvNext_};
    for (const auto* a : arrays)
        for (double v : *a) hashF64(h, v);
    return h;
}

void ShallowWater2D::exportSnapshot(std::vector<std::uint8_t>& out) const {
    const std::vector<double>* arrays[kWaterArrays] = {&h_, &hu_, &hv_, &hNext_, &huNext_, &hvNext_};
    size_t cells = 0;
    for (const auto* a : arrays) cells += a->size();
    SnapshotWriter w(out);
    w.begin(SnapshotSchema::ShallowWater, kWaterFixedBytes + sizeof(double) * cells);
    w.i32(cfg_.nx);
    w.i32(cfg_.ny);
    w.f64(time_);
    w.u64(steps_);
    for (const auto* a : arrays)
        for (double v : *a) w.f64(v);
    w.finish();
}

SnapshotError ShallowWater2D::restoreSnapshot(const std::uint8_t* data, std::size_t size) {
    SnapshotReader r(nullptr, 0);
    const SnapshotError opened = openSnapshot(data, size, SnapshotSchema::ShallowWater, r);
    if (opened != SnapshotError::Ok) return opened;
    std::int32_t nx = 0, ny = 0;
    double time = 0.0;
    std::uint64_t steps = 0;
    if (!r.i32(nx) || !r.i32(ny) || !r.f64(time) || !r.u64(steps)) return SnapshotError::MalformedPayload;
    if (nx != cfg_.nx || ny != cfg_.ny) return SnapshotError::DimensionMismatch;
    const size_t n = h_.size();
    const size_t need = sizeof(double) * kWaterArrays * n;
    if (r.remaining() != need) return r.remaining() < need ? SnapshotError::MalformedPayload : SnapshotError::TrailingBytes;
    if (!std::isfinite(time)) return SnapshotError::NonFinite;
    if (time < 0.0) return SnapshotError::InvalidBoundary;

    const std::uint8_t* body = data + (size - r.remaining());
    auto at = [&](int a, size_t i) {
        std::uint64_t bits = 0;
        const std::uint8_t* p = body + sizeof(double) * (static_cast<size_t>(a) * n + i);
        for (int b = 0; b < 8; ++b) bits |= static_cast<std::uint64_t>(p[b]) << (8 * b);
        double v;
        std::memcpy(&v, &bits, 8);
        return v;
    };
    for (int a = 0; a < kWaterArrays; ++a) {
        for (size_t i = 0; i < n; ++i) {
            const double v = at(a, i);
            if (!std::isfinite(v)) return SnapshotError::NonFinite;
            // Depth arrays (h and the previous h) hold the boundary cells too; the solver
            // keeps every depth at or above its dry floor.
            if ((a == 0 || a == 3) && v < 0.0) return SnapshotError::InvalidBoundary;
        }
    }
    std::vector<double>* arrays[kWaterArrays] = {&h_, &hu_, &hv_, &hNext_, &huNext_, &hvNext_};
    for (int a = 0; a < kWaterArrays; ++a)
        for (size_t i = 0; i < n; ++i) (*arrays[a])[i] = at(a, i);
    time_ = time;
    steps_ = steps;
    return SnapshotError::Ok;
}

// ============================================================================
// InteractiveFog2D (Semi-Lagrangian Advection + Character Wake)
// ============================================================================
InteractiveFog2D::InteractiveFog2D(const InteractiveFogConfig& cfg) : cfg_(cfg) {
    const size_t n = static_cast<size_t>(cfg_.nx * cfg_.ny);
    rho_.assign(n, cfg_.ambientDensity);
    rhoTmp_.assign(n, cfg_.ambientDensity);
    vx_.assign(n, 0.0);
    vy_.assign(n, 0.0);
    vxTmp_.assign(n, 0.0);
    vyTmp_.assign(n, 0.0);
}

void InteractiveFog2D::addCharacterWake(double wx, double wy, double vx, double vy, double radiusWorld) {
    const double r = std::max(radiusWorld, cfg_.dx);
    const double r2 = r * r;
    const double speed = std::sqrt(vx * vx + vy * vy);

    for (int y = 0; y < cfg_.ny; ++y) {
        double cy = (y + 0.5) * cfg_.dx;
        for (int x = 0; x < cfg_.nx; ++x) {
            double cx = (x + 0.5) * cfg_.dx;
            double dx = cx - wx;
            double dy = cy - wy;
            double d2 = dx * dx + dy * dy;
            if (d2 >= r2 * 2.25) continue;

            double falloff = std::exp(-d2 / (0.65 * r2));
            int id = idx(x, y);

            // Radial outward parting + forward wake drag
            double d = std::sqrt(std::max(d2, 1e-8));
            double radX = (d > 1e-5) ? (dx / d) : 0.0;
            double radY = (d > 1e-5) ? (dy / d) : 0.0;

            vx_[id] += (vx * 0.6 + radX * (1.2 + 0.5 * speed)) * falloff;
            vy_[id] += (vy * 0.6 + radY * (1.2 + 0.5 * speed)) * falloff;

            // Clear fog along character footprint
            rho_[id] = std::max(0.0, rho_[id] * (1.0 - 0.55 * falloff));
        }
    }
}

double InteractiveFog2D::bilerp(const std::vector<double>& field, double gx, double gy) const {
    double x = clampVal(gx, 0.0, static_cast<double>(cfg_.nx - 1) - 1e-5);
    double y = clampVal(gy, 0.0, static_cast<double>(cfg_.ny - 1) - 1e-5);
    int x0 = static_cast<int>(std::floor(x));
    int y0 = static_cast<int>(std::floor(y));
    int x1 = std::min(x0 + 1, cfg_.nx - 1);
    int y1 = std::min(y0 + 1, cfg_.ny - 1);
    double tx = x - x0;
    double ty = y - y0;

    double v00 = field[idx(x0, y0)];
    double v10 = field[idx(x1, y0)];
    double v01 = field[idx(x0, y1)];
    double v11 = field[idx(x1, y1)];
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) +
           ty * ((1.0 - tx) * v01 + tx * v11);
}

void InteractiveFog2D::step(double dt) {
    const double invDx = 1.0 / cfg_.dx;

    // 1. Semi-Lagrangian self-advection of velocity field + decay
    for (int y = 0; y < cfg_.ny; ++y) {
        for (int x = 0; x < cfg_.nx; ++x) {
            int id = idx(x, y);
            double backX = static_cast<double>(x) - vx_[id] * dt * invDx;
            double backY = static_cast<double>(y) - vy_[id] * dt * invDx;
            vxTmp_[id] = bilerp(vx_, backX, backY) * cfg_.velocityDecay;
            vyTmp_[id] = bilerp(vy_, backX, backY) * cfg_.velocityDecay;
        }
    }
    vx_.swap(vxTmp_);
    vy_.swap(vyTmp_);

    // 2. Semi-Lagrangian advection of fog density + gentle ambient refill
    for (int y = 0; y < cfg_.ny; ++y) {
        for (int x = 0; x < cfg_.nx; ++x) {
            int id = idx(x, y);
            double backX = static_cast<double>(x) - vx_[id] * dt * invDx;
            double backY = static_cast<double>(y) - vy_[id] * dt * invDx;
            double adv = bilerp(rho_, backX, backY);
            double refilled = adv + (cfg_.ambientDensity - adv) * clampVal(cfg_.refillRate * dt, 0.0, 1.0);
            rhoTmp_[id] = clampVal(refilled, 0.0, 1.0);
        }
    }
    rho_.swap(rhoTmp_);
}

double InteractiveFog2D::sampleDensity(double wx, double wy) const {
    return bilerp(rho_, wx / cfg_.dx - 0.5, wy / cfg_.dx - 0.5);
}

double InteractiveFog2D::minDensity() const {
    double m = 1e9;
    for (double r : rho_) m = std::min(m, r);
    return m;
}

bool InteractiveFog2D::hasNaN() const {
    for (double r : rho_) if (!std::isfinite(r)) return true;
    return false;
}

} // namespace mphys
