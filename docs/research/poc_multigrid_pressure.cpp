// poc_multigrid_pressure.cpp — standalone P4 research PoC (NOT part of libmphys.a).
//
// Compares, on identical 3D pressure Poisson systems with free-surface (Dirichlet p=0)
// and solid-wall (Neumann) boundary conditions:
//   * baseline : flip3d's in-place velocity-space Red-Black SOR (omega = 1.65, double),
//                reproduced verbatim from src/flip3d.cpp::projectIncompressible.
//   * RB-GS    : explicit-pressure Red-Black Gauss-Seidel (omega = 1) in float.
//   * RB-SOR   : explicit-pressure Red-Black SOR (omega = 1.65) in float.
//   * MG2 / MG3: 2- and 3-level V-cycles, Galerkin 2x2x2 aggregation (constant
//                prolongation, transpose restriction, P^T A P), RB-GS smoother,
//                mirroring physika hierarchy.h / cycle.h (3 pre + 3 post sweeps).
//   * PCG-*    : CG preconditioned by RB-GS/SOR sweeps or by one V-cycle.
//
// Build:  g++ -O3 -std=c++17 -o poc_multigrid_pressure docs/research/poc_multigrid_pressure.cpp
// Run:    ./poc_multigrid_pressure [--csv out.csv] [--reps N]
//   With no snapshot argument the program regenerates the five flip3d projection inputs
//   itself (24x14x12, 16^3, 32^3, 48^3, 64^3; frame 30 of the stock wave-tank scene, wave
//   pulse at frame 15) using the embedded copy of flip3d, then runs every solver.
//   Optional: ./poc_multigrid_pressure <snapshot.bin> [...] loads externally dumped grids
//   (int32 nx,ny,nz; float64 dx; uint8 cellType[nx*ny*nz]; float64 u,v,w MAC arrays).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <pmmintrin.h>
#include <xmmintrin.h>
#endif

using Clock = std::chrono::steady_clock;
static double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

enum : uint8_t { AIR = 0, FLUID = 1, SOLID = 2 };

struct Snapshot {
    int nx = 0, ny = 0, nz = 0;
    double dx = 0;
    std::vector<uint8_t> type;
    std::vector<double> u, v, w;
    size_t cIdx(int i, int j, int k) const { return size_t((k * ny + j) * nx + i); }
    size_t uIdx(int i, int j, int k) const { return size_t((k * ny + j) * (nx + 1) + i); }
    size_t vIdx(int i, int j, int k) const { return size_t((k * (ny + 1) + j) * nx + i); }
    size_t wIdx(int i, int j, int k) const { return size_t((k * ny + j) * nx + i); }
};

static bool loadSnapshot(const char* path, Snapshot& s) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    int hdr[3];
    if (std::fread(hdr, sizeof(int), 3, f) != 3) return false;
    s.nx = hdr[0]; s.ny = hdr[1]; s.nz = hdr[2];
    if (std::fread(&s.dx, sizeof(double), 1, f) != 1) return false;
    s.type.resize(size_t(s.nx) * s.ny * s.nz);
    s.u.resize(size_t(s.nx + 1) * s.ny * s.nz);
    s.v.resize(size_t(s.nx) * (s.ny + 1) * s.nz);
    s.w.resize(size_t(s.nx) * s.ny * (s.nz + 1));
    bool ok = std::fread(s.type.data(), 1, s.type.size(), f) == s.type.size() &&
              std::fread(s.u.data(), sizeof(double), s.u.size(), f) == s.u.size() &&
              std::fread(s.v.data(), sizeof(double), s.v.size(), f) == s.v.size() &&
              std::fread(s.w.data(), sizeof(double), s.w.size(), f) == s.w.size();
    std::fclose(f);
    return ok;
}

struct Norms { double l2 = 0, linf = 0; };

struct Snapshot;
extern Snapshot* g_capOut;
extern int g_capCountdown;

// ---------------------------------------------------------------- embedded flip3d snapshot generator
// Verbatim copy of include/mphys/flip3d.hpp + src/flip3d.cpp (plus a capture hook right before
// the pressure projection) so the benchmark is reproducible with a single g++ command.
namespace mphys {
struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    constexpr Vec3() = default;
    constexpr Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    double lenSq() const { return x * x + y * y + z * z; }
    double len() const { return std::sqrt(lenSq()); }
};
inline Vec3 operator*(double s, const Vec3& v) { return v * s; }
}


#include <cstdint>
#include <vector>

namespace mphys {

struct Flip3DConfig {
    int nx = 24;
    int ny = 14;
    int nz = 12;
    double dx = 0.14;
    double gravityY = -9.81;
    double flipRatio = 0.92;         // 0 = pure PIC, 1 = pure FLIP
    int pressureIters = 32;
    double overRelaxation = 1.65;    // SOR omega in (1, 2)
    double waveAmplitude = 0.32;     // moving left paddle amplitude (m)
    double waveFrequency = 0.75;     // wave paddle frequency (Hz)
    bool enableDiffuse = true;
    int maxDiffuseParticles = 600;
};

struct FlipParticle3D {
    Vec3 pos{0.0, 0.0, 0.0};
    Vec3 vel{0.0, 0.0, 0.0};
};

enum class DiffuseKind : uint8_t {
    Spray = 0,
    Foam  = 1
};

struct DiffuseParticle3D {
    Vec3 pos{0.0, 0.0, 0.0};
    Vec3 vel{0.0, 0.0, 0.0};
    float life = 1.0f;
    float maxLife = 1.0f;
    DiffuseKind kind = DiffuseKind::Spray;
};

class FlipFluid3D {
public:
    explicit FlipFluid3D(const Flip3DConfig& cfg = {});

    void reset();
    void step(double dt);
    void triggerWavePulse(double impulseSpeed = 2.6);

    void setFlipRatio(double r);
    void setWaveParams(double amp, double freq);

    const Flip3DConfig& config() const { return cfg_; }
    const std::vector<FlipParticle3D>& particles() const { return particles_; }
    const std::vector<DiffuseParticle3D>& diffuseParticles() const { return diffuse_; }

    double domainX() const { return cfg_.nx * cfg_.dx; }
    double domainY() const { return cfg_.ny * cfg_.dx; }
    double domainZ() const { return cfg_.nz * cfg_.dx; }
    double paddleX() const { return paddleX_; }

    double lastPreProjMaxDiv() const { return lastPreDiv_; }
    double lastPostProjMaxDiv() const { return lastPostDiv_; }
    bool allInsideDomain() const;
    bool hasNaN() const;

private:
    enum CellType : uint8_t { AIR = 0, FLUID = 1, SOLID = 2 };

    size_t uIdx(int i, int j, int k) const { return static_cast<size_t>((k * cfg_.ny + j) * (cfg_.nx + 1) + i); }
    size_t vIdx(int i, int j, int k) const { return static_cast<size_t>((k * (cfg_.ny + 1) + j) * cfg_.nx + i); }
    size_t wIdx(int i, int j, int k) const { return static_cast<size_t>((k * cfg_.ny + j) * cfg_.nx + i); }
    size_t cIdx(int i, int j, int k) const { return static_cast<size_t>((k * cfg_.ny + j) * cfg_.nx + i); }

    void transferP2G();
    void projectIncompressible(double dt);
    void transferG2P();
    Vec3 sampleGridVelocity(const Vec3& p, const std::vector<double>& uF,
                            const std::vector<double>& vF, const std::vector<double>& wF) const;
    double computeMaxFluidDivergence() const;

    Flip3DConfig cfg_;
    std::vector<FlipParticle3D> particles_;
    std::vector<DiffuseParticle3D> diffuse_;

    std::vector<double> u_, v_, w_;
    std::vector<double> uPrev_, vPrev_, wPrev_;
    std::vector<double> uWeight_, vWeight_, wWeight_;
    std::vector<uint8_t> cellType_;

    double time_ = 0.0;
    double paddleX_ = 0.14;
    double paddleVel_ = 0.0;
    double pulseVel_ = 0.0;
    double lastPreDiv_ = 0.0;
    double lastPostDiv_ = 0.0;
    uint32_t rngState_ = 0x9E3779B9u;
};

} // namespace mphys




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
    if (g_capCountdown == 0 && g_capOut) {
        g_capOut->nx = nx; g_capOut->ny = ny; g_capOut->nz = nz; g_capOut->dx = cfg_.dx;
        g_capOut->type = cellType_;
        g_capOut->u = u_; g_capOut->v = v_; g_capOut->w = w_;
        g_capOut = nullptr;
    } else if (g_capCountdown > 0) { --g_capCountdown; }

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

static Snapshot g_capStorage;
Snapshot* g_capOut = nullptr;
int g_capCountdown = 0;

// Runs the stock flip3d scene for `frame` steps (wave pulse at frame/2) and captures the
// MAC grid right before the projection of step `frame`.
static Snapshot generateSnapshot(int nx, int ny, int nz, int frame) {
    mphys::Flip3DConfig c;
    c.nx = nx; c.ny = ny; c.nz = nz;
    mphys::FlipFluid3D f(c);
    g_capStorage = Snapshot();
    for (int s = 0; s <= frame; ++s) {
        g_capCountdown = frame - s;
        g_capOut = &g_capStorage;
        if (s == frame / 2) f.triggerWavePulse(2.6);
        f.step(1.0 / 60.0);
    }
    return g_capStorage;
}

// ---------------------------------------------------------------- baseline
// Verbatim copy of the flip3d Red-Black SOR projection loop (double, omega 1.65).
struct Baseline {
    const Snapshot& s;
    std::vector<double> u, v, w;
    explicit Baseline(const Snapshot& snap) : s(snap) {}
    void reset() { u = s.u; v = s.v; w = s.w; }
    double divergence(int i, int j, int k) const {
        return (u[s.uIdx(i + 1, j, k)] - u[s.uIdx(i, j, k)]) +
               (v[s.vIdx(i, j + 1, k)] - v[s.vIdx(i, j, k)]) +
               (w[s.wIdx(i, j, k + 1)] - w[s.wIdx(i, j, k)]);
    }
    Norms residual() const {
        Norms n; double sum = 0; long cnt = 0;
        for (int k = 1; k < s.nz - 1; ++k)
            for (int j = 1; j < s.ny - 1; ++j)
                for (int i = 1; i < s.nx - 1; ++i) {
                    if (s.type[s.cIdx(i, j, k)] != FLUID) continue;
                    double d = divergence(i, j, k);
                    sum += d * d; n.linf = std::max(n.linf, std::abs(d)); ++cnt;
                }
        n.l2 = cnt ? std::sqrt(sum / double(cnt)) : 0.0;
        return n;
    }
    void iterate(int iters, double omega) {
        const int nx = s.nx, ny = s.ny, nz = s.nz;
        for (int iter = 0; iter < iters; ++iter) {
            for (int color = 0; color < 2; ++color) {
                for (int k = 1; k < nz - 1; ++k) {
                    for (int j = 1; j < ny - 1; ++j) {
                        for (int i = 1; i < nx - 1; ++i) {
                            if (((i + j + k) & 1) != color) continue;
                            if (s.type[s.cIdx(i, j, k)] != FLUID) continue;
                            const double sx0 = (s.type[s.cIdx(i - 1, j, k)] != SOLID) ? 1.0 : 0.0;
                            const double sx1 = (s.type[s.cIdx(i + 1, j, k)] != SOLID) ? 1.0 : 0.0;
                            const double sy0 = (s.type[s.cIdx(i, j - 1, k)] != SOLID) ? 1.0 : 0.0;
                            const double sy1 = (s.type[s.cIdx(i, j + 1, k)] != SOLID) ? 1.0 : 0.0;
                            const double sz0 = (s.type[s.cIdx(i, j, k - 1)] != SOLID) ? 1.0 : 0.0;
                            const double sz1 = (s.type[s.cIdx(i, j, k + 1)] != SOLID) ? 1.0 : 0.0;
                            const double sSum = sx0 + sx1 + sy0 + sy1 + sz0 + sz1;
                            if (sSum < 1e-6) continue;
                            const double div =
                                (u[s.uIdx(i + 1, j, k)] - u[s.uIdx(i, j, k)]) +
                                (v[s.vIdx(i, j + 1, k)] - v[s.vIdx(i, j, k)]) +
                                (w[s.wIdx(i, j, k + 1)] - w[s.wIdx(i, j, k)]);
                            const double pCorr = (-div / sSum) * omega;
                            u[s.uIdx(i,     j, k)] -= pCorr * sx0;
                            u[s.uIdx(i + 1, j, k)] += pCorr * sx1;
                            v[s.vIdx(i, j,     k)] -= pCorr * sy0;
                            v[s.vIdx(i, j + 1, k)] += pCorr * sy1;
                            w[s.wIdx(i, j, k    )] -= pCorr * sz0;
                            w[s.wIdx(i, j, k + 1)] += pCorr * sz1;
                        }
                    }
                }
            }
        }
    }
};

// ---------------------------------------------------------------- hierarchy
// One level stored as active-cell (fluid / aggregate) rows in CSR-like fixed 6-neighbour form.
struct Level {
    int nx = 0, ny = 0, nz = 0;
    std::vector<int> rowOf;        // cell -> row, -1 if inactive
    std::vector<int> ci, cj, ck;   // row -> coordinate
    std::vector<int> color;        // row -> (i+j+k)&1
    std::vector<int> nb;           // row*6 + d -> neighbour row, -1 if none
    std::vector<float> w;          // row*6 + d -> conductance
    std::vector<float> diag;       // includes Dirichlet (air / open) conductance
    std::vector<int> parent;       // row -> coarse row
    std::vector<float> x, b;
    int n() const { return int(diag.size()); }
};

static const int DX[6] = {-1, 1, 0, 0, 0, 0};
static const int DY[6] = {0, 0, -1, 1, 0, 0};
static const int DZ[6] = {0, 0, 0, 0, -1, 1};

struct Hierarchy {
    std::vector<Level> L;
    const Snapshot& s;
    explicit Hierarchy(const Snapshot& snap) : s(snap) {}

    void buildFine(std::vector<float>& rhsOut) {
        Level f;
        f.nx = s.nx; f.ny = s.ny; f.nz = s.nz;
        f.rowOf.assign(s.type.size(), -1);
        for (int k = 0; k < s.nz; ++k)
            for (int j = 0; j < s.ny; ++j)
                for (int i = 0; i < s.nx; ++i) {
                    if (s.type[s.cIdx(i, j, k)] != FLUID) continue;
                    f.rowOf[s.cIdx(i, j, k)] = f.n();
                    f.ci.push_back(i); f.cj.push_back(j); f.ck.push_back(k);
                    f.color.push_back((i + j + k) & 1);
                    f.diag.push_back(0.f);
                }
        const int n = f.n();
        f.nb.assign(size_t(n) * 6, -1);
        f.w.assign(size_t(n) * 6, 0.f);
        rhsOut.assign(n, 0.f);
        for (int r = 0; r < n; ++r) {
            int i = f.ci[r], j = f.cj[r], k = f.ck[r];
            for (int d = 0; d < 6; ++d) {
                int a = i + DX[d], b = j + DY[d], c = k + DZ[d];
                if (a < 0 || b < 0 || c < 0 || a >= s.nx || b >= s.ny || c >= s.nz) continue;
                uint8_t t = s.type[s.cIdx(a, b, c)];
                if (t == SOLID) continue;          // Neumann wall
                f.diag[r] += 1.f;                  // open face (fluid or air)
                if (t == FLUID) { f.nb[r * 6 + d] = f.rowOf[s.cIdx(a, b, c)]; f.w[r * 6 + d] = 1.f; }
            }
            // Right-hand side b = -div(u*) exactly as flip3d measures it.
            double div = (s.u[s.uIdx(i + 1, j, k)] - s.u[s.uIdx(i, j, k)]) +
                         (s.v[s.vIdx(i, j + 1, k)] - s.v[s.vIdx(i, j, k)]) +
                         (s.w[s.wIdx(i, j, k + 1)] - s.w[s.wIdx(i, j, k)]);
            rhsOut[r] = float(-div);
        }
        f.x.assign(n, 0.f);
        L.push_back(std::move(f));
    }

    // 2x2x2 aggregation keyed by even coordinates (physika half()).
    void coarsen() {
        const Level& f = L.back();
        Level c;
        c.nx = (f.nx + 1) / 2; c.ny = (f.ny + 1) / 2; c.nz = (f.nz + 1) / 2;
        c.rowOf.assign(size_t(c.nx) * c.ny * c.nz, -1);
        std::vector<int> parent(f.n());
        for (int r = 0; r < f.n(); ++r) {
            int I = f.ci[r] / 2, J = f.cj[r] / 2, K = f.ck[r] / 2;
            size_t key = size_t((K * c.ny + J) * c.nx + I);
            if (c.rowOf[key] < 0) {
                c.rowOf[key] = c.n();
                c.ci.push_back(I); c.cj.push_back(J); c.ck.push_back(K);
                c.color.push_back((I + J + K) & 1);
                c.diag.push_back(0.f);
            }
            parent[r] = c.rowOf[key];
        }
        const int nc = c.n();
        // Accumulate Galerkin couplings in a dense nc*nc scratch only if small; otherwise
        // use a per-row sorted small list via map-free linear search (degree is tiny).
        std::vector<std::vector<std::pair<int, float>>> cols(nc);
        auto add = [&](int a, int b, float val) {
            auto& v = cols[a];
            for (auto& e : v) if (e.first == b) { e.second += val; return; }
            v.push_back({b, val});
        };
        for (int r = 0; r < f.n(); ++r) {
            int P = parent[r];
            c.diag[P] += f.diag[r];
            for (int d = 0; d < 6; ++d) {
                int q = f.nb[r * 6 + d];
                if (q < 0) continue;
                float wgt = f.w[r * 6 + d];
                int Q = parent[q];
                if (Q == P) c.diag[P] -= wgt;       // internal edge removed by constant P
                else add(P, Q, wgt);
            }
        }
        c.nb.assign(size_t(nc) * 6, -1);
        c.w.assign(size_t(nc) * 6, 0.f);
        int maxDeg = 0;
        for (int a = 0; a < nc; ++a) {
            auto& v = cols[a];
            std::sort(v.begin(), v.end());
            maxDeg = std::max(maxDeg, int(v.size()));
            if (v.size() > 6) { std::fprintf(stderr, "coarse degree %zu > 6\n", v.size()); std::exit(2); }
            for (size_t e = 0; e < v.size(); ++e) { c.nb[a * 6 + e] = v[e].first; c.w[a * 6 + e] = v[e].second; }
        }
        c.x.assign(nc, 0.f); c.b.assign(nc, 0.f);
        L.back().parent = parent;
        L.push_back(std::move(c));
    }

    void build(int levels, std::vector<float>& rhs) {
        L.clear();
        buildFine(rhs);
        for (int l = 1; l < levels; ++l) coarsen();
    }
};

// ---------------------------------------------------------------- operators
static inline float neighborSum(const Level& l, int r, const std::vector<float>& x) {
    float sum = 0.f;
    const int* nb = &l.nb[r * 6];
    const float* w = &l.w[r * 6];
    for (int d = 0; d < 6; ++d) if (nb[d] >= 0) sum += w[d] * x[nb[d]];
    return sum;
}

// One colour sweep. reverse=false: red then black; reverse=true: black then red.
static void smooth(Level& l, int sweeps, float omega, bool reverse) {
    const int n = l.n();
    for (int s = 0; s < sweeps; ++s) {
        for (int c = 0; c < 2; ++c) {
            int color = reverse ? 1 - c : c;
            for (int r = 0; r < n; ++r) {
                if (l.color[r] != color) continue;
                float dg = l.diag[r];
                if (dg <= 0.f) continue;
                float gs = (l.b[r] + neighborSum(l, r, l.x)) / dg;
                l.x[r] = (omega == 1.f) ? gs : l.x[r] + omega * (gs - l.x[r]);
            }
        }
    }
}

static void residualVec(const Level& l, std::vector<float>& r) {
    r.resize(l.n());
    for (int i = 0; i < l.n(); ++i)
        r[i] = l.b[i] - (l.diag[i] * l.x[i] - neighborSum(l, i, l.x));
}

static Norms residualNorm(const Level& l) {
    Norms n; double sum = 0;
    for (int i = 0; i < l.n(); ++i) {
        double rr = double(l.b[i]) - (double(l.diag[i]) * l.x[i] - neighborSum(l, i, l.x));
        sum += rr * rr; n.linf = std::max(n.linf, std::abs(rr));
    }
    n.l2 = l.n() ? std::sqrt(sum / l.n()) : 0;
    return n;
}

static void restrictResidual(const Level& f, Level& c) {
    std::fill(c.b.begin(), c.b.end(), 0.f);
    std::fill(c.x.begin(), c.x.end(), 0.f);
    for (int r = 0; r < f.n(); ++r) {
        float res = f.b[r] - (f.diag[r] * f.x[r] - neighborSum(f, r, f.x));
        c.b[f.parent[r]] += res;
    }
}

static void prolongate(Level& f, const Level& c) {
    for (int r = 0; r < f.n(); ++r) f.x[r] += c.x[f.parent[r]];
}

struct MGParams {
    int pre = 3, post = 3, bottom = 24;
    float omega = 1.f;
    int bottomCg = 0;   // >0: solve the coarsest level with this many CG iterations instead
    int extraLevels = 0; // diagnostic: allow deeper hierarchies than the stored 3
};

static void cgSolve(Level& l, int iters);
static void vcycle(Hierarchy& h, int l, int last, const MGParams& p) {
    Level& lev = h.L[l];
    if (l == last) {
        if (p.bottomCg > 0) {
            cgSolve(lev, p.bottomCg);
            return;
        }
        smooth(lev, (p.bottom + 1) / 2, p.omega, false);
        smooth(lev, p.bottom / 2, p.omega, true);
        return;
    }
    smooth(lev, p.pre, p.omega, false);
    restrictResidual(lev, h.L[l + 1]);
    vcycle(h, l + 1, last, p);
    prolongate(lev, h.L[l + 1]);
    smooth(lev, p.post, p.omega, true);
}

// ---------------------------------------------------------------- CG
struct CG {
    std::vector<float> r, z, d, Ad;
    double rz = 0;
};

static double dot(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += double(a[i]) * b[i];
    return s;
}

static void applyA(const Level& l, const std::vector<float>& x, std::vector<float>& y) {
    y.resize(l.n());
    for (int i = 0; i < l.n(); ++i) y[i] = l.diag[i] * x[i] - neighborSum(l, i, x);
}

// Unpreconditioned CG on one level, starting from the current x (used as a coarse solver).
static void cgSolve(Level& l, int iters) {
    std::vector<float> r, d, Ad;
    residualVec(l, r);
    d = r;
    double rr = dot(r, r);
    double r0 = rr;
    for (int it = 0; it < iters && rr > 1e-12 * r0; ++it) {
        applyA(l, d, Ad);
        double denom = dot(d, Ad);
        if (!(denom > 0)) break;
        float alpha = float(rr / denom);
        for (int i = 0; i < l.n(); ++i) { l.x[i] += alpha * d[i]; r[i] -= alpha * Ad[i]; }
        double rrNew = dot(r, r);
        float beta = float(rrNew / rr);
        rr = rrNew;
        for (int i = 0; i < l.n(); ++i) d[i] = r[i] + beta * d[i];
    }
}

// ---------------------------------------------------------------- driver
struct Result {
    std::string grid, solver;
    int iters = 0;
    double setupMs = 0, solveMs = 0;
    Norms res;
    double relL2 = 0;
};

static FILE* g_csv = nullptr;
static std::vector<Result> g_results;

static void emit(const Result& r) {
    g_results.push_back(r);
    std::printf("%-10s %-26s %6d %9.3f %10.4f %12.4e %12.4e %10.3e\n", r.grid.c_str(), r.solver.c_str(),
                r.iters, r.setupMs, r.solveMs, r.res.l2, r.res.linf, r.relL2);
    if (g_csv)
        std::fprintf(g_csv, "%s,%s,%d,%.4f,%.4f,%.6e,%.6e,%.6e\n", r.grid.c_str(), r.solver.c_str(), r.iters,
                     r.setupMs, r.solveMs, r.res.l2, r.res.linf, r.relL2);
}

template <class F>
static double bestTime(F&& f, int reps) {
    double best = 1e300;
    for (int i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        f();
        best = std::min(best, msSince(t0));
    }
    return best;
}

static int g_reps = 5;

static void runSnapshot(Snapshot& s);
static void runCase(const char* path) {
    Snapshot s;
    if (!loadSnapshot(path, s)) { std::fprintf(stderr, "cannot read %s\n", path); std::exit(1); }
    runSnapshot(s);
}

static void runSnapshot(Snapshot& s) {
    char grid[32];
    std::snprintf(grid, sizeof grid, "%dx%dx%d", s.nx, s.ny, s.nz);
    int fluid = 0;
    for (auto t : s.type) fluid += (t == FLUID);

    Baseline base(s);
    base.reset();
    Norms init = base.residual();
    std::printf("\n== %s  cells=%zu fluid=%d  initial residual L2(rms)=%.4e Linf=%.4e ==\n", grid,
                s.type.size(), fluid, init.l2, init.linf);
    std::printf("%-10s %-26s %6s %9s %10s %12s %12s %10s\n", "grid", "solver", "iters",
                "setup_ms", "solve_ms", "L2_rms", "Linf", "relL2");

    // ---- baseline flip3d RB-SOR (double), iteration sweep
    const int baseIters[] = {8, 16, 32, 64, 128, 256, 512};
    Norms target32;
    for (int it : baseIters) {
        double t = bestTime([&] { base.reset(); base.iterate(it, 1.65); }, g_reps);
        Norms r = base.residual();
        if (it == 32) target32 = r;
        emit({grid, "baseline RB-SOR(1.65) f64", it, 0, t, r, r.l2 / init.l2});
    }

    // ---- explicit-pressure hierarchy (3 levels max)
    Hierarchy h(s);
    std::vector<float> rhs;
    double setup3 = bestTime([&] { h.build(3, rhs); }, g_reps);
    Hierarchy h2(s);
    std::vector<float> rhs2;
    double setup2 = bestTime([&] { h2.build(2, rhs2); }, g_reps);
    Hierarchy h1(s);
    std::vector<float> rhs1;
    double setup1 = bestTime([&] { h1.build(1, rhs1); }, g_reps);
    std::printf("levels: ");
    for (auto& l : h.L) std::printf("%d ", l.n());
    std::printf("(unknowns per level)\n");

    auto setRhs = [&](Hierarchy& hh, const std::vector<float>& b) {
        hh.L[0].b = b;
        std::fill(hh.L[0].x.begin(), hh.L[0].x.end(), 0.f);
    };

    // Equivalence check: explicit RB-SOR vs baseline after 32 iterations.
    {
        setRhs(h1, rhs1);
        for (int it = 0; it < 32; ++it) smooth(h1.L[0], 1, 1.65f, false);
        Norms r = residualNorm(h1.L[0]);
        std::printf("equivalence: explicit f32 RB-SOR(1.65) x32 L2=%.4e vs baseline L2=%.4e\n", r.l2, target32.l2);
    }

    const int gsIters[] = {8, 16, 32, 64, 128, 256, 512, 1024};
    for (float omega : {1.0f, 1.65f}) {
        for (int it : gsIters) {
            double t = bestTime([&] {
                setRhs(h1, rhs1);
                smooth(h1.L[0], it, omega, false);
            }, g_reps);
            Norms r = residualNorm(h1.L[0]);
            char name[64];
            std::snprintf(name, sizeof name, omega == 1.f ? "RB-GS(1.0) f32" : "RB-SOR(1.65) f32");
            emit({grid, name, it, setup1, t, r, r.l2 / init.l2});
            if (r.l2 < 1e-7 * init.l2) break;
        }
    }

    const int cycles[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    for (int levels = 2; levels <= 3; ++levels) {
        Hierarchy& hh = (levels == 2) ? h2 : h;
        const std::vector<float>& b = (levels == 2) ? rhs2 : rhs;
        double setup = (levels == 2) ? setup2 : setup3;
        for (float omega : {1.0f, 1.65f}) {
            MGParams p; p.omega = omega;
            for (int c : cycles) {
                double t = bestTime([&] {
                    setRhs(hh, b);
                    for (int q = 0; q < c; ++q) vcycle(hh, 0, levels - 1, p);
                }, g_reps);
                Norms r = residualNorm(hh.L[0]);
                char name[64];
                std::snprintf(name, sizeof name, "MG%d V-cycle w=%.2f", levels, omega);
                emit({grid, name, c, setup, t, r, r.l2 / init.l2});
                if (r.l2 < 1e-7 * init.l2) break;
            }
        }
    }

    // ---- PCG variants
    enum Prec { NONE, GS1, SOR2, MG2C, MG3C };
    const char* precName[] = {"CG (none)", "PCG RB-GS x1", "PCG RB-SOR x2", "PCG MG2 V-cycle", "PCG MG3 V-cycle"};
    for (Prec pc : {NONE, GS1, SOR2, MG2C, MG3C}) {
        Hierarchy& hh = (pc == MG2C) ? h2 : (pc == MG3C ? h : h1);
        const std::vector<float>& b = (pc == MG2C) ? rhs2 : (pc == MG3C ? rhs : rhs1);
        double setup = (pc == MG2C) ? setup2 : (pc == MG3C ? setup3 : setup1);
        Level& f = hh.L[0];
        CG cg;
        auto applyPrec = [&]() {
            switch (pc) {
                case NONE: cg.z = cg.r; break;
                case GS1:
                case SOR2: {
                    // Solve M z = r from z = 0 with symmetric RB sweeps; keep the solution x intact.
                    std::vector<float> saved = f.x;
                    f.b = cg.r; std::fill(f.x.begin(), f.x.end(), 0.f);
                    smooth(f, pc == GS1 ? 1 : 2, pc == GS1 ? 1.f : 1.65f, false);
                    smooth(f, pc == GS1 ? 1 : 2, pc == GS1 ? 1.f : 1.65f, true);
                    cg.z = f.x; f.x = saved; f.b = b;
                    break;
                }
                case MG2C:
                case MG3C: {
                    MGParams p;
                    std::vector<float> saved = f.x;
                    f.b = cg.r; std::fill(f.x.begin(), f.x.end(), 0.f);
                    vcycle(hh, 0, pc == MG2C ? 1 : 2, p);
                    cg.z = f.x; f.x = saved; f.b = b;
                    break;
                }
            }
        };
        auto solve = [&](int iters) {
            setRhs(hh, b);
            residualVec(f, cg.r);
            applyPrec();
            cg.d = cg.z;
            cg.rz = dot(cg.r, cg.z);
            for (int it = 0; it < iters; ++it) {
                applyA(f, cg.d, cg.Ad);
                double denom = dot(cg.d, cg.Ad);
                if (!(denom > 0)) break;
                float alpha = float(cg.rz / denom);
                for (int i = 0; i < f.n(); ++i) { f.x[i] += alpha * cg.d[i]; cg.r[i] -= alpha * cg.Ad[i]; }
                applyPrec();
                double rzNew = dot(cg.r, cg.z);
                float beta = float(rzNew / cg.rz);
                cg.rz = rzNew;
                for (int i = 0; i < f.n(); ++i) cg.d[i] = cg.z[i] + beta * cg.d[i];
            }
        };
        const int pcgIters[] = {2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256};
        for (int it : pcgIters) {
            double t = bestTime([&] { solve(it); }, g_reps);
            Norms r = residualNorm(f);
            emit({grid, precName[pc], it, setup, t, r, r.l2 / init.l2});
            if (r.l2 < 1e-7 * init.l2) break;
        }
    }

    // ---- summary: time to reach the baseline's 32-iteration residual (L2 and Linf)
    std::printf("-- time to reach baseline@32 residual on %s: L2=%.4e Linf=%.4e --\n", grid, target32.l2, target32.linf);
    double baseT = 0;
    for (auto& r : g_results) if (r.grid == grid && r.iters == 32 && r.solver.rfind("baseline", 0) == 0) baseT = r.solveMs;
    std::vector<std::string> names;
    for (auto& r : g_results) if (r.grid == grid && std::find(names.begin(), names.end(), r.solver) == names.end()) names.push_back(r.solver);
    for (auto& nm : names) {
        const Result* hitL2 = nullptr;
        const Result* hitBoth = nullptr;
        for (auto& r : g_results) {
            if (r.grid != grid || r.solver != nm) continue;
            if (!hitL2 && r.res.l2 <= target32.l2) hitL2 = &r;
            if (!hitBoth && r.res.l2 <= target32.l2 && r.res.linf <= target32.linf) hitBoth = &r;
        }
        std::printf("   %-26s L2: ", nm.c_str());
        if (hitL2) std::printf("iters=%4d solve=%9.4f ms speedup=%6.2fx", hitL2->iters, hitL2->solveMs, baseT / hitL2->solveMs);
        else std::printf("not reached");
        std::printf(" | L2&Linf: ");
        if (hitBoth) std::printf("iters=%4d solve=%9.4f ms speedup=%6.2fx", hitBoth->iters, hitBoth->solveMs, baseT / hitBoth->solveMs);
        else std::printf("not reached");
        std::printf("\n");
    }
}

int main(int argc, char** argv) {
#if defined(__x86_64__) || defined(_M_X64)
    // Flush denormals to zero, as mobile CPUs/GPUs do by default; otherwise the
    // post-convergence PCG iterates hit denormal penalties and distort timings.
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
    std::vector<const char*> files;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) {
            g_csv = std::fopen(argv[++i], "w");
            if (g_csv) std::fprintf(g_csv, "grid,solver,iters,setup_ms,solve_ms,L2_rms,Linf,relL2\n");
        } else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) {
            g_reps = std::atoi(argv[++i]);
        } else files.push_back(argv[i]);
    }
    if (files.empty()) {
        // Default: regenerate the five flip3d projection snapshots used in the report
        // (frame 30 of the stock wave-tank scene, wave pulse at frame 15).
        const int cases[5][3] = {{24, 14, 12}, {16, 16, 16}, {32, 32, 32}, {48, 48, 48}, {64, 64, 64}};
        for (auto& c : cases) {
            Snapshot s = generateSnapshot(c[0], c[1], c[2], 30);
            runSnapshot(s);
        }
    }
    for (auto f : files) runCase(f);
    if (g_csv) std::fclose(g_csv);
    return 0;
}
