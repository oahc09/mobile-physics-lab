#pragma once

#include "mphys/math3d.hpp"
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
