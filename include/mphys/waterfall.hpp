#pragma once

#include "mphys/math3d.hpp"
#include "mphys/shallow_water.hpp"
#include <cstdint>
#include <vector>

namespace mphys {

struct WaterfallConfig {
    int gridNx = 36;
    int gridNz = 36;
    double domainHalf = 2.4;       // world x, z in [-domainHalf, +domainHalf]
    double poolY = 0.18;           // bottom plunge pool height
    double gravityY = -9.81;
    double flowRate = 18.0;        // particles emitted per step (scaled by dt*60)
    double restitution = 0.32;     // rock-ledge bounce restitution
    double fogDissipation = 0.12;  // mist refill/decay rate toward low ambient
    int maxParticles = 1400;
};

struct WaterfallParticle {
    Vec3 pos{0.0, 0.0, 0.0};
    Vec3 vel{0.0, 0.0, 0.0};
    float life = 1.0f;
    bool splashed = false;
};

class WaterfallFogSim {
public:
    explicit WaterfallFogSim(const WaterfallConfig& cfg = {});

    void reset();
    void step(double dt);

    void setFlowRate(double r) { cfg_.flowRate = r; }
    void setRestitution(double e) { cfg_.restitution = e; }
    void setFogDissipation(double d) { cfg_.fogDissipation = d; }

    // Deterministic terraced contour canyon heightfield & analytic finite-difference normal
    double heightAt(double x, double z) const;
    Vec3 normalAt(double x, double z) const;

    const WaterfallConfig& config() const { return cfg_; }
    const std::vector<WaterfallParticle>& particles() const { return particles_; }
    const std::vector<double>& mistDensity() const { return mist_; }
    int mistNx() const { return fog_.nx(); }
    int mistNz() const { return fog_.ny(); }

    double averagePoolMist() const;
    double maxTerrainPenetration() const;
    double minMistDensity() const;
    bool hasNaN() const;

private:
    double nextRand01();

    WaterfallConfig cfg_;
    std::vector<WaterfallParticle> particles_;
    InteractiveFog2D fog_;
    std::vector<double> mist_; // positive accumulated mist density [0..1] advected by fog velocity field
    std::vector<double> mistTmp_;
    uint32_t rngState_ = 0x13579BDFu;
    double emitAccum_ = 0.0;
};

} // namespace mphys
