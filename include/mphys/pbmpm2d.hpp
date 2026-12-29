#pragma once

// 2D unified multi-material Position-Based MPM (PB-MPM) solver, CPU C++17.
//
// Ported from the EA SEED WebGPU PB-MPM sample (SIGGRAPH 2024), shaders/g2p2g.wgsl,
// shaders/particle.inc.wgsl and shaders/matrix.inc.wgsl.
//
// -----------------------------------------------------------------------------
// Copyright (c) 2024 Electronic Arts Inc. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1.  Redistributions of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
// 2.  Redistributions in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
// 3.  Neither the name of Electronic Arts, Inc. ("EA") nor the names of its
//     contributors may be used to endorse or promote products derived from this
//     software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
// -----------------------------------------------------------------------------
//
// Idea: instead of integrating stress explicitly, PB-MPM treats the per-particle
// displacement and its affine (MLS-MPM) displacement gradient as unknowns of a
// position-space constraint problem. Each iteration is one fused G2P2G pass:
//   grid:   normalise the scattered displacement by mass, apply collider and
//           border ("guardian") constraints to the grid displacement;
//   G2P:    gather displacement d and displacement gradient D = 4 B (quadratic B-spline);
//   solve:  project D onto the material constraint (liquid volume + viscosity,
//           elastic/viscoplastic SVD blend of rotation and volume-preserving Q, sand);
//   P2G:    scatter mass-weighted (d + D * offset) with the APIC/MLS affine term.
// On the last iteration of a substep the deformation is integrated
// (liquid: rho *= 1 + tr(D); solids: F = (I + D) F), plasticity is applied and the
// particle is advected, then gravity, pointer tools and particle-level collisions
// modify the displacement that seeds the next substep.
//
// Units: positions are in grid cells, y points up, dt is in seconds.
// All storage is allocated in initialize(); step() performs no heap allocation.

#include <cstdint>
#include <vector>

namespace mphys {

enum class PbMpmMaterial : std::uint8_t {
    Liquid = 0,  // fluid: scalar density, hydrostatic relaxation, deviatoric viscosity
    Elastic = 1, // jelly: recovers its rest shape
    Sand = 2,    // Drucker-Prager elastoplasticity (Klar et al. 2016)
    Visco = 3,   // slime: elastic with volume-preserving singular-value yield
};

enum class PbMpmPointerTool : std::uint8_t { None = 0, Push = 1, Grab = 2 };

enum class PbMpmShape : std::uint8_t { Circle = 0, Box = 1, Capsule = 2 };

struct PbMpmCollider2D {
    PbMpmShape shape = PbMpmShape::Circle;
    float cx = 0.0f, cy = 0.0f;       // centre (capsule: unused, see endpoints)
    float hx = 1.0f, hy = 1.0f;       // box half extents
    float rotation = 0.0f;            // box rotation, radians
    float radius = 1.0f;              // circle / capsule radius
    float ax = 0.0f, ay = 0.0f;       // capsule endpoints
    float bx = 0.0f, by = 0.0f;
};

struct PbMpm2DParams {
    int gridX = 64;               // cells in x; grid nodes are 0..gridX
    int gridY = 64;
    int maxParticles = 8192;
    int maxColliders = 16;
    int iterations = 4;           // PB iterations per substep (2..4 typical at 60 fps)
    int substeps = 1;
    float gravityStrength = 2.5f; // EA default; displacement -= gridY * g * dt^2
    float liquidRelaxation = 1.5f;
    float elasticRelaxation = 1.5f;
    float liquidViscosity = 0.01f;
    float elasticityRatio = 1.0f; // 1 = rigid rotation target, 0 = volume-preserving Q
    float frictionAngleDeg = 30.0f;
    float plasticity = 0.9f;      // visco yield: surface = exp(1 - plasticity)
    float borderFriction = 0.5f;
    bool useGridVolumeForLiquid = true;
    float guardianSize = 3.0f;    // particles kept this many cells inside the domain
    float particlesPerCellAxis = 2.0f;
};

struct PbMpm2DStats {
    int particles = 0;
    int finiteFailures = 0;   // non-finite positions/velocities seen in the last step
    int escaped = 0;          // particles outside the domain after the last step
    float kineticEnergy = 0.0f;
    float maxSpeed = 0.0f;    // cells / second
    float meanLiquidDensity = 0.0f;
    float minLiquidDensity = 0.0f;
    float maxLiquidDensity = 0.0f;
};

class PbMpm2D {
public:
    bool initialize(const PbMpm2DParams& params);
    void clear();

    // Returns particle index or -1 when full. volume defaults to 1 / particlesPerCellAxis^2.
    int addParticle(float x, float y, PbMpmMaterial material, float mass = 1.0f, float volume = -1.0f);
    // Adds a block of particles on a regular lattice covering [x0,x1] x [y0,y1]. Returns count added.
    int addBlock(float x0, float y0, float x1, float y1, PbMpmMaterial material, float spacing = 0.5f);

    int addCollider(const PbMpmCollider2D& c);
    void clearColliders();

    // Pointer / gesture interaction, applied on the last iteration of each substep.
    // Push: displacement += normalize(p - pos) * strength (EA mouseActivation, in cells).
    // Grab: displacement  = velocity * dt (particles follow the pointer).
    void setPointerTool(PbMpmPointerTool tool, float x, float y, float vx, float vy, float radius, float strength);
    void clearPointerTool() { pointerTool_ = PbMpmPointerTool::None; }

    void setGravity(float gx, float gy) { gravityX_ = gx; gravityY_ = gy; }

    // Advances one frame of dt seconds (params.substeps substeps, params.iterations iterations each).
    void step(float dt);

    const PbMpm2DParams& params() const { return params_; }
    void setIterations(int n) { params_.iterations = n < 1 ? 1 : n; }

    int particleCount() const { return count_; }
    float positionX(int i) const { return px_[static_cast<std::size_t>(i)]; }
    float positionY(int i) const { return py_[static_cast<std::size_t>(i)]; }
    float displacementX(int i) const { return dx_[static_cast<std::size_t>(i)]; }
    void setParticleDisplacement(int i, float dx, float dy) {
        if (i >= 0 && i < count_) {
            dx_[static_cast<std::size_t>(i)] = dx;
            dy_[static_cast<std::size_t>(i)] = dy;
        }
    }
    float displacementY(int i) const { return dy_[static_cast<std::size_t>(i)]; }
    PbMpmMaterial material(int i) const { return mat_[static_cast<std::size_t>(i)]; }
    float liquidDensity(int i) const { return density_[static_cast<std::size_t>(i)]; }
    float logJp(int i) const { return logJp_[static_cast<std::size_t>(i)]; }
    // det(F) for solids, liquidDensity for liquids.
    float volumeRatio(int i) const;
    void deformationGradient(int i, float out[4]) const;

    PbMpm2DStats stats(float dt) const;
    std::size_t reservedBytes() const;

private:
    void gridUpdate(int src);
    void particlePass(int iter, int iters, int src, int dst, float dt);
    void collideGridNode(float gx, float gy, float& ddx, float& ddy) const;
    // Signed-distance style query: returns true when inside, fills outward normal and penetration.
    bool queryCollider(const PbMpmCollider2D& c, float x, float y, float& nx, float& ny, float& pen,
                       float& pxOut, float& pyOut) const;

    PbMpm2DParams params_{};
    int count_ = 0;
    int nodesX_ = 0, nodesY_ = 0;
    float gravityX_ = 0.0f, gravityY_ = -1.0f;

    // Particles (SoA)
    std::vector<float> px_, py_, dx_, dy_;
    std::vector<float> f00_, f01_, f10_, f11_;
    std::vector<float> d00_, d01_, d10_, d11_;
    std::vector<float> density_, mass_, volume_, logJp_;
    std::vector<PbMpmMaterial> mat_;

    // Grid: displacement x, y, mass, volume; two buffers.
    std::vector<float> grid_[2];
    std::vector<PbMpmCollider2D> colliders_;

    PbMpmPointerTool pointerTool_ = PbMpmPointerTool::None;
    float ptrX_ = 0, ptrY_ = 0, ptrVX_ = 0, ptrVY_ = 0, ptrRadius_ = 0, ptrStrength_ = 0;
    int current_ = 0;
};

} // namespace mphys
