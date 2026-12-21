#pragma once

#include "mphys/math3d.hpp"
#include <cstdint>
#include <vector>

namespace mphys {

// ============================================================================
// 1. 3D Divergence-Free Curl-Noise Vector Field & Particle Advection
//    v(x, t) = curl(psi(x, t)), guaranteeing div(v) == 0 analytically.
// ============================================================================
Vec3 curlPotential3D(const Vec3& p, double time, double freq = 1.0);
Vec3 curlNoise3D(const Vec3& p, double time, double freq = 1.0, double eps = 1e-3);
double curlNoiseDivergence3D(const Vec3& p, double time, double freq = 1.0, double eps = 1e-3);

// RK2 midpoint advection of 3D particles in a divergence-free Curl-Noise field
// with soft radial containment inside domainRadius.
void advectParticlesCurl3D(std::vector<Vec3>& positions,
                           double dt,
                           double time,
                           double freq = 1.35,
                           double speed = 0.65,
                           double domainRadius = 1.15);

// ============================================================================
// 2. 3D Scalar Field & Marching Cubes Isosurface Reconstruction
// ============================================================================
struct ScalarField3D {
    int nx = 24;
    int ny = 24;
    int nz = 24;
    Vec3 origin{-1.2, -1.2, -1.2};
    double dx = 0.1;
    std::vector<float> values; // size == nx * ny * nz, idx = (z * ny + y) * nx + x

    ScalarField3D() = default;
    ScalarField3D(int nx_, int ny_, int nz_, const Vec3& origin_, double dx_)
        : nx(nx_), ny(ny_), nz(nz_), origin(origin_), dx(dx_),
          values(static_cast<size_t>(nx_ * ny_ * nz_), 0.0f) {}

    void clear(float v = 0.0f) { std::fill(values.begin(), values.end(), v); }

    size_t idx(int x, int y, int z) const {
        return static_cast<size_t>((z * ny + y) * nx + x);
    }

    float at(int x, int y, int z) const {
        x = (x < 0) ? 0 : (x >= nx ? nx - 1 : x);
        y = (y < 0) ? 0 : (y >= ny ? ny - 1 : y);
        z = (z < 0) ? 0 : (z >= nz ? nz - 1 : z);
        return values[idx(x, y, z)];
    }

    Vec3 gridToWorld(int x, int y, int z) const {
        return {origin.x + x * dx, origin.y + y * dx, origin.z + z * dx};
    }

    // Trilinear sample of scalar field at world position
    float sampleWorld(const Vec3& p) const;
    // Central-difference gradient at world position
    Vec3 gradientWorld(const Vec3& p) const;
};

struct IsoMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<uint32_t> indices;

    double totalSurfaceArea() const;
    bool hasNaN() const;
};

// Splat particles into a 3D metaball scalar field using Wyvill kernel (1 - (r/R)^2)^3
void splatParticlesToField(ScalarField3D& field,
                           const std::vector<Vec3>& positions,
                           double kernelRadius = 0.36);

// Full 256-case Marching Cubes extraction with smooth central-difference gradient normals.
// If insideIsGreater is true (e.g. metaballs: field > isoLevel is inside), outward normal = -grad.
// If insideIsGreater is false (e.g. signed distance field: field < isoLevel is inside), outward normal = +grad.
IsoMesh extractMarchingCubes(const ScalarField3D& field,
                             float isoLevel = 0.5f,
                             bool insideIsGreater = true);

} // namespace mphys
