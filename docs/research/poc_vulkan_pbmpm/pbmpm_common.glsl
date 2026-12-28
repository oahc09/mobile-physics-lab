// -----------------------------------------------------------------------------
// Derived in part from EA SEED "Position-Based MPM" WebGPU shaders (g2p2g.wgsl,
// bukkit*.wgsl, particle.inc.wgsl, matrix.inc.wgsl), SIGGRAPH 2024.
// Copyright (c) 2024 Electronic Arts Inc. All rights reserved.
// Licensed under the BSD-3-Clause license (see LICENSE.EA-SEED.txt).
// Vulkan/GLSL 450 port and modifications for mobile-physics-lab M2 research.
// -----------------------------------------------------------------------------
// Shared declarations for the 4-pass PB-MPM Vulkan compute PoC.
#ifndef PBMPM_COMMON_GLSL
#define PBMPM_COMMON_GLSL

// EA defaults: BukkitSize = 6, BukkitHaloSize = 1, ParticleDispatchSize = 64.
// Quadratic B-spline stencil spans nodes floor(p)-1 .. floor(p)+1, so a 1-node
// halo on each side is exactly enough: tile edge = 6 + 2*1 = 8.
const int  BUKKIT_SIZE   = 6;
const int  HALO          = 1;
const int  TILE_EDGE     = BUKKIT_SIZE + 2 * HALO;      // 8
const int  TILE_NODES    = TILE_EDGE * TILE_EDGE;       // 64
const int  WG_SIZE       = 64;                          // == TILE_NODES
const int  GUARDIAN_SIZE = 3;

const int MAT_LIQUID  = 0;
const int MAT_ELASTIC = 1;
const int MAT_SAND    = 2;
const int MAT_VISCO   = 3;

const int SHAPE_BOX    = 0;
const int SHAPE_CIRCLE = 1;
const int FUNC_EMIT         = 0;
const int FUNC_COLLIDER     = 1;
const int FUNC_DRAIN        = 2;
const int FUNC_INITIAL_EMIT = 3;

const int MOUSE_PUSH = 0;
const int MOUSE_GRAB = 1;

// std430, 96 bytes, identical layout to EA's WGSL Particle.
struct Particle {
    vec2 position;
    vec2 displacement;
    mat2 deformationGradient;
    mat2 deformationDisplacement;
    float liquidDensity;
    float mass;
    float material;
    float volume;
    float lambda;
    float logJp;
    vec3 color;
    float enabled;
};

// One record per dispatched workgroup of the fused pass (16 bytes).
struct BukkitThreadData {
    uint rangeStart;   // first entry in bukkitParticleData
    uint rangeCount;   // active particles in this workgroup (<= WG_SIZE)
    uint bukkitX;
    uint bukkitY;
};

struct SimShape {
    vec2 position;
    vec2 halfSize;
    float radius;
    float rotation;      // degrees
    float functionality;
    float shapeType;
    float emitMaterial;
    float emissionRate;
    float emissionSpeed;
    float padding;
};

layout(std140, set = 0, binding = 0) uniform SimConstants {
    uvec2 gridSize;          // node counts (EA indexes nodes 0..gridSize inclusive)
    uint  particleCapacity;
    uint  fixedPointScale;   // EA default 1e7 (10^exponent, exponent 7)
    uint  bukkitCountX;
    uint  bukkitCountY;
    uint  iteration;
    uint  iterationCount;
    uint  shapeCount;
    uint  useGridVolumeForLiquid;
    uint  mouseFunction;
    uint  simFrame;
    float deltaTime;
    float gravityStrength;
    float borderFriction;
    float liquidViscosity;
    float liquidRelaxation;
    float elasticRelaxation;
    float elasticityRatio;
    float plasticity;
    float frictionAngle;     // degrees
    float mouseActivation;
    float mouseRadius;
    float pad0;
    vec2  mousePosition;
    vec2  mouseVelocity;
} pc;

int encodeFixed(float v) { return int(v * float(pc.fixedPointScale)); }
float decodeFixed(int v) { return float(v) / float(pc.fixedPointScale); }

uint bukkitIndex(uvec2 b) { return b.y * pc.bukkitCountX + b.x; }
ivec2 positionToBukkit(vec2 p) { return ivec2(p / float(BUKKIT_SIZE)); }
uint gridNodeIndex(uvec2 n) { return 4u * (n.y * pc.gridSize.x + n.x); }
int localNodeIndex(ivec2 l) { return (l.y * TILE_EDGE + l.x) * 4; }

vec2 projectInsideGuardian(vec2 p, float guardian) {
    vec2 lo = vec2(guardian);
    vec2 hi = vec2(pc.gridSize) - vec2(guardian) - vec2(1.0);
    return clamp(p, lo, hi);
}

// ---- 2x2 matrix helpers (column-major, same convention as WGSL) ----
mat2 rot2(float t) { float c = cos(t), s = sin(t); return mat2(c, s, -s, c); }
float det2(mat2 m) { return m[0][0] * m[1][1] - m[0][1] * m[1][0]; }
float tr2(mat2 m) { return m[0][0] + m[1][1]; }
mat2 diag2(vec2 d) { return mat2(d.x, 0.0, 0.0, d.y); }
mat2 outer2(vec2 x, vec2 y) { return outerProduct(x, y); }
mat2 inverse2(mat2 m) {
    // Singular values are clamped during integration, so det is safe.
    float a = m[0][0], b = m[1][0], c = m[0][1], d = m[1][1];
    return (1.0 / det2(m)) * mat2(d, -c, -b, a);
}

struct SVDResult { mat2 U; vec2 Sigma; mat2 Vt; };

// Robust 2x2 SVD (Pedro Gimeno), as used by EA.
SVDResult svd2(mat2 m) {
    float E = (m[0][0] + m[1][1]) * 0.5;
    float F = (m[0][0] - m[1][1]) * 0.5;
    float G = (m[0][1] + m[1][0]) * 0.5;
    float H = (m[0][1] - m[1][0]) * 0.5;
    float Q = sqrt(E * E + H * H);
    float R = sqrt(F * F + G * G);
    float a1 = atan(G, F);
    float a2 = atan(H, E);
    float theta = (a2 - a1) * 0.5;
    float phi = (a2 + a1) * 0.5;
    SVDResult r;
    r.U = rot2(phi);
    r.Sigma = vec2(Q + R, Q - R);
    r.Vt = rot2(theta);
    return r;
}

struct QuadWeights { vec2 wx[3]; vec2 wy[3]; ivec2 base; };

QuadWeights quadraticWeights(vec2 p) {
    vec2 fl = floor(p);
    vec2 off = (p - fl) - 0.5;
    QuadWeights q;
    vec2 w0 = 0.5 * (0.5 - off) * (0.5 - off);
    vec2 w1 = 0.75 - off * off;
    vec2 w2 = 0.5 * (0.5 + off) * (0.5 + off);
    q.wx = vec2[3](vec2(w0.x), vec2(w1.x), vec2(w2.x));
    q.wy = vec2[3](vec2(w0.y), vec2(w1.y), vec2(w2.y));
    q.base = ivec2(fl) - 1;
    return q;
}

struct CollideResult { bool collides; float penetration; vec2 normal; vec2 pointOnCollider; };

CollideResult collideShape(SimShape s, vec2 pos) {
    CollideResult r;
    r.collides = false; r.penetration = 0.0; r.normal = vec2(0.0); r.pointOnCollider = pos;
    if (int(s.shapeType) == SHAPE_CIRCLE) {
        vec2 offset = s.position - pos;
        float len = length(offset);
        vec2 n = offset * (len == 0.0 ? 0.0 : 1.0 / len);
        r.collides = len <= s.radius;
        r.penetration = -(len - s.radius);
        r.normal = n;
        r.pointOnCollider = s.position + n * s.radius;
    } else if (int(s.shapeType) == SHAPE_BOX) {
        vec2 offset = pos - s.position;
        mat2 R = rot2(s.rotation / 180.0 * 3.14159265);
        vec2 rp = R * offset;
        vec2 pen = -(abs(rp) - s.halfSize);
        vec2 n = transpose(R) * (pen.y < pen.x ? vec2(0.0, sign(rp.y)) : vec2(sign(rp.x), 0.0));
        r.collides = min(pen.x, pen.y) > 0.0;
        r.penetration = min(pen.x, pen.y);
        r.normal = -n;
        r.pointOnCollider = s.position + transpose(R) * clamp(rp, -s.halfSize, s.halfSize);
    }
    return r;
}
#endif
