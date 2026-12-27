#include "mphys/simd_neon.hpp"

#include <algorithm>
#include <cmath>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mphys {

void ParticleSoA::resize(int n) {
    count = n;
    // Reserve at least 1 extra static dummy vertex at the end, padded to multiple of 4
    paddedCount = ((n + 4) / 4) * 4;
    px.assign(paddedCount, 0.0f);
    py.assign(paddedCount, 0.0f);
    pz.assign(paddedCount, 0.0f);
    prevX.assign(paddedCount, 0.0f);
    prevY.assign(paddedCount, 0.0f);
    prevZ.assign(paddedCount, 0.0f);
    vx.assign(paddedCount, 0.0f);
    vy.assign(paddedCount, 0.0f);
    vz.assign(paddedCount, 0.0f);
    invM.assign(paddedCount, 0.0f);
}

void DistBatchSoA::add(int32_t i, int32_t j, float rest, float comp) {
    idxI.push_back(i);
    idxJ.push_back(j);
    restLen.push_back(rest);
    compliance.push_back(comp);
    lambda.push_back(0.0f);
    count = static_cast<int>(idxI.size());
}

void DistBatchSoA::finalizePadding(int dummyVertexIdx) {
    count = static_cast<int>(idxI.size());
    paddedCount = ((count + 3) / 4) * 4;
    while (static_cast<int>(idxI.size()) < paddedCount) {
        idxI.push_back(dummyVertexIdx);
        idxJ.push_back(dummyVertexIdx);
        restLen.push_back(1.0f);
        compliance.push_back(0.0f);
        lambda.push_back(0.0f);
    }
}

void DistBatchSoA::resetLambdas() {
    std::fill(lambda.begin(), lambda.end(), 0.0f);
}

// ============================================================================
// Scalar Reference Implementations
// ============================================================================
void predictPositionsScalar(ParticleSoA& p, float accelX, float accelY, float accelZ,
                            float damping, float dt) {
    for (int i = 0; i < p.count; ++i) {
        p.prevX[i] = p.px[i];
        p.prevY[i] = p.py[i];
        p.prevZ[i] = p.pz[i];
        if (p.invM[i] <= 0.0f) continue;

        p.vx[i] = (p.vx[i] + accelX * dt) * damping;
        p.vy[i] = (p.vy[i] + accelY * dt) * damping;
        p.vz[i] = (p.vz[i] + accelZ * dt) * damping;

        p.px[i] += p.vx[i] * dt;
        p.py[i] += p.vy[i] * dt;
        p.pz[i] += p.vz[i] * dt;
    }
}

void updateVelocitiesScalar(ParticleSoA& p, float dt) {
    const float invDt = 1.0f / dt;
    for (int i = 0; i < p.count; ++i) {
        if (p.invM[i] <= 0.0f) {
            p.vx[i] = 0.0f;
            p.vy[i] = 0.0f;
            p.vz[i] = 0.0f;
        } else {
            p.vx[i] = (p.px[i] - p.prevX[i]) * invDt;
            p.vy[i] = (p.py[i] - p.prevY[i]) * invDt;
            p.vz[i] = (p.pz[i] - p.prevZ[i]) * invDt;
        }
    }
}

void solveDistanceBatchScalar(ParticleSoA& p, DistBatchSoA& batch, float invDt2) {
    for (int k = 0; k < batch.count; ++k) {
        int i = batch.idxI[k];
        int j = batch.idxJ[k];
        float w1 = p.invM[i];
        float w2 = p.invM[j];
        float wSum = w1 + w2;
        if (wSum <= 0.0f) continue;

        float dx = p.px[i] - p.px[j];
        float dy = p.py[i] - p.py[j];
        float dz = p.pz[i] - p.pz[j];
        float lenSq = dx * dx + dy * dy + dz * dz;
        if (lenSq < 1e-12f) continue;

        float invLen = 1.0f / std::sqrt(lenSq);
        float len = lenSq * invLen;
        float C = len - batch.restLen[k];
        float alphaTilde = batch.compliance[k] * invDt2;
        float dLam = (-C - alphaTilde * batch.lambda[k]) / (wSum + alphaTilde);
        batch.lambda[k] += dLam;

        float s = dLam * invLen;
        float cx = dx * s;
        float cy = dy * s;
        float cz = dz * s;

        p.px[i] += cx * w1;
        p.py[i] += cy * w1;
        p.pz[i] += cz * w1;
        p.px[j] -= cx * w2;
        p.py[j] -= cy * w2;
        p.pz[j] -= cz * w2;
    }
}


// Deterministic unit normal perpendicular to the capsule axis, used when a
// particle lies on the centerline and the radial direction is undefined.
void capsuleAxisFallbackNormal(float abx, float aby, float abz,
                               float& nx, float& ny, float& nz) {
    const float abLenSq = abx * abx + aby * aby + abz * abz;
    if (!(abLenSq > 1e-12f)) {
        nx = 0.0f; ny = 1.0f; nz = 0.0f;
        return;
    }
    const float invLen = 1.0f / std::sqrt(abLenSq);
    const float ux = abx * invLen, uy = aby * invLen, uz = abz * invLen;
    // cross(axis, ref). ref = +X unless the axis is nearly parallel to X.
    float cx, cy, cz;
    if (std::fabs(ux) < 0.9f) {
        cx = 0.0f; cy = uz; cz = -uy;          // axis x (1,0,0)
    } else {
        cx = -uz; cy = 0.0f; cz = ux;          // axis x (0,1,0)
    }
    const float cl = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (cl > 1e-12f) {
        nx = cx / cl; ny = cy / cl; nz = cz / cl;
    } else {
        nx = 0.0f; ny = 1.0f; nz = 0.0f;
    }
}

void solveCapsulePushoutScalar(ParticleSoA& p, const Capsule3Df& cap) {
    const float abx = cap.bx - cap.ax;
    const float aby = cap.by - cap.ay;
    const float abz = cap.bz - cap.az;
    const float abLenSq = abx * abx + aby * aby + abz * abz;
    const float invAbLenSq = (abLenSq > 1e-12f) ? (1.0f / abLenSq) : 0.0f;
    const float r2 = cap.radius * cap.radius;

    for (int i = 0; i < p.count; ++i) {
        if (p.invM[i] <= 0.0f) continue;
        float apx = p.px[i] - cap.ax;
        float apy = p.py[i] - cap.ay;
        float apz = p.pz[i] - cap.az;
        float t = (apx * abx + apy * aby + apz * abz) * invAbLenSq;
        t = std::max(0.0f, std::min(1.0f, t));

        float qx = cap.ax + abx * t;
        float qy = cap.ay + aby * t;
        float qz = cap.az + abz * t;

        float dx = p.px[i] - qx;
        float dy = p.py[i] - qy;
        float dz = p.pz[i] - qz;
        float dSq = dx * dx + dy * dy + dz * dz;
        if (dSq < r2) {
            if (dSq > 1e-12f) {
                float scale = cap.radius / std::sqrt(dSq);
                p.px[i] = qx + dx * scale;
                p.py[i] = qy + dy * scale;
                p.pz[i] = qz + dz * scale;
            } else {
                float nx, ny, nz;
                capsuleAxisFallbackNormal(abx, aby, abz, nx, ny, nz);
                p.px[i] = qx + nx * cap.radius;
                p.py[i] = qy + ny * cap.radius;
                p.pz[i] = qz + nz * cap.radius;
            }
        }
    }
}

// ============================================================================
// ARM NEON 4-Wide SIMD Implementations (with clean scalar fallback on non-ARM)
// ============================================================================
#if defined(__ARM_NEON) || defined(__aarch64__)

namespace {

// Fast 4-wide reciprocal square root: vrsqrteq_f32 + 1 Newton-Raphson refinement step.
inline float32x4_t neonFastRsqrt(float32x4_t x) {
    float32x4_t est = vrsqrteq_f32(x);
    float32x4_t step = vrsqrtsq_f32(vmulq_f32(x, est), est);
    est = vmulq_f32(est, step);
    // Second NR step gives full 24-bit IEEE-754 float accuracy at minimal cost
    step = vrsqrtsq_f32(vmulq_f32(x, est), est);
    return vmulq_f32(est, step);
}

// Fast 4-wide reciprocal: vrecpeq_f32 + 2 NR refinements.
inline float32x4_t neonFastRecip(float32x4_t x) {
    float32x4_t est = vrecpeq_f32(x);
    est = vmulq_f32(vrecpsq_f32(x, est), est);
    est = vmulq_f32(vrecpsq_f32(x, est), est);
    return est;
}

} // namespace

void predictPositionsNeon(ParticleSoA& p, float accelX, float accelY, float accelZ,
                          float damping, float dt) {
    const float32x4_t vAxDt = vdupq_n_f32(accelX * dt);
    const float32x4_t vAyDt = vdupq_n_f32(accelY * dt);
    const float32x4_t vAzDt = vdupq_n_f32(accelZ * dt);
    const float32x4_t vDamp = vdupq_n_f32(damping);
    const float32x4_t vDt   = vdupq_n_f32(dt);
    const float32x4_t vZero = vdupq_n_f32(0.0f);

    for (int i = 0; i < p.paddedCount; i += 4) {
        float32x4_t x  = vld1q_f32(&p.px[i]);
        float32x4_t y  = vld1q_f32(&p.py[i]);
        float32x4_t z  = vld1q_f32(&p.pz[i]);
        vst1q_f32(&p.prevX[i], x);
        vst1q_f32(&p.prevY[i], y);
        vst1q_f32(&p.prevZ[i], z);

        float32x4_t im = vld1q_f32(&p.invM[i]);
        uint32x4_t dynMask = vcgtq_f32(im, vZero);

        float32x4_t vx = vld1q_f32(&p.vx[i]);
        float32x4_t vy = vld1q_f32(&p.vy[i]);
        float32x4_t vz = vld1q_f32(&p.vz[i]);

        float32x4_t nvx = vmulq_f32(vaddq_f32(vx, vAxDt), vDamp);
        float32x4_t nvy = vmulq_f32(vaddq_f32(vy, vAyDt), vDamp);
        float32x4_t nvz = vmulq_f32(vaddq_f32(vz, vAzDt), vDamp);

        vx = vbslq_f32(dynMask, nvx, vx);
        vy = vbslq_f32(dynMask, nvy, vy);
        vz = vbslq_f32(dynMask, nvz, vz);

        float32x4_t nx = vmlaq_f32(x, vx, vDt);
        float32x4_t ny = vmlaq_f32(y, vy, vDt);
        float32x4_t nz = vmlaq_f32(z, vz, vDt);

        vst1q_f32(&p.vx[i], vx);
        vst1q_f32(&p.vy[i], vy);
        vst1q_f32(&p.vz[i], vz);
        vst1q_f32(&p.px[i], vbslq_f32(dynMask, nx, x));
        vst1q_f32(&p.py[i], vbslq_f32(dynMask, ny, y));
        vst1q_f32(&p.pz[i], vbslq_f32(dynMask, nz, z));
    }
}

void updateVelocitiesNeon(ParticleSoA& p, float dt) {
    const float32x4_t vInvDt = vdupq_n_f32(1.0f / dt);
    const float32x4_t vZero  = vdupq_n_f32(0.0f);

    for (int i = 0; i < p.paddedCount; i += 4) {
        float32x4_t im = vld1q_f32(&p.invM[i]);
        uint32x4_t dynMask = vcgtq_f32(im, vZero);

        float32x4_t vx = vmulq_f32(vsubq_f32(vld1q_f32(&p.px[i]), vld1q_f32(&p.prevX[i])), vInvDt);
        float32x4_t vy = vmulq_f32(vsubq_f32(vld1q_f32(&p.py[i]), vld1q_f32(&p.prevY[i])), vInvDt);
        float32x4_t vz = vmulq_f32(vsubq_f32(vld1q_f32(&p.pz[i]), vld1q_f32(&p.prevZ[i])), vInvDt);

        vst1q_f32(&p.vx[i], vbslq_f32(dynMask, vx, vZero));
        vst1q_f32(&p.vy[i], vbslq_f32(dynMask, vy, vZero));
        vst1q_f32(&p.vz[i], vbslq_f32(dynMask, vz, vZero));
    }
}

void solveDistanceBatchNeon(ParticleSoA& p, DistBatchSoA& batch, float invDt2) {
    const float32x4_t vInvDt2 = vdupq_n_f32(invDt2);
    const float32x4_t vEps    = vdupq_n_f32(1e-12f);
    const float32x4_t vZero   = vdupq_n_f32(0.0f);

    for (int k = 0; k < batch.paddedCount; k += 4) {
        const int i0 = batch.idxI[k + 0], i1 = batch.idxI[k + 1], i2 = batch.idxI[k + 2], i3 = batch.idxI[k + 3];
        const int j0 = batch.idxJ[k + 0], j1 = batch.idxJ[k + 1], j2 = batch.idxJ[k + 2], j3 = batch.idxJ[k + 3];

        alignas(16) float aX[4] = {p.px[i0], p.px[i1], p.px[i2], p.px[i3]};
        alignas(16) float aY[4] = {p.py[i0], p.py[i1], p.py[i2], p.py[i3]};
        alignas(16) float aZ[4] = {p.pz[i0], p.pz[i1], p.pz[i2], p.pz[i3]};
        alignas(16) float bX[4] = {p.px[j0], p.px[j1], p.px[j2], p.px[j3]};
        alignas(16) float bY[4] = {p.py[j0], p.py[j1], p.py[j2], p.py[j3]};
        alignas(16) float bZ[4] = {p.pz[j0], p.pz[j1], p.pz[j2], p.pz[j3]};
        alignas(16) float w1A[4] = {p.invM[i0], p.invM[i1], p.invM[i2], p.invM[i3]};
        alignas(16) float w2A[4] = {p.invM[j0], p.invM[j1], p.invM[j2], p.invM[j3]};

        float32x4_t x1 = vld1q_f32(aX), y1 = vld1q_f32(aY), z1 = vld1q_f32(aZ);
        float32x4_t x2 = vld1q_f32(bX), y2 = vld1q_f32(bY), z2 = vld1q_f32(bZ);
        float32x4_t w1 = vld1q_f32(w1A), w2 = vld1q_f32(w2A);
        float32x4_t wSum = vaddq_f32(w1, w2);

        float32x4_t dx = vsubq_f32(x1, x2);
        float32x4_t dy = vsubq_f32(y1, y2);
        float32x4_t dz = vsubq_f32(z1, z2);

        float32x4_t lenSq = vmlaq_f32(vmlaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
        uint32x4_t valid = vandq_u32(vcgtq_f32(wSum, vZero), vcgtq_f32(lenSq, vEps));

        // Safe floor to avoid NaN in rsqrt on inactive lanes
        float32x4_t safeLenSq = vmaxq_f32(lenSq, vEps);
        float32x4_t invLen = neonFastRsqrt(safeLenSq);
        float32x4_t len = vmulq_f32(safeLenSq, invLen);

        float32x4_t rest = vld1q_f32(&batch.restLen[k]);
        float32x4_t alphaTilde = vmulq_f32(vld1q_f32(&batch.compliance[k]), vInvDt2);
        float32x4_t lam = vld1q_f32(&batch.lambda[k]);

        float32x4_t C = vsubq_f32(len, rest);
        float32x4_t denom = vmaxq_f32(vaddq_f32(wSum, alphaTilde), vEps);
        float32x4_t num = vnegq_f32(vmlaq_f32(C, alphaTilde, lam));
        float32x4_t dLam = vbslq_f32(valid, vmulq_f32(num, neonFastRecip(denom)), vZero);

        vst1q_f32(&batch.lambda[k], vaddq_f32(lam, dLam));

        float32x4_t s = vmulq_f32(dLam, invLen);
        float32x4_t cx = vmulq_f32(dx, s);
        float32x4_t cy = vmulq_f32(dy, s);
        float32x4_t cz = vmulq_f32(dz, s);

        x1 = vmlaq_f32(x1, cx, w1);
        y1 = vmlaq_f32(y1, cy, w1);
        z1 = vmlaq_f32(z1, cz, w1);
        x2 = vmlsq_f32(x2, cx, w2);
        y2 = vmlsq_f32(y2, cy, w2);
        z2 = vmlsq_f32(z2, cz, w2);

        vst1q_f32(aX, x1); vst1q_f32(aY, y1); vst1q_f32(aZ, z1);
        vst1q_f32(bX, x2); vst1q_f32(bY, y2); vst1q_f32(bZ, z2);

        // Scatter back (safe because vertices within a graph-colored batch are disjoint)
        p.px[i0] = aX[0]; p.px[i1] = aX[1]; p.px[i2] = aX[2]; p.px[i3] = aX[3];
        p.py[i0] = aY[0]; p.py[i1] = aY[1]; p.py[i2] = aY[2]; p.py[i3] = aY[3];
        p.pz[i0] = aZ[0]; p.pz[i1] = aZ[1]; p.pz[i2] = aZ[2]; p.pz[i3] = aZ[3];
        p.px[j0] = bX[0]; p.px[j1] = bX[1]; p.px[j2] = bX[2]; p.px[j3] = bX[3];
        p.py[j0] = bY[0]; p.py[j1] = bY[1]; p.py[j2] = bY[2]; p.py[j3] = bY[3];
        p.pz[j0] = bZ[0]; p.pz[j1] = bZ[1]; p.pz[j2] = bZ[2]; p.pz[j3] = bZ[3];
    }
}

void solveCapsulePushoutNeon(ParticleSoA& p, const Capsule3Df& cap) {
    const float abx = cap.bx - cap.ax;
    const float aby = cap.by - cap.ay;
    const float abz = cap.bz - cap.az;
    const float abLenSq = abx * abx + aby * aby + abz * abz;
    const float invAbLenSq = (abLenSq > 1e-12f) ? (1.0f / abLenSq) : 0.0f;

    const float32x4_t vAx = vdupq_n_f32(cap.ax);
    const float32x4_t vAy = vdupq_n_f32(cap.ay);
    const float32x4_t vAz = vdupq_n_f32(cap.az);
    const float32x4_t vAbx = vdupq_n_f32(abx);
    const float32x4_t vAby = vdupq_n_f32(aby);
    const float32x4_t vAbz = vdupq_n_f32(abz);
    const float32x4_t vInvAb2 = vdupq_n_f32(invAbLenSq);
    const float32x4_t vR  = vdupq_n_f32(cap.radius);
    const float32x4_t vR2 = vdupq_n_f32(cap.radius * cap.radius);
    const float32x4_t vZero = vdupq_n_f32(0.0f);
    const float32x4_t vOne  = vdupq_n_f32(1.0f);
    const float32x4_t vEps  = vdupq_n_f32(1e-12f);

    float fnx, fny, fnz;
    capsuleAxisFallbackNormal(abx, aby, abz, fnx, fny, fnz);
    const float32x4_t vFx = vdupq_n_f32(fnx);
    const float32x4_t vFy = vdupq_n_f32(fny);
    const float32x4_t vFz = vdupq_n_f32(fnz);

    for (int i = 0; i < p.paddedCount; i += 4) {
        float32x4_t im = vld1q_f32(&p.invM[i]);
        uint32x4_t dynMask = vcgtq_f32(im, vZero);

        float32x4_t x = vld1q_f32(&p.px[i]);
        float32x4_t y = vld1q_f32(&p.py[i]);
        float32x4_t z = vld1q_f32(&p.pz[i]);

        float32x4_t apx = vsubq_f32(x, vAx);
        float32x4_t apy = vsubq_f32(y, vAy);
        float32x4_t apz = vsubq_f32(z, vAz);

        float32x4_t dot = vmlaq_f32(vmlaq_f32(vmulq_f32(apx, vAbx), apy, vAby), apz, vAbz);
        float32x4_t t = vminq_f32(vOne, vmaxq_f32(vZero, vmulq_f32(dot, vInvAb2)));

        float32x4_t qx = vmlaq_f32(vAx, vAbx, t);
        float32x4_t qy = vmlaq_f32(vAy, vAby, t);
        float32x4_t qz = vmlaq_f32(vAz, vAbz, t);

        float32x4_t dx = vsubq_f32(x, qx);
        float32x4_t dy = vsubq_f32(y, qy);
        float32x4_t dz = vsubq_f32(z, qz);

        float32x4_t dSq = vmlaq_f32(vmlaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
        uint32x4_t inside = vandq_u32(dynMask, vcltq_f32(dSq, vR2));
        uint32x4_t nonDeg = vcgtq_f32(dSq, vEps);

        float32x4_t scale = vmulq_f32(vR, neonFastRsqrt(vmaxq_f32(dSq, vEps)));
        float32x4_t pxOut = vbslq_f32(nonDeg, vmlaq_f32(qx, dx, scale), vmlaq_f32(qx, vFx, vR));
        float32x4_t pyOut = vbslq_f32(nonDeg, vmlaq_f32(qy, dy, scale), vmlaq_f32(qy, vFy, vR));
        float32x4_t pzOut = vbslq_f32(nonDeg, vmlaq_f32(qz, dz, scale), vmlaq_f32(qz, vFz, vR));

        vst1q_f32(&p.px[i], vbslq_f32(inside, pxOut, x));
        vst1q_f32(&p.py[i], vbslq_f32(inside, pyOut, y));
        vst1q_f32(&p.pz[i], vbslq_f32(inside, pzOut, z));
    }
}

#else

void predictPositionsNeon(ParticleSoA& p, float accelX, float accelY, float accelZ,
                          float damping, float dt) {
    predictPositionsScalar(p, accelX, accelY, accelZ, damping, dt);
}

void updateVelocitiesNeon(ParticleSoA& p, float dt) {
    updateVelocitiesScalar(p, dt);
}

void solveDistanceBatchNeon(ParticleSoA& p, DistBatchSoA& batch, float invDt2) {
    solveDistanceBatchScalar(p, batch, invDt2);
}

void solveCapsulePushoutNeon(ParticleSoA& p, const Capsule3Df& cap) {
    solveCapsulePushoutScalar(p, cap);
}

#endif

// ============================================================================
// Aligned SoA storage and ranged hot-path kernels
// ============================================================================
void RigidBodySoA2D::resize(int n) {
    count = std::max(0, n);
    paddedCount = ((count + 3) / 4) * 4;
    storage_.allocate(17, paddedCount);
    float** lanes[] = {&x, &y, &th, &vx, &vy, &w, &invM, &invI, &hx, &hy,
                       &cosT, &sinT, &minX, &minY, &maxX, &maxY, &active};
    for (int i = 0; i < 17; ++i) *lanes[i] = storage_.lane(i);
    for (int i = 0; i < paddedCount; ++i) cosT[i] = 1.0f;
}

void ClothParticleSoA::resize(int n) {
    count = std::max(0, n);
    paddedCount = ((count + 4) / 4) * 4; // at least one static dummy vertex
    storage_.allocate(10, paddedCount);
    float** lanes[] = {&px, &py, &pz, &prevX, &prevY, &prevZ, &vx, &vy, &vz, &invM};
    for (int i = 0; i < 10; ++i) *lanes[i] = storage_.lane(i);
}

ClothConstraintSoA::~ClothConstraintSoA() {
    if (indices_) ::operator delete(indices_, std::align_val_t(16));
}

ClothConstraintSoA::ClothConstraintSoA(ClothConstraintSoA&& o) noexcept { *this = std::move(o); }

ClothConstraintSoA& ClothConstraintSoA::operator=(ClothConstraintSoA&& o) noexcept {
    if (this != &o) {
        if (indices_) ::operator delete(indices_, std::align_val_t(16));
        storage_ = std::move(o.storage_);
        count = o.count; paddedCount = o.paddedCount;
        idxI = o.idxI; idxJ = o.idxJ; restLen = o.restLen; compliance = o.compliance; lambda = o.lambda;
        indices_ = o.indices_; indexBytes_ = o.indexBytes_;
        o.indices_ = nullptr; o.indexBytes_ = 0; o.count = 0; o.paddedCount = 0;
        o.idxI = o.idxJ = nullptr; o.restLen = o.compliance = o.lambda = nullptr;
    }
    return *this;
}

void ClothConstraintSoA::build(const std::vector<int32_t>& i, const std::vector<int32_t>& j,
                               const std::vector<float>& rest, const std::vector<float>& comp, int32_t dummyVertex) {
    count = static_cast<int>(i.size());
    paddedCount = ((count + 3) / 4) * 4;
    storage_.allocate(3, paddedCount);
    restLen = storage_.lane(0);
    compliance = storage_.lane(1);
    lambda = storage_.lane(2);
    if (indices_) ::operator delete(indices_, std::align_val_t(16));
    indices_ = nullptr;
    indexBytes_ = static_cast<size_t>(paddedCount) * 2 * sizeof(int32_t);
    if (indexBytes_ > 0) indices_ = static_cast<int32_t*>(::operator new(indexBytes_, std::align_val_t(16)));
    idxI = indices_;
    idxJ = indices_ ? indices_ + paddedCount : nullptr;
    for (int k = 0; k < paddedCount; ++k) {
        if (k < count) {
            idxI[k] = i[k]; idxJ[k] = j[k]; restLen[k] = rest[k]; compliance[k] = comp[k];
        } else {
            idxI[k] = dummyVertex; idxJ[k] = dummyVertex; restLen[k] = 1.0f; compliance[k] = 0.0f;
        }
        lambda[k] = 0.0f;
    }
}

void ClothConstraintSoA::resetLambdas() {
    for (int k = 0; k < paddedCount; ++k) lambda[k] = 0.0f;
}

// Keep scalar and NEON arithmetic in the same order without fused multiply-add,
// so both paths agree to within rounding of the same IEEE operations.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

namespace {

inline void rigidVelS(RigidBodySoA2D& b, int s, int e, float dgx, float dgy) {
    for (int i = s; i < e; ++i) {
        if (b.active[i] <= 0.0f) continue;
        b.vx[i] += dgx;
        b.vy[i] += dgy;
    }
}
inline void rigidDampS(RigidBodySoA2D& b, int s, int e, float lk, float ak) {
    for (int i = s; i < e; ++i) {
        if (b.active[i] <= 0.0f) continue;
        b.vx[i] *= lk;
        b.vy[i] *= lk;
        b.w[i] *= ak;
    }
}
inline void rigidPosS(RigidBodySoA2D& b, int s, int e, float dt) {
    for (int i = s; i < e; ++i) {
        if (b.active[i] <= 0.0f) continue;
        b.x[i] += b.vx[i] * dt;
        b.y[i] += b.vy[i] * dt;
        b.th[i] += b.w[i] * dt;
    }
}
inline void rigidAABBS(RigidBodySoA2D& b, int s, int e, float m) {
    for (int i = s; i < e; ++i) {
        const float c = std::fabs(b.cosT[i]);
        const float sn = std::fabs(b.sinT[i]);
        const float ex = c * b.hx[i] + sn * b.hy[i] + m;
        const float ey = sn * b.hx[i] + c * b.hy[i] + m;
        b.minX[i] = b.x[i] - ex;
        b.maxX[i] = b.x[i] + ex;
        b.minY[i] = b.y[i] - ey;
        b.maxY[i] = b.y[i] + ey;
    }
}
inline void clothPredictS(ClothParticleSoA& p, int s, int e, float dx, float dy, float dz, float dt) {
    for (int i = s; i < e; ++i) {
        p.prevX[i] = p.px[i]; p.prevY[i] = p.py[i]; p.prevZ[i] = p.pz[i];
        if (p.invM[i] <= 0.0f) continue;
        p.vx[i] += dx; p.vy[i] += dy; p.vz[i] += dz;
        p.px[i] += p.vx[i] * dt; p.py[i] += p.vy[i] * dt; p.pz[i] += p.vz[i] * dt;
    }
}
inline void clothDampS(ClothParticleSoA& p, int s, int e, float k) {
    for (int i = s; i < e; ++i) {
        if (p.invM[i] <= 0.0f) continue;
        p.vx[i] *= k; p.vy[i] *= k; p.vz[i] *= k;
    }
}
inline void clothVelS(ClothParticleSoA& p, int s, int e, float inv) {
    for (int i = s; i < e; ++i) {
        if (p.invM[i] <= 0.0f) { p.vx[i] = p.vy[i] = p.vz[i] = 0.0f; continue; }
        p.vx[i] = (p.px[i] - p.prevX[i]) * inv;
        p.vy[i] = (p.py[i] - p.prevY[i]) * inv;
        p.vz[i] = (p.pz[i] - p.prevZ[i]) * inv;
    }
}
inline void clothDistS(ClothParticleSoA& p, ClothConstraintSoA& c, int s, int e, float invDt2) {
    for (int k = s; k < e; ++k) {
        const int i = c.idxI[k], j = c.idxJ[k];
        const float w1 = p.invM[i], w2 = p.invM[j], ws = w1 + w2;
        if (ws <= 0.0f) continue;
        const float dx = p.px[i] - p.px[j], dy = p.py[i] - p.py[j], dz = p.pz[i] - p.pz[j];
        const float l2 = dx * dx + dy * dy + dz * dz;
        if (l2 < 1e-12f) continue;
        const float len = std::sqrt(l2);
        const float a = c.compliance[k] * invDt2;
        const float dl = (-(len - c.restLen[k]) - a * c.lambda[k]) / (ws + a);
        c.lambda[k] += dl;
        const float sc = dl / len;
        const float cx = dx * sc, cy = dy * sc, cz = dz * sc;
        p.px[i] += cx * w1; p.py[i] += cy * w1; p.pz[i] += cz * w1;
        p.px[j] -= cx * w2; p.py[j] -= cy * w2; p.pz[j] -= cz * w2;
    }
}

struct CapsulePrep {
    float abx, aby, abz, invAb2, r2, fx, fy, fz;
};
CapsulePrep prepCapsule(const Capsule3Df& cap) {
    CapsulePrep q;
    q.abx = cap.bx - cap.ax; q.aby = cap.by - cap.ay; q.abz = cap.bz - cap.az;
    const float l2 = q.abx * q.abx + q.aby * q.aby + q.abz * q.abz;
    q.invAb2 = l2 > 1e-12f ? 1.0f / l2 : 0.0f;
    q.r2 = cap.radius * cap.radius;
    capsuleAxisFallbackNormal(q.abx, q.aby, q.abz, q.fx, q.fy, q.fz);
    return q;
}
inline void clothCapsuleS(ClothParticleSoA& p, int s, int e, const Capsule3Df& cap, const CapsulePrep& q) {
    for (int i = s; i < e; ++i) {
        if (p.invM[i] <= 0.0f) continue;
        const float ax = p.px[i] - cap.ax, ay = p.py[i] - cap.ay, az = p.pz[i] - cap.az;
        float t = (ax * q.abx + ay * q.aby + az * q.abz) * q.invAb2;
        t = std::max(0.0f, std::min(1.0f, t));
        const float qx = cap.ax + q.abx * t, qy = cap.ay + q.aby * t, qz = cap.az + q.abz * t;
        const float dx = p.px[i] - qx, dy = p.py[i] - qy, dz = p.pz[i] - qz;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (!(d2 < q.r2)) continue;
        if (d2 > 1e-12f) {
            const float sc = cap.radius / std::sqrt(d2);
            p.px[i] = qx + dx * sc; p.py[i] = qy + dy * sc; p.pz[i] = qz + dz * sc;
        } else {
            p.px[i] = qx + q.fx * cap.radius; p.py[i] = qy + q.fy * cap.radius; p.pz[i] = qz + q.fz * cap.radius;
        }
    }
}

#ifdef __ARM_NEON
inline float32x4_t ld(const float* p) { return vld1q_f32(p); }
inline void st(float* p, float32x4_t v) { vst1q_f32(p, v); }
inline float32x4_t madd(float32x4_t a, float32x4_t b, float32x4_t c) { return vaddq_f32(a, vmulq_f32(b, c)); }
inline float32x4_t msub(float32x4_t a, float32x4_t b, float32x4_t c) { return vsubq_f32(a, vmulq_f32(b, c)); }
inline float32x4_t dot3(float32x4_t x, float32x4_t y, float32x4_t z, float32x4_t u, float32x4_t v, float32x4_t w) {
    return madd(madd(vmulq_f32(x, u), y, v), z, w);
}
inline float32x4_t vsqrt(float32x4_t x) {
#if defined(__aarch64__)
    return vsqrtq_f32(x);
#else
    alignas(16) float t[4]; vst1q_f32(t, x);
    for (float& f : t) f = std::sqrt(f);
    return vld1q_f32(t);
#endif
}
inline float32x4_t vdiv(float32x4_t a, float32x4_t b) {
#if defined(__aarch64__)
    return vdivq_f32(a, b);
#else
    alignas(16) float ta[4], tb[4]; vst1q_f32(ta, a); vst1q_f32(tb, b);
    for (int i = 0; i < 4; ++i) ta[i] /= tb[i];
    return vld1q_f32(ta);
#endif
}
inline float32x4_t gather4(const float* p, const int32_t* idx) {
    alignas(16) float t[4] = {p[idx[0]], p[idx[1]], p[idx[2]], p[idx[3]]};
    return vld1q_f32(t);
}
inline void scatter4(float* p, const int32_t* idx, float32x4_t v) {
    alignas(16) float t[4]; vst1q_f32(t, v);
    p[idx[0]] = t[0]; p[idx[1]] = t[1]; p[idx[2]] = t[2]; p[idx[3]] = t[3];
}
#endif

inline bool neonOn(bool useNeon) {
#ifdef __ARM_NEON
    return useNeon;
#else
    (void)useNeon;
    return false;
#endif
}

} // namespace

void rigidIntegrateVelocity(RigidBodySoA2D& b, int begin, int end, float gx, float gy, float dt, bool useNeon) {
    const float dgx = gx * dt, dgy = gy * dt;
    int i = begin;
#ifdef __ARM_NEON
    if (neonOn(useNeon)) {
        const float32x4_t vgx = vdupq_n_f32(dgx), vgy = vdupq_n_f32(dgy), z = vdupq_n_f32(0.0f);
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t m = vcgtq_f32(ld(b.active + i), z);
            const float32x4_t vx = ld(b.vx + i), vy = ld(b.vy + i);
            st(b.vx + i, vbslq_f32(m, vaddq_f32(vx, vgx), vx));
            st(b.vy + i, vbslq_f32(m, vaddq_f32(vy, vgy), vy));
        }
    }
#else
    (void)neonOn(useNeon);
#endif
    rigidVelS(b, i, end, dgx, dgy);
}

void rigidDampVelocity(RigidBodySoA2D& b, int begin, int end, float linKeep, float angKeep, bool useNeon) {
    int i = begin;
#ifdef __ARM_NEON
    if (useNeon) {
        const float32x4_t lk = vdupq_n_f32(linKeep), ak = vdupq_n_f32(angKeep), z = vdupq_n_f32(0.0f);
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t m = vcgtq_f32(ld(b.active + i), z);
            const float32x4_t vx = ld(b.vx + i), vy = ld(b.vy + i), w = ld(b.w + i);
            st(b.vx + i, vbslq_f32(m, vmulq_f32(vx, lk), vx));
            st(b.vy + i, vbslq_f32(m, vmulq_f32(vy, lk), vy));
            st(b.w + i, vbslq_f32(m, vmulq_f32(w, ak), w));
        }
    }
#else
    (void)useNeon;
#endif
    rigidDampS(b, i, end, linKeep, angKeep);
}

void rigidIntegratePosition(RigidBodySoA2D& b, int begin, int end, float dt, bool useNeon) {
    int i = begin;
#ifdef __ARM_NEON
    if (useNeon) {
        const float32x4_t h = vdupq_n_f32(dt), z = vdupq_n_f32(0.0f);
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t m = vcgtq_f32(ld(b.active + i), z);
            const float32x4_t x = ld(b.x + i), y = ld(b.y + i), t = ld(b.th + i);
            st(b.x + i, vbslq_f32(m, madd(x, ld(b.vx + i), h), x));
            st(b.y + i, vbslq_f32(m, madd(y, ld(b.vy + i), h), y));
            st(b.th + i, vbslq_f32(m, madd(t, ld(b.w + i), h), t));
        }
    }
#else
    (void)useNeon;
#endif
    rigidPosS(b, i, end, dt);
}

void rigidSymplecticEuler(RigidBodySoA2D& b, int begin, int end, float gx, float gy,
                          float linKeep, float angKeep, float dt, bool useNeon) {
    const float dgx = gx * dt, dgy = gy * dt;
    int i = begin;
#ifdef __ARM_NEON
    if (useNeon) {
        const float32x4_t vgx = vdupq_n_f32(dgx), vgy = vdupq_n_f32(dgy), h = vdupq_n_f32(dt);
        const float32x4_t lk = vdupq_n_f32(linKeep), ak = vdupq_n_f32(angKeep), z = vdupq_n_f32(0.0f);
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t m = vcgtq_f32(ld(b.active + i), z);
            const float32x4_t vx0 = ld(b.vx + i), vy0 = ld(b.vy + i), w0 = ld(b.w + i);
            const float32x4_t vx = vbslq_f32(m, vmulq_f32(vaddq_f32(vx0, vgx), lk), vx0);
            const float32x4_t vy = vbslq_f32(m, vmulq_f32(vaddq_f32(vy0, vgy), lk), vy0);
            const float32x4_t w = vbslq_f32(m, vmulq_f32(w0, ak), w0);
            const float32x4_t x = ld(b.x + i), y = ld(b.y + i), t = ld(b.th + i);
            st(b.vx + i, vx); st(b.vy + i, vy); st(b.w + i, w);
            st(b.x + i, vbslq_f32(m, madd(x, vx, h), x));
            st(b.y + i, vbslq_f32(m, madd(y, vy, h), y));
            st(b.th + i, vbslq_f32(m, madd(t, w, h), t));
        }
    }
#else
    (void)useNeon;
#endif
    rigidVelS(b, i, end, dgx, dgy);
    rigidDampS(b, i, end, linKeep, angKeep);
    rigidPosS(b, i, end, dt);
}

void rigidBuildAABB(RigidBodySoA2D& b, int begin, int end, float margin, bool useNeon) {
    int i = begin;
#ifdef __ARM_NEON
    if (useNeon) {
        const float32x4_t m = vdupq_n_f32(margin);
        for (; i + 4 <= end; i += 4) {
            const float32x4_t c = vabsq_f32(ld(b.cosT + i)), s = vabsq_f32(ld(b.sinT + i));
            const float32x4_t hx = ld(b.hx + i), hy = ld(b.hy + i);
            const float32x4_t ex = vaddq_f32(madd(vmulq_f32(c, hx), s, hy), m);
            const float32x4_t ey = vaddq_f32(madd(vmulq_f32(s, hx), c, hy), m);
            const float32x4_t x = ld(b.x + i), y = ld(b.y + i);
            st(b.minX + i, vsubq_f32(x, ex)); st(b.maxX + i, vaddq_f32(x, ex));
            st(b.minY + i, vsubq_f32(y, ey)); st(b.maxY + i, vaddq_f32(y, ey));
        }
    }
#else
    (void)useNeon;
#endif
    rigidAABBS(b, i, end, margin);
}

void rigidRefreshRotation(RigidBodySoA2D& b, int begin, int end) {
    for (int i = begin; i < end; ++i) {
        b.cosT[i] = std::cos(b.th[i]);
        b.sinT[i] = std::sin(b.th[i]);
    }
}

void clothPredict(ClothParticleSoA& p, int begin, int end, float ax, float ay, float az, float dt, bool useNeon) {
    const float dx = ax * dt, dy = ay * dt, dz = az * dt;
    int i = begin;
#ifdef __ARM_NEON
    if (useNeon) {
        const float32x4_t gx = vdupq_n_f32(dx), gy = vdupq_n_f32(dy), gz = vdupq_n_f32(dz);
        const float32x4_t h = vdupq_n_f32(dt), z = vdupq_n_f32(0.0f);
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t m = vcgtq_f32(ld(p.invM + i), z);
            const float32x4_t x = ld(p.px + i), y = ld(p.py + i), zz = ld(p.pz + i);
            st(p.prevX + i, x); st(p.prevY + i, y); st(p.prevZ + i, zz);
            const float32x4_t vx0 = ld(p.vx + i), vy0 = ld(p.vy + i), vz0 = ld(p.vz + i);
            const float32x4_t vx = vbslq_f32(m, vaddq_f32(vx0, gx), vx0);
            const float32x4_t vy = vbslq_f32(m, vaddq_f32(vy0, gy), vy0);
            const float32x4_t vz = vbslq_f32(m, vaddq_f32(vz0, gz), vz0);
            st(p.vx + i, vx); st(p.vy + i, vy); st(p.vz + i, vz);
            st(p.px + i, vbslq_f32(m, madd(x, vx, h), x));
            st(p.py + i, vbslq_f32(m, madd(y, vy, h), y));
            st(p.pz + i, vbslq_f32(m, madd(zz, vz, h), zz));
        }
    }
#else
    (void)useNeon;
#endif
    clothPredictS(p, i, end, dx, dy, dz, dt);
}

void clothDampVelocity(ClothParticleSoA& p, int begin, int end, float keep, bool useNeon) {
    int i = begin;
#ifdef __ARM_NEON
    if (useNeon) {
        const float32x4_t k = vdupq_n_f32(keep), z = vdupq_n_f32(0.0f);
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t m = vcgtq_f32(ld(p.invM + i), z);
            const float32x4_t vx = ld(p.vx + i), vy = ld(p.vy + i), vz = ld(p.vz + i);
            st(p.vx + i, vbslq_f32(m, vmulq_f32(vx, k), vx));
            st(p.vy + i, vbslq_f32(m, vmulq_f32(vy, k), vy));
            st(p.vz + i, vbslq_f32(m, vmulq_f32(vz, k), vz));
        }
    }
#else
    (void)useNeon;
#endif
    clothDampS(p, i, end, keep);
}

void clothUpdateVelocity(ClothParticleSoA& p, int begin, int end, float dt, bool useNeon) {
    const float inv = 1.0f / dt;
    int i = begin;
#ifdef __ARM_NEON
    if (useNeon) {
        const float32x4_t k = vdupq_n_f32(inv), z = vdupq_n_f32(0.0f);
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t m = vcgtq_f32(ld(p.invM + i), z);
            st(p.vx + i, vbslq_f32(m, vmulq_f32(vsubq_f32(ld(p.px + i), ld(p.prevX + i)), k), z));
            st(p.vy + i, vbslq_f32(m, vmulq_f32(vsubq_f32(ld(p.py + i), ld(p.prevY + i)), k), z));
            st(p.vz + i, vbslq_f32(m, vmulq_f32(vsubq_f32(ld(p.pz + i), ld(p.prevZ + i)), k), z));
        }
    }
#else
    (void)useNeon;
#endif
    clothVelS(p, i, end, inv);
}

void clothSolveDistance(ClothParticleSoA& p, ClothConstraintSoA& c, int begin, int end, float invDt2, bool useNeon) {
    int k = begin;
#ifdef __ARM_NEON
    if (useNeon) {
        const float32x4_t vi = vdupq_n_f32(invDt2), z = vdupq_n_f32(0.0f), eps = vdupq_n_f32(1e-12f), one = vdupq_n_f32(1.0f);
        for (; k + 4 <= end; k += 4) {
            const int32_t* I = c.idxI + k;
            const int32_t* J = c.idxJ + k;
            const float32x4_t w1 = gather4(p.invM, I), w2 = gather4(p.invM, J), ws = vaddq_f32(w1, w2);
            const float32x4_t ax = gather4(p.px, I), ay = gather4(p.py, I), az = gather4(p.pz, I);
            const float32x4_t bx = gather4(p.px, J), by = gather4(p.py, J), bz = gather4(p.pz, J);
            const float32x4_t dx = vsubq_f32(ax, bx), dy = vsubq_f32(ay, by), dz = vsubq_f32(az, bz);
            const float32x4_t l2 = dot3(dx, dy, dz, dx, dy, dz);
            const uint32x4_t m = vandq_u32(vcgtq_f32(ws, z), vcgeq_f32(l2, eps));
            const float32x4_t len = vsqrt(vbslq_f32(m, l2, one));
            const float32x4_t a = vmulq_f32(ld(c.compliance + k), vi);
            const float32x4_t lam = ld(c.lambda + k);
            const float32x4_t C = vsubq_f32(len, ld(c.restLen + k));
            const float32x4_t num = msub(vnegq_f32(C), a, lam);
            const float32x4_t den = vbslq_f32(m, vaddq_f32(ws, a), one);
            const float32x4_t dl = vbslq_f32(m, vdiv(num, den), z);
            st(c.lambda + k, vbslq_f32(m, vaddq_f32(lam, dl), lam));
            const float32x4_t sc = vdiv(dl, len);
            const float32x4_t cx = vmulq_f32(dx, sc), cy = vmulq_f32(dy, sc), cz = vmulq_f32(dz, sc);
            scatter4(p.px, I, vbslq_f32(m, madd(ax, cx, w1), ax));
            scatter4(p.py, I, vbslq_f32(m, madd(ay, cy, w1), ay));
            scatter4(p.pz, I, vbslq_f32(m, madd(az, cz, w1), az));
            scatter4(p.px, J, vbslq_f32(m, msub(bx, cx, w2), bx));
            scatter4(p.py, J, vbslq_f32(m, msub(by, cy, w2), by));
            scatter4(p.pz, J, vbslq_f32(m, msub(bz, cz, w2), bz));
        }
    }
#else
    (void)useNeon;
#endif
    clothDistS(p, c, k, end, invDt2);
}

void clothSolveCapsule(ClothParticleSoA& p, int begin, int end, const Capsule3Df& cap, bool useNeon) {
    const CapsulePrep q = prepCapsule(cap);
    int i = begin;
#ifdef __ARM_NEON
    if (useNeon) {
        const float32x4_t Ax = vdupq_n_f32(cap.ax), Ay = vdupq_n_f32(cap.ay), Az = vdupq_n_f32(cap.az);
        const float32x4_t Bx = vdupq_n_f32(q.abx), By = vdupq_n_f32(q.aby), Bz = vdupq_n_f32(q.abz);
        const float32x4_t inv = vdupq_n_f32(q.invAb2), r2 = vdupq_n_f32(q.r2), r = vdupq_n_f32(cap.radius);
        const float32x4_t fx = vdupq_n_f32(q.fx), fy = vdupq_n_f32(q.fy), fz = vdupq_n_f32(q.fz);
        const float32x4_t z = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f), eps = vdupq_n_f32(1e-12f);
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t dyn = vcgtq_f32(ld(p.invM + i), z);
            const float32x4_t x = ld(p.px + i), y = ld(p.py + i), zz = ld(p.pz + i);
            float32x4_t t = vmulq_f32(dot3(vsubq_f32(x, Ax), vsubq_f32(y, Ay), vsubq_f32(zz, Az), Bx, By, Bz), inv);
            t = vmaxq_f32(z, vminq_f32(one, t));
            const float32x4_t qx = madd(Ax, Bx, t), qy = madd(Ay, By, t), qz = madd(Az, Bz, t);
            const float32x4_t dx = vsubq_f32(x, qx), dy = vsubq_f32(y, qy), dz = vsubq_f32(zz, qz);
            const float32x4_t d2 = dot3(dx, dy, dz, dx, dy, dz);
            const uint32x4_t inside = vandq_u32(dyn, vcltq_f32(d2, r2));
            const uint32x4_t nd = vcgtq_f32(d2, eps);
            const float32x4_t sc = vdiv(r, vsqrt(vbslq_f32(nd, d2, one)));
            st(p.px + i, vbslq_f32(inside, vbslq_f32(nd, madd(qx, dx, sc), madd(qx, fx, r)), x));
            st(p.py + i, vbslq_f32(inside, vbslq_f32(nd, madd(qy, dy, sc), madd(qy, fy, r)), y));
            st(p.pz + i, vbslq_f32(inside, vbslq_f32(nd, madd(qz, dz, sc), madd(qz, fz, r)), zz));
        }
    }
#else
    (void)useNeon;
#endif
    clothCapsuleS(p, i, end, cap, q);
}

#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

bool rigidSoAFinite(const RigidBodySoA2D& b) {
    for (int i = 0; i < b.count; ++i) {
        if (!std::isfinite(b.x[i]) || !std::isfinite(b.y[i]) || !std::isfinite(b.th[i]) ||
            !std::isfinite(b.vx[i]) || !std::isfinite(b.vy[i]) || !std::isfinite(b.w[i])) return false;
    }
    return true;
}

bool clothSoAFinite(const ClothParticleSoA& p) {
    for (int i = 0; i < p.count; ++i) {
        if (!std::isfinite(p.px[i]) || !std::isfinite(p.py[i]) || !std::isfinite(p.pz[i]) ||
            !std::isfinite(p.vx[i]) || !std::isfinite(p.vy[i]) || !std::isfinite(p.vz[i])) return false;
    }
    return true;
}

} // namespace mphys
