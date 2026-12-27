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

} // namespace mphys
