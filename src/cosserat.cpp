#include "mphys/cosserat.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

namespace {

Quat quatFromTo(const Vec3& from, const Vec3& to) {
    Vec3 f = from.normalized();
    Vec3 t = to.normalized();
    double d = clampVal(f.dot(t), -1.0, 1.0);
    if (d > 1.0 - 1e-9) return Quat::identity();
    if (d < -1.0 + 1e-9) {
        Vec3 ax = (std::abs(f.x) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        return Quat::fromAxisAngle(cross3(f, ax), kPi);
    }
    Vec3 axis = cross3(f, t);
    double angle = std::acos(d);
    return Quat::fromAxisAngle(axis, angle);
}

// Compute Darboux vector Omega = (2/l) * Im(q0^* * q1)
Vec3 computeDarboux(const Quat& q0, const Quat& q1, double segLen) {
    Quat rel = q0.conjugate() * q1;
    double scale = 2.0 / std::max(segLen, 1e-9);
    return {rel.x * scale, rel.y * scale, rel.z * scale};
}

} // namespace

CosseratRodSim::CosseratRodSim(const CosseratConfig& cfg,
                               const Vec3& rootPos,
                               const Vec3& initialDir)
    : cfg_(cfg) {
    const int nSeg = std::max(1, cfg_.numSegments);
    const int nNode = nSeg + 1;
    Vec3 dir = initialDir.normalized();
    if (dir.lenSq() < 1e-12) dir = {1.0, 0.0, 0.0};

    pos_.resize(static_cast<size_t>(nNode));
    vel_.assign(static_cast<size_t>(nNode), Vec3{0.0, 0.0, 0.0});
    invMass_.assign(static_cast<size_t>(nNode), 1.0 / std::max(cfg_.massPerNode, 1e-6));

    for (int i = 0; i < nNode; ++i) {
        pos_[i] = rootPos + dir * (cfg_.segmentLength * i);
    }
    if (cfg_.pinRoot) invMass_[0] = 0.0;

    // Align local +Z (e3) with initialDir
    rootQ0_ = quatFromTo({0.0, 0.0, 1.0}, dir).normalized();
    q_.assign(static_cast<size_t>(nSeg), rootQ0_);
    omega_.assign(static_cast<size_t>(nSeg), Vec3{0.0, 0.0, 0.0});
    invI_.assign(static_cast<size_t>(nSeg), 1.0 / std::max(cfg_.inertiaPerSeg, 1e-7));
    if (cfg_.pinRootOrientation) invI_[0] = 0.0;

    restDarboux_.assign(static_cast<size_t>(std::max(0, nSeg - 1)), Vec3{0.0, 0.0, 0.0});
}

void CosseratRodSim::setTipTwistPin(bool enable, double twistAngleRad) {
    pinTipTwist_ = enable;
    if (enable && !q_.empty()) {
        // Twist around local +Z (tangent axis)
        Quat localTwist = Quat::fromAxisAngle({0.0, 0.0, 1.0}, twistAngleRad);
        tipTargetQ_ = (rootQ0_ * localTwist).normalized();
        q_.back() = tipTargetQ_;
        invI_.back() = 0.0;
    } else if (!q_.empty()) {
        invI_.back() = 1.0 / std::max(cfg_.inertiaPerSeg, 1e-7);
    }
}

void CosseratRodSim::setRestDarboux(const Vec3& omega0) {
    for (auto& rd : restDarboux_) rd = omega0;
}

void CosseratRodSim::step(double dt, int substeps, int iterations) {
    const int nSeg = static_cast<int>(q_.size());
    const int nNode = static_cast<int>(pos_.size());
    const double h = dt / static_cast<double>(std::max(1, substeps));
    const double l = cfg_.segmentLength;
    const double alphaS = cfg_.stretchCompliance / (h * h);
    const double alphaB = cfg_.bendCompliance / (h * h);
    const double alphaT = cfg_.twistCompliance / (h * h);

    std::vector<Vec3> prevPos(static_cast<size_t>(nNode));
    std::vector<Quat> prevQ(static_cast<size_t>(nSeg));

    for (int sub = 0; sub < substeps; ++sub) {
        // 1. Predict positions & orientations
        for (int i = 0; i < nNode; ++i) {
            prevPos[i] = pos_[i];
            if (invMass_[i] > 0.0) {
                vel_[i].y += cfg_.gravityY * h;
                pos_[i] += vel_[i] * h;
            }
        }
        for (int j = 0; j < nSeg; ++j) {
            prevQ[j] = q_[j];
            if (invI_[j] > 0.0) {
                q_[j] = q_[j].integrateOmega(omega_[j], h);
            }
        }

        // 2. XPBD Constraint Projection (Stretch-Shear + Bend-Twist)
        for (int it = 0; it < iterations; ++it) {
            // (a) Stretch-Shear constraint: C = (p_{j+1} - p_j) / l - d3(q_j) = 0
            for (int j = 0; j < nSeg; ++j) {
                double w0 = invMass_[j];
                double w1 = invMass_[j + 1];
                double wq = invI_[j];
                double denom = (w0 + w1) / (l * l) + 4.0 * wq + alphaS;
                if (denom < 1e-14) continue;

                Vec3 d3 = q_[j].rotate({0.0, 0.0, 1.0});
                Vec3 C = (pos_[j + 1] - pos_[j]) * (1.0 / l) - d3;
                Vec3 dLam = C * (-1.0 / denom);

                pos_[j]     -= dLam * (w0 / l);
                pos_[j + 1] += dLam * (w1 / l);

                // Quaternion correction for d3 alignment: dq = 0.5 * (0, cross(d3, -2*wq*dLam)) * q
                if (wq > 0.0) {
                    Vec3 rotCorr = cross3(d3, dLam) * (-2.0 * wq);
                    Quat dq{0.0, 0.5 * rotCorr.x, 0.5 * rotCorr.y, 0.5 * rotCorr.z};
                    Quat prod = dq * q_[j];
                    q_[j] = Quat{q_[j].w + prod.w, q_[j].x + prod.x, q_[j].y + prod.y, q_[j].z + prod.z}.normalized();
                }
            }

            // (b) Bend-Twist constraint between adjacent segments (q_k, q_{k+1})
            for (int k = 0; k < nSeg - 1; ++k) {
                double w0 = invI_[k];
                double w1 = invI_[k + 1];
                if (w0 + w1 <= 0.0) continue;

                // Ensure shortest-path sign (q0 . q1 >= 0)
                Quat q1Aligned = q_[k + 1];
                double dotQ = q_[k].w * q1Aligned.w + q_[k].x * q1Aligned.x +
                              q_[k].y * q1Aligned.y + q_[k].z * q1Aligned.z;
                if (dotQ < 0.0) {
                    q1Aligned = {-q1Aligned.w, -q1Aligned.x, -q1Aligned.y, -q1Aligned.z};
                }

                Vec3 omegaCur = computeDarboux(q_[k], q1Aligned, l);
                Vec3 err = omegaCur - restDarboux_[k];

                // Weighted compliance: bend (x, y) vs twist (z)
                double sInv = 4.0 / (l * l);
                Vec3 dLam{
                    -err.x / ((w0 + w1) * sInv + alphaB),
                    -err.y / ((w0 + w1) * sInv + alphaB),
                    -err.z / ((w0 + w1) * sInv + alphaT)
                };

                // Apply local-frame angular corrections to q_k and q_{k+1}
                double factor = 1.0 / l;
                if (w0 > 0.0) {
                    Vec3 dTheta0 = dLam * (-2.0 * w0 * factor);
                    Quat dq{0.0, 0.5 * dTheta0.x, 0.5 * dTheta0.y, 0.5 * dTheta0.z};
                    Quat prod = q_[k] * dq;
                    q_[k] = Quat{q_[k].w + prod.w, q_[k].x + prod.x, q_[k].y + prod.y, q_[k].z + prod.z}.normalized();
                }
                if (w1 > 0.0) {
                    Vec3 dTheta1 = dLam * (2.0 * w1 * factor);
                    Quat dq{0.0, 0.5 * dTheta1.x, 0.5 * dTheta1.y, 0.5 * dTheta1.z};
                    Quat prod = q1Aligned * dq;
                    q_[k + 1] = Quat{q1Aligned.w + prod.w, q1Aligned.x + prod.x,
                                     q1Aligned.y + prod.y, q1Aligned.z + prod.z}.normalized();
                }
            }

            if (pinTipTwist_ && !q_.empty()) {
                q_.back() = tipTargetQ_;
            }
        }

        // 3. Update linear & angular velocities
        for (int i = 0; i < nNode; ++i) {
            if (invMass_[i] > 0.0) {
                vel_[i] = (pos_[i] - prevPos[i]) * (cfg_.damping / h);
            }
        }
        for (int j = 0; j < nSeg; ++j) {
            if (invI_[j] > 0.0) {
                Quat dq = q_[j] * prevQ[j].conjugate();
                if (dq.w < 0.0) { dq.w = -dq.w; dq.x = -dq.x; dq.y = -dq.y; dq.z = -dq.z; }
                omega_[j] = Vec3{dq.x, dq.y, dq.z} * (2.0 * cfg_.damping / h);
            }
        }
    }
}

double CosseratRodSim::maxQuatNormError() const {
    double err = 0.0;
    for (const auto& qi : q_) {
        err = std::max(err, std::abs(qi.norm() - 1.0));
    }
    return err;
}

double CosseratRodSim::segmentTwistRad(int segIdx) const {
    if (segIdx < 0 || segIdx >= static_cast<int>(q_.size())) return 0.0;
    // Decompose relative rotation q_rel = rootQ0^* * q[seg] into swing-twist around local +Z
    Quat rel = rootQ0_.conjugate() * q_[segIdx];
    return 2.0 * std::atan2(rel.z, rel.w);
}

} // namespace mphys
