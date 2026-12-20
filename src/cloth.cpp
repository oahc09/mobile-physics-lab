#include "mphys/cloth.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

double Capsule3D::signedDistance(const Vec3& p, Vec3* closestOnAxis, Vec3* outNormal) const {
    Vec3 ab = b - a;
    double abLenSq = ab.lenSq();
    double t = 0.0;
    if (abLenSq > 1e-12) {
        t = clampVal((p - a).dot(ab) / abLenSq, 0.0, 1.0);
    }
    Vec3 q = a + ab * t;
    Vec3 diff = p - q;
    double d = diff.len();
    if (closestOnAxis) *closestOnAxis = q;
    if (outNormal) {
        *outNormal = (d > 1e-12) ? (diff / d) : Vec3{0.0, 0.0, 1.0};
    }
    return d - radius;
}

ClothSim::ClothSim(const ClothConfig& cfg, const Capsule3D& capsule)
    : cfg_(cfg), capsule_(capsule) {
    const int n = cfg_.rows * cfg_.cols;
    pos_.resize(n);
    prevPos_.resize(n);
    vel_.assign(n, Vec3{0.0, 0.0, 0.0});
    invMass_.resize(n);

    const double width = (cfg_.cols - 1) * cfg_.spacing;
    for (int r = 0; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            int id = idx(r, c);
            double x = c * cfg_.spacing - 0.5 * width;
            // Start extended horizontally so gravity produces strong dynamic swing & tension
            double y = 1.6;
            double z = r * cfg_.spacing;
            pos_[id] = {x, y, z};
            prevPos_[id] = pos_[id];
            // Top row is pinned (infinite mass)
            invMass_[id] = (r == 0) ? 0.0 : (1.0 / cfg_.massPerVertex);
        }
    }

    auto addDist = [&](int i, int j, double compliance, std::vector<DistanceConstraint>& list) {
        double rest = (pos_[i] - pos_[j]).len();
        list.push_back({i, j, rest, compliance});
    };

    // Structural (horizontal + vertical) and shear (diagonal) distance constraints
    for (int r = 0; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            if (c + 1 < cfg_.cols) addDist(idx(r, c), idx(r, c + 1), cfg_.distCompliance, distCons_);
            if (r + 1 < cfg_.rows) addDist(idx(r, c), idx(r + 1, c), cfg_.distCompliance, distCons_);
            if (r + 1 < cfg_.rows && c + 1 < cfg_.cols) {
                addDist(idx(r, c), idx(r + 1, c + 1), cfg_.distCompliance, distCons_);
                addDist(idx(r, c + 1), idx(r + 1, c), cfg_.distCompliance, distCons_);
            }
        }
    }

    // Simplified bending constraints (skip-1 distance constraints)
    for (int r = 0; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            if (c + 2 < cfg_.cols) addDist(idx(r, c), idx(r, c + 2), cfg_.bendCompliance, bendCons_);
            if (r + 2 < cfg_.rows) addDist(idx(r, c), idx(r + 2, c), cfg_.bendCompliance, bendCons_);
        }
    }

    // Long-Range Attachments (LRA) from top pinned row to every dynamic particle
    for (int r = 1; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            int anchor = idx(0, c);
            int p = idx(r, c);
            double rest = (pos_[p] - pos_[anchor]).len();
            lraCons_.push_back({anchor, p, rest * cfg_.lraMaxStretchRatio});
        }
    }

    distLambda_.assign(distCons_.size(), 0.0);
    bendLambda_.assign(bendCons_.size(), 0.0);
}

void ClothSim::step(double dt) {
    const double h = dt / static_cast<double>(cfg_.substeps);
    const double invH2 = 1.0 / (h * h);
    const int n = static_cast<int>(pos_.size());

    auto solveDistList = [&](const std::vector<DistanceConstraint>& list,
                             std::vector<double>& lambdas) {
        for (size_t k = 0; k < list.size(); ++k) {
            const auto& con = list[k];
            double w1 = invMass_[con.i];
            double w2 = invMass_[con.j];
            double wSum = w1 + w2;
            if (wSum <= 0.0) continue;

            Vec3 d = pos_[con.i] - pos_[con.j];
            double len = d.len();
            if (len < 1e-12) continue;

            double C = len - con.restLen;
            double alphaTilde = con.compliance * invH2;
            double dLambda = (-C - alphaTilde * lambdas[k]) / (wSum + alphaTilde);
            lambdas[k] += dLambda;

            Vec3 corr = (d / len) * dLambda;
            if (w1 > 0.0) pos_[con.i] += corr * w1;
            if (w2 > 0.0) pos_[con.j] -= corr * w2;
        }
    };

    for (int s = 0; s < cfg_.substeps; ++s) {
        // 1. Predict positions (symplectic Euler prediction)
        for (int i = 0; i < n; ++i) {
            prevPos_[i] = pos_[i];
            if (invMass_[i] <= 0.0) continue;
            vel_[i].y += cfg_.gravity * h;
            vel_[i] = vel_[i] * cfg_.damping;
            pos_[i] += vel_[i] * h;
        }

        std::fill(distLambda_.begin(), distLambda_.end(), 0.0);
        std::fill(bendLambda_.begin(), bendLambda_.end(), 0.0);

        // 2. XPBD constraint projection iterations
        for (int it = 0; it < cfg_.iterations; ++it) {
            solveDistList(distCons_, distLambda_);
            solveDistList(bendCons_, bendLambda_);

            // 3. Long-Range Attachments (unilateral tether to pinned top row)
            if (cfg_.enableLRA) {
                for (const auto& lra : lraCons_) {
                    Vec3 diff = pos_[lra.particleIdx] - pos_[lra.anchorIdx];
                    double dist = diff.len();
                    if (dist > lra.maxDist && dist > 1e-12) {
                        pos_[lra.particleIdx] = pos_[lra.anchorIdx] + diff * (lra.maxDist / dist);
                    }
                }
            }

            // 4. Capsule proxy collision push-out
            if (cfg_.enableCapsule) {
                for (int i = 0; i < n; ++i) {
                    if (invMass_[i] <= 0.0) continue;
                    Vec3 q, normal;
                    double sd = capsule_.signedDistance(pos_[i], &q, &normal);
                    if (sd < 0.0) {
                        pos_[i] = q + normal * capsule_.radius;
                    }
                }
            }
        }

        // Final capsule projection pass guarantees zero penetration at end of substep
        if (cfg_.enableCapsule) {
            for (int i = 0; i < n; ++i) {
                if (invMass_[i] <= 0.0) continue;
                Vec3 q, normal;
                double sd = capsule_.signedDistance(pos_[i], &q, &normal);
                if (sd < 0.0) {
                    pos_[i] = q + normal * capsule_.radius;
                }
            }
        }

        // 5. Velocity update from XPBD position delta
        for (int i = 0; i < n; ++i) {
            if (invMass_[i] <= 0.0) {
                vel_[i] = {0.0, 0.0, 0.0};
            } else {
                vel_[i] = (pos_[i] - prevPos_[i]) / h;
            }
        }
    }
}

double ClothSim::maxStructuralStretch() const {
    double maxRatio = 0.0;
    for (int r = 0; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            if (r + 1 < cfg_.rows) {
                double len = (pos_[idx(r, c)] - pos_[idx(r + 1, c)]).len();
                double ratio = (len - cfg_.spacing) / cfg_.spacing;
                if (ratio > maxRatio) maxRatio = ratio;
            }
            if (c + 1 < cfg_.cols) {
                double len = (pos_[idx(r, c)] - pos_[idx(r, c + 1)]).len();
                double ratio = (len - cfg_.spacing) / cfg_.spacing;
                if (ratio > maxRatio) maxRatio = ratio;
            }
        }
    }
    return maxRatio;
}

double ClothSim::bottomDropStretchRatio() const {
    const double restHeight = (cfg_.rows - 1) * cfg_.spacing;
    double maxStretch = 0.0;
    for (int c = 0; c < cfg_.cols; ++c) {
        double dist = (pos_[idx(cfg_.rows - 1, c)] - pos_[idx(0, c)]).len();
        double ratio = (dist - restHeight) / restHeight;
        if (ratio > maxStretch) maxStretch = ratio;
    }
    return maxStretch;
}

double ClothSim::maxCapsulePenetration() const {
    double maxPen = 0.0;
    for (size_t i = 0; i < pos_.size(); ++i) {
        if (invMass_[i] <= 0.0) continue;
        double sd = capsule_.signedDistance(pos_[i]);
        if (sd < 0.0) {
            maxPen = std::max(maxPen, -sd);
        }
    }
    return maxPen;
}

} // namespace mphys
