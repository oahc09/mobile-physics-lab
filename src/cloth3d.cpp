#include "mphys/cloth3d.hpp"
#include "mphys/math.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

Cloth3DSim::Cloth3DSim(const Cloth3DConfig& cfg, const Capsule3Df& capsule)
    : cfg_(cfg), capsule_(capsule) {
    const int n = cfg_.rows * cfg_.cols;
    p_.resize(n);
    const int dummyIdx = p_.paddedCount - 1; // Always static (invM == 0)

    const float width = static_cast<float>(cfg_.cols - 1) * cfg_.spacing;
    for (int r = 0; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            int id = idx(r, c);
            p_.px[id] = static_cast<float>(c) * cfg_.spacing - 0.5f * width;
            // Start extended horizontally so gravity + lateral wind create strong 3D drape & tension
            p_.py[id] = 1.6f;
            p_.pz[id] = static_cast<float>(r) * cfg_.spacing;
            p_.prevX[id] = p_.px[id];
            p_.prevY[id] = p_.py[id];
            p_.prevZ[id] = p_.pz[id];
            p_.invM[id] = (r == 0) ? 0.0f : (1.0f / cfg_.massPerVertex);
        }
    }

    auto distBetween = [&](int a, int b) -> float {
        float dx = p_.px[a] - p_.px[b];
        float dy = p_.py[a] - p_.py[b];
        float dz = p_.pz[a] - p_.pz[b];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    // Graph-colored independent batches (12 batches total):
    // 0-1: Horizontal structural (even/odd c)
    // 2-3: Vertical structural (even/odd r)
    // 4-5: Shear diag1 (even/odd r)
    // 6-7: Shear diag2 (even/odd r)
    // 8-9: Horizontal bend skip-2 ((c/2)%2 == 0/1)
    // 10-11: Vertical bend skip-2 ((r/2)%2 == 0/1)
    batches_.resize(12);

    for (int r = 0; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            if (c + 1 < cfg_.cols) {
                int a = idx(r, c), b = idx(r, c + 1);
                batches_[c % 2].add(a, b, distBetween(a, b), cfg_.distCompliance);
            }
            if (r + 1 < cfg_.rows) {
                int a = idx(r, c), b = idx(r + 1, c);
                batches_[2 + (r % 2)].add(a, b, distBetween(a, b), cfg_.distCompliance);
            }
            if (r + 1 < cfg_.rows && c + 1 < cfg_.cols) {
                int a = idx(r, c), b = idx(r + 1, c + 1);
                batches_[4 + (r % 2)].add(a, b, distBetween(a, b), cfg_.distCompliance);
                int a2 = idx(r, c + 1), b2 = idx(r + 1, c);
                batches_[6 + (r % 2)].add(a2, b2, distBetween(a2, b2), cfg_.distCompliance);
            }
            if (c + 2 < cfg_.cols) {
                int a = idx(r, c), b = idx(r, c + 2);
                batches_[8 + ((c / 2) % 2)].add(a, b, distBetween(a, b), cfg_.bendCompliance);
            }
            if (r + 2 < cfg_.rows) {
                int a = idx(r, c), b = idx(r + 2, c);
                batches_[10 + ((r / 2) % 2)].add(a, b, distBetween(a, b), cfg_.bendCompliance);
            }
        }
    }

    for (auto& batch : batches_) {
        batch.finalizePadding(dummyIdx);
    }

    // Long-Range Attachments (LRA) from top pinned row
    for (int r = 1; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            int anchor = idx(0, c);
            int pIdx = idx(r, c);
            float rest = distBetween(anchor, pIdx);
            lra_.push_back({anchor, pIdx, rest * cfg_.lraMaxStretchRatio});
        }
    }
}

void Cloth3DSim::step(float dt) {
    const float h = dt / static_cast<float>(cfg_.substeps);
    const float invH2 = 1.0f / (h * h);

    for (int s = 0; s < cfg_.substeps; ++s) {
        predictPositions(p_, cfg_.windX, cfg_.gravityY, cfg_.windZ, cfg_.damping, h, cfg_.useNeon);

        for (auto& b : batches_) b.resetLambdas();

        for (int it = 0; it < cfg_.iterations; ++it) {
            for (auto& b : batches_) {
                solveDistanceBatch(p_, b, invH2, cfg_.useNeon);
            }
            if (cfg_.enableLRA) {
                for (const auto& lra : lra_) {
                    float dx = p_.px[lra.particleIdx] - p_.px[lra.anchorIdx];
                    float dy = p_.py[lra.particleIdx] - p_.py[lra.anchorIdx];
                    float dz = p_.pz[lra.particleIdx] - p_.pz[lra.anchorIdx];
                    float dSq = dx * dx + dy * dy + dz * dz;
                    if (dSq > lra.maxDist * lra.maxDist && dSq > 1e-12f) {
                        float scale = lra.maxDist / std::sqrt(dSq);
                        p_.px[lra.particleIdx] = p_.px[lra.anchorIdx] + dx * scale;
                        p_.py[lra.particleIdx] = p_.py[lra.anchorIdx] + dy * scale;
                        p_.pz[lra.particleIdx] = p_.pz[lra.anchorIdx] + dz * scale;
                    }
                }
            }
            if (cfg_.enableCapsule) {
                solveCapsulePushout(p_, capsule_, cfg_.useNeon);
            }
        }

        // Final capsule projection guarantees zero penetration
        if (cfg_.enableCapsule) {
            solveCapsulePushout(p_, capsule_, cfg_.useNeon);
        }

        updateVelocities(p_, h, cfg_.useNeon);
    }
}

double Cloth3DSim::maxEdgeStretch() const {
    double maxR = 0.0;
    for (int r = 0; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            if (r + 1 < cfg_.rows) {
                int a = idx(r, c), b = idx(r + 1, c);
                double len = std::sqrt(
                    double(p_.px[a] - p_.px[b]) * (p_.px[a] - p_.px[b]) +
                    double(p_.py[a] - p_.py[b]) * (p_.py[a] - p_.py[b]) +
                    double(p_.pz[a] - p_.pz[b]) * (p_.pz[a] - p_.pz[b]));
                maxR = std::max(maxR, (len - cfg_.spacing) / cfg_.spacing);
            }
            if (c + 1 < cfg_.cols) {
                int a = idx(r, c), b = idx(r, c + 1);
                double len = std::sqrt(
                    double(p_.px[a] - p_.px[b]) * (p_.px[a] - p_.px[b]) +
                    double(p_.py[a] - p_.py[b]) * (p_.py[a] - p_.py[b]) +
                    double(p_.pz[a] - p_.pz[b]) * (p_.pz[a] - p_.pz[b]));
                maxR = std::max(maxR, (len - cfg_.spacing) / cfg_.spacing);
            }
        }
    }
    return maxR;
}

double Cloth3DSim::maxDropStretch() const {
    const double restH = static_cast<double>(cfg_.rows - 1) * cfg_.spacing;
    double maxR = 0.0;
    for (int c = 0; c < cfg_.cols; ++c) {
        int a = idx(0, c), b = idx(cfg_.rows - 1, c);
        double dist = std::sqrt(
            double(p_.px[a] - p_.px[b]) * (p_.px[a] - p_.px[b]) +
            double(p_.py[a] - p_.py[b]) * (p_.py[a] - p_.py[b]) +
            double(p_.pz[a] - p_.pz[b]) * (p_.pz[a] - p_.pz[b]));
        maxR = std::max(maxR, (dist - restH) / restH);
    }
    return maxR;
}

double Cloth3DSim::maxCapsulePenetration() const {
    const double abx = capsule_.bx - capsule_.ax;
    const double aby = capsule_.by - capsule_.ay;
    const double abz = capsule_.bz - capsule_.az;
    const double abLenSq = abx * abx + aby * aby + abz * abz;
    double maxPen = 0.0;
    for (int i = 0; i < p_.count; ++i) {
        if (p_.invM[i] <= 0.0f) continue;
        double apx = p_.px[i] - capsule_.ax;
        double apy = p_.py[i] - capsule_.ay;
        double apz = p_.pz[i] - capsule_.az;
        double t = (abLenSq > 1e-12) ? clampVal((apx * abx + apy * aby + apz * abz) / abLenSq, 0.0, 1.0) : 0.0;
        double qx = capsule_.ax + abx * t;
        double qy = capsule_.ay + aby * t;
        double qz = capsule_.az + abz * t;
        double d = std::sqrt((p_.px[i] - qx) * (p_.px[i] - qx) +
                             (p_.py[i] - qy) * (p_.py[i] - qy) +
                             (p_.pz[i] - qz) * (p_.pz[i] - qz));
        if (d < capsule_.radius) {
            maxPen = std::max(maxPen, static_cast<double>(capsule_.radius) - d);
        }
    }
    return maxPen;
}

} // namespace mphys
