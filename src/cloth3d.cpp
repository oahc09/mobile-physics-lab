#include "mphys/cloth3d.hpp"
#include "mphys/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
void buildGridTriangles(int rows, int cols, std::vector<int>& tris) {
    tris.clear();
    for (int r = 0; r + 1 < rows; ++r) {
        for (int c = 0; c + 1 < cols; ++c) {
            const int a = r * cols + c, b = a + 1, d = a + cols, e = d + 1;
            tris.push_back(a); tris.push_back(d); tris.push_back(b);
            tris.push_back(b); tris.push_back(d); tris.push_back(e);
        }
    }
}
} // namespace

namespace mphys {

Cloth3DSim::Cloth3DSim(const Cloth3DConfig& cfg, const Capsule3Df& capsule)
    : cfg_(cfg), capsule_(capsule) {
    const int n = cfg_.rows * cfg_.cols;
    p_.resize(n);
    const int dummyIdx = p_.paddedCount - 1; // Always static (invM == 0)

    const float width = static_cast<float>(cfg_.cols - 1) * cfg_.spacing;
    const int halfR = cfg_.rows / 2;
    for (int r = 0; r < cfg_.rows; ++r) {
        for (int c = 0; c < cfg_.cols; ++c) {
            int id = idx(r, c);
            p_.px[id] = static_cast<float>(c) * cfg_.spacing - 0.5f * width;
            if (cfg_.startFolded) {
                if (r < halfR) {
                    p_.py[id] = cfg_.floorY + 0.05f;
                    p_.pz[id] = static_cast<float>(r) * cfg_.spacing;
                } else {
                    int rMir = (cfg_.rows - 1) - r;
                    p_.py[id] = cfg_.floorY + 0.05f + std::max(cfg_.selfThickness * 1.4f, 0.09f);
                    p_.pz[id] = static_cast<float>(rMir) * cfg_.spacing;
                }
            } else {
                p_.py[id] = 1.6f;
                p_.pz[id] = static_cast<float>(r) * cfg_.spacing;
            }
            p_.prevX[id] = p_.px[id];
            p_.prevY[id] = p_.py[id];
            p_.prevZ[id] = p_.pz[id];
            bool pinned = cfg_.pinTopRow && (r == 0);
            p_.invM[id] = pinned ? 0.0f : (1.0f / cfg_.massPerVertex);
        }
    }

    auto distBetween = [&](int a, int b) -> float {
        float dx = p_.px[a] - p_.px[b];
        float dy = p_.py[a] - p_.py[b];
        float dz = p_.pz[a] - p_.pz[b];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    baseInvM_.assign(static_cast<size_t>(n), 1.0f / cfg_.massPerVertex);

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

    if (cfg_.pinTopRow) {
        for (int r = 1; r < cfg_.rows; ++r) {
            for (int c = 0; c < cfg_.cols; ++c) {
                int anchor = idx(0, c);
                int pIdx = idx(r, c);
                float rest = distBetween(anchor, pIdx);
                lra_.push_back({anchor, pIdx, rest * cfg_.lraMaxStretchRatio});
            }
        }
    }
}

void Cloth3DSim::solveSelfCollision(float h) {
    const float thick = std::max(cfg_.selfThickness, 1e-4f);
    const float thickSq = thick * thick;
    const float invCell = 1.0f / thick;
    const int tableSize = 2048;

    std::vector<std::vector<int>> buckets(static_cast<size_t>(tableSize));
    auto hashCell = [&](int ix, int iy, int iz) -> size_t {
        uint32_t hv = (static_cast<uint32_t>(ix) * 73856093u) ^
                      (static_cast<uint32_t>(iy) * 19349663u) ^
                      (static_cast<uint32_t>(iz) * 83492791u);
        return static_cast<size_t>(hv % static_cast<uint32_t>(tableSize));
    };

    for (int i = 0; i < p_.count; ++i) {
        int ix = static_cast<int>(std::floor(p_.px[i] * invCell));
        int iy = static_cast<int>(std::floor(p_.py[i] * invCell));
        int iz = static_cast<int>(std::floor(p_.pz[i] * invCell));
        buckets[hashCell(ix, iy, iz)].push_back(i);
    }

    const float maxDisp = cfg_.maxSelfCorrVel * std::max(h, 1e-4f);

    for (int i = 0; i < p_.count; ++i) {
        int r1 = i / cfg_.cols;
        int c1 = i % cfg_.cols;
        int cx = static_cast<int>(std::floor(p_.px[i] * invCell));
        int cy = static_cast<int>(std::floor(p_.py[i] * invCell));
        int cz = static_cast<int>(std::floor(p_.pz[i] * invCell));

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const auto& cell = buckets[hashCell(cx + dx, cy + dy, cz + dz)];
                    for (int j : cell) {
                        if (j <= i) continue;
                        int r2 = j / cfg_.cols;
                        int c2 = j % cfg_.cols;
                        if (std::abs(r1 - r2) <= 1 && std::abs(c1 - c2) <= 1) continue;

                        float rx = p_.px[j] - p_.px[i];
                        float ry = p_.py[j] - p_.py[i];
                        float rz = p_.pz[j] - p_.pz[i];
                        float dSq = rx * rx + ry * ry + rz * rz;
                        if (dSq >= thickSq) continue;

                        float wSum = p_.invM[i] + p_.invM[j];
                        if (wSum <= 0.0f) continue;

                        float d = std::sqrt(std::max(dSq, 1e-12f));
                        float nx = (d > 1e-6f) ? (rx / d) : 0.0f;
                        float ny = (d > 1e-6f) ? (ry / d) : 1.0f;
                        float nz = (d > 1e-6f) ? (rz / d) : 0.0f;

                        float corr = std::min(thick - d, maxDisp);
                        float wi = p_.invM[i] / wSum;
                        float wj = p_.invM[j] / wSum;

                        p_.px[i] -= nx * (corr * wi);
                        p_.py[i] -= ny * (corr * wi);
                        p_.pz[i] -= nz * (corr * wi);
                        p_.px[j] += nx * (corr * wj);
                        p_.py[j] += ny * (corr * wj);
                        p_.pz[j] += nz * (corr * wj);
                    }
                }
            }
        }
    }
}

void Cloth3DSim::buildUntangler() {
    buildGridTriangles(cfg_.rows, cfg_.cols, untangleTris_);
    untangler_.build(p_.count, untangleTris_.data(), static_cast<int>(untangleTris_.size()),
                     p_.px.data(), p_.py.data(), p_.pz.data());
    untangler_.setParams(untangleParams_);
}

void Cloth3DSim::enableSelfIntersectionUntangle(const ClothUntangleParams& params) {
    untangleParams_ = params;
    if (!untangler_.built()) buildUntangler();
    untangler_.setParams(untangleParams_);
    untangleOn_ = true;
}

int Cloth3DSim::countSelfPiercings() {
    if (!untangler_.built()) buildUntangler();
    return untangler_.countPiercings(p_.px.data(), p_.py.data(), p_.pz.data());
}

void Cloth3DSim::applyUntangle() {
    if (!untangleOn_) return;
    if (!untangler_.built()) buildUntangler();
    untangler_.resolve(p_.px.data(), p_.py.data(), p_.pz.data(), p_.invM.data(),
                       p_.prevX.data(), p_.prevY.data(), p_.prevZ.data());
}

void Cloth3DSim::step(float dt) {
    if (extended_) {
        stepExtended(dt);
        applyUntangle();
        return;
    }
    const float h = dt / static_cast<float>(cfg_.substeps);
    const float invH2 = 1.0f / (h * h);
    if (bandedOn_) prepareBanded(h);

    for (int s = 0; s < cfg_.substeps; ++s) {
        predictPositions(p_, cfg_.windX, cfg_.gravityY, cfg_.windZ, cfg_.damping, h, cfg_.useNeon);

        if (!bandedOn_) for (auto& b : batches_) b.resetLambdas();

        for (int it = 0; it < cfg_.iterations; ++it) {
            if (bandedOn_) {
                solveBanded(it);
            } else {
                for (auto& b : batches_) {
                    solveDistanceBatch(p_, b, invH2, cfg_.useNeon);
                }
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
            if (cfg_.enableSelfCollision) {
                solveSelfCollision(h);
            }
            if (cfg_.enableFloor) {
                for (int i = 0; i < p_.count; ++i) {
                    if (p_.invM[i] > 0.0f && p_.py[i] < cfg_.floorY) {
                        p_.py[i] = cfg_.floorY;
                    }
                }
            }
            if (cfg_.enableCapsule) {
                solveCapsulePushout(p_, capsule_, cfg_.useNeon);
            }
        }

        if (cfg_.enableSelfCollision) {
            solveSelfCollision(h);
        }
        if (cfg_.enableFloor) {
            for (int i = 0; i < p_.count; ++i) {
                if (p_.invM[i] > 0.0f && p_.py[i] < cfg_.floorY) {
                    p_.py[i] = cfg_.floorY;
                }
            }
        }
        if (cfg_.enableCapsule) {
            solveCapsulePushout(p_, capsule_, cfg_.useNeon);
        }

        updateVelocities(p_, h, cfg_.useNeon);
    }
    applyUntangle();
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

double Cloth3DSim::minNonAdjacentDistance() const {
    double minD = 1e9;
    for (int i = 0; i < p_.count; ++i) {
        int r1 = i / cfg_.cols;
        int c1 = i % cfg_.cols;
        for (int j = i + 1; j < p_.count; ++j) {
            int r2 = j / cfg_.cols;
            int c2 = j % cfg_.cols;
            if (std::abs(r1 - r2) <= 1 && std::abs(c1 - c2) <= 1) continue;
            double dx = p_.px[i] - p_.px[j];
            double dy = p_.py[i] - p_.py[j];
            double dz = p_.pz[i] - p_.pz[j];
            double d = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (d < minD) minD = d;
        }
    }
    return minD;
}

} // namespace mphys
