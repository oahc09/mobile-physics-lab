#include "mphys_ext/gltf/mesh_binding.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mphys_asset {

void recomputeSmoothNormals(const std::vector<Vec3f>& positions,
                            const std::vector<uint32_t>& indices,
                            std::vector<Vec3f>& normalsOut) {
    normalsOut.assign(positions.size(), {0.0f, 0.0f, 0.0f});
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        uint32_t i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
        if (i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size()) continue;
        Vec3f e1{positions[i1].x - positions[i0].x, positions[i1].y - positions[i0].y, positions[i1].z - positions[i0].z};
        Vec3f e2{positions[i2].x - positions[i0].x, positions[i2].y - positions[i0].y, positions[i2].z - positions[i0].z};
        Vec3f c{
            e1.y * e2.z - e1.z * e2.y,
            e1.z * e2.x - e1.x * e2.z,
            e1.x * e2.y - e1.y * e2.x
        };
        for (uint32_t vi : {i0, i1, i2}) {
            normalsOut[vi].x += c.x;
            normalsOut[vi].y += c.y;
            normalsOut[vi].z += c.z;
        }
    }
    for (auto& n : normalsOut) {
        float l = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
        if (l > 1e-8f) { n.x /= l; n.y /= l; n.z /= l; }
        else { n = {0.0f, 1.0f, 0.0f}; }
    }
}

mphys::AABB3D computeLocalAABB(const std::vector<Vec3f>& positions) {
    mphys::AABB3D box;
    if (positions.empty()) return box;
    box.min = {positions[0].x, positions[0].y, positions[0].z};
    box.max = box.min;
    for (const auto& p : positions) {
        box.min.x = std::min(box.min.x, static_cast<double>(p.x));
        box.min.y = std::min(box.min.y, static_cast<double>(p.y));
        box.min.z = std::min(box.min.z, static_cast<double>(p.z));
        box.max.x = std::max(box.max.x, static_cast<double>(p.x));
        box.max.y = std::max(box.max.y, static_cast<double>(p.y));
        box.max.z = std::max(box.max.z, static_cast<double>(p.z));
    }
    return box;
}

TetCageBinding bindSurfaceToTetCage(const std::vector<Vec3f>& restSurfacePos,
                                    const mphys::TetMesh3D& cage) {
    TetCageBinding binding;
    binding.weights.resize(restSurfacePos.size());
    if (cage.tets.empty()) return binding;

    for (size_t vi = 0; vi < restSurfacePos.size(); ++vi) {
        mphys::Vec3 p{restSurfacePos[vi].x, restSurfacePos[vi].y, restSurfacePos[vi].z};
        int bestTet = 0;
        double bestPenalty = std::numeric_limits<double>::infinity();
        double bestW[4] = {0.25, 0.25, 0.25, 0.25};

        for (int ti = 0; ti < static_cast<int>(cage.tets.size()); ++ti) {
            const auto& t = cage.tets[ti];
            const mphys::Vec3& p0 = cage.restPos[t.v[0]];
            const mphys::Vec3& p1 = cage.restPos[t.v[1]];
            const mphys::Vec3& p2 = cage.restPos[t.v[2]];
            const mphys::Vec3& p3 = cage.restPos[t.v[3]];

            double vTotal = mphys::signedTetVolume(p0, p1, p2, p3);
            if (std::abs(vTotal) < 1e-14) continue;
            double invV = 1.0 / vTotal;

            double w0 = mphys::signedTetVolume(p,  p1, p2, p3) * invV;
            double w1 = mphys::signedTetVolume(p0, p,  p2, p3) * invV;
            double w2 = mphys::signedTetVolume(p0, p1, p,  p3) * invV;
            double w3 = 1.0 - w0 - w1 - w2;

            // Penalty = max negative excursion outside [0, 1] simplex (0 if strictly inside!)
            double pen = std::max({0.0, -w0, -w1, -w2, -w3});
            if (pen < bestPenalty) {
                bestPenalty = pen;
                bestTet = ti;
                bestW[0] = w0; bestW[1] = w1; bestW[2] = w2; bestW[3] = w3;
                if (pen <= 1e-9) break;
            }
        }

        binding.weights[vi].tetIndex = bestTet;
        for (int k = 0; k < 4; ++k) binding.weights[vi].w[k] = bestW[k];
    }

    return binding;
}

void deformSurfaceFromTetCage(const TetCageBinding& binding,
                              const mphys::TetMesh3D& cage,
                              const std::vector<mphys::Vec3>& currentTetPos,
                              std::vector<Vec3f>& outSurfacePos) {
    outSurfacePos.resize(binding.weights.size());
    for (size_t vi = 0; vi < binding.weights.size(); ++vi) {
        const auto& bw = binding.weights[vi];
        const auto& t = cage.tets[bw.tetIndex];
        mphys::Vec3 p = currentTetPos[t.v[0]] * bw.w[0] +
                        currentTetPos[t.v[1]] * bw.w[1] +
                        currentTetPos[t.v[2]] * bw.w[2] +
                        currentTetPos[t.v[3]] * bw.w[3];
        outSurfacePos[vi] = {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
    }
}

} // namespace mphys_asset
