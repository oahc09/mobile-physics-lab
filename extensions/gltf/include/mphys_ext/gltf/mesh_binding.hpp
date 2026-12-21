#pragma once

#include "mphys/broadphase.hpp"
#include "mphys/math3d.hpp"
#include "mphys/softbody.hpp"
#include "mphys_ext/gltf/gltf_loader.hpp"

#include <vector>

namespace mphys_asset {

// Recompute smooth area-weighted unit vertex normals after dynamic physical deformation.
void recomputeSmoothNormals(const std::vector<Vec3f>& positions,
                            const std::vector<uint32_t>& indices,
                            std::vector<Vec3f>& normalsOut);

// Extract local-space AABB from asset mesh vertices.
mphys::AABB3D computeLocalAABB(const std::vector<Vec3f>& positions);

// Barycentric Tetrahedral Cage Embedding: binds high-res surface mesh to low-res TetMesh3D.
struct TetCageVertexWeight {
    int tetIndex = 0;
    double w[4] = {0.25, 0.25, 0.25, 0.25};
};

struct TetCageBinding {
    std::vector<TetCageVertexWeight> weights;
};

TetCageBinding bindSurfaceToTetCage(const std::vector<Vec3f>& restSurfacePos,
                                    const mphys::TetMesh3D& cage);

void deformSurfaceFromTetCage(const TetCageBinding& binding,
                              const mphys::TetMesh3D& cage,
                              const std::vector<mphys::Vec3>& currentTetPos,
                              std::vector<Vec3f>& outSurfacePos);

} // namespace mphys_asset
