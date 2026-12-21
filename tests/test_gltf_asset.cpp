#include "mphys/softbody.hpp"
#include "mphys/test_framework.hpp"
#include "mphys_ext/gltf/gltf_loader.hpp"
#include "mphys_ext/gltf/mesh_binding.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <filesystem>

#ifndef MPHYS_ASSETS_DIR
#define MPHYS_ASSETS_DIR "assets/models"
#endif

// Locate assets/models/ robustly: compiled source path first, then paths relative to the
// current working directory (repo root, build/, build/samples/, ...) and to the executable.
inline std::string resolveModelsDir(const char* argv0 = nullptr) {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    candidates.push_back(fs::path(MPHYS_ASSETS_DIR));
    const fs::path rel = fs::path("assets") / "models";
    candidates.push_back(rel);
    candidates.push_back(fs::path("..") / rel);
    candidates.push_back(fs::path("..") / ".." / rel);
    candidates.push_back(fs::path("..") / ".." / ".." / rel);
    if (argv0 && *argv0) {
        std::error_code ec;
        fs::path exeDir = fs::absolute(fs::path(argv0), ec).parent_path();
        if (!exeDir.empty()) {
            candidates.push_back(exeDir / rel);
            candidates.push_back(exeDir / ".." / rel);
        }
    }
    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::is_directory(c, ec)) return c.string();
    }
    return std::string(MPHYS_ASSETS_DIR);
}

int main() {
    mphys::TestSuite suite("gltf_asset");
    std::cout << "\n[Suite 10] glTF/GLB Asset Loading, Embedded PNG Textures & Tetrahedral Cage Binding\n";

    const std::string base = resolveModelsDir() + "/";
    const std::vector<std::string> files = {
        "mannequin_torso.glb",
        "fabric_cape.glb",
        "soft_cushion.glb",
        "wood_crate.glb",
        "stone_basin.glb"
    };

    for (const auto& fname : files) {
        mphys_asset::AssetModel model;
        std::string err;
        bool ok = mphys_asset::loadGltfModel(base + fname, model, &err);
        bool hasMesh = ok && !model.meshes.empty() && !model.meshes[0].positions.empty() &&
                       !model.meshes[0].indices.empty() && !model.meshes[0].uvs.empty();
        bool hasTex = ok && !model.textures.empty() &&
                      model.textures[0].width > 0 && model.textures[0].height > 0 &&
                      model.textures[0].rgba.size() == static_cast<size_t>(model.textures[0].width * model.textures[0].height * 4);
        suite.check("Load GLB " + fname + " with UV mesh & embedded PNG texture",
                    hasMesh && hasTex,
                    ok ? ("verts=" + std::to_string(model.meshes[0].positions.size()) +
                          ", tris=" + std::to_string(model.meshes[0].indices.size() / 3) +
                          ", tex=" + std::to_string(model.textures[0].width) + "x" +
                          std::to_string(model.textures[0].height))
                       : err);
    }

    // Smooth normal recomputation unit-length check
    mphys_asset::AssetModel cushion;
    std::string err;
    mphys_asset::loadGltfModel(base + "soft_cushion.glb", cushion, &err);
    std::vector<mphys_asset::Vec3f> nrms;
    mphys_asset::recomputeSmoothNormals(cushion.meshes[0].positions, cushion.meshes[0].indices, nrms);
    double maxNormErr = 0.0;
    for (const auto& n : nrms) {
        double l = std::sqrt(double(n.x)*n.x + double(n.y)*n.y + double(n.z)*n.z);
        maxNormErr = std::max(maxNormErr, std::abs(l - 1.0));
    }
    suite.check("recomputeSmoothNormals produces unit-length normals on cushion mesh",
                nrms.size() == cushion.meshes[0].positions.size() && maxNormErr < 1e-5,
                "maxNormErr=" + mphys::fmtDouble(maxNormErr, 7));

    // Barycentric Tet Cage Binding & Exact Rest-Pose Reconstruction + Rigid Translation Check
    mphys::AABB3D box = mphys_asset::computeLocalAABB(cushion.meshes[0].positions);
    double cageSize = std::max({box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z}) * 1.15;
    mphys::Vec3 cageOrigin{0.5 * (box.min.x + box.max.x), box.min.y - 0.05, 0.5 * (box.min.z + box.max.z)};
    mphys::TetMesh3D cage = mphys::makeTetCubeMesh(2, 2, 2, cageSize, cageOrigin, 2.0);

    auto binding = mphys_asset::bindSurfaceToTetCage(cushion.meshes[0].positions, cage);
    std::vector<mphys_asset::Vec3f> recon;
    mphys_asset::deformSurfaceFromTetCage(binding, cage, cage.restPos, recon);

    double maxReconErr = 0.0;
    for (size_t i = 0; i < recon.size(); ++i) {
        double dx = recon[i].x - cushion.meshes[0].positions[i].x;
        double dy = recon[i].y - cushion.meshes[0].positions[i].y;
        double dz = recon[i].z - cushion.meshes[0].positions[i].z;
        maxReconErr = std::max(maxReconErr, std::sqrt(dx*dx + dy*dy + dz*dz));
    }

    // Deform cage by uniform scale (1.2x in X, 0.8x in Y) and verify surface follows accurately
    std::vector<mphys::Vec3> scaledTet = cage.restPos;
    for (auto& p : scaledTet) { p.x *= 1.2; p.y *= 0.8; }
    std::vector<mphys_asset::Vec3f> deformed;
    mphys_asset::deformSurfaceFromTetCage(binding, cage, scaledTet, deformed);
    double maxDefErr = 0.0;
    for (size_t i = 0; i < deformed.size(); ++i) {
        double ex = cushion.meshes[0].positions[i].x * 1.2 - deformed[i].x;
        double ey = cushion.meshes[0].positions[i].y * 0.8 - deformed[i].y;
        double ez = cushion.meshes[0].positions[i].z - deformed[i].z;
        maxDefErr = std::max(maxDefErr, std::sqrt(ex*ex + ey*ey + ez*ez));
    }

    suite.check("Tetrahedral cage barycentric binding reconstructs rest & affine-deformed surface",
                maxReconErr < 1e-5 && maxDefErr < 1e-5,
                "restErr=" + mphys::fmtDouble(maxReconErr, 7) + ", deformErr=" + mphys::fmtDouble(maxDefErr, 7));

    std::cout << "Summary: " << suite.passedCount() << " / " << suite.totalCount() << " passed\n";
    return suite.allPassed() ? 0 : 1;
}
