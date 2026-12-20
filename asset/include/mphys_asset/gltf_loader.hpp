#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mphys_asset {

struct Vec3f {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct Vec2f {
    float u = 0.0f, v = 0.0f;
};

struct AssetTexture {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba; // width * height * 4
    std::string name;
};

struct AssetMesh {
    std::string name;
    std::vector<Vec3f> positions;
    std::vector<Vec3f> normals;
    std::vector<Vec2f> uvs;
    std::vector<uint32_t> indices;
    int baseColorTexIdx = -1; // index into AssetModel::textures, or -1
    float baseColorFactor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    bool doubleSided = false;
};

struct AssetModel {
    std::string sourcePath;
    std::vector<AssetMesh> meshes;
    std::vector<AssetTexture> textures;
};

// Load a glTF 2.0 (.glb or .gltf) model with embedded or external PNG/JPEG textures.
bool loadGltfModel(const std::string& path, AssetModel& outModel, std::string* errorMsg = nullptr);

} // namespace mphys_asset
