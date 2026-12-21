#define CGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_PSD
#define STBI_NO_TGA
#define STBI_NO_GIF
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PNM

#include "cgltf.h"
#include "stb_image.h"

#include "mphys_ext/gltf/gltf_loader.hpp"

#include <cmath>
#include <cstring>
#include <unordered_map>

namespace mphys_asset {

namespace {

std::string parentDir(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? "" : path.substr(0, pos + 1);
}

Vec3f transformPoint(const cgltf_float m[16], const Vec3f& p) {
    return {
        m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12],
        m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13],
        m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]
    };
}

Vec3f transformNormal(const cgltf_float m[16], const Vec3f& n) {
    Vec3f r{
        m[0] * n.x + m[4] * n.y + m[8]  * n.z,
        m[1] * n.x + m[5] * n.y + m[9]  * n.z,
        m[2] * n.x + m[6] * n.y + m[10] * n.z
    };
    float len = std::sqrt(r.x * r.x + r.y * r.y + r.z * r.z);
    if (len > 1e-8f) { r.x /= len; r.y /= len; r.z /= len; }
    else { r = {0.0f, 1.0f, 0.0f}; }
    return r;
}

void computeFallbackNormals(const std::vector<Vec3f>& pos,
                            const std::vector<uint32_t>& idx,
                            std::vector<Vec3f>& outNormals) {
    outNormals.assign(pos.size(), {0.0f, 0.0f, 0.0f});
    for (size_t i = 0; i + 2 < idx.size(); i += 3) {
        uint32_t i0 = idx[i], i1 = idx[i + 1], i2 = idx[i + 2];
        if (i0 >= pos.size() || i1 >= pos.size() || i2 >= pos.size()) continue;
        Vec3f e1{pos[i1].x - pos[i0].x, pos[i1].y - pos[i0].y, pos[i1].z - pos[i0].z};
        Vec3f e2{pos[i2].x - pos[i0].x, pos[i2].y - pos[i0].y, pos[i2].z - pos[i0].z};
        Vec3f c{
            e1.y * e2.z - e1.z * e2.y,
            e1.z * e2.x - e1.x * e2.z,
            e1.x * e2.y - e1.y * e2.x
        };
        for (uint32_t vi : {i0, i1, i2}) {
            outNormals[vi].x += c.x;
            outNormals[vi].y += c.y;
            outNormals[vi].z += c.z;
        }
    }
    for (auto& n : outNormals) {
        float l = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
        if (l > 1e-8f) { n.x /= l; n.y /= l; n.z /= l; }
        else { n = {0.0f, 1.0f, 0.0f}; }
    }
}

int decodeGltfImage(const cgltf_image* img, const std::string& baseDir,
                    AssetModel& model,
                    std::unordered_map<const cgltf_image*, int>& cache) {
    if (!img) return -1;
    auto it = cache.find(img);
    if (it != cache.end()) return it->second;

    int w = 0, h = 0, comp = 0;
    unsigned char* pixels = nullptr;

    if (img->buffer_view && img->buffer_view->buffer && img->buffer_view->buffer->data) {
        const unsigned char* bytes = static_cast<const unsigned char*>(img->buffer_view->buffer->data) +
                                     img->buffer_view->offset;
        pixels = stbi_load_from_memory(bytes, static_cast<int>(img->buffer_view->size), &w, &h, &comp, 4);
    } else if (img->uri) {
        std::string fullPath = baseDir + img->uri;
        pixels = stbi_load(fullPath.c_str(), &w, &h, &comp, 4);
    }

    if (!pixels || w <= 0 || h <= 0) {
        if (pixels) stbi_image_free(pixels);
        cache[img] = -1;
        return -1;
    }

    AssetTexture tex;
    tex.width = w;
    tex.height = h;
    tex.name = img->name ? img->name : "";
    tex.rgba.assign(pixels, pixels + static_cast<size_t>(w * h * 4));
    stbi_image_free(pixels);

    int id = static_cast<int>(model.textures.size());
    model.textures.push_back(std::move(tex));
    cache[img] = id;
    return id;
}

} // namespace

bool loadGltfModel(const std::string& path, AssetModel& outModel, std::string* errorMsg) {
    outModel = AssetModel{};
    outModel.sourcePath = path;

    cgltf_options options{};
    cgltf_data* data = nullptr;
    cgltf_result res = cgltf_parse_file(&options, path.c_str(), &data);
    if (res != cgltf_result_success || !data) {
        if (errorMsg) *errorMsg = "cgltf_parse_file failed for: " + path;
        return false;
    }

    res = cgltf_load_buffers(&options, data, path.c_str());
    if (res != cgltf_result_success) {
        cgltf_free(data);
        if (errorMsg) *errorMsg = "cgltf_load_buffers failed for: " + path;
        return false;
    }

    const std::string baseDir = parentDir(path);
    std::unordered_map<const cgltf_image*, int> imgCache;

    auto extractPrimitive = [&](const cgltf_primitive& prim, const cgltf_float worldM[16], const std::string& name) {
        if (prim.type != cgltf_primitive_type_triangles) return;

        const cgltf_accessor* posAcc = nullptr;
        const cgltf_accessor* nrmAcc = nullptr;
        const cgltf_accessor* uvAcc  = nullptr;

        for (cgltf_size a = 0; a < prim.attributes_count; ++a) {
            const auto& attr = prim.attributes[a];
            if (attr.type == cgltf_attribute_type_position) posAcc = attr.data;
            else if (attr.type == cgltf_attribute_type_normal) nrmAcc = attr.data;
            else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 0) uvAcc = attr.data;
        }
        if (!posAcc || posAcc->count == 0) return;

        AssetMesh mesh;
        mesh.name = name;
        const size_t vCount = static_cast<size_t>(posAcc->count);
        mesh.positions.resize(vCount);
        mesh.normals.resize(vCount);
        mesh.uvs.resize(vCount, {0.0f, 0.0f});

        for (size_t i = 0; i < vCount; ++i) {
            cgltf_float p[3] = {0, 0, 0};
            cgltf_accessor_read_float(posAcc, i, p, 3);
            mesh.positions[i] = transformPoint(worldM, {p[0], p[1], p[2]});

            if (nrmAcc && i < nrmAcc->count) {
                cgltf_float n[3] = {0, 1, 0};
                cgltf_accessor_read_float(nrmAcc, i, n, 3);
                mesh.normals[i] = transformNormal(worldM, {n[0], n[1], n[2]});
            }
            if (uvAcc && i < uvAcc->count) {
                cgltf_float uv[2] = {0, 0};
                cgltf_accessor_read_float(uvAcc, i, uv, 2);
                mesh.uvs[i] = {uv[0], uv[1]};
            }
        }

        if (prim.indices && prim.indices->count > 0) {
            mesh.indices.resize(static_cast<size_t>(prim.indices->count));
            for (cgltf_size i = 0; i < prim.indices->count; ++i) {
                mesh.indices[i] = static_cast<uint32_t>(cgltf_accessor_read_index(prim.indices, i));
            }
        } else {
            mesh.indices.resize(vCount);
            for (size_t i = 0; i < vCount; ++i) mesh.indices[i] = static_cast<uint32_t>(i);
        }

        if (!nrmAcc) {
            computeFallbackNormals(mesh.positions, mesh.indices, mesh.normals);
        }

        if (prim.material) {
            const cgltf_material* mat = prim.material;
            mesh.doubleSided = (mat->double_sided != 0);
            if (mat->has_pbr_metallic_roughness) {
                for (int k = 0; k < 4; ++k) {
                    mesh.baseColorFactor[k] = mat->pbr_metallic_roughness.base_color_factor[k];
                }
                const cgltf_texture* tex = mat->pbr_metallic_roughness.base_color_texture.texture;
                if (tex && tex->image) {
                    mesh.baseColorTexIdx = decodeGltfImage(tex->image, baseDir, outModel, imgCache);
                }
            }
        }

        outModel.meshes.push_back(std::move(mesh));
    };

    if (data->nodes_count > 0) {
        for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
            const cgltf_node* node = &data->nodes[ni];
            if (!node->mesh) continue;
            cgltf_float worldM[16];
            cgltf_node_transform_world(node, worldM);
            std::string nName = node->name ? node->name : (node->mesh->name ? node->mesh->name : "mesh");
            for (cgltf_size pi = 0; pi < node->mesh->primitives_count; ++pi) {
                extractPrimitive(node->mesh->primitives[pi], worldM, nName);
            }
        }
    } else {
        cgltf_float ident[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        for (cgltf_size mi = 0; mi < data->meshes_count; ++mi) {
            const cgltf_mesh* m = &data->meshes[mi];
            std::string mName = m->name ? m->name : "mesh";
            for (cgltf_size pi = 0; pi < m->primitives_count; ++pi) {
                extractPrimitive(m->primitives[pi], ident, mName);
            }
        }
    }

    cgltf_free(data);
    if (outModel.meshes.empty()) {
        if (errorMsg) *errorMsg = "glTF model contained no triangle meshes: " + path;
        return false;
    }
    return true;
}

} // namespace mphys_asset
