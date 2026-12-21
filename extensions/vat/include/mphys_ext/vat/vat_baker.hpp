#pragma once

#include "mphys/math3d.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace mphys_ext {

struct VatBakedData {
    int vertexCount = 0;         // texture width
    int frameCount = 0;          // texture height
    double fps = 60.0;
    mphys::Vec3 bboxMin{0.0, 0.0, 0.0};
    mphys::Vec3 bboxMax{0.0, 0.0, 0.0};

    // Row-major (y = frameIdx, x = vertexIdx), 4 bytes per texel (RGBA8)
    // Position encoded as 16-bit normalized [0..65535] split into hi (top 8 bits) + lo (bottom 8 bits)
    std::vector<uint8_t> posHiRGBA;
    std::vector<uint8_t> posLoRGBA;
    std::vector<uint8_t> normalRGBA; // unit normal packed as (n * 0.5 + 0.5) * 255

    bool valid() const {
        const size_t expected = static_cast<size_t>(vertexCount) * static_cast<size_t>(frameCount) * 4;
        return vertexCount > 0 && frameCount > 0 &&
               posHiRGBA.size() == expected && posLoRGBA.size() == expected &&
               normalRGBA.size() == expected;
    }
};

// Mobile-ready Vertex Animation Texture (VAT) Baker & Exporter.
// Captures fixed-topology mesh frames (e.g. Cloth3D, VBDTetSoftBody), normalizes positions
// into mobile-universal RGBA8 textures (zero float-texture extension required), and writes
// standard uncompressed BMP textures + JSON metadata.
class VatBaker {
public:
    void begin(int vertexCount, double fps = 60.0);
    bool addFrame(const std::vector<mphys::Vec3>& positions,
                  const std::vector<mphys::Vec3>& normals = {});
    VatBakedData bake() const;

    // Export <prefix>_pos_hi.bmp, <prefix>_pos_lo.bmp, <prefix>_nrm.bmp and <prefix>.json
    static bool exportFiles(const VatBakedData& data,
                            const std::string& outputPrefix,
                            std::string* errorMsg = nullptr);

    // Decode a vertex position from baked RGBA8 textures (useHiLo16=true -> 16-bit, false -> 8-bit)
    static mphys::Vec3 decodeVatPosition(const VatBakedData& data,
                                         int vertexIdx,
                                         int frameIdx,
                                         bool useHiLo16 = true);

    static mphys::Vec3 decodeVatNormal(const VatBakedData& data,
                                       int vertexIdx,
                                       int frameIdx);

    int vertexCount() const { return vertexCount_; }
    int frameCount() const { return static_cast<int>(framesPos_.size()); }

private:
    int vertexCount_ = 0;
    double fps_ = 60.0;
    std::vector<std::vector<mphys::Vec3>> framesPos_;
    std::vector<std::vector<mphys::Vec3>> framesNrm_;
};

} // namespace mphys_ext
