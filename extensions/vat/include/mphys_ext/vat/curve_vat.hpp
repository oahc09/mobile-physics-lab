#pragma once

#include "mphys/cosserat.hpp"
#include "mphys/math3d.hpp"
#include "mphys/spring_chain.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mphys_ext {

struct CurveVatSample {
    mphys::Vec3 position{0, 0, 0};
    mphys::Vec3 tangent{1, 0, 0};
};

struct CurveVatClip {
    int nodeCount = 0;
    int frameCount = 0;
    double fps = 60.0;
    mphys::Vec3 bboxMin{0, 0, 0};
    mphys::Vec3 bboxMax{0, 0, 0};
    bool localSpace = false;
    mphys::Vec3 rootOrigin{0, 0, 0};

    // width = nodeCount, height = frameCount, RGBA8
    std::vector<uint8_t> posHiRGBA;
    std::vector<uint8_t> posLoRGBA;
    std::vector<uint8_t> tangentRGBA; // optional, empty if not baked
    bool hasTangents = false;

    std::vector<mphys::Vec3> sourcePositions; // recorded, for error checks
    std::vector<mphys::Vec3> sourceTangents;

    bool valid() const {
        const size_t expected = static_cast<size_t>(nodeCount) * static_cast<size_t>(frameCount) * 4;
        return nodeCount > 0 && frameCount > 0 && posHiRGBA.size() == expected && posLoRGBA.size() == expected;
    }
};

class CurveVatBaker {
public:
    void begin(int nodeCount, double fps = 60.0, bool bakeTangents = true);
    // Positions in world space. If localRoot is set, positions are stored relative to that root.
    bool addFrame(const std::vector<mphys::Vec3>& positions,
                  const std::vector<mphys::Vec3>& tangents = {});
    bool addCosseratFrame(const mphys::CosseratRodSim& rod);
    bool addSpringChainFrame(const mphys::SpringChainSim& chain);

    void setLocalRoot(bool enable, const mphys::Vec3& root = {0, 0, 0});

    CurveVatClip bake() const;

    static bool exportFiles(const CurveVatClip& clip, const std::string& outputPrefix, std::string* errorMsg = nullptr);
    // Reload RAW position textures + JSON written by exportFiles.
    static bool loadFiles(const std::string& outputPrefix, CurveVatClip& out, std::string* errorMsg = nullptr);

    int nodeCount() const { return nodeCount_; }
    int frameCount() const { return static_cast<int>(frames_.size()); }

private:
    int nodeCount_ = 0;
    double fps_ = 60.0;
    bool bakeTangents_ = true;
    bool localRoot_ = false;
    mphys::Vec3 root_{0, 0, 0};
    std::vector<std::vector<mphys::Vec3>> frames_;
    std::vector<std::vector<mphys::Vec3>> tangents_;
};

CurveVatSample sampleCurveVat(const CurveVatClip& clip, double timeSec, int nodeIdx);

} // namespace mphys_ext
