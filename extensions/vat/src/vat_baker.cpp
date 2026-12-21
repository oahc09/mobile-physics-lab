#include "mphys_ext/vat/vat_baker.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace mphys_ext {

namespace {

bool writeBmp24FromRGBA(const std::string& path, int width, int height, const std::vector<uint8_t>& rgba) {
    if (width <= 0 || height <= 0 || rgba.size() < static_cast<size_t>(width * height * 4)) return false;
    const int rowStride = ((width * 3 + 3) / 4) * 4;
    const uint32_t pixelDataSize = static_cast<uint32_t>(rowStride * height);
    const uint32_t fileSize = 54u + pixelDataSize;

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;

    auto writeU16 = [&](uint16_t v) {
        char b[2] = {static_cast<char>(v & 0xFF), static_cast<char>((v >> 8) & 0xFF)};
        ofs.write(b, 2);
    };
    auto writeU32 = [&](uint32_t v) {
        char b[4] = {
            static_cast<char>(v & 0xFF),
            static_cast<char>((v >> 8) & 0xFF),
            static_cast<char>((v >> 16) & 0xFF),
            static_cast<char>((v >> 24) & 0xFF)
        };
        ofs.write(b, 4);
    };

    // BITMAPFILEHEADER (14 bytes)
    ofs.put('B'); ofs.put('M');
    writeU32(fileSize);
    writeU16(0); writeU16(0);
    writeU32(54u);

    // BITMAPINFOHEADER (40 bytes)
    writeU32(40u);
    writeU32(static_cast<uint32_t>(width));
    writeU32(static_cast<uint32_t>(height));
    writeU16(1u);
    writeU16(24u);
    writeU32(0u);
    writeU32(pixelDataSize);
    writeU32(2835u);
    writeU32(2835u);
    writeU32(0u);
    writeU32(0u);

    // BMP rows stored bottom-to-top, BGR order
    std::vector<uint8_t> rowBuf(static_cast<size_t>(rowStride), 0);
    for (int y = height - 1; y >= 0; --y) {
        for (int x = 0; x < width; ++x) {
            const size_t src = static_cast<size_t>((y * width + x) * 4);
            rowBuf[static_cast<size_t>(x * 3 + 0)] = rgba[src + 2]; // B
            rowBuf[static_cast<size_t>(x * 3 + 1)] = rgba[src + 1]; // G
            rowBuf[static_cast<size_t>(x * 3 + 2)] = rgba[src + 0]; // R
        }
        ofs.write(reinterpret_cast<const char*>(rowBuf.data()), rowStride);
    }
    return ofs.good();
}

} // namespace

void VatBaker::begin(int vertexCount, double fps) {
    vertexCount_ = std::max(0, vertexCount);
    fps_ = (fps > 0.0) ? fps : 60.0;
    framesPos_.clear();
    framesNrm_.clear();
}

bool VatBaker::addFrame(const std::vector<mphys::Vec3>& positions,
                        const std::vector<mphys::Vec3>& normals) {
    if (vertexCount_ <= 0 || static_cast<int>(positions.size()) != vertexCount_) return false;
    framesPos_.push_back(positions);
    if (static_cast<int>(normals.size()) == vertexCount_) {
        framesNrm_.push_back(normals);
    } else {
        framesNrm_.emplace_back(static_cast<size_t>(vertexCount_), mphys::Vec3{0.0, 1.0, 0.0});
    }
    return true;
}

VatBakedData VatBaker::bake() const {
    VatBakedData out;
    out.vertexCount = vertexCount_;
    out.frameCount = static_cast<int>(framesPos_.size());
    out.fps = fps_;
    if (out.vertexCount <= 0 || out.frameCount <= 0) return out;

    const double inf = std::numeric_limits<double>::max();
    mphys::Vec3 bmin{ inf,  inf,  inf};
    mphys::Vec3 bmax{-inf, -inf, -inf};
    for (const auto& frame : framesPos_) {
        for (const auto& p : frame) {
            bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
            bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
            bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
        }
    }
    // Avoid zero-extent axis division
    if (bmax.x - bmin.x < 1e-6) bmax.x = bmin.x + 1e-3;
    if (bmax.y - bmin.y < 1e-6) bmax.y = bmin.y + 1e-3;
    if (bmax.z - bmin.z < 1e-6) bmax.z = bmin.z + 1e-3;
    out.bboxMin = bmin;
    out.bboxMax = bmax;

    const size_t totalBytes = static_cast<size_t>(out.vertexCount) * static_cast<size_t>(out.frameCount) * 4;
    out.posHiRGBA.assign(totalBytes, 255);
    out.posLoRGBA.assign(totalBytes, 255);
    out.normalRGBA.assign(totalBytes, 255);

    const mphys::Vec3 span = bmax - bmin;
    auto encodeU16 = [](double norm01) -> uint16_t {
        const double clamped = std::clamp(norm01, 0.0, 1.0);
        return static_cast<uint16_t>(std::llround(clamped * 65535.0));
    };

    for (int f = 0; f < out.frameCount; ++f) {
        for (int v = 0; v < out.vertexCount; ++v) {
            const mphys::Vec3& p = framesPos_[static_cast<size_t>(f)][static_cast<size_t>(v)];
            const mphys::Vec3& n = framesNrm_[static_cast<size_t>(f)][static_cast<size_t>(v)];
            const uint16_t qx = encodeU16((p.x - bmin.x) / span.x);
            const uint16_t qy = encodeU16((p.y - bmin.y) / span.y);
            const uint16_t qz = encodeU16((p.z - bmin.z) / span.z);

            const size_t off = static_cast<size_t>((f * out.vertexCount + v) * 4);
            out.posHiRGBA[off + 0] = static_cast<uint8_t>((qx >> 8) & 0xFF);
            out.posHiRGBA[off + 1] = static_cast<uint8_t>((qy >> 8) & 0xFF);
            out.posHiRGBA[off + 2] = static_cast<uint8_t>((qz >> 8) & 0xFF);
            out.posHiRGBA[off + 3] = 255;

            out.posLoRGBA[off + 0] = static_cast<uint8_t>(qx & 0xFF);
            out.posLoRGBA[off + 1] = static_cast<uint8_t>(qy & 0xFF);
            out.posLoRGBA[off + 2] = static_cast<uint8_t>(qz & 0xFF);
            out.posLoRGBA[off + 3] = 255;

            const mphys::Vec3 un = (n.len() > 1e-8) ? n.normalized() : mphys::Vec3{0.0, 1.0, 0.0};
            out.normalRGBA[off + 0] = static_cast<uint8_t>(std::clamp(std::llround((un.x * 0.5 + 0.5) * 255.0), 0LL, 255LL));
            out.normalRGBA[off + 1] = static_cast<uint8_t>(std::clamp(std::llround((un.y * 0.5 + 0.5) * 255.0), 0LL, 255LL));
            out.normalRGBA[off + 2] = static_cast<uint8_t>(std::clamp(std::llround((un.z * 0.5 + 0.5) * 255.0), 0LL, 255LL));
            out.normalRGBA[off + 3] = 255;
        }
    }
    return out;
}

mphys::Vec3 VatBaker::decodeVatPosition(const VatBakedData& data,
                                        int vertexIdx,
                                        int frameIdx,
                                        bool useHiLo16) {
    if (!data.valid()) return {0.0, 0.0, 0.0};
    const int v = std::clamp(vertexIdx, 0, data.vertexCount - 1);
    const int f = std::clamp(frameIdx, 0, data.frameCount - 1);
    const size_t off = static_cast<size_t>((f * data.vertexCount + v) * 4);
    const mphys::Vec3 span = data.bboxMax - data.bboxMin;

    auto decodeCh = [&](size_t ch) -> double {
        if (useHiLo16) {
            const uint16_t hi = data.posHiRGBA[off + ch];
            const uint16_t lo = data.posLoRGBA[off + ch];
            const uint16_t q = static_cast<uint16_t>((hi << 8) | lo);
            return static_cast<double>(q) / 65535.0;
        } else {
            return static_cast<double>(data.posHiRGBA[off + ch]) / 255.0;
        }
    };

    return {
        data.bboxMin.x + decodeCh(0) * span.x,
        data.bboxMin.y + decodeCh(1) * span.y,
        data.bboxMin.z + decodeCh(2) * span.z
    };
}

mphys::Vec3 VatBaker::decodeVatNormal(const VatBakedData& data,
                                      int vertexIdx,
                                      int frameIdx) {
    if (!data.valid()) return {0.0, 1.0, 0.0};
    const int v = std::clamp(vertexIdx, 0, data.vertexCount - 1);
    const int f = std::clamp(frameIdx, 0, data.frameCount - 1);
    const size_t off = static_cast<size_t>((f * data.vertexCount + v) * 4);
    mphys::Vec3 n{
        (static_cast<double>(data.normalRGBA[off + 0]) / 255.0) * 2.0 - 1.0,
        (static_cast<double>(data.normalRGBA[off + 1]) / 255.0) * 2.0 - 1.0,
        (static_cast<double>(data.normalRGBA[off + 2]) / 255.0) * 2.0 - 1.0
    };
    return (n.len() > 1e-8) ? n.normalized() : mphys::Vec3{0.0, 1.0, 0.0};
}

bool VatBaker::exportFiles(const VatBakedData& data,
                           const std::string& outputPrefix,
                           std::string* errorMsg) {
    if (!data.valid()) {
        if (errorMsg) *errorMsg = "VatBakedData is empty or invalid";
        return false;
    }
    const std::string hiPath  = outputPrefix + "_pos_hi.bmp";
    const std::string loPath  = outputPrefix + "_pos_lo.bmp";
    const std::string nrmPath = outputPrefix + "_nrm.bmp";
    const std::string jsonPath = outputPrefix + ".json";

    if (!writeBmp24FromRGBA(hiPath, data.vertexCount, data.frameCount, data.posHiRGBA) ||
        !writeBmp24FromRGBA(loPath, data.vertexCount, data.frameCount, data.posLoRGBA) ||
        !writeBmp24FromRGBA(nrmPath, data.vertexCount, data.frameCount, data.normalRGBA)) {
        if (errorMsg) *errorMsg = "Failed to write VAT BMP texture files";
        return false;
    }

    std::ofstream jfs(jsonPath);
    if (!jfs) {
        if (errorMsg) *errorMsg = "Failed to write VAT JSON metadata";
        return false;
    }
    jfs << std::fixed << std::setprecision(6);
    jfs << "{\n"
        << "  \"vertexCount\": " << data.vertexCount << ",\n"
        << "  \"frameCount\": " << data.frameCount << ",\n"
        << "  \"fps\": " << data.fps << ",\n"
        << "  \"encoding\": \"RGBA8_HiLo16\",\n"
        << "  \"bboxMin\": [" << data.bboxMin.x << ", " << data.bboxMin.y << ", " << data.bboxMin.z << "],\n"
        << "  \"bboxMax\": [" << data.bboxMax.x << ", " << data.bboxMax.y << ", " << data.bboxMax.z << "],\n"
        << "  \"textures\": {\n"
        << "    \"positionHi\": \"" << hiPath << "\",\n"
        << "    \"positionLo\": \"" << loPath << "\",\n"
        << "    \"normal\": \"" << nrmPath << "\"\n"
        << "  }\n"
        << "}\n";
    return jfs.good();
}

} // namespace mphys_ext
