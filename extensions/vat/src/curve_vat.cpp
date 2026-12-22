#include <cstdio>
#include <cstdlib>
#include <iterator>
#include "mphys_ext/vat/curve_vat.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace mphys_ext {
namespace {

uint32_t crc32Of(const uint8_t* data, size_t len, uint32_t crc = 0xFFFFFFFFu) {
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return crc;
}

void putU32(std::vector<uint8_t>& o, uint32_t v) {
    o.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    o.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    o.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    o.push_back(static_cast<uint8_t>(v & 0xFF));
}

void chunk(std::vector<uint8_t>& out, const char* type, const std::vector<uint8_t>& data) {
    putU32(out, static_cast<uint32_t>(data.size()));
    const size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    uint32_t crc = crc32Of(out.data() + start, out.size() - start) ^ 0xFFFFFFFFu;
    putU32(out, crc);
}

bool writePngRGBA(const std::string& path, int w, int h, const std::vector<uint8_t>& rgba) {
    if (w <= 0 || h <= 0 || rgba.size() < static_cast<size_t>(w * h * 4)) return false;
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1 + static_cast<size_t>(w) * 4));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        const size_t off = static_cast<size_t>(y * w * 4);
        raw.insert(raw.end(), rgba.begin() + static_cast<std::ptrdiff_t>(off),
                   rgba.begin() + static_cast<std::ptrdiff_t>(off + static_cast<size_t>(w * 4)));
    }
    // zlib stream with stored deflate blocks
    std::vector<uint8_t> z;
    z.push_back(0x78);
    z.push_back(0x01);
    size_t pos = 0;
    while (pos < raw.size() || raw.empty()) {
        const size_t n = std::min<size_t>(65535, raw.size() - pos);
        const bool last = (pos + n) >= raw.size();
        z.push_back(last ? 1 : 0);
        z.push_back(static_cast<uint8_t>(n & 0xFF));
        z.push_back(static_cast<uint8_t>((n >> 8) & 0xFF));
        z.push_back(static_cast<uint8_t>((~n) & 0xFF));
        z.push_back(static_cast<uint8_t>(((~n) >> 8) & 0xFF));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.begin() + static_cast<std::ptrdiff_t>(pos + n));
        pos += n;
        if (last) break;
    }
    uint32_t a = 1, b = 0;
    for (uint8_t v : raw) {
        a = (a + v) % 65521;
        b = (b + a) % 65521;
    }
    putU32(z, (b << 16) | a);

    std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> ihdr;
    putU32(ihdr, static_cast<uint32_t>(w));
    putU32(ihdr, static_cast<uint32_t>(h));
    ihdr.push_back(8);
    ihdr.push_back(6);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    chunk(png, "IHDR", ihdr);
    chunk(png, "IDAT", z);
    chunk(png, "IEND", {});
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return f.good();
}

bool writeRaw(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return f.good();
}

bool readRaw(const std::string& path, std::vector<uint8_t>& data) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

std::vector<mphys::Vec3> computeTangents(const std::vector<mphys::Vec3>& p) {
    std::vector<mphys::Vec3> t(p.size(), {1, 0, 0});
    const int n = static_cast<int>(p.size());
    for (int i = 0; i < n; ++i) {
        mphys::Vec3 d;
        if (n < 2) d = {1, 0, 0};
        else if (i == 0) d = p[1] - p[0];
        else if (i == n - 1) d = p[static_cast<size_t>(n - 1)] - p[static_cast<size_t>(n - 2)];
        else d = p[static_cast<size_t>(i + 1)] - p[static_cast<size_t>(i - 1)];
        const double l = d.len();
        t[static_cast<size_t>(i)] = (l > 1e-12) ? d / l : mphys::Vec3{1, 0, 0};
    }
    return t;
}

uint16_t encodeU16(double norm01) {
    const double c = std::clamp(norm01, 0.0, 1.0);
    return static_cast<uint16_t>(std::llround(c * 65535.0));
}

} // namespace

void CurveVatBaker::begin(int nodeCount, double fps, bool bakeTangents) {
    nodeCount_ = std::max(0, nodeCount);
    fps_ = fps > 0.0 ? fps : 60.0;
    bakeTangents_ = bakeTangents;
    frames_.clear();
    tangents_.clear();
}

void CurveVatBaker::setLocalRoot(bool enable, const mphys::Vec3& root) {
    localRoot_ = enable;
    root_ = root;
}

bool CurveVatBaker::addFrame(const std::vector<mphys::Vec3>& positions, const std::vector<mphys::Vec3>& tangents) {
    if (nodeCount_ <= 0 || static_cast<int>(positions.size()) != nodeCount_) return false;
    std::vector<mphys::Vec3> p = positions;
    if (localRoot_) {
        for (auto& q : p) q = q - root_;
    }
    frames_.push_back(p);
    if (static_cast<int>(tangents.size()) == nodeCount_) tangents_.push_back(tangents);
    else tangents_.push_back(computeTangents(p));
    return true;
}

bool CurveVatBaker::addCosseratFrame(const mphys::CosseratRodSim& rod) {
    return addFrame(rod.positions());
}
bool CurveVatBaker::addSpringChainFrame(const mphys::SpringChainSim& chain) {
    return addFrame(chain.positions());
}

CurveVatClip CurveVatBaker::bake() const {
    CurveVatClip out;
    out.nodeCount = nodeCount_;
    out.frameCount = static_cast<int>(frames_.size());
    out.fps = fps_;
    out.localSpace = localRoot_;
    out.rootOrigin = root_;
    if (nodeCount_ <= 0 || out.frameCount <= 0) return out;

    const double inf = std::numeric_limits<double>::max();
    mphys::Vec3 bmin{inf, inf, inf}, bmax{-inf, -inf, -inf};
    for (const auto& fr : frames_) {
        for (const auto& p : fr) {
            bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
            bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
            bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
        }
    }
    if (bmax.x - bmin.x < 1e-6) bmax.x = bmin.x + 1e-3;
    if (bmax.y - bmin.y < 1e-6) bmax.y = bmin.y + 1e-3;
    if (bmax.z - bmin.z < 1e-6) bmax.z = bmin.z + 1e-3;
    out.bboxMin = bmin;
    out.bboxMax = bmax;
    const mphys::Vec3 span = bmax - bmin;

    const size_t bytes = static_cast<size_t>(out.nodeCount) * static_cast<size_t>(out.frameCount) * 4;
    out.posHiRGBA.assign(bytes, 255);
    out.posLoRGBA.assign(bytes, 255);
    out.hasTangents = bakeTangents_;
    if (bakeTangents_) out.tangentRGBA.assign(bytes, 255);

    for (int f = 0; f < out.frameCount; ++f) {
        for (int v = 0; v < out.nodeCount; ++v) {
            const mphys::Vec3& p = frames_[static_cast<size_t>(f)][static_cast<size_t>(v)];
            const uint16_t qx = encodeU16((p.x - bmin.x) / span.x);
            const uint16_t qy = encodeU16((p.y - bmin.y) / span.y);
            const uint16_t qz = encodeU16((p.z - bmin.z) / span.z);
            const size_t off = static_cast<size_t>((f * out.nodeCount + v) * 4);
            out.posHiRGBA[off + 0] = static_cast<uint8_t>(qx >> 8);
            out.posHiRGBA[off + 1] = static_cast<uint8_t>(qy >> 8);
            out.posHiRGBA[off + 2] = static_cast<uint8_t>(qz >> 8);
            out.posLoRGBA[off + 0] = static_cast<uint8_t>(qx & 0xFF);
            out.posLoRGBA[off + 1] = static_cast<uint8_t>(qy & 0xFF);
            out.posLoRGBA[off + 2] = static_cast<uint8_t>(qz & 0xFF);
            out.sourcePositions.push_back(p);
            const mphys::Vec3& t = tangents_[static_cast<size_t>(f)][static_cast<size_t>(v)];
            out.sourceTangents.push_back(t);
            if (bakeTangents_) {
                out.tangentRGBA[off + 0] = static_cast<uint8_t>(std::clamp(std::llround((t.x * 0.5 + 0.5) * 255.0), 0LL, 255LL));
                out.tangentRGBA[off + 1] = static_cast<uint8_t>(std::clamp(std::llround((t.y * 0.5 + 0.5) * 255.0), 0LL, 255LL));
                out.tangentRGBA[off + 2] = static_cast<uint8_t>(std::clamp(std::llround((t.z * 0.5 + 0.5) * 255.0), 0LL, 255LL));
            }
        }
    }
    return out;
}

static mphys::Vec3 decodePos(const CurveVatClip& clip, int node, int frame) {
    const size_t off = (static_cast<size_t>(frame) * static_cast<size_t>(clip.nodeCount) + static_cast<size_t>(node)) * 4;
    const mphys::Vec3 span = clip.bboxMax - clip.bboxMin;
    auto ch = [&](size_t c) {
        const uint16_t q = static_cast<uint16_t>((clip.posHiRGBA[off + c] << 8) | clip.posLoRGBA[off + c]);
        return static_cast<double>(q) / 65535.0;
    };
    return {clip.bboxMin.x + ch(0) * span.x, clip.bboxMin.y + ch(1) * span.y, clip.bboxMin.z + ch(2) * span.z};
}

static mphys::Vec3 decodeTan(const CurveVatClip& clip, int node, int frame) {
    const size_t expected = static_cast<size_t>(clip.nodeCount) * static_cast<size_t>(clip.frameCount) * 4;
    if (!clip.hasTangents || clip.tangentRGBA.size() < expected) return {1, 0, 0};
    const size_t off = (static_cast<size_t>(frame) * static_cast<size_t>(clip.nodeCount) + static_cast<size_t>(node)) * 4;
    mphys::Vec3 t{
        (clip.tangentRGBA[off + 0] / 255.0) * 2.0 - 1.0,
        (clip.tangentRGBA[off + 1] / 255.0) * 2.0 - 1.0,
        (clip.tangentRGBA[off + 2] / 255.0) * 2.0 - 1.0};
    const double l = t.len();
    return l > 1e-12 ? t / l : mphys::Vec3{1, 0, 0};
}

CurveVatSample sampleCurveVat(const CurveVatClip& clip, double timeSec, int nodeIdx) {
    CurveVatSample s;
    if (!clip.valid()) return s;
    const int node = std::clamp(nodeIdx, 0, clip.nodeCount - 1);
    // NaN / +-Inf time (or fps) must not reach the float->int conversion (UB / out-of-bounds).
    double frameF = timeSec * clip.fps;
    if (std::isnan(frameF)) frameF = 0.0;
    frameF = std::clamp(frameF, 0.0, static_cast<double>(clip.frameCount - 1));
    const int f0 = std::clamp(static_cast<int>(std::floor(frameF)), 0, clip.frameCount - 1);
    const int f1 = std::min(clip.frameCount - 1, f0 + 1);
    const double a = frameF - f0;
    const mphys::Vec3 p0 = decodePos(clip, node, f0);
    const mphys::Vec3 p1 = decodePos(clip, node, f1);
    s.position = p0 + (p1 - p0) * a;
    if (clip.localSpace) s.position = s.position + clip.rootOrigin;
    mphys::Vec3 t0 = decodeTan(clip, node, f0);
    mphys::Vec3 t1 = decodeTan(clip, node, f1);
    mphys::Vec3 t = t0 + (t1 - t0) * a;
    const double l = t.len();
    s.tangent = l > 1e-12 ? t / l : t0;
    return s;
}

bool CurveVatBaker::exportFiles(const CurveVatClip& clip, const std::string& outputPrefix, std::string* errorMsg) {
    if (!clip.valid()) {
        if (errorMsg) *errorMsg = "invalid curve VAT clip";
        return false;
    }
    const std::string hiPng = outputPrefix + "_pos_hi.png";
    const std::string loPng = outputPrefix + "_pos_lo.png";
    const std::string tanPng = outputPrefix + "_tangent.png";
    const std::string hiRaw = outputPrefix + "_pos_hi.raw";
    const std::string loRaw = outputPrefix + "_pos_lo.raw";
    const std::string tanRaw = outputPrefix + "_tangent.raw";
    if (!writePngRGBA(hiPng, clip.nodeCount, clip.frameCount, clip.posHiRGBA) ||
        !writePngRGBA(loPng, clip.nodeCount, clip.frameCount, clip.posLoRGBA) ||
        !writeRaw(hiRaw, clip.posHiRGBA) || !writeRaw(loRaw, clip.posLoRGBA)) {
        if (errorMsg) *errorMsg = "failed to write curve VAT textures";
        return false;
    }
    if (clip.hasTangents) {
        if (!writePngRGBA(tanPng, clip.nodeCount, clip.frameCount, clip.tangentRGBA) || !writeRaw(tanRaw, clip.tangentRGBA)) {
            if (errorMsg) *errorMsg = "failed to write tangent textures";
            return false;
        }
    }
    std::ofstream js(outputPrefix + ".json");
    if (!js) {
        if (errorMsg) *errorMsg = "failed to write manifest";
        return false;
    }
    js << std::fixed << std::setprecision(8);
    js << "{\n"
       << "  \"nodeCount\": " << clip.nodeCount << ",\n"
       << "  \"frameCount\": " << clip.frameCount << ",\n"
       << "  \"fps\": " << clip.fps << ",\n"
       << "  \"encoding\": \"RGBA8_HiLo16\",\n"
       << "  \"localSpace\": " << (clip.localSpace ? "true" : "false") << ",\n"
       << "  \"rootOrigin\": [" << clip.rootOrigin.x << ", " << clip.rootOrigin.y << ", " << clip.rootOrigin.z << "],\n"
       << "  \"bboxMin\": [" << clip.bboxMin.x << ", " << clip.bboxMin.y << ", " << clip.bboxMin.z << "],\n"
       << "  \"bboxMax\": [" << clip.bboxMax.x << ", " << clip.bboxMax.y << ", " << clip.bboxMax.z << "],\n"
       << "  \"hasTangents\": " << (clip.hasTangents ? "true" : "false") << "\n"
       << "}\n";
    return js.good();
}

bool CurveVatBaker::loadFiles(const std::string& outputPrefix, CurveVatClip& out, std::string* errorMsg) {
    std::ifstream js(outputPrefix + ".json");
    if (!js) {
        if (errorMsg) *errorMsg = "missing manifest";
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(js)), std::istreambuf_iterator<char>());
    auto readInt = [&](const std::string& key, int def) {
        const auto p = text.find("\"" + key + "\"");
        if (p == std::string::npos) return def;
        const auto c = text.find(':', p);
        if (c == std::string::npos) return def;
        return std::atoi(text.c_str() + c + 1);
    };
    auto readNum = [&](const std::string& key, double def) {
        const auto p = text.find("\"" + key + "\"");
        if (p == std::string::npos) return def;
        const auto c = text.find(':', p);
        if (c == std::string::npos) return def;
        return std::atof(text.c_str() + c + 1);
    };
    auto readVec = [&](const std::string& key) {
        mphys::Vec3 v{};
        const auto p = text.find("\"" + key + "\"");
        if (p == std::string::npos) return v;
        const auto c = text.find('[', p);
        if (c == std::string::npos) return v;
        std::sscanf(text.c_str() + c + 1, "%lf , %lf , %lf", &v.x, &v.y, &v.z);
        return v;
    };
    out = {};
    out.nodeCount = readInt("nodeCount", 0);
    out.frameCount = readInt("frameCount", 0);
    out.fps = readNum("fps", 60.0);
    out.localSpace = text.find("\"localSpace\": true") != std::string::npos;
    out.hasTangents = text.find("\"hasTangents\": true") != std::string::npos;
    if (!(out.fps > 0.0) || !std::isfinite(out.fps)) out.fps = 60.0;
    out.rootOrigin = readVec("rootOrigin");
    out.bboxMin = readVec("bboxMin");
    out.bboxMax = readVec("bboxMax");
    if (!readRaw(outputPrefix + "_pos_hi.raw", out.posHiRGBA) || !readRaw(outputPrefix + "_pos_lo.raw", out.posLoRGBA)) {
        if (errorMsg) *errorMsg = "missing raw textures";
        return false;
    }
    if (out.hasTangents) {
        const size_t expected = static_cast<size_t>(std::max(0, out.nodeCount)) * static_cast<size_t>(std::max(0, out.frameCount)) * 4;
        if (!readRaw(outputPrefix + "_tangent.raw", out.tangentRGBA) || out.tangentRGBA.size() != expected) {
            out.hasTangents = false;
            out.tangentRGBA.clear();
        }
    }
    if (!out.valid()) {
        if (errorMsg) *errorMsg = "loaded clip invalid";
        return false;
    }
    return true;
}

} // namespace mphys_ext
