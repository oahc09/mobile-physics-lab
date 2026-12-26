#include "mphys_ext/vat/cloth_vat.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>

namespace mphys_ext {

namespace {

constexpr double kQMax = 65535.0;

uint16_t encodeU16(double norm01) {
    const double c = std::clamp(norm01, 0.0, 1.0);
    return static_cast<uint16_t>(std::llround(c * kQMax));
}

uint8_t encodeN8(double n) {
    return static_cast<uint8_t>(std::clamp(std::llround((n * 0.5 + 0.5) * 255.0), 0LL, 255LL));
}

mphys::Vec3 safeNormal(const mphys::Vec3& n) {
    const double l = n.len();
    return l > 1e-12 ? n / l : mphys::Vec3{0.0, 0.0, 1.0};
}

double smoothstep01(double x) {
    x = std::clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

void putU32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void putF64(std::vector<uint8_t>& b, double d) {
    uint64_t u = 0;
    std::memcpy(&u, &d, 8);
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((u >> (8 * i)) & 0xFF));
}
uint32_t getU32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
double getF64(const uint8_t* p) {
    uint64_t u = 0;
    for (int i = 0; i < 8; ++i) u |= uint64_t(p[i]) << (8 * i);
    double d = 0;
    std::memcpy(&d, &u, 8);
    return d;
}

std::vector<mphys::Vec3> clothPositions(const mphys::Cloth3DSim& cloth) {
    const auto& p = cloth.particles();
    std::vector<mphys::Vec3> out(static_cast<size_t>(p.count));
    for (int i = 0; i < p.count; ++i)
        out[static_cast<size_t>(i)] = {p.px[static_cast<size_t>(i)], p.py[static_cast<size_t>(i)], p.pz[static_cast<size_t>(i)]};
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Normals
// ---------------------------------------------------------------------------
void computeClothGridNormals(int rows, int cols, const mphys::Vec3* pos, mphys::Vec3* out) {
    if (rows <= 0 || cols <= 0 || !pos || !out) return;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    for (size_t i = 0; i < n; ++i) out[i] = {0, 0, 0};
    auto at = [&](int r, int c) -> const mphys::Vec3& { return pos[static_cast<size_t>(r * cols + c)]; };
    auto add = [&](int r, int c, const mphys::Vec3& fn) { out[static_cast<size_t>(r * cols + c)] += fn; };
    for (int r = 0; r + 1 < rows; ++r) {
        for (int c = 0; c + 1 < cols; ++c) {
            const mphys::Vec3& p00 = at(r, c);
            const mphys::Vec3& p10 = at(r + 1, c);
            const mphys::Vec3& p01 = at(r, c + 1);
            const mphys::Vec3& p11 = at(r + 1, c + 1);
            // Same split as the cloth grid: (00,10,11) and (00,11,01).
            const mphys::Vec3 f0 = mphys::cross3(p10 - p00, p11 - p00);
            const mphys::Vec3 f1 = mphys::cross3(p11 - p00, p01 - p00);
            add(r, c, f0); add(r + 1, c, f0); add(r + 1, c + 1, f0);
            add(r, c, f1); add(r + 1, c + 1, f1); add(r, c + 1, f1);
        }
    }
    if (rows == 1 || cols == 1) {
        for (size_t i = 0; i < n; ++i) out[i] = {0, 0, 1};
        return;
    }
    for (size_t i = 0; i < n; ++i) out[i] = safeNormal(out[i]);
}

// ---------------------------------------------------------------------------
// Clip
// ---------------------------------------------------------------------------
bool ClothVatClip::valid() const {
    if (rows <= 0 || cols <= 0 || frameCount <= 0) return false;
    if (static_cast<long long>(rows) * cols != vertexCount) return false;
    const size_t n = static_cast<size_t>(vertexCount) * static_cast<size_t>(frameCount);
    if (posQ.size() != n * 3) return false;
    if (!normalQ.empty() && normalQ.size() != n * 3) return false;
    return std::isfinite(fps) && fps > 0.0;
}

void ClothVatBaker::begin(int rows, int cols, double fps, bool bakeNormals) {
    rows_ = std::max(0, rows);
    cols_ = std::max(0, cols);
    fps_ = (std::isfinite(fps) && fps > 0.0) ? fps : 30.0;
    bakeNormals_ = bakeNormals;
    frames_.clear();
    normals_.clear();
}

bool ClothVatBaker::addFrame(const std::vector<mphys::Vec3>& positions, const std::vector<mphys::Vec3>& normals) {
    const int vc = rows_ * cols_;
    if (vc <= 0 || static_cast<int>(positions.size()) != vc) return false;
    for (const auto& p : positions)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
    frames_.push_back(positions);
    if (bakeNormals_) {
        if (static_cast<int>(normals.size()) == vc) {
            normals_.push_back(normals);
        } else {
            std::vector<mphys::Vec3> nrm(static_cast<size_t>(vc));
            computeClothGridNormals(rows_, cols_, positions.data(), nrm.data());
            normals_.push_back(std::move(nrm));
        }
    }
    return true;
}

bool ClothVatBaker::addClothFrame(const mphys::Cloth3DSim& cloth) {
    return addFrame(clothPositions(cloth));
}

ClothVatClip ClothVatBaker::bake(bool loop) const {
    ClothVatClip out;
    out.rows = rows_;
    out.cols = cols_;
    out.vertexCount = rows_ * cols_;
    out.frameCount = static_cast<int>(frames_.size());
    out.fps = fps_;
    out.loop = loop;
    if (out.vertexCount <= 0 || out.frameCount <= 0) return out;

    const double inf = std::numeric_limits<double>::max();
    mphys::Vec3 bmin{inf, inf, inf}, bmax{-inf, -inf, -inf};
    for (const auto& f : frames_) {
        for (const auto& p : f) {
            bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
            bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
            bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
        }
    }
    // Same degenerate-axis guard as VatBaker.
    if (bmax.x - bmin.x < 1e-6) bmax.x = bmin.x + 1e-3;
    if (bmax.y - bmin.y < 1e-6) bmax.y = bmin.y + 1e-3;
    if (bmax.z - bmin.z < 1e-6) bmax.z = bmin.z + 1e-3;
    out.bboxMin = bmin;
    out.bboxMax = bmax;
    const mphys::Vec3 span = bmax - bmin;

    const size_t n = static_cast<size_t>(out.vertexCount) * static_cast<size_t>(out.frameCount);
    out.posQ.resize(n * 3);
    for (int f = 0; f < out.frameCount; ++f) {
        for (int v = 0; v < out.vertexCount; ++v) {
            const mphys::Vec3& p = frames_[static_cast<size_t>(f)][static_cast<size_t>(v)];
            const size_t o = (static_cast<size_t>(f) * out.vertexCount + v) * 3;
            out.posQ[o + 0] = encodeU16((p.x - bmin.x) / span.x);
            out.posQ[o + 1] = encodeU16((p.y - bmin.y) / span.y);
            out.posQ[o + 2] = encodeU16((p.z - bmin.z) / span.z);
        }
    }
    if (bakeNormals_ && normals_.size() == frames_.size()) {
        out.normalQ.resize(n * 3);
        for (int f = 0; f < out.frameCount; ++f) {
            for (int v = 0; v < out.vertexCount; ++v) {
                const mphys::Vec3 un = safeNormal(normals_[static_cast<size_t>(f)][static_cast<size_t>(v)]);
                const size_t o = (static_cast<size_t>(f) * out.vertexCount + v) * 3;
                out.normalQ[o + 0] = encodeN8(un.x);
                out.normalQ[o + 1] = encodeN8(un.y);
                out.normalQ[o + 2] = encodeN8(un.z);
            }
        }
    }
    return out;
}

mphys::Vec3 decodeClothVatPosition(const ClothVatClip& clip, int frame, int vertex) {
    if (!clip.valid()) return {0, 0, 0};
    const int f = std::clamp(frame, 0, clip.frameCount - 1);
    const int v = std::clamp(vertex, 0, clip.vertexCount - 1);
    const size_t o = (static_cast<size_t>(f) * clip.vertexCount + v) * 3;
    const mphys::Vec3 span = clip.bboxMax - clip.bboxMin;
    return {
        clip.bboxMin.x + double(clip.posQ[o + 0]) / kQMax * span.x,
        clip.bboxMin.y + double(clip.posQ[o + 1]) / kQMax * span.y,
        clip.bboxMin.z + double(clip.posQ[o + 2]) / kQMax * span.z,
    };
}

mphys::Vec3 decodeClothVatNormal(const ClothVatClip& clip, int frame, int vertex) {
    if (!clip.valid() || !clip.hasNormals()) return {0, 0, 1};
    const int f = std::clamp(frame, 0, clip.frameCount - 1);
    const int v = std::clamp(vertex, 0, clip.vertexCount - 1);
    const size_t o = (static_cast<size_t>(f) * clip.vertexCount + v) * 3;
    mphys::Vec3 n{
        double(clip.normalQ[o + 0]) / 255.0 * 2.0 - 1.0,
        double(clip.normalQ[o + 1]) / 255.0 * 2.0 - 1.0,
        double(clip.normalQ[o + 2]) / 255.0 * 2.0 - 1.0,
    };
    return safeNormal(n);
}

ClothVatErrorStats measureClothVatError(const ClothVatClip& clip,
                                        const std::vector<std::vector<mphys::Vec3>>& src,
                                        const std::vector<std::vector<mphys::Vec3>>* srcN) {
    ClothVatErrorStats s;
    if (!clip.valid()) return s;
    const mphys::Vec3 span = clip.bboxMax - clip.bboxMin;
    const double maxSpan = std::max({span.x, span.y, span.z});
    const double diag = span.len();
    s.boundAxis = 0.5 / kQMax * maxSpan;
    s.boundEuclidean = 0.5 / kQMax * diag;
    double sumSq = 0.0;
    const int nf = std::min<int>(clip.frameCount, static_cast<int>(src.size()));
    for (int f = 0; f < nf; ++f) {
        if (static_cast<int>(src[static_cast<size_t>(f)].size()) != clip.vertexCount) continue;
        for (int v = 0; v < clip.vertexCount; ++v) {
            const mphys::Vec3 d = decodeClothVatPosition(clip, f, v) - src[static_cast<size_t>(f)][static_cast<size_t>(v)];
            const double e = d.len();
            s.maxError = std::max(s.maxError, e);
            s.maxAxisError = std::max({s.maxAxisError, std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)});
            sumSq += e * e;
            ++s.samples;
            if (srcN && clip.hasNormals() && static_cast<int>(srcN->size()) > f &&
                static_cast<int>((*srcN)[static_cast<size_t>(f)].size()) == clip.vertexCount) {
                const mphys::Vec3 a = safeNormal((*srcN)[static_cast<size_t>(f)][static_cast<size_t>(v)]);
                const mphys::Vec3 b = decodeClothVatNormal(clip, f, v);
                const double c = std::clamp(a.dot(b), -1.0, 1.0);
                s.maxNormalAngleDeg = std::max(s.maxNormalAngleDeg, std::acos(c) * 180.0 / 3.14159265358979323846);
            }
        }
    }
    if (s.samples) s.rmsError = std::sqrt(sumSq / double(s.samples));
    if (diag > 0) s.maxErrorPctDiag = s.maxError / diag * 100.0;
    return s;
}

ClothVatSeamStats measureClothVatLoopSeam(const ClothVatClip& clip) {
    ClothVatSeamStats s;
    if (!clip.valid() || clip.frameCount < 2) return s;
    const int F = clip.frameCount, V = clip.vertexCount;
    double seamSum = 0.0;
    for (int v = 0; v < V; ++v) {
        const double d = (decodeClothVatPosition(clip, F - 1, v) - decodeClothVatPosition(clip, 0, v)).len();
        s.seamMax = std::max(s.seamMax, d);
        seamSum += d;
    }
    s.seamMean = seamSum / V;
    double stepMaxSum = 0.0;
    for (int f = 0; f + 1 < F; ++f) {
        double mx = 0.0, mean = 0.0;
        for (int v = 0; v < V; ++v) {
            const double d = (decodeClothVatPosition(clip, f + 1, v) - decodeClothVatPosition(clip, f, v)).len();
            mx = std::max(mx, d);
            mean += d;
        }
        s.typicalStepMax = std::max(s.typicalStepMax, mx);
        stepMaxSum += mean / V;
    }
    s.typicalStepMean = stepMaxSum / (F - 1);
    s.seamToStepRatio = s.typicalStepMax > 0 ? s.seamMax / s.typicalStepMax : 0.0;
    return s;
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------
namespace {
constexpr char kMagic[8] = {'M', 'P', 'H', 'C', 'V', 'A', 'T', '1'};
constexpr size_t kHeaderBytes = 88;
constexpr uint32_t kFlagNormals = 1u;
constexpr uint32_t kFlagLoop = 2u;
} // namespace

bool serializeClothVat(const ClothVatClip& clip, std::vector<uint8_t>& b) {
    if (!clip.valid()) return false;
    b.clear();
    b.reserve(kHeaderBytes + clip.payloadBytes());
    b.insert(b.end(), kMagic, kMagic + 8);
    putU32(b, 1u); // version
    putU32(b, static_cast<uint32_t>(clip.rows));
    putU32(b, static_cast<uint32_t>(clip.cols));
    putU32(b, static_cast<uint32_t>(clip.vertexCount));
    putU32(b, static_cast<uint32_t>(clip.frameCount));
    uint32_t flags = kFlagLoop * (clip.loop ? 1u : 0u) + (clip.hasNormals() ? kFlagNormals : 0u);
    putU32(b, flags);
    putF64(b, clip.fps);
    putF64(b, clip.bboxMin.x); putF64(b, clip.bboxMin.y); putF64(b, clip.bboxMin.z);
    putF64(b, clip.bboxMax.x); putF64(b, clip.bboxMax.y); putF64(b, clip.bboxMax.z);
    while (b.size() < kHeaderBytes) b.push_back(0);
    for (uint16_t q : clip.posQ) {
        b.push_back(static_cast<uint8_t>(q & 0xFF));
        b.push_back(static_cast<uint8_t>(q >> 8));
    }
    b.insert(b.end(), clip.normalQ.begin(), clip.normalQ.end());
    return true;
}

bool deserializeClothVat(const uint8_t* p, size_t size, ClothVatClip& out, std::string* err) {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    if (!p || size < kHeaderBytes) return fail("cloth VAT: truncated header");
    if (std::memcmp(p, kMagic, 8) != 0) return fail("cloth VAT: bad magic");
    if (getU32(p + 8) != 1u) return fail("cloth VAT: unsupported version");
    ClothVatClip c;
    c.rows = static_cast<int>(getU32(p + 12));
    c.cols = static_cast<int>(getU32(p + 16));
    c.vertexCount = static_cast<int>(getU32(p + 20));
    c.frameCount = static_cast<int>(getU32(p + 24));
    const uint32_t flags = getU32(p + 28);
    c.fps = getF64(p + 32);
    c.bboxMin = {getF64(p + 40), getF64(p + 48), getF64(p + 56)};
    c.bboxMax = {getF64(p + 64), getF64(p + 72), getF64(p + 80)};
    if (c.rows <= 0 || c.cols <= 0 || c.frameCount <= 0 || c.rows > 100000 || c.cols > 100000) return fail("cloth VAT: bad dimensions");
    if (static_cast<long long>(c.rows) * c.cols != c.vertexCount) return fail("cloth VAT: vertex count mismatch");
    if (c.frameCount > 1000000) return fail("cloth VAT: too many frames");
    const size_t n = static_cast<size_t>(c.vertexCount) * static_cast<size_t>(c.frameCount);
    const bool hasN = (flags & kFlagNormals) != 0;
    c.loop = (flags & kFlagLoop) != 0;
    const size_t need = kHeaderBytes + n * 6 + (hasN ? n * 3 : 0);
    if (size < need) return fail("cloth VAT: truncated payload");
    const uint8_t* q = p + kHeaderBytes;
    c.posQ.resize(n * 3);
    for (size_t i = 0; i < n * 3; ++i) c.posQ[i] = static_cast<uint16_t>(q[2 * i] | (q[2 * i + 1] << 8));
    if (hasN) {
        const uint8_t* nb = q + n * 6;
        c.normalQ.assign(nb, nb + n * 3);
    }
    if (!c.valid()) return fail("cloth VAT: invalid clip");
    out = std::move(c);
    return true;
}

bool saveClothVat(const ClothVatClip& clip, const std::string& path, std::string* err) {
    std::vector<uint8_t> b;
    if (!serializeClothVat(clip, b)) { if (err) *err = "cloth VAT: invalid clip"; return false; }
    std::ofstream f(path, std::ios::binary);
    if (!f) { if (err) *err = "cloth VAT: cannot open " + path; return false; }
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    return f.good();
}

bool loadClothVat(const std::string& path, ClothVatClip& out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (err) *err = "cloth VAT: cannot open " + path; return false; }
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return deserializeClothVat(b.data(), b.size(), out, err);
}

bool writeClothVatMetadata(const ClothVatClip& clip, const std::string& jsonPath) {
    if (!clip.valid()) return false;
    std::ofstream j(jsonPath);
    if (!j) return false;
    char buf[2048];
    std::snprintf(buf, sizeof(buf),
        "{\n  \"format\": \"MPHCVAT1\",\n  \"rows\": %d,\n  \"cols\": %d,\n"
        "  \"vertexCount\": %d,\n  \"frameCount\": %d,\n  \"fps\": %.6f,\n  \"loop\": %s,\n"
        "  \"encoding\": \"U16_AABB_normalized (same q as RGBA8_HiLo16)\",\n"
        "  \"bboxMin\": [%.9g, %.9g, %.9g],\n  \"bboxMax\": [%.9g, %.9g, %.9g],\n"
        "  \"hasNormals\": %s,\n  \"payloadBytes\": %zu\n}\n",
        clip.rows, clip.cols, clip.vertexCount, clip.frameCount, clip.fps, clip.loop ? "true" : "false",
        clip.bboxMin.x, clip.bboxMin.y, clip.bboxMin.z, clip.bboxMax.x, clip.bboxMax.y, clip.bboxMax.z,
        clip.hasNormals() ? "true" : "false", clip.payloadBytes());
    j << buf;
    return j.good();
}

VatBakedData clothVatToTextureData(const ClothVatClip& clip) {
    VatBakedData d;
    if (!clip.valid()) return d;
    d.vertexCount = clip.vertexCount;
    d.frameCount = clip.frameCount;
    d.fps = clip.fps;
    d.bboxMin = clip.bboxMin;
    d.bboxMax = clip.bboxMax;
    const size_t n = static_cast<size_t>(clip.vertexCount) * static_cast<size_t>(clip.frameCount);
    d.posHiRGBA.assign(n * 4, 255);
    d.posLoRGBA.assign(n * 4, 255);
    d.normalRGBA.assign(n * 4, 255);
    for (size_t i = 0; i < n; ++i) {
        for (size_t ch = 0; ch < 3; ++ch) {
            const uint16_t q = clip.posQ[i * 3 + ch];
            d.posHiRGBA[i * 4 + ch] = static_cast<uint8_t>(q >> 8);
            d.posLoRGBA[i * 4 + ch] = static_cast<uint8_t>(q & 0xFF);
            d.normalRGBA[i * 4 + ch] = clip.hasNormals() ? clip.normalQ[i * 3 + ch] : 128;
        }
    }
    return d;
}


// ---------------------------------------------------------------------------
// Player
// ---------------------------------------------------------------------------
void ClothVatPlayer::setClip(ClothVatClip clip) {
    clip_ = std::move(clip);
    loop_ = clip_.loop;
}

double ClothVatPlayer::duration() const {
    if (!clip_.valid()) return 0.0;
    return loop_ ? double(clip_.frameCount) / clip_.fps : double(clip_.frameCount - 1) / clip_.fps;
}

void ClothVatPlayer::locate(double timeSec, int& f0, int& f1, float& alpha) const {
    f0 = f1 = 0;
    alpha = 0.0f;
    if (!clip_.valid()) return;
    const int F = clip_.frameCount;
    double frameF = std::isfinite(timeSec) ? timeSec * clip_.fps : 0.0;
    if (!std::isfinite(frameF)) frameF = 0.0;
    if (loop_ && F > 1) {
        const double Fd = double(F);
        frameF = std::fmod(frameF, Fd);
        if (frameF < 0.0) frameF += Fd;
        if (frameF >= Fd) frameF = 0.0; // rounding guard
        f0 = std::clamp(static_cast<int>(std::floor(frameF)), 0, F - 1);
        f1 = (f0 + 1) % F;
        alpha = static_cast<float>(frameF - f0);
    } else {
        frameF = std::clamp(frameF, 0.0, double(F - 1));
        f0 = std::clamp(static_cast<int>(std::floor(frameF)), 0, F - 1);
        f1 = std::min(F - 1, f0 + 1);
        alpha = static_cast<float>(frameF - f0);
    }
}

bool ClothVatPlayer::sample(double timeSec, float* outPos, int cap, float* outNrm) const {
    if (!clip_.valid() || !outPos || cap < clip_.vertexCount) return false;
    int f0, f1;
    float a;
    locate(timeSec, f0, f1, a);
    const int V = clip_.vertexCount;
    const mphys::Vec3 span = clip_.bboxMax - clip_.bboxMin;
    const double sx = span.x / kQMax, sy = span.y / kQMax, sz = span.z / kQMax;
    const uint16_t* p0 = clip_.posQ.data() + static_cast<size_t>(f0) * V * 3;
    const uint16_t* p1 = clip_.posQ.data() + static_cast<size_t>(f1) * V * 3;
    const float fa = a, fb = 1.0f - a;
    for (int v = 0; v < V; ++v) {
        const size_t o = static_cast<size_t>(v) * 3;
        const float x0 = static_cast<float>(clip_.bboxMin.x + p0[o + 0] * sx);
        const float y0 = static_cast<float>(clip_.bboxMin.y + p0[o + 1] * sy);
        const float z0 = static_cast<float>(clip_.bboxMin.z + p0[o + 2] * sz);
        const float x1 = static_cast<float>(clip_.bboxMin.x + p1[o + 0] * sx);
        const float y1 = static_cast<float>(clip_.bboxMin.y + p1[o + 1] * sy);
        const float z1 = static_cast<float>(clip_.bboxMin.z + p1[o + 2] * sz);
        outPos[o + 0] = fb * x0 + fa * x1;
        outPos[o + 1] = fb * y0 + fa * y1;
        outPos[o + 2] = fb * z0 + fa * z1;
    }
    if (outNrm && clip_.hasNormals()) {
        const uint8_t* n0 = clip_.normalQ.data() + static_cast<size_t>(f0) * V * 3;
        const uint8_t* n1 = clip_.normalQ.data() + static_cast<size_t>(f1) * V * 3;
        for (int v = 0; v < V; ++v) {
            const size_t o = static_cast<size_t>(v) * 3;
            float nx = fb * (n0[o + 0] / 127.5f - 1.0f) + fa * (n1[o + 0] / 127.5f - 1.0f);
            float ny = fb * (n0[o + 1] / 127.5f - 1.0f) + fa * (n1[o + 1] / 127.5f - 1.0f);
            float nz = fb * (n0[o + 2] / 127.5f - 1.0f) + fa * (n1[o + 2] / 127.5f - 1.0f);
            const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (l > 1e-12f) { nx /= l; ny /= l; nz /= l; } else { nx = 0; ny = 0; nz = 1; }
            outNrm[o + 0] = nx; outNrm[o + 1] = ny; outNrm[o + 2] = nz;
        }
    } else if (outNrm) {
        for (int v = 0; v < V * 3; ++v) outNrm[v] = 0.0f;
    }
    return true;
}

bool ClothVatPlayer::sample(double timeSec, std::vector<mphys::Vec3>& outPos, std::vector<mphys::Vec3>* outNrm) const {
    if (!clip_.valid()) return false;
    const size_t V = static_cast<size_t>(clip_.vertexCount);
    if (outPos.size() != V) outPos.resize(V);
    int f0, f1;
    float a;
    locate(timeSec, f0, f1, a);
    const double fa = a;
    for (int v = 0; v < clip_.vertexCount; ++v) {
        const mphys::Vec3 p0 = decodeClothVatPosition(clip_, f0, v);
        const mphys::Vec3 p1 = decodeClothVatPosition(clip_, f1, v);
        outPos[static_cast<size_t>(v)] = p0 + (p1 - p0) * fa;
    }
    if (outNrm) {
        if (outNrm->size() != V) outNrm->resize(V);
        for (int v = 0; v < clip_.vertexCount; ++v) {
            if (!clip_.hasNormals()) { (*outNrm)[static_cast<size_t>(v)] = {0, 0, 1}; continue; }
            const mphys::Vec3 n0 = decodeClothVatNormal(clip_, f0, v);
            const mphys::Vec3 n1 = decodeClothVatNormal(clip_, f1, v);
            (*outNrm)[static_cast<size_t>(v)] = safeNormal(n0 + (n1 - n0) * fa);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Dense scarf bake
// ---------------------------------------------------------------------------
namespace {

// Hanging scarf pinned along its top edge, driven by a periodic gusty wind.
void setupScarf(mphys::Cloth3DSim& cloth, int rows, int cols, float spacing, const mphys::Vec3& anchor) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const float x = static_cast<float>(anchor.x) + (static_cast<float>(c) - 0.5f * static_cast<float>(cols - 1)) * spacing;
            const float y = static_cast<float>(anchor.y) - static_cast<float>(r) * spacing;
            cloth.setVertexPosition(r * cols + c, x, y, static_cast<float>(anchor.z));
        }
    }
}

mphys::ClothWindFieldFn scarfWind(float windSpeed, double period) {
    const float w = windSpeed;
    const float om = static_cast<float>(2.0 * 3.14159265358979323846 / period);
    return [w, om](float x, float y, float z, float t, float& wx, float& wy, float& wz) {
        const float ph = om * t;
        const float gust = 0.75f + 0.25f * std::sin(ph);
        wx = 0.35f * w * std::sin(0.5f * ph + 1.3f * y) ;
        wy = 0.15f * w * std::sin(ph + 0.7f * x);
        wz = w * gust * (1.0f + 0.12f * std::sin(2.0f * ph + 2.1f * x + 1.7f * y)) + 0.0f * z;
    };
}

} // namespace

DenseScarfBakeResult bakeDenseScarfVat(const DenseScarfBakeDesc& d) {
    using clock = std::chrono::steady_clock;
    DenseScarfBakeResult res;
    const int rows = std::max(2, d.rows);
    const int cols = std::max(2, d.cols);
    const int N = std::max(2, d.frameCount);
    const double fps = (d.fps > 0.0) ? d.fps : 30.0;
    const int B = (d.closeLoop) ? std::clamp(d.blendFrames, 0, N - 1) : 0;
    const float spacing = d.length / static_cast<float>(rows - 1);

    mphys::Cloth3DConfig cfg;
    cfg.rows = rows;
    cfg.cols = cols;
    cfg.spacing = spacing;
    cfg.pinTopRow = true;
    cfg.enableCapsule = false;
    cfg.enableLRA = true;
    cfg.lraMaxStretchRatio = 1.03f;
    cfg.enableSelfCollision = false;
    cfg.substeps = std::max(1, d.substeps);
    cfg.iterations = std::max(1, d.iterations);
    cfg.damping = 0.992f;
    cfg.massPerVertex = 0.004f;
    cfg.windX = 0.0f;
    cfg.windZ = 0.0f;
    mphys::Cloth3DSim cloth(cfg, mphys::Capsule3Df{});
    const mphys::Vec3 anchor{0.0, 1.6, 0.0};
    setupScarf(cloth, rows, cols, spacing, anchor);
    const double period = double(N) / fps; // clip length = one wind period
    cloth.setWindField(scarfWind(d.windSpeed, period));

    const float dt = static_cast<float>(1.0 / 60.0);
    const double stepsPerFrame = 60.0 / fps;
    auto t0 = clock::now();
    // Advance simulation by one recorded frame interval using 60 Hz sub-steps (accumulator).
    double acc = 0.0;
    auto advanceFrame = [&]() {
        acc += stepsPerFrame;
        while (acc >= 1.0 - 1e-9) {
            cloth.step(dt);
            acc -= 1.0;
        }
    };
    for (int i = 0; i < std::max(0, d.warmupFrames); ++i) advanceFrame();

    // Pre-roll B frames (the motion leading into the loop start), then the clip.
    // pre[j] is B - j frames before rec[0]; pre[B-1] is the simulated predecessor of rec[0].
    std::vector<std::vector<mphys::Vec3>> pre, rec;
    for (int i = 0; i < B; ++i) { pre.push_back(clothPositions(cloth)); advanceFrame(); }
    for (int i = 0; i < N; ++i) {
        if (i > 0) advanceFrame();
        rec.push_back(clothPositions(cloth));
    }
    auto t1 = clock::now();
    res.simSeconds = std::chrono::duration<double>(t1 - t0).count();

    // Loop closure: the predecessor of rec[0] is pre[B-1]. Blend tail frame rec[N-B+j]
    // toward pre[j] with a smoothstep weight reaching 1 at j = B-1, so rec[N-1] becomes
    // pre[B-1] and the wrap back to rec[0] is one ordinary simulation step.
    if (B > 0) {
        for (int j = 0; j < B; ++j) {
            const double w = double(j + 1) / double(B); // j=B-1 -> 1
            const double ws = smoothstep01(w);
            auto& dst = rec[static_cast<size_t>(N - B + j)];
            const auto& tgt = pre[static_cast<size_t>(j)];
            for (size_t v = 0; v < dst.size(); ++v) dst[v] = dst[v] + (tgt[v] - dst[v]) * ws;
        }
    }

    ClothVatBaker baker;
    baker.begin(rows, cols, fps, d.bakeNormals);
    for (auto& f : rec) {
        for (const auto& p : f)
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) res.finite = false;
        baker.addFrame(f);
    }
    res.clip = baker.bake(true);
    res.sourceFrames = std::move(rec);
    if (d.bakeNormals) {
        res.sourceNormals.resize(res.sourceFrames.size());
        for (size_t i = 0; i < res.sourceFrames.size(); ++i) {
            res.sourceNormals[i].resize(static_cast<size_t>(rows * cols));
            computeClothGridNormals(rows, cols, res.sourceFrames[i].data(), res.sourceNormals[i].data());
        }
    }
    auto t2 = clock::now();
    res.bakeSeconds = std::chrono::duration<double>(t2 - t1).count();
    return res;
}


// ---------------------------------------------------------------------------
// 3-tier LOD
// ---------------------------------------------------------------------------
const char* clothLodTierName(ClothLodTier t) {
    switch (t) {
        case ClothLodTier::RealTimeHigh: return "RealTimeHigh";
        case ClothLodTier::BakedVAT: return "BakedVAT";
        case ClothLodTier::RealTimeLow: return "RealTimeLow";
    }
    return "Unknown";
}

ClothLodTier clothLodForDevice(ClothDeviceTier d) {
    switch (d) {
        case ClothDeviceTier::High: return ClothLodTier::RealTimeHigh;
        case ClothDeviceTier::Mid: return ClothLodTier::BakedVAT;
        case ClothDeviceTier::Low: return ClothLodTier::RealTimeLow;
    }
    return ClothLodTier::BakedVAT;
}

ClothLodTier clothLodForBudget(float budgetMs, float hi, float vat, float lo) {
    if (budgetMs >= hi) return ClothLodTier::RealTimeHigh;
    if (budgetMs >= vat) return ClothLodTier::BakedVAT;
    (void)lo;
    return ClothLodTier::RealTimeLow;
}

namespace {
mphys::Vec3 bilinearGrid(const std::vector<mphys::Vec3>& g, int rows, int cols, double fr, double fc) {
    fr = std::clamp(fr, 0.0, double(rows - 1));
    fc = std::clamp(fc, 0.0, double(cols - 1));
    const int r0 = std::min(static_cast<int>(fr), rows - 1);
    const int c0 = std::min(static_cast<int>(fc), cols - 1);
    const int r1 = std::min(r0 + 1, rows - 1);
    const int c1 = std::min(c0 + 1, cols - 1);
    const double ar = fr - r0, ac = fc - c0;
    const mphys::Vec3& a = g[static_cast<size_t>(r0 * cols + c0)];
    const mphys::Vec3& b = g[static_cast<size_t>(r0 * cols + c1)];
    const mphys::Vec3& c = g[static_cast<size_t>(r1 * cols + c0)];
    const mphys::Vec3& d = g[static_cast<size_t>(r1 * cols + c1)];
    const mphys::Vec3 top = a + (b - a) * ac;
    const mphys::Vec3 bot = c + (d - c) * ac;
    return top + (bot - top) * ar;
}
} // namespace

ClothLodSwitcher::ClothLodSwitcher(const ClothLodConfig& cfg, ClothVatClip vatClip) : cfg_(cfg) {
    cfg_.denseRows = std::max(2, cfg_.denseRows);
    cfg_.denseCols = std::max(2, cfg_.denseCols);
    highRows_ = std::clamp(cfg_.highRows, 2, cfg_.denseRows);
    highCols_ = std::clamp(cfg_.highCols, 2, cfg_.denseCols);
    const float spacing = cfg_.length / static_cast<float>(cfg_.denseRows - 1);
    cfg_.width = spacing * static_cast<float>(cfg_.denseCols - 1);

    mphys::Cloth3DConfig hc;
    hc.rows = highRows_;
    hc.cols = highCols_;
    hc.spacing = cfg_.length / static_cast<float>(highRows_ - 1);
    hc.pinTopRow = true;
    hc.enableCapsule = false;
    hc.enableLRA = true;
    hc.lraMaxStretchRatio = 1.03f;
    hc.substeps = 4;
    hc.iterations = 3;
    hc.damping = 0.992f;
    hc.massPerVertex = 0.004f * (float(cfg_.denseRows * cfg_.denseCols) / float(highRows_ * highCols_));
    hc.windX = 0;
    hc.windZ = 0;
    high_ = std::make_unique<mphys::Cloth3DSim>(hc, mphys::Capsule3Df{});
    setupScarf(*high_, highRows_, highCols_, hc.spacing, {cfg_.anchor.x, cfg_.anchor.y, cfg_.anchor.z});
    const double period = player_.duration() > 0 ? 0.8 : 0.8;
    high_->setWindField(scarfWind(cfg_.windSpeed, period));

    mphys::SpringChainConfig sc;
    sc.numSegments = std::max(1, cfg_.chainNodes - 1);
    sc.segmentLength = double(cfg_.length) / sc.numSegments;
    sc.pinRoot = true;
    sc.damping = 0.985;
    sc.constraintIterations = 6;
    sc.wind = {0.0, 0.0, double(cfg_.windSpeed) * 0.35};
    chain_ = mphys::SpringChainSim(sc, {cfg_.anchor.x, cfg_.anchor.y, cfg_.anchor.z}, {0.0, -1.0, 0.0});

    if (vatClip.valid()) player_.setClip(std::move(vatClip));

    const size_t V = static_cast<size_t>(cfg_.denseRows) * static_cast<size_t>(cfg_.denseCols);
    display_.assign(V, {});
    displayN_.assign(V, {0, 0, 1});
    tierOut_.assign(V, {});
    fromOut_.assign(V, {});
    snapshot_.assign(V, {});
    vatScratch_.assign(V, {});
    targetBuf_.assign(V, {});
    transDur_ = 0.0f;
    transT_ = 0.0f;
    compose();
}

float ClothLodSwitcher::transitionAlpha() const {
    if (transDur_ <= 0.0f) return 1.0f;
    return static_cast<float>(smoothstep01(double(transT_) / double(transDur_)));
}

void ClothLodSwitcher::upsampleHigh() {
    const auto& p = high_->particles();
    const size_t hn = static_cast<size_t>(highRows_) * static_cast<size_t>(highCols_);
    if (vatScratch_.size() < hn) return; // scratch is dense-sized, always >= high
    for (int r = 0; r < highRows_; ++r)
        for (int c = 0; c < highCols_; ++c) {
            const size_t i = static_cast<size_t>(r * highCols_ + c);
            vatScratch_[i] = {p.px[i], p.py[i], p.pz[i]};
        }
    const int R = cfg_.denseRows, C = cfg_.denseCols;
    for (int r = 0; r < R; ++r) {
        const double fr = double(r) / double(R - 1) * double(highRows_ - 1);
        for (int c = 0; c < C; ++c) {
            const double fc = double(c) / double(C - 1) * double(highCols_ - 1);
            tierOut_[static_cast<size_t>(r * C + c)] = bilinearGrid(vatScratch_, highRows_, highCols_, fr, fc);
        }
    }
}

void ClothLodSwitcher::skinChain() {
    const auto& nodes = chain_.positions();
    const int M = static_cast<int>(nodes.size());
    const int R = cfg_.denseRows, C = cfg_.denseCols;
    if (M < 2) return;
    for (int r = 0; r < R; ++r) {
        const double u = double(r) / double(R - 1) * double(M - 1);
        const int i0 = std::clamp(static_cast<int>(u), 0, M - 1);
        const int i1 = std::min(M - 1, i0 + 1);
        const double a = u - i0;
        const mphys::Vec3 center = nodes[static_cast<size_t>(i0)] + (nodes[static_cast<size_t>(i1)] - nodes[static_cast<size_t>(i0)]) * a;
        const int t0 = std::max(0, i0 - 1), t1 = std::min(M - 1, i1 + 1);
        mphys::Vec3 tangent = nodes[static_cast<size_t>(t1)] - nodes[static_cast<size_t>(t0)];
        tangent = safeNormal(tangent);
        // Width axis perpendicular to tangent, preferring world +X.
        mphys::Vec3 side = mphys::Vec3{1, 0, 0} - tangent * tangent.x;
        if (side.len() < 1e-6) side = mphys::Vec3{0, 0, 1} - tangent * tangent.z;
        side = safeNormal(side);
        for (int c = 0; c < C; ++c) {
            const double off = (double(c) / double(C - 1) - 0.5) * double(cfg_.width);
            tierOut_[static_cast<size_t>(r * C + c)] = center + side * off;
        }
    }
}

void ClothLodSwitcher::evaluateTier(ClothLodTier t, std::vector<mphys::Vec3>& out) {
    if (t == ClothLodTier::BakedVAT && !player_.ready()) t = ClothLodTier::RealTimeLow;
    if (t == ClothLodTier::RealTimeHigh) {
        upsampleHigh();
    } else if (t == ClothLodTier::BakedVAT) {
        player_.sample(vatTime_, vatScratch_);
        tierOut_ = vatScratch_; // same size, no alloc
    } else {
        skinChain();
    }
    if (&out != &tierOut_) out = tierOut_;
}

void ClothLodSwitcher::compose() {
    evaluateTier(target_, tierOut_);
    targetBuf_ = tierOut_;
    const float a = transitionAlpha();
    if (a >= 1.0f || transDur_ <= 0.0f) {
        display_ = targetBuf_;
    } else {
        if (fromSnapshot_) fromOut_ = snapshot_;
        else { evaluateTier(fromTier_, fromOut_); fromOut_ = tierOut_; }
        const double w = a;
        for (size_t i = 0; i < display_.size(); ++i) display_[i] = fromOut_[i] + (targetBuf_[i] - fromOut_[i]) * w;
    }
    computeClothGridNormals(cfg_.denseRows, cfg_.denseCols, display_.data(), displayN_.data());
}

void ClothLodSwitcher::setTier(ClothLodTier t, double* jumpOut) {
    if (t == ClothLodTier::BakedVAT && !player_.ready()) t = ClothLodTier::RealTimeLow;
    if (t == target_ && !inTransition()) {
        if (jumpOut) *jumpOut = 0.0;
        return;
    }
    // Snapshot the currently displayed mesh so the blend starts exactly from what is on screen.
    snapshot_ = display_;
    fromSnapshot_ = true;
    fromTier_ = target_;
    target_ = t;
    transDur_ = std::max(0.0f, cfg_.transitionSeconds);
    transT_ = 0.0f;
    if (transDur_ <= 0.0f) {
        fromSnapshot_ = false;
        compose();
    } else {
        compose();
    }
    if (jumpOut) {
        double mx = 0.0;
        for (size_t i = 0; i < display_.size(); ++i) mx = std::max(mx, (display_[i] - snapshot_[i]).len());
        *jumpOut = mx;
    }
}

void ClothLodSwitcher::update(float dt) {
    if (!std::isfinite(dt) || dt <= 0.0f) return;
    time_ += dt;
    vatTime_ += dt;
    high_->step(dt);
    // Gentle periodic sway for the far chain.
    const double ph = 2.0 * 3.14159265358979323846 * time_ / 0.8;
    chain_.setWind({0.6 * cfg_.windSpeed * 0.08 * std::sin(0.5 * ph), 0.0, cfg_.windSpeed * 0.35 * (0.75 + 0.25 * std::sin(ph))});
    chain_.step(dt, 2);

    if (transT_ < transDur_) {
        transT_ = std::min(transDur_, transT_ + dt);
        if (transT_ >= transDur_) fromSnapshot_ = false;
    }
    compose();
}


} // namespace mphys_ext
