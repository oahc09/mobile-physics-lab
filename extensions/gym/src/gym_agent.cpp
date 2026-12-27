// physics_gym agent surface: doctor / inspect / run / report / guard.
// Coarse-grained, JSON-first entry points for Coding Agents that tune
// declarative theme_schema configs (and built-in gym scenes) against hard
// numeric metrics plus a 5-frame contact sheet.
#include "mphys_ext/gym/gym_agent.hpp"

#include "mphys_ext/gym/physics_gym.hpp"
#include "mphys_ext/gym/json_lite.hpp"
#include "mphys_ext/gym/soft_raster.hpp"
#if !defined(MPHYS_HAVE_THEME_SCHEMA)
#define MPHYS_HAVE_THEME_SCHEMA 0
#endif
#if MPHYS_HAVE_THEME_SCHEMA
#include "mphys_ext/theme_schema/mphys_theme_schema.hpp"
#endif
#include "mphys/theme_rigid2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace mphys_gym {
namespace agent {

namespace {

#if MPHYS_HAVE_THEME_SCHEMA
using mphys_theme::ThemeConfig;
using mphys_theme::ThemeBodyDesc;
using mphys_theme::ThemeMotion;
#endif

// ------------------------------------------------------------------ fs utils
bool readFile(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool writeFile(const std::string& path, const std::string& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(f);
}

bool isDir(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
bool isFile(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

void makeDir(const std::string& dir) {
    std::string cur;
    for (size_t i = 0; i <= dir.size(); ++i) {
        if (i == dir.size() || dir[i] == '/') {
            if (!cur.empty() && cur != "/") ::mkdir(cur.c_str(), 0755);
        }
        if (i < dir.size()) cur.push_back(dir[i]);
    }
}

std::string dirOf(const std::string& p) {
    const size_t s = p.find_last_of('/');
    if (s == std::string::npos) return ".";
    if (s == 0) return "/";
    return p.substr(0, s);
}
std::string baseOf(const std::string& p) {
    const size_t s = p.find_last_of('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}
std::string joinPath(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    if (!b.empty() && b[0] == '/') return b;
    return a.back() == '/' ? a + b : a + "/" + b;
}

std::string absPath(const std::string& p) {
    char buf[4096];
    if (::realpath(p.c_str(), buf)) return buf;
    if (!p.empty() && p[0] == '/') return p;
    char cwd[4096];
    if (::getcwd(cwd, sizeof(cwd))) return joinPath(cwd, p);
    return p;
}

bool copyFile(const std::string& from, const std::string& to) {
    std::string d;
    if (!readFile(from, d)) return false;
    return writeFile(to, d);
}

std::vector<std::string> listDir(const std::string& dir) {
    std::vector<std::string> out;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return out;
    while (struct dirent* e = ::readdir(d)) {
        std::string n = e->d_name;
        if (n == "." || n == "..") continue;
        out.push_back(n);
    }
    ::closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

bool endsWith(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// ------------------------------------------------------------------ json utils
std::string fmt(double v, int prec = 5) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    std::string s = buf;
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    if (s == "-0") s = "0";
    return s;
}
double roundTo(double v, double scale) {
    if (!std::isfinite(v)) return 0.0;
    return std::round(v * scale) / scale;
}
Json num(double v) { return Json::makeNumber(std::isfinite(v) ? v : 0.0); }
Json str(const std::string& s) { return Json::makeString(s); }
Json boolean(bool b) { return Json::makeBool(b); }
#if MPHYS_HAVE_THEME_SCHEMA
Json arr2(double a, double b) {
    Json j = Json::makeArray();
    j.push(num(roundTo(a, 1e6)));
    j.push(num(roundTo(b, 1e6)));
    return j;
}
Json arr4(double a, double b, double c, double d) {
    Json j = Json::makeArray();
    j.push(num(roundTo(a, 1e6)));
    j.push(num(roundTo(b, 1e6)));
    j.push(num(roundTo(c, 1e6)));
    j.push(num(roundTo(d, 1e6)));
    return j;
}
#endif

void printJson(const Json& j) { std::cout << j.dump(true) << "\n"; }

Json failJson(const std::string& cmd, const std::string& msg, int code = 1) {
    Json e = Json::makeObject();
    e.set("tool", str("physics_gym"));
    e.set("command", str(cmd));
    e.set("ok", boolean(false));
    e.set("error", str(msg));
    e.set("exit_code", num(code));
    return e;
}

#if MPHYS_HAVE_THEME_SCHEMA
const char* shapeName(mphys::ShapeType2D s) {
    switch (s) {
        case mphys::ShapeType2D::Circle: return "circle";
        case mphys::ShapeType2D::RoundedRect: return "roundedRect";
        default: return "box";
    }
}
#endif

// ------------------------------------------------------------------ repo discovery

bool looksLikeRepo(const std::string& d) {
    // Require the theme samples plus a source marker so a build tree that merely
    // contains extensions/ and samples/ is never mistaken for the repository root.
    return isFile(joinPath(d, "samples/themes/lockscreen_badges.json")) && isFile(joinPath(d, "CMakeLists.txt"));
}

std::string findRepoRoot(const std::string& explicitRoot, const std::string& exePath) {
    if (!explicitRoot.empty()) return looksLikeRepo(explicitRoot) ? absPath(explicitRoot) : std::string();
    if (const char* env = std::getenv("MPHYS_REPO_ROOT")) {
        if (looksLikeRepo(env)) return absPath(env);
    }
    std::vector<std::string> starts;
    char cwd[4096];
    if (::getcwd(cwd, sizeof(cwd))) starts.push_back(cwd);
#ifdef MPHYS_SOURCE_DIR
    starts.push_back(MPHYS_SOURCE_DIR);
#endif
    if (exePath.find('/') != std::string::npos) starts.push_back(dirOf(absPath(exePath)));
    for (auto s : starts) {
        for (int depth = 0; depth < 8 && !s.empty(); ++depth) {
            if (looksLikeRepo(s)) return absPath(s);
            const std::string parent = dirOf(s);
            if (parent == s) break;
            s = parent;
        }
    }
    return std::string();
}

// ------------------------------------------------------------------ PNG decode (stored or zlib streams written by soft_raster)
struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
};

uint32_t be32(const std::vector<uint8_t>& d, size_t o) {
    return (uint32_t(d[o]) << 24) | (uint32_t(d[o + 1]) << 16) | (uint32_t(d[o + 2]) << 8) | uint32_t(d[o + 3]);
}

// Minimal inflate supporting stored, fixed and dynamic Huffman blocks.
struct BitReader {
    const std::vector<uint8_t>& d;
    size_t pos;
    uint32_t bitbuf = 0;
    int bitcnt = 0;
    bool ok = true;
    BitReader(const std::vector<uint8_t>& data, size_t p) : d(data), pos(p) {}
    int bits(int n) {
        while (bitcnt < n) {
            if (pos >= d.size()) { ok = false; return 0; }
            bitbuf |= uint32_t(d[pos++]) << bitcnt;
            bitcnt += 8;
        }
        int v = int(bitbuf & ((1u << n) - 1));
        bitbuf >>= n;
        bitcnt -= n;
        return v;
    }
    void alignByte() { bitbuf = 0; bitcnt = 0; }
};

struct Huff {
    std::vector<int> counts = std::vector<int>(16, 0);
    std::vector<int> symbols;
    void build(const std::vector<int>& lengths) {
        counts.assign(16, 0);
        for (int l : lengths) counts[static_cast<size_t>(l)]++;
        counts[0] = 0;
        std::vector<int> offs(16, 0);
        for (int i = 1; i < 15; ++i) offs[static_cast<size_t>(i + 1)] = offs[static_cast<size_t>(i)] + counts[static_cast<size_t>(i)];
        symbols.assign(lengths.size(), 0);
        for (size_t s = 0; s < lengths.size(); ++s)
            if (lengths[s]) symbols[static_cast<size_t>(offs[static_cast<size_t>(lengths[s])]++)] = int(s);
    }
    int decode(BitReader& br) const {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len <= 15; ++len) {
            code |= br.bits(1);
            const int count = counts[static_cast<size_t>(len)];
            if (code - first < count) return symbols[static_cast<size_t>(index + (code - first))];
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        br.ok = false;
        return -1;
    }
};

bool inflateZlib(const std::vector<uint8_t>& z, std::vector<uint8_t>& out) {
    if (z.size() < 2) return false;
    BitReader br(z, 2);
    static const int lenBase[29] = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
    static const int lenExtra[29] = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
    static const int distBase[30] = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
    static const int distExtra[30] = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
    for (;;) {
        const int last = br.bits(1);
        const int type = br.bits(2);
        if (!br.ok) return false;
        if (type == 0) {
            br.alignByte();
            if (br.pos + 4 > z.size()) return false;
            const size_t n = size_t(z[br.pos]) | (size_t(z[br.pos + 1]) << 8);
            br.pos += 4;
            if (br.pos + n > z.size()) return false;
            out.insert(out.end(), z.begin() + std::ptrdiff_t(br.pos), z.begin() + std::ptrdiff_t(br.pos + n));
            br.pos += n;
        } else if (type == 1 || type == 2) {
            Huff lit, dist;
            if (type == 1) {
                std::vector<int> ll(288), dl(30, 5);
                for (int i = 0; i < 144; ++i) ll[size_t(i)] = 8;
                for (int i = 144; i < 256; ++i) ll[size_t(i)] = 9;
                for (int i = 256; i < 280; ++i) ll[size_t(i)] = 7;
                for (int i = 280; i < 288; ++i) ll[size_t(i)] = 8;
                lit.build(ll);
                dist.build(dl);
            } else {
                const int hlit = br.bits(5) + 257, hdist = br.bits(5) + 1, hclen = br.bits(4) + 4;
                static const int order[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
                std::vector<int> cl(19, 0);
                for (int i = 0; i < hclen; ++i) cl[size_t(order[i])] = br.bits(3);
                Huff ch;
                ch.build(cl);
                std::vector<int> lens;
                while (int(lens.size()) < hlit + hdist) {
                    const int s = ch.decode(br);
                    if (!br.ok || s < 0) return false;
                    if (s < 16) lens.push_back(s);
                    else if (s == 16) {
                        if (lens.empty()) return false;
                        const int r = br.bits(2) + 3, prev = lens.back();
                        for (int k = 0; k < r; ++k) lens.push_back(prev);
                    } else if (s == 17) {
                        const int r = br.bits(3) + 3;
                        for (int k = 0; k < r; ++k) lens.push_back(0);
                    } else {
                        const int r = br.bits(7) + 11;
                        for (int k = 0; k < r; ++k) lens.push_back(0);
                    }
                }
                if (int(lens.size()) != hlit + hdist) return false;
                lit.build(std::vector<int>(lens.begin(), lens.begin() + hlit));
                dist.build(std::vector<int>(lens.begin() + hlit, lens.end()));
            }
            for (;;) {
                const int s = lit.decode(br);
                if (!br.ok || s < 0) return false;
                if (s < 256) { out.push_back(uint8_t(s)); continue; }
                if (s == 256) break;
                const int li = s - 257;
                if (li >= 29) return false;
                const int len = lenBase[li] + br.bits(lenExtra[li]);
                const int ds = dist.decode(br);
                if (!br.ok || ds < 0 || ds >= 30) return false;
                const size_t dd = size_t(distBase[ds] + br.bits(distExtra[ds]));
                if (dd > out.size()) return false;
                for (int k = 0; k < len; ++k) out.push_back(out[out.size() - dd]);
            }
        } else {
            return false;
        }
        if (last) break;
    }
    return true;
}

int paeth(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    return pb <= pc ? b : c;
}

bool readPng(const std::string& path, Image& img, std::string& err) {
    std::string data;
    if (!readFile(path, data)) { err = "cannot read PNG '" + path + "'"; return false; }
    std::vector<uint8_t> d(data.begin(), data.end());
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (d.size() < 8 || std::memcmp(d.data(), sig, 8) != 0) { err = "'" + path + "' is not a PNG"; return false; }
    size_t o = 8;
    int w = 0, h = 0, depth = 0, ctype = 0, interlace = 0;
    std::vector<uint8_t> idat;
    while (o + 8 <= d.size()) {
        const uint32_t len = be32(d, o);
        const std::string type(reinterpret_cast<const char*>(&d[o + 4]), 4);
        if (o + 12 + len > d.size()) { err = "truncated PNG '" + path + "'"; return false; }
        if (type == "IHDR") {
            w = int(be32(d, o + 8)); h = int(be32(d, o + 12));
            depth = d[o + 16]; ctype = d[o + 17]; interlace = d[o + 20];
        } else if (type == "IDAT") {
            idat.insert(idat.end(), d.begin() + std::ptrdiff_t(o + 8), d.begin() + std::ptrdiff_t(o + 8 + len));
        } else if (type == "IEND") break;
        o += 12 + len;
    }
    if (depth != 8 || interlace != 0 || (ctype != 2 && ctype != 6)) {
        err = "unsupported PNG format in '" + path + "' (need 8-bit RGB/RGBA, non-interlaced)";
        return false;
    }
    // Reject non-positive or absurd dimensions before allocating pixel buffers.
    constexpr int kMaxPngDim = 16384;
    if (w <= 0 || h <= 0 || w > kMaxPngDim || h > kMaxPngDim) {
        err = "invalid PNG dimensions in '" + path + "'";
        return false;
    }
    {
        const size_t pixels = size_t(w) * size_t(h);
        if (pixels / size_t(w) != size_t(h) || pixels > size_t(kMaxPngDim) * size_t(kMaxPngDim)) {
            err = "PNG pixel count overflow in '" + path + "'";
            return false;
        }
    }
    std::vector<uint8_t> raw;
    if (!inflateZlib(idat, raw)) { err = "cannot inflate PNG '" + path + "'"; return false; }
    const int bpp = ctype == 2 ? 3 : 4;
    const size_t stride = size_t(w) * size_t(bpp);
    if (raw.size() < size_t(h) * (stride + 1)) { err = "PNG data too short '" + path + "'"; return false; }
    std::vector<uint8_t> prev(stride, 0), cur(stride, 0);
    img.w = w; img.h = h; img.rgb.assign(size_t(w) * size_t(h) * 3, 0);
    for (int y = 0; y < h; ++y) {
        const size_t row = size_t(y) * (stride + 1);
        const int ft = raw[row];
        if (ft < 0 || ft > 4) { err = "invalid PNG filter type in '" + path + "'"; return false; }
        for (size_t i = 0; i < stride; ++i) {
            const int x = raw[row + 1 + i];
            const int a = i >= size_t(bpp) ? cur[i - size_t(bpp)] : 0;
            const int b = prev[i];
            const int c = i >= size_t(bpp) ? prev[i - size_t(bpp)] : 0;
            int v = x;
            if (ft == 1) v = x + a;
            else if (ft == 2) v = x + b;
            else if (ft == 3) v = x + (a + b) / 2;
            else if (ft == 4) v = x + paeth(a, b, c);
            cur[i] = uint8_t(v & 0xFF);
        }
        for (int x = 0; x < w; ++x) {
            for (int k = 0; k < 3; ++k)
                img.rgb[(size_t(y) * size_t(w) + size_t(x)) * 3 + size_t(k)] = cur[size_t(x) * size_t(bpp) + size_t(k)];
        }
        prev = cur;
    }
    return true;
}

void blitImage(Canvas& dst, const Image& src, int dx, int dy) {
    for (int y = 0; y < src.h; ++y) {
        for (int x = 0; x < src.w; ++x) {
            const size_t i = (size_t(y) * size_t(src.w) + size_t(x)) * 3;
            dst.setPixel(dx + x, dy + y, RGB{src.rgb[i], src.rgb[i + 1], src.rgb[i + 2]});
        }
    }
}

std::string base64(const std::string& in) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    while (i + 2 < in.size()) {
        const uint32_t v = (uint8_t(in[i]) << 16) | (uint8_t(in[i + 1]) << 8) | uint8_t(in[i + 2]);
        out.push_back(tbl[(v >> 18) & 63]); out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]); out.push_back(tbl[v & 63]);
        i += 3;
    }
    if (i < in.size()) {
        uint32_t v = uint8_t(in[i]) << 16;
        const bool two = i + 1 < in.size();
        if (two) v |= uint8_t(in[i + 1]) << 8;
        out.push_back(tbl[(v >> 18) & 63]); out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(two ? tbl[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

std::string htmlEscape(const std::string& s) {
    std::string o;
    for (char c : s) {
        switch (c) {
            case '&': o += "&amp;"; break;
            case '<': o += "&lt;"; break;
            case '>': o += "&gt;"; break;
            case '"': o += "&quot;"; break;
            default: o.push_back(c);
        }
    }
    return o;
}

// ------------------------------------------------------------------ theme audit
struct Audit {
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};

#if MPHYS_HAVE_THEME_SCHEMA
struct Box2 {
    double minX, minY, maxX, maxY;
};

void bodyHalfExtents(const ThemeBodyDesc& b, double& ex, double& ey) {
    if (b.shape == mphys::ShapeType2D::Circle) { ex = ey = b.radius; return; }
    const double c = std::fabs(std::cos(b.angle)), s = std::fabs(std::sin(b.angle));
    const double hx = 0.5 * b.width, hy = 0.5 * b.height;
    ex = c * hx + s * hy;
    ey = s * hx + c * hy;
}

Box2 bodyBox(const ThemeBodyDesc& b) {
    double ex, ey;
    bodyHalfExtents(b, ex, ey);
    return {b.x - ex, b.y - ey, b.x + ex, b.y + ey};
}

double overlapArea(const Box2& a, const Box2& b) {
    const double w = std::min(a.maxX, b.maxX) - std::max(a.minX, b.minX);
    const double h = std::min(a.maxY, b.maxY) - std::max(a.minY, b.minY);
    return (w > 0 && h > 0) ? w * h : 0.0;
}

double bodyMass(const ThemeBodyDesc& b) {
    if (b.hasMass) return b.mass;
    return b.density * mphys_theme::themeBodyArea(b);
}

Audit auditTheme(const ThemeConfig& cfg) {
    Audit a;
    const double W = cfg.world.width, H = cfg.world.height;
    for (size_t i = 0; i < cfg.bodies.size(); ++i) {
        const auto& b = cfg.bodies[i];
        const Box2 bb = bodyBox(b);
        const std::string who = "bodies[" + std::to_string(i) + "] '" + b.id + "'";
        if (bb.minX < -1e-6 || bb.maxX > W + 1e-6 || bb.minY < -1e-6 || bb.maxY > H + 1e-6) {
            a.warnings.push_back("out_of_bounds: " + who + " initial AABB [" + fmt(bb.minX, 3) + ", " + fmt(bb.minY, 3) +
                                 ", " + fmt(bb.maxX, 3) + ", " + fmt(bb.maxY, 3) + "] extends outside world [0, 0, " +
                                 fmt(W, 3) + ", " + fmt(H, 3) + "]");
        }
        for (size_t j = 0; j < cfg.avoidance.size(); ++j) {
            const auto& r = cfg.avoidance[j];
            if (!r.enabled) continue;
            const Box2 rb{r.cx - r.halfW, r.cy - r.halfH, r.cx + r.halfW, r.cy + r.halfH};
            if (b.motion != ThemeMotion::Static && overlapArea(bb, rb) > 1e-6) {
                a.warnings.push_back("avoidance_overlap: " + who + " starts inside avoidance region '" + r.id + "'");
            }
        }
        for (size_t j = i + 1; j < cfg.bodies.size(); ++j) {
            const auto& o = cfg.bodies[j];
            if (b.motion == ThemeMotion::Static && o.motion == ThemeMotion::Static) continue;
            if (overlapArea(bb, bodyBox(o)) > 1e-6) {
                a.warnings.push_back("initial_overlap: " + who + " overlaps bodies[" + std::to_string(j) + "] '" + o.id + "' (AABB)");
            }
        }
    }
    for (size_t j = 0; j < cfg.avoidance.size(); ++j) {
        const auto& r = cfg.avoidance[j];
        if (r.cx + r.halfW < 0 || r.cx - r.halfW > W || r.cy + r.halfH < 0 || r.cy - r.halfH > H)
            a.warnings.push_back("avoidance_outside: avoidance[" + std::to_string(j) + "] '" + r.id + "' lies outside the world");
    }
    const auto& s = cfg.world.sleep;
    if (!s.enabled) a.warnings.push_back("sleep_degenerate: world.sleep.enabled is false; bodies never sleep, idle themes keep stepping");
    if (s.enabled && (s.linearThreshold <= 0.0 || s.angularThreshold <= 0.0))
        a.warnings.push_back("sleep_degenerate: sleep velocity thresholds are zero; bodies may never be classified as sleeping");
    if (s.enabled && s.timeToSleep > 5.0)
        a.warnings.push_back("sleep_degenerate: sleep.timeToSleep " + fmt(s.timeToSleep, 3) + " s is very long (> 5 s)");
    if (s.enabled && s.linearThreshold > 1.0)
        a.warnings.push_back("sleep_degenerate: sleep.linearThreshold " + fmt(s.linearThreshold, 3) + " m/s is high; moving bodies may freeze visibly");
    const auto& se = cfg.sensor;
    if (se.gravityScale == 0.0) a.warnings.push_back("sensor_degenerate: sensor.gravityScale is 0; tilt input has no effect");
    if (se.tiltDeadZone > 9.8) a.warnings.push_back("sensor_degenerate: sensor.tiltDeadZone " + fmt(se.tiltDeadZone, 3) + " exceeds g; tilt never updates");
    if (se.shakeImpulse > 0.0 && se.maxShakeSpeed == 0.0) a.warnings.push_back("sensor_degenerate: maxShakeSpeed is 0; shake impulses are clamped to nothing");
    int dyn = 0;
    for (const auto& b : cfg.bodies) if (b.motion != ThemeMotion::Static) ++dyn;
    if (dyn == 0) a.warnings.push_back("no_dynamic_bodies: theme has no dynamic body to simulate");
    return a;
}

Json diagnosticsJson(const mphys_theme::ThemeLoadResult& lr) {
    Json arr = Json::makeArray();
    for (const auto& d : lr.diagnostics) {
        Json o = Json::makeObject();
        o.set("severity", str(d.severity == mphys_theme::ThemeSeverity::Error ? "error" : "warning"));
        o.set("path", str(d.path));
        o.set("message", str(d.message));
        arr.push(o);
    }
    return arr;
}

#endif
Json stringsJson(const std::vector<std::string>& v) {
    Json a = Json::makeArray();
    for (const auto& s : v) a.push(str(s));
    return a;
}

#if MPHYS_HAVE_THEME_SCHEMA
Json themeInspectJson(const std::string& path, const mphys_theme::ThemeLoadResult& lr, bool& auditOk) {
    Json root = Json::makeObject();
    root.set("tool", str("physics_gym"));
    root.set("command", str("inspect"));
    root.set("kind", str("theme"));
    root.set("source", str(path));
    Json audit = Json::makeObject();
    audit.set("schema_valid", boolean(lr.ok));
    audit.set("schema_diagnostics", diagnosticsJson(lr));
    if (!lr.ok) {
        auditOk = false;
        audit.set("ok", boolean(false));
        audit.set("errors", num(lr.errorCount()));
        root.set("audit", audit);
        return root;
    }
    const ThemeConfig& c = lr.config;
    const Audit a = auditTheme(c);
    auditOk = a.errors.empty();
    audit.set("ok", boolean(auditOk));
    audit.set("errors", stringsJson(a.errors));
    std::vector<std::string> warns = a.warnings;
    for (const auto& d : lr.diagnostics)
        if (d.severity == mphys_theme::ThemeSeverity::Warning) warns.push_back("schema: " + d.str());
    audit.set("warnings", stringsJson(warns));

    root.set("name", str(c.name));
    root.set("schemaVersion", num(c.schemaVersion));
    Json w = Json::makeObject();
    w.set("bounds", arr4(0, 0, c.world.width, c.world.height));
    w.set("width", num(c.world.width));
    w.set("height", num(c.world.height));
    w.set("wallThickness", num(c.world.wallThickness));
    w.set("gravity", arr2(c.world.gravityX, c.world.gravityY));
    w.set("effective_gravity", arr2(c.world.gravityX * c.sensor.gravityScale, c.world.gravityY * c.sensor.gravityScale));
    w.set("restitution", num(c.world.restitution));
    w.set("friction", num(c.world.friction));
    w.set("substeps", num(c.world.substeps));
    w.set("solverIters", num(c.world.solverIters));
    root.set("world", w);

    Json sl = Json::makeObject();
    sl.set("enabled", boolean(c.world.sleep.enabled));
    sl.set("linearThreshold", num(c.world.sleep.linearThreshold));
    sl.set("angularThreshold", num(c.world.sleep.angularThreshold));
    sl.set("timeToSleep", num(c.world.sleep.timeToSleep));
    sl.set("wakeGravityDelta", num(c.world.sleep.wakeGravityDelta));
    root.set("sleep", sl);

    Json se = Json::makeObject();
    se.set("tiltFilterAlpha", num(c.sensor.tiltFilterAlpha));
    se.set("tiltDeadZone", num(c.sensor.tiltDeadZone));
    se.set("gravityScale", num(c.sensor.gravityScale));
    se.set("shakeThreshold", num(c.sensor.shakeThreshold));
    se.set("shakeCooldown", num(c.sensor.shakeCooldown));
    se.set("shakeImpulse", num(c.sensor.shakeImpulse));
    se.set("maxShakeSpeed", num(c.sensor.maxShakeSpeed));
    root.set("sensor", se);

    Json av = Json::makeArray();
    for (const auto& r : c.avoidance) {
        Json o = Json::makeObject();
        o.set("id", str(r.id));
        o.set("center", arr2(r.cx, r.cy));
        o.set("aabb", arr4(r.cx - r.halfW, r.cy - r.halfH, r.cx + r.halfW, r.cy + r.halfH));
        o.set("cornerRadius", num(r.cornerRadius));
        o.set("enabled", boolean(r.enabled));
        av.push(o);
    }
    root.set("avoidance", av);

    Json bs = Json::makeArray();
    int dyn = 0;
    for (const auto& b : c.bodies) {
        Json o = Json::makeObject();
        o.set("id", str(b.id));
        o.set("shape", str(shapeName(b.shape)));
        o.set("motion", str(b.motion == ThemeMotion::Static ? "static" : (b.motion == ThemeMotion::Kinematic ? "kinematic" : "dynamic")));
        if (b.motion != ThemeMotion::Static) ++dyn;
        o.set("position", arr2(b.x, b.y));
        o.set("angle", num(b.angle));
        if (b.shape == mphys::ShapeType2D::Circle) o.set("radius", num(b.radius));
        else {
            o.set("size", arr2(b.width, b.height));
            if (b.shape == mphys::ShapeType2D::RoundedRect) o.set("cornerRadius", num(b.cornerRadius));
        }
        const Box2 bb = bodyBox(b);
        o.set("aabb", arr4(bb.minX, bb.minY, bb.maxX, bb.maxY));
        o.set("mass", num(roundTo(bodyMass(b), 1e6)));
        o.set("restitution", num(b.restitution < 0 ? c.world.restitution : b.restitution));
        o.set("friction", num(b.friction < 0 ? c.world.friction : b.friction));
        o.set("tag", num(b.tag));
        bs.push(o);
    }
    root.set("bodies", bs);
    root.set("dynamic_body_count", num(dyn));

    Json sp = Json::makeArray();
    for (const auto& s : c.springs) {
        Json o = Json::makeObject();
        o.set("id", str(s.id));
        o.set("dims", num(s.dims));
        o.set("response", num(s.response));
        o.set("dampingRatio", num(s.dampingRatio));
        o.set("mass", num(s.mass));
        Json ip = Json::makeArray(), tp = Json::makeArray();
        for (int k = 0; k < s.dims; ++k) { ip.push(num(s.initialPos[k])); tp.push(num(s.targetPos[k])); }
        o.set("initialPos", ip);
        o.set("targetPos", tp);
        o.set("rubberBand", boolean(s.rubberBandEnabled));
        sp.push(o);
    }
    root.set("springs", sp);

    Json tier = Json::makeObject();
    tier.set("applicable", boolean(false));
    tier.set("note", str("theme_schema 2D themes have no quality tier; fallback tiers (Tier0 120/90Hz, Tier1 60Hz, Tier2 30Hz/VAT) apply to theme_3d / cloth VAT"));
    root.set("fallback_tier", tier);
    root.set("audit", audit);
    return root;
}

// ------------------------------------------------------------------ theme simulation
struct ThemeRunMetrics {
    bool finite = true;
    double maxPen = 0.0;
    int oob = 0;
    int avoid = 0;
    int avoidFinal = 0;
    int wakeFrames = 0;
    double timeToSleep = -1.0;
    bool finalAsleep = false;
    bool springsSettled = true;
    double maxSpringError = 0.0;
    int totalFrames = 0;
    int inputStopFrame = 0;
};

struct ThemeSnapshotData {
    int frame;
    std::vector<mphys::ThemeBodyTransform> xf;
    std::vector<mphys::ThemeAvoidanceRegion> regions;
    int awake;
    bool asleep;
};

struct ThemeSimOutput {
    ThemeRunMetrics m;
    std::vector<ThemeSnapshotData> snaps;
    std::vector<std::string> csv;
};

ThemeSimOutput simulateTheme(const ThemeConfig& cfg, int snapCount, bool wantCsv) {
    ThemeSimOutput out;
    mphys_theme::ThemeInstance inst = mphys_theme::buildThemeInstance(cfg);
    ThemeRunMetrics& m = out.m;
    if (!inst.ok || !inst.world) { m.finite = false; return out; }
    auto& world = *inst.world;
    const double dt = 1.0 / 60.0;
    const int total = 540;  // 9 s
    m.totalFrames = total;
    const int tiltStart = int(total * 0.28), tiltEnd = int(total * 0.40);
    const int shakeFrame = int(total * 0.44);
    const int flingStart = int(total * 0.50), flingEnd = int(total * 0.54);
    m.inputStopFrame = flingEnd + 1;
    const double W = cfg.world.width, H = cfg.world.height;
    const double gs = cfg.sensor.gravityScale;
    const double g0x = cfg.world.gravityX * gs, g0y = cfg.world.gravityY * gs;

    std::vector<int> selected;
    for (int k = 0; k < snapCount; ++k) {
        int f = total <= 1 ? 1 : 1 + int(std::lround(double(k) * double(total - 1) / double(std::max(1, snapCount - 1))));
        selected.push_back(f);
    }
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());

    const int dynCount = world.dynamicBodyCount();
    std::vector<mphys::ThemeBodyTransform> xf(size_t(std::max(0, dynCount)));
    int sleepAfter = -1;
    if (wantCsv) out.csv.push_back("frame,time_s,awake,all_asleep,max_pen,oob,avoid_overlap,spring_max_error");

    auto capture = [&](int frame) {
        if (std::find(selected.begin(), selected.end(), frame) == selected.end()) return;
        ThemeSnapshotData s;
        s.frame = frame;
        world.copyTransforms(xf.data(), dynCount);
        s.xf.assign(xf.begin(), xf.begin() + dynCount);
        for (int r = 0; r < world.avoidanceRegionCount(); ++r) {
            mphys::ThemeAvoidanceRegion reg;
            if (world.getAvoidanceRegion(r, reg)) s.regions.push_back(reg);
        }
        const auto st = world.computeStats();
        s.awake = st.awakeCount;
        s.asleep = st.allAsleep;
        out.snaps.push_back(std::move(s));
    };
    capture(0);

    for (int f = 0; f < total; ++f) {
        if (f >= tiltStart && f < tiltEnd) {
            const double rad = 28.0 * mphys::kPi / 180.0;
            inst.applyTilt(10.0 * std::sin(rad), -10.0 * std::cos(rad));
        } else {
            inst.applyTilt(cfg.world.gravityX + 0.18 * std::sin(f * 1.9), cfg.world.gravityY + 0.18 * std::cos(f * 2.3));
        }
        if (f == shakeFrame && cfg.sensor.shakeImpulse > 0.0) {
            const double mag = std::max(cfg.sensor.shakeThreshold * 1.3, 16.0);
            world.feedShakeAccel(mag * 0.55, mag * 0.85);
        }
        if (f == flingStart) world.beginDrag(0.5 * W, 0.2 * H);
        else if (f > flingStart && f < flingEnd) {
            const double u = double(f - flingStart) / double(std::max(1, flingEnd - flingStart));
            world.moveDrag(0.5 * W + 0.35 * W * u, 0.2 * H + 0.5 * H * u, dt);
        } else if (f == flingEnd) world.endDrag();

        inst.step(dt);
        (void)g0x; (void)g0y;

        const auto st = world.computeStats();
        m.maxPen = std::max(m.maxPen, st.maxPenetration);
        if (!st.allAsleep) ++m.wakeFrames;
        m.oob += st.outOfBoundsCount;
        m.avoid += st.avoidanceOverlapCount;
        m.avoidFinal = st.avoidanceOverlapCount;
        if (f >= m.inputStopFrame && st.allAsleep && sleepAfter < 0) sleepAfter = f - m.inputStopFrame;

        world.copyTransforms(xf.data(), dynCount);
        for (int i = 0; i < dynCount; ++i) {
            const auto& t = xf[size_t(i)];
            if (!std::isfinite(t.x) || !std::isfinite(t.y) || !std::isfinite(t.th)) m.finite = false;
        }
        double springErr = 0.0;
        for (auto& s : inst.springs) {
            if (s.dims <= 1) {
                const double v = s.spring1d.position, vel = s.spring1d.velocity;
                if (!std::isfinite(v) || !std::isfinite(vel)) m.finite = false;
                springErr = std::max(springErr, std::fabs(v - s.spring1d.target));
            } else {
                for (int k = 0; k < s.dims; ++k) {
                    const double v = s.springNd.axis[k].position;
                    if (!std::isfinite(v)) m.finite = false;
                    springErr = std::max(springErr, std::fabs(v - s.springNd.axis[k].target));
                }
            }
        }
        if (wantCsv) {
            out.csv.push_back(std::to_string(f + 1) + "," + fmt(f * dt, 3) + "," + std::to_string(st.awakeCount) + "," +
                              std::to_string(st.allAsleep ? 1 : 0) + "," + fmt(st.maxPenetration, 5) + "," +
                              std::to_string(st.outOfBoundsCount) + "," + std::to_string(st.avoidanceOverlapCount) + "," +
                              fmt(springErr, 5));
        }
        capture(f + 1);
    }
    m.timeToSleep = sleepAfter >= 0 ? sleepAfter * dt : -1.0;
    m.finalAsleep = dynCount == 0 ? true : world.allAsleep();
    for (auto& s : inst.springs) {
        double err = 0.0, scale = 1.0;
        if (s.dims <= 1) {
            err = std::fabs(s.spring1d.position - s.spring1d.target);
            scale = std::max(1.0, std::fabs(s.spring1d.target));
        } else {
            for (int k = 0; k < s.dims; ++k) {
                err = std::max(err, std::fabs(s.springNd.axis[k].position - s.springNd.axis[k].target));
                scale = std::max(scale, std::fabs(s.springNd.axis[k].target));
            }
        }
        m.maxSpringError = std::max(m.maxSpringError, err / scale);
    }
    m.springsSettled = m.maxSpringError < 0.01;
    return out;
}

std::vector<std::pair<double, double>> rotBox(double cx, double cy, double hx, double hy, double th) {
    const double c = std::cos(th), s = std::sin(th);
    std::vector<std::pair<double, double>> out;
    const double lx[4] = {-hx, hx, hx, -hx};
    const double ly[4] = {-hy, -hy, hy, hy};
    for (int i = 0; i < 4; ++i) out.push_back({cx + c * lx[i] - s * ly[i], cy + s * lx[i] + c * ly[i]});
    return out;
}

bool writeThemeContactSheet(const ThemeConfig& cfg, const ThemeSimOutput& sim, const std::string& path, bool passed, double score) {
    const int tileW = 320, tileH = 480, labelH = 40, headH = 30, pad = 6;
    const int n = int(sim.snaps.size());
    if (n == 0) return false;
    const int cols = std::min(5, n);
    const int rows = (n + cols - 1) / cols;
    Canvas sheet(cols * (tileW + pad) + pad, headH + rows * (tileH + labelH + pad) + pad, RGB{18, 22, 32});
    const std::string title = "PHYSICS GYM THEME: " + (cfg.name.empty() ? std::string("theme") : cfg.name) +
                              "   PASSED=" + (passed ? "TRUE" : "FALSE") + "  SCORE=" + fmt(score, 3);
    sheet.text(pad, 8, title, RGB{230, 235, 245}, 2);
    const double W = cfg.world.width, H = cfg.world.height;
    const double xmin = -0.3, xmax = W + 0.3, ymin = -0.3, ymax = H + 0.3;
    const double scale = std::min((tileW - 16) / (xmax - xmin), (tileH - 16) / (ymax - ymin));
    const double ox = (tileW - (xmax - xmin) * scale) * 0.5, oy = (tileH - (ymax - ymin) * scale) * 0.5;
    for (int i = 0; i < n; ++i) {
        const auto& sn = sim.snaps[size_t(i)];
        Canvas tile(tileW, tileH, RGB{24, 30, 44});
        auto tx = [&](double x) { return ox + (x - xmin) * scale; };
        auto ty = [&](double y) { return tileH - (oy + (y - ymin) * scale); };
        // screen border
        const RGB bc{160, 175, 195};
        tile.line(tx(0), ty(0), tx(W), ty(0), bc);
        tile.line(tx(W), ty(0), tx(W), ty(H), bc);
        tile.line(tx(W), ty(H), tx(0), ty(H), bc);
        tile.line(tx(0), ty(H), tx(0), ty(0), bc);
        for (const auto& r : sn.regions) {
            if (!r.enabled) continue;
            auto pts = rotBox(r.cx, r.cy, r.halfW, r.halfH, 0.0);
            for (auto& p : pts) p = {tx(p.first), ty(p.second)};
            tile.fillPolygon(pts, RGB{150, 60, 70});
            tile.polygonOutline(pts, RGB{235, 110, 115});
        }
        for (const auto& t : sn.xf) {
            RGB col = t.sleeping ? RGB{95, 130, 165}
                     : (t.shape == mphys::ShapeType2D::Circle ? RGB{110, 225, 165}
                        : (t.shape == mphys::ShapeType2D::RoundedRect ? RGB{245, 195, 95} : RGB{120, 185, 250}));
            if (t.shape == mphys::ShapeType2D::Circle) {
                tile.fillCircle(tx(t.x), ty(t.y), std::max(2.0, t.radius * scale), col);
                tile.line(tx(t.x), ty(t.y), tx(t.x + t.radius * std::cos(t.th)), ty(t.y + t.radius * std::sin(t.th)), RGB{20, 30, 40});
            } else {
                auto pts = rotBox(t.x, t.y, t.hx, t.hy, t.th);
                for (auto& p : pts) p = {tx(p.first), ty(p.second)};
                tile.fillPolygon(pts, col);
                tile.polygonOutline(pts, RGB{15, 20, 30});
            }
        }
        tile.rectOutline(0, 0, tileW, tileH, RGB{70, 80, 100});
        const int cx = pad + (i % cols) * (tileW + pad);
        const int cy = headH + pad + (i / cols) * (tileH + labelH + pad);
        sheet.blit(tile, cx, cy);
        sheet.text(cx + 2, cy + tileH + 4, "FRAME " + std::to_string(sn.frame) + "  T=" + fmt(sn.frame / 60.0, 2) + "S", RGB{255, 214, 90}, 1);
        sheet.text(cx + 2, cy + tileH + 16, "AWAKE " + std::to_string(sn.awake) + (sn.asleep ? "  ALL ASLEEP" : ""), RGB{170, 215, 255}, 1);
        sheet.text(cx + 2, cy + tileH + 28, "RED=AVOIDANCE/STATIC  GREY-BLUE=SLEEPING", RGB{150, 165, 190}, 1);
    }
    return writePngRGB(path, sheet);
}

#endif
// ------------------------------------------------------------------ unified run result
struct RunRecord {
    Json metrics;       // unified metrics.json content
    int exitCode = 0;
    std::string error;
};

double jnum(const Json& o, const char* k, double def = 0.0) {
    const Json* v = o.find(k);
    if (!v) return def;
    if (v->isNumber()) return v->asNumber();
    if (v->isBool()) return v->asBool() ? 1.0 : 0.0;
    return def;
}
bool jbool(const Json& o, const char* k, bool def = false) {
    const Json* v = o.find(k);
    if (!v) return def;
    if (v->isBool()) return v->asBool();
    if (v->isNumber()) return v->asNumber() != 0.0;
    return def;
}

struct RunOptions {
    std::string theme, config, scene;
    std::string outDir;
    int frames = 5;
    bool strict = false;
};

// Runs a theme config file and writes artifacts into outDir (may be empty to skip artifacts).
#if MPHYS_HAVE_THEME_SCHEMA
RunRecord runThemeFile(const std::string& themePath, const std::string& outDir, int frames, bool strict) {
    RunRecord rr;
    mphys_theme::ThemeLoadResult lr = mphys_theme::loadThemeConfigFromFile(themePath);
    if (!lr.ok) {
        rr.exitCode = 1;
        std::string msg = "invalid theme config '" + themePath + "'";
        std::string probe;
        if (!readFile(themePath, probe)) msg = "cannot read theme config '" + themePath + "'";
        rr.error = msg;
        Json e = failJson("run", msg);
        e.set("schema_diagnostics", diagnosticsJson(lr));
        rr.metrics = e;
        return rr;
    }
    const Audit audit = auditTheme(lr.config);
    ThemeSimOutput a = simulateTheme(lr.config, frames, true);
    ThemeSimOutput b = simulateTheme(lr.config, frames, true);
    const auto& m = a.m;
    const bool deterministic = a.csv == b.csv && a.m.maxPen == b.m.maxPen && a.m.wakeFrames == b.m.wakeFrames;

    // Cumulative avoidance overlaps include brief touch-down contacts with static
    // shelves (mapped to avoidance regions); acceptance requires the final frame
    // to be free of avoidance overlaps, the cumulative count stays a reported metric.
    const bool stable = m.finite && m.oob == 0 && m.avoidFinal == 0 && m.finalAsleep;
    const bool ttsOk = m.timeToSleep >= 0.0 && m.timeToSleep <= 1.5;
    const bool passed = stable && m.maxPen < 0.12 && ttsOk && m.springsSettled && deterministic;
    const double ttsForScore = m.timeToSleep >= 0.0 ? m.timeToSleep : 1.5;
    // Continuous score so failing configs can still be ranked by the guard / report.
    double score = 1.0 - 0.4 * std::min(1.0, m.maxPen / 0.15) -
                   0.25 * std::min(1.0, ttsForScore / 3.0) -
                   0.1 * std::min(1.0, m.maxSpringError / 0.05) -
                   0.1 * std::min(1.0, m.avoid / 20.0);
    if (!m.finalAsleep) score -= 0.2;
    if (m.oob > 0) score -= 0.3;
    if (m.avoidFinal > 0) score -= 0.15;
    if (!m.finite || !deterministic) score = 0.0;
    score = std::max(0.0, std::min(1.0, score));
    std::vector<std::string> warnings = audit.warnings;
    if (!m.finite) warnings.push_back("non_finite: NaN/Inf detected in body or spring state");
    if (m.oob > 0) warnings.push_back("out_of_bounds: " + std::to_string(m.oob) + " body-frames left the screen bounds");
    if (m.avoid > 0) warnings.push_back("avoidance_overlaps: " + std::to_string(m.avoid) + " body-frames touched avoidance/static regions (transient contacts included)");
    if (m.avoidFinal > 0) warnings.push_back("avoidance_overlaps_final: " + std::to_string(m.avoidFinal) + " bodies overlap avoidance/static regions at the final frame");
    if (!m.finalAsleep) warnings.push_back("not_asleep: dynamic bodies were not all asleep at the end of the rollout");
    if (m.timeToSleep < 0.0) warnings.push_back("no_sleep: bodies never settled after inputs stopped");
    else if (!ttsOk) warnings.push_back("slow_sleep: time_to_sleep_s " + fmt(m.timeToSleep, 3) + " > 1.5 s");
    if (m.maxPen >= 0.12) warnings.push_back("penetration: max_penetration_m " + fmt(m.maxPen, 4) + " >= 0.12 m");
    if (!m.springsSettled) warnings.push_back("spring_unsettled: max relative spring error " + fmt(m.maxSpringError, 4));
    if (!deterministic) warnings.push_back("non_deterministic: two identical rollouts produced different trajectories");

    Json root = Json::makeObject();
    root.set("tool", str("physics_gym"));
    root.set("command", str("run"));
    root.set("kind", str("theme"));
    root.set("source", str(themePath));
    root.set("theme", str(lr.config.name));
    root.set("passed", boolean(passed));
    root.set("score", num(roundTo(score, 1e4)));
    Json mm = Json::makeObject();
    mm.set("max_penetration_m", num(roundTo(m.maxPen, 1e5)));
    mm.set("time_to_sleep_s", num(roundTo(m.timeToSleep, 1e4)));
    mm.set("wake_frames", num(m.wakeFrames));
    mm.set("out_of_bounds", num(m.oob));
    mm.set("avoidance_overlaps", num(m.avoid));
    mm.set("avoidance_overlaps_final", num(m.avoidFinal));
    mm.set("all_asleep_final", num(m.finalAsleep ? 1 : 0));
    mm.set("max_spring_error", num(roundTo(m.maxSpringError, 1e5)));
    mm.set("springs_settled", num(m.springsSettled ? 1 : 0));
    mm.set("stable", num(stable ? 1 : 0));
    mm.set("finite", num(m.finite ? 1 : 0));
    mm.set("deterministic", num(deterministic ? 1 : 0));
    mm.set("total_frames", num(m.totalFrames));
    mm.set("input_stop_frame", num(m.inputStopFrame));
    mm.set("score", num(roundTo(score, 1e4)));
    root.set("metrics", mm);
    root.set("strict", boolean(strict));
    root.set("warnings", stringsJson(warnings));
    root.set("audit_warnings", stringsJson(audit.warnings));

    int code = 0;
    if (!m.finite || m.oob > 0) code = 2;
    if (strict && !passed) code = 2;

    if (!outDir.empty()) {
        makeDir(outDir);
        const std::string sheet = joinPath(outDir, "contact_sheet.png");
        if (!writeThemeContactSheet(lr.config, a, sheet, passed, score)) {
            rr.exitCode = 1;
            rr.error = "cannot write contact sheet '" + sheet + "'";
            rr.metrics = failJson("run", rr.error);
            return rr;
        }
        std::string csv;
        for (const auto& r : a.csv) csv += r + "\n";
        writeFile(joinPath(outDir, "trajectory.csv"), csv);
        Json arts = Json::makeObject();
        arts.set("metrics", str(joinPath(outDir, "metrics.json")));
        arts.set("contact_sheet", str(sheet));
        arts.set("trajectory_csv", str(joinPath(outDir, "trajectory.csv")));
        arts.set("contact_sheet_frames", num(a.snaps.size()));
        root.set("artifacts", arts);
        root.set("exit_code", num(code));
        if (!writeFile(joinPath(outDir, "metrics.json"), root.dump(true) + "\n")) {
            rr.exitCode = 1;
            rr.error = "cannot write metrics.json in '" + outDir + "'";
            rr.metrics = failJson("run", rr.error);
            return rr;
        }
        copyFile(themePath, joinPath(outDir, "config.json"));
    }
    root.set("exit_code", num(code));
    rr.metrics = root;
    rr.exitCode = code;
    return rr;
}

#else
// Built without the theme_schema extension: theme documents cannot be simulated.
constexpr const char* kNoThemeSchema =
    "physics_gym was built without theme_schema (-DMPHYS_BUILD_EXT_THEME_SCHEMA=OFF); theme configs and --theme are unavailable";

RunRecord runThemeFile(const std::string& themePath, const std::string& outDir, int frames, bool strict) {
    (void)outDir; (void)frames; (void)strict;
    RunRecord rr;
    rr.exitCode = 1;
    rr.error = std::string(kNoThemeSchema) + " (requested '" + themePath + "')";
    rr.metrics = failJson("run", rr.error);
    return rr;
}
#endif

// Estimate rollout frames for a scene config (mirrors physics_gym default capture spacing).
int sceneTotalFrames(const std::string& id, const Json* params) {
    auto getNum = [&](const char* name, double def) {
        if (params) { const Json* v = params->find(name); if (v && v->isNumber()) return v->asNumber(); }
        return def;
    };
    double dur = 4.0, dt = 1.0 / 60.0;
    if (id == "glider_aero") { dur = getNum("duration_s", 1.5); dt = getNum("dt", 1.0 / 60.0); }
    else if (id == "grass_field") { dur = getNum("duration_s", 0.5); dt = getNum("dt", 1.0 / 60.0); }
    else if (id == "vehicle_suspension") dur = getNum("duration_s", 2.5);
    else if (id == "nested_fracture") dur = getNum("duration_s", 5.0);
    else if (id == "cloth_3d") dur = getNum("duration_s", 3.0);
    else if (id == "cloth_scarf") dur = getNum("duration_s", 8.0);
    else if (id == "rigid_stack_2d") dur = getNum("duration_s", 3.0);
    else if (id == "fluid_sph") { dur = getNum("duration_s", 3.0); dt = getNum("dt", 1.0 / 120.0); }
    else if (id == "flip_3d") dur = getNum("duration_s", 1.0);
    else if (id == "mpm_2d") { dur = getNum("duration_s", 1.5); dt = 2.0e-4; }
    else if (id == "softbody_tet") dur = getNum("duration_s", 2.0);
    else if (id == "cosserat_rod") dur = getNum("duration_s", 3.0);
    else if (id == "vrr_budget_cloth") dur = getNum("duration_s", 2.0);
    else if (id == "ui_spring_interrupt") dur = getNum("duration_s", 6.0);
    else if (id == "theme_rigid2d") dur = getNum("duration_s", 9.0);
    else if (id == "rigid_stack_3d") dur = getNum("duration_s", 4.0);
    return std::max(1, int(std::lround(dur / dt)));
}

bool isThemeDocument(const Json& doc) {
    return doc.isObject() && (doc.find("schemaVersion") || doc.find("bodies")) && !doc.find("scene");
}

RunRecord runSceneConfig(Json cfg, const std::string& sourceLabel, const std::string& outDir, int frames, bool strict) {
    RunRecord rr;
    if (cfg.isArray()) {
        rr.exitCode = 1;
        rr.error = "run expects a single scene config object, not a batch array";
        rr.metrics = failJson("run", rr.error);
        return rr;
    }
    if (!cfg.isObject() || !cfg.find("scene") || !cfg.find("scene")->isString()) {
        rr.exitCode = 1;
        rr.error = "config is missing string field 'scene'";
        rr.metrics = failJson("run", rr.error);
        return rr;
    }
    const std::string id = cfg.find("scene")->asString();
    const int total = sceneTotalFrames(id, cfg.find("params"));
    if (!cfg.find("frames")) {
        Json fr = Json::makeArray();
        for (int k = 0; k < frames; ++k) {
            int f = total <= 1 ? 1 : 1 + int(std::lround(double(k) * double(total - 1) / double(std::max(1, frames - 1))));
            fr.push(num(f));
        }
        cfg.set("frames", fr);
    }
    std::string tmpDir;
    RunOutputs outs;
    if (!outDir.empty()) {
        makeDir(outDir);
        tmpDir = joinPath(outDir, ".gym_artifacts");
        makeDir(tmpDir);
        outs.renderDir = tmpDir;
        outs.csvDir = tmpDir;
        cfg.set("csv_out", str(joinPath(tmpDir, "trajectory.csv")));
    }
    GymRunResult res = evaluateDocument(cfg, outs);
    if (res.exitCode == 1) {
        rr.exitCode = 1;
        const Json* e = res.report.find("error");
        rr.error = e ? e->asString() : "invalid scene config";
        rr.metrics = failJson("run", rr.error);
        return rr;
    }
    const Json& rep = res.report;
    const Json* metrics = rep.find("metrics");
    const bool passed = jbool(rep, "passed");
    const double score = jnum(rep, "score");

    Json root = Json::makeObject();
    root.set("tool", str("physics_gym"));
    root.set("command", str("run"));
    root.set("kind", str("scene"));
    root.set("source", str(sourceLabel));
    root.set("scene", str(id));
    if (const Json* p = rep.find("params")) root.set("params", *p);
    root.set("passed", boolean(passed));
    root.set("score", num(score));
    Json mm = metrics ? *metrics : Json::makeObject();
    // Normalize hard-metric aliases so report/guard can compare uniformly.
    auto alias = [&](const char* from, const char* to) {
        if (metrics && metrics->find(from) && !mm.find(to)) mm.set(to, *metrics->find(from));
    };
    alias("max_frame_penetration_m", "max_penetration_m");
    alias("max_penetration", "max_penetration_m");
    alias("oob_count", "out_of_bounds");
    alias("out_of_bounds_count", "out_of_bounds");
    alias("max_stretch", "stretch");
    alias("max_stretch_ratio", "stretch");
    root.set("metrics", mm);
    root.set("strict", boolean(strict));
    if (const Json* w = rep.find("warnings")) root.set("warnings", *w);
    root.set("low_score_warning", boolean(jbool(rep, "low_score_warning")));

    const double oob = jnum(mm, "out_of_bounds", 0.0);
    bool finite = true;
    if (metrics) for (const auto& kv : metrics->members()) if (kv.second.isNumber() && !std::isfinite(kv.second.asNumber())) finite = false;
    if (metrics && metrics->find("stable") && jnum(mm, "stable") == 0.0 && metrics->find("finite") && jnum(mm, "finite") == 0.0) finite = false;

    int code = 0;
    if (!finite || oob > 0) code = 2;
    if (strict && !passed) code = 2;

    if (!outDir.empty()) {
        const std::string sheetSrc = joinPath(tmpDir, id + "_0_contact.png");
        // find contact sheet produced (stem uses safe name; ids are already safe)
        std::string found;
        for (const auto& n : listDir(tmpDir)) if (endsWith(n, "_contact.png")) found = joinPath(tmpDir, n);
        (void)sheetSrc;
        int sheetFrames = 0;
        if (!found.empty()) {
            copyFile(found, joinPath(outDir, "contact_sheet.png"));
            Image im; std::string err;
            if (readPng(found, im, err)) sheetFrames = 0;
        }
        const std::string csvSrc = joinPath(tmpDir, "trajectory.csv");
        if (isFile(csvSrc)) copyFile(csvSrc, joinPath(outDir, "trajectory.csv"));
        else {
            for (const auto& n : listDir(tmpDir)) if (endsWith(n, ".csv")) copyFile(joinPath(tmpDir, n), joinPath(outDir, "trajectory.csv"));
        }
        for (const auto& n : listDir(tmpDir)) ::unlink(joinPath(tmpDir, n).c_str());
        ::rmdir(tmpDir.c_str());
        Json arts = Json::makeObject();
        arts.set("metrics", str(joinPath(outDir, "metrics.json")));
        if (isFile(joinPath(outDir, "contact_sheet.png"))) arts.set("contact_sheet", str(joinPath(outDir, "contact_sheet.png")));
        if (isFile(joinPath(outDir, "trajectory.csv"))) arts.set("trajectory_csv", str(joinPath(outDir, "trajectory.csv")));
        if (const Json* fr = cfg.find("frames")) arts.set("contact_sheet_frames", num(fr->items().size()));
        (void)sheetFrames;
        root.set("artifacts", arts);
        root.set("exit_code", num(code));
        writeFile(joinPath(outDir, "metrics.json"), root.dump(true) + "\n");
        writeFile(joinPath(outDir, "config.json"), cfg.dump(true) + "\n");
    }
    root.set("exit_code", num(code));
    rr.metrics = root;
    rr.exitCode = code;
    return rr;
}

RunRecord runAny(const RunOptions& o, bool writeArtifacts) {
    const std::string outDir = writeArtifacts ? o.outDir : std::string();
    if (!o.theme.empty()) return runThemeFile(o.theme, outDir, o.frames, o.strict);
    if (!o.scene.empty() && o.config.empty()) {
        Json c = Json::makeObject();
        c.set("scene", str(o.scene));
        return runSceneConfig(c, "scene:" + o.scene, outDir, o.frames, o.strict);
    }
    std::string text;
    if (!readFile(o.config, text)) {
        RunRecord rr;
        rr.exitCode = 1;
        rr.error = "cannot read config file '" + o.config + "'";
        rr.metrics = failJson("run", rr.error);
        return rr;
    }
    Json doc;
    try {
        doc = Json::parse(text);
    } catch (const std::exception& e) {
        RunRecord rr;
        rr.exitCode = 1;
        rr.error = std::string("invalid JSON in '") + o.config + "': " + e.what();
        rr.metrics = failJson("run", rr.error);
        return rr;
    }
    if (isThemeDocument(doc)) return runThemeFile(o.config, outDir, o.frames, o.strict);
    if (!o.scene.empty() && doc.isObject()) doc.set("scene", str(o.scene));
    return runSceneConfig(doc, o.config, outDir, o.frames, o.strict);
}

// ------------------------------------------------------------------ doctor
int cmdDoctor(const std::string& exe, const std::vector<std::string>& args) {
    std::string outDir, repo, themesDir;
    bool jsonOut = false;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--json") jsonOut = true;
        else if (a == "--out-dir" && i + 1 < args.size()) outDir = args[++i];
        else if (a == "--repo" && i + 1 < args.size()) repo = args[++i];
        else if (a == "--themes-dir" && i + 1 < args.size()) themesDir = args[++i];
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: physics_gym doctor [--json] [--out-dir <dir>] [--repo <root>] [--themes-dir <dir>]\n";
            return 0;
        } else {
            printJson(failJson("doctor", "unknown or incomplete argument '" + a + "'"));
            return 1;
        }
    }
    Json checks = Json::makeArray();
    Json missing = Json::makeArray();
    bool ok = true;
    auto add = [&](const std::string& name, bool required, bool pass, const std::string& detail) {
        Json c = Json::makeObject();
        c.set("name", str(name));
        c.set("required", boolean(required));
        c.set("status", str(pass ? "ok" : (required ? "fail" : "warn")));
        c.set("detail", str(detail));
        checks.push(c);
        if (!pass && required) { ok = false; missing.push(str(name)); }
    };

    // 1. self check: scene registry
    const size_t nScenes = sceneRegistry().size();
    add("physics_gym_self", true, nScenes >= 16, "scene registry exposes " + std::to_string(nScenes) + " scenes");

    // 2. self rollout
    {
        GymRunResult r = evaluateText("{\"scene\":\"theme_rigid2d\"}");
        add("physics_gym_rollout", true, r.exitCode == 0, r.exitCode == 0 ? "theme_rigid2d default rollout passed" : "theme_rigid2d rollout failed");
    }

    // 4. repo root + sample themes
    const std::string root = findRepoRoot(repo, exe);
#if MPHYS_HAVE_THEME_SCHEMA
    // 3. theme_schema linked and functional
    {
        const char* minimal = "{\"schemaVersion\":1,\"name\":\"doctor\",\"bodies\":[{\"id\":\"a\",\"shape\":\"circle\",\"position\":[1.0,1.0],\"radius\":0.2}]}";
        auto lr = mphys_theme::loadThemeConfigFromString(minimal);
        bool built = false;
        if (lr.ok) built = mphys_theme::buildThemeInstance(lr.config).ok;
        add("theme_schema", true, lr.ok && built, lr.ok && built ? "theme_schema parses, validates and builds a ThemeRigid2DWorld" : "theme_schema failed to load/build a minimal theme");
    }

    if (!repo.empty() && root.empty()) {
        add("repo_root", true, false, "--repo '" + repo + "' is not a mobile-physics-cpp checkout (samples/themes missing)");
    } else {
        add("repo_root", false, !root.empty(), root.empty() ? "repository root not found from cwd; pass --repo <root>" : root);
    }
    const std::string td = !themesDir.empty() ? themesDir : (root.empty() ? std::string("samples/themes") : joinPath(root, "samples/themes"));
    {
        const char* names[3] = {"lockscreen_badges.json", "liquid_bubbles.json", "spring_cards.json"};
        int good = 0;
        std::string detail;
        for (const char* n : names) {
            const std::string p = joinPath(td, n);
            auto lr = mphys_theme::loadThemeConfigFromFile(p);
            if (lr.ok) ++good;
            else detail += (detail.empty() ? "" : "; ") + p + " unreadable or invalid";
        }
        add("sample_themes", true, good == 3, good == 3 ? "3 sample theme configs readable and valid in " + td : detail);
    }
#else
    add("theme_schema", false, false, "theme_schema extension not built into this physics_gym (MPHYS_BUILD_EXT_THEME_SCHEMA=OFF)");
    add("sample_themes", false, false, "sample theme validation skipped: theme_schema extension not built");
#endif

    // 5. output dir writable
    if (!outDir.empty()) {
        makeDir(outDir);
        const std::string probe = joinPath(outDir, ".doctor_write_probe");
        const bool w = isDir(outDir) && writeFile(probe, "ok");
        if (w) ::unlink(probe.c_str());
        add("out_dir_writable", true, w, w ? outDir + " is writable" : "cannot write to output dir '" + outDir + "'");
    }

    // 6. optional siblings
    {
        const std::string binDir = exe.find('/') != std::string::npos ? dirOf(absPath(exe)) : std::string(".");
        std::vector<std::string> cands = {binDir, joinPath(binDir, "..")};
        if (!root.empty()) { cands.push_back(joinPath(root, "build")); }
        bool verify = false;
        std::string where;
        for (const auto& c : cands) {
            const std::string p = joinPath(c, "physics_verify");
            if (isFile(p) && ::access(p.c_str(), X_OK) == 0) { verify = true; where = p; break; }
        }
        add("physics_verify", false, verify, verify ? "found " + where : "physics_verify not found next to physics_gym (optional)");
        bool ctestFile = false;
        for (const auto& c : cands) if (isFile(joinPath(c, "CTestTestfile.cmake"))) { ctestFile = true; break; }
        add("ctest_build_tree", false, ctestFile, ctestFile ? "CTestTestfile.cmake found (ctest can run here)" : "no CTestTestfile.cmake next to physics_gym (optional)");
    }

    Json out = Json::makeObject();
    out.set("tool", str("physics_gym"));
    out.set("command", str("doctor"));
    out.set("status", str(ok ? "ok" : "fail"));
    out.set("ok", boolean(ok));
    out.set("checks", checks);
    out.set("missing", missing);
    if (jsonOut) {
        printJson(out);
    } else {
        std::cout << "physics_gym doctor: " << (ok ? "OK" : "FAIL") << "\n";
        for (const auto& c : checks.items()) {
            std::cout << "  [" << c.find("status")->asString() << "] " << c.find("name")->asString() << ": " << c.find("detail")->asString() << "\n";
        }
        if (!ok) {
            std::cout << "missing required:";
            for (const auto& m : missing.items()) std::cout << " " << m.asString();
            std::cout << "\n";
        }
    }
    return ok ? 0 : 3;
}

// ------------------------------------------------------------------ inspect
int cmdInspect(const std::vector<std::string>& args) {
    std::string theme, scene, config, outPath;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--theme" && i + 1 < args.size()) theme = args[++i];
        else if (a == "--scene" && i + 1 < args.size()) scene = args[++i];
        else if (a == "--config" && i + 1 < args.size()) config = args[++i];
        else if (a == "--out" && i + 1 < args.size()) outPath = args[++i];
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: physics_gym inspect (--theme <theme.json> | --scene <name> [--config <cfg.json>] | --config <cfg.json>) [--out <path.json>]\n";
            return 0;
        } else {
            printJson(failJson("inspect", "unknown or incomplete argument '" + a + "'"));
            return 1;
        }
    }
    if (theme.empty() && scene.empty() && config.empty()) {
        printJson(failJson("inspect", "inspect needs --theme <theme.json>, --scene <name> or --config <cfg.json>"));
        return 1;
    }
    Json result;
    int code = 0;
    // config may itself be a theme document
    if (theme.empty() && scene.empty() && !config.empty()) {
        std::string text;
        if (readFile(config, text)) {
            try {
                if (isThemeDocument(Json::parse(text))) theme = config;
            } catch (...) {}
        }
        if (theme.empty()) {
            // scene config: read scene name
            try {
                Json d = Json::parse(text);
                if (d.isObject() && d.find("scene") && d.find("scene")->isString()) scene = d.find("scene")->asString();
            } catch (...) {}
            if (scene.empty()) {
                printJson(failJson("inspect", "cannot determine scene from config '" + config + "'"));
                return 1;
            }
        }
    }
    if (!theme.empty()) {
        std::string text;
        if (!readFile(theme, text)) {
            printJson(failJson("inspect", "cannot read theme config '" + theme + "'"));
            return 1;
        }
#if MPHYS_HAVE_THEME_SCHEMA
        auto lr = mphys_theme::loadThemeConfigFromString(text);
        bool auditOk = false;
        result = themeInspectJson(theme, lr, auditOk);
        code = lr.ok ? 0 : 1;
#else
        (void)text;
        printJson(failJson("inspect", kNoThemeSchema));
        return 1;
#endif
    } else {
        const SceneSpec* spec = nullptr;
        for (const auto& s : sceneRegistry()) if (s.id == scene) spec = &s;
        Json params = Json::makeObject();
        std::vector<std::string> errors, warnings;
        if (!spec) errors.push_back("unknown scene '" + scene + "'");
        if (!config.empty()) {
            std::string text;
            if (!readFile(config, text)) errors.push_back("cannot read config file '" + config + "'");
            else {
                try {
                    Json d = Json::parse(text);
                    if (d.isArray()) {
                        errors.push_back("inspect expects a single config object, not a batch array");
                    } else if (!d.isObject()) {
                        errors.push_back("config must be a JSON object");
                    } else {
                        if (const Json* sc = d.find("scene")) {
                            if (sc->isString() && sc->asString() != scene)
                                errors.push_back("config scene '" + sc->asString() + "' does not match --scene '" + scene + "'");
                        }
                        if (const Json* p = d.find("params")) {
                            if (!p->isObject()) errors.push_back("'params' must be a JSON object");
                            else params = *p;
                        }
                    }
                } catch (const std::exception& e) {
                    errors.push_back(std::string("invalid JSON: ") + e.what());
                }
            }
        }
        if (spec && errors.empty()) {
            for (const auto& kv : params.members()) {
                const ParamSpec* ps = nullptr;
                for (const auto& p : spec->params) if (p.name == kv.first) ps = &p;
                if (!ps) { errors.push_back("unknown parameter '" + kv.first + "' for scene '" + scene + "'"); continue; }
                if (ps->type == "number" || ps->type == "integer") {
                    if (!kv.second.isNumber()) errors.push_back("parameter '" + kv.first + "' must be a number");
                    else if (!std::isfinite(kv.second.asNumber())) errors.push_back("parameter '" + kv.first + "' must be finite");
                    else if (ps->type == "integer" && std::floor(kv.second.asNumber()) != kv.second.asNumber())
                        errors.push_back("parameter '" + kv.first + "' must be an integer");
                } else if (ps->type == "string") {
                    if (!kv.second.isString()) errors.push_back("parameter '" + kv.first + "' must be a string");
                    else if (!ps->choices.empty() && std::find(ps->choices.begin(), ps->choices.end(), kv.second.asString()) == ps->choices.end())
                        errors.push_back("parameter '" + kv.first + "' has invalid choice '" + kv.second.asString() + "'");
                }
            }
        }
        result = Json::makeObject();
        result.set("tool", str("physics_gym"));
        result.set("command", str("inspect"));
        result.set("kind", str("scene"));
        result.set("scene", str(scene));
        if (!config.empty()) result.set("source", str(config));
        if (spec) {
            result.set("description", str(spec->description));
            Json ps = Json::makeArray();
            Json resolved = Json::makeObject();
            for (const auto& p : spec->params) {
                Json o = Json::makeObject();
                o.set("name", str(p.name));
                o.set("type", str(p.type));
                o.set("default", str(p.defaultVal));
                o.set("description", str(p.description));
                if (!p.choices.empty()) o.set("choices", stringsJson(p.choices));
                const Json* given = params.find(p.name);
                o.set("value", given ? *given : str(p.defaultVal));
                o.set("overridden", boolean(given != nullptr));
                ps.push(o);
            }
            result.set("parameters", ps);
            Json ms = Json::makeArray();
            for (const auto& m : spec->metrics) {
                Json o = Json::makeObject();
                o.set("name", str(m.name));
                o.set("description", str(m.description));
                ms.push(o);
            }
            result.set("metrics", ms);
            result.set("initial_state", str("built-in scene: initial bodies are generated procedurally from the parameters above"));
        }
        Json tier = Json::makeObject();
        const bool tiered = scene == "vrr_budget_cloth" || scene == "cloth_3d" || scene == "cloth_scarf";
        tier.set("applicable", boolean(tiered));
        tier.set("note", str(tiered ? "cloth scenes relate to the three-tier strategy RealTimeHigh / BakedVAT / RealTimeLow (ClothLodSwitcher)"
                                    : "no fallback tier for this scene"));
        result.set("fallback_tier", tier);
        Json audit = Json::makeObject();
        audit.set("ok", boolean(errors.empty()));
        audit.set("errors", stringsJson(errors));
        audit.set("warnings", stringsJson(warnings));
        result.set("audit", audit);
        code = errors.empty() ? 0 : 1;
    }
    const std::string text = result.dump(true) + "\n";
    if (!outPath.empty()) {
        const std::string d = dirOf(outPath);
        if (!d.empty()) makeDir(d);
        if (!writeFile(outPath, text)) {
            printJson(failJson("inspect", "cannot write output file '" + outPath + "'"));
            return 1;
        }
    }
    std::cout << text;
    return code;
}

// ------------------------------------------------------------------ run
int cmdRun(const std::vector<std::string>& args) {
    RunOptions o;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--theme" && i + 1 < args.size()) o.theme = args[++i];
        else if (a == "--config" && i + 1 < args.size()) o.config = args[++i];
        else if (a == "--scene" && i + 1 < args.size()) o.scene = args[++i];
        else if (a == "--out-dir" && i + 1 < args.size()) o.outDir = args[++i];
        else if (a == "--strict") o.strict = true;
        else if (a == "--frames" && i + 1 < args.size()) {
            const std::string v = args[++i];
            char* end = nullptr;
            long n = std::strtol(v.c_str(), &end, 10);
            if (!end || *end != '\0' || n < 1 || n > 12) {
                printJson(failJson("run", "--frames must be an integer in [1, 12]"));
                return 1;
            }
            o.frames = int(n);
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: physics_gym run (--theme <theme.json> | --config <cfg.json> | --scene <name> [--config <cfg.json>]) --out-dir <dir> [--frames 5] [--strict]\n"
                      << "Exit codes: 0 ok, 1 invalid/unreadable config or usage, 2 NaN/Inf, out-of-bounds, or (--strict) acceptance failed\n";
            return 0;
        } else {
            printJson(failJson("run", "unknown or incomplete argument '" + a + "'"));
            return 1;
        }
    }
    if (o.theme.empty() && o.config.empty() && o.scene.empty()) {
        printJson(failJson("run", "run needs --theme <theme.json>, --config <cfg.json> or --scene <name>"));
        return 1;
    }
    if (!o.theme.empty() && (!o.config.empty())) {
        printJson(failJson("run", "use either --theme or --config, not both"));
        return 1;
    }
    if (o.outDir.empty()) {
        printJson(failJson("run", "run needs --out-dir <dir>"));
        return 1;
    }
    if (!o.scene.empty() && !o.config.empty()) {
        // scene + config: verify config belongs to scene
    }
    RunRecord rr = runAny(o, true);
    printJson(rr.metrics);
    return rr.exitCode;
}

// ------------------------------------------------------------------ report
struct LoadedRun {
    Json m;
    std::string dir;
    std::string sheet;
    std::string label;
};

bool loadRun(const std::string& p, LoadedRun& out, std::string& err) {
    std::string mp = p;
    if (isDir(p)) mp = joinPath(p, "metrics.json");
    std::string text;
    if (!readFile(mp, text)) { err = "cannot read metrics '" + mp + "'"; return false; }
    try { out.m = Json::parse(text); } catch (const std::exception& e) { err = std::string("invalid metrics JSON '") + mp + "': " + e.what(); return false; }
    if (!out.m.isObject() || !out.m.find("metrics")) { err = "'" + mp + "' is not a physics_gym run metrics file"; return false; }
    out.dir = dirOf(mp);
    out.sheet = joinPath(out.dir, "contact_sheet.png");
    if (!isFile(out.sheet)) {
        if (const Json* a = out.m.find("artifacts")) {
            if (const Json* cs = a->find("contact_sheet")) if (cs->isString() && isFile(cs->asString())) out.sheet = cs->asString();
        }
    }
    if (const Json* s = out.m.find("source")) if (s->isString()) out.label = s->asString();
    return true;
}

struct MetricRule {
    std::string name;
    bool lowerBetter;
    bool higherBetter;
};

// Direction of improvement for known metrics; unknown metrics are informational.
int metricDirection(const std::string& n) {
    // -1 lower is better, +1 higher is better, 0 neutral
    static const char* lower[] = {"max_penetration_m", "max_frame_penetration_m", "time_to_sleep_s", "out_of_bounds",
                                  "avoidance_overlaps", "max_spring_error", "stretch", "max_stretch", "max_stretch_ratio",
                                  "energy_drift", "drift", "penetration"};
    static const char* higher[] = {"score", "stable", "all_asleep_final", "finite", "deterministic", "springs_settled"};
    for (const char* s : lower) if (n == s || n.find("penetration") != std::string::npos || n.find("stretch") != std::string::npos) return -1;
    for (const char* s : higher) if (n == s) return 1;
    if (n == "wake_frames") return 0;
    return 0;
}

bool isViolationMetric(const std::string& n) {
    return n == "out_of_bounds" || n == "avoidance_overlaps";
}

struct Comparison {
    std::string verdict;
    Json table;
    int improved = 0, regressed = 0;
    std::vector<std::string> reasons;
};

Comparison compareRuns(const Json& before, const Json& after) {
    Comparison c;
    c.table = Json::makeArray();
    const bool bp = jbool(before, "passed"), ap = jbool(after, "passed");
    const double bs = jnum(before, "score"), as = jnum(after, "score");
    const Json* bm = before.find("metrics");
    const Json* am = after.find("metrics");
    std::vector<std::string> names;
    names.push_back("passed");
    names.push_back("score");
    auto collect = [&](const Json* m) {
        if (!m || !m->isObject()) return;
        for (const auto& kv : m->members()) {
            if (kv.first == "score" || kv.first == "wall_ms") continue;
            if (!kv.second.isNumber() && !kv.second.isBool()) continue;
            if (std::find(names.begin(), names.end(), kv.first) == names.end()) names.push_back(kv.first);
        }
    };
    collect(bm);
    collect(am);
    bool newViolation = false;
    for (const auto& n : names) {
        double b, a;
        bool hb = true, ha = true;
        if (n == "passed") { b = bp ? 1 : 0; a = ap ? 1 : 0; }
        else if (n == "score") { b = bs; a = as; }
        else {
            const Json* bv = bm ? bm->find(n) : nullptr;
            const Json* av = am ? am->find(n) : nullptr;
            hb = bv != nullptr; ha = av != nullptr;
            b = hb ? jnum(*bm, n.c_str()) : 0.0;
            a = ha ? jnum(*am, n.c_str()) : 0.0;
        }
        const int dir = n == "passed" ? 1 : metricDirection(n);
        std::string status = "same";
        const double d = a - b;
        if (!hb || !ha) status = "n/a";
        else if (std::fabs(d) > 1e-9) {
            if (dir == 0) status = "changed";
            else if ((dir < 0 && d < 0) || (dir > 0 && d > 0)) { status = "improved"; ++c.improved; }
            else { status = "regressed"; ++c.regressed; }
        }
        // time_to_sleep -1 means never slept: worse than any finite value
        if (n == "time_to_sleep_s" && hb && ha && (b < 0) != (a < 0)) {
            // Undo the numeric comparison above (-1 is smaller than any finite time,
            // which would otherwise count "never slept -> slept" as a regression).
            if (status == "improved") --c.improved;
            else if (status == "regressed") --c.regressed;
            if (a < 0) { status = "regressed"; ++c.regressed; }
            else { status = "improved"; ++c.improved; }
        }
        if (isViolationMetric(n) && hb && ha && a > b) newViolation = true;
        if (n == "finite" && hb && ha && a < b) newViolation = true;
        Json row = Json::makeObject();
        row.set("metric", str(n));
        if (hb) row.set("before", num(b)); else row.set("before", Json::makeNull());
        if (ha) row.set("after", num(a)); else row.set("after", Json::makeNull());
        row.set("delta", (hb && ha) ? num(roundTo(d, 1e6)) : Json::makeNull());
        row.set("direction", str(dir < 0 ? "lower_better" : (dir > 0 ? "higher_better" : "neutral")));
        row.set("status", str(status));
        c.table.push(row);
    }
    const double eps = 1e-6;
    if (bp && !ap) { c.verdict = "REGRESSED"; c.reasons.push_back("before passed but after failed acceptance"); }
    else if (newViolation && !(ap && !bp)) { c.verdict = "REGRESSED"; c.reasons.push_back("after introduced new violations (out-of-bounds / avoidance overlap / non-finite)"); }
    else if (!ap) {
        if (as > bs + eps) { c.verdict = "FAILED"; c.reasons.push_back("after still fails acceptance (score improved but not passing)"); }
        else if (as < bs - eps) { c.verdict = "REGRESSED"; c.reasons.push_back("after fails acceptance and score decreased"); }
        else { c.verdict = "FAILED"; c.reasons.push_back("after fails acceptance metrics"); }
    } else if (!bp) { c.verdict = "PASS_IMPROVED"; c.reasons.push_back("after passes acceptance while before failed"); }
    else if (as > bs + eps) { c.verdict = "PASS_IMPROVED"; c.reasons.push_back("both pass; score increased"); }
    else if (as < bs - eps) { c.verdict = "REGRESSED"; c.reasons.push_back("both pass but score decreased"); }
    else { c.verdict = "PASS_UNCHANGED"; c.reasons.push_back("both pass with equal score"); }
    return c;
}

bool writeStacked(const std::string& beforePng, const std::string& afterPng, const std::string& outPng,
                  const std::string& verdict, std::string& err) {
    Image b, a;
    if (!readPng(beforePng, b, err)) return false;
    if (!readPng(afterPng, a, err)) return false;
    const int pad = 8, labelH = 26;
    const int W = std::max(b.w, a.w) + 2 * pad;
    const int H = pad + labelH + b.h + pad + labelH + a.h + pad;
    Canvas c(W, H, RGB{12, 14, 22});
    c.text(pad, pad + 6, "BEFORE", RGB{255, 214, 90}, 2);
    blitImage(c, b, pad, pad + labelH);
    const int y2 = pad + labelH + b.h + pad;
    c.text(pad, y2 + 6, "AFTER   VERDICT=" + verdict, verdict == "REGRESSED" || verdict == "FAILED" ? RGB{245, 110, 110} : RGB{120, 230, 150}, 2);
    blitImage(c, a, pad, y2 + labelH);
    if (!writePngRGB(outPng, c)) { err = "cannot write '" + outPng + "'"; return false; }
    return true;
}

std::string cell(const Json& row, const char* k) {
    const Json* v = row.find(k);
    if (!v || v->isNull()) return "-";
    if (v->isNumber()) return fmt(v->asNumber(), 5);
    if (v->isBool()) return v->asBool() ? "true" : "false";
    return htmlEscape(v->asString());
}

int cmdReport(const std::vector<std::string>& args, bool quiet = false) {
    std::string before, after, out, stacked;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--before" && i + 1 < args.size()) before = args[++i];
        else if (a == "--after" && i + 1 < args.size()) after = args[++i];
        else if (a == "--out" && i + 1 < args.size()) out = args[++i];
        else if (a == "--stacked-png" && i + 1 < args.size()) stacked = args[++i];
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: physics_gym report --before <dir_or_metrics.json> --after <dir_or_metrics.json> --out <report.html> [--stacked-png <path.png>]\n";
            return 0;
        } else {
            printJson(failJson("report", "unknown or incomplete argument '" + a + "'"));
            return 1;
        }
    }
    if (before.empty() || after.empty() || out.empty()) {
        printJson(failJson("report", "report needs --before, --after and --out"));
        return 1;
    }
    LoadedRun b, a;
    std::string err;
    if (!loadRun(before, b, err) || !loadRun(after, a, err)) {
        printJson(failJson("report", err));
        return 1;
    }
    Comparison cmp = compareRuns(b.m, a.m);
    const std::string outDir = dirOf(out);
    if (!outDir.empty() && outDir != ".") makeDir(outDir);
    if (stacked.empty()) stacked = joinPath(outDir, "before_vs_after.png");
    bool haveStack = false;
    std::string stackErr;
    std::string b64b, b64a, b64s;
    if (isFile(b.sheet) && isFile(a.sheet)) {
        haveStack = writeStacked(b.sheet, a.sheet, stacked, cmp.verdict, stackErr);
        std::string d;
        if (readFile(b.sheet, d)) b64b = base64(d);
        if (readFile(a.sheet, d)) b64a = base64(d);
        if (haveStack && readFile(stacked, d)) b64s = base64(d);
    } else {
        stackErr = "contact sheet missing for before or after";
    }

    std::ostringstream h;
    h << "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n<title>physics_gym Before vs After</title>\n<style>\n"
      << "body{font-family:system-ui,Segoe UI,Roboto,sans-serif;background:#0f121a;color:#e6eaf2;margin:24px;}\n"
      << "h1{font-size:22px;margin:0 0 8px} table{border-collapse:collapse;margin:12px 0;font-size:14px}\n"
      << "th,td{border:1px solid #2c3446;padding:6px 10px;text-align:right} th{background:#1a2030} td:first-child,th:first-child{text-align:left}\n"
      << ".badge{display:inline-block;padding:4px 12px;border-radius:6px;font-weight:700;letter-spacing:.5px}\n"
      << ".PASS_IMPROVED{background:#1f7a3f}.PASS_UNCHANGED{background:#2f5f9f}.REGRESSED{background:#a8323a}.FAILED{background:#8a4b12}\n"
      << "tr.improved td.status{color:#5fd68a;font-weight:600} tr.regressed td.status{color:#ff7b7b;font-weight:600} tr.changed td.status{color:#f0c85a}\n"
      << "img{max-width:100%;border:1px solid #2c3446;display:block;margin:6px 0 18px} .muted{color:#9aa6bd;font-size:13px}\n"
      << "</style></head><body>\n";
    h << "<h1>physics_gym Before vs After</h1>\n";
    h << "<p>Verdict: <span class=\"badge " << cmp.verdict << "\" id=\"verdict\">" << cmp.verdict << "</span></p>\n<ul>";
    for (const auto& r : cmp.reasons) h << "<li>" << htmlEscape(r) << "</li>";
    h << "</ul>\n";
    h << "<p class=\"muted\">Before: " << htmlEscape(b.label) << "<br>After: " << htmlEscape(a.label) << "</p>\n";
    h << "<h2>Numeric metrics</h2>\n<table id=\"metrics\"><tr><th>metric</th><th>before</th><th>after</th><th>delta</th><th>direction</th><th>status</th></tr>\n";
    for (const auto& row : cmp.table.items()) {
        const std::string st = row.find("status")->asString();
        h << "<tr class=\"" << st << "\"><td>" << htmlEscape(row.find("metric")->asString()) << "</td><td>" << cell(row, "before")
          << "</td><td>" << cell(row, "after") << "</td><td>" << cell(row, "delta") << "</td><td>"
          << htmlEscape(row.find("direction")->asString()) << "</td><td class=\"status\">" << st << "</td></tr>\n";
    }
    h << "</table>\n<p class=\"muted\">improved: " << cmp.improved << ", regressed: " << cmp.regressed << "</p>\n";
    h << "<h2>Before vs After contact sheets</h2>\n";
    if (!b64s.empty()) h << "<img alt=\"Before vs After\" src=\"data:image/png;base64," << b64s << "\">\n";
    if (!b64b.empty()) h << "<h3>Before</h3><img alt=\"Before contact sheet\" src=\"data:image/png;base64," << b64b << "\">\n";
    if (!b64a.empty()) h << "<h3>After</h3><img alt=\"After contact sheet\" src=\"data:image/png;base64," << b64a << "\">\n";
    if (b64b.empty() || b64a.empty()) h << "<p class=\"muted\">" << htmlEscape(stackErr) << "</p>\n";
    auto warnList = [&](const char* title, const Json& m) {
        const Json* w = m.find("warnings");
        h << "<h3>" << title << " warnings</h3><ul>";
        if (w && w->isArray()) for (const auto& x : w->items()) if (x.isString()) h << "<li>" << htmlEscape(x.asString()) << "</li>";
        h << "</ul>";
    };
    warnList("Before", b.m);
    warnList("After", a.m);
    h << "</body></html>\n";
    if (!writeFile(out, h.str())) {
        printJson(failJson("report", "cannot write report '" + out + "'"));
        return 1;
    }
    Json summary = Json::makeObject();
    summary.set("tool", str("physics_gym"));
    summary.set("command", str("report"));
    summary.set("verdict", str(cmp.verdict));
    summary.set("reasons", stringsJson(cmp.reasons));
    summary.set("improved_metrics", num(cmp.improved));
    summary.set("regressed_metrics", num(cmp.regressed));
    summary.set("report", str(out));
    if (haveStack) summary.set("stacked_png", str(stacked));
    summary.set("metrics_diff", cmp.table);
    if (!quiet) printJson(summary);
    return 0;
}

// ------------------------------------------------------------------ guard
struct Candidate {
    std::string label;
    std::string path;
};

int cmdGuard(const std::vector<std::string>& args) {
    RunOptions base;
    std::string candDir, outDir;
    std::vector<std::string> candFiles;
    int maxIters = 5;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--theme" && i + 1 < args.size()) base.theme = args[++i];
        else if (a == "--config" && i + 1 < args.size()) base.config = args[++i];
        else if (a == "--scene" && i + 1 < args.size()) base.scene = args[++i];
        else if (a == "--candidates" && i + 1 < args.size()) candDir = args[++i];
        else if (a == "--candidate" && i + 1 < args.size()) candFiles.push_back(args[++i]);
        else if (a == "--out-dir" && i + 1 < args.size()) outDir = args[++i];
        else if (a == "--frames" && i + 1 < args.size()) base.frames = std::max(1, std::min(12, std::atoi(args[++i].c_str())));
        else if (a == "--max-iters" && i + 1 < args.size()) {
            maxIters = std::atoi(args[++i].c_str());
            if (maxIters < 1) { printJson(failJson("guard", "--max-iters must be >= 1")); return 1; }
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: physics_gym guard (--theme <theme.json> | --config <cfg.json> | --scene <name>) --out-dir <dir>\n"
                      << "                         [--candidates <dir> | --candidate <cfg.json> ...] [--max-iters 5] [--frames 5]\n"
                      << "Exit codes: 0 final accepted config passes, 2 final accepted config does not pass, 1 invalid baseline/usage, 3 audit failed\n";
            return 0;
        } else {
            printJson(failJson("guard", "unknown or incomplete argument '" + a + "'"));
            return 1;
        }
    }
    if (outDir.empty() || (base.theme.empty() && base.config.empty() && base.scene.empty())) {
        printJson(failJson("guard", "guard needs a baseline (--theme/--config/--scene) and --out-dir"));
        return 1;
    }
    makeDir(outDir);

    // candidates
    std::vector<Candidate> cands;
    if (!candDir.empty()) {
        if (!isDir(candDir)) { printJson(failJson("guard", "candidates dir '" + candDir + "' not found")); return 1; }
        for (const auto& n : listDir(candDir)) if (endsWith(n, ".json")) cands.push_back({n, joinPath(candDir, n)});
    }
    for (const auto& f : candFiles) cands.push_back({baseOf(f), f});

    Json history = Json::makeArray();
    std::string jsonl;
    auto record = [&](Json e) {
        jsonl += e.dump(false) + "\n";
        history.push(std::move(e));
    };

    // 1. audit-first on the baseline
    bool baselineIsTheme = !base.theme.empty();
    std::string baselinePath = baselineIsTheme ? base.theme : base.config;
    if (!baselineIsTheme && !base.config.empty()) {
        std::string t;
        if (readFile(base.config, t)) { try { baselineIsTheme = isThemeDocument(Json::parse(t)); } catch (...) {} }
    }
    {
        Json audit = Json::makeObject();
        bool auditOk = true;
        std::string why;
        if (baselineIsTheme) {
#if MPHYS_HAVE_THEME_SCHEMA
            auto lr = mphys_theme::loadThemeConfigFromFile(baselinePath);
            auditOk = lr.ok;
            audit.set("schema_valid", boolean(lr.ok));
            audit.set("schema_diagnostics", diagnosticsJson(lr));
            if (lr.ok) {
                Audit a = auditTheme(lr.config);
                audit.set("warnings", stringsJson(a.warnings));
            } else why = "baseline theme failed schema validation";
#else
            auditOk = false;
            why = kNoThemeSchema;
#endif
        } else if (!base.config.empty() && !isFile(base.config)) {
            auditOk = false; why = "cannot read baseline config '" + base.config + "'";
        } else if (!base.scene.empty()) {
            bool known = false;
            for (const auto& s : sceneRegistry()) if (s.id == base.scene) known = true;
            if (!known) { auditOk = false; why = "unknown scene '" + base.scene + "'"; }
        }
        audit.set("ok", boolean(auditOk));
        Json e = Json::makeObject();
        e.set("iteration", num(0));
        e.set("stage", str("audit"));
        e.set("config", str(baselinePath.empty() ? "scene:" + base.scene : baselinePath));
        e.set("audit", audit);
        e.set("decision", str(auditOk ? "audit_passed" : "audit_failed_stop"));
        record(e);
        if (!auditOk) {
            writeFile(joinPath(outDir, "history.json"), history.dump(true) + "\n");
            writeFile(joinPath(outDir, "runs.jsonl"), jsonl);
            Json r = failJson("guard", why.empty() ? "audit failed" : why, 3);
            r.set("history", history);
            printJson(r);
            return 3;
        }
    }

    // 2. baseline run
    const std::string baseDir = joinPath(outDir, "iter_00_baseline");
    RunRecord b;
    {
        RunOptions bo = base;
        bo.outDir = baseDir;
        b = runAny(bo, true);
    }
    if (b.exitCode == 1) {
        Json r = failJson("guard", b.error);
        printJson(r);
        return 1;
    }
    Json bestMetrics = b.metrics;
    std::string bestPath = baselinePath;
    std::string bestDir = baseDir;
    std::string bestLabel = "baseline";
    {
        Json e = Json::makeObject();
        e.set("iteration", num(0));
        e.set("stage", str("baseline"));
        e.set("config", str(baselinePath.empty() ? "scene:" + base.scene : baselinePath));
        e.set("passed", boolean(jbool(b.metrics, "passed")));
        e.set("score", num(jnum(b.metrics, "score")));
        e.set("decision", str("accepted_as_best"));
        e.set("run_dir", str(baseDir));
        record(e);
    }

    auto violations = [](const Json& m) {
        const Json* mm = m.find("metrics");
        double v = 0;
        if (mm) {
            v += std::max(0.0, jnum(*mm, "out_of_bounds"));
            // Acceptance uses the final-frame overlap; the cumulative count includes
            // transient touch-downs on static shelves and must not trigger a rollback.
            if (mm->find("avoidance_overlaps_final")) v += std::max(0.0, jnum(*mm, "avoidance_overlaps_final"));
            else v += std::max(0.0, jnum(*mm, "avoidance_overlaps"));
            if (mm->find("finite") && jnum(*mm, "finite") == 0) v += 1;
        }
        return v;
    };

    int iterations = 0;
    std::string stopReason;
    bool bestPassed = jbool(bestMetrics, "passed");
    if (bestPassed) stopReason = "early_stop_baseline_passed";
    for (size_t ci = 0; ci < cands.size() && !bestPassed; ++ci) {
        if (iterations >= maxIters) { stopReason = "max_iterations_reached"; break; }
        ++iterations;
        const Candidate& c = cands[ci];
        char buf[32];
        std::snprintf(buf, sizeof(buf), "iter_%02d", iterations);
        const std::string runDir = joinPath(outDir, std::string(buf) + "_" + c.label);
        Json e = Json::makeObject();
        e.set("iteration", num(iterations));
        e.set("stage", str("candidate"));
        e.set("candidate", str(c.path));
        e.set("run_dir", str(runDir));

        // audit candidate first
        bool candTheme = false;
        std::string t;
        bool readable = readFile(c.path, t);
        Json doc;
        bool parsed = false;
        if (readable) { try { doc = Json::parse(t); parsed = true; } catch (...) {} }
        if (parsed) candTheme = isThemeDocument(doc);
        bool auditOk = readable && parsed;
        std::string auditMsg;
        if (!readable) auditMsg = "candidate unreadable";
        else if (!parsed) auditMsg = "candidate is not valid JSON";
        else if (candTheme) {
#if MPHYS_HAVE_THEME_SCHEMA
            auto lr = mphys_theme::loadThemeConfigFromString(t);
            auditOk = lr.ok;
            if (!lr.ok) auditMsg = "candidate failed theme schema validation: " + lr.summary();
#else
            auditOk = false;
            auditMsg = kNoThemeSchema;
#endif
        }
        if (!auditOk) {
            e.set("decision", str("rejected_audit_failed"));
            e.set("reason", str(auditMsg));
            record(e);
            continue;
        }
        RunOptions co;
        co.frames = base.frames;
        co.outDir = runDir;
        if (candTheme) co.theme = c.path; else co.config = c.path;
        RunRecord r = runAny(co, true);
        if (r.exitCode == 1) {
            e.set("decision", str("rejected_invalid"));
            e.set("reason", str(r.error));
            record(e);
            continue;
        }
        const bool cp = jbool(r.metrics, "passed");
        const double cs = jnum(r.metrics, "score");
        const bool bp = jbool(bestMetrics, "passed");
        const double bs = jnum(bestMetrics, "score");
        e.set("passed", boolean(cp));
        e.set("score", num(cs));
        e.set("best_score_before", num(bs));
        const bool newViol = violations(r.metrics) > violations(bestMetrics);
        bool regress = false;
        std::string reason;
        if (bp && !cp) { regress = true; reason = "candidate fails acceptance while best passes"; }
        else if (cp && !bp) { regress = false; }  // a passing candidate is never rolled back against a failing best
        else if (newViol) { regress = true; reason = "candidate introduces new violations"; }
        else if (cp == bp && cs < bs - 1e-9) { regress = true; reason = "candidate score " + fmt(cs, 4) + " < best score " + fmt(bs, 4); }
        if (regress) {
            e.set("decision", str("rejected_regression_rollback"));
            e.set("reason", str(reason));
            e.set("rolled_back_to", str(bestLabel));
            record(e);
            continue;
        }
        const bool better = (cp && !bp) || (cp == bp && cs > bs + 1e-9);
        if (better) {
            bestMetrics = r.metrics;
            bestPath = c.path;
            bestDir = runDir;
            bestLabel = c.label;
            bestPassed = cp;
            e.set("decision", str("accepted_new_best"));
        } else {
            e.set("decision", str("rejected_no_improvement"));
            e.set("reason", str("candidate does not improve on best-so-far"));
        }
        record(e);
        if (bestPassed) { stopReason = "early_stop_all_metrics_passed"; break; }
    }
    if (stopReason.empty()) stopReason = bestPassed ? "early_stop_all_metrics_passed" : "candidates_exhausted";

    // final artifacts
    const std::string finalDir = joinPath(outDir, "final");
    makeDir(finalDir);
    if (!bestPath.empty() && isFile(bestPath)) copyFile(bestPath, joinPath(finalDir, "best_config.json"));
    copyFile(joinPath(bestDir, "metrics.json"), joinPath(finalDir, "metrics.json"));
    copyFile(joinPath(bestDir, "contact_sheet.png"), joinPath(finalDir, "contact_sheet.png"));

    std::vector<std::string> rargs = {"report", "--before", baseDir, "--after", finalDir, "--out", joinPath(outDir, "report.html")};
    cmdReport(rargs, true);

    Json summary = Json::makeObject();
    summary.set("tool", str("physics_gym"));
    summary.set("command", str("guard"));
    summary.set("baseline_passed", boolean(jbool(b.metrics, "passed")));
    summary.set("baseline_score", num(jnum(b.metrics, "score")));
    summary.set("final_passed", boolean(bestPassed));
    summary.set("final_score", num(jnum(bestMetrics, "score")));
    summary.set("final_config", str(bestPath.empty() ? "scene:" + base.scene : bestPath));
    summary.set("final_label", str(bestLabel));
    summary.set("iterations_used", num(iterations));
    summary.set("max_iters", num(maxIters));
    summary.set("stop_reason", str(stopReason));
    int rejected = 0, rollbacks = 0;
    for (const auto& h : history.items()) {
        const std::string d = h.find("decision")->asString();
        if (d.rfind("rejected", 0) == 0) ++rejected;
        if (d == "rejected_regression_rollback") ++rollbacks;
    }
    summary.set("rejected_candidates", num(rejected));
    summary.set("regression_rollbacks", num(rollbacks));
    summary.set("report", str(joinPath(outDir, "report.html")));
    summary.set("history", history);
    writeFile(joinPath(outDir, "history.json"), history.dump(true) + "\n");
    writeFile(joinPath(outDir, "runs.jsonl"), jsonl);
    writeFile(joinPath(outDir, "guard_summary.json"), summary.dump(true) + "\n");
    printJson(summary);
    return bestPassed ? 0 : 2;
}

}  // namespace

bool isAgentCommand(const std::string& name) {
    return name == "doctor" || name == "inspect" || name == "run" || name == "report" || name == "guard";
}

int runAgentCommand(const std::string& exePath, const std::vector<std::string>& args) {
    if (args.empty()) return 1;
    const std::string& c = args[0];
    if (c == "doctor") return cmdDoctor(exePath, args);
    if (c == "inspect") return cmdInspect(args);
    if (c == "run") return cmdRun(args);
    if (c == "report") return cmdReport(args);
    if (c == "guard") return cmdGuard(args);
    return 1;
}

}  // namespace agent
}  // namespace mphys_gym
