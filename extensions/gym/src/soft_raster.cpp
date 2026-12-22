#include "mphys_ext/gym/soft_raster.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>

namespace mphys_gym {

namespace {
// 5x7 glyphs for ASCII 32..95 (space .. underscore). Each row is 5 bits, MSB = left.
const uint8_t kFont[64][7] = {
    {0,0,0,0,0,0,0},             // space
    {4,4,4,4,4,0,4},             // !
    {10,10,0,0,0,0,0},           // "
    {10,31,10,10,31,10,0},       // #
    {4,15,20,14,5,30,4},         // $
    {24,25,2,4,8,19,3},          // %
    {12,18,20,8,21,18,13},       // &
    {4,4,0,0,0,0,0},             // '
    {2,4,8,8,8,4,2},             // (
    {8,4,2,2,2,4,8},             // )
    {0,4,21,14,21,4,0},          // *
    {0,4,4,31,4,4,0},            // +
    {0,0,0,0,0,4,8},             // ,
    {0,0,0,31,0,0,0},            // -
    {0,0,0,0,0,0,4},             // .
    {1,1,2,4,8,16,16},           // /
    {14,17,19,21,25,17,14},      // 0
    {4,12,4,4,4,4,14},           // 1
    {14,17,1,2,4,8,31},          // 2
    {31,2,4,2,1,17,14},          // 3
    {2,6,10,18,31,2,2},          // 4
    {31,16,30,1,1,17,14},        // 5
    {6,8,16,30,17,17,14},        // 6
    {31,1,2,4,8,8,8},            // 7
    {14,17,17,14,17,17,14},      // 8
    {14,17,17,15,1,2,12},        // 9
    {0,4,0,0,0,4,0},             // :
    {0,4,0,0,0,4,8},             // ;
    {2,4,8,16,8,4,2},            // <
    {0,0,31,0,31,0,0},           // =
    {8,4,2,1,2,4,8},             // >
    {14,17,1,2,4,0,4},           // ?
    {14,17,23,21,23,16,14},      // @
    {14,17,17,31,17,17,17},      // A
    {30,17,17,30,17,17,30},      // B
    {14,17,16,16,16,17,14},      // C
    {30,17,17,17,17,17,30},      // D
    {31,16,16,30,16,16,31},      // E
    {31,16,16,30,16,16,16},      // F
    {14,17,16,23,17,17,15},      // G
    {17,17,17,31,17,17,17},      // H
    {14,4,4,4,4,4,14},           // I
    {7,2,2,2,2,18,12},           // J
    {17,18,20,24,20,18,17},      // K
    {16,16,16,16,16,16,31},      // L
    {17,27,21,21,17,17,17},      // M
    {17,25,21,19,17,17,17},      // N
    {14,17,17,17,17,17,14},      // O
    {30,17,17,30,16,16,16},      // P
    {14,17,17,17,21,18,13},      // Q
    {30,17,17,30,20,18,17},      // R
    {15,16,16,14,1,1,30},        // S
    {31,4,4,4,4,4,4},            // T
    {17,17,17,17,17,17,14},      // U
    {17,17,17,17,17,10,4},       // V
    {17,17,17,21,21,21,10},      // W
    {17,17,10,4,10,17,17},       // X
    {17,17,10,4,4,4,4},          // Y
    {31,1,2,4,8,16,31},          // Z
    {14,8,8,8,8,8,14},           // [
    {16,16,8,4,2,1,1},           // backslash
    {14,2,2,2,2,2,14},           // ]
    {4,10,17,0,0,0,0},           // ^
    {0,0,0,0,0,0,31},            // _
};

uint32_t crc32Update(uint32_t crc, const uint8_t* data, size_t n) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        init = true;
    }
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return crc;
}

void putBE32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x >> 24));
    v.push_back(static_cast<uint8_t>(x >> 16));
    v.push_back(static_cast<uint8_t>(x >> 8));
    v.push_back(static_cast<uint8_t>(x));
}

void chunk(std::vector<uint8_t>& out, const char* type, const std::vector<uint8_t>& data) {
    putBE32(out, static_cast<uint32_t>(data.size()));
    const size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    uint32_t crc = crc32Update(0xFFFFFFFFu, out.data() + start, out.size() - start) ^ 0xFFFFFFFFu;
    putBE32(out, crc);
}
} // namespace

Canvas::Canvas(int w, int h, RGB bg) : w_(w), h_(h), px_(static_cast<size_t>(w) * static_cast<size_t>(h) * 3) {
    fillRect(0, 0, w, h, bg);
}

void Canvas::setPixel(int x, int y, RGB c) {
    if (x < 0 || y < 0 || x >= w_ || y >= h_) return;
    const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w_) + static_cast<size_t>(x)) * 3;
    px_[i] = c.r; px_[i + 1] = c.g; px_[i + 2] = c.b;
}

void Canvas::fillRect(int x, int y, int w, int h, RGB c) {
    for (int j = y; j < y + h; ++j)
        for (int i = x; i < x + w; ++i) setPixel(i, j, c);
}

void Canvas::rectOutline(int x, int y, int w, int h, RGB c) {
    line(x, y, x + w - 1, y, c);
    line(x, y + h - 1, x + w - 1, y + h - 1, c);
    line(x, y, x, y + h - 1, c);
    line(x + w - 1, y, x + w - 1, y + h - 1, c);
}

void Canvas::line(double x0, double y0, double x1, double y1, RGB c) {
    const double dx = x1 - x0, dy = y1 - y0;
    const int steps = static_cast<int>(std::ceil(std::max(std::abs(dx), std::abs(dy))));
    if (steps <= 0) { setPixel(static_cast<int>(std::lround(x0)), static_cast<int>(std::lround(y0)), c); return; }
    for (int i = 0; i <= steps; ++i) {
        const double t = static_cast<double>(i) / steps;
        setPixel(static_cast<int>(std::lround(x0 + dx * t)), static_cast<int>(std::lround(y0 + dy * t)), c);
    }
}

void Canvas::fillCircle(double cx, double cy, double r, RGB c) {
    const int x0 = static_cast<int>(std::floor(cx - r)), x1 = static_cast<int>(std::ceil(cx + r));
    const int y0 = static_cast<int>(std::floor(cy - r)), y1 = static_cast<int>(std::ceil(cy + r));
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            const double dx = x - cx, dy = y - cy;
            if (dx * dx + dy * dy <= r * r) setPixel(x, y, c);
        }
}

void Canvas::fillPolygon(const std::vector<std::pair<double, double>>& pts, RGB c) {
    if (pts.size() < 3) return;
    double minY = pts[0].second, maxY = pts[0].second;
    for (const auto& p : pts) { minY = std::min(minY, p.second); maxY = std::max(maxY, p.second); }
    const int y0 = std::max(0, static_cast<int>(std::floor(minY)));
    const int y1 = std::min(h_ - 1, static_cast<int>(std::ceil(maxY)));
    for (int y = y0; y <= y1; ++y) {
        const double sy = y + 0.5;
        std::vector<double> xs;
        for (size_t i = 0; i < pts.size(); ++i) {
            const auto& a = pts[i];
            const auto& b = pts[(i + 1) % pts.size()];
            if ((a.second <= sy && b.second > sy) || (b.second <= sy && a.second > sy)) {
                const double t = (sy - a.second) / (b.second - a.second);
                xs.push_back(a.first + t * (b.first - a.first));
            }
        }
        std::sort(xs.begin(), xs.end());
        for (size_t k = 0; k + 1 < xs.size(); k += 2) {
            const int xa = static_cast<int>(std::lround(xs[k]));
            const int xb = static_cast<int>(std::lround(xs[k + 1]));
            for (int x = xa; x <= xb; ++x) setPixel(x, y, c);
        }
    }
}

void Canvas::polygonOutline(const std::vector<std::pair<double, double>>& pts, RGB c) {
    if (pts.size() < 2) return;
    for (size_t i = 0; i < pts.size(); ++i) {
        const auto& a = pts[i];
        const auto& b = pts[(i + 1) % pts.size()];
        line(a.first, a.second, b.first, b.second, c);
    }
}

int Canvas::textWidth(const std::string& s, int scale) {
    return static_cast<int>(s.size()) * 6 * scale;
}

void Canvas::text(int x, int y, const std::string& s, RGB c, int scale) {
    int cx = x;
    for (char ch : s) {
        unsigned u = static_cast<unsigned char>(ch);
        if (u >= 'a' && u <= 'z') u -= 32;
        if (u < 32 || u > 95) u = '?';
        const uint8_t* g = kFont[u - 32];
        for (int row = 0; row < 7; ++row)
            for (int col = 0; col < 5; ++col)
                if (g[row] & (1 << (4 - col)))
                    fillRect(cx + col * scale, y + row * scale, scale, scale, c);
        cx += 6 * scale;
    }
}

void Canvas::blit(const Canvas& src, int dx, int dy) {
    for (int y = 0; y < src.h_; ++y)
        for (int x = 0; x < src.w_; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(src.w_) + static_cast<size_t>(x)) * 3;
            setPixel(dx + x, dy + y, {src.px_[i], src.px_[i + 1], src.px_[i + 2]});
        }
}

bool writePngRGB(const std::string& path, const Canvas& c) {
    const int w = c.width(), h = c.height();
    // Raw filtered scanlines
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (static_cast<size_t>(w) * 3 + 1));
    const auto& px = c.rgb();
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        const size_t off = static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        raw.insert(raw.end(), px.begin() + static_cast<std::ptrdiff_t>(off),
                   px.begin() + static_cast<std::ptrdiff_t>(off + static_cast<size_t>(w) * 3));
    }
    // zlib stream with stored deflate blocks
    std::vector<uint8_t> z;
    z.push_back(0x78);
    z.push_back(0x01);
    size_t pos = 0;
    do {
        const size_t n = std::min<size_t>(65535, raw.size() - pos);
        const bool last = (pos + n >= raw.size());
        z.push_back(last ? 1 : 0);
        z.push_back(static_cast<uint8_t>(n & 0xFF));
        z.push_back(static_cast<uint8_t>((n >> 8) & 0xFF));
        z.push_back(static_cast<uint8_t>(~n & 0xFF));
        z.push_back(static_cast<uint8_t>((~n >> 8) & 0xFF));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.begin() + static_cast<std::ptrdiff_t>(pos + n));
        pos += n;
    } while (pos < raw.size());
    uint32_t a = 1, b = 0;
    for (uint8_t byte : raw) { a = (a + byte) % 65521; b = (b + a) % 65521; }
    putBE32(z, (b << 16) | a);

    std::vector<uint8_t> out = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> ihdr;
    putBE32(ihdr, static_cast<uint32_t>(w));
    putBE32(ihdr, static_cast<uint32_t>(h));
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(2);  // color type RGB
    ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
    chunk(out, "IHDR", ihdr);
    chunk(out, "IDAT", z);
    chunk(out, "IEND", {});

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

} // namespace mphys_gym
