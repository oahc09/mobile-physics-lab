#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace mphys_gym {

struct RGB { uint8_t r, g, b; };

// Minimal RGB8 software raster canvas (zero third-party dependencies).
class Canvas {
public:
    Canvas(int w, int h, RGB bg);
    int width() const { return w_; }
    int height() const { return h_; }
    void setPixel(int x, int y, RGB c);
    void fillRect(int x, int y, int w, int h, RGB c);
    void rectOutline(int x, int y, int w, int h, RGB c);
    void line(double x0, double y0, double x1, double y1, RGB c);
    void fillCircle(double cx, double cy, double r, RGB c);
    void fillPolygon(const std::vector<std::pair<double, double>>& pts, RGB c);
    void polygonOutline(const std::vector<std::pair<double, double>>& pts, RGB c);
    // 5x7 bitmap font, uppercase ASCII; returns advance width in pixels.
    void text(int x, int y, const std::string& s, RGB c, int scale = 1);
    static int textWidth(const std::string& s, int scale = 1);
    void blit(const Canvas& src, int dx, int dy);
    const std::vector<uint8_t>& rgb() const { return px_; }

private:
    int w_, h_;
    std::vector<uint8_t> px_;
};

// Writes an RGB8 PNG using stored (uncompressed) deflate blocks + CRC32/Adler32.
bool writePngRGB(const std::string& path, const Canvas& c);

} // namespace mphys_gym
