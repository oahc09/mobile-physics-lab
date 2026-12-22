#include "sdl3_backend.hpp"

#include <SDL3/SDL.h>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_sdlrenderer3.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace mphys_vis {

namespace {

constexpr float kPiF = 3.14159265358979323846f;

inline SDL_FColor toFColor(const ColorRGBA& c, float scale = 1.0f) {
    return {
        std::min(1.0f, (static_cast<float>(c.r) / 255.0f) * scale),
        std::min(1.0f, (static_cast<float>(c.g) / 255.0f) * scale),
        std::min(1.0f, (static_cast<float>(c.b) / 255.0f) * scale),
        static_cast<float>(c.a) / 255.0f
    };
}

inline void setColor(SDL_Renderer* r, const ColorRGBA& c) {
    SDL_SetRenderDrawColor(r, c.r, c.g, c.b, c.a);
}
void applyDarkImGuiStyle() {
    ImGui::StyleColorsDark();
    ImGuiStyle& st = ImGui::GetStyle();
    st.WindowRounding = 0.0f;
    st.ChildRounding = 4.0f;
    st.FrameRounding = 4.0f;
    st.PopupRounding = 4.0f;
    st.ScrollbarRounding = 4.0f;
    st.GrabRounding = 4.0f;
    st.WindowBorderSize = 1.0f;
    st.FrameBorderSize = 1.0f;
    st.WindowPadding = ImVec2(12.0f, 10.0f);
    st.FramePadding = ImVec2(8.0f, 4.0f);
    st.ItemSpacing = ImVec2(8.0f, 6.0f);

    ImVec4* c = st.Colors;
    c[ImGuiCol_WindowBg]         = ImVec4(0.075f, 0.106f, 0.161f, 0.98f);
    c[ImGuiCol_TitleBg]          = ImVec4(0.090f, 0.133f, 0.204f, 1.00f);
    c[ImGuiCol_TitleBgActive]    = ImVec4(0.110f, 0.165f, 0.255f, 1.00f);
    c[ImGuiCol_Border]           = ImVec4(0.200f, 0.267f, 0.376f, 1.00f);
    c[ImGuiCol_FrameBg]          = ImVec4(0.118f, 0.161f, 0.235f, 1.00f);
    c[ImGuiCol_FrameBgHovered]   = ImVec4(0.165f, 0.227f, 0.329f, 1.00f);
    c[ImGuiCol_FrameBgActive]    = ImVec4(0.196f, 0.278f, 0.400f, 1.00f);
    c[ImGuiCol_SliderGrab]       = ImVec4(0.220f, 0.741f, 0.973f, 1.00f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.490f, 0.827f, 0.988f, 1.00f);
    c[ImGuiCol_CheckMark]        = ImVec4(0.204f, 0.827f, 0.600f, 1.00f);
    c[ImGuiCol_Button]           = ImVec4(0.145f, 0.220f, 0.345f, 1.00f);
    c[ImGuiCol_ButtonHovered]    = ImVec4(0.196f, 0.310f, 0.486f, 1.00f);
    c[ImGuiCol_ButtonActive]     = ImVec4(0.220f, 0.420f, 0.640f, 1.00f);
    c[ImGuiCol_Header]           = ImVec4(0.157f, 0.243f, 0.376f, 1.00f);
    c[ImGuiCol_HeaderHovered]    = ImVec4(0.204f, 0.329f, 0.502f, 1.00f);
    c[ImGuiCol_Separator]        = ImVec4(0.216f, 0.290f, 0.412f, 1.00f);
    c[ImGuiCol_Text]             = ImVec4(0.925f, 0.949f, 0.976f, 1.00f);
}


// ---------------- Minimal 5x7 Bitmap Font (zero external font deps) ----------------
const uint8_t* glyph5x7(char rawCh) {
    char ch = static_cast<char>(std::toupper(static_cast<unsigned char>(rawCh)));
    static const uint8_t kSpace[7] = {0,0,0,0,0,0,0};
    switch (ch) {
        case '0': { static const uint8_t g[7]={0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}; return g; }
        case '1': { static const uint8_t g[7]={0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}; return g; }
        case '2': { static const uint8_t g[7]={0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}; return g; }
        case '3': { static const uint8_t g[7]={0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}; return g; }
        case '4': { static const uint8_t g[7]={0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}; return g; }
        case '5': { static const uint8_t g[7]={0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}; return g; }
        case '6': { static const uint8_t g[7]={0x0E,0x10,0x10,0x1E,0x11,0x11,0x0E}; return g; }
        case '7': { static const uint8_t g[7]={0x1F,0x01,0x02,0x04,0x08,0x08,0x08}; return g; }
        case '8': { static const uint8_t g[7]={0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}; return g; }
        case '9': { static const uint8_t g[7]={0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E}; return g; }
        case 'A': { static const uint8_t g[7]={0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}; return g; }
        case 'B': { static const uint8_t g[7]={0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}; return g; }
        case 'C': { static const uint8_t g[7]={0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}; return g; }
        case 'D': { static const uint8_t g[7]={0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}; return g; }
        case 'E': { static const uint8_t g[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}; return g; }
        case 'F': { static const uint8_t g[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}; return g; }
        case 'G': { static const uint8_t g[7]={0x0E,0x11,0x10,0x17,0x11,0x11,0x0E}; return g; }
        case 'H': { static const uint8_t g[7]={0x11,0x11,0x11,0x1F,0x11,0x11,0x11}; return g; }
        case 'I': { static const uint8_t g[7]={0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}; return g; }
        case 'J': { static const uint8_t g[7]={0x07,0x02,0x02,0x02,0x02,0x12,0x0C}; return g; }
        case 'K': { static const uint8_t g[7]={0x11,0x12,0x14,0x18,0x14,0x12,0x11}; return g; }
        case 'L': { static const uint8_t g[7]={0x10,0x10,0x10,0x10,0x10,0x10,0x1F}; return g; }
        case 'M': { static const uint8_t g[7]={0x11,0x1B,0x15,0x15,0x11,0x11,0x11}; return g; }
        case 'N': { static const uint8_t g[7]={0x11,0x19,0x15,0x13,0x11,0x11,0x11}; return g; }
        case 'O': { static const uint8_t g[7]={0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}; return g; }
        case 'P': { static const uint8_t g[7]={0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}; return g; }
        case 'Q': { static const uint8_t g[7]={0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}; return g; }
        case 'R': { static const uint8_t g[7]={0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}; return g; }
        case 'S': { static const uint8_t g[7]={0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}; return g; }
        case 'T': { static const uint8_t g[7]={0x1F,0x04,0x04,0x04,0x04,0x04,0x04}; return g; }
        case 'U': { static const uint8_t g[7]={0x11,0x11,0x11,0x11,0x11,0x11,0x0E}; return g; }
        case 'V': { static const uint8_t g[7]={0x11,0x11,0x11,0x11,0x11,0x0A,0x04}; return g; }
        case 'W': { static const uint8_t g[7]={0x11,0x11,0x11,0x15,0x15,0x1B,0x11}; return g; }
        case 'X': { static const uint8_t g[7]={0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}; return g; }
        case 'Y': { static const uint8_t g[7]={0x11,0x11,0x0A,0x04,0x04,0x04,0x04}; return g; }
        case 'Z': { static const uint8_t g[7]={0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}; return g; }
        case ':': { static const uint8_t g[7]={0x00,0x04,0x04,0x00,0x04,0x04,0x00}; return g; }
        case '.': { static const uint8_t g[7]={0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}; return g; }
        case ',': { static const uint8_t g[7]={0x00,0x00,0x00,0x00,0x04,0x04,0x08}; return g; }
        case '-': { static const uint8_t g[7]={0x00,0x00,0x00,0x1F,0x00,0x00,0x00}; return g; }
        case '+': { static const uint8_t g[7]={0x00,0x04,0x04,0x1F,0x04,0x04,0x00}; return g; }
        case '/': { static const uint8_t g[7]={0x01,0x02,0x02,0x04,0x08,0x08,0x10}; return g; }
        case '%': { static const uint8_t g[7]={0x19,0x1A,0x02,0x04,0x08,0x0B,0x13}; return g; }
        case '(': { static const uint8_t g[7]={0x02,0x04,0x08,0x08,0x08,0x04,0x02}; return g; }
        case ')': { static const uint8_t g[7]={0x08,0x04,0x02,0x02,0x02,0x04,0x08}; return g; }
        case '[': { static const uint8_t g[7]={0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}; return g; }
        case ']': { static const uint8_t g[7]={0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}; return g; }
        case '=': { static const uint8_t g[7]={0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}; return g; }
        case '>': { static const uint8_t g[7]={0x08,0x04,0x02,0x01,0x02,0x04,0x08}; return g; }
        case '<': { static const uint8_t g[7]={0x02,0x04,0x08,0x10,0x08,0x04,0x02}; return g; }
        case '^': { static const uint8_t g[7]={0x04,0x0A,0x11,0x00,0x00,0x00,0x00}; return g; }
        case '_': { static const uint8_t g[7]={0x00,0x00,0x00,0x00,0x00,0x00,0x1F}; return g; }
        case '!': { static const uint8_t g[7]={0x04,0x04,0x04,0x04,0x04,0x00,0x04}; return g; }
        case '|': { static const uint8_t g[7]={0x04,0x04,0x04,0x04,0x04,0x04,0x04}; return g; }
        default:  return kSpace;
    }
}

void drawText(SDL_Renderer* r, float x, float y, const std::string& text,
              const ColorRGBA& col, int scale = 1) {
    setColor(r, col);
    const float s = static_cast<float>(scale);
    float cx = x;
    for (char ch : text) {
        const uint8_t* rows = glyph5x7(ch);
        for (int row = 0; row < 7; ++row) {
            uint8_t bits = rows[row];
            for (int colBit = 0; colBit < 5; ++colBit) {
                if (bits & (1u << (4 - colBit))) {
                    SDL_FRect px{cx + static_cast<float>(colBit) * s, y + static_cast<float>(row) * s, s, s};
                    SDL_RenderFillRect(r, &px);
                }
            }
        }
        cx += 6.0f * s;
    }
}

float textWidth(const std::string& text, int scale = 1) {
    return static_cast<float>(text.size()) * 6.0f * static_cast<float>(scale);
}

// ---------------- Self-contained 3D math for backend projection ----------------
struct V3 {
    float x, y, z;
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float dot3(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3f(const V3& a, const V3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline V3 norm3(const V3& a) {
    float l = std::sqrt(dot3(a, a));
    return (l > 1e-6f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline V3 rotateQuat(const Quatf& q, const V3& v) {
    V3 qv{q.x, q.y, q.z};
    V3 t = cross3f(qv, v) * 2.0f;
    return v + t * q.w + cross3f(qv, t);
}

void drawFilledQuad(SDL_Renderer* r, const Float2 pts[4], const ColorRGBA& fill) {
    SDL_FColor fc = toFColor(fill);
    SDL_Vertex v[4];
    for (int i = 0; i < 4; ++i) {
        v[i].position = {pts[i].x, pts[i].y};
        v[i].color = fc;
        v[i].tex_coord = {0.0f, 0.0f};
    }
    const int indices[6] = {0, 1, 2, 0, 2, 3};
    SDL_RenderGeometry(r, nullptr, v, 4, indices, 6);
}

void drawThickLine(SDL_Renderer* r, Float2 a, Float2 b, const ColorRGBA& col, float thickness) {
    if (thickness <= 1.2f) {
        setColor(r, col);
        SDL_RenderLine(r, a.x, a.y, b.x, b.y);
        return;
    }
    float dx = b.x - a.x, dy = b.y - a.y;
    float len = std::sqrt(dx * dx + dy * dy);
    if (len < 1e-4f) return;
    float hw = thickness * 0.5f;
    float nx = -dy / len * hw;
    float ny =  dx / len * hw;
    Float2 q[4] = {{a.x + nx, a.y + ny}, {b.x + nx, b.y + ny}, {b.x - nx, b.y - ny}, {a.x - nx, a.y - ny}};
    drawFilledQuad(r, q, col);
}

void drawCircle2D(SDL_Renderer* r, Float2 c, float radPx, const ColorRGBA& fill, const ColorRGBA& out) {
    constexpr int kSeg = 32;
    SDL_FColor fc = toFColor(fill);
    SDL_Vertex verts[kSeg + 1];
    verts[0].position = {c.x, c.y};
    verts[0].color = fc;
    verts[0].tex_coord = {0, 0};
    for (int i = 0; i < kSeg; ++i) {
        float ang = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(kSeg);
        verts[i + 1].position = {c.x + std::cos(ang) * radPx, c.y + std::sin(ang) * radPx};
        verts[i + 1].color = fc;
        verts[i + 1].tex_coord = {0, 0};
    }
    int idx[kSeg * 3];
    for (int i = 0; i < kSeg; ++i) {
        idx[i * 3 + 0] = 0;
        idx[i * 3 + 1] = i + 1;
        idx[i * 3 + 2] = (i + 1) % kSeg + 1;
    }
    SDL_RenderGeometry(r, nullptr, verts, kSeg + 1, idx, kSeg * 3);

    setColor(r, out);
    for (int i = 0; i < kSeg; ++i) {
        const auto& p0 = verts[i + 1].position;
        const auto& p1 = verts[(i + 1) % kSeg + 1].position;
        SDL_RenderLine(r, p0.x, p0.y, p1.x, p1.y);
    }
}

void renderPanel2D(SDL_Renderer* r, const ViewportPanel& vp, const SDL_Rect& rect) {
    const float scale = static_cast<float>(rect.h) / std::max(0.1f, vp.cam2DViewHeight);
    const float cx = static_cast<float>(rect.x) + static_cast<float>(rect.w) * 0.5f;
    const float cy = static_cast<float>(rect.y) + static_cast<float>(rect.h) * 0.5f;

    auto toScreen = [&](Float2 w) -> Float2 {
        return {
            cx + (w.x - vp.cam2DCenter.x) * scale,
            cy - (w.y - vp.cam2DCenter.y) * scale
        };
    };

    // Subtle world grid
    if (vp.drawGrid2D) {
        float halfW = (static_cast<float>(rect.w) * 0.5f) / scale;
        float halfH = vp.cam2DViewHeight * 0.5f;
        float step = (vp.cam2DViewHeight > 20.0f) ? 5.0f : (vp.cam2DViewHeight > 6.0f ? 1.0f : 0.25f);
        setColor(r, {28, 38, 56, 255});
        for (float gx = std::floor((vp.cam2DCenter.x - halfW) / step) * step;
             gx <= vp.cam2DCenter.x + halfW; gx += step) {
            Float2 a = toScreen({gx, vp.cam2DCenter.y - halfH});
            Float2 b = toScreen({gx, vp.cam2DCenter.y + halfH});
            SDL_RenderLine(r, a.x, a.y, b.x, b.y);
        }
        for (float gy = std::floor((vp.cam2DCenter.y - halfH) / step) * step;
             gy <= vp.cam2DCenter.y + halfH; gy += step) {
            Float2 a = toScreen({vp.cam2DCenter.x - halfW, gy});
            Float2 b = toScreen({vp.cam2DCenter.x + halfW, gy});
            SDL_RenderLine(r, a.x, a.y, b.x, b.y);
        }
    }

    // 2D Scalar/Heatmap Grids
    for (const auto& grid : vp.grids2D) {
        if (grid.cols <= 0 || grid.rows <= 0 ||
            static_cast<int>(grid.cellColors.size()) < grid.cols * grid.rows) continue;
        float cw = grid.size.x / static_cast<float>(grid.cols);
        float ch = grid.size.y / static_cast<float>(grid.rows);
        for (int gy = 0; gy < grid.rows; ++gy) {
            for (int gx = 0; gx < grid.cols; ++gx) {
                Float2 p0 = toScreen({grid.origin.x + gx * cw, grid.origin.y + (gy + 1) * ch});
                Float2 p1 = toScreen({grid.origin.x + (gx + 1) * cw, grid.origin.y + gy * ch});
                SDL_FRect cellRect{p0.x, p0.y, std::max(1.0f, p1.x - p0.x + 0.6f), std::max(1.0f, p1.y - p0.y + 0.6f)};
                setColor(r, grid.cellColors[static_cast<size_t>(gy * grid.cols + gx)]);
                SDL_RenderFillRect(r, &cellRect);
            }
        }
    }

    // Boxes
    for (const auto& box : vp.boxes2D) {
        float c = std::cos(box.angleRad);
        float s = std::sin(box.angleRad);
        const Float2 loc[4] = {
            {-box.halfExtents.x, -box.halfExtents.y},
            { box.halfExtents.x, -box.halfExtents.y},
            { box.halfExtents.x,  box.halfExtents.y},
            {-box.halfExtents.x,  box.halfExtents.y}
        };
        Float2 sc[4];
        for (int i = 0; i < 4; ++i) {
            Float2 w{box.center.x + c * loc[i].x - s * loc[i].y,
                     box.center.y + s * loc[i].x + c * loc[i].y};
            sc[i] = toScreen(w);
        }
        drawFilledQuad(r, sc, box.fill);
        setColor(r, box.outline);
        for (int i = 0; i < 4; ++i) {
            SDL_RenderLine(r, sc[i].x, sc[i].y, sc[(i + 1) % 4].x, sc[(i + 1) % 4].y);
        }
    }

    // Circles
    for (const auto& cir : vp.circles2D) {
        drawCircle2D(r, toScreen(cir.center), std::max(2.0f, cir.radius * scale), cir.fill, cir.outline);
    }

    // Lines
    for (const auto& ln : vp.lines2D) {
        drawThickLine(r, toScreen(ln.a), toScreen(ln.b), ln.color, ln.thickness);
    }
}


inline float clamp01(float x) { return (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x); }


// ---------------- Linear / sRGB LUTs & ACES Filmic Tonemapping ----------------
const float* srgbToLinLUT() {
    static float lut[256];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 256; ++i) {
            float c = static_cast<float>(i) / 255.0f;
            lut[i] = std::pow(c, 2.2f);
        }
        init = true;
    }
    return lut;
}

inline uint8_t linToSrgbByte(float lin) {
    static uint8_t lut[4096];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 4096; ++i) {
            float c = static_cast<float>(i) / 4095.0f;
            float s = std::pow(c, 1.0f / 2.2f);
            int v = static_cast<int>(s * 255.0f + 0.5f);
            lut[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
        }
        init = true;
    }
    float c = clamp01(lin);
    return lut[static_cast<int>(c * 4095.0f + 0.5f)];
}

inline float acesTonemap(float x) {
    x = (x < 0.0f) ? 0.0f : x;
    return (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
}

// ---------------- Linear-Space Mipmap Pyramid + Trilinear Sampling ----------------
struct MipLevel {
    int w = 0;
    int h = 0;
    std::vector<float> rgba; // linear RGB + alpha, size w * h * 4
};

struct MipTexture {
    std::vector<MipLevel> levels;
};

MipTexture buildMipTexture(const TextureRGBA& src) {
    MipTexture mt;
    if (src.width <= 0 || src.height <= 0 || src.rgba.empty()) return mt;

    const float* s2l = srgbToLinLUT();
    MipLevel lv0;
    lv0.w = src.width;
    lv0.h = src.height;
    lv0.rgba.resize(static_cast<size_t>(lv0.w * lv0.h * 4));
    for (int i = 0; i < lv0.w * lv0.h; ++i) {
        const size_t o = static_cast<size_t>(i) * 4;
        lv0.rgba[o + 0] = s2l[src.rgba[o + 0]];
        lv0.rgba[o + 1] = s2l[src.rgba[o + 1]];
        lv0.rgba[o + 2] = s2l[src.rgba[o + 2]];
        lv0.rgba[o + 3] = static_cast<float>(src.rgba[o + 3]) * (1.0f / 255.0f);
    }
    mt.levels.push_back(std::move(lv0));

    while (mt.levels.back().w > 1 || mt.levels.back().h > 1) {
        const MipLevel& prev = mt.levels.back();
        MipLevel next;
        next.w = std::max(1, prev.w / 2);
        next.h = std::max(1, prev.h / 2);
        next.rgba.resize(static_cast<size_t>(next.w * next.h * 4));
        for (int y = 0; y < next.h; ++y) {
            int sy0 = std::min(prev.h - 1, y * 2);
            int sy1 = std::min(prev.h - 1, y * 2 + 1);
            for (int x = 0; x < next.w; ++x) {
                int sx0 = std::min(prev.w - 1, x * 2);
                int sx1 = std::min(prev.w - 1, x * 2 + 1);
                const float* p00 = &prev.rgba[(static_cast<size_t>(sy0 * prev.w + sx0)) * 4];
                const float* p10 = &prev.rgba[(static_cast<size_t>(sy0 * prev.w + sx1)) * 4];
                const float* p01 = &prev.rgba[(static_cast<size_t>(sy1 * prev.w + sx0)) * 4];
                const float* p11 = &prev.rgba[(static_cast<size_t>(sy1 * prev.w + sx1)) * 4];
                float* dst = &next.rgba[(static_cast<size_t>(y * next.w + x)) * 4];
                for (int c = 0; c < 4; ++c) {
                    dst[c] = 0.25f * (p00[c] + p10[c] + p01[c] + p11[c]);
                }
            }
        }
        mt.levels.push_back(std::move(next));
    }
    return mt;
}

inline void sampleMipLevelBilinear(const MipLevel& lv, float u, float v, float outRGBA[4]) {
    float uf = u - std::floor(u);
    float vf = v - std::floor(v);
    float fx = uf * static_cast<float>(lv.w) - 0.5f;
    float fy = vf * static_cast<float>(lv.h) - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float tx = fx - static_cast<float>(x0);
    float ty = fy - static_cast<float>(y0);

    auto wrap = [](int i, int n) { int m = i % n; return (m < 0) ? (m + n) : m; };
    int ix0 = wrap(x0, lv.w), ix1 = wrap(x0 + 1, lv.w);
    int iy0 = wrap(y0, lv.h), iy1 = wrap(y0 + 1, lv.h);

    const float* p00 = &lv.rgba[(static_cast<size_t>(iy0 * lv.w + ix0)) * 4];
    const float* p10 = &lv.rgba[(static_cast<size_t>(iy0 * lv.w + ix1)) * 4];
    const float* p01 = &lv.rgba[(static_cast<size_t>(iy1 * lv.w + ix0)) * 4];
    const float* p11 = &lv.rgba[(static_cast<size_t>(iy1 * lv.w + ix1)) * 4];

    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;

    for (int c = 0; c < 4; ++c) {
        outRGBA[c] = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
    }
}

inline void sampleMipTrilinear(const MipTexture& mt, float u, float v, float lod, float outRGBA[4]) {
    if (mt.levels.empty()) {
        outRGBA[0] = outRGBA[1] = outRGBA[2] = outRGBA[3] = 1.0f;
        return;
    }
    const int maxLv = static_cast<int>(mt.levels.size()) - 1;
    if (lod <= 0.0f || maxLv == 0) {
        sampleMipLevelBilinear(mt.levels[0], u, v, outRGBA);
        return;
    }
    if (lod >= static_cast<float>(maxLv)) {
        sampleMipLevelBilinear(mt.levels[static_cast<size_t>(maxLv)], u, v, outRGBA);
        return;
    }
    int l0 = static_cast<int>(std::floor(lod));
    int l1 = std::min(maxLv, l0 + 1);
    float f = lod - static_cast<float>(l0);
    float c0[4], c1[4];
    sampleMipLevelBilinear(mt.levels[static_cast<size_t>(l0)], u, v, c0);
    sampleMipLevelBilinear(mt.levels[static_cast<size_t>(l1)], u, v, c1);
    for (int c = 0; c < 4; ++c) {
        outRGBA[c] = c0[c] + (c1[c] - c0[c]) * f;
    }
}

// ---------------- 2x2 SSAA Linear-Space Software 3D Rasterizer ----------------
void rasterizeScene3D(SDL_Renderer* r, const ViewportPanel& vp,
                      const std::vector<TextureRGBA>& textures,
                      const SDL_Rect& rect,
                      const V3& eye, const V3& fwd, const V3& right, const V3& up,
                      float focal) {
    if ((vp.texturedMeshes.empty() && vp.spheres3D.empty()) || rect.w <= 0 || rect.h <= 0) return;

    const int W = rect.w;
    const int H = rect.h;
    constexpr int SS = 2;
    const int SW = W * SS;
    const int SH = H * SS;
    const float halfSW = static_cast<float>(SW) * 0.5f;
    const float halfSH = static_cast<float>(SH) * 0.5f;
    const float focalSS = focal * static_cast<float>(SS);
    const float invFocalSS = 1.0f / std::max(1.0f, focalSS);

    std::vector<float> linBuf(static_cast<size_t>(SW * SH * 3), 0.0f);
    std::vector<float> zBuf(static_cast<size_t>(SW * SH), 1e9f);

    const bool outdoor = (vp.skyStyle == SkyStyle::Outdoor);
    const V3 keyDir  = norm3(outdoor ? V3{0.54f, 0.84f, 0.44f} : V3{0.50f, 0.82f, 0.48f});
    const V3 fillDir = norm3({-0.64f, 0.36f, -0.52f});
    const V3 rimDir  = norm3({-0.36f, 0.44f, -0.82f});

    // Linear lighting palette
    const float keyCol[3]  = {outdoor ? 1.45f : 1.32f, outdoor ? 1.36f : 1.28f, outdoor ? 1.20f : 1.22f};
    const float fillCol[3] = {outdoor ? 0.24f : 0.20f, outdoor ? 0.34f : 0.28f, outdoor ? 0.52f : 0.44f};
    const float skyAmb[3]  = {outdoor ? 0.30f : 0.18f, outdoor ? 0.42f : 0.23f, outdoor ? 0.64f : 0.34f};
    const float gndAmb[3]  = {outdoor ? 0.14f : 0.09f, outdoor ? 0.13f : 0.09f, outdoor ? 0.11f : 0.11f};
    const float fogCol[3]  = {outdoor ? 0.42f : 0.025f, outdoor ? 0.56f : 0.036f, outdoor ? 0.74f : 0.058f};

    // 1. Background gradient (linear space)
    if (outdoor) {
        // Atmospheric sky-to-horizon gradient aligned with camera pitch
        for (int y = 0; y < SH; ++y) {
            float ny = (halfSH - (static_cast<float>(y) + 0.5f)) * invFocalSS;
            float* row = &linBuf[static_cast<size_t>(y * SW * 3)];
            for (int x = 0; x < SW; ++x) {
                float nx = ((static_cast<float>(x) + 0.5f) - halfSW) * invFocalSS;
                V3 ray = norm3(fwd + right * nx + up * ny);
                float elev = ray.y;
                float br, bg, bb;
                if (elev >= 0.0f) {
                    float t = std::pow(clamp01(elev), 0.52f);
                    // Horizon pale warm-blue -> crisp cerulean zenith
                    br = 0.52f * (1.0f - t) + 0.07f * t;
                    bg = 0.66f * (1.0f - t) + 0.22f * t;
                    bb = 0.82f * (1.0f - t) + 0.56f * t;
                    // Subtle solar glow near key sun direction
                    float sun = std::max(0.0f, dot3(ray, keyDir));
                    float glow = std::pow(sun, 10.0f) * 0.35f;
                    br += glow * 1.1f;
                    bg += glow * 0.95f;
                    bb += glow * 0.70f;
                } else {
                    float t = clamp01(-elev * 2.4f);
                    br = 0.46f * (1.0f - t) + 0.10f * t;
                    bg = 0.58f * (1.0f - t) + 0.14f * t;
                    bb = 0.72f * (1.0f - t) + 0.19f * t;
                }
                row[x * 3 + 0] = br;
                row[x * 3 + 1] = bg;
                row[x * 3 + 2] = bb;
            }
        }
    } else {
        // Premium studio radial + vertical gradient (deep slate-blue with soft center key glow)
        const float invW = 1.0f / static_cast<float>(std::max(1, SW - 1));
        const float invH = 1.0f / static_cast<float>(std::max(1, SH - 1));
        for (int y = 0; y < SH; ++y) {
            float vy = static_cast<float>(y) * invH;
            float dy = (vy - 0.42f) * 1.55f;
            float* row = &linBuf[static_cast<size_t>(y * SW * 3)];
            for (int x = 0; x < SW; ++x) {
                float vx = static_cast<float>(x) * invW;
                float dx = (vx - 0.50f) * 1.65f;
                float r2 = dx * dx + dy * dy;
                float spot = std::exp(-r2 * 1.35f);
                float vert = 1.0f - 0.42f * vy;
                row[x * 3 + 0] = (0.015f + 0.048f * spot) * vert;
                row[x * 3 + 1] = (0.022f + 0.068f * spot) * vert;
                row[x * 3 + 2] = (0.038f + 0.105f * spot) * vert;
            }
        }
    }

    // 2. Build linear-space mipmap pyramids for active textures
    std::vector<MipTexture> mips(textures.size());
    std::vector<bool> mipBuilt(textures.size(), false);
    for (const auto& mesh : vp.texturedMeshes) {
        if (mesh.textureId >= 0 && mesh.textureId < static_cast<int>(textures.size()) && !mipBuilt[static_cast<size_t>(mesh.textureId)]) {
            mips[static_cast<size_t>(mesh.textureId)] = buildMipTexture(textures[static_cast<size_t>(mesh.textureId)]);
            mipBuilt[static_cast<size_t>(mesh.textureId)] = true;
        }
    }

    const float* s2l = srgbToLinLUT();

    // Common linear shading helper
    auto shadeLinear = [&](float baseR, float baseG, float baseB,
                           const V3& n, const V3& wPos, float depth,
                           float shininess, float specStrength,
                           float outRGB[3]) {
        float hemi = 0.5f + 0.5f * n.y;
        float ambR = gndAmb[0] + (skyAmb[0] - gndAmb[0]) * hemi;
        float ambG = gndAmb[1] + (skyAmb[1] - gndAmb[1]) * hemi;
        float ambB = gndAmb[2] + (skyAmb[2] - gndAmb[2]) * hemi;

        float ndlKey  = std::max(0.0f, dot3(n, keyDir));
        float ndlFill = std::max(0.0f, dot3(n, fillDir));

        V3 vDir = norm3(eye - wPos);
        V3 hVec = norm3(keyDir + vDir);
        float ndh = std::max(0.0f, dot3(n, hVec));
        float ndv = clamp01(dot3(n, vDir));

        // Physically-inspired Schlick Fresnel + normalized Blinn-Phong specular
        float fresnelPow = std::pow(1.0f - ndv, 4.0f);
        float fres = 0.04f + 0.96f * fresnelPow;
        float specNorm = (shininess + 8.0f) * (1.0f / 28.0f);
        float spec = std::pow(ndh, shininess) * specStrength * (0.45f + 0.55f * std::min(3.5f, specNorm)) * (0.65f + 1.45f * fres);

        // Subtle silhouette rim light
        float rim = std::pow(1.0f - ndv, 3.0f) * (0.30f + 0.70f * std::max(0.0f, dot3(n, rimDir))) * (outdoor ? 0.16f : 0.24f);

        // Contact / underside darkening
        float contact = 1.0f - 0.22f * clamp01(-n.y);

        float rL = baseR * (ambR + keyCol[0] * ndlKey + fillCol[0] * ndlFill) * contact + spec * keyCol[0] + rim * skyAmb[0];
        float gL = baseG * (ambG + keyCol[1] * ndlKey + fillCol[1] * ndlFill) * contact + spec * keyCol[1] + rim * skyAmb[1];
        float bL = baseB * (ambB + keyCol[2] * ndlKey + fillCol[2] * ndlFill) * contact + spec * keyCol[2] + rim * skyAmb[2];

        if (vp.enableAerialFog) {
            float fogDist = std::max(0.0f, depth - 9.0f);
            float fogF = std::min(0.48f, 1.0f - std::exp(-fogDist * 0.018f));
            rL = rL + (fogCol[0] - rL) * fogF;
            gL = gL + (fogCol[1] - gL) * fogF;
            bL = bL + (fogCol[2] - bL) * fogF;
        }
        outRGB[0] = rL;
        outRGB[1] = gL;
        outRGB[2] = bL;
    };

    // 3. Textured 3D meshes pass (opaque then translucent)
    auto drawMeshPass = [&](bool blendPass) {
        for (const auto& mesh : vp.texturedMeshes) {
            if (mesh.alphaBlend != blendPass) continue;
            if (mesh.positions.empty() || mesh.indices.size() < 3) continue;

            const MipTexture* mt = (mesh.textureId >= 0 && mesh.textureId < static_cast<int>(mips.size()) && !mips[static_cast<size_t>(mesh.textureId)].levels.empty())
                                       ? &mips[static_cast<size_t>(mesh.textureId)]
                                       : nullptr;
            const float texW = mt ? static_cast<float>(mt->levels[0].w) : 1.0f;
            const float texH = mt ? static_cast<float>(mt->levels[0].h) : 1.0f;
            const float tintR = s2l[mesh.tint.r];
            const float tintG = s2l[mesh.tint.g];
            const float tintB = s2l[mesh.tint.b];
            const float tintA = static_cast<float>(mesh.tint.a) * (1.0f / 255.0f);

            for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
                uint32_t i0 = mesh.indices[i], i1 = mesh.indices[i + 1], i2 = mesh.indices[i + 2];
                if (i0 >= mesh.positions.size() || i1 >= mesh.positions.size() || i2 >= mesh.positions.size()) continue;

                V3 wp[3] = {
                    {mesh.positions[i0].x, mesh.positions[i0].y, mesh.positions[i0].z},
                    {mesh.positions[i1].x, mesh.positions[i1].y, mesh.positions[i1].z},
                    {mesh.positions[i2].x, mesh.positions[i2].y, mesh.positions[i2].z}
                };

                V3 faceN = cross3f(wp[1] - wp[0], wp[2] - wp[0]);
                V3 viewV = eye - ((wp[0] + wp[1] + wp[2]) * (1.0f / 3.0f));
                bool backfacing = (dot3(faceN, viewV) < 0.0f);
                if (backfacing && !mesh.doubleSided) continue;

                float sx[3], sy[3], invZ[3], zc[3];
                bool behind = false;
                for (int k = 0; k < 3; ++k) {
                    V3 d = wp[k] - eye;
                    zc[k] = dot3(d, fwd);
                    if (zc[k] < 0.08f) { behind = true; break; }
                    invZ[k] = 1.0f / zc[k];
                    sx[k] = halfSW + (dot3(d, right) * focalSS) * invZ[k];
                    sy[k] = halfSH - (dot3(d, up) * focalSS) * invZ[k];
                }
                if (behind) continue;

                float area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
                if (std::abs(area) < 0.25f) continue;
                float invArea = 1.0f / area;

                int minX = std::max(0, static_cast<int>(std::floor(std::min({sx[0], sx[1], sx[2]}))));
                int maxX = std::min(SW - 1, static_cast<int>(std::ceil(std::max({sx[0], sx[1], sx[2]}))));
                int minY = std::max(0, static_cast<int>(std::floor(std::min({sy[0], sy[1], sy[2]}))));
                int maxY = std::min(SH - 1, static_cast<int>(std::ceil(std::max({sy[0], sy[1], sy[2]}))));
                if (minX > maxX || minY > maxY) continue;

                V3 wn[3];
                Float2 uv[3];
                uint32_t idxArr[3] = {i0, i1, i2};
                V3 fallbackN = norm3(faceN);
                for (int k = 0; k < 3; ++k) {
                    if (idxArr[k] < mesh.normals.size()) {
                        wn[k] = {mesh.normals[idxArr[k]].x, mesh.normals[idxArr[k]].y, mesh.normals[idxArr[k]].z};
                    } else {
                        wn[k] = fallbackN;
                    }
                    if (backfacing) wn[k] = wn[k] * -1.0f;
                    uv[k] = (idxArr[k] < mesh.uvs.size()) ? mesh.uvs[idxArr[k]] : Float2{0.0f, 0.0f};
                }

                // Constant screen-space derivatives for perspective-correct mipmap LOD
                const float dw0dx = (sy[1] - sy[2]) * invArea;
                const float dw0dy = (sx[2] - sx[1]) * invArea;
                const float dw1dx = (sy[2] - sy[0]) * invArea;
                const float dw1dy = (sx[0] - sx[2]) * invArea;
                const float dw2dx = -(dw0dx + dw1dx);
                const float dw2dy = -(dw0dy + dw1dy);

                const float uIz[3] = {uv[0].x * invZ[0], uv[1].x * invZ[1], uv[2].x * invZ[2]};
                const float vIz[3] = {uv[0].y * invZ[0], uv[1].y * invZ[1], uv[2].y * invZ[2]};

                const float dizDx = dw0dx * invZ[0] + dw1dx * invZ[1] + dw2dx * invZ[2];
                const float dizDy = dw0dy * invZ[0] + dw1dy * invZ[1] + dw2dy * invZ[2];
                const float duzDx = dw0dx * uIz[0]  + dw1dx * uIz[1]  + dw2dx * uIz[2];
                const float duzDy = dw0dy * uIz[0]  + dw1dy * uIz[1]  + dw2dy * uIz[2];
                const float dvzDx = dw0dx * vIz[0]  + dw1dx * vIz[1]  + dw2dx * vIz[2];
                const float dvzDy = dw0dy * vIz[0]  + dw1dy * vIz[1]  + dw2dy * vIz[2];

                const float texScaleX = texW * 1.45f; // bridge 2x SSAA subpixel to display pixel footprint
                const float texScaleY = texH * 1.45f;

                for (int py = minY; py <= maxY; ++py) {
                    float fy = static_cast<float>(py) + 0.5f;
                    for (int px = minX; px <= maxX; ++px) {
                        float fx = static_cast<float>(px) + 0.5f;
                        float w0 = ((sx[1] - fx) * (sy[2] - fy) - (sy[1] - fy) * (sx[2] - fx)) * invArea;
                        float w1 = ((sx[2] - fx) * (sy[0] - fy) - (sy[2] - fy) * (sx[0] - fx)) * invArea;
                        float w2 = 1.0f - w0 - w1;
                        if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;

                        float iz = w0 * invZ[0] + w1 * invZ[1] + w2 * invZ[2];
                        if (iz <= 1e-6f) continue;
                        float depth = 1.0f / iz;

                        size_t pIdx = static_cast<size_t>(py * SW + px);
                        if (depth >= zBuf[pIdx]) continue;

                        float bw0 = w0 * invZ[0] * depth;
                        float bw1 = w1 * invZ[1] * depth;
                        float bw2 = w2 * invZ[2] * depth;

                        float u = bw0 * uv[0].x + bw1 * uv[1].x + bw2 * uv[2].x;
                        float v = bw0 * uv[0].y + bw1 * uv[1].y + bw2 * uv[2].y;

                        float texRGBA[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                        if (mt) {
                            float dudx = (duzDx - u * dizDx) * depth * texScaleX;
                            float dvdx = (dvzDx - v * dizDx) * depth * texScaleY;
                            float dudy = (duzDy - u * dizDy) * depth * texScaleX;
                            float dvdy = (dvzDy - v * dizDy) * depth * texScaleY;
                            float rho2 = std::max(dudx * dudx + dvdx * dvdx, dudy * dudy + dvdy * dvdy);
                            float lod = (rho2 > 1e-6f) ? (0.5f * std::log2(rho2) - 0.15f) : 0.0f;
                            sampleMipTrilinear(*mt, u, v, lod, texRGBA);
                        }

                        float alpha = clamp01(texRGBA[3] * tintA);
                        if (alpha < 0.015f) continue;

                        V3 n = norm3(wn[0] * bw0 + wn[1] * bw1 + wn[2] * bw2);
                        V3 wPos = wp[0] * bw0 + wp[1] * bw1 + wp[2] * bw2;

                        float lit[3];
                        shadeLinear(texRGBA[0] * tintR, texRGBA[1] * tintG, texRGBA[2] * tintB,
                                    n, wPos, depth, mesh.shininess, mesh.specStrength, lit);

                        float* dst = &linBuf[pIdx * 3];
                        if (!blendPass) {
                            zBuf[pIdx] = depth;
                            dst[0] = lit[0];
                            dst[1] = lit[1];
                            dst[2] = lit[2];
                        } else {
                            float invA = 1.0f - alpha;
                            dst[0] = lit[0] * alpha + dst[0] * invA;
                            dst[1] = lit[1] * alpha + dst[1] * invA;
                            dst[2] = lit[2] * alpha + dst[2] * invA;
                        }
                    }
                }
            }
        }
    };

    drawMeshPass(false); // Opaque textured geometry with Z-write

    // 4. 3D Impostor Sphere Splats (smooth liquid droplets, spray & foam)
    if (!vp.spheres3D.empty()) {
        struct SplatSort {
            size_t idx;
            float zc;
            float cx, cy, rPx;
            bool translucent;
        };
        std::vector<SplatSort> splats;
        splats.reserve(vp.spheres3D.size());
        for (size_t i = 0; i < vp.spheres3D.size(); ++i) {
            const auto& sp = vp.spheres3D[i];
            V3 d = V3{sp.center.x, sp.center.y, sp.center.z} - eye;
            float zc = dot3(d, fwd);
            if (zc < 0.10f) continue;
            float invZ = 1.0f / zc;
            float cx = halfSW + (dot3(d, right) * focalSS) * invZ;
            float cy = halfSH - (dot3(d, up) * focalSS) * invZ;
            float rPx = (sp.radius * focalSS) * invZ;
            if (rPx < 0.6f) continue;
            if (cx + rPx < 0.0f || cx - rPx >= static_cast<float>(SW) ||
                cy + rPx < 0.0f || cy - rPx >= static_cast<float>(SH)) continue;
            splats.push_back({i, zc, cx, cy, rPx, sp.fill.a < 235});
        }

        // Opaque droplets first (front-to-back for early Z), then translucent foam (back-to-front)
        std::sort(splats.begin(), splats.end(), [](const SplatSort& a, const SplatSort& b) {
            if (a.translucent != b.translucent) return !a.translucent;
            return a.translucent ? (a.zc > b.zc) : (a.zc < b.zc);
        });

        for (const auto& st : splats) {
            const auto& sp = vp.spheres3D[st.idx];
            const float baseR = s2l[sp.fill.r];
            const float baseG = s2l[sp.fill.g];
            const float baseB = s2l[sp.fill.b];
            const float baseA = static_cast<float>(sp.fill.a) * (1.0f / 255.0f);
            const float invR = 1.0f / st.rPx;

            int minX = std::max(0, static_cast<int>(std::floor(st.cx - st.rPx - 1.0f)));
            int maxX = std::min(SW - 1, static_cast<int>(std::ceil(st.cx + st.rPx + 1.0f)));
            int minY = std::max(0, static_cast<int>(std::floor(st.cy - st.rPx - 1.0f)));
            int maxY = std::min(SH - 1, static_cast<int>(std::ceil(st.cy + st.rPx + 1.0f)));

            for (int py = minY; py <= maxY; ++py) {
                float ny = (st.cy - (static_cast<float>(py) + 0.5f)) * invR;
                float ny2 = ny * ny;
                if (ny2 >= 1.0f) continue;
                for (int px = minX; px <= maxX; ++px) {
                    float nx = ((static_cast<float>(px) + 0.5f) - st.cx) * invR;
                    float r2 = nx * nx + ny2;
                    if (r2 >= 1.0f) continue;

                    float nz = std::sqrt(1.0f - r2);
                    float zSurf = st.zc - sp.radius * nz;
                    size_t pIdx = static_cast<size_t>(py * SW + px);
                    if (zSurf >= zBuf[pIdx]) continue;

                    // Smooth anti-aliased silhouette edge
                    float distToEdgePx = (1.0f - std::sqrt(r2)) * st.rPx;
                    float edgeCov = clamp01(distToEdgePx * 0.85f);
                    float alpha = baseA * edgeCov;
                    if (alpha < 0.02f) continue;

                    V3 n = norm3(right * nx + up * ny - fwd * nz);
                    V3 wPos = V3{sp.center.x, sp.center.y, sp.center.z} + n * sp.radius;

                    float lit[3];
                    shadeLinear(baseR, baseG, baseB, n, wPos, zSurf, sp.shininess, sp.specStrength, lit);

                    float* dst = &linBuf[pIdx * 3];
                    if (!st.translucent && edgeCov > 0.72f) {
                        zBuf[pIdx] = zSurf;
                        dst[0] = lit[0];
                        dst[1] = lit[1];
                        dst[2] = lit[2];
                    } else {
                        float invA = 1.0f - alpha;
                        dst[0] = lit[0] * alpha + dst[0] * invA;
                        dst[1] = lit[1] * alpha + dst[1] * invA;
                        dst[2] = lit[2] * alpha + dst[2] * invA;
                    }
                }
            }
        }
    }

    drawMeshPass(true);  // Translucent water / glass / mist with Z-test & alpha blend

    // 5. Anti-aliased 2x2 SSAA 3D Lines (with Z-test against scene)
    for (const auto& ln : vp.lines3D) {
        V3 da = V3{ln.a.x, ln.a.y, ln.a.z} - eye;
        V3 db = V3{ln.b.x, ln.b.y, ln.b.z} - eye;
        float za = dot3(da, fwd);
        float zb = dot3(db, fwd);
        if (za < 0.08f || zb < 0.08f) continue;

        float ax = halfSW + (dot3(da, right) * focalSS) / za;
        float ay = halfSH - (dot3(da, up) * focalSS) / za;
        float bx = halfSW + (dot3(db, right) * focalSS) / zb;
        float by = halfSH - (dot3(db, up) * focalSS) / zb;

        float dx = bx - ax, dy = by - ay;
        float len = std::sqrt(dx * dx + dy * dy);
        if (len < 0.5f) continue;

        const float rad = 1.85f; // ~0.92 display px radius -> crisp smooth line
        int minX = std::max(0, static_cast<int>(std::floor(std::min(ax, bx) - rad - 1.0f)));
        int maxX = std::min(SW - 1, static_cast<int>(std::ceil(std::max(ax, bx) + rad + 1.0f)));
        int minY = std::max(0, static_cast<int>(std::floor(std::min(ay, by) - rad - 1.0f)));
        int maxY = std::min(SH - 1, static_cast<int>(std::ceil(std::max(ay, by) + rad + 1.0f)));
        if (minX > maxX || minY > maxY) continue;

        const float invLen2 = 1.0f / (len * len);
        const float lr = s2l[ln.color.r];
        const float lg = s2l[ln.color.g];
        const float lb = s2l[ln.color.b];
        const float la = static_cast<float>(ln.color.a) * (1.0f / 255.0f);
        const float invZa = 1.0f / za, invZb = 1.0f / zb;

        for (int py = minY; py <= maxY; ++py) {
            float fy = static_cast<float>(py) + 0.5f;
            for (int px = minX; px <= maxX; ++px) {
                float fx = static_cast<float>(px) + 0.5f;
                float t = clamp01(((fx - ax) * dx + (fy - ay) * dy) * invLen2);
                float qx = ax + dx * t - fx;
                float qy = ay + dy * t - fy;
                float d = std::sqrt(qx * qx + qy * qy);
                if (d >= rad) continue;

                float depth = 1.0f / (invZa + (invZb - invZa) * t);
                size_t pIdx = static_cast<size_t>(py * SW + px);
                if (depth - 0.03f >= zBuf[pIdx]) continue;

                float cov = clamp01((rad - d) * 0.9f) * la;
                float invC = 1.0f - cov;
                float* dst = &linBuf[pIdx * 3];
                dst[0] = lr * cov + dst[0] * invC;
                dst[1] = lg * cov + dst[1] * invC;
                dst[2] = lb * cov + dst[2] * invC;
            }
        }
    }

    // 6. 2x2 SSAA Box Resolve in Linear Space -> ACES Filmic Tonemapping -> sRGB
    std::vector<uint8_t> colorBuf(static_cast<size_t>(W * H * 4), 255);
    const float exposure = outdoor ? 1.08f : 1.15f;
    for (int y = 0; y < H; ++y) {
        const float* row0 = &linBuf[static_cast<size_t>((y * 2) * SW * 3)];
        const float* row1 = &linBuf[static_cast<size_t>((y * 2 + 1) * SW * 3)];
        uint8_t* dst = &colorBuf[static_cast<size_t>(y * W * 4)];
        for (int x = 0; x < W; ++x) {
            const size_t x0 = static_cast<size_t>(x * 2) * 3;
            const size_t x1 = static_cast<size_t>(x * 2 + 1) * 3;
            float rL = 0.25f * (row0[x0 + 0] + row0[x1 + 0] + row1[x0 + 0] + row1[x1 + 0]) * exposure;
            float gL = 0.25f * (row0[x0 + 1] + row0[x1 + 1] + row1[x0 + 1] + row1[x1 + 1]) * exposure;
            float bL = 0.25f * (row0[x0 + 2] + row0[x1 + 2] + row1[x0 + 2] + row1[x1 + 2]) * exposure;
            dst[x * 4 + 0] = linToSrgbByte(acesTonemap(rL));
            dst[x * 4 + 1] = linToSrgbByte(acesTonemap(gL));
            dst[x * 4 + 2] = linToSrgbByte(acesTonemap(bL));
            dst[x * 4 + 3] = 255;
        }
    }

    SDL_Surface* surf = SDL_CreateSurfaceFrom(W, H, SDL_PIXELFORMAT_RGBA32, colorBuf.data(), W * 4);
    if (surf) {
        SDL_Texture* tex = SDL_CreateTextureFromSurface(r, surf);
        if (tex) {
            SDL_FRect dst{static_cast<float>(rect.x), static_cast<float>(rect.y),
                          static_cast<float>(W), static_cast<float>(H)};
            SDL_RenderTexture(r, tex, nullptr, &dst);
            SDL_DestroyTexture(tex);
        }
        SDL_DestroySurface(surf);
    }
}

void renderPanel3D(SDL_Renderer* r, const ViewportPanel& vp, const std::vector<TextureRGBA>& textures, const SDL_Rect& rect) {
    const auto& cam = vp.cam3D;
    V3 target{cam.target.x, cam.target.y, cam.target.z};
    float cy = std::cos(cam.yawRad), sy = std::sin(cam.yawRad);
    float cp = std::cos(cam.pitchRad), sp = std::sin(cam.pitchRad);
    V3 eye{
        target.x + cam.distance * cp * sy,
        target.y + cam.distance * sp,
        target.z + cam.distance * cp * cy
    };
    V3 fwd = norm3(target - eye);
    V3 right = norm3(cross3f(fwd, V3{0.0f, 1.0f, 0.0f}));
    V3 up = cross3f(right, fwd);

    float fovRad = cam.fovDeg * kPiF / 180.0f;
    float focal = (static_cast<float>(rect.h) * 0.5f) / std::tan(fovRad * 0.5f);
    float midX = static_cast<float>(rect.x) + static_cast<float>(rect.w) * 0.5f;
    float midY = static_cast<float>(rect.y) + static_cast<float>(rect.h) * 0.5f;

    auto project = [&](const V3& p, Float2& out2, float& zCam) -> bool {
        V3 d = p - eye;
        zCam = dot3(d, fwd);
        if (zCam < 0.05f) return false;
        float xCam = dot3(d, right);
        float yCam = dot3(d, up);
        out2.x = midX + (xCam * focal) / zCam;
        out2.y = midY - (yCam * focal) / zCam;
        return true;
    };

    // 0. 2x2 SSAA Linear-Space Z-Buffer 3D Rasterizer (textured meshes, impostor spheres, AA lines)
    const bool usedSoftware3D = (!vp.texturedMeshes.empty() || !vp.spheres3D.empty());
    if (usedSoftware3D) {
        rasterizeScene3D(r, vp, textures, rect, eye, fwd, right, up, focal);
    }

    // 3D Ground grid
    if (vp.drawGroundGrid3D) {
        setColor(r, {34, 46, 68, 255});
        const float gridExt = (cam.distance > 6.0f) ? 6.0f : 2.0f;
        const float step = (cam.distance > 6.0f) ? 1.0f : 0.25f;
        for (float g = -gridExt; g <= gridExt + 1e-4f; g += step) {
            Float2 a2, b2; float za, zb;
            if (project({g, vp.groundY, -gridExt}, a2, za) && project({g, vp.groundY, gridExt}, b2, zb))
                SDL_RenderLine(r, a2.x, a2.y, b2.x, b2.y);
            if (project({-gridExt, vp.groundY, g}, a2, za) && project({gridExt, vp.groundY, g}, b2, zb))
                SDL_RenderLine(r, a2.x, a2.y, b2.x, b2.y);
        }
    }

    struct RenderTri {
        Float2 p[3];
        float depth;
        SDL_FColor col;
        bool wire;
        ColorRGBA wireCol;
    };
    std::vector<RenderTri> tris;
    tris.reserve(1024);

    const V3 lightDir = norm3({0.45f, 0.82f, 0.35f});

    auto pushTri = [&](const V3& a, const V3& b, const V3& c, const ColorRGBA& baseCol,
                       bool cullBackface, bool drawWire, const ColorRGBA& wireCol) {
        V3 n = norm3(cross3f(b - a, c - a));
        V3 viewDir = norm3(eye - ((a + b + c) * (1.0f / 3.0f)));
        float ndv = dot3(n, viewDir);
        if (cullBackface && ndv < -0.02f) return;

        Float2 s0, s1, s2;
        float z0, z1, z2;
        if (!project(a, s0, z0) || !project(b, s1, z1) || !project(c, s2, z2)) return;

        float ndl = cullBackface ? std::max(0.0f, dot3(n, lightDir)) : std::abs(dot3(n, lightDir));
        float shade = 0.36f + 0.64f * ndl;
        tris.push_back({{s0, s1, s2}, (z0 + z1 + z2) / 3.0f, toFColor(baseCol, shade), drawWire, wireCol});
    };

    // 1. 3D Boxes (6 faces = 12 triangles, outward CCW winding)
    for (const auto& box : vp.boxes3D) {
        V3 c{box.center.x, box.center.y, box.center.z};
        float hx = box.halfExtents.x, hy = box.halfExtents.y, hz = box.halfExtents.z;
        const V3 local[8] = {
            {-hx,-hy,-hz}, { hx,-hy,-hz}, { hx, hy,-hz}, {-hx, hy,-hz},
            {-hx,-hy, hz}, { hx,-hy, hz}, { hx, hy, hz}, {-hx, hy, hz}
        };
        V3 wv[8];
        for (int i = 0; i < 8; ++i) wv[i] = c + rotateQuat(box.rot, local[i]);

        const int faces[6][4] = {
            {4, 5, 6, 7}, // +Z
            {1, 0, 3, 2}, // -Z
            {5, 1, 2, 6}, // +X
            {0, 4, 7, 3}, // -X
            {7, 6, 2, 3}, // +Y
            {0, 1, 5, 4}  // -Y
        };
        if (box.fill.a > 0) {
            for (int f = 0; f < 6; ++f) {
                pushTri(wv[faces[f][0]], wv[faces[f][1]], wv[faces[f][2]], box.fill, true, false, box.wire);
                pushTri(wv[faces[f][0]], wv[faces[f][2]], wv[faces[f][3]], box.fill, true, false, box.wire);
            }
        }
    }

    // 2. 3D Capsules (cylinder + 2 hemispherical endcaps)
    for (const auto& cap : vp.capsules3D) {
        V3 A{cap.a.x, cap.a.y, cap.a.z};
        V3 B{cap.b.x, cap.b.y, cap.b.z};
        V3 axis = norm3(B - A);
        V3 ref = (std::abs(axis.x) < 0.8f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 1.0f, 0.0f};
        V3 u = norm3(cross3f(axis, ref));
        V3 v = cross3f(axis, u);

        constexpr int kSeg = 18;
        constexpr int kRings = 4;
        // Cylinder barrel
        for (int i = 0; i < kSeg; ++i) {
            float a0 = 2.0f * kPiF * static_cast<float>(i) / kSeg;
            float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / kSeg;
            V3 d0 = u * std::cos(a0) + v * std::sin(a0);
            V3 d1 = u * std::cos(a1) + v * std::sin(a1);
            V3 p00 = A + d0 * cap.radius;
            V3 p01 = A + d1 * cap.radius;
            V3 p10 = B + d0 * cap.radius;
            V3 p11 = B + d1 * cap.radius;
            pushTri(p00, p10, p11, cap.fill, true, false, cap.wire);
            pushTri(p00, p11, p01, cap.fill, true, false, cap.wire);
        }
        // Hemispherical caps at A (-axis) and B (+axis)
        auto addHemi = [&](const V3& center, const V3& poleDir, bool flipWinding) {
            for (int rIdx = 0; rIdx < kRings; ++rIdx) {
                float phi0 = (0.5f * kPiF) * static_cast<float>(rIdx) / kRings;
                float phi1 = (0.5f * kPiF) * static_cast<float>(rIdx + 1) / kRings;
                float c0 = std::cos(phi0), s0 = std::sin(phi0);
                float c1 = std::cos(phi1), s1 = std::sin(phi1);
                for (int i = 0; i < kSeg; ++i) {
                    float a0 = 2.0f * kPiF * static_cast<float>(i) / kSeg;
                    float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / kSeg;
                    V3 d0 = u * std::cos(a0) + v * std::sin(a0);
                    V3 d1 = u * std::cos(a1) + v * std::sin(a1);
                    V3 q00 = center + (d0 * c0 + poleDir * s0) * cap.radius;
                    V3 q01 = center + (d1 * c0 + poleDir * s0) * cap.radius;
                    V3 q10 = center + (d0 * c1 + poleDir * s1) * cap.radius;
                    V3 q11 = center + (d1 * c1 + poleDir * s1) * cap.radius;
                    if (!flipWinding) {
                        pushTri(q00, q10, q11, cap.fill, true, false, cap.wire);
                        pushTri(q00, q11, q01, cap.fill, true, false, cap.wire);
                    } else {
                        pushTri(q00, q11, q10, cap.fill, true, false, cap.wire);
                        pushTri(q00, q01, q11, cap.fill, true, false, cap.wire);
                    }
                }
            }
        };
        addHemi(B, axis, false);
        addHemi(A, axis * -1.0f, true);
    }

    // 3. 3D Cloth / Mesh triangles
    for (const auto& t : vp.triangles3D) {
        pushTri({t.a.x, t.a.y, t.a.z}, {t.b.x, t.b.y, t.b.z}, {t.c.x, t.c.y, t.c.z},
                t.color, false, t.drawWire, t.wireColor);
    }

    // Painter's algorithm: sort far-to-near
    std::sort(tris.begin(), tris.end(), [](const RenderTri& a, const RenderTri& b) {
        return a.depth > b.depth;
    });

    for (const auto& t : tris) {
        SDL_Vertex v[3];
        for (int i = 0; i < 3; ++i) {
            v[i].position = {t.p[i].x, t.p[i].y};
            v[i].color = t.col;
            v[i].tex_coord = {0, 0};
        }
        SDL_RenderGeometry(r, nullptr, v, 3, nullptr, 0);
        if (t.wire) {
            setColor(r, t.wireCol);
            SDL_RenderLine(r, t.p[0].x, t.p[0].y, t.p[1].x, t.p[1].y);
            SDL_RenderLine(r, t.p[1].x, t.p[1].y, t.p[2].x, t.p[2].y);
            SDL_RenderLine(r, t.p[2].x, t.p[2].y, t.p[0].x, t.p[0].y);
        }
    }

    // Clean outer edges for 3D boxes (no diagonal face seams)
    for (const auto& box : vp.boxes3D) {
        V3 c{box.center.x, box.center.y, box.center.z};
        float hx = box.halfExtents.x, hy = box.halfExtents.y, hz = box.halfExtents.z;
        const V3 local[8] = {
            {-hx,-hy,-hz}, { hx,-hy,-hz}, { hx, hy,-hz}, {-hx, hy,-hz},
            {-hx,-hy, hz}, { hx,-hy, hz}, { hx, hy, hz}, {-hx, hy, hz}
        };
        V3 wv[8];
        for (int i = 0; i < 8; ++i) wv[i] = c + rotateQuat(box.rot, local[i]);
        const int edges[12][2] = {
            {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
        };
        setColor(r, box.wire);
        for (int e = 0; e < 12; ++e) {
            Float2 a2, b2; float za, zb;
            if (project(wv[edges[e][0]], a2, za) && project(wv[edges[e][1]], b2, zb)) {
                SDL_RenderLine(r, a2.x, a2.y, b2.x, b2.y);
            }
        }
    }

    // Extra 3D overlay lines (already drawn with 2x2 SSAA + Z-test when usedSoftware3D is true)
    if (!usedSoftware3D) {
        for (const auto& ln : vp.lines3D) {
            Float2 a2, b2; float za, zb;
            if (project({ln.a.x, ln.a.y, ln.a.z}, a2, za) && project({ln.b.x, ln.b.y, ln.b.z}, b2, zb)) {
                drawThickLine(r, a2, b2, ln.color, 3.0f);
            }
        }
    }
}

} // namespace

bool SDL3Backend::initWindow(const std::string& title, int width, int height) {
    shutdown();
    width_ = width;
    height_ = height;
    offscreen_ = false;
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return false;
    }
    window_ = SDL_CreateWindow(title.c_str(), width, height, SDL_WINDOW_RESIZABLE);
    if (!window_) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << "\n";
        return false;
    }
    renderer_ = SDL_CreateRenderer(window_, nullptr);
    if (!renderer_) {
        std::cerr << "SDL_CreateRenderer failed: " << SDL_GetError() << "\n";
        return false;
    }
    SDL_SetRenderDrawBlendMode(renderer_, SDL_BLENDMODE_BLEND);
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    applyDarkImGuiStyle();
    if (ImGui_ImplSDL3_InitForSDLRenderer(window_, renderer_) &&
        ImGui_ImplSDLRenderer3_Init(renderer_)) {
        imguiReady_ = true;
    }
    return true;
}

bool SDL3Backend::initOffscreen(int width, int height) {
    shutdown();
    width_ = width;
    height_ = height;
    offscreen_ = true;
    surface_ = SDL_CreateSurface(width, height, SDL_PIXELFORMAT_RGBA32);
    if (!surface_) {
        std::cerr << "SDL_CreateSurface failed: " << SDL_GetError() << "\n";
        return false;
    }
    renderer_ = SDL_CreateSoftwareRenderer(surface_);
    if (!renderer_) {
        std::cerr << "SDL_CreateSoftwareRenderer failed: " << SDL_GetError() << "\n";
        return false;
    }
    SDL_SetRenderDrawBlendMode(renderer_, SDL_BLENDMODE_BLEND);
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    applyDarkImGuiStyle();
    if (ImGui_ImplSDLRenderer3_Init(renderer_)) {
        imguiReady_ = true;
    }
    return true;
}

void SDL3Backend::shutdown() {
    if (imguiReady_) {
        ImGui_ImplSDLRenderer3_Shutdown();
        if (!offscreen_) ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        imguiReady_ = false;
    }
    pendingCommands_.clear();
    if (renderer_) { SDL_DestroyRenderer(renderer_); renderer_ = nullptr; }
    if (surface_)  { SDL_DestroySurface(surface_);   surface_  = nullptr; }
    if (window_)   { SDL_DestroyWindow(window_);     window_   = nullptr; }
    if (!offscreen_) { SDL_Quit(); }
}

std::vector<UiCommand> SDL3Backend::consumeUiCommands() {
    std::vector<UiCommand> out;
    out.swap(pendingCommands_);
    return out;
}

std::vector<InputAction> SDL3Backend::pollEvents() {
    std::vector<InputAction> actions;
    if (offscreen_) return actions;
    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
        if (imguiReady_ && !offscreen_) {
            ImGui_ImplSDL3_ProcessEvent(&ev);
        }
        if (ev.type == SDL_EVENT_QUIT) {
            actions.push_back(InputAction::Quit);
        } else if (ev.type == SDL_EVENT_KEY_DOWN) {
            if (ev.key.key == SDLK_TAB || ev.key.key == SDLK_H) {
                actions.push_back(InputAction::ToggleParamPanel);
                continue;
            }
            if (imguiReady_ && ImGui::GetIO().WantCaptureKeyboard && ev.key.key != SDLK_ESCAPE) {
                continue;
            }
            switch (ev.key.key) {
                case SDLK_ESCAPE: actions.push_back(InputAction::Quit); break;
                case SDLK_1:      actions.push_back(InputAction::SelectScene1); break;
                case SDLK_2:      actions.push_back(InputAction::SelectScene2); break;
                case SDLK_3:      actions.push_back(InputAction::SelectScene3); break;
                case SDLK_4:      actions.push_back(InputAction::SelectScene4); break;
                case SDLK_5:      actions.push_back(InputAction::SelectScene5); break;
                case SDLK_6:      actions.push_back(InputAction::SelectScene6); break;
                case SDLK_7:      actions.push_back(InputAction::SelectScene7); break;
                case SDLK_8:      actions.push_back(InputAction::SelectScene8); break;
                case SDLK_9:      actions.push_back(InputAction::SelectScene9); break;
                case SDLK_0:      actions.push_back(InputAction::SelectScene10); break;
                case SDLK_MINUS:  actions.push_back(InputAction::SelectScene11); break;
                case SDLK_EQUALS: actions.push_back(InputAction::SelectScene12); break;
                case SDLK_B:      actions.push_back(InputAction::SelectScene13); break;
                case SDLK_F:      actions.push_back(InputAction::ToggleDebugOverlay); break;
                case SDLK_SPACE:  actions.push_back(InputAction::TogglePause); break;
                case SDLK_N:      actions.push_back(InputAction::SingleStep); break;
                case SDLK_R:      actions.push_back(InputAction::ResetScene); break;
                case SDLK_A:
                case SDLK_LEFT:   actions.push_back(InputAction::CamYawLeft); break;
                case SDLK_D:
                case SDLK_RIGHT:  actions.push_back(InputAction::CamYawRight); break;
                case SDLK_W:
                case SDLK_UP:     actions.push_back(InputAction::CamPitchUp); break;
                case SDLK_S:
                case SDLK_DOWN:   actions.push_back(InputAction::CamPitchDown); break;
                default: break;
            }
        }
    }
    return actions;
}

void SDL3Backend::render(const FrameSnapshot& snap) {
    if (!renderer_) return;
    int W = width_, H = height_;
    if (window_) SDL_GetWindowSize(window_, &W, &H);

    // Clear full background
    setColor(renderer_, {15, 20, 30, 255});
    SDL_RenderClear(renderer_);

    // Top Header Bar
    SDL_FRect headerRect{0.0f, 0.0f, static_cast<float>(W), 44.0f};
    setColor(renderer_, {20, 28, 42, 255});
    SDL_RenderFillRect(renderer_, &headerRect);
    setColor(renderer_, {45, 59, 82, 255});
    SDL_RenderLine(renderer_, 0.0f, 43.0f, static_cast<float>(W), 43.0f);
    drawText(renderer_, 16.0f, 15.0f, snap.headerTitle, {241, 245, 249, 255}, 2);

    // Render each viewport panel
    for (const auto& vp : snap.panels) {
        SDL_Rect rect{
            static_cast<int>(std::round(vp.normX * static_cast<float>(W))) + 4,
            static_cast<int>(std::round(vp.normY * static_cast<float>(H))) + 4,
            static_cast<int>(std::round(vp.normW * static_cast<float>(W))) - 8,
            static_cast<int>(std::round(vp.normH * static_cast<float>(H))) - 8
        };

        SDL_SetRenderClipRect(renderer_, &rect);

        // Panel backdrop
        SDL_FRect pf{static_cast<float>(rect.x), static_cast<float>(rect.y),
                     static_cast<float>(rect.w), static_cast<float>(rect.h)};
        setColor(renderer_, {21, 28, 42, 255});
        SDL_RenderFillRect(renderer_, &pf);

        if (vp.is3D) renderPanel3D(renderer_, vp, snap.textures, rect);
        else         renderPanel2D(renderer_, vp, rect);

        // Panel title bar & badge
        SDL_FRect titleBg{static_cast<float>(rect.x), static_cast<float>(rect.y),
                          static_cast<float>(rect.w), 30.0f};
        setColor(renderer_, {15, 22, 34, 225});
        SDL_RenderFillRect(renderer_, &titleBg);
        drawText(renderer_, static_cast<float>(rect.x + 10), static_cast<float>(rect.y + 8),
                 vp.title, {248, 250, 252, 255}, 2);

        if (!vp.badge.empty()) {
            float bw = textWidth(vp.badge, 1) + 14.0f;
            SDL_FRect badgeRect{static_cast<float>(rect.x + rect.w) - bw - 8.0f,
                                static_cast<float>(rect.y + 6), bw, 18.0f};
            setColor(renderer_, vp.badgeColor);
            SDL_RenderFillRect(renderer_, &badgeRect);
            drawText(renderer_, badgeRect.x + 7.0f, badgeRect.y + 6.0f, vp.badge, {15, 20, 30, 255}, 1);
        }

        // HUD metrics box (bottom-left inside panel)
        if (!vp.hudLines.empty()) {
            float maxW = 0.0f;
            for (const auto& hl : vp.hudLines) maxW = std::max(maxW, textWidth(hl.text, hl.scale));
            float boxH = static_cast<float>(vp.hudLines.size()) * 13.0f + 12.0f;
            SDL_FRect hudBg{static_cast<float>(rect.x + 8),
                            static_cast<float>(rect.y + rect.h) - boxH - 8.0f,
                            maxW + 16.0f, boxH};
            setColor(renderer_, {12, 18, 28, 220});
            SDL_RenderFillRect(renderer_, &hudBg);
            setColor(renderer_, {51, 65, 85, 255});
            SDL_RenderRect(renderer_, &hudBg);

            float hy = hudBg.y + 6.0f;
            for (const auto& hl : vp.hudLines) {
                drawText(renderer_, hudBg.x + 8.0f, hy, hl.text, hl.color, hl.scale);
                hy += 13.0f;
            }
        }

        // Crisp panel border
        setColor(renderer_, {48, 62, 86, 255});
        SDL_RenderRect(renderer_, &pf);
        SDL_SetRenderClipRect(renderer_, nullptr);
    }

    // Footer bar
    SDL_FRect footerRect{0.0f, static_cast<float>(H - 28), static_cast<float>(W), 28.0f};
    setColor(renderer_, {20, 28, 42, 255});
    SDL_RenderFillRect(renderer_, &footerRect);
    setColor(renderer_, {45, 59, 82, 255});
    SDL_RenderLine(renderer_, 0.0f, static_cast<float>(H - 28), static_cast<float>(W), static_cast<float>(H - 28));
    drawText(renderer_, 16.0f, static_cast<float>(H - 18), snap.footerHelp, {148, 163, 184, 255}, 1);

    // Dear ImGui real-time parameter panel (docked cleanly on right side)
    if (imguiReady_ && snap.uiPanel.visible) {
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(static_cast<float>(W), static_cast<float>(H));
        io.DeltaTime = 1.0f / 60.0f;
        ImGui_ImplSDLRenderer3_NewFrame();
        if (!offscreen_) ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        const auto& ui = snap.uiPanel;
        const float panelW = std::min(ui.panelWidthPx, static_cast<float>(W) * 0.42f);
        ImGui::SetNextWindowPos(ImVec2(static_cast<float>(W) - panelW, 44.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(panelW, static_cast<float>(H) - 44.0f - 28.0f), ImGuiCond_Always);
        const ImGuiWindowFlags flags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                       ImGuiWindowFlags_NoCollapse;
        if (ImGui::Begin(ui.title.c_str(), nullptr, flags)) {
            // 1. Scene Selector
            if (!ui.scenes.empty()) {
                int currentIdx = 0;
                for (int i = 0; i < static_cast<int>(ui.scenes.size()); ++i) {
                    if (ui.scenes[static_cast<size_t>(i)].id == ui.activeSceneId) {
                        currentIdx = i;
                        break;
                    }
                }
                const char* preview = ui.scenes[static_cast<size_t>(currentIdx)].name.c_str();
                ImGui::SetNextItemWidth(-1.0f);
                if (ImGui::BeginCombo("##scene_combo", preview)) {
                    for (int i = 0; i < static_cast<int>(ui.scenes.size()); ++i) {
                        const bool isSel = (i == currentIdx);
                        if (ImGui::Selectable(ui.scenes[static_cast<size_t>(i)].name.c_str(), isSel)) {
                            UiCommand cmd;
                            cmd.kind = UiCommandKind::SelectScene;
                            cmd.intVal = ui.scenes[static_cast<size_t>(i)].id;
                            pendingCommands_.push_back(cmd);
                        }
                        if (isSel) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
            }

            // 2. Simulation Transport Controls
            const float btnW = (ImGui::GetContentRegionAvail().x - 16.0f) / 3.0f;
            if (ImGui::Button(ui.paused ? "Resume" : "Pause", ImVec2(btnW, 0.0f))) {
                UiCommand cmd; cmd.kind = UiCommandKind::TogglePause;
                pendingCommands_.push_back(cmd);
            }
            ImGui::SameLine();
            if (ImGui::Button("Step", ImVec2(btnW, 0.0f))) {
                UiCommand cmd; cmd.kind = UiCommandKind::SingleStep;
                pendingCommands_.push_back(cmd);
            }
            ImGui::SameLine();
            if (ImGui::Button("Reset", ImVec2(btnW, 0.0f))) {
                UiCommand cmd; cmd.kind = UiCommandKind::ResetScene;
                pendingCommands_.push_back(cmd);
            }

            bool dbg = ui.showDebugOverlay;
            if (ImGui::Checkbox("Physics Debug Overlay [F]", &dbg)) {
                UiCommand cmd; cmd.kind = UiCommandKind::SetDebugOverlay; cmd.boolVal = dbg;
                pendingCommands_.push_back(cmd);
            }

            // 3. 3D Camera Orbit Controls (if any panel is 3D)
            bool has3D = false;
            for (const auto& vp : snap.panels) if (vp.is3D) { has3D = true; break; }
            if (has3D) {
                ImGui::SeparatorText("3D Camera");
                float yaw = ui.camYawOffset;
                float pitch = ui.camPitchOffset;
                ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * 0.56f);
                if (ImGui::SliderFloat("Yaw Offset", &yaw, -3.14f, 3.14f, "%.2f rad")) {
                    UiCommand cmd; cmd.kind = UiCommandKind::SetCameraOffset;
                    cmd.floatVal = yaw; cmd.floatVal2 = pitch;
                    pendingCommands_.push_back(cmd);
                }
                if (ImGui::SliderFloat("Pitch Offset", &pitch, -0.80f, 0.80f, "%.2f rad")) {
                    UiCommand cmd; cmd.kind = UiCommandKind::SetCameraOffset;
                    cmd.floatVal = yaw; cmd.floatVal2 = pitch;
                    pendingCommands_.push_back(cmd);
                }
                ImGui::PopItemWidth();
                if (ImGui::Button("Reset Camera View", ImVec2(-1.0f, 0.0f))) {
                    UiCommand cmd; cmd.kind = UiCommandKind::ResetCamera;
                    pendingCommands_.push_back(cmd);
                }
            }

            // 4. Scene-Specific Real-Time Physics Parameters
            ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * 0.56f);
            for (const auto& ctrl : ui.controls) {
                ImGui::PushID(ctrl.id.c_str());
                switch (ctrl.kind) {
                    case ParamKind::SectionHeader:
                        ImGui::Spacing();
                        ImGui::SeparatorText(ctrl.label.c_str());
                        break;
                    case ParamKind::FloatSlider: {
                        float v = ctrl.floatVal;
                        if (ImGui::SliderFloat(ctrl.label.c_str(), &v, ctrl.floatMin, ctrl.floatMax,
                                               ctrl.format.c_str())) {
                            UiCommand cmd; cmd.kind = UiCommandKind::SetFloat;
                            cmd.id = ctrl.id; cmd.floatVal = v;
                            pendingCommands_.push_back(cmd);
                        }
                        break;
                    }
                    case ParamKind::IntSlider: {
                        int v = ctrl.intVal;
                        if (ImGui::SliderInt(ctrl.label.c_str(), &v, ctrl.intMin, ctrl.intMax)) {
                            UiCommand cmd; cmd.kind = UiCommandKind::SetInt;
                            cmd.id = ctrl.id; cmd.intVal = v;
                            pendingCommands_.push_back(cmd);
                        }
                        break;
                    }
                    case ParamKind::Checkbox: {
                        bool v = ctrl.boolVal;
                        if (ImGui::Checkbox(ctrl.label.c_str(), &v)) {
                            UiCommand cmd; cmd.kind = UiCommandKind::SetBool;
                            cmd.id = ctrl.id; cmd.boolVal = v;
                            pendingCommands_.push_back(cmd);
                        }
                        break;
                    }
                    case ParamKind::ActionButton:
                        if (ImGui::Button(ctrl.label.c_str(), ImVec2(-1.0f, 0.0f))) {
                            UiCommand cmd; cmd.kind = UiCommandKind::TriggerAction;
                            cmd.id = ctrl.id;
                            pendingCommands_.push_back(cmd);
                        }
                        break;
                    case ParamKind::ReadOnlyMetric: {
                        ImGui::TextUnformatted(ctrl.label.c_str());
                        ImGui::SameLine(132.0f);
                        ImVec4 col(ctrl.metricColor.r / 255.0f, ctrl.metricColor.g / 255.0f,
                                   ctrl.metricColor.b / 255.0f, ctrl.metricColor.a / 255.0f);
                        ImGui::TextColored(col, "%s", ctrl.metricText.c_str());
                        break;
                    }
                }
                if (!ctrl.tooltip.empty() && ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("%s", ctrl.tooltip.c_str());
                }
                ImGui::PopID();
            }
            ImGui::PopItemWidth();
        }
        ImGui::End();
        ImGui::Render();
        ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), renderer_);
    }

    SDL_RenderPresent(renderer_);
}

bool SDL3Backend::saveBMP(const std::string& path) {
    if (!surface_) return false;
    return SDL_SaveBMP(surface_, path.c_str());
}

} // namespace mphys_vis
