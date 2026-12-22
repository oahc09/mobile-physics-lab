#pragma once

#include <cstdint>
#include <string>
#include "mphys_ext/renderer/ui_panel.hpp"
#include <vector>

namespace mphys_vis {

// Backend-agnostic RGBA color (0..255).
struct ColorRGBA {
    uint8_t r = 255;
    uint8_t g = 255;
    uint8_t b = 255;
    uint8_t a = 255;
};

struct Float2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Float3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Quatf {
    float w = 1.0f, x = 0.0f, y = 0.0f, z = 0.0f;
};

// ---------------- 2D Render Primitives ----------------

struct Box2DItem {
    Float2 center{};
    Float2 halfExtents{};
    float angleRad = 0.0f;
    ColorRGBA fill{};
    ColorRGBA outline{};
};

struct Line2DItem {
    Float2 a{};
    Float2 b{};
    ColorRGBA color{};
    float thickness = 1.5f;
};

struct Circle2DItem {
    Float2 center{};
    float radius = 0.1f;
    ColorRGBA fill{};
    ColorRGBA outline{};
};

struct Capsule2DItem {
    Float2 a{};
    Float2 b{};
    float radius = 0.2f;
    ColorRGBA fill{};
    ColorRGBA outline{};
};

struct Grid2DItem {
    int cols = 0;
    int rows = 0;
    Float2 origin{0.0f, 0.0f};
    Float2 size{1.0f, 1.0f};
    std::vector<ColorRGBA> cellColors; // size == cols * rows (row-major, y=0 at bottom)
};

// ---------------- 3D Render Primitives ----------------

struct Camera3D {
    Float3 target{0.0f, 1.5f, 0.0f};
    float distance = 8.0f;
    float yawRad = 0.65f;
    float pitchRad = 0.35f;
    float fovDeg = 45.0f;
};

struct Box3DItem {
    Float3 center{};
    Float3 halfExtents{};
    Quatf rot{};
    ColorRGBA fill{};
    ColorRGBA wire{};
};

struct Triangle3DItem {
    Float3 a{}, b{}, c{};
    ColorRGBA color{};
    bool drawWire = false;
    ColorRGBA wireColor{30, 41, 59, 160};
};

struct Capsule3DItem {
    Float3 a{};
    Float3 b{};
    float radius = 0.2f;
    ColorRGBA fill{};
    ColorRGBA wire{};
};

struct Line3DItem {
    Float3 a{};
    Float3 b{};
    ColorRGBA color{};
};

struct Sphere3DItem {
    Float3 center{};
    float radius = 0.05f;
    ColorRGBA fill{255, 255, 255, 255};
    float shininess = 72.0f;
    float specStrength = 0.85f;
};

enum class SkyStyle {
    Studio = 0,
    Outdoor = 1,
};

// ---------------- Textured 3D Mesh Primitives (glTF / Procedural) ----------------

struct TextureRGBA {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba; // width * height * 4 (RGBA8)
};

struct TexturedMeshDraw {
    std::vector<Float3> positions;
    std::vector<Float3> normals;
    std::vector<Float2> uvs;
    std::vector<uint32_t> indices;
    int textureId = -1; // index into FrameSnapshot::textures, or -1 for untextured tint
    ColorRGBA tint{255, 255, 255, 255};
    float shininess = 28.0f;
    float specStrength = 0.28f;
    bool doubleSided = false;
    bool alphaBlend = false;
    bool drawWireframe = false;
};

// ---------------- HUD & Viewport Panel ----------------

struct HudLine {
    std::string text;
    ColorRGBA color{226, 232, 240, 255};
    int scale = 1; // 1 = 5x7, 2 = 10x14
};

struct ViewportPanel {
    // Normalized rectangle inside window [0..1]
    float normX = 0.0f;
    float normY = 0.0f;
    float normW = 1.0f;
    float normH = 1.0f;

    std::string title;
    std::string badge;
    ColorRGBA badgeColor{34, 197, 94, 255};

    bool is3D = false;

    // 2D camera (world coordinates mapped to panel)
    Float2 cam2DCenter{0.0f, 5.0f};
    float cam2DViewHeight = 14.0f;
    bool drawGrid2D = true;

    // 3D camera
    Camera3D cam3D{};
    bool drawGroundGrid3D = true;
    float groundY = 0.0f;
    SkyStyle skyStyle = SkyStyle::Studio;
    bool enableAerialFog = false;

    // Primitives
    std::vector<Box2DItem> boxes2D;
    std::vector<Line2DItem> lines2D;
    std::vector<Circle2DItem> circles2D;
    std::vector<Capsule2DItem> capsules2D;
    std::vector<Grid2DItem> grids2D;

    std::vector<Box3DItem> boxes3D;
    std::vector<Triangle3DItem> triangles3D;
    std::vector<Capsule3DItem> capsules3D;
    std::vector<Line3DItem> lines3D;
    std::vector<Sphere3DItem> spheres3D;
    std::vector<TexturedMeshDraw> texturedMeshes;

    std::vector<HudLine> hudLines;
};

struct FrameSnapshot {
    int width = 1280;
    int height = 720;
    int sceneId = 1;
    int frameIndex = 0;
    bool paused = false;
    std::string headerTitle;
    std::string footerHelp;
    bool showDebugOverlay = false;
    std::vector<TextureRGBA> textures;
    std::vector<ViewportPanel> panels;
    UiPanelSnapshot uiPanel;
};

} // namespace mphys_vis
