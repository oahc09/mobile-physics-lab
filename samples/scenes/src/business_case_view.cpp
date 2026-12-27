#include "mphys_samples/business_case_view.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace mphys_vis {

using namespace mphys;

namespace {

float f1(double v) { return static_cast<float>(v); }
Float2 f2(const Vec3& v) { return {f1(v.x), f1(v.y)}; }
Float3 f3(const Vec3& v) { return {f1(v.x), f1(v.y), f1(v.z)}; }

std::string num(double v, int p = 3) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(p) << v;
    return o.str();
}

void hud(ViewportPanel& vp, const std::string& s) { vp.hudLines.push_back({s, {226, 232, 240, 255}, 1}); }

TexturedMeshDraw meshDraw(const std::vector<Vec3>& pos, const std::vector<uint32_t>& idx, ColorRGBA tint, bool twoSided) {
    TexturedMeshDraw m;
    std::vector<Vec3> nrm(pos.size(), Vec3{0, 0, 0});
    for (size_t i = 0; i + 2 < idx.size(); i += 3) {
        const Vec3 n = cross3(pos[idx[i + 1]] - pos[idx[i]], pos[idx[i + 2]] - pos[idx[i]]);
        nrm[idx[i]] += n; nrm[idx[i + 1]] += n; nrm[idx[i + 2]] += n;
    }
    m.positions.reserve(pos.size());
    m.normals.reserve(pos.size());
    m.uvs.reserve(pos.size());
    for (size_t i = 0; i < pos.size(); ++i) {
        m.positions.push_back(f3(pos[i]));
        const Vec3 n = nrm[i].normalized();
        m.normals.push_back(f3(n.lenSq() > 0 ? n : Vec3{0, 1, 0}));
        m.uvs.push_back({0, 0});
    }
    m.indices = idx;
    m.tint = tint;
    m.doubleSided = twoSided;
    return m;
}

void addBox(ViewportPanel& vp, const BusinessBody& b, ColorRGBA col) {
    std::vector<Vec3> pos;
    std::vector<uint32_t> idx;
    const Vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const double cs[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    for (int a = 0; a < 3; ++a)
        for (int s = -1; s <= 1; s += 2) {
            const Vec3 n = axes[a] * s, u = axes[(a + 1) % 3], v = cross3(n, u);
            const uint32_t base = static_cast<uint32_t>(pos.size());
            for (const auto& k : cs) {
                const Vec3 l = n + u * k[0] + v * k[1];
                pos.push_back(b.pos + b.rot.rotate({l.x * b.half.x, l.y * b.half.y, l.z * b.half.z}));
            }
            idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        }
    TexturedMeshDraw m = meshDraw(pos, idx, col, col.a < 255);
    m.alphaBlend = col.a < 255;
    vp.texturedMeshes.push_back(std::move(m));
}

void addBody(ViewportPanel& vp, const BusinessBody& b, ColorRGBA col) {
    if (b.shape == BusinessShape::Sphere) vp.spheres3D.push_back({f3(b.pos), f1(b.half.x), col});
    else addBox(vp, b, col);
}

void outline2D(ViewportPanel& vp, const BusinessCaseSnapshot& s, ColorRGBA col) {
    const double x0 = s.boundsMin.x, y0 = s.boundsMin.y, x1 = s.boundsMax.x, y1 = s.boundsMax.y;
    const double r = s.cornerRadius;
    const Vec2 c[4] = {{x1 - r, y0 + r}, {x1 - r, y1 - r}, {x0 + r, y1 - r}, {x0 + r, y0 + r}};
    std::vector<Float2> pts;
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i <= 6; ++i) {
            const double a = (k - 1 + i / 6.0) * 0.5 * kPi;
            pts.push_back({f1(c[k].x + r * std::cos(a)), f1(c[k].y + r * std::sin(a))});
        }
    for (size_t i = 0; i < pts.size(); ++i) vp.lines2D.push_back({pts[i], pts[(i + 1) % pts.size()], col, 3.0f});
}

void gravityArrow(ViewportPanel& vp, const BusinessCaseSnapshot& s) {
    const double h = s.boundsMax.y - s.boundsMin.y;
    const Float2 o{f1(s.boundsMax.x + 0.12 * h), f1(s.boundsMax.y - 0.1 * h)};
    const Vec2 g = s.metrics.gravity.normalized() * (0.12 * h);
    vp.lines2D.push_back({o, {o.x + f1(g.x), o.y + f1(g.y)}, {250, 204, 21, 255}, 3.0f});
    vp.circles2D.push_back({{o.x + f1(g.x), o.y + f1(g.y)}, f1(0.012 * h), {250, 204, 21, 255}, {250, 204, 21, 255}});
}

const char* titleOf(BusinessCaseKind k) {
    switch (k) {
    case BusinessCaseKind::AcrylicQuicksandLiquid: return "ACRYLIC QUICKSAND AND TILT LIQUID";
    case BusinessCaseKind::SquishyPetGummy: return "SQUISHY PET GUMMY";
    case BusinessCaseKind::ClothRibbonCharm: return "SILK RIBBON AND HANGING CHARM";
    case BusinessCaseKind::MultiRigidStackFling: return "RIGID STACK AND DRAG-FLING";
    case BusinessCaseKind::WaterDropletWaveTouch: return "WATER DROPLETS, WAVES AND TOUCH";
    }
    return "BUSINESS CASE";
}

} // namespace

void BusinessCaseView::select(int sceneId) {
    sceneId_ = sceneId;
    runner_.select(static_cast<BusinessCaseKind>(sceneId - kBusinessCaseFirst));
    tiltDeg_ = 0.0f;
    reset();
}

void BusinessCaseView::applyTilt() {
    const double a = tiltDeg_ * kPi / 180.0;
    runner_.setTiltGravity(9.81 * std::sin(a), -9.81 * std::cos(a));
}

void BusinessCaseView::reset() {
    runner_.reset();
    gesture_ = 0;
    if (tiltDeg_ != 0.0f) applyTilt();
}

void BusinessCaseView::startGesture(Vec2 from, Vec2 delta, int frames) {
    if (gesture_ > 0) runner_.touchUp();
    gesture_ = 0;
    if (!runner_.touchDown(from.x, from.y)) return;
    from_ = from;
    delta_ = delta;
    gesture_ = gestureLen_ = frames;
}

void BusinessCaseView::step(double dt) {
    if (gesture_ > 0) {
        const double u = 1.0 - static_cast<double>(gesture_ - 1) / gestureLen_;
        const Vec2 p = from_ + delta_ * u;
        runner_.touchMove(p.x, p.y);
        runner_.step(dt);
        if (--gesture_ == 0) runner_.touchUp();
        return;
    }
    runner_.step(dt);
}

bool BusinessCaseView::apply(const UiCommand& cmd) {
    if (cmd.id.rfind("biz.", 0) != 0) return false;
    const double s = strength_;
    const BusinessCaseKind k = runner_.kind();
    const BusinessCaseMetrics& m = runner_.metrics();
    if (cmd.kind == UiCommandKind::SetFloat) {
        if (cmd.id == "biz.strength") strength_ = std::clamp(cmd.floatVal, 0.2f, 3.0f);
        else if (cmd.id == "biz.tilt") { tiltDeg_ = std::clamp(cmd.floatVal, -60.0f, 60.0f); applyTilt(); }
        return true;
    }
    if (cmd.kind != UiCommandKind::TriggerAction) return true;

    if (cmd.id == "biz.shake") {
        runner_.shake(12.0 * s, 20.0 * s, 4.0 * s);
    } else if (cmd.id == "biz.wind") {
        if (k == BusinessCaseKind::ClothRibbonCharm) runner_.windGust(2.0 * s, 0, 6.0 * s);
        else if (k == BusinessCaseKind::MultiRigidStackFling) runner_.windGust(4.0 * s, 2.0 * s, 0);
        else runner_.windGust(3.0 * s, 0, 0);
    } else if (cmd.id == "biz.poke") {
        switch (k) {
        case BusinessCaseKind::AcrylicQuicksandLiquid: runner_.poke(m.liquidCenter.x, m.liquidCenter.y, s); break;
        case BusinessCaseKind::SquishyPetGummy: runner_.poke(m.bodyCenter.x, m.bodyCenter.y + 0.3, s); break;
        case BusinessCaseKind::ClothRibbonCharm: runner_.poke(0.3, 1.0, s); break;
        case BusinessCaseKind::MultiRigidStackFling: {
            BusinessCaseSnapshot sn; runner_.snapshot(sn);
            if (!sn.bodies.empty()) runner_.poke(sn.bodies.back().pos.x - 0.1, sn.bodies.back().pos.y, s);
            break;
        }
        case BusinessCaseKind::WaterDropletWaveTouch: runner_.poke(-0.5, 0.2, s); break;
        }
    } else if (cmd.id == "biz.pinch") {
        switch (k) {
        case BusinessCaseKind::AcrylicQuicksandLiquid: runner_.pinch(0.3, m.liquidCenter.y, 0.7, m.liquidCenter.y, s); break;
        case BusinessCaseKind::SquishyPetGummy: runner_.pinch(m.bodyCenter.x - 0.25, m.bodyCenter.y, m.bodyCenter.x + 0.25, m.bodyCenter.y, s); break;
        case BusinessCaseKind::ClothRibbonCharm: runner_.pinch(-0.1, 0.8, 0.0, 0.9, s); break;
        case BusinessCaseKind::MultiRigidStackFling: runner_.pinch(1.6, 0.8, 2.0, 0.8, s); break;
        case BusinessCaseKind::WaterDropletWaveTouch: runner_.pinch(-0.2, 0.0, 0.2, 0.0, s); break;
        }
    } else if (cmd.id == "biz.drag") {
        switch (k) {
        case BusinessCaseKind::AcrylicQuicksandLiquid: startGesture({0.25, m.liquidCenter.y}, {0.5, 0.05}, 40); break;
        case BusinessCaseKind::SquishyPetGummy: startGesture({m.bodyCenter.x, m.bodyCenter.y + 0.2}, {0.3 * s, 0.25 * s}, 40); break;
        case BusinessCaseKind::ClothRibbonCharm: {
            BusinessCaseSnapshot sn; runner_.snapshot(sn);
            if (!sn.chains.empty() && !sn.chains[0].empty()) {
                const Vec3 t = sn.chains[0].back();
                startGesture({t.x, t.y}, {0.3 * s, 0.2 * s}, 40);
            }
            break;
        }
        case BusinessCaseKind::MultiRigidStackFling: {
            BusinessCaseSnapshot sn; runner_.snapshot(sn);
            const BusinessBody* top = nullptr;
            for (const auto& b : sn.bodies) if (!top || b.pos.y > top->pos.y) top = &b;
            if (top) startGesture({top->pos.x, top->pos.y}, {(top->pos.x < 1.8 ? 1.0 : -1.0) * s, 1.4 * s}, 18);
            break;
        }
        case BusinessCaseKind::WaterDropletWaveTouch: startGesture({-1.0, -0.6}, {1.8, 0.3}, 45); break;
        }
    } else if (cmd.id == "biz.hop") {
        if (k == BusinessCaseKind::SquishyPetGummy) startGesture({m.bodyCenter.x, m.bodyCenter.y}, {0, 0}, 3);
    } else if (cmd.id == "biz.level") {
        tiltDeg_ = 0.0f;
        applyTilt();
    }
    return true;
}

void BusinessCaseView::buildPanel(FrameSnapshot& snap, float y, float h, float yawOff, float pitchOff, bool debug) const {
    BusinessCaseSnapshot s;
    runner_.snapshot(s);
    const BusinessCaseMetrics& m = s.metrics;
    ViewportPanel vp;
    vp.normX = 0; vp.normY = y; vp.normW = 1; vp.normH = h;
    vp.is3D = s.is3D;
    vp.groundY = 0;
    vp.drawGroundGrid3D = false;
    vp.cam3D.yawRad = 0.5f + yawOff;
    vp.cam3D.pitchRad = 0.3f + pitchOff;
    if (!s.is3D) {
        vp.cam2DCenter = f2((s.boundsMin + s.boundsMax) * 0.5);
        vp.cam2DViewHeight = f1(1.2 * (s.boundsMax.y - s.boundsMin.y));
        vp.drawGrid2D = false;
    }

    switch (s.kind) {
    case BusinessCaseKind::AcrylicQuicksandLiquid: {
        Grid2DItem g;
        g.cols = s.grid.cols; g.rows = s.grid.rows;
        g.origin = {f1(s.grid.origin.x), f1(s.grid.origin.y)};
        g.size = {f1(s.grid.size.x), f1(s.grid.size.y)};
        g.cellColors.resize(s.grid.values.size());
        const double cw = s.grid.size.x / s.grid.cols, chh = s.grid.size.y / s.grid.rows, cr = s.cornerRadius;
        for (size_t i = 0; i < s.grid.values.size(); ++i) {
            const double px = (static_cast<int>(i) % s.grid.cols + 0.5) * cw, py = (static_cast<int>(i) / s.grid.cols + 0.5) * chh;
            const double qx = std::max(std::abs(px - 0.5 * s.grid.size.x) - (0.5 * s.grid.size.x - cr), 0.0);
            const double qy = std::max(std::abs(py - 0.5 * s.grid.size.y) - (0.5 * s.grid.size.y - cr), 0.0);
            if (std::hypot(qx, qy) > cr) { g.cellColors[i] = {0, 0, 0, 0}; continue; }
            const float a = std::clamp(s.grid.values[i], 0.0f, 1.0f);
            g.cellColors[i] = {static_cast<uint8_t>(30 + 40 * a), static_cast<uint8_t>(41 + 120 * a), static_cast<uint8_t>(59 + 180 * a), 255};
        }
        vp.grids2D.push_back(std::move(g));
        for (const auto& p : s.particles) {
            if (p.layer == 0) {
                if (debug) vp.circles2D.push_back({f2(p.pos), p.radius, {120, 200, 255, 120}, {200, 230, 255, 200}});
                continue;
            }
            const ColorRGBA c{255, static_cast<uint8_t>(170 + 85 * p.glow), static_cast<uint8_t>(60 + 180 * p.glow), 255};
            vp.circles2D.push_back({f2(p.pos), p.radius, c, c});
        }
        outline2D(vp, s, {226, 232, 240, 255});
        gravityArrow(vp, s);
        hud(vp, "Liquid COM (" + num(m.liquidCenter.x, 2) + ", " + num(m.liquidCenter.y, 2) + ")   sand COM (" + num(m.sandCenter.x, 2) + ", " + num(m.sandCenter.y, 2) + ")");
        hud(vp, "Sand settled " + num(100 * m.sandSettledFraction, 0) + "%   escaped " + std::to_string(m.outOfBounds));
        break;
    }
    case BusinessCaseKind::SquishyPetGummy: {
        const double e = clampVal(m.squish, 0.0, 0.6) / 0.6;
        TexturedMeshDraw body = meshDraw(s.meshes[0].positions, s.meshes[0].indices,
            {static_cast<uint8_t>(250), static_cast<uint8_t>(150 - 60 * e), static_cast<uint8_t>(190 - 60 * e), 255}, false);
        body.drawWireframe = debug;
        body.shininess = 60.0f;
        body.specStrength = 0.5f;
        vp.texturedMeshes.push_back(std::move(body));
        for (const auto& b : s.bodies) {
            ColorRGBA c{244, 114, 182, 255};
            if (b.tag == 2 || b.tag == 3) c = {251, 113, 133, 255};
            else if (b.tag == 4) c = {250, 204, 21, 255};
            else if (b.tag == 10) c = {148, 163, 184, 255};
            addBody(vp, b, c);
        }
        if (!s.chains.empty()) vp.lines3D.push_back({f3(s.chains.back()[0]), f3(s.chains.back()[1]), {253, 224, 71, 255}});
        BusinessBody stage; stage.pos = {0, -0.03, 0}; stage.half = {0.9, 0.03, 0.9};
        addBox(vp, stage, {51, 65, 85, 255});
        vp.cam3D.target = {0, 0.5f, 0};
        vp.cam3D.distance = 3.2f;
        vp.cam3D.yawRad = 0.35f + yawOff;
        hud(vp, "Squish " + num(100 * m.squish, 1) + "%  peak " + num(100 * m.peakSquish, 1) + "%   minDetF " + num(m.minDetF));
        hud(vp, "Shape recovery " + num(100 * m.shapeRecovery, 1) + "%   volume " + num(100 * m.volumeRecovery, 1) + "%");
        break;
    }
    case BusinessCaseKind::ClothRibbonCharm: {
        for (const auto& b : s.bodies) {
            const ColorRGBA c = b.tag == 0 ? ColorRGBA{51, 65, 85, 255} : b.tag == 1 ? ColorRGBA{168, 85, 247, 255}
                              : b.tag == 2 ? ColorRGBA{250, 204, 21, 255} : ColorRGBA{203, 213, 225, 255};
            addBody(vp, b, c);
        }
        TexturedMeshDraw r = meshDraw(s.meshes[0].positions, s.meshes[0].indices, {239, 68, 68, 255}, true);
        r.drawWireframe = debug;
        r.shininess = 80.0f;
        r.specStrength = 0.6f;
        vp.texturedMeshes.push_back(std::move(r));
        for (const auto& ch : s.chains)
            for (size_t i = 0; i + 1 < ch.size(); ++i) {
                vp.lines3D.push_back({f3(ch[i]), f3(ch[i + 1]), {253, 230, 138, 255}});
                vp.spheres3D.push_back({f3(ch[i]), 0.012f, {253, 230, 138, 255}});
            }
        vp.cam3D.target = {0, 1.05f, 0};
        vp.cam3D.distance = 3.0f;
        vp.cam3D.yawRad = 0.3f + yawOff;
        vp.cam3D.pitchRad = 0.12f + pitchOff;
        hud(vp, "Ribbon stretch " + num(100 * m.ribbonStretch, 1) + "%  peak " + num(100 * m.peakRibbonStretch, 1) + "%");
        hud(vp, "Charm angle " + num(m.charmAngle * 180 / kPi, 1) + " deg (gravity " + num(m.expectedCharmAngle * 180 / kPi, 1) + ")");
        break;
    }
    case BusinessCaseKind::MultiRigidStackFling: {
        outline2D(vp, s, {160, 175, 195, 255});
        gravityArrow(vp, s);
        const ColorRGBA pal[4] = {{110, 180, 250, 255}, {245, 245, 245, 255}, {90, 215, 155, 255}, {245, 190, 85, 255}};
        for (const auto& b : s.bodies) {
            ColorRGBA c = pal[std::clamp(b.tag, 0, 3)];
            if (b.sleeping) c = {static_cast<uint8_t>(c.r * 0.6), static_cast<uint8_t>(c.g * 0.6), static_cast<uint8_t>(c.b * 0.6), 255};
            const ColorRGBA line{235, 245, 255, 255};
            if (b.shape == BusinessShape::Sphere) vp.circles2D.push_back({f2(b.pos), f1(b.half.x), c, line});
            else vp.boxes2D.push_back({f2(b.pos), f2(b.half), f1(b.angle), c, line});
            if (b.tag == 1) {
                const Vec2 o = rotate2D(b.angle, {0.45 * b.half.x, 0.45 * b.half.y});
                const ColorRGBA pip{30, 41, 59, 255};
                vp.circles2D.push_back({{f1(b.pos.x + o.x), f1(b.pos.y + o.y)}, 0.04f, pip, pip});
                vp.circles2D.push_back({{f1(b.pos.x - o.x), f1(b.pos.y - o.y)}, 0.04f, pip, pip});
            }
        }
        hud(vp, "Awake " + std::to_string(m.awakeCount) + " / " + std::to_string(m.bodyCount) + "   collisions " + std::to_string(m.collisionEvents));
        hud(vp, "Last fling " + num(m.flingVelocity.len(), 2) + " m/s   peak impulse " + num(m.peakCollisionImpulse, 2) + " N*s");
        break;
    }
    case BusinessCaseKind::WaterDropletWaveTouch: {
        for (const auto& b : s.bodies) {
            if (b.tag == 0) {
                addBox(vp, b, {250, 204, 21, 255});
                vp.spheres3D.push_back({f3(b.pos + b.rot.rotate({0.5 * b.half.x, b.half.y + 0.06, 0})), 0.09f, {250, 204, 21, 255}});
            } else if (b.tag == 1) addBox(vp, b, {45, 58, 78, 255});
            else addBox(vp, b, {148, 197, 230, 70});
        }
        TexturedMeshDraw w = meshDraw(s.meshes[0].positions, s.meshes[0].indices, {58, 172, 230, 180}, true);
        w.alphaBlend = true;
        w.shininess = 90.0f;
        w.specStrength = 0.8f;
        w.drawWireframe = debug;
        vp.texturedMeshes.push_back(std::move(w));
        for (const auto& p : s.particles) vp.spheres3D.push_back({f3(p.pos), 1.6f * p.radius, {186, 230, 253, 255}});
        vp.drawGroundGrid3D = false;
        vp.cam3D.target = {0, 0.5f, -0.4f};
        vp.cam3D.distance = 5.5f;
        vp.cam3D.yawRad = 0.25f + yawOff;
        vp.cam3D.pitchRad = 0.4f + pitchOff;
        hud(vp, "Wave " + num(m.waveHeight, 4) + " m  peak " + num(m.peakWaveHeight, 4) + " m");
        hud(vp, "Draft " + num(m.floatDraft, 3) + " m (eq " + num(m.expectedDraft, 3) + ")   droplets " + std::to_string(m.dropletClusters));
        break;
    }
    }
    if (s.touching) {
        if (s.is3D) vp.spheres3D.push_back({f3(s.touchPoint), 0.04f, {250, 204, 21, 255}});
        else vp.circles2D.push_back({f2(s.touchPoint), f1(0.02 * (s.boundsMax.y - s.boundsMin.y)), {250, 204, 21, 255}, {255, 255, 255, 255}});
    }
    const std::string title = titleOf(s.kind);
    snap.headerTitle = "SCENE " + std::to_string(sceneId_) + ": " + title + "  FRAME " + std::to_string(snap.frameIndex);
    vp.title = title;
    vp.badge = m.finite ? "BUSINESS CASE" : "NON-FINITE";
    vp.badgeColor = m.finite ? ColorRGBA{34, 197, 94, 255} : ColorRGBA{239, 68, 68, 255};
    snap.panels.push_back(std::move(vp));
}

void BusinessCaseView::buildControls(UiPanelSnapshot& ui) const {
    auto add = [&](const std::string& id, const std::string& label, ParamKind kind) -> ParamControl& {
        ParamControl c; c.id = id; c.label = label; c.kind = kind;
        ui.controls.push_back(std::move(c));
        return ui.controls.back();
    };
    auto slider = [&](const std::string& id, const std::string& label, float v, float lo, float hi) {
        auto& c = add(id, label, ParamKind::FloatSlider); c.floatVal = v; c.floatMin = lo; c.floatMax = hi;
    };
    auto button = [&](const std::string& id, const std::string& label) { add(id, label, ParamKind::ActionButton); };
    auto metric = [&](const std::string& id, const std::string& label, const std::string& txt) {
        add(id, label, ParamKind::ReadOnlyMetric).metricText = txt;
    };
    const BusinessCaseMetrics& m = runner_.metrics();
    const BusinessCaseKind k = runner_.kind();
    add("biz.h", "Mobile Input", ParamKind::SectionHeader);
    slider("biz.tilt", "Tilt (deg)", tiltDeg_, -60.0f, 60.0f);
    slider("biz.strength", "Strength", strength_, 0.2f, 3.0f);
    button("biz.level", "Level Device");
    button("biz.shake", "Shake");
    switch (k) {
    case BusinessCaseKind::AcrylicQuicksandLiquid:
        button("biz.poke", "Tap Swirl"); button("biz.pinch", "Pinch Swirl"); button("biz.drag", "Stir"); button("biz.wind", "Wind Gust");
        break;
    case BusinessCaseKind::SquishyPetGummy:
        button("biz.poke", "Poke Squish"); button("biz.pinch", "Pinch AND Knead"); button("biz.drag", "Knead Drag");
        button("biz.hop", "Tap to Hop"); button("biz.wind", "Wind Gust");
        break;
    case BusinessCaseKind::ClothRibbonCharm:
        button("biz.poke", "Poke Charm"); button("biz.pinch", "Pull Ribbon"); button("biz.drag", "Drag Charm"); button("biz.wind", "Wind Gust");
        break;
    case BusinessCaseKind::MultiRigidStackFling:
        button("biz.poke", "Tap Nudge"); button("biz.pinch", "Scatter"); button("biz.drag", "Grab AND Fling"); button("biz.wind", "Wind Gust");
        break;
    case BusinessCaseKind::WaterDropletWaveTouch:
        button("biz.poke", "Water Touch"); button("biz.pinch", "Drop Toy"); button("biz.drag", "Drag Wake"); button("biz.wind", "Wind Gust");
        break;
    }
    add("biz.m", "Live Diagnostics", ParamKind::SectionHeader);
    metric("biz.m.ke", "Kinetic Energy", num(m.kineticEnergy, 4) + " J");
    switch (k) {
    case BusinessCaseKind::AcrylicQuicksandLiquid:
        metric("biz.m.sand", "Sand Settled", num(100 * m.sandSettledFraction, 0) + "%");
        metric("biz.m.oob", "Escaped", std::to_string(m.outOfBounds));
        break;
    case BusinessCaseKind::SquishyPetGummy:
        metric("biz.m.sq", "Peak Squish", num(100 * m.peakSquish, 1) + "%");
        metric("biz.m.sh", "Shape Recovery", num(100 * m.shapeRecovery, 1) + "%");
        metric("biz.m.det", "Worst minDetF", num(m.worstMinDetF));
        break;
    case BusinessCaseKind::ClothRibbonCharm:
        metric("biz.m.st", "Peak Stretch", num(100 * m.peakRibbonStretch, 1) + "%");
        metric("biz.m.pen", "Max Penetration", num(m.maxPenetration, 5) + " m");
        break;
    case BusinessCaseKind::MultiRigidStackFling:
        metric("biz.m.aw", "Awake Bodies", std::to_string(m.awakeCount) + " / " + std::to_string(m.bodyCount));
        metric("biz.m.col", "Collision Events", std::to_string(m.collisionEvents));
        break;
    case BusinessCaseKind::WaterDropletWaveTouch:
        metric("biz.m.wv", "Peak Wave", num(m.peakWaveHeight, 4) + " m");
        metric("biz.m.dr", "Draft", num(m.floatDraft, 3) + " m");
        break;
    }
}

} // namespace mphys_vis
