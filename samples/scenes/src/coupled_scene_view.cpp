#include "mphys_samples/coupled_scene_view.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace mphys_vis {

using namespace mphys;

namespace {

Float3 f3(const Vec3& v) { return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)}; }

std::string num(double v, int p = 3) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(p) << v;
    return o.str();
}

TexturedMeshDraw meshDraw(const std::vector<Vec3>& pos, const std::vector<uint32_t>& idx, ColorRGBA tint, bool twoSided) {
    TexturedMeshDraw m;
    std::vector<Vec3> nrm(pos.size(), Vec3{0, 0, 0});
    for (size_t i = 0; i + 2 < idx.size(); i += 3) {
        const Vec3 n = cross3(pos[idx[i + 1]] - pos[idx[i]], pos[idx[i + 2]] - pos[idx[i]]);
        nrm[idx[i]] += n; nrm[idx[i + 1]] += n; nrm[idx[i + 2]] += n;
    }
    m.positions.reserve(pos.size());
    m.normals.reserve(pos.size());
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

void addBox(ViewportPanel& vp, const Vec3& c, const Vec3& h, const Quat& q, ColorRGBA col) {
    std::vector<Vec3> pos;
    std::vector<uint32_t> idx;
    const Vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int a = 0; a < 3; ++a)
        for (int s = -1; s <= 1; s += 2) {
            const Vec3 n = axes[a] * s, u = axes[(a + 1) % 3], v = cross3(n, u);
            const uint32_t b = static_cast<uint32_t>(pos.size());
            const double cs[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
            for (const auto& k : cs) {
                const Vec3 l = n + u * k[0] + v * k[1];
                pos.push_back(c + q.rotate({l.x * h.x, l.y * h.y, l.z * h.z}));
            }
            idx.insert(idx.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
        }
    vp.texturedMeshes.push_back(meshDraw(pos, idx, col, false));
}

void addCapsule(ViewportPanel& vp, const Vec3& a, const Vec3& b, double r, ColorRGBA col) {
    const int n = 8;
    for (int i = 0; i <= n; ++i) vp.spheres3D.push_back({f3(a + (b - a) * (static_cast<double>(i) / n)), static_cast<float>(r), col});
}

void drawRigids(ViewportPanel& vp, const RigidSoftCoupler& c) {
    for (const auto& r : c.rigids) {
        if (!r.enabled) continue;
        if (r.shape == CoupledShape::Sphere) {
            vp.spheres3D.push_back({f3(r.body.pos), static_cast<float>(r.radius), {245, 158, 11, 255}});
        } else {
            if (r.kinematic) addBox(vp, r.body.pos - Vec3{0, r.body.halfExtents.y - 0.04, 0}, {0.75, 0.04, 0.75}, r.body.rot, {148, 163, 184, 255});
            else addBox(vp, r.body.pos, r.body.halfExtents, r.body.rot, {239, 68, 68, 255});
        }
    }
}

void drawSoft(ViewportPanel& vp, const RigidSoftCoupler& c, ColorRGBA tint, bool debug) {
    std::vector<uint32_t> idx(c.surface.begin(), c.surface.end());
    TexturedMeshDraw m = meshDraw(c.soft().positions(), idx, tint, false);
    m.drawWireframe = debug;
    m.shininess = 48.0f;
    m.specStrength = 0.4f;
    vp.texturedMeshes.push_back(std::move(m));
}

void hud(ViewportPanel& vp, const std::string& s) { vp.hudLines.push_back({s, {226, 232, 240, 255}, 1}); }

} // namespace

void CoupledSceneView::select(int sceneId) {
    sceneId_ = sceneId;
    runner_.select(static_cast<CoupledSceneKind>(sceneId - kCoupledSceneFirst));
    reset();
}

void CoupledSceneView::reset() {
    runner_.reset();
    dragFrames_ = 0;
    if (wind_ != 0.0f) runner_.setWind({wind_, 0, 0.3 * wind_});
}

void CoupledSceneView::step(double dt) {
    if (dragFrames_ > 0) {
        const double u = 1.0 - dragFrames_ / 40.0;
        runner_.moveDrag(dragFrom_ + dragDelta_ * u);
        if (--dragFrames_ == 0) runner_.endDrag();
    }
    runner_.step(dt);
    if (runner_.log().size() > 512) runner_.clearLog();
}

bool CoupledSceneView::apply(const UiCommand& cmd) {
    if (cmd.id.rfind("coupled.", 0) != 0) return false;
    const double s = strength_;
    const CoupledSceneKind k = runner_.kind();
    if (cmd.kind == UiCommandKind::SetFloat) {
        if (cmd.id == "coupled.strength") strength_ = std::clamp(cmd.floatVal, 0.2f, 3.0f);
        else if (cmd.id == "coupled.wind") {
            wind_ = std::clamp(cmd.floatVal, -8.0f, 8.0f);
            runner_.setWind({wind_, 0, 0.3 * wind_});
        } else if (cmd.id == "coupled.friction" && runner_.clothContact()) {
            runner_.clothContact()->setFriction(cmd.floatVal);
        }
        return true;
    }
    if (cmd.kind == UiCommandKind::SetBool) {
        if (cmd.id == "coupled.moving" && runner_.clothContact()) runner_.clothContact()->setMoving(cmd.boolVal);
        return true;
    }
    if (cmd.kind != UiCommandKind::TriggerAction) return true;
    if (cmd.id == "coupled.impulse") {
        if (k == CoupledSceneKind::FluidSolid) runner_.impulse({2.0 * s, 0, 0.5 * s});
        else if (k == CoupledSceneKind::SoftRecovery) runner_.impulse({0, 2.5 * s, 0});
        else runner_.impulse({0.6 * s, 2.5 * s, 0});
    } else if (cmd.id == "coupled.drop") {
        if (k == CoupledSceneKind::SoftRecovery) runner_.softRecovery()->startPress(std::min(0.65, 0.5 * s));
        else if (k == CoupledSceneKind::RigidSoft) runner_.drop({-0.3, 1.0, 0}, s);
        else runner_.drop({0, 1.0, 0}, s);
    } else if (cmd.id == "coupled.drag") {
        Vec3 at{0, 0.5, 0};
        Vec3 delta{0.4, 0.4, 0};
        if (auto* a = runner_.rigidSoft()) at = a->coupler().rigids[0].body.pos;
        if (auto* b = runner_.fluidSolid()) { at = b->world().body(0).position; delta = {1.0, 0.0, 0.3}; }
        if (auto* c = runner_.clothContact()) { at = c->metrics().clothCentroid + Vec3{0.5, 0, 0.5}; delta = {0.2, 0.5, 0.2}; }
        if (auto* d = runner_.softRecovery()) { at = d->coupler().softCenter() + Vec3{0, 0.4, 0}; delta = {0.35, 0.4, 0}; }
        if (runner_.beginDrag(at)) {
            dragFrom_ = runner_.scene().dragTarget();
            dragDelta_ = delta * s;
            dragFrames_ = 40;
        }
    } else if (cmd.id == "coupled.release") {
        if (auto* d = runner_.softRecovery()) d->releasePress();
        dragFrames_ = 0;
        runner_.endDrag();
    } else if (cmd.id == "coupled.kick") {
        runner_.impulse({1.5 * s, 0.5 * s, 0}, 1);
    }
    return true;
}

void CoupledSceneView::buildPanel(FrameSnapshot& snap, float y, float h, float yawOff, float pitchOff, bool debug) const {
    ViewportPanel vp;
    vp.normX = 0; vp.normY = y; vp.normW = 1; vp.normH = h;
    vp.is3D = true;
    vp.groundY = 0;
    vp.cam3D.target = {0, 0.5f, 0};
    vp.cam3D.distance = 4.0f;
    vp.cam3D.yawRad = 0.6f + yawOff;
    vp.cam3D.pitchRad = 0.35f + pitchOff;
    const CoupledMetrics& m = runner_.metrics();
    std::string title;

    if (const auto* a = runner_.rigidSoft()) {
        title = "RIGID-SOFT COUPLING";
        drawSoft(vp, a->coupler(), {56, 189, 248, 255}, debug);
        drawRigids(vp, a->coupler());
        vp.cam3D.target = {0, 0.6f, 0};
        vp.cam3D.distance = 4.2f;
        hud(vp, "Indentation " + num(100 * m.softCompression, 1) + "%  peak " + num(100 * m.peakSoftCompression, 1) + "%");
        hud(vp, "Rebound " + num(m.rigidRebound) + " m   Impulse " + num(m.couplingImpulse, 1) + " N*s");
        hud(vp, "Max penetration " + num(m.maxPenetration, 5) + " m   minDetF " + num(m.minDetF));
    } else if (const auto* b = runner_.fluidSolid()) {
        title = "FLUID-SOLID COUPLING";
        const auto& cfg = b->config();
        const int n = 41;
        std::vector<Vec3> pos(static_cast<size_t>(n * n));
        std::vector<uint32_t> idx;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const double x = -cfg.tankHalf + 2 * cfg.tankHalf * i / (n - 1);
                const double z = -cfg.tankHalf + 2 * cfg.tankHalf * j / (n - 1);
                pos[static_cast<size_t>(j * n + i)] = {x, b->surfaceHeight(x, z), z};
            }
        for (int j = 0; j + 1 < n; ++j)
            for (int i = 0; i + 1 < n; ++i) {
                const uint32_t q = static_cast<uint32_t>(j * n + i);
                idx.insert(idx.end(), {q, q + n, q + 1, q + 1, q + n, q + n + 1});
            }
        TexturedMeshDraw water = meshDraw(pos, idx, {58, 172, 230, 170}, true);
        water.alphaBlend = true;
        water.shininess = 90.0f;
        water.specStrength = 0.8f;
        water.drawWireframe = debug;
        for (int i = 0; i < b->world().bodyCount(); ++i) {
            const auto& body = b->world().body(i);
            const auto& info = b->solids()[static_cast<size_t>(i)];
            const ColorRGBA col = info.density > cfg.fluidDensity ? ColorRGBA{100, 116, 139, 255}
                                : info.density < 400 ? ColorRGBA{217, 160, 102, 255} : ColorRGBA{239, 68, 68, 255};
            addBox(vp, body.position, body.halfExtents, body.orientation, col);
        }
        addBox(vp, {0, -cfg.tankDepth - 0.05, 0}, {cfg.tankHalf, 0.05, cfg.tankHalf}, Quat::identity(), {45, 58, 78, 255});
        vp.texturedMeshes.push_back(std::move(water));
        for (const auto& t : b->tracers()) vp.spheres3D.push_back({f3(t.pos + Vec3{0, 0.01, 0}), 0.018f, {224, 242, 254, 255}});
        for (const auto& t : b->splashes()) vp.spheres3D.push_back({f3(t.pos), 0.03f, {240, 249, 255, 255}});
        vp.drawGroundGrid3D = false;
        vp.cam3D.target = {0, -0.2f, 0};
        vp.cam3D.distance = 6.5f;
        vp.cam3D.pitchRad = 0.45f + pitchOff;
        for (int i = 0; i < std::min(3, b->world().bodyCount()); ++i) {
            const auto& info = b->solids()[static_cast<size_t>(i)];
            hud(vp, info.name + " rho=" + num(info.density, 0) + " submerged " + num(100 * b->world().body(i).lastSubmergedFraction, 1) +
                    "% (eq " + num(100 * info.expectedDraft(), 1) + "%)");
        }
        hud(vp, "Displaced " + num(m.displacedVolume, 4) + " m^3   flow " + num(m.fluidMaxSpeed) + " m/s");
    } else if (const auto* c = runner_.clothContact()) {
        title = "CLOTH CONTACT";
        const auto& cl = c->cloth();
        const auto& p = cl.particles();
        const int R = cl.config().rows, C = cl.config().cols;
        std::vector<Vec3> pos(static_cast<size_t>(p.count));
        for (int i = 0; i < p.count; ++i) pos[static_cast<size_t>(i)] = {p.px[i], p.py[i], p.pz[i]};
        std::vector<uint32_t> idx;
        for (int r = 0; r + 1 < R; ++r)
            for (int k = 0; k + 1 < C; ++k) {
                const uint32_t q = static_cast<uint32_t>(r * C + k), w = static_cast<uint32_t>(C);
                idx.insert(idx.end(), {q, q + w, q + 1, q + 1, q + w, q + w + 1});
            }
        for (int i = 0; i < cl.colliderCount(); ++i) {
            const auto& o = cl.collider(i);
            if (!o.enabled) continue;
            const ColorRGBA fill = i == c->moverCollider() ? ColorRGBA{245, 158, 11, 255} : ColorRGBA{168, 85, 247, 255};
            switch (o.type) {
            case ClothColliderType::Sphere: vp.spheres3D.push_back({{o.ax, o.ay, o.az}, o.radius, fill}); break;
            case ClothColliderType::Capsule: addCapsule(vp, {o.ax, o.ay, o.az}, {o.bx, o.by, o.bz}, o.radius, fill); break;
            case ClothColliderType::Box: addBox(vp, {o.ax, o.ay, o.az}, {o.bx, o.by, o.bz}, Quat{o.qw, o.qx, o.qy, o.qz}, fill); break;
            case ClothColliderType::Plane: break;
            }
        }
        if (c->hasSdf()) {
            const auto& bx = c->sdf().node(0);
            const auto& sp = c->sdf().node(1);
            addBox(vp, bx.translation, bx.halfExtents, bx.rotation, {34, 197, 94, 255});
            vp.spheres3D.push_back({f3(sp.translation), static_cast<float>(sp.radius), {34, 197, 94, 255}});
        }
        TexturedMeshDraw cloth = meshDraw(pos, idx, {244, 114, 182, 255}, true);
        cloth.drawWireframe = debug;
        vp.texturedMeshes.push_back(std::move(cloth));
        vp.cam3D.target = {0, 0.35f, 0};
        vp.cam3D.distance = 3.0f;
        hud(vp, "Contacts " + std::to_string(m.activeContacts) + "   max penetration " + num(m.maxPenetration, 5) + " m");
        hud(vp, "Stretch " + num(100 * m.clothStretch, 1) + "%   mean speed " + num(m.clothMeanSpeed) + " m/s");
    } else if (const auto* d = runner_.softRecovery()) {
        title = "SOFTBODY RECOVERY";
        const double e = clampVal(1.0 - m.shapeRecovery, 0.0, 0.5) * 2.0;
        const ColorRGBA tint{static_cast<uint8_t>(74 + 170 * e), static_cast<uint8_t>(222 - 120 * e), static_cast<uint8_t>(128 - 60 * e), 255};
        drawSoft(vp, d->coupler(), tint, debug);
        drawRigids(vp, d->coupler());
        vp.cam3D.target = {0, 0.45f, 0};
        vp.cam3D.distance = 3.4f;
        hud(vp, "Strain " + num(100 * m.strain, 1) + "%  peak " + num(100 * m.peakStrain, 1) + "%");
        hud(vp, "Shape recovery " + num(100 * m.shapeRecovery, 1) + "%   volume " + num(100 * m.volumeRecovery, 1) + "%");
        hud(vp, "minDetF " + num(m.minDetF) + "   inverted " + std::to_string(m.invertedElements));
    }
    if (runner_.scene().dragging()) vp.spheres3D.push_back({f3(runner_.scene().dragTarget()), 0.04f, {250, 204, 21, 255}});
    snap.headerTitle = "SCENE " + std::to_string(sceneId_) + ": " + title + "  FRAME " + std::to_string(snap.frameIndex);
    vp.title = title;
    vp.badge = m.finite ? "COUPLED" : "NON-FINITE";
    vp.badgeColor = m.finite ? ColorRGBA{34, 197, 94, 255} : ColorRGBA{239, 68, 68, 255};
    snap.panels.push_back(std::move(vp));
}

void CoupledSceneView::buildControls(UiPanelSnapshot& ui) const {
    auto add = [&](const std::string& id, const std::string& label, ParamKind kind) -> ParamControl& {
        ParamControl c; c.id = id; c.label = label; c.kind = kind;
        ui.controls.push_back(std::move(c));
        return ui.controls.back();
    };
    auto slider = [&](const std::string& id, const std::string& label, float v, float lo, float hi) {
        auto& c = add(id, label, ParamKind::FloatSlider); c.floatVal = v; c.floatMin = lo; c.floatMax = hi;
    };
    auto metric = [&](const std::string& id, const std::string& label, const std::string& txt) {
        add(id, label, ParamKind::ReadOnlyMetric).metricText = txt;
    };
    const CoupledMetrics& m = runner_.metrics();
    const CoupledSceneKind k = runner_.kind();
    add("coupled.h", "Interaction", ParamKind::SectionHeader);
    slider("coupled.strength", "Strength", strength_, 0.2f, 3.0f);
    slider("coupled.wind", "Wind (m/s)", wind_, -8.0f, 8.0f);
    add("coupled.impulse", "Apply Impulse", ParamKind::ActionButton);
    add("coupled.drag", k == CoupledSceneKind::SoftRecovery ? "Pinch & Stretch" : "Drag", ParamKind::ActionButton);
    add("coupled.drop", k == CoupledSceneKind::SoftRecovery ? "Press" : "Drop Object", ParamKind::ActionButton);
    if (k == CoupledSceneKind::SoftRecovery) add("coupled.release", "Release", ParamKind::ActionButton);
    if (const auto* c = runner_.clothContact()) {
        add("coupled.kick", "Kick Obstacle", ParamKind::ActionButton);
        slider("coupled.friction", "Friction", c->cloth().collider(c->moverCollider()).friction, 0.0f, 1.5f);
        add("coupled.moving", "Moving Obstacles", ParamKind::Checkbox).boolVal = c->moving();
    }
    add("coupled.m", "Live Diagnostics", ParamKind::SectionHeader);
    metric("coupled.m.ke", "Kinetic Energy", num(m.kineticEnergy) + " J");
    metric("coupled.m.pen", "Max Penetration", num(m.maxPenetration, 5) + " m");
    metric("coupled.m.ev", "Events", std::to_string(m.eventCount));
    switch (k) {
    case CoupledSceneKind::RigidSoft:
        metric("coupled.m.ind", "Peak Indentation", num(100 * m.peakSoftCompression, 1) + "%");
        metric("coupled.m.reb", "Rebound", num(m.rigidRebound) + " m");
        break;
    case CoupledSceneKind::FluidSolid:
        metric("coupled.m.disp", "Displaced Volume", num(m.displacedVolume, 4) + " m^3");
        metric("coupled.m.wave", "Peak Wave", num(m.peakWaveAmplitude, 4) + " m");
        break;
    case CoupledSceneKind::ClothContact:
        metric("coupled.m.st", "Peak Stretch", num(100 * m.peakClothStretch, 1) + "%");
        metric("coupled.m.c", "Contacts", std::to_string(m.activeContacts));
        break;
    case CoupledSceneKind::SoftRecovery:
        metric("coupled.m.sh", "Shape Recovery", num(100 * m.shapeRecovery, 1) + "%");
        metric("coupled.m.det", "Worst minDetF", num(m.worstMinDetF));
        break;
    }
}

} // namespace mphys_vis
