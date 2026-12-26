#include "gym_cloth_scarf.hpp"

#include "mphys/cloth3d.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace mphys_gym {

namespace {

constexpr double kPi = 3.14159265358979323846;

std::string fmt(double v, int prec = 4) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, std::isfinite(v) ? v : 0.0);
    return buf;
}

double numParam(const Json* params, const char* name, double def, double lo, double hi) {
    if (!params) return def;
    const Json* v = params->find(name);
    if (!v) return def;
    if (!v->isNumber()) throw std::runtime_error(std::string("parameter '") + name + "' must be a number");
    const double d = v->asNumber();
    if (!std::isfinite(d) || d < lo || d > hi)
        throw std::runtime_error(std::string("parameter '") + name + "' out of range");
    return d;
}

// Side view: x right, y up. The scarf is drawn as its grid edges.
struct SceneGeom {
    int rows = 36;
    int cols = 9;
    double spacing = 0.05;
    double startX = -1.6;
    double startY = 1.25;
    double tiltDeg = -30.0;
    double mass = 0.0006;
    double updraft = 4.0;
    double tDrop = 1.9;
    double lateWind = 1.0;
    double barY = 1.0;
    double barRadius = 0.04;
    double hornX = 1.45;
    double hornY = 0.5;
    double veeHalf = 0.45;
    double veeHeight = 0.7;
    double veeSpan = 0.8;
    double hornHalfThickness = 0.04;
};

struct Rollout {
    double minClear = 1e9;
    double minBarClear = 1e9;
    double minHornClear = 1e9;
    double maxStretch = 0.0;
    double comXFinal = 0.0, comYFinal = 0.0;
    double speedFinal = 0.0;
    double comYMinAfterSnag = 1e9;
    double maxComXAfterSnag = -1e9;
    bool finite = true;
    bool crossedBar = false;
    double barCrossClearance = 1e9; // vertical gap of scarf above bar top when COM passes bar x
    int snagFrame = -1;
};

GymDrawPrim line(double x0, double y0, double x1, double y1, RGB c) {
    GymDrawPrim p; p.kind = 0; p.pts = {{x0, y0}, {x1, y1}}; p.color = c; return p;
}
GymDrawPrim dot(double x, double y, double r, RGB c) {
    GymDrawPrim p; p.kind = 1; p.pts = {{x, y}}; p.radius = r; p.color = c; return p;
}

} // namespace

ClothScarfGymParams parseClothScarfParams(const Json* params) {
    ClothScarfGymParams p;
    p.durationS = numParam(params, "duration_s", 8.0, 2.0, 20.0);
    p.wind = numParam(params, "wind", 6.0, 0.0, 20.0);
    p.friction = numParam(params, "friction", 0.8, 0.0, 5.0);
    p.horns = numParam(params, "horns", 1.0, 0.0, 1.0) >= 0.5;
    p.bar = numParam(params, "bar", 1.0, 0.0, 1.0) >= 0.5;
    return p;
}

Json runClothScarfGym(const ClothScarfGymParams& gp, GymCaptureSink* sink, bool& passed) {
    using namespace mphys;
    SceneGeom g;
    Cloth3DConfig cfg;
    cfg.rows = g.rows;
    cfg.cols = g.cols;
    cfg.spacing = static_cast<float>(g.spacing);
    cfg.pinTopRow = false;
    cfg.enableLRA = false;
    cfg.enableCapsule = false;
    cfg.substeps = 8;
    cfg.iterations = 4;
    cfg.damping = 0.995f;
    cfg.massPerVertex = static_cast<float>(g.mass);
    cfg.enableSelfCollision = true;
    cfg.selfThickness = 0.012f;
    Cloth3DSim cloth(cfg, Capsule3Df{});

    const double width = (g.cols - 1) * g.spacing;
    const double th = g.tiltDeg * kPi / 180.0;
    for (int r = 0; r < g.rows; ++r) {
        for (int c = 0; c < g.cols; ++c) {
            cloth.setVertexPosition(r * g.cols + c,
                                    static_cast<float>(g.startX - r * g.spacing * std::cos(th)),
                                    static_cast<float>(g.startY - r * g.spacing * std::sin(th)),
                                    static_cast<float>(c * g.spacing - 0.5 * width));
        }
    }

    int barId = -1;
    if (gp.bar) {
        ClothCollider3D bar;
        bar.type = ClothColliderType::Capsule;
        bar.ax = 0.0f; bar.ay = static_cast<float>(g.barY); bar.az = -0.9f;
        bar.bx = 0.0f; bar.by = static_cast<float>(g.barY); bar.bz = 0.9f;
        bar.radius = static_cast<float>(g.barRadius);
        bar.friction = static_cast<float>(gp.friction);
        barId = cloth.addCollider(bar);
    }

    struct HornDraw { double x0, y0, x1, y1; };
    std::vector<int> hornIds;
    std::vector<HornDraw> hornDraw;
    if (gp.horns) {
        for (int s = -1; s <= 1; s += 2) {
            ClothCollider3D h;
            h.type = ClothColliderType::Box;
            const double x0 = g.hornX, y0 = g.hornY;
            const double x1 = g.hornX + s * g.veeHalf, y1 = g.hornY + g.veeHeight;
            const double dx = x1 - x0, dy = y1 - y0;
            const double L = std::sqrt(dx * dx + dy * dy);
            const double ang = std::atan2(dy, dx);
            h.ax = static_cast<float>(0.5 * (x0 + x1));
            h.ay = static_cast<float>(0.5 * (y0 + y1));
            h.az = 0.0f;
            h.bx = static_cast<float>(0.5 * L);
            h.by = static_cast<float>(g.hornHalfThickness);
            h.bz = static_cast<float>(g.veeSpan);
            h.qz = static_cast<float>(std::sin(0.5 * ang));
            h.qw = static_cast<float>(std::cos(0.5 * ang));
            h.friction = static_cast<float>(gp.friction);
            hornIds.push_back(cloth.addCollider(h));
            hornDraw.push_back({x0, y0, x1, y1});
        }
    }

    const float wind = static_cast<float>(gp.wind);
    const float updraft = static_cast<float>(g.updraft);
    const float tDrop = static_cast<float>(g.tDrop);
    const float lateWind = static_cast<float>(g.lateWind);
    cloth.setWindField([wind, updraft, tDrop, lateWind](float x, float y, float, float t,
                                                        float& wx, float& wy, float& wz) {
        const float gust = 1.0f + 0.25f * std::sin(2.3f * t) + 0.1f * std::sin(3.1f * x + 1.7f * t);
        const bool late = t >= tDrop;
        wx = wind * gust * (late ? lateWind : 1.0f);
        const float up = late ? updraft * 0.35f : updraft;
        wy = up + 0.12f * wind * std::sin(1.3f * t + 0.8f * x) * std::exp(-std::max(0.0f, y - 1.0f));
        wz = 0.0f;
    });

    const float dt = 1.0f / 60.0f;
    const int frames = std::max(1, static_cast<int>(std::lround(gp.durationS / dt)));
    Rollout ro;

    if (sink) {
        sink->setBounds(-3.5, 3.2, -0.8, 3.6);
        sink->setCsvHeader("frame,time_s,com_x,com_y,mean_speed,max_stretch_pct,bar_clearance_m,horn_clearance_m");
    }

    auto snapshot = [&](int frame, double t) {
        if (!sink || !sink->wantsSnapshot(frame)) return;
        GymDrawSnap sn;
        sn.frame = frame;
        const auto& p = cloth.particles();
        if (barId >= 0) {
            sn.prims.push_back(dot(0.0, g.barY, 5.0, RGB{220, 180, 80}));
        }
        for (const auto& h : hornDraw) {
            sn.prims.push_back(line(h.x0, h.y0, h.x1, h.y1, RGB{235, 120, 80}));
        }
        auto id = [&](int r, int c) { return r * g.cols + c; };
        for (int r = 0; r < g.rows; ++r) {
            for (int c = 0; c < g.cols; ++c) {
                const int a = id(r, c);
                if (c + 1 < g.cols) {
                    const int b = id(r, c + 1);
                    sn.prims.push_back(line(p.px[a], p.py[a], p.px[b], p.py[b], RGB{120, 200, 255}));
                }
                if (r + 1 < g.rows) {
                    const int b = id(r + 1, c);
                    sn.prims.push_back(line(p.px[a], p.py[a], p.px[b], p.py[b], RGB{90, 160, 230}));
                }
            }
        }
        sn.lines.push_back("T=" + fmt(t, 2) + "S STRETCH=" + fmt(cloth.maxEdgeStretch() * 100.0, 1) + "%");
        sn.lines.push_back(std::string("HORNS=") + (gp.horns ? "ON" : "OFF"));
        sink->addSnapshot(std::move(sn));
    };

    snapshot(0, 0.0);
    double prevComX = -1e9;
    for (int f = 0; f < frames; ++f) {
        cloth.step(dt);
        const double t = (f + 1) * dt;
        const auto& p = cloth.particles();
        double cx = 0, cy = 0, sp = 0;
        double minY = 1e9;
        for (int i = 0; i < p.count; ++i) {
            cx += p.px[i]; cy += p.py[i];
            sp += std::sqrt(double(p.vx[i]) * p.vx[i] + double(p.vy[i]) * p.vy[i] + double(p.vz[i]) * p.vz[i]);
            minY = std::min(minY, double(p.py[i]));
            if (!std::isfinite(p.px[i]) || !std::isfinite(p.py[i]) || !std::isfinite(p.pz[i])) ro.finite = false;
            if (barId >= 0)
                ro.minBarClear = std::min(ro.minBarClear, cloth.colliderSignedDistance(barId, p.px[i], p.py[i], p.pz[i]));
            for (int h : hornIds)
                ro.minHornClear = std::min(ro.minHornClear, cloth.colliderSignedDistance(h, p.px[i], p.py[i], p.pz[i]));
        }
        cx /= p.count; cy /= p.count; sp /= p.count;
        ro.maxStretch = std::max(ro.maxStretch, cloth.maxEdgeStretch());
        ro.comXFinal = cx; ro.comYFinal = cy; ro.speedFinal = sp;
        if (prevComX < 0.0 && cx >= 0.0) {
            ro.crossedBar = minY > g.barY + g.barRadius;
            ro.barCrossClearance = minY - (g.barY + g.barRadius);
        }
        prevComX = cx;
        if (t >= 3.0) {
            ro.comYMinAfterSnag = std::min(ro.comYMinAfterSnag, cy);
            ro.maxComXAfterSnag = std::max(ro.maxComXAfterSnag, cx);
        }
        if (sink) {
            sink->addCsvRow(std::to_string(f + 1) + "," + fmt(t, 3) + "," + fmt(cx) + "," + fmt(cy) + "," +
                            fmt(sp) + "," + fmt(cloth.maxEdgeStretch() * 100.0) + "," +
                            fmt(barId >= 0 ? ro.minBarClear : 0.0, 5) + "," +
                            fmt(hornIds.empty() ? 0.0 : ro.minHornClear, 5));
        }
        snapshot(f + 1, t);
    }

    ro.minClear = std::min(ro.minBarClear, ro.minHornClear);
    const bool snagged = gp.horns && ro.finite && ro.comYFinal > 0.4 && ro.speedFinal < 1.0 &&
                         ro.comXFinal > g.hornX - 0.8 && ro.comXFinal < g.hornX + 0.8;
    const bool escaped = !gp.horns && ro.finite && ro.comYFinal < -2.0;
    passed = ro.finite && ro.maxStretch < 0.15 && ro.minClear > -0.01 && (gp.horns ? snagged : escaped) &&
             (!gp.bar || ro.crossedBar);

    Json m = Json::makeObject();
    m.set("min_clearance_m", Json::makeNumber(ro.minClear > 1e8 ? 0.0 : ro.minClear));
    m.set("min_bar_clearance_m", Json::makeNumber(barId >= 0 ? ro.minBarClear : 0.0));
    m.set("min_horn_clearance_m", Json::makeNumber(hornIds.empty() ? 0.0 : ro.minHornClear));
    m.set("max_stretch_pct", Json::makeNumber(ro.maxStretch * 100.0));
    m.set("crossed_bar_above", Json::makeBool(ro.crossedBar));
    m.set("bar_cross_clearance_m", Json::makeNumber(ro.barCrossClearance > 1e8 ? 0.0 : ro.barCrossClearance));
    m.set("final_com_x", Json::makeNumber(ro.comXFinal));
    m.set("final_com_y", Json::makeNumber(ro.comYFinal));
    m.set("final_mean_speed", Json::makeNumber(ro.speedFinal));
    m.set("snagged", Json::makeBool(snagged));
    m.set("escaped", Json::makeBool(ro.comYFinal < -2.0));
    m.set("stable", Json::makeBool(ro.finite));
    m.set("score", Json::makeNumber(passed ? 1.0 : 0.0));
    return m;
}

} // namespace mphys_gym
