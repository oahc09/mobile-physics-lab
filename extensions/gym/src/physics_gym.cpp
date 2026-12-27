#include "mphys_ext/gym/physics_gym.hpp"

#include "mphys/aerodynamics.hpp"
#include "mphys/cloth3d.hpp"
#include "mphys/fracture.hpp"
#include "mphys/grass_field.hpp"
#include "mphys/solvers.hpp"
#include "mphys/vehicle_suspension.hpp"
#include "mphys/fluid.hpp"
#include "mphys/flip3d.hpp"
#include "mphys/mpm.hpp"
#include "mphys/softbody.hpp"
#include "mphys/cosserat.hpp"
#include "mphys/timestep_budget.hpp"
#include "mphys/theme_rigid2d.hpp"
#include "mphys/rigid3d.hpp"
#include "mphys_ext/gym/soft_raster.hpp"
#include "gym_capture_bridge.hpp"
#include "gym_cloth_scarf.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>

namespace mphys_gym {

namespace {


// ======================= capture / rendering / CSV =======================
struct Prim {
    int kind = 0; // 0 line, 1 filled circle, 2 filled polygon, 3 circle outline
    std::vector<std::pair<double, double>> pts;
    RGB color{255, 255, 255};
    double radius = 2.0; // pixels for circles
};

struct Snap {
    int frame = 0;
    std::vector<Prim> prims;
    std::vector<std::string> lines;
};

struct CaptureCtx {
    bool render = false;
    bool csv = false;
    std::vector<int> frames;      // requested sample frames (empty = auto 6)
    std::vector<int> selected;    // resolved
    int totalFrames = 0;
    std::vector<Snap> snaps;
    std::vector<std::string> csvRows;
    std::string csvHeader;
    bool csvDirIsFile = false;
    double xmin = 0, xmax = 1, ymin = 0, ymax = 1;
    std::string scene;
    std::string paramText;
};

thread_local CaptureCtx* gCap = nullptr;
struct MemTrajectory { std::string header; std::vector<std::string> rows; };
thread_local MemTrajectory* gMemTraj = nullptr;


bool capWantSnap(int frame) {
    if (!gCap || !gCap->render) return false;
    return std::find(gCap->selected.begin(), gCap->selected.end(), frame) != gCap->selected.end();
}

void capBounds(double xmin, double xmax, double ymin, double ymax) {
    if (!gCap) return;
    gCap->xmin = xmin; gCap->xmax = xmax; gCap->ymin = ymin; gCap->ymax = ymax;
}

void capCsvHeader(const std::string& h) { if (gCap && gCap->csv) gCap->csvHeader = h; }
void capCsvRow(const std::string& row) { if (gCap && gCap->csv) gCap->csvRows.push_back(row); }

std::string fmtNum(double v, int prec = 4) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, std::isfinite(v) ? v : 0.0);
    return buf;
}

Prim primLine(double x0, double y0, double x1, double y1, RGB c) {
    Prim p; p.kind = 0; p.pts = {{x0, y0}, {x1, y1}}; p.color = c; return p;
}
Prim primCircle(double x, double y, double rpx, RGB c, bool outline = false) {
    Prim p; p.kind = outline ? 3 : 1; p.pts = {{x, y}}; p.radius = rpx; p.color = c; return p;
}
Prim primPoly(std::vector<std::pair<double, double>> pts, RGB c) {
    Prim p; p.kind = 2; p.pts = std::move(pts); p.color = c; return p;
}

// Oriented box corners (2D), angle th.
std::vector<std::pair<double, double>> boxCorners2D(double cx, double cy, double hx, double hy, double th) {
    const double c = std::cos(th), s = std::sin(th);
    std::vector<std::pair<double, double>> out;
    const double lx[4] = {-hx, hx, hx, -hx};
    const double ly[4] = {-hy, -hy, hy, hy};
    for (int i = 0; i < 4; ++i) out.push_back({cx + c * lx[i] - s * ly[i], cy + s * lx[i] + c * ly[i]});
    return out;
}

void capPushSnap(Snap sn) { if (gCap) gCap->snaps.push_back(std::move(sn)); }

struct GymSinkImpl final : GymCaptureSink {
    bool wantsSnapshot(int frame) const override { return capWantSnap(frame); }
    void setBounds(double xmin, double xmax, double ymin, double ymax) override { capBounds(xmin, xmax, ymin, ymax); }
    void setCsvHeader(const std::string& header) override { capCsvHeader(header); }
    void addCsvRow(const std::string& row) override { capCsvRow(row); }
    void addSnapshot(GymDrawSnap snap) override {
        Snap sn;
        sn.frame = snap.frame;
        sn.lines = std::move(snap.lines);
        for (auto& p : snap.prims) {
            Prim q;
            q.kind = p.kind;
            q.pts = std::move(p.pts);
            q.color = p.color;
            q.radius = p.radius;
            sn.prims.push_back(std::move(q));
        }
        capPushSnap(std::move(sn));
    }
};

// Simple orthographic projection for 3D views (fixed camera).
struct View3D {
    double yaw = 0.6, pitch = 0.35;
    std::pair<double, double> project(double x, double y, double z) const {
        const double cy = std::cos(yaw), sy = std::sin(yaw);
        const double cp = std::cos(pitch), sp = std::sin(pitch);
        const double xr = cy * x + sy * z;
        const double zr = -sy * x + cy * z;
        const double yr = cp * y - sp * zr;
        return {xr, yr};
    }
};

void makeDir(const std::string& dir) {
    std::string cur;
    for (size_t i = 0; i <= dir.size(); ++i) {
        if (i == dir.size() || dir[i] == '/') {
            if (!cur.empty() && cur != "/") ::mkdir(cur.c_str(), 0755);
        }
        if (i < dir.size()) cur.push_back(dir[i]);
    }
}

std::string safeName(const std::string& s) {
    std::string o;
    for (char c : s) o.push_back((std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') ? c : '_');
    return o;
}

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
double roundTo(double v, double scale) {
    if (!std::isfinite(v)) return 0.0;
    return std::round(v * scale) / scale;
}
double clamp01(double v) { return std::max(0.0, std::min(1.0, v)); }

// ---------------- parameter access ----------------
struct Params {
    const Json* obj = nullptr;
    const SceneSpec* spec = nullptr;

    void validate() const {
        if (!obj) return;
        if (!obj->isObject()) throw std::runtime_error("'params' must be a JSON object");
        for (const auto& kv : obj->members()) {
            bool known = false;
            for (const auto& p : spec->params) if (p.name == kv.first) { known = true; break; }
            if (!known) throw std::runtime_error("unknown parameter '" + kv.first + "' for scene '" + spec->id + "'");
        }
    }
    double num(const std::string& name, double def, double lo, double hi) const {
        if (!obj) return def;
        const Json* v = obj->find(name);
        if (!v) return def;
        if (!v->isNumber()) throw std::runtime_error("parameter '" + name + "' must be a number");
        double d = v->asNumber();
        if (!std::isfinite(d) || d < lo || d > hi) {
            throw std::runtime_error("parameter '" + name + "' out of range [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
        }
        return d;
    }
    int integer(const std::string& name, int def, int lo, int hi) const {
        double d = num(name, def, lo, hi);
        if (std::floor(d) != d) throw std::runtime_error("parameter '" + name + "' must be an integer");
        return static_cast<int>(d);
    }
    std::string str(const std::string& name, const std::string& def, const std::vector<std::string>& choices) const {
        if (!obj) return def;
        const Json* v = obj->find(name);
        if (!v) return def;
        if (!v->isString()) throw std::runtime_error("parameter '" + name + "' must be a string");
        if (std::find(choices.begin(), choices.end(), v->asString()) == choices.end()) {
            throw std::runtime_error("parameter '" + name + "' has unsupported value '" + v->asString() + "'");
        }
        return v->asString();
    }
};

int frameCount(double durationS, double dt) {
    int n = static_cast<int>(std::lround(durationS / dt));
    return std::max(1, std::min(n, 20000));
}

Json resolvedParams(const Params& p) {
    Json out = Json::makeObject();
    for (const auto& ps : p.spec->params) {
        const Json* v = p.obj ? p.obj->find(ps.name) : nullptr;
        if (v) { out.set(ps.name, *v); continue; }
        if (ps.type == "string") out.set(ps.name, Json::makeString(ps.defaultVal));
        else out.set(ps.name, Json::makeNumber(std::strtod(ps.defaultVal.c_str(), nullptr)));
    }
    return out;
}

// ============================ scenes ============================

Json runGlider(const Params& p, bool& passed) {
    const double trim = p.num("pitch_trim_deg", 0.8, -20.0, 20.0);
    const double windX = p.num("wind_x", -1.5, -40.0, 40.0);
    const double thermal = p.num("thermal_updraft", 4.2, -10.0, 20.0);
    const double v0 = p.num("initial_speed", 12.5, 1.0, 60.0);
    const double dur = p.num("duration_s", 1.5, 0.05, 60.0);
    const double dt = p.num("dt", 1.0 / 60.0, 1.0 / 1000.0, 0.1);

    mphys::GliderAeroConfig cfg;
    cfg.pitchTrimDeg = trim;
    cfg.windVel = {windX, 0.0, 0.0};
    cfg.thermalCenter = {9.5, 0.0, 0.0};
    cfg.thermalRadius = 5.5;
    cfg.thermalStrength = thermal;
    mphys::GliderAeroSim g(cfg);
    g.reset({0.0, 6.0, 0.0}, {v0, 0.0, 0.0});

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    double sumLD = 0.0; int nLD = 0;
    double maxAlt = g.position().y;
    double maxPitch = std::abs(g.pitchAngleRad());
    bool finite = true;
    capBounds(-2.0, 26.0, -1.0, 22.0);
    capCsvHeader("frame,time_s,x_m,y_m,z_m,speed,pitch_rad,lift_to_drag");
    { const int f = -1; /* frame 0 = initial state */
    const auto& pos = g.position();
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-2.0, 0.0, 26.0, 0.0, {120, 130, 150}));
                const auto& tr = g.trail();
                for (size_t i = 1; i < tr.size(); ++i) sn.prims.push_back(primLine(tr[i - 1].x, tr[i - 1].y, tr[i].x, tr[i].y, {90, 120, 170}));
                const double pa = g.pitchAngleRad();
                const double hx = std::cos(pa) * 1.2, hy = std::sin(pa) * 1.2;
                sn.prims.push_back(primLine(pos.x - hx, pos.y - hy, pos.x + hx, pos.y + hy, {250, 210, 90}));
                sn.prims.push_back(primLine(pos.x - hy * 0.35, pos.y + hx * 0.35, pos.x + hy * 0.35, pos.y - hx * 0.35, {250, 210, 90}));
                sn.lines.push_back("Y=" + fmtNum(pos.y, 2) + " L/D=" + fmtNum(g.glideRatio(), 2));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        g.step(dt);
        const auto& pos = g.position();
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(pos.x) + "," + fmtNum(pos.y) + "," + fmtNum(pos.z) + "," + fmtNum(g.velocity().len()) + "," + fmtNum(g.pitchAngleRad(), 5) + "," + fmtNum(g.glideRatio(), 3));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-2.0, 0.0, 26.0, 0.0, {120, 130, 150}));
                const auto& tr = g.trail();
                for (size_t i = 1; i < tr.size(); ++i) sn.prims.push_back(primLine(tr[i - 1].x, tr[i - 1].y, tr[i].x, tr[i].y, {90, 120, 170}));
                const double pa = g.pitchAngleRad();
                const double hx = std::cos(pa) * 1.2, hy = std::sin(pa) * 1.2;
                sn.prims.push_back(primLine(pos.x - hx, pos.y - hy, pos.x + hx, pos.y + hy, {250, 210, 90}));
                sn.prims.push_back(primLine(pos.x - hy * 0.35, pos.y + hx * 0.35, pos.x + hy * 0.35, pos.y - hx * 0.35, {250, 210, 90}));
                sn.lines.push_back("Y=" + fmtNum(pos.y, 2) + " L/D=" + fmtNum(g.glideRatio(), 2));
                capPushSnap(sn);
            }
        }
        if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z) ||
            !std::isfinite(g.pitchAngleRad()) || !std::isfinite(g.velocity().len())) { finite = false; break; }
        maxAlt = std::max(maxAlt, pos.y);
        maxPitch = std::max(maxPitch, std::abs(g.pitchAngleRad()));
        if (f >= frames / 6) { sumLD += g.glideRatio(); ++nLD; }
    }
    const double wall = msSince(t0);
    const double avgLD = nLD ? sumLD / nLD : 0.0;
    const auto& pos = g.position();
    const double dist = std::sqrt(pos.x * pos.x + pos.z * pos.z);
    const bool stable = finite && maxPitch < 0.8;
    passed = stable && avgLD > 4.0;
    const double score = clamp01(avgLD / 12.0) * (stable ? 1.0 : 0.25);

    Json m = Json::makeObject();
    m.set("avg_lift_to_drag", Json::makeNumber(roundTo(avgLD, 1e4)));
    m.set("final_altitude_m", Json::makeNumber(roundTo(pos.y, 1e4)));
    m.set("max_altitude_m", Json::makeNumber(roundTo(maxAlt, 1e4)));
    m.set("distance_m", Json::makeNumber(roundTo(dist, 1e4)));
    m.set("max_pitch_rad", Json::makeNumber(roundTo(maxPitch, 1e5)));
    m.set("stable", Json::makeBool(stable));
    m.set("frames", Json::makeNumber(frames));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runGrass(const Params& p, bool& passed) {
    const double k = p.num("stiffness", 26.0, 1.0, 400.0);
    const double c = p.num("damping", 5.2, 0.0, 80.0);
    const double wind = p.num("wind_strength", 0.0, 0.0, 40.0);
    const double radius = p.num("collider_radius", 0.90, 0.2, 2.5);
    const double dur = p.num("duration_s", 0.5, 0.05, 20.0);
    const double dt = p.num("dt", 1.0 / 60.0, 1.0 / 1000.0, 0.1);

    mphys::GrassFieldConfig cfg;
    cfg.stiffness = k;
    cfg.damping = c;
    cfg.windStrength = wind;
    mphys::GrassFieldSim grass(cfg);

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    capBounds(-3.0, 3.0, -0.3, 3.3);
    capCsvHeader("frame,time_s,collider_x_m,max_bend_rad,spring_energy");
    double peakEnergy = 0.0;
    bool finite = true;
    { const int f = -1; /* frame 0 = initial state */
    const double cx = -1.5;
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-3.0, 0.0, 3.0, 0.0, {120, 130, 150}));
                for (int iz = 0; iz < grass.nz(); ++iz)
                    for (int ix = 0; ix < grass.nx(); ++ix) {
                        const mphys::Vec3 b0 = grass.bladeBasePos(ix, iz), b1 = grass.bladeTipPos(ix, iz);
                        const double bend = std::clamp(grass.bladeBendMag(ix, iz) / std::max(1e-6, cfg.maxBendRad), 0.0, 1.0);
                        RGB c{static_cast<uint8_t>(60 + 180 * bend), static_cast<uint8_t>(190 - 60 * bend), 80};
                        sn.prims.push_back(primLine(b0.x, b0.y, b1.x, b1.y, c));
                    }
                sn.prims.push_back(primCircle(cx, radius, 22.0, {230, 90, 90}, true));
                sn.lines.push_back("MAX_BEND=" + fmtNum(grass.maxBend(), 3));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        const double cx = -1.5 + 1.5 * (frames > 1 ? static_cast<double>(f) / (frames - 1) : 1.0);
        grass.step(dt, {{cx, 0.0, 3.0, 0.0, radius, 68.0}});
        peakEnergy = std::max(peakEnergy, grass.totalSpringEnergy());
        if (!std::isfinite(grass.maxBend())) { finite = false; break; }
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(cx) + "," + fmtNum(grass.maxBend(), 5) + "," + fmtNum(grass.totalSpringEnergy(), 5));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-3.0, 0.0, 3.0, 0.0, {120, 130, 150}));
                for (int iz = 0; iz < grass.nz(); ++iz)
                    for (int ix = 0; ix < grass.nx(); ++ix) {
                        const mphys::Vec3 b0 = grass.bladeBasePos(ix, iz), b1 = grass.bladeTipPos(ix, iz);
                        const double bend = std::clamp(grass.bladeBendMag(ix, iz) / std::max(1e-6, cfg.maxBendRad), 0.0, 1.0);
                        RGB c{static_cast<uint8_t>(60 + 180 * bend), static_cast<uint8_t>(190 - 60 * bend), 80};
                        sn.prims.push_back(primLine(b0.x, b0.y, b1.x, b1.y, c));
                    }
                sn.prims.push_back(primCircle(cx, radius, 22.0, {230, 90, 90}, true));
                sn.lines.push_back("MAX_BEND=" + fmtNum(grass.maxBend(), 3));
                capPushSnap(sn);
            }
        }
    }
    const double wakeIn = grass.meanBendInDisk(0.0, 0.0, radius * 0.95);
    const double outside = grass.meanBendOutsideDisk(0.0, 0.0, radius * 2.0);
    const double maxBend = grass.maxBend();

    // Collider removed: spring-damper recovery
    const int recFrames = frameCount(2.0, dt);
    for (int f = 0; f < recFrames && finite; ++f) {
        grass.step(dt, {});
        if (!std::isfinite(grass.maxBend())) finite = false;
    }
    const double recovery = grass.maxBend();
    const double wall = msSince(t0);

    passed = finite && wakeIn > 0.25 && wakeIn > 10.0 * std::max(outside, 1e-4) &&
             recovery < 0.15 && maxBend <= cfg.maxBendRad + 1e-6;
    const double contrast = wakeIn / std::max(outside, 1e-3);
    const double score = clamp01(contrast / 50.0) * clamp01(1.0 - recovery / 0.3) * (finite ? 1.0 : 0.0);

    Json m = Json::makeObject();
    m.set("wake_mean_bend_rad", Json::makeNumber(roundTo(wakeIn, 1e5)));
    m.set("outside_mean_bend_rad", Json::makeNumber(roundTo(outside, 1e5)));
    m.set("max_bend_rad", Json::makeNumber(roundTo(maxBend, 1e5)));
    m.set("recovery_bend_rad", Json::makeNumber(roundTo(recovery, 1e5)));
    m.set("peak_energy", Json::makeNumber(roundTo(peakEnergy, 1e4)));
    m.set("finite", Json::makeBool(finite));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runVehicle(const Params& p, bool& passed) {
    const int substeps = p.integer("substeps", 8, 1, 64);
    const double springK = p.num("spring_k", 48000.0, 1000.0, 5.0e6);
    const double damperC = p.num("damper_c", 4000.0, 0.0, 5.0e5);
    const double arbK = p.num("anti_roll_k", 22000.0, 0.0, 5.0e5);
    const double speed = p.num("cruise_speed", 8.0, 0.0, 40.0);
    const double dur = p.num("duration_s", 2.5, 0.05, 30.0);
    const double dt = 1.0 / 60.0;

    mphys::VehicleConfig cfg;
    cfg.substeps = substeps;
    cfg.springStiffness = springK;
    cfg.bumpDamping = damperC;
    cfg.reboundDamping = damperC;
    cfg.antiRollStiffness = arbK;
    cfg.enableAntiRoll = arbK > 0.0;
    cfg.targetSpeed = speed;
    cfg.roadProfile = mphys::RoadProfile::SpeedBumps;
    mphys::VehicleSuspensionSim v(cfg);
    v.reset({0.0, 1.075, 0.0}, {speed, 0.0, 0.0});

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    capBounds(-4.0, 4.0, -0.6, 2.6); // expanded after the rollout to cover the whole path (fixed camera)
    capCsvHeader("frame,time_s,x_m,chassis_y_m,vy,roll_rad");
    double maxY = v.position().y;
    double peakRoll = 0.0;
    bool finite = true;
    { const int f = -1; /* frame 0 = initial state */
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                const double x0 = v.position().x;
                sn.prims.push_back(primLine(x0 - 4.0, 0.0, x0 + 4.0, 0.0, {120, 130, 150}));
                const auto& R = v.orientation();
                const double ch[4][2] = {{-1.3, -0.25}, {1.3, -0.25}, {1.3, 0.35}, {-1.3, 0.35}};
                std::vector<std::pair<double, double>> poly;
                for (auto& c : ch) {
                    const mphys::Vec3 w = v.position() + R.rotate({c[0], c[1], 0.0});
                    poly.push_back({w.x, w.y});
                }
                sn.prims.push_back(primPoly(poly, {90, 150, 230}));
                for (const auto& wh : v.wheels()) {
                    sn.prims.push_back(primCircle(wh.wheelCenterWorld.x, wh.wheelCenterWorld.y, 12.0, {40, 44, 54}));
                    sn.prims.push_back(primLine(wh.mountWorld.x, wh.mountWorld.y, wh.wheelCenterWorld.x, wh.wheelCenterWorld.y, {220, 220, 120}));
                }
                sn.lines.push_back("Y=" + fmtNum(v.position().y, 3) + " ROLL=" + fmtNum(v.rollAngleRad(), 3));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        v.step(dt);
        if (!v.isFinite()) { finite = false; break; }
        maxY = std::max(maxY, v.position().y);
        peakRoll = std::max(peakRoll, std::abs(v.rollAngleRad()));
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(v.position().x) + "," + fmtNum(v.position().y) + "," + fmtNum(v.velocity().y, 5) + "," + fmtNum(v.rollAngleRad(), 5));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                const double x0 = v.position().x;
                sn.prims.push_back(primLine(x0 - 4.0, 0.0, x0 + 4.0, 0.0, {120, 130, 150}));
                const auto& R = v.orientation();
                const double ch[4][2] = {{-1.3, -0.25}, {1.3, -0.25}, {1.3, 0.35}, {-1.3, 0.35}};
                std::vector<std::pair<double, double>> poly;
                for (auto& c : ch) {
                    const mphys::Vec3 w = v.position() + R.rotate({c[0], c[1], 0.0});
                    poly.push_back({w.x, w.y});
                }
                sn.prims.push_back(primPoly(poly, {90, 150, 230}));
                for (const auto& wh : v.wheels()) {
                    sn.prims.push_back(primCircle(wh.wheelCenterWorld.x, wh.wheelCenterWorld.y, 12.0, {40, 44, 54}));
                    sn.prims.push_back(primLine(wh.mountWorld.x, wh.mountWorld.y, wh.wheelCenterWorld.x, wh.wheelCenterWorld.y, {220, 220, 120}));
                }
                sn.lines.push_back("Y=" + fmtNum(v.position().y, 3) + " ROLL=" + fmtNum(v.rollAngleRad(), 3));
                capPushSnap(sn);
            }
        }
    }
    capBounds(std::min(-4.0, v.position().x - 4.0), std::max(4.0, v.position().x + 4.0), -0.6, 2.6);
    const double wall = msSince(t0);
    const double pen = v.maxChassisPenetration();
    const bool stable = finite && pen < 0.05 && maxY < 2.5;
    passed = stable;
    const double score = stable ? clamp01(1.0 - std::max(0.0, maxY - 1.2) / 1.3) : 0.0;

    Json m = Json::makeObject();
    m.set("max_chassis_y_m", Json::makeNumber(roundTo(maxY, 1e4)));
    m.set("max_penetration_m", Json::makeNumber(roundTo(pen, 1e6)));
    m.set("max_vertical_accel", Json::makeNumber(roundTo(v.maxAbsVerticalAccel(), 1e3)));
    m.set("peak_roll_rad", Json::makeNumber(roundTo(peakRoll, 1e5)));
    m.set("final_distance_m", Json::makeNumber(roundTo(v.position().x, 1e4)));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runFracture(const Params& p, bool& passed) {
    const double rootTh = p.num("root_break_impulse", 18.0, 0.0, 1.0e4);
    const double subTh = p.num("sub_break_impulse", 32.0, 0.0, 1.0e4);
    const double impact = p.num("impact_speed", 28.0, 0.0, 200.0);
    const int budget = p.integer("max_active_debris", 16, 1, 256);
    const double dur = p.num("duration_s", 5.0, 0.05, 30.0);
    const double dt = 1.0 / 60.0;

    mphys::NestedFractureConfig cfg;
    cfg.rootBreakImpulse = rootTh;
    cfg.subBreakImpulse = subTh;
    cfg.debrisBudget = budget;
    mphys::NestedFractureWorld w(cfg);
    w.launchProjectile({-2.2, 1.25, 0.0}, {impact, 0.2, 0.0}, 0.30, 8.0);

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    capBounds(-3.5, 3.5, -0.3, 4.0);
    capCsvHeader("frame,time_s,active_bodies,leaf_shards,projectile_x_m,projectile_y_m");
    { const int f = -1; /* frame 0 = initial state */
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-3.5, 0.0, 3.5, 0.0, {120, 130, 150}));
                View3D view; view.yaw = 0.5; view.pitch = 0.25;
                for (const auto& bd : w.bodies()) {
                    if (!bd.active) continue;
                    for (size_t si = 0; si < bd.shardIndices.size(); ++si) {
                        const int sid = bd.shardIndices[si];
                        if (sid < 0 || sid >= static_cast<int>(w.shards().size())) continue;
                        const auto& sh = w.shards()[static_cast<size_t>(sid)];
                        const mphys::Vec3 off = si < bd.shardLocalOffsets.size() ? bd.shardLocalOffsets[si] : mphys::Vec3{0, 0, 0};
                        for (const auto& tri : sh.triangles) {
                            std::pair<double, double> q[3];
                            const mphys::Vec3 vs[3] = {tri.v0, tri.v1, tri.v2};
                            for (int k = 0; k < 3; ++k) {
                                const mphys::Vec3 wp = bd.pos + bd.rot.rotate(off + vs[k]);
                                q[k] = view.project(wp.x, wp.y, wp.z);
                            }
                            RGB c = bd.level == 2 ? RGB{240, 170, 90} : (bd.level == 1 ? RGB{200, 130, 200} : RGB{150, 160, 220});
                            for (int k = 0; k < 3; ++k) sn.prims.push_back(primLine(q[k].first, q[k].second, q[(k + 1) % 3].first, q[(k + 1) % 3].second, c));
                        }
                    }
                }
                if (w.projectile().active) {
                    auto q = view.project(w.projectile().pos.x, w.projectile().pos.y, w.projectile().pos.z);
                    sn.prims.push_back(primCircle(q.first, q.second, 8.0, {240, 240, 240}));
                }
                sn.lines.push_back("ACTIVE=" + std::to_string(w.activeBodyCount()) + " LEAVES=" + std::to_string(w.activeLeafCount()));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        w.step(dt);
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + std::to_string(w.activeBodyCount()) + "," + std::to_string(w.activeLeafCount()) + "," + fmtNum(w.projectile().pos.x) + "," + fmtNum(w.projectile().pos.y));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-3.5, 0.0, 3.5, 0.0, {120, 130, 150}));
                View3D view; view.yaw = 0.5; view.pitch = 0.25;
                for (const auto& bd : w.bodies()) {
                    if (!bd.active) continue;
                    for (size_t si = 0; si < bd.shardIndices.size(); ++si) {
                        const int sid = bd.shardIndices[si];
                        if (sid < 0 || sid >= static_cast<int>(w.shards().size())) continue;
                        const auto& sh = w.shards()[static_cast<size_t>(sid)];
                        const mphys::Vec3 off = si < bd.shardLocalOffsets.size() ? bd.shardLocalOffsets[si] : mphys::Vec3{0, 0, 0};
                        for (const auto& tri : sh.triangles) {
                            std::pair<double, double> q[3];
                            const mphys::Vec3 vs[3] = {tri.v0, tri.v1, tri.v2};
                            for (int k = 0; k < 3; ++k) {
                                const mphys::Vec3 wp = bd.pos + bd.rot.rotate(off + vs[k]);
                                q[k] = view.project(wp.x, wp.y, wp.z);
                            }
                            RGB c = bd.level == 2 ? RGB{240, 170, 90} : (bd.level == 1 ? RGB{200, 130, 200} : RGB{150, 160, 220});
                            for (int k = 0; k < 3; ++k) sn.prims.push_back(primLine(q[k].first, q[k].second, q[(k + 1) % 3].first, q[(k + 1) % 3].second, c));
                        }
                    }
                }
                if (w.projectile().active) {
                    auto q = view.project(w.projectile().pos.x, w.projectile().pos.y, w.projectile().pos.z);
                    sn.prims.push_back(primCircle(q.first, q.second, 8.0, {240, 240, 240}));
                }
                sn.lines.push_back("ACTIVE=" + std::to_string(w.activeBodyCount()) + " LEAVES=" + std::to_string(w.activeLeafCount()));
                capPushSnap(sn);
            }
        }
    }
    const double wall = msSince(t0);

    const double expectedVol = 8.0 * cfg.boxHalfExtents.x * cfg.boxHalfExtents.y * cfg.boxHalfExtents.z;
    const double volErr = std::abs(w.totalShardVolume() - expectedVol) / expectedVol * 100.0;
    const int active = w.activeBodyCount();
    const bool finite = w.isFinite();
    const double pen = w.maxGroundPenetration();
    passed = finite && volErr < 1.0 && pen < 1e-3 && active <= budget;
    const double score = passed ? clamp01(1.0 - volErr / 1.0) : 0.0;

    Json m = Json::makeObject();
    m.set("total_shards", Json::makeNumber(static_cast<double>(w.shards().size())));
    m.set("active_bodies", Json::makeNumber(active));
    m.set("leaf_shards", Json::makeNumber(w.activeLeafCount()));
    m.set("sleeping_bodies", Json::makeNumber(w.sleepingBodyCount()));
    m.set("volume_error_pct", Json::makeNumber(roundTo(volErr, 1e5)));
    m.set("max_penetration_m", Json::makeNumber(roundTo(pen, 1e6)));
    m.set("finite", Json::makeBool(finite));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runCloth(const Params& p, bool& passed) {
    const int substeps = p.integer("substeps", 4, 1, 16);
    const double compliance = p.num("compliance", 0.0, 0.0, 0.1);
    const double damping = p.num("damping", 0.994, 0.5, 1.0);
    const double wind = p.num("wind_strength", 2.5, 0.0, 40.0);
    const double dur = p.num("duration_s", 3.0, 0.05, 30.0);
    const float dt = 1.0f / 60.0f;
    const bool capsuleOn = p.integer("enable_capsule", 1, 0, 1) == 1;

    mphys::Cloth3DConfig cfg;
    cfg.substeps = substeps;
    cfg.distCompliance = static_cast<float>(compliance);
    cfg.damping = static_cast<float>(damping);
    cfg.windX = static_cast<float>(wind);
    cfg.windZ = static_cast<float>(wind * 0.32);
    cfg.enableCapsule = capsuleOn;
    mphys::Capsule3Df cap{-0.55f, 0.78f, 0.08f, 0.55f, 1.05f, 0.28f, 0.22f};
    mphys::Cloth3DSim cloth(cfg, cap);

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    auto clearanceNow = [&]() {
        double mc = 1e9;
        const auto& ps = cloth.particles();
        const double abx = cap.bx - cap.ax, aby = cap.by - cap.ay, abz = cap.bz - cap.az;
        const double abLenSq = abx * abx + aby * aby + abz * abz;
        for (int i = 0; i < ps.count; ++i) {
            const size_t k = static_cast<size_t>(i);
            if (ps.invM[k] <= 0.0f) continue;
            double apx = ps.px[k] - cap.ax, apy = ps.py[k] - cap.ay, apz = ps.pz[k] - cap.az;
            double t = (abLenSq > 1e-12) ? std::clamp((apx * abx + apy * aby + apz * abz) / abLenSq, 0.0, 1.0) : 0.0;
            double dx = ps.px[k] - (cap.ax + abx * t), dy = ps.py[k] - (cap.ay + aby * t), dz = ps.pz[k] - (cap.az + abz * t);
            mc = std::min(mc, std::sqrt(dx * dx + dy * dy + dz * dz) - cap.radius);
        }
        return mc;
    };
    double maxStretch = 0.0;
    double globalMinClear = clearanceNow();
    int worstFrame = 0;
    bool finite = true;
    capBounds(-1.2, 1.2, -1.6, 1.9);
    capCsvHeader("frame,time_s,max_stretch_pct,capsule_clearance_m");
    { const int f = -1; /* frame 0 = initial state */
    const auto& ps = cloth.particles(); const double cl = globalMinClear;
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                View3D view;
                // capsule axis
                auto a0 = view.project(cap.ax, cap.ay, cap.az), a1 = view.project(cap.bx, cap.by, cap.bz);
                sn.prims.push_back(primLine(a0.first, a0.second, a1.first, a1.second, {200, 160, 90}));
                sn.prims.push_back(primCircle(a0.first, a0.second, 14, {200, 160, 90}, true));
                sn.prims.push_back(primCircle(a1.first, a1.second, 14, {200, 160, 90}, true));
                for (int i = 0; i < ps.count; ++i) {
                    const size_t k = static_cast<size_t>(i);
                    auto q = view.project(ps.px[k], ps.py[k], ps.pz[k]);
                    sn.prims.push_back(primCircle(q.first, q.second, 2.0, {120, 200, 255}));
                }
                sn.lines.push_back("CLEAR=" + fmtNum(cl, 4) + " STRETCH=" + fmtNum(cloth.maxEdgeStretch() * 100.0, 2) + "%");
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        cloth.step(dt);
        maxStretch = std::max(maxStretch, cloth.maxEdgeStretch());
        const double cl = clearanceNow();
        if (cl < globalMinClear) { globalMinClear = cl; worstFrame = f + 1; }
        const auto& ps = cloth.particles();
        for (int i = 0; i < ps.count; ++i) {
            if (!std::isfinite(ps.px[static_cast<size_t>(i)]) || !std::isfinite(ps.py[static_cast<size_t>(i)]) ||
                !std::isfinite(ps.pz[static_cast<size_t>(i)])) { finite = false; break; }
        }
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(cloth.maxEdgeStretch() * 100.0) + "," + fmtNum(cl, 5));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                View3D view;
                // capsule axis
                auto a0 = view.project(cap.ax, cap.ay, cap.az), a1 = view.project(cap.bx, cap.by, cap.bz);
                sn.prims.push_back(primLine(a0.first, a0.second, a1.first, a1.second, {200, 160, 90}));
                sn.prims.push_back(primCircle(a0.first, a0.second, 14, {200, 160, 90}, true));
                sn.prims.push_back(primCircle(a1.first, a1.second, 14, {200, 160, 90}, true));
                for (int i = 0; i < ps.count; ++i) {
                    const size_t k = static_cast<size_t>(i);
                    auto q = view.project(ps.px[k], ps.py[k], ps.pz[k]);
                    sn.prims.push_back(primCircle(q.first, q.second, 2.0, {120, 200, 255}));
                }
                sn.lines.push_back("CLEAR=" + fmtNum(cl, 4) + " STRETCH=" + fmtNum(cloth.maxEdgeStretch() * 100.0, 2) + "%");
                capPushSnap(sn);
            }
        }
        if (!finite) break;
    }
    const double wall = msSince(t0);

    // Minimum clearance of any dynamic particle to the capsule surface (negative = penetration)
    double minClear = 1e9;
    double energy = 0.0;
    {
        const auto& ps = cloth.particles();
        const double abx = cap.bx - cap.ax, aby = cap.by - cap.ay, abz = cap.bz - cap.az;
        const double abLenSq = abx * abx + aby * aby + abz * abz;
        for (int i = 0; i < ps.count; ++i) {
            const size_t k = static_cast<size_t>(i);
            if (ps.invM[k] <= 0.0f) continue;
            double apx = ps.px[k] - cap.ax, apy = ps.py[k] - cap.ay, apz = ps.pz[k] - cap.az;
            double t = (abLenSq > 1e-12) ? std::clamp((apx * abx + apy * aby + apz * abz) / abLenSq, 0.0, 1.0) : 0.0;
            double dx = ps.px[k] - (cap.ax + abx * t), dy = ps.py[k] - (cap.ay + aby * t), dz = ps.pz[k] - (cap.az + abz * t);
            minClear = std::min(minClear, std::sqrt(dx * dx + dy * dy + dz * dz) - cap.radius);
            const double m = 1.0 / ps.invM[k];
            energy += 0.5 * m * (ps.vx[k] * ps.vx[k] + ps.vy[k] * ps.vy[k] + ps.vz[k] * ps.vz[k]);
        }
    }
    const double stretchPct = maxStretch * 100.0;
    const bool stable = finite && std::isfinite(energy);
    passed = stable && stretchPct < 15.0 && globalMinClear > -0.02;
    const double score = stable ? clamp01(1.0 - stretchPct / 15.0) : 0.0;

    Json m = Json::makeObject();
    m.set("max_stretch_pct", Json::makeNumber(roundTo(stretchPct, 1e4)));
    m.set("min_capsule_clearance_m", Json::makeNumber(roundTo(globalMinClear, 1e5)));
    m.set("final_capsule_clearance_m", Json::makeNumber(roundTo(minClear, 1e5)));
    m.set("worst_clearance_frame", Json::makeNumber(worstFrame));
    m.set("final_energy", Json::makeNumber(roundTo(energy, 1e6)));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runStack(const Params& p, bool& passed) {
    const std::string solver = p.str("solver", "avbd", {"pgs", "tgs", "xpbd", "avbd"});
    const double ratio = p.num("mass_ratio", 100.0, 1.0, 10000.0);
    const int iters = p.integer("iterations", 2, 1, 64);
    const int substeps = p.integer("substeps", 4, 1, 64);
    const double dur = p.num("duration_s", 3.0, 0.05, 30.0);
    const double dt = 1.0 / 60.0;

    std::unique_ptr<mphys::ISolver> s;
    if (solver == "pgs") s = std::make_unique<mphys::PGSSolver>(iters);
    else if (solver == "tgs") s = std::make_unique<mphys::TGSSolver>(substeps, iters, 30.0, 10.0, false);
    else if (solver == "xpbd") s = std::make_unique<mphys::XPBDSolver>(substeps, iters);
    else s = std::make_unique<mphys::AVBDSolver>(substeps, iters, 1e5, 0.99, 0.99, false);

    auto bodies = mphys::makeStackScene(false);
    bodies.push_back(mphys::RigidBody2D::makeBox(1.0, 1.0, ratio, 0.0, 11.0, 0.0));
    std::vector<mphys::RevoluteJoint2D> joints;
    std::vector<std::pair<int, int>> ignore;
    const double idealTop = bodies.back().y;

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    double maxPen = 0.0;
    bool finite = true;
    std::vector<double> topVy;
    capBounds(-2.0, 2.0, -0.8, 12.6);
    capCsvHeader("frame,time_s,frame_penetration_m,top_y_m,top_vy,top_x_m");
    { const int f = -1; /* frame 0 = initial state */
    const double framePen = 0.0;
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-2.0, 0.5, 2.0, 0.5, {120, 130, 150}));
                for (size_t i = 1; i < bodies.size(); ++i) {
                    const auto& b = bodies[i];
                    sn.prims.push_back(primPoly(boxCorners2D(b.x, b.y, b.hx, b.hy, b.th), i + 1 == bodies.size() ? RGB{235, 120, 70} : RGB{80, 150, 225}));
                }
                sn.lines.push_back("PEN=" + fmtNum(framePen, 4) + " TOP_Y=" + fmtNum(bodies.back().y, 3));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        s->step(bodies, joints, ignore, dt);
        // Max vertical overlap between vertically stacked neighbours (boxes are unit squares, axis aligned approx)
        double framePen = 0.0;
        for (size_t i = 1; i < bodies.size(); ++i) {
            const auto& b = bodies[i];
            if (!std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.th)) { finite = false; break; }
            const double supportTop = (i == 1) ? (bodies[0].y + bodies[0].hy) : (bodies[i - 1].y + bodies[i - 1].hy);
            const double pen = supportTop - (b.y - b.hy);
            if (pen > framePen) framePen = pen;
        }
        if (framePen > maxPen) maxPen = framePen;
        topVy.push_back(bodies.back().vy);
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(framePen, 5) + "," + fmtNum(bodies.back().y) + "," + fmtNum(bodies.back().vy, 5) + "," + fmtNum(bodies.back().x));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-2.0, 0.5, 2.0, 0.5, {120, 130, 150}));
                for (size_t i = 1; i < bodies.size(); ++i) {
                    const auto& b = bodies[i];
                    sn.prims.push_back(primPoly(boxCorners2D(b.x, b.y, b.hx, b.hy, b.th), i + 1 == bodies.size() ? RGB{235, 120, 70} : RGB{80, 150, 225}));
                }
                sn.lines.push_back("PEN=" + fmtNum(framePen, 4) + " TOP_Y=" + fmtNum(bodies.back().y, 3));
                capPushSnap(sn);
            }
        }
        if (!finite) break;
    }
    const double wall = msSince(t0);
    // Tail (last 30% of frames) jitter statistics on the top box vertical velocity
    double tailVar = 0.0; int signFlips = 0;
    {
        const size_t n = topVy.size();
        const size_t start = n - std::max<size_t>(2, n * 3 / 10);
        double mean = 0.0; size_t cnt = 0;
        for (size_t i = start; i < n; ++i) { mean += topVy[i]; ++cnt; }
        mean /= static_cast<double>(std::max<size_t>(1, cnt));
        for (size_t i = start; i < n; ++i) tailVar += (topVy[i] - mean) * (topVy[i] - mean);
        tailVar /= static_cast<double>(std::max<size_t>(1, cnt));
        int prevSign = 0;
        for (size_t i = start; i < n; ++i) {
            const int sg = (topVy[i] > 1e-4) ? 1 : ((topVy[i] < -1e-4) ? -1 : 0);
            if (sg != 0) { if (prevSign != 0 && sg != prevSign) ++signFlips; prevSign = sg; }
        }
    }

    double drift = 0.0, ke = 0.0, maxTilt = 0.0;
    for (size_t i = 1; i < bodies.size(); ++i) {
        const auto& b = bodies[i];
        drift = std::max(drift, std::abs(b.x));
        ke += 0.5 * b.m * (b.vx * b.vx + b.vy * b.vy) + 0.5 * b.I * b.w * b.w;
        maxTilt = std::max(maxTilt, std::abs(std::atan2(std::sin(b.th), std::cos(b.th))));
    }
    const double topDrop = idealTop - bodies.back().y;
    const bool stable = finite && drift < 0.5 && maxTilt < 20.0 * mphys::kPi / 180.0 && topDrop < 1.0;
    // Fail on obvious penetration / sink: > 12 cm worst-frame overlap or > 0.8 m top drop
    passed = stable && finite && maxPen < 0.12 && topDrop < 0.8;
    const double score = stable ? clamp01(1.0 - maxPen / 0.1) * clamp01(1.0 - std::max(0.0, topDrop) / 1.0) : 0.0;

    Json m = Json::makeObject();
    m.set("solver_name", Json::makeString(s->name()));
    m.set("max_penetration_m", Json::makeNumber(roundTo(maxPen, 1e6)));
    m.set("max_frame_penetration_m", Json::makeNumber(roundTo(maxPen, 1e6)));
    m.set("tail_vel_variance", Json::makeNumber(roundTo(tailVar, 1e6)));
    m.set("tail_sign_flips", Json::makeNumber(signFlips));
    m.set("drift_m", Json::makeNumber(roundTo(drift, 1e5)));
    m.set("kinetic_energy", Json::makeNumber(roundTo(ke, 1e5)));
    m.set("top_drop_m", Json::makeNumber(roundTo(topDrop, 1e5)));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}


// ============================ new P0.3 scenes ============================

struct TailStats { double variance = 0.0; int signFlips = 0; };

TailStats tailStats(const std::vector<double>& v) {
    TailStats t;
    const size_t n = v.size();
    if (n < 2) return t;
    const size_t start = n - std::max<size_t>(2, n * 3 / 10);
    double mean = 0.0; size_t cnt = 0;
    for (size_t i = start; i < n; ++i) { mean += v[i]; ++cnt; }
    mean /= static_cast<double>(cnt);
    for (size_t i = start; i < n; ++i) t.variance += (v[i] - mean) * (v[i] - mean);
    t.variance /= static_cast<double>(cnt);
    int prev = 0;
    for (size_t i = start; i < n; ++i) {
        const int sg = (v[i] > 1e-4) ? 1 : ((v[i] < -1e-4) ? -1 : 0);
        if (sg != 0) { if (prev != 0 && sg != prev) ++t.signFlips; prev = sg; }
    }
    return t;
}

Json runFluidSph(const Params& p, bool& passed) {
    const std::string solver = p.str("solver", "pbf", {"pbf", "wcsph", "dfsph"});
    const double dur = p.num("duration_s", 3.0, 0.05, 30.0);
    const double dt = p.num("dt", 1.0 / 120.0, 1.0 / 2000.0, 0.02);
    mphys::Fluid2DConfig cfg;
    if (solver == "wcsph") cfg.solver = mphys::FluidSolverType::WCSPH;
    else if (solver == "dfsph") cfg.solver = mphys::FluidSolverType::DFSPH;
    else cfg.solver = mphys::FluidSolverType::PBF;
    mphys::Fluid2DSim sim(cfg, 14, 14);

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    double maxErr = 0.0, sumErr = 0.0, maxSpeed = 0.0, peakKe = 0.0;
    bool finite = true, inside = true;
    capBounds(-0.1, cfg.domainWidth + 0.1, -0.1, cfg.domainHeight + 0.1);
    capCsvHeader("frame,time_s,avg_density_error,max_speed,kinetic_energy");
    { const int f = -1; /* frame 0 = initial state */
    const double err = sim.avgPositiveDensityError();
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(0, 0, cfg.domainWidth, 0, {120, 130, 150}));
                sn.prims.push_back(primLine(0, 0, 0, cfg.domainHeight, {120, 130, 150}));
                sn.prims.push_back(primLine(cfg.domainWidth, 0, cfg.domainWidth, cfg.domainHeight, {120, 130, 150}));
                for (const auto& q : sim.particles()) sn.prims.push_back(primCircle(q.pos.x, q.pos.y, 3.0, {70, 170, 240}));
                sn.lines.push_back("DENS_ERR=" + fmtNum(err, 4));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        sim.step(dt);
        if (sim.hasNaN()) { finite = false; break; }
        inside = inside && sim.allInsideDomain();
        const double err = sim.avgPositiveDensityError();
        maxErr = std::max(maxErr, err);
        sumErr += err;
        maxSpeed = std::max(maxSpeed, sim.maxSpeed());
        double ke = 0.0;
        for (const auto& q : sim.particles()) ke += 0.5 * cfg.particleMass * (q.vel.x * q.vel.x + q.vel.y * q.vel.y);
        peakKe = std::max(peakKe, ke);
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(err, 5) + "," + fmtNum(sim.maxSpeed()) + "," + fmtNum(ke));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(0, 0, cfg.domainWidth, 0, {120, 130, 150}));
                sn.prims.push_back(primLine(0, 0, 0, cfg.domainHeight, {120, 130, 150}));
                sn.prims.push_back(primLine(cfg.domainWidth, 0, cfg.domainWidth, cfg.domainHeight, {120, 130, 150}));
                for (const auto& q : sim.particles()) sn.prims.push_back(primCircle(q.pos.x, q.pos.y, 3.0, {70, 170, 240}));
                sn.lines.push_back("DENS_ERR=" + fmtNum(err, 4));
                capPushSnap(sn);
            }
        }
    }
    const double wall = msSince(t0);
    double finalErr = sim.avgPositiveDensityError();
    double ke = 0.0;
    for (const auto& q : sim.particles()) ke += 0.5 * cfg.particleMass * (q.vel.x * q.vel.x + q.vel.y * q.vel.y);
    const double avgErr = sumErr / std::max(1, frames);
    const bool stable = finite && inside;
    passed = stable && finalErr < 0.15;
    const double score = stable ? clamp01(1.0 - finalErr / 0.15) : 0.0;

    Json m = Json::makeObject();
    m.set("solver_name", Json::makeString(solver));
    m.set("particle_count", Json::makeNumber(static_cast<double>(sim.particles().size())));
    m.set("final_density_error", Json::makeNumber(roundTo(finalErr, 1e5)));
    m.set("avg_density_error", Json::makeNumber(roundTo(avgErr, 1e5)));
    m.set("max_density_error", Json::makeNumber(roundTo(maxErr, 1e5)));
    m.set("max_speed", Json::makeNumber(roundTo(maxSpeed, 1e4)));
    m.set("kinetic_energy", Json::makeNumber(roundTo(ke, 1e4)));
    m.set("peak_kinetic_energy", Json::makeNumber(roundTo(peakKe, 1e4)));
    m.set("inside_domain", Json::makeBool(inside));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runFlip3d(const Params& p, bool& passed) {
    const double flipRatio = p.num("flip_ratio", 0.92, 0.0, 1.0);
    const double amp = p.num("wave_amplitude", 0.32, 0.0, 1.0);
    const double dur = p.num("duration_s", 1.0, 0.05, 20.0);
    const double dt = 1.0 / 60.0;
    mphys::Flip3DConfig cfg;
    cfg.nx = 20; cfg.ny = 12; cfg.nz = 10; cfg.dx = 0.15;
    cfg.flipRatio = flipRatio;
    cfg.waveAmplitude = amp;
    cfg.pressureIters = 28;
    mphys::FlipFluid3D sim(cfg);
    sim.triggerWavePulse(2.8);

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    double worstPost = 0.0, sumDecay = 0.0, maxSpeed = 0.0;
    int nDecay = 0;
    bool finite = true, inside = true;
    View3D view; view.yaw = 0.42; view.pitch = 0.30;
    capBounds(-0.4, 3.6, -0.3, 2.2);
    capCsvHeader("frame,time_s,pre_proj_div,post_proj_div,max_speed,particles");
    { const int f = -1; /* frame 0 = initial state */
    const double post = 0.0;
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                const double lx = sim.domainX(), ly = sim.domainY(), lz = sim.domainZ();
                double corners[8][3] = {{0,0,0},{lx,0,0},{lx,ly,0},{0,ly,0},{0,0,lz},{lx,0,lz},{lx,ly,lz},{0,ly,lz}};
                const int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
                for (auto& e : edges) {
                    auto a = view.project(corners[e[0]][0], corners[e[0]][1], corners[e[0]][2]);
                    auto b = view.project(corners[e[1]][0], corners[e[1]][1], corners[e[1]][2]);
                    sn.prims.push_back(primLine(a.first, a.second, b.first, b.second, {110, 145, 185}));
                }
                for (const auto& q : sim.particles()) {
                    auto a = view.project(q.pos.x, q.pos.y, q.pos.z);
                    sn.prims.push_back(primCircle(a.first, a.second, 2.2, {60, 170, 235}));
                }
                for (const auto& d : sim.diffuseParticles()) {
                    auto a = view.project(d.pos.x, d.pos.y, d.pos.z);
                    sn.prims.push_back(primCircle(a.first, a.second, 1.6, {240, 248, 255}));
                }
                sn.lines.push_back("POST_DIV=" + fmtNum(post, 4));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        sim.step(dt);
        if (sim.hasNaN()) { finite = false; break; }
        inside = inside && sim.allInsideDomain();
        const double pre = sim.lastPreProjMaxDiv();
        const double post = sim.lastPostProjMaxDiv();
        worstPost = std::max(worstPost, post);
        if (pre > 1e-9) { sumDecay += 1.0 - post / pre; ++nDecay; }
        for (const auto& q : sim.particles()) maxSpeed = std::max(maxSpeed, q.vel.len());
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(pre, 5) + "," + fmtNum(post, 5) + "," + fmtNum(maxSpeed) + "," + std::to_string(sim.particles().size()));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                const double lx = sim.domainX(), ly = sim.domainY(), lz = sim.domainZ();
                double corners[8][3] = {{0,0,0},{lx,0,0},{lx,ly,0},{0,ly,0},{0,0,lz},{lx,0,lz},{lx,ly,lz},{0,ly,lz}};
                const int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
                for (auto& e : edges) {
                    auto a = view.project(corners[e[0]][0], corners[e[0]][1], corners[e[0]][2]);
                    auto b = view.project(corners[e[1]][0], corners[e[1]][1], corners[e[1]][2]);
                    sn.prims.push_back(primLine(a.first, a.second, b.first, b.second, {110, 145, 185}));
                }
                for (const auto& q : sim.particles()) {
                    auto a = view.project(q.pos.x, q.pos.y, q.pos.z);
                    sn.prims.push_back(primCircle(a.first, a.second, 2.2, {60, 170, 235}));
                }
                for (const auto& d : sim.diffuseParticles()) {
                    auto a = view.project(d.pos.x, d.pos.y, d.pos.z);
                    sn.prims.push_back(primCircle(a.first, a.second, 1.6, {240, 248, 255}));
                }
                sn.lines.push_back("POST_DIV=" + fmtNum(post, 4));
                capPushSnap(sn);
            }
        }
    }
    const double wall = msSince(t0);
    const double decay = nDecay ? sumDecay / nDecay : 0.0;
    const bool stable = finite && inside;
    passed = stable && decay > 0.8;
    const double score = stable ? clamp01(decay) : 0.0;

    Json m = Json::makeObject();
    m.set("divergence_decay_ratio", Json::makeNumber(roundTo(decay, 1e4)));
    m.set("final_pre_proj_div", Json::makeNumber(roundTo(sim.lastPreProjMaxDiv(), 1e5)));
    m.set("final_post_proj_div", Json::makeNumber(roundTo(sim.lastPostProjMaxDiv(), 1e5)));
    m.set("worst_post_proj_div", Json::makeNumber(roundTo(worstPost, 1e5)));
    m.set("particle_count", Json::makeNumber(static_cast<double>(sim.particles().size())));
    m.set("diffuse_particle_count", Json::makeNumber(static_cast<double>(sim.diffuseParticles().size())));
    m.set("max_speed", Json::makeNumber(roundTo(maxSpeed, 1e4)));
    m.set("inside_domain", Json::makeBool(inside));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runMpm2d(const Params& p, bool& passed) {
    const double young = p.num("youngs_modulus", 600.0, 10.0, 1.0e5);
    const double dur = p.num("duration_s", 1.5, 0.05, 20.0);
    const double dt = p.num("dt", 2.0e-4, 1.0e-5, 1.0e-3);
    mphys::MPMConfig2D cfg;
    cfg.youngsModulus = young;
    mphys::MLSMPM2DSim sim(cfg);
    sim.addElasticBlock({0.30, 0.50}, {0.25, 0.25}, 16, 16, {0.0, 0.0});

    const double mass0 = sim.totalParticleMass();
    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    double maxJ = 0.0, maxSpeed = 0.0, peakKe = 0.0;
    bool finite = true;
    capBounds(-0.02, 1.02, -0.02, 1.02);
    capCsvHeader("frame,time_s,com_y,max_speed,max_abs_det_f_minus_1,kinetic_energy");
    { const int f = -1; /* frame 0 = initial state */
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(0.02, 0.02, 0.98, 0.02, {120, 130, 150}));
                sn.prims.push_back(primLine(0.02, 0.02, 0.02, 0.98, {120, 130, 150}));
                sn.prims.push_back(primLine(0.98, 0.02, 0.98, 0.98, {120, 130, 150}));
                sn.prims.push_back(primLine(0.02, 0.98, 0.98, 0.98, {120, 130, 150}));
                for (const auto& q : sim.particles()) {
                    const double J = q.F[0][0] * q.F[1][1] - q.F[0][1] * q.F[1][0];
                    const double d = std::clamp(std::abs(J - 1.0) * 3.0, 0.0, 1.0);
                    RGB c{static_cast<uint8_t>(80 + 170 * d), static_cast<uint8_t>(210 - 90 * d), 120};
                    sn.prims.push_back(primCircle(q.pos.x, q.pos.y, 2.4, c));
                }
                sn.lines.push_back("COM_Y=" + fmtNum(sim.centerOfMassY(), 3) + " MAXDEF=" + fmtNum(maxJ, 3));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        sim.step(dt);
        if (sim.hasNaN()) { finite = false; break; }
        double ke = 0.0, ms = 0.0;
        for (const auto& q : sim.particles()) {
            const double J = q.F[0][0] * q.F[1][1] - q.F[0][1] * q.F[1][0];
            maxJ = std::max(maxJ, std::abs(J - 1.0));
            const double sp = std::sqrt(q.vel.x * q.vel.x + q.vel.y * q.vel.y);
            ms = std::max(ms, sp);
            ke += 0.5 * q.mass * sp * sp;
        }
        maxSpeed = std::max(maxSpeed, ms);
        peakKe = std::max(peakKe, ke);
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt, 5) + "," + fmtNum(sim.centerOfMassY(), 5) + "," + fmtNum(ms) + "," + fmtNum(maxJ, 5) + "," + fmtNum(ke, 6));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(0.02, 0.02, 0.98, 0.02, {120, 130, 150}));
                sn.prims.push_back(primLine(0.02, 0.02, 0.02, 0.98, {120, 130, 150}));
                sn.prims.push_back(primLine(0.98, 0.02, 0.98, 0.98, {120, 130, 150}));
                sn.prims.push_back(primLine(0.02, 0.98, 0.98, 0.98, {120, 130, 150}));
                for (const auto& q : sim.particles()) {
                    const double J = q.F[0][0] * q.F[1][1] - q.F[0][1] * q.F[1][0];
                    const double d = std::clamp(std::abs(J - 1.0) * 3.0, 0.0, 1.0);
                    RGB c{static_cast<uint8_t>(80 + 170 * d), static_cast<uint8_t>(210 - 90 * d), 120};
                    sn.prims.push_back(primCircle(q.pos.x, q.pos.y, 2.4, c));
                }
                sn.lines.push_back("COM_Y=" + fmtNum(sim.centerOfMassY(), 3) + " MAXDEF=" + fmtNum(maxJ, 3));
                capPushSnap(sn);
            }
        }
    }
    const double wall = msSince(t0);
    const double mass1 = sim.totalParticleMass();
    const double gridMass = sim.lastGridMass();
    const double massErrPct = std::abs(mass1 - mass0) / std::max(1e-12, mass0) * 100.0;
    const double gridErrPct = std::abs(gridMass - mass0) / std::max(1e-12, mass0) * 100.0;
    const bool stable = finite;
    passed = stable && massErrPct < 0.1 && maxJ < 1.5;
    const double score = stable ? clamp01(1.0 - maxJ / 1.5) : 0.0;

    Json m = Json::makeObject();
    m.set("particle_count", Json::makeNumber(static_cast<double>(sim.particles().size())));
    m.set("mass_error_pct", Json::makeNumber(roundTo(massErrPct, 1e5)));
    m.set("grid_mass_error_pct", Json::makeNumber(roundTo(gridErrPct, 1e4)));
    m.set("max_deformation", Json::makeNumber(roundTo(maxJ, 1e4)));
    m.set("max_speed", Json::makeNumber(roundTo(maxSpeed, 1e4)));
    m.set("peak_kinetic_energy", Json::makeNumber(roundTo(peakKe, 1e6)));
    m.set("final_com_y", Json::makeNumber(roundTo(sim.centerOfMassY(), 1e4)));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runSoftbodyTet(const Params& p, bool& passed) {
    const std::string solver = p.str("solver", "vbd", {"xpbd", "vbd"});
    const int substeps = p.integer("substeps", 4, 1, 32);
    const int iters = p.integer("iterations", 6, 1, 64);
    const double dur = p.num("duration_s", 2.0, 0.05, 20.0);
    const double dt = 1.0 / 60.0;
    auto mesh = mphys::makeTetCubeMesh(3, 3, 3, 0.6, {0.0, 1.2, 0.0}, 8.0);
    std::unique_ptr<mphys::XPBDTetSoftBody> xpbd;
    std::unique_ptr<mphys::VBDTetSoftBody> vbd;
    if (solver == "xpbd") xpbd = std::make_unique<mphys::XPBDTetSoftBody>(mesh);
    else vbd = std::make_unique<mphys::VBDTetSoftBody>(mesh);
    auto positions = [&]() -> const std::vector<mphys::Vec3>& { return xpbd ? xpbd->positions() : vbd->positions(); };
    auto minDet = [&]() { return xpbd ? xpbd->minTetDetF() : vbd->minTetDetF(); };
    auto volRatio = [&]() { return xpbd ? xpbd->totalVolumeRatio() : vbd->totalVolumeRatio(); };
    auto comY = [&]() { return xpbd ? xpbd->centerOfMassY() : vbd->centerOfMassY(); };
    const auto& surf = mesh.surfaceTriangles;

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    double minDetAll = 1e9, maxVolErr = 0.0;
    bool finite = true;
    View3D view;
    capBounds(-1.0, 1.0, -0.15, 2.0);
    capCsvHeader("frame,time_s,com_y,min_det_f,volume_ratio");
    { const int f = -1; /* frame 0 = initial state */
    const double md = minDet(); const double vr = volRatio();
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-1.0, 0.0, 1.0, 0.0, {120, 130, 150}));
                const auto& pos = positions();
                for (size_t t = 0; t + 2 < surf.size(); t += 3) {
                    std::pair<double, double> poly[3];
                    for (int k = 0; k < 3; ++k) {
                        const auto& q = pos[static_cast<size_t>(surf[t + static_cast<size_t>(k)])];
                        poly[k] = view.project(q.x, q.y, q.z);
                    }
                    for (int k = 0; k < 3; ++k) {
                        sn.prims.push_back(primLine(poly[k].first, poly[k].second, poly[(k + 1) % 3].first, poly[(k + 1) % 3].second, {120, 220, 170}));
                    }
                }
                sn.lines.push_back("MIN_DET_F=" + fmtNum(md, 3) + " VOL_RATIO=" + fmtNum(vr, 3));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        if (xpbd) xpbd->step(dt, substeps, iters);
        else vbd->step(dt, substeps, iters);
        for (const auto& q : positions()) {
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) { finite = false; break; }
        }
        const double md = minDet();
        const double vr = volRatio();
        if (std::isfinite(md)) minDetAll = std::min(minDetAll, md);
        maxVolErr = std::max(maxVolErr, std::abs(vr - 1.0));
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(comY()) + "," + fmtNum(md, 5) + "," + fmtNum(vr, 5));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                sn.prims.push_back(primLine(-1.0, 0.0, 1.0, 0.0, {120, 130, 150}));
                const auto& pos = positions();
                for (size_t t = 0; t + 2 < surf.size(); t += 3) {
                    std::pair<double, double> poly[3];
                    for (int k = 0; k < 3; ++k) {
                        const auto& q = pos[static_cast<size_t>(surf[t + static_cast<size_t>(k)])];
                        poly[k] = view.project(q.x, q.y, q.z);
                    }
                    for (int k = 0; k < 3; ++k) {
                        sn.prims.push_back(primLine(poly[k].first, poly[k].second, poly[(k + 1) % 3].first, poly[(k + 1) % 3].second, {120, 220, 170}));
                    }
                }
                sn.lines.push_back("MIN_DET_F=" + fmtNum(md, 3) + " VOL_RATIO=" + fmtNum(vr, 3));
                capPushSnap(sn);
            }
        }
        if (!finite) break;
    }
    const double wall = msSince(t0);
    const double volErrPct = std::abs(volRatio() - 1.0) * 100.0;
    const bool stable = finite && minDetAll > 0.0;
    passed = stable && maxVolErr < 0.35;
    const double score = stable ? clamp01(1.0 - maxVolErr / 0.35) : 0.0;

    Json m = Json::makeObject();
    m.set("solver_name", Json::makeString(solver));
    m.set("min_det_f", Json::makeNumber(roundTo(minDetAll, 1e5)));
    m.set("final_volume_ratio", Json::makeNumber(roundTo(volRatio(), 1e5)));
    m.set("volume_error_pct", Json::makeNumber(roundTo(volErrPct, 1e4)));
    m.set("max_volume_error_pct", Json::makeNumber(roundTo(maxVolErr * 100.0, 1e4)));
    m.set("final_com_y", Json::makeNumber(roundTo(comY(), 1e4)));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runCosserat(const Params& p, bool& passed) {
    const int segments = p.integer("segments", 12, 2, 64);
    const double bendC = p.num("bend_compliance", 1e-3, 0.0, 1.0);
    const double twist = p.num("tip_twist_rad", 0.0, -6.3, 6.3);
    const double dur = p.num("duration_s", 3.0, 0.05, 20.0);
    const double dt = 1.0 / 60.0;
    mphys::CosseratConfig cfg;
    cfg.numSegments = segments;
    cfg.bendCompliance = bendC;
    mphys::CosseratRodSim rod(cfg);
    if (std::abs(twist) > 1e-9) rod.setTipTwistPin(true, twist);

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    double maxStretch = 0.0, maxBend = 0.0;
    bool finite = true;
    capBounds(-0.3, 2.1, -0.2, 2.4);
    capCsvHeader("frame,time_s,tip_x,tip_y,tip_droop,max_stretch_pct");
    { const int f = -1; /* frame 0 = initial state */
    const auto& pos = rod.positions();
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                for (size_t i = 1; i < pos.size(); ++i) {
                    sn.prims.push_back(primLine(pos[i - 1].x, pos[i - 1].y, pos[i].x, pos[i].y, {240, 190, 80}));
                    sn.prims.push_back(primCircle(pos[i].x, pos[i].y, 2.5, {255, 230, 160}));
                }
                sn.prims.push_back(primCircle(pos.front().x, pos.front().y, 4.0, {230, 80, 80}));
                sn.lines.push_back("TIP_DROOP=" + fmtNum(rod.tipDroopY(), 3));
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        rod.step(dt, 4, 8);
        const auto& pos = rod.positions();
        double stretch = 0.0, bend = 0.0;
        for (size_t i = 1; i < pos.size(); ++i) {
            const double len = (pos[i] - pos[i - 1]).len();
            stretch = std::max(stretch, std::abs(len - cfg.segmentLength) / cfg.segmentLength);
            if (!std::isfinite(pos[i].x) || !std::isfinite(pos[i].y) || !std::isfinite(pos[i].z)) finite = false;
        }
        for (size_t i = 1; i + 1 < pos.size(); ++i) {
            mphys::Vec3 a = (pos[i] - pos[i - 1]).normalized();
            mphys::Vec3 b = (pos[i + 1] - pos[i]).normalized();
            bend += std::acos(std::clamp(a.dot(b), -1.0, 1.0));
        }
        maxStretch = std::max(maxStretch, stretch);
        maxBend = std::max(maxBend, bend);
        const auto& tip = pos.back();
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(tip.x) + "," + fmtNum(tip.y) + "," + fmtNum(rod.tipDroopY()) + "," + fmtNum(stretch * 100.0));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                for (size_t i = 1; i < pos.size(); ++i) {
                    sn.prims.push_back(primLine(pos[i - 1].x, pos[i - 1].y, pos[i].x, pos[i].y, {240, 190, 80}));
                    sn.prims.push_back(primCircle(pos[i].x, pos[i].y, 2.5, {255, 230, 160}));
                }
                sn.prims.push_back(primCircle(pos.front().x, pos.front().y, 4.0, {230, 80, 80}));
                sn.lines.push_back("TIP_DROOP=" + fmtNum(rod.tipDroopY(), 3));
                capPushSnap(sn);
            }
        }
        if (!finite) break;
    }
    const double wall = msSince(t0);
    const auto& pos = rod.positions();
    const auto& qs = rod.orientations();
    const auto& tip = pos.back();
    const double quatErr = rod.maxQuatNormError();
    const bool stable = finite && std::isfinite(quatErr);
    passed = stable && maxStretch < 0.05 && quatErr < 1e-3;
    const double score = stable ? clamp01(1.0 - maxStretch / 0.05) : 0.0;

    Json m = Json::makeObject();
    m.set("tip_x_m", Json::makeNumber(roundTo(tip.x, 1e4)));
    m.set("tip_y_m", Json::makeNumber(roundTo(tip.y, 1e4)));
    m.set("tip_z_m", Json::makeNumber(roundTo(tip.z, 1e4)));
    m.set("tip_droop_m", Json::makeNumber(roundTo(rod.tipDroopY(), 1e4)));
    m.set("tip_quat_w", Json::makeNumber(roundTo(qs.back().w, 1e4)));
    m.set("max_stretch_pct", Json::makeNumber(roundTo(maxStretch * 100.0, 1e4)));
    m.set("max_bend_angle_sum_rad", Json::makeNumber(roundTo(maxBend, 1e4)));
    m.set("max_quat_norm_error", Json::makeNumber(roundTo(quatErr, 1e8)));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json runStack3D(const Params& p, bool& passed) {
    const std::string solver = p.str("solver", "avbd", {"tgs", "xpbd", "avbd", "pgs"});
    const int layers = p.integer("layers", 5, 1, 20);
    const double ratio = p.num("mass_ratio", 50.0, 1.0, 10000.0);
    const int substeps = p.integer("substeps", 4, 1, 64);
    const int iters = p.integer("iterations", 2, 1, 64);
    const double dur = p.num("duration_s", 4.0, 0.05, 30.0);
    const double dt = 1.0 / 60.0;
    if (solver == "pgs") throw std::runtime_error("rigid_stack_3d: solver 'pgs' is not available in the 3D solver set (use tgs / xpbd / avbd)");

    mphys::Solver3DType type = mphys::Solver3DType::AVBD;
    if (solver == "tgs") type = mphys::Solver3DType::TGS;
    else if (solver == "xpbd") type = mphys::Solver3DType::XPBD;
    mphys::Solver3DStepper stepper(type, substeps, iters);
    auto bodies = mphys::makeStack3DScene(layers, ratio);
    const double idealTop = bodies.back().pos.y;

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    double maxPen = 0.0, maxTiltAll = 0.0;
    bool finite = true;
    std::vector<double> topVy;
    View3D view; view.yaw = 0.6; view.pitch = 0.32;
    capBounds(-2.2, 2.2, -1.2, static_cast<double>(layers) + 1.6);
    capCsvHeader("frame,time_s,frame_penetration_m,top_y_m,top_vy,max_tilt_deg,top_horiz_drift_m");
    { const int f = -1; /* frame 0 = initial state */
    const double pen = mphys::maxPenetration3D(bodies); const double tilt = 0.0;
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                auto g0 = view.project(-2.0, 0.0, 0.0), g1 = view.project(2.0, 0.0, 0.0);
                sn.prims.push_back(primLine(g0.first, g0.second, g1.first, g1.second, {120, 130, 150}));
                for (size_t i = 1; i < bodies.size(); ++i) {
                    const auto& b = bodies[i];
                    mphys::Vec3 lc[8];
                    int idx = 0;
                    for (int sx = -1; sx <= 1; sx += 2)
                        for (int sy = -1; sy <= 1; sy += 2)
                            for (int sz = -1; sz <= 1; sz += 2)
                                lc[idx++] = {sx * b.halfExtents.x, sy * b.halfExtents.y, sz * b.halfExtents.z};
                    std::pair<double, double> pc[8];
                    for (int k = 0; k < 8; ++k) {
                        mphys::Vec3 w = b.pos + b.rot.rotate(lc[k]);
                        pc[k] = view.project(w.x, w.y, w.z);
                    }
                    const int edges[12][2] = {{0,1},{2,3},{4,5},{6,7},{0,2},{1,3},{4,6},{5,7},{0,4},{1,5},{2,6},{3,7}};
                    RGB col = (i + 1 == bodies.size()) ? RGB{235, 120, 70} : RGB{80, 150, 225};
                    for (auto& e : edges) sn.prims.push_back(primLine(pc[e[0]].first, pc[e[0]].second, pc[e[1]].first, pc[e[1]].second, col));
                }
                sn.lines.push_back("PEN=" + fmtNum(pen, 4) + " TILT=" + fmtNum(tilt, 2) + "DEG");
                capPushSnap(sn);
            }
        }
}
    for (int f = 0; f < frames; ++f) {
        stepper.step(bodies, dt);
        const double pen = mphys::maxPenetration3D(bodies);
        maxPen = std::max(maxPen, pen);
        double tilt = 0.0, drift = 0.0;
        for (size_t i = 1; i < bodies.size(); ++i) {
            const auto& b = bodies[i];
            if (!std::isfinite(b.pos.x) || !std::isfinite(b.pos.y) || !std::isfinite(b.pos.z)) { finite = false; break; }
            tilt = std::max(tilt, b.rot.tiltDeg());
            drift = std::max(drift, std::hypot(b.pos.x, b.pos.z));
        }
        maxTiltAll = std::max(maxTiltAll, tilt);
        topVy.push_back(bodies.back().vel.y);
        capCsvRow(std::to_string(f + 1) + "," + fmtNum((f + 1) * dt) + "," + fmtNum(pen, 5) + "," + fmtNum(bodies.back().pos.y) + "," + fmtNum(bodies.back().vel.y, 5) + "," + fmtNum(tilt, 3) + "," + fmtNum(drift));
        {
            const int snapFrame = (f < 0) ? 0 : f + 1;
            if (capWantSnap(snapFrame)) {
                Snap sn; sn.frame = snapFrame;
                auto g0 = view.project(-2.0, 0.0, 0.0), g1 = view.project(2.0, 0.0, 0.0);
                sn.prims.push_back(primLine(g0.first, g0.second, g1.first, g1.second, {120, 130, 150}));
                for (size_t i = 1; i < bodies.size(); ++i) {
                    const auto& b = bodies[i];
                    mphys::Vec3 lc[8];
                    int idx = 0;
                    for (int sx = -1; sx <= 1; sx += 2)
                        for (int sy = -1; sy <= 1; sy += 2)
                            for (int sz = -1; sz <= 1; sz += 2)
                                lc[idx++] = {sx * b.halfExtents.x, sy * b.halfExtents.y, sz * b.halfExtents.z};
                    std::pair<double, double> pc[8];
                    for (int k = 0; k < 8; ++k) {
                        mphys::Vec3 w = b.pos + b.rot.rotate(lc[k]);
                        pc[k] = view.project(w.x, w.y, w.z);
                    }
                    const int edges[12][2] = {{0,1},{2,3},{4,5},{6,7},{0,2},{1,3},{4,6},{5,7},{0,4},{1,5},{2,6},{3,7}};
                    RGB col = (i + 1 == bodies.size()) ? RGB{235, 120, 70} : RGB{80, 150, 225};
                    for (auto& e : edges) sn.prims.push_back(primLine(pc[e[0]].first, pc[e[0]].second, pc[e[1]].first, pc[e[1]].second, col));
                }
                sn.lines.push_back("PEN=" + fmtNum(pen, 4) + " TILT=" + fmtNum(tilt, 2) + "DEG");
                capPushSnap(sn);
            }
        }
        if (!finite) break;
    }
    const double wall = msSince(t0);
    const TailStats ts = tailStats(topVy);

    double finalTilt = 0.0, finalDrift = 0.0;
    for (size_t i = 1; i < bodies.size(); ++i) {
        finalTilt = std::max(finalTilt, bodies[i].rot.tiltDeg());
        finalDrift = std::max(finalDrift, std::hypot(bodies[i].pos.x, bodies[i].pos.z));
    }
    const double topDrift = std::hypot(bodies.back().pos.x, bodies.back().pos.z);
    const double topDrop = idealTop - bodies.back().pos.y;
    const bool stable = finite && finalTilt < 20.0 && finalDrift < 0.6 && topDrop < 1.0;
    passed = stable && maxPen < 0.12;
    const double score = stable ? clamp01(1.0 - maxPen / 0.1) * clamp01(1.0 - std::max(0.0, topDrop) / 1.0) * clamp01(1.0 - finalTilt / 20.0) : 0.0;

    Json m = Json::makeObject();
    m.set("solver_name", Json::makeString(solver));
    m.set("max_penetration_m", Json::makeNumber(roundTo(maxPen, 1e6)));
    m.set("max_frame_penetration_m", Json::makeNumber(roundTo(maxPen, 1e6)));
    m.set("tail_vel_variance", Json::makeNumber(roundTo(ts.variance, 1e6)));
    m.set("tail_sign_flips", Json::makeNumber(ts.signFlips));
    m.set("top_drift_m", Json::makeNumber(roundTo(topDrift, 1e5)));
    m.set("max_drift_m", Json::makeNumber(roundTo(finalDrift, 1e5)));
    m.set("final_tilt_deg", Json::makeNumber(roundTo(finalTilt, 1e3)));
    m.set("max_tilt_deg", Json::makeNumber(roundTo(maxTiltAll, 1e3)));
    m.set("top_drop_m", Json::makeNumber(roundTo(topDrop, 1e5)));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

const SceneSpec* findSpec(const std::string& id) {
    for (const auto& s : sceneRegistry()) if (s.id == id) return &s;
    return nullptr;
}


} // namespace

// ---- capture bridge for scenes implemented in separate .cpp files (see gym_capture_bridge.hpp) ----
namespace gymcap {
using BridgePrim = CapPrim;
bool enabled() { return gCap != nullptr; }
bool wantSnap(int frame) { return capWantSnap(frame); }
void bounds(double xmin, double xmax, double ymin, double ymax) { capBounds(xmin, xmax, ymin, ymax); }
void csvHeader(const std::string& h) { capCsvHeader(h); }
void csvRow(const std::string& row) { capCsvRow(row); }
void pushSnap(int frame, std::vector<BridgePrim> prims, std::vector<std::string> lines) {
    Snap sn;
    sn.frame = frame;
    sn.lines = std::move(lines);
    for (auto& p : prims) {
        Prim q;
        q.kind = p.kind;
        q.pts = std::move(p.pts);
        q.color = p.color;
        q.radius = p.radius;
        sn.prims.push_back(std::move(q));
    }
    capPushSnap(std::move(sn));
}
BridgePrim line(double x0, double y0, double x1, double y1, RGB c) { return BridgePrim{0, {{x0, y0}, {x1, y1}}, c, 2.0}; }
BridgePrim circle(double x, double y, double rpx, RGB c, bool outline) { return BridgePrim{outline ? 3 : 1, {{x, y}}, c, rpx}; }
} // namespace gymcap

// Parameter access for scenes implemented in separate .cpp files.
double uiSpringGymNum(const void* params, const char* name, double def, double lo, double hi) {
    return static_cast<const Params*>(params)->num(name, def, lo, hi);
}
int uiSpringGymInt(const void* params, const char* name, int def, int lo, int hi) {
    return static_cast<const Params*>(params)->integer(name, def, lo, hi);
}
std::string uiSpringGymStr(const void* params, const char* name, const std::string& def, const std::vector<std::string>& choices) {
    return static_cast<const Params*>(params)->str(name, def, choices);
}
Json runUiSpringInterrupt(const void* p, bool& passed);


const std::vector<SceneSpec>& sceneRegistry() {
    static const std::vector<SceneSpec> reg = [] {
        std::vector<SceneSpec> r;
        {
            SceneSpec s;
            s.id = "glider_aero";
            s.description = "3D multi-panel aerodynamic glider (GliderAeroSim) with wind and thermal updraft";
            s.params = {
                {"pitch_trim_deg", "number", "0.8", "elevator pitch trim (deg)", {}},
                {"wind_x", "number", "-1.5", "horizontal wind along +X (m/s)", {}},
                {"thermal_updraft", "number", "4.2", "thermal updraft peak strength (m/s)", {}},
                {"initial_speed", "number", "12.5", "horizontal launch speed (m/s)", {}},
                {"duration_s", "number", "1.5", "simulated duration (s)", {}},
                {"dt", "number", "0.0166666667", "simulation time step (s)", {}},
            };
            s.metrics = {
                {"avg_lift_to_drag", "average lift/drag ratio after initial transient"},
                {"final_altitude_m", "altitude at end of rollout (m)"},
                {"max_altitude_m", "maximum altitude reached (m)"},
                {"distance_m", "horizontal distance from launch (m)"},
                {"max_pitch_rad", "maximum absolute pitch angle (rad)"},
                {"stable", "finite and pitch bounded"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "grass_field";
            s.description = "2D local force-field grass bending (GrassFieldSim): collider wake then spring recovery";
            s.params = {
                {"stiffness", "number", "26", "angular spring stiffness", {}},
                {"damping", "number", "5.2", "angular damping", {}},
                {"wind_strength", "number", "0", "travelling wind gust strength", {}},
                {"collider_radius", "number", "0.9", "moving collider radius (m)", {}},
                {"duration_s", "number", "0.5", "collider sweep duration (s)", {}},
                {"dt", "number", "0.0166666667", "simulation time step (s)", {}},
            };
            s.metrics = {
                {"wake_mean_bend_rad", "mean bend inside collider footprint at end of sweep"},
                {"outside_mean_bend_rad", "mean bend outside the wake"},
                {"max_bend_rad", "maximum blade bend at end of sweep"},
                {"recovery_bend_rad", "maximum bend after 2 s of recovery without collider"},
                {"peak_energy", "peak spring + kinetic energy"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "vehicle_suspension";
            s.description = "4-wheel raycast vehicle suspension (VehicleSuspensionSim) over speed bumps, sub-stepped";
            s.params = {
                {"substeps", "integer", "8", "substeps per 60 Hz frame (8 = 480 Hz)", {}},
                {"spring_k", "number", "48000", "suspension spring stiffness (N/m)", {}},
                {"damper_c", "number", "4000", "suspension damping (N s/m), bump = rebound", {}},
                {"anti_roll_k", "number", "22000", "anti-roll bar stiffness (N/m), 0 disables", {}},
                {"cruise_speed", "number", "8", "target cruise speed (m/s)", {}},
                {"duration_s", "number", "2.5", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"max_chassis_y_m", "maximum chassis height (m)"},
                {"max_penetration_m", "maximum chassis/ground penetration (m)"},
                {"max_vertical_accel", "maximum absolute vertical acceleration (m/s^2)"},
                {"peak_roll_rad", "peak absolute body roll (rad)"},
                {"final_distance_m", "final forward position (m)"},
                {"stable", "finite, no penetration, chassis height bounded"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "nested_fracture";
            s.description = "Offline pre-fracture + multi-level nested cluster rigid fracture (NestedFractureWorld)";
            s.params = {
                {"root_break_impulse", "number", "18", "impulse threshold to split root cluster", {}},
                {"sub_break_impulse", "number", "32", "impulse threshold to split sub-clusters", {}},
                {"impact_speed", "number", "28", "impactor launch speed (m/s)", {}},
                {"max_active_debris", "integer", "16", "debris budget (max active leaf shards)", {}},
                {"duration_s", "number", "5", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"total_shards", "number of pre-fractured shards"},
                {"active_bodies", "active bodies at end"},
                {"leaf_shards", "active leaf shards at end"},
                {"sleeping_bodies", "sleeping active bodies at end"},
                {"volume_error_pct", "shard volume conservation error (%)"},
                {"max_penetration_m", "maximum ground penetration (m)"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "cloth_3d";
            s.description = "3D XPBD cloth (Cloth3DSim) pinned top row, wind, LRA and capsule collision";
            s.params = {
                {"substeps", "integer", "4", "XPBD substeps per frame", {}},
                {"compliance", "number", "0", "distance constraint compliance", {}},
                {"damping", "number", "0.994", "velocity damping factor per step", {}},
                {"wind_strength", "number", "2.5", "wind along +X (m/s), Z wind = 0.32x", {}},
                {"enable_capsule", "integer", "1", "1 = capsule collision on, 0 = off (exposes penetration)", {}},
                {"duration_s", "number", "3", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"max_stretch_pct", "maximum edge stretch over rollout (%)"},
                {"min_capsule_clearance_m", "minimum particle clearance to capsule surface (m, negative = penetration)"},
                {"final_energy", "final kinetic energy"},
                {"stable", "all particles finite"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "rigid_stack_2d";
            s.description = "2D 10-box stack with heavy top box (mass_ratio:1), solver comparison PGS/TGS/XPBD/AVBD";
            s.params = {
                {"solver", "string", "avbd", "constraint solver", {"pgs", "tgs", "xpbd", "avbd"}},
                {"mass_ratio", "number", "100", "top box mass / unit box mass", {}},
                {"iterations", "integer", "2", "solver iterations", {}},
                {"substeps", "integer", "4", "solver substeps (TGS/XPBD/AVBD)", {}},
                {"duration_s", "number", "3", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"max_penetration_m", "maximum vertical overlap between stacked boxes (m)"},
                {"drift_m", "maximum horizontal drift of any box (m)"},
                {"kinetic_energy", "final kinetic energy"},
                {"top_drop_m", "drop of the top box from its ideal height (m)"},
                {"stable", "stack upright: drift, tilt and top drop bounded"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "fluid_sph";
            s.description = "2D SPH fluid dam break (Fluid2DSim): PBF / WCSPH / DFSPH";
            s.params = {
                {"solver", "string", "pbf", "SPH variant", {"pbf", "wcsph", "dfsph"}},
                {"duration_s", "number", "3", "simulated duration (s)", {}},
                {"dt", "number", "0.0083333333", "simulation time step (s)", {}},
            };
            s.metrics = {
                {"final_density_error", "average positive relative density error at end"},
                {"max_density_error", "maximum density error over rollout"},
                {"max_speed", "maximum particle speed (m/s)"},
                {"kinetic_energy", "final kinetic energy"},
                {"stable", "finite and inside domain"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "flip_3d";
            s.description = "3D MAC PIC/FLIP wave tank (FlipFluid3D)";
            s.params = {
                {"flip_ratio", "number", "0.92", "PIC/FLIP blend (0 = PIC, 1 = FLIP)", {}},
                {"wave_amplitude", "number", "0.32", "wave paddle amplitude (m)", {}},
                {"duration_s", "number", "1", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"divergence_decay_ratio", "mean fraction of divergence removed by pressure projection"},
                {"final_post_proj_div", "post-projection max divergence at end"},
                {"particle_count", "fluid particle count"},
                {"max_speed", "maximum particle speed (m/s)"},
                {"stable", "finite and inside domain"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "mpm_2d";
            s.description = "2D MLS-MPM elastic block drop (MLSMPM2DSim)";
            s.params = {
                {"youngs_modulus", "number", "600", "Young's modulus", {}},
                {"duration_s", "number", "1.5", "simulated duration (s)", {}},
                {"dt", "number", "0.0002", "MPM time step (s)", {}},
            };
            s.metrics = {
                {"mass_error_pct", "particle mass conservation error (%)"},
                {"grid_mass_error_pct", "grid mass vs particle mass error (%)"},
                {"max_deformation", "maximum |det(F) - 1|"},
                {"peak_kinetic_energy", "peak kinetic energy"},
                {"stable", "finite"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "softbody_tet";
            s.description = "3D tetrahedral soft body drop (XPBDTetSoftBody / VBDTetSoftBody)";
            s.params = {
                {"solver", "string", "vbd", "soft body solver", {"xpbd", "vbd"}},
                {"substeps", "integer", "4", "substeps per frame", {}},
                {"iterations", "integer", "6", "solver iterations", {}},
                {"duration_s", "number", "2", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"min_det_f", "minimum det(F) over rollout (inversion if <= 0)"},
                {"volume_error_pct", "final volume ratio error (%)"},
                {"max_volume_error_pct", "maximum volume ratio error over rollout (%)"},
                {"stable", "finite and no inversion"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "cosserat_rod";
            s.description = "XPBD Cosserat rod cantilever (CosseratRodSim)";
            s.params = {
                {"segments", "integer", "12", "number of rod segments", {}},
                {"bend_compliance", "number", "0.001", "bend/twist compliance", {}},
                {"tip_twist_rad", "number", "0", "tip twist pin angle (rad), 0 = free", {}},
                {"duration_s", "number", "3", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"tip_droop_m", "root height minus tip height (m)"},
                {"max_stretch_pct", "maximum segment stretch (%)"},
                {"max_bend_angle_sum_rad", "maximum sum of joint bend angles (rad)"},
                {"stable", "finite"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "rigid_stack_3d";
            s.description = "3D box stack with heavy top (TGS / XPBD / AVBD); supports --render contact sheets";
            s.params = {
                {"solver", "string", "avbd", "3D solver (pgs is not available in 3D)", {"tgs", "xpbd", "avbd"}},
                {"layers", "integer", "5", "number of stacked boxes", {}},
                {"mass_ratio", "number", "50", "top box mass ratio", {}},
                {"substeps", "integer", "4", "solver substeps", {}},
                {"iterations", "integer", "2", "solver iterations", {}},
                {"duration_s", "number", "4", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"max_frame_penetration_m", "maximum per-frame penetration over the whole rollout (m)"},
                {"tail_vel_variance", "variance of top box vertical velocity over the last 30% of frames"},
                {"tail_sign_flips", "direction flips of top box vertical velocity in the tail (jitter)"},
                {"top_drift_m", "horizontal drift of the top box (m)"},
                {"final_tilt_deg", "maximum box tilt at end (deg)"},
                {"stable", "upright stack"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "vrr_budget_cloth";
            s.description = "Fixed-timestep accumulator + render interpolation + cloth budget tiers under 40Hz / VRR / frame drops";
            s.params = {
                {"profile", "string", "40hz", "presentation cadence profile", {"40hz", "60hz", "vrr_jitter", "frame_drops"}},
                {"budget_ms", "number", "2.0", "remaining cloth simulation budget (ms)", {}},
                {"interpolate", "integer", "1", "1 = interpolate previous/current state, 0 = show latest state", {}},
                {"distance_m", "number", "8.0", "object distance to camera (m)", {}},
                {"duration_s", "number", "2.0", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"slow_frame_ratio", "fraction of frames whose interval exceeds 1.35x the profile cadence"},
                {"interp_jitter_rms", "tail RMS of the displayed position second difference"},
                {"dropped_time_s", "simulation time discarded by the spiral-of-death guard"},
                {"max_steps_per_frame", "maximum fixed steps executed in one frame"},
                {"mean_substeps", "mean cloth substeps of executed updates"},
                {"skin_only_frames", "frames classified SkinOnly"},
                {"max_stretch_pct", "maximum cloth edge stretch (%)"},
                {"stable", "finite and step cap respected"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "theme_rigid2d";
            s.description = "Lockscreen/theme 2D rigid-body stack: mixed shapes, tilt, shake, fling, moving avoidance, island sleep";
            s.params = {
                {"body_count", "integer", "60", "number of mixed 2D dynamic bodies", {}},
                {"duration_s", "number", "9.0", "total simulated duration (s)", {}},
                {"tilt_deg", "number", "28.0", "tilt angle during tilt phase (deg)", {}},
                {"shake_mag", "number", "18.0", "shake acceleration magnitude (m/s^2)", {}},
                {"move_avoidance", "integer", "1", "1 = sweep clock avoidance region, 0 = static", {}},
            };
            s.metrics = {
                {"max_penetration_m", "maximum contact penetration observed (m)"},
                {"time_to_sleep_s", "simulated time from end of inputs to all-asleep (s)"},
                {"wake_frames", "number of frames with at least one awake body"},
                {"out_of_bounds", "cumulative out-of-bounds body-frame violations"},
                {"avoidance_overlaps", "cumulative avoidance-region overlap violations"},
                {"all_asleep_final", "1 if all dynamic bodies are asleep at end"},
                {"stable", "finite, zero OOB, zero avoidance overlaps, converged to sleep"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "ui_spring_interrupt";
            s.description = "Interruptible velocity-inheriting UI spring (mphys::UiSpring): repeated retargets, flings and a drag/release phase";
            s.params = {
                {"response_s", "number", "0.4", "spring response (s per undamped oscillation)", {}},
                {"damping_ratio", "number", "0.7", "damping ratio zeta", {}},
                {"interruptions", "integer", "10", "number of random retargets / flings", {}},
                {"seed", "integer", "7", "random seed", {}},
                {"cadence", "string", "60hz", "frame cadence", {"30hz", "60hz", "120hz", "vrr"}},
                {"duration_s", "number", "6.0", "simulated duration (s)", {}},
            };
            s.metrics = {
                {"interruptions", "retargets / flings applied"},
                {"max_interrupt_position_jump_px", "largest position change at the instant of an interruption (px)"},
                {"max_retarget_velocity_jump_px_s", "largest velocity change at a pure retarget (px/s)"},
                {"settle_time_after_last_event_s", "time from the last interruption / release until settled (s)"},
                {"final_settled", "spring settled at the end (host can stop requesting frames)"},
                {"stable", "finite throughout"},
            };
            r.push_back(s);
        }
        {
            SceneSpec s;
            s.id = "cloth_scarf";
            s.description = "Scarf carried by spatiotemporal wind over a horizontal bar, then snagged by a pair of horn colliders (horns=0 is the control)";
            s.params = {
                {"duration_s", "number", "8.0", "total simulated duration (s)", {}},
                {"wind", "number", "6.0", "base wind speed along +x (m/s)", {}},
                {"friction", "number", "0.8", "collider friction coefficient", {}},
                {"horns", "integer", "1", "1 = horn colliders present, 0 = control without horns", {}},
                {"bar", "integer", "1", "1 = horizontal bar present", {}},
            };
            s.metrics = {
                {"min_clearance_m", "minimum vertex clearance to bar/horns (negative = penetration)"},
                {"max_stretch_pct", "maximum cloth edge stretch (%)"},
                {"crossed_bar_above", "scarf passed the bar x with its lowest point above the bar"},
                {"snagged", "1 if the scarf stays on the horns at the end"},
                {"escaped", "1 if the scarf fell away (com y < -2)"},
                {"final_com_y", "final centre-of-mass height (m)"},
            };
            r.push_back(s);
        }
        return r;
    }();
    return reg;
}


// ============================ vrr_budget_cloth ============================
Json runVrrBudgetCloth(const Params& p, bool& passed) {
    const std::string profile = p.str("profile", "40hz", {"40hz", "60hz", "vrr_jitter", "frame_drops"});
    const double budgetMs = p.num("budget_ms", 2.0, 0.0, 20.0);
    const bool interpolate = p.integer("interpolate", 1, 0, 1) == 1;
    const double distanceM = p.num("distance_m", 8.0, 0.0, 100.0);
    const double dur = p.num("duration_s", 2.0, 0.1, 30.0);

    mphys::Cloth3DConfig cfg;
    cfg.rows = 12; cfg.cols = 12;
    cfg.substeps = 4; cfg.iterations = 4;
    cfg.enableCapsule = false;
    cfg.windX = 3.0f; cfg.windZ = 1.0f;
    mphys::Cloth3DSim cloth(cfg, mphys::Capsule3Df{0.0f, -50.0f, 0.0f, 0.0f, -49.0f, 0.0f, 0.01f});

    auto snap = [&](std::vector<float>& x, std::vector<float>& y, std::vector<float>& z) {
        const auto& ps = cloth.particles();
        x.assign(ps.px.begin(), ps.px.begin() + ps.count);
        y.assign(ps.py.begin(), ps.py.begin() + ps.count);
        z.assign(ps.pz.begin(), ps.pz.begin() + ps.count);
    };
    std::vector<float> prevX, prevY, prevZ, currX, currY, currZ;
    snap(currX, currY, currZ);
    prevX = currX; prevY = currY; prevZ = currZ;

    mphys::FixedTimestepConfig scfg;
    scfg.fixedDt = 1.0f / 60.0f;
    scfg.maxSubstepsPerFrame = 4;
    scfg.maxFrameDt = 0.1f;
    // Slow frame = presented interval well above the profile's nominal cadence.
    const double nominalMs = (profile == "40hz") ? 25.0 : 1000.0 / 60.0;
    scfg.slowFrameBudgetMs = static_cast<float>(nominalMs * 1.35);
    mphys::FixedTimestepScheduler sched(scfg);
    mphys::PhysicsBudgetController budget;

    auto frameDtFor = [&](int f) -> double {
        if (profile == "40hz") return 1.0 / 40.0;
        if (profile == "60hz") return 1.0 / 60.0;
        if (profile == "vrr_jitter") {
            const double hz[] = {48.0, 40.0, 55.0, 36.0, 60.0, 44.0, 50.0, 38.0};
            return 1.0 / hz[f % 8];
        }
        // frame_drops: 60 Hz cadence with a 100 ms hitch every 12th frame
        return (f % 12 == 11) ? 0.100 : 1.0 / 60.0;
    };

    const int frames = std::max(8, static_cast<int>(std::lround(dur / (1.0 / 60.0))));
    std::vector<mphys::Vec3> shown;
    std::vector<int> tierHist(4, 0);
    int skinFrames = 0;
    double substepSum = 0.0;
    int substepSamples = 0;
    double maxStretch = 0.0;
    bool finite = true;
    double simTime = 0.0;
    double lastCostMs = 0.0;
    int skippedSteps = 0;
    mphys::BudgetTier lastTier = mphys::BudgetTier::Full;

    capBounds(-1.15, 1.15, 0.15, 2.05);
    capCsvHeader("frame,time_s,frame_dt_ms,steps,alpha,tier,jitter");

    const auto t0 = Clock::now();
    for (int f = 0; f < frames; ++f) {
        const double frameDt = frameDtFor(f);
        simTime += frameDt;

        mphys::BudgetInput in;
        in.distanceM = static_cast<float>(distanceM);
        in.remainingBudgetMs = static_cast<float>(budgetMs);
        in.lastCostMs = static_cast<float>(lastCostMs);
        in.frameIndex = f;
        in.baseSubsteps = 4;
        in.baseIterations = 4;
        mphys::BudgetDecision dec = budget.evaluate(in);
        lastTier = dec.tier;
        tierHist[static_cast<size_t>(dec.tier)] += 1;
        if (dec.tier == mphys::BudgetTier::SkinOnly) ++skinFrames;

        int steppedThisFrame = 0;
        const auto ts = Clock::now();
        auto fr = sched.advance(static_cast<float>(frameDt), [&](float h) {
            if (!dec.shouldUpdate) {
                // Skipped (HalfRate) fixed step: remember it for catch-up; SkinOnly stays frozen.
                if (dec.simulate) skippedSteps = std::min(skippedSteps + 1, 8);
                return;
            }
            cloth.setSolverBudget(std::max(1, dec.substeps), std::max(1, dec.iterations));
            // HalfRate: replay the fixed steps skipped since the previous update so the
            // cloth keeps real-time speed; prev/curr then spans exactly one fixed step.
            for (int k = 0; k < skippedSteps; ++k) cloth.step(h);
            skippedSteps = 0;
            prevX = currX; prevY = currY; prevZ = currZ;
            cloth.step(h);
            snap(currX, currY, currZ);
            ++steppedThisFrame;
            substepSum += dec.substeps;
            ++substepSamples;
        });
        lastCostMs = msSince(ts);

        const size_t k = currX.size() - 1;
        mphys::Vec3 pos{currX[k], currY[k], currZ[k]};
        if (interpolate) {
            const double a = std::clamp(static_cast<double>(fr.alpha), 0.0, 1.0);
            pos = {prevX[k] + (currX[k] - prevX[k]) * a,
                   prevY[k] + (currY[k] - prevY[k]) * a,
                   prevZ[k] + (currZ[k] - prevZ[k]) * a};
        }
        shown.push_back(pos);

        double jitter = 0.0;
        if (shown.size() >= 3) {
            const size_t n = shown.size();
            mphys::Vec3 d = shown[n - 1] - shown[n - 2] * 2.0 + shown[n - 3];
            jitter = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        }
        maxStretch = std::max(maxStretch, cloth.maxEdgeStretch());
        for (float v : currY) if (!std::isfinite(v)) finite = false;

        capCsvRow(std::to_string(f + 1) + "," + fmtNum(simTime) + "," + fmtNum(frameDt * 1000.0, 3) + "," +
                  std::to_string(fr.steps) + "," + fmtNum(fr.alpha, 4) + "," + mphys::budgetTierName(dec.tier) + "," +
                  fmtNum(jitter, 6));

        if (capWantSnap(f + 1)) {
            Snap sn; sn.frame = f + 1;
            View3D view;
            const int rows = cfg.rows, cols = cfg.cols;
            auto P = [&](int r, int c) {
                const size_t id = static_cast<size_t>(r * cols + c);
                double x = currX[id], y = currY[id], z = currZ[id];
                if (interpolate) {
                    const double a = std::clamp(static_cast<double>(fr.alpha), 0.0, 1.0);
                    x = prevX[id] + (currX[id] - prevX[id]) * a;
                    y = prevY[id] + (currY[id] - prevY[id]) * a;
                    z = prevZ[id] + (currZ[id] - prevZ[id]) * a;
                }
                return view.project(x, y, z);
            };
            RGB col = dec.tier == mphys::BudgetTier::Full ? RGB{120, 220, 160}
                    : dec.tier == mphys::BudgetTier::ReducedSubsteps ? RGB{120, 190, 255}
                    : dec.tier == mphys::BudgetTier::HalfRate ? RGB{255, 200, 90}
                    : RGB{200, 140, 200};
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    auto a = P(r, c);
                    if (c + 1 < cols) { auto b = P(r, c + 1); sn.prims.push_back(primLine(a.first, a.second, b.first, b.second, col)); }
                    if (r + 1 < rows) { auto b = P(r + 1, c); sn.prims.push_back(primLine(a.first, a.second, b.first, b.second, col)); }
                }
            }
            sn.lines.push_back(std::string("TIER=") + mphys::budgetTierName(dec.tier) + " STEPS=" + std::to_string(fr.steps) +
                               " ALPHA=" + fmtNum(fr.alpha, 2));
            sn.lines.push_back(std::string(interpolate ? "INTERP=ON" : "INTERP=OFF") + " JITTER=" + fmtNum(jitter, 5));
            capPushSnap(sn);
        }
        (void)steppedThisFrame;
    }
    const double wall = msSince(t0);

    // Tail second-difference RMS
    double jitterRms = 0.0;
    {
        const size_t begin = shown.size() / 3;
        double acc = 0.0; int n = 0;
        for (size_t i = std::max<size_t>(begin, 1); i + 1 < shown.size(); ++i) {
            mphys::Vec3 d = shown[i + 1] - shown[i] * 2.0 + shown[i - 1];
            acc += d.x * d.x + d.y * d.y + d.z * d.z;
            ++n;
        }
        jitterRms = n > 0 ? std::sqrt(acc / n) : 0.0;
    }

    const double stretchPct = maxStretch * 100.0;
    const bool stable = finite && std::isfinite(jitterRms) && sched.maxStepsInFrame() <= scfg.maxSubstepsPerFrame;
    passed = stable && stretchPct < 25.0;
    const double score = stable ? clamp01(1.0 - std::min(1.0, jitterRms / 0.08)) : 0.0;

    Json m = Json::makeObject();
    m.set("slow_frame_ratio", Json::makeNumber(roundTo(sched.slowFrameRatio(), 1e4)));
    m.set("interp_jitter_rms", Json::makeNumber(roundTo(jitterRms, 1e6)));
    m.set("dropped_time_s", Json::makeNumber(roundTo(sched.droppedTimeS(), 1e5)));
    m.set("max_steps_per_frame", Json::makeNumber(sched.maxStepsInFrame()));
    m.set("mean_substeps", Json::makeNumber(roundTo(substepSamples > 0 ? substepSum / substepSamples : 0.0, 1e3)));
    m.set("skin_only_frames", Json::makeNumber(skinFrames));
    m.set("max_stretch_pct", Json::makeNumber(roundTo(stretchPct, 1e3)));
    m.set("tier", Json::makeString(mphys::budgetTierName(lastTier)));
    m.set("stable", Json::makeBool(stable));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e3)));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    return m;
}

Json listScenesJson() {
    Json root = Json::makeObject();
    root.set("tool", Json::makeString("physics_gym"));
    root.set("version", Json::makeNumber(1));
    Json arr = Json::makeArray();
    for (const auto& s : sceneRegistry()) {
        Json sj = Json::makeObject();
        sj.set("id", Json::makeString(s.id));
        sj.set("description", Json::makeString(s.description));
        Json ps = Json::makeArray();
        for (const auto& p : s.params) {
            Json pj = Json::makeObject();
            pj.set("name", Json::makeString(p.name));
            pj.set("type", Json::makeString(p.type));
            if (p.type == "string") pj.set("default", Json::makeString(p.defaultVal));
            else pj.set("default", Json::makeNumber(std::strtod(p.defaultVal.c_str(), nullptr)));
            pj.set("description", Json::makeString(p.description));
            if (!p.choices.empty()) {
                Json ch = Json::makeArray();
                for (const auto& c : p.choices) ch.push(Json::makeString(c));
                pj.set("choices", ch);
            }
            ps.push(pj);
        }
        sj.set("parameters", ps);
        Json ms = Json::makeArray();
        for (const auto& m : s.metrics) {
            Json mj = Json::makeObject();
            mj.set("name", Json::makeString(m.name));
            mj.set("description", Json::makeString(m.description));
            ms.push(mj);
        }
        sj.set("metrics", ms);
        arr.push(sj);
    }
    root.set("scenes", arr);
    return root;
}

Json errorJson(const std::string& message) {
    Json e = Json::makeObject();
    e.set("ok", Json::makeBool(false));
    e.set("error", Json::makeString(message));
    e.set("exit_code", Json::makeNumber(1));
    return e;
}

// Compose captured snapshots into a contact sheet PNG.
bool writeContactSheet(const CaptureCtx& cap, const std::string& path, bool passed, double score) {
    const int tileW = 320, tileH = 250, labelH = 46, headH = 30, pad = 6;
    const int n = static_cast<int>(cap.snaps.size());
    if (n == 0) return false;
    const int cols = std::min(3, n);
    const int rows = (n + cols - 1) / cols;
    Canvas sheet(cols * (tileW + pad) + pad, headH + rows * (tileH + labelH + pad) + pad, {18, 22, 32});
    sheet.text(pad, 8, "PHYSICS GYM CONTACT SHEET: " + cap.scene + "   PASSED=" + (passed ? "TRUE" : "FALSE") + "  SCORE=" + fmtNum(score, 3), {230, 235, 245}, 2);

    // world -> tile transform, preserve aspect
    const double wx = std::max(1e-9, cap.xmax - cap.xmin), wy = std::max(1e-9, cap.ymax - cap.ymin);
    const double scale = std::min((tileW - 16) / wx, (tileH - 16) / wy);
    const double ox = (tileW - wx * scale) * 0.5, oy = (tileH - wy * scale) * 0.5;

    for (int i = 0; i < n; ++i) {
        const Snap& sn = cap.snaps[static_cast<size_t>(i)];
        Canvas tile(tileW, tileH, {24, 30, 44});
        auto tx = [&](double x) { return ox + (x - cap.xmin) * scale; };
        auto ty = [&](double y) { return tileH - (oy + (y - cap.ymin) * scale); };
        for (const auto& pr : sn.prims) {
            if (pr.kind == 0 && pr.pts.size() == 2) {
                tile.line(tx(pr.pts[0].first), ty(pr.pts[0].second), tx(pr.pts[1].first), ty(pr.pts[1].second), pr.color);
            } else if (pr.kind == 1 || pr.kind == 3) {
                if (pr.kind == 1) tile.fillCircle(tx(pr.pts[0].first), ty(pr.pts[0].second), pr.radius, pr.color);
                else {
                    for (int k = 0; k < 24; ++k) {
                        const double a0 = k * 6.283185307 / 24, a1 = (k + 1) * 6.283185307 / 24;
                        tile.line(tx(pr.pts[0].first) + pr.radius * std::cos(a0), ty(pr.pts[0].second) + pr.radius * std::sin(a0),
                                  tx(pr.pts[0].first) + pr.radius * std::cos(a1), ty(pr.pts[0].second) + pr.radius * std::sin(a1), pr.color);
                    }
                }
            } else if (pr.kind == 2) {
                std::vector<std::pair<double, double>> pts;
                for (const auto& q : pr.pts) pts.push_back({tx(q.first), ty(q.second)});
                tile.fillPolygon(pts, pr.color);
                tile.polygonOutline(pts, {15, 20, 30});
            }
        }
        tile.rectOutline(0, 0, tileW, tileH, {70, 80, 100});
        const int cx = pad + (i % cols) * (tileW + pad);
        const int cy = headH + pad + (i / cols) * (tileH + labelH + pad);
        sheet.blit(tile, cx, cy);
        sheet.text(cx + 2, cy + tileH + 4, "FRAME " + std::to_string(sn.frame), {255, 214, 90}, 1);
        for (size_t k = 0; k < sn.lines.size() && k < 2; ++k) {
            sheet.text(cx + 2, cy + tileH + 16 + static_cast<int>(k) * 10, sn.lines[k], {170, 215, 255}, 1);
        }
        if (!cap.paramText.empty()) {
            // params line, clipped to the tile width so neighbouring tiles never overlap
            const size_t maxChars = static_cast<size_t>((tileW - 4) / 6);
            sheet.text(cx + 2, cy + tileH + 36, cap.paramText.substr(0, maxChars), {150, 165, 190}, 1);
        }
    }
    return writePngRGB(path, sheet);
}


// ============================ theme_rigid2d ============================
Json runThemeRigid2D(const Params& p, bool& passed) {
    const int bodyCount = p.integer("body_count", 60, 4, 120);
    const double dur = p.num("duration_s", 9.0, 2.0, 20.0);
    const double tiltDeg = p.num("tilt_deg", 28.0, 0.0, 90.0);
    const double shakeMag = p.num("shake_mag", 18.0, 0.0, 40.0);
    const bool moveAvoid = p.integer("move_avoidance", 1, 0, 1) == 1;

    mphys::ThemeRigid2DConfig cfg;
    cfg.width = 3.6;
    cfg.height = 6.4;
    mphys::ThemeRigid2DWorld world(cfg);
    world.reserve(static_cast<size_t>(bodyCount) + 4, 4);

    const int clockId = world.addAvoidanceRegion({1.8, 5.25, 1.05, 0.36, 0.12, true});
    const int cols = 6;
    for (int i = 0; i < bodyCount; ++i) {
        const int col = i % cols;
        const int row = i / cols;
        mphys::ThemeBodyDesc d;
        d.x = 0.45 + col * 0.54 + ((row % 2) ? 0.07 : -0.07);
        d.y = 0.30 + row * 0.40;
        d.th = 0.06 * ((i % 5) - 2);
        d.tag = static_cast<uint32_t>(i);
        if (i % 3 == 0) {
            d.shape = mphys::ShapeType2D::Box;
            d.width = 0.36; d.height = 0.28;
        } else if (i % 3 == 1) {
            d.shape = mphys::ShapeType2D::Circle;
            d.radius = 0.155;
        } else {
            d.shape = mphys::ShapeType2D::RoundedRect;
            d.width = 0.38; d.height = 0.28; d.radius = 0.07;
        }
        world.addBody(d);
    }

    const double dt = 1.0 / 60.0;
    const int totalFrames = std::max(120, static_cast<int>(std::lround(dur / dt)));
    const int tiltStart  = static_cast<int>(totalFrames * 0.28);
    const int tiltEnd    = static_cast<int>(totalFrames * 0.40);
    const int shakeFrame = static_cast<int>(totalFrames * 0.44);
    const int flingStart = static_cast<int>(totalFrames * 0.50);
    const int flingEnd   = static_cast<int>(totalFrames * 0.54);
    const int avoidStart = static_cast<int>(totalFrames * 0.58);
    const int avoidEnd   = static_cast<int>(totalFrames * 0.68);
    const int inputStopFrame = avoidEnd + 1;

    capBounds(-0.35, cfg.width + 0.35, -0.35, cfg.height + 0.35);
    capCsvHeader("frame,time_s,awake,all_asleep,max_pen,oob,avoid_overlap");

    double maxPen = 0.0;
    int wakeFrames = 0;
    int oobTotal = 0;
    int avoidOverlapTotal = 0;
    int sleepAfterInputFrame = -1;
    bool finite = true;
    double stepTimeMsSum = 0.0;

    std::vector<mphys::ThemeBodyTransform> xforms(static_cast<size_t>(bodyCount));

    const auto tStart = Clock::now();
    for (int f = 0; f < totalFrames; ++f) {
        const double t = f * dt;
        // Phase inputs
        if (f >= tiltStart && f < tiltEnd) {
            const double rad = tiltDeg * mphys::kPi / 180.0;
            world.setTiltInput(10.0 * std::sin(rad), -10.0 * std::cos(rad));
        } else {
            const double nx = 0.18 * std::sin(f * 1.9);
            const double ny = 0.18 * std::cos(f * 2.3);
            world.setTiltInput(nx, -10.0 + ny);
        }

        if (f == shakeFrame && shakeMag > 0.0) {
            world.feedShakeAccel(shakeMag * 0.55, shakeMag * 0.85);
        }

        if (f == flingStart) {
            world.beginDrag(1.8, 1.2);
        } else if (f > flingStart && f < flingEnd) {
            const double u = static_cast<double>(f - flingStart) / std::max(1, flingEnd - flingStart);
            world.moveDrag(1.8 + 1.4 * u, 1.2 + 3.2 * u, dt);
        } else if (f == flingEnd) {
            world.endDrag();
        }

        if (moveAvoid && f >= avoidStart && f <= avoidEnd) {
            const double u = static_cast<double>(f - avoidStart) / std::max(1, avoidEnd - avoidStart);
            const double cy = 5.25 - 2.3 * std::sin(mphys::kPi * u);
            world.updateAvoidanceRegion(clockId, 1.8, cy, 1.05, 0.36, 0.12);
        }

        const auto ts = Clock::now();
        world.step(dt);
        stepTimeMsSum += msSince(ts);

        const auto st = world.computeStats();
        maxPen = std::max(maxPen, st.maxPenetration);
        if (!st.allAsleep) ++wakeFrames;
        oobTotal += st.outOfBoundsCount;
        avoidOverlapTotal += st.avoidanceOverlapCount;
        if (f >= inputStopFrame && st.allAsleep && sleepAfterInputFrame < 0) {
            sleepAfterInputFrame = f - inputStopFrame;
        }

        world.copyTransforms(xforms.data(), bodyCount);
        for (const auto& xf : xforms) {
            if (!std::isfinite(xf.x) || !std::isfinite(xf.y) || !std::isfinite(xf.th)) finite = false;
        }

        capCsvRow(std::to_string(f + 1) + "," + fmtNum(t, 3) + "," + std::to_string(st.awakeCount) + "," +
                  std::to_string(st.allAsleep ? 1 : 0) + "," + fmtNum(st.maxPenetration, 5) + "," +
                  std::to_string(st.outOfBoundsCount) + "," + std::to_string(st.avoidanceOverlapCount));

        if (capWantSnap(f + 1)) {
            Snap sn;
            sn.frame = f + 1;
            // Screen border
            const RGB borderCol{160, 175, 195};
            sn.prims.push_back(primLine(0.0, 0.0, cfg.width, 0.0, borderCol));
            sn.prims.push_back(primLine(cfg.width, 0.0, cfg.width, cfg.height, borderCol));
            sn.prims.push_back(primLine(cfg.width, cfg.height, 0.0, cfg.height, borderCol));
            sn.prims.push_back(primLine(0.0, cfg.height, 0.0, 0.0, borderCol));

            // Avoidance region (clock)
            mphys::ThemeAvoidanceRegion reg;
            if (world.getAvoidanceRegion(clockId, reg) && reg.enabled) {
                std::vector<std::pair<double, double>> rpts = {
                    {reg.cx - reg.halfW, reg.cy - reg.halfH},
                    {reg.cx + reg.halfW, reg.cy - reg.halfH},
                    {reg.cx + reg.halfW, reg.cy + reg.halfH},
                    {reg.cx - reg.halfW, reg.cy + reg.halfH},
                };
                sn.prims.push_back(primPoly(rpts, RGB{215, 90, 95}));
            }

            // Dynamic bodies
            for (const auto& xf : xforms) {
                RGB col = xf.sleeping
                    ? RGB{95, 130, 165}
                    : (xf.shape == mphys::ShapeType2D::Circle ? RGB{110, 225, 165}
                       : (xf.shape == mphys::ShapeType2D::RoundedRect ? RGB{245, 195, 95} : RGB{120, 185, 250}));
                if (xf.shape == mphys::ShapeType2D::Circle) {
                    sn.prims.push_back(primCircle(xf.x, xf.y, std::max(2.0, xf.radius * 32.0), col, false));
                } else {
                    const double c = std::cos(xf.th), snA = std::sin(xf.th);
                    const double hx = xf.hx, hy = xf.hy;
                    std::vector<std::pair<double, double>> pts = {
                        {xf.x + c * (-hx) - snA * (-hy), xf.y + snA * (-hx) + c * (-hy)},
                        {xf.x + c * ( hx) - snA * (-hy), xf.y + snA * ( hx) + c * (-hy)},
                        {xf.x + c * ( hx) - snA * ( hy), xf.y + snA * ( hx) + c * ( hy)},
                        {xf.x + c * (-hx) - snA * ( hy), xf.y + snA * (-hx) + c * ( hy)},
                    };
                    sn.prims.push_back(primPoly(pts, col));
                }
            }
            sn.lines.push_back("AWAKE=" + std::to_string(st.awakeCount) + "/" + std::to_string(bodyCount) +
                               (st.allAsleep ? " [ASLEEP]" : ""));
            sn.lines.push_back("PEN=" + fmtNum(st.maxPenetration, 4) + " OOB=" + std::to_string(st.outOfBoundsCount));
            capPushSnap(sn);
        }
    }

    const double wall = msSince(tStart);
    (void)stepTimeMsSum;
    const double timeToSleepS = (sleepAfterInputFrame >= 0) ? (sleepAfterInputFrame * dt) : -1.0;
    const bool finalAsleep = world.allAsleep();
    const bool stable = finite && (oobTotal == 0) && (avoidOverlapTotal == 0) && finalAsleep;
    passed = stable && (maxPen < 0.12) && (timeToSleepS >= 0.0 && timeToSleepS <= 1.5);
    const double score = stable ? clamp01(1.0 - 0.5 * std::min(1.0, maxPen / 0.15) - 0.3 * std::min(1.0, timeToSleepS / 1.5)) : 0.0;

    Json m = Json::makeObject();
    m.set("max_penetration_m", Json::makeNumber(roundTo(maxPen, 1e5)));
    m.set("time_to_sleep_s", Json::makeNumber(roundTo(timeToSleepS, 1e4)));
    m.set("wake_frames", Json::makeNumber(wakeFrames));
    m.set("out_of_bounds", Json::makeNumber(oobTotal));
    m.set("avoidance_overlaps", Json::makeNumber(avoidOverlapTotal));
    m.set("all_asleep_final", Json::makeNumber(finalAsleep ? 1 : 0));
    m.set("stable", Json::makeNumber(stable ? 1 : 0));
    m.set("score", Json::makeNumber(roundTo(score, 1e4)));
    m.set("wall_ms", Json::makeNumber(roundTo(wall, 1e2)));
    return m;
}

Json evaluateConfig(const Json& config, int index, const RunOutputs* outs, Json* artifactsOut) {
    if (!config.isObject()) throw std::runtime_error("each config must be a JSON object");
    const Json* sceneJ = config.find("scene");
    if (!sceneJ || !sceneJ->isString()) throw std::runtime_error("config is missing string field 'scene'");
    const std::string id = sceneJ->asString();
    const SceneSpec* spec = findSpec(id);
    if (!spec) throw std::runtime_error("unknown scene '" + id + "'");
    for (const auto& kv : config.members()) {
        if (kv.first != "scene" && kv.first != "params" && kv.first != "id" && kv.first != "label" &&
            kv.first != "frames" && kv.first != "csv_out") {
            throw std::runtime_error("unknown config field '" + kv.first + "' (use 'scene', 'params', 'frames', 'csv_out')");
        }
    }
    Params p;
    p.spec = spec;
    p.obj = config.find("params");
    p.validate();

    CaptureCtx cap;
    cap.scene = id;
    if (outs && !outs->renderDir.empty()) cap.render = true;
    std::string csvTarget;
    if (outs && !outs->csvDir.empty()) {
        csvTarget = outs->csvDir;
        cap.csv = true;
    }
    if (gMemTraj) cap.csv = true;
    if (const Json* co = config.find("csv_out")) {
        if (!co->isString()) throw std::runtime_error("'csv_out' must be a string path");
        csvTarget = co->asString();
        cap.csv = true;
        cap.csvDirIsFile = true;
    }
    if (const Json* fr = config.find("frames")) {
        if (!fr->isArray()) throw std::runtime_error("'frames' must be an array of frame indices");
        for (const auto& v : fr->items()) {
            if (!v.isNumber() || v.asNumber() < 0 || std::floor(v.asNumber()) != v.asNumber())
                throw std::runtime_error("'frames' entries must be integers >= 0");
            cap.frames.push_back(static_cast<int>(v.asNumber()));
        }
    }
    // Resolve capture frames: explicit list, otherwise 6 evenly spaced frames across the rollout.
    // Total frames is derived from duration/dt of the scene (approximate for scenes with fixed dt).
    {
        double dur = 0.0, dt = 1.0 / 60.0;
        auto getNum = [&](const char* name, double def) {
            if (p.obj) { const Json* v = p.obj->find(name); if (v && v->isNumber()) return v->asNumber(); }
            return def;
        };
        if (id == "glider_aero") { dur = getNum("duration_s", 1.5); dt = getNum("dt", 1.0 / 60.0); }
        else if (id == "grass_field") { dur = getNum("duration_s", 0.5); dt = getNum("dt", 1.0 / 60.0); }
        else if (id == "vehicle_suspension") { dur = getNum("duration_s", 2.5); }
        else if (id == "nested_fracture") { dur = getNum("duration_s", 5.0); }
        else if (id == "cloth_3d") { dur = getNum("duration_s", 3.0); }
        else if (id == "cloth_scarf") { dur = getNum("duration_s", 8.0); }
        else if (id == "rigid_stack_2d") { dur = getNum("duration_s", 3.0); }
        else if (id == "fluid_sph") { dur = getNum("duration_s", 3.0); dt = getNum("dt", 1.0 / 120.0); }
        else if (id == "flip_3d") { dur = getNum("duration_s", 1.0); }
        else if (id == "mpm_2d") { dur = getNum("duration_s", 1.5); dt = getNum("dt", 2.0e-4); }
        else if (id == "softbody_tet") { dur = getNum("duration_s", 2.0); }
        else if (id == "cosserat_rod") { dur = getNum("duration_s", 3.0); }
        else if (id == "vrr_budget_cloth") { dur = getNum("duration_s", 2.0); }
        else if (id == "ui_spring_interrupt") { dur = getNum("duration_s", 6.0); }
        else { dur = getNum("duration_s", 4.0); }
        cap.totalFrames = frameCount(dur, dt);
        if (!cap.frames.empty()) {
            for (int f : cap.frames) cap.selected.push_back(std::min(f, cap.totalFrames));
        } else {
            for (int k = 0; k < 6; ++k) {
                int f = (cap.totalFrames <= 1) ? 1 : 1 + static_cast<int>(std::lround(static_cast<double>(k) * (cap.totalFrames - 1) / 5.0));
                cap.selected.push_back(f);
            }
        }
        std::sort(cap.selected.begin(), cap.selected.end());
        cap.selected.erase(std::unique(cap.selected.begin(), cap.selected.end()), cap.selected.end());
    }

    bool passed = false;
    Json metrics;
    gCap = &cap;
    try {
        if (id == "glider_aero") metrics = runGlider(p, passed);
        else if (id == "grass_field") metrics = runGrass(p, passed);
        else if (id == "vehicle_suspension") metrics = runVehicle(p, passed);
        else if (id == "nested_fracture") metrics = runFracture(p, passed);
        else if (id == "cloth_3d") metrics = runCloth(p, passed);
        else if (id == "rigid_stack_2d") metrics = runStack(p, passed);
        else if (id == "fluid_sph") metrics = runFluidSph(p, passed);
        else if (id == "flip_3d") metrics = runFlip3d(p, passed);
        else if (id == "mpm_2d") metrics = runMpm2d(p, passed);
        else if (id == "softbody_tet") metrics = runSoftbodyTet(p, passed);
        else if (id == "cosserat_rod") metrics = runCosserat(p, passed);
        else if (id == "vrr_budget_cloth") metrics = runVrrBudgetCloth(p, passed);
        else if (id == "theme_rigid2d") metrics = runThemeRigid2D(p, passed);
        else if (id == "ui_spring_interrupt") metrics = runUiSpringInterrupt(&p, passed);
        else if (id == "cloth_scarf") {
            GymSinkImpl sink;
            metrics = runClothScarfGym(parseClothScarfParams(p.obj), (cap.render || cap.csv) ? &sink : nullptr, passed);
        }
        else metrics = runStack3D(p, passed);
    } catch (...) {
        gCap = nullptr;
        throw;
    }
    gCap = nullptr;

    const double score = metrics.find("score")->asNumber();
    Json warnings = Json::makeArray();
    const bool lowScore = passed && score < 0.5;
    if (lowScore) {
        warnings.push(Json::makeString("low_score_warning: scene '" + id + "' passed but score " + fmtNum(score, 3) +
                                       " < 0.5; inspect metrics (penetration / deformation / drift) before trusting this result"));
    }
    if (const Json* pen = metrics.find("max_frame_penetration_m")) {
        if (pen->asNumber() > 0.05) {
            warnings.push(Json::makeString("penetration: max_frame_penetration_m = " + fmtNum(pen->asNumber(), 4) + " m exceeds 0.05 m"));
        }
    }
    if (id == "cloth_3d") {
        const Json* mn = metrics.find("min_capsule_clearance_m");
        const Json* fn = metrics.find("final_capsule_clearance_m");
        if (mn && fn && mn->asNumber() < -1e-4 && fn->asNumber() >= -1e-4) {
            warnings.push(Json::makeString("cloth penetrated the capsule mid-rollout (min clearance " + fmtNum(mn->asNumber(), 4) +
                                           " m) although the final frame recovered"));
        }
    }

    Json rep = Json::makeObject();
    rep.set("scene", Json::makeString(id));
    if (const Json* label = config.find("label")) rep.set("label", *label);
    rep.set("params", resolvedParams(p));
    rep.set("metrics", metrics);
    rep.set("score", *metrics.find("score"));
    rep.set("passed", Json::makeBool(passed));
    rep.set("low_score_warning", Json::makeBool(lowScore));
    rep.set("warnings", warnings);

    // Artifacts
    Json arts = Json::makeObject();
    const std::string stem = safeName(id) + "_" + std::to_string(index);
    if (cap.render) {
        makeDir(outs->renderDir);
        const std::string path = outs->renderDir + "/" + stem + "_contact.png";
        std::string pt;
        const Json resolved = resolvedParams(p);
        for (const auto& kv : resolved.members()) {
            if (!pt.empty()) pt += " ";
            pt += kv.first + "=" + (kv.second.isString() ? kv.second.asString() : fmtNum(kv.second.asNumber(), 3));
        }
        cap.paramText = pt;
        if (cap.snaps.empty()) {
            warnings.push(Json::makeString("render: scene '" + id + "' produced no snapshots"));
            rep.set("warnings", warnings);
        } else if (writeContactSheet(cap, path, passed, score)) {
            arts.set("contact_sheet", Json::makeString(path));
        } else {
            throw std::runtime_error("cannot write contact sheet '" + path + "'");
        }
    }
    if (gMemTraj) {
        gMemTraj->header = cap.csvHeader;
        gMemTraj->rows = cap.csvRows;
    } else if (cap.csv) {
        std::string path;
        if (cap.csvDirIsFile) {
            path = csvTarget;
            const size_t slash = path.find_last_of('/');
            if (slash != std::string::npos) makeDir(path.substr(0, slash));
        } else {
            makeDir(csvTarget);
            path = csvTarget + "/" + stem + ".csv";
        }
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write CSV '" + path + "'");
        f << cap.csvHeader << "\n";
        for (const auto& r : cap.csvRows) f << r << "\n";
        arts.set("csv", Json::makeString(path));
    }
    if (!arts.members().empty()) rep.set("artifacts", arts);
    if (artifactsOut) *artifactsOut = arts;
    return rep;
}

Json evaluateConfig(const Json& config) {
    return evaluateConfig(config, 0, nullptr, nullptr);
}

Json evaluateConfigWithTrajectory(const Json& config, std::string& header, std::vector<std::string>& rows) {
    MemTrajectory t;
    gMemTraj = &t;
    Json r;
    try {
        r = evaluateConfig(config, 0, nullptr, nullptr);
    } catch (...) {
        gMemTraj = nullptr;
        throw;
    }
    gMemTraj = nullptr;
    header = std::move(t.header);
    rows = std::move(t.rows);
    return r;
}

GymRunResult evaluateDocument(const Json& doc, const RunOutputs& outs) {
    GymRunResult res;
    if (doc.isArray()) {
        Json out = Json::makeObject();
        out.set("tool", Json::makeString("physics_gym"));
        out.set("batch", Json::makeBool(true));
        Json results = Json::makeArray();
        int passedCount = 0;
        int warnCount = 0;
        int idx = 0;
        for (const auto& c : doc.items()) {
            try {
                Json r = evaluateConfig(c, idx, &outs, nullptr);
                if (r.find("passed")->asBool()) ++passedCount;
                if (r.find("low_score_warning")->asBool()) ++warnCount;
                results.push(r);
            } catch (const std::runtime_error& e) {
                throw std::runtime_error("config[" + std::to_string(idx) + "]: " + e.what());
            }
            ++idx;
        }
        const int n = static_cast<int>(doc.items().size());
        out.set("count", Json::makeNumber(n));
        out.set("passed_count", Json::makeNumber(passedCount));
        out.set("low_score_warning_count", Json::makeNumber(warnCount));
        out.set("all_passed", Json::makeBool(passedCount == n));
        out.set("results", results);
        res.report = out;
        res.exitCode = (passedCount == n) ? 0 : 2;
        return res;
    }
    Json r = evaluateConfig(doc, 0, &outs, nullptr);
    const bool ok = r.find("passed")->asBool();
    Json out = Json::makeObject();
    out.set("tool", Json::makeString("physics_gym"));
    out.set("batch", Json::makeBool(false));
    for (const auto& kv : r.members()) out.set(kv.first, kv.second);
    res.report = out;
    res.exitCode = ok ? 0 : 2;
    return res;
}

GymRunResult evaluateDocument(const Json& doc) {
    return evaluateDocument(doc, RunOutputs{});
}

GymRunResult evaluateText(const std::string& text, const RunOutputs& outs) {
    try {
        Json doc = Json::parse(text);
        return evaluateDocument(doc, outs);
    } catch (const JsonError& e) {
        GymRunResult r;
        r.report = errorJson(std::string("invalid JSON: ") + e.what());
        r.exitCode = 1;
        return r;
    } catch (const std::runtime_error& e) {
        GymRunResult r;
        r.report = errorJson(e.what());
        r.exitCode = 1;
        return r;
    }
}

GymRunResult evaluateText(const std::string& text) {
    return evaluateText(text, RunOutputs{});
}

} // namespace mphys_gym
