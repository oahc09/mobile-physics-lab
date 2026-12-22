#include "mphys_ext/gym/physics_gym.hpp"

#include "mphys/aerodynamics.hpp"
#include "mphys/cloth3d.hpp"
#include "mphys/fracture.hpp"
#include "mphys/grass_field.hpp"
#include "mphys/solvers.hpp"
#include "mphys/vehicle_suspension.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace mphys_gym {

namespace {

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
    for (int f = 0; f < frames; ++f) {
        g.step(dt);
        const auto& pos = g.position();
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
    double peakEnergy = 0.0;
    bool finite = true;
    for (int f = 0; f < frames; ++f) {
        const double cx = -1.5 + 1.5 * (frames > 1 ? static_cast<double>(f) / (frames - 1) : 1.0);
        grass.step(dt, {{cx, 0.0, 3.0, 0.0, radius, 68.0}});
        peakEnergy = std::max(peakEnergy, grass.totalSpringEnergy());
        if (!std::isfinite(grass.maxBend())) { finite = false; break; }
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
    double maxY = v.position().y;
    double peakRoll = 0.0;
    bool finite = true;
    for (int f = 0; f < frames; ++f) {
        v.step(dt);
        if (!v.isFinite()) { finite = false; break; }
        maxY = std::max(maxY, v.position().y);
        peakRoll = std::max(peakRoll, std::abs(v.rollAngleRad()));
    }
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
    for (int f = 0; f < frames; ++f) w.step(dt);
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

    mphys::Cloth3DConfig cfg;
    cfg.substeps = substeps;
    cfg.distCompliance = static_cast<float>(compliance);
    cfg.damping = static_cast<float>(damping);
    cfg.windX = static_cast<float>(wind);
    cfg.windZ = static_cast<float>(wind * 0.32);
    mphys::Capsule3Df cap{-0.55f, 0.78f, 0.08f, 0.55f, 1.05f, 0.28f, 0.22f};
    mphys::Cloth3DSim cloth(cfg, cap);

    const auto t0 = Clock::now();
    const int frames = frameCount(dur, dt);
    double maxStretch = 0.0;
    bool finite = true;
    for (int f = 0; f < frames; ++f) {
        cloth.step(dt);
        maxStretch = std::max(maxStretch, cloth.maxEdgeStretch());
        const auto& ps = cloth.particles();
        for (int i = 0; i < ps.count; ++i) {
            if (!std::isfinite(ps.px[static_cast<size_t>(i)]) || !std::isfinite(ps.py[static_cast<size_t>(i)]) ||
                !std::isfinite(ps.pz[static_cast<size_t>(i)])) { finite = false; break; }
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
    passed = stable && stretchPct < 15.0 && minClear > -0.02;
    const double score = stable ? clamp01(1.0 - stretchPct / 15.0) : 0.0;

    Json m = Json::makeObject();
    m.set("max_stretch_pct", Json::makeNumber(roundTo(stretchPct, 1e4)));
    m.set("min_capsule_clearance_m", Json::makeNumber(roundTo(minClear, 1e5)));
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
    for (int f = 0; f < frames; ++f) {
        s->step(bodies, joints, ignore, dt);
        // Max vertical overlap between vertically stacked neighbours (boxes are unit squares, axis aligned approx)
        for (size_t i = 1; i < bodies.size(); ++i) {
            const auto& b = bodies[i];
            if (!std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.th)) { finite = false; break; }
            const double supportTop = (i == 1) ? (bodies[0].y + bodies[0].hy) : (bodies[i - 1].y + bodies[i - 1].hy);
            const double pen = supportTop - (b.y - b.hy);
            if (pen > maxPen) maxPen = pen;
        }
        if (!finite) break;
    }
    const double wall = msSince(t0);

    double drift = 0.0, ke = 0.0, maxTilt = 0.0;
    for (size_t i = 1; i < bodies.size(); ++i) {
        const auto& b = bodies[i];
        drift = std::max(drift, std::abs(b.x));
        ke += 0.5 * b.m * (b.vx * b.vx + b.vy * b.vy) + 0.5 * b.I * b.w * b.w;
        maxTilt = std::max(maxTilt, std::abs(std::atan2(std::sin(b.th), std::cos(b.th))));
    }
    const double topDrop = idealTop - bodies.back().y;
    const bool stable = finite && drift < 0.5 && maxTilt < 20.0 * mphys::kPi / 180.0 && topDrop < 1.0;
    passed = stable && finite;
    const double score = stable ? clamp01(1.0 - maxPen / 0.1) : 0.0;

    Json m = Json::makeObject();
    m.set("solver_name", Json::makeString(s->name()));
    m.set("max_penetration_m", Json::makeNumber(roundTo(maxPen, 1e6)));
    m.set("drift_m", Json::makeNumber(roundTo(drift, 1e5)));
    m.set("kinetic_energy", Json::makeNumber(roundTo(ke, 1e5)));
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
        return r;
    }();
    return reg;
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

Json evaluateConfig(const Json& config) {
    if (!config.isObject()) throw std::runtime_error("each config must be a JSON object");
    const Json* sceneJ = config.find("scene");
    if (!sceneJ || !sceneJ->isString()) throw std::runtime_error("config is missing string field 'scene'");
    const std::string id = sceneJ->asString();
    const SceneSpec* spec = findSpec(id);
    if (!spec) throw std::runtime_error("unknown scene '" + id + "'");
    for (const auto& kv : config.members()) {
        if (kv.first != "scene" && kv.first != "params" && kv.first != "id" && kv.first != "label") {
            throw std::runtime_error("unknown config field '" + kv.first + "' (use 'scene' and 'params')");
        }
    }
    Params p;
    p.spec = spec;
    p.obj = config.find("params");
    p.validate();

    bool passed = false;
    Json metrics;
    if (id == "glider_aero") metrics = runGlider(p, passed);
    else if (id == "grass_field") metrics = runGrass(p, passed);
    else if (id == "vehicle_suspension") metrics = runVehicle(p, passed);
    else if (id == "nested_fracture") metrics = runFracture(p, passed);
    else if (id == "cloth_3d") metrics = runCloth(p, passed);
    else metrics = runStack(p, passed);

    Json rep = Json::makeObject();
    rep.set("scene", Json::makeString(id));
    if (const Json* label = config.find("label")) rep.set("label", *label);
    rep.set("params", resolvedParams(p));
    rep.set("metrics", metrics);
    rep.set("score", *metrics.find("score"));
    rep.set("passed", Json::makeBool(passed));
    return rep;
}

GymRunResult evaluateDocument(const Json& doc) {
    GymRunResult res;
    if (doc.isArray()) {
        Json out = Json::makeObject();
        out.set("tool", Json::makeString("physics_gym"));
        out.set("batch", Json::makeBool(true));
        Json results = Json::makeArray();
        int passedCount = 0;
        int idx = 0;
        for (const auto& c : doc.items()) {
            try {
                Json r = evaluateConfig(c);
                if (r.find("passed")->asBool()) ++passedCount;
                results.push(r);
            } catch (const std::runtime_error& e) {
                throw std::runtime_error("config[" + std::to_string(idx) + "]: " + e.what());
            }
            ++idx;
        }
        const int n = static_cast<int>(doc.items().size());
        out.set("count", Json::makeNumber(n));
        out.set("passed_count", Json::makeNumber(passedCount));
        out.set("all_passed", Json::makeBool(passedCount == n));
        out.set("results", results);
        res.report = out;
        res.exitCode = (passedCount == n) ? 0 : 2;
        return res;
    }
    Json r = evaluateConfig(doc);
    const bool ok = r.find("passed")->asBool();
    Json out = Json::makeObject();
    out.set("tool", Json::makeString("physics_gym"));
    out.set("batch", Json::makeBool(false));
    for (const auto& kv : r.members()) out.set(kv.first, kv.second);
    res.report = out;
    res.exitCode = ok ? 0 : 2;
    return res;
}

GymRunResult evaluateText(const std::string& text) {
    try {
        Json doc = Json::parse(text);
        return evaluateDocument(doc);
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

} // namespace mphys_gym
