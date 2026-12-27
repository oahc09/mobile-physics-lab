#include "gym_v2_internal.hpp"
#include "mphys_ext/gym/physics_gym.hpp"
#include "mphys/cloth3d.hpp"
#include "mphys/fluid.hpp"
#include "mphys/softbody.hpp"
#include "mphys/solvers.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>

namespace mphys_gym {
namespace v2 {
using namespace detail;

namespace {
using mphys::Vec3;
Vec3 V(const V3& v) { return {v.x, v.y, v.z}; }

struct Observation {
    double penetration = 0;
    std::map<std::string, double> extra;
    bool ok = true;
};

class Sim {
public:
    virtual ~Sim() = default;
    virtual int count() const = 0;
    virtual bool movable(int i) const = 0;
    virtual Vec3 pos(int i) const = 0;
    virtual Vec3 vel(int i) const = 0;
    virtual void setPos(int i, Vec3 p) = 0;
    virtual void setVel(int i, Vec3 v) = 0;
    virtual void step(double dt) = 0;
    virtual Observation observe() = 0;
    virtual void extraState(std::vector<double>&) const {}
    virtual double score(const std::map<std::string, double>& m) const = 0;
};

std::vector<GymBodyDesc> rigidLayout(const GymSceneDesc& s) {
    std::vector<GymBodyDesc> out;
    const int n = int(s.lay("count"));
    const double z = s.lay("size");
    const double ratio = s.lay("top_mass_ratio");
    if (s.lay("ground") > 0) {
        GymBodyDesc g;
        g.id = "ground"; g.width = 100; g.height = 1; g.position = {0, -0.5, 0}; g.isStatic = true;
        out.push_back(g);
    }
    auto add = [&](double x, double y, double dens) {
        GymBodyDesc b;
        b.id = "preset" + std::to_string(out.size() - (s.lay("ground") > 0 ? 1 : 0));
        b.width = b.height = z;
        b.position = {x, y, 0};
        b.density = dens;
        out.push_back(b);
    };
    if (s.preset == "stack") {
        for (int i = 0; i < n; ++i) add(0, z * (0.5 + i), i == n - 1 ? ratio : 1.0);
    } else if (s.preset == "pyramid") {
        int made = 0, row = 0;
        int base = 1;
        while (base * (base + 1) / 2 < n) ++base;
        for (int w = base; w > 0 && made < n; --w, ++row)
            for (int k = 0; k < w && made < n; ++k, ++made)
                add((k - 0.5 * (w - 1)) * z * 1.02, z * (0.5 + row), made == n - 1 ? ratio : 1.0);
    } else if (s.preset == "scatter") {
        Rng r(s.seed + 17);
        const int perRow = 5;
        for (int i = 0; i < n; ++i) {
            add(((i % perRow) - 2) * z * 1.4 + r.sym() * 0.1 * z, z * (1.0 + 1.4 * (i / perRow)), 1.0);
            if (i % 2) { out.back().shape = "circle"; out.back().radius = 0.5 * z; }
        }
    }
    for (auto& b : s.bodies) out.push_back(b);
    return out;
}

class RigidSim final : public Sim {
public:
    explicit RigidSim(const GymSceneDesc& s) {
        Rng r(s.seed);
        const double jit = s.param("seed_jitter");
        for (auto& d : rigidLayout(s)) {
            double dens = d.isStatic ? 0.0 : d.density;
            double x = d.position.x, y = d.position.y;
            if (!d.isStatic) x += jit * r.sym();
            mphys::RigidBody2D b = d.shape == "circle" ? mphys::RigidBody2D::makeCircle(d.radius, dens, x, y, d.angle)
                                                       : mphys::RigidBody2D::makeBox(d.width, d.height, dens, x, y, d.angle);
            b.friction = s.param("friction");
            b.restitution = s.param("restitution");
            b.linearDamping = s.param("linear_damping");
            if (!d.isStatic) { b.vx = d.velocity.x; b.vy = d.velocity.y; }
            bodies_.push_back(b);
            x0_.push_back(b.x);
        }
        const std::string sv = s.sparam("solver");
        const int sub = s.iparam("substeps"), it = s.iparam("iterations");
        if (sv == "pgs") { solver_ = std::make_unique<mphys::PGSSolver>(it); pgsSub_ = sub; }
        else if (sv == "xpbd") solver_ = std::make_unique<mphys::XPBDSolver>(sub, it);
        else if (sv == "avbd") solver_ = std::make_unique<mphys::AVBDSolver>(sub, it);
        else solver_ = std::make_unique<mphys::TGSSolver>(sub, it, s.param("contact_hertz"), 10.0, false);
        solver_->setGravity({s.gravity.x, s.gravity.y});
    }
    int count() const override { return int(bodies_.size()); }
    bool movable(int i) const override { return !bodies_[size_t(i)].isStatic; }
    Vec3 pos(int i) const override { auto& b = bodies_[size_t(i)]; return {b.x, b.y, 0}; }
    Vec3 vel(int i) const override { auto& b = bodies_[size_t(i)]; return {b.vx, b.vy, 0}; }
    void setPos(int i, Vec3 p) override { auto& b = bodies_[size_t(i)]; b.x = p.x; b.y = p.y; b.w = 0; }
    void setVel(int i, Vec3 v) override { auto& b = bodies_[size_t(i)]; b.vx = v.x; b.vy = v.y; }
    void step(double dt) override {
        for (int k = 0; k < pgsSub_; ++k) solver_->step(bodies_, joints_, ignore_, dt / pgsSub_);
    }
    Observation observe() override {
        Observation o;
        o.penetration = mphys::maxPenetration(bodies_, ignore_);
        double drift = 0;
        for (size_t i = 0; i < bodies_.size(); ++i) {
            if (!std::isfinite(bodies_[i].th) || !std::isfinite(bodies_[i].w)) o.ok = false;
            if (!bodies_[i].isStatic) drift = std::max(drift, std::abs(bodies_[i].x - x0_[i]));
        }
        o.extra["drift_m"] = drift;
        return o;
    }
    void extraState(std::vector<double>& st) const override {
        for (auto& b : bodies_) { st.push_back(b.th); st.push_back(b.w); }
    }
    double score(const std::map<std::string, double>& m) const override {
        return clamp01(1.0 - m.at("max_penetration_m") / 0.1) * clamp01(1.0 - m.at("jitter") / 5.0);
    }
private:
    std::vector<mphys::RigidBody2D> bodies_;
    std::vector<double> x0_;
    std::vector<mphys::RevoluteJoint2D> joints_;
    std::vector<std::pair<int, int>> ignore_;
    std::unique_ptr<mphys::ISolver> solver_;
    int pgsSub_ = 1;
};

class ClothSim final : public Sim {
public:
    explicit ClothSim(const GymSceneDesc& s) : gx_(s.gravity.x), gz_(s.gravity.z) {
        mphys::Cloth3DConfig c;
        c.rows = int(s.lay("rows"));
        c.cols = int(s.lay("cols"));
        c.spacing = float(s.lay("spacing"));
        c.gravityY = float(s.gravity.y);
        c.substeps = s.iparam("substeps");
        c.iterations = s.iparam("iterations");
        c.distCompliance = float(s.param("compliance"));
        c.bendCompliance = float(s.param("bend_compliance"));
        c.damping = float(s.param("damping"));
        c.windX = float(s.param("wind"));
        c.windZ = float(s.param("wind") * 0.32);
        c.enableCapsule = false;
        c.enableFloor = true;
        c.floorY = 0.0f;
        c.pinTopRow = s.preset == "curtain";
        c.enableLRA = c.pinTopRow;
        c.useNeon = false;  // keep the scalar path so replays do not depend on the SIMD backend
        sim_ = std::make_unique<mphys::Cloth3DSim>(c, mphys::Capsule3Df{});
        Rng r(s.seed);
        const double jit = s.param("seed_jitter");
        const float depth = float(c.rows - 1) * c.spacing;
        for (int i = 0; i < count(); ++i) {
            if (!movable(i)) continue;
            Vec3 p = pos(i);
            if (s.preset != "curtain") p.z -= 0.5 * depth;
            p.x += jit * r.sym();
            p.z += jit * r.sym();
            setPos(i, p);
        }
        if (s.preset == "drape") {
            mphys::ClothCollider3D col;
            col.type = mphys::ClothColliderType::Sphere;
            col.radius = float(s.lay("collider_radius"));
            col.ax = 0; col.ay = 1.6f - col.radius - 0.15f; col.az = 0;
            sim_->addCollider(col);
        }
    }
    int count() const override { return sim_->particles().count; }
    bool movable(int i) const override { return sim_->particles().invM[size_t(i)] > 0.0f; }
    Vec3 pos(int i) const override { auto& p = sim_->particles(); size_t k = size_t(i); return {p.px[k], p.py[k], p.pz[k]}; }
    Vec3 vel(int i) const override { auto& p = sim_->particles(); size_t k = size_t(i); return {p.vx[k], p.vy[k], p.vz[k]}; }
    void setPos(int i, Vec3 p) override { sim_->setVertexPosition(i, float(p.x), float(p.y), float(p.z)); }
    void setVel(int i, Vec3 v) override { sim_->setVertexVelocity(i, float(v.x), float(v.y), float(v.z)); }
    void step(double dt) override {
        if (gx_ != 0 || gz_ != 0)
            for (int i = 0; i < count(); ++i) if (movable(i)) setVel(i, vel(i) + Vec3{gx_, 0, gz_} * dt);
        sim_->step(float(dt));
    }
    Observation observe() override {
        Observation o;
        double pen = 0;
        for (int i = 0; i < count(); ++i) pen = std::max(pen, -pos(i).y);
        if (sim_->colliderCount() > 0) pen = std::max(pen, -sim_->minColliderClearance());
        o.penetration = pen;
        o.extra["max_stretch_pct"] = sim_->maxEdgeStretch() * 100.0;
        return o;
    }
    double score(const std::map<std::string, double>& m) const override {
        return clamp01(1.0 - m.at("max_stretch_pct") / 15.0) * clamp01(1.0 - m.at("max_penetration_m") / 0.05);
    }
private:
    std::unique_ptr<mphys::Cloth3DSim> sim_;
    double gx_, gz_;
};

void softDims(const GymSceneDesc& s, int& nx, int& ny, int& nz) {
    int r = int(s.lay("resolution"));
    nx = ny = nz = r;
    if (s.preset == "slab") ny = 1;
    if (s.preset == "beam") { ny = r * 2; nx = nz = std::max(1, r - 1); }
}

class SoftSim final : public Sim {
public:
    explicit SoftSim(const GymSceneDesc& s)
        : g_(V(s.gravity)), sub_(s.iparam("substeps")), it_(s.iparam("iterations")), damp_(s.param("damping")) {
        int nx, ny, nz;
        softDims(s, nx, ny, nz);
        auto mesh = mphys::makeTetCubeMesh(nx, ny, nz, s.lay("size"), {0, s.lay("drop_height"), 0}, s.lay("mass"));
        if (s.sparam("solver") == "vbd") vbd_ = std::make_unique<mphys::VBDTetSoftBody>(mesh);
        else xpbd_ = std::make_unique<mphys::XPBDTetSoftBody>(mesh, s.param("edge_compliance"), s.param("vol_compliance"));
        inv_ = mesh.invMass;
        Rng r(s.seed);
        const double jit = s.param("seed_jitter");
        for (auto& p : P()) { p.x += jit * r.sym(); p.z += jit * r.sym(); }
    }
    int count() const override { return int(inv_.size()); }
    bool movable(int i) const override { return inv_[size_t(i)] > 0; }
    Vec3 pos(int i) const override { return (xpbd_ ? xpbd_->positions() : vbd_->positions())[size_t(i)]; }
    Vec3 vel(int i) const override { return (xpbd_ ? xpbd_->velocities() : vbd_->velocities())[size_t(i)]; }
    void setPos(int i, Vec3 p) override { P()[size_t(i)] = p; }
    void setVel(int i, Vec3 v) override { Vv()[size_t(i)] = v; }
    void step(double dt) override {
        for (auto& v : Vv()) { v.x += g_.x * dt; v.z += g_.z * dt; }
        if (xpbd_) xpbd_->step(dt, sub_, it_, g_.y); else vbd_->step(dt, sub_, it_, g_.y);
        const double k = 1.0 / (1.0 + damp_ * dt);
        for (auto& v : Vv()) v = v * k;
    }
    Observation observe() override {
        Observation o;
        for (auto& p : P()) o.penetration = std::max(o.penetration, -p.y);
        const double vol = std::abs((xpbd_ ? xpbd_->totalVolumeRatio() : vbd_->totalVolumeRatio()) - 1.0) * 100.0;
        const double det = xpbd_ ? xpbd_->minTetDetF() : vbd_->minTetDetF();
        minDet_ = std::min(minDet_, det);
        o.extra["max_volume_error_pct"] = vol;
        o.extra["final_volume_error_pct"] = vol;
        o.extra["min_det_f"] = minDet_;
        return o;
    }
    double score(const std::map<std::string, double>& m) const override {
        if (m.at("min_det_f") <= 0) return 0;
        return clamp01(1.0 - m.at("max_volume_error_pct") / 35.0) * clamp01(1.0 - m.at("final_volume_error_pct") / 20.0);
    }
private:
    std::vector<Vec3>& P() { return xpbd_ ? xpbd_->mutablePositions() : vbd_->mutablePositions(); }
    std::vector<Vec3>& Vv() { return xpbd_ ? xpbd_->mutableVelocities() : vbd_->mutableVelocities(); }
    std::unique_ptr<mphys::XPBDTetSoftBody> xpbd_;
    std::unique_ptr<mphys::VBDTetSoftBody> vbd_;
    std::vector<double> inv_;
    Vec3 g_;
    int sub_, it_;
    double damp_;
    double minDet_ = 1e9;
};

class FluidSim final : public Sim {
public:
    explicit FluidSim(const GymSceneDesc& s) : gx_(s.gravity.x), sub_(s.iparam("substeps")) {
        mphys::Fluid2DConfig c;
        const std::string sv = s.sparam("solver");
        c.solver = sv == "wcsph" ? mphys::FluidSolverType::WCSPH : sv == "dfsph" ? mphys::FluidSolverType::DFSPH : mphys::FluidSolverType::PBF;
        c.domainWidth = s.lay("width");
        c.domainHeight = s.lay("height");
        c.gravityY = s.gravity.y;
        c.pbfIterations = s.iparam("iterations");
        c.dfsphMaxIters = std::max(1, s.iparam("iterations") * 3);
        c.xsphViscosity = s.param("viscosity");
        c.wcsphViscosity = s.param("viscosity") * 5.0;
        int cols = int(s.lay("cols")), rows = int(s.lay("rows"));
        sim_ = std::make_unique<mphys::Fluid2DSim>(c, cols, rows);
        const double sp = c.h * 0.52;
        double ox = 0, oy = 0;
        if (s.preset != "dam_break") ox = 0.5 * (c.domainWidth - cols * sp) - 0.08;
        if (s.preset == "drop") oy = std::max(0.0, c.domainHeight - rows * sp - 0.3);
        Rng r(s.seed);
        const double jit = s.param("seed_jitter");
        for (auto& p : sim_->mutableParticles()) {
            p.pos.x = std::clamp(p.pos.x + ox + jit * r.sym(), 0.02, c.domainWidth - 0.02);
            p.pos.y = std::clamp(p.pos.y + oy + jit * r.sym(), 0.02, c.domainHeight - 0.02);
            p.predPos = p.pos;
        }
    }
    int count() const override { return int(sim_->particles().size()); }
    bool movable(int) const override { return true; }
    Vec3 pos(int i) const override { auto& p = sim_->particles()[size_t(i)].pos; return {p.x, p.y, 0}; }
    Vec3 vel(int i) const override { auto& v = sim_->particles()[size_t(i)].vel; return {v.x, v.y, 0}; }
    void setPos(int i, Vec3 p) override {
        auto& q = sim_->mutableParticles()[size_t(i)];
        auto& c = sim_->config();
        q.pos = {std::clamp(p.x, 0.02, c.domainWidth - 0.02), std::clamp(p.y, 0.02, c.domainHeight - 0.02)};
        q.predPos = q.pos;
    }
    void setVel(int i, Vec3 v) override { sim_->mutableParticles()[size_t(i)].vel = {v.x, v.y}; }
    void step(double dt) override {
        const double h = dt / sub_;
        for (int k = 0; k < sub_; ++k) {
            if (gx_ != 0) for (auto& p : sim_->mutableParticles()) p.vel.x += gx_ * h;
            sim_->step(h);
        }
    }
    Observation observe() override {
        Observation o;
        auto& c = sim_->config();
        for (auto& p : sim_->particles())
            o.penetration = std::max({o.penetration, -p.pos.x, -p.pos.y, p.pos.x - c.domainWidth, p.pos.y - c.domainHeight});
        const double e = sim_->avgPositiveDensityError();
        sum_ += e; ++n_;
        o.extra["final_density_error"] = e;
        o.extra["avg_density_error"] = sum_ / n_;
        o.ok = !sim_->hasNaN();
        return o;
    }
    double score(const std::map<std::string, double>& m) const override {
        return clamp01(1.0 - m.at("final_density_error") / 0.15) * clamp01(1.0 - m.at("max_penetration_m") / 0.05);
    }
private:
    std::unique_ptr<mphys::Fluid2DSim> sim_;
    double gx_;
    int sub_;
    double sum_ = 0;
    int n_ = 0;
};

std::unique_ptr<Sim> makeSim(const GymSceneDesc& s) {
    if (s.type == "rigid2d") return std::make_unique<RigidSim>(s);
    if (s.type == "cloth") return std::make_unique<ClothSim>(s);
    if (s.type == "softbody") return std::make_unique<SoftSim>(s);
    return std::make_unique<FluidSim>(s);
}

FrameHash hashState(int step, const std::vector<double>& st, double quantum, std::vector<double> summary) {
    Fnv q, e;
    for (double v : st) {
        int64_t qi;
        if (!std::isfinite(v)) qi = INT64_MIN;
        else {
            double t = std::round(v / quantum);
            qi = int64_t(std::clamp(t, -9.0e18, 9.0e18));
        }
        q.add(uint64_t(qi));
        uint64_t bits;
        double c = v == 0.0 ? 0.0 : v;
        std::memcpy(&bits, &c, sizeof bits);
        e.add(bits);
    }
    return {step, q.h, e.h, std::move(summary)};
}

double p95(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(std::ceil(0.95 * double(v.size()))) - 1)];
}

void checkThresholds(RunResult& r) {
    for (auto& kv : r.scene.thresholds) {
        auto it = r.metrics.find(kv.first);
        if (it == r.metrics.end()) { r.violations.push_back(kv.first + ": metric not reported"); continue; }
        double v = it->second;
        if (!std::isfinite(v)) { r.violations.push_back(kv.first + ": not finite"); continue; }
        if (kv.second.hasMin && v < kv.second.min) r.violations.push_back(kv.first + " = " + fmt(v) + " < min " + fmt(kv.second.min));
        if (kv.second.hasMax && v > kv.second.max) r.violations.push_back(kv.first + " = " + fmt(v) + " > max " + fmt(kv.second.max));
    }
    r.passed = r.finite && r.metrics["stable"] > 0.5 && r.violations.empty();
}

RunResult runLegacy(const GymSceneDesc& s, const RunOptions& o) {
    RunResult r;
    r.scene = s;
    r.quantum = o.quantum;
    Json cfg = jo(), p = jo();
    cfg.set("scene", js(s.gymScene));
    for (auto& kv : s.numParams) p.set(kv.first, jn(kv.second));
    for (auto& kv : s.strParams) p.set(kv.first, js(kv.second));
    cfg.set("params", p);
    std::string header;
    std::vector<std::string> rows;
    Json rep;
    auto t0 = std::chrono::steady_clock::now();
    try { rep = evaluateConfigWithTrajectory(cfg, header, rows); }
    catch (const std::runtime_error& e) { throw GymV2Error(std::string("scene.params: ") + e.what()); }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto& m = r.metrics;
    for (auto& n : metricNames("gym")) m[n] = 0;
    const Json& lm = *rep.find("metrics");
    for (auto& kv : lm.members()) {
        if (kv.second.isBool()) m[kv.first] = kv.second.asBool() ? 1 : 0;
        else if (kv.second.isNumber() && !isTimingMetric(kv.first)) m[kv.first] = kv.second.asNumber();
    }
    m["score"] = rep.find("score")->asNumber();
    if (!lm.has("stable")) m["stable"] = rep.find("passed")->asBool() ? 1 : 0;
    if (!lm.has("max_penetration_m")) {
        if (auto* c = lm.find("min_capsule_clearance_m")) m["max_penetration_m"] = std::max(0.0, -c->asNumber());
    }
    if (auto* c = lm.find("kinetic_energy")) m["final_energy"] = c->asNumber();
    if (auto* c = lm.find("peak_kinetic_energy")) m["peak_energy"] = c->asNumber();
    if (auto* c = lm.find("tail_vel_variance")) m["jitter"] = std::sqrt(std::max(0.0, c->asNumber()));
    m["finite"] = 1;
    m["energy_ratio"] = 1;
    const int n = std::max(1, int(rows.size()));
    m["step_time_ms"] = ms / n;
    m["step_time_p95_ms"] = ms / n;
    r.interval = o.interval > 0 ? o.interval : std::max(1, n / 120);
    if (o.recordFrames) {
        for (size_t i = 0; i < rows.size(); ++i) {
            if (int(i) % r.interval != 0 && i + 1 != rows.size()) continue;
            std::vector<double> st;
            std::stringstream ss(rows[i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) st.push_back(std::strtod(tok.c_str(), nullptr));
            std::vector<double> sum(st.begin() + std::min<size_t>(2, st.size()), st.end());
            if (sum.size() > 4) sum.resize(4);
            r.frames.push_back(hashState(int(i), st, o.quantum, sum));
        }
        if (rows.empty()) {
            std::vector<double> st;
            for (auto& kv : m) if (!isTimingMetric(kv.first)) st.push_back(kv.second);
            r.frames.push_back(hashState(0, st, o.quantum, {m["score"]}));
        }
    }
    r.entities = int(rows.size());
    checkThresholds(r);
    r.passed = r.passed && rep.find("passed")->asBool();
    return r;
}
}  // namespace

namespace detail {
std::vector<std::string> entityIds(const GymSceneDesc& s) {
    std::vector<std::string> ids;
    if (s.type == "rigid2d") { for (auto& b : rigidLayout(s)) ids.push_back(b.id); return ids; }
    int n = 0;
    if (s.type == "cloth" || s.type == "fluid") n = int(s.lay("rows") * s.lay("cols"));
    if (s.type == "softbody") { int x, y, z; softDims(s, x, y, z); n = (x + 1) * (y + 1) * (z + 1); }
    for (int i = 0; i < n; ++i) ids.push_back(std::to_string(i));
    return ids;
}

int resolveTarget(const GymSceneDesc& s, const std::string& t) {
    if (t == "all") return -1;
    auto ids = entityIds(s);
    if (t == "auto") {
        if (ids.empty()) return -2;
        if (s.type == "rigid2d") {
            auto L = rigidLayout(s);
            for (int i = int(L.size()) - 1; i >= 0; --i) if (!L[size_t(i)].isStatic) return i;
            return -2;
        }
        return int(ids.size()) / 2;
    }
    for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == t) return int(i);
    if (!t.empty() && t.size() < 9 && std::all_of(t.begin(), t.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        int i = std::atoi(t.c_str());
        if (i < int(ids.size())) return i;
    }
    return -2;
}

Json framesToJson(const std::vector<FrameHash>& f) {
    Json a = ja();
    for (auto& x : f) {
        Json j = jo();
        j.set("step", jn(x.step));
        j.set("hash", js(hex64(x.hash)));
        j.set("exact", js(hex64(x.exact)));
        Json sm = ja();
        for (double v : x.summary) sm.push(jn(std::isfinite(v) ? v : 0.0));
        j.set("summary", sm);
        a.push(j);
    }
    return a;
}

std::vector<FrameHash> framesFromJson(const Json& j) {
    if (!j.isArray()) throw GymV2Error("frames: expected an array");
    std::vector<FrameHash> out;
    auto hx = [](const Json* v) -> uint64_t {
        if (!v || !v->isString() || v->asString().size() != 16) throw GymV2Error("frames: malformed hash");
        char* end = nullptr;
        unsigned long long u = std::strtoull(v->asString().c_str(), &end, 16);
        if (*end) throw GymV2Error("frames: malformed hash");
        return u;
    };
    for (auto& x : j.items()) {
        FrameHash f;
        const Json* st = x.find("step");
        if (!st || !st->isNumber()) throw GymV2Error("frames: missing step");
        f.step = int(st->asNumber());
        f.hash = hx(x.find("hash"));
        f.exact = hx(x.find("exact"));
        if (const Json* sm = x.find("summary")) for (auto& v : sm->items()) f.summary.push_back(v.asNumber());
        out.push_back(f);
    }
    return out;
}

std::map<std::string, double> metricsFromJson(const Json& j) {
    if (!j.isObject()) throw GymV2Error("metrics: expected an object");
    std::map<std::string, double> m;
    for (auto& kv : j.members()) {
        if (kv.second.isNumber()) m[kv.first] = kv.second.asNumber();
        else if (kv.second.isBool()) m[kv.first] = kv.second.asBool() ? 1 : 0;
        else if (kv.second.isNull()) m[kv.first] = std::nan("");
    }
    return m;
}
}  // namespace detail

std::string hex64(uint64_t v) {
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
    return b;
}

bool isTimingMetric(const std::string& n) {
    return n.find("step_time") != std::string::npos || n.find("wall_ms") != std::string::npos ||
           n.find("micros") != std::string::npos || n.find("_ms") != std::string::npos || n.find("elapsed") != std::string::npos;
}

int metricDirection(const std::string& n) {
    static const std::set<std::string> higher{"score", "finite", "stable", "min_det_f", "divergence_decay_ratio",
                                              "min_capsule_clearance_m", "inside_domain"};
    if (higher.count(n)) return 1;
    if (isTimingMetric(n)) return -1;
    for (const char* k : {"penetration", "jitter", "energy", "speed", "drift", "stretch", "error", "err", "variance",
                          "drop", "deformation", "flips", "divergence", "div"})
        if (n.find(k) != std::string::npos) return -1;
    return 0;
}

RunResult runScene(const GymSceneDesc& s, const RunOptions& o) {
    if (s.type == "gym") return runLegacy(s, o);
    RunResult r;
    r.scene = s;
    r.quantum = o.quantum;
    r.interval = o.interval > 0 ? o.interval : std::max(1, s.steps / 120);
    auto sim = makeSim(s);
    const int n = sim->count();
    r.entities = n;
    const Vec3 g = V(s.gravity);

    auto centroidAndKe = [&](Vec3& c, double& ke, double& vmax) {
        c = {}; ke = 0; vmax = 0;
        int k = 0;
        for (int i = 0; i < n; ++i) {
            if (!sim->movable(i)) continue;
            c += sim->pos(i);
            double v2 = sim->vel(i).lenSq();
            ke += 0.5 * v2;
            vmax = std::max(vmax, std::sqrt(v2));
            ++k;
        }
        if (k) { c = c / double(k); ke /= k; }
    };
    auto capture = [&](int step) {
        if (!o.recordFrames) return;
        std::vector<double> st;
        st.reserve(size_t(n) * 6);
        for (int i = 0; i < n; ++i) {
            Vec3 p = sim->pos(i), v = sim->vel(i);
            st.insert(st.end(), {p.x, p.y, p.z, v.x, v.y, v.z});
        }
        sim->extraState(st);
        Vec3 c; double ke, vm;
        centroidAndKe(c, ke, vm);
        r.frames.push_back(hashState(step, st, o.quantum, {c.x, c.y, c.z, ke}));
    };
    // Specific mechanical energy relative to the origin.
    auto mech = [&]() {
        double e = 0; int k = 0;
        for (int i = 0; i < n; ++i) {
            if (!sim->movable(i)) continue;
            e += 0.5 * sim->vel(i).lenSq() - g.dot(sim->pos(i));
            ++k;
        }
        return k ? e / k : 0.0;
    };

    std::vector<int> targets;
    for (auto& e : s.events) targets.push_back(resolveTarget(s, e.target));
    auto affected = [&](size_t ei) {
        std::vector<int> out;
        int t = targets[ei];
        const GymEvent& e = s.events[ei];
        if (t < 0) { for (int i = 0; i < n; ++i) if (sim->movable(i)) out.push_back(i); return out; }
        if (e.radius > 0) {
            Vec3 c = sim->pos(t);
            for (int i = 0; i < n; ++i) if (sim->movable(i) && (sim->pos(i) - c).len() <= e.radius) out.push_back(i);
            return out;
        }
        if (sim->movable(t)) out.push_back(t);
        return out;
    };

    capture(0);
    double budget = mech();
    const double e0 = budget;
    double worstGain = 0;
    double maxPen = 0, peakKe = 0, maxSpeed = 0;
    std::map<std::string, double> extra;
    std::vector<double> times, dv;
    std::vector<Vec3> prevV(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) prevV[size_t(i)] = sim->vel(i);
    bool finite = true;

    for (int f = 0; f < s.steps; ++f) {
        const double before = mech();
        bool touched = false;
        for (size_t ei = 0; ei < s.events.size(); ++ei) {
            const GymEvent& e = s.events[ei];
            if (f < e.step || f >= e.step + e.duration) continue;
            touched = true;
            auto ids = affected(ei);
            if (ids.empty()) continue;
            Vec3 anchor = targets[ei] >= 0 ? sim->pos(targets[ei]) : Vec3{};
            if (targets[ei] < 0) { for (int i : ids) anchor += sim->pos(i); anchor = anchor / double(ids.size()); }
            for (int i : ids) {
                if (e.type == "impulse") sim->setVel(i, sim->vel(i) + V(e.vector));
                else if (e.type == "wind") sim->setVel(i, sim->vel(i) + V(e.vector) * s.dt);
                else if (e.type == "drag") {
                    Vec3 want = (V(e.position) - anchor) / s.dt;
                    double sp = want.len();
                    if (sp > 20.0) want = want * (20.0 / sp);
                    Vec3 v = sim->vel(i);
                    sim->setVel(i, v + (want - v) * e.stiffness);
                } else if (e.type == "drop") {
                    sim->setPos(i, sim->pos(i) + (V(e.position) - anchor));
                    sim->setVel(i, V(e.vector));
                }
            }
        }
        if (touched) budget += std::max(0.0, mech() - before);

        auto t0 = std::chrono::steady_clock::now();
        sim->step(s.dt);
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

        double acc = 0; int k = 0;
        for (int i = 0; i < n; ++i) {
            Vec3 p = sim->pos(i), v = sim->vel(i);
            if (!std::isfinite(p.x + p.y + p.z + v.x + v.y + v.z)) { finite = false; break; }
            if (sim->movable(i)) { acc += (v - prevV[size_t(i)]).lenSq(); ++k; }
            prevV[size_t(i)] = v;
        }
        if (!finite) break;
        Observation ob = sim->observe();
        if (!ob.ok || !std::isfinite(ob.penetration)) { finite = false; break; }
        for (auto& kv : ob.extra) {
            if (!std::isfinite(kv.second)) { finite = false; break; }
            bool last = kv.first.rfind("final_", 0) == 0 || kv.first.rfind("avg_", 0) == 0 || kv.first == "min_det_f";
            auto it = extra.find(kv.first);
            if (it == extra.end() || last) extra[kv.first] = kv.second;
            else it->second = std::max(it->second, kv.second);
        }
        if (!finite) break;
        dv.push_back(k ? acc / k : 0.0);
        maxPen = std::max(maxPen, ob.penetration);
        Vec3 c; double ke, vm;
        centroidAndKe(c, ke, vm);
        peakKe = std::max(peakKe, ke);
        maxSpeed = std::max(maxSpeed, vm);
        worstGain = std::max(worstGain, mech() - budget);
        if ((f + 1) % r.interval == 0 || f + 1 == s.steps) capture(f + 1);
    }

    auto& m = r.metrics;
    for (auto& nm : metricNames(s.type)) m[nm] = 0;
    for (auto& kv : extra) m[kv.first] = kv.second;
    double jit = 0;
    if (!dv.empty()) {
        size_t st = dv.size() - std::max<size_t>(1, dv.size() * 3 / 10);
        for (size_t i = st; i < dv.size(); ++i) jit += dv[i];
        jit = std::sqrt(jit / double(dv.size() - st));
    }
    Vec3 c; double ke = 0, vm = 0;
    if (finite) centroidAndKe(c, ke, vm);
    // Energy gain beyond what the initial state and scripted inputs supplied, relative to a 1 m drop.
    const double scale = std::max(g.len(), 1.0) + std::max(0.0, budget - e0);
    m["finite"] = finite ? 1 : 0;
    m["max_penetration_m"] = maxPen;
    m["jitter"] = jit;
    m["peak_energy"] = peakKe;
    m["final_energy"] = ke;
    m["max_speed"] = maxSpeed;
    m["energy_ratio"] = 1.0 + worstGain / scale;
    bool stable = finite && maxSpeed < 100.0 && m["energy_ratio"] < 3.0;
    if (s.type == "softbody" && m["min_det_f"] <= 0) stable = false;
    m["stable"] = stable ? 1 : 0;
    double tot = 0;
    for (double t : times) tot += t;
    m["step_time_ms"] = times.empty() ? 0 : tot / double(times.size());
    m["step_time_p95_ms"] = p95(times);
    m["score"] = stable ? sim->score(m) : 0.0;
    r.finite = finite;
    checkThresholds(r);
    return r;
}

Json metricsToJson(const std::map<std::string, double>& m) {
    Json j = jo();
    for (auto& kv : m) j.set(kv.first, jn(kv.second));
    return j;
}

Json runToJson(const RunResult& r, const std::string& command) {
    Json j = jo();
    j.set("tool", js("physics_gym"));
    j.set("command", js(command));
    j.set("kind", js("mphys.gym.run/v1"));
    j.set("ok", jb(true));
    j.set("name", js(r.scene.name));
    j.set("type", js(r.scene.type));
    j.set("passed", jb(r.passed));
    j.set("finite", jb(r.finite));
    j.set("score", jn(r.metrics.at("score")));
    j.set("entities", jn(r.entities));
    j.set("scene", sceneToJson(r.scene));
    j.set("metrics", metricsToJson(r.metrics));
    j.set("violations", jstrs(r.violations));
    Json h = jo();
    h.set("algorithm", js("fnv1a64"));
    h.set("quantum", jn(r.quantum));
    h.set("interval", jn(r.interval));
    j.set("hashing", h);
    j.set("frames", framesToJson(r.frames));
    j.set("final_hash", js(r.frames.empty() ? "" : hex64(r.frames.back().hash)));
    return j;
}

}  // namespace v2
}  // namespace mphys_gym
