#include "mphys/business_cases.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mphys {

namespace {

constexpr double kG = 9.81;

bool fin(const Vec2& v) { return std::isfinite(v.x) && std::isfinite(v.y); }
bool fin(const Vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

struct Hasher {
    uint64_t h = 1469598103934665603ULL;
    void bytes(const void* p, size_t n) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    }
    void add(double v) { bytes(&v, sizeof v); }
    void add(float v) { bytes(&v, sizeof v); }
    void add(const Vec2& v) { add(v.x); add(v.y); }
    void add(const Vec3& v) { add(v.x); add(v.y); add(v.z); }
    void add(const Quat& q) { add(q.w); add(q.x); add(q.y); add(q.z); }
};

Vec2 clampLen(const Vec2& v, double m) { const double l = v.len(); return l > m ? v * (m / l) : v; }
Vec3 clampLen(const Vec3& v, double m) { const double l = v.len(); return l > m ? v * (m / l) : v; }
double smooth(double u) { u = clampVal(u, 0.0, 1.0); return u * u * (3.0 - 2.0 * u); }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    double next() { s = physicsEventMix64(s); return static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0); }
    double range(double a, double b) { return a + (b - a) * next(); }
};

Vec3 v3(const Vec2& p, double z = 0.0) { return {p.x, p.y, z}; }
float fl(double v) { return static_cast<float>(v); }

} // namespace

const char* businessCaseName(BusinessCaseKind kind) {
    switch (kind) {
    case BusinessCaseKind::AcrylicQuicksandLiquid: return "acrylic_quicksand_liquid";
    case BusinessCaseKind::SquishyPetGummy: return "squishy_pet_gummy";
    case BusinessCaseKind::ClothRibbonCharm: return "cloth_ribbon_charm";
    case BusinessCaseKind::MultiRigidStackFling: return "multi_rigid_stack_fling";
    case BusinessCaseKind::WaterDropletWaveTouch: return "water_droplet_wave_touch";
    }
    return "unknown";
}

void BusinessCase::resetCommon() {
    m_ = BusinessCaseMetrics{};
    events_.reset();
    gravity_ = {0.0, -kG};
    touching_ = false;
    touch_ = touchStart_ = lastTouch_ = pointerVel_ = {0, 0};
    touchTime_ = 0.0;
    lastDt_ = 1.0 / 60.0;
    gust_ = {0, 0, 0};
    gustTime_ = 0.0;
    shakeCount_ = 0;
}

void BusinessCase::trackPointer(double dt) {
    const Vec2 inst = (touch_ - lastTouch_) / dt;
    pointerVel_ = pointerVel_ * 0.5 + inst * 0.5;
    lastTouch_ = touch_;
}

void BusinessCase::step(double dt) {
    if (!std::isfinite(dt) || dt <= 0.0) return;
    dt = std::min(dt, 1.0 / 20.0);
    lastDt_ = dt;
    ++m_.frame;
    m_.time += dt;
    if (touching_) { trackPointer(dt); touchTime_ += dt; }
    if (gustTime_ > 0.0) {
        gustTime_ = std::max(0.0, gustTime_ - dt);
        gust_ = gustTime_ > 0.0 ? gust_ * std::exp(-2.5 * dt) : Vec3{0, 0, 0};
    }
    m_.gravity = gravity_;
    advance(dt);
    m_.eventCount = events_.totalEmitted();
}

bool BusinessCase::setTiltGravity(double gx, double gy) {
    if (!std::isfinite(gx) || !std::isfinite(gy)) return false;
    gravity_ = clampLen(Vec2{gx, gy}, 2.0 * kG);
    m_.gravity = gravity_;
    onTilt();
    ++m_.interactionCount;
    return true;
}

bool BusinessCase::shake(double ax, double ay, double az) {
    Vec3 a{ax, ay, az};
    if (!fin(a) || a.lenSq() < 1e-12) return false;
    a = clampLen(a, 60.0);
    ++shakeCount_;
    const bool ok = onShake(a);
    if (ok) ++m_.interactionCount;
    return ok;
}

bool BusinessCase::touchDown(double x, double y) {
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    if (touching_) touchUp();
    touch_ = touchStart_ = lastTouch_ = {x, y};
    pointerVel_ = {0, 0};
    touchTime_ = 0.0;
    touching_ = onTouchDown(touch_);
    if (touching_) ++m_.interactionCount;
    return touching_;
}

bool BusinessCase::touchMove(double x, double y) {
    if (!touching_ || !std::isfinite(x) || !std::isfinite(y)) return false;
    touch_ = {x, y};
    onTouchMove(touch_);
    return true;
}

bool BusinessCase::touchUp() {
    if (!touching_) return false;
    if ((touch_ - lastTouch_).lenSq() > 0.0) trackPointer(lastDt_);
    onTouchUp();
    touching_ = false;
    ++m_.interactionCount;
    return true;
}

bool BusinessCase::poke(double x, double y, double strength) {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(strength) || strength <= 0.0) return false;
    const bool ok = onPoke({x, y}, std::min(strength, 3.0));
    if (ok) ++m_.interactionCount;
    return ok;
}

bool BusinessCase::pinch(double x0, double y0, double x1, double y1, double strength) {
    const Vec2 a{x0, y0}, b{x1, y1};
    if (!fin(a) || !fin(b) || !std::isfinite(strength) || strength <= 0.0) return false;
    const bool ok = onPinch(a, b, std::min(strength, 3.0));
    if (ok) ++m_.interactionCount;
    return ok;
}

bool BusinessCase::windGust(double wx, double wy, double wz) {
    Vec3 w{wx, wy, wz};
    if (!fin(w)) return false;
    w = clampLen(w, 15.0);
    gust_ = w;
    gustTime_ = w.lenSq() > 0.0 ? 2.0 : 0.0;
    const bool ok = onWind(w);
    if (ok) ++m_.interactionCount;
    return ok;
}

void BusinessCase::snapshot(BusinessCaseSnapshot& out) const {
    out.kind = kind();
    out.is3D = false;
    out.cornerRadius = 0.0;
    out.particles.clear();
    out.bodies.clear();
    out.meshes.clear();
    out.chains.clear();
    out.grid.cols = out.grid.rows = 0;
    out.grid.values.clear();
    out.touching = touching_;
    out.touchPoint = v3(touch_);
    fillSnapshot(out);
    out.metrics = m_;
}

void BusinessCase::setEnergy(double ke, double vmax) {
    m_.kineticEnergy = ke;
    m_.peakKineticEnergy = std::max(m_.peakKineticEnergy, ke);
    m_.maxSpeed = vmax;
    if (!std::isfinite(ke) || !std::isfinite(vmax)) m_.finite = false;
}

void BusinessCase::emitContact(int a, int b, const Vec3& p, const Vec3& n, double speed, double impulse, double radius) {
    PhysicsEvent e;
    e.time = m_.time;
    e.type = PhysicsEventType::ContactBegin;
    e.intensity = speed;
    e.x = p.x; e.y = p.y;
    e.bodyA = a; e.bodyB = b;
    e.stepId = static_cast<uint64_t>(m_.frame);
    e.incident_a = static_cast<uint64_t>(a);
    e.incident_b = b < 0 ? kNoIncidentBody : static_cast<uint64_t>(b);
    e.normal[0] = n.x; e.normal[1] = n.y; e.normal[2] = n.z;
    e.position[0] = p.x; e.position[1] = p.y; e.position[2] = p.z;
    e.closingSpeed = speed;
    e.impulse = impulse;
    e.rimRadius = radius;
    generateRimSites(e, events_.config().rimSamples);
    if (events_.size() == events_.capacity()) events_.discard(1);
    events_.push(e);
}

// ============================================================================
// Case 1
// ============================================================================
AcrylicQuicksandLiquidCase::AcrylicQuicksandLiquidCase(const AcrylicQuicksandConfig& cfg) : cfg_(cfg) { reset(); }

double AcrylicQuicksandLiquidCase::wallDistance(const Vec2& p, Vec2* normal) const {
    const double r = std::min(cfg_.cornerRadius, 0.5 * std::min(cfg_.width, cfg_.height));
    const Vec2 c{0.5 * cfg_.width, 0.5 * cfg_.height};
    const Vec2 d = p - c;
    const Vec2 inner{0.5 * cfg_.width - r, 0.5 * cfg_.height - r};
    const Vec2 q{std::abs(d.x) - inner.x, std::abs(d.y) - inner.y};
    const Vec2 o{std::max(q.x, 0.0), std::max(q.y, 0.0)};
    const double ol = o.len();
    const double sd = ol + std::min(std::max(q.x, q.y), 0.0) - r;
    if (normal) {
        Vec2 n;
        if (ol > 1e-12) n = o / ol;
        else n = q.x > q.y ? Vec2{1, 0} : Vec2{0, 1};
        *normal = {d.x < 0 ? -n.x : n.x, d.y < 0 ? -n.y : n.y};
    }
    return sd;
}

bool AcrylicQuicksandLiquidCase::contain(Vec2& p, Vec2& v, double r, double restitution) const {
    Vec2 n;
    const double sd = wallDistance(p, &n) + r;
    if (sd <= 0.0) return false;
    p -= n * sd;
    const double vn = v.dot(n);
    if (vn > 0.0) v -= n * ((1.0 + restitution) * vn);
    return true;
}

void AcrylicQuicksandLiquidCase::reset() {
    resetCommon();
    const int cols = std::max(4, cfg_.liquidCols), rows = std::max(3, cfg_.liquidRows);
    Fluid2DConfig fc;
    fc.solver = FluidSolverType::PBF;
    fc.domainWidth = cfg_.width;
    fc.domainHeight = cfg_.height;
    const double spacing = (cfg_.width - 0.04) / cols;
    fc.h = spacing / 0.52;
    fc.gravityY = 0.0; // gravity is applied here so it can follow device tilt
    fc.pbfIterations = 4;
    fc.xsphViscosity = 0.06;
    fc.vorticityEps = 0.0;
    liquid_ = std::make_unique<Fluid2DSim>(fc, cols, rows);
    auto& ps = liquid_->mutableParticles();
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            auto& p = ps[static_cast<size_t>(r * cols + c)];
            p.pos = {0.02 + (c + 0.5) * spacing, 0.02 + (r + 0.5) * spacing};
            contain(p.pos, p.vel, 0.02, 0.0);
            p.predPos = p.pos;
        }

    Rng rng(0xA11CE5ULL);
    sand_.assign(static_cast<size_t>(std::max(1, cfg_.sandGrains)), SandGrain{});
    const double fill = 0.02 + rows * spacing;
    for (auto& g : sand_) {
        g.radius = rng.range(0.006, 0.011);
        g.pos = {rng.range(0.05, cfg_.width - 0.05), rng.range(0.04, fill * 0.9)};
        g.phase = rng.range(0.0, 2 * kPi);
        g.density = rng.range(0.7, 1.3);
        contain(g.pos, g.vel, g.radius, 0.0);
    }

    Metaball2DConfig mc;
    mc.gridWidth = 40;
    mc.gridHeight = static_cast<int>(std::lround(40 * cfg_.height / cfg_.width));
    mc.originX = 0; mc.originY = 0;
    mc.worldWidth = cfg_.width; mc.worldHeight = cfg_.height;
    mc.topRowFirst = false;
    mc.supportScale = 1.8;
    mc.isoThreshold = 0.45;
    field_.configure(mc);
    field_.reserve(static_cast<int>(ps.size()));
    blobs_.assign(ps.size(), MetaballBlob2D{});
    for (auto& b : blobs_) b.radius = spacing * 0.95;
    flow_.assign(kGx * kGy, Vec2{0, 0});
    flowW_.assign(kGx * kGy, 0.0);
    swirlTime_ = 0.0;
    measure();
}

void AcrylicQuicksandLiquidCase::swirl(const Vec2& c, double radius, double speed) {
    auto apply = [&](const Vec2& p, Vec2& v, double k) {
        const Vec2 d = p - c;
        const double l = d.len();
        if (l >= radius || l < 1e-9) return;
        const double w = 1.0 - l / radius;
        const Vec2 t = (d / l).perp();
        v += (t * speed - v) * (k * w);
    };
    for (auto& p : liquid_->mutableParticles()) apply(p.pos, p.vel, 0.5);
    for (auto& g : sand_) {
        if ((g.pos - c).lenSq() < radius * radius) g.settled = false;
        apply(g.pos, g.vel, 0.8);
    }
}

void AcrylicQuicksandLiquidCase::advance(double dt) {
    auto& ps = liquid_->mutableParticles();
    const double damp = std::exp(-cfg_.liquidDamping * dt);
    for (auto& p : ps) {
        p.vel += gravity_ * dt;
        p.vel = clampLen(p.vel * damp, 4.0);
    }
    if (touching_) {
        swirl(touch_, 0.22, 0.9);
        for (auto& p : ps) {
            const double l = (p.pos - touch_).len();
            if (l < 0.18) p.vel += (clampLen(pointerVel_, 2.0) - p.vel) * (0.15 * (1.0 - l / 0.18));
        }
    }
    if (swirlTime_ > 0.0) {
        swirlTime_ -= dt;
        swirl(swirlAt_, 0.25, swirlSpeed_);
    }
    if (gustTime_ > 0.0)
        for (auto& p : ps) p.vel += Vec2{gust_.x, gust_.y} * (0.4 * dt);

    liquid_->step(dt);
    for (auto& p : ps) {
        contain(p.pos, p.vel, 0.02, 0.1);
        p.predPos = p.pos;
    }

    // Splat liquid velocity onto a coarse grid.
    std::fill(flow_.begin(), flow_.end(), Vec2{0, 0});
    std::fill(flowW_.begin(), flowW_.end(), 0.0);
    const double sx = kGx / cfg_.width, sy = kGy / cfg_.height;
    for (const auto& p : ps) {
        const int ix = std::clamp(static_cast<int>(p.pos.x * sx), 0, kGx - 1);
        const int iy = std::clamp(static_cast<int>(p.pos.y * sy), 0, kGy - 1);
        const size_t k = static_cast<size_t>(iy * kGx + ix);
        flow_[k] += p.vel;
        flowW_[k] += 1.0;
    }
    for (size_t k = 0; k < flow_.size(); ++k) if (flowW_[k] > 0) flow_[k] = flow_[k] / flowW_[k];

    const double gl = gravity_.len();
    const Vec2 gdir = gl > 1e-9 ? gravity_ / gl : Vec2{0, 0};
    for (auto& g : sand_) {
        const int ix = std::clamp(static_cast<int>(g.pos.x * sx), 0, kGx - 1);
        const int iy = std::clamp(static_cast<int>(g.pos.y * sy), 0, kGy - 1);
        Vec2 flow{0, 0};
        double wsum = 0;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int x = ix + dx, y = iy + dy;
                if (x < 0 || y < 0 || x >= kGx || y >= kGy) continue;
                const size_t k = static_cast<size_t>(y * kGx + x);
                const double w = flowW_[k] * (dx == 0 && dy == 0 ? 2.0 : 1.0);
                flow += flow_[k] * w;
                wsum += w;
            }
        const bool wet = wsum > 0.5;
        if (wet) {
            flow = flow / wsum;
            // Stokes-like relaxation toward the liquid flow plus a buoyant settling drift.
            const Vec2 drift = gdir * (cfg_.sandSettleSpeed * g.density * (gl / kG));
            const Vec2 flutter = gdir.perp() * (0.015 * std::sin(1.7 * m_.time + g.phase));
            const Vec2 target = flow + drift + flutter;
            g.vel += (target - g.vel) * (1.0 - std::exp(-cfg_.sandDrag * dt));
        } else {
            g.vel += gravity_ * dt;
        }
        g.vel = clampLen(g.vel, 3.0);
        g.pos += g.vel * dt;
        Vec2 n;
        const double sd = wallDistance(g.pos, &n) + g.radius;
        if (sd > -0.004) {
            contain(g.pos, g.vel, g.radius, 0.0);
            const bool floor = n.dot(gdir) > 0.3;
            // Friction along the wall; grains resting on the low side settle.
            const Vec2 t = g.vel - n * g.vel.dot(n);
            g.vel -= t * (1.0 - std::exp(-(floor ? 3.0 : 1.0) * dt));
            g.settled = floor && g.vel.len() < 0.08;
        } else {
            g.settled = false;
        }
    }
    measure();
}

void AcrylicQuicksandLiquidCase::measure() {
    const auto& ps = liquid_->particles();
    const double lm = 0.002;
    Vec2 lc{0, 0}, sc{0, 0};
    double lk = 0, sk = 0, vmax = 0;
    int oob = 0, settled = 0;
    bool ok = true;
    for (size_t i = 0; i < ps.size(); ++i) {
        const auto& p = ps[i];
        ok = ok && fin(p.pos) && fin(p.vel);
        lc += p.pos;
        lk += 0.5 * lm * p.vel.lenSq();
        vmax = std::max(vmax, p.vel.len());
        if (wallDistance(p.pos) > 1e-6) ++oob;
        blobs_[i].x = p.pos.x;
        blobs_[i].y = p.pos.y;
    }
    for (const auto& g : sand_) {
        ok = ok && fin(g.pos) && fin(g.vel);
        sc += g.pos;
        sk += 0.5 * 0.0002 * g.vel.lenSq();
        vmax = std::max(vmax, g.vel.len());
        if (wallDistance(g.pos) > 1e-6) ++oob;
        if (g.settled) ++settled;
    }
    field_.update(blobs_.data(), static_cast<int>(blobs_.size()));
    m_.finite = m_.finite && ok;
    m_.liquidCenter = lc / static_cast<double>(ps.size());
    m_.sandCenter = sc / static_cast<double>(sand_.size());
    m_.liquidKineticEnergy = lk;
    m_.sandKineticEnergy = sk;
    m_.sandSettledFraction = static_cast<double>(settled) / static_cast<double>(sand_.size());
    m_.liquidCoverage = field_.stats().coveredCells;
    m_.outOfBounds = std::max(m_.outOfBounds, oob);
    setEnergy(lk + sk, vmax);
}

bool AcrylicQuicksandLiquidCase::onShake(const Vec3& a) {
    const double mag = std::min(a.len(), 40.0);
    const Vec2 up = gravity_.lenSq() > 1e-9 ? -gravity_.normalized() : Vec2{0, 1};
    Vec2 dir{a.x, a.y};
    dir = dir.lenSq() > 1e-9 ? dir.normalized() : up;
    Rng rng(0x5EEDULL + shakeCount_);
    const double s = std::min(2.0, 0.06 * mag);
    for (auto& p : liquid_->mutableParticles())
        p.vel += (dir * 0.5 + up * 0.5) * (s * rng.range(0.6, 1.2)) + Vec2{rng.range(-0.3, 0.3), rng.range(-0.3, 0.3)} * s;
    for (auto& g : sand_) {
        g.settled = false;
        g.vel += up * (1.4 * s * rng.range(0.6, 1.4)) + dir * (0.5 * s) + Vec2{rng.range(-0.4, 0.4), rng.range(-0.2, 0.4)} * s;
        g.pos += up * (0.02 * s);
        contain(g.pos, g.vel, g.radius, 0.0);
    }
    emitContact(0, -1, v3(m_.liquidCenter), v3(up), s, 0.1 * s, 0.2);
    return true;
}

bool AcrylicQuicksandLiquidCase::onTouchDown(const Vec2& p) {
    if (wallDistance(p) > 0.1) return false;
    swirl(p, 0.22, 1.2);
    return true;
}
void AcrylicQuicksandLiquidCase::onTouchMove(const Vec2&) {}

bool AcrylicQuicksandLiquidCase::onPoke(const Vec2& p, double s) {
    swirlAt_ = p;
    swirlSpeed_ = std::min(2.5, 1.2 * s);
    swirlTime_ = 0.4;
    swirl(p, 0.25, swirlSpeed_);
    return true;
}

bool AcrylicQuicksandLiquidCase::onPinch(const Vec2& a, const Vec2& b, double s) {
    swirl(a, 0.2, 1.0 * s);
    swirl(b, 0.2, -1.0 * s);
    return onPoke((a + b) * 0.5, s);
}

bool AcrylicQuicksandLiquidCase::onWind(const Vec3&) { return true; }

uint64_t AcrylicQuicksandLiquidCase::stateHash() const {
    Hasher h;
    for (const auto& p : liquid_->particles()) { h.add(p.pos); h.add(p.vel); }
    for (const auto& g : sand_) { h.add(g.pos); h.add(g.vel); }
    return h.h;
}

void AcrylicQuicksandLiquidCase::fillSnapshot(BusinessCaseSnapshot& out) const {
    out.boundsMin = {0, 0, 0};
    out.boundsMax = {cfg_.width, cfg_.height, 0};
    out.cornerRadius = cfg_.cornerRadius;
    out.grid.cols = field_.width();
    out.grid.rows = field_.height();
    out.grid.origin = {0, 0};
    out.grid.size = {cfg_.width, cfg_.height};
    out.grid.values = field_.alpha();
    for (const auto& p : liquid_->particles())
        out.particles.push_back({v3(p.pos), fl(0.3 * liquid_->config().h), fl(std::min(1.0, p.vel.len())), 0});
    for (const auto& g : sand_) {
        const double tw = 0.5 + 0.5 * std::sin(4.0 * m_.time + g.phase + 3.0 * g.vel.len());
        out.particles.push_back({v3(g.pos), fl(g.radius), fl(tw), 1});
    }
}

// ============================================================================
// Case 2
// ============================================================================
namespace {
CoupledRigid makeFinger(CoupledShape shape, const Vec3& half) {
    CoupledRigid c;
    c.shape = shape;
    c.body = RigidBody3D::makeBox(2 * half.x, 2 * half.y, 2 * half.z, 1000.0, {0, 5, 0});
    c.radius = shape == CoupledShape::Sphere ? half.x : c.body.halfExtents.len();
    c.kinematic = true;
    c.enabled = false;
    c.prevPos = c.kinTarget = c.kinStart = c.body.pos;
    return c;
}

// Rounded gummy: a tet box whose corners are pulled toward an ellipsoid.
TetMesh3D makeGummyMesh(const Vec3& size, double mass) {
    TetMesh3D mesh = makeCoupledTetBox(4, 3, 3, size, {0, 0, 0}, mass);
    const Vec3 c{0, 0.5 * size.y, 0};
    const Vec3 h = size * 0.5;
    for (auto& p : mesh.restPos) {
        const Vec3 u{(p.x - c.x) / h.x, (p.y - c.y) / h.y, (p.z - c.z) / h.z};
        const double l = u.len();
        if (l < 1e-9) continue;
        const double m = std::max({std::abs(u.x), std::abs(u.y), std::abs(u.z)});
        const double k = 1.0 + 0.35 * (m / l - 1.0);
        Vec3 q = u * k;
        // Keep a flat base so the gummy stands.
        if (u.y < -0.99) q.y = -1.0;
        if (u.y > 0.99) q.y = 1.0 - 0.5 * (1.0 - q.y);
        p = c + Vec3{q.x * h.x, q.y * h.y, q.z * h.z};
    }
    for (auto& t : mesh.tets)
        t.restVol = signedTetVolume(mesh.restPos[t.v[0]], mesh.restPos[t.v[1]], mesh.restPos[t.v[2]], mesh.restPos[t.v[3]]);
    for (auto& e : mesh.edges) e.restLen = (mesh.restPos[e.a] - mesh.restPos[e.b]).len();
    return mesh;
}

int nearestVertex(const std::vector<Vec3>& pos, const Vec3& p) {
    int best = 0;
    double bd = 1e18;
    for (size_t i = 0; i < pos.size(); ++i) {
        const double d = (pos[i] - p).lenSq();
        if (d < bd) { bd = d; best = static_cast<int>(i); }
    }
    return best;
}
} // namespace

SquishyPetGummyCase::SquishyPetGummyCase(const SquishyPetConfig& cfg) : cfg_(cfg) { reset(); }

void SquishyPetGummyCase::reset() {
    resetCommon();
    c_.floorEnabled = true;
    c_.build(makeGummyMesh(cfg_.size, cfg_.mass), cfg_.edgeCompliance, cfg_.volCompliance, 0.0);
    c_.softDamping = cfg_.damping;
    c_.softDrag = 0.4 * cfg_.damping;
    c_.maxSoftSpeed = 5.0;
    c_.friction = 0.8;
    c_.floorFriction = 0.8;
    c_.minDetGuard = 0.12;
    c_.windDrag = 0;
    c_.wind = {0, 0, 0};
    c_.grabStiffness = 0.2;
    c_.rigids.push_back(makeFinger(CoupledShape::Box, {1.2, 0.1, 1.2}));
    c_.rigids.push_back(makeFinger(CoupledShape::Sphere, {0.22, 0.22, 0.22}));
    c_.rigids.push_back(makeFinger(CoupledShape::Sphere, {0.22, 0.22, 0.22}));
    mode_ = Mode::None;
    modeTime_ = 0;
    held_ = false;
    hopping_ = false;
    restCenterY_ = c_.softCenter().y;
    {
        double lo = 1e9, hi = -1e9;
        for (const auto& p : c_.soft().mesh().restPos) { lo = std::min(lo, p.x); hi = std::max(hi, p.x); }
        restWidth_ = hi - lo;
    }

    const auto& rest = c_.soft().mesh().restPos;
    const Vec3 s = cfg_.size;
    app_.clear();
    auto add = [&](SquishyAppendageKind k, Vec3 at, Vec3 off, double r, double resp, double zeta, double gain) {
        SquishyAppendage a;
        a.kind = k;
        a.anchor = nearestVertex(rest, at);
        a.rest = off;
        a.radius = r;
        a.gain = gain;
        a.spring = UiSpring2D(UiSpringParams::fromResponse(resp, zeta));
        a.spring.nd.axis[0].settle = {2e-3, 5e-3};
        a.spring.nd.axis[1].settle = {2e-3, 5e-3};
        a.spring.snapTo(0, 0);
        a.prevAnchor = rest[static_cast<size_t>(a.anchor)];
        app_.push_back(a);
    };
    add(SquishyAppendageKind::EarLeft, {-0.3 * s.x, s.y, 0}, {-0.06, 0.16, 0}, 0.09, 0.38, 0.22, 1.0);
    add(SquishyAppendageKind::EarRight, {0.3 * s.x, s.y, 0}, {0.06, 0.16, 0}, 0.09, 0.38, 0.22, 1.0);
    add(SquishyAppendageKind::CheekLeft, {-0.25 * s.x, 0.45 * s.y, 0.5 * s.z}, {0, 0, 0.03}, 0.06, 0.25, 0.3, 0.4);
    add(SquishyAppendageKind::CheekRight, {0.25 * s.x, 0.45 * s.y, 0.5 * s.z}, {0, 0, 0.03}, 0.06, 0.25, 0.3, 0.4);
    add(SquishyAppendageKind::Bobble, {0, s.y, 0}, {0, 0.24, 0}, 0.05, 0.5, 0.2, 1.2);
    measure();
}

Vec3 SquishyPetGummyCase::appendagePosition(int i) const {
    const auto& a = app_[static_cast<size_t>(i)];
    return c_.soft().positions()[static_cast<size_t>(a.anchor)] + a.rest + Vec3{a.spring.x(), a.spring.y(), 0};
}

void SquishyPetGummyCase::placeFinger(int i, const Vec3& p) {
    auto& f = c_.rigids[static_cast<size_t>(i)];
    f.body.pos = f.kinTarget = f.kinStart = f.prevPos = p;
    f.enabled = true;
}

void SquishyPetGummyCase::kickSprings(double vx, double vy) {
    for (auto& a : app_) {
        const double side = (a.kind == SquishyAppendageKind::EarLeft || a.kind == SquishyAppendageKind::CheekLeft) ? -1.0 : 1.0;
        a.spring.setVelocity(a.spring.vx() + vx * a.gain * side, a.spring.vy() + vy * a.gain);
    }
}

void SquishyPetGummyCase::release() {
    for (auto& f : c_.rigids) { f.enabled = false; f.touching = false; }
    c_.releaseGrab();
    c_.setBaseAnchored(false);
    mode_ = Mode::None;
    modeTime_ = 0;
    held_ = false;
}

void SquishyPetGummyCase::startPress(double strain, bool held) {
    release();
    pressStrain_ = clampVal(strain, 0.05, 0.62);
    double top = 0;
    for (const auto& p : c_.soft().positions()) top = std::max(top, p.y);
    const Vec3 c = c_.softCenter();
    pressFrom_ = top + 0.01;
    placeFinger(0, {c.x, pressFrom_ + c_.rigids[0].body.halfExtents.y, c.z});
    mode_ = Mode::Press;
    held_ = held;
    modeTime_ = 0;
}

void SquishyPetGummyCase::startKnead(const Vec2& a, const Vec2& b, double s) {
    release();
    const Vec3 c = c_.softCenter();
    double lo = 1e9, hi = -1e9;
    for (const auto& p : c_.soft().positions()) { lo = std::min(lo, p.x); hi = std::max(hi, p.x); }
    kneadCenter_ = c;
    kneadY_ = clampVal(0.5 * (a.y + b.y), 0.3 * cfg_.size.y, 0.7 * cfg_.size.y);
    kneadFrom_ = 0.5 * (hi - lo) + 0.01;
    const double gap = std::abs(b.x - a.x);
    const double want = clampVal(0.5 * gap, 0.25 * cfg_.size.x, 0.45 * cfg_.size.x);
    kneadTo_ = std::min(want, 0.5 * cfg_.size.x * (1.0 - clampVal(0.4 * s, 0.1, 0.5)));
    kneadCenter_.x = 0.5 * (lo + hi);
    const double r = c_.rigids[1].radius;
    placeFinger(1, {kneadCenter_.x - kneadFrom_ - r, kneadY_, c.z});
    placeFinger(2, {kneadCenter_.x + kneadFrom_ + r, kneadY_, c.z});
    mode_ = Mode::Knead;
    modeTime_ = 0;
}

void SquishyPetGummyCase::hop(double strength) {
    if (!std::isfinite(strength) || strength <= 0) return;
    release();
    const double v = clampVal(2.6 * strength, 0.5, 4.5);
    for (auto& vel : c_.soft().mutableVelocities()) vel.y += v;
    hopping_ = true;
    m_.hopHeight = 0.0;
    kickSprings(0.4, -1.2 * strength);
}

void SquishyPetGummyCase::advance(double dt) {
    modeTime_ += dt;
    const Vec2 tilt = tiltDeviation();
    if (touching_ && mode_ == Mode::None && touchTime_ >= 0.3) startPress(cfg_.squishStrain, true);
    if (mode_ == Mode::Press) {
        auto& f = c_.rigids[0];
        const double goal = c_.restHeight() * (1.0 - pressStrain_);
        const double dur = 0.45;
        if (modeTime_ < dur) f.kinTarget.y = pressFrom_ + (goal - pressFrom_) * smooth(modeTime_ / dur) + f.body.halfExtents.y;
        else if (held_ || modeTime_ < dur + 0.2) f.kinTarget.y = goal + f.body.halfExtents.y;
        else {
            f.kinTarget.y += 2.5 * dt;
            if (f.kinTarget.y - f.body.halfExtents.y > c_.restHeight() + 0.25) release();
        }
    } else if (mode_ == Mode::Knead) {
        const double r = c_.rigids[1].radius;
        const double u = smooth(modeTime_ / 0.4);
        const double d = kneadFrom_ + (kneadTo_ - kneadFrom_) * u;
        const double roll = modeTime_ > 0.4 ? 0.05 * std::sin(10.0 * (modeTime_ - 0.4)) : 0.0;
        c_.rigids[1].kinTarget = {kneadCenter_.x - d - r, kneadY_ + roll, kneadCenter_.z};
        c_.rigids[2].kinTarget = {kneadCenter_.x + d + r, kneadY_ - roll, kneadCenter_.z};
        if (modeTime_ > 0.9) release();
    } else if (mode_ == Mode::Drag) {
        if (touching_) {
            dragFrom_ += clampLen(dragTo_ - dragFrom_, 1.5 * dt);
            c_.grabTarget = dragFrom_;
        }
    }

    // Device tilt leans the upper body; a restoring pull keeps the pet on its stage.
    auto& vel = c_.soft().mutableVelocities();
    const auto& pos = c_.soft().positions();
    const Vec3 c = c_.softCenter();
    const double home = -12.0 * (c.x - clampVal(0.015 * tilt.x, -0.1, 0.1));
    const double homeZ = -6.0 * c.z;
    const Vec3 mean = c_.softMomentum() / std::max(c_.softMass(), 1e-9);
    for (size_t i = 0; i < vel.size(); ++i) {
        const double hgt = clampVal(pos[i].y / cfg_.size.y, 0.0, 1.0);
        vel[i].x += (1.5 * tilt.x * hgt + home - 1.5 * mean.x) * dt;
        vel[i].z += (homeZ - 1.5 * mean.z) * dt;
    }
    c_.wind = gust_;
    c_.windDrag = gustTime_ > 0 ? 1.2 : 0.0;
    const double gy = std::min(-1.0, gravity_.y);
    c_.step(dt, cfg_.substeps, cfg_.iterations, gy);
    for (const auto& b : c_.begins) emitContact(b.rigid, 100, b.p, b.n, b.speed, b.impulse, 0.2);

    // Secondary springs react to the acceleration of their anchor vertices.
    const auto& np = c_.soft().positions();
    for (auto& a : app_) {
        const Vec3 p = np[static_cast<size_t>(a.anchor)];
        const Vec3 v = (p - a.prevAnchor) / dt;
        const Vec3 dv = clampLen(v - a.prevVel, 3.0);
        a.prevAnchor = p;
        a.prevVel = v;
        const double tx = clampVal(0.012 * tilt.x * a.gain, -0.12, 0.12);
        const double ty = clampVal(0.006 * tilt.y * a.gain, -0.06, 0.06);
        if (a.spring.nd.axis[0].target != tx || a.spring.nd.axis[1].target != ty) a.spring.setTarget(tx, ty);
        if (dv.lenSq() > 1e-4) {
            const Vec2 nv = clampLen(Vec2{a.spring.vx() - 0.35 * a.gain * dv.x, a.spring.vy() - 0.35 * a.gain * dv.y}, 3.0);
            a.spring.setVelocity(nv.x, nv.y);
        }
        a.spring.update(dt);
        const double off = a.spring.y() - ty;
        const double sign = off > 2e-3 ? 1.0 : off < -2e-3 ? -1.0 : 0.0;
        if (sign != 0.0) {
            if (a.prevSign != 0.0 && sign != a.prevSign) ++m_.springOvershoots;
            a.prevSign = sign;
        }
    }
    measure();
}

void SquishyPetGummyCase::measure() {
    const auto& s = c_.soft();
    const auto& mesh = s.mesh();
    const auto& pos = s.positions();
    double ke = 0, vmax = 0;
    bool ok = true;
    for (size_t i = 0; i < pos.size(); ++i) {
        const Vec3& v = s.velocities()[i];
        ok = ok && fin(pos[i]) && fin(v);
        if (mesh.invMass[i] <= 0) continue;
        ke += 0.5 * v.lenSq() / mesh.invMass[i];
        vmax = std::max(vmax, v.len());
    }
    int inv = 0;
    for (const auto& t : mesh.tets)
        if (signedTetVolume(pos[t.v[0]], pos[t.v[1]], pos[t.v[2]], pos[t.v[3]]) <= 0.0) ++inv;
    m_.invertedElements = std::max(m_.invertedElements, inv);
    m_.minDetF = s.minTetDetF();
    m_.worstMinDetF = std::min(m_.worstMinDetF, m_.minDetF);
    m_.volumeRecovery = clampVal(1.0 - std::abs(s.totalVolumeRatio() - 1.0), 0.0, 1.0);
    m_.shapeRecovery = softShapeRecovery(mesh, pos);
    double lo = 1e9, hi = -1e9;
    for (const auto& p : pos) { lo = std::min(lo, p.x); hi = std::max(hi, p.x); }
    const double vertical = 1.0 - c_.height() / c_.restHeight();
    const double lateral = 1.0 - (hi - lo) / restWidth_;
    m_.squish = std::max({0.0, vertical, lateral});
    m_.peakSquish = std::max(m_.peakSquish, m_.squish);
    m_.bodyCenter = c_.softCenter();
    if (hopping_) {
        m_.hopHeight = std::max(m_.hopHeight, m_.bodyCenter.y - restCenterY_);
        if (m_.hopHeight > 0.02 && m_.bodyCenter.y < restCenterY_ + 0.01) hopping_ = false;
    }
    double so = 0;
    bool settled = true;
    for (const auto& a : app_) {
        const double x = a.spring.x() - a.spring.nd.axis[0].target, y = a.spring.y() - a.spring.nd.axis[1].target;
        ok = ok && std::isfinite(x) && std::isfinite(y);
        so = std::max(so, std::hypot(x, y));
        settled = settled && a.spring.isSettled();
    }
    m_.springOffset = so;
    m_.peakSpringOffset = std::max(m_.peakSpringOffset, so);
    m_.springsSettled = settled;
    m_.maxPenetration = std::max(m_.maxPenetration, c_.lastPenetration);
    m_.finite = m_.finite && ok;
    setEnergy(ke, vmax);
}

bool SquishyPetGummyCase::onShake(const Vec3& a) {
    if (mode_ != Mode::None) release();
    const Vec3 dv = clampLen(a * 0.08, 3.0);
    for (auto& v : c_.soft().mutableVelocities()) v += Vec3{dv.x, std::abs(dv.y) * 0.8, dv.z * 0.5};
    kickSprings(-dv.x, -dv.y);
    return true;
}

bool SquishyPetGummyCase::onTouchDown(const Vec2& p) {
    const Vec3 c = c_.softCenter();
    if (std::abs(p.x - c.x) > 0.7 * cfg_.size.x || p.y < -0.1 || p.y > c.y + 0.8 * cfg_.size.y) return false;
    release();
    // A press that is held squishes; a quick tap hops; a drag kneads.
    mode_ = Mode::None;
    return true;
}

void SquishyPetGummyCase::onTouchMove(const Vec2& p) {
    if (mode_ == Mode::None && (p - touchStart_).len() > 0.05) {
        const Vec3 c = c_.softCenter();
        release();
        c_.grabSoft({touchStart_.x, touchStart_.y, c.z + 0.5 * cfg_.size.z}, 0.25);
        if (!c_.grabbing()) return;
        c_.setBaseAnchored(true);
        dragFrom_ = c_.grabTarget;
        dragTo_ = dragFrom_;
        kneadCenter_ = dragFrom_;
        mode_ = Mode::Drag;
        modeTime_ = 0;
    }
    if (mode_ == Mode::Drag) {
        const Vec2 d = clampLen(p - touchStart_, 0.4);
        dragTo_ = kneadCenter_ + Vec3{d.x, d.y, 0};
        dragTo_.y = std::max(0.1, dragTo_.y);
    }
}

void SquishyPetGummyCase::onTouchUp() {
    if (mode_ == Mode::Drag) { release(); return; }
    if (mode_ == Mode::Press) { held_ = false; return; }
    if (mode_ == Mode::None && touchTime_ < 0.3) hop(1.0);
}

bool SquishyPetGummyCase::onPoke(const Vec2&, double s) {
    startPress(cfg_.squishStrain * std::min(s, 1.2), false);
    return true;
}

bool SquishyPetGummyCase::onPinch(const Vec2& a, const Vec2& b, double s) {
    startKnead(a, b, s);
    return true;
}

bool SquishyPetGummyCase::onWind(const Vec3& w) {
    kickSprings(0.15 * w.x, 0.15 * w.y);
    return true;
}

uint64_t SquishyPetGummyCase::stateHash() const {
    Hasher h;
    for (const auto& p : c_.soft().positions()) h.add(p);
    for (const auto& v : c_.soft().velocities()) h.add(v);
    for (const auto& a : app_) { h.add(a.spring.x()); h.add(a.spring.y()); h.add(a.spring.vx()); h.add(a.spring.vy()); }
    return h.h;
}

void SquishyPetGummyCase::fillSnapshot(BusinessCaseSnapshot& out) const {
    out.is3D = true;
    out.boundsMin = {-1.2, 0, -1.2};
    out.boundsMax = {1.2, 1.8, 1.2};
    BusinessMesh m;
    m.positions = c_.soft().positions();
    m.indices.assign(c_.surface.begin(), c_.surface.end());
    out.meshes.push_back(std::move(m));
    for (size_t i = 0; i < app_.size(); ++i) {
        const auto& a = app_[i];
        BusinessBody b;
        b.shape = BusinessShape::Sphere;
        b.pos = appendagePosition(static_cast<int>(i));
        b.half = {a.radius, a.radius, a.radius};
        b.tag = static_cast<int>(a.kind);
        out.bodies.push_back(b);
        out.chains.push_back({c_.soft().positions()[static_cast<size_t>(a.anchor)], b.pos});
    }
    for (size_t i = 0; i < c_.rigids.size(); ++i) {
        const auto& f = c_.rigids[i];
        if (!f.enabled) continue;
        BusinessBody b;
        b.tag = 10;
        if (i == 0) {
            b.shape = BusinessShape::Box;
            b.pos = f.body.pos - Vec3{0, f.body.halfExtents.y - 0.04, 0};
            b.half = {0.55, 0.04, 0.5};
        } else {
            b.shape = BusinessShape::Sphere;
            b.pos = f.body.pos;
            b.half = {f.radius, f.radius, f.radius};
        }
        out.bodies.push_back(b);
    }
}

// ============================================================================
// Case 3
// ============================================================================
namespace {
Vec3 cpos(const ParticleSoA& p, int i) { return {p.px[i], p.py[i], p.pz[i]}; }
Vec3 cvel(const ParticleSoA& p, int i) { return {p.vx[i], p.vy[i], p.vz[i]}; }
}

ClothRibbonCharmCase::ClothRibbonCharmCase(const ClothRibbonConfig& cfg) : cfg_(cfg) { reset(); }

void ClothRibbonCharmCase::reset() {
    resetCommon();
    const int R = std::max(4, cfg_.rows), C = std::max(2, cfg_.cols);
    Cloth3DConfig cc;
    cc.rows = R; cc.cols = C;
    cc.spacing = fl(cfg_.spacing);
    cc.massPerVertex = 0.004f;
    cc.gravityY = fl(-kG);
    cc.windX = cc.windZ = 0;
    cc.damping = 0.996f;
    cc.bendCompliance = 0.01f;
    cc.substeps = cfg_.substeps;
    cc.iterations = cfg_.iterations;
    cc.pinTopRow = true;
    cc.enableLRA = true;
    cc.lraMaxStretchRatio = 1.03f;
    cc.enableCapsule = false;
    ribbon_ = std::make_unique<Cloth3DSim>(cc, Capsule3Df{});
    const double w = (C - 1) * cfg_.spacing;
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c)
            ribbon_->setVertexPosition(r * C + c, fl(-0.35 + c * cfg_.spacing - 0.5 * w), fl(1.6 - r * cfg_.spacing), 0.0f);
    ribbon_->setTensionOnly(true);
    ClothNodeLRAParams lra;
    lra.slack = 0.03f;
    ribbon_->enableNodeLRA(lra);
    wind_ = {0, 0, 0};
    ribbon_->setWindField([this](float x, float y, float, float t, float& wx, float& wy, float& wz) {
        const float g = 1.0f + 0.3f * std::sin(5.0f * t + 3.0f * y + 2.0f * x);
        wx = fl(wind_.x) * g; wy = fl(wind_.y) * g; wz = fl(wind_.z) * g;
    });
    ClothAirCoupling air;
    air.entrainment = 1.0f;
    air.couplingRate = 1.5f;
    air.linearDrag = 1.2f;
    air.quadraticDrag = 0.4f;
    ribbon_->setAirCoupling(air);

    // Phone frame behind the ribbon and a pendant obstacle in front-left of the charm.
    ClothCollider3D frame;
    frame.type = ClothColliderType::Box;
    frame.ax = 0.0f; frame.ay = 1.0f; frame.az = -0.12f;
    frame.bx = 0.9f; frame.by = 0.9f; frame.bz = 0.04f;
    frame.friction = 0.3f;
    frame.thickness = fl(cfg_.thickness);
    frameId_ = ribbon_->addCollider(frame);
    ClothCollider3D pend;
    pend.type = ClothColliderType::Sphere;
    pend.ax = -0.05f; pend.ay = 0.85f; pend.az = 0.02f;
    pend.radius = 0.1f;
    pend.friction = 0.3f;
    pend.thickness = fl(cfg_.thickness);
    pendantId_ = ribbon_->addCollider(pend);
    ribbon_->setExternalContact([this](ParticleSoA& p, float, float h) { ribbonPosition(p, h); },
                                [this](ParticleSoA& p, float, float h) { ribbonVelocity(p, h); });

    SpringChainConfig sc;
    sc.numSegments = std::max(2, cfg_.charmLinks);
    sc.segmentLength = cfg_.charmLinkLength;
    sc.gravityY = 0.0; // full gravity vector is supplied through wind
    sc.damping = 0.99;
    sc.constraintIterations = 10;
    mount_ = {0.4, 1.6, 0.05};
    charm_ = std::make_unique<SpringChainSim>(sc, mount_, Vec3{0, -1, 0});
    dragVertex_ = -1;
    dragCharm_ = false;
    pinchTime_ = 0.0;
    measure();
}

Vec3 ClothRibbonCharmCase::ribbonCorner() const {
    const auto& p = ribbon_->particles();
    return cpos(p, p.count - 1);
}

Vec3 ClothRibbonCharmCase::pushOut(const Vec3& in, double margin, Vec3* nOut) const {
    Vec3 p = in;
    if (nOut) *nOut = {0, 0, 0};
    for (int it = 0; it < 3; ++it)
        for (int i = 0; i < ribbon_->colliderCount(); ++i) {
            auto d = [&](const Vec3& q) { return ribbon_->colliderSignedDistance(i, fl(q.x), fl(q.y), fl(q.z)); };
            const double sd = d(p) - margin;
            if (sd >= 0) continue;
            const double e = 1e-3;
            Vec3 n{d(p + Vec3{e, 0, 0}) - d(p - Vec3{e, 0, 0}), d(p + Vec3{0, e, 0}) - d(p - Vec3{0, e, 0}), d(p + Vec3{0, 0, e}) - d(p - Vec3{0, 0, e})};
            n = n.lenSq() > 1e-20 ? n.normalized() : Vec3{0, 0, 1};
            p += n * (-sd);
            if (nOut) *nOut = n;
        }
    return p;
}

void ClothRibbonCharmCase::ribbonPosition(ParticleSoA& p, float h) {
    if (dragVertex_ < 0) return;
    const int C = ribbon_->config().cols;
    const int r0 = dragVertex_ / C, c0 = dragVertex_ % C;
    const Vec3 cur = cpos(p, dragVertex_);
    const Vec3 delta = clampLen(dragTarget_ - cur, 2.0 * h) * 0.5;
    for (int dr = -2; dr <= 0; ++dr)
        for (int dc = -2; dc <= 2; ++dc) {
            const int r = r0 + dr, c = c0 + dc;
            if (r <= 0 || c < 0 || c >= C) continue;
            const int i = r * C + c;
            const double w = std::exp(-0.5 * (dr * dr + dc * dc));
            Vec3 q = cpos(p, i) + delta * w;
            const Vec3 anchor = cpos(p, c);
            const double span = r * cfg_.spacing * 1.03;
            const Vec3 off = q - anchor;
            if (off.len() > span) q = anchor + off.normalized() * span;
            q = pushOut(q, 0.002);
            p.px[i] = fl(q.x); p.py[i] = fl(q.y); p.pz[i] = fl(q.z);
        }
}

void ClothRibbonCharmCase::ribbonVelocity(ParticleSoA& p, float h) {
    const Vec2 d = tiltDeviation();
    for (int i = 0; i < p.count; ++i) {
        if (p.invM[i] <= 0) continue;
        Vec3 v = cvel(p, i) + Vec3{d.x, d.y, 0} * h;
        v = clampLen(v, 6.0);
        p.vx[i] = fl(v.x); p.vy[i] = fl(v.y); p.vz[i] = fl(v.z);
    }
}

void ClothRibbonCharmCase::stepCharm(double dt) {
    charm_->setWind(Vec3{gravity_.x, gravity_.y, 0} + wind_ * 0.8);
    const int sub = 4;
    const double h = dt / sub;
    auto& pos = charm_->mutablePositions();
    auto& vel = charm_->mutableVelocities();
    const size_t n = pos.size();
    const double L = charm_->config().segmentLength;
    for (int s = 0; s < sub; ++s) {
        charm_->step(h, 1);
        if (dragCharm_) {
            Vec3 t = dragTarget_;
            const Vec3 off = t - mount_;
            const double reach = L * static_cast<double>(n - 1) * 0.98;
            if (off.len() > reach) t = mount_ + off.normalized() * reach;
            const Vec3 next = pos[n - 1] + clampLen(t - pos[n - 1], 3.0 * h);
            vel[n - 1] = (next - pos[n - 1]) / h;
            pos[n - 1] = next;
            for (size_t i = n - 2; i >= 1; --i) {
                const Vec3 d = pos[i] - pos[i + 1];
                const double l = d.len();
                if (l > L) pos[i] = pos[i + 1] + d * (L / l);
            }
            for (size_t i = 1; i < n; ++i) {
                const Vec3 d = pos[i] - pos[i - 1];
                const double l = d.len();
                if (l > 1e-9) pos[i] = pos[i - 1] + d * (L / l);
            }
        }
        for (size_t i = 1; i < n; ++i) {
            Vec3 nrm;
            const double r = i + 1 == n ? cfg_.charmRadius : 0.015;
            const Vec3 q = pushOut(pos[i], r, &nrm);
            if (nrm.lenSq() > 0) {
                pos[i] = q;
                const double vn = vel[i].dot(nrm);
                if (vn < 0) vel[i] -= nrm * (1.2 * vn);
            }
            vel[i] = clampLen(vel[i], 6.0);
        }
    }
}

void ClothRibbonCharmCase::advance(double dt) {
    wind_ = gustTime_ > 0 ? gust_ : Vec3{0, 0, 0};
    if (touching_ && !dragCharm_ && dragVertex_ < 0) {
        // Swipe over empty space blows the ribbon.
        const Vec2 v = clampLen(pointerVel_, 6.0);
        wind_ += Vec3{v.x, v.y, 0.3 * v.len()};
    }
    if (pinchTime_ > 0) {
        pinchTime_ -= dt;
        if (pinchTime_ <= 0 && !touching_) { dragVertex_ = -1; dragCharm_ = false; }
    }
    ribbon_->step(fl(dt));
    stepCharm(dt);
    measure();
}

void ClothRibbonCharmCase::measure() {
    const auto& p = ribbon_->particles();
    const double mass = ribbon_->config().massPerVertex;
    Vec3 c{0, 0, 0};
    double ke = 0, vmax = 0, vs = 0;
    bool ok = charm_->isFinite();
    int contacts = 0;
    double pen = 0;
    for (int i = 0; i < p.count; ++i) {
        const Vec3 x = cpos(p, i), v = cvel(p, i);
        ok = ok && fin(x) && fin(v);
        c += x;
        ke += 0.5 * mass * v.lenSq();
        vmax = std::max(vmax, v.len());
        vs += v.len();
        double sd = 1e9;
        for (int k = 0; k < ribbon_->colliderCount(); ++k) sd = std::min(sd, ribbon_->colliderSignedDistance(k, p.px[i], p.py[i], p.pz[i]));
        if (sd < 0.005) ++contacts;
        pen = std::max(pen, -sd);
    }
    const auto& cp = charm_->positions();
    const auto& cv = charm_->velocities();
    double cs = 0;
    for (size_t i = 1; i < cp.size(); ++i) {
        ok = ok && fin(cv[i]);
        const double r = i + 1 == cp.size() ? cfg_.charmRadius : 0.015;
        const double m = i + 1 == cp.size() ? 0.05 : 0.005;
        ke += 0.5 * m * cv[i].lenSq();
        cs = std::max(cs, cv[i].len());
        for (int k = 0; k < ribbon_->colliderCount(); ++k) {
            const double sd = ribbon_->colliderSignedDistance(k, fl(cp[i].x), fl(cp[i].y), fl(cp[i].z)) - r;
            if (sd < 0.005) ++contacts;
            pen = std::max(pen, -sd);
        }
    }
    if (contacts > 0 && m_.obstacleContacts == 0) emitContact(0, 1, cp.back(), {0, 0, 1}, std::max(vmax, cs), 0.05 * cs, cfg_.charmRadius);
    const Vec3 d = cp.back() - mount_;
    m_.charmAngle = std::atan2(d.x, -d.y);
    m_.expectedCharmAngle = std::atan2(gravity_.x, -gravity_.y);
    m_.charmSpeed = cs;
    m_.ribbonCentroid = c / static_cast<double>(p.count);
    m_.ribbonMeanSpeed = vs / p.count;
    m_.ribbonStretch = ribbon_->maxEdgeStretch();
    m_.peakRibbonStretch = std::max(m_.peakRibbonStretch, m_.ribbonStretch);
    m_.obstacleContacts = contacts;
    m_.maxPenetration = std::max(m_.maxPenetration, pen);
    m_.finite = m_.finite && ok;
    setEnergy(ke, std::max(vmax, cs));
}

bool ClothRibbonCharmCase::onShake(const Vec3& a) {
    const Vec3 dv = clampLen(a * 0.1, 3.5);
    auto& cv = charm_->mutableVelocities();
    for (size_t i = 1; i < cv.size(); ++i) cv[i] += dv * (static_cast<double>(i) / static_cast<double>(cv.size() - 1));
    const auto& p = ribbon_->particles();
    for (int i = 0; i < p.count; ++i) {
        if (p.invM[i] <= 0) continue;
        const Vec3 v = cvel(p, i) + dv * 0.6;
        ribbon_->setVertexVelocity(i, fl(v.x), fl(v.y), fl(v.z));
    }
    return true;
}

bool ClothRibbonCharmCase::onTouchDown(const Vec2& q) {
    dragVertex_ = -1;
    dragCharm_ = false;
    pinchTime_ = 0;
    const Vec3 tip = charmTip();
    const double dc = std::hypot(tip.x - q.x, tip.y - q.y);
    const auto& p = ribbon_->particles();
    const int C = ribbon_->config().cols;
    int best = -1;
    double bd = 1e9;
    for (int i = C; i < p.count; ++i) {
        const double d = std::hypot(p.px[i] - q.x, p.py[i] - q.y);
        if (d < bd) { bd = d; best = i; }
    }
    if (dc < 0.2 && dc <= bd) {
        dragCharm_ = true;
        dragTarget_ = tip;
    } else if (bd < 0.15) {
        // Pull the bottom corner on the touched side.
        const int R = ribbon_->config().rows;
        const int col = best % C;
        dragVertex_ = (R - 1) * C + (col < C / 2 ? 0 : C - 1);
        dragTarget_ = cpos(p, dragVertex_);
        dragAnchor_ = cpos(p, dragVertex_ % C);
        dragSpan_ = (R - 1) * cfg_.spacing;
    }
    return true;
}

void ClothRibbonCharmCase::onTouchMove(const Vec2& q) {
    if (dragCharm_) dragTarget_ = {q.x, q.y, dragTarget_.z};
    else if (dragVertex_ >= 0) {
        Vec3 t{q.x, q.y, dragTarget_.z};
        const Vec3 off = t - dragAnchor_;
        if (off.len() > dragSpan_) t = dragAnchor_ + off.normalized() * dragSpan_;
        dragTarget_ = pushOut(t, 0.01);
    }
}

void ClothRibbonCharmCase::onTouchUp() {
    if (!dragCharm_ && dragVertex_ < 0 && pointerVel_.len() > 0.5) {
        const Vec2 v = clampLen(pointerVel_, 6.0);
        gust_ = {v.x, v.y, 0.3 * v.len()};
        gustTime_ = 1.0;
    }
    dragCharm_ = false;
    dragVertex_ = -1;
}

bool ClothRibbonCharmCase::onPoke(const Vec2& q, double s) {
    const Vec3 tip = charmTip();
    const Vec3 c = m_.ribbonCentroid;
    if (std::hypot(tip.x - q.x, tip.y - q.y) < std::hypot(c.x - q.x, c.y - q.y)) {
        auto& cv = charm_->mutableVelocities();
        const double dir = tip.x >= q.x ? 1.0 : -1.0;
        for (size_t i = 1; i < cv.size(); ++i) cv[i] += Vec3{dir * 2.0 * s, 0, 0.5 * s} * (static_cast<double>(i) / static_cast<double>(cv.size() - 1));
    } else {
        gust_ = {0, 0, 4.0 * s};
        gustTime_ = 1.0;
    }
    return true;
}

bool ClothRibbonCharmCase::onPinch(const Vec2& a, const Vec2& b, double s) {
    if (touching_) return false;
    const auto& p = ribbon_->particles();
    const int C = ribbon_->config().cols, R = ribbon_->config().rows;
    dragVertex_ = (R - 1) * C + C - 1;
    dragAnchor_ = cpos(p, C - 1);
    dragSpan_ = (R - 1) * cfg_.spacing;
    const Vec2 mid = (a + b) * 0.5;
    onTouchMove(mid);
    dragTarget_ = cpos(p, dragVertex_) + clampLen(dragTarget_ - cpos(p, dragVertex_), 0.3 * s);
    pinchTime_ = 0.6;
    return true;
}

bool ClothRibbonCharmCase::onWind(const Vec3&) { return true; }

uint64_t ClothRibbonCharmCase::stateHash() const {
    Hasher h;
    const auto& p = ribbon_->particles();
    for (int i = 0; i < p.count; ++i) {
        h.add(p.px[i]); h.add(p.py[i]); h.add(p.pz[i]);
        h.add(p.vx[i]); h.add(p.vy[i]); h.add(p.vz[i]);
    }
    for (const auto& q : charm_->positions()) h.add(q);
    for (const auto& v : charm_->velocities()) h.add(v);
    return h.h;
}

void ClothRibbonCharmCase::fillSnapshot(BusinessCaseSnapshot& out) const {
    out.is3D = true;
    out.boundsMin = {-0.9, 0.1, -0.16};
    out.boundsMax = {0.9, 1.9, 0.5};
    const auto& p = ribbon_->particles();
    const int R = ribbon_->config().rows, C = ribbon_->config().cols;
    BusinessMesh m;
    m.positions.resize(static_cast<size_t>(p.count));
    for (int i = 0; i < p.count; ++i) m.positions[static_cast<size_t>(i)] = cpos(p, i);
    for (int r = 0; r + 1 < R; ++r)
        for (int c = 0; c + 1 < C; ++c) {
            const uint32_t q = static_cast<uint32_t>(r * C + c), w = static_cast<uint32_t>(C);
            m.indices.insert(m.indices.end(), {q, q + w, q + 1, q + 1, q + w, q + w + 1});
        }
    out.meshes.push_back(std::move(m));
    out.chains.push_back(charm_->positions());
    out.chains.push_back({cpos(p, 0) - Vec3{0.05, 0, 0}, cpos(p, C - 1) + Vec3{0.05, 0, 0}});
    for (int i = 0; i < ribbon_->colliderCount(); ++i) {
        const auto& o = ribbon_->collider(i);
        BusinessBody b;
        b.pos = {o.ax, o.ay, o.az};
        if (o.type == ClothColliderType::Box) { b.shape = BusinessShape::Box; b.half = {o.bx, o.by, o.bz}; b.tag = 0; }
        else { b.shape = BusinessShape::Sphere; b.half = {o.radius, o.radius, o.radius}; b.tag = 1; }
        out.bodies.push_back(b);
    }
    BusinessBody tip;
    tip.shape = BusinessShape::Sphere;
    tip.pos = charmTip();
    tip.half = {cfg_.charmRadius, cfg_.charmRadius, cfg_.charmRadius};
    tip.tag = 2;
    out.bodies.push_back(tip);
    BusinessBody mt = tip;
    mt.pos = mount_;
    mt.half = {0.025, 0.025, 0.025};
    mt.tag = 3;
    out.bodies.push_back(mt);
    if (dragCharm_ || dragVertex_ >= 0) { out.touching = true; out.touchPoint = dragTarget_; }
}

// ============================================================================
// Case 4
// ============================================================================
MultiRigidStackFlingCase::MultiRigidStackFlingCase(const MultiRigidConfig& cfg) : cfg_(cfg) { reset(); }

const RigidBody2D& MultiRigidStackFlingCase::body(int id) const {
    return world_->rawBodies()[static_cast<size_t>(4 + id)];
}

void MultiRigidStackFlingCase::reset() {
    resetCommon();
    ThemeRigid2DConfig tc;
    tc.width = cfg_.width;
    tc.height = cfg_.height;
    tc.initialGravity = {0.0, -kG};
    tc.tiltFilterAlpha = 1.0;
    tc.tiltDeadZone = 0.05;
    tc.shakeThreshold = 1.0;
    tc.shakeCooldownSec = 0.2;
    tc.maxFlingSpeed = cfg_.maxFlingSpeed;
    tc.dragPickRadius = 0.15;
    tc.defaultFriction = 0.6;
    tc.defaultRestitution = 0.15;
    world_ = std::make_unique<ThemeRigid2DWorld>(tc);
    world_->reserve(64, 1);
    PhysicsEventConfig ec;
    ec.minContactIntensity = 0.2;
    events_.setConfig(ec);
    world_->setEventBuffer(&events_);

    auto add = [&](RigidBadgeKind k, ShapeType2D sh, double x, double y, double w, double h, double r, double dens) {
        ThemeBodyDesc d;
        d.shape = sh; d.x = x; d.y = y; d.width = w; d.height = h; d.radius = r; d.density = dens;
        d.tag = static_cast<uint32_t>(k);
        world_->addBody(d);
    };
    const double s = 0.5;
    const int cols = std::max(1, cfg_.stackColumns), rows = std::max(1, cfg_.stackRows);
    const double x0 = 0.5 * cfg_.width - 0.5 * (cols - 1) * (s + 0.02);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            const bool die = (r + c) % 3 == 2;
            add(die ? RigidBadgeKind::Die : RigidBadgeKind::Block, ShapeType2D::Box,
                x0 + c * (s + 0.02), 0.5 * s + r * (s + 0.005), s, s, 0.0, die ? 1.2 : 1.0);
        }
    const double top = rows * (s + 0.005);
    add(RigidBadgeKind::Widget, ShapeType2D::RoundedRect, 0.5 * cfg_.width, top + 0.3, 1.1, 0.4, 0.08, 0.8);
    add(RigidBadgeKind::Badge, ShapeType2D::Circle, 0.45, 1.0, 0.4, 0.4, 0.22, 1.0);
    add(RigidBadgeKind::Badge, ShapeType2D::Circle, cfg_.width - 0.45, 1.4, 0.4, 0.4, 0.22, 1.0);
    add(RigidBadgeKind::Die, ShapeType2D::Box, 0.5, 2.6, 0.4, 0.4, 0.0, 1.2);
    add(RigidBadgeKind::Badge, ShapeType2D::Circle, cfg_.width - 0.5, 3.0, 0.4, 0.4, 0.2, 1.0);
    add(RigidBadgeKind::Widget, ShapeType2D::RoundedRect, 0.5 * cfg_.width, top + 1.2, 0.8, 0.35, 0.07, 0.8);

    prev_.resize(static_cast<size_t>(world_->dynamicBodyCount()));
    measure();
}

void MultiRigidStackFlingCase::addVelocity(int id, const Vec2& dv) {
    const auto& b = body(id);
    world_->applyImpulse(id, dv.x * b.m, dv.y * b.m);
}

int MultiRigidStackFlingCase::nearest(const Vec2& p, double maxDist) const {
    int best = -1;
    double bd = maxDist;
    for (int i = 0; i < world_->dynamicBodyCount(); ++i) {
        const auto& b = body(i);
        const double d = std::hypot(b.x - p.x, b.y - p.y);
        if (d < bd) { bd = d; best = i; }
    }
    return best;
}

void MultiRigidStackFlingCase::advance(double dt) {
    const int n = world_->dynamicBodyCount();
    for (int i = 0; i < n; ++i) prev_[static_cast<size_t>(i)] = {body(i).x, body(i).y};
    if (touching_) world_->moveDrag(touch_.x, touch_.y, dt);
    if (gustTime_ > 0)
        for (int i = 0; i < n; ++i) addVelocity(i, Vec2{gust_.x, gust_.y} * (1.5 * dt));
    // Keep headroom so the ring always holds the newest events.
    const size_t cap = events_.capacity();
    if (events_.size() > cap / 2) events_.discard(events_.size() - cap / 2);
    const uint64_t before = events_.totalEmitted();
    world_->step(dt);
    const uint64_t added = events_.totalEmitted() - before;
    const size_t avail = std::min<size_t>(static_cast<size_t>(added), events_.size());
    for (size_t k = events_.size() - avail; k < events_.size(); ++k) {
        const PhysicsEvent& e = events_[k];
        if (e.type != PhysicsEventType::Collision) continue;
        ++m_.collisionEvents;
        m_.peakCollisionImpulse = std::max(m_.peakCollisionImpulse, e.impulse);
        m_.peakClosingSpeed = std::max(m_.peakClosingSpeed, e.closingSpeed);
    }
    double j = 0;
    for (int i = 0; i < n; ++i) j = std::max(j, (Vec2{body(i).x, body(i).y} - prev_[static_cast<size_t>(i)]).len());
    m_.jitter = j;
    measure();
}

void MultiRigidStackFlingCase::measure() {
    const int n = world_->dynamicBodyCount();
    double ke = 0, vmax = 0;
    int awake = 0, oob = 0;
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        const auto& b = body(i);
        ok = ok && std::isfinite(b.x) && std::isfinite(b.y) && std::isfinite(b.th) &&
             std::isfinite(b.vx) && std::isfinite(b.vy) && std::isfinite(b.w);
        const double v2 = b.vx * b.vx + b.vy * b.vy;
        ke += 0.5 * b.m * v2 + 0.5 * b.I * b.w * b.w;
        vmax = std::max(vmax, std::sqrt(v2));
        if (!b.sleeping) ++awake;
        if (b.x < 0 || b.y < 0 || b.x > cfg_.width || b.y > cfg_.height) ++oob;
    }
    m_.bodyCount = n;
    m_.awakeCount = awake;
    m_.allAsleep = awake == 0;
    m_.outOfBounds = std::max(m_.outOfBounds, oob);
    m_.finite = m_.finite && ok;
    setEnergy(ke, vmax);
}

void MultiRigidStackFlingCase::onTilt() { world_->setTiltInput(gravity_.x, gravity_.y); }

bool MultiRigidStackFlingCase::onShake(const Vec3& a) {
    Vec2 d{a.x, a.y};
    if (d.lenSq() < 1e-9) d = -gravity_.normalized();
    // Bias upward so stacked bodies lift off the pile.
    d = (d.normalized() - gravity_.normalized() * 0.8).normalized();
    return world_->triggerShake(d.x, d.y, std::max(1.0, a.len()));
}

bool MultiRigidStackFlingCase::onTouchDown(const Vec2& p) { return world_->beginDrag(p.x, p.y) >= 0; }
void MultiRigidStackFlingCase::onTouchMove(const Vec2&) {}

bool MultiRigidStackFlingCase::fling(double vx, double vy) {
    const int id = world_->draggedBodyId();
    if (id < 0 || !std::isfinite(vx) || !std::isfinite(vy)) return false;
    const Vec2 v = clampLen(Vec2{vx, vy}, cfg_.maxFlingSpeed);
    world_->endDrag();
    const auto& b = body(id);
    addVelocity(id, v - Vec2{b.vx, b.vy});
    m_.flingVelocity = {body(id).vx, body(id).vy};
    m_.flingBody = id;
    touching_ = false;
    return true;
}

void MultiRigidStackFlingCase::onTouchUp() {
    const int id = world_->draggedBodyId();
    if (id < 0) return;
    if (pointerVel_.len() > 0.25) {
        fling(pointerVel_.x, pointerVel_.y);
    } else {
        world_->endDrag();
        if (touchTime_ < 0.25 && (touch_ - touchStart_).len() < 0.05) addVelocity(id, -gravity_.normalized() * 2.0);
        m_.flingVelocity = {body(id).vx, body(id).vy};
        m_.flingBody = id;
    }
}

bool MultiRigidStackFlingCase::onPoke(const Vec2& p, double s) {
    const int id = nearest(p, 1.0);
    if (id < 0) return false;
    const auto& b = body(id);
    Vec2 d = Vec2{b.x, b.y} - p;
    const Vec2 up = -gravity_.normalized();
    d = (d.lenSq() > 1e-6 ? d.normalized() : Vec2{0, 0}) + up;
    addVelocity(id, d.normalized() * (3.0 * s));
    return true;
}

bool MultiRigidStackFlingCase::onPinch(const Vec2& a, const Vec2& b, double s) {
    const Vec2 c = (a + b) * 0.5;
    for (int i = 0; i < world_->dynamicBodyCount(); ++i) {
        const Vec2 d = Vec2{body(i).x, body(i).y} - c;
        const double l = d.len();
        if (l < 1.5 && l > 1e-6) addVelocity(i, d / l * (3.0 * s * (1.0 - l / 1.5)));
    }
    return true;
}

bool MultiRigidStackFlingCase::onWind(const Vec3& w) {
    if (w.lenSq() > 0) world_->wakeAll();
    return true;
}

uint64_t MultiRigidStackFlingCase::stateHash() const {
    Hasher h;
    for (int i = 0; i < world_->dynamicBodyCount(); ++i) {
        const auto& b = body(i);
        h.add(b.x); h.add(b.y); h.add(b.th); h.add(b.vx); h.add(b.vy); h.add(b.w);
    }
    return h.h;
}

void MultiRigidStackFlingCase::fillSnapshot(BusinessCaseSnapshot& out) const {
    out.boundsMin = {0, 0, 0};
    out.boundsMax = {cfg_.width, cfg_.height, 0};
    for (int i = 0; i < world_->dynamicBodyCount(); ++i) {
        ThemeBodyTransform t;
        world_->getBodyTransform(i, t);
        BusinessBody b;
        b.shape = t.shape == ShapeType2D::Circle ? BusinessShape::Sphere
                : t.shape == ShapeType2D::RoundedRect ? BusinessShape::RoundedBox : BusinessShape::Box;
        b.pos = {t.x, t.y, 0};
        b.half = {t.hx, t.hy, 0};
        b.angle = t.th;
        b.tag = static_cast<int>(t.tag);
        b.sleeping = t.sleeping;
        out.bodies.push_back(b);
    }
}

// ============================================================================
// Case 5
// ============================================================================
WaterDropletWaveTouchCase::WaterDropletWaveTouchCase(const WaterDropletConfig& cfg) : cfg_(cfg) { reset(); }

void WaterDropletWaveTouchCase::reset() {
    resetCommon();
    const int n = std::max(9, cfg_.resolution);
    OceanWindowConfig win;
    win.nx = win.ny = n;
    win.dx = 2.0 * cfg_.poolHalf / (n - 1);
    win.originX = win.originZ = -cfg_.poolHalf;
    win.baseDepth = cfg_.poolDepth;
    win.edgeFade = 0.01;
    win.damping = 0.999;
    win.includeLocalFlow = true;
    surface_ = std::make_unique<OceanLayeredSurface>(GerstnerOceanSim(kG, 0.0), win);
    BuoyancyConfig bc;
    bc.linearDrag = 1.5;
    bc.angularDrag = 1.5;
    bc.writeWake = false;
    world_ = std::make_unique<BuoyancyWorld>(surface_.get(), bc);
    BuoyancyBody toy = BuoyancyWorld::makeBoxHull(cfg_.toyHalf, cfg_.toyDensity, 2, 1, 2);
    m_.expectedDraft = 2.0 * cfg_.toyHalf.y * cfg_.toyDensity / bc.waterDensity;
    toy.position = {0.3, cfg_.toyHalf.y - m_.expectedDraft, 0.2};
    world_->addBody(toy);
    volume0_ = water().totalVolume();
    wakeAccum_ = 0;
    entered_ = true;

    DropletSphConfig dc;
    dc.mode = DropletMode::ZeroGravityBlob;
    dc.smoothingH = 0.07;
    // Keep the default rest-density calibration when rescaling the smoothing length.
    dc.particleMass = 1.65 * (dc.smoothingH / 0.095) * (dc.smoothingH / 0.095);
    dc.surfaceTension = 3.0;
    dc.viscosity = 0.3;
    drops_ = std::make_unique<DropletSph2D>(dc);
    auto& ps = drops_->mutableParticles();
    ps.clear();
    const double sp = dc.smoothingH * 0.52;
    const int count = std::max(1, cfg_.droplets);
    for (int k = 0; k < count; ++k) {
        const double a = 2 * kPi * k / count + 0.3;
        const Vec2 c{0.5 * cfg_.glassWidth + 0.28 * cfg_.glassWidth * std::cos(a),
                     0.55 * cfg_.glassHeight + 0.22 * cfg_.glassHeight * std::sin(a)};
        for (int j = -2; j <= 2; ++j)
            for (int i = -2; i <= 2; ++i) {
                if (i * i + j * j > 4) continue;
                DropletParticle2D p;
                p.pos = c + Vec2{i * sp, j * sp};
                ps.push_back(p);
            }
    }
    measure();
}

double WaterDropletWaveTouchCase::surfaceHeight(double x, double z) const { return surface_->evalHeightAtXZ(x, z).height; }

void WaterDropletWaveTouchCase::inject(double x, double z, double radius, double amp) {
    auto& sw = surface_->shallowWater();
    const auto& win = surface_->window();
    const double cx = (x - win.originX) / win.dx, cz = (z - win.originZ) / win.dx;
    const double rc = std::max(1.5, radius / win.dx);
    const int span = static_cast<int>(std::ceil(4.0 * rc));
    const int ix = static_cast<int>(std::lround(cx)), iz = static_cast<int>(std::lround(cz));
    // Volume-conserving ripple: a central dip surrounded by a raised ring.
    double dip = 0, ring = 0;
    auto wd = [&](int i, int j) { const double d2 = ((i - cx) * (i - cx) + (j - cz) * (j - cz)) / (rc * rc); return std::exp(-d2); };
    auto wr = [&](int i, int j) { const double d = std::hypot(i - cx, j - cz) / rc; const double e = (d - 2.0) / 0.8; return std::exp(-e * e); };
    auto each = [&](auto fn) {
        for (int j = std::max(0, iz - span); j <= std::min(sw.ny() - 1, iz + span); ++j)
            for (int i = std::max(0, ix - span); i <= std::min(sw.nx() - 1, ix + span); ++i) fn(i, j);
    };
    each([&](int i, int j) { dip += wd(i, j); ring += wr(i, j); });
    if (dip <= 0 || ring <= 0) return;
    const double k = dip / ring;
    each([&](int i, int j) { sw.addHeight(i, j, amp * (k * wr(i, j) - wd(i, j))); });
}

void WaterDropletWaveTouchCase::wake(double x, double z, double radius, const Vec2& vel) {
    auto& sw = surface_->shallowWater();
    const auto& win = surface_->window();
    const double cx = (x - win.originX) / win.dx, cz = (z - win.originZ) / win.dx;
    const double rc = std::max(1.5, radius / win.dx);
    const int span = static_cast<int>(std::ceil(2.0 * rc));
    const int ix = static_cast<int>(std::lround(cx)), iz = static_cast<int>(std::lround(cz));
    for (int j = std::max(0, iz - span); j <= std::min(sw.ny() - 1, iz + span); ++j)
        for (int i = std::max(0, ix - span); i <= std::min(sw.nx() - 1, ix + span); ++i) {
            const double w = std::exp(-((i - cx) * (i - cx) + (j - cz) * (j - cz)) / (rc * rc));
            const double h = sw.height()[static_cast<size_t>(j * sw.nx() + i)];
            sw.addMomentum(i, j, vel.x * w * h, vel.y * w * h);
        }
}

void WaterDropletWaveTouchCase::ripple(double x, double z, double strength) {
    if (!std::isfinite(x) || !std::isfinite(z) || !std::isfinite(strength) || strength <= 0) return;
    const double lim = cfg_.poolHalf * 0.9;
    inject(clampVal(x, -lim, lim), clampVal(z, -lim, lim), 0.3, cfg_.rippleAmplitude * std::min(strength, 3.0));
    measure();
}

void WaterDropletWaveTouchCase::dropToy(double x, double z, double height) {
    if (!std::isfinite(x) || !std::isfinite(z) || !std::isfinite(height)) return;
    auto& b = world_->body(0);
    const double lim = cfg_.poolHalf - 0.4;
    b.position = {clampVal(x, -lim, lim), clampVal(height, 0.1, 2.0), clampVal(z, -lim, lim)};
    b.linearVelocity = {0, 0, 0};
    b.angularVelocity = {0, 0, 0};
    b.orientation = Quat::fromAxisAngle({1, 0, 0}, 0.15);
    b.lastSubmergedFraction = 0;
    entered_ = false;
}

void WaterDropletWaveTouchCase::stepDroplets(double dt) {
    auto& ps = drops_->mutableParticles();
    // Droplets slide along the tilted gravity direction, scaled by how far the device is tilted.
    const double tl = tiltDeviation().len();
    const Vec2 drive = tl > 0.3 ? gravity_.normalized() * ((tl - 0.3) * 0.35) : Vec2{0, 0};
    const Vec2 wind = gustTime_ > 0 ? Vec2{gust_.x, gust_.y} * 0.2 : Vec2{0, 0};
    const int sub = 2;
    const double h = dt / sub;
    const double pad = 0.02;
    for (int s = 0; s < sub; ++s) {
        for (auto& p : ps) {
            p.vel += (drive + wind) * h;
            p.vel = clampLen(p.vel * std::exp(-3.0 * h), 1.5);
        }
        drops_->step(h, 1);
        for (auto& p : ps) {
            if (p.pos.x < pad) { p.pos.x = pad; if (p.vel.x < 0) p.vel.x = 0; }
            if (p.pos.x > cfg_.glassWidth - pad) { p.pos.x = cfg_.glassWidth - pad; if (p.vel.x > 0) p.vel.x = 0; }
            if (p.pos.y < pad) { p.pos.y = pad; if (p.vel.y < 0) p.vel.y = 0; }
            if (p.pos.y > cfg_.glassHeight - pad) { p.pos.y = cfg_.glassHeight - pad; if (p.vel.y > 0) p.vel.y = 0; }
        }
    }
}

int WaterDropletWaveTouchCase::countClusters() const {
    const auto& ps = drops_->particles();
    const double h2 = drops_->config().smoothingH * drops_->config().smoothingH;
    std::vector<int> parent(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) parent[i] = static_cast<int>(i);
    auto find = [&](int i) { while (parent[static_cast<size_t>(i)] != i) { parent[static_cast<size_t>(i)] = parent[static_cast<size_t>(parent[static_cast<size_t>(i)])]; i = parent[static_cast<size_t>(i)]; } return i; };
    int clusters = static_cast<int>(ps.size());
    for (size_t i = 0; i < ps.size(); ++i)
        for (size_t j = i + 1; j < ps.size(); ++j) {
            if ((ps[i].pos - ps[j].pos).lenSq() >= h2) continue;
            const int a = find(static_cast<int>(i)), b = find(static_cast<int>(j));
            if (a != b) { parent[static_cast<size_t>(a)] = b; --clusters; }
        }
    return clusters;
}

void WaterDropletWaveTouchCase::advance(double dt) {
    auto& sw = surface_->shallowWater();
    const Vec2 tilt = tiltDeviation();
    // Tilt biases the pool: a horizontal body force on every water column.
    const Vec2 bias = clampLen(Vec2{tilt.x, 0.0} * 0.08, 1.0) + (gustTime_ > 0 ? Vec2{gust_.x, gust_.y + gust_.z} * 0.05 : Vec2{0, 0});
    if (bias.lenSq() > 1e-8) {
        for (int j = 0; j < sw.ny(); ++j)
            for (int i = 0; i < sw.nx(); ++i) {
                const double h = sw.height()[static_cast<size_t>(j * sw.nx() + i)];
                sw.addMomentum(i, j, bias.x * h * dt, bias.y * h * dt);
            }
    }
    if (touching_) {
        const Vec2 v = clampLen(pointerVel_, 3.0);
        wakeAccum_ += v.len() * dt;
        if (v.len() > 0.05) wake(touch_.x, touch_.y, 0.15, v * (4.0 * dt));
        if (wakeAccum_ > 0.12) {
            wakeAccum_ = 0;
            inject(touch_.x, touch_.y, 0.12, 0.5 * cfg_.rippleAmplitude);
        }
    }
    auto& b = world_->body(0);
    b.linearVelocity.x += bias.x * dt;
    b.linearVelocity.z += bias.y * dt;
    const double vy = b.linearVelocity.y;
    world_->step(dt);
    if (!entered_ && b.lastSubmergedFraction > 0.02) {
        entered_ = true;
        const double sp = std::max(0.0, -vy);
        inject(b.position.x, b.position.z, 0.25, std::min(0.08, 0.02 * sp));
        emitContact(0, -1, b.position, {0, 1, 0}, sp, b.mass * sp, b.halfExtents.x);
    }
    const double lim = cfg_.poolHalf - std::max(b.halfExtents.x, b.halfExtents.z) - 0.1;
    if (std::abs(b.position.x) > lim) { b.position.x = clampVal(b.position.x, -lim, lim); b.linearVelocity.x *= -0.2; }
    if (std::abs(b.position.z) > lim) { b.position.z = clampVal(b.position.z, -lim, lim); b.linearVelocity.z *= -0.2; }
    const double floorY = -cfg_.poolDepth + b.halfExtents.y;
    if (b.position.y < floorY) { b.position.y = floorY; b.linearVelocity.y = std::max(0.0, b.linearVelocity.y); }
    stepDroplets(dt);
    measure();
}

void WaterDropletWaveTouchCase::measure() {
    const auto& sw = water();
    const auto& hs = sw.height();
    double mean = 0;
    for (double h : hs) mean += h;
    mean /= static_cast<double>(hs.size());
    double wave = 0, left = 0, right = 0;
    int nl = 0, nr = 0;
    for (int j = 0; j < sw.ny(); ++j)
        for (int i = 0; i < sw.nx(); ++i) {
            const double h = hs[static_cast<size_t>(j * sw.nx() + i)];
            wave = std::max(wave, std::abs(h - mean));
            if (i < sw.nx() / 4) { left += h; ++nl; }
            if (i >= sw.nx() - sw.nx() / 4) { right += h; ++nr; }
        }
    m_.waveHeight = wave;
    m_.peakWaveHeight = std::max(m_.peakWaveHeight, wave);
    m_.waterBias = right / std::max(1, nr) - left / std::max(1, nl);
    m_.waterVolumeDrift = (sw.totalVolume() - volume0_) / volume0_;

    const auto& b = world_->body(0);
    m_.floatDraft = surfaceHeight(b.position.x, b.position.z) - (b.position.y - b.halfExtents.y);
    m_.floatHeave = b.position.y;
    m_.floatPitch = b.pitchDeg();
    m_.peakFloatTilt = std::max(m_.peakFloatTilt, b.orientation.tiltDeg());

    Vec2 c{0, 0};
    double ke = 0.5 * b.mass * b.linearVelocity.lenSq();
    double vmax = b.linearVelocity.len();
    int oob = 0;
    const auto& ps = drops_->particles();
    for (const auto& p : ps) {
        c += p.pos;
        ke += 0.5 * 0.001 * p.vel.lenSq();
        vmax = std::max(vmax, p.vel.len());
        if (p.pos.x < 0 || p.pos.y < 0 || p.pos.x > cfg_.glassWidth || p.pos.y > cfg_.glassHeight) ++oob;
    }
    m_.dropletCenter = c / static_cast<double>(std::max<size_t>(1, ps.size()));
    if (m_.frame % 6 == 0) m_.dropletClusters = countClusters();
    m_.outOfBounds = std::max(m_.outOfBounds, oob);
    m_.finite = m_.finite && !sw.hasNaN() && b.isFinite() && !drops_->hasNaN();
    setEnergy(ke, vmax);
}

bool WaterDropletWaveTouchCase::onShake(const Vec3& a) {
    const double s = clampVal(a.len() / 20.0, 0.2, 2.0);
    Rng rng(0xD0D0ULL + shakeCount_);
    for (int k = 0; k < 3; ++k)
        inject(rng.range(-1.0, 1.0) * cfg_.poolHalf * 0.7, rng.range(-1.0, 1.0) * cfg_.poolHalf * 0.7, 0.2, cfg_.rippleAmplitude * s);
    auto& b = world_->body(0);
    b.linearVelocity += Vec3{a.x, 0, a.y} * 0.03;
    b.angularVelocity += Vec3{0.05 * a.y, 0, 0.05 * a.x};
    for (auto& p : drops_->mutableParticles()) p.vel += Vec2{a.x, a.y} * 0.02;
    return true;
}

bool WaterDropletWaveTouchCase::onTouchDown(const Vec2& p) {
    if (std::abs(p.x) > cfg_.poolHalf || std::abs(p.y) > cfg_.poolHalf) return false;
    ripple(p.x, p.y, 1.0);
    wakeAccum_ = 0;
    return true;
}
void WaterDropletWaveTouchCase::onTouchMove(const Vec2&) {}

bool WaterDropletWaveTouchCase::onPoke(const Vec2& p, double s) {
    ripple(p.x, p.y, 1.5 * s);
    return true;
}

bool WaterDropletWaveTouchCase::onPinch(const Vec2& a, const Vec2& b, double s) {
    const Vec2 c = (a + b) * 0.5;
    dropToy(c.x, c.y, 0.6 * s + 0.2);
    return true;
}

bool WaterDropletWaveTouchCase::onWind(const Vec3&) { return true; }

uint64_t WaterDropletWaveTouchCase::stateHash() const {
    Hasher h;
    for (double v : water().height()) h.add(v);
    const auto& b = world_->body(0);
    h.add(b.position); h.add(b.orientation); h.add(b.linearVelocity); h.add(b.angularVelocity);
    for (const auto& p : drops_->particles()) { h.add(p.pos); h.add(p.vel); }
    return h.h;
}

void WaterDropletWaveTouchCase::fillSnapshot(BusinessCaseSnapshot& out) const {
    out.is3D = true;
    const double H = cfg_.poolHalf;
    out.boundsMin = {-H, -cfg_.poolDepth, -H};
    out.boundsMax = {H, 1.0, H};
    const int n = water().nx();
    BusinessMesh m;
    m.positions.resize(static_cast<size_t>(n * n));
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const double x = -H + 2 * H * i / (n - 1), z = -H + 2 * H * j / (n - 1);
            m.positions[static_cast<size_t>(j * n + i)] = {x, surfaceHeight(x, z), z};
        }
    for (int j = 0; j + 1 < n; ++j)
        for (int i = 0; i + 1 < n; ++i) {
            const uint32_t q = static_cast<uint32_t>(j * n + i), w = static_cast<uint32_t>(n);
            m.indices.insert(m.indices.end(), {q, q + w, q + 1, q + 1, q + w, q + w + 1});
        }
    out.meshes.push_back(std::move(m));
    const auto& t = world_->body(0);
    BusinessBody b;
    b.pos = t.position; b.half = t.halfExtents; b.rot = t.orientation; b.tag = 0;
    out.bodies.push_back(b);
    BusinessBody floor;
    floor.pos = {0, -cfg_.poolDepth - 0.05, 0}; floor.half = {H, 0.05, H}; floor.tag = 1;
    out.bodies.push_back(floor);
    // Screen glass stands behind the pool.
    const double gz = -H - 0.3, gx0 = -0.5 * cfg_.glassWidth, gy0 = 0.1;
    BusinessBody glass;
    glass.pos = {0, gy0 + 0.5 * cfg_.glassHeight, gz - 0.03};
    glass.half = {0.5 * cfg_.glassWidth, 0.5 * cfg_.glassHeight, 0.01};
    glass.tag = 2;
    out.bodies.push_back(glass);
    for (const auto& p : drops_->particles())
        out.particles.push_back({{gx0 + p.pos.x, gy0 + p.pos.y, gz}, fl(0.35 * drops_->config().smoothingH), 0.0f, 0});
    out.touchPoint = {touch_.x, surfaceHeight(touch_.x, touch_.y), touch_.y};
}

// ============================================================================
// Runner
// ============================================================================
BusinessCaseRunner::BusinessCaseRunner(BusinessCaseKind kind) { select(kind); }

void BusinessCaseRunner::select(BusinessCaseKind kind) {
    switch (kind) {
    case BusinessCaseKind::AcrylicQuicksandLiquid: case_ = std::make_unique<AcrylicQuicksandLiquidCase>(); break;
    case BusinessCaseKind::SquishyPetGummy: case_ = std::make_unique<SquishyPetGummyCase>(); break;
    case BusinessCaseKind::ClothRibbonCharm: case_ = std::make_unique<ClothRibbonCharmCase>(); break;
    case BusinessCaseKind::MultiRigidStackFling: case_ = std::make_unique<MultiRigidStackFlingCase>(); break;
    case BusinessCaseKind::WaterDropletWaveTouch: case_ = std::make_unique<WaterDropletWaveTouchCase>(); break;
    default: case_ = std::make_unique<AcrylicQuicksandLiquidCase>(); break;
    }
}

void BusinessCaseRunner::adopt(std::unique_ptr<BusinessCase> c) { if (c) case_ = std::move(c); }

} // namespace mphys
