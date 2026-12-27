#include "mphys/coupled_scenes.hpp"
#include "mphys/collision3d.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

namespace mphys {

namespace {

bool fin(const Vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

struct Hasher {
    uint64_t h = 1469598103934665603ULL;
    void bytes(const void* p, size_t n) {
        const auto* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    }
    void add(double v) { bytes(&v, sizeof v); }
    void add(float v) { bytes(&v, sizeof v); }
    void add(const Vec3& v) { add(v.x); add(v.y); add(v.z); }
    void add(const Quat& q) { add(q.w); add(q.x); add(q.y); add(q.z); }
};

Vec3 quatDelta(const Quat& a, const Quat& b) {
    const Quat d = b * a.conjugate();
    const double s = d.w < 0.0 ? -2.0 : 2.0;
    return {s * d.x, s * d.y, s * d.z};
}

Vec3 clampLen(const Vec3& v, double m) {
    const double l = v.len();
    return l > m ? v * (m / l) : v;
}

CoupledRigid makeSphere(double r, double mass, const Vec3& p) {
    CoupledRigid c;
    c.shape = CoupledShape::Sphere;
    c.radius = r;
    c.body.pos = p;
    c.body.halfExtents = {r, r, r};
    c.body.mass = mass;
    c.body.invMass = 1.0 / mass;
    const double I = 0.4 * mass * r * r;
    c.body.inertiaBody = {I, I, I};
    c.body.invInertiaBody = {1 / I, 1 / I, 1 / I};
    c.prevPos = c.kinTarget = c.kinStart = p;
    return c;
}

CoupledRigid makeBox(const Vec3& size, double mass, const Vec3& p, const Quat& q = Quat::identity()) {
    CoupledRigid c;
    c.shape = CoupledShape::Box;
    c.body = RigidBody3D::makeBox(size.x, size.y, size.z, mass / (size.x * size.y * size.z), p, q);
    c.radius = c.body.halfExtents.len();
    c.prevPos = c.kinTarget = c.kinStart = p;
    c.prevRot = q;
    return c;
}

// Closest point on triangle abc to p, with barycentric weights.
Vec3 closestOnTri(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c, double w[3]) {
    const Vec3 ab = b - a, ac = c - a, ap = p - a;
    auto set = [&](double u, double v, double t) { w[0] = u; w[1] = v; w[2] = t; return a * u + b * v + c * t; };
    const double d1 = ab.dot(ap), d2 = ac.dot(ap);
    if (d1 <= 0 && d2 <= 0) return set(1, 0, 0);
    const Vec3 bp = p - b;
    const double d3 = ab.dot(bp), d4 = ac.dot(bp);
    if (d3 >= 0 && d4 <= d3) return set(0, 1, 0);
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { const double v = d1 / (d1 - d3); return set(1 - v, v, 0); }
    const Vec3 cp = p - c;
    const double d5 = ab.dot(cp), d6 = ac.dot(cp);
    if (d6 >= 0 && d5 <= d6) return set(0, 0, 1);
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { const double v = d2 / (d2 - d6); return set(1 - v, 0, v); }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        const double v = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return set(0, 1 - v, v);
    }
    const double den = 1.0 / (va + vb + vc);
    const double v = vb * den, t = vc * den;
    return set(1 - v - t, v, t);
}

double rigidInvMassAt(const CoupledRigid& r, const Vec3& arm, const Vec3& n) {
    if (r.kinematic) return 0.0;
    const Vec3 rn = cross3(arm, n);
    return r.body.invMass + rn.dot(r.body.invInertiaWorld() * rn);
}

void moveRigidAt(CoupledRigid& r, const Vec3& arm, const Vec3& corr) {
    if (r.kinematic) return;
    r.body.pos += corr * r.body.invMass;
    const Vec3 dth = r.body.invInertiaWorld() * cross3(arm, corr);
    r.body.rot = r.body.rot.integrateOmega(dth, 1.0);
}

void fillSoftMetrics(CoupledMetrics& m, const RigidSoftCoupler& c) {
    const auto& s = c.soft();
    const auto& mesh = s.mesh();
    const auto& pos = s.positions();
    m.minDetF = s.minTetDetF();
    m.worstMinDetF = std::min(m.worstMinDetF, m.minDetF);
    int inv = 0;
    for (const auto& t : mesh.tets)
        if (signedTetVolume(pos[t.v[0]], pos[t.v[1]], pos[t.v[2]], pos[t.v[3]]) <= 0.0) ++inv;
    m.invertedElements = std::max(m.invertedElements, inv);
    m.volumeRatio = s.totalVolumeRatio();
    m.volumeRecovery = clampVal(1.0 - std::abs(m.volumeRatio - 1.0), 0.0, 1.0);
    m.shapeRecovery = softShapeRecovery(mesh, pos);
    m.strain = std::max(0.0, 1.0 - c.height() / c.restHeight());
    m.peakStrain = std::max(m.peakStrain, m.strain);
    m.softCompression = c.indentation();
    m.peakSoftCompression = std::max(m.peakSoftCompression, m.softCompression);
    m.couplingImpulse = c.totalImpulse;
    m.activeContacts = c.lastContacts;
    m.maxPenetration = std::max(m.maxPenetration, c.lastPenetration);
}

void energyOf(CoupledMetrics& m, const RigidSoftCoupler& c, double g) {
    const auto& s = c.soft();
    const auto& mesh = s.mesh();
    double ke = 0, pe = 0, vmax = 0;
    bool ok = true;
    for (size_t i = 0; i < mesh.invMass.size(); ++i) {
        const Vec3& p = s.positions()[i];
        const Vec3& v = s.velocities()[i];
        ok = ok && fin(p) && fin(v);
        if (mesh.invMass[i] <= 0) continue;
        const double mass = 1.0 / mesh.invMass[i];
        ke += 0.5 * mass * v.lenSq();
        pe += mass * g * p.y;
        vmax = std::max(vmax, v.len());
    }
    for (const auto& r : c.rigids) {
        if (!r.enabled) continue;
        ok = ok && fin(r.body.pos) && fin(r.body.vel) && fin(r.body.omega);
        if (r.kinematic) continue;
        const Vec3 wl = r.body.rot.conjugate().rotate(r.body.omega);
        ke += 0.5 * r.body.mass * r.body.vel.lenSq();
        ke += 0.5 * (r.body.inertiaBody.x * wl.x * wl.x + r.body.inertiaBody.y * wl.y * wl.y + r.body.inertiaBody.z * wl.z * wl.z);
        pe += r.body.mass * g * r.body.pos.y;
        vmax = std::max(vmax, r.body.vel.len());
    }
    m.finite = m.finite && ok;
    m.kineticEnergy = ke;
    m.potentialEnergy = pe;
    m.peakKineticEnergy = std::max(m.peakKineticEnergy, ke);
    m.maxSpeed = vmax;
}

uint64_t hashCoupler(const RigidSoftCoupler& c) {
    Hasher h;
    for (const auto& p : c.soft().positions()) h.add(p);
    for (const auto& v : c.soft().velocities()) h.add(v);
    for (const auto& r : c.rigids) { h.add(r.body.pos); h.add(r.body.rot); h.add(r.body.vel); h.add(r.body.omega); }
    return h.h;
}

} // namespace

const char* coupledSceneName(CoupledSceneKind kind) {
    switch (kind) {
    case CoupledSceneKind::RigidSoft: return "rigid_soft";
    case CoupledSceneKind::FluidSolid: return "fluid_solid";
    case CoupledSceneKind::ClothContact: return "cloth_contact";
    case CoupledSceneKind::SoftRecovery: return "soft_recovery";
    }
    return "unknown";
}

void CoupledScene::resetCommon() {
    m_ = CoupledMetrics{};
    events_.reset();
    wind_ = {0, 0, 0};
    dragActive_ = false;
    dragTarget_ = {0, 0, 0};
}

void CoupledScene::step(double dt) {
    if (!std::isfinite(dt) || dt <= 0.0) return;
    dt = std::min(dt, 1.0 / 20.0);
    ++m_.frame;
    m_.time += dt;
    events_.setStepId(static_cast<uint64_t>(m_.frame));
    events_.setTime(m_.time);
    advance(dt);
    m_.eventCount = events_.totalEmitted();
}

bool CoupledScene::interact(const CoupledInteraction& in) {
    if (!fin(in.position) || !fin(in.vector) || !std::isfinite(in.strength)) return false;
    bool ok = false;
    switch (in.kind) {
    case CoupledInteractionKind::Impulse: ok = onImpulse(in); break;
    case CoupledInteractionKind::DragBegin:
        if (dragActive_) onDragEnd();
        dragActive_ = onDragBegin(in.position);
        ok = dragActive_;
        break;
    case CoupledInteractionKind::DragMove:
        if (dragActive_) { dragTarget_ = in.position; ok = true; }
        break;
    case CoupledInteractionKind::DragEnd:
        if (dragActive_) { onDragEnd(); dragActive_ = false; ok = true; }
        break;
    case CoupledInteractionKind::Wind:
        wind_ = clampLen(in.vector * in.strength, 15.0);
        onWind();
        ok = true;
        break;
    case CoupledInteractionKind::Drop: ok = onDrop(in); break;
    }
    if (ok) ++m_.interactionCount;
    return ok;
}

void CoupledScene::emitContact(int a, int b, const Vec3& p, const Vec3& n, double speed, double impulse, double radius) {
    PhysicsEvent e;
    e.time = m_.time;
    e.type = PhysicsEventType::ContactBegin;
    e.intensity = speed;
    e.x = p.x; e.y = p.y;
    e.bodyA = a; e.bodyB = b;
    e.stepId = events_.stepId();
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
// Shared helpers
// ============================================================================
TetMesh3D makeCoupledTetBox(int nx, int ny, int nz, const Vec3& extents, const Vec3& origin, double totalMass) {
    TetMesh3D mesh = makeTetCubeMesh(nx, ny, nz, 1.0, {0, 0, 0}, totalMass);
    for (auto& p : mesh.restPos)
        p = {origin.x + p.x * extents.x, origin.y + p.y * extents.y, origin.z + p.z * extents.z};
    for (auto& t : mesh.tets)
        t.restVol = signedTetVolume(mesh.restPos[t.v[0]], mesh.restPos[t.v[1]], mesh.restPos[t.v[2]], mesh.restPos[t.v[3]]);
    for (auto& e : mesh.edges) e.restLen = (mesh.restPos[e.a] - mesh.restPos[e.b]).len();
    return mesh;
}

double coupledRigidDistance(const CoupledRigid& r, const Vec3& p, Vec3* n) {
    const Vec3 d = p - r.body.pos;
    if (r.shape == CoupledShape::Sphere) {
        const double l = d.len();
        if (n) *n = l > 1e-12 ? d / l : Vec3{0, -1, 0};
        return l - r.radius;
    }
    const Vec3 l = r.body.rot.conjugate().rotate(d);
    const Vec3& h = r.body.halfExtents;
    const Vec3 q{clampVal(l.x, -h.x, h.x), clampVal(l.y, -h.y, h.y), clampVal(l.z, -h.z, h.z)};
    const Vec3 o = l - q;
    const double ol = o.len();
    if (ol > 1e-12) {
        if (n) *n = r.body.rot.rotate(o / ol);
        return ol;
    }
    const double px = h.x - std::abs(l.x), py = h.y - std::abs(l.y), pz = h.z - std::abs(l.z);
    Vec3 ln{0, 0, 0};
    double depth;
    if (px <= py && px <= pz) { ln.x = l.x >= 0 ? 1 : -1; depth = px; }
    else if (py <= pz) { ln.y = l.y >= 0 ? 1 : -1; depth = py; }
    else { ln.z = l.z >= 0 ? 1 : -1; depth = pz; }
    if (n) *n = r.body.rot.rotate(ln);
    return -depth;
}

double softShapeRecovery(const TetMesh3D& mesh, const std::vector<Vec3>& pos) {
    const size_t n = pos.size();
    if (n == 0 || mesh.restPos.size() != n) return 0.0;
    Vec3 c0{0, 0, 0}, c1{0, 0, 0};
    for (size_t i = 0; i < n; ++i) { c0 += mesh.restPos[i]; c1 += pos[i]; }
    c0 = c0 / static_cast<double>(n);
    c1 = c1 / static_cast<double>(n);
    // Covariance A = sum (x - c1)(r - c0)^T
    Mat3 A = Mat3::diagonal(0, 0, 0);
    double size = 0;
    for (size_t i = 0; i < n; ++i) {
        const Vec3 r = mesh.restPos[i] - c0, x = pos[i] - c1;
        const double rv[3] = {r.x, r.y, r.z}, xv[3] = {x.x, x.y, x.z};
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) A.m[a][b] += xv[a] * rv[b];
        size += r.lenSq();
    }
    size = std::sqrt(size / static_cast<double>(n));
    // Iterative rotation extraction (Mueller et al. 2016).
    Quat q = Quat::identity();
    for (int it = 0; it < 30; ++it) {
        const Mat3 R = q.toMat3();
        Vec3 om{0, 0, 0};
        double den = 0;
        for (int k = 0; k < 3; ++k) { om += cross3(R.col(k), A.col(k)); den += R.col(k).dot(A.col(k)); }
        om = om / (std::abs(den) + 1e-12);
        const double w = om.len();
        if (w < 1e-10) break;
        q = (Quat::fromAxisAngle(om / w, w) * q).normalized();
    }
    double err = 0;
    for (size_t i = 0; i < n; ++i) err += ((pos[i] - c1) - q.rotate(mesh.restPos[i] - c0)).lenSq();
    err = std::sqrt(err / static_cast<double>(n));
    return clampVal(1.0 - err / std::max(size, 1e-9), 0.0, 1.0);
}

// ============================================================================
// RigidSoftCoupler
// ============================================================================
void RigidSoftCoupler::build(const TetMesh3D& mesh, double edgeCompliance, double volCompliance, double floor) {
    floorY = floor;
    soft_ = std::make_unique<XPBDTetSoftBody>(mesh, edgeCompliance, volCompliance,
                                              floorEnabled ? floor : -1e9);
    soft_->setVelocityRetention(1.0);
    soft_->setCouplingHook([this](std::vector<Vec3>& p, const std::vector<Vec3>& prev, double h) { couple(p, prev, h, true); });
    soft_->setIterationHook([this](std::vector<Vec3>& p, const std::vector<Vec3>& prev, double h) { couple(p, prev, h, false); });
    inSubstep_ = false;
    rigids.clear();
    grab_.clear();
    grabRigid_ = -1;
    totalImpulse = 0;
    lastContacts = 0;
    lastPenetration = 0;
    begins.clear();
    wasTouching_.clear();

    Vec3 c{0, 0, 0};
    double lo = 1e9, hi = -1e9;
    for (const auto& p : mesh.restPos) { c += p; lo = std::min(lo, p.y); hi = std::max(hi, p.y); }
    c = c / static_cast<double>(mesh.restPos.size());
    restHeight_ = hi - lo;

    surface = mesh.surfaceTriangles;
    std::set<int> verts;
    std::set<std::pair<int, int>> edges;
    for (size_t i = 0; i + 2 < surface.size(); i += 3) {
        const Vec3& a = mesh.restPos[surface[i]];
        const Vec3& b = mesh.restPos[surface[i + 1]];
        const Vec3& d = mesh.restPos[surface[i + 2]];
        if (cross3(b - a, d - a).dot((a + b + d) / 3.0 - c) < 0) std::swap(surface[i + 1], surface[i + 2]);
        for (int k = 0; k < 3; ++k) {
            const int u = surface[i + k], v = surface[i + (k + 1) % 3];
            verts.insert(u);
            edges.insert({std::min(u, v), std::max(u, v)});
        }
    }
    surfaceVerts_.assign(verts.begin(), verts.end());
    baseInvMass_ = mesh.invMass;
    topVerts_.clear();
    for (int v : surfaceVerts_) if (mesh.restPos[v].y > hi - 1e-9) topVerts_.push_back(v);
    surfaceEdges_.assign(edges.begin(), edges.end());
}

double RigidSoftCoupler::height() const {
    double lo = 1e9, hi = -1e9;
    for (const auto& p : soft_->positions()) { lo = std::min(lo, p.y); hi = std::max(hi, p.y); }
    return hi - lo;
}

double RigidSoftCoupler::indentation() const {
    const auto& pos = soft_->positions();
    double lo = 1e9;
    for (const auto& p : pos) lo = std::min(lo, p.y);
    double worst = 0;
    for (int v : topVerts_) worst = std::max(worst, 1.0 - (pos[v].y - lo) / restHeight_);
    return worst;
}

Vec3 RigidSoftCoupler::softCenter() const {
    Vec3 c{0, 0, 0};
    for (const auto& p : soft_->positions()) c += p;
    return c / static_cast<double>(soft_->positions().size());
}

Vec3 RigidSoftCoupler::softMomentum() const {
    Vec3 m{0, 0, 0};
    const auto& w = soft_->mesh().invMass;
    for (size_t i = 0; i < w.size(); ++i) if (w[i] > 0) m += soft_->velocities()[i] / w[i];
    return m;
}

double RigidSoftCoupler::softMass() const {
    double m = 0;
    for (double w : soft_->mesh().invMass) if (w > 0) m += 1.0 / w;
    return m;
}

void RigidSoftCoupler::grabSoft(const Vec3& p, double radius) {
    releaseGrab();
    const auto& pos = soft_->positions();
    int best = -1;
    double bd = 1e18;
    for (int v : surfaceVerts_) {
        const double d = (pos[v] - p).lenSq();
        if (d < bd) { bd = d; best = v; }
    }
    if (best < 0) return;
    const Vec3 anchor = pos[best];
    for (size_t i = 0; i < pos.size(); ++i) {
        const Vec3 o = pos[i] - anchor;
        if (o.len() <= radius) grab_.push_back({static_cast<int>(i), o});
    }
    grabTarget = anchor;
}

void RigidSoftCoupler::grabRigidBody(int i) {
    releaseGrab();
    if (i < 0 || i >= static_cast<int>(rigids.size())) return;
    grabRigid_ = i;
    grabTarget = rigids[static_cast<size_t>(i)].body.pos;
}

void RigidSoftCoupler::setBaseAnchored(bool on) {
    const auto& rest = soft_->mesh().restPos;
    double lo = 1e9;
    for (const auto& p : rest) lo = std::min(lo, p.y);
    for (size_t i = 0; i < rest.size(); ++i) {
        if (rest[i].y > lo + 1e-9) continue;
        soft_->setInvMass(static_cast<int>(i), on ? 0.0 : baseInvMass_[i]);
        soft_->mutableVelocities()[i] = {0, 0, 0};
    }
}

void RigidSoftCoupler::releaseGrab() {
    grab_.clear();
    grabRigid_ = -1;
}

void RigidSoftCoupler::step(double dt, int substeps, int iterations, double gravityY) {
    gravity_ = gravityY;
    subCount_ = std::max(1, substeps);
    subIndex_ = 0;
    lastContacts = 0;
    begins.clear();
    wasTouching_.resize(rigids.size(), 0);
    for (size_t i = 0; i < rigids.size(); ++i) {
        auto& r = rigids[i];
        wasTouching_[i] = r.touching ? 1 : 0;
        r.touching = false;
        r.contactImpulse = 0;
        r.kinStart = r.body.pos;
    }
    soft_->step(dt, subCount_, iterations, gravityY);

    lastPenetration = 0;
    const auto& pos = soft_->positions();
    for (size_t i = 0; i < rigids.size(); ++i) {
        auto& r = rigids[i];
        if (!r.enabled) continue;
        for (int v : surfaceVerts_) {
            const double sd = coupledRigidDistance(r, pos[v]);
            lastPenetration = std::max(lastPenetration, -sd);
            if (sd < skin_ + 0.01) ++lastContacts;
        }
        if (r.touching && !wasTouching_[i]) {
            const Vec3 n = (r.body.pos - softCenter()).normalized();
            begins.push_back({static_cast<int>(i), r.body.pos - n * r.radius, n, r.body.vel.len(), r.contactImpulse});
        }
    }
}

void RigidSoftCoupler::contact(CoupledRigid& r, std::vector<Vec3>& pos, const std::vector<Vec3>& prev,
                               const int* ids, const double* w, int count, const Vec3& n, double depth, double h) {
    const auto& inv = soft_->mesh().invMass;
    Vec3 p{0, 0, 0}, pp{0, 0, 0};
    double ws = 0;
    for (int k = 0; k < count; ++k) {
        p += pos[ids[k]] * w[k];
        pp += prev[ids[k]] * w[k];
        ws += w[k] * w[k] * inv[ids[k]];
    }
    const Vec3 arm = p - r.body.pos;
    const double wr = rigidInvMassAt(r, arm, n);
    const double wsum = ws + wr;
    if (wsum < 1e-14) return;
    const double lam = depth / wsum;
    for (int k = 0; k < count; ++k) pos[ids[k]] += n * (lam * w[k] * inv[ids[k]]);
    moveRigidAt(r, arm, n * (-lam));
    r.touching = true;
    r.contactImpulse += lam / h;
    totalImpulse += lam / h;

    if (friction <= 0) return;
    const Vec3 rigidMove = (r.body.pos - r.prevPos) + cross3(quatDelta(r.prevRot, r.body.rot), arm);
    Vec3 rel = (p + n * (lam * ws) - pp) - rigidMove;
    rel -= n * rel.dot(n);
    const double tl = rel.len();
    if (tl < 1e-12) return;
    const Vec3 t = rel / tl;
    const double wt = ws + rigidInvMassAt(r, arm, t);
    const double corr = std::min(tl, friction * depth);
    const double lt = corr / wt;
    for (int k = 0; k < count; ++k) pos[ids[k]] -= t * (lt * w[k] * inv[ids[k]]);
    moveRigidAt(r, arm, t * lt);
}

void RigidSoftCoupler::guardInversion(std::vector<Vec3>& pos) {
    const auto& mesh = soft_->mesh();
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& t : mesh.tets) {
            const int i0 = t.v[0], i1 = t.v[1], i2 = t.v[2], i3 = t.v[3];
            const Vec3 p0 = pos[i0], p1 = pos[i1], p2 = pos[i2], p3 = pos[i3];
            const double vol = signedTetVolume(p0, p1, p2, p3);
            const double target = minDetGuard * t.restVol;
            if (vol >= target) continue;
            const Vec3 g[4] = {cross3(p3 - p1, p2 - p1) / 6.0, cross3(p2 - p0, p3 - p0) / 6.0,
                               cross3(p3 - p0, p1 - p0) / 6.0, cross3(p1 - p0, p2 - p0) / 6.0};
            double ws = 0;
            for (int k = 0; k < 4; ++k) ws += mesh.invMass[t.v[k]] * g[k].lenSq();
            if (ws < 1e-16) continue;
            const double dl = (target - vol) / ws;
            for (int k = 0; k < 4; ++k) pos[t.v[k]] += g[k] * (dl * mesh.invMass[t.v[k]]);
        }
    }
}

void RigidSoftCoupler::couple(std::vector<Vec3>& pos, const std::vector<Vec3>& prev, double h, bool last) {
    if (!inSubstep_) { beginSubstep(pos, prev, h); inSubstep_ = true; }
    const auto& inv = soft_->mesh().invMass;
    for (const auto& g : grab_) {
        if (inv[g.v] <= 0) continue;
        const Vec3 d = grabTarget + g.offset - pos[g.v];
        pos[g.v] += clampLen(d * grabStiffness, 2.0 * h);
    }
    if (minDetGuard > 0) guardInversion(pos);
    lastPass_ = last;
    solveContacts(pos, prev, h);
    if (!last) return;
    inSubstep_ = false;
    for (auto& r : rigids) {
        if (!r.enabled || r.kinematic) continue;
        r.body.vel = (r.body.pos - r.prevPos) / h;
        r.body.omega = quatDelta(r.prevRot, r.body.rot) / h;
        if (rigidDamping > 0) {
            const double k = std::exp(-rigidDamping * h);
            r.body.vel = r.body.vel * k;
            r.body.omega = r.body.omega * std::exp(-4.0 * rigidDamping * h);
        }
    }
}

void RigidSoftCoupler::beginSubstep(std::vector<Vec3>& pos, const std::vector<Vec3>& prev, double h) {
    ++subIndex_;
    const double alpha = static_cast<double>(subIndex_) / subCount_;
    const auto& inv = soft_->mesh().invMass;

    for (auto& r : rigids) {
        if (!r.enabled) continue;
        r.prevPos = r.body.pos;
        r.prevRot = r.body.rot;
        if (r.kinematic) {
            r.body.pos = r.kinStart + (r.kinTarget - r.kinStart) * alpha;
            r.body.vel = (r.body.pos - r.prevPos) / h;
            continue;
        }
        r.body.vel.y += gravity_ * h;
        if (windDrag > 0) r.body.vel += (wind - r.body.vel) * std::min(1.0, windDrag * 0.2 * h);
        r.body.vel = clampLen(r.body.vel, maxRigidSpeed);
        r.body.pos += r.body.vel * h;
        r.body.rot = r.body.rot.integrateOmega(r.body.omega, h);
    }

    if (windDrag > 0 && wind.lenSq() > 0) {
        const double k = std::min(1.0, windDrag * h);
        for (size_t i = 0; i < pos.size(); ++i) {
            if (inv[i] <= 0) continue;
            const Vec3 v = (pos[i] - prev[i]) / h;
            pos[i] += (wind - v) * (k * h);
        }
    }


    if (grabRigid_ >= 0 && grabRigid_ < static_cast<int>(rigids.size())) {
        auto& r = rigids[static_cast<size_t>(grabRigid_)];
        const Vec3 d = grabTarget - r.body.pos;
        r.body.pos += clampLen(d * grabStiffness, 4.0 * h);
        r.body.rot = r.prevRot;
    }

    if (softDamping > 0) {
        Vec3 mean{0, 0, 0};
        double ms = 0;
        for (size_t i = 0; i < pos.size(); ++i) {
            if (inv[i] <= 0) continue;
            mean += (pos[i] - prev[i]) / inv[i];
            ms += 1.0 / inv[i];
        }
        if (ms > 0) {
            mean = mean / ms;
            const double k = 1.0 - std::exp(-softDamping * h);
            for (size_t i = 0; i < pos.size(); ++i) {
                if (inv[i] <= 0) continue;
                pos[i] -= ((pos[i] - prev[i]) - mean) * k;
            }
        }
    }
    if (softDrag > 0 || maxSoftSpeed > 0) {
        const double k = std::exp(-softDrag * h);
        for (size_t i = 0; i < pos.size(); ++i) {
            if (inv[i] <= 0) continue;
            Vec3 d = (pos[i] - prev[i]) * k;
            if (maxSoftSpeed > 0) d = clampLen(d, maxSoftSpeed * h);
            pos[i] = prev[i] + d;
        }
    }
}

void RigidSoftCoupler::solveContacts(std::vector<Vec3>& pos, const std::vector<Vec3>& prev, double h) {
    const auto& inv = soft_->mesh().invMass;
    {
        for (auto& r : rigids) {
            if (!r.enabled) continue;
            const double reach = r.radius + skin_ + 0.5;
            if (r.shape == CoupledShape::Sphere) {
                const bool flip = (subIndex_ & 1) != 0;
                const size_t nt = surface.size() / 3;
                for (size_t ti = 0; ti < nt; ++ti) {
                    const size_t i = 3 * (flip ? nt - 1 - ti : ti);
                    const int ids[3] = {surface[i], surface[i + 1], surface[i + 2]};
                    const Vec3 a = pos[ids[0]], b = pos[ids[1]], c = pos[ids[2]];
                    if ((a - r.body.pos).lenSq() > reach * reach) continue;
                    double w[3];
                    const Vec3 q = closestOnTri(r.body.pos, a, b, c, w);
                    const Vec3 d = q - r.body.pos;
                    const double l = d.len();
                    const double R = r.radius + skin_;
                    if (l >= R) continue;
                    const Vec3 tn = cross3(b - a, c - a).normalized();
                    Vec3 n = l > 1e-9 ? d / l : -tn;
                    double depth = R - l;
                    // Centre crossed behind the surface: restore it to the outside.
                    if (tn.lenSq() > 0 && (r.body.pos - q).dot(tn) < 0 && w[0] > 0 && w[1] > 0 && w[2] > 0) {
                        n = -tn;
                        depth = R + l;
                    }
                    contact(r, pos, prev, ids, w, 3, n, depth, h);
                }
            } else {
                const double one = 1.0;
                const bool flip = (subIndex_ & 1) != 0;
                const size_t nv = surfaceVerts_.size();
                for (size_t vi = 0; vi < nv; ++vi) {
                    const int v = surfaceVerts_[flip ? nv - 1 - vi : vi];
                    Vec3 n;
                    const double sd = coupledRigidDistance(r, pos[v], &n) - skin_;
                    if (sd >= 0) continue;
                    double depth = -sd;
                    // Prefer the exit side the vertex came from.
                    const Vec3 before = prev[v] - (r.prevPos - r.body.pos);
                    Vec3 nb;
                    const double sb = coupledRigidDistance(r, before, &nb);
                    if (sb > 0 && nb.dot(n) < 0.5) {
                        const double alt = sb - (pos[v] - before).dot(nb);
                        if (alt < skin_) { n = nb; depth = skin_ - alt; }
                    }
                    contact(r, pos, prev, &v, &one, 1, n, depth, h);
                }
                const double half[2] = {0.5, 0.5};
                for (const auto& e : surfaceEdges_) {
                    const int ids[2] = {e.first, e.second};
                    const Vec3 mid = (pos[ids[0]] + pos[ids[1]]) * 0.5;
                    Vec3 n;
                    const double sd = coupledRigidDistance(r, mid, &n) - skin_;
                    if (sd < 0) contact(r, pos, prev, ids, half, 2, n, -sd, h);
                }
                const double third[3] = {1.0 / 3, 1.0 / 3, 1.0 / 3};
                for (size_t i = 0; i + 2 < surface.size(); i += 3) {
                    const int ids[3] = {surface[i], surface[i + 1], surface[i + 2]};
                    const Vec3 mid = (pos[ids[0]] + pos[ids[1]] + pos[ids[2]]) / 3.0;
                    Vec3 n;
                    const double sd = coupledRigidDistance(r, mid, &n) - skin_;
                    if (sd < 0) contact(r, pos, prev, ids, third, 3, n, -sd, h);
                }
            }
        }
        if (floorEnabled) {
            for (size_t i = 0; i < pos.size(); ++i) {
                if (inv[i] <= 0 || pos[i].y > floorY + 1e-6) continue;
                // XPBD has already projected the vertex, so estimate the support load from gravity.
                const double depth = std::max(floorY - pos[i].y, 0.0) + (lastPass_ ? 3.0 * std::abs(gravity_) * h * h : 0.0);
                pos[i].y = floorY;
                Vec3 t = pos[i] - prev[i];
                t.y = 0;
                const double tl = t.len();
                if (tl > 1e-12) pos[i] -= t * (std::min(tl, floorFriction * depth) / tl);
            }
        }
        resolveRigidWorld();
    }
}

void RigidSoftCoupler::resolveRigidWorld() {
    for (auto& r : rigids) {
        if (!r.enabled || r.kinematic) continue;
        if (floorEnabled) {
            Vec3 low;
            if (r.shape == CoupledShape::Sphere) {
                low = r.body.pos - Vec3{0, r.radius, 0};
            } else {
                const OBB3D obb(r.body.pos, r.body.halfExtents, r.body.rot);
                low = obb.support({0, -1, 0});
            }
            if (low.y < floorY) {
                const double depth = floorY - low.y;
                const Vec3 up{0, 1, 0};
                const Vec3 arm = low - r.body.pos;
                const double lam = depth / rigidInvMassAt(r, arm, up);
                moveRigidAt(r, arm, up * lam);
                Vec3 t = (r.body.pos - r.prevPos) + cross3(quatDelta(r.prevRot, r.body.rot), arm);
                t.y = 0;
                const double tl = t.len();
                if (tl > 1e-12) {
                    const Vec3 td = t / tl;
                    const double lt = std::min(tl, floorFriction * depth) / rigidInvMassAt(r, arm, td);
                    moveRigidAt(r, arm, td * (-lt));
                }
            }
        }
        if (boundsHalf > 0) {
            const double lim = boundsHalf - r.radius * (r.shape == CoupledShape::Sphere ? 1.0 : 0.6);
            r.body.pos.x = clampVal(r.body.pos.x, -lim, lim);
            r.body.pos.z = clampVal(r.body.pos.z, -lim, lim);
        }
    }
    for (size_t i = 0; i < rigids.size(); ++i) {
        for (size_t j = i + 1; j < rigids.size(); ++j) {
            auto& A = rigids[i];
            auto& B = rigids[j];
            if (!A.enabled || !B.enabled || (A.kinematic && B.kinematic)) continue;
            if ((A.body.pos - B.body.pos).len() > A.radius + B.radius) continue;
            auto shapeOf = [](const CoupledRigid& r, Sphere3D& s, OBB3D& o) -> const ConvexShape3D& {
                if (r.shape == CoupledShape::Sphere) { s = Sphere3D(r.body.pos, r.radius); return s; }
                o = OBB3D(r.body.pos, r.body.halfExtents, r.body.rot);
                return o;
            };
            Sphere3D sa, sb;
            OBB3D oa, ob;
            const CollisionResult3D res = gjkEpaCollide3D(shapeOf(A, sa, oa), shapeOf(B, sb, ob));
            if (!res.colliding || res.depth <= 0) continue;
            const double wa = A.kinematic ? 0 : A.body.invMass, wb = B.kinematic ? 0 : B.body.invMass;
            const double lam = res.depth / (wa + wb);
            A.body.pos -= res.normal * (lam * wa);
            B.body.pos += res.normal * (lam * wb);
        }
    }
}

// ============================================================================
// Scene A
// ============================================================================
RigidSoftScene::RigidSoftScene(const RigidSoftConfig& cfg) : cfg_(cfg) { reset(); }

void RigidSoftScene::reset() {
    resetCommon();
    const Vec3 ext{1.8, 0.5, 1.2};
    const double base = cfg_.floor ? 0.0 : 1.0;
    c_.floorEnabled = cfg_.floor;
    c_.build(makeCoupledTetBox(6, 2, 4, ext, {0, base, 0}, cfg_.softMass), cfg_.edgeCompliance, cfg_.volCompliance, 0.0);
    c_.softDamping = cfg_.damping ? 2.0 : 0.0;
    c_.rigidDamping = cfg_.damping ? 0.2 : 0.0;
    c_.friction = cfg_.damping ? 0.5 : 0.0;
    c_.floorFriction = cfg_.damping ? 0.8 : 0.0;
    c_.boundsHalf = cfg_.floor ? 2.0 : 0.0;
    c_.minDetGuard = 0.05;
    c_.windDrag = 0.0;
    c_.wind = {0, 0, 0};
    const double top = base + ext.y;
    const double sx = cfg_.includeBox ? -0.45 : 0.0;
    CoupledRigid s = makeSphere(cfg_.sphereRadius, cfg_.sphereMass, {sx, top + cfg_.dropHeight + cfg_.sphereRadius, 0});
    s.body.vel = {0, -cfg_.initialSpeed, 0};
    c_.rigids.push_back(s);
    if (cfg_.includeBox) {
        CoupledRigid b = makeBox({0.3, 0.3, 0.3}, 0.8, {0.45, top + cfg_.dropHeight + 0.4, 0.0},
                                 Quat::fromAxisAngle({0, 1, 0}, 0.4));
        c_.rigids.push_back(b);
    }
    contacted_ = false;
    lowest_ = 1e9;
    drops_ = 0;
    fillSoftMetrics(m_, c_);
    energyOf(m_, c_, -cfg_.gravityY);
}

void RigidSoftScene::advance(double dt) {
    c_.wind = wind_;
    c_.windDrag = wind_.lenSq() > 0 ? 1.0 : 0.0;
    c_.grabTarget = dragTarget_;
    c_.step(dt, cfg_.substeps, cfg_.iterations, cfg_.gravityY);
    for (const auto& b : c_.begins) emitContact(b.rigid, 100, b.p, b.n, b.speed, b.impulse, 0.1);
    const auto& s = c_.rigids[0];
    if (s.touching) contacted_ = true;
    if (contacted_) {
        lowest_ = std::min(lowest_, s.body.pos.y);
        m_.rigidRebound = std::max(m_.rigidRebound, s.body.pos.y - lowest_);
        m_.rigidReboundSpeed = std::max(m_.rigidReboundSpeed, s.body.vel.y);
    }
    fillSoftMetrics(m_, c_);
    energyOf(m_, c_, -cfg_.gravityY);
}

Vec3 RigidSoftScene::totalMomentum() const {
    Vec3 p = c_.softMomentum();
    for (const auto& r : c_.rigids) if (r.enabled && !r.kinematic) p += r.body.vel * r.body.mass;
    return p;
}

bool RigidSoftScene::onImpulse(const CoupledInteraction& in) {
    const Vec3 dv = clampLen(in.vector * in.strength, c_.maxRigidSpeed);
    if (in.target == -2) {
        for (auto& v : c_.soft().mutableVelocities()) v += dv;
        return true;
    }
    const int i = in.target < 0 ? 0 : in.target;
    if (i >= static_cast<int>(c_.rigids.size())) return false;
    c_.rigids[static_cast<size_t>(i)].body.vel += dv;
    return true;
}

bool RigidSoftScene::onDragBegin(const Vec3& p) {
    int best = -1;
    double bd = 1e18;
    for (size_t i = 0; i < c_.rigids.size(); ++i) {
        const double d = coupledRigidDistance(c_.rigids[i], p);
        if (d < bd) { bd = d; best = static_cast<int>(i); }
    }
    double sd = 1e18;
    for (const auto& q : c_.soft().positions()) sd = std::min(sd, (q - p).len());
    if (best >= 0 && bd <= sd) c_.grabRigidBody(best);
    else c_.grabSoft(p, 0.2);
    dragTarget_ = c_.grabTarget;
    return c_.grabbing();
}

void RigidSoftScene::onDragEnd() { c_.releaseGrab(); }

bool RigidSoftScene::onDrop(const CoupledInteraction& in) {
    const int i = in.target >= 0 ? in.target : (drops_++ % static_cast<int>(c_.rigids.size()));
    if (i >= static_cast<int>(c_.rigids.size())) return false;
    auto& r = c_.rigids[static_cast<size_t>(i)];
    const Vec3 c = c_.softCenter();
    const double x = clampVal(in.position.x, c.x - 0.4, c.x + 0.4);
    const double z = clampVal(in.position.z, c.z - 0.3, c.z + 0.3);
    r.body.pos = {x, c.y + 0.5 * c_.restHeight() + r.radius + 0.8, z};
    r.body.vel = {0, -clampVal(in.strength, 0.0, 5.0), 0};
    r.body.omega = {0, 0, 0};
    r.touching = false;
    if (i == 0) { contacted_ = false; lowest_ = 1e9; }
    return true;
}

// ============================================================================
// Scene D
// ============================================================================
SoftRecoveryScene::SoftRecoveryScene(const SoftRecoveryConfig& cfg) : cfg_(cfg) { reset(); }

void SoftRecoveryScene::reset() {
    resetCommon();
    c_.floorEnabled = true;
    c_.build(makeCoupledTetBox(3, 3, 3, {0.8, 0.8, 0.8}, {0, 0, 0}, cfg_.softMass), cfg_.edgeCompliance, cfg_.volCompliance, 0.0);
    c_.softDamping = cfg_.damping;
    c_.softDrag = 0.5 * cfg_.damping;
    c_.maxSoftSpeed = 4.0;
    c_.friction = 0.8;
    c_.floorFriction = 1.0;
    c_.minDetGuard = 0.1;
    c_.windDrag = 0;
    c_.wind = {0, 0, 0};
    c_.grabStiffness = 0.2;
    CoupledRigid plate = makeBox({2.4, 0.2, 2.4}, 50.0, {0, 0.8 + 0.1 + 0.02, 0});
    plate.kinematic = true;
    plate.enabled = false;
    c_.rigids.push_back(plate);
    phase_ = RecoveryPhase::Idle;
    phaseTime_ = 0;
    if (cfg_.autoPress) startPress();
    fillSoftMetrics(m_, c_);
    energyOf(m_, c_, 9.81);
}

void SoftRecoveryScene::startPress(double strain) {
    pressStrain_ = clampVal(strain > 0 ? strain : cfg_.targetStrain, 0.05, 0.7);
    auto& plate = c_.rigids[0];
    const Vec3 c = c_.softCenter();
    double top = 0;
    for (const auto& p : c_.soft().positions()) top = std::max(top, p.y);
    pressStart_ = top + 0.01;
    plate.body.pos = {c.x, pressStart_ + plate.body.halfExtents.y, c.z};
    plate.kinTarget = plate.kinStart = plate.body.pos;
    plate.enabled = true;
    pressDuration_ = cfg_.pressTime;
    phase_ = RecoveryPhase::Pressing;
    phaseTime_ = 0;
}

void SoftRecoveryScene::releasePress() {
    c_.rigids[0].enabled = false;
    c_.rigids[0].touching = false;
    phase_ = RecoveryPhase::Recovering;
    phaseTime_ = 0;
}

void SoftRecoveryScene::advance(double dt) {
    phaseTime_ += dt;
    auto& plate = c_.rigids[0];
    const double goal = c_.restHeight() * (1.0 - pressStrain_);
    if (phase_ == RecoveryPhase::Pressing) {
        const double u = std::min(1.0, phaseTime_ / std::max(pressDuration_, 1e-3));
        const double s = u * u * (3 - 2 * u);
        plate.kinTarget.y = pressStart_ + (goal - pressStart_) * s + plate.body.halfExtents.y;
        if (u >= 1.0) { phase_ = RecoveryPhase::Holding; phaseTime_ = 0; }
    } else if (phase_ == RecoveryPhase::Holding && phaseTime_ >= cfg_.holdTime) {
        phase_ = RecoveryPhase::Releasing;
        phaseTime_ = 0;
    } else if (phase_ == RecoveryPhase::Releasing) {
        // Lift the plate away quickly but continuously.
        plate.kinTarget.y += 2.5 * dt;
        if (plate.kinTarget.y - plate.body.halfExtents.y > c_.restHeight() + 0.3) releasePress();
    }
    c_.wind = wind_;
    c_.windDrag = wind_.lenSq() > 0 ? 1.5 : 0.0;
    c_.grabTarget = dragTarget_;
    c_.step(dt, cfg_.substeps, cfg_.iterations, -9.81);
    for (const auto& b : c_.begins) emitContact(b.rigid, 100, b.p, b.n, b.speed, b.impulse, 0.2);
    fillSoftMetrics(m_, c_);
    energyOf(m_, c_, 9.81);
}

bool SoftRecoveryScene::onImpulse(const CoupledInteraction& in) {
    if (c_.rigids[0].enabled) releasePress();
    const Vec3 dv = clampLen(in.vector * in.strength, 5.0);
    for (auto& v : c_.soft().mutableVelocities()) v += dv;
    phase_ = RecoveryPhase::Recovering;
    return true;
}

bool SoftRecoveryScene::onDragBegin(const Vec3& p) {
    if (c_.rigids[0].enabled) releasePress();
    c_.grabSoft(p, 0.3);
    c_.setBaseAnchored(true);
    dragTarget_ = c_.grabTarget;
    return c_.grabbing();
}

void SoftRecoveryScene::onDragEnd() {
    c_.releaseGrab();
    c_.setBaseAnchored(false);
    phase_ = RecoveryPhase::Recovering;
    phaseTime_ = 0;
}

bool SoftRecoveryScene::onDrop(const CoupledInteraction& in) {
    if (dragActive_) { onDragEnd(); dragActive_ = false; }
    startPress(clampVal(cfg_.targetStrain * in.strength, 0.1, 0.65));
    pressDuration_ = std::max(0.15, 0.5 * cfg_.pressTime);
    return true;
}

uint64_t RigidSoftScene::stateHash() const { return hashCoupler(c_); }
uint64_t SoftRecoveryScene::stateHash() const { return hashCoupler(c_); }

// ============================================================================
// Scene B
// ============================================================================
double FluidSolidBody::expectedDraft() const {
    return clampVal(density / fluidDensity, 0.0, 1.0);
}

FluidSolidScene::FluidSolidScene(const FluidSolidConfig& cfg) : cfg_(cfg) { reset(); }

void FluidSolidScene::reset() {
    resetCommon();
    GerstnerOceanSim ocean(9.81, 0.0);
    if (cfg_.swellAmplitude > 0) {
        GerstnerWave w;
        w.wavelength = 3.2; w.amplitude = cfg_.swellAmplitude; w.steepness = 0.3; w.dirX = 1; w.dirZ = 0.3;
        ocean.addWave(w);
        GerstnerWave w2;
        w2.wavelength = 1.9; w2.amplitude = 0.4 * cfg_.swellAmplitude; w2.steepness = 0.2; w2.dirX = -0.4; w2.dirZ = 1; w2.phase = 1.3;
        ocean.addWave(w2);
    }
    OceanWindowConfig win;
    win.nx = win.ny = 41;
    win.dx = 2.0 * cfg_.tankHalf / 40.0;
    win.originX = win.originZ = -cfg_.tankHalf;
    win.baseDepth = cfg_.tankDepth;
    win.edgeFade = 0.02;
    win.damping = 0.998;
    win.includeLocalFlow = true;
    surface_ = std::make_unique<OceanLayeredSurface>(ocean, win);
    BuoyancyConfig bc;
    bc.waterDensity = cfg_.fluidDensity;
    bc.linearDrag = cfg_.linearDrag;
    bc.angularDrag = 1.5;
    bc.writeWake = false;
    world_ = std::make_unique<BuoyancyWorld>(surface_.get(), bc);
    solids_.clear();
    splashes_.clear();
    dragBody_ = -1;
    drops_ = 0;
    if (cfg_.onlyCork) {
        addSolid("cork", {0.25, 0.2, 0.25}, cfg_.corkDensity, {0, 0.4, 0});
    } else {
        addSolid("cork", {0.22, 0.18, 0.22}, cfg_.corkDensity, {-0.9, 0.5, 0.5});
        addSolid("boat", {0.45, 0.15, 0.25}, cfg_.boatDensity, {0.6, 0.4, -0.6});
        addSolid("stone", {0.18, 0.18, 0.18}, cfg_.stoneDensity, {0.7, 1.2, 0.8});
    }
    tracers_.assign(static_cast<size_t>(std::max(0, cfg_.tracers)), FluidTracer{});
    uint64_t s = 0x51ed270bULL;
    for (auto& t : tracers_) {
        s = physicsEventMix64(s);
        const double u = static_cast<double>(s & 0xffff) / 65535.0;
        s = physicsEventMix64(s);
        const double v = static_cast<double>(s & 0xffff) / 65535.0;
        const double lim = cfg_.tankHalf * 0.95;
        t.pos = {(2 * u - 1) * lim, 0, (2 * v - 1) * lim};
        t.pos.y = surfaceHeight(t.pos.x, t.pos.z);
    }
}

int FluidSolidScene::addSolid(const std::string& name, const Vec3& half, double density, const Vec3& pos) {
    BuoyancyBody b = BuoyancyWorld::makeBoxHull(half, density, 2, 1, 2);
    b.position = pos;
    FluidSolidBody s;
    s.name = name;
    s.density = density;
    s.volume = 8 * half.x * half.y * half.z;
    s.fluidDensity = cfg_.fluidDensity;
    solids_.push_back(s);
    return world_->addBody(b);
}

double FluidSolidScene::surfaceHeight(double x, double z) const {
    return surface_->evalHeightAtXZ(x, z).height;
}

double FluidSolidScene::draft(int i) const {
    const auto& b = world_->body(i);
    return surfaceHeight(b.position.x, b.position.z) - (b.position.y - b.halfExtents.y);
}

void FluidSolidScene::displace(const Vec3& p, double radius, double dVolume) {
    if (std::abs(dVolume) < 1e-12) return;
    auto& sw = surface_->shallowWater();
    const auto& win = surface_->window();
    const double cx = (p.x - win.originX) / win.dx, cz = (p.z - win.originZ) / win.dx;
    const double rc = std::max(1.5, radius / win.dx);
    const int span = static_cast<int>(std::ceil(2.5 * rc));
    const int ix = static_cast<int>(std::lround(cx)), iz = static_cast<int>(std::lround(cz));
    // Distribute over an annulus around the hull so the displaced water rises beside it.
    auto weight = [&](int x, int z) {
        const double d = std::hypot(x - cx, z - cz);
        const double e = (d - 1.3 * rc) / (0.7 * rc);
        return std::exp(-e * e);
    };
    double sum = 0;
    for (int z = iz - span; z <= iz + span; ++z)
        for (int x = ix - span; x <= ix + span; ++x)
            if (x >= 0 && z >= 0 && x < sw.nx() && z < sw.ny()) sum += weight(x, z);
    if (sum <= 0) return;
    const double scale = dVolume / (sum * win.dx * win.dx);
    for (int z = iz - span; z <= iz + span; ++z)
        for (int x = ix - span; x <= ix + span; ++x)
            if (x >= 0 && z >= 0 && x < sw.nx() && z < sw.ny()) sw.addHeight(x, z, scale * weight(x, z));
}

void FluidSolidScene::pushFlow(const Vec3& p, double radius, const Vec3& momentum) {
    auto& sw = surface_->shallowWater();
    const auto& win = surface_->window();
    const double cx = (p.x - win.originX) / win.dx, cz = (p.z - win.originZ) / win.dx;
    const double rc = std::max(1.5, radius / win.dx);
    const int span = static_cast<int>(std::ceil(2.0 * rc));
    const int ix = static_cast<int>(std::lround(cx)), iz = static_cast<int>(std::lround(cz));
    auto weight = [&](int x, int z) { const double d2 = (x - cx) * (x - cx) + (z - cz) * (z - cz); return std::exp(-d2 / (rc * rc)); };
    double sum = 0;
    for (int z = iz - span; z <= iz + span; ++z)
        for (int x = ix - span; x <= ix + span; ++x)
            if (x >= 0 && z >= 0 && x < sw.nx() && z < sw.ny()) sum += weight(x, z);
    if (sum <= 0) return;
    // hu is volume flux per unit width: momentum / (rho * cellArea)
    const double scale = 1.0 / (sum * cfg_.fluidDensity * win.dx * win.dx);
    for (int z = iz - span; z <= iz + span; ++z)
        for (int x = ix - span; x <= ix + span; ++x)
            if (x >= 0 && z >= 0 && x < sw.nx() && z < sw.ny()) {
                const double k = scale * weight(x, z);
                sw.addMomentum(x, z, momentum.x * k, momentum.z * k);
            }
}

void FluidSolidScene::splash(int i, double speed) {
    const auto& b = world_->body(i);
    const Vec3 p{b.position.x, surfaceHeight(b.position.x, b.position.z), b.position.z};
    emitContact(i, -1, p, {0, 1, 0}, speed, b.mass * speed, std::max(b.halfExtents.x, b.halfExtents.z));
    const PhysicsEvent& e = events_[events_.size() - 1];
    PhysicsRimSite sites[24];
    const uint32_t n = generateSecondaryEmission(e, 0, sites, 24);
    for (uint32_t k = 0; k < n && splashes_.size() < 240; ++k) {
        FluidTracer t;
        t.pos = {sites[k].position[0], sites[k].position[1], sites[k].position[2]};
        Vec3 out = t.pos - p;
        out.y = 0;
        out = out.normalized();
        const double jitter = 0.6 + 0.4 * static_cast<double>(physicsEventMix64(e.seed + k) & 0xff) / 255.0;
        t.vel = out * (0.35 * speed * jitter) + Vec3{0, 0.9 * speed * jitter, 0};
        t.life = 1.5;
        splashes_.push_back(t);
        ++m_.splashCount;
    }
}

void FluidSolidScene::advance(double dt) {
    const int sub = std::max(1, cfg_.substeps);
    const double h = dt / sub;
    const double rho = cfg_.fluidDensity;
    if (wind_.lenSq() > 0) {
        auto& sw = surface_->shallowWater();
        const double k = 0.02 * dt;
        for (int z = 0; z < sw.ny(); ++z)
            for (int x = 0; x < sw.nx(); ++x) sw.addMomentum(x, z, wind_.x * k, wind_.z * k);
    }
    for (int s = 0; s < sub; ++s) {
        for (int i = 0; i < world_->bodyCount(); ++i) {
            auto& b = world_->body(i);
            const double frac = b.lastSubmergedFraction;
            if (i == dragBody_) {
                const Vec3 want = clampLen((dragTarget_ - b.position) * 8.0, 4.0);
                b.linearVelocity += (want - b.linearVelocity) * std::min(1.0, 20.0 * h);
            }
            if (wind_.lenSq() > 0) b.linearVelocity += (wind_ - b.linearVelocity) * (0.05 * (1.0 - frac) * h);
            if (frac > 0) {
                const Vec3 flow = surface_->evalHeightAtXZ(b.position.x, b.position.z).velocity;
                const Vec3 rel = b.linearVelocity - flow;
                const double area = 4.0 * b.halfExtents.x * b.halfExtents.z;
                // Quadratic drag, applied implicitly so it cannot reverse the relative velocity.
                const double kq = 0.5 * cfg_.quadraticDrag * rho * area * frac * rel.len() / b.mass;
                const Vec3 dv = rel * (1.0 - 1.0 / (1.0 + kq * h));
                b.linearVelocity -= dv;
                // Reaction of the hydrodynamic drag on the water column.
                const double kl = cfg_.linearDrag * rho * area * frac / b.mass;
                const Vec3 reaction = (dv + rel * std::min(1.0, kl * h)) * b.mass;
                pushFlow(b.position, std::max(b.halfExtents.x, b.halfExtents.z), {reaction.x, 0, reaction.z});
            }
        }
        std::vector<double> vy(solids_.size());
        for (int i = 0; i < world_->bodyCount(); ++i) vy[static_cast<size_t>(i)] = world_->body(i).linearVelocity.y;
        world_->step(h);
        for (int i = 0; i < world_->bodyCount(); ++i) {
            auto& b = world_->body(i);
            auto& info = solids_[static_cast<size_t>(i)];
            const double vol = info.volume * b.lastSubmergedFraction;
            if (cfg_.displacement) displace(b.position, std::max(b.halfExtents.x, b.halfExtents.z), vol - info.displaced);
            info.displaced = vol;
            if (!info.entered && b.lastSubmergedFraction > 0.02) {
                info.entered = true;
                const double sp = -vy[static_cast<size_t>(i)];
                if (sp > 0.8) splash(i, sp);
            } else if (info.entered && b.lastSubmergedFraction <= 0.0) {
                info.entered = false;
            }
            // Tank floor and walls.
            const double floorY = -cfg_.tankDepth + b.halfExtents.y;
            if (b.position.y < floorY) {
                b.position.y = floorY;
                if (b.linearVelocity.y < 0) b.linearVelocity.y = 0;
                const double f = std::exp(-6.0 * h);
                b.linearVelocity.x *= f;
                b.linearVelocity.z *= f;
                b.angularVelocity = b.angularVelocity * f;
            }
            const double lx = cfg_.tankHalf - std::max(b.halfExtents.x, b.halfExtents.z) - 0.05;
            if (std::abs(b.position.x) > lx) { b.position.x = clampVal(b.position.x, -lx, lx); b.linearVelocity.x *= -0.2; }
            if (std::abs(b.position.z) > lx) { b.position.z = clampVal(b.position.z, -lx, lx); b.linearVelocity.z *= -0.2; }
        }
        for (int i = 0; i < world_->bodyCount(); ++i) {
            for (int j = i + 1; j < world_->bodyCount(); ++j) {
                auto& A = world_->body(i);
                auto& B = world_->body(j);
                if ((A.position - B.position).len() > A.halfExtents.len() + B.halfExtents.len()) continue;
                const CollisionResult3D res = gjkEpaCollide3D(OBB3D(A.position, A.halfExtents, A.orientation),
                                                              OBB3D(B.position, B.halfExtents, B.orientation));
                if (!res.colliding || res.depth <= 0) continue;
                const double wa = 1 / A.mass, wb = 1 / B.mass;
                const double lam = res.depth / (wa + wb);
                A.position -= res.normal * (lam * wa);
                B.position += res.normal * (lam * wb);
                const double vn = (B.linearVelocity - A.linearVelocity).dot(res.normal);
                if (vn < 0) {
                    const double imp = -1.2 * vn / (wa + wb);
                    A.linearVelocity -= res.normal * (imp * wa);
                    B.linearVelocity += res.normal * (imp * wb);
                }
            }
        }
    }

    const double lim = cfg_.tankHalf * 0.97;
    for (auto& t : tracers_) {
        const OceanHeightSample s = surface_->evalHeightAtXZ(t.pos.x, t.pos.z);
        t.vel = s.velocity;
        t.pos.x = clampVal(t.pos.x + t.vel.x * dt, -lim, lim);
        t.pos.z = clampVal(t.pos.z + t.vel.z * dt, -lim, lim);
        t.pos.y = surfaceHeight(t.pos.x, t.pos.z);
    }
    for (auto& t : splashes_) {
        t.vel.y -= 9.81 * dt;
        t.pos += t.vel * dt;
        t.life -= dt;
        if (t.vel.y < 0 && t.pos.y < surfaceHeight(t.pos.x, t.pos.z)) t.life = 0;
    }
    splashes_.erase(std::remove_if(splashes_.begin(), splashes_.end(), [](const FluidTracer& t) { return t.life <= 0; }), splashes_.end());

    double ke = 0, pe = 0, vmax = 0, disp = 0;
    int contacts = 0;
    bool ok = !surface_->shallowWater().hasNaN();
    for (int i = 0; i < world_->bodyCount(); ++i) {
        const auto& b = world_->body(i);
        ok = ok && b.isFinite();
        ke += 0.5 * b.mass * b.linearVelocity.lenSq();
        pe += b.mass * 9.81 * b.position.y;
        vmax = std::max(vmax, b.linearVelocity.len());
        disp += solids_[static_cast<size_t>(i)].displaced;
        if (b.lastSubmergedFraction > 0) ++contacts;
        m_.maxPenetration = std::max(m_.maxPenetration, -cfg_.tankDepth - (b.position.y - b.halfExtents.y));
    }
    const auto& sw = surface_->shallowWater();
    double fs = 0;
    for (int z = 0; z < sw.ny(); ++z)
        for (int x = 0; x < sw.nx(); ++x) {
            const Vec2 v = sw.cellVelocity(x, z);
            fs = std::max(fs, std::hypot(v.x, v.y));
        }
    m_.finite = m_.finite && ok && std::isfinite(fs);
    m_.kineticEnergy = ke;
    m_.potentialEnergy = pe;
    m_.peakKineticEnergy = std::max(m_.peakKineticEnergy, ke);
    m_.maxSpeed = vmax;
    m_.activeContacts = contacts;
    m_.displacedVolume = disp;
    m_.fluidWaveAmplitude = sw.maxHeightDeviation();
    m_.peakWaveAmplitude = std::max(m_.peakWaveAmplitude, m_.fluidWaveAmplitude);
    m_.fluidMaxSpeed = fs;
    m_.peakFluidSpeed = std::max(m_.peakFluidSpeed, fs);
}

bool FluidSolidScene::onImpulse(const CoupledInteraction& in) {
    const int i = in.target < 0 ? 0 : in.target;
    if (i >= world_->bodyCount()) return false;
    world_->body(i).linearVelocity += clampLen(in.vector * in.strength, 6.0);
    return true;
}

bool FluidSolidScene::onDragBegin(const Vec3& p) {
    double bd = 1e18;
    dragBody_ = -1;
    for (int i = 0; i < world_->bodyCount(); ++i) {
        const double d = (world_->body(i).position - p).lenSq();
        if (d < bd) { bd = d; dragBody_ = i; }
    }
    if (dragBody_ < 0) return false;
    dragTarget_ = world_->body(dragBody_).position;
    return true;
}

void FluidSolidScene::onDragEnd() { dragBody_ = -1; }

bool FluidSolidScene::onDrop(const CoupledInteraction& in) {
    const double lim = cfg_.tankHalf - 0.4;
    const Vec3 p{clampVal(in.position.x, -lim, lim), 1.0, clampVal(in.position.z, -lim, lim)};
    const double density = (drops_++ % 2 == 0) ? cfg_.stoneDensity : cfg_.corkDensity;
    int i;
    if (world_->bodyCount() < 8) {
        i = addSolid(density > cfg_.fluidDensity ? "stone" : "cork", {0.15, 0.15, 0.15}, density, p);
    } else {
        i = world_->bodyCount() - 1;
        auto& b = world_->body(i);
        auto& info = solids_[static_cast<size_t>(i)];
        if (cfg_.displacement) displace(b.position, b.halfExtents.x, -info.displaced);
        info.displaced = 0;
        info.entered = false;
        b.position = p;
        b.orientation = Quat::identity();
        b.angularVelocity = {0, 0, 0};
        b.lastSubmergedFraction = 0;
    }
    world_->body(i).linearVelocity = {0, -clampVal(in.strength, 0.0, 5.0), 0};
    return true;
}

uint64_t FluidSolidScene::stateHash() const {
    Hasher h;
    for (int i = 0; i < world_->bodyCount(); ++i) {
        const auto& b = world_->body(i);
        h.add(b.position); h.add(b.orientation); h.add(b.linearVelocity); h.add(b.angularVelocity);
    }
    for (double v : surface_->shallowWater().height()) h.add(v);
    for (const auto& t : tracers_) h.add(t.pos);
    for (const auto& t : splashes_) h.add(t.pos);
    return h.h;
}

// ============================================================================
// Scene C
// ============================================================================
namespace {
ClothCollider3D boxCollider(const RigidBody3D& b, double mu, double th) {
    ClothCollider3D c;
    c.type = ClothColliderType::Box;
    c.ax = static_cast<float>(b.pos.x); c.ay = static_cast<float>(b.pos.y); c.az = static_cast<float>(b.pos.z);
    c.bx = static_cast<float>(b.halfExtents.x); c.by = static_cast<float>(b.halfExtents.y); c.bz = static_cast<float>(b.halfExtents.z);
    c.qx = static_cast<float>(b.rot.x); c.qy = static_cast<float>(b.rot.y); c.qz = static_cast<float>(b.rot.z); c.qw = static_cast<float>(b.rot.w);
    c.friction = static_cast<float>(mu);
    c.thickness = static_cast<float>(th);
    return c;
}
ClothCollider3D sphereCollider(const Vec3& p, double r, double mu, double th) {
    ClothCollider3D c;
    c.type = ClothColliderType::Sphere;
    c.ax = static_cast<float>(p.x); c.ay = static_cast<float>(p.y); c.az = static_cast<float>(p.z);
    c.radius = static_cast<float>(r);
    c.friction = static_cast<float>(mu);
    c.thickness = static_cast<float>(th);
    return c;
}
Vec3 clothPos(const ParticleSoA& p, int i) { return {p.px[i], p.py[i], p.pz[i]}; }
Vec3 clothVel(const ParticleSoA& p, int i) { return {p.vx[i], p.vy[i], p.vz[i]}; }
} // namespace

ClothContactScene::ClothContactScene(const ClothContactConfig& cfg) : cfg_(cfg) { reset(); }

void ClothContactScene::reset() {
    resetCommon();
    Cloth3DConfig cc;
    const int n = std::max(4, cfg_.resolution);
    cc.rows = cc.cols = n;
    cc.spacing = static_cast<float>(cfg_.spacing);
    cc.pinTopRow = false;
    cc.enableLRA = false;
    cc.enableCapsule = false;
    cc.windX = cc.windZ = 0;
    cc.substeps = cfg_.substeps;
    cc.iterations = cfg_.iterations;
    cc.damping = 0.997f;
    cc.bendCompliance = 0.004f;
    cloth_ = std::make_unique<Cloth3DSim>(cc, Capsule3Df{});
    cloth_->setRotationalFriction(true);
    sdf_ = SdfScene{};
    sdfRoot_ = sdfNode_ = -1;
    moverId_ = dropId_ = -1;
    dropActive_ = false;
    dropPending_ = false;
    dragVertex_ = -1;
    moving_ = cfg_.moving;
    phase_ = 0;
    mu_ = cfg_.friction;
    moverKick_ = 0;
    moverOffset_ = {0, 0, 0};
    mover_ = RigidBody3D{};
    const double half = 0.5 * (n - 1) * cfg_.spacing;
    const double th = cfg_.thickness;

    auto lay = [&](const Vec3& c, const Quat& q) {
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < n; ++k) {
                const Vec3 p = c + q.rotate({k * cfg_.spacing - half, 0, r * cfg_.spacing - half});
                cloth_->setVertexPosition(r * n + k, static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z));
            }
    };

    if (cfg_.layout == ClothContactLayout::Ramp) {
        const double a = cfg_.rampDeg * kPi / 180.0;
        const Quat q = Quat::fromAxisAngle({0, 0, 1}, a);
        const Vec3 nrm = q.rotate({0, 1, 0});
        ClothCollider3D pl;
        pl.type = ClothColliderType::Plane;
        pl.ay = 0.5f;
        pl.bx = static_cast<float>(nrm.x); pl.by = static_cast<float>(nrm.y); pl.bz = static_cast<float>(nrm.z);
        pl.friction = static_cast<float>(mu_);
        pl.thickness = static_cast<float>(th);
        moverId_ = cloth_->addCollider(pl);
        mover_.pos = {0, 0.5, 0};
        mover_.rot = q;
        lay(Vec3{0, 0.5, 0} + nrm * (th + 0.002), q);
    } else if (cfg_.layout == ClothContactLayout::Conveyor) {
        mover_ = RigidBody3D::makeBox(4.0, 0.2, 2.0, 10.0, {0, 0.4, 0});
        moverId_ = cloth_->addCollider(boxCollider(mover_, mu_, th));
        lay({0, 0.5 + th + 0.002, 0}, Quat::identity());
    } else {
        ClothCollider3D fl;
        fl.type = ClothColliderType::Plane;
        fl.bx = 0; fl.by = 1; fl.bz = 0;
        fl.friction = static_cast<float>(mu_);
        fl.thickness = static_cast<float>(th);
        cloth_->addCollider(fl);
        // Moving, slowly rotating platform under the cloth.
        mover_ = RigidBody3D::makeBox(0.7, 0.5, 0.6, 10.0, {-0.1, 0.25, 0});
        moverId_ = cloth_->addCollider(boxCollider(mover_, mu_, th));
        cloth_->addCollider(sphereCollider({0.42, 0.3, 0.28}, 0.2, mu_, th));
        ClothCollider3D cap;
        cap.type = ClothColliderType::Capsule;
        cap.ax = -0.55f; cap.ay = 0.22f; cap.az = -0.5f;
        cap.bx = 0.15f; cap.by = 0.22f; cap.bz = -0.5f;
        cap.radius = 0.12f;
        cap.friction = static_cast<float>(mu_);
        cap.thickness = static_cast<float>(th);
        cloth_->addCollider(cap);
        // SDF obstacle: smooth union of a rounded box and a sphere.
        sdfNext_ = sdfPrev_ = {0.35, 0.2, -0.35};
        sdfNode_ = sdf_.addNode(makeSdfBox(sdfNext_, {0.12, 0.12, 0.12}, 0.04));
        const int blob = sdf_.addNode(makeSdfSphere(sdfNext_ + Vec3{0, 0.12, 0}, 0.12));
        sdfRoot_ = sdf_.addNode(makeSdfOp(SdfNodeType::SmoothUnion, sdfNode_, blob, 0.06));
        sdf_.setRoot(sdfRoot_);
        sdfN_.assign(static_cast<size_t>(n * n), Vec3{0, 1, 0});
        sdfHit_.assign(static_cast<size_t>(n * n), 0);
        cloth_->setExternalContact([this](ParticleSoA& p, float a, float h) { sdfPosition(p, a, h); },
                                   [this](ParticleSoA& p, float, float h) { sdfVelocity(p, h); });
        dropPos_ = {0, 3.0, 0};
        ClothCollider3D dc = sphereCollider(dropPos_, dropRadius_, mu_, th);
        dc.enabled = false;
        dropId_ = cloth_->addCollider(dc);
        lay({0, 0.95, 0}, Quat::identity());
    }
    onWind();
}

void ClothContactScene::onWind() {
    const Vec3 w = wind_;
    cloth_->setWindField([w](float x, float, float z, float t, float& wx, float& wy, float& wz) {
        const float g = 1.0f + 0.25f * std::sin(2.0f * t + x + z);
        wx = static_cast<float>(w.x) * g;
        wy = static_cast<float>(w.y) * g;
        wz = static_cast<float>(w.z) * g;
    });
}

void ClothContactScene::setFriction(double mu) {
    mu_ = std::max(0.0, mu);
    for (int i = 0; i < cloth_->colliderCount(); ++i) cloth_->setColliderFriction(i, static_cast<float>(mu_));
}

void ClothContactScene::sdfPosition(ParticleSoA& p, float alpha, float h) {
    const Vec3 c = sdfPrev_ + (sdfNext_ - sdfPrev_) * static_cast<double>(alpha);
    sdf_.node(sdfNode_).translation = c;
    sdf_.node(sdfNode_ + 1).translation = c + Vec3{0, 0.12, 0};
    const Vec3 move = (sdfNext_ - sdfPrev_) / static_cast<double>(std::max(1, cloth_->config().substeps));
    const double th = cfg_.thickness;
    for (int i = 0; i < p.count; ++i) {
        sdfHit_[i] = 0;
        if (p.invM[i] <= 0) continue;
        Vec3 x = clothPos(p, i);
        if ((x - c).lenSq() > 0.6 * 0.6) continue;
        double sd = sdf_.eval(x) - th;
        if (sd > 0.003) continue;
        const Vec3 n = sdf_.evalNormal(x);
        const double depth = std::max(0.0, -sd);
        x += n * depth;
        sd = sdf_.eval(x) - th;
        if (sd < 0) x += sdf_.evalNormal(x) * (-sd);
        Vec3 rel = x - Vec3{p.prevX[i], p.prevY[i], p.prevZ[i]} - move;
        rel -= n * rel.dot(n);
        const double tl = rel.len();
        if (tl > 1e-9) x -= rel * (std::min(tl, mu_ * std::max(depth, 0.5 * 9.81 * h * h)) / tl);
        p.px[i] = static_cast<float>(x.x); p.py[i] = static_cast<float>(x.y); p.pz[i] = static_cast<float>(x.z);
        sdfN_[i] = n;
        sdfHit_[i] = 1;
    }
}

void ClothContactScene::sdfVelocity(ParticleSoA& p, float h) {
    const Vec3 vs = (sdfNext_ - sdfPrev_) / (static_cast<double>(h) * std::max(1, cloth_->config().substeps));
    for (int i = 0; i < p.count; ++i) {
        if (!sdfHit_[i] || p.invM[i] <= 0) continue;
        const Vec3 n = sdfN_[i];
        const Vec3 v = clothVel(p, i) - vs;
        double vn = v.dot(n);
        Vec3 vt = v - n * vn;
        const double tl = vt.len();
        const double dvMax = mu_ * (9.81 * std::max(0.0, n.y) * h + std::max(0.0, -vn));
        if (tl > 1e-9) vt = vt * (std::max(0.0, tl - dvMax) / tl);
        vn = std::max(0.0, vn);
        const Vec3 out = vt + n * vn + vs;
        p.vx[i] = static_cast<float>(out.x); p.vy[i] = static_cast<float>(out.y); p.vz[i] = static_cast<float>(out.z);
    }
}

Vec3 ClothContactScene::clampOutside(const Vec3& in) const {
    Vec3 p = in;
    p.y = std::max(p.y, cfg_.thickness + 0.01);
    for (int it = 0; it < 4; ++it) {
        for (int i = 0; i < cloth_->colliderCount(); ++i) {
            const auto& c = cloth_->collider(i);
            if (!c.enabled) continue;
            auto d = [&](const Vec3& q) { return cloth_->colliderSignedDistance(i, static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z)); };
            const double sd = d(p);
            if (sd >= 0.005) continue;
            const double e = 1e-3;
            Vec3 n{d(p + Vec3{e, 0, 0}) - d(p - Vec3{e, 0, 0}), d(p + Vec3{0, e, 0}) - d(p - Vec3{0, e, 0}), d(p + Vec3{0, 0, e}) - d(p - Vec3{0, 0, e})};
            n = n.lenSq() > 1e-20 ? n.normalized() : Vec3{0, 1, 0};
            p += n * (0.005 - sd);
        }
        if (sdfRoot_ >= 0) {
            const double sd = sdf_.eval(p) - cfg_.thickness;
            if (sd < 0.005) p += sdf_.evalNormal(p) * (0.005 - sd);
        }
    }
    return p;
}

double ClothContactScene::minClearance() const {
    double best = cloth_->minColliderClearance();
    if (sdfRoot_ >= 0) {
        const auto& p = cloth_->particles();
        for (int i = 0; i < p.count; ++i) best = std::min(best, sdf_.eval(clothPos(p, i)) - cfg_.thickness);
    }
    return best;
}

void ClothContactScene::advance(double dt) {
    if (cfg_.layout == ClothContactLayout::Conveyor) {
        if (moving_) mover_.vel = {cfg_.conveyorSpeed, 0, 0};
        else mover_.vel = {0, 0, 0};
        mover_.pos += mover_.vel * dt;
        cloth_->updateCollider(moverId_, boxCollider(mover_, mu_, cfg_.thickness));
    } else if (cfg_.layout == ClothContactLayout::Showcase) {
        if (moving_) phase_ += dt;
        const Vec3 prev = mover_.pos;
        moverOffset_ = moverOffset_ * std::exp(-1.5 * dt);
        moverKick_ *= std::exp(-2.0 * dt);
        const Vec3 next = Vec3{-0.1 + 0.12 * std::sin(0.9 * phase_), 0.25 + 0.03 * std::sin(1.3 * phase_), 0.06 * std::sin(0.6 * phase_)} + moverOffset_;
        mover_.pos = prev + clampLen(next - prev, 1.0 * dt);
        mover_.vel = (mover_.pos - prev) / dt;
        mover_.rot = Quat::fromAxisAngle({0, 1, 0}, 0.35 * std::sin(0.7 * phase_) + moverKick_);
        cloth_->updateCollider(moverId_, boxCollider(mover_, mu_, cfg_.thickness));
        sdfPrev_ = sdfNext_;
        sdfNext_ = {0.35 + 0.08 * std::sin(1.1 * phase_), 0.2, -0.35};
        if (dropPending_) {
            dropPending_ = false; // this step commits the spawn pose while disabled
        } else if (dropActive_) {
            cloth_->setColliderEnabled(dropId_, true);
            dropVel_.y -= 9.81 * dt;
            dropVel_ = clampLen(dropVel_, 2.5);
            dropPos_ += dropVel_ * dt;
            const double rest = 0.5 + dropRadius_ + 0.04;
            if (dropPos_.y < rest) { dropPos_.y = rest; dropVel_ = {0, 0, 0}; }
            cloth_->updateCollider(dropId_, sphereCollider(dropPos_, dropRadius_, mu_, cfg_.thickness));
        }
    }
    if (dragVertex_ >= 0) {
        const Vec3 cur = clothPos(cloth_->particles(), dragVertex_);
        const Vec3 t = clampOutside(cur + clampLen(dragTarget_ - cur, 2.0 * dt));
        cloth_->movePin(dragVertex_, static_cast<float>(t.x), static_cast<float>(t.y), static_cast<float>(t.z));
    }
    cloth_->step(static_cast<float>(dt));

    const auto& p = cloth_->particles();
    const double mass = cloth_->config().massPerVertex;
    double ke = 0, pe = 0, vmax = 0, vsum = 0;
    Vec3 c{0, 0, 0};
    bool ok = true;
    int contacts = 0;
    for (int i = 0; i < p.count; ++i) {
        const Vec3 x = clothPos(p, i), v = clothVel(p, i);
        ok = ok && fin(x) && fin(v);
        c += x;
        ke += 0.5 * mass * v.lenSq();
        pe += mass * 9.81 * x.y;
        vmax = std::max(vmax, v.len());
        vsum += v.len();
        bool hit = sdfRoot_ >= 0 && sdf_.eval(x) - cfg_.thickness < 0.005;
        for (int k = 0; k < cloth_->colliderCount() && !hit; ++k)
            if (cloth_->collider(k).enabled && cloth_->colliderSignedDistance(k, p.px[i], p.py[i], p.pz[i]) < 0.005) hit = true;
        if (hit) ++contacts;
    }
    if (contacts > 0 && m_.activeContacts == 0) emitContact(0, 1, c / static_cast<double>(p.count), {0, 1, 0}, vmax, mass * vmax, 0.1);
    m_.finite = m_.finite && ok;
    m_.kineticEnergy = ke;
    m_.potentialEnergy = pe;
    m_.peakKineticEnergy = std::max(m_.peakKineticEnergy, ke);
    m_.maxSpeed = vmax;
    m_.activeContacts = contacts;
    m_.clothCentroid = c / static_cast<double>(p.count);
    m_.clothMeanSpeed = vsum / p.count;
    m_.clothStretch = cloth_->maxEdgeStretch();
    m_.peakClothStretch = std::max(m_.peakClothStretch, m_.clothStretch);
    m_.maxPenetration = std::max(m_.maxPenetration, -minClearance());
}

bool ClothContactScene::onImpulse(const CoupledInteraction& in) {
    const Vec3 dv = clampLen(in.vector * in.strength, 5.0);
    if (in.target == 1 && cfg_.layout == ClothContactLayout::Showcase) {
        moverOffset_ = clampLen(moverOffset_ + dv * 0.1, 0.2);
        moverOffset_.y = clampVal(moverOffset_.y, 0.0, 0.15);
        moverKick_ = clampVal(moverKick_ + 0.1 * dv.len(), -0.4, 0.4);
        return true;
    }
    const auto& p = cloth_->particles();
    for (int i = 0; i < p.count; ++i) {
        if (p.invM[i] <= 0) continue;
        const Vec3 v = clothVel(p, i) + dv;
        cloth_->setVertexVelocity(i, static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z));
    }
    return true;
}

bool ClothContactScene::onDragBegin(const Vec3& q) {
    const auto& p = cloth_->particles();
    double bd = 1e18;
    for (int i = 0; i < p.count; ++i) {
        const double d = (clothPos(p, i) - q).lenSq();
        if (d < bd) { bd = d; dragVertex_ = i; }
    }
    if (dragVertex_ < 0) return false;
    cloth_->pinVertex(dragVertex_);
    dragTarget_ = clothPos(p, dragVertex_);
    return true;
}

void ClothContactScene::onDragEnd() {
    if (dragVertex_ >= 0) cloth_->releasePin(dragVertex_);
    dragVertex_ = -1;
}

bool ClothContactScene::onDrop(const CoupledInteraction& in) {
    if (dropId_ < 0) return false;
    dropPos_ = {clampVal(in.position.x, -0.3, 0.1), 1.6, clampVal(in.position.z, -0.2, 0.2)};
    dropVel_ = {0, -clampVal(in.strength, 0.0, 2.0), 0};
    dropActive_ = true;
    dropPending_ = true;
    // Place the collider at the spawn point without sweeping it through the cloth.
    cloth_->updateCollider(dropId_, sphereCollider(dropPos_, dropRadius_, mu_, cfg_.thickness));
    cloth_->setColliderEnabled(dropId_, false);
    return true;
}

uint64_t ClothContactScene::stateHash() const {
    Hasher h;
    const auto& p = cloth_->particles();
    for (int i = 0; i < p.count; ++i) {
        h.add(p.px[i]); h.add(p.py[i]); h.add(p.pz[i]);
        h.add(p.vx[i]); h.add(p.vy[i]); h.add(p.vz[i]);
    }
    h.add(mover_.pos); h.add(mover_.rot);
    return h.h;
}

// ============================================================================
// Runner
// ============================================================================
CoupledSceneRunner::CoupledSceneRunner(CoupledSceneKind kind) { select(kind); }

void CoupledSceneRunner::select(CoupledSceneKind kind) {
    switch (kind) {
    case CoupledSceneKind::RigidSoft: adopt(std::make_unique<RigidSoftScene>()); break;
    case CoupledSceneKind::FluidSolid: adopt(std::make_unique<FluidSolidScene>()); break;
    case CoupledSceneKind::ClothContact: adopt(std::make_unique<ClothContactScene>()); break;
    case CoupledSceneKind::SoftRecovery: adopt(std::make_unique<SoftRecoveryScene>()); break;
    }
}

void CoupledSceneRunner::adopt(std::unique_ptr<CoupledScene> scene) {
    if (!scene) return;
    scene_ = std::move(scene);
    log_.clear();
}

void CoupledSceneRunner::reset() { scene_->reset(); log_.clear(); }
void CoupledSceneRunner::step(double dt) { scene_->step(dt); }
void CoupledSceneRunner::stepFrames(int frames, double dt) { for (int i = 0; i < frames; ++i) scene_->step(dt); }

bool CoupledSceneRunner::interact(const CoupledInteraction& in) {
    const bool ok = scene_->interact(in);
    if (ok) log_.push_back({scene_->metrics().frame, in});
    return ok;
}

bool CoupledSceneRunner::impulse(const Vec3& dv, int target) {
    CoupledInteraction in; in.kind = CoupledInteractionKind::Impulse; in.vector = dv; in.target = target;
    return interact(in);
}
bool CoupledSceneRunner::beginDrag(const Vec3& p) {
    CoupledInteraction in; in.kind = CoupledInteractionKind::DragBegin; in.position = p;
    return interact(in);
}
bool CoupledSceneRunner::moveDrag(const Vec3& p) {
    CoupledInteraction in; in.kind = CoupledInteractionKind::DragMove; in.position = p;
    return interact(in);
}
bool CoupledSceneRunner::endDrag() {
    CoupledInteraction in; in.kind = CoupledInteractionKind::DragEnd;
    return interact(in);
}
bool CoupledSceneRunner::setWind(const Vec3& w) {
    CoupledInteraction in; in.kind = CoupledInteractionKind::Wind; in.vector = w;
    return interact(in);
}
bool CoupledSceneRunner::drop(const Vec3& p, double strength) {
    CoupledInteraction in; in.kind = CoupledInteractionKind::Drop; in.position = p; in.strength = strength;
    return interact(in);
}

} // namespace mphys
