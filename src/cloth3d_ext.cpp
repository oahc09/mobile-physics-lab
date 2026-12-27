#include "mphys/cloth3d.hpp"
#include "mphys/math.hpp"

#include <cmath>
#include <limits>

// B2 extensions for Cloth3DSim: runtime pins, multiple kinematic colliders with
// velocity-aware Coulomb friction, and spatiotemporal aerodynamic wind.
// The legacy step() path is untouched; step() only dispatches here once an
// extension API has been used.

namespace mphys {

namespace {

struct V3 {
    float x = 0, y = 0, z = 0;
};

inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 lerp(V3 a, V3 b, float t) { return a + (b - a) * t; }

struct Query {
    float sd = std::numeric_limits<float>::infinity(); // signed distance to surface
    V3 n{0, 1, 0};                                     // outward unit normal
    V3 q;                                              // closest surface point
};

void normalizeQuat(float& x, float& y, float& z, float& w) {
    const float l = std::sqrt(x * x + y * y + z * z + w * w);
    if (l > 1e-12f) { x /= l; y /= l; z /= l; w /= l; }
    else { x = y = z = 0.0f; w = 1.0f; }
}

// Rotate v by unit quaternion q.
V3 rotate(const ClothCollider3D& c, V3 v) {
    const V3 u{c.qx, c.qy, c.qz};
    const V3 t = cross(u, v) * 2.0f;
    return v + t * c.qw + cross(u, t);
}
V3 rotateInv(const ClothCollider3D& c, V3 v) {
    ClothCollider3D ci = c;
    ci.qx = -c.qx; ci.qy = -c.qy; ci.qz = -c.qz;
    return rotate(ci, v);
}

ClothCollider3D interpolatePose(const ClothCollider3D& a, const ClothCollider3D& b, float t) {
    ClothCollider3D o = b;
    o.ax = a.ax + (b.ax - a.ax) * t;
    o.ay = a.ay + (b.ay - a.ay) * t;
    o.az = a.az + (b.az - a.az) * t;
    o.bx = a.bx + (b.bx - a.bx) * t;
    o.by = a.by + (b.by - a.by) * t;
    o.bz = a.bz + (b.bz - a.bz) * t;
    o.radius = a.radius + (b.radius - a.radius) * t;
    float bw = b.qw, bx = b.qx, by = b.qy, bz = b.qz;
    if (a.qx * bx + a.qy * by + a.qz * bz + a.qw * bw < 0.0f) { bw = -bw; bx = -bx; by = -by; bz = -bz; }
    o.qx = a.qx + (bx - a.qx) * t;
    o.qy = a.qy + (by - a.qy) * t;
    o.qz = a.qz + (bz - a.qz) * t;
    o.qw = a.qw + (bw - a.qw) * t;
    normalizeQuat(o.qx, o.qy, o.qz, o.qw);
    return o;
}


// Unit normal perpendicular to a capsule axis. Used when the query point lies
// on the centerline, where the radial direction is undefined. A +Z fallback
// would stay inside a capsule whose axis has a Z component.
V3 capsuleAxisFallbackNormal(V3 ab) {
    const float ab2 = dot(ab, ab);
    if (!(ab2 > 1e-12f)) return {0, 1, 0};
    const float inv = 1.0f / std::sqrt(ab2);
    const V3 u = ab * inv;
    V3 c = (std::fabs(u.x) < 0.9f) ? cross(u, V3{1, 0, 0}) : cross(u, V3{0, 1, 0});
    const float cl = len(c);
    return (cl > 1e-12f) ? c * (1.0f / cl) : V3{0, 1, 0};
}

Query queryCollider(const ClothCollider3D& c, V3 p) {
    Query r;
    const float th = c.thickness;
    switch (c.type) {
    case ClothColliderType::Sphere: {
        const V3 ctr{c.ax, c.ay, c.az};
        const V3 d = p - ctr;
        const float dl = len(d);
        r.n = (dl > 1e-8f) ? d * (1.0f / dl) : V3{0, 1, 0};
        r.sd = dl - c.radius - th;
        r.q = ctr + r.n * (c.radius + th);
        break;
    }
    case ClothColliderType::Capsule: {
        const V3 a{c.ax, c.ay, c.az}, b{c.bx, c.by, c.bz};
        const V3 ab = b - a;
        const float ab2 = dot(ab, ab);
        float t = (ab2 > 1e-12f) ? dot(p - a, ab) / ab2 : 0.0f;
        t = std::max(0.0f, std::min(1.0f, t));
        const V3 qc = a + ab * t;
        const V3 d = p - qc;
        const float dl = len(d);
        r.n = (dl > 1e-8f) ? d * (1.0f / dl) : capsuleAxisFallbackNormal(ab);
        r.sd = dl - c.radius - th;
        r.q = qc + r.n * (c.radius + th);
        break;
    }
    case ClothColliderType::Plane: {
        V3 n{c.bx, c.by, c.bz};
        const float nl = len(n);
        n = (nl > 1e-8f) ? n * (1.0f / nl) : V3{0, 1, 0};
        const V3 p0{c.ax, c.ay, c.az};
        r.n = n;
        r.sd = dot(p - p0, n) - th;
        r.q = p - n * r.sd;
        break;
    }
    case ClothColliderType::Box: {
        const V3 ctr{c.ax, c.ay, c.az};
        const V3 h{std::max(c.bx, 0.0f) + th, std::max(c.by, 0.0f) + th, std::max(c.bz, 0.0f) + th};
        const V3 l = rotateInv(c, p - ctr);
        const V3 d{std::fabs(l.x) - h.x, std::fabs(l.y) - h.y, std::fabs(l.z) - h.z};
        const V3 outside{std::max(d.x, 0.0f), std::max(d.y, 0.0f), std::max(d.z, 0.0f)};
        const float outLen = len(outside);
        V3 ln, lq;
        if (outLen > 1e-9f) {
            lq = {std::max(-h.x, std::min(h.x, l.x)), std::max(-h.y, std::min(h.y, l.y)), std::max(-h.z, std::min(h.z, l.z))};
            ln = (l - lq) * (1.0f / outLen);
            r.sd = outLen;
        } else {
            // Inside: exit through the closest face.
            const float px = h.x - std::fabs(l.x), py = h.y - std::fabs(l.y), pz = h.z - std::fabs(l.z);
            lq = l;
            ln = {0, 0, 0};
            if (px <= py && px <= pz) { ln.x = (l.x >= 0.0f) ? 1.0f : -1.0f; lq.x = ln.x * h.x; r.sd = -px; }
            else if (py <= pz) { ln.y = (l.y >= 0.0f) ? 1.0f : -1.0f; lq.y = ln.y * h.y; r.sd = -py; }
            else { ln.z = (l.z >= 0.0f) ? 1.0f : -1.0f; lq.z = ln.z * h.z; r.sd = -pz; }
        }
        r.n = rotate(c, ln);
        r.q = ctr + rotate(c, lq);
        break;
    }
    }
    return r;
}

// Closest points between segments p1q1 and p2q2 (Ericson, Real-Time Collision Detection).
void closestSegmentSegment(V3 p1, V3 q1, V3 p2, V3 q2, float& s, float& t, V3& c1, V3& c2) {
    const V3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    const float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    const float eps = 1e-12f;
    if (a <= eps && e <= eps) { s = t = 0.0f; }
    else if (a <= eps) { s = 0.0f; t = std::max(0.0f, std::min(1.0f, f / e)); }
    else {
        const float c = dot(d1, r);
        if (e <= eps) { t = 0.0f; s = std::max(0.0f, std::min(1.0f, -c / a)); }
        else {
            const float b = dot(d1, d2);
            const float denom = a * e - b * b;
            s = (denom > eps) ? std::max(0.0f, std::min(1.0f, (b * f - c * e) / denom)) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) { t = 0.0f; s = std::max(0.0f, std::min(1.0f, -c / a)); }
            else if (t > 1.0f) { t = 1.0f; s = std::max(0.0f, std::min(1.0f, (b - c) / a)); }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}

} // namespace

// ---------------------------------------------------------------------------
// Pins
// ---------------------------------------------------------------------------
void Cloth3DSim::pinVertex(int v, float x, float y, float z) {
    if (v < 0 || v >= p_.count) return;
    extended_ = true;
    const size_t k = static_cast<size_t>(v);
    Pin* pin = nullptr;
    for (auto& pn : pins_) if (pn.v == v) { pin = &pn; break; }
    const bool wasActive = pin && pin->active;
    if (!pin) {
        pins_.push_back(Pin{});
        pin = &pins_.back();
        pin->v = v;
    }
    pin->active = true;
    pin->sx = pin->tx = x;
    pin->sy = pin->ty = y;
    pin->sz = pin->tz = z;
    p_.px[k] = p_.prevX[k] = x;
    p_.py[k] = p_.prevY[k] = y;
    p_.pz[k] = p_.prevZ[k] = z;
    p_.vx[k] = p_.vy[k] = p_.vz[k] = 0.0f;
    p_.invM[k] = 0.0f;
    // Re-pinning (moving) an existing pin keeps the rest spans captured before.
    if (nodeLRA_.enabled && !wasActive) rebuildNodeLRA();
}

void Cloth3DSim::pinVertex(int v) {
    if (v < 0 || v >= p_.count) return;
    const size_t k = static_cast<size_t>(v);
    pinVertex(v, p_.px[k], p_.py[k], p_.pz[k]);
}

bool Cloth3DSim::movePin(int v, float x, float y, float z) {
    for (auto& pn : pins_) {
        if (pn.v == v && pn.active) {
            pn.tx = x; pn.ty = y; pn.tz = z;
            return true;
        }
    }
    return false;
}

bool Cloth3DSim::releasePin(int v) {
    for (auto& pn : pins_) {
        if (pn.v == v && pn.active) {
            pn.active = false;
            const size_t k = static_cast<size_t>(v);
            p_.invM[k] = baseInvM_[k];
            // Keep the travel velocity of the pin so the release is continuous.
            if (lastDt_ > 0.0f) {
                p_.vx[k] = (p_.px[k] - p_.prevX[k]) / lastDt_;
                p_.vy[k] = (p_.py[k] - p_.prevY[k]) / lastDt_;
                p_.vz[k] = (p_.pz[k] - p_.prevZ[k]) / lastDt_;
            }
            if (nodeLRA_.enabled) rebuildNodeLRA();
            return true;
        }
    }
    return false;
}

bool Cloth3DSim::isPinned(int v) const {
    if (v < 0 || v >= p_.count) return false;
    for (const auto& pn : pins_) if (pn.v == v && pn.active) return true;
    return p_.invM[static_cast<size_t>(v)] <= 0.0f;
}

int Cloth3DSim::pinCount() const {
    int n = 0;
    for (const auto& pn : pins_) if (pn.active) ++n;
    for (int i = 0; i < p_.count; ++i) {
        bool runtime = false;
        for (const auto& pn : pins_) if (pn.v == i && pn.active) { runtime = true; break; }
        if (!runtime && p_.invM[static_cast<size_t>(i)] <= 0.0f) ++n;
    }
    return n;
}

void Cloth3DSim::setVertexPosition(int v, float x, float y, float z) {
    if (v < 0 || v >= p_.count) return;
    const size_t k = static_cast<size_t>(v);
    p_.px[k] = p_.prevX[k] = x;
    p_.py[k] = p_.prevY[k] = y;
    p_.pz[k] = p_.prevZ[k] = z;
    for (auto& pn : pins_) {
        if (pn.v == v && pn.active) { pn.sx = pn.tx = x; pn.sy = pn.ty = y; pn.sz = pn.tz = z; }
    }
}

void Cloth3DSim::setVertexVelocity(int v, float vx, float vy, float vz) {
    if (v < 0 || v >= p_.count) return;
    const size_t k = static_cast<size_t>(v);
    p_.vx[k] = vx; p_.vy[k] = vy; p_.vz[k] = vz;
}

void Cloth3DSim::applyPins(float alpha) {
    for (auto& pn : pins_) {
        if (!pn.active) continue;
        const size_t k = static_cast<size_t>(pn.v);
        p_.px[k] = pn.sx + (pn.tx - pn.sx) * alpha;
        p_.py[k] = pn.sy + (pn.ty - pn.sy) * alpha;
        p_.pz[k] = pn.sz + (pn.tz - pn.sz) * alpha;
        p_.invM[k] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Colliders
// ---------------------------------------------------------------------------
int Cloth3DSim::addCollider(const ClothCollider3D& c) {
    extended_ = true;
    ColliderState s;
    s.cur = s.prev = s.target = c;
    normalizeQuat(s.cur.qx, s.cur.qy, s.cur.qz, s.cur.qw);
    s.prev = s.target = s.cur;
    colliders_.push_back(s);
    return static_cast<int>(colliders_.size()) - 1;
}

bool Cloth3DSim::updateCollider(int id, const ClothCollider3D& pose) {
    if (id < 0 || id >= colliderCount()) return false;
    auto& s = colliders_[static_cast<size_t>(id)];
    ClothCollider3D t = pose;
    t.friction = s.target.friction;
    t.thickness = s.target.thickness;
    t.enabled = s.target.enabled;
    normalizeQuat(t.qx, t.qy, t.qz, t.qw);
    s.target = t;
    return true;
}

bool Cloth3DSim::setColliderEnabled(int id, bool enabled) {
    if (id < 0 || id >= colliderCount()) return false;
    auto& s = colliders_[static_cast<size_t>(id)];
    s.cur.enabled = s.prev.enabled = s.target.enabled = enabled;
    return true;
}

bool Cloth3DSim::setColliderFriction(int id, float friction) {
    if (id < 0 || id >= colliderCount()) return false;
    auto& s = colliders_[static_cast<size_t>(id)];
    s.cur.friction = s.prev.friction = s.target.friction = std::max(0.0f, friction);
    return true;
}

double Cloth3DSim::colliderSignedDistance(int id, float x, float y, float z) const {
    if (id < 0 || id >= colliderCount()) return std::numeric_limits<double>::infinity();
    return static_cast<double>(queryCollider(colliders_[static_cast<size_t>(id)].cur, V3{x, y, z}).sd);
}

double Cloth3DSim::minColliderClearance() const {
    double best = std::numeric_limits<double>::infinity();
    for (const auto& s : colliders_) {
        if (!s.cur.enabled) continue;
        for (int i = 0; i < p_.count; ++i) {
            const size_t k = static_cast<size_t>(i);
            best = std::min(best, static_cast<double>(queryCollider(s.cur, V3{p_.px[k], p_.py[k], p_.pz[k]}).sd));
        }
    }
    return best;
}

void Cloth3DSim::solveExtraColliders(float alpha, float h, bool applyFriction) {
    if (colliders_.empty()) return;
    const int n = p_.count;
    fricNX_.assign(static_cast<size_t>(n), 0.0f);
    fricNY_.assign(static_cast<size_t>(n), 0.0f);
    fricNZ_.assign(static_cast<size_t>(n), 0.0f);
    fricD_.assign(static_cast<size_t>(n), 0.0f);
    std::vector<float> fricMu(static_cast<size_t>(n), 0.0f);
    std::vector<V3> surfVel(static_cast<size_t>(n));
    // Speculative contact margin: a resting contact resolved by projection ends with sd == 0,
    // so friction must also act on vertices that sit on (or extremely close to) the surface.
    std::vector<uint8_t> nearContact(static_cast<size_t>(n), 0);
    const float margin = 0.04f * std::max(cfg_.spacing, 1e-3f);

    auto record = [&](int i, V3 nrm, float depth, float mu, V3 vs) {
        const size_t k = static_cast<size_t>(i);
        fricNX_[k] += nrm.x * depth;
        fricNY_[k] += nrm.y * depth;
        fricNZ_[k] += nrm.z * depth;
        fricD_[k] += depth;
        fricMu[k] = std::max(fricMu[k], mu);
        surfVel[k] = vs;
    };

    // Structural edges (for edge contacts).
    std::vector<std::pair<int, int>> edges;
    if (edgeCollision_) {
        edges.reserve(static_cast<size_t>(2 * cfg_.rows * cfg_.cols));
        for (int r = 0; r < cfg_.rows; ++r)
            for (int c = 0; c < cfg_.cols; ++c) {
                if (c + 1 < cfg_.cols) edges.push_back({idx(r, c), idx(r, c + 1)});
                if (r + 1 < cfg_.rows) edges.push_back({idx(r, c), idx(r + 1, c)});
            }
    }

    for (auto& cs : colliders_) {
        const ClothCollider3D pose = interpolatePose(cs.prev, cs.target, alpha);
        if (!cs.target.enabled) continue;
        const float mu = cs.target.friction;

        // Surface velocity from the pose change over this step (translation; rotation ignored).
        const float stepDt = h * static_cast<float>(std::max(1, cfg_.substeps));
        const V3 velA{(cs.target.ax - cs.prev.ax) / stepDt, (cs.target.ay - cs.prev.ay) / stepDt, (cs.target.az - cs.prev.az) / stepDt};
        const V3 velB{(cs.target.bx - cs.prev.bx) / stepDt, (cs.target.by - cs.prev.by) / stepDt, (cs.target.bz - cs.prev.bz) / stepDt};

        auto surfaceVelAt = [&](V3 point) -> V3 {
            if (pose.type == ClothColliderType::Capsule) {
                const V3 a{pose.ax, pose.ay, pose.az}, b{pose.bx, pose.by, pose.bz};
                const V3 ab = b - a;
                const float ab2 = dot(ab, ab);
                float t = (ab2 > 1e-12f) ? dot(point - a, ab) / ab2 : 0.0f;
                t = std::max(0.0f, std::min(1.0f, t));
                return lerp(velA, velB, t);
            }
            if (rotationalFriction_) {
                float qx = cs.target.qx, qy = cs.target.qy, qz = cs.target.qz, qw = cs.target.qw;
                const float px = cs.prev.qx, py = cs.prev.qy, pz = cs.prev.qz, pw = cs.prev.qw;
                if (qx * px + qy * py + qz * pz + qw * pw < 0.0f) { qx = -qx; qy = -qy; qz = -qz; qw = -qw; }
                // dq = target * conj(prev)
                const V3 d{pw * qx - qw * px - (qy * pz - qz * py),
                           pw * qy - qw * py - (qz * px - qx * pz),
                           pw * qz - qw * pz - (qx * py - qy * px)};
                const V3 omega = d * (2.0f / stepDt);
                const V3 r = point - V3{pose.ax, pose.ay, pose.az};
                return velA + cross(omega, r);
            }
            return velA;
        };

        // Vertex contacts.
        for (int i = 0; i < n; ++i) {
            const size_t k = static_cast<size_t>(i);
            const V3 p{p_.px[k], p_.py[k], p_.pz[k]};
            const Query q = queryCollider(pose, p);
            if (q.sd < 0.0f) {
                const float depth = -q.sd;
                if (p_.invM[k] > 0.0f) {
                    p_.px[k] = q.q.x; p_.py[k] = q.q.y; p_.pz[k] = q.q.z;
                }
                record(i, q.n, depth, mu, surfaceVelAt(q.q));
            } else if (applyFriction && q.sd < margin) {
                record(i, q.n, 1e-9f, mu, surfaceVelAt(q.q));
                nearContact[k] = 1;
            }
        }

        // Edge contacts: the cloth edge must stay outside the collider.
        for (const auto& e : edges) {
            const size_t i = static_cast<size_t>(e.first), j = static_cast<size_t>(e.second);
            const V3 a{p_.px[i], p_.py[i], p_.pz[i]}, b{p_.px[j], p_.py[j], p_.pz[j]};
            float s = 0.5f;
            V3 nrm{0, 1, 0};
            float sd = std::numeric_limits<float>::infinity();
            V3 contact;
            if (pose.type == ClothColliderType::Capsule) {
                V3 c1, c2;
                float t = 0.0f;
                closestSegmentSegment(a, b, V3{pose.ax, pose.ay, pose.az}, V3{pose.bx, pose.by, pose.bz}, s, t, c1, c2);
                const V3 d = c1 - c2;
                const float dl = len(d);
                nrm = (dl > 1e-8f) ? d * (1.0f / dl) : capsuleAxisFallbackNormal(V3{pose.bx - pose.ax, pose.by - pose.ay, pose.bz - pose.az});
                sd = dl - pose.radius - pose.thickness;
                contact = c2;
            } else if (pose.type == ClothColliderType::Sphere) {
                const V3 ctr{pose.ax, pose.ay, pose.az};
                const V3 ab = b - a;
                const float ab2 = dot(ab, ab);
                s = (ab2 > 1e-12f) ? std::max(0.0f, std::min(1.0f, dot(ctr - a, ab) / ab2)) : 0.0f;
                const V3 c1 = a + ab * s;
                const V3 d = c1 - ctr;
                const float dl = len(d);
                nrm = (dl > 1e-8f) ? d * (1.0f / dl) : V3{0, 1, 0};
                sd = dl - pose.radius - pose.thickness;
                contact = ctr;
            } else if (pose.type == ClothColliderType::Plane) {
                const Query qa = queryCollider(pose, a), qb = queryCollider(pose, b);
                if (qa.sd <= qb.sd) { s = 0.0f; sd = qa.sd; nrm = qa.n; contact = qa.q; }
                else { s = 1.0f; sd = qb.sd; nrm = qb.n; contact = qb.q; }
            } else { // Box: sample interior points of the edge.
                for (int m = 1; m <= 3; ++m) {
                    const float sm = static_cast<float>(m) / 4.0f;
                    const Query qm = queryCollider(pose, lerp(a, b, sm));
                    if (qm.sd < sd) { sd = qm.sd; s = sm; nrm = qm.n; contact = qm.q; }
                }
            }
            if (sd >= 0.0f) continue;
            // Endpoint contacts are handled by vertex contacts.
            if (s < 1e-3f || s > 1.0f - 1e-3f) continue;
            const float depth = -sd;
            const float wi = p_.invM[i], wj = p_.invM[j];
            const float wsum = wi * (1.0f - s) * (1.0f - s) + wj * s * s;
            if (wsum > 0.0f) {
                const float li = depth * wi * (1.0f - s) / wsum;
                const float lj = depth * wj * s / wsum;
                p_.px[i] += nrm.x * li; p_.py[i] += nrm.y * li; p_.pz[i] += nrm.z * li;
                p_.px[j] += nrm.x * lj; p_.py[j] += nrm.y * lj; p_.pz[j] += nrm.z * lj;
            }
            const V3 vs = surfaceVelAt(contact);
            record(e.first, nrm, depth * (1.0f - s), mu, vs);
            record(e.second, nrm, depth * s, mu, vs);
        }
    }

    if (!applyFriction) return;
    contactN_.assign(static_cast<size_t>(n) * 3, 0.0f);
    contactMu_.assign(static_cast<size_t>(n), 0.0f);
    contactVs_.assign(static_cast<size_t>(n) * 3, 0.0f);
    contactOn_.assign(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        const size_t k = static_cast<size_t>(i);
        if (fricD_[k] <= 1e-8f && !nearContact[k]) continue;
        V3 nn{fricNX_[k], fricNY_[k], fricNZ_[k]};
        const float nl = len(nn);
        if (nl < 1e-12f) continue;
        nn = nn * (1.0f / nl);
        contactOn_[k] = 1;
        contactMu_[k] = fricMu[k];
        contactN_[3 * k] = nn.x; contactN_[3 * k + 1] = nn.y; contactN_[3 * k + 2] = nn.z;
        contactVs_[3 * k] = surfVel[k].x; contactVs_[3 * k + 1] = surfVel[k].y; contactVs_[3 * k + 2] = surfVel[k].z;
    }

    // Position-level Coulomb friction relative to the collider surface motion.
    for (int i = 0; i < n; ++i) {
        const size_t k = static_cast<size_t>(i);
        if ((fricD_[k] <= 0.0f && !nearContact[k]) || p_.invM[k] <= 0.0f) continue;
        V3 nrm{fricNX_[k], fricNY_[k], fricNZ_[k]};
        const float nl = len(nrm);
        if (nl < 1e-12f) continue;
        nrm = nrm * (1.0f / nl);
        const V3 dx{p_.px[k] - p_.prevX[k], p_.py[k] - p_.prevY[k], p_.pz[k] - p_.prevZ[k]};
        const V3 rel = dx - surfVel[k] * h;
        const V3 tang = rel - nrm * dot(rel, nrm);
        const float tl = len(tang);
        if (tl < 1e-12f) continue;
        // Normal load: penetration depth corrected this substep, plus the normal motion
        // cancelled while resting (relative normal velocity into the surface before the solve).
        float load = fricD_[k];
        if (nearContact[k]) {
            const V3 vin{p_.vx[k], p_.vy[k], p_.vz[k]};
            const float vn = dot(vin - surfVel[k], nrm);
            if (vn < 0.0f) load += -vn * h;
            // Resting support against gravity / aero pressing into the surface.
        }
        const float maxStatic = fricMu[k] * load;
        const float scale = (tl <= maxStatic) ? 1.0f : (maxStatic / tl);
        p_.px[k] -= tang.x * scale;
        p_.py[k] -= tang.y * scale;
        p_.pz[k] -= tang.z * scale;
    }
}

// ---------------------------------------------------------------------------
// Wind
// ---------------------------------------------------------------------------
void Cloth3DSim::setWindField(ClothWindFieldFn field, const ClothAeroParams& aero) {
    windField_ = std::move(field);
    aero_ = aero;
    if (windField_) {
        extended_ = true;
        if (tris_.empty()) {
            for (int r = 0; r + 1 < cfg_.rows; ++r) {
                for (int c = 0; c + 1 < cfg_.cols; ++c) {
                    const int a = idx(r, c), b = idx(r, c + 1), d = idx(r + 1, c), e = idx(r + 1, c + 1);
                    tris_.push_back(a); tris_.push_back(d); tris_.push_back(b);
                    tris_.push_back(b); tris_.push_back(d); tris_.push_back(e);
                }
            }
        }
    }
}

void Cloth3DSim::clearWindField() { windField_ = nullptr; }

void Cloth3DSim::applyAeroWind(float h, float tMid) {
    const int n = p_.count;
    aeroAx_.assign(static_cast<size_t>(n), 0.0f);
    aeroAy_.assign(static_cast<size_t>(n), 0.0f);
    aeroAz_.assign(static_cast<size_t>(n), 0.0f);
    const float invH = (h > 0.0f) ? 1.0f / h : 0.0f;
    const float entrain = airOn_ ? air_.entrainment : 1.0f;
    if (airOn_) {
        for (int i = 0; i < n; ++i) {
            const size_t k = static_cast<size_t>(i);
            velBeforeX_[k] = p_.vx[k]; velBeforeY_[k] = p_.vy[k]; velBeforeZ_[k] = p_.vz[k];
        }
    }
    auto pos = [&](int i) { const size_t k = static_cast<size_t>(i); return V3{p_.px[k], p_.py[k], p_.pz[k]}; };
    auto vel = [&](int i) {
        const size_t k = static_cast<size_t>(i);
        return V3{(p_.px[k] - p_.prevX[k]) * invH, (p_.py[k] - p_.prevY[k]) * invH, (p_.pz[k] - p_.prevZ[k]) * invH};
    };
    for (size_t t = 0; t + 2 < tris_.size(); t += 3) {
        const int ia = tris_[t], ib = tris_[t + 1], ic = tris_[t + 2];
        const V3 a = pos(ia), b = pos(ib), c = pos(ic);
        const V3 cr = cross(b - a, c - a);
        const float twiceArea = len(cr);
        if (twiceArea < 1e-12f) continue;
        const V3 nrm = cr * (1.0f / twiceArea);
        const float area = 0.5f * twiceArea;
        const V3 centroid = (a + b + c) * (1.0f / 3.0f);
        float wx = 0, wy = 0, wz = 0;
        windField_(centroid.x, centroid.y, centroid.z, tMid, wx, wy, wz);
        const V3 vrel = V3{wx, wy, wz} - (vel(ia) + vel(ib) + vel(ic)) * ((1.0f / 3.0f) * entrain);
        const float vn = dot(vrel, nrm);
        // Normal pressure ~ |v_rel . n| (v_rel . n) n, plus small tangential skin drag.
        const V3 fN = nrm * (0.5f * aero_.airDensity * aero_.normalDrag * area * std::fabs(vn) * vn);
        const float vrl = len(vrel);
        const V3 fT = vrel * (0.5f * aero_.airDensity * aero_.tangentDrag * area * vrl);
        const V3 f = (fN + fT) * (1.0f / 3.0f);
        for (int vi : {ia, ib, ic}) {
            const size_t k = static_cast<size_t>(vi);
            const float im = (p_.invM[k] > 0.0f) ? p_.invM[k] : baseInvM_[k];
            aeroAx_[k] += f.x * im;
            aeroAy_[k] += f.y * im;
            aeroAz_[k] += f.z * im;
        }
    }
    if (airOn_) limitAeroDeltaV(h, tMid);
}

// ---------------------------------------------------------------------------
// Extended step
// ---------------------------------------------------------------------------
void Cloth3DSim::stepExtended(float dt) {
    const int substeps = std::max(1, cfg_.substeps);
    const float h = dt / static_cast<float>(substeps);
    const float invH2 = 1.0f / (h * h);
    lastDt_ = dt;

    for (auto& pn : pins_) {
        if (!pn.active) continue;
        const size_t k = static_cast<size_t>(pn.v);
        pn.sx = p_.px[k]; pn.sy = p_.py[k]; pn.sz = p_.pz[k];
    }
    for (auto& cs : colliders_) cs.prev = cs.cur;
    if (bandedOn_) prepareBanded(h);

    for (int s = 0; s < substeps; ++s) {
        const float alpha = static_cast<float>(s + 1) / static_cast<float>(substeps);

        const float tMid = time_ + (static_cast<float>(s) + 0.5f) * h;
        if (airOn_ && !windField_) {
            for (int i = 0; i < p_.count; ++i) {
                const size_t k = static_cast<size_t>(i);
                velBeforeX_[k] = p_.vx[k]; velBeforeY_[k] = p_.vy[k]; velBeforeZ_[k] = p_.vz[k];
            }
        }
        if (windField_) {
            applyAeroWind(h, tMid);
            for (int i = 0; i < p_.count; ++i) {
                const size_t k = static_cast<size_t>(i);
                p_.prevX[k] = p_.px[k]; p_.prevY[k] = p_.py[k]; p_.prevZ[k] = p_.pz[k];
                if (p_.invM[k] <= 0.0f) continue;
                p_.vx[k] = (p_.vx[k] + aeroAx_[k] * h) * cfg_.damping;
                p_.vy[k] = (p_.vy[k] + (cfg_.gravityY + aeroAy_[k]) * h) * cfg_.damping;
                p_.vz[k] = (p_.vz[k] + aeroAz_[k] * h) * cfg_.damping;
                p_.px[k] += p_.vx[k] * h;
                p_.py[k] += p_.vy[k] * h;
                p_.pz[k] += p_.vz[k] * h;
            }
        } else {
            predictPositions(p_, cfg_.windX, cfg_.gravityY, cfg_.windZ, cfg_.damping, h, cfg_.useNeon);
        }
        if (airOn_) applyAirCoupling(h, tMid);
        applyPins(alpha);

        if (!bandedOn_) for (auto& b : batches_) b.resetLambdas();

        for (int it = 0; it < cfg_.iterations; ++it) {
            if (bandedOn_) {
                solveBanded(it);
            } else if (tensionOnly_) {
                for (size_t bi = 0; bi < batches_.size(); ++bi) {
                    const bool bend = bi >= 8;
                    if (!bend || tensionOnlyBend_) solveDistanceTension(batches_[bi], invH2);
                    else solveDistanceBatch(p_, batches_[bi], invH2, cfg_.useNeon);
                }
            } else {
                for (auto& b : batches_) solveDistanceBatch(p_, b, invH2, cfg_.useNeon);
            }
            if (nodeLRA_.enabled) solveNodeLRA(invH2);
            // Node-level LRA supersedes the legacy column LRA while it is enabled.
            if (cfg_.enableLRA && !nodeLRA_.enabled) {
                for (const auto& lra : lra_) {
                    if (p_.invM[static_cast<size_t>(lra.particleIdx)] <= 0.0f) continue;
                    float dx = p_.px[lra.particleIdx] - p_.px[lra.anchorIdx];
                    float dy = p_.py[lra.particleIdx] - p_.py[lra.anchorIdx];
                    float dz = p_.pz[lra.particleIdx] - p_.pz[lra.anchorIdx];
                    float dSq = dx * dx + dy * dy + dz * dz;
                    if (dSq > lra.maxDist * lra.maxDist && dSq > 1e-12f) {
                        float scale = lra.maxDist / std::sqrt(dSq);
                        p_.px[lra.particleIdx] = p_.px[lra.anchorIdx] + dx * scale;
                        p_.py[lra.particleIdx] = p_.py[lra.anchorIdx] + dy * scale;
                        p_.pz[lra.particleIdx] = p_.pz[lra.anchorIdx] + dz * scale;
                    }
                }
            }
            if (cfg_.enableSelfCollision) solveSelfCollision(h);
            if (cfg_.enableFloor) {
                for (int i = 0; i < p_.count; ++i) {
                    if (p_.invM[i] > 0.0f && p_.py[i] < cfg_.floorY) p_.py[i] = cfg_.floorY;
                }
            }
            if (cfg_.enableCapsule) solveCapsulePushout(p_, capsule_, cfg_.useNeon);
            solveExtraColliders(alpha, h, false);
            applyPins(alpha);
        }

        if (cfg_.enableSelfCollision) solveSelfCollision(h);
        if (cfg_.enableFloor) {
            for (int i = 0; i < p_.count; ++i) {
                if (p_.invM[i] > 0.0f && p_.py[i] < cfg_.floorY) p_.py[i] = cfg_.floorY;
            }
        }
        if (cfg_.enableCapsule) solveCapsulePushout(p_, capsule_, cfg_.useNeon);
        solveExtraColliders(alpha, h, true);
        if (extPos_) extPos_(p_, alpha, h);
        applyPins(alpha);

        updateVelocities(p_, h, cfg_.useNeon);
        applyContactFrictionVelocity(h);
        if (extVel_) extVel_(p_, alpha, h);
        applyPins(alpha);
    }

    for (auto& pn : pins_) {
        if (!pn.active) continue;
        pn.sx = pn.tx; pn.sy = pn.ty; pn.sz = pn.tz;
    }
    for (auto& cs : colliders_) cs.cur = cs.target;
    time_ += dt;
}


// Velocity-level Coulomb friction on cached contacts. Position-level friction alone is weak for
// resting contacts because the per-substep normal correction is tiny compared with tangential
// motion; the velocity update exposes the normal impulse (normal velocity removed by the contact),
// which gives a proper Coulomb bound mu * (|dv_n| + g_support * h).
void Cloth3DSim::applyContactFrictionVelocity(float h) {
    if (contactOn_.empty()) return;
    const float gSupport = std::fabs(cfg_.gravityY);
    for (int i = 0; i < p_.count; ++i) {
        const size_t k = static_cast<size_t>(i);
        if (!contactOn_[k] || p_.invM[k] <= 0.0f) continue;
        const V3 n{contactN_[3 * k], contactN_[3 * k + 1], contactN_[3 * k + 2]};
        const V3 vs{contactVs_[3 * k], contactVs_[3 * k + 1], contactVs_[3 * k + 2]};
        V3 v{p_.vx[k] - vs.x, p_.vy[k] - vs.y, p_.vz[k] - vs.z};
        // normal velocity before the constraint solve, from the substep displacement
        float vn = dot(v, n);
        V3 vt = v - n * vn;
        const float tl = len(vt);
        if (tl < 1e-9f) continue;
        // Support load: gravity component pressing into the surface plus any remaining normal approach.
        const float press = std::max(0.0f, -dot(V3{0.0f, cfg_.gravityY, 0.0f}, n)) ;
        const float dvMax = contactMu_[k] * (press + 0.5f * gSupport) * h + contactMu_[k] * std::max(0.0f, -vn);
        const float newTl = std::max(0.0f, tl - dvMax);
        vt = vt * (newTl / tl);
        if (vn < 0.0f) vn = 0.0f;
        const V3 out = vt + n * vn + vs;
        p_.vx[k] = out.x; p_.vy[k] = out.y; p_.vz[k] = out.z;
        // Keep positions consistent with the modified velocity.
        p_.px[k] = p_.prevX[k] + p_.vx[k] * h;
        p_.py[k] = p_.prevY[k] + p_.vy[k] * h;
        p_.pz[k] = p_.prevZ[k] + p_.vz[k] * h;
    }
    std::fill(contactOn_.begin(), contactOn_.end(), uint8_t{0});
}

} // namespace mphys
