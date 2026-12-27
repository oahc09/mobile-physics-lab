#include "mphys/solvers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace mphys {

namespace {

constexpr double kPenMin = 1.0;
constexpr double kPenMax = 1e9;
constexpr double kAVBDMargin = 0.0005;

struct SoftParams {
    double massScale = 1.0;
    double impulseScale = 0.0;
    double biasRate = 0.0;
};

SoftParams computeSoftParams(double h, double hertz, double zeta) {
    double omega = 2.0 * kPi * hertz;
    double a1 = 2.0 * zeta + omega * h;
    double a2 = h * omega * a1;
    double a3 = 1.0 / (1.0 + a2);
    return {a2 * a3, a3, omega / a1};
}

double effMass(const RigidBody2D& A, const RigidBody2D& B,
               const Vec2& rA, const Vec2& rB, const Vec2& d) {
    double rnA = rA.cross(d);
    double rnB = rB.cross(d);
    double k = A.im + B.im + A.iI * rnA * rnA + B.iI * rnB * rnB;
    return k > 0.0 ? (1.0 / k) : 0.0;
}

Vec2 relVel(const RigidBody2D& A, const RigidBody2D& B, const Vec2& rA, const Vec2& rB) {
    Vec2 vA{A.vx - A.w * rA.y, A.vy + A.w * rA.x};
    Vec2 vB{B.vx - B.w * rB.y, B.vy + B.w * rB.x};
    return vA - vB;
}

void applyImpulse(RigidBody2D& A, RigidBody2D& B, const Vec2& rA, const Vec2& rB, const Vec2& P) {
    A.vx += A.im * P.x;
    A.vy += A.im * P.y;
    A.w  += A.iI * rA.cross(P);
    B.vx -= B.im * P.x;
    B.vy -= B.im * P.y;
    B.w  -= B.iI * rB.cross(P);
}

void computeJointMass(const std::vector<RigidBody2D>& bodies, RevoluteJoint2D& j) {
    Vec2 pA, pB, rAw, rBw;
    j.anchors(bodies, pA, pB, rAw, rBw);
    const auto& B = bodies[j.bodyB];
    double kxx = (j.bodyA >= 0 ? bodies[j.bodyA].im : 0.0) + B.im;
    double kyy = kxx;
    double kxy = 0.0;
    if (j.bodyA >= 0) {
        const auto& A = bodies[j.bodyA];
        kxx += A.iI * rAw.y * rAw.y;
        kyy += A.iI * rAw.x * rAw.x;
        kxy -= A.iI * rAw.x * rAw.y;
    }
    kxx += B.iI * rBw.y * rBw.y;
    kyy += B.iI * rBw.x * rBw.x;
    kxy -= B.iI * rBw.x * rBw.y;
    double det = kxx * kyy - kxy * kxy;
    if (det <= 0.0) {
        j.mass[0] = j.mass[1] = j.mass[2] = 0.0;
    } else {
        j.mass[0] = kyy / det;
        j.mass[1] = kxx / det;
        j.mass[2] = -kxy / det;
    }
}

Vec2 jointCvel(const std::vector<RigidBody2D>& bodies, const RevoluteJoint2D& j) {
    Vec2 pA, pB, rAw, rBw;
    j.anchors(bodies, pA, pB, rAw, rBw);
    const auto& B = bodies[j.bodyB];
    Vec2 vB{B.vx - B.w * rBw.y, B.vy + B.w * rBw.x};
    Vec2 vA{0.0, 0.0};
    if (j.bodyA >= 0) {
        const auto& A = bodies[j.bodyA];
        vA = {A.vx - A.w * rAw.y, A.vy + A.w * rAw.x};
    }
    return vA - vB;
}

void applyJointImpulse(std::vector<RigidBody2D>& bodies, const RevoluteJoint2D& j, const Vec2& P) {
    Vec2 pA, pB, rAw, rBw;
    j.anchors(bodies, pA, pB, rAw, rBw);
    if (j.bodyA >= 0) {
        auto& A = bodies[j.bodyA];
        A.vx += A.im * P.x;
        A.vy += A.im * P.y;
        A.w  += A.iI * rAw.cross(P);
    }
    auto& B = bodies[j.bodyB];
    B.vx -= B.im * P.x;
    B.vy -= B.im * P.y;
    B.w  -= B.iI * rBw.cross(P);
}

void solveJointVelocity(std::vector<RigidBody2D>& bodies, RevoluteJoint2D& j,
                        double h, const SoftParams* soft) {
    Vec2 cv = jointCvel(bodies, j);
    Vec2 e = j.error(bodies);
    double cx = 0.0, cy = 0.0;
    if (soft == nullptr) {
        cx = -(cv.x + (kBaumgarte / h) * e.x);
        cy = -(cv.y + (kBaumgarte / h) * e.y);
    } else {
        cx = -soft->massScale * (cv.x + soft->biasRate * e.x) - soft->impulseScale * j.lam[0];
        cy = -soft->massScale * (cv.y + soft->biasRate * e.y) - soft->impulseScale * j.lam[1];
    }
    Vec2 P{j.mass[0] * cx + j.mass[2] * cy, j.mass[2] * cx + j.mass[1] * cy};
    j.lam[0] += P.x;
    j.lam[1] += P.y;
    applyJointImpulse(bodies, j, P);
}

void solveContactVelocity(std::vector<RigidBody2D>& bodies, Contact2D& c,
                          const SoftParams* soft, bool relax = false) {
    auto& A = bodies[c.idxA];
    auto& B = bodies[c.idxB];
    Vec2 rA = rotate2D(A.th, c.rA);
    Vec2 rB = rotate2D(B.th, c.rB);
    Vec2 n = c.n;
    Vec2 t = n.perp();

    // Friction (per-body override when >= 0, else kFriction)
    double mu = kFriction;
    if (A.friction >= 0.0 && B.friction >= 0.0) mu = std::sqrt(A.friction * B.friction);
    else if (A.friction >= 0.0) mu = A.friction;
    else if (B.friction >= 0.0) mu = B.friction;

    Vec2 rv = relVel(A, B, rA, rB);
    double vt = rv.dot(t);
    double dPt = -c.mt * vt;
    double maxF = mu * c.Pn;
    double newPt = clampVal(c.Pt + dPt, -maxF, maxF);
    dPt = newPt - c.Pt;
    c.Pt = newPt;
    applyImpulse(A, B, rA, rB, t * dPt);

    // Normal
    rv = relVel(A, B, rA, rB);
    double vn = rv.dot(n);
    double dPn = 0.0;
    if (soft == nullptr) {
        dPn = -c.mn * (vn + c.bias);
    } else {
        double s = contactSeparation(bodies, c);
        double ms = relax ? 1.0 : soft->massScale;
        double isc = relax ? 0.0 : soft->impulseScale;
        double bias = (relax || s > 0.0) ? 0.0 : (soft->biasRate * s);
        if (!relax && c.restitutionBias < 0.0 && s <= 0.0) {
            bias += c.restitutionBias;
        }
        dPn = -ms * c.mn * (vn + bias) - isc * c.Pn;
    }
    double newPn = std::max(0.0, c.Pn + dPn);
    dPn = newPn - c.Pn;
    c.Pn = newPn;
    applyImpulse(A, B, rA, rB, n * dPn);
}


// ---------------------------------------------------------------------------
// Breakable joints: reaction-force bookkeeping.
//
// Every solver stores a different internal multiplier for a joint. They are
// converted to a physical reaction force (Newtons = mass * acceleration):
//   PGS / TGS : lam is the impulse applied during the (sub)step  -> F = lam / h
//   XPBD      : xl is the accumulated position multiplier        -> F = xl / h^2
//   AVBD      : al is the augmented dual force                   -> F = al
// where h is the (sub)step length. For sub-stepped solvers the reported
// lastForce is the peak magnitude over the substeps of the step.
// ---------------------------------------------------------------------------
void beginJointForceStep(std::vector<RevoluteJoint2D>& joints) {
    for (auto& j : joints) {
        j.lastForce = 0.0;
        j.lastForceVec = {0.0, 0.0};
    }
}

void accumulateJointForce(RevoluteJoint2D& j, double fx, double fy) {
    const double mag = std::hypot(fx, fy);
    if (!std::isfinite(mag)) return;
    if (mag >= j.lastForce) {
        j.lastForce = mag;
        j.lastForceVec = {fx, fy};
    }
}

void wakeJointBodies(std::vector<RigidBody2D>& bodies, const RevoluteJoint2D& j) {
    const int n = static_cast<int>(bodies.size());
    for (int idx : {j.bodyA, j.bodyB}) {
        if (idx < 0 || idx >= n) continue;
        auto& b = bodies[static_cast<size_t>(idx)];
        if (b.isStatic) continue;
        b.sleeping = false;
        b.sleepTimer = 0.0;
    }
}

// Evaluated once per step after the solve. Breaking only flips flags and clears
// the solver caches; body velocities are never touched, so no impulse is added.
void finishJointForceStep(std::vector<RigidBody2D>& bodies, std::vector<RevoluteJoint2D>& joints,
                          PhysicsEventBuffer* events = nullptr) {
    for (auto& j : joints) {
        if (j.broken) {
            j.lastForce = 0.0;
            j.lastForceVec = {0.0, 0.0};
            continue;
        }
        if (!j.breakable || !(j.breakForce > 0.0)) {
            j.breakOverSteps = 0;
            continue;
        }
        if (j.lastForce > j.breakForce) {
            ++j.breakOverSteps;
            const int need = std::max(1, j.breakStepsRequired);
            if (j.breakOverSteps >= need) {
                j.broken = true;
                j.lam[0] = j.lam[1] = 0.0;
                j.xl[0] = j.xl[1] = 0.0;
                j.al[0] = j.al[1] = 0.0;
                wakeJointBodies(bodies, j);
                if (events) {
                    events->emitJointBreak(bodies, j, static_cast<int>(&j - joints.data()), j.lastForce);
                }
            }
        } else {
            j.breakOverSteps = 0;
        }
    }
}

} // namespace

// ============================================================================
// 1. PGS Solver
// ============================================================================
void PGSSolver::step(std::vector<RigidBody2D>& bodies,
                     std::vector<RevoluteJoint2D>& joints,
                     const std::vector<std::pair<int, int>>& ignorePairs,
                     double dt) {
    if (events_) events_->beginStep(bodies, dt);
    auto contacts = generateContacts(bodies, ignorePairs);
    for (auto& c : contacts) {
        auto it = cache_.find({c.idxA, c.idxB, c.feat.key()});
        if (it != cache_.end()) {
            c.Pn = it->second.first;
            c.Pt = it->second.second;
        }
    }

    for (auto& b : bodies) {
        if (!b.isStatic) {
            b.vx += gravity_.x * dt;
            b.vy += gravity_.y * dt;
        }
    }

    for (auto& c : contacts) {
        auto& A = bodies[c.idxA];
        auto& B = bodies[c.idxB];
        Vec2 rA = rotate2D(A.th, c.rA);
        Vec2 rB = rotate2D(B.th, c.rB);
        Vec2 n = c.n;
        Vec2 t = n.perp();
        c.mn = effMass(A, B, rA, rB, n);
        c.mt = effMass(A, B, rA, rB, t);
        double s = contactSeparation(bodies, c);
        c.bias = (kBaumgarte / dt) * std::min(0.0, s + kSlop);
        applyImpulse(A, B, rA, rB, n * c.Pn + t * c.Pt);
    }

    beginJointForceStep(joints);
    for (auto& j : joints) {
        if (j.broken) continue;
        computeJointMass(bodies, j);
        applyJointImpulse(bodies, j, {j.lam[0], j.lam[1]});
    }

    for (int it = 0; it < iters_; ++it) {
        for (auto& j : joints) {
            if (j.broken) continue;
            solveJointVelocity(bodies, j, dt, nullptr);
        }
        for (auto& c : contacts) solveContactVelocity(bodies, c, nullptr);
    }

    if (dt > 0.0) {
        for (auto& j : joints) {
            if (!j.broken) accumulateJointForce(j, j.lam[0] / dt, j.lam[1] / dt);
        }
    }
    finishJointForceStep(bodies, joints, events_);
    if (events_) events_->endStep(bodies);

    for (auto& b : bodies) {
        if (!b.isStatic) {
            b.x += dt * b.vx;
            b.y += dt * b.vy;
            b.th += dt * b.w;
        }
    }

    cache_.clear();
    for (const auto& c : contacts) {
        cache_[{c.idxA, c.idxB, c.feat.key()}] = {c.Pn, c.Pt};
    }
}

// ============================================================================
// FlatContactCache (zero-allocation warm-start hash table after reserve)
// ============================================================================
uint64_t FlatContactCache::makeKey(int a, int b, uint32_t feat) {
    return (static_cast<uint64_t>(static_cast<uint16_t>(a)) << 48) |
           (static_cast<uint64_t>(static_cast<uint16_t>(b)) << 32) |
           static_cast<uint64_t>(feat);
}

size_t FlatContactCache::hashKey(uint64_t k) {
    k = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
    k = (k ^ (k >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<size_t>(k ^ (k >> 31));
}

void FlatContactCache::reserve(size_t minEntries) {
    size_t cap = 64;
    while (cap < minEntries * 2) cap <<= 1;
    if (cap > table_.size()) {
        rehash(cap);
    }
}

void FlatContactCache::rehash(size_t newCap) {
    std::vector<Entry> next(newCap);
    const size_t mask = newCap - 1;
    for (const auto& e : table_) {
        if (e.gen != gen_) continue;
        size_t idx = hashKey(e.key) & mask;
        while (next[idx].gen == 1) idx = (idx + 1) & mask;
        next[idx] = {e.key, 1, e.Pn, e.Pt};
    }
    table_.swap(next);
    gen_ = 1;
}

void FlatContactCache::clear() {
    count_ = 0;
    ++gen_;
    if (gen_ == 0) {
        gen_ = 1;
        for (auto& e : table_) e.gen = 0;
    }
}

bool FlatContactCache::find(int a, int b, uint32_t feat, double& outPn, double& outPt) const {
    if (table_.empty() || count_ == 0) return false;
    const uint64_t key = makeKey(a, b, feat);
    const size_t mask = table_.size() - 1;
    size_t idx = hashKey(key) & mask;
    for (size_t probe = 0; probe < table_.size(); ++probe) {
        const Entry& e = table_[idx];
        if (e.gen != gen_) return false;
        if (e.key == key) {
            outPn = e.Pn;
            outPt = e.Pt;
            return true;
        }
        idx = (idx + 1) & mask;
    }
    return false;
}

void FlatContactCache::insert(int a, int b, uint32_t feat, double Pn, double Pt) {
    if (table_.empty() || (count_ + 1) * 2 > table_.size()) {
        rehash(std::max<size_t>(64, table_.size() * 2));
    }
    const uint64_t key = makeKey(a, b, feat);
    const size_t mask = table_.size() - 1;
    size_t idx = hashKey(key) & mask;
    while (table_[idx].gen == gen_) {
        if (table_[idx].key == key) {
            table_[idx].Pn = Pn;
            table_[idx].Pt = Pt;
            return;
        }
        idx = (idx + 1) & mask;
    }
    table_[idx] = {key, gen_, Pn, Pt};
    ++count_;
}

// ============================================================================
// 2. TGS Soft Step Solver (Primary 2D solver: broadphase, zero-alloc, islands)
// ============================================================================
void TGSSolver::reserve(size_t maxBodies, size_t maxContacts) {
    const size_t contactsCap = (maxContacts > 0) ? maxContacts : std::max<size_t>(64, maxBodies * 8);
    broadphase_.reserve(maxBodies, contactsCap);
    contacts_.reserve(contactsCap);
    cachePrev_.reserve(contactsCap);
    cacheCurr_.reserve(contactsCap);
    arena_.reserve(maxBodies * 32 + contactsCap * 2 + 1024);
}

void TGSSolver::wakeAll(std::vector<RigidBody2D>& bodies) {
    for (auto& b : bodies) {
        if (!b.isStatic) {
            b.sleeping = false;
            b.sleepTimer = 0.0;
        }
    }
}

void TGSSolver::wakeBody(std::vector<RigidBody2D>& bodies, int idx) {
    const int n = static_cast<int>(bodies.size());
    if (idx < 0 || idx >= n) return;
    auto& target = bodies[static_cast<size_t>(idx)];
    if (target.isStatic) return;
    const int isl = target.islandId;
    target.sleeping = false;
    target.sleepTimer = 0.0;
    if (isl >= 0) {
        for (auto& b : bodies) {
            if (!b.isStatic && b.islandId == isl) {
                b.sleeping = false;
                b.sleepTimer = 0.0;
            }
        }
    }
}

void TGSSolver::applyBodyImpulse(std::vector<RigidBody2D>& bodies, int idx, const Vec2& impulse, double angularImpulse) {
    if (idx < 0 || idx >= static_cast<int>(bodies.size())) return;
    auto& b = bodies[static_cast<size_t>(idx)];
    if (b.isStatic) return;
    if (!std::isfinite(impulse.x) || !std::isfinite(impulse.y) || !std::isfinite(angularImpulse)) return;
    wakeBody(bodies, idx);
    b.vx += impulse.x * b.im;
    b.vy += impulse.y * b.im;
    b.w += angularImpulse * b.iI;
}

void TGSSolver::applyBodyForce(std::vector<RigidBody2D>& bodies, int idx, const Vec2& force, double dt, double torque) {
    if (!std::isfinite(dt) || dt <= 0.0) return;
    applyBodyImpulse(bodies, idx, Vec2{force.x * dt, force.y * dt}, torque * dt);
}

bool TGSSolver::allAsleep(const std::vector<RigidBody2D>& bodies) {
    bool hasDynamic = false;
    for (const auto& b : bodies) {
        if (b.isStatic) continue;
        hasDynamic = true;
        if (!b.sleeping) return false;
    }
    return hasDynamic;
}

int TGSSolver::ufFind(int x) {
    while (ufParent_[x] != x) {
        ufParent_[x] = ufParent_[ufParent_[x]];
        x = ufParent_[x];
    }
    return x;
}

void TGSSolver::ufUnite(int a, int b) {
    const int ra = ufFind(a);
    const int rb = ufFind(b);
    if (ra != rb) {
        ufParent_[rb] = ra;
    }
}

void TGSSolver::step(std::vector<RigidBody2D>& bodies,
                     std::vector<RevoluteJoint2D>& joints,
                     const std::vector<std::pair<int, int>>& ignorePairs,
                     double dt) {
    const int n = static_cast<int>(bodies.size());
    if (n == 0 || dt <= 0.0) return;
    if (events_) events_->beginStep(bodies, dt);
    arena_.reset();

    // 1. Check gravity-change wake
    if (sleepCfg_.enabled) {
        // A sleeping body whose velocity was changed externally must wake its island.
        for (int i = 0; i < n; ++i) {
            const auto& b = bodies[static_cast<size_t>(i)];
            if (!b.isStatic && b.sleeping && (b.vx != 0.0 || b.vy != 0.0 || b.w != 0.0)) wakeBody(bodies, i);
        }
        // Joints propagate wake-up between connected bodies.
        bool propagated = !joints.empty();
        while (propagated) {
            propagated = false;
            for (const auto& j : joints) {
                if (j.broken || j.bodyA < 0 || j.bodyB < 0 || j.bodyA >= n || j.bodyB >= n) continue;
                const bool aS = bodies[static_cast<size_t>(j.bodyA)].isStatic, bS = bodies[static_cast<size_t>(j.bodyB)].isStatic;
                if (aS || bS) continue;
                const bool aZ = bodies[static_cast<size_t>(j.bodyA)].sleeping, bZ = bodies[static_cast<size_t>(j.bodyB)].sleeping;
                if (aZ != bZ) { wakeBody(bodies, aZ ? j.bodyA : j.bodyB); propagated = true; }
            }
        }

        if (hasPrevGravity_) {
            const Vec2 dg = gravity_ - prevGravity_;
            if (dg.len() > sleepCfg_.wakeGravityDelta) {
                wakeAll(bodies);
            }
        }
        prevGravity_ = gravity_;
        hasPrevGravity_ = true;

        if (allAsleep(bodies)) {
            contacts_.clear();
            // Nothing moved this step, so joint loads (and lastForce) are unchanged.
            // Sleeping pairs stay tracked as touching (see observeContacts).
            if (events_) events_->endStep(bodies);
            return;
        }
    }

    auto pairIgnored = [&](int i, int j) {
        for (const auto& p : ignorePairs) {
            if ((p.first == i && p.second == j) || (p.first == j && p.second == i)) return true;
        }
        return false;
    };

    // 2. Broadphase + narrowphase contact generation (reusable storage)
    contacts_.clear();
    if (useBroadphase_) {
        broadphase_.update(bodies, kContactMargin);
        const auto& pairs = broadphase_.pairs();

        if (!sleepCfg_.enabled) {
            for (const auto& pr : pairs) {
                if (!ignorePairs.empty() && pairIgnored(pr.a, pr.b)) continue;
                collideBodiesInto(pr.a, bodies[static_cast<size_t>(pr.a)],
                                  pr.b, bodies[static_cast<size_t>(pr.b)], contacts_);
            }
        } else {
            uint8_t* pairTested_ = arena_.allocFilled<uint8_t>(pairs.size(), 0);
            uint8_t* islandWoken_ = arena_.allocFilled<uint8_t>(static_cast<size_t>(n), 0);

            bool anyWoken = true;
            while (anyWoken) {
                anyWoken = false;
                for (size_t pi = 0; pi < pairs.size(); ++pi) {
                    if (pairTested_[pi]) continue;
                    const int i = pairs[pi].a;
                    const int j = pairs[pi].b;
                    const auto& A = bodies[static_cast<size_t>(i)];
                    const auto& B = bodies[static_cast<size_t>(j)];
                    const bool aActive = !A.isStatic && !A.sleeping;
                    const bool bActive = !B.isStatic && !B.sleeping;
                    if (!aActive && !bActive) continue;

                    pairTested_[pi] = 1;
                    if (!ignorePairs.empty() && pairIgnored(i, j)) continue;

                    const size_t before = contacts_.size();
                    collideBodiesInto(i, A, j, B, contacts_);
                    if (contacts_.size() > before) {
                        if (!A.isStatic && A.sleeping) {
                            islandWoken_[static_cast<size_t>(i)] = 1;
                            if (A.islandId >= 0 && A.islandId < n) {
                                islandWoken_[static_cast<size_t>(A.islandId)] = 1;
                            }
                            anyWoken = true;
                        }
                        if (!B.isStatic && B.sleeping) {
                            islandWoken_[static_cast<size_t>(j)] = 1;
                            if (B.islandId >= 0 && B.islandId < n) {
                                islandWoken_[static_cast<size_t>(B.islandId)] = 1;
                            }
                            anyWoken = true;
                        }
                    }
                }

                if (anyWoken) {
                    for (int i = 0; i < n; ++i) {
                        auto& b = bodies[static_cast<size_t>(i)];
                        if (b.isStatic || !b.sleeping) continue;
                        if (islandWoken_[static_cast<size_t>(i)] ||
                            (b.islandId >= 0 && b.islandId < n && islandWoken_[static_cast<size_t>(b.islandId)])) {
                            b.sleeping = false;
                            b.sleepTimer = 0.0;
                        }
                    }
                }
            }
        }
    } else {
        generateContactsInto(bodies, ignorePairs, contacts_, nullptr);
    }

    // Contact-begin events use the pre-solve approach speed.
    if (events_) events_->observeContacts(bodies, contacts_);

    // 3. Warm-start from previous flat contact cache & compute optional restitution bias
    for (auto& c : contacts_) {
        double pn = 0.0, pt = 0.0;
        if (cachePrev_.find(c.idxA, c.idxB, c.feat.key(), pn, pt)) {
            c.Pn = pn;
            c.Pt = pt;
        }
        const auto& A = bodies[static_cast<size_t>(c.idxA)];
        const auto& B = bodies[static_cast<size_t>(c.idxB)];
        const double e = std::max(A.restitution, B.restitution);
        if (e > 0.0) {
            const Vec2 rA = rotate2D(A.th, c.rA);
            const Vec2 rB = rotate2D(B.th, c.rB);
            const double vn = relVel(A, B, rA, rB).dot(c.n);
            c.restitutionBias = (vn < -1.0) ? (e * vn) : 0.0;
        } else {
            c.restitutionBias = 0.0;
        }
    }

    const double h = dt / static_cast<double>(substeps_);
    const SoftParams soft = computeSoftParams(h, hertz_, zeta_);

    beginJointForceStep(joints);
    for (int s = 0; s < substeps_; ++s) {
        for (auto& b : bodies) {
            if (b.isStatic || (sleepCfg_.enabled && b.sleeping)) continue;
            b.vx += gravity_.x * h;
            b.vy += gravity_.y * h;
            if (b.linearDamping > 0.0) {
                const double ld = 1.0 / (1.0 + b.linearDamping * h);
                b.vx *= ld;
                b.vy *= ld;
            }
            if (b.angularDamping > 0.0) {
                b.w /= (1.0 + b.angularDamping * h);
            }
        }
        for (auto& c : contacts_) {
            auto& A = bodies[static_cast<size_t>(c.idxA)];
            auto& B = bodies[static_cast<size_t>(c.idxB)];
            const Vec2 rA = rotate2D(A.th, c.rA);
            const Vec2 rB = rotate2D(B.th, c.rB);
            const Vec2 nVec = c.n;
            const Vec2 tVec = nVec.perp();
            c.mn = effMass(A, B, rA, rB, nVec);
            c.mt = effMass(A, B, rA, rB, tVec);
            applyImpulse(A, B, rA, rB, nVec * c.Pn + tVec * c.Pt);
        }
        for (auto& j : joints) {
            if (j.broken) continue;
            computeJointMass(bodies, j);
            applyJointImpulse(bodies, j, {j.lam[0], j.lam[1]});
        }

        for (int it = 0; it < iters_; ++it) {
            for (auto& j : joints) {
                if (j.broken) continue;
                solveJointVelocity(bodies, j, h, &soft);
            }
            for (auto& c : contacts_) solveContactVelocity(bodies, c, &soft, false);
        }

        for (auto& b : bodies) {
            if (b.isStatic || (sleepCfg_.enabled && b.sleeping)) continue;
            b.x += h * b.vx;
            b.y += h * b.vy;
            b.th += h * b.w;
        }

        if (relax_) {
            for (int it = 0; it < iters_; ++it) {
                for (auto& j : joints) {
                    if (j.broken) continue;
                    Vec2 cv = jointCvel(bodies, j);
                    Vec2 P{-(j.mass[0] * cv.x + j.mass[2] * cv.y),
                           -(j.mass[2] * cv.x + j.mass[1] * cv.y)};
                    j.lam[0] += P.x;
                    j.lam[1] += P.y;
                    applyJointImpulse(bodies, j, P);
                }
                for (auto& c : contacts_) solveContactVelocity(bodies, c, &soft, true);
            }
        }
        if (h > 0.0) {
            for (auto& j : joints) {
                if (!j.broken) accumulateJointForce(j, j.lam[0] / h, j.lam[1] / h);
            }
        }
        // Only apply impact restitution bias on the first substep
        if (s == 0) {
            for (auto& c : contacts_) c.restitutionBias = 0.0;
        }
    }
    finishJointForceStep(bodies, joints, events_);
    // Contact impulses are known after the solve: complete the ContactBegin records.
    if (events_) events_->finalizeContacts(bodies, contacts_);

    // 4. Update warm-start cache (swap flat tables, zero alloc)
    cacheCurr_.clear();
    for (const auto& c : contacts_) {
        cacheCurr_.insert(c.idxA, c.idxB, c.feat.key(), c.Pn, c.Pt);
    }
    std::swap(cachePrev_, cacheCurr_);

    // 5. 2D Island sleeping evaluation
    if (sleepCfg_.enabled) {
        ufParent_ = arena_.allocArray<int>(static_cast<size_t>(n));
        double* islandMinTimer_ = arena_.allocFilled<double>(static_cast<size_t>(n), std::numeric_limits<double>::infinity());
        uint8_t* islandAllowSleep_ = arena_.allocFilled<uint8_t>(static_cast<size_t>(n), 1);

        for (int i = 0; i < n; ++i) ufParent_[static_cast<size_t>(i)] = i;

        for (const auto& c : contacts_) {
            const auto& A = bodies[static_cast<size_t>(c.idxA)];
            const auto& B = bodies[static_cast<size_t>(c.idxB)];
            if (!A.isStatic && !B.isStatic && !A.sleeping && !B.sleeping) {
                ufUnite(c.idxA, c.idxB);
            }
        }
        for (const auto& j : joints) {
            if (j.broken) continue;
            if (j.bodyA >= 0 && j.bodyB >= 0 &&
                !bodies[static_cast<size_t>(j.bodyA)].isStatic &&
                !bodies[static_cast<size_t>(j.bodyB)].isStatic &&
                !bodies[static_cast<size_t>(j.bodyA)].sleeping &&
                !bodies[static_cast<size_t>(j.bodyB)].sleeping) {
                ufUnite(j.bodyA, j.bodyB);
            }
        }

        const double linThreshSq = sleepCfg_.linearVelThreshold * sleepCfg_.linearVelThreshold;
        const double angThreshSq = sleepCfg_.angularVelThreshold * sleepCfg_.angularVelThreshold;

        for (int i = 0; i < n; ++i) {
            auto& b = bodies[static_cast<size_t>(i)];
            if (b.isStatic || b.sleeping) continue;
            const double v2 = b.vx * b.vx + b.vy * b.vy;
            const double w2 = b.w * b.w;
            if (v2 <= linThreshSq && w2 <= angThreshSq) {
                b.sleepTimer += dt;
            } else {
                b.sleepTimer = 0.0;
            }
            const int r = ufFind(i);
            b.islandId = r;
            if (!b.allowSleep) islandAllowSleep_[static_cast<size_t>(r)] = 0;
            if (b.sleepTimer < islandMinTimer_[static_cast<size_t>(r)]) {
                islandMinTimer_[static_cast<size_t>(r)] = b.sleepTimer;
            }
        }

        for (int i = 0; i < n; ++i) {
            auto& b = bodies[static_cast<size_t>(i)];
            if (b.isStatic || b.sleeping) continue;
            const int r = ufFind(i);
            b.islandId = r;
            if (islandAllowSleep_[static_cast<size_t>(r)] &&
                islandMinTimer_[static_cast<size_t>(r)] >= sleepCfg_.timeToSleep) {
                b.sleeping = true;
                b.vx = 0.0;
                b.vy = 0.0;
                b.w = 0.0;
            }
        }
        ufParent_ = nullptr;
    }
    if (events_) events_->endStep(bodies);
}

// ============================================================================
// 3. XPBD Rigid Body Solver
// ============================================================================
void XPBDSolver::solveJoint(std::vector<RigidBody2D>& bodies, RevoluteJoint2D& j) {
    Vec2 pA, pB, rAw, rBw;
    j.anchors(bodies, pA, pB, rAw, rBw);
    Vec2 C = pA - pB;

    const auto& B = bodies[j.bodyB];
    double kxx = (j.bodyA >= 0 ? bodies[j.bodyA].im : 0.0) + B.im;
    double kyy = kxx;
    double kxy = 0.0;
    if (j.bodyA >= 0) {
        const auto& A = bodies[j.bodyA];
        kxx += A.iI * rAw.y * rAw.y;
        kyy += A.iI * rAw.x * rAw.x;
        kxy -= A.iI * rAw.x * rAw.y;
    }
    kxx += B.iI * rBw.y * rBw.y;
    kyy += B.iI * rBw.x * rBw.x;
    kxy -= B.iI * rBw.x * rBw.y;

    double det = kxx * kyy - kxy * kxy;
    if (det <= 0.0) return;

    double dl0 = -(kyy * C.x - kxy * C.y) / det;
    double dl1 = -(kxx * C.y - kxy * C.x) / det;
    j.xl[0] += dl0;
    j.xl[1] += dl1;

    if (j.bodyA >= 0) {
        auto& A = bodies[j.bodyA];
        A.x += A.im * dl0;
        A.y += A.im * dl1;
        A.th += A.iI * (-rAw.y * dl0 + rAw.x * dl1);
    }
    auto& Bmut = bodies[j.bodyB];
    Bmut.x -= Bmut.im * dl0;
    Bmut.y -= Bmut.im * dl1;
    Bmut.th -= Bmut.iI * (-rBw.y * dl0 + rBw.x * dl1);
}

void XPBDSolver::solveContact(std::vector<RigidBody2D>& bodies, Contact2D& c) {
    auto& A = bodies[c.idxA];
    auto& B = bodies[c.idxB];
    Vec2 n = c.n;
    Vec2 rA = rotate2D(A.th, c.rA);
    Vec2 rB = rotate2D(B.th, c.rB);
    double sep = ((A.x + rA.x) - (B.x + rB.x)) * n.x + ((A.y + rA.y) - (B.y + rB.y)) * n.y;
    double rnA = rA.cross(n);
    double rnB = rB.cross(n);
    double wn = A.im + B.im + A.iI * rnA * rnA + B.iI * rnB * rnB;
    if (wn <= 0.0) return;

    double dl = -sep / wn;
    double nextLn = std::max(0.0, c.ln + dl);
    dl = nextLn - c.ln;
    c.ln = nextLn;

    A.x += A.im * dl * n.x;
    A.y += A.im * dl * n.y;
    A.th += A.iI * rnA * dl;
    B.x -= B.im * dl * n.x;
    B.y -= B.im * dl * n.y;
    B.th -= B.iI * rnB * dl;
}

void XPBDSolver::step(std::vector<RigidBody2D>& bodies,
                      std::vector<RevoluteJoint2D>& joints,
                      const std::vector<std::pair<int, int>>& ignorePairs,
                      double dt) {
    double h = dt / static_cast<double>(substeps_);
    std::vector<double> prevX(bodies.size()), prevY(bodies.size()), prevTh(bodies.size());

    if (events_) events_->beginStep(bodies, dt);
    beginJointForceStep(joints);
    for (int s = 0; s < substeps_; ++s) {
        for (size_t i = 0; i < bodies.size(); ++i) {
            auto& b = bodies[i];
            prevX[i] = b.x;
            prevY[i] = b.y;
            prevTh[i] = b.th;
            if (b.isStatic) continue;
            b.vx += gravity_.x * h;
            b.vy += gravity_.y * h;
            b.x += h * b.vx;
            b.y += h * b.vy;
            b.th += h * b.w;
        }

        auto contacts = generateContacts(bodies, ignorePairs);
        flip_ = !flip_;
        if (flip_) std::reverse(contacts.begin(), contacts.end());

        for (auto& c : contacts) {
            c.ln = 0.0;
            c.lt = 0.0;
        }
        for (auto& j : joints) {
            j.xl[0] = j.xl[1] = 0.0;
        }

        for (int it = 0; it < iters_; ++it) {
            if (flip_) {
                for (int k = static_cast<int>(joints.size()) - 1; k >= 0; --k) {
                    if (joints[k].broken) continue;
                    solveJoint(bodies, joints[k]);
                }
            } else {
                for (auto& j : joints) {
                    if (j.broken) continue;
                    solveJoint(bodies, j);
                }
            }
            for (auto& c : contacts) solveContact(bodies, c);
        }

        for (size_t i = 0; i < bodies.size(); ++i) {
            auto& b = bodies[i];
            if (b.isStatic) continue;
            b.vx = (b.x - prevX[i]) / h;
            b.vy = (b.y - prevY[i]) / h;
            b.w  = (b.th - prevTh[i]) / h;
        }

        // XPBD position multiplier -> force: F = lambda / h^2 (peak over substeps).
        if (h > 0.0) {
            const double invH2 = 1.0 / (h * h);
            for (auto& j : joints) {
                if (!j.broken) accumulateJointForce(j, j.xl[0] * invH2, j.xl[1] * invH2);
            }
        }

        // Velocity-level Coulomb friction pass
        for (const auto& c : contacts) {
            auto& A = bodies[c.idxA];
            auto& B = bodies[c.idxB];
            Vec2 n = c.n;
            Vec2 t = n.perp();
            Vec2 rA = rotate2D(A.th, c.rA);
            Vec2 rB = rotate2D(B.th, c.rB);
            Vec2 rv = relVel(A, B, rA, rB);
            double vt = rv.dot(t);
            double rtA = rA.cross(t);
            double rtB = rB.cross(t);
            double wt = A.im + B.im + A.iI * rtA * rtA + B.iI * rtB * rtB;
            if (wt <= 0.0) continue;
            double lim = kFriction * c.ln / h;
            double dP = clampVal(-vt / wt, -lim, lim);
            A.vx += A.im * dP * t.x;
            A.vy += A.im * dP * t.y;
            A.w  += A.iI * rtA * dP;
            B.vx -= B.im * dP * t.x;
            B.vy -= B.im * dP * t.y;
            B.w  -= B.iI * rtB * dP;
        }
    }
    finishJointForceStep(bodies, joints, events_);
    if (events_) events_->endStep(bodies);
}

// ============================================================================
// 4. AVBD Solver (Augmented Vertex Block Descent)
// ============================================================================
void AVBDSolver::AVBDManifold::initialize(const std::vector<RigidBody2D>& bodies,
                                          const std::vector<Contact2D>& raw) {
    std::vector<AVBDContact> old = std::move(contacts);
    contacts.clear();
    contacts.reserve(raw.size());

    const auto& A = bodies[idxA];
    const auto& B = bodies[idxB];

    for (const auto& rc : raw) {
        AVBDContact c;
        c.rA = rc.rA;
        c.rB = rc.rB;
        c.n = rc.n;
        c.feat = rc.feat.key();
        c.pen[0] = c.pen[1] = 0.0;
        c.lam[0] = c.lam[1] = 0.0;
        for (const auto& oc : old) {
            if (oc.feat == c.feat) {
                c.pen[0] = oc.pen[0]; c.pen[1] = oc.pen[1];
                c.lam[0] = oc.lam[0]; c.lam[1] = oc.lam[1];
                break;
            }
        }
        Vec2 n = c.n;
        Vec2 t = n.perp();
        Vec2 rAw = rotate2D(A.th, c.rA);
        Vec2 rBw = rotate2D(B.th, c.rB);

        c.JAn[0] =  n.x; c.JAn[1] =  n.y; c.JAn[2] =  rAw.cross(n);
        c.JBn[0] = -n.x; c.JBn[1] = -n.y; c.JBn[2] = -rBw.cross(n);
        c.JAt[0] =  t.x; c.JAt[1] =  t.y; c.JAt[2] =  rAw.cross(t);
        c.JBt[0] = -t.x; c.JBt[1] = -t.y; c.JBt[2] = -rBw.cross(t);

        double dx = (A.x + rAw.x) - (B.x + rBw.x);
        double dy = (A.y + rAw.y) - (B.y + rBw.y);
        c.C0[0] = n.x * dx + n.y * dy + kAVBDMargin;
        c.C0[1] = t.x * dx + t.y * dy;

        contacts.push_back(c);
    }
}

std::pair<double, double> AVBDSolver::manifoldC(const std::vector<RigidBody2D>& bodies,
                                                const AVBDManifold& m,
                                                const AVBDContact& c,
                                                double alpha) const {
    const auto& A = bodies[m.idxA];
    const auto& B = bodies[m.idxB];
    double dA[3] = {0, 0, 0};
    double dB[3] = {0, 0, 0};
    if (!A.isStatic) { dA[0] = A.x - A.iniX; dA[1] = A.y - A.iniY; dA[2] = A.th - A.iniTh; }
    if (!B.isStatic) { dB[0] = B.x - B.iniX; dB[1] = B.y - B.iniY; dB[2] = B.th - B.iniTh; }

    double Cn = c.C0[0] * (1.0 - alpha);
    double Ct = c.C0[1] * (1.0 - alpha);
    for (int k = 0; k < 3; ++k) {
        Cn += c.JAn[k] * dA[k] + c.JBn[k] * dB[k];
        Ct += c.JAt[k] * dA[k] + c.JBt[k] * dB[k];
    }
    return {Cn, Ct};
}

std::pair<double, double> AVBDSolver::jointC(const std::vector<RigidBody2D>& bodies,
                                             const RevoluteJoint2D& j,
                                             double alpha) const {
    Vec2 pA, pB, rAw, rBw;
    j.anchors(bodies, pA, pB, rAw, rBw);
    return {(pA.x - pB.x) - j.C0[0] * alpha, (pA.y - pB.y) - j.C0[1] * alpha};
}

void AVBDSolver::step(std::vector<RigidBody2D>& bodies,
                      std::vector<RevoluteJoint2D>& joints,
                      const std::vector<std::pair<int, int>>& ignorePairs,
                      double dt) {
    double h = dt / static_cast<double>(substeps_);
    if (events_) events_->beginStep(bodies, dt);
    beginJointForceStep(joints);
    for (int s = 0; s < substeps_; ++s) {
        substep(bodies, joints, ignorePairs, h);
        // AVBD dual variable al is already a force (the inertial term uses m / h^2).
        for (auto& j : joints) {
            if (!j.broken) accumulateJointForce(j, j.al[0], j.al[1]);
        }
    }
    finishJointForceStep(bodies, joints, events_);
    if (events_) events_->endStep(bodies);
}

void AVBDSolver::substep(std::vector<RigidBody2D>& bodies,
                         std::vector<RevoluteJoint2D>& joints,
                         const std::vector<std::pair<int, int>>& ignorePairs,
                         double dt) {
    // 1. Broadphase + Manifolds
    std::map<std::pair<int, int>, AVBDManifold> nextManifolds;
    const int n = static_cast<int>(bodies.size());
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const auto& A = bodies[i];
            const auto& B = bodies[j];
            if (A.isStatic && B.isStatic) continue;
            bool skip = false;
            for (const auto& ig : ignorePairs) {
                if ((ig.first == i && ig.second == j) || (ig.first == j && ig.second == i)) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;

            double dx = B.x - A.x;
            double dy = B.y - A.y;
            double rr = std::hypot(A.hx, A.hy) + std::hypot(B.hx, B.hy) + 0.05;
            if (dx * dx + dy * dy > rr * rr) continue;

            auto raw = collideBodies(i, A, j, B);
            if (!raw.empty()) {
                std::pair<int, int> key{i, j};
                auto it = manifolds_.find(key);
                AVBDManifold m = (it != manifolds_.end()) ? std::move(it->second) : AVBDManifold{i, j, {}};
                m.initialize(bodies, raw);
                nextManifolds[key] = std::move(m);
            }
        }
    }
    manifolds_ = std::move(nextManifolds);

    // 2. Warmstart constraints (gamma decay)
    for (auto& kv : manifolds_) {
        for (auto& c : kv.second.contacts) {
            for (int r = 0; r < 2; ++r) {
                if (!post_) c.lam[r] *= alpha_ * gamma_;
                c.pen[r] = clampVal(c.pen[r] * gamma_, kPenMin, kPenMax);
            }
        }
    }
    for (auto& j : joints) {
        if (j.broken) continue;
        if (!j.avbdInit) {
            j.penalty[0] = j.penalty[1] = kPenMin;
            j.al[0] = j.al[1] = 0.0;
            j.avbdInit = true;
        }
        for (int r = 0; r < 2; ++r) {
            if (!post_) j.al[r] *= alpha_ * gamma_;
            j.penalty[r] = clampVal(j.penalty[r] * gamma_, kPenMin, kPenMax);
        }
        Vec2 pA, pB, rAw, rBw;
        j.anchors(bodies, pA, pB, rAw, rBw);
        j.C0[0] = pA.x - pB.x;
        j.C0[1] = pA.y - pB.y;
    }

    // 3. Warmstart bodies (adaptive acceleration warm-start)
    std::vector<double> inertX(n), inertY(n), inertTh(n);
    for (int i = 0; i < n; ++i) {
        auto& b = bodies[i];
        b.w = clampVal(b.w, -50.0, 50.0);
        inertX[i] = b.x + b.vx * dt + (b.isStatic ? 0.0 : gravity_.x * dt * dt);
        inertY[i] = b.y + b.vy * dt + (b.isStatic ? 0.0 : gravity_.y * dt * dt);
        inertTh[i] = b.th + b.w * dt;

        const double gMag = gravity_.len();
        double aw = 0.0;
        if (gMag > 1e-9) {
            const Vec2 accelVec{(b.vx - b.pvx) / dt, (b.vy - b.pvy) / dt};
            aw = clampVal(accelVec.dot(gravity_) / (gMag * gMag), 0.0, 1.0);
            if (!std::isfinite(aw)) aw = 0.0;
        }

        b.iniX = b.x;
        b.iniY = b.y;
        b.iniTh = b.th;
        if (!b.isStatic) {
            b.x += b.vx * dt + gravity_.x * aw * dt * dt;
            b.y += b.vy * dt + gravity_.y * aw * dt * dt;
            b.th += b.w * dt;
        }
    }

    // 4. Primal-Dual iterations
    const int totalIters = iters_ + (post_ ? 1 : 0);
    const double invDt2 = 1.0 / (dt * dt);

    for (int it = 0; it < totalIters; ++it) {
        double curAlpha = post_ ? ((it < iters_) ? 1.0 : 0.0) : alpha_;

        // Primal block descent per body
        for (int bi = 0; bi < n; ++bi) {
            auto& b = bodies[bi];
            if (b.isStatic) continue;

            double lhs[3][3] = {
                {b.m * invDt2, 0.0, 0.0},
                {0.0, b.m * invDt2, 0.0},
                {0.0, 0.0, b.I * invDt2}
            };
            double rhs[3] = {
                b.m * invDt2 * (b.x - inertX[bi]),
                b.m * invDt2 * (b.y - inertY[bi]),
                b.I * invDt2 * (b.th - inertTh[bi])
            };

            auto accumRow = [&](const double J[3], double H, double f, double pen) {
                for (int r1 = 0; r1 < 3; ++r1) {
                    rhs[r1] += J[r1] * f;
                    for (int c1 = 0; c1 < 3; ++c1) {
                        lhs[r1][c1] += J[r1] * J[c1] * pen;
                    }
                }
                lhs[2][2] += H;
            };

            for (const auto& kv : manifolds_) {
                const auto& m = kv.second;
                if (m.idxA != bi && m.idxB != bi) continue;
                bool isA = (m.idxA == bi);
                for (const auto& c : m.contacts) {
                    auto C = manifoldC(bodies, m, c, curAlpha);
                    double fn = std::min(0.0, c.pen[0] * C.first + c.lam[0]);
                    double fb = std::abs(c.lam[0]) * kFriction;
                    double ft = clampVal(c.pen[1] * C.second + c.lam[1], -fb, fb);
                    accumRow(isA ? c.JAn : c.JBn, 0.0, fn, c.pen[0]);
                    accumRow(isA ? c.JAt : c.JBt, 0.0, ft, c.pen[1]);
                }
            }

            for (const auto& j : joints) {
                if (j.broken) continue;
                if (j.bodyA != bi && j.bodyB != bi) continue;
                bool isA = (j.bodyA == bi);
                Vec2 pA, pB, rAw, rBw;
                j.anchors(bodies, pA, pB, rAw, rBw);
                auto C = jointC(bodies, j, curAlpha);
                double Js[2][3];
                double Hs[2];
                if (isA) {
                    Js[0][0] = 1.0; Js[0][1] = 0.0; Js[0][2] = -rAw.y;
                    Js[1][0] = 0.0; Js[1][1] = 1.0; Js[1][2] =  rAw.x;
                    Hs[0] = std::abs(rAw.x);
                    Hs[1] = std::abs(rAw.y);
                } else {
                    Js[0][0] = -1.0; Js[0][1] =  0.0; Js[0][2] =  rBw.y;
                    Js[1][0] =  0.0; Js[1][1] = -1.0; Js[1][2] = -rBw.x;
                    Hs[0] = std::abs(rBw.x);
                    Hs[1] = std::abs(rBw.y);
                }
                double cVals[2] = {C.first, C.second};
                for (int r = 0; r < 2; ++r) {
                    double f = j.penalty[r] * cVals[r] + j.al[r];
                    accumRow(Js[r], Hs[r] * std::abs(f), f, j.penalty[r]);
                }
            }

            double d[3] = {0, 0, 0};
            solve3x3(lhs, rhs, d);
            b.x -= d[0];
            b.y -= d[1];
            b.th -= d[2];
        }

        // Dual update (Lagrange multipliers + augmented penalty beta)
        if (it < iters_) {
            for (auto& kv : manifolds_) {
                auto& m = kv.second;
                for (auto& c : m.contacts) {
                    auto C = manifoldC(bodies, m, c, curAlpha);
                    double fn = std::min(0.0, c.pen[0] * C.first + c.lam[0]);
                    c.lam[0] = fn;
                    double fb = std::abs(fn) * kFriction;
                    double ft = clampVal(c.pen[1] * C.second + c.lam[1], -fb, fb);
                    c.lam[1] = ft;
                    if (fn < 0.0) {
                        c.pen[0] = std::min(c.pen[0] + beta_ * std::abs(C.first), kPenMax);
                    }
                    if (ft > -fb && ft < fb) {
                        c.pen[1] = std::min(c.pen[1] + beta_ * std::abs(C.second), kPenMax);
                    }
                }
            }
            for (auto& j : joints) {
                if (j.broken) continue;
                auto C = jointC(bodies, j, curAlpha);
                double cVals[2] = {C.first, C.second};
                for (int r = 0; r < 2; ++r) {
                    j.al[r] = j.penalty[r] * cVals[r] + j.al[r];
                    j.penalty[r] = std::min(j.penalty[r] + beta_ * std::abs(cVals[r]), kPenMax);
                }
            }
        }

        if (it == iters_ - 1) {
            for (auto& b : bodies) {
                b.pvx = b.vx;
        b.pvy = b.vy;
                if (!b.isStatic) {
                    b.vx = (b.x - b.iniX) / dt;
                    b.vy = (b.y - b.iniY) / dt;
                    b.w  = (b.th - b.iniTh) / dt;
                }
            }
        }
    }
}

// ============================================================================
// Benchmark Scenes & Runners
// ============================================================================
std::vector<RigidBody2D> makeStackScene(bool heavyTop) {
    std::vector<RigidBody2D> bs;
    bs.push_back(RigidBody2D::makeBox(100.0, 1.0, 0.0, 0.0, 0.0, 0.0));
    for (int i = 0; i < 10; ++i) {
        bs.push_back(RigidBody2D::makeBox(1.0, 1.0, 1.0, 0.0, 1.0 + static_cast<double>(i), 0.0));
    }
    if (heavyTop) {
        bs.push_back(RigidBody2D::makeBox(1.0, 1.0, 100.0, 0.0, 11.0, 0.0));
    }
    return bs;
}

void makeChainScene(double tipMassRatio, int nLinks,
                    std::vector<RigidBody2D>& bodies,
                    std::vector<RevoluteJoint2D>& joints,
                    std::vector<std::pair<int, int>>& ignorePairs) {
    bodies.clear();
    joints.clear();
    ignorePairs.clear();
    for (int i = 0; i < nLinks; ++i) {
        double density = (i == 0) ? 0.0 : 1.0;
        bodies.push_back(RigidBody2D::makeBox(1.0, 0.5, density, static_cast<double>(i), 10.0, 0.0));
        if (i > 0) {
            RevoluteJoint2D j;
            j.bodyA = i - 1;
            j.bodyB = i;
            j.rA = {0.5, 0.0};
            j.rB = {-0.5, 0.0};
            joints.push_back(j);
            ignorePairs.push_back({i - 1, i});
        }
    }
    if (tipMassRatio != 1.0 && !bodies.empty()) {
        auto& tip = bodies.back();
        tip.m *= tipMassRatio;
        tip.I *= tipMassRatio;
        tip.im = 1.0 / tip.m;
        tip.iI = 1.0 / tip.I;
    }
}

StackBenchResult runStackBench(ISolver& solver, bool heavyTop, int frames, double dt) {
    auto bodies = makeStackScene(heavyTop);
    std::vector<RevoluteJoint2D> joints;
    std::vector<std::pair<int, int>> ignorePairs;

    const double idealTop = bodies.back().y;
    StackBenchResult res;
    res.solverName = solver.name();

    double jitterSqSum = 0.0;
    int jitterCount = 0;
    double lastPen = 0.0;
    double lastMaxDx = 0.0;
    double lastMaxTilt = 0.0;

    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < frames; ++f) {
        solver.step(bodies, joints, ignorePairs, dt);

        double pen = maxPenetration(bodies, ignorePairs);
        if (pen > res.maxPen) res.maxPen = pen;
        lastPen = pen;

        double maxSpeed = 0.0;
        double maxDx = 0.0;
        double maxTilt = 0.0;
        for (size_t i = 1; i < bodies.size(); ++i) {
            const auto& b = bodies[i];
            maxSpeed = std::max(maxSpeed, std::hypot(b.vx, b.vy));
            maxDx = std::max(maxDx, std::abs(b.x));
            double deg = std::abs(std::atan2(std::sin(b.th), std::cos(b.th)) * 180.0 / kPi);
            maxTilt = std::max(maxTilt, deg);
        }
        if (f >= frames - 60) {
            jitterSqSum += maxSpeed * maxSpeed;
            ++jitterCount;
        }
        lastMaxDx = maxDx;
        lastMaxTilt = maxTilt;
    }
    auto t1 = std::chrono::steady_clock::now();
    double totalUs = std::chrono::duration<double, std::micro>(t1 - t0).count();

    res.finalPen = lastPen;
    res.jitterRms = (jitterCount > 0) ? std::sqrt(jitterSqSum / jitterCount) : 0.0;
    res.topDrop = idealTop - bodies.back().y;
    res.finalMaxDx = lastMaxDx;
    res.finalMaxTiltDeg = lastMaxTilt;
    res.collapsed = (lastMaxTilt > 20.0) || (lastMaxDx > 0.5) || (bodies.back().y < idealTop - 1.0);
    res.avgFrameMicros = totalUs / static_cast<double>(frames);
    return res;
}

ChainBenchResult runChainBench(ISolver& solver, double tipMassRatio, int frames, double dt) {
    std::vector<RigidBody2D> bodies;
    std::vector<RevoluteJoint2D> joints;
    std::vector<std::pair<int, int>> ignorePairs;
    makeChainScene(tipMassRatio, 20, bodies, joints, ignorePairs);

    const double E0 = totalMechanicalEnergy(bodies);
    ChainBenchResult res;
    res.solverName = solver.name();
    res.energyMax = -std::numeric_limits<double>::infinity();
    res.energyMin = std::numeric_limits<double>::infinity();

    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < frames; ++f) {
        solver.step(bodies, joints, ignorePairs, dt);
        double stretch = 0.0;
        for (const auto& j : joints) {
            stretch = std::max(stretch, j.error(bodies).len());
        }
        double eRatio = totalMechanicalEnergy(bodies) / E0;
        res.maxStretch = std::max(res.maxStretch, stretch);
        res.finalStretch = stretch;
        res.energyFinal = eRatio;
        res.energyMax = std::max(res.energyMax, eRatio);
        res.energyMin = std::min(res.energyMin, eRatio);
    }
    auto t1 = std::chrono::steady_clock::now();
    res.avgFrameMicros = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(frames);
    return res;
}

} // namespace mphys
