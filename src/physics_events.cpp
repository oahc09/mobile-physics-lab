#include "mphys/physics_events.hpp"

#include <algorithm>
#include <cmath>

namespace mphys {

namespace {

bool bodyAsleep(const RigidBody2D& b) {
    return !b.isStatic && b.sleeping;
}

// A pair that vanished from the contact list is still considered touching while
// neither body can move (both sleeping, or one sleeping and the other static):
// the sleeping broadphase skips such pairs entirely.
bool pairDormant(const std::vector<RigidBody2D>& bodies, int a, int b) {
    if (a < 0 || b < 0 || a >= static_cast<int>(bodies.size()) || b >= static_cast<int>(bodies.size())) return false;
    const auto& A = bodies[static_cast<size_t>(a)];
    const auto& B = bodies[static_cast<size_t>(b)];
    const bool aStill = A.isStatic || A.sleeping;
    const bool bStill = B.isStatic || B.sleeping;
    return aStill && bStill;
}

Vec2 contactPointWorld(const RigidBody2D& A, const RigidBody2D& B, const Contact2D& c) {
    const Vec2 rA = rotate2D(A.th, c.rA);
    const Vec2 rB = rotate2D(B.th, c.rB);
    const Vec2 pA{A.x + rA.x, A.y + rA.y};
    const Vec2 pB{B.x + rB.x, B.y + rB.y};
    return {(pA.x + pB.x) * 0.5, (pA.y + pB.y) * 0.5};
}

double approachSpeed(const RigidBody2D& A, const RigidBody2D& B, const Contact2D& c) {
    const Vec2 rA = rotate2D(A.th, c.rA);
    const Vec2 rB = rotate2D(B.th, c.rB);
    const Vec2 vA{A.vx - A.w * rA.y, A.vy + A.w * rA.x};
    const Vec2 vB{B.vx - B.w * rB.y, B.vy + B.w * rB.x};
    const double vn = (vA.x - vB.x) * c.n.x + (vA.y - vB.y) * c.n.y;
    return std::max(0.0, -vn);
}

constexpr double kQuantize = 1024.0; // 1/1024 m grid for seed quantization

uint64_t quantize(double v) {
    if (!std::isfinite(v)) return 0;
    const double q = std::floor(v * kQuantize + 0.5);
    const double lim = 9.0e18;
    if (q >= lim) return static_cast<uint64_t>(lim);
    if (q <= -lim) return static_cast<uint64_t>(-lim);
    return static_cast<uint64_t>(static_cast<int64_t>(q));
}

// Uniform double in [0, 1) from the top 53 bits.
double unitFrom(uint64_t h) {
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

void orthonormalBasis(const double n[3], double t[3], double b[3]) {
    double nx = n[0], ny = n[1], nz = n[2];
    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-12) {
        nx /= len; ny /= len; nz /= len;
    } else {
        nx = 0.0; ny = 0.0; nz = 1.0;
    }
    // Pick the axis least aligned with n.
    double ax = 0.0, ay = 0.0, az = 0.0;
    if (std::abs(nx) <= std::abs(ny) && std::abs(nx) <= std::abs(nz)) ax = 1.0;
    else if (std::abs(ny) <= std::abs(nz)) ay = 1.0;
    else az = 1.0;
    t[0] = ay * nz - az * ny;
    t[1] = az * nx - ax * nz;
    t[2] = ax * ny - ay * nx;
    const double tl = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (tl > 1e-12) { t[0] /= tl; t[1] /= tl; t[2] /= tl; }
    b[0] = ny * t[2] - nz * t[1];
    b[1] = nz * t[0] - nx * t[2];
    b[2] = nx * t[1] - ny * t[0];
}

} // namespace

uint64_t physicsEventMix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t physicsEventSeed(uint64_t stepId, uint64_t incidentA, uint64_t incidentB,
                          PhysicsEventType type, double x, double y, double z) {
    uint64_t h = physicsEventMix64(stepId ^ 0x243f6a8885a308d3ULL);
    h = physicsEventMix64(h ^ incidentA);
    h = physicsEventMix64(h ^ (incidentB + 0x13198a2e03707344ULL));
    h = physicsEventMix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(type)) << 32) ^ 0xa4093822299f31d0ULL);
    h = physicsEventMix64(h ^ quantize(x));
    h = physicsEventMix64(h ^ (quantize(y) * 0x9e3779b97f4a7c15ULL));
    h = physicsEventMix64(h ^ (quantize(z) * 0xbf58476d1ce4e5b9ULL));
    return h;
}

uint32_t generateSecondaryEmission(const PhysicsEvent& e, uint32_t firstSite,
                                   PhysicsRimSite* out, uint32_t count) {
    if (!out || count == 0) return 0;
    double t[3], b[3];
    orthonormalBasis(e.normal, t, b);
    double nx = e.normal[0], ny = e.normal[1], nz = e.normal[2];
    const double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nl > 1e-12) { nx /= nl; ny /= nl; nz /= nl; } else { nx = 0.0; ny = 0.0; nz = 1.0; }

    const double radius = e.rimRadius > 0.0 ? e.rimRadius : 0.0;
    const double baseSpeed = std::abs(e.closingSpeed);
    const bool fracture = e.type == PhysicsEventType::FractureCrack || e.type == PhysicsEventType::FractureShatter ||
                          e.type == PhysicsEventType::JointBreak;
    // Sites are spread evenly by index with a hashed jitter, so the rim is covered
    // without clumping. The angular span uses a fixed reference count so that a
    // site index always maps to the same nominal angle.
    const uint32_t span = std::max<uint32_t>(1, e.rimCount > 0 ? e.rimCount : kPhysicsEventRimCapacity);
    constexpr double kTwoPi = 6.283185307179586;
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t site = firstSite + k;
        const uint64_t h0 = physicsEventMix64(e.seed ^ (static_cast<uint64_t>(site) * 0x9e3779b97f4a7c15ULL + 1ULL));
        const uint64_t h1 = physicsEventMix64(h0);
        const uint64_t h2 = physicsEventMix64(h1);
        const uint64_t h3 = physicsEventMix64(h2);
        const double u0 = unitFrom(h0);
        const double u1 = unitFrom(h1);
        const double u2 = unitFrom(h2);
        const double u3 = unitFrom(h3);
        const double angle = kTwoPi * (static_cast<double>(site % span) + 0.6 * (u0 - 0.5)) / static_cast<double>(span);
        const double r = radius * (0.7 + 0.3 * u1);
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        PhysicsRimSite& o = out[k];
        for (int d = 0; d < 3; ++d) {
            o.position[d] = e.position[d] + r * (c * t[d] + s * b[d]);
        }
        // Outward scatter: radial in the patch plane, plus a normal (or seam) lift.
        const double radialSpeed = baseSpeed * (0.25 + 0.35 * u2);
        const double lift = baseSpeed * (fracture ? (0.15 + 0.3 * u3) : (0.35 + 0.4 * u3));
        const double side = (u3 - 0.5) * 0.3 * baseSpeed;
        for (int d = 0; d < 3; ++d) {
            const double radial = c * t[d] + s * b[d];
            const double tang = -s * t[d] + c * b[d];
            o.velocity[d] = radial * radialSpeed + tang * side + (d == 0 ? nx : d == 1 ? ny : nz) * lift;
        }
    }
    return count;
}

void generateRimSites(PhysicsEvent& e, uint32_t count) {
    e.seed = physicsEventSeed(e.stepId, e.incident_a, e.incident_b, e.type,
                              e.position[0], e.position[1], e.position[2]);
    e.rimCount = std::min(count, kPhysicsEventRimCapacity);
    for (auto& r : e.rim) r = PhysicsRimSite{};
    if (e.rimCount > 0) generateSecondaryEmission(e, 0, e.rim, e.rimCount);
}

uint64_t persistentBodyId2D(const std::vector<RigidBody2D>& bodies, int index) {
    if (index < 0) return kNoIncidentBody;
    if (index < static_cast<int>(bodies.size())) {
        const int64_t id = bodies[static_cast<size_t>(index)].persistentId;
        if (id >= 0) return static_cast<uint64_t>(id);
    }
    return static_cast<uint64_t>(index);
}

PhysicsEventBuffer::PhysicsEventBuffer(size_t eventCapacity, size_t maxBodies, size_t maxContactPairs) {
    reserve(eventCapacity, maxBodies, maxContactPairs);
}

void PhysicsEventBuffer::reserve(size_t eventCapacity, size_t maxBodies, size_t maxContactPairs) {
    events_.assign(std::max<size_t>(1, eventCapacity), PhysicsEvent{});
    sleepSnapshot_.assign(maxBodies, 0);
    // Pair table: keep some slack so linear probing stays short.
    size_t cap = 8;
    while (cap < std::max<size_t>(1, maxContactPairs) * 2) cap <<= 1;
    pairs_.assign(cap, PairState{});
    reset();
}

void PhysicsEventBuffer::clear() {
    head_ = 0;
    count_ = 0;
    overflow_ = 0;
}

void PhysicsEventBuffer::discard(size_t n) {
    n = std::min(n, count_);
    if (n == 0) return;
    head_ = (head_ + n) % events_.size();
    count_ -= n;
    if (count_ == 0) head_ = 0;
}

void PhysicsEventBuffer::reset() {
    head_ = 0;
    count_ = 0;
    overflow_ = 0;
    totalEmitted_ = 0;
    stepId_ = 0;
    time_ = 0.0;
    for (auto& p : pairs_) p = PairState{};
    pairCount_ = 0;
    std::fill(sleepSnapshot_.begin(), sleepSnapshot_.end(), uint8_t{0});
    hasSnapshot_ = false;
}

bool PhysicsEventBuffer::push(const PhysicsEvent& e) {
    ++totalEmitted_;
    if (count_ >= events_.size()) {
        ++overflow_;
        return false;
    }
    events_[(head_ + count_) % events_.size()] = e;
    ++count_;
    return true;
}

void PhysicsEventBuffer::fillBodyEvent(PhysicsEvent& e, const std::vector<RigidBody2D>& bodies) {
    e.stepId = stepId_;
    e.incident_a = persistentBodyId2D(bodies, e.bodyA);
    e.incident_b = e.bodyB >= 0 ? persistentBodyId2D(bodies, e.bodyB) : kNoIncidentBody;
    e.position[0] = e.x;
    e.position[1] = e.y;
    e.position[2] = 0.0;
}

bool PhysicsEventBuffer::emitFracture(uint64_t incidentA, uint64_t incidentB, int level,
                                     const double position[3], const double normal[3],
                                     double impulse, double closingSpeed, double dissipatedWork, double rimRadius) {
    PhysicsEvent e{};
    e.time = time_;
    e.type = level == 0 ? PhysicsEventType::FractureCrack : PhysicsEventType::FractureShatter;
    e.intensity = impulse;
    e.x = position[0];
    e.y = position[1];
    e.bodyA = incidentA <= 0x7fffffffULL ? static_cast<int32_t>(incidentA) : -1;
    e.bodyB = incidentB <= 0x7fffffffULL ? static_cast<int32_t>(incidentB) : -1;
    e.stepId = stepId_;
    e.incident_a = incidentA;
    e.incident_b = incidentB;
    for (int d = 0; d < 3; ++d) {
        e.position[d] = position[d];
        e.normal[d] = normal[d];
    }
    e.closingSpeed = closingSpeed;
    e.impulse = impulse;
    e.dissipatedWork = dissipatedWork;
    e.rimRadius = rimRadius;
    generateRimSites(e, cfg_.rimSamples);
    return push(e);
}

PhysicsEventBuffer::PairState* PhysicsEventBuffer::findPair(int32_t a, int32_t b) {
    for (auto& p : pairs_) {
        if (p.used && p.a == a && p.b == b) return &p;
    }
    return nullptr;
}

PhysicsEventBuffer::PairState* PhysicsEventBuffer::insertPair(int32_t a, int32_t b) {
    PairState* freeSlot = nullptr;
    PairState* oldestInactive = nullptr;
    for (auto& p : pairs_) {
        if (!p.used) {
            if (!freeSlot) freeSlot = &p;
            continue;
        }
        if (!p.active && (!oldestInactive || p.lastSeen < oldestInactive->lastSeen)) oldestInactive = &p;
    }
    PairState* slot = freeSlot ? freeSlot : oldestInactive;
    if (!slot) return nullptr; // table full of active pairs: cannot track, so do not emit
    if (!slot->used) ++pairCount_;
    *slot = PairState{};
    slot->a = a;
    slot->b = b;
    slot->used = 1;
    return slot;
}

void PhysicsEventBuffer::beginStep(const std::vector<RigidBody2D>& bodies, double dt) {
    time_ += dt;
    ++stepId_;
    if (!hasSnapshot_) {
        snapshotSleep(bodies);
        return;
    }
    diffSleep(bodies, true);
}

void PhysicsEventBuffer::snapshotSleep(const std::vector<RigidBody2D>& bodies) {
    const size_t n = std::min(bodies.size(), sleepSnapshot_.size());
    for (size_t i = 0; i < n; ++i) sleepSnapshot_[i] = bodyAsleep(bodies[i]) ? 1 : 0;
    hasSnapshot_ = true;
}

void PhysicsEventBuffer::diffSleep(const std::vector<RigidBody2D>& bodies, bool wakesOnly) {
    const size_t n = std::min(bodies.size(), sleepSnapshot_.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& b = bodies[i];
        if (b.isStatic) {
            sleepSnapshot_[i] = 0;
            continue;
        }
        const bool was = sleepSnapshot_[i] != 0;
        const bool now = b.sleeping;
        if ((was && !now) || (!wakesOnly && !was && now)) {
            PhysicsEvent e{};
            e.time = time_;
            e.type = (was && !now) ? PhysicsEventType::BodyWake : PhysicsEventType::BodySleep;
            e.intensity = std::hypot(b.vx, b.vy);
            e.x = b.x;
            e.y = b.y;
            e.bodyA = static_cast<int32_t>(i);
            fillBodyEvent(e, bodies);
            e.seed = physicsEventSeed(e.stepId, e.incident_a, e.incident_b, e.type,
                                      e.position[0], e.position[1], e.position[2]);
            push(e);
        }
        sleepSnapshot_[i] = now ? 1 : 0;
    }
}

void PhysicsEventBuffer::endStep(const std::vector<RigidBody2D>& bodies) {
    if (!hasSnapshot_) {
        snapshotSleep(bodies);
        return;
    }
    diffSleep(bodies, false);
}

void PhysicsEventBuffer::observeContacts(const std::vector<RigidBody2D>& bodies,
                                         const std::vector<Contact2D>& contacts) {
    const double now = time_;

    // 1. Mark pairs seen this step, emitting ContactBegin for newly touching pairs.
    for (size_t ci = 0; ci < contacts.size(); ++ci) {
        const Contact2D& c = contacts[ci];
        int32_t a = c.idxA;
        int32_t b = c.idxB;
        if (a > b) std::swap(a, b);

        // Skip other manifold points of a pair already processed this step.
        bool processed = false;
        for (size_t k = 0; k < ci; ++k) {
            int32_t pa = contacts[k].idxA;
            int32_t pb = contacts[k].idxB;
            if (pa > pb) std::swap(pa, pb);
            if (pa == a && pb == b) { processed = true; break; }
        }
        if (processed) continue;

        // Aggregate the pair: strongest approach speed and average contact point.
        double bestApproach = 0.0;
        double sx = 0.0, sy = 0.0;
        int pts = 0;
        const Contact2D* strongest = nullptr;
        for (size_t k = ci; k < contacts.size(); ++k) {
            const Contact2D& ck = contacts[k];
            int32_t pa = ck.idxA;
            int32_t pb = ck.idxB;
            if (pa > pb) std::swap(pa, pb);
            if (pa != a || pb != b) continue;
            if (ck.idxA < 0 || ck.idxB < 0 ||
                ck.idxA >= static_cast<int>(bodies.size()) || ck.idxB >= static_cast<int>(bodies.size())) continue;
            const auto& A = bodies[static_cast<size_t>(ck.idxA)];
            const auto& B = bodies[static_cast<size_t>(ck.idxB)];
            const double ap = approachSpeed(A, B, ck);
            if (!strongest || ap > bestApproach) strongest = &ck;
            bestApproach = std::max(bestApproach, ap);
            const Vec2 p = contactPointWorld(A, B, ck);
            sx += p.x;
            sy += p.y;
            ++pts;
        }

        PairState* ps = findPair(a, b);
        const bool wasActive = ps && ps->active;
        if (!ps) ps = insertPair(a, b);
        if (!ps) continue;
        ps->lastSeen = now;

        if (!wasActive) {
            const bool cooled = (now - ps->lastEmit) >= cfg_.contactCooldown - 1e-12;
            if (cooled && bestApproach >= cfg_.minContactIntensity) {
                PhysicsEvent e{};
                e.time = now;
                e.type = PhysicsEventType::ContactBegin;
                e.intensity = bestApproach;
                if (pts > 0) {
                    e.x = sx / pts;
                    e.y = sy / pts;
                }
                e.bodyA = a;
                e.bodyB = b;
                fillBodyEvent(e, bodies);
                e.closingSpeed = bestApproach;
                if (strongest) {
                    // Contact2D::n points from the contact's idxB to its idxA. The event
                    // stores the pair sorted (bodyA < bodyB) and documents the normal as
                    // pointing from bodyB to bodyA, so flip it when the contact order differs.
                    const double nsign = (strongest->idxA == a) ? 1.0 : -1.0;
                    e.normal[0] = nsign * strongest->n.x;
                    e.normal[1] = nsign * strongest->n.y;
                    e.normal[2] = 0.0;
                    // Patch radius: half the manifold extent along the tangent, or a
                    // fraction of the smaller body's bounding radius for a single point.
                    const double tx = -strongest->n.y, ty = strongest->n.x;
                    double lo = 1e300, hi = -1e300;
                    for (size_t k = ci; k < contacts.size(); ++k) {
                        const Contact2D& ck = contacts[k];
                        int32_t pa = ck.idxA;
                        int32_t pb = ck.idxB;
                        if (pa > pb) std::swap(pa, pb);
                        if (pa != a || pb != b) continue;
                        if (ck.idxA < 0 || ck.idxB < 0 ||
                            ck.idxA >= static_cast<int>(bodies.size()) || ck.idxB >= static_cast<int>(bodies.size())) continue;
                        const Vec2 p = contactPointWorld(bodies[static_cast<size_t>(ck.idxA)],
                                                         bodies[static_cast<size_t>(ck.idxB)], ck);
                        const double proj = (p.x - e.x) * tx + (p.y - e.y) * ty;
                        lo = std::min(lo, proj);
                        hi = std::max(hi, proj);
                    }
                    double radius = pts > 1 ? 0.5 * (hi - lo) : 0.0;
                    if (!(radius > 1e-6)) {
                        const double ra = bodies[static_cast<size_t>(a)].boundingRadius();
                        const double rb = bodies[static_cast<size_t>(b)].boundingRadius();
                        radius = 0.25 * std::min(ra, rb);
                    }
                    e.rimRadius = radius;
                }
                generateRimSites(e, cfg_.rimSamples);
                push(e);
                ps->lastEmit = now;
            }
            // Suppressed begins still mark the pair active so a resting contact
            // does not retry every step; it can only re-trigger after separating.
        }
        ps->active = 1;
    }

    // 2. Pairs not seen this step: keep them active through short gaps and while dormant.
    for (auto& p : pairs_) {
        if (!p.used || !p.active) continue;
        if (p.lastSeen == now) continue;
        if (pairDormant(bodies, p.a, p.b)) {
            p.lastSeen = now;
            continue;
        }
        if (now - p.lastSeen > cfg_.separationGrace + 1e-12) {
            p.active = 0;
        }
    }
}

void PhysicsEventBuffer::finalizeContacts(const std::vector<RigidBody2D>& bodies,
                                          const std::vector<Contact2D>& contacts) {
    for (size_t i = 0; i < count_; ++i) {
        PhysicsEvent& e = mutableAt(i);
        if (e.type != PhysicsEventType::ContactBegin || e.stepId != stepId_) continue;
        double pn = 0.0, pt = 0.0;
        for (const auto& c : contacts) {
            int32_t pa = c.idxA;
            int32_t pb = c.idxB;
            if (pa > pb) std::swap(pa, pb);
            if (pa != e.bodyA || pb != e.bodyB) continue;
            pn += std::max(0.0, c.Pn);
            // Tangent is defined by the contact normal; flip when the stored order differs.
            pt += (c.idxA == pa) ? c.Pt : -c.Pt;
        }
        // TGS stores per-substep impulses in Pn/Pt (each substep warm-starts and
        // re-accumulates), so the normal impulse of the impact is estimated from the
        // pre-solve closing speed: J = m_eff * (1 + restitution) * v_close, with the
        // translational effective mass. The friction/normal ratio is taken from the
        // solver accumulators, which share the same scale.
        double pnEst = pn;
        if (e.bodyA >= 0 && e.bodyB >= 0 && e.bodyA < static_cast<int>(bodies.size()) &&
            e.bodyB < static_cast<int>(bodies.size())) {
            const auto& A = bodies[static_cast<size_t>(e.bodyA)];
            const auto& B = bodies[static_cast<size_t>(e.bodyB)];
            const double imSum = (A.isStatic ? 0.0 : A.im) + (B.isStatic ? 0.0 : B.im);
            const double er = std::clamp(std::max(A.restitution, B.restitution), 0.0, 1.0);
            if (imSum > 0.0) pnEst = (1.0 + er) * e.closingSpeed / imSum;
        }
        e.impulse = pnEst;
        e.tangentImpulse = pn > 1e-12 ? pt * (pnEst / pn) : 0.0;
        double restitution = 0.0;
        if (e.bodyA >= 0 && e.bodyB >= 0 && e.bodyA < static_cast<int>(bodies.size()) &&
            e.bodyB < static_cast<int>(bodies.size())) {
            restitution = std::max(bodies[static_cast<size_t>(e.bodyA)].restitution,
                                   bodies[static_cast<size_t>(e.bodyB)].restitution);
        }
        restitution = std::clamp(restitution, 0.0, 1.0);
        // Loss = 1/2 * J * v_close * (1 - e): equals 1/2 m_eff v^2 (1 - e^2) for a
        // single-point normal impact with J = m_eff (1 + e) v.
        e.dissipatedWork = 0.5 * pn * e.closingSpeed * (1.0 - restitution);
    }
}

void PhysicsEventBuffer::emitJointBreak(const std::vector<RigidBody2D>& bodies,
                                        const RevoluteJoint2D& joint, int jointIndex, double breakForce) {
    PhysicsEvent e{};
    e.time = time_;
    e.type = PhysicsEventType::JointBreak;
    e.intensity = breakForce;
    const int n = static_cast<int>(bodies.size());
    if (joint.bodyB >= 0 && joint.bodyB < n && (joint.bodyA < 0 || joint.bodyA < n)) {
        Vec2 pA, pB, rAw, rBw;
        joint.anchors(bodies, pA, pB, rAw, rBw);
        e.x = 0.5 * (pA.x + pB.x);
        e.y = 0.5 * (pA.y + pB.y);
    }
    e.bodyA = joint.bodyA;
    e.bodyB = joint.bodyB;
    e.jointIndex = jointIndex;
    fillBodyEvent(e, bodies);
    e.impulse = breakForce;
    e.closingSpeed = -1.0; // bond rupture (physika convention: negative closing)
    if (joint.bodyB >= 0 && joint.bodyB < n) {
        e.rimRadius = 0.25 * bodies[static_cast<size_t>(joint.bodyB)].boundingRadius();
    }
    generateRimSites(e, cfg_.rimSamples);
    push(e);
}

size_t PhysicsEventBuffer::activeContactPairs() const {
    size_t n = 0;
    for (const auto& p : pairs_) {
        if (p.used && p.active) ++n;
    }
    return n;
}

} // namespace mphys
