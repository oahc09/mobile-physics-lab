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

} // namespace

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
    count_ = 0;
    overflow_ = 0;
}

void PhysicsEventBuffer::reset() {
    count_ = 0;
    overflow_ = 0;
    totalEmitted_ = 0;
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
    events_[count_++] = e;
    return true;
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
        if (was && !now) {
            PhysicsEvent e{};
            e.time = time_;
            e.type = PhysicsEventType::BodyWake;
            e.intensity = std::hypot(b.vx, b.vy);
            e.x = b.x;
            e.y = b.y;
            e.bodyA = static_cast<int32_t>(i);
            push(e);
        } else if (!wakesOnly && !was && now) {
            PhysicsEvent e{};
            e.time = time_;
            e.type = PhysicsEventType::BodySleep;
            e.intensity = std::hypot(b.vx, b.vy);
            e.x = b.x;
            e.y = b.y;
            e.bodyA = static_cast<int32_t>(i);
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
            bestApproach = std::max(bestApproach, approachSpeed(A, B, ck));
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
