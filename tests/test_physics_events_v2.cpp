#include "mphys/physics_events.hpp"
#include "mphys/fracture.hpp"
#include "mphys/solvers.hpp"
#include "mphys/test_framework.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
std::atomic<bool> g_trackAllocs{false};
std::atomic<size_t> g_allocCount{0};
} // namespace

#if !defined(__SANITIZE_ADDRESS__)
void* operator new(std::size_t sz) {
    if (g_trackAllocs.load(std::memory_order_relaxed)) {
        g_allocCount.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

using namespace mphys;

namespace {

constexpr double kDt = 1.0 / 60.0;

// Canonical byte serialization of every field (no padding), little-endian by memcpy
// on the host; only compared between runs on the same platform.
struct ByteStream {
    std::vector<unsigned char> bytes;
    template <class T> void put(const T& v) {
        const auto* p = reinterpret_cast<const unsigned char*>(&v);
        bytes.insert(bytes.end(), p, p + sizeof(T));
    }
};

void serializeEvent(ByteStream& s, const PhysicsEvent& e) {
    s.put(e.time);
    s.put(e.type);
    s.put(e.intensity);
    s.put(e.x);
    s.put(e.y);
    s.put(e.bodyA);
    s.put(e.bodyB);
    s.put(e.jointIndex);
    s.put(e.stepId);
    s.put(e.incident_a);
    s.put(e.incident_b);
    for (double v : e.normal) s.put(v);
    for (double v : e.position) s.put(v);
    s.put(e.closingSpeed);
    s.put(e.impulse);
    s.put(e.tangentImpulse);
    s.put(e.dissipatedWork);
    s.put(e.rimRadius);
    s.put(e.seed);
    s.put(e.rimCount);
    for (const auto& r : e.rim) {
        for (double v : r.position) s.put(v);
        for (double v : r.velocity) s.put(v);
    }
    // Secondary emission beyond the inline rim.
    PhysicsRimSite extra[16];
    const uint32_t n = generateSecondaryEmission(e, 0, extra, 16);
    s.put(n);
    for (uint32_t i = 0; i < n; ++i) {
        for (double v : extra[i].position) s.put(v);
        for (double v : extra[i].velocity) s.put(v);
    }
}

struct Scene {
    TGSSolver solver{4, 2};
    std::vector<RigidBody2D> bodies;
    std::vector<RevoluteJoint2D> joints;
    std::vector<std::pair<int, int>> ignore;
};

// Floor + falling boxes + a hanging breakable joint + a sideways kick.
void buildScene(Scene& sc, bool assignIds) {
    SleepConfig2D sleep;
    sleep.enabled = true;
    sleep.timeToSleep = 0.35;
    sc.solver.setSleepConfig(sleep);
    sc.solver.reserve(16, 128);
    sc.bodies.push_back(RigidBody2D::makeBox(20.0, 1.0, 0.0, 0.0, -0.5, 0.0));
    for (int i = 0; i < 5; ++i) {
        RigidBody2D b = RigidBody2D::makeBox(0.5, 0.5, 1.0, -0.4 + 0.2 * i, 1.0 + 0.7 * i, 0.05 * i);
        b.restitution = 0.1;
        b.friction = 0.5;
        sc.bodies.push_back(b);
    }
    RigidBody2D hang = RigidBody2D::makeBox(0.4, 0.4, 1.0, 3.0, 3.0, 0.0);
    sc.bodies.push_back(hang);
    sc.joints.resize(1);
    sc.joints[0].bodyA = -1;
    sc.joints[0].bodyB = 6;
    sc.joints[0].rA = {3.0, 3.2};
    sc.joints[0].rB = {0.0, 0.2};
    sc.joints[0].breakable = true;
    sc.joints[0].breakForce = 1.0;
    if (assignIds) {
        for (size_t i = 0; i < sc.bodies.size(); ++i) sc.bodies[i].persistentId = 1000 + static_cast<int64_t>(i) * 7;
    }
}

void runScene(ByteStream& out, std::vector<PhysicsEvent>* collected, bool assignIds) {
    Scene sc;
    PhysicsEventBuffer events(512, 32, 128);
    buildScene(sc, assignIds);
    sc.solver.setEventBuffer(&events);
    for (int i = 0; i < 480; ++i) {
        if (i == 300) {
            sc.solver.wakeAll(sc.bodies);
            sc.bodies[2].vy += 4.0;
        }
        sc.solver.step(sc.bodies, sc.joints, sc.ignore, kDt);
        for (size_t k = 0; k < events.size(); ++k) {
            serializeEvent(out, events[k]);
            if (collected) collected->push_back(events[k]);
        }
        events.clear();
    }
}

void runFracture(ByteStream& out, std::vector<PhysicsEvent>* collected) {
    NestedFractureConfig cfg;
    cfg.subBreakImpulse = 8.0;
    NestedFractureWorld world(cfg);
    PhysicsEventBuffer events(64, 8, 8);
    world.setEventBuffer(&events);
    world.launchProjectile({-3.0, 1.2, 0.0}, {14.0, 0.0, 0.3}, 0.28, 6.0);
    for (int i = 0; i < 240; ++i) {
        world.step(kDt);
        for (size_t k = 0; k < events.size(); ++k) {
            serializeEvent(out, events[k]);
            if (collected) collected->push_back(events[k]);
        }
        events.clear();
    }
}

} // namespace


void testContactNormalOrientation(TestSuite& t) {
    // Event pair is stored sorted (bodyA < bodyB). The stored normal must point
    // from bodyB to bodyA regardless of the manifold's idxA/idxB order.
    std::vector<RigidBody2D> bodies;
    bodies.push_back(RigidBody2D::makeCircle(0.5, 1.0, 0.0, 0.0));
    bodies.push_back(RigidBody2D::makeCircle(0.5, 1.0, 1.0, 0.0));
    bodies[0].vx = 1.0;
    bodies[1].vx = -1.0;

    auto emit = [&](int idxA, int idxB, Vec2 n) {
        PhysicsEventBuffer buf(16, 8, 16);
        buf.beginStep(bodies, kDt);
        Contact2D c;
        c.idxA = idxA;
        c.idxB = idxB;
        c.n = n;
        std::vector<Contact2D> contacts{c};
        buf.observeContacts(bodies, contacts);
        PhysicsEvent found{};
        bool have = false;
        for (size_t k = 0; k < buf.size(); ++k) {
            if (buf[k].type == PhysicsEventType::ContactBegin) { found = buf[k]; have = true; }
        }
        return std::pair<bool, PhysicsEvent>{have, found};
    };

    // idxA < idxB: contact normal already points from idxB (body 1) to idxA (body 0): (-1, 0).
    auto ordered = emit(0, 1, Vec2{-1.0, 0.0});
    // idxA > idxB: contact normal points from idxB (body 0) to idxA (body 1): (+1, 0).
    auto swapped = emit(1, 0, Vec2{1.0, 0.0});

    auto pointsBtoA = [](const std::pair<bool, PhysicsEvent>& r) {
        return r.first && r.second.bodyA == 0 && r.second.bodyB == 1 &&
               r.second.normal[0] < -0.99 && std::abs(r.second.normal[1]) < 1e-9;
    };
    t.check("ContactBegin normal points from bodyB to bodyA when idxA < idxB",
            pointsBtoA(ordered),
            "have=" + std::to_string(ordered.first) + " n=(" + fmtDouble(ordered.second.normal[0], 4) + "," +
                fmtDouble(ordered.second.normal[1], 4) + ")");
    t.check("ContactBegin normal points from bodyB to bodyA when idxA > idxB",
            pointsBtoA(swapped),
            "have=" + std::to_string(swapped.first) + " n=(" + fmtDouble(swapped.second.normal[0], 4) + "," +
                fmtDouble(swapped.second.normal[1], 4) + ")");
}

int main() {
    TestSuite t("physics_events_v2");
    testContactNormalOrientation(t);

    // 1. Layout: legacy fields keep their offsets; Collision aliases ContactBegin.
    {
        t.check("legacy field offsets unchanged",
                offsetof(PhysicsEvent, time) == 0 && offsetof(PhysicsEvent, type) == 8 &&
                    offsetof(PhysicsEvent, intensity) == 16 && offsetof(PhysicsEvent, bodyA) == 40,
                "bodyA offset=" + std::to_string(offsetof(PhysicsEvent, bodyA)));
        t.check("Collision aliases ContactBegin; crack/shatter are new values",
                PhysicsEventType::Collision == PhysicsEventType::ContactBegin &&
                    static_cast<int>(PhysicsEventType::FractureCrack) == 4 &&
                    static_cast<int>(PhysicsEventType::FractureShatter) == 5);
        t.check("PhysicsEvent stays trivially copyable", std::is_trivially_copyable<PhysicsEvent>::value);
    }

    // 2. Standardized contact fields.
    PhysicsEvent contact{};
    bool haveContact = false;
    PhysicsEvent brk{};
    bool haveBreak = false;
    {
        ByteStream s;
        std::vector<PhysicsEvent> evs;
        runScene(s, &evs, true);
        int kinds[6] = {0, 0, 0, 0, 0, 0};
        for (const auto& e : evs) {
            const int k = static_cast<int>(e.type);
            if (k >= 0 && k < 6) ++kinds[k];
            if (e.type == PhysicsEventType::ContactBegin && !haveContact && e.bodyB == 1) { contact = e; haveContact = true; }
            if (e.type == PhysicsEventType::JointBreak && !haveBreak) { brk = e; haveBreak = true; }
        }
        t.check("scene produced contact, break, sleep and wake events",
                kinds[0] > 0 && kinds[1] > 0 && kinds[2] > 0 && kinds[3] > 0,
                "begin=" + std::to_string(kinds[0]) + " break=" + std::to_string(kinds[1]) +
                    " sleep=" + std::to_string(kinds[2]) + " wake=" + std::to_string(kinds[3]));
        const double nl = std::sqrt(contact.normal[0] * contact.normal[0] + contact.normal[1] * contact.normal[1]);
        t.check("ContactBegin carries persistent incident ids",
                haveContact && contact.incident_a == 1000 && contact.incident_b == 1007 &&
                    contact.bodyA == 0 && contact.bodyB == 1,
                "incident_a=" + std::to_string(contact.incident_a) + " incident_b=" + std::to_string(contact.incident_b));
        t.check("ContactBegin carries unit normal, position, step id",
                haveContact && std::abs(nl - 1.0) < 1e-9 && std::abs(contact.normal[2]) < 1e-12 &&
                    contact.position[0] == contact.x && contact.position[1] == contact.y && contact.stepId > 0 &&
                    std::abs(contact.y) < 0.05,
                "normal=(" + fmtDouble(contact.normal[0], 4) + "," + fmtDouble(contact.normal[1], 4) + ") y=" +
                    fmtDouble(contact.y, 4) + " step=" + std::to_string(contact.stepId));
        t.check("ContactBegin closing speed equals legacy intensity and is positive",
                haveContact && contact.closingSpeed == contact.intensity && contact.closingSpeed > 0.5,
                "closing=" + fmtDouble(contact.closingSpeed, 4));
        t.check("ContactBegin normal impulse and dissipated work are positive after the solve",
                haveContact && contact.impulse > 0.0 && contact.dissipatedWork > 0.0,
                "impulse=" + fmtDouble(contact.impulse, 5) + " work=" + fmtDouble(contact.dissipatedWork, 5) +
                    " tangent=" + fmtDouble(contact.tangentImpulse, 5));
        bool rimFinite = haveContact && contact.rimCount == 6 && contact.rimRadius > 0.0 && contact.seed != 0;
        for (uint32_t i = 0; i < contact.rimCount; ++i) {
            for (int d = 0; d < 3; ++d) {
                if (!std::isfinite(contact.rim[i].position[d]) || !std::isfinite(contact.rim[i].velocity[d])) rimFinite = false;
            }
            const double dx = contact.rim[i].position[0] - contact.position[0];
            const double dy = contact.rim[i].position[1] - contact.position[1];
            if (std::sqrt(dx * dx + dy * dy) > contact.rimRadius + 1e-9) rimFinite = false;
        }
        t.check("ContactBegin stores inline rim sites within the patch radius", rimFinite,
                "rimCount=" + std::to_string(contact.rimCount) + " radius=" + fmtDouble(contact.rimRadius, 4));
        t.check("JointBreak carries persistent ids, impulse and rupture closing speed",
                haveBreak && brk.incident_a == kNoIncidentBody && brk.incident_b == 1000 + 6 * 7 &&
                    brk.impulse == brk.intensity && brk.closingSpeed < 0.0 && brk.rimCount == 6,
                "incident_b=" + std::to_string(brk.incident_b) + " impulse=" + fmtDouble(brk.impulse, 4));

        // Unassigned persistent ids fall back to the array index.
        ByteStream s2;
        std::vector<PhysicsEvent> evs2;
        runScene(s2, &evs2, false);
        bool fallback = false;
        for (const auto& e : evs2) {
            if (e.type == PhysicsEventType::ContactBegin && e.bodyB == 1) {
                fallback = e.incident_a == 0 && e.incident_b == 1;
                break;
            }
        }
        t.check("unassigned persistent ids fall back to body indices", fallback);
    }

    // 3. Persistent ids survive body reordering (indices change, ids do not).
    {
        auto firstContact = [](bool swap) {
            PhysicsEventBuffer events(64, 16, 64);
            TGSSolver solver(4, 2);
            solver.setEventBuffer(&events);
            std::vector<RigidBody2D> bodies;
            RigidBody2D floor = RigidBody2D::makeBox(20.0, 1.0, 0.0, 0.0, -0.5, 0.0);
            RigidBody2D box = RigidBody2D::makeBox(0.5, 0.5, 1.0, 0.0, 1.25, 0.0);
            floor.persistentId = 42;
            box.persistentId = 77;
            // Swapped layout: dynamic box first, static floor second.
            if (swap) { bodies.push_back(box); bodies.push_back(floor); }
            else { bodies.push_back(floor); bodies.push_back(box); }
            std::vector<RevoluteJoint2D> joints;
            std::vector<std::pair<int, int>> ignore;
            PhysicsEvent found{};
            bool have = false;
            for (int i = 0; i < 240 && !have; ++i) {
                solver.step(bodies, joints, ignore, kDt);
                for (size_t k = 0; k < events.size(); ++k) {
                    if (events[k].type == PhysicsEventType::ContactBegin) { found = events[k]; have = true; }
                }
                events.clear();
            }
            return found;
        };
        const PhysicsEvent a = firstContact(false);
        const PhysicsEvent b = firstContact(true);
        const uint64_t lo1 = std::min(a.incident_a, a.incident_b), hi1 = std::max(a.incident_a, a.incident_b);
        const uint64_t lo2 = std::min(b.incident_a, b.incident_b), hi2 = std::max(b.incident_a, b.incident_b);
        t.check("incident ids are stable when bodies are reordered",
                lo1 == 42 && hi1 == 77 && lo2 == 42 && hi2 == 77 && a.incident_a != b.incident_a,
                "order1=(" + std::to_string(a.bodyA) + "," + std::to_string(a.bodyB) + ") ids=(" +
                    std::to_string(a.incident_a) + "," + std::to_string(a.incident_b) + ") order2=(" +
                    std::to_string(b.bodyA) + "," + std::to_string(b.bodyB) + ") ids=(" +
                    std::to_string(b.incident_a) + "," + std::to_string(b.incident_b) + ")");
    }

    // 4. Fracture crack / shatter events.
    {
        ByteStream s;
        std::vector<PhysicsEvent> evs;
        runFracture(s, &evs);
        int cracks = 0, shatters = 0;
        bool fieldsOk = true;
        for (const auto& e : evs) {
            if (e.type == PhysicsEventType::FractureCrack) ++cracks;
            else if (e.type == PhysicsEventType::FractureShatter) ++shatters;
            else { fieldsOk = false; continue; }
            const double nl = std::sqrt(e.normal[0] * e.normal[0] + e.normal[1] * e.normal[1] + e.normal[2] * e.normal[2]);
            if (!(e.impulse > 0.0) || std::abs(nl - 1.0) > 1e-9 || e.rimCount != 6 || e.closingSpeed >= 0.0 ||
                e.incident_b != kFractureProjectileIncident || e.incident_a == kNoIncidentBody || e.seed == 0) {
                fieldsOk = false;
            }
            for (uint32_t i = 0; i < e.rimCount; ++i)
                for (int d = 0; d < 3; ++d)
                    if (!std::isfinite(e.rim[i].position[d]) || !std::isfinite(e.rim[i].velocity[d])) fieldsOk = false;
        }
        t.check("projectile impact emits FractureCrack and FractureShatter events", cracks >= 1 && shatters >= 1,
                "cracks=" + std::to_string(cracks) + " shatters=" + std::to_string(shatters));
        t.check("fracture events carry ids, unit normal, impulse, seam rim sites", !evs.empty() && fieldsOk);

        NestedFractureWorld plain;
        t.check("NestedFractureWorld has no event sink by default", plain.eventBuffer() == nullptr);
    }

    // 5. Ring buffer wrap-around, overflow drop policy, pointer invariance, zero alloc.
    {
        PhysicsEventBuffer ring(4, 8, 16);
        const PhysicsEvent* base = ring.data();
        auto pushId = [&](PhysicsEventBuffer& buf, int id) {
            PhysicsEvent e{};
            e.type = PhysicsEventType::BodyWake;
            e.bodyA = id;
            return buf.push(e);
        };
        for (int i = 0; i < 3; ++i) pushId(ring, i);      // [0 1 2]
        ring.discard(2);                                   // [2], head = 2
        const size_t headAfterDiscard = ring.head();
        bool ok = true;
        for (int i = 3; i < 6; ++i) ok = pushId(ring, i) && ok; // [2 3 4 5], wraps past the end
        const bool wrapped = ring.head() + ring.size() > ring.capacity();
        const bool full = !pushId(ring, 6) && !pushId(ring, 7);
        bool order = ring.size() == 4;
        for (size_t i = 0; i < ring.size(); ++i) {
            if (ring[i].bodyA != static_cast<int>(i) + 2) order = false;
        }
        t.check("ring wraps around after partial discard and keeps logical order",
                ok && wrapped && headAfterDiscard == 2 && order,
                "head=" + std::to_string(ring.head()) + " size=" + std::to_string(ring.size()));
        t.check("full ring drops newest events and counts overflow",
                full && ring.overflowCount() == 2 && ring[0].bodyA == 2 && ring[3].bodyA == 5,
                "overflow=" + std::to_string(ring.overflowCount()));
        ring.discard(3);                                   // [5]
        const bool one = pushId(ring, 8) && pushId(ring, 9) && pushId(ring, 10) && !pushId(ring, 11);
        t.check("ring continues across multiple wraps",
                one && ring.size() == 4 && ring[0].bodyA == 5 && ring[1].bodyA == 8 && ring[2].bodyA == 9 && ring[3].bodyA == 10 && ring.overflowCount() == 3);
        t.check("ring storage address and capacity are invariant", ring.data() == base && ring.capacity() == 4);
        ring.clear();
        t.check("clear resets ring head and overflow", ring.size() == 0 && ring.head() == 0 && ring.overflowCount() == 0);

        // Allocation tracking: push / discard / wrap / rim generation.
        PhysicsEventBuffer ring2(4, 8, 16);
        PhysicsRimSite out[32];
        g_allocCount.store(0);
        g_trackAllocs.store(true);
        for (int round = 0; round < 100; ++round) {
            for (int i = 0; i < 6; ++i) pushId(ring2, i);
            ring2.discard(3);
            generateSecondaryEmission(contact, 0, out, 32);
            generateRimSites(contact, 8);
        }
        ring2.clear();
        g_trackAllocs.store(false);
        const size_t allocs = g_allocCount.load();
        (void)allocs;
#if !defined(__SANITIZE_ADDRESS__)
        t.check("ring push/discard/wrap and rim generation perform zero heap allocations", allocs == 0,
                "allocs=" + std::to_string(allocs));
#else
        t.check("ring push/discard/wrap and rim generation perform zero heap allocations (skipped under ASan)", true);
#endif
    }

    // 6. Solver stepping with standardized events, ring discard and fracture emission: zero alloc.
    {
        Scene sc;
        PhysicsEventBuffer events(8, 32, 128);
        buildScene(sc, true);
        sc.solver.setEventBuffer(&events);
        NestedFractureConfig fcfg;
        fcfg.subBreakImpulse = 8.0;
        NestedFractureWorld world(fcfg);
        PhysicsEventBuffer fevents(4, 8, 8);
        world.setEventBuffer(&fevents);
        world.launchProjectile({-3.0, 1.2, 0.0}, {14.0, 0.0, 0.3}, 0.28, 6.0);
        for (int i = 0; i < 30; ++i) { sc.solver.step(sc.bodies, sc.joints, sc.ignore, kDt); events.discard(events.size()); }
        const PhysicsEvent* base = events.data();
        const PhysicsEvent* fbase = fevents.data();

        g_allocCount.store(0);
        g_trackAllocs.store(true);
        for (int i = 30; i < 480; ++i) {
            if (i == 300) {
                sc.solver.wakeAll(sc.bodies);
                sc.bodies[2].vy += 4.0;
            }
            sc.solver.step(sc.bodies, sc.joints, sc.ignore, kDt);
            // Consume one event at a time so the ring head advances and wraps.
            if (events.size() > 0) events.discard(1);
            if (i % 7 == 0) events.discard(events.size());
            // Fracture emission path (the fracture world itself allocates internally).
            const double fp[3] = {0.1 * i, 1.0, 0.0};
            const double fn[3] = {1.0, 0.0, 0.0};
            fevents.setStepId(static_cast<uint64_t>(i));
            fevents.emitFracture(0, kFractureProjectileIncident, i % 2, fp, fn, 20.0, -1.0, 0.0, 0.3);
            fevents.emitFracture(1, kFractureProjectileIncident, 1, fp, fn, 40.0, -1.0, 0.0, 0.2);
            fevents.discard(fevents.size());
        }
        g_trackAllocs.store(false);
        const size_t allocs = g_allocCount.load();
        (void)allocs;
#if !defined(__SANITIZE_ADDRESS__)
        t.check("stepping with standardized event sink performs zero heap allocations after warm-up", allocs == 0,
                "allocs=" + std::to_string(allocs));
#else
        t.check("stepping with standardized event sink performs zero heap allocations (skipped under ASan)", true);
#endif
        t.check("event storage addresses unchanged across stepping", events.data() == base && fevents.data() == fbase);
    }

    // 7. Determinism: two identical runs give byte-identical serialized streams
    //    (all standardized fields + 16 secondary emission points per event).
    {
        ByteStream a, b;
        runScene(a, nullptr, true);
        runScene(b, nullptr, true);
        ByteStream fa, fb;
        runFracture(fa, nullptr);
        runFracture(fb, nullptr);
        const bool same = !a.bytes.empty() && a.bytes == b.bytes;
        const bool fsame = !fa.bytes.empty() && fa.bytes == fb.bytes;
        t.check("2D scene: identical runs produce byte-identical event streams", same,
                "bytesA=" + std::to_string(a.bytes.size()) + " bytesB=" + std::to_string(b.bytes.size()));
        t.check("fracture: identical runs produce byte-identical event streams", fsame,
                "bytesA=" + std::to_string(fa.bytes.size()) + " bytesB=" + std::to_string(fb.bytes.size()));

        // Seed sensitivity: changing step, ids, type or quantized position changes the seed,
        // sub-quantum noise does not.
        const uint64_t s0 = physicsEventSeed(10, 1, 2, PhysicsEventType::ContactBegin, 0.5, 0.25, 0.0);
        const bool sens = s0 != physicsEventSeed(11, 1, 2, PhysicsEventType::ContactBegin, 0.5, 0.25, 0.0) &&
                          s0 != physicsEventSeed(10, 3, 2, PhysicsEventType::ContactBegin, 0.5, 0.25, 0.0) &&
                          s0 != physicsEventSeed(10, 1, 4, PhysicsEventType::ContactBegin, 0.5, 0.25, 0.0) &&
                          s0 != physicsEventSeed(10, 1, 2, PhysicsEventType::FractureCrack, 0.5, 0.25, 0.0) &&
                          s0 != physicsEventSeed(10, 1, 2, PhysicsEventType::ContactBegin, 0.5, 0.26, 0.0);
        const bool stable = s0 == physicsEventSeed(10, 1, 2, PhysicsEventType::ContactBegin, 0.5 + 1e-6, 0.25, 0.0);
        t.check("seed depends on step, incident ids, type and quantized position", sens && stable);

        // Secondary emission for site range equals inline rim prefix.
        PhysicsRimSite ext[6];
        generateSecondaryEmission(contact, 0, ext, 6);
        bool prefix = haveContact;
        for (int i = 0; i < 6; ++i) {
            for (int d = 0; d < 3; ++d) {
                if (ext[i].position[d] != contact.rim[i].position[d] || ext[i].velocity[d] != contact.rim[i].velocity[d]) prefix = false;
            }
        }
        t.check("secondary emission reproduces the inline rim sites exactly", prefix);
    }

    std::cout << "physics_events_v2: " << t.passedCount() << "/" << t.totalCount() << " passed\n";
    return t.allPassed() ? 0 : 1;
}
