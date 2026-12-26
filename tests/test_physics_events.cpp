#include "mphys/physics_events.hpp"
#include "mphys/solvers.hpp"
#include "mphys/test_framework.hpp"
#include "mphys/theme_rigid2d.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <new>
#include <string>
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

int countType(const PhysicsEventBuffer& buf, PhysicsEventType t) {
    int n = 0;
    for (size_t i = 0; i < buf.size(); ++i) {
        if (buf[i].type == t) ++n;
    }
    return n;
}

// Field-for-field comparison. Padding bytes between fields are not part of the
// event and are not copied deterministically, so memcmp would be misleading.
bool sameEvent(const PhysicsEvent& a, const PhysicsEvent& b) {
    return a.time == b.time && a.type == b.type && a.intensity == b.intensity &&
           a.x == b.x && a.y == b.y && a.bodyA == b.bodyA && a.bodyB == b.bodyB &&
           a.jointIndex == b.jointIndex;
}

struct DropResult {
    int contactBegins = 0;
    double intensity = 0.0;
    double eventY = 0.0;
    int bodyA = -1;
    int bodyB = -1;
};

// Floor top at y = 0. Box of height 0.5 dropped so its bottom starts height above the floor.
DropResult dropBox(double height, PhysicsEventBuffer& events) {
    TGSSolver solver(4, 2);
    solver.setEventBuffer(&events);
    std::vector<RigidBody2D> bodies;
    bodies.push_back(RigidBody2D::makeBox(20.0, 1.0, 0.0, 0.0, -0.5, 0.0)); // top at 0
    RigidBody2D box = RigidBody2D::makeBox(0.5, 0.5, 1.0, 0.0, height + 0.25, 0.0);
    box.restitution = 0.0;
    bodies.push_back(box);
    std::vector<RevoluteJoint2D> joints;
    std::vector<std::pair<int, int>> ignore;

    DropResult r;
    for (int i = 0; i < 240; ++i) {
        solver.step(bodies, joints, ignore, kDt);
    }
    r.contactBegins = countType(events, PhysicsEventType::ContactBegin);
    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].type == PhysicsEventType::ContactBegin) {
            r.intensity = events[i].intensity;
            r.eventY = events[i].y;
            r.bodyA = events[i].bodyA;
            r.bodyB = events[i].bodyB;
            break;
        }
    }
    return r;
}

} // namespace

int main() {
    TestSuite t("physics_events");

    // 1. Single drop emits exactly one ContactBegin; intensity grows with drop height.
    {
        const double heights[] = {0.25, 0.5, 1.0, 2.0, 4.0};
        double prev = -1.0;
        bool mono = true;
        bool oneEach = true;
        std::string detail;
        for (double h : heights) {
            PhysicsEventBuffer events(64, 16, 64);
            DropResult r = dropBox(h, events);
            if (r.contactBegins != 1) oneEach = false;
            if (!(r.intensity > prev)) mono = false;
            prev = r.intensity;
            detail += "h=" + fmtDouble(h, 2) + ":n=" + std::to_string(r.contactBegins) +
                      ",v=" + fmtDouble(r.intensity, 3) + " ";
            if (h == 1.0) {
                t.check("drop contact event references floor and box",
                        r.bodyA == 0 && r.bodyB == 1,
                        "bodyA=" + std::to_string(r.bodyA) + " bodyB=" + std::to_string(r.bodyB) +
                        " y=" + fmtDouble(r.eventY, 4));
            }
        }
        t.check("single drop emits exactly one ContactBegin", oneEach, detail);
        t.check("ContactBegin intensity increases monotonically with drop height", mono, detail);
    }

    // 2. Resting stack: no continuous contact events after settling; BodySleep then BodyWake.
    {
        PhysicsEventBuffer events(256, 32, 128);
        TGSSolver solver(4, 2);
        SleepConfig2D sc;
        sc.enabled = true;
        sc.timeToSleep = 0.4;
        solver.setSleepConfig(sc);
        solver.setEventBuffer(&events);

        std::vector<RigidBody2D> bodies;
        bodies.push_back(RigidBody2D::makeBox(20.0, 1.0, 0.0, 0.0, -0.5, 0.0));
        for (int i = 0; i < 4; ++i) {
            RigidBody2D b = RigidBody2D::makeBox(0.6, 0.6, 1.0, 0.0, 0.3 + 0.6 * i, 0.0);
            b.restitution = 0.0;
            b.friction = 0.6;
            bodies.push_back(b);
        }
        std::vector<RevoluteJoint2D> joints;
        std::vector<std::pair<int, int>> ignore;

        int sleepEvents = 0;
        int contactDuringFall = 0;
        int settleStep = -1;
        for (int i = 0; i < 600; ++i) {
            solver.step(bodies, joints, ignore, kDt);
            sleepEvents += countType(events, PhysicsEventType::BodySleep);
            contactDuringFall += countType(events, PhysicsEventType::ContactBegin);
            events.clear();
            if (TGSSolver::allAsleep(bodies)) { settleStep = i; break; }
        }
        t.check("stack falls asleep", settleStep >= 0, "settleStep=" + std::to_string(settleStep));
        t.check("stack emits BodySleep for dynamic bodies", sleepEvents >= 4,
                "sleepEvents=" + std::to_string(sleepEvents));
        t.check("landing contacts reported while falling", contactDuringFall >= 1,
                "contactBegins=" + std::to_string(contactDuringFall));

        int spurious = 0;
        for (int i = 0; i < 300; ++i) {
            solver.step(bodies, joints, ignore, kDt);
            spurious += static_cast<int>(events.size());
            events.clear();
        }
        t.check("resting sleeping stack emits no events", spurious == 0 && TGSSolver::allAsleep(bodies),
                "events=" + std::to_string(spurious));

        solver.wakeBody(bodies, 1);
        bodies[1].vx = 1.5;
        int wakes = 0;
        int contactsAfterKick = 0;
        for (int i = 0; i < 30; ++i) {
            solver.step(bodies, joints, ignore, kDt);
            wakes += countType(events, PhysicsEventType::BodyWake);
            contactsAfterKick += countType(events, PhysicsEventType::ContactBegin);
            events.clear();
        }
        t.check("kicked sleeping stack emits BodyWake", wakes >= 1, "wakes=" + std::to_string(wakes));

        int later = 0;
        for (int i = 0; i < 600; ++i) {
            solver.step(bodies, joints, ignore, kDt);
            if (i > 400) later += countType(events, PhysicsEventType::ContactBegin);
            events.clear();
        }
        t.check("after re-settling, no continuous ContactBegin", later == 0,
                "lateContacts=" + std::to_string(later) + " contactsAfterKick=" + std::to_string(contactsAfterKick));
    }

    // 2b. Awake resting stack (sleep disabled) also does not chatter.
    {
        PhysicsEventBuffer events(256, 32, 128);
        TGSSolver solver(4, 2);
        solver.setEventBuffer(&events);
        std::vector<RigidBody2D> bodies;
        bodies.push_back(RigidBody2D::makeBox(20.0, 1.0, 0.0, 0.0, -0.5, 0.0));
        for (int i = 0; i < 4; ++i) {
            RigidBody2D b = RigidBody2D::makeBox(0.6, 0.6, 1.0, 0.0, 0.3 + 0.6 * i, 0.0);
            b.restitution = 0.0;
            bodies.push_back(b);
        }
        std::vector<RevoluteJoint2D> joints;
        std::vector<std::pair<int, int>> ignore;
        for (int i = 0; i < 300; ++i) {
            solver.step(bodies, joints, ignore, kDt);
            events.clear();
        }
        int chatter = 0;
        for (int i = 0; i < 300; ++i) {
            solver.step(bodies, joints, ignore, kDt);
            chatter += countType(events, PhysicsEventType::ContactBegin);
            events.clear();
        }
        t.check("awake resting stack emits no continuous ContactBegin", chatter == 0,
                "chatter=" + std::to_string(chatter));
    }

    // 3. Joint break emits JointBreak with break force and anchor position.
    {
        PhysicsEventBuffer events(64, 16, 32);
        TGSSolver solver(4, 2);
        solver.setEventBuffer(&events);
        std::vector<RigidBody2D> bodies;
        bodies.push_back(RigidBody2D::makeBox(1.0, 1.0, 2.0, 0.0, -0.5, 0.0));
        std::vector<RevoluteJoint2D> joints(1);
        joints[0].bodyA = -1;
        joints[0].bodyB = 0;
        joints[0].rA = {0.0, 0.0};
        joints[0].rB = {0.0, 0.5};
        std::vector<std::pair<int, int>> ignore;
        for (int i = 0; i < 120; ++i) {
            solver.step(bodies, joints, ignore, kDt);
            events.clear();
        }
        const double measured = joints[0].lastForce;
        joints[0].breakable = true;
        joints[0].breakForce = 0.95 * 2.0 * 10.0;
        int breaks = 0;
        PhysicsEvent brk{};
        for (int i = 0; i < 30; ++i) {
            solver.step(bodies, joints, ignore, kDt);
            for (size_t k = 0; k < events.size(); ++k) {
                if (events[k].type == PhysicsEventType::JointBreak) {
                    ++breaks;
                    brk = events[k];
                }
            }
            events.clear();
        }
        t.check("breakable joint emits exactly one JointBreak", breaks == 1 && joints[0].broken,
                "breaks=" + std::to_string(breaks));
        t.check("JointBreak intensity is the break force and position is the anchor",
                breaks == 1 && brk.intensity > joints[0].breakForce && std::abs(brk.intensity - measured) < 0.5 &&
                    std::abs(brk.x - 0.0) < 0.05 && std::abs(brk.y - 0.0) < 0.05 &&
                    brk.jointIndex == 0 && brk.bodyA == -1 && brk.bodyB == 0,
                "intensity=" + fmtDouble(brk.intensity, 4) + " measuredBefore=" + fmtDouble(measured, 4) +
                " pos=(" + fmtDouble(brk.x, 4) + "," + fmtDouble(brk.y, 4) + ")");
    }

    // 4. Overflow with capacity 4, zero heap allocations.
    {
        PhysicsEventBuffer events(4, 8, 16);
        for (int i = 0; i < 10; ++i) {
            PhysicsEvent e;
            e.time = i;
            e.type = PhysicsEventType::BodyWake;
            e.intensity = i;
            e.bodyA = i;
            events.push(e);
        }
        // Repeat under allocation tracking.
        PhysicsEventBuffer events2(4, 8, 16);
        g_allocCount.store(0);
        g_trackAllocs.store(true);
        for (int i = 0; i < 10; ++i) {
            PhysicsEvent e;
            e.bodyA = i;
            events2.push(e);
        }
        g_trackAllocs.store(false);
        const size_t allocs = g_allocCount.load();
        (void)allocs;
        t.check("capacity 4 keeps 4 events and counts 6 overflows",
                events.size() == 4 && events.overflowCount() == 6 && events.capacity() == 4,
                "size=" + std::to_string(events.size()) + " overflow=" + std::to_string(events.overflowCount()));
#if !defined(__SANITIZE_ADDRESS__)
        t.check("overflow path performs zero heap allocations", allocs == 0,
                "allocs=" + std::to_string(allocs));
#else
        t.check("overflow path performs zero heap allocations (skipped under ASan)", true, "allocator not instrumented");
#endif
        bool keptFirst = true;
        for (size_t i = 0; i < events.size(); ++i) {
            if (events[i].bodyA != static_cast<int>(i)) keptFirst = false;
        }
        t.check("overflow drops newest events and keeps the earliest", keptFirst);
    }

    // 4b. Solver stepping with an attached sink is allocation-free after warm-up.
    {
        PhysicsEventBuffer events(128, 64, 256);
        TGSSolver solver(4, 2);
        SleepConfig2D sc;
        sc.enabled = true;
        sc.timeToSleep = 0.3;
        solver.setSleepConfig(sc);
        solver.reserve(16, 128);
        solver.setEventBuffer(&events);
        std::vector<RigidBody2D> bodies;
        bodies.reserve(16);
        bodies.push_back(RigidBody2D::makeBox(20.0, 1.0, 0.0, 0.0, -0.5, 0.0));
        for (int i = 0; i < 5; ++i) {
            bodies.push_back(RigidBody2D::makeBox(0.5, 0.5, 1.0, 0.1 * i, 0.3 + 0.55 * i, 0.0));
        }
        std::vector<RevoluteJoint2D> joints;
        std::vector<std::pair<int, int>> ignore;
        for (int i = 0; i < 30; ++i) solver.step(bodies, joints, ignore, kDt);

        g_allocCount.store(0);
        g_trackAllocs.store(true);
        for (int i = 0; i < 240; ++i) {
            solver.step(bodies, joints, ignore, kDt);
            events.clear();
        }
        g_trackAllocs.store(false);
        const size_t allocs = g_allocCount.load();
        (void)allocs;
#if !defined(__SANITIZE_ADDRESS__)
        t.check("TGS step with event sink: zero heap allocations after warm-up", allocs == 0,
                "allocs=" + std::to_string(allocs));
#else
        t.check("TGS step with event sink: zero heap allocations (skipped under ASan)", true, "allocator not instrumented");
#endif
    }

    // 5. Determinism: identical inputs produce identical event sequences.
    {
        auto run = [](std::vector<PhysicsEvent>& out) {
            PhysicsEventBuffer events(512, 32, 128);
            TGSSolver solver(4, 2);
            SleepConfig2D sc;
            sc.enabled = true;
            sc.timeToSleep = 0.35;
            solver.setSleepConfig(sc);
            solver.setEventBuffer(&events);
            std::vector<RigidBody2D> bodies;
            bodies.push_back(RigidBody2D::makeBox(20.0, 1.0, 0.0, 0.0, -0.5, 0.0));
            for (int i = 0; i < 5; ++i) {
                RigidBody2D b = RigidBody2D::makeBox(0.5, 0.5, 1.0, -0.4 + 0.2 * i, 1.0 + 0.7 * i, 0.05 * i);
                b.restitution = 0.1;
                bodies.push_back(b);
            }
            std::vector<RevoluteJoint2D> joints(1);
            joints[0].bodyA = -1;
            joints[0].bodyB = 5;
            joints[0].rA = {bodies[5].x, bodies[5].y + 0.25};
            joints[0].rB = {0.0, 0.25};
            joints[0].breakable = true;
            joints[0].breakForce = 8.0;
            std::vector<std::pair<int, int>> ignore;
            out.clear();
            for (int i = 0; i < 480; ++i) {
                if (i == 300) {
                    solver.wakeAll(bodies);
                    bodies[2].vy += 4.0;
                }
                solver.step(bodies, joints, ignore, kDt);
                for (size_t k = 0; k < events.size(); ++k) out.push_back(events[k]);
                events.clear();
            }
        };
        std::vector<PhysicsEvent> a, b;
        run(a);
        run(b);
        bool same = a.size() == b.size();
        if (same) {
            for (size_t i = 0; i < a.size(); ++i) {
                if (!sameEvent(a[i], b[i])) { same = false; break; }
            }
        }
        int kinds[4] = {0, 0, 0, 0};
        for (const auto& e : a) {
            const int k = static_cast<int>(e.type);
            if (k >= 0 && k < 4) ++kinds[k];
        }
        t.check("identical inputs produce identical event sequences", same && !a.empty(),
                "eventsA=" + std::to_string(a.size()) + " eventsB=" + std::to_string(b.size()) +
                " begin=" + std::to_string(kinds[0]) + " break=" + std::to_string(kinds[1]) +
                " sleep=" + std::to_string(kinds[2]) + " wake=" + std::to_string(kinds[3]));
    }

    // 6. ThemeRigid2D forwards the sink and has none by default.
    {
        ThemeRigid2DWorld world;
        t.check("ThemeRigid2D has no event sink by default", world.eventBuffer() == nullptr);
        PhysicsEventBuffer events(64, 64, 128);
        world.setEventBuffer(&events);
        t.check("ThemeRigid2D forwards event sink", world.eventBuffer() == &events);
    }

    std::cout << "physics_events: " << t.passedCount() << "/" << t.totalCount() << " passed\n";
    return t.allPassed() ? 0 : 1;
}
