#pragma once

#include "mphys/rigid_body.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mphys {

// Physics event types. Stored as a fixed-width integer so PhysicsEvent stays a
// plain C-ABI-friendly struct.
enum class PhysicsEventType : int32_t {
    ContactBegin = 0, // a body pair starts touching (after dedup / cooldown)
    JointBreak = 1,   // a breakable RevoluteJoint2D broke this step
    BodySleep = 2,    // a dynamic body went to sleep
    BodyWake = 3      // a sleeping dynamic body woke up
};

// Plain-old-data event record. No pointers, no owning members.
struct PhysicsEvent {
    double time = 0.0;       // simulation time (s) at the end of the step that produced it
    PhysicsEventType type = PhysicsEventType::ContactBegin;
    double intensity = 0.0;  // ContactBegin: approach speed along the normal (m/s)
                             // JointBreak: joint reaction force at break (N)
                             // BodySleep / BodyWake: linear speed of the body (m/s)
    double x = 0.0;          // world position: contact point, joint anchor, or body center
    double y = 0.0;
    int32_t bodyA = -1;      // ContactBegin: first body; sleep/wake: the body; JointBreak: joint bodyA
    int32_t bodyB = -1;      // ContactBegin: second body; JointBreak: joint bodyB; else -1
    int32_t jointIndex = -1; // JointBreak: index in the joints array; else -1
};

struct PhysicsEventConfig {
    double contactCooldown = 0.10;   // s; a pair cannot emit ContactBegin again within this time
    double separationGrace = 0.05;   // s; a pair missing from the contact list for less than this
                                     //    (or while both bodies sleep) is still "in contact"
    double minContactIntensity = 0.0;// m/s; ContactBegin below this approach speed is suppressed
};

// Fixed-capacity physics event stream.
//
// All storage is allocated in the constructor / reserve() / reset(). After that,
// every method used during stepping or event emission is allocation-free.
// When the event buffer is full, new events are dropped and overflowCount()
// is incremented. Call clear() once the consumer has read the events.
class PhysicsEventBuffer {
public:
    explicit PhysicsEventBuffer(size_t eventCapacity = 256,
                                size_t maxBodies = 256,
                                size_t maxContactPairs = 1024);

    // Re-allocate storage (only outside stepping). Clears all state.
    void reserve(size_t eventCapacity, size_t maxBodies, size_t maxContactPairs);

    // Drop recorded events and reset overflow counter (keeps time and contact tracking).
    void clear();
    // Full reset: events, overflow, time, contact tracking and sleep snapshot.
    void reset();

    const PhysicsEvent* data() const { return events_.data(); }
    size_t size() const { return count_; }
    size_t capacity() const { return events_.size(); }
    const PhysicsEvent& operator[](size_t i) const { return events_[i]; }
    uint64_t overflowCount() const { return overflow_; }
    uint64_t totalEmitted() const { return totalEmitted_; } // including dropped ones

    double time() const { return time_; }
    void setTime(double t) { time_ = t; }

    void setConfig(const PhysicsEventConfig& cfg) { cfg_ = cfg; }
    const PhysicsEventConfig& config() const { return cfg_; }

    // Append one event. Returns false (and counts overflow) if the buffer is full.
    bool push(const PhysicsEvent& e);

    // --- Producer hooks (called by solvers) ---

    // Advance the stream clock by dt and emit BodyWake for bodies that were woken
    // from outside the solver since the previous call (impulse, drag, wakeAll...).
    void beginStep(const std::vector<RigidBody2D>& bodies, double dt);

    // Track current contact manifolds; emit ContactBegin for pairs that were not
    // touching (deduplicated per pair, rate limited by contactCooldown).
    void observeContacts(const std::vector<RigidBody2D>& bodies,
                         const std::vector<Contact2D>& contacts);

    void emitJointBreak(const std::vector<RigidBody2D>& bodies,
                        const RevoluteJoint2D& joint, int jointIndex, double breakForce);

    // Emit BodySleep / BodyWake for transitions since the last snapshot, then
    // store the current sleep flags.
    void endStep(const std::vector<RigidBody2D>& bodies);

    // Number of contact pairs currently tracked as touching.
    size_t activeContactPairs() const;

private:
    struct PairState {
        int32_t a = -1;
        int32_t b = -1;
        double lastSeen = 0.0;
        double lastEmit = -1.0e300;
        uint8_t active = 0;
        uint8_t used = 0;
    };

    PairState* findPair(int32_t a, int32_t b);
    PairState* insertPair(int32_t a, int32_t b);
    void snapshotSleep(const std::vector<RigidBody2D>& bodies);
    void diffSleep(const std::vector<RigidBody2D>& bodies, bool wakesOnly);

    std::vector<PhysicsEvent> events_;
    size_t count_ = 0;
    uint64_t overflow_ = 0;
    uint64_t totalEmitted_ = 0;
    double time_ = 0.0;
    PhysicsEventConfig cfg_{};

    std::vector<PairState> pairs_;
    size_t pairCount_ = 0;

    std::vector<uint8_t> sleepSnapshot_;
    bool hasSnapshot_ = false;
};

} // namespace mphys
