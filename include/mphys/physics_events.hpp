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
    BodyWake = 3,     // a sleeping dynamic body woke up
    // Standardized aliases / fracture types (P3).
    Collision = ContactBegin, // same value as ContactBegin
    FractureCrack = 4,        // a fracture cluster split into sub-clusters
    FractureShatter = 5       // a fracture cluster split into leaf shards
};

// Maximum inline rim samples stored per event (fixed capacity, no heap).
inline constexpr uint32_t kPhysicsEventRimCapacity = 8;

// Sentinel persistent id for "no body" (e.g. world anchor of a joint).
inline constexpr uint64_t kNoIncidentBody = ~uint64_t{0};
// incident_b of fracture events caused by the NestedFractureWorld projectile.
inline constexpr uint64_t kFractureProjectileIncident = ~uint64_t{0} - 1;

// One secondary emission site on the contact rim / fracture seam.
struct PhysicsRimSite {
    double position[3] = {0.0, 0.0, 0.0}; // world position
    double velocity[3] = {0.0, 0.0, 0.0}; // outward emission velocity
};

// Plain-old-data event record. No pointers, no owning members.
// The original B5 fields keep their offsets; standardized fields are appended.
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

    // --- Standardized fields (physika-inspired) ---
    uint64_t stepId = 0;                   // producer step counter (frame index)
    uint64_t incident_a = kNoIncidentBody; // persistent id of body A (RigidBody2D::persistentId if >= 0, else index)
    uint64_t incident_b = kNoIncidentBody; // persistent id of body B
    double normal[3] = {0.0, 0.0, 0.0};    // unit contact normal (2D contacts: from B to A), fracture: impulse direction
    double position[3] = {0.0, 0.0, 0.0};  // world contact / fracture point (x, y duplicated for 2D)
    double closingSpeed = 0.0;             // relative approach speed along the normal (m/s); < 0 for bond rupture
    double impulse = 0.0;                  // normal impulse (N*s): ContactBegin estimate m_eff*(1+e)*closingSpeed;
                                           // JointBreak: reaction force (N); fracture: impact impulse magnitude
    double tangentImpulse = 0.0;           // signed tangential friction impulse (N*s), solver ratio * impulse
    double dissipatedWork = 0.0;           // inelastic energy loss estimate (J)
    double rimRadius = 0.0;                // radius of the contact patch / fracture seam (m)
    uint64_t seed = 0;                     // deterministic seed derived from step, ids, type, quantized position
    uint32_t rimCount = 0;                 // valid entries in rim[]
    uint32_t rimPad = 0;
    PhysicsRimSite rim[kPhysicsEventRimCapacity]{}; // inline rim samples
};

struct PhysicsEventConfig {
    double contactCooldown = 0.10;   // s; a pair cannot emit ContactBegin again within this time
    double separationGrace = 0.05;   // s; a pair missing from the contact list for less than this
                                     //    (or while both bodies sleep) is still "in contact"
    double minContactIntensity = 0.0;// m/s; ContactBegin below this approach speed is suppressed
    uint32_t rimSamples = 6;         // rim sites generated per contact / fracture event (<= kPhysicsEventRimCapacity)
};

// --- Deterministic hashing / secondary emission (pure integer arithmetic + libm) ---

// SplitMix64 finalizer.
uint64_t physicsEventMix64(uint64_t x);

// Seed from (stepId, incident_a, incident_b, eventType, position quantized to 1/1024 m).
uint64_t physicsEventSeed(uint64_t stepId, uint64_t incidentA, uint64_t incidentB,
                          PhysicsEventType type, double x, double y, double z);

// Fill e.seed and generate e.rimCount deterministic rim sites around e.position in the
// plane perpendicular to e.normal, with outward scattered velocities. Allocation-free.
void generateRimSites(PhysicsEvent& e, uint32_t count);

// Generate secondary emission points for site indices [firstSite, firstSite + count) into
// caller-provided storage (may exceed the inline rim capacity). Returns count written.
// Bit-identical for identical events on the same platform. Allocation-free.
uint32_t generateSecondaryEmission(const PhysicsEvent& e, uint32_t firstSite,
                                   PhysicsRimSite* out, uint32_t count);

// Persistent id of a 2D body index: persistentId if assigned, otherwise the index.
uint64_t persistentBodyId2D(const std::vector<RigidBody2D>& bodies, int index);

// Fixed-capacity physics event stream stored as a ring buffer.
//
// All storage is allocated in the constructor / reserve() / reset(). After that,
// every method used during stepping or event emission is allocation-free.
// When the event buffer is full, new events are dropped and overflowCount()
// is incremented. Call clear() once the consumer has read the events, or
// discard(n) to release the n oldest events (the ring then wraps around).
class PhysicsEventBuffer {
public:
    explicit PhysicsEventBuffer(size_t eventCapacity = 256,
                                size_t maxBodies = 256,
                                size_t maxContactPairs = 1024);

    // Re-allocate storage (only outside stepping). Clears all state.
    void reserve(size_t eventCapacity, size_t maxBodies, size_t maxContactPairs);

    // Drop recorded events and reset overflow counter (keeps time and contact tracking).
    void clear();
    // Release the n oldest events (ring head advances). Overflow counter unchanged.
    void discard(size_t n);
    // Full reset: events, overflow, time, step counter, contact tracking and sleep snapshot.
    void reset();

    // Storage base address (stable between reserve() calls). Logical order is operator[].
    const PhysicsEvent* data() const { return events_.data(); }
    size_t size() const { return count_; }
    size_t capacity() const { return events_.size(); }
    const PhysicsEvent& operator[](size_t i) const { return events_[(head_ + i) % events_.size()]; }
    PhysicsEvent& mutableAt(size_t i) { return events_[(head_ + i) % events_.size()]; }
    size_t head() const { return head_; }
    uint64_t overflowCount() const { return overflow_; }
    uint64_t totalEmitted() const { return totalEmitted_; } // including dropped ones
    uint64_t stepId() const { return stepId_; }
    // For producers that do not call beginStep() (e.g. NestedFractureWorld).
    void setStepId(uint64_t id) { stepId_ = id; }

    double time() const { return time_; }
    void setTime(double t) { time_ = t; }

    void setConfig(const PhysicsEventConfig& cfg) { cfg_ = cfg; }
    const PhysicsEventConfig& config() const { return cfg_; }

    // Append one event. Returns false (and counts overflow) if the buffer is full.
    bool push(const PhysicsEvent& e);

    // Append a standardized fracture event (fills ids, normal, impulse, seed and rim).
    // level: 0 = root cluster split (FractureCrack), otherwise FractureShatter.
    bool emitFracture(uint64_t incidentA, uint64_t incidentB, int level,
                      const double position[3], const double normal[3],
                      double impulse, double closingSpeed, double dissipatedWork, double rimRadius);

    // --- Producer hooks (called by solvers) ---

    // Advance the stream clock by dt and emit BodyWake for bodies that were woken
    // from outside the solver since the previous call (impulse, drag, wakeAll...).
    void beginStep(const std::vector<RigidBody2D>& bodies, double dt);

    // Track current contact manifolds; emit ContactBegin for pairs that were not
    // touching (deduplicated per pair, rate limited by contactCooldown).
    void observeContacts(const std::vector<RigidBody2D>& bodies,
                         const std::vector<Contact2D>& contacts);

    // After the solve: fill impulse, tangentImpulse and dissipatedWork of the
    // ContactBegin events emitted by observeContacts() in this step.
    void finalizeContacts(const std::vector<RigidBody2D>& bodies,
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
    void fillBodyEvent(PhysicsEvent& e, const std::vector<RigidBody2D>& bodies);

    std::vector<PhysicsEvent> events_;
    size_t head_ = 0;
    size_t count_ = 0;
    uint64_t overflow_ = 0;
    uint64_t totalEmitted_ = 0;
    uint64_t stepId_ = 0;
    double time_ = 0.0;
    PhysicsEventConfig cfg_{};

    std::vector<PairState> pairs_;
    size_t pairCount_ = 0;

    std::vector<uint8_t> sleepSnapshot_;
    bool hasSnapshot_ = false;
};

} // namespace mphys
