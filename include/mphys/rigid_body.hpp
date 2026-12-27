#pragma once

#include "mphys/math.hpp"
#include <cstdint>
#include <utility>
#include <vector>

namespace mphys {

constexpr double kGravity = -10.0;
constexpr double kContactMargin = 0.01;
constexpr double kSlop = 0.005;
constexpr double kBaumgarte = 0.2;
constexpr double kFriction = 0.5;

enum class ShapeType2D : uint8_t {
    Box = 0,
    Circle = 1,
    RoundedRect = 2
};

struct Bounds2D {
    double minX = 0.0;
    double minY = 0.0;
    double maxX = 0.0;
    double maxY = 0.0;

    bool overlaps(const Bounds2D& o) const {
        return minX <= o.maxX && maxX >= o.minX &&
               minY <= o.maxY && maxY >= o.minY;
    }
};

struct RigidBody2D {
    double x = 0.0;
    double y = 0.0;
    double th = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double w = 0.0;
    double hx = 0.5;        // Box / RoundedRect outer half-width; Circle radius
    double hy = 0.5;        // Box / RoundedRect outer half-height; Circle radius
    double radius = 0.0;    // Circle radius or RoundedRect corner radius (0 for Box)
    ShapeType2D shape = ShapeType2D::Box;

    double m = 1.0;
    double I = 1.0;
    double im = 1.0;
    double iI = 1.0;
    bool isStatic = false;

    // Optional material & damping (defaults preserve legacy box benchmark behavior)
    double restitution = 0.0;
    double friction = -1.0;     // < 0 uses kFriction
    double linearDamping = 0.0;
    double angularDamping = 0.0;

    // 2D island sleeping state (used by TGSSolver when SleepConfig2D::enabled)
    bool sleeping = false;
    bool allowSleep = true;
    double sleepTimer = 0.0;
    int islandId = -1;

    // Optional persistent identity for physics events (P3). < 0 means unassigned:
    // events then report the array index. Travels with the body when reordered.
    int64_t persistentId = -1;

    // AVBD helper state
    double pvx = 0.0;
    double pvy = 0.0;
    double iniX = 0.0;
    double iniY = 0.0;
    double iniTh = 0.0;

    static RigidBody2D makeBox(double sx, double sy, double density,
                               double x, double y, double th = 0.0);
    static RigidBody2D makeCircle(double radius, double density,
                                  double x, double y, double th = 0.0);
    static RigidBody2D makeRoundedRect(double sx, double sy, double cornerRadius,
                                       double density, double x, double y, double th = 0.0);

    double boundingRadius() const;
    Bounds2D computeAABB(double margin = 0.0) const;
};

struct RevoluteJoint2D {
    int bodyA = -1; // -1 means world anchor
    int bodyB = -1;
    Vec2 rA{0.0, 0.0};
    Vec2 rB{0.0, 0.0};

    // PGS / TGS impulse cache
    double lam[2] = {0.0, 0.0};
    double mass[3] = {0.0, 0.0, 0.0}; // 2x2 symmetric inverse effective mass: m00, m11, m01

    // XPBD
    double xl[2] = {0.0, 0.0};

    // AVBD
    double penalty[2] = {1.0, 1.0};
    double al[2] = {0.0, 0.0};
    double C0[2] = {0.0, 0.0};
    bool avbdInit = false;

    // Breakable-joint settings. Defaults keep the joint unbreakable, so legacy
    // scenes and solvers behave exactly as before.
    bool breakable = false;
    double breakForce = 0.0;       // Newtons; breaking is active only if breakable && breakForce > 0
    int breakStepsRequired = 1;    // consecutive steps with lastForce > breakForce before breaking (<1 treated as 1)

    // Breakable-joint runtime state (written by the solvers each step).
    bool broken = false;           // once true the joint is skipped by every solver until reset by the user
    double lastForce = 0.0;        // reaction force magnitude of the last step, Newtons (peak over substeps)
    Vec2 lastForceVec{0.0, 0.0};   // reaction force vector applied to bodyA (world anchor: force on the world), Newtons
    int breakOverSteps = 0;        // current count of consecutive overloaded steps

    bool breakEnabled() const { return breakable && breakForce > 0.0 && !broken; }

    // Raw (unclamped) load ratio lastForce / breakForce; may exceed 1 on the step a joint breaks.
    // Returns 0 when breakForce <= 0 (no threshold configured). For color mapping use
    // clamp(stressRatio(), 0, 1).
    double stressRatio() const { return breakForce > 0.0 ? lastForce / breakForce : 0.0; }

    void anchors(const std::vector<RigidBody2D>& bodies,
                 Vec2& pA, Vec2& pB, Vec2& rAw, Vec2& rBw) const;
    Vec2 error(const std::vector<RigidBody2D>& bodies) const;
};

struct FeatureID {
    uint8_t inEdge1 = 0;
    uint8_t outEdge1 = 0;
    uint8_t inEdge2 = 0;
    uint8_t outEdge2 = 0;

    uint32_t key() const {
        return (static_cast<uint32_t>(inEdge1) << 24) |
               (static_cast<uint32_t>(outEdge1) << 16) |
               (static_cast<uint32_t>(inEdge2) << 8) |
               (static_cast<uint32_t>(outEdge2));
    }
};

struct Contact2D {
    int idxA = -1;
    int idxB = -1;
    Vec2 n{0.0, 0.0};   // Unit normal pointing from B to A
    Vec2 rA{0.0, 0.0};  // Local anchor on A
    Vec2 rB{0.0, 0.0};  // Local anchor on B
    FeatureID feat{};

    // Impulse / XPBD working fields
    double Pn = 0.0;
    double Pt = 0.0;
    double mn = 0.0;
    double mt = 0.0;
    double bias = 0.0;
    double restitutionBias = 0.0;
    double ln = 0.0;
    double lt = 0.0;
    double pA0[3] = {0.0, 0.0, 0.0};
    double pB0[3] = {0.0, 0.0, 0.0};
};

// Reusable 1D Sweep-and-Prune (X-axis) broadphase with zero heap allocation after warm-up.
class Broadphase2D {
public:
    struct Pair {
        int a = -1;
        int b = -1;
        bool operator==(const Pair& o) const { return a == o.a && b == o.b; }
        bool operator<(const Pair& o) const { return a != o.a ? a < o.a : b < o.b; }
    };

    void reserve(size_t maxBodies, size_t maxPairs = 0);

    // Populates pairs() with all overlapping non-(static,static) AABB pairs (a < b).
    void update(const std::vector<RigidBody2D>& bodies, double margin = kContactMargin);

    const std::vector<Pair>& pairs() const { return pairs_; }

    // Reference brute-force AABB overlap query for verification.
    static void queryBruteForce(const std::vector<RigidBody2D>& bodies,
                                double margin,
                                std::vector<Pair>& out);

private:
    struct Proxy {
        int id = -1;
        bool isStatic = false;
        double minX = 0.0;
        double maxX = 0.0;
        double minY = 0.0;
        double maxY = 0.0;
    };

    std::vector<Proxy> proxies_;
    std::vector<Pair> pairs_;
};

// Narrowphase contact generation (zero-alloc append variants + convenience wrappers).
void collideBoxesInto(int idxA, const RigidBody2D& A,
                      int idxB, const RigidBody2D& B,
                      std::vector<Contact2D>& out);

void collideBodiesInto(int idxA, const RigidBody2D& A,
                       int idxB, const RigidBody2D& B,
                       std::vector<Contact2D>& out);

// Box-Box SAT + Sutherland-Hodgman edge clipping (Box2D-lite / AVBD style).
std::vector<Contact2D> collideBoxes(int idxA, const RigidBody2D& A,
                                    int idxB, const RigidBody2D& B);

std::vector<Contact2D> collideBodies(int idxA, const RigidBody2D& A,
                                     int idxB, const RigidBody2D& B);

// Reusable contact generation into caller-owned buffer (uses broadphase if provided).
void generateContactsInto(const std::vector<RigidBody2D>& bodies,
                          const std::vector<std::pair<int, int>>& ignorePairs,
                          std::vector<Contact2D>& out,
                          Broadphase2D* broadphase = nullptr);

std::vector<Contact2D> generateContacts(const std::vector<RigidBody2D>& bodies,
                                        const std::vector<std::pair<int, int>>& ignorePairs);

double contactSeparation(const std::vector<RigidBody2D>& bodies, const Contact2D& c);

double maxPenetration(const std::vector<RigidBody2D>& bodies,
                      const std::vector<std::pair<int, int>>& ignorePairs);

double totalMechanicalEnergy(const std::vector<RigidBody2D>& bodies);

} // namespace mphys
