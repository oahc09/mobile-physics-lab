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

struct RigidBody2D {
    double x = 0.0;
    double y = 0.0;
    double th = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double w = 0.0;
    double hx = 0.5;
    double hy = 0.5;
    double m = 1.0;
    double I = 1.0;
    double im = 1.0;
    double iI = 1.0;
    bool isStatic = false;

    // AVBD helper state
    double pvy = 0.0;
    double iniX = 0.0;
    double iniY = 0.0;
    double iniTh = 0.0;

    static RigidBody2D makeBox(double sx, double sy, double density,
                               double x, double y, double th = 0.0);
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
               static_cast<uint32_t>(outEdge2);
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
    double ln = 0.0;
    double lt = 0.0;
    double pA0[3] = {0.0, 0.0, 0.0};
    double pB0[3] = {0.0, 0.0, 0.0};
};

// Box-Box SAT + Sutherland-Hodgman edge clipping (Box2D-lite / AVBD style).
std::vector<Contact2D> collideBoxes(int idxA, const RigidBody2D& A,
                                    int idxB, const RigidBody2D& B);

std::vector<Contact2D> generateContacts(const std::vector<RigidBody2D>& bodies,
                                        const std::vector<std::pair<int, int>>& ignorePairs);

double contactSeparation(const std::vector<RigidBody2D>& bodies, const Contact2D& c);
double maxPenetration(const std::vector<RigidBody2D>& bodies,
                      const std::vector<std::pair<int, int>>& ignorePairs);
double totalMechanicalEnergy(const std::vector<RigidBody2D>& bodies);

} // namespace mphys
