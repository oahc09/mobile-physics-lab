#pragma once

#include "mphys/math3d.hpp"
#include <cstdint>
#include <string>
#include <memory>
#include <vector>

namespace mphys {

struct RigidBody3D {
    Vec3 pos{0.0, 0.0, 0.0};
    Quat rot = Quat::identity();
    Vec3 vel{0.0, 0.0, 0.0};
    Vec3 omega{0.0, 0.0, 0.0};

    Vec3 halfExtents{0.5, 0.5, 0.5};
    double mass = 1.0;
    double invMass = 1.0;
    Vec3 inertiaBody{1.0, 1.0, 1.0};
    Vec3 invInertiaBody{1.0, 1.0, 1.0};
    bool isStatic = false;

    // AVBD helper state
    double pvy = 0.0;
    Vec3 iniPos{0.0, 0.0, 0.0};
    Quat iniRot = Quat::identity();

    static RigidBody3D makeBox(double sx, double sy, double sz, double density,
                               const Vec3& pos, const Quat& rot = Quat::identity());

    Mat3 invInertiaWorld() const {
        return isStatic ? Mat3::diagonal(0, 0, 0) : worldInvInertia(rot, invInertiaBody);
    }

    Mat3 inertiaWorld() const {
        return worldInvInertia(rot, inertiaBody);
    }

    // Integrate free-body rotation (Euler's gyroscopic equation, no external torque) via RK2.
    void stepFreeRotation(double dt);
};

struct Contact3D {
    int idxA = -1;
    int idxB = -1;
    Vec3 n{0.0, 1.0, 0.0};   // Unit normal pointing from B to A
    Vec3 rA{0.0, 0.0, 0.0};  // Local anchor on A
    Vec3 rB{0.0, 0.0, 0.0};  // Local anchor on B
    uint64_t featKey = 0;

    // Working fields
    double Pn = 0.0;
    double Pt1 = 0.0;
    double Pt2 = 0.0;
    double ln = 0.0;
};

enum class Solver3DType {
    TGS,
    XPBD,
    AVBD
};

struct Stack3DBenchResult {
    std::string solverName;
    double maxPen = 0.0;
    double topDrop = 0.0;
    double maxTiltDeg = 0.0;
    double maxQuatNormErr = 0.0;
    bool collapsed = false;
    double avgFrameMicros = 0.0;
};

std::vector<Contact3D> generateContacts3D(const std::vector<RigidBody3D>& bodies);
double contactSeparation3D(const std::vector<RigidBody3D>& bodies, const Contact3D& c);
double maxPenetration3D(const std::vector<RigidBody3D>& bodies);

std::vector<RigidBody3D> makeStack3DScene(int layers, double heavyTopRatio);

// Stateful per-frame 3D solver stepper (pure algorithm, zero rendering deps).
class Solver3DStepper {
public:
    Solver3DStepper(Solver3DType type, int substeps = 4, int iters = 2);
    ~Solver3DStepper();
    Solver3DStepper(Solver3DStepper&&) noexcept;
    Solver3DStepper& operator=(Solver3DStepper&&) noexcept;

    void step(std::vector<RigidBody3D>& bodies, double dt);
    void reset();
    Solver3DType type() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

Stack3DBenchResult runStack3DBench(Solver3DType type, int layers, double heavyTopRatio,
                                   int frames = 150, double dt = 1.0 / 60.0);

} // namespace mphys
