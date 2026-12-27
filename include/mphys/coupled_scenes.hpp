#pragma once

#include "mphys/cloth3d.hpp"
#include "mphys/math3d.hpp"
#include "mphys/ocean_gerstner.hpp"
#include "mphys/physics_events.hpp"
#include "mphys/rigid3d.hpp"
#include "mphys/sdf_scene.hpp"
#include "mphys/softbody.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mphys {

// ============================================================================
// Coupled interactive scenes. Pure simulation (no rendering dependency).
// Each scene composes existing mphys solvers and adds the coupling terms.
// ============================================================================

enum class CoupledSceneKind : int {
    RigidSoft = 0,
    FluidSolid = 1,
    ClothContact = 2,
    SoftRecovery = 3,
};

const char* coupledSceneName(CoupledSceneKind kind);

enum class CoupledInteractionKind : int {
    Impulse = 0,   // vector = velocity change (m/s) applied to target
    DragBegin = 1, // grab the object nearest to position
    DragMove = 2,  // move the grab point to position
    DragEnd = 3,   // release the grab
    Wind = 4,      // vector = wind velocity (m/s); zero clears it
    Drop = 5,      // drop / relaunch an object above position
};

struct CoupledInteraction {
    CoupledInteractionKind kind = CoupledInteractionKind::Impulse;
    int target = -1;          // object index, -1 = scene default
    Vec3 position{0, 0, 0};
    Vec3 vector{0, 0, 0};
    double strength = 1.0;
};

struct CoupledMetrics {
    int frame = 0;
    double time = 0.0;
    bool finite = true;
    double kineticEnergy = 0.0;     // J
    double potentialEnergy = 0.0;   // J, gravitational
    double peakKineticEnergy = 0.0;
    double maxSpeed = 0.0;          // m/s
    double maxPenetration = 0.0;    // m, worst over the whole run
    int activeContacts = 0;
    int interactionCount = 0;
    uint64_t eventCount = 0;

    // Rigid-soft
    double couplingImpulse = 0.0;   // N*s, accumulated normal impulse exchanged
    double softCompression = 0.0;   // 1 - height / restHeight
    double peakSoftCompression = 0.0;
    double rigidRebound = 0.0;      // m, rise of the primary rigid body after its lowest point
    double rigidReboundSpeed = 0.0; // m/s, peak upward speed after first contact

    // Fluid-solid
    double displacedVolume = 0.0;   // m^3
    double fluidWaveAmplitude = 0.0;// m
    double peakWaveAmplitude = 0.0;
    double fluidMaxSpeed = 0.0;     // m/s
    double peakFluidSpeed = 0.0;
    int splashCount = 0;

    // Cloth
    double clothStretch = 0.0;
    double peakClothStretch = 0.0;
    double clothMeanSpeed = 0.0;
    Vec3 clothCentroid{0, 0, 0};

    // Softbody shape
    double minDetF = 1.0;
    double worstMinDetF = 1.0;
    double volumeRatio = 1.0;
    double shapeRecovery = 1.0;     // 1 - RMS rest-shape error / rest size
    double volumeRecovery = 1.0;    // 1 - |volumeRatio - 1|
    double strain = 0.0;            // compressive height strain
    double peakStrain = 0.0;
    int invertedElements = 0;
};

// Base interface shared by the four scenes.
class CoupledScene {
public:
    virtual ~CoupledScene() = default;
    virtual CoupledSceneKind kind() const = 0;
    virtual void reset() = 0;
    void step(double dt = 1.0 / 60.0);
    bool interact(const CoupledInteraction& in);
    const CoupledMetrics& metrics() const { return m_; }
    const PhysicsEventBuffer& events() const { return events_; }
    Vec3 wind() const { return wind_; }
    bool dragging() const { return dragActive_; }
    Vec3 dragTarget() const { return dragTarget_; }
    // FNV-1a hash of the raw simulation state (determinism checks).
    virtual uint64_t stateHash() const = 0;

protected:
    virtual void advance(double dt) = 0;
    virtual bool onImpulse(const CoupledInteraction& in) = 0;
    // Return true and set dragTarget_ to the grabbed anchor.
    virtual bool onDragBegin(const Vec3& p) = 0;
    virtual void onDragEnd() = 0;
    virtual bool onDrop(const CoupledInteraction& in) = 0;
    virtual void onWind() {}
    void resetCommon();
    void emitContact(int a, int b, const Vec3& p, const Vec3& n, double speed, double impulse, double radius);

    CoupledMetrics m_;
    PhysicsEventBuffer events_{64, 8, 8};
    Vec3 wind_{0, 0, 0};
    bool dragActive_ = false;
    Vec3 dragTarget_{0, 0, 0};
};

// ---------------------------------------------------------------------------
// Shared rigid <-> XPBD softbody coupling
// ---------------------------------------------------------------------------
enum class CoupledShape : int { Sphere = 0, Box = 1 };

struct CoupledRigid {
    RigidBody3D body;
    CoupledShape shape = CoupledShape::Sphere;
    double radius = 0.2;
    bool kinematic = false;
    bool enabled = true;
    bool touching = false;
    double contactImpulse = 0.0;
    Vec3 prevPos{0, 0, 0};
    Quat prevRot = Quat::identity();
    Vec3 kinTarget{0, 0, 0};   // kinematic bodies travel here over the next step
    Vec3 kinStart{0, 0, 0};
};

// Build a box-shaped tetrahedral mesh of the given extents, resting on origin.y.
TetMesh3D makeCoupledTetBox(int nx, int ny, int nz, const Vec3& extents, const Vec3& origin, double totalMass);

// Signed distance from p to a coupled rigid's surface; n is the outward normal.
double coupledRigidDistance(const CoupledRigid& r, const Vec3& p, Vec3* n = nullptr);

// Rest-shape recovery in [0, 1] after removing translation and rotation.
double softShapeRecovery(const TetMesh3D& mesh, const std::vector<Vec3>& pos);

class RigidSoftCoupler {
public:
    void build(const TetMesh3D& mesh, double edgeCompliance, double volCompliance, double floorY);
    void step(double dt, int substeps, int iterations, double gravityY);

    XPBDTetSoftBody& soft() { return *soft_; }
    const XPBDTetSoftBody& soft() const { return *soft_; }
    std::vector<CoupledRigid> rigids;
    std::vector<int> surface; // outward-oriented surface triangles

    double friction = 0.6;
    double floorFriction = 0.8;
    double floorY = 0.0;
    bool floorEnabled = true;
    double boundsHalf = 0.0;       // > 0: rigid bodies are kept inside |x|,|z| <= boundsHalf
    double softDamping = 0.0;      // 1/s, damps soft velocity relative to its mean
    double softDrag = 0.0;         // 1/s, damps all soft velocity
    double maxSoftSpeed = 0.0;     // > 0: clamp soft vertex speed
    double rigidDamping = 0.0;     // 1/s
    double minDetGuard = 0.0;      // > 0: restore tets whose detF falls below this
    double maxRigidSpeed = 8.0;
    Vec3 wind{0, 0, 0};
    double windDrag = 0.0;         // 1/s

    // Compliant grab of a cluster of soft vertices.
    void grabSoft(const Vec3& p, double radius);
    void releaseGrab();
    // Hold the bottom layer in place (used while pinching / stretching).
    void setBaseAnchored(bool on);
    bool grabbing() const { return !grab_.empty() || grabRigid_ >= 0; }
    void grabRigidBody(int i);
    Vec3 grabTarget{0, 0, 0};
    double grabStiffness = 0.15;   // fraction of the remaining offset removed per substep

    int lastContacts = 0;
    double lastPenetration = 0.0;
    double totalImpulse = 0.0;
    struct Begin { int rigid; Vec3 p; Vec3 n; double speed; double impulse; };
    std::vector<Begin> begins;

    double height() const;
    // Largest downward displacement of the top surface relative to the body's mean height.
    double indentation() const;
    double restHeight() const { return restHeight_; }
    Vec3 softCenter() const;
    Vec3 softMomentum() const;
    double softMass() const;

private:
    void couple(std::vector<Vec3>& pos, const std::vector<Vec3>& prev, double h, bool last);
    void beginSubstep(std::vector<Vec3>& pos, const std::vector<Vec3>& prev, double h);
    void solveContacts(std::vector<Vec3>& pos, const std::vector<Vec3>& prev, double h);
    void contact(CoupledRigid& r, std::vector<Vec3>& pos, const std::vector<Vec3>& prev,
                 const int* ids, const double* w, int count, const Vec3& n, double depth, double h);
    void resolveRigidWorld();
    void guardInversion(std::vector<Vec3>& pos);

    std::unique_ptr<XPBDTetSoftBody> soft_;
    std::vector<int> surfaceVerts_;
    std::vector<int> topVerts_;
    std::vector<double> baseInvMass_;
    std::vector<std::pair<int, int>> surfaceEdges_;
    struct Grab { int v; Vec3 offset; };
    std::vector<Grab> grab_;
    int grabRigid_ = -1;
    double restHeight_ = 1.0;
    double gravity_ = -9.81;
    double skin_ = 0.004;
    std::vector<uint8_t> wasTouching_;
    int subIndex_ = 0;
    int subCount_ = 1;
    bool inSubstep_ = false;
    bool lastPass_ = true;
};

// ---------------------------------------------------------------------------
// Scene A: rigid-soft coupling
// ---------------------------------------------------------------------------
struct RigidSoftConfig {
    double gravityY = -9.81;
    bool floor = true;
    bool damping = true;
    bool includeBox = true;
    double sphereMass = 1.2;
    double sphereRadius = 0.22;
    double dropHeight = 0.7;       // gap between sphere bottom and cushion top
    double initialSpeed = 0.0;     // extra downward speed
    double softMass = 3.0;
    double edgeCompliance = 3e-2;
    double volCompliance = 2e-6;
    int substeps = 8;
    int iterations = 3;
};

class RigidSoftScene final : public CoupledScene {
public:
    explicit RigidSoftScene(const RigidSoftConfig& cfg = {});
    CoupledSceneKind kind() const override { return CoupledSceneKind::RigidSoft; }
    void reset() override;
    uint64_t stateHash() const override;
    RigidSoftCoupler& coupler() { return c_; }
    const RigidSoftCoupler& coupler() const { return c_; }
    const RigidSoftConfig& config() const { return cfg_; }
    Vec3 totalMomentum() const;

protected:
    void advance(double dt) override;
    bool onImpulse(const CoupledInteraction& in) override;
    bool onDragBegin(const Vec3& p) override;
    void onDragEnd() override;
    bool onDrop(const CoupledInteraction& in) override;

private:
    RigidSoftConfig cfg_;
    RigidSoftCoupler c_;
    bool contacted_ = false;
    double lowest_ = 1e9;
    int drops_ = 0;
};

// ---------------------------------------------------------------------------
// Scene B: fluid-solid coupling
// ---------------------------------------------------------------------------
struct FluidSolidConfig {
    double fluidDensity = 1000.0;
    double corkDensity = 250.0;
    double boatDensity = 550.0;
    double stoneDensity = 2400.0;
    double swellAmplitude = 0.06;
    double linearDrag = 1.5;
    double quadraticDrag = 0.8;
    double tankHalf = 2.0;
    double tankDepth = 1.6;
    bool displacement = true;
    bool onlyCork = false;
    int tracers = 160;
    int substeps = 2;
};

struct FluidSolidBody {
    std::string name;
    double density = 500.0;
    double volume = 0.0;
    double displaced = 0.0;
    bool entered = false;
    double fluidDensity = 1000.0;
    double expectedDraft() const;  // fraction of height submerged at equilibrium
};

struct FluidTracer {
    Vec3 pos{0, 0, 0};
    Vec3 vel{0, 0, 0};
    double life = 0.0; // > 0 for splash droplets
};

class FluidSolidScene final : public CoupledScene {
public:
    explicit FluidSolidScene(const FluidSolidConfig& cfg = {});
    CoupledSceneKind kind() const override { return CoupledSceneKind::FluidSolid; }
    void reset() override;
    uint64_t stateHash() const override;

    const OceanLayeredSurface& surface() const { return *surface_; }
    const BuoyancyWorld& world() const { return *world_; }
    BuoyancyWorld& world() { return *world_; }
    const std::vector<FluidSolidBody>& solids() const { return solids_; }
    const std::vector<FluidTracer>& tracers() const { return tracers_; }
    const std::vector<FluidTracer>& splashes() const { return splashes_; }
    const FluidSolidConfig& config() const { return cfg_; }
    double surfaceHeight(double x, double z) const;
    // Submerged depth of body i below the local surface, in metres.
    double draft(int i) const;
    int addSolid(const std::string& name, const Vec3& half, double density, const Vec3& pos);

protected:
    void advance(double dt) override;
    bool onImpulse(const CoupledInteraction& in) override;
    bool onDragBegin(const Vec3& p) override;
    void onDragEnd() override;
    bool onDrop(const CoupledInteraction& in) override;

private:
    void displace(const Vec3& p, double radius, double dVolume);
    void pushFlow(const Vec3& p, double radius, const Vec3& momentum);
    void splash(int i, double speed);

    FluidSolidConfig cfg_;
    std::unique_ptr<OceanLayeredSurface> surface_;
    std::unique_ptr<BuoyancyWorld> world_;
    std::vector<FluidSolidBody> solids_;
    std::vector<FluidTracer> tracers_;
    std::vector<FluidTracer> splashes_;
    int dragBody_ = -1;
    int drops_ = 0;
};

// ---------------------------------------------------------------------------
// Scene C: cloth contact
// ---------------------------------------------------------------------------
enum class ClothContactLayout : int {
    Showcase = 0,  // sphere + capsule + moving rotating box + SDF obstacle
    Ramp = 1,      // tilted static plane (friction check)
    Conveyor = 2,  // translating platform (moving-obstacle friction check)
};

struct ClothContactConfig {
    ClothContactLayout layout = ClothContactLayout::Showcase;
    int resolution = 14;
    double spacing = 0.08;
    double friction = 0.7;
    double thickness = 0.01;
    double rampDeg = 18.0;
    double conveyorSpeed = 0.6;
    bool moving = true;
    int substeps = 6;
    int iterations = 3;
};

class ClothContactScene final : public CoupledScene {
public:
    explicit ClothContactScene(const ClothContactConfig& cfg = {});
    CoupledSceneKind kind() const override { return CoupledSceneKind::ClothContact; }
    void reset() override;
    uint64_t stateHash() const override;

    const Cloth3DSim& cloth() const { return *cloth_; }
    const SdfScene& sdf() const { return sdf_; }
    bool hasSdf() const { return sdfRoot_ >= 0; }
    const RigidBody3D& mover() const { return mover_; }
    const ClothContactConfig& config() const { return cfg_; }
    void setFriction(double mu);
    void setMoving(bool on) { moving_ = on; }
    bool moving() const { return moving_; }
    int moverCollider() const { return moverId_; }
    double minClearance() const;

protected:
    void advance(double dt) override;
    bool onImpulse(const CoupledInteraction& in) override;
    bool onDragBegin(const Vec3& p) override;
    void onDragEnd() override;
    bool onDrop(const CoupledInteraction& in) override;
    void onWind() override;

private:
    void sdfPosition(ParticleSoA& p, float alpha, float h);
    void sdfVelocity(ParticleSoA& p, float h);
    Vec3 clampOutside(const Vec3& p) const;

    ClothContactConfig cfg_;
    std::unique_ptr<Cloth3DSim> cloth_;
    SdfScene sdf_;
    int sdfRoot_ = -1;
    int sdfNode_ = -1;
    Vec3 sdfPrev_{0, 0, 0};
    Vec3 sdfNext_{0, 0, 0};
    std::vector<Vec3> sdfN_;
    std::vector<uint8_t> sdfHit_;
    RigidBody3D mover_;
    int moverId_ = -1;
    int dropId_ = -1;
    Vec3 dropPos_{0, 0, 0};
    Vec3 dropVel_{0, 0, 0};
    double dropRadius_ = 0.16;
    bool dropActive_ = false;
    bool dropPending_ = false;
    int dragVertex_ = -1;
    bool moving_ = true;
    double phase_ = 0.0;
    double mu_ = 0.7;
    double moverKick_ = 0.0;
    Vec3 moverOffset_{0, 0, 0};
};

// ---------------------------------------------------------------------------
// Scene D: softbody recovery
// ---------------------------------------------------------------------------
struct SoftRecoveryConfig {
    double targetStrain = 0.5;
    double pressTime = 0.6;     // s to reach target strain
    double holdTime = 0.3;
    bool autoPress = true;
    double edgeCompliance = 4e-3;
    double volCompliance = 1e-9;
    double damping = 3.0;       // 1/s
    double softMass = 2.0;
    int substeps = 8;
    int iterations = 4;
};

enum class RecoveryPhase : int { Idle = 0, Pressing = 1, Holding = 2, Recovering = 3, Releasing = 4 };

class SoftRecoveryScene final : public CoupledScene {
public:
    explicit SoftRecoveryScene(const SoftRecoveryConfig& cfg = {});
    CoupledSceneKind kind() const override { return CoupledSceneKind::SoftRecovery; }
    void reset() override;
    uint64_t stateHash() const override;

    RigidSoftCoupler& coupler() { return c_; }
    const RigidSoftCoupler& coupler() const { return c_; }
    const SoftRecoveryConfig& config() const { return cfg_; }
    RecoveryPhase phase() const { return phase_; }
    void startPress(double strain = -1.0);
    void releasePress();

protected:
    void advance(double dt) override;
    bool onImpulse(const CoupledInteraction& in) override;
    bool onDragBegin(const Vec3& p) override;
    void onDragEnd() override;
    bool onDrop(const CoupledInteraction& in) override;

private:
    SoftRecoveryConfig cfg_;
    RigidSoftCoupler c_;
    RecoveryPhase phase_ = RecoveryPhase::Idle;
    double phaseTime_ = 0.0;
    double pressStrain_ = 0.5;
    double pressStart_ = 0.0;
    double pressDuration_ = 0.6;
};

// ---------------------------------------------------------------------------
// Unified runner
// ---------------------------------------------------------------------------
class CoupledSceneRunner {
public:
    explicit CoupledSceneRunner(CoupledSceneKind kind = CoupledSceneKind::RigidSoft);
    void select(CoupledSceneKind kind);
    void adopt(std::unique_ptr<CoupledScene> scene);
    void reset();
    void step(double dt = 1.0 / 60.0);
    void stepFrames(int frames, double dt = 1.0 / 60.0);

    bool interact(const CoupledInteraction& in);
    bool impulse(const Vec3& dv, int target = -1);
    bool beginDrag(const Vec3& p);
    bool moveDrag(const Vec3& p);
    bool endDrag();
    bool setWind(const Vec3& w);
    bool drop(const Vec3& p, double strength = 1.0);

    CoupledSceneKind kind() const { return scene_->kind(); }
    const CoupledMetrics& metrics() const { return scene_->metrics(); }
    CoupledScene& scene() { return *scene_; }
    const CoupledScene& scene() const { return *scene_; }
    RigidSoftScene* rigidSoft() { return kind() == CoupledSceneKind::RigidSoft ? static_cast<RigidSoftScene*>(scene_.get()) : nullptr; }
    FluidSolidScene* fluidSolid() { return kind() == CoupledSceneKind::FluidSolid ? static_cast<FluidSolidScene*>(scene_.get()) : nullptr; }
    ClothContactScene* clothContact() { return kind() == CoupledSceneKind::ClothContact ? static_cast<ClothContactScene*>(scene_.get()) : nullptr; }
    SoftRecoveryScene* softRecovery() { return kind() == CoupledSceneKind::SoftRecovery ? static_cast<SoftRecoveryScene*>(scene_.get()) : nullptr; }
    const RigidSoftScene* rigidSoft() const { return kind() == CoupledSceneKind::RigidSoft ? static_cast<const RigidSoftScene*>(scene_.get()) : nullptr; }
    const FluidSolidScene* fluidSolid() const { return kind() == CoupledSceneKind::FluidSolid ? static_cast<const FluidSolidScene*>(scene_.get()) : nullptr; }
    const ClothContactScene* clothContact() const { return kind() == CoupledSceneKind::ClothContact ? static_cast<const ClothContactScene*>(scene_.get()) : nullptr; }
    const SoftRecoveryScene* softRecovery() const { return kind() == CoupledSceneKind::SoftRecovery ? static_cast<const SoftRecoveryScene*>(scene_.get()) : nullptr; }
    uint64_t stateHash() const { return scene_->stateHash(); }

    // Recorded interactions, replayable on a fresh scene of the same kind.
    struct Logged { int frame; CoupledInteraction in; };
    const std::vector<Logged>& log() const { return log_; }
    void clearLog() { log_.clear(); }

private:
    std::unique_ptr<CoupledScene> scene_;
    std::vector<Logged> log_;
};

} // namespace mphys
