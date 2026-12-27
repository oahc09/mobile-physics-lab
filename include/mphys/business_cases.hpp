#pragma once

#include "mphys/cloth3d.hpp"
#include "mphys/coupled_scenes.hpp"
#include "mphys/droplet_sph.hpp"
#include "mphys/fluid.hpp"
#include "mphys/math3d.hpp"
#include "mphys/metaball2d.hpp"
#include "mphys/ocean_gerstner.hpp"
#include "mphys/physics_events.hpp"
#include "mphys/spring_chain.hpp"
#include "mphys/theme_rigid2d.hpp"
#include "mphys/ui_spring.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace mphys {

// ============================================================================
// Mobile business cases. Pure simulation (no rendering dependency).
// Each case composes existing mphys solvers behind one mobile input surface.
//
// Coordinates: x right, y up, in metres. Gravity is an acceleration in m/s^2;
// the neutral upright pose is (0, -9.81). Touch points are in the case's own
// XY plane (the water pool maps touch (x, y) onto its (x, z) surface).
// ============================================================================

enum class BusinessCaseKind : int {
    AcrylicQuicksandLiquid = 0,
    SquishyPetGummy = 1,
    ClothRibbonCharm = 2,
    MultiRigidStackFling = 3,
    WaterDropletWaveTouch = 4,
};
constexpr int kBusinessCaseCount = 5;
const char* businessCaseName(BusinessCaseKind kind);

struct BusinessCaseMetrics {
    int frame = 0;
    double time = 0.0;
    bool finite = true;
    double kineticEnergy = 0.0;     // J (per-case mass model)
    double peakKineticEnergy = 0.0;
    double maxSpeed = 0.0;          // m/s
    int outOfBounds = 0;            // worst count of escaped particles / bodies over the run
    int interactionCount = 0;
    uint64_t eventCount = 0;
    Vec2 gravity{0.0, -9.81};

    // Case 1: acrylic quicksand & liquid
    Vec2 liquidCenter{0, 0};
    Vec2 sandCenter{0, 0};
    double sandKineticEnergy = 0.0;
    double liquidKineticEnergy = 0.0;
    double sandSettledFraction = 0.0; // grains resting on the low side of the container
    int liquidCoverage = 0;           // metaball cells inside the liquid iso-surface

    // Case 2: squishy pet / gummy
    double squish = 0.0;              // compressive strain
    double peakSquish = 0.0;
    double minDetF = 1.0;
    double worstMinDetF = 1.0;
    int invertedElements = 0;
    double shapeRecovery = 1.0;
    double volumeRecovery = 1.0;
    double springOffset = 0.0;        // m, largest secondary-spring displacement
    double peakSpringOffset = 0.0;
    int springOvershoots = 0;         // zero crossings of the secondary springs
    bool springsSettled = true;
    double hopHeight = 0.0;           // m, peak rise of the body centre after a hop
    Vec3 bodyCenter{0, 0, 0};

    // Case 3: cloth ribbon & hanging charm
    double ribbonStretch = 0.0;
    double peakRibbonStretch = 0.0;
    double ribbonMeanSpeed = 0.0;
    Vec3 ribbonCentroid{0, 0, 0};
    double charmAngle = 0.0;          // rad, from straight down, positive toward +x
    double expectedCharmAngle = 0.0;  // rad, direction of the applied gravity
    double charmSpeed = 0.0;
    double maxPenetration = 0.0;      // m, worst obstacle penetration over the run
    int obstacleContacts = 0;

    // Case 4: multi-rigid stack & fling
    int bodyCount = 0;
    int awakeCount = 0;
    bool allAsleep = false;
    double jitter = 0.0;              // m, largest body displacement during the last step
    uint64_t collisionEvents = 0;
    double peakCollisionImpulse = 0.0;// N*s
    double peakClosingSpeed = 0.0;    // m/s
    Vec2 flingVelocity{0, 0};         // m/s, velocity imparted by the last release
    int flingBody = -1;

    // Case 5: water droplets, waves & touch
    double waveHeight = 0.0;          // m, current max |deviation| from the mean level
    double peakWaveHeight = 0.0;
    double floatDraft = 0.0;          // m
    double expectedDraft = 0.0;       // m, Archimedes equilibrium
    double floatHeave = 0.0;          // m, body centre height
    double floatPitch = 0.0;          // deg
    double peakFloatTilt = 0.0;       // deg
    Vec2 dropletCenter{0, 0};
    int dropletClusters = 0;
    double waterBias = 0.0;           // m, right-minus-left mean surface height
    double waterVolumeDrift = 0.0;    // relative change of the pool volume
};

// Lightweight read-only geometry for renderers.
enum class BusinessShape : int { Sphere = 0, Box = 1, RoundedBox = 2 };

struct BusinessParticle {
    Vec3 pos{0, 0, 0};
    float radius = 0.02f;
    float glow = 0.0f;   // 0..1 sparkle / speed cue
    int layer = 0;       // case-specific layer id
};

struct BusinessBody {
    BusinessShape shape = BusinessShape::Box;
    Vec3 pos{0, 0, 0};
    Vec3 half{0.1, 0.1, 0.1};
    Quat rot = Quat::identity();
    double angle = 0.0;  // 2D rotation
    int tag = 0;
    bool sleeping = false;
};

struct BusinessMesh {
    std::vector<Vec3> positions;
    std::vector<uint32_t> indices;
    int tag = 0;
};

struct BusinessGrid {
    int cols = 0, rows = 0;
    Vec2 origin{0, 0};
    Vec2 size{1, 1};
    std::vector<float> values; // row-major, row 0 at the bottom
};

struct BusinessCaseSnapshot {
    BusinessCaseKind kind = BusinessCaseKind::AcrylicQuicksandLiquid;
    bool is3D = false;
    Vec3 boundsMin{0, 0, 0};
    Vec3 boundsMax{1, 1, 0};
    double cornerRadius = 0.0;
    std::vector<BusinessParticle> particles;
    std::vector<BusinessBody> bodies;
    std::vector<BusinessMesh> meshes;
    std::vector<std::vector<Vec3>> chains;
    BusinessGrid grid;
    bool touching = false;
    Vec3 touchPoint{0, 0, 0};
    BusinessCaseMetrics metrics;
};

class BusinessCase {
public:
    virtual ~BusinessCase() = default;
    virtual BusinessCaseKind kind() const = 0;
    virtual void reset() = 0;

    void step(double dt = 1.0 / 60.0);
    bool setTiltGravity(double gx, double gy);
    bool shake(double ax, double ay, double az);
    bool touchDown(double x, double y);
    bool touchMove(double x, double y);
    bool touchUp();
    bool poke(double x, double y, double strength = 1.0);
    bool pinch(double x0, double y0, double x1, double y1, double strength = 1.0);
    bool windGust(double wx, double wy, double wz = 0.0);

    const BusinessCaseMetrics& metrics() const { return m_; }
    const PhysicsEventBuffer& events() const { return events_; }
    Vec2 gravity() const { return gravity_; }
    bool touching() const { return touching_; }
    Vec2 touchPoint() const { return touch_; }
    Vec2 pointerVelocity() const { return pointerVel_; }
    virtual uint64_t stateHash() const = 0;
    void snapshot(BusinessCaseSnapshot& out) const;

protected:
    virtual void advance(double dt) = 0;
    virtual void fillSnapshot(BusinessCaseSnapshot& out) const = 0;
    virtual void onTilt() {}
    virtual bool onShake(const Vec3& a) = 0;
    virtual bool onTouchDown(const Vec2& p) = 0;
    virtual void onTouchMove(const Vec2& p) { (void)p; }
    virtual void onTouchUp() {}
    virtual bool onPoke(const Vec2& p, double s) = 0;
    virtual bool onPinch(const Vec2& a, const Vec2& b, double s) = 0;
    virtual bool onWind(const Vec3& w) = 0;

    void resetCommon();
    void emitContact(int a, int b, const Vec3& p, const Vec3& n, double speed, double impulse, double radius);
    void setEnergy(double ke, double vmax);
    // Deviation of the current gravity from the neutral upright pose.
    Vec2 tiltDeviation() const { return gravity_ - Vec2{0.0, -9.81}; }

    BusinessCaseMetrics m_;
    PhysicsEventBuffer events_{64, 64, 256};
    Vec2 gravity_{0.0, -9.81};
    bool touching_ = false;
    Vec2 touch_{0, 0};
    Vec2 touchStart_{0, 0};
    Vec2 lastTouch_{0, 0};
    Vec2 pointerVel_{0, 0};
    double touchTime_ = 0.0;
    double lastDt_ = 1.0 / 60.0;
    Vec3 gust_{0, 0, 0};
    double gustTime_ = 0.0;
    uint32_t shakeCount_ = 0;

private:
    void trackPointer(double dt);
};

// ---------------------------------------------------------------------------
// Case 1: acrylic quicksand & gravity-sensing liquid
// ---------------------------------------------------------------------------
struct AcrylicQuicksandConfig {
    double width = 1.0;
    double height = 1.3;
    double cornerRadius = 0.18;
    int liquidCols = 16;
    int liquidRows = 9;
    int sandGrains = 140;
    double sandDrag = 9.0;          // 1/s, viscous coupling to the liquid
    double sandSettleSpeed = 0.16;  // m/s, terminal settling speed in still liquid
    double liquidDamping = 1.2;     // 1/s
};

struct SandGrain {
    Vec2 pos{0, 0};
    Vec2 vel{0, 0};
    double radius = 0.008;
    double phase = 0.0;
    double density = 1.0; // relative settling factor
    bool settled = false;
};

class AcrylicQuicksandLiquidCase final : public BusinessCase {
public:
    explicit AcrylicQuicksandLiquidCase(const AcrylicQuicksandConfig& cfg = {});
    BusinessCaseKind kind() const override { return BusinessCaseKind::AcrylicQuicksandLiquid; }
    void reset() override;
    uint64_t stateHash() const override;
    const AcrylicQuicksandConfig& config() const { return cfg_; }
    const Fluid2DSim& liquid() const { return *liquid_; }
    const std::vector<SandGrain>& sand() const { return sand_; }
    const MetaballField2D& metaballs() const { return field_; }
    // Signed distance to the inner acrylic wall (negative inside).
    double wallDistance(const Vec2& p, Vec2* normal = nullptr) const;

protected:
    void advance(double dt) override;
    void fillSnapshot(BusinessCaseSnapshot& out) const override;
    bool onShake(const Vec3& a) override;
    bool onTouchDown(const Vec2& p) override;
    void onTouchMove(const Vec2& p) override;
    bool onPoke(const Vec2& p, double s) override;
    bool onPinch(const Vec2& a, const Vec2& b, double s) override;
    bool onWind(const Vec3& w) override;

private:
    bool contain(Vec2& p, Vec2& v, double r, double restitution) const;
    void swirl(const Vec2& c, double radius, double speed);
    void measure();

    AcrylicQuicksandConfig cfg_;
    std::unique_ptr<Fluid2DSim> liquid_;
    std::vector<SandGrain> sand_;
    MetaballField2D field_;
    std::vector<MetaballBlob2D> blobs_;
    // Coarse liquid velocity grid used to couple the sand.
    static constexpr int kGx = 10, kGy = 13;
    std::vector<Vec2> flow_;
    std::vector<double> flowW_;
    double swirlTime_ = 0.0;
    Vec2 swirlAt_{0, 0};
    double swirlSpeed_ = 0.0;
};

// ---------------------------------------------------------------------------
// Case 2: squishy pet / gummy
// ---------------------------------------------------------------------------
struct SquishyPetConfig {
    Vec3 size{0.9, 0.75, 0.8};
    double mass = 2.0;
    double edgeCompliance = 4e-3;
    double volCompliance = 1e-9;
    double damping = 2.5;
    double squishStrain = 0.5;
    int substeps = 8;
    int iterations = 4;
};

enum class SquishyAppendageKind : int { EarLeft = 0, EarRight = 1, CheekLeft = 2, CheekRight = 3, Bobble = 4 };

struct SquishyAppendage {
    SquishyAppendageKind kind = SquishyAppendageKind::EarLeft;
    int anchor = 0;            // softbody vertex
    Vec3 rest{0, 0, 0};        // offset from the anchor
    double radius = 0.08;
    double gain = 1.0;
    UiSpring2D spring;
    Vec3 prevAnchor{0, 0, 0};
    Vec3 prevVel{0, 0, 0};
    double prevSign = 0.0;
};

class SquishyPetGummyCase final : public BusinessCase {
public:
    explicit SquishyPetGummyCase(const SquishyPetConfig& cfg = {});
    BusinessCaseKind kind() const override { return BusinessCaseKind::SquishyPetGummy; }
    void reset() override;
    uint64_t stateHash() const override;
    const SquishyPetConfig& config() const { return cfg_; }
    const RigidSoftCoupler& coupler() const { return c_; }
    const std::vector<SquishyAppendage>& appendages() const { return app_; }
    Vec3 appendagePosition(int i) const;
    void hop(double strength = 1.0);
    void release();
    bool deforming() const { return mode_ != Mode::None; }

protected:
    void advance(double dt) override;
        void fillSnapshot(BusinessCaseSnapshot& out) const override;
    bool onShake(const Vec3& a) override;
    bool onTouchDown(const Vec2& p) override;
    void onTouchMove(const Vec2& p) override;
    void onTouchUp() override;
    bool onPoke(const Vec2& p, double s) override;
    bool onPinch(const Vec2& a, const Vec2& b, double s) override;
    bool onWind(const Vec3& w) override;

private:
    enum class Mode { None, Press, Knead, Drag };
    void startPress(double strain, bool held);
    void startKnead(const Vec2& a, const Vec2& b, double s);
    void placeFinger(int i, const Vec3& p);
    void kickSprings(double vx, double vy);
    void measure();

    SquishyPetConfig cfg_;
    RigidSoftCoupler c_;
    std::vector<SquishyAppendage> app_;
    Mode mode_ = Mode::None;
    double modeTime_ = 0.0;
    double pressStrain_ = 0.5;
    double pressFrom_ = 0.0;
    double restWidth_ = 1.0;
    bool held_ = false;
    double kneadFrom_ = 0.0, kneadTo_ = 0.0, kneadY_ = 0.0;
    Vec3 kneadCenter_{0, 0, 0};
    Vec3 dragFrom_{0, 0, 0};
    Vec3 dragTo_{0, 0, 0};
    double restCenterY_ = 0.0;
    bool hopping_ = false;
};

// ---------------------------------------------------------------------------
// Case 3: cloth ribbon & hanging charm
// ---------------------------------------------------------------------------
struct ClothRibbonConfig {
    int rows = 16;
    int cols = 5;
    double spacing = 0.07;
    double thickness = 0.01;
    int charmLinks = 6;
    double charmLinkLength = 0.09;
    double charmRadius = 0.06;
    int substeps = 5;
    int iterations = 3;
};

class ClothRibbonCharmCase final : public BusinessCase {
public:
    explicit ClothRibbonCharmCase(const ClothRibbonConfig& cfg = {});
    BusinessCaseKind kind() const override { return BusinessCaseKind::ClothRibbonCharm; }
    void reset() override;
    uint64_t stateHash() const override;
    const ClothRibbonConfig& config() const { return cfg_; }
    const Cloth3DSim& ribbon() const { return *ribbon_; }
    const SpringChainSim& charm() const { return *charm_; }
    Vec3 charmMount() const { return mount_; }
    Vec3 charmTip() const { return charm_->positions().back(); }
    Vec3 ribbonCorner() const;
    int frameCollider() const { return frameId_; }
    int pendantCollider() const { return pendantId_; }
    bool draggingCharm() const { return dragCharm_; }
    bool draggingRibbon() const { return dragVertex_ >= 0; }

protected:
    void advance(double dt) override;
    void fillSnapshot(BusinessCaseSnapshot& out) const override;
    bool onShake(const Vec3& a) override;
    bool onTouchDown(const Vec2& p) override;
    void onTouchMove(const Vec2& p) override;
    void onTouchUp() override;
    bool onPoke(const Vec2& p, double s) override;
    bool onPinch(const Vec2& a, const Vec2& b, double s) override;
    bool onWind(const Vec3& w) override;

private:
    Vec3 pushOut(const Vec3& p, double margin, Vec3* n = nullptr) const;
    void ribbonPosition(ParticleSoA& p, float h);
    void ribbonVelocity(ParticleSoA& p, float h);
    void stepCharm(double dt);
    void measure();

    ClothRibbonConfig cfg_;
    std::unique_ptr<Cloth3DSim> ribbon_;
    std::unique_ptr<SpringChainSim> charm_;
    Vec3 mount_{0, 0, 0};
    int frameId_ = -1;
    int pendantId_ = -1;
    int dragVertex_ = -1;
    bool dragCharm_ = false;
    Vec3 dragTarget_{0, 0, 0};
    Vec3 dragAnchor_{0, 0, 0};
    double dragSpan_ = 0.0;
    Vec3 wind_{0, 0, 0};
    double pinchTime_ = 0.0;
};

// ---------------------------------------------------------------------------
// Case 4: multi-rigid collision, stacking & drag-fling
// ---------------------------------------------------------------------------
enum class RigidBadgeKind : uint32_t { Block = 0, Die = 1, Badge = 2, Widget = 3 };

struct MultiRigidConfig {
    double width = 3.6;
    double height = 6.4;
    int stackColumns = 3;
    int stackRows = 4;
    double maxFlingSpeed = 12.0;
};

class MultiRigidStackFlingCase final : public BusinessCase {
public:
    explicit MultiRigidStackFlingCase(const MultiRigidConfig& cfg = {});
    BusinessCaseKind kind() const override { return BusinessCaseKind::MultiRigidStackFling; }
    void reset() override;
    uint64_t stateHash() const override;
    const MultiRigidConfig& config() const { return cfg_; }
    const ThemeRigid2DWorld& world() const { return *world_; }
    const RigidBody2D& body(int id) const;
    int draggedBody() const { return world_->draggedBodyId(); }
    // Release the grabbed body with an explicit velocity (m/s).
    bool fling(double vx, double vy);

protected:
    void advance(double dt) override;
    void fillSnapshot(BusinessCaseSnapshot& out) const override;
    void onTilt() override;
    bool onShake(const Vec3& a) override;
    bool onTouchDown(const Vec2& p) override;
    void onTouchMove(const Vec2& p) override;
    void onTouchUp() override;
    bool onPoke(const Vec2& p, double s) override;
    bool onPinch(const Vec2& a, const Vec2& b, double s) override;
    bool onWind(const Vec3& w) override;

private:
    void addVelocity(int id, const Vec2& dv);
    int nearest(const Vec2& p, double maxDist) const;
    void measure();

    MultiRigidConfig cfg_;
    std::unique_ptr<ThemeRigid2DWorld> world_;
    std::vector<Vec2> prev_;
};

// ---------------------------------------------------------------------------
// Case 5: water droplets, buoyancy, waves & water-surface touch
// ---------------------------------------------------------------------------
struct WaterDropletConfig {
    double poolHalf = 1.5;
    double poolDepth = 0.4;
    int resolution = 41;
    double toyDensity = 450.0;
    Vec3 toyHalf{0.22, 0.12, 0.16};
    double glassWidth = 1.2;
    double glassHeight = 1.6;
    int droplets = 5;
    double rippleAmplitude = 0.1;
};

class WaterDropletWaveTouchCase final : public BusinessCase {
public:
    explicit WaterDropletWaveTouchCase(const WaterDropletConfig& cfg = {});
    BusinessCaseKind kind() const override { return BusinessCaseKind::WaterDropletWaveTouch; }
    void reset() override;
    uint64_t stateHash() const override;
    const WaterDropletConfig& config() const { return cfg_; }
    const OceanLayeredSurface& surface() const { return *surface_; }
    const ShallowWater2D& water() const { return surface_->shallowWater(); }
    const BuoyancyBody& toy() const { return world_->body(0); }
    const DropletSph2D& droplets() const { return *drops_; }
    double surfaceHeight(double x, double z) const;
    void ripple(double x, double z, double strength = 1.0);
    void dropToy(double x, double z, double height = 0.8);

protected:
    void advance(double dt) override;
    void fillSnapshot(BusinessCaseSnapshot& out) const override;
    bool onShake(const Vec3& a) override;
    bool onTouchDown(const Vec2& p) override;
    void onTouchMove(const Vec2& p) override;
    bool onPoke(const Vec2& p, double s) override;
    bool onPinch(const Vec2& a, const Vec2& b, double s) override;
    bool onWind(const Vec3& w) override;

private:
    void inject(double x, double z, double radius, double amp);
    void wake(double x, double z, double radius, const Vec2& vel);
    void stepDroplets(double dt);
    int countClusters() const;
    void measure();

    WaterDropletConfig cfg_;
    std::unique_ptr<OceanLayeredSurface> surface_;
    std::unique_ptr<BuoyancyWorld> world_;
    std::unique_ptr<DropletSph2D> drops_;
    double volume0_ = 0.0;
    double wakeAccum_ = 0.0;
    bool entered_ = false;
};

// ---------------------------------------------------------------------------
// Unified runner
// ---------------------------------------------------------------------------
class BusinessCaseRunner {
public:
    explicit BusinessCaseRunner(BusinessCaseKind kind = BusinessCaseKind::AcrylicQuicksandLiquid);
    void select(BusinessCaseKind kind);
    void adopt(std::unique_ptr<BusinessCase> c);
    void reset() { case_->reset(); }
    void step(double dt = 1.0 / 60.0) { case_->step(dt); }
    void stepFrames(int frames, double dt = 1.0 / 60.0) { for (int i = 0; i < frames; ++i) case_->step(dt); }

    bool setTiltGravity(double gx, double gy) { return case_->setTiltGravity(gx, gy); }
    bool shake(double ax, double ay, double az = 0.0) { return case_->shake(ax, ay, az); }
    bool touchDown(double x, double y) { return case_->touchDown(x, y); }
    bool touchMove(double x, double y) { return case_->touchMove(x, y); }
    bool touchUp() { return case_->touchUp(); }
    bool poke(double x, double y, double strength = 1.0) { return case_->poke(x, y, strength); }
    bool pinch(double x0, double y0, double x1, double y1, double strength = 1.0) { return case_->pinch(x0, y0, x1, y1, strength); }
    bool windGust(double wx, double wy, double wz = 0.0) { return case_->windGust(wx, wy, wz); }

    BusinessCaseKind kind() const { return case_->kind(); }
    const BusinessCaseMetrics& metrics() const { return case_->metrics(); }
    const PhysicsEventBuffer& events() const { return case_->events(); }
    uint64_t stateHash() const { return case_->stateHash(); }
    void snapshot(BusinessCaseSnapshot& out) const { case_->snapshot(out); }
    BusinessCase& current() { return *case_; }
    const BusinessCase& current() const { return *case_; }

    AcrylicQuicksandLiquidCase* acrylic() { return as<AcrylicQuicksandLiquidCase>(BusinessCaseKind::AcrylicQuicksandLiquid); }
    SquishyPetGummyCase* squishy() { return as<SquishyPetGummyCase>(BusinessCaseKind::SquishyPetGummy); }
    ClothRibbonCharmCase* ribbon() { return as<ClothRibbonCharmCase>(BusinessCaseKind::ClothRibbonCharm); }
    MultiRigidStackFlingCase* rigid() { return as<MultiRigidStackFlingCase>(BusinessCaseKind::MultiRigidStackFling); }
    WaterDropletWaveTouchCase* water() { return as<WaterDropletWaveTouchCase>(BusinessCaseKind::WaterDropletWaveTouch); }
    const AcrylicQuicksandLiquidCase* acrylic() const { return as<AcrylicQuicksandLiquidCase>(BusinessCaseKind::AcrylicQuicksandLiquid); }
    const SquishyPetGummyCase* squishy() const { return as<SquishyPetGummyCase>(BusinessCaseKind::SquishyPetGummy); }
    const ClothRibbonCharmCase* ribbon() const { return as<ClothRibbonCharmCase>(BusinessCaseKind::ClothRibbonCharm); }
    const MultiRigidStackFlingCase* rigid() const { return as<MultiRigidStackFlingCase>(BusinessCaseKind::MultiRigidStackFling); }
    const WaterDropletWaveTouchCase* water() const { return as<WaterDropletWaveTouchCase>(BusinessCaseKind::WaterDropletWaveTouch); }

private:
    template <class T> T* as(BusinessCaseKind k) { return kind() == k ? static_cast<T*>(case_.get()) : nullptr; }
    template <class T> const T* as(BusinessCaseKind k) const { return kind() == k ? static_cast<const T*>(case_.get()) : nullptr; }
    std::unique_ptr<BusinessCase> case_;
};

} // namespace mphys
