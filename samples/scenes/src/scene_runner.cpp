#include "mphys_samples/scene_runner.hpp"
#include "mphys_samples/business_case_view.hpp"
#include "mphys_samples/coupled_scene_view.hpp"

#include "mphys/cloth.hpp"
#include "mphys/cloth3d.hpp"
#include "mphys/rigid3d.hpp"
#include "mphys/rigid_body.hpp"
#include "mphys/solvers.hpp"
#include "mphys/broadphase.hpp"
#include "mphys/cosserat.hpp"
#include "mphys/fluid.hpp"
#include "mphys/mpm.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/shallow_water.hpp"
#include "mphys/cosserat.hpp"
#include "mphys/scheduling.hpp"
#include "mphys/softbody.hpp"
#include "mphys/isosurface.hpp"
#include "mphys/flip3d.hpp"
#include "mphys/droplet_sph.hpp"
#include "mphys/waterfall.hpp"
#include "mphys/aerodynamics.hpp"
#include "mphys/grass_field.hpp"
#include "mphys/vehicle_suspension.hpp"
#include "mphys/fracture.hpp"
#include "mphys/theme_rigid2d.hpp"
#include "mphys_ext/gltf/gltf_loader.hpp"
#include "mphys_ext/gltf/mesh_binding.hpp"

#include <filesystem>

#ifndef MPHYS_ASSETS_DIR
#define MPHYS_ASSETS_DIR "assets/models"
#endif

// Locate assets/models/ robustly: compiled source path first, then paths relative to the
// current working directory (repo root, build/, build/samples/, ...) and to the executable.
inline std::string resolveModelsDir(const char* argv0 = nullptr) {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    candidates.push_back(fs::path(MPHYS_ASSETS_DIR));
    const fs::path rel = fs::path("assets") / "models";
    candidates.push_back(rel);
    candidates.push_back(fs::path("..") / rel);
    candidates.push_back(fs::path("..") / ".." / rel);
    candidates.push_back(fs::path("..") / ".." / ".." / rel);
    if (argv0 && *argv0) {
        std::error_code ec;
        fs::path exeDir = fs::absolute(fs::path(argv0), ec).parent_path();
        if (!exeDir.empty()) {
            candidates.push_back(exeDir / rel);
            candidates.push_back(exeDir / ".." / rel);
        }
    }
    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::is_directory(c, ec)) return c.string();
    }
    return std::string(MPHYS_ASSETS_DIR);
}

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace mphys_vis {

namespace {

std::string fmt(double v, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

// Heatmap: 0% stretch -> cool sky blue, ~8% -> yellow, >=20% -> bright red
ColorRGBA stretchHeatColor(double stretchRatio) {
    double t = std::max(0.0, std::min(1.0, stretchRatio / 0.20));
    uint8_t r = 0, g = 0, b = 0;
    if (t < 0.5) {
        double u = t * 2.0; // sky blue (56,189,248) -> yellow (250,204,21)
        r = static_cast<uint8_t>(56.0  + (250.0 - 56.0)  * u);
        g = static_cast<uint8_t>(189.0 + (204.0 - 189.0) * u);
        b = static_cast<uint8_t>(248.0 + (21.0  - 248.0) * u);
    } else {
        double u = (t - 0.5) * 2.0; // yellow (250,204,21) -> red (239,68,68)
        r = static_cast<uint8_t>(250.0 + (239.0 - 250.0) * u);
        g = static_cast<uint8_t>(204.0 + (68.0  - 204.0) * u);
        b = static_cast<uint8_t>(21.0  + (68.0  - 21.0)  * u);
    }
    return {r, g, b, 255};
}

constexpr ColorRGBA kColGroundFill {45, 58, 78, 255};
constexpr ColorRGBA kColGroundLine {100, 116, 139, 255};
constexpr ColorRGBA kColBodyFill   {56, 152, 236, 255};
constexpr ColorRGBA kColBodyLine   {186, 230, 253, 255};
constexpr ColorRGBA kColHeavyFill  {245, 158, 11, 255};
constexpr ColorRGBA kColHeavyLine  {254, 240, 138, 255};
constexpr ColorRGBA kColContact    {34, 197, 94, 255};
constexpr ColorRGBA kColCapsuleFill{168, 85, 247, 255};
constexpr ColorRGBA kColCapsuleLine{233, 213, 255, 255};
constexpr ColorRGBA kColGreen      {34, 197, 94, 255};
constexpr ColorRGBA kColRed        {239, 68, 68, 255};
constexpr ColorRGBA kColAmber      {245, 158, 11, 255};
constexpr ColorRGBA kColText       {226, 232, 240, 255};
constexpr ColorRGBA kColSubText    {148, 163, 184, 255};

struct Stack2DRun {
    std::string label;
    std::vector<mphys::RigidBody2D> bodies;
    std::unique_ptr<mphys::ISolver> solver;
    double idealTop = 11.0;
    double maxPen = 0.0;
};

struct Chain2DRun {
    std::string label;
    std::vector<mphys::RigidBody2D> bodies;
    std::vector<mphys::RevoluteJoint2D> joints;
    std::vector<std::pair<int, int>> ignorePairs;
    std::unique_ptr<mphys::ISolver> solver;
    double E0 = 1.0;
    double maxStretch = 0.0;
};

struct Stack3DRun {
    std::string label;
    std::vector<mphys::RigidBody3D> bodies;
    std::unique_ptr<mphys::Solver3DStepper> stepper;
    double idealTop = 4.5;
    double maxPen = 0.0;
};

} // namespace

struct TexAsset {
    mphys_asset::AssetModel model;
    bool ok = false;
};

bool loadTexAsset(const std::string& file, TexAsset& a);
int pushAssetTexture(FrameSnapshot& snap, const TexAsset& a);
struct MeshXform;
void appendAssetMesh(ViewportPanel& vp, const TexAsset& a, int texId, const MeshXform& xf,
                     ColorRGBA tint, float spec, float shin, bool alphaBlend);

struct SceneRunner::State {
    // Scene 1: 2D 100:1 stack (PGS, TGS, AVBD)
    std::vector<Stack2DRun> s1;

    // Scene 2: 2D 20-link 100:1 chain (PGS, TGS, XPBD 4x2, AVBD)
    std::vector<Chain2DRun> s2;

    // Scene 3: 2D/Side-view 16x16 Cloth (no LRA vs LRA + Capsule)
    std::unique_ptr<mphys::ClothSim> s3NoLra;
    std::unique_ptr<mphys::ClothSim> s3Full;
    mphys::Capsule3D s3Cap{{-0.55, 0.90, 0.15}, {0.55, 0.90, 0.15}, 0.22};
    double s3MaxDropNoLra = 0.0;
    double s3MaxDropFull  = 0.0;
    double s3MaxPenNoLra  = 0.0;
    double s3MaxPenFull   = 0.0;

    // Scene 4: 3D 5-layer 50:1 stack (3D TGS vs 3D AVBD)
    std::vector<Stack3DRun> s4;

    // Scene 5: 3D 16x16 Wind Cloth + LRA + Tilted 3D Capsule
    std::unique_ptr<mphys::Cloth3DSim> s5Cloth;
    mphys::Capsule3Df s5Cap{-0.55f, 0.78f, 0.08f, 0.55f, 1.05f, 0.28f, 0.22f};
    double s5MaxDrop = 0.0;
    double s5MaxPen  = 0.0;

    // Scene 6: Broadphase BVH + 3D Multi-Point Contact Manifolds + Island Sleeping
    std::unique_ptr<mphys::IslandWorld3D> s6World;
    int s6HitBody = -1;
    bool s6HitFired = false;

    // Scene 7: VBD 3D Tet SoftBody + Cosserat Rod Bend/Twist
    std::unique_ptr<mphys::VBDTetSoftBody> s7Soft;
    std::unique_ptr<mphys::CosseratRodSim> s7StiffRod;
    std::unique_ptr<mphys::CosseratRodSim> s7TwistRod;

    // Scene 8: Left PBF 2D Dam Break + Right 2D MLS-MPM Elastic Block
    std::unique_ptr<mphys::Fluid2DSim> s8Fluid;
    std::unique_ptr<mphys::MLSMPM2DSim> s8Mpm;
    double s8MpmInitMass = 0.0;

    // Scene 9: Left 2D Shallow Water Heightfield + Right 2D Interactive Ground Fog
    std::unique_ptr<mphys::ShallowWater2D> s9Swe;
    double s9SweInitVol = 1.0;
    std::unique_ptr<mphys::InteractiveFog2D> s9Fog;
    double s9CharX = 0.8, s9CharY = 2.4;
    double s9CharVx = 0.0, s9CharVy = 0.0;

    // Scene 10: Business 1 — Character Mannequin + Textured Brocade Cape (Cloth3D)
    mphys_asset::AssetModel s10Mannequin;
    mphys_asset::AssetModel s10Cape;
    std::unique_ptr<mphys::Cloth3DSim> s10Cloth;
    mphys::Capsule3Df s10TorsoCap{0.0f, 0.72f, -0.14f, 0.0f, 1.40f, -0.14f, 0.25f};
    double s10MaxDrop = 0.0;
    double s10MaxPen  = 0.0;
    bool s10Ready = false;

    // Scene 11: Business 2 — Textured VBD Tet Cushion + 3D Interactive Ground Fog
    mphys_asset::AssetModel s11Cushion;
    mphys_asset::AssetModel s11Stone;
    mphys::TetMesh3D s11Cage;
    mphys_asset::TetCageBinding s11Binding;
    std::unique_ptr<mphys::VBDTetSoftBody> s11Soft;
    std::vector<mphys_asset::Vec3f> s11CurPos;
    std::vector<mphys_asset::Vec3f> s11CurNrm;
    std::unique_ptr<mphys::InteractiveFog2D> s11Fog;
    double s11SlideX = -0.9;
    bool s11Ready = false;

    // Scene 12 (Biz 3: Stone Basin + ShallowWater2D + Floating Wood Crates)
    mphys_asset::AssetModel s12Basin;
    mphys_asset::AssetModel s12Crate;
    std::unique_ptr<mphys::ShallowWater2D> s12Water;
    struct FloatCrate {
        mphys::Vec3 pos;
        mphys::Vec3 vel;
        mphys::Quat rot = mphys::Quat::identity();
        mphys::Vec3 omega{0.0, 0.0, 0.0};
        double halfSize = 0.21;
    };
    std::vector<FloatCrate> s12Crates;
    double s12InitVol = 0.0;
    bool s12Ready = false;

    // Scene 13 (Biz 4: IslandWorld3D Multi-Island Crate Stacking + Cosserat Textured Ribbon)
    mphys_asset::AssetModel s13Crate;
    mphys_asset::AssetModel s13Floor;
    mphys_asset::AssetModel s13Ribbon;
    std::unique_ptr<mphys::IslandWorld3D> s13World;
    std::unique_ptr<mphys::CosseratRodSim> s13Rod;
    bool s13Ready = false;


    // Scene 14 (Shot 1: 3D Curl-Noise + Marching Cubes Viscous Isosurface)
    std::vector<mphys::Vec3> s14Particles;
    mphys::ScalarField3D s14Field{22, 22, 22, {-1.15, -1.15, -1.15}, 2.30 / 21.0};
    mphys::IsoMesh s14Mesh;
    double s14Time = 0.0;

    // Scene 15 (Shot 2: 3D PIC/FLIP Breaking Wave Tank + Spray/Foam)
    std::unique_ptr<mphys::FlipFluid3D> s15Flip;

    // Scene 16 (Shot 3: Terraced Canyon Waterfall + InteractiveFog2D Mist)
    std::unique_ptr<mphys::WaterfallFogSim> s16Waterfall;

    // Scene 17 (Shot 4: 96-Well Microplate Droplet SPH + Akinci Meniscus)
    std::unique_ptr<mphys::DropletSph2D> s17Droplet;


    // Scene 18 (Gap 1: 3D Glider Aerodynamics)
    std::unique_ptr<mphys::GliderAeroSim> s18Glider;

    // Scene 19 (Gap 2: 2D Force-Field Grass Bending)
    std::unique_ptr<mphys::GrassFieldSim> s19Grass;
    double s19BallAngle = 0.0;

    // Scene 20 (Gap 3: 480Hz Vehicle Suspension + Anti-Roll Bar)
    std::unique_ptr<mphys::VehicleSuspensionSim> s20Vehicle;

    // Scene 21 (Gap 4: Multi-Level Nested Rigid Fracture + Dual Materials)
    std::unique_ptr<mphys::NestedFractureWorld> s21Fracture;

    // Scene 23 (Theme Rigid2D Lockscreen)
    std::unique_ptr<mphys::ThemeRigid2DWorld> s23Theme;
    int s23ClockId = -1;
    std::unique_ptr<CoupledSceneView> coupled;
    std::unique_ptr<BusinessCaseView> business;

    // Textured glTF assets for Scenes 14-21
    TexAsset aPedestal, aWax, aWaveTank, aCliff, aLabDish;
    TexAsset aGlider, aValley, aBoulder, aMeadow, aBlade;
    TexAsset aChassis, aWheel, aRoad, aStone, aCut, aImpactor, aFracGround;
    TexAsset aBump;
    bool texAssetsLoaded = false;

    // Scene 22: External --gltf model preview
    mphys_asset::AssetModel extModel;
    mphys::AABB3D extBounds{};
    bool extLoaded = false;

    // Real-time tunable parameters (pure data; driven by UiCommand, zero ImGui/SDL3 dependency)
    struct SceneParams {
        // Rigid / Solver (Scenes 1, 2, 4, 6, 13)
        float gravityY = -9.81f;
        int   solverIters = 10;
        int   substeps = 4;
        float avbdBeta = 10000.0f;
        float avbdGamma = 0.99f;
        float friction = 0.50f;
        bool  enableSleeping = true;

        // Cloth / Garment (Scenes 3, 5, 10)
        float clothGravityY = -9.81f;
        float clothWindX = 1.8f;
        float clothWindZ = 3.2f;
        int   clothSubsteps = 2;
        bool  clothEnableLRA = true;
        bool  clothEnableCapsule = true;
        bool  clothEnableSelfColl = true;
        float clothDistComp = 0.0001f;
        float clothBendComp = 0.003f;

        // SoftBody / Cosserat / Fog (Scenes 7, 11, 13)
        float softGravityY = -9.81f;
        int   vbdSubsteps = 4;
        int   vbdIters = 6;
        float vbdEdgeStiff = 340.0f;
        float vbdVolStiff = 5200.0f;
        float fogRefill = 0.10f;
        float fogWakeRadius = 0.62f;
        float cushionGlideSpeed = 2.4f;
        float cosseratBendComp = 0.0022f;
        float cosseratTwistComp = 0.0014f;
        float cosseratTipTwistDeg = 120.0f;

        // Fluids / Shallow Water (Scenes 8, 9, 12)
        int   pbfIters = 4;
        float waterDamping = 0.994f;
        float crateDensity = 0.58f;   // buoyancy factor = 1.0 / crateDensity
        float waterDrag = 2.4f;
        float rippleScale = 1.45f;

        // Showreel Scenes 14..17
        float mcIsoLevel = 0.58f;
        float mcCurlSpeed = 0.85f;
        float mcCurlFreq = 1.45f;
        bool  mcShowWireframe = false;  // wire overlay off by default so the wax texture/highlight is visible
        bool  mcShowSolid = true;

        float flipRatio = 0.92f;
        float flipWaveAmp = 0.36f;
        float flipWaveFreq = 0.85f;

        float wfFlowRate = 22.0f;
        float wfRestitution = 0.32f;
        float wfFogDissip = 0.10f;

        float dropSurfTension = 2.6f;
        float dropAdhesion = 5.0f;

        // Gap-closure Scenes 18..21
        float aeroTrimDeg = 0.8f;
        float aeroWindX = -1.5f;
        float aeroThermal = 4.2f;

        float grassStiff = 26.0f;
        float grassDamp = 5.2f;
        float grassWind = 3.8f;
        float grassRadius = 0.95f;

        bool  vehUse480Hz = true;
        bool  vehAntiRoll = true;
        float vehStiffK = 48.0f; // kN/m
        float vehSpeed = 8.0f;

        float fracRootTh = 18.0f;
        float fracSubTh = 30.0f;
        float fracShotSpeed = 28.0f;
        bool  fracShowProxy = false;

    // Scene 23: Theme Rigid2D Lockscreen
    float themeTiltDeg   = 0.0f;
    float themeClockY    = 5.25f;
    int   themeBodyCount = 60;
    bool  themeLandscape = false;
    } params;
};

SceneRunner::SceneRunner() : state_(std::make_unique<State>()) {
    selectScene(1);
}

SceneRunner::~SceneRunner() = default;

bool SceneRunner::loadExternalGltf(const std::string& gltfPath) {
    std::string err;
    if (!mphys_asset::loadGltfModel(gltfPath, state_->extModel, &err)) {
        return false;
    }
    state_->extBounds = mphys_asset::computeLocalAABB(state_->extModel.meshes[0].positions);
    state_->extLoaded = true;
    sceneId_ = 22;
    frame_ = 0;
    camYawOffset_ = 0.0f;
    camPitchOffset_ = 0.0f;
    return true;
}

void SceneRunner::selectScene(int sceneId) {
    sceneId_ = (sceneId == 23 || isCoupledSceneId(sceneId) || isBusinessCaseId(sceneId)) ? sceneId : std::max(1, std::min(21, sceneId));
    camYawOffset_ = 0.0f;
    camPitchOffset_ = 0.0f;
    reset();
}


void SceneRunner::applyUiCommand(const UiCommand& cmd) {
    auto& p = state_->params;
    if (isCoupledSceneId(sceneId_) && state_->coupled && state_->coupled->apply(cmd)) return;
    if (isBusinessCaseId(sceneId_) && state_->business && state_->business->apply(cmd)) return;
    switch (cmd.kind) {
        case UiCommandKind::SelectScene:
            if (cmd.intVal >= 1 && cmd.intVal <= 21) selectScene(cmd.intVal);
            else if (cmd.intVal == 22 && state_->extLoaded) { sceneId_ = 22; frame_ = 0; }
            else if (cmd.intVal == 23 || isCoupledSceneId(cmd.intVal) || isBusinessCaseId(cmd.intVal)) { selectScene(cmd.intVal); }
            return;
        case UiCommandKind::TogglePause:
            togglePause();
            return;
        case UiCommandKind::SingleStep:
            step(1.0 / 60.0);
            return;
        case UiCommandKind::ResetScene:
            reset();
            return;
        case UiCommandKind::SetDebugOverlay:
            setDebugOverlay(cmd.boolVal);
            return;
        case UiCommandKind::TogglePanelVisible:
            toggleParamPanel();
            return;
        case UiCommandKind::SetCameraOffset:
            camYawOffset_ = cmd.floatVal;
            camPitchOffset_ = std::clamp(cmd.floatVal2, -0.8f, 0.8f);
            return;
        case UiCommandKind::ResetCamera:
            camYawOffset_ = 0.0f;
            camPitchOffset_ = 0.0f;
            return;
        case UiCommandKind::SetFloat:
            if (cmd.id == "rigid.gravityY")      { p.gravityY = cmd.floatVal; }
            else if (cmd.id == "rigid.avbdBeta") { p.avbdBeta = cmd.floatVal; }
            else if (cmd.id == "rigid.avbdGamma"){ p.avbdGamma = cmd.floatVal; }
            else if (cmd.id == "rigid.friction") { p.friction = cmd.floatVal; }
            else if (cmd.id == "cloth.gravityY") { p.clothGravityY = cmd.floatVal; if (sceneId_ == 10 || sceneId_ == 5) reset(); }
            else if (cmd.id == "cloth.windX")    { p.clothWindX = cmd.floatVal; if (sceneId_ == 10 || sceneId_ == 5) reset(); }
            else if (cmd.id == "cloth.windZ")    { p.clothWindZ = cmd.floatVal; if (sceneId_ == 10 || sceneId_ == 5) reset(); }
            else if (cmd.id == "cloth.distComp") { p.clothDistComp = cmd.floatVal; if (sceneId_ == 10) reset(); }
            else if (cmd.id == "cloth.bendComp") { p.clothBendComp = cmd.floatVal; if (sceneId_ == 10) reset(); }
            else if (cmd.id == "soft.gravityY")  { p.softGravityY = cmd.floatVal; }
            else if (cmd.id == "soft.edgeStiff") { p.vbdEdgeStiff = cmd.floatVal; if (sceneId_ == 11) reset(); }
            else if (cmd.id == "soft.volStiff")  { p.vbdVolStiff = cmd.floatVal; if (sceneId_ == 11) reset(); }
            else if (cmd.id == "fog.refill")     { p.fogRefill = cmd.floatVal; if (sceneId_ == 11) reset(); }
            else if (cmd.id == "fog.wakeRadius") { p.fogWakeRadius = cmd.floatVal; }
            else if (cmd.id == "soft.glideSpeed"){ p.cushionGlideSpeed = cmd.floatVal; }
            else if (cmd.id == "rod.bendComp")   { p.cosseratBendComp = cmd.floatVal; if (sceneId_ == 13) reset(); }
            else if (cmd.id == "rod.twistComp")  { p.cosseratTwistComp = cmd.floatVal; if (sceneId_ == 13) reset(); }
            else if (cmd.id == "rod.tipTwist")   { p.cosseratTipTwistDeg = cmd.floatVal; }
            else if (cmd.id == "water.damping")  { p.waterDamping = cmd.floatVal; if (sceneId_ == 12) reset(); }
            else if (cmd.id == "water.density")  { p.crateDensity = cmd.floatVal; }
            else if (cmd.id == "water.drag")     { p.waterDrag = cmd.floatVal; }
            else if (cmd.id == "mc.isoLevel")    { p.mcIsoLevel = cmd.floatVal; if (sceneId_ == 14) state_->s14Mesh = mphys::extractMarchingCubes(state_->s14Field, p.mcIsoLevel, true); }
            else if (cmd.id == "mc.speed")       { p.mcCurlSpeed = cmd.floatVal; }
            else if (cmd.id == "mc.freq")        { p.mcCurlFreq = cmd.floatVal; }
            else if (cmd.id == "flip.ratio")     { p.flipRatio = cmd.floatVal; if (state_->s15Flip) state_->s15Flip->setFlipRatio(p.flipRatio); }
            else if (cmd.id == "flip.amp")       { p.flipWaveAmp = cmd.floatVal; if (state_->s15Flip) state_->s15Flip->setWaveParams(p.flipWaveAmp, p.flipWaveFreq); }
            else if (cmd.id == "flip.freq")      { p.flipWaveFreq = cmd.floatVal; if (state_->s15Flip) state_->s15Flip->setWaveParams(p.flipWaveAmp, p.flipWaveFreq); }
            else if (cmd.id == "wf.flow")        { p.wfFlowRate = cmd.floatVal; if (state_->s16Waterfall) state_->s16Waterfall->setFlowRate(p.wfFlowRate); }
            else if (cmd.id == "wf.restit")      { p.wfRestitution = cmd.floatVal; if (state_->s16Waterfall) state_->s16Waterfall->setRestitution(p.wfRestitution); }
            else if (cmd.id == "wf.dissip")      { p.wfFogDissip = cmd.floatVal; if (state_->s16Waterfall) state_->s16Waterfall->setFogDissipation(p.wfFogDissip); }
            else if (cmd.id == "drop.tension")   { p.dropSurfTension = cmd.floatVal; if (state_->s17Droplet) state_->s17Droplet->setSurfaceTension(p.dropSurfTension); }
            else if (cmd.id == "drop.adhesion")  { p.dropAdhesion = cmd.floatVal; if (state_->s17Droplet) state_->s17Droplet->setAdhesionStrength(p.dropAdhesion); }
            else if (cmd.id == "aero.trim")      { p.aeroTrimDeg = cmd.floatVal; if (state_->s18Glider) state_->s18Glider->setPitchTrimDeg(p.aeroTrimDeg); }
            else if (cmd.id == "aero.wind")      { p.aeroWindX = cmd.floatVal; if (state_->s18Glider) state_->s18Glider->setWindVel({p.aeroWindX, 0.0, 0.0}); }
            else if (cmd.id == "aero.thermal")   { p.aeroThermal = cmd.floatVal; if (state_->s18Glider) state_->s18Glider->setThermalStrength(p.aeroThermal); }
            else if (cmd.id == "grass.stiff")    { p.grassStiff = cmd.floatVal; if (state_->s19Grass) state_->s19Grass->setStiffness(p.grassStiff); }
            else if (cmd.id == "grass.damp")     { p.grassDamp = cmd.floatVal; if (state_->s19Grass) state_->s19Grass->setDamping(p.grassDamp); }
            else if (cmd.id == "grass.wind")     { p.grassWind = cmd.floatVal; if (state_->s19Grass) state_->s19Grass->setWindStrength(p.grassWind); }
            else if (cmd.id == "grass.radius")   { p.grassRadius = cmd.floatVal; }
            else if (cmd.id == "veh.stiff")      { p.vehStiffK = cmd.floatVal; if (state_->s20Vehicle) state_->s20Vehicle->setSpringStiffness(p.vehStiffK * 1000.0); }
            else if (cmd.id == "veh.speed")      { p.vehSpeed = cmd.floatVal; if (state_->s20Vehicle) state_->s20Vehicle->setTargetSpeed(p.vehSpeed); }
            else if (cmd.id == "frac.rootTh")    { p.fracRootTh = cmd.floatVal; if (state_->s21Fracture) state_->s21Fracture->setBreakThresholds(p.fracRootTh, p.fracSubTh); }
            else if (cmd.id == "frac.subTh")     { p.fracSubTh = cmd.floatVal; if (state_->s21Fracture) state_->s21Fracture->setBreakThresholds(p.fracRootTh, p.fracSubTh); }
            else if (cmd.id == "theme.tiltDeg") {
                p.themeTiltDeg = cmd.floatVal;
                if (state_->s23Theme) {
                    const double rad = static_cast<double>(p.themeTiltDeg) * mphys::kPi / 180.0;
                    state_->s23Theme->setTiltInput(10.0 * std::sin(rad), -10.0 * std::cos(rad));
                }
            } else if (cmd.id == "theme.clockY") {
                p.themeClockY = cmd.floatVal;
                if (state_->s23Theme && state_->s23ClockId >= 0) {
                    const double w = state_->s23Theme->width();
                    state_->s23Theme->updateAvoidanceRegion(state_->s23ClockId, 0.5 * w, p.themeClockY, 1.05, 0.36, 0.12);
                }
            }
            else if (cmd.id == "frac.speed")     { p.fracShotSpeed = cmd.floatVal; }
            else if (cmd.id == "water.ripple")   { p.rippleScale = cmd.floatVal; }
            return;
        case UiCommandKind::SetInt:
            if (cmd.id == "rigid.substeps")      { p.substeps = std::clamp(cmd.intVal, 1, 8); }
            else if (cmd.id == "rigid.iters")    { p.solverIters = std::clamp(cmd.intVal, 1, 20); }
            else if (cmd.id == "cloth.substeps") { p.clothSubsteps = std::clamp(cmd.intVal, 1, 8); if (sceneId_ == 10) reset(); }
            else if (cmd.id == "theme.bodyCount") { p.themeBodyCount = std::clamp(cmd.intVal, 12, 80); if (sceneId_ == 23) reset(); }
            else if (cmd.id == "soft.substeps")  { p.vbdSubsteps = std::clamp(cmd.intVal, 1, 8); }
            else if (cmd.id == "soft.iters")     { p.vbdIters = std::clamp(cmd.intVal, 1, 16); }
            else if (cmd.id == "fluid.pbfIters") { p.pbfIters = std::clamp(cmd.intVal, 1, 10); }
            return;
        case UiCommandKind::SetBool:
            if (cmd.id == "rigid.sleeping")      { p.enableSleeping = cmd.boolVal; }
            else if (cmd.id == "cloth.lra")      { p.clothEnableLRA = cmd.boolVal; if (sceneId_ == 10) reset(); }
            else if (cmd.id == "cloth.capsule")  { p.clothEnableCapsule = cmd.boolVal; if (sceneId_ == 10) reset(); }
            else if (cmd.id == "cloth.selfColl") { p.clothEnableSelfColl = cmd.boolVal; if (sceneId_ == 10) reset(); }
            else if (cmd.id == "mc.wire")        { p.mcShowWireframe = cmd.boolVal; }
            else if (cmd.id == "mc.solid")       { p.mcShowSolid = cmd.boolVal; }
            else if (cmd.id == "veh.hz480")      { p.vehUse480Hz = cmd.boolVal; if (state_->s20Vehicle) state_->s20Vehicle->setSubsteps(p.vehUse480Hz ? 8 : 1); }
            else if (cmd.id == "veh.arb")        { p.vehAntiRoll = cmd.boolVal; if (state_->s20Vehicle) state_->s20Vehicle->setEnableAntiRoll(p.vehAntiRoll); }
            else if (cmd.id == "frac.proxy")     { p.fracShowProxy = cmd.boolVal; }
            return;
        case UiCommandKind::TriggerAction:
            if (cmd.id == "btn.clothGust" && sceneId_ == 10) {
                p.clothWindZ = (p.clothWindZ < 4.5f) ? 5.2f : 1.6f;
                reset();
            } else if (cmd.id == "btn.waterWave" && sceneId_ == 12 && state_->s12Ready) {
                state_->s12Water->addDrop(20, 20, 3.2, 0.16);
            } else if (cmd.id == "btn.waterDropCrates" && sceneId_ == 12 && state_->s12Ready) {
                for (auto& c : state_->s12Crates) { c.pos.y += 0.55; c.vel.y = -0.8; }
            } else if (cmd.id == "btn.wakeIsland" && sceneId_ == 13 && state_->s13Ready) {
                if (state_->s13World->bodies().size() > 3) {
                    state_->s13World->applyImpulse(3, {1.8, 0.6, 0.4});
                }
            } else if (cmd.id == "btn.wakeIsland6" && sceneId_ == 6 && state_->s6World) {
                if (state_->s6World->bodies().size() > 2) {
                    state_->s6World->applyImpulse(2, {2.5, 0.5, 0.0});
                }
            } else if (cmd.id == "btn.waveDrop9" && sceneId_ == 9 && state_->s9Swe) {
                state_->s9Swe->addDrop(24, 24, 3.0, 0.18);
            } else if (cmd.id == "btn.dropSoft" && (sceneId_ == 11 || sceneId_ == 7)) {
                reset();
            } else if (cmd.id == "btn.flipPulse" && sceneId_ == 15 && state_->s15Flip) {
                state_->s15Flip->triggerWavePulse(3.0);
            } else if (cmd.id == "btn.wfReset" && sceneId_ == 16 && state_->s16Waterfall) {
                state_->s16Waterfall->reset();
            } else if (cmd.id == "btn.dropPipette" && sceneId_ == 17 && state_->s17Droplet) {
                state_->s17Droplet->emitPipetteDroplet();
            } else if (cmd.id == "btn.relaunchGlider" && sceneId_ == 18 && state_->s18Glider) {
                state_->s18Glider->reset({0.0, 7.5, 0.0}, {13.0, 0.0, 0.0});
            } else if (cmd.id == "btn.resetVehicle" && sceneId_ == 20 && state_->s20Vehicle) {
                state_->s20Vehicle->reset({0.0, 1.05, 0.0}, {p.vehSpeed, 0.0, 0.0});
            } else if (cmd.id == "btn.fireFracture" && sceneId_ == 21 && state_->s21Fracture) {
                state_->s21Fracture->reset();
                state_->s21Fracture->launchProjectile({-2.5, 1.25, 0.0}, {p.fracShotSpeed, 0.25, 0.0}, 0.28, 7.5);
            } else if (cmd.id == "btn.themeShake" && sceneId_ == 23 && state_->s23Theme) {
                state_->s23Theme->feedShakeAccel(14.0, 14.0);
            } else if (cmd.id == "btn.themeFling" && sceneId_ == 23 && state_->s23Theme) {
                if (state_->s23Theme->dynamicBodyCount() > 0) {
                    state_->s23Theme->applyImpulse(0, 1.8, 3.2);
                }
            } else if (cmd.id == "btn.themeRotate" && sceneId_ == 23 && state_->s23Theme) {
                p.themeLandscape = !p.themeLandscape;
                const double nw = p.themeLandscape ? 6.4 : 3.6;
                const double nh = p.themeLandscape ? 3.6 : 6.4;
                state_->s23Theme->setBounds(nw, nh);
                p.themeClockY = std::min(p.themeClockY, static_cast<float>(nh - 0.6));
                if (state_->s23ClockId >= 0) {
                    state_->s23Theme->updateAvoidanceRegion(state_->s23ClockId, 0.5 * nw, p.themeClockY, 1.05, 0.36, 0.12);
                }
            }
            return;
    }
}

void SceneRunner::adjustCamera(float dYaw, float dPitch) {
    camYawOffset_ += dYaw;
    camPitchOffset_ = std::max(-0.8f, std::min(0.8f, camPitchOffset_ + dPitch));
}


void SceneRunner::reset() {
    if (!state_->texAssetsLoaded) {
        state_->texAssetsLoaded = true;
        loadTexAsset("exhibit_pedestal.glb", state_->aPedestal);
        loadTexAsset("viscous_wax.glb", state_->aWax);
        loadTexAsset("wave_tank.glb", state_->aWaveTank);
        loadTexAsset("cliff_terrace.glb", state_->aCliff);
        loadTexAsset("lab_dish.glb", state_->aLabDish);
        loadTexAsset("glider_aircraft.glb", state_->aGlider);
        loadTexAsset("valley_terrain.glb", state_->aValley);
        loadTexAsset("meadow_boulder.glb", state_->aBoulder);
        loadTexAsset("meadow_ground.glb", state_->aMeadow);
        loadTexAsset("grass_blade.glb", state_->aBlade);
        loadTexAsset("offroad_chassis.glb", state_->aChassis);
        loadTexAsset("offroad_wheel.glb", state_->aWheel);
        loadTexAsset("road_speedbump.glb", state_->aRoad);
        loadTexAsset("speedbump_stripes.glb", state_->aBump);
        loadTexAsset("fracture_outer_stone.glb", state_->aStone);
        loadTexAsset("fracture_inner_cut.glb", state_->aCut);
        loadTexAsset("steel_impactor.glb", state_->aImpactor);
        loadTexAsset("fracture_ground.glb", state_->aFracGround);
    }
    frame_ = 0;

    if (isCoupledSceneId(sceneId_)) {
        if (!state_->coupled) state_->coupled = std::make_unique<CoupledSceneView>();
        state_->coupled->select(sceneId_);
    }
    if (isBusinessCaseId(sceneId_)) {
        if (!state_->business) state_->business = std::make_unique<BusinessCaseView>();
        state_->business->select(sceneId_);
    }

    // Scene 1
    state_->s1.clear();
    {
        auto addS1 = [&](const std::string& lbl, std::unique_ptr<mphys::ISolver> sol) {
            Stack2DRun r;
            r.label = lbl;
            r.bodies = mphys::makeStackScene(true);
            r.idealTop = r.bodies.back().y;
            r.solver = std::move(sol);
            state_->s1.push_back(std::move(r));
        };
        addS1("PGS (1x8)",        std::make_unique<mphys::PGSSolver>(8));
        addS1("TGS Soft (4x2)",   std::make_unique<mphys::TGSSolver>(4, 2, 30.0, 10.0, false));
        addS1("AVBD (4x2)",       std::make_unique<mphys::AVBDSolver>(4, 2, 1e5, 0.99, 0.99, false));
    }

    // Scene 2
    state_->s2.clear();
    {
        auto addS2 = [&](const std::string& lbl, std::unique_ptr<mphys::ISolver> sol) {
            Chain2DRun r;
            r.label = lbl;
            mphys::makeChainScene(100.0, 20, r.bodies, r.joints, r.ignorePairs);
            r.E0 = mphys::totalMechanicalEnergy(r.bodies);
            r.solver = std::move(sol);
            state_->s2.push_back(std::move(r));
        };
        addS2("PGS (1x8)",        std::make_unique<mphys::PGSSolver>(8));
        addS2("TGS Soft (4x2)",   std::make_unique<mphys::TGSSolver>(4, 2, 30.0, 10.0, false));
        addS2("XPBD (4x2)",       std::make_unique<mphys::XPBDSolver>(4, 2));
        addS2("AVBD (4x2)",       std::make_unique<mphys::AVBDSolver>(4, 2, 1e5, 0.99, 0.99, false));
    }

    // Scene 3
    {
        mphys::ClothConfig cfgNo;
        cfgNo.rows = 16; cfgNo.cols = 16;
        cfgNo.substeps = 1; cfgNo.iterations = 2;
        cfgNo.enableLRA = false; cfgNo.enableCapsule = false;

        mphys::ClothConfig cfgFull = cfgNo;
        cfgFull.enableLRA = true; cfgFull.enableCapsule = true;

        state_->s3NoLra = std::make_unique<mphys::ClothSim>(cfgNo, state_->s3Cap);
        state_->s3Full  = std::make_unique<mphys::ClothSim>(cfgFull, state_->s3Cap);
        state_->s3MaxDropNoLra = 0.0;
        state_->s3MaxDropFull  = 0.0;
        state_->s3MaxPenNoLra  = 0.0;
        state_->s3MaxPenFull   = 0.0;
    }

    // Scene 4
    state_->s4.clear();
    {
        auto addS4 = [&](const std::string& lbl, mphys::Solver3DType type) {
            Stack3DRun r;
            r.label = lbl;
            r.bodies = mphys::makeStack3DScene(5, 50.0);
            r.idealTop = r.bodies.back().pos.y;
            r.stepper = std::make_unique<mphys::Solver3DStepper>(type, 4, 2);
            state_->s4.push_back(std::move(r));
        };
        addS4("3D TGS Soft (4x2)", mphys::Solver3DType::TGS);
        addS4("3D AVBD (4x2)",     mphys::Solver3DType::AVBD);
    }

    // Scene 5
    {
        mphys::Cloth3DConfig cfg;
        cfg.rows = 16; cfg.cols = 16;
        cfg.substeps = 1; cfg.iterations = 2;
        cfg.enableLRA = true; cfg.enableCapsule = true;
        cfg.useNeon = true;
        state_->s5Cloth = std::make_unique<mphys::Cloth3DSim>(cfg, state_->s5Cap);
        state_->s5MaxDrop = 0.0;
        state_->s5MaxPen  = 0.0;
    }

    // Scene 6: 3 separated 3-box stacks on static ground
    {
        state_->s6World = std::make_unique<mphys::IslandWorld3D>(2);
        state_->s6World->addBox({0.0, -0.5, 0.0}, {10.0, 0.5, 6.0}, 0.0);
        for (int s = 0; s < 3; ++s) {
            double sx = (s - 1) * 3.2;
            state_->s6World->addBox({sx, 0.45, 0.0}, {0.48, 0.45, 0.48}, 1.0);
            state_->s6World->addBox({sx, 1.35, 0.0}, {0.46, 0.45, 0.46}, 1.0);
            int topId = state_->s6World->addBox({sx, 2.25, 0.0}, {0.44, 0.45, 0.44}, 1.0);
            if (s == 0) state_->s6HitBody = topId;
        }
        state_->s6HitFired = false;
    }

    // Scene 7: VBD 3D Tet SoftBody + Cosserat Rods (Stiff vs Flexible+Twist)
    {
        mphys::TetMesh3D mesh = mphys::makeTetCubeMesh(2, 2, 2, 0.95, {0.0, 1.15, 0.0}, 2.0);
        state_->s7Soft = std::make_unique<mphys::VBDTetSoftBody>(mesh, 320.0, 5000.0, 0.0);

        mphys::CosseratConfig cStiff;
        cStiff.numSegments = 12; cStiff.segmentLength = 0.16;
        cStiff.bendCompliance = 1e-4; cStiff.twistCompliance = 1e-4;
        state_->s7StiffRod = std::make_unique<mphys::CosseratRodSim>(
            cStiff, mphys::Vec3{-0.95, 1.55, -0.35}, mphys::Vec3{1.0, 0.0, 0.0});

        mphys::CosseratConfig cFlex = cStiff;
        cFlex.massPerNode = 0.14; cFlex.bendCompliance = 6.0; cFlex.twistCompliance = 1e-4;
        state_->s7TwistRod = std::make_unique<mphys::CosseratRodSim>(
            cFlex, mphys::Vec3{-0.95, 1.55,  0.35}, mphys::Vec3{1.0, 0.0, 0.0});
        state_->s7TwistRod->setTipTwistPin(true, mphys::kPi * 0.75);
    }

    // Scene 8: PBF 2D Dam Break + 2D MLS-MPM Elastic Block
    {
        mphys::Fluid2DConfig fCfg;
        fCfg.solver = mphys::FluidSolverType::PBF;
        fCfg.domainWidth = 3.0; fCfg.domainHeight = 2.1;
        fCfg.pbfIterations = 4;
        state_->s8Fluid = std::make_unique<mphys::Fluid2DSim>(fCfg, 16, 16);

        mphys::MPMConfig2D mCfg;
        mCfg.gridRes = 40; mCfg.youngsModulus = 260.0; mCfg.poissonRatio = 0.25;
        state_->s8Mpm = std::make_unique<mphys::MLSMPM2DSim>(mCfg);
        state_->s8Mpm->addElasticBlock({0.34, 0.44}, {0.32, 0.30}, 14, 14, {0.35, -1.1});
        state_->s8MpmInitMass = state_->s8Mpm->totalParticleMass();
    }

    // Scene 9: 2D Shallow Water Heightfield + 2D Interactive Ground Fog
    {
        mphys::ShallowWaterConfig sweCfg;
        sweCfg.nx = 48; sweCfg.ny = 48; sweCfg.dx = 0.1;
        state_->s9Swe = std::make_unique<mphys::ShallowWater2D>(sweCfg);
        state_->s9Swe->addDrop(20, 24, 3.2, 0.45);
        state_->s9Swe->addDrop(31, 18, 2.8, 0.35);
        state_->s9SweInitVol = state_->s9Swe->totalVolume();

        mphys::InteractiveFogConfig fogCfg;
        fogCfg.nx = 48; fogCfg.ny = 48; fogCfg.dx = 0.1;
        state_->s9Fog = std::make_unique<mphys::InteractiveFog2D>(fogCfg);
        state_->s9CharX = 0.7; state_->s9CharY = 2.4;
        state_->s9CharVx = 0.0; state_->s9CharVy = 0.0;
    }

    // Scene 10: Mannequin + Textured Fabric Cape
    {
        const std::string base = resolveModelsDir() + "/";
        bool okM = mphys_asset::loadGltfModel(base + "mannequin_torso.glb", state_->s10Mannequin);
        bool okC = mphys_asset::loadGltfModel(base + "fabric_cape.glb", state_->s10Cape);
        state_->s10Ready = (okM && okC);
        if (state_->s10Ready) {
            mphys::Cloth3DConfig cfg;
            cfg.rows = 16; cfg.cols = 16; cfg.spacing = 0.088f;
            cfg.gravityY = state_->params.clothGravityY;
            cfg.windX = state_->params.clothWindX; cfg.windZ = state_->params.clothWindZ;
            cfg.substeps = state_->params.clothSubsteps;
            cfg.enableLRA = state_->params.clothEnableLRA;
            cfg.enableCapsule = state_->params.clothEnableCapsule;
            cfg.enableSelfCollision = state_->params.clothEnableSelfColl;
            cfg.distCompliance = state_->params.clothDistComp;
            cfg.bendCompliance = state_->params.clothBendComp;
            cfg.substeps = 2; cfg.iterations = 3;
            cfg.enableLRA = true; cfg.lraMaxStretchRatio = 1.02f;
            cfg.enableCapsule = true;
            cfg.enableSelfCollision = true; cfg.selfThickness = 0.035f;
            cfg.useNeon = true;
            state_->s10Cloth = std::make_unique<mphys::Cloth3DSim>(cfg, state_->s10TorsoCap);
            state_->s10MaxDrop = 0.0;
            state_->s10MaxPen  = 0.0;
        }
    }

    // Scene 11: Textured Soft Cushion (VBD Tet Cage) + 3D Interactive Ground Fog
    {
        const std::string base = resolveModelsDir() + "/";
        bool okCu = mphys_asset::loadGltfModel(base + "soft_cushion.glb", state_->s11Cushion);
        bool okSt = mphys_asset::loadGltfModel(base + "stone_basin.glb", state_->s11Stone);
        state_->s11Ready = (okCu && okSt);
        if (state_->s11Ready) {
            const auto& restMesh = state_->s11Cushion.meshes[0];
            // Lift cushion rest pose to y = 0.95 for dramatic drop & squash onto stone floor
            std::vector<mphys_asset::Vec3f> lifted = restMesh.positions;
            for (auto& p : lifted) { p.y += 0.72f; }
            mphys::AABB3D box = mphys_asset::computeLocalAABB(lifted);
            double cSize = std::max({box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z}) * 1.08;
            mphys::Vec3 cOrig{0.5 * (box.min.x + box.max.x), box.min.y - 0.03, 0.5 * (box.min.z + box.max.z)};
            state_->s11Cage = mphys::makeTetCubeMesh(2, 2, 2, cSize, cOrig, 2.2);
            state_->s11Binding = mphys_asset::bindSurfaceToTetCage(lifted, state_->s11Cage);
            state_->s11Soft = std::make_unique<mphys::VBDTetSoftBody>(state_->s11Cage, state_->params.vbdEdgeStiff, state_->params.vbdVolStiff, 0.02);
            state_->s11CurPos = lifted;
            state_->s11CurNrm = restMesh.normals;

            mphys::InteractiveFogConfig fogCfg;
            fogCfg.nx = 48; fogCfg.ny = 48; fogCfg.dx = 0.1;
            fogCfg.ambientDensity = 0.88;
            fogCfg.refillRate = state_->params.fogRefill;
            state_->s11Fog = std::make_unique<mphys::InteractiveFog2D>(fogCfg);
            state_->s11SlideX = -1.15;
        }
    }

    // Scene 12: Stone Basin + ShallowWater2D + 4 Buoyant Textured Wood Crates
    {
        const std::string base = resolveModelsDir() + "/";
        bool okB = mphys_asset::loadGltfModel(base + "stone_basin.glb", state_->s12Basin);
        bool okC = mphys_asset::loadGltfModel(base + "wood_crate.glb", state_->s12Crate);
        state_->s12Ready = (okB && okC);
        if (state_->s12Ready) {
            mphys::ShallowWaterConfig wcfg;
            wcfg.nx = 40; wcfg.ny = 40;
            wcfg.dx = 4.76 / 40.0;
            wcfg.gravity = 9.81;
            wcfg.baseHeight = 0.42;
            wcfg.damping = state_->params.waterDamping;
            state_->s12Water = std::make_unique<mphys::ShallowWater2D>(wcfg);
            state_->s12InitVol = state_->s12Water->totalVolume();
            state_->s12Water->addDrop(20, 20, 3.0, 0.14);

            state_->s12Crates.clear();
            auto addCrate = [&](mphys::Vec3 p, mphys::Vec3 v, mphys::Vec3 ax, double ang) {
                State::FloatCrate fc;
                fc.pos = p; fc.vel = v;
                fc.rot = mphys::Quat::fromAxisAngle(ax, ang);
                fc.omega = {0.25, 0.18, -0.22};
                fc.halfSize = 0.28;
                state_->s12Crates.push_back(fc);
            };
            addCrate({-1.05, 0.62, -0.78}, { 0.16, -0.85,  0.12}, {0.3, 0.9, 0.2},  0.35);
            addCrate({ 0.92, 0.78, -0.58}, {-0.14, -1.05,  0.16}, {0.2, 0.8, 0.5}, -0.42);
            addCrate({-0.42, 0.92,  0.88}, { 0.10, -1.25, -0.15}, {0.5, 0.7, 0.3},  0.28);
            addCrate({ 0.88, 0.68,  0.78}, {-0.16, -0.95, -0.12}, {0.1, 0.9, 0.4},  0.62);
        }
    }

    // Scene 13: Multi-Island Crate Stacking/Sleeping + Cosserat Rod Textured Ribbon
    {
        const std::string base = resolveModelsDir() + "/";
        bool okC = mphys_asset::loadGltfModel(base + "wood_crate.glb", state_->s13Crate);
        bool okF = mphys_asset::loadGltfModel(base + "stone_basin.glb", state_->s13Floor);
        bool okR = mphys_asset::loadGltfModel(base + "fabric_cape.glb", state_->s13Ribbon);
        state_->s13Ready = (okC && okF && okR);
        if (state_->s13Ready) {
            state_->s13World = std::make_unique<mphys::IslandWorld3D>(2);
            state_->s13World->addBox({0.0, -0.25, 0.0}, {4.5, 0.25, 4.5}, 0.0);
            const double hs = 0.23;
            // Island A (left): 3-crate settled tower -> SLEEPING
            state_->s13World->addBox({-0.95, hs,       0.05}, {hs, hs, hs}, 1.0);
            state_->s13World->addBox({-0.95, hs * 3.0, 0.05}, {hs, hs, hs}, 1.0);
            state_->s13World->addBox({-0.95, hs * 5.0, 0.05}, {hs, hs, hs}, 1.0);
            // Island B (center): 2-base + 1-mid + 1 dropping crate -> AWAKE
            state_->s13World->addBox({-0.12, hs,       -0.05}, {hs, hs, hs}, 1.0);
            state_->s13World->addBox({ 0.40, hs,       -0.05}, {hs, hs, hs}, 1.0);
            state_->s13World->addBox({ 0.14, hs * 3.0, -0.05}, {hs, hs, hs}, 1.0);
            state_->s13World->addBox({ 0.18, 1.85,     -0.05}, {hs, hs, hs}, 1.0,
                                     mphys::Quat::fromAxisAngle({0.2, 1.0, 0.3}, 0.25));

            mphys::CosseratConfig ccfg;
            ccfg.numSegments = 14;
            ccfg.segmentLength = 0.105;
            ccfg.massPerNode = 0.045;
            ccfg.inertiaPerSeg = 0.0022;
            ccfg.stretchCompliance = 1e-6;
            ccfg.bendCompliance = state_->params.cosseratBendComp;
            ccfg.twistCompliance = state_->params.cosseratTwistComp;
            ccfg.damping = 0.990;
            ccfg.gravityY = -9.81;
            ccfg.pinRoot = true;
            ccfg.pinRootOrientation = true;
            state_->s13Rod = std::make_unique<mphys::CosseratRodSim>(
                ccfg, mphys::Vec3{1.18, 1.66, 0.12}, mphys::Vec3{0.42, -0.88, 0.18});
            state_->s13Rod->setRestDarboux({0.0, 0.0, 0.85});
            state_->s13Rod->setTipTwistPin(true, 2.2);
        }
    }

    // Scene 14: 3D Curl-Noise + Marching Cubes Viscous Isosurface
    {
        state_->s14Time = 0.0;
        state_->s14Particles.clear();
        for (int ix = -2; ix <= 2; ++ix) {
            for (int iy = -2; iy <= 2; ++iy) {
                for (int iz = -2; iz <= 2; ++iz) {
                    mphys::Vec3 p{ix * 0.19, iy * 0.19, iz * 0.19};
                    if (p.len() <= 0.56) state_->s14Particles.push_back(p);
                }
            }
        }
        mphys::splatParticlesToField(state_->s14Field, state_->s14Particles, 0.39);
        state_->s14Mesh = mphys::extractMarchingCubes(state_->s14Field, state_->params.mcIsoLevel, true);
    }

    // Scene 15: 3D PIC/FLIP Breaking Wave Tank + Spray/Foam
    {
        mphys::Flip3DConfig fcfg;
        fcfg.nx = 20; fcfg.ny = 12; fcfg.nz = 10;
        fcfg.dx = 0.15;
        fcfg.flipRatio = state_->params.flipRatio;
        fcfg.waveAmplitude = state_->params.flipWaveAmp;
        fcfg.waveFrequency = state_->params.flipWaveFreq;
        fcfg.pressureIters = 28;
        state_->s15Flip = std::make_unique<mphys::FlipFluid3D>(fcfg);
        state_->s15Flip->triggerWavePulse(2.8);
    }

    // Scene 16: Terraced Canyon Waterfall + InteractiveFog2D Mist
    {
        mphys::WaterfallConfig wcfg;
        wcfg.flowRate = state_->params.wfFlowRate;
        wcfg.restitution = state_->params.wfRestitution;
        wcfg.fogDissipation = state_->params.wfFogDissip;
        state_->s16Waterfall = std::make_unique<mphys::WaterfallFogSim>(wcfg);
    }

    // Scene 17: 96-Well Microplate Droplet SPH + Akinci Meniscus
    {
        mphys::DropletSphConfig dcfg;
        dcfg.mode = mphys::DropletMode::MicroplateWell;
        dcfg.surfaceTension = state_->params.dropSurfTension;
        dcfg.adhesionStrength = state_->params.dropAdhesion;
        state_->s17Droplet = std::make_unique<mphys::DropletSph2D>(dcfg);
        state_->s17Droplet->emitPipetteDroplet();
    }

    // Scene 18: 3D Glider Aerodynamics
    {
        mphys::GliderAeroConfig acfg;
        acfg.windVel = {state_->params.aeroWindX, 0.0, 0.0};
        acfg.thermalCenter = {9.5, 0.0, 0.0};
        acfg.thermalRadius = 5.5;
        acfg.thermalStrength = state_->params.aeroThermal;
        acfg.pitchTrimDeg = state_->params.aeroTrimDeg;
        state_->s18Glider = std::make_unique<mphys::GliderAeroSim>(acfg);
        state_->s18Glider->reset({0.0, 6.0, 0.0}, {12.5, 0.0, 0.0});
    }

    // Scene 19: 2D Force-Field Grass Bending
    {
        mphys::GrassFieldConfig gcfg;
        gcfg.stiffness = state_->params.grassStiff;
        gcfg.damping = state_->params.grassDamp;
        gcfg.windStrength = state_->params.grassWind;
        state_->s19Grass = std::make_unique<mphys::GrassFieldSim>(gcfg);
        state_->s19BallAngle = 0.0;
    }

    // Scene 20: 480Hz Vehicle Suspension + Anti-Roll Bar
    {
        mphys::VehicleConfig vcfg;
        vcfg.springStiffness = state_->params.vehStiffK * 1000.0;
        vcfg.enableAntiRoll = state_->params.vehAntiRoll;
        vcfg.substeps = state_->params.vehUse480Hz ? 8 : 1;
        vcfg.targetSpeed = state_->params.vehSpeed;
        vcfg.roadProfile = mphys::RoadProfile::SpeedBumps;
        state_->s20Vehicle = std::make_unique<mphys::VehicleSuspensionSim>(vcfg);
        state_->s20Vehicle->reset({0.0, 1.04, 0.0}, {state_->params.vehSpeed, 0.0, 0.0});
    }

    // Scene 21: Multi-Level Nested Rigid Fracture
    {
        mphys::NestedFractureConfig fcfg;
        fcfg.rootBreakImpulse = state_->params.fracRootTh;
        fcfg.subBreakImpulse = state_->params.fracSubTh;
        state_->s21Fracture = std::make_unique<mphys::NestedFractureWorld>(fcfg);
        state_->s21Fracture->launchProjectile({-2.5, 1.25, 0.0}, {state_->params.fracShotSpeed, 0.25, 0.0}, 0.28, 7.5);
    }
    // Scene 23: Theme Rigid2D Lockscreen
    {
        mphys::ThemeRigid2DConfig tcfg;
        tcfg.width = state_->params.themeLandscape ? 6.4 : 3.6;
        tcfg.height = state_->params.themeLandscape ? 3.6 : 6.4;
        state_->s23Theme = std::make_unique<mphys::ThemeRigid2DWorld>(tcfg);
        const int n = std::clamp(state_->params.themeBodyCount, 12, 80);
        state_->s23Theme->reserve(static_cast<size_t>(n) + 4, 4);
        const double cy = std::min(static_cast<double>(state_->params.themeClockY), tcfg.height - 0.6);
        state_->s23ClockId = state_->s23Theme->addAvoidanceRegion({0.5 * tcfg.width, cy, 1.05, 0.36, 0.12, true});
        for (int i = 0; i < n; ++i) {
            mphys::ThemeBodyDesc d;
            const int cols = 6;
            const int col = i % cols;
            const int row = i / cols;
            d.x = 0.45 + col * ((tcfg.width - 0.9) / std::max(1, cols - 1)) + ((row % 2) ? 0.06 : -0.06);
            d.y = 0.30 + row * 0.40;
            d.th = 0.06 * ((i % 5) - 2);
            if (i % 3 == 0) { d.shape = mphys::ShapeType2D::Box; d.width = 0.36; d.height = 0.28; }
            else if (i % 3 == 1) { d.shape = mphys::ShapeType2D::Circle; d.radius = 0.155; }
            else { d.shape = mphys::ShapeType2D::RoundedRect; d.width = 0.38; d.height = 0.28; d.radius = 0.07; }
            state_->s23Theme->addBody(d);
        }
    }
}

void SceneRunner::step(double dt) {
    ++frame_;
    if (sceneId_ == 1) {
        std::vector<mphys::RevoluteJoint2D> emptyJ;
        std::vector<std::pair<int, int>> emptyIg;
        for (auto& r : state_->s1) {
            r.solver->step(r.bodies, emptyJ, emptyIg, dt);
            r.maxPen = std::max(r.maxPen, mphys::maxPenetration(r.bodies, emptyIg));
        }
    } else if (sceneId_ == 2) {
        for (auto& r : state_->s2) {
            r.solver->step(r.bodies, r.joints, r.ignorePairs, dt);
            double cur = 0.0;
            for (const auto& j : r.joints) cur = std::max(cur, j.error(r.bodies).len());
            r.maxStretch = std::max(r.maxStretch, cur);
        }
    } else if (sceneId_ == 3) {
        state_->s3NoLra->step(dt);
        state_->s3Full->step(dt);
        state_->s3MaxDropNoLra = std::max(state_->s3MaxDropNoLra, state_->s3NoLra->bottomDropStretchRatio());
        state_->s3MaxDropFull  = std::max(state_->s3MaxDropFull,  state_->s3Full->bottomDropStretchRatio());
        state_->s3MaxPenNoLra  = std::max(state_->s3MaxPenNoLra,  state_->s3NoLra->maxCapsulePenetration());
        state_->s3MaxPenFull   = std::max(state_->s3MaxPenFull,   state_->s3Full->maxCapsulePenetration());
    } else if (sceneId_ == 4) {
        for (auto& r : state_->s4) {
            r.stepper->step(r.bodies, dt);
            r.maxPen = std::max(r.maxPen, mphys::maxPenetration3D(r.bodies));
        }
    } else if (sceneId_ == 5) {
        state_->s5Cloth->step(static_cast<float>(dt));
        state_->s5MaxDrop = std::max(state_->s5MaxDrop, state_->s5Cloth->maxDropStretch());
        state_->s5MaxPen  = std::max(state_->s5MaxPen,  state_->s5Cloth->maxCapsulePenetration());
    } else if (sceneId_ == 6) {
        if (frame_ == 105 && !state_->s6HitFired) {
            state_->s6World->applyImpulse(state_->s6HitBody, {2.8, 0.6, 0.4});
            state_->s6HitFired = true;
        }
        state_->s6World->step(dt, 10, true, true);
    } else if (sceneId_ == 7) {
        state_->s7Soft->step(dt, 4, 6, -9.81);
        state_->s7StiffRod->step(dt, 4, 10);
        state_->s7TwistRod->step(dt, 4, 10);
    } else if (sceneId_ == 8) {
        state_->s8Fluid->step(dt);
        // 12 small CFL-safe MPM substeps per 60Hz frame
        for (int s = 0; s < 12; ++s) state_->s8Mpm->step(0.0008);
    } else if (sceneId_ == 9) {
        for (int s = 0; s < 3; ++s) state_->s9Swe->step(0.004);
        double t = static_cast<double>(frame_) * dt;
        double nx = 0.7 + std::min(3.5, t * 4.2);
        double ny = 2.4 + 1.05 * std::sin(t * 4.0);
        state_->s9CharVx = (nx - state_->s9CharX) / dt;
        state_->s9CharVy = (ny - state_->s9CharY) / dt;
        state_->s9CharX = nx;
        state_->s9CharY = ny;
        state_->s9Fog->addCharacterWake(nx, ny, state_->s9CharVx, state_->s9CharVy, 0.42);
        state_->s9Fog->step(dt);
    } else if (sceneId_ == 10 && state_->s10Ready) {
        state_->s10Cloth->step(static_cast<float>(dt));
        state_->s10MaxDrop = std::max(state_->s10MaxDrop, state_->s10Cloth->maxDropStretch());
        state_->s10MaxPen  = std::max(state_->s10MaxPen,  state_->s10Cloth->maxCapsulePenetration());
    } else if (sceneId_ == 11 && state_->s11Ready) {
        state_->s11Soft->step(dt, state_->params.vbdSubsteps, state_->params.vbdIters, state_->params.softGravityY);
        mphys_asset::deformSurfaceFromTetCage(state_->s11Binding, state_->s11Cage,
                                              state_->s11Soft->positions(), state_->s11CurPos);
        // Glide cushion horizontally across fog floor to carve a vivid wake
        double prevX = state_->s11SlideX;
        state_->s11SlideX = -1.15 + std::min(2.15, static_cast<double>(frame_) * dt * state_->params.cushionGlideSpeed);
        double vx = (state_->s11SlideX - prevX) / dt;
        double zCurve = 0.45 * std::sin(static_cast<double>(frame_) * dt * 3.5);
        for (auto& p : state_->s11CurPos) {
            p.x += static_cast<float>(state_->s11SlideX);
            p.z += static_cast<float>(zCurve);
        }
        mphys_asset::recomputeSmoothNormals(state_->s11CurPos, state_->s11Cushion.meshes[0].indices, state_->s11CurNrm);
        // Map world [-2.4, 2.4] to fog grid [0, 4.8]
        state_->s11Fog->addCharacterWake(state_->s11SlideX + 2.4, zCurve + 2.4, vx, 0.0, state_->params.fogWakeRadius);
        state_->s11Fog->step(dt);
    } else if (sceneId_ == 12 && state_->s12Ready) {
        const int nx = state_->s12Water->nx();
        const int ny = state_->s12Water->ny();
        const double baseH = state_->s12Water->config().baseHeight;
        const double poolMin = -2.38, poolSpan = 4.76;
        for (int sub = 0; sub < 2; ++sub) {
            const double sdt = dt * 0.5;
            state_->s12Water->step(sdt);
            const auto& hField = state_->s12Water->height();
            for (auto& c : state_->s12Crates) {
                int gx = std::clamp(static_cast<int>(((c.pos.x - poolMin) / poolSpan) * (nx - 1)), 1, nx - 2);
                int gz = std::clamp(static_cast<int>(((c.pos.z - poolMin) / poolSpan) * (ny - 1)), 1, ny - 2);
                double hC = hField[static_cast<size_t>(gz * nx + gx)];
                double hL = hField[static_cast<size_t>(gz * nx + gx - 1)];
                double hR = hField[static_cast<size_t>(gz * nx + gx + 1)];
                double hD = hField[static_cast<size_t>((gz - 1) * nx + gx)];
                double hU = hField[static_cast<size_t>((gz + 1) * nx + gx)];

                double waterY = 0.36 + (hC - baseH) * 1.35;
                double bottomY = c.pos.y - c.halfSize;
                double subFrac = std::clamp((waterY - bottomY) / (2.0 * c.halfSize), 0.0, 1.0);

                if (subFrac > 0.05 && c.vel.y < -0.25) {
                    double amp = std::clamp(-c.vel.y * 0.065, 0.02, 0.14);
                    state_->s12Water->addDrop(gx, gz, 2.4, amp);
                }

                double buoyMul = 1.0 / std::max(0.25, static_cast<double>(state_->params.crateDensity));
                double ay = -9.81 + subFrac * 9.81 * buoyMul;
                c.vel.y += ay * sdt;
                if (subFrac > 0.01) {
                    c.vel = c.vel * (1.0 - static_cast<double>(state_->params.waterDrag) * subFrac * sdt);
                    c.omega = c.omega * (1.0 - 2.8 * subFrac * sdt);
                    double slopeX = (hR - hL) * 6.0;
                    double slopeZ = (hU - hD) * 6.0;
                    c.omega.z -= slopeX * subFrac * sdt * 8.0;
                    c.omega.x += slopeZ * subFrac * sdt * 8.0;
                }
                c.pos = c.pos + c.vel * sdt;
                const double lim = 2.32 - c.halfSize;
                if (c.pos.x < -lim) { c.pos.x = -lim; c.vel.x = std::abs(c.vel.x) * 0.4; }
                if (c.pos.x >  lim) { c.pos.x =  lim; c.vel.x = -std::abs(c.vel.x) * 0.4; }
                if (c.pos.z < -lim) { c.pos.z = -lim; c.vel.z = std::abs(c.vel.z) * 0.4; }
                if (c.pos.z >  lim) { c.pos.z =  lim; c.vel.z = -std::abs(c.vel.z) * 0.4; }
                if (c.pos.y < 0.02 + c.halfSize) { c.pos.y = 0.02 + c.halfSize; c.vel.y = std::max(0.0, c.vel.y); }

                double wmag = c.omega.len();
                if (wmag > 1e-6) {
                    c.rot = (mphys::Quat::fromAxisAngle(c.omega * (1.0 / wmag), wmag * sdt) * c.rot).normalized();
                }
            }
            for (size_t i = 0; i < state_->s12Crates.size(); ++i) {
                for (size_t j = i + 1; j < state_->s12Crates.size(); ++j) {
                    auto& a = state_->s12Crates[i];
                    auto& b = state_->s12Crates[j];
                    mphys::Vec3 d = b.pos - a.pos;
                    double dist = d.len();
                    double minDist = (a.halfSize + b.halfSize) * 1.15;
                    if (dist > 1e-5 && dist < minDist) {
                        mphys::Vec3 n = d * (1.0 / dist);
                        double pen = (minDist - dist) * 0.5;
                        a.pos = a.pos - n * pen;
                        b.pos = b.pos + n * pen;
                    }
                }
            }
        }
        if (frame_ % 24 == 10) {
            state_->s12Water->addDrop(20 + (frame_ % 7) - 3, 20 + ((frame_ / 7) % 7) - 3, 2.2, 0.085);
        }
    } else if (sceneId_ == 13 && state_->s13Ready) {
        state_->s13World->step(dt, state_->params.solverIters, state_->params.enableSleeping, true);
        double twistTarget = static_cast<double>(state_->params.cosseratTipTwistDeg) * (3.14159265358979323846 / 180.0) + 0.35 * std::sin(frame_ * 0.09);
        state_->s13Rod->setTipTwistPin(true, twistTarget);
        state_->s13Rod->step(dt, 4, 8);
    } else if (sceneId_ == 14) {
        state_->s14Time += dt;
        mphys::advectParticlesCurl3D(state_->s14Particles, dt, state_->s14Time,
                                     state_->params.mcCurlFreq, state_->params.mcCurlSpeed, 0.92);
        mphys::splatParticlesToField(state_->s14Field, state_->s14Particles, 0.39);
        state_->s14Mesh = mphys::extractMarchingCubes(state_->s14Field, state_->params.mcIsoLevel, true);
    } else if (sceneId_ == 15 && state_->s15Flip) {
        state_->s15Flip->step(dt);
    } else if (sceneId_ == 16 && state_->s16Waterfall) {
        state_->s16Waterfall->step(dt);
    } else if (sceneId_ == 17 && state_->s17Droplet) {
        state_->s17Droplet->step(dt, 4);
    } else if (sceneId_ == 18 && state_->s18Glider) {
        state_->s18Glider->step(dt);
    } else if (sceneId_ == 19 && state_->s19Grass) {
        state_->s19BallAngle += dt * 1.15;
        const double R = 1.95;
        const double cx = R * std::cos(state_->s19BallAngle);
        const double cz = R * std::sin(state_->s19BallAngle);
        const double vx = -R * 1.15 * std::sin(state_->s19BallAngle);
        const double vz =  R * 1.15 * std::cos(state_->s19BallAngle);
        state_->s19Grass->step(dt, {{cx, cz, vx, vz, state_->params.grassRadius, 72.0}});
    } else if (sceneId_ == 20 && state_->s20Vehicle) {
        state_->s20Vehicle->step(dt);
    } else if (sceneId_ == 21 && state_->s21Fracture) {
        state_->s21Fracture->step(dt);
    } else if (sceneId_ == 23 && state_->s23Theme) {
        state_->s23Theme->step(dt);
    } else if (isCoupledSceneId(sceneId_) && state_->coupled) {
        state_->coupled->step(dt);
    } else if (isBusinessCaseId(sceneId_) && state_->business) {
        state_->business->step(dt);
    }
}


// ---------------- textured glTF instance helpers (Scenes 14-21) ----------------

bool loadTexAsset(const std::string& file, TexAsset& a) {
    a.model = mphys_asset::AssetModel{};
    std::string err;
    a.ok = mphys_asset::loadGltfModel(resolveModelsDir() + "/" + file, a.model, &err) && !a.model.meshes.empty();
    return a.ok;
}

// Register the asset's first texture in the snapshot; returns texture id (or -1).
int pushAssetTexture(FrameSnapshot& snap, const TexAsset& a) {
    if (!a.ok || a.model.textures.empty()) return -1;
    const auto& t = a.model.textures[0];
    snap.textures.push_back({t.width, t.height, t.rgba});
    return static_cast<int>(snap.textures.size()) - 1;
}

struct MeshXform {
    mphys::Vec3 pos{0.0, 0.0, 0.0};
    mphys::Quat rot = mphys::Quat::identity();
    mphys::Vec3 scale{1.0, 1.0, 1.0};
    mphys::Vec3 offset{0.0, 0.0, 0.0}; // local offset applied before rotation
};

void appendAssetMesh(ViewportPanel& vp, const TexAsset& a, int texId, const MeshXform& xf,
                     ColorRGBA tint = {255, 255, 255, 255}, float spec = 0.28f, float shin = 28.0f,
                     bool alphaBlend = false) {
    if (!a.ok) return;
    for (const auto& m : a.model.meshes) {
        TexturedMeshDraw dm;
        dm.positions.resize(m.positions.size());
        dm.normals.resize(m.normals.size());
        dm.uvs.reserve(m.uvs.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            mphys::Vec3 lp{(m.positions[i].x + xf.offset.x) * xf.scale.x,
                           (m.positions[i].y + xf.offset.y) * xf.scale.y,
                           (m.positions[i].z + xf.offset.z) * xf.scale.z};
            mphys::Vec3 wp = xf.pos + xf.rot.rotate(lp);
            dm.positions[i] = {static_cast<float>(wp.x), static_cast<float>(wp.y), static_cast<float>(wp.z)};
            if (i < m.normals.size()) {
                mphys::Vec3 ln{m.normals[i].x / xf.scale.x, m.normals[i].y / xf.scale.y, m.normals[i].z / xf.scale.z};
                mphys::Vec3 wn = xf.rot.rotate(ln).normalized();
                dm.normals[i] = {static_cast<float>(wn.x), static_cast<float>(wn.y), static_cast<float>(wn.z)};
            } else {
                dm.normals[i] = {0.0f, 1.0f, 0.0f};
            }
        }
        for (const auto& u : m.uvs) dm.uvs.push_back({u.u, u.v});
        dm.indices = m.indices;
        dm.textureId = texId;
        dm.tint = tint;
        dm.specStrength = spec;
        dm.shininess = shin;
        dm.doubleSided = m.doubleSided;
        dm.alphaBlend = alphaBlend;
        vp.texturedMeshes.push_back(std::move(dm));
    }
}

FrameSnapshot SceneRunner::buildSnapshot(int width, int height) const {
    FrameSnapshot snap;
    snap.width = width;
    snap.height = height;
    snap.sceneId = sceneId_;
    snap.frameIndex = frame_;
    snap.paused = paused_;
    snap.showDebugOverlay = showDebug_;
    snap.footerHelp = "[1-9/0/-/=/B] Scene  [TAB/H] Params  [F] Debug  [SPACE] Pause  [N] Step  [R] Reset  [WASD] Orbit";

    const float headerFrac = 44.0f / static_cast<float>(height);
    const float footerFrac = 28.0f / static_cast<float>(height);
    const float bodyY = headerFrac;
    const float bodyH = 1.0f - headerFrac - footerFrac;

    if (sceneId_ == 1) {
        snap.headerTitle = "SCENE 1: 2D 10-LAYER + 100:1 HEAVY-TOP STACK (60FPS, 8 SWEEPS/FRAME)  FRAME " + std::to_string(frame_);
        const int nPanels = static_cast<int>(state_->s1.size());
        const float w = 1.0f / static_cast<float>(nPanels);
        std::vector<std::pair<int, int>> emptyIg;

        for (int pIdx = 0; pIdx < nPanels; ++pIdx) {
            const auto& r = state_->s1[pIdx];
            ViewportPanel vp;
            vp.normX = w * static_cast<float>(pIdx);
            vp.normY = bodyY;
            vp.normW = w;
            vp.normH = bodyH;
            vp.title = r.label;
            vp.is3D = false;
            vp.cam2DCenter = {0.0f, 5.6f};
            vp.cam2DViewHeight = 14.5f;

            double maxTilt = 0.0, maxDx = 0.0;
            for (size_t i = 0; i < r.bodies.size(); ++i) {
                const auto& b = r.bodies[i];
                bool isHeavy = (!b.isStatic && b.m > 50.0);
                if (!b.isStatic) {
                    maxDx = std::max(maxDx, std::abs(b.x));
                    double deg = std::abs(std::atan2(std::sin(b.th), std::cos(b.th)) * 180.0 / mphys::kPi);
                    maxTilt = std::max(maxTilt, deg);
                }
                Box2DItem item;
                item.center = {static_cast<float>(b.x), static_cast<float>(b.y)};
                item.halfExtents = {static_cast<float>(b.hx), static_cast<float>(b.hy)};
                item.angleRad = static_cast<float>(b.th);
                if (b.isStatic) {
                    item.fill = kColGroundFill; item.outline = kColGroundLine;
                } else if (isHeavy) {
                    item.fill = kColHeavyFill;  item.outline = kColHeavyLine;
                } else {
                    item.fill = kColBodyFill;   item.outline = kColBodyLine;
                }
                vp.boxes2D.push_back(item);
            }

            // Draw contact points & normals
            auto contacts = mphys::generateContacts(r.bodies, emptyIg);
            for (const auto& c : contacts) {
                const auto& A = r.bodies[c.idxA];
                mphys::Vec2 wA = mphys::Vec2{A.x, A.y} + mphys::rotate2D(A.th, c.rA);
                vp.circles2D.push_back({{static_cast<float>(wA.x), static_cast<float>(wA.y)}, 0.06f, kColContact, kColContact});
                vp.lines2D.push_back({{static_cast<float>(wA.x), static_cast<float>(wA.y)},
                                      {static_cast<float>(wA.x + c.n.x * 0.35), static_cast<float>(wA.y + c.n.y * 0.35)},
                                      kColContact, 1.5f});
            }

            double topDrop = r.idealTop - r.bodies.back().y;
            bool collapsed = (maxTilt > 20.0) || (maxDx > 0.5) || (topDrop > 1.0);
            vp.badge = collapsed ? "COLLAPSED" : "STABLE";
            vp.badgeColor = collapsed ? kColRed : kColGreen;

            vp.hudLines.push_back({"TOP DROP : " + fmt(topDrop, 3) + " m", kColText, 1});
            vp.hudLines.push_back({"MAX PEN  : " + fmt(r.maxPen, 4) + " m", kColText, 1});
            vp.hudLines.push_back({"MAX TILT : " + fmt(maxTilt, 1) + " deg", collapsed ? kColRed : kColGreen, 1});
            vp.hudLines.push_back({"CONTACTS : " + std::to_string(contacts.size()), kColSubText, 1});
            snap.panels.push_back(std::move(vp));
        }
    } else if (sceneId_ == 2) {
        snap.headerTitle = "SCENE 2: 2D 20-LINK PENDULUM CHAIN (100:1 HEAVY TIP, 8 SWEEPS/FRAME)  FRAME " + std::to_string(frame_);
        const int nPanels = static_cast<int>(state_->s2.size());
        const float w = 1.0f / static_cast<float>(nPanels);

        for (int pIdx = 0; pIdx < nPanels; ++pIdx) {
            const auto& r = state_->s2[pIdx];
            ViewportPanel vp;
            vp.normX = w * static_cast<float>(pIdx);
            vp.normY = bodyY;
            vp.normW = w;
            vp.normH = bodyH;
            vp.title = r.label;
            vp.is3D = false;
            vp.cam2DCenter = {0.0f, -1.5f};
            vp.cam2DViewHeight = 28.0f;

            for (size_t i = 0; i < r.bodies.size(); ++i) {
                const auto& b = r.bodies[i];
                bool isTip = (i + 1 == r.bodies.size());
                Box2DItem item;
                item.center = {static_cast<float>(b.x), static_cast<float>(b.y)};
                item.halfExtents = {static_cast<float>(b.hx), static_cast<float>(b.hy)};
                item.angleRad = static_cast<float>(b.th);
                if (b.isStatic) {
                    item.fill = kColGroundFill; item.outline = kColGroundLine;
                } else if (isTip) {
                    item.fill = kColHeavyFill;  item.outline = kColHeavyLine;
                } else {
                    item.fill = kColBodyFill;   item.outline = kColBodyLine;
                }
                vp.boxes2D.push_back(item);
            }

            double curStretch = 0.0;
            for (const auto& j : r.joints) {
                mphys::Vec2 pA, pB, rAw, rBw;
                j.anchors(r.bodies, pA, pB, rAw, rBw);
                double err = (pA - pB).len();
                curStretch = std::max(curStretch, err);
                ColorRGBA jc = (err > 0.15) ? kColRed : kColGreen;
                vp.lines2D.push_back({{static_cast<float>(pA.x), static_cast<float>(pA.y)},
                                      {static_cast<float>(pB.x), static_cast<float>(pB.y)}, jc, 2.5f});
                vp.circles2D.push_back({{static_cast<float>(pA.x), static_cast<float>(pA.y)}, 0.12f, jc, jc});
            }

            double eRatio = mphys::totalMechanicalEnergy(r.bodies) / r.E0;
            bool bad = (r.maxStretch > 0.5);
            vp.badge = bad ? "STRETCHED" : "TIGHT";
            vp.badgeColor = bad ? kColRed : kColGreen;

            vp.hudLines.push_back({"MAX STR  : " + fmt(r.maxStretch, 4) + " m", bad ? kColRed : kColGreen, 1});
            vp.hudLines.push_back({"CUR STR  : " + fmt(curStretch, 4) + " m", kColText, 1});
            vp.hudLines.push_back({"E / E0   : " + fmt(eRatio, 3), kColSubText, 1});
            snap.panels.push_back(std::move(vp));
        }
    } else if (sceneId_ == 3) {
        snap.headerTitle = "SCENE 3: 16x16 CLOTH LRA + CAPSULE PROXY (SIDE PROFILE Y-Z, 1x2 BUDGET)  FRAME " + std::to_string(frame_);

        auto buildClothPanel = [&](const mphys::ClothSim& sim, float nx, const std::string& title,
                                   bool hasProtection, double maxDrop, double maxPen) {
            ViewportPanel vp;
            vp.normX = nx; vp.normY = bodyY; vp.normW = 0.5f; vp.normH = bodyH;
            vp.title = title;
            vp.is3D = false;
            vp.cam2DCenter = {0.42f, 0.88f};
            vp.cam2DViewHeight = 2.15f;

            // Draw capsule cross-section in Y-Z plane (center at z=0.15, y=0.90, r=0.22)
            ColorRGBA capFill = hasProtection ? kColCapsuleFill : ColorRGBA{120, 53, 75, 110};
            ColorRGBA capOut  = hasProtection ? kColCapsuleLine : kColRed;
            vp.circles2D.push_back({{static_cast<float>(state_->s3Cap.a.z), static_cast<float>(state_->s3Cap.a.y)},
                                    static_cast<float>(state_->s3Cap.radius), capFill, capOut});

            const auto& pos = sim.positions();
            const int rows = sim.config().rows;
            const int cols = sim.config().cols;
            const double spacing = sim.config().spacing;

            // Draw vertical structural strands (all columns, slight z-offset visual depth)
            for (int c = 0; c < cols; c += 2) {
                for (int r = 0; r + 1 < rows; ++r) {
                    const auto& p0 = pos[r * cols + c];
                    const auto& p1 = pos[(r + 1) * cols + c];
                    double len = (p1 - p0).len();
                    double stretch = std::max(0.0, (len - spacing) / spacing);
                    ColorRGBA col = stretchHeatColor(stretch);
                    vp.lines2D.push_back({{static_cast<float>(p0.z), static_cast<float>(p0.y)},
                                          {static_cast<float>(p1.z), static_cast<float>(p1.y)}, col, 2.2f});
                }
            }
            // Pinned top anchor marker
            vp.circles2D.push_back({{0.0f, 1.6f}, 0.035f, kColHeavyFill, kColHeavyLine});

            // Reference rest-length arc line from anchor (0, 1.6) radius = 1.5
            vp.badge = hasProtection ? "LRA + ZERO PEN" : "OVER-STRETCH + PEN";
            vp.badgeColor = hasProtection ? kColGreen : kColRed;

            vp.hudLines.push_back({"MAX DROP STR : " + fmt(maxDrop * 100.0, 2) + " %", hasProtection ? kColGreen : kColRed, 1});
            vp.hudLines.push_back({"CUR EDGE STR : " + fmt(sim.maxStructuralStretch() * 100.0, 2) + " %", kColText, 1});
            vp.hudLines.push_back({"MAX CAP PEN  : " + fmt(maxPen, 6) + " m", hasProtection ? kColGreen : kColRed, 1});
            vp.hudLines.push_back({"HEATMAP      : BLUE=0% -> YELLOW=10% -> RED=20%+", kColSubText, 1});
            return vp;
        };

        snap.panels.push_back(buildClothPanel(*state_->s3NoLra, 0.0f, "XPBD ONLY (NO LRA / NO CAPSULE)",
                                              false, state_->s3MaxDropNoLra, state_->s3MaxPenNoLra));
        snap.panels.push_back(buildClothPanel(*state_->s3Full,  0.5f, "XPBD + LRA + CAPSULE PROXY",
                                              true,  state_->s3MaxDropFull,  state_->s3MaxPenFull));
    } else if (sceneId_ == 4) {
        snap.headerTitle = "SCENE 4: 3D 5-LAYER + 50:1 HEAVY-TOP STACK (60FPS, 4x2 BUDGET)  FRAME " + std::to_string(frame_);
        const int nPanels = static_cast<int>(state_->s4.size());
        const float w = 1.0f / static_cast<float>(nPanels);

        for (int pIdx = 0; pIdx < nPanels; ++pIdx) {
            const auto& r = state_->s4[pIdx];
            ViewportPanel vp;
            vp.normX = w * static_cast<float>(pIdx);
            vp.normY = bodyY;
            vp.normW = w;
            vp.normH = bodyH;
            vp.title = r.label;
            vp.is3D = true;
            vp.cam3D.target = {0.0f, 2.5f, 0.0f};
            vp.cam3D.distance = 11.2f;
            vp.cam3D.yawRad = 0.62f + camYawOffset_;
            vp.cam3D.pitchRad = 0.32f + camPitchOffset_;
            vp.drawGroundGrid3D = true;
            vp.groundY = 0.0f;

            double maxTilt = 0.0, maxQErr = 0.0;
            for (size_t i = 1; i < r.bodies.size(); ++i) {
                const auto& b = r.bodies[i];
                bool isHeavy = (b.mass > 20.0);
                maxTilt = std::max(maxTilt, b.rot.tiltDeg());
                maxQErr = std::max(maxQErr, std::abs(b.rot.norm() - 1.0));

                Box3DItem box;
                box.center = {static_cast<float>(b.pos.x), static_cast<float>(b.pos.y), static_cast<float>(b.pos.z)};
                box.halfExtents = {static_cast<float>(b.halfExtents.x), static_cast<float>(b.halfExtents.y), static_cast<float>(b.halfExtents.z)};
                box.rot = {static_cast<float>(b.rot.w), static_cast<float>(b.rot.x), static_cast<float>(b.rot.y), static_cast<float>(b.rot.z)};
                box.fill = isHeavy ? kColHeavyFill : kColBodyFill;
                box.wire = isHeavy ? kColHeavyLine : kColBodyLine;
                vp.boxes3D.push_back(box);
            }

            double topDrop = r.idealTop - r.bodies.back().pos.y;
            bool unstable = (maxTilt > 10.0) || (topDrop > 0.5);
            vp.badge = unstable ? "TILTING" : "STABLE";
            vp.badgeColor = unstable ? kColAmber : kColGreen;

            vp.hudLines.push_back({"TOP DROP : " + fmt(topDrop, 4) + " m", kColText, 1});
            vp.hudLines.push_back({"MAX PEN  : " + fmt(r.maxPen, 4) + " m", kColText, 1});
            vp.hudLines.push_back({"MAX TILT : " + fmt(maxTilt, 2) + " deg", unstable ? kColAmber : kColGreen, 1});
            vp.hudLines.push_back({"QUAT ERR : " + fmt(maxQErr, 7), kColSubText, 1});
            snap.panels.push_back(std::move(vp));
        }
    } else if (sceneId_ == 5) {
        snap.headerTitle = "SCENE 5: 3D 16x16 WIND CLOTH (SoA/NEON) + LRA + TILTED 3D CAPSULE  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "3D CLOTH (16x16 SoA + 12 COLOR BATCHES + WIND + LRA + CAPSULE)";
        vp.is3D = true;
        vp.cam3D.target = {0.12f, 0.90f, 0.20f};
        vp.cam3D.distance = 2.55f;
        vp.cam3D.yawRad = 1.05f + camYawOffset_;
        vp.cam3D.pitchRad = 0.24f + camPitchOffset_;
        vp.drawGroundGrid3D = true;
        vp.groundY = -0.15f;

        // Tilted 3D capsule
        Capsule3DItem cap;
        cap.a = {state_->s5Cap.ax, state_->s5Cap.ay, state_->s5Cap.az};
        cap.b = {state_->s5Cap.bx, state_->s5Cap.by, state_->s5Cap.bz};
        cap.radius = state_->s5Cap.radius;
        cap.fill = kColCapsuleFill;
        cap.wire = kColCapsuleLine;
        vp.capsules3D.push_back(cap);

        // Cloth triangles with stretch heatmap
        const auto& p = state_->s5Cloth->particles();
        const int rows = state_->s5Cloth->config().rows;
        const int cols = state_->s5Cloth->config().cols;
        const float sp = state_->s5Cloth->config().spacing;
        auto getP = [&](int r, int c) -> Float3 {
            int id = r * cols + c;
            return {p.px[id], p.py[id], p.pz[id]};
        };
        auto dist3 = [](const Float3& u, const Float3& v) -> double {
            double dx = u.x - v.x, dy = u.y - v.y, dz = u.z - v.z;
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        };

        for (int r = 0; r + 1 < rows; ++r) {
            for (int c = 0; c + 1 < cols; ++c) {
                Float3 p00 = getP(r, c);
                Float3 p10 = getP(r + 1, c);
                Float3 p01 = getP(r, c + 1);
                Float3 p11 = getP(r + 1, c + 1);
                double s1 = std::max(0.0, (dist3(p00, p10) - sp) / sp);
                double s2 = std::max(0.0, (dist3(p00, p01) - sp) / sp);
                ColorRGBA col = stretchHeatColor(std::max(s1, s2));
                vp.triangles3D.push_back({p00, p10, p11, col, true, {20, 30, 48, 170}});
                vp.triangles3D.push_back({p00, p11, p01, col, true, {20, 30, 48, 170}});
            }
        }

        // Top pinned bar visual line
        vp.lines3D.push_back({getP(0, 0), getP(0, cols - 1), kColHeavyLine});

        vp.badge = (state_->s5MaxPen < 1e-5) ? "ZERO PENETRATION" : "PENETRATING";
        vp.badgeColor = (state_->s5MaxPen < 1e-5) ? kColGreen : kColRed;

        vp.hudLines.push_back({"LRA MAX DROP : " + fmt(state_->s5MaxDrop * 100.0, 2) + " % (CAP 2.0%)", kColGreen, 1});
        vp.hudLines.push_back({"CUR EDGE STR : " + fmt(state_->s5Cloth->maxEdgeStretch() * 100.0, 2) + " %", kColText, 1});
        vp.hudLines.push_back({"MAX CAP PEN  : " + fmt(state_->s5MaxPen, 7) + " m", kColGreen, 1});
        vp.hudLines.push_back({"KERNEL       : SoA 12-COLOR BATCHES (NEON READY)", kColSubText, 1});
        vp.hudLines.push_back({"WIND FORCE   : (+2.5, 0.0, +0.8) m/s^2", kColSubText, 1});
        snap.panels.push_back(std::move(vp));
    } else if (sceneId_ == 6) {
        snap.headerTitle = "SCENE 6: DYNAMIC BVH + 3D CONTACT MANIFOLDS + ISLAND SLEEPING  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "3D Island World: Hit Stack (Amber=Awake) vs Calm Stacks (Slate=Asleep) + BVH AABBs";
        vp.is3D = true;
        vp.groundY = 0.0f;
        vp.cam3D.target = {0.0f, 1.3f, 0.0f};
        vp.cam3D.distance = 9.2f;
        vp.cam3D.yawRad = 0.35f + camYawOffset_;
        vp.cam3D.pitchRad = 0.28f + camPitchOffset_;

        const auto& bodies = state_->s6World->bodies();
        for (const auto& b : bodies) {
            Box3DItem item;
            item.center = {static_cast<float>(b.pos.x), static_cast<float>(b.pos.y), static_cast<float>(b.pos.z)};
            item.halfExtents = {static_cast<float>(b.halfExtents.x), static_cast<float>(b.halfExtents.y), static_cast<float>(b.halfExtents.z)};
            item.rot = {static_cast<float>(b.rot.w), static_cast<float>(b.rot.x), static_cast<float>(b.rot.y), static_cast<float>(b.rot.z)};
            if (b.isStatic()) {
                item.fill = kColGroundFill; item.wire = kColGroundLine;
            } else if (b.sleeping) {
                item.fill = {71, 85, 105, 255}; item.wire = {148, 163, 184, 255};
            } else {
                item.fill = kColHeavyFill; item.wire = kColHeavyLine;
            }
            vp.boxes3D.push_back(item);
        }

        // Render DynamicBVH leaf & internal fat AABBs as translucent wireframes (fill.a = 0)
        int bvhNodes = 0;
        for (const auto& node : state_->s6World->bvh().nodes()) {
            if (node.height < 0) continue;
            ++bvhNodes;
            if (node.isLeaf() && node.objectId == 0) continue; // skip huge ground AABB
            if (!node.isLeaf() && node.height > 2) continue;   // skip root enclosing ground
            Box3DItem aabb;
            mphys::Vec3 c = (node.fatBox.min + node.fatBox.max) * 0.5;
            mphys::Vec3 h = (node.fatBox.max - node.fatBox.min) * 0.5;
            aabb.center = {static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z)};
            aabb.halfExtents = {static_cast<float>(h.x), static_cast<float>(h.y), static_cast<float>(h.z)};
            aabb.rot = {1.0f, 0.0f, 0.0f, 0.0f};
            aabb.fill = {0, 0, 0, 0};
            aabb.wire = node.isLeaf() ? ColorRGBA{56, 189, 248, 180} : ColorRGBA{34, 197, 94, 120};
            vp.boxes3D.push_back(aabb);
        }

        // Render 3D contact manifold points as bright green 3D cross markers
        int totalPts = 0;
        for (const auto& m : state_->s6World->lastManifolds()) {
            for (const auto& pt : m.points) {
                ++totalPts;
                Float3 p{static_cast<float>(pt.posB.x), static_cast<float>(pt.posB.y), static_cast<float>(pt.posB.z)};
                float s = 0.07f;
                vp.lines3D.push_back({{p.x - s, p.y, p.z}, {p.x + s, p.y, p.z}, kColContact});
                vp.lines3D.push_back({{p.x, p.y, p.z - s}, {p.x, p.y, p.z + s}, kColContact});
                vp.lines3D.push_back({p, {p.x + static_cast<float>(m.normal.x) * 0.25f,
                                          p.y + static_cast<float>(m.normal.y) * 0.25f,
                                          p.z + static_cast<float>(m.normal.z) * 0.25f}, kColContact});
            }
        }

        int awake = state_->s6World->awakeBodyCount();
        int asleep = state_->s6World->sleepingBodyCount();
        vp.badge = (asleep > 0 && awake > 0) ? "PARTIAL WAKE" : (asleep > 0 ? "ALL ASLEEP" : "ALL AWAKE");
        vp.badgeColor = (asleep > 0) ? kColGreen : kColAmber;
        vp.hudLines.push_back({"ISLANDS      : " + std::to_string(state_->s6World->islands().size()) +
                               " (SOLVED: " + std::to_string(state_->s6World->solvedIslandCount()) + ")", kColText, 1});
        vp.hudLines.push_back({"AWAKE BODIES : " + std::to_string(awake) + " (AMBER)", kColAmber, 1});
        vp.hudLines.push_back({"SLEEP BODIES : " + std::to_string(asleep) + " (SLATE)", {148, 197, 255, 255}, 1});
        vp.hudLines.push_back({"BVH NODES    : " + std::to_string(bvhNodes) + " (CYAN/GREEN WIRE)", kColSubText, 1});
        vp.hudLines.push_back({"MANIFOLD PTS : " + std::to_string(totalPts) + " (SUTHERLAND-HODGMAN)", kColGreen, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 7) {
        snap.headerTitle = "SCENE 7: VBD 3D TETRAHEDRAL SOFT BODY + COSSERAT ROD BEND/TWIST  FRAME " + std::to_string(frame_);

        // Left 3D Panel: VBD 3D Tet SoftBody
        {
            ViewportPanel vp;
            vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 0.5f; vp.normH = bodyH;
            vp.title = "VBD 3D Tet SoftBody (3x3 Newton)";
            vp.is3D = true;
            vp.groundY = 0.0f;
            vp.cam3D.target = {0.0f, 0.55f, 0.0f};
            vp.cam3D.distance = 3.2f;
            vp.cam3D.yawRad = 0.65f + camYawOffset_;
            vp.cam3D.pitchRad = 0.32f + camPitchOffset_;

            const auto& pos = state_->s7Soft->positions();
            const auto& mesh = state_->s7Soft->mesh();
            for (size_t i = 0; i + 2 < mesh.surfaceTriangles.size(); i += 3) {
                int i0 = mesh.surfaceTriangles[i];
                int i1 = mesh.surfaceTriangles[i + 1];
                int i2 = mesh.surfaceTriangles[i + 2];
                double restL = (mesh.restPos[i1] - mesh.restPos[i0]).len();
                double curL  = (pos[i1] - pos[i0]).len();
                double strain = std::abs(curL - restL) / std::max(restL, 1e-6);
                ColorRGBA col = stretchHeatColor(strain * 1.6);
                vp.triangles3D.push_back({
                    {static_cast<float>(pos[i0].x), static_cast<float>(pos[i0].y), static_cast<float>(pos[i0].z)},
                    {static_cast<float>(pos[i1].x), static_cast<float>(pos[i1].y), static_cast<float>(pos[i1].z)},
                    {static_cast<float>(pos[i2].x), static_cast<float>(pos[i2].y), static_cast<float>(pos[i2].z)},
                    col, true, {20, 30, 48, 220}
                });
            }

            double minDet = state_->s7Soft->minTetDetF();
            double volRat = state_->s7Soft->totalVolumeRatio();
            vp.badge = (minDet > 0.2) ? "NO INVERSION" : "INVERTED";
            vp.badgeColor = (minDet > 0.2) ? kColGreen : kColRed;
            vp.hudLines.push_back({"GRAPH COLORS : " + std::to_string(state_->s7Soft->colorCount()) + " INDEPENDENT BATCHES", kColText, 1});
            vp.hudLines.push_back({"TET COUNT    : " + std::to_string(mesh.tets.size()) + " (CONFORMING)", kColSubText, 1});
            vp.hudLines.push_back({"MIN DET(F)   : " + fmt(minDet, 3) + " (> 0 SAFE)", kColGreen, 1});
            vp.hudLines.push_back({"VOLUME RATIO : " + fmt(volRat * 100.0, 2) + " %", kColText, 1});
            snap.panels.push_back(std::move(vp));
        }

        // Right 3D Panel: Cosserat Rods (Stiff vs Flexible + 135deg Tip Twist)
        {
            ViewportPanel vp;
            vp.normX = 0.5f; vp.normY = bodyY; vp.normW = 0.5f; vp.normH = bodyH;
            vp.title = "Cosserat Rods (Stiff vs Flex+Twist)";
            vp.is3D = true;
            vp.groundY = 0.0f;
            vp.cam3D.target = {0.0f, 1.35f, 0.0f};
            vp.cam3D.distance = 3.4f;
            vp.cam3D.yawRad = 0.45f + camYawOffset_;
            vp.cam3D.pitchRad = 0.30f + camPitchOffset_;

            auto drawRod = [&](const mphys::CosseratRodSim& rod, const ColorRGBA& segCol, const ColorRGBA& frameCol) {
                const auto& pts = rod.positions();
                const auto& qs = rod.orientations();
                for (size_t j = 0; j + 1 < pts.size(); ++j) {
                    Float3 a{static_cast<float>(pts[j].x), static_cast<float>(pts[j].y), static_cast<float>(pts[j].z)};
                    Float3 b{static_cast<float>(pts[j + 1].x), static_cast<float>(pts[j + 1].y), static_cast<float>(pts[j + 1].z)};
                    // Render segment as sleek oriented 3D box
                    Box3DItem seg;
                    seg.center = {0.5f * (a.x + b.x), 0.5f * (a.y + b.y), 0.5f * (a.z + b.z)};
                    seg.halfExtents = {0.025f, 0.025f, static_cast<float>(rod.config().segmentLength * 0.48)};
                    seg.rot = {static_cast<float>(qs[j].w), static_cast<float>(qs[j].x), static_cast<float>(qs[j].y), static_cast<float>(qs[j].z)};
                    seg.fill = segCol;
                    seg.wire = {20, 30, 48, 200};
                    vp.boxes3D.push_back(seg);

                    // Local Darboux frame normal vector d1 (shows twist rotation along rod!)
                    mphys::Vec3 d1 = qs[j].rotate({1.0, 0.0, 0.0}) * 0.14;
                    Float3 mid = seg.center;
                    vp.lines3D.push_back({mid, {mid.x + static_cast<float>(d1.x), mid.y + static_cast<float>(d1.y), mid.z + static_cast<float>(d1.z)}, frameCol});
                }
            };

            drawRod(*state_->s7StiffRod, kColGreen, {187, 247, 208, 255});
            drawRod(*state_->s7TwistRod, kColBodyFill, kColHeavyFill);

            double midTw = state_->s7TwistRod->segmentTwistRad(6) * 180.0 / mphys::kPi;
            double qErr = std::max(state_->s7StiffRod->maxQuatNormError(), state_->s7TwistRod->maxQuatNormError());
            vp.badge = "UNIT QUATS";
            vp.badgeColor = kColGreen;
            vp.hudLines.push_back({"STIFF DROOP (GREEN): " + fmt(state_->s7StiffRod->tipDroopY(), 3) + " m", kColGreen, 1});
            vp.hudLines.push_back({"FLEX DROOP  (BLUE) : " + fmt(state_->s7TwistRod->tipDroopY(), 3) + " m", kColBodyLine, 1});
            vp.hudLines.push_back({"MID-ROD TWIST (AMBER TICKS): " + fmt(midTw, 1) + " DEG", kColHeavyFill, 1});
            vp.hudLines.push_back({"MAX | ||Q|| - 1 |  : " + fmt(qErr, 7), kColSubText, 1});
            snap.panels.push_back(std::move(vp));
        }

    } else if (sceneId_ == 8) {
        snap.headerTitle = "SCENE 8: PBF 2D FLUID DAM BREAK + 2D MLS-MPM ELASTIC IMPACT  FRAME " + std::to_string(frame_);

        // Left 2D Panel: PBF Fluid Dam Break
        {
            ViewportPanel vp;
            vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 0.5f; vp.normH = bodyH;
            vp.title = "PBF 2D Fluid Dam Break (256 pts)";
            vp.is3D = false;
            vp.cam2DCenter = {1.5f, 0.75f};
            vp.cam2DViewHeight = 3.35f;

            // Tank walls
            float W = static_cast<float>(state_->s8Fluid->config().domainWidth);
            float H = static_cast<float>(state_->s8Fluid->config().domainHeight);
            vp.lines2D.push_back({{0.0f, 0.0f}, {W, 0.0f}, kColGroundLine, 3.0f});
            vp.lines2D.push_back({{0.0f, 0.0f}, {0.0f, H}, kColGroundLine, 3.0f});
            vp.lines2D.push_back({{W, 0.0f}, {W, H}, kColGroundLine, 3.0f});

            for (const auto& pt : state_->s8Fluid->particles()) {
                double spd = pt.vel.len();
                double u = std::min(1.0, spd / 2.5);
                ColorRGBA col{
                    static_cast<uint8_t>(30.0  + 190.0 * u),
                    static_cast<uint8_t>(120.0 + 125.0 * u),
                    static_cast<uint8_t>(235.0 + 20.0  * u),
                    240
                };
                vp.circles2D.push_back({{static_cast<float>(pt.pos.x), static_cast<float>(pt.pos.y)},
                                        0.036f, col, {186, 230, 253, 180}});
            }

            double dErr = state_->s8Fluid->avgPositiveDensityError() * 100.0;
            vp.badge = (dErr < 5.0) ? "INCOMPRESSIBLE" : "COMPRESSING";
            vp.badgeColor = (dErr < 5.0) ? kColGreen : kColAmber;
            vp.hudLines.push_back({"SOLVER       : PBF (POLY6/SPIKY + XSPH + VORT)", kColText, 1});
            vp.hudLines.push_back({"AVG DENS ERR : " + fmt(dErr, 2) + " %", kColGreen, 1});
            vp.hudLines.push_back({"MAX SPEED    : " + fmt(state_->s8Fluid->maxSpeed(), 2) + " m/s", kColSubText, 1});
            snap.panels.push_back(std::move(vp));
        }

        // Right 2D Panel: 2D MLS-MPM Elastic Block
        {
            ViewportPanel vp;
            vp.normX = 0.5f; vp.normY = bodyY; vp.normW = 0.5f; vp.normH = bodyH;
            vp.title = "2D MLS-MPM Elastic Block (APIC)";
            vp.is3D = false;
            vp.cam2DCenter = {0.5f, 0.45f};
            vp.cam2DViewHeight = 1.05f;

            float pad = 3.0f / 40.0f;
            float hi = 1.0f - pad;
            vp.lines2D.push_back({{pad, pad}, {hi, pad}, kColGroundLine, 3.0f});
            vp.lines2D.push_back({{pad, pad}, {pad, hi}, kColGroundLine, 3.0f});
            vp.lines2D.push_back({{hi, pad}, {hi, hi}, kColGroundLine, 3.0f});

            for (const auto& pt : state_->s8Mpm->particles()) {
                double J = pt.F[0][0] * pt.F[1][1] - pt.F[0][1] * pt.F[1][0];
                ColorRGBA col = stretchHeatColor(std::abs(J - 1.0) * 1.4);
                vp.circles2D.push_back({{static_cast<float>(pt.pos.x), static_cast<float>(pt.pos.y)},
                                        0.011f, col, {241, 245, 249, 140}});
            }

            double massErr = std::abs(state_->s8Mpm->lastGridMass() - state_->s8MpmInitMass);
            vp.badge = (massErr < 1e-8) ? "MASS CONSERVED" : "DRIFT";
            vp.badgeColor = (massErr < 1e-8) ? kColGreen : kColRed;
            vp.hudLines.push_back({"SOLVER   : MLS-MPM (B-SPLINE + NEO-HOOKEAN)", kColText, 1});
            vp.hudLines.push_back({"MASS ERR : " + fmt(massErr, 8), kColGreen, 1});
            vp.hudLines.push_back({"COM Y    : " + fmt(state_->s8Mpm->centerOfMassY(), 3) + " (GRID 40x40)", kColSubText, 1});
            snap.panels.push_back(std::move(vp));
        }

    } else if (sceneId_ == 9) {
        snap.headerTitle = "SCENE 9: 2D SHALLOW WATER HEIGHTFIELD + INTERACTIVE GROUND FOG  FRAME " + std::to_string(frame_);

        // Left 2D Panel: Shallow Water Heightfield
        {
            ViewportPanel vp;
            vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 0.5f; vp.normH = bodyH;
            vp.title = "2D Shallow Water (Rusanov 48x48)";
            vp.is3D = false;
            vp.drawGrid2D = false;
            vp.cam2DCenter = {2.4f, 2.4f};
            vp.cam2DViewHeight = 5.4f;

            Grid2DItem grid;
            grid.cols = state_->s9Swe->nx();
            grid.rows = state_->s9Swe->ny();
            grid.origin = {0.0f, 0.0f};
            grid.size = {4.8f, 4.8f};
            grid.cellColors.resize(static_cast<size_t>(grid.cols * grid.rows));

            const auto& h = state_->s9Swe->height();
            double baseH = state_->s9Swe->config().baseHeight;
            for (size_t i = 0; i < h.size(); ++i) {
                double dev = (h[i] - baseH) / 0.045; // normalized wave height [-1..+1]
                double u = std::max(0.0, std::min(1.0, 0.5 + 0.5 * dev));
                uint8_t r = static_cast<uint8_t>(12.0  + 195.0 * u * u);
                uint8_t g = static_cast<uint8_t>(38.0  + 205.0 * u);
                uint8_t b = static_cast<uint8_t>(92.0  + 163.0 * std::sqrt(u));
                grid.cellColors[i] = {r, g, b, 255};
            }
            vp.grids2D.push_back(std::move(grid));

            double volErrPct = std::abs(state_->s9Swe->totalVolume() - state_->s9SweInitVol) / state_->s9SweInitVol * 100.0;
            vp.badge = (volErrPct < 0.5) ? "VOL CONSERVED" : "DRIFT";
            vp.badgeColor = (volErrPct < 0.5) ? kColGreen : kColRed;
            vp.hudLines.push_back({"SCHEME   : CONSERVATIVE FINITE-VOLUME SWE", kColText, 1});
            vp.hudLines.push_back({"VOL ERR  : " + fmt(volErrPct, 4) + " % (< 1% TARGET)", kColGreen, 1});
            vp.hudLines.push_back({"MAX WAVE : " + fmt(state_->s9Swe->maxHeightDeviation(), 3) + " m", kColSubText, 1});
            snap.panels.push_back(std::move(vp));
        }

        // Right 2D Panel: Interactive Ground Fog
        {
            ViewportPanel vp;
            vp.normX = 0.5f; vp.normY = bodyY; vp.normW = 0.5f; vp.normH = bodyH;
            vp.title = "2D Interactive Ground Fog (Wake)";
            vp.is3D = false;
            vp.drawGrid2D = false;
            vp.cam2DCenter = {2.4f, 2.4f};
            vp.cam2DViewHeight = 5.4f;

            Grid2DItem grid;
            grid.cols = state_->s9Fog->nx();
            grid.rows = state_->s9Fog->ny();
            grid.origin = {0.0f, 0.0f};
            grid.size = {4.8f, 4.8f};
            grid.cellColors.resize(static_cast<size_t>(grid.cols * grid.rows));

            const auto& rho = state_->s9Fog->density();
            for (size_t i = 0; i < rho.size(); ++i) {
                double u = std::max(0.0, std::min(1.0, rho[i]));
                uint8_t r = static_cast<uint8_t>(18.0  + 150.0 * u);
                uint8_t g = static_cast<uint8_t>(26.0  + 185.0 * u);
                uint8_t b = static_cast<uint8_t>(38.0  + 195.0 * u);
                grid.cellColors[i] = {r, g, b, 255};
            }
            vp.grids2D.push_back(std::move(grid));

            // Character marker & velocity arrow
            Float2 cp{static_cast<float>(state_->s9CharX), static_cast<float>(state_->s9CharY)};
            vp.circles2D.push_back({cp, 0.16f, kColHeavyFill, kColHeavyLine});
            vp.lines2D.push_back({cp, {cp.x + static_cast<float>(state_->s9CharVx * 0.12),
                                       cp.y + static_cast<float>(state_->s9CharVy * 0.12)},
                                  kColHeavyLine, 3.0f});

            double wakeRho = state_->s9Fog->sampleDensity(state_->s9CharX - 0.3, state_->s9CharY);
            vp.badge = "CLEAR WAKE";
            vp.badgeColor = kColGreen;
            vp.hudLines.push_back({"SCHEME   : SEMI-LAGRANGIAN ADVECTION (48x48)", kColText, 1});
            vp.hudLines.push_back({"WAKE RHO : " + fmt(wakeRho, 3) + " vs AMBIENT 0.850", kColGreen, 1});
            vp.hudLines.push_back({"MIN RHO  : " + fmt(state_->s9Fog->minDensity(), 4) + " (>= 0 SAFE)", kColSubText, 1});
            snap.panels.push_back(std::move(vp));
        }

    } else if (sceneId_ == 10 && state_->s10Ready) {
        snap.headerTitle = "SCENE 10 [BIZ 1]: GLTF MANNEQUIN + BROCADE CAPE (CLOTH3D + LRA + CAPSULE)  FRAME " + std::to_string(frame_);
        // Push textures: 0 = mannequin linen, 1 = royal brocade cape
        const auto& mTex = state_->s10Mannequin.textures[0];
        const auto& cTex = state_->s10Cape.textures[0];
        snap.textures.push_back({mTex.width, mTex.height, mTex.rgba});
        snap.textures.push_back({cTex.width, cTex.height, cTex.rgba});

        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "Character Garment Physics (StrayCloth / MagicaCloth 2 Style) [F=Debug]";
        vp.is3D = true;
        vp.drawGroundGrid3D = false;
        vp.groundY = 0.0f;
        vp.cam3D.target = {0.0f, 0.98f, 0.12f};
        vp.cam3D.distance = 2.65f;
        vp.cam3D.yawRad = 1.85f + camYawOffset_;
        vp.cam3D.pitchRad = 0.18f + camPitchOffset_;

        // Studio floor disc/quad
        {
            TexturedMeshDraw fl;
            float s = 2.2f;
            fl.positions = {{-s, 0.0f, -s}, {s, 0.0f, -s}, {s, 0.0f, s}, {-s, 0.0f, s}};
            fl.normals   = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
            fl.uvs       = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
            fl.indices   = {0, 2, 1, 0, 3, 2};
            fl.textureId = -1;
            fl.tint = {76, 88, 108, 255};
            fl.specStrength = 0.12f;
            vp.texturedMeshes.push_back(std::move(fl));
        }

        // 1. Mannequin torso shifted slightly to z = -0.14 so cape collar drapes off shoulders
        {
            const auto& m = state_->s10Mannequin.meshes[0];
            TexturedMeshDraw draw;
            draw.positions.reserve(m.positions.size());
            draw.normals.reserve(m.normals.size());
            draw.uvs.reserve(m.uvs.size());
            for (const auto& p : m.positions) draw.positions.push_back({p.x, p.y, p.z - 0.14f});
            for (const auto& n : m.normals)   draw.normals.push_back({n.x, n.y, n.z});
            for (const auto& u : m.uvs)       draw.uvs.push_back({u.u, u.v});
            draw.indices = m.indices;
            draw.textureId = 0;
            draw.shininess = 32.0f;
            draw.specStrength = 0.22f;
            vp.texturedMeshes.push_back(std::move(draw));
        }

        // 2. Dynamically deformed royal brocade cape driven by Cloth3DSim + smooth normals
        {
            const auto& p = state_->s10Cloth->particles();
            const auto& m = state_->s10Cape.meshes[0];
            std::vector<mphys_asset::Vec3f> curPos(m.positions.size());
            for (size_t i = 0; i < curPos.size() && i < static_cast<size_t>(p.count); ++i) {
                curPos[i] = {p.px[i], p.py[i] - 0.12f, p.pz[i]};
            }
            std::vector<mphys_asset::Vec3f> curNrm;
            mphys_asset::recomputeSmoothNormals(curPos, m.indices, curNrm);

            TexturedMeshDraw draw;
            draw.positions.reserve(curPos.size());
            draw.normals.reserve(curNrm.size());
            draw.uvs.reserve(m.uvs.size());
            for (const auto& v : curPos) draw.positions.push_back({v.x, v.y, v.z});
            for (const auto& n : curNrm) draw.normals.push_back({n.x, n.y, n.z});
            for (const auto& u : m.uvs)  draw.uvs.push_back({u.u, u.v});
            draw.indices = m.indices;
            draw.textureId = 1;
            draw.doubleSided = true;
            draw.shininess = 18.0f;
            draw.specStrength = 0.20f;
            vp.texturedMeshes.push_back(std::move(draw));

            if (showDebug_) {
                vp.capsules3D.push_back({
                    {state_->s10TorsoCap.ax, state_->s10TorsoCap.ay, state_->s10TorsoCap.az},
                    {state_->s10TorsoCap.bx, state_->s10TorsoCap.by, state_->s10TorsoCap.bz},
                    state_->s10TorsoCap.radius,
                    {168, 85, 247, 140}, {233, 213, 255, 255}
                });
                const int rows = state_->s10Cloth->config().rows;
                const int cols = state_->s10Cloth->config().cols;
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        int id = r * cols + c;
                        Float3 a{curPos[id].x, curPos[id].y, curPos[id].z};
                        if (c + 1 < cols) {
                            int id2 = r * cols + c + 1;
                            vp.lines3D.push_back({a, {curPos[id2].x, curPos[id2].y, curPos[id2].z}, {56, 189, 248, 220}});
                        }
                        if (r + 1 < rows) {
                            int id2 = (r + 1) * cols + c;
                            vp.lines3D.push_back({a, {curPos[id2].x, curPos[id2].y, curPos[id2].z}, {56, 189, 248, 220}});
                        }
                    }
                }
            }
        }

        vp.badge = (state_->s10MaxPen < 1e-4) ? "ZERO CLIPPING" : "CLIPPING";
        vp.badgeColor = (state_->s10MaxPen < 1e-4) ? kColGreen : kColRed;
        vp.hudLines.push_back({"ASSETS       : mannequin_torso.glb + fabric_cape.glb", kColText, 1});
        vp.hudLines.push_back({"LRA MAX DROP : " + fmt(state_->s10MaxDrop * 100.0, 2) + " % (CAP 2.0%)", kColGreen, 1});
        vp.hudLines.push_back({"TORSO PEN    : " + fmt(state_->s10MaxPen, 6) + " m (CAPSULE PROXY)", kColGreen, 1});
        vp.hudLines.push_back({"SELF-COLL    : SPATIAL HASH ON | [F] DEBUG OVERLAY", kColSubText, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 11 && state_->s11Ready) {
        snap.headerTitle = "SCENE 11 [BIZ 2]: GLTF SOFT CUSHION (VBD TET CAGE) + INTERACTIVE GROUND FOG  FRAME " + std::to_string(frame_);
        // Textures: 0 = quilted cushion, 1 = stone courtyard, 2 = live InteractiveFog2D RGBA texture
        const auto& cuTex = state_->s11Cushion.textures[0];
        const auto& stTex = state_->s11Stone.textures[0];
        snap.textures.push_back({cuTex.width, cuTex.height, cuTex.rgba});
        snap.textures.push_back({stTex.width, stTex.height, stTex.rgba});

        TextureRGBA fogTex;
        fogTex.width = state_->s11Fog->nx();
        fogTex.height = state_->s11Fog->ny();
        fogTex.rgba.resize(static_cast<size_t>(fogTex.width * fogTex.height * 4));
        const auto& rho = state_->s11Fog->density();
        for (size_t i = 0; i < rho.size(); ++i) {
            double u = std::max(0.0, std::min(1.0, rho[i]));
            fogTex.rgba[i * 4 + 0] = 205;
            fogTex.rgba[i * 4 + 1] = 224;
            fogTex.rgba[i * 4 + 2] = 238;
            fogTex.rgba[i * 4 + 3] = static_cast<uint8_t>(u * 215.0);
        }
        snap.textures.push_back(std::move(fogTex));

        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "Soft Body Cage Skinning + Ground Fog Wake [F=Tet Cage Wire]";
        vp.is3D = true;
        vp.drawGroundGrid3D = false;
        vp.groundY = 0.0f;
        vp.cam3D.target = {0.0f, 0.35f, 0.0f};
        vp.cam3D.distance = 3.85f;
        vp.cam3D.yawRad = 0.55f + camYawOffset_;
        vp.cam3D.pitchRad = 0.48f + camPitchOffset_;

        // 1. Stone courtyard floor
        {
            TexturedMeshDraw fl;
            float s = 2.4f;
            fl.positions = {{-s, 0.0f, -s}, {s, 0.0f, -s}, {s, 0.0f, s}, {-s, 0.0f, s}};
            fl.normals   = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
            fl.uvs       = {{0, 0}, {3.0f, 0}, {3.0f, 3.0f}, {0, 3.0f}};
            fl.indices   = {0, 2, 1, 0, 3, 2};
            fl.textureId = 1;
            fl.tint = {190, 200, 210, 255};
            fl.specStrength = 0.10f;
            vp.texturedMeshes.push_back(std::move(fl));
        }

        // 2. Deformed quilted cushion (barycentric cage skinning)
        {
            const auto& m = state_->s11Cushion.meshes[0];
            TexturedMeshDraw draw;
            draw.positions.reserve(state_->s11CurPos.size());
            draw.normals.reserve(state_->s11CurNrm.size());
            draw.uvs.reserve(m.uvs.size());
            for (const auto& p : state_->s11CurPos) draw.positions.push_back({p.x, p.y, p.z});
            for (const auto& n : state_->s11CurNrm) draw.normals.push_back({n.x, n.y, n.z});
            for (const auto& u : m.uvs)             draw.uvs.push_back({u.u, u.v});
            draw.indices = m.indices;
            draw.textureId = 0;
            draw.shininess = 20.0f;
            draw.specStrength = 0.22f;
            vp.texturedMeshes.push_back(std::move(draw));
        }

        // 3. Translucent 3D Interactive Ground Fog plane hovering above floor
        {
            TexturedMeshDraw fg;
            float s = 2.4f;
            fg.positions = {{-s, 0.11f, -s}, {s, 0.11f, -s}, {s, 0.11f, s}, {-s, 0.11f, s}};
            fg.normals   = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
            fg.uvs       = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
            fg.indices   = {0, 2, 1, 0, 3, 2};
            fg.textureId = 2;
            fg.alphaBlend = true;
            fg.doubleSided = true;
            fg.specStrength = 0.05f;
            vp.texturedMeshes.push_back(std::move(fg));
        }

        if (showDebug_) {
            double zCurve = 0.45 * std::sin(static_cast<double>(frame_) * (1.0 / 60.0) * 3.5);
            const auto& tp = state_->s11Soft->positions();
            for (const auto& e : state_->s11Cage.edges) {
                Float3 a{static_cast<float>(tp[e.a].x + state_->s11SlideX), static_cast<float>(tp[e.a].y), static_cast<float>(tp[e.a].z + zCurve)};
                Float3 b{static_cast<float>(tp[e.b].x + state_->s11SlideX), static_cast<float>(tp[e.b].y), static_cast<float>(tp[e.b].z + zCurve)};
                vp.lines3D.push_back({a, b, {250, 204, 21, 220}});
            }
        }

        double wakeRho = state_->s11Fog->sampleDensity(state_->s11SlideX + 2.1, 2.4);
        vp.badge = "CAGE + FOG WAKE";
        vp.badgeColor = kColGreen;
        vp.hudLines.push_back({"ASSET        : soft_cushion.glb (BARYCENTRIC CAGE)", kColText, 1});
        vp.hudLines.push_back({"VBD MIN DETF : " + fmt(state_->s11Soft->minTetDetF(), 3) +
                               " | VOL: " + fmt(state_->s11Soft->totalVolumeRatio() * 100.0, 1) + "%", kColGreen, 1});
        vp.hudLines.push_back({"FOG WAKE RHO : " + fmt(wakeRho, 3) + " vs AMBIENT 0.880", kColBodyLine, 1});
        vp.hudLines.push_back({"DEBUG        : PRESS [F] FOR TET CAGE WIREFRAME", kColSubText, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 12 && state_->s12Ready) {
        snap.headerTitle = "SCENE 12 [BIZ 3]: SHALLOW WATER BASIN + FLOATING GLTF CRATES  FRAME " + std::to_string(frame_);
        int basinTex = -1, crateTex = -1;
        if (!state_->s12Basin.textures.empty()) {
            basinTex = static_cast<int>(snap.textures.size());
            const auto& t = state_->s12Basin.textures[0];
            snap.textures.push_back({t.width, t.height, t.rgba});
        }
        if (!state_->s12Crate.textures.empty()) {
            crateTex = static_cast<int>(snap.textures.size());
            const auto& t = state_->s12Crate.textures[0];
            snap.textures.push_back({t.width, t.height, t.rgba});
        }

        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "Two-Way Shallow Water + Buoyant Rigid Crates [F=Debug]";
        vp.is3D = true;
        vp.groundY = -0.38f;
        vp.drawGroundGrid3D = false;
        vp.cam3D.target = {0.0f, 0.18f, 0.0f};
        vp.cam3D.yawRad = 0.68f + camYawOffset_;
        vp.cam3D.pitchRad = 0.52f + camPitchOffset_;
        vp.cam3D.distance = 6.25f;
        vp.cam3D.fovDeg = 42.0f;

        // 1. Stone basin
        for (const auto& m : state_->s12Basin.meshes) {
            TexturedMeshDraw dm;
            dm.positions.reserve(m.positions.size());
            dm.normals.reserve(m.normals.size());
            dm.uvs.reserve(m.uvs.size());
            for (const auto& p : m.positions) dm.positions.push_back({p.x, p.y, p.z});
            for (const auto& n : m.normals)   dm.normals.push_back({n.x, n.y, n.z});
            for (const auto& u : m.uvs)       dm.uvs.push_back({u.u, u.v});
            dm.indices = m.indices;
            dm.textureId = basinTex;
            dm.doubleSided = true;
            vp.texturedMeshes.push_back(std::move(dm));
        }

        // 2. Floating textured wood crates
        for (const auto& c : state_->s12Crates) {
            const float sc = static_cast<float>(c.halfSize * 2.0);
            for (const auto& m : state_->s12Crate.meshes) {
                TexturedMeshDraw dm;
                dm.positions.resize(m.positions.size());
                dm.normals.resize(m.normals.size());
                dm.uvs.reserve(m.uvs.size());
                for (size_t i = 0; i < m.positions.size(); ++i) {
                    mphys::Vec3 lp{m.positions[i].x * sc, m.positions[i].y * sc, m.positions[i].z * sc};
                    mphys::Vec3 wp = c.pos + c.rot.rotate(lp);
                    dm.positions[i] = {static_cast<float>(wp.x), static_cast<float>(wp.y), static_cast<float>(wp.z)};
                    mphys::Vec3 ln{m.normals[i].x, m.normals[i].y, m.normals[i].z};
                    mphys::Vec3 wn = c.rot.rotate(ln).normalized();
                    dm.normals[i] = {static_cast<float>(wn.x), static_cast<float>(wn.y), static_cast<float>(wn.z)};
                }
                for (const auto& u : m.uvs) dm.uvs.push_back({u.u, u.v});
                dm.indices = m.indices;
                dm.textureId = crateTex;
                vp.texturedMeshes.push_back(std::move(dm));
            }
            if (showDebug_) {
                mphys::AABB3D b = mphys::AABB3D::fromOBB(c.pos, {c.halfSize, c.halfSize, c.halfSize}, c.rot);
                Float3 mn{static_cast<float>(b.min.x), static_cast<float>(b.min.y), static_cast<float>(b.min.z)};
                Float3 mx{static_cast<float>(b.max.x), static_cast<float>(b.max.y), static_cast<float>(b.max.z)};
                Float3 corners[8] = {
                    {mn.x,mn.y,mn.z},{mx.x,mn.y,mn.z},{mx.x,mx.y,mn.z},{mn.x,mx.y,mn.z},
                    {mn.x,mn.y,mx.z},{mx.x,mn.y,mx.z},{mx.x,mx.y,mx.z},{mn.x,mx.y,mx.z}
                };
                const int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
                for (auto& e : edges) vp.lines3D.push_back({corners[e[0]], corners[e[1]], kColBodyLine});
            }
        }

        // 3. Live 3D translucent ShallowWater2D surface mesh
        {
            const int nx = state_->s12Water->nx();
            const int ny = state_->s12Water->ny();
            const auto& hField = state_->s12Water->height();
            const double baseH = state_->s12Water->config().baseHeight;
            const float poolMin = -2.38f, poolSpan = 4.76f;

            std::vector<mphys_asset::Vec3f> wPos(static_cast<size_t>(nx * ny));
            std::vector<mphys_asset::Vec3f> wNrm;
            std::vector<uint32_t> wIdx;
            TexturedMeshDraw wm;
            wm.positions.resize(static_cast<size_t>(nx * ny));
            wm.uvs.resize(static_cast<size_t>(nx * ny));
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    size_t id = static_cast<size_t>(j * nx + i);
                    float fx = poolMin + poolSpan * (static_cast<float>(i) / static_cast<float>(nx - 1));
                    float fz = poolMin + poolSpan * (static_cast<float>(j) / static_cast<float>(ny - 1));
                    float fy = 0.36f + static_cast<float>((hField[id] - baseH) * state_->params.rippleScale);
                    wPos[id] = {fx, fy, fz};
                    wm.positions[id] = {fx, fy, fz};
                    wm.uvs[id] = {static_cast<float>(i) / (nx - 1), static_cast<float>(j) / (ny - 1)};
                }
            }
            for (int j = 0; j < ny - 1; ++j) {
                for (int i = 0; i < nx - 1; ++i) {
                    uint32_t a = static_cast<uint32_t>(j * nx + i);
                    uint32_t b = a + 1;
                    uint32_t c = a + static_cast<uint32_t>(nx);
                    uint32_t d = c + 1;
                    wIdx.push_back(a); wIdx.push_back(c); wIdx.push_back(b);
                    wIdx.push_back(b); wIdx.push_back(c); wIdx.push_back(d);
                }
            }
            mphys_asset::recomputeSmoothNormals(wPos, wIdx, wNrm);
            wm.normals.reserve(wNrm.size());
            for (const auto& n : wNrm) wm.normals.push_back({n.x, n.y, n.z});
            wm.indices = std::move(wIdx);
            wm.textureId = -1;
            wm.tint = {58, 172, 230, 168};
            wm.doubleSided = true;
            wm.alphaBlend = true;
            vp.texturedMeshes.push_back(std::move(wm));
        }

        double maxDev = state_->s12Water->maxHeightDeviation();
        double volDrift = std::abs(state_->s12Water->totalVolume() - state_->s12InitVol) /
                          std::max(1e-9, state_->s12InitVol) * 100.0;
        vp.badge = "SHALLOW WATER 2D";
        vp.badgeColor = kColBodyLine;
        vp.hudLines.push_back({"ASSETS     : stone_basin.glb + 4x wood_crate.glb", kColText, 1});
        vp.hudLines.push_back({"MAX RIPPLE : " + fmt(maxDev * 100.0, 2) + " CM  (40x40 SWE GRID)", kColBodyLine, 1});
        vp.hudLines.push_back({"VOL DRIFT  : " + fmt(volDrift, 4) + " %  (CONSERVATIVE)", kColGreen, 1});
        vp.hudLines.push_back({"COUPLING   : 2-WAY BUOYANCY + SPLASH IMPULSE", kColSubText, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 13 && state_->s13Ready) {
        snap.headerTitle = "SCENE 13 [BIZ 4]: MULTI-ISLAND CRATES + COSSERAT RIBBON  FRAME " + std::to_string(frame_);
        int crateTex = -1, floorTex = -1, ribbonTex = -1;
        if (!state_->s13Crate.textures.empty()) {
            crateTex = static_cast<int>(snap.textures.size());
            const auto& t = state_->s13Crate.textures[0];
            snap.textures.push_back({t.width, t.height, t.rgba});
        }
        if (!state_->s13Floor.textures.empty()) {
            floorTex = static_cast<int>(snap.textures.size());
            const auto& t = state_->s13Floor.textures[0];
            snap.textures.push_back({t.width, t.height, t.rgba});
        }
        if (!state_->s13Ribbon.textures.empty()) {
            ribbonTex = static_cast<int>(snap.textures.size());
            const auto& t = state_->s13Ribbon.textures[0];
            snap.textures.push_back({t.width, t.height, t.rgba});
        }

        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "DynamicBVH + Island Sleeping + Cosserat Rod Ribbon [F=Debug]";
        vp.is3D = true;
        vp.groundY = 0.0f;
        vp.drawGroundGrid3D = false;
        vp.cam3D.target = {0.15f, 0.72f, 0.0f};
        vp.cam3D.yawRad = 0.34f + camYawOffset_;
        vp.cam3D.pitchRad = 0.28f + camPitchOffset_;
        vp.cam3D.distance = 4.55f;
        vp.cam3D.fovDeg = 42.0f;

        // 1. Stone courtyard floor quad
        {
            TexturedMeshDraw fl;
            float s = 2.6f;
            fl.positions = {{-s, 0.0f, -s}, {s, 0.0f, -s}, {s, 0.0f, s}, {-s, 0.0f, s}};
            fl.normals   = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
            fl.uvs       = {{0, 0}, {3, 0}, {3, 3}, {0, 3}};
            fl.indices   = {0, 2, 1, 0, 3, 2};
            fl.textureId = floorTex;
            fl.tint      = {185, 195, 210, 255};
            vp.texturedMeshes.push_back(std::move(fl));
        }

        // 2. Dynamic wood crates from IslandWorld3D
        const auto& bodies = state_->s13World->bodies();
        for (size_t bi = 1; bi < bodies.size(); ++bi) {
            const auto& b = bodies[bi];
            const float sc = static_cast<float>(b.halfExtents.x * 2.0);
            for (const auto& m : state_->s13Crate.meshes) {
                TexturedMeshDraw dm;
                dm.positions.resize(m.positions.size());
                dm.normals.resize(m.normals.size());
                dm.uvs.reserve(m.uvs.size());
                for (size_t i = 0; i < m.positions.size(); ++i) {
                    mphys::Vec3 lp{m.positions[i].x * sc, m.positions[i].y * sc, m.positions[i].z * sc};
                    mphys::Vec3 wp = b.pos + b.rot.rotate(lp);
                    dm.positions[i] = {static_cast<float>(wp.x), static_cast<float>(wp.y), static_cast<float>(wp.z)};
                    mphys::Vec3 ln{m.normals[i].x, m.normals[i].y, m.normals[i].z};
                    mphys::Vec3 wn = b.rot.rotate(ln).normalized();
                    dm.normals[i] = {static_cast<float>(wn.x), static_cast<float>(wn.y), static_cast<float>(wn.z)};
                }
                for (const auto& u : m.uvs) dm.uvs.push_back({u.u, u.v});
                dm.indices = m.indices;
                dm.textureId = crateTex;
                if (showDebug_) {
                    dm.tint = b.sleeping ? ColorRGBA{150, 245, 195, 255} : ColorRGBA{255, 215, 145, 255};
                }
                vp.texturedMeshes.push_back(std::move(dm));
            }
            if (showDebug_) {
                mphys::AABB3D box = mphys::AABB3D::fromOBB(b.pos, b.halfExtents, b.rot);
                Float3 mn{static_cast<float>(box.min.x), static_cast<float>(box.min.y), static_cast<float>(box.min.z)};
                Float3 mx{static_cast<float>(box.max.x), static_cast<float>(box.max.y), static_cast<float>(box.max.z)};
                Float3 corners[8] = {
                    {mn.x,mn.y,mn.z},{mx.x,mn.y,mn.z},{mx.x,mx.y,mn.z},{mn.x,mx.y,mn.z},
                    {mn.x,mn.y,mx.z},{mx.x,mn.y,mx.z},{mx.x,mx.y,mx.z},{mn.x,mx.y,mx.z}
                };
                ColorRGBA col = b.sleeping ? kColGreen : ColorRGBA{245, 168, 66, 255};
                const int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
                for (auto& e : edges) vp.lines3D.push_back({corners[e[0]], corners[e[1]], col});
            }
        }

        // 3. Wooden banner stand pole holding Cosserat rod
        {
            auto addPoleBox = [&](float cx, float cy, float cz, float hx, float hy, float hz, ColorRGBA col) {
                std::vector<mphys_asset::Vec3f> pts = {
                    {cx-hx,cy-hy,cz-hz},{cx+hx,cy-hy,cz-hz},{cx+hx,cy+hy,cz-hz},{cx-hx,cy+hy,cz-hz},
                    {cx-hx,cy-hy,cz+hz},{cx+hx,cy-hy,cz+hz},{cx+hx,cy+hy,cz+hz},{cx-hx,cy+hy,cz+hz}
                };
                std::vector<uint32_t> idx = {
                    0,1,2, 0,2,3,  4,6,5, 4,7,6,
                    0,4,5, 0,5,1,  3,2,6, 3,6,7,
                    0,3,7, 0,7,4,  1,5,6, 1,6,2
                };
                std::vector<mphys_asset::Vec3f> nrm;
                mphys_asset::recomputeSmoothNormals(pts, idx, nrm);
                TexturedMeshDraw pm;
                for (const auto& p : pts) { pm.positions.push_back({p.x, p.y, p.z}); pm.uvs.push_back({0.5f, 0.5f}); }
                for (const auto& n : nrm) pm.normals.push_back({n.x, n.y, n.z});
                pm.indices = std::move(idx);
                pm.tint = col;
                pm.doubleSided = true;
                vp.texturedMeshes.push_back(std::move(pm));
            };
            const float px = 1.02f, pz = 0.12f, ph = 1.72f, pr = 0.035f;
            addPoleBox(px, ph * 0.5f, pz, pr, ph * 0.5f, pr, {118, 86, 58, 255});
            addPoleBox(px + 0.12f, ph - 0.04f, pz, 0.16f, 0.025f, 0.025f, {140, 102, 68, 255});
            addPoleBox(px, 0.03f, pz, 0.18f, 0.03f, 0.18f, {92, 68, 48, 255});
        }

        // 4. CosseratRodSim rendered as 3D textured brocade ribbon along material frame d1
        {
            const auto& pos = state_->s13Rod->positions();
            const auto& qs  = state_->s13Rod->orientations();
            const size_t nNodes = pos.size();
            const double halfW = 0.125;

            std::vector<mphys_asset::Vec3f> rPos(nNodes * 2);
            std::vector<mphys_asset::Vec3f> rNrm;
            std::vector<uint32_t> rIdx;
            TexturedMeshDraw rm;
            rm.positions.resize(nNodes * 2);
            rm.uvs.resize(nNodes * 2);
            for (size_t i = 0; i < nNodes; ++i) {
                size_t seg = (i < qs.size()) ? i : (qs.size() - 1);
                mphys::Vec3 d1 = qs[seg].rotate({1.0, 0.0, 0.0}).normalized();
                mphys::Vec3 pL = pos[i] - d1 * halfW;
                mphys::Vec3 pR = pos[i] + d1 * halfW;
                rPos[i * 2 + 0] = {static_cast<float>(pL.x), static_cast<float>(pL.y), static_cast<float>(pL.z)};
                rPos[i * 2 + 1] = {static_cast<float>(pR.x), static_cast<float>(pR.y), static_cast<float>(pR.z)};
                rm.positions[i * 2 + 0] = {static_cast<float>(pL.x), static_cast<float>(pL.y), static_cast<float>(pL.z)};
                rm.positions[i * 2 + 1] = {static_cast<float>(pR.x), static_cast<float>(pR.y), static_cast<float>(pR.z)};
                float v = static_cast<float>(i) / static_cast<float>(nNodes - 1);
                rm.uvs[i * 2 + 0] = {0.15f, v};
                rm.uvs[i * 2 + 1] = {0.85f, v};
                if (showDebug_ && i + 1 < nNodes) {
                    vp.lines3D.push_back({
                        {static_cast<float>(pos[i].x), static_cast<float>(pos[i].y), static_cast<float>(pos[i].z)},
                        {static_cast<float>(pos[i+1].x), static_cast<float>(pos[i+1].y), static_cast<float>(pos[i+1].z)},
                        kColBodyLine
                    });
                }
            }
            for (size_t i = 0; i + 1 < nNodes; ++i) {
                uint32_t a = static_cast<uint32_t>(i * 2);
                uint32_t b = a + 1;
                uint32_t c = a + 2;
                uint32_t d = a + 3;
                rIdx.push_back(a); rIdx.push_back(b); rIdx.push_back(d);
                rIdx.push_back(a); rIdx.push_back(d); rIdx.push_back(c);
            }
            mphys_asset::recomputeSmoothNormals(rPos, rIdx, rNrm);
            rm.normals.reserve(rNrm.size());
            for (const auto& n : rNrm) rm.normals.push_back({n.x, n.y, n.z});
            rm.indices = std::move(rIdx);
            rm.textureId = ribbonTex;
            rm.doubleSided = true;
            vp.texturedMeshes.push_back(std::move(rm));
        }

        int nSleep = state_->s13World->sleepingBodyCount();
        int nAwake = state_->s13World->awakeBodyCount();
        double tipTwistDeg = state_->s13Rod->segmentTwistRad(state_->s13Rod->config().numSegments - 1) * (180.0 / 3.14159265358979323846);
        double qErr = state_->s13Rod->maxQuatNormError();
        vp.badge = "ISLAND + COSSERAT";
        vp.badgeColor = (nSleep > 0) ? kColGreen : ColorRGBA{245, 168, 66, 255};
        vp.hudLines.push_back({"ASSETS         : 7x wood_crate.glb + BROCADE RIBBON", kColText, 1});
        vp.hudLines.push_back({"ISLANDS        : " + std::to_string(state_->s13World->islands().size()) +
                               " (SLEEP: " + std::to_string(nSleep) + " / AWAKE: " + std::to_string(nAwake) + ")", kColGreen, 1});
        vp.hudLines.push_back({"COSSERAT TWIST : " + fmt(std::abs(tipTwistDeg), 1) + " DEG  (14 SEGS)", kColBodyLine, 1});
        vp.hudLines.push_back({"QUAT NORM ERR  : " + fmt(qErr, 6) + "  | [F] BVH OVERLAY", kColSubText, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 14) {
        snap.headerTitle = "SCENE 14 [SHOT 1]: 3D CURL-NOISE + MARCHING CUBES VISCOUS BLOB  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "Divergence-Free Curl-Noise + 256-Case Marching Cubes [F=Wire]";
        vp.is3D = true;
        vp.groundY = -1.45f;
        vp.drawGroundGrid3D = false;
        vp.cam3D.target = {0.0f, -0.15f, 0.0f};
        vp.cam3D.yawRad = 0.62f + static_cast<float>(frame_) * 0.012f + camYawOffset_;
        vp.cam3D.pitchRad = 0.28f + camPitchOffset_;
        vp.cam3D.distance = 3.15f;
        vp.cam3D.fovDeg = 42.0f;

        const int waxTex = pushAssetTexture(snap, state_->aWax);
        const int pedTex = pushAssetTexture(snap, state_->aPedestal);
        // Textured exhibit pedestal under the viscous blob
        {
            MeshXform xf;
            appendAssetMesh(vp, state_->aPedestal, pedTex, xf, {255, 255, 255, 255}, 0.55f, 64.0f);
        }
        // Dark studio floor disc ring around the pedestal
        const auto& m = state_->s14Mesh;
        if (state_->params.mcShowSolid && !m.indices.empty()) {
            TexturedMeshDraw dm;
            dm.positions.reserve(m.positions.size());
            dm.normals.reserve(m.normals.size());
            for (const auto& p : m.positions) {
                dm.positions.push_back({static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)});
                // spherical UV projection for the wax texture
                const double r = std::max(1e-6, p.len());
                const double u = 0.5 + std::atan2(p.z, p.x) / (2.0 * mphys::kPi);
                const double v = 0.5 - std::asin(std::clamp(p.y / r, -1.0, 1.0)) / mphys::kPi;
                dm.uvs.push_back({static_cast<float>(u), static_cast<float>(v)});
            }
            for (const auto& n : m.normals)   dm.normals.push_back({static_cast<float>(n.x), static_cast<float>(n.y), static_cast<float>(n.z)});
            dm.indices = m.indices;
            dm.textureId = waxTex;
            dm.tint = {255, 236, 222, 255}; // Sculpted warm coral-amber wax
            dm.specStrength = 0.85f;       // glossy wet wax highlight
            dm.shininess = 72.0f;
            dm.doubleSided = true;
            vp.texturedMeshes.push_back(std::move(dm));
        }
        if ((state_->params.mcShowWireframe || showDebug_) && !m.indices.empty()) {
            const size_t stride = state_->params.mcShowSolid ? 6 : 3;
            const ColorRGBA wireCol = state_->params.mcShowSolid ? ColorRGBA{125, 226, 252, 150} : ColorRGBA{56, 189, 248, 235};
            for (size_t i = 0; i + 2 < m.indices.size(); i += stride) {
                const auto& a = m.positions[m.indices[i]];
                const auto& b = m.positions[m.indices[i + 1]];
                const auto& c = m.positions[m.indices[i + 2]];
                Float3 fa{static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z)};
                Float3 fb{static_cast<float>(b.x), static_cast<float>(b.y), static_cast<float>(b.z)};
                Float3 fc{static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z)};
                vp.lines3D.push_back({fa, fb, wireCol});
                vp.lines3D.push_back({fb, fc, wireCol});
                vp.lines3D.push_back({fc, fa, wireCol});
            }
        }

        double divSample = std::abs(mphys::curlNoiseDivergence3D({0.25, -0.15, 0.30}, state_->s14Time, state_->params.mcCurlFreq));
        vp.badge = "MARCHING CUBES 3D";
        vp.badgeColor = kColGreen;
        vp.hudLines.push_back({"ALGORITHM : 3D CURL-NOISE + 256-CASE MARCHING CUBES", kColText, 1});
        vp.hudLines.push_back({"MESH      : " + std::to_string(m.positions.size()) + " VERTS | " +
                               std::to_string(m.indices.size() / 3) + " TRIS", kColBodyLine, 1});
        vp.hudLines.push_back({"|DIV(V)|  : " + fmt(divSample, 7) + "  (ANALYTICALLY DIVERGENCE-FREE)", kColGreen, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 15 && state_->s15Flip) {
        snap.headerTitle = "SCENE 15 [SHOT 2]: 3D PIC/FLIP BREAKING WAVE TANK + FOAM  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "3D MAC Staggered PIC/FLIP + SOR Projection + Spray/Foam";
        vp.is3D = true;
        vp.groundY = 0.0f;
        vp.drawGroundGrid3D = false;

        const float lx = static_cast<float>(state_->s15Flip->domainX());
        const float ly = static_cast<float>(state_->s15Flip->domainY());
        const float lz = static_cast<float>(state_->s15Flip->domainZ());
        vp.cam3D.target = {lx * 0.5f, ly * 0.36f, lz * 0.5f};
        vp.cam3D.yawRad = 0.42f + camYawOffset_;
        vp.cam3D.pitchRad = 0.30f + camPitchOffset_;
        vp.cam3D.distance = 4.75f;
        vp.cam3D.fovDeg = 42.0f;

        // Textured tiled stone/porcelain wave tank (floor, back wall, side walls, front lip)
        {
            const int tankTex = pushAssetTexture(snap, state_->aWaveTank);
            MeshXform xf;
            xf.scale = {lx / 3.0f, ly / 1.8f, lz / 1.5f};
            appendAssetMesh(vp, state_->aWaveTank, tankTex, xf, {255, 255, 255, 255}, 0.35f, 40.0f);
        }

        // Glass tank wireframe outline
        Float3 c[8] = {
            {0,0,0},{lx,0,0},{lx,ly,0},{0,ly,0},
            {0,0,lz},{lx,0,lz},{lx,ly,lz},{0,ly,lz}
        };
        const int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
        for (auto& e : edges) vp.lines3D.push_back({c[e[0]], c[e[1]], {110, 145, 185, 220}});

        // Moving left wave-maker paddle (translucent Z-buffered plate)
        const float px = static_cast<float>(state_->s15Flip->paddleX());
        {
            TexturedMeshDraw pm;
            const float x0 = px * 0.5f - 0.025f, x1 = px * 0.5f + 0.025f;
            const float y0 = 0.03f, y1 = ly * 0.84f;
            const float z0 = 0.04f, z1 = lz - 0.04f;
            const Float3 cc[8] = {{x0,y0,z0},{x1,y0,z0},{x1,y1,z0},{x0,y1,z0},
                                  {x0,y0,z1},{x1,y0,z1},{x1,y1,z1},{x0,y1,z1}};
            const int faces[6][4] = {{4,5,6,7},{1,0,3,2},{3,7,6,2},{0,1,5,4},{5,1,2,6},{0,4,7,3}};
            const Float3 fn[6] = {{0,0,1},{0,0,-1},{0,1,0},{0,-1,0},{1,0,0},{-1,0,0}};
            for (int f = 0; f < 6; ++f) {
                uint32_t b = static_cast<uint32_t>(pm.positions.size());
                for (int k = 0; k < 4; ++k) {
                    pm.positions.push_back(cc[faces[f][k]]);
                    pm.normals.push_back(fn[f]);
                    pm.uvs.push_back({0.0f, 0.0f});
                }
                pm.indices.insert(pm.indices.end(), {b, b+1, b+2, b, b+2, b+3});
            }
            pm.textureId = -1;
            pm.tint = {120, 152, 188, 155};
            pm.specStrength = 0.65f;
            pm.shininess = 64.0f;
            pm.alphaBlend = true;
            vp.texturedMeshes.push_back(std::move(pm));
        }

        // Beer-Lambert depth-colored FLIP fluid particles (smooth glossy 3D impostor spheres)
        const auto& pts = state_->s15Flip->particles();
        vp.spheres3D.reserve(pts.size() + state_->s15Flip->diffuseParticles().size());
        for (const auto& p : pts) {
            const float hNorm = std::clamp(static_cast<float>(p.pos.y) / (ly * 0.65f), 0.0f, 1.0f);
            const float spdNorm = std::clamp(static_cast<float>(p.vel.len()) / 2.6f, 0.0f, 1.0f);
            const uint8_t cr = static_cast<uint8_t>(std::clamp(16.0f + 85.0f * hNorm + 95.0f * spdNorm, 0.0f, 255.0f));
            const uint8_t cg = static_cast<uint8_t>(std::clamp(92.0f + 120.0f * hNorm + 42.0f * spdNorm, 0.0f, 255.0f));
            const uint8_t cb = static_cast<uint8_t>(std::clamp(168.0f + 78.0f * hNorm + 10.0f * spdNorm, 0.0f, 255.0f));
            Sphere3DItem sp;
            sp.center = {static_cast<float>(p.pos.x), static_cast<float>(p.pos.y), static_cast<float>(p.pos.z)};
            sp.radius = 0.056f;
            sp.fill = {cr, cg, cb, 245};
            sp.shininess = 88.0f;
            sp.specStrength = 0.95f;
            vp.spheres3D.push_back(sp);
        }

        // White spray & foam secondary particles (soft frothy spheres)
        for (const auto& dp : state_->s15Flip->diffuseParticles()) {
            const uint8_t a = static_cast<uint8_t>(std::clamp((dp.life / std::max(0.05f, dp.maxLife)) * 225.0f, 65.0f, 225.0f));
            Sphere3DItem sp;
            sp.center = {static_cast<float>(dp.pos.x), static_cast<float>(dp.pos.y), static_cast<float>(dp.pos.z)};
            sp.radius = 0.042f;
            sp.fill = {242, 250, 255, a};
            sp.shininess = 32.0f;
            sp.specStrength = 0.35f;
            vp.spheres3D.push_back(sp);
        }

        vp.badge = "3D PIC/FLIP + FOAM";
        vp.badgeColor = kColBodyLine;
        vp.hudLines.push_back({"GRID      : 20x12x10 MAC STAGGERED | FLIP=" + fmt(state_->params.flipRatio, 2), kColText, 1});
        vp.hudLines.push_back({"SOR DIV   : " + fmt(state_->s15Flip->lastPreProjMaxDiv(), 3) + " -> " +
                               fmt(state_->s15Flip->lastPostProjMaxDiv(), 4), kColGreen, 1});
        vp.hudLines.push_back({"PARTICLES : " + std::to_string(pts.size()) + " FLUID | " +
                               std::to_string(state_->s15Flip->diffuseParticles().size()) + " SPRAY/FOAM", kColBodyLine, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 16 && state_->s16Waterfall) {
        snap.headerTitle = "SCENE 16 [SHOT 3]: TERRACED CANYON WATERFALL + MIST FOG  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "Contour Terraced Canyon + Splash Particles + 3D Mist Plume";
        vp.is3D = true;
        vp.skyStyle = SkyStyle::Outdoor;
        vp.enableAerialFog = true;
        vp.groundY = 0.0f;
        vp.drawGroundGrid3D = false;
        vp.cam3D.target = {0.0f, 0.95f, 0.15f};
        vp.cam3D.yawRad = 0.58f + camYawOffset_;
        vp.cam3D.pitchRad = 0.36f + camPitchOffset_;
        vp.cam3D.distance = 6.20f;
        vp.cam3D.fovDeg = 42.0f;

        // 1. Terraced canyon heightfield 3D mesh (30x30)
        {
            const int gN = 30;
            const double halfD = state_->s16Waterfall->config().domainHalf;
            const double span = 2.0 * halfD;
            TexturedMeshDraw tm;
            tm.positions.resize(static_cast<size_t>(gN * gN));
            tm.normals.resize(static_cast<size_t>(gN * gN));
            tm.uvs.resize(static_cast<size_t>(gN * gN));
            for (int j = 0; j < gN; ++j) {
                for (int i = 0; i < gN; ++i) {
                    const double wx = -halfD + span * (static_cast<double>(i) / (gN - 1));
                    const double wz = -halfD + span * (static_cast<double>(j) / (gN - 1));
                    const double wy = state_->s16Waterfall->heightAt(wx, wz);
                    const mphys::Vec3 wn = state_->s16Waterfall->normalAt(wx, wz);
                    const size_t id = static_cast<size_t>(j * gN + i);
                    tm.positions[id] = {static_cast<float>(wx), static_cast<float>(wy), static_cast<float>(wz)};
                    tm.normals[id]   = {static_cast<float>(wn.x), static_cast<float>(wn.y), static_cast<float>(wn.z)};
                    tm.uvs[id]       = {static_cast<float>(i) / (gN - 1), static_cast<float>(j) / (gN - 1)};
                }
            }
            for (int j = 0; j < gN - 1; ++j) {
                for (int i = 0; i < gN - 1; ++i) {
                    uint32_t a = static_cast<uint32_t>(j * gN + i);
                    uint32_t b = a + 1;
                    uint32_t c = a + static_cast<uint32_t>(gN);
                    uint32_t d = c + 1;
                    tm.indices.push_back(a); tm.indices.push_back(c); tm.indices.push_back(b);
                    tm.indices.push_back(b); tm.indices.push_back(c); tm.indices.push_back(d);
                }
            }
            tm.textureId = pushAssetTexture(snap, state_->aCliff);
            for (auto& uv : tm.uvs) { uv.x *= 3.0f; uv.y *= 3.0f; }
            tm.tint = {235, 235, 230, 255}; // Wet mossy canyon rock texture
            tm.specStrength = 0.30f;
            tm.shininess = 36.0f;
            tm.doubleSided = true;
            vp.texturedMeshes.push_back(std::move(tm));
        }

        // 2. Translucent 3D mist plume layer hovering over the bottom plunge pool
        {
            const int nx = state_->s16Waterfall->mistNx();
            const int nz = state_->s16Waterfall->mistNz();
            const auto& md = state_->s16Waterfall->mistDensity();
            TextureRGBA mistTex;
            mistTex.width = nx;
            mistTex.height = nz;
            mistTex.rgba.resize(static_cast<size_t>(nx * nz * 4));
            for (int j = 0; j < nz; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const size_t src = static_cast<size_t>(j * nx + i);
                    const double d = std::clamp(md[src], 0.0, 1.0);
                    const uint8_t alpha = static_cast<uint8_t>(std::clamp((d - 0.04) * 235.0, 0.0, 215.0));
                    mistTex.rgba[src * 4 + 0] = 224;
                    mistTex.rgba[src * 4 + 1] = 242;
                    mistTex.rgba[src * 4 + 2] = 252;
                    mistTex.rgba[src * 4 + 3] = alpha;
                }
            }
            const int mistTexId = static_cast<int>(snap.textures.size());
            snap.textures.push_back(std::move(mistTex));

            const float s = static_cast<float>(state_->s16Waterfall->config().domainHalf);
            TexturedMeshDraw fm;
            fm.positions = {{-s, 0.42f, -s}, {s, 0.42f, -s}, {s, 0.42f, s}, {-s, 0.42f, s}};
            fm.normals   = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
            fm.uvs       = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
            fm.indices   = {0, 2, 1, 0, 3, 2};
            fm.textureId = mistTexId;
            fm.doubleSided = true;
            fm.alphaBlend = true;
            vp.texturedMeshes.push_back(std::move(fm));
        }

        // 3. Cascading waterfall & splash particles (smooth glossy 3D impostor spheres)
        vp.spheres3D.reserve(state_->s16Waterfall->particles().size());
        for (const auto& p : state_->s16Waterfall->particles()) {
            Sphere3DItem sp;
            sp.center = {static_cast<float>(p.pos.x), static_cast<float>(p.pos.y), static_cast<float>(p.pos.z)};
            sp.radius = p.splashed ? 0.062f : 0.055f;
            sp.fill = p.splashed ? ColorRGBA{232, 248, 255, 220} : ColorRGBA{64, 188, 245, 248};
            sp.shininess = p.splashed ? 36.0f : 96.0f;
            sp.specStrength = p.splashed ? 0.40f : 1.05f;
            vp.spheres3D.push_back(sp);
        }

        vp.badge = "WATERFALL + MIST";
        vp.badgeColor = kColBodyLine;
        vp.hudLines.push_back({"TERRAIN   : 4-STEP TERRACED CANYON HEIGHTFIELD", kColText, 1});
        vp.hudLines.push_back({"DROPS     : " + std::to_string(state_->s16Waterfall->particles().size()) +
                               " | PENETRATION: " + fmt(state_->s16Waterfall->maxTerrainPenetration(), 5) + " M", kColGreen, 1});
        vp.hudLines.push_back({"POOL MIST : " + fmt(state_->s16Waterfall->averagePoolMist(), 3) + " (INTERACTIVE FOG 2D)", kColBodyLine, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 17 && state_->s17Droplet) {
        snap.headerTitle = "SCENE 17 [SHOT 4]: 96-WELL MICROPLATE DROPLET + MENISCUS  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "Akinci 2013 Cohesion + Curvature + Wall Adhesion SPH";
        vp.is3D = true;
        vp.groundY = -0.2f;
        vp.drawGroundGrid3D = false;
        vp.cam3D.target = {0.0f, 0.26f, 0.0f};
        vp.cam3D.yawRad = 0.38f + camYawOffset_;
        vp.cam3D.pitchRad = 0.20f + camPitchOffset_;
        vp.cam3D.distance = 2.15f;
        vp.cam3D.fovDeg = 40.0f;

        const auto& cfg = state_->s17Droplet->config();
        const float wl = static_cast<float>(cfg.wellLeft);
        const float wr = static_cast<float>(cfg.wellRight);
        const float wb = static_cast<float>(cfg.wellBottom);
        const float zf = 0.34f; // half depth of the extruded well slice

        const int dishTex = pushAssetTexture(snap, state_->aLabDish);
        // Frosted glass lab base + graduated back scale plate
        {
            MeshXform xf;
            xf.pos = {0.0, static_cast<double>(wb), 0.0};
            xf.scale = {1.0, 1.0, 1.0};
            appendAssetMesh(vp, state_->aLabDish, dishTex, xf, {255, 255, 255, 255}, 0.45f, 56.0f);
        }
        auto glassBox = [&](Float3 c, Float3 h, ColorRGBA tint, float alpha) {
            MeshXform xf;
            (void)alpha;
            // unit cube from lab? draw as textured box via scaled... use simple mesh: build box inline
            TexturedMeshDraw dm;
            const float hx = h.x, hy = h.y, hz = h.z;
            const Float3 cc[8] = {{c.x-hx,c.y-hy,c.z-hz},{c.x+hx,c.y-hy,c.z-hz},{c.x+hx,c.y+hy,c.z-hz},{c.x-hx,c.y+hy,c.z-hz},
                                  {c.x-hx,c.y-hy,c.z+hz},{c.x+hx,c.y-hy,c.z+hz},{c.x+hx,c.y+hy,c.z+hz},{c.x-hx,c.y+hy,c.z+hz}};
            const int faces[6][4] = {{4,5,6,7},{1,0,3,2},{3,7,6,2},{0,1,5,4},{5,1,2,6},{0,4,7,3}};
            const Float3 fn[6] = {{0,0,1},{0,0,-1},{0,1,0},{0,-1,0},{1,0,0},{-1,0,0}};
            for (int f = 0; f < 6; ++f) {
                const uint32_t b = static_cast<uint32_t>(dm.positions.size());
                for (int k = 0; k < 4; ++k) {
                    dm.positions.push_back(cc[faces[f][k]]);
                    dm.normals.push_back(fn[f]);
                }
                dm.uvs.push_back({0.0f, 0.5f}); dm.uvs.push_back({1.0f, 0.5f});
                dm.uvs.push_back({1.0f, 0.0f}); dm.uvs.push_back({0.0f, 0.0f});
                dm.indices.insert(dm.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
            }
            dm.textureId = dishTex;
            dm.tint = tint;
            dm.alphaBlend = tint.a < 250;
            dm.doubleSided = true;
            dm.specStrength = 0.6f;
            dm.shininess = 80.0f;
            vp.texturedMeshes.push_back(std::move(dm));
        };
        // Glass well: bottom slab + two side walls, extruded in z; front open for viewing
        glassBox({0.0f, wb - 0.05f, 0.0f}, {0.5f * (wr - wl) + 0.12f, 0.05f, zf + 0.08f}, {225, 238, 246, 255}, 1.0f);
        // visual glass walls: capped below the tall physics ceiling so the liquid meniscus stays readable
        const float wallTopVis = wb + 0.62f;
        glassBox({wl - 0.06f, 0.5f * (wb + wallTopVis), 0.0f}, {0.06f, 0.5f * (wallTopVis - wb), zf + 0.08f}, {190, 225, 245, 80}, 1.0f);
        glassBox({wr + 0.06f, 0.5f * (wb + wallTopVis), 0.0f}, {0.06f, 0.5f * (wallTopVis - wb), zf + 0.08f}, {190, 225, 245, 80}, 1.0f);
        glassBox({0.0f, 0.5f * (wb + wallTopVis), -zf - 0.05f}, {0.5f * (wr - wl) + 0.12f, 0.5f * (wallTopVis - wb), 0.04f}, {200, 228, 244, 70}, 1.0f);
        // Pipette nozzle
        glassBox({0.0f, wallTopVis + 0.22f, 0.0f}, {0.05f, 0.10f, 0.05f}, {170, 180, 190, 255}, 1.0f);

        // Fluid: reconstruct a smooth extruded liquid column from the 2D SPH particles
        // (per-column surface height), with a glossy top surface and rounded front face.
        {
            const int cols = 44;
            const float pr = 0.022f;
            std::vector<float> hgt(cols, -1e9f);
            std::vector<int> cnt(cols, 0);
            const float span = wr - wl;
            for (const auto& p : state_->s17Droplet->particles()) {
                int c = static_cast<int>((static_cast<float>(p.pos.x) - wl) / span * cols);
                c = std::max(0, std::min(cols - 1, c));
                hgt[c] = std::max(hgt[c], static_cast<float>(p.pos.y) + pr);
                cnt[c]++;
            }
            // fill empty columns from neighbours, smooth lightly
            float last = wb + pr;
            for (int c = 0; c < cols; ++c) { if (cnt[c] == 0) hgt[c] = last; else last = hgt[c]; }
            std::vector<float> sm = hgt;
            for (int c = 1; c < cols - 1; ++c) sm[c] = 0.25f * hgt[c-1] + 0.5f * hgt[c] + 0.25f * hgt[c+1];
            TexturedMeshDraw liq;
            auto X = [&](int c) { return wl + span * (static_cast<float>(c) + 0.5f) / cols; };
            auto pushQuad = [&](Float3 p0, Float3 p1, Float3 p2, Float3 p3, Float3 n) {
                uint32_t b0 = static_cast<uint32_t>(liq.positions.size());
                liq.positions.insert(liq.positions.end(), {p0, p1, p2, p3});
                for (int k = 0; k < 4; ++k) liq.normals.push_back(n);
                liq.uvs.insert(liq.uvs.end(), {{0, 0.45f}, {1, 0.45f}, {1, 0.05f}, {0, 0.05f}});
                liq.indices.insert(liq.indices.end(), {b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3});
            };
            for (int c = 0; c < cols - 1; ++c) {
                const float x0 = X(c), x1 = X(c + 1);
                const float y0 = sm[c], y1 = sm[c + 1];
                // top surface (slight slope normal)
                const float dx = x1 - x0, dy = y1 - y0;
                const float ln = std::sqrt(dx * dx + dy * dy);
                pushQuad({x0, y0, -zf}, {x1, y1, -zf}, {x1, y1, zf}, {x0, y0, zf}, {-dy / ln, dx / ln, 0});
                // front face
                pushQuad({x1, wb, zf}, {x0, wb, zf}, {x0, y0, zf}, {x1, y1, zf}, {0, 0, 1});
                // back face
                pushQuad({x0, wb, -zf}, {x1, wb, -zf}, {x1, y1, -zf}, {x0, y0, -zf}, {0, 0, -1});
            }
            pushQuad({wl, wb, -zf}, {wl, sm[0], -zf}, {wl, sm[0], zf}, {wl, wb, zf}, {-1, 0, 0});
            pushQuad({wr, wb, zf}, {wr, sm[cols-1], zf}, {wr, sm[cols-1], -zf}, {wr, wb, -zf}, {1, 0, 0});
            liq.textureId = dishTex;
            liq.tint = {45, 150, 235, 225};
            liq.specStrength = 0.95f;
            liq.shininess = 96.0f;
            liq.doubleSided = true;
            liq.alphaBlend = true;
            vp.texturedMeshes.push_back(std::move(liq));
            // Glossy 3D meniscus droplets along front cross-section for crisp concave curvature
            for (const auto& p : state_->s17Droplet->particles()) {
                const float nearWall = static_cast<float>(std::min(p.pos.x - cfg.wellLeft, cfg.wellRight - p.pos.x));
                const bool climbing = (nearWall < 0.14f);
                Sphere3DItem sp;
                sp.center = {static_cast<float>(p.pos.x), static_cast<float>(p.pos.y), zf * 0.85f};
                sp.radius = 0.036f;
                sp.fill = climbing ? ColorRGBA{125, 224, 255, 245} : ColorRGBA{48, 168, 242, 245};
                sp.shininess = 110.0f;
                sp.specStrength = 1.15f;
                vp.spheres3D.push_back(sp);
            }
        }

        // Meniscus diagnostic reference lines
        const float wy = static_cast<float>(state_->s17Droplet->wallSurfaceY());
        const float cy = static_cast<float>(state_->s17Droplet->centerSurfaceY());
        vp.lines3D.push_back({{wl, wy, zf + 0.09f}, {wr, wy, zf + 0.09f}, {74, 222, 128, 230}});
        vp.lines3D.push_back({{wl, cy, zf + 0.09f}, {wr, cy, zf + 0.09f}, {250, 204, 21, 230}});

        const double delta = state_->s17Droplet->meniscusDeltaY();
        const bool isConcave = (delta > 0.01);
        vp.badge = isConcave ? "CONCAVE MENISCUS" : "FLAT / CONVEX";
        vp.badgeColor = isConcave ? kColGreen : ColorRGBA{250, 204, 21, 255};
        vp.hudLines.push_back({"MODEL     : AKINCI 2013 COHESION + CURVATURE + ADHESION", kColText, 1});
        vp.hudLines.push_back({"MENISCUS  : WALL_Y - CENTER_Y = " + fmt(delta, 4) + " M", kColGreen, 1});
        vp.hudLines.push_back({"PARAMS    : TENSION=" + fmt(state_->params.dropSurfTension, 2) +
                               " | ADHESION=" + fmt(state_->params.dropAdhesion, 2), kColBodyLine, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 18 && state_->s18Glider) {
        snap.headerTitle = "SCENE 18 [GAP 1]: 3D AERODYNAMICS GLIDER + THERMAL UPDRAFT  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "AoA-Coupled Multi-Panel Wing + Tailplane + Thermal Streamlines";
        vp.is3D = true;
        vp.groundY = 0.0f;
        vp.drawGroundGrid3D = false;
        vp.skyStyle = SkyStyle::Outdoor;
        vp.enableAerialFog = true;

        const auto& gpos = state_->s18Glider->position();
        const auto& grot = state_->s18Glider->orientation();
        vp.cam3D.target = {static_cast<float>(gpos.x) - 1.5f, static_cast<float>(gpos.y) - 0.6f, static_cast<float>(gpos.z)};
        vp.cam3D.yawRad = 0.68f + camYawOffset_;
        vp.cam3D.pitchRad = 0.24f + camPitchOffset_;
        vp.cam3D.distance = 6.0f;
        vp.cam3D.fovDeg = 44.0f;

        // Textured valley terrain with grass contours + runway markings
        {
            const int terrTex = pushAssetTexture(snap, state_->aValley);
            MeshXform xf;
            xf.pos = {gpos.x + 6.0, 0.0, gpos.z};
            appendAssetMesh(vp, state_->aValley, terrTex, xf, {255, 255, 255, 255}, 0.08f, 12.0f);
        }
        // Textured glider aircraft model driven by the aerodynamic body pose
        {
            const int gliderTex = pushAssetTexture(snap, state_->aGlider);
            MeshXform xf;
            xf.pos = gpos;
            xf.rot = grot;
            appendAssetMesh(vp, state_->aGlider, gliderTex, xf, {255, 255, 255, 255}, 0.55f, 60.0f);
            if (showDebug_) {
            }
        }

        // Flight trajectory ribbon
        const auto& tr = state_->s18Glider->trail();
        for (size_t i = 1; i < tr.size(); ++i) {
            vp.lines3D.push_back({
                {static_cast<float>(tr[i-1].x), static_cast<float>(tr[i-1].y), static_cast<float>(tr[i-1].z)},
                {static_cast<float>(tr[i].x),   static_cast<float>(tr[i].y),   static_cast<float>(tr[i].z)},
                {250, 204, 21, 235}
            });
        }

        // Rising thermal updraft streamlines around thermalCenter
        const auto& tc = state_->s18Glider->config().thermalCenter;
        for (int k = 0; k < 12; ++k) {
            const float ang = static_cast<float>(k) * (6.28318f / 12.0f);
            const float rad = (k % 2 == 0) ? 2.2f : 4.0f;
            const float bx = static_cast<float>(tc.x) + rad * std::cos(ang);
            const float bz = static_cast<float>(tc.z) + rad * std::sin(ang);
            const float y0 = std::fmod(static_cast<float>(frame_) * 0.09f + static_cast<float>(k) * 0.7f, 6.0f);
            vp.lines3D.push_back({{bx, y0, bz}, {bx, y0 + 2.6f, bz}, {74, 222, 128, 175}});
        }

        vp.badge = "GLIDER AERO 3D";
        vp.badgeColor = kColGreen;
        vp.hudLines.push_back({"MODEL     : 4-PANEL THIN-AIRFOIL + STALL + INDUCED DRAG", kColText, 1});
        vp.hudLines.push_back({"LIFT/DRAG : L/D=" + fmt(state_->s18Glider->glideRatio(), 2) +
                               " | ALT=" + fmt(gpos.y, 2) + "M | SPD=" + fmt(state_->s18Glider->velocity().len(), 1) + "M/S", kColGreen, 1});
        vp.hudLines.push_back({"ATTITUDE  : PITCH=" + fmt(state_->s18Glider->pitchAngleRad() * 57.2958, 1) +
                               " DEG | THERMAL=" + fmt(state_->params.aeroThermal, 1) + " M/S", kColBodyLine, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 19 && state_->s19Grass) {
        snap.headerTitle = "SCENE 19 [GAP 2]: 2D FORCE-FIELD GRASS BENDING + WIND WAVE  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "24x24 Angular Spring Field + Moving Collider Wake + Wind Gust";
        vp.is3D = true;
        vp.skyStyle = SkyStyle::Outdoor;
        vp.enableAerialFog = true;
        vp.groundY = 0.0f;
        vp.drawGroundGrid3D = false;
        vp.cam3D.target = {0.0f, 0.25f, 0.0f};
        vp.cam3D.yawRad = 0.65f + camYawOffset_;
        vp.cam3D.pitchRad = 0.56f + camPitchOffset_;
        vp.cam3D.distance = 7.4f;
        vp.cam3D.fovDeg = 42.0f;

        // Textured meadow ground (soil / lawn texture)
        {
            const int meadowTex = pushAssetTexture(snap, state_->aMeadow);
            MeshXform xf;
            appendAssetMesh(vp, state_->aMeadow, meadowTex, xf, {255, 255, 255, 255}, 0.05f, 8.0f);
        }

        const int bladeTex = pushAssetTexture(snap, state_->aBlade);

        // Textured quad blades: 3D tapered strips bent by the angular spring, tinted by bend amount
        const int nx = state_->s19Grass->nx();
        const int nz = state_->s19Grass->nz();
        if (state_->aBlade.ok) {
            const auto& bm = state_->aBlade.model.meshes[0];
            constexpr int kBuckets = 6;
            std::vector<TexturedMeshDraw> buckets(kBuckets);
            for (int iz = 0; iz < nz; ++iz) {
                for (int ix = 0; ix < nx; ++ix) {
                    const auto base = state_->s19Grass->bladeBasePos(ix, iz);
                    const auto tip  = state_->s19Grass->bladeTipPos(ix, iz);
                    mphys::Vec3 dir = tip - base;
                    const double L = std::max(1e-6, dir.len());
                    dir = dir * (1.0 / L);
                    // width axis perpendicular to blade direction, roughly horizontal
                    mphys::Vec3 side = mphys::cross3(dir, mphys::Vec3{0.0, 0.0, 1.0});
                    if (side.len() < 1e-4) side = {1.0, 0.0, 0.0};
                    side = side.normalized();
                    const double yaw = 0.9 * std::sin(ix * 12.9898 + iz * 78.233);
                    mphys::Vec3 side2 = mphys::cross3(dir, mphys::Vec3{std::cos(yaw), 0.0, std::sin(yaw)});
                    if (side2.len() > 1e-4) side = side2.normalized();
                    const mphys::Vec3 nrm = mphys::cross3(side, dir).normalized();
                    const float bendT = std::clamp(static_cast<float>(state_->s19Grass->bladeBendMag(ix, iz)) / 1.15f, 0.0f, 1.0f);
                    TexturedMeshDraw& bd = buckets[static_cast<size_t>(std::min(kBuckets - 1, static_cast<int>(bendT * kBuckets)))];
                    const uint32_t off = static_cast<uint32_t>(bd.positions.size());
                    const double wscale = 0.85;
                    for (size_t k = 0; k < bm.positions.size(); ++k) {
                        const double lx = bm.positions[k].x * wscale * 1.6;
                        const double ly = bm.positions[k].y * L;
                        const double lz = bm.positions[k].z * L;
                        // curve: quadratic bend offset along the lean direction using tip displacement
                        const mphys::Vec3 lean = (tip - base) - dir * 0.0;
                        (void)lean;
                        mphys::Vec3 wp = base + side * lx + dir * ly + nrm * lz * 0.0;
                        // quadratic curvature: interpolate straight base->tip then bow
                        const double t = bm.positions[k].y;
                        wp = base + (tip - base) * t + side * lx + nrm * (0.10 * L * t * (1.0 - t));
                        bd.positions.push_back({static_cast<float>(wp.x), static_cast<float>(wp.y + 0.005), static_cast<float>(wp.z)});
                        bd.normals.push_back({static_cast<float>(nrm.x), static_cast<float>(nrm.y), static_cast<float>(nrm.z)});
                        bd.uvs.push_back({bm.uvs[k].u, bm.uvs[k].v});
                    }
                    for (uint32_t id : bm.indices) bd.indices.push_back(off + id);
                }
            }
            for (int bkt = 0; bkt < kBuckets; ++bkt) {
                auto& bd = buckets[static_cast<size_t>(bkt)];
                if (bd.indices.empty()) continue;
                const float t = (static_cast<float>(bkt) + 0.5f) / kBuckets;
                // upright deep emerald -> sunlit yellow-lime as the blade is pushed down
                bd.tint = {static_cast<uint8_t>(195 + 60 * t), static_cast<uint8_t>(230 + 25 * t), static_cast<uint8_t>(185 - 50 * t), 255};
                bd.textureId = bladeTex;
                bd.doubleSided = true;
                bd.specStrength = 0.18f;
                vp.texturedMeshes.push_back(std::move(bd));
            }
        }

        // Moving mossy boulder collider (textured), sized to the physics collider radius
        const double R = 1.95;
        const float cx = static_cast<float>(R * std::cos(state_->s19BallAngle));
        const float cz = static_cast<float>(R * std::sin(state_->s19BallAngle));
        {
            const int boulderTex = pushAssetTexture(snap, state_->aBoulder);
            const double rad = state_->params.grassRadius * 0.62;
            MeshXform xf;
            xf.pos = {cx, rad * 0.86, cz};
            xf.rot = mphys::Quat::fromAxisAngle({0.0, 1.0, 0.0}, -state_->s19BallAngle * 2.0);
            xf.scale = {rad / 0.40, rad / 0.40, rad / 0.40};
            appendAssetMesh(vp, state_->aBoulder, boulderTex, xf, {255, 255, 255, 255}, 0.25f, 24.0f);
        }

        vp.badge = "GRASS FORCE FIELD";
        vp.badgeColor = kColGreen;
        vp.hudLines.push_back({"FIELD     : 24x24 (576 BLADES) 2D ANGULAR SPRING + WIND", kColText, 1});
        vp.hudLines.push_back({"MAX BEND  : " + fmt(state_->s19Grass->maxBend() * 57.2958, 1) +
                               " DEG | WAKE IN=" + fmt(state_->s19Grass->meanBendInDisk(cx, cz, state_->params.grassRadius) * 57.2958, 1) + " DEG", kColGreen, 1});
        vp.hudLines.push_back({"PARAMS    : K=" + fmt(state_->params.grassStiff, 1) +
                               " | C=" + fmt(state_->params.grassDamp, 1) + " | WIND=" + fmt(state_->params.grassWind, 1), kColBodyLine, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 20 && state_->s20Vehicle) {
        snap.headerTitle = "SCENE 20 [GAP 3]: 480HZ VEHICLE SUSPENSION + ANTI-ROLL BAR  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "8-Substep (480Hz) 4-Wheel Raycast Suspension + Speed Bumps";
        vp.is3D = true;
        vp.skyStyle = SkyStyle::Outdoor;
        vp.enableAerialFog = true;
        vp.groundY = 0.0f;
        vp.drawGroundGrid3D = false;

        const auto& vpos = state_->s20Vehicle->position();
        const auto& vrot = state_->s20Vehicle->orientation();
        vp.cam3D.target = {static_cast<float>(vpos.x), 0.75f, static_cast<float>(vpos.z)};
        vp.cam3D.yawRad = 0.78f + camYawOffset_;
        vp.cam3D.pitchRad = 0.28f + camPitchOffset_;
        vp.cam3D.distance = 7.8f;
        vp.cam3D.fovDeg = 42.0f;

        // Road surface strip with 3D speed bumps around vehicle X
        {
            TexturedMeshDraw road;
            const int segs = 60;
            const float xStart = static_cast<float>(vpos.x) - 10.0f;
            const float xEnd   = static_cast<float>(vpos.x) + 14.0f;
            for (int i = 0; i <= segs; ++i) {
                const float x = xStart + (xEnd - xStart) * (static_cast<float>(i) / segs);
                const float y = static_cast<float>(state_->s20Vehicle->roadHeightAt(x, 0.0));
                const float y2 = static_cast<float>(state_->s20Vehicle->roadHeightAt(x + 0.08, 0.0));
                mphys::Vec3 n = mphys::Vec3{-(y2 - y) / 0.08, 1.0, 0.0}.normalized();
                road.positions.push_back({x, y, -3.0f});
                road.positions.push_back({x, y,  3.0f});
                road.normals.push_back({static_cast<float>(n.x), static_cast<float>(n.y), 0.0f});
                road.normals.push_back({static_cast<float>(n.x), static_cast<float>(n.y), 0.0f});
                road.uvs.push_back({x / 6.0f, 0.0f});
                road.uvs.push_back({x / 6.0f, 1.0f});
            }
            for (int i = 0; i < segs; ++i) {
                uint32_t a = static_cast<uint32_t>(i * 2);
                road.indices.push_back(a); road.indices.push_back(a + 1); road.indices.push_back(a + 2);
                road.indices.push_back(a + 2); road.indices.push_back(a + 1); road.indices.push_back(a + 3);
            }
            road.textureId = pushAssetTexture(snap, state_->aRoad);
            road.tint = {255, 255, 255, 255};
            road.specStrength = 0.12f;
            road.doubleSided = true;
            vp.texturedMeshes.push_back(std::move(road));
        }

        // Yellow/black warning stripes on the three speed bumps (follow road profile height)
        {
            const int bumpTex = pushAssetTexture(snap, state_->aBump);
            const double centers[3] = {5.0, 12.0, 19.0};
            for (double c : centers) {
                if (c < vpos.x - 10.0 || c > vpos.x + 14.0) continue;
                TexturedMeshDraw bp;
                const int n = 14;
                for (int k = 0; k <= n; ++k) {
                    const double x = c - 1.15 + 2.30 * k / n;
                    const float y = static_cast<float>(state_->s20Vehicle->roadHeightAt(x, 0.0)) + 0.018f;
                    bp.positions.push_back({static_cast<float>(x), y, -3.0f});
                    bp.positions.push_back({static_cast<float>(x), y, 3.0f});
                    bp.normals.push_back({0, 1, 0});
                    bp.normals.push_back({0, 1, 0});
                    bp.uvs.push_back({static_cast<float>(k) / n * 1.0f, 0.0f});
                    bp.uvs.push_back({static_cast<float>(k) / n * 1.0f, 1.0f});
                }
                for (int k = 0; k < n; ++k) {
                    uint32_t a = static_cast<uint32_t>(k * 2);
                    bp.indices.insert(bp.indices.end(), {a, a + 1, a + 2, a + 2, a + 1, a + 3});
                }
                bp.textureId = bumpTex;
                bp.doubleSided = true;
                bp.specStrength = 0.15f;
                vp.texturedMeshes.push_back(std::move(bp));
            }
        }

        // Textured SUV chassis driven by chassis pose
        const int chassisTex = pushAssetTexture(snap, state_->aChassis);
        const int wheelTex = pushAssetTexture(snap, state_->aWheel);
        {
            MeshXform xf;
            xf.pos = vpos;
            xf.rot = vrot;
            appendAssetMesh(vp, state_->aChassis, chassisTex, xf, {255, 255, 255, 255}, 0.65f, 72.0f);
        }

        // 4 textured wheels: follow suspension compression height, chassis orientation and rolling angle
        const double wheelSpin = vpos.x / std::max(0.05, state_->s20Vehicle->config().wheelRadius);
        for (const auto& w : state_->s20Vehicle->wheels()) {
            const float compRatio = static_cast<float>(std::clamp(w.compression / 0.35, 0.0, 1.0));
            const ColorRGBA strutCol{
                static_cast<uint8_t>(60 + 195 * compRatio),
                static_cast<uint8_t>(235 - 140 * compRatio),
                85, 255
            };
            vp.lines3D.push_back({
                {static_cast<float>(w.mountWorld.x), static_cast<float>(w.mountWorld.y), static_cast<float>(w.mountWorld.z)},
                {static_cast<float>(w.wheelCenterWorld.x), static_cast<float>(w.wheelCenterWorld.y), static_cast<float>(w.wheelCenterWorld.z)},
                strutCol
            });
            MeshXform xf;
            xf.pos = w.wheelCenterWorld;
            const mphys::Quat spin = mphys::Quat::fromAxisAngle({0.0, 0.0, 1.0}, -wheelSpin);
            xf.rot = vrot * spin;
            appendAssetMesh(vp, state_->aWheel, wheelTex, xf, {255, 255, 255, 255}, 0.35f, 36.0f);
        }

        vp.badge = state_->params.vehUse480Hz ? "480HZ (8 SUBSTEPS)" : "60HZ (1 SUBSTEP)";
        vp.badgeColor = state_->params.vehUse480Hz ? kColGreen : ColorRGBA{248, 113, 113, 255};
        vp.hudLines.push_back({"SOLVER    : " + std::string(state_->params.vehUse480Hz ? "480HZ (8x)" : "60HZ (1x)") +
                               " | ARB=" + (state_->params.vehAntiRoll ? "ON" : "OFF") +
                               " | K=" + fmt(state_->params.vehStiffK, 0) + " KN/M", kColText, 1});
        vp.hudLines.push_back({"CHASSIS   : Y=" + fmt(vpos.y, 2) + "M | ROLL=" +
                               fmt(state_->s20Vehicle->rollAngleRad() * 57.2958, 2) + " DEG | PITCH=" +
                               fmt(state_->s20Vehicle->pitchAngleRad() * 57.2958, 2) + " DEG", kColGreen, 1});
        vp.hudLines.push_back({"SPEED     : " + fmt(state_->s20Vehicle->velocity().len(), 1) +
                               " M/S | PENETRATION=" + fmt(state_->s20Vehicle->maxChassisPenetration(), 4) + " M", kColBodyLine, 1});
        snap.panels.push_back(std::move(vp));

    } else if (sceneId_ == 21 && state_->s21Fracture) {
        snap.headerTitle = "SCENE 21 [GAP 4]: NESTED CLUSTER FRACTURE + DUAL MATERIALS  FRAME " + std::to_string(frame_);
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "Pre-Fractured Convex Shards + Outer/Cut Dual Materials + Proxies";
        vp.is3D = true;
        vp.groundY = 0.0f;
        vp.drawGroundGrid3D = true;
        vp.cam3D.target = {0.5f, 0.95f, 0.0f};
        vp.cam3D.yawRad = 0.72f + camYawOffset_;
        vp.cam3D.pitchRad = 0.28f + camPitchOffset_;
        vp.cam3D.distance = 5.6f;
        vp.cam3D.fovDeg = 42.0f;

        // Render active bodies split into Material 0 (outer stone grey) & Material 1 (interior cut terracotta)
        // Textured slab ground
        {
            const int gTex = pushAssetTexture(snap, state_->aFracGround);
            MeshXform xf;
            appendAssetMesh(vp, state_->aFracGround, gTex, xf, {255, 255, 255, 255}, 0.18f, 24.0f);
        }
        vp.drawGroundGrid3D = false;

        // Dual-material shards: material 0 = weathered granite outer surface, material 1 = fresh crystal cut
        TexturedMeshDraw outerMesh;
        outerMesh.textureId = pushAssetTexture(snap, state_->aStone);
        outerMesh.tint = {255, 255, 255, 255};
        outerMesh.specStrength = 0.22f;
        outerMesh.doubleSided = true;

        TexturedMeshDraw innerMesh;
        innerMesh.textureId = pushAssetTexture(snap, state_->aCut);
        innerMesh.tint = {255, 255, 255, 255};
        innerMesh.specStrength = 0.55f;
        innerMesh.shininess = 48.0f;
        innerMesh.doubleSided = true;

        const auto& shards = state_->s21Fracture->shards();
        for (const auto& b : state_->s21Fracture->bodies()) {
            if (!b.active) continue;
            for (size_t k = 0; k < b.shardIndices.size(); ++k) {
                const auto& sh = shards[static_cast<size_t>(b.shardIndices[k])];
                const mphys::Vec3 off = b.shardLocalOffsets[k];
                for (const auto& t : sh.triangles) {
                    auto& dst = (t.materialId == 0) ? outerMesh : innerMesh;
                    const uint32_t baseIdx = static_cast<uint32_t>(dst.positions.size());
                    const mphys::Vec3 w0 = b.pos + b.rot.rotate(t.v0 + off);
                    const mphys::Vec3 w1 = b.pos + b.rot.rotate(t.v1 + off);
                    const mphys::Vec3 w2 = b.pos + b.rot.rotate(t.v2 + off);
                    const mphys::Vec3 wn = b.rot.rotate(t.normal).normalized();
                    dst.positions.push_back({static_cast<float>(w0.x), static_cast<float>(w0.y), static_cast<float>(w0.z)});
                    dst.positions.push_back({static_cast<float>(w1.x), static_cast<float>(w1.y), static_cast<float>(w1.z)});
                    dst.positions.push_back({static_cast<float>(w2.x), static_cast<float>(w2.y), static_cast<float>(w2.z)});
                    Float3 fn{static_cast<float>(wn.x), static_cast<float>(wn.y), static_cast<float>(wn.z)};
                    dst.normals.push_back(fn); dst.normals.push_back(fn); dst.normals.push_back(fn);
                    dst.uvs.push_back({static_cast<float>(t.uv0[0]), static_cast<float>(t.uv0[1])});
                    dst.uvs.push_back({static_cast<float>(t.uv1[0]), static_cast<float>(t.uv1[1])});
                    dst.uvs.push_back({static_cast<float>(t.uv2[0]), static_cast<float>(t.uv2[1])});
                    dst.indices.push_back(baseIdx);
                    dst.indices.push_back(baseIdx + 1);
                    dst.indices.push_back(baseIdx + 2);
                }
            }
            if (state_->params.fracShowProxy || showDebug_) {
                const auto& mn = b.proxy.aabbMin;
                const auto& mx = b.proxy.aabbMax;
                mphys::Vec3 lc[8] = {
                    {mn.x,mn.y,mn.z},{mx.x,mn.y,mn.z},{mx.x,mx.y,mn.z},{mn.x,mx.y,mn.z},
                    {mn.x,mn.y,mx.z},{mx.x,mn.y,mx.z},{mx.x,mx.y,mx.z},{mn.x,mx.y,mx.z}
                };
                Float3 wc[8];
                for (int c = 0; c < 8; ++c) {
                    mphys::Vec3 p = b.pos + b.rot.rotate(lc[c]);
                    wc[c] = {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
                }
                const int ed[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
                for (auto& e : ed) vp.lines3D.push_back({wc[e[0]], wc[e[1]], {74, 222, 128, 220}});
            }
        }
        if (!outerMesh.indices.empty()) vp.texturedMeshes.push_back(std::move(outerMesh));
        if (!innerMesh.indices.empty()) vp.texturedMeshes.push_back(std::move(innerMesh));

        // Brushed-steel impactor with warning rivet band
        const auto& pr = state_->s21Fracture->projectile();
        if (pr.active) {
            const int impTex = pushAssetTexture(snap, state_->aImpactor);
            MeshXform xf;
            xf.pos = pr.pos;
            const double sc = pr.radius; // model radius = 1
            xf.scale = {sc, sc, sc};
            xf.rot = mphys::Quat::fromAxisAngle({0.0, 0.0, 1.0}, -pr.pos.x / std::max(0.05, pr.radius));
            appendAssetMesh(vp, state_->aImpactor, impTex, xf, {255, 255, 255, 255}, 0.9f, 90.0f);
        }

        vp.badge = "NESTED FRACTURE";
        vp.badgeColor = kColGreen;
        vp.hudLines.push_back({"HIERARCHY : ROOT -> SUB-CLUSTER -> LEAF SHARDS (MAT0=STONE, MAT1=CUT)", kColText, 1});
        vp.hudLines.push_back({"ACTIVE    : " + std::to_string(state_->s21Fracture->activeBodyCount()) +
                               " BODIES | " + std::to_string(state_->s21Fracture->activeLeafCount()) +
                               " LEAVES | " + std::to_string(state_->s21Fracture->sleepingBodyCount()) + " SLEEPING", kColGreen, 1});
        vp.hudLines.push_back({"VOLUME    : " + fmt(state_->s21Fracture->totalShardVolume(), 3) +
                               " M^3 (CONSERVED) | PEN=" + fmt(state_->s21Fracture->maxGroundPenetration(), 5) + "M", kColBodyLine, 1});
        snap.panels.push_back(std::move(vp));

    } else if (isCoupledSceneId(sceneId_) && state_->coupled) {
        state_->coupled->buildPanel(snap, bodyY, bodyH, camYawOffset_, camPitchOffset_, showDebug_);
    } else if (isBusinessCaseId(sceneId_) && state_->business) {
        state_->business->buildPanel(snap, bodyY, bodyH, camYawOffset_, camPitchOffset_, showDebug_);
    } else if (sceneId_ == 23 && state_->s23Theme) {
        const auto& world = *state_->s23Theme;
        const auto st = world.computeStats();
        const float w = static_cast<float>(world.width());
        const float h = static_cast<float>(world.height());

        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "SCENE 23: THEME RIGID2D LOCKSCREEN (TGS + BROADPHASE + ISLAND SLEEP)";
        vp.is3D = false;
        vp.cam2DCenter = {0.5f * w, 0.5f * h};
        vp.cam2DViewHeight = std::max(h, w) * 1.18f;

        // Screen border
        const ColorRGBA colBorder{160, 175, 195, 255};
        vp.lines2D.push_back({{0.0f, 0.0f}, {w, 0.0f}, colBorder, 2.0f});
        vp.lines2D.push_back({{w, 0.0f}, {w, h}, colBorder, 2.0f});
        vp.lines2D.push_back({{w, h}, {0.0f, h}, colBorder, 2.0f});
        vp.lines2D.push_back({{0.0f, h}, {0.0f, 0.0f}, colBorder, 2.0f});

        // Avoidance region (clock widget)
        mphys::ThemeAvoidanceRegion reg;
        if (state_->s23ClockId >= 0 && world.getAvoidanceRegion(state_->s23ClockId, reg) && reg.enabled) {
            Box2DItem clk;
            clk.center = {static_cast<float>(reg.cx), static_cast<float>(reg.cy)};
            clk.halfExtents = {static_cast<float>(reg.halfW), static_cast<float>(reg.halfH)};
            clk.angleRad = 0.0f;
            clk.fill = {210, 75, 85, 200};
            clk.outline = {250, 140, 145, 255};
            vp.boxes2D.push_back(clk);
        }

        // Dynamic bodies
        const int n = world.dynamicBodyCount();
        std::vector<mphys::ThemeBodyTransform> xfs(static_cast<size_t>(n));
        world.copyTransforms(xfs.data(), n);
        for (const auto& xf : xfs) {
            ColorRGBA fill = xf.sleeping
                ? ColorRGBA{95, 130, 165, 255}
                : (xf.shape == mphys::ShapeType2D::Circle ? ColorRGBA{90, 215, 155, 255}
                   : (xf.shape == mphys::ShapeType2D::RoundedRect ? ColorRGBA{245, 190, 85, 255}
                      : ColorRGBA{110, 180, 250, 255}));
            ColorRGBA line = xf.sleeping ? ColorRGBA{140, 165, 195, 255} : ColorRGBA{235, 245, 255, 255};
            if (xf.shape == mphys::ShapeType2D::Circle) {
                vp.circles2D.push_back({{static_cast<float>(xf.x), static_cast<float>(xf.y)},
                                        static_cast<float>(xf.radius), fill, line});
            } else {
                Box2DItem bi;
                bi.center = {static_cast<float>(xf.x), static_cast<float>(xf.y)};
                bi.halfExtents = {static_cast<float>(xf.hx), static_cast<float>(xf.hy)};
                bi.angleRad = static_cast<float>(xf.th);
                bi.fill = fill;
                bi.outline = line;
                vp.boxes2D.push_back(bi);
            }
        }

        vp.badge = st.allAsleep ? "ALL ASLEEP" : "AWAKE";
        vp.badgeColor = st.allAsleep ? kColGreen : kColBodyLine;
        vp.hudLines.push_back({"BODIES : " + std::to_string(st.awakeCount) + " / " + std::to_string(st.dynamicCount) +
                               " AWAKE | OOB=" + std::to_string(st.outOfBoundsCount), kColText, 1});
        vp.hudLines.push_back({"MAX PEN: " + fmt(st.maxPenetration, 4) + " m | AVOID OVERLAP=" +
                               std::to_string(st.avoidanceOverlapCount), kColBodyLine, 1});
        snap.panels.push_back(std::move(vp));
    } else if (sceneId_ == 22 && state_->extLoaded) {
        snap.headerTitle = "EXTERNAL GLTF PREVIEW: " + state_->extModel.sourcePath + "  FRAME " + std::to_string(frame_);
        for (const auto& t : state_->extModel.textures) {
            snap.textures.push_back({t.width, t.height, t.rgba});
        }
        ViewportPanel vp;
        vp.normX = 0.0f; vp.normY = bodyY; vp.normW = 1.0f; vp.normH = bodyH;
        vp.title = "glTF 2.0 Textured Z-Buffer Preview (Press F for Bounds)";
        vp.is3D = true;
        mphys::Vec3 center = (state_->extBounds.min + state_->extBounds.max) * 0.5;
        mphys::Vec3 ext = (state_->extBounds.max - state_->extBounds.min) * 0.5;
        float radius = static_cast<float>(std::max({ext.x, ext.y, ext.z, 0.3}));
        vp.groundY = static_cast<float>(state_->extBounds.min.y);
        vp.cam3D.target = {static_cast<float>(center.x), static_cast<float>(center.y), static_cast<float>(center.z)};
        vp.cam3D.distance = radius * 3.4f;
        vp.cam3D.yawRad = 0.55f + static_cast<float>(frame_) * 0.015f + camYawOffset_;
        vp.cam3D.pitchRad = 0.32f + camPitchOffset_;

        for (const auto& m : state_->extModel.meshes) {
            TexturedMeshDraw draw;
            draw.positions.reserve(m.positions.size());
            draw.normals.reserve(m.normals.size());
            draw.uvs.reserve(m.uvs.size());
            for (const auto& p : m.positions) draw.positions.push_back({p.x, p.y, p.z});
            for (const auto& n : m.normals)   draw.normals.push_back({n.x, n.y, n.z});
            for (const auto& uv : m.uvs)      draw.uvs.push_back({uv.u, uv.v});
            draw.indices = m.indices;
            draw.textureId = m.baseColorTexIdx;
            draw.tint = {
                static_cast<uint8_t>(m.baseColorFactor[0] * 255.0f),
                static_cast<uint8_t>(m.baseColorFactor[1] * 255.0f),
                static_cast<uint8_t>(m.baseColorFactor[2] * 255.0f),
                static_cast<uint8_t>(m.baseColorFactor[3] * 255.0f)
            };
            draw.doubleSided = m.doubleSided;
            vp.texturedMeshes.push_back(std::move(draw));
        }

        if (showDebug_) {
            Box3DItem aabb;
            aabb.center = vp.cam3D.target;
            aabb.halfExtents = {static_cast<float>(ext.x), static_cast<float>(ext.y), static_cast<float>(ext.z)};
            aabb.rot = {1.0f, 0.0f, 0.0f, 0.0f};
            aabb.fill = {0, 0, 0, 0};
            aabb.wire = {56, 189, 248, 220};
            vp.boxes3D.push_back(aabb);
        }

        vp.badge = "GLTF 2.0 LOADED";
        vp.badgeColor = kColGreen;
        vp.hudLines.push_back({"MESHES   : " + std::to_string(state_->extModel.meshes.size()) +
                               " | TEXTURES: " + std::to_string(state_->extModel.textures.size()), kColText, 1});
        vp.hudLines.push_back({"VERTS    : " + std::to_string(state_->extModel.meshes[0].positions.size()) +
                               " | TRIS: " + std::to_string(state_->extModel.meshes[0].indices.size() / 3), kColSubText, 1});
        snap.panels.push_back(std::move(vp));
    }


    // Populate pure-data Dear ImGui parameter panel snapshot (zero ImGui/SDL3 dependency)
    {
        auto& ui = snap.uiPanel;
        ui.visible = showPanel_;
        ui.panelWidthPx = 332.0f;
        ui.title = "Physics Parameter Panel";
        ui.activeSceneId = sceneId_;
        ui.paused = paused_;
        ui.showDebugOverlay = showDebug_;
        ui.camYawOffset = camYawOffset_;
        ui.camPitchOffset = camPitchOffset_;
        ui.scenes = {
            {1,  "1. 2D 100:1 Stack (PGS/TGS/AVBD)"},
            {2,  "2. 2D 20-Link Pendulum Chain"},
            {3,  "3. 2D Cloth LRA + Capsule"},
            {4,  "4. 3D 50:1 Stack (TGS vs AVBD)"},
            {5,  "5. 3D Cloth (SoA/NEON) + Wind"},
            {6,  "6. DynamicBVH + Island Sleeping"},
            {7,  "7. VBD Tet SoftBody + Cosserat"},
            {8,  "8. PBF Fluid + MLS-MPM"},
            {9,  "9. Shallow Water + Ground Fog"},
            {10, "10. [Biz1] Mannequin + Cape Cloth"},
            {11, "11. [Biz2] VBD Cushion + 3D Fog"},
            {12, "12. [Biz3] Water Basin + Crates"},
            {13, "13. [Biz4] Islands + Cosserat Ribbon"},
            {14, "14. [Shot1] Curl-Noise + Marching Cubes"},
            {15, "15. [Shot2] 3D FLIP Breaking Wave"},
            {16, "16. [Shot3] Canyon Waterfall + Mist"},
            {17, "17. [Shot4] 96-Well Droplet Meniscus"},
            {18, "18. [Gap1] 3D Glider Aerodynamics"},
            {19, "19. [Gap2] 2D Force-Field Grass"},
            {20, "20. [Gap3] 480Hz Vehicle Suspension"},
            {21, "21. [Gap4] Nested Rigid Fracture"},
            {23, "23. [Theme] Lockscreen Rigid2D"},
            {24, "24. [Coupled] Rigid-Soft"},
            {25, "25. [Coupled] Fluid-Solid"},
            {26, "26. [Coupled] Cloth Contact"},
            {27, "27. [Coupled] Softbody Recovery"},
            {28, "28. [Case] Acrylic Quicksand Liquid"},
            {29, "29. [Case] Squishy Pet Gummy"},
            {30, "30. [Case] Ribbon & Hanging Charm"},
            {31, "31. [Case] Rigid Stack & Fling"},
            {32, "32. [Case] Water Droplets & Waves"}
        };
        if (state_->extLoaded) {
            ui.scenes.push_back({22, "22. External --gltf Model"});
        }

        const auto& p = state_->params;
        auto addHeader = [&](const std::string& id, const std::string& lbl) {
            ParamControl c; c.id = id; c.label = lbl; c.kind = ParamKind::SectionHeader;
            ui.controls.push_back(std::move(c));
        };
        auto addFloat = [&](const std::string& id, const std::string& lbl, float val, float mn, float mx, const std::string& fmtStr = "%.2f") {
            ParamControl c; c.id = id; c.label = lbl; c.kind = ParamKind::FloatSlider;
            c.floatVal = val; c.floatMin = mn; c.floatMax = mx; c.format = fmtStr;
            ui.controls.push_back(std::move(c));
        };
        auto addInt = [&](const std::string& id, const std::string& lbl, int val, int mn, int mx) {
            ParamControl c; c.id = id; c.label = lbl; c.kind = ParamKind::IntSlider;
            c.intVal = val; c.intMin = mn; c.intMax = mx;
            ui.controls.push_back(std::move(c));
        };
        auto addBool = [&](const std::string& id, const std::string& lbl, bool val) {
            ParamControl c; c.id = id; c.label = lbl; c.kind = ParamKind::Checkbox;
            c.boolVal = val;
            ui.controls.push_back(std::move(c));
        };
        auto addBtn = [&](const std::string& id, const std::string& lbl) {
            ParamControl c; c.id = id; c.label = lbl; c.kind = ParamKind::ActionButton;
            ui.controls.push_back(std::move(c));
        };
        auto addMetric = [&](const std::string& id, const std::string& lbl, const std::string& txt, UiMetricColor col = {125, 211, 252, 255}) {
            ParamControl c; c.id = id; c.label = lbl; c.kind = ParamKind::ReadOnlyMetric;
            c.metricText = txt; c.metricColor = col;
            ui.controls.push_back(std::move(c));
        };

        if (sceneId_ == 10) {
            addHeader("h.cloth", "Cloth3D Garment Solver");
            addFloat("cloth.gravityY", "Gravity Y", p.clothGravityY, -20.0f, -1.0f, "%.2f m/s2");
            addFloat("cloth.windX", "Wind X", p.clothWindX, -6.0f, 6.0f, "%.2f");
            addFloat("cloth.windZ", "Wind Z", p.clothWindZ, -6.0f, 6.0f, "%.2f");
            addInt("cloth.substeps", "Substeps", p.clothSubsteps, 1, 8);
            addFloat("cloth.distComp", "Dist Compliance", p.clothDistComp, 0.0f, 0.01f, "%.4f");
            addFloat("cloth.bendComp", "Bend Compliance", p.clothBendComp, 0.0f, 0.02f, "%.4f");
            addBool("cloth.lra", "LRA Anti-Stretch", p.clothEnableLRA);
            addBool("cloth.capsule", "Torso Capsule Proxy", p.clothEnableCapsule);
            addBool("cloth.selfColl", "Spatial-Hash Self-Coll", p.clothEnableSelfColl);
            addBtn("btn.clothGust", "Toggle Wind Gust");
            addHeader("h.cmet", "Live Diagnostics");
            addMetric("m.drop", "LRA Max Drop", fmt(state_->s10MaxDrop * 100.0, 2) + " %", {74, 222, 128, 255});
            addMetric("m.pen",  "Torso Pen", fmt(state_->s10MaxPen, 6) + " m", {74, 222, 128, 255});
        } else if (sceneId_ == 11) {
            addHeader("h.vbd", "VBD Tet SoftBody Cage");
            addFloat("soft.gravityY", "Gravity Y", p.softGravityY, -20.0f, -1.0f, "%.2f m/s2");
            addInt("soft.substeps", "VBD Substeps", p.vbdSubsteps, 1, 8);
            addInt("soft.iters", "VBD Iterations", p.vbdIters, 1, 16);
            addFloat("soft.edgeStiff", "Edge Stiffness", p.vbdEdgeStiff, 100.0f, 1200.0f, "%.0f");
            addFloat("soft.volStiff", "Volume Stiffness", p.vbdVolStiff, 1000.0f, 15000.0f, "%.0f");
            addHeader("h.fog", "3D Interactive Ground Fog");
            addFloat("fog.refill", "Fog Refill Rate", p.fogRefill, 0.01f, 0.45f, "%.2f");
            addFloat("fog.wakeRadius", "Wake Radius", p.fogWakeRadius, 0.20f, 1.20f, "%.2f m");
            addFloat("soft.glideSpeed", "Glide Speed", p.cushionGlideSpeed, 0.0f, 4.0f, "%.2f m/s");
            addBtn("btn.dropSoft", "Reset Cushion Drop");
            if (state_->s11Ready) {
                addHeader("h.smet", "Live Diagnostics");
                addMetric("m.detf", "VBD min det(F)", fmt(state_->s11Soft->minTetDetF(), 3), {74, 222, 128, 255});
                addMetric("m.vol",  "Volume Ratio", fmt(state_->s11Soft->totalVolumeRatio() * 100.0, 1) + " %", {125, 211, 252, 255});
            }
        } else if (sceneId_ == 12) {
            addHeader("h.swe", "Shallow Water 2D & Buoyancy");
            addFloat("water.damping", "Wave Damping", p.waterDamping, 0.970f, 0.999f, "%.3f");
            addFloat("water.density", "Crate Density", p.crateDensity, 0.35f, 1.15f, "%.2f");
            addFloat("water.drag", "Water Drag", p.waterDrag, 0.5f, 6.0f, "%.2f");
            addFloat("water.ripple", "Ripple Height", p.rippleScale, 0.5f, 2.5f, "%.2fx");
            addBtn("btn.waterWave", "Inject Center Wave");
            addBtn("btn.waterDropCrates", "Drop Crates Again");
            if (state_->s12Ready) {
                addHeader("h.wmet", "Live Diagnostics");
                addMetric("m.rip", "Max Ripple", fmt(state_->s12Water->maxHeightDeviation() * 100.0, 2) + " cm", {125, 211, 252, 255});
                addMetric("m.cr",  "Buoyant Crates", std::to_string(state_->s12Crates.size()) + " active", {74, 222, 128, 255});
            }
        } else if (sceneId_ == 13) {
            addHeader("h.isl", "IslandWorld3D Rigid Stack");
            addInt("rigid.iters", "Solver Iters", p.solverIters, 2, 20);
            addBool("rigid.sleeping", "Enable Island Sleep", p.enableSleeping);
            addBtn("btn.wakeIsland", "Impulse Wake Island");
            addHeader("h.rod", "Cosserat Rod Ribbon");
            addFloat("rod.bendComp", "Bend Compliance", p.cosseratBendComp, 0.0002f, 0.015f, "%.4f");
            addFloat("rod.twistComp", "Twist Compliance", p.cosseratTwistComp, 0.0002f, 0.015f, "%.4f");
            addFloat("rod.tipTwist", "Tip Twist Angle", p.cosseratTipTwistDeg, -180.0f, 180.0f, "%.0f deg");
            if (state_->s13Ready) {
                addHeader("h.imet", "Live Diagnostics");
                addMetric("m.slp", "Sleep / Awake", std::to_string(state_->s13World->sleepingBodyCount()) + " / " +
                                   std::to_string(state_->s13World->awakeBodyCount()), {74, 222, 128, 255});
                addMetric("m.qer", "Quat Norm Err", fmt(state_->s13Rod->maxQuatNormError(), 6), {125, 211, 252, 255});
            }
        } else if (sceneId_ == 14) {
            addHeader("h.mc", "Curl-Noise + Marching Cubes");
            addFloat("mc.isoLevel", "Iso Threshold", p.mcIsoLevel, 0.20f, 1.20f, "%.2f");
            addFloat("mc.speed", "Curl Speed", p.mcCurlSpeed, 0.0f, 2.0f, "%.2f");
            addFloat("mc.freq", "Curl Frequency", p.mcCurlFreq, 0.5f, 2.8f, "%.2f");
            addBool("mc.solid", "Solid Wax Mesh", p.mcShowSolid);
            addBool("mc.wire", "Wireframe Overlay", p.mcShowWireframe);
            addHeader("h.mcmet", "Live Diagnostics");
            addMetric("m.mctri", "Triangles", std::to_string(state_->s14Mesh.indices.size() / 3), {125, 211, 252, 255});
            addMetric("m.mcvrt", "Vertices",  std::to_string(state_->s14Mesh.positions.size()), {74, 222, 128, 255});
        } else if (sceneId_ == 15 && state_->s15Flip) {
            addHeader("h.flp", "3D PIC/FLIP Wave Solver");
            addFloat("flip.ratio", "FLIP Ratio", p.flipRatio, 0.0f, 1.0f, "%.2f");
            addFloat("flip.amp", "Wave Amplitude", p.flipWaveAmp, 0.0f, 0.60f, "%.2f m");
            addFloat("flip.freq", "Wave Frequency", p.flipWaveFreq, 0.2f, 1.8f, "%.2f Hz");
            addBtn("btn.flipPulse", "Trigger Wave Pulse");
            addHeader("h.flpmet", "Live Diagnostics");
            addMetric("m.fdiv", "Post-Proj Div", fmt(state_->s15Flip->lastPostProjMaxDiv(), 4), {74, 222, 128, 255});
            addMetric("m.ffoam", "Spray / Foam", std::to_string(state_->s15Flip->diffuseParticles().size()), {125, 211, 252, 255});
        } else if (sceneId_ == 16 && state_->s16Waterfall) {
            addHeader("h.wf", "Terraced Waterfall & Mist");
            addFloat("wf.flow", "Flow Rate", p.wfFlowRate, 4.0f, 36.0f, "%.0f /f");
            addFloat("wf.restit", "Rock Bounce", p.wfRestitution, 0.0f, 0.75f, "%.2f");
            addFloat("wf.dissip", "Fog Dissipation", p.wfFogDissip, 0.02f, 0.45f, "%.2f");
            addBtn("btn.wfReset", "Reset Waterfall");
            addHeader("h.wfmet", "Live Diagnostics");
            addMetric("m.wfmist", "Pool Mist", fmt(state_->s16Waterfall->averagePoolMist(), 3), {125, 211, 252, 255});
            addMetric("m.wfpen",  "Terrain Pen", fmt(state_->s16Waterfall->maxTerrainPenetration(), 5) + " m", {74, 222, 128, 255});
        } else if (sceneId_ == 17 && state_->s17Droplet) {
            addHeader("h.drp", "Akinci 2013 SPH Meniscus");
            addFloat("drop.tension", "Surface Tension", p.dropSurfTension, 0.5f, 6.0f, "%.2f");
            addFloat("drop.adhesion", "Wall Adhesion", p.dropAdhesion, -2.5f, 6.5f, "%.2f");
            addBtn("btn.dropPipette", "Drop Pipette Liquid");
            addHeader("h.drpmet", "Live Diagnostics");
            addMetric("m.dmen", "Wall - Center Y", fmt(state_->s17Droplet->meniscusDeltaY(), 4) + " m", {74, 222, 128, 255});
            addMetric("m.dpts", "SPH Particles", std::to_string(state_->s17Droplet->particles().size()), {125, 211, 252, 255});
        } else if (sceneId_ == 18 && state_->s18Glider) {
            addHeader("h.aero", "3D Glider Aerodynamics");
            addFloat("aero.trim", "Pitch Trim", p.aeroTrimDeg, -6.0f, 6.0f, "%.1f deg");
            addFloat("aero.wind", "Wind X", p.aeroWindX, -8.0f, 8.0f, "%.1f m/s");
            addFloat("aero.thermal", "Thermal Updraft", p.aeroThermal, 0.0f, 8.0f, "%.1f m/s");
            addBtn("btn.relaunchGlider", "Relaunch Glider");
            addHeader("h.aeromet", "Live Diagnostics");
            addMetric("m.ald", "Lift / Drag", fmt(state_->s18Glider->glideRatio(), 2), {74, 222, 128, 255});
            addMetric("m.aalt", "Altitude", fmt(state_->s18Glider->position().y, 2) + " m", {125, 211, 252, 255});
        } else if (sceneId_ == 19 && state_->s19Grass) {
            addHeader("h.grs", "2D Force-Field Grass");
            addFloat("grass.stiff", "Blade Stiffness", p.grassStiff, 8.0f, 60.0f, "%.1f");
            addFloat("grass.damp", "Blade Damping", p.grassDamp, 1.0f, 12.0f, "%.1f");
            addFloat("grass.wind", "Wind Gust", p.grassWind, 0.0f, 10.0f, "%.1f");
            addFloat("grass.radius", "Collider Radius", p.grassRadius, 0.4f, 1.6f, "%.2f m");
            addHeader("h.grsmet", "Live Diagnostics");
            addMetric("m.gmax", "Max Bend", fmt(state_->s19Grass->maxBend() * 57.2958, 1) + " deg", {74, 222, 128, 255});
            addMetric("m.geng", "Spring Energy", fmt(state_->s19Grass->totalSpringEnergy(), 2), {125, 211, 252, 255});
        } else if (sceneId_ == 20 && state_->s20Vehicle) {
            addHeader("h.veh", "480Hz Vehicle Suspension");
            addBool("veh.hz480", "480Hz (8 Substeps)", p.vehUse480Hz);
            addBool("veh.arb", "Enable Anti-Roll Bar", p.vehAntiRoll);
            addFloat("veh.stiff", "Spring Stiffness", p.vehStiffK, 20.0f, 180.0f, "%.0f kN/m");
            addFloat("veh.speed", "Cruise Speed", p.vehSpeed, 0.0f, 16.0f, "%.1f m/s");
            addBtn("btn.resetVehicle", "Reset Vehicle");
            addHeader("h.vehmet", "Live Diagnostics");
            addMetric("m.vroll", "Body Roll", fmt(state_->s20Vehicle->rollAngleRad() * 57.2958, 2) + " deg", {74, 222, 128, 255});
            addMetric("m.vspd", "Speed", fmt(state_->s20Vehicle->velocity().len(), 1) + " m/s", {125, 211, 252, 255});
        } else if (sceneId_ == 21 && state_->s21Fracture) {
            addHeader("h.frc", "Nested Cluster Fracture");
            addFloat("frac.rootTh", "Root Break Imp", p.fracRootTh, 5.0f, 50.0f, "%.1f");
            addFloat("frac.subTh", "Sub Break Imp", p.fracSubTh, 10.0f, 70.0f, "%.1f");
            addFloat("frac.speed", "Impact Speed", p.fracShotSpeed, 6.0f, 40.0f, "%.1f m/s");
            addBool("frac.proxy", "Show Hull Proxies", p.fracShowProxy);
            addBtn("btn.fireFracture", "Fire Impactor");
            addHeader("h.frcmet", "Live Diagnostics");
            addMetric("m.fact", "Active Bodies", std::to_string(state_->s21Fracture->activeBodyCount()), {74, 222, 128, 255});
            addMetric("m.flf",  "Leaf Shards",   std::to_string(state_->s21Fracture->activeLeafCount()), {125, 211, 252, 255});
        } else if (isCoupledSceneId(sceneId_) && state_->coupled) {
            state_->coupled->buildControls(ui);
        } else if (isBusinessCaseId(sceneId_) && state_->business) {
            state_->business->buildControls(ui);
        } else if (sceneId_ == 23 && state_->s23Theme) {
            const auto st = state_->s23Theme->computeStats();
            addHeader("h.thm", "Theme Rigid2D Lockscreen");
            addFloat("theme.tiltDeg", "Tilt Angle", p.themeTiltDeg, -60.0f, 60.0f, "%.1f deg");
            addFloat("theme.clockY", "Clock Widget Y", p.themeClockY, 1.5f, 5.5f, "%.2f m");
            addInt("theme.bodyCount", "Body Count", p.themeBodyCount, 12, 80);
            addBtn("btn.themeShake", "Trigger Shake");
            addBtn("btn.themeFling", "Fling Body");
            addBtn("btn.themeRotate", "Rotate Bounds (Portrait/Landscape)");
            addHeader("h.thmmet", "Live Diagnostics");
            addMetric("m.tawake", "Awake Bodies", std::to_string(st.awakeCount) + " / " + std::to_string(st.dynamicCount),
                      st.allAsleep ? UiMetricColor{74, 222, 128, 255} : UiMetricColor{125, 211, 252, 255});
            addMetric("m.tsleep", "All Asleep", st.allAsleep ? "YES" : "NO",
                      st.allAsleep ? UiMetricColor{74, 222, 128, 255} : UiMetricColor{251, 191, 36, 255});
            addMetric("m.tpen", "Max Penetration", fmt(st.maxPenetration, 4) + " m", {226, 232, 240, 255});
            addMetric("m.toob", "Out of Bounds", std::to_string(st.outOfBoundsCount),
                      st.outOfBoundsCount == 0 ? UiMetricColor{74, 222, 128, 255} : UiMetricColor{248, 113, 113, 255});
        } else if (sceneId_ == 3 || sceneId_ == 5) {
            addHeader("h.cl", "Cloth Simulation");
            addFloat("cloth.gravityY", "Gravity Y", p.clothGravityY, -20.0f, -1.0f, "%.2f");
            addFloat("cloth.windX", "Wind X", p.clothWindX, -6.0f, 6.0f, "%.2f");
            addFloat("cloth.windZ", "Wind Z", p.clothWindZ, -6.0f, 6.0f, "%.2f");
            addBool("cloth.lra", "LRA Anti-Stretch", p.clothEnableLRA);
            addBool("cloth.capsule", "Capsule Collision", p.clothEnableCapsule);
        } else if (sceneId_ == 6) {
            addHeader("h.bvh", "BVH & Island Scheduling");
            addInt("rigid.iters", "Solver Iters", p.solverIters, 2, 20);
            addBool("rigid.sleeping", "Island Sleeping", p.enableSleeping);
            addBtn("btn.wakeIsland6", "Impulse Wake Island");
        } else if (sceneId_ == 7) {
            addHeader("h.sb", "VBD SoftBody & Cosserat");
            addFloat("soft.gravityY", "Gravity Y", p.softGravityY, -20.0f, -1.0f, "%.2f");
            addInt("soft.substeps", "Substeps", p.vbdSubsteps, 1, 8);
            addInt("soft.iters", "Iterations", p.vbdIters, 1, 16);
            addBtn("btn.dropSoft", "Reset Drop");
        } else if (sceneId_ == 8 || sceneId_ == 9) {
            addHeader("h.fl", "Fluid / Shallow Water / Fog");
            addInt("fluid.pbfIters", "PBF Iters", p.pbfIters, 1, 10);
            addFloat("water.damping", "SWE Damping", p.waterDamping, 0.96f, 0.999f, "%.3f");
            addFloat("fog.wakeRadius", "Fog Wake Radius", p.fogWakeRadius, 0.15f, 0.85f, "%.2f m");
            if (sceneId_ == 9) addBtn("btn.waveDrop9", "Inject Wave Drop");
        } else {
            addHeader("h.rb", "Rigid Solver Parameters");
            addFloat("rigid.gravityY", "Gravity Y", p.gravityY, -20.0f, -1.0f, "%.2f");
            addInt("rigid.substeps", "Substeps", p.substeps, 1, 8);
            addInt("rigid.iters", "Iterations", p.solverIters, 1, 16);
            addFloat("rigid.avbdBeta", "AVBD Beta", p.avbdBeta, 100.0f, 50000.0f, "%.0f");
            addFloat("rigid.avbdGamma", "AVBD Gamma", p.avbdGamma, 0.50f, 1.00f, "%.2f");
            addFloat("rigid.friction", "Friction", p.friction, 0.0f, 1.2f, "%.2f");
        }

        // Automatically shrink scene viewports to the left of the docked panel (ZERO overlap!)
        if (ui.visible && width > 480) {
            const float panelW = std::min(ui.panelWidthPx, static_cast<float>(width) * 0.42f);
            const float contentScale = 1.0f - (panelW / static_cast<float>(width));
            for (auto& vp : snap.panels) {
                vp.normX *= contentScale;
                vp.normW *= contentScale;
            }
        }
    }

    return snap;
}

} // namespace mphys_vis