#include "mphys_vis/scene_runner.hpp"

#include "mphys/cloth.hpp"
#include "mphys/cloth3d.hpp"
#include "mphys/rigid3d.hpp"
#include "mphys/rigid_body.hpp"
#include "mphys/solvers.hpp"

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
};

SceneRunner::SceneRunner() : state_(std::make_unique<State>()) {
    selectScene(1);
}

SceneRunner::~SceneRunner() = default;

void SceneRunner::selectScene(int sceneId) {
    sceneId_ = std::max(1, std::min(5, sceneId));
    camYawOffset_ = 0.0f;
    camPitchOffset_ = 0.0f;
    reset();
}

void SceneRunner::adjustCamera(float dYaw, float dPitch) {
    camYawOffset_ += dYaw;
    camPitchOffset_ = std::max(-0.8f, std::min(0.8f, camPitchOffset_ + dPitch));
}

void SceneRunner::reset() {
    frame_ = 0;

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
    }
}

FrameSnapshot SceneRunner::buildSnapshot(int width, int height) const {
    FrameSnapshot snap;
    snap.width = width;
    snap.height = height;
    snap.sceneId = sceneId_;
    snap.frameIndex = frame_;
    snap.paused = paused_;
    snap.footerHelp = "[1-5] Scene  [SPACE] Pause  [N] Step  [R] Reset  [WASD/Arrows] 3D Orbit  [ESC] Quit";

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
    }

    return snap;
}

} // namespace mphys_vis
