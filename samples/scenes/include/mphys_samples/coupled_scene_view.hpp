#pragma once

#include "mphys/coupled_scenes.hpp"
#include "mphys_ext/renderer/render_snapshot.hpp"

namespace mphys_vis {

// Showcase ids 24..27 map onto the four coupled scenes.
constexpr int kCoupledSceneFirst = 24;
constexpr int kCoupledSceneLast = 27;
inline bool isCoupledSceneId(int id) { return id >= kCoupledSceneFirst && id <= kCoupledSceneLast; }

// Adapter between CoupledSceneRunner and the renderer contract. Owns the simulation,
// translates UI commands into interactions and writes read-only snapshots.
class CoupledSceneView {
public:
    void select(int sceneId);
    void reset();
    void step(double dt);
    bool apply(const UiCommand& cmd);
    void buildPanel(FrameSnapshot& snap, float y, float h, float yawOff, float pitchOff, bool debug) const;
    void buildControls(UiPanelSnapshot& ui) const;
    const mphys::CoupledSceneRunner& runner() const { return runner_; }

private:
    mphys::CoupledSceneRunner runner_;
    float strength_ = 1.0f;
    float wind_ = 0.0f;
    int dragFrames_ = 0;
    mphys::Vec3 dragFrom_{0, 0, 0};
    mphys::Vec3 dragDelta_{0, 0, 0};
    int sceneId_ = kCoupledSceneFirst;
};

} // namespace mphys_vis
