#pragma once

#include "mphys/business_cases.hpp"
#include "mphys_ext/renderer/render_snapshot.hpp"

namespace mphys_vis {

// Showcase ids 28..32 map onto the five mobile business cases.
constexpr int kBusinessCaseFirst = 28;
constexpr int kBusinessCaseLast = 32;
inline bool isBusinessCaseId(int id) { return id >= kBusinessCaseFirst && id <= kBusinessCaseLast; }

// Adapter between BusinessCaseRunner and the renderer contract. Forwards UI actions
// as mobile inputs and draws only from BusinessCaseSnapshot.
class BusinessCaseView {
public:
    void select(int sceneId);
    void reset();
    void step(double dt);
    bool apply(const UiCommand& cmd);
    void buildPanel(FrameSnapshot& snap, float y, float h, float yawOff, float pitchOff, bool debug) const;
    void buildControls(UiPanelSnapshot& ui) const;
    const mphys::BusinessCaseRunner& runner() const { return runner_; }

private:
    void startGesture(mphys::Vec2 from, mphys::Vec2 delta, int frames);
    void applyTilt();

    mphys::BusinessCaseRunner runner_;
    float strength_ = 1.0f;
    float tiltDeg_ = 0.0f;
    int gesture_ = 0;
    int gestureLen_ = 1;
    mphys::Vec2 from_{0, 0};
    mphys::Vec2 delta_{0, 0};
    int sceneId_ = kBusinessCaseFirst;
};

} // namespace mphys_vis
