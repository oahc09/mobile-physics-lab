#pragma once

#include "mphys_vis/render_snapshot.hpp"
#include <memory>

namespace mphys_vis {

// Scene Adapter Layer: owns & steps mphys simulations and extracts read-only FrameSnapshots.
// Has ZERO dependency on SDL3 or any rendering backend.
class SceneRunner {
public:
    SceneRunner();
    ~SceneRunner();

    void selectScene(int sceneId); // 1..5
    void reset();
    void step(double dt = 1.0 / 60.0);

    void adjustCamera(float dYaw, float dPitch);
    void togglePause() { paused_ = !paused_; }
    bool isPaused() const { return paused_; }
    int currentScene() const { return sceneId_; }
    int frameIndex() const { return frame_; }

    FrameSnapshot buildSnapshot(int width, int height) const;

private:
    struct State;
    std::unique_ptr<State> state_;
    int sceneId_ = 1;
    int frame_ = 0;
    bool paused_ = false;
    float camYawOffset_ = 0.0f;
    float camPitchOffset_ = 0.0f;
};

} // namespace mphys_vis
