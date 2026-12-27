#pragma once

#include "mphys_ext/renderer/render_snapshot.hpp"
#include <memory>
#include <string>

namespace mphys_vis {

// Scene Adapter Layer: owns & steps mphys simulations + mphys_asset bindings and extracts
// read-only FrameSnapshots. Has ZERO dependency on SDL3 or any rendering backend.
class SceneRunner {
public:
    SceneRunner();
    ~SceneRunner();

    void selectScene(int sceneId); // 1..21, 23, 24..32 (10..13 = glTF textured business scenes, 24..27 = coupled scenes, 28..32 = mobile business cases)
    bool loadExternalGltf(const std::string& gltfPath); // Scene 14: external .glb/.gltf preview + physics
    void reset();
    void step(double dt = 1.0 / 60.0);

    void adjustCamera(float dYaw, float dPitch);
    void togglePause() { paused_ = !paused_; }
    void toggleDebugOverlay() { showDebug_ = !showDebug_; }
    void toggleParamPanel() { showPanel_ = !showPanel_; }
    void setParamPanelVisible(bool on) { showPanel_ = on; }
    bool isParamPanelVisible() const { return showPanel_; }
    void applyUiCommand(const UiCommand& cmd);
    void setDebugOverlay(bool on) { showDebug_ = on; }
    bool isPaused() const { return paused_; }
    bool showDebugOverlay() const { return showDebug_; }
    int currentScene() const { return sceneId_; }
    int frameIndex() const { return frame_; }

    FrameSnapshot buildSnapshot(int width, int height) const;

private:
    struct State;
    std::unique_ptr<State> state_;
    int sceneId_ = 1;
    int frame_ = 0;
    bool paused_ = false;
    bool showDebug_ = false;
    bool showPanel_ = true;
    float camYawOffset_ = 0.0f;
    float camPitchOffset_ = 0.0f;
};

} // namespace mphys_vis
