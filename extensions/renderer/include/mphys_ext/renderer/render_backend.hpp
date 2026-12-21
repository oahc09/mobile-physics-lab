#pragma once

#include "mphys_ext/renderer/render_snapshot.hpp"
#include <string>
#include <vector>

namespace mphys_vis {

// Backend-agnostic input events (no SDL3/Vulkan/Metal types exposed).
enum class InputAction {
    None,
    Quit,
    SelectScene1,
    SelectScene2,
    SelectScene3,
    SelectScene4,
    SelectScene5,
    SelectScene6,
    SelectScene7,
    SelectScene8,
    SelectScene9,
    SelectScene10,
    SelectScene11,
    SelectScene12,
    SelectScene13,
    ToggleDebugOverlay,
    ToggleParamPanel,
    TogglePause,
    SingleStep,
    ResetScene,
    CamYawLeft,
    CamYawRight,
    CamPitchUp,
    CamPitchDown
};

// Pure abstract rendering backend interface.
// Receives ONLY read-only FrameSnapshot data; knows nothing about physics solvers.
class IRenderBackend {
public:
    virtual ~IRenderBackend() = default;

    virtual bool initWindow(const std::string& title, int width, int height) = 0;
    virtual bool initOffscreen(int width, int height) = 0;
    virtual void shutdown() = 0;

    virtual std::vector<InputAction> pollEvents() = 0;
    virtual std::vector<UiCommand> consumeUiCommands() = 0;
    virtual void render(const FrameSnapshot& snapshot) = 0;
    virtual bool saveBMP(const std::string& path) = 0;
};

} // namespace mphys_vis
