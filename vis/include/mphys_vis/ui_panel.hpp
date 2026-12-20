#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mphys_vis {

// Pure data description of parameter panel controls & commands.
// Has ZERO dependency on ImGui, SDL3, or mphys.
struct UiMetricColor {
    uint8_t r = 220;
    uint8_t g = 232;
    uint8_t b = 248;
    uint8_t a = 255;
};

enum class ParamKind {
    SectionHeader,
    FloatSlider,
    IntSlider,
    Checkbox,
    ActionButton,
    ReadOnlyMetric
};

struct ParamControl {
    std::string id;
    std::string label;
    ParamKind kind = ParamKind::FloatSlider;

    float floatVal = 0.0f;
    float floatMin = 0.0f;
    float floatMax = 1.0f;
    std::string format = "%.2f";

    int intVal = 0;
    int intMin = 0;
    int intMax = 10;

    bool boolVal = false;

    std::string metricText;
    UiMetricColor metricColor{220, 232, 248, 255};
    std::string tooltip;
};

struct SceneOption {
    int id = 1;
    std::string name;
};

struct UiPanelSnapshot {
    bool visible = true;
    float panelWidthPx = 332.0f;
    std::string title = "Physics Parameters";
    int activeSceneId = 1;
    std::vector<SceneOption> scenes;
    bool paused = false;
    bool showDebugOverlay = false;
    float camYawOffset = 0.0f;
    float camPitchOffset = 0.0f;
    std::vector<ParamControl> controls;
};

enum class UiCommandKind {
    SetFloat,
    SetInt,
    SetBool,
    TriggerAction,
    SelectScene,
    TogglePause,
    SingleStep,
    ResetScene,
    SetDebugOverlay,
    TogglePanelVisible,
    SetCameraOffset,
    ResetCamera
};

struct UiCommand {
    UiCommandKind kind = UiCommandKind::TriggerAction;
    std::string id;
    float floatVal = 0.0f;
    float floatVal2 = 0.0f;
    int intVal = 0;
    bool boolVal = false;
};

} // namespace mphys_vis
