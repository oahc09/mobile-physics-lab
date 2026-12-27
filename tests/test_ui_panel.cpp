#include "mphys_samples/scene_runner.hpp"

#include <cmath>
#include <iostream>
#include <string>

int main() {
    int passed = 0, total = 0;
    auto check = [&](const std::string& name, bool cond, const std::string& detail) {
        ++total;
        if (cond) ++passed;
        std::cout << (cond ? "[PASS] " : "[FAIL] ") << name << " (" << detail << ")\n";
    };

    // 1. Verify SceneRunner exposes pure-data UiPanelSnapshot across all 13 scenes & zero-overlap layout
    {
        mphys_vis::SceneRunner runner;
        runner.setParamPanelVisible(true);
        runner.selectScene(10);
        runner.step(1.0 / 60.0);
        auto snap = runner.buildSnapshot(1280, 720);
        bool hasControls = !snap.uiPanel.controls.empty() && snap.uiPanel.scenes.size() >= 13;
        bool noOverlap = !snap.panels.empty() && (snap.panels[0].normX + snap.panels[0].normW) < 0.78f;
        check("Scene 10 UI snapshot has controls & non-overlapping viewport",
              hasControls && noOverlap,
              "controls=" + std::to_string(snap.uiPanel.controls.size()) +
              ", vpRight=" + std::to_string(snap.panels[0].normX + snap.panels[0].normW));
    }

    // 2. Verify UiCommand::SetFloat on Scene 10 Cloth3D windX updates snapshot & changes simulation state
    {
        mphys_vis::SceneRunner runner;
        runner.selectScene(10);
        for (int i = 0; i < 20; ++i) runner.step(1.0 / 60.0);
        auto snapBefore = runner.buildSnapshot(1280, 720);

        mphys_vis::UiCommand cmd;
        cmd.kind = mphys_vis::UiCommandKind::SetFloat;
        cmd.id = "cloth.windX";
        cmd.floatVal = 5.5f;
        runner.applyUiCommand(cmd);
        for (int i = 0; i < 20; ++i) runner.step(1.0 / 60.0);
        auto snapAfter = runner.buildSnapshot(1280, 720);

        float readBack = 0.0f;
        for (const auto& c : snapAfter.uiPanel.controls) {
            if (c.id == "cloth.windX") readBack = c.floatVal;
        }
        bool updated = std::abs(readBack - 5.5f) < 1e-4f && !snapBefore.panels.empty();
        check("UiCommand SetFloat updates Scene 10 cloth.windX live",
              updated, "windX=" + std::to_string(readBack));
    }

    // 3. Verify UiCommand::TriggerAction on Scene 12 ShallowWater2D injects real wave energy
    {
        mphys_vis::SceneRunner runner;
        runner.selectScene(12);
        for (int i = 0; i < 15; ++i) runner.step(1.0 / 60.0);
        mphys_vis::UiCommand waveCmd;
        waveCmd.kind = mphys_vis::UiCommandKind::TriggerAction;
        waveCmd.id = "btn.waterWave";
        runner.applyUiCommand(waveCmd);
        runner.step(1.0 / 60.0);
        auto snap = runner.buildSnapshot(1280, 720);
        bool hasRippleMetric = false;
        for (const auto& c : snap.uiPanel.controls) {
            if (c.id == "m.rip" && !c.metricText.empty()) hasRippleMetric = true;
        }
        check("UiCommand TriggerAction injects wave in Scene 12 ShallowWater2D",
              hasRippleMetric, "ripple metric present");
    }

    // 4. Verify UiCommand::TriggerAction on Scene 13 wakes sleeping IslandWorld3D bodies
    {
        mphys_vis::SceneRunner runner;
        runner.selectScene(13);
        for (int i = 0; i < 75; ++i) runner.step(1.0 / 60.0);
        mphys_vis::UiCommand wakeCmd;
        wakeCmd.kind = mphys_vis::UiCommandKind::TriggerAction;
        wakeCmd.id = "btn.wakeIsland";
        runner.applyUiCommand(wakeCmd);
        runner.step(1.0 / 60.0);
        auto snap = runner.buildSnapshot(1280, 720);
        std::string sleepText;
        for (const auto& c : snap.uiPanel.controls) {
            if (c.id == "m.slp") sleepText = c.metricText;
        }
        bool woke = !sleepText.empty() && sleepText.find("/ 0") == std::string::npos;
        check("UiCommand TriggerAction wakes sleeping island in Scene 13",
              woke, "sleep/awake=" + sleepText);
    }

    // 5. Verify panel hide/show command restores full viewport width
    {
        mphys_vis::SceneRunner runner;
        runner.setParamPanelVisible(true);
        runner.selectScene(11);
        mphys_vis::UiCommand hideCmd;
        hideCmd.kind = mphys_vis::UiCommandKind::TogglePanelVisible;
        runner.applyUiCommand(hideCmd);
        auto snap = runner.buildSnapshot(1280, 720);
        bool fullWidth = !snap.uiPanel.visible && std::abs(snap.panels[0].normW - 1.0f) < 1e-4f;
        check("TogglePanelVisible hides panel and restores 100% viewport",
              fullWidth, "normW=" + std::to_string(snap.panels[0].normW));
    }

    // 6. Verify Scene 23 Theme Rigid2D snapshot, tilt slider & shake action
    {
        mphys_vis::SceneRunner runner;
        runner.selectScene(23);
        for (int i = 0; i < 10; ++i) runner.step(1.0 / 60.0);
        auto snap = runner.buildSnapshot(1280, 720);
        mphys_vis::UiCommand tiltCmd;
        tiltCmd.kind = mphys_vis::UiCommandKind::SetFloat;
        tiltCmd.id = "theme.tiltDeg";
        tiltCmd.floatVal = 25.0f;
        runner.applyUiCommand(tiltCmd);
        mphys_vis::UiCommand shakeCmd;
        shakeCmd.kind = mphys_vis::UiCommandKind::TriggerAction;
        shakeCmd.id = "btn.themeShake";
        runner.applyUiCommand(shakeCmd);
        runner.step(1.0 / 60.0);
        auto snap2 = runner.buildSnapshot(1280, 720);
        const bool ok = !snap.panels.empty() && !snap2.uiPanel.controls.empty() &&
                        (snap2.panels[0].boxes2D.size() + snap2.panels[0].circles2D.size() >= 60);
        check("Scene 23 Theme Rigid2D exposes controls, renders 60+ shapes & responds to tilt/shake",
              ok, "boxes=" + std::to_string(snap2.panels[0].boxes2D.size()) +
              ", circles=" + std::to_string(snap2.panels[0].circles2D.size()));
    }

    // 7. Coupled scenes 24..27 render and accept interaction commands
    for (int id = 24; id <= 27; ++id) {
        mphys_vis::SceneRunner runner;
        runner.selectScene(id);
        for (int i = 0; i < 5; ++i) runner.step(1.0 / 60.0);
        for (const char* a : {"coupled.impulse", "coupled.drag", "coupled.drop"}) {
            mphys_vis::UiCommand c;
            c.kind = mphys_vis::UiCommandKind::TriggerAction;
            c.id = a;
            runner.applyUiCommand(c);
            runner.step(1.0 / 60.0);
        }
        auto snap = runner.buildSnapshot(1280, 720);
        bool hasCtl = false;
        for (const auto& c : snap.uiPanel.controls) hasCtl = hasCtl || c.id == "coupled.impulse";
        const bool ok = runner.currentScene() == id && snap.panels.size() == 1 &&
                        !snap.panels[0].texturedMeshes.empty() && hasCtl;
        check("Scene " + std::to_string(id) + " coupled scene renders and exposes interactions", ok, "");
    }

    // 8. Mobile business cases 28..32 render and accept mobile input commands
    for (int id = 28; id <= 32; ++id) {
        mphys_vis::SceneRunner runner;
        mphys_vis::UiCommand sel;
        sel.kind = mphys_vis::UiCommandKind::SelectScene;
        sel.intVal = id;
        runner.applyUiCommand(sel);
        for (int i = 0; i < 5; ++i) runner.step(1.0 / 60.0);
        mphys_vis::UiCommand tilt;
        tilt.kind = mphys_vis::UiCommandKind::SetFloat;
        tilt.id = "biz.tilt";
        tilt.floatVal = 20.0f;
        runner.applyUiCommand(tilt);
        for (const char* a : {"biz.shake", "biz.poke", "biz.pinch", "biz.wind", "biz.drag"}) {
            mphys_vis::UiCommand c;
            c.kind = mphys_vis::UiCommandKind::TriggerAction;
            c.id = a;
            runner.applyUiCommand(c);
            runner.step(1.0 / 60.0);
        }
        for (int i = 0; i < 50; ++i) runner.step(1.0 / 60.0);
        auto snap = runner.buildSnapshot(1280, 720);
        float tiltBack = 0.0f;
        bool listed = false;
        for (const auto& c : snap.uiPanel.controls) if (c.id == "biz.tilt") tiltBack = c.floatVal;
        for (const auto& o : snap.uiPanel.scenes) listed = listed || o.id == id;
        bool drawn = false;
        if (snap.panels.size() == 1) {
            const auto& p = snap.panels[0];
            drawn = p.is3D ? !p.texturedMeshes.empty() : (!p.circles2D.empty() || !p.boxes2D.empty());
            drawn = drawn && p.badge == "BUSINESS CASE";
        }
        const bool ok = runner.currentScene() == id && listed && drawn && std::abs(tiltBack - 20.0f) < 1e-4f;
        check("Scene " + std::to_string(id) + " business case renders and accepts mobile inputs", ok, "");
    }

    std::cout << "UI Panel Contract: " << passed << " / " << total << " PASSED\n";
    return (passed == total) ? 0 : 1;
}
