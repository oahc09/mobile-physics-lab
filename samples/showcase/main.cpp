#include "mphys_samples/scene_runner.hpp"
#include "sdl3_backend.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    int captureScene = 0;
    int captureFrames = 120;
    std::string captureOut;
    std::string externalGltf;
    bool debugOverlay = false;
    bool showPanel = true;
    bool panelArgExplicit = false;
    int width = 1280;
    int height = 720;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--capture" && i + 1 < argc) {
            captureScene = std::atoi(argv[++i]);
        } else if (arg == "--frames" && i + 1 < argc) {
            captureFrames = std::atoi(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            captureOut = argv[++i];
        } else if (arg == "--gltf" && i + 1 < argc) {
            externalGltf = argv[++i];
        } else if (arg == "--debug") {
            debugOverlay = true;
        } else if (arg == "--panel") {
            showPanel = true; panelArgExplicit = true;
        } else if (arg == "--no-panel") {
            showPanel = false; panelArgExplicit = true;
        } else if (arg == "--width" && i + 1 < argc) {
            width = std::atoi(argv[++i]);
        } else if (arg == "--height" && i + 1 < argc) {
            height = std::atoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: physics_vis [--capture <1..21|23..32> --frames <N> --out <file.bmp>] [--gltf <model.glb>] [--debug] [--panel|--no-panel]\n";
            return 0;
        }
    }

    mphys_vis::SceneRunner runner;
    mphys_vis::SDL3Backend backend;
    runner.setDebugOverlay(debugOverlay);
    const bool isHeadlessCapture = ((captureScene >= 1 && captureScene <= 21) || (captureScene >= 23 && captureScene <= 32)) || (!externalGltf.empty() && !captureOut.empty());
    runner.setParamPanelVisible(panelArgExplicit ? showPanel : !isHeadlessCapture);

    // Headless offscreen capture mode (zero display server required)
    if (((captureScene >= 1 && captureScene <= 21) || (captureScene >= 23 && captureScene <= 32)) || (!externalGltf.empty() && !captureOut.empty())) {
        if (captureOut.empty()) captureOut = "scene" + std::to_string(captureScene) + ".bmp";
        if (!backend.initOffscreen(width, height)) return 1;

        if (!externalGltf.empty()) {
            if (!runner.loadExternalGltf(externalGltf)) {
                std::cerr << "Failed to load glTF model: " << externalGltf << "\n";
                return 1;
            }
        } else {
            runner.selectScene(captureScene);
        }

        for (int f = 0; f < captureFrames; ++f) {
            runner.step(1.0 / 60.0);
        }
        auto snap = runner.buildSnapshot(width, height);
        backend.render(snap);
        if (!backend.saveBMP(captureOut)) {
            std::cerr << "Failed to save BMP to " << captureOut << "\n";
            return 1;
        }
        std::cout << "Captured scene " << runner.currentScene() << " at frame " << captureFrames
                  << " -> " << captureOut << " (" << width << "x" << height << ")\n";
        return 0;
    }

    // Interactive SDL3 window mode
    if (!backend.initWindow("Mobile Physics Lab - SDL3 Visual Verification", width, height)) {
        return 1;
    }

    if (!externalGltf.empty()) {
        if (!runner.loadExternalGltf(externalGltf)) {
            std::cerr << "Warning: failed to load glTF: " << externalGltf << ", falling back to Scene 10\n";
            runner.selectScene(10);
        }
    }

    bool running = true;
    while (running) {
        auto t0 = std::chrono::steady_clock::now();
        for (auto act : backend.pollEvents()) {
            switch (act) {
                case mphys_vis::InputAction::Quit:               running = false; break;
                case mphys_vis::InputAction::SelectScene1:       runner.selectScene(1); break;
                case mphys_vis::InputAction::SelectScene2:       runner.selectScene(2); break;
                case mphys_vis::InputAction::SelectScene3:       runner.selectScene(3); break;
                case mphys_vis::InputAction::SelectScene4:       runner.selectScene(4); break;
                case mphys_vis::InputAction::SelectScene5:       runner.selectScene(5); break;
                case mphys_vis::InputAction::SelectScene6:       runner.selectScene(6); break;
                case mphys_vis::InputAction::SelectScene7:       runner.selectScene(7); break;
                case mphys_vis::InputAction::SelectScene8:       runner.selectScene(8); break;
                case mphys_vis::InputAction::SelectScene9:       runner.selectScene(9); break;
                case mphys_vis::InputAction::SelectScene10:      runner.selectScene(10); break;
                case mphys_vis::InputAction::SelectScene11:      runner.selectScene(11); break;
                case mphys_vis::InputAction::SelectScene12:      runner.selectScene(12); break;
                case mphys_vis::InputAction::SelectScene13:      runner.selectScene(13); break;
                case mphys_vis::InputAction::ToggleDebugOverlay: runner.toggleDebugOverlay(); break;
                case mphys_vis::InputAction::ToggleParamPanel:   runner.toggleParamPanel(); break;
                case mphys_vis::InputAction::TogglePause:        runner.togglePause(); break;
                case mphys_vis::InputAction::SingleStep:         runner.step(1.0 / 60.0); break;
                case mphys_vis::InputAction::ResetScene:         runner.reset(); break;
                case mphys_vis::InputAction::CamYawLeft:         runner.adjustCamera(-0.12f, 0.0f); break;
                case mphys_vis::InputAction::CamYawRight:        runner.adjustCamera( 0.12f, 0.0f); break;
                case mphys_vis::InputAction::CamPitchUp:         runner.adjustCamera( 0.0f,  0.08f); break;
                case mphys_vis::InputAction::CamPitchDown:       runner.adjustCamera( 0.0f, -0.08f); break;
                default: break;
            }
        }
        for (const auto& cmd : backend.consumeUiCommands()) {
            runner.applyUiCommand(cmd);
        }
        if (!runner.isPaused()) {
            runner.step(1.0 / 60.0);
        }
        backend.render(runner.buildSnapshot(width, height));

        auto elapsed = std::chrono::steady_clock::now() - t0;
        auto target = std::chrono::milliseconds(16);
        if (elapsed < target) std::this_thread::sleep_for(target - elapsed);
    }

    backend.shutdown();
    return 0;
}
