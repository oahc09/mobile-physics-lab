#pragma once

#include "mphys_ext/renderer/render_backend.hpp"
#include <string>

struct SDL_Window;
struct SDL_Renderer;
struct SDL_Surface;

namespace mphys_vis {

// SDL3 Rendering Backend: the ONLY module in the entire project that includes <SDL3/SDL.h>.
// Depends ONLY on render_snapshot.hpp and render_backend.hpp (ZERO mphys physics headers).
class SDL3Backend final : public IRenderBackend {
public:
    SDL3Backend() = default;
    ~SDL3Backend() override { shutdown(); }

    bool initWindow(const std::string& title, int width, int height) override;
    bool initOffscreen(int width, int height) override;
    void shutdown() override;

    std::vector<InputAction> pollEvents() override;
    std::vector<UiCommand> consumeUiCommands() override;
    void render(const FrameSnapshot& snapshot) override;
    bool saveBMP(const std::string& path) override;

private:
    SDL_Window*   window_   = nullptr;
    SDL_Renderer* renderer_ = nullptr;
    SDL_Surface*  surface_  = nullptr;
    int width_ = 1280;
    int height_ = 720;
    bool offscreen_ = false;
    bool imguiReady_ = false;
    std::vector<UiCommand> pendingCommands_;
};

} // namespace mphys_vis
