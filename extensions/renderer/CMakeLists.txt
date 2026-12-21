# Reusable extension: backend-agnostic render contract (INTERFACE) + SDL3/Dear ImGui backend.
# Contract:  ZERO dependency on mphys, cgltf, SDL3 or ImGui.
# SDL3 back: the ONLY target in the project including <SDL3/SDL.h> and <imgui.h>.

add_library(mphys_ext_renderer_contract INTERFACE)
add_library(mphys::ext_renderer_contract ALIAS mphys_ext_renderer_contract)
target_include_directories(mphys_ext_renderer_contract INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(NOT MPHYS_BUILD_EXT_RENDERER)
    return()
endif()

find_package(SDL3 CONFIG QUIET)
if(NOT SDL3_FOUND)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(SDL3_PKG QUIET IMPORTED_TARGET sdl3)
    endif()
endif()

if(NOT (SDL3_FOUND OR TARGET PkgConfig::SDL3_PKG))
    message(STATUS "SDL3 not found: renderer SDL3 backend and samples are skipped")
    return()
endif()

if(SDL3_FOUND)
    set(MPHYS_SDL3_TARGET SDL3::SDL3)
else()
    set(MPHYS_SDL3_TARGET PkgConfig::SDL3_PKG)
endif()

# Dear ImGui v1.91.9b + official SDL3 / SDLRenderer3 backends (private to this extension, -w)
add_library(imgui_sdl3 STATIC
    ${CMAKE_SOURCE_DIR}/third_party/imgui/imgui.cpp
    ${CMAKE_SOURCE_DIR}/third_party/imgui/imgui_draw.cpp
    ${CMAKE_SOURCE_DIR}/third_party/imgui/imgui_tables.cpp
    ${CMAKE_SOURCE_DIR}/third_party/imgui/imgui_widgets.cpp
    ${CMAKE_SOURCE_DIR}/third_party/imgui/backends/imgui_impl_sdl3.cpp
    ${CMAKE_SOURCE_DIR}/third_party/imgui/backends/imgui_impl_sdlrenderer3.cpp
)
target_include_directories(imgui_sdl3 SYSTEM PUBLIC
    ${CMAKE_SOURCE_DIR}/third_party/imgui
    ${CMAKE_SOURCE_DIR}/third_party/imgui/backends
)
target_link_libraries(imgui_sdl3 PUBLIC ${MPHYS_SDL3_TARGET})
if(NOT MSVC)
    target_compile_options(imgui_sdl3 PRIVATE -O2 -w)
endif()

add_library(mphys_ext_renderer_sdl3 STATIC src/sdl3_backend.cpp)
add_library(mphys::ext_renderer_sdl3 ALIAS mphys_ext_renderer_sdl3)
target_include_directories(mphys_ext_renderer_sdl3 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mphys_ext_renderer_sdl3
    PUBLIC  mphys_ext_renderer_contract
    PRIVATE imgui_sdl3
)
if(NOT MSVC)
    target_compile_options(mphys_ext_renderer_sdl3 PRIVATE -O2 -Wall -Wextra)
endif()
message(STATUS "SDL3 found: building renderer extension 'mphys_ext_renderer_sdl3'")
