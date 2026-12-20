cmake_minimum_required(VERSION 3.16)
project(mobile_physics_cpp VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

# Optional SDL3 visual verification layer (automatically OFF on Android NDK)
if(ANDROID)
    option(MPHYS_BUILD_VIS "Build SDL3 visual verification app" OFF)
else()
    option(MPHYS_BUILD_VIS "Build SDL3 visual verification app" ON)
endif()

# ============================================================================
# Layer 1: Pure Physics Algorithm Core (100% zero third-party dependencies)
# ============================================================================
add_library(mphys STATIC
    src/integrators.cpp
    src/collision.cpp
    src/rigid_body.cpp
    src/solvers.cpp
    src/cloth.cpp
    src/simd_neon.cpp
    src/collision3d.cpp
    src/rigid3d.cpp
    src/cloth3d.cpp
    src/broadphase.cpp
    src/scheduling.cpp
    src/softbody.cpp
    src/cosserat.cpp
    src/fluid.cpp
    src/mpm.cpp
    src/shallow_water.cpp
)

target_include_directories(mphys PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mphys PUBLIC Threads::Threads)

if(MSVC)
    target_compile_options(mphys PRIVATE /O2 /W4)
else()
    target_compile_options(mphys PRIVATE -O2 -Wall -Wextra)
endif()

# Main headless verification & benchmark runner
add_executable(physics_verify src/main.cpp)
target_link_libraries(physics_verify PRIVATE mphys)
if(NOT MSVC)
    target_compile_options(physics_verify PRIVATE -O2 -Wall -Wextra)
endif()

# ============================================================================
# Layer 2: glTF/GLB Asset & Physics-Mesh Binding Layer (ONLY layer using cgltf/stb_image)
# ============================================================================
add_library(mphys_asset STATIC
    asset/src/gltf_loader.cpp
    asset/src/mesh_binding.cpp
)
target_include_directories(mphys_asset PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/asset/include
)
target_include_directories(mphys_asset SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(mphys_asset PUBLIC mphys)
if(MSVC)
    target_compile_options(mphys_asset PRIVATE /O2 /W4)
else()
    target_compile_options(mphys_asset PRIVATE -O2 -Wall -Wextra)
endif()

# CTest unit & theory verification suites
enable_testing()

function(add_mphys_test target_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name} PRIVATE mphys)
    if(NOT MSVC)
        target_compile_options(${target_name} PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME ${target_name} COMMAND ${target_name})
endfunction()

add_mphys_test(test_integrators      tests/test_integrators.cpp)
add_mphys_test(test_collision        tests/test_collision.cpp)
add_mphys_test(test_solvers          tests/test_solvers.cpp)
add_mphys_test(test_cloth            tests/test_cloth.cpp)
add_mphys_test(test_neon             tests/test_neon.cpp)
add_mphys_test(test_3d               tests/test_3d.cpp)
add_mphys_test(test_broadphase_sched  tests/test_broadphase_sched.cpp)
add_mphys_test(test_softbody_cosserat tests/test_softbody_cosserat.cpp)
add_mphys_test(test_fluids_mpm        tests/test_fluids_mpm.cpp)

add_executable(test_gltf_asset tests/test_gltf_asset.cpp)
target_link_libraries(test_gltf_asset PRIVATE mphys_asset mphys)
target_compile_definitions(test_gltf_asset PRIVATE MPHYS_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets/models")
if(NOT MSVC)
    target_compile_options(test_gltf_asset PRIVATE -O2 -Wall -Wextra)
endif()
add_test(NAME test_gltf_asset COMMAND test_gltf_asset)

# ============================================================================
# Layer 2 & 3: Decoupled Scene Adapter + Optional SDL3 Rendering Backend
# ============================================================================
if(MPHYS_BUILD_VIS)
    find_package(SDL3 CONFIG QUIET)
    if(NOT SDL3_FOUND)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(SDL3_PKG QUIET IMPORTED_TARGET sdl3)
        endif()
    endif()

    if(SDL3_FOUND OR TARGET PkgConfig::SDL3_PKG)
        # Layer 2: Scene Adapter (depends on mphys + render_snapshot; NO SDL3!)
        add_library(mphys_vis_scene STATIC vis/src/scene_runner.cpp)
        target_include_directories(mphys_vis_scene PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vis/include)
        target_link_libraries(mphys_vis_scene PUBLIC mphys mphys_asset)
        target_compile_definitions(mphys_vis_scene PRIVATE MPHYS_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets/models")
        if(NOT MSVC)
            target_compile_options(mphys_vis_scene PRIVATE -O2 -Wall -Wextra)
        endif()

        # Dear ImGui v1.91.9b + SDL3 / SDLRenderer3 backend (ONLY for mphys_vis_sdl3; isolated with -w)
        add_library(imgui_sdl3 STATIC
            third_party/imgui/imgui.cpp
            third_party/imgui/imgui_draw.cpp
            third_party/imgui/imgui_tables.cpp
            third_party/imgui/imgui_widgets.cpp
            third_party/imgui/backends/imgui_impl_sdl3.cpp
            third_party/imgui/backends/imgui_impl_sdlrenderer3.cpp
        )
        target_include_directories(imgui_sdl3 SYSTEM PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui/backends
        )
        if(SDL3_FOUND)
            target_link_libraries(imgui_sdl3 PUBLIC SDL3::SDL3)
        else()
            target_link_libraries(imgui_sdl3 PUBLIC PkgConfig::SDL3_PKG)
        endif()
        if(NOT MSVC)
            target_compile_options(imgui_sdl3 PRIVATE -O2 -w)
        endif()

        # Layer 4: SDL3 + ImGui Backend (ONLY target including <SDL3/SDL.h> & <imgui.h>; ZERO mphys/cgltf!)
        add_library(mphys_vis_sdl3 STATIC vis/src/sdl3_backend.cpp)
        target_include_directories(mphys_vis_sdl3 PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/vis/include
            ${CMAKE_CURRENT_SOURCE_DIR}/vis/src
        )
        target_link_libraries(mphys_vis_sdl3 PRIVATE imgui_sdl3)
        if(NOT MSVC)
            target_compile_options(mphys_vis_sdl3 PRIVATE -O2 -Wall -Wextra)
        endif()

        # Pure-data UI parameter contract test (links ONLY mphys_vis_scene; ZERO SDL3/ImGui window!)
        add_executable(test_ui_panel tests/test_ui_panel.cpp)
        target_link_libraries(test_ui_panel PRIVATE mphys_vis_scene)
        if(NOT MSVC)
            target_compile_options(test_ui_panel PRIVATE -O2 -Wall -Wextra)
        endif()
        add_test(NAME test_ui_panel COMMAND test_ui_panel)

        # Executable wiring SceneRunner + SDL3Backend
        add_executable(physics_vis vis/src/main_vis.cpp)
        target_link_libraries(physics_vis PRIVATE mphys_vis_scene mphys_vis_sdl3)
        if(NOT MSVC)
            target_compile_options(physics_vis PRIVATE -O2 -Wall -Wextra)
        endif()
        message(STATUS "SDL3 found: building decoupled visual verification app 'physics_vis'")
    else()
        message(STATUS "SDL3 not found: skipping 'physics_vis' (core 'mphys' and tests still build)")
    endif()
endif()
