cmake_minimum_required(VERSION 3.16)
project(mobile_physics_cpp VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

# ============================================================================
# Build options
#   MPHYS_BUILD_TESTS         unit / regression tests (default ON)
#   MPHYS_BUILD_EXT_GLTF      reusable glTF/GLB extension (default ON, also on Android)
#   MPHYS_BUILD_EXT_RENDERER  renderer contract + SDL3/ImGui backend (desktop ON, Android OFF)
#   MPHYS_BUILD_SAMPLES       scene demos + physics_vis showcase (desktop ON, Android OFF)
#   Legacy: -DMPHYS_BUILD_VIS=OFF/ON still maps onto the renderer + samples switches.
# ============================================================================
if(ANDROID)
    set(MPHYS_DESKTOP_DEFAULT OFF)
else()
    set(MPHYS_DESKTOP_DEFAULT ON)
endif()

option(MPHYS_BUILD_TESTS    "Build automated tests" ON)
option(MPHYS_BUILD_GYM      "Build Sim-in-the-Loop Physics Gym extension + headless JSON CLI" ON)
option(MPHYS_BUILD_EXT_GLTF "Build reusable glTF/GLB extension mphys_ext_gltf" ON)
option(MPHYS_BUILD_EXT_VAT  "Build mobile VAT baker/exporter extension mphys_ext_vat" ON)
option(MPHYS_BUILD_EXT_ANDROID_BRIDGE "Build pure C ABI + JNI Android bridge extension" ON)
option(MPHYS_BUILD_CLOTH_VAT_TOOL "Build offline dense cloth VAT baker CLI" ON)
option(MPHYS_BUILD_EXT_THEME_SCHEMA "Build declarative JSON theme schema extension" ON)
if(DEFINED MPHYS_BUILD_VIS)
    option(MPHYS_BUILD_EXT_RENDERER "Build renderer extension (SDL3 + Dear ImGui)" ${MPHYS_BUILD_VIS})
    option(MPHYS_BUILD_SAMPLES      "Build sample scenes and physics_vis showcase" ${MPHYS_BUILD_VIS})
else()
    option(MPHYS_BUILD_EXT_RENDERER "Build renderer extension (SDL3 + Dear ImGui)" ${MPHYS_DESKTOP_DEFAULT})
    option(MPHYS_BUILD_SAMPLES      "Build sample scenes and physics_vis showcase" ${MPHYS_DESKTOP_DEFAULT})
endif()

# Keep every executable / test binary directly in the build root (./build/physics_vis, ./build/physics_verify, ...)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# ============================================================================
# 1. Pure physics algorithm core: libmphys.a (100% zero third-party dependencies)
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
    src/cloth_untangle.cpp
    src/cloth3d_ext.cpp
    src/cloth3d_p1.cpp
    src/banded_xpbd.cpp
    src/fiber_drag.cpp
    src/pbmpm2d.cpp
    src/det_simd.cpp
    src/det_field.cpp
    src/batch_sdf.cpp
    src/bvh4.cpp
    src/heightfield_ccd.cpp
    src/water_caustics.cpp
    src/water_balloon.cpp
    src/tessendorf_sea.cpp
    src/thin_shell_mesh.cpp
    src/dual_res_gas.cpp
    src/bingham_contact.cpp
    src/broadphase.cpp
    src/scheduling.cpp
    src/guided_scheduler.cpp
    src/boundary_fallback_simd.cpp
    src/softbody.cpp
    src/softbody_plasticity.cpp
    src/cosserat.cpp
    src/fluid.cpp
    src/mpm.cpp
    src/shallow_water.cpp
    src/snapshot.cpp
    src/isosurface.cpp
    src/flip3d.cpp
    src/droplet_sph.cpp
    src/waterfall.cpp
    src/aerodynamics.cpp
    src/falling_leaf.cpp
    src/film_parallel.cpp
    src/grass_field.cpp
    src/vehicle_suspension.cpp
    src/fracture.cpp
    src/bond_fracture.cpp
    src/timestep_budget.cpp
    src/spring_chain.cpp
    src/sdf_scene.cpp
    src/ocean_gerstner.cpp
    src/theme_rigid2d.cpp
    src/ui_spring.cpp
    src/physics_events.cpp
    src/metaball2d.cpp
    src/theme_3d.cpp
    src/coupled_scenes.cpp
    src/business_cases.cpp
    src/mobile_perf.cpp
)
add_library(mphys::mphys ALIAS mphys)
set_target_properties(mphys PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(mphys PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mphys PUBLIC Threads::Threads)

if(MSVC)
    target_compile_options(mphys PRIVATE /O2 /W4)
else()
    target_compile_options(mphys PRIVATE -O2 -Wall -Wextra)
endif()

# Keep AoS and SoA arithmetic identical in the mobile performance paths.
if(NOT MSVC)
    set_source_files_properties(src/mobile_perf.cpp src/falling_leaf.cpp src/banded_xpbd.cpp src/fiber_drag.cpp src/pbmpm2d.cpp src/det_simd.cpp src/det_field.cpp src/batch_sdf.cpp src/heightfield_ccd.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(src/mobile_perf.cpp src/falling_leaf.cpp src/banded_xpbd.cpp src/fiber_drag.cpp src/pbmpm2d.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties(src/boundary_fallback_simd.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(src/bvh4.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(src/dual_res_gas.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# Headless theory verification & benchmark runner
add_executable(physics_verify src/main.cpp)
target_link_libraries(physics_verify PRIVATE mphys)
if(NOT MSVC)
    target_compile_options(physics_verify PRIVATE -O2 -Wall -Wextra)
endif()

# Mobile performance A/B benchmark (zero deps; PC Linux and Android NDK)
add_executable(physics_mobile_bench tools/physics_mobile_bench.cpp)
target_link_libraries(physics_mobile_bench PRIVATE mphys)
if(NOT MSVC)
    target_compile_options(physics_mobile_bench PRIVATE -O2 -Wall -Wextra)
endif()

# S7: Fixed-scene simulation kernel benchmark & determinism gate (zero deps; PC and Android NDK)
add_executable(kernel_bench tools/kernel_bench.cpp)
target_link_libraries(kernel_bench PRIVATE mphys)
if(NOT MSVC)
    target_compile_options(kernel_bench PRIVATE -O2 -Wall -Wextra)
endif()

# ============================================================================
# 2. Reusable extensions
# ============================================================================
if(MPHYS_BUILD_EXT_GLTF)
    add_subdirectory(extensions/gltf)
endif()

if(MPHYS_BUILD_EXT_VAT)
    add_subdirectory(extensions/vat)
endif()

if(MPHYS_BUILD_GYM)
    add_subdirectory(extensions/gym)
endif()

if(MPHYS_BUILD_EXT_ANDROID_BRIDGE)
    add_subdirectory(extensions/android_bridge)
endif()

if(MPHYS_BUILD_EXT_THEME_SCHEMA)
    add_subdirectory(extensions/theme_schema)
endif()

if(MPHYS_BUILD_EXT_RENDERER OR MPHYS_BUILD_SAMPLES)
    add_subdirectory(extensions/renderer)
endif()

# ============================================================================
# 3. Samples: scene demos + physics_vis showcase
# ============================================================================
if(MPHYS_BUILD_SAMPLES AND TARGET mphys_ext_renderer_sdl3 AND TARGET mphys_ext_gltf)
    add_subdirectory(samples)
elseif(MPHYS_BUILD_SAMPLES)
    message(STATUS "samples require MPHYS_BUILD_EXT_RENDERER (+SDL3) and MPHYS_BUILD_EXT_GLTF: skipping 'physics_vis'")
endif()

# ============================================================================
# 3b. Physics Gym CLI (headless, zero SDL3/ImGui; also built for Android NDK)
# ============================================================================
if(MPHYS_BUILD_GYM AND TARGET mphys_ext_gym)
    add_subdirectory(samples/physics_gym)
endif()

# ============================================================================
# 4. Automated tests
# ============================================================================
if(MPHYS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
