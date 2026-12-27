# Reusable extension: Sim-in-the-Loop Physics Gym (headless JSON evaluation).
# 100% zero third-party deps (no SDL3, no ImGui, Android NDK arm64-v8a compatible).
add_library(mphys_ext_gym STATIC
    src/json_lite.cpp
    src/physics_gym.cpp
    src/gym_cloth_scarf.cpp
    src/soft_raster.cpp
    src/gym_ui_spring.cpp
    src/gym_v2_scene.cpp
    src/gym_v2_sim.cpp
    src/gym_v2_ops.cpp
    src/gym_v2_cli.cpp
)
add_library(mphys::ext_gym ALIAS mphys_ext_gym)

target_include_directories(mphys_ext_gym PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mphys_ext_gym PUBLIC mphys)

if(MSVC)
    target_compile_options(mphys_ext_gym PRIVATE /O2 /W4)
else()
    target_compile_options(mphys_ext_gym PRIVATE -O2 -Wall -Wextra)
endif()
