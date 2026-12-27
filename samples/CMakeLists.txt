# Samples: algorithm / business demo scenes + the physics_vis showcase entry.
# mphys_sample_scenes links ONLY mphys + mphys_ext_gltf + renderer contract (NO SDL3, NO ImGui).
add_library(mphys_sample_scenes STATIC scenes/src/scene_runner.cpp scenes/src/coupled_scene_view.cpp scenes/src/business_case_view.cpp)
add_library(mphys::sample_scenes ALIAS mphys_sample_scenes)
target_include_directories(mphys_sample_scenes PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/scenes/include
)
target_link_libraries(mphys_sample_scenes PUBLIC
    mphys
    mphys_ext_gltf
    mphys_ext_renderer_contract
)
target_compile_definitions(mphys_sample_scenes PRIVATE MPHYS_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets/models")
if(NOT MSVC)
    target_compile_options(mphys_sample_scenes PRIVATE -O2 -Wall -Wextra)
endif()

# Showcase executable: wires sample scenes + SDL3/ImGui renderer backend
add_executable(physics_vis showcase/main.cpp)
target_link_libraries(physics_vis PRIVATE mphys_sample_scenes mphys_ext_renderer_sdl3)
if(NOT MSVC)
    target_compile_options(physics_vis PRIVATE -O2 -Wall -Wextra)
endif()
