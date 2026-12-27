# physics_gym: headless Sim-in-the-Loop JSON evaluation CLI (zero SDL3/ImGui, builds on Android NDK too).
add_executable(physics_gym main.cpp ../../extensions/gym/src/gym_agent.cpp)
target_link_libraries(physics_gym PRIVATE mphys_ext_gym mphys)
if(TARGET mphys_ext_theme_schema)
    # Agent subcommands (inspect/run/guard) load declarative theme_schema JSON configs.
    target_link_libraries(physics_gym PRIVATE mphys_ext_theme_schema)
    target_compile_definitions(physics_gym PRIVATE MPHYS_HAVE_THEME_SCHEMA=1 MPHYS_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
endif()
if(MSVC)
    target_compile_options(physics_gym PRIVATE /O2 /W4)
else()
    target_compile_options(physics_gym PRIVATE -O2 -Wall -Wextra)
endif()
