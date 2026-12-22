# physics_gym: headless Sim-in-the-Loop JSON evaluation CLI (zero SDL3/ImGui, builds on Android NDK too).
add_executable(physics_gym main.cpp)
target_link_libraries(physics_gym PRIVATE mphys_ext_gym mphys)
if(MSVC)
    target_compile_options(physics_gym PRIVATE /O2 /W4)
else()
    target_compile_options(physics_gym PRIVATE -O2 -Wall -Wextra)
endif()
