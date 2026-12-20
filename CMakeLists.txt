cmake_minimum_required(VERSION 3.16)
project(mobile_physics_cpp VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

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
)

target_include_directories(mphys PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(MSVC)
    target_compile_options(mphys PRIVATE /O2 /W4)
else()
    target_compile_options(mphys PRIVATE -O2 -Wall -Wextra)
endif()

# Main all-in-one verification & benchmark runner
add_executable(physics_verify src/main.cpp)
target_link_libraries(physics_verify PRIVATE mphys)
if(NOT MSVC)
    target_compile_options(physics_verify PRIVATE -O2 -Wall -Wextra)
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

add_mphys_test(test_integrators tests/test_integrators.cpp)
add_mphys_test(test_collision   tests/test_collision.cpp)
add_mphys_test(test_solvers     tests/test_solvers.cpp)
add_mphys_test(test_cloth       tests/test_cloth.cpp)
add_mphys_test(test_neon        tests/test_neon.cpp)
add_mphys_test(test_3d          tests/test_3d.cpp)
