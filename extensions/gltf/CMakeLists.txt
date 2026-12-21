# Reusable extension: glTF 2.0 (.glb/.gltf) import + mesh/physics binding.
# The ONLY place that includes third_party/cgltf.h and third_party/stb_image.h (private, SYSTEM).
add_library(mphys_ext_gltf STATIC
    src/gltf_loader.cpp
    src/mesh_binding.cpp
)
add_library(mphys::ext_gltf ALIAS mphys_ext_gltf)
add_library(mphys_asset ALIAS mphys_ext_gltf)   # legacy name compatibility

target_include_directories(mphys_ext_gltf PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(mphys_ext_gltf SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/third_party
)
target_link_libraries(mphys_ext_gltf PUBLIC mphys)
if(MSVC)
    target_compile_options(mphys_ext_gltf PRIVATE /O2 /W4)
else()
    target_compile_options(mphys_ext_gltf PRIVATE -O2 -Wall -Wextra)
endif()
