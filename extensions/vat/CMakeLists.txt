# Reusable extension: Mobile VAT (Vertex Animation Texture) Baker & Exporter.
# 100% zero third-party deps (no SDL3, no ImGui, Android NDK arm64-v8a compatible).
add_library(mphys_ext_vat STATIC
    src/vat_baker.cpp
    src/curve_vat.cpp
    src/cloth_vat.cpp
)
add_library(mphys::ext_vat ALIAS mphys_ext_vat)

target_include_directories(mphys_ext_vat PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mphys_ext_vat PUBLIC mphys)

if(MSVC)
    target_compile_options(mphys_ext_vat PRIVATE /O2 /W4)
else()
    target_compile_options(mphys_ext_vat PRIVATE -O2 -Wall -Wextra)
endif()

# Offline dense cloth VAT baker CLI (desktop + Android command-line).
if(MPHYS_BUILD_CLOTH_VAT_TOOL)
    add_executable(bake_cloth_vat ${CMAKE_CURRENT_SOURCE_DIR}/../../tools/bake_cloth_vat.cpp)
    target_link_libraries(bake_cloth_vat PRIVATE mphys_ext_vat mphys)
    if(NOT MSVC)
        target_compile_options(bake_cloth_vat PRIVATE -O2 -Wall -Wextra)
    endif()
endif()
