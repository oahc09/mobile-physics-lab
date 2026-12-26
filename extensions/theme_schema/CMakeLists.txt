# Reusable extension: declarative JSON theme schema (C2).
# Parses with the repository's zero-dependency json_lite parser (extensions/gym),
# validates strictly, and instantiates ThemeRigid2DWorld + UiSpring.
# Zero third-party deps, Android NDK arm64-v8a compatible.
add_library(mphys_ext_theme_schema STATIC
    src/theme_schema.cpp
)
add_library(mphys::ext_theme_schema ALIAS mphys_ext_theme_schema)

target_include_directories(mphys_ext_theme_schema PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(TARGET mphys_ext_gym)
    # Reuse json_lite compiled into the gym extension (avoids duplicate symbols).
    target_link_libraries(mphys_ext_theme_schema PUBLIC mphys_ext_gym)
else()
    target_sources(mphys_ext_theme_schema PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../gym/src/json_lite.cpp)
    target_include_directories(mphys_ext_theme_schema PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../gym/include
    )
    target_link_libraries(mphys_ext_theme_schema PUBLIC mphys)
endif()

if(MSVC)
    target_compile_options(mphys_ext_theme_schema PRIVATE /O2 /W4)
else()
    target_compile_options(mphys_ext_theme_schema PRIVATE -O2 -Wall -Wextra)
endif()
