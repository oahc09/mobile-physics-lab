# Reusable extension: Pure C ABI + thin JNI bridge for Android Wallpaper / Theme integration.
# Zero third-party deps (only standard JNI headers when JNI target is enabled).

add_library(mphys_android_bridge_c STATIC
    src/mphys_c_abi.cpp
)
add_library(mphys::android_bridge_c ALIAS mphys_android_bridge_c)

target_include_directories(mphys_android_bridge_c PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mphys_android_bridge_c PUBLIC mphys)

if(MSVC)
    target_compile_options(mphys_android_bridge_c PRIVATE /O2 /W4)
else()
    target_compile_options(mphys_android_bridge_c PRIVATE -O2 -Wall -Wextra)
endif()

# Shared library libmphys_android_bridge.so with JNI bindings:
# - Built automatically on Android NDK
# - Also built on desktop Linux/macOS when JDK jni.h headers are available (for host JVM verification)
option(MPHYS_BUILD_ANDROID_BRIDGE_JNI "Build JNI shared library libmphys_android_bridge.so when JNI headers are available" ON)

if(ANDROID)
    add_library(mphys_android_bridge SHARED
        src/mphys_c_abi.cpp
        src/jni_bridge.cpp
    )
    target_include_directories(mphys_android_bridge PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(mphys_android_bridge PRIVATE mphys log)
    target_compile_definitions(mphys_android_bridge PRIVATE MPHYS_ANDROID_BRIDGE_EXPORTS)
    target_compile_options(mphys_android_bridge PRIVATE -O2 -Wall -Wextra)
elseif(MPHYS_BUILD_ANDROID_BRIDGE_JNI)
    find_package(JNI COMPONENTS JVM QUIET)
    set(_mphys_jni_inc "")
    if(JNI_INCLUDE_DIRS)
        set(_mphys_jni_inc ${JNI_INCLUDE_DIRS})
    else()
        find_path(_mphys_jni_h jni.h
            HINTS
                "$ENV{JAVA_HOME}/include"
                /usr/lib/jvm/default-java/include
                /usr/lib/jvm/java-21-openjdk-amd64/include
                /usr/lib/jvm/java-17-openjdk-amd64/include
        )
        if(_mphys_jni_h)
            set(_mphys_jni_inc "${_mphys_jni_h}")
            if(EXISTS "${_mphys_jni_h}/linux")
                list(APPEND _mphys_jni_inc "${_mphys_jni_h}/linux")
            elseif(EXISTS "${_mphys_jni_h}/darwin")
                list(APPEND _mphys_jni_inc "${_mphys_jni_h}/darwin")
            elseif(EXISTS "${_mphys_jni_h}/win32")
                list(APPEND _mphys_jni_inc "${_mphys_jni_h}/win32")
            endif()
        endif()
    endif()

    if(_mphys_jni_inc)
        add_library(mphys_android_bridge SHARED
            src/mphys_c_abi.cpp
            src/jni_bridge.cpp
        )
        target_include_directories(mphys_android_bridge PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )
        target_include_directories(mphys_android_bridge PRIVATE ${_mphys_jni_inc})
        target_link_libraries(mphys_android_bridge PRIVATE mphys)
        target_compile_definitions(mphys_android_bridge PRIVATE MPHYS_ANDROID_BRIDGE_EXPORTS)
        if(MSVC)
            target_compile_options(mphys_android_bridge PRIVATE /O2 /W4)
        else()
            target_compile_options(mphys_android_bridge PRIVATE -O2 -Wall -Wextra)
        endif()
    endif()
endif()
