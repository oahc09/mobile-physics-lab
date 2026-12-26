# Android Live Wallpaper Demo (`samples/android_wallpaper`)

Minimal Android `WallpaperService` demo rendering the A2 `theme_rigid2d` scene (Canvas 2D) with A3 `ui_spring` accent through `extensions/android_bridge` (`libmphys_android_bridge.so`).

## Lifecycle & Power Behavior
- **Visibility pause**: `onVisibilityChanged(false)` cancels `Choreographer` frame callbacks, unregisters the accelerometer listener, and stops calling `nativeStepTheme`.
- **0 Hz sleep**: when `nativeAllAsleep` and `nativeSpringAllSettled` are both true, `doFrame` does not post the next `Choreographer` callback.
- **Wake triggers**: touch drag/fling (`onTouchEvent`), accelerometer tilt/shake (`onSensorChanged`), or surface resize (`onSurfaceChanged`) wake the world and resume the frame loop.
- **Step counter verification**: `Log.i("MphysWallpaper", ...)` prints `stepCount` on visibility changes, sleep entry (`allAsleep=true`), and wake/resume events, and renders `steps=<N>` on the HUD.

## Build Native `.so` Directly with NDK (arm64-v8a)
```bash
# run from the repository root
cmake -S . -B build-android-bridge \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
  -DCMAKE_BUILD_TYPE=Release \
  -DMPHYS_BUILD_TESTS=OFF -DMPHYS_BUILD_GYM=OFF \
  -DMPHYS_BUILD_EXT_GLTF=OFF -DMPHYS_BUILD_EXT_VAT=OFF \
  -DMPHYS_BUILD_EXT_RENDERER=OFF -DMPHYS_BUILD_SAMPLES=OFF \
  -DMPHYS_BUILD_EXT_ANDROID_BRIDGE=ON
cmake --build build-android-bridge --target mphys_android_bridge -j
```

## Build APK (Requires Android Studio / Gradle + SDK Build-Tools)
Open `samples/android_wallpaper` in Android Studio or run:
```bash
gradle assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb logcat -s MphysWallpaper
```
