#include <jni.h>
#include "mphys_ext/android_bridge/mphys_c_abi.h"

#include <cstdint>
#include <new>

namespace {

inline MphysThemeWorld* asTheme(jlong handle) {
    return reinterpret_cast<MphysThemeWorld*>(static_cast<intptr_t>(handle));
}

inline MphysSpringSet* asSpringSet(jlong handle) {
    return reinterpret_cast<MphysSpringSet*>(static_cast<intptr_t>(handle));
}

// Packed transform stride in floats:
// [0] id, [1] shape, [2] x, [3] y, [4] angle, [5] hx, [6] hy, [7] radius, [8] tag, [9] sleeping
constexpr int kTransformStride = 10;
constexpr int kStackBatchSize = 64;

} // namespace

extern "C" {

// ============================================================================
// ThemeRigid2D JNI bindings (com.mphys.wallpaper.PhysicsBridge)
// ============================================================================

JNIEXPORT jlong JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeCreateTheme(
    JNIEnv*, jclass, jdouble width, jdouble height) {
    MphysThemeConfig cfg;
    mphys_theme_config_default(&cfg);
    if (width > 0.0) cfg.width = width;
    if (height > 0.0) cfg.height = height;
    MphysThemeWorld* w = mphys_theme_create(&cfg);
    return static_cast<jlong>(reinterpret_cast<intptr_t>(w));
}

JNIEXPORT void JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeDestroyTheme(
    JNIEnv*, jclass, jlong handle) {
    mphys_theme_destroy(asTheme(handle));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeReserveTheme(
    JNIEnv*, jclass, jlong handle, jint maxBodies, jint maxAvoidance) {
    return static_cast<jint>(mphys_theme_reserve(asTheme(handle), maxBodies, maxAvoidance));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeAddBody(
    JNIEnv*, jclass, jlong handle, jint shape,
    jdouble x, jdouble y, jdouble angle,
    jdouble width, jdouble height, jdouble radius,
    jdouble density, jint tag) {
    MphysThemeBodyDesc desc;
    mphys_theme_body_desc_default(&desc);
    desc.shape = shape;
    desc.x = x;
    desc.y = y;
    desc.angle = angle;
    desc.width = width;
    desc.height = height;
    desc.radius = radius;
    desc.density = density;
    desc.tag = static_cast<uint32_t>(tag);
    return static_cast<jint>(mphys_theme_add_body(asTheme(handle), &desc));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeBodyCount(
    JNIEnv*, jclass, jlong handle) {
    return static_cast<jint>(mphys_theme_body_count(asTheme(handle)));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeSetBounds(
    JNIEnv*, jclass, jlong handle, jdouble width, jdouble height) {
    return static_cast<jint>(mphys_theme_set_bounds(asTheme(handle), width, height));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeAddAvoidance(
    JNIEnv*, jclass, jlong handle,
    jdouble cx, jdouble cy, jdouble halfW, jdouble halfH, jdouble cornerRadius) {
    MphysAvoidanceRegion r;
    r.cx = cx;
    r.cy = cy;
    r.half_w = halfW;
    r.half_h = halfH;
    r.corner_radius = cornerRadius;
    r.enabled = 1;
    return static_cast<jint>(mphys_theme_add_avoidance(asTheme(handle), &r));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeUpdateAvoidance(
    JNIEnv*, jclass, jlong handle, jint regionId,
    jdouble cx, jdouble cy, jdouble halfW, jdouble halfH, jdouble cornerRadius) {
    return static_cast<jint>(mphys_theme_update_avoidance(
        asTheme(handle), regionId, cx, cy, halfW, halfH, cornerRadius));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeSetAvoidanceEnabled(
    JNIEnv*, jclass, jlong handle, jint regionId, jboolean enabled) {
    return static_cast<jint>(mphys_theme_set_avoidance_enabled(
        asTheme(handle), regionId, enabled == JNI_TRUE ? 1 : 0));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeSetTilt(
    JNIEnv*, jclass, jlong handle, jdouble gx, jdouble gy) {
    return static_cast<jint>(mphys_theme_set_tilt(asTheme(handle), gx, gy));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeFeedShakeAccel(
    JNIEnv*, jclass, jlong handle, jdouble ax, jdouble ay) {
    return static_cast<jint>(mphys_theme_feed_shake_accel(asTheme(handle), ax, ay));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeTriggerShake(
    JNIEnv*, jclass, jlong handle, jdouble dirX, jdouble dirY, jdouble magnitude) {
    return static_cast<jint>(mphys_theme_trigger_shake(asTheme(handle), dirX, dirY, magnitude));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeBeginDrag(
    JNIEnv*, jclass, jlong handle, jdouble worldX, jdouble worldY) {
    return static_cast<jint>(mphys_theme_begin_drag(asTheme(handle), worldX, worldY));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeMoveDrag(
    JNIEnv*, jclass, jlong handle, jdouble worldX, jdouble worldY, jdouble dt) {
    return static_cast<jint>(mphys_theme_move_drag(asTheme(handle), worldX, worldY, dt));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeEndDrag(
    JNIEnv*, jclass, jlong handle) {
    return static_cast<jint>(mphys_theme_end_drag(asTheme(handle)));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeApplyImpulse(
    JNIEnv*, jclass, jlong handle, jint dynamicId, jdouble ix, jdouble iy) {
    return static_cast<jint>(mphys_theme_apply_impulse(asTheme(handle), dynamicId, ix, iy));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeWakeAll(
    JNIEnv*, jclass, jlong handle) {
    return static_cast<jint>(mphys_theme_wake_all(asTheme(handle)));
}

JNIEXPORT jboolean JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeAllAsleep(
    JNIEnv*, jclass, jlong handle) {
    return mphys_theme_all_asleep(asTheme(handle)) == 1 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeStepTheme(
    JNIEnv*, jclass, jlong handle, jdouble dt) {
    return static_cast<jint>(mphys_theme_step(asTheme(handle), dt));
}

JNIEXPORT jlong JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeStepCount(
    JNIEnv*, jclass, jlong handle) {
    return static_cast<jlong>(mphys_theme_step_count(asTheme(handle)));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeReadTransforms(
    JNIEnv* env, jclass, jlong handle, jfloatArray outBuf, jint maxBodies) {
    MphysThemeWorld* w = asTheme(handle);
    if (!w || !outBuf || maxBodies <= 0) return 0;

    const jsize arrLen = env->GetArrayLength(outBuf);
    const int32_t maxByArray = static_cast<int32_t>(arrLen / kTransformStride);
    int32_t cap = (maxBodies < maxByArray) ? maxBodies : maxByArray;
    if (cap <= 0) return 0;

    const int32_t total = mphys_theme_body_count(w);
    const int32_t count = (total < cap) ? total : cap;
    if (count <= 0) return 0;

    // Zero heap allocation: stack-buffered copy in chunks of kStackBatchSize.
    MphysThemeTransform xforms[kStackBatchSize];
    jfloat packed[kStackBatchSize * kTransformStride];

    // If count <= kStackBatchSize (typical theme scene <= 64 bodies), single call.
    if (count <= kStackBatchSize) {
        const int32_t n = mphys_theme_read_transforms(w, xforms, count);
        if (n <= 0) return 0;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t base = i * kTransformStride;
            packed[base + 0] = static_cast<jfloat>(xforms[i].id);
            packed[base + 1] = static_cast<jfloat>(xforms[i].shape);
            packed[base + 2] = static_cast<jfloat>(xforms[i].x);
            packed[base + 3] = static_cast<jfloat>(xforms[i].y);
            packed[base + 4] = static_cast<jfloat>(xforms[i].angle);
            packed[base + 5] = static_cast<jfloat>(xforms[i].hx);
            packed[base + 6] = static_cast<jfloat>(xforms[i].hy);
            packed[base + 7] = static_cast<jfloat>(xforms[i].radius);
            packed[base + 8] = static_cast<jfloat>(xforms[i].tag);
            packed[base + 9] = static_cast<jfloat>(xforms[i].sleeping);
        }
        env->SetFloatArrayRegion(outBuf, 0, n * kTransformStride, packed);
        return n;
    }

    // Fallback for > 64 bodies: still bounded stack buffer by reading all into small heap only if needed.
    MphysThemeTransform* heapXforms = new (std::nothrow) MphysThemeTransform[static_cast<size_t>(count)];
    if (!heapXforms) return 0;
    const int32_t n = mphys_theme_read_transforms(w, heapXforms, count);
    int32_t offset = 0;
    while (offset < n) {
        const int32_t chunk = ((n - offset) < kStackBatchSize) ? (n - offset) : kStackBatchSize;
        for (int32_t i = 0; i < chunk; ++i) {
            const MphysThemeTransform& t = heapXforms[offset + i];
            const int32_t base = i * kTransformStride;
            packed[base + 0] = static_cast<jfloat>(t.id);
            packed[base + 1] = static_cast<jfloat>(t.shape);
            packed[base + 2] = static_cast<jfloat>(t.x);
            packed[base + 3] = static_cast<jfloat>(t.y);
            packed[base + 4] = static_cast<jfloat>(t.angle);
            packed[base + 5] = static_cast<jfloat>(t.hx);
            packed[base + 6] = static_cast<jfloat>(t.hy);
            packed[base + 7] = static_cast<jfloat>(t.radius);
            packed[base + 8] = static_cast<jfloat>(t.tag);
            packed[base + 9] = static_cast<jfloat>(t.sleeping);
        }
        env->SetFloatArrayRegion(outBuf, offset * kTransformStride, chunk * kTransformStride, packed);
        offset += chunk;
    }
    delete[] heapXforms;
    return n;
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeReadStats(
    JNIEnv* env, jclass, jlong handle, jdoubleArray outStats) {
    MphysThemeWorld* w = asTheme(handle);
    if (!w || !outStats || env->GetArrayLength(outStats) < 7) return MPHYS_ERR_INVALID_ARG;
    MphysThemeStepStats s{};
    const MphysStatus st = mphys_theme_get_stats(w, &s);
    if (st != MPHYS_OK) return static_cast<jint>(st);
    jdouble buf[7] = {
        s.max_penetration,
        static_cast<jdouble>(s.awake_count),
        static_cast<jdouble>(s.dynamic_count),
        static_cast<jdouble>(s.out_of_bounds_count),
        static_cast<jdouble>(s.avoidance_overlap_count),
        static_cast<jdouble>(s.all_asleep),
        static_cast<jdouble>(s.step_count)
    };
    env->SetDoubleArrayRegion(outStats, 0, 7, buf);
    return MPHYS_OK;
}

// ============================================================================
// UI Spring Set JNI bindings (com.mphys.wallpaper.PhysicsBridge)
// ============================================================================

JNIEXPORT jlong JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeCreateSpringSet(
    JNIEnv*, jclass, jint capacity) {
    MphysSpringSet* s = mphys_spring_set_create(capacity);
    return static_cast<jlong>(reinterpret_cast<intptr_t>(s));
}

JNIEXPORT void JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeDestroySpringSet(
    JNIEnv*, jclass, jlong handle) {
    mphys_spring_set_destroy(asSpringSet(handle));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeAddSpring(
    JNIEnv*, jclass, jlong handle,
    jdouble response, jdouble dampingFraction, jdouble mass, jdouble initialPos) {
    return static_cast<jint>(mphys_spring_set_add(
        asSpringSet(handle), response, dampingFraction, mass, initialPos));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeSpringSetTarget(
    JNIEnv*, jclass, jlong handle, jint id, jdouble target) {
    return static_cast<jint>(mphys_spring_set_target(asSpringSet(handle), id, target));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeSpringRetarget(
    JNIEnv*, jclass, jlong handle, jint id, jdouble target, jdouble velocity) {
    return static_cast<jint>(mphys_spring_retarget(asSpringSet(handle), id, target, velocity));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeSpringStep(
    JNIEnv*, jclass, jlong handle, jdouble dt) {
    return static_cast<jint>(mphys_spring_set_step(asSpringSet(handle), dt));
}

JNIEXPORT jboolean JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeSpringAllSettled(
    JNIEnv*, jclass, jlong handle) {
    return mphys_spring_set_all_settled(asSpringSet(handle)) == 1 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeSpringStepCount(
    JNIEnv*, jclass, jlong handle) {
    return static_cast<jlong>(mphys_spring_set_step_count(asSpringSet(handle)));
}

JNIEXPORT jint JNICALL
Java_com_mphys_wallpaper_PhysicsBridge_nativeSpringReadPositions(
    JNIEnv* env, jclass, jlong handle, jdoubleArray outPos, jint maxCount) {
    MphysSpringSet* s = asSpringSet(handle);
    if (!s || !outPos || maxCount <= 0) return 0;
    const jsize arrLen = env->GetArrayLength(outPos);
    const int32_t cap = (maxCount < static_cast<int32_t>(arrLen)) ? maxCount : static_cast<int32_t>(arrLen);
    if (cap <= 0) return 0;

    jdouble stackBuf[kStackBatchSize];
    if (cap <= kStackBatchSize) {
        const int32_t n = mphys_spring_set_read_positions(s, stackBuf, cap);
        if (n > 0) env->SetDoubleArrayRegion(outPos, 0, n, stackBuf);
        return n;
    }

    jdouble* heapBuf = new (std::nothrow) jdouble[static_cast<size_t>(cap)];
    if (!heapBuf) return 0;
    const int32_t n = mphys_spring_set_read_positions(s, heapBuf, cap);
    if (n > 0) env->SetDoubleArrayRegion(outPos, 0, n, heapBuf);
    delete[] heapBuf;
    return n;
}

} // extern "C"
