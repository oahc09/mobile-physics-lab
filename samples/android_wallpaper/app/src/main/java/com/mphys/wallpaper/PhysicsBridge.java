package com.mphys.wallpaper;

/**
 * Thin JNI bridge to libmphys_android_bridge.so (A2 theme_rigid2d + A3 ui_spring).
 * Zero per-frame Java allocations: transforms are read into a caller-owned float[].
 */
public final class PhysicsBridge {
    public static final int SHAPE_BOX = 0;
    public static final int SHAPE_CIRCLE = 1;
    public static final int SHAPE_ROUNDED_RECT = 2;

    /** Floats per body written by nativeReadTransforms:
     *  [id, shape, x, y, angle, hx, hy, radius, tag, sleeping] */
    public static final int TRANSFORM_STRIDE = 10;

    /** Doubles written by nativeReadStats:
     *  [maxPenetration, awakeCount, dynamicCount, outOfBoundsCount,
     *   avoidanceOverlapCount, allAsleep, stepCount] */
    public static final int STATS_COUNT = 7;

    private static volatile boolean sLoaded = false;

    private PhysicsBridge() {}

    public static synchronized void ensureLoaded() {
        if (!sLoaded) {
            System.loadLibrary("mphys_android_bridge");
            sLoaded = true;
        }
    }

    /** Host JVM helper for loading an explicit .so path during automated verification. */
    public static synchronized void loadFromPath(String absoluteSoPath) {
        if (!sLoaded) {
            System.load(absoluteSoPath);
            sLoaded = true;
        }
    }

    // ---- ThemeRigid2D (A2) ----
    public static native long nativeCreateTheme(double width, double height);
    public static native void nativeDestroyTheme(long handle);
    public static native int nativeReserveTheme(long handle, int maxBodies, int maxAvoidance);
    public static native int nativeAddBody(long handle, int shape,
                                           double x, double y, double angle,
                                           double width, double height, double radius,
                                           double density, int tag);
    public static native int nativeBodyCount(long handle);
    public static native int nativeSetBounds(long handle, double width, double height);
    public static native int nativeAddAvoidance(long handle,
                                                double cx, double cy,
                                                double halfW, double halfH,
                                                double cornerRadius);
    public static native int nativeUpdateAvoidance(long handle, int regionId,
                                                   double cx, double cy,
                                                   double halfW, double halfH,
                                                   double cornerRadius);
    public static native int nativeSetAvoidanceEnabled(long handle, int regionId, boolean enabled);
    public static native int nativeSetTilt(long handle, double gx, double gy);
    public static native int nativeFeedShakeAccel(long handle, double ax, double ay);
    public static native int nativeTriggerShake(long handle, double dirX, double dirY, double magnitude);
    public static native int nativeBeginDrag(long handle, double worldX, double worldY);
    public static native int nativeMoveDrag(long handle, double worldX, double worldY, double dt);
    public static native int nativeEndDrag(long handle);
    public static native int nativeApplyImpulse(long handle, int dynamicId, double ix, double iy);
    public static native int nativeWakeAll(long handle);
    public static native boolean nativeAllAsleep(long handle);
    public static native int nativeStepTheme(long handle, double dt);
    public static native long nativeStepCount(long handle);
    public static native int nativeReadTransforms(long handle, float[] outBuf, int maxBodies);
    public static native int nativeReadStats(long handle, double[] outStats);

    // ---- UI Spring Set (A3) ----
    public static native long nativeCreateSpringSet(int capacity);
    public static native void nativeDestroySpringSet(long handle);
    public static native int nativeAddSpring(long handle, double response,
                                             double dampingFraction, double mass,
                                             double initialPos);
    public static native int nativeSpringSetTarget(long handle, int id, double target);
    public static native int nativeSpringRetarget(long handle, int id, double target, double velocity);
    public static native int nativeSpringStep(long handle, double dt);
    public static native boolean nativeSpringAllSettled(long handle);
    public static native long nativeSpringStepCount(long handle);
    public static native int nativeSpringReadPositions(long handle, double[] outPos, int maxCount);
}
