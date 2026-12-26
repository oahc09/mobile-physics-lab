package com.mphys.wallpaper;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Shader;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.service.wallpaper.WallpaperService;
import android.util.Log;
import android.view.Choreographer;
import android.view.MotionEvent;
import android.view.SurfaceHolder;

/**
 * Minimal Android Live Wallpaper rendering the A2 theme_rigid2d scene (Canvas 2D)
 * with A3 ui_spring clock accent.
 *
 * Power / lifecycle guarantees:
 *  - onVisibilityChanged(false): stops stepping, cancels Choreographer callback, unregisters sensor.
 *  - allAsleep && springsSettled: stops requesting next frame (0 Hz idle).
 *  - Touch, sensor tilt/shake, or surface resize wakes the world and resumes the frame loop.
 *  - Logs stepCount on visibility changes and sleep/wake transitions for verification.
 */
public class ThemePhysicsWallpaperService extends WallpaperService {
    private static final String TAG = "MphysWallpaper";

    @Override
    public Engine onCreateEngine() {
        return new ThemePhysicsEngine();
    }

    private final class ThemePhysicsEngine extends Engine
            implements Choreographer.FrameCallback, SensorEventListener {

        private static final int BODY_COUNT = 28;
        private static final double WORLD_WIDTH = 3.6;

        private long worldHandle = 0L;
        private long springHandle = 0L;
        private int clockAvoidanceId = -1;
        private int clockScaleSpringId = -1;

        private double worldWidth = WORLD_WIDTH;
        private double worldHeight = 6.4;
        private int surfaceWidth = 1080;
        private int surfaceHeight = 1920;

        private boolean visible = false;
        private boolean frameLoopActive = false;
        private long lastFrameNanos = 0L;
        private long lastTouchNanos = 0L;

        private SensorManager sensorManager;
        private Sensor accelerometer;
        private Choreographer choreographer;

        // Pre-allocated buffers & paints (zero allocation in drawFrame).
        private final float[] transformBuf = new float[BODY_COUNT * PhysicsBridge.TRANSFORM_STRIDE];
        private final double[] statsBuf = new double[PhysicsBridge.STATS_COUNT];
        private final double[] springPosBuf = new double[2];
        private final RectF scratchRect = new RectF();

        private final Paint bgPaint = new Paint();
        private final Paint bodyFillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint bodyStrokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint clockPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint hudPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        private final int[] palette = new int[] {
            Color.rgb(94, 178, 255),
            Color.rgb(255, 138, 128),
            Color.rgb(129, 212, 165),
            Color.rgb(255, 213, 107),
            Color.rgb(196, 152, 255),
            Color.rgb(128, 222, 234)
        };

        @Override
        public void onCreate(SurfaceHolder surfaceHolder) {
            super.onCreate(surfaceHolder);
            PhysicsBridge.ensureLoaded();
            setTouchEventsEnabled(true);

            choreographer = Choreographer.getInstance();
            sensorManager = (SensorManager) getSystemService(Context.SENSOR_SERVICE);
            if (sensorManager != null) {
                accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
            }

            bodyStrokePaint.setStyle(Paint.Style.STROKE);
            bodyStrokePaint.setStrokeWidth(3.0f);
            bodyStrokePaint.setColor(Color.argb(120, 255, 255, 255));

            clockPaint.setStyle(Paint.Style.FILL);
            clockPaint.setColor(Color.argb(55, 255, 255, 255));

            hudPaint.setColor(Color.argb(210, 235, 240, 255));
            hudPaint.setTextSize(34.0f);

            initPhysicsWorld();
            Log.i(TAG, "onCreate bodies=" + PhysicsBridge.nativeBodyCount(worldHandle));
        }

        private void initPhysicsWorld() {
            worldHandle = PhysicsBridge.nativeCreateTheme(worldWidth, worldHeight);
            PhysicsBridge.nativeReserveTheme(worldHandle, BODY_COUNT, 4);

            // Top clock avoidance capsule/rounded-rect
            clockAvoidanceId = PhysicsBridge.nativeAddAvoidance(
                    worldHandle, 0.0, worldHeight * 0.28, 1.10, 0.42, 0.16);

            // Mixed shapes: Box, Circle, RoundedRect
            for (int i = 0; i < BODY_COUNT; ++i) {
                int shape = i % 3;
                int col = i % 4;
                int row = i / 4;
                double x = -1.05 + col * 0.70 + ((row % 2 == 0) ? -0.05 : 0.05);
                double y = -worldHeight * 0.36 + row * 0.56;
                double w = (shape == PhysicsBridge.SHAPE_ROUNDED_RECT) ? 0.54 : 0.42;
                double h = (shape == PhysicsBridge.SHAPE_ROUNDED_RECT) ? 0.38 : 0.42;
                double r = (shape == PhysicsBridge.SHAPE_CIRCLE) ? 0.22 : 0.10;
                PhysicsBridge.nativeAddBody(worldHandle, shape, x, y, 0.05 * (i % 5 - 2),
                        w, h, r, 1.0, i % palette.length);
            }

            springHandle = PhysicsBridge.nativeCreateSpringSet(2);
            clockScaleSpringId = PhysicsBridge.nativeAddSpring(springHandle, 0.35, 0.78, 1.0, 1.0);
        }

        @Override
        public void onSurfaceChanged(SurfaceHolder holder, int format, int width, int height) {
            super.onSurfaceChanged(holder, format, width, height);
            surfaceWidth = Math.max(1, width);
            surfaceHeight = Math.max(1, height);
            double aspect = (double) surfaceHeight / (double) surfaceWidth;
            worldWidth = WORLD_WIDTH;
            worldHeight = Math.max(3.6, WORLD_WIDTH * aspect);

            bgPaint.setShader(new LinearGradient(
                    0f, 0f, 0f, (float) surfaceHeight,
                    Color.rgb(16, 22, 38), Color.rgb(34, 46, 74),
                    Shader.TileMode.CLAMP));

            if (worldHandle != 0L) {
                PhysicsBridge.nativeSetBounds(worldHandle, worldWidth, worldHeight);
                if (clockAvoidanceId >= 0) {
                    PhysicsBridge.nativeUpdateAvoidance(
                            worldHandle, clockAvoidanceId,
                            0.0, worldHeight * 0.28, 1.10, 0.42, 0.16);
                }
                if (visible) {
                    ensureFrameLoopRunning("surfaceChanged");
                }
            }
        }

        @Override
        public void onVisibilityChanged(boolean isVisible) {
            super.onVisibilityChanged(isVisible);
            visible = isVisible;
            if (visible) {
                registerSensors();
                long steps = (worldHandle != 0L) ? PhysicsBridge.nativeStepCount(worldHandle) : 0L;
                Log.i(TAG, "visibility=true stepCount=" + steps);
                // Render current snapshot immediately, and resume stepping if awake.
                drawCurrentFrame();
                if (worldHandle != 0L && (!PhysicsBridge.nativeAllAsleep(worldHandle)
                        || !PhysicsBridge.nativeSpringAllSettled(springHandle))) {
                    ensureFrameLoopRunning("visibility=true");
                }
            } else {
                unregisterSensors();
                stopFrameLoop("visibility=false");
                long steps = (worldHandle != 0L) ? PhysicsBridge.nativeStepCount(worldHandle) : 0L;
                Log.i(TAG, "visibility=false stepCount=" + steps);
            }
        }

        @Override
        public void onTouchEvent(MotionEvent event) {
            if (worldHandle == 0L || event == null) return;
            double wx = screenToWorldX(event.getX());
            double wy = screenToWorldY(event.getY());
            long now = System.nanoTime();
            double dt = (lastTouchNanos > 0L)
                    ? Math.max(1.0 / 240.0, Math.min(0.05, (now - lastTouchNanos) * 1e-9))
                    : (1.0 / 60.0);
            lastTouchNanos = now;

            switch (event.getActionMasked()) {
                case MotionEvent.ACTION_DOWN:
                    PhysicsBridge.nativeBeginDrag(worldHandle, wx, wy);
                    if (springHandle != 0L && clockScaleSpringId >= 0) {
                        PhysicsBridge.nativeSpringSetTarget(springHandle, clockScaleSpringId, 1.06);
                    }
                    ensureFrameLoopRunning("touchDown");
                    break;
                case MotionEvent.ACTION_MOVE:
                    PhysicsBridge.nativeMoveDrag(worldHandle, wx, wy, dt);
                    ensureFrameLoopRunning("touchMove");
                    break;
                case MotionEvent.ACTION_UP:
                case MotionEvent.ACTION_CANCEL:
                    PhysicsBridge.nativeEndDrag(worldHandle);
                    if (springHandle != 0L && clockScaleSpringId >= 0) {
                        PhysicsBridge.nativeSpringSetTarget(springHandle, clockScaleSpringId, 1.0);
                    }
                    ensureFrameLoopRunning("touchUp");
                    break;
                default:
                    break;
            }
            super.onTouchEvent(event);
        }

        @Override
        public void onSensorChanged(SensorEvent event) {
            if (!visible || worldHandle == 0L || event == null) return;
            if (event.sensor.getType() != Sensor.TYPE_ACCELEROMETER) return;

            // Android accelerometer: x points right, y points up when held upright.
            double gx = -event.values[0];
            double gy = -event.values[1];
            PhysicsBridge.nativeSetTilt(worldHandle, gx, gy);
            PhysicsBridge.nativeFeedShakeAccel(worldHandle, event.values[0], event.values[1]);

            if (!PhysicsBridge.nativeAllAsleep(worldHandle)) {
                ensureFrameLoopRunning("sensorWake");
            }
        }

        @Override
        public void onAccuracyChanged(Sensor sensor, int accuracy) {}

        @Override
        public void doFrame(long frameTimeNanos) {
            frameLoopActive = false;
            if (!visible || worldHandle == 0L) {
                return;
            }

            double dt = 1.0 / 60.0;
            if (lastFrameNanos > 0L) {
                dt = (frameTimeNanos - lastFrameNanos) * 1e-9;
                if (dt <= 0.0 || dt > 0.05) {
                    dt = 1.0 / 60.0;
                }
            }
            lastFrameNanos = frameTimeNanos;

            PhysicsBridge.nativeStepTheme(worldHandle, dt);
            if (springHandle != 0L) {
                PhysicsBridge.nativeSpringStep(springHandle, dt);
            }

            drawCurrentFrame();

            boolean bodiesAsleep = PhysicsBridge.nativeAllAsleep(worldHandle);
            boolean springsSettled = (springHandle == 0L)
                    || PhysicsBridge.nativeSpringAllSettled(springHandle);

            if (bodiesAsleep && springsSettled) {
                long steps = PhysicsBridge.nativeStepCount(worldHandle);
                Log.i(TAG, "allAsleep=true stepCount=" + steps + " (0Hz idle)");
                lastFrameNanos = 0L;
                // Do NOT request next frame -> 0 Hz idle.
            } else {
                frameLoopActive = true;
                choreographer.postFrameCallback(this);
            }
        }

        private void drawCurrentFrame() {
            SurfaceHolder holder = getSurfaceHolder();
            if (holder == null || worldHandle == 0L) return;

            Canvas canvas = null;
            try {
                canvas = holder.lockCanvas();
                if (canvas == null) return;

                canvas.drawRect(0f, 0f, surfaceWidth, surfaceHeight, bgPaint);

                // Draw clock avoidance pill (scaled by ui_spring)
                double clockScale = 1.0;
                if (springHandle != 0L && PhysicsBridge.nativeSpringReadPositions(
                        springHandle, springPosBuf, 1) >= 1) {
                    clockScale = springPosBuf[0];
                }
                float scalePx = (float) (surfaceWidth / worldWidth);
                float clockCx = worldToScreenX(0.0);
                float clockCy = worldToScreenY(worldHeight * 0.28);
                float clockHw = (float) (1.10 * clockScale) * scalePx;
                float clockHh = (float) (0.42 * clockScale) * scalePx;
                float clockCr = 0.16f * scalePx;
                scratchRect.set(clockCx - clockHw, clockCy - clockHh,
                        clockCx + clockHw, clockCy + clockHh);
                canvas.drawRoundRect(scratchRect, clockCr, clockCr, clockPaint);

                // Draw dynamic bodies
                int count = PhysicsBridge.nativeReadTransforms(worldHandle, transformBuf, BODY_COUNT);
                for (int i = 0; i < count; ++i) {
                    int base = i * PhysicsBridge.TRANSFORM_STRIDE;
                    int shape = (int) transformBuf[base + 1];
                    float sx = worldToScreenX(transformBuf[base + 2]);
                    float sy = worldToScreenY(transformBuf[base + 3]);
                    float deg = (float) Math.toDegrees(-transformBuf[base + 4]);
                    float hx = transformBuf[base + 5] * scalePx;
                    float hy = transformBuf[base + 6] * scalePx;
                    float rad = transformBuf[base + 7] * scalePx;
                    int tag = (int) transformBuf[base + 8];
                    boolean sleeping = transformBuf[base + 9] > 0.5f;

                    int baseColor = palette[Math.abs(tag) % palette.length];
                    bodyFillPaint.setColor(baseColor);
                    bodyFillPaint.setAlpha(sleeping ? 195 : 245);

                    canvas.save();
                    canvas.translate(sx, sy);
                    canvas.rotate(deg);
                    if (shape == PhysicsBridge.SHAPE_CIRCLE) {
                        canvas.drawCircle(0f, 0f, rad, bodyFillPaint);
                        canvas.drawCircle(0f, 0f, rad, bodyStrokePaint);
                    } else if (shape == PhysicsBridge.SHAPE_ROUNDED_RECT) {
                        scratchRect.set(-hx, -hy, hx, hy);
                        canvas.drawRoundRect(scratchRect, rad, rad, bodyFillPaint);
                        canvas.drawRoundRect(scratchRect, rad, rad, bodyStrokePaint);
                    } else {
                        scratchRect.set(-hx, -hy, hx, hy);
                        canvas.drawRect(scratchRect, bodyFillPaint);
                        canvas.drawRect(scratchRect, bodyStrokePaint);
                    }
                    canvas.restore();
                }

                // Minimal diagnostic HUD (step counter + sleep state)
                PhysicsBridge.nativeReadStats(worldHandle, statsBuf);
                int awake = (int) statsBuf[1];
                int total = (int) statsBuf[2];
                boolean asleep = statsBuf[5] > 0.5;
                long steps = (long) statsBuf[6];
                String status = asleep ? "SLEEP 0Hz" : "ACTIVE";
                canvas.drawText("steps=" + steps + "  awake=" + awake + "/" + total + "  " + status,
                        36f, 96f, hudPaint);
            } finally {
                if (canvas != null) {
                    holder.unlockCanvasAndPost(canvas);
                }
            }
        }

        private void ensureFrameLoopRunning(String reason) {
            if (!visible || frameLoopActive || choreographer == null) return;
            frameLoopActive = true;
            lastFrameNanos = 0L;
            long steps = (worldHandle != 0L) ? PhysicsBridge.nativeStepCount(worldHandle) : 0L;
            Log.i(TAG, "resume reason=" + reason + " stepCount=" + steps);
            choreographer.postFrameCallback(this);
        }

        private void stopFrameLoop(String reason) {
            if (choreographer != null) {
                choreographer.removeFrameCallback(this);
            }
            frameLoopActive = false;
            lastFrameNanos = 0L;
        }

        private void registerSensors() {
            if (sensorManager != null && accelerometer != null) {
                sensorManager.registerListener(this, accelerometer, SensorManager.SENSOR_DELAY_GAME);
            }
        }

        private void unregisterSensors() {
            if (sensorManager != null) {
                sensorManager.unregisterListener(this);
            }
        }

        private float worldToScreenX(double wx) {
            return (float) ((wx + worldWidth * 0.5) * (surfaceWidth / worldWidth));
        }

        private float worldToScreenY(double wy) {
            return (float) ((worldHeight * 0.5 - wy) * (surfaceHeight / worldHeight));
        }

        private double screenToWorldX(float sx) {
            return (sx / (double) surfaceWidth) * worldWidth - worldWidth * 0.5;
        }

        private double screenToWorldY(float sy) {
            return worldHeight * 0.5 - (sy / (double) surfaceHeight) * worldHeight;
        }

        public long getStepCount() {
            return (worldHandle != 0L) ? PhysicsBridge.nativeStepCount(worldHandle) : 0L;
        }

        @Override
        public void onDestroy() {
            unregisterSensors();
            stopFrameLoop("onDestroy");
            if (worldHandle != 0L) {
                Log.i(TAG, "onDestroy stepCount=" + PhysicsBridge.nativeStepCount(worldHandle));
                PhysicsBridge.nativeDestroyTheme(worldHandle);
                worldHandle = 0L;
            }
            if (springHandle != 0L) {
                PhysicsBridge.nativeDestroySpringSet(springHandle);
                springHandle = 0L;
            }
            super.onDestroy();
        }
    }
}
