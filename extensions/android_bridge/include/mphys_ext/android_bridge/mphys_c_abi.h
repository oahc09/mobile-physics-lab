#ifndef MPHYS_EXT_ANDROID_BRIDGE_C_ABI_H
#define MPHYS_EXT_ANDROID_BRIDGE_C_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(MPHYS_ANDROID_BRIDGE_EXPORTS)
    #define MPHYS_C_API __declspec(dllexport)
  #else
    #define MPHYS_C_API
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define MPHYS_C_API __attribute__((visibility("default")))
#else
  #define MPHYS_C_API
#endif

/* Status codes returned by C ABI functions. */
typedef enum MphysStatus {
    MPHYS_OK = 0,
    MPHYS_ERR_INVALID_ARG = -1,
    MPHYS_ERR_OUT_OF_RANGE = -2,
    MPHYS_ERR_ALLOC_FAILED = -3,
    MPHYS_ERR_INTERNAL = -4
} MphysStatus;

/* Matches mphys::ShapeType2D values. */
typedef enum MphysShapeType2D {
    MPHYS_SHAPE_BOX = 0,
    MPHYS_SHAPE_CIRCLE = 1,
    MPHYS_SHAPE_ROUNDED_RECT = 2
} MphysShapeType2D;

/* Opaque handles (no STL, no C++ exceptions cross the C boundary). */
typedef struct MphysThemeWorld MphysThemeWorld;
typedef struct MphysSpringSet MphysSpringSet;

/* C callback for sleep / wake notifications. */
typedef void (*MphysThemeCallback)(void* user_data);

/* POD configuration mirroring mphys::ThemeRigid2DConfig. */
typedef struct MphysThemeConfig {
    double width;
    double height;
    double wall_thickness;
    double initial_gx;
    double initial_gy;

    int32_t substeps;
    int32_t solver_iters;
    double soft_hertz;
    double soft_zeta;

    int32_t sleep_enabled;
    double sleep_linear_vel;
    double sleep_angular_vel;
    double sleep_time_sec;
    double wake_gravity_delta;

    double tilt_filter_alpha;
    double tilt_dead_zone;

    double shake_threshold;
    double shake_cooldown_sec;
    double shake_impulse_scale;
    double max_shake_speed;

    double drag_pick_radius;
    double drag_stiffness;
    double drag_damping;
    double max_drag_force;
    double max_fling_speed;

    double max_body_speed;
    double max_push_out_speed;
    double default_linear_damping;
    double default_angular_damping;
    double default_restitution;
    double default_friction;
} MphysThemeConfig;

typedef struct MphysThemeBodyDesc {
    int32_t shape;      /* MphysShapeType2D */
    double x;
    double y;
    double angle;
    double width;
    double height;
    double radius;
    double density;
    double friction;    /* < 0 uses config default */
    double restitution; /* < 0 uses config default */
    uint32_t tag;
} MphysThemeBodyDesc;

typedef struct MphysThemeTransform {
    int32_t id;
    int32_t shape;      /* MphysShapeType2D */
    double x;
    double y;
    double angle;
    double hx;
    double hy;
    double radius;
    uint32_t tag;
    int32_t sleeping;   /* 0 = awake, 1 = sleeping */
} MphysThemeTransform;

typedef struct MphysAvoidanceRegion {
    double cx;
    double cy;
    double half_w;
    double half_h;
    double corner_radius;
    int32_t enabled;    /* 0 = disabled, 1 = enabled */
} MphysAvoidanceRegion;

typedef struct MphysThemeStepStats {
    double max_penetration;
    int32_t awake_count;
    int32_t dynamic_count;
    int32_t out_of_bounds_count;
    int32_t avoidance_overlap_count;
    int32_t all_asleep; /* 0 or 1 */
    uint64_t step_count;
} MphysThemeStepStats;

/* ============================================================================
 * ThemeRigid2D (A2) C ABI
 * ============================================================================ */

MPHYS_C_API void mphys_theme_config_default(MphysThemeConfig* out_cfg);
MPHYS_C_API void mphys_theme_body_desc_default(MphysThemeBodyDesc* out_desc);

/* Passing NULL for cfg uses default config. */
MPHYS_C_API MphysThemeWorld* mphys_theme_create(const MphysThemeConfig* cfg);
MPHYS_C_API void mphys_theme_destroy(MphysThemeWorld* world);

MPHYS_C_API MphysStatus mphys_theme_reserve(MphysThemeWorld* world,
                                            int32_t max_dynamic_bodies,
                                            int32_t max_avoidance_regions);

/* Returns body id >= 0 on success, or negative MphysStatus on error. */
MPHYS_C_API int32_t mphys_theme_add_body(MphysThemeWorld* world,
                                         const MphysThemeBodyDesc* desc);
MPHYS_C_API int32_t mphys_theme_body_count(const MphysThemeWorld* world);

MPHYS_C_API MphysStatus mphys_theme_set_bounds(MphysThemeWorld* world,
                                               double width,
                                               double height);
MPHYS_C_API double mphys_theme_width(const MphysThemeWorld* world);
MPHYS_C_API double mphys_theme_height(const MphysThemeWorld* world);

/* Avoidance regions (clock, notch, widgets). Returns region id >= 0 or < 0 on error. */
MPHYS_C_API int32_t mphys_theme_add_avoidance(MphysThemeWorld* world,
                                              const MphysAvoidanceRegion* region);
MPHYS_C_API MphysStatus mphys_theme_update_avoidance(MphysThemeWorld* world,
                                                     int32_t region_id,
                                                     double cx, double cy,
                                                     double half_w, double half_h,
                                                     double corner_radius);
MPHYS_C_API MphysStatus mphys_theme_set_avoidance_enabled(MphysThemeWorld* world,
                                                          int32_t region_id,
                                                          int32_t enabled);
MPHYS_C_API int32_t mphys_theme_avoidance_count(const MphysThemeWorld* world);
MPHYS_C_API MphysStatus mphys_theme_get_avoidance(const MphysThemeWorld* world,
                                                  int32_t region_id,
                                                  MphysAvoidanceRegion* out_region);

/* Sensor inputs: tilt (gravity) & shake. */
MPHYS_C_API MphysStatus mphys_theme_set_tilt(MphysThemeWorld* world, double gx, double gy);
MPHYS_C_API MphysStatus mphys_theme_get_gravity(const MphysThemeWorld* world,
                                                double* out_gx, double* out_gy);
/* Returns 1 if shake fired, 0 if debounced/below threshold, < 0 on error. */
MPHYS_C_API int32_t mphys_theme_feed_shake_accel(MphysThemeWorld* world, double ax, double ay);
MPHYS_C_API int32_t mphys_theme_trigger_shake(MphysThemeWorld* world,
                                              double dir_x, double dir_y,
                                              double magnitude);

/* Touch drag & fling. begin_drag returns dragged body id >= 0, or -1 if none picked. */
MPHYS_C_API int32_t mphys_theme_begin_drag(MphysThemeWorld* world, double world_x, double world_y);
MPHYS_C_API MphysStatus mphys_theme_move_drag(MphysThemeWorld* world,
                                              double world_x, double world_y,
                                              double dt);
MPHYS_C_API MphysStatus mphys_theme_end_drag(MphysThemeWorld* world);
MPHYS_C_API int32_t mphys_theme_dragged_body_id(const MphysThemeWorld* world);

MPHYS_C_API MphysStatus mphys_theme_apply_impulse(MphysThemeWorld* world,
                                                  int32_t dynamic_id,
                                                  double ix, double iy);

/* Sleep / wake & callbacks. */
MPHYS_C_API MphysStatus mphys_theme_set_callbacks(MphysThemeWorld* world,
                                                  MphysThemeCallback on_all_asleep,
                                                  MphysThemeCallback on_wake,
                                                  void* user_data);
/* Returns 1 if all asleep, 0 if awake, < 0 on error. */
MPHYS_C_API int32_t mphys_theme_all_asleep(const MphysThemeWorld* world);
MPHYS_C_API MphysStatus mphys_theme_wake_all(MphysThemeWorld* world);

/* Simulation step & diagnostics. */
MPHYS_C_API MphysStatus mphys_theme_step(MphysThemeWorld* world, double dt);
MPHYS_C_API uint64_t mphys_theme_step_count(const MphysThemeWorld* world);
MPHYS_C_API MphysStatus mphys_theme_reset_step_count(MphysThemeWorld* world);

/* Copies up to max_count transforms into out_buf. Returns count written, or < 0 on error. */
MPHYS_C_API int32_t mphys_theme_read_transforms(const MphysThemeWorld* world,
                                                MphysThemeTransform* out_buf,
                                                int32_t max_count);
MPHYS_C_API MphysStatus mphys_theme_get_stats(const MphysThemeWorld* world,
                                              MphysThemeStepStats* out_stats);

/* ============================================================================
 * UI Spring Set (A3) C ABI
 * ============================================================================ */

MPHYS_C_API MphysSpringSet* mphys_spring_set_create(int32_t capacity);
MPHYS_C_API void mphys_spring_set_destroy(MphysSpringSet* set);

/* Adds a 1D spring configured by response (s), damping_fraction (zeta), mass, initial_pos.
 * Returns spring id >= 0 or negative MphysStatus on error. */
MPHYS_C_API int32_t mphys_spring_set_add(MphysSpringSet* set,
                                         double response,
                                         double damping_fraction,
                                         double mass,
                                         double initial_pos);
MPHYS_C_API int32_t mphys_spring_set_count(const MphysSpringSet* set);

MPHYS_C_API MphysStatus mphys_spring_set_params(MphysSpringSet* set, int32_t id,
                                                double response,
                                                double damping_fraction,
                                                double mass);
MPHYS_C_API MphysStatus mphys_spring_set_target(MphysSpringSet* set, int32_t id, double target);
MPHYS_C_API MphysStatus mphys_spring_set_velocity(MphysSpringSet* set, int32_t id, double velocity);
MPHYS_C_API MphysStatus mphys_spring_retarget(MphysSpringSet* set, int32_t id,
                                              double target, double velocity);
MPHYS_C_API MphysStatus mphys_spring_snap_to(MphysSpringSet* set, int32_t id, double position);

MPHYS_C_API MphysStatus mphys_spring_begin_tracking(MphysSpringSet* set, int32_t id);
MPHYS_C_API MphysStatus mphys_spring_track(MphysSpringSet* set, int32_t id,
                                           double position, double dt);
MPHYS_C_API MphysStatus mphys_spring_end_tracking(MphysSpringSet* set, int32_t id,
                                                  double release_target,
                                                  int32_t use_explicit_vel,
                                                  double release_vel);

/* Advances all springs in set by dt. Returns active (unsettled) count, or < 0 on error. */
MPHYS_C_API int32_t mphys_spring_set_step(MphysSpringSet* set, double dt);
/* Returns 1 if all settled, 0 if any active, < 0 on error. */
MPHYS_C_API int32_t mphys_spring_set_all_settled(const MphysSpringSet* set);
MPHYS_C_API uint64_t mphys_spring_set_step_count(const MphysSpringSet* set);

/* Copies up to max_count positions/velocities. Returns count written or < 0 on error. */
MPHYS_C_API int32_t mphys_spring_set_read_positions(const MphysSpringSet* set,
                                                    double* out_pos,
                                                    int32_t max_count);
MPHYS_C_API int32_t mphys_spring_set_read_velocities(const MphysSpringSet* set,
                                                     double* out_vel,
                                                     int32_t max_count);

MPHYS_C_API double mphys_spring_rubber_band(double offset, double dimension, double coefficient);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MPHYS_EXT_ANDROID_BRIDGE_C_ABI_H */
