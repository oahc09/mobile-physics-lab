#include "mphys_ext/android_bridge/mphys_c_abi.h"

#include "mphys/theme_rigid2d.hpp"
#include "mphys/ui_spring.hpp"

#include <cmath>
#include <new>
#include <vector>

struct MphysThemeWorld {
    mphys::ThemeRigid2DWorld world;
    uint64_t stepCount = 0;

    explicit MphysThemeWorld(const mphys::ThemeRigid2DConfig& cfg) : world(cfg) {}
};

struct MphysSpringSet {
    mphys::UiSpringBatch batch;
    uint64_t stepCount = 0;
};

namespace {

mphys::ShapeType2D toShapeType(int32_t s) {
    switch (s) {
        case MPHYS_SHAPE_CIRCLE:
            return mphys::ShapeType2D::Circle;
        case MPHYS_SHAPE_ROUNDED_RECT:
            return mphys::ShapeType2D::RoundedRect;
        case MPHYS_SHAPE_BOX:
        default:
            return mphys::ShapeType2D::Box;
    }
}

int32_t fromShapeType(mphys::ShapeType2D s) {
    switch (s) {
        case mphys::ShapeType2D::Circle:
            return MPHYS_SHAPE_CIRCLE;
        case mphys::ShapeType2D::RoundedRect:
            return MPHYS_SHAPE_ROUNDED_RECT;
        case mphys::ShapeType2D::Box:
        default:
            return MPHYS_SHAPE_BOX;
    }
}

mphys::ThemeRigid2DConfig toCppConfig(const MphysThemeConfig& c) {
    mphys::ThemeRigid2DConfig out;
    out.width = c.width;
    out.height = c.height;
    out.wallThickness = c.wall_thickness;
    out.initialGravity = {c.initial_gx, c.initial_gy};
    out.substeps = c.substeps;
    out.solverIters = c.solver_iters;
    out.softHertz = c.soft_hertz;
    out.softZeta = c.soft_zeta;
    out.sleep.enabled = (c.sleep_enabled != 0);
    out.sleep.linearVelThreshold = c.sleep_linear_vel;
    out.sleep.angularVelThreshold = c.sleep_angular_vel;
    out.sleep.timeToSleep = c.sleep_time_sec;
    out.sleep.wakeGravityDelta = c.wake_gravity_delta;
    out.tiltFilterAlpha = c.tilt_filter_alpha;
    out.tiltDeadZone = c.tilt_dead_zone;
    out.shakeThreshold = c.shake_threshold;
    out.shakeCooldownSec = c.shake_cooldown_sec;
    out.shakeImpulseScale = c.shake_impulse_scale;
    out.maxShakeSpeed = c.max_shake_speed;
    out.dragPickRadius = c.drag_pick_radius;
    out.dragStiffness = c.drag_stiffness;
    out.dragDamping = c.drag_damping;
    out.maxDragForce = c.max_drag_force;
    out.maxFlingSpeed = c.max_fling_speed;
    out.maxBodySpeed = c.max_body_speed;
    out.maxPushOutSpeed = c.max_push_out_speed;
    out.defaultLinearDamping = c.default_linear_damping;
    out.defaultAngularDamping = c.default_angular_damping;
    out.defaultRestitution = c.default_restitution;
    out.defaultFriction = c.default_friction;
    return out;
}

} // namespace

extern "C" {

void mphys_theme_config_default(MphysThemeConfig* out_cfg) {
    if (!out_cfg) return;
    const mphys::ThemeRigid2DConfig d{};
    out_cfg->width = d.width;
    out_cfg->height = d.height;
    out_cfg->wall_thickness = d.wallThickness;
    out_cfg->initial_gx = d.initialGravity.x;
    out_cfg->initial_gy = d.initialGravity.y;
    out_cfg->substeps = d.substeps;
    out_cfg->solver_iters = d.solverIters;
    out_cfg->soft_hertz = d.softHertz;
    out_cfg->soft_zeta = d.softZeta;
    out_cfg->sleep_enabled = d.sleep.enabled ? 1 : 0;
    out_cfg->sleep_linear_vel = d.sleep.linearVelThreshold;
    out_cfg->sleep_angular_vel = d.sleep.angularVelThreshold;
    out_cfg->sleep_time_sec = d.sleep.timeToSleep;
    out_cfg->wake_gravity_delta = d.sleep.wakeGravityDelta;
    out_cfg->tilt_filter_alpha = d.tiltFilterAlpha;
    out_cfg->tilt_dead_zone = d.tiltDeadZone;
    out_cfg->shake_threshold = d.shakeThreshold;
    out_cfg->shake_cooldown_sec = d.shakeCooldownSec;
    out_cfg->shake_impulse_scale = d.shakeImpulseScale;
    out_cfg->max_shake_speed = d.maxShakeSpeed;
    out_cfg->drag_pick_radius = d.dragPickRadius;
    out_cfg->drag_stiffness = d.dragStiffness;
    out_cfg->drag_damping = d.dragDamping;
    out_cfg->max_drag_force = d.maxDragForce;
    out_cfg->max_fling_speed = d.maxFlingSpeed;
    out_cfg->max_body_speed = d.maxBodySpeed;
    out_cfg->max_push_out_speed = d.maxPushOutSpeed;
    out_cfg->default_linear_damping = d.defaultLinearDamping;
    out_cfg->default_angular_damping = d.defaultAngularDamping;
    out_cfg->default_restitution = d.defaultRestitution;
    out_cfg->default_friction = d.defaultFriction;
}

void mphys_theme_body_desc_default(MphysThemeBodyDesc* out_desc) {
    if (!out_desc) return;
    const mphys::ThemeBodyDesc d{};
    out_desc->shape = fromShapeType(d.shape);
    out_desc->x = d.x;
    out_desc->y = d.y;
    out_desc->angle = d.th;
    out_desc->width = d.width;
    out_desc->height = d.height;
    out_desc->radius = d.radius;
    out_desc->density = d.density;
    out_desc->friction = d.friction;
    out_desc->restitution = d.restitution;
    out_desc->tag = d.tag;
}

MphysThemeWorld* mphys_theme_create(const MphysThemeConfig* cfg) {
    try {
        mphys::ThemeRigid2DConfig cppCfg = cfg ? toCppConfig(*cfg) : mphys::ThemeRigid2DConfig{};
        return new (std::nothrow) MphysThemeWorld(cppCfg);
    } catch (...) {
        return nullptr;
    }
}

void mphys_theme_destroy(MphysThemeWorld* world) {
    try {
        delete world;
    } catch (...) {
    }
}

MphysStatus mphys_theme_reserve(MphysThemeWorld* world,
                                int32_t max_dynamic_bodies,
                                int32_t max_avoidance_regions) {
    if (!world || max_dynamic_bodies < 0 || max_avoidance_regions < 0) {
        return MPHYS_ERR_INVALID_ARG;
    }
    try {
        world->world.reserve(static_cast<size_t>(max_dynamic_bodies),
                             static_cast<size_t>(max_avoidance_regions));
        return MPHYS_OK;
    } catch (const std::bad_alloc&) {
        return MPHYS_ERR_ALLOC_FAILED;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_theme_add_body(MphysThemeWorld* world, const MphysThemeBodyDesc* desc) {
    if (!world || !desc) return MPHYS_ERR_INVALID_ARG;
    try {
        mphys::ThemeBodyDesc d{};
        d.shape = toShapeType(desc->shape);
        d.x = desc->x;
        d.y = desc->y;
        d.th = desc->angle;
        d.width = desc->width;
        d.height = desc->height;
        d.radius = desc->radius;
        d.density = desc->density;
        d.friction = desc->friction;
        d.restitution = desc->restitution;
        d.tag = desc->tag;
        return static_cast<int32_t>(world->world.addBody(d));
    } catch (const std::bad_alloc&) {
        return MPHYS_ERR_ALLOC_FAILED;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_theme_body_count(const MphysThemeWorld* world) {
    if (!world) return 0;
    try {
        return static_cast<int32_t>(world->world.dynamicBodyCount());
    } catch (...) {
        return 0;
    }
}

MphysStatus mphys_theme_set_bounds(MphysThemeWorld* world, double width, double height) {
    if (!world || !std::isfinite(width) || !std::isfinite(height) || width <= 0.0 || height <= 0.0) {
        return MPHYS_ERR_INVALID_ARG;
    }
    try {
        world->world.setBounds(width, height);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

double mphys_theme_width(const MphysThemeWorld* world) {
    if (!world) return 0.0;
    return world->world.width();
}

double mphys_theme_height(const MphysThemeWorld* world) {
    if (!world) return 0.0;
    return world->world.height();
}

int32_t mphys_theme_add_avoidance(MphysThemeWorld* world, const MphysAvoidanceRegion* region) {
    if (!world || !region) return MPHYS_ERR_INVALID_ARG;
    try {
        mphys::ThemeAvoidanceRegion r{};
        r.cx = region->cx;
        r.cy = region->cy;
        r.halfW = region->half_w;
        r.halfH = region->half_h;
        r.cornerRadius = region->corner_radius;
        r.enabled = (region->enabled != 0);
        return static_cast<int32_t>(world->world.addAvoidanceRegion(r));
    } catch (const std::bad_alloc&) {
        return MPHYS_ERR_ALLOC_FAILED;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_theme_update_avoidance(MphysThemeWorld* world,
                                         int32_t region_id,
                                         double cx, double cy,
                                         double half_w, double half_h,
                                         double corner_radius) {
    if (!world) return MPHYS_ERR_INVALID_ARG;
    try {
        const bool ok = world->world.updateAvoidanceRegion(region_id, cx, cy, half_w, half_h, corner_radius);
        return ok ? MPHYS_OK : MPHYS_ERR_OUT_OF_RANGE;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_theme_set_avoidance_enabled(MphysThemeWorld* world,
                                              int32_t region_id,
                                              int32_t enabled) {
    if (!world) return MPHYS_ERR_INVALID_ARG;
    try {
        const bool ok = world->world.setAvoidanceEnabled(region_id, enabled != 0);
        return ok ? MPHYS_OK : MPHYS_ERR_OUT_OF_RANGE;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_theme_avoidance_count(const MphysThemeWorld* world) {
    if (!world) return 0;
    return static_cast<int32_t>(world->world.avoidanceRegionCount());
}

MphysStatus mphys_theme_get_avoidance(const MphysThemeWorld* world,
                                      int32_t region_id,
                                      MphysAvoidanceRegion* out_region) {
    if (!world || !out_region) return MPHYS_ERR_INVALID_ARG;
    try {
        mphys::ThemeAvoidanceRegion r{};
        if (!world->world.getAvoidanceRegion(region_id, r)) {
            return MPHYS_ERR_OUT_OF_RANGE;
        }
        out_region->cx = r.cx;
        out_region->cy = r.cy;
        out_region->half_w = r.halfW;
        out_region->half_h = r.halfH;
        out_region->corner_radius = r.cornerRadius;
        out_region->enabled = r.enabled ? 1 : 0;
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_theme_set_tilt(MphysThemeWorld* world, double gx, double gy) {
    if (!world || !std::isfinite(gx) || !std::isfinite(gy)) return MPHYS_ERR_INVALID_ARG;
    try {
        world->world.setTiltInput(gx, gy);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_theme_get_gravity(const MphysThemeWorld* world,
                                    double* out_gx, double* out_gy) {
    if (!world || !out_gx || !out_gy) return MPHYS_ERR_INVALID_ARG;
    const mphys::Vec2 g = world->world.appliedGravity();
    *out_gx = g.x;
    *out_gy = g.y;
    return MPHYS_OK;
}

int32_t mphys_theme_feed_shake_accel(MphysThemeWorld* world, double ax, double ay) {
    if (!world || !std::isfinite(ax) || !std::isfinite(ay)) return MPHYS_ERR_INVALID_ARG;
    try {
        return world->world.feedShakeAccel(ax, ay) ? 1 : 0;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_theme_trigger_shake(MphysThemeWorld* world,
                                  double dir_x, double dir_y,
                                  double magnitude) {
    if (!world || !std::isfinite(dir_x) || !std::isfinite(dir_y) || !std::isfinite(magnitude)) {
        return MPHYS_ERR_INVALID_ARG;
    }
    try {
        return world->world.triggerShake(dir_x, dir_y, magnitude) ? 1 : 0;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_theme_begin_drag(MphysThemeWorld* world, double world_x, double world_y) {
    if (!world || !std::isfinite(world_x) || !std::isfinite(world_y)) return -1;
    try {
        return static_cast<int32_t>(world->world.beginDrag(world_x, world_y));
    } catch (...) {
        return -1;
    }
}

MphysStatus mphys_theme_move_drag(MphysThemeWorld* world,
                                  double world_x, double world_y,
                                  double dt) {
    if (!world || !std::isfinite(world_x) || !std::isfinite(world_y) || !std::isfinite(dt)) {
        return MPHYS_ERR_INVALID_ARG;
    }
    try {
        world->world.moveDrag(world_x, world_y, dt);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_theme_end_drag(MphysThemeWorld* world) {
    if (!world) return MPHYS_ERR_INVALID_ARG;
    try {
        world->world.endDrag();
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_theme_dragged_body_id(const MphysThemeWorld* world) {
    if (!world) return -1;
    return static_cast<int32_t>(world->world.draggedBodyId());
}

MphysStatus mphys_theme_apply_impulse(MphysThemeWorld* world,
                                      int32_t dynamic_id,
                                      double ix, double iy) {
    if (!world || !std::isfinite(ix) || !std::isfinite(iy)) return MPHYS_ERR_INVALID_ARG;
    if (dynamic_id < 0 || dynamic_id >= world->world.dynamicBodyCount()) {
        return MPHYS_ERR_OUT_OF_RANGE;
    }
    try {
        world->world.applyImpulse(dynamic_id, ix, iy);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_theme_set_callbacks(MphysThemeWorld* world,
                                      MphysThemeCallback on_all_asleep,
                                      MphysThemeCallback on_wake,
                                      void* user_data) {
    if (!world) return MPHYS_ERR_INVALID_ARG;
    try {
        world->world.setCallbacks(on_all_asleep, on_wake, user_data);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_theme_all_asleep(const MphysThemeWorld* world) {
    if (!world) return MPHYS_ERR_INVALID_ARG;
    return world->world.allAsleep() ? 1 : 0;
}

MphysStatus mphys_theme_wake_all(MphysThemeWorld* world) {
    if (!world) return MPHYS_ERR_INVALID_ARG;
    try {
        world->world.wakeAll();
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_theme_step(MphysThemeWorld* world, double dt) {
    if (!world || !std::isfinite(dt) || dt < 0.0) return MPHYS_ERR_INVALID_ARG;
    try {
        world->world.step(dt);
        ++world->stepCount;
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

uint64_t mphys_theme_step_count(const MphysThemeWorld* world) {
    if (!world) return 0;
    return world->stepCount;
}

MphysStatus mphys_theme_reset_step_count(MphysThemeWorld* world) {
    if (!world) return MPHYS_ERR_INVALID_ARG;
    world->stepCount = 0;
    return MPHYS_OK;
}

int32_t mphys_theme_read_transforms(const MphysThemeWorld* world,
                                    MphysThemeTransform* out_buf,
                                    int32_t max_count) {
    if (!world || !out_buf || max_count < 0) return MPHYS_ERR_INVALID_ARG;
    try {
        const int32_t total = static_cast<int32_t>(world->world.dynamicBodyCount());
        const int32_t n = (total < max_count) ? total : max_count;
        mphys::ThemeBodyTransform tmp{};
        for (int32_t i = 0; i < n; ++i) {
            if (!world->world.getBodyTransform(i, tmp)) {
                return MPHYS_ERR_INTERNAL;
            }
            out_buf[i].id = tmp.id;
            out_buf[i].shape = fromShapeType(tmp.shape);
            out_buf[i].x = tmp.x;
            out_buf[i].y = tmp.y;
            out_buf[i].angle = tmp.th;
            out_buf[i].hx = tmp.hx;
            out_buf[i].hy = tmp.hy;
            out_buf[i].radius = tmp.radius;
            out_buf[i].tag = tmp.tag;
            out_buf[i].sleeping = tmp.sleeping ? 1 : 0;
        }
        return n;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_theme_get_stats(const MphysThemeWorld* world,
                                  MphysThemeStepStats* out_stats) {
    if (!world || !out_stats) return MPHYS_ERR_INVALID_ARG;
    try {
        const mphys::ThemeStepStats s = world->world.computeStats();
        out_stats->max_penetration = s.maxPenetration;
        out_stats->awake_count = static_cast<int32_t>(s.awakeCount);
        out_stats->dynamic_count = static_cast<int32_t>(s.dynamicCount);
        out_stats->out_of_bounds_count = static_cast<int32_t>(s.outOfBoundsCount);
        out_stats->avoidance_overlap_count = static_cast<int32_t>(s.avoidanceOverlapCount);
        out_stats->all_asleep = s.allAsleep ? 1 : 0;
        out_stats->step_count = world->stepCount;
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

/* ============================================================================
 * UI Spring Set (A3) C ABI
 * ============================================================================ */

MphysSpringSet* mphys_spring_set_create(int32_t capacity) {
    if (capacity < 0) return nullptr;
    try {
        auto* set = new (std::nothrow) MphysSpringSet();
        if (!set) return nullptr;
        if (capacity > 0) {
            set->batch.reserve(static_cast<size_t>(capacity));
        }
        return set;
    } catch (...) {
        return nullptr;
    }
}

void mphys_spring_set_destroy(MphysSpringSet* set) {
    try {
        delete set;
    } catch (...) {
    }
}

int32_t mphys_spring_set_add(MphysSpringSet* set,
                             double response,
                             double damping_fraction,
                             double mass,
                             double initial_pos) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    try {
        mphys::UiSpring s(mphys::UiSpringParams::fromResponseDampingFraction(
            response, damping_fraction, mass));
        s.snapTo(initial_pos);
        return set->batch.add(s);
    } catch (const std::bad_alloc&) {
        return MPHYS_ERR_ALLOC_FAILED;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_spring_set_count(const MphysSpringSet* set) {
    if (!set) return 0;
    return static_cast<int32_t>(set->batch.size());
}

MphysStatus mphys_spring_set_params(MphysSpringSet* set, int32_t id,
                                    double response,
                                    double damping_fraction,
                                    double mass) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    if (id < 0 || static_cast<size_t>(id) >= set->batch.size()) return MPHYS_ERR_OUT_OF_RANGE;
    try {
        set->batch[static_cast<size_t>(id)].setParams(
            mphys::UiSpringParams::fromResponseDampingFraction(response, damping_fraction, mass));
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_spring_set_target(MphysSpringSet* set, int32_t id, double target) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    if (id < 0 || static_cast<size_t>(id) >= set->batch.size()) return MPHYS_ERR_OUT_OF_RANGE;
    try {
        set->batch[static_cast<size_t>(id)].setTarget(target);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_spring_set_velocity(MphysSpringSet* set, int32_t id, double velocity) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    if (id < 0 || static_cast<size_t>(id) >= set->batch.size()) return MPHYS_ERR_OUT_OF_RANGE;
    try {
        set->batch[static_cast<size_t>(id)].setVelocity(velocity);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_spring_retarget(MphysSpringSet* set, int32_t id,
                                  double target, double velocity) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    if (id < 0 || static_cast<size_t>(id) >= set->batch.size()) return MPHYS_ERR_OUT_OF_RANGE;
    try {
        set->batch[static_cast<size_t>(id)].retarget(target, velocity);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_spring_snap_to(MphysSpringSet* set, int32_t id, double position) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    if (id < 0 || static_cast<size_t>(id) >= set->batch.size()) return MPHYS_ERR_OUT_OF_RANGE;
    try {
        set->batch[static_cast<size_t>(id)].snapTo(position);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_spring_begin_tracking(MphysSpringSet* set, int32_t id) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    if (id < 0 || static_cast<size_t>(id) >= set->batch.size()) return MPHYS_ERR_OUT_OF_RANGE;
    try {
        set->batch[static_cast<size_t>(id)].beginTracking();
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_spring_track(MphysSpringSet* set, int32_t id,
                               double position, double dt) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    if (id < 0 || static_cast<size_t>(id) >= set->batch.size()) return MPHYS_ERR_OUT_OF_RANGE;
    try {
        set->batch[static_cast<size_t>(id)].track(position, dt);
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

MphysStatus mphys_spring_end_tracking(MphysSpringSet* set, int32_t id,
                                      double release_target,
                                      int32_t use_explicit_vel,
                                      double release_vel) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    if (id < 0 || static_cast<size_t>(id) >= set->batch.size()) return MPHYS_ERR_OUT_OF_RANGE;
    try {
        if (use_explicit_vel != 0) {
            set->batch[static_cast<size_t>(id)].endTracking(release_target, release_vel);
        } else {
            set->batch[static_cast<size_t>(id)].endTracking(release_target);
        }
        return MPHYS_OK;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_spring_set_step(MphysSpringSet* set, double dt) {
    if (!set || !std::isfinite(dt) || dt < 0.0) return MPHYS_ERR_INVALID_ARG;
    try {
        const int32_t active = set->batch.update(dt);
        ++set->stepCount;
        return active;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_spring_set_all_settled(const MphysSpringSet* set) {
    if (!set) return MPHYS_ERR_INVALID_ARG;
    try {
        return set->batch.allSettled() ? 1 : 0;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

uint64_t mphys_spring_set_step_count(const MphysSpringSet* set) {
    if (!set) return 0;
    return set->stepCount;
}

int32_t mphys_spring_set_read_positions(const MphysSpringSet* set,
                                        double* out_pos,
                                        int32_t max_count) {
    if (!set || !out_pos || max_count < 0) return MPHYS_ERR_INVALID_ARG;
    try {
        const int32_t total = static_cast<int32_t>(set->batch.size());
        const int32_t n = (total < max_count) ? total : max_count;
        for (int32_t i = 0; i < n; ++i) {
            out_pos[i] = set->batch[static_cast<size_t>(i)].position;
        }
        return n;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

int32_t mphys_spring_set_read_velocities(const MphysSpringSet* set,
                                         double* out_vel,
                                         int32_t max_count) {
    if (!set || !out_vel || max_count < 0) return MPHYS_ERR_INVALID_ARG;
    try {
        const int32_t total = static_cast<int32_t>(set->batch.size());
        const int32_t n = (total < max_count) ? total : max_count;
        for (int32_t i = 0; i < n; ++i) {
            out_vel[i] = set->batch[static_cast<size_t>(i)].velocity;
        }
        return n;
    } catch (...) {
        return MPHYS_ERR_INTERNAL;
    }
}

double mphys_spring_rubber_band(double offset, double dimension, double coefficient) {
    try {
        return mphys::uiSpringRubberBand(offset, dimension, coefficient);
    } catch (...) {
        return 0.0;
    }
}

} // extern "C"
