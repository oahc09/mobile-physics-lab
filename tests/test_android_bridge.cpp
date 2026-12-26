#include "mphys_ext/android_bridge/mphys_c_abi.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int gFailures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++gFailures;
    }
}

struct CallbackTracker {
    int sleepCount = 0;
    int wakeCount = 0;
};

void onAllAsleepCb(void* userData) {
    if (userData) {
        ++static_cast<CallbackTracker*>(userData)->sleepCount;
    }
}

void onWakeCb(void* userData) {
    if (userData) {
        ++static_cast<CallbackTracker*>(userData)->wakeCount;
    }
}

void testNullAndInvalidSafety() {
    mphys_theme_config_default(nullptr);
    mphys_theme_body_desc_default(nullptr);
    mphys_theme_destroy(nullptr);

    check(mphys_theme_reserve(nullptr, 10, 2) == MPHYS_ERR_INVALID_ARG, "null reserve");
    check(mphys_theme_add_body(nullptr, nullptr) == MPHYS_ERR_INVALID_ARG, "null add_body");
    check(mphys_theme_body_count(nullptr) == 0, "null body_count");
    check(mphys_theme_set_bounds(nullptr, 4.0, 6.0) == MPHYS_ERR_INVALID_ARG, "null set_bounds");
    check(mphys_theme_width(nullptr) == 0.0 && mphys_theme_height(nullptr) == 0.0, "null dims");
    check(mphys_theme_add_avoidance(nullptr, nullptr) == MPHYS_ERR_INVALID_ARG, "null add_avoidance");
    check(mphys_theme_update_avoidance(nullptr, 0, 0, 0, 1, 1, 0) == MPHYS_ERR_INVALID_ARG, "null update_avoidance");
    check(mphys_theme_set_avoidance_enabled(nullptr, 0, 1) == MPHYS_ERR_INVALID_ARG, "null set_avoidance_enabled");
    check(mphys_theme_avoidance_count(nullptr) == 0, "null avoidance_count");
    check(mphys_theme_get_avoidance(nullptr, 0, nullptr) == MPHYS_ERR_INVALID_ARG, "null get_avoidance");
    check(mphys_theme_set_tilt(nullptr, 0.0, -9.8) == MPHYS_ERR_INVALID_ARG, "null set_tilt");
    check(mphys_theme_get_gravity(nullptr, nullptr, nullptr) == MPHYS_ERR_INVALID_ARG, "null get_gravity");
    check(mphys_theme_feed_shake_accel(nullptr, 20.0, 0.0) == MPHYS_ERR_INVALID_ARG, "null feed_shake");
    check(mphys_theme_trigger_shake(nullptr, 1.0, 0.0, 10.0) == MPHYS_ERR_INVALID_ARG, "null trigger_shake");
    check(mphys_theme_begin_drag(nullptr, 0.0, 0.0) == -1, "null begin_drag");
    check(mphys_theme_move_drag(nullptr, 0.0, 0.0, 0.016) == MPHYS_ERR_INVALID_ARG, "null move_drag");
    check(mphys_theme_end_drag(nullptr) == MPHYS_ERR_INVALID_ARG, "null end_drag");
    check(mphys_theme_dragged_body_id(nullptr) == -1, "null dragged_body_id");
    check(mphys_theme_apply_impulse(nullptr, 0, 1.0, 0.0) == MPHYS_ERR_INVALID_ARG, "null apply_impulse");
    check(mphys_theme_set_callbacks(nullptr, nullptr, nullptr, nullptr) == MPHYS_ERR_INVALID_ARG, "null set_callbacks");
    check(mphys_theme_all_asleep(nullptr) == MPHYS_ERR_INVALID_ARG, "null all_asleep");
    check(mphys_theme_wake_all(nullptr) == MPHYS_ERR_INVALID_ARG, "null wake_all");
    check(mphys_theme_step(nullptr, 1.0 / 60.0) == MPHYS_ERR_INVALID_ARG, "null step");
    check(mphys_theme_step_count(nullptr) == 0, "null step_count");
    check(mphys_theme_reset_step_count(nullptr) == MPHYS_ERR_INVALID_ARG, "null reset_step_count");
    check(mphys_theme_read_transforms(nullptr, nullptr, 0) == MPHYS_ERR_INVALID_ARG, "null read_transforms");
    check(mphys_theme_get_stats(nullptr, nullptr) == MPHYS_ERR_INVALID_ARG, "null get_stats");

    // Spring null safety
    check(mphys_spring_set_create(-1) == nullptr, "negative spring capacity");
    mphys_spring_set_destroy(nullptr);
    check(mphys_spring_set_add(nullptr, 0.4, 0.8, 1.0, 0.0) == MPHYS_ERR_INVALID_ARG, "null spring add");
    check(mphys_spring_set_count(nullptr) == 0, "null spring count");
    check(mphys_spring_set_target(nullptr, 0, 1.0) == MPHYS_ERR_INVALID_ARG, "null spring target");
    check(mphys_spring_set_step(nullptr, 0.016) == MPHYS_ERR_INVALID_ARG, "null spring step");
    check(mphys_spring_set_all_settled(nullptr) == MPHYS_ERR_INVALID_ARG, "null spring all_settled");
    check(mphys_spring_set_step_count(nullptr) == 0, "null spring step_count");
    check(mphys_spring_set_read_positions(nullptr, nullptr, 0) == MPHYS_ERR_INVALID_ARG, "null spring read_pos");
    check(mphys_spring_set_read_velocities(nullptr, nullptr, 0) == MPHYS_ERR_INVALID_ARG, "null spring read_vel");

    // Invalid args on live handle
    MphysThemeWorld* w = mphys_theme_create(nullptr);
    check(w != nullptr, "default theme create");
    check(mphys_theme_step(w, -0.01) == MPHYS_ERR_INVALID_ARG, "negative dt rejected");
    check(mphys_theme_step(w, NAN) == MPHYS_ERR_INVALID_ARG, "NaN dt rejected");
    check(mphys_theme_set_bounds(w, -1.0, 5.0) == MPHYS_ERR_INVALID_ARG, "negative bounds rejected");
    check(mphys_theme_apply_impulse(w, 99, 1.0, 0.0) == MPHYS_ERR_OUT_OF_RANGE, "oob impulse rejected");
    check(mphys_theme_update_avoidance(w, 0, 0, 0, 1, 1, 0) == MPHYS_ERR_OUT_OF_RANGE, "oob avoidance rejected");
    mphys_theme_destroy(w);
}

void testThemeLifecycleInputsSnapshotsAndCallbacks() {
    MphysThemeConfig cfg;
    mphys_theme_config_default(&cfg);
    cfg.width = 3.6;
    cfg.height = 6.4;

    MphysThemeWorld* w = mphys_theme_create(&cfg);
    check(w != nullptr, "create theme world");
    check(mphys_theme_reserve(w, 32, 4) == MPHYS_OK, "reserve");

    CallbackTracker tracker;
    check(mphys_theme_set_callbacks(w, onAllAsleepCb, onWakeCb, &tracker) == MPHYS_OK, "set_callbacks");

    // Add avoidance region (clock at top)
    MphysAvoidanceRegion clockRegion{0.0, 2.0, 1.1, 0.42, 0.14, 1};
    const int32_t clockId = mphys_theme_add_avoidance(w, &clockRegion);
    check(clockId == 0, "add clock avoidance");
    check(mphys_theme_avoidance_count(w) == 1, "avoidance count == 1");
    MphysAvoidanceRegion readBack{};
    check(mphys_theme_get_avoidance(w, clockId, &readBack) == MPHYS_OK, "get_avoidance");
    check(std::fabs(readBack.cy - 2.0) < 1e-9 && readBack.enabled == 1, "avoidance readback matches");

    // Add mixed shapes
    MphysThemeBodyDesc desc;
    for (int i = 0; i < 12; ++i) {
        mphys_theme_body_desc_default(&desc);
        desc.shape = i % 3; // Box, Circle, RoundedRect
        desc.x = -1.1 + (i % 4) * 0.72;
        desc.y = -2.0 + (i / 4) * 0.65;
        desc.width = 0.44;
        desc.height = 0.44;
        desc.radius = (desc.shape == MPHYS_SHAPE_CIRCLE) ? 0.22 : 0.08;
        desc.tag = static_cast<uint32_t>(100 + i);
        const int32_t id = mphys_theme_add_body(w, &desc);
        check(id == i, "add_body sequential id");
    }
    check(mphys_theme_body_count(w) == 12, "body count == 12");

    // Step until all bodies settle and sleep
    const double dt = 1.0 / 60.0;
    bool slept = false;
    for (int i = 0; i < 360; ++i) {
        check(mphys_theme_step(w, dt) == MPHYS_OK, "step ok");
        if (mphys_theme_all_asleep(w) == 1) {
            slept = true;
            break;
        }
    }
    check(slept, "12 bodies settle into allAsleep");
    check(tracker.sleepCount >= 1, "on_all_asleep callback fired");
    const uint64_t stepsAtSleep = mphys_theme_step_count(w);
    check(stepsAtSleep > 0 && stepsAtSleep <= 360, "step_count tracks stepped frames");

    // Snapshot accuracy + truncation check
    MphysThemeTransform partial[5];
    check(mphys_theme_read_transforms(w, partial, 5) == 5, "partial read_transforms returns 5");

    std::vector<MphysThemeTransform> xforms(12);
    const int32_t written = mphys_theme_read_transforms(w, xforms.data(), 12);
    check(written == 12, "full read_transforms returns 12");
    for (int i = 0; i < 12; ++i) {
        check(xforms[i].id == i, "transform id matches");
        check(xforms[i].shape == (i % 3), "transform shape matches");
        check(xforms[i].tag == static_cast<uint32_t>(100 + i), "transform tag matches");
        check(xforms[i].sleeping == 1, "transform sleeping == 1 when allAsleep");
        check(std::isfinite(xforms[i].x) && std::isfinite(xforms[i].y), "transform finite");
    }

    // Wake via shake
    const int prevWake = tracker.wakeCount;
    const int32_t shook = mphys_theme_trigger_shake(w, 1.0, 0.5, 22.0);
    check(shook == 1, "trigger_shake fires");
    check(mphys_theme_all_asleep(w) == 0, "shake wakes world");
    check(tracker.wakeCount > prevWake, "on_wake callback fired on shake");
    check(mphys_theme_step(w, dt) == MPHYS_OK, "step after shake");

    // Tilt gravity input
    for (int i = 0; i < 15; ++i) {
        check(mphys_theme_set_tilt(w, 8.0, -4.0) == MPHYS_OK, "set_tilt");
    }
    double gx = 0.0, gy = 0.0;
    check(mphys_theme_get_gravity(w, &gx, &gy) == MPHYS_OK, "get_gravity");
    check(gx > 2.0, "gravity tilted toward +x");

    // Drag & fling on body 0
    MphysThemeTransform b0[12];
    mphys_theme_read_transforms(w, b0, 12);
    const int32_t dragged = mphys_theme_begin_drag(w, b0[0].x, b0[0].y);
    check(dragged >= 0, "begin_drag picks body");
    check(mphys_theme_dragged_body_id(w) == dragged, "dragged_body_id matches");
    check(mphys_theme_move_drag(w, b0[0].x + 0.3, b0[0].y + 0.4, dt) == MPHYS_OK, "move_drag");
    check(mphys_theme_step(w, dt) == MPHYS_OK, "step while dragging");
    check(mphys_theme_end_drag(w) == MPHYS_OK, "end_drag");
    check(mphys_theme_dragged_body_id(w) == -1, "dragged_body_id reset");

    // Update avoidance & bounds
    check(mphys_theme_update_avoidance(w, clockId, 0.0, 1.8, 1.0, 0.38, 0.12) == MPHYS_OK, "update_avoidance");
    check(mphys_theme_set_avoidance_enabled(w, clockId, 0) == MPHYS_OK, "disable avoidance");
    check(mphys_theme_set_bounds(w, 4.0, 7.0) == MPHYS_OK, "set_bounds");
    check(std::fabs(mphys_theme_width(w) - 4.0) < 1e-9, "width updated");
    check(std::fabs(mphys_theme_height(w) - 7.0) < 1e-9, "height updated");

    MphysThemeStepStats stats{};
    check(mphys_theme_get_stats(w, &stats) == MPHYS_OK, "get_stats");
    check(stats.dynamic_count == 12, "stats dynamic_count == 12");
    check(stats.step_count == mphys_theme_step_count(w), "stats step_count matches");

    check(mphys_theme_reset_step_count(w) == MPHYS_OK, "reset_step_count");
    check(mphys_theme_step_count(w) == 0, "step_count == 0 after reset");

    mphys_theme_destroy(w);
}

void testSpringSetCAbi() {
    MphysSpringSet* set = mphys_spring_set_create(8);
    check(set != nullptr, "create spring set");

    const int32_t s0 = mphys_spring_set_add(set, 0.35, 0.85, 1.0, 0.0);
    const int32_t s1 = mphys_spring_set_add(set, 0.25, 1.0, 1.0, 10.0);
    check(s0 == 0 && s1 == 1 && mphys_spring_set_count(set) == 2, "add 2 springs");
    check(mphys_spring_set_all_settled(set) == 1, "initially settled");

    // Target s0 -> 1.0, step partway, then interrupt to 0.2 and verify velocity/position continuity
    check(mphys_spring_set_target(set, s0, 1.0) == MPHYS_OK, "set_target");
    check(mphys_spring_set_all_settled(set) == 0, "unsettled after set_target");

    const double dt = 1.0 / 60.0;
    for (int i = 0; i < 6; ++i) {
        check(mphys_spring_set_step(set, dt) >= 0, "spring step");
    }
    double posBefore[2]{}, velBefore[2]{};
    check(mphys_spring_set_read_positions(set, posBefore, 2) == 2, "read_positions");
    check(mphys_spring_set_read_velocities(set, velBefore, 2) == 2, "read_velocities");
    check(velBefore[0] > 0.0, "spring moving toward target");

    // Interrupt target without jumping position or velocity
    check(mphys_spring_set_target(set, s0, 0.2) == MPHYS_OK, "interrupt set_target");
    double posAfter[2]{}, velAfter[2]{};
    mphys_spring_set_read_positions(set, posAfter, 2);
    mphys_spring_set_read_velocities(set, velAfter, 2);
    check(std::fabs(posAfter[0] - posBefore[0]) < 1e-12, "interrupt position continuous");
    check(std::fabs(velAfter[0] - velBefore[0]) < 1e-12, "interrupt velocity continuous");

    // Tracking + release
    check(mphys_spring_begin_tracking(set, s1) == MPHYS_OK, "begin_tracking");
    check(mphys_spring_track(set, s1, 12.0, dt) == MPHYS_OK, "track");
    check(mphys_spring_end_tracking(set, s1, 10.0, 1, 5.0) == MPHYS_OK, "end_tracking");

    // Step until all settled
    for (int i = 0; i < 300; ++i) {
        if (mphys_spring_set_step(set, dt) == 0) break;
    }
    check(mphys_spring_set_all_settled(set) == 1, "springs settle");
    check(mphys_spring_set_step_count(set) > 6, "spring step_count incremented");

    const double rb = mphys_spring_rubber_band(100.0, 500.0, 0.55);
    check(rb > 0.0 && rb < 100.0, "rubber_band diminishes offset");

    mphys_spring_set_destroy(set);
}

void testRepeatedCreateDestroy500Cycles() {
    // Stress lifecycle for leak detection under ASan/UBSan.
    MphysThemeConfig cfg;
    mphys_theme_config_default(&cfg);
    MphysThemeTransform buf[24];
    double springPos[4];

    for (int cycle = 0; cycle < 500; ++cycle) {
        MphysThemeWorld* w = mphys_theme_create(&cfg);
        check(w != nullptr, "cycle create world");
        mphys_theme_reserve(w, 20, 2);

        MphysAvoidanceRegion av{0.0, 2.0, 0.9, 0.3, 0.08, 1};
        mphys_theme_add_avoidance(w, &av);

        MphysThemeBodyDesc d;
        for (int i = 0; i < 16; ++i) {
            mphys_theme_body_desc_default(&d);
            d.shape = i % 3;
            d.x = -1.0 + (i % 4) * 0.65;
            d.y = -1.5 + (i / 4) * 0.6;
            d.tag = static_cast<uint32_t>(i);
            mphys_theme_add_body(w, &d);
        }
        mphys_theme_step(w, 1.0 / 60.0);
        mphys_theme_read_transforms(w, buf, 24);
        mphys_theme_destroy(w);

        MphysSpringSet* s = mphys_spring_set_create(4);
        check(s != nullptr, "cycle create spring set");
        const int32_t id = mphys_spring_set_add(s, 0.3, 0.8, 1.0, 0.0);
        mphys_spring_set_target(s, id, 1.0);
        mphys_spring_set_step(s, 1.0 / 60.0);
        mphys_spring_set_read_positions(s, springPos, 4);
        mphys_spring_set_destroy(s);
    }
}

} // namespace

int main() {
    testNullAndInvalidSafety();
    testThemeLifecycleInputsSnapshotsAndCallbacks();
    testSpringSetCAbi();
    testRepeatedCreateDestroy500Cycles();

    if (gFailures == 0) {
        std::printf("[PASS] test_android_bridge: all C ABI checks + 500 create/destroy cycles passed.\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_android_bridge: %d failure(s).\n", gFailures);
    return 1;
}
