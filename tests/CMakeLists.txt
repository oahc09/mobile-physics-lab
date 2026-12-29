# Automated unit tests & regression (core algorithms + extension / sample contracts)

function(add_mphys_test target_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name} PRIVATE mphys)
    if(NOT MSVC)
        target_compile_options(${target_name} PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME ${target_name} COMMAND ${target_name})
endfunction()

add_mphys_test(test_integrators       test_integrators.cpp)
add_mphys_test(test_collision         test_collision.cpp)
add_mphys_test(test_solvers           test_solvers.cpp)
add_mphys_test(test_cloth             test_cloth.cpp)
add_mphys_test(test_neon              test_neon.cpp)
add_mphys_test(test_3d                test_3d.cpp)
add_mphys_test(test_broadphase_sched  test_broadphase_sched.cpp)
add_mphys_test(test_softbody_cosserat test_softbody_cosserat.cpp)
add_mphys_test(test_fluids_mpm        test_fluids_mpm.cpp)
add_mphys_test(test_showreel_physics  test_showreel_physics.cpp)
add_mphys_test(test_aero_grass        test_aero_grass.cpp)
add_mphys_test(test_falling_leaf      test_falling_leaf.cpp)
add_mphys_test(test_vehicle_fracture  test_vehicle_fracture.cpp)
add_mphys_test(test_timestep_budget   test_timestep_budget.cpp)

# glTF extension contract
if(TARGET mphys_ext_gltf)
    add_executable(test_gltf_asset test_gltf_asset.cpp)
    target_link_libraries(test_gltf_asset PRIVATE mphys_ext_gltf mphys)
    target_compile_definitions(test_gltf_asset PRIVATE MPHYS_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets/models")
    if(NOT MSVC)
        target_compile_options(test_gltf_asset PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME test_gltf_asset COMMAND test_gltf_asset)
endif()

# Pure-data UI parameter panel contract (links ONLY sample scenes; no SDL3/ImGui window)
if(TARGET mphys_sample_scenes)
    add_executable(test_ui_panel test_ui_panel.cpp)
    target_link_libraries(test_ui_panel PRIVATE mphys_sample_scenes)
    if(NOT MSVC)
        target_compile_options(test_ui_panel PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME test_ui_panel COMMAND test_ui_panel)
endif()

# Mobile VAT baker/exporter extension contract
if(TARGET mphys_ext_vat)
    add_executable(test_vat_export test_vat_export.cpp)
    target_link_libraries(test_vat_export PRIVATE mphys_ext_vat mphys)
    if(NOT MSVC)
        target_compile_options(test_vat_export PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME test_vat_export COMMAND test_vat_export)
endif()

# Sim-in-the-Loop Physics Gym contract (JSON lite + 6 headless rollout scenes)
if(TARGET mphys_ext_gym)
    add_executable(test_physics_gym test_physics_gym.cpp)
    target_link_libraries(test_physics_gym PRIVATE mphys_ext_gym mphys)
    target_compile_definitions(test_physics_gym PRIVATE MPHYS_GYM_CONFIG_DIR="${CMAKE_SOURCE_DIR}/samples/physics_gym/configs")
    if(NOT MSVC)
        target_compile_options(test_physics_gym PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME test_physics_gym COMMAND test_physics_gym)
endif()

add_mphys_test(test_sdf_scene test_sdf_scene.cpp)

if(TARGET mphys_ext_vat)
    add_executable(test_curve_vat test_curve_vat.cpp)
    target_link_libraries(test_curve_vat PRIVATE mphys_ext_vat mphys)
    if(NOT MSVC)
        target_compile_options(test_curve_vat PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME test_curve_vat COMMAND test_curve_vat)
endif()

add_mphys_test(test_ocean_gerstner test_ocean_gerstner.cpp)

add_mphys_test(test_rigid2d_core test_rigid2d_core.cpp)
add_mphys_test(test_theme_rigid2d test_theme_rigid2d.cpp)
add_mphys_test(test_ui_spring        test_ui_spring.cpp)
add_mphys_test(test_theme_3d         test_theme_3d.cpp)

# Pure C ABI Android bridge contract (theme_rigid2d + ui_spring)
if(TARGET mphys_android_bridge_c)
    add_executable(test_android_bridge test_android_bridge.cpp)
    target_link_libraries(test_android_bridge PRIVATE mphys_android_bridge_c)
    if(NOT MSVC)
        target_compile_options(test_android_bridge PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME test_android_bridge COMMAND test_android_bridge)
endif()

add_mphys_test(test_breakable_joints test_breakable_joints.cpp)
add_mphys_test(test_bond_fracture    test_bond_fracture.cpp)

add_mphys_test(test_physics_events test_physics_events.cpp)

if(TARGET mphys_ext_gym)
    add_executable(test_cloth_scarf test_cloth_scarf.cpp)
    target_link_libraries(test_cloth_scarf PRIVATE mphys_ext_gym mphys)
    if(NOT MSVC)
        target_compile_options(test_cloth_scarf PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME test_cloth_scarf COMMAND test_cloth_scarf)
endif()

# B3 dense cloth 16-bit VAT + 3-tier LOD
if(TARGET mphys_ext_vat)
    add_executable(test_cloth_vat_tiers test_cloth_vat_tiers.cpp)
    target_link_libraries(test_cloth_vat_tiers PRIVATE mphys_ext_vat mphys)
    if(NOT MSVC)
        target_compile_options(test_cloth_vat_tiers PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME test_cloth_vat_tiers COMMAND test_cloth_vat_tiers)
endif()
add_mphys_test(test_metaball2d       test_metaball2d.cpp)
# Declarative JSON theme schema contract (C2)
if(TARGET mphys_ext_theme_schema)
    add_executable(test_theme_schema test_theme_schema.cpp)
    target_link_libraries(test_theme_schema PRIVATE mphys_ext_theme_schema mphys)
    target_compile_definitions(test_theme_schema PRIVATE MPHYS_THEME_SAMPLE_DIR="${CMAKE_SOURCE_DIR}/samples/themes")
    if(NOT MSVC)
        target_compile_options(test_theme_schema PRIVATE -O2 -Wall -Wextra)
    endif()
    add_test(NAME test_theme_schema COMMAND test_theme_schema)
endif()

if(TARGET mphys_ext_gym)
    add_executable(test_physics_gym_agent test_physics_gym_agent.cpp)
    target_link_libraries(test_physics_gym_agent PRIVATE mphys_ext_gym mphys)
    target_compile_definitions(test_physics_gym_agent PRIVATE
        MPHYS_GYM_BIN="$<TARGET_FILE:physics_gym>"
        MPHYS_REPO_DIR="${CMAKE_SOURCE_DIR}")
    if(NOT MSVC)
        target_compile_options(test_physics_gym_agent PRIVATE -O2 -Wall -Wextra)
    endif()
    add_dependencies(test_physics_gym_agent physics_gym)
    add_test(NAME test_physics_gym_agent COMMAND test_physics_gym_agent)
endif()

if(TARGET mphys_ext_gym)
    add_executable(test_physics_gym_v2 test_physics_gym_v2.cpp)
    target_link_libraries(test_physics_gym_v2 PRIVATE mphys_ext_gym mphys)
    target_compile_definitions(test_physics_gym_v2 PRIVATE
        MPHYS_GYM_BIN="$<TARGET_FILE:physics_gym>"
        MPHYS_GYM_EXAMPLES="${CMAKE_SOURCE_DIR}/extensions/gym/examples")
    if(NOT MSVC)
        target_compile_options(test_physics_gym_v2 PRIVATE -O2 -Wall -Wextra)
    endif()
    add_dependencies(test_physics_gym_v2 physics_gym)
    add_test(NAME test_physics_gym_v2 COMMAND test_physics_gym_v2)
endif()

# P1 cloth upgrade: tensionOnly, node-level LRA, entrainment / aerodynamic drag
add_mphys_test(test_cloth_lra_drag test_cloth_lra_drag.cpp)
add_mphys_test(test_physics_events_v2 test_physics_events_v2.cpp)

# Audit fixes: AVBD shape dispatch, 3D EPA fallback, 2D SAT containment, capsule axis push-out, NEON NaN checks
add_mphys_test(test_collision_audit_fixes test_collision_audit_fixes.cpp)

# Coupled interactive scenes: rigid-soft, fluid-solid, cloth contact, softbody recovery
add_mphys_test(test_coupled_scenes test_coupled_scenes.cpp)

# Mobile performance: SoA, NEON, scheduling, sleeping, arena allocation, physics LOD
add_mphys_test(test_mobile_perf test_mobile_perf.cpp)

# Mobile business cases: acrylic quicksand, squishy pet, ribbon & charm, rigid fling, water touch
add_mphys_test(test_business_cases test_business_cases.cpp)

# S1 banded direct XPBD solver for cloth yarns and 1D strands
add_mphys_test(test_banded_xpbd test_banded_xpbd.cpp)

# S3 Reynolds-dependent cylindrical fiber drag and shared wind field
add_mphys_test(test_fiber_drag test_fiber_drag.cpp)

# Physika P5: eigen-free fast screen + volume-preserving softbody plasticity
add_mphys_test(test_softbody_plasticity test_softbody_plasticity.cpp)
add_mphys_test(test_cloth_untangle test_cloth_untangle.cpp)
# M1 EA SEED PB-MPM 2D unified multi-material solver
add_mphys_test(test_pbmpm2d test_pbmpm2d.cpp)
# S4 dynamic heightfield exact raycast and particle CCD
add_mphys_test(test_heightfield_ccd test_heightfield_ccd.cpp)
add_mphys_test(test_bit_exact_snapshot test_bit_exact_snapshot.cpp)
# S6 zero-copy water surface/bed export views and CPU caustics operator
add_mphys_test(test_water_caustics test_water_caustics.cpp)
# S8 water-filled closed Neo-Hookean + TFT membrane, progressive rupture & PB-MPM handoff
add_mphys_test(test_water_balloon test_water_balloon.cpp)

# S10: Cross-arch bit-exact 4/8-lane SIMD primitives & branchless 4-lane batch SDF queries
add_mphys_test(test_det_simd test_det_simd.cpp)
if(NOT MSVC)
    set_source_files_properties(test_det_simd.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
# S15: bit-exact 4-lane transcendentals, discrete fBm wind and complex phase batch
add_mphys_test(test_det_transcendentals test_det_transcendentals.cpp)
if(NOT MSVC)
    set_source_files_properties(test_det_transcendentals.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# S11 Bingham yield-stress stick-slip solver and terrain-bent SDF
add_mphys_test(test_bingham_contact test_bingham_contact.cpp)

# S7: Fixed-scene kernel benchmark (0 steady-state allocs, 1T/2T/4T bit-exact determinism, CLI NDJSON)
add_executable(test_kernel_bench test_kernel_bench.cpp)
target_link_libraries(test_kernel_bench PRIVATE mphys)
target_compile_definitions(test_kernel_bench PRIVATE MPHYS_KERNEL_BENCH_BIN="$<TARGET_FILE:kernel_bench>")
if(NOT MSVC)
    target_compile_options(test_kernel_bench PRIVATE -O2 -Wall -Wextra)
endif()
add_dependencies(test_kernel_bench kernel_bench)
add_test(NAME test_kernel_bench COMMAND test_kernel_bench)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
    add_test(
        NAME test_pgo_check_script
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_SOURCE_DIR}/scripts -p test_pgo_check.py -v
    )
    add_test(
        NAME test_bench_script
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_SOURCE_DIR}/scripts -p test_bench.py -v
    )
endif()

# S12: guided decaying-chunk scheduler + rounding-boundary fallback SIMD
add_mphys_test(test_guided_scheduler test_guided_scheduler.cpp)
# S13 opt-in cloth weave UV and two-pass orthogonal tangent export
add_mphys_test(test_cloth_weave test_cloth_weave.cpp)
if(Python3_FOUND)
    add_test(
        NAME test_review_sheet
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_SOURCE_DIR}/scripts -p test_review_sheet.py -v
    )
endif()
add_mphys_test(test_leaf_simd_film    test_leaf_simd_film.cpp)

# S16 Tessendorf choppy waves + Jacobian spray seeds, cloth thin-shell rim
add_mphys_test(test_sea_thinshell test_sea_thinshell.cpp)
# S14: 4-wide parallel BVH4, zero-alloc refit and exact ray-capsule
add_mphys_test(test_bvh4 test_bvh4.cpp)
if(NOT MSVC)
    set_source_files_properties(test_bvh4.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# F1 dual-resolution 3D Eulerian fire / smoke solver
add_mphys_test(test_dual_res_gas test_dual_res_gas.cpp)
if(NOT MSVC)
    set_source_files_properties(test_dual_res_gas.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
