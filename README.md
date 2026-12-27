# Mobile Physics Simulation Theory Verification (C++17)

面向移动端物理仿真的 **零第三方依赖 C++17 完整理论验证、ARM NEON SIMD 向量化、2D/3D 柔体流体与解耦 SDL3 可视化工程**。  
工程已实现《移动端物理仿真：核心算法与理论体系》全书全部核心算法模块，通过可编译、可复现的模块化代码与 `ctest` 自动化断言（**40 套独立 `ctest` 测试、`physics_verify` 87 项定量断言**，含 4 个分镜前沿物理模块、4 个业务补齐物理模块、移动端 VAT 顶点动画贴图烘焙、glTF 2.0 资产解析与 Dear ImGui 参数契约测试），在 PC Linux 与 Android NDK `arm64-v8a` 均零警告编译验证通过。

## 全书算法 100% 覆盖对照表

| 章节 | 核心算法模块 | 核心源码（零依赖 `libmphys.a`） | 自动化测试（`ctest`） | SDL3 可视化场景 |
| --- | --- | --- | --- | --- |
| 第 2 章 | 显式欧拉 / 辛欧拉 / 隐式后向欧拉 | `integrators.hpp/.cpp` | `test_integrators` (6/6) | — |
| 第 3 章 | 2D/3D 刚体、四元数、PGS / TGS / XPBD / AVBD | `rigid_body.hpp/.cpp`, `solvers.hpp/.cpp`, `rigid3d.hpp/.cpp` | `test_solvers` (7/7), `test_3d` (9/9) | Scene 1, 2, 4 |
| 互动主题 A1–A2 | 2D 混合形状（Box/Circle/RoundedRect）、动态重力、2D 岛屿休眠、零分配 1D SAP 宽相与互动主题刚体世界（倾斜/摇晃/拖甩/避让） | `rigid_body.hpp/.cpp`, `solvers.hpp/.cpp`, `theme_rigid2d.hpp/.cpp` | `test_rigid2d_core` (6/6), `test_theme_rigid2d` (4/4), `test_physics_gym` (20/20) | Scene 23 (`theme_rigid2d`) |
| 第 4.1 节 | 宽相：Dynamic BVH (SAH)、Sweep-and-Prune、Spatial Hash | `broadphase.hpp/.cpp` | `test_broadphase_sched` (8/8) | Scene 6 |
| 第 4.2–4.3 节 | 2D/3D GJK+EPA、SAT、3D CCD (Conservative Advancement)、Box-Box Sutherland-Hodgman 4 点裁剪 | `collision.hpp/.cpp`, `collision3d.hpp/.cpp` | `test_collision` (8/8), `test_broadphase_sched` | Scene 6 |
| 第 5.1 & 5.5 节 | 2D/3D 布料 XPBD + LRA + 胶囊体代理 + 空间哈希自碰撞 | `cloth.hpp/.cpp`, `cloth3d.hpp/.cpp` | `test_cloth` (4/4), `test_3d`, `test_softbody_cosserat` | Scene 3, 5 |
| P1 布料升级 | 只抗拉 XPBD 距离约束（`tensionOnly`）、节点级长程附着（LRA）、风场裹挟与气动阻力（默认关闭，关闭时与旧路径逐位一致） | `cloth3d.hpp`, `cloth3d_p1.cpp` | `test_cloth_lra_drag` | — |
| 第 5.2–5.3 节 | Projective Dynamics (Cholesky Local-Global)、XPBD & VBD 3D 四面体软体（3×3 牛顿 + 图着色） | `softbody.hpp/.cpp` | `test_softbody_cosserat` (6/6) | Scene 7 |
| 第 5.4 节 | XPBD Cosserat 杆（四元数局部标架 + Darboux 弯曲-扭转耦合） | `cosserat.hpp/.cpp` | `test_softbody_cosserat` (6/6) | Scene 7 |
| 第 6.1–6.2 节 | 2D 流体：PBF (Poly6/Spiky/XSPH/Vorticity)、WCSPH (Tait EOS)、DFSPH (常密度+无散速度) | `fluid.hpp/.cpp` | `test_fluids_mpm` (5/5) | Scene 8 |
| 第 6.3 节 | 2D MLS-MPM（二次 B 样条 + APIC + Neo-Hookean + 可选塑性 SVD 截断） | `mpm.hpp/.cpp` | `test_fluids_mpm` (5/5) | Scene 8 |
| 第 6.4 节 | 2D 浅水高度场（Rusanov 守恒有限体积）+ 2D 半拉格朗日交互地面雾 | `shallow_water.hpp/.cpp` | `test_fluids_mpm` (5/5) | Scene 9 |
| 第 7–8 章 | SoA 内存布局 + 12 色图着色 + ARM64 NEON 4-wide 内核 | `simd_neon.hpp/.cpp` | `test_neon` (3/3) | Scene 5 |
| 第 9 章 | 岛屿划分（BFS/并查集）、整岛休眠与撞击唤醒、纯 C++17 `JobPool` 多核任务池 | `scheduling.hpp/.cpp` | `test_broadphase_sched` (8/8) | Scene 6 |
| 分镜扩展 1 | 3D 无散 Curl-Noise 平流 + 256-Case Marching Cubes 等值面重建 | `isosurface.hpp/.cpp` | `test_showreel_physics` (7/7) | Scene 14 |
| 分镜扩展 2 | 3D MAC 交错网格 PIC/FLIP 水浪 + Red-Black SOR + Spray/Foam 副粒子 | `flip3d.hpp/.cpp` | `test_showreel_physics` (7/7) | Scene 15 |
| 分镜扩展 3 | 阶梯山谷高度场瀑布粒子碰撞 + `InteractiveFog2D` 潭面水雾耦合 | `waterfall.hpp/.cpp` | `test_showreel_physics` (7/7) | Scene 16 |
| 分镜扩展 4 | Akinci 2013 Cohesion + Curvature 表面张力 + 固液壁面附着力 SPH | `droplet_sph.hpp/.cpp` | `test_showreel_physics` (7/7) | Scene 17 |
| 移动端离线管线 | `extensions/vat/` 移动端 VAT 顶点动画贴图烘焙（RGBA8 高低双字节 + JSON） | `mphys_ext_vat` (`MPHYS_BUILD_EXT_VAT`) | `test_vat_export` (3/3) | — |
| 业务补齐 1 | 3D 攻角-速度耦合多翼面滑翔翼空气动力学 + 热上升气流 | `aerodynamics.hpp/.cpp` | `test_aero_grass` (5/5) | Scene 18 |
| 业务补齐 2 | 2D 局部力场草地角度弹簧弯曲 + 移动角色尾迹 + 行进风波 | `grass_field.hpp/.cpp` | `test_aero_grass` (5/5) | Scene 19 |
| 业务补齐 3 | 480Hz（8 子步）4 轮射线车辆悬挂 + 防倾杆 + 饱和轮胎摩擦 | `vehicle_suspension.hpp/.cpp` | `test_vehicle_fracture` (4/4) | Scene 20 |
| 业务补齐 4 | 离线预破碎（体积守恒 + 内外双材质/UV）+ 简化凸包代理 + 多级嵌套 Cluster 冲量解绑 | `fracture.hpp/.cpp` | `test_vehicle_fracture` (4/4) | Scene 21 |
| P2 平衡断裂 | 截面内力 + 扭矩联合屈服判据（2D 3-DoF / 3D 6-DoF）与连通图局部静力平衡求解（树链叶凝聚 + 环状核心块 LDL^T 缓存） | `bond_fracture.hpp/.cpp` | `test_bond_fracture` | — |
| P3 事件流 | 标准化碰撞/开裂/碎裂事件字段、预分配环形缓冲、确定性种子次级发射点 | `physics_events.hpp/.cpp` | `test_physics_events`, `test_physics_events_v2` | — |
| 耦合交互场景 | 刚柔双向耦合、流固浮力与排水、布料多障碍接触、软体大变形恢复 | `coupled_scenes.hpp/.cpp`, `docs/research/coupled_interactive_scenes.md` | `test_coupled_scenes` (42/42) | Scene 24–27 |
| 移动端业务案例 | 亚克力流沙与重力感应液体、Q 弹宠物软糖、布料丝带与悬挂饰品、多刚体堆叠与拖甩、水滴浮力波浪与水面触控 | `business_cases.hpp/.cpp`, `docs/research/mobile_business_cases.md` | `test_business_cases` (87/87) | Scene 28–32 |
| P4 压力求解预研 | 稀疏多色平滑 + 多重网格压力求解基准与 Slang 接入评估（仅调研与独立 PoC，不改主干构建） | `docs/research/p4_multigrid_pressure_and_slang_eval.md`, `docs/research/poc_multigrid_pressure.cpp` | — | — |


## Physics Gym (Sim-in-the-Loop JSON CLI)

零 SDL3 / ImGui 依赖的无头确定性评估工具，供 CI、强化学习与 Agent 闭环调用：
- `extensions/gym/`：`mphys_ext_gym`（`mphys::ext_gym`），含零第三方依赖 JSON 解析/序列化 `json_lite` 与场景注册表、rollout 执行器 `physics_gym`。
- `samples/physics_gym/main.cpp`：命令行工具 `physics_gym`，开关 `MPHYS_BUILD_GYM`（默认 ON），Android NDK `arm64-v8a` 亦可交叉编译。

```bash
./build/physics_gym --list                                                   # 列出 13 个场景、参数 schema、默认值与指标
./build/physics_gym --config samples/physics_gym/configs/single_glider.json   # 单场景评估
./build/physics_gym --config samples/physics_gym/configs/sweep_vehicle_substeps.json  # 批量参数扫描
echo '{"scene":"rigid_stack_2d","params":{"solver":"pgs"}}' | ./build/physics_gym --stdin --compact
./build/physics_gym --config samples/physics_gym/configs/single_glider.json --out /tmp/report.json
# 多帧接触表 PNG（固定机位软件光栅，零 SDL3/ImGui）+ 逐帧 CSV 轨迹
./build/physics_gym --config samples/physics_gym/configs/render_stack3d_frames.json --render gym_out/render --csv gym_out/csv
./build/physics_gym --config samples/physics_gym/configs/render_mpm_contact.json --render gym_out/render
```

Agent 子命令（面向 Coding Agent 的粗粒度入口，旧开关行为不变；详见 `skills/mobile-physics-gym/SKILL.md`）：

```bash
./build/physics_gym doctor --json                                                   # 预检 gym / theme_schema / 示例主题，缺失即非零退出
./build/physics_gym inspect --theme samples/themes/lockscreen_badges.json           # 导出初始配置 + 初始审计诊断
./build/physics_gym run --theme samples/themes/lockscreen_badges.json --out-dir gym_out/lock   # metrics.json + 5 帧 contact_sheet.png + trajectory.csv
./build/physics_gym report --before gym_out/lock --after gym_out/lock_tuned --out gym_out/report.html   # 自包含 Before vs After 报告
./build/physics_gym guard --theme samples/themes/lockscreen_badges.json --candidates gym_out/cands --out-dir gym_out/guard --max-iters 5  # 审计优先、迭代上限、提前停止、防退化回退
```

```bash
./build/physics_gym --config samples/physics_gym/configs/sweep_new_scenes.json --compact   # 新场景 + 求解器扫描
```

返回码：`0` = 全部 `passed == true`；`2` = 存在 `passed == false`；`1` = 非法 JSON / 未知场景 / 非法参数（stdout 输出 `{"ok": false, "error": ..., "exit_code": 1}`）。

内置 13 个评估场景：

| 场景 | 可选求解器 | 关键指标 |
|---|---|---|
| `glider_aero` | — | 平均升阻比、高度、距离 |
| `grass_field` | — | 尾迹弯曲、恢复弯曲 |
| `vehicle_suspension` | — | 最大底盘高度、穿透、垂向加速度 |
| `nested_fracture` | — | 碎片数、体积误差、地面穿透 |
| `cloth_3d` | `enable_capsule` 0/1 | `min_capsule_clearance_m`（**全时段逐帧最小间隙**）、`final_capsule_clearance_m`、`worst_clearance_frame`、最大拉伸 |
| `rigid_stack_2d` | pgs / tgs / xpbd / avbd | `max_frame_penetration_m`、`tail_vel_variance`、`tail_sign_flips`、顶部下坠 |
| `fluid_sph` | pbf / wcsph / dfsph | 密度误差（末值/均值/最大）、最大速度、动能、稳定性 |
| `flip_3d` | `flip_ratio` | 散度衰减率、投影前后散度、粒子数、最大速度 |
| `mpm_2d` | — | 质量误差、网格质量误差、最大形变 \|det(F)-1\|、峰值动能 |
| `softbody_tet` | xpbd / vbd | `min_det_f`、体积守恒误差、质心高度 |
| `cosserat_rod` | — | 末端位姿、末端下垂、最大拉伸、弯曲角累计 |
| `rigid_stack_3d` | tgs / xpbd / avbd | `max_frame_penetration_m`、顶部漂移/倾角、末段抖动指标 |

说明：
- `rigid_stack_3d` 的 `solver: "pgs"` 会返回明确错误（退出码 1）：3D 核心求解器集合只有 TGS / XPBD / AVBD。
- 每个结果都带 `"low_score_warning"` 与 `"warnings": [...]`。当 `passed == true` 但 `score < 0.5` 时 `low_score_warning = true` 并给出说明；堆叠场景单帧最大穿透 > 0.05 m 时追加穿透告警；`cloth_3d` 中途穿透但末帧恢复时追加提示。
- `rigid_stack_2d` 默认阈值：全程最大穿透 ≥ 0.12 m 或顶部下坠 ≥ 0.8 m 判失败；默认 AVBD 穿透约 8.9 cm、下坠约 0.51 m，仍 `passed`，但 `score ≈ 0.053`，会触发 `low_score_warning` 与穿透告警。
- `--render <dir>`：每个配置输出 `<scene>_<index>_contact.png`，多帧拼接接触表，瓦片下标注帧号、实时指标与参数。配置字段 `"frames": [0, 30, 60, 120, 180, 240]` 指定采样帧（0 = 初始状态）；不传时按总帧数均匀采样 6 帧。
- `--csv <dir>` 或配置字段 `"csv_out": "<path>"`：输出逐帧 CSV 轨迹，首行为 `frame,time_s,...`。
- 渲染由 `extensions/gym/src/soft_raster.cpp` 实现：纯 C++17 离屏光栅、5×7 位图字体、stored-deflate PNG 编码（CRC32/Adler32），无任何第三方依赖。

接触表实测：
- `docs/vis/gym_contact_stack3d.png`：`rigid_stack_3d` XPBD，帧 0/30/60/120/180/240，可见 60 帧后逐渐倾斜并在 240 帧倒塌。
- `docs/vis/gym_contact_fluid_mpm.png`：`mpm_2d` 弹性块下落、触地压缩与回弹。

批量扫描输出样例（`sweep_vehicle_substeps.json`，退出码 2）：

```json
{
  "all_passed": false,
  "batch": true,
  "count": 2,
  "passed_count": 1,
  "results": [
    { "label": "480Hz (8 substeps)", "scene": "vehicle_suspension",
      "metrics": { "max_chassis_y_m": 1.1677, "max_vertical_accel": 234.986, "stable": true }, "passed": true },
    { "label": "60Hz (1 substep)", "scene": "vehicle_suspension",
      "metrics": { "max_chassis_y_m": 12.6533, "max_vertical_accel": 711.635, "stable": false }, "passed": false }
  ],
  "tool": "physics_gym"
}
```

### 固定步长与预算分级（GPC 2026 #14 P0）

- `include/mphys/timestep_budget.hpp` + `src/timestep_budget.cpp`（`libmphys.a`，零依赖）：
  - `FixedTimestepScheduler`：固定步长累加器、`maxSubstepsPerFrame` 上限、超出整步的时间计入 `droppedTimeS`、渲染插值权重 `alpha`、步数直方图与慢帧比例。
  - `blendVec3` / `blend`uat`（最短路径 nlerp）/ `blendPositions` / `blendPositionsSoA`。
  - `PhysicsBudgetController`：按距离与剩余预算连续降档 `Full -> ReducedSubsteps -> HalfRate -> SkinOnly`，并提供 `scheduleCloth` / `scheduleCosserat`。
- 验证：`include/mphys/verify_suites_m7.hpp` 与 `tests/test_timestep_budget.cpp`。
- `physics_gym` 第 13 个场景 `vrr_budget_cloth`，示例 `samples/physics_gym/configs/sweep_vrr_budget.json`，接触表 `docs/vis/gym_contact_vrr_budget.png`。

自动化测试：`tests/test_physics_gym.cpp`（`ctest` 中的 `test_physics_gym`）。

## 完整目录结构

```text
mobile-physics-cpp/
├── CMakeLists.txt                     # 精简顶层入口：统一编译开关 + add_subdirectory（CMake 3.16+, C++17, -O2 -Wall -Wextra）
├── README.md
├── include/mphys/
│   ├── math.hpp / math3d.hpp          # Vec2/Vec3/Mat3/Quat、世界惯性张量、NxN 高斯消元
│   ├── integrators.hpp                # [Ch2] 显式欧拉、辛欧拉、隐式后向欧拉
│   ├── collision.hpp / collision3d.hpp# [Ch4] 2D/3D GJK+EPA、3D CCD TOI、Box-Box 4 点裁剪
│   ├── broadphase.hpp                 # [Ch4.1] DynamicBVH (SAH)、SweepAndPrune3D、SpatialHash3D
│   ├── rigid_body.hpp / solvers.hpp   # [Ch3] 2D 刚体、PGS / TGS / XPBD / AVBD
│   ├── rigid3d.hpp                    # [Ch3] 3D 刚体 + 3D TGS / XPBD / AVBD
│   ├── cloth.hpp / cloth3d.hpp        # [Ch5] 2D/3D 布料 XPBD + LRA + 胶囊体 + 空间哈希自碰撞
│   ├── softbody.hpp                   # [Ch5.2-5.3] Projective Dynamics、XPBD & VBD 3D 四面体软体
│   ├── cosserat.hpp                   # [Ch5.4] Cosserat 杆（四元数标架 + Darboux 弯曲扭转）
│   ├── fluid.hpp                      # [Ch6.1-6.2] PBF、WCSPH、DFSPH 2D 流体
│   ├── mpm.hpp                        # [Ch6.3] 2D MLS-MPM (APIC + Neo-Hookean + 塑性)
│   ├── shallow_water.hpp              # [Ch6.4] 2D 浅水高度场 + 2D 交互地面雾
│   ├── simd_neon.hpp                  # [Ch7-8] SoA + ARM64 NEON 4-wide 批量内核
│   ├── scheduling.hpp                 # [Ch9] Island Builder、整岛休眠、C++17 JobPool
│   ├── test_framework.hpp             # 零依赖 PASS/FAIL 断言与格式化工具
│   └── verify_suites*.hpp             # 全部 15 套理论验证（87 项断言）
├── src/                               # 1. 核心静态库 libmphys.a 实现 + physics_verify 入口（100% 零第三方依赖）
├── extensions/                        # 2. 可复用扩展库（不含任何具体业务 Demo 场景）
│   ├── vat/                           #    target mphys_ext_vat（MPHYS_BUILD_EXT_VAT）：移动端 VAT 顶点动画贴图烘焙与 BMP/JSON 导出
│   ├── gym/                           #    target mphys_ext_gym（MPHYS_BUILD_GYM）：零依赖 json_lite + 软件光栅/PNG 接触表 + Sim-in-the-Loop 无头评估引擎（16 场景）
│   ├── gltf/                          #    target mphys_ext_gltf（别名 mphys::ext_gltf）：.glb/.gltf + PNG 纹理导入、平滑法线重算、四面体笼重心坐标绑定
│   │   ├── CMakeLists.txt             #    仅此处私有 SYSTEM 包含 third_party/cgltf.h 与 stb_image.h
│   │   ├── include/mphys_ext/gltf/    #    gltf_loader.hpp / mesh_binding.hpp
│   │   └── src/                       #    gltf_loader.cpp / mesh_binding.cpp
│   └── renderer/                      #    纯渲染/参数契约 + SDL3/Dear ImGui 后端
│       ├── CMakeLists.txt             #    target mphys_ext_renderer_contract (INTERFACE) 与 mphys_ext_renderer_sdl3（私有构建 imgui_sdl3）
│       ├── include/mphys_ext/renderer/#    render_snapshot.hpp / render_backend.hpp / ui_panel.hpp
│       └── src/                       #    sdl3_backend.hpp / sdl3_backend.cpp（唯一 #include <SDL3/SDL.h> 与 <imgui.h>）
├── samples/                           # 3. 业务 Demo 与渲染效果展示统一入口（消费 mphys + extensions）
│   ├── CMakeLists.txt                 #    target mphys_sample_scenes 与 physics_vis
│   ├── scenes/                        #    场景适配层（零 SDL3、零 ImGui 头）
│   │   ├── include/mphys_samples/     #    scene_runner.hpp
│   │   └── src/                       #    scene_runner.cpp（自动定位 assets/models/）
│   ├── physics_gym/                   #    physics_gym 无头 JSON 评估 CLI（零 SDL3/ImGui，含 configs/ 示例配置）
│   └── showcase/main.cpp              #    physics_vis 展示程序入口（组装 sample scenes + SDL3/ImGui 后端）
├── tests/                             # 4. 自动化单元测试与回归（核心算法 + 扩展/样本契约，40 套，含 test_business_cases、test_mobile_perf、test_coupled_scenes、test_physics_gym_v2、test_ocean_gerstner、test_sdf_scene、test_curve_vat、test_timestep_budget、test_gltf_asset、test_ui_panel、test_vat_export、test_physics_gym）
├── assets/models/                     # 5. 纯静态资源：23 个标准 glTF 2.0 .glb（内嵌 256×256 PNG 纹理、UV、法线），不放源码
├── tools/generate_glb_assets.py       # 6. 可复现生成全部 23 个标准 .glb 资产的 Python 脚本（纯 Python，无第三方依赖）
├── tools/physics_mobile_bench.cpp     #    移动端性能 A/B 基准（P50/P95/P99、内存、分配、同质量对比）
├── scripts/android_arm64_bench.sh     #    Android arm64-v8a 构建体积与 adb 真机采集脚本

#### `assets/models/` 模型资产清单（23 个）

| 场景 | `.glb` 资产 | 纹理内容 |
|---|---|---|
| Scene 10–13 | `mannequin_torso.glb`、`fabric_cape.glb`、`soft_cushion.glb`、`wood_crate.glb`、`stone_basin.glb` | 原有角色、布料、软垫、木箱、石盆 |
| Scene 14 | `exhibit_pedestal.glb`、`viscous_wax.glb` | 浅色大理石 + 拉丝金属描边展台；蜡质纹理贴到 Marching Cubes 表面（高光/菲涅尔增强） |
| Scene 15 | `wave_tank.glb` | 蓝色瓷砖水槽边界 |
| Scene 16 | `cliff_terrace.glb` | 湿润岩壁 + 苔藓斑块 |
| Scene 17 | `lab_dish.glb` | 磨砂玻璃 + 刻度尺实验底座与背板 |
| Scene 18 | `glider_aircraft.glb`、`valley_terrain.glb` | 机翼涂装条纹/蒙皮接缝；草地等高线 + 跑道标线 |
| Scene 19 | `meadow_ground.glb`、`grass_blade.glb`、`meadow_boulder.glb` | 泥土/草坪肌理；叶脉渐变草叶宽带；苔藓石纹滚球 |
| Scene 20 | `offroad_chassis.glb`、`offroad_wheel.glb`、`road_speedbump.glb`、`speedbump_stripes.glb` | SUV 双色涂装；胎面/胎壁/多辐轮毂；沥青 + 车道白线；黄黑警示条纹减速带 |
| Scene 21 | `fracture_outer_stone.glb`、`fracture_inner_cut.glb`、`steel_impactor.glb`、`fracture_ground.glb` | 风化花岗岩外表面（mat=0）；橙红晶体新鲜断口（mat=1）；拉丝金属 + 警示铆钉撞击球；石板地面 |
├── third_party/                       # 7. 第三方源码：cgltf.h + stb_image.h（仅 extensions/gltf）+ ocornut/imgui v1.91.9b（仅 extensions/renderer）
└── docs/                              # 8. 文档与实测截图（docs/vis/*.png）；docs/research/ 存放 P4 多重网格压力求解调研与独立 PoC
```

## 一键编译与运行

### 1. PC Linux 原生编译与验证（含 SDL3）
```bash
cd /workspace/mobile-physics-cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/physics_verify
ctest --test-dir build --output-on-failure
```

### 2. Android NDK 交叉编译（`arm64-v8a`，自动关闭渲染扩展与 samples）
```bash
export ANDROID_NDK=/workspace/android-sdk/ndk/27.3.13750724
TOOLCHAIN="$ANDROID_NDK/build/cmake/android.toolchain.cmake"

cmake -B build-android-arm64 -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release
cmake --build build-android-arm64 -j
```

## 9 大模块 56 项定量验证实测摘要

1. **数值积分器（`integrators`，6/6 PASS）**：显式欧拉按 $(1+\omega^2 h^2)^N$ 发散；辛欧拉在 $\omega h < 2$ 有界振荡；隐式欧拉在 $\omega h = 3.0$ 无条件稳定。
2. **2D 碰撞检测（`collision`，8/8 PASS）**：2D GJK+EPA 与解析真值误差 `< 1e-6`；高速弹丸（120 m/s）Speculative 与 Swept CCD 均精确命中 `TOI = 0.425`。
3. **2D 四大求解器（`solvers`，7/7 PASS）**：等质量堆叠 TGS 抖动最低；100:1 重顶堆叠唯独 AVBD 稳立；20 节摆链验证 XPBD 4×2 优于 8×1。
4. **2D 移动端布料（`cloth`，4/4 PASS）**：16×16 网格 LRA 将下垂拉伸压至 `1.69%`，胶囊体穿透归零（`0.000000 m`）。
5. **ARM NEON SIMD & SoA（`simd_neon`，3/3 PASS）**：12 色图着色批次，`arm64-v8a` 真 NEON 指令与标量最大位置差 `< 1e-4`。
6. **3D 刚体与布料（`physics_3d`，9/9 PASS）**：3D GJK+EPA 误差 `< 1e-5`；50:1 3D 堆叠 AVBD 倾角 `0.00°`；3D 侧风布料零穿透（`29.2 us/f`）。
7. **宽相、3D 碰撞进阶与引擎调度（`broadphase_scheduling`，8/8 PASS）**：
   - `DynamicBVH` / `SweepAndPrune3D` / `SpatialHash3D` 在 N=240 随机 3D AABB 上与暴力真值 **59/59 100% 精确一致**（0 漏检、0 误报）；
   - 3D CCD Conservative Advancement 精确捕获 120 m/s 薄墙撞击（`TOI = 0.4250`，仅 2 次迭代）；
   - 3D Box-Box Sutherland-Hodgman 裁剪生成稳定 **4 点接触流形**（`depth = 0.0400m`、`area = 1.000 m²`）；
   - 3 岛屿静置全部休眠（休眠单步 `5.3 us`），单岛受击仅唤醒对应岛（2 唤醒 / 4 休眠）；`JobPool` 4 线程确定性误差 `0.00000000`。
8. **柔体、Cosserat 杆与布料自碰撞（`softbody_cosserat`，6/6 PASS）**：
   - **Projective Dynamics**：在 `dt = 50ms` 大步长高刚度下应变 `1.79%` 稳定收敛，显式弹簧直接爆炸；
   - **XPBD & VBD 3D 四面体软体**：跌落压缩弹性回弹（`minDetF > 0.95` 零翻转、`volRatio = 0.999`，VBD 5 色图着色 3×3 局部牛顿法）；
   - **Cosserat 杆**：弯曲刚度可控（`0.068m vs 0.118m`），末端 90° 扭转平滑传播至中段（`52.5°`），四元数单位模长误差 `0.00000000`；
   - **布料自碰撞**：折叠层下落开启自碰撞保持最小非邻接间距 `0.0499m`（厚度 `0.050m`），关闭则穿插至 `0.0132m`。
9. **流体与粒子仿真（`fluids_mpm`，5/5 PASS）**：
   - **PBF**：2D 溃坝 120 帧平均密度误差 `0.08%`（`0.20ms/f`）；
   - **DFSPH vs WCSPH**：在 `dt = 8.3ms` 大步长下 DFSPH 密度误差 `2.24%` 远优于 WCSPH 的 `51.01%`；
   - **2D MLS-MPM**：总质量绝对守恒（误差 `0.0000000000`），Neo-Hookean 弹性体碰撞压缩清晰回弹；
   - **2D 浅水高度场**：Rusanov 守恒通量体积误差 `0.0000%`，`0.035ms/步`；
   - **2D 交互地面雾**：半拉格朗日对流非负（`minRho = 0.0042`），角色尾迹清晰排开（`0.019 vs 0.850`）。

## 模块分层与依赖架构（算法核心 → 可复用扩展 → samples 展示入口 ← tests 回归）

工程按 **算法核心 / 可复用扩展 / samples 业务 Demo 与展示入口 / tests 自动化测试** 组织，CMake 链接期强制隔离（Android NDK 下渲染扩展与 samples 自动为 `OFF`，`libmphys.a` 保持 100% 零第三方依赖）：

```text
  [1. 纯算法核心  include/mphys + src → libmphys.a]      100% 纯物理 C++17，零第三方依赖
          ▲                         ▲
          │                         │
  [2a. extensions/gltf              │
       mphys_ext_gltf]              │     唯一私有包含 cgltf.h / stb_image.h；无 SDL3
          ▲                         │
          │                         │
  [3. samples/scenes                │
      mphys_sample_scenes] ─────────┘     场景适配层：mphys + gltf 扩展 + 渲染契约；无 SDL3 / ImGui
          │ 生成纯数据 FrameSnapshot / UiPanelSnapshot，接收 UiCommand
          ▼
  [2b. extensions/renderer
       mphys_ext_renderer_contract]       纯数据结构：render_snapshot / render_backend / ui_panel
          ▲
          │ 实现 IRenderBackend
  [2b. extensions/renderer
       mphys_ext_renderer_sdl3]           唯一 #include <SDL3/SDL.h> 与 <imgui.h>；Z-Buffer 纹理光照 + ImGui 参数面板
          ▲
          │
  [3. samples/showcase/main.cpp → physics_vis]   展示入口：组装 sample scenes + SDL3/ImGui 后端，输出到 ${CMAKE_BINARY_DIR}/physics_vis
```

### CMake 编译开关

| 开关 | 桌面默认 | Android 默认 | 说明 |
| --- | --- | --- | --- |
| `MPHYS_BUILD_TESTS` | ON | ON | 自动化测试与 `ctest` |
| `MPHYS_BUILD_EXT_GLTF` | ON | ON | 可复用 glTF/GLB 扩展 `mphys_ext_gltf` |
| `MPHYS_BUILD_EXT_RENDERER` | ON | OFF | 渲染契约 + SDL3/ImGui 后端 |
| `MPHYS_BUILD_SAMPLES` | ON | OFF | 场景 Demo + `physics_vis` 展示入口 |

旧开关 `-DMPHYS_BUILD_VIS=OFF/ON` 仍兼容，会同时映射到 `MPHYS_BUILD_EXT_RENDERER` 与 `MPHYS_BUILD_SAMPLES`。

### 交互、自定义 `--gltf` 模型预览与无头截图命令
```bash
# 交互模式（1-9/0/-/=/B 切场景，Tab/H 显隐 ImGui 参数面板，F 切换调试叠加层，Space 暂停，N 单步，R 重置，WASD 旋转，ESC 退出）
./build/physics_vis

# 无头离屏导出（--panel 将右侧 Dear ImGui 实时参数面板一并渲染进截图，--no-panel 隐藏面板）
./build/physics_vis --capture 10 --frames 55 --panel --out imgui_biz1.bmp

# 直接加载任意外部 .glb / .gltf 模型（自动解码内嵌/外部纹理并居中预览）
./build/physics_vis --gltf assets/models/soft_cushion.glb
./build/physics_vis --gltf /path/to/your_model.glb --debug

# 无头离屏截图模式（支持场景 1..21、23..32，无需显示服务器，--debug 可叠加物理调试线框/BVH/胶囊体）
./build/physics_vis --capture 10 --frames 55 --out biz1.bmp
./build/physics_vis --capture 12 --frames 48 --out biz3.bmp
```

### 4 个移动端真实业务场景（Scene 10–13，glTF 2.0 纹理 + Z-Buffer 光照实测）

| 场景 | 对应业务案例 | 加载的 glTF 资产 | 驱动物理模块与实测指标 |
| --- | --- | --- | --- |
| **Scene 10 (Biz 1)** | 角色服饰布料（《恋与深空》StrayCloth / MagicaCloth 2） | `mannequin_torso.glb` + `fabric_cape.glb` | `Cloth3DSim` (XPBD + LRA + 躯干胶囊体代理 + 空间哈希自碰撞)，LRA 下垂 `1.47%`，零穿透 `0.000000 m` |
| **Scene 11 (Biz 2)** | 纹理软体变形 + 地面交互雾（《永劫无间手游》） | `soft_cushion.glb` + `stone_basin.glb` | `VBDTetSoftBody` + 四面体笼重心坐标变形（`minDetF=0.999`）+ 半透明 3D `InteractiveFog2D` 尾迹（`0.004 vs 0.880`） |
| **Scene 12 (Biz 3)** | 浅水池 + 浮力刚体双向交互（腾讯浅水方程案例） | `stone_basin.glb` + 4× `wood_crate.glb` | `ShallowWater2D` (40×40) 半透明水面实时法线高光 + 4 木箱双向浮力、波浪倾覆力矩与入水涟漪（`23.45 cm`） |
| **Scene 13 (Biz 4)** | 多岛屿刚体堆叠休眠 + Cosserat 纹理彩带挂件 | 7× `wood_crate.glb` + `fabric_cape.glb` | `IslandWorld3D` (DynamicBVH + 4 点流形 + 2 岛屿全休眠) + `CosseratRodSim` 14 节纹理彩带弯曲扭转（`126.5°`，`quatErr=0`） |

| Scene 10 (Biz 1)：人台 + 刺绣织锦披风（Cloth3D + LRA + 胶囊体） | Scene 11 (Biz 2)：纹理软垫（VBD 四面体笼）+ 3D 地面交互雾 |
| --- | --- |
| ![Biz 1](docs/vis/biz1_cloth_mannequin.png) | ![Biz 2](docs/vis/biz2_softbody_fog.png) |

| Scene 12 (Biz 3)：石砖浅水池 + 4 木箱双向浮力与涟漪 | Scene 13 (Biz 4)：多岛屿刚体堆叠休眠 + Cosserat 纹理彩带 |
| --- | --- |
| ![Biz 3](docs/vis/biz3_water_crates.png) | ![Biz 4](docs/vis/biz4_rigid_cosserat.png) |

### Dear ImGui 实时物理参数调节面板实测预览（`Tab` / `H` 切换显隐，零遮挡右侧停靠）

| Scene 10 (Biz 1) + Cloth3D 参数调节面板 | Scene 12 (Biz 3) + 浅水/浮力参数调节面板 |
| --- | --- |
| ![ImGui Biz 1](docs/vis/imgui_biz1_cloth.png) | ![ImGui Biz 3](docs/vis/imgui_biz3_water.png) |


### 4 大分镜前沿物理场景实测预览（Scene 14–17，带 Dear ImGui 调参面板，`--gltf` 保留为 Scene 22）

| Scene 14 (Shot 1)：3D Curl-Noise + Marching Cubes 粘稠等值面 | Scene 15 (Shot 2)：3D PIC/FLIP 翻涌破碎水浪 + 白沫副粒子 |
| --- | --- |
| ![Shot 1](docs/vis/shot1_viscous_mc.png) | ![Shot 2](docs/vis/shot2_flip_wave.png) |

| Scene 16 (Shot 3)：阶梯山谷瀑布碰撞 + 3D 潭面水雾耦合 | Scene 17 (Shot 4)：96 孔板 Akinci 表面张力与亲水凹弯月面 |
| --- | --- |
| ![Shot 3](docs/vis/shot3_waterfall_fog.png) | ![Shot 4](docs/vis/shot4_droplet_meniscus.png) |


### 4 大物理能力补齐场景实测预览（Scene 18–21，带 Dear ImGui 调参面板，`--gltf` 保留为 Scene 22）

| Scene 18 (Gap 1)：3D 气动滑翔翼与热上升气流 | Scene 19 (Gap 2)：2D 局部力场草地弯曲与行进风波 |
| --- | --- |
| ![Gap 1](docs/vis/gap1_glider_aero.png) | ![Gap 2](docs/vis/gap2_grass_field.png) |

| Scene 20 (Gap 3)：480Hz 车辆悬挂与防倾杆（减速带） | Scene 21 (Gap 4)：多级嵌套刚体破碎与内外双材质 |
| --- | --- |
| ![Gap 3](docs/vis/gap3_vehicle_480hz.png) | ![Gap 4](docs/vis/gap4_nested_fracture.png) |

### 9 大基础算法对照场景（Scene 1–9）

| Scene 1：2D 100:1 堆叠（PGS/TGS vs AVBD） | Scene 2：2D 20 节 100:1 摆链（PGS vs TGS/XPBD/AVBD） |
| --- | --- |
| ![Scene 1](docs/vis/scene1_2d_stack_100to1.png) | ![Scene 2](docs/vis/scene2_2d_chain_100to1.png) |

| Scene 3：16×16 布料 LRA + 胶囊体对比 | Scene 4：3D 5 层 50:1 堆叠（3D TGS vs 3D AVBD） |
| --- | --- |
| ![Scene 3](docs/vis/scene3_2d_cloth_lra.png) | ![Scene 4](docs/vis/scene4_3d_stack_50to1.png) |

| Scene 5：3D 侧风布料（SoA/NEON）+ 倾斜胶囊体 | Scene 6：Dynamic BVH + 4 点流形 + 岛屿休眠唤醒 |
| --- | --- |
| ![Scene 5](docs/vis/scene5_3d_cloth_capsule.png) | ![Scene 6](docs/vis/scene6_bvh_islands.png) |

| Scene 7：VBD 3D 四面体软体 + Cosserat 杆弯曲扭转 | Scene 8：PBF 2D 流体溃坝 + 2D MLS-MPM 弹性体撞击 |
| --- | --- |
| ![Scene 7](docs/vis/scene7_softbody_cosserat.png) | ![Scene 8](docs/vis/scene8_fluid_mpm.png) |

**Scene 9：左 2D 浅水高度场双波干涉（Rusanov 守恒体积）+ 右 2D 交互地面雾角色尾迹**

![Scene 9](docs/vis/scene9_swe_fog.png)

## P1：曲线/骨骼链 VAT 桥接与组合式 SDF 场景图

- 远景轻量化弹簧链 include/mphys/spring_chain.hpp 与 src/spring_chain.cpp（libmphys.a，零依赖）：SpringChainSim 用半隐式欧拉 + 双向距离投影，作为 CosseratRodSim 的远景 LOD 替代；保留根部钉固、重力、风力与阻尼，约束修正回写速度。syncFromCosserat / exportPositions 用于和 Cosserat 杆互导节点位置。
- 曲线/骨骼链 16-bit UNORM VAT extensions/vat/include/mphys_ext/vat/curve_vat.hpp 与 src/curve_vat.cpp（mphys_ext_vat，无 SDL3/ImGui）：CurveVatBaker 把 Cosserat、弹簧链或任意 N 节点 x F 帧曲线烘焙为局部空间 16-bit hi/lo RGBA8 位置纹理，可选 8-bit 单位切线纹理，支持根骨骼局部坐标 AABB 量化。sampleCurveVat 做帧间线性插值与切线重归一化。exportFiles 写出 PNG（stored deflate）+ RAW + JSON manifest，loadFiles 可回读。
- 组合式 SDF 场景图 include/mphys/sdf_scene.hpp 与 src/sdf_scene.cpp（libmphys.a，零依赖）：图元 Sphere / Box（可圆角）/ Capsule / Torus / Plane；算子 Union / Subtract / Intersect / SmoothUnion / SmoothSubtract（多项式 smin）；节点平移 + 四元数 + 均匀缩放与世界 AABB；eval 与中心差分单位法线。与现有 Marching Cubes 桥接：rebuildFull 全量采样，updateDirtyRegion(maxCellsPerUpdate) 只重算旧 AABB 与新 AABB 的并集按平滑半径 k 与窄带宽度扩张后的单元，并支持分帧预算；网格存储采用 4 格窄带截断，因此局部更新后的标量场与 Marching Cubes 网格和全量重建一致。extractMesh 调用现有 extractMarchingCubes。
- 验证：include/mphys/verify_suites_m8.hpp（接入 physics_verify），tests/test_sdf_scene.cpp，tests/test_curve_vat.cpp。

## P2：多层 Gerstner 海浪、浅水叠层尾迹与多探针浮力

- 源码：include/mphys/ocean_gerstner.hpp 与 src/ocean_gerstner.cpp（libmphys.a，零依赖，无 SDL3/ImGui）。
- GerstnerOceanSim：多组定向波浪（波长、振幅、陡度 Q、方向、初相位，深水色散 omega = sqrt(g k) 或自定义速度）。自动把 sum(Q_i k_i A_i) 限幅到 Qmax（默认 0.95），避免波峰自交。evalSurface 返回位移、轨道速度、解析法线和水平雅可比；evalHeightAtXZ 用 4 步牛顿迭代从世界 (x, z) 反查相位坐标，再给出波面高度。
- OceanLayeredSurface：宏观 Gerstner 涌浪叠加局部 ShallowWater2D 窗口，边缘用 smoothstep 衰减到 0，窗口外保持纯 Gerstner 波面。injectWake 注入尾迹。
- BuoyancyBody / BuoyancyWorld：质量、惯量、速度、四元数和局部探针；makeBoxHull 构造盒形船体。每步用 evalHeightAtXZ 采样，按竖直水柱浸没比例施加浮力 rho g V_sub、相对轨道速度的阻力，以及 r x F 力矩；按侵入速度和航速向浅水窗口写入有界尾迹。
- 验证：include/mphys/verify_suites_m9.hpp（physics_verify）与 tests/test_ocean_gerstner.cpp（ctest）。
