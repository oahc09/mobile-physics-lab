# Mobile Physics Simulation Theory Verification (C++17)

面向移动端物理仿真的 **零第三方依赖 C++17 完整理论验证、ARM NEON SIMD 向量化、2D/3D 柔体流体与解耦 SDL3 可视化工程**。  
工程已实现《移动端物理仿真：核心算法与理论体系》全书全部核心算法模块，通过可编译、可复现的模块化代码与 `ctest` 自动化断言（**9 套独立测试、56 项定量断言**），在 PC Linux 与 Android NDK `arm64-v8a` 均零警告编译验证通过。

## 全书算法 100% 覆盖对照表

| 章节 | 核心算法模块 | 核心源码（零依赖 `libmphys.a`） | 自动化测试（`ctest`） | SDL3 可视化场景 |
| --- | --- | --- | --- | --- |
| 第 2 章 | 显式欧拉 / 辛欧拉 / 隐式后向欧拉 | `integrators.hpp/.cpp` | `test_integrators` (6/6) | — |
| 第 3 章 | 2D/3D 刚体、四元数、PGS / TGS / XPBD / AVBD | `rigid_body.hpp/.cpp`, `solvers.hpp/.cpp`, `rigid3d.hpp/.cpp` | `test_solvers` (7/7), `test_3d` (9/9) | Scene 1, 2, 4 |
| 第 4.1 节 | 宽相：Dynamic BVH (SAH)、Sweep-and-Prune、Spatial Hash | `broadphase.hpp/.cpp` | `test_broadphase_sched` (8/8) | Scene 6 |
| 第 4.2–4.3 节 | 2D/3D GJK+EPA、SAT、3D CCD (Conservative Advancement)、Box-Box Sutherland-Hodgman 4 点裁剪 | `collision.hpp/.cpp`, `collision3d.hpp/.cpp` | `test_collision` (8/8), `test_broadphase_sched` | Scene 6 |
| 第 5.1 & 5.5 节 | 2D/3D 布料 XPBD + LRA + 胶囊体代理 + 空间哈希自碰撞 | `cloth.hpp/.cpp`, `cloth3d.hpp/.cpp` | `test_cloth` (4/4), `test_3d`, `test_softbody_cosserat` | Scene 3, 5 |
| 第 5.2–5.3 节 | Projective Dynamics (Cholesky Local-Global)、XPBD & VBD 3D 四面体软体（3×3 牛顿 + 图着色） | `softbody.hpp/.cpp` | `test_softbody_cosserat` (6/6) | Scene 7 |
| 第 5.4 节 | XPBD Cosserat 杆（四元数局部标架 + Darboux 弯曲-扭转耦合） | `cosserat.hpp/.cpp` | `test_softbody_cosserat` (6/6) | Scene 7 |
| 第 6.1–6.2 节 | 2D 流体：PBF (Poly6/Spiky/XSPH/Vorticity)、WCSPH (Tait EOS)、DFSPH (常密度+无散速度) | `fluid.hpp/.cpp` | `test_fluids_mpm` (5/5) | Scene 8 |
| 第 6.3 节 | 2D MLS-MPM（二次 B 样条 + APIC + Neo-Hookean + 可选塑性 SVD 截断） | `mpm.hpp/.cpp` | `test_fluids_mpm` (5/5) | Scene 8 |
| 第 6.4 节 | 2D 浅水高度场（Rusanov 守恒有限体积）+ 2D 半拉格朗日交互地面雾 | `shallow_water.hpp/.cpp` | `test_fluids_mpm` (5/5) | Scene 9 |
| 第 7–8 章 | SoA 内存布局 + 12 色图着色 + ARM64 NEON 4-wide 内核 | `simd_neon.hpp/.cpp` | `test_neon` (3/3) | Scene 5 |
| 第 9 章 | 岛屿划分（BFS/并查集）、整岛休眠与撞击唤醒、纯 C++17 `JobPool` 多核任务池 | `scheduling.hpp/.cpp` | `test_broadphase_sched` (8/8) | Scene 6 |

## 完整目录结构

```text
mobile-physics-cpp/
├── CMakeLists.txt                     # CMake 3.16+, C++17, -O2 -Wall -Wextra, 零警告编译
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
│   └── verify_suites*.hpp             # 全部 9 套理论验证（56 项断言）
├── src/                               # 核心静态库 libmphys.a 实现 + physics_verify 入口
├── tests/                             # 9 个独立 ctest 单元测试可执行文件
└── vis/                               # 可选 SDL3 可视化层（Android NDK 默认 OFF）
    ├── include/mphys_vis/             # 纯渲染契约：render_snapshot.hpp / render_backend.hpp / scene_runner.hpp
    └── src/                           # scene_runner.cpp (无SDL3) / sdl3_backend.cpp (无mphys) / main_vis.cpp
```

## 一键编译与运行

### 1. PC Linux 原生编译与验证（含 SDL3）
```bash
cd /workspace/mobile-physics-cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/physics_verify
ctest --test-dir build --output-on-failure
```

### 2. Android NDK 交叉编译（`arm64-v8a`，自动关闭 SDL3 可视化层）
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

## SDL3 可视化验证层（渲染与算法三层严格解耦）

工程采用 CMake 链接期强制隔离的 **三层单向解耦架构**（Android NDK 下 `MPHYS_BUILD_VIS` 自动为 `OFF`）：

```text
  [Layer 1: 算法核心层 libmphys.a]         100% 纯物理 C++17，零渲染/零 SDL3 依赖
                 ▲
                 │ 只读读取仿真状态
  [Layer 2: 场景适配层 mphys_vis_scene]    vis/src/scene_runner.cpp（无 <SDL3/SDL.h>）
                 │ 生成后端无关快照 FrameSnapshot
                 ▼
  [渲染契约: vis/include/mphys_vis/]       render_snapshot.hpp + render_backend.hpp（纯数据与接口）
                 ▲
                 │ 实现 IRenderBackend
  [Layer 3: SDL3 后端 mphys_vis_sdl3]      vis/src/sdl3_backend.cpp（唯一 #include <SDL3/SDL.h>，无 mphys 物理头）
```

### 交互与无头截图命令
```bash
# 交互模式（1-9 切场景，Space 暂停，N 单步，R 重置，WASD/方向键 旋转 3D 相机，ESC 退出）
./build/physics_vis

# 无头离屏截图模式（支持场景 1..9，无需显示服务器）
./build/physics_vis --capture 6 --frames 128 --out scene6.bmp
```

### 9 大场景 SDL3 实测截图预览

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
