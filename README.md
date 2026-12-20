# Mobile Physics Simulation Theory Verification (C++17)

面向移动端物理仿真的 **零第三方依赖 C++17 理论验证、ARM NEON SIMD 向量化与 3D 物理基准工程**。  
通过可编译、可复现的模块化代码与 `ctest` 自动化断言（6 套独立测试、**37 项定量断言**），直接验证 2D/3D 物理仿真核心算法、ARM64 NEON 4-wide SoA 内核以及 Android NDK 交叉编译与模拟器落地。

## 完整目录结构

```text
mobile-physics-cpp/
├── CMakeLists.txt              # CMake 3.16+, C++17, -O2 -Wall -Wextra, 零警告编译
├── README.md
├── include/mphys/
│   ├── math.hpp                # Vec2 / Vec3 / 2D 旋转 / 3x3 高斯消元
│   ├── math3d.hpp              # Mat3 / Quat 四元数积分 / 世界惯性张量 / 6x6 求解
│   ├── integrators.hpp         # [M1] 显式欧拉、辛欧拉、隐式后向欧拉
│   ├── collision.hpp           # [M2] 2D 凸多边形 GJK、EPA、SAT、离散 vs Speculative / Swept CCD
│   ├── rigid_body.hpp          # [M3] 2D 刚体、铰链关节、Box-Box SAT+裁剪接触流形
│   ├── solvers.hpp             # [M3] PGS、TGS Soft Step、XPBD (8x1 / 4x2)、AVBD (beta/gamma)
│   ├── cloth.hpp               # [M4] 16x16 移动端布料 XPBD + 弯曲 + LRA + 胶囊体代理防穿插
│   ├── simd_neon.hpp           # [M5] SoA 布局 + ARM NEON 4-wide float 批量内核（含跨平台标量回退）
│   ├── collision3d.hpp         # [M6] 3D GJK (四面体单纯形) + 3D EPA (多面体扩展)
│   ├── rigid3d.hpp             # [M6] 3D 刚体 (四元数 + 3x3 惯性张量) + 3D TGS / XPBD / AVBD
│   ├── cloth3d.hpp             # [M6] 3D 布料 (图着色独立批次 SoA/NEON + 侧风 + LRA + 倾斜 3D 胶囊体)
│   ├── test_framework.hpp      # 零依赖 PASS/FAIL 断言与格式化工具
│   ├── verify_suites.hpp       # 模块 1-4 自动化理论验证
│   └── verify_suites_ext.hpp   # 模块 5-6 (NEON + 3D) 自动化验证
├── src/
│   ├── integrators.cpp
│   ├── collision.cpp
│   ├── rigid_body.cpp
│   ├── solvers.cpp
│   ├── cloth.cpp
│   ├── simd_neon.cpp
│   ├── collision3d.cpp
│   ├── rigid3d.cpp
│   ├── cloth3d.cpp
│   └── main.cpp                # physics_verify 一键全量 37 项验证入口
└── tests/
    ├── test_integrators.cpp    # ctest 1: 数值积分器稳定性与能量验证
    ├── test_collision.cpp      # ctest 2: 2D GJK/EPA/SAT 精度与高速防穿透
    ├── test_solvers.cpp        # ctest 3: 四大求解器等预算实测与 AVBD 参数敏感性
    ├── test_cloth.cpp          # ctest 4: 移动端布料 LRA 抗拉伸与胶囊体零穿透
    ├── test_neon.cpp           # ctest 5: ARM NEON / SoA 1024 & 4096 顶点批量内核等价性
    └── test_3d.cpp             # ctest 6: 3D GJK+EPA、3D 刚体守恒与堆叠、3D 侧风布料
```

## 一键编译与运行

### 1. PC Linux 原生编译与验证
```bash
cd /workspace/mobile-physics-cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/physics_verify
ctest --test-dir build --output-on-failure
```

### 2. Android NDK 交叉编译（`arm64-v8a` 与 `x86_64`）
```bash
export ANDROID_NDK=/workspace/android-sdk/ndk/27.3.13750724
TOOLCHAIN="$ANDROID_NDK/build/cmake/android.toolchain.cmake"

# 移动端真实架构 arm64-v8a（启用 ARM64 NEON 硬件指令）
cmake -B build-android-arm64 -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release
cmake --build build-android-arm64 -j

# x86_64（用于 x86_64 宿主机 Android 模拟器）
cmake -B build-android-x86_64 -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
  -DANDROID_ABI=x86_64 -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release
cmake --build build-android-x86_64 -j
```

## 6 大模块验证的核心理论与实测摘要

1. **数值积分器（`integrators`，6/6 PASS）**：显式欧拉按 $`(1 + \omega^2 h^2)^N`$ 单调发散；辛欧拉在 $`\omega h \lt 2`$ 内有界振荡、越界发散；隐式后向欧拉在 $`\omega h = 3.0`$ 时仍无条件稳定且呈现数值阻尼。
2. **2D 碰撞检测（`collision`，8/8 PASS）**：2D GJK+EPA 与 SAT/解析真值一致（误差 `< 1e-6`）；高速弹丸（`120 m/s`）离散检测隧穿，Speculative Contact 与 Swept CCD 均精确命中 `TOI = 0.425`。
3. **2D 四大求解器等预算对比（`solvers`，7/7 PASS，8 遍历/帧）**：等质量堆叠 TGS 抖动最低（`0.0019`）；100:1 重顶堆叠唯独 AVBD 撑住不倒；20 节摆链揭示 XPBD `4×2` 比 `8×1` 拉伸低 2.7 倍且避免单遍速度微分能量漂移；完成 AVBD 的 `β / γ` 参数敏感性验证。
4. **移动端布料（`cloth`，4/4 PASS）**：16×16 网格开启 LRA 将下垂拉伸从 `5.57%` 压至 `1.69%`，胶囊体回推穿透归零（`0.000000 m`），PC 耗时 `50.5 us/frame`。
5. **ARM NEON SIMD & SoA 内核（`simd_neon`，3/3 PASS）**：
   - 采用 16 字节友好 SoA 布局与 12 组图着色独立约束批次，提供 4-wide NEON 位置预测、速度更新、XPBD 距离约束（`vrsqrteq_f32` + `vrsqrtsq_f32` 牛顿精化）及无分支胶囊体回推（`vbslq_f32`）。
   - **NDK `arm64-v8a` 汇编核实（`llvm-objdump -d`）**：在 `simd_neon.cpp.o` 中实测生成 `fmla`(19)、`fmls`(3)、`frsqrte`(2)、`frsqrts`(4)、`frecpe`(1)、`frecps`(2)、`bsl`(7)、`fcmgt`(7) 等真 NEON 4-wide 指令。
   - **ARM64 真指令等价性实测（`qemu-aarch64` 运行 ARM64 静态二进制，37/37 ALL PASS）**：1024 顶点 NEON vs 标量最大位置差 `0.0000210`（`< 1e-4`），4096 顶点 `0.0000066`（`< 1e-4`），胶囊体穿透 `0.0000001 m`。（注：`qemu-aarch64` 用户态软模拟 `frsqrte/frecpe` 走辅助函数，耗时不代表真实 ARM64 手机硬件加速比。）
6. **3D 物理仿真（`physics_3d`，9/9 PASS）**：
   - **3D GJK+EPA**：旋转 OBB-OBB（深度 `0.35000`）、旋转 OBB-球（`0.25000`）、OBB-胶囊体（`0.15000`）与解析真值误差 `< 1e-5`；
   - **3D 自由旋转刚体**：600 步后四元数模长误差 `0.0000000`，转动动能漂移 `0.0005%`、角动量漂移 `0.0002%`；
   - **3D 5 层刚体堆叠（PC 原生）**：等质量下 3D TGS（`72.5 us`）、3D XPBD（`58.3 us`）、3D AVBD（`60.3 us`）均稳态站立；顶部 50:1 重压下 3D XPBD 坍塌（倾角 `25.99°`）、3D TGS 倾斜 `19.20°`，**3D AVBD** 仍以 `0.00°` 倾角稳住（`topDrop = 0.1238`，`60.1 us/frame`）；
   - **3D 16×16 侧风布料 + 倾斜 3D 胶囊体**：开启 LRA 将下垂拉伸从 `7.59%` 压低至 `2.00%`，所有 256 顶点穿透归零（`0.000000 m`），SoA 单帧仅 `29.2 us/frame`。

## Android 11 (API 30) 官方模拟器实测记录
- **环境**：Android 11（API 30，`x86_64`，无 `/dev/kvm`，QEMU TCG 软件模拟），推送 NDK `build-android-x86_64/physics_verify` 至 `/data/local/tmp/` 实测。
- **结果**：全部物理与数值正确性断言 **100% PASS**，核心指标与 PC Linux 逐项一致到 4–6 位小数（仅墙钟耗时断言因 TCG 软件模拟 ~446× 减速未触发通过）。

## SDL3 可视化验证层（渲染与算法三层严格解耦）

工程新增可选的 **SDL3（3.2+）可视化渲染层**，通过 CMake 开关 `MPHYS_BUILD_VIS` 控制（Android NDK 交叉编译时默认 `OFF`，核心库 `mphys` 保持 100% 零第三方依赖）。

### 架构解耦边界（CMake 链接期强制隔离）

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

> 未来若需替换为 **Vulkan / Metal / OpenGL ES / ImGui** 渲染后端，只需实现 `IRenderBackend` 替换 `sdl3_backend`，算法层与场景适配层零改动。

### 编译、交互快捷键与无头截图

```bash
# 安装 SDL3（Debian/Ubuntu）
sudo apt-get install -y libsdl3-dev pkg-config

# 编译（自动检测 SDL3 并生成 physics_vis）
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j

# 交互模式运行（1-5 切场景，Space 暂停，N 单步，R 重置，WASD/方向键 旋转 3D 相机，ESC 退出）
./build/physics_vis

# 无头离屏截图模式（无需 X11/Wayland 显示器）
./build/physics_vis --capture 1 --frames 120 --out scene1.bmp
```

### 5 大场景 SDL3 实测截图预览

| Scene 1：2D 100:1 大质量比堆叠（PGS / TGS 坍塌 vs AVBD 稳立） | Scene 2：2D 20 节 100:1 摆链（PGS 拉断 vs TGS/XPBD/AVBD） |
| --- | --- |
| ![Scene 1](docs/vis/scene1_2d_stack_100to1.png) | ![Scene 2](docs/vis/scene2_2d_chain_100to1.png) |

| Scene 3：16×16 布料 LRA + 胶囊体防穿插对比 | Scene 4：3D 5 层 50:1 堆叠（3D TGS 倾斜 vs 3D AVBD 稳立） |
| --- | --- |
| ![Scene 3](docs/vis/scene3_2d_cloth_lra.png) | ![Scene 4](docs/vis/scene4_3d_stack_50to1.png) |

**Scene 5：3D 16×16 侧风布料（SoA/NEON 12 色批）+ LRA + 倾斜 3D 胶囊体零穿透**

![Scene 5](docs/vis/scene5_3d_cloth_capsule.png)
