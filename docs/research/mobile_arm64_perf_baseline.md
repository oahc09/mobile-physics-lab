# 移动端物理性能优化与 ARM64 基线

> 本文把三类数据分开：
> (a) PC x86_64 GCC Release 的 A/B 实测；
> (b) Android NDK r27d `arm64-v8a` 交叉编译得到的真实体积；
> (c) 待填写的 ARM64 真机 CPU / 功耗 / 热稳定性表。
> **目前没有连接 Android 真机，(c) 中没有任何真机数值。**

## 1. 六项优化

所有优化都在零依赖的 `libmphys.a` 内，与 SDL3/ImGui 解耦。入口是 `include/mphys/mobile_perf.hpp`。

| 项目 | 实现 | 位置 |
|---|---|---|
| SoA | `RigidBodySoA2D`、`ClothParticleSoA`、`ClothConstraintSoA`：一次分配、每个字段连续存放、16 字节对齐，只在末尾补齐到 4 的倍数，元素之间没有填充 | `simd_neon.hpp/.cpp` |
| NEON | `#ifdef __ARM_NEON` 下的 4 宽内核：半隐式欧拉积分、速度阻尼、AABB 构建、距离约束、胶囊推出。关闭 FMA 收缩，使用 `vsqrtq_f32`/`vdivq_f32`，与标量路径保持一致 | `simd_neon.cpp` |
| 任务调度 | `WorkerPool`：常驻线程，原子抢占分块，短自旋后休眠，只等待真正加入任务的线程；小批量内联和按调用点学习的自适应阈值；按 big.LITTLE 拓扑选择线程数，可选绑定大核 | `scheduling.hpp/.cpp` |
| 休眠 | `IslandSleepSystem`：sleepTimer、线速度/角速度阈值、接触图唤醒传播、外部冲量/力唤醒；休眠岛跳过窄相和求解。`TGSSolver` 增加 `applyBodyImpulse`/`applyBodyForce`、外部改速唤醒和关节唤醒传播；`IslandWorld3D` 对休眠对跳过窄相 | `mobile_perf`、`solvers`、`scheduling` |
| 内存分配 | `FrameArena`（线性分配，`reset()` 回卷）、`FixedPool`。`TGSSolver` 的休眠临时数据改用 FrameArena；`DynamicBVH`/`SweepAndPrune3D` 新增 `queryPairsInto` | `frame_arena.hpp`、`solvers.cpp`、`broadphase.cpp` |
| 物理 LOD | `PhysicsLODManager`：距离、屏幕占比、帧预算共同决定档位；阈值滞回带和最短停留帧数防止抖动 | `mobile_perf.hpp/.cpp` |

LOD 档位：

- **LOD0**：完整子步和迭代。
- **LOD1**：子步不变，迭代减半。
- **LOD2**：每两帧更新一次，一次覆盖两帧时间，并给出插值系数。各实体错开相位。
- **LOD3**：停止模拟，保留代理姿态。默认只对已经静止的实体启用，运动中的实体停在 LOD2。

## 2. 基准方法

`physics_mobile_bench` 在同一套物理算法上切换优化开关：

- **baseline**：AoS 布局、标量内核、单线程、不休眠、每步从堆上分配临时缓冲、全部 LOD0。
- **optimized**：SoA + NEON + WorkerPool + 休眠 + FrameArena/FixedPool + 物理 LOD。

| 负载 | 内容 | 覆盖 |
|---|---|---|
| `rigid2d_stack` | 80 摞 × 8 个 2D 盒子，从 5 cm 间隙落下 | 休眠、Arena、SoA/NEON、调度 |
| `cloth3d_grid` | 8 块 40×40 布料，共 12800 粒子，带胶囊碰撞 | SoA、NEON、调度 |
| `mixed_lod_world` | 24 组刚体分布在 4 个 LOD 距离带，另加 1 块前景布料 | LOD、休眠、Arena |

记录项：每步耗时 P50/P95/P99/均值/最大值（`steady_clock`，微秒）；`/proc/self/status` 的 VmRSS 与 VmHWM；每步堆分配次数和字节数（计数用的 `operator new` 只链接进基准和测试程序）。

同质量判定在运行结束时比较：全质量元素位置 RMS、降档元素位置 RMS、最大穿透差、布料拉伸差、每元素动能。确定性检查会重放前 60 步并比对状态校验和。

| 负载 | 位置 RMS | 降档位置 RMS | 穿透差 | 拉伸差 | 动能上限 |
|---|---|---|---|---|---|
| rigid2d_stack | 0.01 m | 0.01 m | 0.005 m | 0.01 | 0.01 J |
| cloth3d_grid | 0.005 m | 0.005 m | 0.002 m | 0.005 | 0.5 J |
| mixed_lod_world | 0.01 m | 0.03 m | 0.015 m | 0.01 | 0.01 J |

## 3. (a) PC x86_64 GCC Release A/B 实测

- 环境：Intel Xeon 8 vCPU，g++ 14.2，Release（`-O2`）。
- NEON 后端：`scalar-fallback`。这里没有 NEON 加速。
- 命令：`physics_mobile_bench --mode compare --steps 300 --warmup 30`
- 测量时主机上还有其他任务，负载约 11，多线程的 P95/P99 偏高。

| workload | mode | threads | P50 us | P95 us | P99 us | mean us | max us | VmRSS KB | VmHWM KB | allocs/step | alloc B/step | checksum | deterministic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rigid2d_stack | baseline | 1 | 926.44 | 1003.63 | 1044.14 | 935.61 | 1232.92 | 4324 | 4324 | 26.00 | 358236 | c50fb5df4b7bf08d | yes |
| rigid2d_stack | optimized | 4 | 1.83 | 739.21 | 1317.06 | 98.37 | 2993.84 | 4752 | 4752 | 0.00 | 0 | 5b93bd38d5099db1 | yes |
| cloth3d_grid | baseline | 1 | 4610.74 | 4934.38 | 5894.64 | 4672.18 | 6112.06 | 6848 | 6848 | 0.00 | 0 | 974275c4459d236b | yes |
| cloth3d_grid | optimized | 4 | 1120.99 | 3189.39 | 4406.28 | 1381.93 | 5486.74 | 6848 | 6848 | 0.00 | 0 | 974275c4459d236b | yes |
| mixed_lod_world | baseline | 1 | 726.40 | 855.55 | 878.38 | 741.54 | 1546.12 | 4872 | 4872 | 480.00 | 255336 | be75fa83197941fb | yes |
| mixed_lod_world | optimized | 4 | 203.47 | 337.04 | 1436.14 | 239.98 | 1984.34 | 5364 | 5364 | 0.00 | 0 | e717e117e2af85b9 | yes |

### 同质量对比

| workload | P50 speedup | mean speedup | pos RMS m | LOD pos RMS m | penetration diff m | stretch diff | energy base | energy opt | stable | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| rigid2d_stack | 504.87x | 9.51x | 0.000183 | 0.000000 | 0.000003 | 0.000000 | 0.00000000 | 0.00000000 | yes | PASS |
| cloth3d_grid | 4.11x | 3.38x | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00027112 | 0.00027112 | yes | PASS |
| mixed_lod_world | 3.57x | 3.09x | 0.001100 | 0.001280 | 0.000047 | 0.000000 | 0.00000258 | 0.00000258 | yes | PASS |

### 结束状态

- rigid2d_stack / baseline: 640 stacked 2D boxes, sleeping=0, lod=[0,0,0,0], max_penetration=0.004842, cloth_stretch=0.000000, energy=0.00000000
- rigid2d_stack / optimized: 640 stacked 2D boxes, sleeping=640, lod=[0,0,0,0], max_penetration=0.004839, cloth_stretch=0.000000, energy=0.00000000
- cloth3d_grid / baseline: 8 cloth panels, 12800 particles, sleeping=0, lod=[0,0,0,0], max_penetration=0.000000, cloth_stretch=0.120818, energy=0.00027112
- cloth3d_grid / optimized: 8 cloth panels, 12800 particles, sleeping=0, lod=[0,0,0,0], max_penetration=0.000000, cloth_stretch=0.120818, energy=0.00027112
- mixed_lod_world / baseline: 24 rigid groups across 4 LOD bands + 1 cloth, sleeping=0, lod=[24,0,0,0], max_penetration=0.002759, cloth_stretch=0.061647, energy=0.00000258
- mixed_lod_world / optimized: 24 rigid groups across 4 LOD bands + 1 cloth, sleeping=360, lod=[6,6,6,6], max_penetration=0.002806, cloth_stretch=0.061647, energy=0.00000258

解读：

1. **rigid2d_stack** 的 P50 加速主要来自休眠。盒子落稳后 640 个全部休眠，P50 反映的是休眠后的开销。均值包含落下阶段，更能代表整段运行。
2. **cloth3d_grid** 的收益主要来自多线程。单独运行 `--threads 1` 的 optimized P50 为 4403.49 us，比 baseline 低约 4.5%，这部分来自 SoA 布局。两种模式的校验和完全相同。
3. **mixed_lod_world** 的收益来自 LOD 和休眠。降档实体的位置 RMS 为 1.28 mm。
4. 三个 optimized 负载的稳态堆分配都是 0。预分配缓冲让 RSS 略有增加。RSS 是进程级数值，同一进程内连续运行时会受前一次运行影响。
5. 单线程和 4 线程 optimized 的校验和一致。

### NEON 正确性

用 `aarch64-linux-gnu-g++` 编译 `test_mobile_perf`，在 `qemu-aarch64` 下以 `backend=ARM-NEON` 运行，90/90 通过。刚体世界和布料的 NEON 路径与 AoS 标量基线的最大位置误差为 0。这只验证数值正确性，不代表真机性能。

## 4. (b) Android NDK arm64-v8a 体积实测

命令：`scripts/android_arm64_bench.sh --build-only`
配置：NDK 27.3.13750724，API 24，Release，`c++_static`，0 警告。

| artifact | unstripped bytes | stripped bytes | .text | .rodata | .data | .bss |
|---|---|---|---|---|---|---|
| libmphys.a | 21955362 | 1552034 | 625644 | 13937 | 1264 | 272 |
| physics_mobile_bench | 4967496 | 619144 | 421768 | 22252 | 19672 | 8640 |

- 未剥离体积包含 NDK 工具链默认加入的 `-g` 调试信息。
- `libmphys.a` 用 `llvm-strip --strip-unneeded` 剥离；`physics_mobile_bench` 用 `llvm-strip --strip-all` 剥离。
- 段大小由 `llvm-size -A` 汇总，静态库按所有成员求和。
- `physics_mobile_bench` 静态链接了 libc++。

## 5. (c) ARM64 真机 CPU / 功耗 / 热稳定性（待填写）

连接一台 arm64-v8a 设备并开启 USB 调试后执行：

```bash
adb devices
scripts/android_arm64_bench.sh --serial <SERIAL> --steps 300 --warmup 30 --duration-sec 60 --out build-android-arm64-report
```

脚本会：

1. 交叉编译并记录体积。
2. 把 `physics_mobile_bench` 推送到 `/data/local/tmp/mphys_bench/`。
3. 记录机型、SoC 和 CPU 拓扑。
4. 先采样 5 秒空闲状态，再运行 baseline/optimized A/B，最后运行持续负载。
5. 每秒采样 `/sys/class/power_supply/battery/{current_now,voltage_now,temp}`（缺失时回退 `dumpsys battery`）、`/sys/class/thermal/thermal_zone*/temp` 和 `scaling_cur_freq`。
6. 输出 `device_report.json` 和 `device_report.md`。

功耗按 `|current_now| (µA) × voltage_now (µV) / 1e9` 换算为 mW。部分厂商的 `current_now` 单位是 mA，填写前需要核对。测量时建议断开充电或使用无线 adb，否则电池电流不能代表整机功耗。

等价的手动 adb 命令：

```bash
adb shell mkdir -p /data/local/tmp/mphys_bench
adb push build-android-arm64/physics_mobile_bench /data/local/tmp/mphys_bench/
adb shell chmod 755 /data/local/tmp/mphys_bench/physics_mobile_bench
adb shell /data/local/tmp/mphys_bench/physics_mobile_bench --workload all --mode compare --steps 300 --warmup 30 --json /data/local/tmp/mphys_bench/ab.json --md /data/local/tmp/mphys_bench/ab.md
adb shell /data/local/tmp/mphys_bench/physics_mobile_bench --workload cloth3d_grid --mode optimized --steps 30 --duration-sec 60 --json /data/local/tmp/mphys_bench/thermal.json --md /data/local/tmp/mphys_bench/thermal.md
```

### 设备信息

| 机型 | SoC | Android | CPU 拓扑 |
|---|---|---|---|
| 待测 | 待测 | 待测 | 待测 |

### CPU 时间与内存

| 负载 | 模式 | 线程 | P50 us | P95 us | P99 us | VmRSS KB | VmHWM KB | 分配/步 | 同质量 |
|---|---|---|---|---|---|---|---|---|---|
| rigid2d_stack | baseline | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| rigid2d_stack | optimized | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| cloth3d_grid | baseline | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| cloth3d_grid | optimized | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| mixed_lod_world | baseline | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| mixed_lod_world | optimized | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

### 功耗与热稳定性

| 阶段 | 平均功耗 mW | 峰值功耗 mW | 电池温度起/止 °C | 最高热区 °C | 平均频率 kHz | P50 漂移 % |
|---|---|---|---|---|---|---|
| 空闲 | 待测 | 待测 | 待测 | 待测 | 待测 | — |
| A/B | 待测 | 待测 | 待测 | 待测 | 待测 | — |
| 持续负载 60 s | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

脚本的设备流程只用模拟 adb 验证过，尚未在真实设备上运行。
