# PoC：Android Vulkan Compute 版双分辨率 3D 火焰/烟雾求解器（F1）

这是 F1 的配套原型，只用于验证着色器能编译成合法的 SPIR-V，**没有接入主干构建**，也没有主机端 Vulkan 程序，未在真机 GPU 上运行。
CPU 参考实现见 `include/mphys/dual_res_gas.hpp` 与 `src/dual_res_gas.cpp`，两者使用同一套 pass 顺序与 ping-pong 约定。

算法移植自 lejrimostfa/force-field-vfx-threejs（MIT），`src/gas/*.js`。许可证全文见 [`LICENSE.force-field-vfx.txt`](LICENSE.force-field-vfx.txt)，每个着色器文件头都保留了版权声明。

## 双分辨率与固定 Ping-Pong

- `gas`（温度、烟灰、尘埃、燃料）在全分辨率网格上；`vel`、`prs`、`curl` 在每轴一半的网格上（体素数 1/8），3D 压力求解约便宜 8 倍。
- 缓冲区从不交换。每一步的 pass 链固定，结束时活动状态都回到下标 0，不需要每帧重建描述符：

| 顺序 | pass | 读 → 写 | 着色器 |
|---|---|---|---|
| 1 | gasForward | gas[0] → gasTmp | gas_advect.comp (mode 0) |
| 2 | gasCorrect（MacCormack，钳位到 8 个源角点） | gas[0], gasTmp → gas[1] | gas_advect.comp (mode 1) |
| 3 | gasSources | gas[1] → gas[0] | gas_forces.comp (mode 0) |
| 4 | velAdvect（半拉格朗日 RK2） | vel[0] → vel[1] | gas_advect.comp (mode 2) |
| 5 | velSources | vel[1] → vel[0] | gas_forces.comp (mode 1) |
| 6 | curl | vel[0] → curl | gas_forces.comp (mode 2) |
| 7 | confine | vel[0], curl → vel[1] | gas_forces.comp (mode 3) |
| 8 | divergence（热启动 0.96 × 上一帧压力） | vel[1], prs[0] → prs[1] | gas_project.comp (mode 0) |
| 9 | jacobi × N（N 为偶数，odd/even 交替） | prs[1] ↔ prs[0]，结束在 prs[1] | gas_project.comp (mode 1/2) |
| 10 | jacobi odd（把最新压力搬回 prs[0]） | prs[1] → prs[0] | gas_project.comp (mode 1) |
| 11 | project | vel[1], prs[0] → vel[0] | gas_project.comp (mode 3) |

相邻 pass 之间需要一次 buffer 内存屏障（shader write → shader read）。

## 文件

| 文件 | 作用 | local_size |
|---|---|---|
| `gas_common.glsl` | std140 常量块、索引与边界辅助函数 | — |
| `gas_advect.comp` | 气体 MacCormack 平流（RK2 回溯 + 预烘焙无散度湍流）与速度半拉格朗日 RK2 平流 | 4×4×4 |
| `gas_forces.comp` | 气体/速度源项（燃烧、减速冷却转烟灰）、curl、涡量约束与粘度 | 4×4×4 |
| `gas_project.comp` | 散度、热启动 Jacobi、压力投影；球与地面自由滑移，其余面开放 p = 0 | 4×4×4 |

binding 0 在三个着色器中都是同一个 std140 常量块 `GasConstants`。字段用 std430 vec4 缓冲而不是 3D 图像，便于在不支持 storage image 3D 的路径上运行；三线性采样在着色器里手写，边界为 clamp-to-edge（流场纹理为 repeat）。

## 与 CPU 参考实现的差异

- `gas_forces.comp` 的射流核心省略了噪声摆动与半径起伏，涡量约束阶段省略了预烘焙流场的湍流搅拌项。CPU 实现完整保留了这些项。
- 因此本 PoC 不用于和 CPU 做位级对比，只验证管线结构与 SPIR-V 合法性。

## 编译

```bash
GLSLC=/workspace/android-sdk/ndk/27.3.13750724/shader-tools/linux-x86_64/glslc
mkdir -p /tmp/mphys-f1-spv
for f in gas_advect gas_forces gas_project; do
  $GLSLC --target-env=vulkan1.1 -O -I. $f.comp -o /tmp/mphys-f1-spv/$f.spv
done
spirv-val --target-env vulkan1.1 /tmp/mphys-f1-spv/*.spv
```
