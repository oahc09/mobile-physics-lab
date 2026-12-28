# PoC：Android Vulkan Compute 版 PB-MPM 四阶段管线（M2 预研）

这是 M2 调研的配套原型，只用于验证着色器能编译成合法的 SPIR-V，**没有接入主干构建**。
调研正文见 [`../pbmpm_vulkan_compute_m2.md`](../pbmpm_vulkan_compute_m2.md)。

算法移植自 EA SEED 的 Position-Based MPM（SIGGRAPH 2024，WebGPU/WGSL 实现），原代码采用 BSD-3-Clause 协议，
许可证全文见 [`LICENSE.EA-SEED.txt`](LICENSE.EA-SEED.txt)。每个着色器文件头都保留了版权声明。

## 文件

| 文件 | 作用 | local_size | dispatch |
|---|---|---|---|
| `pbmpm_common.glsl` | 公共常量、std430 结构体、std140 常量块、2×2 SVD、二次 B 样条权重、形状碰撞 | — | — |
| `bukkit_count.comp` | 第 1 阶段：每个粒子 atomicAdd 到所属 6×6 bukkit 的计数 | 64×1×1 | ceil(particleCapacity / 64) |
| `bukkit_allocate.comp` | 第 2 阶段：按 bukkit 计数分配连续的粒子槽区间，并为每个 fused 工作组写一条 `BukkitThreadData`，同时生成 indirect dispatch 的 x | 8×8×1 | (ceil(bukkitCountX/8), ceil(bukkitCountY/8)) |
| `bukkit_insert.comp` | 第 3 阶段：把粒子下标散射写入各自 bukkit 的区间 | 64×1×1 | ceil(particleCapacity / 64) |
| `fused_g2p2g.comp` | 第 4 阶段：单 pass 完成 G2P → 本构投影 → P2G。8×8 共享内存 tile（6×6 有效区 + 1 圈 halo），P2G 用共享内存 int32 定点 atomicAdd，最后整块 tile 合并写回全局网格 | 64×1×1 | `vkCmdDispatchIndirect` |

## 描述符绑定（全部在 set 0）

binding 0 在四个着色器里都是同一个 std140 常量块 `SimConstants`（也可以改成 push constant，大小约 112 B，低于 Vulkan 保证的 128 B 下限）。

| binding | bukkit_count | bukkit_allocate | bukkit_insert | fused_g2p2g |
|---|---|---|---|---|
| 0 | SimConstants (UBO) | SimConstants | SimConstants | SimConstants |
| 1 | Particles (ro) | — | Particles (ro) | Particles (rw) |
| 2 | BukkitCounts (rw, atomic) | BukkitCounts (ro) | InsertCounters (rw, atomic) | GridSrc (ro, int) |
| 3 | — | Allocators [workgroups, slots] | — | GridDst (rw, atomic int) |
| 4 | — | ThreadData (wo) | — | GridToClear (rw) |
| 5 | — | BukkitIndexStart (wo) | BukkitIndexStart (ro) | ThreadData (ro) |
| 6 | — | IndirectArgs (rw) | — | BukkitParticleData (ro) |
| 7 | — | — | BukkitParticleData (wo) | Shapes (ro) |
| 8 | — | — | — | FreeList (rw, atomic int) |

说明：
- EA 用两块计数缓冲：`bukkitCounts` 保存计数，`bukkitInsertCounters` 在插入阶段从 0 开始累加。这里沿用同样的做法，两块缓冲可以在同一个 binding 位置上通过不同的 descriptor set 或不同的帧内绑定切换；上表按各自着色器实际声明列出。
- 网格有 3 块缓冲轮转：Src → Dst，Dst 的下下一块是 ToClear。fused 阶段写回时顺手把 ToClear 清零，省掉每次迭代一次 `vkCmdFillBuffer`。
- 与 WebGPU 不同，Vulkan 不保证共享内存初始为零，所以 `fused_g2p2g.comp` 显式把 `s_tileDst` 清零。

## 每个子步的主机侧顺序

1. `vkCmdFillBuffer` 清零 bukkitCounts、insertCounters、allocators、indirectArgs.x。
2. dispatch `bukkit_count` → buffer barrier（shader write → shader read）。
3. dispatch `bukkit_allocate` → barrier（含 indirect command read）。
4. dispatch `bukkit_insert` → barrier。
5. 每次迭代：更新常量块中的 `iteration`，轮转三块网格，`vkCmdDispatchIndirect(fused_g2p2g)`，barrier。
   分桶每个子步只做一次，迭代之间粒子所属 bukkit 不变（PB-MPM 在最后一次迭代才移动粒子位置）。

## 编译

```bash
GLSLC=/workspace/android-sdk/ndk/27.3.13750724/shader-tools/linux-x86_64/glslc   # 或 PATH 中的 glslc
mkdir -p /tmp/mphys-m2-spv
for f in bukkit_count bukkit_allocate bukkit_insert fused_g2p2g; do
  $GLSLC --target-env=vulkan1.1 -O -I. $f.comp -o /tmp/mphys-m2-spv/$f.spv
done
spirv-val --target-env vulkan1.1 /tmp/mphys-m2-spv/*.spv
```

已用 NDK r27 自带的 shaderc (glslc) v2022.3 编译，4 个着色器全部通过，0 错误 0 警告；spirv-tools v2022.4 的 `spirv-val` 对 4 个 SPIR-V 模块全部报告 valid。

## 原型范围

- 没有主机端 Vulkan 程序，没有在真机 GPU 上运行，因此本文档和调研报告中的性能数字都是理论估算。
- 发射（particleEmit）和渲染不在范围内。
- 没有使用 subgroup 操作，保证在不支持 subgroup 的设备上也能运行。subgroup 预归约作为可选优化在调研报告中讨论。
