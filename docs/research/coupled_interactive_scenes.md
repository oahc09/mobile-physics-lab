# 耦合交互场景：刚柔、流固、布料接触与软体恢复

> 代码：`include/mphys/coupled_scenes.hpp`、`src/coupled_scenes.cpp`（属于 `libmphys.a`，零外部依赖）。
> 展示：`samples/scenes/src/coupled_scene_view.cpp`，对应 `physics_vis` 场景 24–27。
> 测试：`tests/test_coupled_scenes.cpp`，42 项断言。

## 0. 结论先行

四个场景都复用已有求解器，只在它们之间加耦合项。

| 场景 | 复用的算法 | 新增的耦合 | 关键实测 |
|---|---|---|---|
| A 刚柔耦合 | `XPBDTetSoftBody`、`RigidBody3D`、`gjkEpaCollide3D` | 子步内双向位置接触 + 库仑摩擦 | 动量漂移 0，回弹 0.39 m，穿透 0 |
| B 流固耦合 | `OceanLayeredSurface`、`BuoyancyWorld`、`ShallowWater2D` | 排水体积守恒、阻力反作用、二次阻力、飞溅 | 吃水误差 < 0.5 mm，排水量守恒 |
| C 布料接触 | `Cloth3DSim`、`SdfScene` | SDF 子步接触、旋转摩擦 | 穿透 2 µm，斜面滑移 0 |
| D 软体恢复 | `XPBDTetSoftBody` + A 的耦合器 | 运动学压板、防翻转保护 | 50.5% 应变后形状恢复 99.9% |

## 1. 总体结构

```
CoupledSceneRunner ── 选择 / 步进 / 交互 / 记录 / 指标
   ├─ RigidSoftScene      (A)
   ├─ FluidSolidScene     (B)
   ├─ ClothContactScene   (C)
   └─ SoftRecoveryScene   (D)
          │  只读状态
          ▼
CoupledSceneView (samples) ──► FrameSnapshot ──► SDL3 / ImGui
```

- 核心库只做仿真。展示层读取状态并生成快照，UI 命令被翻译成 `CoupledInteraction`。
- 所有随机量来自 `physicsEventMix64`，同一输入序列得到逐位相同的 `stateHash()`。
- 接触开始事件写入 `PhysicsEventBuffer`。

对已有模块只加了默认关闭的扩展点，旧路径行为不变：

- `XPBDTetSoftBody`：`setCouplingHook`、`setIterationHook`、`setVelocityRetention`、状态读写。
- `Cloth3DSim`：`setExternalContact`、`setRotationalFriction`。
- `ShallowWater2D`：`cellVelocity`、`addMomentum`、`addHeight`。
- `OceanWindowConfig::includeLocalFlow`：把浅水流速并入表面速度。

## 2. 场景 A：刚柔耦合

**直觉。** 球砸进果冻。果冻被压下去，同时把球顶回来。两边分到的位移按“谁轻谁动得多”分配。

**步骤。** 每个子步：

1. 软体和刚体各自按重力预测位置。
2. 软体求解边长与体积约束。
3. 每次迭代后检测接触：球对表面三角形最近点；盒子对表面顶点、边中点和三角形质心。
4. 按逆质量分配修正量，再加法向修正量限定的摩擦。
5. 子步结束时由位移差重建双方速度。

**公式。** 接触法向 n 由刚体指向软体，穿透深度 d：

$$
w_s=\sum_k b_k^2 w_k,\qquad
w_r=\frac1M+(\mathbf r\times\mathbf n)^\top I^{-1}(\mathbf r\times\mathbf n),\qquad
\lambda=\frac{d}{w_s+w_r}
$$

$$
\Delta\mathbf x_k=b_k w_k\lambda\,\mathbf n,\qquad
\Delta\mathbf x_r=-\frac{\lambda}{M}\mathbf n,\qquad
\Delta\boldsymbol\theta_r=-I^{-1}(\mathbf r\times\lambda\mathbf n)
$$

摩擦修正不超过 $\mu d$。两边修正量大小相等、方向相反，所以总动量守恒。

**防穿透。** 每帧 8 个子步，刚体速度上限 8 m/s。球心若越过表面三角形，沿三角形法向推回外侧。盒子接触优先沿顶点进入前的一侧推出。接触遍历顺序逐子步交替，减小高斯-赛德尔偏置。

**实测。**

| 指标 | 结果 |
|---|---|
| 自由空间动量漂移 | 0（初值 −2.4 kg·m/s） |
| 软体获得动量 | −2.476 kg·m/s，刚体速度 −2 → +0.063 m/s |
| 峰值压陷 | 28.4% |
| 撞击 / 回弹速度 | −3.47 / +2.40 m/s |
| 回弹高度 | 0.391 m |
| 5 s 后刚体速度 | 0.111 m/s，停在软垫上 |
| 最大穿透 | 0 |
| 机械能 | 初值 36.63 J，全程未超过 |
| 7 m/s 高速撞击 | 穿透 0，minDetF 0.649 |

## 3. 场景 B：流固耦合

**直觉。** 水托住物体的力等于被排开的水的重量。物体挤进水里，周围水面抬高；物体拖着水走，水也反过来拖慢物体。

**步骤。** 每个子步：

1. 读取局部水面高度和流速（Gerstner 涌浪 + 浅水局部流）。
2. `BuoyancyWorld` 计算浮力和线性阻力。
3. 额外施加隐式二次阻力。
4. 把阻力的反作用动量注入浅水网格。
5. 排水体积的增量加到船体周围的环形区域。
6. 入水速度超过 0.8 m/s 时，用事件的确定性边缘采样生成飞溅液滴。

**公式。**

$$
F_b=\rho_f g V_{sub},\qquad
\frac{d_{eq}}{H}=\frac{\rho_s}{\rho_f}
$$

$$
\mathbf v_{rel}\leftarrow\frac{\mathbf v_{rel}}{1+k_q h},\qquad
k_q=\frac{\tfrac12 C_d\rho_f A\,f\,|\mathbf v_{rel}|}{M}
$$

$$
\Delta(hu)=\frac{J_x}{\rho_f\,\Delta x^2},\qquad
\sum_c \Delta h_c\,\Delta x^2=\Delta V_{sub}
$$

表面示踪粒子随局部流速平流。水池有池底和池壁。

**实测。**

| 指标 | 结果 |
|---|---|
| 软木（250 kg/m³）吃水 | 0.0903 m（理论 0.0900） |
| 小船（550 kg/m³）吃水 | 0.1649 m（理论 0.1650） |
| 石头（2400 kg/m³） | 沉到池底 y = −1.42 m |
| 排水体积 / 流体增量 | 0.13832 / 0.13832 m³ |
| 峰值波高 / 流速 | 0.102 m / 0.125 m/s |
| 飞溅液滴 | 72 |
| 2 m/s 推动 1 s 后 | 0.036 m/s，诱发流速 0.027 m/s |
| 涌浪中升沉幅度 | 0.186 m |

## 4. 场景 C：布料接触

**直觉。** 布落在障碍物上，被推出表面，再被摩擦“粘”住。障碍物移动时，摩擦把布一起带走。

**组成。** 地面、平移并旋转的盒子、静态球、静态胶囊、平滑并集 SDF 障碍，以及可投放的球。

**步骤。**

1. 每帧更新运动学障碍物位姿，`Cloth3DSim` 在子步间插值。
2. 内置碰撞体做顶点和边的推出与摩擦。
3. 外部接触钩子在同一子步内处理 SDF。
4. 速度重建后施加库仑摩擦。

**公式。**

$$
\mathbf x\leftarrow\mathbf x+\mathbf n\,(\tau-\phi(\mathbf x))\quad(\phi(\mathbf x)<\tau)
$$

$$
|\mathbf v_t|\leftarrow\max\!\left(0,\ |\mathbf v_t|-\mu\,(g\,n_y\,h+\max(0,-v_n))\right)
$$

相对速度扣除障碍物表面速度 $\mathbf v_s=\mathbf v_o+\boldsymbol\omega\times\mathbf r$。

**实测。**

| 指标 | 结果 |
|---|---|
| 最大穿透 | 2 µm |
| 峰值拉伸 | 8.1% |
| 障碍停止后平均速度 | 0.0016 m/s |
| 18° 斜面滑移（μ=0 / 0.8） | 2.156 m / 0 |
| 移动平台带动（μ=0 / 0.8） | 0 / 0.900 m |
| SDF 间隙 | 0 |

## 5. 场景 D：软体恢复

**直觉。** 把果冻压扁一半再松手。它应该弹回原来的形状，内部单元不能翻面。

**步骤。**

1. 运动学压板用 smoothstep 在 0.6 s 内压到目标应变。
2. 保持 0.3 s。
3. 压板以 2.5 m/s 连续抬起，避免瞬间卸载。
4. 软体在阻尼下恢复并静止。

接触与弹性约束在每次迭代中交错求解，压缩因此传到内部层。体积约束接近刚性，软体向两侧鼓出。detF 低于 0.1 的单元会被推回。

**公式。**

$$
\varepsilon=1-\frac{H}{H_0},\qquad
\det F=\frac{V}{V_0}
$$

$$
R_{shape}=1-\frac{\mathrm{RMS}\big(\mathbf x_i-\mathbf c-Q(\mathbf r_i-\mathbf c_0)\big)}{\mathrm{RMS}(\mathbf r_i-\mathbf c_0)},\qquad
R_{vol}=1-\left|\frac{V}{V_0}-1\right|
$$

Q 由协方差矩阵迭代提取，因此整体平移和旋转不计入误差。

**实测。**

| 指标 | 结果 |
|---|---|
| 峰值应变 | 50.5% |
| 最差 minDetF | 0.373，翻转单元 0 |
| 压缩时最小体积比 | 0.893 |
| 形状 / 体积恢复 | 99.91% / 100.0% |
| 残余应变 | 0.1% |
| 静止动能 | ≈ 0 |
| 捏拉后恢复 | 91.7% → 99.92% |
| 快速冲击压缩后 | 99.92% |

## 6. 交互控制

| 交互 | 接口 | A | B | C | D |
|---|---|---|---|---|---|
| 冲量 | `impulse` | 推刚体 | 推浮体 | 推布料或障碍 | 推软体 |
| 拖拽 | `beginDrag/moveDrag/endDrag` | 拖刚体或软体 | 拖浮体 | 拉布料顶点 | 捏拉软体 |
| 风 | `setWind` | 风力 | 风与水流 | 气动风场 | 风力 |
| 投放 | `drop` | 重新投放刚体 | 投入新物体 | 投下球体 | 快速压缩 |

`physics_vis` 中通过参数面板切换到场景 24–27，面板提供强度、风速和上述按钮。离屏截图：

```bash
./build/physics_vis --capture 24 --frames 60 --out coupled24.bmp
```

`CoupledSceneRunner::log()` 记录每次交互及其帧号，可在重置后逐位重放。

## 7. 局限

- 刚柔接触基于表面采样，极细的刚体仍可能从采样间隙穿过。
- 流固耦合使用高度场，不能表示翻卷的水体。
- 布料障碍物是运动学的，布料不会反推障碍物。
- 软体材料是 XPBD 边长 + 体积约束，不是完整的 Neo-Hookean 本构。
