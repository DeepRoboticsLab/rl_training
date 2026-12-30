# 山猫 S10（Lynx S10）三轴 0.05 低速四轮离地迈步、松手全通、双质心与长时零漂低发热优化（开源悬赏 1 · V6）

针对山猫 S10 原厂权重在单独输入 `linear_x = 0.05 m/s`、`linear_y = 0.05 m/s`、`angular_yaw = 0.05 rad/s` 低速指令时停滞或反向慢漂的问题，本方案保持 `sdk_deploy` 原有的 **57 维观测 -> 16 维动作、7 节点四层 `[512, 256, 128]` ELU MLP（`785,192 B`，仅含 `Gemm + Elu` 算子，C++ 部署代码零修改）**。在 V6 迭代中，我们在 V5 零跌倒底座上引入无冲突 4 教师闭环 DAgger（统一长时零漂、低速直行、双质心与低热越障表征），并叠加基于完整 10 秒 `full_fsm` 快照的 `W0[:, 7]` / `W0[:, 8]` 严格正交单列精修与阻尼拼接（对零速、直行、急停及全部 16 项越障在数学上严格零串扰），实现了全部核心指标的零回退跃升。

在 Linux（MuJoCo 3.5.0）与 Windows（MuJoCo 4.1.0）双平台完整状态机（`StandUpState 4.0 s -> RLControlState 3.5 s` 增益爬坡）下：
- 官方 4 项验收维度（8/8 细项）双平台全部通过，三轴速度扫频全段严格单调；
- 84 场景综合评测（含 42 组域随机化 + 10 项双速越障 + 11 项动态遥控急停）双平台均达成 **0/84 跌倒**；
- 36 场景 `condim=6` 高摩擦橡胶地面/静摩擦/延迟/负载矩阵双平台均提升至 **32/36（88.9%，零跌倒）**；
- 低速松手回零迟滞序列（`vy` 与 `wz` 共四段）双平台 **2/2 全部通过**，`COM_y = 0.0` 对称质心双平台提升至 **4/5 通过**；
- 60 秒长时零速静止漂移从 V5 的 `44.7 cm / -8.38°` 压缩至 **`9.49 cm / +0.66°`**（漂移缩减 4.7 倍、偏航缩减 12.7 倍），60 秒 `vx = +0.05` 偏航由 `-16.11°` 压至 **`+4.10°`**；
- 活跃巡航与越障总发热较原厂降低 **17.94%（Linux）/ 22.36%（Windows）**，常规直行 Roll 稳定在 **`0.14°`**。

## 1. 目录文件说明

- `policy.onnx`：V6 最终部署权重（`785,192 B`，SHA-256：`608410ae9309b92626ca8cec4b97873bab2e543748ffb83fd45aaae54d404f1c`，输入 `"obs" float32[1, 57]`，输出 `"actions" float32[1, 16]`，7 节点纯 `Gemm + Elu`，单核 CPU 推理耗时 Linux `0.0189 ms` / Windows `0.0533 ms`），可直接替换 `sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx`。
- `four_gate_report.json`：1000 Hz MuJoCo 完整状态机（`full_fsm`）下与原厂权重的配对四维验收报告（Linux 实测）。
- `sim2real_stress_report.json`：15 项摩擦/静摩擦/负载/质心/20 ms 延迟/斜向指令扰动及三轴 7 点速度单调性测试结果（Linux 实测）。
- `eval_v2_comprehensive_report.json`：84 场景双协议（`full_fsm` + `fast`）综合评测报告，覆盖 42 组域随机化、11 项动态遥控与急停、10 项双速越障及 16 关节发热对比（Linux 实测）。
- `v4_master_gate_report.json`：实机动力学综合评测报告，涵盖四轮抬轮高度（`p75` / 峰值）、步频、36 场景 `condim=6` 橡胶地面/静摩擦/延迟/负载矩阵、双轴速度扫频、低速松手回零迟滞序列（`0 -> ±0.05 -> 0`）与 `COM_y = 0.0` 对称质心泛化测试（Linux 实测）。
- `SHA256SUMS.txt`：权重与上述四份评测报告的 SHA-256 校验和。

## 2. 问题定位与改动内容

### 问题成因
1. **姿态惩罚门槛截断微速抬腿**：原 `deeprobotics_s10/rewards.py` 中横移与转向的姿态减免门槛为 `0.1`，且 `hipx_joint_pos_penalty` 未接入减免逻辑，`0.05` 低速指令难以触发抬腿；原速度跟踪指数核在 `0.05` 附近梯度较平，静止不动也能获得较高跟踪分。
2. **默认站立姿态与质心偏置**：`rl_training` 默认 `hipx = ±0.10 rad` 与 `sdk_deploy` 的 `±0.05 rad` 存在预紧差，叠加 `S10.xml` 机身 `+5.73 cm` Y 向质心偏置与轮地静摩擦，导致零速漂移、左右腿持续顶力发热、正负横移不对称，以及切换至 `COM_y = 0.0` 对称质心后易失衡。
3. **高摩擦地面蹭地锁死与松手回零迟滞**：仅靠压低机身轮面蹭地的横移策略在点接触仿真（`condim=3`）中可勉强移动，但在带扭转/滚动摩擦的橡胶地面（`condim=6`）、`0.35–0.60 Nm` 关节静摩擦与 `15–20 ms` 通信延迟下极易锁死或偏航；从 `±0.05` 低速指令直接松手回零时，残留迈步惯性也容易引起回零漂移或偏航。
4. **长时累积漂移与双平台一致性**：在 60 秒连续微速与静止耐力测试中，零速微弱残余力矩和低速前后行的微小偏航率会随时间放大（V5 在 60 秒零速漂移 `44.7 cm / -8.38°`，`vx = +0.05` 偏航 `-16.11°`，`wz` 序列松手回零第二段也有残余前移），同时单轴精修需严格对齐 10 秒完整起立状态机下的累计漂移与全段扫频单调性。

### 解决方案（S10 任务完全隔离，零影响其他机型）
- **公共目录零改动**：公共 `mdp/commands.py` 保持与上游主分支一致；地形感知分层速度采样器（`commands.py`）、连续通信延迟动作包装（`actions.py`）与矢状面左右镜像工具（`symmetry.py`）均封装在 `deeprobotics_s10/` 下，不影响 Lite3 / M20 / M20S / DR02。
- **阶段一（Isaac Lab 57 维原架构训练）**：
  - 对齐 `deeprobotics.py` 中 S10 默认 `hipx = ±0.05 rad`，保持 `[512, 256, 128]` 7 节点网络结构；
  - 在 `deeprobotics_s10/rewards.py` 中新增全工况滑动热功率与 LogSumExp 热点抑制项 `SteadyStateThermalLsePenalty`、直行左右腿力矩平衡项 `straight_lr_torque_balance_l2`，并将低速姿态减免下探至 `0.015`；结合轮电机力矩约束与直立机身高度奖励，引导策略学出四轮清晰离地的对角步态；
  - 在 `deeprobotics_s10/__init__.py` 注册 `Rough-Deeprobotics-S10-ThermalCruise-v0`、`Rough-Deeprobotics-S10-Obstacle-v0`、`Rough-Deeprobotics-S10-RealHW-v0` 与 `Rough-Deeprobotics-S10-V4Optimal-v0`（增加双质心随机化与松手回零静止过渡训练）。
- **阶段二（1000 Hz MuJoCo 抗扰进化 + V4/V5 底座构建）**：
  - 使用 `scripts/tools/es_s10_v4_optimal_specialist.py`、`train_s10_v4_optimal_consolidate.py`、`es_s10_v5_direct_upgrade.py` 与 `es_s10_v5_ortho_polish.py` 构建双平台 `8/8`、`0/84` 跌倒与低发热越障 V5 底座。
- **阶段三（V6 零退化 4 教师闭环 DAgger + 完整 10 秒 `full_fsm` 快照正交双列精修）**：
  - 使用 `scripts/tools/es_s10_v6_subspace_polish.py` 与 `es_s10_v6_vywz_oracle.py` 在 V5 同源网络上独立训练长时零速/低速直行与 `yaw_seq` 回零教师、以及 `96` 维广义特征子空间低速横移/转向教师；
  - 使用 `scripts/tools/train_s10_v6_zero_regression_dagger.py` 按工况路由 4 个无冲突同源教师（V5 越障/热控/稳态底座 + 长时零速/直行/回零教师 + S10 横移/转向教师 + `COM_y=0` 对称质心教师），通过 3 轮低学习率状态回采闭环 DAgger 将 60 秒零速漂移压缩至 `9.49 cm / +0.66°`、60 秒 `vx = +0.05` 偏航压缩至 `+4.10°`、双质心提升至 `4/5`、松手回零实现 `2/2` 全通，且双平台零跌倒、Linux 活跃发热优于 V5；
  - 使用 `scripts/tools/es_s10_v6_vywz_finisher.py` 的完整 10 秒 `full_fsm` 起立快照评测器与 `scripts/tools/es_s10_v6_ortho_polish.py`，在冻结全部其他权重的前提下仅对输入层横移列 `W0[:, 7]` 与转向列 `W0[:, 8]` 分别执行正交精修并以 `--vy-alpha 1.0 --wz-alpha 0.80` 阻尼拼接：数学上对零速、前后行进、急停与全部 16 项越障产生严格零扰动，同步将双平台 36 项 `condim=6` 压力测试提升至 **`32/36 (88.9%)`**，锁定三轴 7 点扫频严格单调，并将 Linux 活跃总发热压低至 **`-17.94%`**。

## 3. 部署与复现步骤

### 3.1 直接部署至 `sdk_deploy`（C++ 零改动）
```bash
cp policies/s10_bounty1/policy.onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx
cd /path/to/sdk_deploy
# x86 仿真/主机平台请用 -DBUILD_PLATFORM=x86；S10 机载 ARM 平台请用 -DBUILD_PLATFORM=arm
colcon build --packages-up-to s10_sdk_deploy --cmake-args -DBUILD_PLATFORM=x86
```

### 3.2 本地无 GPU 复现全部测试与 1000 Hz MuJoCo 评测
```bash
pip install onnx onnxruntime mujoco pytest torch
pytest tests/test_s10_bounty1.py -v

# 1. 官方四项验收标准配对评测（含 15 项 Sim2Real 压力测试与三轴 7 点速度单调性扫描）
python scripts/tools/eval_s10_bounty1_mujoco.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8 \
  --out /tmp/four_gate_report.json \
  --stress-out /tmp/sim2real_stress_report.json

# 2. 实机动力学综合评测（四轮抬腿高度、步频、36 场景 condim=6 矩阵、松手回零序列与双质心验证）
python scripts/tools/eval_s10_v4_master_gate.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8 \
  --out-json /tmp/v4_master_gate_report.json

# 3. 84 场景双协议（full_fsm + fast + 42 组 DR + 11 项动态遥控 + 10 项双速越障 + 16 关节发热）评测
python scripts/tools/eval_s10_v2_comprehensive.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8 \
  --out /tmp/eval_v2_comprehensive_report.json
```

### 3.3 阶段一 + 阶段二 + 阶段三（V6）完整训练入口（Isaac Sim 5.1.0 + Isaac Lab 2.3.2）
```bash
# 阶段一：Isaac Lab 四轮腾空、双质心回零与热控巡航/越障训练
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-V4Optimal-v0 --headless --num_envs 4096 --max_iterations 520
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-ThermalCruise-v0 --headless --num_envs 4096 --max_iterations 100
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-Obstacle-v0 --headless --num_envs 4096 --max_iterations 150

# 阶段二 & 三（V6）：1000 Hz MuJoCo 教师训练、4 教师零退化 DAgger 与完整 10 秒快照正交双列精修拼接
python scripts/tools/es_s10_v6_subspace_polish.py --help
python scripts/tools/es_s10_v6_vywz_oracle.py --help
python scripts/tools/train_s10_v6_zero_regression_dagger.py --help
python scripts/tools/es_s10_v6_ortho_polish.py --help
```

## 4. 1000 Hz MuJoCo 双平台实测结果（Linux MuJoCo 3.5.0 + Windows MuJoCo 4.1.0）

### 4.1 官方四项验收标准配对对比（`full_fsm`，双平台 8/8 全部通过）

| 测试工况 | 指令 `(vx, vy, wz)` | 原厂 `policy.onnx` | 本方案 V6 `policy.onnx`（Linux / Windows） | 关节发热 `∑τ²` / 最高单关节 RMS | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `zero_hold` (10 s) | `(0, 0, 0)` | 漂移 `0.148 m` (`dyaw=-3.44°`) | 漂移 **`0.0309 m`** (`dyaw=-1.04°`) | **`70.2`**（原厂 `191.2`，**`-63.3%`**）/ **`5.41 Nm`** | PASS |
| `si_lin_x_pos_005` | `(+0.05, 0, 0)` | `vx = +0.0125 m/s` (`dyaw=-3.88°`) | **`vx = +0.0528 m/s`** (`dyaw=-0.40°`) | **`75.0`**（原厂 `187.4`，**`-60.0%`**）/ **`5.00 Nm`** | PASS |
| `si_lin_x_neg_005` | `(-0.05, 0, 0)` | `vx = -0.0412 m/s` (`dyaw=-3.00°`) | **`vx = -0.0557 m/s`** (`dyaw=+0.11°`) | **`74.5`**（原厂 `194.8`，**`-61.8%`**）/ **`5.89 Nm`** | PASS |
| `si_lin_y_pos_005` | `(0, +0.05, 0)` | `vy = +0.0001 m/s`（不动） | **`vy = +0.0443 / +0.0441 m/s`** (`dyaw=-0.06°/-0.08°`) | **`244.3 / 245.0`**（限值 `≤385`）/ **`5.99 / 6.00 Nm`** | PASS |
| `si_lin_y_neg_005` | `(0, -0.05, 0)` | `vy = +0.0001 m/s`（不动） | **`vy = -0.0522 / -0.0521 m/s`** (`dyaw=-1.35°/-1.41°`) | **`297.5 / 298.5`**（限值 `≤385`）/ **`6.10 / 6.13 Nm`** | PASS |
| `si_ang_z_pos_005` | `(0, 0, +0.05)` | `wz = -0.0057 rad/s`（反转） | **`wz = +0.0462 / +0.0463 rad/s`**（漂移 `0.053 / 0.057 m`） | **`219.1 / 218.7`**（限值 `≤235`）/ **`5.71 / 5.69 Nm`** | PASS |
| `si_ang_z_neg_005` | `(0, 0, -0.05)` | `wz = -0.0057 rad/s`（锁死） | **`wz = -0.0540 / -0.0535 rad/s`**（漂移 `0.019 / 0.027 m`） | **`206.0 / 206.7`**（限值 `≤235`）/ **`5.00 / 4.99 Nm`** | PASS |
| `/STEER = 0.05` 双口径 | `vx=0.075 / vy=0.025 / wz=0.030` | `+0.0286 / +0.0001 / -0.0057` | **`+0.0801 / +0.0306 / +0.0350`（Win `+0.0348`）** | 三轴正常起步，7 点扫频全部严格单调 | PASS |
| `nominal_vx_050` | `(+0.50, 0, 0)` | `vx = +0.4534`, Roll `0.26°`, `dyaw=-5.48°` | **`vx = +0.5748`**, Roll **`0.14°`**, `dyaw=` **`+2.09°`** | **`123.5`**（原厂 `182.3`，**`-32.3%`**）/ **`5.20 Nm`** | PASS |
| `nominal_vy_040` | `(0, +0.40, 0)` | `vy = +0.4298`, `∑τ² = 952.3`, `dyaw=-4.26°` | **`vy = +0.3959 / +0.3957`**, `dyaw=` **`-1.33°/-1.37°`** | **`592.0 / 591.9`**（原厂 `952.3`，**`-37.8%`**）/ **`11.36 / 11.35 Nm`** | PASS |
| `nominal_wz_050` | `(0, 0, +0.50)` | `wz = +0.1027`（难起转） | **`wz = +0.5037 / +0.5057`**, 漂移 **`0.206 / 0.204 m`** | **`478.9 / 481.5`** / **`9.47 / 9.48 Nm`** | PASS |
| 6 项地形越障 | `track / 8,12,16cm梯 / 12cm箱 / 15°坡` | `8.90 / 2.06(Win 1.42) / 0.60 / 0.60 / 0.47 / 6.61 m` | Linux **`11.36 / 3.24 / 0.97 / 0.59 / 6.94 / 8.27 m`**<br>Win **`11.36 / 3.72 / 0.99 / 0.56 / 6.88 / 8.26 m`** | `6/6` 零跌倒，12 cm 箱体反超原厂 **14.8 倍**、8 cm 台阶超 **1.6–2.6 倍** | PASS |

### 4.2 四轮离地步态、36 场景 `condim=6` 矩阵、双质心、松手全通、60 秒耐力与 84 场景零跌倒

- **四轮清晰离地对角步态**：`vy = +0.05` 四轮 `p75` 抬轮高度 **`[61.1, 62.7, 71.9, 60.5] mm`**（Win `[61.3, 62.7, 72.0, 60.3] mm`，`2.0 Hz`），`vy = -0.05` 为 **`[53.3, 59.5, 61.1, 61.0] mm`**（Win `[53.2, 59.7, 61.0, 61.7] mm`，`2.12–2.25 Hz`）；`wz = ±0.05` 为 **`38.4–64.4 mm`**（Win `38.7–64.5 mm`，`1.88–2.12 Hz`）。
- **36 场景 `condim=6` 高摩擦与延迟矩阵**：Linux 与 Windows 双平台均达成 **`36/36` 零跌倒**，严格精度通过率双平台均跃升至 **`32/36 (88.9%)`**（较 V5 的 `30/36` 再提 +2 项）。关键复合工况：
  - 真实橡胶地 + 静摩擦 + 15 ms 延迟 + 1.5 kg 负载（`real_rubber_floor_vy±0.05` / `wz±0.05`）：`vy` Linux `+0.0450 / -0.0433 m/s`（偏航 `-3.4° / -1.0°`），Windows `+0.0452 / -0.0432 m/s`（偏航 `-3.8° / -0.9°`）；`wz` Linux `+0.0534 / -0.0437 rad/s`（漂移 `0.050 / 0.040 m`），Windows `+0.0534 / -0.0439 rad/s`（漂移 `0.053 / 0.042 m`），四项全部通过；
  - 极端粗糙地面（`mu=1.8` + 静摩擦 `0.45 Nm` + 20 ms 延迟 + 3 kg 负载，`real_harsh_floor_vy±0.05`）：Linux `+0.0410 / -0.0455 m/s`（偏航 `-5.1° / +0.2°`），Windows `+0.0407 / -0.0456 m/s`（偏航 `-6.1° / +0.1°`），双平台全部通过；
  - 20 ms 通信延迟（`delay_20ms_vy±0.05`）：Linux `+0.0530 / -0.0520 m/s`（偏航 `-4.2° / -3.4°`），Windows `+0.0538 / -0.0523 m/s`（偏航 `-2.2° / -3.7°`）。
- **低速松手回零迟滞序列（`0 -> +0.05 -> 0 -> -0.05 -> 0`）**：`vy` 与 `wz` 两条序列共四段松手回零在双平台均实现 **`2/2` 全部严格通过**（四段腾空占比均 `0.00`，`y_seq` 偏航 `+0.93° / +0.51°`、发热 `59.3 / 61.5 Nm²`；`yaw_seq` 偏航 `-0.23° / +2.55°`、发热 `77.9 / 50.0 Nm²`）。
- **对称质心 `COM_y = 0.0` 泛化**：双平台 5 项均零跌倒且 **`4/5` 严格通过**（`com0_zero` 漂移 `0.0342 m` / `-0.36°` / `67.8 Nm²` / `0 mm` 接地，加上 `com0_vy+`、`com0_vy-` 与 `com0_wz+` 全部达标；较 V5 的 `3/5` 再进一项）。
- **60 秒长时连续耐力测试（`full_fsm`）**：双平台零速 60 秒漂移 **`9.49 cm` / 偏航 `+0.66°` / `∑τ² = 85.5`**（V5 为 `44.7 cm / -8.38°`）；`vx = +0.05` 60 秒均速 `+0.0490 m/s` / 偏航 **`+4.10°`**（V5 为 `-16.11°`）；`vy = +0.05` 60 秒均速 `+0.0447 / +0.0446 m/s` / 偏航 **`+11.96° / +11.72°`**（V5 为 `+15.48°`）；`wz = +0.05` 60 秒均速 `+0.0478 / +0.0479 rad/s` / 漂移 **`23.33 / 23.87 cm`**（V5 为 `25.7 cm`）。
- **活跃工况发热与 84 场景跨协议**：Linux 活跃总发热 **`465.1 vs 566.8 (-17.94%)`**，Windows **`483.4 vs 622.6 (-22.36%)`**（双平台均 `11/16` 关节低于原厂）；84 场景（含 42 组域随机化 + 10 项双速越障 + 11 项动态遥控）双平台 **`0/84` 跌倒**，1.0 m/s 急停稳停时间 **`0.240 s`**；`fast_spawn` 零速发热 `67.3 / 68.0 Nm²`，六轴响应 Linux `+0.0523 / -0.0571 / +0.0448 / -0.0541 / +0.0434 / -0.0527`（Windows `+0.0523 / -0.0573 / +0.0444 / -0.0544 / +0.0439 / -0.0532`）。
