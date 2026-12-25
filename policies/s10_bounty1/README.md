# 山猫 S10（Lynx S10）低速运动响应、松手稳停与实机抗扰优化（开源悬赏 1）

针对山猫 S10 原厂权重在单独输入 `linear_x = 0.05 m/s`、`linear_y = 0.05 m/s`、`angular_yaw = 0.05 rad/s` 低速指令时停滞或反向慢漂的问题，本方案保持 `sdk_deploy` 原有的 **57 维观测 -> 16 维动作、7 节点四层 `[512, 256, 128]` ELU MLP（`785,192 B`，仅含 `Gemm + Elu` 算子，C++ 部署代码零修改）**，在 V4 迭代中进一步解决了低速横移偏航、松手回零持续踏步、高摩擦橡胶地面/延迟/负载抗扰及活跃巡航发热偏高等实机痛点。在 Linux 与 Windows 双平台完整状态机（`StandUpState 4.0 s -> RLControlState 3.5 s` 增益爬坡）下，官方 4 项验收维度（8/8 细项）全部通过，并在 `vy = ±0.05` 与 `wz = ±0.05` 下稳定输出四轮离地对角步态。

## 1. 目录文件说明

- `policy.onnx`：最终部署权重（`785,192 B`，SHA-256：`06e1c44d3dbf248c7a0b060220e378b49dfe51ff7e3a8274daf336a9e969e9dd`，输入 `"obs" float32[1, 57]`，输出 `"actions" float32[1, 16]`，7 节点纯 `Gemm + Elu`，单核 CPU 推理耗时 Linux `0.0228 ms` / Windows `0.0209 ms`），可直接替换 `sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx`。
- `four_gate_report.json`：1000 Hz MuJoCo 完整状态机（`full_fsm`）下与原厂权重的配对四维验收报告。
- `sim2real_stress_report.json`：摩擦系数扰动、关节静摩擦、负载与质心偏移、20 ms 动作延迟、斜向指令及三轴速度单调性测试结果。
- `eval_v2_comprehensive_report.json`：84 场景双协议（`full_fsm` + `fast`）综合评测报告，覆盖 42 组域随机化、11 项动态遥控与急停、10 项双速越障及 16 关节发热对比。
- `v4_master_gate_report.json`：V4 综合实机动力学评测报告，涵盖四轮抬轮高度（`p75` / 峰值）、步频、36 场景 `condim=6` 橡胶地面/静摩擦/延迟/负载矩阵、双轴速度扫频、低速松手回零迟滞序列（`0 -> ±0.05 -> 0`）与 `COM_y = 0.0` 对称质心泛化测试。
- `SHA256SUMS.txt`：权重与上述四份评测报告的 SHA-256 校验和。

## 2. 问题定位与改动内容

### 问题成因
1. **姿态惩罚门槛截断微速抬腿**：原 `deeprobotics_s10/rewards.py` 中横移与转向的姿态减免门槛为 `0.1`，且 `hipx_joint_pos_penalty` 未接入减免逻辑，`0.05` 低速指令难以触发抬腿；原速度跟踪指数核在 `0.05` 附近梯度较平，静止不动也能获得较高跟踪分。
2. **默认站立姿态与质心偏置**：`rl_training` 默认 `hipx = ±0.10 rad` 与 `sdk_deploy` 的 `±0.05 rad` 存在预紧差，叠加 `S10.xml` 机身 `+5.73 cm` Y 向质心偏置与轮地静摩擦，导致零速漂移、左右腿持续顶力发热及正负横移不对称。
3. **高摩擦地面蹭地锁死与松手回零迟滞**：仅靠压低机身轮面蹭地的横移策略在点接触仿真（`condim=3`）中可勉强移动，但在带扭转/滚动摩擦的橡胶地面（`condim=6`）、`0.35–0.60 Nm` 关节静摩擦与 `15–20 ms` 通信延迟下极易锁死或偏航；此外，若零速与低速数据隔离不充分，策略在 `±0.05` 指令回零后容易因滞回继续原地踏步发热。

### 解决方案（S10 任务完全隔离，零影响其他机型）
- **公共目录零改动**：公共 `mdp/commands.py` 保持与上游主分支一致；地形感知分层速度采样器（`commands.py`）、连续通信延迟动作包装（`actions.py`）与矢状面左右镜像工具（`symmetry.py`）均封装在 `deeprobotics_s10/` 下，不影响 Lite3 / M20 / M20S / DR02。
- **阶段一（Isaac Lab 57 维原架构训练）**：
  - 对齐 `deeprobotics.py` 中 S10 默认 `hipx = ±0.05 rad`，保持 `[512, 256, 128]` 7 节点网络结构；
  - 在 `deeprobotics_s10/rewards.py` 中新增全工况滑动热功率与 LogSumExp 热点抑制项 `SteadyStateThermalLsePenalty`、直行左右腿力矩平衡项 `straight_lr_torque_balance_l2`，并将低速姿态减免下探至 `0.015`；结合轮电机力矩约束与直立机身高度奖励，引导策略学出四轮清晰离地的对角步态；
  - 在 `deeprobotics_s10/__init__.py` 注册 `Rough-Deeprobotics-S10-ThermalCruise-v0`、`Rough-Deeprobotics-S10-Obstacle-v0`、`Rough-Deeprobotics-S10-RealHW-v0` 与 `Rough-Deeprobotics-S10-V4Optimal-v0`（增加双质心随机化与松手回零静止过渡训练）。
- **阶段二（1000 Hz MuJoCo 抗扰进化 + 闭环 DAgger 统一 + 三轴输入列正交精修）**：
  - 使用 `scripts/tools/es_s10_v4_optimal_specialist.py` 在 1000 Hz `S10.xml` 状态机与 `condim=6` 橡胶地面/静摩擦/延迟/负载矩阵下，通过维度无关 RMS 归一化 Rank-NES 同步压低 `vy` 偏航与 `wz` 位置漂移；
  - 使用 `scripts/tools/train_s10_v4_optimal_consolidate.py` 执行闭环 DAgger，将零速/直行/低热零跌倒越障、`vy` 四轮离地横移、`wz` 原地转向与松手回零降足防内夹柔顺过渡统一蒸馏进单个 `785 KB` 7 节点 MLP，再微调输出层 4 个轮子偏置消除零速滑移；
  - 使用 `scripts/tools/es_s10_v4_vx_zero_interference.py` 与 `scripts/tools/es_s10_v4_axis_col_polish.py` 分别独立精修输入层第 6 列 `W0[:, 6]`（直行巡航与越障）、第 7 列 `W0[:, 7]`（横移）与第 8 列 `W0[:, 8]`（转向）；由于各单轴工况下另外两轴指令恒为 `0`，三列子空间在数学上严格正交、互不干扰。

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

# 1. 官方四项验收标准配对评测（含 15 项 Sim2Real 压力测试与三轴速度扫描）
python scripts/tools/eval_s10_bounty1_mujoco.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8 \
  --out /tmp/four_gate_report.json \
  --stress-out /tmp/sim2real_stress_report.json

# 2. V4 实机动力学综合评测（四轮抬腿高度、步频、36 场景 condim=6 矩阵、松手回零序列与双质心验证）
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

### 3.3 阶段一 + 阶段二完整训练入口（Isaac Sim 5.1.0 + Isaac Lab 2.3.2）
```bash
# 阶段一：Isaac Lab 四轮腾空、双质心回零与热控巡航/越障训练
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-V4Optimal-v0 --headless --num_envs 4096 --max_iterations 520
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-ThermalCruise-v0 --headless --num_envs 4096 --max_iterations 100
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-Obstacle-v0 --headless --num_envs 4096 --max_iterations 150

# 阶段二：1000 Hz MuJoCo 联合抗扰 ES、闭环 DAgger 统一蒸馏与 W0[:,6/7/8] 正交单列精修
python scripts/tools/es_s10_v4_optimal_specialist.py --help
python scripts/tools/train_s10_v4_optimal_consolidate.py --help
python scripts/tools/es_s10_v4_vx_zero_interference.py --help
python scripts/tools/es_s10_v4_axis_col_polish.py --help
```

## 4. 1000 Hz MuJoCo 双平台实测结果（Linux + Windows）

### 4.1 官方四项验收标准配对对比（`full_fsm`，双平台 8/8 全部通过）

| 测试工况 | 指令 `(vx, vy, wz)` | 原厂 `policy.onnx` | 本方案 `policy.onnx`（Linux / Windows） | 关节发热 `∑τ²` / 最高单关节 RMS | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `zero_hold` (10 s) | `(0, 0, 0)` | 漂移 `0.148 m` (`dyaw=-3.44°`) | 漂移 **`0.0053 m`** (`dyaw=-0.91°`) | **`62.6`**（原厂 `191.2`，**`-67.3%`**）/ `4.67 Nm` | PASS |
| `si_lin_x_pos_005` | `(+0.05, 0, 0)` | `vx = +0.0125 m/s` (`dyaw=-3.88°`) | **`vx = +0.0540 m/s`** (`dyaw=-2.05°`) | **`69.5`**（原厂 `187.4`，**`-62.9%`**）/ `4.86 Nm` | PASS |
| `si_lin_x_neg_005` | `(-0.05, 0, 0)` | `vx = -0.0412 m/s` (`dyaw=-3.00°`) | **`vx = -0.0656 m/s`** (`dyaw=+0.50°`) | **`71.6`**（原厂 `194.8`，**`-63.2%`**）/ `4.64 Nm` | PASS |
| `si_lin_y_pos_005` | `(0, +0.05, 0)` | `vy = +0.0001 m/s`（不动） | **`vy = +0.0420 / +0.0423 m/s`** (`dyaw=-0.94°/-0.96°`) | **`260.1 / 259.5`**（限值 `≤385`）/ **`6.34 / 6.32 Nm`** | PASS |
| `si_lin_y_neg_005` | `(0, -0.05, 0)` | `vy = +0.0001 m/s`（不动） | **`vy = -0.0549 / -0.0550 m/s`** (`dyaw=-1.13°/-1.08°`) | **`294.9 / 294.7`**（限值 `≤385`）/ **`6.07 Nm`** | PASS |
| `si_ang_z_pos_005` | `(0, 0, +0.05)` | `wz = -0.0057 rad/s`（反转） | **`wz = +0.0502 rad/s`**（漂移 `0.053 / 0.048 m`） | **`218.1 / 218.2`**（限值 `≤235`）/ **`5.50 / 5.51 Nm`** | PASS |
| `si_ang_z_neg_005` | `(0, 0, -0.05)` | `wz = -0.0057 rad/s`（锁死） | **`wz = -0.0507 / -0.0499 rad/s`**（漂移 `0.076 / 0.072 m`） | **`206.4 / 205.4`**（限值 `≤235`）/ **`5.12 Nm`** | PASS |
| `/STEER = 0.05` 双口径 | `vx=0.075 / vy=0.025 / wz=0.030` | `+0.0286 / +0.0001 / -0.0057` | **`+0.0815 / +0.0269 / +0.0345`**（双平台一致） | 三轴正常起步，扫频严格单调 | PASS |
| `nominal_vx_050` | `(+0.50, 0, 0)` | `vx = +0.4534`, Roll `0.26°`, `dyaw=-5.48°` | **`vx = +0.5298`**, Roll **`0.33°`**, `dyaw=` **`-0.65°`** | **`104.7`**（原厂 `182.3`，**`-42.6%`**）/ **`4.89 Nm`** | PASS |
| `nominal_vy_040` | `(0, +0.40, 0)` | `vy = +0.4298`, `∑τ² = 952.3` | **`vy = +0.4275 / +0.4294`**, `∑τ² =` **`616.0 / 615.1`** | **`616.0 / 615.1`**（原厂 `952.3`，**`-35.3%`**）/ **`11.21 / 11.19 Nm`** | PASS |
| 6 项地形越障 | `track / 8,12,16cm梯 / 12cm箱 / 15°坡` | `8.90 / 1.74(Win 1.42) / 0.60 / 0.60 / 0.47 / 6.61 m` | Linux **`11.57 / 2.20 / 0.98 / 0.56 / 0.81 / 8.25 m`**<br>Win **`11.57 / 4.49 / 1.06 / 0.57 / 0.84 / 8.25 m`** | `6/6` 零跌倒，官方 Gate 2 通过 | PASS |

### 4.2 四轮真实离地步态、36 场景 `condim=6` 矩阵与松手回零测试（`eval_s10_v4_master_gate.py`）

- **四轮清晰离地对角步态**：`vy = +0.05` 四轮 `p75` 抬轮高度 **`[65.5, 62.9, 77.3, 60.3] mm`**（Win `[64.9, 62.5, 77.0, 62.0] mm`，`2.0 Hz`），`vy = -0.05` 为 **`[53.5, 59.5, 60.4, 66.8] mm`**（`2.12–2.25 Hz`）；`wz = ±0.05` 为 **`41.6–62.9 mm`**（`2.0–2.25 Hz`），无跛行、无拖地死区。
- **36 场景 `condim=6` 高摩擦与延迟矩阵**：Linux 与 Windows 均达成 **`36/36` 零跌倒**，严格精度通过 **Linux `28/36 (77.8%)` / Windows `27/36 (75.0%)`**。关键复合工况表现：
  - 真实橡胶地 + 静摩擦 + 15 ms 延迟 + 1.5 kg 负载（`real_rubber_floor_vy±0.05`）：Linux `+0.0454 / -0.0478 m/s`（偏航 `+3.0° / +1.4°`），Windows `+0.0461 / -0.0481 m/s`（偏航 `+2.6° / +1.3°`），四轮抬腿 `52.5–68.2 mm`；
  - 极端粗糙地面（`mu=1.8` + 静摩擦 `0.45 Nm` + 20 ms 延迟 + 3 kg 负载，`real_harsh_floor_vy±0.05`）：Linux `+0.0417 / -0.0486 m/s`（偏航 `+1.7° / +4.1°`），Windows `+0.0422 / -0.0483 m/s`（偏航 `-0.2° / +4.0°`），四轮抬腿 `53.4–67.2 mm`；
  - 20 ms 通信延迟（`delay_20ms_vy±0.05`）：Linux `+0.0523 / -0.0556 m/s`（偏航 `+1.3° / -2.7°`），Windows `+0.0528 / -0.0555 m/s`（偏航 `+1.0° / -2.5°`）。
- **低速松手回零迟滞序列（`0 -> +0.05 -> 0 -> -0.05 -> 0`）**：`vy` 与 `wz` 两条序列共 4 段松手回零后均立刻四轮落地稳停（**`air_ratio = 0.00`**），不再出现原地持续踏步；受控轴残余速度 `|vy| ≤ 0.0048 m/s`、`wz ≈ 0`，回零段发热降至 **`48.2–69.0 Nm²`**（Windows `48.4–91.3 Nm²`，仅 `y_seq` 第一段回零偏航 `+3.06°/+3.08°` 略高于内部 `3.0°` 严苛阈值）。
- **`COM_y = 0.0` 对称质心测试**：零速工况四轮完全接地（`p75 = [0,0,0,0]`，`∑τ² = 52.5 Nm²`，`dyaw = +0.94°`），`wz = +0.05` 严格通过（`+0.0450 rad/s`，`dx = +0.050 m`），`vy = ±0.05` 四轮正常抬腿不跌倒。
- **双协议一致性、活跃发热与 84 场景综合评测**：
  - `fast` 启动下六轴 `±0.05` 响应为 `+0.0524 / -0.0633 / +0.0423 / -0.0544 / +0.0506 / -0.0527`，`fast_zero_hold` 漂移 `0.006 m`（`dx=+0.005, dy=-0.003 m`）、偏航 `+0.2°`、发热 `66.7 Nm²`；
  - 活跃巡航与越障总发热：Linux **`516.2` vs 原厂 `610.9`（`-15.50%`，10/16 关节更低）**，Windows **`529.0` vs 原厂 `622.6`（`-15.04%`，10/16 关节更低）**；
  - 84 场景综合测试：Linux **`0/84` 跌倒**（10 项双速越障 `10/10`、42 组域随机化 `0/42` 跌倒、11 项动态遥控与急停 `11/11` 无跌倒，`1.0 -> 0 m/s` 急停 `0.505 s` 稳停）；Windows `42/42` 域随机化与 `11/11` 动态急停（`0.515 s`）均零跌倒，10 项双速越障中 `9/10` 存活（高速 12 cm 台阶 `obs_stairs_12cm_150` 在 Linux 存活 `4.55 m`、在 Windows 因浮点轨迹分叉出现 1 次跌倒）。
