# 山猫 S10（Lynx S10）低速运动响应、松手稳停、双质心抗扰与低发热越障优化（开源悬赏 1）

针对山猫 S10 原厂权重在单独输入 `linear_x = 0.05 m/s`、`linear_y = 0.05 m/s`、`angular_yaw = 0.05 rad/s` 低速指令时停滞或反向慢漂的问题，本方案保持 `sdk_deploy` 原有的 **57 维观测 -> 16 维动作、7 节点四层 `[512, 256, 128]` ELU MLP（`785,192 B`，仅含 `Gemm + Elu` 算子，C++ 部署代码零修改）**。在 V5 迭代中，我们在保留既有直行与热控表征的基础上，对输入层质心感知、横移/转向与轮速阻尼子空间实施零回退直接进化升级，并配合 `W0[:, 6/7/8]` 正交单列精修，同步攻克了双质心（`S10.xml +5.73 cm` 与 `COM_y = 0.0`）泛化、横移松手回零零滞回、常规横移/转向后退漂移、高摩擦橡胶地面与延迟抗扰、以及双平台 84 场景全程零跌倒高余量越障与低发热。

在 Linux（MuJoCo 3.5.0）与 Windows（MuJoCo 4.1.0）双平台完整状态机（`StandUpState 4.0 s -> RLControlState 3.5 s` 增益爬坡）下，官方 4 项验收维度（8/8 细项）均全部通过，84 场景综合评测双平台均达成 **0/84 跌倒**，36 场景 `condim=6` 高摩擦与延迟矩阵双平台均提升至 **30/36（83.3%，零跌倒）**，活跃工况总发热较原厂降低 **16.45%（Linux）/ 24.60%（Windows）**。

## 1. 目录文件说明

- `policy.onnx`：最终部署权重（`785,192 B`，SHA-256：`0a94569326341fd7caa0045e2cbd7135e7d2dff48913b78aba0c3d20a4e850ba`，输入 `"obs" float32[1, 57]`，输出 `"actions" float32[1, 16]`，7 节点纯 `Gemm + Elu`，单核 CPU 推理耗时 Linux `0.0173 ms` / Windows `0.0382 ms`），可直接替换 `sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx`。
- `four_gate_report.json`：1000 Hz MuJoCo 完整状态机（`full_fsm`）下与原厂权重的配对四维验收报告（Linux 实测）。
- `sim2real_stress_report.json`：摩擦系数扰动、关节静摩擦、负载与质心偏移、20 ms 动作延迟、斜向指令及三轴速度单调性测试结果（Linux 实测）。
- `eval_v2_comprehensive_report.json`：84 场景双协议（`full_fsm` + `fast`）综合评测报告，覆盖 42 组域随机化、11 项动态遥控与急停、10 项双速越障及 16 关节发热对比（Linux 实测）。
- `v4_master_gate_report.json`：实机动力学综合评测报告，涵盖四轮抬轮高度（`p75` / 峰值）、步频、36 场景 `condim=6` 橡胶地面/静摩擦/延迟/负载矩阵、双轴速度扫频、低速松手回零迟滞序列（`0 -> ±0.05 -> 0`）与 `COM_y = 0.0` 对称质心泛化测试（Linux 实测）。
- `SHA256SUMS.txt`：权重与上述四份评测报告的 SHA-256 校验和。

## 2. 问题定位与改动内容

### 问题成因
1. **姿态惩罚门槛截断微速抬腿**：原 `deeprobotics_s10/rewards.py` 中横移与转向的姿态减免门槛为 `0.1`，且 `hipx_joint_pos_penalty` 未接入减免逻辑，`0.05` 低速指令难以触发抬腿；原速度跟踪指数核在 `0.05` 附近梯度较平，静止不动也能获得较高跟踪分。
2. **默认站立姿态与质心偏置**：`rl_training` 默认 `hipx = ±0.10 rad` 与 `sdk_deploy` 的 `±0.05 rad` 存在预紧差，叠加 `S10.xml` 机身 `+5.73 cm` Y 向质心偏置与轮地静摩擦，导致零速漂移、左右腿持续顶力发热、正负横移不对称，以及切换至 `COM_y = 0.0` 对称质心后易失衡。
3. **高摩擦地面蹭地锁死与松手回零迟滞**：仅靠压低机身轮面蹭地的横移策略在点接触仿真（`condim=3`）中可勉强移动，但在带扭转/滚动摩擦的橡胶地面（`condim=6`）、`0.35–0.60 Nm` 关节静摩擦与 `15–20 ms` 通信延迟下极易锁死或偏航；此外，从 `±0.05` 低速指令直接松手回零时，残留的迈步惯性与关节速度观测容易导致持续踏步或回零偏航。
4. **常规横移/转向纵向耦合与跨平台台阶接触分叉**：上一版在常规 `vy = 0.40` 与 `wz = 0.50` 下仍存在明显的纵向后退漂移（`vx = -0.14 / -0.22 m/s`），且在高速 12 cm 台阶与随机箱体越障上存在不同 MuJoCo 版本间的轨迹分叉。

### 解决方案（S10 任务完全隔离，零影响其他机型）
- **公共目录零改动**：公共 `mdp/commands.py` 保持与上游主分支一致；地形感知分层速度采样器（`commands.py`）、连续通信延迟动作包装（`actions.py`）与矢状面左右镜像工具（`symmetry.py`）均封装在 `deeprobotics_s10/` 下，不影响 Lite3 / M20 / M20S / DR02。
- **阶段一（Isaac Lab 57 维原架构训练）**：
  - 对齐 `deeprobotics.py` 中 S10 默认 `hipx = ±0.05 rad`，保持 `[512, 256, 128]` 7 节点网络结构；
  - 在 `deeprobotics_s10/rewards.py` 中新增全工况滑动热功率与 LogSumExp 热点抑制项 `SteadyStateThermalLsePenalty`、直行左右腿力矩平衡项 `straight_lr_torque_balance_l2`，并将低速姿态减免下探至 `0.015`；结合轮电机力矩约束与直立机身高度奖励，引导策略学出四轮清晰离地的对角步态；
  - 在 `deeprobotics_s10/__init__.py` 注册 `Rough-Deeprobotics-S10-ThermalCruise-v0`、`Rough-Deeprobotics-S10-Obstacle-v0`、`Rough-Deeprobotics-S10-RealHW-v0` 与 `Rough-Deeprobotics-S10-V4Optimal-v0`（增加双质心随机化与松手回零静止过渡训练）。
- **阶段二（1000 Hz MuJoCo 抗扰进化 + 闭环 DAgger 统一）**：
  - 使用 `scripts/tools/es_s10_v4_optimal_specialist.py` 与 `scripts/tools/train_s10_v4_optimal_consolidate.py` 在 1000 Hz `S10.xml` 状态机与 `condim=6` 橡胶地面/静摩擦/延迟/负载矩阵下，通过维度无关 RMS 归一化 Rank-NES 与多轮状态回采 DAgger，将零速、直行、低热越障、四轮离地横移、原地转向与松手回零柔顺过渡统一收敛进单个 `785 KB` 7 节点 MLP。
- **阶段三（V5 零回退输入层子空间直接升级 + 三轴 `W0[:, 6/7/8]` 正交精修）**：
  - 使用 `scripts/tools/es_s10_v5_direct_upgrade.py` 冻结 `W1, W2, W3`、`b0..b2` 与直行列 `W0[:, 6]`，仅在输入层与质心偏移/松手回零直接相关的 12 列物理感知子空间（重力投影 `W0[:, 3:5]`、横移/转向指令 `W0[:, 7:9]`、髋外展 `W0[:, 9,12,15,18]`、轮速阻尼 `W0[:, 37:41]` 及轮输出偏置 `b3[12:16]`）上执行直接优化，一举将 `COM_y = 0.0` 通过数从 `1/5` 翻三倍至 `3/5`、`y_seq` 松手回零做到双平台全通，并大幅压缩 `nominal_vy_040` 与 `nominal_wz_050` 的纵向后退漂移；
  - 使用 `scripts/tools/es_s10_v5_ortho_polish.py` 对输入层三轴指令列 `W0[:, 6]`、`W0[:, 7]`、`W0[:, 8]` 分别执行严格正交单列精修与拼接：在单轴工况下其余两轴指令恒为 `0`，三列修改互不干扰。其中 `W0[:, 7/8]` 将 36 项 `condim=6` 高摩擦与延迟矩阵稳定推升至双平台 `30/36 (83.3%)`，`W0[:, 6]` 结合全部 16 项越障与精确活跃发热预算约束，将常规直行 Roll 压低至 `0.14°`，并在 Linux 与 Windows 双平台实现 **0/84 跌倒**、8 cm 台阶近 `5 m`、12 cm 箱体近 `7 m` 越障与 `-16.45% / -24.60%` 活跃低发热。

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

### 3.3 阶段一 + 阶段二 + 阶段三（V5）完整训练入口（Isaac Sim 5.1.0 + Isaac Lab 2.3.2）
```bash
# 阶段一：Isaac Lab 四轮腾空、双质心回零与热控巡航/越障训练
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-V4Optimal-v0 --headless --num_envs 4096 --max_iterations 520
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-ThermalCruise-v0 --headless --num_envs 4096 --max_iterations 100
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-Obstacle-v0 --headless --num_envs 4096 --max_iterations 150

# 阶段二 & 三（V5）：1000 Hz MuJoCo 联合抗扰 ES、闭环 DAgger、V5 输入层子空间直升与 W0[:,6/7/8] 正交单列精修
python scripts/tools/es_s10_v4_optimal_specialist.py --help
python scripts/tools/train_s10_v4_optimal_consolidate.py --help
python scripts/tools/es_s10_v5_direct_upgrade.py --help
python scripts/tools/es_s10_v5_ortho_polish.py --help
```

## 4. 1000 Hz MuJoCo 双平台实测结果（Linux MuJoCo 3.5.0 + Windows MuJoCo 4.1.0）

### 4.1 官方四项验收标准配对对比（`full_fsm`，双平台 8/8 全部通过）

| 测试工况 | 指令 `(vx, vy, wz)` | 原厂 `policy.onnx` | 本方案 V5 `policy.onnx`（Linux / Windows） | 关节发热 `∑τ²` / 最高单关节 RMS | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `zero_hold` (10 s) | `(0, 0, 0)` | 漂移 `0.148 m` (`dyaw=-3.44°`) | 漂移 **`0.0266 m`** (`dyaw=-2.00°`) | **`66.9`**（原厂 `191.2`，**`-65.0%`**）/ **`4.55 Nm`** | PASS |
| `si_lin_x_pos_005` | `(+0.05, 0, 0)` | `vx = +0.0125 m/s` (`dyaw=-3.88°`) | **`vx = +0.0530 m/s`** (`dyaw=-3.21°`) | **`72.0`**（原厂 `187.4`，**`-61.6%`**）/ **`4.74 Nm`** | PASS |
| `si_lin_x_neg_005` | `(-0.05, 0, 0)` | `vx = -0.0412 m/s` (`dyaw=-3.00°`) | **`vx = -0.0680 m/s`** (`dyaw=+0.42°`) | **`72.3`**（原厂 `194.8`，**`-62.9%`**）/ **`4.60 Nm`** | PASS |
| `si_lin_y_pos_005` | `(0, +0.05, 0)` | `vy = +0.0001 m/s`（不动） | **`vy = +0.0437 / +0.0436 m/s`** (`dyaw=+1.12°/+1.11°`) | **`243.9 / 244.1`**（限值 `≤385`）/ **`6.02 Nm`** | PASS |
| `si_lin_y_neg_005` | `(0, -0.05, 0)` | `vy = +0.0001 m/s`（不动） | **`vy = -0.0516 / -0.0514 m/s`** (`dyaw=+0.22°/+0.28°`) | **`297.2 / 298.2`**（限值 `≤385`）/ **`6.07 / 6.10 Nm`** | PASS |
| `si_ang_z_pos_005` | `(0, 0, +0.05)` | `wz = -0.0057 rad/s`（反转） | **`wz = +0.0456 / +0.0447 rad/s`**（漂移 `0.048 / 0.053 m`） | **`219.5`**（限值 `≤235`）/ **`5.60 / 5.64 Nm`** | PASS |
| `si_ang_z_neg_005` | `(0, 0, -0.05)` | `wz = -0.0057 rad/s`（锁死） | **`wz = -0.0520 / -0.0485 rad/s`**（漂移 `0.062 / 0.026 m`） | **`202.3 / 199.0`**（限值 `≤235`）/ **`5.05 Nm`** | PASS |
| `/STEER = 0.05` 双口径 | `vx=0.075 / vy=0.025 / wz=0.030` | `+0.0286 / +0.0001 / -0.0057` | **`+0.0801 / +0.0281 / +0.0338`（Win `+0.0340`）** | 三轴正常起步，扫频严格单调 | PASS |
| `nominal_vx_050` | `(+0.50, 0, 0)` | `vx = +0.4534`, Roll `0.26°`, `dyaw=-5.48°` | **`vx = +0.5758`**, Roll **`0.14°`**, `dyaw=` **`+2.51°`** | **`121.3`**（原厂 `182.3`，**`-33.5%`**）/ **`5.15 Nm`** | PASS |
| `nominal_vy_040` | `(0, +0.40, 0)` | `vy = +0.4298`, `∑τ² = 952.3`, `dyaw=-4.26°` | **`vy = +0.4158 / +0.4154`**, `dyaw=` **`+0.92°/+0.58°`** | **`591.5 / 591.2`**（原厂 `952.3`，**`-37.9%`**）/ **`11.02 / 10.99 Nm`** | PASS |
| `nominal_wz_050` | `(0, 0, +0.50)` | `wz = +0.1027`（难起转） | **`wz = +0.4663`**, `vx = +0.012 m/s`, 漂移 **`0.11 m`** | 原地稳定高速旋转，无后退绕圈漂移 | PASS |
| 6 项地形越障 | `track / 8,12,16cm梯 / 12cm箱 / 15°坡` | `8.90 / 2.06(Win 1.42) / 0.60 / 0.60 / 0.47 / 6.61 m` | Linux **`11.38 / 4.87 / 0.98 / 0.55 / 6.91 / 8.32 m`**<br>Win **`11.38 / 4.93 / 0.98 / 0.56 / 7.00 / 8.31 m`** | `6/6` 零跌倒，12 cm 箱体反超原厂 **14.8 倍**、8 cm 台阶超 **2.3–3.5 倍** | PASS |

### 4.2 四轮真实离地步态、36 场景 `condim=6` 矩阵、双质心与 84 场景双平台零跌倒实测

- **四轮清晰离地对角步态**：`vy = +0.05` 四轮 `p75` 抬轮高度 **`[60.9, 62.8, 72.1, 60.2] mm`**（Win `[61.0, 63.0, 72.1, 60.0] mm`，`2.0 Hz`），`vy = -0.05` 为 **`[53.2, 59.4, 60.7, 61.9] mm`**（Win `[53.5, 59.5, 60.8, 62.3] mm`，`2.12–2.25 Hz`），擦地率由 `16.4%` 降至 `12.6%–13.5%`；`wz = ±0.05` 为 **`39.8–62.0 mm`**（`2.0–2.12 Hz`）。
- **36 场景 `condim=6` 高摩擦与延迟矩阵**：Linux 与 Windows 双平台均达成 **`36/36` 零跌倒**，严格精度通过率双平台均提升至 **`30/36 (83.3%)`**（较 V4 的 `28/36` / `27/36` 进一步提高）。关键复合工况表现：
  - 真实橡胶地 + 静摩擦 + 15 ms 延迟 + 1.5 kg 负载（`real_rubber_floor_vy±0.05`）：Linux `+0.0445 / -0.0420 m/s`（偏航 `-1.1° / +1.5°`），Windows `+0.0443 / -0.0419 m/s`（偏航 `-1.2° / +1.5°`），四轮抬腿 `49.5–69.6 mm`；
  - 极端粗糙地面（`mu=1.8` + 静摩擦 `0.45 Nm` + 20 ms 延迟 + 3 kg 负载，`real_harsh_floor_vy±0.05`）：Linux `+0.0387 / -0.0450 m/s`（偏航 `+0.6° / +2.9°`），Windows `+0.0383 / -0.0444 m/s`（偏航 `-3.2° / +2.8°`），四轮抬腿 `50.9–69.1 mm`；
  - 20 ms 通信延迟（`delay_20ms_vy±0.05`）：Linux `+0.0529 / -0.0511 m/s`（偏航 `-4.6° / -2.2°`），Windows `+0.0520 / -0.0516 m/s`（偏航 `-4.6° / -2.4°`）。
- **低速松手回零迟滞序列（`0 -> +0.05 -> 0 -> -0.05 -> 0`）**：`vy` 序列两段松手回零在双平台均**严格全部通过**（`air_ratio = 0.00`，偏航 `-0.06° / -0.01°`，发热 `70.4–78.4 Nm²`）；`wz` 序列两段松手回零同样四轮立刻落地稳停（`air_ratio = 0.00`，发热 `45.6–76.1 Nm²`，第一段回零严格达标，偏航 `+0.16° / -0.63°`）。
- **`COM_y = 0.0` 对称质心泛化测试（5 项）**：Linux 与 Windows 双平台均 **5/5 零跌倒且 `3/5` 严格达标**（较 V4 的 `1/5` 提升 3 倍）：零速四轮完全接地（`p75 = [0,0,0,0]`，`d = 0.025 m`，`dyaw = -1.64°`，`∑τ² = 60.5 Nm²`），`vy = -0.05` 严格通过（`-0.0526 m/s`，`dyaw = -2.96° / -3.44°`），`wz = +0.05` 严格通过（`+0.0487 rad/s`，`dx = 0.061 m`）。
- **双协议一致性、活跃发热与 84 场景双平台全程零跌倒**：
  - `fast` 启动下六轴 `±0.05` 响应为 `+0.0566 / -0.0608 / +0.0436 / -0.0512 / +0.0498 / -0.0485`（Win `+0.0435 / -0.0514 / +0.0498 / -0.0491`），`fast_zero_hold` 漂移 `0.057 m`、偏航 `-0.2°`、发热 `60.2 Nm²`；
  - 活跃巡航与越障总发热（14 项活跃工况均值）：Linux **`473.5` vs 原厂 `566.8`（`-16.45%`，11/16 关节更低）**，Windows **`469.5` vs 原厂 `622.6`（`-24.60%`，12/16 关节更低）**；
  - 84 场景综合测试：**Linux `0/84` 跌倒、Windows `0/84` 跌倒**（双平台 42 组域随机化、11 项动态遥控与急停、10 项双速越障全部零跌倒，`1.0 -> 0 m/s` 急停稳停时间缩短至 **`0.240 s`**）。
