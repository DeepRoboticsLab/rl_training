# 山猫 S10（Lynx S10）低速运动响应与实机抗扰优化（开源悬赏 1）

针对山猫 S10 原厂权重在单独输入 `linear_x = 0.05 m/s`、`linear_y = 0.05 m/s`、`angular_yaw = 0.05 rad/s` 低速指令时响应停滞或反向漂移的问题，本方案保持 `sdk_deploy` 原生 **57 维观测 -> 16 维动作、7 节点四层 `[512, 256, 128]` ELU MLP（`785,192 B`，纯 `Gemm + Elu` 算子，C++ 部署代码零修改）**，通过阶段一（Isaac Lab 真实四轮腾空低速步态 + 热控巡航/越障微调）与阶段二（1000 Hz MuJoCo `condim=6` 真实橡胶地面/通信延迟域随机化进化优化 + 三轴同源闭环 DAgger 蒸馏 + 输入层列正交零干扰精修），在 Linux 与 Windows 双平台完整状态机（`StandUpState 4.0 s -> RLControlState 3.5 s` 增益爬坡）下全部通过官方 4 项验收维度（8/8 细项），并在 `vy ± 0.05` 与 `wz ± 0.05` 工况下输出稳定的四轮真实离地对角步态。

## 1. 目录文件说明

- `policy.onnx`：最终部署权重（`785,192 B`，SHA-256：`b94c3c490e09c7312c7e42aaade571386928433b15e9f635a40e86d498ad350a`，输入 `"obs" float32[1, 57]`，输出 `"actions" float32[1, 16]`，7 节点纯 `Gemm + Elu`，单核 CPU 推理耗时 Linux `0.0237 ms` / Windows `0.0257 ms`），可直接替换 `sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx`。
- `four_gate_report.json`：1000 Hz MuJoCo 完整状态机（`full_fsm`）下与原厂基线的配对四维验收报告。
- `sim2real_stress_report.json`：摩擦系数扰动、关节静摩擦、负载与质心偏移、20 ms 动作延迟、斜向指令及三轴速度单调性测试结果。
- `eval_v2_comprehensive_report.json`：84 场景双协议（`full_fsm` + `fast`）综合评测报告，覆盖 42 组域随机化、11 项动态遥控与急停、10 项双速越障及 16 关节发热对比。
- `v3_realhw_gate_report.json`：实机动力学专项评测报告，包含四轮离地高度（`p75` / 峰值）、摆动步频、接地侧向拖磨占比及 36 场景 `condim=6` 严苛实机压力矩阵（橡胶地面、扭转/滚动摩擦、关节静摩擦、10/15/20 ms 延迟、+3 kg 负载与 `Kp -15%`）。
- `SHA256SUMS.txt`：权重与上述四份评测报告的 SHA-256 校验和。

## 2. 问题定位与核心改动

### 关键成因
1. **姿态惩罚门槛截断微速抬腿**：原 `deeprobotics_s10/rewards.py` 中横移与转向姿态减免门槛为 `0.1`，且 `hipx_joint_pos_penalty` 未接入减免逻辑，导致 `0.05` 低速横移与原地转向被持续压制。
2. **粗尺度跟踪核与默认关节位姿偏差**：原指数核在 `0.05` 附近梯度极弱；同时 `rl_training` 默认 `hipx = ±0.10 rad` 与 `sdk_deploy` 的 `±0.05 rad` 存在预紧差，叠加 `S10.xml` 机身 `+5.73 cm` Y 向质心偏置与轮地静摩擦，引起零速漂移及正负横移不对称。
3. **伪低速轮面蹭地在高摩擦实机地面失效**：若策略仅靠压低机身与轮面侧向蹭地完成低速横移，在普通点接触仿真（`condim=3`）中虽能达标，但面对真实橡胶地面的扭转/滚动摩擦（`condim=6`）、`0.35–0.60 Nm` 关节静摩擦及 `15–20 ms` CAN 通信延迟时极易锁死或大幅偏航；只有让四只轮子以 `2.0–2.3 Hz` 频率真实离地交替迈步，才能跨过静摩擦死区。

### 解决方案（S10 任务完全隔离，零影响其他机型）
- **公共目录零改动**：公共 `mdp/commands.py` 保持与上游主分支一致；地形感知分层速度采样器（`commands.py`）、连续通信延迟动作包装（`actions.py`）与精确矢状面左右镜像工具（`symmetry.py`）均独立封装在 `deeprobotics_s10/` 下，不影响 Lite3 / M20 / M20S / DR02。
- **阶段一（Isaac Lab 57 维原架构训练）**：
  - 对齐 `deeprobotics.py` 中 S10 默认 `hipx = ±0.05 rad`，保持原生 `[512, 256, 128]` 7 节点网络结构；
  - 在 `deeprobotics_s10/rewards.py` 中新增全工况滑动热功率与 LogSumExp 热点抑制项 `SteadyStateThermalLsePenalty`、直行左右腿力矩平衡项 `straight_lr_torque_balance_l2`，并将低速姿态减免下探至 `0.015`；结合轮电机力矩约束与直立机身高度奖励（`base_z ≈ 0.41 m`），避免深蹲前后台轮对拉的高耗能局部极小值，直接学出四轮清晰离地的对角小跑步态；
  - 在 `deeprobotics_s10/__init__.py` 注册 `Rough-Deeprobotics-S10-ThermalCruise-v0`、`Rough-Deeprobotics-S10-Obstacle-v0` 与 `Rough-Deeprobotics-S10-RealHW-v0` 任务。
- **阶段二（1000 Hz MuJoCo 实机压力优化 + 同源闭环 DAgger + 列正交零干扰精修）**：
  - 使用 `scripts/tools/es_s10_v3_airborne_specialist.py` 在 1000 Hz `S10.xml` 精确状态机与 `condim=6` 橡胶地面/静摩擦/延迟/负载矩阵下，通过单调线搜索 Rank-NES 优化 `vy` 四轮腾空步态与低发热 `wz` 转向步态；
  - 使用 `scripts/tools/train_s10_v3_realhw_consolidate.py` 执行多轮闭环 DAgger，将三轴同源教师（零速/直行/全地形越障、`vy` 四轮腾空、`wz` 低发热转向）统一蒸馏回单个原生 7 节点 `785 KB` MLP，并将 `cmd_vy = cmd_wz = 0`（含 3.5 s 爬坡与动态停稳段）严格路由至零速热控教师，避免零速样本被横移步态污染；
  - 使用 `scripts/tools/es_s10_v3_vx_zero_interference.py` 仅针对输入层第 6 列 `W0[:, 6]`（512 个参数）微调巡航横滚角与越障余量；由于 `vy/wz/zero_hold` 工况下 `cmd_vx = 0`，该子空间对所有横移、转向、静止及 36 项严苛压力测试在数值上保持比特级零干扰。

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
pip install onnx onnxruntime mujoco pytest
pytest tests/test_s10_bounty1.py -v

# 1. 官方四项验收标准配对评测（含 15 项 Sim2Real 压力测试与三轴速度扫描）
python scripts/tools/eval_s10_bounty1_mujoco.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline-onnx /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8 \
  --out /tmp/four_gate_report.json \
  --stress-out /tmp/sim2real_stress_report.json

# 2. 实机动力学专项评测（四轮抬腿高度、步频、36 场景 condim=6 严苛实机矩阵与双轴扫频）
python scripts/tools/eval_s10_v3_realhw_gate.py \
  --onnx policies/s10_bounty1/policy.onnx \
  --baseline /path/to/sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx \
  --xml /path/to/sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml \
  --workers 8 \
  --out-json /tmp/v3_realhw_gate_report.json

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
# 阶段一：Isaac Lab 四轮腾空实机抗扰与热控巡航/越障训练
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-RealHW-v0 --headless --num_envs 4096 --max_iterations 300
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-ThermalCruise-v0 --headless --num_envs 4096 --max_iterations 100
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Rough-Deeprobotics-S10-Obstacle-v0 --headless --num_envs 4096 --max_iterations 150

# 阶段二：1000 Hz MuJoCo 实机抗扰 ES、闭环 DAgger 统一蒸馏与 W0[:,6] 零干扰精修
python scripts/tools/es_s10_v3_airborne_specialist.py --help
python scripts/tools/train_s10_v3_realhw_consolidate.py --help
python scripts/tools/es_s10_v3_vx_zero_interference.py --help
```

## 4. 1000 Hz MuJoCo 双平台实测结果（Linux + Windows）

### 4.1 官方四项验收标准配对对比（`full_fsm`，双平台 8/8 全部通过）

| 测试工况 | 指令 `(vx, vy, wz)` | 原厂基线 `policy.onnx` | 本方案 `policy.onnx`（Linux / Windows） | 关节发热 `∑τ²` / 最高单关节 RMS | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `zero_hold` (10 s) | `(0, 0, 0)` | 漂移 `0.148 m` (`vx=-0.0158`) | 漂移 **`0.0172 m`** (`dyaw=+0.01°`) | **`68.1`**（原厂 `191.2`，`-64%`）/ `4.87 Nm` | PASS |
| `si_lin_x_pos_005` | `(+0.05, 0, 0)` | `vx = +0.0125 m/s` | **`vx = +0.0522 m/s`** (`dyaw=-0.7°`) | **`72.9`**（原厂 `187.4`，`-61%`）/ `4.84 Nm` | PASS |
| `si_lin_x_neg_005` | `(-0.05, 0, 0)` | `vx = -0.0412 m/s` | **`vx = -0.0596 m/s`** (`dyaw=+0.9°`) | **`71.9`**（原厂 `194.8`，`-63%`）/ `4.84 Nm` | PASS |
| `si_lin_y_pos_005` | `(0, +0.05, 0)` | `vy = +0.0001 m/s`（不动） | **`vy = +0.0433 / +0.0423 m/s`** (`dyaw=-4.0°/-4.1°`) | `280.3`（限值 `≤385`）/ **`6.37 Nm`** | PASS |
| `si_lin_y_neg_005` | `(0, -0.05, 0)` | `vy = +0.0001 m/s`（不动） | **`vy = -0.0597 m/s`** (`dyaw=-6.4°/-6.5°`) | `325.8`（限值 `≤385`）/ **`6.79 Nm`** | PASS |
| `si_ang_z_pos_005` | `(0, 0, +0.05)` | `wz = -0.0057 rad/s`（反转） | **`wz = +0.0420 / +0.0421 rad/s`**（漂移 `0.096 m`） | **`232.9`**（限值 `≤235`）/ **`5.55 Nm`** | PASS |
| `si_ang_z_neg_005` | `(0, 0, -0.05)` | `wz = -0.0057 rad/s`（锁死） | **`wz = -0.0435 rad/s`**（漂移 `0.111 m`） | **`226.6`**（限值 `≤235`）/ **`5.69 Nm`** | PASS |
| `/STEER = 0.05` 双口径 | `vy=0.025 / wz=0.030` | `+0.0001 / -0.0057` | **`+0.0287 / +0.0379`**（Win `+0.0288 / +0.0371`） | 双轴平稳启步，扫频严格单调 | PASS |
| `nominal_vx_050` | `(+0.50, 0, 0)` | `vx = +0.4534`, Roll `0.26°` | **`vx = +0.4973`**, Roll **`0.56° / 0.55°`** | **`172.2`**（原厂 `182.3`，`-5.5%`）/ **`5.01 Nm`** | PASS |
| `nominal_vy_040` | `(0, +0.40, 0)` | `vy = +0.4298`, `∑τ² = 952.3` | **`vy = +0.4324`**, `∑τ² =` **`663.3`** | **`663.3`**（原厂 `952.3`，**`-30.4%`**）/ **`10.97 Nm`** | PASS |
| 6 项地形越障 | `track / 8,12,16cm梯 / 12cm箱 / 15°坡` | `8.90 / 1.74 / 0.60 / 0.60 / 0.47 / 6.61 m` | **`12.69 / 4.72 / 0.94 / 0.53 / 5.72 / 8.81 m`** | `6/6` 零跌倒（12 cm 箱体反超原厂 12 倍） | PASS |

### 4.2 四轮真实离地步态与 36 场景 `condim=6` 实机严苛矩阵（`eval_s10_v3_realhw_gate.py`）

- **四轮清晰离地对角小跑**：`vy = +0.05` 四轮 `p75` 离地高度 **`[68.9, 63.4, 80.2, 67.4] mm`**（步频 `2.0–2.12 Hz`），`vy = -0.05` 为 **`[56.4, 62.6, 58.6, 76.7] mm`**（`2.25 Hz`）；`wz = ±0.05` 四轮 `p75` 为 **`41.6–62.7 mm`**（`2.12–2.25 Hz`），无跛行、无拖地死区。
- **36 场景 `condim=6` 实机严苛压测**：Linux 与 Windows 均达成 **`36/36` 零跌倒、严格精度通过 `24/36 (66.7%)`**。其中关键复合实机场景全部通过：
  - 真实橡胶地 + 静摩擦 + 15 ms 延迟 + 1.5 kg 负载（`real_rubber_floor_vy±0.05`）：`vy = +0.0464 / -0.0580 m/s`，偏航仅 `+1.0° / -1.7°`，四轮抬腿 `40–59 mm`；
  - 极端粗糙地面（`mu=1.8` + 静摩擦 `0.45 Nm` + 20 ms 延迟 + 3 kg 负载，`real_harsh_floor_vy±0.05` 与 `wz±0.05`）：横移 `+0.0462 / -0.0536 m/s`（抬腿 `55–74 mm`），转向 `+0.0553 / -0.0400 rad/s`（抬腿 `41–60 mm`）全部通过；
  - 20 ms 通信延迟（`delay_20ms_vy±0.05`）：`+0.0551 / -0.0601 m/s`，偏航 `+4.6° / -4.5°`。
- **双协议一致性、活跃发热与 42 组域随机化**：
  - `fast` 站立启动下 6 轴 `±0.05` 响应为 `+0.0512 / -0.0609 / +0.0417 / -0.0599 / +0.0419 / -0.0420`，`fast_zero_hold` 仅 `62.8 Nm²`；
  - 活跃巡航与越障工况总发热：Linux **`584.0` vs 原厂 `610.9`（`-4.41%`）**，Windows **`588.2` vs 原厂 `622.6`（`-5.53%`）**；
  - 42 组 Sim2Real 域随机化 **`0/42` 跌倒**，11 项动态遥控与急停 **`11/11` 零跌倒**（`1.0 -> 0 m/s` 急停仅 `0.475 s` 稳停）。
