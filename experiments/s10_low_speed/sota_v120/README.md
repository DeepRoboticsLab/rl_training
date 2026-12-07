# S10任务1 v120：仿真候选与官方实机验证申请

[官方悬赏](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336) · [训练PR46](https://github.com/DeepRoboticsLab/rl_training/pull/46) · [SDK PR17](https://github.com/DeepRoboticsLab/sdk_deploy/pull/17) · [原申请帖](https://developer.deeprobotics.cn/community/t/1-s10-v59/348)

本次提交冻结候选`round120_selected`，申请官方实机低速响应、越障、步态和关节温度验证。**不是已完成全部验收的结论。**重点待验为步态平顺性/观感、16关节真实温升，详见[待验清单](PENDING_HARDWARE_VALIDATION.md)。原厂模型、历史v59/v110均保留作对照。

## 当前实现

在原厂衍生v110权重基础上继续开发；已有66列输入及全部隐藏/输出层在当前候选中精确保留。新增历史速度误差反馈列来自微调。辅助估计器单独训练，读10帧现有IMU、关节状态和上一动作，指令通道遮蔽；部署不读取真实速度、接触真值、地形编号或高度图。SDK输入589=9帧过去SDK57+当前SDK76，配套运行器兼容旧57/76维。连续恢复衰减和分轴恢复阈值改善已暴露扰动工况，未使用统一动作限速器。

训练采用官方地形族、载荷/质心/摩擦/噪声随机化与重复推扰。研发过程对历史估计、动作平滑、逐关节负载约束分别消融，负面结果保留；R119/R121/R122负载方案存在响应/漂移/波动权衡，没有混入当前模型。研究方法来源和适用边界见[evidence/sota_review.json](evidence/sota_review.json)。

## 冻结后同条件仿真

| 检查 | 当前v120 | 未修改原厂/说明 |
|---|---|---|
| 三单轴名义均速，指令各+0.05 | X0.048558m/s，Y0.049030m/s，Yaw0.050074rad/s | 每次其余两轴为0 |
| 新工况 | 103组Y+另33组×三轴，202/202正向、0摔倒 | 同种子原厂/v110对照；v110有2例摔倒 |
| 300官方地形：首次跨越/完成/失败 | 145 / 142 / 1 | 原厂73 / 73 / 1 |
| 原厂通过项丢失/新增失败 | 0 / 0 | 初始物理哈希相同；首次跨越只表示第一障碍带 |
| 1ms三轴、140s切轴、600s偏载扰动及常用速度 | 7例无摔倒 | 常用X0.5/Y0.3轨迹与原厂精确一致 |
| 600s侧移，3kg偏载、重复30N/3Nm推扰 | 均速0.021352m/s | 仍低于0.05目标，保留慢响应问题 |
| SDK/CPU/重导出 | 600帧native目标误差1.239e-7，旧57差0；独立CPU偏载轨迹差0；重导出ONNX字节一致 | 不依赖ROS或真实机器人运行 |

103组Y均速0.044113m/s，Y时序STD0.085723m/s，平均绝对X漂移0.002425m/s。与同条件v110相比，99个双方未摔倒新随机Y用例的波动、漂移、总τ²配对置信区间均跨零，**没有全面改善的证据**。部分电机RMS高于原厂；力矩不等于温度。与v110地形147项相比少2项首次跨越，但原厂73项全部保留。无摔倒不等于步态美观或温升验收。

[详细报告](report.html) · [逐项审计](evidence/independent_audit.json) · [逐关节CSV](evidence/joint_loads.csv) · [待验清单](PENDING_HARDWARE_VALIDATION.md)

## 模型和接口

ONNX：`work/artifacts/round120_selected/policy.onnx`，SHA256 `0c5f2eb25c6e7e6e8480d72fc963753df125641ad02fc9da91bf0725ddd4b0bd`。
检查点：`work/runs/round120_selected/candidate.pt`；JIT及元数据位于相同artifact目录。
SDK模型：`src/S10_sdk_deploy/policy/low_speed_factory_v120.onnx`，必须使用[配套SDK PR17](https://github.com/DeepRoboticsLab/sdk_deploy/pull/17)的589历史接口。默认原厂`policy.onnx`不变。

## 当前仿真提交与复现

当前公开范围为选定模型/检查点、训练与测试源码/配置、606次同条件独立仿真轨迹、21动态运行、10渲染视频、300候选地形记录和原厂对照。完整训练观测数据集、BC池及估计器训练标签没有上传，不影响所提交模型的离线推理与仿真结果复现。

```bash
python download_and_verify.py --directory verified
python -m zipfile -e verified/S10_Task1_v120_simulation_submission.zip verified
cd verified/S10_Task1_v120_simulation_submission
python3.11 -m venv cpu_env
cpu_env/bin/pip install -r requirements-cpu.txt
OMP_NUM_THREADS=1 cpu_env/bin/python work/round120/portable_replay.py
```

CPU回放不安装PyTorch/IsaacLab/ROS，检查三轴60s响应和3kg偏载60s原始轨迹，包含官方MJCF网格。完整仿真源码、参数及版本见work/与source_revisions.json。训练源码、配置与收集脚本开放供审阅；从头重建全部训练数据不是本次已提供的复现范围。另机训练需按记录安装上游IsaacLab环境并替换历史启动脚本的工作目录/Conda路径。

ONNX内publication_hold等字段保留冻结时的元数据，以保持已验证的模型字节不变；本次已授权提交仿真结果，官方验收和真实温度状态仍为未完成。
