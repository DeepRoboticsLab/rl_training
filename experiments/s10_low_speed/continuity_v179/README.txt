S10 任务1：我方模型连续性修复 v179（公开仿真提交，申请官方实机验证）

先阅读 report/report.html 与 report/receipt.json。
本包包含可直接加载的 ONNX / TorchScript 模型、配套 SDK 头文件、CPU 推理复现、完整指标与代表性原始轨迹。
配套训练 PR46、SDK PR17；未连接或操作实机。

本次改动
1. 修复 0.15 附近的硬退出与小跨轴指令造成的步频骤降。
2. 对学生网络按指令向量模长做 C1 压缩，保留 Y/旋转比例；反馈门控也使用一致的方向表示。
3. 侧移使用已通过官方地形回归的恢复配置，旋转占优时连续转入较早恢复；三轴 +0.05 的既有核心保持不变。

CPU 推理复现（不需要 GPU、MuJoCo 或机器人）
使用 Python 3.11，在已有 numpy 与 onnxruntime 环境运行：
  python verify_cpu_replay.py
如需安装依赖，可使用 requirements-cpu-tested.txt 中已测试的版本。
复现 12200 帧合成 SDK 状态，检查历史编码、步频/恢复、关节目标与 C++ 原生结果。
可选 --output <json路径> 保存本机结果。

MuJoCo 单工况复现
需 numpy、onnxruntime、mujoco、scipy，以及本地官方 S10 MJCF 和相对路径下的模型资源。
验证器采样物理步长 0.002 s，策略周期 0.02 s；1 ms 复测另见 evidence/one_ms_metrics.json。
示例（在已有 GPU 工作目录中，修改包路径）：
  venv_factory_cpu/bin/python <本包>/reproduce_case.py --xml rl_training/deep_robotics_model/S10/mjcf/S10.xml --suite loaded --case y_+0.0750 --output /tmp/s10_v179_recheck
其余工况名和物理参数在 validation/plans 中。不同版本/硬件的长时间闭环轨迹可能分化，先核对初始物理哈希和环境版本。

部署配对
本模型使用 589 输入与严格的 s10_continuous_dominance_v4 契约，并带显式的旋转优先恢复规则。
必须使用 SDK PR17 的新版运行器（本包 sdk/s10_policy_runner.hpp）；旧 SDK 应拒绝此模型。不要把它单独替换到旧公开 SDK 中。
本头文件已在官方 SDK x86 构建环境完成回放与旧模型兼容检查；ARM 和实机集成仍待验证。

训练来源和复现范围
继续微调现有原厂派生模型，没有从头训练。
权重检查点保留在 GPU 机器 /home/boomy/s10_low_speed/runs/round172_official_pilot/model_2599.pt。
SHA256: ee6d45269a214e2481e705b3b77affbf8f51051c1cb9fadb04847e3126a471e0
完整实验源、日志、所有原始轨迹保留在同机 round172、round177、round179、results 与 artifacts 目录。
source 中保留关键训练源快照，不能单靠这些快照重跑完整训练。另提供 export/ 中完整推理依赖与仅供推理的参数，可独立再导出 ONNX/TorchScript；不含训练观测集、BC 池、估计器训练标签或优化器。

验证结论与限制
498 项 MuJoCo 候选运行未跌倒。官方 300 项：147 通行、145 完成、1 个原厂已有失败工况；未丢失原厂或公开 v120 的通行/完成项目。
对照中部分原厂/v120 记录冻结复用，并逐工况核对相同初始物理哈希；报告明确区分了复用记录。
高段侧移仍有饱和与负载相关跟踪误差，未宣称整个区间严格单调或精确跟踪。
有些单关节转矩 RMS 增加。转矩是负载代理，不能替代真实温升。
实机步态观感、16 关节温升、ARM 集成及任务1官方验收仍待完成。

上游：DeepRoboticsLab/rl_training 与 DeepRoboticsLab/sdk_deploy。许可证如存在已原样附入 licenses。
