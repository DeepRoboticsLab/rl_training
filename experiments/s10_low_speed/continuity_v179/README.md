# S10 任务1：v179 连续性修复仿真提交

[报告](report/report.html) · [完整指标](report/receipt.json) · [同行冻结版本问题与我方修复](PEER_FINDINGS_AND_REPAIRS.md) · [官方实机待验清单](PENDING_HARDWARE_VALIDATION.md)

修复我方 v120 的 .15 硬退出、跨轴特征方向失真、小旋转引起的步频骤降；保留原有三轴 +.05 核心。589 输入必须配套 [SDK PR17](https://github.com/DeepRoboticsLab/sdk_deploy/pull/17) 的新版 v4 严格元数据运行器，旧 SDK 应拒绝此模型。原厂默认模型不变。

498 项候选 MuJoCo 扫速/切换/负载/扰动/1ms 测试无跌倒，对照共 1494 条记录（部分原厂/v120 冻结复用）。另有官方五类地形 300 条件：v179 147 通行/145 完成/1 个对照已有失败；原厂 73/73/1、v120 145/142/1。逐工况未丢失两份对照的通行或完成，未增加失败。不能将 147/300 解读为整个路线完成率；计数定义在报告内。

63000 帧旧运行器兼容检查逐字节一致；12200 帧 C++/Python/Torch 状态和目标一致性通过。保护的 +.05 核心与时钟保持对父版本 round172 的逐位一致，不表示整个 v179 运行器与 v120 完全相同。

模型 SHA256：`5a1b90ca26f2fe2375aada66a3bd566ebcb145c5a34d0ae1ba02f164e0adf48b`。

```bash
# Python 3.11；只需 numpy / onnxruntime，无 GPU、机器人、Torch 或 MuJoCo
python verify_cpu_replay.py --output local_replay.json
# 完整推理源码和推理专用参数再导出；另需 torch / onnx
python export/export_model.py --output /tmp/s10_v179_export
```

CPU 回放依赖见 requirements-cpu-tested.txt；导出测试环境 Torch 2.7.0+cu128 / ONNX 1.21.0（实际环境以 export/verification 环境记录为准）。MuJoCo 复跑命令、工况计划、模型来源与范围见 README.txt。source/ 是训练关键快照，不是独立完整训练环境；export/ 提供完整推理依赖及参数。未发布训练观测数据、BC 池、估计器训练标签或优化器。

完整便携证据下载：[evidence/s10-sim-v179](https://github.com/maxwelllls/rl_training/tree/evidence/s10-sim-v179)。旧 v120/v110/v59 模型和材料保留。冻结模型中的 publication_hold/unpublished 字段是历史追溯信息；本次公开提交不改变其字节，也不表示官方已验收。

高段侧移饱和、负载相关误差、负向低速限制及部分单关节转矩 RMS 增加仍公开列出。仿真不能替代步态观感、16 关节真实温升、ARM 集成和官方实机越障验收；本次申请官方验证。
