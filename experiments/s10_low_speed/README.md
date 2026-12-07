# S10 低速响应：当前仿真候选 v179

[v179 模型、代码与仿真复现](continuity_v179/README.md) · [同行问题与我方修复](continuity_v179/PEER_FINDINGS_AND_REPAIRS.md) · [官方实机待验清单](continuity_v179/PENDING_HARDWARE_VALIDATION.md) · [SDK PR17](https://github.com/DeepRoboticsLab/sdk_deploy/pull/17)

v179 修复我方 .15 硬退出、混合方向失真和步频骤降。498 项候选扫速/切换/负载/扰动测试无跌倒；另有官方 300 地形条件对照，未丢失原厂或 v120 的通行/完成项目，未增加失败工况。部分对照记录冻结复用，详见报告。

尚未完成全部官方验收。高侧移饱和、负载误差和部分单关节转矩 RMS 增加仍存在；步态观感、真实温升、ARM 集成和实机越障待官方验证。

历史 [v120](sota_v120/README.md) · [v110](factory_finetune/README.md) · [v59](README_v59.md) 保留。
