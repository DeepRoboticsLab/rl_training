# S10低速响应：当前仿真候选v120

[v120代码、模型、完整仿真与复现](sota_v120/README.md) · [官方实机验证申请清单](sota_v120/PENDING_HARDWARE_VALIDATION.md) · [SDK PR17](https://github.com/DeepRoboticsLab/sdk_deploy/pull/17)

当前候选202个新工况均正向响应、无摔倒；300官方地形条件保留原厂全部73个首次跨越项，无新增原厂相对失败。原厂仍为主对照。**步态平顺性/观感与逐关节真实温升等待官方实机验证，尚未完成全部官方验收。**

输入589包含10帧现有传感历史，需要配套SDK运行器。历史[v110](factory_finetune/README.md)和[v59](README_v59.md)及各自模型、结果保留。最新证据分支：[evidence/s10-sim-v120](https://github.com/maxwelllls/rl_training/tree/evidence/s10-sim-v120)。
