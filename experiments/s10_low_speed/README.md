# S10 low-speed response — factory weight fine-tuning v110

The current simulation candidate fine-tunes the original S10 MLP weights for low positive-axis response, payload/disturbance stability and preservation of official terrain capability. [The complete v110 README](factory_finetune/README.md) includes exact ONNX/JIT/checkpoint weights, portable CPU reproduction, source, per-case conditions, figures and the immutable raw-evidence archive.

| Held-out comparison | Factory fine-tuned v110 | v59 |
|---|---:|---:|
| Lateral response, 103 conditions | 103 responses, 0 falls | 102 responses, 0 falls |
| Mean Y speed, target +0.05 m/s | 0.044421 m/s | 0.033430 m/s |
| Mean absolute fore/aft drift | 0.002418 m/s | 0.005638 m/s |
| Mean temporal Y standard deviation | 0.084711 m/s | 0.091447 m/s |
| Physical-substep torque-square sum | 97.551 Nm² | 101.890 Nm² |
| Official terrain first-band crossings, 300 matched cases | 147 | 143 |
| Official terrain failures | 1 | 6 |

The original has73 first-band crossings and1 failure in the same matrix. All73 original crossings are retained and no new failure is introduced. The response screen >0.01 SI and course completion definitions are engineering screens, not official tolerances or acceptance rates. Another33 cases per axis all respond with no falls. Native SDK parity,1ms physics,140s abrupt commands and600s eccentric3kg repeated pushes pass their recorded checks.

**Limits:** some individual motor RMS values increase, and P99 transition target steps are not uniformly improved. Torque proxies do not measure temperature. Real-robot motor temperature, gait appearance, obstacle validation, ARM execution and official acceptance remain pending. This is a simulation-first submission under [the bounty](https://developer.deeprobotics.cn/community/t/1-20-000-s10/336).

[Audit](factory_finetune/audit.json) · [Figures/report](factory_finetune/report.html) · [Per-joint CSV](factory_finetune/joint_rms_y.csv) · [SDK PR](https://github.com/DeepRoboticsLab/sdk_deploy/pull/17)

The [previous v59 description](README_v59.md) and existing v59 model/results remain available for comparison. The selected v110 model is in `factory_finetune/model/`; no repository training default or deployed robot is changed.
