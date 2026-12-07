# 强化学习：跑步游戏与 DQN 小组项目

更新：2026-12-04。本版按负责人要求同步，后续改动确认后发布。
当前交付为 1 号的共用游戏接口、68/80 维编码、切换入口、字段表和基础验收。
DQN、奖励、正式实验和模型评估由 2..5 号分别完成；pre 与最终联调尚待进行。

## 从这里开始

- [项目运行说明](final-project/README.md)
- [下载当前完整开发包](downloads/Running-DQN-interface-2026-12-04.zip)
- [接口与分工交接](final-project/接口交接.txt)
- [68/80 维字段说明](final-project/68与80维状态说明.txt)
- [来源与边界](final-project/docs/PROVENANCE.md)
- [老师资料](course-materials/README.md)

Windows x64、Python 3.12.4，使用 uv 管理环境。本机 PyCharm 工作目录为 F:/强化学习。
默认 68 维；80 维仅把 12 个角度换成 sin/cos，不预先声称更好。
正式入口不导入原项目 Python 包装、PPO、网络、奖励或回放导出。
游戏原始完整档案和许可保留在 final-project/references/qwop，供游戏运行和查阅来源。
旧 PPO 工程、旧模型、旧启动包和旧编译接口不再作为当前仓库内容保留。

更新提示（2026-12-07）：`final-project/` 已包含奖励、DQN 训练档案、通关检查点与 4 号离线实验分析/整合报告，见 [final-project/docs/REPORT.md](final-project/docs/REPORT.md)。根 README 旧文仍保留 2026-12-04 接口交付说明。
