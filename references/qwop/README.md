# 跑步强化学习：外部参考资料

本目录收录 LYiHub 的 QWOP 风格跑步训练项目，供小组研究环境、接口和训练方法。**第三方源码、算法实现、物理后端和原作者演示均不属于本小组原创成果。**

团队成员优先使用 [final-project 的统一入口](../../final-project/README.md)。下面保留原参考环境的复现说明。

## 来源与版本

- 原作者仓库：[LYiHub/QWOP_rl_training_public](https://github.com/LYiHub/QWOP_rl_training_public)
- 固定源码版本：[a8b29747c03e297f115975f60b8ba11157a1634f](https://github.com/LYiHub/QWOP_rl_training_public/tree/a8b29747c03e297f115975f60b8ba11157a1634f)
- pybind11 版本：`d03662f0984f652b60e7ddce53d3868002275197`
- 游戏与回放入口：[run.lyihub.com](https://run.lyihub.com/)
- 迁移记录中的视频来源：[试图教会AI跑步-强化学习](https://www.bilibili.com/video/BV1QmhL65EJK/)，作者：爱做梦的小戈。
- 版本记录：见 [SOURCE.json](SOURCE.json)。游戏页面和本地回放已于 2026-12-04 验证；视频为资料来源链接。

## 文件身份

| 文件或目录 | 身份 |
| --- | --- |
| `upstream-snapshot.zip` | 从迁移包提取的第三方源码完整归档，共 400 个文件；含 Windows 物理 DLL、pybind11 和原许可证，文件内容未经修改 |
| `licenses/` | 便于在线查看的原许可证和第三方声明副本；归档内也保留原件 |
| `prebuilt/` | 用固定原始源码在本机编译的 Windows/Python 3.10 接口；版本和校验值见团队项目 upstream.json |
| `windows-uv/` | 迁移时为小组准备的环境配置、锁文件和短测试/基线配置；不是原作者文件，也不是已验证的团队算法或实验成果 |
| 本 README | 小组资源整理与使用说明 |

源码归档 SHA-256：`52bee1daf007c65a35c451989ed8ff9d75158665f8412539d565373b423bcc74`。

## 查看和试运行参考项目

请将仓库克隆或下载到简短英文路径。先进入本 README 所在的 `references/qwop/`，解压归档：

```powershell
Get-FileHash .\upstream-snapshot.zip -Algorithm SHA256
Expand-Archive -LiteralPath .\upstream-snapshot.zip -DestinationPath .
```

解压后 `upstream/` 与 `windows-uv/` 同级。此目录只用于研究和复现原项目；团队实现放在仓库的 [final-project/](../../final-project/)。

参考环境要求：Windows x64、64 位 Python 3.10、uv、支持 C++20 的 MSVC 编译工具及 Windows SDK、Visual C++ x64 运行库。pybind11 源码已经包含在归档内。首次同步依赖需要联网。

从 `references/qwop/windows-uv/` 执行：

```powershell
uv sync --locked
uv run --project . --locked ..\upstream\scripts\build.py
uv run --project . --locked ..\upstream\scripts\check_environment.py
uv run --project . --locked ..\upstream\scripts\train_ppo.py --config ..\windows-uv\configs\smoke.json
uv run --project . --locked ..\upstream\scripts\export_policy_replay.py --checkpoint ..\windows-uv\output\checkpoints\smoke.pt --output ..\windows-uv\output\replays\smoke.bin
```

预期短测试产物是 `windows-uv/output/checkpoints/smoke.pt` 和导出的回放。上述原始奖励流程已在主力电脑完成构建、训练、续训和网页播放验证；团队新入口另见 final-project。短测试不代表能跑完百米，也不是团队奖励改动的正式成绩。其他电脑耗时仍需实测；这里的锁文件是 CPU 环境配置，不代表已启用 CUDA。

原始奖励基线配置为 `configs/baseline.json`，同目录运行：

```powershell
uv run --project . --locked ..\upstream\scripts\train_ppo.py --config ..\windows-uv\configs\baseline.json
```

PPO 是否符合课程方法范围仍需核实，不能把此参考实现视为已确认的最终选型。

## 来源与许可边界

上游公开代码主要采用 Apache-2.0；pybind11 使用其 BSD 风格许可。物理 DLL 是单独许可的专有二进制，**不属于 Apache-2.0 开源代码**。本归档保留原二进制和随附许可；具体条件以归档中的原许可证及 [licenses/](licenses/) 为准。

后续引用或修改参考代码时，保留来源、版本与许可，并逐项记录小组实际修改。不得把原作者的模型、视频成绩或旧黄金矿工原型的输出写成本项目结果。
