# QWOP 风格跑步：第三方参考

文档更新：2026-12-04。团队成员使用 [统一入口](../../final-project/README.md)；这里用于查来源和研究原实现。

## 固定来源

- [原仓库 LYiHub/QWOP_rl_training_public](https://github.com/LYiHub/QWOP_rl_training_public)，commit `a8b29747c03e297f115975f60b8ba11157a1634f`。
- pybind11 commit：`d03662f0984f652b60e7ddce53d3868002275197`。
- [游戏与回放页面](https://run.lyihub.com/)，本机已验证上传播放。
- [视频参考](https://www.bilibili.com/video/BV1QmhL65EJK/)，爱做梦的小戈；视频成绩不属于团队实验。
- 完整版本记录见 [SOURCE.json](SOURCE.json)，团队核对信息见 [upstream.json](../../final-project/upstream.json)。

## 文件身份

| 文件 | 身份 |
| --- | --- |
| upstream-snapshot.zip | 未改原始归档，400 个文件，含物理 DLL、pybind11 和许可证 |
| [licenses/](licenses/) | 原许可与第三方声明的便于阅读副本 |
| [prebuilt/](prebuilt/README.md) | 本机编译的接口，供团队首次启动，仍须在各自电脑 check |
| windows-uv/ | 迁移阶段准备的参考配置，非原作者文件，也非团队新算法 |

归档 SHA-256：`52bee1daf007c65a35c451989ed8ff9d75158665f8412539d565373b423bcc74`。

## 需要阅读原源码时

团队 setup 后，可在 `final-project/.runtime/upstream/` 阅读；也可在本目录解压 upstream-snapshot.zip。当前版本的关键文件：

| 文件 | 用途 |
| --- | --- |
| scripts/train_ppo.py | PPO、Actor-Critic、采样与更新 |
| scripts/running_env.py | 单环境、批量环境的 Python 接口 |
| src/training_env.cpp | 观测、动作、结束条件 |
| src/reward_profiles.cpp | 原始奖励 |
| scripts/export_policy_replay.py、replay_io.py | 回放导出与格式 |

修改源码前另存团队工作副本或补丁，保留来源。不要仅编辑可重建的 .runtime 缓存。

## 旧参考环境的手动复现

通常不必使用这条路径；团队启动器已经处理路径、缓存和预编译接口。如需独立研究原构建流程，在本目录解压后进入 windows-uv，确保 uv/Python 3.10、MSVC C++20、Windows SDK 和 VC++ 运行库已就绪：

```powershell
uv sync --locked
uv run --project . --locked ../upstream/scripts/build.py
uv run --project . --locked ../upstream/scripts/check_environment.py
uv run --project . --locked ../upstream/scripts/train_ppo.py --config ../windows-uv/configs/smoke.json
uv run --project . --locked ../upstream/scripts/export_policy_replay.py --checkpoint ../windows-uv/output/checkpoints/smoke.pt --output ../windows-uv/output/replays/smoke.bin
```

上游脚本中的相对输入/输出路径按其源码根目录解析；团队 main.py 才统一为团队项目根目录。不要混用两套路径规则。

公开代码主要采用 Apache-2.0，pybind11 采用其 BSD 风格许可，物理 DLL 是单独许可的专有二进制。具体以 [许可证](licenses/) 和原始归档为准，不能把全部二进制统称为开源。PPO 课程范围仍须确认。
