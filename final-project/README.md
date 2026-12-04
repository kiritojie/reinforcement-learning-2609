# 跑步强化学习：团队项目使用说明

文档更新：2026-12-04。这里保存团队新建的启动器、环境薄封装、输出管理和交接材料。PPO、网络、原奖励、物理后端及回放格式沿用 LYiHub，详见 [来源说明](docs/PROVENANCE.md)。新奖励和正式方法比较尚待完成。

## 1．准备与启动

需要 Windows x64、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。Mac/Linux 可读代码和准备分析，但当前物理 DLL 不能原生运行。

下载开工包或整个仓库，保留同级 `references/`。在本目录打开 PowerShell：

```powershell
.\Start.cmd setup
.\Start.cmd check
```

setup 会安装独立 Python 3.10.22、按 uv.lock 同步依赖、核对第三方归档和预编译接口哈希，并在 `.runtime/` 准备后端。不会替换现有 Python 3.12。首次需联网；ZIP 不含依赖缓存或虚拟环境。

check 通过时应报告 68 维状态、16 种动作及依赖版本，结果写入 `output/environment.json`。已验证的是主力电脑及本机的新目录，其他电脑需自己运行检查。

也可双击 Start.cmd 打开已定位的终端。启动器只对该进程设置执行策略，使用项目内 `.tools/python/`、`.uv-cache/`、`.venv/`，并统一 UTF-8 输出。建议始终用 Start.cmd 执行下列命令；它内部使用 uv run 管理环境。

## 2．先跑最小流程

```powershell
# 随机动作：真实逐局数据
.\Start.cmd random --episodes 3 --seed 1

# 原始 PPO 短训练：5 次更新，1,280 个环境动作步
.\Start.cmd train --config configs/smoke.json --run-name first_smoke

# 导出并在本地重演；网页播放时手动选择生成的 .bin
.\Start.cmd replay --checkpoint output/checkpoints/first_smoke.pt --output output/replays/first_smoke.bin --stochastic --seed 1 --verify

# 恢复模型，再新增一次更新
.\Start.cmd train --config configs/smoke.json --run-name smoke_resume --resume output/checkpoints/first_smoke.pt --updates 1
```

短测试验证流程，允许很快失败，不要求跑完百米。`--stochastic` 表示从模型策略采样动作；去掉该参数则逐步选择概率最大的动作。两种评估方式应分别记录。

每次训练使用新 run-name；已有模型或日志时会拒绝重名，避免覆盖和混合实验。续训的 updates 是本次新增次数。

## 3．文件和产物

| 位置 | 内容 |
| --- | --- |
| main.py | setup/check/random/train/replay 统一命令入口 |
| team/environment.py | 单环境薄封装、结束分类、随机动作和输出辅助 |
| configs/ | smoke 与原始奖励 baseline 配置 |
| docs/ | 接口、数据约定、交接和验收记录 |
| examples/ | 已标明来源的模型、日志、回放与逐局样例 |
| output/checkpoints/ | 模型检查点 |
| output/configs/、manifests/、process_logs/ | 实际配置、运行清单、进程日志，均位于 output 下 |
| output/runs/ | TensorBoard 日志 |
| output/random/、replays/ | 逐局记录与回放 |

数据字段见 [DATA_CONTRACT](docs/DATA_CONTRACT.md)。所有命令行相对路径以本项目根目录为基准。不要把 `.venv/.tools/.uv-cache/.runtime/output` 整体提交 Git；需要分享的最终结果另行筛选。

查看训练曲线时，双击 Start.cmd 打开已配置的终端，再运行 `uv run --locked tensorboard --logdir output/runs`，按它输出的网址打开浏览器。`.bin` 回放可在 [游戏页面](https://run.lyihub.com/) 手动上传播放，无需提交排行榜。

## 4．组员开始工作

| 角色 | 第一件事 |
| --- | --- |
| 1 环境集成 | 维护可运行基础与接口，合并模块 |
| 2 算法训练 | 跑通短训练，梳理 PPO 和参数，再制定基线 |
| 3 奖励 | 阅读原 reward_profiles.cpp，结合回放提出一个改动，与 2 约定接入方式 |
| 4 实验分析 | 按逐局样例制定实验表和绘图输入格式 |
| 5 评估演示 | 加载样例模型，按数据约定编写统一模型评估程序 |

详见 [HANDOFF](docs/HANDOFF.md)。68 维/16 动作和成功条件见 [INTERFACE](docs/INTERFACE.md)。当前 random 仅提供随机动作记录，完整模型评估尚待 5 号完成。

## 5．后续开发约定

- baseline 配置为 100 次更新、409,600 步的原始奖励起点，尚未调优。正式比较固定预算、种子、评估策略和检查点规则。
- 当前锁定 CPU 依赖。主力电脑独立 GPU 环境已验证，团队包尚未统一 GPU 配置；cuda_available=false 在此包中是预期结果。
- 若改 C++，安装 Visual Studio 2022 Build Tools 的 C++ 工具和 Windows SDK，再运行 `Start.cmd setup --build`。此路径已验证。
- `.runtime/` 可重建，不能是唯一的修改保存位置。先将修改保存为团队工作副本或补丁，保留上游来源，再由算法/奖励负责人接入训练入口。
- 不同奖励总回报不能直接比较。成功取环境 success 标记；网页持续计时、影子角色成绩和最佳一次回放不能代替正式评估。
- 新增依赖用 uv add 并更新锁文件，通知全组重新同步；PPO 是否符合课程范围仍需确认。

## 6．常见问题

| 现象 | 处理 |
| --- | --- |
| 找不到 uv | 安装官方 uv，重新打开终端；启动器也会检查常见安装位置 |
| .ps1 被系统拦截 | 使用 Start.cmd，不必修改系统全局执行策略 |
| DLL 加载失败 | 确认 Windows x64、Python 3.10、Visual C++ x64 运行库，重新 setup/check |
| Backend is not prepared | 先运行 setup，保留同级 references 目录 |
| run-name 已存在 | 换新名称，保留旧实验记录 |
| 提示找不到源码归档或哈希不符 | 重新下载完整包，不要只复制 final-project 或混用不同版本 |

验收证据见 [VALIDATION](docs/VALIDATION.md)。本包不是最终作业提交包，成员信息、正式结果、报告和 PPT 仍待补齐。
