# 跑步强化学习：团队开工项目

这里是小组新建的运行入口、环境薄封装和交接材料。物理引擎、原始奖励、PPO、网络和回放格式来自 LYiHub，当前没有团队的新奖励或新算法。来源见 [PROVENANCE](docs/PROVENANCE.md)。

## 首次运行

需要 Windows x64、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [Microsoft Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。项目独立使用 Python 3.10.22，保留现有 Python 3.12。

解压后保留 `final-project/` 和 `references/` 两个同级目录。在 PowerShell 进入 `final-project/`：

```powershell
.\Start.cmd setup
.\Start.cmd check
.\Start.cmd random --episodes 3 --seed 1
.\Start.cmd train --config configs/smoke.json --run-name first_smoke
.\Start.cmd replay --checkpoint output/checkpoints/first_smoke.pt --output output/replays/first_smoke.bin --stochastic --seed 1 --verify
```

也可双击 `Start.cmd` 打开定位到项目目录的终端。它只设置本次终端的执行策略，不改变系统全局设置。`setup` 安装独立 Python，按锁文件同步依赖，核对 SHA-256，解压原始资料并复制已验证的 Windows/Python 3.10 接口。其他电脑仍须运行 `check` 验证。

启动器设置项目内 `.uv-cache/`、`.tools/python/` 和 `.venv/`，处理此前本机 AppData 缓存跨盘问题；首次安装需联网。这些目录均不提交。终端已配置后，等价入口是 `uv run --locked python main.py <命令>`。

修改 C++ 奖励或接口时，安装 Visual Studio 2022 Build Tools 的 C++ 工具和 Windows SDK，再执行：

```powershell
.\Start.cmd setup --build
```

## 预期产物

| 命令 | 输出 |
| --- | --- |
| check | 68 维/16 动作检查，`output/environment.json` |
| random | `output/random/episodes.json` 和 `episodes.csv` |
| train | 检查点、TensorBoard、进程日志、实际配置和运行清单 |
| replay --verify | `.bin` 回放及同名 `.json` 的校验/本地重演记录 |

每次训练使用新 `run-name`，避免覆盖和混合实验。默认 smoke 为 1,280 步；允许很快摔倒。baseline 为 409,600 步的原始奖励起点，尚未调优。原参考环境本机 409.6 万步检查约 229 秒，其他电脑耗时需实测。

```powershell
.\Start.cmd train --config configs/smoke.json --run-name smoke_resume --resume output/checkpoints/first_smoke.pt --updates 1
```

续训的 updates 表示新增更新次数。改变网络、帧数或奖励时，由算法负责人制定初始化和优化器恢复规则。

## 团队开工

先看 [交接表](docs/HANDOFF.md)、[接口说明](docs/INTERFACE.md)、[完整状态表](docs/observations.csv) 和 [输出格式](docs/DATA_CONTRACT.md)。`examples/` 仅为原始奖励运行验证样例，不能作为团队改进效果。

正式实验前固定奖励、预算、种子、设备和检查点规则，并确认 PPO 符合课程范围。当前锁文件对应 CPU 环境；若全组使用 GPU，应统一依赖并重新锁定。

`.runtime/` 可重建，不能作为唯一代码修改位置。参考资料保留原样；修改上游实现时另建带来源说明的团队工作副本并记录差异。成员姓名、组号和实际贡献由全组后续填写；此包是开工基础，不是最终提交包。
