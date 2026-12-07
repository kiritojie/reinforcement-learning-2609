# QWOP DQN 复现与交付

在 `final-project` 目录打开 Windows x64 PowerShell。使用 Python 3.12.4、PyTorch 2.14.1 CPU 和 NumPy 2.2.6。项目从随仓库提供的固定档案校验并提取 DLL。

```powershell
uv python install 3.12.4
uv sync --locked --python 3.12.4
uv run --locked python main.py check --state-dim 68
uv run --locked python main.py check --state-dim 80
```

## 从零复现

Seed 3 使用 V11 的历史更新边界。保留下面的参数，让默认 warmup 在第 1,000 帧满足条件时更新。显式传入 `--warmup-steps 1000` 会把第一次可更新帧改为 1,004，从而改变轨迹。这条命令的前 20,000 帧与原始记录核对过，两次贪心评估与 129 条训练回合记录完全一致。历史完整实验在 1,390,000 帧保存了通关模型。

```powershell
uv run --locked python train_dqn.py train --state-dim 68 --reward v3a_f10 --seed 3 `
  --total-steps 1500000 --eval-every 10000 --action-repeat 8 --n-step 1 `
  --gamma 0.99 --learning-rate 0.0003 --epsilon-decay-end 500000 `
  --replay-capacity 100000 --run-name seed3_v11_repro
```

其他 Seed 从 V14 配置起步。下面以 Seed 5 为例。更换 Seed 时同步更改运行名。Seed 2、5、7 在这组 2,000,000 帧预算内已有通关记录。Seed 1、4、6 的交付模型来自后续完整续训。任意 Seed 都可能在预算内未通关。使用全新的运行名可保留原有记录。

```powershell
uv run --locked python train_dqn.py train --state-dim 68 --reward v3a_f10 --seed 5 `
  --total-steps 2000000 --eval-every 10000 --action-repeat 8 --n-step 1 `
  --gamma 0.99 --learning-rate 0.0003 --epsilon-decay-end 500000 `
  --replay-capacity 100000 --warmup-steps 1000 --checkpoint-every 100000 --run-name seed5_v14_repro
```

## 模型检查

```powershell
uv run --locked python train_dqn.py check-model models/seed4/best_model.pt
uv run --locked python train_dqn.py check-model output/dqn/dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3/best_model.pt
```

检查全部七个交付模型时，可从清单读取 `delivery_model` 并核对 SHA-256。Windows 本地保有完整实验目录时，可用同一命令检查 `source_model`。Seed 3 交付原件，其余六份交付模型保留原始 `best_model.pt` 的全部网络张量、配置和训练帧，仅移除完整训练状态。张量逐项核对，七份交付模型的贪心结果与原件一致。原始配置、`summary.json` 和各文件 SHA-256 见清单。

```powershell
Import-Csv docs/success_models.csv | ForEach-Object {
    if ((Get-FileHash $_.delivery_model -Algorithm SHA256).Hash -ne $_.delivery_sha256) {
        throw "SHA-256 mismatch for $($_.delivery_model)"
    }
    uv run --locked python train_dqn.py check-model $_.delivery_model
    if ($LASTEXITCODE -ne 0) { throw "Model check failed for $($_.delivery_model)" }
}
```

[七份模型的结果、路径和 SHA-256](success_models.csv)

## 完整断点续训

先将 Release 清单列出的完整检查点放回记录中的路径，或传入实际本地路径。总步数是累计物理帧，必须大于断点所在帧且不低于原预算。下面从 V14 的 2,000,000 帧完整断点续训到 2,500,000 帧，重现 V15 Seed 6 的续训配置。

```powershell
uv run --locked python train_dqn.py resume output/dqn/dqn_v14_replay100k_early500k_v3af10_ar8_2m_seed6/resume_model.pt `
  --total-steps 2500000 --run-name seed6_v15_repro
```

Resume 恢复优化器、回放池、随机状态和当前回合，并沿用历史 warmup 边界。权重版可通过 `train --init-checkpoint` Warm Start，重新初始化训练状态。完整文件的路径、大小和校验值见 [Release 文件清单](release_checkpoints.csv)。

## 自动停止

`--stop-on-success` 默认关闭，每次 `train` 或 `resume` 可独立启用。开启后使用指定或继承的评估间隔，缺省时每 10,000 个训练物理帧评估一次，预算末尾也评估。定期贪心评估通关后保存 `best_model.pt`、当时的完整 `model.pt` 和 `resume_model.pt`，写入日志并正常结束。可通过 `summary.json` 的 `stop_reason` 区分 `success` 与 `budget`。初始评估仍可参与最佳模型选择，训练停止由定期评估触发。

```powershell
uv run --locked python train_dqn.py train --state-dim 68 --reward v3a_f10 --seed 5 `
  --total-steps 2000000 --eval-every 10000 --action-repeat 8 --n-step 1 `
  --gamma 0.99 --learning-rate 0.0003 --epsilon-decay-end 500000 `
  --replay-capacity 100000 --warmup-steps 1000 --stop-on-success --run-name seed5_stop_on_success
```

## 导出、验证与演示

在 Windows 本地导出时显式指定检查点与输出路径。无参数时仍使用原 Seed 3 检查点和 `replays/seed3_success.bin`。

```powershell
uv run --locked python export_replay.py --checkpoint models/seed4/best_model.pt --output replays/seed4_success.bin
Get-ChildItem replays/seed?_success.bin | ForEach-Object {
    uv run --locked python export_replay.py --verify-replay $_.FullName
    if ($LASTEXITCODE -ne 0) { throw "Replay check failed for $($_.Name)" }
}
```

1. 在 Mac 或 Windows 下载对应的 `.bin`。首选 [Seed 4](../replays/seed4_success.bin)（70.30 秒）或 [Seed 6](../replays/seed6_success.bin)（70.43 秒）。
2. 用浏览器打开游戏网页，选择 **100 米**，通过画面下方的 **上传** 按钮选中本地 `.bin`。格式正确时网页会自动播放原生动作序列。播放完成后即可结束演示，排行榜另有 **提交成绩** 按钮。 [LYiHub 游戏网页](https://run.lyihub.com/) · [上游回放说明](https://github.com/LYiHub/QWOP_rl_training_public#上传到我们的游戏榜单)
3. 网页运行自己的游戏物理和渲染，输入来自已记录的逐帧动作。导出和模型检查由 Windows 本地 Python 执行。Mac 浏览器播放无需安装 DLL 或 Python。

本次验收使用固定版本的 Windows DLL 完成，网页步骤依据站点和上游说明。交付未向站点提交成绩。
