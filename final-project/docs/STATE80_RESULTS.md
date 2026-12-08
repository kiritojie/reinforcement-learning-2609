# 80维补充实验（2026-12-08）

沿用团队的传统DQN和 `v3a_f10` 奖励，使用已有80维sin/cos编码。没有新增强化学习算法、修改游戏规则或成功条件。游戏及协议、68维布局的参考来源继续见 [PROVENANCE](PROVENANCE.md)。

## 实际结果

| 实验 | 训练方式 | 最佳距离 | 用时 | 通关 |
| --- | --- | ---: | ---: | --- |
| Seed 1 | 从零训练200万帧 | 96.2 m | 77.20 s | 否，摔倒 |
| Seed 2 | 从零训练200万帧 | 94.2 m | 120.00 s | 否，超时 |
| Seed 1续训 | 从189万帧最佳断点追加14万帧 | 101.3 m | 74.77 s | 是 |
| Seed 3优化 | 加载上述通关权重，再训练50万帧 | 100.3 m | **70.27 s** | 是 |

只有两个种子从零训练。Seed 3是热启动优化的采样种子，不是第三次独立从零训练。续训通关模型的检查点位置为203万帧；优化模型出现在本轮39万帧，但继承了先前权重。全部训练尝试实际执行464万帧，不含评估。

优化将学习率降为0.0001，探索概率固定0.05，前5万帧收集经验；按“先通关、再用时更短”保存模型。固定起点复播由74.77秒缩短到70.27秒。预算末尾模型退化到40.2米，交付的是过程最佳权重。

## 使用

Windows x64，在 `final-project` 下运行：

```powershell
uv sync --locked
uv run --locked python train_dqn.py check-model models/dqn80_seed3_speed.pt
uv run --locked python export_replay.py --checkpoint models/dqn80_seed3_speed.pt --output output/state80/reproduced_speed.bin
uv run --locked python export_replay.py --verify-replay replays/80dim_speed_success.bin
```

原通关模型为 [dqn80_seed1_success.pt](../models/dqn80_seed1_success.pt)，优化模型为 [dqn80_seed3_speed.pt](../models/dqn80_seed3_speed.pt)。[原回放](../replays/80dim_seed1_success.bin)和[优化回放](../replays/80dim_speed_success.bin)均已在固定游戏DLL复播通关；网页播放尚需现场验收。

轻量模型仅用于评估、导出回放，不含完整续训状态。完整检查点保留在训练电脑，本次不提供其下载，不承诺可直接从轻量文件恢复完整续训。

## 实验记录与范围

- [同种子、固定200万帧对照](../output/state80/comparison_2m.csv)：68维来自同学V14原始档案，80维来自本次实跑。续训与优化成绩不混入这个表。
- [原始记录ZIP](../output/state80/experiment_records.zip)：四次运行的配置、逐局训练日志、定期评估、汇总与核验；解压到项目根目录可恢复 `output/dqn/` 记录。
- 原始176组索引、旧报告和旧评估均早于这些80维补充实验；没有将新增运行伪装成旧档案的一部分。

固定预算下，Seed 1的80维最好距离稍高，Seed 2则是68维通关而80维未通关。这些结果不能证明80维普遍优于68维；两个演示模型的成功也不等于训练成功率100%，未新增抗扰动测试。

本次复用2号模块的训练器及后续团队扩展、3号奖励；补充80维实验配置、训练联调和核验。DQN与sin/cos均为已有方法，不称为团队发明。

## 代码改动

`train_dqn.py` 仅增加 `--selection-metric success_then_time` 保存规则；默认仍为原来的 `success_then_distance`。原训练/续训测试和新增保存规则测试通过。回放导出沿用本组公开游戏格式，只放开匹配的68/80维编码校验。

四次原始运行配置均在ZIP内。速度优化的原命令为：

```powershell
uv run --locked python train_dqn.py train --state-dim 80 --reward v3a_f10 --seed 3 --total-steps 500000 --eval-every 10000 --action-repeat 8 --n-step 1 --gamma 0.99 --learning-rate 0.0001 --initial-epsilon 0.05 --replay-capacity 100000 --warmup-steps 50000 --eval-initial --checkpoint-every 50000 --selection-metric success_then_time --init-checkpoint models/dqn80_seed1_success.pt --run-name speed80_repro
```

该命令会从已交付通关权重热启动。没有再次完整重训全部流程来保证任何机器得到同样最优成绩；模型评估与原生回放复播已实际验收。

