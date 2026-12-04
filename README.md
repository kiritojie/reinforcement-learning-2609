# 强化学习课程与跑步项目

澳门科技大学 REINFORCEMENT LEARNING，学期 2609，课程编号 BSAI402EX1-6D3A1E。文档更新：2026-12-04。

## 组员先从这里开始

1. 下载 [完整开工包](downloads/QWOP-team-starter-2026-12-04.zip)，或下载/克隆整个仓库。
2. 解压后保留 `final-project/` 与 `references/` 两个同级目录，不要只复制代码文件夹。
3. Windows x64 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。Python 3.10.22 由启动器独立安装，可与现有 3.12 并存。
4. 在 `final-project/` 打开 PowerShell，运行：

```powershell
.\Start.cmd setup
.\Start.cmd check
```

通过后看 [项目使用说明](final-project/README.md) 和 [交接表](final-project/docs/HANDOFF.md) 开工。首次安装依赖需要联网；其他电脑仍须自行检查。

## 库里有什么

| 目录 | 内容与用途 |
| --- | --- |
| [final-project/](final-project/README.md) | 团队入口、环境适配、配置、接口文档和运行验证样例 |
| [references/](references/README.md) | 第三方跑步源码归档、版本、许可证及预编译接口 |
| [course-materials/](course-materials/README.md) | 老师原始资料，以及另列的课程要求整理 |
| [downloads/](downloads/README.md) | 可直接发给组员的独立开工 ZIP |

当前仓库没有 Lab1–3 目录；迁移包中的 Lab 不等于已上传到本仓库。

## 项目目标与进度

第一阶段研究经典百米：让智能体持续前进，并比较原始奖励与修改奖励对距离、成功和失败表现的影响。百米通关作为进阶目标，以实际训练结果为准。

已完成：独立环境、运行入口、68 维状态/16 动作说明、原始 PPO 的训练与续训链路、回放兼容性和本机新目录验收。当前开工包锁定 CPU 依赖；主力电脑的 GPU 已另行验证，但 GPU 依赖尚未合并进团队包。

待完成：团队奖励修改、统一模型评估、多种子正式对照、图表、报告与 PPT。`examples/` 是运行验证样例，不能写成团队改进方法的成绩。

| 人员 | 负责内容 | 先看 |
| --- | --- | --- |
| 1：环境集成 | 环境、状态动作说明、基础入口、代码合并 | 项目 README、接口说明 |
| 2：算法训练 | PPO 理解、训练配置、基线与模型管理 | main.py、configs、原训练器 |
| 3：奖励 | 原奖励分析、修改方案与实现 | 原 reward_profiles.cpp、接口说明 |
| 4：实验分析 | 实验方案、记录汇总、图表与结果解释 | 数据约定、逐局样例 |
| 5：评估演示 | 模型评估、失败案例、回放与 Demo | 模型/回放样例、数据约定 |

## 常用文档

- [状态、动作和结束条件](final-project/docs/INTERFACE.md) · [68 维完整字段表](final-project/docs/observations.csv)
- [输出格式](final-project/docs/DATA_CONTRACT.md) · [分工交接](final-project/docs/HANDOFF.md)
- [开工包验收记录](final-project/docs/VALIDATION.md) · [来源与贡献边界](final-project/docs/PROVENANCE.md)
- [课程要求整理](course-materials/REQUIREMENTS_SUMMARY.md)

PPO、原奖励和物理后端来自第三方，团队目前完成的是适配与运行基础。许可证、来源及后续具体修改应如实保留。PPO 是否符合课程方法范围、提交截止时间及组号/姓名等信息仍须全组确认。
