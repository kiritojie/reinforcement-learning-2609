# 来源与贡献边界

| 部分 | 身份 |
| --- | --- |
| 原源码、PPO、Actor-Critic、奖励、回放格式 | LYiHub/QWOP_rl_training_public，commit a8b29747c03e297f115975f60b8ba11157a1634f |
| pybind11 | commit d03662f0984f652b60e7ddce53d3868002275197，BSD 风格许可随包保留 |
| running_physics.dll | 第三方专有二进制，单独许可，原件及许可随完整归档保留 |
| 预编译 .pyd | 本机 MSVC 19.44 / Python 3.10.22 x64，用未改上游源码编译 |
| main.py、team/、Start.cmd、scripts/run.ps1 | 为小组新建的运行编排、环境薄封装、路径与输出适配 |
| docs/ 与配置 | 团队交接材料，状态动作规则按原源码整理 |
| examples/ | 本机运行原始奖励及原始 PPO 的验证样例，详见目录说明 |

原仓库：https://github.com/LYiHub/QWOP_rl_training_public

同级 references/qwop 保留完整归档、版本记录和许可证。Apache-2.0 不适用于专有物理 DLL；DLL 未改动，不单独分发，本包作为完整原仓库归档的再分发保留许可。训练器和物理引擎不计作团队原创。

归档及 .pyd 的 SHA-256 在 upstream.json，setup 核对。后续修改副本须保留许可，对改动文件注明变更并登记来源，不能只改可重建的缓存。

视频参考：https://www.bilibili.com/video/BV1QmhL65EJK/ （爱做梦的小戈）。原作者视频、模型和排行榜成绩不能写成团队结果。
