# 来源与实现边界

- 游戏、物理 DLL、ABI 字段、按键和事件：[LYiHub 原项目](https://github.com/LYiHub/QWOP_rl_training_public)，固定版本 a8b29747c03e297f115975f60b8ba11157a1634f。
- 声明依据 physics_backend_api.h，调用顺序参考 physics-backend-abi.md，classic 结束规则参考 course_rules.cpp、training_env.cpp。
- 68 维布局与缩放参考公开 classic 设计，state_encoder.py 在本地从原始字段构造；80 维复用同一数据，仅改变角度表示，不调用原观测打包函数。
- sin/cos 是已有周期变量表示，不能把改维数或这个数学方法称为团队发明；本版没有证明学习效果提升。
- 正式入口不导入原项目 running_env、_running_env、train_ppo、奖励或导出实现。
- 原始完整档案与许可证保留，DLL 是专有组件，不称为开源，不单独打包为其他产品。
- Python、NumPy、PyTorch、uv 是通用依赖；DQN 是已有方法，代码由 2 号后续实现并如实引用。
- 旧版和旧模型仅作历史参考，实际来源与编写记录保留，不作不实作者或全部原创声明。

[字段来源与运行约定](../接口交接.txt) · [状态设计说明](../68与80维状态说明.txt)
