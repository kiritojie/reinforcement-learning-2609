# 基础记录格式 v2

随机按键接口检查位于 output/random/<run-name>/episodes.json/csv，不是模型评估数据。
JSON 外层含 state_encoding、observation_size、run_name、来源版本与哈希、seed、局数、max_steps、time_limit。
编码 ID 为 classic68_v1 或 classic80_sincos_v1，长度分别为 68/80；两种编码不能混装进同一模型训练记录。
逐局字段为 episode、action_seed、steps、distance、sim_time、episode_return、success、failed、terminated、truncated、completed、end_reason。
未接奖励时 episode_return=null/CSV 空白；物理初始状态不随机化，seed 只控制动作抽样。
step_limit 的 completed=false，不计自然失败或成功。每次新 run-name，保留旧记录。
详见 [完整交接](../接口交接.txt)。模型元数据、正式评估与统计由 2、4、5 号实现。
