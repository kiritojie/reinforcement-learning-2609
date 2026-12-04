# 团队开工包下载

文档更新：2026-12-04。需要最快开始时，下载 [完整 ZIP](QWOP-team-starter-2026-12-04.zip)，解压后保留 final-project 与 references 两个同级目录。

## 使用

1. Windows x64 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。
2. 在 final-project 打开 PowerShell，依次运行 `.\Start.cmd setup`、`.\Start.cmd check`。
3. 按 [项目说明](../final-project/README.md) 跑最小流程，再看 [分工交接](../final-project/docs/HANDOFF.md)。

包内包含团队入口、68 维/16 动作说明、数据格式、模型/日志/回放样例，以及单独保存的第三方源码与许可证。Python 3.10.22 由启动器独立安装；首次下载依赖需要联网。其他电脑须自行检查。

这是开发起点，不是最终作业包；样例不是团队新方法成绩。CPU 依赖已锁定，GPU 依赖尚未合并。新文档和 ZIP 内对应说明同步更新；本次没有改训练逻辑。

## 校验与验收

ZIP SHA-256：`febe886fea97d6d7910017671a44e5dee771a5006f3cc6fb08a40aae8e23379d`

解压后的 FILES_SHA256.json 列出文件大小与哈希。完整验收情况看 [VALIDATION](../final-project/docs/VALIDATION.md)。不要把环境、缓存或运行时目录另行打包发给组员。
