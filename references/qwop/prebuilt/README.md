# 预编译 Python 接口

文档更新：2026-12-04。此文件用于让团队首次启动可以跳过编译，不是新的物理引擎或算法。

| 项目 | 信息 |
| --- | --- |
| 文件 | _running_env.cp310-win_amd64.pyd |
| 适用 | Windows x64、CPython 3.10 |
| 编译 | 本机 MSVC 19.44 / Python 3.10.22，固定未改上游源码 |
| 依赖 | Visual C++ x64 运行库、原归档中的 running_physics.dll |
| 来源及哈希 | [团队 upstream.json](../../../final-project/upstream.json) |

使用 [团队 setup/check](../../../final-project/README.md) 自动复制与验证，无需手动单独打开 .pyd。其他电脑必须自己 check。改动 C++ 后应重编译并更新来源/哈希；原接口不会自动包含新奖励。

源码 Apache-2.0、第三方声明和 DLL 的单独许可见 [licenses](../licenses/)。DLL 作为完整原仓库归档的一部分保留，不单独分发。
