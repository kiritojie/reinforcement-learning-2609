# 强化学习课程仓库

澳门科技大学 REINFORCEMENT LEARNING（強化學習）课程资料与项目协作仓库。

- 学期：2609
- 课程编号：BSAI402EX1-6D3A1E
- 用途：保存课程要求、实验代码与期末项目成果。

## 资料与项目代码的区分

| 位置 | 内容与用途 |
| --- | --- |
| `course-materials/` | 老师提供的课程原始资料及其配套文件，作为参考保留，不存放团队代码或实验结果 |
| 本 README | 根据课程截图和指南整理的要求说明，不是老师原文，也不是项目成果 |
| `labs/`（后续创建） | 团队自己的课程实验代码与说明 |
| `final-project/`（后续创建） | 团队自己的期末项目实现、实验和报告材料 |

目前只上传课程参考资料与要求说明，尚无项目实现或实验成果。后续工作按以上目录分别存放，保留课程原始文件不变。

## 课程原始资料

原始附件保存在 [course-materials](course-materials/)：

- [Final Project 開發與測試流程指南.html](course-materials/Final%20Project%20%E9%96%8B%E7%99%BC%E8%88%87%E6%B8%AC%E8%A9%A6%E6%B5%81%E7%A8%8B%E6%8C%87%E5%8D%97.html)
- [reinforcing_final_project.zip](course-materials/reinforcing_final_project.zip)

HTML 配套的样式文件一并保留，下载后可在浏览器中查看。ZIP 原样保存，其内容是开发测试指南及网页样式，不含项目源码。

下面的课程要求整理自老师的 Final Project 截图和开发测试指南；与原始材料有出入时，以老师发布的原文为准。

## 期末展示要求

Presentation 占比 **20%**，展示时间约 **20 分钟**。

| 部分 | 页数与内容 |
| --- | --- |
| 标题页 | 标明队名、成员姓名及编号（#NO.） |
| Problem statement | 1–2 页，明确要解决的问题 |
| Methods | 3–5 页，说明探索的方法，包括数据准备、学习过程、可视化等 |
| Results | 3–5 页，包含 Demo、性能测量以及对结果的分析 |
| Conclusion | 1–2 页，总结项目 |

## 项目报告要求

Project Report 占比 **20%**，篇幅 **6–10 页**。报告应完整说明实际完成的工作，并包含以下内容。

### Cover Page

写明项目标题、队名（如有）、成员姓名及编号，以及其他必要信息。

### Introduction

完整说明问题、背景、动机和目标，介绍相关工作并给出引用，在末尾概括贡献或创新。此部分先不要展开方法或工具。

### Methods

介绍探索过的方法，包括算法细节、实现环境、流程图等，并解释方法为什么适合所研究的问题。

**使用的方法须在本学期教材及课堂所学范围内。** 所有尝试过的方法都应交代，包括失败或表现不佳的方法；说明其失败表现、判断所用的评价指标，并尝试解释原因。

### Results and Discussions

详细报告结果，使用适合任务的指标评价表现，例如回报或准确率，并讨论结果、方法与评价。具体指标应结合项目任务确定。

### Conclusion

简要总结动机、方法、发现和结果，并给出分析与讨论。老师建议制作一页 Poster，可参考 Poster_Template.ppt；原文将其表述为建议。

### APPENDIX — Team Contributions

列出每名组员实际完成的工作及贡献百分比，并由全体组员讨论确认。老师明确提示：“equally distributed” 不是好的选择，应如实说明贡献。

### APPENDIX — Comments on this course

评价课程的优缺点，并从学生角度提出改进教学质量、激发学习积极性的建议。

### References

列出所有引用文献，使用统一的专业格式，可参考 IEEE 期刊的引用格式。

## 开发与复现规范

以下规范来自开发测试指南。

- 用 **uv** 管理 Python 环境及依赖，新增依赖使用 `uv add`；指南明确禁止用 `pip install` 安装项目依赖。
- 保留 `pyproject.toml`、`uv.lock` 和 `.python-version`；不要提交 `.venv/`。
- 使用 `uv run` 运行项目，避免直接使用系统 Python。
- 文件读写采用项目内的相对路径。
- 固定抽样、数据划分、训练等环节涉及的随机种子。
- 图表和实验结果统一保存到 `output/`。
- 项目 README 应写明组别、成员编号与姓名、运行命令、预计耗时和预期结果。

指南中的基本运行流程如下，须在实际的 uv 项目根目录执行：

```bash
uv sync
uv run main.py
```

使用 Notebook 时：

```bash
uv add --dev jupyter
uv run jupyter lab
```

指南给出的目录示例为：

```text
final-project/
├── pyproject.toml
├── uv.lock
├── .python-version
├── README.md
├── main.py
├── notebooks/
├── data/
└── output/
```

房价数据 `housing.csv`、scikit-learn、准确率 0.87、运行约两分钟以及 Python 3.12 都是指南中的示例，不能据此认定项目题目、指定算法、性能目标或强制版本。

## 待补充的信息

- 期末 Project 提交指南。
- 具体任务或团队选题，以及需要进一步确认的算法范围。
- 截止时间、提交命名、文件清单和打包细则。

当前仓库保存课程资料和要求，尚未加入项目实现或实验结果。上述运行命令是指南中的流程，待项目代码与环境文件齐备后使用。

## 原始课程链接

- [开发与测试流程](https://moodle.must.edu.mo/pluginfile.php/7008772/mod_resource/content/1/README_%E9%96%8B%E7%99%BC%E8%88%87%E6%B8%AC%E8%A9%A6%E6%B5%81%E7%A8%8B.html)
- [提交作业流程](https://moodle.must.edu.mo/pluginfile.php/7008774/mod_resource/content/1/README_%E6%8F%90%E4%BA%A4%E4%BD%9C%E6%A5%AD%E6%B5%81%E7%A8%8B.html)

Moodle 链接可能需要登录学校账号。

