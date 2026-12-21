# Deepsink-3 随机过程期末项目 · 协作规范 v1

仓库为 [Deepsink-3/Wanxiang](https://github.com/Deepsink-3/Wanxiang)，上游基准为 SLAI-wanxiang-automl/Wanxiang 的 065315c。以下分支、评审和文件命名是小组建议。课程要求以课程通知、作业 PDF 和学生包为准。[接口与评测](docs/interfaces.md)由三人共同确认，后续变更需通知使用方。

## 第一次交接

| 负责人 | 独立工作与建议首个 PR | 谁来验收 | 通过条件 |
|---|---|---|---|
| A | 复现双模型，提交命令、版本和选模证据 | B | 能从干净环境重跑，确认验证排名、测试误差及单窗图 |
| B | 用自制小样本定义场景、空组与指标测试 | A | 手算结果与脚本一致，场景规则在分析测试误差前记录 |
| C | 复跑原始学生包，建立统一验证入口 | B | 两条基线、12 个样本和时间边界一致 |

第二轮 A 交付多模型统一预测，B 接入真实结果并实现统计模型，C 完成机器学习与消融。B、C 在相同日期上互跑对方的算法。A 整合报告和仓库，B 整合 PPT，C 独立检查最终离线程序。成员分工在最终报告按实际完成情况填写。

## 按题目组织文件

目录相对 coursework/。分支示例可按任务调整，已有分支不需要改名。上游源码、许可证与提交历史保留。

| 目录 | 维护者 | 交付内容 |
|---|---|---|
| [q1_reproduction](q1_reproduction/) | A | 环境、配置、路线 B 的复现脚本与结果 |
| [q2_comparison](q2_comparison/) | A、B | A 维护 models/ 和预测导出，B 维护 analysis/ 和场景图表 |
| [q3_research](q3_research/) | B、C | B 维护 statistical/，C 维护 machine_learning/ 和统一验证 |
| shared/、docs/ | 共同 | 接口检查与协作约定，改动由使用方复核 |
| [submission](submission/) | C | 最终离线评测包 |
| report/、presentation/ | 各自分稿 | 按章节分文件，A 整合报告，B 整合 7 分钟汇报 |

## 开发入口

1. [协作与评审](docs/collaboration.md) · [实际贡献记录](docs/contributions.md)
2. [数据与程序接口](docs/interfaces.md) · [评价与切分](docs/evaluation.md)
3. [环境与检查命令](docs/environment.md) · [最终提交](submission/)

这里只定义目标路径和交接方式，各题实现由对应任务 PR 补齐。旧个人目录只作为迁移来源，后续不在主分支维护两套入口。
