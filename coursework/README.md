# Deepsink-3 随机过程期末项目 · 协作规范 v1

仓库为 [Deepsink-3/Wanxiang](https://github.com/Deepsink-3/Wanxiang)，上游基准为 SLAI-wanxiang-automl/Wanxiang 的 065315c。以下分支、评审和文件命名是小组建议。课程要求以课程通知、作业 PDF 和学生包为准。[接口与评测](shared/接口与评测.md)由三人共同确认，后续变更需通知使用方。

## 第一次交接

| 负责人 | 独立工作与建议首个 PR | 谁来验收 | 通过条件 |
|---|---|---|---|
| A | 复现双模型，提交命令、版本和选模证据 | B | 能从干净环境重跑，确认验证排名、测试误差及单窗图 |
| B | 用自制小样本定义场景、空组与指标测试 | A | 手算结果与脚本一致，场景规则在分析测试误差前记录 |
| C | 复跑原始学生包，建立统一验证入口 | B | 两条基线、12 个样本和时间边界一致 |

第二轮 A 交付多模型统一预测，B 接入真实结果并实现统计模型，C 完成机器学习与消融。B、C 在相同日期上互跑对方的算法。A 整合报告和仓库，B 整合 PPT，C 独立检查最终离线程序。成员分工在最终报告按实际完成情况填写。

## 文件归属

所有课程新增内容放在 coursework/。保留上游 packages/、examples/、许可证和历史。最终在根 README 顶部增加课程入口。以下为目标路径，未完成的目录无需建空文件。

| 相对于 coursework/ | 维护者 | 内容 |
|---|---|---|
| member_A/ | A | run_a.py、环境、导出、results/ 下的指标、图和选模记录 |
| member_B/ | B | 第二题分析、图表、solution_statistical.py |
| q3_research/machine_learning/ | C | tune5/candidate/solution.py、validation/、消融与基线 |
| shared/ | 三人 | 接口、检查程序、共同评测日期，变动由使用方复核 |
| report/、presentation/ | 各自写分稿 | 分稿使用 A、B、C 后缀，合稿只由对应整合人编辑 |
| final_submission/ | C | 原始 run.py、最终 solution.py、必要模块、依赖与离线运行说明 |

## Git 协作

每人用自己的账号和本机 Git 身份。先运行 git config user.name 和 git config user.email 核对归属，邮箱可用本人 GitHub 已关联的 noreply 地址。不要共用凭据。以下是新成员首次克隆示例，已有仓库先检查 git remote -v，确认推送目标。

~~~bash
git clone https://github.com/Deepsink-3/Wanxiang.git
cd Wanxiang
git remote add upstream https://github.com/SLAI-wanxiang-automl/Wanxiang.git
git switch -c b/q2-scenarios origin/main
# 完成并验证本次工作后，只暂存本次文件
git add coursework/member_B/
git diff --cached --stat
git commit -m "feat(q2): 按预先定义的天气变化阈值划分窗口"
git push -u origin HEAD
~~~

- 每个任务从更新后的 origin/main 建分支，如 a/q1-replay、b/q3-stat、c/q3-validation。PR 的目标仓库必须是 Deepsink-3/Wanxiang，目标分支 main。不要误发到上游。
- 一次提交表达一个可验证的变化。标题用类型、范围和动作，例如 test(q3) 检查预测维度和时间顺序。真实的失败实验也有价值，写清结果和舍弃理由。无需按人数凑提交数、补造时间、代签或重写历史。
- 提交前看 git diff --cached，排除密钥、隐私、环境、缓存、原始数据及大体积中间文件。公开报告仅填写课程需要且成员同意公开的信息。逐点文件在组内传递，仓库提供生成命令、校验方式及小型汇总。
- 每个 PR 至少由一位其他成员实际复核，留下命令、结果或发现的问题。推荐保留提交的 merge commit。若暂时无法启用保护规则，按同样流程人工执行。合并前确认没有覆盖他人修改。
- 报告贡献表按成员记录 GitHub 用户名、实际工作、PR 或提交链接、可复现结果和交叉复核内容。用 git log --no-merges --oneline main -- coursework 查看课程改动，排除上游历史。不要把整合人上传的分稿当成其独立成果。

## 合稿检查

1. 新克隆小组仓库，分别按前两题、第三题说明运行。核对指标、图表与选模日志，记录提交号和数据版本。
2. 第一题包含信息边界、内层调参、验证排名、测试误差和单窗图。第二题至少三种方法、两种场景、样本量、误差表、典型失败时段与适用条件。第三题写清可检验假设、基线、消融或失败分析、局限。
3. 报告列组织、Fork 地址、贡献和引用。检查 PPT 实测时长不超过 7 分钟。按最新通知发仓库链接，保留可打包的完整材料。提交前从未登录视角确认链接能打开。
