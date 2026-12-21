# Git 协作

每人用自己的账号和本机 Git 身份。先运行 git config user.name 和 git config user.email 核对归属，邮箱可用本人 GitHub 已关联的 noreply 地址。不要共用凭据。以下是新成员首次克隆示例，已有仓库先检查 git remote -v，确认推送目标。

~~~bash
git clone https://github.com/Deepsink-3/Wanxiang.git
cd Wanxiang
git remote add upstream https://github.com/SLAI-wanxiang-automl/Wanxiang.git
git switch -c b/q2-scenarios origin/main
# 完成并验证本次工作后，只暂存本次文件
git add coursework/q2_comparison/analysis/
git diff --cached --stat
git commit -m "feat(q2): 按预先定义的天气变化阈值划分窗口"
git push -u origin HEAD
~~~

- 每个任务从更新后的 origin/main 建分支，如 a/q1-replay、b/q3-stat、c/q3-validation。PR 的目标仓库必须是 Deepsink-3/Wanxiang，目标分支 main。不要误发到上游。
- 一次提交表达一个可验证的变化。标题用类型、范围和动作，例如 test(q3) 检查预测维度和时间顺序。真实的失败实验也有价值，写清结果和舍弃理由。无需按人数凑提交数、补造时间、代签或重写历史。
- 提交前看 git diff --cached，排除密钥、隐私、环境、缓存、原始数据及大体积中间文件。公开报告仅填写课程需要且成员同意公开的信息。逐点文件在组内传递，仓库提供生成命令、校验方式及小型汇总。
- 每个 PR 至少由一位其他成员实际复核，留下命令、结果或发现的问题。推荐保留提交的 merge commit。若暂时无法启用保护规则，按同样流程人工执行。合并前确认没有覆盖他人修改。
- 报告贡献表按成员记录 GitHub 用户名、实际工作、PR 或提交链接、可复现结果和交叉复核内容。用 git log --no-merges --oneline main -- coursework 查看课程改动，排除上游历史。不要把整合人上传的分稿当成其独立成果。

任务开始前在 Issue 或 PR 写明题目、负责人、输入输出、依赖和验收条件。涉及共享表结构或日期的修改需列出迁移办法。评审者复核后作者通过追加提交修正，避免改写共享分支历史。上面的命令以新克隆的 origin 为例；若组仓库别名为 team，先核对远端 URL，再将命令中的 origin 换成 team。
