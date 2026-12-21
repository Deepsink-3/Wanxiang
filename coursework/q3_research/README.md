# 第三题 · 自主研究

B 维护 statistical/，C 维护 machine_learning/。公共入口按任务放在 official/、validation/、results/、figures/。最终程序进入 ../submission/。

衔接 C 的 feature/ml-forecasting 分支时，先保留 machine_learning/state_study/submission/solution.py。后续由 C 在自己的 PR 整理公共验证入口和重复嵌套目录，修改路径后对照原版基线与逐站结果。无需为适配规范重写实验历史。B、C 遵循同一[模型接口](../docs/interfaces.md)和[验证日期](../docs/evaluation.md)。
