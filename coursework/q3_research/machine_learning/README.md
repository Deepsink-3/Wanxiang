# 第三题 · 成员 C 的次日光伏预测

**主候选**为 [state_study/submission](state_study/submission/)，即单个 LightGBM 集成的 relative。在两个提交候选中结构最简，774 场站日 nMAE 为 2.6532%，11 个月中有 8 个月低于原 C7。**备选**为 [c7/submission](c7/submission/) 的 low_ridge，扩展验证为 2.6587%，官方 12 月为 1.8340%。主候选的选择考虑复杂度和跨月表现，尚待与成员 B 同样本比较。[报告分稿](../../report/q3_ml_C.md)

## 交接给成员 B

[results/q3_cases.csv](results/q3_cases.csv) 遵循 docs/team-contracts 的接口与评测 v1。四个模型各有 rolling 36 行、official 12 行。每行一个场站日，含夜间 96 点，nmae_pct 的单位为百分数。按 split、model、site、forecast_date 唯一，跨模型比较前核对 split、site、forecast_date 的集合。分站平均后再对三站等权，两个 split 分开报告。

| 模型 | rolling | official |
|---|---:|---:|
| SeasonalNaive | 5.1572% | 2.4727% |
| Ridge | 3.5244% | 1.8383% |
| low_ridge | 3.1131% | 1.8340% |
| relative | 3.1489% | 1.8778% |

## 研究路线

1. [C4 数据分析](results/c4/C4.md) 比较三站的辐照度、功率和预报偏差，形成历史增强岭回归。
2. [C5 残差学习](results/c5_review/C5.md) 利用日照包络校正气象预报，再按站换算功率。
3. [tune5](tune5/README.md) 对比相对残差、弱光融合与分站权重。tune5/candidate 对应 low_ridge。
4. [C6](c6/C6.md) 对原融合方案做消融及分块自助检验，[图 1–5](c6/figures/) 展示贡献、天气差异和误差案例。
5. [C7](c7/README.md) 保存原融合方案和独立接口核验记录。
6. [state_study](state_study/README.md) 比较马尔可夫门控、功率残差与参数敏感性，简化为 relative。实验脚本不是交接入口，实际入口见上面的两个 submission 目录。

## 从本目录复现

Python 3.10.11，CPU，种子 42。学生包 train.csv 放入 official/ 及需要运行的 submission/，勿提交。绘图环境另装 matplotlib 3.10.9 及微软雅黑。以下为 PowerShell 命令，前两次滚动验证输出到本机临时目录，保留原实验表。

~~~powershell
python -m pip install -r state_study/submission/requirements.txt
python -B state_study/checks/verify.py
python -B validation/rolling_validation.py --split all --model state_study/submission/solution.py --out "$env:TEMP/q3_relative"
python -B validation/rolling_validation.py --split all --model tune5/candidate/solution.py --out "$env:TEMP/q3_low_ridge"
~~~

交接表保留 tune5/check/daily.csv 中的基线并将 candidate_solution 命名为 low_ridge，追加第一条滚动命令的 daily.csv 中的 candidate_solution，命名为 relative。fold1–4 映射为 rolling，december 映射为 official。用两次 predictions.csv 逐组核对 96 个时刻与日误差，date 改名 forecast_date，按交接表列序保存。

以下命令重建研究结果，会更新本机派生表。先运行 C6 生成逐点缓存，再运行状态研究。

~~~powershell
python -m pip install matplotlib==3.10.9
Push-Location c6
python -B experiment.py
python -B analyze.py
python -B plot.py
Pop-Location
Push-Location state_study
python -B train.py
python -B compare.py
python -B sensitivity.py
python -B plot.py
Pop-Location
python -B validation/rolling_validation.py --model state_study/gate_model.py --split all --out "$env:TEMP/q3_gate"
~~~
