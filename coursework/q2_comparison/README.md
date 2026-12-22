# 第二题 · 模型运行与场景分析交接

在 coursework/ 按[第一题](../q1_reproduction/README.md)完成环境配置与官方评测。随后执行以下命令。

~~~powershell
.venv/Scripts/python.exe q2_comparison/models/run.py
.venv/Scripts/python.exe shared/check.py q2 q2_comparison/results
.venv/Scripts/python.exe q2_comparison/models/test_models.py
~~~

A 的脚本只写模型结果，B 在 analysis/ 下生成 q2_metrics.csv 和图表。两种基线直接复用第一题输出。扩展模型调用同一 train_validation_test，固定 7 天、步长 96、预测 96 点，top_k=2 保留两者，避免验证排名过滤。验证与测试各有 32 个完整窗口。用干净的 local_data/pvod/ 运行，以免混入旧 AutoLasso 文件。

## 给 B 的交接说明

将同一批 predictions.csv、weather.csv 放到 q2_comparison/results/，按 [SHA256.txt](results/SHA256.txt) 核对。旧版含 AutoLasso 的文件不要混用。按列名读取，先选 test 再连接。每个起报窗口跨两个自然日，时区和功率单位沿用原表。

~~~python
from pathlib import Path
import pandas as pd

root = Path("q2_comparison/results")
keys = ["site", "split", "forecast_origin", "target_time"]
pred, weather = [pd.read_csv(root / f"{name}.csv", parse_dates=keys[2:])
                 .query("split == 'test'") for name in ("predictions", "weather")]
joined = pred.merge(weather, on=keys, how="left", validate="many_to_one", indicator=True)
assert len(joined) == 12288 and joined["_merge"].eq("both").all()
~~~

先从 weather 的 3072 条唯一观测定义场景，再把标签关联给模型。最终结果按[评价规范](../docs/evaluation.md)汇总。建议检查七日中位数在典型时刻能否减小误差，以及哪些窗口导致它的 RMSE 高于均值。参见[全样本重算指标](results/model_metrics.csv)。
