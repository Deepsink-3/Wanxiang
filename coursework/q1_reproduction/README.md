# 第一题 · 复现明月·万象路线 B

上游版本 065315c，小组起点 98a6a19。直接调用 [官方入口](../../packages/energy-expert/examples/pvod_models_pipeline.py)。复现实测 Windows、CPython 3.10.14。只安装本实验所用依赖，不调用外部 API。以下命令在 coursework/ 下运行。

~~~powershell
uv venv --python 3.10.14 .venv
uv pip install --python .venv/Scripts/python.exe -r q1_reproduction/requirements.txt
.venv/Scripts/python.exe q1_reproduction/scripts/run.py
~~~

脚本将打印实际命令。配置见 [route_b.json](configs/route_b.json)。两个模型都进入测试，h、step、season-length 均为 96，context 为 672，num-samples 为 3。MLForecast 1.0.2 内置 TPE 种子 0，官方抽图种子 42。逐点文件、selection.json 和 execution.log 在 local_data/pvod/q2/，供第二题复用。数据 SHA-256 统一换行后计算。

## 复核入口

- [审核记录](results/audit.json) 给出切分边界、内层窗口数、选择与依赖版本。
- [指标表](results/metrics.csv) 从逐点预测独立计算，再与官方汇总核对。validation_rank 在测试行仍指验证排名。
- [逐窗 MAE](results/windows.csv) 与下图一一对应。上图固定取首窗，下图每根柱为昨日同期模型 MAE 减去岭回归 MAE。

![首个测试窗口和全部窗口的配对误差](figures/test_windows.png)

AutoRidge 在验证段的 MAE 为 0.499290，优于 SeasonalNaive 的 0.508167。测试 MAE 分别为 0.350358、0.372719，但 AutoRidge 只在 32 个窗口中的 18 个领先。复核时请同时看逐窗差异和总体均值。
