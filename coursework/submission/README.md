# 随机过程期末作业 · 代码运行说明

以下两组命令均从解压后的 submission 目录开始，在 Windows PowerShell 中运行。实测 Windows x64、CPython 3.10.11、CPU。前两题与第三题的 NumPy 版本不同，请使用两个独立环境。完整依赖与版本见各自的 requirements.txt。

## 第一、二题 · 明月·万象路线 B

需要 Git 和[明月·万象](https://github.com/SLAI-wanxiang-automl/Wanxiang)的官方框架及 PVOD 数据。使用版本 `065315cc5542dcdc6963332a47c5f21e691dbae8`。运行时从本地仓库导出该版本的 packages/energy-expert 到临时工作目录，原仓库保持不变。示例假设 submission 与 Wanxiang 并列。若尚无本地仓库，先执行以下命令。

~~~powershell
git clone https://github.com/SLAI-wanxiang-automl/Wanxiang.git ../Wanxiang
~~~

在同一个 PowerShell 窗口依次执行。第二题的辅助脚本随题存放在 `q2_comparison/shared/`。为兼容原始运行脚本，以下命令仅在临时目录中将其复制到 `coursework/shared/`，无需调整提交文件夹。已有其他位置的完整仓库时，修改第一行路径即可。依赖见 [前两题版本清单](q1_reproduction/requirements.txt)，包括 NumPy 1.26.4、pandas 2.3.3、MLForecast 1.0.2、StatsForecast 2.0.2 和 Optuna 4.5.0。

~~~powershell
$repo = (Resolve-Path ../Wanxiang).Path
$work = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
git -C $repo archive --format=zip -o "$work/framework.zip" 065315cc5542dcdc6963332a47c5f21e691dbae8 packages/energy-expert
Expand-Archive "$work/framework.zip" -DestinationPath $work
$course = New-Item -ItemType Directory -Path "$work/coursework"
Copy-Item q1_reproduction -Destination $course -Recurse
$second = New-Item -ItemType Directory -Path "$course/q2_comparison"
Copy-Item q2_comparison/models,q2_comparison/analysis -Destination $second -Recurse
Copy-Item q2_comparison/shared -Destination $course -Recurse
Write-Output "实验目录 $work"
Push-Location $work
py -3.10 -m venv .venv12
$p12 = (Resolve-Path .venv12/Scripts/python.exe).Path
& $p12 -m pip install -r coursework/q1_reproduction/requirements.txt
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
Set-Location coursework
& $p12 -B q1_reproduction/scripts/run.py
& $p12 -B q2_comparison/models/run.py
& $p12 -B q2_comparison/analysis/q2.py q2_comparison/results
Pop-Location
~~~

- **第一题**读取实验目录下的 packages/energy-expert/dataset/PVOD/station00.csv。配置见 [route_b.json](q1_reproduction/configs/route_b.json)。上下文 672 点，预测长度与步长均为 96 点。MLForecast 内置 TPE 种子为 0，试验 3 次，官方绘图种子为 42。
- **第二题**复用第一题生成的 coursework/local_data/pvod/q2/，另算七日同期均值和中位数，场景分析无额外随机采样。提交目录 q2_comparison/shared/ 中的 export_q2.py 和 check.py 负责导出并校验逐点预测与气象记录。
- 结果位于上方打印的实验目录。第一题查看 coursework/q1_reproduction/results/ 和 figures/，第二题查看 coursework/q2_comparison/results/ 和 figures/。如需保留结果，请在清理临时目录前复制。

## 第三题 · H3_R10 离线预测

将学生包的 train.csv 放入 q3_forecasting/，与原始 run.py 和 solution.py 同级，保持原始行列顺序。无需前两题的框架。依赖见[第三题版本清单](q3_forecasting/requirements.txt)，包括 NumPy 2.2.6、pandas 2.3.3、SciPy 1.15.3、scikit-learn 1.7.2、LightGBM 4.6.0 和 threadpoolctl 3.8.0。LightGBM 随机种子为 42，使用 2 个 CPU 线程。

~~~powershell
Push-Location q3_forecasting
py -3.10 -m venv .venv3
$p3 = (Resolve-Path .venv3/Scripts/python.exe).Path
& $p3 -m pip install -r requirements.txt
& $p3 -B run.py
Pop-Location
~~~

公开验证预期 nMAE 为 SeasonalNaive 2.4727%、H3_R10 1.7891%。准备好环境后可离线运行。外部评测在 q3_forecasting/ 目录执行 `.venv3/Scripts/python.exe -B run.py CASE_DIR predictions.csv`，将 CASE_DIR 替换为包含 history.csv 和 forecast.csv 的样本目录。
