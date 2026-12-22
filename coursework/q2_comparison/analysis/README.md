# 成员 B 的第二题分析

小组 main 合并 PR #1 后，从 coursework/ 运行。实测 Windows、Python 3.13.5、NumPy 2.1.3、pandas 2.2.3、matplotlib 3.10.0。分析无随机性。

~~~powershell
python -m unittest discover -s q2_comparison/analysis -v
python q2_comparison/analysis/q2.py
~~~

无参数时只从仓库自带的 station00 生成 analysis/preview/，三日均值用于补充比较。测试里的 AutoRidge 采用人工常数误差 2，仅在临时目录校验接口，不能用于报告。

## 接收 A 的真实导出

确认 predictions.csv 和 weather.csv 来自同一次运行，记录生成命令与版本，另与原始模型输出核对 AutoRidge。把两张表放在 q2_comparison/results 下。

~~~powershell
python shared/check.py q2 q2_comparison/results
python q2_comparison/analysis/q2.py q2_comparison/results
~~~

程序分段生成 results/q2_metrics.csv、q2_windows.csv、q2_case.csv、q2_window_metrics.csv 和 figures/ 下的图。案例表记录输入哈希值，逐窗误差表供均值与中位数的 MAE、MSE 对照。正式案例使用交接表中的所有模型共同选段，本次为昨日同期、AutoRidge、七日均值及七日中位数。报告与第 4、5 页使用正式结果。
