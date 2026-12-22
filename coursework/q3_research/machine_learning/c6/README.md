# C6 复现说明

将 c6 与项目中的 official、tune5 并列放在 coursework/q3_research/machine_learning 下。把学生包 train.csv 放到 official。使用原 C5 的 Python 3.10.11 及 requirements_c5.txt，绘图另需 matplotlib 3.10.9 和微软雅黑。Windows PowerShell 进入 c6 后执行

```powershell
python experiment.py
python analyze.py
python plot.py
```

experiment.py 在内存中基于同组 C5 推荐版 tune5/candidate/solution.py 生成消融变体，依赖固定源码结构，只对已核对的项目源码运行。四进程按月份并行，单模型单训练线程，随机种子 42。每折 10 组双模型训练。每个月各站首日另核对逐样本预测与批量结果。analyze.py 还逐日比对 tune5/dev_daily.csv 和 review_daily.csv 的 low_ridge 记录。points_*.csv 仅供本地分析，不应提交。图表可直接由汇总表重绘。

## 表格说明

- daily.csv 为每站每日 nMAE（%），jump 表示天气变化超过历史中位数，ghi_mae 单位 W/m²。
- summary.csv 的 delta 是对应行减 full 的差值（百分点），正值表示完整模型更优。lo7、hi7 和 lo14、hi14 为两种分块长度下的区间。场景内先按站汇总再取等权均值。
- contrasts.csv 的 interaction 为小变化日历史增益减大变化日历史增益。其他行均以名称中前者减后者。使用 14 天分块。
- full 为原推荐版，old 为日照包络分支，relative 为相对残差分支，fixed 为双分支等权，no_ridge 是动态调整两分支但不加岭回归，physical 是不校正气象预报的功率转换。ridge 为官方岭回归。
- h0 不用当前样本历史，h1、h3、h5 将所有历史统计截短到相应最大天数，更长的统计窗口退化成当前可用长度。full 用 7 天。均保留训练期历史标签，每站最初七日只作特征上下文。
- power、irr 分别移除历史功率和历史实测辐照度派生特征。temp 同时移除温度输入与功率转换中的温度项。sun 移除经验日照包络派生项，并将第一分支改为未归一化残差。shape 移除指定的预报曲线统计量，保留包络相关量。消融列在训练中置零，树不能按该列分裂。特征组有相关性和交互，贡献不可相加。
- 只发布汇总和绘图材料。绘制案例图的逐点数值由 analyze.py 在本地重新生成。PNG 为 2448 × 1377，SVG 适合在 PowerPoint 中放大。
