# 第三题 | 次日光伏功率预测

本目录为 C7 冻结版。solution.py 沿用 C5 弱光融合模型，run.py 为教师原件。Python 3.10.11（Windows x64），仅用 CPU，每个 LightGBM 模型 2 线程，随机种子 42。无需 API、GPU、预训练权重或上级目录模块。

## 本地复现

在本目录放入学生包中的原始 train.csv，使用 Python 3.10 的独立虚拟环境。使用已激活环境时执行

```powershell
python -m pip install -r requirements.txt
python -m pip check
python run.py
```

如使用配套 Windows 离线包，请将其解压到本目录的 wheels 子目录，改用 python -m pip install --no-index --find-links=wheels -r requirements.txt。其他系统请提前准备对应平台的依赖，未进行跨平台验证。运行时无需网络。公开验证期预期 SeasonalNaive 2.4727%，solution 1.8340%，均为 nMAE，越低越好。

## 评测接口

有独立样本时运行 python run.py CASE_DIR predictions.csv。CASE_DIR 含 history.csv 和 forecast.csv，均按 case_id 区分样本，站内时间升序。每例同站 672 行历史和 96 行当日预报，间隔 15 分钟。预报仅含 site、time、capacity_mw、nwp_ghi、nwp_temp（另有 case_id 由驱动移除）。驱动使用全部 train.csv 拟合一次，输出 case_id、time、prediction_mw。每例返回 96 个 MW 值，日期可在训练期之后，站点必须为训练中已知的 A、B、C。输入应完整，不能混站、缺行或乱序。

fit 仅使用传入训练表。两棵提升树模型分别估计日照包络归一化残差和相对残差，按场站转换功率。predict 根据预报辐照度在低于 250 W/m² 时逐步加大相对残差分支与岭回归权重，所有站点使用同一算法。训练数据、测试样本及测试真值不随提交包分发。实际成绩以教师离线评测为准。
