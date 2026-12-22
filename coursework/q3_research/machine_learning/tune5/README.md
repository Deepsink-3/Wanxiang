# C5 第二轮实验记录

推荐运行 candidate/solution.py，配套 run.py 与老师原件一致。relative.py 为开发集首选单模型。根目录 solution.py 仅供 experiment.py 调用，默认 combined 不是推荐版。原 C5 未覆盖。

## 复现
Python 3.10.11。在项目根目录并列放置 official 和 tune5。official/train.csv 为学生包训练数据，压缩包未包含。进入 tune5 后执行以下命令。
```powershell
python -m pip install -r candidate/requirements_c5.txt
python experiment.py dev
python experiment.py review
python summary.py .
Copy-Item ../official/train.csv candidate/train.csv
Set-Location candidate
python run.py
```
D 盘现有目录已准备好数据，无需再复制。两轮汇总 dev_daily 和 review_daily 按站、日及模型记录。score 为全天 nMAE 百分数。弱光仅含预报大于 0 且不超过 200 W/m² 的时点，按站分别将 weak_sum 合计除以 weak_n 合计，再平均三站。core 取每月 8、16、24 日，12 月取官方四天。check/scores.csv 为 C3 对推荐版的独立程序复核。

## 设计
每折用月初前数据拟合，12 月截至 11 月 29 日。预测 2 至 11 月各月 8 日至月底、12 月 7 日至月底。共 774 个场站日，冬季只含 2、12 月共 138 个场站日。相邻窗口重叠。4、6、8、10 月用于选型，5、7、9、11 月复核，3 月补充。批量评估与逐样本特征推理结果已检查一致。逐点评估含夜间。

C5 沿用日照包络校正。relative 使用 58 个特征和 115 轮 LightGBM，将辐照度误差除以预报 G 加 0.035（kW/m²），并用同一尺度加权绝对误差。加入日照长度、局部归一化和曲线波动特征。fixed 为两模型均值。site_mix 用各站训练末 21 天选取相对模型权重 0、0.25、0.5、0.75、1，以归一化 MAE 加 0.0015 倍权重偏离 0.5 的平方为目标。uncertain 用两模型归一化功率分歧除以 0.03+0.35G 并截断到 0 至 1，最高回退 50% 至未校正的气象功率模型。该分歧仅为不确定性代理。combined 同时使用分站、弱光与分歧。cautious 为弱光融合加最多 30% 分歧回退。

推荐 low_ridge。设 L 为 1−G/0.25 截断到 0 至 1。weak 将 fixed 按 L 向 relative 移动，再按 0.45L 向官方分站岭回归移动得到 low_ridge。250 W/m² 是平滑权重上界，区别于评估用的 200 W/m²。仅使用当前预报和同站历史，无日期切换。

## 结论与限制
开发集最优 relative 总体 2.9877%，但 2 月 2.3575% 高于原版 2.2753%。复核后改荐 low_ridge，原 C5 到推荐版在 774 场站日为 2.7033% 到 2.6587%，冬季 1.9900% 到 1.9641%，冬季弱光 2.5116% 到 2.4653%。各月全天平均均下降，但 2 月弱光从 2.5150% 升至 2.5284%。uncertain 冬季全天最低 1.9610%，site_mix 冬季弱光最低 2.4627%。推荐版在官方 12 月从 1.9477% 降到 1.8340%，仍有 A、C 两站不及 Ridge。推荐使用了复核信息，以上为探索性结果，不代表独立盲测。没有独立年份验证。
