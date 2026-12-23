# 第三题 · 候选模型的稳健性复核

成员 A 复用 B 的 [Level7](../statistical/solution_statistical.py)、C 的 [low_ridge](../machine_learning/c7/submission/solution.py) 和 [relative](../machine_learning/state_study/submission/solution.py)，与学生包原版 Ridge 同窗回放。独立候选 [H3_R10](candidate/solution.py) 基于 C 的 relative，去掉 7 日特征，保留 1、3 日特征，按 90% 与原版 Ridge 的 10% 加权。小组最终选用 [H3_R10 离线包](../../submission/)。

## 复跑

在本目录使用独立环境（实测 Windows、Python 3.10.14）。PV_STUDENT 指向含原始 run.py、solution.py 和 train.csv 的学生包。请保留断言，勿用 python -O。

~~~powershell
$env:PV_STUDENT = 'D:\path\to\Wanxiang_PV_Student'
python -m pip install -r requirements.txt
python experiments/test_history.py
python experiments/interface.py
python experiments/generate.py
python experiments/compare.py
~~~

历史扰动测试检查特征边界。接口测试在临时目录把已有序列平移 365 天，构造 36 个 case 共 3456 个预测点，只检查调用和输出，耗时随机器变化。generate 调用原版 run.replay，逐点检查候选与加权公式一致，缓存写入忽略目录 local_data/。compare 和接口测试会重写 results/ 下相应表格。单独复核公开分数时，将 candidate/solution.py 放进学生包的干净副本覆盖同名文件，在副本内执行 python run.py。

## 如何解读结果

[汇总表](results/comparison.csv) 按各时点绝对误差除以场站容量再取平均，nMAE 单位为 %，越小越好。

|模型|公开 12 月 4 天|共同 36 站日|扩展 774 站日|56 轮均值|各自最差 6 轮均值|
|---|---:|---:|---:|---:|---:|
|Ridge|1.8383|3.5244|3.1319|3.2557|4.3188|
|Level7|1.8247|3.5441|3.0559|3.0853|4.4348|
|low_ridge|1.8340|3.1131|2.6587|2.7608|3.7897|
|relative|1.8778|3.1489|2.6532|2.7619|3.7949|
|H3_R10|1.7891|3.1505|2.6418|2.7232|3.6373|
|H3_R20|1.7574|3.1600|2.6528|2.7320|3.6414|

- 公开回放训练至 2025-11-29，预测 12 月 7、15、23、31 日。dec25 覆盖 7 至 31 日。扩展集另含 2 至 11 月每月 8 日至月末，逐月用此前数据重训。共同集取其中 4、6、8、10 月的 8、16、24 日。
- [56 轮](results/rounds.csv) 分别以 4 至 9 月月初及 9 月 20 日为训练截止点（不含当天）。每个截止点重训一次，留 7 天作历史，之后连续预测 96 天。按起点偏移 0 至 7 分组，每隔 8 天取一次，三站同步，每轮 36 站日。异步表枚举三站各选偏移的 3584 种组合。窗口重叠，不能视作独立盲测。
- H3_R10 在 56 轮中有 35 轮优于 low_ridge，共同集落后 0.0374 个百分点。扩展集差值为 −0.0169 个百分点。[7 日区块重采样](results/paired_7.csv) 的 95% 区间为 [−0.0390, 0.0051]，包含零。按月同步三站做循环区块抽样 5000 次，种子 42，另列 14 日结果。比较过多组参数后，这些区间仅作描述。H3_R20 公开分更好，扩展集与 56 轮均值略差。以上均为已知数据上的探索，无法保证隐藏集排名。

## 其他列

H0、H1、H3 对应 relative 的历史特征消融，R20 将 Ridge 权重改为 20%。F1 至 F7 按 compare.py 的 fixed 组合等权平均，索引依次为 Ridge、Level7、low_ridge、relative，F8 取四者中位数。global_fit 和 site_fit 在截止前 35 天中预留 7 天历史、用其余 28 天按 0.1 步长选全局或分站权重，内层模型仅用更早数据训练。site_pick 分站选单模型。这三项未做逐月回放，空格表示未评测。

correlation 统计预报辐照度为正时的有符号归一化误差相关性。scenarios 仅作事后诊断，稳定与变化按相邻日实测平均辐照度之差的绝对值划分，阈值为该站训练期中位数。分组所用的未来实测值不传给模型。
