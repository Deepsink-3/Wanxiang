# 数据与程序接口（第二题 v2，第三题兼容 v1）

路径相对 coursework/。新增可选字段须保持原字段含义。变更键、单位、切分或必填字段需升级接口版本并由使用方复核。

## A → B · 第二题

A 交付 q2_comparison/results/ 下两个 UTF-8 CSV，带表头、不写索引、无空值及无穷值。使用同一次导出的文件，记录两份 SHA-256、生成命令和代码提交号。旧宽表不能直接改名使用。

### predictions.csv

每行是一个模型在一次起报中对一个时刻的预测。唯一键为 site、split、forecast_origin、target_time、model。

| 列 | 定义 |
|---|---|
| site | station00 |
| split | validation 或 test，分开计算，默认导出两段 |
| forecast_origin、target_time | 最后已知时刻、目标时刻。YYYY-MM-DD HH:MM:SS，保留源时间轴 |
| horizon | 1 至 96 的整数，目标时刻等于起点加 horizon × 15 分钟 |
| model | SeasonalNaive、AutoRidge、SeasonalMean7；AutoLasso 为补充，可扩展 |
| y_true、y_pred | 原文件功率单位。所有模型的目标点和真值一致，预测不裁剪 |

旧 time 对应 target_time，lead 对应 horizon，各模型列转成 model、y_pred。每个模型每段 3072 行。验证首点 2019-04-08 19:45，测试首点 2019-05-11 17:45。窗口跨自然日，按起点分组。

### weather.csv

每个 site、split、forecast_origin、target_time 组合一行，保留 station00 的 7 个 nwp_* 和 6 个 lmd_* 字段。按这四列左连接，要求 many_to_one 且全部匹配。预报发布时间不可核验，forecast_origin 表示实验窗口。实测气象只用于事后归因。按 split 过滤后再统计，不能将不同模型重复的气象行当独立观测。

## B ↔ C · 第三题

B 提交 q3_research/statistical/solution_statistical.py，C 提交 q3_research/machine_learning/state_study/submission/solution.py。均导出 fit(train) 和 predict(models, history, forecast)。以课程原版 run.py 和学生包 README 为准。学生包原件保存在仓库旁的 Wanxiang_PV_Student/，不要覆盖原版 solution.py。

| 输入输出 | 约定 |
|---|---|
| fit(train) | 每轮仅用传入 DataFrame 拟合一次，返回模型及预处理参数。不能自行读取完整训练表 |
| history | 同一场站连续 672 行，含 site,time,capacity_mw,nwp_ghi,nwp_temp,lmd_ghi,lmd_temp,power_mw |
| forecast | 同站次日 00:00 到 23:45 共 96 行，仅有上述前五列，time 为无时区本地时间 |
| predict 返回值 | 按 forecast 顺序的一维有限数值数组，形状 (96,)，单位 MW。不能依赖原始行索引、读取未来实测、跨样本缓存测试信息或更新模型 |

~~~bash
python shared/check.py q3 ../../Wanxiang_PV_Student ../../Wanxiang_PV_Student/solution.py
python shared/check.py q3 ../../Wanxiang_PV_Student q3_research/statistical/solution_statistical.py
python shared/check.py q3 ../../Wanxiang_PV_Student q3_research/machine_learning/state_study/submission/solution.py
~~~

检查器执行指定的可信代码，核对原版 run.py 的字节指纹和日历，调用官方 replay 并交换样本顺序重复预测。这只能发现部分状态依赖，还要审阅特征生成、拟合边界和文件读取。最终在独立目录放好原始 run.py、最终 solution.py、依赖模块和本地 train.csv，直接执行 python run.py。复制 run.py 时保持原始换行符。
