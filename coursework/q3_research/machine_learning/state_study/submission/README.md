# 第三题主候选 · relative

在本目录运行。Python 3.10.11、Windows x64、CPU，LightGBM 使用 2 个线程，随机种子 42。一个 LightGBM 集成估计相对辐照度残差，随后按站拟合的功率转换关系输出 MW。无需 GPU、网络服务或预训练权重。只在 fit 中使用传入的训练数据。

## 安装与公开复现

用 Python 3.10 创建并激活独立环境，把学生包原始 train.csv 放到此目录，保留原始列顺序和时间顺序。数据不提交 Git。

~~~sh
python -m pip install -r requirements.txt
python -m pip check
python -B run.py
~~~

已测直接运行依赖为 numpy 2.2.6、pandas 2.3.3、scipy 1.15.3、scikit-learn 1.7.2、lightgbm 4.6.0 和 threadpoolctl 3.8.0。requirements.txt 锁定完整环境。跨平台时请使用匹配系统、处理器架构和 Python 版本的发行包，其他平台尚未实测。

离线安装时，先在相同平台的联网环境执行第一行，复制 wheels 目录到离线机，再执行后两行。不要提交 wheels。

~~~sh
python -m pip download --only-binary=:all: -r requirements.txt -d wheels
python -m pip install --no-index --find-links=wheels -r requirements.txt
python -m pip check
~~~

公开验证训练至 2025-11-29，每站预测 12 月 7、15、23、31 日。预期 nMAE 为 SeasonalNaive 2.4727%、solution 1.8778%。这是本地结果。

## 外部盲测

~~~sh
python -B run.py CASE_DIR predictions.csv
~~~

CASE_DIR 为样本目录，包含 history.csv 和 forecast.csv，两表以 case_id 关联。原始驱动用完整 train.csv 拟合一次，再逐例预测。每例是已知场站 A、B、C 之一，按本地时间升序排列，间隔 15 分钟。history 含 672 行，字段为 site、time、capacity_mw、nwp_ghi、nwp_temp、lmd_ghi、lmd_temp、power_mw。forecast 含次日 00:00 至 23:45 共 96 行，仅保留前五列。两表另含驱动使用的 case_id。输出列为 case_id、time、prediction_mw。每例返回形状 (96,) 的有限 MW 数组，样本之间不共享测试信息。

在上级 state_study 目录运行 python -B checks/verify.py 可复核公开成绩、模拟接口、逆序一致性和边界输入。模拟成绩不代表教师盲测。
