# 第三题离线评测包 · H3_R10

本目录可独立使用。保留学生包原始 `run.py`，`solution.py` 来自小组提交 `8e2f6ee` 的 `coursework/q3_research/robustness/candidate/`。模型接收七天历史，仅保留最近一天和三天的历史特征，将相对辐照度残差模型转换的功率与分站 Ridge 按 9∶1 加权。训练和预测均在本地完成，无需下载权重。

实测 Windows x64、Python 3.10.11，LightGBM 使用 CPU 2 线程，随机种子 42。以下命令均在本目录执行。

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

公开验证训练至 2025-11-29，每站预测 12 月 7、15、23、31 日。预期 nMAE 为 SeasonalNaive 2.4727%、solution 1.7891%。这是本地结果。

## 外部盲测

~~~sh
python -B run.py CASE_DIR predictions.csv
~~~

CASE_DIR 为样本目录，包含 history.csv 和 forecast.csv，两表以 case_id 关联。原始驱动用完整 train.csv 拟合一次，再逐例预测。每例是已知场站 A、B、C 之一，按本地时间升序排列，间隔 15 分钟。history 含 672 行，字段为 site、time、capacity_mw、nwp_ghi、nwp_temp、lmd_ghi、lmd_temp、power_mw。forecast 含次日 00:00 至 23:45 共 96 行，仅保留前五列。两表另含驱动使用的 case_id。输出列为 case_id、time、prediction_mw。每例返回形状 (96,) 的有限 MW 数组，样本之间不共享测试信息。

## 复核记录

公开验证中 H3_R10 在 A、B、C 站分别为 2.1418%、1.1594%、2.0661%。12 个样本各输出 96 点，调换顺序结果一致。另将已知数据日期平移 365 天模拟 36 例，外部命令输出 3,456 点，逐例时间对齐，均在装机容量范围内。逆序调用结果与命令行输出一致（绝对容差 1e−8 MW），预测前后模型状态未变。模拟只检验接口，隐藏集成绩未知。

可在本目录核对原始驱动和数据的 SHA-256。

~~~powershell
Get-FileHash run.py, train.csv -Algorithm SHA256
~~~

| 文件 | SHA-256 |
|---|---|
| run.py | `707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d` |
| train.csv（本地提供） | `31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a` |

在完整仓库的 coursework 目录可另行运行以下交叉检查。将 STUDENT_DIR 替换为含原始 run.py、solution.py 和 train.csv 的学生包目录。

~~~sh
python -B shared/check.py q3 STUDENT_DIR submission/solution.py
~~~

## 合稿检查

1. 新克隆小组仓库，分别按前两题、第三题说明运行。核对指标、图表与选模日志，记录提交号和数据版本。
2. 第一题包含信息边界、内层调参、验证排名、测试误差和单窗图。第二题至少三种方法、两种场景、样本量、误差表、典型失败时段与适用条件。第三题写清可检验假设、基线、消融或失败分析、局限。
3. 报告列组织、Fork 地址、贡献和引用。检查 PPT 实测时长不超过 7 分钟。按最新通知发仓库链接，保留可打包的完整材料。提交前从未登录视角确认链接能打开。
