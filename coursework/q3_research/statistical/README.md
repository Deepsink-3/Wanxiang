# 成员 B 的统计模型

以下命令从 coursework/ 执行。学生包原件在仓库同级的 Wanxiang_PV_Student，保留原版 solution.py。实测 Python 3.13.5、numpy 2.1.3、pandas 2.2.3、matplotlib 3.10.0。算法确定性运行，无需随机种子。统计候选仅需要 NumPy 与评测器提供的 pandas。

~~~powershell
$b = 'q3_research/statistical'
$d = '../../Wanxiang_PV_Student'
python "$b/process.py" $d
python "$b/validate.py" $d
python shared/check.py q3 $d "$b/solution_statistical.py"
~~~

process.py 生成分布、日内月度曲线、相关、转移表及图。validate.py 生成 results/q3_cases.csv 和 q3_summary.csv。使用未修改的 run.py 做独立自测时，在空白目录复制原版 run.py、train.csv，并将 solution_statistical.py 复制为 solution.py，进入该目录执行 python run.py。预期为 2.4727% 与 1.8247%。

## 交叉复核

使用成员 C 的 736881b，在另一工作树检出对应版本，令 $c 指向其 coursework/q3_research/machine_learning。下列命令加载候选代码，先核实来源。交叉运行还使用 lightgbm 4.6.0、scipy 1.15.3、scikit-learn 1.6.1、threadpoolctl 3.5.0，C 的模型使用种子 42。

~~~powershell
python "$b/validate.py" $d --c-table "$c/results/q3_cases.csv" --relative "$c/state_study/submission/solution.py" --low-ridge "$c/tune5/candidate/solution.py"
~~~

输出 q3_with_C.csv。逐行核对站日、点数和误差，匹配后保留 C 表原始精度。C 的扩展 774 站日不参与共同切分。原版 train.csv 的 SHA-256 为 31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a。
