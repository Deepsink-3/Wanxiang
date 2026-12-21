# 环境与复核

检查工具实测 Windows、Python 3.10.14、NumPy 1.26.4、pandas 2.3.3。以下在 coursework/ 执行。评测输出和学生包通过组内交接获得。第三题候选程序另装对应依赖。检查程序只加载可信代码。

~~~bash
python -m pip install numpy==1.26.4 pandas==2.3.3
python shared/export_q2.py local_data/pvod q2_comparison/results
python shared/check.py q2 q2_comparison/results
python shared/check.py q3 ../../Wanxiang_PV_Student ../../Wanxiang_PV_Student/solution.py
~~~

local_data/pvod 下放原版评测输出 q2/ 和 mean7/ 两个目录，每个含 validation_<模型名>.csv 及 test_comparison_forecasts.csv。已有两张交接表时可跳过导出。第三题学生包在仓库同级。原版 run.py 按字节校验，保留换行符。

前两题模型训练依赖由 A 的复现实验 PR 提供，第三题基线与候选模型环境由 C 在相应目录维护。每次实验记录依赖版本、随机种子、数据来源、提交号和运行命令。
