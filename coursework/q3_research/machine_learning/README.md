# 第三题 · 成员 C
使用 Python 3.10.11，在本目录执行 python -m pip install -r requirements_c5.txt。
将学生包 train.csv 放到 official/ 和 tune5/candidate/，数据不随仓库发布。
进入 tune5/candidate 后执行 python run.py，使用原始评测脚本和当前推荐 solution.py。官方日期本地 nMAE 1.8340%，正式盲测成绩未知。
回到本目录运行 python validation/rolling_validation.py --model tune5/candidate/solution.py --split all --out tune5/check。
实验细节见 tune5/README.md。复现实验顺序为 machine_learning/analyze_c4.py、machine_learning/run_c5.py、machine_learning/run_solar.py、machine_learning/review_c5.py，随后按 tune5/README.md 复核。official/solution.py 为原始基线，machine_learning/solution.py 为第一轮 C5，tune5/solution.py 为实验模块。
