# 相对残差单模型候选
Python 3.10.11，Windows x64，CPU。将学生包的 train.csv 放到本目录，执行 python -m pip install -r requirements.txt 和 python run.py。外部评测使用 python run.py CASE_DIR predictions.csv。run.py 是教师原件，solution.py 为单一 LightGBM 集成与分站功率转换。每样本只使用同站 7 天观测及次日预报，输出 96 点 MW。种子 42，独立公开验证 1.8778%。本目录是备选，不替换 c7/submission。
