import sys
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'validation'))
import rolling_validation as v
df=pd.read_csv(root/'official/train.csv',parse_dates=['time'])
v.check(df)
out=root/'results/c5_review'
out.mkdir(exist_ok=True)
rows=[]
for month in (5,7,9,11):
    fold=str(month)
    v.DATES[fold]=[pd.Timestamp(2025,month,i) for i in (8,16,24)]
    for name,file in [('ridge','official/solution.py'),('C4','machine_learning/features_c4.py'),('C5','machine_learning/solution.py')]:
        rows.append(v.evaluate(df,name,v.load_model(root/file),fold,42))
d=pd.concat(rows)
d.to_csv(out/'review_points.csv',index=False)
table=d.pivot_table(index='model',columns='fold',values='error_pct')
table['mean']=d.groupby('model').error_pct.mean()
print(table.round(4))
table.to_csv(out/'review.csv')
