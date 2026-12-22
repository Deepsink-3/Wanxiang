import pandas as pd,sys
from pathlib import Path
root=Path(sys.argv[1])
s=pd.concat([pd.read_csv(root/(k+'_daily.csv')) for k in ['dev','review']])
for title,d in [('all',s),('winter',s[s.month.isin([2,12])]),('dec_core',s[(s.month==12)&s.core])]:
    t=d.groupby('model').score.mean().to_frame()
    w=d.groupby(['model','site'])[['weak_sum','weak_n']].sum()
    t['weak']=(w.weak_sum/w.weak_n).groupby(level=0).mean()
    print(title,len(d)//10,t.round(5))
    if title=='all':
        print(d.pivot_table(index='month',columns='model',values='score')[['C5','low_ridge']].round(4))
        t.to_csv('all.csv')
