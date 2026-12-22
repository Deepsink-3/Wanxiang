import pandas as pd
import numpy as np
import sys
from pathlib import Path
from solution import fit,inputs,variants
root=Path(__file__).resolve().parent
data=pd.read_csv(root.parent/'official/train.csv',parse_dates=['time']).sort_values(['site','time'])
dev=sys.argv[1]=='dev'
rows=[]
for m in ([4,6,8,10] if dev else [2,3,5,7,9,11,12]):
    start=pd.Timestamp(2025,m,1)-pd.Timedelta(days=int(m==12))
    model=fit(data[data.time<start])
    print(m,model[1],flush=True)
    for site,d in data[(data.time>=start)&(data.time<pd.Timestamp(2025,m,1)+pd.offsets.MonthBegin())].groupby('site'):
        d=d.reset_index(drop=True)
        y=(d.power_mw/d.capacity_mw).to_numpy()[672:]
        g=d.nwp_ghi.to_numpy()[672:]
        v=variants(model,site,inputs(d))
        for i in range(len(y)//96):
            sl=slice(96*i,96*(i+1))
            h=d.iloc[96*i:96*i+672]
            f=d.iloc[96*i+672:96*i+768,:5]
            live=variants(model,site,inputs(f,h))
            day=f.time.iloc[0].day
            weak=(g[sl]>0)&(g[sl]<=200)
            for k,q in v.items():
                np.testing.assert_allclose(q[sl],live[k],atol=1e-9)
                err=abs(q[sl]-y[sl])*100
                rows.append((site,m,day,day in ([7,15,23,31] if m==12 else [8,16,24]),k,err.mean(),err[weak].sum(),weak.sum(),model[1][site]))
s=pd.DataFrame(rows,columns=['site','month','day','core','model','score','weak_sum','weak_n','relative_weight'])
s.to_csv(root/(sys.argv[1]+'_daily.csv'),index=False)
def report(d):
    by=d.groupby('model')
    weak=d.groupby(['model','site'])[['weak_sum','weak_n']].sum()
    tab=by.score.mean().to_frame()
    tab['weak']=(weak.weak_sum/weak.weak_n).groupby(level=0).mean()
    tab['core']=d[d.core].groupby('model').score.mean()
    return tab.join(d.pivot_table(index='model',columns='site',values='score')).sort_values('score')
for title,months in ([('dev',[4,6,8,10])] if dev else [('review',[5,7,9,11]),('winter',[2,12]),('feb',[2]),('dec',[12]),('march',[3])]):
    t=report(s[s.month.isin(months)])
    print(title,t.round(4).to_string())
    t.to_csv(root/(title+'.csv'))
