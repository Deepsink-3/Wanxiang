from solar_c5 import inputs,train_models,variants
import pandas as pd
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'results/c5_solar'
out.mkdir(exist_ok=True)
df=pd.read_csv(root/'official/train.csv',parse_dates=['time']).sort_values(['site','time'])
scores=[]
for m in (4,6,8,10):
    start=pd.Timestamp(2025,m,1)
    model=train_models(df[df.time<start])
    for site,g in df[df.time.dt.month==m].groupby('site'):
        batch=inputs(g)
        live=inputs(g.iloc[672:768,:5],g.iloc[:672])
        for a,b in zip(batch,live):np.testing.assert_allclose(a[:96],b,atol=1e-10)
        y=(g.power_mw/g.capacity_mw).to_numpy()[672:]
        z=variants(model,site,batch)
        for name,p in z.items():
            for j,e in enumerate(abs(y-p).reshape(-1,96).mean(1)*100,8):
                scores.append((site,m,j,'primary' if j in (8,16,24) else 'extra',name,e))
    print(m,flush=True)
s=pd.DataFrame(scores,columns=['site','month','day','split','model','nmae'])
s.to_csv(out/'daily.csv',index=False)
base=pd.read_csv(root/'results/c4/daily.csv')
for key in ['official','history']:
    b=base.assign(day=pd.to_datetime(base.date).dt.day,split=np.where(base.core,'primary','extra'),model=key,nmae=base[key])
    s=pd.concat([s,b[s.columns]])
tab=s.pivot_table(index='model',columns='split',values='nmae')
tab['all']=s.groupby('model').nmae.mean()
tab=tab.join(s.pivot_table(index='model',columns='site',values='nmae')).sort_values('all')
print(tab.round(4).to_string())
tab.to_csv(out/'scores.csv')
