import sys
import pandas as pd,numpy as np
from pathlib import Path
from gate import gate,transitions,index
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
data=pd.read_csv(root/'official/train.csv',parse_dates=['time'])
rows=[]; probs=[]; matrices=[]
for m in range(2,13):
    c=pd.read_csv(f'test_{m}.csv',parse_dates=['time'])
    stop=c.time.min()-pd.Timedelta(days=7)
    for site,d in c.groupby('site'):
        d=d.copy()
        site_data=data[data.site==site]
        tr=site_data[site_data.time<stop]
        past=site_data[(site_data.time>=stop+pd.Timedelta(days=5))&(site_data.time<d.time.max().normalize())]
        def a(g):return g.to_numpy().reshape(-1,96)
        for k in [3,4]:
            model=transitions(a(tr.lmd_ghi),a(tr.nwp_ghi),k)
            w,first,second,i=gate(model,a(past.lmd_ghi),a(d.nwp))
            for j,r in enumerate(model[2]):matrices.append([m,site,k,j,*r])
            truth=np.searchsorted(model[0],index(a(d.obs)))
            y=np.eye(k)[truth]
            for j,day in enumerate(d.time.iloc[::96]):
                probs.append([day,site,k,w[j],int(i[j]!=truth[j]),np.sum((y[j]-first[j])**2),np.sum((y[j]-second[j])**2),np.sum((y[j]-model[2][i[j]])**2),np.sum((y[j]-1/k)**2)])
            for key in ['relative','h1','full']:
                d[key+str(k)]=d[key]+np.repeat(w,96)*(d.h0-d[key])
        d['equal']=(d.h0+d.relative)/2
        light=np.clip(1-d.nwp/250,0,1)
        weak=d.fixed+light*(d.relative-d.fixed)
        for upper,coeff in [(150,.45),(350,.45),(250,.25),(250,.65)]:
            l=np.clip(1-d.nwp/upper,0,1)
            b=d.fixed+l*(d.relative-d.fixed)
            d[f'low{upper}_{coeff}']=b+coeff*l*(d.ridge-b)
        names=d.columns[7:]
        assert np.isfinite(d[names].values).all() and set(c.site)==set('ABC')
        loss=d[names].sub(d.actual,axis=0).abs()*100
        t=loss.groupby(d.time.dt.normalize()).mean()
        t['site']=site
        t['jump']=d.change.iloc[::96].values>d.threshold.iloc[::96].values
        rows.append(t.reset_index())
s=pd.concat(rows).sort_values(['time','site'])
s.to_csv('scores_daily.csv',index=False)
t=s.groupby('time')[list(names)].mean()
rng=np.random.default_rng(42)
ws=[]
for _,a in t.groupby(t.index.month):
    n=len(a)
    ids=(rng.integers(n,size=(5000,(n+6)//7,1))+np.arange(7))%n
    ws.append(np.array([np.bincount(i,minlength=n) for i in ids.reshape(5000,-1)[:,:n]]))
w=np.hstack(ws)/len(t)
def interval(v):return np.quantile(w@v,[.025,.975],axis=0)
tab=t.mean().to_frame('mean')
for b in ['relative','full']:
    tab['low_'+b],tab['high_'+b]=interval(t.sub(t[b],axis=0))
for k,group in s.groupby('site'):tab[k]=group[names].mean()
for k,group in s.groupby('jump'):tab['jump' if k else 'stable']=group.groupby('site')[list(names)].mean().mean()
tab['without_dec']=t[t.index.month!=12].mean()
tab['official']=t[(t.index.month==12)&t.index.day.isin([7,15,23,31])].mean()
tab.sort_values('mean',inplace=True)
tab.to_csv('comparison.csv')
print(tab['mean'].round(5))
p=pd.DataFrame(probs,columns=['date','site','k','p','changed','first','second','prior','uniform'])
p.to_csv('states.csv',index=False)
pd.DataFrame(matrices,columns=['month','site','k','from','P0','P1','P2','P3']).to_csv('transition.csv',index=False)
print(p.groupby('k').mean(numeric_only=True))
for k,g in p.groupby('k'):
    diff=g.groupby('date')[['second','first']].mean()
    print(k,interval(diff.second-diff['first']),g.groupby(pd.cut(g.p,[0,.25,.5,.75,1]),observed=True).changed.agg(['size','mean']))

