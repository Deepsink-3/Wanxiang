from pathlib import Path
import pandas as pd
import numpy as np
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
root=parser.parse_args().root
x=pd.concat([pd.read_csv(f'points_{m}.csv',parse_dates=['time']) for m in range(2,13)],ignore_index=True)
assert len(x)==774*96 and not x.duplicated(['time','site']).any() and not x.isna().any().any()
models=list(x.columns[7:])
x['date']=x.time.dt.normalize()
x['jump']=x.change>x.threshold
x['light']=(x.nwp>0)&(x.nwp<=200)
x['winter']=x.time.dt.month.isin([2,12])
e=x[models].sub(x.actual,axis=0).abs()*100
day=e.groupby([x.date,x.site]).mean()
day['jump']=x.groupby(['date','site']).jump.first()
day['ghi_mae']=(x.nwp-x.obs).abs().groupby([x.date,x.site]).mean()
for key in ['dev','review']:
    ref=pd.read_csv(root/f'tune5/{key}_daily.csv')
    ref=ref[ref.model=='low_ridge'].copy()
    ref['date']=pd.to_datetime(dict(year=2025,month=ref.month,day=ref.day))
    np.testing.assert_allclose(day.full.loc[ref.set_index(['date','site']).index],ref.score,atol=1e-8)
day.to_csv('daily.csv')
tab=day[models].mean().to_frame('all')
for k,mask in {'stable':~x.jump,'jump':x.jump,'weak':x.light,'winter':x.winter,'winter_weak':x.light&x.winter,'official':(x.time.dt.month==12)&x.time.dt.day.isin([7,15,23,31])}.items():
    tab[k]=e[mask].groupby(x.site).mean().mean()
for site in 'ABC':
    tab[site]=day.xs(site,level='site')[models].mean()
rng=np.random.default_rng(42)
d=day[models].groupby(level=0).mean()
delta=d.sub(d.full,axis=0)
tab['delta']=delta.mean()
# Circular moving blocks within months, weighted by number of dates.
for length in [7,14]:
    w=[]
    for _,a in d.groupby(d.index.month):
        n=len(a)
        picks=(rng.integers(n,size=(5000,(n+length-1)//length,1))+np.arange(length))%n
        w.append(np.array([np.bincount(row,minlength=n) for row in picks.reshape(5000,-1)[:,:n]]))
    weights=np.hstack(w)
    lo,hi=np.quantile(weights@delta.values/len(d),[.025,.975],axis=0)
    tab['lo'+str(length)]=lo
    tab['hi'+str(length)]=hi
tab.to_csv('summary.csv')
print(tab.drop(columns=['winter_weak','A','B','C','lo14','hi14']).round(4).to_string())
print(day.groupby(['site','jump']).size())
day['gain']=day.ridge-day.full
print(day.nlargest(2,'full')[['ridge','full','ghi_mae','gain']])
print(day.nsmallest(2,'gain')[['ridge','full','ghi_mae','gain']])
print(day.gain.gt(0).sum())
fail=day.nlargest(1,'full').index[0]
best=day.nlargest(1,'gain').index[0]
for name,(date,site) in zip(['failure','success','regression'],[fail,best,day.nsmallest(1,'gain').index[0]]):
    block=x[(x.site==site)&(x.date==date)]
    block[['time','site','nwp','obs','actual','full','ridge','h0']].to_csv(name+'.csv',index=False)
    print(name,site,date,block[['nwp','obs','actual','full','ridge','h0']].mean().round(4).values)
# Paired contrasts within weather strata and weak-light points.
def contrast(left,right,mask):
    t=pd.DataFrame({'diff':(e[left]-e[right])*mask,'n':mask.astype(float)})
    grouped=t.groupby([x.date,x.site]).sum()
    num=grouped['diff'].unstack().values
    count=grouped['n'].unstack().values
    return np.r_[np.mean(num.sum(0)/count.sum(0)),np.mean((weights@num)/(weights@count),axis=1)]
def interval(z):
    return [z[0],*np.quantile(z[1:],[.025,.975])]
small=contrast('h0','full',~x.jump)
large=contrast('h0','full',x.jump)
pairs={'history_stable':small,'history_change':large,'interaction':small-large,
       'fixed_minus_full_weak':contrast('fixed','full',x.light),
       'fixed_minus_full_winterweak':contrast('fixed','full',x.light&x.winter),
       'no_ridge_minus_full_weak':contrast('no_ridge','full',x.light),
       'old_minus_full_winter':contrast('old','full',x.winter)}
q=pd.DataFrame({k:interval(v) for k,v in pairs.items()},index=['delta','lo14','hi14']).T
q.to_csv('contrasts.csv')
print(q.round(5))

