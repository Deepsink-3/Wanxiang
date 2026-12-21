"""Run from c6/ next to tune5/. Use --root to select a different checkout."""
import sys, os, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
from types import ModuleType

def variant(source,name):
    # Keep the exact C5 trees, samples and blending. Modify only named terms.
    def edit(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source=source.replace(old,new)
    source=source.replace('n_jobs=2','n_jobs=1')
    drop=[]
    if name=='h0': drop=[*range(6,15),*range(25,30),31,*range(36,41)]
    if name in ['h1','h3','h5']:
        k=int(name[1])
        edit('ha,hp=past(a),past(p)',f'ha,hp=past(a)[:,-{k}:],past(p)[:,-{k}:]')
        edit('avg(t)-arr(z.lmd_temp)[-7:].mean() if h is not None else avg(t)-past(arr(z.lmd_temp)).mean((1,2))[:,None]',f'avg(t)-arr(z.lmd_temp)[-{k}:].mean() if h is not None else avg(t)-past(arr(z.lmd_temp))[:,-{k}:].mean((1,2))[:,None]')
        edit('    cols.extend([clear',f'    recent=recent[:,-{k}:]\n    cols.extend([clear')
    if name=='power': drop=[8,11,14]
    if name=='irr': drop=[6,7,9,10,12,13,*range(25,30),36,37,38]
    if name=='temp':
        drop=[1,30,31,39,40,41,57]
        edit('column_stack((g,g*(t-20)/10,g*g))','column_stack((g,g*g))')
    if name=='sun':
        drop=[*range(32,39),44,45,*range(49,54)]
        edit('scale=np.maximum(.04,clear)','scale=np.ones_like(clear)')
    if name=='shape': drop=[3,4,5,*range(15,25),42,43,46,47,48,54,55,56]
    if drop:
        # Mask after feature construction, preserving feature positions and training API.
        edit('    trees=[]',f'    for a0 in (x,z): a0[:,[i for i in {drop} if i<a0.shape[1]]]=0\n    trees=[]')
    mod=ModuleType(name)
    exec(compile(source,'candidate/solution.py','exec'),mod.__dict__)
    return mod

def fold(arg):
    root,m=arg
    source=(root/'tune5/candidate/solution.py').read_text(encoding='utf-8-sig')
    d=pd.read_csv(root/'official/train.csv',parse_dates=['time']).sort_values(['site','time'])
    start=pd.Timestamp(2025,m,1)-pd.Timedelta(days=int(m==12))
    train=d[d.time<start]
    val=d[(d.time>=start)&(d.time<pd.Timestamp(2025,m,1)+pd.offsets.MonthBegin())]
    rows={}
    for name in ['full','h0','h1','h3','h5','power','irr','temp','sun','shape']:
        mod=variant(source,name)
        with threadpool_limits(limits=1): model=mod.fit(train)
        for site,v in val.groupby('site'):
            o,r,b,p,g=mod.experts(model,site,mod.inputs(v))
            l=np.clip(1-g/.25,0,1)
            fixed=(o+r)/2
            weak=fixed+l*(r-fixed)
            pred=weak+.45*l*(b-weak)
            np.testing.assert_allclose(pred[:96],mod.predict(model,v.iloc[:672],v.iloc[672:768,:5])/v.capacity_mw.iloc[0],atol=1e-10)
            if name=='full':
                a=v.lmd_ghi.to_numpy().reshape(-1,96)
                raw=train[train.site==site].lmd_ghi.to_numpy().reshape(-1,96)
                threshold=np.median(abs(np.diff(raw.mean(1))))
                rows[site]=pd.DataFrame(dict(site=site,time=v.time.to_numpy()[672:],actual=(v.power_mw/v.capacity_mw).to_numpy()[672:],nwp=g*1000,obs=a[7:].ravel(),change=np.repeat(abs(np.diff(a.mean(1)))[6:],96),threshold=threshold,ridge=b,old=o,relative=r,fixed=fixed,no_ridge=weak,physical=p))
            rows[site][name]=pred
    out=pd.concat(rows.values())
    out.to_csv(f'points_{m}.csv',index=False)
    print(m,len(out),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(fold,[(args.root,m) for m in [12,11,10,9,8,7,6,5,4,3,2]]))

