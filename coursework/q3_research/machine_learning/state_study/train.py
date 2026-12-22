import os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
cache=Path(sys.argv[2]) if len(sys.argv)>2 else root/'c6'
sys.path.insert(0,str(root/'tune5'))
import relative as base

def run(m):
    d=pd.read_csv(root/'official/train.csv',parse_dates=['time']).sort_values(['site','time'])
    cutoff=pd.Timestamp(2025,m,1)-pd.Timedelta(days=int(m==12))
    c=pd.read_csv(cache/f'points_{m}.csv',parse_dates=['time'])
    blocks=[]; forecasts=[]; offsets=[]; params={}
    for i,(site,g) in enumerate(d.groupby('site')):
        tr=g[g.time<cutoff]
        v=g[(g.time>=cutoff)&(g.time<pd.Timestamp(2025,m,1)+pd.offsets.MonthBegin())]
        a=tr.lmd_ghi.to_numpy()/1000
        p=(tr.power_mw/tr.capacity_mw).to_numpy()
        coef=np.linalg.lstsq(base.calibrated(a,tr.lmd_temp.to_numpy()),p,rcond=None)[0]
        params[site]=coef
        for frame,store in [(tr,blocks),(v,forecasts)]:
            x,_,t,_=base.inputs(frame)
            z=base.extra(x,t)
            ident=np.tile(np.eye(3)[i],(len(x),1))
            store.append(np.column_stack([z,ident,t,base.calibrated(x[:,0],t)@coef]))
        offsets.append(np.column_stack([a[672:],p[672:]]))
    tr=np.vstack(blocks); v=np.vstack(forecasts)
    keep=tr[:,0]>0
    tr=tr[keep]; a,p=np.vstack(offsets)[keep].T
    g=tr[:,0]; f=v[:,0]
    np.testing.assert_allclose(f,c.nwp/1000,atol=1e-10)
    slim=[0,1,2,6,7,10,13,15,19,22,25,31,32,33,34,36,38,39,42,46,47,48,51,53]
    full=list(range(58))
    ids=[58,59,60]
    for name,cols in [('site_id',full+ids),('slim',slim),('slim_site',slim+ids),('watts',full),('watts_site',full+ids),('watts_slim_site',slim+ids),('scale15',full),('scale70',full)]:
        watts=name.startswith('watts')
        eps={'scale15':.015,'scale70':.07}.get(name,.035)
        y=p-tr[:,-1] if watts else (a-g)/(g+eps)
        tree=LGBMRegressor(objective='mae',n_estimators=115,learning_rate=.055,num_leaves=12,
            min_child_samples=100,reg_lambda=2,colsample_bytree=.8,random_state=42,n_jobs=1,verbosity=-1)
        tree.fit(tr[:,cols],y,sample_weight=None if watts else g+eps)
        pred=tree.booster_.predict(v[:,cols],num_threads=1)
        if watts: pred+=v[:,-1]
        else:
            q=f+(f+eps)*pred
            pred=np.sum(base.calibrated(q,v[:,-2])*np.vstack(c.site.map(params)),axis=1)
        assert name not in c and np.isfinite(pred).all()
        c[name]=np.where(f>0,pred.clip(0,1),0)
    c.to_csv(f'test_{m}.csv',index=False)
    print(m,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,[12,11,10,9,8,7,6,5,4,3,2]))


