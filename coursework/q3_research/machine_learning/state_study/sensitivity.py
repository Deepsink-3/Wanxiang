from train import *
from types import ModuleType
def evaluate(m):
    df=pd.read_csv(root/'official/train.csv',parse_dates=['time'])
    cut=pd.Timestamp(2025,m,1)-pd.Timedelta(days=int(m==12))
    src=(root/'tune5/relative.py').read_text(encoding='utf-8-sig').replace('n_jobs=2','n_jobs=1')
    rows=[]
    for name,old,new in [('lower','.71+.015','.65+.012'),('higher','.71+.015','.77+.018'),('linear','**1.25','**1.0'),('steep','**1.25','**1.5'),('floor20','.04','.02'),('floor80','.04','.08')]:
        mod=ModuleType(name)
        assert old in src
        exec(compile(src.replace(old,new),'variant','exec'),mod.__dict__)
        params,tree=mod.fit(df[df.time<cut])
        for site,d in df[(df.time>=cut)&(df.time<pd.Timestamp(2025,m,1)+pd.offsets.MonthBegin())].groupby('site'):
            x,_,t,_=mod.inputs(d)
            g=x[:,0]
            q=g+(g+.035)*tree.predict(mod.extra(x,t),num_threads=1)
            p=np.where(g>0,np.clip(mod.calibrated(q,t)@params[site],0,1),0)
            e=abs(p-(d.power_mw/d.capacity_mw).to_numpy()[672:]).reshape(-1,96).mean(1)*100
            rows.extend((name,site,date,v) for date,v in zip(d.time.iloc[672::96],e))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        r=pd.DataFrame([row for block in pool.map(evaluate,range(2,13)) for row in block],columns=['model','site','date','error'])
    r.to_csv('sensitivity.csv',index=False)
    print(r.groupby('model').error.mean())
