"""C5. Day blocks, normalized irradiance correction and site calibration."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

def arr(v):
    return v.to_numpy().reshape(-1,96)

def inputs(df,h=None):
    g=arr(df.nwp_ghi)/1000
    t=arr(df.nwp_temp)
    z=df if h is None else h
    p=arr(z.power_mw/z.capacity_mw)
    a=arr(z.lmd_ghi)/1000
    def past(x):
        if h is not None: return x[None,:,:]
        return np.lib.stride_tricks.sliding_window_view(x,7,axis=0)[:-1].transpose(0,2,1)
    if h is None: g,t=g[7:],t[7:]
    ha,hp=past(a),past(p)
    length=(g>0).sum(1,keepdims=True)
    avg=lambda v:v.mean(1,keepdims=True)
    peak=g.max(1,keepdims=True)
    rough=np.abs(np.diff(g,n=2)).sum(1,keepdims=True)/(peak+.01)
    smooth=gaussian_filter1d(g,2,axis=1)
    envelope=smooth/(avg(g)*96/(length+1)+.01)
    scale=np.maximum(.06,.65*envelope+.35*g)
    cols=[g,g*(t-20)/10,g*g,g*avg(g),g*peak,g*rough]
    for k in (1,3,7):
        cols.extend([g*ha[:,-k:].mean(1),g*ha[:,-k:].mean((1,2))[:,None],g*hp[:,-k:].mean(1)])
    cols.extend([smooth,g-smooth,g-gaussian_filter1d(g,5,axis=1),envelope,rough,peak,
        avg(g)*96/(length+1),peak/(avg(g)+.01),np.abs(g-smooth).sum(1,keepdims=True)/(peak+.01),
        np.abs(np.diff(g)).sum(1,keepdims=True)/(peak+.01),avg(ha[:,-1])-avg(g),
        ha[:,-1]-g,ha.mean(1)-g,ha.std(1),ha.mean(2).std(1,keepdims=True),
        t-avg(t),avg(t)-arr(z.lmd_temp)[-7:].mean() if h is not None else avg(t)-past(arr(z.lmd_temp)).mean((1,2))[:,None]])
    # Estimate a daylight envelope from the available forecast only.
    u=np.arange(96)[None,:]
    center=((g>0)*u).sum(1,keepdims=True)/np.maximum(length,1)
    sun=np.maximum(0,np.cos(np.pi*(u-center)/np.maximum(length,1)))**1.25
    clear=sun*(.71+.015*(length-40))
    clearness=g/(clear+.04)
    dayratio=avg(g)/(avg(clear)+.01)
    climat=ha.mean(2)/(avg(clear)+.01)
    temp=arr(z.lmd_temp)
    recent=(temp[None] if h is not None else past(temp)).mean(2)
    cols.extend([clear,clearness,dayratio,clearness-dayratio,climat[:,-1:],
        climat[:,-1:]-dayratio,climat.mean(1,keepdims=True),avg(t)-recent[:,-1:],
        avg(t)-recent[:,-3:].mean(1,keepdims=True),np.ptp(t,axis=1,keepdims=True),
        np.std(np.diff(g,n=2),axis=1,keepdims=True),avg(abs(g-smooth)),
        np.std(clearness[:,36:60],axis=1,keepdims=True),avg(g-clear)])
    scale=np.maximum(.04,clear)
    def flat(q):return np.broadcast_to(q,g.shape).ravel()
    return np.column_stack([flat(c) for c in cols]),flat(scale),flat(t),flat(rough)

def calibrated(g,t):
    return np.column_stack((g,g*(t-20)/10,g*g))


def extra(x,t):
    g=x[:,0].reshape(-1,96)
    sm=gaussian_filter1d(g,1,axis=1)
    a=g.sum(1,keepdims=True)
    n=np.maximum(1,(g>0).sum(1,keepdims=True))
    level=a/n
    h=g/(level+.01)
    normalized=g/(sm+.02)
    daylight=np.maximum(x[:,32].reshape(-1,96),.04)
    ratio=g/daylight
    peak=ratio[:,34:62]
    z=[level,n,normalized,sm/daylight,ratio,peak.mean(1,keepdims=True),
       np.ptp(peak,axis=1,keepdims=True),np.mean(abs(np.diff(peak)),1,keepdims=True),
       np.std(np.diff(h,n=2),1,keepdims=True),np.mean(abs(normalized-1)*(g>0),1,keepdims=True),
       np.abs(np.diff(h)).max(1,keepdims=True),np.std(t.reshape(-1,96),1,keepdims=True)]
    return np.column_stack([x]+[np.broadcast_to(v,g.shape).ravel() for v in z])

def learn(train):
    params={}; blocks=[]; more=[]
    for site,d in train.groupby('site'):
        d=d.sort_values('time')
        a=d.lmd_ghi.to_numpy()/1000
        p=(d.power_mw/d.capacity_mw).to_numpy()
        g=d.nwp_ghi.to_numpy()/1000
        params[site]=(np.linalg.lstsq(calibrated(a,d.lmd_temp.to_numpy()),p,rcond=None)[0],
                      (g@p)/(g@g+1))
        x,s,t,_=inputs(d)
        mask=x[:,0]>0
        blocks.append(np.column_stack([x,s,a[672:]])[mask])
        more.append(extra(x,t)[mask])
    data=np.vstack(blocks)
    x=data[:,:-2]
    s,a=data[:,-2:].T
    z=np.vstack(more)
    trees=[]
    for i,(features,scale) in enumerate([(x,s),(z,x[:,0]+.035)]):
        tree=LGBMRegressor(objective='mae',n_estimators=[90,115][i],learning_rate=.055,num_leaves=12,
            min_child_samples=100,reg_lambda=2,colsample_bytree=.8,random_state=42,n_jobs=2,verbosity=-1)
        with threadpool_limits(limits=2):
            tree.fit(features,(a-x[:,0])/scale,sample_weight=scale)
        trees.append(tree.booster_)
    return params,trees

def experts(model,site,inp):
    params,trees=model
    coef,b=params[site]
    x,s,t,_=inp
    g=x[:,0]
    def conv(q):
        return np.where(g>0,np.clip(calibrated(q,t)@coef,0,1),0)
    old=conv(g+s*trees[0].predict(x,num_threads=2))
    relative=conv(g+(g+.035)*trees[1].predict(extra(x,t),num_threads=2))
    return old,relative,np.clip(g*b,0,1),conv(g),g

def fit(train):
    # Inner temporal split; no validation targets beyond train.
    cutoff=train.time.max().normalize()-np.timedelta64(20,'D')
    inner=learn(train[train.time<cutoff])
    weights={}
    for site,d in train.groupby('site'):
        d=d[d.time>=cutoff-np.timedelta64(7,'D')].sort_values('time')
        y=(d.power_mw/d.capacity_mw).to_numpy()[672:]
        o,r,b,p,g=experts(inner,site,inputs(d))
        grid=np.linspace(0,1,5)
        loss=[abs(w*r+(1-w)*o-y).mean()+.0015*(w-.5)**2 for w in grid]
        weights[site]=grid[np.argmin(loss)]
    return learn(train),weights

def variants(models,site,inp):
    model,weights=models
    o,r,b,p,g=experts(model,site,inp)
    w=weights[site]
    station=w*r+(1-w)*o
    low=np.clip(1-g/.25,0,1)
    fixed=(r+o)/2
    # Disagreement normalized by local power scale. Avoid large corrections near dawn.
    distrust=np.clip(abs(o-r)/(.03+.35*g),0,1)
    weak=fixed+low*(r-fixed)
    mix=station+low*(r-station)
    return dict(C5=o,Ridge=b,relative=r,fixed=fixed,site_mix=station,
        weak=weak,uncertain=fixed+.5*distrust*(p-fixed),
        combined=mix+.45*distrust*(p-mix),
        cautious=weak+.3*distrust*(p-weak),
        low_ridge=weak+.45*low*(b-weak))

SELECT='combined'
def predict(models,history,forecast):
    v=variants(models,forecast.site.iloc[0],inputs(forecast,history))
    return v[SELECT]*forecast.capacity_mw.to_numpy()
