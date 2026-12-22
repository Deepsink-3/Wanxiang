"""Vectorized day features. GHI in kW/m². History ordered oldest first."""
import numpy as np
import pandas as pd

PUBLIC = ['site','time','capacity_mw','nwp_ghi','nwp_temp']
GROUPS = ['solar','thermal','shape','history','bias']

def build(g,t,h,observed,prior,days=7):
    # g,t: (n,96), h/observed/prior: (n,7,96)
    peak = g.max(1,keepdims=True)
    level = g.mean(1,keepdims=True)
    rough = np.abs(np.diff(g,n=2)).sum(1,keepdims=True)/(peak+.01)
    features = dict(ghi=g, temperature=g*(t-20)/10, squared=g*g,
                    daily=g*level, maximum=g*peak, variation=g*rough)
    for k in sorted(set([1,min(3,days),days])):
        past = observed[:,-k:]
        features[f'obs{k}'] = g*past.mean(1)
        features[f'level{k}'] = g*past.mean((1,2))[:,None]
        features[f'power{k}'] = g*h[:,-k:].mean(1)
        features[f'bias{k}'] = g*(past-prior[:,-k:]).mean(1)
    return features

def matrix(features,group):
    n=GROUPS.index(group)
    names=['ghi']
    if n>=1: names+=['temperature','squared']
    if n>=2: names+=['daily','maximum','variation']
    if n>=3: names+=[k for k in features if k.startswith(('obs','level','power'))]
    if n>=4: names+=[k for k in features if k.startswith('bias')]
    return np.column_stack([features[k].ravel() for k in names])

def training(df,days=7):
    df=df.sort_values('time')
    if df.site.nunique()!=1 or not df.time.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all():
        raise ValueError('Expected one continuous site')
    def values(x): return x.to_numpy().reshape(-1,96)
    def lag(x): return np.lib.stride_tricks.sliding_window_view(x,7,axis=0)[:-1].transpose(0,2,1)
    g=values(df.nwp_ghi)/1000
    p=values(df.power_mw/df.capacity_mw)
    return build(g[7:],values(df.nwp_temp)[7:],lag(p),lag(values(df.lmd_ghi)/1000),lag(g),days),p[7:].ravel()

def inference(history,forecast,days=7):
    f=forecast[PUBLIC]
    def past(v): return v.to_numpy().reshape(1,7,96)
    return build(f.nwp_ghi.to_numpy()[None,:]/1000,f.nwp_temp.to_numpy()[None,:],
                 past(history.power_mw/history.capacity_mw),past(history.lmd_ghi)/1000,
                 past(history.nwp_ghi)/1000,days)

def solve(x,y):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)

def fit(train):
    models={}
    for site,d in train.groupby('site'):
        features,y=training(d)
        models[site]=solve(matrix(features,SELECTED),y)
    return models

def predict(models,history,forecast):
    x=matrix(inference(history,forecast),SELECTED)
    return np.clip(x@models[forecast.site.iloc[0]],0,1)*forecast.capacity_mw.to_numpy()

SELECTED='history'
