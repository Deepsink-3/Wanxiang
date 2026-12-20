"""Day-ahead PV validation. Each fold fits once, with independent 8-day cases."""
import argparse
import importlib.util
from pathlib import Path
import sys
import random
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ['site','time','capacity_mw','nwp_ghi','nwp_temp']
ALL = PUBLIC + ['lmd_ghi','lmd_temp','power_mw']
DATES = {f'fold{i}': [pd.Timestamp(2025,m,d) for d in (8,16,24)]
         for i,m in enumerate((4,6,8,10),1)}
DATES['december'] = [pd.Timestamp(2025,12,d) for d in (7,15,23,31)]


def check(data):
    if set(data.site.unique()) != set('ABC') or data.isna().any().any():
        raise ValueError('Expected A/B/C and no missing values')
    if not np.isfinite(data[ALL[2:]].to_numpy()).all():
        raise ValueError('Invalid numeric values')
    grid = pd.date_range('2025-01-01',periods=365*96,freq='15min')
    for site, group in data.groupby('site'):
        if not grid.equals(pd.DatetimeIndex(group.time)):
            raise ValueError(f'{site}: incomplete or duplicate time grid')
        if group.capacity_mw.nunique()!=1 or group.capacity_mw.min()<=0:
            raise ValueError(f'{site}: invalid capacity')


def evaluate(data, name, module, fold, seed):
    random.seed(seed)
    np.random.seed(seed)
    days = DATES[fold]
    stop = days[0] - pd.Timedelta(days=7)
    train = data.loc[data.time < stop].copy()
    model = module.fit(train) if module else None
    rows = []
    for site,g in data.groupby('site'):
        for day in days:
            start = day - pd.Timedelta(days=7)
            history = g.loc[(g.time>=start)&(g.time<day)].copy()
            target = g.loc[(g.time>=day)&(g.time<day+pd.Timedelta(days=1))]
            if start<stop or len(history)!=672 or len(target)!=96:
                raise ValueError('Invalid split')
            forecast = target[PUBLIC].copy()
            pred = (module.predict(model,history,forecast) if module else
                    history.power_mw.to_numpy()[-96:])
            pred = np.asarray(pred,dtype=float)
            if pred.shape!=(96,) or not np.isfinite(pred).all():
                raise ValueError(f'{name} {site} {day}: expected 96 finite values')
            out = target[['site','time','capacity_mw','power_mw']].copy()
            out['model'],out['fold'],out['train_end'] = name,fold,(stop-pd.Timedelta(days=1)).date()
            out['date'] = day.date()
            out['prediction_mw'] = pred.copy()
            out['error_pct'] = 100*(out.power_mw-pred).abs()/out.capacity_mw
            rows.append(out)
    return pd.concat(rows,ignore_index=True)


def load_model(path):
    path = path.resolve()
    sys.path.insert(0,str(path.parent))
    spec = importlib.util.spec_from_file_location('candidate',path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['candidate'] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'official/train.csv')
    parser.add_argument('--model',type=Path,help='Optional additional fit/predict module')
    parser.add_argument('--split',choices=['rolling','december','all'],default='rolling')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.data,parse_dates=['time'])[ALL].sort_values(['site','time']).reset_index(drop=True)
    check(data)
    models = {'SeasonalNaive':None,'Ridge':ROOT/'official/solution.py'}
    if args.model:
        models['candidate_'+args.model.stem] = args.model
    folds = [f for f in DATES if args.split=='all' or (f=='december')==(args.split=='december')]
    frames = []
    for name,path in models.items():
        for fold in folds:
            module = load_model(path) if path else None
            frames.append(evaluate(data,name,module,fold,args.seed))
    results = pd.concat(frames,ignore_index=True)
    daily = results.groupby(['model','fold','site','date']).error_pct.mean().rename('nmae_pct')
    scores = daily.groupby(level=['model','fold','site']).mean().unstack()
    rolling = scores.loc[scores.index.get_level_values('fold')!='december']
    if not rolling.empty:
        avg = rolling.groupby(level='model').mean()
        avg['fold'] = 'rolling_mean'
        scores = pd.concat([scores,avg.set_index('fold',append=True)])
    scores['mean_pct'] = scores.mean(axis=1)
    dest = args.out or ROOT/'results'/((args.model.stem if args.model else 'baseline')+'_'+args.split)
    dest.mkdir(parents=True,exist_ok=True)
    results.to_csv(dest/'predictions.csv',index=False)
    daily.to_csv(dest/'daily.csv')
    scores.to_csv(dest/'scores.csv')
    print(scores.to_string(float_format=lambda x:f'{x:.4f}'))
    print(dest)


if __name__=='__main__':
    main()
