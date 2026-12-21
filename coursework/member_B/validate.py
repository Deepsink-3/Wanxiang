"""Run from member_B. Only import trusted, locally reviewed candidates."""
import argparse
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import solution_statistical as b

OUT = Path(__file__).resolve().parent/"results"
KEY = ["split","model","site","forecast_date"]


def load(path):
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(data, ridge, extra):
    rows = []
    for month in (4,6,8,10,12):
        official = month == 12
        split = "official" if official else "rolling"
        cutoff = pd.Timestamp("2025-11-30") if official else pd.Timestamp(2025,month,1)
        train = data[data.time < cutoff]
        models = {"Ridge": (ridge.predict, ridge.fit(train.copy())),
                  "B0": (b.predict,b.train_model(train,0)),
                  "B1": (b.predict,b.train_model(train,1)),
                  "B7": (b.predict,b.train_model(train,7)),
                  "Level7": (b.predict,b.fit(train))}
        for name, mod in extra.items():
            models[name] = mod.predict, mod.fit(train.copy())
        for site, sub in data.groupby("site"):
            for day in ((7,15,23,31) if official else (8,16,24)):
                date = pd.Timestamp(2025,month,day)
                h = sub[(sub.time >= date-pd.Timedelta(days=7)) & (sub.time < date)]
                y = sub[(sub.time >= date) & (sub.time < date+pd.Timedelta(days=1))]
                f = y.iloc[:,:5]
                if len(h)!=672 or len(f)!=96 or train.time.max() >= date:
                    raise ValueError("Bad split")
                preds = {"SeasonalNaive": h.power_mw.to_numpy()[-96:]}
                for name,(fn,model) in models.items():
                    preds[name] = np.asarray(fn(model,h.copy(),f.copy()))
                for name,p in preds.items():
                    if p.shape!=(96,) or not np.isfinite(p).all():
                        raise ValueError(name)
                    loss = np.abs(p-y.power_mw.to_numpy())/y.capacity_mw.to_numpy()*100
                    rows.append((split,name,site,str(date.date()),96,loss.mean()))
    return pd.DataFrame(rows, columns=KEY+["n_points","nmae_pct"])


def check(table):
    expect = {(s,site,f"2025-{m:02d}-{d:02d}") for site in "ABC"
              for s,months,days in [("rolling",(4,6,8,10),(8,16,24)),("official",(12,),(7,15,23,31))]
              for m in months for d in days}
    if (table.empty or table[KEY].isna().any().any() or table.duplicated(KEY).any()
            or not (table.n_points==96).all() or not np.isfinite(table.nmae_pct).all()):
        raise ValueError("Invalid case table")
    for model,g in table.groupby("model"):
        if set(zip(g.split,g.site,g.forecast_date)) != expect:
            raise ValueError("Missing or unexpected case: "+model)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("student", type=Path)
    p.add_argument("--c-table",type=Path)
    p.add_argument("--relative",type=Path)
    p.add_argument("--low-ridge",type=Path)
    args = p.parse_args()
    data = pd.read_csv(args.student/"train.csv",parse_dates=["time"])
    if list(data) != "site time capacity_mw nwp_ghi nwp_temp lmd_ghi lmd_temp power_mw".split():
        raise ValueError("Schema")
    for site,g in data.groupby("site"):
        if not pd.DatetimeIndex(g.time).equals(pd.date_range("2025-01-01",periods=365*96,freq="15min")):
            raise ValueError(site)
    extra = {k:load(v) for k,v in {"relative":args.relative,"low_ridge":args.low_ridge}.items() if v}
    result = evaluate(data,load(args.student/"solution.py"),extra)
    check(result)
    OUT.mkdir(exist_ok=True)
    own = result[~result.model.isin(extra)]
    own.to_csv(OUT/"q3_cases.csv",index=False)
    if args.c_table:
        c = pd.read_csv(args.c_table)
        check(c)
        if not {"SeasonalNaive","Ridge","relative","low_ridge"} <= set(c.model):
            raise ValueError("C model list")
        for name in ["SeasonalNaive","Ridge",*extra]:
            left,right = [t[t.model==name].sort_values(KEY).nmae_pct for t in (result,c)]
            delta = np.abs(left.to_numpy()-right.to_numpy()).max()
            print("Max difference vs C",name,delta)
            np.testing.assert_allclose(left,right,atol=1e-6,rtol=0)
        result = pd.concat([own,c[~c.model.isin(own.model)]],ignore_index=True)
    check(result)
    summary = result.groupby(["split","model","site"]).nmae_pct.mean().unstack()
    summary["nmae_pct"] = summary.mean(axis=1)
    print(summary.round(5))
    summary.to_csv(OUT/("q3_with_C.csv" if args.c_table else "q3_summary.csv"))


if __name__=="__main__":
    main()
