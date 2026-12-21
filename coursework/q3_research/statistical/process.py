"""描述性分析。只看截至 11 月 29 日的记录，不把分组输入预测器。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent/"results"
out.mkdir(exist_ok=True)
data = pd.read_csv(Path(sys.argv[1])/"train.csv",parse_dates=["time"])
data = data[data.time < "2025-11-30"].copy()
data["ghi_error"] = data.lmd_ghi - data.nwp_ghi
data["temp_error"] = data.lmd_temp - data.nwp_temp
data["pct"] = data.power_mw / data.capacity_mw * 100
data["hour"] = data.time.dt.hour + data.time.dt.minute/60
data["month"] = data.time.dt.month
data.groupby(["site","month","hour"])[["pct","lmd_ghi"]].mean().to_csv(out/"profiles.csv")
data.groupby("site")[["power_mw","pct","ghi_error","temp_error"]].describe(
    percentiles=[.05,.5,.95]).stack(level=0, future_stack=True).to_csv(out/"distributions.csv")
fig, axes = plt.subplots(2,2,figsize=(10,6),layout="constrained")
stats, ac, transitions = [], [], []
for (site,d),color in zip(data.groupby("site"),["#086d67","#d8592d","#405ea2"]):
    daily = d.groupby(d.time.dt.normalize()).mean(numeric_only=True)
    day = d[d.lmd_ghi>20]
    e = daily.ghi_error
    p = d.power_mw
    stats.append([site,d.capacity_mw.iloc[0],len(d),p.mean(),p.autocorr(96),
                  day.power_mw.corr(day.lmd_ghi),day.power_mw.corr(day.lmd_temp),
                  e.autocorr(),daily.lmd_ghi.autocorr()])
    for k in range(1,15):
        x = np.column_stack([np.ones(len(e)-k)]+[e.shift(j).to_numpy()[k:] for j in range(1,k+1)])
        partial = np.linalg.lstsq(x,e.to_numpy()[k:],rcond=None)[0][-1]
        ac.append([site,k,e.autocorr(k),partial])
    # 三档描述性代理。固定分站三分位，避免给隐状态强加标签。
    state, cuts = pd.qcut(daily.lmd_ghi,3,labels=False,retbins=True)
    for i in range(3):
        nxt = state.shift(-1)[state==i].dropna()
        transitions.append([site,i,cuts[i],cuts[i+1],len(nxt),
                            *((nxt==j).mean() for j in range(3)),daily.pct[state==i].mean()])
    opts = dict(color=color,label=site)
    axes[0,0].plot(d.groupby("hour").pct.mean(),**opts)
    axes[0,1].plot(d.groupby("month").pct.mean(),marker="o",**opts)
    axes[1,0].plot(range(1,15),[p.autocorr(i*96) for i in range(1,15)],**opts)
    axes[1,1].plot(range(1,15),[e.autocorr(i) for i in range(1,15)],marker=".",**opts)
for ax,(x,y) in zip(axes.flat,[("Hour","Mean output (% capacity)"),("Month","Mean output (% capacity)"),
                               ("Lag (days)","Power ACF, same time"),("Lag (days)","Daily GHI error ACF")]):
    ax.set(xlabel=x,ylabel=y)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
axes[0,0].legend(frameon=False)
axes[1,1].axhline(0,color="gray",lw=.8)
fig.savefig(out/"process.png",dpi=160)
for name,rows,cols in [
        ("site",stats,"site capacity n mean_mw acf96 corr_ghi corr_temp error_acf1 ghi_acf1"),
        ("daily",ac,"site lag acf pacf_ols"),
        ("transitions",transitions,"site state from_ghi to_ghi n_next low mid high conditional_pct")]:
    table = pd.DataFrame(rows,columns=cols.split())
    table.to_csv(out/(name+".csv"),index=False)
    if name!="daily":
        print(table.round(4).to_string(index=False))
