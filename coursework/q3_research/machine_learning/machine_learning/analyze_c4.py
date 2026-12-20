import sys
from pathlib import Path
import numpy as np
import pandas as pd
from features_c4 import training, matrix, solve, GROUPS, inference, PUBLIC
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
out=Path('work') if len(sys.argv)>1 else root/'results/c4'
out.mkdir(exist_ok=True)
data=pd.read_csv(root/'official/train.csv',parse_dates=['time']).sort_values(['site','time'])
profiles=[]; rows=[]; hourly=[]
for site,d in data.groupby('site'):
    g=d.lmd_ghi.to_numpy().reshape(-1,96)
    f=d.nwp_ghi.to_numpy().reshape(-1,96)
    t=d.lmd_temp.to_numpy().reshape(-1,96)
    p=(d.power_mw/d.capacity_mw).to_numpy().reshape(-1,96)
    mask=g>300
    profiles.append(dict(site=site,capacity=d.capacity_mw.iloc[0],power_fraction=p.mean(),
        ghi_mae=abs(f-g).mean(),bias=(f-g).mean(),temp_mae=abs(d.nwp_temp-d.lmd_temp).mean(),
        ghi_acf=pd.Series(g.mean(1)).autocorr(),bias_acf=pd.Series((f-g).mean(1)).autocorr(),
        abs_acf=pd.Series(abs(f-g).mean(1)).autocorr(),temp_slope=np.polyfit(t[mask],1000*p[mask]/g[mask],1)[0],
        zero_mismatch=np.count_nonzero(p[f==0]),ratio=1000*p.sum()/g.sum()))
    features,y=training(d)
    for m in (4,6,8,10):
        start=pd.Timestamp(2025,m,1).dayofyear-1
        end=start+pd.Timestamp(2025,m,1).days_in_month
        train=(start-7)*96
        sl=slice(start*96,(end-7)*96)
        def mae(x):return 100*abs(x-p[start+7:end]).mean(1)
        a=f[:start].ravel()/1000
        beta=(a@p[:start].ravel())/(a@a+1)
        part=slice(start+7,end)
        scores=dict(official=mae(beta*f[part]/1000),observed_diag=mae(beta*g[part]/1000))
        for group in GROUPS:
            x=matrix(features,group)
            scores[group]=mae(np.clip(x[sl]@solve(x[:train],y[:train]),0,1).reshape(-1,96))
            live=inference(d.iloc[start*96:(start+7)*96],d.iloc[(start+7)*96:(start+8)*96][PUBLIC])
            np.testing.assert_allclose(matrix(live,group),x[start*96:(start+1)*96])
        for hour in range(24):
            h=slice(hour*4,hour*4+4)
            for j in (start+7,start+15,start+23):
                hourly.append(dict(site=site,hour=hour,ghi_mae=abs(f[j,h]-g[j,h]).mean(),
                    nmae=100*abs(beta*f[j,h]/1000-p[j,h]).mean()))
        for j in range(start+7,end):
            i=j-start-7
            rows.append(dict(site=site,date=d.time.iloc[j*96].date(),month=m,core=i in (0,8,16),
                forecast=f[j].mean(),actual=g[j].mean(),ghi_mae=abs(f[j]-g[j]).mean(),
                **{k:v[i] for k,v in scores.items()}))
hours=pd.DataFrame(hourly).groupby(['site','hour']).mean()
hours.to_csv(out/'hourly.csv')
prof=pd.DataFrame(profiles)
df=pd.DataFrame(rows)
prof.to_csv(out/'profile.csv',index=False)
df.to_csv(out/'daily.csv',index=False)
print(prof.round(5).to_string(index=False))
for k,sub in [('primary',df[df.core]),('extra',df[~df.core])]:
    tab=sub.groupby('site')[['ghi_mae','official','observed_diag']+GROUPS].mean()
    tab.loc['mean']=tab.mean()
    print(k,tab.round(4).to_string())
    tab.to_csv(out/(k+'.csv'))
print(df[df.core & (df.site=='B')].sort_values('official',ascending=False).head(4).round(3).to_string(index=False))
