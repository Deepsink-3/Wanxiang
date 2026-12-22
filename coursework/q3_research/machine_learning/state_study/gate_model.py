"""Research comparator only. Uses c6/experiment.py and C7 frozen code."""
import sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'c6'))
sys.path.insert(0,str(root/'tune5'))
import runpy
variant=runpy.run_path(str(root/'c6/experiment.py'))['variant']
import relative
from gate import transitions,gate
nohistory=variant((root/'tune5/candidate/solution.py').read_text(encoding='utf-8-sig'),'h0')
def fit(train):
    data=train.sort_values(['site','time'])
    stats={s:transitions(g.lmd_ghi.to_numpy().reshape(-1,96),g.nwp_ghi.to_numpy().reshape(-1,96)) for s,g in data.groupby('site')}
    return stats,relative.fit(data),nohistory.fit(data)
def predict(models,history,forecast):
    stats,r,h=models
    w=gate(stats[forecast.site.iloc[0]],history.lmd_ghi.to_numpy()[-192:].reshape(2,96),forecast.nwp_ghi.to_numpy().reshape(1,96))[0][0]
    return (1-w)*relative.predict(r,history,forecast)+w*nohistory.predict(h,history,forecast)

