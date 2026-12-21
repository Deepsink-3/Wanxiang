"""Run from the checks folder with the sibling submission directory populated."""
import sys, tempfile, shutil, subprocess, time, json, hashlib, pickle
from pathlib import Path
import pandas as pd
import numpy as np
from unittest.mock import patch

base=Path(__file__).resolve().parent
src=base.parent/'submission'
sys.path.insert(0,str(src))
import solution as sol
if not __debug__: raise RuntimeError('Run without -O')
data=pd.read_csv(src/'train.csv',parse_dates=['time'])
assert len(data)==105120
report={'python':sys.version.split()[0]}
def state(model):
    return hashlib.sha256(pickle.dumps(model[0])+''.join(b.model_to_string() for b in [model[1]]).encode()).hexdigest()

def command(*args):
    start=time.perf_counter()
    proc=subprocess.run([sys.executable,'-B','run.py',*args],cwd=tmp,check=True,capture_output=True,text=True)
    return proc.stdout.strip(),round(time.perf_counter()-start,2)

with tempfile.TemporaryDirectory() as temp:
    tmp=Path(temp)
    for name in ['solution.py','run.py','train.csv']: shutil.copyfile(src/name,tmp/name)
    log,report['public_seconds']=command()
    print(log,flush=True)
    assert '2.4727%' in log and '1.8778%' in log
    report['public']=log
    cases=[]
    for site,g in data.groupby('site'):
        for i in range(12):
            c=g.iloc[i*28*96:i*28*96+768].copy()
            c.time=pd.date_range(pd.Timestamp('2026-01-01')+pd.Timedelta(days=i*28),periods=768,freq='15min')
            cid=f'{site}{i:02d}'
            h,f=c.iloc[:672].copy(),c.iloc[672:,:5].copy()
            assert list(f)==['site','time','capacity_mw','nwp_ghi','nwp_temp']
            cases.append((cid,h,f))
    for j,name in [(1,'history'),(2,'forecast')]:
        pd.concat([c[j].assign(case_id=c[0]) for c in cases]).to_csv(tmp/(name+'.csv'),index=False)
    _,report['mock_seconds']=command('.','out.csv')
    result=pd.read_csv(tmp/'out.csv',parse_dates=['time'])
    assert list(result)==['case_id','time','prediction_mw'] and len(result)==3456
    assert result.case_id.nunique()==36 and not result.duplicated(['case_id','time']).any()
    # No network calls or extra CSV loading in model entry points.
    with patch('socket.socket.connect',side_effect=AssertionError('network')),patch('pandas.read_csv',side_effect=AssertionError('csv')):
        train=data.copy()
        model=sol.fit(train)
        pd.testing.assert_frame_equal(data,train)
        initial=state(model)
        for cid,h,f in reversed(cases):
            h0,f0=h.copy(),f.copy()
            p=sol.predict(model,h,f)
            assert p.shape==(96,) and np.isfinite(p).all() and (p>=0).all() and (p<=f.capacity_mw.to_numpy()).all()
            b=result[result.case_id==cid]
            np.testing.assert_array_equal(f.time.values,b.time.values)
            np.testing.assert_allclose(p,b.prediction_mw.to_numpy(),rtol=0,atol=1e-10)
            pd.testing.assert_frame_equal(h,h0)
            pd.testing.assert_frame_equal(f,f0)
        for ghi in [0,1,200,1100]:
            q=sol.predict(model,h,f.assign(nwp_ghi=ghi))
            assert np.isfinite(q).all() and q.shape==(96,) and (q>=0).all() and (q<=f.capacity_mw.to_numpy()).all()
            if ghi==0: assert (q==0).all()
        assert state(model)==initial
        np.testing.assert_array_equal(p,sol.predict(model,h,f))
        # Check each training day's feature matrix against a restricted 7+1 day call.
        for _,g in data.groupby('site'):
            batch=sol.inputs(g)
            for i in range(7,365):
                j=i*96
                live=sol.inputs(g.iloc[j:j+96,:5],g.iloc[j-672:j])
                chunk=tuple(v[j-672:j-576] for v in batch)
                for a,b in zip(chunk,live):np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
                np.testing.assert_allclose(sol.extra(chunk[0],chunk[2]),sol.extra(live[0],live[2]),atol=1e-10,rtol=0)
    report.update(mock_cases=36,mock_points=len(result),training_days_checked=1074,reverse_order=True,model_unchanged=True,edge_inputs=[0,1,200,1100],passed=True)
    print(report)
    (base/'verified.json').write_text(json.dumps(report,indent=2),encoding='utf8')

