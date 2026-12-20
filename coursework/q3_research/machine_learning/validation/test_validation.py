import unittest
import pandas as pd
import numpy as np
import rolling_validation as v


class TestRolling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(v.ROOT/'official/train.csv',parse_dates=['time'])

    def test_inputs(self):
        calls = []
        class Probe:
            def fit(self,train):
                calls.append(train.time.max())
            def predict(self,model,h,f):
                assert list(f)==v.PUBLIC and len(h)==672 and len(f)==96
                assert h.time.max()+pd.Timedelta(minutes=15)==f.time.min()
                assert h.site.nunique()==1 and h.site.iloc[0]==f.site.iloc[0]
                assert h.time.min()>calls[-1]
                return np.zeros(96)
        for fold in v.DATES:
            out = v.evaluate(self.data,'probe',Probe(),fold,42)
            self.assertEqual(len(out),96*(12 if fold=='december' else 9))
        self.assertEqual(len(calls),5)

    def test_output_contract(self):
        class Invalid:
            def fit(self,t): pass
            def predict(self,m,h,f): return self.bad
        for bad in (np.zeros((96,1)),np.full(96,np.nan)):
            model=Invalid()
            model.bad=bad
            with self.assertRaisesRegex(ValueError,'96 finite'):
                v.evaluate(self.data,'invalid',model,'fold1',42)

    def test_reference(self):
        for model,score in [(None,2.4727),(v.load_model(v.ROOT/'official/solution.py'),1.8383)]:
            out=v.evaluate(self.data,'reference',model,'december',42)
            self.assertAlmostEqual(out.groupby('site').error_pct.mean().mean(),score,places=4)


if __name__=='__main__':
    unittest.main()
