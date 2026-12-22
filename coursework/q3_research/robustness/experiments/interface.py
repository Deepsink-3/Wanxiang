"""Offline case_id API smoke test in a disposable directory. No formal blind scores."""

import hashlib
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from generate import BASE, OUT, S, candidate, run


def digest(x):
    return hashlib.sha256(pickle.dumps(x, protocol=5)).hexdigest()


def execute():
    d = run.load(S / "train.csv")
    blocks = []
    for site, g in d.groupby("site"):
        for j in range(12):
            b = g.iloc[-9216 + 768 * j :][:768].copy()
            b.time += pd.Timedelta(days=365)
            blocks.append(b.assign(case_id=f"{site}{j:02}"))
    hist = pd.concat([b.iloc[:672] for b in blocks])
    fc = pd.concat([b.iloc[672:, [0, 1, 2, 3, 4, -1]] for b in blocks])
    OUT.mkdir(exist_ok=True)
    records = []
    for name, mod in {**BASE, "H3_R10": candidate}.items():
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for file in ["train.csv", "run.py"]:
                shutil.copy(S / file, p / file)
            shutil.copy(mod.__file__, p / "solution.py")
            hist.to_csv(p / "history.csv", index=False)
            fc.to_csv(p / "forecast.csv", index=False)
            if name == "H3_R10":
                subprocess.run(
                    [sys.executable, "run.py"], cwd=p, check=True, timeout=240
                )
            t = time.perf_counter()
            subprocess.run(
                [sys.executable, "run.py", ".", "output.csv"],
                cwd=p,
                check=True,
                timeout=240,
            )
            duration = time.perf_counter() - t
            output = run.load(p / "output.csv")
            keys = ["case_id", "time"]
            assert len(output) == 3456 and output[keys].equals(
                fc[keys].reset_index(drop=True)
            )
            v = output.prediction_mw.to_numpy()
            assert (
                np.isfinite(v).all()
                and (v >= -1e-8).all()
                and (v <= fc.capacity_mw.to_numpy() + 1e-8).all()
            )
            m = mod.fit(d.copy())
            before = digest(m)
            for b in reversed(blocks):
                pred = mod.predict(m, b.iloc[:672, :8].copy(), b.iloc[672:, :5].copy())
                np.testing.assert_allclose(
                    output[output.case_id == b.case_id.iloc[0]].prediction_mw,
                    pred,
                    atol=1e-8,
                    rtol=0,
                )
            unchanged = before == digest(m)
            assert unchanged
            records.append([name, len(v), duration, v.min(), v.max(), unchanged])
            print(records[-1], flush=True)
    pd.DataFrame(
        records,
        columns=["model", "points", "cli_seconds", "min_mw", "max_mw", "unchanged"],
    ).to_csv(OUT / "interface.csv", index=False)


if __name__ == "__main__":
    execute()
