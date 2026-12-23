"""Reproduce the upstream quickstart without modifying the package."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1] / "packages" / "energy-expert"
DATA = PACKAGE / "dataset/PVOD/station00.csv"
OUT = ROOT.parent / "local_data/pvod/q2"  # shared exporter expects this folder


def run():
    digest = hashlib.sha256(DATA.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    cfg = json.loads((ROOT / "configs/route_b.json").read_text(encoding="utf-8-sig"))
    cmd = ["examples/pvod_models_pipeline.py", "dataset/PVOD/station00.csv",
           "--models", *cfg.pop("models")]
    for key, value in cfg.items():
        cmd.extend(["--" + key, str(value)])
    cmd.extend(["--plot", "--output", os.path.relpath(OUT, PACKAGE)])
    env = dict(os.environ, PYTHONPATH=str(PACKAGE), MPLBACKEND="Agg",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
    OUT.mkdir(exist_ok=True, parents=True)
    print("python", *cmd, flush=True)
    with (OUT / "execution.log").open("w", encoding="utf8") as log:
        subprocess.run([sys.executable, *cmd], cwd=PACKAGE, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    from audit import audit
    audit(ROOT, OUT, DATA, digest)


if __name__ == "__main__":
    run()
