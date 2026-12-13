"""Time the functions step 4 changed, with whichever torch_limma is importable.

Run once per version, e.g. PYTHONPATH=<main checkout>/src python benchmarks/step4_before_after.py --label main
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "gls"))
from run_gls import sim_ar1, sim_block  # noqa: E402

import torch_limma  # noqa: E402
from torch_limma import ar1_reml, duplicate_correlation  # noqa: E402
from torch_limma.lowess import lowess, weighted_lowess  # noqa: E402


def timed(fn, reps):
    fn()
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return float(np.median(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "results_step4"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(0)
    rows = []
    n = 200000
    x = rng.normal(5, 2, n)
    y = np.sqrt(np.abs(rng.normal(1, 0.3, n)))
    w = rng.gamma(2, size=n)
    cases = [("lowess (voom trend), 200k points", lambda: lowess(x, y, f=0.5, iter=3)),
             ("weightedLowess (eBayes trend with NAs), 200k points",
              lambda: weighted_lowess(x, y, w, span=0.3, iterations=1))]
    for ns in (16, 48):
        yb, Xb, b = sim_block(50000, ns, True, rng)
        cases.append((f"duplicateCorrelation, 5% NA, 50k x {ns}",
                      lambda yb=yb, Xb=Xb, b=b: duplicate_correlation(yb, Xb, block=b)))
    ya, Xa = sim_ar1(50000, 40, rng)
    cases.append(("AR(1) REML, 50k x 40", lambda: ar1_reml(ya, Xa)))
    for name, fn in cases:
        reps = 1 if name.startswith("AR") else args.reps
        t = timed(fn, reps)
        rows.append(dict(case=name, version=args.label, seconds=t))
        print(name, f"{t:.3f}s", flush=True)
    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, f"step4_{args.label}.csv"), index=False)
    print(torch_limma.__file__)


if __name__ == "__main__":
    main()
