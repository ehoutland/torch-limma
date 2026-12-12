"""Benchmark torch-limma against R/limma on simulated data.

Usage: python benchmarks/run.py [--reps 3] [--genes 2000 10000 50000] [--samples 12 48 192]
       [--device cpu|cuda] [--threads 1 4] [--out benchmarks/results]
Writes results.csv (one row per implementation x dataset x rep) and agreement.csv.
"""

import argparse
import os
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from torch_limma import ebayes, lm_fit, top_table, voom

HERE = os.path.dirname(os.path.abspath(__file__))


def simulate(genes, samples, scenario, rng):
    group = np.repeat(np.arange(3), -(-samples // 3))[:samples]
    design = np.column_stack([np.ones(samples), group == 1, group == 2, rng.normal(size=samples)]).astype(float)
    if scenario == "voom":
        mu = np.exp(rng.normal(4, 2, size=(genes, 1))) * rng.uniform(0.5, 2, size=(1, samples))
        y = rng.negative_binomial(10, 10 / (10 + mu)).astype(float)
        y = y[y.sum(1) > 10]
        return y, design, None
    s2 = 0.05 * 4 / rng.chisquare(4, size=genes)
    beta = np.column_stack([rng.normal(8, 2, genes), np.zeros((genes, 3))])
    de = rng.random(genes) < 0.1
    beta[de, 1] = rng.normal(0, 1.5, de.sum())
    y = beta @ design.T + rng.normal(size=(genes, samples)) * np.sqrt(s2)[:, None]
    w = None
    if scenario == "na":
        y[rng.random(y.shape) < 0.05] = np.nan
    if scenario == "weights":
        w = rng.gamma(4, 0.25, size=y.shape)
    return y, design, w


def write(datadir, name, a):
    np.ascontiguousarray(a, dtype=np.float64).tofile(os.path.join(datadir, name))
    return name


def time_torch(y, design, w, scenario, device):
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    sync()
    t0 = time.perf_counter()
    if scenario == "voom":
        v = voom(y, design, device=device)
        sync()
        t1 = time.perf_counter()
        fit = lm_fit(v.E, design, weights=v.weights)
    else:
        t1 = t0
        fit = lm_fit(y, design, weights=w, device=device)
    sync()
    t2 = time.perf_counter()
    eb = ebayes(fit)
    sync()
    t3 = time.perf_counter()
    top_table(eb, 1, number=np.inf, sort_by="none")
    t4 = time.perf_counter()
    times = dict(voom=t1 - t0, lmfit=t2 - t1, ebayes=t3 - t2, toptable=t4 - t3, total=t4 - t0)
    return times, eb.t[:, 1].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--genes", type=int, nargs="+", default=[2000, 10000, 50000])
    ap.add_argument("--samples", type=int, nargs="+", default=[12, 48, 192])
    ap.add_argument("--scenarios", nargs="+", default=["complete", "na", "weights", "voom"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--skip-r", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(20261212)
    datadir = tempfile.mkdtemp(prefix="torchlimma_bench_")

    manifest, data = [], {}
    for scenario in args.scenarios:
        for G in args.genes:
            for n in args.samples:
                y, design, w = simulate(G, n, scenario, rng)
                did = f"{scenario}_{G}_{n}"
                manifest.append(dict(id=did, scenario=scenario, genes=y.shape[0], samples=n, ncoef=design.shape[1],
                                     y=write(datadir, f"y_{did}.bin", y), design=write(datadir, f"d_{did}.bin", design),
                                     weights="" if w is None else write(datadir, f"w_{did}.bin", w)))
                data[did] = (y, design, w)
    man = pd.DataFrame(manifest)
    man.to_csv(os.path.join(datadir, "manifest.csv"), index=False)

    rows, tvals = [], {}
    for th in args.threads:
        torch.set_num_threads(th)
        impl = f"torch-limma {args.device}" + ("" if args.device == "cuda" else f" ({th} thread{'s' * (th > 1)})")
        for did, (y, design, w) in data.items():
            scen = did.split("_")[0]
            time_torch(y, design, w, scen, args.device)  # warm-up
            for r in range(args.reps):
                times, t = time_torch(y, design, w, scen, args.device)
                rows.append(dict(impl=impl, id=did, rep=r + 1, **times))
            tvals[did] = t
        if args.device == "cuda":
            break

    if not args.skip_r:
        for th in args.threads:
            out = os.path.join(datadir, f"limma_{th}.csv")
            subprocess.run(["Rscript", os.path.join(HERE, "bench_limma.R"), datadir, str(args.reps), str(th), out],
                           check=True)
            df = pd.read_csv(out)
            df.insert(0, "impl", f"R limma ({th} thread{'s' * (th > 1)})")
            rows.extend(df.to_dict("records"))

    res = pd.DataFrame(rows).merge(man[["id", "scenario", "genes", "samples"]], on="id")
    res.to_csv(os.path.join(args.out, "results.csv"), index=False)

    if not args.skip_r:
        agree = []
        for did, t in tvals.items():
            tr = np.fromfile(os.path.join(datadir, f"t_limma_{did}.bin"))
            big = np.abs(tr) > 1e-3
            agree.append(dict(id=did, max_abs_diff_t=float(np.nanmax(np.abs(t - tr))),
                              max_rel_diff_t=float(np.nanmax(np.abs(t - tr)[big] / np.abs(tr[big])))))
        pd.DataFrame(agree).to_csv(os.path.join(args.out, "agreement.csv"), index=False)


if __name__ == "__main__":
    main()
