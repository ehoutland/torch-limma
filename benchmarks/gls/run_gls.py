"""Benchmark the GLS layer of torch-limma against R.

Tasks (each timed by stage, end to end):
  block   duplicateCorrelation + lmFit(block, correlation) + eBayes, vs limma.
          Subjects with 2 samples each; complete data and 5% missing.
  phyloBM, phyloOU
          phyloDE's pipeline (per-gene REML, consensus tree, GLS, eBayes(trend=TRUE))
          vs phyloDE::phylolmFit, on the mole-rat liver data (Gallopin et al. 2026),
          subsampled to fewer genes or resampled (with noise) to more.
  ar1     per-gene REML AR(1), vs a loop of nlme::gls(corAR1(), REML).

Usage: python benchmarks/gls/run_gls.py [--device cpu|cuda] [--threads 4] [--reps 3]
       [--tasks block phyloBM phyloOU ar1] [--skip-r] [--out benchmarks/gls/results]
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from torch_limma import (ar1_reml, duplicate_correlation, ebayes, lm_fit, phylo_reml,
                         phylode_consensus, split_replicates)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
from fixtures import load_fixture  # noqa: E402

# R-side sizes are capped where the R implementation takes many minutes
GRID = {
    "block": dict(genes=[2000, 10000, 50000], samples=[16, 48, 192], r_max_genes=50000),
    "phyloBM": dict(genes=[2000, 13722, 50000], samples=[25], r_max_genes=50000),
    "phyloOU": dict(genes=[2000, 13722, 50000], samples=[25], r_max_genes=13722),
    # nlme's default optimizer (nlminb) stops with "singular convergence" on a few of 5000
    # simulated genes (phi near 1), and opt="optim" fails on others; 1000 genes run cleanly
    "ar1": dict(genes=[1000, 5000, 50000], samples=[10, 40], r_max_genes=1000),
}


def write(datadir, name, a):
    np.ascontiguousarray(a, dtype=np.float64).tofile(os.path.join(datadir, name))
    return name


def sim_block(G, n, missing, rng):
    nsub = n // 2
    subject = np.repeat(np.arange(nsub), 2)
    trt = (subject >= nsub // 2).astype(float)
    cond = np.tile([0.0, 1.0], nsub)
    design = np.column_stack([np.ones(n), trt, cond, trt * cond])
    s2 = 0.1 * 4 / rng.chisquare(4, G)
    beta = np.column_stack([rng.normal(8, 2, G), np.zeros((G, 3))])
    de = rng.random(G) < 0.1
    beta[de, 2] = rng.normal(0, 1, de.sum())
    u = rng.normal(size=(G, nsub))[:, subject] * np.sqrt(s2 * 0.5)[:, None]
    y = beta @ design.T + u + rng.normal(size=(G, n)) * np.sqrt(s2 * 0.5)[:, None]
    if missing:
        y[rng.random(y.shape) < 0.05] = np.nan
    return y, design, subject


def sim_phylo(G, rng):
    data = load_fixture("phylo_liver_data")["inputs"]
    y = data["y"]
    if G <= y.shape[0]:
        y = y[np.sort(rng.choice(y.shape[0], G, replace=False))]
    else:
        idx = rng.choice(y.shape[0], G, replace=True)
        y = y[idx] + rng.normal(0, 0.05, (G, y.shape[1]))
    samples = [str(s) for s in data["samples"]]
    design = np.column_stack([np.ones(len(samples)),
                              [float(s.startswith(("Hgla", "Fdam"))) for s in samples]])
    return y, design, samples


def sim_ar1(G, n, rng):
    t = np.arange(n, dtype=float)
    design = np.column_stack([np.ones(n), t / n, (t / n) ** 2])
    phi = rng.uniform(0.1, 0.8, G)
    e = np.empty((G, n))
    e[:, 0] = rng.normal(size=G)
    for i in range(1, n):
        e[:, i] = phi * e[:, i - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=G)
    beta = np.column_stack([rng.normal(5, 1, G), rng.normal(0, 1, G), rng.normal(0, 1, G)])
    return beta @ design.T + 0.5 * e, design


def phylo_C():
    C = load_fixture("phylolm_liver_MR_BM")["inputs"]["C"]
    return np.asarray(C)


def time_torch(task, d, device):
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    sync()
    t = [time.perf_counter()]
    if task == "block":
        y, design, block = d["y"], d["design"], d["block"]
        dc = duplicate_correlation(y, design, block=list(block), device=device)
        sync(); t.append(time.perf_counter())
        fit = lm_fit(y, design, block=list(block), correlation=dc["consensus_correlation"], device=device)
        sync(); t.append(time.perf_counter())
        eb = ebayes(fit)
        sync(); t.append(time.perf_counter())
        stages = dict(correlation=t[1] - t[0], lmfit=t[2] - t[1], ebayes=t[3] - t[2])
        out = eb.t[:, 2]
    elif task in ("phyloBM", "phyloOU"):
        model = "BM" if task == "phyloBM" else "OUfixedRoot"
        y, design, C = d["y"], d["design"], d["C"]
        Cs, species = split_replicates(C)
        fits = phylo_reml(y, design, Cs, species, model, device=device)
        cons = phylode_consensus(fits, C, model)
        sync(); t.append(time.perf_counter())
        V = cons["V"]
        fit = lm_fit(y, design, sample_cov=V, device=device)
        L = torch.linalg.cholesky(V.to(fit.coefficients.device))
        amean = torch.linalg.solve_triangular(L, torch.as_tensor(y, device=L.device).T, upper=False).mean(0)
        fit = fit.replace(amean=amean)
        sync(); t.append(time.perf_counter())
        eb = ebayes(fit, trend=True)
        sync(); t.append(time.perf_counter())
        stages = dict(correlation=t[1] - t[0], lmfit=t[2] - t[1], ebayes=t[3] - t[2])
        out = eb.t[:, 1]
    else:
        r = ar1_reml(d["y"], d["design"], device=device)
        sync(); t.append(time.perf_counter())
        stages = dict(correlation=t[1] - t[0], lmfit=0.0, ebayes=0.0)
        out = r["phi"]
    stages["total"] = sum(stages.values())
    return stages, out.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--r-reps", type=int, default=1)
    ap.add_argument("--tasks", nargs="+", default=list(GRID))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-r", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(20261212)
    datadir = tempfile.mkdtemp(prefix="torchlimma_gls_")
    C = phylo_C()

    manifest, data = [], {}
    for task in args.tasks:
        g = GRID[task]
        for G in g["genes"]:
            for n in g["samples"]:
                for missing in ([False, True] if task == "block" else [False]):
                    did = f"{task}{'NA' if missing else ''}_{G}_{n}"
                    if task == "block":
                        y, design, block = sim_block(G, n, missing, rng)
                        d = dict(y=y, design=design, block=block)
                        extra = dict(block=write(datadir, f"b_{did}.bin", block))
                    elif task.startswith("phylo"):
                        y, design, samples = sim_phylo(G, rng)
                        d = dict(y=y, design=design, C=C)
                        with open(os.path.join(datadir, f"s_{did}.txt"), "w") as f:
                            f.write("\n".join(samples))
                        extra = dict(block=f"s_{did}.txt")
                    else:
                        y, design = sim_ar1(G, n, rng)
                        d = dict(y=y, design=design)
                        extra = dict(block="")
                    data[did] = (task, d)
                    manifest.append(dict(id=did, task=task + ("NA" if missing else ""), genes=G, samples=n,
                                         ncoef=design.shape[1], run_r=G <= g["r_max_genes"],
                                         y=write(datadir, f"y_{did}.bin", y),
                                         design=write(datadir, f"d_{did}.bin", design), **extra))
    man = pd.DataFrame(manifest)
    man.to_csv(os.path.join(datadir, "manifest.csv"), index=False)

    impl = f"torch-limma {args.device}" + ("" if args.device == "cuda" else f" ({args.threads} threads)")
    rows, outs = [], {}
    for did, (task, d) in data.items():
        time_torch(task, d, args.device)  # warm-up
        for r in range(args.reps):
            stages, out = time_torch(task, d, args.device)
            rows.append(dict(impl=impl, id=did, rep=r + 1, **stages))
        outs[did] = out
        if args.device == "cuda":
            # hand cached blocks back to the driver: cuSOLVER/cuBLAS allocate their workspaces
            # with cudaMalloc, outside PyTorch's cache, and fail at handle creation without room
            torch.cuda.empty_cache()
        np.asarray(out, dtype=float).tofile(os.path.join(datadir, f"out_torch_{did}.bin"))
        print(did, f"{rows[-1]['total']:.2f}s", flush=True)

    res = pd.DataFrame(rows).merge(man[["id", "task", "genes", "samples"]], on="id")
    os.makedirs(args.out, exist_ok=True)
    res.to_csv(os.path.join(args.out, "results.csv"), index=False)  # torch results survive an R failure

    if not args.skip_r:
        rout = os.path.join(datadir, "r.csv")
        subprocess.run(["Rscript", os.path.join(HERE, "bench_gls.R"), datadir, str(args.r_reps),
                        str(args.threads), rout], check=True)
        rdf = pd.read_csv(rout)
        rows.extend(rdf.to_dict("records"))
        agree = []
        for did, out in outs.items():
            f = os.path.join(datadir, f"out_{did}.bin")
            if os.path.exists(f):
                ref = np.fromfile(f)
                big = np.abs(ref) > 1e-3
                agree.append(dict(id=did, max_abs_diff=float(np.nanmax(np.abs(out - ref))),
                                  median_abs_diff=float(np.nanmedian(np.abs(out - ref))),
                                  max_rel_diff=float(np.nanmax(np.abs(out - ref)[big] / np.abs(ref[big])))))
        pd.DataFrame(agree).to_csv(os.path.join(args.out, "agreement.csv"), index=False)

    res = pd.DataFrame(rows).merge(man[["id", "task", "genes", "samples"]], on="id")
    res.to_csv(os.path.join(args.out, "results.csv"), index=False)


if __name__ == "__main__":
    main()
