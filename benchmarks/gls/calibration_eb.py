"""Null calibration and power of per-gene EB covariances vs phyloDE's consensus, on the mole-rat tree.

True per-gene (alpha, lambda) are drawn from the EB prior fitted to the real liver data, so the
heterogeneity is realistic. Usage: python benchmarks/gls/calibration_eb.py [--genes 5000] [--device cpu]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
from fixtures import load_fixture  # noqa: E402

from torch_limma import ebayes, lm_fit, phylo_eb, phylo_eb_pvalues, phylo_eb_shrink, phylo_reml, phylode_consensus, split_replicates  # noqa: E402


def pvals(y, X, V):
    return ebayes(lm_fit(y, X, sample_cov=V)).p_value[:, 1].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", type=int, default=5000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="OUfixedRoot")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "calibration_eb.csv"))
    args = ap.parse_args()
    inp = load_fixture(f"phylolm_liver_MR_{args.model}")["inputs"]
    y_real = load_fixture("phylo_liver_data")["inputs"]["y"]
    X, C = np.asarray(inp["design"]), np.asarray(inp["C"])
    fit_real = phylo_eb(y_real, X, C, args.model, device=args.device)
    prior = fit_real["prior"].cpu().numpy()
    Vk = fit_real["grid"]["V"].numpy()
    s2 = ebayes(lm_fit(y_real, X, sample_cov=fit_real["V"])).sigma.cpu().numpy() ** 2
    Cs, species = split_replicates(C)
    rng = np.random.default_rng(1)
    G, n = args.genes, X.shape[0]
    rows = []
    for rep in range(args.reps):
        k = rng.choice(len(prior), G, p=prior / prior.sum())
        Lk = np.linalg.cholesky(Vk)
        z = rng.standard_normal((G, n))
        sig = np.sqrt(rng.choice(s2, G))
        e = sig[:, None] * np.einsum("gij,gj->gi", Lk[k], z)
        de = rng.random(G) < 0.1
        beta = np.where(de, rng.choice([-1, 1], G) * sig * 2.0, 0.0)
        for scen, y in [("null", e), ("10% DE", e + beta[:, None] * X[:, 1])]:
            fits = phylo_reml(y, X, Cs, species, args.model, device=args.device)
            Vc = phylode_consensus(fits, C, args.model)["V"]
            eb = phylo_eb(y, X, C, args.model, device=args.device)
            truth = beta if scen != "null" else np.zeros(G)
            null = truth == 0
            for meth, V in [("oracle V", torch.as_tensor(Vk[k])), ("phyloDE consensus", Vc),
                            ("per-gene EB, posterior-mean V", eb["V"]), ("per-gene EB, mixture p", None),
                            ("per-gene EB + effect shrinkage (s-value)", "shrink")]:
                row = dict(rep=rep, scenario=scen, method=meth)
                if isinstance(V, str):
                    sh = phylo_eb_shrink(y, X, eb)
                    called = sh["svalue"].cpu().numpy() < 0.05
                    sign = np.sign(sh["posterior_mean"].cpu().numpy())
                else:
                    if V is None:
                        p = phylo_eb_pvalues(y, X, eb)[:, 1].cpu().numpy()
                    else:
                        p = pvals(y, X, V)
                    o = np.sort(p)
                    bh = np.minimum.accumulate((o * G / np.arange(1, G + 1))[::-1])[::-1]
                    padj = np.empty(G)
                    padj[np.argsort(p)] = bh
                    called = padj < 0.05
                    sign = None
                    row.update(typeI_05=float(np.mean(p[null] < 0.05)), typeI_01=float(np.mean(p[null] < 0.01)),
                               typeI_001=float(np.mean(p[null] < 0.001)))
                # a call is false if the gene is null or (for signed calls) has the wrong sign
                false = called & (null | ((sign is not None) & (np.sign(truth) != (sign if sign is not None else 0))))
                row.update(discoveries=int(called.sum()), false_rate=float(false.sum() / max(called.sum(), 1)))
                if scen != "null":
                    row.update(power=float(called[~null].mean()))
                rows.append(row)
                print(row, flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["scenario", "method"]).mean(numeric_only=True).drop(columns="rep").round(4))


if __name__ == "__main__":
    main()
