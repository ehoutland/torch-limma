"""Effect shrinkage (phylo_eb_shrink) vs plug-in covariances on three trees of the phyloDE paper:
mole-rat (4 species), crayfish (14 species, blind vs sighted) and mammals (17 species, catarrhine
primates vs the rest).

Per tree: calls on the real data, then a simulation with known truth, where each gene's covariance
is drawn from the EB prior fitted to the real data, its variance from the real residual variances,
and 10% of genes have an effect N(0, (3 sigma)^2). A call is false if the gene is null or the
call has the wrong sign. Crayfish and mammals come from export_phylode_sets.R.

Usage: python benchmarks/gls/shrink_trees.py --data DIR [--genes 10000] [--reps 2]
"""

import argparse
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
sys.path.insert(0, os.path.join(HERE, ".."))
from fixtures import load_fixture  # noqa: E402
from plot import GRID, INK2, MARKERS, SERIES, plt  # noqa: E402

from torch_limma import ebayes, lm_fit, phylo_eb, phylo_eb_shrink, phylo_reml, phylode_consensus, split_replicates  # noqa: E402

MODEL = "OUfixedRoot"
METHODS = ["phyloDE consensus + BH", "EB plug-in V + BH", "EB shrinkage, s < 0.05", "shrinkage with the true V"]


def load(name, datadir):
    if name == "mole-rat":
        inp = load_fixture(f"phylolm_liver_MR_{MODEL}")["inputs"]
        return np.asarray(load_fixture("phylo_liver_data")["inputs"]["y"]), np.asarray(inp["design"]), np.asarray(inp["C"])
    with gzip.open(os.path.join(datadir, f"{name}.json.gz"), "rt") as f:
        d = json.load(f)
    X = np.column_stack([np.ones(len(d["condition"])), np.asarray(d["condition"]) == 2]).astype(float)
    return np.asarray(d["y"]), X, np.asarray(d["C"])


def bh(p):
    G = len(p)
    o = np.argsort(p)
    a = np.minimum.accumulate((p[o] * G / np.arange(1, G + 1))[::-1])[::-1]
    out = np.empty(G)
    out[o] = a
    return out


def calls(y, X, C, device):
    """(called, sign) per method, and the phylo_eb fit."""
    Cs, species = split_replicates(C)
    Vc = phylode_consensus(phylo_reml(y, X, Cs, species, MODEL, device=device), C, MODEL)["V"]
    eb = phylo_eb(y, X, C, MODEL, device=device)
    out = {}
    for name, V in [(METHODS[0], Vc), (METHODS[1], eb["V"])]:
        fit = ebayes(lm_fit(y, X, sample_cov=V, device=device))
        out[name] = (bh(fit.p_value[:, 1].cpu().numpy()) < 0.05, np.sign(fit.coefficients[:, 1].cpu().numpy()))
    sh = phylo_eb_shrink(y, X, eb)
    out[METHODS[2]] = (sh["svalue"].cpu().numpy() < 0.05, np.sign(sh["posterior_mean"].cpu().numpy()))
    return out, eb


def figure(sim, path):
    trees = list(dict.fromkeys(sim.tree))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    width = 0.8 / len(METHODS)
    for ax, col, label in [(axes[0], "false_rate", "false sign rate of calls"), (axes[1], "power", "power")]:
        ax.grid(True, axis="y", color=GRID, linewidth=0.6)
        for m, meth in enumerate(METHODS):
            for i, tree in enumerate(trees):
                v = sim[(sim.tree == tree) & (sim.method == meth)][col]
                x = i + (m - (len(METHODS) - 1) / 2) * width
                ax.plot(x, v.mean(), marker=MARKERS[m], color=SERIES[m], markersize=8, linestyle="none",
                        markeredgecolor="white", markeredgewidth=0.8, label=meth if i == 0 else None)
                ax.plot([x] * len(v), v, marker="_", color=SERIES[m], markersize=6, linestyle="none")
        ax.set_xticks(range(len(trees)))
        ax.set_xticklabels([f"{t}\n{sim[sim.tree == t].species.iloc[0]} species" for t in trees])
        ax.set_ylabel(label)
        ax.set_ylim(0, None)
    axes[0].axhline(0.05, color=INK2, linestyle="--", linewidth=1)
    axes[0].text(-0.45, 0.05, "target 5%", va="bottom", ha="left", fontsize=8, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory written by export_phylode_sets.R")
    ap.add_argument("--genes", type=int, default=10000)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    real_rows, sim_rows = [], []
    for tree in ["mole-rat", "crayfish", "mammals"]:
        y_real, X, C = load(tree, args.data)
        n_species = int(split_replicates(C)[1].max()) + 1
        res, eb = calls(y_real, X, C, args.device)
        for meth, (c, _) in res.items():
            real_rows.append(dict(tree=tree, species=n_species, samples=X.shape[0], genes=y_real.shape[0],
                                  method=meth, calls=int(c.sum())))
        print(pd.DataFrame(real_rows[-len(res):]).to_string(index=False), flush=True)
        prior = eb["prior"].cpu().numpy()
        Lk = np.linalg.cholesky(eb["grid"]["V"].numpy())
        s2 = ebayes(lm_fit(y_real, X, sample_cov=eb["V"])).sigma.cpu().numpy() ** 2
        rng = np.random.default_rng(1)
        G, n = args.genes, X.shape[0]
        for rep in range(args.reps):
            k = rng.choice(len(prior), G, p=prior / prior.sum())
            sig = np.sqrt(rng.choice(s2, G))
            e = sig[:, None] * np.einsum("gij,gj->gi", Lk[k], rng.standard_normal((G, n)))
            de = rng.random(G) < 0.1
            beta = np.where(de, rng.normal(0, 3, G) * sig, 0.0)
            y = e + beta[:, None] * X[:, 1]
            res, ebs = calls(y, X, C, args.device)
            # the same shrinkage with each gene's true covariance known
            oracle = dict(ebs, posterior=torch.nn.functional.one_hot(torch.as_tensor(k), len(prior)).double(),
                          prior=torch.as_tensor(np.bincount(k, minlength=len(prior)) / G))
            sh = phylo_eb_shrink(y, X, oracle)
            res[METHODS[3]] = (sh["svalue"].cpu().numpy() < 0.05, np.sign(sh["posterior_mean"].cpu().numpy()))
            for meth, (c, s) in res.items():
                false = c & (~de | (s != np.sign(beta)))
                sim_rows.append(dict(tree=tree, species=n_species, rep=rep, method=meth, calls=int(c.sum()),
                                     false_rate=false.sum() / max(c.sum(), 1), power=float(c[de].mean())))
            print(pd.DataFrame(sim_rows[-len(res):]).to_string(index=False), flush=True)
    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(real_rows).to_csv(os.path.join(args.out, "shrink_trees_real.csv"), index=False)
    sim = pd.DataFrame(sim_rows)
    sim.to_csv(os.path.join(args.out, "shrink_trees_sim.csv"), index=False)
    figure(sim, os.path.join(args.out, "shrink_trees.png"))
    print(sim.groupby(["tree", "method"], sort=False)[["calls", "false_rate", "power"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
