"""Species count vs group design: effect shrinkage and plug-in covariances on the mole-rat, crayfish
and mammals trees, with the tested contrast placed as in the real data, as one "block" of the tree,
or alternating between sister species ("alt"), following Bastide et al. 2023 (MBE, msac269), and
with the alt design on random subsets of species. Each design is scored by the paper's dapaESS
(Ane 2008 effective sample size of the group effect under BM on the species tree).

The simulation is as in shrink_trees.py: covariances drawn from the EB prior fitted to the real
data of each tree, on the full tree; a subset of species takes the matching samples (the marginal
of the same Gaussian). "shrinkage with the true V" gives each gene its true covariance.

Usage: python benchmarks/gls/shrink_designs.py --data DIR [--genes 10000] [--reps 2]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import leaves_list, linkage, to_tree
from scipy.spatial.distance import squareform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from plot import GRID, INK2, MARKERS, SERIES, plt  # noqa: E402
from shrink_trees import METHODS, calls, load  # noqa: E402

from torch_limma import ebayes, lm_fit, phylo_eb, split_replicates  # noqa: E402
from torch_limma.phylo import _ash_mixture  # noqa: E402

REAL = {"mole-rat": "mole-rats", "crayfish": "blind vs sighted", "mammals": "catarrhines"}
# (tree, design, number of species or None for all)
CONFIGS = [("mole-rat", "real", None), ("mole-rat", "alt", None),
           ("crayfish", "real", None), ("crayfish", "block", None), ("crayfish", "alt", None),
           ("crayfish", "alt", 4), ("crayfish", "alt", 8),
           ("mammals", "real", None), ("mammals", "block", None), ("mammals", "alt", None),
           ("mammals", "alt", 4), ("mammals", "alt", 8), ("mammals", "alt", 12)]


def species_tree(Cs):
    """The species tree from its BM covariance: average linkage on the patristic distances
    recovers an ultrametric tree exactly."""
    d = np.diag(Cs)[:, None] + np.diag(Cs)[None, :] - 2 * Cs
    return linkage(squareform(d, checks=False), "average")


def half_clade(Z):
    """Species of the clade whose size is closest to half the tree."""
    S = Z.shape[0] + 1
    nodes, best = [to_tree(Z)], None
    while nodes:
        nd = nodes.pop()
        if best is None or abs(nd.get_count() - S / 2) < abs(best.get_count() - S / 2):
            best = nd
        nodes += [c for c in (nd.get_left(), nd.get_right()) if c is not None]
    return best.pre_order()


def dapaess(Cs, x):
    """dapaESS and its value normalised by a star tree with the same groups (n1 n2 / n)."""
    X = np.column_stack([np.ones(len(x)), x])
    ess = 1 / np.linalg.inv(X.T @ np.linalg.solve(Cs, X))[1, 1]
    n1 = x.sum()
    return ess, ess / (n1 * (len(x) - n1) / len(x))


def true_v_shrink(y, X, V):
    """phylo_eb_shrink's model with each gene's covariance known."""
    fit = ebayes(lm_fit(y, X, sample_cov=V))
    G = fit.coefficients.shape[0]
    df = torch.as_tensor(fit.df_total).expand(G)[:, None].to(fit.coefficients)
    out = _ash_mixture(torch.zeros(G, 1, dtype=df.dtype), fit.coefficients[:, 1:2],
                       (fit.stdev_unscaled[:, 1] * fit.s2_post.sqrt())[:, None], df=df,
                       n_sigma=16 if float(df.min()) >= 16 else 64)
    return out["svalue"].cpu().numpy() < 0.05, np.sign(out["posterior_mean"].cpu().numpy())


def figure(sim, path):
    m = sim.groupby(["config", "method"], sort=False).agg(
        species=("species", "first"), ess=("dapaESS", "first"), false_rate=("false_rate", "mean"),
        power=("power", "mean")).reset_index()
    rows = m.drop_duplicates("config").sort_values(["species", "ess"])
    labels = [f"{c} (dapaESS {e:.1f})" for c, e in zip(rows.config, rows.ess)]
    ypos = {c: i for i, c in enumerate(rows.config)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.36 * len(rows) + 1.4), sharey=True)
    for ax, col, label in [(axes[0], "false_rate", "false sign rate of calls"), (axes[1], "power", "power")]:
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        for k, meth in enumerate(METHODS):
            d = m[m.method == meth]
            ax.plot(d[col], [ypos[c] for c in d.config], marker=MARKERS[k], color=SERIES[k], linestyle="none",
                    markersize=7, markeredgecolor="white", markeredgewidth=0.8, label=meth)
        ax.set_xlabel(label)
        ax.set_xlim(0, None)
    # separate the species-count groups
    for ax in axes:
        for b in np.flatnonzero(np.diff(rows.species.to_numpy())):
            ax.axhline(b + 0.5, color=INK2, linewidth=0.6)
    axes[0].axvline(0.05, color=INK2, linestyle="--", linewidth=1)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.6, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
    rows = []
    fitted = {}
    for ci, (tree, design, n_sp) in enumerate(CONFIGS):
        if tree not in fitted:
            y_real, X_real, C = load(tree, args.data)
            eb = phylo_eb(y_real, X_real, C, "OUfixedRoot", device=args.device)
            s2 = ebayes(lm_fit(y_real, X_real, sample_cov=eb["V"])).sigma.cpu().numpy() ** 2
            Cs, species = split_replicates(C)
            Cs = Cs.numpy() / Cs.numpy().diagonal().max()  # unit height, as dapaESS assumes
            fitted[tree] = (X_real, C, Cs, species, eb["prior"].cpu().numpy(), eb["grid"]["V"].numpy(), s2)
        X_real, C, Cs, species, prior, Vk, s2 = fitted[tree]
        rng = np.random.default_rng(ci)
        S = Cs.shape[0]
        keep = np.arange(S) if n_sp is None else np.sort(rng.choice(S, n_sp, replace=False))
        Z = species_tree(Cs[np.ix_(keep, keep)])
        x_sp = np.zeros(S)
        if design == "real":
            for s in range(S):
                x_sp[s] = X_real[species == s, 1][0]
        elif design == "block":
            x_sp[keep[half_clade(Z)]] = 1
        else:  # sister species in different groups, alternating along the tips
            x_sp[keep[leaves_list(Z)][::2]] = 1
        idx = np.flatnonzero(np.isin(species, keep))
        X = np.column_stack([np.ones(len(idx)), x_sp[species[idx]]])
        ess, essn = dapaess(Cs[np.ix_(keep, keep)], x_sp[keep])
        config = f"{tree}, {design if design != 'real' else REAL[tree]}, {len(keep)} sp"
        Lk = np.linalg.cholesky(Vk)
        G, n = args.genes, C.shape[0]
        for rep in range(args.reps):
            k = rng.choice(len(prior), G, p=prior / prior.sum())
            sig = np.sqrt(rng.choice(s2, G))
            e = sig[:, None] * np.einsum("gij,gj->gi", Lk[k], rng.standard_normal((G, n)))
            de = rng.random(G) < 0.1
            beta = np.where(de, rng.normal(0, 3, G) * sig, 0.0)
            y = e[:, idx] + beta[:, None] * X[:, 1]
            res, _ = calls(y, X, C[np.ix_(idx, idx)], args.device)
            res[METHODS[3]] = true_v_shrink(y, X, torch.as_tensor(Vk[k][:, idx][:, :, idx]))
            for meth, (c, s) in res.items():
                false = c & (~de | (s != np.sign(beta)))
                rows.append(dict(config=config, tree=tree, design=design, species=len(keep), samples=len(idx),
                                 dapaESS=ess, dapaESSn=essn, rep=rep, method=meth, calls=int(c.sum()),
                                 false_rate=false.sum() / max(c.sum(), 1), power=float(c[de].mean())))
            print(pd.DataFrame(rows[-len(res):]).drop(columns=["tree", "design"]).round(3).to_string(index=False),
                  flush=True)
    os.makedirs(args.out, exist_ok=True)
    sim = pd.DataFrame(rows)
    sim.to_csv(os.path.join(args.out, "shrink_designs.csv"), index=False)
    figure(sim, os.path.join(args.out, "shrink_designs.png"))
    with pd.option_context("display.width", 200):
        print(sim.pivot_table(index=["config", "dapaESS"], columns="method", values=["false_rate", "power"],
                              sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
