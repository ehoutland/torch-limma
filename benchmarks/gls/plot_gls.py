"""Figures for the GLS / REML benchmarks.

Usage: python benchmarks/gls/plot_gls.py [--out DIR] RESULTS.csv [RESULTS.csv[=label] ...]
"""

import argparse
import os
import sys

import pandas as pd
from matplotlib.ticker import NullFormatter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from plot import GRID, INK, MARKERS, SERIES, load_specs, plt  # noqa: E402

TASK = {"block": "Block correlation", "blockNA": "Block correlation, 5% missing",
        "phyloBM": "Phylogenetic BM (mole-rat tree)", "phyloOU": "Phylogenetic OU (mole-rat tree)",
        "ar1": "AR(1) time course"}
STAGES = ["correlation", "lmfit", "ebayes"]
STAGE_LABEL = {"correlation": "correlation / REML", "lmfit": "lmFit", "ebayes": "eBayes"}


def total_figure(med, impls, colors, out):
    panels = [(t, n) for t in TASK for n in sorted(med[med.task == t].samples.unique())]
    ncol = 5
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.6 * nrow), squeeze=False)
    for ax, (t, n) in zip(axes.flat, panels):
        ax.grid(True, color=GRID, linewidth=0.6)
        for k, impl in enumerate(impls):
            d = med[(med.impl == impl) & (med.task == t) & (med.samples == n)].sort_values("genes")
            if len(d):
                ax.plot(d.genes, d.total, color=colors[impl], marker=MARKERS[k], markersize=5, linewidth=2,
                        label=impl, markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{TASK[t]}\n{n} samples", fontsize=8.5)
        ax.set_xlabel("genes")
        ax.set_ylabel("seconds")
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    handles, labels = {}, {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=min(len(handles), 4),
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("GLS pipeline time: correlation/REML + lmFit + eBayes; median over reps", y=1.06, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gls_total_time.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def stage_figure(med, impls, out):
    # Per task: the largest size every implementation ran, at that task's largest sample count
    rows = []
    for t in TASK:
        dt = med[med.task == t]
        if dt.empty:
            continue
        n = dt.samples.max()
        dn = dt[dt.samples == n]
        g = int(dn.groupby("impl").genes.max().min())
        rows.append((t, n, g, dn[dn.genes == g].set_index("impl").reindex(impls).dropna(subset=["total"])))
    stage_colors = dict(zip(STAGES, SERIES[:3]))
    fig, axes = plt.subplots(1, len(rows), figsize=(3.3 * len(rows), 0.5 * len(impls) + 1.5), squeeze=False)
    for ax, (t, n, g, d) in zip(axes[0], rows):
        left = pd.Series(0.0, index=d.index)
        for st in STAGES:
            vals = d[st].fillna(0)
            ax.barh(range(len(d)), vals, left=left, color=stage_colors[st], height=0.62, edgecolor="white",
                    linewidth=2)
            left += vals
        for y, tot in enumerate(d.total):
            ax.text(tot, y, f"  {tot:.2f}s", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels(d.index)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(d.total.min() * 0.3, d.total.max() * 6)
        ax.set_title(f"{TASK[t]}\n{g:,} genes x {n} samples", fontsize=8.5)
        ax.set_xlabel("seconds (log)")
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=stage_colors[st]) for st in STAGES]
    fig.legend(handles, [STAGE_LABEL[st] for st in STAGES], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gls_stages.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.dirname(os.path.abspath(args.results[0].partition("=")[0]))
    os.makedirs(out, exist_ok=True)
    res = load_specs(args.results)
    med = res.groupby(["impl", "task", "genes", "samples"], as_index=False)[STAGES + ["total"]].median()
    impls = sorted(set(med.impl), key=lambda s: (not s.startswith("R "), "cuda" in s, s))
    colors = dict(zip(impls, SERIES))
    total_figure(med, impls, colors, out)
    stage_figure(med, impls, out)
    med.sort_values(["task", "samples", "genes", "impl"]).to_csv(os.path.join(out, "summary.csv"), index=False,
                                                                 float_format="%.4g")


if __name__ == "__main__":
    main()
