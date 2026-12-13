"""Figures and summary tables from benchmark results.

Usage: python benchmarks/plot.py [--out DIR] RESULTS.csv [RESULTS.csv[=label] ...]
A "=label" suffix renames every implementation in that file (e.g. a GPU run).
"""

import argparse
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCEN = {"complete": "Complete data", "na": "5% missing", "weights": "Observation weights", "voom": "voom counts"}
STAGES = ["voom", "lmfit", "ebayes", "toptable"]
STAGE_LABEL = {"voom": "voom", "lmfit": "lmFit", "ebayes": "eBayes", "toptable": "topTable"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17", "#ec4647"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": INK})


def load_specs(specs):
    frames = []
    for spec in specs:
        path, _, label = spec.partition("=")
        df = pd.read_csv(path)
        if label:
            df["impl"] = label
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load(specs):
    res = load_specs(specs)
    res["size"] = res["id"].str.split("_").str[1].astype(int)  # nominal genes (voom filters a few)
    return res


def total_figure(med, impls, colors, out):
    scens = [s for s in SCEN if s in set(med.scenario)]
    samples = sorted(med.samples.unique())
    fig, axes = plt.subplots(len(scens), len(samples), figsize=(3.2 * len(samples), 2.5 * len(scens)),
                             sharex=True, sharey=True, squeeze=False)
    for i, s in enumerate(scens):
        for j, n in enumerate(samples):
            ax = axes[i, j]
            ax.grid(True, which="major", color=GRID, linewidth=0.6)
            for k, impl in enumerate(impls):
                d = med[(med.impl == impl) & (med.scenario == s) & (med.samples == n)].sort_values("size")
                ax.plot(d["size"], d.total, color=colors[impl], marker=MARKERS[k], markersize=5, linewidth=2,
                        label=impl, markeredgecolor="white", markeredgewidth=0.8)
            ax.set_xscale("log")
            ax.set_yscale("log")
            if i == 0:
                ax.set_title(f"{n} samples")
            if j == 0:
                ax.set_ylabel(f"{SCEN[s]}\nseconds")
            if i == len(scens) - 1:
                ax.set_xlabel("genes")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(impls), 3), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Pipeline time, lmFit + eBayes + topTable (voom row includes voom); median of 3",
                 y=1.04, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, "total_time.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def stage_figure(med, impls, out):
    # Largest size that every implementation ran, at the largest sample count
    n = med.samples.max()
    sizes = med[med.samples == n].groupby("impl")["size"].max()
    size = int(sizes.min())
    d = med[(med.samples == n) & (med["size"] == size)]
    scens = [s for s in SCEN if s in set(d.scenario)]
    stage_colors = dict(zip(STAGES, SERIES[:4]))
    fig, axes = plt.subplots(1, len(scens), figsize=(3.4 * len(scens), 0.45 * len(impls) + 1.4), sharey=True,
                             squeeze=False)
    for ax, s in zip(axes[0], scens):
        ds = d[d.scenario == s].set_index("impl").reindex(impls)
        left = pd.Series(0.0, index=ds.index)
        for st in STAGES:
            vals = ds[st].fillna(0)
            if s != "voom" and st == "voom":
                continue
            ax.barh(range(len(impls)), vals, left=left, color=stage_colors[st], height=0.62,
                    edgecolor="white", linewidth=2, label=STAGE_LABEL[st])
            left += vals
        for y, tot in enumerate(ds.total):
            ax.text(tot, y, f"  {tot:.2f}s", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(impls)))
        ax.set_yticklabels(impls)
        ax.invert_yaxis()
        ax.set_title(SCEN[s])
        ax.set_xlabel("seconds")
        ax.set_xlim(0, ds.total.max() * 1.35)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=stage_colors[st]) for st in STAGES]
    fig.legend(handles, [STAGE_LABEL[st] for st in STAGES], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Where the time goes, {size:,} genes x {n} samples", y=1.1, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "stages.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.dirname(os.path.abspath(args.results[0].partition("=")[0]))
    os.makedirs(out, exist_ok=True)
    res = load(args.results)
    med = res.groupby(["impl", "scenario", "size", "samples"], as_index=False)[STAGES + ["total"]].median()
    impls = sorted(set(med.impl), key=lambda s: (not s.startswith("R "), "cuda" in s, s))
    colors = dict(zip(impls, SERIES))
    total_figure(med, impls, colors, out)
    stage_figure(med, impls, out)

    ref = med[med.impl == "R limma (1 thread)"].set_index(["scenario", "size", "samples"])["total"]
    med["speedup_vs_R_1thread"] = med.apply(lambda r: ref.get((r.scenario, r["size"], r.samples), float("nan"))
                                            / r.total, axis=1)
    med.sort_values(["scenario", "samples", "size", "impl"]).to_csv(os.path.join(out, "summary.csv"), index=False,
                                                                     float_format="%.4g")
    wide = med.pivot_table(index=["scenario", "size", "samples"], columns="impl", values="total")[impls]
    big = wide.reset_index()
    big = big[big["samples"] == big["samples"].max()]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("| scenario | genes | samples | " + " | ".join(impls) + " |\n")
        f.write("|---|---:|---:|" + "---:|" * len(impls) + "\n")
        for _, r in big.iterrows():
            cells = " | ".join("" if pd.isna(r[i]) else f"{r[i]:.3f}" for i in impls)
            f.write(f"| {SCEN[r.scenario]} | {r['size']:,} | {r.samples} | {cells} |\n")


if __name__ == "__main__":
    main()
