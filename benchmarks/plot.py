"""Figures and summary table from benchmarks/results/results.csv."""

import os
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
res = pd.read_csv(os.path.join(out, "results.csv"))
med = res.groupby(["impl", "scenario", "genes", "samples"], as_index=False)[
    ["voom", "lmfit", "ebayes", "toptable", "total"]].median()

IMPLS = ["R limma (1 thread)", "R limma (4 threads)", "torch-limma cpu (1 thread)", "torch-limma cpu (4 threads)"]
COLORS = dict(zip(IMPLS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
MARKERS = dict(zip(IMPLS, ["o", "s", "D", "^"]))
SCEN = {"complete": "Complete data", "na": "5% missing", "weights": "Observation weights", "voom": "voom counts"}
impls = [i for i in IMPLS if i in set(med.impl)] + sorted(set(med.impl) - set(IMPLS))

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                     "axes.spines.right": False})

scens = [s for s in SCEN if s in set(med.scenario)]
samples = sorted(med.samples.unique())
fig, axes = plt.subplots(len(scens), len(samples), figsize=(3.2 * len(samples), 2.6 * len(scens)),
                         sharex=True, sharey=True, squeeze=False)
for i, s in enumerate(scens):
    for j, n in enumerate(samples):
        ax = axes[i, j]
        ax.grid(True, which="major", color="#e6e6e6", linewidth=0.6)
        for impl in impls:
            d = med[(med.impl == impl) & (med.scenario == s) & (med.samples == n)].sort_values("genes")
            ax.plot(d.genes, d.total, color=COLORS.get(impl), marker=MARKERS.get(impl, "o"), markersize=5,
                    linewidth=2, label=impl, markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if i == 0:
            ax.set_title(f"{n} samples", color="#191919")
        if j == 0:
            ax.set_ylabel(f"{SCEN[s]}\nseconds")
        if i == len(scens) - 1:
            ax.set_xlabel("genes")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(impls), frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Pipeline time: lmFit + eBayes + topTable (voom row includes voom)", y=1.03, color="#191919")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(os.path.join(out, "total_time.png"), dpi=200, bbox_inches="tight")

# Speedup of the best torch-limma CPU config over single-threaded R, per stage
ref = med[med.impl == "R limma (1 thread)"].set_index(["scenario", "genes", "samples"])
rows = []
for impl in impls:
    d = med[med.impl == impl].set_index(["scenario", "genes", "samples"])
    for key in d.index:
        r = dict(zip(["scenario", "genes", "samples"], key), impl=impl)
        for c in ["voom", "lmfit", "ebayes", "total"]:
            r[f"{c}_s"] = d.loc[key, c]
        r["speedup_vs_R1"] = ref.loc[key, "total"] / d.loc[key, "total"]
        rows.append(r)
tab = pd.DataFrame(rows).sort_values(["scenario", "samples", "genes", "impl"])
tab.to_csv(os.path.join(out, "summary.csv"), index=False, float_format="%.4g")

big = tab[(tab.genes == tab.genes.max()) | (tab.scenario == "voom") & (tab.genes == tab[tab.scenario == "voom"].genes.max())]
with open(os.path.join(out, "summary.md"), "w") as f:
    f.write("| scenario | genes | samples | implementation | lmFit s | eBayes s | total s | speedup vs R 1 thread |\n")
    f.write("|---|---:|---:|---|---:|---:|---:|---:|\n")
    for _, r in big.iterrows():
        f.write(f"| {SCEN[r.scenario]} | {r.genes} | {r.samples} | {r.impl} | {r.lmfit_s:.3f} | {r.ebayes_s:.3f} | "
                f"{r.total_s:.3f} | {r.speedup_vs_R1:.2f}x |\n")
