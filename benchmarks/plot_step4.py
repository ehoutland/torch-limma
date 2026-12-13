"""Before/after bars for step 4: python benchmarks/plot_step4.py [DIR]"""

import os
import sys

import pandas as pd

from plot import GRID, INK, SERIES, plt

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_step4")
res = pd.concat([pd.read_csv(os.path.join(d, f"step4_{v}.csv")) for v in ("main", "branch")])
# lowess runs the same loop on CPU in both versions (the vectorised form is for GPUs)
res = res[~res.case.str.startswith("lowess")]
wide = res.pivot(index="case", columns="version", values="seconds")
wide = wide.reindex(res.case.drop_duplicates())
fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(wide) + 1.2))
ys = range(len(wide))
for off, (v, lab, col) in enumerate([("main", "main", SERIES[0]), ("branch", "this branch", SERIES[1])]):
    ax.barh([y + 0.2 * (2 * off - 1) for y in ys], wide[v], height=0.38, color=col, label=lab,
            edgecolor="white", linewidth=1)
for y, (m, b) in enumerate(zip(wide["main"], wide["branch"])):
    ax.text(max(m, b) * 1.15, y, f"{m / b:.1f}x", va="center", fontsize=8, color=INK)
ax.set_yticks(list(ys))
ax.set_yticklabels(wide.index)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlim(wide.values.min() * 0.5, wide.values.max() * 4)
ax.set_xlabel("seconds (log), CPU, 4 threads")
ax.grid(True, axis="x", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(d, "step4_before_after.png"), dpi=200, bbox_inches="tight")
