"""phyloDE (Gallopin et al. 2026) on the mole-rat RNA-seq data, given phyloDE's consensus tree.

phyloDE whitens with the Cholesky factor of the consensus tree covariance, runs
lmFit on the whitened data, overrides df.residual and calls eBayes(trend=TRUE).
Its Amean is therefore the row mean of the whitened data, which is what its
limma-trend uses; the test reproduces that.
"""

import numpy as np
import pytest
import torch
from _compare import assert_close, assert_fit_matches
from fixtures import DATA, load_fixture

from torch_limma import ebayes, lm_fit

CONFIGS = sorted(p.name[:-len(".json.gz")] for p in DATA.glob("phylo_*_*_*.json.gz"))


@pytest.fixture(scope="module")
def data():
    return {t: load_fixture(f"phylo_{t}_data")["inputs"] for t in ("liver", "heart")}


@pytest.mark.parametrize("name", CONFIGS)
def test_phylode_given_consensus(name, data):
    fx = load_fixture(name)
    inp, out = fx["inputs"], fx["outputs"]
    y = data[name.split("_")[1]]["y"]
    V = inp["V"]
    fit = lm_fit(y, inp["design"], sample_cov=V)
    L = np.linalg.cholesky(V)
    whitened_mean = np.linalg.solve(L, y.T).mean(0)
    fit = fit.replace(amean=torch.as_tensor(whitened_mean),
                      df_residual=torch.as_tensor(np.asarray(inp["df_residual"], dtype=float)))
    eb = ebayes(fit, trend=True)
    assert_fit_matches(eb, out["eBayes_trend"])
