"""Per-gene REML covariance fits against nlme (AR1) and phylolm/phyloDE (mole-rat data).

R's optimisers (nlminb, L-BFGS-B with finite differences) stop at their own
tolerances, so estimates are compared through the likelihood: ours must be at
least as high on every gene. Where the likelihood identifies the parameter,
the estimates also agree closely.
"""

import numpy as np
import pytest
import torch
from _compare import assert_close, assert_fit_matches
from fixtures import load_fixture

from torch_limma import (ar1_reml, ebayes, lm_fit, phylo_reml, phylode_consensus,
                         split_replicates)


def test_ar1_vs_nlme():
    fx = load_fixture("gls_general")
    inp, exp = fx["inputs"], fx["outputs"]["ar1_estimated"]
    fit = ar1_reml(inp["y"], inp["design"])
    phi = np.array([g["corStruct"] for g in exp])
    loglik = np.array([g["logLik"] for g in exp])
    assert np.all(fit["logLik"].numpy() >= loglik - 1e-10)
    inner = np.abs(phi) < 0.999          # elsewhere the optimum is at phi -> 1
    np.testing.assert_allclose(fit["phi"].numpy()[inner], phi[inner], atol=1e-6)
    np.testing.assert_allclose(fit["sigma"].numpy()[inner],
                               np.array([g["sigma"] for g in exp])[inner], rtol=1e-5)
    np.testing.assert_allclose(fit["coefficients"].numpy()[inner],
                               np.array([g["coefficients"] for g in exp])[inner], rtol=1e-5, atol=1e-8)
    assert np.all(fit["phi"].numpy()[~inner] > phi[~inner])


def _phylo(tissue, model):
    fx = load_fixture(f"phylolm_{tissue}_MR_{model}")
    y = load_fixture(f"phylo_{tissue}_data")["inputs"]["y"]
    return fx["inputs"], fx["outputs"], y, load_fixture(f"phylo_{tissue}_MR_{model}")


@pytest.mark.parametrize("tissue", ["liver", "heart"])
@pytest.mark.parametrize("model", ["BM", "OUfixedRoot"])
def test_phylode_consensus_from_phylolm_fits(tissue, model):
    """phyloDE's consensus step, fed phylolm's own per-gene fits, gives phyloDE's tree."""
    inp, out, _, pde = _phylo(tissue, model)
    fits = {k: torch.as_tensor(np.asarray(out[k])) for k in ("sigma2", "sigma2_error")}
    if model == "OUfixedRoot":
        fits["alpha"] = torch.as_tensor(np.asarray(out["optpar"]))
    cons = phylode_consensus(fits, inp["C"], model)
    assert_close(cons["lambda_error"], pde["outputs"]["consensus"]["lambda_error"], "lambda_error")
    if model == "OUfixedRoot":
        assert_close(cons["alpha"], pde["outputs"]["consensus"]["alpha"], "alpha")
    np.testing.assert_allclose(cons["V"].numpy(), pde["inputs"]["V"], rtol=0, atol=1e-10)


@pytest.mark.parametrize("tissue", ["liver", "heart"])
def test_phylo_bm_end_to_end(tissue):
    """BM + measurement error: per-gene REML, consensus, GLS and eBayes vs phyloDE."""
    inp, out, y, pde = _phylo(tissue, "BM")
    Cs, species = split_replicates(inp["C"])
    fits = phylo_reml(y, inp["design"], Cs, species, "BM")
    assert np.all(-fits["n2llh"].numpy() / 2 >= np.asarray(out["logLik"]) - 1e-8)
    cons = phylode_consensus(fits, inp["C"], "BM")
    np.testing.assert_allclose(cons["lambda_error"], pde["outputs"]["consensus"]["lambda_error"], rtol=1e-6)
    V = cons["V"].numpy()
    fit = lm_fit(y, inp["design"], sample_cov=V)
    # phyloDE's Amean is the mean of the whitened data
    fit = fit.replace(amean=torch.as_tensor(np.linalg.solve(np.linalg.cholesky(V), y.T).mean(0)))
    eb = ebayes(fit, trend=True)
    exp = pde["outputs"]["eBayes_trend"]
    np.testing.assert_allclose(np.log10(eb.p_value.numpy()), np.log10(exp["p.value"]), atol=1e-4)


def test_phylo_ou_likelihood():
    """OUfixedRoot + measurement error: at least phylolm's REML likelihood on every gene
    (first 2000 liver genes). alpha itself is often unidentified (a flat ridge), so it is
    not compared."""
    inp, out, y, _ = _phylo("liver", "OUfixedRoot")
    Cs, species = split_replicates(inp["C"])
    fits = phylo_reml(y[:2000], inp["design"], Cs, species, "OUfixedRoot")
    assert np.all(-fits["n2llh"].numpy() / 2 >= np.asarray(out["logLik"])[:2000] - 1e-5)


def test_ar1_positions_with_gaps():
    """Unsorted positions with gaps: the O(n) Markov whitening gives the dense REML likelihood."""
    rng = np.random.default_rng(5)
    pos = np.array([3, 0, 1, 7, 8, 12, 4, 5, 9, 15])
    n = pos.size
    X = np.column_stack([np.ones(n), pos])
    y = rng.standard_normal((40, n))
    fit = ar1_reml(y, X, positions=pos)
    for i in range(0, 40, 7):
        phi = float(fit["phi"][i])
        V = phi ** np.abs(pos[:, None] - pos[None, :])
        Vi = np.linalg.inv(V)
        XtX = X.T @ Vi @ X
        b = np.linalg.solve(XtX, X.T @ Vi @ y[i])
        r = y[i] - X @ b
        s2 = r @ Vi @ r / (n - 2)
        n2 = (n - 2) * (np.log(2 * np.pi) + 1 + np.log(s2)) + np.linalg.slogdet(V)[1] + np.linalg.slogdet(XtX)[1]
        assert abs(float(fit["logLik"][i]) + n2 / 2) < 1e-8
        assert np.allclose(fit["coefficients"][i].numpy(), b, atol=1e-8)
