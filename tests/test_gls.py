import numpy as np
import pytest
from _compare import assert_close, assert_fit_matches
from fixtures import load_fixture
from test_ebayes import VARIANTS
from test_toptable import assert_table

from torch_limma import contrasts_fit, duplicate_correlation, ebayes, lm_fit, top_table

CASES = ["block", "block_na", "block_weights", "block_na_weights"]
CONTRASTS = ["post_in_X", "post_in_Y", "interaction"]


def block_fit(fx, correlation):
    inp = fx["inputs"]
    genes = [f"g{i:03d}" for i in range(1, inp["y"].shape[0] + 1)]
    return lm_fit(inp["y"], inp["design"], weights=inp.get("weights"), block=list(inp["block"]),
                  correlation=correlation, genes=genes)


@pytest.mark.parametrize("name", CASES)
def test_duplicate_correlation(name):
    fx = load_fixture(name)
    inp, exp = fx["inputs"], fx["outputs"]["duplicateCorrelation"]
    dc = duplicate_correlation(inp["y"], inp["design"], block=list(inp["block"]), weights=inp.get("weights"))
    assert_close(dc["consensus_correlation"], exp["consensus.correlation"], "consensus")
    assert_close(dc["atanh_correlations"], exp["atanh.correlations"], "atanh.correlations")


@pytest.mark.parametrize("name", CASES)
def test_gls_fit(name):
    fx = load_fixture(name)
    out = fx["outputs"]
    rho = out["duplicateCorrelation"]["consensus.correlation"]
    fit = block_fit(fx, rho)
    assert_fit_matches(fit, out["lmFit"])
    assert fit.correlation == out["lmFit"]["correlation"]
    assert_fit_matches(block_fit(fx, 0.3), out["lmFit_correlation_0.3"])
    fitc = contrasts_fit(fit, fx["inputs"]["contrasts"], CONTRASTS)
    assert_fit_matches(fitc, out["contrasts.fit"])
    ebc = ebayes(fitc)
    assert_fit_matches(ebc, out["contrasts_eBayes"])
    assert_table(top_table(ebc, number=np.inf, sort_by="none"), out["topTable_F_contrasts"])


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", CASES)
def test_gls_ebayes(name, variant):
    fx = load_fixture(name)
    out = fx["outputs"]
    fit = block_fit(fx, out["duplicateCorrelation"]["consensus.correlation"])
    assert_fit_matches(ebayes(fit, **VARIANTS[variant]), out["eBayes"][variant])


DUPS = ["dups_spacing1", "dups_spacing_half", "dups_na_weights"]


@pytest.mark.parametrize("name", DUPS)
def test_duplicate_spots(name):
    fx = load_fixture(name)
    inp, out = fx["inputs"], fx["outputs"]
    kw = dict(ndups=int(inp["ndups"]), spacing=int(inp["spacing"]), weights=inp.get("weights"))
    dc = duplicate_correlation(inp["y"], inp["design"], **kw)
    exp = out["duplicateCorrelation"]
    assert_close(dc["consensus_correlation"], exp["consensus.correlation"], "consensus")
    assert_close(dc["atanh_correlations"], exp["atanh.correlations"], "atanh.correlations")
    fit = lm_fit(inp["y"], inp["design"], correlation=exp["consensus.correlation"], **kw)
    assert_fit_matches(fit, out["lmFit"])
    assert_fit_matches(ebayes(fit), out["eBayes"])


def _general_cov(inp, key):
    if key == "ar1_fixed":
        t = np.asarray(inp["time"])
        return inp["ar1_rho"] ** np.abs(t[:, None] - t[None, :])
    return np.asarray(inp["R_general"])


@pytest.mark.parametrize("key", ["ar1_fixed", "general_fixed"])
def test_gls_sample_cov_vs_nlme(key):
    fx = load_fixture("gls_general")
    inp, exp = fx["inputs"], fx["outputs"][key]
    fit = lm_fit(inp["y"], inp["design"], sample_cov=_general_cov(inp, key))
    assert_close(fit.coefficients, np.array([g["coefficients"] for g in exp]), "coefficients")
    assert_close(fit.sigma, np.array([g["sigma"] for g in exp]), "sigma")
    var_beta = fit.sigma[:, None, None] ** 2 * fit.cov_coefficients[None]
    assert_close(var_beta, np.array([g["varBeta"] for g in exp]), "varBeta")


def test_gls_sample_cov_genewise():
    """Missing values and probe weights: each gene is GLS on its observed samples."""
    fx = load_fixture("gls_general")
    inp = fx["inputs"]
    V = _general_cov(inp, "general_fixed")
    X = np.asarray(inp["design"])
    y = np.asarray(inp["y"]).copy()
    rng = np.random.default_rng(1)
    y[rng.random(y.shape) < 0.1] = np.nan
    w = rng.gamma(4, 1 / 4, y.shape)
    fit = lm_fit(y, X, weights=w, sample_cov=V)
    for g in range(y.shape[0]):
        k = ~np.isnan(y[g])
        sw = np.sqrt(w[g, k])
        Vi = np.linalg.inv(V[np.ix_(k, k)])
        Xg, yg = sw[:, None] * X[k], sw * y[g, k]
        A = np.linalg.inv(Xg.T @ Vi @ Xg)
        b = A @ Xg.T @ Vi @ yg
        r = yg - Xg @ b
        s = np.sqrt(r @ Vi @ r / (k.sum() - X.shape[1]))
        assert_close(fit.coefficients[g], b, "coefficients")
        assert_close(fit.stdev_unscaled[g], np.sqrt(np.diag(A)), "stdev.unscaled")
        assert_close(fit.sigma[g], s, "sigma")
