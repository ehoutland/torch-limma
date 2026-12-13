"""Per-gene phylogenetic covariances by grid empirical Bayes (phylo_eb)."""

import numpy as np
import pytest
import torch
from fixtures import load_fixture

from torch_limma import ebayes, lm_fit, phylo_eb, phylo_eb_pvalues, phylo_eb_shrink, phylo_reml, phylode_consensus, split_replicates
from torch_limma.lmfit import as_tensor
from torch_limma.phylo import _grid_n2llh, _npmle_squarem, phylo_eb_grid


@pytest.fixture(scope="module")
def mr():
    inp = load_fixture("phylolm_liver_MR_OUfixedRoot")["inputs"]
    y = load_fixture("phylo_liver_data")["inputs"]["y"][:1500]
    return np.asarray(inp["design"]), np.asarray(inp["C"]), y


def test_grid_loglik_matches_dense(mr):
    """The (genes x grid) REML matrix agrees with a direct per-gene evaluation."""
    X, C, y = mr
    g = phylo_eb_grid(C, "OUfixedRoot", n_alpha=3, n_lambda=4)
    m = _grid_n2llh(as_tensor(y[:20]), as_tensor(X), g["V"])
    n, d = X.shape
    for k in [0, 5, 11]:
        V = g["V"][k].numpy()
        Vi = np.linalg.inv(V)
        XtX = X.T @ Vi @ X
        for i in [0, 7]:
            yy = y[i]
            b = np.linalg.solve(XtX, X.T @ Vi @ yy)
            r = yy - X @ b
            rss = r @ Vi @ r
            ref = ((n - d) * (np.log(2 * np.pi) + 1 + np.log(rss / (n - d))) + np.linalg.slogdet(V)[1]
                   + np.linalg.slogdet(XtX)[1])
            assert abs(float(m[i, k]) - ref) < 1e-8


def test_npmle_kkt(mr):
    """The prior is the NPMLE: mean_g L_gk / sum_j pi_j L_gj <= 1, with equality where pi_k > 0."""
    X, C, y = mr
    g = phylo_eb_grid(C, "OUfixedRoot", n_alpha=8, n_lambda=12)
    ll = -_grid_n2llh(as_tensor(y), as_tensor(X), g["V"]) / 2
    pi, _, _ = _npmle_squarem(ll, 20000, 1e-5)
    L = torch.exp(ll - ll.amax(1, keepdim=True))
    grad = (L / (L @ pi)[:, None]).mean(0)
    assert float(grad.max()) < 1 + 1e-3
    assert float((grad[pi > 1e-3] - 1).abs().max()) < 1e-3


def test_recovers_two_point_prior(mr):
    """Genes simulated at two grid covariances: the prior concentrates there and posterior
    lambdas are closer to the truth than per-gene REML estimates."""
    X, C, _ = mr
    g = phylo_eb_grid(C, "OUfixedRoot")
    rng = np.random.default_rng(3)
    ks = np.array([45, 400])  # (low alpha, mid lambda) and (high alpha, high lambda)
    kg = ks[rng.integers(0, 2, 4000)]
    L = np.linalg.cholesky(g["V"].numpy()[kg])
    y = np.einsum("gij,gj->gi", L, rng.standard_normal((4000, X.shape[0]))) * rng.uniform(0.5, 2, 4000)[:, None]
    eb = phylo_eb(y, X, C)
    lam = g["lambda_error"].numpy()
    # mass near the true lambdas (alpha is weakly identified with 4 species)
    near = np.zeros(len(lam), bool)
    for k in ks:
        near |= np.abs(np.log(lam / (1 - lam)) - np.log(lam[k] / (1 - lam[k]))) < 1.0
    assert float(eb["prior"][torch.as_tensor(near)].sum()) > 0.8
    # with 4 species single genes say little, so the posterior shrinks hard; it should
    # still beat per-gene REML estimates of lambda
    truth = lam[kg]
    Cs, species = split_replicates(C)
    reml = phylode_consensus(phylo_reml(y, X, Cs, species, "OUfixedRoot"), C, "OUfixedRoot")
    err_reml = np.abs(np.tanh(reml["atanh_lambda_error"]) - truth)
    err_eb = np.abs(eb["lambda_error"].numpy() - truth)
    assert err_eb.mean() < 0.9 * err_reml.mean()


def test_lm_fit_per_gene_cov(mr):
    """lm_fit with a genes x n x n sample_cov equals separate fits with each gene's V."""
    X, C, y = mr
    eb = phylo_eb(y[:30], X, C, n_alpha=4, n_lambda=6)
    fit = lm_fit(y[:30], X, sample_cov=eb["V"])
    for i in [0, 13, 29]:
        one = lm_fit(y[i:i + 1], X, sample_cov=eb["V"][i])
        assert torch.allclose(fit.coefficients[i], one.coefficients[0], rtol=1e-10, atol=1e-12)
        assert torch.allclose(fit.stdev_unscaled[i], one.stdev_unscaled[0], rtol=1e-10)
        assert torch.allclose(fit.sigma[i], one.sigma[0], rtol=1e-10)


def test_mixture_pvalues_single_support(mr):
    """With all prior mass on one grid point the mixture p-values are that point's p-values."""
    X, C, y = mr
    eb = phylo_eb(y[:200], X, C, n_alpha=4, n_lambda=6)
    k = int(torch.argmax(eb["prior"]))
    one = dict(eb, prior=torch.nn.functional.one_hot(torch.tensor(k), len(eb["prior"])).to(eb["prior"]))
    p = phylo_eb_pvalues(y[:200], X, one)
    ref = ebayes(lm_fit(y[:200], X, sample_cov=eb["grid"]["V"][k])).p_value
    assert torch.allclose(p, ref, rtol=1e-12)


def test_ash_matches_ashr():
    """The effect prior with one covariance component is ashr::ash(mixcompdist="normal")."""
    from torch_limma.phylo import _ash_mixture

    fx = load_fixture("ash_normal")
    b = torch.as_tensor(fx["inputs"]["betahat"])[:, None]
    s = torch.as_tensor(fx["inputs"]["sebetahat"])[:, None]
    out = _ash_mixture(torch.zeros_like(b), b, s)
    ref = fx["outputs"]
    assert np.allclose(out["prior_sd"].numpy(), ref["sd"], rtol=1e-12)
    assert np.abs(out["prior_weights"].numpy() - ref["pi"]).max() < 1e-4
    assert np.abs(out["lfsr"].numpy() - ref["lfsr"]).max() < 1e-4
    # s-values are cumulative means in lfsr order; near-tied lfsr can swap two genes' values
    assert np.abs(np.sort(out["svalue"].numpy()) - np.sort(ref["svalue"])).max() < 1e-4
    assert np.abs(out["posterior_mean"].numpy() - ref["posterior_mean"]).max() < 1e-3


def test_t_likelihood_scale_mixture():
    """The scale mixture used for the moderated-t likelihood reproduces the t density and its
    tail probabilities (to 1% at the two-sided 1e-5 quantile) for the df each node count serves."""
    from scipy.stats import norm
    from scipy.stats import t as tdist

    from torch_limma.phylo import _t_scale_nodes

    x = np.linspace(-6, 6, 241)
    for Q, df in ((16, 16.0), (16, 25.0), (16, 60.0), (64, 8.0), (64, 12.0)):
        sd, lw = _t_scale_nodes(np.array([df]), Q)
        sd, w = sd[0], np.exp(lw[0])
        assert abs(w.sum() - 1) < 1e-10
        mix = (norm.pdf(x[:, None] / sd) / sd * w).sum(1)
        assert np.abs(mix - tdist.pdf(x, df)).max() < 1e-4
        for p in (1e-3, 1e-5):
            c = tdist.ppf(1 - p / 2, df)
            assert abs((2 * norm.sf(c / sd) * w).sum() / p - 1) < 0.01
