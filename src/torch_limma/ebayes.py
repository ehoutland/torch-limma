"""Empirical Bayes moderated statistics (limma::eBayes).

Hyperparameter estimation and distribution functions run on the CPU in
float64 (they are O(genes) and sequential); results are returned as tensors
on the fit's device.
"""

import warnings

import numpy as np
import torch

from . import _rstats as R
from .squeeze import squeeze_var


def _np(t):
    return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=float)


def _tensor(a, like):
    return torch.as_tensor(np.asarray(a, dtype=float), dtype=like.dtype, device=like.device)


def tmixture_vector(tstat, stdev_unscaled, df, proportion, v0_lim=None):
    """limma::tmixture.vector, prior variance of non-null coefficients."""
    keep = ~np.isnan(tstat)
    tstat, su, df = tstat[keep], stdev_unscaled[keep], df[keep]
    ngenes = tstat.size
    ntarget = int(np.ceil(proportion / 2 * ngenes))
    if ntarget < 1:
        return np.nan
    p = max(ntarget / ngenes, proportion)
    tstat = np.abs(tstat)
    maxdf = df.max()
    i = df < maxdf
    if i.any():
        tail = R.pt(tstat[i], df[i], lower=False, log=True)
        tstat = tstat.copy()
        tstat[i] = R.qt(tail, maxdf, lower=False, log=True)
    o = R.order(tstat, decreasing=True)[:ntarget]
    tstat = tstat[o]
    v1 = su[o] ** 2
    r = np.arange(1, ntarget + 1)
    p0 = 2 * R.pt(tstat, maxdf, lower=False)
    ptarget = ((r - 0.5) / ngenes - (1 - p) * p0) / p
    v0 = np.zeros(ntarget)
    pos = ptarget > p0
    if pos.any():
        qtarget = R.qt(ptarget[pos] / 2, maxdf, lower=False)
        v0[pos] = v1[pos] * ((tstat[pos] / qtarget) ** 2 - 1)
    if v0_lim is not None:
        v0 = np.clip(v0, v0_lim[0], v0_lim[1])
    return float(np.mean(v0))


def is_fullrank(x):
    e = np.linalg.eigvalsh(x.T @ x)[::-1]
    return e[0] > 0 and abs(e[-1] / e[0]) > 1e-13


def f_stat(t, cov_coefficients):
    """limma::classifyTestsF(fstat.only=TRUE). Returns (F, df1)."""
    t = np.atleast_2d(t)
    if t.shape[1] == 1:
        return t[:, 0] ** 2, 1
    cov = np.array(cov_coefficients, dtype=float)
    d = np.diag(cov).copy()
    d[d == 0] = 1
    np.fill_diagonal(cov, d)
    sd = np.sqrt(np.diag(cov))
    cor = cov / np.outer(sd, sd)
    vals, vecs = np.linalg.eigh(cor)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    r = int(np.sum(vals / vals[0] > 1e-8))
    Q = vecs[:, :r] / np.sqrt(vals[:r]) / np.sqrt(r)
    return ((t @ Q) ** 2).sum(1), r


def ebayes(fit, proportion=0.01, stdev_coef_lim=(0.1, 4), trend=False, span=None, robust=False,
           winsor_tail_p=(0.05, 0.1), legacy=None):
    """limma::eBayes. Returns a new MArrayLM with moderated statistics."""
    like = fit.coefficients
    coef = _np(fit.coefficients)
    su = _np(fit.stdev_unscaled)
    sigma = _np(fit.sigma)
    dfres = _np(fit.df_residual)
    if dfres.max() == 0:
        raise ValueError("No residual degrees of freedom in linear model fits")
    if not np.isfinite(sigma).any():
        raise ValueError("No finite residual standard deviations")
    if isinstance(trend, bool):
        if trend and fit.amean is None:
            raise ValueError("Need Amean component in fit to estimate trend")
        covariate = _np(fit.amean) if trend else None
    else:
        covariate = _np(trend)
        if covariate.size != sigma.size:
            raise ValueError("If trend is numeric then it should have length equal to the number of genes")

    sv = squeeze_var(sigma ** 2, dfres, covariate=covariate, span=span, robust=robust,
                     winsor_tail_p=winsor_tail_p, legacy=legacy)
    df_prior = sv["df_prior"]
    s2_prior = sv["var_prior"]
    s2_post = sv["var_post"]
    t = coef / su / np.sqrt(s2_post)[:, None]
    df_total = np.minimum(dfres + df_prior, np.nansum(dfres))
    p_value = 2 * R.pt(-np.abs(t), df_total[:, None])

    var_prior_lim = np.asarray(stdev_coef_lim, dtype=float) ** 2 / np.median(s2_prior)
    var_prior = np.array([tmixture_vector(t[:, j], su[:, j], df_total, proportion, var_prior_lim)
                          for j in range(t.shape[1])])
    if np.isnan(var_prior).any():
        var_prior[np.isnan(var_prior)] = 1 / s2_prior
        warnings.warn("Estimation of var.prior failed - set to default value")
    r = (su ** 2 + var_prior[None, :]) / su ** 2
    t2 = t ** 2
    dft = np.broadcast_to(df_total[:, None], t.shape)
    kernel = (1 + dft) / 2 * np.log((t2 + dft) / (t2 / r + dft))
    infdf = np.broadcast_to(np.asarray(df_prior, dtype=float) > 1e6, (t.shape[0],))
    if infdf.any():
        kernel[infdf] = (t2 * (1 - 1 / r) / 2)[infdf]
    lods = np.log(proportion / (1 - proportion)) - np.log(r) / 2 + kernel

    F = F_p = None
    design = _np(fit.design)
    if is_fullrank(design):
        Fs, df1 = f_stat(t, _np(fit.cov_coefficients))
        F = Fs
        F_p = R.pf(F, df1, dfres + df_prior, lower=False)

    def scalar_or_tensor(a):
        a = np.asarray(a, dtype=float)
        return float(a) if a.ndim == 0 else _tensor(a, like)

    return fit.replace(
        df_prior=scalar_or_tensor(df_prior), s2_prior=scalar_or_tensor(s2_prior),
        var_prior=_tensor(var_prior, like), proportion=proportion,
        s2_post=_tensor(s2_post, like), t=_tensor(t, like), df_total=_tensor(df_total, like),
        p_value=_tensor(p_value, like), lods=_tensor(lods, like),
        F=None if F is None else _tensor(F, like), F_p_value=None if F_p is None else _tensor(F_p, like))
