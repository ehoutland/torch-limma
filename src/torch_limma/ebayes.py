"""Empirical Bayes moderated statistics (limma::eBayes).

Hyperparameter estimation (O(genes), sequential optimisers) runs on the CPU in
float64. The per-gene statistics (t, p-values, B, F) are computed on the fit's
device.
"""

import math
import warnings

import numpy as np
import torch

from . import _rstats as R
from ._tdist import pf_upper, pt_two_sided, pt_upper_log
from .squeeze import squeeze_var


def _np(t):
    return t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=float)


def _tensor(a, like):
    return torch.as_tensor(np.asarray(a, dtype=float), dtype=like.dtype, device=like.device)


def _top(x, k):
    """Indices of the k largest values of a tensor, in R order(decreasing=TRUE) order
    (ties by index). Selection happens on the device; only k indices come back."""
    idx = torch.topk(x, k, sorted=False).indices.cpu().numpy()
    vals = _np(x)[idx] if x.device.type == "cpu" else x[torch.as_tensor(idx, device=x.device)].cpu().numpy()
    return idx[np.lexsort((idx, -vals))]


def tmixture_matrix(t, su, df, proportion, v0_lim=None):
    """limma::tmixture.matrix. t, su are (G, k) tensors, df is (G,).

    The ntarget most significant statistics are selected on the device; only
    those few go through the CPU quantile function.
    """
    v0 = []
    for j in range(t.shape[1]):
        keep = ~torch.isnan(t[:, j])
        tj, sj, dj = t[keep, j].abs(), su[keep, j], df[keep]
        ngenes = tj.numel()
        ntarget = int(np.ceil(proportion / 2 * ngenes))
        if ntarget < 1:
            v0.append(np.nan)
            continue
        p = max(ntarget / ngenes, proportion)
        maxdf = float(dj.max())
        lower = dj < maxdf
        if bool(lower.any()):
            # Converting t to maxdf preserves the ordering of tail probabilities,
            # so rank by tail probability and convert only the selected ones.
            logtail = pt_upper_log(tj, dj)
            o = _top(-logtail, ntarget)
            tsel, logsel, lowsel = _np(tj)[o], _np(logtail)[o], _np(lower)[o]
            tsel = np.where(lowsel, R.qt(logsel, maxdf, lower=False, log=True), tsel)
            o2 = R.order(tsel, decreasing=True)
            tsel, o = tsel[o2], o[o2]
        else:
            o = _top(tj, ntarget)
            tsel = _np(tj)[o]
        v1 = _np(sj)[o] ** 2
        r = np.arange(1, ntarget + 1)
        p0 = 2 * R.pt(tsel, maxdf, lower=False)
        ptarget = ((r - 0.5) / ngenes - (1 - p) * p0) / p
        v = np.zeros(ntarget)
        pos = ptarget > p0
        if pos.any():
            qtarget = R.qt(ptarget[pos] / 2, maxdf, lower=False)
            v[pos] = v1[pos] * ((tsel[pos] / qtarget) ** 2 - 1)
        if v0_lim is not None:
            v = np.clip(v, v0_lim[0], v0_lim[1])
        v0.append(float(np.mean(v)))
    return np.array(v0)


def is_fullrank(x):
    e = np.linalg.eigvalsh(x.T @ x)[::-1]
    return e[0] > 0 and abs(e[-1] / e[0]) > 1e-13


def f_projection(cov_coefficients):
    """limma::classifyTestsF projection: F = ((t Q)^2).sum(1). Returns (Q, df1)."""
    cov = np.array(cov_coefficients, dtype=float)
    d = np.diag(cov).copy()
    d[d == 0] = 1
    np.fill_diagonal(cov, d)
    sd = np.sqrt(np.diag(cov))
    vals, vecs = np.linalg.eigh(cov / np.outer(sd, sd))
    vals, vecs = vals[::-1], vecs[:, ::-1]
    r = int(np.sum(vals / vals[0] > 1e-8))
    return vecs[:, :r] / np.sqrt(vals[:r]) / np.sqrt(r), r


def f_stat(t, cov_coefficients):
    """limma::classifyTestsF(fstat.only=TRUE) for a (G, k) tensor. Returns (F, df1)."""
    if t.shape[1] == 1:
        return t[:, 0] ** 2, 1
    Q, r = f_projection(_np(cov_coefficients))
    return ((t @ _tensor(Q, t)) ** 2).sum(1), r


def ebayes(fit, proportion=0.01, stdev_coef_lim=(0.1, 4), trend=False, span=None, robust=False,
           winsor_tail_p=(0.05, 0.1), legacy=None):
    """limma::eBayes. Returns a new MArrayLM with moderated statistics."""
    coef, su, dfres = fit.coefficients, fit.stdev_unscaled, fit.df_residual
    sigma = _np(fit.sigma)
    if float(dfres.max()) == 0:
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

    # Hyperparameters: O(genes), sequential optimisers, on the CPU
    sv = squeeze_var(sigma ** 2, _np(dfres), covariate=covariate, span=span, robust=robust,
                     winsor_tail_p=winsor_tail_p, legacy=legacy)
    df_prior = np.asarray(sv["df_prior"], dtype=float)
    s2_prior = np.asarray(sv["var_prior"], dtype=float)

    # Per-gene statistics on the fit's device
    df_prior_t = _tensor(df_prior, coef)
    s2_post = _tensor(sv["var_post"], coef)
    t = coef / su / s2_post.sqrt()[:, None]
    df_total = torch.minimum(dfres + df_prior_t, torch.nansum(dfres))
    p_value = pt_two_sided(t, df_total[:, None])

    var_prior_lim = np.asarray(stdev_coef_lim, dtype=float) ** 2 / np.median(s2_prior)
    var_prior = tmixture_matrix(t, su, df_total, proportion, var_prior_lim)
    if np.isnan(var_prior).any():
        var_prior[np.isnan(var_prior)] = 1 / s2_prior
        warnings.warn("Estimation of var.prior failed - set to default value")
    vp = _tensor(var_prior, coef)
    r = (su ** 2 + vp) / su ** 2
    t2 = t ** 2
    dft = df_total[:, None]
    kernel = (1 + dft) / 2 * torch.log((t2 + dft) / (t2 / r + dft))
    infdf = (df_prior_t > 1e6).expand(t.shape[0])[:, None]
    kernel = torch.where(infdf, t2 * (1 - 1 / r) / 2, kernel)
    lods = math.log(proportion / (1 - proportion)) - torch.log(r) / 2 + kernel

    F = F_p = None
    if is_fullrank(_np(fit.design)):
        F, df1 = f_stat(t, fit.cov_coefficients)
        F_p = pf_upper(F, torch.full_like(F, float(df1)), dfres + df_prior_t)

    def scalar_or_tensor(a):
        return float(a) if a.ndim == 0 else _tensor(a, coef)

    return fit.replace(
        df_prior=scalar_or_tensor(df_prior), s2_prior=scalar_or_tensor(s2_prior),
        var_prior=vp, proportion=proportion, s2_post=s2_post, t=t, df_total=df_total,
        p_value=p_value, lods=lods, F=F, F_p_value=F_p)
