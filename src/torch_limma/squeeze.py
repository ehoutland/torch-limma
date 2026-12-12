"""Empirical Bayes variance moderation: limma's fitFDist family and squeezeVar."""

import warnings

import numpy as np
from scipy.special import gammaln

from . import _rstats as R
from .lowess import loess_fit


def fit_f_dist(x, df1, covariate=None):
    """limma::fitFDist, moment estimation of a scaled F distribution."""
    x = np.array(x, dtype=float)
    df1 = np.atleast_1d(np.array(df1, dtype=float))
    covariate = None if covariate is None else np.array(covariate, dtype=float)
    n = x.size
    if n == 0:
        return dict(scale=np.nan, df2=np.nan)
    if n == 1:
        return dict(scale=x[0], df2=0.0)
    ok = np.isfinite(df1) & (df1 > 1e-15)
    if df1.size == 1:
        if not ok[0]:
            return dict(scale=np.nan, df2=np.nan)
        ok = np.ones(n, dtype=bool)
    elif df1.size != n:
        raise ValueError("x and df1 have different lengths")
    if covariate is not None:
        if covariate.size != n:
            raise ValueError("x and covariate must be of same length")
        if np.isnan(covariate).any():
            raise ValueError("NA covariate values not allowed")
        isfin = np.isfinite(covariate)
        if not isfin.all():
            if isfin.any():
                lo, hi = covariate[isfin].min(), covariate[isfin].max()
                covariate[covariate == -np.inf] = lo - 1
                covariate[covariate == np.inf] = hi + 1
            else:
                covariate = np.sign(covariate)

    ok = ok & np.isfinite(x) & (x > -1e-15)
    nok = int(ok.sum())
    if nok == 1:
        return dict(scale=x[ok][0], df2=0.0)
    notallok = nok < n
    if notallok:
        x = x[ok]
        if df1.size > 1:
            df1 = df1[ok]
        if covariate is not None:
            cov_notok = covariate[~ok]
            covariate = covariate[ok]

    if covariate is not None:
        splinedf = 1 + (nok >= 3) + (nok >= 6) + (nok >= 30)
        splinedf = min(splinedf, np.unique(covariate).size)
        if splinedf < 2:
            out = fit_f_dist(x, df1)
            out["scale"] = np.full(n, out["scale"])
            return out

    x = np.maximum(x, 0)
    m = np.median(x)
    if m == 0:
        warnings.warn("More than half of residual variances are exactly zero: eBayes unreliable")
        m = 1
    elif (x == 0).any():
        warnings.warn("Zero sample variances detected, have been offset away from zero")
    x = np.maximum(x, 1e-5 * m)

    z = np.log(x)
    e = z + R.logmdigamma(df1 / 2)
    if covariate is None:
        emean = np.mean(e)
        evar = np.sum((e - emean) ** 2) / (nok - 1)
    else:
        spline = R.NaturalSpline(covariate, splinedf)
        X = spline(covariate)
        coef, *_ = np.linalg.lstsq(X, e, rcond=None)
        fitted = X @ coef
        if notallok:
            emean = np.zeros(n)
            emean[ok] = fitted
            emean[~ok] = spline(cov_notok) @ coef
        else:
            emean = fitted
        evar = np.sum((e - fitted) ** 2) / (nok - X.shape[1])

    evar = evar - np.mean(R.trigamma(df1 / 2))
    if evar > 0:
        df2 = 2 * R.trigamma_inverse(evar)
        s20 = np.exp(emean - R.logmdigamma(df2 / 2))
    else:
        df2 = np.inf
        s20 = np.mean(x) if covariate is None else np.exp(emean)
    return dict(scale=s20, df2=float(df2))


def _winsorized_moments(df1, df2, tail_p, nodes, weights):
    fq = R.qf(np.array([tail_p[0], 1 - tail_p[1]]), df1, df2)
    zq = np.log(fq)
    q = fq / (1 + fq)
    nd = q[0] + (q[1] - q[0]) * nodes
    fn = nd / (1 - nd)
    zn = np.log(fn)
    f = R.df_density(fn, df1, df2) / (1 - nd) ** 2
    q21 = q[1] - q[0]
    m = q21 * np.sum(weights * f * zn) + np.sum(zq * tail_p)
    v = q21 * np.sum(weights * f * (zn - m) ** 2) + np.sum((zq - m) ** 2 * tail_p)
    return m, v


def _monotone_df2(df2_shrunk, key):
    """Force df2.shrunk to be monotonic in key (tail p-values), as limma does."""
    n = df2_shrunk.size
    o = R.order(key)
    ordered = df2_shrunk[o]
    m = np.cumsum(ordered) / np.arange(1, n + 1)
    imin = int(np.argmin(m))
    ordered[:imin + 1] = m[imin]
    out = np.empty(n)
    out[o] = np.maximum.accumulate(ordered)
    return out


def fit_f_dist_robustly(x, df1, covariate=None, winsor_tail_p=(0.05, 0.1)):
    """limma::fitFDistRobustly, Winsorized moment estimation with outlier df shrinkage."""
    x = np.array(x, dtype=float)
    df1 = np.atleast_1d(np.array(df1, dtype=float))
    covariate = None if covariate is None else np.array(covariate, dtype=float)
    n = x.size
    if n < 2:
        return dict(scale=np.nan, df2=np.nan, df2_shrunk=np.nan)
    if n == 2:
        return fit_f_dist(x, df1, covariate)
    if df1.size not in (1, n):
        raise ValueError("x and df1 are different lengths")
    if covariate is not None:
        if covariate.size != n:
            raise ValueError("x and covariate are different lengths")
        if not np.isfinite(covariate).all():
            raise ValueError("covariate contains NA or infinite values")

    ok = ~np.isnan(x) & np.isfinite(df1) & (df1 > 1e-6)
    if not ok.all():
        df2_shrunk = x.copy()
        df1o = df1[ok] if df1.size > 1 else df1
        covo = None if covariate is None else covariate[ok]
        fit = fit_f_dist_robustly(x[ok], df1o, covo, winsor_tail_p)
        df2_shrunk[ok] = fit["df2_shrunk"]
        df2_shrunk[~ok] = fit["df2"]
        if covariate is None:
            scale = fit["scale"]
        else:
            scale = x.copy()
            scale[ok] = fit["scale"]
            scale[~ok] = np.exp(R.approx_rule2_mean(covo, np.log(fit["scale"]), covariate[~ok]))
        return dict(scale=scale, df2=fit["df2"], df2_shrunk=df2_shrunk)

    m = np.median(x)
    if m <= 0:
        raise ValueError("Variances are mostly <= 0")
    x = np.where(x < m * 1e-12, m * 1e-12, x)

    nonrobust = fit_f_dist(x, df1, covariate)

    tail_p = np.resize(np.asarray(winsor_tail_p, dtype=float), 2)
    prob = np.array([tail_p[0], 1 - tail_p[1]])
    if np.all(tail_p < 1 / n):
        nonrobust["df2_shrunk"] = np.full(n, nonrobust["df2"])
        return nonrobust

    if df1.size > 1:
        df1max = df1.max()
        i = df1 < (df1max - 1e-14)
        if i.any():
            s = nonrobust["scale"] if covariate is None else nonrobust["scale"][i]
            f = x[i] / s
            df2 = nonrobust["df2"]
            pupper = R.pf(f, df1[i], df2, lower=False, log=True)
            plower = R.pf(f, df1[i], df2, lower=True, log=True)
            up = pupper < plower
            f[up] = R.qf(pupper[up], df1max, df2, lower=False, log=True)
            f[~up] = R.qf(plower[~up], df1max, df2, lower=True, log=True)
            x[i] = f * s
            df1 = df1max
        else:
            df1 = df1[0]
    else:
        df1 = df1[0]

    z = np.log(x)
    if covariate is None:
        ztrend = R.mean_trim(z, tail_p[1])
        zresid = z - ztrend
    else:
        ztrend, zresid = loess_fit(z, covariate, span=0.4)

    zrq = R.quantile7(zresid, prob)
    zwins = np.clip(zresid, zrq[0], zrq[1])
    zwmean = np.mean(zwins)
    zwvar = np.mean((zwins - zwmean) ** 2) * n / (n - 1)

    nodes, weights = R.gauss_quad_uniform(128)

    def moments(df2):
        return _winsorized_moments(df1, df2, tail_p, nodes, weights)

    mom_mean, mom_var = moments(np.inf)
    funval_inf = np.log(zwvar / mom_var)
    if funval_inf <= 0:
        df2 = np.inf
        ztc = ztrend + zwmean - mom_mean
        s20 = np.exp(ztc)
        fstat = np.exp(z - ztc)
        tail = R.pchisq(fstat * df1, df1, lower=False)
        r = R.rank_average(fstat)
        prob_not = np.minimum(tail / ((n - r + 0.5) / n), 1)
        df2_shrunk = np.full(n, df2)
        out_ = prob_not < 1
        if out_.any():
            df2_shrunk[out_] = prob_not[out_] * n * df1
            o = R.order(tail)
            df2_shrunk[o] = np.maximum.accumulate(df2_shrunk[o])
        return dict(scale=s20, df2=df2, tail_p_value=tail, df2_shrunk=df2_shrunk)

    def fun(u):
        return np.log(zwvar / moments(u / (1 - u))[1])

    if nonrobust["df2"] == np.inf:
        nonrobust["df2_shrunk"] = np.full(n, nonrobust["df2"])
        return nonrobust
    rbx = nonrobust["df2"] / (1 + nonrobust["df2"])
    funval_low = fun(rbx)
    if funval_low >= 0:
        df2 = nonrobust["df2"]
    else:
        u = R.zeroin(fun, rbx, 1.0, funval_low, funval_inf, tol=1e-8)
        df2 = u / (1 - u)

    mom_mean, _ = moments(df2)
    ztc = ztrend + zwmean - mom_mean
    s20 = np.exp(ztc)
    fstat = np.exp(z - ztc)
    log_tail = R.pf(fstat, df1, df2, lower=False, log=True)
    tail = np.exp(log_tail)
    r = R.rank_average(fstat)
    log_prob_not = np.minimum(log_tail - (np.log(n - r + 0.5) - np.log(n)), 0)
    prob_not = np.exp(log_prob_not)
    prob_out = -np.expm1(log_prob_not)
    if (log_prob_not < 0).any():
        min_log_tail = log_tail.min()
        if min_log_tail == -np.inf:
            df2_outlier = 0.0
            df2_shrunk = prob_not * df2
        else:
            df2_outlier = np.log(0.5) / min_log_tail * df2
            new_log_tail = R.pf(fstat.max(), df1, df2_outlier, lower=False, log=True)
            df2_outlier = float(np.log(0.5) / new_log_tail * df2_outlier)
            df2_shrunk = prob_not * df2 + prob_out * df2_outlier
        df2_shrunk = _monotone_df2(df2_shrunk, log_tail)
    else:
        df2_outlier = df2
        df2_shrunk = np.full(n, df2)
    return dict(scale=s20, df2=float(df2), tail_p_value=tail, prob_outlier=prob_out,
                df2_outlier=df2_outlier, df2_shrunk=df2_shrunk)


def choose_lowess_span(n=1000, small_n=50, min_span=0.3, power=1 / 3):
    """limma::chooseLowessSpan."""
    return min(min_span + (1 - min_span) * (small_n / n) ** power, 1.0)


def fit_f_dist_unequal_df1(x, df1, covariate=None, span=None, robust=False, prior_weights=None):
    """limma::fitFDistUnequalDF1, maximum likelihood allowing df1 to vary between genes."""
    x = np.array(x, dtype=float)
    df1 = np.array(df1, dtype=float)
    n = x.size
    if df1.size == 1:
        df1 = np.full(n, df1.item())
    if df1.size != n:
        raise ValueError("x and df1 are different lengths")
    if np.isnan(df1).any():
        raise ValueError("NA df1 values")
    covariate = None if covariate is None else np.array(covariate, dtype=float)
    pw = None if prior_weights is None else np.array(prior_weights, dtype=float)

    if np.isnan(x).any():
        i = np.isnan(x)
        pw = (~i).astype(float) if pw is None else np.where(i, 0.0, pw)
        x[i] = 0
    if df1.min() < 0.01:
        i = df1 < 0.01
        pw = (~i).astype(float) if pw is None else np.where(i, 0.0, pw)
        df1[i] = 1

    informative = x > 0
    if pw is not None:
        informative &= pw != 0
    n_inf = int(informative.sum())
    if n_inf < 2:
        return dict(scale=np.nan, df2=np.nan)
    if n_inf == 2:
        covariate = None
        robust = False
        pw = None

    m = np.median(x[informative])
    xpos = np.maximum(x, 1e-12 * m)
    z = np.log(xpos)
    d1 = df1 / 2
    e = z + R.logmdigamma(d1)
    w = 1 / R.trigamma(d1)
    if pw is not None:
        w = w * pw
    if covariate is None:
        emean = np.sum(w * e) / np.sum(w)
    else:
        if span is None:
            span = choose_lowess_span(n, small_n=500)
        emean, _ = loess_fit(e, covariate, weights=w / R.quantile7(w, 0.75), min_weight=1e-8,
                             max_weight=1e2, span=span, iterations=1)

    d1x = d1 * xpos
    pwt = 1.0 if pw is None else pw
    def m2ll(par):
        d2 = par / (1 - par)
        d2s20 = d2 * np.exp(emean - R.logmdigamma(d2))
        return -2 * np.sum(pwt * (-(d1 + d2) * np.log1p(d1x / d2s20) - d1 * np.log(d2s20)
                                  + gammaln(d1 + d2) - gammaln(d2)))

    par = R.brent_fmin(m2ll, 0.5, 0.9998)
    d2 = par / (1 - par)
    s20 = np.exp(emean - R.logmdigamma(d2))
    if not robust:
        return dict(scale=s20, df2=2 * d2)

    df2 = 2 * d2
    fstat = x / s20
    right = R.pf(fstat, df1, df2, lower=False)
    left = 1 - right
    small = left < 0.001
    if small.any():
        left[small] = R.pf(fstat[small], df1[small], df2, lower=True)
    fdr = R.p_adjust(2 * np.minimum(left, right), "BH")
    fdr[fdr > 0.3] = 1
    if fdr.min() == 1:
        return dict(scale=s20, df2=df2)

    outpw = fit_f_dist_unequal_df1(x, df1, covariate, span=span, robust=False, prior_weights=fdr)
    s20, df2 = outpw["scale"], outpw["df2"]
    r = R.rank_average(fstat)
    prob_not = np.minimum(right / ((n - r + 0.5) / n), 1)
    if prob_not.min() == 1:
        return outpw
    i = int(np.argmin(right))
    if right[i] == 0:
        df2_outlier = 0.0
        df2_shrunk = prob_not * df2
    else:
        df2_outlier = np.log(0.5) / np.log(right[i]) * df2
        new_log = R.pf(fstat[i], df1[i], df2_outlier, lower=False, log=True)
        df2_outlier = float(np.log(0.5) / new_log * df2_outlier)
        df2_shrunk = prob_not * df2 + (1 - prob_not) * df2_outlier
    df2_shrunk = _monotone_df2(df2_shrunk, right)
    return dict(scale=s20, df2=df2, df2_outlier=df2_outlier, df2_shrunk=df2_shrunk)


def _squeeze(var, df, var_prior, df_prior):
    df_prior = np.asarray(df_prior, dtype=float)
    if np.isfinite(df_prior.max()):
        return (df * var + df_prior * var_prior) / (df + df_prior)
    n = var.size
    var_post = np.broadcast_to(np.asarray(var_prior, dtype=float), (n,)).copy()
    if df_prior.min() > 1e100:
        return var_post
    i = np.isfinite(np.broadcast_to(df_prior, (n,)))
    dfi = df[i] if np.size(df) > 1 else df
    dpi = np.broadcast_to(df_prior, (n,))[i]
    var_post[i] = (dfi * var[i] + dpi * var_post[i]) / (dfi + dpi)
    return var_post


def squeeze_var(var, df, covariate=None, span=None, robust=False, winsor_tail_p=(0.05, 0.1), legacy=None):
    """limma::squeezeVar. Returns dict(df_prior, var_prior, var_post)."""
    var = np.array(var, dtype=float)
    df = np.array(df, dtype=float)
    n = var.size
    if n == 0:
        raise ValueError("var is empty")
    if n < 3:
        return dict(var_post=var, var_prior=var, df_prior=0.0)
    if df.size > 1:
        var[df == 0] = 0
    if span is not None:
        legacy = False
    if legacy is None:
        dfp = df[df > 0]
        legacy = dfp.min() == dfp.max()
    if legacy:
        if robust:
            fit = fit_f_dist_robustly(var, df, covariate, winsor_tail_p)
            df_prior = fit["df2_shrunk"]
        else:
            fit = fit_f_dist(var, df, covariate)
            df_prior = fit["df2"]
    else:
        fit = fit_f_dist_unequal_df1(var, df, covariate, span=span, robust=robust)
        df_prior = fit.get("df2_shrunk", fit["df2"])
    if np.isnan(df_prior).any():
        raise ValueError("Could not estimate prior df")
    var_post = _squeeze(var, df, fit["scale"], df_prior)
    return dict(df_prior=df_prior, var_prior=fit["scale"], var_post=var_post)
