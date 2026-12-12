"""Ports of the R numerics limma relies on (stats, statmod, splines), in numpy/scipy."""

import math

import numpy as np
from scipy import special, stats
from scipy.interpolate import BSpline

EPS = np.finfo(float).eps


# ---------------------------------------------------------------- special functions

def logmdigamma(x):
    """statmod::logmdigamma, log(x) - digamma(x)."""
    return np.log(x) - special.digamma(x)


def trigamma(x):
    return special.polygamma(1, x)


def trigamma_inverse(x):
    """limma::trigammaInverse, solve trigamma(y) = x by Newton's method."""
    x = np.asarray(x, dtype=float)
    scalar = x.ndim == 0
    x = np.atleast_1d(x)
    y = np.full_like(x, np.nan)
    ok = ~np.isnan(x)
    y[ok & (x < 0)] = np.nan
    big = ok & (x > 1e7)
    small = ok & (x < 1e-6)
    y[big] = 1 / np.sqrt(x[big])
    y[small] = 1 / x[small]
    mid = ok & (x >= 0) & ~big & ~small
    if mid.any():
        xm = x[mid]
        ym = 0.5 + 1 / xm
        for _ in range(51):
            tri = trigamma(ym)
            dif = tri * (1 - tri / xm) / special.polygamma(2, ym)
            ym = ym + dif
            if np.max(-dif / ym) < 1e-8:
                break
        y[mid] = ym
    return y[0] if scalar else y


# ---------------------------------------------------------------- distributions

def pt(q, df, lower=True, log=False):
    """R pt(), including its normal approximation for df > 4e5."""
    q, df = np.broadcast_arrays(np.asarray(q, float), np.asarray(df, float))
    big = ~(df <= 4e5)
    dfs = np.where(big, 1.0, df)
    z = q.copy()
    val = 1 / (4 * df[big])
    z[big] = q[big] * (1 - val) / np.sqrt(1 + q[big] ** 2 * 2 * val)
    if log:
        exact = stats.t.logcdf(q, dfs) if lower else stats.t.logsf(q, dfs)
        approx = stats.norm.logcdf(z) if lower else stats.norm.logsf(z)
    else:
        exact = stats.t.cdf(q, dfs) if lower else stats.t.sf(q, dfs)
        approx = stats.norm.cdf(z) if lower else stats.norm.sf(z)
    return np.where(big, approx, exact)


def qt(p, df, lower=True, log=False):
    p, df = np.broadcast_arrays(np.asarray(p, float), np.asarray(df, float))
    fin = np.isfinite(df)
    dfs = np.where(fin, df, 1.0)
    if log:
        out = np.where(fin, stats.t.ppf(np.exp(p), dfs) if lower else stats.t.isf(np.exp(p), dfs),
                       stats.norm.ppf(np.exp(p)) if lower else stats.norm.isf(np.exp(p)))
    else:
        out = np.where(fin, stats.t.ppf(p, dfs) if lower else stats.t.isf(p, dfs),
                       stats.norm.ppf(p) if lower else stats.norm.isf(p))
    return out


def pf(q, df1, df2, lower=True, log=False):
    q, df1, df2 = np.broadcast_arrays(np.asarray(q, float), np.asarray(df1, float), np.asarray(df2, float))
    fin = np.isfinite(df2)
    d2 = np.where(fin, df2, 1.0)
    if lower:
        fF, fC = (stats.f.logcdf, stats.chi2.logcdf) if log else (stats.f.cdf, stats.chi2.cdf)
    else:
        fF, fC = (stats.f.logsf, stats.chi2.logsf) if log else (stats.f.sf, stats.chi2.sf)
    return np.where(fin, fF(q, df1, d2), fC(q * df1, df1))


def qf(p, df1, df2, lower=True, log=False):
    p, df1, df2 = np.broadcast_arrays(np.asarray(p, float), np.asarray(df1, float), np.asarray(df2, float))
    if log:
        p = np.exp(p)
    fin = np.isfinite(df2)
    d2 = np.where(fin, df2, 1.0)
    if lower:
        return np.where(fin, stats.f.ppf(p, df1, d2), stats.chi2.ppf(p, df1) / df1)
    return np.where(fin, stats.f.isf(p, df1, d2), stats.chi2.isf(p, df1) / df1)


def df_density(x, df1, df2):
    if np.isfinite(df2):
        return stats.f.pdf(x, df1, df2)
    return df1 * stats.chi2.pdf(x * df1, df1)


def pchisq(q, df, lower=True):
    return stats.chi2.cdf(q, df) if lower else stats.chi2.sf(q, df)


def gauss_quad_uniform(n):
    """statmod::gauss.quad.prob(n, dist="uniform"): nodes and weights on [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


# ---------------------------------------------------------------- sorting and summaries

def order(x, decreasing=False):
    """R order(): stable, NaN last."""
    x = np.asarray(x, dtype=float)
    key = -x if decreasing else x
    key = np.where(np.isnan(key), np.inf, key)
    o = np.argsort(key, kind="stable")
    nan = np.isnan(x[o])
    return np.concatenate([o[~nan], o[nan]])


def rank_average(x):
    return stats.rankdata(x, method="average")


def mean_trim(x, trim):
    """R mean(x, trim=trim)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if trim > 0 and n:
        if trim >= 0.5:
            return float(np.median(x))
        lo = int(math.floor(n * trim))
        x = np.sort(x)[lo:n - lo]
    return float(np.mean(x))


def quantile7(x, probs):
    return np.quantile(np.asarray(x, dtype=float), probs)


def p_adjust(p, method="BH"):
    """stats::p.adjust, NaN kept as NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    n = q.size
    if n == 0 or method == "none":
        out[ok] = q
        return out
    i = np.arange(1, n + 1)
    if method == "bonferroni":
        r = np.minimum(n * q, 1)
    elif method == "holm":
        o = order(q)
        r = np.empty(n)
        r[o] = np.minimum(np.maximum.accumulate((n - i + 1) * q[o]), 1)
    elif method == "hochberg":
        o = order(q, decreasing=True)
        r = np.empty(n)
        r[o] = np.minimum(np.minimum.accumulate((n - i[::-1] + 1) * q[o]), 1)
    elif method in ("BH", "fdr", "BY"):
        o = order(q, decreasing=True)
        c = np.sum(1 / i) if method == "BY" else 1.0
        r = np.empty(n)
        r[o] = np.minimum(np.minimum.accumulate(c * n / i[::-1] * q[o]), 1)
    else:
        raise ValueError(f"unsupported adjust method {method}")
    out[ok] = r
    return out


def approx_rule2_mean(x, y, xout):
    """stats::approx(x, y, xout, rule=2, ties=mean)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    ux, inv = np.unique(x, return_inverse=True)
    uy = np.bincount(inv, weights=y) / np.bincount(inv)
    if ux.size == 1:
        return np.full(np.shape(xout), uy[0])
    return np.interp(xout, ux, uy)


# ---------------------------------------------------------------- optimisers

def brent_fmin(f, ax, bx, tol=EPS ** 0.25):
    """R optimize() / Brent_fmin, step for step."""
    c = (3.0 - math.sqrt(5.0)) * 0.5
    eps = math.sqrt(EPS)
    a, b = ax, bx
    v = w = x = a + c * (b - a)
    d = e = 0.0
    fx = fv = fw = f(x)
    tol3 = tol / 3.0
    while True:
        xm = (a + b) * 0.5
        tol1 = eps * abs(x) + tol3
        t2 = tol1 * 2.0
        if abs(x - xm) <= t2 - (b - a) * 0.5:
            break
        p = q = r = 0.0
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.0
            if q > 0.0:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(q * 0.5 * r) or p <= q * (a - x) or p >= q * (b - x):
            e = (b - x) if x < xm else (a - x)
            d = c * e
        else:
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:
                d = tol1 if x < xm else -tol1
        if abs(d) >= tol1:
            u = x + d
        elif d > 0.0:
            u = x + tol1
        else:
            u = x - tol1
        fu = f(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x


def zeroin(f, a, b, fa, fb, tol, maxit=1000):
    """R uniroot() / R_zeroin2, step for step."""
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    c, fc = a, fa
    tol_half = tol / 2
    for _ in range(maxit + 1):
        prev_step = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        new_step = (c - b) / 2
        tol_act = 2 * EPS * abs(b) + tol_half
        if fb == 0.0 or abs(new_step) <= tol_act:
            return b
        if abs(prev_step) >= tol_act and abs(fa) > abs(fb):
            cb = c - b
            if a == c:
                t1 = fb / fa
                p = cb * t1
                q = 1.0 - t1
            else:
                q = fa / fc
                t1 = fb / fc
                t2 = fb / fa
                p = t2 * (cb * q * (q - t1) - (b - a) * (t1 - 1.0))
                q = (q - 1.0) * (t1 - 1.0) * (t2 - 1.0)
            if p > 0.0:
                q = -q
            else:
                p = -p
            if p < (0.75 * cb * q - abs(tol_act * q) / 2) and p < abs(prev_step * q / 2):
                new_step = p / q
        if abs(new_step) < tol_act:
            new_step = tol_act if new_step > 0.0 else -tol_act
        a, fa = b, fb
        b += new_step
        fb = f(b)
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c, fc = a, fa
    return b


# ---------------------------------------------------------------- natural splines

class NaturalSpline:
    """Basis spanning the same space as splines::ns(x, df, intercept=TRUE).

    Only the column space matters to limma (fitted values and residual
    variance), so the basis is any orthonormal null-space parametrisation of
    the boundary second-derivative constraints rather than ns()'s Householder one.
    """

    def __init__(self, x, df):
        x = np.asarray(x, dtype=float)
        self.boundary = np.array([x.min(), x.max()])
        nik = df - 2
        knots = np.quantile(x, np.linspace(0, 1, nik + 2)[1:-1]) if nik > 0 else np.array([])
        lo, hi = self.boundary
        if knots.size and np.any(knots == lo):
            knots[knots == lo] += (knots[knots > lo].min() - lo) / 8
        if knots.size and np.any(knots == hi):
            knots[knots == hi] -= (hi - knots[knots < hi].max()) / 8
        self.t = np.sort(np.concatenate([np.repeat(self.boundary, 4), knots]))
        self.nb = self.t.size - 4
        const = self._deriv(self.boundary, 2)
        _, _, vt = np.linalg.svd(const)
        self.null = vt[2:].T

    def _deriv(self, x, nu):
        out = np.empty((np.size(x), self.nb))
        for j in range(self.nb):
            cj = np.zeros(self.nb)
            cj[j] = 1
            s = BSpline(self.t, cj, 3, extrapolate=False)
            out[:, j] = (s.derivative(nu) if nu else s)(x)
        return np.nan_to_num(out)

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        lo, hi = self.boundary
        inside = (x >= lo) & (x <= hi)
        basis = np.zeros((x.size, self.nb))
        basis[inside] = BSpline.design_matrix(x[inside], self.t, 3).toarray()
        for piv, m in ((lo, x < lo), (hi, x > hi)):
            if m.any():
                v0 = BSpline.design_matrix(np.array([piv]), self.t, 3).toarray()[0]
                v1 = self._deriv(np.array([piv]), 1)[0]
                basis[m] = v0[None] + (x[m] - piv)[:, None] * v1[None]
        return basis @ self.null
