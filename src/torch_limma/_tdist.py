"""t and F tail probabilities for per-gene statistics, on the tensors' device.

CPU tensors go through scipy (fast and accurate there). Other devices use a
torch regularized incomplete beta: the modified Lentz continued fraction with
R's lbeta (Stirling remainder for large arguments), so values stay on the GPU.
Both follow R's pt() in switching to its normal approximation for df > 4e5.
"""

import math

import numpy as np
import torch

from . import _rstats as R

_TINY = 1e-300
_EPS = 1e-16
_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def _lgammacor(x):
    """R's lgammacor: lgamma(x) - Stirling approximation, for x >= 10."""
    xi = 1 / x
    x2 = xi * xi
    return xi * (1 / 12 + x2 * (-1 / 360 + x2 * (1 / 1260 + x2 * (-1 / 1680 + x2 * (
        1 / 1188 + x2 * (-691 / 360360 + x2 * (1 / 156 + x2 * (-3617 / 122400))))))))


def lbeta(a, b):
    """log Beta(a, b) as in R's lbeta."""
    p = torch.minimum(a, b)
    q = torch.maximum(a, b)
    pq = p + q
    both = (p >= 10)
    one = (p < 10) & (q >= 10)
    ps, qs = p.clamp(min=10), q.clamp(min=10)
    corr_both = _lgammacor(ps) + _lgammacor(qs) - _lgammacor(ps + qs)
    v_both = (math.log(math.sqrt(2 * math.pi)) - 0.5 * torch.log(qs) + corr_both
              + (ps - 0.5) * torch.log(ps / (ps + qs)) + qs * torch.log1p(-ps / (ps + qs)))
    corr_one = _lgammacor(qs) - _lgammacor(p + qs)
    v_one = torch.lgamma(p) + corr_one + p - p * torch.log(p + qs) + (qs - 0.5) * torch.log1p(-p / (p + qs))
    v_small = torch.lgamma(p) + torch.lgamma(q) - torch.lgamma(pq)
    return torch.where(both, v_both, torch.where(one, v_one, v_small))


def _betacf(a, b, x, max_iter=5000):
    qab, qap, qam = a + b, a + 1, a - 1
    c = torch.ones_like(x)
    d = 1 - qab * x / qap
    d = torch.where(d.abs() < _TINY, torch.full_like(d, _TINY), d)
    d = 1 / d
    h = d.clone()
    active = torch.ones_like(x, dtype=torch.bool)
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = torch.where(d.abs() < _TINY, torch.full_like(d, _TINY), d)
        c = 1 + aa / c
        c = torch.where(c.abs() < _TINY, torch.full_like(c, _TINY), c)
        d = 1 / d
        h = torch.where(active, h * d * c, h)
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = torch.where(d.abs() < _TINY, torch.full_like(d, _TINY), d)
        c = 1 + aa / c
        c = torch.where(c.abs() < _TINY, torch.full_like(c, _TINY), c)
        d = 1 / d
        delta = d * c
        h = torch.where(active, h * delta, h)
        active = active & ((delta - 1).abs() > _EPS)
        if m % 8 == 0 and not bool(active.any()):
            return h
    raise RuntimeError("incomplete beta continued fraction did not converge")


def log_betainc_pair(a, b, x, y):
    """log I_x(a, b) and log(1 - I_x(a, b)), with y = 1 - x supplied accurately."""
    direct = x < (a + 1) / (a + b + 2)
    # Evaluate the continued fraction on the side where it converges fast
    aa = torch.where(direct, a, b)
    bb = torch.where(direct, b, a)
    xx = torch.where(direct, x, y)
    yy = torch.where(direct, y, x)
    h = _betacf(aa, bb, xx)
    # log of a probability near 1 via log1p of its complement
    log_xx = torch.where(xx > 0.5, torch.log1p(-yy), torch.log(xx))
    log_yy = torch.where(yy > 0.5, torch.log1p(-xx), torch.log(yy))
    log_i = aa * log_xx + bb * log_yy - lbeta(aa, bb) + torch.log(h) - torch.log(aa)
    log_c = torch.log1p(-torch.exp(log_i))
    lower = torch.where(direct, log_i, log_c)
    upper = torch.where(direct, log_c, log_i)
    zero_x = x <= 0
    one_x = y <= 0
    lower = torch.where(zero_x, torch.full_like(lower, -math.inf), torch.where(one_x, torch.zeros_like(lower), lower))
    upper = torch.where(zero_x, torch.zeros_like(upper), torch.where(one_x, torch.full_like(upper, -math.inf), upper))
    return lower, upper


def _pt_upper_log_torch(t, df):
    t, df = torch.broadcast_tensors(t, df)
    t2 = t * t
    x = df / (df + t2)
    y = t2 / (df + t2)
    log_lower, _ = log_betainc_pair(df / 2, torch.full_like(df, 0.5), x, y)
    log_tail = log_lower - math.log(2)  # log P(T > |t|)
    # R: for df > 4e5 use the normal approximation (Abramowitz & Stegun 26.7.8)
    val = 1 / (4 * df)
    z = t.abs() * (1 - val) / torch.sqrt(1 + t2 * 2 * val)
    log_tail = torch.where(df > 4e5, torch.special.log_ndtr(-z), log_tail)
    out = torch.where(t >= 0, log_tail, torch.log1p(-torch.exp(log_tail)))
    return torch.where(torch.isnan(t) | torch.isnan(df), torch.full_like(out, math.nan), out)


def _pf_upper_torch(f, df1, df2):
    f, df1, df2 = torch.broadcast_tensors(f, df1, df2)
    fin = torch.isfinite(df2)
    d2 = torch.where(fin, df2, torch.ones_like(df2))
    x = d2 / (d2 + df1 * f)
    y = df1 * f / (d2 + df1 * f)
    log_lower, _ = log_betainc_pair(d2 / 2, df1 / 2, x, y)
    chi = torch.special.gammaincc(df1 / 2, df1 * f / 2)
    out = torch.where(fin, torch.exp(log_lower), chi)
    return torch.where(torch.isnan(f), torch.full_like(out, math.nan), out)


def _cpu(fn, *args):
    like = args[0]
    out = fn(*(a.detach().cpu().numpy() for a in torch.broadcast_tensors(*args)))
    return torch.as_tensor(np.asarray(out, dtype=float), dtype=like.dtype, device=like.device)


def pt_upper_log(t, df):
    """log P(T > t), R pt(t, df, lower=FALSE, log=TRUE)."""
    if t.device.type == "cpu":
        return _cpu(lambda a, b: R.pt(a, b, lower=False, log=True), t, df)
    return _pt_upper_log_torch(t, df)


def pt_two_sided(t, df):
    """2 * pt(-|t|, df), limma's two-sided p-values."""
    if t.device.type == "cpu":
        return _cpu(lambda a, b: 2 * R.pt(-np.abs(a), b), t, df)
    return torch.exp(_pt_upper_log_torch(t.abs(), df) + math.log(2)).clamp(max=1)


def pf_upper(f, df1, df2):
    """pf(f, df1, df2, lower=FALSE); df2 may be infinite (chi-square limit)."""
    if f.device.type == "cpu":
        return _cpu(lambda a, b, c: R.pf(a, b, c, lower=False), f, df1, df2)
    return _pf_upper_torch(f, df1, df2)
