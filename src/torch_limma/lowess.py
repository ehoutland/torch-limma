"""Ports of R's lowess() (clowess), limma's weightedLowess() and loessFit()."""

import numpy as np
import torch


def lowess(x, y, f=2 / 3, iter=3, delta=None):
    """R stats::lowess. Returns (sorted x, fitted y), as tensors if x is a tensor
    (computed on its device), otherwise as numpy arrays."""
    is_tensor = isinstance(x, torch.Tensor)
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64, device=x.device)
    o = torch.as_tensor(np.argsort(x.cpu().numpy(), kind="stable"), device=x.device)
    x, y = x[o], y[o]
    if delta is None:
        delta = 0.01 * float(x[-1] - x[0])
    if x.device.type == "cpu":
        # a loop over the fitted points touches each window once; on CPU that beats the
        # padded, vectorised form, which pays for its many full-size passes
        ys = torch.as_tensor(_clowess_loop(x.numpy(), y.numpy(), f, iter, delta))
    else:
        ys = clowess(x, y, f, iter, delta)
    return (x, ys) if is_tensor else (x.cpu().numpy(), ys.cpu().numpy())


def _lowest(x, y, n, xs, nleft, nright, userw, rw):
    """R clowess helper; indices are 0-based. Returns (ys, ok)."""
    rng = x[n - 1] - x[0]
    h = max(xs - x[nleft], x[nright] - xs)
    h9 = 0.999 * h
    h1 = 0.001 * h
    r = np.abs(x[nleft:] - xs)
    stop = np.nonzero((r > h9) & (x[nleft:] > xs))[0]
    nrt = nleft + (stop[0] if stop.size else n - nleft)
    r = r[:nrt - nleft]
    w = np.where(r <= h1, 1.0, (1.0 - (r / h) ** 3) ** 3)
    w = np.where(r <= h9, w, 0.0)
    if userw:
        w = w * rw[nleft:nrt]
    a = w.sum()
    if a <= 0.0:
        return 0.0, False
    w = w / a
    xx = x[nleft:nrt]
    if h > 0.0:
        a = np.sum(w * xx)
        b = xs - a
        c = np.sum(w * (xx - a) ** 2)
        if np.sqrt(c) > 0.001 * rng:
            b /= c
            w = w * (b * (xx - a) + 1.0)
    return float(np.sum(w * y[nleft:nrt])), True


def _clowess_loop(x, y, f, nsteps, delta):
    n = x.size
    ys = np.empty(n)
    if n < 2:
        ys[0] = y[0]
        return ys
    ns = max(2, min(n, int(f * n + 1e-7)))
    rw = np.ones(n)
    for it in range(1, nsteps + 2):
        nleft, nright, last, i = 0, ns - 1, -1, 0
        while True:
            if nright < n - 1:
                if x[i] - x[nleft] > x[nright + 1] - x[i]:
                    nleft += 1
                    nright += 1
                    continue
            ys[i], ok = _lowest(x, y, n, x[i], nleft, nright, it > 1, rw)
            if not ok:
                ys[i] = y[i]
            if last < i - 1:
                denom = x[i] - x[last]
                j = np.arange(last + 1, i)
                alpha = (x[j] - x[last]) / denom
                ys[j] = alpha * ys[i] + (1.0 - alpha) * ys[last]
            last = i
            cut = x[last] + delta
            i = last + 1
            while i < n:
                if x[i] > cut:
                    break
                if x[i] == x[last]:
                    ys[i] = ys[last]
                    last = i
                i += 1
            i = max(last + 1, i - 1)
            if last >= n - 1:
                break
        res = y - ys
        sc = np.sum(np.abs(res)) / n
        if it > nsteps:
            break
        ar = np.abs(res)
        m1 = n // 2
        srt = np.sort(ar)
        cmad = 3.0 * (srt[m1] + srt[n - m1 - 1]) if n % 2 == 0 else 6.0 * srt[m1]
        if cmad < 1e-7 * sc:
            break
        c9, c1 = 0.999 * cmad, 0.001 * cmad
        rw = np.where(ar <= c1, 1.0, np.where(ar <= c9, (1.0 - (ar / cmad) ** 2) ** 2, 0.0))
    return ys


def _anchors(xc, ns, delta):
    """Points where clowess fits (C's skip-ahead by delta), the end of each anchor's tie
    run, and the C sliding window's left end for each anchor (0-based)."""
    n = xc.size
    anchors, tie_end = [], []
    i = 0
    while True:
        anchors.append(i)
        j = int(np.searchsorted(xc, xc[i] + delta, side="right"))
        last = int(np.searchsorted(xc, xc[i], side="right")) - 1
        tie_end.append(last)
        i = max(last + 1, j - 1)
        if last >= n - 1:
            break
    a = np.array(anchors)
    # C moves the window right while x[i] - x[nleft] > x[nright + 1] - x[i]; the
    # predicate is monotone in nleft, so binary-search its first failure
    lo = np.zeros(a.size, dtype=np.int64)
    hi = np.full(a.size, n - ns, dtype=np.int64)
    xi = xc[a]
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        move = (xi - xc[mid]) > (xc[np.minimum(mid + ns, n - 1)] - xi)
        lo = np.where((lo < hi) & move, mid + 1, lo)
        hi = np.where((lo < hi) & ~move, mid, hi)
    return a, np.array(tie_end), lo


def clowess(x, y, f, nsteps, delta, chunk=None):
    """R's clowess on sorted x, vectorised over the fitted points.

    The fitted points and their neighbourhoods depend only on x and delta, so they
    are found once; each robustness iteration then makes all local fits at once and
    interpolates in between, with the C code's arithmetic.
    """
    n = x.shape[0]
    if n < 2:
        return y.clone()
    dev = x.device
    xc = x.cpu().numpy()
    ns = max(2, min(n, int(f * n + 1e-7)))
    a, tie_end, nl = _anchors(xc, ns, delta)
    nr = nl + ns - 1
    xs = xc[a]
    h = np.maximum(xs - xc[nl], xc[nr] - xs)
    h9 = 0.999 * h
    # window end (exclusive): first j >= nleft with |x_j - xs| > h9 and x_j > xs
    nrt = np.maximum(np.searchsorted(xc, xs + h9, side="right"), nl)
    for _ in range(3):  # settle rounding at the boundary with C's comparison
        back = (nrt > nl) & (np.abs(xc[np.maximum(nrt - 1, 0)] - xs) > h9) & (xc[np.maximum(nrt - 1, 0)] > xs)
        nrt = np.where(back, nrt - 1, nrt)
        fwd = (nrt < n) & ~((np.abs(xc[np.minimum(nrt, n - 1)] - xs) > h9) & (xc[np.minimum(nrt, n - 1)] > xs))
        nrt = np.where(fwd, nrt + 1, nrt)
    rng = float(xc[-1] - xc[0])
    T = lambda v: torch.as_tensor(v, device=dev)  # noqa: E731
    a_t, nl_t, nrt_t, xs_t, h_t = T(a), T(nl), T(nrt), T(xs), T(h)
    width = int((nrt - nl).max())
    if chunk is None:
        chunk = max(1, int(2e7 // max(width, 1)))
    offs = torch.arange(width, device=dev)
    # interpolation of the points between consecutive anchors (C: alpha * ys[i] + (1 - alpha) * ys[last])
    prev_last = np.concatenate([[-1], tie_end[:-1]])
    between = [np.arange(pl + 1, i) for pl, i in zip(prev_last, a)]
    seg_j = T(np.concatenate(between).astype(np.int64)) if between else T(np.zeros(0, dtype=np.int64))
    seg_k = T(np.concatenate([np.full(len(b), k) for k, b in enumerate(between)]).astype(np.int64))
    ties = [np.arange(i + 1, te + 1) for i, te in zip(a, tie_end)]
    tie_j = T(np.concatenate(ties).astype(np.int64))
    tie_k = T(np.concatenate([np.full(len(t), k) for k, t in enumerate(ties)]).astype(np.int64))
    rw = torch.ones_like(y)
    ys = torch.empty_like(y)
    for it in range(1, nsteps + 2):
        fit = torch.empty(a.size, dtype=y.dtype, device=dev)
        for c0 in range(0, a.size, chunk):
            sl = slice(c0, c0 + chunk)
            idx = nl_t[sl, None] + offs[None, :]
            inwin = idx < nrt_t[sl, None]
            idx = idx.clamp(max=n - 1)
            xx = x[idx]
            r = (xx - xs_t[sl, None]).abs()
            hh = h_t[sl, None]
            w = torch.where(r <= 0.001 * hh, torch.ones_like(r), (1 - (r / hh) ** 3) ** 3)
            w = torch.where(inwin & (r <= 0.999 * hh), w, torch.zeros_like(w))
            if it > 1:
                w = w * rw[idx]
            tot = w.sum(1)
            ok = tot > 0
            w = w / torch.where(ok, tot, torch.ones_like(tot))[:, None]
            m = (w * xx).sum(1)
            b = xs_t[sl] - m
            cc = (w * (xx - m[:, None]) ** 2).sum(1)
            lin = (hh[:, 0] > 0) & (cc.sqrt() > 0.001 * rng)
            bb = b / torch.where(lin, cc, torch.ones_like(cc))
            w = torch.where(lin[:, None], w * (bb[:, None] * (xx - m[:, None]) + 1), w)
            val = (w * y[idx]).sum(1)
            fit[sl] = torch.where(ok, val, y[a_t[sl]])
        ys[a_t] = fit
        if seg_j.numel():
            prev = (seg_k - 1).clamp(min=0)
            last_x = x[T(tie_end)[prev]]
            last_y = fit[prev]
            alpha = (x[seg_j] - last_x) / (x[a_t[seg_k]] - last_x)
            ys[seg_j] = alpha * fit[seg_k] + (1 - alpha) * last_y
        if tie_j.numel():
            ys[tie_j] = fit[tie_k]
        res = y - ys
        sc = res.abs().sum() / n
        if it > nsteps:
            break
        ar = res.abs()
        srt = torch.sort(ar).values
        m1 = n // 2
        cmad = 3.0 * (srt[m1] + srt[n - m1 - 1]) if n % 2 == 0 else 6.0 * srt[m1]
        if cmad < 1e-7 * sc:
            break
        rw = torch.where(ar <= 0.001 * cmad, torch.ones_like(ar),
                         torch.where(ar <= 0.999 * cmad, (1 - (ar / cmad) ** 2) ** 2, torch.zeros_like(ar)))
    return ys


_THRESHOLD = 1e-7


def weighted_lowess(x, y, weights=None, span=0.3, iterations=4, npts=200):
    """limma::weightedLowess (output.style="loess"). Returns (fitted, robustness weights)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    w0 = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    o = np.argsort(x, kind="stable")
    xs, ysrt, ws = x[o], y[o], w0[o]
    npts = int(npts + 0.5)
    if npts >= n:
        delta = 0.0
    else:
        dx = np.sort(np.diff(xs))
        cumrange = np.cumsum(dx)
        nc = np.arange(npts)
        delta = np.min(cumrange[dx.size - nc - 1] / (npts - nc))
    fit, rob = _weighted_lowess_sorted(xs, ysrt, ws, span, iterations, delta)
    fitted = np.empty(n)
    robust = np.empty(n)
    fitted[o] = fit
    robust[o] = rob
    return fitted, robust


def _bisect(pred, lo, hi):
    """Per element, the first index in [lo, hi] where the monotone pred holds (hi + 1 if none)."""
    lo, hi = lo.copy(), hi + 1
    while True:
        act = lo < hi
        if not act.any():
            return lo
        mid = (lo + hi) // 2
        p = pred(np.minimum(mid, hi - 1)) & act
        hi = np.where(p, mid, hi)
        lo = np.where(act & ~p, mid + 1, lo)


def _window_limits(x, w, seeds, spanweight):
    """Window (left, right, max distance) per seed, as C weightedLowess grows it: one point at a time
    towards the nearer neighbour (right on ties) until the weight reaches spanweight, then over x ties.
    Exact distances are compared, so ties match the C code."""
    n = x.size
    cw = np.concatenate([[0.0], np.cumsum(w)])
    xc = x[seeds]
    last = np.full(seeds.size, n - 1)
    zero = np.zeros(seeds.size, dtype=np.int64)

    def hi_le(d):  # last j >= seed with x[j] - xc <= d
        return _bisect(lambda j: x[j] - xc > d, seeds, last) - 1

    def lo_le(d):  # first j <= seed with xc - x[j] <= d
        return _bisect(lambda j: xc - x[j] <= d, zero, seeds)

    def lo_lt(d):  # first j <= seed with xc - x[j] < d
        return _bisect(lambda j: xc - x[j] < d, zero, seeds)

    def wle(d):
        return cw[hi_le(d) + 1] - cw[lo_le(d)]

    # Smallest candidate distance on each side whose closed window reaches spanweight
    jr = _bisect(lambda j: wle(x[j] - xc) >= spanweight, seeds + 1, last)
    jl = _bisect(lambda j: wle(xc - x[j]) < spanweight, zero, seeds - 1) - 1  # last left j that reaches it
    inf = np.inf
    dr = np.where(jr <= last, x[np.minimum(jr, n - 1)] - xc, inf)
    dl = np.where(jl >= 0, xc - x[np.maximum(jl, 0)], inf)
    d = np.minimum(dr, dl)
    d = np.where(wle(np.zeros(seeds.size)) >= spanweight, 0.0, d)

    full = ~np.isfinite(d)
    dd = np.where(full, 0.0, d)
    right = hi_le(dd)
    # Left ties at distance d are taken only if the right side at d did not finish the window
    with_left = cw[right + 1] - cw[lo_lt(dd)] < spanweight
    left = np.where(with_left, lo_le(dd), lo_lt(dd))
    # d == 0: the seed's own tie run
    left = np.where(dd == 0, lo_le(dd), left)
    left = np.where(full, 0, left)
    right = np.where(full, n - 1, right)
    mdist = np.where(full, np.maximum(x[-1] - xc, xc - x[0]), dd)
    return list(zip(left.tolist(), right.tolist(), mdist.tolist()))


def _weighted_lowess_sorted(x, y, w, span, niter, delta):
    n = x.size
    total = np.sum(w)
    spanweight = total * span
    subrange = (x[-1] - x[0]) / n

    seeds = [0]
    last = 0
    for pt in range(1, n - 1):
        if x[pt] - x[last] > delta:
            seeds.append(pt)
            last = pt
    seeds.append(n - 1)

    limits = _window_limits(x, w, np.array(seeds), spanweight)

    robust = np.ones(n)
    fitted = np.empty(n)
    for _ in range(niter):
        last = -1
        for cur, (left, right, dist) in zip(seeds, limits):
            sl = slice(left, right + 1)
            if dist < _THRESHOLD:
                ww = w[sl] * robust[sl]
                val = np.sum(y[sl] * ww) / np.sum(ww)
            else:
                ww = (1 - (np.abs(x[cur] - x[sl]) / dist) ** 3) ** 3 * w[sl] * robust[sl]
                sw = np.sum(ww)
                xm = np.sum(ww * x[sl]) / sw
                ym = np.sum(ww * y[sl]) / sw
                dxv = x[sl] - xm
                var = np.sum(dxv * dxv * ww)
                if var < _THRESHOLD:
                    val = ym
                else:
                    slope = np.sum(dxv * (y[sl] - ym) * ww) / var
                    val = slope * x[cur] + (ym - slope * xm)
            fitted[cur] = val
            if last >= 0 and cur - last > 1:
                current = x[cur] - x[last]
                between = np.arange(last + 1, cur)
                if current > _THRESHOLD * subrange:
                    slope = (fitted[cur] - fitted[last]) / current
                    fitted[between] = slope * x[between] + (fitted[cur] - slope * x[cur])
                else:
                    fitted[between] = 0.5 * (fitted[cur] + fitted[last])
            last = cur
        ar = np.abs(y - fitted)
        scale = np.sum(ar) / n
        ror = np.argsort(ar, kind="stable")
        srt = ar[ror]
        cw = np.cumsum(w[ror])
        half = total / 2
        k = np.nonzero(cw >= half)[0][0]
        cmad = 3 * (srt[k] + srt[k + 1]) if cw[k] == half else 6 * srt[k]
        if cmad <= _THRESHOLD * scale:
            break
        robust = np.where(ar < cmad, (1 - (ar / cmad) ** 2) ** 2, 0.0)
    return fitted, robust


def loess_fit(y, x, weights=None, span=0.3, iterations=4, min_weight=1e-5, max_weight=1e5):
    """limma::loessFit (method="weightedLowess"). Returns (fitted, residuals)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = y.size
    fitted = np.full(n, np.nan)
    resid = np.full(n, np.nan)
    obs = np.isfinite(y) & np.isfinite(x)
    xo, yo = x[obs], y[obs]
    nobs = yo.size
    if nobs == 0:
        return fitted, resid
    if span < 1 / nobs:
        fitted[obs] = yo
        resid[obs] = 0
        return fitted, resid
    min_weight = max(min_weight, 0)
    if weights is not None:
        wo = np.asarray(weights, dtype=float)[obs]
        wo = np.clip(np.nan_to_num(wo, nan=0.0), min_weight, max_weight)
        if wo.max() - wo.min() < 1e-15:
            weights = None
    if weights is None:
        o = np.argsort(xo, kind="stable")
        _, ly = lowess(xo, yo, f=span, iter=iterations - 1)
        fo = np.empty(nobs)
        fo[o] = ly
        fitted[obs] = fo
        resid[obs] = yo - fo
        return fitted, resid
    nwobs = nobs if min_weight > 0 else int(np.sum(wo > 0))
    if nwobs < 4 + 1 / span:
        if nwobs == 1:
            fo = np.full(nobs, yo[wo > 0][0])
        else:
            X = np.column_stack([np.ones(nobs), xo]) * np.sqrt(wo)[:, None]
            beta = np.linalg.lstsq(X, yo * np.sqrt(wo), rcond=None)[0]
            fo = beta[0] + beta[1] * xo
        fitted[obs] = fo
        resid[obs] = yo - fo
        return fitted, resid
    fo, _ = weighted_lowess(xo, yo, weights=wo, span=span, iterations=iterations, npts=200)
    fitted[obs] = fo
    resid[obs] = yo - fo
    return fitted, resid
