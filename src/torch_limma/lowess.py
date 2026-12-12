"""Ports of R's lowess() (clowess), limma's weightedLowess() and loessFit()."""

import numpy as np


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


def lowess(x, y, f=2 / 3, iter=3, delta=None):
    """R stats::lowess. Returns (sorted x, fitted y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    if delta is None:
        delta = 0.01 * (x[-1] - x[0])
    return x, clowess(x, y, f, iter, delta)


def clowess(x, y, f, nsteps, delta):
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

    limits = []
    for cur in seeds:
        # Window grows towards the nearer neighbour (right on ties) until the
        # prior weight reaches spanweight.
        dl = x[cur] - x[cur - 1::-1] if cur > 0 else np.empty(0)
        dr = x[cur + 1:] - x[cur]
        dist = np.concatenate([dr, dl])
        side = np.concatenate([np.zeros(dr.size), np.ones(dl.size)])
        idx = np.concatenate([np.arange(cur + 1, n), np.arange(cur - 1, -1, -1)])
        oo = np.lexsort((side, dist))
        dist, idx = dist[oo], idx[oo]
        curw = w[cur] + np.concatenate([[0.0], np.cumsum(w[idx])])
        k = np.nonzero(curw >= spanweight)[0]
        k = k[0] if k.size else idx.size
        taken = idx[:k]
        left = min(cur, taken.min()) if k else cur
        right = max(cur, taken.max()) if k else cur
        mdist = dist[:k].max() if k else 0.0
        while left > 0 and x[left] == x[left - 1]:
            left -= 1
        while right < n - 1 and x[right] == x[right + 1]:
            right += 1
        limits.append((left, right, mdist))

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
