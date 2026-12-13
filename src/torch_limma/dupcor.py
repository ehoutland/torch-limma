"""Intra-block correlation by REML (limma::duplicateCorrelation)."""

import math

import numpy as np
import torch

from ._qr import chol_keep, qr_fit
from ._rstats import mean_trim
from .lmfit import DTYPE, as_matrix_weights, as_tensor


def block_indices(block):
    """as.integer(factor(block)) - 1: sorted unique labels mapped to 0..B-1."""
    labels = list(block)
    levels = sorted(set(labels))
    pos = {v: i for i, v in enumerate(levels)}
    return torch.tensor([pos[v] for v in labels], dtype=torch.long), len(levels)


def unwrapdups(M, ndups=2, spacing=1):
    """limma::unwrapdups for a (spots, arrays) tensor."""
    if ndups == 1:
        return M
    nspots, nslides = M.shape
    ngroups = nspots // ndups // spacing
    A = M.T.reshape(nslides, ngroups, ndups, spacing).permute(0, 2, 1, 3)
    return A.reshape(nslides * ndups, ngroups * spacing).T


def _gamma_dev(y, mu, wt):
    """Gamma deviance (dupcor.c gammadev) over components with multiplicity wt; +Inf for
    infeasible means. A pooled component (wt > 1, y its mean) matches the sum over its
    members up to a constant, which leaves every comparison unchanged."""
    valid = wt > 0
    bad = (valid & ((mu < 0) | ~torch.isfinite(mu))).any(1)
    skip = (y < 1e-15) & (mu < 1e-15)
    use = valid & ~skip
    bad |= (use & (mu <= 0)).any(1)
    safe = torch.where(use & (mu > 0), mu, torch.ones_like(mu))
    term = torch.where(use, wt * ((y - safe) / safe - torch.log(y / safe)), torch.zeros_like(y))
    dev = 2 * term.sum(1)
    return torch.where(bad, torch.full_like(dev, float("inf")), dev)


def _gamma_fit(d, y, wt, b0, b1):
    """Identity-link gamma GLM with Levenberg-damped Fisher scoring (dupcor.c gammafit), batched.

    Returns updated (b0, b1) and a success mask.
    """
    G = d.shape[0]
    inf = float("inf")
    valid = wt > 0
    ok = torch.ones(G, dtype=torch.bool, device=d.device)
    zero_y = torch.where(valid, y, torch.zeros_like(y)).amax(1) == 0
    b0 = torch.where(zero_y, torch.zeros_like(b0), b0)
    b1 = torch.where(zero_y, torch.zeros_like(b1), b1)
    active = ~zero_y
    mu = b0[:, None] + b1[:, None] * d
    dev = _gamma_dev(y, mu, wt)
    lam = torch.zeros_like(b0)
    for it in range(1, 22):
        if not bool(active.any()):
            break
        b0_old, b1_old, dev_old = b0.clone(), b1.clone(), dev.clone()
        v = mu * mu
        maxmu = torch.where(valid, mu, torch.full_like(mu, -inf)).amax(1)
        maxv = torch.where(valid, v, torch.full_like(v, -inf)).amax(1)
        v = torch.maximum(v, (maxv / 1000)[:, None])
        badv = (valid & ((v <= 0) | ~torch.isfinite(v))).any(1)
        fail = active & badv
        ok &= ~fail
        active &= ~fail
        invv = torch.where(valid & active[:, None], wt / torch.where(v > 0, v, torch.ones_like(v)),
                           torch.zeros_like(v))
        res = y - mu
        a = invv.sum(1)
        b = (d * invv).sum(1)
        c = (d * d * invv).sum(1)
        s0 = (res * invv).sum(1)
        s1 = (d * res * invv).sum(1)
        maxinfo = torch.maximum(a, c)
        if it == 1:
            lam = torch.where(active, (a + c).abs() / 2 / 2, lam)
        searching = active.clone()
        lev = torch.zeros(G, dtype=torch.long, device=d.device)
        db0 = torch.zeros_like(b0)
        db1 = torch.zeros_like(b1)
        stop = torch.zeros(G, dtype=torch.bool, device=d.device)
        # Levenberg backtracking: the damping doubles until the deviance does not increase.
        # Some genes need dozens of doublings, so after the first try each pass tries a run
        # of doublings at once for the genes still searching, and takes per gene the first that settles
        # (as the one-at-a-time C loop would): a singular system, an accepted step, or
        # giving up. This keeps the number of sequential passes small.
        m = d.shape[1]
        first_pass = True
        while True:
            si = torch.nonzero(searching).flatten()
            if si.numel() == 0:
                break
            # most genes take the first damping, so try it alone before batching doublings
            J = 1 if first_pass else int(max(1, min(64, 2e7 // (si.numel() * m))))
            first_pass = False
            lamj = lam[si, None] * 2.0 ** torch.arange(J, dtype=lam.dtype, device=lam.device)
            aa = a[si, None] + lamj
            cc = c[si, None] + lamj
            bs, s0s, s1s = b[si, None], s0[si, None], s1[si, None]
            det = aa * cc - bs * bs
            detbad = (det <= 0) | ~torch.isfinite(det)
            sdet = torch.where(detbad, torch.ones_like(det), det)
            c0 = (cc * s0s - bs * s1s) / sdet
            c1 = (aa * s1s - bs * s0s) / sdet
            nb0 = b0_old[si, None] + c0
            nb1 = b1_old[si, None] + c1
            nmu = nb0[:, :, None] + nb1[:, :, None] * d[si, None, :]
            ndev = _gamma_dev(y[si, None, :].expand(-1, J, -1).reshape(-1, m), nmu.reshape(-1, m),
                              wt[si, None, :].expand(-1, J, -1).reshape(-1, m)).reshape(-1, J)
            accept = ~detbad & ((ndev <= dev_old[si, None]) | (ndev / maxmu[si, None] < 1e-15))
            give_up = ~detbad & ~accept & (lamj / maxinfo[si, None] > 1e15)
            event = detbad | accept | give_up
            hit = event.any(1)
            j = torch.argmax(event.to(torch.int8), 1)
            r = torch.arange(si.numel(), device=si.device)
            lev[si] += torch.where(hit, j + 1, torch.full_like(j, J))
            lam[si] = torch.where(hit, lamj[r, j], lamj[:, -1] * 2)
            bad_j, acc_j, gu_j = detbad[r, j] & hit, accept[r, j] & hit, give_up[r, j] & hit
            fail = si[bad_j]
            ok[fail] = False
            active[fail] = False
            acc = si[acc_j]
            ja = j[acc_j]
            ra = r[acc_j]
            b0[acc], b1[acc], mu[acc], dev[acc] = nb0[ra, ja], nb1[ra, ja], nmu[ra, ja], ndev[ra, ja]
            db0[acc], db1[acc] = c0[ra, ja], c1[ra, ja]
            # give up: keep the old estimates and report success
            gu = si[gu_j]
            active[gu] = False
            stop[gu] = True
            searching[:] = False
            searching[si[~hit]] = True
        accepted = active & ~stop
        done = accepted & (lam / maxinfo > 1e15)
        active &= ~done
        lam = torch.where(active & (lev == 1), lam / 10, lam)
        conv = active & (((s0 * db0 + s1 * db1) < 1e-6) | (dev / maxmu < 1e-15))
        active &= ~conv
    ok &= torch.isfinite(b0) & torch.isfinite(b1)
    return b0, b1, ok


def _block_components(design, sw, yt, obs, Z, shared, tol=1e-7):
    """Residual-space components for a batch of genes, from block-sized algebra.

    With X~ = sqrt(w) X on the observed samples, P the residual projector and Z the
    block indicators, the restricted response splits into components along the
    eigenvectors of Z'PZ (predictor d^2 = eigenvalue, response (e'Z v)^2 / d^2 with
    e = P y~) and a pure-error remainder (predictor 0), pooled into one component of
    multiplicity mq - (number of nonzero d) and mean square. Returns d2, r2 and the
    multiplicities wt, each (G, B + 1), and the fixed-effect rank.
    """
    G, n = yt.shape
    p = design.shape[1]
    B = Z.shape[1]
    w = sw * sw
    XX = (design[:, :, None] * design[:, None, :]).reshape(n, p * p)
    if shared:
        gram = (w[:1] @ XX).reshape(1, p, p)
    else:
        gram = (w @ XX).reshape(G, p, p)
    L, kept = chol_keep(gram, tol)
    inv = torch.cholesky_inverse(L) * (kept[:, :, None] & kept[:, None, :])
    beta = (inv @ ((sw * yt) @ design)[:, :, None])[:, :, 0]
    e = yt - sw * (beta @ design.T)
    rss = (e * e).sum(1)
    sw0 = sw[:1] if shared else sw
    ZX = (sw0 @ (Z[:, :, None] * design[:, None, :]).reshape(n, B * p)).reshape(-1, B, p)
    cnt = obs[:1].to(yt.dtype) @ Z if shared else obs.to(yt.dtype) @ Z
    ZPZ = torch.diag_embed(cnt) - ZX @ inv @ ZX.transpose(1, 2)
    lam, V = torch.linalg.eigh((ZPZ + ZPZ.transpose(1, 2)) / 2)
    real = lam > 1e-10 * lam.amax(1, keepdim=True).clamp(min=1)
    rv = ((e @ Z)[:, None, :] @ V)[:, 0, :] if not shared else (e @ Z) @ V[0]
    lam = lam.expand(G, B)
    real = real.expand(G, B)
    r2 = torch.where(real, rv * rv / torch.where(real, lam, torch.ones_like(lam)), torch.zeros_like(rv))
    rank = kept.sum(1).expand(G)
    nobs = obs.sum(1)
    m0 = (nobs - rank - real.sum(1)).to(yt.dtype)
    s0 = (rss - r2.sum(1)).clamp(min=0)
    d2 = torch.cat([torch.where(real, lam, torch.zeros_like(lam)), torch.zeros(G, 1, dtype=yt.dtype, device=yt.device)], 1)
    r2 = torch.cat([r2, (s0 / m0.clamp(min=1))[:, None]], 1)
    wt = torch.cat([real.to(yt.dtype), m0.clamp(min=0)[:, None]], 1)
    return d2, r2, wt, rank


def _dupcor_genes(M, design, blk, nblocks, weights, chunk):
    """Per-gene REML intra-block correlation (dupcor.c dupcorgene), batched."""
    G, n = M.shape
    p = design.shape[1]
    obs = torch.isfinite(M)
    sw = torch.ones_like(M) if weights is None else torch.where(obs, weights, torch.ones_like(M)).sqrt()
    sw = torch.where(obs, sw, torch.zeros_like(sw))
    yt = torch.where(obs, M, torch.zeros_like(M)) * sw
    Z = torch.nn.functional.one_hot(blk.to(M.device), nblocks).to(M.dtype)
    nobs = obs.sum(1)
    nblk = ((obs.to(M.dtype) @ Z) > 0).sum(1)

    shared = bool(obs.all()) and (weights is None or bool((weights == weights[:1]).all()))
    if shared:
        d2, r2, wt, rank = _block_components(design, sw, yt, obs, Z, True)
    else:
        parts = [_block_components(design, sw[i:i + chunk], yt[i:i + chunk], obs[i:i + chunk], Z, False)
                 for i in range(0, G, chunk)]
        d2, r2, wt, rank = (torch.cat(t) for t in zip(*parts))

    mq = nobs - rank
    na = (nobs <= p + 2) | (nblk <= 1) | (nblk >= nobs - 1) | (mq == 0)
    valid = wt > 0
    vf = wt
    mqf = mq.to(M.dtype).clamp(min=1)
    sd = (d2 * vf).sum(1)
    sy = (r2 * vf).sum(1)
    sdd = (d2 * d2 * vf).sum(1)
    sdy = (d2 * r2 * vf).sum(1)
    det = mqf * sdd - sd * sd
    const = det <= torch.finfo(M.dtype).eps * torch.clamp(mqf * sdd, min=1.0)
    na |= const
    safe = torch.where(const, torch.ones_like(det), det)
    b0 = (sy * sdd - sd * sdy) / safe
    b1 = (mqf * sdy - sd * sy) / safe

    nonzero_d = ((d2.abs() > 1e-15) & valid).sum(1)
    var_d = (sdd - sd * sd / mqf) / (mqf - 1).clamp(min=1)
    refine = ~na & (mq > 2) & (nonzero_d > 1) & (var_d > 1e-15)
    fitted = b0[:, None] + b1[:, None] * d2
    negative = (valid & (fitted < 0)).any(1)
    restart = refine & negative
    b0 = torch.where(restart, sy / mqf, b0)
    b1 = torch.where(restart, torch.zeros_like(b1), b1)
    if bool(refine.any()):
        idx = torch.nonzero(refine).flatten()
        g0, g1, ok = _gamma_fit(d2[idx], r2[idx], wt[idx], b0[idx], b1[idx])
        b0[idx] = g0
        b1[idx] = g1
        bad = torch.zeros_like(na)
        bad[idx] = ~ok
        na |= bad
    rho = b1 / (b0 + b1)
    return torch.where(na, torch.full_like(rho, float("nan")), rho)


def duplicate_correlation(y, design=None, ndups=2, spacing=1, block=None, trim=0.15,
                          weights=None, device=None, chunk=None):
    """limma::duplicateCorrelation. Returns a dict with consensus_correlation, cor and
    atanh_correlations (per gene, or per unwrapped probe group when ndups > 1)."""
    M = as_tensor(y, device)
    G, n = M.shape
    design = torch.ones(n, 1, dtype=DTYPE, device=M.device) if design is None else as_tensor(design, M.device)
    if design.shape[0] != n:
        raise ValueError("Number of rows of design matrix does not match number of arrays")

    def zero():
        return dict(consensus_correlation=0.0, cor=0.0, atanh_correlations=torch.zeros(G, dtype=DTYPE))

    if block is not None:
        blk, nb = block_indices(block)
        sizes = torch.bincount(blk, minlength=nb)
        max_block = int(sizes.max())
        if max_block == 1:
            return zero()
        Zb = torch.nn.functional.one_hot(blk, nb).to(DTYPE)[:, 1:].to(M.device)
        qr = qr_fit(design[None], Zb[None])
        rank = int(qr["rank"][0])
        if float(qr["qty"][0][rank:].abs().max()) < 1e-8:
            return zero()

    if weights is not None:
        weights, _ = as_matrix_weights(as_tensor(weights, M.device), (G, n))
        weights = torch.where(weights <= 0, torch.full_like(weights, float("nan")), weights)
        M = torch.where(torch.isfinite(weights), M, torch.full_like(M, float("nan")))

    if block is None:
        if ndups < 2:
            return zero()
        M = unwrapdups(M, ndups, spacing)
        if weights is not None:
            weights = unwrapdups(weights, ndups, spacing)
        design = torch.kron(design, torch.ones(ndups, 1, dtype=DTYPE, device=M.device))
        blk = torch.arange(n).repeat_interleave(ndups)
        nb = n
        rhomin = 1 / (1 - ndups) + 0.01
    else:
        rhomin = 1 / (1 - max_block) + 0.01

    if chunk is None:
        chunk = max(1, int(2e7 // (nb * nb + M.shape[1] * design.shape[1] * 4)))
    rho = _dupcor_genes(M, design, blk, nb, weights, chunk)
    rho = rho.clamp(min=rhomin, max=0.99)
    arho = torch.atanh(rho).cpu()
    a = arho.numpy()
    mrho = math.tanh(mean_trim(a[~np.isnan(a)], trim))
    return dict(consensus_correlation=mrho, cor=mrho, atanh_correlations=arho)
