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


def _gamma_dev(y, mu, valid):
    """Gamma deviance over valid entries; +Inf for infeasible means (dupcor.c gammadev)."""
    bad = (valid & ((mu < 0) | ~torch.isfinite(mu))).any(1)
    skip = (y < 1e-15) & (mu < 1e-15)
    use = valid & ~skip
    bad |= (use & (mu <= 0)).any(1)
    safe = torch.where(use & (mu > 0), mu, torch.ones_like(mu))
    term = torch.where(use, (y - safe) / safe - torch.log(y / safe), torch.zeros_like(y))
    dev = 2 * term.sum(1)
    return torch.where(bad, torch.full_like(dev, float("inf")), dev)


def _gamma_fit(d, y, valid, b0, b1):
    """Identity-link gamma GLM with Levenberg-damped Fisher scoring (dupcor.c gammafit), batched.

    Returns updated (b0, b1) and a success mask.
    """
    G = d.shape[0]
    inf = float("inf")
    ok = torch.ones(G, dtype=torch.bool, device=d.device)
    zero_y = torch.where(valid, y, torch.zeros_like(y)).amax(1) == 0
    b0 = torch.where(zero_y, torch.zeros_like(b0), b0)
    b1 = torch.where(zero_y, torch.zeros_like(b1), b1)
    active = ~zero_y
    mu = b0[:, None] + b1[:, None] * d
    dev = _gamma_dev(y, mu, valid)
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
        invv = torch.where(valid & active[:, None], 1 / torch.where(v > 0, v, torch.ones_like(v)),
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
        while bool(searching.any()):
            lev = lev + searching
            aa = a + lam
            cc = c + lam
            det = aa * cc - b * b
            detbad = searching & ((det <= 0) | ~torch.isfinite(det))
            ok &= ~detbad
            active &= ~detbad
            searching &= ~detbad
            safe_det = torch.where(searching, det, torch.ones_like(det))
            c0 = (cc * s0 - b * s1) / safe_det
            c1 = (aa * s1 - b * s0) / safe_det
            nb0 = b0_old + c0
            nb1 = b1_old + c1
            nmu = nb0[:, None] + nb1[:, None] * d
            ndev = _gamma_dev(y, nmu, valid)
            accept = searching & ((ndev <= dev_old) | (ndev / maxmu < 1e-15))
            b0 = torch.where(accept, nb0, b0)
            b1 = torch.where(accept, nb1, b1)
            mu = torch.where(accept[:, None], nmu, mu)
            dev = torch.where(accept, ndev, dev)
            db0 = torch.where(accept, c0, db0)
            db1 = torch.where(accept, c1, db1)
            rejected = searching & ~accept
            give_up = rejected & (lam / maxinfo > 1e15)
            # give up: keep the old estimates and report success
            active &= ~give_up
            stop |= give_up
            lam = torch.where(rejected & ~give_up, lam * 2, lam)
            searching = rejected & ~give_up
        accepted = active & ~stop
        done = accepted & (lam / maxinfo > 1e15)
        active &= ~done
        lam = torch.where(active & (lev == 1), lam / 10, lam)
        conv = active & (((s0 * db0 + s1 * db1) < 1e-6) | (dev / maxmu < 1e-15))
        active &= ~conv
    ok &= torch.isfinite(b0) & torch.isfinite(b1)
    return b0, b1, ok


def _restricted_components(Xt, Zt, yt, obs, tol=1e-7):
    """Residual-space eigenbasis for a batch of genes.

    Xt (C, n, p) and yt (C, n) are sqrt-weighted with zero rows for missing
    observations, Zt (C, n, B) the block indicators with zero rows for missing.
    Returns predictor d^2 (C, n), squared response r^2 (C, n), the valid mask
    (C, n) of the nobs - rank residual-space components, and the fixed-effect rank.
    """
    C, n, p = Xt.shape
    gram = Xt.transpose(1, 2) @ Xt
    L, kept = chol_keep(gram, tol)
    inv = torch.cholesky_inverse(L) * (kept[:, :, None] & kept[:, None, :])
    H = Xt @ inv @ Xt.transpose(1, 2)
    P = torch.diag_embed(obs.to(Xt.dtype)) - H
    PZ = P @ Zt
    eye = torch.eye(n, dtype=Xt.dtype, device=Xt.device)
    A = PZ @ PZ.transpose(1, 2) - (eye - P)
    A = (A + A.transpose(1, 2)) / 2
    lam, V = torch.linalg.eigh(A)
    valid = lam > -0.5
    r = (V.transpose(1, 2) @ yt[:, :, None])[:, :, 0]
    d2 = torch.where(valid, lam, torch.zeros_like(lam))
    return d2, torch.where(valid, r * r, torch.zeros_like(r)), valid, kept.sum(1)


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
        # one residual-space basis shared by all genes
        Xt = sw[0, :, None] * design
        gram = Xt.T @ Xt
        L, kept = chol_keep(gram[None])
        inv = torch.cholesky_inverse(L)[0] * (kept[0][:, None] & kept[0][None, :])
        P = torch.eye(n, dtype=M.dtype, device=M.device) - Xt @ inv @ Xt.T
        PZ = P @ Z
        A = PZ @ PZ.T - (torch.eye(n, dtype=M.dtype, device=M.device) - P)
        lam, V = torch.linalg.eigh((A + A.T) / 2)
        valid1 = lam > -0.5
        r = yt @ V
        r2 = torch.where(valid1, r * r, torch.zeros_like(r))
        d2 = torch.where(valid1, lam, torch.zeros_like(lam)).expand(G, n)
        valid = valid1.expand(G, n)
        rank = kept.sum().expand(G)
    else:
        d2s, r2s, vs, ranks = [], [], [], []
        for s in range(0, G, chunk):
            sl = slice(s, s + chunk)
            out = _restricted_components(sw[sl, :, None] * design, obs[sl, :, None] * Z,
                                         yt[sl], obs[sl])
            d2s.append(out[0]); r2s.append(out[1]); vs.append(out[2]); ranks.append(out[3])
        d2, r2, valid, rank = torch.cat(d2s), torch.cat(r2s), torch.cat(vs), torch.cat(ranks)

    mq = nobs - rank
    na = (nobs <= p + 2) | (nblk <= 1) | (nblk >= nobs - 1) | (mq == 0)
    vf = valid.to(M.dtype)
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
        g0, g1, ok = _gamma_fit(d2[idx], r2[idx], valid[idx], b0[idx], b1[idx])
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
        chunk = max(1, int(2e7 // (M.shape[1] ** 2)))
    rho = _dupcor_genes(M, design, blk, nb, weights, chunk)
    rho = rho.clamp(min=rhomin, max=0.99)
    arho = torch.atanh(rho).cpu()
    a = arho.numpy()
    mrho = math.tanh(mean_trim(a[~np.isnan(a)], trim))
    return dict(consensus_correlation=mrho, cor=mrho, atanh_correlations=arho)
