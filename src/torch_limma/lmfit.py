"""Genewise linear model fits (limma::lmFit, least squares)."""

from dataclasses import dataclass, field, fields, replace

import numpy as np
import torch

from ._qr import chol_keep, qr_fit, wls_fit_genewise

DTYPE = torch.float64


@dataclass
class MArrayLM:
    """Fitted genewise linear models; field names follow limma's MArrayLM.

    Tensors are (genes,) or (genes, coefficients). pivot is 0-based.
    """

    coefficients: torch.Tensor
    stdev_unscaled: torch.Tensor
    sigma: torch.Tensor
    df_residual: torch.Tensor
    cov_coefficients: torch.Tensor
    rank: int
    pivot: torch.Tensor
    design: torch.Tensor
    amean: torch.Tensor = None
    genes: list = None
    coef_names: list = None
    contrasts: torch.Tensor = None
    correlation: float = None
    block: list = None
    ndups: int = 1
    spacing: int = 1
    # eBayes
    df_prior: object = None
    s2_prior: object = None
    var_prior: torch.Tensor = None
    proportion: float = None
    s2_post: torch.Tensor = None
    df_total: torch.Tensor = None
    t: torch.Tensor = None
    p_value: torch.Tensor = None
    lods: torch.Tensor = None
    F: torch.Tensor = None
    F_p_value: torch.Tensor = None
    extra: dict = field(default_factory=dict)

    def replace(self, **kw):
        return replace(self, **kw)

    def to(self, device):
        kw = {f.name: getattr(self, f.name).to(device) for f in fields(self)
              if isinstance(getattr(self, f.name), torch.Tensor)}
        return replace(self, **kw)


def as_tensor(x, device=None):
    if isinstance(x, torch.Tensor):
        return x.to(dtype=DTYPE, device=device if device is not None else x.device)
    return torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=DTYPE, device=device)


def as_matrix_weights(weights, shape):
    """limma::asMatrixWeights. Returns (G, n) weights and whether they are array weights."""
    G, n = shape
    w = weights
    if w.ndim == 2 and tuple(w.shape) == (G, n):
        return w, False
    if w.ndim == 2 and min(w.shape) != 1:
        raise ValueError("weights is of unexpected shape")
    if w.ndim == 2 and w.shape[1] > 1 and w.shape[1] == n:
        return w.reshape(1, n).expand(G, n).clone(), True
    w = w.reshape(-1)
    if w.numel() == 1 or w.numel() == G:
        return w.reshape(-1, 1).expand(G, n).clone(), False
    if w.numel() == n:
        return w.reshape(1, n).expand(G, n).clone(), True
    raise ValueError("weights is of unexpected size")


def lm_fit(y, design=None, weights=None, genes=None, coef_names=None, device=None,
           ndups=1, spacing=1, block=None, correlation=None, sample_cov=None):
    """Least squares genewise linear models, as limma::lmFit(method="ls").

    y is genes x samples (NaN = missing). weights may be a genes x samples
    matrix, per-sample array weights or per-gene weights. With block (one label
    per sample) or ndups > 1, the fit is generalized least squares with the
    given intra-block correlation (limma::gls.series). With sample_cov, an
    n x n positive definite matrix V known up to scale, every gene is fit by
    generalized least squares with Var(y) = sigma^2 W^-1/2 V W^-1/2 (W the
    weights), by Cholesky whitening; a genes x n x n sample_cov gives each gene
    its own V (e.g. from phylo_eb).
    """
    if sample_cov is not None:
        if block is not None or ndups > 1:
            raise ValueError("sample_cov cannot be combined with block or ndups")
        return _gls_cov(y, design, weights, genes, coef_names, device, sample_cov)
    if block is not None or ndups > 1:
        if correlation is None:
            raise ValueError("the correlation must be set, see duplicate_correlation")
        return _gls_series(y, design, weights, genes, coef_names, device, ndups, spacing,
                           block, correlation)
    y = as_tensor(y, device)
    G, n = y.shape
    if design is None:
        design = torch.ones(n, 1, dtype=DTYPE, device=y.device)
    design = as_tensor(design, y.device)
    if design.shape[0] != n:
        raise ValueError("row dimension of design doesn't match column dimension of data object")
    p = design.shape[1]
    amean = torch.nanmean(y, dim=1)

    array_weights = False
    if weights is not None:
        weights, array_weights = as_matrix_weights(as_tensor(weights, y.device), (G, n))
        weights = torch.where(weights <= 0, torch.full_like(weights, float("nan")), weights)
        y = torch.where(torch.isfinite(weights), y, torch.full_like(y, float("nan")))

    obs = torch.isfinite(y)
    if bool(obs.all()) and (weights is None or array_weights):
        # One QR shared by all genes: factor the design once (Y = I gives the
        # coefficient map R^-1 Q' and Q'), then two GEMMs fit every gene.
        sw = torch.ones(n, dtype=DTYPE, device=y.device) if weights is None else weights[0].sqrt()
        out = qr_fit((design * sw[:, None])[None], torch.eye(n, dtype=DTYPE, device=y.device)[None])
        rank = int(out["rank"][0])
        ysw = y * sw
        coef = ysw @ out["coefficients"][0].T
        rss = ((ysw @ out["qty"][0][rank:].T) ** 2).sum(1)
        df = torch.full((G,), float(n - rank), dtype=DTYPE, device=y.device)
        kept = out["kept"][0]
        su = out["unscaled"][0].diagonal().sqrt()
        su = torch.where(kept, su, torch.full_like(su, float("nan"))).expand(G, p).clone()
        qr_design = out
    else:
        # Genewise fits: missing observations get zero weight
        w0 = obs.to(DTYPE) if weights is None else torch.where(obs, weights, torch.zeros_like(weights))
        out = wls_fit_genewise(design, torch.where(obs, y, torch.zeros_like(y)), w0)
        coef = out["coefficients"]
        df = (obs.sum(1) - out["rank"]).to(DTYPE)
        rss = out["rss"]
        su = out["unscaled"].diagonal(dim1=1, dim2=2).sqrt()
        su = torch.where(out["kept"], su, torch.full_like(su, float("nan")))
        qr_design = qr_fit(design[None], torch.zeros(1, n, 1, dtype=DTYPE, device=y.device))
        rank = int(qr_design["rank"][0])
        kept = qr_design["kept"][0]

    sigma = torch.where(df > 0, (rss / df.clamp(min=1)).sqrt(), torch.full_like(df, float("nan")))
    est = torch.nonzero(kept).flatten()
    pivot = torch.cat([est, torch.nonzero(~kept).flatten()])
    cov = qr_design["unscaled"][0][est][:, est]
    return MArrayLM(coefficients=coef, stdev_unscaled=su, sigma=sigma, df_residual=df,
                    cov_coefficients=cov, rank=rank, pivot=pivot, design=design, amean=amean,
                    genes=genes, coef_names=coef_names)


def inv_sqrt_block_cor(Y, blk, nblocks, correlation):
    """limma:::.invSqrtBlockCor: whiten the rows of Y (n, k) for block correlation."""
    nk = torch.bincount(blk, minlength=nblocks).to(Y.dtype)
    vif = 1 + (nk - 1) * correlation
    s1 = (1 - correlation) ** 0.5
    c = correlation / (s1 * vif.sqrt() + vif)
    Z = torch.nn.functional.one_hot(blk, nblocks).to(Y.dtype)
    ybar = c[:, None] * (Z.T @ Y)
    return (Y - ybar[blk]) / s1


def _gls_series(y, design, weights, genes, coef_names, device, ndups, spacing, block, rho):
    from .dupcor import block_indices, unwrapdups

    y = as_tensor(y, device)
    G, n = y.shape
    dev = y.device
    design = torch.ones(n, 1, dtype=DTYPE, device=dev) if design is None else as_tensor(design, dev)
    if design.shape[0] != n:
        raise ValueError("Number of rows of design matrix does not match number of arrays")
    p = design.shape[1]
    if abs(rho) >= 1:
        raise ValueError("correlation is 1 or -1, so the model is degenerate")
    amean = torch.nanmean(y, dim=1)

    array_weights = False
    if weights is not None:
        weights = as_tensor(weights, dev)
        weights = torch.where(torch.isnan(weights), torch.zeros_like(weights), weights)
        weights, array_weights = as_matrix_weights(weights, (G, n))
        small = weights < 1e-15
        y = torch.where(small, torch.full_like(y, float("nan")), y)
        weights = torch.where(small, torch.full_like(weights, float("nan")), weights)

    if block is None:
        if ndups < 2:
            raise ValueError("No duplicates (ndups<2)")
        y = unwrapdups(y, ndups, spacing)
        amean = torch.nanmean(unwrapdups(amean[:, None], ndups, spacing), dim=1)
        if weights is not None:
            weights = unwrapdups(weights, ndups, spacing)
            array_weights = False
        design = torch.kron(design, torch.ones(ndups, 1, dtype=DTYPE, device=dev))
        blk = torch.arange(n, device=dev).repeat_interleave(ndups)
        nb = n
        G, n = y.shape
    else:
        ndups = spacing = 1
        if len(block) != n:
            raise ValueError("Length of block does not match number of arrays")
        blk, nb = block_indices(block)
        blk = blk.to(dev)
    if bool((1 + (torch.bincount(blk, minlength=nb) - 1) * rho <= 0).any()):
        raise ValueError("correlation is too negative for the block sizes, so the model is degenerate")

    obs = torch.isfinite(y)
    s2 = 1 - rho
    if bool(obs.all()) and (weights is None or array_weights):
        sw = torch.ones(n, dtype=DTYPE, device=dev) if weights is None else weights[0].sqrt()
        Xw = inv_sqrt_block_cor(design * sw[:, None], blk, nb, rho)
        Yw = inv_sqrt_block_cor((y * sw).T, blk, nb, rho)
        out = qr_fit(Xw[None], Yw[None])
        rank = int(out["rank"][0])
        coef = out["coefficients"][0].T
        rss = out["rss"][0]
        df = torch.full((G,), float(n - rank), dtype=DTYPE, device=dev)
        kept = out["kept"][0]
        su = out["unscaled"][0].diagonal().sqrt()
        su = torch.where(kept, su, torch.full_like(su, float("nan"))).expand(G, p).clone()
        qr_design = out
    else:
        w = obs.to(DTYPE) if weights is None else torch.where(obs, weights, torch.zeros_like(y))
        sw = w.sqrt()
        y0 = torch.where(obs, y, torch.zeros_like(y))
        Z = torch.nn.functional.one_hot(blk, nb).to(DTYPE)
        cnt = obs.to(DTYPE) @ Z
        lam = 1 + (cnt - 1) * rho
        c = torch.where(cnt > 0, rho / (lam + s2 ** 0.5 * lam.clamp(min=0).sqrt()), torch.zeros_like(cnt))
        k = 2 * c - c * c * cnt
        S = (sw @ (Z[:, :, None] * design[:, None, :]).reshape(n, nb * p)).reshape(G, nb, p)
        T = (sw * y0) @ Z
        XX = (design[:, :, None] * design[:, None, :]).reshape(n, p * p)
        gram = ((w @ XX).reshape(G, p, p) - torch.einsum("gb,gbp,gbq->gpq", k, S, S)) / s2
        xty = ((w * y0) @ design - torch.einsum("gb,gbp,gb->gp", k, S, T)) / s2
        L, keptg = chol_keep(gram)
        coef = torch.cholesky_solve((xty * keptg)[:, :, None], L)[:, :, 0]
        coefk = coef * keptg
        e = sw * (y0 - coefk @ design.T)
        E = T - torch.einsum("gbp,gp->gb", S, coefk)
        r = (e - ((c * E) @ Z.T) * obs) / s2 ** 0.5
        rss = (r * r).sum(1)
        rankg = keptg.sum(1)
        df = (obs.sum(1) - rankg).to(DTYPE)
        unscaled = torch.cholesky_inverse(L) * (keptg[:, :, None] & keptg[:, None, :])
        su = unscaled.diagonal(dim1=1, dim2=2).sqrt()
        su = torch.where(keptg, su, torch.full_like(su, float("nan")))
        coef = torch.where(keptg, coef, torch.full_like(coef, float("nan")))
        Xw = inv_sqrt_block_cor(design, blk, nb, rho)
        qr_design = qr_fit(Xw[None], torch.zeros(1, n, 1, dtype=DTYPE, device=dev))
        rank = int(qr_design["rank"][0])
        kept = qr_design["kept"][0]

    sigma = torch.where(df > 0, (rss / df.clamp(min=1)).sqrt(), torch.full_like(df, float("nan")))
    est = torch.nonzero(kept).flatten()
    pivot = torch.cat([est, torch.nonzero(~kept).flatten()])
    cov = qr_design["unscaled"][0][est][:, est]
    return MArrayLM(coefficients=coef, stdev_unscaled=su, sigma=sigma, df_residual=df,
                    cov_coefficients=cov, rank=rank, pivot=pivot, design=design, amean=amean,
                    genes=genes, coef_names=coef_names, correlation=rho, block=block,
                    ndups=ndups, spacing=spacing)


def _gls_cov(y, design, weights, genes, coef_names, device, V, chunk=None):
    y = as_tensor(y, device)
    G, n = y.shape
    dev = y.device
    design = torch.ones(n, 1, dtype=DTYPE, device=dev) if design is None else as_tensor(design, dev)
    if design.shape[0] != n:
        raise ValueError("row dimension of design doesn't match column dimension of data object")
    p = design.shape[1]
    V = as_tensor(V, dev)
    per_gene = V.dim() == 3
    if tuple(V.shape) not in ((n, n), (G, n, n)):
        raise ValueError("sample_cov must be n x n or genes x n x n")
    amean = torch.nanmean(y, dim=1)
    # Per-gene covariances: cov_coefficients (used only by contrasts_fit for correlations
    # between contrasts) come from the gene-averaged covariance.
    L = torch.linalg.cholesky(V.mean(0) if per_gene else V)

    def whiten(A, Lc):
        return torch.linalg.solve_triangular(Lc, A, upper=False)

    array_weights = False
    if weights is not None:
        weights, array_weights = as_matrix_weights(as_tensor(weights, dev), (G, n))
        weights = torch.where(weights <= 0, torch.full_like(weights, float("nan")), weights)
        y = torch.where(torch.isfinite(weights), y, torch.full_like(y, float("nan")))
    obs = torch.isfinite(y)
    Xw_design = whiten(design, L)
    qr_design = qr_fit(Xw_design[None], torch.zeros(1, n, 1, dtype=DTYPE, device=dev))

    if not per_gene and bool(obs.all()) and (weights is None or array_weights):
        sw = torch.ones(n, dtype=DTYPE, device=dev) if weights is None else weights[0].sqrt()
        fit = lm_fit(whiten((y * sw).T, L).T, whiten(design * sw[:, None], L))
        fit = fit.replace(design=design, amean=amean, genes=genes, coef_names=coef_names)
        if weights is not None:
            kept = qr_design["kept"][0]
            est = torch.nonzero(kept).flatten()
            fit = fit.replace(cov_coefficients=qr_design["unscaled"][0][est][:, est],
                              rank=int(qr_design["rank"][0]),
                              pivot=torch.cat([est, torch.nonzero(~kept).flatten()]))
        return fit.replace(extra={"sample_cov": V})

    # Genewise: whiten each gene with the Cholesky factor of V restricted to its
    # observed samples (missing rows and columns replaced by the identity).
    sw = torch.ones_like(y) if weights is None else torch.where(obs, weights, torch.ones_like(y)).sqrt()
    sw = torch.where(obs, sw, torch.zeros_like(sw))
    y0 = torch.where(obs, y, torch.zeros_like(y)) * sw
    if chunk is None:
        chunk = max(1, int(2e7 // (n * n)))
    eye = torch.eye(n, dtype=DTYPE, device=dev)
    coef, su, rss, rankg = [], [], [], []
    for s in range(0, G, chunk):
        o = obs[s:s + chunk].to(DTYPE)
        m2 = o[:, :, None] * o[:, None, :]
        Vg = (V[s:s + chunk] if per_gene else V) * m2 + torch.diag_embed(1 - o)
        Lg = torch.linalg.cholesky(Vg)
        Xg = whiten(sw[s:s + chunk, :, None] * design, Lg)
        Yg = whiten(y0[s:s + chunk, :, None], Lg)
        out = qr_fit(Xg, Yg)
        coef.append(out["coefficients"][:, :, 0])
        u = out["unscaled"].diagonal(dim1=1, dim2=2).sqrt()
        su.append(torch.where(out["kept"], u, torch.full_like(u, float("nan"))))
        rss.append(out["rss"][:, 0])
        rankg.append(out["rank"])
    coef, su, rss, rankg = torch.cat(coef), torch.cat(su), torch.cat(rss), torch.cat(rankg)
    df = (obs.sum(1) - rankg).to(DTYPE)
    sigma = torch.where(df > 0, (rss / df.clamp(min=1)).sqrt(), torch.full_like(df, float("nan")))
    kept = qr_design["kept"][0]
    est = torch.nonzero(kept).flatten()
    return MArrayLM(coefficients=coef, stdev_unscaled=su, sigma=sigma, df_residual=df,
                    cov_coefficients=qr_design["unscaled"][0][est][:, est],
                    rank=int(qr_design["rank"][0]),
                    pivot=torch.cat([est, torch.nonzero(~kept).flatten()]), design=design,
                    amean=amean, genes=genes, coef_names=coef_names, extra={"sample_cov": V})
