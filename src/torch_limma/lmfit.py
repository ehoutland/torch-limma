"""Genewise linear model fits (limma::lmFit, least squares)."""

from dataclasses import dataclass, field, fields, replace

import numpy as np
import torch

from ._qr import qr_fit, wls_fit_genewise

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


def lm_fit(y, design=None, weights=None, genes=None, coef_names=None, device=None):
    """Least squares genewise linear models, as limma::lmFit(method="ls") without blocks.

    y is genes x samples (NaN = missing). weights may be a genes x samples
    matrix, per-sample array weights or per-gene weights.
    """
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
