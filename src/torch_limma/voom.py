"""limma::voom, observation-level precision weights for log-counts."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from .ebayes import _np
from .lmfit import DTYPE, as_tensor, lm_fit
from .lowess import lowess
from .squeeze import choose_lowess_span


def _interp_rule2(x, y, xout):
    """approxfun(x, y, rule=2, ties=mean) evaluated on a tensor, on its device."""
    x = torch.as_tensor(x, dtype=DTYPE, device=xout.device)
    y = torch.as_tensor(y, dtype=DTYPE, device=xout.device)
    ux, inv = torch.unique(x, sorted=True, return_inverse=True)
    uy = torch.zeros_like(ux).index_add_(0, inv, y) / torch.bincount(inv, minlength=ux.numel()).to(DTYPE)
    if ux.numel() == 1:
        return torch.full_like(xout, float(uy[0]))
    xc = xout.clamp(ux[0], ux[-1])
    i = torch.searchsorted(ux, xc.contiguous(), right=True).clamp(1, ux.numel() - 1)
    x0, x1, y0, y1 = ux[i - 1], ux[i], uy[i - 1], uy[i]
    return y0 + (y1 - y0) * (xc - x0) / (x1 - x0)


@dataclass
class EList:
    E: torch.Tensor
    weights: torch.Tensor
    design: torch.Tensor
    lib_size: torch.Tensor
    span: float = None
    voom_xy: tuple = None
    voom_line: tuple = None


def voom(counts, design=None, lib_size=None, span=0.5, adaptive_span=True, device=None):
    """limma::voom for a counts matrix (genes x samples), without blocks or normalization."""
    counts = as_tensor(counts, device)
    G, n = counts.shape
    if G < 2:
        raise ValueError("Need at least two genes to fit a mean-variance trend")
    if torch.isnan(counts).any():
        raise ValueError("NA counts not allowed")
    if counts.min() < 0:
        raise ValueError("Negative counts not allowed")
    if design is None:
        design = torch.ones(n, 1, dtype=DTYPE, device=counts.device)
    design = as_tensor(design, counts.device)
    lib_size = counts.sum(0) if lib_size is None else as_tensor(lib_size, counts.device)
    if adaptive_span:
        span = choose_lowess_span(G, small_n=50, min_span=0.3, power=1 / 3)

    y = torch.log2((counts + 0.5) / (lib_size[None, :] + 1) * 1e6)
    fit = lm_fit(y, design)
    if int((fit.df_residual > 0).sum()) < 2:
        raise ValueError("The experimental design has insufficient replication to estimate a trend")

    sx = fit.amean + float(np.mean(np.log2(_np(lib_size) + 1))) - math.log2(1e6)
    sy = fit.sigma.sqrt()
    nonzero = counts.sum(1) != 0
    sx, sy = sx[nonzero], sy[nonzero]
    lx, ly = lowess(sx, sy, f=span)

    est = fit.pivot[:fit.rank]
    fitted = fit.coefficients[:, est] @ design[:, est].T
    fitted_logcount = torch.log2(1e-6 * 2 ** fitted * (lib_size[None, :] + 1))
    w = 1 / _interp_rule2(lx, ly, fitted_logcount) ** 4
    return EList(E=y, weights=w, design=design, lib_size=lib_size,
                 span=span if adaptive_span else None, voom_xy=(sx, sy), voom_line=(lx, ly))
