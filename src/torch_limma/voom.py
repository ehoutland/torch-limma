"""limma::voom, observation-level precision weights for log-counts."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from . import _rstats as R
from .ebayes import _np
from .lmfit import DTYPE, as_tensor, lm_fit
from .lowess import lowess
from .squeeze import choose_lowess_span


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

    sx = _np(fit.amean) + np.mean(np.log2(_np(lib_size) + 1)) - math.log2(1e6)
    sy = np.sqrt(_np(fit.sigma))
    nonzero = _np(counts.sum(1)) != 0
    sx, sy = sx[nonzero], sy[nonzero]
    lx, ly = lowess(sx, sy, f=span)

    est = fit.pivot[:fit.rank]
    fitted = fit.coefficients[:, est] @ design[:, est].T
    fitted_logcount = torch.log2(1e-6 * 2 ** fitted * (lib_size[None, :] + 1))
    trend = R.approx_rule2_mean(lx, ly, _np(fitted_logcount))
    w = 1 / torch.as_tensor(trend, dtype=DTYPE, device=counts.device) ** 4
    return EList(E=y, weights=w, design=design, lib_size=lib_size,
                 span=span if adaptive_span else None, voom_xy=(sx, sy), voom_line=(lx, ly))
