"""limma::contrasts.fit."""

import torch

from .lmfit import as_tensor


def _cov2cor(c):
    sd = c.diagonal().sqrt()
    return c / sd[:, None] / sd[None, :]


def contrasts_fit(fit, contrasts, contrast_names=None):
    """Re-express a fit in terms of contrasts of its coefficients (coefficients x contrasts)."""
    C = as_tensor(contrasts, fit.coefficients.device)
    if C.ndim == 1:
        C = C[:, None]
    ncoef = fit.coefficients.shape[1]
    if C.shape[0] != ncoef:
        raise ValueError("Number of rows of contrast matrix must match number of coefficients in fit")
    if torch.isnan(C).any():
        raise ValueError("NAs not allowed in contrasts")
    contrasts_full = C
    coef = fit.coefficients
    su = fit.stdev_unscaled
    cov = fit.cov_coefficients
    cor = _cov2cor(cov)

    r = cor.shape[0]
    if r < ncoef:
        est = fit.pivot[:r]
        notest = fit.pivot[r:]
        if (C[notest] != 0).any():
            raise ValueError("trying to take contrast of non-estimable coefficient")
        C, coef, su = C[est], coef[:, est], su[:, est]

    used = (C.abs().sum(1) != 0)
    if not used.all():
        C, coef, su = C[used], coef[:, used], su[:, used]
        cov = cov[used][:, used]
        cor = cor[used][:, used]

    na = torch.isnan(coef)
    if na.any():
        coef = torch.where(na, torch.zeros_like(coef), coef)
        su = torch.where(na, torch.full_like(su, 1e30), su)

    new_coef = coef @ C
    k = cor.shape[0]
    low = torch.tril_indices(k, k, -1, device=cor.device)
    orthog = k < 2 or bool((cor[low[0], low[1]].abs() < 1e-14).all())
    Rc = torch.linalg.cholesky(cov).T
    new_cov = (Rc @ C).T @ (Rc @ C)
    if orthog:
        new_su = (su ** 2 @ C ** 2).sqrt()
    else:
        Rr = torch.linalg.cholesky(cor).T
        RUC = Rr @ (su[:, :, None] * C[None])
        new_su = (RUC ** 2).sum(1).sqrt()

    if na.any():
        big = new_su > 1e20
        nan = torch.full_like(new_su, float("nan"))
        new_coef = torch.where(big, nan, new_coef)
        new_su = torch.where(big, nan, new_su)

    return fit.replace(coefficients=new_coef, stdev_unscaled=new_su, cov_coefficients=new_cov,
                       contrasts=contrasts_full, coef_names=contrast_names,
                       t=None, p_value=None, lods=None, F=None, F_p_value=None)
