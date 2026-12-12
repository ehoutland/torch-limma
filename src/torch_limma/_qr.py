"""Batched Householder QR least squares with LINPACK dqrdc2 rank detection."""

import torch


def qr_fit(X, Y, tol=1e-7):
    """Least squares fit of Y on X for a batch of problems.

    X is (B, n, p), Y is (B, n, k). Columns are processed left to right and a
    column is dropped (aliased) when its norm orthogonal to the kept columns
    falls below tol times its original norm, as in R's dqrdc2 (lm.fit). Rows
    of zeros (missing observations) are allowed. Returns a dict with
    coefficients (B, p, k; NaN for dropped columns), kept (B, p), rank (B,),
    rss (B, k), unscaled (B, p, p; (R'R)^-1 over kept columns, zero elsewhere).
    """
    A = X.clone()
    Yw = Y.clone()
    B, n, p = A.shape
    rows = torch.arange(n, device=A.device)
    batch = torch.arange(B, device=A.device)
    orig = torch.linalg.vector_norm(A, dim=1)
    orig = torch.where(orig == 0, torch.ones_like(orig), orig)
    r = torch.zeros(B, dtype=torch.long, device=A.device)
    pos = torch.zeros(B, p, dtype=torch.long, device=A.device)
    kept = torch.zeros(B, p, dtype=torch.bool, device=A.device)

    for j in range(p):
        below = rows[None, :] >= r[:, None]
        col = A[:, :, j] * below
        nrm = torch.linalg.vector_norm(col, dim=1)
        keep = nrm >= tol * orig[:, j]
        house = keep & (r < n - 1)
        rc = r.clamp(max=n - 1)
        xr = col[batch, rc]
        nrmxl = torch.where(xr != 0, torch.copysign(nrm, xr), nrm)
        nrmxl = torch.where(house, nrmxl, torch.ones_like(nrmxl))
        v = col / nrmxl[:, None]
        v[batch, rc] += 1
        v = v * house[:, None]
        vr = torch.where(house, v[batch, rc], torch.ones_like(nrmxl))
        for M in (A, Yw):
            sub = M[:, :, j:] if M is A else M
            t = -(v[:, :, None] * sub).sum(1) / vr[:, None]
            sub += v[:, :, None] * t[:, None, :]
        hcol = torch.where(rows[None, :] == r[:, None], -nrmxl[:, None], torch.zeros_like(col))
        A[:, :, j] = torch.where(house[:, None] & below, hcol, A[:, :, j])
        pos[:, j] = rc
        kept[:, j] = keep
        r = r + keep

    rank = r
    Rk = torch.gather(A, 1, pos[:, :, None].expand(B, p, p))
    mask = kept[:, :, None] & kept[:, None, :]
    eye = torch.eye(p, dtype=A.dtype, device=A.device)
    Rk = torch.triu(Rk * mask) + torch.diag_embed((~kept).to(A.dtype))
    qty = torch.gather(Yw, 1, pos[:, :, None].expand(B, p, Yw.shape[2])) * kept[:, :, None]
    coef = torch.linalg.solve_triangular(Rk, qty, upper=True)
    coef = torch.where(kept[:, :, None], coef, torch.full_like(coef, float("nan")))
    Rinv = torch.linalg.solve_triangular(Rk, eye.expand(B, p, p), upper=True)
    unscaled = (Rinv @ Rinv.transpose(1, 2)) * mask
    resid_rows = rows[None, :] >= rank[:, None]
    rss = (Yw ** 2 * resid_rows[:, :, None]).sum(1)
    return dict(coefficients=coef, kept=kept, rank=rank, rss=rss, unscaled=unscaled)
