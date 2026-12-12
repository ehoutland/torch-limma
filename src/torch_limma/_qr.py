"""Batched Householder QR least squares with LINPACK dqrdc2 rank detection."""

import torch


def qr_fit(X, Y, tol=1e-7):
    """Least squares fit of Y on X for a batch of problems.

    X is (B, n, p), Y is (B, n, k). Columns are processed left to right and a
    column is dropped (aliased) when its norm orthogonal to the kept columns
    falls below tol times its original norm, as in R's dqrdc2 (lm.fit). Rows
    of zeros (missing observations) are allowed. Returns a dict with
    coefficients (B, p, k; NaN for dropped columns), kept (B, p), rank (B,),
    rss (B, k), unscaled (B, p, p; (R'R)^-1 over kept columns, zero elsewhere)
    and qty (B, n, k; Q'Y, the effects).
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
    return dict(coefficients=coef, kept=kept, rank=rank, rss=rss, unscaled=unscaled, qty=Yw)


def wls_fit_genewise(X, Y, W, tol=1e-7):
    """Per-gene weighted least squares with a shared design, via the normal equations.

    X is (n, p), Y and W are (G, n) with W = 0 marking missing observations.
    X'WX for all genes is a single GEMM against the column products of X, so no
    (G, n, p) tensor is formed. A column-by-column Cholesky drops a column when
    its residual norm orthogonal to the kept columns falls below tol times its
    original norm, the same rule as dqrdc2. Returns the same dict as qr_fit
    (without the batch's k dimension).
    """
    G, n = Y.shape
    p = X.shape[1]
    XX = (X[:, :, None] * X[:, None, :]).reshape(n, p * p)
    gram = (W @ XX).reshape(G, p, p)
    xty = (W * Y) @ X
    L, kept = chol_keep(gram, tol)
    rank = kept.sum(1)
    coef = torch.cholesky_solve((xty * kept)[:, :, None], L)[:, :, 0]
    unscaled = torch.cholesky_inverse(L) * (kept[:, :, None] & kept[:, None, :])
    resid = Y - (coef * kept) @ X.T
    rss = (W * resid ** 2).sum(1)
    coef = torch.where(kept, coef, torch.full_like(coef, float("nan")))
    return dict(coefficients=coef, kept=kept, rank=rank, rss=rss, unscaled=unscaled)


def chol_keep(gram, tol=1e-7):
    """Batched column-by-column Cholesky of (B, p, p) Gram matrices with dqrdc2's rank rule.

    Column j is dropped when its residual norm orthogonal to the kept columns falls
    below tol times its original norm sqrt(gram[j, j]). Dropped columns get an
    identity row/column in L. Returns L and the kept mask (B, p).
    """
    B, p, _ = gram.shape
    orig = gram.diagonal(dim1=1, dim2=2).clamp(min=0).sqrt()
    orig = torch.where(orig == 0, torch.ones_like(orig), orig)
    L = torch.zeros_like(gram)
    kept = torch.zeros(B, p, dtype=torch.bool, device=gram.device)
    for j in range(p):
        for k in range(j):
            val = (gram[:, j, k] - (L[:, j, :k] * L[:, k, :k]).sum(-1)) / L[:, k, k]
            L[:, j, k] = torch.where(kept[:, k], val, torch.zeros_like(val))
        s = gram[:, j, j] - (L[:, j, :j] ** 2).sum(-1)
        keep = s.clamp(min=0).sqrt() >= tol * orig[:, j]
        L[:, j, :j] *= keep[:, None]
        L[:, j, j] = torch.where(keep, s.clamp(min=0).sqrt(), torch.ones_like(s))
        kept[:, j] = keep
    return L, kept
