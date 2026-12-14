"""Phylogenetic covariance models: per-gene REML fits and phyloDE's consensus tree.

Covariance models for n samples at the tips of an ultrametric tree (replicates
as zero-length tips), given the tree's Brownian-motion covariance C (n x n,
C[i, j] = shared path length from the root):

* BM with measurement error: V = C + s I.
* OU with fixed root and measurement error (phylolm "OUfixedRoot"):
  V = exp(-2 a (T - C)) - exp(-2 a T) + s I, T the tree height.

Each gene is fitted by REML as phylolm(REML=TRUE) parametrises it: sigma^2 is
profiled out, and log(s) (and log(a)) are optimised within bounds. phylolm uses
optim's L-BFGS-B with finite-difference gradients; here the optimum is found by
a batched, box-constrained Newton method with exact derivatives, so estimates
agree with phylolm up to its optimiser tolerance.

phylode_consensus() reproduces phyloDE's consensus step: atanh-transformed
per-gene parameters, an asymmetric trimmed mean, and the covariance of the
transformed, unit-height consensus tree, for use as lm_fit(sample_cov=V).
"""

import math

import numpy as np
import torch

from ._rstats import zeroin
from .lmfit import DTYPE, as_tensor

LOG2PI = math.log(2 * math.pi)


def phylode_bounds(C):
    """phyloDE's defaults: alpha bounds from relative half-lives 1e-4..1e4 of the tree
    height (capped for underflow), and sigma2_error >= sqrt(eps) * height."""
    h = float(C.diagonal().max())
    a_min = math.log(2) / (1e4 * h)
    a_max = math.log(2) / (1e-4 * h)
    a_max = min(a_max, -math.log(np.finfo(float).tiny ** 0.75) / (2 * h))
    return dict(alpha=(a_min, a_max), sigma2_error=(math.sqrt(np.finfo(float).eps) * h, 1e16))


def ou_fixed_root_cov(C, alpha, T=None):
    """OUfixedRoot covariance (unit sigma^2 / (2 alpha) scale) for alpha of shape (G,)."""
    if T is None:
        T = C.diagonal().max()
    a = alpha[:, None, None]
    return torch.exp(-2 * a * (T - C)) * (-torch.expm1(-2 * a * C))


def _reml_terms(XtX, Xty, yty, logdetV, n):
    """-2 REML log-likelihood (phylolm's n2llh) from whitened cross-products."""
    d = XtX.shape[-1]
    L = torch.linalg.cholesky(XtX)
    beta = torch.cholesky_solve(Xty[..., None], L)[..., 0]
    rss = yty - (beta * Xty).sum(-1)
    s2 = rss / (n - d)
    ldXX = 2 * torch.log(L.diagonal(dim1=-2, dim2=-1)).sum(-1)
    return (n - d) * (LOG2PI + 1 + torch.log(s2)) + logdetV + ldXX, s2


def _species_stats(X, Y, species, k):
    """Sufficient statistics splitting samples into within-species deviations and
    (count-scaled) species sums: V = Z K Z' + s I acts as s on the former and as
    s + K~ on the latter, K~ = A^1/2 K A^1/2 with A the replicate counts."""
    Z = torch.nn.functional.one_hot(species, k).to(X.dtype)
    cnt = Z.sum(0)
    if bool((cnt == 0).any()):
        raise ValueError("every species needs at least one sample")
    ra = cnt.rsqrt()
    zx = ra[:, None] * (Z.T @ X)
    zy = (Y @ Z) * ra
    Xm = X - Z @ ((Z.T @ X) / cnt[:, None])
    Ym = Y - ((Y @ Z) / cnt) @ Z.T
    return dict(zx=zx, zy=zy, XXw=Xm.T @ Xm, Xyw=Ym @ X, yyw=(Ym * Ym).sum(1), ra=ra,
                n=X.shape[0], k=k)


def _species_objective(st, K_fn, u_s):
    """REML objective for V = Z K Z' + s I; K_fn(u, idx) gives the (k, k) or (B, k, k)
    species covariance, u_s(u) the log of s."""
    n, k = st["n"], st["k"]

    def f(u, idx):
        s = torch.exp(u_s(u))
        K = K_fn(u, idx)
        Kt = K / (st["ra"][:, None] * st["ra"][None, :])
        M = Kt + s[:, None, None] * torch.eye(k, dtype=s.dtype, device=s.device)
        L = torch.linalg.cholesky(M)
        B = len(idx)
        zx = torch.linalg.solve_triangular(L, st["zx"].expand(B, k, -1), upper=False)
        zy = torch.linalg.solve_triangular(L, st["zy"][idx][:, :, None], upper=False)[:, :, 0]
        XtX = st["XXw"] / s[:, None, None] + zx.transpose(1, 2) @ zx
        Xty = st["Xyw"][idx] / s[:, None] + (zx * zy[:, :, None]).sum(1)
        yty = st["yyw"][idx] / s + (zy * zy).sum(1)
        logdet = (n - k) * torch.log(s) + 2 * torch.log(L.diagonal(dim1=1, dim2=2)).sum(1)
        return _reml_terms(XtX, Xty, yty, logdet, n)

    return f


def _small_sym_eig_solve(H, g):
    """Smallest and largest-magnitude eigenvalues of symmetric H (B, k, k), and a function
    solving (H + shift I) x = g. Closed forms for k <= 2: batched eigh/solve go to cuSOLVER,
    whose workspace for hundreds of thousands of tiny matrices can exceed GPU memory."""
    k = H.shape[-1]
    if k == 1:
        ev = H[:, :, 0]
        return ev[:, 0], ev.abs()[:, 0], lambda sh: g / (H[:, 0, 0] + sh)[:, None]
    if k == 2:
        a, b, c = H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]
        m = (a + c) / 2
        r = torch.sqrt(((a - c) / 2) ** 2 + b * b)
        ev_min, ev_max = m - r, m + r

        def solve(sh):
            aa, cc = a + sh, c + sh
            det = aa * cc - b * b
            return torch.stack([(cc * g[:, 0] - b * g[:, 1]) / det, (aa * g[:, 1] - b * g[:, 0]) / det], 1)

        return ev_min, torch.maximum(ev_min.abs(), ev_max.abs()), solve
    ev = torch.linalg.eigvalsh(H)
    eye = torch.eye(k, dtype=H.dtype, device=H.device)
    return ev[:, 0], ev.abs().amax(1), \
        lambda sh: torch.linalg.solve(H + sh[:, None, None] * eye, g[:, :, None])[:, :, 0]


def _box_newton(f, u0, lo, hi, genes=None, max_iter=200, gtol=1e-9, dtol=1e-12, max_halvings=40):
    """Minimise f(u, genes) (one value per row) over boxes lo <= u <= hi per row, by projected Newton.

    Row b of u0 is a start for gene genes[b] (default: row b is gene b), so several
    starts per gene run as one batch. Exact gradient and Hessian by autograd; the
    Hessian of the free coordinates is shifted to be positive definite; Armijo
    backtracking on the projected path. The backtracking tries the full step first
    and then the halvings in runs of 8 per objective call, so an iteration rarely costs
    more than two calls: the sequential call count, not the arithmetic,
    is what bounds the time on a GPU. Returns u, the objective at u, and sigma^2.
    """
    u = u0.clone()
    B, k = u.shape
    dev = u.device
    genes = torch.arange(B, device=dev) if genes is None else genes
    active = torch.ones(B, dtype=torch.bool, device=dev)
    halv = 0.5 ** torch.arange(1, max_halvings, dtype=u.dtype, device=dev)
    for _ in range(max_iter):
        idx = torch.nonzero(active).flatten()
        if idx.numel() == 0:
            break
        gi = genes[idx]
        ua = u[idx].clone().requires_grad_(True)
        fa = f(ua, gi)[0]
        g = torch.autograd.grad(fa.sum(), ua, create_graph=True)[0]
        H = torch.stack([torch.autograd.grad(g[:, j].sum(), ua, retain_graph=True)[0]
                         for j in range(k)], 1).detach()
        g = g.detach()
        fa = fa.detach()
        ua = ua.detach()
        lo_a, hi_a = lo[idx], hi[idx]
        at_lo = (ua <= lo_a) & (g > 0)
        at_hi = (ua >= hi_a) & (g < 0)
        free = ~(at_lo | at_hi)
        pg = torch.where(free, g, torch.zeros_like(g))
        done = pg.abs().amax(1) < gtol
        # Newton direction on free coordinates
        ff = free[:, :, None] & free[:, None, :]
        Hf = torch.where(ff, H, torch.zeros_like(H)) + torch.diag_embed((~free).to(H.dtype))
        ev_min, ev_abs, solve = _small_sym_eig_solve(Hf, pg)
        # indefinite or near-singular Hessian: Levenberg shift, and cap the step at
        # 5 log-units so the line search starts from a sensible trial point
        shift = torch.where(ev_min > 1e-8 * ev_abs.clamp(min=1e-300), torch.zeros_like(ev_min),
                            ev_min.neg().clamp(min=0) + 1e-3 * (1 + pg.abs().amax(1)))
        d = -solve(shift)
        d = d * torch.clamp(5 / d.abs().amax(1).clamp(min=1e-300), max=1)[:, None]
        # Newton decrement: predicted decrease of f is about -g.d / 2
        done |= -(pg * d).sum(1) < dtol

        def armijo(cand, rows):
            fc = f(cand, gi[rows])[0].detach()
            return fc, torch.isfinite(fc) & (fc <= fa[rows] + 1e-4 * (g[rows] * (cand - ua[rows])).sum(1))

        unew, fnew = ua.clone(), fa.clone()
        accepted = torch.zeros_like(done)
        s1 = torch.nonzero(~done).flatten()
        cand = torch.minimum(torch.maximum(ua[s1] + d[s1], lo_a[s1]), hi_a[s1])
        fc, ok = armijo(cand, s1)
        unew[s1[ok]], fnew[s1[ok]] = cand[ok], fc[ok]
        accepted[s1[ok]] = True
        # halvings in runs of 8: most rejected steps settle within the first run
        s2 = s1[~ok]
        for h0 in range(0, halv.numel(), 8):
            if s2.numel() == 0:
                break
            hv = halv[h0:h0 + 8]
            J = hv.numel()
            cand = ua[s2, None] + hv[None, :, None] * d[s2, None]
            cand = torch.minimum(torch.maximum(cand, lo_a[s2, None]), hi_a[s2, None]).reshape(-1, k)
            fc, ok = armijo(cand, s2.repeat_interleave(J))
            ok, fc, cand = ok.reshape(-1, J), fc.reshape(-1, J), cand.reshape(-1, J, k)
            first = torch.argmax(ok.to(torch.int8), 1)  # first acceptable halving
            hit = ok.any(1)
            r = torch.arange(s2.numel(), device=dev)
            unew[s2[hit]], fnew[s2[hit]] = cand[r, first][hit], fc[r, first][hit]
            accepted[s2[hit]] = True
            s2 = s2[~hit]
        moved = ~done & accepted
        stalled = ~done & ~accepted
        small = moved & ((unew - ua).abs().amax(1) < 1e-12)
        u[idx] = torch.where(moved[:, None], unew, ua)
        finished = done | stalled | small
        active[idx[finished]] = False
    fu, s2 = f(u, genes)
    return u, fu.detach(), s2.detach()


def _multistart(f, starts, lo, hi):
    """_box_newton from every start at once; per gene, the best result (first start on ties)."""
    m = len(starts)
    G = starts[0].shape[0]
    genes = torch.arange(G, device=starts[0].device).repeat(m)
    u, fu, s2 = _box_newton(f, torch.cat(starts), lo.repeat(m, 1), hi.repeat(m, 1), genes=genes)
    best = torch.argmin(fu.reshape(m, G), 0)
    r = torch.arange(G, device=u.device)
    return u.reshape(m, G, -1)[best, r], fu.reshape(m, G)[best, r], s2.reshape(m, G)[best, r]


def _grid_starts(f, u0, lo, hi, n, m):
    """The m best points per gene among u0 and a grid over the box (n per coordinate)."""
    G, k = u0.shape
    idx = torch.arange(G, device=u0.device)
    with torch.no_grad():
        axes = [torch.linspace(float(lo[j]), float(hi[j]), n, dtype=u0.dtype, device=u0.device)
                for j in range(k)]
        pts = torch.cat([torch.cartesian_prod(*axes).reshape(-1, k)], 0)
        vals = torch.stack([f(p.expand(G, k), idx)[0] for p in pts], 1)
        vals = torch.where(torch.isfinite(vals), vals, torch.full_like(vals, float("inf")))
        order = torch.argsort(vals, dim=1)[:, :m - 1] if m > 1 else None
        starts = [u0]
        if m > 1:
            starts += [pts[order[:, j]] for j in range(m - 1)]
        best = pts[torch.argmin(vals, 1)]
        f0 = f(u0, idx)[0]
        starts[0] = torch.where((f0 <= vals.min(1).values)[:, None], u0, best) if m == 1 else u0
    return starts


def phylo_reml(y, design, C, species=None, model="BM", bounds=None, start=None, device=None,
               grid=None, starts=None):
    """Per-gene REML fits of a phylogenetic covariance model (phylolm, REML=TRUE).

    y is genes x samples (no missing values). C is the BM covariance of the species
    (tree tips) and species[i] the tip index of sample i; replicates of a species
    sit on zero-length branches. With species=None each sample is its own tip.
    Returns a dict of tensors (genes,): sigma2 and sigma2_error as phylolm reports
    them, alpha (OUfixedRoot), and n2llh (-2 REML log-likelihood; logLik = -n2llh/2).
    """
    Y = as_tensor(y, device)
    C = as_tensor(C, Y.device)
    X = as_tensor(design, Y.device)
    G, n = Y.shape
    k = C.shape[0]
    sp = torch.arange(n) if species is None else torch.as_tensor(np.asarray(species), dtype=torch.long)
    st = _species_stats(X, Y, sp.to(Y.device), k)
    b = phylode_bounds(C) if bounds is None else bounds
    T = float(C.diagonal().max())
    if grid is None:
        grid = 200 if model == "BM" else 25
    if starts is None:
        starts = 1 if model == "BM" else 4
    if model == "BM":
        f = _species_objective(st, lambda u, idx: C, lambda u: u[:, 0])
        lo = torch.tensor([math.log(b["sigma2_error"][0])], dtype=DTYPE)
        hi = torch.tensor([math.log(b["sigma2_error"][1])], dtype=DTYPE)
        u0 = torch.tensor([0.0], dtype=DTYPE) if start is None else torch.log(torch.as_tensor(start, dtype=DTYPE))
    elif model == "OUfixedRoot":
        f = _species_objective(st, lambda u, idx: ou_fixed_root_cov(C, torch.exp(u[:, 0]), T),
                               lambda u: u[:, 1])
        lo = torch.tensor([math.log(b["alpha"][0]), math.log(b["sigma2_error"][0])], dtype=DTYPE)
        hi = torch.tensor([math.log(b["alpha"][1]), math.log(b["sigma2_error"][1])], dtype=DTYPE)
        # phylolm's start: alpha = 0.5 / mean tip height, sigma2_error ratio = 1
        u0 = torch.tensor([math.log(0.5 / T), 0.0], dtype=DTYPE) if start is None else \
            torch.log(torch.as_tensor(start, dtype=DTYPE))
    else:
        raise ValueError("model must be 'BM' or 'OUfixedRoot'")
    lo, hi = lo.to(Y.device).expand(G, -1), hi.to(Y.device).expand(G, -1)
    u0 = torch.minimum(torch.maximum(u0.to(Y.device).expand(G, -1), lo), hi)
    u, n2llh, s2 = _multistart(f, _grid_starts(f, u0, lo[0], hi[0], grid, starts), lo, hi)
    out = dict(n2llh=n2llh)
    if model == "BM":
        out.update(sigma2=s2, sigma2_error=torch.exp(u[:, 0]) * s2)
    else:
        alpha = torch.exp(u[:, 0])
        out.update(alpha=alpha, sigma2=2 * alpha * s2, sigma2_error=torch.exp(u[:, 1]) * s2)
    return out


def mean_trim2(x, trim):
    """phyloDE's mean_trim: drop floor(n * trim[0]) lowest and floor(n * trim[1]) highest."""
    x = np.sort(np.asarray(x, dtype=float)[~np.isnan(x)])
    n = x.size
    if max(trim) >= 0.5:
        return float(np.median(x))
    lo = int(math.floor(n * trim[0]))
    hi = n - int(math.floor(n * trim[1]))
    return float(np.mean(x[lo:hi]))


def _rho_prime(alpha, T):
    a = np.asarray(alpha, dtype=float)
    out = np.ones_like(a)
    pos = a > np.finfo(float).eps
    out[pos] = -np.expm1(-2 * a[pos] * T) / (2 * a[pos] * T)
    out[np.isnan(a)] = np.nan
    return out


def _lambda_transform_cov(V, lam):
    """Pagel's lambda on a tree with covariance V, then rescaled to unit height."""
    d = V.diagonal()
    W = lam * V + (1 - lam) * torch.diag(d)
    return W / d.max()


def phylode_consensus(fits, C, model="BM", trim=(0.25, 0.05), bounds=None):
    """phyloDE's consensus tree from per-gene fits (phylo_reml output).

    Returns the consensus covariance V (unit height), the consensus parameters
    and the per-gene transformed values that were averaged.
    """
    C = as_tensor(C).cpu()
    T = float(C.diagonal().max())
    s2 = fits["sigma2"].cpu().numpy()
    s2e = fits["sigma2_error"].cpu().numpy()
    if model == "BM":
        lam_g = s2 * T / (s2e + s2 * T)
        a_lam = np.arctanh(lam_g)
        lam = math.tanh(mean_trim2(a_lam, trim))
        V = _lambda_transform_cov(C, lam)
        return dict(V=V, lambda_error=lam, atanh_lambda_error=a_lam)
    if model != "OUfixedRoot":
        raise ValueError("model must be 'BM' or 'OUfixedRoot'")
    b = phylode_bounds(C) if bounds is None else bounds
    alpha_g = fits["alpha"].cpu().numpy()
    trans_alpha = np.arctanh(np.maximum(-1, 1 - _rho_prime(alpha_g, T)))
    H = -np.expm1(-2 * alpha_g * T)
    tilde_t = H / (2 * alpha_g)
    lam_g = s2 * tilde_t / (s2e + s2 * tilde_t)
    a_lam = np.arctanh(np.maximum(-1, lam_g))
    target = 1 - math.tanh(mean_trim2(trans_alpha, trim))
    lo, hi = b["alpha"]

    def g(a):
        return float(_rho_prime(np.array([a]), T)[0]) - target

    alpha = zeroin(g, lo, hi, g(lo), g(hi), np.finfo(float).eps ** 0.5)
    lam = math.tanh(mean_trim2(a_lam, trim))
    Vou = ou_fixed_root_cov(C, torch.tensor([alpha], dtype=DTYPE))[0]
    V = _lambda_transform_cov(Vou, lam)
    return dict(V=V, alpha=alpha, lambda_error=lam, trans_alpha=trans_alpha, atanh_lambda_error=a_lam)


def _dense_objective(X, Y, cov_fn):
    """REML objective for a per-gene covariance V = cov_fn(u) of shape (B, n, n)."""
    n = X.shape[0]

    def f(u, idx):
        V = cov_fn(u)
        L, info = torch.linalg.cholesky_ex(V)
        bad = info != 0
        L = torch.where(bad[:, None, None], torch.eye(n, dtype=V.dtype, device=V.device), L)
        Xw = torch.linalg.solve_triangular(L, X.expand(len(idx), n, X.shape[1]), upper=False)
        yw = torch.linalg.solve_triangular(L, Y[idx][:, :, None], upper=False)[:, :, 0]
        XtX = Xw.transpose(1, 2) @ Xw
        Xty = (Xw * yw[:, :, None]).sum(1)
        yty = (yw * yw).sum(1)
        logdet = 2 * torch.log(L.diagonal(dim1=1, dim2=2)).sum(1)
        val, s2 = _reml_terms(XtX, Xty, yty, logdet, n)
        # a covariance that is not numerically positive definite is outside the domain
        return torch.where(bad, torch.full_like(val, float("inf")), val), s2

    return f


def _ar1_whiten(A, phi, gap):
    """Whiten A (B, n, m) under corr phi^|t_i - t_j| for sorted positions with gaps gap (n - 1,):
    the AR(1) process is Markov, so w_1 = a_1 and w_i = (a_i - phi^g a_(i-1)) / sqrt(1 - phi^(2g)).
    Returns the whitened A and log|R|."""
    rho = phi[:, None] ** gap  # (B, n - 1)
    p = phi[:, None]
    v = torch.where(gap == 1, (1 - p) * (1 + p), 1 - (p * p) ** gap)  # 1 - phi^(2 gap)
    rest = (A[:, 1:] - rho[:, :, None] * A[:, :-1]) * v.rsqrt()[:, :, None]
    return torch.cat([A[:, :1], rest], 1), torch.log(v).sum(1)


def ar1_reml(y, design, positions=None, device=None, grid=60):
    """Per-gene REML fit of an AR(1) correlation, as nlme::gls(correlation=corAR1(),
    method="REML"), for samples at distinct integer positions (default 0..n-1).

    Returns per-gene phi, sigma, coefficients, var_beta and the REML logLik.
    """
    Y = as_tensor(y, device)
    X = as_tensor(design, Y.device)
    G, n = Y.shape
    pos = torch.arange(n, dtype=DTYPE, device=Y.device) if positions is None else as_tensor(positions, Y.device)
    o = torch.argsort(pos)
    Y, X, pos = Y[:, o], X[o], pos[o]
    gap = pos.diff()
    if bool((gap <= 0).any()):
        raise ValueError("positions must be distinct")

    def terms(phi, idx):
        Xw, logdet = _ar1_whiten(X.expand(len(idx), n, X.shape[1]), phi, gap)
        yw, _ = _ar1_whiten(Y[idx][:, :, None], phi, gap)
        return Xw, yw[:, :, 0], logdet

    def f(u, idx):
        Xw, yw, logdet = terms(torch.tanh(u[:, 0]), idx)
        return _reml_terms(Xw.transpose(1, 2) @ Xw, (Xw * yw[:, :, None]).sum(1), (yw * yw).sum(1), logdet, n)

    lo = torch.full((G, 1), -10.0, dtype=DTYPE, device=Y.device)
    hi = torch.full((G, 1), 10.0, dtype=DTYPE, device=Y.device)
    u0 = torch.zeros(G, 1, dtype=DTYPE, device=Y.device)
    u, n2llh, s2 = _multistart(f, _grid_starts(f, u0, lo[0], hi[0], grid, 2), lo, hi)
    phi = torch.tanh(u[:, 0])
    Xw, yw, _ = terms(phi, torch.arange(G, device=Y.device))
    inv = torch.linalg.inv(Xw.transpose(1, 2) @ Xw)
    beta = (inv @ (Xw.transpose(1, 2) @ yw[:, :, None]))[:, :, 0]
    return dict(phi=phi, sigma=s2.sqrt(), coefficients=beta,
                var_beta=s2[:, None, None] * inv, logLik=-n2llh / 2)


def split_replicates(C, tol=1e-9):
    """Species-level covariance and sample -> species index from a sample-level BM
    covariance in which replicates hang on (near) zero-length branches."""
    C = np.asarray(C.cpu() if isinstance(C, torch.Tensor) else C, dtype=float)
    n = C.shape[0]
    species = -np.ones(n, dtype=int)
    reps = []
    for i in range(n):
        if species[i] < 0:
            same = (C[i] >= C[i, i] - tol) & (species < 0)
            species[same] = len(reps)
            reps.append(i)
    return torch.as_tensor(C[np.ix_(reps, reps)]), species


def _alpha_from_t(t, T, lo, hi):
    """alpha with 1 - rho'(alpha) = t (phyloDE's transformed alpha before atanh), by bisection
    in log(alpha) within [lo, hi]."""
    a, b = np.full(t.shape, math.log(lo)), np.full(t.shape, math.log(hi))
    for _ in range(200):
        m = (a + b) / 2
        low = 1 - _rho_prime(np.exp(m), T) < t
        a, b = np.where(low, m, a), np.where(low, b, m)
    return np.exp((a + b) / 2)


def phylo_eb_grid(C, model="OUfixedRoot", n_alpha=20, n_lambda=30, bounds=None):
    """Grid of unit-height covariances V(alpha, lambda) = (lambda Vtree + (1 - lambda) diag) / max diag,
    phyloDE's lambda-transformed tree. lambda is uniform on the logit scale over [-6, 6]; for OU,
    alpha is uniform in 1 - rho'(alpha) (0 is BM, 1 a star tree) at grid midpoints."""
    C = as_tensor(C).cpu()
    T = float(C.diagonal().max())
    lam = torch.sigmoid(torch.linspace(-6, 6, n_lambda, dtype=DTYPE))
    if model == "BM":
        trees, alpha = C[None], torch.full((1,), float("nan"), dtype=DTYPE)
    elif model == "OUfixedRoot":
        b = phylode_bounds(C) if bounds is None else bounds
        t = (np.arange(n_alpha) + 0.5) / n_alpha
        alpha = torch.as_tensor(_alpha_from_t(t, T, *b["alpha"]), dtype=DTYPE)
        trees = ou_fixed_root_cov(C, alpha, T)
    else:
        raise ValueError("model must be 'BM' or 'OUfixedRoot'")
    V = torch.stack([_lambda_transform_cov(tr, lm) for tr in trees for lm in lam])
    a_grid = alpha.repeat_interleave(n_lambda)
    l_grid = lam.repeat(len(trees))
    return dict(V=V, alpha=a_grid, lambda_error=l_grid)


def _grid_n2llh(Y, X, V, budget=2e7):
    """-2 REML log-likelihood of every gene (rows of Y) under every covariance V[k]: (G, K)."""
    G, n = Y.shape
    K = V.shape[0]
    kc = max(1, int(budget // (n * G)))
    out = []
    for s in range(0, K, kc):
        L = torch.linalg.cholesky(V[s:s + kc])
        Xw = torch.linalg.solve_triangular(L, X.expand(len(L), -1, -1), upper=False)
        Yw = torch.linalg.solve_triangular(L, Y.T.expand(len(L), -1, -1), upper=False)
        XtX = (Xw.transpose(1, 2) @ Xw)[:, None]
        Xty = Yw.transpose(1, 2) @ Xw
        yty = (Yw * Yw).sum(1)
        logdet = 2 * torch.log(L.diagonal(dim1=1, dim2=2)).sum(1)[:, None]
        out.append(_reml_terms(XtX, Xty, yty, logdet, n)[0].T)
    return torch.cat(out, 1)


def _npmle_squarem(loglik, max_iter, tol, prior_count=None):
    """Mixture weights pi over K components maximising mean_g log sum_k pi_k exp(loglik[g, k])
    (+ sum_k c_k log pi_k / G with prior_count c, a Dirichlet(c + 1) penalty as in ashr),
    by EM accelerated with SQUAREM (Varadhan and Roland 2008, scheme S3), monotone by fallback.
    Stops when the KKT condition max_k grad_k <= (1 + tol) lambda holds, grad the gradient
    of the objective and lambda = 1 + sum(c) / G its value at the optimum on the support;
    without a penalty that caps the gap to the optimum at log(1 + tol)."""
    G, K = loglik.shape
    m = loglik.amax(1, keepdim=True)
    Lik = torch.exp(loglik - m)
    off = float(m.mean())
    c = torch.zeros(K, dtype=loglik.dtype, device=loglik.device) if prior_count is None else \
        torch.as_tensor(prior_count, dtype=loglik.dtype, device=loglik.device)
    lam = 1 + float(c.sum()) / G
    pos = c > 0

    def em(p):
        lp = Lik @ p
        data = Lik.T @ (1 / lp)
        grad = data / G + torch.where(pos, c / (G * p), torch.zeros_like(c))
        pen = float((c[pos] * torch.log(p[pos])).sum()) / G
        return (p * data + c) / (G + c.sum()), float(torch.log(lp).mean()) + off + pen, \
            float(grad.max()) / lam

    p = torch.full((K,), 1 / K, dtype=loglik.dtype, device=loglik.device)
    for it in range(max_iter):
        p1, f, kkt = em(p)
        if kkt <= 1 + tol:
            break
        p2, f1, _ = em(p1)
        r = p1 - p
        v = p2 - p1 - r
        a = min(-float(r.norm() / v.norm().clamp(min=1e-300)), -1.0)
        q = p - 2 * a * r + a * a * v
        # Pull the step back towards a = -1 (where q = p2) until it is feasible: clamping at
        # zero instead would make a component unrecoverable under the multiplicative EM update.
        while bool((q <= 0).any()) and a < -1.0001:
            a = (a - 1) / 2
            q = p - 2 * a * r + a * a * v
        if bool((q <= 0).any()):
            q = p2
        q, fq, _ = em(q / q.sum())
        # em(.) reports the objective at its input; compare the extrapolated point with p1
        p = q if fq >= f1 else p2
    return p, f, it + 1


def phylo_eb(y, design, C, model="OUfixedRoot", n_alpha=20, n_lambda=30, bounds=None, device=None,
             max_iter=10000, tol=1e-4):
    """Per-gene phylogenetic covariances by empirical Bayes over a grid of (alpha, lambda).

    Each gene's REML likelihood (sigma^2 profiled out) is evaluated at every grid
    covariance; a prior over the grid is estimated by maximising the marginal
    likelihood over genes (nonparametric MLE, by EM); each gene's covariance is its
    posterior mean of V. Genes whose likelihood is flat in alpha get the prior's
    average, which is what keeps the per-gene estimate well posed with few species.

    Returns V (genes, n, n) for lm_fit(sample_cov=V), the grid, the prior weights,
    posterior means of lambda and of t = 1 - rho'(alpha) (OU), and the per-gene
    posterior weights.
    """
    Y = as_tensor(y, device)
    X = as_tensor(design, Y.device)
    grid = phylo_eb_grid(C, model, n_alpha, n_lambda, bounds)
    Vk = grid["V"].to(Y.device)
    loglik = -_grid_n2llh(Y, X, Vk) / 2
    K = Vk.shape[0]
    pi, ll, it = _npmle_squarem(loglik, max_iter, tol)
    logpi = torch.log(pi)
    post = torch.softmax(loglik + logpi, 1)
    n = Vk.shape[1]
    V = (post @ Vk.reshape(K, n * n)).reshape(-1, n, n)
    out = dict(V=V, prior=logpi.exp(), posterior=post, grid=grid, marginal_loglik=ll, iterations=it + 1,
               lambda_error=post @ grid["lambda_error"].to(Y.device))
    if model == "OUfixedRoot":
        T = float(as_tensor(C).diagonal().max())
        t = torch.as_tensor(1 - _rho_prime(grid["alpha"].numpy(), T), dtype=DTYPE, device=Y.device)
        out["t_alpha"] = post @ t
    return out


def phylo_eb_pvalues(y, design, eb, trend=False, eps=1e-8):
    """Moderated-t p-values averaged over each gene's posterior on the EB grid: sum_k w_gk p_gk,
    with p_gk from lm_fit(sample_cov=V_k) + ebayes over the prior's support points.

    Under flat priors on the coefficients this is twice the posterior probability of the
    wrong sign, so it carries the uncertainty in V that a plug-in covariance ignores.
    Returns (genes, coefficients).
    """
    from .ebayes import ebayes
    from .lmfit import lm_fit

    support = torch.nonzero(eb["prior"] > eps).flatten()
    w = eb["posterior"][:, support]
    w = w / w.sum(1, keepdim=True)
    p = 0
    for j, k in enumerate(support.tolist()):
        fit = ebayes(lm_fit(y, design, sample_cov=eb["grid"]["V"][k]), trend=trend)
        p = p + w[:, j:j + 1].to(fit.p_value.device) * fit.p_value
    return p


def _t_scale_nodes(df, Q):
    """Scale mixture of normals for the t with per-gene df (G,): a t_df variable is
    N(0, 1 / tau), tau ~ Gamma(df / 2, rate df / 2), integrated by generalized Gauss-Laguerre
    quadrature. Returns sd multipliers and log weights, each (G, Q). The tail probability beyond
    the two-sided 1e-5 t quantile is within 1% for df >= 16 with Q = 16 and for df >= 8 with
    Q = 64; below df 8 the far tails are underweighted."""
    from scipy.special import gammaln, roots_genlaguerre

    df = np.minimum(np.asarray(df, dtype=float), 1e6)
    sd = np.empty((df.size, Q))
    lw = np.empty((df.size, Q))
    for d in np.unique(df):
        z, w = roots_genlaguerre(Q, d / 2 - 1)
        i = df == d
        sd[i] = np.sqrt(d / 2 / z)
        lw[i] = np.log(w) - gammaln(d / 2)
    return sd, lw


def phylo_eb_shrink(y, design, eb, coef=-1, null_weight=10.0, grid_mult=math.sqrt(2), trend=False,
                    eps=1e-8, max_iter=100000, tol=1e-8, n_sigma=None):
    """Adaptive shrinkage (ashr/mashr style) of one coefficient under the EB covariance prior.

    Each gene's covariance is one of the grid covariances V_k, with the prior and per-gene
    REML weights from phylo_eb; the coefficient has prior w_0 delta_0 + sum_l w_l N(0, sigma_l^2)
    on a geometric grid of sigma_l, with w estimated by maximum marginal likelihood (and a
    Dirichlet penalty of null_weight on w_0, as ashr). Given V_k the GLS estimate is taken as
    N(beta, s_k^2), s_k from lm_fit + ebayes with that covariance. The REML likelihood and the
    GLS estimate are independent pieces of the full likelihood, so the posterior over (k, l)
    is proportional to pi_k L_k(REML) w_l T(bhat_k; 0, s_k, sigma_l), the moderated-t likelihood
    (as a scale mixture of normals over the posterior of the residual variance, by Gauss-Laguerre
    quadrature with n_sigma nodes: 16 when every df_total >= 16, else 64)
    convolved with N(0, sigma_l^2).

    Returns lfsr (local false sign rate), svalue (mean lfsr of the genes at least as
    significant: calling genes with svalue < q gives an expected false sign rate below q),
    the posterior mean and P(beta = 0), and the fitted prior.
    """
    from .ebayes import ebayes
    from .lmfit import lm_fit

    support = torch.nonzero(eb["prior"] > eps).flatten()
    logpost = torch.log(eb["posterior"][:, support].clamp(min=1e-300))
    # The moderated t as the likelihood of the estimate: given V_k, bhat ~ N(beta, sigma^2 u) with
    # s2_post / sigma^2 ~ Gamma(df / 2, rate df / 2) (df = df_total), a scale mixture of normals
    bh, sk, df = [], [], []
    for k in support.tolist():
        fit = ebayes(lm_fit(y, design, sample_cov=eb["grid"]["V"][k]), trend=trend)
        j = coef % fit.coefficients.shape[1]
        bh.append(fit.coefficients[:, j])
        sk.append(fit.stdev_unscaled[:, j] * fit.s2_post.sqrt())
        df.append(torch.as_tensor(fit.df_total).expand(fit.coefficients.shape[0]))
    bh = torch.stack(bh, 1).to(logpost)
    sk = torch.stack(sk, 1).to(logpost)
    df = torch.stack(df, 1).to(logpost)
    Q = n_sigma if n_sigma is not None else (16 if float(df.min()) >= 16 else 64)
    out = _ash_mixture(logpost, bh, sk, null_weight, grid_mult, max_iter, tol, df=df, n_sigma=Q)
    out["null_weight"] = null_weight
    return out


def _ash_mixture(logpost, bh, sk, null_weight=10.0, grid_mult=math.sqrt(2), max_iter=100000, tol=1e-8,
                 df=None, n_sigma=16):
    """Normal means with a covariance mixture: gene g is in component k with log weight
    logpost[g, k] (up to a per-gene constant), where its estimate is bh[g, k] ~ N(beta, sk[g, k]^2),
    or with df (genes x K) a t with df[g, k] degrees of freedom and scale sk[g, k], as a scale mixture
    of n_sigma normals (_t_scale_nodes); beta has the ashr prior w_0 delta_0 + sum_l w_l N(0, sigma_l^2).
    With one normal component this is ashr::ash(mixcompdist="normal") with its default grid and
    null weight. Everything is done in chunks of genes, so memory does not grow with G K n_sigma."""
    G, K = bh.shape
    Q = 1 if df is None else n_sigma

    def comps(sl):
        """Per-gene log weights, estimates and sds of the K * Q normal components, (g, K * Q)."""
        if df is None:
            return logpost[sl], bh[sl], sk[sl]
        g = bh[sl].shape[0]
        mult, lw = _t_scale_nodes(df[sl].reshape(-1).cpu().numpy(), Q)
        mult = torch.as_tensor(mult, dtype=bh.dtype, device=bh.device).reshape(g, K, Q)
        lw = torch.as_tensor(lw, dtype=bh.dtype, device=bh.device).reshape(g, K, Q)
        return ((logpost[sl, :, None] + lw).reshape(g, -1), bh[sl, :, None].expand(g, K, Q).reshape(g, -1),
                (sk[sl, :, None] * mult).reshape(g, -1))

    chunks = [slice(i, i + max(1, int(2e6 // (K * Q)))) for i in range(0, G, max(1, int(2e6 // (K * Q))))]
    smin, big = math.inf, -math.inf
    for sl in chunks:
        _, b, s = comps(sl)
        smin, big = min(smin, float(s.min())), max(big, float((b ** 2 - s ** 2).max()))
    smin /= 10
    smax = 2 * math.sqrt(big) if big > 0 else 8 * smin
    n_sig = int(math.ceil(math.log(smax / smin) / math.log(grid_mult))) + 1
    sig = torch.cat([torch.zeros(1, dtype=bh.dtype),
                     smax * grid_mult ** -torch.arange(n_sig, dtype=bh.dtype).flip(0)]).to(bh.device)
    step = max(1, int(2e7 // (K * Q * len(sig))))
    chunks = [slice(i, i + step) for i in range(0, G, step)]

    def logn(b, s):
        tot = s[:, :, None] ** 2 + sig ** 2
        return -0.5 * (math.log(2 * math.pi) + torch.log(tot) + b[:, :, None] ** 2 / tot)  # (g, KQ, L)

    A = []
    for sl in chunks:
        lp, b, s = comps(sl)
        A.append(torch.logsumexp(lp[:, :, None] + logn(b, s), 1))
    A = torch.cat(A)
    pc = torch.zeros(len(sig), dtype=bh.dtype, device=bh.device)
    pc[0] = null_weight - 1
    w, _, _ = _npmle_squarem(A, max_iter, tol, prior_count=pc)
    logw = torch.log(w.clamp(min=1e-300))
    p0, pneg, pm = [], [], []
    for sl in chunks:
        lp, b, s = comps(sl)
        r = lp[:, :, None] + logw + logn(b, s)
        r = torch.softmax(r.reshape(r.shape[0], -1), 1).reshape(r.shape)
        s2, g2 = s[:, :, None] ** 2, sig[1:] ** 2
        v = 1 / (1 / s2 + 1 / g2)
        m = v * b[:, :, None] / s2
        p0.append(r[:, :, 0].sum(1))
        pneg.append((r[:, :, 1:] * torch.special.ndtr(-m / v.sqrt())).sum((1, 2)))
        pm.append((r[:, :, 1:] * m).sum((1, 2)))
    p0, pneg, pm = torch.cat(p0), torch.cat(pneg), torch.cat(pm)
    ppos = (1 - p0 - pneg).clamp(min=0)
    lfsr = torch.minimum(p0 + ppos, p0 + pneg).clamp(max=1)
    order = torch.argsort(lfsr)
    sval = torch.empty_like(lfsr)
    sval[order] = torch.cumsum(lfsr[order], 0) / torch.arange(1, len(lfsr) + 1, dtype=lfsr.dtype,
                                                                   device=lfsr.device)
    return dict(lfsr=lfsr, svalue=sval, posterior_mean=pm, p_null=p0,
                prior_weights=w, prior_sd=sig)
