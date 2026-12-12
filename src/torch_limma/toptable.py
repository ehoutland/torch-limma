"""limma::topTable."""

import numpy as np
import pandas as pd

from . import _rstats as R
from .ebayes import _np, f_stat


def top_table(fit, coef=None, number=10, adjust_method="BH", sort_by="B", p_value=1.0, lfc=0.0,
              confint=False):
    """Table of top genes. coef is a 0-based column index, a name, or a list of them (F-test)."""
    if fit.t is None and fit.F is None:
        raise ValueError("Need to run ebayes first")
    names = fit.coef_names or [f"Coef{j + 1}" for j in range(fit.coefficients.shape[1])]
    if coef is None:
        coef = [j for j, nm in enumerate(names) if nm != "(Intercept)"]
    if isinstance(coef, (list, tuple)):
        coef = [names.index(c) if isinstance(c, str) else c for c in coef]
        coef = list(dict.fromkeys(coef))
        if len(coef) == 1:
            coef = coef[0]
    elif isinstance(coef, str):
        coef = names.index(coef)
    ids = np.asarray(fit.genes if fit.genes is not None else np.arange(fit.coefficients.shape[0]))
    if isinstance(coef, list):
        return _top_table_f(fit, coef, ids, names, number, adjust_method,
                            "F" if sort_by == "B" else sort_by, p_value, lfc)
    return _top_table_t(fit, coef, ids, number, adjust_method, sort_by, p_value, lfc, confint)


def _top_table_t(fit, coef, ids, number, adjust_method, sort_by, p_value, lfc, confint):
    M = _np(fit.coefficients)[:, coef]
    t = _np(fit.t)[:, coef]
    P = _np(fit.p_value)[:, coef]
    B = _np(fit.lods)[:, coef]
    A = None if fit.amean is None else _np(fit.amean)
    adj = R.p_adjust(P, adjust_method)
    sort_by = {"M": "logFC", "A": "AveExpr", "Amean": "AveExpr", "T": "t", "p": "P"}.get(sort_by, sort_by)
    cols = {"logFC": M}
    if confint:
        alpha = (1 + confint) / 2 if not isinstance(confint, bool) else 0.975
        me = np.sqrt(_np(fit.s2_post)) * _np(fit.stdev_unscaled)[:, coef] * R.qt(alpha, _np(fit.df_total))
        cols["CI.L"] = M - me
        cols["CI.R"] = M + me
    if A is not None:
        cols["AveExpr"] = A
    cols.update({"t": t, "P.Value": P, "adj.P.Val": adj, "B": B})
    if p_value < 1 or lfc > 0:
        sig = (adj <= p_value) & (np.abs(M) >= lfc)
        if not sig.any():
            return pd.DataFrame()
        cols = {k: v[sig] for k, v in cols.items()}
        ids = ids[sig]
    n = len(ids)
    number = min(number, n)
    if number < 1:
        return pd.DataFrame()
    ord_ = {
        "logFC": lambda: R.order(np.abs(cols["logFC"]), decreasing=True),
        "AveExpr": lambda: R.order(cols["AveExpr"], decreasing=True),
        "P": lambda: R.order(cols["P.Value"]),
        "t": lambda: R.order(np.abs(cols["t"]), decreasing=True),
        "B": lambda: R.order(cols["B"], decreasing=True),
        "none": lambda: np.arange(n),
    }[sort_by]()
    top = ord_[:number]
    return pd.DataFrame({k: v[top] for k, v in cols.items()}, index=ids[top])


def _top_table_f(fit, coef, ids, names, number, adjust_method, sort_by, p_value, lfc):
    if fit.F is None:
        raise ValueError("F-statistics not found in fit")
    M = _np(fit.coefficients)[:, coef]
    names = [names[j] for j in coef]
    Fs = _np(fit.F)
    Fp = _np(fit.F_p_value)
    if len(coef) < fit.coefficients.shape[1]:
        # Subsetting columns regenerates F, as limma's [.MArrayLM does
        cov = _np(fit.cov_coefficients)
        if cov.shape[0] != fit.coefficients.shape[1]:
            raise ValueError("cannot subset coefficients of a rank-deficient fit")
        Fs, df1 = f_stat(fit.t[:, coef], cov[np.ix_(coef, coef)])
        Fs = _np(Fs)
        df2 = np.asarray(_np(fit.df_residual) + fit.df_prior if np.isscalar(fit.df_prior)
                         else _np(fit.df_residual) + _np(fit.df_prior))
        Fp = R.pchisq(df1 * Fs, df1, lower=False) if df2.flat[0] > 1e6 else R.pf(Fs, df1, df2, lower=False)
    A = None if fit.amean is None else _np(fit.amean)
    adj = R.p_adjust(Fp, adjust_method)
    if lfc > 0 or p_value < 1:
        big = (np.abs(M) > lfc).sum(1) > 0 if lfc > 0 else np.ones(len(ids), bool)
        sig = np.nan_to_num(adj, nan=np.inf) <= p_value if p_value < 1 else np.ones(len(ids), bool)
        keep = big & sig
        M, Fs, Fp, adj, ids = M[keep], Fs[keep], Fp[keep], adj[keep], ids[keep]
        A = None if A is None else A[keep]
    number = min(number, len(ids))
    if number < 1:
        return pd.DataFrame()
    o = R.order(Fp)[:number] if sort_by == "F" else np.arange(number)
    cols = {nm: M[o, j] for j, nm in enumerate(names)}
    if A is not None:
        cols["AveExpr"] = A[o]
    cols.update({"F": Fs[o], "P.Value": Fp[o], "adj.P.Val": adj[o]})
    return pd.DataFrame(cols, index=ids[o])
