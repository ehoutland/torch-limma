import numpy as np
import pytest
import torch
from _compare import assert_close, assert_fit_matches
from fixtures import load_fixture

from torch_limma import ebayes, lm_fit, lowess, top_table, voom

FX = load_fixture("voom")
INP = FX["inputs"]


@pytest.mark.parametrize("case,kw", [
    ("voom", {}),
    ("voom_libsize_span0.3_nonadaptive", dict(lib_size=INP["lib_size"], span=0.3, adaptive_span=False)),
])
def test_voom(case, kw):
    v = voom(INP["counts"], INP["design"], **kw)
    out = FX["outputs"][case]
    assert_close(v.E, out["E"], "E")
    assert_close(v.weights, out["weights"], "weights")
    assert_close(v.lib_size, out["lib.size"], "lib.size")
    if kw.get("adaptive_span", True):
        assert v.span == pytest.approx(out["span"], rel=1e-15)
    else:
        assert v.span is None
    assert_close(v.voom_xy[0], out["voom.xy"]["x"], "voom.xy$x")
    assert_close(v.voom_xy[1], out["voom.xy"]["y"], "voom.xy$y")
    assert_close(v.voom_line[0], out["voom.line"]["x"], "voom.line$x")
    assert_close(v.voom_line[1], out["voom.line"]["y"], "voom.line$y")


def test_voom_downstream():
    v = voom(INP["counts"], INP["design"])
    genes = FX["outputs"]["topTable_coef2"]["ID"]  # rownames of the filtered counts
    fit = ebayes(lm_fit(v.E, INP["design"], weights=v.weights, genes=genes, coef_names=["(Intercept)", "cgrouptrt"]))
    assert_fit_matches(fit, FX["outputs"]["lmFit_eBayes"])
    tt = top_table(fit, 1, number=float("inf"), sort_by="none")
    exp = dict(FX["outputs"]["topTable_coef2"])
    assert list(tt.index) == list(exp.pop("ID"))
    exp.pop("_row", None)
    for k, val in exp.items():
        assert_close(tt[k].to_numpy(), val, k)


@pytest.mark.parametrize("case,kw", [("f0.5", dict(f=0.5)), ("f0.3_iter0", dict(f=0.3, iter=0)), ("default", {})])
def test_lowess(case, kw):
    lx = load_fixture("lowess")
    x, y = lowess(lx["inputs"]["x"], lx["inputs"]["y"], **kw)
    assert_close(x, lx["outputs"][case]["x"])
    assert_close(y, lx["outputs"][case]["y"])


def test_vectorised_clowess_matches_loop():
    """The vectorised clowess (used on GPU) equals the loop version, with ties and robustness steps."""
    import importlib

    lw = importlib.import_module("torch_limma.lowess")
    rng = np.random.default_rng(11)
    for n, f, digits in [(50, 2 / 3, 1), (3000, 0.5, 2), (20000, 0.3, 6)]:
        x = np.sort(np.round(rng.normal(5, 2, n), digits))
        y = np.sqrt(np.abs(rng.normal(1, 0.3, n))) + 0.05 * x
        delta = 0.01 * (x[-1] - x[0])
        ref = lw._clowess_loop(x, y, f, 3, delta)
        vec = lw.clowess(torch.as_tensor(x), torch.as_tensor(y), f, 3, delta).numpy()
        assert np.abs(vec - ref).max() < 1e-12
