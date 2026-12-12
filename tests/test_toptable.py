import numpy as np
import pytest
from _compare import assert_close
from fixtures import load_fixture

from torch_limma import contrasts_fit, ebayes, lm_fit, top_table

COEFS = ["(Intercept)", "groupB", "groupC", "x"]
CONTRASTS = ["BvsA", "CvsA", "CvsB"]


def assert_table(got, expected):
    expected = dict(expected)
    ids = expected.pop("ID")
    expected.pop("_row", None)
    assert list(got.index) == list(ids)
    assert list(got.columns) == list(expected)
    for k, v in expected.items():
        assert_close(got[k].to_numpy(), v, k)


def fits(fx):
    inp = fx["inputs"]
    genes = [f"g{i:03d}" for i in range(1, inp["y"].shape[0] + 1)]
    fit = lm_fit(inp["y"], inp["design"], weights=inp.get("weights"), genes=genes, coef_names=COEFS)
    return ebayes(fit), ebayes(contrasts_fit(fit, inp["contrasts"], CONTRASTS))


@pytest.mark.parametrize("name", ["ols", "ols_na", "ols_weights", "ols_array_weights", "ols_na_weights"])
def test_top_table_cases(name):
    fx = load_fixture(name)
    eb, ebc = fits(fx)
    out = fx["outputs"]
    assert_table(top_table(eb, "groupB", number=np.inf, sort_by="none"), out["topTable_coef2"])
    assert_table(top_table(eb, 1, number=np.inf, sort_by="none", confint=0.9), out["topTable_coef2_confint"])
    assert_table(top_table(ebc, number=np.inf, sort_by="none"), out["topTable_F_contrasts"])


OPTIONS = {
    "sort_B": dict(sort_by="B"),
    "sort_P": dict(sort_by="P"),
    "sort_logFC": dict(sort_by="logFC"),
    "sort_t": dict(sort_by="t"),
    "sort_AveExpr": dict(sort_by="AveExpr"),
    "top10": dict(number=10),
    "adjust_bonferroni": dict(sort_by="none", adjust_method="bonferroni"),
    "adjust_holm": dict(sort_by="none", adjust_method="holm"),
    "adjust_BY": dict(sort_by="none", adjust_method="BY"),
    "adjust_none": dict(sort_by="none", adjust_method="none"),
    "pvalue_0.05_lfc_1": dict(p_value=0.05, lfc=1),
}


@pytest.mark.parametrize("option", OPTIONS)
def test_top_table_options(option):
    fx = load_fixture("toptable")
    eb, _ = fits(fx)
    kw = {"number": np.inf, **OPTIONS[option]}
    assert_table(top_table(eb, 1, **kw), fx["outputs"][option])


def test_top_table_f_options():
    fx = load_fixture("toptable")
    _, ebc = fits(fx)
    assert_table(top_table(ebc, number=np.inf, sort_by="F"), fx["outputs"]["F_sort_F"])
    assert_table(top_table(ebc, number=np.inf, p_value=0.05, lfc=1), fx["outputs"]["F_pvalue_0.05_lfc_1"])
