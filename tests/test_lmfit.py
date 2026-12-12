import pytest
from _compare import assert_fit_matches
from fixtures import load_fixture

from torch_limma import lm_fit

CASES = ["ols", "ols_na", "ols_weights", "ols_array_weights", "ols_na_weights", "ols_rank_deficient"]


@pytest.mark.parametrize("name", CASES)
def test_lm_fit(name):
    fx = load_fixture(name)
    inp = fx["inputs"]
    fit = lm_fit(inp["y"], inp["design"], weights=inp.get("weights"))
    assert_fit_matches(fit, fx["outputs"]["lmFit"])
