import warnings

import pytest
from _compare import assert_fit_matches
from fixtures import load_fixture

from torch_limma import contrasts_fit, ebayes, lm_fit

CASES = ["ols", "ols_na", "ols_weights", "ols_array_weights", "ols_na_weights"]
VARIANTS = {
    "default": {},
    "trend": dict(trend=True),
    "robust": dict(robust=True),
    "trend_robust": dict(trend=True, robust=True),
    "proportion_0.1": dict(proportion=0.1, stdev_coef_lim=(0.5, 2)),
    "legacy_TRUE": dict(legacy=True),
    "legacy_FALSE": dict(legacy=False),
}


def fits(name):
    fx = load_fixture(name)
    inp = fx["inputs"]
    fit = lm_fit(inp["y"], inp["design"], weights=inp.get("weights"))
    return fx, fit, contrasts_fit(fit, inp["contrasts"])


@pytest.mark.parametrize("name", CASES)
def test_contrasts_fit(name):
    fx, _, fitc = fits(name)
    assert_fit_matches(fitc, fx["outputs"]["contrasts.fit"])


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", CASES)
def test_ebayes(name, variant):
    fx, fit, fitc = fits(name)
    assert_fit_matches(ebayes(fit, **VARIANTS[variant]), fx["outputs"]["eBayes"][variant])
    assert_fit_matches(ebayes(fitc, **VARIANTS[variant]), fx["outputs"]["contrasts_eBayes"][variant])


def test_ebayes_rank_deficient():
    fx = load_fixture("ols_rank_deficient")
    fit = lm_fit(fx["inputs"]["y"], fx["inputs"]["design"])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        eb = ebayes(fit)
    assert any("var.prior" in str(x.message) for x in w)
    assert_fit_matches(eb, fx["outputs"]["eBayes"])
