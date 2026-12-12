"""The torch incomplete-beta path used on GPUs, exercised on CPU."""

import math

import numpy as np
import pytest
import torch
from _compare import assert_fit_matches
from fixtures import load_fixture
from scipy import stats

import importlib

from torch_limma import _tdist, contrasts_fit, ebayes, lm_fit

ebayes_module = importlib.import_module("torch_limma.ebayes")

D = torch.float64
RNG = np.random.default_rng(1)
T = np.concatenate([RNG.normal(0, 3, 5000), RNG.uniform(0, 30, 5000), [0.0, 1e-8, 1e-3]])


@pytest.mark.parametrize("df", [1, 2.5, 7, 10.8, 40, 83, 500, 5e4])
def test_pt_kernel(df):
    got = torch.exp(_tdist._pt_upper_log_torch(torch.tensor(T), torch.tensor(df, dtype=D)) + math.log(2)).numpy()
    # scipy loses accuracy near t = 0 for df = 1; the Cauchy tail is exact
    ref = 2 * np.arctan2(1, T) / np.pi if df == 1 else 2 * stats.t.sf(T, df)
    keep = ref > 1e-290
    np.testing.assert_allclose(got[keep], ref[keep], rtol=1e-10)


def test_pt_kernel_normal_approximation():
    got = _tdist._pt_upper_log_torch(torch.tensor(T), torch.tensor(5e5, dtype=D)).numpy()
    v = 1 / (4 * 5e5)
    ref = stats.norm.logsf(T * (1 - v) / np.sqrt(1 + T * T * 2 * v))
    np.testing.assert_allclose(got, ref, rtol=1e-12)


@pytest.mark.parametrize("df1,df2", [(1, 5), (3, 10.8), (3, 83.0), (4, 2000.0), (3, math.inf)])
def test_pf_kernel(df1, df2):
    f = np.abs(RNG.normal(0, 10, 5000))
    got = _tdist._pf_upper_torch(torch.tensor(f), torch.tensor(float(df1), dtype=D), torch.tensor(df2, dtype=D)).numpy()
    ref = stats.f.sf(f, df1, df2) if math.isfinite(df2) else stats.chi2.sf(f * df1, df1)
    keep = ref > 1e-290
    np.testing.assert_allclose(got[keep], ref[keep], rtol=1e-10)


@pytest.fixture
def torch_kernels(monkeypatch):
    monkeypatch.setattr(ebayes_module, "pt_upper_log", _tdist._pt_upper_log_torch)
    monkeypatch.setattr(ebayes_module, "pt_two_sided",
                        lambda t, df: torch.exp(_tdist._pt_upper_log_torch(t.abs(), df) + math.log(2)).clamp(max=1))
    monkeypatch.setattr(ebayes_module, "pf_upper", _tdist._pf_upper_torch)


@pytest.mark.parametrize("variant", ["default", "trend", "robust", "legacy_TRUE"])
@pytest.mark.parametrize("name", ["ols", "ols_na", "ols_na_weights"])
def test_ebayes_with_torch_kernels(torch_kernels, name, variant):
    kw = {"default": {}, "trend": dict(trend=True), "robust": dict(robust=True), "legacy_TRUE": dict(legacy=True)}[variant]
    fx = load_fixture(name)
    inp = fx["inputs"]
    fit = lm_fit(inp["y"], inp["design"], weights=inp.get("weights"))
    assert_fit_matches(ebayes(fit, **kw), fx["outputs"]["eBayes"][variant])
    assert_fit_matches(ebayes(contrasts_fit(fit, inp["contrasts"]), **kw), fx["outputs"]["contrasts_eBayes"][variant])
