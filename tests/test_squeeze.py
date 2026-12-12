import pytest
from _compare import assert_close
from fixtures import load_fixture

from torch_limma import fit_f_dist, fit_f_dist_robustly, squeeze_var

FX = load_fixture("squeezevar")
INP = FX["inputs"]
V, DF, COV = INP["var"], INP["df"], INP["covariate"]
VU, DU = INP["var_unequal_df"], INP["df_unequal"]

CASES = {
    "fitFDist": lambda: fit_f_dist(V, DF),
    "fitFDist_covariate": lambda: fit_f_dist(V, DF, COV),
    "fitFDistRobustly": lambda: fit_f_dist_robustly(V, DF),
    "fitFDistRobustly_covariate": lambda: fit_f_dist_robustly(V, DF, COV),
    "squeezeVar": lambda: squeeze_var(V, DF),
    "squeezeVar_covariate": lambda: squeeze_var(V, DF, COV),
    "squeezeVar_robust": lambda: squeeze_var(V, DF, robust=True),
    "squeezeVar_covariate_robust": lambda: squeeze_var(V, DF, COV, robust=True),
    "squeezeVar_unequal_df": lambda: squeeze_var(VU, DU),
    "squeezeVar_unequal_df_robust": lambda: squeeze_var(VU, DU, robust=True),
    "squeezeVar_legacy_FALSE": lambda: squeeze_var(V, DF, legacy=False),
    "squeezeVar_unequal_df_legacy_TRUE": lambda: squeeze_var(VU, DU, legacy=True),
    "squeezeVar_unequal_df_legacy_TRUE_robust": lambda: squeeze_var(VU, DU, robust=True, legacy=True),
}


@pytest.mark.parametrize("name", CASES)
def test_squeeze(name):
    got = CASES[name]()
    expected = FX["outputs"][name]
    assert set(k.replace(".", "_") for k in expected) <= set(got)
    for k, v in expected.items():
        assert_close(got[k.replace(".", "_")], v, k)
