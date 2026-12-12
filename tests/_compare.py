import numpy as np
import torch

RTOL = 1e-10
ATOL = 1e-12

# R MArrayLM / list component -> torch_limma attribute
FIT_FIELDS = {
    "coefficients": "coefficients", "stdev.unscaled": "stdev_unscaled", "sigma": "sigma",
    "df.residual": "df_residual", "Amean": "amean", "cov.coefficients": "cov_coefficients",
    "df.prior": "df_prior", "s2.prior": "s2_prior", "var.prior": "var_prior",
    "proportion": "proportion", "s2.post": "s2_post", "df.total": "df_total", "t": "t",
    "p.value": "p_value", "lods": "lods", "F": "F", "F.p.value": "F_p_value",
}


def as_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def assert_close(got, expected, name=""):
    got, expected = as_np(got), as_np(expected)
    got = np.broadcast_to(got, expected.shape)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected), err_msg=f"{name}: NaN pattern")
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=name)


def assert_fit_matches(fit, expected):
    for rname, attr in FIT_FIELDS.items():
        if rname in expected:
            got = getattr(fit, attr)
            assert got is not None, f"{attr} missing"
            assert_close(got, expected[rname], rname)
    if "F" not in expected:
        assert fit.F is None
    if "rank" in expected:
        assert fit.rank == int(expected["rank"])
        np.testing.assert_array_equal(as_np(fit.pivot) + 1, expected["pivot"])
