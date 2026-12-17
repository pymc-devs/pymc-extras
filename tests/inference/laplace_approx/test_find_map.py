from unittest import mock

import numpy as np
import pymc as pm
import pytest

from xarray import DataTree

import pymc_extras as pmx

from pymc_extras.inference.laplace_approx.find_map import _resolve_gradient_backend


def test_find_MAP_is_deprecated_alias():
    with pm.Model():
        pm.Normal("mu", 3.0)
        with pytest.warns(FutureWarning, match="use `pymc.find_MAP`"):
            idata = pmx.find_MAP(progressbar=False)
    assert isinstance(idata, DataTree)
    np.testing.assert_allclose(idata.posterior["mu"].item(), 3.0, atol=1e-6)


def test_find_MAP_old_kwargs():
    with pm.Model() as m:
        mu = pm.Normal("mu", 3.0)
        with (
            pytest.warns(FutureWarning) as record,
            mock.patch("pymc.find_MAP", wraps=pm.find_MAP) as find_MAP,
        ):
            idata = pmx.find_MAP(
                gradient_backend="pytensor", jitter_rvs=[mu], freeze_model=True, progressbar=False
            )
    messages = " ".join(str(w.message) for w in record)
    assert all(
        k in messages for k in ("find_MAP", "gradient_backend", "jitter_rvs", "freeze_model")
    )
    kwargs = find_MAP.call_args.kwargs
    assert kwargs["jitter"] and kwargs["backend"] is None and kwargs["model"] is not m
    np.testing.assert_allclose(idata.posterior["mu"].item(), 3.0, atol=1e-6)


@pytest.mark.parametrize(
    "gradient_backend, backend, compile_kwargs, expected",
    [
        ("jax", None, None, "jax"),
        ("jax", None, {"mode": "JAX"}, None),
        ("jax", "numba", None, "numba"),
        ("pytensor", None, None, None),
    ],
)
def test_resolve_gradient_backend(gradient_backend, backend, compile_kwargs, expected):
    with pytest.warns(FutureWarning, match="`gradient_backend` is deprecated"):
        assert _resolve_gradient_backend(gradient_backend, backend, compile_kwargs) == expected
