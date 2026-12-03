"""
Tools and utilities shared by statespace tests.

There are no actual tests in this file -- the name is chosen to trigger automatic discovery of the sub-folders by
pytest.
"""

from typing import Any

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import statsmodels.api as sm

from numpy.testing import assert_allclose
from pymc import modelcontext
from pytensor.graph.replace import graph_replace
from pytensor.graph.traversal import explicit_graph_inputs

from pymc_extras.statespace.core.statespace import PyMCStateSpace
from pymc_extras.statespace.filters import StandardFilter
from pymc_extras.statespace.filters.kalman_smoother import RTSSmoother
from pymc_extras.statespace.utils.constants import (
    MATRIX_NAMES,
    SHORT_NAME_TO_LONG,
)
from tests.statespace.statsmodel_local_level import LocalLinearTrend

floatX = pytensor.config.floatX


def load_nile_test_data():
    nile = pd.read_csv("tests/statespace/_data/nile.csv", dtype={"x": floatX})
    nile.index = pd.date_range(start="1871-01-01", end="1970-01-01", freq="YS-JAN")
    nile = nile.rename(columns={"x": "height"})
    nile = (nile - nile.mean()) / nile.std()
    nile = nile.astype(floatX)

    return nile


def initialize_filter(kfilter, p=None, m=None, r=None, n=None):
    ksmoother = RTSSmoother()
    data = pt.tensor(name="data", dtype=floatX, shape=(n, p))
    a0 = pt.tensor(name="x0", dtype=floatX, shape=(m,))
    P0 = pt.tensor(name="P0", dtype=floatX, shape=(m, m))
    c = pt.tensor(name="c", dtype=floatX, shape=(m,))
    d = pt.tensor(name="d", dtype=floatX, shape=(p,))
    Q = pt.tensor(name="Q", dtype=floatX, shape=(r, r))
    H = pt.tensor(name="H", dtype=floatX, shape=(p, p))
    T = pt.tensor(name="T", dtype=floatX, shape=(m, m))
    R = pt.tensor(name="R", dtype=floatX, shape=(m, r))
    Z = pt.tensor(name="Z", dtype=floatX, shape=(p, m))

    inputs = [data, a0, P0, c, d, T, Z, R, H, Q]

    (
        filtered_states,
        predicted_states,
        observed_states,
        filtered_covs,
        predicted_covs,
        observed_covs,
        ll_obs,
    ) = filter_outputs = kfilter.build_graph(*inputs)

    smoothed_states, smoothed_covs = ksmoother.build_graph(
        data, (a0, P0, c, d, T, Z, R, H, Q), filter_outputs
    )

    outputs = [
        filtered_states,
        predicted_states,
        smoothed_states,
        filtered_covs,
        predicted_covs,
        smoothed_covs,
        ll_obs.sum(),
        ll_obs,
    ]

    return inputs, outputs


def add_missing_data(data, n_missing, rng):
    n = data.shape[0]
    missing_idx = rng.choice(n, n_missing, replace=False)
    data[missing_idx] = np.nan

    return data


def make_test_inputs(p, m, r, n, rng, missing_data=None, H_is_zero=False):
    data = np.arange(n * p, dtype=floatX).reshape(-1, p)
    if missing_data is not None:
        data = add_missing_data(data, missing_data, rng)

    a0 = np.zeros(m, dtype=floatX)
    P0 = np.eye(m, dtype=floatX)
    c = np.zeros(m, dtype=floatX)
    d = np.zeros(p, dtype=floatX)
    Q = np.eye(r, dtype=floatX)
    H = np.zeros((p, p), dtype=floatX) if H_is_zero else np.eye(p, dtype=floatX)
    T = np.eye(m, k=-1, dtype=floatX)
    T[0, :] = 1 / m
    R = np.eye(m, dtype=floatX)[:, :r]
    Z = np.eye(m, dtype=floatX)[:p, :]

    data, a0, P0, c, d, T, Z, R, H, Q = map(
        np.ascontiguousarray, [data, a0, P0, c, d, T, Z, R, H, Q]
    )

    return data, a0, P0, c, d, T, Z, R, H, Q


def get_expected_shape(name, p, m, r, n):
    if name == "log_likelihood":
        return ()
    elif name == "ll_obs":
        return (n,)
    filter_type, variable = name.split("_")
    if variable == "states":
        return n, m
    if variable == "covs":
        return n, m, m


def get_sm_state_from_output_name(res, name):
    if name == "log_likelihood":
        return res.llf
    elif name == "ll_obs":
        return res.llf_obs

    filter_type, variable = name.split("_")
    sm_states = getattr(res, "states")

    if variable == "states":
        return getattr(sm_states, filter_type)
    if variable == "covs":
        m = res.filter_results.k_states
        # remove the "s" from "covs"
        return getattr(sm_states, name[:-1]).reshape(-1, m, m)


def statsmodels_filter(data, a0, P0, c, d, T, Z, R, H, Q):
    """
    Filter ``data`` through statsmodels with the given matrices and return its filter results, for
    use as a reference. Missing entries of ``data`` are marked with ``NaN``.

    A matrix with a leading time axis is time-varying. statsmodels puts the time axis last, and
    takes a time-invariant intercept as a column.
    """

    def to_statsmodels(x, core_ndim):
        if x.ndim > core_ndim:
            return np.moveaxis(x, 0, -1)
        return np.expand_dims(x, -1) if core_ndim == 1 else x

    mod = sm.tsa.statespace.MLEModel(data, k_states=T.shape[-1], k_posdef=Q.shape[-1])
    mod.ssm["obs_intercept"] = to_statsmodels(d, 1)
    mod.ssm["design"] = to_statsmodels(Z, 2)
    mod.ssm["obs_cov"] = to_statsmodels(H, 2)
    mod.ssm["state_intercept"] = to_statsmodels(c, 1)
    mod.ssm["transition"] = to_statsmodels(T, 2)
    mod.ssm["selection"] = to_statsmodels(R, 2)
    mod.ssm["state_cov"] = to_statsmodels(Q, 2)
    mod.ssm.initialize_known(a0, P0)

    return mod.ssm.filter()


def statsmodels_loglike_obs(data, a0, P0, c, d, T, Z, R, H, Q):
    """Per-timestep log-likelihood of :func:`statsmodels_filter`."""
    return statsmodels_filter(data, a0, P0, c, d, T, Z, R, H, Q).llf_obs


def nile_test_test_helper(rng, n_missing=0):
    a0 = np.zeros(2, dtype=floatX)
    P0 = np.eye(2, dtype=floatX) * 1e6
    c = np.zeros(2, dtype=floatX)
    d = np.zeros(1, dtype=floatX)
    Q = np.eye(2, dtype=floatX) * np.array([0.5, 0.01], dtype=floatX)
    H = np.eye(1, dtype=floatX) * 0.8
    T = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=floatX)
    R = np.eye(2, dtype=floatX)
    Z = np.array([[1.0, 0.0]], dtype=floatX)

    # In pandas > 3.0, the array stored in .values is a read-only pointer, so we need to copy it
    data = load_nile_test_data().values.copy()
    if n_missing > 0:
        data = add_missing_data(data, n_missing, rng)

    sm_model = LocalLinearTrend(
        endog=data,
        initialization="known",
        initial_state_cov=P0,
        initial_state=a0.ravel(),
    )

    res = sm_model.fit_constrained(
        constraints={
            "sigma2.measurement": 0.8,
            "sigma2.level": 0.5,
            "sigma2.trend": 0.01,
        }
    )

    inputs = [data, a0, P0, c, d, T, Z, R, H, Q]

    return res, inputs


def assert_psd(covariances, err_msg=""):
    """
    Assert every matrix in a stack is positive semi-definite up to rounding.

    An eigenvalue may fall below zero by 100 machine epsilons times the largest eigenvalue magnitude
    in the stack.
    """
    covariances = np.asarray(covariances)
    eigenvalues = np.linalg.eigvalsh(0.5 * (covariances + np.swapaxes(covariances, -2, -1)))
    # Scaled to the whole stack because a recursion carries rounding from its largest covariances
    # into later, smaller ones.
    tolerance = 100 * np.finfo(covariances.dtype).eps * np.abs(eigenvalues).max()
    assert np.all(eigenvalues >= -tolerance), f"{err_msg}: smallest eigenvalue {eigenvalues.min()}"


def fast_eval(var):
    return pytensor.function([], var, mode="FAST_COMPILE")()


def delete_rvs_from_model(rv_names: list[str]) -> None:
    """Remove all model mappings referring to rv

    This can be used to "delete" an RV from a model
    """
    mod = modelcontext(None)
    all_rvs = mod.basic_RVs + mod.deterministics
    all_rv_names = [x.name for x in all_rvs]

    for name in rv_names:
        assert name in all_rv_names, f"{name} is not part of the Model: {all_rv_names}"

        rv_idx = all_rv_names.index(name)
        rv = all_rvs[rv_idx]

        mod.named_vars.pop(name)
        if name in mod.named_vars_to_dims:
            mod.named_vars_to_dims.pop(name)

        if rv in mod.deterministics:
            mod.deterministics.remove(rv)
            continue

        value = mod.rvs_to_values.pop(rv)
        mod.values_to_rvs.pop(value)
        mod.rvs_to_transforms.pop(rv)
        if rv in mod.free_RVs:
            mod.free_RVs.remove(rv)
            mod.rvs_to_initial_values.pop(rv)
        else:
            mod.observed_RVs.remove(rv)


def unpack_statespace(ssm):
    return [ssm[SHORT_NAME_TO_LONG[x]] for x in MATRIX_NAMES]


def unpack_symbolic_matrices_with_params(
    mod, param_dict, steps=None, data_dict=None, mode="FAST_COMPILE"
):
    inputs = list(mod._name_to_variable.values())
    if data_dict is not None:
        inputs += list(mod._name_to_data.values())
    else:
        data_dict = {}

    matrices = unpack_statespace(mod.ssm)
    n_timestep_variables = tuple(
        variable for variable in explicit_graph_inputs(matrices) if variable.name == "n_timesteps"
    )
    if n_timestep_variables:
        if steps is None:
            raise ValueError("steps must be provided when the model contains time-varying matrices")
        steps_pt = pt.constant(steps, dtype="int32")
        replacement_dict = {var: steps_pt for var in n_timestep_variables}
        matrices = graph_replace(matrices, replacement_dict, strict=False)

    f_matrices = pytensor.function(
        inputs,
        matrices,
        on_unused_input="raise",
        mode=mode,
    )

    x0, P0, c, d, T, Z, R, H, Q = f_matrices(**param_dict, **data_dict)

    return x0, P0, c, d, T, Z, R, H, Q


def build_model_with_flat_priors(mod, data, data_dict=None):
    """Build ``mod`` into a model whose parameters are flat, so its logp is the likelihood."""
    with pm.Model() as pymc_model:
        for name, value in (data_dict or {}).items():
            pm.Data(name, value)
        for name, info in mod.param_info.items():
            pm.Flat(name, shape=info["shape"])
        mod.build_statespace_graph(data)

    return pymc_model


def compare_likelihood_to_filter(mod, param_dict, data, data_dict=None):
    """Return the built model, the log-density it builds, and its filter's, at the same values.

    The model comes back so a caller can assert which likelihood was dispatched. Without that the
    comparison passes vacuously whenever the model falls back, because both sides are the filter.
    """
    pymc_model = build_model_with_flat_priors(mod, data, data_dict)
    point = {name: np.asarray(param_dict[name], dtype=floatX) for name in mod.param_info}
    built = pymc_model.compile_logp()(point)

    x0, P0, c, d, T, Z, R, H, Q = unpack_symbolic_matrices_with_params(
        mod, param_dict, steps=len(data), data_dict=data_dict
    )
    *_, ll = StandardFilter(
        time_varying_names=mod.ssm.time_varying_names, cov_jitter=0.0
    ).build_graph(
        pt.specify_shape(pt.as_tensor_variable(data), data.shape),
        *[pt.as_tensor_variable(m) for m in (x0, P0, c, d, T, Z, R, H, Q)],
    )

    return pymc_model, built, ll.sum().eval()


def simulate_from_numpy_model(mod, rng, param_dict, data_dict=None, steps=100):
    """
    Helper function to visualize the components outside of a PyMC model context
    """
    x0, P0, c, d, T, Z, R, H, Q = unpack_symbolic_matrices_with_params(
        mod, param_dict, steps, data_dict
    )
    k_endog = mod.k_endog
    k_states = mod.k_states
    k_posdef = mod.k_posdef

    x = np.zeros((steps, k_states))
    y = np.zeros((steps, k_endog))

    x[0] = x0
    y[0] = (Z @ x0).squeeze() if Z.ndim == 2 else (Z[0] @ x0).squeeze()

    if not np.allclose(H, 0):
        y[0] += rng.multivariate_normal(mean=np.zeros(k_endog), cov=H).squeeze()

    for t in range(1, steps):
        if k_posdef > 0:
            shock = rng.multivariate_normal(mean=np.zeros(k_posdef), cov=Q)
            innov = R @ shock
        else:
            innov = 0

        if not np.allclose(H, 0):
            error = rng.multivariate_normal(mean=np.zeros(k_endog), cov=H)
        else:
            error = 0

        if T.ndim == 2:
            x[t] = c + T @ x[t - 1] + innov
        else:
            x[t] = c + T[t - 1] @ x[t - 1] + innov
        if Z.ndim == 2:
            y[t] = (d + Z @ x[t] + error).squeeze()
        else:
            y[t] = (d + Z[t] @ x[t] + error).squeeze()

    return x, y.squeeze()


def assert_pattern_repeats(y, T, atol, rtol):
    val = np.diff(y.reshape(-1, T), axis=0)
    if floatX.endswith("64"):
        # Round this before going into the test, otherwise it behaves poorly (atol = inf)
        n_digits = len(str(1 / atol))
        val = np.round(val, n_digits)

    assert_allclose(
        val,
        0,
        err_msg="seasonal pattern does not repeat",
        atol=atol,
        rtol=rtol,
    )


def make_stationary_params(data, p, d, q, P, D, Q, S):
    sm_sarimax = sm.tsa.SARIMAX(data, order=(p, d, q), seasonal_order=(P, D, Q, S))
    res = sm_sarimax.fit(disp=False)

    param_dict = dict(ar_params=[], ma_params=[], seasonal_ar_params=[], seasonal_ma_params=[])

    for name, param in zip(res.param_names, res.params):
        if name.startswith("ar.S"):
            param_dict["seasonal_ar_params"].append(param)
        elif name.startswith("ma.S"):
            param_dict["seasonal_ma_params"].append(param)
        elif name.startswith("ar."):
            param_dict["ar_params"].append(param)
        elif name.startswith("ma."):
            param_dict["ma_params"].append(param)
        else:
            param_dict["sigma_state"] = param

    param_dict = {
        k: np.array(v, dtype=floatX)
        for k, v in param_dict.items()
        if isinstance(v, float) or len(v) > 0
    }
    return param_dict


def make_statespace_mod(
    k_endog, k_states, k_posdef, filter_type, verbose=False, data_info=None, **kwargs
):
    class StateSpace(PyMCStateSpace):
        def make_symbolic_graph(self):
            pass

        @property
        def data_info(self) -> dict[str, dict[str, Any]]:
            return data_info

        @property
        def data_names(self) -> list[str]:
            return list(data_info.keys()) if data_info is not None else []

    ss = StateSpace(
        k_states=k_states,
        k_endog=k_endog,
        k_posdef=k_posdef,
        filter_type=filter_type,
        verbose=verbose,
        **kwargs,
    )
    ss._needs_exog_data = data_info is not None

    return ss
