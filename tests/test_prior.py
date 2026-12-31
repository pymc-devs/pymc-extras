import gc
import json
import warnings
import weakref

from copy import deepcopy

import numpy as np
import pymc as pm
import pymc.dims as pmd
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.stats
import xarray as xr

from preliz.distributions import distributions as preliz_distributions
from pymc.model_graph import fast_eval
from xarray import DataArray

import pymc_extras.prior as pr

from pymc_extras.deserialize import (
    DESERIALIZERS,
    deserialize,
    register_deserialization,
)
from pymc_extras.distributions import Skellam
from pymc_extras.prior import (
    Censored,
    MuAlreadyExistsError,
    Prior,
    Scaled,
    UnknownTransformError,
    UnsupportedDistributionError,
    UnsupportedParameterizationError,
    UnsupportedShapeError,
    VariableFactory,
    handle_dims,
    register_pymc_distribution,
    register_tensor_transform,
    sample_prior,
)
from pymc_extras.utils.model_equivalence import equivalent_models


@pytest.mark.parametrize(
    "x, dims, desired_dims, expected_fn",
    [
        (np.arange(3), "channel", "channel", lambda x: x),
        (np.arange(3), "channel", ("geo", "channel"), lambda x: x),
        (np.arange(3), "channel", ("channel", "geo"), lambda x: x[:, None]),
        (np.arange(3), "channel", ("x", "y", "channel", "geo"), lambda x: x[:, None]),
        (
            np.arange(3 * 2).reshape(3, 2),
            ("channel", "geo"),
            ("geo", "x", "y", "channel"),
            lambda x: x.T[:, None, None, :],
        ),
        (
            np.arange(4 * 2 * 3).reshape(4, 2, 3),
            ("channel", "geo", "store"),
            ("geo", "x", "store", "channel"),
            lambda x: x.swapaxes(0, 2).swapaxes(0, 1)[:, None, :, :],
        ),
    ],
    ids=[
        "same_dims",
        "different_dims",
        "dim_padding",
        "just_enough_dims",
        "transpose_and_padding",
        "swaps_and_padding",
    ],
)
def test_handle_dims(x, dims, desired_dims, expected_fn) -> None:
    result = handle_dims(x, dims, desired_dims)
    if isinstance(result, pt.TensorVariable):
        result = fast_eval(result)

    np.testing.assert_array_equal(result, expected_fn(x))


@pytest.mark.parametrize(
    "x, dims, desired_dims",
    [
        (np.ones(3), "channel", "something_else"),
        (np.ones((3, 2)), ("a", "b"), ("a", "B")),
    ],
    ids=["no_incommon", "some_incommon"],
)
def test_handle_dims_with_impossible_dims(x, dims, desired_dims) -> None:
    match = " are not a subset of the desired dims "
    with pytest.raises(UnsupportedShapeError, match=match):
        handle_dims(x, dims, desired_dims)


def test_missing_transform() -> None:
    match = r"Function 'foo_bar' not present in pytensor.tensor or pymc.math"
    with pytest.raises(UnknownTransformError, match=match):
        Prior("Normal", transform="foo_bar")


def test_getattr() -> None:
    assert pr.Normal() == Prior("Normal")


def test_import_directly() -> None:
    try:
        from pymc_extras.prior import Normal
    except Exception as e:
        pytest.fail(f"Unexpected exception: {e}")

    assert Normal() == Prior("Normal")


def test_import_incorrect_directly() -> None:
    match = "PyMC doesn't have a distribution of name 'SomeIncorrectDistribution'"
    with pytest.raises(UnsupportedDistributionError, match=match):
        from pymc_extras.prior import SomeIncorrectDistribution  # noqa: F401


def test_get_item() -> None:
    var = Prior("Normal", mu=0, sigma=1)

    assert var["mu"] == 0
    assert var["sigma"] == 1


def test_noncentered_needs_params() -> None:
    with pytest.raises(ValueError):
        Prior(
            "Normal",
            centered=False,
        )


def test_different_than_pymc_params() -> None:
    with pytest.raises(ValueError):
        Prior("Normal", mu=0, b=1)


def test_non_unique_dims() -> None:
    with pytest.raises(ValueError):
        Prior("Normal", mu=0, sigma=1, dims=("channel", "channel"))


def test_doesnt_check_validity_parameterization() -> None:
    try:
        Prior("Normal", mu=0, sigma=1, tau=1)
    except Exception as e:
        pytest.fail(f"Unexpected exception: {e}")


def test_doesnt_check_validity_values() -> None:
    try:
        Prior("Normal", mu=0, sigma=-1)
    except Exception as e:
        pytest.fail(f"Unexpected exception: {e}")


def test_preliz_nested_prior() -> None:
    var = Prior("Truncated", dist=Prior("Normal", mu=2, sigma=3), lower=0, upper=10)
    dist = var.preliz

    assert isinstance(dist, preliz_distributions.Distribution)
    assert (dist.mu, dist.sigma, dist.lower, dist.upper) == (2, 3, 0, 10)


def test_preliz_hurdle() -> None:
    dist = Prior("HurdleGamma", psi=0.5, alpha=2, beta=1).preliz

    assert isinstance(dist, preliz_distributions.Distribution)
    assert dist.params_dict == {"alpha": 2, "beta": 1, "psi": 0.5}


def test_preliz_mixture() -> None:
    components = [Prior("Normal", mu=0, sigma=1), Prior("Normal", mu=3, sigma=2)]
    dist = Prior("Mixture", w=[0.25, 0.75], comp_dists=components).preliz

    assert isinstance(dist, preliz_distributions.Distribution)
    np.testing.assert_allclose(dist.weights, [0.25, 0.75])
    np.testing.assert_allclose(dist.mean(), 2.25)


def test_preliz() -> None:
    var = Prior("Normal", mu=0, sigma=1)
    dist = var.preliz
    assert isinstance(dist, preliz_distributions.Distribution)


@pytest.mark.parametrize(
    "var, expected",
    [
        (Prior("Normal", mu=0, sigma=1), 'Prior("Normal", mu=0, sigma=1)'),
        (
            Prior("Normal", mu=Prior("Normal"), sigma=Prior("HalfNormal")),
            'Prior("Normal", mu=Prior("Normal"), sigma=Prior("HalfNormal"))',
        ),
        (Prior("Normal", dims="channel"), 'Prior("Normal", dims="channel")'),
        (
            Prior("Normal", mu=0, sigma=1, transform="sigmoid"),
            'Prior("Normal", mu=0, sigma=1, transform="sigmoid")',
        ),
    ],
)
def test_str(var, expected) -> None:
    assert str(var) == expected


@pytest.mark.parametrize(
    "var",
    [
        Prior("Normal", mu=0, sigma=1),
        Prior("Normal", mu=Prior("Normal"), sigma=Prior("HalfNormal"), dims="channel"),
        Prior("Normal", dims=("geo", "channel")),
    ],
)
def test_repr(var) -> None:
    assert eval(repr(var)) == var


def test_invalid_distribution() -> None:
    with pytest.raises(UnsupportedDistributionError):
        Prior("Invalid")


def test_broadcast_doesnt_work():
    with pytest.raises(UnsupportedShapeError):
        Prior(
            "Normal",
            mu=0,
            sigma=Prior("HalfNormal", sigma=1, dims="x"),
            dims="y",
        )


def test_dim_workaround_flaw() -> None:
    distribution = Prior(
        "Normal",
        mu=Prior("Normal"),
        sigma=Prior("HalfNormal"),
        dims="y",
    )

    try:
        distribution["mu"].dims = "x"
    except Exception as e:
        pytest.fail(f"Unexpected exception: {e}")

    with pytest.raises(UnsupportedShapeError):
        distribution._param_dims_work()


def test_noncentered_error() -> None:
    with pytest.raises(UnsupportedParameterizationError):
        Prior(
            "Gamma",
            mu=0,
            sigma=1,
            dims="x",
            centered=False,
        )


def test_create_variable_multiple_times() -> None:
    mu = Prior(
        "Normal",
        mu=Prior("Normal"),
        sigma=Prior("HalfNormal"),
        dims="channel",
        centered=False,
    )

    coords = {
        "channel": ["a", "b", "c"],
    }
    with pm.Model(coords=coords) as model:
        mu.create_variable("mu")
        mu.create_variable("mu_2")

    suffixes = [
        "",
        "_offset",
        "_mu",
        "_sigma",
    ]
    dims = [(3,), (3,), (), ()]

    for prefix in ["mu", "mu_2"]:
        for suffix, dim in zip(suffixes, dims, strict=False):
            assert fast_eval(model[f"{prefix}{suffix}"]).shape == dim


def test_create_variable() -> None:
    large_var = Prior(
        "Normal",
        mu=Prior(
            "Normal",
            mu=Prior("Normal", mu=1),
            sigma=Prior("HalfNormal"),
            dims="channel",
            centered=False,
        ),
        sigma=Prior("HalfNormal", sigma=Prior("HalfNormal"), dims="geo"),
        dims=("geo", "channel"),
    )

    coords = {
        "channel": ["a", "b", "c"],
        "geo": ["x", "y"],
    }
    with pm.Model(coords=coords) as model:
        large_var.create_variable("var")

    var_names = [
        "var",
        "var_mu",
        "var_sigma",
        "var_mu_offset",
        "var_mu_mu",
        "var_mu_sigma",
        "var_sigma_sigma",
    ]
    assert set(var.name for var in model.unobserved_RVs) == set(var_names)
    dims = [
        (2, 3),
        (3,),
        (2,),
        (3,),
        (),
        (),
        (),
    ]
    for var_name, dim in zip(var_names, dims, strict=False):
        assert fast_eval(model[var_name]).shape == dim


def test_transform() -> None:
    var = Prior("Normal", mu=0, sigma=1, transform="sigmoid")

    with pm.Model() as model:
        var.create_variable("var")

    var_names = [
        "var",
        "var_raw",
    ]
    dims = [
        (),
        (),
    ]
    for var_name, dim in zip(var_names, dims, strict=False):
        assert fast_eval(model[var_name]).shape == dim


def test_to_dict() -> None:
    large_var = Prior(
        "Normal",
        mu=Prior(
            "Normal",
            mu=Prior("Normal", mu=1),
            sigma=Prior("HalfNormal"),
            dims="channel",
            centered=False,
        ),
        sigma=Prior("HalfNormal", sigma=Prior("HalfNormal"), dims="geo"),
        dims=("geo", "channel"),
    )

    data = large_var.to_dict()
    assert data == {
        "dist": "Normal",
        "kwargs": {
            "mu": {
                "dist": "Normal",
                "kwargs": {
                    "mu": {
                        "dist": "Normal",
                        "kwargs": {
                            "mu": 1,
                        },
                    },
                    "sigma": {
                        "dist": "HalfNormal",
                    },
                },
                "centered": False,
                "dims": ("channel",),
            },
            "sigma": {
                "dist": "HalfNormal",
                "kwargs": {
                    "sigma": {
                        "dist": "HalfNormal",
                    },
                },
                "dims": ("geo",),
            },
        },
        "dims": ("geo", "channel"),
    }

    assert Prior.from_dict(data) == large_var


def test_to_dict_numpy() -> None:
    var = Prior("Normal", mu=np.array([0, 10, 20]), dims="channel")
    assert var.to_dict() == {
        "dist": "Normal",
        "kwargs": {
            "mu": [0, 10, 20],
        },
        "dims": ("channel",),
    }


@pytest.mark.parametrize("dims", (None, (), ("city",)))
def test_dict_round_trip_dims(dims) -> None:
    prior = Prior("Normal", dims=dims)
    d = prior.to_dict()

    expected_d = {"dist": "Normal"}
    if dims is not None:
        expected_d["dims"] = dims
    assert d == expected_d

    prior_again = Prior.from_dict(d)
    assert prior_again.dims == dims
    assert prior_again == prior
    assert prior_again.to_dict() == expected_d


def test_constrain_with_transform_error() -> None:
    var = Prior("Normal", transform="sigmoid")

    with pytest.raises(ValueError):
        var.constrain(lower=0, upper=1)


def test_constrain() -> None:
    var = Prior("Normal")

    new_var = var.constrain(lower=0, upper=1, mass=0.9545)
    np.testing.assert_allclose(new_var.parameters["mu"], 0.5, rtol=1e-4)
    np.testing.assert_allclose(new_var.parameters["sigma"], 0.25, rtol=1e-4)


def test_dims_change() -> None:
    var = Prior("Normal", mu=0, sigma=1)
    var.dims = "channel"

    assert var.dims == ("channel",)


def test_dims_change_error() -> None:
    mu = Prior("Normal", dims="channel")
    var = Prior("Normal", mu=mu, dims="channel")

    with pytest.raises(UnsupportedShapeError):
        var.dims = "geo"


def test_deepcopy() -> None:
    priors = {
        "alpha": Prior("Beta", alpha=1, beta=1),
        "gamma": Prior("Normal", mu=0, sigma=1),
    }

    new_priors = deepcopy(priors)
    priors["alpha"].dims = "channel"

    assert new_priors["alpha"].dims is None


def test_backwards_compat() -> None:
    """Make sure functionality is compatible with use in PyMC-marketing, where Prior objects originated from."""
    mmm_default_model_config = {
        "intercept": {"dist": "Normal", "kwargs": {"mu": 0, "sigma": 2}},
        "likelihood": {
            "dist": "Normal",
            "kwargs": {
                "sigma": {"dist": "HalfNormal", "kwargs": {"sigma": 2}},
            },
        },
        "gamma_control": {
            "dist": "Normal",
            "kwargs": {"mu": 0, "sigma": 2},
            "dims": "control",
        },
        "gamma_fourier": {
            "dist": "Laplace",
            "kwargs": {"mu": 0, "b": 1},
            "dims": "fourier_mode",
        },
    }

    result = {param: Prior.from_dict(value) for param, value in mmm_default_model_config.items()}
    assert result == {
        "intercept": Prior("Normal", mu=0, sigma=2),
        "likelihood": Prior("Normal", sigma=Prior("HalfNormal", sigma=2)),
        "gamma_control": Prior("Normal", mu=0, sigma=2, dims="control"),
        "gamma_fourier": Prior("Laplace", mu=0, b=1, dims="fourier_mode"),
    }


def test_sample_prior() -> None:
    var = Prior(
        "Normal",
        mu=Prior("Normal"),
        sigma=Prior("HalfNormal"),
        dims="channel",
        transform="sigmoid",
    )

    coords = {"channel": ["A", "B", "C"]}
    prior = var.sample_prior(coords=coords, draws=25)

    assert isinstance(prior, xr.Dataset)
    assert prior.sizes == {"chain": 1, "draw": 25, "channel": 3}


def test_sample_prior_missing_coords() -> None:
    dist = Prior("Normal", dims="channel")

    with pytest.raises(KeyError, match="Coords"):
        dist.sample_prior()


def test_to_graph() -> None:
    graphviz = pytest.importorskip("graphviz")

    hierarchical_distribution = Prior(
        "Normal",
        mu=Prior("Normal"),
        sigma=Prior("HalfNormal"),
        dims="channel",
    )

    G = hierarchical_distribution.to_graph()
    assert isinstance(G, graphviz.graphs.Digraph)


def test_from_dict_list() -> None:
    data = {
        "dist": "Normal",
        "kwargs": {
            "mu": [0, 1, 2],
            "sigma": 1,
        },
        "dims": "channel",
    }

    var = Prior.from_dict(data)
    assert var.dims == ("channel",)
    assert isinstance(var["mu"], np.ndarray)
    np.testing.assert_array_equal(var["mu"], [0, 1, 2])


def test_from_dict_list_dims() -> None:
    data = {
        "dist": "Normal",
        "kwargs": {
            "mu": 0,
            "sigma": 1,
        },
        "dims": ["channel", "geo"],
    }

    var = Prior.from_dict(data)
    assert var.dims == ("channel", "geo")


def test_to_dict_transform() -> None:
    dist = Prior("Normal", transform="sigmoid")

    data = dist.to_dict()
    assert data == {
        "dist": "Normal",
        "transform": "sigmoid",
    }


def test_equality_non_prior() -> None:
    dist = Prior("Normal")

    assert dist != 1


def test_equality_data_array() -> None:
    da1 = DataArray([1, 2], dims="x")
    da2 = DataArray([1, 2], dims="x")
    da3 = DataArray([1, 3], dims="x")
    da4 = DataArray([1, 2], dims="y")

    p1 = Prior("Normal", mu=da1)
    p2 = Prior("Normal", mu=da2)
    p3 = Prior("Normal", mu=da3)
    p4 = Prior("Normal", mu=da4)
    p5 = Prior("StudentT", mu=da1)
    p6 = Prior("Normal", mu=np.array([1, 2]))

    assert p1 == p2
    assert p1 != p3
    assert p1 != p4
    assert p1 != p5
    assert p1 != p6


def test_deepcopy_memo() -> None:
    memo = {}
    dist = Prior("Normal")
    memo[id(dist)] = dist
    deepcopy(dist, memo)
    assert len(memo) == 1
    deepcopy(dist, memo)

    assert len(memo) == 1


def test_deepcopy_keeps_core_dims() -> None:
    prior = Prior("ZeroSumNormal", sigma=1, core_dims=("city",), dims=("country", "city"))
    copied = prior.deepcopy()

    assert copied == prior

    with pm.Model(coords={"country": range(2), "city": range(3)}) as model:
        copied.create_variable("x", xdist=True)

    assert model["x"].dims == ("country", "city")


def test_create_likelihood_variable() -> None:
    distribution = Prior("Normal", sigma=Prior("HalfNormal"))

    with pm.Model() as model:
        mu = pm.Normal("mu")

        data = distribution.create_likelihood_variable("data", mu=mu, observed=10)

    assert model.observed_RVs == [data]
    assert "data_sigma" in model


@pytest.mark.parametrize("xdist", [False, True], ids=["tensor", "xtensor"])
@pytest.mark.parametrize("censored", [False, True], ids=["prior", "censored"])
def test_create_likelihood_variable_keeps_data_parameter(censored, xdist) -> None:
    observed_values = np.ones(3)
    mu, observed = np.zeros(3), observed_values
    if xdist:
        mu, observed = pmd.as_xtensor(mu, dims=("T",)), pmd.as_xtensor(observed, dims=("T",))

    with pm.Model(coords={"T": range(3)}) as model:
        sigma = pm.Data("sigma", 2.0)
        normal = Prior("Normal", sigma=sigma, dims="T")
        distribution = Censored(normal, lower=0) if censored else normal
        distribution.create_likelihood_variable("y", mu=mu, observed=observed, xdist=xdist)

    assert list(normal.parameters) == ["sigma"]

    logp = model.compile_logp()
    with model:
        pm.set_data({"sigma": 50.0})

    expected = scipy.stats.norm.logpdf(observed_values, loc=0, scale=50).sum()
    np.testing.assert_allclose(logp({}), expected)


def test_create_likelihood_variable_keeps_core_dims() -> None:
    mu, cov, observed = np.zeros(3), np.eye(3), np.ones(3)
    core_dims = ("city", "city_aux")
    distribution = Prior("MvNormal", cov=pmd.as_xtensor(cov, dims=core_dims), core_dims=core_dims)

    with pm.Model(coords={"city": range(3), "city_aux": range(3)}) as model:
        distribution.create_likelihood_variable(
            "y",
            mu=pmd.as_xtensor(mu, dims=("city",)),
            observed=pmd.as_xtensor(observed, dims=("city",)),
            xdist=True,
        )

    expected = scipy.stats.multivariate_normal.logpdf(observed, mean=mu, cov=cov)
    np.testing.assert_allclose(model.compile_logp()({}), expected)


def test_create_likelihood_variable_already_has_mu() -> None:
    distribution = Prior("Normal", mu=Prior("Normal"), sigma=Prior("HalfNormal"))

    with pm.Model():
        mu = pm.Normal("mu")

        with pytest.raises(MuAlreadyExistsError):
            distribution.create_likelihood_variable("data", mu=mu, observed=10)


def test_create_likelihood_non_mu_parameterized_distribution() -> None:
    distribution = Prior("Cauchy")

    with pm.Model():
        mu = pm.Normal("mu")
        with pytest.raises(UnsupportedDistributionError):
            distribution.create_likelihood_variable("data", mu=mu, observed=10)


def test_non_centered_student_t() -> None:
    try:
        Prior(
            "StudentT",
            mu=Prior("Normal"),
            sigma=Prior("HalfNormal"),
            nu=Prior("HalfNormal"),
            dims="channel",
            centered=False,
        )
    except Exception as e:
        pytest.fail(f"Unexpected exception: {e}")


def test_cant_reset_distribution() -> None:
    dist = Prior("Normal")
    with pytest.raises(AttributeError, match="Can't change the distribution"):
        dist.distribution = "Cauchy"


def test_nonstring_distribution() -> None:
    with pytest.raises(TypeError, match=r".*Input should be a valid string.*"):
        Prior(pm.Normal)


def test_change_the_transform() -> None:
    dist = Prior("Normal")
    dist.transform = "logit"
    assert dist.transform == "logit"


def test_nonstring_transform() -> None:
    with pytest.raises(TypeError, match=r".*Input should be a valid string.*"):
        Prior("Normal", transform=pm.math.log)


def test_checks_param_value_types() -> None:
    with pytest.raises(ValueError, match="Parameters must be one of the following types"):
        Prior("Normal", mu="str", sigma="str")


def test_check_equality_with_numpy() -> None:
    dist = Prior("Normal", mu=np.array([1, 2, 3]), sigma=1)
    assert dist == dist.deepcopy()


def clear_custom_transforms() -> None:
    global CUSTOM_TRANSFORMS
    CUSTOM_TRANSFORMS = {}


def test_custom_transform() -> None:
    new_transform_name = "foo_bar"
    with pytest.raises(UnknownTransformError):
        Prior("Normal", transform=new_transform_name)

    register_tensor_transform(new_transform_name, lambda x: x**2)

    dist = Prior("Normal", transform=new_transform_name)
    prior = dist.sample_prior(draws=10)
    df_prior = prior.to_dataframe()

    np.testing.assert_array_equal(
        df_prior.variable.to_numpy(),
        df_prior.variable_raw.to_numpy() ** 2,
    )


@pytest.fixture
def clear_custom_distributions(monkeypatch):
    monkeypatch.setattr(pr, "CUSTOM_DISTRIBUTIONS", {})
    monkeypatch.setattr(pr, "CUSTOM_DIM_DISTRIBUTIONS", {})


def test_register_pymc_distribution(clear_custom_distributions) -> None:
    register_pymc_distribution("Skellam", Skellam)

    dist = Prior("Skellam", mu1=5, mu2=2)
    prior = dist.sample_prior(draws=10)

    assert prior.variable.shape == (1, 10)
    assert prior.variable.dtype.kind == "i"


def test_register_pymc_distribution_with_dims(clear_custom_distributions) -> None:
    register_pymc_distribution("Skellam", Skellam)

    dist = Prior("Skellam", mu1=5, mu2=2, dims="match")
    prior = dist.sample_prior(coords={"match": ["A", "B"]}, draws=10)

    assert prior.variable.dims == ("chain", "draw", "match")


def test_register_pymc_distribution_rejects_builtin_name(
    clear_custom_distributions,
) -> None:
    # "Normal" also exists in the pymc namespace: registration is rejected
    with pytest.raises(ValueError, match="already resolves to the distribution"):
        register_pymc_distribution("Normal", pm.HalfNormal)

    with pytest.raises(ValueError, match="already resolves to the distribution"):
        register_pymc_distribution("Normal", pmd.Normal)

    # ZeroInflatedPoisson has a 'dist' method but does not subclass
    # pm.Distribution: it is still a built-in and cannot be overridden
    with pytest.raises(ValueError, match="already resolves to the distribution"):
        register_pymc_distribution("ZeroInflatedPoisson", Skellam)

    # The built-in name keeps working through both paths
    assert Prior("Normal", sigma=1).sample_prior(draws=10) is not None
    res = Prior("Normal", mu=0, sigma=1, dims="m").sample_prior(
        coords={"m": ["A", "B"]}, draws=10, xdist=True
    )
    assert res.variable.dims == ("chain", "draw", "m")


def test_register_pymc_distribution_ignores_non_distribution_attributes(
    clear_custom_distributions,
) -> None:
    # "dims" is a module attribute of pymc, not a distribution: no conflict
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        register_pymc_distribution("dims", Skellam)

    dist = Prior("dims", mu1=5, mu2=2)
    assert dist.sample_prior(draws=10) is not None


def test_register_pymc_distribution_rejects_unnamed_dist_parameters(
    clear_custom_distributions,
) -> None:
    # The Prior class reads parameter names from the 'dist' signature
    class VarArgs:
        @classmethod
        def dist(cls, *args, **kwargs):
            return pm.Normal.dist(*args, **kwargs)

    with pytest.raises(TypeError, match="named parameters"):
        register_pymc_distribution("VarArgs", VarArgs)


def test_register_pymc_distribution_warns_on_reregistration(
    clear_custom_distributions,
) -> None:
    class OtherSkellam:
        @classmethod
        def dist(cls, mu1, mu2):
            return pm.Poisson.dist(mu=mu1 + mu2)

    register_pymc_distribution("Skellam", Skellam)

    with pytest.warns(UserWarning, match="will be replaced by"):
        register_pymc_distribution("Skellam", OtherSkellam)

    # Re-registering with the same class is silent
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        register_pymc_distribution("Skellam", OtherSkellam)


def test_module_level_access_with_registered_distribution(
    clear_custom_distributions,
) -> None:
    register_pymc_distribution("Skellam", Skellam)

    dist = pr.Skellam(mu1=5, mu2=2)

    assert dist == Prior("Skellam", mu1=5, mu2=2)


def test_module_level_access_with_dim_only_registration(
    clear_custom_distributions,
) -> None:
    # A name registered only as a pymc.dims class is reachable through the
    # module accessor, like it is through Prior()
    register_pymc_distribution("MyNormal", pmd.Normal)

    dist = pr.MyNormal(mu=0, sigma=1, dims="m")
    assert dist == Prior("MyNormal", mu=0, sigma=1, dims="m")

    res = dist.sample_prior(coords={"m": ["A", "B"]}, draws=5, xdist=True)
    assert res.variable.dims == ("chain", "draw", "m")


def test_register_pymc_distribution_rejects_non_class(
    clear_custom_distributions,
) -> None:
    with pytest.raises(TypeError, match="must be a class"):
        register_pymc_distribution("Bad", 42)

    class NotADistribution:
        pass

    with pytest.raises(TypeError, match="'dist'"):
        register_pymc_distribution("Bad2", NotADistribution)


def test_xdist_rejects_regular_only_registration(
    clear_custom_distributions,
) -> None:
    # Skellam is only registered for the regular path: xdist creation
    # fails with the clear error, not a TypeError
    register_pymc_distribution("Skellam", Skellam)

    dist = Prior("Skellam", mu1=5, mu2=2, dims="m")
    with pytest.raises(UnsupportedDistributionError, match="xdist=True"):
        dist.sample_prior(coords={"m": ["A", "B"]}, xdist=True)


def test_regular_rejects_dim_only_registration(
    clear_custom_distributions,
) -> None:
    # MyNormal is only registered for the xdist path: construction is
    # lenient for parameter introspection, but regular variable creation
    # fails with the clear error
    register_pymc_distribution("MyNormal", pmd.Normal)

    dist = Prior("MyNormal", mu=0, sigma=1, dims="m")

    with pm.Model(coords={"m": ["A", "B"]}):
        with pytest.raises(UnsupportedDistributionError, match="xdist"):
            dist.create_variable("x")


def test_prior_keeps_class_resolved_at_construction(
    clear_custom_distributions,
) -> None:
    # Re-registering a name after a Prior was built does not change the
    # existing instance; only new instances pick up the new class
    register_pymc_distribution("Foo", pm.Normal)
    dist = Prior("Foo", mu=0, sigma=1, dims="m")

    with pytest.warns(UserWarning, match="will be replaced by"):
        register_pymc_distribution("Foo", pm.Exponential)

    coords = {"m": ["A", "B"]}

    # The existing Prior still creates variables with the class resolved at
    # construction: Exponential would reject the Normal parameters
    old = dist.sample_prior(coords=coords, draws=10)
    assert old.variable.dims == ("chain", "draw", "m")

    # A new Prior resolves the re-registered class: 'lam' is only valid for
    # Exponential, so construction itself would fail with the old class
    new = Prior("Foo", lam=1, dims="m").sample_prior(coords=coords, draws=10)
    assert (new.variable >= 0).all()


def test_stored_error_does_not_keep_caller_variables_alive() -> None:
    # The error stored for a name missing on one path must not carry its
    # traceback: the traceback keeps the frames that were running when the
    # Prior was built, along with their local variables, alive as long as
    # the Prior instance
    class Big:
        pass

    ref: weakref.ref | None = None

    def build() -> Prior:
        nonlocal ref
        big = Big()
        ref = weakref.ref(big)
        # ZeroInflatedPoisson exists in the pymc namespace but has no
        # pymc.dims version, so the dim lookup stores an error
        return Prior("ZeroInflatedPoisson", psi=0.5, mu=3)

    build()

    gc.collect()
    assert ref() is None


def test_xdist_end_to_end_with_dim_only_registration(
    clear_custom_distributions,
) -> None:
    # The name "MyNormal" is not in the pymc.dims namespace: the xdist
    # path resolves it from the dim registry
    register_pymc_distribution("MyNormal", pmd.Normal)

    coords = {"m": ["A", "B"]}
    dist = Prior("MyNormal", mu=0, sigma=1, dims="m")

    res = dist.sample_prior(coords=coords, draws=7, xdist=True)
    assert res.variable.dims == ("chain", "draw", "m")


def test_same_name_two_classes_one_per_path(clear_custom_distributions) -> None:
    # A custom name can be registered for both paths: each registry keeps
    # its own class, and re-registering the other path is not a conflict
    register_pymc_distribution("MyHalfNormal", pm.HalfNormal)
    register_pymc_distribution("MyHalfNormal", pmd.HalfNormal)

    coords = {"m": ["A", "B"]}
    dist = Prior("MyHalfNormal", sigma=1, dims="m")

    res = dist.sample_prior(coords=coords, draws=10)
    assert (res.variable >= 0).all()

    res = dist.sample_prior(coords=coords, draws=10, xdist=True)
    assert res.variable.dims == ("chain", "draw", "m")


def test_custom_transform_comes_first() -> None:
    # function in pytensor.tensor
    register_tensor_transform("square", lambda x: 2 * x)

    dist = Prior("Normal", transform="square")
    prior = dist.sample_prior(draws=10)
    df_prior = prior.to_dataframe()

    np.testing.assert_array_equal(
        df_prior.variable.to_numpy(),
        2 * df_prior.variable_raw.to_numpy(),
    )

    clear_custom_transforms()


def test_serialize_with_pytensor() -> None:
    sigma = pt.arange(1, 4)
    dist = Prior("Normal", mu=0, sigma=sigma)

    assert dist.to_dict() == {
        "dist": "Normal",
        "kwargs": {
            "mu": 0,
            "sigma": [1, 2, 3],
        },
    }


def test_zsn_non_centered() -> None:
    try:
        Prior("ZeroSumNormal", sigma=1, centered=False)
    except Exception as e:
        pytest.fail(f"Unexpected exception: {e}")


class TestCustomClass:
    def test_sample_prior_arbitrary_no_name(self) -> None:
        class ArbitraryWithoutName:
            def __init__(self, dims: str | tuple[str, ...]) -> None:
                self.dims = dims

            def create_variable(self, name: str, xdist: bool = False):
                if xdist:
                    raise NotImplementedError

                with pm.Model(name=name):
                    location = pm.Normal("location", dims=self.dims)
                    scale = pm.HalfNormal("scale", dims=self.dims)

                    return pm.Normal("standard_normal") * scale + location

        var = ArbitraryWithoutName(dims="channel")

        prior = sample_prior(var, coords={"channel": ["A", "B", "C"]}, draws=25)

        assert isinstance(prior, xr.Dataset)
        assert "variable" not in prior

        prior_with = sample_prior(
            var,
            coords={"channel": ["A", "B", "C"]},
            draws=25,
            wrap=True,
        )

        assert isinstance(prior_with, xr.Dataset)
        assert "variable" in prior_with

    def test_arbitrary_class(self) -> None:
        class Arbitrary:
            def __init__(self, dims: str | tuple[str, ...]) -> None:
                self.dims = dims

            def create_variable(self, name: str):
                return pm.Normal(name, dims=self.dims)

        prior = Prior(
            "Normal",
            mu=Arbitrary(dims=("channel",)),
            sigma=1,
            dims=("channel", "geo"),
        )

        coords = {
            "channel": ["C1", "C2", "C3"],
            "geo": ["G1", "G2"],
        }
        with pm.Model(coords=coords) as model:
            prior.create_variable("var")

        assert "var_mu" in model
        var_mu = model["var_mu"]
        assert fast_eval(var_mu).shape == (len(coords["channel"]),)

    def test_arbitrary_class_sample_prior(self) -> None:
        class Arbitrary:
            def __init__(self, dims: str | tuple[str, ...]) -> None:
                self.dims = dims

            def create_variable(self, name: str):
                return pm.Normal(name, dims=self.dims)

        var = Arbitrary(dims="channel")
        prior = sample_prior(var, coords={"channel": ["A", "B", "C"]}, draws=25)
        assert isinstance(prior, xr.Dataset)

    def test_arbitrary_serialization(self) -> None:
        class ArbitrarySerializable:
            def __init__(self, dims: str | tuple[str, ...]) -> None:
                self.dims = dims

            def create_variable(self, name: str):
                return pm.Normal(name, dims=self.dims)

            def to_dict(self):
                return {"dims": self.dims}

        arbitrary_serialized_data = {"dims": ("channel",)}

        register_deserialization(
            lambda data: isinstance(data, dict) and data.keys() == {"dims"},
            lambda data: ArbitrarySerializable(**data),
        )

        dist = Prior(
            "Normal",
            mu=ArbitrarySerializable(dims=("channel",)),
            sigma=1,
            dims=("channel", "geo"),
        )

        data = {
            "dist": "Normal",
            "kwargs": {
                "mu": arbitrary_serialized_data,
                "sigma": 1,
            },
            "dims": ("channel", "geo"),
        }

        assert dist.to_dict() == data

        dist_again = deserialize(data)
        assert isinstance(dist_again["mu"], ArbitrarySerializable)
        assert dist_again["mu"].dims == ("channel",)

        DESERIALIZERS.pop()


class TestScaled:
    def test_scaled_initializes_correctly(self) -> None:
        """Test that the Scaled class initializes correctly."""
        normal = Prior("Normal", mu=0, sigma=1)
        scaled = Scaled(normal, factor=2.0)

        assert scaled.dist == normal
        assert scaled.factor == 2.0

    def test_scaled_dims_property(self) -> None:
        """Test that the dims property returns the dimensions of the underlying distribution."""
        normal = Prior("Normal", mu=0, sigma=1, dims="channel")
        scaled = Scaled(normal, factor=2.0)

        assert scaled.dims == ("channel",)

        # Test with multiple dimensions
        normal.dims = ("channel", "geo")
        assert scaled.dims == ("channel", "geo")

    def test_scaled_create_variable(self) -> None:
        """Test that the create_variable method properly scales the variable."""
        normal = Prior("Normal", mu=0, sigma=1)
        scaled = Scaled(normal, factor=2.0)

        with pm.Model() as model:
            scaled_var = scaled.create_variable("scaled_var")

        # Check that both the scaled and unscaled variables exist
        assert "scaled_var" in model
        assert "scaled_var_unscaled" in model

        # The deterministic node should be the scaled variable
        assert model["scaled_var"] == scaled_var

    def test_scaled_creates_correct_dimensions(self) -> None:
        """Test that the scaled variable has the correct dimensions."""
        normal = Prior("Normal", dims="channel")
        scaled = Scaled(normal, factor=2.0)

        coords = {"channel": ["A", "B", "C"]}
        with pm.Model(coords=coords):
            scaled_var = scaled.create_variable("scaled_var")

        # Check that the scaled variable has the correct dimensions
        assert fast_eval(scaled_var).shape == (3,)

    def test_scaled_applies_factor(self) -> None:
        """Test that the scaling factor is correctly applied."""
        normal = Prior("Normal", mu=0, sigma=1)
        factor = 3.5
        scaled = Scaled(normal, factor=factor)

        # Sample from prior to verify scaling
        prior = sample_prior(scaled, draws=10, name="scaled_var")
        df_prior = prior.to_dataframe()

        # Check that scaled values are original values times the factor
        unscaled_values = df_prior["scaled_var_unscaled"].to_numpy()
        scaled_values = df_prior["scaled_var"].to_numpy()
        np.testing.assert_allclose(scaled_values, unscaled_values * factor)

    def test_scaled_with_tensor_factor(self) -> None:
        """Test that the Scaled class works with a tensor factor."""
        normal = Prior("Normal", mu=0, sigma=1)
        factor = pt.as_tensor_variable(2.5)
        scaled = Scaled(normal, factor=factor)

        # Sample from prior to verify tensor scaling
        prior = sample_prior(scaled, draws=10, name="scaled_var")
        df_prior = prior.to_dataframe()

        # Check that scaled values are original values times the factor
        unscaled_values = df_prior["scaled_var_unscaled"].to_numpy()
        scaled_values = df_prior["scaled_var"].to_numpy()
        np.testing.assert_allclose(scaled_values, unscaled_values * 2.5)

    def test_scaled_with_hierarchical_prior(self) -> None:
        """Test that the Scaled class works with hierarchical priors."""
        normal = Prior("Normal", mu=Prior("Normal"), sigma=Prior("HalfNormal"), dims="channel")
        scaled = Scaled(normal, factor=2.0)

        coords = {"channel": ["A", "B", "C"]}
        with pm.Model(coords=coords) as model:
            scaled.create_variable("scaled_var")

        # Check that all necessary variables were created
        assert "scaled_var" in model
        assert "scaled_var_unscaled" in model
        assert "scaled_var_unscaled_mu" in model
        assert "scaled_var_unscaled_sigma" in model

    def test_scaled_sample_prior(self) -> None:
        """Test that sample_prior works with the Scaled class."""
        normal = Prior("Normal", dims="channel")
        scaled = Scaled(normal, factor=2.0)

        coords = {"channel": ["A", "B", "C"]}
        prior = sample_prior(scaled, coords=coords, draws=25, name="scaled_var")

        assert isinstance(prior, xr.Dataset)
        assert prior.sizes == {"chain": 1, "draw": 25, "channel": 3}
        assert "scaled_var" in prior
        assert "scaled_var_unscaled" in prior

    def test_scaled_to_dict(self) -> None:
        """Test that a scalar-factor Scaled serializes as expected."""
        normal = Prior("Normal", mu=0, sigma=1, dims="channel")
        scaled = Scaled(normal, factor=2.0)

        data = scaled.to_dict()
        assert data == {
            "class": "Scaled",
            "data": {"dist": normal.to_dict(), "factor": 2.0},
        }

    def test_deserialize_scaled(self) -> None:
        """Test that a Scaled dictionary reconstructs a Scaled instance."""
        data = {
            "class": "Scaled",
            "data": {
                "dist": {"dist": "Normal", "kwargs": {"mu": 0, "sigma": 1}},
                "factor": 50_000,
            },
        }

        instance = deserialize(data)
        assert isinstance(instance, Scaled)
        assert isinstance(instance.dist, Prior)
        assert instance.dist == Prior("Normal", mu=0, sigma=1)
        assert instance.factor == 50_000

    def test_scaled_round_trip(self) -> None:
        """Test that to_dict -> deserialize preserves dist and factor."""
        normal = Prior("Normal", mu=0, sigma=1, dims="channel")
        scaled = Scaled(normal, factor=2.5)

        again = deserialize(scaled.to_dict())
        assert isinstance(again, Scaled)
        assert again.dist == scaled.dist
        assert again.factor == scaled.factor

    def test_scaled_round_trip_array_factor(self) -> None:
        """Test round-trip with a numpy-array factor."""
        normal = Prior("Normal", mu=0, sigma=1, dims="channel")
        factor = np.array([1.0, 2.0, 3.0])
        scaled = Scaled(normal, factor=factor)

        data = scaled.to_dict()
        assert data["data"]["factor"] == [1.0, 2.0, 3.0]

        again = deserialize(data)
        assert isinstance(again, Scaled)
        np.testing.assert_array_equal(again.factor, factor)

    def test_scaled_round_trip_dataarray_factor(self) -> None:
        """Test round-trip with an xarray.DataArray factor."""
        normal = Prior("Normal", mu=0, sigma=1, dims="channel")
        factor = xr.DataArray([1.0, 2.0, 3.0], dims="channel")
        scaled = Scaled(normal, factor=factor)

        again = deserialize(scaled.to_dict())
        assert isinstance(again, Scaled)
        assert isinstance(again.factor, xr.DataArray)
        xr.testing.assert_equal(again.factor, factor)

    def test_scaled_round_trip_pytensor_factor(self) -> None:
        """Test round-trip with a pytensor tensor-variable factor."""
        normal = Prior("Normal", mu=0, sigma=1)
        scaled = Scaled(normal, factor=pt.as_tensor_variable(2.5))

        data = scaled.to_dict()
        assert data["data"]["factor"] == 2.5

        again = deserialize(data)
        assert isinstance(again, Scaled)
        assert again.factor == 2.5


class TestCensored:
    def test_censored_is_variable_factory(
        self,
    ) -> None:
        normal = Prior("Normal")
        censored_normal = Censored(normal, lower=0)

        assert isinstance(censored_normal, VariableFactory)

    def test_deserialize_censored(self) -> None:
        data = {
            "class": "Censored",
            "data": {
                "dist": {
                    "dist": "Normal",
                },
                "lower": 0,
                "upper": float("inf"),
            },
        }

        instance = deserialize(data)
        assert isinstance(instance, Censored)
        assert isinstance(instance.distribution, Prior)
        assert instance.lower == 0
        assert instance.upper == float("inf")

    @pytest.mark.parametrize(
        "dims, expected_dims",
        [
            ("channel", ("channel",)),
            (("channel", "geo"), ("channel", "geo")),
        ],
        ids=["string", "tuple"],
    )
    def test_censored_dims_from_distribution(self, dims, expected_dims) -> None:
        normal = Prior("Normal", dims=dims)
        censored_normal = Censored(normal, lower=0)

        assert censored_normal.dims == expected_dims

    def test_censored_variables_created(
        self,
    ) -> None:
        normal = Prior("Normal", mu=Prior("Normal"), dims="dim")
        censored_normal = Censored(normal, lower=0)

        coords = {"dim": range(3)}
        with pm.Model(coords=coords) as model:
            censored_normal.create_variable("var")

        var_names = ["var", "var_mu"]
        assert set(var.name for var in model.unobserved_RVs) == set(var_names)
        dims = [(3,), ()]
        for var_name, dim in zip(var_names, dims, strict=False):
            assert fast_eval(model[var_name]).shape == dim

    def test_censored_sample_prior(
        self,
    ) -> None:
        normal = Prior("Normal", dims="channel")
        censored_normal = Censored(normal, lower=0)

        coords = {"channel": ["A", "B", "C"]}
        prior = censored_normal.sample_prior(coords=coords, draws=25)

        assert isinstance(prior, xr.Dataset)
        assert prior.sizes == {"chain": 1, "draw": 25, "channel": 3}

    def test_censored_to_graph(
        self,
    ) -> None:
        graphviz = pytest.importorskip("graphviz")
        normal = Prior("Normal", dims="channel")
        censored_normal = Censored(normal, lower=0)

        G = censored_normal.to_graph()
        assert isinstance(G, graphviz.graphs.Digraph)

    def test_censored_likelihood_variable(
        self,
    ) -> None:
        normal = Prior("Normal", sigma=Prior("HalfNormal"), dims="channel")
        censored_normal = Censored(normal, lower=0)

        coords = {"channel": range(3)}
        with pm.Model(coords=coords) as model:
            mu = pm.Normal("mu")
            variable = censored_normal.create_likelihood_variable(
                name="likelihood",
                mu=mu,
                observed=[1, 2, 3],
            )

        assert isinstance(variable, pt.TensorVariable)
        assert model.observed_RVs == [variable]
        assert "likelihood_sigma" in model

    def test_censored_likelihood_unsupported_distribution(
        self,
    ) -> None:
        cauchy = Prior("Cauchy")
        censored_cauchy = Censored(cauchy, lower=0)

        with pm.Model():
            mu = pm.Normal("mu")
            with pytest.raises(UnsupportedDistributionError):
                censored_cauchy.create_likelihood_variable(
                    name="likelihood",
                    mu=mu,
                    observed=1,
                )

    def test_censored_likelihood_already_has_mu(
        self,
    ) -> None:
        normal = Prior("Normal", mu=Prior("Normal"), sigma=Prior("HalfNormal"))
        censored_normal = Censored(normal, lower=0)

        with pm.Model():
            mu = pm.Normal("mu")
            with pytest.raises(MuAlreadyExistsError):
                censored_normal.create_likelihood_variable(
                    name="likelihood",
                    mu=mu,
                    observed=1,
                )

    def test_censored_to_dict(
        self,
    ) -> None:
        normal = Prior("Normal", mu=0, sigma=1, dims="channel")
        censored_normal = Censored(normal, lower=0)

        data = censored_normal.to_dict()
        assert data == {
            "class": "Censored",
            "data": {"dist": normal.to_dict(), "lower": 0, "upper": float("inf")},
        }

    @pytest.mark.parametrize(
        "mu",
        [
            0,
            np.arange(10),
        ],
        ids=["scalar", "vector"],
    )
    def test_censored_logp(self, mu) -> None:
        n_points = 10
        observed = np.zeros(n_points)
        coords = {"idx": range(n_points)}
        with pm.Model(coords=coords) as model:
            normal = Prior("Normal", dims="idx")
            Censored(normal, lower=0).create_likelihood_variable(
                "censored_normal",
                observed=observed,
                mu=mu,
            )
        logp = model.compile_logp()

        with pm.Model() as expected_model:
            pm.Censored(
                "censored_normal",
                pm.Normal.dist(mu=mu, sigma=1, shape=n_points),
                lower=0,
                upper=np.inf,
                observed=observed,
            )
        expected_logp = expected_model.compile_logp()

        point = {}
        np.testing.assert_allclose(logp(point), expected_logp(point))

    def test_censored_with_tensor_variable(self) -> None:
        normal = Prior("Normal", dims="channel")
        lower = pt.as_tensor_variable([0, 1, 2])
        censored_normal = Censored(normal, lower=lower)

        assert censored_normal.to_dict() == {
            "class": "Censored",
            "data": {
                "dist": normal.to_dict(),
                "lower": [0, 1, 2],
                "upper": float("inf"),
            },
        }

    def test_censored_dims_setter(self) -> None:
        normal = Prior("Normal", dims="channel")
        censored_normal = Censored(normal, lower=0)
        censored_normal.dims = "date"
        assert normal.dims == ("date",)

    def test_censored_normal(self) -> None:
        coords = {"idx": range(5)}
        observed = np.arange(5, dtype=float)
        mu = np.pi

        with pm.Model(coords=coords) as model:
            sigma = Prior("HalfNormal")
            normal = Prior("Normal", sigma=sigma, dims="idx")
            Censored(normal, lower=0).create_likelihood_variable(
                "censored_normal",
                mu=mu,
                observed=observed,
            )

        with pm.Model(coords=coords) as expected_model:
            sigma = pm.HalfNormal("censored_normal_sigma")
            normal = pm.Normal.dist(mu=mu, sigma=sigma)
            pm.Censored(
                "censored_normal",
                normal,
                lower=0,
                upper=np.inf,
                observed=observed,
                dims="idx",
            )

        # This doesn't work because of no OpFromGraph equality impl
        # assert equivalent_models(model, expected_model)

        ip = model.initial_point()
        np.testing.assert_allclose(model.compile_logp()(ip), expected_model.compile_logp()(ip))

    def test_censored_with_alternative_class(self) -> None:
        def is_type(data):
            return isinstance(data, dict) and "distribution" in data

        def deserialize_func(data):
            return Prior(**data)

        register_deserialization(is_type=is_type, deserialize=deserialize_func)

        data = {
            "class": "Censored",
            "data": {
                "dist": {
                    "distribution": "Normal",
                },
                "lower": 0,
                "upper": 10,
            },
        }

        instance = deserialize(data)

        assert isinstance(instance, Censored)
        assert instance.lower == 0
        assert instance.upper == 10
        assert instance.distribution == Prior("Normal")

        DESERIALIZERS.pop()

    @pytest.mark.filterwarnings(
        "ignore:The `pymc.dims` module is experimental and may contain critical bugs"
    )
    def test_censored_xdist(self):
        coords = {
            "batch": range(2),
            "city": range(3),
        }
        dims = tuple(coords.keys())
        observed = pmd.as_xtensor(np.ones((2, 3)), dims=dims)
        mu = pmd.as_xtensor([1, 2, 3], dims=("city",))

        censored_with_mu = Censored(Prior("Normal", mu=mu, dims=dims), lower=0)
        censored_without_mu = Censored(Prior("Normal", dims=dims), lower=0)

        res = censored_with_mu.sample_prior(draws=7, coords=coords, xdist=True)
        assert res.sizes == {"chain": 1, "draw": 7, "batch": 2, "city": 3}
        assert (res.variable >= 0).all()

        with pm.Model(coords=coords) as m:
            censored_with_mu.create_variable("x", xdist=True)
            censored_without_mu.create_likelihood_variable(
                "y", mu=mu, observed=observed, xdist=True
            )

        with pm.Model(coords=coords) as ref_m:
            dist = pmd.Normal.dist(mu=mu, sigma=1.0)
            pmd.Censored("x", dist=dist, lower=0.0, dims=dims)
            pmd.Censored("y", dist=dist, lower=0.0, observed=observed, dims=dims)

        assert equivalent_models(m, ref_m, strict_dtype=False)


@pytest.mark.filterwarnings(
    "ignore:The `pymc.dims` module is experimental and may contain critical bugs"
)
class TestXDist:
    def test_xdist_serialization(self):
        mu = pmd.as_xtensor([1, 2, 3], dims=("city",))
        sigma = DataArray([4, 5], dims=("country",))
        dims = ("city", "batch", "country")

        prior = Prior(
            "Normal",
            mu=mu,
            sigma=sigma,
            dims=dims,
        )

        data = prior.to_dict()
        assert data == {
            "dims": ("city", "batch", "country"),
            "dist": "Normal",
            "kwargs": {
                "mu": {
                    "class": "DataArray",
                    "data": [1, 2, 3],
                    "dims": ["city"],
                },
                "sigma": {
                    "class": "DataArray",
                    "data": [4, 5],
                    "dims": ["country"],
                },
            },
        }

        prior_again = deserialize(data)
        # Commented out because Prior equality fails with PyTensor / Xarray variables in the parameters
        # assert prior_again == prior

        data_again = prior_again.to_dict()
        assert data_again == data

    def test_core_dims_json_round_trip(self):
        prior = Prior(
            "Dirichlet",
            a=DataArray([1, 2, 3], dims="category"),
            dims="category",
            core_dims="category",
        )
        restored = Prior.from_dict(json.loads(json.dumps(prior.to_dict())))
        assert restored.core_dims == ("category",)
        with pm.Model(coords={"category": range(3)}):
            variable = restored.create_variable("x", xdist=True)
        assert variable.dims == ("category",)

    @pytest.mark.parametrize("transform", (None, "exp"))
    def test_xdist_prior(self, transform):
        mu = pmd.as_xtensor([1, 2, 3], dims=("city",))
        sigma = DataArray([4, 5], dims=("country",))
        dims = ("city", "batch", "country")
        coords = {
            "city": range(3),
            "country": range(2),
            "batch": range(5),
        }

        prior = Prior(
            "Normal",
            mu=mu,
            sigma=sigma,
            dims=dims,
            transform=transform,
        )

        res = prior.sample_prior(draws=7, coords=coords, xdist=True)
        assert res.sizes == {"chain": 1, "draw": 7, "city": 3, "batch": 5, "country": 2}

        with pm.Model(coords=coords) as prior_m:
            prior.create_variable("x", xdist=True)

        if transform is None:
            with pm.Model(coords=coords) as expected_prior_m:
                pmd.Normal("x", mu=mu, sigma=sigma, dims=dims)
        else:
            with pm.Model(coords=coords) as expected_prior_m:
                x_raw = pmd.Normal("x_raw", mu=mu, sigma=sigma, dims=dims)
                pmd.Deterministic("x", pmd.math.exp(x_raw))

        assert equivalent_models(prior_m, expected_prior_m)

    def test_xdist_likelihood(self):
        mu = pmd.as_xtensor([1, 2, 3], dims=("city",))
        sigma = DataArray([4, 5], dims=("country",))
        dims = ("city", "batch", "country")
        coords = {
            "batch": range(5),
            "city": range(3),
            "country": range(2),
        }

        likelihood = Prior(
            "Normal",
            sigma=sigma,
            dims=dims,
        )
        observed = np.random.normal(size=(3, 5, 2))
        with pm.Model(coords=coords) as obs_m:
            x_obs = pmd.Data("x_obs", observed, dims=dims)
            likelihood.create_likelihood_variable("x", mu=mu, observed=x_obs.T, xdist=True)

        with pm.Model(coords=coords) as expected_obs_m:
            x_obs = pmd.Data("x_obs", observed, dims=dims)
            pmd.Normal("x", mu=mu, sigma=sigma, observed=x_obs.T, dims=dims)

        assert equivalent_models(obs_m, expected_obs_m)

    def test_xdist_likelihood_requires_observed(self):
        """observed=None raises on the xdist path and warns off it."""

        coords = {"city": range(3)}
        normal = Prior("Normal", sigma=1, dims=("city",))
        censored = Censored(normal, lower=0)
        match = "observed cannot be None"

        with pm.Model(coords=coords):
            mu = pmd.as_xtensor([1, 2, 3], dims=("city",))
            for dist in (normal, censored):
                with pytest.raises(ValueError, match=match):
                    dist.create_likelihood_variable("x", mu=mu, observed=None, xdist=True)

        with pm.Model(coords=coords) as legacy:
            mu = pt.as_tensor([1, 2, 3])
            with pytest.warns(FutureWarning, match=match):
                normal.create_likelihood_variable("x", mu=mu, observed=None)
            with pytest.warns(FutureWarning, match=match):
                censored.create_likelihood_variable("x2", mu=mu, observed=None)

        assert [rv.name for rv in legacy.free_RVs] == ["x", "x2"]

    def test_dims(self) -> None:
        assert Prior("Normal").dims is None
        assert Prior("Normal", dims=()).dims == ()

        p = Prior("Normal", mu=Prior("Normal", dims=("city",)))
        assert p.dims is None

        coords = {"city": range(3)}
        with pm.Model(coords=coords) as m:
            with pytest.raises(UnsupportedShapeError):
                p.create_variable("x")

        with pm.Model(coords=coords) as m:
            # xdist can infer dims on its own
            p.create_variable("x", xdist=True)
            assert m.named_vars_to_dims["x"] == ("city",)

        p.dims = ("city",)
        with pm.Model(coords=coords) as m:
            p.create_variable("x")
            assert m.named_vars_to_dims["x"] == ("city",)

        # This is always invalid
        with pytest.raises(UnsupportedShapeError):
            p.dims = ()

    @pytest.mark.parametrize(
        "mu",
        (
            [10, 20],
            np.array([10, 20]),
            pt.as_tensor([10, 20]),
        ),
    )
    def test_implicit_conversion_with_dims(self, mu):
        # When xdist=True, list/numpy parameters should be converted to DataArray if dims are present
        p_wo_dims = Prior("Normal", mu=mu, dims=None)
        p_with_dims = Prior("Normal", mu=mu, dims=("test_dim",))

        coords = {"test_dim": ["a", "b"]}
        with pm.Model(coords=coords):
            with pytest.warns(UserWarning, match="Implicit conversion"):
                res = p_with_dims.create_variable("v", xdist=True)
                assert res.dims == ("test_dim",)

            with pytest.raises(ValueError, match="Cannot infer dims"):
                p_wo_dims.create_variable("v", xdist=True)

    def test_core_dims(self):
        coords = {"country": range(3), "city": range(4)}

        prior = Prior("ZeroSumNormal", sigma=np.pi, core_dims=("city",), dims=("country", "city"))
        with pm.Model(coords=coords) as m:
            prior.create_variable("x", xdist=True)

        with pm.Model(coords=coords) as ref_m:
            pmd.ZeroSumNormal("x", sigma=np.pi, core_dims=("city",), dims=("country", "city"))

        # This fails because SymbolicRandomVariable (which ZeroSumNormal is), doesn't have `__eq__` implemented
        # assert equivalent_models(m, ref_m)
        ip = m.initial_point()
        with pytensor.config.change_flags(mode="FAST_COMPILE"):
            assert m.compile_logp()(ip) == ref_m.compile_logp()(ip)


class TestPydanticIntegration:
    """Prior works as a field type in pydantic models without importing pydantic."""

    def test_prior_as_pydantic_field(self) -> None:
        pytest.importorskip("pydantic")

        from pydantic import BaseModel

        class MyParameters(BaseModel):
            beta: Prior
            gamma: Prior

        model = MyParameters(beta=Prior("Normal"), gamma=Prior("Normal"))
        assert isinstance(model.beta, Prior)
        assert isinstance(model.gamma, Prior)

    def test_prior_as_pydantic_field_rejects_non_prior(self) -> None:
        pytest.importorskip("pydantic")

        from pydantic import BaseModel, ValidationError

        class MyParameters(BaseModel):
            beta: Prior

        with pytest.raises(ValidationError, match=r".*Input should be an instance of Prior.*"):
            MyParameters.model_validate({"beta": {"dist": "Normal"}})

    def test_censored_as_pydantic_field(self) -> None:
        pytest.importorskip("pydantic")

        from pydantic import BaseModel

        class MyParameters(BaseModel):
            x: Censored

        model = MyParameters(x=Censored(Prior("Normal"), lower=0))
        assert isinstance(model.x, Censored)
        assert model.x.lower == 0.0

    def test_censored_as_pydantic_field_rejects_non_censored(self) -> None:
        pytest.importorskip("pydantic")

        from pydantic import BaseModel, ValidationError

        class MyParameters(BaseModel):
            x: Censored

        with pytest.raises(ValidationError, match=r".*Input should be an instance of Censored.*"):
            MyParameters.model_validate({"x": {"dist": "Normal"}})


class TestConstructionChecks:
    """Validation that was done by pydantic on main, restored in the constructor."""

    def test_nonbool_centered(self) -> None:
        with pytest.raises(TypeError, match=r".*centered must be a bool.*"):
            Prior("Normal", centered="yes")

    def test_nonstring_core_dims(self) -> None:
        with pytest.raises(TypeError, match=r".*core_dims must be a sequence of strings.*"):
            Prior("Normal", core_dims=("channel", 1))

    def test_nonstring_dims_entries(self) -> None:
        with pytest.raises(TypeError, match=r".*dims must be a sequence of strings.*"):
            Prior("Normal", dims=("channel", 1))

    def test_dims_none_entry_is_legal(self) -> None:
        """dims=(None,) was accepted on main and stays legal."""
        prior = Prior("Normal", dims=(None,))

        assert prior.dims == (None,)


class TestCensoredTypes:
    def test_censored_rejects_non_prior_distribution(self) -> None:
        with pytest.raises(TypeError, match="Expected a Prior instance for 'distribution'"):
            Censored("Normal", lower=0)

    @pytest.mark.parametrize("bound", ["lower", "upper"], ids=["lower", "upper"])
    def test_censored_rejects_bad_bound_type(self, bound) -> None:
        with pytest.raises(TypeError, match=f"Expected a float or TensorVariable for {bound!r}"):
            Censored(Prior("Normal"), **{bound: "zero"})

    @pytest.mark.parametrize(
        "bound",
        ["lower", "upper"],
        ids=["lower", "upper"],
    )
    @pytest.mark.parametrize(
        ("value", "expected"),
        ((np.array(0.0), 0.0), (np.array(5.0), 5.0), (DataArray(2.0), 2.0)),
        ids=["np-0d-array", "np-0d-array-nonzero", "xr-0d-dataarray"],
    )
    def test_censored_accepts_0d_array_bounds(self, bound, value, expected) -> None:
        """0-d arrays are scalar bounds, accepted on main (e.g. lower=da.min())."""
        censored = Censored(Prior("Normal"), **{bound: value})

        assert getattr(censored, bound) == expected

    def test_censored_rejects_1d_array_bound(self) -> None:
        with pytest.raises(TypeError, match="Expected a float or TensorVariable for 'lower'"):
            Censored(Prior("Normal"), lower=np.array([0.0, 1.0]))

    @pytest.mark.parametrize(
        ("lower", "expected"),
        ((0, 0.0), (np.float32(0), 0.0), (True, 1.0)),
        ids=["int", "np-float32", "bool"],
    )
    def test_censored_coerces_numeric_lower_to_float(self, lower, expected) -> None:
        """Numeric bounds are coerced to float, as pydantic did before."""
        censored = Censored(Prior("Normal"), lower=lower)

        assert censored.lower == expected
        assert type(censored.lower) is float
