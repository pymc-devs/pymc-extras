from functools import wraps
from inspect import signature

from pymc import Model
from pymc.dims import Data, as_xtensor


def as_model(*model_args, **model_kwargs):
    R"""
    Decorator to provide context to PyMC models declared in a function.
    This removes all need to think about context managers and lets you separate creating a generative model from using the model.
    Additionally, a coords argument is added to the function so coords can be changed during function invocation

    All parameters are wrapped with a `pm.Data` object if the underlying type of the data supports it.

    Adapted from `Rob Zinkov's blog post <https://www.zinkov.com/posts/2023-alternative-frontends-pymc/>`_ and inspired by the `sampled <https://github.com/colcarroll/sampled>`_ decorator for PyMC3.

    Examples
    --------
    .. code:: python

        import pymc as pm
        import pymc.dims as pmd
        import pymc_extras as pmx

        # The following are equivalent

        # standard PyMC API with context manager
        with pm.Model(coords={"obs": ["a", "b"]}) as model:
            x = pm.Normal("x", 0., 1., dims="obs")
            pm.sample()

        # functional API using decorator
        @pmx.dims.as_model(coords={"obs": ["a", "b"]})
        def basic_model():
            pmd.Normal("x", 0., 1., dims="obs")

        m = basic_model()
        pm.sample(model=m)

        # alternative way to use functional API
        @pmx.dims.as_model()
        def basic_model():
            pmd.Normal("x", 0., 1., dims="obs")

        m = basic_model(coords={"obs": ["a", "b"]})
        pm.sample(model=m)

        # Logistic regression with data passed as function arguments
        import numpy as np
        import xarray as xr

        coords = {"obs": np.arange(100)}
        x = xr.DataArray(np.random.normal(size=100), dims=("obs",))
        y = xr.DataArray(np.random.binomial(1, 0.5, size=100), dims=("obs",))

        @pmx.dims.as_model()
        def logistic_model(x, y):
            alpha = pmd.Normal("alpha")
            beta = pmd.Normal("beta")
            p = pmd.Deterministic("p", pmd.math.sigmoid(alpha + beta * x))
            pmd.Bernoulli("y_obs", p=p, observed=y, dims="obs")

        lm = logistic_model(x, y, coords=coords)
        idata = pm.sample(model=lm)

        # Out-of-sample posterior predictive on a new grid of the same size
        x_grid = xr.DataArray(np.linspace(x.values.min(), x.values.max(), 100), dims=("obs",))
        lm_grid = logistic_model(x_grid, y, coords=coords)
        post_idata = pm.sample_posterior_predictive(idata, model=lm_grid)

    """

    def decorator(f):
        @wraps(f)
        def make_model(*args, **kwargs):
            coords = model_kwargs.pop("coords", {}) | kwargs.pop("coords", {})
            sig = signature(f)
            ba = sig.bind(*args, **kwargs)
            ba.apply_defaults()

            with Model(*model_args, coords=coords, **model_kwargs) as m:
                for name, v in ba.arguments.items():
                    # Only wrap pmd.Data around values that can be converted to xtensor
                    try:
                        _ = as_xtensor(v)
                        ba.arguments[name] = Data(name, v)
                    except (NotImplementedError, TypeError, ValueError):
                        pass
                f(*ba.args, **ba.kwargs)
            return m

        return make_model

    return decorator
