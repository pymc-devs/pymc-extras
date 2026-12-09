from functools import wraps
from inspect import signature

import pytensor.tensor as pt

from pymc import Data, Model


def as_model(*model_args, **model_kwargs):
    R"""
    Decorator to provide context to PyMC models declared in a function.
    This removes all need to think about context managers and lets you separate creating a generative model from using the model.
    Additionally, a coords argument is added to the function so coords can be changed during function invocation

    All parameters are wrapped with a `pm.Data` object if the underlying type of the data supports it.

    Adapted from `Rob Zinkov's blog post <https://www.zinkov.com/posts/2023-alternative-frontends-pymc/>`_ and inspired by the `sampled <https://github.com/colcarroll/sampled>`_ decorator for PyMC3.

    Examples
    --------
    Create a model with the standard PyMC context manager.

    .. code-block:: python

        import pymc as pm

        with pm.Model(coords={"obs": ["a", "b"]}) as model:
            pm.Normal("x", 0.0, 1.0, dims="obs")
            pm.sample()

    The same model can be defined with the decorator, passing coords when
    decorating the function.

    .. code-block:: python

        import pymc as pm
        import pymc_extras as pmx


        @pmx.as_model(coords={"obs": ["a", "b"]})
        def basic_model():
            pm.Normal("x", 0.0, 1.0, dims="obs")


        m = basic_model()
        pm.sample(model=m)

    Alternatively, pass coords when calling the decorated function.

    .. code-block:: python

        import pymc as pm
        import pymc_extras as pmx


        @pmx.as_model()
        def basic_model():
            pm.Normal("x", 0.0, 1.0, dims="obs")


        m = basic_model(coords={"obs": ["a", "b"]})
        pm.sample(model=m)

    Model data can be passed as function arguments. This example fits a logistic
    regression and then generates out-of-sample posterior predictive samples on a
    new grid with new data of a different size.

    .. code-block:: python

        import numpy as np
        import pymc as pm
        import pymc_extras as pmx

        x = np.random.normal(size=100)
        y = np.random.binomial(1, 0.5, size=100)


        @pmx.as_model()
        def logistic_model(x, y):
            alpha = pm.Normal("alpha")
            beta = pm.Normal("beta")
            p = pm.Deterministic("p", pm.math.sigmoid(alpha + beta * x))
            pm.Bernoulli("obs", p=p, observed=y, shape=x.shape[0])


        lm = logistic_model(x, y)
        idata = pm.sample(model=lm)

        x_grid = np.linspace(x.min(), x.max(), 20)
        y_grid = np.random.binomial(1, 0.5, size=20)
        lm_grid = logistic_model(x_grid, y_grid)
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
                    # Only wrap pm.Data around values pytensor can process
                    try:
                        _ = pt.as_tensor_variable(v)
                        ba.arguments[name] = Data(name, v)
                    except (NotImplementedError, TypeError, ValueError):
                        pass
                f(*ba.args, **ba.kwargs)
            return m

        return make_model

    return decorator
