import warnings

import pymc as pm

from pymc.model.transform.optimization import freeze_dims_and_data

from pymc_extras.inference.laplace_approx.laplace import (
    _resolve_gradient_backend,
    _resolve_jitter_rvs,
)


def find_MAP(*args, **kwargs):
    """Deprecated alias of :func:`pymc.find_MAP` returning a DataTree.

    .. deprecated::
        Use :func:`pymc.find_MAP` with ``return_inferencedata=True``. Of the old keywords,
        ``jitter_rvs`` is now ``jitter=True`` (which jitters all optimized variables),
        ``gradient_backend="jax"`` is ``backend="jax"``, and ``freeze_model=True`` is a model
        passed through :func:`pymc.model.transform.optimization.freeze_dims_and_data`.
    """
    warnings.warn(
        "`pymc_extras.find_MAP` is deprecated, use `pymc.find_MAP` instead.",
        FutureWarning,
        stacklevel=2,
    )
    kwargs["backend"] = _resolve_gradient_backend(
        kwargs.pop("gradient_backend", None), kwargs.get("backend"), kwargs.get("compile_kwargs")
    )
    kwargs["jitter"] = _resolve_jitter_rvs(
        kwargs.pop("jitter_rvs", None), kwargs.get("jitter", False)
    )
    if (freeze_model := kwargs.pop("freeze_model", None)) is not None:
        warnings.warn(
            "`freeze_model` is deprecated, pass a model frozen with `freeze_dims_and_data`.",
            FutureWarning,
            stacklevel=2,
        )
        if freeze_model:
            kwargs["model"] = freeze_dims_and_data(pm.modelcontext(kwargs.get("model")))
    kwargs.setdefault("return_inferencedata", True)
    return pm.find_MAP(*args, **kwargs)
