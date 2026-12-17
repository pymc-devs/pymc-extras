import warnings

import pymc as pm

from pymc.model.transform.optimization import freeze_dims_and_data


def _resolve_gradient_backend(
    gradient_backend: str | None, backend: str | None, compile_kwargs: dict | None
) -> str | None:
    """Warn about the deprecated ``gradient_backend``, mapping ``"jax"`` to ``backend="jax"``."""
    if gradient_backend is None:
        return backend
    warnings.warn(
        "`gradient_backend` is deprecated: derivatives are always taken by PyTensor. "
        'Use `backend="jax"` to compile with JAX.',
        FutureWarning,
        stacklevel=3,
    )
    # The old API required `compile_kwargs={"mode": "JAX"}` alongside "jax", so an explicit mode wins
    if gradient_backend == "jax" and backend is None and "mode" not in (compile_kwargs or {}):
        return "jax"
    return backend


def find_MAP(*args, **kwargs):
    """Deprecated alias of :func:`pymc.find_MAP` returning a DataTree.

    .. deprecated::
        Use :func:`pymc.find_MAP` with ``return_inferencedata=True``. Of the old keywords,
        ``jitter_rvs`` is now ``jitter=True``, ``gradient_backend="jax"`` is ``backend="jax"``,
        and ``freeze_model=True`` is a model passed through
        :func:`pymc.model.transform.optimization.freeze_dims_and_data`.
    """
    warnings.warn(
        "`pymc_extras.find_MAP` is deprecated, use `pymc.find_MAP` instead.",
        FutureWarning,
        stacklevel=2,
    )
    kwargs["backend"] = _resolve_gradient_backend(
        kwargs.pop("gradient_backend", None), kwargs.get("backend"), kwargs.get("compile_kwargs")
    )
    if (jitter_rvs := kwargs.pop("jitter_rvs", None)) is not None:
        warnings.warn("`jitter_rvs` is deprecated, use `jitter=True`.", FutureWarning, stacklevel=2)
        kwargs["jitter"] = kwargs.get("jitter") or bool(jitter_rvs)
    if (freeze_model := kwargs.pop("freeze_model", None)) is not None:
        warnings.warn(
            "`freeze_model` is deprecated, pass a model frozen with `freeze_dims_and_data`.",
            FutureWarning,
            stacklevel=2,
        )
        if freeze_model:
            kwargs["model"] = freeze_dims_and_data(pm.modelcontext(kwargs.get("model")))
    kwargs.setdefault("return_inferencedata", True)
    kwargs.setdefault("jitter", False)
    return pm.find_MAP(*args, **kwargs)
