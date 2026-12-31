"""Class that represents a prior distribution.

The `Prior` class is a wrapper around PyMC distributions that allows the user
to create outside of the PyMC model.

Examples
--------
Create a normal prior.

.. code-block:: python

    from pymc_extras.prior import Prior

    normal = Prior("Normal")

Create a hierarchical normal prior by using distributions for the parameters
and specifying the dims.

.. code-block:: python

    hierarchical_normal = Prior(
        "Normal",
        mu=Prior("Normal"),
        sigma=Prior("HalfNormal"),
        dims="channel",
    )

Create a non-centered hierarchical normal prior with the `centered` parameter.

.. code-block:: python

    non_centered_hierarchical_normal = Prior(
        "Normal",
        mu=Prior("Normal"),
        sigma=Prior("HalfNormal"),
        dims="channel",
        # Only change needed to make it non-centered
        centered=False,
    )

Create a hierarchical beta prior by using Beta distribution, distributions for
the parameters, and specifying the dims.

.. code-block:: python

    hierarchical_beta = Prior(
        "Beta",
        alpha=Prior("HalfNormal"),
        beta=Prior("HalfNormal"),
        dims="channel",
    )

Create a transformed hierarchical normal prior by using the `transform`
parameter. Here the "sigmoid" transformation comes from `pm.math`.

.. code-block:: python

    transformed_hierarchical_normal = Prior(
        "Normal",
        mu=Prior("Normal"),
        sigma=Prior("HalfNormal"),
        transform="sigmoid",
        dims="channel",
    )

Create a prior with a custom transform function by registering it with
`register_tensor_transform`.

.. code-block:: python

    from pymc_extras.prior import register_tensor_transform


    def custom_transform(x):
        return x**2


    register_tensor_transform("square", custom_transform)

    custom_distribution = Prior("Normal", transform="square")

Create a prior with a distribution that is not in the `pymc` namespace by
registering it with `register_pymc_distribution`.

.. code-block:: python

    from pymc_extras.prior import register_pymc_distribution

    from my_package import CustomDistribution


    register_pymc_distribution("CustomDistribution", CustomDistribution)

    custom_distribution = Prior("CustomDistribution")

"""

from __future__ import annotations

import copy
import warnings

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from inspect import signature
from numbers import Number
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from pymc.distributions.shape_utils import Dims
from pytensor.graph import Variable
from pytensor.tensor import TensorVariable
from pytensor.xtensor.type import XTensorType
from xarray import DataArray, Dataset

from pymc_extras.deserialize import deserialize, register_deserialization

if TYPE_CHECKING:
    # Lazy import of experimental modules
    from pymc.dims import DimDistribution
    from pytensor.tensor import TensorLike
    from pytensor.xtensor.type import XTensorVariable

    type XTensorLike = TensorLike | DataArray


class UnsupportedShapeError(Exception):
    """Error for when the shapes from variables are not compatible."""


class UnsupportedDistributionError(Exception):
    """Error for when an unsupported distribution is used."""


class UnsupportedParameterizationError(Exception):
    """The follow parameterization is not supported."""


class MuAlreadyExistsError(Exception):
    """Error for when 'mu' is present in Prior."""

    def __init__(self, distribution: Prior) -> None:
        self.distribution = distribution
        self.message = f"The mu parameter is already defined in {distribution}"
        super().__init__(self.message)


class UnknownTransformError(Exception):
    """Error for when an unknown transform is used."""


def _remove_leading_xs(args: list[str | int]) -> list[str | int]:
    """Remove leading 'x' from the args."""
    while args and args[0] == "x":
        args.pop(0)

    return args


def handle_dims(x: pt.TensorLike, dims: Dims, desired_dims: Dims) -> pt.TensorVariable:
    """Take a tensor of dims `dims` and align it to `desired_dims`.

    Doesn't check for validity of the dims

    Parameters
    ----------
    x : pt.TensorLike
        The tensor to align.
    dims : Dims
        The current dimensions of the tensor.
    desired_dims : Dims
        The desired dimensions of the tensor.

    Returns
    -------
    pt.TensorVariable
        The aligned tensor.

    Examples
    --------
    Handle transpose 1D to 2D with new dimension.

    .. code-block:: python

        x = np.array([1, 2, 3])
        dims = "channel"

        desired_dims = ("channel", "group")

        handle_dims(x, dims, desired_dims)

    """
    x = pt.as_tensor_variable(x)

    if np.ndim(x) == 0:
        return x

    if dims is None:
        raise ValueError("handle_dims requires explicit dims, got None")
    if desired_dims is None:
        raise ValueError("handle_dims requires explicit desired_dims, got None")
    dims = dims if isinstance(dims, tuple) else (dims,)
    desired_dims = desired_dims if isinstance(desired_dims, tuple) else (desired_dims,)

    if difference := set(dims).difference(desired_dims):
        raise UnsupportedShapeError(
            f"Dims {dims} of data are not a subset of the desired dims {desired_dims}. "
            f"{difference} is missing from the desired dims."
        )

    aligned_dims = np.array(dims)[:, None] == np.array(desired_dims)

    missing_dims = aligned_dims.sum(axis=0) == 0
    new_idx = aligned_dims.argmax(axis=0)

    args = ["x" if missing else idx for (idx, missing) in zip(new_idx, missing_dims, strict=False)]
    args = _remove_leading_xs(args)
    return x.dimshuffle(*args)


DimHandler = Callable[[pt.TensorLike, Dims], pt.TensorLike]
"""A function that takes a tensor and its current dims and makes it broadcastable to the desired dims."""


def create_dim_handler(desired_dims: Dims) -> DimHandler:
    """Wrap the :func:`handle_dims` function to always use the same desired_dims.

    Parameters
    ----------
    desired_dims : Dims
        The desired dimensions to align to.

    Returns
    -------
    DimHandler
        A function that takes a tensor and its current dims and aligns it to
        the desired dims.


    Examples
    --------
    Create a dim handler to align to ("channel", "group").

    .. code-block:: python

        import numpy as np

        from pymc_extras.prior import create_dim_handler

        dim_handler = create_dim_handler(("channel", "group"))

        result = dim_handler(np.array([1, 2, 3]), dims="channel")


    """

    def func(x: pt.TensorLike, dims: Dims) -> pt.TensorVariable:
        return handle_dims(x, dims, desired_dims)

    return func


def _dims_to_str(obj: tuple[str, ...]) -> str:
    if len(obj) == 1:
        return f'"{obj[0]}"'

    return "(" + ", ".join(f'"{i}"' if isinstance(i, str) else str(i) for i in obj) + ")"


CUSTOM_DISTRIBUTIONS: dict[str, type] = {}
"""Registry of regular PyMC distributions for the `Prior` class.

Holds classes with a `dist` classmethod: `pm.Distribution` subclasses,
bare classes such as `pymc_extras.distributions.Skellam`, and wrappers.
"""

CUSTOM_DIM_DISTRIBUTIONS: dict[str, type[DimDistribution]] = {}
"""Registry of pymc.dims distributions for the `Prior` class, used with xdist=True."""


def register_pymc_distribution(name: str, distribution: type) -> None:
    """Register a custom PyMC distribution to be used in the `Prior` class.

    The registry is picked from the class itself: a
    `pymc.dims.DimDistribution` subclass is registered for xdist usage, and
    a class with a `dist` classmethod (including `pm.Distribution`
    subclasses and bare classes such as `pymc_extras.distributions.Skellam`)
    is registered for the regular path.

    Parameters
    ----------
    name : str
        The name of the distribution. Must not already resolve to a
        distribution in the `pymc` or `pymc.dims` namespace.
    distribution : type
        The distribution class. Must be a `pymc.dims.DimDistribution`
        subclass or provide a `dist` classmethod with named parameters.

    Notes
    -----
    Registering a name that already resolves to a distribution in the
    `pymc` or `pymc.dims` namespace raises `ValueError`: the registry only
    adds new names and does not override built-ins.

    Re-registering a custom name with a different class emits a
    `UserWarning`.

    The `dist` classmethod of `distribution` must declare named parameters,
    not only ``*args``/``**kwargs``: the `Prior` class reads the parameter
    names from that signature to validate and pass parameters.

    Names that are already module attributes of `pymc_extras.prior` (such
    as "Censored") are not reachable through the module-level
    `pymc_extras.prior.<Name>` accessor.

    A `Prior` keeps the class resolved at construction time;
    re-registering a name afterwards affects new instances only.
    Copies of an existing `Prior`, `from_dict`, and `constrain` build
    a new instance by name, so they look the name up again and may
    pick up a re-registered class.

    The `.preliz` property and `.constrain()` look the name up in
    PreliZ and ignore the registry: a registered-only name is not
    available to them.

    Examples
    --------
    Register a distribution that is not in the `pymc` namespace.

    .. code-block:: python

        from pymc_extras.prior import Prior, register_pymc_distribution

        from pymc_extras.distributions import Skellam


        register_pymc_distribution("Skellam", Skellam)

        prior = Prior("Skellam", mu1=5, mu2=2, dims="match")

    Register a pymc.dims class for xdist usage (inferred from the class).

    .. code-block:: python

        import pymc.dims as pmd

        from pymc_extras.prior import register_pymc_distribution


        register_pymc_distribution("MyNormal", pmd.Normal)

    """
    if not isinstance(distribution, type):
        raise TypeError(f"distribution must be a class, got {type(distribution).__name__}")

    import pymc.dims as pmd

    is_dim = issubclass(distribution, pmd.DimDistribution)
    if not is_dim and not callable(getattr(distribution, "dist", None)):
        raise TypeError(
            f"{distribution!r} is not a pymc.dims.DimDistribution and has no "
            "'dist' classmethod; it cannot be used in the Prior class"
        )

    if not _get_pymc_parameters(distribution):
        raise TypeError(
            f"{distribution!r} does not declare named parameters in its "
            "'dist' classmethod; the Prior class reads the parameter names "
            "from that signature, so it cannot be used"
        )

    registry, namespace = (CUSTOM_DIM_DISTRIBUTIONS, pmd) if is_dim else (CUSTOM_DISTRIBUTIONS, pm)

    namespace_distribution = getattr(namespace, name, None)
    if callable(getattr(namespace_distribution, "dist", None)):
        raise ValueError(
            f"{name!r} already resolves to the distribution "
            f"{namespace.__name__}.{namespace_distribution.__name__}; "
            "register_pymc_distribution does not override built-in names, "
            "use a different name"
        )

    existing = registry.get(name)
    if existing is not None and existing is not distribution:
        warnings.warn(
            f"Re-registering {name!r}: {existing.__name__} will be replaced by "
            f"{distribution.__name__} in the Prior class",
            UserWarning,
            stacklevel=2,
        )

    registry[name] = distribution


def _get_pymc_distribution(name: str) -> type[pm.Distribution]:
    if name in CUSTOM_DISTRIBUTIONS:
        return CUSTOM_DISTRIBUTIONS[name]

    try:
        return getattr(pm, name)
    except AttributeError:
        pass

    if name in CUSTOM_DIM_DISTRIBUTIONS:
        raise UnsupportedDistributionError(
            f"{name!r} is only registered as a pymc.dims distribution; "
            "register a regular distribution class to use it without xdist=True"
        )
    raise UnsupportedDistributionError(
        f"PyMC doesn't have a distribution of name {name!r}. "
        "Use register_pymc_distribution to add it."
    )


def _get_pymc_dim_distribution(name: str) -> type[DimDistribution]:
    if name in CUSTOM_DIM_DISTRIBUTIONS:
        return CUSTOM_DIM_DISTRIBUTIONS[name]

    import pymc.dims as pmd

    try:
        return getattr(pmd, name)
    except AttributeError:
        pass

    if name in CUSTOM_DISTRIBUTIONS:
        raise UnsupportedDistributionError(
            f"{name!r} is only registered as a regular distribution; "
            "register a pymc.dims class to use it with xdist=True"
        )
    raise UnsupportedDistributionError(
        f"PyMC.dims doesn't have a distribution of name {name!r}. "
        "Use register_pymc_distribution to add it."
    )


def _resolve_any_distribution(name: str) -> type:
    """Resolve a distribution for construction-time introspection.

    Tries the regular path first and then the pymc.dims path, so a `Prior`
    referencing a dim-only registered distribution can still be constructed.
    Variable creation uses the classes resolved once in the distribution
    setter, not a fresh lookup of the name.
    """
    try:
        return _get_pymc_distribution(name)
    except UnsupportedDistributionError as regular_error:
        try:
            return _get_pymc_dim_distribution(name)
        except UnsupportedDistributionError:
            raise regular_error from None


Transform = Callable[[pt.TensorLike], pt.TensorLike]

CUSTOM_TRANSFORMS: dict[str, Transform] = {}


def register_tensor_transform(name: str, transform: Transform) -> None:
    """Register a tensor transform function to be used in the `Prior` class.

    Parameters
    ----------
    name : str
        The name of the transform.
    func : Callable[[pt.TensorLike], pt.TensorLike]
        The function to apply to the tensor.

    Examples
    --------
    Register a custom transform function.

    .. code-block:: python

        from pymc_extras.prior import (
            Prior,
            register_tensor_transform,
        )


        def custom_transform(x):
            return x**2


        register_tensor_transform("square", custom_transform)

        custom_distribution = Prior("Normal", transform="square")

    """
    CUSTOM_TRANSFORMS[name] = transform


def _get_transform(name: str, xdist: bool = False) -> Transform:
    if name in CUSTOM_TRANSFORMS:
        return CUSTOM_TRANSFORMS[name]

    if xdist:
        import pytensor.xtensor as ptx

        for module in (ptx.math, ptx.linalg, ptx):
            try:
                return getattr(module, name)
            except AttributeError:
                continue
        raise UnknownTransformError(
            f"Function {name!r} not present in pytensor.xtensor or its submodules. "
            "If this is a custom function, register it with `pymc_extras.prior.register_tensor_transform` first."
        )
    else:
        for module in (pt, pm.math):
            try:
                return getattr(module, name)
            except AttributeError:
                continue
        raise UnknownTransformError(
            f"Function {name!r} not present in pytensor.tensor or pymc.math. "
            "If this is a custom function, register it with `pymc_extras.prior.register_tensor_transform` first."
        )


def _get_pymc_parameters(distribution: pm.Distribution) -> set[str]:
    return set(signature(distribution.dist).parameters.keys()) - {"kwargs", "args"}


@runtime_checkable
class VariableFactory(Protocol):
    '''Protocol for something that works like a Prior class.

    Sample with :func:`sample_prior`.

    Examples
    --------
    Create a custom variable factory.

    .. code-block:: python

        import pymc as pm

        import pytensor.tensor as pt

        from pymc_extras.prior import sample_prior, VariableFactory


        class PowerSumDistribution:
            """Create a distribution that is the sum of powers of a base distribution."""

            def __init__(self, distribution: VariableFactory, n: int):
                self.distribution = distribution
                self.n = n

            @property
            def dims(self):
                return self.distribution.dims

            def create_variable(self, name: str) -> "TensorVariable":
                raw = self.distribution.create_variable(f"{name}_raw")
                return pm.Deterministic(
                    name,
                    pt.sum([raw**n for n in range(1, self.n + 1)], axis=0),
                    dims=self.dims,
                )


        cubic = PowerSumDistribution(Prior("Normal"), n=3)
        samples = sample_prior(cubic)

    '''

    dims: tuple[str, ...] | None
    """The dimensions of the variable to create."""

    def create_variable(self, name: str, xdist: bool = False) -> TensorVariable | XTensorVariable:
        """Create a variable."""


def sample_prior(
    factory: VariableFactory,
    coords=None,
    name: str = "variable",
    wrap: bool = False,
    xdist: bool = False,
    **sample_prior_predictive_kwargs,
) -> Dataset:
    """Sample the prior for an arbitrary VariableFactory.

    Parameters
    ----------
    factory : VariableFactory
        The factory to sample from.
    coords : dict[str, list[str]], optional
        The coordinates for the variable, by default None.
        Only required if the dims are specified.
    name : str, optional
        The name of the variable, by default "variable".
    wrap : bool, optional
        Whether to wrap the variable in a `pm.Deterministic` node, by default False.
    sample_prior_predictive_kwargs : dict
        Additional arguments to pass to `pm.sample_prior_predictive`.
    xdist: bool, default False
        Whether to create a pymc.dims variable or a regular pymc variable

    Returns
    -------
    Dataset
        The dataset of the prior samples.

    Example
    -------
    Sample from an arbitrary variable factory.

    .. code-block:: python

        import pymc as pm

        import pytensor.tensor as pt

        from pymc_extras.prior import sample_prior


        class CustomVariableDefinition:
            def __init__(self, dims, n: int):
                self.dims = dims
                self.n = n

            def create_variable(self, name: str) -> "TensorVariable":
                x = pm.Normal(f"{name}_x", mu=0, sigma=1, dims=self.dims)
                return pt.sum([x**n for n in range(1, self.n + 1)], axis=0)


        cubic = CustomVariableDefinition(dims=("channel",), n=3)
        coords = {"channel": ["C1", "C2", "C3"]}
        # Doesn't include the return value
        prior = sample_prior(cubic, coords=coords)

        prior_with = sample_prior(cubic, coords=coords, wrap=True)

    """
    coords = coords or {}

    dims = factory.dims
    if dims is not None:
        if isinstance(factory.dims, str):
            dims = (factory.dims,)
        else:
            dims = factory.dims

        if missing_keys := set(dims) - set(coords.keys()):
            raise KeyError(f"Coords are missing the following dims: {missing_keys}")

    with pm.Model(coords=coords) as model:
        if xdist:
            var = factory.create_variable(name, xdist=True)
        else:
            # Backwards compatibility when the xdist kwarg didn't exist
            var = factory.create_variable(name)
        if wrap:
            if xdist:
                from pymc.dims import Deterministic

                det_class = Deterministic
            else:
                det_class = pm.Deterministic

            det_class(name, var, dims=dims)

    return pm.sample_prior_predictive(
        model=model,
        **sample_prior_predictive_kwargs,
    ).prior.dataset


def _check_observed(observed, xdist: bool) -> None:
    """Refuse a likelihood with nothing to condition on.

    Raises on the ``pymc.dims`` path. Without ``xdist`` the value has been
    passed to PyMC untouched since the method arrived, so that path warns
    first and will raise in a future release.
    """
    if observed is not None:
        return

    message = (
        "observed cannot be None. A likelihood needs observations; use "
        "create_variable for a variable without them."
    )
    if xdist:
        raise ValueError(message)

    warnings.warn(
        f"{message} This will become an error in a future release.",
        FutureWarning,
        stacklevel=3,
    )


def _param_value_with_dims(param: str, value, dims: Dims | None):
    """Infer parameter dims positionally.

    This is a transition helper to guide users into defining DataArray parameters explicitly.
    """
    if hasattr(value, "dims"):
        return value

    if isinstance(value, list | tuple | Number):
        value = np.asarray(value)

    if value.ndim > 0:
        if dims is None:
            raise ValueError(
                f"Cannot infer dims of array-like parameter {param}. Use DataArray with explicit dims"
            )
        else:
            parameter_dims = dims[::-1][: value.ndim]
            warnings.warn(
                f"Implicit conversion of array-like parameter {param} to DataArray with dims {parameter_dims}. "
                "Use DataArray with explicit dims to avoid this warning",
                stacklevel=2,
            )
            if isinstance(value, Variable):
                from pytensor.xtensor import as_xtensor

                value = as_xtensor(value, dims=parameter_dims)
            else:
                value = DataArray(value, dims=parameter_dims)

    return value


def _serialize_value(value):
    """Encode a value for the dictionary form of a distribution.

    Scalars pass through unchanged, numpy arrays become lists, and an
    ``xarray.DataArray`` becomes a ``{"class": "DataArray", ...}`` mapping. A
    pytensor variable is evaluated first, then handled as above.
    """
    if isinstance(value, Variable):
        if isinstance(value.type, pt.TensorType):
            value = value.eval()
        elif isinstance(value.type, XTensorType):
            value = DataArray(value.eval(), dims=value.type.dims)
        else:
            raise ValueError(f"Cannot serialize pytensor variable of type {value.type}")

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, DataArray):
        return {
            "class": "DataArray",
            "data": value.data.tolist(),
            "dims": list(value.dims),
        }

    return value


class Prior:
    """A class to represent a prior distribution.

    Make use of the various helper methods to understand the distributions
    better.

    - `preliz` attribute to get the equivalent distribution in `preliz`
    - `sample_prior` method to sample from the prior
    - `to_graph` get a dummy model graph with the distribution
    - `constrain` to shift the distribution to a different range

    Parameters
    ----------
    distribution : str
        The name of PyMC distribution.
    dims : Dims, optional
        The dimensions of the variable, by default None
    centered : bool, optional
        Whether the variable is centered or not, by default True.
        Only allowed for Normal distribution.
    transform : str, optional
        The name of the transform to apply to the variable after it is
        created, by default None or no transform. The transformation must
        be registered with `register_tensor_transform` function or
        be available in either `pytensor.tensor` or `pymc.math`.

    Examples
    --------
    Create a normal prior.

    .. code-block:: python

        from pymc_extras.prior import Prior

        normal = Prior("Normal")

    Create a hierarchical normal prior by using distributions for the parameters
    and specifying the dims.

    .. code-block:: python

        hierarchical_normal = Prior(
            "Normal",
            mu=Prior("Normal"),
            sigma=Prior("HalfNormal"),
            dims="channel",
        )

    Create a non-centered hierarchical normal prior with the `centered` parameter.

    .. code-block:: python

        non_centered_hierarchical_normal = Prior(
            "Normal",
            mu=Prior("Normal"),
            sigma=Prior("HalfNormal"),
            dims="channel",
            # Only change needed to make it non-centered
            centered=False,
        )

    Create a hierarchical beta prior by using Beta distribution, distributions for
    the parameters, and specifying the dims.

    .. code-block:: python

        hierarchical_beta = Prior(
            "Beta",
            alpha=Prior("HalfNormal"),
            beta=Prior("HalfNormal"),
            dims="channel",
        )

    Create a transformed hierarchical normal prior by using the `transform`
    parameter. Here the "sigmoid" transformation comes from `pm.math`.

    .. code-block:: python

        transformed_hierarchical_normal = Prior(
            "Normal",
            mu=Prior("Normal"),
            sigma=Prior("HalfNormal"),
            transform="sigmoid",
            dims="channel",
        )

    Create a prior with a custom transform function by registering it with
    :func:`register_tensor_transform`.

    .. code-block:: python

        from pymc_extras.prior import register_tensor_transform


        def custom_transform(x):
            return x**2


        register_tensor_transform("square", custom_transform)

        custom_distribution = Prior("Normal", transform="square")

    """

    # Taken from https://en.wikipedia.org/wiki/Location%E2%80%93scale_family
    non_centered_distributions: dict[str, dict[str, float]] = {
        "Normal": {"mu": 0, "sigma": 1},
        "StudentT": {"mu": 0, "sigma": 1},
        "ZeroSumNormal": {"sigma": 1},
    }
    """Available non-centered distributions and their default parameters."""

    pymc_distribution: type
    """The distribution class resolved at construction time.

    Can also be a `pymc.dims` class when the name is only registered for
    xdist usage.
    """

    def __init__(
        self,
        distribution: str,
        *,
        dims: Dims | None = None,
        centered: bool = True,
        transform: str | None = None,
        core_dims: Sequence[str] | str | None = (),
        **parameters,
    ) -> None:
        if not isinstance(centered, bool | np.bool_):
            raise TypeError(f"centered must be a bool, got {type(centered)}")

        self.distribution = distribution
        self.parameters = parameters
        self.dims = dims
        self.centered = bool(centered)
        self.transform = transform
        if core_dims is None:
            core_dims = ()
        elif isinstance(core_dims, str):
            core_dims = (core_dims,)
        else:
            core_dims = tuple(core_dims)
        self.core_dims = core_dims

        if not all(isinstance(dim, str) for dim in self.core_dims):
            raise TypeError(f"core_dims must be a sequence of strings, got {self.core_dims!r}")

        self._checks()

    @property
    def distribution(self) -> str:
        """The name of the PyMC distribution."""
        return self._distribution

    @distribution.setter
    def distribution(self, distribution: str) -> None:
        if hasattr(self, "_distribution"):
            raise AttributeError("Can't change the distribution")

        if not isinstance(distribution, str):
            raise TypeError(
                f"Input should be a valid string for the distribution name, got {type(distribution)}"
            )

        self._distribution = distribution
        # Resolve the classes once so validation and variable creation agree
        # even if the name is re-registered later. Each creation path stores
        # either its class or the error raised when the name is not available
        # on that path.
        self.pymc_distribution = _resolve_any_distribution(distribution)
        try:
            self._regular_distribution = _get_pymc_distribution(distribution)
        except UnsupportedDistributionError as error:
            # Drop the traceback so the stored error does not keep the
            # frames (and their local variables) alive as long as the
            # `Prior` instance.
            self._regular_distribution = error.with_traceback(None)

        try:
            self._dim_distribution = _get_pymc_dim_distribution(distribution)
        except UnsupportedDistributionError as error:
            self._dim_distribution = error.with_traceback(None)

    @property
    def transform(self) -> str | None:
        """The name of the transform to apply to the variable after it is created."""
        return self._transform

    @transform.setter
    def transform(self, transform: str | None) -> None:
        if transform is not None and not isinstance(transform, str):
            raise TypeError(f"Input should be a valid string for transform, got {type(transform)}")

        self._transform = transform
        if transform is not None:
            # Validate transform exists
            _get_transform(transform)

    @property
    def dims(self) -> Dims | None:
        """The dimensions of the variable."""
        return self._dims

    @dims.setter
    def dims(self, dims) -> None:
        if dims is None:
            self._dims = None
            return

        if isinstance(dims, str):
            dims = (dims,)
        elif not isinstance(dims, tuple):
            dims = tuple(dims)

        if not all(dim is None or isinstance(dim, str) for dim in dims):
            raise TypeError(f"dims must be a sequence of strings, got {dims!r}")

        self._dims = dims
        self._param_dims_work()
        self._unique_dims()

    def __getitem__(self, key: str) -> Prior | Any:
        """Return the parameter of the prior."""
        return self.parameters[key]

    def _checks(self) -> None:
        if not self.centered:
            self._correct_non_centered_distribution()

        self._parameters_are_at_least_subset_of_pymc()
        self._convert_lists_to_numpy()
        self._parameters_are_correct_type()

    def _parameters_are_at_least_subset_of_pymc(self) -> None:
        pymc_params = _get_pymc_parameters(self.pymc_distribution)
        if not set(self.parameters.keys()).issubset(pymc_params):
            msg = (
                f"Parameters {set(self.parameters.keys())} "
                "are not a subset of the pymc distribution "
                f"parameters {set(pymc_params)}"
            )
            raise ValueError(msg)

    def _convert_lists_to_numpy(self) -> None:
        def convert(x):
            if not isinstance(x, list):
                return x

            return np.array(x)

        self.parameters = {key: convert(value) for key, value in self.parameters.items()}

    def _parameters_are_correct_type(self) -> None:
        supported_types = (
            Variable,
            Prior,
            int,
            float,
            np.ndarray,
            DataArray,
            VariableFactory,
        )

        incorrect_types = {
            param: type(value)
            for param, value in self.parameters.items()
            if not isinstance(value, supported_types)
        }
        if incorrect_types:
            msg = (
                "Parameters must be one of the following types: "
                f"(int, float, np.array, Prior, pt.TensorVariable). Incorrect parameters: {incorrect_types}"
            )
            raise ValueError(msg)

    def _correct_non_centered_distribution(self) -> None:
        if not self.centered and self.distribution not in self.non_centered_distributions:
            raise UnsupportedParameterizationError(
                f"{self.distribution!r} is not supported for non-centered parameterization. "
                f"Choose from {list(self.non_centered_distributions.keys())}"
            )

        required_parameters = set(self.non_centered_distributions[self.distribution].keys())

        if set(self.parameters.keys()) < required_parameters:
            msg = " and ".join([f"{param!r}" for param in required_parameters])
            raise ValueError(
                f"Must have at least {msg} parameter for non-centered for {self.distribution!r}"
            )

    def _unique_dims(self) -> None:
        if not self.dims:
            return

        if len(self.dims) != len(set(self.dims)):
            raise ValueError("Dims must be unique")

    def _param_dims_work(self) -> None:
        if self.dims is None:
            return

        other_dims_set = set()
        for value in self.parameters.values():
            if (other_dims := getattr(value, "dims", None)) is not None:
                other_dims_set.update(other_dims)

        if not other_dims_set.issubset(self.dims):
            raise UnsupportedShapeError(
                f"Parameter dims {other_dims} are not a subset of the prior dims {self.dims}"
            )

    def __str__(self) -> str:
        """Return a string representation of the prior."""
        param_str = ", ".join([f"{param}={value}" for param, value in self.parameters.items()])
        param_str = "" if not param_str else f", {param_str}"
        core_dims = f", core_dims={self.core_dims}" if self.core_dims else ""
        dim_str = f", dims={_dims_to_str(self.dims)}" if self.dims is not None else ""
        centered_str = f", centered={self.centered}" if not self.centered else ""
        transform_str = f', transform="{self.transform}"' if self.transform else ""
        return f'Prior("{self.distribution}"{param_str}{core_dims}{dim_str}{centered_str}{transform_str})'

    def __repr__(self) -> str:
        """Return a string representation of the prior."""
        return f"{self}"

    def _create_parameter(self, param, value, name, xdist: bool = False):
        if not hasattr(value, "create_variable"):
            if xdist:
                return _param_value_with_dims(param, value, dims=self.dims)
            else:
                return value

        child_name = f"{name}_{param}"
        if xdist:
            return value.create_variable(child_name, xdist=True)
        else:
            return self.dim_handler(value.create_variable(child_name), value.dims or ())

    def _creation_distribution(self, xdist: bool) -> type:
        """Return the distribution class resolved at construction time.

        Variable creation does not re-resolve the name, so re-registering a
        name after a `Prior` was built does not change existing instances.
        When the name was not available on the requested path at construction
        time, the error captured then is raised.
        """
        resolved = self._dim_distribution if xdist else self._regular_distribution
        if isinstance(resolved, UnsupportedDistributionError):
            # A new error object each time: re-raising the stored one would
            # keep growing its traceback (and the locals it captures) on
            # every failed creation attempt.
            raise UnsupportedDistributionError(*resolved.args)
        return resolved

    def _create_centered_variable(self, name: str, xdist: bool = False):
        parameters = {
            param: self._create_parameter(param, value, name, xdist=xdist)
            for param, value in self.parameters.items()
        }
        pymc_distribution = self._creation_distribution(xdist)
        core_dims_kwargs = {"core_dims": self.core_dims} if xdist else {}

        return pymc_distribution(name, **parameters, **core_dims_kwargs, dims=self.dims)

    def _create_non_centered_variable(
        self, name: str, xdist: bool = False
    ) -> TensorVariable | XTensorVariable:
        def handle_variable(var_name: str):
            parameter = self.parameters[var_name]
            if not hasattr(parameter, "create_variable"):
                if xdist:
                    return _param_value_with_dims(var_name, parameter, dims=self.dims)
                else:
                    return parameter

            if xdist:
                return parameter.create_variable(f"{name}_{var_name}", xdist=True)
            else:
                return self.dim_handler(
                    parameter.create_variable(f"{name}_{var_name}"),
                    parameter.dims,
                )

        defaults = self.non_centered_distributions[self.distribution]
        other_parameters = {
            param: handle_variable(param)
            for param in self.parameters.keys()
            if param not in defaults
        }
        pymc_distribution = self._creation_distribution(xdist)
        core_dims_kwargs = {"core_dims": self.core_dims} if xdist else {}

        offset = pymc_distribution(
            f"{name}_offset",
            **defaults,
            **other_parameters,
            dims=self.dims,
            **core_dims_kwargs,
        )

        if "mu" in self.parameters:
            mu = (
                handle_variable("mu")
                if isinstance(self.parameters["mu"], Prior)
                else self.parameters["mu"]
            )
        else:
            mu = 0

        sigma = (
            handle_variable("sigma")
            if isinstance(self.parameters["sigma"], Prior)
            else self.parameters["sigma"]
        )

        if xdist:
            from pymc.dims import Deterministic

            det_class = Deterministic

        else:
            det_class = pm.Deterministic

        return det_class(
            name,
            mu + sigma * offset,
            dims=self.dims,
        )

    def create_variable(self, name: str, xdist: bool = False) -> TensorVariable | XTensorVariable:
        """Create a PyMC variable from the prior.

        Must be used in a PyMC model context.

        Parameters
        ----------
        name : str
            The name of the variable.
        xdist: bool, default False
            Whether to create a variable from pymc.dims or regular pymc distributions

        Returns
        -------
        TensorVariable | XTensorVariable
            The PyMC variable.

        Examples
        --------
        Create a hierarchical normal variable in larger PyMC model.

        .. code-block:: python

            dist = Prior(
                "Normal",
                mu=Prior("Normal"),
                sigma=Prior("HalfNormal"),
                dims="channel",
            )

            coords = {"channel": ["C1", "C2", "C3"]}
            with pm.Model(coords=coords):
                var = dist.create_variable("var")

        """
        # FIXME: We shouldn't mutate self when creating variables
        self.dim_handler = create_dim_handler(self.dims or ())

        if self.transform:
            var_name = f"{name}_raw"
            pytensor_transform = _get_transform(self.transform, xdist=xdist)

            def transform(var):
                if xdist:
                    from pymc.dims import Deterministic

                    det_class = Deterministic
                else:
                    det_class = pm.Deterministic

                return det_class(name, pytensor_transform(var), dims=self.dims)

        else:
            var_name = name

            def transform(var):
                return var

        create_variable = (
            self._create_centered_variable if self.centered else self._create_non_centered_variable
        )
        var = create_variable(name=var_name, xdist=xdist)
        return transform(var)

    @property
    def preliz(self):
        """Create an equivalent preliz distribution.

        Helpful to visualize a distribution when it is univariate.

        Returns
        -------
        preliz.distributions.Distribution

        Examples
        --------
        Create a preliz distribution from a prior.

        .. code-block:: python

            from pymc_extras.prior import Prior

            dist = Prior("Gamma", alpha=5, beta=1)
            dist.preliz.plot_pdf()

        """
        import preliz as pz

        return pz.from_prior(self)

    def to_dict(self) -> dict[str, Any]:
        """Convert the prior to dictionary format.

        Nonempty ``core_dims`` are preserved alongside ``dims``, including in
        nested priors. Empty ``core_dims`` are omitted for backward compatibility.

        Returns
        -------
        dict[str, Any]
            The dictionary format of the prior.

        Examples
        --------
        Convert a prior to the dictionary format.

        .. code-block:: python

            from pymc_extras.prior import Prior

            dist = Prior("Normal", mu=0, sigma=1)

            dist.to_dict()

        Convert a hierarchical prior to the dictionary format.

        .. code-block:: python

            dist = Prior(
                "Normal",
                mu=Prior("Normal"),
                sigma=Prior("HalfNormal"),
                dims="channel",
            )

            dist.to_dict()

        """
        data: dict[str, Any] = {
            "dist": self.distribution,
        }
        if self.parameters:

            def handle_value(value):
                if isinstance(value, Prior):
                    return value.to_dict()

                value = _serialize_value(value)

                if hasattr(value, "to_dict"):
                    return value.to_dict()

                return value

            data["kwargs"] = {
                param: handle_value(value) for param, value in self.parameters.items()
            }
        if not self.centered:
            data["centered"] = False

        if self.dims is not None:
            data["dims"] = self.dims

        if self.core_dims:
            data["core_dims"] = self.core_dims

        if self.transform:
            data["transform"] = self.transform

        return data

    @classmethod
    def from_dict(cls, data) -> Prior:
        """Create a Prior from the dictionary format.

        ``core_dims`` are restored using the constructor's normalization. Older
        dictionaries without ``core_dims`` default to no core dimensions.

        Parameters
        ----------
        data : dict[str, Any]
            The dictionary format of the prior.

        Returns
        -------
        Prior
            The prior distribution.

        Examples
        --------
        Convert prior in the dictionary format to a Prior instance.

        .. code-block:: python

            from pymc_extras.prior import Prior

            data = {
                "dist": "Normal",
                "kwargs": {"mu": 0, "sigma": 1},
            }

            dist = Prior.from_dict(data)
            dist
            # Prior("Normal", mu=0, sigma=1)

        """
        if not isinstance(data, dict):
            msg = (
                "Must be a dictionary representation of a prior distribution. "
                f"Not of type: {type(data)}"
            )
            raise ValueError(msg)

        dist = data["dist"]
        kwargs = data.get("kwargs", {})

        def handle_value(value):
            if isinstance(value, dict):
                return deserialize(value)

            if isinstance(value, list):
                return np.array(value)

            return value

        kwargs = {param: handle_value(value) for param, value in kwargs.items()}
        centered = data.get("centered", True)
        dims = data.get("dims")
        if isinstance(dims, list):
            dims = tuple(dims)
        transform = data.get("transform")

        return cls(
            dist,
            dims=dims,
            centered=centered,
            transform=transform,
            core_dims=data.get("core_dims", ()),
            **kwargs,
        )

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: Any) -> Any:
        """Return the pydantic core schema so ``Prior`` works as a field type.

        Lets ``Prior`` be used directly in pydantic models
        (``beta: Prior``) without ``pymc_extras`` depending on pydantic:
        the import happens only when a user actually builds a pydantic
        schema. Values are validated as instances of ``Prior``.
        """
        from pydantic_core import core_schema

        return core_schema.is_instance_schema(cls)

    def constrain(self, lower: float, upper: float, mass: float = 0.95, kwargs=None) -> Prior:
        """Create a new prior with a given mass constrained within the given bounds.

        Wrapper around `preliz.maxent`.

        Parameters
        ----------
        lower : float
            The lower bound.
        upper : float
            The upper bound.
        mass: float = 0.95
            The mass of the distribution to keep within the bounds.
        kwargs : dict
            Additional arguments to pass to `pz.maxent`.

        Returns
        -------
        Prior
            The maximum entropy prior with a mass constrained to the given bounds.

        Examples
        --------
        Create a Beta distribution that is constrained to have 95% of the mass
        between 0.5 and 0.8.

        .. code-block:: python

            dist = Prior(
                "Beta",
            ).constrain(lower=0.5, upper=0.8)

        Create a Beta distribution with mean 0.6, that is constrained to
        have 95% of the mass between 0.5 and 0.8.

        .. code-block:: python

            dist = Prior(
                "Beta",
                mu=0.6,
            ).constrain(lower=0.5, upper=0.8)

        """
        from preliz import maxent

        if self.transform:
            raise ValueError("Can't constrain a transformed variable")

        if kwargs is None:
            kwargs = {}
            kwargs.setdefault("plot", False)

        if kwargs["plot"]:
            new_parameters = maxent(self.preliz, lower, upper, mass, **kwargs)[0].params_dict
        else:
            new_parameters = maxent(self.preliz, lower, upper, mass, **kwargs).params_dict

        return Prior(
            self.distribution,
            dims=self.dims,
            transform=self.transform,
            centered=self.centered,
            **new_parameters,
        )

    def __eq__(self, other) -> bool:
        """Check if two priors are equal."""
        if not isinstance(other, Prior):
            return False

        if set(self.parameters) != set(other.parameters):
            return False

        for key, value in self.parameters.items():
            other_value = other.parameters[key]
            if isinstance(value, np.ndarray | tuple | list | Number):
                if not np.array_equal(value, other_value):
                    return False
            elif isinstance(value, DataArray):
                if not value.equals(other_value):
                    return False
            elif not value == other_value:
                return False

        return (
            self.distribution == other.distribution
            and self.dims == other.dims
            and self.centered == other.centered
            and self.transform == other.transform
            and self.core_dims == other.core_dims
        )

    def sample_prior(
        self,
        coords=None,
        name: str = "variable",
        xdist: bool = False,
        **sample_prior_predictive_kwargs,
    ) -> Dataset:
        """Sample the prior distribution for the variable.

        Parameters
        ----------
        coords : dict[str, list[str]], optional
            The coordinates for the variable, by default None.
            Only required if the dims are specified.
        name : str, optional
            The name of the variable, by default "variable".
        sample_prior_predictive_kwargs : dict
            Additional arguments to pass to `pm.sample_prior_predictive`.

        Returns
        -------
        Dataset
            The dataset of the prior samples.

        Example
        -------
        Sample from a hierarchical normal distribution.

        .. code-block:: python

            dist = Prior(
                "Normal",
                mu=Prior("Normal"),
                sigma=Prior("HalfNormal"),
                dims="channel",
            )

            coords = {"channel": ["C1", "C2", "C3"]}
            prior = dist.sample_prior(coords=coords)

        """
        return sample_prior(
            factory=self,
            coords=coords,
            name=name,
            xdist=xdist,
            **sample_prior_predictive_kwargs,
        )

    def __deepcopy__(self, memo) -> Prior:
        """Return a deep copy of the prior."""
        if id(self) in memo:
            return memo[id(self)]

        copy_obj = Prior(
            self.distribution,
            dims=copy.copy(self.dims),
            centered=self.centered,
            transform=self.transform,
            core_dims=self.core_dims,
            **copy.deepcopy(self.parameters),
        )
        memo[id(self)] = copy_obj
        return copy_obj

    def deepcopy(self) -> Prior:
        """Return a deep copy of the prior."""
        return copy.deepcopy(self)

    def to_graph(self):
        """Generate a graph of the variables.

        Examples
        --------
        Create the graph for a 2D transformed hierarchical distribution.

        .. code-block:: python

            from pymc_extras.prior import Prior

            mu = Prior(
                "Normal",
                mu=Prior("Normal"),
                sigma=Prior("HalfNormal"),
                dims="channel",
            )
            sigma = Prior("HalfNormal", dims="channel")
            dist = Prior(
                "Normal",
                mu=mu,
                sigma=sigma,
                dims=("channel", "geo"),
                centered=False,
                transform="sigmoid",
            )

            dist.to_graph()

        .. image:: /_static/example-graph.png
            :alt: Example graph

        """
        coords = {name: ["DUMMY"] for name in self.dims or ()}
        with pm.Model(coords=coords) as model:
            self.create_variable("var")

        return pm.model_to_graphviz(model)

    def create_likelihood_variable(
        self,
        name: str,
        mu: TensorLike | XTensorLike,
        observed: TensorLike | XTensorLike,
        xdist: bool = False,
    ) -> TensorVariable | XTensorVariable:
        """Create a likelihood variable from the prior.

        Will require that the distribution has a `mu` parameter
        and that it has not been set in the parameters.

        Parameters
        ----------
        name : str
            The name of the variable.
        mu : TensorLike or XTensorLike
            The mu parameter for the likelihood.
        observed : TensorLike or XTensorLike
            The observed data.
        xdist: bool, default False
            Whether to create a variable from pymc.dims or regular pymc distributions

        Returns
        -------
        TensorVariable or XTensorVariable
            The PyMC variable.

        Examples
        --------
        Create a likelihood variable in a larger PyMC model.

        .. code-block:: python

            import pymc as pm

            dist = Prior("Normal", sigma=Prior("HalfNormal"))

            with pm.Model():
                # Create the likelihood variable
                mu = pm.Normal("mu", mu=0, sigma=1)
                dist.create_likelihood_variable("y", mu=mu, observed=observed)

        """
        _check_observed(observed, xdist)

        if "mu" not in _get_pymc_parameters(self.pymc_distribution):
            raise UnsupportedDistributionError(
                f"Likelihood distribution {self.distribution!r} is not supported."
            )

        if "mu" in self.parameters:
            raise MuAlreadyExistsError(self)

        distribution = copy.copy(self)
        distribution.parameters = {**self.parameters, "mu": mu, "observed": observed}
        return distribution.create_variable(name, xdist=xdist)


class VariableNotFound(Exception):
    """Variable is not found."""


def _remove_random_variable(var: pt.TensorVariable) -> None:
    # This is brittle, as it doesn't rely on any official model API.
    # Fix this by allowing `Prior.create_dist` instead
    model = pm.modelcontext(None)
    model.rvs_to_initial_values.pop(var)
    model.rvs_to_transforms.pop(var)
    model.rvs_to_values.pop(var)
    model.free_RVs.remove(var)
    model.named_vars.pop(var.name)


@dataclass
class Censored:
    """Create censored random variable.

    Examples
    --------
    Create a censored Normal distribution:

    .. code-block:: python

        from pymc_extras.prior import Prior, Censored

        normal = Prior("Normal")
        censored_normal = Censored(normal, lower=0)

    Create hierarchical censored Normal distribution:

    .. code-block:: python

        from pymc_extras.prior import Prior, Censored

        normal = Prior(
            "Normal",
            mu=Prior("Normal"),
            sigma=Prior("HalfNormal"),
            dims="channel",
        )
        censored_normal = Censored(normal, lower=0)

        coords = {"channel": range(3)}
        samples = censored_normal.sample_prior(coords=coords)

    """

    distribution: Prior
    lower: float | pt.TensorVariable = -np.inf
    upper: float | pt.TensorVariable = np.inf

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: Any) -> Any:
        """Return the pydantic core schema so ``Censored`` works as a field type.

        Same approach as ``Prior``: values are validated as instances of
        ``Censored``, without ``pymc_extras`` depending on pydantic. The
        import happens only when a user actually builds a pydantic schema.
        """
        from pydantic_core import core_schema

        return core_schema.is_instance_schema(cls)

    def __post_init__(self) -> None:
        """Check validity at initialization."""
        if not isinstance(self.distribution, Prior):
            raise TypeError(
                f"Expected a Prior instance for 'distribution', got {type(self.distribution)}"
            )

        for name in ("lower", "upper"):
            value = getattr(self, name)
            if isinstance(value, TensorVariable):
                continue

            if isinstance(value, Number):
                setattr(self, name, float(value))
                continue

            # 0-d arrays and DataArrays are scalar bounds, as on main where
            # pydantic accepted e.g. ``lower=da.min()``.
            if getattr(value, "ndim", None) == 0:
                setattr(self, name, float(value))
                continue

            raise TypeError(f"Expected a float or TensorVariable for {name!r}, got {type(value)}")

        if not self.distribution.centered:
            raise ValueError(
                "Censored distribution must be centered so that .dist() API can be used on distribution."
            )

        if self.distribution.transform is not None:
            raise ValueError(
                "Censored distribution can't have a transform so that .dist() API can be used on distribution."
            )

    @property
    def dims(self) -> tuple[str, ...] | None:
        """The dims from the distribution to censor."""
        return self.distribution.dims

    @dims.setter
    def dims(self, dims) -> None:
        self.distribution.dims = dims

    def create_variable(self, name: str, xdist: bool = False) -> TensorVariable | XTensorVariable:
        """Create censored random variable."""
        dist = self.distribution.create_variable(name, xdist=xdist)
        _remove_random_variable(var=dist)
        if xdist:
            from pymc.dims import Censored

            censored_constructor = Censored
        else:
            censored_constructor = pm.Censored
        return censored_constructor(name, dist, lower=self.lower, upper=self.upper, dims=self.dims)

    def to_dict(self) -> dict[str, Any]:
        """Convert the censored distribution to a dictionary."""

        def handle_value(value):
            if isinstance(value, pt.TensorVariable):
                return value.eval().tolist()

            return value

        return {
            "class": "Censored",
            "data": {
                "dist": self.distribution.to_dict(),
                "lower": handle_value(self.lower),
                "upper": handle_value(self.upper),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Censored:
        """Create a censored distribution from a dictionary."""
        data = data["data"]
        return cls(  # type: ignore
            distribution=deserialize(data["dist"]),
            lower=data["lower"],
            upper=data["upper"],
        )

    def sample_prior(
        self,
        coords=None,
        name: str = "variable",
        xdist: bool = False,
        **sample_prior_predictive_kwargs,
    ) -> Dataset:
        """Sample the prior distribution for the variable.

        Parameters
        ----------
        coords : dict[str, list[str]], optional
            The coordinates for the variable, by default None.
            Only required if the dims are specified.
        name : str, optional
            The name of the variable, by default "var".
        sample_prior_predictive_kwargs : dict
            Additional arguments to pass to `pm.sample_prior_predictive`.

        Returns
        -------
        Dataset
            The dataset of the prior samples.

        Example
        -------
        Sample from a censored Gamma distribution.

        .. code-block:: python

            gamma = Prior("Gamma", mu=1, sigma=1, dims="channel")
            dist = Censored(gamma, lower=0.5)

            coords = {"channel": ["C1", "C2", "C3"]}
            prior = dist.sample_prior(coords=coords)

        """
        return sample_prior(
            factory=self,
            coords=coords,
            name=name,
            xdist=xdist,
            **sample_prior_predictive_kwargs,
        )

    def to_graph(self):
        """Generate a graph of the variables.

        Examples
        --------
        Create graph for a censored Normal distribution

        .. code-block:: python

            from pymc_extras.prior import Prior, Censored

            normal = Prior("Normal")
            censored_normal = Censored(normal, lower=0)

            censored_normal.to_graph()

        """
        coords = {name: ["DUMMY"] for name in self.dims or ()}
        with pm.Model(coords=coords) as model:
            self.create_variable("var")

        return pm.model_to_graphviz(model)

    def create_likelihood_variable(
        self,
        name: str,
        mu: pt.TensorLike,
        observed: pt.TensorLike,
        xdist: bool = False,
    ) -> TensorVariable | XTensorVariable:
        """Create observed censored variable.

        Will require that the distribution has a `mu` parameter
        and that it has not been set in the parameters.

        Parameters
        ----------
        name : str
            The name of the variable.
        mu : pt.TensorLike
            The mu parameter for the likelihood.
        observed : pt.TensorLike
            The observed data.
        xdist: bool, default False
            Whether to create a variable from pymc.dims or regular pymc distributions

        Returns
        -------
        TensorVariable or XTensorVariable
            The PyMC variable.

        Examples
        --------
        Create a censored likelihood variable in a larger PyMC model.

        .. code-block:: python

            import pymc as pm
            from pymc_extras.prior import Prior, Censored

            normal = Prior("Normal", sigma=Prior("HalfNormal"))
            dist = Censored(normal, lower=0)

            observed = 1

            with pm.Model():
                # Create the likelihood variable
                mu = pm.HalfNormal("mu", sigma=1)
                dist.create_likelihood_variable("y", mu=mu, observed=observed)

        """
        _check_observed(observed, xdist)

        if "mu" not in _get_pymc_parameters(self.distribution.pymc_distribution):
            raise UnsupportedDistributionError(
                f"Likelihood distribution {self.distribution.distribution!r} is not supported."
            )

        if "mu" in self.distribution.parameters:
            raise MuAlreadyExistsError(self.distribution)

        distribution = copy.copy(self.distribution)
        distribution.parameters = {**self.distribution.parameters, "mu": mu}
        dist = distribution.create_variable(name, xdist=xdist)
        _remove_random_variable(var=dist)

        if xdist:
            from pymc.dims import Censored

            censored_constructor = Censored
        else:
            censored_constructor = pm.Censored
        return censored_constructor(
            name,
            dist,
            lower=self.lower,
            upper=self.upper,
            dims=self.dims,
            observed=observed,
        )


class Scaled:
    """Scaled distribution for numerical stability.

    This is the same as multiplying the variable by a constant factor.

    Parameters
    ----------
    dist : Prior
        The prior distribution to scale.
    factor : pt.TensorLike
        The scaling factor. This will have to be broadcastable to the
        dimensions of the distribution.

    Examples
    --------
    Create a scaled normal distribution.

    .. code-block:: python

        from pymc_extras.prior import Prior, Scaled

        normal = Prior("Normal", mu=0, sigma=1)
        # Same as Normal(mu=0, sigma=10)
        scaled_normal = Scaled(normal, factor=10)

    """

    def __init__(self, dist: Prior, factor: XTensorLike) -> None:
        self.dist = dist
        self.factor = factor

    @property
    def dims(self) -> Dims | None:
        """The dimensions of the scaled distribution."""
        return self.dist.dims

    def create_variable(self, name: str, xdist: bool = False) -> TensorVariable | XTensorVariable:
        """Create a scaled variable.

        Parameters
        ----------
        name : str
            The name of the variable.

        Returns
        -------
        pt.TensorVariable
            The scaled variable.
        """
        var = self.dist.create_variable(f"{name}_unscaled", xdist=xdist)
        if xdist:
            from pymc.dims import Deterministic

            det_class = Deterministic
        else:
            det_class = pm.Deterministic

        return det_class(name, var * self.factor, dims=self.dims)

    def to_dict(self) -> dict[str, Any]:
        """Convert the scaled distribution to a dictionary.

        The ``factor`` is encoded the same way as ``Prior`` parameters: a
        scalar is stored as-is, a numpy array as a list, and an ``xarray.DataArray`` as a
        ``{"class": "DataArray", ...}`` mapping. A pytensor variable is
        evaluated first. Non-tensor factors (arbitrary Python objects) are left
        untouched, so a factor that is not JSON-serializable will fail at the
        serialization layer, not here.

        Returns
        -------
        dict[str, Any]
            The dictionary format of the scaled distribution.
        """
        return {
            "class": "Scaled",
            "data": {
                "dist": self.dist.to_dict(),
                "factor": _serialize_value(self.factor),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scaled:
        """Create a Scaled distribution from a dictionary."""
        data = data["data"]

        factor = data["factor"]
        if isinstance(factor, dict):
            factor = deserialize(factor)
        elif isinstance(factor, list):
            factor = np.array(factor)

        return cls(dist=deserialize(data["dist"]), factor=factor)


def _is_prior_type(data: dict) -> bool:
    return "dist" in data


def _is_censored_type(data: dict) -> bool:
    return data.keys() == {"class", "data"} and data["class"] == "Censored"


def _is_scaled_type(data: dict) -> bool:
    return data.keys() == {"class", "data"} and data["class"] == "Scaled"


def _is_data_array_type(data: dict) -> bool:
    return data.keys() == {"class", "data", "dims"} and data["class"] == "DataArray"


register_deserialization(is_type=_is_prior_type, deserialize=Prior.from_dict)
register_deserialization(is_type=_is_censored_type, deserialize=Censored.from_dict)
register_deserialization(is_type=_is_scaled_type, deserialize=Scaled.from_dict)
register_deserialization(is_type=_is_data_array_type, deserialize=DataArray.from_dict)


def __getattr__(name: str):
    """Get Prior class through the module.

    Examples
    --------
    Create a normal distribution.

    .. code-block:: python

        from pymc_extras.prior import Normal

        dist = Normal(mu=1, sigma=2)

    Create a hierarchical normal distribution.

    .. code-block:: python

        import pymc_extras.prior as pr

        dist = pr.Normal(mu=pr.Normal(), sigma=pr.HalfNormal(), dims="channel")
        samples = dist.sample_prior(coords={"channel": ["C1", "C2", "C3"]})

    """
    # Ignore Python internal attributes needed for introspection
    if name.startswith("__"):
        raise AttributeError(name)

    # Resolve through either registry so a name registered only as a
    # pymc.dims class works here the way it does in Prior()
    _resolve_any_distribution(name)
    return partial(Prior, distribution=name)
