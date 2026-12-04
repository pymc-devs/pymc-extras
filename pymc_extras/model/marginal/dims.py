"""Support for marginalizing ``pymc.dims`` models.

In a ``pymc.dims`` model, each ``XTensorVariable`` carries dimension names on its type.
We lower xtensor variables to ordinary tensors before matching a marginalization strategy.
This lets the existing strategies, dimension analysis and logps work unchanged.
We cast the resulting ``MarginalRV`` outputs back to preserve the original dimensions.
"""

from pymc.dims.distributions.core import MeasurableXTensorFromTensor, _to_tensor, _to_xtensor
from pymc.logprob.abstract import MeasurableOp, _logprob
from pymc.logprob.rewriting import logprob_rewrites_db
from pymc.logprob.utils import get_related_valued_nodes
from pytensor.compile import optdb
from pytensor.compile.builders import OpFromGraph
from pytensor.graph import FunctionGraph, node_rewriter
from pytensor.graph.rewriting.basic import in2out
from pytensor.xtensor.basic import tensor_from_xtensor, xtensor_from_tensor
from pytensor.xtensor.type import XTensorType

from pymc_extras.model.marginal.distributions.core import MarginalRV


def lower_marginal_subgraph(node):
    """Move xtensor casts outside the strategy marker, leaving it a tensor graph."""
    outputs, boundary = node.op.split_node_inputs(node)
    tensor_outputs = [
        tensor_from_xtensor(out) if isinstance(out.type, XTensorType) else out for out in outputs
    ]

    # Lowering rewires Apply inputs in place. Clone only the graph inside the marker
    # so those changes cannot invalidate the enclosing model's client lists.
    # A Laplace precision matrix can also occur earlier in the boundary.
    inputs = list(dict.fromkeys(boundary))
    fg = FunctionGraph(inputs, tensor_outputs)
    outer_inputs = {}
    reconnect = {}
    # Replacing xtensor inputs adds new roots to fg.inputs, so iterate over a snapshot.
    for original, inner in zip(inputs, fg.inputs.copy(), strict=True):
        if isinstance(original.type, XTensorType):
            outer = tensor_from_xtensor(original)
            placeholder = outer.type()
            fg.replace(
                inner,
                xtensor_from_tensor(placeholder, dims=original.type.dims),
                import_missing=True,
            )
            inner = placeholder
        else:
            outer = original
        outer_inputs[original] = outer
        reconnect[inner] = outer

    optdb.query("+lower_xtensor").rewrite(fg)
    fg.replace_all(reconnect.items(), import_missing=True)

    new_outputs = node.op.wrapped_marker(
        *fg.outputs, *(outer_inputs[i] for i in boundary), return_list=True
    )
    return [
        xtensor_from_tensor(out, dims=original.type.dims)
        if isinstance(original.type, XTensorType)
        else out
        for out, original in zip(new_outputs, node.outputs, strict=True)
    ]


class NamedMarginalOutputs(OpFromGraph, MeasurableOp):
    """One measurable node for the xtensor outputs of a marginal distribution."""


@_logprob.register(NamedMarginalOutputs)
def named_marginal_outputs_logp(op, values, *rvs, **kwargs):
    marginal = rvs[0].owner
    casts = [out.owner.op for out in op.inner_outputs]
    tensor_values = [_to_tensor(cast, value) for cast, value in zip(casts, values, strict=True)]
    logps = _logprob(marginal.op, tensor_values, *marginal.inputs, **kwargs)
    if not isinstance(logps, list | tuple):
        logps = (logps,)
    return [
        _to_xtensor(cast, value, logp)
        for cast, value, logp in zip(casts, values, logps, strict=True)
    ]


@node_rewriter([MarginalRV])
def group_named_marginal_outputs(fgraph, node):
    """Group xtensor outputs of a marginal distribution for joint logp dispatch.

    This is a temporary compatibility shim. Remove it once the minimum supported
    PyMC version can derive the joint logp of a multi-output MarginalRV through
    the separate xtensor casts of its outputs.
    """
    if get_related_valued_nodes(fgraph, node):
        return None

    rvs = node.outputs[1 : 1 + node.op.n_dependent_rvs]
    support_axes = node.op.supp_axes
    targets, outputs = [], []
    for i, rv in enumerate(rvs, start=1):
        valued_casts = [
            binding.inputs[0]
            for client, _ in fgraph.clients[rv]
            if isinstance(client.op, MeasurableXTensorFromTensor)
            for binding in get_related_valued_nodes(fgraph, client)
        ]
        if len(valued_casts) != 1:
            return None
        [target] = valued_casts
        dims = target.type.dims
        core_dims = None if support_axes is None else tuple(dims[axis] for axis in support_axes[i])
        targets.append(target)
        outputs.append(MeasurableXTensorFromTensor(dims=dims, core_dims=core_dims)(rv))

    grouped = NamedMarginalOutputs(rvs, outputs)(*rvs, return_list=True)
    return dict(zip(targets, grouped, strict=True))


logprob_rewrites_db.register(
    "group_named_marginal_outputs", in2out(group_named_marginal_outputs), "basic", position=4.1
)
