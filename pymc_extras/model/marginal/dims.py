"""Support for marginalizing ``pymc.dims`` models.

A ``pymc.dims`` model is built out of ``XTensorVariable``s, whose dims are names rather than
positions. Rather than teach every marginalization strategy to reason about named dims, the
marginal subgraph is lowered to plain tensors before it is recognized, so the existing
strategies, their dim-connection analysis and their logps all apply unchanged. The resulting
``MarginalRV`` outputs are then cast back, so the model's variables keep their dims.
"""

from pymc.dims.distributions.core import MeasurableXTensorFromTensor, _to_tensor, _to_xtensor
from pymc.logprob.abstract import MeasurableOp, _logprob
from pymc.logprob.rewriting import logprob_rewrites_db
from pymc.logprob.utils import get_related_valued_nodes
from pytensor.compile import optdb
from pytensor.compile.builders import OpFromGraph
from pytensor.graph import FunctionGraph, node_rewriter
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.basic import in2out
from pytensor.tensor import tensor
from pytensor.xtensor.basic import tensor_from_xtensor, xtensor_from_tensor
from pytensor.xtensor.type import XTensorType

from pymc_extras.model.marginal.distributions.core import MarginalRV


def lower_marginal_subgraph(inputs, outputs):
    """Rewrite an xtensor subgraph into the equivalent tensor one.

    Returns ``(inner_inputs, outer_inputs, outputs)``. ``inner_inputs`` are fresh placeholders
    that cut the subgraph at its boundary, so the lowering stops there instead of descending
    into the rest of the model; they are what the MarginalRV's inner graph is written over.
    ``outer_inputs`` are the matching expressions in the model's own graph, which the resulting
    op is applied to. Variables that were already tensors are passed through untouched, so a
    subgraph that mixes dims and non-dims variables is fine.
    """
    inner_inputs = []
    outer_inputs = []
    replacements = {}
    for inp in inputs:
        if isinstance(inp.type, XTensorType):
            placeholder = tensor(dtype=inp.type.dtype, shape=inp.type.shape)
            replacements[inp] = xtensor_from_tensor(placeholder, dims=inp.type.dims)
            inner_inputs.append(placeholder)
            outer_inputs.append(tensor_from_xtensor(inp))
        else:
            inner_inputs.append(inp)
            outer_inputs.append(inp)

    # Casting the outputs to tensors leaves round-trips that the lowering rewrites cancel,
    # so what comes out is a graph of plain tensor Ops.
    cast_outputs = [
        tensor_from_xtensor(out) if isinstance(out.type, XTensorType) else out for out in outputs
    ]
    if replacements:
        cast_outputs = graph_replace(cast_outputs, replacements, strict=False)

    # Let the FunctionGraph collect its own inputs: the subgraph also reaches shared variables
    # (the RNGs the RVs draw from) that aren't part of the boundary we were handed.
    fgraph = FunctionGraph(outputs=cast_outputs, clone=False)
    optdb.query("+lower_xtensor").rewrite(fgraph)
    return inner_inputs, outer_inputs, list(fgraph.outputs)


def output_dims_of(node):
    """The dims of each output of a MarginalSubgraph node, or None for a plain tensor model.

    The marker's outputs are ``[marginalized_rv, *dependents]`` and carry the types of the model
    variables they stand for, so their dims are readable straight off them. An individual entry
    is None when that variable is a plain tensor, which happens in a model that mixes dims and
    non-dims variables.

    This is not the same as ``marginalized_dims``, which is the pymc model's dims metadata and
    exists for plain tensor models too. These are the dims the variables actually carry.
    """
    if not any(isinstance(out.type, XTensorType) for out in node.outputs):
        return None
    return tuple(
        out.type.dims if isinstance(out.type, XTensorType) else None for out in node.outputs
    )


class NamedMarginalOutputs(OpFromGraph, MeasurableOp):
    """One measurable node for the named outputs of a marginal distribution."""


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
    """Group named marginal outputs for joint logp dispatch.

    This is a temporary compatibility shim. Remove it once the minimum supported
    PyMC version can derive the joint logp of a multi-output MarginalRV through
    the separate named tensor casts of its outputs.
    """
    if node.op.output_dims is None or get_related_valued_nodes(fgraph, node):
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
