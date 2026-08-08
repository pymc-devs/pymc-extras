"""Support for marginalizing ``pymc.dims`` models.

In a ``pymc.dims`` model, each ``XTensorVariable`` carries dimension names on its type.
We lower xtensor variables to ordinary tensors before matching a marginalization strategy.
This lets the existing strategies, dimension analysis and logps work unchanged.
We cast the resulting ``MarginalRV`` outputs back to preserve the original dimensions.
"""

from pytensor.compile import optdb
from pytensor.graph import FunctionGraph
from pytensor.xtensor.basic import tensor_from_xtensor, xtensor_from_tensor
from pytensor.xtensor.type import XTensorType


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
