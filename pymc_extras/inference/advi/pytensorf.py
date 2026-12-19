from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from pymc import SymbolicRandomVariable
from pymc.distributions.shape_utils import change_dist_size
from pytensor import tensor as pt
from pytensor.compile.ops import ViewOp
from pytensor.graph import ancestors, vectorize_graph
from pytensor.graph.replace import _vectorize_node, _vectorize_not_needed, graph_replace
from pytensor.tensor import TensorConstant, TensorLike, TensorVariable
from pytensor.tensor.random.op import RandomVariable
from pytensor.tensor.random.type import RandomGeneratorType

# TODO: Backport to pytensor. ViewOp (and its subclasses DisconnectedGrad, ZeroGrad,
# GradClip, ...) are rank-polymorphic identities: they pass their input through unchanged
# at any shape and only carry gradient metadata. Without a vectorize dispatch they hit the
# generic fallback that wraps them in a (zero-batch) Blockwise, which (a) is pure overhead
# and (b) hides the inner ViewOp from `local_view_op`, so the path-derivative
# `disconnected_grad` never gets stripped from the forward graph. Re-applying the same op to
# the batched input is exact for any identity op, so `_vectorize_not_needed` is correct here.
if ViewOp not in _vectorize_node.registry:
    _vectorize_node.register(ViewOp, _vectorize_not_needed)


def _expand_single_draw(graph: Sequence[TensorVariable]) -> list[TensorVariable]:
    # A batch of one only needs the leading axis, so the operations are left unbatched. The RNGs
    # are replaced to keep the new graph independent of the original one, as vectorizing does.
    new_rngs = {
        var: pt.random.shared_rng(seed=None)
        for var in ancestors(graph)
        if var.owner is None and isinstance(var.type, RandomGeneratorType)
    }
    return [pt.expand_dims(var, 0) for var in graph_replace(graph, replace=new_rngs)]


def vectorize_random_graph(
    graph: Sequence[TensorVariable], batch_draws: TensorLike
) -> list[TensorVariable]:
    batch_draws = pt.as_tensor(batch_draws, dtype=int)
    if isinstance(batch_draws, TensorConstant) and batch_draws.ndim == 0 and batch_draws.data == 1:
        return _expand_single_draw(graph)

    # Find the root random nodes
    rvs = tuple(
        var
        for var in ancestors(graph)
        if (
            var.owner is not None
            and isinstance(var.owner.op, RandomVariable | SymbolicRandomVariable)
        )
    )
    rvs_set = set(rvs)
    root_rvs = tuple(rv for rv in rvs if not (set(rv.owner.inputs) & rvs_set))

    # Vectorize graph by vectorizing root RVs
    vectorized_replacements = {
        root_rv: change_dist_size(root_rv, new_size=batch_draws, expand=True)
        for root_rv in root_rvs
    }
    return cast(list[TensorVariable], vectorize_graph(graph, replace=vectorized_replacements))
