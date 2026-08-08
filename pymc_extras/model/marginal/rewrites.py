from pymc.model.fgraph import ModelValuedVar, model_free_rv
from pymc.pytensorf import collect_default_updates
from pytensor.compile import SharedVariable
from pytensor.compile.mode import optdb
from pytensor.graph import Apply, Op, node_rewriter
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.db import EquilibriumDB, SequenceDB
from pytensor.graph.traversal import ancestors, graph_inputs, walk
from pytensor.xtensor.basic import tensor_from_xtensor, xtensor_from_tensor

from pymc_extras.model.marginal.dims import lower_marginal_subgraph
from pymc_extras.model.marginal.distributions.core import MarginalRV, inline_ofg_outputs


class MarginalMarker(Op):
    """Delimit the subgraph connecting a variable to its dependents for marginalization."""

    def __init__(self, n_dependent_rvs):
        self.n_dependent_rvs = n_dependent_rvs
        super().__init__()

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)

    def make_node(self, *inputs):
        outputs = [inp.type() for inp in inputs[: self.n_subgraph_outputs]]
        return Apply(self, list(inputs), outputs)

    @property
    def n_subgraph_outputs(self):
        return 1 + self.n_dependent_rvs

    def split_node_inputs(self, node):
        """Split node.inputs into (subgraph_outputs, boundary)."""
        n = self.n_subgraph_outputs
        return list(node.inputs[:n]), list(node.inputs[n:])

    def perform(self, node, inputs, outputs):
        raise NotImplementedError("MarginalSubgraph should be resolved by rewrites")


DEFAULT_MINIMIZER_KWARGS = {"method": "L-BFGS-B", "optimizer_kwargs": {"tol": 1e-8}}


class MarginalStrategyMarker(MarginalMarker):
    """Specify which marginalization to perform on a tensor subgraph."""

    def __init__(
        self, n_dependent_rvs, marginalized_name, marginalized_dims, marginalized_xtensor_dims=None
    ):
        self.marginalized_name = marginalized_name
        self.marginalized_dims = marginalized_dims
        self.marginalized_xtensor_dims = marginalized_xtensor_dims
        super().__init__(n_dependent_rvs)


class MarginalSubgraph(MarginalStrategyMarker):
    """Let a rewrite choose the strategy by matching the distributions in the subgraph."""


class LaplaceMarginalSubgraph(MarginalStrategyMarker):
    """Request a Laplace approximation with the supplied precision and minimizer options."""

    def __init__(
        self,
        *args,
        minimizer_kwargs: dict = DEFAULT_MINIMIZER_KWARGS,
        **kwargs,
    ):
        self.minimizer_kwargs = minimizer_kwargs
        super().__init__(*args, **kwargs)


class MarginalMarkerWrapper(MarginalMarker):
    """Specify what must happen before rewrites can see the wrapped marker."""

    def __init__(self, wrapped_marker: MarginalMarker):
        self.wrapped_marker = wrapped_marker
        super().__init__(wrapped_marker.n_dependent_rvs)


class OuterMarginalSubgraph(MarginalMarkerWrapper):
    """Wait for all marginalizations inside this subgraph to resolve."""


class XTensorMarginalSubgraph(MarginalMarkerWrapper):
    """Lower xtensor variables to ordinary tensors before matching a strategy."""


@node_rewriter(tracks=[XTensorMarginalSubgraph])
def local_lower_marginal_subgraph(fgraph, node):
    """Lower the marker's subgraph before making it available to a strategy."""
    return lower_marginal_subgraph(node)


def build_marginal_rv(node, rv_type, *, ofg_inputs=None, **kwargs):
    """Resolve a marker, carrying its metadata and RNG updates into the MarginalRV."""
    op = node.op
    outputs, inputs = op.split_node_inputs(node)
    rng_updates = collect_default_updates(outputs, inputs=inputs, must_be_shared=False)
    typed_op = rv_type(
        inputs=inputs if ofg_inputs is None else ofg_inputs,
        outputs=[*outputs, *rng_updates.values()],
        marginalized_name=op.marginalized_name,
        marginalized_dims=op.marginalized_dims,
        n_dependent_rvs=op.n_dependent_rvs,
        marginalized_xtensor_dims=op.marginalized_xtensor_dims,
        **kwargs,
    )
    return typed_op(*inputs, return_list=True)[: len(node.outputs)]


@node_rewriter(tracks=[MarginalRV])
def local_unmarginalize(fgraph, node):
    all_outputs = inline_ofg_outputs(node.op, node.inputs)
    n_dep = node.op.n_dependent_rvs
    unmarginalized_rv = all_outputs[0]
    dependent_rvs = list(all_outputs[1 : 1 + n_dep])
    rngs = list(all_outputs[1 + n_dep :])

    # For a dims model the inner graph was lowered to tensors, so the recovered variable comes
    # out as one. Cast it back, or the model would silently get its variable back without dims.
    xtensor_dims = node.op.marginalized_xtensor_dims
    model_var = (
        unmarginalized_rv
        if xtensor_dims is None
        else xtensor_from_tensor(unmarginalized_rv, dims=xtensor_dims)
    )

    # Variable names are not preserved reliably through cloning/rewrites;
    # restore the model variable name from the op metadata.
    model_var.name = node.op.marginalized_name
    value = model_var.clone()
    transform = None
    unmarginalized_free_rv = model_free_rv(
        model_var, value, transform, node.op.marginalized_name, *node.op.marginalized_dims
    )

    # Restore the model-variable output that was dropped when the variable was
    # marginalized, so the recovered RV survives even with no dependent clients.
    # import_missing imports the new value variable as an input.
    fgraph.add_output(unmarginalized_free_rv, reason="unmarginalize", import_missing=True)

    # The dependents must be rewired onto the recovered *valued* variable, or they would keep
    # drawing their own copy of it. For a dims model they are lowered tensors, so they take its
    # tensor view -- replacing them with the xtensor model variable would match nothing.
    recovered = (
        unmarginalized_free_rv
        if xtensor_dims is None
        else tensor_from_xtensor(unmarginalized_free_rv)
    )

    # Pin existing model variables to avoid cloning shared upstream RVs.
    pinned = {
        a: a
        for a in ancestors(dependent_rvs)
        if a.owner is not None and isinstance(a.owner.op, ModelValuedVar)
    }
    dependent_rvs = graph_replace(dependent_rvs, {**pinned, unmarginalized_rv: recovered})

    # The marginalized output has no clients (it was dropped when the variable was
    # marginalized), but the replacement still has to match the node's output type.
    return [recovered, *dependent_rvs, *rngs]


marginal_ir_rewrites_db = EquilibriumDB()
marginal_ir_rewrites_db.name = "marginal_ir_rewrites_db"
marginal_ir_rewrites_db.register("lower_marginal_subgraph", local_lower_marginal_subgraph, "basic")
# The strategy-specific rewrites (finite discrete, Laplace, Normal-Normal)
# live next to their MarginalRV subclasses in ``distributions/`` and register
# themselves here on import.

# Canonicalize (flattening Add/Mul, folding constants, ...) before resolving the
# markers, mirroring pymc.logprob's pre-canonicalize -> IR sequence. The structure
# detectors (e.g. affine_coefficients) can then assume canonical graphs instead of
# re-implementing canonicalization. Note this runs over the whole model fgraph, not
# just the marker subgraphs, so the model marginalize() returns is canonicalized
# too; equivalent_models(..., canonicalize=True) compares against such a model.
marginalize_rewrites_db = SequenceDB()
marginalize_rewrites_db.name = "marginalize_rewrites_db"
marginalize_rewrites_db.register(
    "pre-canonicalize",
    optdb.query("+canonicalize", "-local_eager_useless_unbatched_blockwise"),
    "basic",
    position=1,
)
marginalize_rewrites_db.register(
    "marginal_ir_rewrites",
    marginal_ir_rewrites_db,
    "basic",
    position=2,
)


@node_rewriter(tracks=[MarginalSubgraph, LaplaceMarginalSubgraph])
def remarginalize_absorbed_dependent(fgraph, node):
    """Re-nest a marginalization whose target was absorbed by an earlier marginalize() call.

    Marginalization is resolved inside-out: dependents are marginalized before
    the variables they depend on. Within a single marginalize() call this
    ordering holds by construction, but a later call can target a variable
    that an earlier call already absorbed as a dependent into a resolved
    MarginalRV — committing the two marginalizations in the wrong order.

    This rewrite restores the inside-out order. It inlines the earlier
    MarginalRV and rebuilds both marginalizations as nested markers: an inner
    marker for this node's target and an outer marker re-marginalizing the
    earlier variable. Each marker preserves the type and settings of the
    marginalization it stands for (e.g. Laplace Q and minimizer options), so
    successive marginalize() calls with different settings compose.
    """
    subgraph_outputs, boundary = node.op.split_node_inputs(node)
    marginalized_rv = subgraph_outputs[0]
    outer_dep_outputs = subgraph_outputs[1:]

    if not (marginalized_rv.owner and isinstance(marginalized_rv.owner.op, MarginalRV)):
        return None

    marg_rv_node = marginalized_rv.owner
    marg_rv_op = marg_rv_node.op

    # Inline the MarginalRV to get raw variables
    inlined = inline_ofg_outputs(marg_rv_op, marg_rv_node.inputs)
    inlined_marginalized = inlined[0]

    # Map the node's subgraph outputs to the inlined raw variables. The target
    # is an output of the earlier MarginalRV; each dependent either is one too,
    # or lives outside it and is rebuilt over the inlined variables.
    out_to_inlined = dict(zip(marg_rv_node.outputs, inlined))
    target_inlined = out_to_inlined[marginalized_rv]
    deps_inlined = [
        out_to_inlined[d]
        if d in out_to_inlined
        else graph_replace([d], replace=out_to_inlined, strict=False)[0]
        for d in outer_dep_outputs
    ]

    def _shared_boundary(outputs, base_boundary):
        return base_boundary + [
            inp
            for inp in graph_inputs(outputs, blockers=base_boundary)
            if isinstance(inp, SharedVariable) and inp not in base_boundary
        ]

    # The current node's settings carry over to the inner marker. For Laplace,
    # Q is the last boundary input and belongs to this node's target.
    inner_extra_boundary = []
    if isinstance(node.op, LaplaceMarginalSubgraph):
        inner_extra_boundary.append(boundary.pop())

    # Inner marker: marginalize the target variable (e.g. sub_idx), deps are outer deps
    # Compute boundary from scratch — only shared vars actually used by this subgraph.
    # Block inlined_marginalized so idx's RNG doesn't leak into the inner boundary.
    inner_subgraph = [target_inlined, *deps_inlined]
    inner_boundary = _shared_boundary(inner_subgraph, [inlined_marginalized])
    inner_boundary += inner_extra_boundary
    inner_outs = node.op(*inner_subgraph, *inner_boundary, return_list=True)

    # The earlier marginalization's settings carry over to the outer marker,
    # which waits until the inner marker resolves. For Laplace, Q was
    # kept as the (dummy) last input of the MarginalRV node.
    # Local import: laplace.py imports this module to register its rewrite.
    from pymc_extras.model.marginal.distributions.laplace import MarginalLaplaceRV

    if isinstance(marg_rv_op, MarginalLaplaceRV):
        outer_cls = LaplaceMarginalSubgraph
        outer_op_kwargs = {
            "minimizer_kwargs": marg_rv_op.minimizer_kwargs,
        }
        outer_q = marg_rv_node.inputs[-1]
    else:
        outer_cls = MarginalSubgraph
        outer_op_kwargs = {}
        outer_q = None

    # Outer marker: marginalize the previously-marginalized variable (e.g. idx).
    # Use original boundary (not inner_boundary) so inlined_marginalized stays internal
    outer_subgraph = [inlined_marginalized, *inner_outs[1:]]
    outer_boundary = _shared_boundary(outer_subgraph, list(boundary))
    if outer_q is not None:
        if outer_q in outer_boundary:
            outer_boundary.remove(outer_q)
        outer_boundary.append(outer_q)
    outer_ms = outer_cls(
        n_dependent_rvs=len(deps_inlined),
        marginalized_name=marg_rv_op.marginalized_name,
        marginalized_dims=marg_rv_op.marginalized_dims,
        marginalized_xtensor_dims=marg_rv_op.marginalized_xtensor_dims,
        **outer_op_kwargs,
    )
    outer_outs = OuterMarginalSubgraph(outer_ms)(*outer_subgraph, *outer_boundary, return_list=True)

    # The node's dependent draws map to the outer marker's dependent outputs.
    # The target draw output is client-less (the marginalized draw is dropped
    # from the fgraph outputs at marker-creation time); inner_outs[0] stands in
    # as a type-correct replacement without being added to the graph.
    return [inner_outs[0], *outer_outs[1 : len(node.outputs)]]


marginal_ir_rewrites_db.register(
    "remarginalize_absorbed_dependent", remarginalize_absorbed_dependent, "basic"
)


@node_rewriter(tracks=[OuterMarginalSubgraph])
def unwrap_outer_marginal_subgraph(fgraph, node):
    """Expose the outer marker once all markers inside its boundary have resolved."""
    boundary = set(node.inputs[node.op.n_subgraph_outputs :])

    def parents(node):
        return [v.owner for v in node.inputs if v.owner is not None and v not in boundary]

    # Equilibrium rewrites retry outer markers. Search breadth-first so a nearby
    # marker stops the walk before we traverse a long sibling branch on every retry.
    if any(isinstance(n.op, MarginalMarker) for n in walk(parents(node), parents, bfs=True)):
        return None

    return node.op.wrapped_marker(*node.inputs, return_list=True)


marginal_ir_rewrites_db.register(
    "unwrap_outer_marginal_subgraph",
    unwrap_outer_marginal_subgraph,
    "basic",
)
