Extending marginalization
=========================

:func:`~pymc_extras.marginal.marginalize` is implemented with a small set of
composable pieces, so new conjugate pairs and approximations can be added
without changing the graph machinery.

The implementation lives in ``pymc_extras/model/marginal/``.
The public operations in ``marginalize.py`` and ``conditional.py`` work on the model's :class:`~pytensor.graph.fg.FunctionGraph`,
obtained via :func:`pymc.model.fgraph.fgraph_from_model`.
Their graph-level counterparts (``marginalize_fgraph``, ``unmarginalize_fgraph`` and ``conditional_fgraph``)
can be composed without converting back to a model between operations.

``rewrites.py`` defines the markers and the rewrite database.
``dims.py`` handles xtensor variables.
Each module under ``distributions/`` implements a strategy, including its ``MarginalRV`` subclass,
the rewrite that recognizes it, its logp and optionally its conditional.

How marginalization works
-------------------------

Mark the subgraphs
~~~~~~~~~~~~~~~~~~

``marginalize`` first identifies **what to marginalize**.
It chooses **how to marginalize it** when the rewrites run.

Consider a model ``x → z → y`` with two discrete variables ``x`` and ``z``.
To marginalize both, we work backwards from the dependents.
We first mark the subgraph for ``z`` and its dependent ``y``, with ``x`` on the boundary.
We then mark the subgraph for ``x``, which now contains the marker for ``z``.
The inner marginalization will give us the distribution of ``y`` given ``x`` that we need for marginalizing ``x``.

Each ``MarginalMarker`` delimits the target's Markov blanket.
Its inputs are ``[target, *dependents, *boundary]``.
The boundary includes the target's parents and the dependents' other parents.
The marker produces one output for the target and one for each dependent, preserving their types.
The subgraph itself stays in the model graph, so rewrites can inspect it transparently.

Resolve the markers from the inside out
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``MarginalStrategyMarker`` describes **which marginalization to perform**.
``MarginalSubgraph`` lets the distribution-specific rewrites choose a strategy.
``LaplaceMarginalSubgraph`` requests a Laplace approximation.

A ``MarginalMarkerWrapper`` describes **what must happen first**.
For example, if ``x``, ``z`` and ``y`` are xtensor variables, the marker for ``x`` combines
two prerequisites with the default strategy selection.

.. code-block:: python

   OuterMarginalSubgraph(XTensorMarginalSubgraph(MarginalSubgraph(...)))

Only the outermost marker in this expression is an Op in the graph.
Each wrapper stores the next marker in ``wrapped_marker``.
After canonicalization, the rewrites in ``marginal_ir_rewrites_db`` process the request in the
order encoded by the markers.

1. ``OuterMarginalSubgraph`` waits until the marker for ``z`` has become a ``MarginalRV``.
   It then exposes ``XTensorMarginalSubgraph`` on the same inputs.
2. ``XTensorMarginalSubgraph`` clones the subgraph up to its boundary and lowers
   xtensor variables to ordinary tensors.
   It applies ``MarginalSubgraph`` to those tensors and casts the outputs back to
   xtensor variables with their original dimensions.
3. A strategy recognizes the distribution of ``x`` and calls ``build_marginal_rv``.
   This collects the RNG updates and builds a typed ``MarginalRV`` with the model metadata needed for recovery.

A plain tensor subgraph with no nested marginalizations starts at step 3.
If any marker remains after rewriting, ``marginalize`` raises ``NotImplementedError``.

What a resolved marginal represents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``MarginalRV`` (in ``distributions/core.py``) is an :class:`~pytensor.compile.builders.OpFromGraph`
as well as a PyMC ``MeasurableOp``.
Its inner graph is the original *generative* subgraph — it still draws the marginalized variable and
the dependents given it, so forward sampling (``pm.sample_prior_predictive``) works unchanged.
What makes it "marginal" is its logp implementation:

* Each ``MarginalRV`` subclass registers a ``_logprob`` dispatch that returns the **marginal** logp
  of the dependent values, with the marginalized variable integrated/summed out.
* Optionally, it also registers ``marginalized_conditional``, which builds ``p(marginalized | dependents)``.
  This is what powers :func:`~pymc_extras.marginal.conditional` and :func:`~pymc_extras.marginal.recover`.

Some strategies, such as Laplace, approximate the marginal logp and the conditional posterior.

:func:`~pymc_extras.marginal.unmarginalize` is fully generic: it just inlines the ``OpFromGraph``
and restores the marginalized variable as a free RV, so new marginalizations get it for free.

Adding a new marginalization
----------------------------

The example below adds Gamma-Poisson marginalization for the simplest possible case — a *scalar*
Gamma that is *directly* the rate of a single Poisson:

.. math::

   z \sim \text{Gamma}(\alpha, \beta), \quad y \sim \text{Poisson}(z)

The marginal of :math:`y` is :math:`\text{NegativeBinomial}(\alpha, \beta / (\beta + 1))` and the
conditional is the conjugate posterior :math:`z \mid y \sim \text{Gamma}(\alpha + y, \beta + 1)`.

1. **Subclass** ``MarginalRV``.
   The inner graph outputs are laid out as ``[marginalized_rv, *dependent_rvs, *rng_updates]``:

   .. code-block:: python

      from pymc_extras.model.marginal.distributions.core import MarginalRV


      class GammaPoissonMarginalRV(MarginalRV):
          """Marginalized Gamma-Poisson pair."""

2. **Write the rewrite** that recognizes the pattern.
   The marker's first inputs are the marginalized RV and its dependents.
   Here we require a scalar Gamma used directly as the Poisson rate.
   On a match, call ``build_marginal_rv`` to supply the boundary inputs, RNG updates and model metadata.
   If your rewrite cannot handle the subgraph, return ``None`` so other strategies can try.

   .. code-block:: python

      from pymc.distributions import Gamma, Poisson
      from pytensor.graph import node_rewriter

      from pymc_extras.model.marginal.rewrites import (
          MarginalSubgraph,
          build_marginal_rv,
          marginal_ir_rewrites_db,
      )


      @node_rewriter(tracks=[MarginalSubgraph])
      def gamma_poisson_marginal(fgraph, node):
          if node.op.n_dependent_rvs != 1:
              return None

          marginalized_rv, dependent_rv = node.inputs[:2]

          if not (
              isinstance(marginalized_rv.owner.op, Gamma)
              and isinstance(dependent_rv.owner.op, Poisson)
              and marginalized_rv.type.ndim == 0
          ):
              return None

          [poisson_mu] = dependent_rv.owner.op.dist_params(dependent_rv.owner)
          if poisson_mu is not marginalized_rv:
              return None

          return build_marginal_rv(node, GammaPoissonMarginalRV)


      marginal_ir_rewrites_db.register(
          "gamma_poisson_marginal", gamma_poisson_marginal, "basic"
      )

3. **Register the marginal logp.**
   Use ``inline_ofg_outputs`` to recover the inner generative graph expressed over the node's
   actual inputs, extract the parameters, and return the logp of the dependent values with the
   marginalized variable integrated out.
   Note that ``dist_params`` returns the *backend* parametrization — for Gamma that is
   ``(alpha, scale)``, not ``(alpha, beta)``:

   .. code-block:: python

      from pymc import NegativeBinomial
      from pymc.logprob.abstract import _logprob
      from pymc.logprob.basic import logp

      from pymc_extras.model.marginal.distributions.core import inline_ofg_outputs


      @_logprob.register(GammaPoissonMarginalRV)
      def gamma_poisson_marginal_logp(op, values, *inputs, **kwargs):
          [value] = values
          marginalized_rv, _ = inline_ofg_outputs(op, inputs)[:2]
          alpha, scale = marginalized_rv.owner.op.dist_params(marginalized_rv.owner)
          beta = 1 / scale
          return logp(NegativeBinomial.dist(n=alpha, p=beta / (beta + 1)), value)

4. **(Optional) Register the conditional** to support :func:`~pymc_extras.marginal.conditional` and
   :func:`~pymc_extras.marginal.recover`.
   It receives the node's ``inputs`` and the ``dep_rvs`` the dependents are conditioned on (model
   variables or observed data, already in the caller's graph space) and returns a random variable
   distributed as ``p(marginalized | dependents)``, expressed over them (see the docstring of
   ``marginalized_conditional`` in ``distributions/core.py`` for the full contract):

   .. code-block:: python

      from pymc_extras.model.marginal.distributions.core import marginalized_conditional


      @marginalized_conditional.register(GammaPoissonMarginalRV)
      def gamma_poisson_conditional(op, inputs, dep_rvs):
          marginalized = inline_ofg_outputs(op, inputs)[0]
          alpha, scale = marginalized.owner.op.dist_params(marginalized.owner)
          beta = 1 / scale

          [dep_rv] = dep_rvs
          return Gamma.dist(alpha + dep_rv, beta + 1)

   Without this registration everything else works; ``conditional``/``recover`` will raise for your variable.

That's the whole extension:

.. code-block:: python

   import pymc as pm
   from pymc_extras.marginal import conditional, marginalize

   with pm.Model() as m:
       z = pm.Gamma("z", 2.0, 3.0)
       y = pm.Poisson("y", mu=z, observed=4)

   marg_m = marginalize(m, [z])  # y is now NegativeBinomial under the hood
   cond_m = conditional(marg_m)  # z is back, as Gamma(2 + 4, 3 + 1)

For a real-world template handling broadcasting and parameter pattern matching (recognizing the
dependent's parameter as an affine function of the marginalized variable and extracting its
components) see ``NormalNormalMarginalRV`` (``distributions/normal.py``) and its rewrite.

Other things you get (or must check) for free
---------------------------------------------

* **Support points** for initialization are derived generically from the inner graph
  (``_support_point_marginal_rv`` in ``distributions/core.py``).
* **Successive calls** can target a dependent that an earlier call already absorbed.
  ``remarginalize_absorbed_dependent`` inlines the earlier ``MarginalRV`` and marks both subgraphs
  again, preserving each marginalization's settings.
  ``conditional`` and ``recover`` reuse the same machinery to rebuild a ``MarginalRV`` for nested variables.
* **User-provided settings**: there is currently no extension hook for passing options from the
  ``marginalize`` call to a rewrite.
  The Laplace settings (precision matrix ``Q``, minimizer options) are piped explicitly through
  ``marginalize`` into ``LaplaceMarginalSubgraph`` in ``rewrites.py``.
  A marginalization that needs settings has to extend that piping in the codebase — it cannot be
  composed purely from the outside.
* **Batched dependencies**: if your marginalization needs to reason about how batch dimensions of
  the marginalized variable map onto the dependents (as the finite discrete case does), use
  ``subgraph_batch_dim_connection`` from ``graph_analysis.py``.

Tests live in ``tests/model/marginal/`` and mirror the source layout: generic
``marginalize``/``conditional`` mechanics in ``test_marginalize.py`` /
``test_conditional.py``, and one file per strategy for the math (``test_enumerable.py``,
``test_laplace.py``, ``test_normal.py``).
``test_normal.py`` shows the expected coverage for a new marginalization: the marginal logp against
a reference, the unsupported-pattern error, and the conditional/``recover`` round-trip.
