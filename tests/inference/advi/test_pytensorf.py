import numpy as np
import pymc as pm
import pytensor.tensor as pt

from pytensor.graph import ancestors
from pytensor.graph.traversal import applys_between, graph_inputs
from pytensor.tensor.basic import Alloc
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.random.type import RandomGeneratorType

from pymc_extras.inference.advi.pytensorf import vectorize_random_graph


def rng_variables(graph):
    return {var for var in ancestors(graph) if isinstance(var.type, RandomGeneratorType)}


def batched_ops(graph):
    return sorted(
        str(node.op)
        for node in applys_between(graph_inputs(graph), graph)
        if isinstance(node.op, Blockwise | Alloc)
    )


def test_vectorize_random_graph_single_draw():
    x = pm.Normal.dist(0, 1, shape=(3,))
    y = pm.Normal.dist(x, 1)
    graph = [pt.linalg.cholesky(pt.diag(pt.exp(x))), y]

    chol_draws, y_draws = vectorize_random_graph(graph, batch_draws=1)

    assert chol_draws.type.shape == (1, 3, 3)
    assert y_draws.type.shape == (1, 3)
    # A single draw must not batch the graph, only add the leading axis
    assert batched_ops([chol_draws, y_draws]) == batched_ops(graph)

    # The new graph is independent of the original one
    new_rngs = rng_variables([chol_draws, y_draws])
    assert len(new_rngs) == 2
    assert not new_rngs & rng_variables(graph)

    chol_value, y_value = pm.draw([chol_draws, y_draws], random_seed=1)
    assert chol_value.shape == (1, 3, 3)
    assert y_value.shape == (1, 3)
    assert np.all(np.diagonal(chol_value[0]) > 0)
