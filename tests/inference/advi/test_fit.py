import numpy as np
import pymc as pm
import pytensor.tensor as pt
import pytest
import xarray as xr

from pytensor_ml.optim import (
    adam,
    apply_if_finite,
    chain,
    clip_by_global_norm,
    linear_onecycle_schedule,
    rmsprop,
    sgd,
)
from xarray import DataTree

from pymc_extras.inference.advi import Trainer, default_optimizer, fit_advi
from pymc_extras.inference.advi.autoguide import AutoDiagonalNormal, AutoGuideModel


@pytest.fixture(scope="session")
def rng():
    seed = sum(map(ord, "advi"))
    return np.random.default_rng(seed)


@pytest.fixture
def conjugate_model():
    # Normal-Normal conjugate model with a known posterior
    obs = np.array([1.0, 0.5, 1.5, 1.0])
    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 1)
        pm.Normal("y", theta, 1, observed=obs)
    post_var = 1 / (1 + obs.size)
    post_mean = post_var * obs.sum()
    return model, post_mean, post_var


def test_fit_advi_recovers_conjugate_posterior(conjugate_model):
    model, post_mean, post_var = conjugate_model

    idata = fit_advi(model=model, n_steps=5_000, draws=2_000, random_seed=1)

    theta = idata["posterior"].dataset["theta"].values.ravel()
    np.testing.assert_allclose(theta.mean(), post_mean, atol=0.1)
    np.testing.assert_allclose(theta.std(), np.sqrt(post_var), rtol=0.25)


def test_fit_advi_returns_fit_and_fit_stats_groups(conjugate_model):
    model, post_mean, _ = conjugate_model
    n_steps = 200

    idata = fit_advi(model=model, n_steps=n_steps, draws=100, random_seed=1)

    assert {"/posterior", "/fit", "/fit_stats"} <= set(idata.groups)

    fit = idata["fit"].dataset
    assert set(fit.data_vars) == {"mean_vector", "standard_deviation"}
    assert list(fit.coords["rows"].values) == ["theta"]
    # the default guide is mean-field, so the fit group carries the converged mean
    np.testing.assert_allclose(fit["mean_vector"].values, [post_mean], atol=0.1)

    # the trace ends higher than it starts, since the ELBO is what training maximizes
    elbo = idata["fit_stats"].dataset["elbo"].values
    assert elbo.shape == (n_steps,)
    assert elbo[-20:].mean() > elbo[:20].mean()


def test_sample_posterior_groups_describe_the_sampled_state(conjugate_model):
    model, *_ = conjugate_model
    trainer = Trainer(random_seed=0)
    early = trainer.fit(10, model=model, random_seed=1)
    trainer.fit(20, model=model, random_seed=2)

    latest = trainer.sample_posterior(10, model=model, random_seed=3)
    snapshot = trainer.sample_posterior(10, state=early, model=model, random_seed=3)

    # chunked fits accumulate one trace, and an older snapshot reports its own
    latest_elbo = latest["fit_stats"].dataset["elbo"].values
    snapshot_elbo = snapshot["fit_stats"].dataset["elbo"].values
    assert latest_elbo.shape == (30,)
    np.testing.assert_array_equal(latest_elbo[:10], snapshot_elbo)
    np.testing.assert_allclose(
        snapshot["fit"].dataset["mean_vector"].values, early.params["theta_loc"].ravel()
    )


def test_fit_advi_random_seed(conjugate_model):
    model, *_ = conjugate_model

    kwargs = dict(model=model, n_steps=200, draws=100)
    draws_a = fit_advi(random_seed=42, **kwargs)["posterior"].dataset["theta"].values
    draws_b = fit_advi(random_seed=42, **kwargs)["posterior"].dataset["theta"].values
    draws_c = fit_advi(random_seed=13, **kwargs)["posterior"].dataset["theta"].values

    np.testing.assert_array_equal(draws_a, draws_b)
    assert not np.array_equal(draws_a, draws_c)


def test_fit_with_schedule_optimizer(conjugate_model):
    # A learning-rate schedule must be usable through the compiled Trainer path
    model, post_mean, post_var = conjugate_model
    schedule = linear_onecycle_schedule(peak_value=0.1, total_steps=2_000)
    optimizer = chain(clip_by_global_norm(10.0), adam(learning_rate=schedule))
    trainer = Trainer(optimizer=optimizer)

    with model:
        trainer.fit(2_000, random_seed=1)
        idata = trainer.sample_posterior(1_000, random_seed=2)

    theta = idata["posterior"].dataset["theta"].values.ravel()
    np.testing.assert_allclose(theta.mean(), post_mean, atol=0.1)


@pytest.mark.filterwarnings("ignore:The RandomType SharedVariables")
@pytest.mark.filterwarnings("ignore:MLX does not support float64")
@pytest.mark.parametrize("backend", ["jax", "mlx"])
def test_fit_advi_random_seed_detaching_backend(conjugate_model, backend):
    """The JAX and MLX linkers copy the RNGs at compile time, so a seed means a fresh compile."""
    pytest.importorskip(backend)
    model, *_ = conjugate_model

    with model:
        trainer_a, trainer_b = Trainer(backend=backend), Trainer(backend=backend)
        fit_a = trainer_a.fit(50, random_seed=42)
        fit_b = trainer_b.fit(50, random_seed=42)
        fit_c = trainer_b.fit(50, random_seed=13)

        draws_a = trainer_a.sample_posterior(50, random_seed=7)["posterior"].dataset["theta"]
        draws_b = trainer_a.sample_posterior(50, random_seed=7)["posterior"].dataset["theta"]
        draws_c = trainer_a.sample_posterior(50, random_seed=8)["posterior"].dataset["theta"]

    # Training and posterior sampling are seeded separately, so each is checked on its own.
    np.testing.assert_array_equal(fit_a.loss_history, fit_b.loss_history)
    assert not np.array_equal(fit_b.loss_history[:50], fit_c.loss_history[50:])
    np.testing.assert_array_equal(draws_a.values, draws_b.values)
    assert not np.array_equal(draws_a.values, draws_c.values)


@pytest.mark.filterwarnings("ignore:The RandomType SharedVariables")
@pytest.mark.filterwarnings("ignore:MLX does not support float64")
@pytest.mark.parametrize(
    "backend",
    [
        "numba",
        "jax",
        "mlx",
    ],
)
def test_reseeding_a_continued_fit(conjugate_model, backend):
    """A seed on a later fit must change the stream without restarting the optimization."""
    pytest.importorskip(backend)
    model, *_ = conjugate_model

    with model:
        trainer = Trainer(backend=backend)
        first = trainer.fit(20, random_seed=1)
        second = trainer.fit(20, random_seed=1)
        third = trainer.fit(20, random_seed=2)

    assert (first.step, second.step, third.step) == (20, 40, 60)
    np.testing.assert_array_equal(second.loss_history[:20], first.loss_history)
    assert not np.array_equal(third.loss_history[40:], second.loss_history[20:40])
    # The optimizer's state continues too, even where a new seed meant a new compiled step.
    assert third.optimizer_state["adam/step_count"] == 60


@pytest.mark.filterwarnings("ignore:The RandomType SharedVariables")
@pytest.mark.filterwarnings("ignore:MLX does not support float64")
def test_lazy_fit_counts_a_partial_last_batch(conjugate_model):
    pytest.importorskip("mlx")
    model, *_ = conjugate_model

    with model:
        state = Trainer(backend="mlx").fit(100, random_seed=1)

    assert state.step == 100
    assert state.loss_history.shape == (100,)
    assert np.isfinite(state.loss_history).all()


@pytest.mark.filterwarnings("ignore:The RandomType SharedVariables")
@pytest.mark.filterwarnings("ignore:MLX does not support float64")
@pytest.mark.filterwarnings("ignore:The last 5 ELBO estimates")
def test_second_interrupt_still_counts_the_dispatched_steps(conjugate_model, monkeypatch):
    """Steps already dispatched have moved the parameters, so they count even unread."""
    pytest.importorskip("mlx")
    import pymc_extras.inference.advi.training as training

    def interrupted(losses, carried):
        raise KeyboardInterrupt

    monkeypatch.setattr(training, "_evaluate_lazy_steps", interrupted)
    model, *_ = conjugate_model

    with model:
        state = Trainer(backend="mlx").fit(100, random_seed=1)

    assert state.step == 64
    assert state.loss_history.shape == (64,)
    assert state.optimizer_state["adam/step_count"] == 64


def test_fit_continues(conjugate_model):
    model, *_ = conjugate_model

    trainer = Trainer(random_seed=0)
    with model:
        first = trainer.fit(100, random_seed=1)
        second = trainer.fit(100, random_seed=1)

    # fit continues rather than starting over: the step count and history accumulate,
    # and the parameters keep moving
    assert (first.step, second.step) == (100, 200)
    assert (len(first.loss_history), len(second.loss_history)) == (100, 200)
    np.testing.assert_array_equal(second.loss_history[:100], first.loss_history)
    assert not np.allclose(first.params["theta_loc"], second.params["theta_loc"])


@pytest.mark.parametrize(
    "optimizer",
    [default_optimizer(), sgd(0.01), rmsprop(0.01), adam(0.01)],
    ids=["default", "sgd", "rmsprop", "adam"],
)
def test_snapshot_restore_is_optimizer_agnostic(conjugate_model, optimizer):
    model, *_ = conjugate_model

    trainer = Trainer(optimizer=optimizer)
    with model:
        first = trainer.fit(50, random_seed=1)
        second = trainer.fit(50, random_seed=1)

    resumed = Trainer(optimizer=optimizer)
    with model:
        resumed_state = resumed.fit(50, state=first, random_seed=1)

    for name in first.params:
        np.testing.assert_allclose(resumed_state.params[name], second.params[name])
    for name in second.optimizer_state:
        np.testing.assert_allclose(
            resumed_state.optimizer_state[name], second.optimizer_state[name]
        )
    np.testing.assert_allclose(resumed_state.loss_history, second.loss_history)


def test_duplicate_optimizer_state_names_are_refused(conjugate_model):
    model, *_ = conjugate_model
    # both guards allocate skip counters under the default "skip_if" namespace, so keying the
    # snapshot by name would keep one and resume the other from whatever it happened to hold
    doubled = apply_if_finite(apply_if_finite(adam(0.01)))

    # the collision is detected while compiling, before any step is taken
    trainer = Trainer(optimizer=doubled)
    with model, pytest.raises(ValueError, match="share the name"):
        trainer.fit(1)


def test_default_optimizer_skips_non_finite_steps():
    """A guide draw past theta = 2 gives a nan gradient, which must not poison the fit."""
    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 1)
        pm.Potential("nan_past_two", pt.sqrt(2.0 - theta))

    trainer = Trainer(random_seed=0)
    with model:
        state = trainer.fit(300, random_seed=1)

    assert state.optimizer_state["skip_if/total_skips"] > 0
    assert all(np.isfinite(value).all() for value in state.params.values())


def test_a_fit_that_never_leaves_nan_warns():
    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 1)
        pm.Potential("nan_everywhere", pt.log(-1.0 - theta**2))

    with model, pytest.warns(RuntimeWarning, match="ELBO estimates were not finite"):
        Trainer(random_seed=0).fit(20, random_seed=1)


def test_posterior_draws_are_named_for_their_own_variable():
    # distinct shapes, so draws attached to the wrong name would be the wrong shape
    with pm.Model() as model:
        pm.Normal("scalar")
        pm.Normal("pair", shape=2)
        pm.HalfNormal("positive")
        pm.Normal("triple", shape=3)
        pm.Normal("y", 0, 1, observed=[1.0, 0.5])

    trainer = Trainer(random_seed=0)
    with model:
        trainer.fit(10, random_seed=1)
        idata = trainer.sample_posterior(draws=7, random_seed=2)

    posterior = idata["posterior"].dataset
    assert set(posterior.data_vars) == {"scalar", "pair", "positive", "triple"}
    assert posterior["scalar"].shape == (1, 7)
    assert posterior["pair"].shape == (1, 7, 2)
    assert posterior["positive"].shape == (1, 7)
    assert posterior["triple"].shape == (1, 7, 3)
    # the transform is applied to the variable that carries it, not to a sibling
    assert (posterior["positive"].values > 0).all()


def test_the_optimizer_is_fixed_at_construction(conjugate_model):
    model, *_ = conjugate_model
    supplied = sgd(0.01)

    default = Trainer(random_seed=0)
    chosen = Trainer(optimizer=supplied, random_seed=0)

    # both are resolved before any fit, so the properties describe the trainer from the start
    assert chosen.optimizer is supplied
    assert default.optimizer is not None
    default_before = default.optimizer

    with model:
        default.fit(10, random_seed=1)
        chosen.fit(10, random_seed=1)

    assert chosen.optimizer is supplied
    assert default.optimizer is default_before


def test_trainer_state_is_complete_and_honest(conjugate_model):
    model, *_ = conjugate_model
    trainer = Trainer(random_seed=0)

    assert trainer.state is None

    with model:
        state = trainer.fit(50, random_seed=1)

    # the returned state is the trainer's state, and both read the live shared variables
    for name, value in trainer.state.params.items():
        np.testing.assert_array_equal(value, state.params[name])
    assert set(state.params) == {"theta_loc", "theta_scale"}
    assert set(state.optimizer_state) == {
        "adam/step_count",
        "theta_loc/adam/first_moment",
        "theta_loc/adam/second_moment",
        "theta_scale/adam/first_moment",
        "theta_scale/adam/second_moment",
        "skip_if/consecutive_skips",
        "skip_if/total_skips",
    }
    assert state.optimizer_state["adam/step_count"] == 50

    # compile-time configuration is read-only rather than silently ignored
    with pytest.raises(AttributeError):
        trainer.n_particles = 32


def test_guide_initialized_at_initial_point():
    with pm.Model() as model:
        pm.LogNormal("x", mu=np.log(4.5), sigma=0.5)
        pm.Normal("y", 0, 1, shape=(2,), initval=np.array([1.5, -0.5]))

    guide = AutoDiagonalNormal(model)
    initial_point = model.initial_point()

    np.testing.assert_array_equal(
        guide.params_init_values[guide["x_loc"]], initial_point["x_log__"]
    )
    np.testing.assert_array_equal(guide.params_init_values[guide["y_loc"]], [1.5, -0.5])


def test_guide_built_inside_model_context():
    with pm.Model() as model:
        pm.Normal("mu", 0, 1)
        guide = AutoDiagonalNormal(model)

    # The guide must not register itself as a nested submodel
    assert set(model.named_vars) == {"mu"}
    assert set(guide.model.named_vars) == {"mu", "mu_z"}


def test_naive_custom_guide_does_not_leak_into_user_model():
    def naive_guide(model):
        # Written without the Model(model=None) idiom, as a user naturally would
        loc, scale = pt.scalar("mu_loc"), pt.scalar("mu_scale")
        with pm.Model() as guide_model:
            z = pm.Normal("mu_z")
            pm.Deterministic("mu", loc + pt.softplus(scale) * z)
        return AutoGuideModel(guide_model, {loc: np.array(0.0), scale: np.array(0.1)})

    with pm.Model() as model:
        mu = pm.Normal("mu", 0, 1)
        pm.Normal("y", mu, 1, observed=[0.5])
        trainer = Trainer(guide=naive_guide)
        trainer.fit(10)

    assert set(model.named_vars) == {"mu", "y"}


def test_discrete_free_rv_raises():
    with pm.Model() as model:
        z = pm.Bernoulli("z", 0.5)
        pm.Normal("y", mu=z, sigma=1, observed=[0.9])

    with pytest.raises(ValueError, match="continuous"):
        AutoDiagonalNormal(model)


def test_fit_streams_batches_into_data():
    rng = np.random.default_rng(0)

    def batches():
        while True:
            yield {"batch": rng.normal(1.0, 1.0, size=64)}

    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 10)
        batch = pm.Data("batch", np.zeros(64))
        pm.Normal("y", theta, 1, observed=batch)

    trainer = Trainer()
    with model:
        trainer.fit(1_000, batches(), random_seed=1)
        idata = trainer.sample_posterior(1_000, random_seed=2)

    theta_draws = idata["posterior"].dataset["theta"].values.ravel()
    np.testing.assert_allclose(theta_draws.mean(), 1.0, atol=0.1)
    # The last batch remains on the model
    assert not np.array_equal(model["batch"].get_value(), np.zeros(64))


def test_fit_streams_observations_into_free_rv():
    rng = np.random.default_rng(0)

    def batches():
        while True:
            yield {"y": rng.normal(1.0, 1.0, size=64)}

    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 10)
        pm.Normal("y", theta, 1, shape=(64,))

    trainer = Trainer()
    with model:
        trainer.fit(1_000, batches(), observeds=["y"], random_seed=1)
        idata = trainer.sample_posterior(1_000, random_seed=2)

    # y was observed, so the posterior contains only theta
    assert set(idata["posterior"].dataset.data_vars) == {"theta"}
    theta_draws = idata["posterior"].dataset["theta"].values.ravel()
    np.testing.assert_allclose(theta_draws.mean(), 1.0, atol=0.1)
    # The user's model is untouched
    assert "y" not in [rv.name for rv in model.observed_RVs]


def test_fit_after_streaming_refuses_to_reuse_the_last_batch():
    rng = np.random.default_rng(0)

    def batches():
        while True:
            yield {"y": rng.normal(1.0, 1.0, size=64)}

    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 10)
        pm.Normal("y", theta, 1, shape=(64,))

    trainer = Trainer()
    with model:
        streamed = trainer.fit(10, batches(), observeds=["y"], random_seed=1)

        # the stream shareds still hold the last batch, so a bare fit would train on it
        with pytest.raises(ValueError, match="keep training on the last batch"):
            trainer.fit(10)

        # observeds is baked into the observed model built by the first streamed fit
        with pytest.raises(ValueError, match="observeds is fixed by the first streamed fit"):
            trainer.fit(10, batches(), observeds=["y"])

        # streaming on without repeating observeds continues the same run
        continued = trainer.fit(10, batches())

    assert (streamed.step, continued.step) == (10, 20)
    assert not np.allclose(continued.params["theta_loc"], streamed.params["theta_loc"])


def test_fit_rescales_likelihood_when_stream_has_len():
    rng = np.random.default_rng(0)
    full_data = rng.normal(1.0, 1.0, size=1_000)

    class Loader:
        # A torch-style dataloader: yields minibatches, len is the dataset size N
        def __len__(self):
            return full_data.shape[0]

        def __iter__(self):
            while True:
                idx = rng.integers(full_data.shape[0], size=50)
                yield {"y": full_data[idx]}

    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 1)
        pm.Normal("y", theta, 1, shape=(50,))

    trainer = Trainer()
    with model:
        trainer.fit(3_000, Loader(), observeds=["y"], random_seed=1)
        idata = trainer.sample_posterior(2_000, random_seed=2)
    theta_draws = idata["posterior"].dataset["theta"].values.ravel()

    # Reference: the same fit with the full dataset observed at once
    with pm.Model() as full_model:
        theta = pm.Normal("theta", 0, 1)
        pm.Normal("y", theta, 1, observed=full_data)
    ref = fit_advi(model=full_model, n_steps=3_000, draws=2_000, random_seed=1)
    ref_draws = ref["posterior"].dataset["theta"].values.ravel()

    post_mean = full_data.sum() / (1 + full_data.size)
    np.testing.assert_allclose(theta_draws.mean(), post_mean, atol=0.1)
    # With the N / batch_rows rescaling the minibatch fit matches the full-data
    # fit, not the unscaled 50-row batch posterior (whose std would be ~0.14)
    np.testing.assert_allclose(theta_draws.std(), ref_draws.std(), rtol=0.25)
    assert theta_draws.std() < 0.1


def test_fit_stops_when_stream_runs_out():
    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 10)
        pm.Normal("y", theta, 1, shape=(4,))

    data = ({"y": np.ones(4)} for _ in range(5))
    trainer = Trainer()
    with model:
        state = trainer.fit(1_000, data, observeds=["y"], random_seed=1)

    assert state.step == 5


def test_fit_observeds_without_data_raises():
    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 10)
        pm.Normal("y", theta, 1, shape=(4,))

    with pytest.raises(ValueError, match="observeds requires a data iterator"):
        with model:
            Trainer().fit(10, observeds=["y"])


def test_sample_posterior_with_explicit_model_after_streaming():
    """sample_posterior uses the active model context when no model argument is given."""
    rng = np.random.default_rng(0)

    def batches():
        while True:
            yield {"y": rng.normal(1.0, 1.0, size=64)}

    with pm.Model() as model:
        theta = pm.Normal("theta", 0, 10)
        pm.Normal("y", theta, 1, shape=(64,))

    trainer = Trainer()
    with model:
        trainer.fit(500, batches(), observeds=["y"], random_seed=1)

    with model:
        idata = trainer.sample_posterior(500, random_seed=2)

    assert set(idata["posterior"].dataset.data_vars) == {"theta"}
    theta_draws = idata["posterior"].dataset["theta"].values.ravel()
    np.testing.assert_allclose(theta_draws.mean(), 1.0, atol=0.15)
    # The user's model is untouched
    assert "y" not in [rv.name for rv in model.observed_RVs]


def test_sample_posterior_predictive_batches(rng):
    with pm.Model() as model:
        x = pm.Data("x", np.ones(8))
        theta = pm.Normal("theta", 0, 10)
        pm.Normal("y", theta * x, 1, observed=rng.normal(2.0, 1.0, size=8))

    trainer = Trainer(random_seed=0)
    with model:
        trainer.fit(500, random_seed=1)
        posterior = trainer.sample_posterior(100, random_seed=2)
        batches = [{"x": np.ones(8)}, {"x": np.full(8, 2.0)}]
        idatas = list(trainer.sample_posterior_predictive(posterior, batches, random_seed=3))

    assert len(idatas) == 2
    means = []
    for idata in idatas:
        assert "/posterior_predictive" in idata.groups
        y = idata["posterior_predictive"].dataset["y"]
        assert y.shape == (1, 100, 8)
        means.append(y.mean(("chain", "draw")).values)

    theta_mean = posterior["posterior"].dataset["theta"].values.mean()
    np.testing.assert_allclose(means[0], np.full(8, theta_mean), atol=0.3)
    np.testing.assert_allclose(means[1], np.full(8, 2 * theta_mean), atol=0.3)
    np.testing.assert_array_equal(model["x"].get_value(), np.full(8, 2.0))


def test_sample_posterior_predictive_streaming(rng):
    def batches():
        while True:
            x = rng.uniform(0.5, 1.5, size=6)
            yield {"x": x, "y": 2.0 * x + rng.normal(size=6)}

    with pm.Model() as model:
        x = pm.Data("x", np.ones(6))
        theta = pm.Normal("theta", 0, 10)
        pm.Normal("y", theta * x, 1, shape=(6,))

    trainer = Trainer(random_seed=0)
    with model:
        trainer.fit(500, batches(), observeds=["y"], random_seed=1)
        posterior = trainer.sample_posterior(100, random_seed=2)
        idata = next(
            trainer.sample_posterior_predictive(posterior, {"x": np.full(6, 3.0)}, random_seed=3)
        )

    y = idata["posterior_predictive"].dataset["y"]
    assert y.shape == (1, 100, 6)
    theta_mean = posterior["posterior"].dataset["theta"].values.mean()
    np.testing.assert_allclose(
        y.mean(("chain", "draw")).values, np.full(6, 3.0 * theta_mean), atol=0.3
    )


def test_sample_posterior_predictive_without_fit():
    with pm.Model() as model:
        x = pm.Data("x", np.ones(3))
        theta = pm.Normal("theta", 0, 1)
        pm.Normal("y", theta * x, 1, observed=np.zeros(3))

    posterior = DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {"theta": (("chain", "draw"), np.full((1, 100), 2.0))},
                coords={"chain": [0], "draw": np.arange(100)},
            )
        }
    )

    idata = next(
        Trainer().sample_posterior_predictive(
            posterior, {"x": np.full(3, 3.0)}, model=model, random_seed=1
        )
    )
    y = idata["posterior_predictive"].dataset["y"]
    assert y.shape == (1, 100, 3)
    np.testing.assert_allclose(y.mean(("chain", "draw")).values, np.full(3, 6.0), atol=0.5)
