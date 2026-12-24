from abc import ABC
from collections.abc import Iterable

import numpy as np
import pytensor
import pytensor.tensor as pt

from pytensor.assumptions import assume
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import Variable
from pytensor.raise_op import Assert
from pytensor.scan.utils import until
from pytensor.tensor import TensorConstant, TensorVariable
from pytensor.tensor.linalg import solve_triangular

from pymc_extras.statespace.filters.utilities import (
    PARAM_NAMES,
    dim_of,
    mask_missing_values,
    missing_mask,
    quad_form_sym,
    scan_sequence_names,
    stabilize,
)
from pymc_extras.statespace.utils.constants import (
    FILTER_OUTPUT_NAMES,
    JITTER_DEFAULT,
    MISSING_FILL,
)

# A Python float takes on floatX in the graph, where a float64 constant would upcast float32
# likelihoods.
MVN_CONST = float(np.log(2 * np.pi))

assert_time_varying_dim_correct = Assert(
    "The first dimension of a time varying matrix (the time dimension) must be "
    "equal to the first dimension of the data (the time dimension)."
)


class BaseFilter(ABC):
    def __init__(
        self,
        time_varying_names: Iterable[str] = (),
        cov_jitter: float | None = None,
        missing_fill_value: float | None = None,
    ):
        """
        Abstract base class for Kalman filter implementations.

        :meth:`build_graph` only reads these settings, so one filter builds any number of graphs.

        Parameters
        ----------
        time_varying_names : iterable of str, optional
            Long names of the matrices the model declared time-varying, which the filter passes to
            ``scan`` as sequences rather than non-sequences. Default is no time-varying matrices.
        cov_jitter : float, optional
            Jitter added to the diagonal of each covariance matrix the filter factors, for systems
            where one can be singular. Default 1e-8, or 1e-6 if ``pytensor.config.floatX`` is
            float32.
        missing_fill_value : float, optional
            Sentinel marking missing observations in the data. Default -9999.0.
        """
        self.cov_jitter = JITTER_DEFAULT if cov_jitter is None else cov_jitter
        self.missing_fill_value = MISSING_FILL if missing_fill_value is None else missing_fill_value

        self.seq_names = scan_sequence_names(time_varying_names)
        self.non_seq_names = [name for name in PARAM_NAMES if name not in self.seq_names]

    def check_params(self, data, a0, P0, c, d, T, Z, R, H, Q):
        """
        Apply any checks on validity of inputs. For most filters this is just the identity function.
        """
        return data, a0, P0, c, d, T, Z, R, H, Q

    @staticmethod
    def add_check_on_time_varying_shapes(
        data: TensorVariable, sequence_params: list[TensorVariable]
    ) -> list[Variable]:
        """
        Insert a check that time-varying matrices match the data shape to the computational graph.

        If any matrices are time-varying, they need to have the same length as the data. This function wraps each
        element of `sequence_params` in an assert `Op` that makes sure all inputs have the correct shape.

        Parameters
        ----------
        data : TensorVariable
            The tensor representing the data.

        sequence_params : list[TensorVariable]
            A list of tensors to be provided to `pytensor.scan` as `sequences`.

        Returns
        -------
        list[TensorVariable]
            A list of tensors wrapped in an `Assert` `Op` that checks the shape of the 0th dimension on each is equal
             to the shape of the 0th dimension on the data.
        """
        # TODO: The PytensorRepresentation object puts the time dimension last, should the reshaping happen here in
        #    the Kalman filter, or in the StateSpaceModel, before passing into the KF?

        params_with_assert = [
            assert_time_varying_dim_correct(param, pt.eq(param.shape[0], data.shape[0]))
            for param in sequence_params
        ]

        return params_with_assert

    def unpack_args(self, args) -> tuple:
        """
        The order of inputs to the inner scan function is not known, since some, all, or none of the input matrices
        can be time varying. The order arguments are fed to the inner function is sequences, outputs_info,
        non-sequences. This function works out which matrices are where, and returns a standardized order expected
        by the kalman_step function.

        The standard order is: y, a0, P0, c, d, T, Z, R, H, Q
        """
        # If there are no sequence parameters (all params are static),
        # no changes are needed, params will be in order.
        args = list(args)
        n_seq = len(self.seq_names)
        if n_seq == 0:
            return tuple(args)

        # The first arg is always y
        y = args.pop(0)

        # There are always two outputs_info wedged between the seqs and non_seqs
        seqs, (a0, P0), non_seqs = args[:n_seq], args[n_seq : n_seq + 2], args[n_seq + 2 :]
        return_ordered = []
        for name in PARAM_NAMES:
            if name in self.seq_names:
                idx = self.seq_names.index(name)
                return_ordered.append(seqs[idx])
            else:
                idx = self.non_seq_names.index(name)
                return_ordered.append(non_seqs[idx])

        c, d, T, Z, R, H, Q = return_ordered

        return y, a0, P0, c, d, T, Z, R, H, Q

    def build_graph(
        self,
        data,
        a0,
        P0,
        c,
        d,
        T,
        Z,
        R,
        H,
        Q,
    ) -> list[TensorVariable]:
        """
        Construct the computation graph for the Kalman filter. See [1] for details.

        Parameters
        ----------
        data : TensorVariable
            Data to be filtered

        return_updates: bool, default False
            Whether to return updates associated with the pytensor scan. Should only be requried to debug pruposes.

        missing_fill_value: float, default -9999
            Fill value used to mark missing values. Used to avoid PyMC's automatic interpolation, which conflict's with
            the Kalman filter's hidden state inference. Change if your data happens to have legitimate values of -9999

        cov_jitter: float, default 1e-8 or 1e-6 if pytensor.config.floatX is float32
            Added to the diagonal of each covariance matrix the filter factors, such as the
            innovation covariance, for systems where one can be singular. A model without
            measurement error and with fewer states than observed series, for example, has a
            singular innovation covariance.

        References
        ----------
        .. [1] Koopman, Siem Jan, Neil Shephard, and Jurgen A. Doornik. 1999.
           Statistical Algorithms for Models in State Space Using SsfPack 2.2.
           Econometrics Journal 2 (1): 107-60. doi:10.1111/1368-423X.00023.
        """
        data, a0, P0, *params = self.check_params(data, a0, P0, c, d, T, Z, R, H, Q)
        k_states, k_endog = dim_of(a0, 0), dim_of(Z, -2)
        data = pt.specify_shape(data, (data.type.shape[0], k_endog))
        sequences = [
            p for p, name in zip(params, PARAM_NAMES, strict=True) if name in self.seq_names
        ]
        non_sequences = [
            p for p, name in zip(params, PARAM_NAMES, strict=True) if name in self.non_seq_names
        ]

        if len(sequences) > 0:
            sequences = self.add_check_on_time_varying_shapes(data, sequences)

        results = pytensor.scan(
            self.kalman_step,
            sequences=[data, *sequences],
            outputs_info=[None, a0, None, P0, None],
            non_sequences=non_sequences,
            name="forward_kalman_pass",
            strict=False,
            return_updates=False,
        )

        _, d, _, Z, _, H, _ = params
        return self._assemble_outputs(
            results=results,
            data=data,
            a0=a0,
            P0=P0,
            d=d,
            Z=Z,
            H=H,
            k_states=k_states,
            k_endog=k_endog,
        )

    def _assemble_outputs(
        self, results, data, a0, P0, d, Z, H, k_states, k_endog
    ) -> list[TensorVariable]:
        """Return the outputs in ``FILTER_OUTPUT_NAMES`` order, then the log-likelihood."""
        n = data.type.shape[0]
        filtered_states, predicted_states, filtered_covs, predicted_covs, loglike_obs = (
            self._postprocess_scan_results(results=results, a0=a0, P0=P0, n=n, k_states=k_states)
        )
        observed_states, observed_covs = self._forecast_observations(
            data=data,
            predicted_states=predicted_states,
            predicted_covs=predicted_covs,
            d=d,
            Z=Z,
            H=H,
            n=n,
            k_endog=k_endog,
        )

        outputs = [
            filtered_states,
            predicted_states,
            observed_states,
            filtered_covs,
            predicted_covs,
            observed_covs,
            loglike_obs,
        ]
        return self._declare_covariance_structure(outputs)

    def _forecast_observations(
        self, data, predicted_states, predicted_covs, d, Z, H, n, k_endog
    ) -> tuple[TensorVariable, TensorVariable]:
        """
        Compute the one-step observation forecasts from the predicted states.

        Missing components forecast zero, and their rows and columns of the covariance hold only
        the jitter.

        Returns
        -------
        observed_states : TensorVariable
            Forecasts ``d + Z a[t | t-1]``, shape ``(n, k_endog)``.
        observed_covs : TensorVariable
            Forecast covariances ``Z P[t | t-1] Z^T + H``, shape ``(n, k_endog, k_endog)``.
        """
        # Built outside the scan so the (n, k_endog, k_endog) sequence exists only if used.
        observed = pt.bitwise_not(missing_mask(data, self.missing_fill_value)).astype(
            predicted_states.dtype
        )
        Z_masked = observed[..., None] * Z
        H_masked = observed[..., :, None] * observed[..., None, :] * H

        observed_states = observed * d + (Z_masked @ predicted_states[..., None])[..., 0]
        observed_states = pt.specify_shape(observed_states, (n, k_endog))
        observed_states.name = FILTER_OUTPUT_NAMES[4]

        observed_covs = (
            quad_form_sym(Z_masked, predicted_covs)
            + H_masked
            + self.cov_jitter * pt.eye(k_endog, dtype=predicted_covs.dtype)
        )
        observed_covs = pt.specify_shape(observed_covs, (n, k_endog, k_endog))
        observed_covs.name = FILTER_OUTPUT_NAMES[5]

        return observed_states, observed_covs

    def _declare_covariance_structure(self, outputs) -> list[TensorVariable]:
        """
        Declare the covariance outputs symmetric, and the observed covariance positive definite.

        Only the observed covariance carries ``cov_jitter``. The filtered covariance is exactly
        singular for a model without measurement error, and the predicted sequence begins with
        ``P0``, which a stationary initialization can leave singular, so both are declared symmetric
        only.
        """
        states, (filtered, predicted, observed), loglike = outputs[:3], outputs[3:6], outputs[6]
        positive_definite = True if self.cov_jitter > 0 else None

        covariances = [
            assume(filtered, symmetric=True),
            assume(predicted, symmetric=True),
            assume(observed, symmetric=True, positive_definite=positive_definite),
        ]
        # assume returns a fresh variable, and the outputs are looked up by name downstream.
        for declared, original in zip(covariances, (filtered, predicted, observed), strict=True):
            declared.name = original.name

        return [*states, *covariances, loglike]

    def _postprocess_scan_results(self, results, a0, P0, n, k_states) -> list[TensorVariable]:
        """
        Transform the values returned by the Kalman Filter scan into a form expected by users. In particular:
        1. Append the initial state and covariance matrix to their respective Kalman predictions. This matches the
        output returned by Statsmodels state space models.

        2. Discard the last state and covariance matrix from the Kalman predictions. This is beacuse the kalman filter
        starts with the (random variable) initial state x0, and treats it as a predicted state. The first step (t=0)
        will filter x0 to make filtered_states[0], then do a predict step to make predicted_states[1]. This means
        the last step (t=T) predicted state will be a *forecast* for T+1. If the user wants this forecast, he should
        use the forecast method.

        3. Squeeze away extra dimensions from the filtered and predicted states, as well as the likelihoods.
        """
        (
            filtered_states,
            predicted_states,
            filtered_covariances,
            predicted_covariances,
            loglike_obs,
        ) = results

        predicted_states = pt.concatenate(
            [pt.expand_dims(a0, axis=(0,)), predicted_states[:-1]], axis=0
        )
        predicted_covariances = pt.concatenate(
            [pt.expand_dims(P0, axis=(0,)), predicted_covariances[:-1]], axis=0
        )

        filtered_states = pt.specify_shape(filtered_states, (n, k_states))
        filtered_states.name = FILTER_OUTPUT_NAMES[0]

        predicted_states = pt.specify_shape(predicted_states, (n, k_states))
        predicted_states.name = FILTER_OUTPUT_NAMES[1]

        filtered_covariances = pt.specify_shape(filtered_covariances, (n, k_states, k_states))
        filtered_covariances.name = FILTER_OUTPUT_NAMES[2]

        predicted_covariances = pt.specify_shape(predicted_covariances, (n, k_states, k_states))
        predicted_covariances.name = FILTER_OUTPUT_NAMES[3]

        loglike_obs = pt.specify_shape(loglike_obs.squeeze(), (n,))
        loglike_obs.name = "loglike_obs"

        return [
            filtered_states,
            predicted_states,
            filtered_covariances,
            predicted_covariances,
            loglike_obs,
        ]

    def handle_missing_values(
        self, y, Z, H, d
    ) -> tuple[TensorVariable, TensorVariable, TensorVariable, TensorVariable, TensorVariable]:
        """
        Handle missing values in the observation data ``y``.

        Adjust the design matrix ``Z``, the observation noise covariance matrix ``H``, and the observation
        intercept ``d`` by zeroing the rows associated with observations that are missing at this iteration.
        The missing entries of ``y`` are replaced with zeros to prevent propagating NaNs through the
        computation. With ``y``, ``Z @ a``, and ``d`` all zero on the missing rows, the innovation
        :math:`v = y - (Z a + d)` is exactly zero there, so missing observations contribute nothing to the
        state update.

        Return the boolean mask of missing entries as well, so the update step can score only the
        observed components.

        Parameters
        ----------
        y : TensorVariable
            The observation data at time t.
        Z : TensorVariable
            The design matrix.
        H : TensorVariable
            The observation noise covariance matrix.
        d : TensorVariable
            The observation intercept.

        Returns
        -------
        y_masked : TensorVariable
            Observation vector with missing values replaced by zeros.

        Z_masked : TensorVariable
            Design matrix with the rows corresponding to missing observations zeroed out.

        H_masked : TensorVariable
            Observation noise covariance matrix with the rows *and columns* corresponding to missing
            observations zeroed out, so the result remains symmetric.

        d_masked : TensorVariable
            Observation intercept with the entries corresponding to missing observations zeroed out. Without
            this masking, missing rows of the innovation become :math:`-d`, injecting a fake observation
            into the state update and inflating the log-likelihood by :math:`d^2 / \\text{jitter}`.

        nan_mask : TensorVariable
            Boolean vector that is True at the missing components of the observation.

        References
        ----------
        .. [1] Durbin, J., and S. J. Koopman. Time Series Analysis by State Space Methods.
               2nd ed, Oxford University Press, 2012.
        """
        return mask_missing_values(y, Z, H, d, self.missing_fill_value)

    @staticmethod
    def predict(a, P, c, T, R, Q) -> tuple[TensorVariable, TensorVariable]:
        """
        Perform the prediction step of the Kalman filter.

        This function computes the one-step forecast of the hidden states and the covariance matrix of the forecasted
        states, based on the current state estimates and model parameters. For computational stability, the estimated
        covariance matrix is forced to by symmetric by averaging it with its own transpose. The prediction equations
        are:

        .. math::

            \begin{align}
            a_{t+1 | t} &= T_t a_{t | t} \\
            P_{t+1 | t} &= T_t P_{t | t} T_t^T + R_t Q_t R_t^T
            \\end{align}


        Parameters
        ----------
        a : TensorVariable
            The current state vector estimate computed by the update step, a[t | t].
        P : TensorVariable
            The current covariance matrix estimate computed by the update step, P[t | t].
        c : TensorVariable
            The hidden state intercept/bias vector.
        T : TensorVariable
            The state transition matrix.
        R : TensorVariable
            The selection matrix.
        Q : TensorVariable
            The state innovation covariance matrix.

        Returns
        -------
        a_hat : TensorVariable
            One-step forecast of the hidden states
        P_hat : TensorVariable
            Covariance matrix of the forecasted hidden states

        References
        ----------
        .. [1] Durbin, J., and S. J. Koopman. Time Series Analysis by State Space Methods.
               2nd ed, Oxford University Press, 2012.
        """
        a_hat = T @ a + c
        P_hat = quad_form_sym(T, P) + quad_form_sym(R, Q)

        return a_hat, P_hat

    @staticmethod
    def update(a, P, y, d, Z, H, nan_mask) -> tuple[TensorVariable, TensorVariable, TensorVariable]:
        """
        Perform the update step of the Kalman filter.

        This function updates the state vector and covariance matrix estimates based on the current observation data,
        previous predictions, and model parameters. The filtering equations are:

        .. math::

            \begin{align}
            \\hat{y}_t &= Z_t a_{t | t-1} + d_t \\
            v_t &= y_t - \\hat{y}_t \\
            F_t &= Z_t P_{t | t-1} Z_t^T + H_t \\
            a_{t|t} &= a_{t | t-1} + P_{t | t-1} Z_t^T F_t^{-1} v_t \\
            P_{t|t} &= P_{t | t-1} - P_{t | t-1} Z_t^T F_t^{-1} Z_t P_{t | t-1}
            \\end{align}


        Parameters
        ----------
        a : TensorVariable
            The current state vector estimate, conditioned on information up to time t-1.
        P : TensorVariable
            The current covariance matrix estimate, conditioned on information up to time t-1.
        y : TensorVariable
            The observation data at time t.
        d : TensorVariable
            The matrix d.
        Z : TensorVariable
            The matrix Z.
        H : TensorVariable
            The matrix H.
        nan_mask : TensorVariable
            Boolean vector that is True at the missing components of the observation data.

        Returns
        -------
        a_filtered : TensorVariable
            The updated state vector.
        P_filtered : TensorVariable
            The updated state covariance matrix.
        ll : TensorVariable
            The log-likelihood of the observation at time t.
        """
        raise NotImplementedError

    def kalman_step(self, *args) -> tuple:
        """
        Performs a single iteration of the Kalman filter, which is composed of two steps : an update step and a
        prediction step. The timing convention follows [1], in which initial state and covariance estimates a0 and P0
        are taken to be predictions. As a result, the update step is applied first. The update step computes:

        .. math::

            \begin{align}
            \\hat{y}_t &= Z_t a_{t | t-1} \\
            v_t &= y_t - \\hat{y}_t \\
            F_t &= Z_t P_{t | t-1} Z_t^T + H_t \\
            a_{t|t} &= a_{t | t-1} + P_{t | t-1} Z_t^T F_t^{-1} v_t \\
            P_{t|t} &= P_{t | t-1} - P_{t | t-1} Z_t^T F_t^{-1} Z_t P_{t | t-1}
            \\end{align}

        Where the quantities :math:`a_{t|t}` and :math:`P_{t|t}` are the best linear estimates of the hidden states
        at time t, incorporating all information up to and including the observation :math:`y_t`. After the update step,
        new one-step forecasts of the hidden states can be obtained by applying the model transition dynamics in
        the prediction step:

        .. math::

            \begin{align}
            a_{t+1 | t} &= T_t a_{t | t} \\
            P_{t+1 | t} &= T_t P_{t | t} T_t^T + R_t Q_t R_t^T
            \\end{align}

        Recursive application of these two steps results in the best linear estimate of the hidden states, including
        missing values and observations subject to measurement error.

        Parameters
        ----------
        Kalman filter inputs:
            y, a, P, c, d, T, Z, R, H, Q. See the docstring for the kalman filter class for details.

        Returns
        -------
        a_filtered : TensorVariable
            Best linear estimate of hidden states given all information up to and including the present
             observation, a[t | t].

        a_hat: TensorVariable
            One-step forecast of next-period hidden states given all information up to and including the present
            observation, a[t+1 | t]

        P_filtered: TensorVariable
            Best linear estimate of the covariance between hidden states, given all information up to and including
            the present observation, P[t | t]

        P_hat: TensorVariable
            Covariance between the one-step forecasted hidden states given all information up to and including the
            present observation, P[t+1 | t]

        ll: float
            Likelihood of the time t observation vector under the multivariate normal distribution with mean
            d + Z @ a[t | t-1] and covariance Z @ P[t | t-1] @ Z.T + H

        References
        ----------
        .. [1] Durbin, J., and S. J. Koopman. Time Series Analysis by State Space Methods.
               2nd ed, Oxford University Press, 2012.
        """
        y, a, P, c, d, T, Z, R, H, Q = self.unpack_args(args)
        y_masked, Z_masked, H_masked, d_masked, nan_mask = self.handle_missing_values(y, Z, H, d)

        a_filtered, P_filtered, ll = self.update(
            y=y_masked, a=a, d=d_masked, P=P, Z=Z_masked, H=H_masked, nan_mask=nan_mask
        )

        a_hat, P_hat = self.predict(a=a_filtered, P=P_filtered, c=c, T=T, R=R, Q=Q)

        return a_filtered, a_hat, P_filtered, P_hat, ll


class StandardFilter(BaseFilter):
    """
    Basic Kalman Filter

    Parameters
    ----------
    use_joseph_form : bool, optional
        If True, update the filtered covariance with the Joseph form
        ``(I - KZ) P (I - KZ)^T + K H K^T``, which is PSD by construction but costs
        ``O(k_states^3)`` per step. If False, use ``P - K F K^T``, which costs
        ``O(k_states^2 k_endog)`` but carries rounding error of order ``eps * max(P)`` into the
        recursion. When ``Q`` and ``H`` are not large next to that error, as with a diffuse ``P0``
        at float32, the likelihood can be biased or NaN and nothing raises. Default False.
    """

    def __init__(
        self,
        time_varying_names: Iterable[str] = (),
        cov_jitter: float | None = None,
        missing_fill_value: float | None = None,
        use_joseph_form: bool = False,
    ):
        super().__init__(
            time_varying_names=time_varying_names,
            cov_jitter=cov_jitter,
            missing_fill_value=missing_fill_value,
        )
        self.use_joseph_form = use_joseph_form

    def update(self, a, P, y, d, Z, H, nan_mask):
        """
        Compute one-step forecasts for observed states conditioned on information up to, but not including, the current
        timestep, `y_hat`, along with the forcast covariance matrix, `F`. Marginalize over observed states to obtain
        the best linear estimate of the unobserved states, `a_filtered`, as well as the associated covariance matrix,
        `P_filtered`,  conditioned on all information, up to and including the present.

        Derivation of the Kalman filter, along with a deeper discussion of the computational elements, can be found in
        [1].

        Parameters
        ----------
        a : TensorVariable
            The current state vector estimate, conditioned on information up to time t-1.

        P : TensorVariable
            The current covariance matrix estimate, conditioned on information up to time t-1.

        y : TensorVariable
            Observations at time t.

        d : TensorVariable
            Observed state bias term.

        Z : TensorVariable
            Linear map between unobserved and observed states.

        H : TensorVariable
            Observation noise covariance matrix

        nan_mask : TensorVariable
            Boolean vector that is True at the missing components of ``y``.

        Returns
        -------
        a_filtered : TensorVariable
            The updated state vector.
        P_filtered : TensorVariable
            The updated state covariance matrix.
        ll : TensorVariable
            The log-likelihood of the data, given the one-step forecasts.

        References
        ----------
        .. [1] Durbin, J., and S. J. Koopman. Time Series Analysis by State Space Methods.
               2nd ed, Oxford University Press, 2012.
        """
        v = y - (d + Z @ a)
        PZT = P.dot(Z.mT)

        # Z and H arrive with the missing rows zeroed, so F is a diagonal plus a term of rank at
        # most k_states. A missing row gets a one on the diagonal rather than the jitter, which
        # log |F| would count as log(jitter); the gain and the innovation are zero on that row.
        observed = pt.bitwise_not(nan_mask).astype(P.dtype)
        F = Z.dot(PZT) + H + pt.diag(observed * self.cov_jitter + (1 - observed))

        F_chol = pt.linalg.cholesky(F, lower=True)

        K = pt.linalg.cho_solve((F_chol, True), PZT.mT).mT

        a_filtered = a + K @ v

        if self.use_joseph_form:
            I_KZ = pt.eye(dim_of(a, 0)) - K @ Z
            P_filtered = quad_form_sym(I_KZ, P) + quad_form_sym(K, H)
        else:
            # Equal to the Joseph form with unjittered H, P - K (F + jitter) K^T, written through
            # K F K^T = K Z P so that no k_endog x k_endog product is formed. It subtracts nearly
            # equal terms, so it carries rounding error of order eps * ||P||, which can exceed Q
            # and H.
            KZP = K @ PZT.mT
            P_filtered = P - 0.5 * (KZP + KZP.mT) - self.cov_jitter * K @ K.mT

        F_inv_v = pt.linalg.cho_solve((F_chol, True), v)
        inner_term = v.T @ F_inv_v

        F_logdet = 2 * pt.log(pt.diag(F_chol)).sum()

        # A fully missing observation scores zero: the count, the innovation and the
        # log-determinant all vanish with it.
        ll = -0.5 * (observed.sum() * MVN_CONST + F_logdet + inner_term).ravel()[0]

        return a_filtered, P_filtered, ll


class SquareRootFilter(BaseFilter):
    """
    Kalman filter with Cholesky factorization

    Kalman filter implementation using a Cholesky factorization plus pt.solve_triangular to (attempt) to speed up
    inversion of the observation covariance matrix `F`.

    """

    def check_params(self, data, a0, P0, c, d, T, Z, R, H, Q):
        """Factor ``P0``, because this filter's recursion carries factors rather than covariances."""
        P0_chol = pt.linalg.cholesky(stabilize(P0, self.cov_jitter), lower=True)
        return data, a0, P0_chol, c, d, T, Z, R, H, Q

    def predict(self, a, P, c, T, R, Q):
        """
        Compute one-step forecasts for the hidden states conditioned on information up to, but not including, the current
        timestep, `a_hat`, along with the forcast covariance matrix, `P_hat`.

        .. warning::
            Very important -- In this function, $P$ is the **cholesky factor** of the covariance matrix, not the
            covariance matrix itself. The name `P` is kept for consistency with the superclass.
        """
        # Rename P to P_chol for clarity
        P_chol = P

        a_hat = T.dot(a) + c
        Q_chol = pt.linalg.cholesky(Q, lower=True)

        M = pt.horizontal_stack(T @ P_chol, R @ Q_chol).mT
        R_decomp = pt.linalg.qr(M, mode="r")
        k_states = dim_of(P_chol, -1)
        P_chol_hat = R_decomp[..., :k_states, :k_states].mT

        return a_hat, P_chol_hat

    def update(self, a, P, y, d, Z, H, nan_mask):
        """
        Compute posterior estimates of the hidden state distributions conditioned on the observed data, up to and
        including the present timestep. Also compute the log-likelihood of the data given the one-step forecasts.

        .. warning::
            Very important -- In this function, $P$ is the **cholesky factor** of the covariance matrix, not the
            covariance matrix itself. The name `P` is kept for consistency with the superclass.
        """

        # Rename P to P_chol for clarity
        P_chol = P

        v = y - (Z.dot(a) + d)
        H_chol = pt.linalg.cholesky(stabilize(H, self.cov_jitter), lower=True)

        # The following notation comes from https://ipnpr.jpl.nasa.gov/progress_report/42-233/42-233A.pdf
        # Construct upper-triangular block matrix A = [[chol(H), Z @ L_pred],
        #                                              [0,           L_pred]]
        # The Schur decomposition of this matrix will be B (upper triangular). We are
        # more interested in B^T:
        # Structure of B^T = [[chol(F),     0              ],
        #                    [K @ chol(F), chol(P_filtered)]
        k_states, k_endog = dim_of(P_chol, -1), dim_of(Z, -2)
        zeros = pt.zeros((k_states, k_endog))
        upper = pt.horizontal_stack(H_chol, Z @ P_chol)
        lower = pt.horizontal_stack(zeros, P_chol)
        A_T = pt.vertical_stack(upper, lower)
        B = pt.linalg.qr(A_T.mT, mode="r").mT

        F_chol = B[:k_endog, :k_endog]
        K_F_chol = B[k_endog:, :k_endog]
        P_chol_filtered = B[k_endog:, k_endog:]

        def compute_non_degenerate(P_chol_filtered, F_chol, K_F_chol, v):
            scaled_residual = solve_triangular(F_chol, v, lower=True)
            a_filtered = a + K_F_chol @ scaled_residual

            loss = pt.dot(scaled_residual, scaled_residual)

            # Missing dimensions carry only jitter, exclude them from the likelihood.
            observed = pt.bitwise_not(nan_mask).astype(F_chol.dtype)
            # abs necessary because we're not guaranteed a positive diagonal from the schur decomposition
            logdet = 2 * (pt.log(pt.abs(pt.diag(F_chol))) * observed).sum()

            ll = -0.5 * (observed.sum() * MVN_CONST + logdet + loss)

            return [a_filtered, P_chol_filtered, ll]

        def compute_degenerate(P_chol_filtered, F_chol, K_F_chol, v):
            """
            If F is zero (usually because there were no observations this period), then we want:
            K = 0, a = a, P = P, ll = 0
            """
            return [a, P_chol, pt.zeros(())]

        degenerate = pt.all(nan_mask)
        F_chol = pytensor.ifelse(degenerate, pt.eye(*F_chol.shape), F_chol)
        [a_filtered, P_chol_filtered, ll] = pytensor.ifelse(
            degenerate,
            compute_degenerate(P_chol_filtered, F_chol, K_F_chol, v),
            compute_non_degenerate(P_chol_filtered, F_chol, K_F_chol, v),
        )

        a_filtered = pt.specify_shape(a_filtered, (k_states,))
        P_chol_filtered = pt.specify_shape(P_chol_filtered, (k_states, k_states))

        return a_filtered, P_chol_filtered, ll

    def _postprocess_scan_results(self, results, a0, P0, n, k_states) -> list[TensorVariable]:
        """
        Convert the Cholesky factor of the covariance matrix back to the covariance matrix itself.
        """
        results = super()._postprocess_scan_results(
            results=results, a0=a0, P0=P0, n=n, k_states=k_states
        )
        (
            filtered_states,
            predicted_states,
            filtered_covariances_cholesky,
            predicted_covariances_cholesky,
            loglike_obs,
        ) = results

        def square_sequence(L, k, name):
            L = assume(L, lower_triangular=True)
            covariance = pt.specify_shape(L @ L.mT, (n, k, k))
            covariance.name = name
            return covariance

        filtered_covariances = square_sequence(
            filtered_covariances_cholesky, k=k_states, name=FILTER_OUTPUT_NAMES[2]
        )
        predicted_covariances = square_sequence(
            predicted_covariances_cholesky, k=k_states, name=FILTER_OUTPUT_NAMES[3]
        )

        return [
            filtered_states,
            predicted_states,
            filtered_covariances,
            predicted_covariances,
            loglike_obs,
        ]


class UnivariateFilter(BaseFilter):
    """
    The univariate kalman filter, described in [1], section 6.4.2, avoids inversion of the F matrix, as well as two
    matrix multiplications, at the cost of an additional loop. Note that the name doesn't mean there's only one
    observed time series. This is called univariate because it updates the state mean and covariance matrices one
    variable at a time, using an inner-inner loop.

    This is useful when states are perfectly observed, because the F matrix can easily become degenerate in these cases.

    References
    ----------
    .. [1] Durbin, J., and S. J. Koopman. Time Series Analysis by State Space Methods.
            2nd ed, Oxford University Press, 2012.

    """

    def _univariate_inner_filter_step(self, y, Z_row, d_row, sigma_H, nan_flag, a, P):
        v = y - (Z_row.dot(a) + d_row)

        PZT = P.dot(Z_row.T)
        F = Z_row.dot(PZT) + sigma_H

        # If F is zero (implies y is NAN or another degenerate case), then we want:
        # K = 0, a = a, P = P, ll = 0
        # F becomes one there so that no branch divides by zero, which would make the gradient NaN
        # even where the switch discards the value.
        F_zero_flag = pt.or_(pt.eq(F, 0), nan_flag)
        F = pt.switch(F_zero_flag, 1.0, F + self.cov_jitter)
        K = pt.switch(F_zero_flag, 0.0, PZT / F)

        a_filtered = a + K * v
        P_filtered = P - pt.outer(K, K) * F

        ll_inner = pt.switch(F_zero_flag, 0.0, pt.log(F) + v**2 / F)

        return a_filtered, P_filtered, ll_inner

    def kalman_step(self, *args):
        y, a, P, c, d, T, Z, R, H, Q = self.unpack_args(args)

        y_masked, Z_masked, H_masked, d_masked, nan_mask = self.handle_missing_values(y, Z, H, d)

        result = pytensor.scan(
            self._univariate_inner_filter_step,
            sequences=[y_masked, Z_masked, d_masked, pt.diag(H_masked), nan_mask],
            outputs_info=[a, P, None],
            name="univariate_inner_scan",
            return_updates=False,
        )

        a_filtered, P_filtered, ll_inner = result
        a_filtered, P_filtered = a_filtered[-1], P_filtered[-1]

        P_filtered = 0.5 * (P_filtered + P_filtered.mT)
        a_hat, P_hat = self.predict(a=a_filtered, P=P_filtered, c=c, T=T, R=R, Q=Q)

        n_observed = pt.bitwise_not(nan_mask).astype(ll_inner.dtype).sum()
        ll = -0.5 * (n_observed * MVN_CONST + ll_inner.sum())

        return a_filtered, a_hat, P_filtered, P_hat, ll


class ConvergentFilter(StandardFilter):
    """Kalman filter that exploits Riccati convergence to a fixed-gain steady state.

    For a time-invariant system whose Riccati recursion reaches a steady state -- detectability and
    stabilizability are sufficient, which is weaker than stationarity and admits unit-root models such
    as the local level -- the predicted-covariance recursion
    ``P_{t+1|t} = T (P_{t|t-1} - K_t F_t K_t^T) T^T + R Q R^T`` is data-independent and converges to the
    discrete algebraic Riccati equation (DARE) fixed point ``P_star``. Once converged, the Kalman gain
    ``K_t = P_{t|t-1} Z^T F_t^{-1}`` and innovation covariance ``F_t = Z P_{t|t-1} Z^T + H`` are constant
    (``K_star``, ``F_star``) and the filter becomes a linear time-invariant recursion on the predicted
    state ``a_{t|t-1}`` alone. ``ConvergentFilter`` splits the forward pass at the convergence step ``k``:

    - **pre-convergence steps** (``t = 0..k-1``, the "transient"): full Kalman with update + Riccati predict.
    - **post-convergence steps** (``t = k..n-1``, the "tail"): linear recursion on ``a`` with cached
      ``K_star``, ``F_star``, ``log det F_star``. No per-step Cholesky; loss is ``log det F_star + v_t^T F_star^{-1} v_t``
      evaluated via a pre-computed Cholesky of ``F_star`` and a per-step triangular solve.

    Constraints:

    - All model matrices (``c, d, T, Z, R, H, Q``) must be time-invariant. Time-varying inputs raise
      :class:`ValueError`: a constant steady-state gain only exists when the system matrices are
      constant. This is a statement about time-invariance, not stationarity -- a time-invariant model
      whose Riccati recursion never settles within the series simply never triggers the ``until``
      clause. The split is then capped at ``k = n - 1``, and the one remaining tail step is an
      ordinary Kalman step, so the result reduces to :class:`StandardFilter`.
    - ``data`` must contain no missing values. A masked observation changes the effective ``Z_t`` (and
      so ``K_t`` and ``F_t``), breaking the cached-``K_star`` assumption. The statespace core replaces
      ``NaN`` with ``missing_fill_value`` before the filter runs, so both ``NaN`` and that sentinel are
      rejected. :class:`SharedVariable` and :class:`TensorConstant` data are checked at build time.
      Anything but a constant can change afterwards, so it also gets an
      :class:`~pytensor.raise_op.Assert` that fires at runtime.

    Measurement-error-free models (singular or zero ``H``) are fully supported, gradients included.

    Parameters
    ----------
    tol : float, optional
        Convergence tolerance on the Frobenius norm of ``P_{t+1|t} - P_{t|t-1}`` in the pre-convergence
        scan, relative to the norm of ``P_{t+1|t}`` so that convergence does not depend on the units of
        the data. The scan stops the first time the ratio drops below ``tol``. Default 1e-10, or 1e-6
        if ``pytensor.config.floatX`` is float32, where rounding error keeps the ratio above 1e-10.
    use_joseph_form : bool, optional
        Covariance update form for the pre-convergence steps. See :class:`StandardFilter`.
        Default False.
    """

    _MISSING_DATA_MSG = (
        "ConvergentFilter does not support missing data in the observation series. "
        "Use StandardFilter for data with missing values."
    )

    def __init__(
        self,
        time_varying_names: Iterable[str] = (),
        cov_jitter: float | None = None,
        missing_fill_value: float | None = None,
        tol: float | None = None,
        use_joseph_form: bool = False,
    ):
        super().__init__(
            time_varying_names=time_varying_names,
            cov_jitter=cov_jitter,
            missing_fill_value=missing_fill_value,
            use_joseph_form=use_joseph_form,
        )
        if self.seq_names:
            raise ValueError(
                "ConvergentFilter requires time-invariant matrices; got time-varying: "
                f"{sorted(time_varying_names)}. Use StandardFilter instead."
            )
        if tol is None:
            tol = 1e-10 if pytensor.config.floatX.endswith("64") else 1e-6
        self.tol = tol

    def _check_data(self, data):
        """Reject data containing NaN or the missing-value sentinel.

        The statespace core replaces NaN with ``missing_fill_value`` before the filter runs, so the
        sentinel must be rejected alongside NaN. Concrete data (shared/constant) is checked at build
        time. Shared data can be replaced after the build, so it gets the same runtime
        :class:`~pytensor.raise_op.Assert` as fully symbolic data.
        """
        sentinel = self.missing_fill_value
        if isinstance(data, SharedVariable | TensorConstant):
            arr = data.get_value() if isinstance(data, SharedVariable) else data.data
            if np.isnan(arr).any() or (arr == sentinel).any():
                raise ValueError(self._MISSING_DATA_MSG)
        if isinstance(data, TensorConstant):
            return data
        missing = missing_mask(data, sentinel)
        return Assert(self._MISSING_DATA_MSG)(data, pt.all(pt.bitwise_not(missing)))

    def _kalman_step(self, y, a, P, c, d, T, Z, R, H, Q):
        a_filt, P_filt, ll = self.update(
            a=a, P=P, y=y, d=d, Z=Z, H=H, nan_mask=pt.zeros((dim_of(Z, -2),), dtype=bool)
        )
        a_hat, P_hat = self.predict(a=a_filt, P=P_filt, c=c, T=T, R=R, Q=Q)
        return a_filt, a_hat, P_filt, P_hat, ll

    def _pre_convergence_scan(self, data, a0, P0, c, d, T, Z, R, H, Q):
        def body(y, a_prev, P_prev, *params):
            a_filt, a_hat, P_filt, P_hat, ll = self._kalman_step(y, a_prev, P_prev, *params)

            step_norm = pt.sqrt(((P_hat - P_prev) ** 2).sum())
            converged = step_norm < self.tol * pt.sqrt((P_hat**2).sum())

            return (a_filt, a_hat, P_filt, P_hat, ll), until(converged)

        return pytensor.scan(
            body,
            sequences=[data],
            outputs_info=[None, a0, None, P0, None],
            non_sequences=[c, d, T, Z, R, H, Q],
            strict=False,
            return_updates=False,
        )

    def _convergent_forward(self, data, a0, P0, c, d, T, Z, R, H, Q):
        """
        Run the two-phase forward pass.

        Phase 1 stops a standard Kalman scan once the Riccati recursion converges
        (``||P_{t+1|t} - P_{t|t-1}||_F < tol * ||P_{t+1|t}||_F``), fixing the DARE estimate ``P_star``
        at step ``k``. Phase 2 reuses the constants derived from ``P_star`` in a cheaper scan whose step
        is one triangular solve against ``F_chol_star`` plus two matvecs.

        Returns
        -------
        a_filt : TensorVariable
            Filtered states, shape ``(n, m)``.
        a_hat : TensorVariable
            Predicted states, shape ``(n, m)``.
        P_filt : TensorVariable
            Filtered state covariances, shape ``(n, m, m)``. Constant from step ``k`` on.
        P_hat : TensorVariable
            Predicted state covariances, shape ``(n, m, m)``. Constant from step ``k`` on.
        loglike_obs : TensorVariable
            Per-timestep log-likelihood, shape ``(n,)``.
        """
        n = data.shape[0]
        (a_filt_tr, a_hat_tr, P_filt_tr, P_hat_tr, ll_tr) = self._pre_convergence_scan(
            data, a0, P0, c, d, T, Z, R, H, Q
        )

        # Cap the split one step short of the series so the post-convergence tail always has at least
        # one step.
        k = pt.minimum(a_filt_tr.shape[0], n - 1)
        a_star, P_star = a_hat_tr[k - 1], P_hat_tr[k - 1]

        mvn_constant = pt.as_tensor(dim_of(Z, -2)).astype(data.dtype) * MVN_CONST

        # Tail constants from P*, hoisted so the tail scan body carries no Cholesky or solve.
        PZT_star = P_star @ Z.mT
        F_star = Z @ PZT_star + stabilize(H, self.cov_jitter)
        F_chol_star = pt.linalg.cholesky(F_star, lower=True)
        logdet_F_star = 2 * pt.log(pt.diag(F_chol_star)).sum()
        K_star = pt.linalg.cho_solve((F_chol_star, True), PZT_star.mT).mT
        I_KZ_star = pt.eye(dim_of(P_star, -1)) - K_star @ Z
        P_filt_star = quad_form_sym(I_KZ_star, P_star) + quad_form_sym(K_star, H)

        # The constants must be passed as non_sequences. Captured by closure, scan copies the graph that
        # computes them, pre-convergence trajectory included, into every step of the gradient.
        def tail_body(y, a_prev, c, d, T, Z, K_star, F_chol_star, logdet_F_star):
            v = y - (d + Z @ a_prev)
            solved = solve_triangular(F_chol_star, v, lower=True)
            ll = -0.5 * (mvn_constant + logdet_F_star + (solved * solved).sum())
            a_filt = a_prev + K_star @ v
            return a_filt, T @ a_filt + c, ll

        a_filt_fx, a_hat_fx, ll_fx = pytensor.scan(
            tail_body,
            sequences=[data[k:]],
            outputs_info=[None, a_star, None],
            non_sequences=[c, d, T, Z, K_star, F_chol_star, logdet_F_star],
            strict=False,
            return_updates=False,
        )

        # Stitch: in the tail, P_filt and P_hat are constants (broadcast).
        m_shape = (n - k, dim_of(P_star, -1), dim_of(P_star, -1))
        P_filt_fx = pt.broadcast_to(P_filt_star, m_shape)
        P_hat_fx = pt.broadcast_to(P_star, m_shape)

        def cat(a, b):
            return pt.concatenate([a, b], axis=0)

        return (
            cat(a_filt_tr[:k], a_filt_fx),
            cat(a_hat_tr[:k], a_hat_fx),
            cat(P_filt_tr[:k], P_filt_fx),
            cat(P_hat_tr[:k], P_hat_fx),
            cat(ll_tr[:k], ll_fx),
        )

    def build_graph(
        self,
        data,
        a0,
        P0,
        c,
        d,
        T,
        Z,
        R,
        H,
        Q,
    ):
        data = self._check_data(data)
        data, a0, P0, c, d, T, Z, R, H, Q = self.check_params(data, a0, P0, c, d, T, Z, R, H, Q)
        k_states, k_endog = dim_of(a0, 0), dim_of(Z, -2)
        data = pt.specify_shape(data, (data.type.shape[0], k_endog))

        a_filt, a_hat, P_filt, P_hat, ll = self._convergent_forward(
            data, a0, P0, c, d, T, Z, R, H, Q
        )
        return self._assemble_outputs(
            results=(a_filt, a_hat, P_filt, P_hat, ll[..., None]),
            data=data,
            a0=a0,
            P0=P0,
            d=d,
            Z=Z,
            H=H,
            k_states=k_states,
            k_endog=k_endog,
        )
