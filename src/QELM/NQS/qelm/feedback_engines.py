"""Three engines for one cycle of the feedback reservoir: ED, MPS and NQS.

A cycle maps ``(theta_k, z_{k-1})`` to the features ``(<Z_i>, <Z_i Z_{i+1}>)``
after an evolution of ``dt`` under ``H_fb(z_{k-1})`` from the encoded product
state (see :mod:`QELM.NQS.qelm.feedback`). The three engines run the same
cycle so that their trajectories can be compared step by step:

- :class:`EDEngine`: exact diagonalization, the reference (``N <= 12``).
- :class:`MPSEngine`: TEBD on a matrix product state with quimb (4th-order
  Trotter, singular values below ``cutoff`` dropped). Exact in the limit
  ``trotter_dt -> 0``, ``cutoff -> 0``; cheap in 1D at short times.
- :class:`NQSEngine`: the analytic RBM of the encoded state
  (:func:`~QELM.NQS.qelm.feedback.product_state_rbm`) evolved by TDVP with
  NetKet, measured exactly (``n_samples=None``, sum over ``2**N``
  configurations) or by Metropolis sampling (``n_samples`` samples), the
  case that scales to large ``N``.

:func:`run_engine` drives any engine through an input sequence, feeding the
measured ``<Z_i>`` back, and records the wall time of every cycle.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import netket as nk
import numpy as np
from numpy.typing import ArrayLike

from QELM.NQS.qelm.feedback import (
    FeedbackReservoir,
    feedback_hamiltonian,
    product_state,
    product_state_rbm,
)

_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


class CycleEngine(Protocol):
    """One cycle of the reservoir: ``(theta, z_prev) -> features``."""

    reservoir: FeedbackReservoir

    def cycle(self, theta: float | np.ndarray, z_prev: np.ndarray) -> np.ndarray: ...


@dataclass
class EDEngine:
    """Exact cycle by diagonalization of the dense ``H_fb``."""

    reservoir: FeedbackReservoir

    def __post_init__(self) -> None:
        r = self.reservoir
        self._H0 = r.static_hamiltonian()
        self._zdiag = r.z_diagonals()
        bonds = np.array(r.edges)
        self._zz = self._zdiag[bonds[:, 0]] * self._zdiag[bonds[:, 1]]

    def state(self, theta: float | np.ndarray, z_prev: np.ndarray) -> np.ndarray:
        """Return ``psi(dt)`` as a vector in NetKet's basis."""
        r = self.reservoir
        if r.hfb == 0:  # fixed H_0: diagonalize once
            if not hasattr(self, "_eig0"):
                self._eig0 = np.linalg.eigh(self._H0)
            energies, vectors = self._eig0
        else:
            H = self._H0 - r.hfb * np.diag(np.asarray(z_prev) @ self._zdiag)
            energies, vectors = np.linalg.eigh(H)
        psi0 = product_state(r.hilbert, theta, r.phi)
        return np.asarray(
            vectors @ (np.exp(-1j * energies * r.dt) * (vectors.conj().T @ psi0))
        )

    def last_state_vector(self) -> np.ndarray:
        """Return ``psi(dt)`` of the last cycle."""
        return self._last

    def cycle(self, theta: float | np.ndarray, z_prev: np.ndarray) -> np.ndarray:
        self._last = self.state(theta, z_prev)
        prob = np.abs(self._last) ** 2
        return np.concatenate([self._zdiag @ prob, self._zz @ prob])


@dataclass
class MPSEngine:
    """TEBD cycle on a matrix product state (quimb).

    Attributes:
        reservoir: The reservoir; only open chains are supported.
        trotter_dt: TEBD time step (4th-order Trotter-Suzuki).
        cutoff: Singular-value cutoff of the bond truncation.
        max_bond: Largest bond dimension seen in the last cycle.
    """

    reservoir: FeedbackReservoir
    trotter_dt: float = 0.05
    cutoff: float = 1e-12
    max_bond: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        if self.reservoir.pbc:
            raise ValueError("MPSEngine supports open chains only.")

    def cycle(self, theta: float | np.ndarray, z_prev: np.ndarray) -> np.ndarray:
        import quimb.tensor as qtn

        r = self.reservoir
        n = r.n_spins
        angles = np.broadcast_to(np.asarray(theta, dtype=float), (n,))
        sites = [
            np.array([np.cos(t / 2), np.exp(1j * r.phi) * np.sin(t / 2)], dtype=complex)
            for t in angles
        ]
        psi0 = qtn.MPS_product_state(sites)
        one_site = {i: -r.hx * _X - r.hfb * float(z_prev[i]) * _Z for i in range(n)}
        H = qtn.LocalHam1D(n, H2=-r.J * np.kron(_Z, _Z), H1=one_site)
        tebd = qtn.TEBD(psi0, H, dt=self.trotter_dt, split_opts={"cutoff": self.cutoff})
        tebd.update_to(r.dt, order=4, progbar=False)
        psi = tebd.pt
        self._last = psi
        self.max_bond = int(psi.max_bond())
        z = [float(np.real(psi.local_expectation(_Z, i))) for i in range(n)]
        zz_op = np.kron(_Z, _Z)
        zz = [float(np.real(psi.local_expectation(zz_op, (i, j)))) for i, j in r.edges]
        return np.array(z + zz)

    def last_state_vector(self) -> np.ndarray:
        """Return ``psi(dt)`` of the last cycle in NetKet's basis (small ``N``)."""
        return _mps_vector(self._last)


def _mps_vector(psi: Any) -> np.ndarray:
    # quimb and NetKet share the order: site 0 is the most significant digit
    # and basis state 0 is Z = +1 (NetKet's all_states() starts at s = +1).
    vec = np.asarray(psi.to_dense(), dtype=complex).ravel()
    return vec / np.linalg.norm(vec)


def taylor_roots(order: int) -> np.ndarray:
    """Return the roots ``r_k`` of ``sum_{j <= order} x^j / j!``.

    ``prod_k (1 - x / r_k)`` is the Taylor polynomial of ``exp(x)`` of degree
    ``order``, so with ``x = -i dt H`` the product of the factors
    ``1 + i dt H / r_k`` approximates ``exp(-i dt H)`` with a local error
    ``O(dt^(order + 1))``.
    """
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}.")
    coeffs = [1 / math.factorial(j) for j in range(order + 1)]
    return np.asarray(np.polynomial.polynomial.polyroots(coeffs), dtype=complex)


@dataclass
class NQSEngine:
    """TDVP cycle on the analytic RBM of the encoded state (NetKet).

    Attributes:
        reservoir: The reservoir.
        alpha: Hidden-unit density of the RBM.
        n_samples: ``None`` sums exactly over the ``2**N`` configurations
            (no sampling noise, only the variational error); an integer uses
            Metropolis sampling with that many samples for the TDVP and for
            the measured features.
        tdvp_dt: Time step of the integrator (initial step for RK45).
        integrator: NetKet Runge-Kutta scheme. Fixed-step ``RK4`` with
            ``tdvp_dt = 0.01`` by default. Measured on N = 8, ``alpha = 4``, 20
            cycles of the feedback loop: MSE_Z against ED 3.2e-6 (median) in
            7.9 s per cycle, as accurate as adaptive ``RK45`` (3.5e-6, 13 s);
            ``tdvp_dt = 0.02`` is 2x faster but 10x less accurate on
            ``<Z_i>`` (median 3.9e-5, max 7.8e-4 over 100 cycles), and with
            Monte Carlo the adaptive error estimate rejects every step.
        solver: ``"cholesky"`` (default; the shifted QGT is positive
            definite, about 2.5x faster than the SVD at equal accuracy) or ``"svd"``.
        diag_shift: QGT shift. ``1e-5`` on N = 8, ``alpha = 4``: ``1e-6``
            makes some cycles diverge (error of order 1 on ``<Z_i>``, 4 of
            60 cycles), ``1e-5`` keeps that cycle within 8e-4 of ED and
            ``1e-4`` biases it by 4e-3.
        seed: Seed of the sampler; the chain seed advances every cycle.
        n_chains: Metropolis chains (Monte Carlo only). On a GPU, use many
            chains (thousands) with few samples each.
        sampler: ``"metropolis"`` (local Metropolis, scales to any ``N``) or
            ``"exact"`` (independent draws from ``|psi|^2`` by enumeration,
            small ``N`` only): the noise floor of an ideal, uncorrelated
            sampler.
        chunk_size: Samples per forward pass (bounds memory for large
            ``n_samples``); ``None`` evaluates all at once.
        n_meas_samples: Samples for the measured features at ``t = dt``;
            ``None`` uses ``n_samples``. Measuring is much cheaper than a TDVP
            step, so it can take a larger budget.
        tdvp: ``"standard"`` (shifted QGT, ``diag_shift``, ``solver``),
            ``"projected"`` (see ``proj_dt``) or ``"schmitt"`` (Monte Carlo
            only): eigendecomposition of the QGT
            with each eigenmode of the force damped by
            ``1 / (1 + (snr_atol / SNR_k)^6)`` and by the smooth cutoff
            ``rcond_smooth`` on small eigenvalues (Schmitt & Heyl,
            PRL 125, 100503 (2020)).
        snr_atol: SNR threshold of the ``"schmitt"`` regularization.
        rcond_smooth: Relative eigenvalue cutoff of ``"schmitt"``.
        proj_dt: ``tdvp="projected"`` is projected t-VMC (Sinibaldi et al.,
            Quantum 7, 1131 (2023)): ``exp(-i H proj_dt)`` is written as the
            product of the ``proj_order`` factors ``1 + i proj_dt H / r_k``,
            with ``r_k`` the roots of the degree-``proj_order`` Taylor
            polynomial of ``exp``, and each factor is applied by minimizing
            the infidelity to ``(1 + i proj_dt H / r_k) |psi_old>`` with
            ``proj_iters`` natural-gradient steps (learning rate ``proj_lr``,
            shift ``proj_shift``). No QGT inversion enters the equation of
            motion; it only preconditions the optimizer. On N = 8 the
            discretization alone costs an infidelity of 5e-3 at order 4 and
            7e-6 at order 6 (``proj_dt = 0.1``).
        proj_order, proj_iters, proj_lr, proj_shift: See ``proj_dt``.
    """

    reservoir: FeedbackReservoir
    alpha: int = 1
    n_samples: int | None = None
    tdvp_dt: float = 1e-2
    integrator: str = "RK4"
    solver: str = "cholesky"
    diag_shift: float = 1e-5
    seed: int = 0
    n_chains: int = 16
    sampler: str = "metropolis"
    chunk_size: int | None = None
    n_meas_samples: int | None = None
    tdvp: str = "standard"
    snr_atol: float = 1.0
    rcond_smooth: float = 1e-8
    proj_dt: float = 0.1
    proj_order: int = 6
    proj_iters: int = 30
    proj_lr: float = 0.5
    proj_shift: float = 1e-4
    _calls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        r = self.reservoir
        hi = r.hilbert
        sz = nk.operator.spin.sigmaz
        self._z_ops = [sz(hi, i) for i in range(r.n_spins)]
        self._zz_ops = [sz(hi, i) @ sz(hi, j) for i, j in r.edges]

    def _state(self, theta: float | np.ndarray) -> nk.vqs.VariationalState:
        r = self.reservoir
        exact = product_state_rbm(r.hilbert, theta, r.phi, alpha=self.alpha)
        if self.n_samples is None:
            return exact
        if self.sampler == "metropolis":
            sampler = nk.sampler.MetropolisLocal(r.hilbert, n_chains=self.n_chains)
            discard = max(16, self.n_samples // (4 * self.n_chains))
        elif self.sampler == "exact":
            sampler = nk.sampler.ExactSampler(r.hilbert)
            discard = 0
        else:
            raise ValueError(f"unknown sampler {self.sampler!r}")
        mc = nk.vqs.MCState(
            sampler,
            exact.model,
            n_samples=self.n_samples,
            n_discard_per_chain=discard,
            chunk_size=self.chunk_size,
            seed=self.seed,
            sampler_seed=self.seed + self._calls,
        )
        mc.parameters = exact.parameters
        return mc

    def evolve(
        self, theta: float | np.ndarray, z_prev: np.ndarray
    ) -> nk.vqs.VariationalState:
        """Return the variational state after one cycle."""
        r = self.reservoir
        self._calls += 1
        state = self._state(theta)
        if self.tdvp == "projected":
            self._evolve_projected(state, z_prev)
            self._last = state
            return state
        H = feedback_hamiltonian(
            r.hilbert, z_prev, J=r.J, hx=r.hx, hfb=r.hfb, edges=r.edges
        ).to_jax_operator()  # jax-native connected elements: ~1.5x faster
        integrator = getattr(nk.experimental.dynamics, self.integrator)(dt=self.tdvp_dt)
        driver: nk.experimental.driver.TDVP | nk.experimental.driver.TDVPSchmitt
        if self.tdvp == "schmitt":
            if not isinstance(state, nk.vqs.MCState):
                raise ValueError("tdvp='schmitt' needs Monte Carlo (n_samples).")
            driver = nk.experimental.driver.TDVPSchmitt(
                H,
                state,
                integrator,
                holomorphic=True,
                diag_shift=self.diag_shift,
                rcond_smooth=self.rcond_smooth,
                snr_atol=self.snr_atol,
            )
        elif self.tdvp == "standard":
            driver = nk.experimental.TDVP(
                H,
                state,
                integrator,
                qgt=nk.optimizer.qgt.QGTJacobianDense(
                    diag_shift=self.diag_shift, holomorphic=True
                ),
                linear_solver=getattr(nk.optimizer.solver, self.solver),
            )
        else:
            raise ValueError(f"unknown tdvp {self.tdvp!r}")
        driver.run(T=r.dt, show_progress=False, tstops=[r.dt])
        self._last = state
        return state

    def _evolve_projected(
        self, state: nk.vqs.VariationalState, z_prev: np.ndarray
    ) -> None:
        r = self.reservoir
        H = feedback_hamiltonian(
            r.hilbert, z_prev, J=r.J, hx=r.hx, hfb=r.hfb, edges=r.edges
        )
        one = nk.operator.LocalOperator(r.hilbert, constant=1.0, dtype=complex)
        coeffs = taylor_roots(self.proj_order)
        n_steps = int(round(r.dt / self.proj_dt))
        if not np.isclose(n_steps * self.proj_dt, r.dt):
            raise ValueError("proj_dt must divide the cycle duration dt.")
        for step in range(n_steps):
            for k, root in enumerate(coeffs):
                factor = one + (1j * self.proj_dt / root) * H
                target = self._frozen_copy(state, step * len(coeffs) + k)
                driver = nk.driver.Infidelity_SR(
                    target,
                    nk.optimizer.Sgd(self.proj_lr),
                    operator=factor,
                    diag_shift=self.proj_shift,
                    variational_state=state,
                    use_ntk=False,
                )
                driver.run(self.proj_iters, show_progress=False)

    def _frozen_copy(
        self, state: nk.vqs.VariationalState, index: int
    ) -> nk.vqs.VariationalState:
        if isinstance(state, nk.vqs.MCState):
            copy = nk.vqs.MCState(
                state.sampler,
                state.model,
                n_samples=state.n_samples,
                seed=self.seed + index,
                sampler_seed=self.seed + 7919 * self._calls + index,
            )
        else:
            copy = nk.vqs.FullSumState(state.hilbert, state.model)
        copy.parameters = state.parameters
        return copy

    def last_state_vector(self) -> np.ndarray:
        """Return the normalized ``psi(dt)`` of the last cycle (small ``N``)."""
        vec = np.array(self._last.to_array(), dtype=complex)
        return vec / np.linalg.norm(vec)

    def cycle(self, theta: float | np.ndarray, z_prev: np.ndarray) -> np.ndarray:
        state = self.evolve(theta, z_prev)
        if isinstance(state, nk.vqs.MCState):
            if self.n_meas_samples is not None:
                state.n_samples = self.n_meas_samples
            state.reset()  # fresh samples at t = dt
        values = [
            float(np.real(state.expect(op).mean)) for op in self._z_ops + self._zz_ops
        ]
        return np.array(values)


@dataclass(frozen=True)
class EngineRun:
    """Features and wall times of a run.

    Attributes:
        features: ``(K, n_features)``, as :meth:`FeedbackReservoir.run`.
        wall_times: Seconds per cycle, shape ``(K,)``.
    """

    features: np.ndarray
    wall_times: np.ndarray


def run_engine(
    engine: CycleEngine,
    inputs: ArrayLike,
    *,
    z0: ArrayLike | None = None,
    progress: Any = None,
) -> EngineRun:
    """Drive ``engine`` through ``inputs``, feeding back its own ``<Z_i>``.

    Args:
        engine: An ED, MPS or NQS engine.
        inputs: Sequence ``x_1..x_K`` in ``[0, 1]``.
        z0: Initial feedback (zeros by default).
        progress: Optional callable ``progress(k, K)`` called after each cycle.

    Returns:
        The features and the wall time of each cycle.
    """
    r = engine.reservoir
    xs = np.asarray(inputs, dtype=float).ravel()
    z = np.zeros(r.n_spins) if z0 is None else np.asarray(z0, dtype=float).copy()
    features = np.empty((xs.size, r.n_features))
    walls = np.empty(xs.size)
    for k, x in enumerate(xs):
        start = time.perf_counter()
        theta = r.angles(x, z)  # one angle per site; equal when a_fb = 0
        features[k] = engine.cycle(theta if r.a_fb else float(theta[0]), z)
        walls[k] = time.perf_counter() - start
        z = np.clip(features[k, : r.n_spins], -1.0, 1.0)
        if progress is not None:
            progress(k, xs.size)
    return EngineRun(features=features, wall_times=walls)


__all__ = [
    "CycleEngine",
    "EDEngine",
    "EngineRun",
    "MPSEngine",
    "NQSEngine",
    "run_engine",
]
