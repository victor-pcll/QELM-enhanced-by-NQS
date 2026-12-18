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

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import netket as nk
import numpy as np
from numpy.typing import ArrayLike

from QELM.NQS.qelm.feedback import (
    FeedbackReservoir,
    encoding_angle,
    feedback_hamiltonian,
    product_state,
    product_state_rbm,
)

_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


class CycleEngine(Protocol):
    """One cycle of the reservoir: ``(theta, z_prev) -> features``."""

    reservoir: FeedbackReservoir

    def cycle(self, theta: float, z_prev: np.ndarray) -> np.ndarray: ...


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

    def state(self, theta: float, z_prev: np.ndarray) -> np.ndarray:
        """Return ``psi(dt)`` as a vector in NetKet's basis."""
        r = self.reservoir
        H = self._H0 - r.hfb * np.diag(np.asarray(z_prev) @ self._zdiag)
        energies, vectors = np.linalg.eigh(H)
        psi0 = product_state(r.hilbert, theta, r.phi)
        return np.asarray(
            vectors @ (np.exp(-1j * energies * r.dt) * (vectors.conj().T @ psi0))
        )

    def cycle(self, theta: float, z_prev: np.ndarray) -> np.ndarray:
        prob = np.abs(self.state(theta, z_prev)) ** 2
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

    def cycle(self, theta: float, z_prev: np.ndarray) -> np.ndarray:
        import quimb.tensor as qtn

        r = self.reservoir
        n = r.n_spins
        site = np.array(
            [np.cos(theta / 2), np.exp(1j * r.phi) * np.sin(theta / 2)], dtype=complex
        )
        psi0 = qtn.MPS_product_state([site] * n)
        one_site = {i: -r.hx * _X - r.hfb * float(z_prev[i]) * _Z for i in range(n)}
        H = qtn.LocalHam1D(n, H2=-r.J * np.kron(_Z, _Z), H1=one_site)
        tebd = qtn.TEBD(psi0, H, dt=self.trotter_dt, split_opts={"cutoff": self.cutoff})
        tebd.update_to(r.dt, order=4, progbar=False)
        psi = tebd.pt
        self.max_bond = int(psi.max_bond())
        z = [float(np.real(psi.local_expectation(_Z, i))) for i in range(n)]
        zz_op = np.kron(_Z, _Z)
        zz = [float(np.real(psi.local_expectation(zz_op, (i, j)))) for i, j in r.edges]
        return np.array(z + zz)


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
        integrator: ``None`` picks adaptive ``RK45`` for the exact sum and
            fixed-step ``RK4`` with Monte Carlo, where the sampling noise
            makes the adaptive error estimate reject every step.
        diag_shift: QGT shift. ``1e-5`` on N = 8, ``alpha = 4``: ``1e-6``
            makes some cycles diverge (error of order 1 on ``<Z_i>``, 4 of
            60 cycles), ``1e-5`` keeps that cycle within 8e-4 of ED and
            ``1e-4`` biases it by 4e-3.
        seed: Seed of the sampler; the chain seed advances every cycle.
        n_chains: Metropolis chains (Monte Carlo only).
    """

    reservoir: FeedbackReservoir
    alpha: int = 1
    n_samples: int | None = None
    tdvp_dt: float = 1e-2
    integrator: str | None = None
    diag_shift: float = 1e-5
    seed: int = 0
    n_chains: int = 16
    _calls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        r = self.reservoir
        hi = r.hilbert
        sz = nk.operator.spin.sigmaz
        self._z_ops = [sz(hi, i) for i in range(r.n_spins)]
        self._zz_ops = [sz(hi, i) @ sz(hi, j) for i, j in r.edges]

    def _state(self, theta: float) -> nk.vqs.VariationalState:
        r = self.reservoir
        exact = product_state_rbm(r.hilbert, theta, r.phi, alpha=self.alpha)
        if self.n_samples is None:
            return exact
        sampler = nk.sampler.MetropolisLocal(r.hilbert, n_chains=self.n_chains)
        mc = nk.vqs.MCState(
            sampler,
            exact.model,
            n_samples=self.n_samples,
            n_discard_per_chain=max(16, self.n_samples // (4 * self.n_chains)),
            seed=self.seed,
            sampler_seed=self.seed + self._calls,
        )
        mc.parameters = exact.parameters
        return mc

    def _integrator_name(self) -> str:
        if self.integrator is not None:
            return self.integrator
        return "RK45" if self.n_samples is None else "RK4"

    def evolve(self, theta: float, z_prev: np.ndarray) -> nk.vqs.VariationalState:
        """Return the variational state after one cycle."""
        r = self.reservoir
        self._calls += 1
        state = self._state(theta)
        H = feedback_hamiltonian(
            r.hilbert, z_prev, J=r.J, hx=r.hx, hfb=r.hfb, edges=r.edges
        )
        driver = nk.experimental.TDVP(
            H,
            state,
            getattr(nk.experimental.dynamics, self._integrator_name())(dt=self.tdvp_dt),
            qgt=nk.optimizer.qgt.QGTJacobianDense(
                diag_shift=self.diag_shift, holomorphic=True
            ),
            linear_solver=nk.optimizer.solver.svd,
        )
        driver.run(T=r.dt, show_progress=False, tstops=[r.dt])
        return state

    def cycle(self, theta: float, z_prev: np.ndarray) -> np.ndarray:
        state = self.evolve(theta, z_prev)
        if isinstance(state, nk.vqs.MCState):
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
    thetas = encoding_angle(xs, a_in=r.a_in, eps=r.eps)
    z = np.zeros(r.n_spins) if z0 is None else np.asarray(z0, dtype=float).copy()
    features = np.empty((xs.size, r.n_features))
    walls = np.empty(xs.size)
    for k, theta in enumerate(thetas):
        start = time.perf_counter()
        features[k] = engine.cycle(float(theta), z)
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
