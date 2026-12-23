"""Feedback-driven quantum reservoir computing, exact (ED) reference.

The protocol of Kobayashi, Fujii and Yamamoto (PRX Quantum 5, 040325 (2024))
with an angle-encoded product state and a physical Hamiltonian. At every
time step ``k``:

1. **Reset and encode.** The reservoir is re-prepared in the product state

       |psi(x_k)> = prod_i [cos(theta_k / 2) |up> + e^{i phi} sin(theta_k / 2) |down>]

   with ``theta_k = pi / 2 + a_in (pi - 2 eps) (x_k - 1 / 2)`` for an input
   ``x_k`` in ``[0, 1]``. ``a_in = 1`` spans ``[eps, pi - eps]``; a small
   ``a_in`` keeps ``theta`` near ``pi / 2`` (weak input).
2. **Evolve** for a time ``dt`` under the feedback Hamiltonian

       H_fb = -J sum_<ij> Z_i Z_j - h_x sum_i X_i - h_fb sum_i z_{k-1, i} Z_i

   where ``z_{k-1, i} = <Z_i>`` was measured at the previous step.
3. **Measure** ``<Z_i>`` and ``<Z_i Z_{i+1}>``. These are the features of the
   linear readout, and ``<Z_i>`` is fed back into step ``k + 1``.

Only classical numbers cross from one step to the next, so the state is
always pure and no density matrix is needed. The memory of past inputs is
carried by the feedback field alone: with ``h_fb = 0`` the reservoir is a
QELM without memory. The echo state property (ESP) is a property of the
classical map ``z_{k-1} -> z_k``; it is measured by :func:`esp_distance`.

Finite sampling can be modeled by adding Gaussian noise of standard
deviation ``sigma sqrt(1 - <Z_i>^2)`` to the fed-back magnetizations
(``sigma ~ 1 / sqrt(n_samples)``), as in Appendix C of Kobayashi et al.

**Exact RBM of the encoded state.** With NetKet's RBM
``psi(s) = exp(sum_i a_i s_i) prod_j 2 cosh(b_j + sum_i W_ij s_i)`` and
``s = +1`` for ``Z = +1``, the ratio ``psi(-1) / psi(+1) = e^{-2 a_i}`` must
equal ``e^{i phi} tan(theta / 2)``, so

    a_i = -ln(tan(theta / 2)) / 2 - i phi / 2.

The hidden part must be constant over configurations. As in
:func:`QELM.NQS.qelm.initial_states.plus_state_rbm`, hidden unit ``j`` is
connected only to spin ``j`` with weight ``w`` and zero bias, so
``cosh(w s_j) = cosh(w)`` and the state stays exact while the tangent space
holds all pair directions (``W = 0`` freezes TDVP). ``theta`` must stay away
from ``0`` and ``pi``, where ``|a_i|`` diverges and the quantum geometric
tensor collapses.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import netket as nk
import numpy as np
from numpy.typing import ArrayLike

from QELM.NQS.qelm.initial_states import PLUS_PAIR_WEIGHT
from QELM.NQS.qelm.readout import RidgeReadout
from QELM.NQS.variational import rbm, spin_half_hilbert, variational_state

DEFAULT_EPS = 0.1


def encoding_angle(
    x: float | ArrayLike, *, a_in: float = 1.0, eps: float = DEFAULT_EPS
) -> np.ndarray:
    """Return ``theta = pi / 2 + a_in (pi - 2 eps) (x - 1 / 2)``.

    Args:
        x: Input(s) in ``[0, 1]``.
        a_in: Input amplitude in ``(0, 1]``. ``1`` maps ``[0, 1]`` onto
            ``[eps, pi - eps]``.
        eps: Distance kept from the poles ``0`` and ``pi``.

    Returns:
        The polar angle(s), in ``(0, pi)``.

    Raises:
        ValueError: If ``a_in`` or ``eps`` is out of range.
    """
    if not 0 < a_in <= 1:
        raise ValueError(f"a_in must be in (0, 1], got {a_in}.")
    if not 0 < eps < np.pi / 2:
        raise ValueError(f"eps must be in (0, pi/2), got {eps}.")
    return np.pi / 2 + a_in * (np.pi - 2 * eps) * (np.asarray(x, dtype=float) - 0.5)


def _site_angles(n_spins: int, theta: float | ArrayLike) -> np.ndarray:
    angles = np.broadcast_to(np.asarray(theta, dtype=float), (n_spins,))
    if np.any(angles <= 0) or np.any(angles >= np.pi):
        raise ValueError("theta must lie strictly inside (0, pi).")
    return np.array(angles)


def product_state(
    hilbert: nk.hilbert.Spin, theta: float | ArrayLike, phi: float | ArrayLike = 0.0
) -> np.ndarray:
    """Return ``prod_i [cos(theta_i/2) |up> + e^{i phi_i} sin(theta_i/2) |down>]``.

    ``|up>`` is ``s = +1``, the ``Z = +1`` eigenstate of NetKet's ``sigmaz``.
    The amplitudes are read off ``hilbert.all_states()``, so no basis
    ordering is assumed.

    Args:
        hilbert: Spin-1/2 Hilbert space of ``N`` sites.
        theta: Polar angle, scalar or one per site, in ``(0, pi)``.
        phi: Azimuthal angle, scalar or one per site.

    Returns:
        Normalized complex vector of shape ``(2**N,)``.
    """
    n = hilbert.size
    angles = _site_angles(n, theta)
    phases = np.broadcast_to(np.asarray(phi, dtype=float), (n,))
    up = np.cos(angles / 2)
    down = np.exp(1j * phases) * np.sin(angles / 2)
    states = np.asarray(hilbert.all_states())
    return np.prod(np.where(states > 0, up, down), axis=1)


def visible_bias(theta: float | ArrayLike, phi: float | ArrayLike = 0.0) -> np.ndarray:
    """Return the RBM visible bias ``a = -ln(tan(theta/2)) / 2 - i phi / 2``.

    Args:
        theta: Polar angle(s) in ``(0, pi)``.
        phi: Azimuthal angle(s).

    Returns:
        Complex array broadcast from ``theta`` and ``phi``.
    """
    angles = np.asarray(theta, dtype=float)
    if np.any(angles <= 0) or np.any(angles >= np.pi):
        raise ValueError("theta must lie strictly inside (0, pi).")
    return -0.5 * np.log(np.tan(angles / 2)) - 0.5j * np.asarray(phi, dtype=float)


def product_state_rbm(
    hilbert: nk.hilbert.Spin,
    theta: float | ArrayLike,
    phi: float | ArrayLike = 0.0,
    *,
    alpha: int = 1,
    seed: int = 45,
    pair_weight: float = PLUS_PAIR_WEIGHT,
) -> nk.vqs.FullSumState:
    """Return a complex RBM ``FullSumState`` equal to :func:`product_state`.

    No optimization or sampling: the visible bias is set by
    :func:`visible_bias`, hidden biases are zero and hidden unit ``j`` is
    connected only to spin ``j mod N``, with weight ``pair_weight / (m + 1)``
    for its copy ``m = j // N`` (see the module docstring). Distinct weights
    matter for ``alpha > 1``: on N = 8, one cycle at ``alpha = 4`` reaches an
    infidelity of 8e-5 with them, while identical copies make the QGT
    singular and the adaptive integrator crawl.

    Args:
        hilbert: Spin-1/2 Hilbert space of ``N`` sites.
        theta: Polar angle, scalar or one per site, in ``(0, pi)``.
        phi: Azimuthal angle, scalar or one per site.
        alpha: Hidden-unit density.
        seed: Seed of NetKet's initialization; every parameter is overwritten.
        pair_weight: ``w``; ``0`` is the singular point of the manifold.

    Returns:
        The variational state, summed exactly over the ``2**N`` configurations.
    """
    n = hilbert.size
    angles = _site_angles(n, theta)
    phases = np.broadcast_to(np.asarray(phi, dtype=float), (n,))
    state = variational_state(hilbert, rbm(alpha=alpha), seed=seed)
    assert isinstance(state, nk.vqs.FullSumState)
    params = state.parameters
    dtype = params["Dense"]["kernel"].dtype
    n_hidden = int(np.asarray(params["Dense"]["bias"]).size)
    kernel = np.zeros((n, n_hidden))
    units = np.arange(n_hidden)
    # Unit j sits on spin j mod N; copy m = j // N gets weight w / (m + 1) so
    # that no two hidden units are identical (identical units make the QGT
    # singular and the TDVP flow keeps them identical).
    kernel[units % n, units] = pair_weight / (1 + units // n)
    state.parameters = {
        "Dense": {
            "bias": jnp.zeros_like(params["Dense"]["bias"]),
            "kernel": jnp.asarray(kernel, dtype=dtype),
        },
        "visible_bias": jnp.asarray(visible_bias(angles, phases), dtype=dtype),
    }
    return state


def chain_edges(n_spins: int, *, pbc: bool = False) -> list[tuple[int, int]]:
    """Return the nearest-neighbour bonds of a chain of ``n_spins`` sites."""
    edges = [(i, i + 1) for i in range(n_spins - 1)]
    if pbc and n_spins > 2:
        edges.append((n_spins - 1, 0))
    return edges


def feedback_hamiltonian(
    hilbert: nk.hilbert.Spin,
    z_prev: ArrayLike,
    *,
    J: float = 1.0,
    hx: float = 1.0,
    hfb: float = 1.0,
    edges: list[tuple[int, int]] | None = None,
) -> nk.operator.DiscreteOperator:
    """Return ``H_fb = -J sum_<ij> Z_i Z_j - hx sum_i X_i - hfb sum_i z_i Z_i``.

    Args:
        hilbert: Spin-1/2 Hilbert space of ``N`` sites.
        z_prev: The ``N`` fed-back magnetizations ``<Z_i>_{k-1}``.
        J: Ising coupling (``J > 0`` is ferromagnetic here).
        hx: Transverse field.
        hfb: Feedback strength.
        edges: Bonds ``(i, j)``; an open chain by default.

    Returns:
        The NetKet operator, Hermitian and real.
    """
    n = hilbert.size
    z = np.asarray(z_prev, dtype=float)
    if z.shape != (n,):
        raise ValueError(f"z_prev has shape {z.shape}, expected {(n,)}.")
    bonds = chain_edges(n) if edges is None else edges
    sz = nk.operator.spin.sigmaz
    sx = nk.operator.spin.sigmax
    H: nk.operator.DiscreteOperator = nk.operator.LocalOperator(hilbert, dtype=float)
    for i, j in bonds:
        H = H - J * sz(hilbert, i) @ sz(hilbert, j)
    for i in range(n):
        H = H - hx * sx(hilbert, i) - hfb * float(z[i]) * sz(hilbert, i)
    return H


@dataclass(frozen=True)
class FeedbackReservoir:
    """Feedback-driven reservoir on a spin chain, evolved exactly.

    Attributes:
        n_spins: Number of spins ``N`` (ED: keep ``N <= 12``).
        J: Ising coupling.
        hx: Transverse field.
        hfb: Feedback strength; ``0`` removes all memory.
        dt: Evolution time per step.
        a_in: Input amplitude, see :func:`encoding_angle`.
        phi: Azimuthal angle of the encoded state.
        eps: Distance of ``theta`` from the poles.
        pbc: Periodic chain.
        a_fb: Feedback gain in the encoding angle: site ``i`` is prepared at
            ``theta_i = theta(x_k) + a_fb <Z_i>_{k-1}`` (see :meth:`angles`).
            With ``hfb = 0`` the Hamiltonian is the same at every step, and
            the memory enters only through the initial state.
        input_encoding: ``"centered"`` uses :func:`encoding_angle`;
            ``"linear"`` uses ``theta(x) = pi / 2 + a_in x``.
    """

    n_spins: int = 8
    J: float = 1.0
    hx: float = 1.0
    hfb: float = 1.0
    dt: float = 1.0
    a_in: float = 1.0
    phi: float = 0.0
    eps: float = DEFAULT_EPS
    pbc: bool = False
    a_fb: float = 0.0
    input_encoding: str = "centered"

    def __post_init__(self) -> None:
        if self.n_spins < 2:
            raise ValueError(f"n_spins must be >= 2, got {self.n_spins}.")
        if self.dt <= 0:
            raise ValueError(f"dt must be > 0, got {self.dt}.")
        if self.input_encoding == "centered":
            encoding_angle(0.5, a_in=self.a_in, eps=self.eps)
        elif self.input_encoding != "linear":
            raise ValueError(f"unknown input_encoding {self.input_encoding!r}")
        # worst case of |theta - pi/2| over x in [0, 1] and |z| <= 1
        reach = abs(self.a_fb) + (
            abs(self.a_in) if self.input_encoding == "linear" else 0.0
        )
        if self.input_encoding == "centered":
            reach += self.a_in * (np.pi - 2 * self.eps) / 2
        if reach >= np.pi / 2:
            raise ValueError(
                "a_in and a_fb can push theta to a pole: keep "
                "|theta - pi/2| < pi/2 for all inputs and feedbacks."
            )

    def input_angle(self, x: float | ArrayLike) -> np.ndarray:
        """Return ``theta(x)`` without feedback."""
        if self.input_encoding == "linear":
            return np.pi / 2 + self.a_in * np.asarray(x, dtype=float)
        return encoding_angle(x, a_in=self.a_in, eps=self.eps)

    def angles(self, x: float, z_prev: ArrayLike) -> np.ndarray:
        """Return the ``N`` preparation angles ``theta(x) + a_fb z_prev``."""
        z = np.asarray(z_prev, dtype=float)
        return np.asarray(self.input_angle(x) + self.a_fb * z, dtype=float)

    @property
    def hilbert(self) -> nk.hilbert.Spin:
        return spin_half_hilbert(self.n_spins)

    @property
    def edges(self) -> list[tuple[int, int]]:
        return chain_edges(self.n_spins, pbc=self.pbc)

    @property
    def n_features(self) -> int:
        return self.n_spins + len(self.edges)

    def z_diagonals(self) -> np.ndarray:
        """Return ``(N, 2**N)``: the diagonal of each ``Z_i`` in NetKet's basis."""
        return np.asarray(self.hilbert.all_states(), dtype=float).T

    def static_hamiltonian(self) -> np.ndarray:
        """Return the dense ``H_fb`` at ``z_prev = 0``."""
        H = feedback_hamiltonian(
            self.hilbert,
            np.zeros(self.n_spins),
            J=self.J,
            hx=self.hx,
            hfb=0.0,
            edges=self.edges,
        )
        return np.asarray(H.to_dense())

    def run(
        self,
        inputs: ArrayLike,
        *,
        z0: ArrayLike | None = None,
        noise: float = 0.0,
        seed: int = 0,
    ) -> np.ndarray:
        """Drive the reservoir with ``inputs`` and return the features.

        Args:
            inputs: Sequence ``x_1..x_K`` in ``[0, 1]``.
            z0: Magnetizations fed back at the first step (zeros by default).
            noise: ``sigma`` of the sampling noise on the measured features;
                ``0`` gives exact expectation values.
            seed: NumPy seed of the noise.

        Returns:
            Array ``(K, n_features)``: ``<Z_i>`` for ``i < N``, then
            ``<Z_i Z_j>`` on each bond. The (noisy) ``<Z_i>`` are fed back.
        """
        xs = np.asarray(inputs, dtype=float).ravel()
        n = self.n_spins
        z = np.zeros(n) if z0 is None else np.asarray(z0, dtype=float).copy()
        if z.shape != (n,):
            raise ValueError(f"z0 has shape {z.shape}, expected {(n,)}.")
        if noise < 0:
            raise ValueError(f"noise must be >= 0, got {noise}.")
        rng = np.random.default_rng(seed)
        H0 = self.static_hamiltonian()
        zdiag = self.z_diagonals()
        bonds = np.array(self.edges)
        zz_diag = zdiag[bonds[:, 0]] * zdiag[bonds[:, 1]]
        hilbert = self.hilbert
        features = np.empty((xs.size, self.n_features))
        fixed = self.hfb == 0  # H_0 alone: diagonalize once
        if fixed:
            energies, vectors = np.linalg.eigh(H0)
        for k, x in enumerate(xs):
            if not fixed:
                energies, vectors = np.linalg.eigh(H0 - self.hfb * np.diag(z @ zdiag))
            psi0 = product_state(hilbert, self.angles(x, z), self.phi)
            psi = vectors @ (
                np.exp(-1j * energies * self.dt) * (vectors.conj().T @ psi0)
            )
            prob = np.abs(psi) ** 2
            z = zdiag @ prob
            zz = zz_diag @ prob
            if noise > 0:
                z = np.clip(z + rng.normal(0, noise, n) * np.sqrt(1 - z**2), -1, 1)
                zz = np.clip(
                    zz + rng.normal(0, noise, zz.size) * np.sqrt(1 - zz**2), -1, 1
                )
            features[k, :n] = z
            features[k, n:] = zz
        return features


def esp_distance(
    reservoir: FeedbackReservoir,
    inputs: ArrayLike,
    z0_a: ArrayLike,
    z0_b: ArrayLike,
) -> np.ndarray:
    """Return ``||z_k^a - z_k^b||`` for two runs that differ only by ``z0``.

    The echo state property holds when the distance goes to zero: the state
    forgets its initial condition and depends on the inputs alone.

    Args:
        reservoir: The reservoir.
        inputs: Common input sequence.
        z0_a: First initial feedback.
        z0_b: Second initial feedback.

    Returns:
        Array of shape ``(K,)``.
    """
    n = reservoir.n_spins
    za = reservoir.run(inputs, z0=z0_a)[:, :n]
    zb = reservoir.run(inputs, z0=z0_b)[:, :n]
    return np.asarray(np.linalg.norm(za - zb, axis=1))


def memory_capacity(
    features: ArrayLike,
    inputs: ArrayLike,
    *,
    washout: int = 200,
    n_train: int = 700,
    max_delay: int = 20,
    lam: float = 1e-8,
) -> np.ndarray:
    """Return the short-term memory ``R^2_d`` for delays ``d = 1..max_delay``.

    For each delay a :class:`RidgeReadout` is trained to output ``x_{k-d}``
    on steps ``[washout, washout + n_train)`` and scored on the rest by the
    squared correlation ``R^2_d``. The capacity is ``sum_d R^2_d``.

    Args:
        features: Array ``(K, n_features)`` from :meth:`FeedbackReservoir.run`.
        inputs: The ``K`` inputs.
        washout: Steps discarded first; must be ``>= max_delay``.
        n_train: Training steps.
        max_delay: Largest delay.
        lam: Ridge penalty.

    Returns:
        Array ``(max_delay,)`` of ``R^2_d`` in ``[0, 1]``.
    """
    F = np.asarray(features, dtype=float)
    xs = np.asarray(inputs, dtype=float).ravel()
    K = xs.size
    if F.shape[0] != K:
        raise ValueError(f"features have {F.shape[0]} rows, inputs {K}.")
    if washout < max_delay or washout + n_train >= K:
        raise ValueError("Need max_delay <= washout and washout + n_train < K.")
    train = slice(washout, washout + n_train)
    test = slice(washout + n_train, K)
    r2 = np.empty(max_delay)
    for d in range(1, max_delay + 1):
        target = np.roll(xs, d)
        readout = RidgeReadout(lam=lam).fit(F[train], target[train])
        prediction = readout.predict(F[test])
        r2[d - 1] = np.corrcoef(prediction, target[test])[0, 1] ** 2
    return r2


__all__ = [
    "DEFAULT_EPS",
    "FeedbackReservoir",
    "chain_edges",
    "encoding_angle",
    "esp_distance",
    "feedback_hamiltonian",
    "memory_capacity",
    "product_state",
    "product_state_rbm",
    "visible_bias",
]
