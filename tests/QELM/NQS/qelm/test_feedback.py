"""Physics checks of the feedback-driven reservoir (ED reference)."""

from __future__ import annotations

import netket as nk
import numpy as np
import pytest
from scipy.linalg import expm

from QELM.NQS.qelm.feedback import (
    FeedbackReservoir,
    encoding_angle,
    esp_distance,
    feedback_hamiltonian,
    memory_capacity,
    product_state,
    product_state_rbm,
    visible_bias,
)
from QELM.NQS.variational import spin_half_hilbert

N = 6


def _expect(psi: np.ndarray, op: nk.operator.DiscreteOperator) -> float:
    return float(np.vdot(psi, op.to_dense() @ psi).real)


def _inputs(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0, 1, n)


def test_encoding_angle_maps_inputs_inside_the_poles() -> None:
    eps = 0.1
    theta = encoding_angle(np.array([0.0, 0.5, 1.0]), a_in=1.0, eps=eps)
    np.testing.assert_allclose(theta, [eps, np.pi / 2, np.pi - eps])
    weak = encoding_angle(np.array([0.0, 1.0]), a_in=0.1, eps=eps)
    np.testing.assert_allclose(weak - np.pi / 2, [-0.05, 0.05] * np.array(np.pi - 0.2))
    with pytest.raises(ValueError):
        encoding_angle(0.5, a_in=0.0)


def test_product_state_has_the_bloch_vector_of_its_angles() -> None:
    hilbert = spin_half_hilbert(4)
    rng = np.random.default_rng(1)
    theta = rng.uniform(0.2, np.pi - 0.2, 4)
    phi = rng.uniform(0, 2 * np.pi, 4)
    psi = product_state(hilbert, theta, phi)
    assert np.linalg.norm(psi) == pytest.approx(1.0, abs=1e-12)
    for i in range(4):
        x = _expect(psi, nk.operator.spin.sigmax(hilbert, i))
        y = _expect(psi, nk.operator.spin.sigmay(hilbert, i))
        z = _expect(psi, nk.operator.spin.sigmaz(hilbert, i))
        assert z == pytest.approx(np.cos(theta[i]), abs=1e-12)
        assert x == pytest.approx(np.sin(theta[i]) * np.cos(phi[i]), abs=1e-12)
        assert y == pytest.approx(np.sin(theta[i]) * np.sin(phi[i]), abs=1e-12)


@pytest.mark.parametrize("pair_weight", [1.0, 0.0])
def test_analytic_rbm_is_exactly_the_product_state(pair_weight: float) -> None:
    hilbert = spin_half_hilbert(4)
    rng = np.random.default_rng(2)
    theta = rng.uniform(0.2, np.pi - 0.2, 4)
    phi = rng.uniform(0, 2 * np.pi, 4)
    target = product_state(hilbert, theta, phi)
    rbm_vec = np.asarray(
        product_state_rbm(hilbert, theta, phi, pair_weight=pair_weight).to_array()
    )
    rbm_vec = rbm_vec / np.linalg.norm(rbm_vec)
    assert abs(np.vdot(target, rbm_vec)) ** 2 == pytest.approx(1.0, abs=1e-12)


def test_visible_bias_reduces_to_plus_state_at_the_equator() -> None:
    np.testing.assert_allclose(visible_bias(np.pi / 2, 0.0), 0.0, atol=1e-15)
    a = visible_bias(1.0, 0.7)
    ratio = np.exp(-2 * a)
    assert ratio == pytest.approx(np.exp(0.7j) * np.tan(0.5), abs=1e-12)


def test_feedback_hamiltonian_matches_kronecker_construction() -> None:
    hilbert = spin_half_hilbert(3)
    z_prev = np.array([0.3, -0.5, 0.9])
    H = feedback_hamiltonian(hilbert, z_prev, J=0.7, hx=1.3, hfb=2.0).to_dense()
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    Z = np.diag([1.0, -1.0])
    eye = np.eye(2)

    def site(op: np.ndarray, i: int) -> np.ndarray:
        mats = [op if j == i else eye for j in range(3)]
        return np.kron(np.kron(mats[0], mats[1]), mats[2])

    expected = sum(-0.7 * site(Z, i) @ site(Z, i + 1) for i in range(2))
    expected = expected + sum(
        -1.3 * site(X, i) - 2.0 * z_prev[i] * site(Z, i) for i in range(3)
    )
    np.testing.assert_allclose(H, expected, atol=1e-12)
    np.testing.assert_allclose(H, H.conj().T, atol=1e-14)


def test_one_step_equals_the_dense_propagator() -> None:
    reservoir = FeedbackReservoir(n_spins=4, hfb=1.5, dt=0.8, a_in=0.6, phi=0.4)
    z0 = np.array([0.2, -0.4, 0.6, 0.1])
    x = 0.37
    features = reservoir.run([x], z0=z0)[0]
    hilbert = reservoir.hilbert
    H = feedback_hamiltonian(hilbert, z0, J=1.0, hx=1.0, hfb=1.5).to_dense()
    theta = encoding_angle(x, a_in=0.6)
    psi = expm(-1j * 0.8 * H) @ product_state(hilbert, theta, 0.4)
    assert np.linalg.norm(psi) == pytest.approx(1.0, abs=1e-12)
    z = [_expect(psi, nk.operator.spin.sigmaz(hilbert, i)) for i in range(4)]
    zz = [
        _expect(
            psi,
            nk.operator.spin.sigmaz(hilbert, i)
            @ nk.operator.spin.sigmaz(hilbert, i + 1),
        )
        for i in range(3)
    ]
    np.testing.assert_allclose(features, np.concatenate([z, zz]), atol=1e-12)


def test_without_transverse_field_magnetizations_keep_the_encoded_value() -> None:
    # hx = 0: H_fb is diagonal in Z, so <Z_i> = cos(theta_k) whatever the feedback.
    reservoir = FeedbackReservoir(n_spins=4, hx=0.0, hfb=3.0, dt=2.0)
    xs = _inputs(20)
    z = reservoir.run(xs)[:, :4]
    expected = np.cos(encoding_angle(xs))[:, None] * np.ones((1, 4))
    np.testing.assert_allclose(z, expected, atol=1e-12)


def test_without_feedback_the_reservoir_has_no_memory() -> None:
    reservoir = FeedbackReservoir(n_spins=N, hfb=0.0)
    xs = _inputs(1300)
    rng = np.random.default_rng(3)
    # Features depend only on the current input: the initial feedback is irrelevant.
    distance = esp_distance(reservoir, xs[:5], rng.uniform(-1, 1, N), np.zeros(N))
    np.testing.assert_allclose(distance, 0.0, atol=1e-14)
    capacity = memory_capacity(reservoir.run(xs), xs).sum()
    assert capacity < 0.1  # measured: 0.042, finite-sample noise of R^2


def test_feedback_creates_memory() -> None:
    xs = _inputs(1300)
    capacity = memory_capacity(FeedbackReservoir(n_spins=N, hfb=1.0).run(xs), xs)
    assert capacity[0] > 0.15  # measured R^2_1: 0.24
    assert capacity.sum() > 0.4  # measured: 0.57


def test_weak_input_trades_nonlinearity_for_memory() -> None:
    xs = _inputs(1300)
    strong = memory_capacity(FeedbackReservoir(n_spins=N, a_in=1.0).run(xs), xs)
    weak = memory_capacity(FeedbackReservoir(n_spins=N, a_in=0.1).run(xs), xs)
    # measured: 1.05 (weak) against 0.57 (strong); memory also decays slower.
    assert weak.sum() > 1.5 * strong.sum()
    assert weak[4] > 3 * strong[4]


@pytest.mark.parametrize(("a_in", "dt", "hfb"), [(1.0, 1.0, 1.0), (0.1, 1.0, 1.0)])
def test_echo_state_property_in_the_contracting_regime(
    a_in: float, dt: float, hfb: float
) -> None:
    reservoir = FeedbackReservoir(n_spins=N, a_in=a_in, dt=dt, hfb=hfb)
    xs = _inputs(150)
    rng = np.random.default_rng(4)
    for _ in range(4):
        distance = esp_distance(
            reservoir, xs, rng.uniform(-1, 1, N), rng.uniform(-1, 1, N)
        )
        assert distance[-1] < 1e-10


def test_strong_feedback_breaks_the_echo_state_property() -> None:
    # Negative control: with a weak input and h_fb = 4 the feedback map is not
    # contracting, and some initial conditions never merge.
    reservoir = FeedbackReservoir(n_spins=N, a_in=0.1, dt=1.0, hfb=4.0)
    xs = _inputs(150)
    rng = np.random.default_rng(4)
    distances = [
        esp_distance(reservoir, xs, rng.uniform(-1, 1, N), rng.uniform(-1, 1, N))[-1]
        for _ in range(4)
    ]
    assert max(distances) > 1e-2


def test_sampling_noise_is_seeded_and_bounded() -> None:
    reservoir = FeedbackReservoir(n_spins=4)
    xs = _inputs(30)
    a = reservoir.run(xs, noise=1e-2, seed=7)
    b = reservoir.run(xs, noise=1e-2, seed=7)
    np.testing.assert_array_equal(a, b)
    assert np.all(np.abs(a) <= 1.0)
    assert not np.allclose(a, reservoir.run(xs))


def _angle_reservoir(n: int = N, **kwargs: float) -> FeedbackReservoir:
    # Fixed H_0 (hfb = 0); feedback through the angles theta_i = pi/2 + a_in x
    # + a_fb <Z_i>_{k-1}.
    params = {"a_in": 0.1, "a_fb": 0.7, "dt": 1.0} | kwargs
    return FeedbackReservoir(n_spins=n, hfb=0.0, input_encoding="linear", **params)


def test_angle_feedback_step_equals_dense_propagator_of_fixed_h0() -> None:
    reservoir = _angle_reservoir(4, a_fb=0.5, dt=0.8, a_in=0.3)
    z0 = np.array([0.2, -0.4, 0.6, 0.1])
    x = 0.37
    features = reservoir.run([x], z0=z0)[0]
    hilbert = reservoir.hilbert
    H0 = feedback_hamiltonian(hilbert, np.zeros(4), J=1.0, hx=1.0, hfb=0.0).to_dense()
    angles = np.pi / 2 + 0.3 * x + 0.5 * z0
    np.testing.assert_allclose(reservoir.angles(x, z0), angles, atol=1e-15)
    psi = expm(-1j * 0.8 * H0) @ product_state(hilbert, angles, 0.0)
    z = [_expect(psi, nk.operator.spin.sigmaz(hilbert, i)) for i in range(4)]
    np.testing.assert_allclose(features[:4], z, atol=1e-12)


def test_angle_feedback_creates_memory_and_keeps_the_echo_state_property() -> None:
    xs = _inputs(1300)
    reservoir = _angle_reservoir()
    capacity = memory_capacity(reservoir.run(xs), xs).sum()
    assert capacity > 1.2  # measured 1.56 (0.04 with a_fb = 0)
    rng = np.random.default_rng(4)
    distance = esp_distance(reservoir, xs[:30], rng.uniform(-1, 1, N), -np.ones(N))
    assert distance[-1] < 1e-2 * distance[0]  # measured ratio 3.0e-4


def test_angle_feedback_gain_cannot_reach_the_poles() -> None:
    with pytest.raises(ValueError, match="pole"):
        _angle_reservoir(a_fb=1.5)
