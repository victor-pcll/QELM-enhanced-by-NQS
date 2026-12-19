"""ED, MPS and NQS engines of the feedback reservoir agree on small chains."""

from __future__ import annotations

import numpy as np
import pytest

from QELM.NQS.qelm.feedback import FeedbackReservoir, encoding_angle
from QELM.NQS.qelm.feedback_engines import (
    EDEngine,
    MPSEngine,
    NQSEngine,
    run_engine,
)


def _inputs(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0, 1, n)


def test_ed_engine_reproduces_the_reservoir_run() -> None:
    reservoir = FeedbackReservoir(n_spins=5, a_in=0.3, hfb=1.5, phi=0.2)
    xs = _inputs(25)
    run = run_engine(EDEngine(reservoir), xs)
    np.testing.assert_allclose(run.features, reservoir.run(xs), atol=1e-12)
    assert run.wall_times.shape == (25,)
    assert np.all(run.wall_times > 0)


def test_mps_cycle_matches_ed() -> None:
    reservoir = FeedbackReservoir(n_spins=6, a_in=0.1, hfb=1.0, phi=0.3)
    rng = np.random.default_rng(1)
    z_prev = rng.uniform(-1, 1, 6)
    theta = float(encoding_angle(0.8, a_in=0.1))
    ed = EDEngine(reservoir).cycle(theta, z_prev)
    mps = MPSEngine(reservoir).cycle(theta, z_prev)
    # 4th-order Trotter with step 0.05: measured error 1e-6.
    np.testing.assert_allclose(mps, ed, atol=1e-5)


def test_mps_trajectory_matches_ed_through_the_feedback_loop() -> None:
    # In the contracting regime the loop does not amplify the Trotter error.
    reservoir = FeedbackReservoir(n_spins=6, a_in=0.1, hfb=1.0)
    xs = _inputs(15)
    ed = run_engine(EDEngine(reservoir), xs).features
    mps = run_engine(MPSEngine(reservoir), xs).features
    np.testing.assert_allclose(mps, ed, atol=1e-5)


def test_mps_rejects_periodic_chains() -> None:
    with pytest.raises(ValueError):
        MPSEngine(FeedbackReservoir(n_spins=4, pbc=True))


def test_nqs_starts_from_the_exact_encoded_state() -> None:
    reservoir = FeedbackReservoir(n_spins=4, hx=0.0, hfb=2.0, a_in=0.5)
    # hx = 0: H_fb is diagonal, Z is conserved; TDVP must keep <Z_i> = cos(theta).
    theta = float(encoding_angle(0.9, a_in=0.5))
    features = NQSEngine(reservoir).cycle(theta, np.full(4, 0.4))
    # measured: 1.5e-6 with the QGT shift 1e-5
    np.testing.assert_allclose(features[:4], np.cos(theta), atol=1e-5)


def test_nqs_full_sum_cycle_follows_ed() -> None:
    reservoir = FeedbackReservoir(n_spins=4, a_in=0.1, hfb=1.0)
    rng = np.random.default_rng(2)
    z_prev = rng.uniform(-1, 1, 4)
    theta = float(encoding_angle(0.8, a_in=0.1))
    ed = EDEngine(reservoir).cycle(theta, z_prev)
    # alpha = 1 is enough on N = 4 (measured error 4.9e-4); N = 8 needs
    # alpha = 4, too slow for a unit test (see benchmarks/compare_ed_mps_nqs.py).
    nqs = NQSEngine(reservoir, alpha=1).cycle(theta, z_prev)
    np.testing.assert_allclose(nqs, ed, atol=2e-3)


def test_state_vectors_share_netket_basis_order() -> None:
    # Infidelities between engines are only meaningful if their vectors are
    # written in the same basis order.
    reservoir = FeedbackReservoir(n_spins=5, a_in=0.3, phi=0.4)
    z_prev = np.random.default_rng(3).uniform(-1, 1, 5)
    theta = float(encoding_angle(0.7, a_in=0.3))
    ed, mps, nqs = EDEngine(reservoir), MPSEngine(reservoir), NQSEngine(reservoir)
    for engine in (ed, mps, nqs):
        engine.cycle(theta, z_prev)
    reference = ed.last_state_vector()
    assert abs(np.vdot(reference, mps.last_state_vector())) ** 2 > 1 - 1e-9
    assert abs(np.vdot(reference, nqs.last_state_vector())) ** 2 > 1 - 1e-3


def test_nqs_exact_sampler_with_separate_measurement_budget() -> None:
    # Independent draws from |psi|^2 for the TDVP (1024 samples) and a larger
    # budget for the measured features. dt = 0.2 keeps the test short.
    reservoir = FeedbackReservoir(n_spins=4, a_in=0.1, hfb=1.0, dt=0.2)
    z_prev = np.random.default_rng(4).uniform(-1, 1, 4)
    theta = float(encoding_angle(0.3, a_in=0.1))
    ed = EDEngine(reservoir).cycle(theta, z_prev)
    engine = NQSEngine(
        reservoir,
        alpha=1,
        n_samples=1024,
        sampler="exact",
        n_meas_samples=16384,
        seed=1,
    )
    nqs = engine.cycle(theta, z_prev)
    assert engine._last.n_samples == 16384
    # shot noise of one feature: sqrt((1 - <Z>^2) / 16384) <= 7.8e-3;
    # measured largest error over 12 features, seeds 0-3: 1.1e-2 to 1.4e-2
    np.testing.assert_allclose(nqs, ed, atol=0.04)


def test_nqs_rejects_unknown_sampler() -> None:
    reservoir = FeedbackReservoir(n_spins=4)
    engine = NQSEngine(reservoir, n_samples=64, sampler="gibbs")
    with pytest.raises(ValueError, match="unknown sampler"):
        engine.cycle(float(encoding_angle(0.5)), np.zeros(4))
