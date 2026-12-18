"""Filtering of the physical TDVP trajectories (issue #36)."""

import logging

import numpy as np
import pytest

from QELM.NQS.dynamics import TDVPSettings
from QELM.NQS.qelm import (
    QELMReservoir,
    RidgeReadout,
    feature_matrix,
    filter_physical,
    physical_mask,
    random_couplings,
    trajectory_errors,
)

# Exact features of 4 inputs and TDVP copies with known per-row errors.
EXACT = np.linspace(-0.9, 0.9, 4 * 6).reshape(4, 6)
OFFSETS = np.array([1e-5, 3e-4, 2e-2, 0.0])
TARGETS = np.arange(4.0)


def _tdvp_with_offsets() -> np.ndarray:
    tdvp = EXACT.copy()
    # One feature per row is off by OFFSETS[r], with alternating sign.
    for r, d in enumerate(OFFSETS):
        tdvp[r, r] += d if r % 2 == 0 else -d
    return tdvp


def test_errors_are_the_largest_absolute_deviation_per_row() -> None:
    errors = trajectory_errors(_tdvp_with_offsets(), EXACT)
    np.testing.assert_allclose(errors, OFFSETS, rtol=1e-9, atol=1e-15)
    np.testing.assert_array_equal(trajectory_errors(EXACT, EXACT), 0.0)


def test_errors_reject_mismatched_shapes() -> None:
    with pytest.raises(ValueError):
        trajectory_errors(EXACT, EXACT[:3])
    with pytest.raises(ValueError):
        trajectory_errors(EXACT[0], EXACT[0])


def test_default_keeps_every_trajectory() -> None:
    tdvp = _tdvp_with_offsets()
    tdvp[2, 0] = np.nan  # even a diverged run
    for eps in (None, np.inf):
        assert physical_mask(tdvp, EXACT, eps).all()
        kept = filter_physical(tdvp, EXACT, TARGETS, eps)
        assert kept.n_kept == 4 and kept.n_discarded == 0
        np.testing.assert_array_equal(kept.targets, TARGETS)


def test_threshold_is_strict_and_keeps_targets_aligned() -> None:
    tdvp = _tdvp_with_offsets()
    kept = filter_physical(tdvp, EXACT, TARGETS, 3e-4)
    # err = 3e-4 is not < 3e-4 (up to float rounding of the offset).
    np.testing.assert_array_equal(kept.mask, trajectory_errors(tdvp, EXACT) < 3e-4)
    kept = filter_physical(tdvp, EXACT, TARGETS, 1e-3)
    np.testing.assert_array_equal(kept.mask, [True, True, False, True])
    np.testing.assert_array_equal(kept.features, tdvp[[0, 1, 3]])
    np.testing.assert_array_equal(kept.targets, TARGETS[[0, 1, 3]])
    # Multi-output targets follow the same rows.
    y2 = np.stack([TARGETS, -TARGETS], axis=1)
    np.testing.assert_array_equal(
        filter_physical(tdvp, EXACT, y2, 1e-3).targets, y2[[0, 1, 3]]
    )


def test_non_finite_trajectory_is_discarded_by_a_finite_threshold() -> None:
    tdvp = EXACT.copy()
    tdvp[1, 2] = np.inf
    tdvp[3, 0] = np.nan
    assert np.isnan(trajectory_errors(tdvp, EXACT)[[1, 3]]).all()
    np.testing.assert_array_equal(
        physical_mask(tdvp, EXACT, 1.0), [True, False, True, False]
    )


def test_invalid_inputs_raise() -> None:
    for eps in (0.0, -1e-3, np.nan):
        with pytest.raises(ValueError):
            physical_mask(EXACT, EXACT, eps)
    with pytest.raises(ValueError):
        filter_physical(EXACT, EXACT, TARGETS[:3], None)
    with pytest.raises(ValueError, match="No TDVP trajectory"):
        filter_physical(_tdvp_with_offsets() + 1.0, EXACT, TARGETS, 1e-3)


def test_summary_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="QELM.NQS.qelm.filtering"):
        kept = filter_physical(
            _tdvp_with_offsets(), EXACT, TARGETS, 1e-3, label="train"
        )
    assert "train: kept 3/4 TDVP trajectories, discarded 1" in caplog.text
    assert kept.summary("train") in caplog.text


# Physics check on the reservoir of the QELM tests (N=4, couplings seed 7).
N = 4
INPUTS = np.linspace(-0.8, 0.8, 5)


@pytest.fixture(scope="module")
def reservoir_features() -> tuple[np.ndarray, np.ndarray]:
    reservoir = QELMReservoir(
        random_couplings(N, seed=7),
        h0=1.0,
        T=1.0,
        n_readouts=5,
        tdvp=TDVPSettings(dt=1e-2, integrator="RK45", diag_shift=1e-6),
    )
    return (
        feature_matrix(reservoir, INPUTS, method="tdvp"),
        feature_matrix(reservoir, INPUTS, method="exact"),
    )


def test_short_time_tdvp_trajectories_are_physical(reservoir_features) -> None:
    """At T=1 TDVP follows ED to ~1e-4: a 1e-3 threshold keeps every input,
    a threshold below the TDVP error discards them, and the readout trained
    on the kept rows is the one trained on all rows."""
    tdvp, exact = reservoir_features
    errors = trajectory_errors(tdvp, exact)
    assert np.all(errors < 2e-4)
    assert np.all(errors > 0)  # TDVP is an approximation, not ED
    y = np.sin(np.pi * INPUTS)
    kept = filter_physical(tdvp, exact, y, 1e-3)
    assert kept.n_kept == INPUTS.size
    w_all = RidgeReadout(lam=1e-6).fit(tdvp, y).weights
    w_kept = RidgeReadout(lam=1e-6).fit(kept.features, kept.targets).weights
    np.testing.assert_array_equal(w_all, w_kept)
    tight = float(np.median(errors))
    mask = physical_mask(tdvp, exact, tight)
    assert 0 < mask.sum() < INPUTS.size
    np.testing.assert_array_equal(mask, errors < tight)
