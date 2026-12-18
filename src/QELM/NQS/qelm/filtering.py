"""Keep only the physical TDVP trajectories (issue #36).

TDVP is an approximation: for some inputs ``x`` the variational
trajectory can drift away from the exact (ED) dynamics. To measure the
QELM on valid quantum states only, an input is kept when its TDVP
features stay close to the exact ones over the whole readout schedule:

    err(x) = max_k |F_tdvp[x, k] - F_exact[x, k]|,   kept  <=>  err(x) < epsilon

The features are expectation values ``<Z_i>(t_k)`` in ``[-1, 1]``, so
``err`` is an absolute error on a Pauli expectation value and ``epsilon``
has the same units. The comparison is strict, as stated in the issue.
``epsilon = None`` (the default) or ``inf`` keeps every trajectory, so the
filter changes nothing unless it is asked for. A trajectory with a
non-finite feature (a diverged TDVP run) has ``err = nan`` and is never
kept by a finite threshold.

The filter is applied to the inputs, not to individual features: a kept
row is the full feature vector of one input, and the matching target is
kept with it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)


def trajectory_errors(
    features_tdvp: ArrayLike, features_exact: ArrayLike
) -> np.ndarray:
    """Return the largest absolute TDVP error of each trajectory.

    Args:
        features_tdvp: TDVP features, shape ``(n_samples, n_features)``.
        features_exact: ED features of the same inputs, same shape.

    Returns:
        Array of shape ``(n_samples,)``: ``max_k |F_tdvp - F_exact|`` per
        row, ``nan`` for a row with a non-finite entry.

    Raises:
        ValueError: If the arrays are not 2D or their shapes differ.
    """
    F_tdvp = np.asarray(features_tdvp, dtype=float)
    F_exact = np.asarray(features_exact, dtype=float)
    if F_tdvp.ndim != 2 or F_tdvp.shape != F_exact.shape:
        raise ValueError(
            f"TDVP features {F_tdvp.shape} and exact features {F_exact.shape} "
            "must be 2D arrays of the same shape."
        )
    diff = np.abs(F_tdvp - F_exact)
    errors = diff.max(axis=1, initial=0.0)
    errors[~np.isfinite(diff).all(axis=1)] = np.nan
    return errors


def _check_epsilon(epsilon: float | None) -> float:
    if epsilon is None:
        return math.inf
    eps = float(epsilon)
    if not eps > 0:  # also rejects nan
        raise ValueError(f"epsilon must be > 0 or None, got {epsilon!r}.")
    return eps


def physical_mask(
    features_tdvp: ArrayLike,
    features_exact: ArrayLike,
    epsilon: float | None = None,
) -> np.ndarray:
    """Return which trajectories are physical: ``err(x) < epsilon``.

    Args:
        features_tdvp: TDVP features, shape ``(n_samples, n_features)``.
        features_exact: ED features, same shape.
        epsilon: Error threshold ``> 0``. ``None`` or ``inf`` keeps every
            trajectory, including diverged ones.

    Returns:
        Boolean array of shape ``(n_samples,)``.
    """
    eps = _check_epsilon(epsilon)
    errors = trajectory_errors(features_tdvp, features_exact)
    if math.isinf(eps):
        return np.ones(errors.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        return errors < eps


@dataclass(frozen=True)
class FilteredTrajectories:
    """Features and targets of the physical trajectories.

    Attributes:
        features: Kept TDVP features, shape ``(n_kept, n_features)``.
        targets: Matching targets, shape ``(n_kept,)`` or
            ``(n_kept, n_outputs)``.
        mask: Boolean mask over the inputs, shape ``(n_samples,)``.
        errors: ``err(x)`` of every input, shape ``(n_samples,)``.
        epsilon: Threshold used (``inf`` when no filtering).
    """

    features: np.ndarray
    targets: np.ndarray
    mask: np.ndarray
    errors: np.ndarray
    epsilon: float

    @property
    def n_kept(self) -> int:
        """Number of trajectories kept."""
        return int(self.mask.sum())

    @property
    def n_discarded(self) -> int:
        """Number of trajectories discarded."""
        return int(self.mask.size - self.mask.sum())

    def summary(self, label: str = "") -> str:
        """One-line summary for the benchmark logs."""
        prefix = f"{label}: " if label else ""
        finite = self.errors[np.isfinite(self.errors)]
        worst = f"{finite.max():.2e}" if finite.size else "n/a"
        return (
            f"{prefix}kept {self.n_kept}/{self.mask.size} TDVP trajectories, "
            f"discarded {self.n_discarded} (epsilon={self.epsilon:.2e}, "
            f"largest error={worst})"
        )


def filter_physical(
    features_tdvp: ArrayLike,
    features_exact: ArrayLike,
    targets: ArrayLike,
    epsilon: float | None = None,
    *,
    label: str = "",
) -> FilteredTrajectories:
    """Drop the inputs whose TDVP features deviate from ED by ``epsilon`` or more.

    Use it on the training and the test set separately, before
    :class:`QELM.NQS.qelm.RidgeReadout`. The number of kept and discarded
    trajectories is logged at INFO level.

    Args:
        features_tdvp: TDVP features, shape ``(n_samples, n_features)``.
        features_exact: ED features of the same inputs, same shape.
        targets: Targets, shape ``(n_samples,)`` or ``(n_samples, n_outputs)``.
        epsilon: Error threshold ``> 0``; ``None`` (default) keeps all.
        label: Name of the set in the log line, such as ``"train"``.

    Returns:
        The kept features and targets, with the mask and the errors.

    Raises:
        ValueError: If shapes do not match, ``epsilon <= 0``, or no
            trajectory is kept (a readout cannot be fitted on nothing).
    """
    eps = _check_epsilon(epsilon)
    F_tdvp = np.asarray(features_tdvp, dtype=float)
    y = np.asarray(targets, dtype=float)
    errors = trajectory_errors(F_tdvp, features_exact)
    if y.shape[:1] != F_tdvp.shape[:1]:
        raise ValueError(f"features {F_tdvp.shape} and targets {y.shape} do not match.")
    mask = physical_mask(F_tdvp, features_exact, eps)
    result = FilteredTrajectories(
        features=F_tdvp[mask],
        targets=y[mask],
        mask=mask,
        errors=errors,
        epsilon=eps,
    )
    logger.info(result.summary(label))
    if result.n_kept == 0:
        raise ValueError(f"No TDVP trajectory is physical: {result.summary(label)}.")
    return result


__all__ = [
    "FilteredTrajectories",
    "filter_physical",
    "physical_mask",
    "trajectory_errors",
]
