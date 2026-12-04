"""The replay comparison of ``scripts/lr_profiled_curvature.py`` (amendment 20)."""

from __future__ import annotations

import lr_profiled_curvature as LPC
import numpy as np
import pytest


def test_empty_motor_family_matches() -> None:
    # D3SET mono: no motor lines, so the stored pbar_m / c_m_full are [] and the
    # replayed ones shape-(0,) arrays (the failure of lr-profiled-curvature-b4e3c3)
    assert LPC._max_abs(np.zeros(0), []) == 0.0
    assert LPC._max_abs(np.zeros((4, 0)), np.zeros((4, 0))) == 0.0


def test_values_compared_exactly() -> None:
    assert LPC._max_abs([1.0, -2.0], [1.0, -2.5]) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.zeros(0), np.zeros(1)),  # empty against one value
        (np.zeros(3), np.zeros(1)),  # broadcastable, still a mismatch
        (np.zeros((2, 3)), np.zeros(6)),  # same size, other shape
    ],
)
def test_shape_mismatch_raises(a: np.ndarray, b: np.ndarray) -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        LPC._max_abs(a, b)
