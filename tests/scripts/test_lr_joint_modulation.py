"""Exact physical axes tolerate only binary64 implementation roundoff."""

import lr_joint_modulation as JM
import numpy as np
import pytest


def test_geometric_replay_accepts_one_ulp_but_not_a_shifted_knot() -> None:
    archived = np.array([30.0, 395.1837983252714, 8000.0])
    current = archived.copy()
    current[1] = np.nextafter(current[1], np.inf)
    assert JM._check_geometric_axis(current, archived.tolist(), "floor controls") == np.spacing(
        archived[1]
    )

    current[1] = archived[1] + 1e-9
    with pytest.raises(AssertionError, match="ULP"):
        JM._check_geometric_axis(current, archived, "floor controls")

    with pytest.raises(AssertionError, match="positive finite float64 axes"):
        JM._check_geometric_axis(archived.astype(np.float32), archived, "floor controls")
