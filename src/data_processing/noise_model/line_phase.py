"""Optional, measured relative microphone phases of stationary aerodynamic lines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def phase_rows(
    entries: Sequence[Mapping[str, Any]], n_rotors: int, n_mics: int, max_order: int
) -> list[dict[int, np.ndarray]]:
    """Index supported (rotor, shaft order) pairs, fixing mic 0 as phase gauge.

    No angular interpolation. An absent order has the original independent
    per-mic start phases, not a measured or zero phase difference.
    """
    rows: list[dict[int, np.ndarray]] = [{} for _ in range(n_rotors)]
    for e in entries:
        r, k = e["rotor"], e["order"]
        if (
            type(r) is not int
            or type(k) is not int
            or not (0 <= r < n_rotors and 1 <= k <= max_order)
        ):
            raise ValueError(f"invalid aerodynamic line phase key {(r, k)}")
        if k in rows[r]:
            raise ValueError(f"duplicate aerodynamic line phase key {(r, k)}")
        phi = np.asarray(e["relative_rad"], dtype=np.float64)
        if phi.shape != (n_mics,) or not np.isfinite(phi).all():
            raise ValueError(f"expected {n_mics} finite microphone phases at {(r, k)}")
        rows[r][k] = phi - phi[0]
    return rows
