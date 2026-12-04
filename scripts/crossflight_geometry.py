"""Fixed onboard geometry for cross-flight comparisons, not measured dataset metadata.

Coordinates in metres, origin at the centre of the four hubs, x forward, y left,
+z up. Microphones are in WAV order, hubs in the order of the four speed tracks.
"""

from __future__ import annotations

import numpy as np

from data_processing.sources.michaels import get_geometry


def positions(rig: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (mic XYZ, rotor XYZ, provenance); photo assignments are nominal."""
    if rig == "md2":
        mics, hubs = get_geometry()
        return mics, hubs, "MD2 surveyed/nominal disk geometry; RFront,LFront,LBack,RBack"
    if rig == "november":
        # Face-up H1n with capsule end forward: in the 14 Nov photo the capsule
        # on the -y side aims forward-left, the one on +y aims forward-right.
        # Standard WAV L,R and XY pickup directions, not a measured channel calibration.
        mics = np.array([[0.073, -0.010, 0.050], [0.072, 0.003, 0.050]])
        _, hubs = get_geometry()  # same M100 airframe AND telemetry row order
        return (
            mics,
            hubs,
            (
                "14 Nov FLY018 photo, reused for FLY022; Zoom H1n default L,R; assumed "
                "crossed-capsule centres in WAV order; RFront,LFront,LBack,RBack"
            ),
        )
    if rig == "d3set":
        # Camera faces nose; camera-right is aircraft-left. Nominal PX4 Quad-X
        # output convention, not a verified assignment of the publisher's motor rows.
        a = 0.500 / np.sqrt(8.0)
        hubs = a * np.array([[1, -1, 0], [-1, 1, 0], [1, 1, 0], [-1, -1, 0]])
        return (
            np.array([[0.10, 0.09, -0.26]]),
            hubs,
            (
                "D3SET Fig. 4, 0.5 m wheelbase; +x offset assumed, camera faces nose; "
                "MOTOR_1..4 nominally RFront,LBack,LFront,RBack"
            ),
        )
    raise ValueError(f"unknown cross-flight rig: {rig}")


def relative_gain_db(mics: np.ndarray, hubs: np.ndarray) -> np.ndarray:
    """Power-path gain in dB, relative to the rotor mean at each microphone."""
    db = -20.0 * np.log10(np.linalg.norm(hubs[:, None, :] - mics[None, :, :], axis=-1))
    return db - db.mean(axis=0, keepdims=True)
