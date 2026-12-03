"""Incumbent payloads and their rendered twins (spec § Twins).

Truth: the incumbent ``noise-v4-fit/3`` payload of each case
(``assets/inputs.json`` ``r2_sources``), fetched from R2 and sha256-checked.
Audio: :func:`data_processing.noise_model.render.render_noise` along each
window's own label track, at the case's rate and microphone count. Pedestal
variants for H3:

* ``A`` as fitted;
* ``B`` amplitude-dominant: ``sigma2_amp_k`` at its cap ``v4_priors.amp_cap(k)``
  and ``sigma2_phase_k = 0.05``, the fitted phase width ``W_phi`` kept
  (``gamma_phase = W (1 - e^-s2) / s2`` recomputed);
* ``C`` phase-only: ``sigma2_amp_k = 1e-3``;
* ``S`` sanitized truth (added 2026-12-03: the D3SET incumbent sits at the
  ``b >= 0`` edge, its floor tens of dB under the gaps, its pedestal at the
  caps): floor exponent ``b0 = 3``, ``b1 = 0.5``; floor shape at the builder's
  measured centre (``shape_z = 0``, ``ctrl_db = mean_db``, the measured mean the
  shape prior is centred on); static share ``2.5e-3`` (its prior median);
  ``sigma2_phase_k = min(fitted, 2)``, ``W_phi,k = min(fitted, 12 Hz)``
  (``gamma_phase`` recomputed); everything else as fitted.

Render seed of window ``i`` of split ``s``: ``SeedSequence([seed, s, i])``
(``s`` 0 for fit, 1 for held-out), so fit and held-out windows of one twin seed
are independent draws.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .data import CASE_SPECS, Window, fetch_input

__all__ = ["VARIANTS", "TwinSpec", "incumbent_payload", "render_windows", "variant_payload"]

VARIANTS = ("A", "B", "C", "S")
B_SIGMA2_PHASE = 0.05
C_SIGMA2_AMP = 1e-3
S_B0, S_B1 = 3.0, 0.5
S_STATIC_REL = 2.5e-3
S_SIGMA2_PHASE_MAX = 2.0
S_WIDTH_PHASE_MAX_HZ = 12.0


@dataclass(frozen=True)
class TwinSpec:
    variant: str  # "A" | "B" | "C" | "S"
    seed: int

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"twin variant must be one of {VARIANTS}, got {self.variant!r}")


def incumbent_payload(case: str) -> dict[str, Any]:
    """The incumbent cruise payload of ``case`` (R2, sha256-checked)."""
    if case not in CASE_SPECS:
        raise ValueError(f"unknown case {case!r}")
    pay = json.loads(fetch_input(f"incumbents/{case}.json").read_text())
    if pay.get("pole_pairs") is None:  # older D3SET export (flight_stage render_d3 fixes it)
        pay["pole_pairs"] = 0
    return pay


def variant_payload(pay: dict[str, Any], variant: str) -> dict[str, Any]:
    """``pay`` with its pedestal set to twin ``variant``."""
    from experiments.noise_model import v4_priors as V4

    out = copy.deepcopy(pay)
    ped = out["params"]["pedestal"]
    k = np.arange(1, len(ped["sigma2_amp"]) + 1)
    if variant == "B":
        s2p = np.full(k.shape, B_SIGMA2_PHASE)
        w = np.asarray(ped["width_phase_hz"], dtype=np.float64)
        ped["sigma2_amp"] = np.asarray(V4.amp_cap(k), dtype=np.float64).tolist()
        ped["sigma2_phase"] = s2p.tolist()
        ped["gamma_phase_hz"] = (w * (-np.expm1(-s2p)) / s2p).tolist()
    elif variant == "C":
        ped["sigma2_amp"] = np.full(k.shape, C_SIGMA2_AMP).tolist()
    elif variant == "S":
        fl = out["params"]["floor"]
        fl["b0"], fl["b1"] = S_B0, S_B1
        fl["shape_z"] = np.zeros(len(fl["shape_z"])).tolist()
        fl["ctrl_db"] = np.full(len(fl["ctrl_db"]), float(fl["mean_db"])).tolist()
        fl["static_rel"] = S_STATIC_REL
        s2p = np.minimum(np.asarray(ped["sigma2_phase"], dtype=np.float64), S_SIGMA2_PHASE_MAX)
        w = np.minimum(np.asarray(ped["width_phase_hz"], dtype=np.float64), S_WIDTH_PHASE_MAX_HZ)
        ped["sigma2_phase"] = s2p.tolist()
        ped["width_phase_hz"] = w.tolist()
        ped["gamma_phase_hz"] = (w * (-np.expm1(-s2p)) / s2p).tolist()
    elif variant != "A":
        raise ValueError(f"twin variant must be one of {VARIANTS}, got {variant!r}")
    out["twin"] = dict(variant=variant, source_rig=pay.get("rig"))
    return out


def render_windows(case: str, wins: list[Window], twin: TwinSpec) -> list[Window]:
    """``wins`` with their audio replaced by renders of the variant payload."""
    from data_processing.noise_model.render import render_noise

    pay = variant_payload(incumbent_payload(case), twin.variant)
    n_mics = int(pay["n_mics"])
    out = []
    for i, w in enumerate(wins):
        s = 0 if w.split == "fit" else 1
        seed = int(np.random.SeedSequence([int(twin.seed), s, i]).generate_state(1)[0])
        audio = render_noise(pay, np.asarray(w.rps, dtype=np.float64), sr=int(w.sr),
                             n_mics=n_mics, seed=seed)  # fmt: skip
        audio = np.asarray(audio, dtype=np.float64)
        if audio.shape != w.audio.shape or not np.all(np.isfinite(audio)):
            raise ValueError(f"twin render of {w.name}: {audio.shape} vs {w.audio.shape}")
        out.append(replace(w, audio=audio))
    return out
