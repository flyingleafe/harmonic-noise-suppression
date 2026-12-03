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
  (``gamma_phase`` recomputed); everything else as fitted;
* ``P`` parametric bootstrap of a real fit (added 2026-12-03, round 2): the
  truth is the ``payload`` of a named real-data fit unit
  (``results/likelihood_revision/fits/raw/<case>__<arm>__<opt>__r<k>.json``,
  :func:`fit_truth`), unchanged; :class:`TwinSpec` carries the unit JSON path
  and the sha256 of its payload (:func:`payload_sha256`), checked on every
  read. Works for cases without an incumbent (``d3hover``). The renderer
  draws the v4 model of the payload; the objective's own blocks (``nu``,
  ``sigma_c``, the SL level process) are not rendered.

Render seed of window ``i`` of split ``s``: ``SeedSequence([seed, s, i])``
(``s`` 0 for fit, 1 for held-out), so fit and held-out windows of one twin seed
are independent draws.

Component isolation (``TwinSpec.component``, the twin check
``scripts/lr_twincheck.py``): ``nolines`` renders the variant with every line
level at :data:`OFF_DB`, ``nofloor`` with the floor mean (and its absolute
``ctrl_db``) moved to :data:`OFF_DB`; ``full`` (default) renders it whole.

The truth AS THE FORWARD READS IT is :func:`planted_payload`, not the rendered
payload. The renderer synthesises the floor at the payload's absolute control
values ``mean_db + shape_sd_db (L z)``
(:meth:`data_processing.noise_model.v4.FloorLaw.psd`), whereas
:meth:`.objective.Fit.from_payload` (through
:func:`experiments.noise_model.flight_v4.init_from_payload`) keeps only
``shape_z`` and :class:`~experiments.noise_model.flight_v4.FlightV4Model` puts
the floor at ``mu + sigma_B (L z)`` with ``(mu, sigma_B)`` MEASURED on the
case being fitted (``FlightMeasured.floor_mean_db`` / ``floor_shape_sd_db``,
i.e. on the twin's own audio), so the payload's own ``mean_db`` and
``shape_sd_db`` are dropped. On twin S of D3SET that put the truth's forward
floor 3.4 dB above the rendered one (``scripts/lr_twincheck.py``, 2026-12-03).
:func:`planted_payload` re-expresses the floor in the case's measured
coordinates (``z' = (sigma_B L)^{-1} (ctrl - mu)``), which is exact: the same
control values, so the same floor, for the renderer and the forward.

Render chain: the forward multiplies its expectation by
:func:`experiments.stochastic_fit.stage2.render_transfer_power` (the work-rate
anti-alias times the ``sr_work -> sr`` ``resample_poly`` decimator: -0.26 dB at
7 kHz, -1.85 dB at 7.5 kHz, -4.9 dB at 7.9 kHz), but the v4 renderer
synthesises the floor and every line under the anti-alias passband straight at
the output rate (``render._render_noise_v4``, "FLOOR ... straight at the output
rate"), with only the output-rate anti-alias (flat to 7.9 kHz) — no decimator.
Uncompensated, the twins of the 16 kHz cases read +0.5-0.6 dB over the forward
in the 4-8 kHz octave (expected from the two responses: +0.60 dB). Every twin
window is therefore filtered by :func:`forward_transfer`, the forward's own
amplitude response ``sqrt(render_transfer_power)``: in the analysis band
(``<= 7898 Hz``) the twin then carries the transfer the forward applies, to the
output-rate anti-alias's 0.01 dB ripple (the orders the renderer does take
through the decimator lie above 7.9 kHz).
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .data import CASE_SPECS, Window, fetch_input, inputs_manifest

__all__ = [
    "COMPONENTS",
    "FITS",
    "VARIANTS",
    "TwinSpec",
    "component_payload",
    "fit_truth",
    "incumbent_payload",
    "parse_truth_units",
    "payload_sha256",
    "planted_payload",
    "render_windows",
    "truth_payload",
    "variant_payload",
]

VARIANTS = ("A", "B", "C", "S", "P")
COMPONENTS = ("full", "nolines", "nofloor")
OFF_DB = -300.0
B_SIGMA2_PHASE = 0.05
C_SIGMA2_AMP = 1e-3
S_B0, S_B1 = 3.0, 0.5
S_STATIC_REL = 2.5e-3
S_SIGMA2_PHASE_MAX = 2.0
S_WIDTH_PHASE_MAX_HZ = 12.0
#: The work rate of the compensated render chain (32 and 64 kHz, the cases'
#: ``sr_work``, agree to 0.001 dB in the band).
TRANSFER_WORK_RATE = 32000
#: Reflection padding (samples) of the zero-phase FFT filter of :func:`forward_transfer`.
TRANSFER_PAD = 4096
#: The real-data fit stage whose units serve as twin P truths.
FITS = Path("results/likelihood_revision/fits")


@dataclass(frozen=True)
class TwinSpec:
    variant: str  # VARIANTS
    seed: int
    component: str = "full"  # COMPONENTS
    #: Twin P: the fit unit JSON holding the truth payload, and its payload's sha256.
    truth: str = ""
    truth_sha256: str = ""

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"twin variant must be one of {VARIANTS}, got {self.variant!r}")
        if self.component not in COMPONENTS:
            raise ValueError(f"twin component must be one of {COMPONENTS}, got {self.component!r}")
        if (self.variant == "P") != bool(self.truth):
            raise ValueError("twin P needs its truth (a fit unit JSON); other variants take none")


def payload_sha256(pay: dict[str, Any]) -> str:
    """sha256 of ``pay`` as canonical JSON (sorted keys, no whitespace)."""
    blob = json.dumps(pay, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def parse_truth_units(values: Sequence[str]) -> dict[str, str]:
    """``{case: unit}`` of ``--truth-unit`` values, each ``<unit>`` (case = the
    unit id's first ``__`` field) or ``<case>=<unit>``; one truth per case."""
    out: dict[str, str] = {}
    for v in values:
        case, sep, unit = v.partition("=")
        if not sep:
            case, unit = v.split("__", 1)[0], v
        if unit.split("__", 1)[0] != case:
            raise ValueError(f"truth unit {unit!r} is not a fit unit of case {case!r}")
        if out.get(case, unit) != unit:
            raise ValueError(f"two truth units for {case}: {out[case]!r}, {unit!r}")
        out[case] = unit
    return out


def fit_truth(case: str, unit: str, fits: Path | str = FITS) -> dict[str, Any]:
    """The twin P truth record of fit unit ``unit`` of ``case`` (``fits/raw/<unit>.json``):
    ``case``, ``unit``, ``path``, the payload's ``sha256``, the fit's ``arm`` and
    ``optimiser``."""
    path = Path(fits) / "raw" / f"{unit}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"truth unit {unit}: no {path} (r2sync pull likelihood_revision/fits)"
        )
    row = json.loads(path.read_text())
    if row.get("case") != case or row.get("uid", unit) != unit:
        raise ValueError(
            f"{path}: case {row.get('case')!r} / uid {row.get('uid')!r}, not {case}/{unit}"
        )
    return dict(case=case, unit=unit, path=str(path), sha256=payload_sha256(row["payload"]),
                arm=row.get("arm"), optimiser=row.get("optimiser"))  # fmt: skip


def _fit_payload(case: str, twin: TwinSpec) -> dict[str, Any]:
    row = json.loads(Path(twin.truth).read_text())
    pay = row["payload"]
    if row.get("case") != case:
        raise ValueError(f"{twin.truth}: a fit of {row.get('case')!r}, not {case!r}")
    sha = payload_sha256(pay)
    if twin.truth_sha256 and sha != twin.truth_sha256:
        raise ValueError(
            f"{twin.truth}: payload sha256 {sha[:12]}, expected {twin.truth_sha256[:12]}"
        )
    if pay.get("pole_pairs") is None:
        pay["pole_pairs"] = 0
    return pay


def incumbent_payload(case: str) -> dict[str, Any]:
    """The incumbent cruise payload of ``case`` (R2, sha256-checked). ``d3hover``
    has none: its fits start from the builder's data-driven start only."""
    if case not in CASE_SPECS:
        raise ValueError(f"unknown case {case!r}")
    rel = f"incumbents/{case}.json"
    if rel not in inputs_manifest()["r2_files"]:
        raise ValueError(f"case {case!r} has no incumbent payload")
    pay = json.loads(fetch_input(rel).read_text())
    if pay.get("pole_pairs") is None:  # older D3SET export (flight_stage render_d3 fixes it)
        pay["pole_pairs"] = 0
    return pay


def variant_payload(pay: dict[str, Any], variant: str) -> dict[str, Any]:
    """``pay`` with its pedestal set to twin ``variant`` (``P``: as given)."""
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
    elif variant not in ("A", "P"):
        raise ValueError(f"twin variant must be one of {VARIANTS}, got {variant!r}")
    out["twin"] = dict(variant=variant, source_rig=pay.get("rig"))
    return out


def component_payload(pay: dict[str, Any], component: str) -> dict[str, Any]:
    """``pay`` with its lines (``nolines``) or its floor (``nofloor``) removed."""
    out = copy.deepcopy(pay)
    pr = out["params"]
    if component == "nolines":
        for key in ("profile_aero_db", "profile_motor_db"):
            pr[key] = np.full(np.shape(pr[key]), OFF_DB).tolist()
    elif component == "nofloor":
        fl = pr["floor"]
        fl["ctrl_db"] = (
            np.asarray(fl["ctrl_db"], dtype=np.float64) - fl["mean_db"] + OFF_DB
        ).tolist()
        fl["mean_db"] = OFF_DB
    elif component != "full":
        raise ValueError(f"twin component must be one of {COMPONENTS}, got {component!r}")
    return out


def truth_payload(case: str, twin: TwinSpec) -> dict[str, Any]:
    """The payload the twin ``twin`` of ``case`` is rendered from."""
    base = _fit_payload(case, twin) if twin.variant == "P" else incumbent_payload(case)
    return component_payload(variant_payload(base, twin.variant), twin.component)


def planted_payload(pay: dict[str, Any], case: Any) -> dict[str, Any]:
    """``pay`` with its floor in the coordinates the forward reads on the built
    :class:`.data.CruiseCase` ``case``: ``mean_db``/``shape_sd_db`` the case's
    measured ``(mu, sigma_B)`` and ``shape_z`` solving ``mu + sigma_B (L z) =``
    the payload's absolute control values (module docstring). Rendering the
    result gives the same floor as rendering ``pay``."""
    from data_processing.noise_model.v4 import FloorLaw

    law = FloorLaw.from_mapping(pay["params"]["floor"], band_lo_hz=float(pay["band_hz"][0]))
    target = law.mean_db + law.ctrl_db()
    basis = case.data.batch.grid.floor
    ctrl_hz = np.asarray(basis.ctrl_hz, dtype=np.float64)
    if ctrl_hz.shape != law.ctrl_hz.shape or not np.allclose(ctrl_hz, law.ctrl_hz, rtol=1e-9):
        raise ValueError("the payload's floor.ctrl_hz differ from the case grid's control points")
    mu = float(case.measured.floor_mean_db)
    sd = float(case.measured.floor_shape_sd_db)
    chol = np.asarray(basis.shape_chol.detach().cpu().numpy(), dtype=np.float64)
    z = np.linalg.solve(sd * chol, target - mu)
    out = copy.deepcopy(pay)
    out["params"]["floor"].update(
        mean_db=mu, shape_sd_db=sd, shape_z=z.tolist(), ctrl_db=target.tolist()
    )
    return out


def _transfer_amplitude(n: int, sr: int) -> np.ndarray:
    from experiments.stochastic_fit.stage2 import render_transfer_power

    f = np.fft.rfftfreq(n, d=1.0 / float(sr))
    return np.sqrt(
        render_transfer_power(f, sample_rate_work=TRANSFER_WORK_RATE, sample_rate_out=int(sr))
    )


def forward_transfer(audio: np.ndarray, sr: int) -> np.ndarray:
    """``audio (M, N)`` through the zero-phase amplitude response
    ``sqrt(render_transfer_power)`` the forward applies (module docstring),
    reflection-padded by :data:`TRANSFER_PAD` against circular wrap."""
    x = np.asarray(audio, dtype=np.float64)
    pad = min(TRANSFER_PAD, x.shape[-1] - 1)
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    n = xp.shape[-1]
    y = np.fft.irfft(np.fft.rfft(xp, axis=-1) * _transfer_amplitude(n, int(sr)), n=n, axis=-1)
    return y[:, pad : pad + x.shape[-1]]


def render_windows(case: str, wins: list[Window], twin: TwinSpec) -> list[Window]:
    """``wins`` with their audio replaced by renders of the variant payload,
    filtered by :func:`forward_transfer`."""
    from data_processing.noise_model.render import render_noise

    pay = truth_payload(case, twin)
    n_mics = int(pay["n_mics"])
    out = []
    for i, w in enumerate(wins):
        s = 0 if w.split == "fit" else 1
        seed = int(np.random.SeedSequence([int(twin.seed), s, i]).generate_state(1)[0])
        audio = render_noise(pay, np.asarray(w.rps, dtype=np.float64), sr=int(w.sr),
                             n_mics=n_mics, seed=seed)  # fmt: skip
        audio = forward_transfer(np.asarray(audio, dtype=np.float64), int(w.sr))
        if audio.shape != w.audio.shape or not np.all(np.isfinite(audio)):
            raise ValueError(f"twin render of {w.name}: {audio.shape} vs {w.audio.shape}")
        out.append(replace(w, audio=audio))
    return out
