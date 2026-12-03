"""The objectives of the campaign (spec § Objectives) on top of
:meth:`experiments.noise_model.flight_v4.FlightV4Model.forward`.

Arms (cells ``c = (m, q, f)``, ``I`` the periodogram after the array response,
``L`` the forward, ``a_q`` the exposure weight, ``kappa`` :func:`.groups.kappa`):

* ``O0``  ``sum_c a_q [I/L + log L] - log p``; ``O0u`` the same uncapped;
* ``O1``  ``sum_c kappa_c [I/L + log L] - log p``;
* ``CW``  compound Whittle, per group ``g``: ``sum_c kappa log L + (nu + K)
  log(nu + S) - nu log nu - lgamma(nu + K) + lgamma(nu)`` with
  ``S = sum kappa I / L``, ``K = sum kappa``, ``- log p - log p(nu)``;
  ``CWu`` uncapped; ``CWm`` with ``M_eff(f)`` measured;
* ``CW2`` CW plus a common gain ``c`` per (time block, kind),
  ``log c ~ N(-s^2/2, s^2)``, integrated by 16-node Gauss-Hermite.

UNCAPPED (``O0u``, ``CWu``): ``alpha_m = u`` (no tanh), ``sigma2_phi`` capped
at 30 instead of 3, ``W_phi = e^u`` (no cap); priors unchanged.

PINNED (suffix ``p``: ``O0p``, ``SL2p``, ``SL2up``): the speed laws held at
their prior centres (:data:`PINNED_LAWS`: ``alpha_a``, ``alpha_m``, ``b0``,
``b1``, ``a_sigma``, ``s``), their coordinates (:data:`PINNED_KEYS`) out of
the flat vector, so never moved and their prior terms constant; ``b0``/``b1``
are set in :meth:`PinnedV4Model.values` (the low-edge exponent ``b0 + b1
log2(30/2000) < 0`` has no softplus edge coordinate). ``SL2zp`` is ``SL2p``
with every level AR(1) log gain centred at 0 (median-one gains, level
``centre="median"``) instead of ``-v/2``: its forward is the MEDIAN spectrum.
Every readout (:meth:`Fit.expected_mic_mean`, :meth:`Fit.floor_mic_mean`,
:meth:`Fit.whittle_cells`) defaults to the MEAN-power convention, the
forward times ``exp((v + v_c)/2)`` of each cell's frame-level group
(:meth:`Fit.mean_power_factor`); ``convention="median"`` gives the forward.
The fit itself is untouched.

QSL (quasi shape-level; ``QSL`` free laws with O0's caps, ``QSLp`` pinned as
``O0p``): cells ``c`` and ``kappa_c`` as O1 (``M_eff = 1``), frame-level
groups ``g = (kind, index, frame)`` with every microphone as the SL arms,
``S_g = sum_{c in g} kappa_c I_c / L_c``, ``K_g = sum_{c in g} kappa_c``:

    J = sum_c kappa_c log L_c + sum_g [eta_g S_g + (1 - eta_g) K_g log S_g] - log p,

``eta_g = 1 / phi_class(g)`` constants of the fit (:func:`.groups.quasi_dispersion`
at a pilot fit, :func:`measure_qsl`). Rationale: a group's counted Whittle
term ``sum kappa log L + S_g`` splits exactly into a SHAPE part ``sum kappa log
L + K_g log S_g``, unchanged when the group's ``L`` is rescaled, and a LEVEL
part ``S_g - K_g log S_g``; QSL multiplies only the level part by ``eta_g``,
deflating the level information of the group by its measured dispersion
while the shape information keeps O1's weight. ``eta = 1`` is O1. For any
``eta`` a free scale ``u`` of the group (``L -> u L``) is stationary where
``d/du [K_g log u + eta S_g/u + (1 - eta)(K_g log S_g - K_g log u)] = 0``,
i.e. ``S_g = K_g``: the Whittle level estimate (unbiased for the mean power),
so QSL is a mean-convention arm. Every band cell belongs to a frame-level
group (each band bin of a frame is a line or a gap cell), so no cell keeps a
plain counted Whittle term. A QSL :class:`Fit` needs ``qsl`` (``phi`` per
class); its payload records it under ``qsl``.

``QSLpw`` (the conditional screen after D3hover ``QSLp``): ``QSLp`` with every
phase-pedestal width ``W_phi,k`` HELD at the prior median of the independent
bench half-normal, ``V4.width_scale(k) x HALFNORMAL_MEDIAN`` (~4.68 Hz,
:func:`held_width`), not a measured width: ``u_W`` is out of the flat vector
(so out of restarts and calibration groups) and :class:`HeldWidthPinnedV4Model`
returns the held values exactly; the shaft size, both line families, the
floor and every phase VARIANCE ``sigma2_phi,k`` stay free. The payload records
the held widths and their provenance under ``held_width``.

``QSLrelpw`` keeps the same score and physical model as ``QSLpw`` but freezes
the level weights from :func:`start_relative_qsl`: normalized dispersion
at the **unfitted** O0p natural start on the training frames. Replays on
held-out frames must use that saved record, not measure dispersion again.

``QSLrelpwParity`` (amendment 33) changes only the held width template of
``QSLrelpw``: its ordinary held width on blade multiples and the independent
two-blade DREGON A0 bench odd-order median on nonmultiples. This is a
transferred diagnostic assumption, not a measured flight width.

``O1pw`` (amendment 22): ``O1``'s counted Whittle score (``kappa`` weights,
``M_eff = 1``) with ``QSLpw``'s pinned laws and held widths, i.e. ``QSLpw``
with every level weight ``eta = 1`` structurally: no pilot, no dispersion
record, no ``qsl`` (its payload's ``qsl`` is ``None``).

``log nu`` per class (:data:`.groups.CLASS_NAMES`) and ``log sigma_c`` per
kind are extra parameters in box coordinates ``lo + (hi - lo) sigmoid(v)``
(choice: a smooth box, the analogue of flight_v4's capped coordinates; MAP in
``v`` without Jacobian), priors ``log nu ~ N(log 10, 2^2)`` on
``[log 0.5, log 1e5]`` and ``log sigma_c ~ N(log 0.2, 1)`` on
``[log 1e-3, log 2]``.

The data term is summed over CHUNKS OF WHOLE TIME BLOCKS (a group never spans
blocks), each chunk's graph freed after its backward, so memory is one
chunk's; :meth:`Fit.block_grads` gives each block's data-term gradient.
"""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from experiments.noise_model import flight_v4 as FV
from experiments.noise_model import v4_priors as V4
from experiments.noise_model.bench_v4 import _capped, _uncapped, _under

from . import groups as GR

if TYPE_CHECKING:
    from experiments.noise_model import model as MD

    from .data import CruiseCase

__all__ = [
    "ARMS",
    "HELD_WIDTH_RULE",
    "PINNED_KEYS",
    "PINNED_LAWS",
    "Fit",
    "HeldWidthPinnedV4Model",
    "PinnedUncappedV4Model",
    "PinnedV4Model",
    "UncappedV4Model",
    "coords_from_natural",
    "cw_group_term",
    "cw2_block_term",
    "held_width",
    "held_width_for",
    "measure_qsl",
    "natural_from_payload",
    "natural_start",
    "pilot_arm",
    "pinned_coords",
    "qsl_group_term",
    "start_relative_qsl",
]

_BASE = dict(
    weight="kappa", cw=False, uncapped=False, two_level=False, sl=False, common=False,
    pinned=False, centre="mean", qsl=False, held_width=False, start_relative=False,
)  # fmt: skip
_RELATIVE_HELD = dict(_BASE, qsl=True, pinned=True, held_width=True, start_relative=True)
ARM_SPEC: dict[str, dict[str, Any]] = {
    "O0": dict(_BASE, weight="a"),
    "O0u": dict(_BASE, weight="a", uncapped=True),
    "O1": dict(_BASE),
    "CW": dict(_BASE, cw=True),
    "CWu": dict(_BASE, cw=True, uncapped=True),
    "CWm": dict(_BASE, weight="kappa_m", cw=True),
    "CW2": dict(_BASE, cw=True, two_level=True),
    "SL": dict(_BASE, sl=True),
    "SL2": dict(_BASE, sl=True, common=True),
    "SL2u": dict(_BASE, sl=True, common=True, uncapped=True),
    "O0p": dict(_BASE, weight="a", pinned=True),
    "SL2p": dict(_BASE, sl=True, common=True, pinned=True),
    "SL2up": dict(_BASE, sl=True, common=True, uncapped=True, pinned=True),
    "SL2zp": dict(_BASE, sl=True, common=True, pinned=True, centre="median"),
    "QSL": dict(_BASE, qsl=True),
    "QSLp": dict(_BASE, qsl=True, pinned=True),
    "QSLpw": dict(_BASE, qsl=True, pinned=True, held_width=True),
    "QSLrelpw": _RELATIVE_HELD,
    "O1pw": dict(_BASE, pinned=True, held_width=True),
    "QSLrelpwParity": dict(
        _RELATIVE_HELD, width_template="blade_nonmultiple", parent_target="QSLrelpw"
    ),
}
ARMS = tuple(ARM_SPEC)
#: The pinned arms' speed laws: the prior centres (natural values).
PINNED_LAWS = dict(
    alpha_a=V4.ALPHA_AERO[0], alpha_m=V4.ALPHA_MOTOR[0], b0=V4.B0[0], b1=V4.B1[0],
    a_sigma=V4.FLIGHT_A_SIGMA[0], s=math.exp(FV.STATIC_SHARE_LN[0]),
)  # fmt: skip
#: The model coordinates the pinned arms hold out of the flat vector.
PINNED_KEYS = ("alpha_a", "u_alpha_m", "u_blo", "u_bhi", "a_sigma", "log_s")
#: Provenance of the held phase-pedestal widths of the ``held_width`` arms (``QSLpw``).
HELD_WIDTH_RULE = (
    "W_phi,k held at the prior median of the independent bench half-normal, "
    "v4_priors.width_scale(k) x flight_v4.HALFNORMAL_MEDIAN (C_W x 0.6745); a prior value, "
    "not a measured width"
)
_NONBLADE_WIDTH_HZ = 19.910885360030825
_PARITY_WIDTH_RULE = (
    "For orders k=1..K, W_phi,k is the ordinary held bench half-normal prior median "
    "when k % blades == 0, otherwise the DREGON A0 clean bench odd-order median. "
    "Uses the case's actual blade count. Bench evidence is two-bladed only; "
    "this transferred diagnostic template is not a measured flight width."
)
#: Flat-vector groups of the SL level hyperparameters (:mod:`.level`), in order.
SL_KEYS = ("sl_log_v", "sl_logit_rho", "sl_log_phi", "sl_common")
LOG_NU_PRIOR = (math.log(10.0), 2.0)
LOG_NU_BOX = (math.log(0.5), math.log(1e5))
LOG_SIGMA_C_PRIOR = (math.log(0.2), 1.0)
LOG_SIGMA_C_BOX = (math.log(1e-3), math.log(2.0))
GH_NODES = 16
UNCAPPED_S2P_MAX = 30.0
#: Whole time blocks per chunk of the data term (2 x 8 = the incumbent's 16 frames).
CHUNK_BLOCKS = 2
MODEL_KEYS = (
    "p_a", "pbar_a", "c_a", "p_m", "pbar_m", "c_m", "alpha_a", "u_alpha_m", "u_blo", "u_bhi",
    "z", "log_s", "log_sigma_nu", "a_sigma", "u_s2P", "u_W",
)  # fmt: skip


# ── closed forms ────────────────────────────────────────────────────────────


def cw_group_term(s: Tensor, k: Tensor, log_nu: Tensor) -> Tensor:
    """``(nu + K) log(nu + S) - nu log nu - lgamma(nu + K) + lgamma(nu)`` per
    group, in the stable form ``K log nu + (nu + K) log1p(S / nu) - [lgamma(nu + K)
    - lgamma(nu)]`` (``nu -> inf`` gives ``S``)."""
    nu = torch.exp(log_nu)
    return k * log_nu + (nu + k) * torch.log1p(s / nu) - (torch.lgamma(nu + k) - torch.lgamma(nu))


def _gh(dtype: torch.dtype, device: Any) -> tuple[Tensor, Tensor]:
    x, w = np.polynomial.hermite.hermgauss(GH_NODES)
    return (
        torch.as_tensor(x, dtype=dtype, device=device),
        torch.as_tensor(np.log(w / math.sqrt(math.pi)), dtype=dtype, device=device),
    )


def cw2_block_term(
    s: Tensor, k: Tensor, log_nu: Tensor, bk: Tensor, n_bk: int, log_sigma: Tensor
) -> Tensor:
    """``(n_bk,)`` the gain-dependent part of CW2 per (block, kind) ``bk``:
    ``-log sum_i w_i/sqrt(pi) exp(-sum_{g in bk} [K log c_i + K log nu
    + (nu + K) log1p(S / (c_i nu))])``, ``log c_i = -s^2/2 + sqrt(2) s x_i``,
    ``s = exp(log_sigma[kind])`` per group (``log_sigma`` ``(n_bk,)`` per bk).
    Adding ``- lgamma(nu + K) + lgamma(nu)`` and ``sum kappa log L`` per group gives
    the block-kind marginal; ``s -> 0`` gives the CW term."""
    x, lw = _gh(s.dtype, s.device)
    sig = torch.exp(log_sigma)  # (n_bk,)
    log_c = -0.5 * sig[:, None] ** 2 + math.sqrt(2.0) * sig[:, None] * x[None, :]  # (n_bk, n)
    lc = log_c[bk]  # (G, n)
    nu = torch.exp(log_nu)[:, None]
    t = k[:, None] * (lc + log_nu[:, None]) + (nu + k[:, None]) * torch.log1p(
        s[:, None] * torch.exp(-lc) / nu
    )
    tot = torch.zeros(n_bk, x.numel(), dtype=s.dtype, device=s.device).index_add(0, bk, t)
    return -torch.logsumexp(lw[None, :] - tot, dim=1)


def qsl_group_term(s: Tensor, k: Tensor, eta: Tensor) -> Tensor:
    """``eta S + (1 - eta) K log S`` per group: QSL's level-deflated part of the
    counted Whittle term (``eta = 1``: ``S``, O1's)."""
    return eta * s + (1.0 - eta) * k * torch.log(s)


def _box(v: Tensor, box: tuple[float, float]) -> Tensor:
    lo, hi = box
    return lo + (hi - lo) * torch.sigmoid(v)


def _unbox(x: np.ndarray, box: tuple[float, float]) -> np.ndarray:
    lo, hi = box
    p = np.clip((np.asarray(x, dtype=np.float64) - lo) / (hi - lo), 1e-9, 1.0 - 1e-9)
    return np.log(p) - np.log1p(-p)


# ── the uncapped model ──────────────────────────────────────────────────────


class UncappedV4Model(FV.FlightV4Model):
    """``alpha_m = u``, ``sigma2_phi`` capped at :data:`UNCAPPED_S2P_MAX`, ``W_phi = e^u``."""

    def values(self) -> dict[str, Tensor]:
        v = super().values()
        v["alpha_m"] = self.params["u_alpha_m"]
        return v

    def s2P(self) -> Tensor:
        return _capped(self.params["u_s2P"], math.log(UNCAPPED_S2P_MAX))

    def width_phase(self) -> Tensor:
        return torch.exp(self.params["u_W"])


class _PinnedFloor:
    """Decoded floor exponents held at :data:`PINNED_LAWS` (the rest of the
    pinned laws sit exactly in their coordinates)."""

    def values(self) -> dict[str, Tensor]:
        v = super().values()  # type: ignore[misc]
        v["b0"] = v["b0"].new_tensor(PINNED_LAWS["b0"])
        v["b1"] = v["b1"].new_tensor(PINNED_LAWS["b1"])
        return v


class PinnedV4Model(_PinnedFloor, FV.FlightV4Model):
    """:class:`FlightV4Model` with ``b0``, ``b1`` at the prior centres."""


class PinnedUncappedV4Model(_PinnedFloor, UncappedV4Model):
    """:class:`UncappedV4Model` with ``b0``, ``b1`` at the prior centres."""


def held_width(k_max: int) -> np.ndarray:
    """``(k_max,)`` held ``W_phi,k`` (Hz) of the ``held_width`` arms: the bench
    half-normal's prior median ``V4.width_scale(k) x HALFNORMAL_MEDIAN``
    (:data:`HELD_WIDTH_RULE`)."""
    return V4.width_scale(np.arange(1, int(k_max) + 1)) * FV.HALFNORMAL_MEDIAN


def held_width_for(case: CruiseCase, arm: str) -> np.ndarray:
    """The arm's fixed aerodynamic phase-pedestal widths on this case's orders."""
    k_max = int(case.data.k_max)
    widths = held_width(k_max)
    if ARM_SPEC[arm].get("width_template") == "blade_nonmultiple":
        widths[np.arange(1, k_max + 1) % case.data.blades != 0] = _NONBLADE_WIDTH_HZ
    return widths


def _held_width_record(case: CruiseCase, arm: str, widths: list[float]) -> dict[str, Any]:
    record: dict[str, Any] = dict(
        width_phase_hz=list(widths),
        coord="u_W",
        rule=HELD_WIDTH_RULE,
        c_w_hz=float(V4.C_W),
        halfnormal_median=FV.HALFNORMAL_MEDIAN,
        measured=False,
    )
    spec = ARM_SPEC[arm]
    if spec.get("width_template") == "blade_nonmultiple":
        record.update(
            template=spec["width_template"],
            rule=_PARITY_WIDTH_RULE,
            blades=int(case.data.blades),
            provenance=dict(
                parent_target=spec["parent_target"],
                nonblade_width_hz=_NONBLADE_WIDTH_HZ,
                path="results/noise_v4/phase_width/summary.json",
                git_blob="ab7531dab766f0c8a8e7ecd78486e860cbf269dc",
                statistic="parity.odd.median",
                bench="DREGON A0 clean",
                blades=2,
                n=94,
                n_above_order_40=15,
                n_recordings=20,
            ),
        )
    return record


class HeldWidthPinnedV4Model(PinnedV4Model):
    """:class:`PinnedV4Model` with fixed ``W_phi,k`` (default: :func:`held_width`).
    ``u_W`` is ignored by the forward and prior; :class:`Fit` holds it out of
    the flat vector at the fixed values' coordinates."""

    def __init__(
        self, *args: Any, held_width_hz: np.ndarray | Tensor | None = None, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        if held_width_hz is None:
            held_width_hz = held_width(int(self.k_a.numel()))
        self.held_width_hz = torch.as_tensor(
            held_width_hz, dtype=self.k_a.dtype, device=self.k_a.device
        )

    def width_phase(self) -> Tensor:
        return self.held_width_hz


# ── coordinates ─────────────────────────────────────────────────────────────


def natural_start(case: CruiseCase) -> dict[str, np.ndarray]:
    """Restart 0, the incumbent data-driven start (:meth:`FlightV4Model`'s own:
    ``measured.init``, the phase pedestal at ``data.pedestal``), as NATURAL values:
    the model coordinates except ``alpha_m``, ``s2P``, ``W`` in place of
    ``u_alpha_m``, ``u_s2P``, ``u_W``."""
    init = {k: np.array(v, copy=True) for k, v in case.measured.init.items()}
    ped = case.data.pedestal
    s2p = np.asarray(ped["sigma2_phase"], dtype=np.float64)
    nat = {k: v for k, v in init.items() if k != "u_alpha_m"}
    nat.update(
        alpha_m=np.asarray(
            V4.ALPHA_MOTOR_MAX * math.tanh(float(init["u_alpha_m"]) / V4.ALPHA_MOTOR_MAX)
        ),
        s2P=s2p,
        W=V4.pedestal_width(np.asarray(ped["gamma_phase_hz"], dtype=np.float64), s2p),
    )
    return nat


def natural_from_payload(pay: dict[str, Any]) -> dict[str, np.ndarray]:
    """Natural values of a ``noise-v4-fit/3`` flight payload (with its ``nu`` /
    ``sigma_c`` blocks when present)."""
    raw = FV.init_from_payload(pay)
    ped = pay["params"]["pedestal"]
    nat = {k: v for k, v in raw.items() if k not in ("u_alpha_m", "u_s2P", "u_W")}
    nat.update(
        alpha_m=np.asarray(float(pay["params"]["alpha_motor"])),
        s2P=np.asarray(ped["sigma2_phase"], dtype=np.float64),
        W=np.asarray(ped["width_phase_hz"], dtype=np.float64),
    )
    if pay.get("nu"):
        nat["log_nu"] = np.asarray(pay["nu"]["log_nu"], dtype=np.float64)
    if pay.get("sigma_c"):
        nat["log_sigma_c"] = np.asarray(pay["sigma_c"]["log_sigma_c"], dtype=np.float64)
    if pay.get("sl") and pay["sl"].get("hyper"):
        for key, val in pay["sl"]["hyper"].items():
            nat[key] = np.asarray(val, dtype=np.float64)
    return nat


def coords_from_natural(nat: dict[str, Any], arm: str) -> dict[str, np.ndarray]:
    """The arm's model coordinates of natural values (``log_nu``/``log_sigma_c``
    stay natural; :class:`Fit` boxes them)."""
    unc = ARM_SPEC[arm]["uncapped"]
    out = {
        k: np.asarray(v, dtype=np.float64)
        for k, v in nat.items()
        if k not in ("alpha_m", "s2P", "W")
    }
    a = float(nat["alpha_m"])
    s2 = np.asarray(nat["s2P"], dtype=np.float64)
    w = np.asarray(nat["W"], dtype=np.float64)
    if unc:
        out["u_alpha_m"] = np.asarray(a)
        out["u_s2P"] = _uncapped(_under(s2, UNCAPPED_S2P_MAX), UNCAPPED_S2P_MAX)
        out["u_W"] = np.log(np.maximum(w, 1e-12))
    else:
        out["u_alpha_m"] = FV.alpha_m_coord(a)
        out["u_s2P"] = _uncapped(_under(s2, V4.PHASE_SIGMA2_MAX), V4.PHASE_SIGMA2_MAX)
        out["u_W"] = _uncapped(_under(w, V4.W_MAX_HZ), V4.W_MAX_HZ)
    return out


def pinned_coords(arm: str) -> dict[str, np.ndarray]:
    """The coordinates of :data:`PINNED_KEYS` at :data:`PINNED_LAWS` (``u_blo``,
    ``u_bhi`` only nominal: :class:`PinnedV4Model` overrides ``b0``/``b1``)."""
    a_m = PINNED_LAWS["alpha_m"]
    u_lo, u_hi = V4.floor_coords(PINNED_LAWS["b0"], PINNED_LAWS["b1"])
    return dict(
        alpha_a=np.asarray(PINNED_LAWS["alpha_a"]),
        u_alpha_m=np.asarray(a_m) if ARM_SPEC[arm]["uncapped"] else FV.alpha_m_coord(a_m),
        u_blo=np.asarray(u_lo),
        u_bhi=np.asarray(u_hi),
        a_sigma=np.asarray(PINNED_LAWS["a_sigma"]),
        log_s=np.asarray(math.log(PINNED_LAWS["s"])),
    )


# ── the fit wrapper ─────────────────────────────────────────────────────────


class Fit:
    """:class:`FlightV4Model` + one arm on one :class:`.data.CruiseCase`.

    ``init``: the arm's model coordinates (:func:`coords_from_natural`) plus
    optional natural ``log_nu`` ``(n_classes,)`` / ``log_sigma_c`` ``(2,)``;
    ``None`` is restart 0 (:func:`natural_start`, ``log nu = log 10``,
    ``log sigma_c = log 0.2``). ``qsl`` (QSL arms only, required there): the
    dispersion record of :func:`measure_qsl` (``phi`` per class, every
    ``phi >= 1``) plus its provenance; ``eta = 1 / phi`` is filled in."""

    def __init__(
        self,
        case: CruiseCase,
        arm: str,
        *,
        init: dict[str, Any] | None = None,
        qsl: dict[str, Any] | None = None,
    ):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        self.case, self.arm = case, arm
        self.spec = ARM_SPEC[arm]
        start = coords_from_natural(natural_start(case), arm) if init is None else dict(init)
        if self.spec["pinned"]:
            start.update(pinned_coords(arm))
            cls = PinnedUncappedV4Model if self.spec["uncapped"] else PinnedV4Model
        else:
            cls = UncappedV4Model if self.spec["uncapped"] else FV.FlightV4Model
        held: tuple[str, ...] = ()
        model_kw: dict[str, Any] = {}
        if self.spec["held_width"]:
            if not self.spec["pinned"] or self.spec["uncapped"]:
                raise ValueError(f"arm {arm}: held widths are defined for capped pinned arms only")
            w = held_width_for(case, arm)
            start["u_W"] = _uncapped(_under(w, V4.W_MAX_HZ), V4.W_MAX_HZ)
            model_kw["held_width_hz"] = w
            cls, held = HeldWidthPinnedV4Model, ("u_W",)
        self.model = cls(
            case.data, case.measured, kappa=0.0, init=start, free_phase_pedestal=True, **model_kw
        )
        #: Model coordinates held out of the flat vector (never moved): the pinned
        #: laws and, for the ``held_width`` arms, ``u_W``.
        self.pinned = (PINNED_KEYS if self.spec["pinned"] else ()) + held
        for k in self.pinned:
            self.model.params[k].requires_grad_(False)
        batch = case.batch
        dev, dt = batch.power.device, torch.float64
        self.device = dev
        self.groups = GR.build_groups(
            case.frame_window, case.frame_rps, batch.grid.freqs_hz, np.asarray(batch.band.cpu())
        )
        gm = self.groups
        self.band_idx = torch.as_tensor(gm.band_idx, device=dev)
        a = np.asarray(batch.weights.detach().cpu(), dtype=np.float64)
        m = int(batch.n_mics)
        if self.spec["weight"] == "a":
            w = np.broadcast_to(a[:, None], (a.size, gm.band_idx.size))
        elif self.spec["weight"] == "kappa":
            w = np.broadcast_to(GR.kappa(a, m), (a.size, gm.band_idx.size))
        else:
            w = GR.kappa(a, m, np.asarray(case.m_eff)[gm.band_idx])
        self.w_cell = torch.as_tensor(np.ascontiguousarray(w), dtype=dt, device=dev)  # (n_c, Fb)
        self.extra: dict[str, Tensor] = {}
        if self.spec["cw"]:
            ln = np.full(gm.n_classes, LOG_NU_PRIOR[0]) if init is None or "log_nu" not in init \
                else np.asarray(init["log_nu"], dtype=np.float64)  # fmt: skip
            self.extra["log_nu"] = torch.tensor(_unbox(ln, LOG_NU_BOX), dtype=dt, device=dev)
            k_g = np.bincount(gm.cell_group.ravel(), weights=w.ravel(), minlength=gm.n_groups) * m
            self.k_g = torch.as_tensor(k_g, dtype=dt, device=dev)
            self.g_class = torch.as_tensor(gm.group_class, device=dev)
        if self.spec["two_level"]:
            ls = np.full(2, LOG_SIGMA_C_PRIOR[0]) if init is None or "log_sigma_c" not in init \
                else np.asarray(init["log_sigma_c"], dtype=np.float64)  # fmt: skip
            self.extra["log_sigma_c"] = torch.tensor(
                _unbox(ls, LOG_SIGMA_C_BOX), dtype=dt, device=dev
            )
        if self.spec["sl"]:
            self._init_sl(init, w, m)
        self.qsl: dict[str, Any] | None = None
        if self.spec["qsl"]:
            self._init_qsl(qsl, w, m)
        elif qsl is not None:
            raise ValueError(f"arm {arm} takes no qsl record")
        for t in self.extra.values():
            t.requires_grad_(True)
        self.blocks = self._block_slices()
        self.record: dict[str, Any] = {}

    def _init_frame_groups(self, w: np.ndarray, m: int) -> tuple[np.ndarray, ...]:
        """Frame-level groups ``(kind, index, frame)``, every microphone: the cell
        map ``cell_fg``, ``k_fg`` (``K_g = M sum_{(q, f) in g} w``) and ``fg_block``;
        returns each group's ``(kind, index, frame, class)``."""
        gm = self.groups
        kind = gm.group_kind[gm.cell_group]
        index = gm.group_index[gm.cell_group]
        n_c = kind.shape[0]
        key = (np.arange(n_c)[:, None] * 2 + kind) * 1_000_000 + index
        uniq, inv = np.unique(key.ravel(), return_inverse=True)
        self.cell_fg = inv.reshape(key.shape).astype(np.int64)
        cells = np.bincount(inv, minlength=uniq.size)
        fb = np.asarray(self.case.batch.grid.freqs_hz)[gm.band_idx]
        f_mean = np.bincount(inv, weights=np.broadcast_to(fb, key.shape).ravel(),
                             minlength=uniq.size) / cells  # fmt: skip
        fg_frame = uniq // 2_000_000
        fg_kind = (uniq // 1_000_000) % 2
        fg_index = uniq % 1_000_000
        fg_cls = np.where(fg_kind == GR.LINE, GR._line_class(fg_index), GR._gap_class(f_mean))
        self.fg_block = gm.frame_block[fg_frame]
        k_fg = np.bincount(inv, weights=np.asarray(w).ravel(), minlength=uniq.size) * m
        self.k_fg = torch.as_tensor(k_fg, dtype=torch.float64, device=self.device)
        return fg_kind, fg_index, fg_frame, fg_cls

    def _init_sl(self, init: dict[str, Any] | None, w: np.ndarray, m: int) -> None:
        """Frame-level groups, the :mod:`.level` layout, and the hyperparameters
        (``init`` or the prior means)."""
        from . import level as LV

        gm = self.groups
        fg_kind, fg_index, fg_frame, fg_cls = self._init_frame_groups(w, m)
        self.layout = LV.build_layout(
            fg_kind, fg_index, fg_frame, fg_cls, self.case.frame_window, gm.n_classes
        )
        start = LV.hyper_init(gm.n_classes, np.random.default_rng(0), common=self.spec["common"],
                              from_prior=False)  # fmt: skip
        for k, v in start.items():
            val = v if init is None or k not in init else np.asarray(init[k], dtype=np.float64)
            self.extra[k] = torch.tensor(np.asarray(val, dtype=np.float64), device=self.device)

    def _init_qsl(self, qsl: dict[str, Any] | None, w: np.ndarray, m: int) -> None:
        """Frame-level groups and their ``eta_g = 1 / phi_class(g)``."""
        if qsl is None or "phi" not in qsl:
            raise ValueError(
                f"arm {self.arm} needs qsl=dict(phi=...) per class: "
                + (
                    "start_relative_qsl on the fit split"
                    if self.spec["start_relative"]
                    else "measure_qsl at a pilot fit"
                )  # fmt: skip
            )
        phi = np.asarray(qsl["phi"], dtype=np.float64)
        if phi.shape != (self.groups.n_classes,) or not np.all(np.isfinite(phi) & (phi >= 1.0)):
            raise ValueError(f"qsl phi must be {self.groups.n_classes} finite values >= 1: {phi}")
        eta = 1.0 / phi
        if self.spec["start_relative"]:
            _check_relative_qsl(self.case, self.arm, qsl, phi, eta)
            qsl = deepcopy(qsl)
        *_, fg_cls = self._init_frame_groups(w, m)
        self.qsl = dict(qsl, phi=phi.tolist(), eta=eta.tolist())
        self.eta_fg = torch.as_tensor(eta[fg_cls], dtype=torch.float64, device=self.device)

    # ── parameters ──
    def _model_leaves(self) -> list[tuple[str, Tensor]]:
        return [(k, t) for k, t in self.model.params.items() if k not in self.pinned]

    def _leaves(self) -> list[tuple[str, Tensor]]:
        return self._model_leaves() + list(self.extra.items())

    def names(self) -> list[tuple[str, int]]:
        return [(k, int(t.numel())) for k, t in self._leaves()]

    def get_flat(self) -> Tensor:
        return torch.cat([t.detach().reshape(-1) for _, t in self._leaves()]).clone()

    def set_flat(self, x: Tensor) -> None:
        x = torch.as_tensor(x, dtype=torch.float64, device=self.device)
        i = 0
        with torch.no_grad():
            for _, t in self._leaves():
                n = t.numel()
                t.copy_(x[i : i + n].reshape(t.shape))
                i += n
        if i != x.numel():
            raise ValueError(f"flat vector of {x.numel()} for {i} parameters")

    def log_nu(self) -> Tensor:
        return _box(self.extra["log_nu"], LOG_NU_BOX)

    def log_sigma_c(self) -> Tensor:
        return _box(self.extra["log_sigma_c"], LOG_SIGMA_C_BOX)

    def neg_log_prior(self) -> Tensor:
        lp, _ = self.model.log_prior()
        out = -lp
        if "log_nu" in self.extra:
            out = out + (0.5 * ((self.log_nu() - LOG_NU_PRIOR[0]) / LOG_NU_PRIOR[1]) ** 2).sum()
        if "log_sigma_c" in self.extra:
            mu, sd = LOG_SIGMA_C_PRIOR
            out = out + (0.5 * ((self.log_sigma_c() - mu) / sd) ** 2).sum()
        if self.spec["sl"]:
            from . import level as LV

            out = out + LV.hyper_neg_log_prior(self.sl_hyper(), common=self.spec["common"])
        return out

    def sl_hyper(self) -> dict[str, Tensor]:
        return {k: t for k, t in self.extra.items() if k in SL_KEYS}

    # ── blocks and chunks ──
    def _block_slices(self) -> list[slice]:
        fb = self.groups.frame_block
        edges = np.flatnonzero(np.diff(fb)) + 1
        starts = np.concatenate([[0], edges])
        stops = np.concatenate([edges, [fb.size]])
        return [slice(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]

    def block_ids(self) -> np.ndarray:
        return np.asarray(self.groups.frame_block)

    def _chunks(self, per: int = CHUNK_BLOCKS) -> list[slice]:
        b = self.blocks
        return [slice(b[i].start, b[min(i + per, len(b)) - 1].stop) for i in range(0, len(b), per)]

    def _sub(self, sl: slice, batch: MD.SupportBatch | None = None) -> MD.SupportBatch:
        b = self.case.batch if batch is None else batch
        assert b.rate_work is not None
        idx = np.arange(sl.start, sl.stop)
        return replace(
            b,
            power=b.power[:, sl],
            weights=b.weights[sl],
            rate_work=b.rate_work[:, sl],
            frame_window=None if b.frame_window is None else b.frame_window[idx],
            frame_time_s=None if b.frame_time_s is None else b.frame_time_s[idx],
            frame_block=None if b.frame_block is None else b.frame_block[idx],
            chunk_frames=None,
        )

    # ── the data term ──
    def data_term(self, sl: slice) -> Tensor:
        """The arm's data term (no prior) of the frames ``sl`` (whole blocks)."""
        if self.spec["sl"]:
            raise ValueError("the SL arms couple the frames of a window: no per-chunk data term")
        if self.spec["qsl"]:
            uniq, s_g, l_g = self._sl_chunk(sl)
            return l_g.sum() + qsl_group_term(s_g, self.k_fg[uniq], self.eta_fg[uniq]).sum()
        sub = self._sub(sl)
        lam = self.model.forward(sub).index_select(-1, self.band_idx)  # (M, n, Fb)
        obs = sub.power.index_select(-1, self.band_idx)
        w = self.w_cell[sl]  # (n, Fb)
        if not self.spec["cw"]:
            return (w[None] * (obs / lam + torch.log(lam))).sum()
        gid = torch.as_tensor(self.groups.cell_group[sl], device=self.device)
        uniq, local = torch.unique(gid, return_inverse=True)
        n_g = int(uniq.numel())
        flat = local.reshape(-1)
        s_g = torch.zeros(n_g, dtype=lam.dtype, device=self.device).index_add(
            0, flat, (w * (obs / lam).sum(dim=0)).reshape(-1)
        )
        l_g = (w[None] * torch.log(lam)).sum()
        k_g = self.k_g[uniq]
        log_nu = self.log_nu()[self.g_class[uniq]]
        if not self.spec["two_level"]:
            return l_g + cw_group_term(s_g, k_g, log_nu).sum()
        gm = self.groups
        g_np = uniq.cpu().numpy()
        bk_key = gm.group_block[g_np] * 2 + gm.group_kind[g_np]
        bk_u, bk = np.unique(bk_key, return_inverse=True)
        bk_t = torch.as_tensor(bk, device=self.device)
        log_sig = self.log_sigma_c()[torch.as_tensor(bk_u % 2, device=self.device)]
        nu = torch.exp(log_nu)
        rest = -(torch.lgamma(nu + k_g) - torch.lgamma(nu)).sum()
        return l_g + rest + cw2_block_term(s_g, k_g, log_nu, bk_t, int(bk_u.size), log_sig).sum()

    # ── the SL arms (level part: :mod:`.level`) ──
    def _sl_chunk(self, sl: slice) -> tuple[Tensor, Tensor, Tensor]:
        """``(frame-group ids, S_g, sum_{c in g} kappa log L)`` of the frames ``sl``."""
        sub = self._sub(sl)
        lam = self.model.forward(sub).index_select(-1, self.band_idx)
        obs = sub.power.index_select(-1, self.band_idx)
        w = self.w_cell[sl]
        gid = torch.as_tensor(self.cell_fg[sl], device=self.device)
        uniq, local = torch.unique(gid, return_inverse=True)
        flat = local.reshape(-1)
        zero = torch.zeros(int(uniq.numel()), dtype=lam.dtype, device=self.device)
        s_g = zero.index_add(0, flat, (w * (obs / lam).sum(dim=0)).reshape(-1))
        l_g = zero.index_add(0, flat, (w * torch.log(lam).sum(dim=0)).reshape(-1))
        return uniq, s_g, l_g

    def _sl_totals(self) -> tuple[Tensor, Tensor]:
        """``(S_g, sum kappa log L)`` of every frame group, no graph."""
        n = int(self.k_fg.numel())
        s = torch.zeros(n, dtype=torch.float64, device=self.device)
        lsum = torch.zeros_like(s)
        with torch.no_grad():
            for sl in self._chunks():
                uniq, s_g, l_g = self._sl_chunk(sl)
                s[uniq], lsum[uniq] = s_g, l_g
        return s, lsum

    def _sl_level(self, s: Tensor) -> tuple[Tensor, Tensor]:
        from . import level as LV

        return LV.level_nll(s, self.k_fg, self.layout, self.sl_hyper(),
                            common=self.spec["common"], centre=self.spec["centre"])  # fmt: skip

    def _sl_data(self) -> tuple[float, Tensor, Tensor]:
        """``(shape + level, S_g, per-frame level terms)`` without gradient."""
        from . import level as LV

        s, lsum = self._sl_totals()
        with torch.no_grad():
            lev, per_frame = self._sl_level(s)
            return float(LV.shape_part(lsum, s, self.k_fg) + lev), s, per_frame

    def sl_amplitude(self) -> dict[str, Any]:
        """Level hyperparameters and the line classes' amplitude process
        (:func:`.level.derived_amplitude`): ``w_r`` the rotors' shares of each
        order's power at the fitted profile, mic-mean geometry gain and
        frame-mean speed^alpha_a, ``sum_r w_r^2`` averaged over the class's
        orders; ``hop_s`` the pool-frame hop; the wander-held pedestal beside."""
        from experiments.noise_model import spectrum as SP

        from . import level as LV

        with torch.no_grad():
            hyper = {k: t.detach().cpu().numpy() for k, t in self.sl_hyper().items()}
            vals = self.model.values()
            p_a = vals["p_a"].cpu().numpy()
            alpha = float(vals["alpha_a"])
        grid = self.model.grid
        hop_s = (
            float(grid.hop)
            * int(self.case.batch.diagnostics.get("frame_stride", 1))
            / float(grid.sr)
        )
        gbar = (10.0 ** (np.asarray(self.case.data.geometry_db) / 10.0)).mean(axis=1)
        sbar = np.asarray(self.case.frame_rps).mean(axis=1) / float(SP.AMP_RPS_REF)
        pw = 10.0 ** (p_a / 10.0) * (gbar * sbar**alpha)[:, None]
        sw2 = ((pw / pw.sum(axis=0, keepdims=True)) ** 2).sum(axis=0)
        kcls = GR._line_class(np.arange(1, sw2.size + 1))
        ped = self.case.data.pedestal
        n_line = len(GR.ORDER_GROUPS)
        sum_w2 = np.full(n_line, np.nan)
        held_s2 = np.full(n_line, np.nan)
        held_g = np.full(n_line, np.nan)
        for c in range(n_line):
            sel = kcls == c
            if np.any(sel):
                sum_w2[c] = float(np.mean(sw2[sel]))
                held_s2[c] = float(np.mean(np.asarray(ped["sigma2_amp"])[sel]))
                held_g[c] = float(np.mean(np.asarray(ped["gamma_amp_hz"])[sel]))
        der = LV.derived_amplitude(hyper, sum_w2, hop_s)
        return dict(
            {k: (np.asarray(v).tolist() if not isinstance(v, list) else v) for k, v in der.items()},
            all_classes=list(GR.CLASS_NAMES),
            phi=np.exp(hyper["sl_log_phi"]).tolist(),
            v_all=np.exp(hyper["sl_log_v"]).tolist(),
            rho_all=(1.0 / (1.0 + np.exp(-hyper["sl_logit_rho"]))).tolist(),
            common=None
            if "sl_common" not in hyper
            else dict(
                kinds=["line", "gap"],
                v_c=np.exp(hyper["sl_common"][0::2]).tolist(),
                rho_c=(1.0 / (1.0 + np.exp(-hyper["sl_common"][1::2]))).tolist(),
            ),
            hop_s=hop_s,
            sum_w2=sum_w2.tolist(),
            wander_held=dict(sigma2_amp=held_s2.tolist(), gamma_amp_hz=held_g.tolist()),
            hyper={k: np.asarray(v).tolist() for k, v in hyper.items()},
        )

    # ── evaluation ──
    def _zero_grad(self) -> None:
        for _, t in self._leaves():
            if t.grad is not None:
                t.grad.zero_()

    def _flat_grad(self) -> Tensor:
        return torch.cat(
            [
                (t.grad if t.grad is not None else torch.zeros_like(t)).reshape(-1)
                for _, t in self._leaves()
            ]
        ).clone()

    def value(self) -> float:
        if self.spec["sl"]:
            with torch.no_grad():
                return float(self.neg_log_prior()) + self._sl_data()[0]
        with torch.no_grad():
            tot = self.neg_log_prior()
            for sl in self._chunks():
                tot = tot + self.data_term(sl)
        return float(tot)

    def data_value(self) -> float:
        """The arm's data term (no prior) over every frame."""
        if self.spec["sl"]:
            return self._sl_data()[0]
        with torch.no_grad():
            return float(sum(float(self.data_term(sl)) for sl in self._chunks()))

    def mean_power_factor(self) -> Tensor | None:
        """``(n_c, F)`` per-cell factor from a ``centre="median"`` arm's forward (the
        median spectrum) to the mean power: ``exp((v + v_c)/2)`` of the cell's
        frame-level group (:func:`.level.group_mean_log_offset`, the grouping of
        :func:`.level.level_nll`); cells in no group (off the band) keep 1.
        ``None`` for mean-centred arms."""
        from . import level as LV

        if self.spec["centre"] != "median":
            return None
        with torch.no_grad():
            off = LV.group_mean_log_offset(self.layout, self.sl_hyper(), common=self.spec["common"])
            b = self.case.batch
            fac = torch.ones(b.power.shape[1:], dtype=torch.float64, device=self.device)
            fac[:, self.band_idx] = torch.exp(
                off[torch.as_tensor(self.cell_fg, device=self.device)]
            )
        return fac

    def _factor(self, batch: MD.SupportBatch | None, convention: str) -> Tensor | None:
        if convention not in ("mean", "median"):
            raise ValueError(f"convention must be 'mean' or 'median', got {convention!r}")
        if convention == "median" or self.spec["centre"] != "median":
            return None
        if batch is not None and batch is not self.case.batch:
            raise ValueError("the mean-power factor is defined on the case's own frames only")
        return self.mean_power_factor()

    def whittle_cells(self, *, convention: str = "mean") -> tuple[float, int]:
        """``(sum_c [I/L + log L], n_cells)``: the UNWEIGHTED cell Whittle, ``L`` in
        the mean-power convention (or the forward with ``convention="median"``)."""
        fac = self._factor(None, convention)
        tot = 0.0
        with torch.no_grad():
            for sl in self._chunks():
                sub = self._sub(sl)
                lam = self.model.forward(sub).index_select(-1, self.band_idx)
                if fac is not None:
                    lam = lam * fac[sl].index_select(-1, self.band_idx)
                obs = sub.power.index_select(-1, self.band_idx)
                tot += float((obs / lam + torch.log(lam)).sum())
        return tot, int(self.case.batch.n_cells)

    def iter_ratios(self) -> Any:
        """Yield ``(frames slice, I / L)`` per chunk, ``I / L`` ``(M, n, Fb)`` on the band."""
        with torch.no_grad():
            for sl in self._chunks():
                sub = self._sub(sl)
                lam = self.model.forward(sub).index_select(-1, self.band_idx)
                yield sl, sub.power.index_select(-1, self.band_idx) / lam

    def frame_totals(self, *, kappa: bool = False) -> dict[str, np.ndarray]:
        """Frame-level group totals at the current parameters: one row per
        ``(frame, kind, index)`` present, ``S = sum_{m, f} w I / L`` and
        ``K = sum_{m, f} w`` with the arm's cell weights ``w`` (``a_q`` for O0
        arms, ``kappa`` otherwise; O1's ``kappa`` (``M_eff = 1``) for any arm with
        ``kappa=True``), ``cells`` the (m, f) cell count, plus
        ``kind``, ``index``, ``frame``, ``window``, ``block`` and ``cls``
        (:data:`.groups.CLASS_NAMES`; the class of the frame's own mean
        frequency for gap rows)."""
        gm = self.groups
        m = int(self.case.batch.n_mics)
        kind = gm.group_kind[gm.cell_group]
        index = gm.group_index[gm.cell_group]
        n_c = kind.shape[0]
        key = (np.arange(n_c)[:, None] * 2 + kind) * 1_000_000 + index
        uniq, inv = np.unique(key.ravel(), return_inverse=True)
        if kappa:
            a = np.asarray(self.case.batch.weights.detach().cpu(), dtype=np.float64)
            w = np.ascontiguousarray(np.broadcast_to(GR.kappa(a, m), kind.shape))
        else:
            w = self.w_cell.detach().cpu().numpy()
        s = np.zeros(uniq.size)
        for sl, r in self.iter_ratios():
            rs = r.sum(dim=0).detach().cpu().numpy() * w[sl]
            s += np.bincount(inv.reshape(key.shape)[sl].ravel(), weights=rs.ravel(),
                             minlength=uniq.size)  # fmt: skip
        k = np.bincount(inv, weights=w.ravel(), minlength=uniq.size) * m
        cells = np.bincount(inv, minlength=uniq.size) * m
        fb = np.asarray(self.case.batch.grid.freqs_hz)[gm.band_idx]
        fmean = np.bincount(inv, weights=np.broadcast_to(fb, key.shape).ravel(),
                            minlength=uniq.size) / (cells / m)  # fmt: skip
        frame = uniq // 2_000_000
        r_kind = (uniq // 1_000_000) % 2
        r_index = uniq % 1_000_000
        cls = np.where(r_kind == GR.LINE, GR._line_class(r_index), GR._gap_class(fmean))
        return dict(
            S=s, K=k, cells=cells.astype(np.int64), kind=r_kind, index=r_index, frame=frame,
            window=np.asarray(self.case.frame_window)[frame], block=gm.frame_block[frame],
            cls=cls, freq=fmean,
        )  # fmt: skip

    def value_and_grad(self) -> tuple[float, Tensor]:
        """Full objective (data + ``-log p``) and its gradient in :meth:`get_flat` order."""
        self._zero_grad()
        with torch.enable_grad():
            nlp = self.neg_log_prior()
            nlp.backward()
            tot = float(nlp.detach())
            if self.spec["sl"]:
                # pass 1 (no graph): S_g; the level NLL and its gradient in S_g (and
                # the hyperparameters); pass 2 per chunk: shape + (dL/dS) . S(theta)
                s, _ = self._sl_totals()
                leaf = s.clone().requires_grad_(True)
                lev, _ = self._sl_level(leaf)
                lev.backward()
                assert leaf.grad is not None
                d_s = leaf.grad
                tot += float(lev.detach())
                for sl in self._chunks():
                    uniq, s_g, l_g = self._sl_chunk(sl)
                    shape = (l_g + self.k_fg[uniq] * torch.log(s_g)).sum()
                    (shape + (d_s[uniq] * s_g).sum()).backward()
                    tot += float(shape.detach())
                return tot, self._flat_grad()
            for sl in self._chunks():
                d = self.data_term(sl)
                d.backward()
                tot += float(d.detach())
        return tot, self._flat_grad()

    def prior_grad(self) -> Tensor:
        self._zero_grad()
        with torch.enable_grad():
            self.neg_log_prior().backward()
        return self._flat_grad()

    def block_terms(self) -> np.ndarray:
        """``(B,)`` each time block's data term (no prior); the SL level part is
        attributed to blocks through its per-frame terms."""
        if not self.spec["sl"]:
            with torch.no_grad():
                return np.array([float(self.data_term(sl)) for sl in self.blocks])
        s, lsum = self._sl_totals()
        with torch.no_grad():
            _, per_frame = self._sl_level(s)
            shape = (lsum + self.k_fg * torch.log(s)).cpu().numpy()
        out = np.bincount(self.fg_block, weights=shape, minlength=self.groups.n_blocks)
        return out + np.bincount(self.groups.frame_block, weights=per_frame.cpu().numpy(),
                                 minlength=self.groups.n_blocks)  # fmt: skip

    def block_grads(self) -> Tensor:
        """``(B, p)`` gradient of each time block's data term (no prior)."""
        if self.spec["sl"]:
            return self._sl_block_grads()
        rows = []
        for sl in self.blocks:
            self._zero_grad()
            with torch.enable_grad():
                self.data_term(sl).backward()
            rows.append(self._flat_grad())
        self._zero_grad()
        return torch.stack(rows)

    def _sl_block_grads(self) -> Tensor:
        """SL: block ``b``'s term is its frames' shape part plus its frames'
        level terms, which reach the model through every earlier ``S_g`` of the
        window. One level backward per block gives ``dL_b / d(S, hyper)``; per
        chunk one batched VJP through the forward model (a loop if the
        forward does not batch) gives every block's model-parameter row."""
        n_b = self.groups.n_blocks
        model_leaves = [t for _, t in self._model_leaves()]
        hyper_keys = list(self.sl_hyper())
        s, _ = self._sl_totals()
        fb = torch.as_tensor(self.groups.frame_block, device=self.device)
        with torch.enable_grad():
            leaf = s.clone().requires_grad_(True)
            _, per_frame = self._sl_level(leaf)
            lb = torch.zeros(n_b, dtype=torch.float64, device=self.device).index_add(
                0, fb, per_frame
            )
            j_s = torch.zeros(n_b, leaf.numel(), dtype=torch.float64, device=self.device)
            j_h = []
            for b in range(n_b):
                gs = torch.autograd.grad(lb[b], [leaf] + [self.extra[k] for k in hyper_keys],
                                         retain_graph=True, allow_unused=True)  # fmt: skip
                if gs[0] is not None:
                    j_s[b] = gs[0]
                j_h.append(
                    torch.cat(
                        [
                            (g if g is not None else torch.zeros_like(self.extra[k])).reshape(-1)
                            for g, k in zip(gs[1:], hyper_keys, strict=True)
                        ]
                    )
                )
            rows = torch.zeros(n_b, sum(int(t.numel()) for t in model_leaves),
                               dtype=torch.float64, device=self.device)  # fmt: skip

            def flat(gs: Any, n: int) -> Tensor:
                return torch.cat(
                    [
                        (g if g is not None else torch.zeros(n, *t.shape, dtype=torch.float64,
                                                             device=self.device)).reshape(n, -1)
                        for g, t in zip(gs, model_leaves, strict=True)
                    ],
                    dim=1,
                )  # fmt: skip

            for sl in self._chunks():
                uniq, s_g, l_g = self._sl_chunk(sl)
                shape_g = l_g + self.k_fg[uniq] * torch.log(s_g)
                blk = torch.as_tensor(self.fg_block[uniq.cpu().numpy()], device=self.device)
                ind = torch.nn.functional.one_hot(blk, n_b).T.to(torch.float64)
                vec = torch.cat([ind, j_s[:, uniq]], dim=1)
                out = torch.cat([shape_g, s_g])
                live = torch.nonzero(vec.abs().sum(dim=1) > 0).reshape(-1)
                try:
                    gs = torch.autograd.grad(out, model_leaves, grad_outputs=vec[live],
                                             is_grads_batched=True, allow_unused=True,
                                             retain_graph=True)  # fmt: skip
                    part = flat(gs, int(live.numel()))
                except (RuntimeError, NotImplementedError):
                    part = torch.cat(
                        [
                            flat([None if g is None else g[None] for g in torch.autograd.grad(
                                out, model_leaves, grad_outputs=vec[b], allow_unused=True,
                                retain_graph=True)], 1)
                            for b in live.tolist()
                        ]
                    )  # fmt: skip
                rows[live] += part
        self._zero_grad()
        return torch.cat([rows, torch.stack(j_h)], dim=1)

    def prior_var(self) -> Tensor:
        """``(p,)`` prior variance of each flat coordinate; ``inf`` where the prior
        is not Gaussian in that coordinate (``u_blo/u_bhi`` softplus edges, ``u_W``
        half-normal, the boxed ``log_nu``/``log_sigma_c``). Hierarchical profiles
        get their marginal variance; capped coordinates the variance of the
        quantity they map to below the cap."""
        c4, rot, line = V4.C4_SD_DB**2, V4.PROFILE_ROTOR_SD_DB**2, V4.PROFILE_LINE_SD_DB**2
        var = dict(
            p_a=c4 + rot + line, pbar_a=c4, c_a=rot, p_m=c4 + rot + line, pbar_m=c4, c_m=rot,
            alpha_a=V4.ALPHA_AERO[1] ** 2, u_alpha_m=V4.ALPHA_MOTOR[1] ** 2, u_blo=math.inf,
            u_bhi=math.inf, z=1.0, log_s=FV.STATIC_SHARE_LN[1] ** 2,
            log_sigma_nu=V4.FLIGHT_SIGMA_NU_LN[1] ** 2, a_sigma=V4.FLIGHT_A_SIGMA[1] ** 2,
            u_s2P=V4.PHASE_SIGMA2_LN[1] ** 2, u_W=math.inf, log_nu=math.inf,
            log_sigma_c=math.inf, sl_log_v=1.5**2, sl_logit_rho=1.5**2, sl_log_phi=1.5**2,
            sl_common=np.array([2.0, 1.5, 2.0, 1.5]) ** 2,
        )  # fmt: skip
        return torch.cat(
            [
                torch.as_tensor(
                    np.broadcast_to(np.asarray(var[k], dtype=np.float64), (n,)).copy(),
                    device=self.device,
                )  # fmt: skip
                for k, n in self.names()
            ]
        )

    def expected_mic_mean(
        self, batch: MD.SupportBatch | None = None, *, convention: str = "mean"
    ) -> Tensor:
        """``(n_c, F)`` mic-mean expected spectrum of ``batch`` (default: the case's),
        mean-power convention unless ``convention="median"`` (see the module notes)."""
        b = self.case.batch if batch is None else batch
        fac = self._factor(batch, convention)
        n = int(b.power.shape[1])
        step = CHUNK_BLOCKS * GR.BLOCK_FRAMES
        with torch.no_grad():
            e = torch.cat(
                [
                    self.model.forward(self._sub(slice(i, min(i + step, n)), b)).mean(dim=0)
                    for i in range(0, n, step)
                ]
            )
        return e if fac is None else e * fac

    def floor_mic_mean(
        self, batch: MD.SupportBatch | None = None, *, convention: str = "mean"
    ) -> Tensor:
        """``(n_c, F)`` the floor-only part (one floor + static share) of the
        mic-mean expectation (the floor carries no geometry weight), in the same
        convention as :meth:`expected_mic_mean`."""
        b = self.case.batch if batch is None else batch
        fac = self._factor(batch, convention)
        assert b.rate_work is not None
        n = int(b.power.shape[1])
        step = CHUNK_BLOCKS * GR.BLOCK_FRAMES
        out = []
        with torch.no_grad():
            for i in range(0, n, step):
                parts = self.model.components(b.rate_work[:, i : min(i + step, n)])
                out.append((parts["floor"] + parts["floor_s"]) * self.model.grid.transfer_power)
        e = torch.cat(out)
        return e if fac is None else e * fac

    def mean_power_offsets_db(self) -> dict[str, Any]:
        """Per class ``10 log10 e^((v_class + v_c(kind))/2)`` dB: what a median-centred
        level adds to become the mean power."""
        with torch.no_grad():
            h = self.sl_hyper()
            v = torch.exp(h["sl_log_v"]).cpu().numpy()
            vc = (
                torch.exp(h["sl_common"][0::2]).cpu().numpy()
                if self.spec["common"]
                else np.zeros(2)
            )
        kinds = [GR.LINE if c.startswith("line") else GR.GAP for c in GR.CLASS_NAMES]
        db = [
            10.0 / math.log(10.0) * 0.5 * (float(v[i]) + float(vc[k])) for i, k in enumerate(kinds)
        ]
        return dict(
            classes=list(GR.CLASS_NAMES),
            db=db,
            rule="10 log10(exp((v_class + v_c(kind))/2)) dB (= 2.1715 (v_class + v_c)) added "
            "to a median-centred level gives the mean power",
        )

    # ── export ──
    def payload(self) -> dict[str, Any]:
        """The ``noise-v4-fit/3`` payload, the arm, ``nu`` and ``sigma_c``."""
        m = self.model
        with torch.no_grad():
            nlp = float(self.neg_log_prior())
        total = self.value()
        record = dict(
            objective=dict(
                arm=self.arm,
                total_nats=total,
                data_nats=total - nlp,
                neg_log_prior_nats=nlp,
                n_cells=int(self.case.batch.n_cells),
                total_per_cell=total / max(1, int(self.case.batch.n_cells)),
                exposure_scale=self.case.batch.exposure_scale,
            ),
            optimiser=dict(self.record),
        )
        with torch.no_grad():
            pay = FV.payload(m, record, channel_gains=self.case.gains)
        cs_rig = self.case.meta.get("rig", "michaels")
        if self.case.case in ("d3set", "d3hover"):
            pay.update(rig=cs_rig, rotor_order=["MOTOR_1", "MOTOR_2", "MOTOR_3", "MOTOR_4"],
                       motor_poles="unknown; no separate electromagnetic line family")  # fmt: skip
        elif self.case.case in ("nov18", "nov22"):
            pay.update(rig=cs_rig, rotor_order=["RFront", "LFront", "LBack", "RBack"])
            pay["params"]["mic_response"]["geometry_rule"] = (
                "none asserted: Delta G_rm = 0; the per-band L/R difference is array_response"
            )
        pay["arm"] = self.arm
        pay["uncapped"] = bool(self.spec["uncapped"])
        pay["pinned"] = (
            dict(laws=dict(PINNED_LAWS), coords=list(self.pinned)) if self.pinned else None
        )
        pay["nu"] = (
            dict(
                classes=list(GR.CLASS_NAMES),
                log_nu=self.log_nu().detach().cpu().numpy().tolist(),
                nu=torch.exp(self.log_nu()).detach().cpu().numpy().tolist(),
                n_groups=np.bincount(self.groups.group_class, minlength=self.groups.n_classes)
                .astype(int)
                .tolist(),
            )
            if "log_nu" in self.extra
            else None
        )
        pay["sigma_c"] = (
            dict(kinds=["line", "gap"], log_sigma_c=self.log_sigma_c().detach().cpu().tolist())
            if "log_sigma_c" in self.extra
            else None
        )
        sl = dict(self.sl_amplitude(), centre=self.spec["centre"]) if self.spec["sl"] else None
        if sl is not None and self.spec["centre"] == "median":
            sl["mean_power_offsets_db"] = self.mean_power_offsets_db()
        pay["sl"] = sl
        pay["qsl"] = (
            deepcopy(self.qsl)
            if self.spec["start_relative"]
            else (None if self.qsl is None else dict(self.qsl))
        )
        pay["held_width"] = (
            _held_width_record(self.case, self.arm, pay["params"]["pedestal"]["width_phase_hz"])
            if self.spec["held_width"]
            else None
        )
        if self.spec.get("width_template") == "blade_nonmultiple":
            pay["params"]["pedestal"]["source"]["phase"] = (
                "sigma2 fitted per order with the usual cap; W fixed by the transferred "
                "held_width template; gamma = W (1 - e^-sigma2) / sigma2"
            )
        return pay

    @classmethod
    def from_payload(
        cls,
        case: CruiseCase,
        arm: str,
        payload: dict[str, Any],
        *,
        qsl: dict[str, Any] | None = None,
    ) -> Fit:
        """``arm`` at ``payload``'s parameters; a QSL arm takes ``qsl`` or else the
        payload's own ``qsl`` record. Normalized-start arms retain their frozen record.
        This uses the standard capped coordinates; replay an exact natural
        endpoint (including an active variance bound) via :class:`.profiled.Profiled`.
        """
        spec = ARM_SPEC[arm]
        if spec["qsl"]:
            saved = payload.get("qsl")
            if spec["start_relative"] and payload.get("arm") == arm:
                if qsl is not None and qsl != saved:
                    raise ValueError(f"cannot replace a {arm} payload's frozen weights")
                qsl = saved
            elif qsl is None:
                qsl = saved
        nat = natural_from_payload(payload)
        init = coords_from_natural(nat, arm)
        if payload.get("arm") == arm and spec.get("width_template") == "blade_nonmultiple":
            w = held_width_for(case, arm)
            if not np.array_equal(nat["W"], w) or payload.get("held_width") != _held_width_record(
                case, arm, w.tolist()
            ):
                raise ValueError(f"{arm} payload does not match the frozen held-width template")
        return cls(case, arm, init=init, qsl=qsl)


# ── the QSL dispersion ──────────────────────────────────────────────────────


def pilot_arm(payload: dict[str, Any]) -> str:
    """The O0 arm whose forward at ``payload`` is the payload's own (pinned or
    not, capped or uncapped): the arm a QSL pilot is rebuilt with."""
    pinned, unc = bool(payload.get("pinned")), bool(payload.get("uncapped"))
    if pinned and unc:
        raise ValueError("no O0 arm is pinned and uncapped: cannot rebuild this pilot's forward")
    return "O0p" if pinned else ("O0u" if unc else "O0")


def measure_qsl(pilot: Fit) -> dict[str, Any]:
    """The QSL dispersion record at ``pilot``'s forward on its case's frames:
    :func:`.groups.quasi_dispersion` of the frame-level group totals with O1's
    ``kappa`` (:meth:`Fit.frame_totals` ``kappa=True``), whatever the pilot's arm."""
    t = pilot.frame_totals(kappa=True)
    return GR.quasi_dispersion(t["S"], t["K"], t["kind"], t["index"], t["cls"], t["window"],
                               t["block"])  # fmt: skip


def _weights_sha256(phi: list[float], eta: list[float]) -> str:
    from .twin import payload_sha256

    return payload_sha256(dict(classes=list(GR.CLASS_NAMES), phi=phi, eta=eta))


def _check_relative_qsl(
    case: CruiseCase, arm: str, qsl: dict[str, Any], phi: np.ndarray, eta: np.ndarray
) -> None:
    if (
        qsl.get("weight_source") != "normalized_start"
        or qsl.get("estimator") != "normalized"
        or qsl.get("pilot_optimizer_evaluations") != 0
        or qsl.get("fit_case") != case.case
        or qsl.get("fit_split") != "fit"
        or {"pilot_unit", "pilot_payload_sha256"} & qsl.keys()
    ):
        raise ValueError(f"{arm} requires normalized_start weights from this case's fit split")
    if (
        qsl.get("classes") != list(GR.CLASS_NAMES)
        or qsl.get("eta") != eta.tolist()
        or qsl.get("weights_sha256") != _weights_sha256(phi.tolist(), eta.tolist())
    ):
        raise ValueError(f"{arm} frozen class weights do not match their fingerprint")


def _relative_data_sha256(case: CruiseCase) -> str:
    """Exact staged periodograms and support: shapes, dtypes and numeric bytes.

    The digest identifies the numerical input, not a deployment or provider.
    Stream over mics/rotors to bound host memory when the case lives on CUDA.
    """
    from experiments.noise_model.spectrum import FlightGrid

    from .twin import payload_sha256

    b = case.batch
    grid = b.grid
    assert isinstance(grid, FlightGrid)
    h = hashlib.sha256(payload_sha256(dict(
        case=case.case, members=b.members, split=case.split, sr=int(grid.sr),
        n_fft=int(grid.n_fft), hop=int(grid.hop), sr_work=int(grid.sr_work),
    )).encode())  # fmt: skip

    def add(values: np.ndarray | Tensor) -> None:
        a = values.detach().cpu().numpy() if isinstance(values, Tensor) else values
        a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
        h.update(f"{a.dtype.str}:{a.shape}:".encode())
        h.update(memoryview(a).cast("B"))

    for v in (b.band, b.weights, np.asarray(b.grid.freqs_hz), case.frame_window, case.frame_rps):
        add(v)
    assert b.rate_work is not None
    for values in (b.power, b.rate_work):
        h.update(f"{tuple(values.shape)}:".encode())
        for piece in values:
            add(piece)
    return h.hexdigest()


def start_relative_qsl(case: CruiseCase) -> dict[str, Any]:
    """Freeze normalized-start QSL weights from one training forward at the O0p natural start.

    No optimizer, no fitted pilot, and no access to held-out frames. The record
    contains the normalized estimator and the legacy diagnostic on the same
    frame totals. ``start_sha256`` authenticates the initial O0p coordinates
    (including pinned laws and the held physical template at that start);
    ``weights_sha256`` authenticates the ordered final class weights.
    """
    from .twin import payload_sha256

    if case.split != "fit":
        raise ValueError("start_relative_qsl needs the fit split, never held-out observations")
    pilot = Fit(case, "O0p")
    t = pilot.frame_totals(kappa=True)
    cols = tuple(t[k] for k in ("S", "K", "kind", "index", "cls", "window", "block"))
    relative = GR.quasi_dispersion(*cols, estimator="normalized")
    start = dict(
        arm="O0p",
        coords={k: v.detach().cpu().tolist() for k, v in pilot.model.params.items()},
        pinned_laws=PINNED_LAWS,
        geometry_db=np.asarray(case.data.geometry_db).tolist(),
        motor_orders=np.asarray(case.data.motor_orders).tolist(),
        amplitude_pedestal={
            k: np.asarray(case.data.pedestal[k]).tolist() for k in ("sigma2_amp", "gamma_amp_hz")
        },
        floor_mean_db=float(case.measured.floor_mean_db),
        floor_shape_sd_db=float(case.measured.floor_shape_sd_db),
    )
    return dict(
        relative,
        legacy=GR.quasi_dispersion(*cols),
        weight_source="normalized_start",
        pilot_optimizer_evaluations=0,
        fit_case=case.case,
        fit_split=case.split,
        fit_data_sha256=_relative_data_sha256(case),
        start_sha256=payload_sha256(start),
        weights_sha256=_weights_sha256(relative["phi"], relative["eta"]),
    )
