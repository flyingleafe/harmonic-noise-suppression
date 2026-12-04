"""Noise model v4, procedure B: the free-flight rig fit of Michael's drone (MD2).

Authority: ``docs/explainers/noise-model-v4.qmd`` § Procedure B, § Fitting,
§ The model, § The priors. The fit keeps the nv3r4 flight procedure
(``docs/experiments/noise-model-v3.md`` § Round 4; mode ``flight_v3`` with
``--priors v4``) and changes only what v4 changes.

KEPT FROM nv3r4, REUSED NOT COPIED. The pool is one :class:`.model.SupportBatch`
from :func:`.model.flight_batch` (16 kHz, 2048/512 periodic Hann, frames thinned
by 4, composite exposure weights, the channels divided by the measured array
response :class:`.model.ChannelGains` ``band="transfer"``); Adam minibatches are
:func:`.model.batch_slice`, the L-BFGS subset is
:func:`.model.stratified_frames`, the Whittle term is :func:`.model.whittle_risk`
summed over :func:`.model.frame_chunks`; the floor is the nv3r4
:class:`.spectrum.FloorBasis` (14-point spline, measured ``sigma_B``, ``mu`` a
measured constant) through :func:`.spectrum.floor_frames_from_autocov`; the
L-BFGS is :class:`.lbfgs.LBFGS` (strong Wolfe); no wander latents.

WHY A MODULE OF ITS OWN. v4 adds blocks the v2/v3 parameter set
(:class:`.spectrum.V2Params`) and its Pyro site builder cannot express: two
line families, the hierarchical rotor profiles, the two-process pedestal in
place of the Lorentzian ``gamma_rk``, the floor with ``b(f)`` and the
rotor-microphone geometry term. Threading them through ``model.sample_params``
would touch every v2/v3 mode; the forward model here is ~150 lines over the
shared kernels, and the MAP objective is plain torch, as in :mod:`.bench_v4`.

THE FORWARD MODEL (mic ``m``, frame ``n``)::

    E I_m = T(f) [ sum_r g_rm L_r + F_1 + s F_s ],   g_rm = 10^{Delta G_rm / 10}

* ``L_r``: rotor ``r``'s aerodynamic lines at every ``k`` (power
  ``2 10^{p^a_rk/10}``, envelope ``s_r(t)^{alpha^a/2}``, lag law shaft x
  amplitude-OU x phase-OU) plus its motor lines at ``k = 3 p n`` (``p^m_rn``,
  ``s^{alpha^m/2}``, shaft only), summed in the lag domain through each order's
  unit-atom autocorrelation exactly as :func:`.spectrum._line_sum_unit_autocorr`;
* ``F_1``: ONE floor for the rig (decision 2026-10-21, payload
  ``floor.floor_rule = "one_floor_mean_speed"``), driven by the rotor-MEAN
  speed ``sbar(t) = mean_r s_r(t)``: the window kernel of the atom
  ``w(t) sbar(t)^{b0/2}`` on the floor autocovariance, times the frame's
  ``sbar_n^{b1 log2(max(f, 30)/2 kHz)}`` (``sbar_n`` the window's geometric
  mean of ``sbar``); no geometry weight (``Delta G`` is on the lines only).
  A sum of four rotor floors let ``b`` select a rotor (b0 ~ 34 put 97 % of the
  cruise floor on one rotor); ``F_s`` is the same kernel with a unit atom
  (the static share ``s``);
* ``T(f)``: the render chain transfer.

The amplitude pedestal is HELD, from MD2's own block-wander measurement capped
at :func:`.v4_priors.amp_cap`. The phase pedestal is held at the prior medians
by default, or FREED per aerodynamic order (``free_phase_pedestal``): one
``sigma2_phi`` and one width ``W_phi`` per order ``k``, in the bench's capped
coordinates under the bench's truncated priors (:mod:`.bench_v4`). Why free it:
the held median ``sigma2_phi = 1`` puts ``1 - e^{-1} = 63 %`` of every line's
power in its pedestal, while the valleys between the MD2 cruise lines are
~10 dB deeper than that allows (the held v4 fills 100-130 Hz and 200-260 Hz
10 dB too high). The motor lines carry no pedestal either way (shaft only). The
shaft has ``lam`` pinned at :data:`.v4_priors.FLIGHT_LAM` (``b_lam = 0``) and
the speed law ``sigma_nu = sigma_ref s^{a_sigma}`` per rotor and frame (``s``
the rotor's frame speed over ``f_ref``, the window-power-weighted geometric
mean), ``sigma_ref ~`` :data:`.v4_priors.FLIGHT_SIGMA_NU_LN`, ``a_sigma ~``
:data:`.v4_priors.FLIGHT_A_SIGMA`: nv3's per-regime fits gave standby 0.35
rad/s against cruise 3.8, so a flat ``sigma_nu`` fits neither regime.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from data_processing.noise_model.ou import integrated_ou_increment_var
from data_processing.noise_model.resample import AA_PASS_HZ, AA_STOP_HZ
from data_processing.noise_model.v4 import FLOOR_RULE_ONE, LineBand
from data_processing.sources.michaels import ROTOR_ORDER, get_geometry
from experiments.stochastic_fit.revised_phase import (
    MODEL_FLOOR,
    SPEED_FLOOR_RPS,
    floor_geometry,
)

from . import model as MD
from . import spectrum as SP
from . import v4_priors as V4
from .bench_v4 import (
    _capped,
    _gamma_from_width,
    _uncapped,
    _under,
    phase_pedestal_neg_log_prior,
)
from .lbfgs import LBFGS

__all__ = [
    "FlightData",
    "FlightMeasured",
    "FlightV4Model",
    "OptimV4",
    "alpha_m_coord",
    "FLIGHT_V4_MODE",
    "MD2_BLADES",
    "MD2_POLE_PAIRS",
    "STATIC_SHARE_LN",
    "fit_flight",
    "flight_pedestal",
    "geometry_db",
    "joint_k_max",
    "measure",
    "phase_coords",
    "phase_pedestal_free",
    "payload",
    "prepare",
    "reduce_payloads",
]

FLIGHT_V4_MODE = "flight_v4"
#: DJI Matrice 100: two blades, 14-pole (seven pole-pair) motors.
MD2_BLADES = 2
MD2_POLE_PAIRS = 7
#: The static share ``s`` of the flight floor (spec tbl-priors, nv3r4).
STATIC_SHARE_LN = (math.log(2.5e-3), 1.0)
#: ``sigma_B`` is held at least this (nv3r4 ``PriorsV3.floor_shape_sd_min_db``).
FLOOR_SHAPE_SD_MIN_DB = 1.0
#: ``b(f)`` reads the frequency no lower than the band edge (contract).
B_F_LO_HZ = SP.BAND_F_MIN
B_F_REF_HZ = V4.B_F_REF_HZ
#: The half-normal's median as a multiple of its scale.
HALFNORMAL_MEDIAN = 0.6744897501960817
#: Log-space coordinates are held inside +-LOG_BOX (nv3r4 ``fit.LOG_BOX``).
LOG_BOX = 60.0
#: Convergence tolerances (spec § The optimiser, step 5).
TOL_NATS_PER_CELL = 1e-4
#: ``log_sigma2_phase`` / ``log_width_phase`` are tested only when the phase
#: pedestal is free (:meth:`FlightV4Model.snapshot` carries them then).
MOVE_TOL = dict(
    levels_db=0.1,
    exponents=0.02,
    floor_ctrl_db=0.1,
    log_sigma_nu=0.05,
    log_sigma2_phase=0.05,
    log_width_phase=0.05,
)
DEFAULT_WANDER = "results/noise_v3/wander/michaels.json"


def _t(v: Any, ref: Tensor) -> Tensor:
    return torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=torch.float64, device=ref.device)


def _alpha_m(u: Tensor) -> Tensor:
    """``alpha_motor = A tanh(u / A)``, ``A =`` :data:`.v4_priors.ALPHA_MOTOR_MAX`:
    the truncation of its N(0, 2) prior (MAP in ``u`` needs no Jacobian, as for
    the bench's capped coordinates)."""
    return V4.ALPHA_MOTOR_MAX * torch.tanh(u / V4.ALPHA_MOTOR_MAX)


def alpha_m_coord(alpha_m: float) -> np.ndarray:
    """The coordinate ``u`` of :func:`_alpha_m`; values at or past the bound
    start just inside it (0.999 A)."""
    a = V4.ALPHA_MOTOR_MAX
    return np.asarray(a * math.atanh(float(np.clip(alpha_m / a, -0.999, 0.999))))


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


# ── constants of the fit (spec step B1) ─────────────────────────────────────


def geometry_db(mics: list[int] | None = None) -> np.ndarray:
    """``(R, M)`` ``Delta G_rm = G_rm - mean_r G_rm``, ``G = -20 log10 d_rm``.

    Rotor order is :data:`data_processing.sources.michaels.ROTOR_ORDER`, which
    is the label's (the first four ``Motor:Speed:*`` CSV columns)."""
    mic_pos, rotor_pos = get_geometry()
    d = np.linalg.norm(rotor_pos[:, None, :] - mic_pos[None, :, :], axis=-1)  # (R, 8)
    g = -20.0 * np.log10(d)
    dg = g - g.mean(axis=0, keepdims=True)
    return dg if mics is None else dg[:, np.asarray(mics, dtype=np.int64)]


def _by_order(k: np.ndarray, block: dict[str, Any] | None, key: str, pooled: float) -> np.ndarray:
    """A wander value per order from its ``k_edges`` groups (pooled where absent)."""
    if not block:
        return np.full(k.shape, float(pooled))
    edges = np.asarray(block["k_edges"], dtype=np.int64)
    vals = np.asarray(block[key], dtype=np.float64)
    idx = np.clip(np.searchsorted(edges, k, side="right") - 1, 0, vals.size - 1)
    return vals[idx]


def flight_pedestal(k_max: int, *, wander: dict[str, Any]) -> dict[str, np.ndarray]:
    """The HELD pedestal per order ``1..k_max`` (spec § Procedure B).

    Amplitude: ``sigma2 = (sigma_v ln10 / 20)^2`` capped at
    :func:`.v4_priors.amp_cap`, ``gamma = 1 / (2 pi tau_v)`` from the pool's own
    block wander (per order group where measured). Phase: the prior medians,
    ``sigma2 = exp(PHASE_SIGMA2_LN[0])`` and ``gamma`` solving
    :func:`.v4_priors.pedestal_width` at the half-normal median of ``W``."""
    k = np.arange(1, k_max + 1, dtype=np.int64)
    sig_db = _by_order(k, wander.get("sigma_v_db_by_order"), "sigma_db", wander["sigma_v_db"])
    tau_s = _by_order(k, wander.get("tau_v_s_by_order"), "tau_s", wander["tau_v_s"])
    s2a_raw = (sig_db * math.log(10.0) / 20.0) ** 2
    s2a = np.minimum(s2a_raw, V4.amp_cap(k))
    ga = 1.0 / (2.0 * math.pi * tau_s)
    s2p = np.full(k.shape, math.exp(V4.PHASE_SIGMA2_LN[0]))
    w_med = V4.width_scale(k) * HALFNORMAL_MEDIAN
    gp = w_med * (-np.expm1(-s2p)) / s2p
    return dict(
        sigma2_amp=s2a,
        gamma_amp_hz=ga,
        sigma2_phase=s2p,
        gamma_phase_hz=gp,
        sigma2_amp_uncapped=s2a_raw,
    )


def joint_k_max(batch: MD.SupportBatch, *, k_cap: int) -> int:
    """The order count of a pool that joins regimes: the highest order below
    the Nyquist in ANY window (each window's own fastest carrier), capped.

    :func:`.model.flight_batch` reads the pool's fastest carrier, which on a
    standby + cruise pool would drop every standby order above ~81 (the MD2
    motor line k = 84 among them). Orders above a fast window's Nyquist fall
    outside the analysis bins there and contribute nothing but skirts."""
    assert batch.rate_work is not None and batch.frame_window is not None
    fw = np.asarray(batch.frame_window)
    rw = batch.rate_work.detach()
    peak_frame = rw.amax(dim=(0, 2)).cpu().numpy()  # (N,)
    k_w = [
        SP.k_max_for_carrier(float(peak_frame[fw == w].max()), int(batch.grid.sr))
        for w in np.unique(fw)
    ]
    k = min(int(k_cap), int(max(k_w)))
    top = float(peak_frame.max()) * k
    grid = batch.grid
    assert isinstance(grid, SP.FlightGrid)
    if top >= 0.5 * float(grid.sr_work):
        raise ValueError(
            f"order {k} of the fastest carrier sits at {top:.0f} Hz, over the work Nyquist "
            f"{0.5 * grid.sr_work:.0f} Hz: lower --k-cap or raise the work rate"
        )
    return k


@dataclass
class FlightData:
    """The pool and every constant the fit holds (spec step B1)."""

    batch: MD.SupportBatch
    k_max: int
    motor_orders: np.ndarray
    geometry_db: np.ndarray  # (R, M)
    pedestal: dict[str, np.ndarray]
    wander_path: str
    mics: list[int]
    blades: int = MD2_BLADES
    pole_pairs: int = MD2_POLE_PAIRS
    line_band: LineBand | None = None


def train_line_band(batch: MD.SupportBatch, k_max: int) -> tuple[LineBand, np.ndarray]:
    """Support on retained TRAIN frames: any nonzero Hann sample below stop.

    The cubic taper is positive strictly below 8 kHz. The sole zero of the
    periodic Hann is its first sample; it provides no evidence by itself.
    """
    assert batch.rate_work is not None
    rate_min = batch.rate_work[..., 1:].amin(dim=(1, 2)).cpu().numpy()
    eligible = np.arange(1, k_max + 1)[None, :] * rate_min[:, None] < AA_STOP_HZ
    return LineBand(eligible), rate_min


def prepare(
    batch: MD.SupportBatch,
    *,
    k_cap: int,
    mics: list[int] | None = None,
    wander_path: str = DEFAULT_WANDER,
    blades: int = MD2_BLADES,
    pole_pairs: int = MD2_POLE_PAIRS,
) -> FlightData:
    """The flight pool with the joint order count, the geometry and the pedestal."""
    if batch.n_rotors != len(ROTOR_ORDER):
        raise ValueError(f"MD2 has {len(ROTOR_ORDER)} rotors, the labels carry {batch.n_rotors}")
    k = joint_k_max(batch, k_cap=k_cap)
    used = list(range(8)) if mics is None else [int(m) for m in mics]
    if len(used) != batch.n_mics:
        raise ValueError(f"{len(used)} mic indices for a {batch.n_mics}-mic batch")
    wander = json.loads(Path(wander_path).read_text())
    step = 3 * int(pole_pairs)
    return FlightData(
        batch=replace(batch, k_max=k),
        k_max=k,
        motor_orders=np.arange(step, k + 1, step, dtype=np.int64),
        geometry_db=geometry_db(used),
        pedestal=flight_pedestal(k, wander=wander),
        wander_path=str(wander_path),
        mics=used,
        blades=int(blades),
        pole_pairs=int(pole_pairs),
    )


# ── the kernel pieces ───────────────────────────────────────────────────────


def _phase_speed(grid: SP.FlightGrid, rate: Tensor) -> tuple[Tensor, Tensor]:
    """``(phase, speed)`` of a chunk's work-grid carrier: the window-centred
    phase integral (:func:`.spectrum._line_blocks`) and ``rate / f_ref``."""
    with torch.no_grad():
        n_work = int(rate.shape[-1])
        phase = (2.0 * math.pi / float(grid.sr_work)) * torch.cumsum(rate, dim=-1)
        phase = phase - phase[..., n_work // 2 : n_work // 2 + 1]
        speed = rate.clamp_min(SPEED_FLOOR_RPS) / SP.AMP_RPS_REF
    return phase, speed


def _unit_autocorr(
    phase: Tensor, env: Tensor, k: Tensor, n: int, log_half: Tensor | None
) -> tuple[Tensor, Tensor | None]:
    """``(R, k, n_c, n)`` positive-lag autocorrelation of each order's unit
    atom ``env e^{i k phi}`` and, with ``log_half``, its derivative in the
    exponent (:func:`.spectrum._line_sum_unit_autocorr`). No gradient."""
    with torch.no_grad():
        kph = torch.remainder(k[None, :, None, None] * phase[:, None], 2.0 * math.pi)
        unit = torch.polar(env[:, None].expand_as(kph), kph)
        del kph
        return _unit_atom_autocorr(unit, n, None if log_half is None else log_half[:, None])


def _unit_atom_autocorr(
    unit: Tensor, n: int, log_half: Tensor | None
) -> tuple[Tensor, Tensor | None]:
    spec = torch.fft.fft(unit, n=2 * n, dim=-1)
    g = torch.fft.ihfft(spec.real**2 + spec.imag**2, dim=-1)[..., :n]
    dg = None
    if log_half is not None:
        d_spec = torch.fft.fft(unit * log_half, n=2 * n, dim=-1)
        cross = 2.0 * (d_spec.real * spec.real + d_spec.imag * spec.imag)
        del d_spec
        dg = torch.fft.ihfft(cross, n=2 * n, dim=-1)[..., :n]
    return g, dg


def _taper_amplitude(freq: Tensor) -> Tensor:
    """Torch twin of :func:`data_processing.noise_model.v4.line_taper`."""
    x = ((AA_STOP_HZ - freq) / (AA_STOP_HZ - AA_PASS_HZ)).clamp_(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


@torch.no_grad()
def _gated_autocorr(
    phase: Tensor,
    rate: Tensor,
    env: Tensor,
    orders: Tensor,
    rotor: Tensor,
    frame: Tensor,
    log_half: Tensor | None,
) -> tuple[Tensor, Tensor | None]:
    """Packed rotor/order/frame atoms; taper before the FFT, not at the bins."""
    amp = _taper_amplitude(orders[:, None] * rate[rotor, frame])
    amp *= env[rotor, frame]
    kph = torch.remainder(orders[:, None] * phase[rotor, frame], 2.0 * math.pi)
    unit = torch.polar(amp, kph)
    return _unit_atom_autocorr(
        unit, int(rate.shape[-1]), None if log_half is None else log_half[rotor, frame]
    )


def _family_lag_sum(
    grid: SP.FlightGrid,
    phase: Tensor,
    speed: Tensor,
    orders: Tensor,
    power: Tensor,
    sigma2: Tensor,
    v_unit: Tensor,
    ped: Tensor | None,
    alpha: Tensor,
    chunk: int,
) -> Tensor:
    """``(R, n_c, n)`` lag-domain sum of one line family: ``sum_k power_rk
    rho_rkn(tau) G_rkn(tau)`` with ``G`` the unit atom ``w s^{alpha/2} e^{i k phi}``'s
    autocorrelation, ``alpha``'s gradient through the tangent ``dG/d alpha``.
    ``rho`` is built per order chunk: the shaft factor of each rotor and frame
    (:func:`_shaft_frames`, ``sigma2`` ``(R, n_c)``) times the held pedestal
    ``ped`` ``(K, n)`` (``None``: the motor family, shaft only)."""
    n = int(grid.n_fft_work)
    fitted = bool(alpha.requires_grad)
    with torch.no_grad():
        env = torch.sqrt(speed ** alpha.detach()) * grid.window_work
        log_half = 0.5 * torch.log(speed) if fitted else None
    r, n_c = int(speed.shape[0]), int(speed.shape[1])
    lag = torch.zeros(r, n_c, n, dtype=torch.complex128, device=speed.device)
    tangent = torch.zeros_like(lag) if fitted else None
    for c0 in range(0, int(orders.numel()), max(1, int(chunk))):
        c1 = min(c0 + max(1, int(chunk)), int(orders.numel()))
        g, dg = _unit_autocorr(phase, env, orders[c0:c1], n, log_half)
        rho = _shaft_frames(orders[c0:c1], sigma2, v_unit)
        if ped is not None:
            rho = rho * ped[c0:c1, None, :]
        weight = power[:, c0:c1, None, None] * rho
        lag = lag + (g * weight).sum(dim=1)
        if tangent is not None and dg is not None:
            with torch.no_grad():
                tangent += (dg * weight).sum(dim=1)
    if tangent is not None:
        lag = lag + (alpha - alpha.detach()) * tangent
    return lag


def _gated_family_lag_sum(
    grid: SP.FlightGrid,
    phase: Tensor,
    rate: Tensor,
    speed: Tensor,
    rate_min: Tensor,
    orders: Tensor,
    support: Tensor,
    power: Tensor,
    sigma2: Tensor,
    v_unit: Tensor,
    ped: Tensor | None,
    alpha: Tensor,
    chunk: int,
) -> Tensor:
    """As :func:`_family_lag_sum`, FFT only rotor/order/frame atoms with support."""
    r, n_c, n = speed.shape
    fitted = bool(alpha.requires_grad)
    with torch.no_grad():
        env = torch.sqrt(speed ** alpha.detach()) * grid.window_work
        log_half = 0.5 * torch.log(speed) if fitted else None
        rotor, order, frame = (
            support[:, :, None] & (rate_min[:, None] * orders[None, :, None] < AA_STOP_HZ)
        ).nonzero(as_tuple=True)
    lag = torch.zeros(r * n_c, n, dtype=torch.complex128, device=speed.device)
    tangent = torch.zeros_like(lag) if fitted else None
    for sl in _frame_slices(rotor.numel(), max(1, chunk) * r * n_c):
        ri, ki, ni = rotor[sl], order[sl], frame[sl]
        k = orders[ki]
        g, dg = _gated_autocorr(phase, rate, env, k, ri, ni, log_half)
        rho = torch.exp(-0.5 * k[:, None] ** 2 * sigma2[ri, ni, None] * v_unit)
        if ped is not None:
            rho = rho * ped[ki]
        weight = power[ri, ki, None] * rho
        fi = ri * n_c + ni
        lag = lag.index_add(0, fi, g * weight)
        if tangent is not None and dg is not None:
            with torch.no_grad():
                tangent.index_add_(0, fi, dg * weight)
    if tangent is not None:
        lag = lag + (alpha - alpha.detach()) * tangent
    return lag.reshape(r, n_c, n)


def _lag_to_bins(grid: SP.FlightGrid, lag: Tensor) -> Tensor:
    """``(..., F)`` analysis-bin periodogram of a Hermitian lag sum
    (:func:`.spectrum._line_sum_unit_autocorr`'s fold and ``hfft``), with
    ``grid_power_factor`` applied."""
    n = int(grid.n_fft_work)
    half = n // 2
    folded = torch.cat(
        (lag[..., :1], lag[..., 1 : half + 1] + lag.flip(-1)[..., :half].conj()), dim=-1
    )
    p_z = torch.fft.hfft(folded, n=n, dim=-1)
    pos = torch.arange(0, grid.n_fft // 2 + 1, device=p_z.device)
    neg = torch.remainder(n - pos, n)
    out = 0.25 * (p_z.index_select(-1, pos) + p_z.index_select(-1, neg))
    return out / float(grid.window_work_sumsq) * grid.grid_power_factor


def _atom_autocorr(atom: Tensor, n: int) -> Tensor:
    """``(..., 2 n)`` complex autocorrelation of a real window atom
    (:func:`.spectrum.floor_unit_autocorr`'s transform)."""
    spec = torch.fft.fft(atom.to(torch.complex128), n=2 * n, dim=-1)
    return torch.fft.ifft(spec.real**2 + spec.imag**2, dim=-1)


def _log_sbar(grid: SP.FlightGrid, speed: Tensor) -> Tensor:
    """``(R, n_c)`` window-power-weighted mean of ``log s`` over each frame."""
    w2 = grid.window_work**2
    return (torch.log(speed) * w2).sum(dim=-1) / w2.sum()


def _v_unit(grid: SP.FlightGrid, lam: float) -> Tensor:
    """``(n,)`` the shaft structure function ``V_theta`` on the work lags at
    ``sigma_nu = 1`` (``V_theta`` is linear in ``sigma_nu^2``); ``lam`` pinned."""
    return integrated_ou_increment_var(grid.tau_s_work, lam=float(lam), sigma=1.0)


def _shaft_frames(k: Tensor, sigma2: Tensor, v_unit: Tensor) -> Tensor:
    """``(R, K, n_c, n)`` the shaft factor ``exp(-k^2 sigma2_rn V_1(tau) / 2)``."""
    return torch.exp(-0.5 * k[None, :, None, None] ** 2 * sigma2[:, None, :, None] * v_unit)


def _sigma2_frames(
    grid: SP.FlightGrid, speed: Tensor, log_sigma_ref: Tensor, a_sigma: Tensor
) -> Tensor:
    """``(R, n_c)`` ``sigma_nu^2`` of each rotor and frame from the shaft law
    ``sigma_nu = sigma_ref sbar_rn^{a_sigma}`` (``sbar_rn`` the frame's speed / f_ref)."""
    with torch.no_grad():
        log_sbar = _log_sbar(grid, speed)
    return torch.exp(2.0 * (log_sigma_ref + a_sigma * log_sbar))


def _pedestal_lag_t(
    grid: SP.FlightGrid, s2a: Tensor, ga: Tensor, s2p: Tensor, gp: Tensor
) -> Tensor:
    """:func:`pedestal_lag` on ``(K,)`` tensors (differentiable)."""
    tau = grid.tau_s_work[None, :]
    s2a, ga, s2p, gp = (x[:, None] for x in (s2a, ga, s2p, gp))
    return torch.exp(
        s2a * torch.expm1(-2.0 * math.pi * ga * tau) + s2p * torch.expm1(-2.0 * math.pi * gp * tau)
    )


def pedestal_lag(grid: SP.FlightGrid, ped: dict[str, np.ndarray]) -> Tensor:
    """``(K, n)`` ``exp[s2A (e^{-2 pi gA tau} - 1) + s2P (e^{-2 pi gP tau} - 1)]``."""
    ref = grid.window_work
    return _pedestal_lag_t(
        grid,
        *(
            _t(ped[key], ref)
            for key in ("sigma2_amp", "gamma_amp_hz", "sigma2_phase", "gamma_phase_hz")
        ),
    )


def phase_coords(ped: dict[str, Any]) -> dict[str, np.ndarray]:
    """``(u_s2P, u_W)``, the capped coordinates (:mod:`.bench_v4`) of a pedestal's
    ``sigma2_phase`` and width (``width_phase_hz``, else derived from
    ``gamma_phase_hz``); values at or over a cap start just under it."""
    s2p = np.asarray(ped["sigma2_phase"], dtype=np.float64)
    w = (
        np.asarray(ped["width_phase_hz"], dtype=np.float64)
        if "width_phase_hz" in ped
        else V4.pedestal_width(np.asarray(ped["gamma_phase_hz"], dtype=np.float64), s2p)
    )
    return dict(
        u_s2P=_uncapped(_under(s2p, V4.PHASE_SIGMA2_MAX), V4.PHASE_SIGMA2_MAX),
        u_W=_uncapped(_under(w, V4.W_MAX_HZ), V4.W_MAX_HZ),
    )


def _floor_one(
    grid: SP.FlightGrid,
    speed: Tensor,
    c: Tensor,
    b0: Tensor,
    b1: Tensor,
    l_f: Tensor,
) -> Tensor:
    """``(n_c, F)`` the rig's ONE floor at unit level: the kernel of the atom
    ``w sbar(t)^{b0/2}`` (``sbar`` the rotor-mean speed ``mean_r s_r(t)``) on
    the floor autocovariance ``c``, times the frame's ``sbar_n^{b1 l(f)}``."""
    mean_speed = speed.mean(dim=0)  # (n_c, n_work)
    atom = grid.window_work * torch.sqrt(mean_speed**b0)
    g1 = _atom_autocorr(atom, int(grid.n_fft_work))
    fr = SP.floor_frames_from_autocov(grid, g1, c)
    return fr * torch.exp(b1 * _log_sbar(grid, mean_speed)[..., None] * l_f)


# ── measurement and initialisation (spec step B1, § Initialisation) ────────


@dataclass
class FlightMeasured:
    """What the pool measured, the prior centres it sets, and the start."""

    floor_mean_db: float
    floor_shape_sd_db: float
    floor_ctrl_db: np.ndarray  # (14,) about mu
    floor_line_db: np.ndarray  # (R, K) F-hat per line, line units
    floor_order_db: np.ndarray  # (K,) F-hat_k = mean over rotors
    init: dict[str, np.ndarray]
    record: dict[str, Any]


def _floor_c(grid: SP.FlightGrid, mu: Any, z: Any, sd: Any, ref: Tensor) -> Tensor:
    fp = SP.FloorParams(
        mean_db=_t(mu, ref) if not isinstance(mu, Tensor) else mu,
        shape_z=_t(z, ref) if not isinstance(z, Tensor) else z,
        tilt_db_oct=torch.zeros((), dtype=torch.float64, device=ref.device),
        mic_floor_db=torch.zeros(1, dtype=torch.float64, device=ref.device),
        shape_sd_db=_t(sd, ref) if not isinstance(sd, Tensor) else sd,
    )
    return grid.floor.autocovariance(fp)


def _ridge_z(grid: SP.FlightGrid, sigma_b: float, ctrl_rel: np.ndarray) -> np.ndarray:
    chol = grid.floor.shape_chol.detach().cpu().numpy()
    a = sigma_b * chol
    return np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ np.asarray(ctrl_rel))


def _frame_slices(n: int, step: int | None) -> list[slice]:
    s = n if step is None or int(step) <= 0 else int(step)
    return [slice(i, min(i + s, n)) for i in range(0, n, s)]


@torch.no_grad()
def _gated_measure_centres(data: FlightData, sbar: np.ndarray, orders: Tensor) -> np.ndarray:
    """Representative line frequencies for floor gaps and line reads.

    Keep the v4 window-mean carrier on untapered frames. At a crossing, use
    the window-and-taper power-weighted carrier of the surviving atom; a
    shut or unsupported line has no bin.
    """
    batch = data.batch
    grid = batch.grid
    assert data.line_band is not None
    assert isinstance(grid, SP.FlightGrid) and batch.rate_work is not None
    win2 = grid.window_work.square()
    support = torch.as_tensor(data.line_band.supported_aero, device=orders.device)
    hz = (sbar[:, None, :] * SP.AMP_RPS_REF) * orders.cpu().numpy()[None, :, None]
    for sl in _frame_slices(sbar.shape[1], batch.chunk_frames):
        rate = batch.rate_work[:, sl]
        reachable = support[:, :, None] & (
            orders[None, :, None] * rate[..., 1:].amin(dim=-1)[:, None] < AA_STOP_HZ
        )
        block = hz[:, :, sl]
        block[~reachable.cpu().numpy()] = np.inf
        crossing = reachable & (orders[None, :, None] * rate.amax(dim=-1)[:, None] > AA_PASS_HZ)
        rotor, order, frame = crossing.nonzero(as_tuple=True)
        if rotor.numel():
            freq = orders[order, None] * rate[rotor, frame]
            weight = _taper_amplitude(freq).square_() * win2
            centre = (weight * freq).sum(dim=-1) / weight.sum(dim=-1)
            block[rotor.cpu().numpy(), order.cpu().numpy(), frame.cpu().numpy()] = (
                centre.cpu().numpy()
            )
    return hz


def measure(data: FlightData, *, chunk_orders: int = 32) -> FlightMeasured:
    """Spec § Initialisation steps 1-3 and step B1's ``sigma_B`` and ``F-hat``.

    1. Floor: per frame and mic, the minimum of the periodogram in each run of
       bins between neighbouring lines of all rotors (lines at ``k sbar_rn``,
       +-1 bin excluded), times the run length (the minimum of ``m`` iid
       exponential cells has mean ``1/m`` of theirs), divided by the model's
       unit floor at the run centre times ``sbar_n^{b_init} + s_init`` (``sbar_n``
       the frame's rotor-mean speed, the one-floor rule);
       averaged per bin over every periodogram; the median per spline cell
       gives the control values. ``mu`` is their mean (a measured constant, as
       in nv3r4), ``sigma_B`` their rms about it (at least 1 dB), ``z`` the
       ridge solution.
    2. ``F-hat_rk``: the mean over in-band frames of the floor at the line's
       bin over the line's unit kernel there (power 0 dB at f_ref, ``alpha^a``
       at its prior centre, the held pedestal, the shaft law at its prior centres,
       mic-mean geometry). Aerodynamic start: ``sum (I - floor) / sum unit``
       over the frames, or the prior centre where it is not positive.
    3. Motor start at ``k = 3 p n``: the aerodynamic level is the mean of
       those at ``k +- B``; the motor line takes the rest of the measured
       power, or its prior centre.
    """
    batch = data.batch
    grid = batch.grid
    assert isinstance(grid, SP.FlightGrid) and batch.rate_work is not None
    ref = grid.window_work
    dev = ref.device
    r_n, n_frames, kk = batch.n_rotors, int(batch.power.shape[1]), data.k_max
    f = np.asarray(grid.freqs_hz, dtype=np.float64)
    df = float(f[1] - f[0])
    band = batch.band.detach().cpu().numpy()
    f_top = float(f[band].max())
    n_bins = f.size
    gain = 10.0 ** (data.geometry_db / 10.0)  # (R, M)
    gbar = gain.mean(axis=1)  # (R,)
    l_f_np = np.log2(np.maximum(f, B_F_LO_HZ) / B_F_REF_HZ)
    b_init = V4.B0[0] + V4.B1[0] * l_f_np
    s_init = math.exp(STATIC_SHARE_LN[0])
    alpha_a0, alpha_m0 = V4.ALPHA_AERO[0], V4.ALPHA_MOTOR[0]
    sigma0 = math.exp(V4.FLIGHT_SIGMA_NU_LN[0])
    log_sig_t = torch.tensor(V4.FLIGHT_SIGMA_NU_LN[0], dtype=torch.float64, device=dev)
    a_sig_t = torch.tensor(V4.FLIGHT_A_SIGMA[0], dtype=torch.float64, device=dev)
    k_a = torch.arange(1, kk + 1, dtype=torch.float64, device=dev)
    k_m = _t(data.motor_orders, ref)
    n_work = int(grid.n_fft_work)
    g1_static = _atom_autocorr(grid.window_work, n_work)

    with torch.no_grad():
        u0 = SP.floor_frames_from_autocov(
            grid, g1_static, _floor_c(grid, 0.0, np.zeros(14), 1.0, ref)
        )
        u0 = (u0 * grid.transfer_power).cpu().numpy()  # (F,)
        log_sbar = np.empty((r_n, n_frames))
        log_sbar_mean = np.empty(n_frames)
        for sl in _frame_slices(n_frames, batch.chunk_frames):
            _ph, sp = _phase_speed(grid, batch.rate_work[:, sl])
            log_sbar[:, sl] = _log_sbar(grid, sp).cpu().numpy()
            log_sbar_mean[sl] = _log_sbar(grid, sp.mean(dim=0)).cpu().numpy()
    sbar = np.exp(log_sbar)  # (R, N)
    sbar_mean = np.exp(log_sbar_mean)  # (N,)
    obs = batch.power.detach().cpu().numpy()  # (M, N, F)
    orders = np.arange(1, kk + 1, dtype=np.float64)
    band_limit = data.line_band
    gated_hz = None if band_limit is None else _gated_measure_centres(data, sbar, k_a)

    # ── step 1: the floor from the gap minima ──
    sums = np.zeros(n_bins)
    counts = np.zeros(n_bins)
    for n in range(n_frames):
        lf = (
            np.outer(sbar[:, n] * SP.AMP_RPS_REF, orders) if gated_hz is None else gated_hz[:, :, n]
        ).ravel()
        lf = lf[lf <= f_top + df]
        excl = np.zeros(n_bins, dtype=bool)
        idx = np.rint(lf / df).astype(np.int64)
        for d in (-1, 0, 1):
            excl[np.clip(idx + d, 0, n_bins - 1)] = True
        allowed = np.flatnonzero(band & ~excl)
        if allowed.size == 0:
            continue
        starts = np.flatnonzero(np.diff(allowed, prepend=-10) != 1)
        lengths = np.diff(np.append(starts, allowed.size))
        minima = np.minimum.reduceat(obs[:, n, allowed], starts, axis=1)  # (M, runs)
        centre = allowed[starts + lengths // 2]
        factor = sbar_mean[n] ** b_init[centre] + s_init  # (runs,)
        ratio = minima * lengths[None, :] / (u0[centre] * factor)[None, :]
        np.add.at(sums, centre, ratio.sum(axis=0))
        np.add.at(counts, centre, float(ratio.shape[0]))
    have = counts > 0
    ratio_db = 10.0 * np.log10(np.maximum(sums[have] / counts[have], 1e-300))
    ctrl_hz = np.asarray(grid.floor.ctrl_hz)
    nearest = np.argmax(floor_geometry(f[have], ctrl_hz)[0], axis=1)
    ctrl = np.full(ctrl_hz.size, np.nan)
    for j in range(ctrl_hz.size):
        cell = nearest == j
        if np.any(cell):
            ctrl[j] = float(np.median(ratio_db[cell]))
    ok = np.isfinite(ctrl)
    if not np.any(ok):
        raise ValueError("no floor bin between the lines in any frame: cannot initialise the floor")
    ctrl = np.interp(np.arange(ctrl.size), np.flatnonzero(ok), ctrl[ok])
    mu = float(np.mean(ctrl))
    rel = ctrl - mu
    sigma_b = max(float(np.sqrt(np.mean(rel**2))), FLOOR_SHAPE_SD_MIN_DB)
    z0 = _ridge_z(grid, sigma_b, rel)

    # ── steps 2-3: per frame, the floor and each line's unit kernel at its bin ──
    ped = pedestal_lag(grid, data.pedestal)
    line_ok = np.zeros((r_n, kk, n_frames), dtype=bool)
    jbin = np.zeros((r_n, kk, n_frames), dtype=np.int64)
    for r in range(r_n):
        fl = (
            orders[:, None] * sbar[r][None, :] * SP.AMP_RPS_REF if gated_hz is None else gated_hz[r]
        )
        jbin[r] = np.clip(np.rint(fl / df), 0, n_bins - 1).astype(np.int64)
        line_ok[r] = (fl >= SP.BAND_F_MIN) & (fl <= f_top)
    unit_a = np.zeros((r_n, kk, n_frames))
    floor_at = np.zeros((r_n, kk, n_frames))
    obs_at = np.zeros((r_n, kk, n_frames))
    mo_idx = data.motor_orders - 1
    unit_m = np.zeros((r_n, mo_idx.size, n_frames))
    obs_mean = obs.mean(axis=0)  # (N, F)
    with torch.no_grad():
        c_init = _floor_c(grid, mu, z0, sigma_b, ref)
        b0_t = _t(V4.B0[0], ref)
        b1_t = _t(V4.B1[0], ref)
        l_f = _t(l_f_np, ref)
        v_unit = _v_unit(grid, V4.FLIGHT_LAM)
        fs = SP.floor_frames_from_autocov(grid, g1_static, c_init)
        for sl in _frame_slices(n_frames, batch.chunk_frames):
            rate = batch.rate_work[:, sl]
            phase, speed = _phase_speed(grid, rate)
            fr = _floor_one(grid, speed, c_init, b0_t, b1_t, l_f)
            fl_mean = ((fr + s_init * fs) * grid.transfer_power).cpu().numpy()  # (n_c, F)
            frames = np.arange(sl.start, sl.stop)
            sigma2 = _sigma2_frames(grid, speed, log_sig_t, a_sig_t)
            for fam, kt, alpha, fam_ped, sink in (
                ("a", k_a, alpha_a0, ped, unit_a),
                ("m", k_m, alpha_m0, None, unit_m),
            ):
                if kt.numel() == 0:
                    continue
                env = torch.sqrt(speed ** float(alpha)) * grid.window_work
                if band_limit is not None:
                    kidx = np.arange(kk) if fam == "a" else mo_idx
                    ra, ka, na = np.nonzero(line_ok[:, kidx, sl])
                    for atom in _frame_slices(ra.size, chunk_orders * r_n * frames.size):
                        r, k, n = ra[atom], ka[atom], na[atom]
                        jj = jbin[r, kidx[k], frames[n]]
                        ri, ki, ni, ji = (torch.as_tensor(x, device=dev) for x in (r, k, n, jj))
                        order = kt[ki]
                        g, _ = _gated_autocorr(phase, rate, env, order, ri, ni, None)
                        rho = torch.exp(-0.5 * order[:, None] ** 2 * sigma2[ri, ni, None] * v_unit)
                        if fam_ped is not None:
                            rho = rho * fam_ped[ki]
                        spec = _lag_to_bins(grid, 2.0 * g * rho)
                        power = (
                            spec[torch.arange(ji.numel(), device=dev), ji] * grid.transfer_power[ji]
                        )
                        sink[r, k, frames[n]] = power.cpu().numpy() * gbar[r]
                        if fam == "a":
                            floor_at[r, k, frames[n]] = fl_mean[n, jj]
                            obs_at[r, k, frames[n]] = obs_mean[frames[n], jj]
                    continue
                for c0 in range(0, int(kt.numel()), chunk_orders):
                    c1 = min(c0 + chunk_orders, int(kt.numel()))
                    g, _ = _unit_autocorr(phase, env, kt[c0:c1], n_work, None)
                    rho = _shaft_frames(kt[c0:c1], sigma2, v_unit)
                    if fam_ped is not None:
                        rho = rho * fam_ped[c0:c1, None, :]
                    spec = _lag_to_bins(grid, 2.0 * g * rho)
                    spec = (spec * grid.transfer_power).cpu().numpy()  # (R, kc, n_c, F)
                    kidx = (kt[c0:c1].cpu().numpy() - 1).astype(np.int64)
                    for r in range(r_n):
                        jj = jbin[r][np.ix_(kidx, frames)]  # (kc, n_c)
                        sink[r, c0:c1, sl] = (
                            np.take_along_axis(spec[r], jj[..., None], axis=-1)[..., 0] * gbar[r]
                        )
                        if fam == "a":
                            floor_at[r, c0:c1, sl] = np.take_along_axis(fl_mean, jj.T, axis=1).T
                            obs_at[r, c0:c1, sl] = np.take_along_axis(obs_mean[sl], jj.T, axis=1).T

    valid = line_ok & (unit_a > 0.0)
    cnt = valid.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        fhat_lin = np.where(valid, floor_at / np.where(valid, unit_a, 1.0), 0.0).sum(axis=2) / cnt
        fhat = 10.0 * np.log10(fhat_lin)
    measured = np.isfinite(fhat)
    if band_limit is not None:
        # Only measured rows enter the per-order centres. Fill the nominal
        # arrays afterwards, for storage and starts, never as observations.
        seen = measured.any(axis=0)
        sums = np.where(measured, fhat, 0.0).sum(axis=0)
        fhat_k = (
            np.interp(orders, orders[seen], sums[seen] / measured[:, seen].sum(axis=0))
            if np.any(seen)
            else np.full(kk, mu)
        )
        for r, okk in enumerate(measured):
            fhat[r] = np.interp(orders, orders[okk], fhat[r, okk]) if np.any(okk) else fhat_k
    else:
        for r, okk in enumerate(measured):
            if np.any(okk):
                fhat[r] = np.interp(orders, orders[okk], fhat[r, okk])
        if not np.all(np.isfinite(fhat)):
            fill = float(np.nanmean(np.where(np.isfinite(fhat), fhat, np.nan)))
            fhat = np.where(np.isfinite(fhat), fhat, fill)
        fhat_k = fhat.mean(axis=0)
    odd = (np.arange(1, kk + 1) % int(data.blades) != 0).astype(np.float64)
    centre_a = fhat_k - V4.C4_OFFSET_DB - V4.C4_ODD_PENALTY_DB * odd
    centre_m = fhat_k[mo_idx] - V4.C4_OFFSET_DB

    excess = np.where(valid, obs_at - floor_at, 0.0).sum(axis=2)
    den_a = np.where(valid, unit_a, 0.0).sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_a = np.where(
            (excess > 0.0) & (den_a > 0.0),
            10.0 * np.log10(np.maximum(excess, 1e-300) / np.where(den_a > 0, den_a, 1.0)),
            np.broadcast_to(centre_a, (r_n, kk)),
        )
    p_m = np.broadcast_to(centre_m, (r_n, mo_idx.size)).copy()
    vm = valid[:, mo_idx]
    den_m = np.where(vm, unit_m, 0.0).sum(axis=2)
    for i, k in enumerate(data.motor_orders):
        lo, hi = k - 1 - data.blades, k - 1 + data.blades
        nb = [j for j in (lo, hi) if 0 <= j < kk]
        aero = p_a[:, nb].mean(axis=1) if nb else centre_a[k - 1] * np.ones(r_n)
        if band_limit is not None and nb:
            valid_nb = cnt[:, nb] > 0
            total = valid_nb.sum(axis=1)
            aero = np.where(valid_nb, p_a[:, nb], 0.0).sum(axis=1) / np.maximum(total, 1)
            aero = np.where(total > 0, aero, centre_a[k - 1])
        rest = excess[:, k - 1] - 10.0 ** (aero / 10.0) * den_a[:, k - 1]
        p_a[:, k - 1] = aero
        with np.errstate(divide="ignore", invalid="ignore"):
            p_m[:, i] = np.where(
                (rest > 0.0) & (den_m[:, i] > 0.0),
                10.0
                * np.log10(np.maximum(rest, 1e-300) / np.where(den_m[:, i] > 0, den_m[:, i], 1.0)),
                centre_m[i],
            )

    def hier(
        p: np.ndarray, centre: np.ndarray, support: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if not p.shape[1]:
            return np.zeros(0), np.zeros(r_n)
        if support is None:
            pbar = p.mean(axis=0)
            c = (p - pbar[None, :]).mean(axis=1)
        else:
            n = support.sum(axis=0)
            pbar = np.where(n > 0, np.where(support, p, 0.0).sum(axis=0) / np.maximum(n, 1), centre)
            c = np.where(support, p - pbar[None, :], 0.0).sum(axis=1)
            c /= np.maximum(support.sum(axis=1), 1)
        return pbar, c - c.mean()

    pbar_a, c_a = hier(p_a, centre_a, None if band_limit is None else band_limit.supported_aero)
    pbar_m, c_m = hier(
        p_m, centre_m, None if band_limit is None else band_limit.supported_motor(data.motor_orders)
    )
    init = dict(
        p_a=p_a,
        pbar_a=pbar_a,
        c_a=c_a[:-1],
        p_m=p_m,
        pbar_m=pbar_m,
        c_m=c_m[:-1],
        alpha_a=np.asarray(alpha_a0),
        u_alpha_m=alpha_m_coord(alpha_m0),
        # b(f) >= 0 over the band: fitted at the band edges (v4_priors)
        **dict(zip(("u_blo", "u_bhi"), map(np.asarray, V4.floor_coords(V4.B0[0], V4.B1[0])))),
        z=z0,
        log_s=np.asarray(STATIC_SHARE_LN[0]),
        log_sigma_nu=np.asarray(V4.FLIGHT_SIGMA_NU_LN[0]),
        a_sigma=np.asarray(V4.FLIGHT_A_SIGMA[0]),
    )
    record = dict(
        floor_rule=(
            "per frame and mic the minimum in each run of bins between neighbouring lines of all "
            "rotors (+-1 bin excluded) x run length, over the unit floor x (sbar_mean^b_init "
            "+ s_init); mean per bin, median per spline cell; mu = mean, sigma_B = rms about it"
        ),
        floor_bins_read=int(have.sum()),
        floor_ctrl_hz=ctrl_hz.tolist(),
        floor_ctrl_db=ctrl.tolist(),
        floor_mean_db=mu,
        floor_shape_sd_db=sigma_b,
        floor_line_db=fhat.tolist(),
        floor_order_db=fhat_k.tolist(),
        line_frames_in_band=cnt.tolist(),
        init_rule="spec § Initialisation steps 1-5 (no earlier fit read)",
        init_alpha_aero=alpha_a0,
        init_sigma_nu_ref=sigma0,
        init_a_sigma=V4.FLIGHT_A_SIGMA[0],
        sbar_range_rev_s=[float(sbar.min() * SP.AMP_RPS_REF), float(sbar.max() * SP.AMP_RPS_REF)],
    )
    if band_limit is not None:
        record["line_measurement_rule"] = (
            "train-supported, nonzero tapered atoms only; read the gated window-power carrier "
            "centre at crossings, skip centres outside the analysis band, and interpolate "
            "unmeasured floor entries only after aggregating measured rotor/order rows"
        )
    return FlightMeasured(
        floor_mean_db=mu,
        floor_shape_sd_db=sigma_b,
        floor_ctrl_db=rel,
        floor_line_db=fhat,
        floor_order_db=fhat_k,
        init=init,
        record=record,
    )


# ── the model ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _FamilySupport:
    mask: Tensor
    rotor: Tensor
    order: Tensor
    any_order: Tensor

    @classmethod
    def from_mask(cls, mask: np.ndarray, device: torch.device) -> _FamilySupport:
        rotor, order = np.nonzero(mask)
        return cls(
            torch.as_tensor(mask, device=device),
            torch.as_tensor(rotor, device=device),
            torch.as_tensor(order, device=device),
            torch.as_tensor(np.flatnonzero(mask.any(axis=0)), device=device),
        )


class FlightV4Model:
    """The v4 flight forward model and MAP objective of one MD2 pool.

    ``free_phase_pedestal``: fit ``u_s2P`` and ``u_W`` ``(K,)`` (the bench's
    capped coordinates of ``sigma2_phi`` and ``W_phi``) instead of holding
    ``data.pedestal``'s phase part; the start takes them from ``init`` when it
    carries them, else from ``data.pedestal`` (the prior medians)."""

    def __init__(
        self,
        data: FlightData,
        measured: FlightMeasured,
        *,
        kappa: float = 0.0,
        harmonic_chunk: int = 32,
        init: dict[str, np.ndarray] | None = None,
        free_phase_pedestal: bool = False,
    ) -> None:
        self.data = data
        self.meas = measured
        self.kappa = float(kappa)
        self.harmonic_chunk = int(harmonic_chunk)
        grid = data.batch.grid
        assert isinstance(grid, SP.FlightGrid)
        self.grid = grid
        ref = grid.window_work
        self.ref = ref
        kk = data.k_max
        self.k_a = torch.arange(1, kk + 1, dtype=torch.float64, device=ref.device)
        self.k_m = _t(data.motor_orders, ref)
        self.aero_support: _FamilySupport | None = None
        self.motor_support: _FamilySupport | None = None
        band = data.line_band
        if band is not None:
            if grid.sr_work <= 2 * AA_STOP_HZ:
                raise ValueError("instantaneous line-band taper requires an oversampled work grid")
            self.aero_support = _FamilySupport.from_mask(band.supported_aero, ref.device)
            self.motor_support = _FamilySupport.from_mask(
                band.supported_motor(data.motor_orders), ref.device
            )
        self.free_phase_pedestal = bool(free_phase_pedestal)
        ped = data.pedestal
        if self.free_phase_pedestal:
            self.ped: Tensor | None = None
            self.s2a_held = _t(ped["sigma2_amp"], ref)
            self.ga_held = _t(ped["gamma_amp_hz"], ref)
            self.c_w = V4.width_scale(np.arange(1, kk + 1))
            self._phase_prior_scale = (
                self.c_w if band is None else self.c_w[band.supported_aero.any(axis=0)]
            )
        else:
            self.ped = pedestal_lag(grid, ped)
        self.gain = _t(10.0 ** (data.geometry_db.T / 10.0), ref)  # (M, R)
        self.l_f = _t(np.log2(np.maximum(grid.freqs_hz, B_F_LO_HZ) / B_F_REF_HZ), ref)
        self.g1_static = _atom_autocorr(grid.window_work, int(grid.n_fft_work))
        self.v_unit = _v_unit(grid, V4.FLIGHT_LAM)
        self.mu = _t(measured.floor_mean_db, ref)
        self.sigma_b = _t(measured.floor_shape_sd_db, ref)
        odd = (np.arange(1, kk + 1) % int(data.blades) != 0).astype(np.float64)
        fk = measured.floor_order_db
        self.centre_a = _t(fk - V4.C4_OFFSET_DB - V4.C4_ODD_PENALTY_DB * odd, ref)
        self.centre_m = _t(fk[data.motor_orders - 1] - V4.C4_OFFSET_DB, ref)
        start = dict(measured.init if init is None else init)
        keys = [
            "p_a",
            "pbar_a",
            "c_a",
            "p_m",
            "pbar_m",
            "c_m",
            "alpha_a",
            "u_alpha_m",
            "u_blo",
            "u_bhi",
            "z",
            "log_s",
            "log_sigma_nu",
            "a_sigma",
        ]
        if self.free_phase_pedestal:
            keys += ["u_s2P", "u_W"]
            if "u_s2P" not in start:
                start.update(phase_coords(ped))
        self.params: dict[str, Tensor] = {
            key: torch.tensor(np.asarray(start[key], dtype=np.float64), device=ref.device)
            .to(torch.float64)
            .requires_grad_(True)
            for key in keys
        }
        self.n_cells = int(data.batch.n_cells)

    # ── pieces ──
    @staticmethod
    def _full_c(c_free: Tensor) -> Tensor:
        """The rotor offsets with their sum pinned at zero."""
        return torch.cat((c_free, -c_free.sum().reshape(1)))

    def values(self) -> dict[str, Tensor]:
        p = self.params
        b0, b1 = V4.floor_exponents(p["u_blo"], p["u_bhi"])
        return dict(
            p,
            c_a_full=self._full_c(p["c_a"]),
            c_m_full=self._full_c(p["c_m"]),
            alpha_m=_alpha_m(p["u_alpha_m"]),
            s=torch.exp(p["log_s"]),
            sigma_nu=torch.exp(p["log_sigma_nu"]),
            b0=b0,
            b1=b1,
        )

    def ctrl_db(self, z: Tensor | None = None) -> Tensor:
        """``(14,)`` the floor's control values ``mu + sigma_B (L z)_j`` (dB)."""
        zz = self.params["z"] if z is None else z
        return self.mu + self.grid.floor.shape_db(zz, self.sigma_b)

    def floor_c(self) -> Tensor:
        return _floor_c(self.grid, self.mu, self.params["z"], self.sigma_b, self.ref)

    def s2P(self) -> Tensor:
        """``(K,)`` free ``sigma2_phi``, capped at :data:`.v4_priors.PHASE_SIGMA2_MAX`."""
        return _capped(self.params["u_s2P"], math.log(V4.PHASE_SIGMA2_MAX))

    def width_phase(self) -> Tensor:
        """``(K,)`` free ``W_phi`` (Hz), capped at :data:`.v4_priors.W_MAX_HZ`."""
        return _capped(self.params["u_W"], math.log(V4.W_MAX_HZ))

    def gP(self) -> Tensor:
        """``(K,)`` ``gamma_phi`` (Hz) of the free width and variance."""
        return _gamma_from_width(self.width_phase(), self.s2P())

    def pedestal(self) -> Tensor:
        """``(K, n)`` the aerodynamic lines' pedestal lag factor: precomputed when
        held, rebuilt from the free phase coordinates on every call otherwise."""
        if self.ped is not None:
            return self.ped
        return _pedestal_lag_t(self.grid, self.s2a_held, self.ga_held, self.s2P(), self.gP())

    def components(self, rate_work: Tensor) -> dict[str, Tensor]:
        """A chunk's modelled parts before the transfer: ``lines_r`` per rotor
        ``(R, n_c, F)``, the one ``floor`` ``(n_c, F)`` and ``floor_s`` ``(F,)``."""
        v = self.values()
        grid = self.grid
        rate = rate_work.to(dtype=self.ref.dtype, device=self.ref.device)
        phase, speed = _phase_speed(grid, rate)
        sigma2 = _sigma2_frames(grid, speed, v["log_sigma_nu"], v["a_sigma"])
        rate_min = rate[..., 1:].amin(dim=-1) if self.aero_support is not None else None

        def family(
            orders: Tensor,
            profile: Tensor,
            ped: Tensor | None,
            alpha: Tensor,
            support: _FamilySupport | None,
        ) -> Tensor:
            power = 2.0 * 10.0 ** (profile / 10.0)
            if support is None:
                return _family_lag_sum(
                    grid,
                    phase,
                    speed,
                    orders,
                    power,
                    sigma2,
                    self.v_unit,
                    ped,
                    alpha,
                    self.harmonic_chunk,
                )
            assert rate_min is not None
            return _gated_family_lag_sum(
                grid,
                phase,
                rate,
                speed,
                rate_min,
                orders,
                support.mask,
                power,
                sigma2,
                self.v_unit,
                ped,
                alpha,
                self.harmonic_chunk,
            )

        lag = family(self.k_a, v["p_a"], self.pedestal(), v["alpha_a"], self.aero_support)
        if self.k_m.numel():
            lag = lag + family(self.k_m, v["p_m"], None, v["alpha_m"], self.motor_support)
        c = self.floor_c()
        return dict(
            lines_r=_lag_to_bins(grid, lag),
            floor=_floor_one(grid, speed, c, v["b0"], v["b1"], self.l_f),
            floor_s=v["s"] * SP.floor_frames_from_autocov(grid, self.g1_static, c),
        )

    def forward(self, batch: MD.SupportBatch) -> Tensor:
        """``(M, n_c, F)`` expected periodogram of ``batch``'s frames."""
        assert batch.rate_work is not None
        parts = self.components(batch.rate_work)
        lines = torch.einsum("mr,rnf->mnf", self.gain, parts["lines_r"])
        observed = (lines + parts["floor"] + parts["floor_s"]) * self.grid.transfer_power
        return observed.clamp_min(MODEL_FLOOR)

    def log_prior(self) -> tuple[Tensor, dict[str, float]]:
        """``log p`` of every fitted value plus the floor push ``kappa sum_j cbar_j``."""
        v = self.values()
        nd = torch.distributions.Normal
        ln = torch.distributions.LogNormal
        ref = self.ref

        def n_(loc: Any, sd: float, x: Tensor) -> Tensor:
            return (
                nd(torch.as_tensor(loc, dtype=torch.float64, device=ref.device), sd)
                .log_prob(x)
                .sum()
            )

        def profile(key: str, centre: Tensor, support: _FamilySupport | None) -> Tensor:
            pbar, offsets, line = v[f"pbar_{key}"], v[f"c_{key}_full"], v[f"p_{key}"]
            if support is None:
                line_mean = pbar[None, :] + offsets[:, None]
            else:
                r, k, seen = support.rotor, support.order, support.any_order
                line_mean = pbar[k] + offsets[r]
                line = line[r, k]
                pbar, centre = pbar[seen], centre[seen]
            return (
                n_(centre, V4.C4_SD_DB, pbar)
                + n_(0.0, V4.PROFILE_ROTOR_SD_DB, offsets)
                + n_(line_mean, V4.PROFILE_LINE_SD_DB, line)
            )

        parts = dict(
            profile_aero=profile("a", self.centre_a, self.aero_support),
            profile_motor=profile("m", self.centre_m, self.motor_support),
            alpha=n_(V4.ALPHA_AERO[0], V4.ALPHA_AERO[1], v["alpha_a"])
            + n_(V4.ALPHA_MOTOR[0], V4.ALPHA_MOTOR[1], v["alpha_m"]),
            floor_exp=n_(V4.B0[0], V4.B0[1], v["b0"]) + n_(V4.B1[0], V4.B1[1], v["b1"]),
            floor_z=n_(0.0, 1.0, v["z"]),
            static=ln(_t(STATIC_SHARE_LN[0], ref), STATIC_SHARE_LN[1]).log_prob(v["s"]),
            sigma_nu=ln(_t(V4.FLIGHT_SIGMA_NU_LN[0], ref), V4.FLIGHT_SIGMA_NU_LN[1]).log_prob(
                v["sigma_nu"]
            )
            + n_(V4.FLIGHT_A_SIGMA[0], V4.FLIGHT_A_SIGMA[1], v["a_sigma"]),
            floor_push=self.kappa * self.ctrl_db().sum(),
        )
        if self.free_phase_pedestal:
            variance, width = self.s2P(), self.width_phase()
            if self.aero_support is not None:
                idx = self.aero_support.any_order
                variance, width = variance[idx], width[idx]
            parts["phase_pedestal"] = -phase_pedestal_neg_log_prior(
                variance, width, self._phase_prior_scale
            )
        total = torch.stack([t.reshape(()) for t in parts.values()]).sum()
        return total, {k: float(t.detach()) for k, t in parts.items()}

    def objective(self, batch: MD.SupportBatch, *, grad: bool) -> Tensor:
        """``Whittle - log p`` on ``batch``, the Whittle term summed over its
        frame chunks with the gradient accumulated chunk by chunk."""
        with torch.set_grad_enabled(grad):
            lp, _ = self.log_prior()
            nlp = -lp
            if grad:
                nlp.backward()
            total = nlp.detach()
            for sub in MD.frame_chunks(batch):
                w = MD.whittle_risk(sub, self.forward(sub))
                if grad:
                    w.backward()
                total = total + w.detach()
        return total

    def whittle(self, batch: MD.SupportBatch) -> float:
        with torch.no_grad():
            return float(
                sum(float(MD.whittle_risk(s, self.forward(s))) for s in MD.frame_chunks(batch))
            )

    def box(self) -> None:
        keys = ("log_s", "log_sigma_nu") + (("u_s2P", "u_W") if self.free_phase_pedestal else ())
        with torch.no_grad():
            for key in keys:
                self.params[key].clamp_(-LOG_BOX, LOG_BOX)

    def snapshot(self) -> dict[str, np.ndarray]:
        """The groups the convergence test reads, as numbers."""
        with torch.no_grad():
            v = self.values()
            out = dict(
                levels_db=np.concatenate(
                    [v["p_a"].cpu().numpy().ravel(), v["p_m"].cpu().numpy().ravel()]
                ),
                exponents=np.array(
                    [float(v[k]) for k in ("alpha_a", "alpha_m", "b0", "b1", "a_sigma")]
                ),
                floor_ctrl_db=self.ctrl_db().cpu().numpy(),
                log_sigma_nu=np.array([float(v["log_sigma_nu"])]),
                log_s=np.array([float(v["log_s"])]),
            )
            if self.free_phase_pedestal:
                out["log_sigma2_phase"] = _np(torch.log(self.s2P()))
                out["log_width_phase"] = _np(torch.log(self.width_phase()))
            return out


def movement(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, float]:
    """Per-group parameter movement between two snapshots (spec step 5); the
    phase-pedestal groups when both snapshots carry them (a free pedestal). The
    per-order groups (levels, pedestal) move by their MEDIAN over orders, as in
    the bench test (:func:`.bench_v4.group_movement`): a pedestal on an order the data
    do not see drifts towards its prior mode at W = 0 without end in log W."""
    out = dict(
        levels_db=float(np.median(np.abs(b["levels_db"] - a["levels_db"]))),
        exponents=float(np.max(np.abs(b["exponents"] - a["exponents"]))),
        floor_ctrl_db=float(np.max(np.abs(b["floor_ctrl_db"] - a["floor_ctrl_db"]))),
        log_sigma_nu=float(np.max(np.abs(b["log_sigma_nu"] - a["log_sigma_nu"]))),
        log_s=float(np.max(np.abs(b["log_s"] - a["log_s"]))),
    )
    for key in ("log_sigma2_phase", "log_width_phase"):
        if key in a and key in b:
            out[key] = float(np.median(np.abs(b[key] - a[key])))
    return out


# ── the optimiser (spec § The optimiser; nv3r4 schedule) ───────────────────


@dataclass(frozen=True)
class OptimV4:
    """The flight schedule. Defaults: spec § The optimiser on the nv3r4 front."""

    adam_steps: int = 1500
    adam_lr: float = 0.02
    adam_batch: int = 8
    lbfgs_iters: int = 600
    lbfgs_frames: int = 64
    polish_iters: int = 150
    lbfgs_history: int = 10
    tol_nats_per_cell: float = TOL_NATS_PER_CELL
    seed: int = 0

    def as_dict(self, *, free_phase_pedestal: bool = False) -> dict[str, Any]:
        phase_keys = ("log_sigma2_phase", "log_width_phase")
        return dict(
            adam_steps=self.adam_steps,
            adam_lr=self.adam_lr,
            adam_batch=self.adam_batch,
            lbfgs_iters=self.lbfgs_iters,
            lbfgs_frames=self.lbfgs_frames,
            lbfgs_frames_rule="model.stratified_frames over the windows",
            polish_iters=self.polish_iters,
            restart_pass_iters="half the pass it restarts (fresh L-BFGS memory)",
            lbfgs_history=self.lbfgs_history,
            lbfgs_line_search="strong_wolfe",
            tol_nats_per_cell=self.tol_nats_per_cell,
            movement_tolerances={
                k: v for k, v in MOVE_TOL.items() if free_phase_pedestal or k not in phase_keys
            },
            seed=self.seed,
            free_phase_pedestal=bool(free_phase_pedestal),
            evidence_freeze=(
                "not run: the phase pedestal is free per order under the bench priors, "
                "with no evidence freeze in the flight fit"
                if free_phase_pedestal
                else "not run: the flight fit holds the phase pedestal at its prior medians "
                "(spec § Procedure B), so there is nothing to freeze"
            ),
        )


def restart_init(measured: FlightMeasured, seed: int) -> dict[str, np.ndarray]:
    """Restart ``seed``'s start: 0 takes the prior centres of the shaft law (the
    pedestal, held or free, starts at the prior medians); 1, 2, ... draw
    ``sigma_ref`` and ``a_sigma`` from their priors."""
    init = {k: np.array(v, copy=True) for k, v in measured.init.items()}
    if int(seed) > 0:
        rng = np.random.default_rng(int(seed))
        init["log_sigma_nu"] = np.asarray(
            rng.normal(V4.FLIGHT_SIGMA_NU_LN[0], V4.FLIGHT_SIGMA_NU_LN[1])
        )
        init["a_sigma"] = np.asarray(rng.normal(V4.FLIGHT_A_SIGMA[0], V4.FLIGHT_A_SIGMA[1]))
    return init


def phase_pedestal_free(pay: dict[str, Any]) -> bool:
    """Whether a flight payload's phase pedestal was fitted (``held.phase`` false)."""
    held = pay["params"]["pedestal"].get("held", True)
    return isinstance(held, dict) and not bool(held.get("phase", True))


def init_from_payload(pay: dict[str, Any]) -> dict[str, np.ndarray]:
    """The raw parameters of a ``noise-v4-fit/3`` flight payload of the same
    pool: the start of a continuation (warm-start) fit. ``u_s2P`` / ``u_W``
    carry the payload's phase pedestal (held or fitted); a model with the
    phase pedestal held ignores them."""
    pr, h = pay["params"], pay["hierarchy"]
    sh, fl = pr["shaft"], pr["floor"]

    def a(v: Any) -> np.ndarray:
        return np.asarray(v, dtype=np.float64)

    return dict(
        p_a=a(pr["profile_aero_db"]),
        pbar_a=a(h["pbar_aero_db"]),
        c_a=a(h["c_aero_db"])[:-1],
        p_m=a(pr["profile_motor_db"]),
        pbar_m=a(h["pbar_motor_db"]),
        c_m=a(h["c_motor_db"])[:-1],
        alpha_a=a(pr["alpha_aero"]),
        u_alpha_m=alpha_m_coord(float(pr["alpha_motor"])),
        **dict(
            zip(
                ("u_blo", "u_bhi"),
                map(np.asarray, V4.floor_coords(fl["b0"], fl["b1"], b_min=1e-9)),
            )
        ),
        z=a(fl["shape_z"]),
        log_s=np.log(a(fl["static_rel"])),
        log_sigma_nu=np.log(a(sh["sigma_nu_rad_s"])),
        a_sigma=a(sh["a_sigma"]),
        **phase_coords(pr["pedestal"]),
    )


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _lbfgs_pass(
    model: FlightV4Model, batch: MD.SupportBatch, iters: int, history: int
) -> dict[str, Any]:
    """One fresh-memory strong-Wolfe L-BFGS pass on ``batch``."""
    params = list(model.params.values())
    opt = LBFGS(
        params, max_iter=int(iters), history_size=int(history), line_search_fn="strong_wolfe"
    )
    evals = 0

    def closure() -> Tensor:
        nonlocal evals
        model.box()
        opt.zero_grad(set_to_none=False)
        evals += 1
        return model.objective(batch, grad=True)

    dev = model.ref.device
    t0 = time.time()
    with torch.no_grad():
        before = float(model.objective(batch, grad=False))
    opt.step(closure)
    model.box()
    with torch.no_grad():
        after = float(model.objective(batch, grad=False))
    _sync(dev)
    wall = time.time() - t0
    return dict(
        loss_before=before,
        loss_after=after,
        iters=int(opt.n_iter),
        evals=int(evals),
        wall_s=wall,
        s_per_eval=wall / max(1, evals + 2),
        trace=[float(x) for x in opt.trace],
        frames=int(batch.power.shape[1]),
        cells=int(batch.n_cells),
    )


def fit_flight(
    data: FlightData,
    measured: FlightMeasured,
    *,
    kappa: float = 0.0,
    optim: OptimV4 = OptimV4(),
    progress: int = 0,
    start: dict[str, Any] | None = None,
    deadline_s: float | None = None,
    max_restart_passes: int = 20,
    free_phase_pedestal: bool = False,
) -> tuple[FlightV4Model, dict[str, Any]]:
    """MAP-fit one restart (spec steps B2, § The optimiser).

    Adam on ``adam_batch``-frame minibatches; L-BFGS on the stratified
    ``lbfgs_frames`` subset and a fresh-memory restart pass of half its
    budget; the all-frames polish, then fresh-memory restart passes of half
    its budget until one passes the convergence test (gain per cell under
    ``tol_nats_per_cell`` AND every group's movement under :data:`MOVE_TOL`),
    ``max_restart_passes`` passes, or the next pass would end after
    ``deadline_s`` seconds from the call (resume from the payload). ``start``
    (a payload of the same pool) replaces the restart's initialisation (a
    continuation); with ``lbfgs_iters = 0`` the subset stage is skipped and
    the polish runs ``polish_iters``. ``free_phase_pedestal`` fits the phase
    pedestal per order (:class:`FlightV4Model`); a ``start`` whose phase
    pedestal was fitted needs it."""
    if start is not None and phase_pedestal_free(start) and not free_phase_pedestal:
        raise ValueError(
            "the start payload fitted the phase pedestal: continue it with free_phase_pedestal"
        )
    torch.manual_seed(int(optim.seed))
    batch = data.batch
    dev = batch.power.device
    init = (
        init_from_payload(start) if start is not None else restart_init(measured, int(optim.seed))
    )
    model = FlightV4Model(
        data, measured, kappa=kappa, init=init, free_phase_pedestal=free_phase_pedestal
    )
    rng = np.random.default_rng(int(optim.seed))
    n_frames = int(batch.power.shape[1])
    t0 = time.time()

    with torch.no_grad():
        start_loss = float(model.objective(batch, grad=False))
    adam_losses: list[float] = []
    if int(optim.adam_steps) > 0:
        params = list(model.params.values())
        adam = torch.optim.Adam(params, lr=float(optim.adam_lr))
        for step in range(int(optim.adam_steps)):
            if int(optim.adam_batch) < n_frames:
                idx = np.sort(rng.choice(n_frames, size=int(optim.adam_batch), replace=False))
                sub = MD.batch_slice(batch, idx)
            else:
                sub = batch
            adam.zero_grad(set_to_none=False)
            loss = float(model.objective(sub, grad=True))
            adam.step()
            model.box()
            adam_losses.append(loss)
            if progress and step % progress == 0:
                print(f"  adam {step:5d}  loss {loss:.6g}", flush=True)
    _sync(dev)
    adam_s = time.time() - t0
    with torch.no_grad():
        after_adam = float(model.objective(batch, grad=False))

    stages: dict[str, Any] = {}
    if int(optim.lbfgs_frames) < n_frames and int(optim.lbfgs_iters) > 0:
        assert batch.frame_window is not None
        idx = np.unique(MD.stratified_frames(batch.frame_window, int(optim.lbfgs_frames)))
        subset = MD.batch_slice(batch, idx)
        stages["subset"] = _lbfgs_pass(model, subset, optim.lbfgs_iters, optim.lbfgs_history)
        stages["subset_restart"] = _lbfgs_pass(
            model, subset, max(1, optim.lbfgs_iters // 2), optim.lbfgs_history
        )
        if progress:
            print(f"  lbfgs subset {stages['subset_restart']['loss_after']:.6g}", flush=True)
    polish_iters = (
        int(optim.polish_iters) if stages or int(optim.lbfgs_iters) == 0 else int(optim.lbfgs_iters)
    )
    stages["polish"] = _lbfgs_pass(model, batch, polish_iters, optim.lbfgs_history)
    restarts: list[dict[str, Any]] = []
    moved: dict[str, float] = {}
    gain = gain_cell = math.inf
    gain_ok, converged, stop = False, False, "max_restart_passes"
    move_ok: dict[str, bool] = {}
    prev_loss = stages["polish"]["loss_after"]
    while len(restarts) < int(max_restart_passes):
        est = restarts[-1]["wall_s"] if restarts else 0.5 * stages["polish"]["wall_s"]
        if deadline_s is not None and time.time() - t0 + est > float(deadline_s):
            stop = "deadline"
            break
        before_restart = model.snapshot()
        out = _lbfgs_pass(model, batch, max(1, polish_iters // 2), optim.lbfgs_history)
        restarts.append(out)
        moved = movement(before_restart, model.snapshot())
        gain = max(0.0, prev_loss - out["loss_after"])
        prev_loss = out["loss_after"]
        gain_cell = gain / max(1, model.n_cells)
        gain_ok = bool(gain_cell < float(optim.tol_nats_per_cell))
        move_ok = {k: bool(moved[k] < tol) for k, tol in MOVE_TOL.items() if k in moved}
        converged = gain_ok and all(move_ok.values())
        if progress:
            print(
                f"  restart {len(restarts)} {out['loss_after']:.6g}  gain/cell {gain_cell:.3g}  "
                f"moved {moved}  converged {converged}",
                flush=True,
            )
        if converged:
            stop = "converged"
            break
    if restarts:
        stages["polish_restart"] = restarts[-1]
    stages["restart_passes"] = [{k: v for k, v in r.items() if k != "trace"} for r in restarts]

    with torch.no_grad():
        lp, lp_parts = model.log_prior()
        whittle = model.whittle(batch)
    total = whittle - float(lp)
    record = dict(
        objective=dict(
            total_nats=total,
            whittle_nats=whittle,
            neg_log_prior_nats=-float(lp),
            log_prior_parts=lp_parts,
            n_cells=model.n_cells,
            total_per_cell=total / max(1, model.n_cells),
            start_total_nats=start_loss,
            exposure_scale=batch.exposure_scale,
        ),
        optimiser=dict(
            **optim.as_dict(free_phase_pedestal=model.free_phase_pedestal),
            started_from_payload=start is not None,
            device=str(dev),
            chunk_frames=batch.chunk_frames,
            adam_first_loss=adam_losses[0] if adam_losses else None,
            adam_last_loss=adam_losses[-1] if adam_losses else None,
            adam_loss_head=adam_losses[:5],
            adam_loss_tail=adam_losses[-5:],
            adam_wall_s=adam_s,
            adam_s_per_step=adam_s / max(1, len(adam_losses)),
            total_after_adam=after_adam,
            stages=stages,
            convergence=dict(
                test="the last of the fresh-memory all-frames restart passes after the polish",
                gain_nats=gain if math.isfinite(gain) else None,
                gain_per_cell=gain_cell if math.isfinite(gain_cell) else None,
                gain_ok=gain_ok,
                movement=moved,
                movement_ok=move_ok,
                converged=bool(converged),
                stop=stop,
                n_restart_passes=len(restarts),
            ),
            wall_s=time.time() - t0,
        ),
    )
    return model, record


# ── export ──────────────────────────────────────────────────────────────────


def _np(v: Tensor) -> np.ndarray:
    return v.detach().cpu().numpy().astype(np.float64)


def payload(
    model: FlightV4Model,
    record: dict[str, Any],
    *,
    channel_gains: MD.ChannelGains | None,
    git: str | None = None,
) -> dict[str, Any]:
    """The ``noise-v4-fit/3`` flight payload of one restart (contract)."""
    data = model.data
    batch = data.batch
    grid = model.grid
    v = model.values()
    band_f = grid.freqs_hz[np.asarray(batch.band.cpu())]
    sigma_nu = float(v["sigma_nu"])
    ped = data.pedestal
    free = model.free_phase_pedestal
    if free:
        with torch.no_grad():
            s2p, gp, wp = _np(model.s2P()), _np(model.gP()), _np(model.width_phase())
    else:
        s2p, gp = np.asarray(ped["sigma2_phase"]), np.asarray(ped["gamma_phase_hz"])
        wp = V4.pedestal_width(gp, s2p)
    meas = model.meas
    array_response = None if channel_gains is None else channel_gains.array_response()
    return dict(
        schema=V4.FIT_SCHEMA,
        kind="flight",
        rig="michaels",
        mode=FLIGHT_V4_MODE,
        n_rotors=batch.n_rotors,
        n_mics=batch.n_mics,
        mics=list(data.mics),
        rotor_order=list(ROTOR_ORDER),
        blades=data.blades,
        pole_pairs=data.pole_pairs,
        f_ref_rev_s=float(SP.AMP_RPS_REF),
        sr=int(grid.sr),
        band_hz=[float(band_f.min()), float(band_f.max())],
        front_end=dict(sr_work=int(grid.sr_work)),
        params=dict(
            profile_aero_db=_np(v["p_a"]).tolist(),
            motor_orders=data.motor_orders.tolist(),
            profile_motor_db=_np(v["p_m"]).tolist(),
            **({} if data.line_band is None else {"line_band": data.line_band.as_dict()}),
            alpha_aero=float(v["alpha_a"]),
            alpha_motor=float(v["alpha_m"]),
            pedestal=dict(
                sigma2_amp=np.asarray(ped["sigma2_amp"]).tolist(),
                gamma_amp_hz=np.asarray(ped["gamma_amp_hz"]).tolist(),
                sigma2_phase=np.asarray(s2p).tolist(),
                gamma_phase_hz=np.asarray(gp).tolist(),
                width_phase_hz=np.asarray(wp).tolist(),
                held=dict(amplitude=True, phase=not free),
                source=dict(
                    amplitude=(
                        f"block wander {data.wander_path}: sigma2 = (sigma_v ln10/20)^2 capped at "
                        "v4_priors.amp_cap, gamma = 1/(2 pi tau_v), per order group"
                    ),
                    phase=(
                        "fitted per order: sigma2 capped at PHASE_SIGMA2_MAX, W capped at "
                        "W_MAX_HZ (bench_v4 capped coordinates), gamma = W (1 - e^-sigma2) "
                        "/ sigma2; started at the prior medians"
                        if free
                        else "prior medians: sigma2 = exp(PHASE_SIGMA2_LN[0]); W = c_W x 0.6745"
                    ),
                    sigma2_amp_uncapped=np.asarray(ped["sigma2_amp_uncapped"]).tolist(),
                ),
            ),
            shaft=dict(
                eps=sigma_nu / (2.0 * math.pi * float(SP.AMP_RPS_REF)),
                a_sigma=float(v["a_sigma"]),
                lam_ref_per_s=float(V4.FLIGHT_LAM),
                b_lam=0.0,
                f_ref_rev_s=float(SP.AMP_RPS_REF),
                pinned=["lam_ref_per_s", "b_lam"],
                sigma_nu_rad_s=sigma_nu,
                sigma_nu_note="sigma_ref at f_ref; per rotor and frame sigma_ref s^a_sigma",
            ),
            floor=dict(
                floor_rule=FLOOR_RULE_ONE,
                mean_db=float(meas.floor_mean_db),
                shape_z=_np(v["z"]).tolist(),
                shape_sd_db=float(meas.floor_shape_sd_db),
                ctrl_hz=np.asarray(grid.floor.ctrl_hz).tolist(),
                ctrl_db=_np(model.ctrl_db()).tolist(),
                b0=float(v["b0"]),
                b1=float(v["b1"]),
                b_f_lo_hz=B_F_LO_HZ,
                b_f_ref_hz=B_F_REF_HZ,
                static_rel=float(v["s"]),
                basis="experiments.noise_model.spectrum FloorBasis (tilt = 0), sr_work grid",
                sr_work=int(grid.sr_work),
            ),
            mic_response=dict(
                kind="array_geometry",
                array_response=array_response,
                geometry_db=np.asarray(data.geometry_db).tolist(),
                geometry_rule="Delta G_rm = G_rm - mean_r G_rm, G = -20 log10 d_rm "
                "(data_processing.sources.michaels.get_geometry)",
            ),
            wind=None,
        ),
        hierarchy=dict(
            pbar_aero_db=_np(v["pbar_a"]).tolist(),
            c_aero_db=_np(v["c_a_full"]).tolist(),
            pbar_motor_db=_np(v["pbar_m"]).tolist(),
            c_motor_db=_np(v["c_m_full"]).tolist(),
        ),
        objective=record["objective"],
        optimiser=record["optimiser"],
        priors=priors_record(model),
        measured=meas.record,
        pool=dict(
            members=list(batch.members),
            k_max=data.k_max,
            batch=dict(batch.diagnostics),
        ),
        git=git if git is not None else _git_sha(),
    )


def priors_record(model: FlightV4Model) -> dict[str, Any]:
    """Every prior value the fit used (contract ``priors``)."""
    return dict(
        profile_aero_centre=dict(
            rule="N(F-hat_k - C4_OFFSET - C4_ODD_PENALTY [k % B != 0], C4_SD)",
            offset_db=V4.C4_OFFSET_DB,
            odd_penalty_db=V4.C4_ODD_PENALTY_DB,
            sd_db=V4.C4_SD_DB,
            centre_db=_np(model.centre_a).tolist(),
        ),
        profile_motor_centre=dict(
            rule="N(F-hat_{3pn} - C4_OFFSET, C4_SD)", centre_db=_np(model.centre_m).tolist()
        ),
        profile_line_sd_db=V4.PROFILE_LINE_SD_DB,
        profile_rotor_sd_db=V4.PROFILE_ROTOR_SD_DB,
        rotor_offset_rule="sum over rotors pinned at 0",
        alpha_aero=list(V4.ALPHA_AERO),
        alpha_motor=list(V4.ALPHA_MOTOR),
        alpha_motor_max=V4.ALPHA_MOTOR_MAX,
        b0=list(V4.B0),
        b1=list(V4.B1),
        floor_z="N(0, I), control values mu + sigma_B (L z)",
        floor_shape_sd_min_db=FLOOR_SHAPE_SD_MIN_DB,
        static_rel_lognormal=list(STATIC_SHARE_LN),
        sigma_nu_lognormal=list(V4.FLIGHT_SIGMA_NU_LN),
        sigma_nu_at="f_ref",
        a_sigma_normal=list(V4.FLIGHT_A_SIGMA),
        lam_pinned_per_s=V4.FLIGHT_LAM,
        kappa=model.kappa,
        floor_push="+kappa sum_j cbar_j on the log prior (dB)",
        amp_groups=[list(g) for g in V4.AMP_GROUPS],
        amp_log_sd=V4.AMP_LOG_SD,
        phase_pedestal=(
            "free per order: log sigma2_phi ~ N(phase_sigma2_ln) truncated at "
            "phase_sigma2_max, W_phi ~ HalfNormal(c_w) truncated at w_max_hz (the bench priors, "
            "bench_v4.phase_pedestal_neg_log_prior)"
            if model.free_phase_pedestal
            else "held at the prior medians: sigma2_phi = exp(phase_sigma2_ln[0]), "
            "W_phi = c_w x the half-normal median"
        ),
        phase_sigma2_ln=list(V4.PHASE_SIGMA2_LN),
        c_w=V4.C_W,
        w_max_hz=V4.W_MAX_HZ,
        phase_sigma2_max=V4.PHASE_SIGMA2_MAX,
        c_w_note="v4_priors.C_W (step A0, even orders, every order)",
    )


# ── restarts ────────────────────────────────────────────────────────────────


def _spread(values: list[Any]) -> Any:
    a = np.asarray(values, dtype=np.float64)
    if a.ndim == 1:
        return float(a.max() - a.min())
    rng = a.max(axis=0) - a.min(axis=0)
    return dict(median=float(np.median(rng)), max=float(np.max(rng)))


def reduce_payloads(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """The lowest-objective restart, with the spread of every group over the
    restarts (spec step 6)."""
    if not payloads:
        raise ValueError("no restart payloads")
    best = min(payloads, key=lambda d: float(d["objective"]["total_nats"]))
    pr = [d["params"] for d in payloads]
    spread = dict(
        total_nats=_spread([d["objective"]["total_nats"] for d in payloads]),
        profile_aero_db=_spread([p["profile_aero_db"] for p in pr]),
        profile_motor_db=_spread([p["profile_motor_db"] for p in pr]),
        alpha_aero=_spread([p["alpha_aero"] for p in pr]),
        alpha_motor=_spread([p["alpha_motor"] for p in pr]),
        b0=_spread([p["floor"]["b0"] for p in pr]),
        b1=_spread([p["floor"]["b1"] for p in pr]),
        static_rel=_spread([p["floor"]["static_rel"] for p in pr]),
        floor_ctrl_db=_spread([p["floor"]["ctrl_db"] for p in pr]),
        sigma_nu_rad_s=_spread([p["shaft"]["sigma_nu_rad_s"] for p in pr]),
        a_sigma=_spread([p["shaft"]["a_sigma"] for p in pr]),
        sigma2_phase=_spread([p["pedestal"]["sigma2_phase"] for p in pr]),
        gamma_phase_hz=_spread([p["pedestal"]["gamma_phase_hz"] for p in pr]),
    )
    out = dict(best)
    out["restarts"] = dict(
        n=len(payloads),
        seeds=[d["optimiser"]["seed"] for d in payloads],
        total_nats=[d["objective"]["total_nats"] for d in payloads],
        converged=[d["optimiser"]["convergence"]["converged"] for d in payloads],
        selected_seed=best["optimiser"]["seed"],
        spread=spread,
    )
    return out
