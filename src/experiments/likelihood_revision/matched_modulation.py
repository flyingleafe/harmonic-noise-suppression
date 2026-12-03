"""Matched-mean-spectrum amplitude/phase identification test (pure helpers).

Question: once two generators have the SAME expected periodogram, does a
fourth-order, time-domain observable of the cruise renders still tell how much
of a line's modulation is amplitude (AM) and how much phase (PM)? This is a
conditional identification test with every other parameter known. It does not
test the acceptance criteria A1-A4, and it does not recover anything from real
audio.

Family. Start from a fixed physical payload (a real fit unit). For the
aerodynamic orders ``k = 1..20`` set ``sigma2_A + sigma2_phi = S = 0.06`` and
``gamma_A = gamma_phi = G = 0.18 Hz``. A class AM fraction ``f`` in ``(0, 1)``
gives ``sigma2_A = S f``, ``sigma2_phi = S (1 - f)``. ``width_phase_hz`` stays
consistent with the rate through :func:`experiments.noise_model.v4_priors.pedestal_width`.
Orders above 20, motor lines, powers, floor, shaft, speeds and responses are
unchanged. The v4 lag law of a line,
``exp[s2A expm1(-2 pi gA tau) + s2P expm1(-2 pi gP tau)]``, is then
``exp[S expm1(-2 pi G tau)]`` for every ``f``. Its Fourier transform is the
expected line shape, so every member has the same expected periodogram. The
renderer's chord correction is a function of the same law at one envelope
knot, so it is unchanged too. Equal expectations are a population statement;
a finite number of seeds need not give equal averages.

Observable. Use mic-mean periodograms on the campaign's non-overlapping
128 ms pool frames after channel normalisation. For each frame ``q`` and order
``k``, use the campaign's line cluster
``C_qk`` (:func:`.groups.cell_kinds`): ``Y_qk = log(sum_{f in C_qk} I_qf / K_qk)``.
``K_qk`` is the cluster's bin count. It is a deterministic reference fixed by
the labels and identical for every condition. Within each ``(window, k)``
chain, subtract the chain mean over its valid frames. Then compute the
lag-one covariance over adjacent valid frame pairs. No pair joins two windows
or crosses a frame without cells. A class value is the equal-weight mean over
its retained chains: windows by orders the fixed pilot calls visible.
Under pure AM a line's log power is ``2 a + const``, so its lag-one covariance
is ``4 s2A exp(-2 pi gA dt)``. Phase noise this slow leaves the power within
the cluster.

Estimator. Use two anchors per class, ``m0`` at ``f = 0.02`` and ``m1`` at
``f = 0.98``. These are averages over the calibration seeds. Then
``m(f) = m0 + (f - 0.02) / 0.96 (m1 - m0)``. ``f_hat`` minimises
``(m_obs - m(f))^2`` over ``[0, 1]``: the unclipped solution of the linear
equation, clipped. A class with no visible order or with ``m1 - m0 <= 0`` is
unidentifiable. It is reported that way, not repaired.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "ANCHOR_F",
    "CLASSES",
    "CONDITIONS",
    "GAMMA_HZ",
    "K_AFFECTED",
    "KERNEL_TOL",
    "MIN_PAIRS",
    "PASS_MEDIAN_ABS",
    "PASS_SIDE",
    "PED_KEYS",
    "TOTAL_S2",
    "chain_lag1",
    "class_means",
    "cluster_log_power",
    "estimate",
    "lag_kernel",
    "matched_payload",
    "nuisance_sha256",
    "order_fractions",
    "power_sha256",
    "primary",
    "visible_orders",
]

TOTAL_S2 = 0.06
GAMMA_HZ = 0.18
K_AFFECTED = 20
#: The line classes 1-3, 4-8 and 9-20 (:data:`.groups.ORDER_GROUPS`).
CLASSES = ((1, 3), (4, 8), (9, 20))
ANCHOR_F = (0.02, 0.98)
#: condition -> per-class AM fraction (calibration anchors homogeneous).
CONDITIONS: dict[str, tuple[float, float, float]] = {
    "cal02": (0.02, 0.02, 0.02),
    "cal98": (0.98, 0.98, 0.98),
    "testA": (0.2, 0.8, 0.2),
    "testB": (0.8, 0.2, 0.8),
}
KERNEL_TOL = 1e-10
#: A chain counts with at least this many adjacent valid frame pairs.
MIN_PAIRS = 8
#: Primary criterion per (case, class): median |f_hat - f| at most this, and
#: at least PASS_SIDE of the eight estimates on the correct side of 0.5.
PASS_MEDIAN_ABS = 0.2
PASS_SIDE = 7
#: Pilot visibility: exp - floor >= VISIBLE_DB over the floor (``lr_fit._visible``).
VISIBLE_DB = 3.0
PED_KEYS = ("sigma2_amp", "gamma_amp_hz", "sigma2_phase", "gamma_phase_hz", "width_phase_hz")


def _sha(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def order_fractions(per_class: Sequence[float]) -> np.ndarray:
    """``(K_AFFECTED,)`` AM fraction of each order ``1..20`` from its class value."""
    if len(per_class) != len(CLASSES):
        raise ValueError(f"need {len(CLASSES)} class fractions, got {len(per_class)}")
    out = np.empty(K_AFFECTED)
    for (lo, hi), f in zip(CLASSES, per_class, strict=True):
        if not 0.0 < float(f) < 1.0:
            raise ValueError(f"AM fraction must be strictly inside (0, 1), got {f}")
        out[lo - 1 : hi] = float(f)
    return out


def matched_payload(pay: Mapping[str, Any], f_k: np.ndarray) -> dict[str, Any]:
    """``pay`` with the pedestal of orders ``1..20`` on the matched family at AM
    fractions ``f_k`` (module docstring); everything else as given."""
    from experiments.noise_model import v4_priors as V4

    f_k = np.asarray(f_k, dtype=np.float64)
    if f_k.shape != (K_AFFECTED,) or not np.all((f_k > 0.0) & (f_k < 1.0)):
        raise ValueError("f_k must hold K_AFFECTED fractions strictly inside (0, 1)")
    out = copy.deepcopy(dict(pay))
    ped = out["params"]["pedestal"]
    if any(len(ped[key]) < K_AFFECTED for key in PED_KEYS):
        raise ValueError(f"the payload's pedestal has fewer than {K_AFFECTED} orders")
    s2a = TOTAL_S2 * f_k
    s2p = TOTAL_S2 * (1.0 - f_k)
    new = dict(
        sigma2_amp=s2a,
        gamma_amp_hz=np.full(K_AFFECTED, GAMMA_HZ),
        sigma2_phase=s2p,
        gamma_phase_hz=np.full(K_AFFECTED, GAMMA_HZ),
        width_phase_hz=np.asarray(V4.pedestal_width(np.full(K_AFFECTED, GAMMA_HZ), s2p)),
    )
    for key in PED_KEYS:
        vals = [float(v) for v in ped[key]]
        vals[:K_AFFECTED] = new[key].tolist()
        ped[key] = vals
    out["matched_modulation"] = dict(
        k_affected=K_AFFECTED, total_sigma2=TOTAL_S2, gamma_hz=GAMMA_HZ, am_fraction=f_k.tolist()
    )
    return out


def nuisance_sha256(pay: Mapping[str, Any]) -> str:
    """sha256 of everything a matched member does NOT change: the payload
    without its ``matched_modulation`` record and without the first
    :data:`K_AFFECTED` entries of the pedestal arrays (orders above 20 kept)."""
    p = copy.deepcopy(dict(pay))
    p.pop("matched_modulation", None)
    ped = p["params"]["pedestal"]
    for key in PED_KEYS:
        ped[key] = list(ped[key])[K_AFFECTED:]
    return _sha(p)


def power_sha256(pay: Mapping[str, Any]) -> str:
    """sha256 of the line powers and their speed laws."""
    pr = pay["params"]
    keys = ("profile_aero_db", "profile_motor_db", "alpha_aero", "alpha_motor", "motor_orders")
    return _sha({k: pr.get(k) for k in keys})


def lag_kernel(ped: Mapping[str, Any], tau_s: np.ndarray, k_max: int | None = None) -> np.ndarray:
    """``(K, n)`` v4 lag law of each order on lags ``tau_s`` (numpy twin of
    ``flight_v4._pedestal_lag_t``)."""
    k = len(ped["sigma2_amp"]) if k_max is None else int(k_max)
    a, ga, p, gp = (np.asarray(ped[key], dtype=np.float64)[:k, None] for key in PED_KEYS[:4])
    tau = np.asarray(tau_s, dtype=np.float64)[None, :]
    return np.exp(a * np.expm1(-2.0 * math.pi * ga * tau) + p * np.expm1(-2.0 * math.pi * gp * tau))


def visible_orders(exp: Sequence[float], floor: Sequence[float], k_max: int) -> np.ndarray:
    """Orders ``<= min(k_max, 20)`` with ``exp - floor >= 3 dB`` over the floor
    (the campaign's ``lr_fit._visible`` on a fixed pilot record)."""
    e, fl = np.asarray(exp, dtype=np.float64), np.asarray(floor, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(np.maximum(e - fl, 0.0) / fl)
    k = np.arange(1, e.size + 1)
    return k[(db >= VISIBLE_DB) & (k <= min(int(k_max), K_AFFECTED))]


def cluster_log_power(
    power: np.ndarray, kind: np.ndarray, index: np.ndarray, orders: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """``(Y, K)`` each ``(n_c, len(orders))``: ``Y = log(sum_C I / K)`` over the
    LINE cells of each order (``kind == 0``), NaN where a frame has none;
    ``power``, ``kind``, ``index`` ``(n_c, Fb)`` on the band bins."""
    from .groups import LINE

    p = np.asarray(power, dtype=np.float64)
    if p.shape != kind.shape or p.shape != index.shape:
        raise ValueError(f"power {p.shape}, kind {kind.shape}, index {index.shape} differ")
    ys, ks = [], []
    for k in orders:
        sel = (kind == LINE) & (index == int(k))
        n = sel.sum(axis=1)
        s = np.where(sel, p, 0.0).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ys.append(np.where(n > 0, np.log(s / np.maximum(n, 1)), np.nan))
        ks.append(n)
    return np.stack(ys, axis=1), np.stack(ks, axis=1)


def chain_lag1(
    y: np.ndarray, frame_window: np.ndarray, min_pairs: int = MIN_PAIRS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(c1, n_pairs, n_valid)`` each ``(n_windows, n_orders)``: per window and
    order, the lag-one covariance of ``y`` about the chain's mean over its valid
    (finite) frames, averaged over pairs of ADJACENT valid frames of that window
    only. ``c1`` is NaN under ``min_pairs`` pairs. The frames of a window must
    be consecutive in the pool (the campaign's frame order)."""
    y = np.asarray(y, dtype=np.float64)
    fw = np.asarray(frame_window, dtype=np.int64)
    wins = np.unique(fw)
    c1 = np.full((wins.size, y.shape[1]), np.nan)
    n_pairs = np.zeros(c1.shape, dtype=np.int64)
    n_valid = np.zeros(c1.shape, dtype=np.int64)
    for i, w in enumerate(wins):
        idx = np.flatnonzero(fw == w)
        if np.any(np.diff(idx) != 1):
            raise ValueError(f"frames of window {w} are not consecutive")
        yw = y[idx]
        ok = np.isfinite(yw)
        for j in range(y.shape[1]):
            v = ok[:, j]
            n_valid[i, j] = int(v.sum())
            if not v.any():
                continue
            d = np.where(v, yw[:, j] - yw[v, j].mean(), 0.0)
            pair = v[:-1] & v[1:]
            n_pairs[i, j] = int(pair.sum())
            if n_pairs[i, j] >= min_pairs:
                c1[i, j] = float(np.sum((d[:-1] * d[1:])[pair]) / n_pairs[i, j])
    return c1, n_pairs, n_valid


def class_means(
    c1: np.ndarray, orders: Sequence[int], visible: Sequence[int]
) -> list[dict[str, Any]]:
    """Per class of :data:`CLASSES`: the equal-weight mean of ``c1`` over its
    available (window, visible order) chains, with the chains and orders kept."""
    ords = np.asarray(orders, dtype=np.int64)
    vis = set(int(v) for v in visible)
    out = []
    for lo, hi in CLASSES:
        cols = [j for j, k in enumerate(ords) if lo <= k <= hi and int(k) in vis]
        vals = c1[:, cols] if cols else np.zeros((c1.shape[0], 0))
        ok = np.isfinite(vals)
        kept = sorted({int(ords[cols[j]]) for j in np.flatnonzero(ok.any(axis=0))})
        out.append(
            dict(
                cls=f"{lo}-{hi}",
                m=float(vals[ok].mean()) if ok.any() else None,
                n_chains=int(ok.sum()),
                orders=kept,
            )
        )
    return out


def estimate(m_obs: float, m0: float, m1: float) -> dict[str, Any]:
    """Bounded least squares of ``(m_obs - m(f))^2`` on ``[0, 1]`` with the
    two-anchor line ``m(f)``; ``None`` estimate when ``m1 - m0 <= 0``."""
    lo, hi = ANCHOR_F
    contrast = float(m1) - float(m0)
    if not contrast > 0.0:
        return dict(f_unclipped=None, f_hat=None, clipped=None, identifiable=False)
    fu = lo + (hi - lo) * (float(m_obs) - float(m0)) / contrast
    fh = min(1.0, max(0.0, fu))
    return dict(f_unclipped=fu, f_hat=fh, clipped=bool(fh != fu), identifiable=True)


def primary(f_hat: Sequence[float], f_true: Sequence[float]) -> dict[str, Any]:
    """Per (case, class): median absolute error, estimates on the correct side
    of 0.5 (strictly), and the pass flag; the constant-0.5 baseline's MAE."""
    fh, ft = np.asarray(f_hat, dtype=np.float64), np.asarray(f_true, dtype=np.float64)
    err = np.abs(fh - ft)
    side = int(np.sum(np.where(ft > 0.5, fh > 0.5, fh < 0.5)))
    med = float(np.median(err))
    return dict(
        n=int(fh.size),
        median_abs_err=med,
        mean_abs_err=float(err.mean()),
        correct_side=side,
        pass_=bool(med <= PASS_MEDIAN_ABS and side >= PASS_SIDE),
        constant_half_mae=float(np.mean(np.abs(0.5 - ft))),
    )
