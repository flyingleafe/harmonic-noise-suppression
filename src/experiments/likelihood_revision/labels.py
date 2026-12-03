"""Label validity: the harmonic-comb gate and the refined D3SET hover labels.

The D3SET speed labels are the COMMANDED throttle mapped through the
publisher's static PWM-to-BPF calibration (``actuator.csv``), not measured
speeds, and in steady flight the lines sit 1-3 % away from them, differently
per rotor and per flight. Two tools:

:func:`comb_gate`
    a model-free check of a label track against the audio. Hann frames of
    ``frame_s`` (1 s), hop ``hop_s`` (0.5 s), a zero-padded periodogram on a
    grid of at most ``df_max_hz`` (0.1 Hz), power averaged over microphones.
    For rotor ``r`` and scale ``s``::

        C_r(s) = mean_{q, m} [ log P_q(B m s f_r(q)) - median log P_q(+-60 Hz of B m f_r(q)) ]

    over frames ``q`` and blade-pass harmonics ``m`` (``B`` blades) whose
    scaled line stays at or below the band limit for every scanned ``s``;
    ``f_r(q)`` is the frame mean of the label. ``C_r(1)`` reads how well the
    label lands on its lines (0 = on the noise floor), ``s_hat_r = argmax C_r``
    over ``|s - 1| <= max_dev`` the scale the lines actually sit at. A pooled
    scan (one common ``s``) is the mean of the rotors' curves.

:func:`refine_window`
    the window's four tracks re-estimated from the audio with the project's
    F_VK trajectory refiner (:func:`tracking.fitness_vk.optimize_trajectory`,
    the refiner ``scripts/refine_dregon_rps.py`` drives), seeded by the
    commands low-passed at 2 Hz and pre-scaled per rotor: a flight scale per
    rotor (the argmax of its gate curve pooled over the flight's windows,
    +-5 %; the commands are a static calibration) and, per window, the best
    comb within +-1.5 % of it, chosen jointly so that rotors expected apart
    never share a comb; then a constant per-rotor level polish (gate maximum
    within +-0.5 %), kept only where it scores a comb at least as high as the
    seed (else the seeded constant scale: the fallback). A rotor without a comb
    in the window gets the median seed scale of the window's visible rotors; a
    pair merged by the refiner against its commands gives the weaker rotor its
    seed scale; a pair the commands bring together is flagged as a crossing.

The D3SET hover support (``Flights/Distance test flights/24 avril vol 2``,
16 kHz mono, onboard microphone) is read by :func:`d3_recording` (the pinned
GitHub LFS objects, sha256-checked; ``N/A`` rows dropped) and cut by
:func:`d3hover_windows`. CLI: ``scripts/lr_labels.py``.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .data import ASSETS, CASE_SPECS, INPUTS_ROOT, Window, _atomic_fetch

__all__ = [
    "BLADES",
    "D3HOVER_FIT",
    "D3HOVER_HELDOUT",
    "D3HOVER_RECORDING",
    "D3Recording",
    "GateResult",
    "LABELS_ASSET",
    "Refinement",
    "close_groups",
    "comb_gate",
    "d3_recording",
    "d3hover_windows",
    "flight_scales",
    "load_hover_labels",
    "pair_report",
    "refine_window",
    "save_hover_labels",
    "seed_gate",
    "seed_scales",
]

#: Blade count of all three cases' rotors.
BLADES = 2
D3HOVER_RECORDING = "Flights/Distance test flights/24 avril vol 2"
#: Steady supports of the hover flight (every rotor's command sd < 2 % of its mean).
D3HOVER_FIT: tuple[float, ...] = (174.0, 200.0, 214.0, 273.0, 311.0, 331.0, 379.0, 435.0)
D3HOVER_FIT_DUR = 4.0
D3HOVER_HELDOUT: tuple[float, ...] = (282.0, 402.0)
D3HOVER_HELDOUT_DUR = 8.0
D3HOVER_BAND_HZ = 3600.0
LABELS_ASSET = ASSETS / "d3hover_labels.npz"
#: Refined-track grid (``scripts/refine_dregon_rps.HOP_S``, the BEATVK frame grid).
HOP_S = 0.032
_D3_FILES = ("drone.wav", "actuator.csv", "isflying.csv", "StartTimestamp.csv")


# ── the gate ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GateResult:
    """Comb scores of one window: ``curves[r, i] = C_r(scales[i])``."""

    scales: np.ndarray  # (S,)
    curves: np.ndarray  # (R, S); nan for a rotor with no harmonic in band
    f_mean: np.ndarray  # (R,) window-mean label, rev/s
    n_frames: int
    n_harmonics: np.ndarray  # (R,) blade-pass harmonics per frame (first frame)

    @property
    def i_one(self) -> int:
        return int(np.argmin(np.abs(self.scales - 1.0)))

    def c_one(self) -> np.ndarray:
        return self.curves[:, self.i_one]

    def s_hat(self) -> np.ndarray:
        return np.array([_argmax_or_nan(self.scales, c) for c in self.curves])

    def c_hat(self) -> np.ndarray:
        return np.array([np.nan if np.isnan(c).all() else float(np.nanmax(c)) for c in self.curves])

    def pooled(self, rotors: Sequence[int] | None = None) -> dict[str, float]:
        """One common scale for ``rotors`` (default all): the mean of their curves."""
        idx = list(range(self.curves.shape[0])) if rotors is None else list(rotors)
        rows = self.curves[idx]
        rows = rows[~np.isnan(rows).all(axis=1)]
        if not len(rows):
            return {"c1": math.nan, "s_hat": math.nan, "c_hat": math.nan}
        c = rows.mean(axis=0)
        return {
            "c1": float(c[self.i_one]),
            "s_hat": _argmax_or_nan(self.scales, c),
            "c_hat": float(c.max()),
        }

    def summary(self, groups: Sequence[Sequence[int]] | None = None) -> dict[str, Any]:
        """Plain-JSON reading: per rotor, pooled over all, and per close group."""
        out: dict[str, Any] = {
            "f_mean": _round(self.f_mean, 4),
            "n_frames": self.n_frames,
            "n_harmonics": [int(n) for n in self.n_harmonics],
            "c1": _round(self.c_one(), 4),
            "s_hat": _round(self.s_hat(), 5),
            "c_hat": _round(self.c_hat(), 4),
            "pooled": {k: round(v, 5) for k, v in self.pooled().items()},
        }
        if groups is not None:
            out["groups"] = [
                {
                    "rotors": [int(r) for r in g],
                    **{k: round(v, 5) for k, v in self.pooled(g).items()},
                }
                for g in groups
            ]
        return out


def _round(a: np.ndarray, nd: int) -> list[float | None]:
    return [None if not np.isfinite(v) else round(float(v), nd) for v in a]


def _argmax_or_nan(x: np.ndarray, y: np.ndarray) -> float:
    return math.nan if np.isnan(y).all() else float(x[int(np.nanargmax(y))])


def scan_scales(max_dev: float = 0.02, step: float = 0.0002) -> np.ndarray:
    """``1 + i * step`` for ``|i * step| <= max_dev`` (1 is on the grid exactly)."""
    n = int(round(max_dev / step))
    return 1.0 + np.arange(-n, n + 1) * step


def _frame_log_power(
    audio: np.ndarray, sr: float, frame_s: float, hop_s: float, df_max_hz: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """``(frame starts (samples), log mic-mean periodogram (Q, F), bin width Hz)``."""
    x = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    n = int(round(frame_s * sr))
    hop = int(round(hop_s * sr))
    n_fft = 1 << max(int(math.ceil(math.log2(sr / df_max_hz))), int(math.ceil(math.log2(n))))
    starts = np.arange(0, x.shape[1] - n + 1, hop)
    if not len(starts):
        raise ValueError(f"window of {x.shape[1]} samples is shorter than one {n}-sample frame")
    win = np.hanning(n)
    logp = np.empty((len(starts), n_fft // 2 + 1))
    for q, s0 in enumerate(starts):
        spec = np.fft.rfft(x[:, s0 : s0 + n] * win, n_fft, axis=-1)
        logp[q] = np.log(np.mean(spec.real**2 + spec.imag**2, axis=0) + 1e-300)
    return starts, logp, sr / n_fft


def comb_gate(
    audio: np.ndarray,
    sr: float,
    rps: np.ndarray,
    *,
    blades: int = BLADES,
    band_hz: float,
    frame_s: float = 1.0,
    hop_s: float = 0.5,
    df_max_hz: float = 0.1,
    max_dev: float = 0.02,
    step: float = 0.0002,
    half_hz: float = 60.0,
) -> GateResult:
    """The label-validity gate of one window (module docstring).

    ``audio``: ``(M, T)`` or ``(T,)``; ``rps``: ``(R, T)`` rev/s on the audio
    grid. Harmonic ``m`` of rotor ``r`` enters frame ``q`` when
    ``blades m s_max f_r(q) <= min(band_hz, sr / 2)``, so every scanned scale
    is scored on the same harmonic set. ``log P`` at a scaled line is read by
    linear interpolation on the zero-padded grid.
    """
    x = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    r = np.atleast_2d(np.asarray(rps, dtype=np.float64))
    if r.shape[1] != x.shape[1]:
        raise ValueError(f"rps {r.shape} is not on the audio grid {x.shape}")
    scales = scan_scales(max_dev, step)
    starts, logp, df = _frame_log_power(x, sr, frame_s, hop_s, df_max_hz)
    n = int(round(frame_s * sr))
    f_top = min(band_hz, 0.5 * sr)
    half = max(int(round(half_hz / df)), 1)
    n_bins = logp.shape[1]
    sums = np.zeros((r.shape[0], len(scales)))
    counts = np.zeros(r.shape[0])
    n_harm = np.zeros(r.shape[0], dtype=int)
    for q, s0 in enumerate(starts):
        f_frame = r[:, s0 : s0 + n].mean(axis=1)
        for i, f in enumerate(f_frame):
            if not f > 0:
                continue
            m_max = int(math.floor(f_top / (blades * scales[-1] * f)))
            if q == 0:
                n_harm[i] = m_max
            for m in range(1, m_max + 1):
                fc = blades * m * f
                k0 = int(round(fc / df))
                base = np.median(logp[q, max(k0 - half, 1) : min(k0 + half + 1, n_bins)])
                pos = blades * m * scales * f / df
                lo = np.floor(pos).astype(int)
                frac = pos - lo
                vals = (1.0 - frac) * logp[q, lo] + frac * logp[q, lo + 1]
                sums[i] += vals - base
                counts[i] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        curves = sums / counts[:, None]
    curves[counts == 0] = np.nan
    return GateResult(scales, curves, r.mean(axis=1), len(starts), n_harm)


def close_groups(f_mean: np.ndarray, tol: float = 0.01) -> list[list[int]]:
    """Rotors whose mean speeds chain within ``tol`` (relative) of each other;
    singletons included, ordered by speed."""
    order = [int(i) for i in np.argsort(f_mean)]
    groups: list[list[int]] = [[order[0]]]
    for a, b in zip(order, order[1:]):
        if f_mean[b] <= f_mean[a] * (1.0 + tol):
            groups[-1].append(b)
        else:
            groups.append([b])
    return [sorted(g) for g in groups]


# ── the D3SET hover source ──────────────────────────────────────────────────


@dataclass(frozen=True)
class D3Recording:
    """One D3SET flight as released: audio, the actuator labels and the
    airborne flag. ``tracks`` = actuator BPF / 2 blades (rev/s) on ``t``."""

    key: str
    audio: np.ndarray  # (1, N) float32
    sr: int
    t: np.ndarray  # (n,) label times, s from the audio start
    tracks: np.ndarray  # (4, n) rev/s
    flying_t: np.ndarray
    flying: np.ndarray


def _source_dir(key: str) -> Path:
    """Local mirror of one flight's pinned files; the incumbent case keeps the
    directory :func:`.data._d3_source` uses."""
    if key == CASE_SPECS["d3set"].recording:
        return INPUTS_ROOT / "d3set" / "source"
    return INPUTS_ROOT / "d3set" / key.replace("/", "__").replace(" ", "_")


def _read_table(path: Path) -> np.ndarray:
    """A ``;``-separated D3SET table with its header dropped and every row that
    holds an ``N/A`` (or anything non-numeric) removed."""
    tab = np.genfromtxt(
        path,
        delimiter=";",
        skip_header=1,
        missing_values=('"N/A"', "N/A"),
        filling_values=np.nan,
        dtype=np.float64,
    )
    tab = np.atleast_2d(tab)
    return tab[np.isfinite(tab).all(axis=1)]


@lru_cache(maxsize=2)
def d3_recording(key: str) -> D3Recording:
    """The pinned LFS objects of flight ``key`` (``data_processing.sources.d3set``),
    each fetched once with its size and sha256 checked (:func:`.data._atomic_fetch`).
    For the incumbent flight this reads the same arrays as :func:`.data._d3_source`."""
    from urllib.parse import quote
    from urllib.request import urlopen

    import soundfile as sf

    from data_processing.sources import d3set as D3

    pinned = {p: (n, h) for p, n, h in D3.pinned_files()}
    src = _source_dir(key)
    for name in _D3_FILES:
        size, expected = pinned[f"{key}/{name}"]

        def download(part: Path, name: str = name, size: int = size) -> None:
            with urlopen(D3.MEDIA_URL + quote(f"{key}/{name}"), timeout=240) as resp:
                part.write_bytes(resp.read(size + 1))

        _atomic_fetch(
            src / name, expected, download, size=size, label=f"pinned D3SET file {key}/{name}"
        )
    audio, sr = sf.read(src / "drone.wav", dtype="float32", always_2d=True)
    table = _read_table(src / "actuator.csv")
    flying = _read_table(src / "isflying.csv")
    t0 = int((src / "StartTimestamp.csv").read_text().splitlines()[1])
    return D3Recording(
        key,
        np.ascontiguousarray(audio.T),
        int(sr),
        table[:, -1] / 1000,
        table[:, :4].T / 2,
        (flying[:, 1] - t0) / 1000,
        flying[:, 0],
    )


def d3hover_windows(split: str) -> list[Window]:
    """The hover flight's support windows of ``split`` (``fit``: 8 x 4 s,
    ``heldout``: 2 x 8 s) at the native 16 kHz, labels = commands interpolated
    onto the audio grid; the same airborne and label-clock checks as
    :func:`.data._d3_windows`."""
    rec = d3_recording(D3HOVER_RECORDING)
    if rec.sr != 16000 or rec.audio.shape[0] != 1:
        raise ValueError(f"{D3HOVER_RECORDING}: {rec.audio.shape} @ {rec.sr}")
    if split == "fit":
        starts, length, tag = D3HOVER_FIT, D3HOVER_FIT_DUR, "fit"
    elif split == "heldout":
        starts, length, tag = D3HOVER_HELDOUT, D3HOVER_HELDOUT_DUR, "holdout"
    else:
        raise ValueError(f"unknown split {split!r}")
    out = []
    for i, start in enumerate(starts, 1):
        a, n = int(round(start * rec.sr)), int(round(length * rec.sr))
        grid = start + np.arange(n) / rec.sr
        state = rec.flying[np.clip(np.searchsorted(rec.flying_t, grid, side="right") - 1, 0, None)]
        if state.min() != 1:
            raise ValueError(f"D3SET hover interval is not entirely airborne: {start}+{length}s")
        lo, hi = np.searchsorted(rec.t, [start, start + length])
        if not (0 < lo < hi < len(rec.t)) or np.diff(rec.t[lo - 1 : hi + 1]).max() > 0.05:
            raise ValueError(
                f"D3SET hover interval lacks a continuous label clock: {start}+{length}s"
            )
        rates = np.stack([np.interp(grid, rec.t, tr) for tr in rec.tracks])
        out.append(
            Window(
                "d3hover",
                split,
                D3HOVER_RECORDING,
                float(start),
                float(length),
                rec.sr,
                rec.audio[:, a : a + n].astype(np.float64),
                rates,
                f"d3set_24_avril_vol_2_{tag}{i}@{start:.3f}+{length:g}",
            )
        )
    return out


# ── refinement ──────────────────────────────────────────────────────────────

#: A rotor is VISIBLE in a window when its best comb score reaches this.
VISIBLE_C = 0.5
#: Flight scan half-width. The commands are a static PWM-to-BPF calibration,
#: so each rotor's label error is mostly ONE scale per flight (measured on the
#: hover flight: -1.4 %, -2.1 %, -3.6 % for rotors 0, 1, 3), plus a slow drift.
FLIGHT_MAX_DEV = 0.05
#: A rotor whose window-pooled comb never reaches this has no flight scale
#: (no comb anywhere): it keeps its command in every window.
FLIGHT_VISIBLE_C = 0.25
#: Window seed scan: +- this around the rotor's flight scale (the drift; the
#: partner rotor's comb sits 2-4 % away and is kept out of reach).
SEED_HALF = 0.015
#: Two rotors expected apart (flight-scaled commands more than
#: ``CLOSE_REV_S`` apart) must be seeded at least ``MIN_SEED_SEP_REV_S`` apart;
#: rotors expected together may share a comb (a mono recording cannot split them).
CLOSE_REV_S = 2.0
MIN_SEED_SEP_REV_S = 1.0
#: Comb peaks per rotor the joint seed choice considers.
SEED_PEAKS = 4
#: The level polish: one constant scale per rotor on the refiner's output, within this.
POLISH_MAX_DEV = 0.005
#: ``scripts/refine_dregon_rps.MAX_MOVE_REV_S``: a larger move is not a label correction.
MAX_MOVE_REV_S = 3.0
#: ``scripts/refine_dregon_rps.K_LADDER`` (capped at the window's ``k_cap``).
K_LADDER = (5, 10, 20, 40)
KNOT_S = 0.25
#: The commands are low-passed at this rate before seeding
#: (:func:`tracking.telemetry_refit.presmooth`): the throttle command jitters
#: by +-2 rev/s frame to frame, which a spinning rotor's inertia filters out,
#: and the refiner's ``KNOT_S`` spline can neither follow nor remove it.
PRESMOOTH_HZ = 2.0
#: The two rotor pairs that hover close together on the D3SET drone.
D3_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (2, 3))
#: Pair guards: smoothed commands within ``CROSS_CMD_REV_S`` = a crossing (kept,
#: flagged); refined tracks within ``MERGE_REV_S`` otherwise = a tracker merge.
CROSS_CMD_REV_S = 1.5
MERGE_REV_S = 0.5


def _interior_peaks(curve: np.ndarray, mask: np.ndarray, n: int) -> list[int]:
    """Indices of the ``n`` highest strict interior local maxima of ``curve``
    inside ``mask`` (a maximum on the edge of the range is not a comb)."""
    c = np.where(mask, curve, -np.inf)
    idx = [
        i
        for i in range(1, len(c) - 1)
        if mask[i - 1] and mask[i + 1] and c[i] >= c[i - 1] and c[i] > c[i + 1]
    ]
    idx.sort(key=lambda i: -c[i])
    return idx[:n]


def flight_scales(
    gates: Sequence[GateResult], *, visible: float = FLIGHT_VISIBLE_C
) -> tuple[np.ndarray, np.ndarray]:
    """``(flight scale per rotor, pooled best score)`` from window gates on one
    common scale grid: the argmax of each rotor's curve averaged over the
    windows. A partner rotor's comb lands at a different scale in every window
    (the commanded ratio moves), the rotor's own at the same one, so pooling
    picks the calibration. ``nan`` for a rotor whose pooled best is below
    ``visible``."""
    curves = np.stack([g.curves for g in gates]).mean(axis=0)
    scales = gates[0].scales
    out = np.full(curves.shape[0], np.nan)
    best = np.full(curves.shape[0], np.nan)
    for r, c in enumerate(curves):
        if np.isnan(c).all():
            continue
        i = int(np.nanargmax(c))
        best[r] = c[i]
        if c[i] >= visible:
            out[r] = scales[i]
    return out, best


def seed_scales(
    gate: GateResult,
    flight: np.ndarray,
    *,
    half: float = SEED_HALF,
    visible: float = VISIBLE_C,
    close: float = CLOSE_REV_S,
    min_sep: float = MIN_SEED_SEP_REV_S,
    n_peaks: int = SEED_PEAKS,
) -> tuple[np.ndarray, np.ndarray]:
    """``(scale per rotor, visible mask)`` for one window.

    Rotor ``r``'s candidates are the interior comb peaks of its window curve
    within ``+-half`` of its flight scale; it is visible when the best reaches
    ``visible``. One peak per visible rotor, chosen JOINTLY: the combination
    with the largest summed score that keeps every pair expected apart
    (flight-scaled mean commands more than ``close`` rev/s apart) at least
    ``min_sep`` rev/s apart. An invisible rotor (or one without a flight
    scale) keeps its command (scale 1).
    """
    n_r = gate.curves.shape[0]
    options: list[list[tuple[float, float]]] = []
    for r in range(n_r):
        if np.isnan(flight[r]):
            options.append([])
            continue
        mask = np.abs(gate.scales - flight[r]) <= half + 1e-12
        options.append(
            [
                (float(gate.scales[i]), float(gate.curves[r, i]))
                for i in _interior_peaks(gate.curves[r], mask, n_peaks)
                if gate.curves[r, i] >= visible
            ]
        )
    vis = np.array([bool(o) for o in options])
    expected = np.where(np.isnan(flight), 1.0, flight) * gate.f_mean
    choices = [o if o else [(1.0, 0.0)] for o in options]
    best: tuple[float, tuple[tuple[float, float], ...]] | None = None
    for combo in itertools.product(*choices):
        f = np.array([s for s, _ in combo]) * gate.f_mean
        clash = any(
            vis[i]
            and vis[j]
            and abs(expected[i] - expected[j]) > close
            and abs(f[i] - f[j]) < min_sep
            for i, j in itertools.combinations(range(n_r), 2)
        )
        score = sum(c for _, c in combo)
        if not clash and (best is None or score > best[0]):
            best = (score, combo)
    if best is None:  # no admissible combination: every rotor on its own best
        return np.array([c[0][0] for c in choices]), vis
    return np.array([s for s, _ in best[1]]), vis


def pair_report(
    rps: np.ndarray, command: np.ndarray, pairs: Sequence[tuple[int, int]] = D3_PAIRS
) -> dict[str, Any]:
    """Swap/merge check of close rotor pairs: per pair the minimum separation
    (rev/s) of ``rps`` over the window, the minimum separation of ``command``
    (the reference: the commands, or the tracks expected from them), and
    whether ``rps`` keeps the reference ordering at every frame where the
    reference pair differs by more than 0.5 rev/s (by the window means otherwise)."""
    out: dict[str, Any] = {"pairs": [], "min_sep": [], "command_min_sep": [], "order_kept": []}
    for a, b in pairs:
        d_ref = rps[a] - rps[b]
        d_cmd = command[a] - command[b]
        mask = np.abs(d_cmd) > 0.5
        if mask.any():
            kept = bool(np.all(np.sign(d_ref[mask]) == np.sign(d_cmd[mask])))
        else:
            kept = bool(np.sign(d_ref.mean()) == np.sign(d_cmd.mean()))
        out["pairs"].append([int(a), int(b)])
        out["min_sep"].append(round(float(np.abs(d_ref).min()), 3))
        out["command_min_sep"].append(round(float(np.abs(d_cmd).min()), 3))
        out["order_kept"].append(kept)
    return out


@dataclass(frozen=True)
class Refinement:
    """One window's refined tracks on ``ft`` and how each rotor got its track.

    ``method[r]``, every track built on the commands low-passed at
    ``PRESMOOTH_HZ``:

    * ``"fvk+scale"``: the F_VK refiner from the seeded commands, then the
      constant level polish;
    * ``"scale"``: the FALLBACK, the seeded constant scale (the rotor's comb
      ``s_hat``) on the command, where the refiner's guards rejected the rotor
      or its polished track scores a lower comb than the seed;
    * ``"scale(merge)"``: as ``"scale"``, for the weaker rotor of a pair the
      refiner merged (closer than ``MERGE_REV_S``) although the smoothed
      commands keep it more than ``CROSS_CMD_REV_S`` apart;
    * ``"median-scale"``: no visible comb in this window, the command at the
      median seed scale of the window's visible rotors (the calibration error
      is mostly common: battery sag)."""

    ft: np.ndarray  # (N,) s from the window start
    rps: np.ndarray  # (R, N) final rev/s
    command: np.ndarray  # (R, N)
    tracker: np.ndarray  # (R, N) the refiner's raw output
    seed_scale: np.ndarray  # (R,)
    polish_scale: np.ndarray  # (R,)
    visible: np.ndarray  # (R,) bool
    method: tuple[str, ...]
    diag: dict[str, Any]


def seed_gate(
    audio: np.ndarray,
    sr: int,
    command: np.ndarray,
    ft: np.ndarray,
    *,
    band_hz: float,
    blades: int = BLADES,
) -> tuple[np.ndarray, GateResult]:
    """``(commands low-passed at PRESMOOTH_HZ on ft, their gate over
    +-FLIGHT_MAX_DEV)`` -- the seed carrier of one window and the curves that
    :func:`flight_scales` pools and :func:`seed_scales` reads."""
    from tracking.fitness_vk import to_audio_grid
    from tracking.telemetry_refit import presmooth

    x = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    smooth = presmooth(np.asarray(command, dtype=np.float64), ft, PRESMOOTH_HZ)
    gate = comb_gate(
        x,
        sr,
        to_audio_grid(smooth, ft, x.shape[1], sr),
        blades=blades,
        band_hz=band_hz,
        max_dev=FLIGHT_MAX_DEV,
    )
    return smooth, gate


def refine_window(
    audio: np.ndarray,
    sr: int,
    command: np.ndarray,
    ft: np.ndarray,
    flight: np.ndarray,
    *,
    band_hz: float,
    blades: int = BLADES,
) -> Refinement:
    """Refine one steady window's speed tracks from the audio.

    ``command``: ``(R, N)`` rev/s on ``ft`` (s from the window start, the
    :func:`tracking.decompose.frame_grid` of ``HOP_S``); ``flight``: the
    rotors' flight scales (:func:`flight_scales`). Steps:

    1. low-pass the commands at ``PRESMOOTH_HZ`` and pick the seed scales
       near the flight scales (:func:`seed_gate`, :func:`seed_scales`), so
       every visible rotor starts inside the refiner's 0.5 rev/s capture
       radius and no two rotors expected apart share a comb;
    2. :func:`tracking.fitness_vk.optimize_trajectory` from the seeded
       commands, exactly as ``scripts/refine_dregon_rps.refine_worker`` drives
       it (``K_LADDER`` capped at ``k_cap``, ``knot_s`` 0.25,
       ``smooth_lambda="auto"``, ``f_max = band_hz``, every channel), with its
       two guards: the F_VK objective must improve and no rotor may move more
       than ``MAX_MOVE_REV_S`` from its seed;
    3. the level polish: the refiner fits line energy, which the low orders
       dominate, and can leave its tracks a few 0.1 % off the high blade-pass
       lines, so each accepted visible track is multiplied by its own gate's
       interior maximum within +-``POLISH_MAX_DEV`` (none: no polish);
    4. per rotor the polished track is kept when its comb score is at least
       the seed's, else the seed (``Refinement.method``).
    """
    from tracking.fitness_vk import (
        FVKConfig,
        FVKStage,
        fvk_score,
        optimize_trajectory,
        to_audio_grid,
    )

    x = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    n_t = x.shape[1]
    cmd = np.asarray(command, dtype=np.float64)
    smooth, gate = seed_gate(x, sr, cmd, ft, band_hz=band_hz, blades=blades)
    seed, vis = seed_scales(gate, flight)
    init = smooth * seed[:, None]

    cfg = FVKConfig(sr=int(sr), k_max=K_LADDER[-1], max_channels=x.shape[0], f_max=float(band_hz))
    before = fvk_score(x, float(sr), init, ft, cfg, reference=init)
    tic = time.perf_counter()
    r_trk, diag = optimize_trajectory(
        x,
        float(sr),
        init,
        ft,
        cfg,
        schedule=tuple(FVKStage(k) for k in K_LADDER),
        knot_s=KNOT_S,
        smooth_lambda="auto",
    )
    wall = time.perf_counter() - tic
    after = fvk_score(x, float(sr), r_trk, ft, cfg, reference=init)
    improved = bool(after["objective"] < before["objective"])
    move = np.abs(r_trk - init).max(axis=1)
    accepted = improved & (move <= MAX_MOVE_REV_S)

    polish_gate = comb_gate(
        x,
        sr,
        to_audio_grid(r_trk, ft, n_t, sr),
        blades=blades,
        band_hz=band_hz,
        max_dev=POLISH_MAX_DEV,
    )
    polish = np.ones(cmd.shape[0])
    last = len(polish_gate.scales) - 1
    for r in range(cmd.shape[0]):
        i = int(np.nanargmax(polish_gate.curves[r])) if vis[r] and accepted[r] else 0
        if 0 < i < last:  # a maximum on the range edge is not the track's comb
            polish[r] = polish_gate.scales[i]

    def score(track: np.ndarray) -> np.ndarray:
        """C(1) of a candidate, every candidate on the same (polish-range) harmonic set."""
        g = comb_gate(
            x,
            sr,
            to_audio_grid(track, ft, n_t, sr),
            blades=blades,
            band_hz=band_hz,
            max_dev=POLISH_MAX_DEV,
        )
        return g.c_one()

    c_trk = score(polish[:, None] * r_trk)
    c_seed = score(init)
    final = np.empty_like(cmd)
    method: list[str] = []
    common = float(np.median(seed[vis])) if vis.any() else 1.0
    c_final = np.full(cmd.shape[0], -np.inf)
    for r in range(cmd.shape[0]):
        if not vis[r]:
            final[r], m = common * smooth[r], "median-scale"
        elif accepted[r] and c_trk[r] >= c_seed[r]:
            final[r], m, c_final[r] = polish[r] * r_trk[r], "fvk+scale", c_trk[r]
        else:
            final[r], m, c_final[r] = init[r], "scale", c_seed[r]
        method.append(m)
    # Close pairs: a merge the smoothed commands do not support is a tracker
    # artefact (the weaker comb takes its constant seed scale); a pair the
    # commands themselves bring together is a crossing, kept and flagged.
    pair_flags = []
    for a, b in D3_PAIRS:
        if max(a, b) >= cmd.shape[0]:
            continue
        cmd_sep = float(np.abs(smooth[a] - smooth[b]).min())
        flag = "ok"
        if cmd_sep <= CROSS_CMD_REV_S:
            flag = "crossing"
        elif vis[a] and vis[b] and float(np.abs(final[a] - final[b]).min()) < MERGE_REV_S:
            weak = a if c_final[a] < c_final[b] else b
            final[weak], method[weak] = init[weak], "scale(merge)"
            flag = f"merge->rotor {weak} scale"
        pair_flags.append(
            {"pair": [int(a), int(b)], "cmd_min_sep": round(cmd_sep, 3), "flag": flag}
        )
    return Refinement(
        np.asarray(ft, dtype=np.float64),
        final,
        cmd,
        r_trk,
        seed,
        polish,
        vis,
        tuple(method),
        {
            "wall_s": round(wall, 2),
            "k_cap": int(diag["k_cap"]),
            "smooth_lambda": float(diag["smooth_lambda"]),
            "objective_before": round(float(before["objective"]), 6),
            "objective_after": round(float(after["objective"]), 6),
            "r2_before": round(float(before["r2"]), 5),
            "r2_after": round(float(after["r2"]), 5),
            "improved": improved,
            "move_max": [round(float(v), 4) for v in move],
            "accepted": [bool(v) for v in accepted],
            "c_seed": _round(c_seed, 4),
            "c_fvk_polished": _round(c_trk, 4),
            "median_scale": round(common, 5),
            "pair_flags": pair_flags,
            "stages": [
                {k: s[k] for k in ("k_max", "n_evals", "loss_start", "loss_end", "wall_s")}
                for s in diag["stages"]
            ],
        },
    )


# ── the committed asset ─────────────────────────────────────────────────────


def save_hover_labels(rows: Sequence[dict[str, Any]], path: Path = LABELS_ASSET) -> Path:
    """``rows``: per window ``name``, ``split``, ``t0``, ``dur``, ``rps`` and
    ``command`` ``(4, n)`` on the uniform grid ``t0 + i / rate_hz``, ``method``
    (one string per rotor). Plain arrays only (loads without pickle)."""
    arrays: dict[str, np.ndarray] = {
        "name": np.array([r["name"] for r in rows]),
        "split": np.array([r["split"] for r in rows]),
        "t0": np.array([r["t0"] for r in rows], dtype=np.float64),
        "dur": np.array([r["dur"] for r in rows], dtype=np.float64),
        "rate_hz": np.array([r["rate_hz"] for r in rows], dtype=np.float64),
        "method": np.array([list(r["method"]) for r in rows]),
    }
    for i, r in enumerate(rows):
        arrays[f"rps_{i}"] = np.asarray(r["rps"], dtype=np.float64)
        arrays[f"command_{i}"] = np.asarray(r["command"], dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]
    return path


def load_hover_labels(path: Path = LABELS_ASSET) -> list[dict[str, Any]]:
    """The rows :func:`save_hover_labels` wrote."""
    with np.load(path) as z:
        return [
            {
                "name": str(z["name"][i]),
                "split": str(z["split"][i]),
                "t0": float(z["t0"][i]),
                "dur": float(z["dur"][i]),
                "rate_hz": float(z["rate_hz"][i]),
                "method": tuple(str(m) for m in z["method"][i]),
                "rps": z[f"rps_{i}"],
                "command": z[f"command_{i}"],
            }
            for i in range(len(z["t0"]))
        ]
