"""The cruise cases of the likelihood-revision campaign, built exactly as
their incumbent fits were built (spec § Data, supports, model).

* ``md2``: ``scripts/noise_v4_flight.py fit --sets michaels-cruise
  --free-phase-pedestal`` -- FLY125 cruise, 8 x 8 s, ``rps_refined``, 8 mics
  divided by the measured array response (``band="transfer"`` of
  ``results/noise_v2/mic_gains/mic_gains.json``), the amplitude pedestal from
  ``results/noise_v3/wander/michaels.json``, MD2 geometry, 32 kHz work grid,
  :func:`experiments.noise_model.flight_v4.prepare`. Held out: the frozen
  scorer's two FLY124 cruise supports ``@40+8`` and ``@56+8``
  (:data:`experiments.noise_model.supports.MICHAELS_FROZEN`) on their raw
  ``rps`` (the scorer's label rule, ``supports._michaels_rps_key``).
* ``nov18`` / ``nov22``: ``scripts/november_cruise_fit.py`` -- the staged
  ``fit.npz`` / ``holdout.npz`` of ``scripts/november_cruise_inputs.py``, the
  stereo channel response and the block wander measured on the fit windows,
  zero geometry, motor family at ``k = 3 p n``. Ported here (scripts are never
  imported by ``src/``): :func:`_channel_response`, :func:`_measure_wander`,
  :func:`_amplitude_pedestal`, :func:`_november_data`.
* ``d3set``: the generator-week flight stage (``proposed_d3``, uncommitted in
  the main checkout) -- the November builder with no channel response, two
  blades, no motor family, ``pole_pairs = 0``, the wander measured and the
  likelihood band cut at 3600 Hz; audio staged from the pinned GitHub LFS
  objects of ``introlab/d3set`` (8 kHz mono, polyphase x2 to 16 kHz), labels
  the released actuator BPF / 2 (:func:`_d3_source`, :func:`_d3_windows`).
* ``d3hover`` (amendment 11; no incumbent fit): the steady D3SET hover flight
  ``Flights/Distance test flights/24 avril vol 2`` (16 kHz mono, used as is)
  built exactly as ``d3set``; speeds = the refined tracks of the committed
  ``assets/d3hover_labels.npz`` (``scripts/lr_labels.py refine``) on the audio
  grid (:func:`d3hover_speeds`, :func:`_d3hover_windows`); the audio is the
  pinned LFS object (:func:`.labels.d3_recording`). Every window's PCM and
  speed array is checked against ``inputs.json`` ``d3hover_stage``.

Inputs a clean checkout cannot rebuild are fetched from R2
(``artifacts/likelihood_revision/inputs/``, sha256-checked against
``assets/inputs.json``) into ``results/likelihood_revision/inputs/``; the MD2
channel response and wander are committed assets; MD2 audio streams from the
pinned ``michaels-frames`` through dload; D3SET audio from GitHub, checked
against the incumbent's staged PCM hashes (``d3set``) or the committed
``d3hover_stage`` hashes (``d3hover``).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import model as MD
    from experiments.noise_model.supports import Support

    from .twin import TwinSpec

__all__ = [
    "CASES",
    "CASE_SPECS",
    "CaseSpec",
    "CruiseCase",
    "Window",
    "build_case",
    "d3hover_speeds",
    "fetch_input",
    "load_windows",
    "m_eff_spectrum",
]

CASES = ("md2", "d3set", "nov18", "nov22", "d3hover")
SPLITS = ("fit", "heldout")
ASSETS = Path(__file__).with_name("assets")
#: Local mirror of ``r2://ml-data/artifacts/likelihood_revision/inputs`` (cwd-relative).
INPUTS_ROOT = Path("results/likelihood_revision/inputs")
SR = 16000
K_CAP = 130
FRAME_STRIDE = 4
CHUNK_FRAMES = 16
MD2_WORK_RATE = 32000
#: The November builder's work rates: the smallest whose Nyquist clears the top order.
WORK_RATES = (32000, 64000)
POLE_PAIRS = 7
D3_BAND_MAX_HZ = 3600.0
D3_PAD = 64
#: November wander measurement (``scripts/november_cruise_fit.py`` constants).
WANDER_BLOCK_S = 0.5
MAX_TRACK_NOISE_DB = 2.0
MAX_BLOCK_NOISE_DB = 4.0
WANDER_LAGS = (1,)
MIN_GROUP_TRACKS = 3


@dataclass(frozen=True)
class CaseSpec:
    rig: str
    recording: str
    fit_starts: tuple[float, ...]
    fit_dur: float
    heldout_recording: str
    heldout_starts: tuple[float, ...]
    heldout_dur: float
    n_mics: int
    labels: str


CASE_SPECS: dict[str, CaseSpec] = {
    "md2": CaseSpec(
        "michaels",
        "FLY125",
        (16.0, 32.0, 48.0, 64.0, 96.0, 112.0, 128.0, 144.0),
        8.0,
        "FLY124",
        (40.0, 56.0),
        8.0,
        8,
        "rps_refined (fit); held-out FLY124 on raw rps, the frozen scorer's label",
    ),
    "d3set": CaseSpec(
        "d3set_25_oct",
        "Flights/Training/25 oct",
        (26.0, 32.0, 38.0, 43.0, 58.0, 63.0, 83.0, 90.0),
        4.0,
        "Flights/Training/25 oct",
        (48.0, 72.0),
        8.0,
        1,
        "released PWM-to-BPF calibration / 2 blades (actuator.csv)",
    ),
    "nov18": CaseSpec(
        "november_m100_FLY018",
        "FLY018",
        tuple(float(s) for s in range(80, 781, 100)),
        4.0,
        "FLY018",
        (319.0, 621.0),
        8.0,
        2,
        "rps (measured DJI motor packets)",
    ),
    "nov22": CaseSpec(
        "november_m100_FLY022",
        "FLY022",
        tuple(float(s) for s in range(80, 781, 100)),
        4.0,
        "FLY022",
        (310.0, 592.0),
        8.0,
        2,
        "rps (measured DJI motor packets)",
    ),
    "d3hover": CaseSpec(
        "d3set_24_avril_vol_2",
        "Flights/Distance test flights/24 avril vol 2",
        (174.0, 200.0, 214.0, 273.0, 311.0, 331.0, 379.0, 435.0),
        4.0,
        "Flights/Distance test flights/24 avril vol 2",
        (282.0, 402.0),
        8.0,
        1,
        "refined rotor-speed tracks (assets/d3hover_labels.npz, scripts/lr_labels.py refine)",
    ),
}


@dataclass(frozen=True)
class Window:
    """One support window, exactly what the incumbent builder feeds the fit."""

    case: str
    split: str  # "fit" | "heldout"
    recording: str
    t0: float
    dur: float
    sr: int
    audio: np.ndarray  # (M, T) float64
    rps: np.ndarray  # (R, T) rev/s on the audio grid
    name: str = ""  # the support name (the pool's member key)


@dataclass
class CruiseCase:
    """One case's pool on the incumbent front end, every frame of ``split``.

    ``data``/``measured`` are what :class:`experiments.noise_model.flight_v4.FlightV4Model`
    takes; ``measured`` (prior centres, start) and every constant (channel
    response, pedestal, work rate, ``k_max``) always come from the FIT windows,
    so a held-out case evaluates a fit model on its own frames. ``m_eff`` is
    the spatial-coherence ``M_eff(f)`` of the fit windows on ``grid.freqs_hz``."""

    case: str
    split: str
    data: FV.FlightData
    measured: FV.FlightMeasured
    batch: MD.SupportBatch
    frame_window: np.ndarray  # (n_c,)
    frame_rps: np.ndarray  # (R, n_c) frame-mean rotor speed, rev/s
    gains: MD.ChannelGains | None
    m_eff: np.ndarray  # (F,)
    meta: dict[str, Any] = field(default_factory=dict)


# ── inputs ──────────────────────────────────────────────────────────────────


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def inputs_manifest() -> dict[str, Any]:
    return json.loads((ASSETS / "inputs.json").read_text())


def _atomic_fetch(
    target: Path,
    sha256: str,
    download: Callable[[Path], object],
    *,
    size: int | None = None,
    label: str | None = None,
    attempts: int = 3,
) -> Path:
    """``target`` holding the pinned ``sha256`` (and ``size``), safe under
    concurrent workers: ``download(part)`` writes ``<target>.part`` while an
    exclusive ``flock`` on ``<target>.lock`` is held; a verified part is
    ``os.replace``d onto ``target``, so readers never see a partial file. The
    target is re-checked once the lock is held (another worker may have
    finished); a mismatching download is deleted and retried up to ``attempts``
    times."""

    def ok(p: Path) -> bool:
        return p.is_file() and (size is None or p.stat().st_size == size) and _sha256(p) == sha256

    if ok(target):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with target.with_name(target.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if ok(target):
                return target
            for _ in range(attempts):
                part.unlink(missing_ok=True)
                download(part)
                if ok(part):
                    os.replace(part, target)
                    return target
            part.unlink(missing_ok=True)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    raise ValueError(
        f"{label or target}: downloaded bytes do not match the pinned sha256 {sha256} "
        f"after {attempts} attempts"
    )


def fetch_input(rel: str) -> Path:
    """``results/likelihood_revision/inputs/<rel>``, pulled from R2 when absent
    or when its sha256 differs from ``assets/inputs.json`` (:func:`_atomic_fetch`)."""
    entry = inputs_manifest()["r2_files"][rel]
    local = INPUTS_ROOT / rel

    def download(part: Path) -> None:
        from training.artifacts import mirror_store

        store, subkey = mirror_store(f"{inputs_manifest()['r2_prefix']}/{rel}")
        store.download_tree(subkey, part)

    return _atomic_fetch(local, entry["sha256"], download, label=str(local))


def asset_path(key: str) -> Path:
    """A committed asset, its sha256 checked."""
    entry = inputs_manifest()["committed"][key]
    path = ASSETS / entry["file"]
    if _sha256(path) != entry["sha256"]:
        raise ValueError(f"{path}: sha256 differs from assets/inputs.json")
    return path


# ── windows ─────────────────────────────────────────────────────────────────


def _md2_windows(split: str) -> list[Window]:
    from experiments.noise_model import supports as SU

    cs = CASE_SPECS["md2"]
    rec, starts, dur = (
        (cs.recording, cs.fit_starts, cs.fit_dur)
        if split == "fit"
        else (cs.heldout_recording, cs.heldout_starts, cs.heldout_dur)
    )
    out = []
    for s in starts:
        spec = SU.flight_michaels(rec, s, dur)
        clip = SU.flight_clip(spec)
        if int(clip.sr) != SR:
            raise ValueError(f"{spec.name}: clip at {clip.sr} Hz")
        out.append(
            Window(
                "md2",
                split,
                rec,
                float(s),
                float(dur),
                SR,
                np.asarray(clip.audio, dtype=np.float64),
                np.asarray(clip.rps, dtype=np.float64),
                spec.name,
            )
        )
    return out


def _nov_windows(case: str, split: str) -> list[Window]:
    cs = CASE_SPECS[case]
    part, tag = ("fit", "fit") if split == "fit" else ("holdout", "holdout")
    path = fetch_input(f"november/{cs.recording}/{part}.npz")
    with np.load(path) as z:
        audio = np.asarray(z["audio"], dtype=np.float32)
        rps = np.asarray(z["rps"], dtype=np.float64)
        sr = int(np.asarray(z["sr"]))
        start = np.asarray(z["start_s"], dtype=np.float64).reshape(-1)
    if sr != SR or audio.ndim != 3 or rps.shape != (audio.shape[0], 4, audio.shape[2]):
        raise ValueError(f"{path}: unexpected staged input {audio.shape} {rps.shape} @ {sr}")
    want = cs.fit_starts if split == "fit" else cs.heldout_starts
    if not np.allclose(start, want):
        raise ValueError(f"{path}: starts {start.tolist()} != spec {list(want)}")
    dur = audio.shape[2] / float(SR)
    return [
        Window(
            case,
            split,
            cs.recording,
            float(s),
            dur,
            SR,
            audio[i].astype(np.float64),
            rps[i],
            f"{cs.recording}_{tag}{i + 1}@{s:.3f}+{dur:g}",
        )
        for i, s in enumerate(start)
    ]


@lru_cache(maxsize=1)
def _d3_source() -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(audio (1, N) float32, sr, label t (s), tracks (4, n) rev/s, flying_t, flying)``
    from the pinned LFS objects (flight_stage ``d3_data``)."""
    from urllib.parse import quote
    from urllib.request import urlopen

    import soundfile as sf

    from data_processing.sources import d3set as D3

    key = CASE_SPECS["d3set"].recording
    pinned = {p: (n, h) for p, n, h in D3.pinned_files()}
    src = INPUTS_ROOT / "d3set" / "source"
    for name in ("drone.wav", "actuator.csv", "isflying.csv", "StartTimestamp.csv"):
        size, expected = pinned[f"{key}/{name}"]

        def download(part: Path, name: str = name, size: int = size) -> None:
            with urlopen(D3.MEDIA_URL + quote(f"{key}/{name}"), timeout=90) as resp:
                part.write_bytes(resp.read(size + 1))

        _atomic_fetch(
            src / name, expected, download, size=size, label=f"pinned D3SET file {key}/{name}"
        )
    audio, sr = sf.read(src / "drone.wav", dtype="float32", always_2d=True)
    if sr != 8000 or audio.shape != (1_096_000, 1):
        raise ValueError(f"D3SET drone.wav: {audio.shape} @ {sr}")
    table = np.loadtxt(src / "actuator.csv", delimiter=";", skiprows=1)
    flying = np.loadtxt(src / "isflying.csv", delimiter=";", skiprows=1)
    t0 = int((src / "StartTimestamp.csv").read_text().splitlines()[1])
    flying_t = (flying[:, 1] - t0) / 1000
    t = table[:, -1] / 1000
    return audio.T, int(sr), t, table[:, :4].T / 2, flying_t, flying[:, 0]


def _d3_windows(split: str) -> list[Window]:
    from scipy.signal import resample_poly

    cs = CASE_SPECS["d3set"]
    audio, sr, t, tracks, flying_t, flying = _d3_source()
    starts, length = (
        (cs.fit_starts, cs.fit_dur) if split == "fit" else (cs.heldout_starts, cs.heldout_dur)
    )
    staged = {
        (r["split"], float(r["start_s"])): r for r in inputs_manifest()["d3set_stage"]["windows"]
    }
    tag = "fit" if split == "fit" else "holdout"
    out = []
    for i, start in enumerate(starts, 1):
        a, b = int(start * sr), int((start + length) * sr)
        pcm = resample_poly(audio[:, a - D3_PAD : b + D3_PAD], 2, 1, axis=1)[
            :, 2 * D3_PAD : -2 * D3_PAD
        ]
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        grid = start + np.arange(int(length * SR)) / SR
        if flying[np.searchsorted(flying_t, grid, side="right") - 1].min() != 1:
            raise ValueError(f"D3SET interval is not entirely airborne: {start}+{length}s")
        lo, hi = np.searchsorted(t, [start, start + length])
        if not (0 < lo < hi < len(t)) or np.diff(t[lo - 1 : hi + 1]).max() > 0.05:
            raise ValueError(f"D3SET interval lacks a continuous label clock: {start}+{length}s")
        rates = np.ascontiguousarray(np.stack([np.interp(grid, t, tr) for tr in tracks]))
        row = staged[("fit" if split == "fit" else "test", float(start))]
        for fld, arr in (("pcm_sha256", pcm), ("rates_sha256", rates)):
            if hashlib.sha256(arr).hexdigest() != row[fld]:
                raise ValueError(f"D3SET {split}@{start}: {fld} differs from the incumbent stage")
        out.append(
            Window(
                "d3set",
                split,
                cs.recording,
                float(start),
                float(length),
                SR,
                pcm.astype(np.float64),
                rates,
                f"{cs.rig}_{tag}{i}@{start:.3f}+{length:g}",
            )
        )
    return out


def _d3hover_pin(split: str, start: float, fld: str, arr: np.ndarray) -> None:
    """``arr`` (C-contiguous) against the ``fld`` sha256 pinned for window
    ``split@start`` in ``inputs.json`` ``d3hover_stage``."""
    pins = {
        (r["split"], float(r["start_s"])): r for r in inputs_manifest()["d3hover_stage"]["windows"]
    }
    if hashlib.sha256(arr).hexdigest() != pins[(split, float(start))][fld]:
        raise ValueError(f"d3hover {split}@{start}: {fld} differs from inputs.json d3hover_stage")


def d3hover_speeds(split: str) -> list[tuple[str, float, float, np.ndarray]]:
    """``(name, t0, dur, rps (4, T) rev/s)`` of the ``d3hover`` windows of ``split``:
    the refined tracks of ``assets/d3hover_labels.npz`` (sha256-checked) put on
    the 16 kHz audio grid exactly as ``scripts/lr_labels.py refine`` gated them
    (``tracking.fitness_vk.to_audio_grid`` from the ``labels.HOP_S`` frame grid),
    each checked against its pinned ``rates_sha256``. Reads no audio."""
    from tracking.decompose import frame_grid
    from tracking.fitness_vk import to_audio_grid

    from . import labels as L

    cs = CASE_SPECS["d3hover"]
    starts, length = (
        (cs.fit_starts, cs.fit_dur) if split == "fit" else (cs.heldout_starts, cs.heldout_dur)
    )
    rows = {(r["split"], r["t0"]): r for r in L.load_hover_labels(asset_path("d3hover_labels"))}
    n_t = int(round(length * SR))
    out = []
    for start in starts:
        row = rows[(split, float(start))]
        ft = frame_grid(n_t, SR, L.HOP_S)
        if (
            row["dur"] != length
            or row["rate_hz"] != 1.0 / L.HOP_S
            or ft.size != row["rps"].shape[1]
        ):
            raise ValueError(f"d3hover {split}@{start}: label row does not match the window grid")
        rates = np.ascontiguousarray(to_audio_grid(row["rps"], ft, n_t, SR))
        _d3hover_pin(split, start, "rates_sha256", rates)
        out.append((row["name"], float(start), float(length), rates))
    return out


def _d3hover_windows(split: str) -> list[Window]:
    """The hover flight's windows (:func:`.labels.d3hover_windows`: pinned LFS
    audio, airborne and label-clock checks) with the refined speeds
    (:func:`d3hover_speeds`) in place of the commands; PCM hash-checked."""
    from . import labels as L

    out = []
    for w, (name, t0, dur, rates) in zip(
        L.d3hover_windows(split), d3hover_speeds(split), strict=True
    ):
        if (w.name, w.t0, w.dur, w.sr) != (name, t0, dur, SR):
            raise ValueError(f"d3hover window {w.name} does not match its label row {name}")
        _d3hover_pin(split, t0, "pcm_sha256", np.ascontiguousarray(w.audio, dtype=np.float32))
        out.append(replace(w, rps=rates))
    return out


def load_windows(case: str, split: str, *, twin: TwinSpec | None = None) -> list[Window]:
    """The case's support windows of ``split``; with ``twin`` the same windows
    with audio rendered from the incumbent payload (:mod:`.twin`)."""
    if case not in CASES or split not in SPLITS:
        raise ValueError(f"unknown case/split {case!r}/{split!r}")
    if case == "md2":
        wins = _md2_windows(split)
    elif case == "d3set":
        wins = _d3_windows(split)
    elif case == "d3hover":
        wins = _d3hover_windows(split)
    else:
        wins = _nov_windows(case, split)
    if twin is not None:
        from .twin import render_windows

        wins = render_windows(case, wins, twin)
    return wins


# ── the builders ────────────────────────────────────────────────────────────


def _supports(wins: list[Window]) -> list[Support]:
    """The windows on the v4 flight front end (``supports._support_from_clip``)."""
    from experiments.noise_model import spectrum as SP
    from experiments.noise_model import supports as SU
    from experiments.stochastic_fit.data import Clip

    out = []
    for w in wins:
        clip = Clip(w.name, w.recording, w.audio, w.rps, int(w.sr))
        out.append(
            SU._support_from_clip(
                clip,
                kind="flight",
                name=w.name,
                n_fft=SP.FLIGHT_N_FFT,
                hop=SP.FLIGHT_HOP,
                segment=(float(w.t0), float(w.t0 + w.dur)),
                meta=dict(recording_id=w.recording, set=w.split),
            )
        )
    return out


def _members(sups: list[Support]) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    return [
        (s.name, np.asarray(s.power), np.asarray(s.carrier_rev_s_audio), np.asarray(s.frame_starts))
        for s in sups
    ]


def _channel_response(sups: list[Support], rig: str) -> MD.ChannelGains:
    """``november_cruise_fit.channel_response``: each channel's third-octave
    band level minus the channel mean, averaged over the fit windows."""
    from experiments.noise_model import model as MD
    from experiments.noise_model import wander as W

    f = np.asarray(sups[0].freqs_hz)
    edges = W.third_octave_edges()
    centres, bins = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        idx = np.nonzero((f >= lo) & (f < hi))[0]
        if idx.size:
            centres.append(math.sqrt(lo * hi))
            bins.append(idx)
    lev = np.stack(
        [
            np.stack(
                [10.0 * np.log10(np.asarray(s.power)[:, :, b].mean(axis=(1, 2))) for b in bins],
                axis=1,
            )
            for s in sups
        ]
    )  # (W, M, B)
    dev = lev - lev.mean(axis=1, keepdims=True)
    transfer = dev.mean(axis=0)
    rec = rig.removeprefix("november_m100_")
    return MD.ChannelGains(
        gains_db=transfer.mean(axis=1),
        source=f"{rec} fit windows ({len(sups)})",
        rig=rig,
        rule=(
            f"per-channel transfer: each channel's deviation from the two-channel mean on the "
            f"{len(centres)} third-octave bands {centres[0]:.0f}-{centres[-1]:.0f} Hz (mean "
            "periodogram per window, dB), mean over the fit windows, interpolated in log f and "
            "held flat beyond the outer bands; window sd per band in the report"
        ),
        band_hz=np.asarray(centres),
        transfer_db=transfer,
    )


def _median_block_sd(lb: Any) -> np.ndarray:
    ok = lb.measured() & np.isfinite(lb.s2_emp_micmean)
    out = np.full(ok.shape[:2], np.inf)
    for r, k in zip(*np.nonzero(ok.any(axis=-1)), strict=True):
        out[r, k] = float(np.sqrt(np.median(lb.s2_emp_micmean[r, k][ok[r, k]])))
    return out


def _measure_wander(sups: list[Support]) -> dict[str, Any]:
    """``november_cruise_fit.measure_wander``, verbatim: per order group
    ``sigma_v`` / ``tau_v`` of the 0.5 s block wander on the fit windows."""
    from experiments.noise_model import spectrum as SP
    from experiments.noise_model import v4_priors as V4
    from experiments.noise_model import wander as W

    edges = list(W.ORDER_GROUP_EDGES)
    n_g = len(edges)
    moms = [W.LagMoments() for _ in range(n_g)]
    pooled = W.LagMoments()
    counts = np.zeros(n_g, dtype=np.int64)
    windows = []
    alpha = V4.ALPHA_AERO[0]
    for s in sups:
        blocks = W.frame_blocks(s.frame_centres_s, WANDER_BLOCK_S)
        lb = W.measure_lines(s.power, s.freqs_hz, s.carrier_rev_s, blocks, block_s=WANDER_BLOCK_S)
        sel = lb.resolvable() & lb.dominant() & (_median_block_sd(lb) <= MAX_TRACK_NOISE_DB)
        y, s2 = lb.micmean_db(), lb.s2_emp_micmean
        adj = 10.0 * alpha * np.log10(np.maximum(lb.carrier_rev_s, 1e-9) / SP.AMP_RPS_REF)
        used = 0
        for r, k in zip(*np.nonzero(sel), strict=True):
            yy = np.where(s2[r, k] <= MAX_BLOCK_NOISE_DB**2, y[r, k], np.nan) - adj[r]
            g = int(W.order_group(lb.orders[k]))
            if moms[g].add(yy, None, s2[r, k], n_blocks=lb.n_blocks):
                counts[g] += 1
                used += 1
                pooled.add(yy, None, s2[r, k], n_blocks=lb.n_blocks)
        windows.append(
            dict(name=s.name, blocks=lb.n_blocks, candidate_tracks=int(sel.sum()), tracks=used)
        )

    def fit(mom: Any) -> Any:
        return W.fit_ou(mom, WANDER_BLOCK_S, lags=WANDER_LAGS)

    def tau_ok(f: Any) -> bool:
        return bool(np.isfinite(f.tau_s) and not f.clipped and not f.edge)

    base = dict(
        schema="november-wander/1",
        block_s=WANDER_BLOCK_S,
        rule="november_cruise_fit.measure_wander (ported verbatim)",
        windows=windows,
        n_tracks_by_group=counts.tolist(),
    )
    if pooled.n_pairs == 0:
        return base | dict(source="prior")
    pf = fit(pooled)
    p_sig = 0.0 if pf.clipped else pf.sigma_db
    p_tau = pf.tau_s if tau_ok(pf) else None
    sig, tau, sig_src, tau_src, fits = [], [], [], [], []
    for g in range(n_g):
        gf = fit(moms[g]) if counts[g] >= MIN_GROUP_TRACKS else None
        fits.append(None if gf is None else gf.as_dict())
        if gf is not None:
            sig.append(0.0 if gf.clipped else gf.sigma_db)
            sig_src.append("group_clipped" if gf.clipped else "group")
        else:
            sig.append(p_sig)
            sig_src.append("pooled")
        if gf is not None and tau_ok(gf):
            tau.append(gf.tau_s)
            tau_src.append("group")
        elif p_tau is not None:
            tau.append(p_tau)
            tau_src.append("pooled")
        else:
            rate_ln = float(V4.gamma_amp_log_median(np.asarray(edges[g])))
            tau.append(1.0 / (2.0 * math.pi * math.exp(rate_ln)))
            tau_src.append("prior")
    k_edges = edges + [10**6]
    return base | dict(
        source="measured",
        sigma_v_db=p_sig,
        tau_v_s=p_tau,
        pooled_fit=pf.as_dict(),
        group_fits=fits,
        sigma_v_db_by_order=dict(k_edges=k_edges, sigma_db=sig, source=sig_src),
        tau_v_s_by_order=dict(k_edges=k_edges, tau_s=tau, tau_source=tau_src),
    )


def _amplitude_pedestal(k_max: int, wander: dict[str, Any]) -> dict[str, np.ndarray]:
    """``november_cruise_fit.amplitude_pedestal``."""
    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import v4_priors as V4

    if wander["source"] == "measured":
        return FV.flight_pedestal(k_max, wander=wander)
    k = np.arange(1, k_max + 1)
    ped = FV.flight_pedestal(k_max, wander=dict(sigma_v_db=0.0, tau_v_s=1.0))
    s2 = np.exp(V4.amp_log_median(k))
    ped.update(
        sigma2_amp=np.minimum(s2, V4.amp_cap(k)),
        sigma2_amp_uncapped=s2,
        gamma_amp_hz=np.exp(V4.gamma_amp_log_median(k)),
    )
    return ped


def _pool(
    name: str,
    sups: list[Support],
    gains: MD.ChannelGains | None,
    device: Any,
    work_rates: tuple[int, ...],
    k_cap: int,
) -> tuple[MD.SupportBatch, int]:
    """The pool at the first work rate of ``work_rates`` whose Nyquist clears the
    top order (``flight_v4.joint_k_max``); ``k_cap`` caps the order count."""
    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import model as MD
    from experiments.noise_model import spectrum as SP

    for sr_work in work_rates:
        batch = MD.flight_batch(
            name=name,
            members=_members(sups),
            sr=SR,
            n_fft=SP.FLIGHT_N_FFT,
            hop=SP.FLIGHT_HOP,
            k_cap=int(k_cap),
            frame_stride=FRAME_STRIDE,
            channel_gains=gains,
            device=device,
            chunk_frames=CHUNK_FRAMES,
            sr_work=int(sr_work),
        )
        try:
            return batch, FV.joint_k_max(batch, k_cap=int(k_cap))
        except ValueError:
            if sr_work == work_rates[-1]:
                raise
    raise AssertionError("unreachable")


def _cut_band(batch: MD.SupportBatch, f_max: float, device: Any) -> MD.SupportBatch:
    from experiments.noise_model import model as MD

    f = batch.grid.freqs_hz
    band, lo, hi = MD._band_masks(f, batch.grid.band & (f <= f_max), device)
    return replace(batch, band=band, band_lo=lo, band_hi=hi)


@dataclass
class _FitConstants:
    data: Any  # FV.FlightData of the fit pool
    gains: Any
    wander: dict[str, Any]
    band_max_hz: float | None


def _constants(case: str, sups: list[Support], device: Any) -> _FitConstants:
    """The incumbent builder of ``case`` on its fit supports."""
    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import model as MD

    cs = CASE_SPECS[case]
    if case == "md2":
        gains = MD.ChannelGains.from_dict(
            json.loads(asset_path("michaels_channel_gains").read_text())
        )
        batch, _k = _pool("md2_fly125_cruise", sups, gains, device, (MD2_WORK_RATE,), K_CAP)
        wpath = asset_path("michaels_wander")
        data = FV.prepare(batch, k_cap=K_CAP, mics=None, wander_path=str(wpath))
        return _FitConstants(data, gains, json.loads(wpath.read_text()), None)
    if case in ("d3set", "d3hover"):
        band_sups = [
            replace(s, power=s.power[..., s.freqs_hz <= D3_BAND_MAX_HZ],
                    freqs_hz=s.freqs_hz[s.freqs_hz <= D3_BAND_MAX_HZ])
            for s in sups
        ]  # fmt: skip
        wander = _measure_wander(band_sups)
        gains = None
        blades, motor, pole_pairs, band_max = 2, np.zeros(0, dtype=np.int64), 0, D3_BAND_MAX_HZ
        wander_note = f"measured on {'D3SET' if case == 'd3set' else case} fit windows only"
    else:
        gains = _channel_response(sups, cs.rig)
        wander = _measure_wander(sups)
        blades, motor, pole_pairs, band_max = 2, None, POLE_PAIRS, None
        wander_note = f"measured on the {cs.recording} fit windows (fit.json november.wander)"
    batch, k = _pool(f"{cs.rig}_cruise", sups, gains, device, WORK_RATES, K_CAP)
    if motor is None:
        step = 3 * POLE_PAIRS
        motor = np.arange(step, k + 1, step, dtype=np.int64)
    batch = replace(batch, k_max=k)
    if band_max is not None:
        batch = _cut_band(batch, band_max, device)
    data = FV.FlightData(
        batch=batch,
        k_max=k,
        motor_orders=motor,
        geometry_db=np.zeros((batch.n_rotors, batch.n_mics)),
        pedestal=_amplitude_pedestal(k, wander),
        wander_path=wander_note,
        mics=list(range(batch.n_mics)),
        blades=blades,
        pole_pairs=pole_pairs,
    )
    return _FitConstants(data, gains, wander, band_max)


def m_eff_spectrum(wins: list[Window], n_fft: int, hop: int) -> np.ndarray:
    """``(n_fft // 2 + 1,)`` ``M_eff(f) = M^2 / sum_{m,m'} |C_mm'(f)|^2`` from the
    coherence of every (stride-1) Hann frame of ``wins`` pooled; 1 for mono."""
    m = int(wins[0].audio.shape[0])
    if m == 1:
        return np.ones(n_fft // 2 + 1)
    win = np.hanning(n_fft + 1)[:n_fft]
    cross = np.zeros((n_fft // 2 + 1, m, m), dtype=np.complex128)
    for w in wins:
        n = 1 + (w.audio.shape[1] - n_fft) // hop
        frames = np.stack([w.audio[:, s * hop : s * hop + n_fft] for s in range(n)], axis=1)
        x = np.fft.rfft(frames * win, axis=-1)  # (M, N, F)
        cross += np.einsum("anf,bnf->fab", x, x.conj())
    d = np.sqrt(np.real(np.einsum("faa->fa", cross)))
    coh = cross / np.maximum(d[:, :, None] * d[:, None, :], 1e-300)
    return float(m) ** 2 / np.sum(np.abs(coh) ** 2, axis=(1, 2))


def build_case(
    case: str, split: str, *, device: Any = "cpu", twin: TwinSpec | None = None
) -> CruiseCase:
    """The case's pool (all frames of ``split``) with the incumbent's constants,
    its measurement (prior centres, start) and the frame bookkeeping."""
    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import model as MD
    from experiments.noise_model import spectrum as SP

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    fit_w = load_windows(case, "fit", twin=twin)
    fit_s = _supports(fit_w)
    const = _constants(case, fit_s, device)
    data = const.data
    measured = FV.measure(data)
    sups = fit_s
    nyquist_ok = True
    if split == "heldout":
        sups = _supports(load_windows(case, "heldout", twin=twin))
        grid = data.batch.grid
        hb = MD.flight_batch(
            name=f"{CASE_SPECS[case].rig}_heldout",
            members=_members(sups),
            sr=SR,
            n_fft=SP.FLIGHT_N_FFT,
            hop=SP.FLIGHT_HOP,
            k_cap=int(data.k_max),
            frame_stride=FRAME_STRIDE,
            channel_gains=const.gains,
            device=device,
            chunk_frames=CHUNK_FRAMES,
            sr_work=int(grid.sr_work),
        )
        hb = replace(hb, k_max=data.k_max)
        if const.band_max_hz is not None:
            hb = _cut_band(hb, const.band_max_hz, device)
        assert hb.rate_work is not None
        nyquist_ok = float(hb.rate_work.max()) * int(data.k_max) < 0.5 * float(grid.sr_work)
        data = replace(data, batch=hb)
    batch = data.batch
    frame_rps = np.concatenate(
        [np.asarray(s.carrier_rev_s)[:, ::FRAME_STRIDE] for s in sups], axis=1
    )
    assert batch.frame_window is not None and frame_rps.shape[1] == int(batch.power.shape[1])
    grid = batch.grid
    meta = dict(
        case=case,
        split=split,
        rig=CASE_SPECS[case].rig,
        members=list(batch.members),
        sr_work=int(grid.sr_work),
        k_max=int(data.k_max),
        motor_orders=np.asarray(data.motor_orders).tolist(),
        n_frames=int(batch.power.shape[1]),
        n_mics=int(batch.n_mics),
        n_cells=int(batch.n_cells),
        band_hz=[
            float(grid.freqs_hz[np.asarray(batch.band.cpu())].min()),
            float(grid.freqs_hz[np.asarray(batch.band.cpu())].max()),
        ],
        wander=const.wander,
        nyquist_ok=bool(nyquist_ok),
        twin=None
        if twin is None
        else dict(variant=twin.variant, seed=int(twin.seed))
        | ({"truth": twin.truth, "truth_sha256": twin.truth_sha256} if twin.truth else {}),
        labels=CASE_SPECS[case].labels,
    )
    return CruiseCase(
        case=case,
        split=split,
        data=data,
        measured=measured,
        batch=batch,
        frame_window=np.asarray(batch.frame_window),
        frame_rps=frame_rps,
        gains=const.gains,
        m_eff=m_eff_spectrum(fit_w, int(grid.n_fft), int(grid.hop)),
        meta=meta,
    )
