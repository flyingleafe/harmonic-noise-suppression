"""AM/PM summaries of one complete support window of the measured mixture.

The columns are cluster log-power lag-1 covariance, label-referenced circular
lag dispersions at lags 1 and 4, and even-order closure lag-1 dispersion.
Visibility is frozen on the training pilot. Phase is read on each original
mic, without isolation, unwrapping or averaging mic phases. Closure cancels a
common rotor-phase error for ideal envelopes, not necessarily for demodulated
mixtures; all summaries use the same front end on the full-render calibration.
One returned row vector per class is a window summary, not independent data
from its mics, orders, rotors or frame pairs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from utils.demod import carrier_phase

from . import groups
from . import matched_modulation as MM
from . import structure as ST
from .data import Window

__all__ = ["make_plan", "observe"]


@dataclass(frozen=True)
class _Carrier:
    column: int  # index into the frozen visible orders
    in_band: np.ndarray  # (frames,)
    step: np.ndarray  # (frames, samples) complex demodulator for the order increment


@dataclass(frozen=True)
class _Plan:
    audio_shape: tuple[int, int]
    frame_window: np.ndarray
    hann: np.ndarray
    hann_energy: float
    band: slice
    gain: np.ndarray  # (mics, band bins), multiplicative power correction
    kind: np.ndarray
    index: np.ndarray
    orders: np.ndarray
    rotors: tuple[tuple[_Carrier, ...], ...]


def make_plan(
    window: Window,
    *,
    band_hz: tuple[float, float],
    visible_orders: Sequence[int] | np.ndarray,
    gain: np.ndarray,
) -> _Plan:
    """Build label-only support and carrier bases on the 16 kHz campaign grid.

    ``gain`` multiplies power on the full 2048-point grid (ones if no training
    response). Phase is read on the original waveform: a positive scalar
    multiplication of a complex coefficient has no effect on its unit phasor.
    A rotor/order frame enters phase summaries only when its tracked frequency
    stays in the analysis band. Nothing here uses the window's audio values.
    """
    if window.sr != ST.SR:
        raise ValueError(f"expected {ST.SR} Hz, got {window.sr}")
    mics, samples = window.audio.shape
    rps = np.asarray(window.rps, dtype=np.float64)
    freqs = ST.freqs_hz(window.sr)
    gain = np.asarray(gain, dtype=np.float64)
    if rps.ndim != 2 or rps.shape[1] != samples or gain.shape != (mics, freqs.size):
        raise ValueError(
            f"incompatible audio, labels and gain: {(mics, samples)}, {rps.shape}, {gain.shape}"
        )
    lo, hi = band_hz
    first_bin = int(freqs.searchsorted(lo))
    last_bin = int(freqs.searchsorted(hi, side="right"))
    band = slice(first_bin, last_bin)
    orders = np.unique(np.asarray(visible_orders, dtype=np.int64))
    orders = orders[(orders >= 1) & (orders <= MM.K_AFFECTED)]

    # _pool_power takes every fourth 512-sample hop, from sample zero, and
    # admits only complete Hann frames. Direct disjoint views give those starts.
    n_frames = samples // ST.N_FFT
    tracks = rps[:, : n_frames * ST.N_FFT].reshape(rps.shape[0], n_frames, ST.N_FFT)
    frame_rps = tracks.mean(axis=-1)
    cluster_ok = np.isfinite(frame_rps).all(axis=0) & (frame_rps.mean(axis=0) > 0.0)
    shape = (n_frames, last_bin - first_bin)
    kind = np.full(shape, groups.GAP, dtype=np.int64)
    index = np.zeros(shape, dtype=np.int64)
    kind[cluster_ok], index[cluster_ok] = groups.cell_kinds(
        freqs[band], frame_rps[:, cluster_ok], float(freqs[1] - freqs[0])
    )

    rotors = []
    for track in tracks:
        carriers: list[_Carrier] = []
        steps: dict[int, np.ndarray] = {}
        low, high = track.min(axis=-1), track.max(axis=-1)
        phase = None
        last = 0
        for j, k in enumerate(orders):
            in_band = (lo <= k * low) & (k * high <= hi)
            if not in_band.any():
                continue
            if phase is None:
                # Unknown label intervals cannot enter/cross a pair. Their
                # arbitrary integrated offset is constant within later spans
                # and does not affect a lag measured entirely within a span.
                finite_track = np.where(np.isfinite(track), track, 0.0)
                phase = carrier_phase(finite_track.ravel(), window.sr).reshape(track.shape)
            delta = int(k) - last
            if delta not in steps:
                # exp(-i k phi) is the product of the preceding basis and
                # exp(-i delta phi). Reuse shared increments (typically delta=1)
                # without storing one dense complex basis per order.
                steps[delta] = np.exp((-1j * delta) * phase)
            carriers.append(_Carrier(j, in_band, steps[delta]))
            last = int(k)
        rotors.append(tuple(carriers))

    hann = ST.hann()
    return _Plan(
        audio_shape=(mics, samples),
        frame_window=np.zeros(n_frames, dtype=np.int64),
        hann=hann,
        hann_energy=float(np.sum(hann**2)),
        band=band,
        gain=gain[:, band].copy(),
        kind=kind,
        index=index,
        orders=orders,
        rotors=tuple(rotors),
    )


def _unit_phase(z: np.ndarray, in_band: np.ndarray) -> np.ndarray:
    mag = np.abs(z)
    ok = in_band & np.isfinite(mag) & (mag > 0.0)
    return np.divide(z, mag, out=np.full_like(z, np.nan), where=ok)


def _circular_lag(u: np.ndarray, lag: int) -> np.ndarray:
    """One dispersion per mic; at least eight pairs in contiguous valid spans."""
    out = np.full(u.shape[0], np.nan)
    if u.shape[-1] < lag + MM.MIN_PAIRS:
        return out
    valid = np.lib.stride_tricks.sliding_window_view(np.isfinite(u), lag + 1, axis=-1).all(axis=-1)
    pairs = valid.sum(axis=-1)
    products = np.where(valid, u[:, lag:] * u[:, :-lag].conj(), 0.0).sum(axis=-1)
    np.divide(np.abs(products), pairs, out=out, where=pairs >= MM.MIN_PAIRS)
    return np.clip(1.0 - out, 0.0, 1.0)


def _closure(child: np.ndarray, parent: np.ndarray) -> np.ndarray:
    return child * parent.conj() ** 2


def observe(plan: _Plan, audio: np.ndarray) -> np.ndarray:
    """Measure ``(3, 4)`` from one real or rendered ``(mic, sample)`` mixture.

    Each class equally averages its finite visible-order cluster covariances
    and, independently, its available mic/rotor/order dispersions. Features
    with no chain of at least eight valid pairs are NaN (e.g. no train-visible
    even order with a valid train-visible parent for closure), never zero fills.
    """
    x = np.asarray(audio, dtype=np.float64)
    if x.shape != plan.audio_shape:
        raise ValueError(f"audio shape {x.shape} differs from planned {plan.audio_shape}")
    result = np.full((len(MM.CLASSES), 4), np.nan)
    n_frames, n_orders = plan.frame_window.size, plan.orders.size
    if n_frames <= MM.MIN_PAIRS or not n_orders:
        return result
    n_mics = x.shape[0]
    frames = x[:, : n_frames * ST.N_FFT].reshape(n_mics, n_frames, ST.N_FFT) * plan.hann

    spectrum = np.fft.rfft(frames, axis=-1)[..., plan.band]
    # The campaign periodogram rounds power to float32 before gain correction.
    p = ((spectrum.real**2 + spectrum.imag**2) / plan.hann_energy).astype(np.float32)
    y, _ = MM.cluster_log_power(
        (p * plan.gain[:, None, :]).mean(axis=0), plan.kind, plan.index, plan.orders.tolist()
    )
    cluster, _, _ = MM.chain_lag1(y, plan.frame_window)

    phase = np.full((len(plan.rotors), n_orders, n_mics, 3), np.nan)
    for r, carriers in enumerate(plan.rotors):
        phasors: dict[int, np.ndarray] = {}
        basis = None
        for c, carrier in enumerate(carriers):
            if basis is None:
                basis = carrier.step
            elif c == 1:
                basis = basis * carrier.step
            else:
                basis *= carrier.step
            z = np.einsum("mft,ft->mf", frames, basis)
            j = carrier.column
            k = int(plan.orders[j])
            u = _unit_phase(z, carrier.in_band)
            phasors[k] = u
            phase[r, j, :, 0] = _circular_lag(u, 1)
            phase[r, j, :, 1] = _circular_lag(u, 4)
            if k % 2 == 0 and k // 2 in phasors:
                phase[r, j, :, 2] = _circular_lag(_closure(u, phasors[k // 2]), 1)

    for c, (lo, hi) in enumerate(MM.CLASSES):
        cols = (lo <= plan.orders) & (plan.orders <= hi)
        cv = cluster[0, cols]
        ok = np.isfinite(cv)
        if ok.any():
            result[c, 0] = cv[ok].mean()
        vals = phase[:, cols, :, :]
        count = np.isfinite(vals).sum(axis=(0, 1, 2))
        np.divide(np.nansum(vals, axis=(0, 1, 2)), count, out=result[c, 1:], where=count > 0)
    return result
