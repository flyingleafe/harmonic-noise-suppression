"""Target-calibrated source-stage adaptation of Yang (2025).

Yang: pulse events, shared piecewise frequency micromodulation, white noise,
1024-sample STFT EQ and a second-order 2400-Hz low-pass, at the official 48 kHz
source rate (10.23919/EUSIPCO63237.2025.11226465). Upstream revision:
da80f4a22c35b9361ae8db879888764264d99d0f, DroneSynthesis2DOA.

The adaptation omits far-field propagation and fits spectral parameters on
calibration recordings only. Actual per-rotor telemetry replaces synthetic
flight/wind trajectories (the upstream wrapper shares one macro trajectory);
no duplicate wind-driven speed noise is added.
The event-timing variant retains integer-period quantization; the phase-carry
variant removes that implementation artifact and is reported separately.
This is not the original authors' deployed system.

The pulse/micromodulation implementation is adapted from X. Yang's MIT source.
Copyright (c) 2025 SOUNDS-RESEARCH
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy import signal

from data_processing.noise_model.resample import antialias, decimate_audio
from experiments.generator_paper.cases import FlightClip

UPSTREAM_SHA = "da80f4a22c35b9361ae8db879888764264d99d0f"
YANG_SOURCE_SR = 48000
EQ_CENTRES = np.array(
    [
        100,
        125,
        160,
        200,
        250,
        315,
        400,
        500,
        630,
        800,
        1000,
        1250,
        1600,
        2000,
        2500,
        3150,
        4000,
        5000,
        6300,
        8000,
    ],
    dtype=np.float64,
)
_EPS = 1e-24
_PREVIEW_S = 4.0


@dataclass(frozen=True)
class YangFit:
    reference_rps: float
    offset_db: np.ndarray
    slope_db_per_rpm: np.ndarray
    phase_carry: bool
    modulation_range_hz: float
    white_ratio: float
    report: dict[str, Any]


def _psd(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(int(round(0.256 * sr)), audio.shape[-1])
    f, p = signal.welch(
        np.atleast_2d(audio),
        fs=sr,
        window="hann",
        nperseg=n,
        noverlap=3 * n // 4,
        detrend=False,  # pyright: ignore[reportArgumentType]
        scaling="density",
        axis=-1,
    )
    return f, p


def _bands(f: np.ndarray, p: np.ndarray, centres: np.ndarray = EQ_CENTRES) -> np.ndarray:
    power = []
    for centre in centres:
        keep = (f >= centre / 2 ** (1 / 6)) & (f < centre * 2 ** (1 / 6))
        if not keep.any():
            raise ValueError(f"no PSD support for the {centre:g}-Hz EQ band")
        power.append(p[..., keep].sum(axis=-1) * (f[1] - f[0]))
    return np.stack(power, axis=-1)


def _segments(clips: list[FlightClip], *, short_supports: bool = False):
    for clip in clips:
        n = int(round(_PREVIEW_S * clip.sr))
        if short_supports and int(round(0.256 * clip.sr)) <= clip.audio.shape[-1] < n:
            n = clip.audio.shape[-1]
        for start in range(0, clip.audio.shape[-1] - n + 1, n):
            yield clip, start, clip.audio[:, start : start + n], clip.rps[:, start : start + n]


def _equalize(
    audio: np.ndarray,
    rps: np.ndarray,
    sr: int,
    reference_rps: float,
    offset_db: np.ndarray,
    slope_db_per_rpm: np.ndarray,
    centres: np.ndarray = EQ_CENTRES,
) -> np.ndarray:
    f, t, spec = signal.stft(
        np.atleast_2d(audio),
        fs=sr,
        window="hann",
        nperseg=1024,
        noverlap=512,
        boundary="zeros",
        padded=True,
        axis=-1,
    )
    rpm_delta = 60.0 * (
        np.interp(t, np.arange(rps.shape[-1]) / sr, rps.mean(axis=0)) - reference_rps
    )
    offsets = np.stack([np.interp(f, centres, row) for row in offset_db])
    slopes = np.stack([np.interp(f, centres, row) for row in slope_db_per_rpm])
    gain = 10.0 ** ((offsets[..., None] + slopes[..., None] * rpm_delta) / 20.0)
    shaped = spec * gain
    _, out = signal.istft(shaped, fs=sr, nperseg=1024, noverlap=512, time_axis=-1, freq_axis=-2)
    return out[:, : audio.shape[-1]]


def _eq_centres(band_max_hz: float | None) -> np.ndarray:
    if band_max_hz is None:
        return EQ_CENTRES
    return EQ_CENTRES[band_max_hz >= EQ_CENTRES * 2 ** (1 / 6)]


def _micro_modulation(
    n: int, sr: int, peak_to_peak_hz: float, rng: np.random.Generator
) -> np.ndarray:
    out = np.zeros(n)
    if peak_to_peak_hz == 0:
        return out
    start = 0
    while start + 0.05 * sr < n:
        count = int(rng.uniform(0.02, 0.05) * sr)
        out[start : start + count] = rng.uniform(-peak_to_peak_hz / 2, peak_to_peak_hz / 2)
        start += count
    return out


def _pulse_events(
    base_frequency: np.ndarray,
    modulation: np.ndarray,
    *,
    sr: int,
    phase_carry: bool,
    initial_phase: float,
    pulse_width: int = 3,
) -> np.ndarray:
    """Published rectangular pulse events; optional fractional-period carry."""
    out = np.zeros(base_frequency.size)
    time = float(int(initial_phase * sr / float(base_frequency[0])))
    events = []
    while time < base_frequency.size:
        index = int(time)
        frequency = float(base_frequency[index] + modulation[index])
        if not 0 < frequency < sr:
            raise ValueError(f"pulse frequency {frequency} Hz is outside (0, {sr})")
        period = sr / frequency
        time += period if phase_carry else int(period)
        events.append(int(time))
    # Upstream getOneRotorSignal deliberately drops its last two pulse events.
    for event in events[:-2]:
        out[event : event + pulse_width] = 1.0
    return out


def _yang_components(
    rps: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    *,
    phase_carry: bool,
    modulation_range_hz: float,
    blades: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(round(rps.shape[-1] * YANG_SOURCE_SR / sr))
    t = np.arange(n) / YANG_SOURCE_SR
    native_rps = np.stack([np.interp(t, np.arange(row.size) / sr, row) for row in rps])
    modulation = _micro_modulation(n, YANG_SOURCE_SR, modulation_range_hz, rng)
    pulse = np.zeros(n)
    for row in native_rps:
        pulse += _pulse_events(
            float(blades) * row,
            modulation,
            sr=YANG_SOURCE_SR,
            phase_carry=phase_carry,
            initial_phase=float(rng.uniform()),
        )
    return pulse, rng.standard_normal(n), native_rps


def _yang_observe(audio: np.ndarray, sr: int) -> np.ndarray:
    lowpass = signal.butter(2, 2400.0, fs=YANG_SOURCE_SR, output="sos")
    # Without initial conditions, sosfilt returns only the filtered samples.
    filtered = cast(np.ndarray, signal.sosfilt(lowpass, audio, axis=-1))
    return decimate_audio(antialias(filtered, YANG_SOURCE_SR), YANG_SOURCE_SR, sr)


def fit_yang(
    clips: list[FlightClip],
    *,
    seed: int = 0,
    phase_carry: bool = False,
    blades: int = 2,
    short_supports: bool = False,
    band_max_hz: float | None = None,
) -> YangFit:
    if not clips:
        raise ValueError("Yang calibration requires real calibration windows")
    reference_rps = float(np.median([c.rps.mean() for c in clips]))
    centres = _eq_centres(band_max_hz)
    max_lsd_hz = min(7200.0, band_max_hz) if band_max_hz is not None else 7200.0
    candidates = []
    fitted = []
    # These are calibration candidates, all retained in the report; never test-selected.
    for modulation_range in (0.0, 2.0, 5.0, 10.0, 20.0, 40.0):
        rng = np.random.default_rng(seed)
        spectral = []
        x = []
        for clip, _, real, rps in _segments(clips, short_supports=short_supports):
            pulse, white, _ = _yang_components(
                rps,
                clip.sr,
                rng,
                phase_carry=phase_carry,
                modulation_range_hz=modulation_range,
                blades=blades,
            )
            f, pr = _psd(real, clip.sr)
            _, pp = _psd(_yang_observe(pulse, clip.sr), clip.sr)
            _, pn = _psd(_yang_observe(white, clip.sr), clip.sr)
            spectral.append((f, pr, pp, pn))
            x.append(60.0 * (float(rps.mean()) - reference_rps))
        if not spectral:
            raise ValueError("calibration windows must contain complete 4-s emission segments")
        xx = np.column_stack([np.ones(len(x)), np.asarray(x) / 1000.0])
        for white_ratio in (0.002, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
            y = np.asarray(
                [
                    10.0
                    * np.log10(
                        (_bands(f, pr, centres) + _EPS)
                        / (_bands(f, pp + white_ratio**2 * pn, centres) + _EPS)
                    )
                    for f, pr, pp, pn in spectral
                ]
            )
            coefficients, _, rank, _ = np.linalg.lstsq(xx, y.reshape(len(x), -1), rcond=None)
            intercept = coefficients[0].reshape(y.shape[1:])
            slopes = coefficients[1].reshape(y.shape[1:]) / 1000.0
            losses = []
            for delta, (f, pr, pp, pn) in zip(x, spectral, strict=True):
                gain = np.stack(
                    [
                        np.interp(f, centres, b + s * delta)
                        for b, s in zip(intercept, slopes, strict=True)
                    ]
                )
                predicted = (pp + white_ratio**2 * pn) * 10.0 ** (gain / 10.0)
                keep = (f >= 125.0) & (f <= max_lsd_hz)
                floor = max(float(pr[:, keep].mean()) * 1e-10, _EPS)
                error = 10.0 * np.log10((predicted[:, keep] + floor) / (pr[:, keep] + floor))
                losses.append(float(np.sqrt(np.mean(error**2, axis=-1)).mean()))
            score = float(np.mean(losses))
            candidates.append(
                {
                    "modulation_range_hz": modulation_range,
                    "white_ratio": white_ratio,
                    "calibration_lsd_db": score,
                    "eq_design_rank": int(rank),
                }
            )
            fitted.append((score, intercept, slopes, modulation_range, white_ratio))
    _, intercept, slopes, modulation_range, white_ratio = min(fitted, key=lambda row: row[0])
    report = {
        "method": "Yang 2025 source-stage adaptation",
        "doi": "10.23919/EUSIPCO63237.2025.11226465",
        "upstream": "https://github.com/SOUNDS-RESEARCH/DroneSynthesis2DOA",
        "upstream_sha": UPSTREAM_SHA,
        "license": "MIT",
        "source_sr": YANG_SOURCE_SR,
        "pulse_shape": "rectangular",
        "pulse_width_source_samples": 3,
        "phase_carry": phase_carry,
        "modulation_range_hz": modulation_range,
        "white_ratio": white_ratio,
        "blades": blades,
        "relative_wind_speed_jitter": 0.0,
        "input_control": "one pulse exciter per supplied shaft-rate row; replaces the shared synthetic flight trajectory",
        "lowpass_hz": 2400.0,
        "lowpass_order": 2,
        "reference_rps": reference_rps,
        "offset_db": intercept.tolist(),
        "slope_db_per_rpm": slopes.tolist(),
        "eq_centres_hz": centres.tolist(),
        "calibration_candidates": candidates,
        "calibration_segments": len(spectral),
        "selection": "minimum calibration Welch-LSD, training observations only",
        "lsd_band_hz": [125.0, max_lsd_hz],
        "short_complete_supports_enabled": short_supports,
        "calibration_clip_keys": [c.key for c in clips],
        "seed": seed,
    }
    return YangFit(
        reference_rps, intercept, slopes, phase_carry, modulation_range, white_ratio, report
    )


def render_yang(fit: YangFit, rps: np.ndarray, *, sr: int, rng: np.random.Generator) -> np.ndarray:
    pulse, white, native_rps = _yang_components(
        rps,
        sr,
        rng,
        phase_carry=fit.phase_carry,
        blades=int(fit.report["blades"]),
        modulation_range_hz=fit.modulation_range_hz,
    )
    raw = pulse + fit.white_ratio * white
    shaped = _equalize(
        raw,
        native_rps,
        YANG_SOURCE_SR,
        fit.reference_rps,
        fit.offset_db,
        fit.slope_db_per_rpm,
        np.asarray(fit.report.get("eq_centres_hz", EQ_CENTRES)),
    )
    return _yang_observe(shaped, sr)[:, : rps.shape[-1]].astype(np.float32)
