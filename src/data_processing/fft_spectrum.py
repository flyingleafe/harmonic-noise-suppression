"""Bounded PCM spectrum numerics for the dataset browser.

The periodic Hann / coherent-amplitude convention follows plots.spectrum_viewer.
Here the FFT stays single precision, DC and Nyquist are not doubled, and zoom
uses implicit bin frequencies so it never creates full-size frequency arrays.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from fractions import Fraction
from typing import Any, cast

import numpy as np
from scipy import fft, signal

BLOCK = 131_072
FFT_WORKSPACE = 896 << 20


def workspace_bytes(n: int) -> int:
    """Conservative peak workspace for scipy's single-worker float32 pocketfft.

    Budget the signal, result, real-transform copy, twiddles and scratch.
    An awkward length can use Bluestein (complex chirps and convolution
    arrays at a fast length >= 2*n-1); never pad the actual transform itself.
    """
    if fft.next_fast_len(n, real=True) == n:
        return 24 * n
    # Pocketfft uses its real mixed-radix plan when no prime factor
    # exceeds sqrt(n), including lengths with factors other than 2, 3, 5.
    remaining, factor = n, 2
    while factor * factor <= remaining:
        while remaining % factor == 0:
            remaining //= factor
        factor += 1 if factor == 2 else 2
    if remaining * remaining <= n:
        return 24 * n
    return 24 * n + 32 * cast(int, fft.next_fast_len(2 * n - 1))


def sample_span(
    total: int, sr: Fraction, t0: Fraction, center: Fraction | None, window: Fraction | None
) -> tuple[int, int]:
    """Indices of samples in a half-open absolute clock window, clamped to the source."""
    if center is None or window is None:
        return 0, total
    a = math.ceil((center - window / 2 - t0) * sr)
    b = math.ceil((center + window / 2 - t0) * sr)
    return max(0, min(total, a)), max(0, min(total, b))


def resample_bounds(a: int, b: int, total: int, ratio: Fraction) -> tuple[int, int]:
    """Native interval including the full default resample_poly FIR support.

    The native origin must be a multiple of the denominator to keep each
    chunk on the *same* output grid as resampling the whole recording.
    """
    if ratio == 1:
        return a, b
    up, down = ratio.numerator, ratio.denominator
    reach = (10 * max(up, down) + up - 1) // up + 1
    lo = ((a * down // up - reach) // down) * down
    hi = ((b - 1) * down + up - 1) // up + reach + 1
    return max(0, lo), min(total, hi)


def resampled_blocks(
    chunks: Iterator[np.ndarray], a: int, b: int, total: int, ratio: Fraction
) -> Iterator[np.ndarray]:
    """Yield exactly the requested output samples from sequential native blocks.

    Input chunks cover resample_bounds(a,b,...) in order. Native overlap is
    retained across blocks; numpy views alone keep previously consumed blocks
    alive only until the next window is formed.
    """
    if ratio == 1:
        yield from chunks
        return
    up, down = ratio.numerator, ratio.denominator
    max_rate = max(up, down)
    # Same Kaiser FIR as scipy.signal.resample_poly's default, built once for
    # the transform rather than re-designed at every I/O block.
    # scipy stubs type `window` as str; firwin accepts (name, param) tuples.
    taps = signal.firwin(20 * max_rate + 1, 1.0 / max_rate, window=cast(Any, ("kaiser", 5.0)))
    taps = taps.astype(np.float32)
    n_step = max(1, min(BLOCK, BLOCK * up // down))
    native_a, _ = resample_bounds(a, b, total, ratio)
    native_b = native_a
    buf = np.empty(0, np.float32)
    for p in range(a, b, n_step):
        q = min(b, p + n_step)
        lo, hi = resample_bounds(p, q, total, ratio)
        parts = [buf[lo - native_a :]] if lo < native_b else []
        while native_b < hi:
            chunk = next(chunks, None)
            if chunk is None:
                raise OSError(f"audio source ended at native sample {native_b}; need {hi}")
            parts.append(chunk[max(0, lo - native_b) :])
            native_b += len(chunk)
        buf = parts[0] if len(parts) == 1 else np.concatenate(parts)
        native_a = lo
        i = p - lo * up // down
        y = signal.resample_poly(buf[: hi - lo], up, down, window=taps)
        yield y[i : i + (q - p)]
    if next(chunks, None) is not None:
        raise OSError("audio source returned samples beyond its requested native range")


def hann_fft(x: np.ndarray) -> np.ndarray:
    """Window the mutable float32 signal in place and return real FFT magnitudes.

    One exact-length transform, not a Welch/STFT average. The periodic Hann
    coherent gain is N/2 (one for a singleton); divide out the gain and only
    double bins with a distinct negative-frequency counterpart.
    """
    n = len(x)
    if n == 1:
        return np.abs(x)
    for a in range(0, n, BLOCK):
        b = min(n, a + BLOCK)
        w = np.arange(a, b, dtype=np.float64)
        w *= 2 * np.pi / n
        np.cos(w, out=w)
        w *= -0.5
        w += 0.5
        x[a:b] *= w
    y = np.abs(cast(np.ndarray, fft.rfft(x, workers=1, overwrite_x=True)))
    y *= 4 / n
    y[0] *= 0.5
    if n % 2 == 0:
        y[-1] *= 0.5
    return y


def _top_peaks(values: np.ndarray, lo: int, hi: int, count: int) -> list[int]:
    """Find strongest local peaks in bounded scratch space, with real neighbors."""
    best: list[tuple[float, int]] = []
    for a in range(lo, hi, BLOCK):
        b = min(hi, a + BLOCK)
        v = values[a:b]
        # Finite flat tops report their first bin; silence is not a peak.
        is_peak = v > 0
        if a == 0:
            is_peak[1:] &= v[1:] > v[:-1]
        else:
            is_peak &= v > values[a - 1 : b - 1]
        if b == len(values):
            is_peak[:-1] &= v[:-1] >= v[1:]
        else:
            is_peak &= v >= values[a + 1 : b + 1]
        k = np.flatnonzero(is_peak)
        if k.size > count:
            amp = v[k]
            threshold = np.partition(amp, -count)[-count]
            above = k[amp > threshold]
            k = np.concatenate((above, k[amp == threshold][: count - len(above)]))
        best.extend((float(v[i]), a + int(i)) for i in k)
        best = sorted(best, key=lambda p: (-p[0], p[1]))[:count]
    return [i for _, i in best]


def spectrum_band(
    values: np.ndarray,
    df: float,
    fmin: float,
    fmax: float,
    points: int,
    *,
    log: bool = False,
) -> tuple[list[float], list[float], list[dict[str, float]]]:
    """Enclose the requested band and keep its strongest real bin per axis bucket."""
    # nextafter preserves inclusive endpoints when a division rounds one ULP
    # away from the integer that originally produced the supplied bin frequency.
    lo = max(0, math.ceil(math.nextafter(fmin / df, -math.inf)))
    hi = min(len(values), math.floor(math.nextafter(fmax / df, math.inf)) + 1)
    if lo >= hi:
        return [], [], []
    if hi - lo <= points:
        bins = list(range(lo, hi))
    else:
        edges = (np.geomspace if log else np.linspace)(fmin, fmax, points + 1)
        cuts = np.ceil(edges[1:-1] / df).astype(np.int64)
        np.clip(cuts, lo, hi, out=cuts)
        starts = np.concatenate(([lo], cuts, [hi]))
        bins = [int(a + np.argmax(values[a:b])) for a, b in zip(starts[:-1], starts[1:]) if a < b]
    peaks = [{"hz": i * df, "amplitude": float(values[i])} for i in _top_peaks(values, lo, hi, 16)]
    return [i * df for i in bins], [float(values[i]) for i in bins], peaks
