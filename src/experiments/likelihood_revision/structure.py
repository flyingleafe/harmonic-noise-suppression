"""Structure measurements of the likelihood-revision campaign (spec § Structure measurements).

``docs/experiments/likelihood-revision.md``. Every function takes the support
windows of one case (``audio`` ``(M, T)``, label ``rps`` ``(R, T)`` rev/s on the
audio grid, ``sr``) and reads them on the v4 flight front end: periodic Hann
2048, hop 512 at 16 kHz (:func:`experiments.stochastic_fit.data.periodogram`),
the complex STFT scaled so that ``|X|^2`` IS that periodogram, frame-mean label
speeds.

* :func:`spatial_structure` -- **M-a**: per cell kind (the spec's group rule,
  :func:`cell_groups`) and octave, the rank-one share (top eigenvalue over
  trace) and ``M_eff = M^2 / sum |C|^2`` of the normalised spatial covariance
  (coherence matrix). One matrix per (window, bin, kind) over the frames where
  the bin has that kind; the squared coherences are bias-corrected for the
  finite, overlap-correlated snapshot count (``(|C|^2 - 1/n_eff) / (1 -
  1/n_eff)``, ``n_eff`` the equivalent independent frame count of the Hann
  75 % overlap, :func:`effective_frames`), then averaged frame-weighted.
* :func:`mirror_cells` -- **M-c**: every isolated strong line (>= 15 dB over
  its local floor in its peak cell, nearest other line of any rotor > 4 bins)
  is demodulated in time by its label phase ``k Phi_r``; the frame DFT at
  offsets ``-3..3`` bins is rotated by the centre cell's phase and normalised
  by its amplitude; the window's own leakage of a pure tone (periodic Hann:
  ``-1/2`` at +-1 bin, 0 beyond) is removed; the in-phase part
  ``|W_+ + W_-^*|^2 / 4`` carries amplitude modulation, the quadrature part
  ``|W_+ - W_-^*|^2 / 4`` phase modulation; the floor adds ``F / 2|Z_0|^2`` to
  each and is subtracted ("excess"); ``I - Q = Re(W_+ W_-)`` is floor-free.
  Block-jackknife standard errors over (window, 8-frame block).
* :func:`order_factor` -- **M-d**: per window and rotor, the low even orders
  that pass an isolation gate (every other line further than twice the
  demodulation band from the line, per frame; in at least half the frames)
  and an in-band SNR gate are demodulated (:func:`utils.demod.demodulate`,
  one-sided band ``band_hz``), unwrapped on a fine grid
  (:func:`experiments.static_rig.phase_width.unwrap_censored`) and sampled at
  ``2 band_hz``; increments count where all the unit's orders are isolated;
  the covariance ``S`` of the window-centred lag-1 phase increments across
  orders, with the expected additive-floor phase noise removed from its
  diagonal, gives the share of the increment variance carried by ONE factor
  with loadings ``prop. to k`` (``k'Sk / (k'k tr S)``) and by the best free
  loading (top eigenvalue over trace); the factor ``u = sum k eps_k / sum k^2``
  is the shaft (label) phase error; ``du / (2 pi dt)`` on the valid increments
  gives the speed-error spectrum in (rev/s)^2/Hz (gap-tolerant autocovariance,
  floor phase noise removed, Parzen-windowed Blackman-Tukey).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "CASE_BAND_HZ",
    "G0_BINS",
    "HOP",
    "N_FFT",
    "ORDER_GROUPS",
    "cell_groups",
    "effective_frames",
    "frame_rps",
    "line_gates",
    "local_floor",
    "mirror_cells",
    "octave_of",
    "order_factor",
    "order_group",
    "spatial_structure",
    "stft",
]

N_FFT = 2048
HOP = 512
SR = 16000
#: The spec's line half-width allowance ``g_0`` (bins).
G0_BINS = 2.5
#: The spec's order groups (inclusive bounds; ``None`` open).
ORDER_GROUPS: tuple[tuple[int, int | None], ...] = ((1, 3), (4, 8), (9, 20), (21, 40), (41, None))
ORDER_GROUP_LABELS = ("1-3", "4-8", "9-20", "21-40", ">=41")
#: The likelihood band of each case's incumbent builder (D3SET: native 8 kHz, <= 3600 Hz).
CASE_BAND_HZ = {
    "md2": (30.0, 7900.0),
    "d3set": (30.0, 3600.0),
    "d3hover": (30.0, 3600.0),
    "nov18": (30.0, 7900.0),
    "nov22": (30.0, 7900.0),
}
#: Time blocks of the spec's groups: runs of 8 frames (remainder < 4 joins the previous).
BLOCK_FRAMES = 8
#: Local floor of a line (``experiments.noise_model.wander``): quantile 0.25 of
#: the cells 3..12 bins either side, over the exponential law's ``-ln(1 - q)``.
FLOOR_GAP_BINS = 3
FLOOR_HALF_BINS = 12
FLOOR_QUANTILE = 0.25
#: M-d unwraps the baseband on a grid this many times finer than its increments.
UNWRAP_OVERSAMPLE = 8
#: M-d: an order enters when isolated in this share of the frames; a unit needs
#: this many jointly isolated increments.
MD_MIN_ISO_FRAC = 0.5
MD_MIN_INCREMENTS = 20


# ---------------------------------------------------------------------------
# front end and the spec's cell groups
# ---------------------------------------------------------------------------


def hann() -> np.ndarray:
    return np.hanning(N_FFT + 1)[:N_FFT]


def frame_starts(n_samples: int) -> np.ndarray:
    return np.arange(1 + (n_samples - N_FFT) // HOP) * HOP


def stft(audio: np.ndarray) -> np.ndarray:
    """``(M, N, F)`` complex STFT, ``|X|^2`` = the flight periodogram."""
    x = np.atleast_2d(np.asarray(audio, dtype=np.float64))
    w = hann()
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT, axis=-1)[:, ::HOP]
    return np.fft.rfft(frames * w, axis=-1) / math.sqrt(float(np.sum(w**2)))


def frame_rps(rps: np.ndarray, n_samples: int) -> np.ndarray:
    """``(R, N)`` frame-mean label speed (the periodogram's convention)."""
    r = np.atleast_2d(np.asarray(rps, dtype=np.float64))
    c = np.concatenate([np.zeros((r.shape[0], 1)), np.cumsum(r, axis=1)], axis=1)
    s = frame_starts(n_samples)
    return (c[:, s + N_FFT] - c[:, s]) / N_FFT


def freqs_hz(sr: int) -> np.ndarray:
    return np.fft.rfftfreq(N_FFT, 1.0 / sr)


def order_group(k: Any) -> np.ndarray:
    """Index into :data:`ORDER_GROUPS` (``-1`` for ``k < 1``)."""
    k = np.asarray(k)
    return np.where(k < 1, -1, np.searchsorted(np.array([4, 9, 21, 41]), k, side="right"))


def octave_of(f: Any) -> np.ndarray:
    """Octave index ``floor(log2 f)``: the octave ``[2^j, 2^(j+1))`` Hz."""
    return np.floor(np.log2(np.maximum(np.asarray(f, dtype=np.float64), 1e-9))).astype(np.int64)


def cell_groups(freqs: np.ndarray, frps: np.ndarray, df: float) -> tuple[np.ndarray, np.ndarray]:
    """The spec's group rule: ``(is_line (N, F), index (N, F))``.

    ``f_bar`` the frame's rotor-mean speed, ``d = max_r |f_r - f_bar|``,
    ``k = round(f / f_bar)``; a LINE cell of order ``k >= 1`` when
    ``|f - k f_bar| <= k d + g_0``, else a GAP cell of index ``floor(f / f_bar)``.
    """
    fb = frps.mean(axis=0)  # (N,)
    d = np.abs(frps - fb).max(axis=0)
    ratio = freqs[None, :] / fb[:, None]
    k = np.rint(ratio).astype(np.int64)
    line = (k >= 1) & (np.abs(freqs[None, :] - k * fb[:, None]) <= k * d[:, None] + G0_BINS * df)
    idx = np.where(line, k, np.floor(ratio).astype(np.int64))
    return line, idx


def frame_blocks(n_frames: int) -> np.ndarray:
    """``(N,)`` block index of each frame: runs of 8, a remainder < 4 joins the previous."""
    b = np.arange(n_frames) // BLOCK_FRAMES
    n_full, rem = divmod(n_frames, BLOCK_FRAMES)
    if 0 < rem < BLOCK_FRAMES // 2 and n_full > 0:
        b[b == n_full] = n_full - 1
    return b


def _overlap_rho2() -> np.ndarray:
    from experiments.noise_model.wander import cell_power_correlation

    return cell_power_correlation(N_FFT, HOP, 0)[:, 0]


def effective_frames(mask: np.ndarray) -> np.ndarray:
    """Equivalent independent snapshot count of the frames ``mask`` ``(N, ...)``:
    ``n^2 / sum_ij rho2(|i - j|)`` with ``rho2`` the squared coherence of two
    Gaussian-noise STFT coefficients of the same bin ``|i - j|`` hops apart."""
    rho2 = _overlap_rho2()
    m = mask.astype(np.float64)
    n = m.sum(axis=0)
    tot = rho2[0] * n
    for d in range(1, rho2.size):
        tot = tot + 2.0 * rho2[d] * (m[d:] * m[:-d]).sum(axis=0)
    return np.where(tot > 0, n * n / np.maximum(tot, 1e-300), 0.0)


def local_floor(pmean: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Per-cell floor level at the integer ``bins`` ``(..., N)`` of the mic-mean
    periodogram ``pmean`` ``(N, F)`` (the wander rule; per frame)."""
    side = np.arange(FLOOR_GAP_BINS, FLOOR_HALF_BINS + 1)
    offs = np.concatenate([-side[::-1], side])
    n_frames, n_f = pmean.shape
    b = np.clip(bins[..., None] + offs, 0, n_f - 1)
    t = np.arange(n_frames).reshape((1,) * (bins.ndim - 1) + (n_frames, 1))
    cells = pmean[t, b]
    return np.quantile(cells, FLOOR_QUANTILE, axis=-1) / (-math.log1p(-FLOOR_QUANTILE))


def line_freqs(frps: np.ndarray, k_max: int) -> np.ndarray:
    """``(R, K, N)`` Hz of every order ``1..k_max`` of every rotor per frame."""
    k = np.arange(1, k_max + 1, dtype=np.float64)
    return k[None, :, None] * frps[:, None, :]


def nearest_other(lf: np.ndarray) -> np.ndarray:
    """``(R, K, N)`` distance (Hz) from each line to the nearest OTHER line of any rotor/order."""
    r_, k_, n_ = lf.shape
    flat = lf.reshape(r_ * k_, n_)
    order = np.argsort(flat, axis=0)
    s = np.take_along_axis(flat, order, axis=0)
    gap = np.diff(s, axis=0)
    inf = np.full((1, n_), np.inf)
    near_sorted = np.minimum(np.concatenate([inf, gap]), np.concatenate([gap, inf]))
    out = np.empty_like(flat)
    np.put_along_axis(out, order, near_sorted, axis=0)
    return out.reshape(r_, k_, n_)


def k_max_for(frps: np.ndarray, band: tuple[float, float]) -> int:
    return max(1, int(math.floor(band[1] / max(float(frps.min()), 1.0))))


def line_gates(
    pmean: np.ndarray,
    frps: np.ndarray,
    freqs: np.ndarray,
    band: tuple[float, float],
    *,
    strong_db: float,
    iso_hz: float,
) -> dict[str, np.ndarray]:
    """Per (rotor, order, frame): in band, isolation (nearest other line > ``iso_hz``),
    strength (peak of the 3 nearest cells over the local floor >= ``strong_db``)."""
    df = float(freqs[1] - freqs[0])
    k_max = k_max_for(frps, band)
    lf = line_freqs(frps, k_max)
    in_band = (lf >= band[0]) & (lf <= band[1])
    b0 = np.rint(lf / df).astype(np.int64)
    b0c = np.clip(b0, 1, freqs.size - 2)
    n_frames = pmean.shape[0]
    t = np.arange(n_frames)[None, None, :]
    peak = np.maximum(np.maximum(pmean[t, b0c - 1], pmean[t, b0c]), pmean[t, b0c + 1])
    fl = local_floor(pmean, b0c)
    snr_db = 10.0 * np.log10(np.maximum(peak, 1e-300) / np.maximum(fl, 1e-300))
    iso = nearest_other(lf) > iso_hz
    return dict(
        line_hz=lf,
        bin=b0c,
        in_band=in_band,
        isolated=iso,
        snr_db=snr_db,
        floor=fl,
        strong=snr_db >= strong_db,
        ok=in_band & iso & (snr_db >= strong_db),
    )


# ---------------------------------------------------------------------------
# M-a: microphones
# ---------------------------------------------------------------------------


def _coherence_stats(cov: np.ndarray, n_eff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bias-corrected rank-one share and ``M_eff`` of ``(..., M, M)`` sample covariances."""
    m = cov.shape[-1]
    d = np.sqrt(np.maximum(np.real(np.einsum("...ii->...i", cov)), 1e-300))
    c = cov / (d[..., :, None] * d[..., None, :])
    c2 = np.abs(c) ** 2
    inv = 1.0 / np.maximum(n_eff, 1.0 + 1e-9)[..., None, None]
    c2c = np.clip((c2 - inv) / (1.0 - inv), 0.0, 1.0)
    eye = np.eye(m, dtype=bool)
    c2c = np.where(eye, 1.0, c2c)
    cc = np.sqrt(c2c) * np.exp(1j * np.angle(c))
    cc = np.where(eye, 1.0, cc)
    lam = np.linalg.eigvalsh(cc)[..., -1]
    return lam / m, m * m / c2c.sum(axis=(-2, -1))


def spatial_structure(
    windows: Sequence[Any], band: tuple[float, float], *, min_frames: int = 8
) -> dict[str, Any]:
    """**M-a** over the windows of one case (see module docstring)."""
    m = int(np.atleast_2d(windows[0].audio).shape[0])
    if m < 2:
        return dict(
            interpretable=False,
            reason="one microphone: no spatial covariance (rank-one share and M_eff are 1 by construction)",
            n_mics=m,
        )
    acc: dict[tuple[str, str], list[float]] = {}

    def add(kind: str, key: str, w: np.ndarray, share: np.ndarray, meff: np.ndarray) -> None:
        a = acc.setdefault((kind, key), [0.0, 0.0, 0.0, 0.0])
        a[0] += float(w.sum())
        a[1] += float((w * share).sum())
        a[2] += float((w * meff).sum())
        a[3] += float(w.size)

    for win in windows:
        x = stft(win.audio)  # (M, N, F)
        sr = int(win.sr)
        f = freqs_hz(sr)
        df = float(f[1] - f[0])
        fr = frame_rps(win.rps, np.atleast_2d(win.audio).shape[1])
        line, idx = cell_groups(f, fr, df)
        inb = (f >= band[0]) & (f <= band[1])
        for kind, mask in (("line", line & (idx >= 1)), ("gap", ~line)):
            mk = mask & inb[None, :]
            n = mk.sum(axis=0)
            use = n >= min_frames
            if not use.any():
                continue
            xs = x[:, :, use] * mk[None, :, use]
            cov = np.einsum("mqf,nqf->fmn", xs, np.conj(xs))
            neff = effective_frames(mk[:, use])
            share, meff = _coherence_stats(cov, neff)
            w = n[use].astype(np.float64)
            fu = f[use]
            octv = octave_of(fu)
            for o in np.unique(octv):
                s = octv == o
                add(kind, f"oct{int(2**o)}", w[s], share[s], meff[s])
            if kind == "line":
                # the bin's order: the mode of its line index over the frames
                kk = np.array([np.bincount(idx[mk[:, j], j]).argmax() for j in np.nonzero(use)[0]])
                g = order_group(kk)
                for gi in np.unique(g):
                    s = g == gi
                    add(kind, f"group{ORDER_GROUP_LABELS[gi]}", w[s], share[s], meff[s])
                s = kk <= 20
                if s.any():
                    add(kind, "k<=20", w[s], share[s], meff[s])
            else:
                s = fu >= 1000.0
                if s.any():
                    add(kind, "f>=1000", w[s], share[s], meff[s])
    out: dict[str, Any] = dict(interpretable=True, n_mics=m, rows=[])
    for (kind, key), (w, ws, wm, nb) in sorted(acc.items()):
        out["rows"].append(
            dict(
                kind=kind,
                key=key,
                frames=w,
                n_bins=int(nb),
                rank1_share=ws / w,
                m_eff=wm / w,
                m_eff_over_m=wm / w / m,
            )
        )
    out["rule"] = (
        "per (window, bin, kind) coherence matrix over the frames of that kind (>= "
        f"{min_frames}); |C|^2 bias-corrected with the overlap-equivalent frame count; "
        "rank-one share = top eigenvalue / M; M_eff = M^2 / sum |C|^2; frame-weighted means; "
        "octave [2^j, 2^(j+1)) Hz labelled by its lower edge"
    )
    return out


# ---------------------------------------------------------------------------
# M-c: mirror cells
# ---------------------------------------------------------------------------

#: Periodic-Hann leakage of a pure tone at DC into bin ``j`` relative to bin 0.
HANN_LEAK = {0: 1.0, 1: -0.5, 2: 0.0, 3: 0.0}
MIRROR_SUBSETS: tuple[tuple[str, int, int | None], ...] = tuple(
    (lab, lo, hi) for lab, (lo, hi) in zip(ORDER_GROUP_LABELS, ORDER_GROUPS, strict=True)
) + (("k<=12", 1, 12), ("k>=8", 8, None))


def _in_subset(k: np.ndarray, lo: int, hi: int | None) -> np.ndarray:
    return (k >= lo) & (k <= (hi if hi is not None else 10**9))


def _jackknife(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Ratio ``sum num / sum den`` and its delete-one-block jackknife SE over axis 0."""
    tn, td = float(num.sum()), float(den.sum())
    if td <= 0:
        return float("nan"), float("nan")
    est = tn / td
    keep = den > 0
    b = int(keep.sum())
    if b < 2:
        return est, float("nan")
    loo = (tn - num[keep]) / np.maximum(td - den[keep], 1e-300)
    return est, float(math.sqrt((b - 1) / b * np.sum((loo - loo.mean()) ** 2)))


def mirror_cells(
    windows: Sequence[Any],
    band: tuple[float, float],
    *,
    strong_db: float = 15.0,
    iso_bins: float = 4.0,
    offsets: Sequence[int] = (1, 2, 3),
) -> dict[str, Any]:
    """**M-c** over the windows of one case (see module docstring)."""
    from utils.demod import carrier_phase

    offs = list(offsets)
    js = np.arange(-max(offs), max(offs) + 1)
    w_h = hann()
    e_w = math.sqrt(float(np.sum(w_h**2)))
    basis = w_h[:, None] * np.exp(-2j * np.pi * np.outer(np.arange(N_FFT), js) / N_FFT) / e_w
    n_sub = len(MIRROR_SUBSETS)
    # per block: sums over samples of I, Q, floor/2, D per (subset, offset), and counts
    blocks: list[np.ndarray] = []
    n_total = n_pass = 0
    n_iso = n_strong = 0
    for win in windows:
        audio = np.atleast_2d(np.asarray(win.audio, dtype=np.float64))
        sr = int(win.sr)
        f = freqs_hz(sr)
        df = float(f[1] - f[0])
        n_s = audio.shape[1]
        fr = frame_rps(win.rps, n_s)
        x = stft(audio)
        pmic = np.abs(x) ** 2  # (M, N, F)
        pmean = pmic.mean(axis=0)
        g = line_gates(pmean, fr, f, band, strong_db=strong_db, iso_hz=iso_bins * df)
        n_total += int(g["in_band"].sum())
        n_iso += int((g["in_band"] & g["isolated"]).sum())
        n_strong += int((g["in_band"] & g["strong"]).sum())
        n_pass += int(g["ok"].sum())
        starts = frame_starts(n_s)
        bidx = frame_blocks(starts.size)
        acc = np.zeros((int(bidx.max()) + 1, n_sub, len(offs), 5))
        rps_a = np.atleast_2d(win.rps)
        for r, kk in zip(*np.nonzero(g["ok"].any(axis=-1)), strict=True):
            k = kk + 1
            q_sel = np.nonzero(g["ok"][r, kk])[0]
            y = audio * np.exp(-1j * carrier_phase(rps_a[r], sr, order=k))[None, :]
            fr_view = np.lib.stride_tricks.sliding_window_view(y, N_FFT, axis=-1)
            z = fr_view[:, starts[q_sel]] @ basis  # (M, nq, J)
            z0 = z[..., max(offs)]
            ok0 = np.abs(z0) > 0
            w = z * np.where(ok0, np.conj(z0) / np.maximum(np.abs(z0), 1e-300) ** 2, 0.0)[..., None]
            # per-mic local floor at the line's bin, as the per-cell level
            fl_m = np.stack(
                [local_floor(pmic[m], g["bin"][r, kk][None, :])[0] for m in range(audio.shape[0])]
            )[:, q_sel]
            fl_rel = np.where(ok0, fl_m / np.maximum(np.abs(z0) ** 2, 1e-300), 0.0)
            sub = np.array([_in_subset(np.array([k]), lo, hi)[0] for _, lo, hi in MIRROR_SUBSETS])
            for oi, j in enumerate(offs):
                wp = w[..., max(offs) + j] - HANN_LEAK.get(j, 0.0)
                wm = w[..., max(offs) - j] - HANN_LEAK.get(j, 0.0)
                i_part = np.abs(wp + np.conj(wm)) ** 2 / 4.0
                q_part = np.abs(wp - np.conj(wm)) ** 2 / 4.0
                d_part = np.real(wp * wm)
                fl_half = fl_rel / 2.0
                bq = bidx[q_sel]
                for stat, val in enumerate((i_part, q_part, fl_half, d_part)):
                    s_b = np.bincount(bq, weights=val.sum(axis=0), minlength=acc.shape[0])
                    acc[:, sub, oi, stat] += s_b[:, None]
                c_b = np.bincount(
                    bq, weights=np.full(bq.size, float(audio.shape[0])), minlength=acc.shape[0]
                )
                acc[:, sub, oi, 4] += c_b[:, None]
        blocks.append(acc)
    allb = np.concatenate(blocks, axis=0) if blocks else np.zeros((0, n_sub, len(offs), 5))
    rows = []
    for si, (lab, _, _) in enumerate(MIRROR_SUBSETS):
        for oi, j in enumerate(offs):
            a = allb[:, si, oi]
            cnt = a[:, 4]
            if cnt.sum() <= 0:
                rows.append(dict(subset=lab, offset=j, n=0))
                continue
            i_ex, i_se = _jackknife(a[:, 0] - a[:, 2], cnt)
            q_ex, q_se = _jackknife(a[:, 1] - a[:, 2], cnt)
            d, d_se = _jackknife(a[:, 3], cnt)
            fl, _ = _jackknife(a[:, 2], cnt)
            rows.append(
                dict(
                    subset=lab,
                    offset=j,
                    n=int(cnt.sum()),
                    n_blocks=int((cnt > 0).sum()),
                    inphase_excess=i_ex,
                    inphase_excess_se=i_se,
                    quadrature_excess=q_ex,
                    quadrature_excess_se=q_se,
                    i_minus_q=d,
                    i_minus_q_se=d_se,
                    floor_half=fl,
                )
            )
    # pooled over offsets 1..3 per subset
    pooled = []
    for si, (lab, _, _) in enumerate(MIRROR_SUBSETS):
        a = allb[:, si].sum(axis=1)
        cnt = a[:, 4]
        if cnt.sum() <= 0:
            pooled.append(dict(subset=lab, n=0))
            continue
        d, d_se = _jackknife(a[:, 3], cnt)
        i_ex, i_se = _jackknife(a[:, 0] - a[:, 2], cnt)
        q_ex, q_se = _jackknife(a[:, 1] - a[:, 2], cnt)
        pooled.append(
            dict(
                subset=lab,
                n=int(cnt.sum()),
                inphase_excess=i_ex,
                inphase_excess_se=i_se,
                quadrature_excess=q_ex,
                quadrature_excess_se=q_se,
                i_minus_q=d,
                i_minus_q_se=d_se,
            )
        )
    return dict(
        rows=rows,
        pooled=pooled,
        gates=dict(
            strong_db=strong_db,
            iso_bins=iso_bins,
            triples_in_band=n_total,
            triples_isolated=n_iso,
            triples_strong=n_strong,
            triples_pass=n_pass,
            usable_fraction=n_pass / n_total if n_total else float("nan"),
        ),
        rule=(
            "time-domain demodulation by the label phase k Phi_r; frame DFT (periodic Hann 2048, "
            "hop 512) at offsets -3..3 bins; rotated by and normalised to the centre cell; the "
            "pure-tone Hann leakage (-1/2 at +-1) removed; I = |W+ + W-*|^2/4, Q = |W+ - W-*|^2/4, "
            "excess = minus F/(2|Z0|^2) (per-mic local floor, wander rule); values relative to the "
            "centre-cell power; samples = (mic, frame, line); jackknife over (window, 8-frame block)"
        ),
    )


# ---------------------------------------------------------------------------
# M-d: order factor
# ---------------------------------------------------------------------------


def order_factor(
    windows: Sequence[Any],
    band: tuple[float, float],
    *,
    band_hz: float = 6.0,
    orders: Sequence[int] = (2, 4, 6, 8, 10, 12),
    min_snr_db: float = 10.0,
    min_orders: int = 3,
    edge_s: float = 0.25,
    max_lag: int = 16,
) -> dict[str, Any]:
    """**M-d** over the windows of one case (see module docstring)."""
    from experiments.static_rig.phase_width import unwrap_censored
    from utils.demod import demodulate

    fs_d = 2.0 * band_hz
    units = []  # per (window, rotor): S sum (K x K), n, noise diag, orders
    lag_s = np.zeros(max_lag + 1)  # speed-error lag products, counts, floor-noise share
    lag_n = np.zeros(max_lag + 1)
    lag_noise = np.zeros(max_lag + 1)
    fs_eff = fs_d
    n_cand = n_iso = n_snr = n_pass = 0
    for wi, win in enumerate(windows):
        audio = np.atleast_2d(np.asarray(win.audio, dtype=np.float64))
        sr = int(win.sr)
        f = freqs_hz(sr)
        df = float(f[1] - f[0])
        n_s = audio.shape[1]
        fr = frame_rps(win.rps, n_s)
        pmic = np.abs(stft(audio)) ** 2
        pmean = pmic.mean(axis=0)
        k_max = k_max_for(fr, band)
        lf = line_freqs(fr, k_max)  # (R, K, N)
        # unwrap on a grid 8x finer than the increments (a +-band_hz baseband turns
        # by at most 2 pi band / (16 band) rad per sample there), then subsample
        q_u = max(1, int(round(sr / (UNWRAP_OVERSAMPLE * fs_d))))
        q = q_u * UNWRAP_OVERSAMPLE
        fs_eff = sr / q
        edge = int(round(edge_s * fs_eff))
        rps_a = np.atleast_2d(win.rps)
        n_frames = fr.shape[1]
        for r in range(fr.shape[0]):
            cand: list[tuple[int, np.ndarray, float, float]] = []  # (k, frame mask, frac, s2n)
            for k in orders:
                if k > k_max:
                    continue
                fk = lf[r, k - 1]
                if not np.all((fk >= band[0]) & (fk <= band[1])):
                    continue
                n_cand += 1
                others = np.delete(lf.reshape(-1, lf.shape[-1]), r * k_max + (k - 1), axis=0)
                iso_fr = np.min(np.abs(others - fk[None, :]), axis=0) > 2.0 * band_hz
                if iso_fr.mean() < MD_MIN_ISO_FRAC:
                    continue
                n_iso += 1
                b0 = np.rint(fk / df).astype(np.int64)
                t = np.arange(fk.size)
                ifl = local_floor(pmean, b0[None, :])[0]  # per frame
                lobe = sum(pmean[t, np.clip(b0 + j, 0, f.size - 1)] for j in range(-2, 3))
                p_line = 2.0 / N_FFT * np.maximum(lobe - 5.0 * ifl, 0.0)
                p_line_m = float(np.mean(p_line[iso_fr]))
                noise_in_band = 4.0 * band_hz * float(np.mean(ifl[iso_fr])) / sr
                snr = 10.0 * math.log10(max(p_line_m, 1e-300) / max(noise_in_band, 1e-300))
                if snr < min_snr_db:
                    continue
                n_snr += 1
                # phase-noise variance of the in-band floor: N_b / (2 P) (mic-mean levels)
                cand.append(
                    (k, iso_fr, float(iso_fr.mean()), noise_in_band / (2.0 * max(p_line_m, 1e-300)))
                )
            if len(cand) < min_orders:
                continue
            # the sample grid's frames, the joint isolation mask; drop the least
            # isolated order until enough increments are jointly valid
            n_dec = len(range(0, n_s, q))
            pos = (np.arange(edge, n_dec - edge) * q).astype(np.float64)
            fidx = np.clip(np.rint((pos - N_FFT / 2.0) / HOP).astype(np.int64), 0, n_frames - 1)
            while len(cand) >= min_orders:
                joint = np.logical_and.reduce([c[1][fidx] for c in cand])
                ok_inc = joint[1:] & joint[:-1]
                if ok_inc.sum() >= MD_MIN_INCREMENTS:
                    break
                cand.remove(min(cand, key=lambda c: c[2]))
            if len(cand) < min_orders:
                continue
            ks = [c[0] for c in cand]
            s2n = [c[3] for c in cand]
            n_pass += len(ks)
            kv = np.asarray(ks, dtype=np.float64)
            eps = []
            for k in ks:
                z = demodulate(audio, rps_a[r], band_hz, sr, order=k)[:, ::q_u]
                ph = unwrap_censored(z)[:, ::UNWRAP_OVERSAMPLE]
                ph = ph[:, edge : edge + joint.size]
                eps.append(ph - ph[:, joint].mean(axis=1, keepdims=True))
            e = np.stack(eps, axis=1)  # (M, K, T)
            inc = np.diff(e, axis=-1)[..., ok_inc]
            inc = inc - inc.mean(axis=-1, keepdims=True)
            s_sum = np.einsum("mkt,mjt->kj", inc, inc)
            n_inc = inc.shape[0] * inc.shape[-1]
            noise_diag = 2.0 * np.asarray(s2n) * n_inc
            units.append(dict(window=wi, rotor=r, orders=ks, s=s_sum, n=n_inc, noise=noise_diag))
            u = np.einsum("k,mkt->mt", kv, e) / float(kv @ kv)
            s2u = float(np.sum(kv**2 * np.asarray(s2n)) / float(kv @ kv) ** 2)
            # speed error d = du / (2 pi dt) on the valid increments: gap-tolerant
            # lag products (the isolated runs are short), centred per unit
            d = np.diff(u, axis=-1) * fs_eff / (2.0 * math.pi)  # (M, T - 1)
            d = np.where(ok_inc[None, :], d - d[:, ok_inc].mean(axis=1, keepdims=True), 0.0)
            okf = ok_inc.astype(np.float64)
            nv = s2u * (fs_eff / (2.0 * math.pi)) ** 2  # white phase noise -> MA(1) in d
            for lag in range(max_lag + 1):
                n_l = float((okf[: okf.size - lag] * okf[lag:]).sum()) * d.shape[0]
                lag_s[lag] += float((d[:, : d.shape[1] - lag] * d[:, lag:]).sum())
                lag_n[lag] += n_l
                lag_noise[lag] += (2.0 * nv if lag == 0 else -nv if lag == 1 else 0.0) * n_l
    gates = dict(
        band_hz=band_hz,
        orders=list(orders),
        isolation=(
            "every other line (any rotor, any order) > 2 band_hz from the line: per frame; an "
            f"order needs it in >= {MD_MIN_ISO_FRAC:.0%} of the frames, the increments of a "
            "(window, rotor) unit are those where all its orders are isolated (>= "
            f"{MD_MIN_INCREMENTS}, else the least isolated order is dropped)"
        ),
        min_snr_db=min_snr_db,
        min_orders=min_orders,
        candidates=n_cand,
        isolated=n_iso,
        snr_pass=n_snr,
        used=n_pass,
        usable_fraction=n_pass / n_cand if n_cand else float("nan"),
        units=len(units),
    )
    if not units:
        return dict(
            interpretable=False, reason="no rotor with enough isolated low even orders", gates=gates
        )

    def shares(sel: list[dict[str, Any]], corrected: bool) -> tuple[float, float, float]:
        num_k = num_f = den = 0.0
        for u_ in sel:
            s = u_["s"] - (np.diag(u_["noise"]) if corrected else 0.0)
            kv = np.asarray(u_["orders"], dtype=np.float64)
            num_k += float(kv @ s @ kv / (kv @ kv))
            num_f += float(np.linalg.eigvalsh(s)[-1])
            den += float(np.trace(s))
        return num_k / den, num_f / den, den

    sk, sf, _ = shares(units, True)
    sk_raw, sf_raw, _ = shares(units, False)
    loo_k, loo_f = [], []
    for i in range(len(units)):
        rest = units[:i] + units[i + 1 :]
        if rest:
            a, b, _ = shares(rest, True)
            loo_k.append(a)
            loo_f.append(b)

    def jk(v: list[float]) -> float:
        n = len(v)
        if n < 2:
            return float("nan")
        a = np.asarray(v)
        return float(math.sqrt((n - 1) / n * np.sum((a - a.mean()) ** 2)))

    # per-order increment variance (corrected), pooled over units
    per_k: dict[int, list[float]] = {}
    for u_ in units:
        for i, k in enumerate(u_["orders"]):
            d = per_k.setdefault(int(k), [0.0, 0.0, 0.0])
            d[0] += float(u_["s"][i, i] - u_["noise"][i])
            d[1] += float(u_["n"])
            d[2] += float(u_["noise"][i])
    # speed-error spectrum: Blackman-Tukey (Parzen lag window) of the pooled,
    # floor-corrected autocovariance of d = du / (2 pi dt); one-sided (rev/s)^2/Hz
    ok_l = lag_n > 0
    cov = np.where(ok_l, (lag_s - lag_noise) / np.maximum(lag_n, 1.0), 0.0)
    cov_noise = np.where(ok_l, lag_noise / np.maximum(lag_n, 1.0), 0.0)
    lags = np.arange(max_lag + 1)
    x = lags / (max_lag + 1.0)
    parzen = np.where(x <= 0.5, 1 - 6 * x**2 + 6 * x**3, 2 * (1 - x) ** 3)
    fq = np.arange(0.0, fs_eff / 2.0 + 1e-9, 0.25)
    basis = np.cos(2.0 * np.pi * np.outer(fq, lags) / fs_eff) * np.where(lags == 0, 1.0, 2.0)
    spec_out = dict(
        freq_hz=fq.tolist(),
        psd_rps2_per_hz=(2.0 / fs_eff * basis @ (parzen * cov)).tolist(),
        noise_psd_rps2_per_hz=(2.0 / fs_eff * basis @ (parzen * cov_noise)).tolist(),
        autocov_rps2=cov.tolist(),
        noise_autocov_rps2=cov_noise.tolist(),
        lag_s=(lags / fs_eff).tolist(),
        n_pairs=lag_n.tolist(),
    )
    return dict(
        interpretable=True,
        share_k=sk,
        share_k_se=jk(loo_k),
        share_free=sf,
        share_free_se=jk(loo_f),
        share_k_raw=sk_raw,
        share_free_raw=sf_raw,
        increment_s=1.0 / fs_d,
        per_order_increment_var=[
            dict(k=k, var=v[0] / v[1], noise_var=v[2] / v[1]) for k, v in sorted(per_k.items())
        ],
        speed_error_spectrum=spec_out,
        gates=gates,
        rule=(
            f"demodulation band +-{band_hz} Hz (utils.demod, Butterworth 6 filtfilt), unwrapped "
            f"(unwrap_censored) at {UNWRAP_OVERSAMPLE * fs_d:g} Hz and sampled at {fs_d:g} Hz, "
            f"{edge_s} s trimmed at each end; lag-1 increments where the unit's orders are all "
            "isolated, "
            "centred per window; S summed over mics; diagonal minus 2 x the floor phase-noise "
            "variance N_b/(2P) (N_b = 4 B I_f / sr from the local floor, P from the Hann main "
            "lobe); shares pooled over (window, rotor) units, jackknife over units; spectrum: "
            f"speed error d = du / (2 pi dt), u = sum k eps_k / sum k^2, gap-tolerant lag-0..{max_lag} "
            "autocovariance pooled over units and mics, floor phase noise (MA(1)) removed, "
            "Parzen-windowed Blackman-Tukey, one-sided (rev/s)^2/Hz"
        ),
    )
