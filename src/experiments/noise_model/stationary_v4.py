"""Stationary calibration of the production v4 oscillator/floor model.

Pooled fit (``fit``): the long and short arms use the same contiguous groups of
fit PCM and the same laws/optimizer; only the Hann analysis partition inside
each group changes. The average of the short spectra is paired with the average
of the *matching* short-window expectations, not a spectrum at one group-average
shaft speed. Jointly fitted supports have a common PCM sample rate, channel
layout and track count.

Local refinement (``fit_setting``): training-only operating-point
power/response calibration of an anchored v4 rig. A local rig remains a bare
canonical payload. The v4 format has frequency-based pair EQ: each local order's
mic contrast is encoded by a bounded flat neighborhood of its reference centre,
blending back to the smooth off-line correction between orders. Disjoint
dechirped supports separately estimate repeatable relative microphone phases via
the opt-in v4 line_phase schema.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy import fft, sparse
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import percentile_filter
from scipy.optimize import minimize
from scipy.special import gammaincinv

from data_processing.noise_model.constants import AMP_RPS_REF
from data_processing.noise_model.floor import floor_geometry, interp_matrix
from data_processing.noise_model.spectrum import floor_shape_chol
from data_processing.noise_model.v4 import (
    FLOOR_EXP_REF_HZ,
    FLOOR_RULE_SUM,
    WORK_RATE_HZ,
    V4Params,
    hann_window,
    line_lag_law,
)

from . import v4_priors as prior

SR = 16000
MIN_SUPPORT_S = 0.5
SHORT_N = 2048  # documented v4 flight front end: 0.128 s at 16 kHz
LONG_TARGET_HOPS = 32  # balanced into blocks of about 4 s
BAND_HZ = (30.0, 7200.0)
CTRL_HZ = np.geomspace(BAND_HZ[0], SR / 2, 14)
EQ_HZ = np.r_[0.0, np.arange(250.0, 7500.0, 350.0), 8000.0]
DYN_EDGES = np.array([1, 9, 21, 41])
DYN_GAMMA_HZ = prior.C_W * 0.6744897501960817 * -math.expm1(-1.0)
SIGMA_PRIOR = 2 * math.pi * AMP_RPS_REF * prior.EPS_HALF_NORMAL * 0.6744897501960817
SHAFT_LAM = math.exp(prior.LAM_REF_LN[0])
SHAFT_A = prior.A_SIGMA[0]
STATIC_FLOOR = 0.0025
TO_NP = math.log(10) / 10
TINY = 1e-30


@dataclass
class Take:
    source: dict[str, Any]
    audio: np.ndarray
    rates: np.ndarray  # (R,T), interpolated from the staged rates onto the audio grid

    @property
    def key(self) -> str:
        return str(self.source["key"])

    @property
    def setting(self) -> str:
        return str(self.source.get("setting", self.key))

    @property
    def sr(self) -> int:
        return int(self.source.get("sr", SR))


@dataclass(frozen=True)
class FrontEnd:
    sr: int
    render_sr: int
    band: tuple[float, float]
    ctrl_hz: np.ndarray
    eq_hz: np.ndarray


def _front_end(takes: list[Take]) -> FrontEnd:
    (sr,) = {t.sr for t in takes}
    lowest_sr = min(sr, *(int(t.source.get("native_sr") or sr) for t in takes))
    render_sr = SR  # the canonical renderer's 7.2 kHz anti-alias chain assumes 16 kHz
    bands = [t.source.get("fit_band_hz") or BAND_HZ for t in takes]
    lo = max(BAND_HZ[0], *(float(b[0]) for b in bands))
    # Retain the AVQ passband convention also for lower-Nyquist recordings.
    nyquist = min(lowest_sr, render_sr) / 2
    hi = min(BAND_HZ[1], 0.9 * nyquist, *(float(b[1]) for b in bands))
    if not 0.0 < lo < hi:
        raise ValueError(f"empty measured analysis band: {lo:g}–{hi:g} Hz")
    return FrontEnd(
        sr,
        render_sr,
        (lo, hi),
        np.geomspace(lo, nyquist, CTRL_HZ.size),
        np.r_[EQ_HZ[nyquist > EQ_HZ], nyquist],
    )


@dataclass
class Spectrum:
    take: Take
    start: int
    stop: int
    n: int
    n_frames: int
    f: np.ndarray
    fft_indices: np.ndarray
    y: np.ndarray  # (frequency, mic), average of taper periodograms
    base: np.ndarray  # preliminary robust marginal spectrum, not exported as model floor
    speed: np.ndarray  # Hann RMS-weighted mean speed
    log_speed: np.ndarray  # E log(s)
    log_speed_var: np.ndarray  # Var log(s), order/floor speed moment approximation
    rates: np.ndarray  # (R, n_frames, samples per atom envelope)
    phase: np.ndarray  # shaft revolutions integrated on the original grid, then decimated
    atom_hop: int
    k_max: int
    front: FrontEnd


@dataclass(frozen=True)
class Dynamics:
    sigma_ref: float
    phase_var: np.ndarray  # one bounded-OU variance per DYN_EDGES group


@dataclass
class LagAtom:
    spec: Spectrum
    rotor: int
    order: int
    peak_hz: float
    center: int
    ac: np.ndarray

    def values(self, dyn: Dynamics, indices: np.ndarray) -> np.ndarray:
        """Unit line power -> exact Hann expectation on the envelope lag grid."""
        s = self.spec
        order = self.order
        lag_s = np.arange(self.ac.size) * (s.atom_hop / s.front.sr)
        group = np.searchsorted(DYN_EDGES, order, side="right") - 1
        lag = line_lag_law(
            lag_s,
            order,
            sigma_nu=dyn.sigma_ref * (s.speed[self.rotor] / AMP_RPS_REF) ** SHAFT_A,
            lam=SHAFT_LAM,
            sigma2_amp=float(np.exp(prior.amp_log_median(np.array([order])))[0]),
            gamma_amp_hz=0.4 if order <= 8 else 1.0,
            sigma2_phase=dyn.phase_var[group],
            gamma_phase_hz=DYN_GAMMA_HZ,
        )
        q = self.ac * lag
        # q[:-1] would discard the last nonzero lag. The zero is the Nth lag;
        # [::2] samples the DTFT at the actual (not zero-padded) FFT bins.
        spectrum = cast(np.ndarray, fft.fft(np.r_[q, 0j, q[:0:-1].conj()])).real[::2]
        pos, neg = indices - self.center, -indices - self.center
        half = spectrum.size // 2
        main = np.where(np.abs(pos) < half, spectrum[pos % spectrum.size], 0.0)
        image = np.where(np.abs(neg) < half, spectrum[neg % spectrum.size], 0.0)
        return 0.5 * s.atom_hop * np.maximum(main + image, 0.0)


def atom(spec: Spectrum, rotor: int, order: int) -> LagAtom:
    """Integrate the supplied trajectory across each taper before applying OU.

    Heterodyning to an integer FFT bin permits an inexpensive envelope FFT
    without quantizing the true carrier. Linear (not circular) autocorrelation
    at 2N yields the exact deterministic-drift expectation on this lag grid.
    """
    peak = float(order * spec.speed[rotor])
    center = int(round(peak * spec.n / spec.front.sr))
    phase = order * spec.phase[rotor]
    n_env = phase.shape[-1]
    slope = np.arange(n_env) * (center / n_env)
    w = hann_window(n_env)
    z = (w * np.exp(2j * np.pi * (phase - slope))).astype(np.complex64)
    zf = cast(np.ndarray, fft.fft(z, n=2 * n_env, axis=-1))
    ps = np.mean(zf.real**2 + zf.imag**2, axis=0, dtype=np.float64)
    ac = fft.ifft(ps)[:n_env] / np.dot(w, w)
    return LagAtom(spec, rotor, order, peak, center, ac)


def _short_n(sr: int) -> int:
    return max(16, 16 * round(SHORT_N * sr / (16 * SR)))


def fit_groups(n_samples: int, sr: int = SR) -> list[tuple[int, int]]:
    short = _short_n(sr)
    if n_samples < round(MIN_SUPPORT_S * sr):
        raise ValueError(f"fit support under {MIN_SUPPORT_S:g} s")
    hops = n_samples // short
    if hops < 4:
        # A ~0.5 s excerpt still allows four equally sized sub-windows.
        return [(0, n_samples // 4 * 4)]
    count = max(1, round(hops / LONG_TARGET_HOPS))
    edges = np.arange(count + 1) * hops // count * short
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def _spectrum(
    take: Take, start: int, stop: int, arm: str, k_max: int, front: FrontEnd | None = None
) -> Spectrum:
    front = _front_end([take]) if front is None else front
    sr = front.sr
    length = stop - start
    short = _short_n(sr)
    n = length if arm == "long" else length // 4 if length < 4 * short else short
    n_frames = length // n
    w = hann_window(n)
    x = take.audio[:, start:stop].reshape(take.audio.shape[0], n_frames, n) * w
    f = fft.rfftfreq(n, 1 / sr)
    keep = np.flatnonzero((f >= front.band[0]) & (f <= front.band[1]))
    z = cast(np.ndarray, fft.rfft(x, axis=-1))[..., keep]
    y = np.ascontiguousarray(np.mean(z.real**2 + z.imag**2, axis=1).T / np.dot(w, w))
    # Lower local quantile rescaled for a flat Gaussian PSD averaged over
    # independent tapers. Used only to initialize/evidence-screen the full fit.
    q = 0.28
    size = 2 * int(round(55 * n / sr)) + 1
    base = percentile_filter(y, 100 * q, size=(size, 1), mode="nearest")
    base = np.maximum(base / (gammaincinv(n_frames, q) / n_frames), TINY)
    rates = take.rates[:, start:stop].reshape(take.rates.shape[0], n_frames, n)
    w2 = w**2 / np.dot(w, w)
    speed = np.mean(rates @ w2, axis=1)
    ls = np.log(rates / AMP_RPS_REF)
    log_speed = np.mean(ls @ w2, axis=1)
    log_var = np.mean((ls - log_speed[:, None, None]) ** 2 @ w2, axis=1)
    # Detrending keeps the line envelope narrow. Oversample its fastest
    # deterministic residual plus the retained pedestal; at least 1 kHz.
    excursion = np.max(np.abs(rates - speed[:, None, None])) * k_max
    hop = next(
        h
        for h in (16, 8, 4, 2, 1)
        if n % h == 0 and (sr / (2 * h) > 1.4 * excursion + 240 or h == 1)
    )
    phase = cumulative_trapezoid(rates, dx=1 / sr, axis=-1, initial=0)
    return Spectrum(
        take,
        start,
        stop,
        n,
        n_frames,
        f[keep],
        keep,
        y,
        base,
        speed,
        log_speed,
        log_var,
        rates[..., ::hop].copy(),
        phase[..., ::hop].copy(),
        hop,
        k_max,
        front,
    )


def _shared_signatures(
    takes: list[Take], front: FrontEnd
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    """Arm-independent 1.024 s dechirped mic magnitudes for label alignment only."""
    sr = front.sr
    n = 8 * _short_n(sr)
    w = hann_window(n)
    t = np.arange(n) / sr
    side = np.exp(2j * np.pi * 8 * t)
    orders = np.arange(1, 45)
    samples: dict[str, dict[tuple[int, int], list[np.ndarray]]] = {t.key: {} for t in takes}
    for take in takes:
        dest = samples[take.key]
        for start in range(0, take.audio.shape[-1] - n + 1, n):
            rates = take.rates[:, start : start + n]
            x = take.audio[:, start : start + n] * w
            phase = cumulative_trapezoid(rates, dx=1 / sr, axis=-1, initial=0)
            slow = rates[:, :: max(1, round(128 * sr / SR))]
            for r in range(rates.shape[0]):
                at = orders[:, None] * slow[r]
                clear = (at.min(axis=1) > front.band[0] + 8) & (at.max(axis=1) < front.band[1] - 8)
                for other in range(rates.shape[0]):
                    if other == r:
                        continue
                    multiple = np.maximum(1, np.rint(at / slow[other]))
                    clear &= np.min(np.abs(at - multiple * slow[other]), axis=1) > 11
                for k in orders[clear]:
                    wave = np.exp(-2j * np.pi * k * phase[r])
                    signal = np.abs(x @ wave) ** 2
                    noise = (
                        np.abs(x @ (wave * side)) ** 2 + np.abs(x @ (wave * side.conj())) ** 2
                    ) / 2
                    if np.median(signal) > 5 * max(np.median(noise), TINY):
                        db = np.log(np.maximum(signal - noise, np.median(signal) * 0.025)) / TO_NP
                        dest.setdefault((r, int(k)), []).append(db - db.mean())
    return {
        key: {rk: np.median(obs, axis=0) for rk, obs in bank.items() if len(obs) >= 2}
        for key, bank in samples.items()
    }


def align_families(
    takes: list[Take],
    front: FrontEnd,
    *,
    isolated_label: str | None,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    n_rotors, n_mics = takes[0].rates.shape[0], takes[0].audio.shape[0]
    rank = list(range(n_rotors))
    keys = tuple(dict.fromkeys(t.key for t in takes))
    if n_rotors == 1:
        if isolated_label is not None:
            return dict.fromkeys(keys, rank), {
                "method": "same sole active physical rotor in the fit manifest",
                "rotor": isolated_label,
            }
        return dict.fromkeys(keys, rank), {
            "method": "one effective aggregate track; motor identities unresolved"
        }
    if any("rotor_rows" in t.source for t in takes):
        rows: dict[str, list[int]] = {}
        for t in takes:
            mapping = t.source.get("rotor_rows")
            if (
                mapping is None
                or sorted(mapping) != rank
                or rows.setdefault(t.key, mapping) != mapping
            ):
                raise ValueError(
                    "explicit rotor_rows must be one consistent permutation per fit key"
                )
        return rows, {"method": "explicit fit-manifest row permutations"}
    if n_mics == 1:
        return dict.fromkeys(keys, rank), {
            "method": "staged row order; mono cannot identify a relative-array signature"
        }
    signatures = _shared_signatures(takes, front)
    # A weak cross-key match retains staged order, not physical motor IDs.
    anchor = max(keys, key=lambda key: len(signatures[key]))
    rows = {anchor: rank}
    diagnostics: dict[str, Any] = {
        "anchor": anchor,
        "method": "training-only relative mic dB of isolated matched dechirped shaft orders",
    }
    for key in keys:
        if key == anchor:
            continue
        count = np.zeros((n_rotors, n_rotors), dtype=int)
        cost = np.full(count.shape, 9.0)
        for a, b in itertools.product(range(n_rotors), repeat=2):
            ds = []
            for k in range(1, 45):
                x, y = signatures[anchor].get((a, k)), signatures[key].get((b, k))
                if x is not None and y is not None:
                    ds.append(np.median(np.abs(x - y)))
            count[a, b] = len(ds)
            if ds:
                cost[a, b] = float(np.median(ds)) + 3 / math.sqrt(len(ds))
        r = np.arange(n_rotors)
        ranked = sorted(
            (float(cost[r, p].mean()), [int(i) for i in p]) for p in itertools.permutations(r)
        )
        gain = ranked[1][0] - ranked[0][0]
        take_match = bool(np.all(count[r, ranked[0][1]] >= 3) and gain > 0.25)
        rows[key] = ranked[0][1] if take_match else rank
        diagnostics[key] = dict(
            accepted_signature_match=take_match,
            best_vs_second_db=gain,
            unconstrained_best=ranked[0][1],
            matched_order_counts=count.tolist(),
            cost_db=cost.tolist(),
            rank_fallback=not take_match,
        )
    return rows, diagnostics


def _core_radius(spec: Spectrum, r: int, k: int) -> float:
    return 2.0 * spec.front.sr / spec.n + k * np.max(np.abs(spec.rates[r] - spec.speed[r]))


def _nearest_spacing(freq: np.ndarray) -> np.ndarray:
    order = np.argsort(freq)
    gaps = np.diff(freq[order])
    spacing = np.empty_like(freq)
    spacing[order] = np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])
    return spacing


def _fit_dynamics(specs: list[Spectrum]) -> tuple[Dynamics, dict[str, Any]]:
    """Profile core + shoulder Whittle on strong, spectrally isolated witnesses."""
    start = Dynamics(SIGMA_PRIOR, np.ones(DYN_EDGES.size))
    chosen = []
    for s in specs:
        rr, kk = np.indices((s.speed.size, s.k_max))
        centers = ((kk + 1) * s.speed[rr]).ravel()
        spacing = _nearest_spacing(centers)
        for lo, hi in zip(DYN_EDGES, np.r_[DYN_EDGES[1:], s.k_max + 1], strict=True):
            candidates = []
            for idx in np.flatnonzero((kk.ravel() + 1 >= lo) & (kk.ravel() + 1 < hi)):
                r, k, f = int(rr.flat[idx]), int(kk.flat[idx]) + 1, centers[idx]
                core = _core_radius(s, r, k)
                distance = spacing[idx]
                if (
                    f - core < s.front.band[0]
                    or f + core > s.front.band[1]
                    or distance <= 1.7 * core
                ):
                    continue
                radius = min(50.0, 0.49 * distance)
                if radius < max(core, 10.0):
                    continue
                window = np.flatnonzero(np.abs(s.f - f) <= radius)
                if not window.size:
                    continue
                ratio = s.y[window] / s.base[window]
                # Use median mic evidence even if one capsule is quiet.
                prominence = float(np.max(np.median(ratio, axis=1)))
                if prominence >= (7.0 if s.n_frames == 1 else 3.0):
                    candidates.append((prominence, r, k, window))
            for _, r, k, w in sorted(candidates, key=lambda x: -x[0])[:2]:
                chosen.append((atom(s, r, k), w))
    counts = np.bincount(
        [int(np.searchsorted(DYN_EDGES, a.order, side="right") - 1) for a, _ in chosen],
        minlength=DYN_EDGES.size,
    )
    if not chosen:
        return start, dict(
            witness_counts=counts.tolist(),
            shaft_status="held: no isolated line witnesses",
            phase_status=["held: no isolated line witnesses"] * DYN_EDGES.size,
        )

    def unpack(p: np.ndarray) -> Dynamics:
        return Dynamics(float(np.exp(p[0])), np.exp(p[1:]))

    def loss(p: np.ndarray) -> float:
        dyn = unpack(p)
        score = 0.0
        for a, w in chosen:
            s = a.spec
            h = a.values(dyn, s.fft_indices[w])[:, None]
            y, b = s.y[w], s.base[w]
            # Quasi-Newton profiling of one positive local line power per mic.
            # Optimize the actual narrow-band expectation at each dynamics trial.
            amp = np.maximum(np.sum(y - b, axis=0) / max(h.sum(), TINY), TINY)
            for _ in range(5):
                mu = b + amp * h
                g = np.sum(h * (mu - y) / mu**2, axis=0)
                fisher = np.sum((h / mu) ** 2, axis=0)
                amp = np.maximum(
                    amp - np.clip(g / np.maximum(fisher, TINY), -3 * amp, 0.8 * amp), TINY
                )
            mu = b + amp * h
            score += float(np.mean(np.log(mu / b) + y / mu - y / b))
        return score + 0.15 * (p[0] - np.log(SIGMA_PRIOR)) ** 2 + 0.08 * np.sum(p[1:] ** 2)

    x0 = np.r_[np.log(SIGMA_PRIOR), np.zeros(DYN_EDGES.size)]
    bounds = [(math.log(0.035), math.log(5.0))] + [
        (math.log(0.015), math.log(prior.PHASE_SIGMA2_MAX)) if n >= 5 else (0.0, 0.0)
        for n in counts
    ]
    result = minimize(
        loss, x0, bounds=bounds, method="L-BFGS-B", options={"maxiter": 24, "ftol": 1e-6}
    )
    p = result.x.copy()
    base_score = loss(x0)
    fitted_score = float(result.fun)
    deltas = []
    statuses = []
    for j in range(p.size):
        held = p.copy()
        held[j] = x0[j]
        improvement = float(loss(held) - fitted_score)
        deltas.append(improvement)
        # Small changes on a composite, line-balanced score are not evidence
        # for allocating independent covariance factors.
        threshold = 0.012 * (len(chosen) if j == 0 else max(1, counts[j - 1]))
        if bounds[j][0] == bounds[j][1] or improvement < threshold:
            p[j] = x0[j]
            statuses.append("held: insufficient conditional Whittle contrast")
        else:
            at_bound = abs(p[j] - bounds[j][0]) < 1e-4 or abs(p[j] - bounds[j][1]) < 1e-4
            statuses.append(
                "fitted: boundary-limited effective width"
                if at_bound
                else "fitted: conditional effective width"
            )
    if any(x.startswith("held") for x in statuses) and any(
        x.startswith("fitted") for x in statuses
    ):
        kept = [
            b if state.startswith("fitted") else (float(v), float(v))
            for b, state, v in zip(bounds, statuses, x0, strict=True)
        ]
        result = minimize(
            loss, p, bounds=kept, method="L-BFGS-B", options={"maxiter": 24, "ftol": 1e-6}
        )
        p = result.x
    return unpack(p), dict(
        witness_counts=counts.tolist(),
        shaft_status=statuses[0],
        phase_status=statuses[1:],
        tested_conditional_deltas=deltas,
        penalized_score_prior=base_score,
        penalized_score_final=float(loss(p)),
        selected_lines=len(chosen),
        optimizer_message=str(result.message),
        phase_order_group_edges=DYN_EDGES.tolist(),
    )


@dataclass
class Group:
    spec: Spectrum
    line: sparse.csr_matrix
    line_hz: np.ndarray
    pilot: np.ndarray  # (R*K,M), net line power from local core
    evidence: np.ndarray  # (R*K,), local prominence and isolation gate
    floor_interpolation: sparse.csr_matrix
    line_gain: np.ndarray | None = None
    broad_gain: np.ndarray | None = None


def _group(s: Spectrum, dyn: Dynamics) -> Group:
    cols, rows, data = [], [], []
    nk = s.speed.size * s.k_max
    freqs = (s.speed[:, None] * (np.arange(s.k_max) + 1)).ravel()
    spacing = _nearest_spacing(freqs)
    pilot = np.full((nk, s.y.shape[1]), np.nan)
    evidence = np.zeros(nk, dtype=bool)
    for j, f in enumerate(freqs):
        r, k0 = divmod(j, s.k_max)
        order = k0 + 1
        core = _core_radius(s, r, order)
        # Outside these bands the fit carries no direct constraint. Analytic
        # OU tails are truncated locally, with retained mass recorded below.
        if f - core - 110 > s.front.band[1] or f + core + 110 < s.front.band[0]:
            continue
        radius = min(0.40 * s.front.sr / s.atom_hop, core + 105.0)
        lo, hi = np.searchsorted(s.f, [f - radius, f + radius])
        i = np.arange(lo, hi)
        if not i.size:
            continue
        h = atom(s, r, order).values(dyn, s.fft_indices[i])
        strong = h > max(1e-7, 5e-6 * np.max(h))
        rows.append(i[strong])
        cols.append(np.full(np.count_nonzero(strong), j, dtype=np.int32))
        data.append(h[strong].astype(np.float32))
        # Tests use intermediate power / background (not just a peak bin) and
        # reserve line-level evidence for relatively isolated atom cores.
        d = spacing[j]
        central = (np.abs(s.f[i] - f) <= min(d * 0.45, core + 6.0)) & (h >= np.max(h) * 0.03)
        if d <= max(4.0, 1.2 * core) or np.sum(h[central]) < 0.12 * s.n:
            continue
        band_y, band_b = s.y[i[central]], s.base[i[central]]
        over = band_y.sum(axis=0) / band_b.sum(axis=0)
        if np.median(over) >= (2.5 if s.n_frames == 1 else 1.65):
            net = (band_y - band_b).sum(axis=0) / h[central].sum()
            pilot[j] = np.maximum(net, max(TINY, np.median(net) * 0.025))
            evidence[j] = True
    shape = (s.f.size, nk)
    line = (
        sparse.csr_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=shape,
            dtype=np.float32,
        )
        if data
        else sparse.csr_matrix(shape, dtype=np.float32)
    )
    floor_interp = sparse.csr_matrix(floor_geometry(s.f, s.front.ctrl_hz)[0])
    return Group(s, line, freqs, pilot, evidence, floor_interp)


def _fit_eq(groups: list[Group]) -> tuple[np.ndarray, np.ndarray]:
    """Penalized, mic-centered pair EQ from isolated line energy contrasts."""
    spec = groups[0].spec
    n_rotors, n_mics = spec.speed.size, spec.y.shape[1]
    knots = spec.front.eq_hz
    eye = np.eye(knots.size)
    result = np.zeros((n_rotors, n_mics, knots.size))
    support = np.zeros((n_rotors, knots.size))
    smooth = np.diff(eye, n=2, axis=0)
    reg = 2.5 * (smooth.T @ smooth) + 0.6 * eye
    for r in range(n_rotors):
        f, db = [], []
        for g in groups:
            idx = (
                np.flatnonzero(g.evidence[r * g.spec.k_max : (r + 1) * g.spec.k_max])
                + r * g.spec.k_max
            )
            f.extend(g.line_hz[idx])
            p = np.log(np.maximum(g.pilot[idx], TINY)) / TO_NP
            db.extend(p - p.mean(axis=1, keepdims=True))
        if not f:
            continue
        a = interp_matrix(np.asarray(f), knots)
        db = np.asarray(db)
        support[r] = a.sum(axis=0)
        for m in range(n_mics):
            w = np.ones(len(f))
            for _ in range(5):
                fit = np.linalg.solve(a.T @ (w[:, None] * a) + reg, a.T @ (w * db[:, m]))
                w = np.minimum(1.0, 3.0 / np.maximum(np.abs(db[:, m] - a @ fit), 1e-6))
            result[r, m] = fit
        result[r] -= result[r].mean(axis=0)
    return result, support


def _prepare_likelihood(groups: list[Group], eq: np.ndarray) -> None:
    for g in groups:
        k = g.spec.k_max
        knots = g.spec.front.eq_hz
        g.line_gain = np.exp(
            TO_NP
            * np.concatenate(
                [
                    (eq[r] @ interp_matrix(g.line_hz[r * k : (r + 1) * k], knots).T).T
                    for r in range(eq.shape[0])
                ]
            )
        )
        g.broad_gain = np.exp(TO_NP * (eq @ interp_matrix(g.spec.f, knots).T).transpose(0, 2, 1))


def _band_power(
    g: Group, floor_edges: np.ndarray, order_ranges: tuple[tuple[int, int], ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Independent training-only response summaries in Hz and in shaft orders.

    The continuum mask excludes every modeled carrier core, visible or not.
    The line bands use summed excess power in disjoint complete order cores,
    allowing inter-rotor collisions *within* a band, not leakage across bands.
    """
    s = g.spec
    k = s.k_max
    orders = np.tile(np.arange(1, k + 1), s.speed.size)
    excursion = np.max(np.abs(s.rates - s.speed[:, None, None]), axis=(1, 2))
    radius = 2 * s.front.sr / s.n + 5 + orders * np.repeat(excursion, k)
    starts = np.searchsorted(s.f, g.line_hz - radius)
    stops = np.searchsorted(s.f, g.line_hz + radius, side="right")

    def mask(idx: np.ndarray) -> np.ndarray:
        d = np.bincount(starts[idx], minlength=s.f.size + 1) - np.bincount(
            stops[idx], minlength=s.f.size + 1
        )
        return np.cumsum(d[:-1]) > 0

    off_line = ~mask(np.ones(g.line_hz.size, dtype=bool))
    b = np.full(floor_edges.size - 1, np.nan)
    edges = np.searchsorted(s.f, floor_edges)
    for j, (a, z) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        bins = np.flatnonzero(off_line[a:z]) + a
        if bins.size >= max(8, 0.10 * (z - a)):
            # The gamma correction is constant within an arm apart from the
            # sub-window count; retain equal microphone dB weight.
            power = np.median(s.y[bins], axis=0) / (gammaincinv(s.n_frames, 0.5) / s.n_frames)
            b[j] = np.mean(np.log(np.maximum(power, TINY)))

    a = np.full(len(order_ranges), np.nan)
    for j, (lo, hi) in enumerate(order_ranges):
        in_band = (orders >= lo) & (orders <= hi)
        if (
            k < hi
            or np.any(g.line_hz[in_band] - radius[in_band] < s.front.band[0])
            or np.any(g.line_hz[in_band] + radius[in_band] > s.front.band[1])
        ):
            continue
        bins = mask(in_band) & ~mask(~in_band)
        if not bins.any() or np.any(
            np.asarray(g.line[bins][:, in_band].sum(axis=0)).ravel() < 0.27 * s.n
        ):
            continue  # need >=54% of the real line's one-sided mass for every member
        bg = s.base[bins].sum(axis=0)
        excess = s.y[bins].sum(axis=0) - bg
        if np.median(excess / bg) > 0.8:
            a[j] = np.log(np.median(excess) * 2 / s.n)
    return b, a


def _setting_median(x: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    out = np.full((len(masks), x.shape[1]), np.nan)
    for j, mask in enumerate(masks):
        values = x[mask]
        valid = np.any(np.isfinite(values), axis=0)
        out[j, valid] = np.nanmedian(values[:, valid], axis=0)
    return out


def _speed_laws(
    groups: list[Group],
    settings: tuple[str, ...],
    by_setting: list[np.ndarray],
    repeats: np.ndarray,
    *,
    avq: bool,
    row_match: bool,
    aggregate: bool,
) -> tuple[tuple[float, float], bool, bool, tuple[float, float, float], dict[str, Any]]:
    """Gate each fitted law only on training contrasts between comparable settings."""
    front = groups[0].spec.front
    rates = np.stack([g.spec.speed for g in groups])
    std = np.sqrt(np.stack([g.spec.log_speed_var for g in groups]))
    lr = np.log(rates)
    med = _setting_median(lr, by_setting)
    lo = _setting_median(lr - 1.645 * std, by_setting)
    hi = _setting_median(lr + 1.645 * std, by_setting)
    # The joint ratio is max arithmetic rotor mean / min arithmetic rotor
    # mean of the per-setting medians; never a ratio across channels or drift.
    mean_lr = np.log(np.exp(med).mean(axis=1))
    mean_ratio = float(np.exp(np.ptp(mean_lr)))
    across = np.exp(np.ptp(med, axis=0))
    comparability = {
        s: all(
            groups[i].spec.take.source.get("speed_setting_comparable") is True
            for i in np.flatnonzero(mask)
        )
        for s, mask in zip(settings, by_setting, strict=True)
    }
    comparable = avq or (not aggregate and all(comparability.values()))
    pair_masks = np.zeros(repeats.shape[1], dtype=bool)
    pairs = []
    if comparable:
        by_speed = np.argsort(mean_lr)
        for i, j in itertools.combinations(by_speed, 2):
            delta = med[j] - med[i]
            separate = ((hi[i] < lo[j]) | (hi[j] < lo[i])) & (np.abs(delta) >= math.log(1.12))
            pair_masks |= repeats[i] & repeats[j] & np.repeat(separate, groups[0].spec.k_max)
            if (
                mean_lr[j] - mean_lr[i] >= math.log(1.12)
                and np.exp(hi[i]).mean() < np.exp(lo[j]).mean()
            ):
                pairs.append((int(i), int(j)))
    family_matches = int(pair_masks.sum())
    audit = dict(
        speed_ratio_by_family=across.tolist(),
        joint_mean_speed_ratio=mean_ratio,
        setting_median_speed_rps=dict(zip(settings, np.exp(med).tolist(), strict=True)),
        setting_typical_guard_rps=dict(
            zip(settings, np.stack((np.exp(lo), np.exp(hi)), axis=1).tolist(), strict=True)
        ),
        speed_setting_comparable=comparability,
        row_identity_sufficient_for_matched_order_law=row_match,
        lines_observed_in_two_settings=int(np.count_nonzero(repeats.sum(axis=0) >= 2)),
        line_witnesses_at_distinct_speeds=family_matches,
        distinct_speed_setting_pairs=[[settings[i], settings[j]] for i, j in pairs],
        interpretation="empirical in the fitted geometry only; thermal/voltage/controller drift and absolute SPL not independently identified",
    )
    if avq:
        # Preserve the fixed pilot protocol and its already-published baseline.
        ls = _setting_median(np.stack([g.spec.log_speed for g in groups]), by_setting)
        ratio = float(np.exp(np.ptp(ls.mean(axis=1))))
        aero_free = (
            audit["lines_observed_in_two_settings"] >= 12
            and np.median(np.exp(np.ptp(ls, axis=0))) >= 1.12
        )
        audit["speed_law_protocol"] = "legacy AVQ-S1 pilot gates"
        return (
            (0.0, 12.0) if aero_free else (prior.ALPHA_AERO[0], prior.ALPHA_AERO[0]),
            ratio >= 1.12,
            ratio >= 1.20,
            (prior.ALPHA_AERO[0], prior.B0[0], prior.B1[0]),
            audit,
        )

    aero_bounds = (0.0, 12.0) if row_match and family_matches >= 12 else (0.0, 0.0)
    aero_method = (
        "repeated isolated order power at distinct speeds"
        if aero_bounds[1]
        else "no independent line-power contrast"
    )
    audit["speed_law_protocol"] = (
        "fit-only comparability and independent harmonic/continuum contrast gates"
    )
    if not pairs:
        audit["aero_method"] = aero_method
        return (
            aero_bounds,
            False,
            False,
            (min(prior.ALPHA_AERO[0], aero_bounds[1]), 0.0, 0.0),
            audit,
        )

    freq_edges = np.geomspace(max(front.band[0], min(80.0, front.band[1] / 2)), front.band[1], 13)
    order_ranges = ((1, 4), (5, 8), (9, 16), (17, 24), (25, 40))
    floor, line = map(
        np.stack, zip(*[_band_power(g, freq_edges, order_ranges) for g in groups], strict=True)
    )
    floor, line = _setting_median(floor, by_setting), _setting_median(line, by_setting)
    octave = np.log2(np.sqrt(freq_edges[:-1] * freq_edges[1:]) / FLOOR_EXP_REF_HZ)
    floor_slopes, line_slopes, tilts = [], [], []
    for i, j in pairs:
        d = mean_lr[j] - mean_lr[i]
        slope = (floor[j] - floor[i]) / d
        floor_slopes.append(slope)
        line_slopes.append(
            (line[j] - line[i]) / d if d >= math.log(1.20) else np.full(len(order_ranges), np.nan)
        )
        good = np.isfinite(slope)
        if good.sum() >= 4 and np.ptp(octave[good]) >= 2.0 and d >= math.log(1.20):
            x, y = octave[good], slope[good]
            # Robust bin-pair tilt; only well separated octave coordinates.
            valid = np.triu(np.abs(x[:, None] - x) >= 1.0, k=1)
            tilts.append(
                float(
                    np.median((y[None, :] - y[:, None])[valid] / (x[None, :] - x[:, None])[valid])
                )
            )
    floor_slopes, line_slopes = np.asarray(floor_slopes), np.asarray(line_slopes)
    f_vote = _setting_median(floor_slopes, [np.ones(len(pairs), dtype=bool)])[0]
    a_vote = _setting_median(line_slopes, [np.ones(len(pairs), dtype=bool)])[0]
    on, a_on = np.isfinite(f_vote), np.isfinite(a_vote)
    floor_free = bool(
        on.sum() >= 3
        and np.ptp(octave[on]) >= 1.0
        and np.median(f_vote[on]) >= 0.75
        and np.mean(f_vote[on] > 0) >= 2 / 3
    )
    tilt_free = bool(
        floor_free
        and tilts
        and abs(np.median(tilts)) >= 0.5
        and np.mean(np.sign(tilts) == np.sign(np.median(tilts))) >= 2 / 3
    )
    if (
        not aero_bounds[1]
        and a_on.sum() >= 2
        and 1.0 <= np.median(a_vote[a_on]) <= 12.0
        and np.ptp(a_vote[a_on]) <= 4.0
    ):
        # Do not unpin a fully unconstrained optimizer from pooled bands.
        center = float(np.median(a_vote[a_on]))
        aero_bounds = max(0.0, center - 2.5), min(12.0, center + 2.5)
        aero_method = "training-only summed order-band excess; common slope bounded to pooled estimate ±2.5 and [0,12]"
    a0 = float(np.clip(prior.ALPHA_AERO[0], *aero_bounds))
    b0 = float(np.clip(np.median(f_vote[on]), 0.0, 12.0)) if floor_free else 0.0
    audit.update(
        aero_method=aero_method,
        order_ranges=order_ranges,
        floor_band_edges_hz=freq_edges.tolist(),
        floor_band_power_slopes=[float(v) if np.isfinite(v) else None for v in f_vote],
        summed_order_band_excess_slopes=[float(v) if np.isfinite(v) else None for v in a_vote],
        floor_band_tilt_pair_estimates=tilts,
        floor_gate=">=3 off-core bands spanning >=1 octave, median slope >=0.75, >=2/3 positive",
        floor_tilt_gate=">=20% speed separation, >=4 off-core bands across >=2 octaves, |tilt| >=0.5 and >=2/3 sign agreement",
    )
    return aero_bounds, floor_free, tilt_free, (a0, b0, 0.0), audit


def _fit_spectrum(
    groups: list[Group],
    blades: int,
    *,
    avq: bool,
    row_match: bool,
    aggregate: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    """Joint composite Whittle with analytic derivatives."""
    first = groups[0].spec
    k, n_rotors = first.k_max, first.speed.size
    front = first.front
    ctrl = front.ctrl_hz
    nk, q = n_rotors * k, ctrl.size
    edge_ln = np.log2(np.array(front.band) / FLOOR_EXP_REF_HZ)
    settings = tuple(dict.fromkeys(g.spec.take.setting for g in groups))
    by_setting = [np.array([g.spec.take.setting == s for g in groups]) for s in settings]
    evidence = np.stack([g.evidence for g in groups])
    repeats = np.stack([np.any(evidence[in_setting], axis=0) for in_setting in by_setting])
    aero_bounds, b0_free, b1_free, (a0, b0_prior, b1_prior), speed_audit = _speed_laws(
        groups, settings, by_setting, repeats, avq=avq, row_match=row_match, aggregate=aggregate
    )
    if avq:
        b1_prior = min(b1_prior, -b0_prior / edge_ln[0] - 1e-3)
    bedge = b0_prior + b1_prior * edge_ln
    init_floor = []
    pilot_profs = []
    for g in groups:
        s = g.spec
        assert g.broad_gain is not None  # set by _prepare_likelihood
        octaves = np.log2(s.f / FLOOR_EXP_REF_HZ)
        b = b0_prior + b1_prior * octaves
        sf = np.exp(s.log_speed[:, None] * b + 0.5 * s.log_speed_var[:, None] * b**2)
        floor = np.median(
            g.spec.base / (np.einsum("rfm,rf->fm", g.broad_gain, sf) + STATIC_FLOOR), axis=1
        )
        init_floor.append(np.interp(ctrl, s.f, np.log(np.maximum(floor, TINY))))
        # Project line evidence to the renderer's mic-neutral reference power.
        p = np.median(g.pilot / g.line_gain, axis=1)
        pilot_profs.append(np.log(p) - np.repeat(a0 * s.log_speed, k))
    phi = np.median(init_floor, axis=0)
    pilots = np.asarray(pilot_profs)
    count = evidence.sum(axis=0)
    p0 = np.empty(nk)
    has = count > 0
    p0[has] = np.nanmedian(pilots[:, has], axis=0)
    order = np.tile(np.arange(1, k + 1), n_rotors)
    f0 = order * AMP_RPS_REF
    base_ln = np.interp(np.log(f0), np.log(ctrl), phi)
    # An order without isolated evidence retains a conservative, explicitly
    # prior-dominated start, comparable to v4's floor-relative level prior.
    # The summed model can nevertheless raise it if overlap is identifiable.
    off_bpf = order[~has] % blades != 0
    p0[~has] = (
        base_ln[~has] + TO_NP * (prior.C4_OFFSET_DB - 15 - 7 * off_bpf) - np.log(front.sr / 10)
    )
    p0 = np.clip(p0, np.log(1e-16), np.log(1.0))
    init = np.r_[p0, phi, a0, bedge]
    weights = np.array([g.spec.stop - g.spec.start for g in groups], dtype=float)
    for in_setting in by_setting:
        weights[in_setting] /= len(settings) * np.sum(weights[in_setting])
    # Weakly observed line levels cannot trade arbitrarily in dense collisions.
    p_ridge = np.where(has, 8e-6, 4e-5)
    anchor_levels = p0.copy()
    rough = np.diff(np.eye(q), n=2, axis=0)
    denom = edge_ln[1] - edge_ln[0]
    basis = []
    for g in groups:
        t = (np.log2(g.spec.f / FLOOR_EXP_REF_HZ) - edge_ln[0]) / denom
        basis.append(np.stack([1 - t, t], axis=1))

    def objective(x: np.ndarray, *, values: bool = False) -> Any:
        levels, floor_ctrl, a, edge = x[:nk], x[nk : nk + q], x[-3], x[-2:]
        delta = levels - anchor_levels
        curve = rough @ floor_ctrl
        score = float(np.dot(p_ridge, delta**2) + 2e-4 * np.dot(curve, curve))
        db = edge - bedge
        score += float(0.001 * (a - a0) ** 2 + 0.0006 * np.dot(db, db))
        grad = np.r_[2 * p_ridge * delta, 4e-4 * (rough.T @ curve), 0.002 * (a - a0), 0.0012 * db]
        rows = []
        for g, w, d in zip(groups, weights, basis, strict=True):
            s = g.spec
            assert g.broad_gain is not None  # set by _prepare_likelihood
            a_deriv = np.repeat(s.log_speed + a * s.log_speed_var, k)
            b = d @ edge
            # Integrate speed-law gains over each analysis group to second
            # order in log-speed (exact for constant speed / zero variance).
            phat = np.exp(levels + np.repeat(a * s.log_speed + 0.5 * a * a * s.log_speed_var, k))
            micp = phat[:, None] * g.line_gain
            lines = g.line @ micp
            fs = np.exp(g.floor_interpolation @ floor_ctrl)
            sf = np.exp(s.log_speed[:, None] * b + 0.5 * s.log_speed_var[:, None] * b * b)
            broad = fs[:, None] * (np.einsum("rfm,rf->fm", g.broad_gain, sf) + STATIC_FLOOR)
            mu = lines + broad
            nll = np.log(mu) + s.y / mu
            score += w * float(nll.mean())
            if values:
                # Whittle deviance uses the saturated mean y; raw NLL carries
                # absolute recording scale and the baseline is floor-only.
                rows.append(
                    dict(
                        id=s.take.source.get("id"),
                        key=s.take.key,
                        setting=s.take.setting,
                        start_s=float(s.take.source["start_s"]) + s.start / front.sr,
                        end_s=float(s.take.source["start_s"]) + s.stop / front.sr,
                        window_s=s.n / front.sr,
                        n_periodograms=s.n_frames,
                        cells=int(mu.size),
                        mean_speed_rps=s.speed.tolist(),
                        span_rps=np.ptp(s.rates, axis=(1, 2)).tolist(),
                        nll_per_cell=float(nll.mean()),
                        deviance_per_cell=float((nll - np.log(np.maximum(s.y, TINY)) - 1).mean()),
                        floor_only_nll_per_cell=float(np.mean(np.log(broad) + s.y / broad)),
                        measured_total_variance=np.sum(s.y, axis=0).__mul__(2.0 / s.n).tolist(),
                        modeled_total_variance=np.sum(mu, axis=0).__mul__(2.0 / s.n).tolist(),
                    )
                )
                continue
            dmu = (w / mu.size) * (1 - s.y / mu) / mu
            dline = np.sum((g.line.T @ dmu) * micp, axis=1)
            grad[:nk] += dline
            grad[-3] += np.dot(dline, a_deriv)
            grad[nk : nk + q] += g.floor_interpolation.T @ np.sum(dmu * broad, axis=1)
            dbroad = np.einsum(
                "rfm,rf->fm",
                g.broad_gain,
                sf * (s.log_speed[:, None] + s.log_speed_var[:, None] * b),
            )
            grad[-2:] += d.T @ np.sum(dmu * (fs[:, None] * dbroad), axis=1)
        return (score, rows) if values else (score, grad)

    if b0_free and b1_free:
        free_b = [(0.0, 14.0), (0.0, 14.0)]
    elif b0_free:
        # Tie the two edge coordinates so the prior frequency slope stays put.
        free_b = [(0.0, 12.0), (0.0, 0.0)]
    else:
        free_b = [(float(e), float(e)) for e in bedge]
    bounds = [(math.log(1e-17), math.log(2.0))] * nk + [(math.log(1e-18), math.log(2.0))] * q
    bounds += [aero_bounds] + free_b

    def edge_adapter(x: np.ndarray) -> np.ndarray:
        if not (b0_free and not b1_free):
            return x
        y = x.copy()
        y[-1] = y[-2] + bedge[1] - bedge[0]
        return y

    def fun(x: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = objective(edge_adapter(x))
        if b0_free and not b1_free:
            grad[-2] += grad[-1]
            grad[-1] = 0.0
        return value, grad

    initial = float(fun(init)[0])
    opt = minimize(
        fun,
        init,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options=dict(maxiter=100, maxls=30, ftol=3e-9, gtol=2e-6),
    )
    sol = edge_adapter(opt.x)
    final, rows = objective(sol, values=True)
    b1 = (sol[-1] - sol[-2]) / denom
    b0 = sol[-2] - b1 * edge_ln[0]
    line_support = np.where(repeats.sum(axis=0) >= 2, 2, np.where(has, 1, 0)).reshape(n_rotors, k)
    audit = dict(
        initial_penalized_nll=initial,
        final_penalized_nll=float(final),
        success=bool(opt.success),
        iterations=int(opt.nit),
        evaluations=int(opt.nfev),
        message=str(opt.message),
        **speed_audit,
        aero_exponent_bounds=list(aero_bounds),
        floor_endpoint_optimizer_bounds=free_b,
        aero_exponent_status=(
            "fitted: " + speed_audit.get("aero_method", "AVQ pilot")
            if aero_bounds[0] != aero_bounds[1]
            else "held: no independent line-power contrast"
        ),
        floor_b0_status="fitted: in-band off-line level response"
        if b0_free
        else "held: no independent off-line level contrast",
        floor_b1_status="fitted: in-band off-line tilt response"
        if b1_free
        else "held: no independent off-line tilt contrast",
        coefficients_at_optimizer_bounds=dict(
            aero=bool(
                aero_bounds[0] != aero_bounds[1] and np.isclose(opt.x[-3], aero_bounds).any()
            ),
            floor_edge=[
                bool(lo != hi and np.isclose(v, (lo, hi)).any())
                for v, (lo, hi) in zip(opt.x[-2:], free_b, strict=True)
            ],
        ),
        line_visibility_by_rotor_order=line_support.tolist(),
        line_visibility_codes={
            "0": "optimized, no isolated-level evidence; overlap/prior dominated",
            "1": "isolated in one setting",
            "2": "isolated in multiple settings",
        },
        line_visibility_counts=np.sum(line_support > 0, axis=1).tolist(),
        line_repeated_visibility_counts=np.sum(line_support == 2, axis=1).tolist(),
        line_systematic_upper_edge_db=(sol[:nk].reshape(n_rotors, k)[:, -1] / TO_NP).tolist(),
    )
    return (
        sol[:nk].reshape(n_rotors, k) / TO_NP,
        sol[nk : nk + q] / TO_NP,
        np.array([sol[-3], b0, b1]),
        audit,
        rows,
    )


def fit(
    takes: list[Take],
    arm: str,
    *,
    rig: str,
    blades: int,
    source_metadata: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Fit one joint rig without reading anything outside the fit supports."""
    settings = tuple(dict.fromkeys(t.setting for t in takes))
    if arm not in ("long", "short") or not settings or blades < 1:
        raise ValueError("expected long/short arm, fit supports and a positive blade count")
    n_mics, n_rotors = takes[0].audio.shape[0], takes[0].rates.shape[0]
    mics = takes[0].source.get("mics", list(range(n_mics)))
    if n_mics < 1 or n_rotors not in (1, 4) or len(mics) != n_mics:
        raise ValueError("expected at least one microphone and one or four track rows")
    for t in takes:
        if (
            t.audio.ndim != 2
            or t.audio.shape[0] != n_mics
            or t.rates.shape != (n_rotors, t.audio.shape[-1])
            or t.source.get("mics", list(range(n_mics))) != mics
        ):
            raise ValueError(
                "fit supports must share channel layout and sample-synchronous track count"
            )
    front = _front_end(takes)
    isolated_label = source_metadata.get("active_rotor_label") if n_rotors == 1 else None
    aggregate = n_rotors == 1 and isolated_label is None
    rows, assignment = align_families(takes, front, isolated_label=isolated_label)
    print(f"fit rotor mapping {rows}", flush=True)
    takes = [Take(t.source, t.audio, t.rates[rows[t.key]]) for t in takes]
    # The same order cap for both arms. Highest fitted carrier that can enter
    # the band at ANY of the fit speeds, plus one boundary line for its tail.
    min_speed = min(float(t.rates.min()) for t in takes)
    k = max(1, math.ceil(front.band[1] / min_speed))
    specs = [
        _spectrum(t, a, b, arm, k, front)
        for t in takes
        for a, b in fit_groups(t.audio.shape[-1], front.sr)
    ]
    print(
        f"{arm}: prepared {len(specs)} groups, {sum(s.n_frames for s in specs)} Hann windows, K={k}",
        flush=True,
    )
    dyn, dyn_record = _fit_dynamics(specs)
    print(
        f"{arm}: fitted effective covariance: sigma_ref={dyn.sigma_ref:.4f}, phase_var={dyn.phase_var}",
        flush=True,
    )
    groups = [_group(s, dyn) for s in specs]
    retained = np.concatenate(
        [2 / g.spec.n * np.asarray(g.line.sum(axis=0)).ravel() for g in groups]
    )
    inside = np.concatenate(
        [(g.line_hz > front.band[0] + 120) & (g.line_hz < front.band[1] - 120) for g in groups]
    )
    eq, eq_support = _fit_eq(groups)
    _prepare_likelihood(groups, eq)
    row_match = (
        isolated_label is not None
        or assignment["method"] == "explicit fit-manifest row permutations"
        or (
            "anchor" in assignment
            and all(
                assignment[key]["accepted_signature_match"]
                for key in rows
                if key != assignment["anchor"]
            )
        )
    )
    aero, floor, speed, audit, metrics = _fit_spectrum(
        groups, blades, avq=rig == "AVQ-S1", row_match=row_match, aggregate=aggregate
    )
    print(
        f"{arm}: joint fit done, NLL {audit['initial_penalized_nll']:.3f} -> {audit['final_penalized_nll']:.3f}",
        flush=True,
    )
    # V4's broadband values are periodogram variance per bin, not power/Hz.
    floor += math.log(front.render_sr / front.sr) / TO_NP
    floor_mean = float(floor.mean())
    k_vec = np.arange(1, k + 1)
    phase_var = dyn.phase_var[np.searchsorted(DYN_EDGES, k_vec, side="right") - 1]
    if aggregate:
        scope = "effective aggregate operating-point calibration only; physical rotors not resolved"
    elif isolated_label is not None:
        scope = (
            f"one active physical rotor ({isolated_label}), stationary received power at the "
            f"recorded microphones across {len(settings)} fitted settings"
        )
    elif len(settings) > 1:
        scope = f"joint empirical stationary rig across {len(settings)} settings"
    else:
        scope = "stationary operating-point calibration only"
    limitation = (
        "receiver-specific; transfer to other rotors, operating regimes or microphone arrays not established"
        if isolated_label is not None
        else "motor/geometry attribution and out-of-regime transport not established"
    )
    profile_class = f"{scope}; {limitation}"
    inventory = dict(
        profile_aero=audit["line_visibility_codes"],
        alpha_aero=audit["aero_exponent_status"],
        floor_spectrum="fitted: smooth shared per-rotor effective floor (including unresolved broadband/ambient); no independent ambient take in split",
        floor_b0=audit["floor_b0_status"],
        floor_b1=audit["floor_b1_status"],
        mic_response=(
            "mono: unity pair response in the mic-neutral gain gauge"
            if n_mics == 1
            else "robust pooled mic-relative line powers; zero mean dB per rotor/frequency; path/directivity/capsule contributions not separable"
        ),
        shaft_sigma=dyn_record["shaft_status"],
        phase_variance=dyn_record["phase_status"],
        phase_rate="held v4 phase-width median at unit variance; cannot estimate phase variance and rate independently here",
        amp_variance_rate="held v4 bench empirical prior medians; marginal PSD cannot separate amplitude and phase, and no independent amplitude-wander estimator used",
        shaft_lambda="held v4 bench median (12/s), not a measured residual bandwidth",
        shaft_a="held v4 bench median 1 (fractional residual rate scaling); no independently identified speed dependence of residual jitter",
        shaft_b="held 0 (rate fixed; no identified dependence)",
        electric_family="not enabled: overlapping shaft-order power alone does not identify electrical versus aerodynamic components",
        pole_pairs="not inferred (0 sentinel; empty motor_orders and profile_motor_db)",
        alpha_motor="held at v4 prior median; inactive without electric family",
        wind="not separately fitted; dedicated ambient/downwash component unsupported by these rotor-on train excerpts",
        static_rel="held at v4 flight floor prior median; ambient and static components not separable",
        absolute_gain="digital full-scale based (not SPL-calibrated); common rotor/mic gain gauge included in rotor profile levels",
    )
    payload = dict(
        schema=prior.FIT_SCHEMA,
        kind="bench",
        rig=rig,
        mode=f"stationary_v4_{arm}",
        n_rotors=n_rotors,
        n_mics=n_mics,
        mics=mics,
        rotor_order=(
            [isolated_label or "aggregate"]
            if n_rotors == 1
            else [f"anon_{i}" for i in range(n_rotors)]
        ),
        blades=blades,
        pole_pairs=0,
        f_ref_rev_s=AMP_RPS_REF,
        sr=front.render_sr,
        band_hz=list(front.band),
        front_end=dict(
            sr_work=WORK_RATE_HZ,
            sr_analysis=front.sr,
            analysis="periodic Hann",
            flight_reference_n_fft=SHORT_N,
        ),
        params=dict(
            profile_aero_db=aero.tolist(),
            motor_orders=[],
            profile_motor_db=[[] for _ in range(n_rotors)],
            alpha_aero=float(speed[0]),
            alpha_motor=prior.ALPHA_MOTOR[0],
            pedestal=dict(
                sigma2_amp=np.exp(prior.amp_log_median(k_vec)).tolist(),
                gamma_amp_hz=np.exp(prior.gamma_amp_log_median(k_vec)).tolist(),
                sigma2_phase=phase_var.tolist(),
                gamma_phase_hz=np.full(k, DYN_GAMMA_HZ).tolist(),
                held=dict(amplitude=True, phase_group_status=dyn_record["phase_status"]),
            ),
            shaft=dict(
                eps=dyn.sigma_ref / (2 * math.pi * AMP_RPS_REF),
                a_sigma=SHAFT_A,
                lam_ref_per_s=SHAFT_LAM,
                b_lam=0.0,
                pinned=["a_sigma", "lam_ref_per_s", "b_lam"],
            ),
            floor=dict(
                floor_rule=FLOOR_RULE_SUM,
                mean_db=floor_mean,
                shape_sd_db=5.0,
                shape_z=np.linalg.solve(
                    floor_shape_chol(front.ctrl_hz), (floor - floor_mean) / 5.0
                ).tolist(),
                ctrl_hz=front.ctrl_hz.tolist(),
                ctrl_db=(floor - floor_mean).tolist(),
                b0=float(speed[1]),
                b1=float(speed[2]),
                static_rel=STATIC_FLOOR,
            ),
            mic_response=dict(
                kind="pair_eq", pair_eq=dict(freqs_hz=front.eq_hz.tolist(), db=eq.tolist())
            ),
            wind=None,
        ),
        source=dict(
            source_metadata,
            fit_supports=[t.source for t in takes],
            rotor_rows_by_key=rows,
            arrangement=assignment,
            settings=list(settings),
            canonical_row_gauge="see arrangement; doubtful cross-take correspondence retains staged row order",
            support_outside_band="unknown; band_hz delimits measured fit/evaluation, not renderer output filtering",
        ),
        estimation=inventory,
        qualification=profile_class,
    )
    V4Params.from_payload(payload)
    fit_record = dict(
        arm=arm,
        qualification=profile_class,
        objective=dict(
            kind="same composite Whittle functional; changed Hann duration/PSD averaging explicitly changes its spectral resolution and statistical experiment",
            short_window_s=_short_n(front.sr) / front.sr,
            sample_blocks="identical fit samples between arms; at most one nominal short hop dropped per support",
            analysis_band_hz=list(front.band),
            exposure="equal weight per setting, duration weighting of blocks within setting, equal microphones and in-band FFT bins within each averaged Hann spectrum",
            drift="complex heterodyned periodic Hann atom autocorrelation integrating every staged shaft track; rate envelopes approximated by weighted log-speed moments",
            floor="smooth per-rotor PSD evaluated at bin centers (no explicit Hann leakage for the smooth continuum)",
            dynamics="separate prior-regularized local conditional Whittle profiling for isolated candidates, with conservative evidence gate; not full joint ML covariance estimates",
            electrical="only phenomenological total shaft-synchronous lines are identifiable; no confounded electrical allocation",
            retained_interior_line_mass_percentiles=(
                np.quantile(retained[inside], [0.0, 0.05, 0.5, 0.95, 1.0]).tolist()
                if inside.any()
                else []
            ),
            inventory=inventory,
        ),
        dynamics=dyn_record,
        joint=audit,
        responses=dict(pair_eq_support=eq_support.tolist()),
        correspondence=assignment,
        train_blocks=metrics,
    )
    sidecars = {
        "pair_eq_db": eq,
        "pair_eq_hz": front.eq_hz,
        "pair_eq_knot_support": eq_support,
        "floor_ctrl_hz": front.ctrl_hz,
        "floor_ctrl_absolute_db": floor,
        "profile_aero_db": aero,
        "line_visibility": np.asarray(audit["line_visibility_by_rotor_order"], dtype=np.int8),
    }
    return payload, fit_record, sidecars


# ---------------------------------------------------------------------------
# Local operating-point refinement of the pooled long-arm anchor.

# Train-only design choices, fixed before this arm sees any held-out input.
CORE_MIN_MASS = 0.13
MAX_OTHER_SHAPE = 0.30
OFFLINE_LINE_TO_FLOOR = 0.20
FISHER_FLOOR_DB = 1.5
COMMON_PRIOR_DB = 7.0
MIC_PRIOR_DB = 4.0
COMMON_CLIP_DB = 18.0
MIC_CLIP_DB = 9.0
BROAD_CLIP_DB = 9.0
HANN_BIN_CORRELATION = 2.0
LN2 = np.log(2.0)
PHASE_N = 8 * SHORT_N  # 1.024 s, nonoverlapping
PHASE_MAX_ORDER = 48
PHASE_MIN_CLEAR_HZ = 10.0
PHASE_MIN_WINDOWS = 4
PHASE_MIN_SNR = 5.0
PHASE_MIN_CAPSULE_SNR = 3.0
PHASE_MIN_EIGENFRACTION = 0.82
PHASE_MIN_SPLIT_COHERENCE = 0.9
PHASE_MAX_CAPSULE_DRIFT_RAD = 0.6


@dataclass
class Design:
    group: Group
    anchor_power: np.ndarray  # (R*K,M)
    anchor_lines: np.ndarray  # (F,M)
    anchor_floor: np.ndarray  # (F,M)
    floor_mask: np.ndarray  # (F,M)
    other_shape: np.ndarray  # (F,), sum of all unit-peak line templates
    peaks: np.ndarray  # (R*K,)


def _pairs(par: V4Params, frequencies: np.ndarray) -> np.ndarray:
    """Production pair-EQ linear interpolation, without a dense basis matrix."""
    fq, db = par.mic.pair_freqs_hz, par.mic.pair_db
    if fq is None or db is None:
        raise ValueError("the local fitter requires a canonical pair_eq anchor")
    return np.stack([np.stack([np.interp(frequencies, fq, row) for row in mat]) for mat in db])


def _floor(par: V4Params, s: Spectrum) -> np.ndarray:
    f = s.f
    b = par.floor.exponent(f)
    scale = np.exp(s.log_speed[:, None] * b + 0.5 * s.log_speed_var[:, None] * b * b)
    eq = np.exp(TO_NP * _pairs(par, f))
    return par.floor.psd(f)[:, None] * (np.einsum("rmf,rf->fm", eq, scale) + par.floor.static_rel)


def _line_power(par: V4Params, g: Group) -> np.ndarray:
    s = g.spec
    k = s.k_max
    a = par.alpha_aero
    p = np.exp(
        TO_NP * par.profile_aero_db + (a * s.log_speed + a * a * s.log_speed_var / 2)[:, None]
    )
    eq = np.concatenate(
        [_pairs(par, g.line_hz[r * k : (r + 1) * k])[r].T for r in range(par.n_rotors)]
    )
    return p.reshape(-1, 1) * np.exp(TO_NP * eq)


def _anchor_dynamics(par: V4Params) -> Dynamics:
    """The shared atom kernel uses the exact fixed laws of the pooled stationary fit."""
    k = np.arange(1, par.k_max + 1)
    groups = np.searchsorted(DYN_EDGES, k, side="right") - 1
    phase = np.ones(DYN_EDGES.size)
    phase[groups] = par.pedestal.sigma2_phase
    exact_anchor = (
        par.n_mics == 8
        and par.n_rotors == 4
        and par.sr == SR
        and par.band_hz == BAND_HZ
        and par.f_ref_rev_s == AMP_RPS_REF
        and par.floor.rule == FLOOR_RULE_SUM
        and par.wind is None
        and par.motor_orders.size == 0
        and par.shaft.f_ref_rev_s == par.f_ref_rev_s
        and np.isclose(par.shaft.lam_ref_per_s, SHAFT_LAM)
        and par.shaft.a_sigma == SHAFT_A
        and par.shaft.b_lam == 0
        and np.allclose(par.pedestal.sigma2_amp, np.exp(prior.amp_log_median(k)))
        and np.allclose(par.pedestal.gamma_amp_hz, np.exp(prior.gamma_amp_log_median(k)))
        and np.allclose(par.pedestal.sigma2_phase, phase[groups])
        and np.allclose(par.pedestal.gamma_phase_hz, DYN_GAMMA_HZ)
    )
    if not exact_anchor:
        raise ValueError("local arm requires the original pooled stationary long-arm v4 laws")
    return Dynamics(float(par.shaft.sigma_nu(1.0)), phase)


def _design(groups: list[Group], anchor: V4Params) -> list[Design]:
    out = []
    for g in groups:
        p = _line_power(anchor, g)
        line = g.line @ p
        floor = _floor(anchor, g.spec)
        peaks = np.asarray(g.line.max(axis=0).toarray()).ravel()
        shape = g.line @ np.divide(1.0, peaks, out=np.zeros_like(peaks), where=peaks > 0)
        # Hold this mask fixed across fit passes. Core occupancy guards against
        # a tracked harmonic that is missing from the anchor level profile.
        mask = (shape[:, None] < MAX_OTHER_SHAPE) & (line < OFFLINE_LINE_TO_FLOOR * floor)
        out.append(Design(g, p, line, floor, mask, shape, peaks))
    return out


def _band_summary(
    fits: list[Design], p: V4Params, *, remove_lines: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Bounded robust off-line spectral correction at anchor floor control points."""
    ctr = p.floor.ctrl_hz
    cut = np.r_[0.0, np.sqrt(ctr[:-1] * ctr[1:]), np.inf]
    target = np.zeros((ctr.size, p.n_mics))
    support = np.zeros_like(target)
    for d in fits:
        s = d.group.spec
        floor = _floor(p, s)
        # Off-line by design; optionally remove the SMALL anchored line
        # tail, since a broader line train was already represented explicitly.
        y = np.maximum(s.y - d.anchor_lines, TINY) if remove_lines else s.y
        ratio = np.log(np.maximum(y / floor, TINY) / LN2) / TO_NP
        group_weight = (s.stop - s.start) / SR
        for i in range(ctr.size):
            indices = (s.f >= cut[i]) & (s.f < cut[i + 1])
            n_bins = np.sum(indices)
            for m in range(p.n_mics):
                valid = indices & d.floor_mask[:, m]
                n = np.count_nonzero(valid)
                if n < 8:
                    continue
                # Equal time weight within each band, not a dominance of the
                # long high-frequency bands with more FFT cells.
                w = group_weight * min(1.0, n / max(0.25 * n_bins, 16))
                target[i, m] += w * np.clip(np.median(ratio[valid, m]), -12, 12)
                support[i, m] += w
    target = np.divide(target, support, out=np.zeros_like(target), where=support > 0)
    # One smooth interpolated shelf per capsule. N(0, prior) and a curvature
    # penalty return to the anchor where the floor has little support.
    second = np.diff(np.eye(ctr.size), n=2, axis=0)
    reg = 3.0 * np.eye(ctr.size) + 7.0 * (second.T @ second)
    value = np.stack(
        [np.linalg.solve(np.diag(w) + reg, w * q) for q, w in zip(target.T, support.T, strict=True)]
    )
    return np.clip(value.T, -BROAD_CLIP_DB, BROAD_CLIP_DB), support


def _order_observations(
    fits: list[Design], p: V4Params
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Noise-subtracted, finite-window integrated order powers and their precision.

    Reject cells with substantial leakage from another track independently of
    its anchor power; at least 13% of the complete order power must remain.
    Conditioning on the other anchor lines in those cells is then mild. A
    quiet order is a detection only if its upper bound excludes the anchor.
    """
    nm = p.n_mics
    nk = p.n_rotors * p.k_max
    obs = np.zeros((len(fits), nk, nm))
    weight = np.zeros_like(obs)
    mass = np.zeros((len(fits), nk))
    for j, d in enumerate(fits):
        g, s = d.group, d.group.spec
        cols = g.line.tocsc()
        floor = _floor(p, s)
        for col, f in enumerate(g.line_hz):
            lo, hi = cols.indptr[col : col + 2]
            if lo == hi or f < BAND_HZ[0] + 8 or f > BAND_HZ[1] - 8:
                continue
            ii, h = cols.indices[lo:hi], cols.data[lo:hi]
            strength = h / d.peaks[col]
            clear = (strength >= 0.035) & (d.other_shape[ii] - strength < MAX_OTHER_SHAPE)
            ii, h = ii[clear], h[clear]
            frac = float(h.sum() * 2 / s.n)
            if frac < CORE_MIN_MASS:
                continue
            amp = d.anchor_power[col]
            own = h[:, None] * amp[None, :]
            residual = np.maximum(d.anchor_lines[ii] - own, 0.0)
            background = floor[ii] + residual
            y = s.y[ii]
            incident = np.sum(y - background, axis=0)
            anchored = np.sum(own, axis=0)
            # Avoid treating a single mismodeled narrow neighboring peak as
            # strong evidence for this line in that microphone.
            neighbor = np.sum(residual, axis=0)
            usable = neighbor <= 0.5 * np.maximum(anchored, incident)
            provisional = np.clip(incident / anchored, 0.0, 100.0)
            std = np.sqrt(
                HANN_BIN_CORRELATION * np.sum((background + own * provisional) ** 2, axis=0)
            )
            # Censor strong deficits below an approximate 90% upper limit.
            null_std = np.sqrt(HANN_BIN_CORRELATION * np.sum(background**2, axis=0))
            detected = (incident >= 4 * null_std) & usable
            missing = (np.maximum(incident, 0.0) + 1.64 * null_std < anchored * 0.65) & usable
            bounded = np.maximum(incident, 0.0) + np.where(detected, 0.0, 1.64 * null_std)
            ratio = np.clip(
                bounded / anchored, 10 ** (-COMMON_CLIP_DB / 10), 10 ** (COMMON_CLIP_DB / 10)
            )
            db = np.log(ratio) / TO_NP
            se_db = std / np.maximum(bounded, TINY) / TO_NP
            obs[j, col] = db
            weight[j, col] = np.where(
                detected | missing, frac / (FISHER_FLOOR_DB**2 + se_db**2), 0.0
            )
            mass[j, col] = frac
    return obs, weight, mass


def _regularize(obs: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust precision-weighted estimation of order powers and mic contrasts.

    Every correction needs credible evidence in at least two long blocks;
    weak and overlapping lines therefore keep the anchor instead of borrowing
    uncontrolled gains from a stronger neighbour. Per-mic uncertainty is a
    curvature diagnostic, not a frequentist confidence interval.
    """
    _, nk, nm = obs.shape
    support = np.count_nonzero(weight, axis=0)
    w = np.where(support[None] >= 2, weight, 0.0)
    mean = np.zeros(nk)
    mic = np.zeros((nk, nm))
    for _ in range(8):
        residual = obs - mean[None, :, None] - mic[None]
        effective = w * np.minimum(1.0, 4.0 / np.maximum(np.abs(residual), 1e-6))
        precision = effective.sum(axis=0)
        mean = np.sum(effective * (obs - mic[None]), axis=(0, 2)) / (
            precision.sum(axis=1) + 1 / COMMON_PRIOR_DB**2
        )
        raw = np.sum(effective * (obs - mean[None, :, None]), axis=0) / (
            precision + 1 / MIC_PRIOR_DB**2
        )
        # Projection to zero-mean mic dB and bounded contrast; the projection
        # never raises the size of a weakly constrained order beyond its cap.
        mic = raw - raw.mean(axis=1, keepdims=True)
        mic *= np.minimum(
            1.0, MIC_CLIP_DB / np.maximum(np.max(np.abs(mic), axis=1, keepdims=True), 1e-12)
        )
    sigma = 1.0 / np.sqrt(precision + 1.0 / MIC_PRIOR_DB**2)
    return np.clip(mean, -COMMON_CLIP_DB, COMMON_CLIP_DB), mic, sigma


def _fit_line_phases(
    takes: list[Take], k_max: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Fit steering only where two chronological halves independently agree.

    Real PCM is dechirped by the same integrated trajectory at every capsule.
    Its arbitrary common phase cancels in the normalized outer product.
    """
    w = hann_window(PHASE_N)
    time = np.arange(PHASE_N) / SR
    side = np.exp(2j * np.pi * 12.0 * time)
    orders = np.arange(1, 1 + min(k_max, PHASE_MAX_ORDER))
    count = 0
    collection: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    for t in sorted(takes, key=lambda item: item.source["start_s"]):
        for start in range(0, t.audio.shape[1] - PHASE_N + 1, PHASE_N):
            count += 1
            stop = start + PHASE_N
            rates = t.rates[:, start:stop]
            revolutions = cumulative_trapezoid(rates, dx=1 / SR, axis=-1, initial=0.0)
            x = t.audio[:, start:stop] * w
            for r in range(rates.shape[0]):
                f = orders[:, None] * rates[r, ::64]
                stable = (f.min(axis=1) >= BAND_HZ[0] + 20) & (f.max(axis=1) <= BAND_HZ[1] - 20)
                for s in range(rates.shape[0]):
                    if s == r:
                        continue
                    other = rates[s, ::64]
                    nearest = np.maximum(1.0, np.rint(f / other)) * other
                    stable &= np.min(np.abs(f - nearest), axis=1) > PHASE_MIN_CLEAR_HZ
                for k in orders[stable]:
                    demod = np.exp(-2j * np.pi * k * revolutions[r])
                    z = x @ demod
                    # Sidebands give a conservative noise proxy: real broad
                    # lines may contribute a little of their own shoulders.
                    background = (
                        np.abs(x @ (demod * side)) ** 2 + np.abs(x @ (demod * side.conj())) ** 2
                    ) / 2
                    snr = np.abs(z) ** 2 / np.maximum(background, TINY)
                    if np.median(snr) < PHASE_MIN_SNR:
                        continue
                    collection.setdefault((r, int(k)), []).append((z / np.linalg.norm(z), snr))

    def mode(z: np.ndarray) -> tuple[float, np.ndarray]:
        val, vec = np.linalg.eigh(z.T @ z.conj() / z.shape[0])
        return float(val[-1]), vec[:, -1]

    phases, evidence = [], []
    for (r, k), rows in sorted(collection.items()):
        if len(rows) < PHASE_MIN_WINDOWS:
            continue
        vectors = np.stack([z for z, _ in rows])
        snr = np.stack([a for _, a in rows])
        half = len(rows) // 2
        # All eight phases serialize together. Reject if either half lacks a
        # reliable reading at any capsule.
        capsule_snr = np.minimum(np.median(snr[:half], axis=0), np.median(snr[half:], axis=0))
        if np.min(capsule_snr) < PHASE_MIN_CAPSULE_SNR:
            continue
        eig, v = mode(vectors)
        _, first = mode(vectors[:half])
        _, end = mode(vectors[half:])
        coherence = abs(np.vdot(first, end))
        best = int(np.argmax(np.abs(v)))
        phase = np.angle(v * v[best].conj())
        delta = np.angle((first * first[best].conj()) * (end * end[best].conj()).conj())
        max_drift = float(np.max(np.abs(delta)))
        if (
            eig < PHASE_MIN_EIGENFRACTION
            or coherence < PHASE_MIN_SPLIT_COHERENCE
            or max_drift > PHASE_MAX_CAPSULE_DRIFT_RAD
        ):
            continue
        phases.append(dict(rotor=r, order=k, relative_rad=phase.tolist()))
        evidence.append(
            dict(
                rotor=r,
                order=k,
                windows=len(rows),
                gauge_mic=best,
                eigenfraction=eig,
                split_coherence=float(coherence),
                split_max_mic_phase_delta_rad=max_drift,
                minimum_capsule_split_snr=float(np.min(capsule_snr)),
            )
        )
    return phases, evidence, count


def _pair_curves(
    p: V4Params,
    reference: np.ndarray,
    speed_edges: np.ndarray,
    line_db: np.ndarray,
    broad_db: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Native EQ knots encode local line gains, not an external render override.

    The renderer reads gain at each clip mean carrier. Put a flat plateau at
    every order across observed block-mean offsets where that fits in the
    corridor. Outside the plateau the slope returns to smooth off-line EQ;
    at fast/high orders this limits the speed range of reliable line gains.
    """
    order = np.arange(1, p.k_max + 1)
    center = reference[:, None] * order[None]
    extent = np.max(np.abs(speed_edges - reference[None]), axis=0)[:, None] * order[None]
    flat = np.minimum(0.25 * reference[:, None], np.maximum(2.0, 1.1 * extent))
    shoulder = np.minimum(0.46 * reference[:, None], flat + 0.15 * reference[:, None])
    nyquist = p.sr / 2
    knots = np.concatenate(
        [
            (center - shoulder).ravel(),
            (center - flat).ravel(),
            center.ravel(),
            (center + flat).ravel(),
            (center + shoulder).ravel(),
        ]
    )
    f = np.unique(
        np.r_[
            p.mic.pair_freqs_hz,
            p.floor.ctrl_hz,
            np.arange(0.0, nyquist + 10, 10),
            knots[(knots > 0) & (knots < nyquist)],
        ]
    )
    b = np.stack(
        [
            np.interp(np.log(np.maximum(f, p.floor.ctrl_hz[0])), np.log(p.floor.ctrl_hz), row)
            for row in broad_db.T
        ]
    )
    base = _pairs(p, f)
    for r in range(p.n_rotors):
        j = np.rint(f / reference[r]).astype(int) - 1
        ok = (j >= 0) & (j < p.k_max)
        jj = j[ok]
        distance = np.abs(f[ok] - center[r, jj])
        mix = np.clip((shoulder[r, jj] - distance) / (shoulder[r, jj] - flat[r, jj]), 0, 1)
        base[r] += b
        base[r][:, ok] += (line_db[r, jj].T - b[:, ok]) * mix[None, :]
    return f, base, flat


def _update_floor(fit: dict[str, Any], original: V4Params, correction_db: np.ndarray) -> None:
    floor = fit["params"]["floor"]
    relative = original.floor.ctrl_db() + correction_db
    offset = float(relative.mean())
    floor["mean_db"] = original.floor.mean_db + offset
    floor["ctrl_db"] = (relative - offset).tolist()
    floor["shape_z"] = np.linalg.solve(
        floor_shape_chol(original.floor.ctrl_hz), (relative - offset) / original.floor.shape_sd_db
    ).tolist()


def _metrics(fits: list[Design], p: V4Params) -> list[dict[str, Any]]:
    rows = []
    for d in fits:
        g, s = d.group, d.group.spec
        lines = g.line @ _line_power(p, g)
        broad = _floor(p, s)
        y = s.y
        a = d.anchor_lines + d.anchor_floor
        b = lines + broad
        dev0, dev1 = np.log(a) + y / a, np.log(b) + y / b
        mask = d.floor_mask
        rows.append(
            dict(
                support_id=s.take.source["id"],
                block_s=[s.start / SR, s.stop / SR],
                covered_offline_cells=int(mask.sum()),
                anchor_nll=float(dev0.mean()),
                local_nll=float(dev1.mean()),
                anchor_offline_nll=float(dev0[mask].mean()) if mask.any() else None,
                local_offline_nll=float(dev1[mask].mean()) if mask.any() else None,
                anchor_power_rms=np.sqrt(2 * a.sum(axis=0) / s.n).tolist(),
                local_power_rms=np.sqrt(2 * b.sum(axis=0) / s.n).tolist(),
                recorded_power_rms=np.sqrt(2 * y.sum(axis=0) / s.n).tolist(),
            )
        )
    return rows


def fit_setting(
    anchor: dict[str, Any], takes: list[Take], *, source_sha: str, anchor_sha: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Refine one operating point; preserve the anchor's digital speed and row gauge."""
    original = V4Params.from_payload(anchor)
    dyn = _anchor_dynamics(original)
    key = takes[0].key
    rows = anchor["source"]["rotor_rows_by_key"][key]
    if any(t.key != key for t in takes) or sorted(rows) != list(range(original.n_rotors)):
        raise ValueError("expected one setting with the original frozen rotor assignment")
    ordered = [Take(t.source, t.audio, t.rates[rows]) for t in takes]
    specs = [
        _spectrum(t, a, b, "long", original.k_max)
        for t in ordered
        for a, b in fit_groups(t.audio.shape[1])
    ]
    fits = _design([_group(s, dyn) for s in specs], original)
    reference = np.median([s.speed for s in specs], axis=0)
    clip_means = np.stack([s.take.rates[:, s.start : s.stop].mean(axis=1) for s in specs])
    speed_edges = np.stack([clip_means.min(axis=0), clip_means.max(axis=0)])
    minimum = np.min([t.rates.min(axis=1) for t in ordered], axis=0)
    maximum = np.max([t.rates.max(axis=1) for t in ordered], axis=0)
    local = copy.deepcopy(anchor)

    # First fit just broad coloration in masked bins; use that baseline when
    # inferring line powers. A second common-floor pass after the exact pair
    # substitution absorbs its effect on the incoherent broadband rotor sum.
    broad, broad_support = _band_summary(fits, original, remove_lines=False)
    broad_centered = broad - broad.mean(axis=1, keepdims=True)
    _update_floor(local, original, broad.mean(axis=1))
    eq_freq, eq = original.mic.pair_freqs_hz, original.mic.pair_db
    assert eq_freq is not None and eq is not None
    provisional_response = np.stack(
        [
            np.interp(
                np.log(np.maximum(eq_freq, original.floor.ctrl_hz[0])),
                np.log(original.floor.ctrl_hz),
                d,
            )
            for d in broad_centered.T
        ]
    )
    local["params"]["mic_response"]["pair_eq"]["db"] = (eq + provisional_response[None]).tolist()
    obs, weights, mass = _order_observations(fits, V4Params.from_payload(local))
    line_db, mic, sigma = _regularize(obs, weights)
    line_db = line_db.reshape(original.n_rotors, original.k_max)
    mic = mic.reshape(original.n_rotors, original.k_max, original.n_mics)
    f, eq_local, flat = _pair_curves(original, reference, speed_edges, mic, broad_centered)
    local["params"]["profile_aero_db"] = (original.profile_aero_db + line_db).tolist()
    local["params"]["mic_response"]["pair_eq"] = dict(freqs_hz=f.tolist(), db=eq_local.tolist())
    residual, _ = _band_summary(fits, V4Params.from_payload(local), remove_lines=False)
    common_floor = np.clip(
        broad.mean(axis=1) + residual.mean(axis=1), -BROAD_CLIP_DB, BROAD_CLIP_DB
    )
    _update_floor(local, original, common_floor)
    phase, phase_evidence, phase_windows = _fit_line_phases(ordered, original.k_max)
    local["params"]["mic_response"]["line_phase"] = phase

    local["mode"] = "stationary_v4_local_response"
    local["qualification"] = (
        "local acoustic operating-point fit anchored to the pooled stationary rig; not a separate physical rig or an unseen-speed law"
    )
    local["source"].update(
        fit_supports=[t.source for t in takes],
        local_setting=key,
        source_overlay_sha256=source_sha,
        pooled_anchor_sha256=anchor_sha,
        pooled_anchor_mode=anchor["mode"],
    )
    model = V4Params.from_payload(local)
    k = np.arange(1, original.k_max + 1)
    supported = (np.count_nonzero(weights, axis=0) >= 2).reshape(mic.shape)
    offsets = np.max(np.abs(speed_edges - reference[None]), axis=0)
    stable_orders = flat >= (offsets[:, None] * k[None])
    fitted_orders = np.any(supported, axis=2)
    selection = dict(
        payload=f"{key}/rig.json",
        rotor_rows=rows,
        reference_rps=reference.tolist(),
        speed_min_rps=minimum.tolist(),
        speed_max_rps=maximum.tolist(),
        train_block_mean_rps_min=speed_edges[0].tolist(),
        train_block_mean_rps_max=speed_edges[1].tolist(),
        input_support_ids=[t.source["id"] for t in takes],
    )
    limitations = dict(
        attribution="acoustic shaft-order powers only; no separated electrical family, housing geometry, or physical motor identity",
        spatial="sparse repeatable relative microphone steering phases only; common initial phase random, unsupported orders keep independent random phases; no complex broadband transfer, propagation delays, or measured waveform synchronization",
        shape="frequency-based encoding of a per-order correction near each track mean; not an order-aware transfer function outside that local band",
        extrapolation="use exact setting key and check speeds against training support; no interpolation or unseen-speed generalization is claimed",
        unchanged="pooled aero/floor speed exponents, static floor fraction, pedestal and shaft laws, conditioning tracks, and floor/pair renderer structure",
    )
    local["local_response"] = dict(selection=selection, limits=limitations)
    local["estimation"] = dict(
        local_line_powers="finite-window uncontaminated core power relative to anchor; robust hierarchical shrinkage",
        local_mic_contrasts="same estimates, zero-mean per rotor-order, frequency EQ encoded",
        local_line_phase="principal complex steering estimate on disjoint dechirped windows, tested for split-half agreement; unsupported orders random",
        local_floor="smooth off-line robust ratio to anchor, with shared and per-mic parts",
        inherited_models=anchor["estimation"],
    )
    report = dict(
        setting=key,
        limits=limitations,
        seed=0,
        train_hann_windows_s=[s.n / SR for s in specs],
        repeated_order_mic_cells=int(supported.sum()),
        repeatedly_observed_orders_by_rotor=np.any(supported, axis=2).sum(axis=1).tolist(),
        median_absolute_order_correction_db=float(
            np.median(np.abs(line_db[np.any(supported, axis=2)]))
        )
        if supported.any()
        else None,
        median_absolute_mic_correction_db=float(np.median(np.abs(mic[supported])))
        if supported.any()
        else None,
        floor_correction_db=common_floor.tolist(),
        max_abs_block_mean_offset_rps=offsets.tolist(),
        locally_corrected_orders_covered_all_train_block_means_by_rotor=np.sum(
            stable_orders & fitted_orders, axis=1
        ).tolist(),
        line_phase=dict(
            window_s=PHASE_N / SR,
            windows_considered=phase_windows,
            supported_count=len(phase_evidence),
            records=phase_evidence,
            max_shaft_order=PHASE_MAX_ORDER,
            collision_clearance_hz=PHASE_MIN_CLEAR_HZ,
            minimum_accepted_windows=PHASE_MIN_WINDOWS,
            sideband_offsets_hz=[-12, 12],
            min_window_median_snr_linear=PHASE_MIN_SNR,
            min_each_capsule_split_snr_linear=PHASE_MIN_CAPSULE_SNR,
            min_eigenfraction=PHASE_MIN_EIGENFRACTION,
            min_chronological_split_coherence=PHASE_MIN_SPLIT_COHERENCE,
            max_chronological_capsule_drift_rad=PHASE_MAX_CAPSULE_DRIFT_RAD,
        ),
        train_blocks=_metrics(fits, model),
        fixed_hyperparameters=dict(
            core_min_mass=CORE_MIN_MASS,
            max_other_shape=MAX_OTHER_SHAPE,
            offline_line_to_floor=OFFLINE_LINE_TO_FLOOR,
            minimum_repeat_blocks=2,
            order_prior_db=COMMON_PRIOR_DB,
            mic_prior_db=MIC_PRIOR_DB,
            mic_correction_cap_db=MIC_CLIP_DB,
            order_correction_cap_db=COMMON_CLIP_DB,
            broadband_correction_cap_db=BROAD_CLIP_DB,
            mic_observation_se_lower_bound_db=FISHER_FLOOR_DB,
        ),
    )
    diagnostics = dict(
        order_correction_db=line_db,
        mic_order_correction_db=mic,
        mic_nominal_curvature_sd_db=sigma.reshape(mic.shape),
        mic_repeated_evidence=supported,
        per_block_order_detection_precision=weights,
        per_block_order_retained_mass=mass,
        shaft_orders=k,
        eq_plateau_halfwidth_hz=flat,
        broadband_ctrl_hz=original.floor.ctrl_hz,
        broadband_ctrl_correction_db=common_floor,
        broadband_ctrl_mic_correction_db=broad_centered,
        broadband_ctrl_support_s=broad_support,
    )
    return local, selection, report, diagnostics
