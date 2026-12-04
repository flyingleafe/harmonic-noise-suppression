"""Amplitude module of the likelihood-revision campaign: three estimators of the
line log-amplitude OU (``sigma2_A``, natural-log amplitude variance; ``gamma_A``
Hz, autocorrelation ``exp(-2 pi gamma |tau|)``) per order group (spec § Structure
measurements, ``docs/experiments/likelihood-revision.md``).

**E1** -- frame-level log band power of each order CLUSTER (the spec's line
cells of order ``k``: ``|f - k f_bar| <= k d + g_0``, all microphones), on the
flight front end (:mod:`.structure`). A frame enters a cluster series only when
the cluster is CLEAN: every rotor's order-``k`` line inside it and no
order-``k +- 1`` line (``(2k + 1) d + g_0 < f_bar``); a series needs half its
frames clean and a window-mean prominence of 10 dB over the local floor. The
series is read every 4th frame (hop = window length: non-overlapping power
windows); the 4 offsets enter as a composite likelihood, weight 1/4 each (the
standard errors are those of ONE offset's information: conservative). Model,
per series ``i``: ``y_h = X_h beta_i + s_h + e_h`` with ``X = [1, log f_bar]``
(the per-window linear trend in log mean speed, profiled out exactly: REML
through the Kalman innovations of ``y`` and of each column of ``X``), ``s`` an
AR(1) with ``rho = exp(-2 pi gamma_A T)`` (``T`` the window length) and
variance ``4 b(gamma_A) S_i sigma2_A``, ``e`` white with variance
``4 (c - b) S_i sigma2_A + v_h + eta``:

* ``c`` / ``b``: the variance and the geometric-tail coefficient of an OU
  averaged over the frame's power window ``w^2 / sum w^2`` (``log mean A^2 ~=
  2 mean a``); with non-overlapping windows the lag ``h >= 1`` covariance is
  EXACTLY ``b exp(-2 pi gamma h T)``, so AR(1) + white is exact, ``c - b < 0``
  (the Kalman innovations stay positive because the true covariance is PD);
* ``v_h = F (2 mu - F) / (n mu^2)``, the relative variance of the mean of the
  cluster's ``n`` cells (``M`` mics times the overlap-equivalent bin count)
  when each holds the floor ``F`` (exponential) plus its share of the line
  ``mu - F`` (the line-floor cross term) -- the cell count's ``1/n`` at no line;
  ``eta`` the free nugget;
* ``S_i = sum_r w_r^2`` with ``w_r`` the rotors' window-mean power shares in
  the cluster (3 cells at ``k f_r`` minus the floor): the cluster's log power
  is ``~ sum_r w_r 2 a_r``, independent lines of equal ``sigma2_A``.

APPROXIMATIONS: first order in ``a`` (``log`` of a mean of ``e^{2a}`` read as
the mean of ``2a``); equal ``sigma2_A`` for the rotors of one order; shares
of lines closer than 2 bins split evenly by construction.

**E2** -- the same likelihood on the log mic-mean power of joint Vold-Kalman
envelopes per LINE (:func:`tracking.vk_tracking.vk_envelopes`, every rotor and
order in one coupled solve, ``bw`` 6 Hz at a 100 Hz envelope rate), read every
0.25 s (beyond the VK impulse response, so the filtered OU is AR(1) + white
beyond lag 0; 5 offsets as a composite likelihood); ``S = 1``; ``c`` / ``b``
of the VK-2 filter (``int |H|^2 S_OU`` and ``H(e^{lam/fs})^2``); observation
noise ``2 sum_c |x_c|^2 s_c^2 / (sum_c |x_c|^2)^2`` with ``s_c^2 = 4 I_f B_n /
sr`` (the local floor through the VK noise bandwidth) plus the nugget. Gates:
every other line further than ``2 bw`` (per sample, else missing) and
window-mean envelope SNR >= 10 dB. Phase modulation faster than ``bw``
leaks into ``|x|`` (a limitation, not a model term).

**E3** -- the incumbent wander path (``scripts/november_cruise_fit.py::measure_wander``,
also the D3SET builder's): 0.5 s blocks of :func:`experiments.noise_model.wander.measure_lines`,
the resolvable, rotor-dominant lines with median block sd <= 2 dB (blocks over
4 dB missing), the v4 speed law at alpha = 5.5 removed, window-centred lag-1
OU moments (:func:`experiments.noise_model.wander.fit_ou`) -- pooled per the
spec's order groups here instead of ``wander.ORDER_GROUP_EDGES``; standard
errors by delete-one-window jackknife.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numba import njit

from experiments.likelihood_revision import structure as ST

__all__ = [
    "c_frame",
    "c_vk",
    "e1_series",
    "e2_series",
    "e3_estimate",
    "estimate_e1",
    "estimate_e2",
    "fit_ar1_white",
    "reml_loglik",
]

LOG_2PI = math.log(2.0 * math.pi)
#: E1 gates.
E1_MIN_PROM_DB = 10.0
E1_MIN_CLEAN_FRAC = 0.5
#: E2 knobs and gates: VK band, envelope rate, sample step (longer than the
#: VK impulse response, so the filtered OU is AR(1) + white beyond lag 0).
E2_BW_HZ = 6.0
E2_FS_ENV = 100.0
E2_STEP_S = 0.25
E2_MIN_SNR_DB = 10.0
E2_EDGE_S = 0.5
E2_MIN_VALID_FRAC = 0.5
E2_OFFSETS = 5
#: E1 samples every ``N_FFT / HOP``-th frame (non-overlapping power windows);
#: the ``N_FFT / HOP`` offsets enter as a composite likelihood of weight 1/4 each.
E1_STRIDE = 4
#: Parameter boxes of the pooled fit (sigma2_A, gamma_A Hz, eta). Above ~2 Hz an
#: AR(1) at the 0.128 / 0.25 s samples is indistinguishable from the nugget.
BOX = dict(sigma2=(1e-6, 4.0), gamma=(0.02, 2.0), eta=(1e-7, 1.0))


# ---------------------------------------------------------------------------
# the likelihood
# ---------------------------------------------------------------------------


@njit(cache=True)
def _reml_series(y, x2, r, v, rho):  # pragma: no cover - numba
    """REML log-likelihood of one series: AR(1) (stationary var ``v``, ``rho``) +
    white (``r``, may be negative where the smoothing kept less than the AR
    tail; the innovation variance must stay positive) + ``beta_0 + beta_1 x2``
    profiled (Kalman on y, 1, x2). Returns ``(loglik, n_obs, ok)``."""
    t_ = y.size
    a = 0.0
    a1 = 0.0
    a2 = 0.0
    p = v
    s00 = s01 = s11 = 0.0
    b0 = b1 = 0.0
    c = 0.0
    sl = 0.0
    n = 0
    for t in range(t_):
        yt = y[t]
        if not np.isnan(yt):
            f = p + r[t]
            if not f > 0.0:
                return 0.0, n, False
            k = p / f
            vy = yt - a
            v1 = 1.0 - a1
            v2 = x2[t] - a2
            a += k * vy
            a1 += k * v1
            a2 += k * v2
            p = p * (1.0 - k)
            s00 += v1 * v1 / f
            s01 += v1 * v2 / f
            s11 += v2 * v2 / f
            b0 += v1 * vy / f
            b1 += v2 * vy / f
            c += vy * vy / f
            sl += math.log(f)
            n += 1
        a *= rho
        a1 *= rho
        a2 *= rho
        p = rho * rho * p + (1.0 - rho * rho) * v
    if n < 3:
        return 0.0, 0, True
    det = s00 * s11 - s01 * s01
    if s11 > 1e-12 and det > 1e-12 * s00 * s11:
        rss = c - (s11 * b0 * b0 - 2.0 * s01 * b0 * b1 + s00 * b1 * b1) / det
        return -0.5 * (sl + math.log(det) + rss + (n - 2) * LOG_2PI), n, True
    rss = c - b0 * b0 / s00
    return -0.5 * (sl + math.log(s00) + rss + (n - 1) * LOG_2PI), n, True


@njit(cache=True)
def _reml_all(y, x2, r, v, extra, wt, rho):  # pragma: no cover - numba
    tot = 0.0
    for i in range(y.shape[0]):
        ll, _, ok = _reml_series(y[i], x2[i], r[i] + extra[i], v[i], rho)
        if not ok:
            return -1e300
        tot += wt[i] * ll
    return tot


def reml_loglik(
    series: dict[str, Any], sigma2: float, gamma_hz: float, eta: float, var_factor
) -> float:
    """Pooled (composite-weighted) REML log-likelihood.

    ``series``: ``y``, ``x2``, ``r`` ``(S, T)`` (NaN in ``y`` = missing),
    ``share`` ``(S,)``, ``weight`` ``(S,)``, ``dt`` (s). ``var_factor(gamma)``
    returns ``(b, w)``: the measured log power of a line of log-amplitude
    variance ``sigma2`` is AR(1) with variance ``4 b share sigma2`` plus white
    ``4 w share sigma2`` (``b`` the geometric tail, ``w = c - b`` the lag-0
    remainder of the measurement's smoothing), plus white ``r + eta``."""
    rho = math.exp(-2.0 * math.pi * gamma_hz * float(series["dt"]))
    b, w = var_factor(gamma_hz)
    scale = 4.0 * series["share"] * sigma2
    return float(
        _reml_all(
            series["y"],
            series["x2"],
            series["r"] + eta,
            b * scale,
            w * scale,
            series["weight"],
            rho,
        )
    )


def fit_ar1_white(series: dict[str, Any], var_factor) -> dict[str, Any]:
    """Maximise the pooled REML likelihood in ``(log sigma2_A, log gamma_A, log eta)``
    (L-BFGS-B from the best of a small start grid); SEs from the numerical
    Hessian of the log-likelihood in those coordinates (delta method)."""
    from scipy.optimize import minimize

    lo = np.log([BOX["sigma2"][0], BOX["gamma"][0], BOX["eta"][0]])
    hi = np.log([BOX["sigma2"][1], BOX["gamma"][1], BOX["eta"][1]])

    def nll(th: np.ndarray) -> float:
        s2, g, e = np.exp(np.clip(th, lo, hi))
        val = -reml_loglik(series, s2, g, e, var_factor)
        return val if math.isfinite(val) else 1e300

    starts = [
        np.log([s2, g, e])
        for s2 in (0.003, 0.03, 0.3)
        for g in (0.1, 0.4, 1.2)
        for e in (1e-4, 1e-2)
    ]
    th0 = min(starts, key=nll)
    res = minimize(nll, th0, method="L-BFGS-B", bounds=list(zip(lo, hi, strict=True)))
    th = np.clip(res.x, lo, hi)
    h = np.zeros((3, 3))
    step = np.full(3, 2e-3)
    f0 = nll(th)
    for i in range(3):
        for j in range(i, 3):
            ei = np.eye(3)[i] * step[i]
            ej = np.eye(3)[j] * step[j]
            h[i, j] = h[j, i] = (
                nll(th + ei + ej) - nll(th + ei - ej) - nll(th - ei + ej) + nll(th - ei - ej)
            ) / (4.0 * step[i] * step[j])
    at_bound = (th - lo < 0.05) | (hi - th < 0.05)
    se = np.full(3, np.nan)
    free = ~at_bound
    if free.any():
        try:
            cov = np.linalg.inv(h[np.ix_(free, free)])
            d = np.diag(cov)
            se[free] = np.where(d > 0, np.sqrt(np.maximum(d, 0.0)), np.nan)
        except np.linalg.LinAlgError:
            pass
    s2, g, e = np.exp(th)
    return dict(
        sigma2_A=float(s2),
        gamma_A_hz=float(g),
        eta=float(e),
        sigma2_A_se=float(s2 * se[0]),
        gamma_A_hz_se=float(g * se[1]),
        log_se=se.tolist(),
        at_bound=dict(sigma2=bool(at_bound[0]), gamma=bool(at_bound[1]), eta=bool(at_bound[2])),
        loglik=float(-f0),
        converged=bool(res.success),
        n_series=int(series["y"].shape[0]),
        n_obs=int(np.isfinite(series["y"]).sum()),
    )


def _stack(rows: list[dict[str, Any]], dt: float) -> dict[str, Any]:
    t_ = max(r["y"].size for r in rows)

    def pad(key: str, fill: float) -> np.ndarray:
        out = np.full((len(rows), t_), fill)
        for i, r in enumerate(rows):
            out[i, : r[key].size] = r[key]
        return out

    return dict(
        y=pad("y", np.nan),
        x2=pad("x2", 0.0),
        r=pad("r", 1.0),
        share=np.array([r["share"] for r in rows], dtype=np.float64),
        weight=np.array([r.get("weight", 1.0) for r in rows], dtype=np.float64),
        dt=np.float64(dt),
    )


def _scaled_trend(log_speed: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """The trend regressor centred and scaled on the observed samples (zero if flat)."""
    v = log_speed[ok]
    sd = float(v.std()) if v.size else 0.0
    if sd < 1e-5:
        return np.zeros_like(log_speed)
    return (log_speed - v.mean()) / sd


def _group_fits(rows: list[dict[str, Any]], dt: float, var_factor) -> list[dict[str, Any]]:
    out = []
    for gi, lab in enumerate(ST.ORDER_GROUP_LABELS):
        sel = [r for r in rows if r["group"] == gi]
        if not sel:
            out.append(dict(group=lab, n_series=0))
            continue
        fit = fit_ar1_white(_stack(sel, dt), var_factor)
        fit["group"] = lab
        fit["orders"] = sorted({int(r["k"]) for r in sel})
        out.append(fit)
    return out


# ---------------------------------------------------------------------------
# variance kept by the measurement's smoothing
# ---------------------------------------------------------------------------

_SUB = 16


def _frame_weights() -> np.ndarray:
    """The power window ``w^2 / sum w^2`` of a frame, summed over ``_SUB`` samples."""
    w = ST.hann() ** 2
    return (w / w.sum()).reshape(-1, _SUB).sum(axis=1)


def c_frame(gamma_hz: float, sr: int = ST.SR) -> tuple[float, float]:
    """``(b, c - b)`` of the power-window average of a unit OU (rate ``2 pi gamma``)
    sampled every window length: ``c`` its variance, ``b`` the coefficient of
    ``exp(-2 pi gamma h T)`` in its lag-``h >= 1`` covariance (non-overlapping
    windows: exact), ``b = (sum v e^{lam t})(sum v e^{-lam t})``."""
    v = _frame_weights()
    lam = 2.0 * math.pi * gamma_hz
    t = (np.arange(v.size) - (v.size - 1) / 2.0) * _SUB / float(sr)
    a = np.correlate(v, v, mode="full")[v.size - 1 :]
    e = np.exp(-lam * np.arange(a.size) * _SUB / float(sr))
    c = float(a[0] + 2.0 * np.sum(a[1:] * e[1:]))
    b = float(np.sum(v * np.exp(lam * t)) * np.sum(v * np.exp(-lam * t)))
    return b, c - b


def c_vk(
    gamma_hz: float, bw_hz: float = E2_BW_HZ, fs_env: float = E2_FS_ENV
) -> tuple[float, float]:
    """``(b, c - b)`` of a unit OU through the VK-2 envelope filter
    ``H = 1 / (1 + rho^2 (2 sin(w/2))^4)`` at ``fs_env`` (Tuma ``rho``): ``c`` the
    kept variance ``int |H|^2 S``, ``b = H(e^{lam / fs})^2`` the geometric tail
    of its covariance (exact beyond the filter's reach, :data:`E2_STEP_S`)."""
    from tracking.vk_tracking import _tuma_rho

    rho = _tuma_rho(bw_hz, fs_env, 2)
    nu = np.linspace(-fs_env / 2.0, fs_env / 2.0, 8193)
    w = 2.0 * math.pi * nu / fs_env
    h2 = (1.0 / (1.0 + rho**2 * (2.0 * np.sin(w / 2.0)) ** 4)) ** 2
    lam = 2.0 * math.pi * gamma_hz
    s = 2.0 * lam / (lam**2 + (2.0 * math.pi * nu) ** 2)
    c = float(np.trapezoid(h2 * s, nu) / np.trapezoid(s, nu))
    b = float((1.0 / (1.0 + rho**2 * (2.0 * math.sinh(lam / (2.0 * fs_env))) ** 4)) ** 2)
    return b, c - b


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------


def e1_series(win: Any, band: tuple[float, float]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The cluster log-power series of one window (one per order passing the gates)."""
    from experiments.noise_model.wander import correlated_cell_count

    audio = np.atleast_2d(np.asarray(win.audio, dtype=np.float64))
    m_, n_s = audio.shape
    sr = int(win.sr)
    f = ST.freqs_hz(sr)
    df = float(f[1] - f[0])
    fr = ST.frame_rps(win.rps, n_s)
    pmean = (np.abs(ST.stft(audio)) ** 2).mean(axis=0)  # (N, F)
    line, idx = ST.cell_groups(f, fr, df)
    fb = fr.mean(axis=0)
    d = np.abs(fr - fb).max(axis=0)
    inb = (f >= band[0]) & (f <= band[1])
    k_max = ST.k_max_for(fr, band)
    t = np.arange(fb.size)
    rows = []
    cnt = dict(candidates=0, clean_frames=0, frames=0, passed=0)
    n_cache: dict[int, float] = {}
    for k in range(1, k_max + 1):
        if not np.all((k * fb >= band[0]) & (k * fb <= band[1])):
            continue
        cnt["candidates"] += 1
        cnt["frames"] += fb.size
        mask = line & (idx == k) & inb[None, :]
        nb = mask.sum(axis=1)
        clean = ((2 * k + 1) * d + ST.G0_BINS * df < fb) & (nb > 0)
        cnt["clean_frames"] += int(clean.sum())
        if clean.mean() < E1_MIN_CLEAN_FRAC:
            continue
        mu = np.where(mask, pmean, 0.0).sum(axis=1) / np.maximum(nb, 1)
        b_c = np.rint(k * fb / df).astype(np.int64)
        fl = ST.local_floor(pmean, b_c[None, :])[0]
        prom = 10.0 * math.log10(max(mu[clean].mean(), 1e-300) / max(fl[clean].mean(), 1e-300))
        if prom < E1_MIN_PROM_DB:
            continue
        cnt["passed"] += 1
        n_eff = (
            np.array(
                [
                    n_cache.setdefault(
                        int(b), correlated_cell_count(np.ones((1, int(b)), dtype=bool))
                    )
                    if b > 0
                    else 0.0
                    for b in nb
                ]
            )
            * m_
        )
        fl_c = np.minimum(fl, mu)
        r = fl_c * (2.0 * mu - fl_c) / np.maximum(n_eff * mu**2, 1e-300)
        y = np.where(clean, np.log(np.maximum(mu, 1e-300)), np.nan)
        # rotor power shares inside the cluster
        pr = []
        for rr in range(fr.shape[0]):
            b = np.clip(np.rint(k * fr[rr] / df).astype(np.int64), 1, f.size - 2)
            p3 = pmean[t, b - 1] + pmean[t, b] + pmean[t, b + 1] - 3.0 * fl
            pr.append(max(float(p3[clean].mean()), 0.0))
        pr_a = np.asarray(pr)
        share = float(np.sum((pr_a / pr_a.sum()) ** 2)) if pr_a.sum() > 0 else 1.0
        x2 = _scaled_trend(np.log(fb), clean)
        r = np.where(clean, r, 1.0)
        # non-overlapping power windows: every E1_STRIDE-th frame, each offset
        # one composite-likelihood series of weight 1 / E1_STRIDE
        for o in range(E1_STRIDE):
            rows.append(
                dict(
                    k=k,
                    group=int(ST.order_group(k)),
                    y=y[o::E1_STRIDE],
                    x2=x2[o::E1_STRIDE],
                    r=r[o::E1_STRIDE],
                    share=share,
                    weight=1.0 / E1_STRIDE,
                    prominence_db=prom,
                )
            )
    return rows, cnt


def estimate_e1(windows: Sequence[Any], band: tuple[float, float]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    gate = dict(candidates=0, clean_frames=0, frames=0, passed=0)
    for w in windows:
        r, c = e1_series(w, band)
        rows += r
        for key in gate:
            gate[key] += c[key]
    sr = int(windows[0].sr)
    groups = _group_fits(rows, ST.N_FFT / float(sr), lambda g: c_frame(g, sr))
    return dict(
        estimator="E1",
        groups=groups,
        gates=gate
        | dict(
            min_prominence_db=E1_MIN_PROM_DB,
            min_clean_frac=E1_MIN_CLEAN_FRAC,
            clean_rule="(2k+1) d + g0 < f_bar per frame",
            sample_s=ST.N_FFT / float(sr),
            composite_offsets=E1_STRIDE,
        ),
        mean_share=float(np.mean([r["share"] for r in rows])) if rows else float("nan"),
    )


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------


def e2_series(
    win: Any, band: tuple[float, float], *, bw_hz: float = E2_BW_HZ
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-line log envelope-power series of one window from one joint VK solve."""
    from tracking.vk_tracking import VKConfig, _vk_noise_bandwidth, vk_envelopes

    audio = np.atleast_2d(np.asarray(win.audio, dtype=np.float64))
    m_, n_s = audio.shape
    sr = int(win.sr)
    rps = np.atleast_2d(np.asarray(win.rps, dtype=np.float64))
    f = ST.freqs_hz(sr)
    df = float(f[1] - f[0])
    fr = ST.frame_rps(rps, n_s)
    k_max = ST.k_max_for(fr, band)
    cfg = VKConfig(
        fs=float(sr),
        fs_env=E2_FS_ENV,
        bw_hz=bw_hz,
        k_min=1,
        k_max=k_max,
        f_min=band[0],
        f_max=band[1],
    )
    env = vk_envelopes(audio, rps, cfg)
    x = env.x  # (C, L, T_env)
    t_env = env.t_env
    fs_env = float(env.fs_env)
    b_n = _vk_noise_bandwidth(bw_hz, fs_env, 2)
    # per-mic local floor per line, frame grid -> envelope grid
    pmic = np.abs(ST.stft(audio)) ** 2  # (M, N, F)
    t_fr = (ST.frame_starts(n_s) + ST.N_FFT / 2.0) / sr
    stride = max(1, int(round(E2_STEP_S * fs_env)))
    n_off = min(E2_OFFSETS, stride)
    edge = int(round(E2_EDGE_S * fs_env))
    keep = np.arange(edge, t_env.size - edge)
    idx_a = np.clip(np.rint(t_env[keep] * sr).astype(np.int64), 0, n_s - 1)
    r_env = rps[:, idx_a]  # (R, T')
    k_all = np.arange(1, k_max + 1, dtype=np.float64)
    lf_env = k_all[None, :, None] * r_env[:, None, :]  # (R, K, T')
    near = ST.nearest_other(lf_env)
    fb = r_env.mean(axis=0)
    rows = []
    cnt = dict(candidates=0, isolated_samples=0, samples=0, passed=0)
    for li in range(x.shape[1]):
        r, k = int(env.rotor[li]), int(env.k[li])
        fk = lf_env[r, k - 1]
        val = env.valid[li, keep] & (fk >= band[0]) & (fk <= band[1])
        if val.mean() < E2_MIN_VALID_FRAC:
            continue
        cnt["candidates"] += 1
        iso = val & (near[r, k - 1] > 2.0 * bw_hz)
        cnt["samples"] += int(val.sum())
        cnt["isolated_samples"] += int(iso.sum())
        if iso.mean() < E2_MIN_VALID_FRAC:
            continue
        b_fr = np.clip(
            np.rint(k * ST.frame_rps(rps[r : r + 1], n_s)[0] / df).astype(np.int64), 0, f.size - 1
        )
        fl_m = np.stack([ST.local_floor(pmic[c], b_fr[None, :])[0] for c in range(m_)])  # (M, N)
        fl_env = np.stack([np.interp(t_env[keep], t_fr, fl_m[c]) for c in range(m_)])  # (M, T')
        s2 = 4.0 * fl_env * b_n / sr  # complex envelope noise variance per mic
        p = np.abs(x[:, li, keep]) ** 2  # (M, T')
        snr = 10.0 * math.log10(max(p[:, iso].mean(), 1e-300) / max(s2[:, iso].mean(), 1e-300))
        if snr < E2_MIN_SNR_DB:
            continue
        cnt["passed"] += 1
        ptot = p.sum(axis=0)
        r_obs = np.where(iso, 2.0 * (p * s2).sum(axis=0) / np.maximum(ptot**2, 1e-300), 1.0)
        y = np.where(iso, np.log(np.maximum(ptot / m_, 1e-300)), np.nan)
        x2 = _scaled_trend(np.log(fb), iso)
        for o in range(0, stride, stride // n_off):
            rows.append(
                dict(
                    k=k,
                    group=int(ST.order_group(k)),
                    y=y[o::stride],
                    x2=x2[o::stride],
                    r=r_obs[o::stride],
                    share=1.0,
                    weight=1.0 / n_off,
                    snr_db=snr,
                )
            )
    return rows, cnt | dict(dt_s=stride / fs_env)


def estimate_e2(
    windows: Sequence[Any], band: tuple[float, float], *, bw_hz: float = E2_BW_HZ
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    gate = dict(candidates=0, isolated_samples=0, samples=0, passed=0)
    dt = 0.0
    for w in windows:
        r, c = e2_series(w, band, bw_hz=bw_hz)
        rows += r
        dt = float(c["dt_s"])
        for key in gate:
            gate[key] += c[key]
    groups = _group_fits(rows, float(dt), lambda g: c_vk(g, bw_hz, E2_FS_ENV))
    return dict(
        estimator="E2",
        groups=groups,
        gates=gate
        | dict(
            bw_hz=bw_hz,
            fs_env=E2_FS_ENV,
            sample_s=dt,
            isolation="every other line further than 2 bw per sample (else missing)",
            composite_offsets=E2_OFFSETS,
            min_snr_db=E2_MIN_SNR_DB,
        ),
    )


# ---------------------------------------------------------------------------
# E3
# ---------------------------------------------------------------------------

E3_BLOCK_S = 0.5
E3_MAX_TRACK_NOISE_DB = 2.0
E3_MAX_BLOCK_NOISE_DB = 4.0
E3_LAGS = (1,)
E3_MIN_GROUP_TRACKS = 3


def _e3_tracks(
    win: Any, band: tuple[float, float]
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, int]], int]:
    """The incumbent's selected, speed-law-corrected block tracks of one window."""
    from experiments.noise_model import v4_priors as V4
    from experiments.noise_model import wander as W
    from experiments.stochastic_fit.data import Clip, periodogram

    audio = np.atleast_2d(np.asarray(win.audio, dtype=np.float32))
    pg = periodogram(Clip("e3", "e3", audio, np.atleast_2d(win.rps), int(win.sr)), ST.N_FFT, ST.HOP)
    keep_f = pg.freqs <= band[1]
    blocks = W.frame_blocks(pg.times, E3_BLOCK_S)
    lb = W.measure_lines(
        np.asarray(pg.power, dtype=np.float64)[..., keep_f],
        pg.freqs[keep_f],
        pg.rps,
        blocks,
        block_s=E3_BLOCK_S,
    )
    ok = lb.measured() & np.isfinite(lb.s2_emp_micmean)
    med = np.full(ok.shape[:2], np.inf)
    for r, k in zip(*np.nonzero(ok.any(axis=-1)), strict=True):
        med[r, k] = float(np.sqrt(np.median(lb.s2_emp_micmean[r, k][ok[r, k]])))
    sel = lb.resolvable() & lb.dominant() & (med <= E3_MAX_TRACK_NOISE_DB)
    y, s2 = lb.micmean_db(), lb.s2_emp_micmean
    adj = 10.0 * V4.ALPHA_AERO[0] * np.log10(np.maximum(lb.carrier_rev_s, 1e-9) / 80.0)
    out = []
    for r, k in zip(*np.nonzero(sel), strict=True):
        yy = np.where(s2[r, k] <= E3_MAX_BLOCK_NOISE_DB**2, y[r, k], np.nan) - adj[r]
        out.append((int(ST.order_group(int(lb.orders[k]))), yy, s2[r, k], lb.n_blocks))
    return out, int(np.prod(sel.shape))


def _e3_fit(tracks: list[list[tuple[int, np.ndarray, np.ndarray, int]]], g: int | None):
    from experiments.noise_model import wander as W

    mom = W.LagMoments()
    n = 0
    for win_tracks in tracks:
        for gi, yy, s2, nb in win_tracks:
            if g is not None and gi != g:
                continue
            if mom.add(yy, None, s2, n_blocks=nb):
                n += 1
    if n == 0:
        return None, 0
    return W.fit_ou(mom, E3_BLOCK_S, lags=E3_LAGS), n


def _db_to_s2a(sigma2_db2: float) -> float:
    return float(sigma2_db2) * (math.log(10.0) / 20.0) ** 2


def e3_estimate(windows: Sequence[Any], band: tuple[float, float]) -> dict[str, Any]:
    tracks, n_cand = [], 0
    for w in windows:
        t, c = _e3_tracks(w, band)
        tracks.append(t)
        n_cand += c
    pooled, n_pooled = _e3_fit(tracks, None)
    groups = []
    for gi, lab in enumerate(ST.ORDER_GROUP_LABELS):
        fit, n = _e3_fit(tracks, gi)
        if fit is None:
            groups.append(dict(group=lab, n_tracks=0))
            continue
        s2a = 0.0 if fit.clipped else _db_to_s2a(fit.sigma2)
        gam = 1.0 / (2.0 * math.pi * fit.tau_s) if math.isfinite(fit.tau_s) else float("nan")
        loo_s, loo_g = [], []
        for wi in range(len(tracks)):
            f2, n2 = _e3_fit(tracks[:wi] + tracks[wi + 1 :], gi)
            if f2 is None or n2 == 0:
                continue
            loo_s.append(0.0 if f2.clipped else _db_to_s2a(f2.sigma2))
            loo_g.append(1.0 / (2.0 * math.pi * f2.tau_s) if math.isfinite(f2.tau_s) else np.nan)

        def jk(v: list[float]) -> float:
            a = np.asarray(v, dtype=np.float64)
            a = a[np.isfinite(a)]
            if a.size < 2:
                return float("nan")
            return float(math.sqrt((a.size - 1) / a.size * np.sum((a - a.mean()) ** 2)))

        # the incumbent's fallback rule (pooled sigma/tau below MIN_GROUP_TRACKS, clipped -> 0)
        inc_s2a = s2a
        inc_tau = (
            fit.tau_s if (math.isfinite(fit.tau_s) and not fit.clipped and not fit.edge) else None
        )
        if n < E3_MIN_GROUP_TRACKS and pooled is not None:
            inc_s2a = 0.0 if pooled.clipped else _db_to_s2a(pooled.sigma2)
            inc_tau = (
                pooled.tau_s
                if (math.isfinite(pooled.tau_s) and not pooled.clipped and not pooled.edge)
                else None
            )
        groups.append(
            dict(
                group=lab,
                n_tracks=n,
                sigma2_A=s2a,
                gamma_A_hz=gam,
                sigma2_A_se=jk(loo_s),
                gamma_A_hz_se=jk(loo_g),
                clipped=bool(fit.clipped),
                edge=fit.edge,
                incumbent_rule=dict(
                    sigma2_A=inc_s2a,
                    gamma_A_hz=(1.0 / (2.0 * math.pi * inc_tau)) if inc_tau else None,
                    source="group" if n >= E3_MIN_GROUP_TRACKS else "pooled",
                ),
                fit=fit.as_dict(),
            )
        )
    return dict(
        estimator="E3",
        groups=groups,
        gates=dict(
            candidate_tracks=n_cand,
            used_tracks=n_pooled,
            usable_fraction=n_pooled / n_cand if n_cand else float("nan"),
            rule=(
                "november_cruise_fit.measure_wander: 0.5 s blocks, resolvable & dominant & median "
                "block sd <= 2 dB, blocks > 4 dB missing, alpha 5.5 speed law removed, window-"
                "centred lag-1 fit_ou; spec order groups; jackknife over windows"
            ),
        ),
        pooled=None if pooled is None else pooled.as_dict(),
    )
