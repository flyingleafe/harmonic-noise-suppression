"""Exact synthetic rotor-line generator for the structure measurements' tests and controls.

Per (rotor ``r``, order ``k``) a line on the label carrier, with the v4 model's
stochastic factors (``data_processing.noise_model.render._render_noise_v4``)::

    x_m(t) = g_m sqrt(2 P_rk) exp(a_rk(t) - sigma2_A) cos(k Phi_r(t) + k theta_r(t) + psi_rk(t) + alpha_mrk)

* ``Phi_r = 2 pi int f_r`` the label phase (:func:`utils.demod.carrier_phase`);
* ``a_rk`` a stationary log-amplitude OU (variance ``sigma2_amp``, rate
  ``gamma_amp_hz``: autocorrelation ``exp(-2 pi gamma |tau|)``); the
  ``- sigma2_amp`` keeps ``P_rk`` the MEAN power;
* ``psi_rk`` a stationary, bounded phase OU (``sigma2_phase``, ``gamma_phase_hz``);
* ``theta_r`` ONE integrated-OU shaft phase per rotor (``Shaft``: stationary
  rate-error sd ``sigma_nu`` rad/s, rate ``lam`` 1/s), loaded by ``k``
  (:func:`data_processing.noise_model.ou.simulate_state`, exact transition);
* ``alpha_mrk`` a fixed uniform start phase per microphone, ``g_m`` an optional
  per-microphone gain (dB).

The OU factors are drawn on a 1 kHz envelope grid and interpolated linearly to
the audio grid (the renderer's envelope rate). The floor is Gaussian noise of
periodogram level ``level_db`` at 1 kHz (white noise of variance ``s^2`` reads
``s^2`` in :func:`experiments.stochastic_fit.data.periodogram`), optionally
tilted in dB per octave, and either independent per microphone or with a set
real coherence ``c`` between every pair (``sqrt(c)`` common + ``sqrt(1-c)`` own).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from data_processing.noise_model.ou import simulate_state
from utils.demod import carrier_phase

__all__ = ["ENV_RATE_HZ", "Floor", "Line", "Shaft", "ou_path", "render"]

#: Envelope grid of the slow factors (the v4 renderer's).
ENV_RATE_HZ = 1000


@dataclass(frozen=True)
class Line:
    rotor: int
    order: int
    level_db: float
    sigma2_amp: float = 0.0
    gamma_amp_hz: float = 1.0
    sigma2_phase: float = 0.0
    gamma_phase_hz: float = 1.0


@dataclass(frozen=True)
class Floor:
    level_db: float = -40.0
    tilt_db_per_oct: float = 0.0
    coherence: float = 0.0


@dataclass(frozen=True)
class Shaft:
    sigma_nu: float = 0.0  # rad/s, stationary sd of the shaft rate error
    lam: float = 1.0  # 1/s


def ou_path(
    rng: np.random.Generator, sigma2: float, gamma_hz: float, n: int, dt: float
) -> np.ndarray:
    """``(n,)`` stationary OU, variance ``sigma2``, autocorrelation ``exp(-2 pi gamma |tau|)``."""
    from scipy.signal import lfilter

    if sigma2 <= 0.0:
        return np.zeros(n)
    rho = math.exp(-2.0 * math.pi * gamma_hz * dt)
    sd = math.sqrt(sigma2)
    drive = sd * math.sqrt(1.0 - rho * rho) * rng.standard_normal(n)
    drive[0] = sd * rng.standard_normal()
    out: np.ndarray = lfilter([1.0], [1.0, -rho], drive)  # pyright: ignore[reportAssignmentType]
    return out


def _shaped_noise(
    rng: np.random.Generator, shape: tuple[int, int], sr: int, tilt: float
) -> np.ndarray:
    """Unit-variance-at-1-kHz Gaussian noise, power tilted ``tilt`` dB per octave."""
    z = rng.standard_normal(shape)
    if tilt == 0.0:
        return z
    f = np.fft.rfftfreq(shape[-1], 1.0 / sr)
    gain = (np.maximum(f, 10.0) / 1000.0) ** (tilt / (20.0 * math.log10(2.0)))
    return np.fft.irfft(np.fft.rfft(z, axis=-1) * gain, n=shape[-1], axis=-1)


def render(
    rps: np.ndarray,
    lines: Sequence[Line],
    *,
    sr: int = 16000,
    n_mics: int = 1,
    floor: Floor | None = None,
    shaft: Shaft | Sequence[Shaft] | None = None,
    mic_gain_db: Sequence[float] | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """``(audio (M, T), truth)`` for label tracks ``rps`` ``(R, T)`` rev/s on the audio grid.

    ``truth`` holds the drawn paths: ``theta`` ``(R, T)`` (rad), ``nu`` ``(R, T)``
    (rad/s), per line ``a`` and ``psi`` on the envelope grid, ``alpha`` ``(L, M)``.
    """
    rps = np.atleast_2d(np.asarray(rps, dtype=np.float64))
    n_rot, n = rps.shape
    rng = np.random.default_rng(seed)
    floor = floor or Floor()
    shafts = [shaft] * n_rot if shaft is None or isinstance(shaft, Shaft) else list(shaft)
    dt = 1.0 / sr
    theta = np.zeros((n_rot, n))
    nu = np.zeros((n_rot, n))
    for r, sh in enumerate(shafts):
        if sh is not None and sh.sigma_nu > 0.0:
            th, v = simulate_state(
                rng.standard_normal((n, 2)), lam=sh.lam, sigma=sh.sigma_nu, dt=dt
            )
            theta[r], nu[r] = th, v
    phase = np.stack([carrier_phase(rps[r], sr) for r in range(n_rot)]) + theta
    gains = np.zeros(n_mics) if mic_gain_db is None else np.asarray(mic_gain_db, dtype=np.float64)
    g_lin = 10.0 ** (gains / 20.0)
    hop_env = sr // ENV_RATE_HZ
    n_env = n // hop_env + 2
    t_env = np.arange(n_env) * hop_env
    t = np.arange(n)
    audio = np.zeros((n_mics, n))
    alphas = rng.uniform(0.0, 2.0 * math.pi, size=(len(lines), n_mics))
    a_paths, psi_paths = [], []
    for i, ln in enumerate(lines):
        a = ou_path(rng, ln.sigma2_amp, ln.gamma_amp_hz, n_env, hop_env * dt)
        psi = ou_path(rng, ln.sigma2_phase, ln.gamma_phase_hz, n_env, hop_env * dt)
        a_paths.append(a)
        psi_paths.append(psi)
        amp = math.sqrt(2.0 * 10.0 ** (ln.level_db / 10.0)) * np.exp(
            np.interp(t, t_env, a) - ln.sigma2_amp
        )
        ph = ln.order * phase[ln.rotor] + np.interp(t, t_env, psi)
        for m in range(n_mics):
            audio[m] += g_lin[m] * amp * np.cos(ph + alphas[i, m])
    s = 10.0 ** (floor.level_db / 20.0)
    c = float(np.clip(floor.coherence, 0.0, 1.0))
    own = _shaped_noise(rng, (n_mics, n), sr, floor.tilt_db_per_oct)
    if c > 0.0:
        common = _shaped_noise(rng, (1, n), sr, floor.tilt_db_per_oct)
        audio += s * (math.sqrt(c) * common + math.sqrt(1.0 - c) * own)
    else:
        audio += s * own
    truth = dict(
        theta=theta, nu=nu, a=a_paths, psi=psi_paths, alpha=alphas, env_rate_hz=ENV_RATE_HZ
    )
    return audio, truth
