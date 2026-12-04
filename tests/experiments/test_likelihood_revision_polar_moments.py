"""Focused waveform-level and circular-algebra regressions for polar moments."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.likelihood_revision import groups
from experiments.likelihood_revision import matched_modulation as MM
from experiments.likelihood_revision import structure as ST
from experiments.likelihood_revision.data import FRAME_STRIDE, Window
from experiments.likelihood_revision.polar_moments import (
    _circular_lag,
    _closure,
    make_plan,
    observe,
)
from experiments.stochastic_fit.data import Clip, periodogram
from utils.demod import carrier_phase

BAND = (30.0, 7900.0)


def _window(audio: np.ndarray, rps: np.ndarray) -> Window:
    return Window("fixture", "fit", "fixture", 0.0, audio.shape[-1] / ST.SR, ST.SR, audio, rps)


def _gains(mics: int) -> np.ndarray:
    return np.ones((mics, ST.N_FFT // 2 + 1))


def test_separated_waveform_am_does_not_change_unit_phase_but_pm_does() -> None:
    n_frames = 22
    # Hop between analysis bins to exercise the label path without the
    # off-bin neighbor and conjugate leakage of a chirp in a finite Hann.
    bins = 22 + (7 * np.arange(n_frames)) % 11
    rps = (bins * (ST.SR / ST.N_FFT)).repeat(ST.N_FFT)
    phi = carrier_phase(rps, ST.SR)
    lfo = np.sin(0.7 * np.arange(n_frames)).repeat(ST.N_FFT)
    parent = np.cos(phi)
    baseline = (parent + np.cos(2.0 * phi))[None, :]
    am = (parent + np.exp(0.7 * lfo) * np.cos(2.0 * phi))[None, :]
    pm = (parent + np.cos(2.0 * phi + 0.8 * lfo))[None, :]
    plan = make_plan(
        _window(baseline, rps[None, :]), band_hz=BAND, visible_orders=[1, 2], gain=_gains(1)
    )
    base = observe(plan, baseline)[0]
    am_features = observe(plan, am)[0]
    pm_features = observe(plan, pm)[0]
    assert am_features[0] > base[0] + 0.1
    np.testing.assert_allclose(base[1:], 0.0, atol=1e-9)
    np.testing.assert_allclose(am_features[1:], base[1:], atol=1e-9)
    np.testing.assert_allclose(observe(plan, 3.0 * am)[0, 1:], am_features[1:], atol=1e-12)
    assert np.all(pm_features[1:] > am_features[1:] + 0.02)


def test_closure_cancels_common_shaft_in_exact_phasors() -> None:
    t = np.arange(22)
    parent = np.exp(0.15j * np.stack([np.cos(t), np.sin(t)]))
    child = np.exp(0.2j * np.stack([np.sin(0.6 * t), np.cos(0.6 * t)]))
    shaft = np.exp(1j * np.sin(0.9 * t))
    closed = _closure(child, parent)
    shaken = _closure(child * shaft**2, parent * shaft)
    np.testing.assert_allclose(shaken, closed, atol=1e-14)
    np.testing.assert_allclose(_circular_lag(shaken, 1), _circular_lag(closed, 1), atol=1e-14)
    assert np.all(_circular_lag(child * shaft**2, 1) > _circular_lag(child, 1) + 0.2)


def test_cluster_feature_matches_incumbent_thinned_periodogram() -> None:
    # Leave complete overlapping frames past the last complete disjoint frame.
    n = 17 * ST.N_FFT + 3 * ST.HOP + 19
    rng = np.random.default_rng(18)
    audio = rng.normal(size=(2, n))
    rps = np.vstack([np.linspace(79.3, 96.1, n), np.linspace(103.2, 89.7, n)])
    gain = np.vstack([np.linspace(0.5, 2.0, 1025), np.linspace(3.0, 0.4, 1025)])
    orders = [1, 3, 4, 8, 10, 20]
    plan = make_plan(_window(audio, rps), band_hz=BAND, visible_orders=orders, gain=gain)

    pg = periodogram(Clip("fixture", "fixture", audio, rps, ST.SR), ST.N_FFT, ST.HOP)
    bins = (BAND[0] <= pg.freqs) & (pg.freqs <= BAND[1])
    p = pg.power[:, ::FRAME_STRIDE, :][:, :, bins] * gain[:, None, bins]
    kind, index = groups.cell_kinds(pg.freqs[bins], pg.rps[:, ::FRAME_STRIDE], pg.df)
    y, _ = MM.cluster_log_power(p.mean(axis=0), kind, index, orders)
    chain, _, _ = MM.chain_lag1(y, np.zeros(y.shape[0], dtype=np.int64))
    expected = [row["m"] for row in MM.class_means(chain, orders, orders)]
    np.testing.assert_allclose(observe(plan, audio)[:, 0], expected, atol=1e-12)


@pytest.mark.parametrize("orders", [[2], [1, 2]])
def test_single_mic_and_missing_parent_or_classes(orders: list[int]) -> None:
    t = np.arange(16 * ST.N_FFT) / ST.SR
    rps = np.full((1, t.size), 125.0)
    lfo = np.sin(np.arange(16)).repeat(ST.N_FFT)
    tone = np.cos(2.0 * np.pi * 250.0 * t + lfo)
    mono = tone[None, :]
    # Order 1 is outside the band even if training called it visible.
    band = (200.0, 1000.0)
    plan = make_plan(_window(mono, rps), band_hz=band, visible_orders=orders, gain=_gains(1))
    value = observe(plan, mono)
    assert np.all(value[0, 1:3] > 0.0)
    assert np.isnan(value[0, 3])
    assert np.isnan(value[1:]).all()

    # Opposite mic phases must not cancel; all three valid mics count equally
    # and the silent mic is not an observation that can dilute the result.
    steady = np.cos(2.0 * np.pi * 250.0 * t)
    multichannel = np.stack([tone, -tone, steady, np.zeros_like(tone)])
    multi = make_plan(
        _window(multichannel, rps), band_hz=band, visible_orders=orders, gain=_gains(4)
    )
    np.testing.assert_allclose(
        observe(multi, multichannel)[:, 1:], (2.0 / 3.0) * value[:, 1:], atol=1e-12
    )


def test_lag_four_cannot_bridge_an_invalid_frame_to_reach_eight_pairs() -> None:
    t = np.arange(15 * ST.N_FFT) / ST.SR
    rps = np.full((1, t.size), 125.0)
    audio = np.cos(2.0 * np.pi * 250.0 * t)[None, :]
    audio[:, 7 * ST.N_FFT : 8 * ST.N_FFT] = 0.0
    plan = make_plan(_window(audio, rps), band_hz=BAND, visible_orders=[2], gain=_gains(1))
    value = observe(plan, audio)
    assert np.isfinite(value[0, 1])  # 12 lag-1 pairs over the two 7-frame spans
    assert np.isnan(value[0, 2])  # only 6 lag-4 pairs
