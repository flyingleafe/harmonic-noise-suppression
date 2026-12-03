"""Label-validity gate and the D3SET hover-label helpers (``experiments.likelihood_revision.labels``)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.likelihood_revision import labels as L

SR = 16000
BAND = 3600.0


def _harmonic_window(
    true_scale: float, seed: int = 0, dur: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """Two-microphone blade-pass comb of one 2-blade rotor in white noise.
    Returns ``(audio (2, T), label (1, T))``; the rotor turns at
    ``true_scale x label``."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    label = 100.0 + 0.5 * np.sin(2 * np.pi * 0.2 * t)
    phase = 2 * np.pi * np.cumsum(true_scale * label) / SR
    clean = np.zeros_like(t)
    for m in range(1, 19):
        clean += (1.0 / np.sqrt(m)) * np.cos(L.BLADES * m * phase + rng.uniform(0, 2 * np.pi))
    audio = clean[None, :] + 0.5 * rng.standard_normal((2, len(t)))
    return audio, label[None, :]


def test_scan_grid_holds_one() -> None:
    s = L.scan_scales(0.02, 0.0002)
    assert len(s) == 201
    assert s[100] == 1.0
    assert s[0] == pytest.approx(0.98) and s[-1] == pytest.approx(1.02)


def test_gate_finds_a_one_percent_label_error() -> None:
    audio, label = _harmonic_window(1.01)
    g = L.comb_gate(audio, SR, label, blades=L.BLADES, band_hz=BAND)
    assert abs(g.s_hat()[0] - 1.01) <= 0.0004
    assert abs(g.c_one()[0]) < 0.5
    assert g.c_hat()[0] > 3.0
    # every blade-pass harmonic whose line stays under the band at s = 1.02
    assert g.n_harmonics[0] == int(BAND // (2 * 1.02 * label[0, :SR].mean()))
    assert g.pooled()["s_hat"] == g.s_hat()[0]


def test_gate_exact_labels() -> None:
    audio, label = _harmonic_window(1.0, seed=1)
    g = L.comb_gate(audio, SR, label, blades=L.BLADES, band_hz=BAND)
    assert abs(g.s_hat()[0] - 1.0) <= 0.0004
    assert g.c_one()[0] > 3.0
    assert g.c_one()[0] == pytest.approx(g.c_hat()[0], abs=0.05)


def test_gate_rotor_without_harmonics_is_nan() -> None:
    audio, label = _harmonic_window(1.0, seed=2)
    rps = np.vstack([label, np.zeros_like(label)])
    g = L.comb_gate(audio, SR, rps, blades=L.BLADES, band_hz=BAND)
    assert np.isnan(g.curves[1]).all() and np.isnan(g.s_hat()[1])
    assert g.pooled()["s_hat"] == g.s_hat()[0]
    s = g.summary(L.close_groups(g.f_mean))
    assert s["c1"][1] is None


def _bumps(s: np.ndarray, *peaks: tuple[float, float]) -> np.ndarray:
    out = np.zeros_like(s)
    for p, c in peaks:
        out += c * np.exp(-0.5 * ((s - p) / 0.001) ** 2)
    return out


def test_seed_scales_keep_rotors_on_distinct_combs() -> None:
    s = L.scan_scales(0.05, 0.0002)
    curves = np.stack(
        [
            _bumps(s, (1.02, 2.0), (0.99, 1.0)),  # 102.0 or 99.0 rev/s
            _bumps(s, (0.99, 1.5), (1.01, 0.8)),  # 101.97 (clashes with 102.0) or 104.03
            _bumps(s, (1.01, 0.3)),  # below VISIBLE_C
            _bumps(s, (1.0, 3.0)),  # no flight scale
        ]
    )
    g = L.GateResult(s, curves, np.array([100.0, 103.0, 80.0, 90.0]), 7, np.array([18] * 4))
    flight = np.array([1.005, 1.0, 1.01, np.nan])
    seed, vis = L.seed_scales(g, flight, half=0.02)
    np.testing.assert_array_equal(vis, [True, True, False, False])
    np.testing.assert_allclose(seed, [1.02, 1.01, 1.0, 1.0], atol=1e-9)
    # the per-rotor argmax would have put rotors 0 and 1 on one comb
    assert abs(g.s_hat()[0] * 100.0 - g.s_hat()[1] * 103.0) < L.MIN_SEED_SEP_REV_S
    # the seed range keeps a rotor off a comb far from its flight scale
    seed, _ = L.seed_scales(g, np.array([0.99, 0.99, 1.01, np.nan]), half=0.015)
    np.testing.assert_allclose(seed[:2], [0.99, 0.99], atol=1e-9)


def test_seed_scales_let_rotors_expected_together_share_a_comb() -> None:
    s = L.scan_scales(0.05, 0.0002)
    curves = np.stack([_bumps(s, (1.0, 2.0)), _bumps(s, (0.99, 2.0))])
    g = L.GateResult(s, curves, np.array([100.0, 101.0]), 7, np.array([18, 18]))
    seed, vis = L.seed_scales(g, np.array([1.0, 0.99]))
    assert vis.all()
    np.testing.assert_allclose(seed, [1.0, 0.99], atol=1e-9)  # 100.0 and 99.99 rev/s


def test_flight_scales_pool_the_calibration() -> None:
    s = L.scan_scales(0.05, 0.0002)
    # the rotor's own comb at 0.98 in both windows; the partner's (stronger) moves
    gates = [
        L.GateResult(
            s, _bumps(s, (0.98, 1.0), (1.025, 1.6))[None], np.array([100.0]), 7, np.array([18])
        ),
        L.GateResult(
            s, _bumps(s, (0.98, 1.0), (1.010, 1.6))[None], np.array([100.0]), 7, np.array([18])
        ),
    ]
    flight, best = L.flight_scales(gates)
    assert flight[0] == pytest.approx(0.98)
    assert best[0] == pytest.approx(1.0, abs=0.01)
    none, _ = L.flight_scales(gates, visible=2.0)
    assert np.isnan(none[0])


def test_close_groups() -> None:
    assert L.close_groups(np.array([100.0, 120.0, 100.5, 121.0])) == [[0, 2], [1, 3]]
    assert L.close_groups(np.array([100.0, 102.0, 104.0])) == [[0], [1], [2]]
    assert L.close_groups(np.array([100.0, 100.9, 101.8])) == [[0, 1, 2]]


def test_pair_report() -> None:
    cmd = np.array([[119.0, 119.0], [122.0, 122.0], [81.0, 81.0], [83.0, 83.0]])
    ref = np.array([[118.0, 118.5], [120.0, 119.0], [80.0, 80.0], [82.5, 82.0]])
    rep = L.pair_report(ref, cmd)
    assert rep["pairs"] == [[0, 1], [2, 3]]
    assert rep["min_sep"] == [0.5, 2.0]
    assert rep["order_kept"] == [True, True]
    swapped = ref[[1, 0, 2, 3]]
    assert L.pair_report(swapped, cmd)["order_kept"] == [False, True]


def test_d3_reader_drops_na_rows(tmp_path) -> None:
    p = tmp_path / "actuator.csv"
    p.write_text(
        "MOTOR_1;MOTOR_2;MOTOR_3;MOTOR_4;TIMESTAMP\n"
        "200.0;210.0;160.0;170.0;0.0\n"
        '"N/A";210.0;160.0;170.0;8.0\n'
        "202.0;212.0;162.0;172.0;16.0\n"
    )
    tab = L._read_table(p)
    np.testing.assert_array_equal(tab[:, -1], [0.0, 16.0])
    assert tab.shape == (2, 5)


def test_d3_reader_matches_incumbent_source() -> None:
    """The generalised reader reads the incumbent flight exactly as
    ``data._d3_source`` does (runs only where its pinned files are cached)."""
    from experiments.likelihood_revision import data as D

    src = L._source_dir(D.CASE_SPECS["d3set"].recording)
    if not all((src / n).is_file() for n in L._D3_FILES):
        pytest.skip("incumbent D3SET source not cached")
    audio, sr, t, tracks, flying_t, flying = D._d3_source()
    rec = L.d3_recording(D.CASE_SPECS["d3set"].recording)
    assert rec.sr == sr
    np.testing.assert_array_equal(rec.audio, audio)
    np.testing.assert_array_equal(rec.t, t)
    np.testing.assert_array_equal(rec.tracks, tracks)
    np.testing.assert_array_equal(rec.flying_t, flying_t)
    np.testing.assert_array_equal(rec.flying, flying)


def test_committed_hover_labels() -> None:
    if not L.LABELS_ASSET.is_file():
        pytest.skip("d3hover_labels.npz not built")
    lab = L.load_hover_labels()
    assert len(lab) == len(L.D3HOVER_FIT) + len(L.D3HOVER_HELDOUT)
    for row in lab:
        assert row["rps"].shape == row["command"].shape
        assert row["rps"].shape[0] == 4
        n = row["rps"].shape[1]
        assert n == pytest.approx(row["dur"] * row["rate_hz"], abs=1)
        assert np.all(np.isfinite(row["rps"]))
        # a label correction, not another rotor: the window means stay within the
        # calibration (up to -4.7 % on rotor 3) plus the refiner's move
        ratio = row["rps"].mean(axis=1) / row["command"].mean(axis=1)
        assert np.all(np.abs(ratio - 1.0) <= 0.07)
        assert set(row["method"]) <= {"fvk+scale", "scale", "scale(merge)", "median-scale"}
