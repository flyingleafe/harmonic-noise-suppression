"""True FFT numerics and exact-range dataset browser integration (no dload I/O)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import signal

from data_processing import fft_spectrum as core


@pytest.fixture(scope="module")
def server():
    path = Path(__file__).resolve().parents[2] / "docs/explainers/harmonic-noise-datasets/server.py"
    spec = importlib.util.spec_from_file_location("noise_browser_fft_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        del sys.modules[spec.name]


def test_coherent_gain_for_ultrasound_dc_and_nyquist():
    n, sr = 8192, 192000
    t = np.arange(n)
    sine_bin = 2048
    x = 0.12 + 0.25 * np.sin(2 * np.pi * sine_bin * t / n) + 0.09 * (-1.0) ** t
    a = core.hann_fft(x.astype(np.float32))
    assert a.dtype == np.float32
    assert a[[0, sine_bin, -1]] == pytest.approx([0.12, 0.25, 0.09], abs=1e-6)
    f, v, peaks = core.spectrum_band(a, sr / n, 30_000, 70_000, 8, log=True)
    assert peaks[0] == pytest.approx({"hz": 48000, "amplitude": 0.25})
    assert f[np.argmax(v)] == 48000


def test_zoom_finds_a_hidden_local_peak_at_its_original_bin():
    a = np.zeros(2 * core.BLOCK + 800, dtype=np.float32)
    # Neighboring peaks in one wide display bucket, straddling a search block edge.
    a[core.BLOCK] = 0.625
    a[core.BLOCK + 5] = 0.5
    df = 0.125
    f, _, peaks = core.spectrum_band(a, df, 1, len(a) * df, 8)
    assert core.BLOCK * df in f
    assert (core.BLOCK + 5) * df not in f
    assert [p["hz"] for p in peaks] == [core.BLOCK * df, (core.BLOCK + 5) * df]
    f, v, peaks = core.spectrum_band(a, df, (core.BLOCK + 4) * df, (core.BLOCK + 7) * df, 8)
    assert f == [(core.BLOCK + k) * df for k in range(4, 8)]
    assert v == [0.0, 0.5, 0.0, 0.0]
    assert peaks == [{"hz": (core.BLOCK + 5) * df, "amplitude": 0.5}]


@pytest.mark.parametrize("ratio", [Fraction(160, 441), Fraction(160, 79)])
def test_rational_resampling_matches_single_globally_anchored_polyphase(monkeypatch, ratio):
    monkeypatch.setattr(core, "BLOCK", 1013)
    x = np.random.default_rng(17).standard_normal(20_031, dtype=np.float32)
    ref = signal.resample_poly(x, ratio.numerator, ratio.denominator)
    end = len(ref)
    for a, b in [(0, end), (1903, end - 100), (end - 157, end)]:
        lo, hi = core.resample_bounds(a, b, len(x), ratio)
        blocks = (x[p : min(p + 197, hi)] for p in range(lo, hi, 197))
        actual = np.concatenate(list(core.resampled_blocks(blocks, a, b, len(x), ratio)))
        np.testing.assert_allclose(actual, ref[a:b], atol=2e-6, rtol=1e-6)


def _browser(server, monkeypatch, fields, entries=None, tracks="audio", *, annotated=False):
    if entries is not None:
        fields = {"_frame": json.dumps({"frame": {"entries": entries}}).encode(), **fields}
    pack = b"prefix" + b"".join(fields.values()) + b"never read this tail"
    ranges = []
    off = len(b"prefix")
    for data in fields.values():
        ranges.append((off, len(data)))
        off += len(data)
    name, version, key = "fixture", "a" * 64, "take with spaces"
    index = server.DatasetIndex(
        name,
        version,
        [("digest", len(pack))],
        tuple(fields),
        [key],
        np.array([0]),
        np.array([ranges]),
        None,
        0.0,
    )

    class Store:
        reads = []

        def index(self, dataset, ver):
            assert (dataset, ver) == (name, version)
            return index

        def current(self):
            return server.FetchLog()

        def read(self, digest, size, a, b):
            assert digest == "digest" and size == len(pack)
            assert len(b"prefix") <= a < b <= off
            assert b - a <= server.SPECTRUM_READ_BYTES
            self.reads.append((a, b))
            return pack[a:b]

    store = Store()
    browser = server.Browser(store)
    entry = SimpleNamespace(family=server.RAW_FAMILY if annotated else "test", tracks=tracks)
    monkeypatch.setattr(browser, "entry_for", lambda dataset: None if annotated else entry)
    if annotated:

        def raw_entry(dataset, ver, sample):
            assert (dataset, ver, sample) == (name, version, key)
            return entry

        monkeypatch.setattr(browser.conditions, "raw_entry", raw_entry)
    return browser, store, index, {"dataset": name, "version": version, "key": key}


def _grid(x, sr, t0_ticks):
    return {
        "kind": "series",
        "dims": ["channel", "time"],
        "indexes": {
            "time": {
                "type": "grid",
                "sr_num": sr.numerator,
                "sr_den": sr.denominator,
                "size": x.shape[-1],
                "t_start_ticks": t0_ticks,
            }
        },
    }


def _npy(x):
    out = io.BytesIO()
    np.save(out, x)
    return out.getvalue()


def test_exact_frame_and_zoom_reads_only_selected_native_channel(server, monkeypatch):
    n, sr = 96_001, Fraction(384_001, 2)
    x = np.vstack([np.zeros(n), np.sin(2 * np.pi * 3072 * np.arange(n) / 16384)])
    x = np.rint(8192 * x).astype("<i2")
    raw = _npy(x)
    browser, store, idx, q = _browser(
        server,
        monkeypatch,
        {"audio": raw},
        {"audio": _grid(x, sr, 10_250_000_000)},
    )
    q |= {"role": "audio", "ch": "1", "mode": "frame", "center": "10.5", "window_s": "0.07"}
    first = json.loads(browser.spectrum(q))
    t0 = Fraction("10.25")
    a, b = core.sample_span(n, sr, t0, Fraction("10.5"), Fraction("0.07"))
    assert first["samples"] == first["n_fft"] == b - a
    assert first["sr"] == float(sr)
    assert first["start_s"] == float(t0 + a / sr)
    assert first["end_s"] == float(t0 + b / sr)
    assert first["source_start_s"] == float(t0)
    assert first["peaks"][0]["hz"] == pytest.approx(float(sr) * 3072 / 16384, abs=15)
    assert first["peaks"][0]["amplitude"] == pytest.approx(0.25, abs=0.012)
    _, _, off, _ = idx.locate(0, "audio")
    data0, _ = server.parse_npy_header(raw[:4096])
    assert store.reads[-1] == (off + data0 + 2 * (n + a), off + data0 + 2 * (n + b))
    store.reads.clear()
    zoom = json.loads(browser.spectrum(q | {"fmin": "35000", "fmax": "37000", "axis": "log"}))
    assert zoom["cached"] and not store.reads
    assert zoom["peaks"][0] == first["peaks"][0]


def test_se_tracks_decode_mixture_target_and_subtraction(server, monkeypatch):
    n, sr = 9600, Fraction(96_000)
    t = np.arange(n)
    clean = (0.25 * np.sin(2 * np.pi * 40 * t / n)).astype(np.float32)
    noise = (0.125 * np.sin(2 * np.pi * 2050 * t / n)).astype(np.float32)
    a = np.asfortranarray(np.stack([np.zeros(n, dtype=np.float32), clean + noise]))
    b = np.ascontiguousarray(np.stack([np.zeros(n, dtype=np.float32), clean]))
    browser, _, _, q = _browser(
        server,
        monkeypatch,
        {"mixture": _npy(a), "target": _npy(b)},
        {"mixture": _grid(a, sr, 0), "target": _grid(b, sr, 0)},
        tracks="se",
    )
    q |= {"mode": "overall", "ch": "1", "role": "mixture"}
    for track, expected in [(0, [400, 20500]), (1, [400]), (2, [20500])]:
        body = json.loads(browser.spectrum(q | {"track": str(track)}))
        assert [p["hz"] for p in body["peaks"] if p["amplitude"] > 0.01] == expected


def test_whole_record_wav_reads_past_both_excerpt_caps(server, monkeypatch):
    n, sr = 4_500_000, 96_000
    x = np.zeros(n, dtype=np.float32)
    x[-50_000:] = 0.5
    data = io.BytesIO()
    server.sf.write(data, x, sr, format="WAV", subtype="PCM_16")
    browser, store, idx, q = _browser(server, monkeypatch, {"wav": data.getvalue()}, annotated=True)
    q |= {"mode": "overall", "role": "wav", "points": "9"}
    # The same full-size request under a tighter budget fails before any PCM reads.
    with monkeypatch.context() as limits:
        limits.setattr(server, "spectrum_memory_budget", lambda **_kw: 1 << 20)
        with pytest.raises(server.ApiError) as err:
            browser.spectrum(q)
        assert err.value.status == 413 and "MiB" in str(err.value) and "16 kHz" in str(err.value)
        assert (
            len(store.reads) == 1 and store.reads[0][1] - store.reads[0][0] == server.WAV_HEAD_BYTES
        )
    store.reads.clear()
    body = json.loads(browser.spectrum(q))
    assert body["samples"] == body["n_fft"] == n > server.MAX_EXCERPT_SAMPLES
    assert body["end_s"] == n / sr > server.MAX_DUR_S
    assert max(body["amplitude"]) > 0
    _, _, off, size = idx.locate(0, "wav")
    assert store.reads[-1][1] == off + size
    assert len(store.reads) > 2


def test_log_only_refuses_audio_analysis(server, monkeypatch):
    browser, store, _, q = _browser(
        server, monkeypatch, {}, {"motors": {"kind": "value", "value": 0}}
    )
    with pytest.raises(server.ApiError) as err:
        browser.spectrum(q | {"mode": "overall"})
    assert err.value.status == 422 and len(store.reads) == 1


def test_whole_16k_grid_keeps_output_before_fractional_source_end(server, monkeypatch):
    sr = Fraction(192_000)
    x = np.array([[0.75]], np.float32)
    browser, _, _, q = _browser(
        server,
        monkeypatch,
        {"audio": _npy(x)},
        {"audio": _grid(x, sr, 0)},
    )
    body = json.loads(browser.spectrum(q | {"mode": "overall", "rate": "16k"}))
    assert body["samples"] == body["n_fft"] == 1
    assert body["source_end_s"] == 1 / 192_000 and body["end_s"] == 1 / 16_000
    assert body["freq_hz"] == [0.0] and body["amplitude"][0] > 0
