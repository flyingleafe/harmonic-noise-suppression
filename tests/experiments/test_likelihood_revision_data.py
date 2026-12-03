"""Data contract of :mod:`experiments.likelihood_revision.data` on a synthetic stub
(no dataset, no network): window shapes, the pool, the frame bookkeeping."""

from __future__ import annotations

import hashlib
import multiprocessing
import time
from pathlib import Path

import numpy as np
import pytest

from experiments.likelihood_revision import data as D

PAYLOAD = bytes(range(256)) * 4096  # 1 MiB
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


def _slow_download(part: Path, calls: Path) -> None:
    """Writes ``PAYLOAD`` in chunks with pauses (a reader without the lock
    would see a partial file) and logs one line per call."""
    with calls.open("a") as f:
        f.write("call\n")
    with part.open("wb") as f:
        for i in range(0, len(PAYLOAD), 1 << 18):
            f.write(PAYLOAD[i : i + (1 << 18)])
            f.flush()
            time.sleep(0.05)


def _fetch_worker(target: str, calls: str, barrier: object, out: object) -> None:
    barrier.wait()  # type: ignore[attr-defined]
    path = D._atomic_fetch(
        Path(target), PAYLOAD_SHA, lambda p: _slow_download(p, Path(calls)), size=len(PAYLOAD)
    )
    out.put(hashlib.sha256(path.read_bytes()).hexdigest())  # type: ignore[attr-defined]


def test_atomic_fetch_two_processes(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("fork")
    target, calls = tmp_path / "src" / "drone.wav", tmp_path / "calls.txt"
    barrier, out = ctx.Barrier(2), ctx.Queue()
    procs = [
        ctx.Process(target=_fetch_worker, args=(str(target), str(calls), barrier, out))
        for _ in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
    assert [p.exitcode for p in procs] == [0, 0]
    assert sorted(out.get(timeout=5) for _ in procs) == [PAYLOAD_SHA, PAYLOAD_SHA]
    assert calls.read_text().count("call") == 1  # the second worker found the target
    assert not target.with_name(target.name + ".part").exists()


def test_atomic_fetch_retries_then_fails(tmp_path: Path) -> None:
    target = tmp_path / "f.bin"
    tries: list[int] = []

    def flaky(part: Path) -> None:
        tries.append(1)
        part.write_bytes(PAYLOAD[:-1] if len(tries) < 2 else PAYLOAD)

    assert D._atomic_fetch(target, PAYLOAD_SHA, flaky).read_bytes() == PAYLOAD
    assert len(tries) == 2
    with pytest.raises(ValueError, match="after 3 attempts"):
        D._atomic_fetch(tmp_path / "g.bin", PAYLOAD_SHA, lambda p: p.write_bytes(b"x"))
    assert not (tmp_path / "g.bin").exists() and not (tmp_path / "g.bin.part").exists()


def _stub_windows(case: str, split: str) -> list[D.Window]:
    rng = np.random.default_rng(0 if split == "fit" else 1)
    sr, dur = D.SR, 1.0
    n = int(sr * dur)
    starts = (10.0, 20.0) if split == "fit" else (30.0,)
    out = []
    for i, s in enumerate(starts):
        rps = np.stack([np.full(n, f) for f in (70.0, 71.0, 72.5, 69.0)])
        lines = sum(
            0.1 / k * np.sin(2 * np.pi * k * np.cumsum(rps[r]) / sr + r)
            for r in range(4)
            for k in range(1, 9)
        )
        audio = np.stack([lines + 0.01 * rng.standard_normal(n) for _ in range(2)])
        tag = "fit" if split == "fit" else "holdout"
        out.append(
            D.Window(
                case, split, "FLY018", s, dur, sr, audio, rps, f"FLY018_{tag}{i + 1}@{s:.3f}+1"
            )
        )
    return out


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 8)


def test_window_contract(stubbed: None) -> None:
    wins = D.load_windows("nov18", "fit")
    assert len(wins) == 2
    for w in wins:
        assert w.audio.dtype == np.float64 and w.audio.shape == (2, w.sr)
        assert w.rps.shape == (4, w.audio.shape[1])


@pytest.mark.parametrize("split", ["fit", "heldout"])
def test_build_case_shapes(stubbed: None, split: str) -> None:
    cc = D.build_case("nov18", split, device="cpu")
    b = cc.batch
    m, n_c, f = b.power.shape
    assert m == 2 and cc.frame_window.shape == (n_c,)
    assert cc.frame_rps.shape == (4, n_c)
    assert np.allclose(cc.frame_rps[0], 70.0)
    assert cc.data.k_max <= 8 and b.k_max == cc.data.k_max
    assert cc.m_eff.shape == (f,) and np.all((cc.m_eff >= 0.99) & (cc.m_eff <= 2.0 + 1e-9))
    assert cc.meta["n_cells"] == b.n_cells and cc.meta["split"] == split
    assert cc.gains is not None and b.chunk_frames == D.CHUNK_FRAMES
    assert cc.meta["sr_work"] == 32000 and cc.meta["nyquist_ok"]


def test_m_eff_limits() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal(16000 * 4)
    same = D.Window("md2", "fit", "r", 0.0, 4.0, 16000, np.stack([x, x, x]), np.ones((4, x.size)))
    indep = D.Window(
        "md2", "fit", "r", 0.0, 4.0, 16000, rng.standard_normal((3, x.size)), np.ones((4, x.size))
    )
    assert np.allclose(D.m_eff_spectrum([same], 2048, 512)[5:-5], 1.0)
    me = D.m_eff_spectrum([indep], 2048, 512)[5:-5]
    assert 2.6 < float(np.median(me)) <= 3.0


def test_d3hover_fit_windows() -> None:
    """``d3hover``: 8 x 4 s at 16 kHz on the refined labels, the pinned hashes,
    and rotors 0/1 window means as in the label report (runs only where the
    hover flight's pinned files are cached; never downloads)."""
    import json

    from experiments.likelihood_revision import labels as L

    src = L._source_dir(D.CASE_SPECS["d3hover"].recording)
    if not all((src / n).is_file() for n in L._D3_FILES):
        pytest.skip("D3SET hover flight not cached")
    wins = D.load_windows("d3hover", "fit")
    assert len(wins) == 8
    pins = {(r["split"], r["start_s"]): r for r in D.inputs_manifest()["d3hover_stage"]["windows"]}
    report = json.loads((D.ASSETS / "d3hover_labels.report.json").read_text())
    after = {w["name"]: w["gate_after"]["f_mean"] for w in report["windows"]}
    for w, t0 in zip(wins, D.CASE_SPECS["d3hover"].fit_starts, strict=True):
        assert (w.case, w.split, w.t0, w.dur, w.sr) == ("d3hover", "fit", t0, 4.0, 16000)
        assert w.audio.shape == (1, 64000) and w.rps.shape == (4, 64000)
        pin = pins[("fit", t0)]
        pcm = np.ascontiguousarray(w.audio, dtype=np.float32)
        assert hashlib.sha256(pcm).hexdigest() == pin["pcm_sha256"]
        assert hashlib.sha256(w.rps).hexdigest() == pin["rates_sha256"]
        np.testing.assert_allclose(w.rps[:2].mean(axis=1), after[w.name][:2], atol=1e-3)
