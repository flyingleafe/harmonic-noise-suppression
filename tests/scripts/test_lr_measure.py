"""``scripts/lr_measure.py`` seams: the twin audio and truth it reads, and the
carried real-data rows of its summary. Synthetic, no data, seconds."""

from __future__ import annotations

import json
from pathlib import Path

import lr_measure as LM
import numpy as np
import pytest

from experiments.likelihood_revision import twin as TW
from experiments.likelihood_revision.data import Window


def _window(audio: np.ndarray) -> Window:
    n = audio.shape[-1]
    return Window(
        "nov18", "fit", "FLY018", 80.0, n / 16000, 16000, audio, np.full((4, n), 80.0), "w0"
    )


def test_twin_prep_reads_the_forward_transfer_render(tmp_path, monkeypatch) -> None:
    """A twin prep caches ``render_noise(truth_payload)`` filtered by
    ``twin.forward_transfer``, the twin audio of the corrected chain."""
    import data_processing.noise_model.render as R
    from experiments.likelihood_revision import data as D

    n = 16000
    real = _window(np.zeros((2, n)))
    raw = np.random.default_rng(0).standard_normal((2, n))
    seen: dict = {}

    def fake_render(pay, rps, *, sr, n_mics, seed):
        seen["payload"] = pay
        return raw[:n_mics]

    monkeypatch.setattr(D, "_nov_windows", lambda case, split: [real])
    monkeypatch.setattr(TW, "truth_payload", lambda case, twin: {"n_mics": 2, "twin": twin})
    monkeypatch.setattr(R, "render_noise", fake_render)
    unit = LM.Unit("nov18__B", dict(case="nov18", source="B", seed=0, cache=str(tmp_path)))
    LM._prep_worker(unit)
    (got,) = LM._load(tmp_path, "nov18", "B", 0)
    assert seen["payload"]["twin"] == TW.TwinSpec("B", 0)
    np.testing.assert_allclose(got.audio, TW.forward_transfer(raw, 16000))
    assert not np.allclose(got.audio, raw)


def test_twin_truth_is_the_rendered_payload(monkeypatch) -> None:
    pay = {
        "params": {
            "pedestal": {"sigma2_amp": [0.1, 0.2, 0.3, 0.4], "gamma_amp_hz": [1.0, 2.0, 3.0, 4.0]}
        }
    }
    calls = []
    monkeypatch.setattr(TW, "truth_payload", lambda case, twin: calls.append((case, twin)) or pay)
    groups = [dict(group="1-3", orders=[1, 3]), dict(group="4-8")]
    truth, sha = LM._truth("md2", "C", 5, groups, k_top=4)
    assert calls == [("md2", TW.TwinSpec("C", 5))]
    assert truth[0]["sigma2_A"] == pytest.approx(0.2) and truth[1]["orders"] == [4]
    assert sha == TW.payload_sha256(pay)


def test_real_rows_are_carried_and_marked(tmp_path: Path) -> None:
    old = tmp_path / "old" / "raw"
    old.mkdir(parents=True)
    real = dict(case="md2", source="real", measurement="ma", git="a" * 40,
                result=dict(interpretable=False, reason="test"))  # fmt: skip
    twin = dict(real, source="A")
    (old / "md2__real__ma.json").write_text(json.dumps(real))
    (old / "md2__A__ma.json").write_text(json.dumps(twin))
    rows = LM.carried_rows(tmp_path / "old", [])
    assert [(r["source"], r["carried_from"]) for r in rows] == [("real", str(tmp_path / "old"))]
    s = LM.summarize(rows)
    assert s["carried"] == ["md2/real/ma"] and s["git"] == [] and s["carried_git"] == ["a" * 40]
    md = LM.render_md(s)
    assert "| md2 ‡ | all |" in md and "carried unchanged from" in md
    # a unit measured in this run is never replaced by a carried one
    assert LM.carried_rows(tmp_path / "old", [real]) == []
