"""``scripts/lr_bounded_recovery.py`` end to end on a tiny synthetic rig (CPU,
stub windows, budgets cut): the derived truth archived once and checked,
the source never written, the draw's own O0p pilot exported and rebuilt for
the QSL weights, one metric shared by both restarts, bounded fits from the
original starts, the oracle and the summary with the truth readouts."""

from __future__ import annotations

import json

import lr_bounded_recovery as BR
import numpy as np
import pytest

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import profiled as PR
from experiments.likelihood_revision import recovery as R
from tests.experiments.test_likelihood_revision_objective import _stub_windows
from tests.experiments.test_likelihood_revision_recovery import make_source


def test_run_end_to_end(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 4)
    monkeypatch.setattr(BR, "PILOT_MAX_ITER", 3)
    monkeypatch.setitem(PR.LBFGSB, "maxiter", 3)
    profiled = tmp_path / "profiled"
    src_path, sha = make_source(profiled)
    monkeypatch.setitem(R.SOURCE_PAYLOAD_SHA256, "nov18", sha)
    raw = src_path.read_bytes()
    out = tmp_path / "out"
    argv = ["run", "--case", "nov18", "--seed", "0", "--restarts", "0", "1", "--device", "cpu",
            "--threads", "1", "--profiled", str(profiled), "--out", str(out)]  # fmt: skip
    assert BR.main(argv) == 0
    assert src_path.read_bytes() == raw and sorted(p.name for p in profiled.rglob("*")) == [
        "nov18__QSLpw__lbfgsb__r0.json",
        "raw",
    ]
    truth_path = out / "nov18" / "truth" / f"{R.derived_uid('nov18')}.json"
    truth = json.loads(truth_path.read_text())
    assert truth_path.read_bytes() == R.canonical_bytes(truth)
    sd = out / "nov18" / "s0"
    pilot = json.loads((sd / "pilot" / "nov18__O0p__lbfgs__s0__r0.json").read_text())
    assert pilot["arm"] == "O0p" and pilot["iterations"] <= 3 and pilot["synthetic"]
    assert pilot["twin"]["truth_sha256"] == truth["payload_sha256"]
    rows = [json.loads((sd / "raw" / f"nov18__QSLpw__lbfgsb__s0__r{r}.json").read_text())
            for r in (0, 1)]  # fmt: skip
    assert [r["metric"]["reused"] for r in rows] == [False, False]  # one metric, computed once
    assert {r["metric"]["fingerprint"] for r in rows} == {rows[0]["metric"]["fingerprint"]}
    for row in rows:
        assert row["qsl_source"]["pilot_unit"] == pilot["uid"]
        assert (
            row["payload"]["qsl"]["pilot_payload_sha256"]
            == row["qsl_source"]["pilot_payload_sha256"]
        )
        assert row["twin"] == pilot["twin"] and row["iterations"] <= 3
        assert row["start"]["reduced_same_values_rel_diff"] <= 1e-10
    assert rows[0]["start_objective"] != rows[1]["start_objective"]
    summ = json.loads((sd / "summary.json").read_text())
    assert [s["restart"] for s in summ["starts"]] == [0, 1]
    for s in summ["starts"]:
        assert np.isfinite(s["truth"]["d_fn_heldout_db"]) and "flags" in s["a1"]
        assert isinstance(s["a1c_failures"], list)
        assert s["recovery"]["phase"]["truth_max"] <= 2.0
    assert summ["oracle"]["heldout"]["checks"]["ctrl_vs_renderer_max_abs_db"] < 1e-8
    assert summ["agreement"]["n_starts"] == 2 and len(summ["agreement"]["pairs"]) == 1
    assert summ["costs"]["metric"]["evaluations"] == 2 * PR.METRIC_PROBES
    assert summ["costs"]["pilot"]["evaluations"] >= 1
    receipt = json.loads((sd / "receipt.json").read_text())
    assert receipt["inputs"]["source_raw_sha256"] == R._sha(raw)
    assert "nov18/s0/summary.json" in receipt["outputs"]
    # a re-run reuses every unit and refuses a different truth file
    assert BR.main(argv) == 0
    truth_path.write_bytes(truth_path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="other bytes"):
        BR.main(argv)
    with pytest.raises(SystemExit, match="overlaps"):
        BR.main(["derive", "--case", "nov18", "--profiled", str(profiled), "--out",
                 str(profiled / "x")])  # fmt: skip
