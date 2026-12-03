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

    # Replay that synthetic draw with the actual coupled coordinates; the pilot
    # must not run and a numerically close reconstruction must not set the weights.
    monkeypatch.setitem(BR.DIAGONAL_RECEIPT_SHA256, "nov18", BR._sha_file(sd / "receipt.json"))
    archived = {f: f.read_bytes() for f in out.rglob("*") if f.is_file()}

    def unexpected_pilot(*args, **kwargs):
        pytest.fail("matched replay must not refit the pilot")

    measure = BR._qsl

    def close_phi(cc, path):
        rec = measure(cc, path)
        rec["phi"][0] *= 1 + 1e-8
        return rec

    monkeypatch.setattr(BR, "_pilot", unexpected_pilot)
    monkeypatch.setattr(BR, "_qsl", close_phi)
    matched_out = tmp_path / "matched"
    assert BR.main(["matched", "--device", "cpu", "--threads", "1", "--profiled",
                    str(profiled), "--diagonal", str(out), "--out", str(matched_out)]) == 0  # fmt: skip
    assert archived == {f: f.read_bytes() for f in out.rglob("*") if f.is_file()}
    msd = matched_out / "nov18" / "s0"
    companion = json.loads((msd / "summary.json").read_bytes())
    assert companion["costs"]["pilot"]["evaluations"] == pilot["evaluations"]
    assert companion["costs"]["pilot"]["evaluations_this_run"] == 0
    assert not (msd / "pilot").exists()
    assert (msd / "metric" / "nov18__matched.npz").exists()
    replay = json.loads((msd / "replay.json").read_bytes())
    assert not replay["phi"]["bitwise_equal"]
    for r, old in enumerate(rows):
        path = msd / "raw" / f"nov18__QSLpw__lbfgsb-matched__s0__r{r}.json"
        fitted = json.loads(path.read_bytes())
        assert fitted["payload"]["qsl"]["phi"] == old["payload"]["qsl"]["phi"]
        assert fitted["metric_kind"] == "matched"
        assert fitted["metric"]["observation"]["live_unchanged"]
        check = fitted["start"]["diagonal_replay"]
        assert check["original"]["relative_difference"] <= BR.REPLAY_RTOL
        assert check["profiled"]["relative_difference"] <= BR.REPLAY_RTOL
        assert check["raw_start_sha256_matches"]

    # QSLrelpw on the same frozen world: one training forward sets the weights; the
    # pilot file is gone and neither the pilot optimizer nor its rebuild may run.
    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("QSLrelpw must not rebuild weights from a pilot")

    monkeypatch.setattr(BR, "_qsl", unexpected_rebuild)
    (sd / "pilot" / "nov18__O0p__lbfgs__s0__r0.json").unlink()
    archived = {f: f.read_bytes() for f in out.rglob("*") if f.is_file()}
    rel_out = tmp_path / "relative"
    assert BR.main(["relative", "--case", "nov18", "--device", "cpu", "--threads", "1",
                    "--profiled", str(profiled), "--diagonal", str(out), "--out",
                    str(rel_out)]) == 0  # fmt: skip
    assert archived == {f: f.read_bytes() for f in out.rglob("*") if f.is_file()}
    rsd = rel_out / "nov18" / "s0"
    assert not (rsd / "pilot").exists() and not (rel_out / "nov18" / "truth").exists()
    rsum = json.loads((rsd / "summary.json").read_bytes())
    assert rsum["costs"]["pilot_optimizer_evaluations"] == 0
    assert rsum["costs"]["forward_evaluations"] == 1
    assert "not charged" in rsum["costs"]["baseline_pilot"]["label"]
    metric = json.loads((rsd / "metric" / "nov18.json").read_bytes())
    assert (
        metric["arm"] == "QSLrelpw" and metric["weights_sha256"] == rsum["costs"]["weights_sha256"]
    )
    rel_rows = [json.loads((rsd / "raw" / f"nov18__QSLrelpw__lbfgsb__s0__r{r}.json").read_bytes())
                for r in (0, 1)]  # fmt: skip
    for row in rel_rows:
        q = row["payload"]["qsl"]
        assert row["arm"] == "QSLrelpw" and q["weight_source"] == "normalized_start"
        assert q["weights_sha256"] == rsum["costs"]["weights_sha256"]
        assert "pilot_unit" not in q and row["qsl_source"]["pilot_optimizer_evaluations"] == 0
        assert row["start"]["diagonal_replay"]["raw_start_sha256_matches"]
        assert "not compared" in row["start"]["diagonal_replay"]["objectives"]
        assert row["settings"]["deadline_s"] == rows[0]["settings"]["deadline_s"]
    comp = rsum["relative_comparison"]
    assert [s["restart"] for s in comp["starts"]] == [0, 1]
    for s in comp["starts"]:
        assert np.isfinite(s["prediction_relative_vs_diagonal"]["d_fn_heldout_db"])
        assert s["diagonal"]["uid"] == f"nov18__QSLpw__lbfgsb__s0__r{s['restart']}"
        assert s["relative"]["uid"] == f"nov18__QSLrelpw__lbfgsb__s0__r{s['restart']}"
    assert "draw" in json.loads((rsd / "replay.json").read_bytes())

    truth_path.write_bytes(truth_path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="other bytes"):
        BR.main(argv)
    with pytest.raises(SystemExit, match="overlaps"):
        BR.main(["derive", "--case", "nov18", "--profiled", str(profiled), "--out",
                 str(profiled / "x")])  # fmt: skip
