"""``scripts/lr_expected_recovery.py`` on the tiny stub rig (CPU, budgets cut):
a relative run is made with ``lr_bounded_recovery`` and pinned; the expected
control authenticates it, rebuilds the same draw and weights, transports the
truth to the working coordinates, and fits the matched observation from the
stored r0 start and from ``x_*`` without writing any input."""

from __future__ import annotations

import json

import lr_bounded_recovery as BR
import lr_expected_recovery as EX
import pytest

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import profiled as PR
from experiments.likelihood_revision import recovery as R
from tests.experiments.test_likelihood_revision_objective import _stub_windows
from tests.experiments.test_likelihood_revision_recovery import make_source


def _files(*roots):
    return {f: f.read_bytes() for d in roots for f in d.rglob("*") if f.is_file()}


def test_expected_end_to_end(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 4)
    monkeypatch.setattr(BR, "PILOT_MAX_ITER", 3)
    monkeypatch.setitem(PR.LBFGSB, "maxiter", 3)
    profiled = tmp_path / "profiled"
    _, sha = make_source(profiled)
    monkeypatch.setitem(R.SOURCE_PAYLOAD_SHA256, "nov18", sha)
    diag, rel, out = tmp_path / "diag", tmp_path / "rel", tmp_path / "expected"
    common = ["--device", "cpu", "--threads", "1", "--profiled", str(profiled)]
    assert BR.main(["run", "--case", "nov18", "--seed", "0", *common, "--out", str(diag)]) == 0
    monkeypatch.setitem(BR.DIAGONAL_RECEIPT_SHA256, "nov18",
                        BR._sha_file(diag / "nov18" / "s0" / "receipt.json"))  # fmt: skip
    assert BR.main(["relative", "--case", "nov18", *common, "--diagonal", str(diag),
                    "--out", str(rel)]) == 0  # fmt: skip
    inputs = _files(profiled, diag, rel)
    argv = ["--case", "nov18", *common, "--diagonal", str(diag), "--relative", str(rel),
            "--out", str(out)]  # fmt: skip
    with pytest.raises(ValueError, match="pinned relative receipt"):
        EX.main(argv)
    assert not out.exists() or not _files(out)
    receipt = rel / "nov18" / "s0" / "receipt.json"
    monkeypatch.setitem(EX.RELATIVE_RECEIPT_SHA256, "nov18", BR._sha_file(receipt))
    assert EX.main(argv) == 0
    assert _files(profiled, diag, rel) == inputs  # nothing read is written

    sd = out / "nov18" / "s0"
    summ = json.loads((sd / "summary.json").read_text())
    assert summ["training"]["equal"] and summ["start_replay"]["raw_start_sha256_matches"]
    assert summ["metric"]["evaluations_this_run"] == 0 and summ["costs"]["pilot_evaluations"] == 0
    assert summ["x_star"]["interior"]
    xr = summ["x_star"]["recovery"]
    assert (xr["levels_visible"]["max_abs"] or 0.0) < 1e-9
    assert abs(xr["shaft_log_err"]) < 1e-12
    assert xr["floor_in_band"]["max_abs"] < 1e-8 and xr["false_caps"]["n"] == 0
    ex = summ["expectation"]
    assert max(ex["plugin_archive_max_abs_db"].values()) <= BR.REPLAY_DB_ATOL
    # the stub's channels are identical, so the per-mic field equals its mic mean here;
    # this checks the field is not perturbed, not that per-mic structure is kept in general
    assert ex["per_mic"]["max_abs_db"] <= 1e-12 and ex["observation"]["live_unchanged"]
    at = summ["at_x_star"]
    assert at["grad"]["data_inf_scaled"] <= EX.DATA_GRAD_TOL
    assert abs(at["total_minus_parts"]) <= 1e-9 * abs(at["total"])
    assert summ["live_observation_unchanged"]
    assert [s["start"] for s in summ["starts"]] == ["r0", "xtrue"]
    rel_r0 = json.loads((rel / "nov18" / "s0" / "raw" /
                         "nov18__QSLrelpw__lbfgsb__s0__r0.json").read_text())  # fmt: skip
    for s in summ["starts"]:
        unit = json.loads((sd / "raw" / f"{s['uid']}.json").read_text())
        assert unit["held_constants_identical"] and unit["qsl_identical"]
        q = unit["payload"]["qsl"]
        assert q["weights_sha256"] == rel_r0["payload"]["qsl"]["weights_sha256"]
        assert unit["digests"]["scale_sha256"] == summ["metric"]["scale_sha256"]
        assert unit["iterations"] <= 3 and unit["settings"]["deadline_s"] == 600.0
        o = s["objectives"]
        assert o["x_star"] == summ["starts"][0]["objectives"]["x_star"]
        assert o["data_not_below_x_star"]
        assert (sd / "spectra" / f"{s['uid']}.npz").is_file()
    r0, xt = summ["starts"]
    saved_start = json.loads((sd / "raw" / f"{r0['uid']}.json").read_text())["raw_start_sha256"]
    assert saved_start == rel_r0["start"]["raw_start_sha256"]
    # L-BFGS-B from x_* only descends the total; the prior may trade against the data
    assert xt["objectives"]["delta_vs_x_star"]["total"] <= 0.0
    receipt_out = json.loads((sd / "receipt.json").read_text())
    assert "nov18/s0/summary.json" in receipt_out["outputs"]
    assert "nov18/s0/truth/expected.npz" in receipt_out["outputs"]

    with pytest.raises(SystemExit, match="already holds"):
        EX.main(argv)
    with pytest.raises(SystemExit, match="overlaps"):
        EX.main([*argv[:-1], str(rel / "x")])
    metric = rel / "nov18" / "s0" / "metric" / "nov18.json"
    metric.write_bytes(metric.read_bytes() + b" ")
    other = tmp_path / "other"
    with pytest.raises(ValueError, match="relative receipt"):
        EX.main([*argv[:-1], str(other)])
    assert not other.exists() or not _files(other)
