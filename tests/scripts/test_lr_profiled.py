"""``scripts/lr_profiled.py``: the optional matched metric and the ``O1pw`` target
(amendment 22) have their own unit identities, output directories and metric
files; the diagonal ``QSLpw`` default is unchanged, and ``O1pw`` reads no pilot."""

from __future__ import annotations

import argparse
import json
import shutil

import lr_profiled as P
import numpy as np
import pytest

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import objective as OB
from experiments.likelihood_revision import profiled as PR
from tests.experiments.test_likelihood_revision_objective import _stub_windows


def _args(
    metric: str,
    out: str | None = None,
    arm: str = "QSLpw",
    history: int = P.HISTORY_DEFAULT,
    baseline_root: str | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(arm=arm, metric=metric, case=["md2", "nov18"], restarts=[0, 1],
                              device="cpu", threads=1, deadline_min=1.0, out=out,
                              fits=str(P.ROOT / "fits"), history=history,
                              baseline_root=baseline_root)  # fmt: skip


def test_units_and_directories_by_metric(tmp_path) -> None:
    diag, matched = P._units(_args("diagonal")), P._units(_args("matched"))
    assert [u.uid for u in diag][:2] == ["md2__QSLpw__lbfgsb__r0", "md2__QSLpw__lbfgsb__r1"]
    assert [u.uid for u in matched][:2] == [
        "md2__QSLpw__lbfgsb-matched__r0",
        "md2__QSLpw__lbfgsb-matched__r1",
    ]
    assert {u.params["out"] for u in diag} == {str(P.ROOT / "profiled")}
    assert {u.params["out"] for u in matched} == {str(P.ROOT / "profiled-matched")}
    assert {u.params["metric"] for u in matched} == {"matched"}
    assert P._metric_files("md2", "diagonal", tmp_path) == (tmp_path / "metric" / "md2.json", None)
    assert P._metric_files("md2", "matched", tmp_path) == (
        tmp_path / "metric" / "md2__matched.json",
        tmp_path / "metric" / "md2__matched.npz",
    )
    with pytest.raises(SystemExit, match="diagonal metric's directory"):
        P.cmd_fit(_args("matched", str(P.ROOT / "profiled")))


def test_o1pw_target_identities() -> None:
    units = P._units(_args("diagonal", arm="O1pw"))
    assert [u.uid for u in units][:2] == ["md2__O1pw__lbfgsb__r0", "md2__O1pw__lbfgsb__r1"]
    assert {u.params["out"] for u in units} == {str(P.ROOT / "profiled-o1pw")}
    assert {u.params["arm"] for u in units} == {"O1pw"}
    assert {u.params["arm"] for u in P._units(_args("diagonal"))} == {"QSLpw"}
    with pytest.raises(SystemExit, match="not a supported target"):
        P._units(_args("matched", arm="O1pw"))
    with pytest.raises(SystemExit, match="QSLpw diagonal metric's directory"):
        P.cmd_fit(_args("diagonal", str(P.ROOT / "profiled"), arm="O1pw"))


def test_o1pw_fit_end_to_end_without_a_pilot(tmp_path, monkeypatch) -> None:
    """Tiny real forward (stub windows): ``--arm O1pw`` with ``--fits`` pointing
    nowhere writes the unit, spectra and metric; no qsl anywhere."""
    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 4)
    monkeypatch.setitem(PR.LBFGSB, "maxiter", 4)
    P.LF._case.cache_clear()
    out = tmp_path / "o1pw"
    try:
        argv = ["fit", "--arm", "O1pw", "--case", "nov18", "--restarts", "0", "1", "--device",
                "cpu", "--threads", "1", "--fits", str(tmp_path / "absent"), "--out", str(out)]  # fmt: skip
        assert P.main(argv) == 0
    finally:
        P.LF._case.cache_clear()
    assert not (tmp_path / "absent").exists()
    rows = [
        json.loads((out / "raw" / f"nov18__O1pw__lbfgsb__r{r}.json").read_text()) for r in (0, 1)
    ]
    for row in rows:
        assert row["arm"] == "O1pw" and row["payload"]["arm"] == "O1pw"
        assert row["qsl_source"] is None and row["payload"]["qsl"] is None
        assert row["score"] == P.SCORES["O1pw"] and row["start"]["original_unit"] is None
        assert row["start"]["reduced_same_values_rel_diff"] <= P.START_RTOL
        assert (out / "spectra" / f"{row['uid']}.npz").is_file()
    assert [r["metric"]["reused"] for r in rows] == [False, True]
    rec = json.loads((out / "metric" / "nov18.json").read_text())
    assert (
        rec["arm"] == "O1pw" and rec["pilot_unit"] is None and rec["pilot_payload_sha256"] is None
    )


def test_relative_fit_freezes_training_weights_without_fits_directory(tmp_path, monkeypatch):
    units = P._units(_args("diagonal", arm="QSLrelpw"))
    assert units[0].uid == "md2__QSLrelpw__lbfgsb__r0"
    assert units[0].params["out"] == str(P.ROOT / "profiled-relative")
    with pytest.raises(SystemExit, match="not a supported target"):
        P._units(_args("matched", arm="QSLrelpw"))
    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 4)
    monkeypatch.setitem(PR.LBFGSB, "maxiter", 2)
    build_weights = OB.start_relative_qsl
    readout = P._readouts
    sources, held = [], []

    def measure(cc):
        assert cc.split == "fit"
        qsl = build_weights(cc)
        sources.append(qsl)
        return qsl

    def check_heldout(prof, ch, fh, uid, out):
        assert fh.arm == prof.arm == "QSLrelpw"
        np.testing.assert_array_equal(prof.get_x(), fh.get_x())
        for k, v in prof.hierarchy().items():
            np.testing.assert_array_equal(v, fh.hierarchy()[k])
        np.testing.assert_array_equal(
            prof.fit.expected_mic_mean(ch.batch).numpy(), fh.fit.expected_mic_mean().numpy()
        )
        held.append(fh.fit.qsl["weights_sha256"])
        return readout(prof, ch, fh, uid, out)

    monkeypatch.setattr(OB, "start_relative_qsl", measure)
    monkeypatch.setattr(P, "_readouts", check_heldout)
    out, fits = tmp_path / "relative", tmp_path / "absent"
    argv = ["fit", "--arm", "QSLrelpw", "--case", "nov18", "--device", "cpu",
            "--threads", "1", "--out", str(out), "--fits", str(fits)]  # fmt: skip
    P.LF._case.cache_clear()
    P._relative_qsl.cache_clear()
    try:
        assert P.main([*argv, "--restarts", "0"]) == 0
        assert P.main([*argv, "--restarts", "1"]) == 0
        path = out / "metric" / "nov18.json"
        metric = json.loads(path.read_text())
        sha = metric["weights_sha256"]
        path.write_text(json.dumps(dict(metric, weights_sha256="0" * 64)))
        assert P.main([*argv, "--restarts", "2"]) == 1
    finally:
        P._relative_qsl.cache_clear()
        P.LF._case.cache_clear()
    assert len(sources) == 1 and held == [sha, sha] and not fits.exists()
    assert not any(k.startswith("pilot_") for k in metric)
    for r in (0, 1):
        uid = f"nov18__QSLrelpw__lbfgsb__r{r}"
        row = json.loads((out / "raw" / f"{uid}.json").read_text())
        qsl = row["payload"]["qsl"]
        assert qsl["phi"] == sources[0]["phi"] and qsl["weights_sha256"] == sha
        assert row["start"]["reduced_same_values_rel_diff"] <= P.START_RTOL
        assert row["metric"]["weights_sha256"] == sha and row["metric"]["reused"] == bool(r)
        assert row["qsl_source"] == {
            "weight_source": "normalized_start",
            "pilot_optimizer_evaluations": 0,
            "weights_sha256": sha,
            "training_forward_s": qsl["training_forward_s"],
        }
        assert qsl["training_forward_s"] > 0 and (out / "spectra" / f"{uid}.npz").is_file()
    err = (out / "raw" / "nov18__QSLrelpw__lbfgsb__r2.err").read_text()
    assert "MetricCacheMismatch" in err and f"weights_sha256: cached {'0' * 64}, this {sha}" in err


def test_history_control_identities_and_refusals() -> None:
    """Amendment 27: a non-default solver memory has its own uid, optimiser label and
    root; only O1pw diagonal, only against a default-memory baseline."""
    units = P._units(_args("diagonal", arm="O1pw", history=128, baseline_root="b"))
    assert units[0].uid == "md2__O1pw__lbfgsb-h128__r0" and units[0].params["history"] == 128
    assert units[0].params["out"] == str(P.ROOT / "profiled-o1pw-h128")
    assert P._optimiser(128) == "lbfgsb-h128" and P._optimiser(P.HISTORY_DEFAULT) == "lbfgsb"
    assert P._units(_args("diagonal", arm="O1pw"))[0].uid == "md2__O1pw__lbfgsb__r0"
    with pytest.raises(SystemExit, match="only"):
        P._units(_args("diagonal", history=128, baseline_root="b"))
    with pytest.raises(SystemExit, match="needs --baseline-root"):
        P._units(_args("diagonal", arm="O1pw", history=128))
    with pytest.raises(SystemExit, match="O1pw diagonal metric's directory"):
        P.cmd_fit(_args("diagonal", str(P.ROOT / "profiled-o1pw"), "O1pw", 128, "b"))
    assert PR.LBFGSB["maxcor"] == P.HISTORY_DEFAULT


def test_history_control_replays_the_baseline_start_and_metric(tmp_path, monkeypatch) -> None:
    """Tiny forward: the h128 unit reuses the baseline's metric file (same
    fingerprint), replays its raw start and start objective, records maxcor 128;
    a baseline whose raw start differs fails the unit."""
    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 4)
    monkeypatch.setitem(PR.LBFGSB, "maxiter", 3)
    base, ctl, bad = tmp_path / "base", tmp_path / "h128", tmp_path / "bad"
    common = ["fit", "--arm", "O1pw", "--case", "nov18", "--restarts", "0", "--device", "cpu",
              "--threads", "1", "--fits", str(tmp_path / "absent")]  # fmt: skip
    P.LF._case.cache_clear()
    try:
        assert P.main([*common, "--out", str(base)]) == 0
        for d in (ctl, bad):
            (d / "metric").mkdir(parents=True)
            shutil.copy(base / "metric" / "nov18.json", d / "metric" / "nov18.json")
        h = ["--history", "128", "--baseline-root"]
        assert P.main([*common, "--out", str(ctl), *h, str(base)]) == 0
        row0 = json.loads((base / "raw" / "nov18__O1pw__lbfgsb__r0.json").read_text())
        tampered = tmp_path / "tampered"
        (tampered / "raw").mkdir(parents=True)
        row0["start"]["raw_start_sha256"] = "0" * 64
        (tampered / "raw" / "nov18__O1pw__lbfgsb__r0.json").write_text(json.dumps(row0))
        assert P.main([*common, "--out", str(bad), *h, str(tampered)]) == 1
    finally:
        P.LF._case.cache_clear()
    b = json.loads((base / "raw" / "nov18__O1pw__lbfgsb__r0.json").read_text())
    c = json.loads((ctl / "raw" / "nov18__O1pw__lbfgsb-h128__r0.json").read_text())
    assert c["optimiser"] == "lbfgsb-h128" and c["settings"]["maxcor"] == 128
    assert b["optimiser"] == "lbfgsb" and b["settings"]["maxcor"] == 20
    assert (
        c["metric"]["reused"] is True and c["metric"]["fingerprint"] == b["metric"]["fingerprint"]
    )
    assert c["start"]["raw_start_sha256"] == b["start"]["raw_start_sha256"]
    assert c["start_objective"] == b["start_objective"]
    assert c["start"]["baseline"]["uid"] == "nov18__O1pw__lbfgsb__r0"
    assert c["start"]["baseline"]["history"] == 20
    assert {k: c["settings"][k] for k in ("maxiter", "ftol", "gtol", "maxfun", "maxls")} == {
        k: b["settings"][k] for k in ("maxiter", "ftol", "gtol", "maxfun", "maxls")
    }
    err = (bad / "raw" / "nov18__O1pw__lbfgsb-h128__r0.err").read_text()
    assert "BaselineMismatch" in err and f"raw_start_sha256: baseline {'0' * 64}" in err
    assert not (bad / "raw" / "nov18__O1pw__lbfgsb-h128__r0.json").exists()
