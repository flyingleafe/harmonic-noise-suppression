"""``scripts/lr_profiled.py``: the optional matched metric and the ``O1pw`` target
(amendment 22) have their own unit identities, output directories and metric
files; the diagonal ``QSLpw`` default is unchanged, and ``O1pw`` reads no pilot."""

from __future__ import annotations

import argparse
import json

import lr_profiled as P
import pytest

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import profiled as PR
from tests.experiments.test_likelihood_revision_objective import _stub_windows


def _args(metric: str, out: str | None = None, arm: str = "QSLpw") -> argparse.Namespace:
    return argparse.Namespace(arm=arm, metric=metric, case=["md2", "nov18"], restarts=[0, 1],
                              device="cpu", threads=1, deadline_min=1.0, out=out,
                              fits=str(P.ROOT / "fits"))  # fmt: skip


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
