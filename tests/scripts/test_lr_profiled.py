"""``scripts/lr_profiled.py``: the optional matched metric has its own unit
identities, output directory and metric files; the diagonal default is unchanged."""

from __future__ import annotations

import argparse

import lr_profiled as P
import pytest


def _args(metric: str, out: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(metric=metric, case=["md2", "nov18"], restarts=[0, 1],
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
