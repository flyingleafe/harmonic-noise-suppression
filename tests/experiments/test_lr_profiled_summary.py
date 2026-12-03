"""``scripts/lr_profiled_summary.py``: absent data is reported missing, never passed."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def reducer():
    path = Path(__file__).resolve().parents[2] / "scripts" / "lr_profiled_summary.py"
    spec = importlib.util.spec_from_file_location("lr_profiled_summary_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_missing_cases_are_not_success(reducer, tmp_path) -> None:
    for d in ("bounded/raw", "fits/raw"):
        (tmp_path / d).mkdir(parents=True)
    out = tmp_path / "verdict"
    reducer.main(["--bounded", str(tmp_path / "bounded"), "--fits", str(tmp_path / "fits"),
                  "--out", str(out), "--expect", "nov18", "md2", "--restarts", "0", "1"])  # fmt: skip
    v = json.loads((out / "summary.json").read_text())
    assert set(v["cases"]) == {"nov18", "md2"}
    for c in v["cases"].values():
        assert c["status"].startswith("missing") and c["missing_starts"] == ["r0", "r1"]
        assert "groups" not in c
    assert v["a4"] == []
    md = (out / "summary.md").read_text()
    assert (
        "missing (no bounded unit, no original O0 unit)" in md
        and "pass" not in md.split("| uid |")[1]
    )


def test_phi_rounding_is_reported(reducer) -> None:
    def unit(phi: list[float], uid: str = "x") -> dict:
        return dict(
            uid=uid, payload=dict(qsl=dict(classes=["a", "b"], phi=phi, pilot_payload_sha256="s"))
        )

    same = reducer._phi_check(unit([2.0, 3.0]), unit([2.0, 3.0], "o"))
    assert same["check"] == "same pilot sha; phi bitwise identical"
    close = reducer._phi_check(unit([2.0, 3.0 * (1 + 1.96e-8)]), unit([2.0, 3.0], "o"))
    assert "phi close, not bitwise" in close["check"] and "identical" not in close["check"]
    assert close["max_rel"] == pytest.approx(1.96e-8, rel=1e-3) and close["same_pilot_sha"]
    far = reducer._phi_check(unit([2.0, 3.3]), unit([2.0, 3.0], "o"))
    assert "phi differs" in far["check"]
    assert reducer._phi_check(unit([2.0, 3.0]), None)["check"].startswith("missing")
