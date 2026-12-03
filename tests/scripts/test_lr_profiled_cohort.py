"""``scripts/lr_profiled_cohort.py`` and the per-unit metric-cache mismatch of
``lr_profiled.py`` on the tiny stub forward (few solver iterations: the gate's
failing path; nothing promoted)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import lr_profiled_cohort as C
import pytest

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import objective as OB
from experiments.likelihood_revision import profiled as PR
from experiments.likelihood_revision.twin import payload_sha256
from tests.experiments.test_likelihood_revision_objective import _stub_windows

LP, LF = C.LP, C.LF
REF = "nov18__O0__lbfgs__r2"


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """A tiny ``fits`` root: pilot ``nov18__O0p__lbfgs__r0`` and a SYNTHETIC ``O0``
    reference (a relabelled bounded r0 unit of a previous root ``prev``)."""
    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 4)
    monkeypatch.setitem(PR.LBFGSB, "maxiter", 3)
    LF._case.cache_clear()
    fits = tmp_path / "fits"
    (fits / "raw").mkdir(parents=True)
    (fits / "spectra").mkdir()
    pay = OB.Fit(LF._case("nov18", "fit", "cpu"), "O0p").payload()
    pilot = dict(uid="nov18__O0p__lbfgs__r0", case="nov18", arm="O0p", optimiser="lbfgs",
                 payload=pay, final_objective=0.0, evaluations=0, iterations=0)  # fmt: skip
    (fits / "raw" / f"{pilot['uid']}.json").write_text(json.dumps(LF._finite(pilot)))
    prev = tmp_path / "prev"
    argv = ["fit", "--case", "nov18", "--restarts", "0", "--device", "cpu", "--threads", "1",
            "--fits", str(fits), "--out", str(prev), "--jobs", "1"]  # fmt: skip
    assert LP.main(argv) == 0
    u = json.loads((prev / "raw" / "nov18__QSLpw__lbfgsb__r0.json").read_text())
    u.update(uid=REF, arm="O0", optimiser="lbfgs", restart=2)
    (fits / "raw" / f"{REF}.json").write_text(json.dumps(u))
    shutil.copy(prev / "spectra" / "nov18__QSLpw__lbfgsb__r0.npz", fits / "spectra" / f"{REF}.npz")
    yield dict(fits=fits, prev=prev, sha=payload_sha256(pay))
    LF._case.cache_clear()


def test_metric_cache_mismatch_is_a_per_unit_error(staged) -> None:
    prev: Path = staged["prev"]
    path = prev / "metric" / "nov18.json"
    rec = json.loads(path.read_text())
    good = rec["x_ref_sha256"]
    path.write_text(json.dumps(dict(rec, x_ref_sha256="0" * 64)))
    argv = ["fit", "--case", "nov18", "--restarts", "1", "--device", "cpu", "--threads", "1",
            "--fits", str(staged["fits"]), "--out", str(prev), "--jobs", "1"]  # fmt: skip
    assert LP.main(argv) == 1
    err = (prev / "raw" / "nov18__QSLpw__lbfgsb__r1.err").read_text()
    assert "MetricCacheMismatch" in err and f"x_ref_sha256: cached {'0' * 64}, this {good}" in err
    assert "pilot_payload_sha256" not in err
    assert not (prev / "raw" / "nov18__QSLpw__lbfgsb__r1.json").exists()


def _cohort(staged, out: Path, sha: str) -> int:
    return C.main(["--case", "nov18", "--out", str(out), "--fits", str(staged["fits"]),
                   "--pilot-sha", sha, "--reference", REF, "--previous", str(staged["prev"]),
                   "--device", "cpu", "--threads", "1"])  # fmt: skip


def test_cohort_preflight_refuses_another_pilot(staged, tmp_path) -> None:
    out = tmp_path / "cohort"
    assert _cohort(staged, out, "f" * 64) == 2
    rec = json.loads((out / "cohort.json").read_text())
    assert rec["status"] == "aborted before any fit" and rec["preflight"]["failed"] == ["pilot sha"]
    assert not (out / "raw").exists()


def test_cohort_gate_fails_closed_and_stops_at_r1(staged, tmp_path) -> None:
    out = tmp_path / "cohort"
    assert _cohort(staged, out, staged["sha"]) == 0
    rec = json.loads((out / "cohort.json").read_text())
    g = rec["gate"]
    assert g["passed"] is False and "r0: not converged" in g["failed"]
    assert set(g["starts"]) == {"r0", "r1"} and g["reference"]["uid"] == REF
    assert rec["units"] == ["nov18__QSLpw__lbfgsb__r0", "nov18__QSLpw__lbfgsb__r1"]
    assert rec["status"] == "done (r0/r1; gate failed)" and rec["errors"] == []
    r1 = json.loads((out / "raw" / "nov18__QSLpw__lbfgsb__r1.json").read_text())
    assert r1["metric"]["reused"] is True
    comp = rec["r0_vs_previous"]
    assert comp["pooled"] is False and comp["receipts"]["raw_start_sha256"]["same"]
    assert set(comp["spectra_drift"]) == {"heldout_db", "fit_db"}
    with pytest.raises(SystemExit, match="not a fresh cohort root"):
        _cohort(staged, out, staged["sha"])


def test_promotion_runs_r2_r3_in_the_same_process(staged, tmp_path, monkeypatch) -> None:
    """Plumbing only (the gate's verdict forced): after a pass, r2 and r3 run in
    the same process on the cached case and reuse the cohort's own metric."""
    monkeypatch.setattr(C, "gate", lambda *a, **kw: dict(passed=True, failed=[]))
    out = tmp_path / "cohort"
    LF._case.cache_clear()
    assert _cohort(staged, out, staged["sha"]) == 0
    rec = json.loads((out / "cohort.json").read_text())
    assert rec["status"] == "done (r0-r3)"
    assert rec["units"] == [f"nov18__QSLpw__lbfgsb__r{r}" for r in range(4)]
    rows = [json.loads((out / "raw" / f"{u}.json").read_text()) for u in rec["units"]]
    assert [r["metric"]["reused"] for r in rows] == [False, True, True, True]
    assert len({r["metric"]["x_ref_sha256"] for r in rows}) == 1
    assert "misses=2" in rec["case_cache"]  # one fit + one held-out build in the process


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({}, []),
        (dict(converged=False), ["r0: not converged"]),
        (dict(a1c_failures=["D_fn n/a", "S5"]), ["r0: physical flags S5"]),
        (dict(v3=1.301), ["r0: A2 v3"]),
        (dict(v4=None), ["r0: A2 v4"]),
    ],
)
def test_relative_gate_distinguishes_single_start_checks(tmp_path, monkeypatch, changes, failed):
    starts = [dict(dict(restart=0, converged=True, a1c_failures=["D_fn n/a"], v3=1.1, v4=1.2),
                   **changes)]  # fmt: skip

    def reduce(case, arm, out, fits, restarts):
        assert arm == "QSLrelpw" and restarts == (0,)
        return dict(status="present", reference=dict(uid=REF, v3=1.0, v4=1.0),
                    groups=dict(lbfgsb=dict(starts=starts)))  # fmt: skip

    monkeypatch.setattr(C.PS, "_case", reduce)
    got = C.gate("nov18", tmp_path, tmp_path, REF, arm="QSLrelpw")
    assert got["passed"] == (not failed) and got["failed"] == failed
    assert got["d_fn_tol_db"] is None and "d_fn_to_best_db" not in got["starts"]["r0"]
