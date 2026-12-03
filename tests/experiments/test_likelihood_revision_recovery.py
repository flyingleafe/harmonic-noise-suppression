"""Known-truth recovery (:mod:`experiments.likelihood_revision.recovery`, amendment 23)
on a tiny synthetic November-shaped rig: the source gate, the derived truth
(phase variance capped at 2, ``W`` kept, ``gamma`` compensating, every other
renderer field bitwise, fit metadata dropped, the source untouched) and the
oracle forward of a twin P draw of it."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import profiled as PR
from experiments.likelihood_revision import recovery as R
from experiments.likelihood_revision import twin as TW

from .test_likelihood_revision_objective import _QSL, _stub_windows

#: Source phase variances of the tiny rig (K = 4): two over the derived cap, one at the fit cap.
S2_SOURCE = (0.5, 3.0, 2.5, 2.0)


def make_source(root: Path) -> tuple[Path, str]:
    """A bounded-``QSLpw``-shaped r0 unit of the stub ``nov18`` case under
    ``root/raw`` (stub windows must be active); returns its path and payload sha256."""
    cc = D.build_case("nov18", "fit", device="cpu")
    prof = PR.Profiled(cc, _QSL, init=None, arm=PR.ARM)
    x = prof.get_x()
    x[-len(S2_SOURCE) :] = np.log(S2_SOURCE)
    prof.set_x(x)
    pay = prof.fit.payload()
    pay["profiled"] = dict(natural=dict(ln_sigma2_phase=np.log(S2_SOURCE).tolist()),
                           not_original_flat_coordinates=True)  # fmt: skip
    row = dict(uid="nov18__QSLpw__lbfgsb__r0", case="nov18", arm=PR.ARM, optimiser=PR.OPTIMISER,
               restart=0, metric_kind="diagonal", termination="ftol", converged=True,
               iterations=10,
               convergence=dict(converged=True, from_iteration=9, to_iteration=10,
                                objective_rel_change=1e-12, movement_ok=dict(levels_db=True)),
               settings=dict(PR.LBFGSB, deadline_s=600.0), final_pg_inf_natural=1e-6,
               payload=pay)  # fmt: skip
    path = root / "raw" / "nov18__QSLpw__lbfgsb__r0.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row))
    return path, TW.payload_sha256(pay)


@pytest.fixture(scope="module")
def stub():
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "_nov_windows", _stub_windows)
    mp.setattr(D, "K_CAP", 4)
    try:
        yield mp
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def source(stub, tmp_path_factory):
    path, sha = make_source(tmp_path_factory.mktemp("profiled"))
    return path, sha


def test_source_gate(source) -> None:
    path, sha = source
    src = R.source_record(path, "nov18", sha)
    assert src["payload_sha256"] == sha and all(src["gate"]["checks"].values())
    with pytest.raises(ValueError, match="payload_sha256"):
        R.source_record(path, "nov18", "0" * 64)
    row = json.loads(path.read_text())
    for edit in (dict(termination="max_iter"), dict(converged=False)):
        bad = path.with_name("bad.json")
        bad.write_text(json.dumps(dict(row, **edit)))
        with pytest.raises(ValueError, match="source checks failed"):
            R.source_record(bad, "nov18", sha)


def test_derived_truth_keeps_width_and_compensates_gamma(source) -> None:
    path, sha = source
    raw = path.read_bytes()
    src = R.source_record(path, "nov18", sha)
    before = copy.deepcopy(src["row"])
    rec = R.derive_truth(src)
    assert src["row"] == before and path.read_bytes() == raw  # the source is not touched
    assert R.canonical_bytes(R.derive_truth(src)) == R.canonical_bytes(rec)
    sp, dp = src["row"]["payload"]["params"], rec["payload"]["params"]
    s2 = np.asarray(dp["pedestal"]["sigma2_phase"])
    np.testing.assert_array_equal(s2, np.minimum(S2_SOURCE, 2.0))
    assert rec["derivation"]["changed_orders"] == [2, 3]
    w = np.asarray(dp["pedestal"]["width_phase_hz"])
    assert dp["pedestal"]["width_phase_hz"] == sp["pedestal"]["width_phase_hz"]
    g, gs = (
        np.asarray(dp["pedestal"]["gamma_phase_hz"]),
        np.asarray(sp["pedestal"]["gamma_phase_hz"]),
    )
    np.testing.assert_allclose(g, w * -np.expm1(-s2) / s2, rtol=1e-12)
    assert g[0] == gs[0] and g[3] == gs[3]  # unchanged orders bitwise
    assert np.all(g[1:3] > gs[1:3])  # a smaller variance needs a faster rate at the same width
    for key in ("profile_aero_db", "profile_motor_db", "floor", "shaft", "mic_response",
                "alpha_aero", "alpha_motor", "motor_orders"):  # fmt: skip
        assert dp[key] == sp[key], key
    for key in ("sigma2_amp", "gamma_amp_hz"):
        assert dp["pedestal"][key] == sp["pedestal"][key]
    chk = R.check_derived(src["row"]["payload"], rec["payload"], 2.0)
    assert chk["fields_unchanged"] and chk["variance_is_min"] and chk["gamma_compensates"]
    for key in ("objective", "optimiser", "profiled", "qsl", "hierarchy", "priors", "pool"):
        assert key not in rec["payload"] and key in rec["derivation"]["dropped_keys"]
    assert "not a fitted value" in dp["pedestal"]["source"]["phase"]
    assert rec["payload_sha256"] == TW.payload_sha256(rec["payload"])


def test_oracle_on_a_twin_draw(source, tmp_path) -> None:
    path, sha = source
    src = R.source_record(path, "nov18", sha)
    rec = R.derive_truth(src)
    tpath = tmp_path / "truth.json"
    tpath.write_bytes(R.canonical_bytes(rec))
    spec = TW.TwinSpec("P", 0, truth=str(tpath), truth_sha256=rec["payload_sha256"])
    cc = D.build_case("nov18", "fit", device="cpu", twin=spec)
    pay = rec["payload"]
    fit, orec = R.oracle_fit(cc, pay)
    assert orec["checks"]["ctrl_vs_renderer_max_abs_db"] < 1e-8
    # the generating pedestal and geometry, not the re-measured ones
    np.testing.assert_array_equal(
        fit.model.s2a_held.numpy(), pay["params"]["pedestal"]["sigma2_amp"]
    )
    ratio, rr = R.response_ratio(cc, pay)
    assert ratio.shape == (2, cc.batch.power.shape[-1]) and np.all(ratio > 0)
    e, fl = R.oracle_expectations(fit, ratio)
    e1, _ = R.oracle_expectations(fit, np.ones_like(ratio))
    e0, _ = R.oracle_expectations(fit, None)
    np.testing.assert_allclose(e1, e0, rtol=1e-12)
    assert e.shape == fl.shape == e0.shape and np.all(fl <= e * (1 + 1e-9))
    am = R.am_comparison(cc, pay)
    assert am["sigma2_amp"]["generating"] == pay["params"]["pedestal"]["sigma2_amp"]
    # the truth against itself: zero error everywhere
    fake = copy.deepcopy(pay)
    fake["params"]["floor"]["ctrl_db"] = R.truth_ctrl_db(pay).tolist()
    err = R.recovery_errors(fake, pay, np.array([1, 2]), cc.meta["band_hz"])
    assert err["levels"]["visible"]["max_abs"] == 0.0 and err["shaft"]["log_err"] == 0.0
    assert err["floor"]["in_band_stats"]["max_abs"] == 0.0 and err["phase"]["false_caps"]["n"] == 0
    capped = copy.deepcopy(fake)
    capped["params"]["pedestal"]["sigma2_phase"][2] = 3.0
    fc = R.recovery_errors(capped, pay, np.array([1, 2]), cc.meta["band_hz"])["phase"]
    assert fc["false_caps"]["orders"] == [3] and fc["false_caps"]["visible_orders"] == []
    assert fc["all_orders"]["max_abs"] == pytest.approx(math.log(1.5))
