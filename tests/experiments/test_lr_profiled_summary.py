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


def _bounded(tmp: Path, uid: str, pbar: list[float], lsn: float) -> dict:
    row = dict(
        uid=uid,
        payload=dict(
            pool=dict(k_max=4),
            hierarchy=dict(pbar_aero_db=pbar),
            params={},
            profiled=dict(natural=dict(p_a_db=[[1.0, 2.0], [3.0, 4.0]], log_sigma_nu=[lsn])),
        ),
        readouts=dict(fit_orders=dict(exp=[10.0, 10.0, 1.0, 1.0], floor=[1.0] * 4)),
    )
    (tmp / "raw").mkdir(parents=True, exist_ok=True)
    (tmp / "raw" / f"{uid}.json").write_text(json.dumps(row))
    return row


def _curv(reducer, tmp: Path, bounded: Path, row: dict, est: float, se: float, **kw) -> None:
    order = ["p_a_db", "log_sigma_nu"]
    rec = dict(
        uid=row["uid"],
        source=dict(raw_sha256=reducer._sha(bounded / "raw" / f"{row['uid']}.json")),
        endpoint=dict(
            reduced_order=order, x_sha256=kw.pop("x_sha256", None) or reducer._x_sha256(row, order)
        ),
        sandwich=dict(certified=True),
        log_sigma_nu=dict(
            estimate=est, se_sandwich=se, certified=True, bound=kw.pop("bound", "free")
        ),
    )
    (tmp / "raw").mkdir(parents=True, exist_ok=True)
    (tmp / "raw" / f"{row['uid']}.json").write_text(json.dumps(rec))


def _cases(u18: list[str], u22: list[str], sel18: str, sel22: str) -> dict:
    def grp(uids: list[str], sel: str) -> dict:
        starts = [dict(uid=u, restart=int(u.rsplit("__r", 1)[1])) for u in uids]
        return dict(
            status="present", groups=dict(lbfgsb=dict(starts=starts, selected=dict(uid=sel)))
        )

    return dict(nov18=grp(u18, sel18), nov22=grp(u22, sel22))


def test_a4_law_gate_needs_exactly_matched_r0_curvature(reducer, tmp_path) -> None:
    b = tmp_path / "bounded"
    r18 = _bounded(b, "nov18__QSLpw__lbfgsb__r0", [-60.0, -62.0, -64.0, -70.0], 1.5)
    _bounded(b, "nov18__QSLpw__lbfgsb__r1", [-61.0, -62.0, -64.0, -70.0], 1.6)
    r22 = _bounded(b, "nov22__QSLpw__lbfgsb__r0", [-59.0, -61.0, -50.0, -70.0], 1.9)
    cases = _cases(["nov18__QSLpw__lbfgsb__r0", "nov18__QSLpw__lbfgsb__r1"],
                   ["nov22__QSLpw__lbfgsb__r0"], "nov18__QSLpw__lbfgsb__r1",
                   "nov22__QSLpw__lbfgsb__r0")  # fmt: skip
    # positive: both r0 matched exactly -> the r0 pair for both gates, law measured
    ok = tmp_path / "curv_ok"
    _curv(reducer, ok, b, r18, 1.5, 0.3)
    _curv(reducer, ok, b, r22, 1.9, 0.4)
    (a4,) = reducer._a4(cases, b, ok)
    assert a4["endpoints"] == {"nov18": r18["uid"], "nov22": r22["uid"]}
    assert a4["policy"].startswith("prespecified r0 pair")
    assert a4["laws"]["log_sigma_nu"]["z"] == pytest.approx(0.4 / 0.5)
    assert a4["visible_profile"]["orders"] == [1, 2] and a4["overall"] == "pass"
    # negative: endpoint digest differs -> lowest-objective endpoints, law missing, no pass
    bad = tmp_path / "curv_bad"
    _curv(reducer, bad, b, r18, 1.5, 0.3)
    _curv(reducer, bad, b, r22, 1.9, 0.4, x_sha256="0" * 64)
    (a4,) = reducer._a4(cases, b, bad)
    assert a4["endpoints"]["nov18"] == "nov18__QSLpw__lbfgsb__r1"
    assert "x_sha256 differs" in a4["policy"]
    assert (
        a4["laws"]["log_sigma_nu"]["check"].startswith("missing") and a4["overall"] == "incomplete"
    )
    # negative: an active bound has no two-sided se -> missing, not pass
    bnd = tmp_path / "curv_bound"
    _curv(reducer, bnd, b, r18, 1.5, 0.3, bound="lower")
    _curv(reducer, bnd, b, r22, 1.9, 0.4)
    (a4,) = reducer._a4(cases, b, bnd)
    assert "at bound lower" in a4["laws"]["log_sigma_nu"]["check"] and a4["overall"] == "incomplete"
    # no curvature input at all
    (a4,) = reducer._a4(cases, b, None)
    assert (
        a4["laws"]["log_sigma_nu"]["check"].startswith("missing")
        and "no curvature input" in a4["policy"]
    )


@pytest.mark.parametrize("bound", [None, "other", "upper"])
def test_a4_law_gate_rejects_nonfree_bound_status(reducer, bound) -> None:
    law = dict(estimate=1.8, se_sandwich=0.05, certified=True, bound="free")
    a = dict(log_sigma_nu=law, sandwich=dict(certified=True))
    other = dict(law, bound=bound)
    if bound is None:
        del other["bound"]
    b = dict(a, log_sigma_nu=other)
    result = reducer._curv_laws(a, b)["log_sigma_nu"]
    reason = "at bound upper" if bound == "upper" else "unknown or missing bound status"
    assert result["check"].startswith("missing") and reason in result["check"]


def test_o1pw_selects_only_its_own_units(reducer, tmp_path) -> None:
    b = tmp_path / "bounded"
    _bounded(b, "d3hover__QSLpw__lbfgsb__r0", [-60.0] * 4, 1.5)  # another target's unit
    (tmp_path / "fits" / "raw").mkdir(parents=True)
    out = tmp_path / "v"
    reducer.main(["--arm", "O1pw", "--bounded", str(b), "--fits", str(tmp_path / "fits"),
                  "--out", str(out), "--expect", "d3hover"])  # fmt: skip
    v = json.loads((out / "summary.json").read_text())
    assert v["arm"] == "O1pw" and "no pilot" in v["objective"]
    assert v["cases"]["d3hover"]["status"].startswith("missing (no bounded unit")


def test_history_control_is_its_own_optimiser_group(reducer, tmp_path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for opt in ("lbfgsb", "lbfgsb-h128"):
        uid = f"nov18__O1pw__{opt}__r0"
        row = dict(case="nov18", arm="O1pw", uid=uid, optimiser=opt, restart=0)
        (raw / f"{uid}.json").write_text(json.dumps(row))
    rows = reducer._bounded_rows(raw, "nov18", "O1pw")
    assert sorted(r["optimiser"] for r in rows) == ["lbfgsb", "lbfgsb-h128"]
    assert reducer._bounded_rows(raw, "nov18", "QSLrelpw") == []


def test_relative_defaults_and_receipt_selection(reducer, tmp_path, monkeypatch) -> None:
    # Identity-only inventory: no O0 reference, so nothing can be scored.
    monkeypatch.setattr(reducer, "ROOT", tmp_path)
    raw = tmp_path / "profiled-relative" / "raw"
    raw.mkdir(parents=True)
    for case, arm in (("d3hover", "QSLrelpw"), ("md2", "QSLpw"), ("d3set", "O1pw")):
        uid = f"{case}__{arm}__lbfgsb__r0"
        row = dict(case=case, arm=arm, uid=uid, optimiser="lbfgsb", restart=0)
        (raw / f"{uid}.json").write_text(json.dumps(row))

    assert reducer.main(["--arm", "QSLrelpw"]) == 0
    out = tmp_path / "profiled-relative-verdict"
    v = json.loads((out / "summary.json").read_text())
    assert v["bounded"] == str(raw.parent) and v["arm"] == "QSLrelpw"
    assert "unfitted O0p start" in v["objective"]
    assert v["expected"]["restarts"] == [0]  # r1 is conditional, not a missing screen
    assert set(v["cases"]) == {"d3hover", "md2", "nov18", "nov22"}
    assert v["cases"]["d3hover"]["n_bounded"] == 1
    assert v["cases"]["md2"]["n_bounded"] == 0
    assert all("groups" not in c for c in v["cases"].values())

    wrong = raw / "d3hover__QSLrelpw__lbfgsb__r1.json"
    wrong.write_text(json.dumps(dict(case="md2", arm="QSLrelpw", uid=wrong.stem,
                                     optimiser="lbfgsb", restart=1)))  # fmt: skip
    with pytest.raises(ValueError, match="does not match its case, target and UID"):
        reducer._bounded_rows(raw, "d3hover", "QSLrelpw")


def test_relative_weight_receipts(reducer) -> None:
    weight_meta = dict(
        weight_source="normalized_start",
        weights_sha256="a" * 64,
        training_forward_s=1.25,
        pilot_optimizer_evaluations=0,
    )
    row = dict(
        case="d3hover",
        payload=dict(qsl=dict(weight_meta, fit_split="fit", fit_case="d3hover")),
        qsl_source=dict(weight_meta, training_record_reused=True),
        metric=dict(weights_sha256=weight_meta["weights_sha256"]),
    )
    w = reducer._relative_weights(row)
    assert w["check"] == "recorded (matching receipt hashes)"
    assert w["training_forward_s"] == 1.25 and w["pilot_optimizer_evaluations"] == 0
    assert w["training_record_reused"] is True
    assert w["weights_sha256"] == "a" * 64

    row["metric"] = dict(weights_sha256="b" * 64)
    assert reducer._relative_weights(row)["check"] == "inconsistent normalized-start receipt"
    row["metric"] = {}
    assert reducer._relative_weights(row)["check"] == "missing weight receipt fields"


def test_parity_screen_uses_both_fixed_r0_order_scopes(reducer, tmp_path, monkeypatch) -> None:
    import numpy as np

    monkeypatch.setattr(reducer, "ROOT", tmp_path)
    new = tmp_path / "profiled-relative-parity"
    old = tmp_path / "profiled-relative"
    cases = {}
    source = dict(weights_sha256="a" * 64, training_forward_s=0.3,
                  weight_source="normalized_start", pilot_optimizer_evaluations=0)  # fmt: skip
    for case in reducer.SCREEN_CASES:
        for root, arm in ((new, "QSLrelpwParity"), (old, "QSLrelpw")):
            uid = f"{case}__{arm}__lbfgsb__r0"
            model = root == new
            pbar = [0.0, 3.0, 0.0, 3.0] if model and case == "nov22" else [0.0] * 4
            row = _bounded(root, uid, pbar, -9.0)
            width = [19.91, 4.68, 19.91, 4.68] if model else [4.68] * 4
            sigma = [3.0, 1.0, 1.0, 3.0] if model else [1.0] * 4
            row.update(
                case=case,
                arm=arm,
                optimiser="lbfgsb",
                restart=0,
                convergence=dict(converged=True),
                qsl_source=source,
                metric={"weights_sha256": source["weights_sha256"]},
            )
            row["payload"].update(
                blades=2,
                qsl=dict(
                    source,
                    fit_case=case,
                    fit_split="fit",
                    fit_data_sha256="b" * 64,
                    start_sha256="c" * 64,
                ),
                held_width=dict(width_phase_hz=width),
                params=dict(
                    pedestal=dict(width_phase_hz=width, sigma2_phase=sigma),
                    alpha_aero=4.0,
                    alpha_motor=0.0,
                    floor=dict(b0=2.0, b1=0.0, static_rel=1.0),
                    shaft=dict(sigma_nu_rad_s=5.0),
                ),
            )
            row["payload"]["pool"]["batch"] = dict(carrier_max_rev_s=50.0)
            row["payload"]["profiled"]["natural"]["ln_sigma2_phase"] = np.log(sigma).tolist()
            row["readouts"]["fit_orders"]["exp"] = (
                [10.0, 1.0, 10.0, 1.0] if model else [1.0, 10.0, 1.0, 10.0]
            )
            row["readouts"].update(
                band_hz=[30.0, 100.0],
                min_rotor_rps=50.0,
                floor_check=dict(ctrl_hz=[30.0], model_minus_gap_db=[0.0]),
            )
            (root / "raw" / f"{uid}.json").write_text(json.dumps(row))
            (root / "spectra").mkdir(exist_ok=True)
            np.savez(root / "spectra" / f"{uid}.npz", heldout_db=[[float(model)]], freqs_hz=[100.0])
        prefix = f"{case}__QSLrelpwParity__lbfgsb__r"
        # The main summary might prefer r1 and flag r0 for cross-start disagreement.
        r0 = dict(
            uid=prefix + "0", has_heldout_spectrum=True, a1c_failures=["D_fn"], v3=0.2, v4=0.2
        )
        r1 = dict(r0, uid=prefix + "1", v3=10.0)
        cases[case] = dict(
            reference=dict(uid=f"{case}__O0__lbfgs__r0", v3=0.0, v4=0.0),
            groups=dict(lbfgsb=dict(starts=[r1, r0])),
        )

    screen = reducer._parity_screen(cases, new, old)
    assert screen["native_profile"]["orders"] == [1, 3]
    assert screen["native_profile"]["rms_db"] == 0.0
    assert screen["fixed_profile"]["orders"] == [2, 4]
    assert screen["fixed_profile"]["rms_db"] == 3.0
    assert screen["promotion"] == "do not promote"
    assert screen["failures"] == ["A4 profile: incumbent common orders"]
    pair = screen["pairs"]["nov22"]
    assert pair["d_fn_heldout_db"] == 1.0
    assert pair["screen"]["d_fn_to_r0_db"] == 0.0
    assert pair["screen"]["a1c_failures"] == []
    assert pair["order_changes"]["blade"]["delta_pbar_a_db"] == [3.0, 3.0]
    assert pair["order_changes"]["nonblade"]["sigma2_phi_cap_hits"] == dict(
        candidate=1, incumbent=0
    )

    path = new / "raw/nov22__QSLrelpwParity__lbfgsb__r0.json"
    row = json.loads(path.read_text())
    row["payload"]["hierarchy"]["pbar_aero_db"] = [0.0, 2.0, 0.0, 2.0]
    path.write_text(json.dumps(row))
    assert reducer._parity_screen(cases, new, old)["promotion"] == "promote"

    row["payload"]["qsl"]["fit_data_sha256"] = "d" * 64
    path.write_text(json.dumps(row))
    screen = reducer._parity_screen(cases, new, old)
    assert screen["native_profile"]["rms_db"] == 0.0
    assert screen["fixed_profile"]["rms_db"] is None
    assert screen["pairs"]["nov22"]["d_fn_heldout_db"] is None
    assert screen["promotion"] == "unscored"

    uid1 = "nov22__QSLrelpwParity__lbfgsb__r1"
    path.with_name(f"{uid1}.json").write_text(json.dumps(dict(row, uid=uid1, restart=1)))

    # Without the O0 references, the CLI still identifies the dedicated output
    # root and writes an unscored verdict; baseline units do not become starts.
    assert reducer.main(["--arm", "QSLrelpwParity"]) == 0
    verdict = json.loads((tmp_path / "profiled-relative-parity-verdict/summary.json").read_text())
    assert verdict["parity_screen"]["promotion"] == "unscored"
    assert verdict["bounded"] == str(new)
    assert verdict["cases"]["nov22"]["n_bounded"] == 2
    assert verdict["a4"] == []
