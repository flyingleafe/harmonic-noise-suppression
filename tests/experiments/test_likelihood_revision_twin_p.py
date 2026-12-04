"""Twin P (parametric bootstrap of a real fit, :mod:`experiments.likelihood_revision.twin`):
truth loading and its sha256 check, the truth manifest guard and the unit list
of ``scripts/lr_twin.py``, the pinned arms' calibration groups, the truth
through the floor correction on a tiny synthetic rig, the cap mask and the A3
split by side."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.likelihood_revision import calibration as C
from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import objective as OB
from experiments.likelihood_revision import twin as TW

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lr_twin  # noqa: E402

PAY = {"params": {"floor": {"b0": 3.0}, "pedestal": {"sigma2_amp": [0.1]}}, "arm": "SL2zp"}
UNIT = "d3hover__SL2zp__lbfgs__r0"


def _unit(fits: Path, uid: str, pay: dict | None = None) -> Path:
    raw = fits / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    case, arm = uid.split("__")[:2]
    row = dict(uid=uid, case=case, arm=arm, optimiser="lbfgs", payload=PAY if pay is None else pay)
    path = raw / f"{uid}.json"
    path.write_text(json.dumps(row))
    return path


def test_parse_truth_units() -> None:
    got = TW.parse_truth_units(["nov18__SL2zp__lbfgs__r0", "d3hover=d3hover__O0p__adam__r1"])
    assert got == {"nov18": "nov18__SL2zp__lbfgs__r0", "d3hover": "d3hover__O0p__adam__r1"}
    assert TW.parse_truth_units(["md2__O0p__lbfgs__r0"] * 2) == {"md2": "md2__O0p__lbfgs__r0"}
    with pytest.raises(ValueError, match="not a fit unit"):
        TW.parse_truth_units(["md2=nov18__O0p__lbfgs__r0"])
    with pytest.raises(ValueError, match="two truth units"):
        TW.parse_truth_units(["nov18__O0p__lbfgs__r0", "nov18__SL2zp__lbfgs__r0"])


def test_fit_truth_loads_and_checks_the_payload(tmp_path: Path) -> None:
    path = _unit(tmp_path, UNIT)
    rec = TW.fit_truth("d3hover", UNIT, tmp_path)
    assert rec == dict(case="d3hover", unit=UNIT, path=str(path), sha256=TW.payload_sha256(PAY),
                       arm="SL2zp", optimiser="lbfgs")  # fmt: skip
    spec = TW.TwinSpec("P", 3, truth=rec["path"], truth_sha256=rec["sha256"])
    pay = TW.truth_payload("d3hover", spec)
    assert pay["params"] == PAY["params"] and pay["twin"]["variant"] == "P"
    assert pay["pole_pairs"] == 0
    _unit(tmp_path, UNIT, pay={**PAY, "arm": "O0p"})  # the unit changed under the spec
    with pytest.raises(ValueError, match="sha256"):
        TW.truth_payload("d3hover", spec)
    with pytest.raises(ValueError, match="case"):
        TW.fit_truth("nov18", UNIT, tmp_path)
    with pytest.raises(FileNotFoundError):
        TW.fit_truth("md2", "md2__O0p__lbfgs__r0", tmp_path)
    with pytest.raises(ValueError, match="twin P"):
        TW.TwinSpec("P", 0)
    with pytest.raises(ValueError, match="twin P"):
        TW.TwinSpec("A", 0, truth=str(path))


def _args(tmp_path: Path, units: list[str] | None, **kw: object) -> argparse.Namespace:
    base = dict(out=tmp_path / "twinsP", fits=tmp_path / "fits", cases=["nov18"], truth_unit=units,
                list=False, push=False)  # fmt: skip
    return argparse.Namespace(**(base | kw))


def test_manifest_guard(tmp_path: Path) -> None:
    a, b = "nov18__SL2zp__lbfgs__r0", "nov18__O0p__lbfgs__r0"
    _unit(tmp_path / "fits", a)
    _unit(tmp_path / "fits", b, pay={**PAY, "arm": "O0p"})
    rec = lr_twin._truths(_args(tmp_path, [a]))["nov18"]
    man = tmp_path / "twinsP" / "manifest" / "nov18.json"
    assert json.loads(man.read_text()) == rec and rec["unit"] == a
    assert lr_twin._truths(_args(tmp_path, [a]))["nov18"] == rec  # the same truth again
    assert lr_twin._truths(_args(tmp_path, None))["nov18"] == rec  # read from the manifest
    with pytest.raises(SystemExit, match="use another --out"):
        lr_twin._truths(_args(tmp_path, [b]))
    _unit(tmp_path / "fits", a, pay={**PAY, "rig": "y"})  # same unit id, another payload
    with pytest.raises(SystemExit, match="use another --out"):
        lr_twin._truths(_args(tmp_path, [a]))
    with pytest.raises(SystemExit, match="not in --cases"):
        lr_twin._truths(_args(tmp_path, ["md2__O0p__lbfgs__r0"]))
    assert lr_twin._truths(_args(tmp_path, None, cases=["md2"])) == {}


def test_fit_lists_the_p_units(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _unit(tmp_path / "fits", "nov18__SL2zp__lbfgs__r0")
    args = _args(tmp_path, ["nov18__SL2zp__lbfgs__r0"], list=True, arms=["O0p", "SL2zp"],
                 seeds=list(range(8)), restarts=[1, 2, 3], device="cpu", deadline_scale=1.0,
                 threads=1, only=None, redo_without_midpoint=False, jobs=1)  # fmt: skip
    assert lr_twin.cmd_fit(args) == 0
    uids = capsys.readouterr().out.split()
    want = [f"nov18__{arm}__s{s}__r0__vP" for arm in ("O0p", "SL2zp") for s in range(8)]
    want += [f"nov18__{arm}__s0__r{r}__vP" for arm in ("O0p", "SL2zp") for r in (1, 2, 3)]
    assert sorted(uids) == sorted(want)
    assert not (tmp_path / "twinsP" / "manifest").exists()  # --list writes nothing


def _stub_windows(split: str) -> list[D.Window]:
    rng = np.random.default_rng(0 if split == "fit" else 1)
    n = 2 * D.SR
    out = []
    for i, s in enumerate((10.0, 20.0) if split == "fit" else (30.0,)):
        t = np.arange(n) / D.SR
        rps = np.stack([f + 4.0 * np.sin(2 * np.pi * 0.3 * t + r) for r, f in
                        enumerate((70.0, 74.0, 78.5, 66.0))])  # fmt: skip
        lines = sum(
            0.1 / k * np.sin(2 * np.pi * k * np.cumsum(rps[r]) / D.SR + r)
            for r in range(4)
            for k in range(1, 5)
        )
        audio = (lines + 0.01 * rng.standard_normal(n))[None, :]
        out.append(
            D.Window("d3set", split, "stub", s, 2.0, D.SR, audio, rps, f"stub_{split}{i}@{s:g}")
        )
    return out


@pytest.fixture(scope="module")
def stub():
    """A tiny D3SET-shaped mono case (no twin)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "_d3_windows", _stub_windows)
    mp.setattr(D, "K_CAP", 4)
    try:
        yield D.build_case("d3set", "fit", device="cpu")
    finally:
        mp.undo()


@pytest.mark.parametrize("arm", ["O0p", "SL2p", "SL2zp"])
def test_pinned_arm_groups(stub, arm: str) -> None:
    fit = OB.Fit(stub, arm)
    sl = C.group_slices(fit.names())
    assert not set(sl) & set(OB.PINNED_KEYS)
    assert all(s.stop > s.start for s in sl.values())
    p = int(fit.get_flat().numel())
    assert sum(s.stop - s.start for s in sl.values()) == p == int(fit.prior_var().numel())
    if arm.startswith("SL2"):
        assert {"sl_log_v", "sl_logit_rho", "sl_log_phi", "sl_common"} <= set(sl)


def test_p_truth_takes_the_floor_correction(stub, tmp_path: Path) -> None:
    """A pinned fit's payload as the P truth: the planted truth's forward floor is
    the rendered (absolute) one, and the pinned arm's flat layout survives."""
    pay = OB.Fit(stub, "O0p").payload()
    _unit(tmp_path, "d3set__O0p__lbfgs__r0", pay=pay)
    rec = TW.fit_truth("d3set", "d3set__O0p__lbfgs__r0", tmp_path)
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "_d3_windows", _stub_windows)
    mp.setattr(D, "K_CAP", 4)
    try:
        spec = TW.TwinSpec("P", 0, truth=rec["path"], truth_sha256=rec["sha256"])
        cc = D.build_case("d3set", "fit", device="cpu", twin=spec)
    finally:
        mp.undo()
    assert cc.meta["twin"]["truth_sha256"] == rec["sha256"]
    planted = TW.planted_payload(TW.truth_payload("d3set", spec), cc)
    fit = OB.Fit.from_payload(cc, "O0p", planted)
    from data_processing.noise_model.v4 import FloorLaw

    law = FloorLaw.from_mapping(pay["params"]["floor"], band_lo_hz=pay["band_hz"][0])
    np.testing.assert_allclose(
        fit.model.ctrl_db().detach().numpy(), law.mean_db + law.ctrl_db(), atol=1e-9
    )
    assert fit.names() == OB.Fit(stub, "O0p").names()


def test_capped_coords() -> None:
    names = [("u_alpha_m", 1), ("u_blo", 1), ("u_bhi", 1), ("u_s2P", 3), ("u_W", 3),
             ("log_nu", 2), ("p_a", 2)]  # fmt: skip
    nat = np.concatenate([
        [3.99, 0.1, 0.5],  # alpha_m at its cap; b0, b1: the 30 Hz edge exponent < 0
        np.log([2.98, 1.0, 0.5]),
        np.log([23.9, 5.0, 1.0]),
        [np.log(0.5), np.log(10.0)],
        [-40.0, -40.0],
    ])  # fmt: skip
    got = C.capped_coords(nat, names)
    want = [1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0]
    np.testing.assert_array_equal(got, np.asarray(want, dtype=bool))
    unc = C.capped_coords(nat, names, uncapped=True)
    np.testing.assert_array_equal(unc, np.asarray([0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], bool))
    pinned = [("p_a", 2), ("log_sigma_nu", 1)]  # a pinned arm: no law edges to read
    assert not C.capped_coords(np.array([-40.0, -40.0, 0.0]), pinned).any()


def test_variance_ratio_excludes_capped_and_a3_splits() -> None:
    rng = np.random.default_rng(0)
    est = rng.standard_normal((6, 2)) * np.array([10.0, 1.0])
    vr = C.variance_ratio(est, np.ones((6, 2)), [("x", 2)], np.full(2, np.inf),
                          exclude=np.array([True, False]), n_boot=50)  # fmt: skip
    assert vr["x"]["n_identified"] == 2 and vr["x"]["n_capped"] == 1
    assert vr["x"]["ratio"] == pytest.approx(est[:, 1].var(ddof=1))
    nan = float("nan")
    groups = {
        "g1": dict(ratio=0.1, n_identified=2, n_capped=0),
        "g2": dict(ratio=5.0, n_identified=1, n_capped=0),
        "g3": dict(ratio=nan, n_identified=1, n_capped=1),
        "g4": dict(ratio=1.0, n_identified=3, n_capped=1),
    }
    c = C.a3_verdict({"md2": groups})["cases"]["md2"]
    assert not c["pass"]
    assert c["conservative"] == {"g1": 0.1} and c["overconfident"] == {"g2": 5.0}
    assert c["at_cap"] == {"g3": [1, 1], "g4": [1, 3]}
    md = lr_twin._a3_split(c)
    assert "conservative < 1/3: g1 0.10" in md and "overconfident > 3: g2 5.00" in md
    assert "g3 1/1, g4 1/3" in md


def test_p_only_summary_renders_calibration_without_amplitude_panel() -> None:
    vr = {"p_a": dict(ratio=0.25, n_identified=4)}
    summary = dict(
        truths={"d3hover": dict(unit=UNIT, sha256="ab" * 32)},
        verdicts=dict(
            P1c=C.p1c_verdict({}, {}) | {"applicable": False},
            P1d_twin=C.verdict_of({}) | {"applicable": False},
            P1e={"status": "unscored", "applicable": False, "pass": False, "amplitude": {}},
            A3={"SL2p": C.a3_verdict({"d3hover": vr})},
        ),
        cells={
            "d3hover": {
                "SL2p": dict(
                    groups={
                        "p_a": dict(
                            unit="dB",
                            n_identified=4,
                            n_coords=8,
                            variance_ratio=0.25,
                            vr_lo=0.12,
                            vr_hi=0.42,
                            sandwich_median_ratio_identified=0.50,
                            sandwich_trace_ratio=0.75,
                            recovery_truth_median=1.25,
                        )
                    },  # fmt: skip
                    trace=dict(
                        movement_last10_median={},
                        terminations={"rtol": 8},
                        iterations_median=150,
                        gmax_stop_median=0.02,
                        mid_spectrum_rms_db_median=0.1,
                        n_midpoint=8,
                        mid_flat_change_median={},
                    ),  # fmt: skip
                    restarts={"1": dict(objective_gap=1.25, max_group_se=0.5)},
                )
            }
        },
        caveats=[],
        basin_left=[],
        prior_dominated_cw_data_o0=[],
    )
    md = lr_twin.summary_md(summary)
    assert f"d3hover `{UNIT}`" in md
    assert "**A3 (identified groups not at a cap)** SL2p: FAIL" in md
    assert "conservative < 1/3: p_a 0.25" in md
    assert "| p_a | dB | 4/8 · 0.25 [0.12–0.42] · 0.50/0.75 · 1.25 |" in md
    assert "d3hover SL2p restarts" in md
    assert "**P1c, P1d (twin half), P1e**: not applicable" in md
    assert "**P1d (twin half)**" not in md and "**P1e**" not in md
    assert "## SL level hyperparameters" not in md


def _spd(p: int, seed: int) -> np.ndarray:
    a = np.random.default_rng(seed).standard_normal((p, p))
    return a @ a.T + p * np.eye(p)


def test_law_se_free_arm_unchanged() -> None:
    """All laws fitted: the delta method over every law coordinate, the floor
    edges' correlation included (reference: the full Jacobian of law_values)."""
    names = [("p_a", 2)] + [(c, 1) for c in C.LAW_COORDS] + [("z", 2)]
    p = 2 + len(C.LAW_COORDS) + 2
    x = np.random.default_rng(1).normal(0.0, 0.3, p)
    x[2 + C.LAW_COORDS.index("u_blo")], x[2 + C.LAW_COORDS.index("u_bhi")] = 1.2, 2.5
    hinv, v = _spd(p, 2), _spd(p, 3)
    i_lo, i_hi = 2 + C.LAW_COORDS.index("u_blo"), 2 + C.LAW_COORDS.index("u_bhi")
    hinv[i_lo, i_hi] = hinv[i_hi, i_lo] = 0.9 * np.sqrt(hinv[i_lo, i_lo] * hinv[i_hi, i_hi])
    got = C.law_se(x, names, v, hinv)
    idx = [2 + j for j in range(len(C.LAW_COORDS))]

    def f(u: np.ndarray) -> np.ndarray:
        vals = C.law_values(dict(zip(C.LAW_COORDS, u, strict=True)))
        return np.array([vals[k] for k in C.LAWS])

    jac = np.zeros((len(C.LAWS), p))
    for j, i in enumerate(idx):
        e = np.zeros(len(idx))
        e[j] = 1e-6
        jac[:, i] = (f(x[idx] + e) - f(x[idx] - e)) / 2e-6
    assert list(got) == list(C.LAWS)
    for n, k in enumerate(C.LAWS):
        assert "held" not in got[k]
        assert got[k]["value"] == pytest.approx(f(x[idx])[n])
        assert got[k]["se_claimed"] == pytest.approx(np.sqrt(jac[n] @ hinv @ jac[n]), rel=1e-9)
        assert got[k]["se_sandwich"] == pytest.approx(np.sqrt(jac[n] @ v @ jac[n]), rel=1e-9)
    # the edges' covariance enters b0's se (it differs once the correlation is dropped)
    h_unc = hinv.copy()
    h_unc[i_lo, i_hi] = h_unc[i_hi, i_lo] = 0.0
    assert C.law_se(x, names, v, h_unc)["b0"]["se_claimed"] != pytest.approx(
        got["b0"]["se_claimed"]
    )


def test_law_se_pinned_arm_holds_its_laws() -> None:
    names = [("p_a", 2), ("log_sigma_nu", 1), ("z", 3)]
    hinv, v = _spd(6, 4), _spd(6, 5)
    x = np.array([-40.0, -41.0, 0.7, 0.1, 0.2, 0.3])
    with pytest.raises(KeyError, match="neither fitted nor held"):
        C.law_se(x, names, v, hinv)
    held = C.held_laws(OB.PINNED_LAWS)
    got = C.law_se(x, names, v, hinv, held=held)
    s = got["log_sigma_nu"]
    assert "held" not in s and s["value"] == pytest.approx(0.7)
    assert s["se_claimed"] == pytest.approx(np.sqrt(hinv[2, 2]))
    assert s["se_sandwich"] == pytest.approx(np.sqrt(v[2, 2]))
    assert s["ratio"] == pytest.approx(v[2, 2] / hinv[2, 2])
    for k in ("alpha_a", "alpha_m", "b0", "b1", "a_sigma", "log_s"):
        assert got[k]["held"] and got[k]["se_claimed"] is None and got[k]["ratio"] is None
        assert got[k]["value"] == pytest.approx(held[k])
    assert held["log_s"] == pytest.approx(np.log(OB.PINNED_LAWS["s"]))


def test_real_stage_on_a_pinned_arm(stub, tmp_path: Path, monkeypatch) -> None:
    """``real`` on an O0p fit (CPU, tiny synthetic rig): the Hessian arrays are
    on disk before the law readout, reusable (the readout recomputed from the
    saved arrays agrees), and the fitted shaft law has a finite SE."""
    monkeypatch.setattr(D, "_d3_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 4)
    src = tmp_path / "fits" / "raw" / "d3set__O0p__lbfgs__r0.json"
    src.parent.mkdir(parents=True)
    src.write_text(json.dumps(dict(case="d3set", arm="O0p", payload=OB.Fit(stub, "O0p").payload())))
    out = tmp_path / "real"
    npz = out / "arrays" / "d3set__O0p.npz"
    law_se = C.law_se
    seen = []

    def spy(*a, **kw):
        seen.append(npz.exists())
        return law_se(*a, **kw)

    monkeypatch.setattr(C, "law_se", spy)
    unit = lr_twin.Unit(uid="d3set__O0p", params=dict(
        case="d3set", arm="O0p", fit_json=str(src), converged=True, objective=0.0, out=str(out),
        rel_step=1e-3, device="cpu", threads=1, git=None))  # fmt: skip
    rec = lr_twin._real_worker(unit)
    assert seen == [True]
    arr = np.load(npz)
    assert {"H", "H_prior", "J", "Hinv"} <= set(arr.files) and np.isfinite(arr["H"]).all()
    s = rec["laws"]["log_sigma_nu"]
    assert "held" not in s and np.isfinite(s["se_claimed"]) and s["se_claimed"] > 0
    assert rec["laws"]["b0"]["held"] and rec["laws"]["b0"]["value"] == OB.PINNED_LAWS["b0"]
    again = law_se(rec["flat"], rec["names"], arr["Hinv"] @ arr["J"] @ arr["Hinv"], arr["Hinv"],
                   held=C.held_laws(OB.PINNED_LAWS))  # fmt: skip
    assert again["log_sigma_nu"]["se_sandwich"] == pytest.approx(s["se_sandwich"])


def test_coverage_gate(tmp_path: Path) -> None:
    import lr_twinp_coverage as COV

    sha, unit = "ab" * 32, "md2__SL2p__lbfgs__r0"
    tw = dict(variant="P", truth_unit=unit, truth_sha256=sha)
    (tmp_path / "manifest").mkdir()
    (tmp_path / "manifest" / "md2.json").write_text(json.dumps(dict(unit=unit, sha256=sha)))
    for stage in ("fit", "polish", "hess"):
        (tmp_path / stage / "raw").mkdir(parents=True)
    (tmp_path / "hess" / "arrays").mkdir()
    uids = [f"md2__O0p__s{s}__r0__vP" for s in range(3)] + ["md2__O0p__s0__r1__vP"]
    for u in uids:
        (tmp_path / "fit" / "raw" / f"{u}.json").write_text(json.dumps(dict(twin=tw)))
        (tmp_path / "polish" / "raw" / f"{u}.json").write_text(
            json.dumps(dict(twin=tw, ok=u != uids[1]))
        )
    for s in (0, 1):
        u = f"md2__O0p__s{s}__r0__vP"
        (tmp_path / "hess" / "raw" / f"{u}.json").write_text(json.dumps(dict(twin=tw)))
        (tmp_path / "hess" / "arrays" / f"{u}.npz").write_bytes(b"")
    args = (tmp_path, {"md2": (unit, sha)}, ["O0p"], 3, [1], [0, 1])
    res = COV.coverage(*args)
    assert res["complete"] and res["unpolished"] == [uids[1]]
    assert res["counts"] == dict(manifests=1, fit=4, hess_json=2, hess_npz=2, polish=4)
    (tmp_path / "polish" / "raw" / f"{uids[3]}.json").unlink()
    (tmp_path / "fit" / "raw" / "md2__O0p__s0__r0__vP.err").write_text("boom")
    res = COV.coverage(*args)
    assert not res["complete"]
    assert (
        f"polish: missing {uids[3]}" in res["gaps"]
        and "fit: md2__O0p__s0__r0__vP.err" in res["gaps"]
    )
    res = COV.coverage(tmp_path, {"md2": (unit, "cd" * 32)}, ["O0p"], 3, [1], [0, 1])
    assert "md2: manifest names md2__SL2p__lbfgs__r0 abababababab" in res["gaps"]
