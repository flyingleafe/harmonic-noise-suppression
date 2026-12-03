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
