"""``scripts/lr_profile_transport.py`` (amendment 24): own-order removal is the
forward with that aerodynamic order's line power zeroed and nothing else (a
motor line at the same frequency and the neighbours' skirts stay), and the level
transfer moves the target's levels towards the donor's ``pbar`` only on the
listed orders."""

from __future__ import annotations

import json
import math

import lr_profile_transport as LPT
import numpy as np
import pytest
import torch

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import profiled as PR
from tests.experiments.test_likelihood_revision_objective import _QSL, _stub_windows


def _stub(mp: pytest.MonkeyPatch) -> None:
    mp.setattr(D, "_nov_windows", _stub_windows)
    mp.setattr(D, "K_CAP", 4)
    mp.setattr(D, "POLE_PAIRS", 1)


@pytest.fixture(scope="module")
def tiny_prof():
    """Stub nov18 windows (four orders); ``POLE_PAIRS = 1`` puts a motor line at
    order 3, the same frequency as the third aerodynamic order."""
    mp = pytest.MonkeyPatch()
    _stub(mp)
    try:
        cc = D.build_case("nov18", "fit", device="cpu")
    finally:
        mp.undo()
    assert cc.data.k_max == 4 and np.asarray(cc.data.motor_orders).tolist() == [3]
    return PR.Profiled(cc, dict(_QSL), init=None, check_start=False)


def _p_m_set(fit, value: float | None, add: float = 0.0):
    """``p_m`` set to ``value`` (or raised by ``add`` dB); returns the restore."""
    p = fit.model.params["p_m"]
    keep = p.detach().clone()
    with torch.no_grad():
        if value is None:
            p.add_(add)
        else:
            p.fill_(value)

    def restore() -> None:
        with torch.no_grad():
            p.copy_(keep)

    return restore


def test_removal_is_the_direct_forward_and_keeps_motor_and_neighbours(tiny_prof) -> None:
    fit = tiny_prof.fit
    res = LPT.own_order_removal(fit)
    assert res["orders"].tolist() == [1, 2, 3, 4]
    assert res["motor_overlap"].tolist() == [False, False, True, False]
    native = LPT.LF._order_sums(fit, fit.expected_mic_mean())[0]
    np.testing.assert_allclose(res["total"], native[:4], rtol=1e-12)
    for j, k in enumerate(res["orders"]):
        d = LPT.direct_removal(fit, int(k))["minus_own"]
        assert d == pytest.approx(res["minus_own"][j], rel=1e-10)
        # linear power: total = minus_own + own while nothing is clamped
        assert res["clamped_native"][j] == res["clamped_removed"][j] == 0
        assert res["total"][j] == pytest.approx(res["minus_own"][j] + res["own"][j], rel=1e-10)
        assert res["drop_db"][j] > 0
        # what stays is more than the floor: the other lines' skirts (and the motor)
        assert res["minus_own"][j] > res["floor"][j] * (1 + 1e-6)
    # the motor line at order 3 (same frequency) is kept: zeroing it too lowers the remainder
    restore = _p_m_set(fit, -math.inf)
    try:
        no_motor = LPT.direct_removal(fit, 3)["minus_own"]
    finally:
        restore()
    assert no_motor < res["minus_own"][2] * (1 - 1e-6)
    # a loud motor at order 3 masks its own aerodynamic order: the drop shrinks,
    # the factorized path still equals the direct forward
    restore = _p_m_set(fit, None, add=30.0)
    try:
        loud = LPT.own_order_removal(fit)
        assert LPT.direct_removal(fit, 3)["minus_own"] == pytest.approx(
            loud["minus_own"][2], rel=1e-10
        )
    finally:
        restore()
    assert loud["own"][2] == pytest.approx(res["own"][2], rel=1e-12)
    assert loud["drop_db"][2] < res["drop_db"][2] - 1.0


def test_level_shift_scales_only_the_shifted_order(tiny_prof) -> None:
    """+10 dB on order 2 multiplies its own line power by exactly 10 and leaves
    the other orders' own contributions unchanged."""
    fit, prof = tiny_prof.fit, tiny_prof
    x = prof.get_x()
    nat = prof.natural()
    hier = prof.hierarchy()
    p = np.asarray(nat["p_a_db"])
    pt = p.mean(axis=0)
    p_cf, shift = LPT.translate_levels(p, pt, pt + np.array([0.0, 10.0, 0.0, 0.0]), [2])
    assert shift.tolist() == [0.0, 10.0, 0.0, 0.0]
    base = LPT.own_order_removal(fit)
    try:
        prof.set_x(LPT._with_levels(x, nat, p_cf), hierarchy=hier)
        cf = LPT.own_order_removal(fit)
    finally:
        prof.set_x(x, hierarchy=hier)
    np.testing.assert_allclose(cf["own"][1], 10.0 * base["own"][1], rtol=1e-10)
    np.testing.assert_allclose(cf["own"][[0, 2, 3]], base["own"][[0, 2, 3]], rtol=1e-12)
    assert cf["total"][1] > base["total"][1]


def test_translate_direction_contrasts_and_untouched_orders() -> None:
    rng = np.random.default_rng(0)
    p = rng.normal(20.0, 5.0, (4, 6))
    pt = rng.normal(20.0, 3.0, 6)
    pd = pt + np.array([1.0, -4.0, 2.5, 7.0, -3.0, 0.5])
    p2, shift = LPT.translate_levels(p, pt, pd, [5, 2, 4])
    # the target moves towards the donor: up where the donor is louder, down where quieter
    np.testing.assert_allclose(shift, [0.0, -4.0, 0.0, 7.0, -3.0, 0.0])
    np.testing.assert_allclose(p2.mean(axis=0) - p.mean(axis=0), shift, atol=1e-12)
    np.testing.assert_allclose(p2 - p2.mean(axis=0), p - p.mean(axis=0), atol=1e-12)
    assert np.array_equal(p2[:, [0, 2, 5]], p[:, [0, 2, 5]])
    with pytest.raises(ValueError, match="pbar shapes"):
        LPT.translate_levels(p, pt[:5], pd[:5], [1])


def test_with_levels_replaces_only_the_level_block(tiny_prof) -> None:
    nat = tiny_prof.natural()
    x = LPT._x(nat)
    p = np.asarray(nat["p_a_db"]) + 3.0
    y = LPT._with_levels(x, nat, p)
    n = p.size
    np.testing.assert_array_equal(y[:n], p.ravel())
    np.testing.assert_array_equal(y[n:], x[n:])


def test_direct_orders_and_tree_compare() -> None:
    assert LPT._direct_orders(range(2, 93), [21, 42, 63, 84, 105]) == [2, 21, 92]
    assert LPT._direct_orders([4, 5], [21]) == [4, 5]
    c = LPT.compare_tree(dict(a=[1.0, 2.0 + 1e-9], s="x"), dict(a=[1.0, 2.0], s="y"))
    assert c["max_scaled"] == pytest.approx(5e-10) and c["worst"] == ".a[1]"
    assert c["strings"] == [".s"] and c["structure"] == []
    assert LPT.compare_tree(dict(a=[1.0]), dict(a=[1.0, 2.0]))["structure"] == [".a"]


def _write_unit(case: str, src, refs, shift_db: float) -> dict:
    """A ``QSLpw`` r0 receipt in the ``lr_profiled.py`` format at the start plus
    ``shift_db`` on every level (stub windows), and a fake O0 reference."""
    import lr_profiled as LP

    cc = D.build_case(case, "fit", device="cpu")
    prof = PR.Profiled(cc, dict(_QSL), init=None, check_start=False)
    x = prof.get_x()
    x[: prof.leaves[0].numel()] += shift_db
    f = prof.value(x)
    pay = prof.fit.payload()
    pay["profiled"] = dict(natural={k: np.asarray(v).tolist() for k, v in prof.natural().items()})
    ch = D.build_case(case, "heldout", device="cpu")
    fh = PR.Profiled(ch, dict(_QSL), init=None, check_start=False)
    fh.set_x(x, hierarchy=prof.hierarchy())
    uid = f"{case}__QSLpw__lbfgsb__r0"
    readouts = LP._readouts(prof, ch, fh, uid, src)
    lo, hi = prof.bounds()
    hits, i = {}, 0
    for name, n in prof.names():
        if name in ("log_sigma_nu", "ln_sigma2_phase"):
            hits[name] = dict(lower=int((x[i : i + n] <= lo[i : i + n]).sum()),
                              upper=int((x[i : i + n] >= hi[i : i + n]).sum()))  # fmt: skip
        i += n
    row = LPT.LF._finite(dict(uid=uid, case=case, arm="QSLpw", optimiser="lbfgsb", restart=0,
                              converged=True, final_objective=f, bound_hits=hits, payload=pay,
                              readouts=readouts, git=None, device_name="cpu"))  # fmt: skip
    (src / "raw").mkdir(parents=True, exist_ok=True)
    (src / "raw" / f"{uid}.json").write_text(json.dumps(row))
    ref = dict(row, uid=f"{case}__O0__adam__r0", arm="O0")
    (refs / "raw").mkdir(parents=True, exist_ok=True)
    (refs / "spectra").mkdir(parents=True, exist_ok=True)
    (refs / "raw" / f"{ref['uid']}.json").write_text(json.dumps(ref))
    (refs / "spectra" / f"{ref['uid']}.npz").write_bytes(
        (src / "spectra" / f"{uid}.npz").read_bytes()
    )
    return row


def test_run_end_to_end_on_stub_receipts(tmp_path, monkeypatch) -> None:
    """Replay, A4 identity, removal with its direct check and both transfer
    directions on two stub receipts; the target louder in the donor moves up."""
    _stub(monkeypatch)
    src, fits, out = tmp_path / "profiled", tmp_path / "fits", tmp_path / "out"
    rows = {c: _write_unit(c, src, fits, s) for c, s in (("nov18", 0.0), ("nov22", 6.0))}
    shas = {c: LPT._sha_file(src / "raw" / f"{r['uid']}.json") for c, r in rows.items()}
    monkeypatch.setattr(LPT, "SOURCE_SHA256", shas)
    a4 = LPT.LF._a4_profile(rows["nov18"], rows["nov22"])
    assert a4["check"] == "fail" and a4["n_orders"] > 0
    refs = json.dumps({c: f"{c}__O0__adam__r0" for c in rows})
    argv = ["--source", str(src), "--fits", str(fits), "--out", str(out), "--threads", "1",
            "--refs", refs, "--a4-rms", repr(a4["rms_db"]), "--a4-n", str(a4["n_orders"])]  # fmt: skip
    assert LPT.main(argv) == 0
    s = json.loads((out / "summary.json").read_text())
    assert (out / "summary.md").is_file()
    for c in rows:
        assert s["replay"][c]["failed"] == [] and s["replay"][c]["visible"]["same"]
        assert all(d["rel_diff"] <= LPT.SUM_RTOL for d in s["removal"]["direct"][c]["checks"])
    c1 = s["removal"]["a4_orders"]
    assert c1["orders"] == a4["orders"] and c1["original_rms_db"] == pytest.approx(a4["rms_db"])
    t18, t22 = s["transfer"]["nov18"], s["transfer"]["nov22"]
    ks = np.asarray(c1["orders"]) - 1
    d = np.asarray(c1["d_pbar_db"])
    assert np.all(d > 0)  # nov22 is the louder donor on every A4 order
    np.testing.assert_allclose(np.asarray(t18["shift_db"])[ks], d)
    np.testing.assert_allclose(np.asarray(t22["shift_db"])[ks], -d)
    for t in (t18, t22):
        assert t["checks"]["contrast_max_abs_db"] <= 1e-12
        assert t["checks"]["outside_orders_bitwise"] and t["checks"]["other_coordinates_bitwise"]
        assert t["d_fn_native_vs_counterfactual_db"] > 0
    # the louder donor raises the quieter target's predicted A4-order power, and vice versa
    e18 = np.asarray(t18["counterfactual"]["order_err_db_a4"]) - np.asarray(
        t18["native"]["order_err_db_a4"]
    )
    e22 = np.asarray(t22["counterfactual"]["order_err_db_a4"]) - np.asarray(
        t22["native"]["order_err_db_a4"]
    )
    assert np.all(e18 < 0) and np.all(e22 > 0)  # obs/exp in dB: exp up -> error down


def test_partition_shifts_are_disjoint_and_add_in_native_linear_power(tiny_prof) -> None:
    x, nat, hier = tiny_prof.get_x(), tiny_prof.natural(), tiny_prof.hierarchy()
    fit = tiny_prof.fit
    native = fit.expected_mic_mean().cpu().numpy()[:, fit.groups.band_idx]
    # Order 3 (overlapping motor) is exactly at the threshold on one flight.
    sets = LPT._partition([1, 2, 3], {"nov18": [2.9, 4.0, 0.0], "nov22": [1.0, 1.0, 3.0]})
    assert sets == {"double_weak": [1], "other": [2, 3], "all": [1, 2, 3]}
    base = nat["pbar_a"]
    power, shifts = LPT._partition_power(
        tiny_prof, x, hier, nat, base, base + np.array([-6.0, 2.0, 4.0, 9.0]), sets
    )
    np.testing.assert_allclose(shifts["double_weak"], [-6.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(shifts["other"], [0.0, 2.0, 4.0, 0.0])
    np.testing.assert_array_equal(shifts["double_weak"] + shifts["other"], shifts["all"])
    assert np.all(power["double_weak"] < native) and np.all(power["other"] > native)
    np.testing.assert_allclose(
        power["double_weak"] + power["other"] - native, power["all"], rtol=LPT.SUM_RTOL, atol=0
    )
    np.testing.assert_array_equal(tiny_prof.get_x(), x)
