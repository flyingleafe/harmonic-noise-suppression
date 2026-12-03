"""Observed bounded curvature (:mod:`experiments.likelihood_revision.profiled_curvature`)
on a tiny synthetic box problem, and the QSLrelpw replay's refusal of other weight
provenance (``scripts/lr_profiled_curvature.py``): seconds, no model."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from experiments.likelihood_revision import profiled_curvature as PC

# f(x) = 0.5 x^T A x + b^T x + c x_0^3 on the box below. x_2 sits on its upper
# bound with a strong pull outward (g_2 < 0); x_3 on its lower bound with a
# vanishing gradient (weak). The free block (x_0, x_1) has one negative mode.
A = np.array(
    [
        [1.0, 2.0, 0.3, 0.0],
        [2.0, 1.0, 0.0, 0.1],
        [0.3, 0.0, 2.0, 0.0],
        [0.0, 0.1, 0.0, 1.0],
    ]
)
LO = np.array([-5.0, -5.0, -5.0, 0.0])
HI = np.array([5.0, 5.0, 1.0, 5.0])
X = np.array([0.0, 0.0, 1.0, 0.0])
B = -A @ X - np.array([0.0, 0.0, 4.0, 0.0])  # g = A x + b: g_0 = g_1 = g_3 = 0, g_2 = -4
C3 = 0.1
NAMES = [("free", 2), ("cap", 1), ("floor", 1)]


def _inside(x: np.ndarray) -> None:
    assert np.all(x >= LO) and np.all(x <= HI), f"evaluated outside the box: {x}"


def value(x: np.ndarray) -> float:
    _inside(x)
    return float(0.5 * x @ A @ x + B @ x + C3 * x[0] ** 3)


def grad(x: np.ndarray) -> np.ndarray:
    _inside(x)
    g = A @ x + B
    g[0] += 3 * C3 * x[0] ** 2
    return g


def test_box_hessian_never_leaves_the_box_and_is_exact_on_a_quadratic() -> None:
    steps = PC.fd_steps_box(X, 1e-3)
    H, rec = PC.fd_hessian_box(grad, X, LO, HI, steps)
    np.testing.assert_allclose(H, A, atol=1e-8)
    assert rec["sides"] == {"central": 2, "one_sided": 2}
    assert rec["one_sided_coords"] == [2, 3]
    assert rec["asymmetry"] < 1e-8


def test_kkt_signs_and_strength() -> None:
    st = PC.bound_status(X, LO, HI)
    assert list(st) == ["free", "free", "upper", "lower"]
    rep = PC.kkt_report(value, X, LO, HI, grad(X), PC.fd_steps_box(X, 1e-3), st, NAMES)
    rows = {r["index"]: r for r in rep["rows"]}
    assert rows[2]["bound"] == "upper" and rows[2]["multiplier"] == pytest.approx(4.0)
    assert rows[2]["kkt_sign_ok"] and rows[2]["strength"] == "strong"
    assert rows[2]["group"] == "cap"
    assert rows[3]["strength"] == "weak" and rows[3]["multiplier"] == pytest.approx(0.0, abs=1e-12)
    assert rep["n_weak"] == 1 and rep["limitation"] and rep["n_wrong_sign"] == 0
    # a wrong-sign bound (pull into the box) is reported, not hidden
    g = grad(X)
    g[2] = +4.0
    bad = PC.kkt_report(value, X, LO, HI, g, PC.fd_steps_box(X, 1e-3), st, NAMES)
    assert bad["n_wrong_sign"] == 1


def test_free_spectrum_keeps_the_negative_mode_and_sandwich_is_not_certified() -> None:
    steps = PC.fd_steps_box(X, 1e-3)
    H, _ = PC.fd_hessian_box(grad, X, LO, HI, steps)
    H2, _ = PC.fd_hessian_box(grad, X, LO, HI, 0.5 * steps)
    free = PC.bound_status(X, LO, HI) == "free"
    spec = PC.free_spectrum(H, H2, free)
    assert spec["n_free"] == 2 and spec["n_negative"] == 1 and spec["n_negative_resolved"] == 1
    np.testing.assert_allclose(sorted(spec["eigenvalues"]), [-1.0, 3.0], atol=1e-6)
    assert not spec["positive_definite_resolved"]
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(40, 4))
    sw = PC.free_sandwich(H, scores, free, spec)
    assert not sw["certified"] and sw["n_retained"] == 1
    assert sw["dropped_modes"][0]["eigenvalue"] == pytest.approx(-1.0, abs=1e-6)


def test_free_sandwich_certified_on_a_positive_free_block() -> None:
    Hp = np.array([[2.0, 0.5, 9.0], [0.5, 1.0, 9.0], [9.0, 9.0, 9.0]])
    free = np.array([True, True, False])
    spec = PC.free_spectrum(Hp, Hp, free)
    assert spec["positive_definite_resolved"]
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(30, 3)) * [1.0, 2.0, 100.0]  # the bound row's scores are ignored
    sw = PC.free_sandwich(Hp, scores, free, spec)
    Hff = Hp[:2, :2]
    D = scores[:, :2] - scores[:, :2].mean(axis=0)
    J = 30 / 29 * D.T @ D
    Hi = np.linalg.inv(Hff)
    assert sw["certified"]
    np.testing.assert_allclose(sw["J"], J)
    np.testing.assert_allclose(sw["V"], Hi @ J @ Hi, rtol=1e-10)
    np.testing.assert_allclose(sw["se_claimed"], np.sqrt(np.diag(Hi)))


def test_score_sum_check() -> None:
    s = np.array([[1.0, 2.0], [3.0, -1.0]])
    gp = np.array([0.5, 0.5])
    assert PC.score_sum_check(s, gp, s.sum(0) + gp)["max_abs"] == 0.0
    assert PC.score_sum_check(s, gp, s.sum(0))["max_abs"] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def cli():
    path = Path(__file__).resolve().parents[2] / "scripts" / "lr_profiled_curvature.py"
    spec = importlib.util.spec_from_file_location("lr_profiled_curvature_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _relative_row() -> dict:
    w = "a" * 64
    qsl = dict(phi=[2.0], eta=[0.5], classes=["c"], weight_source="normalized_start",
               pilot_optimizer_evaluations=0, fit_case="nov18", fit_split="fit",
               fit_data_sha256="d" * 64, start_sha256="s" * 64, weights_sha256=w)  # fmt: skip
    src = dict(weight_source="normalized_start", weights_sha256=w, pilot_optimizer_evaluations=0)
    return dict(uid="nov18__QSLrelpw__lbfgsb__r0", case="nov18", arm="QSLrelpw",
                optimiser="lbfgsb", restart=0, converged=True, payload=dict(qsl=qsl),
                qsl_source=src, metric=dict(weights_sha256=w))  # fmt: skip


def _pilot_receipt(r: dict) -> None:
    """A fitted-pilot QSLpw receipt substituted for the relative one."""
    r.update(arm="QSLpw")
    r["payload"]["qsl"].update(pilot_unit="nov18__O0p__lbfgs__r0", pilot_optimizer_evaluations=2000)


@pytest.mark.parametrize(
    "breaks",
    [
        _pilot_receipt,
        lambda r: r["metric"].update(weights_sha256="b" * 64),  # metric bound to other weights
        lambda r: r["payload"]["qsl"].update(fit_case="nov22"),  # weights from other data
    ],
    ids=["pilot-arm", "misbound-metric", "other-recording-weights"],
)
def test_relative_replay_refuses_other_weight_provenance(cli, breaks) -> None:
    uid = "nov18__QSLrelpw__lbfgsb__r0"
    cli._check_source(_relative_row(), "QSLrelpw", uid, "nov18")
    row = _relative_row()
    breaks(row)
    with pytest.raises(RuntimeError):
        cli._check_source(row, "QSLrelpw", uid, "nov18")
