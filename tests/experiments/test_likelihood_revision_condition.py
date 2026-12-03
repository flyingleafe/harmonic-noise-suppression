"""``optim.run_lbfgs`` with a fixed initial inverse metric and
``scripts/lr_condition.py``'s metric, on anisotropic quadratics."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.optim.lbfgs import _strong_wolfe

from experiments.likelihood_revision import optim as OP

P = 8


@pytest.fixture(scope="module")
def lr_condition():
    path = Path(__file__).resolve().parents[2] / "scripts" / "lr_condition.py"
    spec = importlib.util.spec_from_file_location("lr_condition_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Model:
    def __init__(self, owner: _Quad) -> None:
        self.owner = owner

    def snapshot(self) -> dict[str, np.ndarray]:
        x = self.owner.x.numpy()
        return dict(levels_db=x[:3], exponents=x[3:4], floor_ctrl_db=x[4:6],
                    log_sigma_nu=x[6:7], log_s=x[7:8])  # fmt: skip


class _Quad:
    """``f = 1000 + (x - c)' A (x - c) / 2`` with ``A`` rotated, eigenvalues over
    six decades and the coordinates scaled over two (the Fit surface the
    optimiser reads)."""

    def __init__(self, start: np.ndarray, *, decades: float = 6.0) -> None:
        rng = np.random.default_rng(1)
        q = np.linalg.qr(rng.standard_normal((P, P)))[0]
        s = np.diag(10.0 ** np.linspace(-1.0, 1.0, P))
        a = s @ q @ np.diag(10.0 ** np.linspace(-decades / 2, decades / 2, P)) @ q.T @ s
        self.a = torch.as_tensor(0.5 * (a + a.T))
        self.c = torch.as_tensor(rng.standard_normal(P))
        self.x = torch.as_tensor(start, dtype=torch.float64).clone()
        self.device = torch.device("cpu")
        self.model = _Model(self)
        self.extra: dict[str, Tensor] = {}

    def get_flat(self) -> Tensor:
        return self.x.clone()

    def set_flat(self, x: Tensor) -> None:
        self.x = x.detach().clone()

    def value_and_grad(self) -> tuple[float, Tensor]:
        r = self.x - self.c
        return 1000.0 + 0.5 * float(r @ self.a @ r), self.a @ r


def _starts() -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    return [rng.normal(0.0, 3.0, P), rng.normal(0.0, 3.0, P)]


def _reference_lbfgs(fit, max_iter, history, window, rtol):
    """``optim.run_lbfgs`` as committed before the metric option (bc36ad3e), verbatim."""
    run_ = OP._Run(fit, None)
    x = fit.get_flat()
    f, g = run_.fg(x)
    run_.log(0, f, g)
    s_hist: list[Tensor] = []
    y_hist: list[Tensor] = []
    stop, it = "max_iter", 0

    def obj(x0, t, d):
        return run_.fg(x0 + t * d)

    for it in range(1, int(max_iter) + 1):
        if not math.isfinite(f):
            stop, it = "nonfinite", it - 1
            break
        q = -g
        if s_hist:
            rho = [1.0 / float(y @ s) for s, y in zip(s_hist, y_hist, strict=True)]
            al = []
            for s, y, r in zip(reversed(s_hist), reversed(y_hist), reversed(rho), strict=True):
                a = r * float(s @ q)
                al.append(a)
                q = q - a * y
            q = q * (float(s_hist[-1] @ y_hist[-1]) / float(y_hist[-1] @ y_hist[-1]))
            for s, y, r, a in zip(s_hist, y_hist, rho, reversed(al), strict=True):
                b = r * float(y @ q)
                q = q + (a - b) * s
        d = q
        gtd = float(g @ d)
        if gtd > -1e-300:
            s_hist.clear()
            y_hist.clear()
            d, gtd = -g, -float(g @ g)
        t0 = min(1.0, 1.0 / float(g.abs().sum())) if not s_hist else 1.0
        f_new, g_new, t, _n_ls = _strong_wolfe(obj, x, t0, d, f, g, gtd)
        t = float(t)
        step = t * d
        if not math.isfinite(float(f_new)) or float(f_new) > f:
            stop, it = "line_search_failed", it - 1
            break
        y = g_new - g
        ys = float(y @ step)
        if ys > 1e-10:
            if len(s_hist) == history:
                s_hist.pop(0)
                y_hist.pop(0)
            s_hist.append(step)
            y_hist.append(y)
        x, f, g = x + step, float(f_new), g_new
        fit.set_flat(x)
        run_.log(it, f, g)
        if it >= window and run_.f_hist[-1 - window] - f < rtol * abs(f):
            stop = "rtol"
            break
        if float(step.abs().max()) <= 1e-12:
            stop = "step_tolerance"
            break
    return x, run_.f_hist, run_.evals, stop, it


@pytest.mark.parametrize("history", [3, 20])
def test_identity_path_unmodified(history: int) -> None:
    for x0 in _starts():
        a, b = _Quad(x0), _Quad(x0)
        rec = OP.run_lbfgs(a, max_iter=300, history=history, deadline_s=None)  # type: ignore[arg-type]
        x, f_hist, evals, stop, it = _reference_lbfgs(b, 300, history, OP.LBFGS_WINDOW,
                                                      OP.LBFGS_RTOL)  # fmt: skip
        assert torch.equal(a.x, x)
        assert (rec["termination"], rec["iterations"], rec["evaluations"]) == (stop, it, evals)
        assert [t["f"] for t in rec["trace"]] == [f_hist[t["it"]] for t in rec["trace"]]
        assert "initial_inverse_metric" not in rec["settings"]


def test_build_metric(lr_condition) -> None:
    rng = np.random.default_rng(3)
    q = np.linalg.qr(rng.standard_normal((P, P)))[0]
    h = np.diag([1e-2, 1.0, 1e4] + [10.0] * (P - 3)) @ q @ np.diag(np.linspace(1, 3, P)) @ q.T
    h = h @ np.diag([1e-2, 1.0, 1e4] + [10.0] * (P - 3))
    h = 0.5 * (h + h.T)
    M, info = lr_condition.build_metric(h)
    # an SPD H whose scaled spectrum clears the floor: M is H^-1
    assert info["n_eig_floored"] == 0 and info["n_eig_negative"] == 0
    np.testing.assert_allclose(M @ h, np.eye(P), atol=1e-8)
    # indefinite, rank-deficient, asymmetric input: M is still symmetric positive definite
    bad = h.copy()
    bad[0, 1] += 1e-3
    bad[3, 3] = -50.0
    bad[:, 5] = bad[5, :] = 0.0
    M2, info2 = lr_condition.build_metric(bad)
    assert np.allclose(M2, M2.T) and np.linalg.eigvalsh(M2).min() > 0.0
    assert info2["n_eig_negative"] >= 1 and info2["n_eig_floored"] >= 1
    assert info2["n_diag_floored"] == info["n_diag_floored"] + 1
    assert info2["input_asymmetry"] > 0.0


@pytest.mark.parametrize("perturb", [0.0, 0.3])
def test_metric_and_identity_same_minimum(lr_condition, perturb: float) -> None:
    """From both starts both metrics stop at the quadratic's one minimum; the
    metric is built from a pilot Hessian off by up to ``perturb`` per entry."""
    rng = np.random.default_rng(11)
    pilot = _Quad(np.zeros(P)).a.numpy()
    pilot = pilot * (1.0 + perturb * rng.uniform(-1.0, 1.0, pilot.shape))
    M, _ = lr_condition.build_metric(pilot)
    ends = []
    for x0 in _starts():
        for metric in (None, torch.as_tensor(M)):
            q = _Quad(x0)
            rec = OP.run_lbfgs(q, max_iter=2000, metric=metric)  # type: ignore[arg-type]
            assert rec["termination"] in ("rtol", "step_tolerance")
            assert rec["final_objective"] == pytest.approx(1000.0, abs=1e-8)
            np.testing.assert_allclose(q.x.numpy(), q.c.numpy(), atol=1e-4)
            assert ("initial_inverse_metric" in rec["settings"]) == (metric is not None)
            ends.append((metric is not None, rec["iterations"], q.x.numpy()))
    for _, _, x in ends[1:]:
        np.testing.assert_allclose(x, ends[0][2], atol=2e-4)
    if perturb == 0.0:  # the pilot at the truth: the metric needs fewer iterations per start
        for (_, it_id, _), (_, it_m, _) in zip(ends[::2], ends[1::2], strict=True):
            assert it_m < it_id


def test_callback_stops_run() -> None:
    q = _Quad(_starts()[0])
    seen: list[int] = []

    def cb(it: int, x: Tensor, f: float, g: Tensor) -> str | None:
        seen.append(it)
        assert torch.equal(x, q.x)
        return "enough" if it == 5 else None

    rec = OP.run_lbfgs(q, max_iter=100, rtol=0.0, callback=cb)  # type: ignore[arg-type]
    assert rec["termination"] == "enough" and rec["iterations"] == 5 and seen == [1, 2, 3, 4, 5]


def test_lr_condition_end_to_end(
    lr_condition, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The four units on a stub ``nov18`` case: fake fit units r0/r1, a pilot
    with an FD Hessian at r0's reconstruction; readouts, spectra, summary."""
    import json

    from experiments.likelihood_revision import calibration as C
    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision.objective import Fit

    from .test_likelihood_revision_optim import _stub_windows

    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 4)
    cc = D.build_case("nov18", "fit", device="cpu")
    fits, pilot, out = tmp_path / "fits", tmp_path / "real", tmp_path / "cond"
    (fits / "raw").mkdir(parents=True)
    for k in (0, 1):
        fit = Fit(cc, "O0p", init=OP.restart_init(cc, "O0p", k))
        rec = OP.run_lbfgs(fit, max_iter=5)
        row = dict(case="nov18", arm="O0p", optimiser="lbfgs", restart=k, payload=fit.payload(),
                   **{key: rec[key] for key in ("final_objective", "final_gmax", "termination",
                                                "iterations", "convergence")})  # fmt: skip
        (fits / "raw" / f"nov18__O0p__lbfgs__r{k}.json").write_text(json.dumps(row, default=float))
    r0 = json.loads((fits / "raw" / "nov18__O0p__lbfgs__r0.json").read_text())
    fit = Fit.from_payload(cc, "O0p", r0["payload"])
    info: dict = {}
    H = C.hessian_fd(fit, n_check=2, info=info)
    (pilot / "raw").mkdir(parents=True)
    (pilot / "arrays").mkdir()
    np.savez_compressed(pilot / "arrays" / "nov18__O0p.npz", H=H)
    (pilot / "raw" / "nov18__O0p.json").write_text(json.dumps(dict(
        uid="nov18__O0p", names=fit.names(), flat=fit.get_flat().tolist(), hessian=info,
        n_dropped=0, source=dict(path=str(fits / "raw" / "nov18__O0p__lbfgs__r0.json")))))  # fmt: skip
    code = lr_condition.main(["--device", "cpu", "--fits", str(fits), "--pilot", str(pilot),
                              "--out", str(out), "--max-iter", "4", "--threads", "1"])  # fmt: skip
    assert code == 0
    rows = {p.stem: json.loads(p.read_text()) for p in (out / "raw").glob("*.json")}
    assert sorted(rows) == [
        f"nov18__O0p__r{k}__{m}" for k in (0, 1) for m in ("identity", "metric")
    ]
    for r in rows.values():
        assert r["start"]["start_from"] == "payload reconstruction"
        assert math.isfinite(r["start"]["objective_minus_stored"])
        assert r["iterations"] <= 4 and r["final_objective"] <= r["start"]["objective"]
        assert ("initial_inverse_metric" in r["settings"]) == (r["metric"] == "metric")
        assert len(r["movement_window"]["floor_ctrl_db"]) == len(r["floor_clean"])
        assert r["movement_window"]["log_width_phase_max"] is not None
    assert rows["nov18__O0p__r0__identity"]["start"]["max_abs_diff_from_pilot_flat"] == 0.0
    s = json.loads((out / "summary.json").read_text())
    assert len(s["d_fn_final_pairs"]) == 6
    assert all(p["heldout_db"] is not None for p in s["d_fn_final_pairs"])
    prep = json.loads((out / "prep.json").read_text())
    assert (
        prep["metric"]["p"] == H.shape[0]
        and prep["pilot"]["source_unit"] == "nov18__O0p__lbfgs__r0"
    )
