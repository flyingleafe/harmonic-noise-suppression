"""The plain optimisers of :mod:`experiments.likelihood_revision.optim` on a
quadratic, and the seeded restart rule."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import optim as OP
from experiments.likelihood_revision.objective import Fit


class _Model:
    def __init__(self, owner: _Quad) -> None:
        self.owner = owner

    def snapshot(self) -> dict[str, np.ndarray]:
        x = self.owner.x.numpy()
        return dict(
            levels_db=x[:2],
            exponents=x[2:3],
            floor_ctrl_db=x[3:4],
            log_sigma_nu=x[4:5],
            log_s=x[5:6],
        )


class _Quad:
    """``f = 1000 + (x - c)' A (x - c) / 2``, the :class:`Fit` surface the optimisers use."""

    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        q = np.linalg.qr(rng.standard_normal((6, 6)))[0]
        self.a = torch.as_tensor(q @ np.diag([1.0, 2.0, 5.0, 10.0, 0.5, 3.0]) @ q.T)
        self.c = torch.as_tensor(rng.standard_normal(6))
        self.x = torch.zeros(6, dtype=torch.float64)
        self.device = torch.device("cpu")
        self.model = _Model(self)
        self.extra: dict[str, torch.Tensor] = {}

    def get_flat(self) -> torch.Tensor:
        return self.x.clone()

    def set_flat(self, x: torch.Tensor) -> None:
        self.x = x.detach().clone()

    def value_and_grad(self) -> tuple[float, torch.Tensor]:
        r = self.x - self.c
        return 1000.0 + 0.5 * float(r @ self.a @ r), self.a @ r


def test_lbfgs_quadratic() -> None:
    q = _Quad()
    rec = OP.run_lbfgs(q, deadline_s=60)  # type: ignore[arg-type]
    assert rec["termination"] in ("rtol", "step_tolerance")
    assert torch.allclose(q.x, q.c, atol=1e-6)
    assert rec["converged"] and rec["final_objective"] == pytest.approx(1000.0, abs=1e-9)
    its = [t["it"] for t in rec["trace"]]
    assert its[0] == 0 and all(i % 10 == 0 for i in its[:-1]) and its[-1] == rec["iterations"]
    assert {"f", "gmax", "t"} <= set(rec["trace"][0])


def test_adam_quadratic_and_deadline() -> None:
    q = _Quad()
    rec = OP.run_adam(q, steps=1500, deadline_s=60)  # type: ignore[arg-type]
    assert rec["termination"] == "steps" and rec["iterations"] == 1500
    assert float((q.x - q.c).abs().max()) < 0.02
    assert len(rec["trace"]) == 151
    q2 = _Quad()
    rec2 = OP.run_adam(q2, steps=100, deadline_s=0.0)  # type: ignore[arg-type]
    assert rec2["termination"] == "deadline" and rec2["iterations"] == 0
    assert not rec2["converged"]


def test_convergence_flag() -> None:
    snap = dict(levels_db=np.zeros(3), exponents=np.zeros(5), floor_ctrl_db=np.zeros(2),
                log_sigma_nu=np.zeros(1), log_s=np.zeros(1))  # fmt: skip
    moved = dict(snap, exponents=np.full(5, 0.5))
    f = [10.0] * 101
    assert OP.converged(f, [(0, snap), (90, snap)], snap)["converged"]
    assert not OP.converged(f, [(0, snap), (90, moved)], snap)["converged"]
    f2 = f[:-1] + [9.0]
    assert not OP.converged(f2, [(90, snap)], snap)["converged"]


def _stub_windows(case: str, split: str) -> list[D.Window]:
    rng = np.random.default_rng(0)
    n = D.SR
    out = []
    for i, s in enumerate((10.0, 20.0)):
        rps = np.stack([np.full(n, f) for f in (70.0, 71.0, 72.5, 69.0)])
        lines = sum(
            0.1 / k * np.sin(2 * np.pi * k * np.cumsum(rps[r]) / D.SR + r)
            for r in range(4)
            for k in range(1, 5)
        )
        audio = np.stack([lines + 0.01 * rng.standard_normal(n) for _ in range(2)])
        out.append(D.Window(case, split, "FLY018", s, 1.0, D.SR, audio, rps, f"w{i}@{s}"))
    return out


def test_restart_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 4)
    case = D.build_case("nov18", "fit", device="cpu")
    assert OP.restart_init(case, "CW", 0) is None
    a, b = OP.restart_init(case, "CW", 1), OP.restart_init(case, "CW", 1)
    c = OP.restart_init(case, "CW", 2)
    assert a is not None and b is not None and c is not None
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.allclose(a["p_a"], c["p_a"])
    lo, hi = math.log(2.0), math.log(200.0)
    assert np.all((a["log_nu"] >= lo) & (a["log_nu"] <= hi))
    u = OP.restart_init(case, "CWu", 1)
    assert u is not None and np.array_equal(u["p_a"], a["p_a"])
    for arm, init in (("CW", a), ("CWu", u)):
        fit = Fit(case, arm, init=init)
        assert math.isfinite(fit.value())
