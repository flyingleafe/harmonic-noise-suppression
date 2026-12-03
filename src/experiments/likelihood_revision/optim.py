"""The two plain optimisers of the campaign (spec § Optimisers and restarts).

Full batch, float64, on :class:`.objective.Fit`'s flat vector; no stages,
freezes, minibatches or restart passes.

* ``adam``: lr 0.02, cosine to 0.001 over 4000 steps.
* ``lbfgs``: strong Wolfe (torch's ``_strong_wolfe``), history 20, at most 2000
  iterations; stops when the objective fell by less than 1e-10 (relative) over
  the last 20 iterations. A plain two-loop L-BFGS on the flat vector (torch's
  initial step and ``H_0 = s'y / y'y`` scaling), so the trace, the deadline and
  the stop are this module's.

Both record every 10 iterations ``(iteration, objective, max |grad|, wall s)``,
stop before an iteration that would end past ``deadline_s`` and say what ended
the run. Convergence (spec § Readouts): over the last 10 % of iterations no
parameter group moved more than ``flight_v4.MOVE_TOL`` (plus ``log_nu`` and
``log_sigma_c`` at 0.05, a choice) and the objective changed by under 1e-9
relative; the reference state is the 10-iteration snapshot at or before
iteration ``floor(0.9 n)``.

Restarts (:func:`restart_init`): 0 is the incumbent data-driven start; ``r >= 1``
adds N(0, 6 dB) to every line level ``p_a``/``p_m`` and N(0, 1) to the floor
coordinates (``z`` and ``log_s``, prior units), draws ``alpha_a``, ``alpha_m``,
``b0``, ``b1``, ``log sigma_nu``, ``a_sigma`` from their priors and the phase
pedestal per order from its prior (truncated at the CAPPED bounds for every
arm, so all arms share one start), ``log nu ~ U(log 2, log 200)``;
``log sigma_c`` stays at its prior centre (the spec is silent). The
``held_width`` arms draw no widths: their ``W_phi`` stays at
:func:`.objective.held_width_for` (the variances are drawn as for every arm).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.optim.lbfgs import _strong_wolfe

from experiments.noise_model import flight_v4 as FV
from experiments.noise_model import v4_priors as V4

from . import groups as GR
from .objective import ARM_SPEC, Fit, coords_from_natural, held_width_for, natural_start

__all__ = [
    "DEADLINE_S",
    "MOVE_TOL",
    "OPTIMISERS",
    "converged",
    "restart_init",
    "run",
    "run_adam",
    "run_lbfgs",
    "snapshot",
]

OPTIMISERS = ("adam", "lbfgs")
#: Deadline per fit (spec: on an A100-class GPU).
DEADLINE_S = dict(
    d3set=20 * 60.0, d3hover=20 * 60.0, nov18=40 * 60.0, nov22=40 * 60.0, md2=90 * 60.0
)
ADAM_STEPS, ADAM_LR0, ADAM_LR1 = 4000, 0.02, 0.001
LBFGS_MAX_ITER, LBFGS_HISTORY, LBFGS_WINDOW, LBFGS_RTOL = 2000, 20, 20, 1e-10
CONV_RTOL = 1e-9
TRACE_EVERY = 10
#: Extra movement groups (choice): the dispersion / level hyperparameters at 0.05.
_EXTRA_GROUPS = ("log_nu", "log_sigma_c", "sl_log_v", "sl_logit_rho", "sl_log_phi", "sl_common")
MOVE_TOL = dict(FV.MOVE_TOL, **{k: 0.05 for k in _EXTRA_GROUPS})


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def snapshot(fit: Fit) -> dict[str, np.ndarray]:
    """The movement groups of ``fit`` (flight_v4's plus the extra hyperparameters,
    ``log_nu`` / ``log_sigma_c`` in their natural (boxed) values)."""
    out = fit.model.snapshot()
    with torch.no_grad():
        if "log_nu" in fit.extra:
            out["log_nu"] = fit.log_nu().cpu().numpy()
        if "log_sigma_c" in fit.extra:
            out["log_sigma_c"] = fit.log_sigma_c().cpu().numpy()
        for key in _EXTRA_GROUPS[2:]:
            if key in fit.extra:
                out[key] = fit.extra[key].detach().cpu().numpy().copy()
    return out


def _movement(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, float]:
    out = FV.movement(a, b)
    for key in _EXTRA_GROUPS:
        if key in a and key in b:
            out[key] = float(np.max(np.abs(b[key] - a[key])))
    return out


def converged(
    f_hist: list[float],
    snaps: list[tuple[int, dict[str, np.ndarray]]],
    final: dict[str, np.ndarray],
) -> dict[str, Any]:
    """The spec's convergence test over the last 10 % of ``len(f_hist) - 1`` iterations."""
    n = len(f_hist) - 1
    if n < 1 or not snaps:
        return dict(converged=False, reason="no iterations")
    target = int(math.floor(0.9 * n))
    it, ref = max((s for s in snaps if s[0] <= target), key=lambda s: s[0])
    moved = _movement(ref, final)
    move_ok = {k: bool(moved[k] <= tol) for k, tol in MOVE_TOL.items() if k in moved}
    df = abs(f_hist[-1] - f_hist[it]) / max(abs(f_hist[-1]), 1e-300)
    ok = bool(all(move_ok.values()) and df < CONV_RTOL and math.isfinite(f_hist[-1]))
    return dict(
        converged=ok,
        from_iteration=it,
        to_iteration=n,
        objective_rel_change=df,
        movement=moved,
        movement_ok=move_ok,
    )


class _Run:
    """Shared bookkeeping: trace, snapshots, deadline."""

    def __init__(self, fit: Fit, deadline_s: float | None) -> None:
        self.fit, self.deadline = fit, deadline_s
        self.t0 = time.time()
        self.trace: list[dict[str, float]] = []
        self.f_hist: list[float] = []
        self.snaps: list[tuple[int, dict[str, np.ndarray]]] = []
        self.evals = 0
        self.eval_s = 0.0

    def fg(self, x: Tensor) -> tuple[float, Tensor]:
        t = time.time()
        self.fit.set_flat(x)
        f, g = self.fit.value_and_grad()
        _sync(self.fit.device)
        self.evals += 1
        self.eval_s += time.time() - t
        return f, g

    def log(self, it: int, f: float, g: Tensor) -> None:
        self.f_hist.append(float(f))
        if it % TRACE_EVERY == 0:
            self.trace.append(
                dict(it=it, f=float(f), gmax=float(g.abs().max()), t=time.time() - self.t0)
            )
        # every iteration for short runs, every 10th after (the 10 % reference is
        # then at most 10 iterations early: a stricter test)
        if it < 100 or it % TRACE_EVERY == 0:
            self.snaps.append((it, snapshot(self.fit)))

    def out_of_time(self, per_iter: float) -> bool:
        return self.deadline is not None and time.time() - self.t0 + per_iter > self.deadline

    def finish(self, x: Tensor, f: float, g: Tensor, it: int, stop: str, **kw: Any) -> dict:
        self.fit.set_flat(x)
        if it % TRACE_EVERY != 0:
            self.trace.append(
                dict(it=it, f=float(f), gmax=float(g.abs().max()), t=time.time() - self.t0)
            )
        conv = converged(self.f_hist, self.snaps, snapshot(self.fit))
        return dict(
            termination=stop,
            iterations=it,
            evaluations=self.evals,
            final_objective=float(f),
            final_gmax=float(g.abs().max()),
            wall_s=time.time() - self.t0,
            s_per_eval=self.eval_s / max(1, self.evals),
            trace=self.trace,
            convergence=conv,
            converged=bool(conv["converged"]),
            **kw,
        )


def run_adam(
    fit: Fit,
    *,
    steps: int = ADAM_STEPS,
    lr0: float = ADAM_LR0,
    lr1: float = ADAM_LR1,
    deadline_s: float | None = None,
) -> dict[str, Any]:
    """Full-batch Adam, cosine learning rate ``lr0 -> lr1`` over ``steps``."""
    run_ = _Run(fit, deadline_s)
    x = fit.get_flat().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr0)
    f, g = run_.fg(x.detach())
    run_.log(0, f, g)
    stop, it = "steps", 0
    for it in range(1, int(steps) + 1):
        if not math.isfinite(f):
            stop = "nonfinite"
            break
        if run_.out_of_time(run_.eval_s / max(1, run_.evals)):
            stop, it = "deadline", it - 1
            break
        for grp in opt.param_groups:
            grp["lr"] = lr1 + 0.5 * (lr0 - lr1) * (1.0 + math.cos(math.pi * (it - 1) / steps))
        x.grad = g.clone()
        opt.step()
        f, g = run_.fg(x.detach())
        run_.log(it, f, g)
    return run_.finish(x.detach(), f, g, it, stop, optimiser="adam", settings=dict(
        steps=steps, lr0=lr0, lr1=lr1, schedule="cosine"))  # fmt: skip


def run_lbfgs(
    fit: Fit,
    *,
    max_iter: int = LBFGS_MAX_ITER,
    history: int = LBFGS_HISTORY,
    window: int = LBFGS_WINDOW,
    rtol: float = LBFGS_RTOL,
    deadline_s: float | None = None,
    metric: Tensor | None = None,
    callback: Callable[[int, Tensor, float, Tensor], str | None] | None = None,
) -> dict[str, Any]:
    """Strong-Wolfe L-BFGS; stops on ``f_{k-window} - f_k < rtol |f_k|``.

    ``metric`` (optional, ``(p, p)`` SPD): a fixed initial inverse metric ``M``.
    The two-loop's ``H_0`` becomes ``(s'y / y'My) M``, a step without history
    takes ``d = -M g`` with initial length ``min(1, 1 / sqrt(g'Mg))`` (the
    whitened analogue of torch's ``min(1, 1 / |g|_1)``): plain L-BFGS in the
    coordinates ``z = L^-1 x``, ``M = L L'``. ``None`` is the plain optimiser.
    ``callback(it, x, f, g)`` (optional) runs after every accepted iterate; a
    non-empty return stops the run with that termination string."""
    run_ = _Run(fit, deadline_s)
    x = fit.get_flat()
    f, g = run_.fg(x)
    run_.log(0, f, g)
    if metric is not None:
        metric = torch.as_tensor(metric, dtype=x.dtype, device=x.device)
    s_hist: list[Tensor] = []
    y_hist: list[Tensor] = []
    stop, it = "max_iter", 0
    per_iter = 0.0

    def obj(x0: Tensor, t: float, d: Tensor) -> tuple[float, Tensor]:
        return run_.fg(x0 + t * d)

    def first_step(g: Tensor) -> tuple[Tensor, float]:
        if metric is None:
            return -g, min(1.0, 1.0 / float(g.abs().sum()))
        d = -(metric @ g)
        return d, min(1.0, 1.0 / math.sqrt(max(-float(g @ d), 1e-300)))

    for it in range(1, int(max_iter) + 1):
        if not math.isfinite(f):
            stop, it = "nonfinite", it - 1
            break
        if run_.out_of_time(per_iter):
            stop, it = "deadline", it - 1
            break
        t_it = time.time()
        q = -g
        if s_hist:
            rho = [1.0 / float(y @ s) for s, y in zip(s_hist, y_hist, strict=True)]
            al = []
            for s, y, r in zip(reversed(s_hist), reversed(y_hist), reversed(rho), strict=True):
                a = r * float(s @ q)
                al.append(a)
                q = q - a * y
            if metric is None:
                q = q * (float(s_hist[-1] @ y_hist[-1]) / float(y_hist[-1] @ y_hist[-1]))
            else:
                my = metric @ y_hist[-1]
                q = (metric @ q) * (float(s_hist[-1] @ y_hist[-1]) / float(y_hist[-1] @ my))
            for s, y, r, a in zip(s_hist, y_hist, rho, reversed(al), strict=True):
                b = r * float(y @ q)
                q = q + (a - b) * s
            d, t0 = q, 1.0
        else:
            d, t0 = first_step(g)
        gtd = float(g @ d)
        if gtd > -1e-300:
            s_hist.clear()
            y_hist.clear()
            d, t0 = first_step(g)
            gtd = float(g @ d)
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
        per_iter = time.time() - t_it
        if it >= window and run_.f_hist[-1 - window] - f < rtol * abs(f):
            stop = "rtol"
            break
        if float(step.abs().max()) <= 1e-12:
            stop = "step_tolerance"
            break
        if callback is not None and (why := callback(it, x, f, g)):
            stop = why
            break
    settings: dict[str, Any] = dict(
        max_iter=max_iter, history=history, window=window, rtol=rtol,
        line_search="strong_wolfe (torch)")  # fmt: skip
    if metric is not None:
        settings["initial_inverse_metric"] = "fixed M, H0 = (s'y / y'My) M"
    return run_.finish(x, f, g, it, stop, optimiser="lbfgs", settings=settings)


def run(fit: Fit, optimiser: str, *, deadline_s: float | None = None) -> dict[str, Any]:
    if optimiser == "adam":
        return run_adam(fit, deadline_s=deadline_s)
    if optimiser == "lbfgs":
        return run_lbfgs(fit, deadline_s=deadline_s)
    raise ValueError(f"optimiser must be one of {OPTIMISERS}")


def _truncated(draw: Any, cap: float, size: int) -> np.ndarray:
    out = np.empty(size)
    for i in range(size):
        v = draw()
        while v >= cap:
            v = draw()
        out[i] = v
    return out


def restart_init(case: Any, arm: str, restart: int) -> dict[str, Any] | None:
    """The start of ``restart`` in the arm's coordinates (``None``: restart 0)."""
    if int(restart) == 0:
        return None
    nat = natural_start(case)
    rng, r_ped, r_nu, r_sl = (
        np.random.default_rng(s) for s in np.random.SeedSequence([int(restart), 20261202]).spawn(4)
    )
    nat["p_a"] = nat["p_a"] + rng.normal(0.0, 6.0, np.shape(nat["p_a"]))
    nat["p_m"] = nat["p_m"] + rng.normal(0.0, 6.0, np.shape(nat["p_m"]))
    nat["z"] = nat["z"] + rng.normal(0.0, 1.0, np.shape(nat["z"]))
    nat["log_s"] = np.asarray(float(nat["log_s"]) + FV.STATIC_SHARE_LN[1] * rng.normal())
    nat["alpha_a"] = np.asarray(rng.normal(*V4.ALPHA_AERO))
    nat["alpha_m"] = np.asarray(rng.normal(*V4.ALPHA_MOTOR))
    b0, b1 = rng.normal(*V4.B0), rng.normal(*V4.B1)
    nat["u_blo"], nat["u_bhi"] = (np.asarray(u) for u in V4.floor_coords(b0, b1))
    nat["log_sigma_nu"] = np.asarray(rng.normal(*V4.FLIGHT_SIGMA_NU_LN))
    nat["a_sigma"] = np.asarray(rng.normal(*V4.FLIGHT_A_SIGMA))
    k = int(case.data.k_max)
    nat["s2P"] = _truncated(
        lambda: math.exp(r_ped.normal(*V4.PHASE_SIGMA2_LN)), V4.PHASE_SIGMA2_MAX, k
    )
    nat["W"] = (
        held_width_for(case, arm)
        if ARM_SPEC[arm]["held_width"]
        else _truncated(lambda: abs(r_ped.normal(0.0, V4.C_W)), V4.W_MAX_HZ, k)
    )
    out = coords_from_natural(nat, arm)
    out["log_nu"] = r_nu.uniform(math.log(2.0), math.log(200.0), len(GR.CLASS_NAMES))
    if ARM_SPEC[arm]["sl"]:
        from . import level as LV

        out.update(LV.hyper_init(len(GR.CLASS_NAMES), r_sl, common=bool(ARM_SPEC[arm]["common"]),
                                 from_prior=True))  # fmt: skip
    return out
