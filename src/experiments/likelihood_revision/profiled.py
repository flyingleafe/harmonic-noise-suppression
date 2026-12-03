"""``QSLpw`` in a reduced, natural representation for a stock bounded solver
(``scipy.optimize.minimize(method="L-BFGS-B")``): numerical control of the SAME
objective, priors, pilot dispersion, held widths and mean-power convention as
:class:`.objective.Fit` ``"QSLpw"``. Two exact changes of representation:

1. **Profiled hierarchy.** The line-level hierarchy enters only the prior,
   ``sum_k (pbar_k - mu_k)^2 / 2a^2 + sum_r c_r^2 / 2b^2 + sum_rk (p_rk - pbar_k
   - c_r)^2 / 2l^2`` per family (``a = C4_SD_DB``, ``b = PROFILE_ROTOR_SD_DB``,
   ``l = PROFILE_LINE_SD_DB``, ``mu`` the pilot centres, ``sum_r c_r = 0``). With
   ``sum_r c_r = 0`` the cross term ``sum_k pbar_k sum_r c_r`` vanishes, so the
   joint conditional mode given ``p`` (``R`` rotors, ``K`` orders) is

       pbar_k = (mu_k / a^2 + sum_r p_rk / l^2) / (1 / a^2 + R / l^2),
       c_r    = (mean_k p_rk - mean_rk p) / (1 + l^2 / (K b^2))

   (Lagrange multiplier of the zero sum; an empty family, ``K = 0``, keeps the
   prior optimum ``c = 0``). Both are recomputed from ``p`` before every
   evaluation and written into the model, so the payload carries the physical
   ``pbar``/``c`` at the profile -- they are NOT held at prior values. By the
   envelope theorem the reduced gradient is the partial gradient at the mode.

2. **Native phase variance.** ``ell = ln sigma2_phi`` per order replaces the
   capped coordinate ``u_s2P`` (``sigma2 = cap exp(-softplus(ln cap - u))``,
   which reaches the cap only at ``u = +inf``): ``sigma2 = cap exp(ell - ln cap)``,
   exactly ``cap`` at the bound ``ell = ln cap`` with the finite derivative
   ``sigma2``. The prior is the original function of ``sigma2``
   (:func:`.bench_v4.phase_pedestal_neg_log_prior`, ``ln sigma2 ~ N(0, 1.5^2)``):
   no Jacobian, no new term. The bound ``ell <= ln 3`` is the original support;
   the lower bound ``-flight_v4.LOG_BOX`` is the original ``u_s2P`` box
   (``ell ~ u`` far below the cap) and is reported when active.

Free (reduced) coordinates, natural units: :data:`REDUCED`. ``log_sigma_nu``
keeps its original box ``[-LOG_BOX, LOG_BOX]``. The model's ``u_s2P`` is set to
NaN so any accidental use of the old coordinate poisons the objective.

The same representation serves ``O1pw`` (``Profiled(..., arm="O1pw")``,
amendment 22): ``QSLpw``'s physical parameters, priors, starts and held widths
under ``O1``'s counted Whittle score (every QSL level weight ``eta = 1``), with
no pilot and no ``qsl`` record.
``QSLrelpw`` (amendment 26) instead keeps QSL's score, with the class weights
frozen at a normalized training-start measurement (no fitted pilot). It uses
the same reduction, priors and bounds as ``QSLpw``.
``QSLrelpwParity`` uses the same representation and frozen weights as
``QSLrelpw``, with only the held width template changed.

:func:`diag_metric` is an optimisation-only diagonal scaling (not a Hessian
estimate for uncertainty): Rademacher probes of central differences of the
analytic gradient give each Hessian row's norm; coordinates are scaled by its
inverse square root, clipped to :data:`ROW_NORM_CLIP`
(:class:`DiagonalCoordinates`). :func:`run_lbfgsb` runs the solver in any
affine coordinates of that interface; the coupled alternative of amendment 19
is :class:`.coupled_metric.MatchedCoordinates`.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy
import scipy.optimize
import torch
from torch import Tensor

from experiments.noise_model import flight_v4 as FV
from experiments.noise_model import v4_priors as V4

from . import objective as OB
from . import optim as OP

if TYPE_CHECKING:
    from .data import CruiseCase

__all__ = [
    "ARM",
    "LBFGSB",
    "OPTIMISER",
    "REDUCED",
    "PROFILED_ARMS",
    "DiagonalCoordinates",
    "NaturalPhaseModel",
    "Profiled",
    "diag_metric",
    "profile_modes",
    "projected_grad",
    "run_lbfgsb",
]

ARM = "QSLpw"
#: Targets with the same physical constraints and profiled coordinates.
PROFILED_ARMS = (
    ARM, "O1pw", *(a for a in OB.ARMS if OB.ARM_SPEC[a]["start_relative"])
)  # fmt: skip
OPTIMISER = "lbfgsb"
LN_S2P_CAP = math.log(V4.PHASE_SIGMA2_MAX)
#: ``(reduced name, model key, unit)``; ``ln_sigma2_phase`` is no model key (``ell``).
REDUCED = (
    ("p_a_db", "p_a", "dB"),
    ("p_m_db", "p_m", "dB"),
    ("z", "z", "floor shape, prior sd"),
    ("log_sigma_nu", "log_sigma_nu", "ln rad/s"),
    ("ln_sigma2_phase", None, "ln rad^2"),
)
PROFILED_KEYS = ("pbar_a", "c_a", "pbar_m", "c_m")
BOUNDS = dict(log_sigma_nu=(-FV.LOG_BOX, FV.LOG_BOX), ln_sigma2_phase=(-FV.LOG_BOX, LN_S2P_CAP))
METRIC_PROBES, METRIC_EPS, METRIC_SEED = 12, 1e-3, 20261203
#: Absolute numeric clip of the estimated Hessian row norms (natural units).
ROW_NORM_CLIP = (1e-4, 1e6)
LBFGSB = dict(maxcor=20, maxiter=2000, maxfun=50_000, ftol=1e-14, gtol=1e-7, maxls=20)
HIERARCHY_SOURCE = (
    "profiled: pbar, c at their joint conditional mode given p under the original "
    "hierarchical prior, recomputed every evaluation (not held at prior values)"
)


def profile_modes(
    p: Tensor, mu: Tensor, *, sd_centre: float, sd_rotor: float, sd_line: float
) -> tuple[Tensor, Tensor]:
    """``(pbar (K,), c (R,))`` the joint mode of the hierarchy given ``p`` ``(R, K)``,
    ``sum c = 0``; ``K = 0``: ``(empty, zeros)``, the prior optimum."""
    r, k = p.shape
    if k == 0:
        return p.new_zeros(0), p.new_zeros(r)
    a2, b2, l2 = sd_centre**2, sd_rotor**2, sd_line**2
    pbar = (mu / a2 + p.sum(dim=0) / l2) / (1.0 / a2 + r / l2)
    m = p.mean(dim=1)
    return pbar, (m - m.mean()) / (1.0 + l2 / (k * b2))


class NaturalPhaseModel(OB.HeldWidthPinnedV4Model):
    """:class:`.objective.HeldWidthPinnedV4Model` with ``sigma2_phi = cap
    exp(ell - ln cap)`` from the native tensor ``ell`` (``u_s2P`` unused)."""

    def __init__(self, *args: Any, ell: Tensor, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.ell = ell
        with torch.no_grad():
            self.params["u_s2P"].fill_(math.nan)

    def s2P(self) -> Tensor:
        return V4.PHASE_SIGMA2_MAX * torch.exp(self.ell - LN_S2P_CAP)


def _sha(arrays: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(np.ascontiguousarray(np.asarray(arrays[k], dtype=np.float64)).tobytes())
    return h.hexdigest()


class Profiled:
    """A held-width target on ``case`` in reduced coordinates (default ``QSLpw``).
    ``qsl`` is the target's frozen dispersion record, or ``None`` for ``O1pw``.

    ``init``: the ORIGINAL arm's start coordinates (:func:`.optim.restart_init`;
    ``None`` is restart 0). The original :class:`.objective.Fit` is built at that
    start and, with ``check_start``, evaluated there BEFORE the elimination
    (``start_original``); its ``sigma2_phi`` gives ``ell``, its ``p``/``z``/
    ``log_sigma_nu`` the reduced start; then the model is swapped for
    :class:`NaturalPhaseModel` at the same values."""

    def __init__(
        self,
        case: CruiseCase,
        qsl: dict[str, Any] | None,
        *,
        init: dict[str, Any] | None = None,
        check_start: bool = True,
        arm: str = ARM,
    ) -> None:
        if arm not in PROFILED_ARMS:
            raise ValueError(f"arm must be one of {PROFILED_ARMS}, got {arm!r}")
        self.case, self.arm = case, arm
        self.fit = OB.Fit(case, arm, init=init, qsl=qsl)
        orig = self.fit.model
        raw = {k: t.detach().cpu().numpy().copy() for k, t in orig.params.items()}
        self.raw_start_sha256 = _sha(raw)
        #: The start's own hierarchy (before the elimination), original coordinates.
        self.raw_hierarchy = {k: raw[k] for k in PROFILED_KEYS}
        self.start_original = self.fit.value() if check_start else None
        ell = torch.log(orig.s2P().detach()).clone().requires_grad_(True)
        model = NaturalPhaseModel(case.data, case.measured, kappa=0.0, init=raw,
                                  free_phase_pedestal=True, ell=ell,
                                  held_width_hz=orig.width_phase())  # fmt: skip
        for k, t in model.params.items():
            t.requires_grad_(k in ("p_a", "p_m", "z", "log_sigma_nu"))
        self.model = model
        self.fit.model = model
        self.leaves = [model.params[key] if key else model.ell for _, key, _ in REDUCED]
        self.profile_()

    # ── coordinates ──
    def names(self) -> list[tuple[str, int]]:
        return [
            (name, int(t.numel())) for (name, _, _), t in zip(REDUCED, self.leaves, strict=True)
        ]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = [], []
        for name, n in self.names():
            b = BOUNDS.get(name, (-math.inf, math.inf))
            lo.append(np.full(n, b[0]))
            hi.append(np.full(n, b[1]))
        return np.concatenate(lo), np.concatenate(hi)

    def get_x(self) -> np.ndarray:
        return torch.cat([t.detach().reshape(-1) for t in self.leaves]).cpu().numpy()

    def set_x(self, x: np.ndarray, *, hierarchy: dict[str, Any] | None = None) -> None:
        """Set the reduced coordinates; profile the hierarchy (or set ``hierarchy``'s
        ``pbar_a``/``c_a``/``pbar_m``/``c_m``, ``c`` free parts, exactly)."""
        xt = torch.as_tensor(np.asarray(x, dtype=np.float64), device=self.fit.device)
        i = 0
        with torch.no_grad():
            for t in self.leaves:
                n = t.numel()
                t.copy_(xt[i : i + n].reshape(t.shape))
                i += n
        if i != xt.numel():
            raise ValueError(f"reduced vector of {xt.numel()} for {i} coordinates")
        if hierarchy is None:
            self.profile_()
            return
        with torch.no_grad():
            for k in PROFILED_KEYS:
                self.model.params[k].copy_(torch.as_tensor(np.asarray(hierarchy[k]),
                                                           device=self.fit.device))  # fmt: skip

    def profile_(self) -> None:
        """Write the conditional mode of ``pbar``/``c`` given the current ``p``."""
        m, p = self.model, self.model.params
        kw = dict(sd_centre=V4.C4_SD_DB, sd_rotor=V4.PROFILE_ROTOR_SD_DB,
                  sd_line=V4.PROFILE_LINE_SD_DB)  # fmt: skip
        with torch.no_grad():
            for fam, mu in (("a", m.centre_a), ("m", m.centre_m)):
                pbar, c = profile_modes(p[f"p_{fam}"], mu, **kw)
                p[f"pbar_{fam}"].copy_(pbar)
                p[f"c_{fam}"].copy_(c[:-1])

    def hierarchy(self) -> dict[str, np.ndarray]:
        return {k: self.model.params[k].detach().cpu().numpy().copy() for k in PROFILED_KEYS}

    def natural(self) -> dict[str, Any]:
        """Every free natural value by reduced name, ``sigma2_phase`` and the hierarchy."""
        out: dict[str, Any] = {
            name: t.detach().cpu().numpy().copy()
            for (name, _, _), t in zip(REDUCED, self.leaves, strict=True)
        }
        with torch.no_grad():
            out["sigma2_phase"] = self.model.s2P().cpu().numpy()
            v = self.model.values()
            out.update(pbar_a=v["pbar_a"].cpu().numpy(), c_a_full=v["c_a_full"].cpu().numpy(),
                       pbar_m=v["pbar_m"].cpu().numpy(), c_m_full=v["c_m_full"].cpu().numpy())  # fmt: skip
        return out

    # ── evaluation ──
    def value(self, x: np.ndarray | None = None) -> float:
        if x is not None:
            self.set_x(x)
        return self.fit.value()

    def value_and_grad(self, x: np.ndarray | None = None) -> tuple[float, np.ndarray]:
        """Objective and its gradient in the reduced coordinates (envelope theorem:
        the partial gradient at the profiled hierarchy)."""
        if x is not None:
            self.set_x(x)
        for t in self.leaves:
            t.grad = None
        with torch.enable_grad():
            nlp = self.fit.neg_log_prior()
            nlp.backward()
            tot = float(nlp.detach())
            for sl in self.fit._chunks():
                d = self.fit.data_term(sl)
                d.backward()
                tot += float(d.detach())
        g = torch.cat(
            [
                (t.grad if t.grad is not None else torch.zeros_like(t)).reshape(-1)
                for t in self.leaves
            ]
        )
        return tot, g.cpu().numpy()

    def elimination_residual(self) -> dict[str, float]:
        """Max ``|d J / d(pbar, c_free)|`` per eliminated block at the current state
        (the data term does not depend on them: the prior's gradient) and the
        zero-sum residual of each family's full ``c``."""
        ps = [self.model.params[k] for k in PROFILED_KEYS]
        for t in ps:
            t.requires_grad_(True)
        try:
            with torch.enable_grad():
                gs = torch.autograd.grad(self.fit.neg_log_prior(), ps, allow_unused=True)
        finally:
            for t in ps:
                t.requires_grad_(False)
        out = {
            f"grad_{k}": float(g.abs().max()) if g is not None and g.numel() else 0.0
            for k, g in zip(PROFILED_KEYS, gs, strict=True)
        }
        with torch.no_grad():
            v = self.model.values()
            out.update(sum_c_a=float(v["c_a_full"].sum()), sum_c_m=float(v["c_m_full"].sum()))
        return out


def projected_grad(x: np.ndarray, g: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """``P(x - g) - x`` (L-BFGS-B's projected gradient, sign-flipped): zero where a
    bound blocks the descent direction."""
    return np.clip(x - g, lo, hi) - x


def _interior(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, eps: float) -> np.ndarray:
    return np.minimum(np.maximum(x, lo + eps), hi - eps)


def diag_metric(prof: Profiled, x_ref: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """``(scale, record)``: ``scale_i = clip(r_i, *ROW_NORM_CLIP)^-1/2``, ``r_i =
    sqrt(mean_j ((H d_j)_i^2))`` over :data:`METRIC_PROBES` Rademacher ``d_j``,
    ``H d = [g(x + eps d) - g(x - eps d)] / 2 eps`` (``eps`` :data:`METRIC_EPS`).
    The reference is moved ``eps`` inside a bound only for these evaluations."""
    t0 = time.time()
    lo, hi = prof.bounds()
    x_fd = _interior(x_ref, lo, hi, METRIC_EPS)
    moved = np.flatnonzero(x_fd != x_ref)
    rng = np.random.default_rng(METRIC_SEED)
    acc = np.zeros_like(x_ref)
    for _ in range(METRIC_PROBES):
        d = rng.choice(np.array([-1.0, 1.0]), size=x_ref.size)
        gp = prof.value_and_grad(x_fd + METRIC_EPS * d)[1]
        gm = prof.value_and_grad(x_fd - METRIC_EPS * d)[1]
        acc += ((gp - gm) / (2.0 * METRIC_EPS)) ** 2
    row = np.sqrt(acc / METRIC_PROBES)
    clipped = np.clip(row, *ROW_NORM_CLIP)
    scale = 1.0 / np.sqrt(clipped)
    prof.set_x(x_ref)
    names = prof.names()
    per_name, i = {}, 0
    for name, n in names:
        if n:
            per_name[name] = dict(row_norm_min=float(row[i : i + n].min()),
                                  row_norm_max=float(row[i : i + n].max()),
                                  scale_min=float(scale[i : i + n].min()),
                                  scale_max=float(scale[i : i + n].max()))  # fmt: skip
        i += n
    rec = dict(
        rule="scale_i = clip(sqrt(mean_j ((H d_j)_i^2)), floor, ceil)^-1/2; H d_j by central "
        "differences of the analytic reduced gradient; optimisation-only, not an uncertainty "
        "Hessian",
        probes=METRIC_PROBES, eps=METRIC_EPS, seed=METRIC_SEED, distribution="Rademacher",
        row_norm_clip=list(ROW_NORM_CLIP), evaluations=2 * METRIC_PROBES,
        seconds=time.time() - t0, x_ref_sha256=_sha(dict(x=x_ref)),
        interiorised=[int(j) for j in moved], n_clipped_low=int((row < ROW_NORM_CLIP[0]).sum()),
        n_clipped_high=int((row > ROW_NORM_CLIP[1]).sum()), names=names, per_name=per_name,
        row_norm=row.tolist(), scale=scale.tolist(),
    )  # fmt: skip
    rec["fingerprint"] = _sha(dict(x=x_ref, scale=scale, row=row))
    return scale, rec


class DiagonalCoordinates:
    """``x = scale * y`` (the :func:`diag_metric` scale). The interface of
    :func:`run_lbfgsb`'s coordinates: ``to_x``, ``to_y``, ``grad_y`` (``A^T g``,
    ``A = dx/dy``), ``bounds_y``, ``kind``, ``gtol_coordinates``."""

    kind = "diagonal"
    gtol_coordinates = "scaled y = x / scale (projected gradient)"

    def __init__(self, scale: np.ndarray) -> None:
        self.scale = np.asarray(scale, dtype=np.float64)

    def to_x(self, y: np.ndarray) -> np.ndarray:
        return y * self.scale

    def to_y(self, x: np.ndarray) -> np.ndarray:
        return x / self.scale

    def grad_y(self, g: np.ndarray) -> np.ndarray:
        return g * self.scale

    def bounds_y(self, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return lo / self.scale, hi / self.scale


def run_lbfgsb(
    prof: Profiled,
    coords: Any,
    *,
    deadline_s: float | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Stock L-BFGS-B on ``y = coords.to_y(x)`` (:class:`DiagonalCoordinates` or
    :class:`.coupled_metric.MatchedCoordinates`) from ``prof``'s current state:
    the same objective and analytic gradient, chained by ``coords.grad_y``.
    Records every accepted iterate (the callback), the original last-10 %
    convergence test (:func:`.optim.converged`) on them, and the projected
    gradients in the solver's (``pg_scaled``) and natural (``pg_natural``)
    coordinates."""
    opts = dict(LBFGSB, **options)
    lo, hi = prof.bounds()
    x0 = prof.get_x()
    y_lo, y_hi = coords.bounds_y(lo, hi)
    t0 = time.time()
    st: dict[str, Any] = dict(evals=0, eval_s=0.0, y=None, f=None, g=None, mismatch=0,
                              deadline=False)  # fmt: skip

    def fun(y: np.ndarray) -> tuple[float, np.ndarray]:
        t = time.time()
        f, g = prof.value_and_grad(coords.to_x(y))
        if prof.fit.device.type == "cuda":
            torch.cuda.synchronize(prof.fit.device)
        st.update(evals=st["evals"] + 1, eval_s=st["eval_s"] + time.time() - t,
                  y=y.copy(), f=f, g=g)  # fmt: skip
        return f, coords.grad_y(g)

    y0 = coords.to_y(x0)
    f0, gy0 = fun(y0)
    start_snap = OP.snapshot(prof.fit)
    f_hist = [f0]
    snaps = [(0, start_snap)]
    # ``fun`` already returns the solver-coordinate gradient (no second chaining)
    pg0 = float(np.abs(projected_grad(y0, gy0, y_lo, y_hi)).max())
    pgn0 = float(np.abs(projected_grad(coords.to_x(y0), st["g"], lo, hi)).max())
    trace: list[dict[str, float | None]] = [dict(it=0, f=f0, pg_scaled=pg0, pg_natural=pgn0, t=0.0)]
    last = dict(t=time.time())

    def callback(intermediate_result: scipy.optimize.OptimizeResult) -> None:
        it = len(f_hist)
        y = np.asarray(intermediate_result.x)
        f = float(intermediate_result.fun)
        same = st["y"] is not None and np.array_equal(y, st["y"])
        if not same:
            st["mismatch"] += 1
            prof.set_x(coords.to_x(y))
        f_hist.append(f)
        if it < 100 or it % OP.TRACE_EVERY == 0:
            snaps.append((it, OP.snapshot(prof.fit)))
        if it % OP.TRACE_EVERY == 0:
            pg = projected_grad(y, coords.grad_y(st["g"]), y_lo, y_hi) if same else None
            pgn = projected_grad(coords.to_x(y), st["g"], lo, hi) if same else None
            trace.append(dict(it=it, f=f, pg_scaled=None if pg is None else float(np.abs(pg).max()),
                              pg_natural=None if pgn is None else float(np.abs(pgn).max()),
                              t=time.time() - t0))  # fmt: skip
        per_it = time.time() - last["t"]
        last["t"] = time.time()
        if deadline_s is not None and time.time() - t0 + per_it > deadline_s:
            st["deadline"] = True
            raise StopIteration

    res = scipy.optimize.minimize(fun, y0, jac=True, method="L-BFGS-B",
                                  bounds=list(zip(y_lo, y_hi, strict=True)), callback=callback,
                                  options=opts)  # fmt: skip
    y = np.asarray(res.x)
    x = coords.to_x(y)
    if st["y"] is None or not np.array_equal(y, st["y"]):
        f, g = prof.value_and_grad(x)
        st["evals"] += 1
    else:
        f, g = float(st["f"]), np.asarray(st["g"])
        prof.set_x(x)
    final_snap = OP.snapshot(prof.fit)
    pg_nat = projected_grad(x, g, lo, hi)
    pg_sc = projected_grad(y, coords.grad_y(g), y_lo, y_hi)
    at_lo, at_hi = x <= lo, x >= hi
    names = prof.names()
    bound_hits, i = {}, 0
    for name, n in names:
        if np.isfinite(lo[i : i + n]).any() or np.isfinite(hi[i : i + n]).any():
            bound_hits[name] = dict(
                lower=int(at_lo[i : i + n].sum()), upper=int(at_hi[i : i + n].sum())
            )
        i += n
    n_it = len(f_hist) - 1
    dx = np.abs(x - x0)
    move_red, i = {}, 0
    for name, n in names:
        if n:
            move_red[name] = float(dx[i : i + n].max())
        i += n
    conv = OP.converged(f_hist, snaps, final_snap)
    msg = str(res.message)
    labels = (("ITERATIONS REACHED LIMIT", "max_iter"), ("FACTR", "ftol"),
              ("PROJECTED GRADIENT", "gtol"), ("EVALUATIONS EXCEEDS", "max_fun"),
              ("ABNORMAL", "abnormal_line_search"))  # fmt: skip
    stop = "deadline" if st["deadline"] else next((v for k, v in labels if k in msg.upper()), msg)
    if not trace or trace[-1]["it"] != n_it:
        trace.append(dict(it=n_it, f=f, pg_scaled=float(np.abs(pg_sc).max()),
                          pg_natural=float(np.abs(pg_nat).max()), t=time.time() - t0))  # fmt: skip
    return dict(
        optimiser=OPTIMISER,
        solver="scipy.optimize.minimize(method='L-BFGS-B')",
        scipy=scipy.__version__,
        settings=dict(
            opts,
            gtol_coordinates=coords.gtol_coordinates,
            coordinates=coords.kind,
            deadline_s=deadline_s,
            bounds={k: list(v) for k, v in BOUNDS.items()},
        ),
        termination=stop,
        solver_status=int(res.status),
        solver_message=msg,
        solver_success=bool(res.success),
        solver_nit=int(res.nit),
        iterations=n_it,
        evaluations=int(st["evals"]),
        callback_state_mismatch=int(st["mismatch"]),
        final_objective=float(f),
        start_objective_profiled=float(f0),
        final_pg_inf_natural=float(np.abs(pg_nat).max()),
        final_pg_inf_scaled=float(np.abs(pg_sc).max()),
        final_grad_inf_natural=float(np.abs(g).max()),
        bound_hits=bound_hits,
        movement_start_to_final=dict(
            snapshot=FV.movement(start_snap, final_snap), reduced_max_abs=move_red
        ),
        wall_s=time.time() - t0,
        s_per_eval=st["eval_s"] / max(1, st["evals"]),
        trace=trace,
        convergence=conv,
        converged=bool(conv["converged"]),
        x=x,
        grad_natural=g,
    )
