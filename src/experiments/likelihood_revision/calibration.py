"""Calibration readouts of a fitted objective (``docs/experiments/likelihood-revision.md``
§ Readouts → Calibration, § Twins, P1c, P1d, A3).

Everything here talks to a fit only through the duck-typed surface of
:class:`experiments.likelihood_revision.objective.Fit`: ``get_flat`` /
``set_flat``, ``value_and_grad`` (full objective incl. priors),
``block_grads`` ``(B, p)`` (gradient of each time block's data term),
``prior_var`` ``(p,)`` and ``names`` ``[(group, size), ...]`` in flat order.

* :func:`hessian_fd` the Hessian at the current point by central differences
  of the analytic gradient, with a two-step-size agreement check;
* :func:`claimed_cov` the covariance the objective claims, ``H^-1`` on the
  positive-curvature subspace;
* :func:`spectrum_report` the eigen-spectrum of a Hessian and the parameter
  groups that carry its softest directions;
* :func:`chord_newton` Newton steps with one fixed Hessian (the polish of an
  unconverged optimiser endpoint);
* :func:`variance_ratio` the twin readout ``var_seeds(theta) / mean_seeds(se^2)``
  over the data-identified coordinates of each group;
* :func:`recovery` the absolute error against the twin's truth per group, in
  the natural units of :func:`natural_vector`;
* :func:`law_se` claimed and sandwich standard errors of the shared laws
  (delta method), :func:`best_fit` the real-data fit the sandwich is read at;
* :func:`p1c_verdict`, :func:`a3_verdict`, :func:`p1d_verdict` the verdict rows.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from experiments.likelihood_revision import groups as GR
from experiments.noise_model import v4_priors as V4
from utils.arrays import to_numpy

__all__ = [
    "FAMILY",
    "LAWS",
    "P1D_LAWS",
    "best_fit",
    "chord_newton",
    "claimed_cov",
    "group_slices",
    "hessian_fd",
    "effective_prior_var",
    "law_se",
    "natural_vector",
    "p1c_verdict",
    "p1d_verdict",
    "a3_verdict",
    "recovery",
    "sandwich",
    "spectrum_report",
    "variance_ratio",
]

#: Prior shrinkage ``se^2 / prior_var`` under which a coordinate counts as
#: data-identified (spec § Readouts → Calibration).
SHRINK_MAX = 0.5

#: Parameter-group families of the v4 flight model (``FlightV4Model.params``
#: plus the objective's own ``log_nu`` / ``log_sigma_c``). P1c reads the
#: ``levels`` and ``laws`` families.
FAMILY: dict[str, str] = {
    "p_a": "levels",
    "p_m": "levels",
    "pbar_a": "levels",
    "pbar_m": "levels",
    "c_a": "levels",
    "c_m": "levels",
    "alpha_a": "laws",
    "u_alpha_m": "laws",
    "u_blo": "laws",
    "u_bhi": "laws",
    "log_sigma_nu": "laws",
    "a_sigma": "laws",
    "log_s": "laws",
    "z": "floor",
    "u_s2P": "phase",
    "u_W": "phase",
    "log_nu": "dispersion",
    "log_sigma_c": "dispersion",
    "sl_log_v": "level_process",
    "sl_logit_rho": "level_process",
    "sl_log_phi": "level_process",
    "sl_common": "common_gain",
}

#: The flat coordinates of the shared laws (``laws`` family).
LAW_COORDS = ("alpha_a", "u_alpha_m", "u_blo", "u_bhi", "log_sigma_nu", "a_sigma", "log_s")
#: The shared laws in natural units (real-data sandwich standard errors) and
#: the subset P1d reads.
LAWS = ("alpha_a", "alpha_m", "b0", "b1", "log_sigma_nu", "a_sigma", "log_s")
P1D_LAWS = ("alpha_a", "b0", "b1", "log_sigma_nu", "a_sigma")
#: Calibrated band of a variance or sandwich ratio (P1c, P1d, A3).
BAND = (1.0 / 3.0, 3.0)

#: Natural unit in which :func:`recovery` reports each group (the caller maps
#: the flat coordinates there: ``z`` -> floor control dB, ``u_alpha_m`` ->
#: ``alpha_m``, ``u_blo``/``u_bhi`` -> ``b0``/``b1``, ``u_s2P``/``u_W`` -> log).
UNIT: dict[str, str] = {
    "p_a": "dB",
    "p_m": "dB",
    "pbar_a": "dB",
    "pbar_m": "dB",
    "c_a": "dB",
    "c_m": "dB",
    "z": "dB",
    "alpha_a": "plain",
    "u_alpha_m": "plain",
    "u_blo": "plain",
    "u_bhi": "plain",
    "a_sigma": "plain",
    "log_sigma_nu": "log",
    "log_s": "log",
    "u_s2P": "log",
    "u_W": "log",
    "log_nu": "log",
    "log_sigma_c": "log",
    "sl_log_v": "log",
    "sl_logit_rho": "logit",
    "sl_log_phi": "log",
    "sl_common": "log/logit",
}


def group_slices(names: Sequence[tuple[str, int]]) -> dict[str, slice]:
    """``{group: slice}`` of the flat vector from ``Fit.names()``; groups without
    coordinates (e.g. the motor profile of a rig without motor lines) are left out."""
    out: dict[str, slice] = {}
    i = 0
    for name, size in names:
        if int(size) > 0:
            out[name] = slice(i, i + int(size))
        i += int(size)
    return out


def _f64(x: Any) -> np.ndarray:
    return np.asarray(to_numpy(x), dtype=np.float64)


def _perturbed(x0: Any, i: int, h: float) -> Any:
    x = x0.clone() if hasattr(x0, "clone") else np.array(x0, dtype=np.float64, copy=True)
    x[i] = x[i] + h
    return x


def _full_grad(fit: Any) -> Callable[[], Any]:
    return lambda: fit.value_and_grad()[1]


def _column(fit: Any, grad: Callable[[], Any], x0: Any, i: int, h: float) -> np.ndarray:
    fit.set_flat(_perturbed(x0, i, h))
    gp = _f64(grad())
    fit.set_flat(_perturbed(x0, i, -h))
    return (gp - _f64(grad())) / (2.0 * h)


def fd_steps(fit: Any, rel_step: float) -> np.ndarray:
    """``(p,)`` the step of each coordinate: ``rel_step`` times its scale, the
    prior standard deviation (``|x|`` floored at 1 where the prior is flat)."""
    x = _f64(fit.get_flat())
    pv = _f64(fit.prior_var())
    scale = np.where(np.isfinite(pv) & (pv > 0), np.sqrt(np.where(pv > 0, pv, 1.0)), 0.0)
    scale = np.where(scale > 0, scale, np.maximum(np.abs(x), 1.0))
    return rel_step * scale


def hessian_fd(
    fit: Any,
    *,
    rel_step: float = 1e-3,
    n_check: int = 8,
    seed: int = 0,
    grad: Callable[[], Any] | None = None,
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """``(p, p)`` Hessian of the full objective at the current point.

    Column ``i`` is the central difference of the analytic gradient,
    ``(g(x + h_i e_i) - g(x - h_i e_i)) / 2 h_i``, ``h_i`` from :func:`fd_steps`;
    the result is symmetrised. ``n_check`` random columns are recomputed at
    ``2 h_i``; ``info`` (when given) receives the disagreement
    ``|col_h - col_2h| / |col_h|`` (max and median over the checked columns),
    the asymmetry ``|H - H^T|_F / |H|_F``, the gradient count and the wall time.
    ``grad`` (default: ``fit.value_and_grad()[1]``) is the gradient at the fit's
    current point, e.g. ``fit.prior_grad`` for the prior Hessian alone.
    The fit is left at its starting point.
    """
    t0 = time.perf_counter()
    g = _full_grad(fit) if grad is None else grad
    x0 = fit.get_flat()
    x0 = x0.detach().clone() if hasattr(x0, "detach") else np.array(x0, dtype=np.float64)
    steps = fd_steps(fit, rel_step)
    p = steps.size
    H = np.empty((p, p), dtype=np.float64)
    rng = np.random.default_rng(seed)
    check = np.sort(rng.choice(p, size=min(int(n_check), p), replace=False))
    disagree: list[float] = []
    try:
        for i in range(p):
            H[:, i] = _column(fit, g, x0, i, float(steps[i]))
        for i in check:
            col2 = _column(fit, g, x0, int(i), 2.0 * float(steps[i]))
            den = float(np.linalg.norm(H[:, i]))
            disagree.append(float(np.linalg.norm(H[:, i] - col2) / den) if den > 0 else 0.0)
    finally:
        fit.set_flat(x0)
    asym = float(np.linalg.norm(H - H.T) / max(np.linalg.norm(H), 1e-300))
    H = 0.5 * (H + H.T)
    if info is not None:
        info.update(
            rel_step=float(rel_step),
            n_grad=int(2 * p + 2 * check.size),
            seconds=float(time.perf_counter() - t0),
            check_coords=[int(i) for i in check],
            check_disagreement=disagree,
            check_disagreement_max=float(max(disagree)) if disagree else 0.0,
            check_disagreement_median=float(np.median(disagree)) if disagree else 0.0,
            asymmetry=asym,
        )
    return H


def claimed_cov(H: np.ndarray, *, rel_tol: float = 1e-12) -> dict[str, Any]:
    """``H^-1`` on the positive-curvature subspace: eigen-directions with
    eigenvalue ``<= rel_tol * max eigenvalue`` are dropped (their count and
    eigenvalues reported). ``se = sqrt(diag(cov))``."""
    Hs = 0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T)
    lam, V = np.linalg.eigh(Hs)
    top = float(lam.max()) if lam.size else 0.0
    keep = lam > rel_tol * max(top, 0.0)
    if not keep.any():
        raise ValueError("H has no positive curvature")
    cov = (V[:, keep] / lam[keep]) @ V[:, keep].T
    return dict(
        cov=cov,
        se=np.sqrt(np.maximum(np.diag(cov), 0.0)),
        n_dropped=int((~keep).sum()),
        dropped_eigenvalues=[float(v) for v in lam[~keep]],
        min_eigenvalue=float(lam.min()),
        max_eigenvalue=top,
    )


def spectrum_report(
    H: np.ndarray, names: Sequence[tuple[str, int]], *, n_soft: int = 10, rel_null: float = 1e-8
) -> dict[str, Any]:
    """Eigen-spectrum of the symmetric part of ``H``: largest and smallest
    positive eigenvalue, their ratio (condition number of the positive part),
    the count of eigenvalues below ``rel_null * max`` (negative ones included)
    and of negative ones. For the ``n_soft`` softest positive directions, the
    squared-loading share of every parameter group (shares of one direction
    sum to one) and their mean over those directions (``soft_share``)."""
    Hs = 0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T)
    lam, V = np.linalg.eigh(Hs)
    top = float(lam.max())
    pos = np.flatnonzero(lam > 0)
    sl = group_slices(names)
    soft = []
    for i in pos[: int(n_soft)]:  # eigh sorts ascending
        sq = V[:, i] ** 2
        soft.append(
            dict(eigenvalue=float(lam[i]), shares={g: float(sq[s].sum()) for g, s in sl.items()})
        )
    mean_share = {
        g: float(np.mean([d["shares"][g] for d in soft])) if soft else float("nan") for g in sl
    }
    lo = float(lam[pos[0]]) if pos.size else float("nan")
    return dict(
        p=int(lam.size),
        max_eigenvalue=top,
        min_positive_eigenvalue=lo,
        condition=top / lo if pos.size else float("inf"),
        min_eigenvalue=float(lam[0]),
        n_below_rel=int((lam < rel_null * max(top, 0.0)).sum()),
        rel_null=float(rel_null),
        n_negative=int((lam < 0).sum()),
        soft=soft,
        soft_share=dict(sorted(mean_share.items(), key=lambda kv: -kv[1])),
    )


def _minus(x: Any, t: float, d: np.ndarray) -> Any:
    """``x - t d`` in ``x``'s array type (torch tensor or numpy)."""
    if hasattr(x, "new_tensor"):
        return x - t * x.new_tensor(d)
    return np.asarray(x, dtype=np.float64) - t * d


def _group_change(a: np.ndarray, b: np.ndarray, names: Sequence[tuple[str, int]]) -> dict:
    d = np.abs(np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64))
    return {
        g: dict(max_abs=float(d[s].max()), median_abs=float(np.median(d[s])))
        for g, s in group_slices(names).items()
    }


def chord_newton(
    fit: Any,
    H: np.ndarray,
    *,
    max_steps: int = 10,
    rel_floor: float = 1e-8,
    g_drop: float = 1e3,
    armijo: float = 1e-4,
    max_halvings: int = 30,
    stall_rtol: float = 1e-13,
    natural: Callable[[Any], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Polish the fit's current point with Newton steps of one fixed Hessian.

    ``H_plus`` is ``H`` on its positive-curvature subspace with the eigenvalues
    floored at ``rel_floor * max`` (directions of non-positive curvature take no
    step). Each step is ``x <- x - t H_plus^-1 g`` with ``t`` the first of
    ``1, 1/2, 1/4, ...`` (at most ``max_halvings`` halvings) that lowers the
    objective by at least ``armijo * t * g^T H_plus^-1 g``. Stops when ``max|g|``
    has fallen by ``g_drop`` (``"g_drop"``), when no step length lowers the
    objective (``"no_decrease"``), when a step gains less than
    ``stall_rtol * max(|f|, 1)`` nats (``"stall"``), or after ``max_steps``.
    ``natural(fit)`` maps the fit's current point to natural units for the
    per-group parameter change (default: the flat vector). The fit is left at
    the last accepted point. Returns the objective and ``max|g|`` before and
    after, the gain, the steps and the change per group."""
    Hs = 0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T)
    lam, V = np.linalg.eigh(Hs)
    top = float(lam.max())
    keep = lam > 0
    if not keep.any():
        raise ValueError("H has no positive curvature")
    Vk, lk = V[:, keep], np.maximum(lam[keep], rel_floor * top)
    names = list(fit.names())
    nat = (lambda f: _f64(f.get_flat())) if natural is None else natural
    x = fit.get_flat()
    x = x.detach().clone() if hasattr(x, "detach") else np.array(x, dtype=np.float64)
    flat0, nat0 = _f64(x), np.asarray(nat(fit), dtype=np.float64)
    f, g = fit.value_and_grad()
    f, gn = float(f), _f64(g)
    f0, gmax0 = f, float(np.abs(gn).max())
    steps: list[dict[str, Any]] = []
    n_eval, stop = 1, "max_steps"
    for _ in range(int(max_steps)):
        if float(np.abs(gn).max()) <= gmax0 / g_drop:
            stop = "g_drop"
            break
        d = Vk @ ((Vk.T @ gn) / lk)
        dec = float(gn @ d)  # the predicted decrease rate, > 0
        t, ok = 1.0, False
        for _h in range(int(max_halvings) + 1):
            xt = _minus(x, t, d)
            fit.set_flat(xt)
            ft, gt = fit.value_and_grad()
            n_eval += 1
            if math.isfinite(float(ft)) and float(ft) <= f - armijo * t * dec:
                ok = True
                break
            t *= 0.5
        if not ok:
            fit.set_flat(x)
            stop = "no_decrease"
            break
        gain = f - float(ft)
        x, f, gn = xt, float(ft), _f64(gt)
        steps.append(dict(t=t, objective=f, gain=gain, gmax=float(np.abs(gn).max())))
        if gain <= stall_rtol * max(abs(f), 1.0):
            stop = "stall"
            break
    else:
        if float(np.abs(gn).max()) <= gmax0 / g_drop:
            stop = "g_drop"
    gmax1 = float(np.abs(gn).max())
    return dict(
        termination=stop,
        n_steps=len(steps),
        n_evaluations=n_eval,
        objective_before=f0,
        objective_after=f,
        gain=f0 - f,
        gmax_before=gmax0,
        gmax_after=gmax1,
        gmax_drop=gmax0 / gmax1 if gmax1 > 0 else float("inf"),
        n_positive=int(keep.sum()),
        n_floored=int((lam[keep] < rel_floor * top).sum()),
        steps=steps,
        change_flat=_group_change(flat0, _f64(x), names),
        change=_group_change(nat0, np.asarray(nat(fit), dtype=np.float64), names),
    )


def effective_prior_var(prior_var: Any, H_prior: np.ndarray) -> np.ndarray:
    """``prior_var`` where finite; elsewhere (priors not Gaussian in the flat
    coordinate: softplus edges, half-normal widths, boxed dispersions) the local
    prior variance ``1/diag(H_prior)``, ``inf`` where the prior has no positive
    curvature."""
    pv = _f64(prior_var)
    d = np.diag(np.asarray(H_prior, dtype=np.float64))
    local = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), np.inf)
    return np.where(np.isfinite(pv), pv, local)


def block_covariance(G: np.ndarray) -> np.ndarray:
    """``J = B/(B-1) sum_b (g_b - mean)(g_b - mean)^T`` of the block scores ``(B, p)``."""
    G = np.asarray(G, dtype=np.float64)
    B = G.shape[0]
    if B < 2:
        raise ValueError("the sandwich needs at least two blocks")
    D = G - G.mean(axis=0, keepdims=True)
    return B / (B - 1.0) * (D.T @ D)


def sandwich(
    fit: Any,
    H: np.ndarray,
    *,
    H_data: np.ndarray | None = None,
    prior_var: np.ndarray | None = None,
    rel_tol: float = 1e-12,
) -> dict[str, Any]:
    """The time-block sandwich at the current point against the claimed covariance.

    ``J`` from ``fit.block_grads()`` (:func:`block_covariance`), ``Hinv`` from
    :func:`claimed_cov`, ``V = Hinv J Hinv``. Per parameter group: the median
    over its coordinates (and over its data-identified ones, shrinkage
    ``diag(Hinv)/prior_var < 0.5``) of ``diag(V)/diag(Hinv)``, and the partial
    trace ratio ``sum_g diag(Hinv J) / sum_g diag(Hinv H_data)``; globally the
    trace ratio ``tr(Hinv J)/tr(Hinv H_data)``. ``H_data`` is ``H`` minus the
    prior Hessian (e.g. :func:`hessian_fd` with ``grad=fit.prior_grad``); it
    defaults to ``H - diag(1/prior_var)``, exact only for independent Gaussian
    priors in the flat coordinates. ``prior_var`` defaults to ``fit.prior_var()``
    (see :func:`effective_prior_var`).
    Returns arrays ``J``, ``V``, ``Hinv``, ``se_claimed``, ``se_sandwich`` and the ratios.
    """
    names = list(fit.names())
    G = _f64(fit.block_grads())
    J = block_covariance(G)
    cc = claimed_cov(H, rel_tol=rel_tol)
    Hinv = cc["cov"]
    V = Hinv @ J @ Hinv
    pv = _f64(fit.prior_var()) if prior_var is None else _f64(prior_var)
    if H_data is None:
        prec = np.where(np.isfinite(pv) & (pv > 0), 1.0 / np.where(pv > 0, pv, 1.0), 0.0)
        H_data = np.asarray(H, dtype=np.float64) - np.diag(prec)
    dHinv = np.diag(Hinv)
    ratio = np.diag(V) / np.where(dHinv > 0, dHinv, np.nan)
    shrink = dHinv / np.where(np.isfinite(pv) & (pv > 0), pv, np.inf)
    tJ = np.diag(Hinv @ J)
    tD = np.diag(Hinv @ H_data)
    groups: dict[str, Any] = {}
    for name, sl in group_slices(names).items():
        r = ratio[sl]
        ident = shrink[sl] < SHRINK_MAX
        groups[name] = dict(
            family=FAMILY.get(name, "other"),
            n_coords=int(r.size),
            n_identified=int(ident.sum()),
            median_ratio=float(np.nanmedian(r)) if np.isfinite(r).any() else float("nan"),
            median_ratio_identified=(
                float(np.nanmedian(r[ident])) if np.isfinite(r[ident]).any() else float("nan")
            ),
            trace_ratio=float(tJ[sl].sum() / tD[sl].sum()) if tD[sl].sum() > 0 else float("nan"),
            shrinkage=[float(v) for v in shrink[sl]],
        )
    tr_d = float(tD.sum())
    return dict(
        n_blocks=int(G.shape[0]),
        n_dropped=cc["n_dropped"],
        min_eigenvalue=cc["min_eigenvalue"],
        trace_ratio=float(tJ.sum() / tr_d) if tr_d > 0 else float("nan"),
        groups=groups,
        J=J,
        V=V,
        Hinv=Hinv,
        se_claimed=cc["se"],
        se_sandwich=np.sqrt(np.maximum(np.diag(V), 0.0)),
    )


def _group_median_ratio(est: np.ndarray, se2: np.ndarray, cols: np.ndarray) -> float:
    var = est[:, cols].var(axis=0, ddof=1)
    return float(np.median(var / se2[:, cols].mean(axis=0)))


def variance_ratio(
    estimates: np.ndarray,
    se2: np.ndarray,
    names: Sequence[tuple[str, int]],
    prior_var: np.ndarray,
    *,
    exclude: np.ndarray | None = None,
    n_boot: int = 2000,
    level: float = 0.9,
    seed: int = 0,
) -> dict[str, Any]:
    """Twin calibration per parameter group.

    ``estimates``/``se2`` ``(S, p)``: the optimum and ``diag(H^-1)`` of each
    seed. A coordinate is data-identified when its prior shrinkage
    ``mean_seeds(se^2)/prior_var < 0.5``. Per group: the median over its
    identified coordinates of ``var_seeds(theta)/mean_seeds(se^2)`` (``ddof=1``)
    and a ``level`` percentile-bootstrap interval resampling seeds, plus the
    coordinate counts and the shrinkage values. ``exclude`` ``(p,)`` bool:
    coordinates left out of the ratio (at a cap or edge, :func:`capped_coords`);
    ``n_capped`` counts the identified ones among them.
    """
    est = np.asarray(estimates, dtype=np.float64)
    s2 = np.asarray(se2, dtype=np.float64)
    pv = np.asarray(prior_var, dtype=np.float64)
    S = est.shape[0]
    if S < 3:
        raise ValueError("the variance ratio needs at least three seeds")
    shrink = s2.mean(axis=0) / np.where(np.isfinite(pv) & (pv > 0), pv, np.inf)
    ex = np.zeros(est.shape[1], dtype=bool) if exclude is None else np.asarray(exclude, dtype=bool)
    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, S, size=S) for _ in range(int(n_boot))]
    boots = [b for b in boots if np.unique(b).size > 1]
    q = (0.5 * (1.0 - level), 0.5 * (1.0 + level))
    out: dict[str, Any] = {}
    for name, sl in group_slices(names).items():
        ident = np.arange(sl.start, sl.stop)[shrink[sl] < SHRINK_MAX]
        cols = ident[~ex[ident]]
        row: dict[str, Any] = dict(
            family=FAMILY.get(name, "other"),
            n_coords=int(sl.stop - sl.start),
            n_identified=int(ident.size),
            n_capped=int(ident.size - cols.size),
            shrinkage=[float(v) for v in shrink[sl]],
            ratio=float("nan"),
            lo=float("nan"),
            hi=float("nan"),
        )
        if cols.size:
            row["ratio"] = _group_median_ratio(est, s2, cols)
            bs = [_group_median_ratio(est[b], s2[b], cols) for b in boots]
            row["lo"], row["hi"] = (float(v) for v in np.quantile(bs, q))
        out[name] = row
    return out


def transport_floor_z(
    estimates: np.ndarray,
    z_truth: np.ndarray,
    shape_sd_db: np.ndarray,
    names: Sequence[tuple[str, int]],
) -> np.ndarray:
    """``estimates`` ``(S, p)`` with the floor-shape columns ``z`` of every seed
    carried into seed 0's floor coordinates.

    The forward puts the floor at ``mu_i + sigma_i (L z)`` with ``(mu_i,
    sigma_i)`` MEASURED on seed ``i``'s own audio (``L`` fixed by the control
    grid), so the same physical floor has a different ``z`` on every seed. With
    ``z*_i`` the truth in seed ``i``'s coordinates (``z_truth`` ``(S, nz)``,
    the units' ``flat_truth``) and ``sigma_i`` = ``shape_sd_db`` ``(S,)``, the
    physical error ``sigma_i L (zhat_i - z*_i)`` reads in seed 0's coordinates
    as ``(zhat_i - z*_i) sigma_i / sigma_0``; returned as ``z*_0`` plus that,
    so the spread over seeds is the sampling spread of the physical floor
    estimate in the basis of seed 0's Hessian. Other columns are unchanged; no
    ``z`` group, no change. (Per-seed ``se^2`` of ``z`` would take the factor
    ``(sigma_i / sigma_0)^2`` before averaging.)"""
    x = np.array(estimates, dtype=np.float64, copy=True)
    sl = group_slices(names).get("z")
    if sl is None:
        return x
    zt = np.asarray(z_truth, dtype=np.float64)
    sd = np.asarray(shape_sd_db, dtype=np.float64)
    if zt.shape != x[:, sl].shape or sd.shape != (x.shape[0],):
        raise ValueError(f"z truth {zt.shape} / sd {sd.shape} for estimates {x[:, sl].shape}")
    x[:, sl] = zt[0] + (x[:, sl] - zt) * (sd / sd[0])[:, None]
    return x


def local_reference(Hinv: np.ndarray, H_prior: np.ndarray) -> np.ndarray:
    """``(p,)`` ``diag(H+ H_data H+) = diag(H+) - diag(H+ H_prior H+)``: the
    local sampling variance of a penalised estimator at a fixed truth under a
    correctly specified data term (``H+`` :func:`claimed_cov` on the retained
    positive subspace, ``H_data = H - H_prior``), against which a twin's
    empirical variance is a like-for-like comparison (``diag(H+)`` is the
    posterior variance, the prior's information included). The prior Hessian
    is applied as a sparse matrix (its diagonal blocks). Not clipped: with an
    indefinite ``H_data`` entries may be <= 0 (:func:`local_reference_ratio`
    reports them)."""
    from scipy import sparse

    A = np.asarray(Hinv, dtype=np.float64)
    P = np.asarray(H_prior, dtype=np.float64)
    PA = sparse.csr_matrix(0.5 * (P + P.T)) @ A
    return np.diag(A) - np.einsum("ij,ji->i", A, PA)


def local_reference_ratio(
    estimates: np.ndarray,
    se2: np.ndarray,
    reference: np.ndarray,
    names: Sequence[tuple[str, int]],
    eligible: np.ndarray,
    *,
    rel_min: float = 1e-10,
) -> dict[str, dict[str, Any]]:
    """Per group (DIAGNOSTIC, not the A3 gate): of the ``eligible`` coordinates
    (identified, not at a cap) those with ``se2 = diag(H+) > 0`` and a
    :func:`local_reference` above ``rel_min * se2`` are retained; the median
    over them of ``var_seeds(estimates)/reference`` (``ddof=1``) and of
    ``reference/se2``. ``dropped``: in-group indices of eligible coordinates
    failing the reference test (never made positive)."""
    est = np.asarray(estimates, dtype=np.float64)
    s2 = np.asarray(se2, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    el = np.asarray(eligible, dtype=bool)
    var = est.var(axis=0, ddof=1)
    valid = (s2 > 0) & (ref > rel_min * s2)
    out: dict[str, dict[str, Any]] = {}
    for name, sl in group_slices(names).items():
        keep = el[sl] & valid[sl]
        out[name] = dict(
            n_eligible=int(el[sl].sum()),
            n_retained=int(keep.sum()),
            dropped=[int(i) for i in np.flatnonzero(el[sl] & ~valid[sl])],
            empirical_over_reference=float(np.median(var[sl][keep] / ref[sl][keep]))
            if keep.any()
            else float("nan"),
            reference_over_claimed=float(np.median(ref[sl][keep] / s2[sl][keep]))
            if keep.any()
            else float("nan"),
        )
    return out


#: A coordinate is "at a cap or edge" within this fraction of the bound (as in
#: ``scripts/lr_fit.py`` ``_sense``, S1).
CAP_FRAC = 0.99
#: Floor edge exponents under this are at the ``b >= 0`` edge (``V4.floor_coords`` ``b_min``).
B_EDGE_MIN = 0.01


def capped_coords(
    natural: Any, names: Sequence[tuple[str, int]], *, uncapped: bool = False
) -> np.ndarray:
    """``(p,)`` bool: the flat coordinates whose natural value (:func:`natural_vector`)
    sits at a cap or edge of its map: ``|alpha_m| >= 0.99 A``; the low/high floor
    edge exponent ``b0 + b1 log2(f_edge / f_ref) < 0.01`` (``u_blo``/``u_bhi``);
    ``|log s|``, ``|log sigma_nu| >= 0.99 LOG_BOX``; ``sigma2_phi >= 0.99`` cap,
    ``W_phi >= 0.99 W_MAX`` (none uncapped); ``log nu``/``log sigma_c`` within
    1 % of their box. Groups an arm does not fit are absent from ``names``."""
    from experiments.noise_model import flight_v4 as FV

    from . import objective as OB

    x = _f64(natural)
    sl = group_slices(names)
    out = np.zeros(x.size, dtype=bool)

    def mark(g: str, hit: Any) -> None:
        if g in sl:
            out[sl[g]] = np.asarray(hit, dtype=bool)

    def get(g: str) -> np.ndarray:
        return x[sl[g]]

    if "u_alpha_m" in sl and not uncapped:
        mark("u_alpha_m", np.abs(get("u_alpha_m")) >= CAP_FRAC * V4.ALPHA_MOTOR_MAX)
    if "u_blo" in sl and "u_bhi" in sl:
        b0, b1 = float(get("u_blo")[0]), float(get("u_bhi")[0])
        for g, f in zip(("u_blo", "u_bhi"), V4.B_EDGES_HZ, strict=True):
            mark(g, [b0 + b1 * math.log2(f / V4.B_F_REF_HZ) < B_EDGE_MIN])
    for g in ("log_s", "log_sigma_nu"):
        if g in sl:
            mark(g, np.abs(get(g)) >= CAP_FRAC * FV.LOG_BOX)
    if "u_s2P" in sl:
        cap = OB.UNCAPPED_S2P_MAX if uncapped else V4.PHASE_SIGMA2_MAX
        mark("u_s2P", get("u_s2P") >= math.log(CAP_FRAC * cap))
    if "u_W" in sl and not uncapped:
        mark("u_W", get("u_W") >= math.log(CAP_FRAC * V4.W_MAX_HZ))
    for g, (lo, hi) in (("log_nu", OB.LOG_NU_BOX), ("log_sigma_c", OB.LOG_SIGMA_C_BOX)):
        if g in sl:
            pos = (get(g) - lo) / (hi - lo)
            mark(g, (pos < 1.0 - CAP_FRAC) | (pos > CAP_FRAC))
    return out


def recovery(
    estimate: np.ndarray, truth: np.ndarray, names: Sequence[tuple[str, int]]
) -> dict[str, Any]:
    """Per group the median and 90th percentile of ``|theta_hat - theta*|``.

    Both vectors are flat in ``names`` order and already in natural units
    (:data:`UNIT`: dB for levels and floor controls, plain for exponents, log
    for dynamics, the phase pedestal and ``nu``)."""
    err = np.abs(np.asarray(estimate, dtype=np.float64) - np.asarray(truth, dtype=np.float64))
    return {
        name: dict(
            unit=UNIT.get(name, "coord"),
            median=float(np.median(err[sl])),
            p90=float(np.quantile(err[sl], 0.9)),
            max=float(err[sl].max()),
        )
        for name, sl in group_slices(names).items()
    }


def _payload_sources(pay: Mapping[str, Any]) -> dict[str, Callable[[], Any]]:
    pr = pay.get("params", {})
    h = pay.get("hierarchy", {})
    fl = pr.get("floor", {})
    sh = pr.get("shaft", {})
    ped = pr.get("pedestal", {})
    return {
        "p_a": lambda: pr["profile_aero_db"],
        "p_m": lambda: pr["profile_motor_db"],
        "pbar_a": lambda: h["pbar_aero_db"],
        "pbar_m": lambda: h["pbar_motor_db"],
        "c_a": lambda: np.asarray(h["c_aero_db"])[:-1],
        "c_m": lambda: np.asarray(h["c_motor_db"])[:-1],
        "alpha_a": lambda: pr["alpha_aero"],
        "u_alpha_m": lambda: pr["alpha_motor"],
        "u_blo": lambda: fl["b0"],
        "u_bhi": lambda: fl["b1"],
        "z": lambda: fl["ctrl_db"],
        "log_s": lambda: np.log(fl["static_rel"]),
        "log_sigma_nu": lambda: np.log(sh["sigma_nu_rad_s"]),
        "a_sigma": lambda: sh["a_sigma"],
        "u_s2P": lambda: np.log(ped["sigma2_phase"]),
        "u_W": lambda: np.log(ped["width_phase_hz"]),
        "log_nu": lambda: pay["nu"]["log_nu"],
        "log_sigma_c": lambda: pay["sigma_c"]["log_sigma_c"],
    }


def natural_vector(
    pay: Mapping[str, Any], names: Sequence[tuple[str, int]], flat: Any
) -> tuple[np.ndarray, dict[str, str]]:
    """The fit's flat vector in natural units, read from its ``noise-v4-fit/3``
    payload: levels and floor controls in dB, ``u_alpha_m -> alpha_m``,
    ``u_blo/u_bhi -> b0/b1``, the phase pedestal and the shaft scale as logs,
    ``log nu``/``log sigma_c`` from the payload's ``nu``/``sigma_c`` blocks
    (the flat coordinates are their unboxed images). A group the payload does
    not carry with the right size keeps its flat coordinate (unit ``coord``).
    Returns the vector and the unit of each group."""
    x = _f64(flat).copy()
    src = _payload_sources(pay)
    units: dict[str, str] = {}
    for name, sl in group_slices(names).items():
        units[name] = "coord"
        if name in NATURAL_FLAT:
            units[name] = UNIT[name]
            continue
        if name not in src:
            continue
        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.ravel(np.asarray(src[name](), dtype=np.float64))
        except (KeyError, TypeError, ValueError):
            continue
        if v.size == sl.stop - sl.start and np.isfinite(v).all():
            x[sl] = v
            units[name] = UNIT.get(name, "coord")
    return x, units


#: Groups whose flat coordinate is already the natural one (unboxed SL chains).
NATURAL_FLAT = ("sl_log_v", "sl_logit_rho", "sl_log_phi", "sl_common")


def law_values(coords: Mapping[str, float], *, uncapped: bool = False) -> dict[str, float]:
    """The shared laws (:data:`LAWS`) from their flat coordinates
    (:data:`LAW_COORDS`): ``alpha_m = A tanh(u/A)`` (``u`` itself uncapped),
    ``(b0, b1) = floor_exponents(u_blo, u_bhi)``."""
    u = float(coords["u_alpha_m"])
    A = V4.ALPHA_MOTOR_MAX
    b0, b1 = V4.floor_exponents(np.asarray(coords["u_blo"]), np.asarray(coords["u_bhi"]))
    return dict(
        alpha_a=float(coords["alpha_a"]),
        alpha_m=u if uncapped else A * math.tanh(u / A),
        b0=float(b0),
        b1=float(b1),
        log_sigma_nu=float(coords["log_sigma_nu"]),
        a_sigma=float(coords["a_sigma"]),
        log_s=float(coords["log_s"]),
    )


#: The flat coordinates each shared law (:data:`LAWS`) is read from.
LAW_DEPS: dict[str, tuple[str, ...]] = dict(
    alpha_a=("alpha_a",),
    alpha_m=("u_alpha_m",),
    b0=("u_blo", "u_bhi"),
    b1=("u_blo", "u_bhi"),
    log_sigma_nu=("log_sigma_nu",),
    a_sigma=("a_sigma",),
    log_s=("log_s",),
)


def held_laws(pinned_laws: Mapping[str, float]) -> dict[str, float]:
    """The pinned arms' held laws (``objective.PINNED_LAWS``: ``s`` natural) in
    the units of :data:`LAWS` (``log_s``)."""
    out = {k: float(v) for k, v in pinned_laws.items() if k != "s"}
    if "s" in pinned_laws:
        out["log_s"] = math.log(float(pinned_laws["s"]))
    return out


def law_se(
    flat: Any,
    names: Sequence[tuple[str, int]],
    V: np.ndarray,
    Hinv: np.ndarray,
    *,
    uncapped: bool = False,
    held: Mapping[str, float] | None = None,
    step: float = 1e-6,
) -> dict[str, dict[str, Any]]:
    """Per shared law (natural units): value, claimed and sandwich standard
    errors by the delta method (central-difference Jacobian of
    :func:`law_values` in the FITTED law coordinates only) and their variance
    ratio ``se_sandwich^2/se_claimed^2``. A law whose coordinates the arm does
    not fit (a pinned arm, :data:`LAW_DEPS`) is reported ``held``: its value
    from ``held`` (natural units, :func:`held_laws`), no standard errors; a law
    neither fitted nor in ``held`` is a ``KeyError``."""
    x = _f64(flat)
    sl = group_slices(names)
    coords = [c for c in LAW_COORDS if c in sl]
    fitted = [k for k in LAWS if all(c in sl for c in LAW_DEPS[k])]
    missing = [k for k in LAWS if k not in fitted and k not in (held or {})]
    if missing:
        raise KeyError(f"laws neither fitted nor held: {missing}")
    idx = [sl[c].start for c in coords]
    # coordinates the arm does not fit enter law_values as placeholders; only
    # the fitted laws (which do not read them) are kept
    pad = {c: 1.0 for c in LAW_COORDS if c not in sl}

    def at(v: np.ndarray) -> np.ndarray:
        vals = law_values(pad | dict(zip(coords, v)), uncapped=uncapped)
        return np.array([vals[k] for k in fitted])

    base = x[idx]
    jac = np.zeros((len(fitted), x.size))
    for j, i in enumerate(idx):
        e = np.zeros(len(idx))
        e[j] = step
        jac[:, i] = (at(base + e) - at(base - e)) / (2.0 * step)
    vc = np.einsum("li,ij,lj->l", jac, Hinv, jac)
    vs = np.einsum("li,ij,lj->l", jac, V, jac)
    val = at(base)
    out: dict[str, dict[str, Any]] = {}
    for k in LAWS:
        if k in fitted:
            n = fitted.index(k)
            out[k] = dict(
                value=float(val[n]),
                se_claimed=float(math.sqrt(max(vc[n], 0.0))),
                se_sandwich=float(math.sqrt(max(vs[n], 0.0))),
                ratio=float(vs[n] / vc[n]) if vc[n] > 0 else float("nan"),
            )
        else:
            out[k] = dict(value=float((held or {})[k]), se_claimed=None, se_sandwich=None,
                          ratio=None, held=True)  # fmt: skip
    return out


def best_fit(rows: Iterable[Mapping[str, Any]]) -> tuple[Mapping[str, Any] | None, bool]:
    """The lowest-objective row among the converged ones; when none converged,
    the lowest-objective row overall with the flag ``False``."""
    rows = [
        r for r in rows if r.get("objective") is not None and np.isfinite(float(r["objective"]))
    ]
    conv = [r for r in rows if bool(r.get("converged"))]
    pool = conv or rows
    if not pool:
        return None, False
    return min(pool, key=lambda r: float(r["objective"])), bool(conv)


def _in_band(v: float) -> bool:
    return bool(BAND[0] <= v <= BAND[1])


def _rated(groups: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    """``{group: ratio}`` of the groups with at least one identified coordinate."""
    return {
        g: float(r["ratio"])
        for g, r in groups.items()
        if r.get("n_identified", 0) > 0 and np.isfinite(r.get("ratio", np.nan))
    }


#: Verdict states: measured and met, measured and not met, not (fully) measured.
STATUSES = ("pass", "fail", "unscored")


def combine_status(*statuses: str) -> str:
    """Evidence-aware conjunction of :data:`STATUSES`: a measured failure of any
    part fails it, even with other parts unmeasured; otherwise any unmeasured
    part (or no part at all) leaves it ``unscored``; ``pass`` only when every
    part passed."""
    if "fail" in statuses:
        return "fail"
    if statuses and all(s == "pass" for s in statuses):
        return "pass"
    return "unscored"


def verdict_of(cases: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """The conjunction over ``cases`` (each with a ``status``): ``status``
    (:func:`combine_status`; no case at all is ``unscored``), ``pass`` (``status ==
    "pass"``) and the cases."""
    st = combine_status(*(str(c["status"]) for c in cases.values()))
    return {"status": st, "pass": st == "pass", "cases": dict(cases)}


def _case_status(n_fail: int, n_rated: int) -> str:
    return "fail" if n_fail else ("pass" if n_rated else "unscored")


def a3_verdict(vr: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A3 for one arm: ``vr[case]`` a :func:`variance_ratio` result; every group
    with an identified coordinate within [1/3, 3] on every case. Per case the
    failing groups split into ``conservative`` (< 1/3) and ``overconfident``
    (> 3), and ``at_cap``: ``{group: [n_capped, n_identified]}`` of the groups
    with identified coordinates at a cap or edge (left out of their ratio; a
    group with all of them there has no ratio)."""
    cases = {}
    for case, groups in vr.items():
        rated = _rated(groups)
        bad = {g: v for g, v in rated.items() if not _in_band(v)}
        cases[case] = {
            "status": _case_status(len(bad), len(rated)),
            "pass": not bad and bool(rated),
            "failing": bad,
            "conservative": {g: v for g, v in bad.items() if v < BAND[0]},
            "overconfident": {g: v for g, v in bad.items() if v > BAND[1]},
            "at_cap": {
                g: [int(r["n_capped"]), int(r["n_identified"])]
                for g, r in groups.items()
                if r.get("n_capped", 0) > 0
            },
            "n_groups": len(rated),
        }
    return verdict_of(cases)


LINE_LEVELS = ("p_a", "p_m")


def p1c_verdict(
    vr_o0: Mapping[str, Mapping[str, Any]], vr_cw: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """P1c: under ``O0`` the variance ratio is >= 5 for the line levels
    (:data:`LINE_LEVELS`) and every shared-law coordinate (:data:`LAW_COORDS`)
    with an identified coordinate; under ``CW`` every group is within [1/3, 3]
    (:func:`a3_verdict`). ``vr_*[case]`` are :func:`variance_ratio` results. A
    side without a rated case is ``unscored``; the two sides combine by
    :func:`combine_status`."""
    o0 = {}
    for case, groups in vr_o0.items():
        rated = {g: v for g, v in _rated(groups).items() if g in LINE_LEVELS + LAW_COORDS}
        bad = {g: v for g, v in rated.items() if v < 5.0}
        o0[case] = {"status": _case_status(len(bad), len(rated)), "pass": not bad and bool(rated),
                    "failing": bad, "n_groups": len(rated)}  # fmt: skip
    o0v, cw = verdict_of(o0), a3_verdict(vr_cw)
    st = combine_status(o0v["status"], cw["status"])
    return {"status": st, "pass": st == "pass", "o0": o0v, "cw": cw}


def p1d_verdict(
    laws: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
) -> dict[str, Any]:
    """P1d (revised 2026-12-03), real-data part: ``laws[case][arm]`` a
    :func:`law_se` result. Per case the median over :data:`P1D_LAWS` of the
    sandwich ratio must exceed 3 under ``CW`` and ``SL`` and lie within
    [1/3, 3] under ``SL2``; a case missing one of the arms is ``unscored``
    unless a present arm already fails (:func:`combine_status`)."""
    want = dict(CW=lambda m: m > BAND[1], SL=lambda m: m > BAND[1], SL2=_in_band)
    cases = {}
    for case, arms in laws.items():
        med = {
            arm: float(np.median([arms[arm][k]["ratio"] for k in P1D_LAWS]))
            for arm in want
            if arm in arms
        }
        st = combine_status(
            *(("pass" if want[a](med[a]) else "fail") if a in med else "unscored" for a in want)
        )
        cases[case] = {"status": st, "pass": st == "pass", "median_ratio": med}
    return verdict_of(cases)


#: P1e tolerances: ``sigma2_A`` within x1.5, ``gamma_A`` within x2 (the fitted
#: values come from ``level.derived_amplitude``, keys ``sigma2_A``/``gamma_A_hz``).
P1E_FACTORS = dict(sigma2_amp=1.5, gamma_amp_hz=2.0)


def planted_by_class(pedestal: Mapping[str, Any], k_max: int) -> dict[str, np.ndarray]:
    """Median over the orders ``<= k_max`` of each line class
    (``groups.ORDER_GROUPS``) of the planted ``sigma2_amp`` / ``gamma_amp_hz``
    (per-order arrays of a payload pedestal); ``nan`` for a class without orders."""
    out = {}
    for key in ("sigma2_amp", "gamma_amp_hz"):
        a = np.asarray(pedestal[key], dtype=np.float64)[: int(k_max)]
        k = np.arange(1, a.size + 1)
        out[key] = np.array(
            [np.median(a[(k >= lo) & (k <= hi)]) if ((k >= lo) & (k <= hi)).any() else np.nan
             for lo, hi in GR.ORDER_GROUPS]
        )  # fmt: skip
    return out


def p1e_amplitude(
    fitted: Mapping[str, Any], planted: Mapping[str, Any], *, classes: Sequence[int] | None = None
) -> dict[str, Any]:
    """Fitted against planted ``sigma2_amp`` / ``gamma_amp_hz`` per line class:
    the ratio and whether it lies within :data:`P1E_FACTORS` (both ways).
    ``classes`` restricts the verdict (e.g. to the classes with visible lines)."""
    rows: dict[str, Any] = {}
    ok = True
    for key, fac in P1E_FACTORS.items():
        f = np.asarray(fitted[key], dtype=np.float64)
        p = np.asarray(planted[key], dtype=np.float64)
        r = f / p
        idx = range(r.size) if classes is None else classes
        inside = [bool(np.isfinite(r[i]) and 1.0 / fac <= r[i] <= fac) for i in idx]
        ok &= bool(inside) and all(inside)
        rows[key] = dict(fitted=f.tolist(), planted=p.tolist(), ratio=r.tolist(), within=inside)
    return {"pass": ok, **rows}
