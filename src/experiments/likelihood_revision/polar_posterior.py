"""Conditional generalized Gaussian posterior over six modulation variances.

The simulator calibrates an additive, piecewise-bilinear summary response on
fixed support windows. Only windows count as independent records. The Gaussian
score and its local information describe these summaries, not raw audio.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .matched_modulation import CLASSES

A_GRID = (0.002, 0.06, 0.30)
P_GRID = (0.002, 0.06, 0.35, 3.0)
_FEATURE_NAMES = ("cluster_lag1", "phase_lag1", "phase_lag4", "closure_lag1")
_REFERENCE = (0.06, 0.06)
_NEUTRAL = (0.05, 0.05)
_PRIOR_SD = 1.5
_SHRINKAGE = 0.5
_EDGE = 0.01
_STEPS = 600
_LR0, _LR1 = 0.04, 0.004
_G, _F = len(CLASSES), len(_FEATURE_NAMES)
_N_SEEDS = 3
_QUANTILES = (0.05, 0.50, 0.95)
_SOBOL_LOG2 = 15
_SOBOL_SEEDS = (983, 6173)
_MIN_ESS = 100
_MAX_MEDIAN_GAP = 0.05

# Row 0 is the shared reference. Every remaining row perturbs just one class.
_PERTURBATIONS = tuple(
    (g, i, j)
    for g in range(_G)
    for i, a in enumerate(A_GRID)
    for j, p in enumerate(P_GRID)
    if (a, p) != _REFERENCE
)
_GRID_ROWS = np.zeros((_G, len(A_GRID), len(P_GRID)), dtype=int)
for _row, _corner in enumerate(_PERTURBATIONS, 1):
    _GRID_ROWS[_corner] = _row

_A = torch.tensor(A_GRID, dtype=torch.float64)
_P = torch.tensor(P_GRID, dtype=torch.float64)
_GROUP = torch.arange(_G)
_LOG_LOW = torch.stack((_A[0], _P[0])).log()
_LOG_SPAN = torch.stack((_A[-1], _P[-1])).log() - _LOG_LOW


def design_points() -> np.ndarray:
    """Physical (AM variance, PM variance) pairs, shape (34, class, 2)."""
    points = np.broadcast_to(_REFERENCE, (1 + len(_PERTURBATIONS), _G, 2)).copy()
    for row, (g, i, j) in enumerate(_PERTURBATIONS, 1):
        points[row, g] = A_GRID[i], P_GRID[j]
    return points


def _response(surface: Tensor, variances: Tensor) -> Tensor:
    """Sum class-perturbation deltas; interpolate in physical, not log, units.

    A mean surface can be evaluated at a batch of parameter settings; a stack
    of window-specific surfaces can be evaluated together at one setting.
    """
    a, p = variances.unbind(dim=-1)
    i = (a[..., None] >= _A[1:-1]).sum(dim=-1)
    j = (p[..., None] >= _P[1:-1]).sum(dim=-1)
    u = ((a - _A[i]) / (_A[i + 1] - _A[i])).clamp(0, 1)[..., None]
    v = ((p - _P[j]) / (_P[j + 1] - _P[j])).clamp(0, 1)[..., None]
    lo = torch.lerp(surface[..., _GROUP, i, j, :], surface[..., _GROUP, i + 1, j, :], u)
    hi = torch.lerp(surface[..., _GROUP, i, j + 1, :], surface[..., _GROUP, i + 1, j + 1, :], u)
    return torch.lerp(lo, hi, v).sum(dim=-2)


@dataclass(frozen=True)
class _Panel:
    indices: np.ndarray
    observed: np.ndarray
    reference: np.ndarray
    surface: Tensor
    mean_surface_white: Tensor
    target_white: Tensor
    window_sd: np.ndarray
    mean_sd: np.ndarray
    reference_floor: np.ndarray


def _center(records: np.ndarray, axis: int) -> np.ndarray:
    # Subtract one record first so identical nonzero records center to exact 0.
    shifted = records - np.take(records, [0], axis=axis)
    return shifted - shifted.mean(axis=axis, keepdims=True)


def _panel(cal: np.ndarray, obs: np.ndarray, features: tuple[int, ...]) -> _Panel | None:
    windows = len(obs)
    if windows == 0:
        return None
    use_feature = np.isin(np.arange(_F), features)
    complete = np.isfinite(obs).all(axis=0) & np.isfinite(cal).all(axis=(0, 1, 2)) & use_feature
    indices = np.flatnonzero(complete)
    if indices.size == 0:
        return None
    obs = obs.reshape(windows, _G * _F)[:, indices]
    cal = cal.reshape(windows, len(_PERTURBATIONS) + 1, _N_SEEDS, _G * _F)[..., indices]
    cal_mean = cal.mean(axis=2)
    reference = cal_mean[:, 0, :]
    relative = obs - reference

    # Pool within-window sample variances of independent reference seeds; the
    # observation contributes one draw and its calibration baseline a mean of 3.
    seed_centered = _center(cal[:, 0, :, :], axis=1)
    floor = (1 + 1 / _N_SEEDS) * (seed_centered**2).sum(axis=1).mean(axis=0) / (_N_SEEDS - 1)
    residual_centered = _center(relative, axis=0)
    empirical_sd = np.linalg.norm(residual_centered, axis=0) / math.sqrt(max(windows - 1, 1))
    window_sd = np.maximum(empirical_sd, np.sqrt(floor))
    positive = np.isfinite(window_sd) & (window_sd > 0)
    if not positive.any():
        return None

    indices = indices[positive]
    window_sd = window_sd[positive]
    sd = empirical_sd[positive]
    scaled = np.zeros((windows, len(indices)))
    np.divide(residual_centered[:, positive], sd, out=scaled, where=sd > 0)
    corr = (scaled.T @ scaled) / max(windows - 1, 1)
    # A feature with zero empirical SD but positive simulator floor has no
    # estimated correlation with the other features.
    np.fill_diagonal(corr, 1.0)
    corr *= 1 - _SHRINKAGE
    corr += _SHRINKAGE * np.eye(len(indices))

    mean_sd = window_sd / math.sqrt(windows)
    whitener = np.linalg.solve(np.linalg.cholesky(corr), np.diag(1 / mean_sd))
    reference = reference[:, positive]
    surface = cal_mean[:, _GRID_ROWS, :][..., positive] - reference[:, None, None, None, :]
    return _Panel(
        indices,
        obs[:, positive],
        reference,
        torch.from_numpy(surface),
        torch.from_numpy(surface.mean(axis=0) @ whitener.T),
        torch.from_numpy(whitener @ relative[:, positive].mean(axis=0)),
        window_sd,
        mean_sd,
        floor[positive],
    )


def _adam(
    panel: _Panel,
    starts: tuple,
    priors: tuple,
    *,
    snapshot: Callable[[int, Tensor, np.ndarray, np.ndarray], None] | None = None,
    snapshot_every: int = 5,
) -> tuple[Tensor, np.ndarray, np.ndarray]:
    start = torch.tensor(starts, dtype=torch.float64).log()
    log_m = torch.tensor(priors, dtype=torch.float64).log()[:, None, :]
    logits = torch.logit((start - _LOG_LOW) / _LOG_SPAN)[:, None, :]
    logits = logits.repeat(1, _G, 1).requires_grad_()
    optimizer = torch.optim.Adam([logits], lr=_LR0)

    def objective() -> tuple[Tensor, Tensor, Tensor]:
        log_v = _LOG_LOW + _LOG_SPAN * logits.sigmoid()
        resid = panel.target_white - _response(panel.mean_surface_white, log_v.exp())
        jdata = 0.5 * resid.square().sum(dim=-1)
        jprior = 0.5 * ((log_v - log_m) / _PRIOR_SD).square().sum(dim=(-2, -1))
        return log_v, jdata, jprior

    for step in range(_STEPS):
        optimizer.param_groups[0]["lr"] = _LR1 + 0.5 * (_LR0 - _LR1) * (
            1 + math.cos(math.pi * step / (_STEPS - 1))
        )
        optimizer.zero_grad(set_to_none=True)
        _, jdata, jprior = objective()
        (jdata + jprior).sum().backward()
        optimizer.step()
        done = step + 1
        if snapshot is not None and done < _STEPS and done % snapshot_every == 0:
            with torch.no_grad():
                log_v, jdata, jprior = objective()
            snapshot(done, log_v, jdata.numpy(), jprior.numpy())
    with torch.no_grad():
        log_v, jdata, jprior = objective()
    return log_v, jdata.numpy(), jprior.numpy()


def _local_information(panel: _Panel, log_v: Tensor) -> tuple[np.ndarray, np.ndarray]:
    # Work in log-variance space, including the directions not seen by data.
    # SVD preserves those null directions even if the total is tightly known.
    jac = (
        torch.autograd.functional.jacobian(
            lambda x: _response(panel.mean_surface_white, x.exp()), log_v
        )
        .numpy()
        .reshape(-1, 2 * _G)
    )
    _, singular, basis = np.linalg.svd(jac, full_matrices=True)
    singular = np.pad(singular, (0, 2 * _G - len(singular)))
    paired = basis[:, ::2] - basis[:, 1::2]
    var = np.sum(paired**2 / (singular[:, None] ** 2 + 1 / _PRIOR_SD**2), axis=0)
    contraction = np.clip(1 - var / (2 * _PRIOR_SD**2), 0, 1)
    return var, contraction


def _class_values(values, usable: list[list[int] | None]) -> list:
    return [value if own else None for value, own in zip(values, usable, strict=True)]


def _feature_values(values: np.ndarray, indices: np.ndarray) -> list[list[float | None]]:
    full = np.full((_G, _F), None, dtype=object)
    full.flat[indices] = values.tolist()
    return full.tolist()


def _summary(
    log_v: Tensor, jdata: float, jprior: float, usable: list[list[int] | None], windows: int
) -> dict[str, Any]:
    a, p = log_v.exp().numpy().T
    unit = (log_v - _LOG_LOW) / _LOG_SPAN
    distance = torch.minimum(unit, 1 - unit).numpy()
    return dict(
        a=_class_values(a.tolist(), usable),
        p=_class_values(p.tolist(), usable),
        fraction=_class_values((a / (a + p)).tolist(), usable),
        total=_class_values((a + p).tolist(), usable),
        distance_to_bound_log_fraction=_class_values(distance.tolist(), usable),
        at_edge=_class_values((distance <= _EDGE).any(axis=1).tolist(), usable),
        n_windows=_class_values([windows] * _G, usable),
        usable_features=usable,
        Jdata=float(jdata),
        Jprior=float(jprior),
    )


def _comparison(*fits: dict) -> dict[str, list]:
    result: dict[str, list] = {"fraction_spread": [], "am_ratio": [], "pm_ratio": []}
    for g in range(_G):
        for output, key in (("fraction_spread", "fraction"), ("am_ratio", "a"), ("pm_ratio", "p")):
            values = [fit[key][g] for fit in fits]
            spread = None
            if all(value is not None for value in values):
                spread = (
                    max(values) - min(values) if key == "fraction" else max(values) / min(values)
                )
            result[output].append(spread)
    return result


def _posterior_prediction(panel: _Panel, log_v: Tensor) -> dict[str, list]:
    predicted = panel.reference + _response(panel.surface, log_v.exp()).numpy()
    residual = panel.observed - predicted
    mean_residual = residual.mean(axis=0)
    values = dict(
        observed_mean=panel.observed.mean(axis=0),
        predicted_mean=predicted.mean(axis=0),
        mean_residual=mean_residual,
        residual_chi=mean_residual / panel.mean_sd,
        window_residual_rms_sd=np.sqrt(np.mean((residual / panel.window_sd) ** 2, axis=0)),
        window_sd=panel.window_sd,
        mean_sd=panel.mean_sd,
        reference_floor_variance=panel.reference_floor,
    )
    return {key: _feature_values(value, panel.indices) for key, value in values.items()}


def _quantiles(values: np.ndarray, weights: np.ndarray, levels: tuple[float, ...]) -> list[float]:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    indices = np.searchsorted(cumulative, np.asarray(levels) * cumulative[-1])
    return values[order[indices]].tolist()


def _quadrature_summary(fraction: np.ndarray, total: np.ndarray, weights: np.ndarray) -> dict:
    return dict(
        fraction_quantiles=_quantiles(fraction, weights, _QUANTILES),
        total_quantiles=_quantiles(total, weights, _QUANTILES),
        p_am_majority=float(weights[fraction > 0.5].sum() / weights.sum()),
    )


@torch.no_grad()
def _integrate(panel: _Panel, usable: list[list[int] | None]) -> dict[str, Any]:
    """Importance quadrature from the actual bounded neutral log prior.

    The AM and PM bounds differ, so the truncated prior on fraction is not
    exactly symmetric. All weights use the same frozen mean summary score.
    """
    center = torch.tensor(_NEUTRAL, dtype=torch.float64).log()
    cdf_lo = torch.special.ndtr((_LOG_LOW - center) / _PRIOR_SD)
    cdf_hi = torch.special.ndtr((_LOG_LOW + _LOG_SPAN - center) / _PRIOR_SD)
    physical, log_weights = [], []
    for seed in _SOBOL_SEEDS:
        engine = torch.quasirandom.SobolEngine(dimension=2 * _G, scramble=True, seed=seed)
        u = engine.draw_base2(_SOBOL_LOG2, dtype=torch.float64).reshape(-1, _G, 2)
        v = (center + _PRIOR_SD * torch.special.ndtri(torch.lerp(cdf_lo, cdf_hi, u))).exp()
        resid = panel.target_white - _response(panel.mean_surface_white, v)
        physical.append(v.numpy())
        log_weights.append((-0.5 * resid.square().sum(dim=-1)).numpy())

    log_w = np.stack(log_weights)
    w = np.exp(log_w - log_w.max(axis=1, keepdims=True))
    ess = w.sum(axis=1) ** 2 / (w**2).sum(axis=1)
    pooled_weights = np.exp(log_w.ravel() - log_w.max())
    uniform = np.ones_like(pooled_weights)
    physical_v = np.stack(physical)
    total = physical_v.sum(axis=-1)
    fraction = physical_v[..., 0] / total
    groups = []
    for g, own in enumerate(usable):
        if not own:
            groups.append(None)
            continue
        fractions = fraction[..., g]
        totals = total[..., g].ravel()
        medians = [_quantiles(f, ww, (0.5,))[0] for f, ww in zip(fractions, w, strict=True)]
        gap = abs(medians[0] - medians[1])
        reliable = (ess >= _MIN_ESS).all() and gap <= _MAX_MEDIAN_GAP
        prior = _quadrature_summary(fractions.ravel(), totals, uniform)
        posterior = (
            _quadrature_summary(fractions.ravel(), totals, pooled_weights) if reliable else None
        )
        groups.append(
            dict(
                status="usable" if reliable else "unresolved",
                prior=prior,
                posterior=posterior,
                scramble_median_fraction=medians,
                median_fraction_difference=gap,
            )
        )
    return dict(ess=ess.tolist(), quantile_levels=list(_QUANTILES), groups=groups)


def _halves(cal: np.ndarray, obs: np.ndarray, features: tuple[int, ...]) -> dict[str, Any]:
    if len(obs) < 4:  # At least two independent records per half.
        return dict(status="too_few_windows", even=None, odd=None, comparison=None)
    even = fit_windows(cal[::2], obs[::2], features=features, diagnostics=False)["default"]
    odd = fit_windows(cal[1::2], obs[1::2], features=features, diagnostics=False)["default"]
    comparison = _comparison(even, odd)
    status = (
        "scored"
        if any(x is not None for x in comparison["fraction_spread"])
        else "no_common_coverage"
    )
    return dict(status=status, even=even, odd=odd, comparison=comparison)


def _fit_state(
    panel: _Panel,
    log_v: Tensor,
    jd: np.ndarray,
    jp: np.ndarray,
    usable: list[list[int] | None],
    windows: int,
) -> dict[str, Any]:
    """Evaluate all optimization-dependent gates on one shared Adam iterate."""
    fits = [_summary(v, d, p, usable, windows) for v, d, p in zip(log_v, jd, jp, strict=True)]
    central = fits[0]
    var, contraction = _local_information(panel, log_v[0])
    result: dict[str, Any] = dict(
        status="fit",
        default=central,
        information=dict(
            prior_only_log_ratio_variance=2 * _PRIOR_SD**2,
            log_ratio_local_variance=_class_values(var.tolist(), usable),
            log_ratio_contraction=_class_values(contraction.tolist(), usable),
            correlation_shrinkage=_SHRINKAGE,
        ),
    )
    max_shift: list[float | None] = [None] * _G
    if len(fits) == 5:
        _, start_lo, start_hi, prior_lo, prior_hi = fits
        start_comparison = _comparison(central, start_lo, start_hi)
        compatible = [
            bool(spread <= 0.10 and am_ratio <= 1.5 and pm_ratio <= 1.5)
            if spread is not None
            else None
            for spread, am_ratio, pm_ratio in zip(*start_comparison.values(), strict=True)
        ]
        start_comparison["compatible"] = compatible
        central["start_compatible"] = compatible
        shifts = {
            label: [
                fit["fraction"][g] - central["fraction"][g] if usable[g] else None
                for g in range(_G)
            ]
            for label, fit in (("am_low", prior_lo), ("am_high", prior_hi))
        }
        max_shift = _comparison(central, prior_lo, prior_hi)["fraction_spread"]
        result.update(
            starts=dict(am_low=start_lo, am_high=start_hi, comparison=start_comparison),
            prior_sensitivity=dict(
                am_low=prior_lo,
                am_high=prior_hi,
                fraction_shift=shifts,
                max_fraction_shift=max_shift,
            ),
        )

    informed: list[bool | None] = [None] * _G
    for g, own in enumerate(usable):
        if not own:
            continue
        has_axes = 0 in own and any(feature != 0 for feature in own)
        shift = max_shift[g]
        if not has_axes or contraction[g] < 0.5 or central["at_edge"][g]:
            informed[g] = False
        elif shift is not None:
            informed[g] = shift <= 0.20
        # Otherwise the prior sensitivity gate was not evaluated.
    central["informed"] = informed
    return result


def fit_windows(
    cal: np.ndarray,
    obs: np.ndarray,
    *,
    features: tuple[int, ...] = (0, 1, 2, 3),
    diagnostics: bool = True,
    quadrature: bool = True,
    on_snapshot: Callable[[int, dict[str, Any]], None] | None = None,
    snapshot_every: int = 5,
) -> dict[str, Any]:
    """Fit only the supplied summary records; there is no planted truth input.

    ``cal`` is (windows, design rows, 3 common-render seeds, classes, features);
    ``obs`` is (windows, classes, features). NaN or inf drops the entire
    feature across included windows; there is no pairwise or zero filling.
    ``diagnostics=False`` omits the auxiliary fits, not the fixed Adam schedule.
    Full fits include numerical integration under the bounded neutral prior;
    an unresolved integration is not a narrow or calibrated interval.
    ``quadrature=False`` skips just Sobol integration. ``on_snapshot`` receives
    the step and stock fit gates after every ``snapshot_every`` Adam updates,
    plus the terminal step if the interval divides it. It is called only when
    there is a data panel; no prediction, quadrature or half fits are computed
    for snapshot readouts.
    """
    cal = np.asarray(cal, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    windows = len(obs)
    if obs.shape != (windows, _G, _F) or cal.shape != (
        windows,
        1 + len(_PERTURBATIONS),
        _N_SEEDS,
        _G,
        _F,
    ):
        raise ValueError("expected cal (W, 34, 3, 3, 4) and obs (W, 3, 4)")
    if any(feature not in range(_F) for feature in features):
        raise ValueError("feature indices must be in 0..3")

    if on_snapshot is not None and snapshot_every < 1:
        raise ValueError("snapshot_every must be positive")
    result: dict[str, Any] = dict(
        status="no_data",
        n_windows=windows,
        feature_names=list(_FEATURE_NAMES),
        information=None,
        posterior_prediction=None,
    )
    integrate = quadrature and diagnostics and set(features) == set(range(_F))
    if integrate:
        result["posterior_integration"] = None
    panel = _panel(cal, obs, features)
    if panel is None:
        default: dict[str, Any] = dict(Jdata=None, Jprior=None)
        for key in (
            "a",
            "p",
            "fraction",
            "total",
            "informed",
            "n_windows",
            "usable_features",
            "distance_to_bound_log_fraction",
            "at_edge",
        ):
            default[key] = [None] * _G
        if diagnostics:
            default["start_compatible"] = [None] * _G
            result.update(starts=None, prior_sensitivity=None, halves=_halves(cal, obs, features))
        result["default"] = default
        return result

    usable: list[list[int] | None] = [
        (panel.indices[panel.indices // _F == g] % _F).tolist() or None for g in range(_G)
    ]
    starts = (_NEUTRAL, (0.01, 0.18), (0.18, 0.01), _NEUTRAL, _NEUTRAL)
    priors = (_NEUTRAL, _NEUTRAL, _NEUTRAL, (0.025, 0.10), (0.10, 0.025))
    n = 5 if diagnostics else 1

    def snapshot(step: int, log_v: Tensor, jd: np.ndarray, jp: np.ndarray) -> None:
        if on_snapshot is not None:
            on_snapshot(step, _fit_state(panel, log_v, jd, jp, usable, windows))

    log_v, jd, jp = _adam(
        panel,
        starts[:n],
        priors[:n],
        snapshot=snapshot if on_snapshot is not None else None,
        snapshot_every=snapshot_every,
    )
    state = _fit_state(panel, log_v, jd, jp, usable, windows)
    if on_snapshot is not None and _STEPS % snapshot_every == 0:
        on_snapshot(_STEPS, state)
    result.update(state, posterior_prediction=_posterior_prediction(panel, log_v[0]))
    if integrate:
        result["posterior_integration"] = _integrate(panel, usable)
    if diagnostics:
        result["halves"] = _halves(cal, obs, features)
    return result
