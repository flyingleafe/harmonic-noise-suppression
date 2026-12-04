"""Joint physical response, effective window precision, and honest allocation."""

from __future__ import annotations

import json

import numpy as np
import torch

from experiments.likelihood_revision import polar_posterior as PP


def _forward(variances: np.ndarray, window: int, *, sums_only: bool = False) -> np.ndarray:
    a, p = variances.T
    total = a + p
    radius = (0.7 + 0.05 * window) * total + 0.23 * np.roll(total, 1)
    if sums_only:
        values = (radius, 0.65 * total + 0.13 * np.roll(total, 2), total, 0.9 * radius)
    else:
        values = (
            radius + 0.15 * a * p,
            (0.8 + 0.06 * window) * p + 0.20 * a + 0.23 * a * p + 0.12 * np.roll(a, 1),
            0.55 * p + 0.18 * np.roll(p, 2),
            0.45 * p + 0.08 * a - 0.12 * a * p + 0.07 * np.roll(total, 1),
        )
    return np.stack(values, axis=-1) + np.arange(12).reshape(3, 4) / 7 + 0.2 * window


def _case(truth: np.ndarray, *, sums_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    cal = np.array(
        [
            [_forward(point, window, sums_only=sums_only) for point in PP.design_points()]
            for window in range(8)
        ]
    )
    cal = cal[:, :, None, :, :] + np.array([-0.003, 0.0, 0.003])[None, None, :, None, None]
    obs = np.stack([_forward(truth, w, sums_only=sums_only) + (-1) ** w * 0.001 for w in range(8)])
    return cal, obs


def test_design_order_and_bilinear_cross_class_response() -> None:
    a_grid, p_grid = (0.002, 0.06, 0.30), (0.002, 0.06, 0.35, 3.0)
    reference = np.full((3, 2), 0.06)
    expected = [reference]
    for g in range(3):
        for a in a_grid:
            for p in p_grid:
                if (a, p) != (0.06, 0.06):
                    row = reference.copy()
                    row[g] = (a, p)
                    expected.append(row)
    np.testing.assert_array_equal(PP.design_points(), expected)

    # Probe the interior of all three PM cells, not just the sampled knots.
    point = np.array([[0.013, 0.026], [0.113, 0.23], [0.21, 0.51]])
    cal, obs = _case(point)
    panel = PP._panel(cal, obs, (0, 1, 2, 3))
    assert panel is not None
    physical = torch.from_numpy(point).requires_grad_()
    prediction = panel.reference + PP._response(panel.surface, physical).detach().numpy()
    expected_prediction = np.stack([_forward(point, w).ravel() for w in range(8)])
    np.testing.assert_allclose(prediction, expected_prediction, atol=5e-15, rtol=0)

    # The group-1 radial moment changes with group-0 AM on every window.
    grad = torch.autograd.grad(PP._response(panel.surface, physical)[:, 4].sum(), physical)[0]
    np.testing.assert_allclose(grad[0, 0], 8 * 0.23, atol=3e-13)


def test_distinct_axes_recover_allocation_with_compatible_starts() -> None:
    truth = np.array([[0.028, 0.082], [0.092, 0.035], [0.047, 0.125]])
    cal, obs = _case(truth)
    snapshots = {}
    result = PP.fit_windows(cal, obs, on_snapshot=snapshots.__setitem__)
    assert list(snapshots) == list(range(5, 601, 5))
    early = snapshots[5]
    assert early["default"]["start_compatible"] == [False] * 3
    assert early["default"]["a"] != result["default"]["a"]
    assert "halves" not in early and "posterior_integration" not in early
    for key in ("default", "information", "starts", "prior_sensitivity"):
        assert snapshots[600][key] == result[key]
    fit = result["default"]
    np.testing.assert_allclose(np.column_stack((fit["a"], fit["p"])), truth, atol=0.004, rtol=0)
    np.testing.assert_allclose(fit["fraction"], truth[:, 0] / truth.sum(axis=1), atol=0.025)
    assert fit["n_windows"] == [8, 8, 8]
    assert fit["usable_features"] == [[0, 1, 2, 3]] * 3
    assert fit["informed"] == result["starts"]["comparison"]["compatible"] == [True] * 3
    assert all(value >= 0.5 for value in result["information"]["log_ratio_contraction"])
    sensitivity = result["prior_sensitivity"]
    fractions = [
        fit["fraction"],
        sensitivity["am_low"]["fraction"],
        sensitivity["am_high"]["fraction"],
    ]
    np.testing.assert_array_equal(sensitivity["max_fraction_shift"], np.ptp(fractions, axis=0))
    assert result["halves"]["status"] == "scored"
    assert result["halves"]["even"]["n_windows"] == result["halves"]["odd"]["n_windows"] == [4] * 3
    assert max(result["halves"]["comparison"]["fraction_spread"]) < 0.1
    assert fit["Jdata"] >= 0 and fit["Jprior"] > 0
    json.dumps(result, allow_nan=False)


def test_sum_only_is_insensitive_to_share_even_when_total_is_sharp() -> None:
    truth = np.array([[0.02, 0.08], [0.07, 0.03], [0.09, 0.01]])
    cal, obs = _case(truth, sums_only=True)
    result = PP.fit_windows(cal, obs, diagnostics=False)
    np.testing.assert_allclose(result["default"]["total"], 0.10, atol=0.001)
    assert result["default"]["informed"] == [False] * 3
    np.testing.assert_allclose(result["information"]["log_ratio_local_variance"], 4.5, atol=0.02)

    panel = PP._panel(cal, obs, (0, 1, 2, 3))
    assert panel is not None
    fitted = torch.tensor(np.column_stack((result["default"]["a"], result["default"]["p"])))
    response = PP._response(panel.mean_surface_white, fitted)
    # Move 20% of the first total into AM: unchanged score. Increase the total
    # by that same amount: a large displacement in whitened summary units.
    exchange = torch.zeros_like(fitted)
    exchange[0] = torch.tensor([0.02, -0.02], dtype=fitted.dtype)
    assert (
        torch.linalg.vector_norm(
            PP._response(panel.mean_surface_white, fitted + exchange) - response
        )
        < 1e-8
    )
    assert (
        torch.linalg.vector_norm(
            PP._response(panel.mean_surface_white, fitted + exchange.abs()) - response
        )
        > 10
    )


def test_mask_floor_and_effective_count_use_whole_windows() -> None:
    cal, obs = _case(np.full((3, 2), 0.06))
    obs[:, 2, :] = np.nan
    cal[2, 11, 2, 1, 3] = np.inf  # one unusable replicate drops a whole feature
    cal[:, :, :, 0, 2] = 0.5
    obs[:, 0, 2] = 0.5  # exact-zero empirical and reference variances
    result = PP.fit_windows(cal, obs, diagnostics=False)
    assert result["default"]["n_windows"] == [8, 8, None]
    assert result["default"]["usable_features"] == [[0, 1, 3], [0, 1, 2], None]
    assert result["default"]["a"][2] is result["default"]["informed"][2] is None
    prediction = result["posterior_prediction"]
    floor = (1 + 1 / 3) * 0.003**2
    np.testing.assert_allclose(prediction["reference_floor_variance"][0][0], floor)
    np.testing.assert_allclose(prediction["window_sd"][0][0], np.sqrt(floor))
    np.testing.assert_allclose(prediction["mean_sd"][0][0], np.sqrt(floor / 8))

    radial = PP.fit_windows(cal, obs, features=(0,), diagnostics=False)["default"]
    assert radial["usable_features"] == [[0], [0], None]
    assert radial["informed"] == [False, False, None]
    empty = PP.fit_windows(cal, np.full_like(obs, np.nan))
    assert empty["status"] == "no_data"
    assert empty["default"]["a"] == empty["default"]["informed"] == [None] * 3
    json.dumps(empty, allow_nan=False)


def test_flat_likelihood_preserves_actual_truncated_prior() -> None:
    cal, obs = _case(np.full((3, 2), 0.06))
    cal[:] = cal[:, :1].copy()  # keep reference seed noise, remove all signal
    panel = PP._panel(cal, obs, (0, 1, 2, 3))
    assert panel is not None
    integration = PP._integrate(panel, [[0, 1, 2, 3], [0, 1, 2, 3], None])
    assert integration["ess"] == [2**15, 2**15]
    assert integration["groups"][2] is None
    for group in integration["groups"][:2]:
        assert group["status"] == "usable"
        assert group["prior"] == group["posterior"]
        assert group["prior"]["p_am_majority"] < 0.49  # smaller AM upper bound
    json.dumps(integration, allow_nan=False)
