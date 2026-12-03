"""``scripts/lr_profile_prior_response.py`` (amendment 29) against an independent
small quadratic: data + the original hierarchy solved jointly in ``(x, pbar,
c_free)`` with one level and one nuisance coordinate held on their face, and
re-optimised under finite centre changes and block-score perturbations."""

from __future__ import annotations

import lr_profile_prior_response as PPR
import numpy as np

ROTORS, ORDERS, NUISANCE = 3, 5, 4  # rotors != orders: a ravel swap changes every result
SD_CENTRE, SD_ROTOR, SD_LINE = 1.7, 0.9, 2.3
N = ROTORS * ORDERS + NUISANCE
NZ = N + ORDERS + ROTORS - 1
ACTIVE = np.array([2, ROTORS * ORDERS + 1])  # p_a[0, 2] and one nuisance coordinate
FREE = np.ones(N, dtype=bool)
FREE[ACTIVE] = False
E = PPR.replicator(N, ROTORS, ORDERS)


def _world(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(N, N))
    return dict(A=q @ q.T / N + 0.5 * np.eye(N), x0=3.0 * rng.normal(size=N),
                mu=4.0 * rng.normal(size=ORDERS), xa=rng.normal(size=ACTIVE.size))  # fmt: skip


def _joint_hessian(w: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``(G, M_centre)``: data + hierarchy as residual rows in ``z = (x, pbar, c_free)``,
    ``c_R = -sum c_free``."""
    t = np.vstack([np.eye(ROTORS - 1), -np.ones((1, ROTORS - 1))])
    mc = np.zeros((ORDERS, NZ))
    mc[:, N : N + ORDERS] = np.eye(ORDERS)
    mr = np.zeros((ROTORS, NZ))
    mr[:, N + ORDERS :] = t
    ml = np.zeros((ROTORS * ORDERS, NZ))
    for r in range(ROTORS):
        for k in range(ORDERS):
            i = r * ORDERS + k
            ml[i, i], ml[i, N + k] = 1.0, -1.0
            ml[i, N + ORDERS :] = -t[r]
    g = mc.T @ mc / SD_CENTRE**2 + mr.T @ mr / SD_ROTOR**2 + ml.T @ ml / SD_LINE**2
    g[:N, :N] += w["A"]
    return g, mc


def _solve(w: dict[str, np.ndarray], mu: np.ndarray, lin: np.ndarray | None = None) -> np.ndarray:
    """Joint minimiser (objective + ``lin^T x``) with ``ACTIVE`` fixed."""
    g, mc = _joint_hessian(w)
    b = mc.T @ mu / SD_CENTRE**2
    b[:N] += w["A"] @ w["x0"] - (0.0 if lin is None else lin)
    z = np.zeros(NZ)
    z[ACTIVE] = w["xa"]
    fr = np.setdiff1d(np.arange(NZ), ACTIVE)
    z[fr] = np.linalg.solve(g[np.ix_(fr, fr)], b[fr] - g[np.ix_(fr, ACTIVE)] @ z[ACTIVE])
    return z


def _profiled_hessian(w: dict[str, np.ndarray]) -> np.ndarray:
    """Reduced-objective Hessian in ``x``: Schur complement of the joint one."""
    g, _ = _joint_hessian(w)
    return g[:N, :N] - g[:N, N:] @ np.linalg.solve(g[N:, N:], g[N:, :N])


def _local(
    w: dict[str, np.ndarray],
    e: np.ndarray = E,
    free: np.ndarray = FREE,
    v: np.ndarray | None = None,
) -> tuple[dict, np.ndarray]:
    hinv = np.linalg.inv(_profiled_hessian(w)[np.ix_(free, free)])
    v = np.zeros_like(hinv) if v is None else v
    x = _solve(w, w["mu"])[:N]
    return PPR.local_profile(w["mu"], x, e, free, hinv, v, SD_CENTRE, SD_LINE), hinv


def _pbar(z: np.ndarray) -> np.ndarray:
    return z[N : N + ORDERS]


def test_profile_and_response_match_finite_reoptimisation() -> None:
    w = _world(1)
    prof, _ = _local(w)
    np.testing.assert_allclose(prof["pbar"], _pbar(_solve(w, w["mu"])), rtol=0, atol=1e-10)
    h, s_fd = 0.75, np.empty((ORDERS, ORDERS))
    for j in range(ORDERS):
        dm = np.zeros(ORDERS)
        dm[j] = h
        s_fd[:, j] = (_pbar(_solve(w, w["mu"] + dm)) - _pbar(_solve(w, w["mu"] - dm))) / (2 * h)
    np.testing.assert_allclose(prof["s"], s_fd, rtol=0, atol=1e-9)
    dmu = np.random.default_rng(5).normal(size=ORDERS)
    dx = _solve(w, w["mu"] + dmu)[:N] - _solve(w, w["mu"])[:N]
    np.testing.assert_allclose(prof["step"] @ dmu, dx[FREE], rtol=0, atol=1e-9)
    # a wrong face (held level treated as free) and a rotor/order ravel swap are caught
    wrong_face, _ = _local(w, free=np.ones(N, dtype=bool))
    assert np.abs(wrong_face["s"] - s_fd).max() > 1e-4
    swap = np.zeros((N, ORDERS))
    for r in range(ROTORS):
        swap[np.arange(ORDERS) * ROTORS + r, np.arange(ORDERS)] = 1.0
    swapped, _ = _local(w, e=swap)
    assert np.abs(swapped["s"] - s_fd).max() > 1e-4
    assert np.abs(swapped["pbar"] - prof["pbar"]).max() > 1e-3


def test_covariance_matches_block_influence() -> None:
    w, b = _world(2), 7
    scores = np.random.default_rng(3).normal(size=(b, N))
    centred = scores[:, FREE] - scores[:, FREE].mean(axis=0)
    _, hinv = _local(w)
    prof, _ = _local(w, v=hinv @ (b / (b - 1) * centred.T @ centred) @ hinv)
    eps, base = 0.3, _pbar(_solve(w, w["mu"]))
    infl = np.stack([(_pbar(_solve(w, w["mu"], eps * s)) - base) / eps for s in scores])
    u = infl - infl.mean(axis=0)
    np.testing.assert_allclose(prof["cov"], b / (b - 1) * u.T @ u, rtol=1e-8, atol=1e-12)


def test_midpoint_discrepancy_is_exact_for_quadratics() -> None:
    w18, w22 = _world(4), _world(6)
    (p18, _), (p22, _) = _local(w18), _local(w22)
    d = p22["pbar"] - p18["pbar"]
    mid = 0.5 * (w18["mu"] + w22["mu"])
    refit = _pbar(_solve(w22, mid)) - _pbar(_solve(w18, mid))
    predicted = PPR.midpoint(d, p18["s"], p22["s"], w22["mu"] - w18["mu"])
    np.testing.assert_allclose(predicted, refit, rtol=0, atol=1e-9)


def test_face_check_flags_box_exit_and_multiplier_flip() -> None:
    arr = dict(x=np.array([0.0, 1.0]), lo=np.array([0.0, -np.inf]), hi=np.array([np.inf, 1.05]),
               g=np.array([0.1, 0.0]), H=np.array([[1.0, -2.0], [-2.0, 3.0]]),
               free=np.array([False, True]))  # fmt: skip
    out = PPR.face_check(arr, np.array([0.1]), np.array(["a", "b"]))
    assert out["n_leaving_box"] == 1 and out["n_multiplier_flips"] == 1
    assert out["per_group"]["a"]["n_multiplier_flips"] == 1
