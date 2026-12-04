"""Observed curvature of a bounded ``QSLpw`` endpoint (amendment 20 of
``docs/experiments/likelihood-revision.md``): is a passing bounded fit a local
minimum on its free coordinates, and what are the time-block sandwich errors
of its regular free coordinates?

Pure array code on two callables of the reduced coordinates ``x`` (natural
units, box ``[lo, hi]``): ``grad(x)`` the analytic gradient of the observed
objective (data + ``-log p``) and ``value(x)`` the objective. Nothing here
evaluates outside the box.

* :func:`fd_hessian_box` -- columns by differences of ``grad``: central where
  ``x_i +- h_i`` stays in the box, else the second-order one-sided difference
  pointing inside (``(-3 g(x) + 4 g(x + s h) - g(x + 2 s h)) / (2 s h)``,
  ``s = +-1``). Not symmetrised in place: the asymmetry is reported.
* :func:`bound_status` -- coordinates exactly on a bound (``x == lo`` or
  ``x == hi``) are active; the rest free.
* :func:`kkt_report` -- per active coordinate the multiplier ``lambda =
  -g_i`` at an upper bound (``+g_i`` at a lower one; ``>= 0`` is the KKT sign),
  checked against a one-sided inside difference of ``value`` at two steps.
  ``strong`` when ``|g_i|`` exceeds ``STRONG_FACTOR`` times the numerical
  resolution (the larger of the two-step disagreement of the value differences
  and their gap to the analytic ``g_i``); else ``weak`` -- then the free-face
  check alone is no local certificate (directions into the feasible region
  along that coordinate are second-order).
* :func:`free_spectrum` -- eigenvalues of the free block ``H_FF`` at step ``h``
  and at ``h / 2``; per mode the resolution ``|lambda(h) - lambda(h/2)| +
  ||A_FF||_2`` (``A`` the antisymmetric part). A mode is resolved when
  ``|lambda| > RESOLVE_FACTOR`` times its resolution. Negative and small modes
  are kept and reported, never discarded.
* :func:`free_sandwich` -- on the free coordinates: ``J = B/(B-1) sum_b (s_b -
  mean)(s_b - mean)^T`` of the per-time-block data scores, ``H_FF^-1`` (exact
  inverse when ``H_FF`` is positive definite and every mode resolved;
  otherwise the inverse on the retained resolved-positive subspace, flagged
  ``certified = False``), ``V = H^-1 J H^-1``, claimed and sandwich standard
  errors.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .calibration import block_covariance, group_slices

__all__ = [
    "RESOLVE_FACTOR",
    "STRONG_FACTOR",
    "bound_status",
    "fd_hessian_box",
    "fd_steps_box",
    "free_sandwich",
    "free_spectrum",
    "kkt_report",
    "score_sum_check",
]

#: A free mode is numerically resolved when ``|lambda|`` exceeds this many
#: times its resolution.
RESOLVE_FACTOR = 3.0
#: An active bound is strong when ``|g_i|`` exceeds this many times the
#: numerical resolution of the gradient along it.
STRONG_FACTOR = 10.0

Grad = Callable[[np.ndarray], np.ndarray]
Value = Callable[[np.ndarray], float]


def fd_steps_box(x: np.ndarray, rel_step: float) -> np.ndarray:
    """``h_i = rel_step * max(1, |x_i|)`` (natural units)."""
    return float(rel_step) * np.maximum(1.0, np.abs(np.asarray(x, dtype=np.float64)))


def bound_status(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """``(p,)`` ``"lower"`` / ``"upper"`` where ``x`` sits exactly on a bound, else ``"free"``."""
    st = np.full(np.shape(x), "free", dtype=object)
    st[np.asarray(x) == np.asarray(lo)] = "lower"
    st[np.asarray(x) == np.asarray(hi)] = "upper"
    return st


def _side(x: float, lo: float, hi: float, h: float) -> int:
    """0 central; +1 forward (inside from a lower bound); -1 backward."""
    if x - h >= lo and x + h <= hi:
        return 0
    if x + 2.0 * h <= hi:
        return 1
    if x - 2.0 * h >= lo:
        return -1
    raise ValueError(f"box narrower than 2h at x={x} in [{lo}, {hi}]")


def fd_hessian_box(
    grad: Grad,
    x: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    steps: np.ndarray,
    *,
    g0: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """``(p, p)`` raw (unsymmetrised) Hessian by differences of ``grad`` that
    stay in the box; the record has each column's side, the gradient count and
    the relative asymmetry ``||H - H^T||_F / ||H||_F``."""
    x = np.asarray(x, dtype=np.float64)
    p = x.size
    g0 = np.asarray(grad(x), dtype=np.float64) if g0 is None else g0
    H = np.empty((p, p))
    sides = np.empty(p, dtype=int)
    n = 1
    for i in range(p):
        h = float(steps[i])
        s = _side(float(x[i]), float(lo[i]), float(hi[i]), h)
        sides[i] = s
        e = np.zeros(p)
        e[i] = 1.0
        if s == 0:
            H[:, i] = (grad(x + h * e) - grad(x - h * e)) / (2.0 * h)
        else:
            g1, g2 = grad(x + s * h * e), grad(x + 2.0 * s * h * e)
            H[:, i] = (-3.0 * g0 + 4.0 * g1 - g2) / (2.0 * s * h)
        n += 2
    asym = float(np.linalg.norm(H - H.T) / max(np.linalg.norm(H), 1e-300))
    return H, dict(
        n_grad=n,
        sides={"central": int((sides == 0).sum()), "one_sided": int((sides != 0).sum())},
        one_sided_coords=[int(i) for i in np.flatnonzero(sides != 0)],
        asymmetry=asym,
    )


def kkt_report(
    value: Value,
    x: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    g: np.ndarray,
    steps: np.ndarray,
    status: np.ndarray,
    names: Sequence[tuple[str, int]],
) -> dict[str, Any]:
    """Per active coordinate: bound, multiplier, KKT sign, strength. The value
    differences are one-sided INTO the box at ``h`` and ``h/2``."""
    x = np.asarray(x, dtype=np.float64)
    f0 = float(value(x))
    owner = np.empty(x.size, dtype=object)
    for name, sl in group_slices(names).items():
        owner[sl] = name
    rows = []
    for i in np.flatnonzero(status != "free"):
        s = 1.0 if status[i] == "lower" else -1.0  # direction into the box
        dd = []
        for h in (float(steps[i]), 0.5 * float(steps[i])):
            e = np.zeros(x.size)
            e[i] = s * h
            dd.append((float(value(x + e)) - f0) / (s * h))
        resolution = max(abs(dd[0] - dd[1]), abs(dd[1] - float(g[i])))
        lam = float(g[i]) if status[i] == "lower" else -float(g[i])
        rows.append(
            dict(
                index=int(i),
                group=str(owner[i]),
                bound=str(status[i]),
                x=float(x[i]),
                grad=float(g[i]),
                multiplier=lam,
                kkt_sign_ok=bool(lam >= 0.0),
                fd_value_slope=dd,
                resolution=float(resolution),
                strength="strong" if abs(float(g[i])) > STRONG_FACTOR * resolution else "weak",
            )
        )
    n_weak = sum(r["strength"] == "weak" for r in rows)
    return dict(
        n_active=len(rows),
        n_wrong_sign=sum(not r["kkt_sign_ok"] for r in rows),
        n_weak=n_weak,
        rows=rows,
        limitation=(
            f"{n_weak} weak active bound(s): the free-face Hessian alone is not a local "
            "certificate (second-order directions into the feasible region unchecked)"
            if n_weak
            else None
        ),
    )


def free_spectrum(
    H_h: np.ndarray, H_h2: np.ndarray, free: np.ndarray, *, n_soft: int = 10
) -> dict[str, Any]:
    """Spectrum of the free block at the two step sizes with per-mode resolution."""
    idx = np.flatnonzero(free)
    A = H_h[np.ix_(idx, idx)]
    B = H_h2[np.ix_(idx, idx)]
    anti = 0.5 * (A - A.T)
    anti_norm = float(np.linalg.norm(anti, 2)) if idx.size else 0.0
    la, Va = np.linalg.eigh(0.5 * (A + A.T))
    lb = np.linalg.eigvalsh(0.5 * (B + B.T))
    res = np.abs(la - lb) + anti_norm
    resolved = np.abs(la) > RESOLVE_FACTOR * res
    top = float(np.abs(la).max()) if la.size else 0.0
    order = np.argsort(np.abs(la))
    return dict(
        n_free=int(idx.size),
        eigenvalues=la.tolist(),
        eigenvalues_half_step=lb.tolist(),
        resolution=res.tolist(),
        resolved=resolved.tolist(),
        antisymmetric_norm=anti_norm,
        n_negative=int((la < 0).sum()),
        n_negative_resolved=int(((la < 0) & resolved).sum()),
        n_unresolved=int((~resolved).sum()),
        min_eigenvalue=float(la.min()) if la.size else float("nan"),
        max_eigenvalue=float(la.max()) if la.size else float("nan"),
        condition=float(top / np.abs(la).min())
        if la.size and np.abs(la).min() > 0
        else float("inf"),
        positive_definite_resolved=bool(la.size and (la > 0).all() and resolved.all()),
        softest=[
            dict(
                eigenvalue=float(la[k]),
                resolution=float(res[k]),
                resolved=bool(resolved[k]),
                vector_free=Va[:, k].tolist(),
            )
            for k in order[: int(n_soft)]
        ],  # fmt: skip
        _vectors=Va,
        _resolved=resolved,
    )


def score_sum_check(
    scores: np.ndarray, g_prior: np.ndarray, g_full: np.ndarray
) -> dict[str, float]:
    """``sum_b s_b + g_prior`` against the full gradient (max abs and relative)."""
    d = np.asarray(scores).sum(axis=0) + np.asarray(g_prior) - np.asarray(g_full)
    scale = max(float(np.abs(g_full).max()), float(np.abs(scores).sum(axis=0).max()), 1e-300)
    return dict(max_abs=float(np.abs(d).max()), rel=float(np.abs(d).max() / scale))


def free_sandwich(
    H: np.ndarray, scores: np.ndarray, free: np.ndarray, spec: dict[str, Any]
) -> dict[str, Any]:
    """Time-block sandwich on the free coordinates. ``spec`` is
    :func:`free_spectrum`'s result for the same ``H``/``free``. Certified only
    when the free block is positive definite with every mode resolved; then
    ``Hinv = H_FF^-1``. Otherwise ``Hinv`` is the inverse on the subspace of
    resolved positive modes, and the dropped modes are listed."""
    idx = np.flatnonzero(free)
    S = np.asarray(scores, dtype=np.float64)[:, idx]
    J = block_covariance(S)
    la = np.asarray(spec["eigenvalues"])
    V = spec["_vectors"]
    keep = (la > 0) & spec["_resolved"]
    Hinv = (V[:, keep] / la[keep]) @ V[:, keep].T
    Vs = Hinv @ J @ Hinv
    dh = np.diag(Hinv)
    return dict(
        certified=bool(spec["positive_definite_resolved"]),
        n_retained=int(keep.sum()),
        dropped_modes=[
            dict(eigenvalue=float(la[k]), resolved=bool(spec["_resolved"][k]))
            for k in np.flatnonzero(~keep)
        ],  # fmt: skip
        n_blocks=int(S.shape[0]),
        J=J,
        Hinv=Hinv,
        V=Vs,
        se_claimed=np.sqrt(np.maximum(dh, 0.0)),
        se_sandwich=np.sqrt(np.maximum(np.diag(Vs), 0.0)),
        ratio=np.where(dh > 0, np.diag(Vs) / np.where(dh > 0, dh, 1.0), np.nan),
    )
