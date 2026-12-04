"""Amendment 19: a coupled, box-preserving numerical metric for
:func:`.profiled.run_lbfgsb` (``--metric matched``). Optimisation-only: it
changes the solver's coordinates, never the fitted target, physics, prior,
pilot dispersion, starts, convergence test or gates.

**Matched target.** At the common data-driven (restart-0) start ``x_ref`` a
SEPARATE training case is built whose observation field is ``I = Lambda(x_ref)``
in every microphone, frame and bin (:func:`matched_observation`: expected
powers chunk by chunk without a graph, written into a new float64 tensor; the
live case's arrays, ``measured`` initialiser, groups, ``kappa``, ``eta = 1 /
phi`` and constants are the originals, untouched). For a ``QSL`` group ``g``
the data term ``sum kappa log Lambda + eta S + (1 - eta) K log S``, ``S = sum
kappa I / Lambda``, has zero score in ``log Lambda`` at ``I = Lambda`` (``S =
K``) and Hessian ``diag(kappa) - (1 - eta) kappa kappa^T / K``; with ``d_c =
d log Lambda_c`` the exact data curvature is ``sum_g [sum kappa d^2 - (1 -
eta)(sum kappa d)^2 / K]`` (no second-derivative term, the score being zero).
:func:`matched_metric` takes the FULL Hessian of the matched target plus the
PROFILED prior (the reduced objective of :class:`.profiled.Profiled`, the
hierarchy re-profiled at every evaluation) by central differences of its
analytic reduced gradient, one coordinate column at a time: ``2 n`` gradient
evaluations, no cells-by-parameters design. The centre is moved inside a
finite bound only by the step (``_interior``), recorded.

**Validation (never replaced by an identity, never silent).** With ``s =
sqrt(diag H)`` (every diagonal entry must be positive) and ``Hn = H / s s^T``:
the largest normalised asymmetry ``|Hn_ij - Hn_ji| / 2`` must not exceed
:data:`ASYM_TOL`; one column per coordinate block (its largest diagonal) is
recomputed at half the step and may change by at most :data:`CHECK_TOL`
(normalised); the data score at the centre, ``|g - g_prior|_i / s_i``, must not
exceed :data:`SCORE_TOL`. The symmetric part's smallest eigenvalue ``lam_min``
is roundoff when ``lam_min >= -tau``, ``tau = max(NEG_FLOOR, n max asym)``
(Weyl, the asymmetry as the entry-error estimate), otherwise TRUE negativity
and :class:`MetricError`. Then the documented tiny SPD regularisation
``H_reg = s (Hn_sym + delta I) s^T``, ``delta = REG_REL + max(0, -lam_min)``.

**Coordinates** (:class:`MatchedCoordinates`): ``F`` the unbounded, ``B`` the
(one- or two-sided) bounded coordinates; ``H_FF = L L^T``, ``U = H_FF^-1
H_FB`` (Cholesky solves), ``d = diag(H_BB - H_BF U)^-1/2``;

    x_B = xref_B + d * y_B,   x_F = xref_F + L^-T y_F - U (x_B - xref_B),

so the ``x``-box of ``B`` is the ``y``-box ``(lo - xref) / d``, ``F`` stays
unbounded, ``A^T H A`` has identity ``FF``, zero ``FB`` and unit ``BB``
diagonal. Gradients: ``L^-1 g_F`` and ``d * (g_B - U^T g_F)``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.linalg as sla
import torch

from . import profiled as PR

if TYPE_CHECKING:
    from .data import CruiseCase

__all__ = [
    "METHOD",
    "MatchedCoordinates",
    "MetricError",
    "factor",
    "fd_columns",
    "load_metric",
    "matched_metric",
    "matched_observation",
    "save_metric",
]

METHOD = "matched"
FD_EPS = PR.METRIC_EPS
#: Max normalised asymmetry ``|Hn_ij - Hn_ji| / 2`` of the difference Hessian.
ASYM_TOL = 1e-4
#: Max normalised change of a checked column at half the step.
CHECK_TOL = 1e-4
#: Max ``|data score_i| / sqrt(H_ii)`` at the centre (``I = Lambda``).
SCORE_TOL = 1e-6
NEG_FLOOR = 1e-10
REG_REL = 1e-8
RULE = (
    "H = central differences (step eps, per coordinate) of the analytic reduced gradient of "
    "QSLpw with I = Lambda(x_centre) in every mic/frame/bin (separate training case) plus the "
    "profiled prior; Hn = H / s s^T, s = sqrt(diag H); H_reg = s (sym(Hn) + delta I) s^T, delta "
    "= REG_REL + max(0, -lam_min(sym Hn)); x_B = xref_B + d y_B, x_F = xref_F + L^-T y_F - "
    "U (x_B - xref_B), H_FF = L L^T, U = H_FF^-1 H_FB, d = diag(H_BB - H_BF U)^-1/2; "
    "optimisation-only, not an uncertainty Hessian, not the fitted loss"
)


class MetricError(RuntimeError):
    """The difference Hessian is not a valid metric (no fallback is taken)."""


def _sha(arrays: dict[str, Any]) -> str:
    return PR._sha(arrays)


# ── the coordinates ──────────────────────────────────────────────────────────


class MatchedCoordinates:
    """The affine, box-preserving map of the module notes (``kind`` ``matched``)."""

    kind = METHOD
    gtol_coordinates = (
        "matched y (x_B = xref_B + d y_B, x_F = xref_F + L^-T y_F - U (x_B - xref_B))"
    )

    def __init__(
        self,
        x_ref: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        chol: np.ndarray,
        u: np.ndarray,
        d: np.ndarray,
    ) -> None:
        self.x_ref = np.asarray(x_ref, dtype=np.float64)
        self.lo, self.hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        self.bnd = np.flatnonzero(np.isfinite(self.lo) | np.isfinite(self.hi))
        self.free = np.flatnonzero(~(np.isfinite(self.lo) | np.isfinite(self.hi)))
        self.chol, self.u, self.d = chol, u, d
        if chol.shape != (self.free.size, self.free.size) or u.shape != (
            self.free.size, self.bnd.size
        ) or d.shape != (self.bnd.size,):  # fmt: skip
            raise ValueError("factor shapes do not match the free/bounded partition")
        xb = self.x_ref[self.bnd]
        self.yb_lo = (self.lo[self.bnd] - xb) / d
        self.yb_hi = (self.hi[self.bnd] - xb) / d

    def bounds_y(self, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not (np.array_equal(lo, self.lo) and np.array_equal(hi, self.hi)):
            raise ValueError("bounds differ from the metric's")
        y_lo, y_hi = np.full(lo.size, -np.inf), np.full(lo.size, np.inf)
        y_lo[self.bnd], y_hi[self.bnd] = self.yb_lo, self.yb_hi
        return y_lo, y_hi

    def to_x(self, y: np.ndarray) -> np.ndarray:
        """``x(y)``; a ``y_B`` at its bound gives ``x_B`` EXACTLY at the box's."""
        y = np.asarray(y, dtype=np.float64)
        x = np.empty_like(self.x_ref)
        b, f = self.bnd, self.free
        yb = y[b]
        xb = np.clip(self.x_ref[b] + self.d * yb, self.lo[b], self.hi[b])
        xb = np.where(yb <= self.yb_lo, self.lo[b], np.where(yb >= self.yb_hi, self.hi[b], xb))
        x[b] = xb
        if f.size:
            dxf = sla.solve_triangular(self.chol, y[f], lower=True, trans=1)  # L^-T y
            x[f] = self.x_ref[f] + dxf - self.u @ (xb - self.x_ref[b])
        return x

    def to_y(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.empty_like(self.x_ref)
        b, f = self.bnd, self.free
        dxb = x[b] - self.x_ref[b]
        y[b] = dxb / self.d
        if f.size:
            y[f] = self.chol.T @ (x[f] - self.x_ref[f] + self.u @ dxb)
        return y

    def grad_y(self, g: np.ndarray) -> np.ndarray:
        """``A^T g``: ``L^-1 g_F`` and ``d * (g_B - U^T g_F)``."""
        g = np.asarray(g, dtype=np.float64)
        out = np.empty_like(g)
        b, f = self.bnd, self.free
        if f.size:
            out[f] = sla.solve_triangular(self.chol, g[f], lower=True)
        out[b] = self.d * (g[b] - self.u.T @ g[f])
        return out

    def fingerprint(self) -> str:
        return _sha(dict(x_ref=self.x_ref, chol=self.chol, u=self.u, d=self.d))


# ── the difference Hessian and its validation ────────────────────────────────


def fd_columns(
    grad: Callable[[np.ndarray], np.ndarray], x: np.ndarray, h: float, cols: Any
) -> np.ndarray:
    """``(n, len(cols))`` central differences ``[g(x + h e_j) - g(x - h e_j)] /
    (h+ + h-)`` with the representable steps ``h+ = (x_j + h) - x_j``, ``h- = x_j
    - (x_j - h)``; ``2 len(cols)`` gradient evaluations."""
    x = np.asarray(x, dtype=np.float64)
    cols = [int(j) for j in cols]
    out = np.empty((x.size, len(cols)))
    for k, j in enumerate(cols):
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        gp = np.asarray(grad(xp), dtype=np.float64)
        gm = np.asarray(grad(xm), dtype=np.float64)
        out[:, k] = (gp - gm) / ((xp[j] - x[j]) + (x[j] - xm[j]))
    return out


def factor(
    h_raw: np.ndarray, x_ref: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> tuple[MatchedCoordinates, dict[str, Any]]:
    """Validate ``h_raw`` (asymmetry, diagonal, negativity), regularise it
    minimally and build :class:`MatchedCoordinates` around ``x_ref``. Raises
    :class:`MetricError` on an invalid metric. Deterministic in its inputs."""
    h_raw = np.asarray(h_raw, dtype=np.float64)
    n = h_raw.shape[0]
    if h_raw.shape != (n, n) or n != np.asarray(x_ref).size:
        raise MetricError(
            f"Hessian of shape {h_raw.shape} for {np.asarray(x_ref).size} coordinates"
        )
    if not np.all(np.isfinite(h_raw)):
        raise MetricError(f"{int((~np.isfinite(h_raw)).sum())} non-finite Hessian entries")
    diag = np.diag(h_raw).copy()
    bad = np.flatnonzero(diag <= 0.0)
    if bad.size:
        raise MetricError(f"non-positive curvature on coordinates {bad.tolist()}: {diag[bad]}")
    s = np.sqrt(diag)
    hn = h_raw / s[:, None] / s[None, :]
    asym = 0.5 * np.abs(hn - hn.T)
    asym_max = float(asym.max()) if n else 0.0
    if asym_max > ASYM_TOL:
        i, j = np.unravel_index(int(asym.argmax()), asym.shape)
        raise MetricError(f"normalised asymmetry {asym_max:.3g} > {ASYM_TOL} at ({i}, {j})")
    hs = 0.5 * (hn + hn.T)
    ev = np.linalg.eigvalsh(hs)
    lam_min, lam_max = float(ev[0]), float(ev[-1])
    tau = max(NEG_FLOOR, n * asym_max)
    if lam_min < -tau:
        raise MetricError(f"indefinite: normalised lam_min {lam_min:.3g} < -tau {-tau:.3g} "
                          f"({int((ev < -tau).sum())} eigenvalues)")  # fmt: skip
    delta = REG_REL + max(0.0, -lam_min)
    h_reg = (hs + delta * np.eye(n)) * s[:, None] * s[None, :]
    bmask = np.isfinite(lo) | np.isfinite(hi)
    f, b = np.flatnonzero(~bmask), np.flatnonzero(bmask)
    try:
        chol = sla.cholesky(h_reg[np.ix_(f, f)], lower=True) if f.size else np.zeros((0, 0))
    except np.linalg.LinAlgError as e:
        raise MetricError(f"Cholesky of the regularised H_FF failed: {e}") from e
    u = sla.cho_solve((chol, True), h_reg[np.ix_(f, b)]) if f.size and b.size \
        else np.zeros((f.size, b.size))  # fmt: skip
    schur = np.diag(h_reg)[b] - np.sum(h_reg[np.ix_(f, b)] * u, axis=0)
    if np.any(~(schur > 0.0)):
        raise MetricError(f"non-positive Schur diagonal on bounded coordinates {b[~(schur > 0)]}")
    d = schur**-0.5
    coords = MatchedCoordinates(x_ref, lo, hi, chol, u, d)
    rec = dict(
        n=n, n_free=int(f.size), n_bounded=int(b.size),
        asym_max_normalised=asym_max, asym_tol=ASYM_TOL,
        lam_min_normalised=lam_min, lam_max_normalised=lam_max,
        n_eig_nonpositive=int((ev <= 0.0).sum()), negativity_tau=tau,
        negativity="none" if lam_min > 0.0 else "roundoff (|lam_min| <= tau)",
        cond_normalised=lam_max / lam_min if lam_min > 0.0 else None,
        delta=delta, reg_rel=REG_REL,
        cond_regularised=(lam_max + delta) / (lam_min + delta),
        regularisation="H_reg = s (sym(Hn) + delta I) s^T, delta = REG_REL + max(0, -lam_min)",
        diag_min=float(diag.min()), diag_max=float(diag.max()),
        chol_diag_min=float(np.diag(chol).min()) if f.size else None,
        chol_diag_max=float(np.diag(chol).max()) if f.size else None,
        d_min=float(d.min()) if b.size else None, d_max=float(d.max()) if b.size else None,
        fingerprint=coords.fingerprint(),
    )  # fmt: skip
    return coords, rec


# ── the matched training case and the metric ─────────────────────────────────


def matched_observation(prof: PR.Profiled) -> tuple[CruiseCase, dict[str, Any]]:
    """A NEW case equal to ``prof.case`` except its training batch's power: a
    new float64 tensor holding ``Lambda`` of ``prof``'s current state in every
    microphone, frame and bin (chunked, no graph). The live arrays are not
    written (checked by their version counter)."""
    fit, b = prof.fit, prof.case.batch
    ver, ptr = b.power._version, b.power.data_ptr()
    power = torch.full(tuple(b.power.shape), math.nan, dtype=torch.float64, device=b.power.device)
    with torch.no_grad():
        for sl in fit._chunks():
            power[:, sl] = fit.model.forward(fit._sub(sl))
    if b.power._version != ver or b.power.data_ptr() != ptr:
        raise MetricError("the live observation tensor was modified")
    n_bad = int((~torch.isfinite(power) | (power <= 0)).sum())
    if n_bad:
        raise MetricError(f"{n_bad} expected powers not finite and positive")
    case = replace(prof.case, batch=replace(b, power=power),
                   meta=dict(prof.case.meta, observation="matched: I = Lambda(x_centre)"))  # fmt: skip
    rec = dict(shape=list(power.shape), dtype="float64", chunks=len(fit._chunks()),
               source_dtype=str(b.power.dtype), live_unchanged=True,
               rule="I = Lambda(x_centre) every mic/frame/bin, chunked no_grad forward, new tensor")  # fmt: skip
    return case, rec


def _prior_grad(prof: PR.Profiled) -> np.ndarray:
    """The prior's partial gradient in the reduced coordinates at the current
    (profiled) state: the prior part of :meth:`.profiled.Profiled.value_and_grad`."""
    with torch.enable_grad():
        gs = torch.autograd.grad(prof.fit.neg_log_prior(), prof.leaves, allow_unused=True)
    return torch.cat([
        (g if g is not None else torch.zeros_like(t)).reshape(-1)
        for g, t in zip(gs, prof.leaves, strict=True)
    ]).cpu().numpy()  # fmt: skip


def _same_constants(a: PR.Profiled, b: PR.Profiled) -> bool:
    with torch.no_grad():
        return bool(torch.equal(a.model.ell, b.model.ell)) and all(
            torch.equal(t, b.model.params[k]) for k, t in a.model.params.items() if k != "u_s2P"
        )


def matched_metric(
    ref: PR.Profiled, x_ref: np.ndarray, qsl: dict[str, Any]
) -> tuple[MatchedCoordinates, dict[str, Any], dict[str, np.ndarray]]:
    """``(coordinates, record, arrays)`` of the module notes at ``x_ref`` (``ref``
    is left at ``x_ref``). ``arrays``: ``h_raw`` (the unsymmetrised difference
    Hessian), ``x_ref``, ``x_centre``; :func:`factor` of ``h_raw`` and
    ``x_centre`` rebuilds the coordinates."""
    t0 = time.time()
    x_ref = np.asarray(x_ref, dtype=np.float64)
    lo, hi = ref.bounds()
    x_c = PR._interior(x_ref, lo, hi, FD_EPS)
    moved = np.flatnonzero(x_c != x_ref)
    ref.set_x(x_c)
    case, obs = matched_observation(ref)
    t_obs = time.time() - t0
    m = PR.Profiled(case, qsl, init=None, check_start=False)
    m.set_x(x_c)
    if not _same_constants(ref, m):
        raise MetricError("the matched case's model differs from the reference at x_centre")
    if m.fit.qsl is None or ref.fit.qsl is None or m.fit.qsl["phi"] != ref.fit.qsl["phi"]:
        raise MetricError("the matched case's dispersion differs from the reference's")
    ref.set_x(x_ref)
    t1 = time.time()
    _, g_c = m.value_and_grad(x_c)
    score = g_c - _prior_grad(m)
    t_centre = time.time() - t1

    def grad(x: np.ndarray) -> np.ndarray:
        return m.value_and_grad(x)[1]

    t2 = time.time()
    h_raw = fd_columns(grad, x_c, FD_EPS, range(x_c.size))
    t_hess = time.time() - t2
    names = ref.names()
    diag = np.diag(h_raw)
    checked, i = [], 0
    for name, n in names:
        if n:
            checked.append((name, i + int(np.argmax(diag[i : i + n]))))
        i += n
    t3 = time.time()
    half = fd_columns(grad, x_c, 0.5 * FD_EPS, [j for _, j in checked])
    t_check = time.time() - t3
    m.set_x(x_c)
    s = np.sqrt(np.abs(diag))
    s_safe = np.where(s > 0, s, np.inf)
    check = {
        name: float(np.max(np.abs(half[:, k] - h_raw[:, j]) / (s_safe * s_safe[j])))
        for k, (name, j) in enumerate(checked)
    }
    score_n = np.abs(score) / s_safe
    evals = dict(centre=1, hessian=2 * x_c.size, checks=2 * len(checked))
    evals["total"] = sum(evals.values())
    rec: dict[str, Any] = dict(
        method=METHOD, rule=RULE, eps=FD_EPS, names=names,
        free_names=[nm for nm, n in names if n and not PR.BOUNDS.get(nm)],
        bounded_names=[nm for nm, n in names if n and PR.BOUNDS.get(nm)],
        x_ref_sha256=_sha(dict(x=x_ref)), x_centre_sha256=_sha(dict(x=x_c)),
        interiorised=[int(j) for j in moved],
        interiorised_max_shift=float(np.abs(x_c - x_ref).max()) if x_ref.size else 0.0,
        observation=obs, evaluations=evals,
        seconds=dict(observation=t_obs, centre=t_centre, hessian=t_hess, checks=t_check),
        check_columns={name: int(j) for name, j in checked}, check_step=0.5 * FD_EPS,
        check_max_normalised=check, check_tol=CHECK_TOL,
        score_max_normalised=float(score_n.max()) if score_n.size else 0.0, score_tol=SCORE_TOL,
        h_raw_sha256=_sha(dict(h=h_raw)),
    )  # fmt: skip
    if rec["score_max_normalised"] > SCORE_TOL:
        raise MetricError(f"data score {rec['score_max_normalised']:.3g} > {SCORE_TOL} at "
                          "I = Lambda: the matched field is not matched")  # fmt: skip
    worst = max(check.values(), default=0.0)
    if not worst <= CHECK_TOL:
        raise MetricError(f"half-step column change {worst:.3g} > {CHECK_TOL}: {check}")
    t4 = time.time()
    coords, frec = factor(h_raw, x_c, lo, hi)
    rec["seconds"]["factor"] = time.time() - t4
    rec["factor"] = frec
    rec["seconds"]["total"] = time.time() - t0
    return coords, rec, dict(h_raw=h_raw, x_ref=x_ref, x_centre=x_c)


# ── serialisation (one metric per case, shared by every restart) ─────────────


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_metric(json_path: Path, npz_path: Path, rec: dict[str, Any],
                arrays: dict[str, np.ndarray]) -> dict[str, Any]:  # fmt: skip
    """Write the ``h_raw``/``x_ref``/``x_centre`` arrays (``np.savez``, no
    pickles) then the JSON record with the array file's name and sha256, each
    atomically; returns the record written."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz_path.with_name(npz_path.name + ".tmp.npz")
    a = {k: np.asarray(arrays[k], dtype=np.float64) for k in ("h_raw", "x_ref", "x_centre")}
    np.savez(tmp, h_raw=a["h_raw"], x_ref=a["x_ref"], x_centre=a["x_centre"])
    os.replace(tmp, npz_path)
    out = dict(rec, arrays_file=npz_path.name, arrays_sha256=_file_sha(npz_path))
    tmpj = json_path.with_name(json_path.name + ".tmp")
    tmpj.write_text(json.dumps(out, indent=1, allow_nan=False))
    os.replace(tmpj, json_path)
    return out


def load_metric(
    json_path: Path, npz_path: Path, lo: np.ndarray, hi: np.ndarray
) -> tuple[MatchedCoordinates, dict[str, Any], dict[str, np.ndarray]]:
    """Read a :func:`save_metric` pair back: the array file's sha256, the
    Hessian's and centre's hashes and the rebuilt factor's fingerprint must all
    equal the record's (:class:`MetricError` otherwise)."""
    rec = json.loads(json_path.read_text())
    if rec.get("method") != METHOD:
        raise MetricError(f"{json_path}: method {rec.get('method')!r}, not {METHOD!r}")
    if _file_sha(npz_path) != rec["arrays_sha256"]:
        raise MetricError(f"{npz_path}: sha256 differs from {json_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in ("h_raw", "x_ref", "x_centre")}
    if (
        _sha(dict(h=arrays["h_raw"])) != rec["h_raw_sha256"]
        or _sha(dict(x=arrays["x_centre"])) != rec["x_centre_sha256"]
        or _sha(dict(x=arrays["x_ref"])) != rec["x_ref_sha256"]
    ):
        raise MetricError(f"{npz_path}: arrays differ from the record's hashes")
    coords, frec = factor(arrays["h_raw"], arrays["x_centre"], lo, hi)
    if frec["fingerprint"] != rec["factor"]["fingerprint"]:
        raise MetricError(f"{json_path}: the rebuilt factor differs from the recorded one")
    return coords, rec, arrays
