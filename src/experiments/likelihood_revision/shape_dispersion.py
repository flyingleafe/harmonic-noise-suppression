"""Within-group SHAPE dispersion of the QSL frame-level groups (amendment 31
screen, forward only).

QSL deflates only the LEVEL information of a frame-level group
``g = (kind, index, frame)`` (every microphone, :mod:`.objective`). This module
asks whether the group's internal SHAPE -- how its total splits over its own
bins -- scatters more than counted independent gammas allow.

Per group, its band bins are ranked by frequency (rank 0 lowest) and two
predetermined subsets ``A`` of ranks are taken, each over every microphone:

* ``lower``: ranks ``[0, n // 2)`` for ``n >= 2`` bins;
* ``central``: ranks ``[n // 4, n - n // 4)`` for ``n >= 4`` bins.

With per-cell ratios ``I / L`` per microphone and the cell's actual structural
weight ``kappa``, ``S = sum kappa I / L``, ``K = sum kappa`` over the group,
``S_A``, ``K_A`` over ``A`` and ``u = K_A / K``, the standardised share is

    z = (S_A / S - u) / sqrt(u (1 - u) / (K + 1)).

If ``kappa I / L`` are independent ``Gamma(kappa, theta)`` with one scale
``theta``, ``S_A / S ~ Beta(K_A, K - K_A)`` (mean ``u``, variance
``u (1 - u) / (K + 1)``), so ``z`` has mean 0 and variance 1 exactly; and
``z`` is unchanged by any common rescaling of the group's ``I / L`` (any level
error of the model). A group is unusable for a contrast when it has too few
bins, ``S`` is not positive and finite, or ``u`` is not inside ``(0, 1)``;
those are counted by reason, never imputed.

Aggregation (:func:`shape_dispersion`) follows :func:`.groups.quasi_dispersion`'s
chains ``(kind, index, class)`` and its block / window partitions, with each
unit's mean ``zbar_u`` over its ``n_u`` usable frames (counts, not ``K``): per
reference set (block units within a chain-window; window units within a chain)
``sum_u n_u (zbar_u - zbar_ref)^2`` with ``n_units - 1`` degrees of freedom,
expectation ``n_units - 1`` for independent unit-variance ``z``. The two
contrasts' sums and degrees of freedom are pooled per class and scale (they are
dependent, so each is also reported raw), classes under
:data:`.groups.QSL_MIN_DOF` take their kind's pooled value
(:func:`.groups._with_kind_fallback`), and ``phi_shape = max(1, phi_blk,
phi_win)``; a kind with no degree of freedom gives ``phi_shape = 1`` marked
unmeasured.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import groups as GR

__all__ = [
    "CONTRASTS",
    "FrameGroups",
    "accumulate",
    "frame_groups",
    "gate",
    "new_totals",
    "shape_dispersion",
    "shape_z",
    "subset_mask",
]

CONTRASTS = ("lower", "central")
#: Minimum bins of a group for each contrast to be defined.
MIN_BINS = dict(lower=2, central=4)
SKIP_REASONS = ("bins", "zero_s", "degenerate")
_IDX = 1_000_000


def subset_mask(rank: np.ndarray, n_bins: np.ndarray, contrast: str) -> np.ndarray:
    """``A`` membership of every cell from its frequency rank and its group's bin count."""
    rank, n_bins = np.asarray(rank), np.asarray(n_bins)
    if contrast == "lower":
        return (n_bins >= 2) & (rank < n_bins // 2)
    if contrast == "central":
        q = n_bins // 4
        return (n_bins >= 4) & (rank >= q) & (rank < n_bins - q)
    raise ValueError(f"contrast must be one of {CONTRASTS}, got {contrast!r}")


#: The frame-level group map: ``inv`` ``(n_c, Fb)`` group of every (frame, bin)
#: cell, ``rank`` its frequency rank inside the group, and per group ``kind``,
#: ``index``, ``frame``, ``cls``, ``window``, ``block``, ``n_bins``, ``freq``.
FrameGroups = dict[str, np.ndarray]


def frame_groups(
    kind: np.ndarray,
    index: np.ndarray,
    freqs_hz: np.ndarray,
    frame_window: np.ndarray,
    frame_block: np.ndarray,
) -> FrameGroups:
    """Groups ``(kind, index, frame)`` of a pool's band cells (``kind``/``index``
    ``(n_c, Fb)``), with the class rule of :class:`.objective.Fit` (lines by order,
    gaps by the octave of the group's mean bin frequency in that frame)."""
    kind, index = np.asarray(kind, dtype=np.int64), np.asarray(index, dtype=np.int64)
    n_c, n_f = kind.shape
    fb = np.asarray(freqs_hz, dtype=np.float64)
    key = (np.arange(n_c)[:, None] * 2 + kind) * _IDX + index
    uniq, inv = np.unique(key.ravel(), return_inverse=True)
    n_bins = np.bincount(inv, minlength=uniq.size)
    f_mean = np.bincount(inv, weights=np.broadcast_to(fb, key.shape).ravel(),
                         minlength=uniq.size) / n_bins  # fmt: skip
    # frequency rank of each cell inside its group: stable sort by (group, frequency)
    flat_f = np.broadcast_to(fb, key.shape).ravel()
    order = np.lexsort((flat_f, inv))
    first = np.zeros(uniq.size, dtype=np.int64)
    first[1:] = np.cumsum(n_bins)[:-1]
    rank = np.empty(inv.size, dtype=np.int64)
    rank[order] = np.arange(inv.size) - first[inv[order]]
    g_kind = (uniq // _IDX) % 2
    g_index = uniq % _IDX
    g_frame = uniq // (2 * _IDX)
    cls = np.where(g_kind == GR.LINE, GR._line_class(g_index), GR._gap_class(f_mean))
    return dict(
        inv=inv.reshape(key.shape),
        rank=rank.reshape(key.shape),
        kind=g_kind.astype(np.int64),
        index=g_index.astype(np.int64),
        frame=g_frame.astype(np.int64),
        cls=cls.astype(np.int64),
        window=np.asarray(frame_window)[g_frame],
        block=np.asarray(frame_block)[g_frame],
        n_bins=n_bins.astype(np.int64),
        freq=f_mean,
    )


def new_totals(n_groups: int) -> dict[str, np.ndarray]:
    """Zeroed accumulators ``S``, ``K`` and ``S_A``/``K_A`` per contrast."""
    out = {"S": np.zeros(n_groups), "K": np.zeros(n_groups)}
    for c in CONTRASTS:
        out[f"S_{c}"] = np.zeros(n_groups)
        out[f"K_{c}"] = np.zeros(n_groups)
    return out


def accumulate(
    totals: dict[str, np.ndarray],
    fg: Mapping[str, np.ndarray],
    frames: slice,
    ratio: np.ndarray,
    kappa: np.ndarray,
) -> None:
    """Add one chunk: ``ratio`` ``(M, n, Fb)`` per-microphone ``I / L`` of the
    frames ``frames``, ``kappa`` ``(M, n, Fb)`` (or broadcastable) the cells'
    structural weights; both are summed over microphones per (frame, bin)."""
    r = np.asarray(ratio, dtype=np.float64)
    k = np.broadcast_to(np.asarray(kappa, dtype=np.float64), r.shape)
    s_cell = (k * r).sum(axis=0)  # (n, Fb)
    k_cell = k.sum(axis=0)
    inv = fg["inv"][frames].ravel()
    n_g = totals["S"].size
    totals["S"] += np.bincount(inv, weights=s_cell.ravel(), minlength=n_g)
    totals["K"] += np.bincount(inv, weights=k_cell.ravel(), minlength=n_g)
    n_bins = fg["n_bins"][fg["inv"][frames]]
    for c in CONTRASTS:
        a = subset_mask(fg["rank"][frames], n_bins, c).ravel()
        totals[f"S_{c}"] += np.bincount(inv[a], weights=s_cell.ravel()[a], minlength=n_g)
        totals[f"K_{c}"] += np.bincount(inv[a], weights=k_cell.ravel()[a], minlength=n_g)


def shape_z(
    totals: Mapping[str, np.ndarray], n_bins: np.ndarray, contrast: str
) -> tuple[np.ndarray, np.ndarray]:
    """``(z, reason)`` per group: ``z`` NaN where unusable and ``reason`` the
    index into :data:`SKIP_REASONS` (``-1`` usable)."""
    s, k = np.asarray(totals["S"]), np.asarray(totals["K"])
    s_a, k_a = np.asarray(totals[f"S_{contrast}"]), np.asarray(totals[f"K_{contrast}"])
    reason = np.full(s.size, -1, dtype=np.int64)
    reason[np.asarray(n_bins) < MIN_BINS[contrast]] = 0
    zero = (reason < 0) & ~(np.isfinite(s) & (s > 0.0))
    reason[zero] = 1
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(k > 0, k_a / np.where(k > 0, k, 1.0), np.nan)
    degen = (reason < 0) & ~(np.isfinite(u) & (u > 0.0) & (u < 1.0))
    reason[degen] = 2
    ok = reason < 0
    z = np.full(s.size, np.nan)
    uu = u[ok]
    z[ok] = (s_a[ok] / s[ok] - uu) / np.sqrt(uu * (1.0 - uu) / (k[ok] + 1.0))
    return z, reason


def _scatter(
    z: np.ndarray, unit: np.ndarray, ref: np.ndarray, cls: np.ndarray, n_cls: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per class ``(sum_u n_u (zbar_u - zbar_ref)^2, sum_ref (U_ref - 1), n_units)``
    over usable rows (finite ``z``); ``unit``/``ref``/``cls`` row labels with
    ``ref`` and ``cls`` constant within a unit."""
    ok = np.isfinite(z)
    if not ok.any():
        zeros = np.zeros(n_cls)
        return zeros, zeros.copy(), zeros.copy()
    uu, inv = np.unique(unit[ok], return_inverse=True)
    n_u = np.bincount(inv, minlength=uu.size).astype(np.float64)
    s_u = np.bincount(inv, weights=z[ok], minlength=uu.size)
    rep = np.empty(uu.size, dtype=np.int64)
    rep[inv] = np.arange(inv.size)
    ru, rinv = np.unique(ref[ok][rep], return_inverse=True)
    n_r = np.bincount(rinv, weights=n_u, minlength=ru.size)
    zbar_r = np.bincount(rinv, weights=s_u, minlength=ru.size) / n_r
    ss_u = n_u * (s_u / n_u - zbar_r[rinv]) ** 2
    units_r = np.bincount(rinv, minlength=ru.size)
    c_ref = np.empty(ru.size, dtype=np.int64)
    c_ref[rinv] = cls[ok][rep]
    ss = np.bincount(c_ref, weights=np.bincount(rinv, weights=ss_u, minlength=ru.size),
                     minlength=n_cls)  # fmt: skip
    dof = np.bincount(c_ref, weights=units_r - 1.0, minlength=n_cls)
    n_units = np.bincount(c_ref, weights=units_r.astype(np.float64), minlength=n_cls)
    return ss, dof, n_units


def _phi(ss: np.ndarray, dof: np.ndarray) -> dict[str, Any]:
    vals, src = GR._with_kind_fallback(ss, dof)
    return dict(phi=vals, source=src)


def shape_dispersion(
    z: Mapping[str, np.ndarray],
    reason: Mapping[str, np.ndarray],
    fg: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """The shape dispersion record of one state from per-group ``z``/``reason`` per
    contrast and the group map (see the module notes)."""
    n_cls = len(GR.CLASS_NAMES)
    cls = np.asarray(fg["cls"], dtype=np.int64)
    key = (np.asarray(fg["kind"], dtype=np.int64) * _IDX + np.asarray(fg["index"])) * n_cls
    _, chain = np.unique(key + cls, return_inverse=True)
    _, win = np.unique(np.asarray(fg["window"]), return_inverse=True)
    _, blk = np.unique(np.asarray(fg["block"]), return_inverse=True)
    n_w, n_b = int(win.max()) + 1, int(blk.max()) + 1
    chain_win = chain * n_w + win
    levels = dict(blk=(chain * n_b + blk, chain_win), win=(chain_win, chain))
    per: dict[str, Any] = {}
    pooled = {lvl: [np.zeros(n_cls), np.zeros(n_cls)] for lvl in levels}
    for c in CONTRASTS:
        rec: dict[str, Any] = {}
        zc, rc = np.asarray(z[c]), np.asarray(reason[c])
        for lvl, (unit, ref) in levels.items():
            ss, dof, n_units = _scatter(zc, unit, ref, cls, n_cls)
            pooled[lvl][0] += ss
            pooled[lvl][1] += dof
            rec[lvl] = dict(
                ss=ss.tolist(),
                dof=dof.astype(int).tolist(),
                n_units=n_units.astype(int).tolist(),
                raw=[float(a / d) if d > 0 else None for a, d in zip(ss, dof, strict=True)],
            )
        ok = np.isfinite(zc)
        rec["n_frames"] = np.bincount(cls[ok], minlength=n_cls).astype(int).tolist()
        rec["skipped"] = {
            name: np.bincount(cls[rc == i], minlength=n_cls).astype(int).tolist()
            for i, name in enumerate(SKIP_REASONS)
        }
        rec["z_mean"] = [float(np.mean(zc[ok & (cls == j)])) if np.any(ok & (cls == j)) else None
                         for j in range(n_cls)]  # fmt: skip
        rec["z_var"] = [float(np.var(zc[ok & (cls == j)])) if np.sum(ok & (cls == j)) > 1 else None
                        for j in range(n_cls)]  # fmt: skip
        per[c] = rec
    out: dict[str, Any] = dict(classes=list(GR.CLASS_NAMES), contrasts=per)
    phi_lvl = {}
    for lvl, (ss, dof) in pooled.items():
        p = _phi(ss, dof)
        phi_lvl[lvl] = p
        out[f"ss_{lvl}"] = ss.tolist()
        out[f"dof_{lvl}"] = dof.astype(int).tolist()
        out[f"phi_{lvl}"] = p["phi"]
        out[f"source_{lvl}"] = p["source"]
    phi, measured, direct, scale = [], [], [], []
    for j in range(n_cls):
        cand = [
            (phi_lvl[lvl]["phi"][j], lvl) for lvl in levels if phi_lvl[lvl]["phi"][j] is not None
        ]
        if not cand:
            phi.append(1.0)
            measured.append(False)
            direct.append(False)
            scale.append(None)
            continue
        v, lvl = max(cand)
        measured.append(True)
        if v <= 1.0:
            phi.append(1.0)
            scale.append(None)
            direct.append(False)
            continue
        phi.append(float(v))
        scale.append(lvl)
        direct.append(phi_lvl[lvl]["source"][j] == "class")
    out.update(
        phi=phi,
        measured=measured,
        direct=direct,
        scale=scale,
        rule="z = (S_A/S - u)/sqrt(u(1-u)/(K+1)) per frame group and contrast (lower: ranks < "
        "n//2, n >= 2; central: [n//4, n - n//4), n >= 4); chains (kind, index, class); per "
        "reference set sum n_u (zbar_u - zbar_ref)^2 over units, dof U - 1 (blocks within "
        "chain-window, windows within chain); both contrasts pooled per class and scale; "
        f"classes under {GR.QSL_MIN_DOF} dof take their kind's pooled value; phi = max(1, "
        "phi_blk, phi_win), 1 and unmeasured where the kind has no dof; direct = the "
        "maximising scale is the class's own estimate",
    )
    return out


def _within(a: float, b: float, factor: float) -> bool:
    r = a / b
    return 1.0 / factor <= r <= factor


def gate(
    cases: Mapping[str, Mapping[str, Any] | None],
    *,
    primaries: Sequence[str],
    required: Sequence[str],
    threshold: float = 2.0,
    factor: float = 2.0,
) -> dict[str, Any]:
    """The amendment-31 decision from each case's ``start`` / ``endpoint`` records
    (``None`` or ``ok=False``: unscored input).

    * A: at least one DIRECT line class with ``phi >= threshold`` at both states
      (the maximising scale is the class's own estimate at both) on at least two
      primaries;
    * B: on every required case, every class measured at both states has
      ``phi_start / phi_end`` within ``factor``.

    ``unscored`` when any required case is missing, mismatched or has no
    measured class; ``fail`` when a scored part fails; else ``pass``."""
    n_line = len(GR.ORDER_GROUPS)
    per: dict[str, Any] = {}
    unscored: list[str] = []
    for case in required:
        rec = cases.get(case)
        if rec is None or not rec.get("ok"):
            unscored.append(case)
            per[case] = dict(verdict="unscored", reason="missing or mismatched input")
            continue
        s, e = rec["start"], rec["endpoint"]
        comparable = [
            j for j in range(len(GR.CLASS_NAMES)) if s["measured"][j] and e["measured"][j]
        ]
        if not comparable:
            unscored.append(case)
            per[case] = dict(verdict="unscored", reason="no class measured at both states")
            continue
        ratios = {GR.CLASS_NAMES[j]: s["phi"][j] / e["phi"][j] for j in comparable}
        stable = all(_within(s["phi"][j], e["phi"][j], factor) for j in comparable)
        material = [
            GR.CLASS_NAMES[j]
            for j in range(n_line)
            if s["direct"][j] and e["direct"][j]
            and s["phi"][j] >= threshold and e["phi"][j] >= threshold
        ]  # fmt: skip
        per[case] = dict(
            verdict="pass" if stable else "fail",
            stable=stable,
            max_factor=max(max(r, 1.0 / r) for r in ratios.values()),
            ratios=ratios,
            direct_material_lines=material,
        )
    a_cases = [c for c in primaries if c in per and per[c].get("direct_material_lines")]
    a_pass = len(a_cases) >= 2
    b_fail = [c for c, v in per.items() if v["verdict"] == "fail"]
    if b_fail:
        verdict = "fail"
    elif unscored:
        verdict = "unscored"
    else:
        verdict = "pass" if a_pass else "fail"
    return dict(
        verdict=verdict,
        excess_cases=a_cases,
        excess_pass=a_pass,
        unstable_cases=b_fail,
        unscored_cases=unscored,
        cases=per,
        rule=f"A: >= 1 direct line class with phi >= {threshold:g} at both states on >= 2 of "
        f"{list(primaries)}; B: every class measured at both states within factor {factor:g} "
        f"on every one of {list(required)}; missing/mismatched/unmeasured cases unscored",
    )
