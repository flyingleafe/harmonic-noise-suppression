"""Cells, groups, dispersion classes and structural weights (spec § Objectives).

A cell is ``(m, q, f)``: microphone, frame, in-band bin. For frame ``q`` with
rotor speeds ``f_r(q)`` (frame means of the label), ``fbar_q`` their mean and
``d_q = max_r |f_r(q) - fbar_q|``, a bin at ``f`` with ``k = round(f / fbar_q)``
is a LINE cell of order ``k >= 1`` when ``|f - k fbar_q| <= k d_q + g_0``
(``g_0`` = 2.5 bins), else a GAP cell of index ``floor(f / fbar_q)``. Time
blocks are runs of 8 consecutive (pool) frames inside one support window; a
remainder under 4 frames joins the previous block. A group is
``(kind, index, block)``, every microphone together.

Dispersion classes (one ``nu`` each): line groups by order group 1-3, 4-8,
9-20, 21-40, >= 41; gap groups by octave of the group's mean frequency, the
octaves ``[31.25 2^o, 31.25 2^(o+1))`` Hz, ``o = 0..7`` (clipped; choice:
octaves anchored at the 31.25 Hz band edge). The class list is FIXED (13
classes) so fit and held-out frames share it; a class with no group keeps its
prior.

Structural weight ``kappa_c = a_q omega_T M_eff / M``, ``omega_T = 18 / 35``;
``M_eff = 1`` by default, or ``M_eff(f)`` measured from the spatial coherence
(:func:`.data.m_eff_spectrum`, clipped to ``[1, M]``).

:func:`quasi_dispersion` measures the per-class dispersions of the QSL arms
(:mod:`.objective`) from frame-level group totals at a pilot fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "BLOCK_FRAMES",
    "CLASS_NAMES",
    "G0_BINS",
    "GAP",
    "LINE",
    "OMEGA_T",
    "ORDER_GROUPS",
    "QSL_MIN_DOF",
    "GroupMap",
    "build_groups",
    "cell_kinds",
    "kappa",
    "quasi_dispersion",
    "time_blocks",
]

OMEGA_T = 18.0 / 35.0
G0_BINS = 2.5
BLOCK_FRAMES = 8
BLOCK_MIN_FRAMES = 4
LINE, GAP = 0, 1
ORDER_GROUPS = ((1, 3), (4, 8), (9, 20), (21, 40), (41, 10**9))
OCTAVE_BASE_HZ = 31.25
N_OCTAVES = 8
CLASS_NAMES = tuple(
    [f"line_k{lo}-{hi}" if hi < 10**9 else f"line_k{lo}+" for lo, hi in ORDER_GROUPS]
    + [
        f"gap_{OCTAVE_BASE_HZ * 2**o:g}-{OCTAVE_BASE_HZ * 2 ** (o + 1):g}Hz"
        for o in range(N_OCTAVES)
    ]
)
_IDX = 1_000_000
#: A dispersion class with fewer pooled degrees of freedom takes its kind's pooled value.
QSL_MIN_DOF = 8


def time_blocks(frame_window: np.ndarray) -> np.ndarray:
    """``(n_c,)`` global time-block index of every frame (blocks numbered in
    frame order; frames of one window are consecutive in the pool)."""
    fw = np.asarray(frame_window, dtype=np.int64)
    out = np.empty(fw.size, dtype=np.int64)
    nxt = 0
    for w in np.unique(fw):
        idx = np.flatnonzero(fw == w)
        if idx.size and np.any(np.diff(idx) != 1):
            raise ValueError(f"frames of window {w} are not consecutive in the pool")
        n = idx.size
        n_full = n // BLOCK_FRAMES
        rem = n - n_full * BLOCK_FRAMES
        local = np.minimum(np.arange(n) // BLOCK_FRAMES, max(n_full - 1, 0))
        if rem >= BLOCK_MIN_FRAMES or n_full == 0:
            local = np.arange(n) // BLOCK_FRAMES
        out[idx] = nxt + local
        nxt += int(local.max()) + 1 if n else 0
    return out


def cell_kinds(
    freqs: np.ndarray, frame_rps: np.ndarray, df: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(kind, index)`` each ``(n_c, F)``: LINE/GAP and the order / gap index."""
    f = np.asarray(freqs, dtype=np.float64)[None, :]
    rps = np.asarray(frame_rps, dtype=np.float64)
    fbar = rps.mean(axis=0)[:, None]  # (n_c, 1)
    d = np.max(np.abs(rps - fbar.T), axis=0)[:, None]
    k = np.rint(f / fbar)
    line = (k >= 1) & (np.abs(f - k * fbar) <= k * d + G0_BINS * float(df))
    kind = np.where(line, LINE, GAP).astype(np.int64)
    index = np.where(line, k, np.floor(f / fbar)).astype(np.int64)
    return kind, index


def _line_class(k: np.ndarray) -> np.ndarray:
    out = np.zeros(k.shape, dtype=np.int64)
    for i, (lo, _hi) in enumerate(ORDER_GROUPS):
        out[k >= lo] = i
    return out


def _gap_class(f_mean: np.ndarray) -> np.ndarray:
    o = np.floor(np.log2(np.maximum(f_mean, 1e-9) / OCTAVE_BASE_HZ)).astype(np.int64)
    return len(ORDER_GROUPS) + np.clip(o, 0, N_OCTAVES - 1)


@dataclass(frozen=True)
class GroupMap:
    """The cell -> group map of one pool (cells of the band bins only)."""

    band_idx: np.ndarray  # (Fb,) indices of the band bins on the grid
    cell_group: np.ndarray  # (n_c, Fb) global group id of every (q, f) cell
    frame_block: np.ndarray  # (n_c,) time block of every frame
    group_kind: np.ndarray  # (G,) LINE / GAP
    group_index: np.ndarray  # (G,) order k or gap index
    group_block: np.ndarray  # (G,)
    group_class: np.ndarray  # (G,) index into CLASS_NAMES
    group_freq: np.ndarray  # (G,) mean bin frequency, Hz
    group_cells: np.ndarray  # (G,) (q, f) cells per group (x M for all mics)

    @property
    def n_groups(self) -> int:
        return int(self.group_kind.size)

    @property
    def n_blocks(self) -> int:
        return int(self.frame_block.max()) + 1

    @property
    def n_classes(self) -> int:
        return len(CLASS_NAMES)


def build_groups(
    frame_window: np.ndarray, frame_rps: np.ndarray, freqs_hz: np.ndarray, band: np.ndarray
) -> GroupMap:
    """The group map of a pool (spec § Groups, § Dispersions)."""
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    band_idx = np.flatnonzero(np.asarray(band, dtype=bool))
    fb = freqs_hz[band_idx]
    df = float(freqs_hz[1] - freqs_hz[0])
    blocks = time_blocks(frame_window)
    kind, index = cell_kinds(fb, frame_rps, df)
    key = (blocks[:, None] * 2 + kind) * _IDX + index
    uniq, inv = np.unique(key.ravel(), return_inverse=True)
    cell_group = inv.reshape(key.shape).astype(np.int64)
    g_block = uniq // (2 * _IDX)
    g_kind = (uniq // _IDX) % 2
    g_index = uniq % _IDX
    n_g = uniq.size
    counts = np.bincount(cell_group.ravel(), minlength=n_g)
    fsum = np.bincount(
        cell_group.ravel(), weights=np.broadcast_to(fb, key.shape).ravel(), minlength=n_g
    )
    g_freq = fsum / np.maximum(counts, 1)
    g_class = np.where(g_kind == LINE, _line_class(g_index), _gap_class(g_freq))
    return GroupMap(
        band_idx=band_idx,
        cell_group=cell_group,
        frame_block=blocks,
        group_kind=g_kind.astype(np.int64),
        group_index=g_index.astype(np.int64),
        group_block=g_block.astype(np.int64),
        group_class=g_class.astype(np.int64),
        group_freq=g_freq,
        group_cells=counts.astype(np.int64),
    )


def kappa(weights: np.ndarray, n_mics: int, m_eff: np.ndarray | None = None) -> np.ndarray:
    """``(n_c, Fb)`` (``m_eff`` given) or ``(n_c, 1)`` structural weight
    ``kappa = a_q omega_T M_eff / M`` of each cell (shared by the mics)."""
    a = np.asarray(weights, dtype=np.float64)[:, None]
    if m_eff is None:
        return a * OMEGA_T / float(n_mics)
    me = np.clip(np.asarray(m_eff, dtype=np.float64), 1.0, float(n_mics))[None, :]
    return a * OMEGA_T * me / float(n_mics)


def _pearson(
    s: np.ndarray,
    k: np.ndarray,
    unit: np.ndarray,
    ref: np.ndarray,
    cls: np.ndarray,
    n_cls: int,
    *,
    normalized: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, list[int]]]:
    """Per class ``(sum_u K_u (T_u - Tbar_ref(u))^2, sum_ref (n_ref - 1), counts)``:
    rows summed into units ``unit`` (``T_u = S_u / K_u``), each unit inside one
    reference set ``ref`` with the K-weighted mean ``Tbar_ref = sum S / sum K``;
    ``ref`` and ``cls`` are constant within a unit, ``cls`` within a ref.

    ``normalized`` (amendment 26): each set's ``sum_u K_u (T_u / Tbar - 1)^2``
    times ``(K_r + 1) / K_r``, ``K_r = sum_u K_u`` (expectation ``n_r - 1``
    exactly for independent gamma totals of shapes ``K_u`` and a common scale);
    a set with ``Tbar`` not positive and finite (zero-mean) contributes neither
    numerator nor degrees of freedom. ``counts`` per class: ``refs`` (sets),
    ``single`` (one unit, no degree of freedom) and ``zero_mean`` (left out by
    the normalised estimator; counted but kept by the legacy one)."""
    uu, inv = np.unique(unit, return_inverse=True)
    su = np.bincount(inv, weights=s, minlength=uu.size)
    ku = np.bincount(inv, weights=k, minlength=uu.size)
    rep = np.empty(uu.size, dtype=np.int64)
    rep[inv] = np.arange(inv.size)
    ru, rinv = np.unique(ref[rep], return_inverse=True)
    s_r = np.bincount(rinv, weights=su, minlength=ru.size)
    k_r = np.bincount(rinv, weights=ku, minlength=ru.size)
    n_r = np.bincount(rinv, minlength=ru.size)
    c_ref = np.empty(ru.size, dtype=np.int64)
    c_ref[rinv] = cls[rep]
    tbar = s_r / k_r
    usable = np.isfinite(tbar) & (tbar > 0.0)
    if normalized:
        ok = usable[rinv] & (ku > 0.0)
        t_u = np.divide(su, ku, out=np.zeros_like(su), where=ok)
        ratio = np.divide(t_u, tbar[rinv], out=np.zeros_like(su), where=ok)
        ss_u = np.where(ok, ku * (ratio - 1.0) ** 2, 0.0)
        g_r = np.bincount(rinv, weights=ss_u, minlength=ru.size)
        g_r = np.where(usable, g_r * (k_r + 1.0) / np.where(usable, k_r, 1.0), 0.0)
        dof_r = np.where(usable, n_r - 1.0, 0.0)
    else:
        ss_u = ku * (su / ku - tbar[rinv]) ** 2
        g_r = np.bincount(rinv, weights=ss_u, minlength=ru.size)
        dof_r = n_r - 1.0
    ss = np.bincount(c_ref, weights=g_r, minlength=n_cls)
    dof = np.bincount(c_ref, weights=dof_r, minlength=n_cls)
    counts = dict(
        refs=np.bincount(c_ref, minlength=n_cls).tolist(),
        single=np.bincount(c_ref, weights=(n_r == 1), minlength=n_cls).astype(int).tolist(),
        zero_mean=np.bincount(c_ref, weights=~usable, minlength=n_cls).astype(int).tolist(),
    )
    return ss, dof, counts


def _with_kind_fallback(ss: np.ndarray, dof: np.ndarray) -> tuple[list[float | None], list[str]]:
    """``ss / dof`` per class; a class under :data:`QSL_MIN_DOF` takes its kind's
    pooled value (``None`` where the kind has no degree of freedom either)."""
    n_line = len(ORDER_GROUPS)
    kind = np.where(np.arange(ss.size) < n_line, LINE, GAP)
    out: list[float | None] = []
    src: list[str] = []
    for c in range(ss.size):
        if dof[c] >= QSL_MIN_DOF:
            out.append(float(ss[c] / dof[c]))
            src.append("class")
            continue
        sel = kind == kind[c]
        d = float(dof[sel].sum())
        out.append(float(ss[sel].sum() / d) if d > 0 else None)
        src.append("kind" if d > 0 else "none")
    return out, src


def quasi_dispersion(
    S: np.ndarray,
    K: np.ndarray,
    kind: np.ndarray,
    index: np.ndarray,
    cls: np.ndarray,
    window: np.ndarray,
    block: np.ndarray,
    *,
    estimator: str = "legacy",
) -> dict[str, Any]:
    """The QSL dispersion of every class (:data:`CLASS_NAMES`) from frame-level
    group totals: one row per ``(frame, kind, index)`` with ``S = sum kappa I / L``
    and ``K = sum kappa`` (all microphones), its class, window and time block.

    A chain is ``(kind, index, class)`` (a gap index whose frames fall in two
    octaves splits into two chains). Totals over a set of frames give ``T = S / K``.

    * ``phi_blk``: Pearson dispersion of the chain's time-block totals about
      their chain-and-window mean ``Tbar = sum S / sum K``, pooled over chains
      and windows: ``sum K_B (T_B - Tbar)^2 / sum (n_B - 1)``;
    * ``phi_win``: the same for the chain's window totals about its mean over
      windows, ``sum K_W (T_W - Tbar)^2 / sum (n_W - 1)``;
    * a class with fewer than :data:`QSL_MIN_DOF` pooled degrees of freedom
      takes its kind's pooled value (``phi_source``: ``class`` / ``kind`` /
      ``none`` when the kind has none either);
    * ``phi = max(1, phi_blk, phi_win)`` (missing values ignored), ``eta = 1 / phi``.

    Independent counted gammas (``kappa I / L ~ Gamma(kappa, 1)``) give 1 for both.

    ``estimator="normalized"`` (amendment 26, a screen; the QSL fits use the
    default ``legacy``): every set's numerator in units of its own mean,
    ``(K_r + 1)/K_r sum_u K_u (T_u / Tbar_r - 1)^2``, invariant to rescaling the
    set's ``I / L``; zero-mean sets are left out (:func:`_pearson`). Fallbacks and
    ``phi`` as above. Its record adds ``estimator``, ``dof_kind`` (pooled degrees
    of freedom per kind) and ``references`` (per class: sets, single-unit sets,
    zero-mean sets) of each level; the legacy record is unchanged."""
    if estimator not in ("legacy", "normalized"):
        raise ValueError(f"estimator must be 'legacy' or 'normalized', got {estimator!r}")
    norm = estimator == "normalized"
    S, K = np.asarray(S, dtype=np.float64), np.asarray(K, dtype=np.float64)
    cls = np.asarray(cls, dtype=np.int64)
    n_cls = len(CLASS_NAMES)
    key = (np.asarray(kind, dtype=np.int64) * _IDX + np.asarray(index, dtype=np.int64)) * n_cls
    _, chain = np.unique(key + cls, return_inverse=True)
    _, win = np.unique(np.asarray(window), return_inverse=True)
    _, blk = np.unique(np.asarray(block), return_inverse=True)
    n_w, n_b = int(win.max()) + 1, int(blk.max()) + 1
    chain_win = chain * n_w + win
    ss_b, dof_b, cnt_b = _pearson(S, K, chain * n_b + blk, chain_win, cls, n_cls, normalized=norm)
    ss_w, dof_w, cnt_w = _pearson(S, K, chain_win, chain, cls, n_cls, normalized=norm)
    phi_blk, src_b = _with_kind_fallback(ss_b, dof_b)
    phi_win, src_w = _with_kind_fallback(ss_w, dof_w)
    phi = [
        max([1.0] + [v for v in (b, w) if v is not None])
        for b, w in zip(phi_blk, phi_win, strict=True)
    ]
    out: dict[str, Any] = dict(
        classes=list(CLASS_NAMES),
        phi_blk=phi_blk,
        phi_win=phi_win,
        phi=phi,
        eta=[1.0 / p for p in phi],
        dof=dict(blk=dof_b.astype(int).tolist(), win=dof_w.astype(int).tolist()),
        phi_source=dict(blk=src_b, win=src_w),
        rule="chain = (kind, index, class); T = S / K over a set of frames; phi_blk = pooled "
        "sum K_B (T_B - Tbar_chain,window)^2 / sum (n_B - 1) over time blocks; phi_win = pooled "
        "sum K_W (T_W - Tbar_chain)^2 / sum (n_W - 1) over windows; classes under "
        f"{QSL_MIN_DOF} dof take their kind's pooled value; phi = max(1, phi_blk, phi_win)",
    )
    if not norm:
        return out
    n_line = len(ORDER_GROUPS)
    out.update(
        estimator="normalized",
        dof_kind={
            lvl: dict(line=int(d[:n_line].sum()), gap=int(d[n_line:].sum()))
            for lvl, d in (("blk", dof_b), ("win", dof_w))
        },
        references=dict(blk=cnt_b, win=cnt_w),
        rule="normalised (amendment 26): per reference set r (chain-window for blocks, chain "
        "for windows) G_r = (K_r + 1)/K_r sum_u K_u (T_u/Tbar_r - 1)^2, K_r = sum_u K_u; "
        "zero-mean sets left out; phi_level = sum G_r / sum (n_r - 1) per class; classes "
        f"under {QSL_MIN_DOF} dof take their kind's pooled value; phi = max(1, phi_blk, "
        "phi_win)",
    )
    return out
