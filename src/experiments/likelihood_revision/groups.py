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
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "BLOCK_FRAMES",
    "CLASS_NAMES",
    "G0_BINS",
    "GAP",
    "LINE",
    "OMEGA_T",
    "ORDER_GROUPS",
    "GroupMap",
    "build_groups",
    "cell_kinds",
    "kappa",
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
