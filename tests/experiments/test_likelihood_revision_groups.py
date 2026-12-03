"""The cell -> group map of :mod:`experiments.likelihood_revision.groups` on a
hand-built frame; the QSL dispersion estimator on synthetic counted gammas."""

from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.likelihood_revision import groups as GR


def test_cell_kinds_hand_frame() -> None:
    df = 7.8125
    rps = np.array([[100.0], [100.0], [102.0], [98.0]])  # fbar 100, d 2
    f = np.array([100.0, 150.0, 210.0, 40.0, 2524.0, 2560.0])
    kind, index = GR.cell_kinds(f, rps, df)
    # 100: k=1, |0| <= 2 + 19.5; 150: k=2, |-50| > 4 + 19.5 -> gap 1;
    # 210: k=2, |10| <= 23.5; 40: k=0 -> gap 0; 2524: k=25, |24| <= 50 + 19.5;
    # 2560: k=26, |-40| <= 52 + 19.5
    assert kind[0].tolist() == [GR.LINE, GR.GAP, GR.LINE, GR.GAP, GR.LINE, GR.LINE]
    assert index[0].tolist() == [1, 1, 2, 0, 25, 26]


def test_time_blocks_remainders() -> None:
    fw = np.array([0] * 11 + [1] * 20 + [2] * 3)
    b = GR.time_blocks(fw)
    # window 0: 8 + 3 (3 < 4 joins) -> one block; window 1: 8, 8, 4 -> three; window 2: one
    assert b.tolist() == [0] * 11 + [1] * 8 + [2] * 8 + [3] * 4 + [4] * 3


def test_build_groups_and_classes() -> None:
    df = 7.8125
    freqs = np.arange(0, 400) * df
    band = (freqs >= 30) & (freqs <= 3000)
    n_c = 11  # 8 + 3: the remainder joins, one block
    fw = np.array([0] * n_c)
    rps = np.tile(np.array([[100.0], [100.0], [102.0], [98.0]]), (1, n_c))
    gm = GR.build_groups(fw, rps, freqs, band)
    assert gm.cell_group.shape == (n_c, int(band.sum()))
    assert gm.n_blocks == 1 and np.all(gm.group_block == 0)
    # every cell's group carries its kind and index
    kind, index = GR.cell_kinds(freqs[band], rps, df)
    assert np.array_equal(gm.group_kind[gm.cell_group], kind)
    assert np.array_equal(gm.group_index[gm.cell_group], index)
    assert gm.group_cells.sum() == gm.cell_group.size
    line = gm.group_kind == GR.LINE
    k = gm.group_index[line]
    expect = np.select([k <= 3, k <= 8, k <= 20, k <= 40], [0, 1, 2, 3], 4)
    assert np.array_equal(gm.group_class[line], expect)
    gap = ~line
    oct_ = np.clip(np.floor(np.log2(gm.group_freq[gap] / 31.25)), 0, 7).astype(int)
    assert np.array_equal(gm.group_class[gap], 5 + oct_)
    assert len(GR.CLASS_NAMES) == gm.n_classes == 13


def test_kappa() -> None:
    a = np.array([4.0, 2.0])
    assert np.allclose(GR.kappa(a, 8)[:, 0], a * 18 / 35 / 8)
    me = np.array([0.5, 4.0, 20.0])
    k = GR.kappa(a, 8, me)
    assert np.allclose(k[0], 4.0 * 18 / 35 * np.array([1.0, 4.0, 8.0]) / 8)


_N_CHAIN, _N_WIN, _N_FR, _N_CELL, _KAP = 100, 8, 32, 6, 0.4
_CLASSES = (0, 2, 7)  # line k1-3, line k9-20, gap 125-250 Hz


def _synthetic_rows(seed: int, gain_var: float) -> dict[str, np.ndarray]:
    """Frame-level rows of chains whose cells are counted gammas,
    ``kappa I / L ~ Gamma(kappa, 1)``, times a log-normal gain of mean 1 and log
    variance ``gain_var`` per (chain, time block)."""
    rng = np.random.default_rng(seed)
    shape = (len(_CLASSES), _N_CHAIN, _N_WIN, _N_FR)
    x = rng.gamma(_KAP, 1.0, (*shape, _N_CELL)).sum(axis=-1)
    blk = np.arange(_N_FR) // GR.BLOCK_FRAMES
    n_blk = _N_FR // GR.BLOCK_FRAMES
    sd = np.sqrt(gain_var)
    gain = np.exp(rng.normal(-0.5 * gain_var, sd, (*shape[:3], n_blk)))[..., blk]
    c, j, w, q = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    cls = np.asarray(_CLASSES)[c]
    return dict(
        S=(gain * x).ravel(), K=np.full(x.size, _KAP * _N_CELL),
        kind=np.where(cls < len(GR.ORDER_GROUPS), GR.LINE, GR.GAP).ravel(),
        index=(c * 1000 + j).ravel(), cls=cls.ravel(), window=w.ravel(),
        block=(w * n_blk + blk[q]).ravel(),
    )  # fmt: skip


def _dispersion(rows: dict[str, np.ndarray]) -> dict:
    return GR.quasi_dispersion(*(rows[k] for k in ("S", "K", "kind", "index", "cls", "window",
                                                   "block")))  # fmt: skip


def test_quasi_dispersion_of_counted_gammas_is_one() -> None:
    rec = _dispersion(_synthetic_rows(0, 0.0))
    for c in _CLASSES:
        assert rec["phi_source"]["blk"][c] == rec["phi_source"]["win"][c] == "class"
        assert rec["dof"]["blk"][c] == _N_CHAIN * _N_WIN * (_N_FR // GR.BLOCK_FRAMES - 1)
        assert rec["dof"]["win"][c] == _N_CHAIN * (_N_WIN - 1)
        assert abs(rec["phi_blk"][c] - 1.0) < 0.15
        assert abs(rec["phi_win"][c] - 1.0) < 0.15
        assert rec["eta"][c] == 1.0 / rec["phi"][c]
    # no rows: the kind's pooled value (line classes 0 and 2 / gap class 7)
    assert rec["phi_source"]["blk"][4] == "kind" and rec["phi_source"]["blk"][12] == "kind"


def test_quasi_dispersion_grows_with_a_block_gain() -> None:
    """A log-normal gain of log variance 0.25 per (chain, block): block totals
    ``T_B = g X``, ``Var T_B = e^v (1 + 1/K_B) - 1``, so both Pearson
    dispersions approach ``K_B Var T_B = e^v (K_B + 1) - K_B`` (window totals of
    independent, equally weighted blocks keep it)."""
    v = 0.25
    k_b = GR.BLOCK_FRAMES * _N_CELL * _KAP
    want = math.exp(v) * (k_b + 1.0) - k_b
    rec = _dispersion(_synthetic_rows(1, v))
    for c in _CLASSES:
        assert rec["phi_blk"][c] == pytest.approx(want, rel=0.15)
        assert rec["phi_win"][c] == pytest.approx(want, rel=0.15)
        assert rec["phi"][c] == max(rec["phi_blk"][c], rec["phi_win"][c])


def test_quasi_dispersion_small_class_takes_its_kind() -> None:
    rows = _synthetic_rows(2, 0.25)
    sel = (rows["cls"] == 7) & (rows["index"] % 1000 == 0) & (rows["window"] == 0)
    sel &= rows["block"] < 2  # one chain, one window, two blocks: 1 block dof, 0 window dof
    extra = {k: a[sel] for k, a in rows.items()}
    extra["cls"] = np.full(sel.sum(), 9)
    both = {k: np.concatenate([rows[k], extra[k]]) for k in rows}
    rec = _dispersion(both)
    assert rec["dof"]["blk"][9] == 1 and rec["dof"]["win"][9] == 0
    assert rec["phi_source"]["blk"][9] == rec["phi_source"]["win"][9] == "kind"
    for key in ("blk", "win"):  # 9 and the empty 12 both read the gap kind's pooled value
        assert rec[f"phi_{key}"][9] == rec[f"phi_{key}"][12]
        assert rec[f"phi_{key}"][9] == pytest.approx(rec[f"phi_{key}"][7], rel=0.05)
