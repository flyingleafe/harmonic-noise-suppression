"""The cell -> group map of :mod:`experiments.likelihood_revision.groups` on a
hand-built frame."""

from __future__ import annotations

import numpy as np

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
