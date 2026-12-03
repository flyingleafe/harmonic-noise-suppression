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


# ── amendment 26: the normalised (level-invariant) estimator ──


def _cols(rows: dict[str, np.ndarray]) -> list[np.ndarray]:
    return [rows[k] for k in ("S", "K", "kind", "index", "cls", "window", "block")]


def test_normalized_pearson_hand_values() -> None:
    """One reference set, K = (1, 3), S = (2, 1): T = (2, 1/3), Tbar = 3/4.
    Normalised: (5/4) [1 (8/3 - 1)^2 + 3 (4/9 - 1)^2] = (5/4)(100/27) = 125/27;
    legacy: 1 (5/4)^2 + 3 (5/12)^2 = 25/12; one degree of freedom."""
    s, k = np.array([2.0, 1.0]), np.array([1.0, 3.0])
    unit, ref, cls = np.array([0, 1]), np.array([0, 0]), np.array([0, 0])
    ss, dof, cnt = GR._pearson(s, k, unit, ref, cls, 13, normalized=True)
    assert ss[0] == pytest.approx(125.0 / 27.0, rel=1e-14) and dof[0] == 1.0
    assert cnt["refs"][0] == 1 and cnt["single"][0] == 0 and cnt["zero_mean"][0] == 0
    ss, dof, _ = GR._pearson(s, k, unit, ref, cls, 13)
    assert ss[0] == pytest.approx(25.0 / 12.0, rel=1e-14) and dof[0] == 1.0


@pytest.mark.parametrize("shapes", [(0.7, 2.6), (3.0, 3.0), (0.2, 11.0)])
def test_normalized_pearson_is_centred_under_gamma_null(shapes) -> None:
    """Two independent gamma totals of shapes (a, b), common scale: the share
    D = S_1 / (S_1 + S_2) ~ Beta(a, b) and the set's normalised term is
    (K+1)/K (K^2 [D^2/a + (1-D)^2/b] - K), K = a + b; its expectation by
    quadrature is n - 1 = 1 (the scale cancels exactly)."""
    from scipy import integrate, stats

    a, b = shapes
    kk = a + b

    def term(d: float) -> float:
        return (kk + 1.0) / kk * (kk**2 * (d * d / a + (1.0 - d) ** 2 / b) - kk)

    val, _ = integrate.quad(lambda d: term(d) * stats.beta.pdf(d, a, b), 0.0, 1.0,
                            limit=400, epsabs=0.0, epsrel=1e-12)  # fmt: skip
    assert val == pytest.approx(1.0, rel=1e-8)
    # the same term from _pearson at a share d, any common scale
    for d, scale in ((0.3, 1.0), (0.3, 1e4), (0.85, 2.5e-3)):
        s = scale * np.array([d, 1.0 - d])
        ss, _, _ = GR._pearson(s, np.array([a, b]), np.array([0, 1]), np.zeros(2, int),
                               np.zeros(2, int), 13, normalized=True)  # fmt: skip
        assert ss[0] == pytest.approx(term(d), rel=1e-12)


def _rescaled(rows: dict[str, np.ndarray], key: np.ndarray) -> dict[str, np.ndarray]:
    """``rows`` with S of every distinct ``key`` multiplied by its own factor."""
    _, inv = np.unique(key, return_inverse=True)
    fac = np.exp(np.sin(1.0 + 7.3 * np.arange(inv.max() + 1)) * 2.0)  # deterministic, 0.13-7.4
    return dict(rows, S=rows["S"] * fac[inv])


def test_normalized_dispersion_is_invariant_to_reference_rescaling() -> None:
    rows = _synthetic_rows(3, 0.25)
    base = GR.quasi_dispersion(*_cols(rows), estimator="normalized")
    legacy = GR.quasi_dispersion(*_cols(rows))
    chain = rows["cls"] * 10**6 + rows["index"]
    # per chain-window (the block level's reference sets): phi_blk unchanged
    cw = _rescaled(rows, chain * 100 + rows["window"])
    got = GR.quasi_dispersion(*_cols(cw), estimator="normalized")
    assert np.allclose(got["phi_blk"], base["phi_blk"], rtol=1e-12, atol=0.0)
    assert not np.allclose(GR.quasi_dispersion(*_cols(cw))["phi_blk"], legacy["phi_blk"],
                           rtol=1e-3)  # fmt: skip
    # per chain (the window level's reference sets): both levels unchanged
    ch = _rescaled(rows, chain)
    got = GR.quasi_dispersion(*_cols(ch), estimator="normalized")
    for key in ("phi_blk", "phi_win", "phi", "eta"):
        assert np.allclose(got[key], base[key], rtol=1e-12, atol=0.0)
    assert got["dof"] == base["dof"] and got["phi_source"] == base["phi_source"]


def test_normalized_dispersion_reports_zero_mean_sets() -> None:
    import warnings

    rows = _synthetic_rows(4, 0.0)
    sel = (rows["cls"] == 0) & (rows["index"] == 0) & (rows["window"] == 0)
    zero = {k: a[sel] for k, a in rows.items()}
    zero["S"] = np.zeros(sel.sum())
    zero["index"] = np.full(sel.sum(), 999)  # a new chain of class 0, one window, all S = 0
    both = {k: np.concatenate([rows[k], zero[k]]) for k in rows}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rec = GR.quasi_dispersion(*_cols(both), estimator="normalized")
        ref = GR.quasi_dispersion(*_cols(rows), estimator="normalized")
    n_blk = _N_FR // GR.BLOCK_FRAMES
    assert rec["references"]["blk"]["zero_mean"][0] == 1  # its one chain-window set
    assert rec["references"]["win"]["zero_mean"][0] == 1  # its one chain set
    assert rec["dof"]["blk"][0] == ref["dof"]["blk"][0]  # left out: no added dof ...
    assert rec["phi_blk"][0] == pytest.approx(ref["phi_blk"][0], rel=1e-12)  # ... nor numerator
    assert rec["references"]["blk"]["refs"][0] == ref["references"]["blk"]["refs"][0] + 1
    assert n_blk > 1 and np.all(np.isfinite(rec["phi"]))
    leg = GR.quasi_dispersion(*_cols(both))  # legacy keeps the set's degrees of freedom
    assert leg["dof"]["blk"][0] == ref["dof"]["blk"][0] + n_blk - 1


def test_legacy_record_is_the_default_and_unchanged() -> None:
    rows = _synthetic_rows(5, 0.25)
    a = GR.quasi_dispersion(*_cols(rows))
    b = GR.quasi_dispersion(*_cols(rows), estimator="legacy")
    assert a == b
    assert set(a) == {"classes", "phi_blk", "phi_win", "phi", "eta", "dof", "phi_source", "rule"}
    with pytest.raises(ValueError, match="estimator"):
        GR.quasi_dispersion(*_cols(rows), estimator="pearson")
