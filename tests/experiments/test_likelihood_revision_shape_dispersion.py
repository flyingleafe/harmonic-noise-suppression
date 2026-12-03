"""Amendment 31 shape dispersion (:mod:`experiments.likelihood_revision.shape_dispersion`):
the standardised share, its invariance, the partitions, the scatter aggregation
and the gate, on deterministic hand-built inputs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.likelihood_revision import groups as GR
from experiments.likelihood_revision import shape_dispersion as SD


def _one_frame(freqs: np.ndarray, kind: np.ndarray, index: np.ndarray, n_frames: int = 1):
    return SD.frame_groups(
        np.broadcast_to(kind, (n_frames, kind.size)),
        np.broadcast_to(index, (n_frames, index.size)),
        freqs,
        np.zeros(n_frames, dtype=np.int64),
        np.zeros(n_frames, dtype=np.int64),
    )


@pytest.mark.parametrize("n", range(1, 9))
def test_partitions_by_frequency_rank(n: int) -> None:
    rank = np.arange(n)
    lower = SD.subset_mask(rank, np.full(n, n), "lower")
    central = SD.subset_mask(rank, np.full(n, n), "central")
    assert lower.tolist() == ([r < n // 2 for r in range(n)] if n >= 2 else [False] * n)
    want = [n // 4 <= r < n - n // 4 for r in range(n)] if n >= 4 else [False] * n
    assert central.tolist() == want
    if n >= 4:  # central keeps the middle; for n = 4..7: 2, 3, 2, 3 bins
        assert central.sum() == n - 2 * (n // 4)


def test_ranks_follow_frequency_not_bin_order() -> None:
    """Interleaved groups: each group's cells are ranked by their own frequency."""
    freqs = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    kind = np.array([GR.LINE, GR.GAP, GR.LINE, GR.GAP, GR.LINE, GR.LINE])
    index = np.array([1, 1, 1, 1, 1, 1])
    fg = _one_frame(freqs, kind, index)
    assert sorted(fg["n_bins"].tolist()) == [2, 4]
    line = fg["inv"][0] == fg["inv"][0, 0]
    assert fg["rank"][0][line].tolist() == [0, 1, 2, 3]
    assert fg["rank"][0][~line].tolist() == [0, 1]


@pytest.mark.parametrize("k_a,k_b", [(0.6, 1.8), (2.0, 2.0), (5.4, 0.9)])
def test_share_is_standardised_under_counted_gammas(k_a: float, k_b: float) -> None:
    """Independent Gamma(K_A), Gamma(K - K_A) with a common scale: the share is
    Beta(K_A, K - K_A), so z has mean 0 and variance 1 (Beta moments in closed
    form, and the same by quadrature on the smooth interior substitution)."""
    from scipy import integrate, stats

    k = k_a + k_b
    u = k_a / k
    sd = math.sqrt(u * (1 - u) / (k + 1))

    def z_of(share: float) -> float:
        return (share - u) / sd

    beta = stats.beta(k_a, k_b)
    mean, var = float(beta.mean()), float(beta.var())
    assert (mean - u) / sd == pytest.approx(0.0, abs=1e-14)
    assert (var + (mean - u) ** 2) / sd**2 == pytest.approx(1.0, rel=1e-13)
    # E[z^2] by quadrature in the CDF variable (no endpoint singularity)
    val, _ = integrate.quad(lambda p: z_of(float(beta.ppf(p))) ** 2, 0.0, 1.0, limit=400)
    assert val == pytest.approx(1.0, rel=1e-6)
    # shape_z on that share with K = k, K_A = k_a
    tot = dict(S=np.array([2.0]), K=np.array([k]), S_lower=np.array([2.0 * 0.3]),
               K_lower=np.array([k_a]))  # fmt: skip
    z, reason = SD.shape_z(tot, np.array([4]), "lower")
    assert reason.tolist() == [-1] and z[0] == pytest.approx(z_of(0.3), rel=1e-14)


def test_z_invariant_to_common_rescaling_of_a_group() -> None:
    """Any common factor on a group's (or a frame's) I / L leaves z unchanged,
    whatever the per-microphone and per-bin pattern inside the group."""
    rng = np.random.default_rng(7)
    n_frames, n_mics = 6, 3
    freqs = np.linspace(40.0, 400.0, 10)
    kind = np.array([GR.LINE] * 5 + [GR.GAP] * 5)
    index = np.array([2] * 5 + [2] * 5)
    fg = _one_frame(freqs, kind, index, n_frames)
    ratio = rng.gamma(0.7, 1.0, (n_mics, n_frames, freqs.size)) + 0.01
    kappa = rng.uniform(0.2, 1.5, (n_frames, 1))[None] * np.ones((n_mics, 1, freqs.size))
    fac_group = np.exp(rng.normal(0.0, 2.0, fg["kind"].size))  # one factor per group

    def zs(r: np.ndarray) -> dict[str, np.ndarray]:
        tot = SD.new_totals(fg["kind"].size)
        SD.accumulate(tot, fg, slice(0, n_frames), r, kappa)
        return {c: SD.shape_z(tot, fg["n_bins"], c)[0] for c in SD.CONTRASTS}

    base = zs(ratio)
    scaled = zs(ratio * fac_group[fg["inv"]][None])
    for c in SD.CONTRASTS:
        assert np.all(np.isfinite(base[c]))
        np.testing.assert_allclose(scaled[c], base[c], rtol=1e-12, atol=1e-12)
    # the z are not trivially zero: the cells differ
    assert np.max(np.abs(base["lower"])) > 0.1


def test_exact_kappa_weighting_and_skip_reasons() -> None:
    """Hand totals: S = sum kappa I/L over mics and bins; skips by reason."""
    freqs = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    kind = np.array([GR.LINE, GR.LINE, GR.LINE, GR.LINE, GR.GAP])  # line n=4, gap n=1
    index = np.array([1, 1, 1, 1, 1])
    fg = _one_frame(freqs, kind, index)
    ratio = np.array([[[1.0, 2.0, 3.0, 4.0, 5.0]], [[2.0, 2.0, 2.0, 2.0, 2.0]]])  # (2, 1, 5)
    kappa = np.full((1, 1, 1), 0.5)
    tot = SD.new_totals(fg["kind"].size)
    SD.accumulate(tot, fg, slice(0, 1), ratio, kappa)
    line = fg["inv"][0, 0]
    assert tot["S"][line] == pytest.approx(0.5 * (10 + 8))
    assert tot["K"][line] == pytest.approx(0.5 * 8)
    assert tot["S_lower"][line] == pytest.approx(0.5 * (3 + 4))
    assert tot["S_central"][line] == pytest.approx(0.5 * (5 + 4))
    z, reason = SD.shape_z(tot, fg["n_bins"], "lower")
    u, k = 0.5, 4.0
    assert z[line] == pytest.approx((3.5 / 9.0 - u) / math.sqrt(u * (1 - u) / (k + 1)))
    gap = 1 - line
    assert reason[gap] == 0 and np.isnan(z[gap])  # one bin: undefined, counted as "bins"
    zero = dict(tot, S=np.zeros_like(tot["S"]), S_lower=np.zeros_like(tot["S"]))
    _, r0 = SD.shape_z(zero, fg["n_bins"], "lower")
    assert r0[line] == 1


def _rows(z: list[float], window: list[int], block: list[int], cls: int = 0) -> dict:
    n = len(z)
    return dict(
        kind=np.zeros(n, dtype=np.int64),
        index=np.ones(n, dtype=np.int64),
        cls=np.full(n, cls, dtype=np.int64),
        window=np.asarray(window),
        block=np.asarray(block),
    )


def test_scatter_with_uneven_units_and_undefined_rows() -> None:
    """One chain: window 0 has blocks of 3 and 1 usable frames (a fourth frame is
    undefined), window 1 one block of 2. Block level: within window 0,
    zbar = (1 + 2 + 3 + 6)/4 = 3: 3 (2 - 3)^2 + 1 (6 - 3)^2 = 12, dof 1; window 1
    has one block (dof 0). Window level: zbar_W0 = 3, zbar_W1 = -1, overall
    zbar = (12 - 2)/6 = 5/3: 4 (4/3)^2 + 2 (8/3)^2 = 64/3, dof 1."""
    z = [1.0, 2.0, 3.0, math.nan, 6.0, -1.0, -1.0]
    fg = _rows(z, window=[0, 0, 0, 0, 0, 1, 1], block=[0, 0, 0, 0, 1, 2, 2])
    zz = dict(lower=np.asarray(z), central=np.full(len(z), math.nan))
    reason = dict(lower=np.where(np.isnan(z), 1, -1), central=np.zeros(len(z), dtype=np.int64))
    rec = SD.shape_dispersion(zz, reason, fg)
    lo = rec["contrasts"]["lower"]
    assert lo["blk"]["ss"][0] == pytest.approx(12.0) and lo["blk"]["dof"][0] == 1
    assert lo["win"]["ss"][0] == pytest.approx(64.0 / 3.0) and lo["win"]["dof"][0] == 1
    assert lo["n_frames"][0] == 6 and lo["skipped"]["zero_s"][0] == 1
    assert rec["contrasts"]["central"]["skipped"]["bins"][0] == len(z)
    # pooled over contrasts (central adds nothing), dof 1 < 8: the line kind's pooled value
    assert rec["source_blk"][0] == "kind" and rec["phi_blk"][0] == pytest.approx(12.0)
    assert rec["phi"][0] == pytest.approx(64.0 / 3.0) and rec["direct"][0] is False
    assert rec["scale"][0] == "win" and rec["measured"][0] is True
    # the gap kind has no rows: unmeasured, phi = 1
    gap = len(GR.ORDER_GROUPS)
    assert rec["measured"][gap] is False and rec["phi"][gap] == 1.0


def test_scatter_is_centred_for_independent_unit_variance() -> None:
    """Deterministic check of the reference centring: for z with a different mean
    per chain-window but identical within, every block deviation is zero."""
    n_w, n_b, per = 3, 4, 5
    window = np.repeat(np.arange(n_w), n_b * per)
    block = np.repeat(np.arange(n_w * n_b), per)
    z = np.repeat(np.array([10.0, -3.0, 0.5]), n_b * per)
    fg = _rows(z.tolist(), window.tolist(), block.tolist())
    rec = SD.shape_dispersion(dict(lower=z, central=z), dict(lower=np.full(z.size, -1),
                                                             central=np.full(z.size, -1)), fg)  # fmt: skip
    for c in SD.CONTRASTS:
        assert rec["contrasts"][c]["blk"]["ss"][0] == pytest.approx(0.0, abs=1e-12)
        assert rec["contrasts"][c]["blk"]["dof"][0] == n_w * (n_b - 1)
    assert rec["dof_blk"][0] == 2 * n_w * (n_b - 1)  # both contrasts pooled
    assert rec["source_blk"][0] == "class" and rec["phi_blk"][0] == pytest.approx(0.0, abs=1e-12)


def _state(phi: list[float], direct: list[bool], measured: list[bool] | None = None) -> dict:
    n = len(GR.CLASS_NAMES)
    return dict(phi=phi + [1.0] * (n - len(phi)), direct=direct + [False] * (n - len(direct)),
                measured=(measured or [True] * len(phi)) + [False] * (n - len(phi)))  # fmt: skip


def test_gate_requires_direct_excess_on_two_primaries_and_stability() -> None:
    hi = _state([3.0, 1.2], [True, False])
    lo = _state([1.4, 1.1], [False, False])
    cases = {
        "d3hover": dict(ok=True, start=hi, endpoint=_state([2.5, 1.3], [True, False])),
        "md2": dict(ok=True, start=hi, endpoint=hi),
        "nov18": dict(ok=True, start=lo, endpoint=lo),
        "nov22": dict(ok=True, start=lo, endpoint=lo),
    }
    prim, req = ("d3hover", "md2", "nov18"), tuple(cases)
    assert SD.gate(cases, primaries=prim, required=req)["verdict"] == "pass"
    # pooled excess does not count
    pooled = dict(cases, md2=dict(ok=True, start=_state([3.0], [False]),
                                  endpoint=_state([3.0], [False])))  # fmt: skip
    assert SD.gate(pooled, primaries=prim, required=req)["verdict"] == "fail"
    # any case outside a factor 2 between states fails
    unstable = dict(cases, nov22=dict(ok=True, start=_state([4.5], [True]),
                                      endpoint=_state([2.0], [True])))  # fmt: skip
    g = SD.gate(unstable, primaries=prim, required=req)
    assert g["verdict"] == "fail" and g["unstable_cases"] == ["nov22"]
    # a missing or mismatched case is unscored, never a pass
    missing = {k: v for k, v in cases.items() if k != "nov22"}
    assert SD.gate(missing, primaries=prim, required=req)["verdict"] == "unscored"
    bad = dict(cases, md2=dict(cases["md2"], ok=False))
    assert SD.gate(bad, primaries=prim, required=req)["verdict"] == "unscored"
    empty = dict(cases, nov18=dict(ok=True, start=_state([], []), endpoint=_state([], [])))
    assert SD.gate(empty, primaries=prim, required=req)["verdict"] == "unscored"
