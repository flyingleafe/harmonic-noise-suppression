"""Twins against the forward at their own truth (:mod:`experiments.likelihood_revision.twin`,
``scripts/lr_twincheck.py``): on a tiny synthetic mono rig, the mean periodogram
of the rendered twin over a few seeds is the forward's expectation at the
planted truth (:func:`.twin.planted_payload`) within 0.5 dB in every octave,
and the planted floor is the rendered one exactly."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import groups as GR
from experiments.likelihood_revision import objective as OB
from experiments.likelihood_revision import twin as TW

SEEDS = (0, 1, 2, 3)
TOL_DB = 0.5


def _stub_windows(split: str) -> list[D.Window]:
    rng = np.random.default_rng(0 if split == "fit" else 1)
    n = 2 * D.SR
    starts = (10.0, 20.0) if split == "fit" else (30.0,)
    out = []
    for i, s in enumerate(starts):
        t = np.arange(n) / D.SR
        rps = np.stack([f + 4.0 * np.sin(2 * np.pi * 0.3 * t + r) for r, f in
                        enumerate((70.0, 74.0, 78.5, 66.0))])  # fmt: skip
        lines = sum(
            0.1 / k * np.sin(2 * np.pi * k * np.cumsum(rps[r]) / D.SR + r)
            for r in range(4)
            for k in range(1, 5)
        )
        audio = (lines + 0.01 * rng.standard_normal(n))[None, :]
        out.append(
            D.Window("d3set", split, "stub", s, 2.0, D.SR, audio, rps, f"stub_{split}{i}@{s:g}")
        )
    return out


@pytest.fixture(scope="module")
def rig():
    """``(truth payload, monkeypatch)``: a tiny D3SET-shaped mono case's own O0
    payload with a sanitized floor (``b0 = 3``, ``b1 = 0.5``, static share
    2.5e-3, flat at -45 dB), served as the incumbent."""
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "_d3_windows", _stub_windows)
    mp.setattr(D, "K_CAP", 4)
    try:
        cc = D.build_case("d3set", "fit", device="cpu")
        pay = OB.Fit(cc, "O0").payload()
        fl = pay["params"]["floor"]
        fl.update(b0=3.0, b1=0.5, static_rel=2.5e-3, mean_db=-45.0,
                  shape_z=np.zeros(len(fl["shape_z"])).tolist())  # fmt: skip
        fl["ctrl_db"] = np.full(len(fl["shape_z"]), -45.0).tolist()
        pay["pole_pairs"] = 0
        mp.setattr(TW, "incumbent_payload", lambda case: pay)
        yield pay
    finally:
        mp.undo()


def test_forward_transfer_is_the_forwards_render_transfer() -> None:
    from experiments.stochastic_fit.stage2 import render_transfer_power

    sr, n = D.SR, 4 * D.SR
    x = np.random.default_rng(0).standard_normal((8, n))
    y = TW.forward_transfer(x, sr)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    ratio = np.mean(np.abs(np.fft.rfft(y)) ** 2, axis=0) / np.mean(
        np.abs(np.fft.rfft(x)) ** 2, axis=0
    )
    t = render_transfer_power(f, sample_rate_work=32000, sample_rate_out=sr)
    for lo, hi in ((100.0, 4000.0), (4000.0, 7000.0), (7000.0, 7500.0), (7500.0, 7898.0)):
        m = (f >= lo) & (f < hi)
        assert 10 * np.log10(ratio[m].mean() / t[m].mean()) == pytest.approx(0.0, abs=0.05)


def test_planted_floor_is_the_rendered_floor(rig) -> None:
    cc = D.build_case("d3set", "fit", device="cpu", twin=TW.TwinSpec("A", 0))
    planted = TW.planted_payload(rig, cc)
    fit = OB.Fit.from_payload(cc, "O0", planted)
    ctrl = fit.model.ctrl_db().detach().numpy()
    np.testing.assert_allclose(ctrl, np.full(ctrl.size, -45.0), atol=1e-9)
    from data_processing.noise_model.v4 import FloorLaw

    law = FloorLaw.from_mapping(planted["params"]["floor"], band_lo_hz=planted["band_hz"][0])
    np.testing.assert_allclose(law.mean_db + law.ctrl_db(), ctrl, atol=1e-9)


@pytest.mark.slow
def test_twin_mean_periodogram_matches_forward(rig) -> None:
    n_oct = GR.N_OCTAVES
    per_seed = []
    for s in SEEDS:
        cc = D.build_case("d3set", "fit", device="cpu", twin=TW.TwinSpec("A", s))
        fit = OB.Fit.from_payload(cc, "O0", TW.planted_payload(rig, cc))
        fb = np.asarray(cc.batch.grid.freqs_hz)[fit.groups.band_idx]
        octv = np.clip(np.floor(np.log2(fb / GR.OCTAVE_BASE_HZ)).astype(int), 0, n_oct - 1)
        tot, cnt = np.zeros(n_oct), np.zeros(n_oct)
        with torch.no_grad():
            for _sl, r in fit.iter_ratios():
                rm = r.mean(dim=0).numpy()  # (n, Fb)
                tot += np.bincount(octv, weights=rm.sum(axis=0), minlength=n_oct)
                cnt += np.bincount(octv, minlength=n_oct) * rm.shape[0]
        per_seed.append(tot / np.maximum(cnt, 1))
    have = cnt > 0
    db = 10.0 * np.log10(np.mean(per_seed, axis=0)[have])
    assert np.all(np.abs(db) < TOL_DB), dict(
        zip(np.flatnonzero(have).tolist(), db.round(3).tolist())
    )
