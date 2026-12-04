"""Median-centred level arms (``SL2zp``): the mean-power readout convention."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import level as LV
from experiments.likelihood_revision import objective as OB

from .test_likelihood_revision_objective import _stub_windows


@pytest.fixture(scope="module")
def tiny_case():
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "_nov_windows", _stub_windows)
    mp.setattr(D, "K_CAP", 4)
    try:
        yield D.build_case("nov18", "fit", device="cpu")
    finally:
        mp.undo()


def _hyper(n_class: int, rng: np.random.Generator, common: bool) -> dict[str, torch.Tensor]:
    h = {
        "sl_log_v": torch.tensor(rng.normal(math.log(0.3), 0.5, n_class)),
        "sl_logit_rho": torch.tensor(rng.normal(0.0, 1.0, n_class)),
        "sl_log_phi": torch.tensor(rng.normal(0.0, 0.3, n_class)),
    }
    if common:
        h["sl_common"] = torch.tensor([math.log(0.05), 0.5, math.log(0.1), -0.3])
    return h


@pytest.mark.parametrize("common", [False, True])
def test_offset_turns_median_into_mean_centring(common: bool) -> None:
    rng = np.random.default_rng(3)
    n_frames, n_class = 12, 4
    frame_window = np.repeat([0, 1], n_frames // 2)
    rows = [
        (kind, idx, q, (idx + kind) % n_class)
        for q in range(n_frames)
        for kind in (0, 1)
        for idx in range(3)
        if rng.random() > 0.2
    ]
    kind, index, frame, cls = (np.asarray(c) for c in zip(*rows, strict=True))
    layout = LV.build_layout(kind, index, frame, cls, frame_window, n_class)
    hyper = _hyper(n_class, rng, common)
    K = torch.tensor(rng.uniform(5.0, 40.0, kind.size))
    S = K * torch.exp(torch.tensor(rng.normal(0.0, 0.4, kind.size)))
    off = LV.group_mean_log_offset(layout, hyper, common=common)
    med, _ = LV.level_nll(S, K, layout, hyper, common=common, centre="median")
    mean, _ = LV.level_nll(S * torch.exp(-off), K, layout, hyper, common=common, centre="mean")
    assert float(mean) == pytest.approx(float(med), rel=0.0, abs=1e-10)


def test_fit_mean_convention_is_the_mean_centred_model(tiny_case) -> None:
    fit = OB.Fit(tiny_case, "SL2zp")
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for t in fit.sl_hyper().values():
            t.add_(torch.tensor(rng.normal(0.0, 0.3, t.shape)))
    b = tiny_case.batch
    n = int(b.power.shape[1])
    with torch.no_grad():
        lam = fit.model.forward(fit._sub(slice(0, n))).index_select(-1, fit.band_idx)
    obs = b.power.index_select(-1, fit.band_idx)
    fac = fit.mean_power_factor()
    assert fac is not None
    fac_b = fac.index_select(-1, fit.band_idx)
    gid = torch.as_tensor(fit.cell_fg).reshape(-1)

    def totals(expect: torch.Tensor) -> torch.Tensor:
        cells = (fit.w_cell * (obs / expect).sum(dim=0)).reshape(-1)
        return torch.zeros(int(fit.k_fg.numel()), dtype=torch.float64).index_add(0, gid, cells)

    hyper, common = fit.sl_hyper(), fit.spec["common"]
    with torch.no_grad():
        med, _ = LV.level_nll(
            totals(lam), fit.k_fg, fit.layout, hyper, common=common, centre="median"
        )
        mean, _ = LV.level_nll(
            totals(lam * fac_b), fit.k_fg, fit.layout, hyper, common=common, centre="mean"
        )
    assert float(mean) == pytest.approx(float(med), rel=0.0, abs=1e-10)
    # the readout path applies exactly that factor; off the band it is 1
    e_mean, e_med = fit.expected_mic_mean(), fit.expected_mic_mean(convention="median")
    torch.testing.assert_close(e_mean, e_med * fac, rtol=1e-12, atol=0.0)
    off_band = np.setdiff1d(np.arange(fac.shape[-1]), fit.groups.band_idx)
    assert torch.all(fac[:, off_band] == 1.0)
    # payload offsets: 10 log10(exp((v_class + v_c(kind))/2)) dB
    offs = fit.payload()["sl"]["mean_power_offsets_db"]
    v = torch.exp(hyper["sl_log_v"]).detach().numpy()
    vc = torch.exp(hyper["sl_common"][0::2]).detach().numpy()
    assert offs["db"][0] == pytest.approx(10.0 / math.log(10.0) * 0.5 * (v[0] + vc[0]))
    assert offs["db"][-1] == pytest.approx(10.0 / math.log(10.0) * 0.5 * (v[-1] + vc[1]))


def test_mean_centred_arm_has_one_convention(tiny_case) -> None:
    fit = OB.Fit(tiny_case, "SL2p")
    assert fit.mean_power_factor() is None
    torch.testing.assert_close(
        fit.expected_mic_mean(), fit.expected_mic_mean(convention="median"), rtol=0.0, atol=0.0
    )
