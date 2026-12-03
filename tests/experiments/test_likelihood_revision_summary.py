"""``scripts/lr_fit.py summarize``: prior distance and the A1c count on fake units."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from experiments.noise_model import flight_v4 as FV
from experiments.noise_model import v4_priors as V4

K = 6
CTRL_HZ = [30.0, 100.0, 300.0, 7000.0]


@pytest.fixture(scope="module")
def lr_fit():
    path = Path(__file__).resolve().parents[2] / "scripts" / "lr_fit.py"
    spec = importlib.util.spec_from_file_location("lr_fit_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unit(restart: int, objective: float, *, b0: float, b1: float, s2_cap_orders: int) -> dict:
    """A fit unit with exactly the fields ``summarize`` reads: one rotor, K orders,
    the first ``s2_cap_orders`` orders with sigma2_phi at its cap."""
    s2 = np.full(K, 0.5)
    s2[:s2_cap_orders] = V4.PHASE_SIGMA2_MAX
    exp = [10.0] * K  # every order visible (10 log10(9) dB over the floor)
    return dict(
        uid=f"nov18__O0__lbfgs__r{restart}",
        case="nov18",
        arm="O0",
        optimiser="lbfgs",
        restart=restart,
        final_objective=objective,
        start_objective=objective + 100.0,
        termination="max_iter",
        iterations=10,
        evaluations=11,
        converged=False,
        s_per_eval=0.1,
        wall_s=1.0,
        device_name="cpu",
        payload=dict(
            blades=2,
            pool=dict(k_max=K, batch=dict(carrier_max_rev_s=70.0)),
            params=dict(
                alpha_aero=6.5,  # z = +1
                alpha_motor=0.0,
                profile_aero_db=[[-60.0] * K],
                pedestal=dict(sigma2_phase=s2.tolist(), width_phase_hz=[1.0] * K),
                floor=dict(
                    b0=b0,
                    b1=b1,
                    static_rel=math.exp(FV.STATIC_SHARE_LN[0] - 2.0),  # z = -2
                    ctrl_db=[-30.0] * len(CTRL_HZ),
                    ctrl_hz=CTRL_HZ,
                ),
                shaft=dict(
                    sigma_nu_rad_s=math.exp(sum(V4.FLIGHT_SIGMA_NU_LN)),  # z = +1
                    a_sigma=1.0,  # z = 0
                    f_ref_rev_s=80.0,
                ),
            ),
        ),
        readouts=dict(
            band_hz=[31.25, 7898.4375],
            min_rotor_rps=60.0,
            fit_orders=dict(exp=exp, floor=[1.0] * K),
            floor_check=dict(
                ctrl_hz=CTRL_HZ,
                # 30 Hz is clean (< 0.75 x 2 x 60 = 90 Hz), 7000 Hz too (> 6 x 70 = 420 Hz)
                model_minus_gap_db=[1.0, -20.0, -15.0, 2.0],
            ),
            heldout=dict(
                v1=-7.0,
                v2=None,
                v3=1.0,
                order_obs=[10.0] * K,
                order_exp=[10.0] * K,
            ),
        ),
    )


def test_prior_z_and_a1c(lr_fit) -> None:
    # r0: best; laws inside the prior, b > 0 everywhere, but 3 orders at the sigma2_phi cap
    # (fails S1, hence A1, but not A1c). r1: 0.3 dB away, b = 0 at both edges (law edge).
    # r2: 2 dB away, otherwise clean.
    rows = [
        _unit(0, -1000.0, b0=4.0, b1=0.5, s2_cap_orders=3),
        _unit(1, -999.0, b0=0.0, b1=0.0, s2_cap_orders=0),
        _unit(2, -998.0, b0=4.0, b1=0.5, s2_cap_orders=0),
    ]
    base = np.zeros((4, 5))
    spectra = {
        rows[0]["uid"]: {"heldout": base},
        rows[1]["uid"]: {"heldout": base + 0.3},
        rows[2]["uid"]: {"heldout": base + 2.0},
    }
    g = lr_fit._summarize_group(rows, spectra, np.arange(1, K + 1))
    g = lr_fit._summarize_group(rows, spectra, np.arange(1, K + 1), f_op=40.0)

    z = g["restarts"][0]["prior_z"]
    assert z["alpha_a"] == pytest.approx(1.0)
    assert z["alpha_m"] == pytest.approx(0.0)
    assert z["b0"] == pytest.approx(1.0)
    assert z["b1"] == pytest.approx(0.0)
    assert z["a_sigma"] == pytest.approx(0.0)
    assert z["ln_sigma_ref"] == pytest.approx(1.0)
    assert z["ln_s"] == pytest.approx(-2.0)
    # r1's b0 = b1 = 0: z = -3 and -2; b0 spans 4 prior sd over the restarts
    assert g["restarts"][1]["prior_z"]["b0"] == pytest.approx(-3.0)
    assert g["prior_spread_sd"]["b0"] == pytest.approx(4.0)
    assert g["compact"]["max_abs_z_median"] == pytest.approx(2.0)  # r0 2, r1 3, r2 2

    s0, s1 = g["restarts"][0]["sense"], g["restarts"][1]["sense"]
    assert s0["law_ok"] and not s0["S1"] and s0["pedestal_caps"]["sigma2_phi"] == 3
    assert not s1["law_ok"] and s1["law_hits"] == {"b_edge": 2}
    assert s0["s3c_max_abs_db"] == pytest.approx(2.0) and s0["S3c"] and not s0["S3"]
    assert s0["s3c_clean"] == [True, False, False, True]

    assert g["restarts"][1]["d_fn_db"] == pytest.approx(0.3)
    assert g["restarts_within_0p5db_and_sensible"] == 0  # A1: r0 fails S1, r1 S1/S2
    assert g["a1c_restarts"] == 1  # A1c: r0 only
    assert g["compact"]["law_caps"] == 2 and g["compact"]["pedestal_caps_median"] == 0.0

    # operating point f_op = 40 rev/s = f_ref / 2: one rotor at -60 dB, alpha_a 6.5,
    # a_sigma 1, static share e^-8 < 1e-2 (left out)
    op0, op1 = g["restarts"][0]["op"], g["restarts"][1]["op"]
    assert op0["level_db"][0] == pytest.approx(-60.0 + 65.0 * math.log10(0.5))
    assert op0["sigma_nu"] == pytest.approx(math.exp(sum(V4.FLIGHT_SIGMA_NU_LN)) / 2.0)
    b30 = 4.0 + 0.5 * math.log2(30.0 / 2000.0)
    assert op0["floor_db"][0] == pytest.approx(-30.0 + 10.0 * b30 * math.log10(0.5))
    assert op1["floor_db"] == pytest.approx([-30.0] * len(CTRL_HZ))  # b = 0
    assert g["op_consistency"]["level_median_db"] == pytest.approx(0.0)
