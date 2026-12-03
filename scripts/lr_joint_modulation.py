#!/usr/bin/env python
"""Conditional AM/PM campaign: run frozen window units and reduce on a CPU allocation.

From a checkout with the archived fits staged (including Nov22's separate nuisance):
    PYTHONPATH=$PWD/src python scripts/lr_joint_modulation.py run --jobs 8
For independent jobs use `--mode real --case nov22` (or `--mode matched --case md2`,
etc.). After a successful run, push only that subtree with `scripts/r2sync.py push
results/likelihood_revision/joint-modulation/<mode>/<case>`. `reduce` with the same
selection reads saved training-window arrays and repeats reduction/held-out checks
without rerendering the training design.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lr_matched_modulation import CASES as MATCHED_CASES  # noqa: E402
from lr_matched_modulation import (  # noqa: E402
    FITS,
    TEST_SEEDS,
    THREAD_VARS,
    _threads,
    _truth,
    truth_unit,
)

from utils.gridrun import Unit, run_grid, unit_path  # noqa: E402

OUT = Path("results/likelihood_revision/joint-modulation")
REAL_CASES = (*MATCHED_CASES, "nov22")
CAL_SEEDS = (0, 1, 2)
MIXED_TOTAL = (0.035, 0.10, 0.18)
MIXED_FRACTION = (0.8, 0.2, 0.8)
PREDICTIVE_SEEDS = tuple(range(32, 40))
FEATURES = ("cluster_lag1", "phase_lag1", "phase_lag4", "closure_lag1")
REAL_ARM = "O0p"
REAL_ADAM_STEPS = 4000
N_WINDOWS = 8
REAL_SHA256 = {
    "d3hover": "af8880740f453155ea2b053ea3bb66b74c1ab3feb4f225bc9981d1cb00d3c84d",
    "md2": "71c39314614f77bd652127cd152caeb1f98f4e2993228729a1e81f095a95d2ea",
    "nov18": "29e9285dd95c234981694cb9dc397442c7dc41dc37840c9e8d35be442209cdca",
    "nov22": "dbf719eaacc2c397fdad84c4376655e481f831c7a39c2ec2587d65dcb1533620",
}
DRIVER_SOURCE = "scripts/lr_joint_modulation.py"
# The first campaign release (a608b7234d) has the same window generation
# contract. Its complete receipts can be reduced without rerunning the grid.
COMPATIBLE_GENERATION_DRIVERS = frozenset(
    {"f07c771f3f7aa6888b31f3100094947f09d176a43a0f2c92fa32916c42369e8f"}
)
# Numerical replay tolerances, not the scientific +0.30 dB decision margin.
# The archived spectra are float32 dB and the original forwards ran on CUDA.
REPLAY_DB = 1e-4
REPLAY_REL = 1e-6
# Log-spaced, continuous coordinates may differ by a few ulps across libm
# implementations. The discrete spectral bin axis must still match exactly.
GEOMETRIC_AXIS_MAX_ULP = 4


def _file_sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _array_sha(a: Any) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def _npz(path: Path, **kw: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **kw)
    tmp.replace(path)


def _uid(mode: str, case: str) -> str:
    return truth_unit(case) if mode == "matched" else f"{case}__{REAL_ARM}__adam__r0"


def _source_files(mode: str, case: str, fits: Path) -> tuple[Path, ...]:
    uid = _uid(mode, case)
    files = (fits / "raw" / f"{uid}.json",)
    return (*files, fits / "spectra" / f"{uid}.npz") if mode == "real" else files


def _reference(mode: str, case: str, fits: Path) -> tuple[dict, dict, dict]:
    from experiments.likelihood_revision import twin as T

    paths = _source_files(mode, case, fits)
    path = paths[0]
    row = json.loads(path.read_text())
    raw_sha = _file_sha(path)
    if mode == "matched":
        truth, payload = _truth(case, fits)
        payload_sha = truth["sha256"]
    else:
        if (row["case"], row["uid"], row["arm"], row["optimiser"], row["restart"]) != (
            case,
            _uid(mode, case),
            REAL_ARM,
            "adam",
            0,
        ):
            raise ValueError(f"{path}: expected the stock {REAL_ARM} Adam r0 archive")
        if (row["termination"], row["iterations"]) != ("steps", REAL_ADAM_STEPS):
            raise ValueError(f"{path}: expected {REAL_ADAM_STEPS} completed Adam steps")
        if raw_sha != REAL_SHA256[case]:
            raise ValueError(f"{path}: raw SHA256 {raw_sha} != frozen {REAL_SHA256[case]}")
        payload = row["payload"]
        payload_sha = T.payload_sha256(payload)
        # Older stock O0p archives predate the convention field; this arm is mean-only.
        if row["readouts"]["heldout"].get("convention", "mean") != "mean":
            raise ValueError(f"{path}: expected mean-power O0p held-out readouts")
    source = dict(
        uid=row["uid"],
        raw=str(path),
        raw_sha256=raw_sha,
        payload_sha256=payload_sha,
        rendered_reference_sha256=T.payload_sha256(payload),
        archive_git=row.get("git"),
    )
    if mode == "real":
        source.update(spectra=str(paths[1]), spectra_sha256=_file_sha(paths[1]))
    return row, payload, source


def _production_sources() -> dict[str, str]:
    files = [
        DRIVER_SOURCE,
        "scripts/lr_matched_modulation.py",
        "scripts/lr_fit.py",
        "src/utils/gridrun.py",
        *(
            f"src/data_processing/noise_model/{name}.py"
            for name in (
                "render",
                "v4",
                "ou",
                "lag",
                "floor",
                "resample",
                "spectrum",
                "params",
                "constants",
            )
        ),
        *(
            f"src/experiments/noise_model/{name}.py"
            for name in ("flight_v4", "v4_priors", "model", "spectrum", "supports")
        ),
        *(
            f"src/experiments/likelihood_revision/{name}.py"
            for name in (
                "data",
                "twin",
                "objective",
                "groups",
                "structure",
                "matched_modulation",
                "polar_moments",
                "polar_posterior",
            )
        ),
        "src/experiments/likelihood_revision/assets/inputs.json",
        "src/experiments/stochastic_fit/stage2.py",
    ]
    return {file: _file_sha(REPO / file) for file in files}


@lru_cache(maxsize=1)
def _windows(case: str) -> list:
    from experiments.likelihood_revision import data as D

    return D.load_windows(case, "fit")


def _check_case(cc: Any, payload: dict, source: dict) -> None:
    import numpy as np

    grid = cc.batch.grid
    pool, pr = payload["pool"], payload["params"]
    got = (
        cc.data.k_max,
        cc.batch.n_mics,
        cc.batch.n_rotors,
        cc.data.blades,
        int(grid.sr),
        int(grid.sr_work),
        cc.meta["band_hz"],
    )
    want = (
        pool["k_max"],
        payload["n_mics"],
        payload["n_rotors"],
        payload["blades"],
        payload["sr"],
        payload["front_end"]["sr_work"],
        payload["band_hz"],
    )
    if (
        got != want
        or cc.data.motor_orders.tolist() != pr["motor_orders"]
        or list(cc.data.mics) != payload["mics"]
    ):
        raise ValueError(
            f"{source['uid']}: forward grid / line families differ: {got!r} vs {want!r}"
        )
    # Reuse the case's actual fitted channel response, not a curve from evaluated audio.
    response = None if cc.gains is None else cc.gains.array_response()
    archived = pr["mic_response"]["array_response"]
    if response is None and archived is None:
        return
    if response is None or archived is None or response["rig"] != archived["rig"]:
        raise ValueError(
            f"{source['uid']}: channel-response presence or rig differs from the archive"
        )
    for key in ("band_hz", "gain_db"):
        np.testing.assert_allclose(
            np.asarray(response[key], dtype=np.float64),
            np.asarray(archived[key], dtype=np.float64),
            atol=1e-8,
            rtol=0,
            equal_nan=False,
            strict=True,
            err_msg=f"{source['uid']}: training response {key} differs from the archive",
        )


def _prepare(
    out: Path, mode: str, case: str, row: dict, base: dict, signature: dict, *, resume: bool
) -> dict:
    import numpy as np

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import matched_modulation as MM
    from experiments.likelihood_revision import structure as ST

    path, gain_path = out / "prepare.json", out / "gain.npz"
    if resume and path.is_file():
        saved = json.loads(path.read_text())
        if saved["signature"] != signature or saved["gain_sha256"] != _file_sha(gain_path):
            raise ValueError(
                f"{out}: input/source changed; run with --no-resume or use a new --out"
            )
        return saved
    cc = D.build_case(case, "fit")
    _check_case(cc, base, signature["reference"])
    wins = _windows(case)
    names = [w.name for w in wins]
    starts = [w.t0 for w in wins]
    if (
        len(wins) != N_WINDOWS
        or starts != list(D.CASE_SPECS[case].fit_starts)
        or names != list(cc.batch.members)
        or names != base["pool"]["members"]
        or any(a.t0 + a.dur > b.t0 for a, b in zip(wins, wins[1:]))
    ):
        raise ValueError(f"{case}: unexpected training windows or archived pool membership")
    grid = cc.batch.grid
    freqs = ST.freqs_hz(int(grid.sr))
    np.testing.assert_array_equal(freqs, np.asarray(grid.freqs_hz))
    one = np.ones((int(cc.batch.n_mics), 1, freqs.size))
    gain = (one if cc.gains is None else cc.gains.normalise(one, freqs))[:, 0, :]
    fo = row["readouts"]["fit_orders"]
    vis = MM.visible_orders(fo["exp"], fo["floor"], int(base["pool"]["k_max"]))
    _npz(gain_path, power_gain=gain, freqs_hz=freqs)
    prepared = dict(
        signature=signature,
        case=case,
        mode=mode,
        band_hz=cc.meta["band_hz"],
        gain_sha256=_file_sha(gain_path),
        channel_response=None if cc.gains is None else cc.gains.source,
        visible_orders=vis.tolist(),
        visibility_db=MM.VISIBLE_DB,
        labels=cc.meta["labels"],
        windows=[
            dict(
                name=w.name,
                recording=w.recording,
                start_s=w.t0,
                duration_s=w.dur,
                sr=w.sr,
                labels_sha256=_array_sha(w.rps),
                audio_sha256=_array_sha(w.audio),
            )
            for w in wins
        ],
    )
    _json(path, prepared)
    return prepared


def _replace_modulation(
    base: dict, pairs: Any, selected: Any, *, matched_rates: bool = False
) -> dict:
    import numpy as np

    from experiments.likelihood_revision import matched_modulation as MM
    from experiments.noise_model import v4_priors as V4

    pr = base["params"]
    old = pr["pedestal"]
    ped = {**old, **{key: list(old[key]) for key in MM.PED_KEYS}}
    kmax = len(old["sigma2_amp"])
    for j, (lo, hi) in enumerate(MM.CLASSES):
        if not selected[j] or lo > kmax:
            continue
        hi = min(hi, kmax)
        a, p = (float(x) for x in pairs[j])
        if not (math.isfinite(a) and math.isfinite(p) and a > 0 and p > 0):
            raise ValueError(f"invalid physical modulation for {lo}–{hi}: {(a, p)}")
        sl = slice(lo - 1, hi)
        n = hi - lo + 1
        ped["sigma2_amp"][sl] = [a] * n
        ped["sigma2_phase"][sl] = [p] * n
        if matched_rates:
            for key in ("gamma_amp_hz", "gamma_phase_hz"):
                ped[key][sl] = [MM.GAMMA_HZ] * n
        gp = np.asarray(ped["gamma_phase_hz"][sl])
        ped["width_phase_hz"][sl] = V4.pedestal_width(gp, np.full(n, p)).tolist()
    return {**base, "params": {**pr, "pedestal": ped}}


def _test_design() -> list[tuple[str, int, Any]]:
    import numpy as np

    from experiments.likelihood_revision import matched_modulation as MM

    def pairs(total: Any, fraction: Any) -> Any:
        f = np.asarray(fraction)
        return np.stack((total * f, total * (1.0 - f)), axis=1)

    return [
        (cond, seed, pairs(MM.TOTAL_S2, MM.CONDITIONS[cond]))
        for cond in ("testA", "testB")
        for seed in TEST_SEEDS
    ] + [("mixed_total", 8, pairs(np.asarray(MIXED_TOTAL), MIXED_FRACTION))]


def _root(seed: int, index: int) -> int:
    import numpy as np

    return int(np.random.SeedSequence([seed, 0, index]).generate_state(1)[0])


def _plan(window: Any, prep: dict, gain: Any) -> Any:
    import numpy as np

    from experiments.likelihood_revision.polar_moments import make_plan

    return make_plan(
        window,
        band_hz=tuple(prep["band_hz"]),
        visible_orders=np.asarray(prep["visible_orders"], dtype=int),
        gain=gain,
    )


def _render_observe(window: Any, plan: Any, payload: dict, root: int) -> Any:
    import numpy as np

    from data_processing.noise_model.render import render_noise
    from experiments.likelihood_revision import twin as T
    from experiments.likelihood_revision.polar_moments import observe

    # No floor/line taps, output rescaling, or evaluation-derived masks.
    audio = render_noise(payload, window.rps, sr=window.sr, n_mics=window.audio.shape[0], seed=root)
    audio = T.forward_transfer(audio, window.sr)
    if audio.shape != window.audio.shape or not np.all(np.isfinite(audio)):
        raise ValueError(f"{window.name}: invalid complete render at root {root}")
    return observe(plan, audio)


def _window_unit(unit: Unit) -> dict:
    _threads()
    import numpy as np

    from experiments.likelihood_revision import matched_modulation as MM
    from experiments.likelihood_revision.polar_moments import observe
    from experiments.likelihood_revision.polar_posterior import design_points

    p = unit.params
    out, mode, case, i = Path(p["out"]), p["mode"], p["case"], p["index"]
    prep_path = out / "prepare.json"
    prep = json.loads(prep_path.read_text())
    _, base, ref = _reference(mode, case, Path(p["fits"]))
    if prep["signature"]["reference"] != ref:
        raise ValueError(f"{case}: source changed after preparation")
    w = _windows(case)[i]
    info = prep["windows"][i]
    if (
        w.name != info["name"]
        or _array_sha(w.rps) != info["labels_sha256"]
        or _array_sha(w.audio) != info["audio_sha256"]
    ):
        raise ValueError(f"{case}: window {i} changed after preparation")
    with np.load(out / "gain.npz") as z:
        plan = _plan(w, prep, z["power_gain"])
    roots = {seed: _root(seed, i) for seed in (*CAL_SEEDS, *TEST_SEEDS, 8)}

    matched = mode == "matched"
    design = design_points()
    cal = np.empty((len(design), len(CAL_SEEDS), len(MM.CLASSES), len(FEATURES)))
    selected = (True,) * len(MM.CLASSES)
    for d, pairs in enumerate(design):
        payload = _replace_modulation(base, pairs, selected, matched_rates=matched)
        for s, seed in enumerate(CAL_SEEDS):
            cal[d, s] = _render_observe(w, plan, payload, roots[seed])
    if matched:
        tests = _test_design()
        fixed = {
            cond: MM.matched_payload(base, MM.order_fractions(MM.CONDITIONS[cond]))
            for cond in ("testA", "testB")
        }
        observations = np.stack(
            [
                _render_observe(
                    w,
                    plan,
                    fixed[cond]
                    if cond in fixed
                    else _replace_modulation(base, pairs, selected, matched_rates=True),
                    roots[seed],
                )
                for cond, seed, pairs in tests
            ]
        )
        obs_seeds = [seed for _, seed, _ in tests]
    else:
        observations = observe(plan, w.audio)
        obs_seeds = []
    dest = out / "arrays" / f"{unit.uid}.npz"
    _npz(dest, calibration=cal, observations=observations)
    return dict(
        uid=unit.uid,
        index=i,
        window=info,
        array=str(dest.relative_to(out)),
        array_sha256=_file_sha(dest),
        prepare_sha256=_file_sha(prep_path),
        calibration_roots=[roots[seed] for seed in CAL_SEEDS],
        observation_roots=[roots[seed] for seed in obs_seeds],
    )


def _collect(out: Path, prep: dict, units: list[Unit]) -> tuple[Any, Any, list]:
    import numpy as np

    from experiments.likelihood_revision.polar_posterior import design_points

    present, missing, cal, obs, rows = [], [], [], [], []
    obs_seeds = [s for _, s, _ in _test_design()] if prep["mode"] == "matched" else []
    prepare_sha = _file_sha(out / "prepare.json")
    cal_shape = (len(design_points()), len(CAL_SEEDS), 3, len(FEATURES))
    obs_shape = ((len(obs_seeds),) if obs_seeds else ()) + cal_shape[-2:]
    for i, unit in enumerate(units):
        json_file = unit_path(out, unit.uid)
        array_file = out / "arrays" / f"{unit.uid}.npz"
        try:
            if not json_file.is_file() or not array_file.is_file():
                raise FileNotFoundError("missing unit JSON or NPZ")
            if json_file.with_suffix(".err").is_file():
                raise ValueError("window render failed; see the grid traceback")
            row = json.loads(json_file.read_text())
            if (
                row["uid"] != unit.uid
                or row["index"] != i
                or row["window"] != prep["windows"][i]
                or row["prepare_sha256"] != prepare_sha
                or row["array_sha256"] != _file_sha(array_file)
                or row["calibration_roots"] != [_root(s, i) for s in CAL_SEEDS]
                or row["observation_roots"] != [_root(s, i) for s in obs_seeds]
            ):
                raise ValueError("unit provenance mismatch")
            with np.load(array_file) as z:
                c, o = z["calibration"], z["observations"]
            if (
                c.shape != cal_shape
                or o.shape != obs_shape
                or np.isinf(c).any()
                or np.isinf(o).any()
            ):
                raise ValueError(f"unexpected array shape or infinity: {c.shape}, {o.shape}")
        except (OSError, KeyError, ValueError) as e:
            missing.append(
                dict(uid=unit.uid, error=str(e), unit_error=json_file.with_suffix(".err").is_file())
            )
        else:
            present.append(unit.uid)
            cal.append(c)
            obs.append(o)
            rows.append(row)
    _json(
        out / "completeness.json",
        dict(expected=[u.uid for u in units], present=present, missing=missing),
    )
    if missing:
        raise ValueError(
            f"{out}: {len(missing)} incomplete windows; see completeness.json and raw/*.err"
        )
    return np.stack(cal), np.stack(obs), rows


def _score_one(result: dict, pair: Any, j: int) -> dict:
    d = result["default"]
    a, p = (float(x) for x in pair)
    f, total = a / (a + p), a + p
    estimate, estimated_total = d["fraction"][j], d["total"][j]
    if estimate is None or estimated_total is None:
        fraction_error, total_error, correct_side = None, None, False
    else:
        fraction_error = abs(estimate - f)
        total_error = abs(math.log(estimated_total / total))
        correct_side = (estimate - 0.5) * (f - 0.5) > 0.0
    return dict(
        truth=dict(a=a, p=p, fraction=f, total=total),
        available=fraction_error is not None,
        absolute_fraction_error=fraction_error,
        correct_side=correct_side,
        absolute_log_total_error=total_error,
        informed=d["informed"][j],
        start_compatible=d.get("start_compatible", [None] * 3)[j],
    )


def _score_primary(records: list[dict], method: str, j: int) -> dict:
    import numpy as np

    from experiments.likelihood_revision import matched_modulation as MM

    scores = [r[method]["scores"][j] for r in records]
    usable = [s for s in scores if s["available"]]
    n = len(usable)
    f = float(np.median([s["absolute_fraction_error"] for s in usable])) if n else None
    t = float(np.median([s["absolute_log_total_error"] for s in usable])) if n else None
    side = sum(s["correct_side"] for s in usable)
    return dict(
        median_absolute_fraction_error=f,
        median_absolute_log_total_error=t,
        correct_side=side,
        n_expected=len(scores),
        n_defined=n,
        n_abstained=len(scores) - n,
        n_informed=sum(s["informed"] is True for s in usable),
        n_start_compatible=sum(s["start_compatible"] is True for s in usable),
        n_deployable=sum(s["informed"] is True and s["start_compatible"] is True for s in usable),
        point_pass=(
            f is not None
            and t is not None
            and f <= MM.PASS_MEDIAN_ABS
            and side >= MM.PASS_SIDE
            and t <= math.log(2.0)
        ),
    )


def _matched(cal: Any, obs: Any) -> dict:
    from experiments.likelihood_revision.polar_posterior import fit_windows

    records = []
    methods = ("full", "radial_only")
    for j, (condition, seed, truth) in enumerate(_test_design()):
        o = obs[:, j]
        fits = (fit_windows(cal, o), fit_windows(cal, o, features=(0,), diagnostics=False))
        records.append(
            dict(
                condition=condition,
                seed=seed,
                **{
                    name: dict(
                        fit=fit, scores=[_score_one(fit, pair, c) for c, pair in enumerate(truth)]
                    )
                    for name, fit in zip(methods, fits)
                },
            )
        )
    return dict(
        primary={
            name: [_score_primary(records[:-1], name, j) for j in range(3)] for name in methods
        },
        test_records=records[:-1],
        mixed_total_out_of_design=records[-1],
    )


def _check_geometric_axis(actual: Any, archived: Any, name: str) -> float:
    import numpy as np

    a, b = np.asarray(actual), np.asarray(archived)
    if (
        a.shape != b.shape
        or a.dtype != np.float64
        or b.dtype != np.float64
        or not np.all(np.isfinite(a) & (a > 0))
        or not np.all(np.isfinite(b) & (b > 0))
    ):
        raise AssertionError(f"{name}: expected matching positive finite float64 axes")
    np.testing.assert_array_max_ulp(a, b, maxulp=GEOMETRIC_AXIS_MAX_ULP)
    return float(np.max(np.abs(a - b), initial=0.0))


def _check_nonmodulation(ch: Any, fit: Any, base: dict) -> float:
    import numpy as np

    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import v4_priors as V4

    pr, h = base["params"], base["hierarchy"]
    sh, fl, mic = pr["shaft"], pr["floor"], pr["mic_response"]
    m = fit.model
    v = m.values()
    expected = dict(
        p_a=pr["profile_aero_db"],
        p_m=pr["profile_motor_db"],
        pbar_a=h["pbar_aero_db"],
        pbar_m=h["pbar_motor_db"],
        c_a_full=h["c_aero_db"],
        c_m_full=h["c_motor_db"],
        alpha_a=pr["alpha_aero"],
        alpha_m=pr["alpha_motor"],
        sigma_nu=sh["sigma_nu_rad_s"],
        a_sigma=sh["a_sigma"],
        b0=fl["b0"],
        b1=fl["b1"],
        s=fl["static_rel"],
        z=fl["shape_z"],
    )
    for key, value in expected.items():
        np.testing.assert_allclose(
            v[key].detach().cpu().numpy(), value, rtol=1e-12, atol=1e-12, err_msg=key
        )
    np.testing.assert_allclose(
        m.ctrl_db().detach().cpu().numpy(), fl["ctrl_db"], atol=REPLAY_DB, rtol=0
    )
    floor_axis_diff = _check_geometric_axis(m.grid.floor.ctrl_hz, fl["ctrl_hz"], "floor controls")
    np.testing.assert_array_equal(ch.data.geometry_db, mic["geometry_db"])
    np.testing.assert_allclose(
        [float(m.mu), float(m.sigma_b)], [fl["mean_db"], fl["shape_sd_db"]], atol=REPLAY_DB, rtol=0
    )
    if (
        float(sh["lam_ref_per_s"]) != V4.FLIGHT_LAM
        or sh["b_lam"] != 0
        or fl["b_f_lo_hz"] != FV.B_F_LO_HZ
        or fl["b_f_ref_hz"] != FV.B_F_REF_HZ
    ):
        raise ValueError("archived shaft/floor law differs from the current v4 forward")
    return floor_axis_diff


def _predictive(
    out: Path, prep: dict, case: str, members: list, base: dict, deployed: dict | None
) -> tuple[dict, dict]:
    """Fixed-endpoint predictive check on new windows; independent of the fit."""
    import numpy as np
    from lr_fit import _finite

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision.polar_moments import observe

    def summary(obs: Any, draws: Any) -> dict:
        good = np.isfinite(draws)
        n = good.sum(axis=0)
        mean = np.divide(
            np.sum(draws, axis=0, where=good), n, out=np.full_like(obs, np.nan), where=n > 0
        )
        sq = np.sum((draws - mean) ** 2, axis=0, where=good)
        sd = np.sqrt(np.divide(sq, n - 1, out=np.full_like(obs, np.nan), where=n > 1))
        # Repeated identical non-binary floats can round away from their own mean.
        lo = np.min(draws, axis=0, where=good, initial=np.inf)
        hi = np.max(draws, axis=0, where=good, initial=-np.inf)
        sd[(n > 1) & (lo == hi)] = 0.0
        z = np.divide(obs - mean, sd, out=np.full_like(obs, np.nan), where=sd > 0)
        return _finite(dict(mean=mean, sd=sd, finite_draws=n, standardized_residual=z))

    wins = D.load_windows(case, "heldout")
    spec = D.CASE_SPECS[case]
    if [w.name for w in wins] != members or [w.t0 for w in wins] != list(spec.heldout_starts):
        raise ValueError(f"{case}: predictive windows differ from held-out scorer's windows")
    with np.load(out / "gain.npz") as a:
        gain = a["power_gain"]
    refs = {"baseline": base}
    if deployed is not None:
        refs["deployable"] = deployed
    arrays = {f"polar_{k}": [] for k in ("observed", "roots", *refs)}
    records = []
    for i, w in enumerate(wins):
        plan = _plan(w, prep, gain)
        obs = observe(plan, w.audio)
        roots = [_root(seed, i) for seed in PREDICTIVE_SEEDS]
        arrays["polar_observed"].append(obs)
        arrays["polar_roots"].append(roots)
        predictions = {}
        for name, payload in refs.items():
            draws = np.stack([_render_observe(w, plan, payload, root) for root in roots])
            arrays[f"polar_{name}"].append(draws)
            predictions[name] = summary(obs, draws)
        records.append(
            dict(
                name=w.name,
                recording=w.recording,
                start_s=w.t0,
                duration_s=w.dur,
                sr=w.sr,
                labels_sha256=_array_sha(w.rps),
                audio_sha256=_array_sha(w.audio),
                render_roots=roots,
                observed=_finite(obs),
                observed_finite=np.isfinite(obs).tolist(),
                predictions=predictions,
            )
        )
    return (
        dict(
            kind="fixed-endpoint predictive summaries, not integrated over parameter uncertainty",
            status="no_update" if deployed is None else "compared",
            features=list(FEATURES),
            training_visible_orders=prep["visible_orders"],
            seeds=list(PREDICTIVE_SEEDS),
            windows=records,
            coverage_test=False,
        ),
        dict(
            polar_seeds=np.asarray(PREDICTIVE_SEEDS), **{k: np.stack(v) for k, v in arrays.items()}
        ),
    )


def _bench_support(ped: dict, covered: tuple[bool, ...]) -> dict:
    """Admissibility of the unclipped raw candidate under the independent v4 caps."""
    import numpy as np

    from experiments.likelihood_revision.matched_modulation import CLASSES
    from experiments.noise_model import v4_priors as V4

    a, p, width = (np.asarray(ped[k]) for k in ("sigma2_amp", "sigma2_phase", "width_phase_hz"))
    classes = []
    for (lo, hi), own_coverage in zip(CLASSES, covered, strict=True):
        if not own_coverage or lo > a.size:
            classes.append(None)
            continue
        hi = min(hi, a.size)
        orders = np.arange(lo, hi + 1)
        sl = slice(lo - 1, hi)
        caps = V4.amp_cap(orders)
        failures = dict(
            amplitude_variance=orders[a[sl] > caps].tolist(),
            phase_variance=orders[p[sl] > V4.PHASE_SIGMA2_MAX].tolist(),
            phase_width=orders[width[sl] > V4.W_MAX_HZ].tolist(),
        )
        classes.append(
            dict(
                admissible=not any(failures.values()),
                orders=orders.tolist(),
                am_caps=caps.tolist(),
                max_phase_width_hz=float(width[sl].max()),
                failing_orders=failures,
            )
        )
    return dict(
        phase_variance_cap_rad2=V4.PHASE_SIGMA2_MAX,
        phase_width_cap_hz=V4.W_MAX_HZ,
        classes=classes,
    )


def _half_reproducibility(halves: dict) -> dict:
    """A diagnostic, not an adoption gate or evidence of absolute correctness."""
    fraction_max, ratio_max = 0.20, 2.0
    comparison = halves["comparison"]
    compatible = (
        [None] * 3
        if comparison is None
        else [
            None
            if f is None or a is None or p is None
            else f <= fraction_max and max(a, p) <= ratio_max
            for f, a, p in zip(
                comparison["fraction_spread"],
                comparison["am_ratio"],
                comparison["pm_ratio"],
                strict=True,
            )
        ]
    )
    return dict(
        status=halves["status"],
        fraction_max_difference=fraction_max,
        component_max_ratio=ratio_max,
        comparison=comparison,
        compatible=compatible,
        adoption_gate=False,
    )


def _real_readouts(out: Path, prep: dict, row: dict, base: dict, result: dict) -> dict:
    import lr_fit as LF
    import numpy as np
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import matched_modulation as MM
    from experiments.likelihood_revision.objective import Fit
    from experiments.noise_model import flight_v4 as FV

    case = prep["case"]
    source = prep["signature"]["reference"]
    d = result["default"]
    pairs = list(zip(d["a"], d["p"], strict=True))
    covered = tuple(
        a is not None and p is not None and n > 0
        for (a, p), n in zip(pairs, d["n_windows"], strict=True)
    )
    raw_pay = _replace_modulation(base, pairs, covered)
    physical = _bench_support(raw_pay["params"]["pedestal"], covered)
    adopted = tuple(
        check is not None and check["admissible"] and i is True and s is True
        for check, i, s in zip(
            physical["classes"], d["informed"], d["start_compatible"], strict=True
        )
    )
    main_pay = raw_pay if adopted == covered else _replace_modulation(base, pairs, adopted)

    ch = D.build_case(case, "heldout")
    _check_case(ch, base, source)
    fit = Fit.from_payload(ch, REAL_ARM, base)
    with torch.no_grad():
        floor_axis_diff = _check_nonmodulation(ch, fit, base)
    ro = row["readouts"]["heldout"]
    vis = LF._visible(ro["order_exp"], ro["order_floor"], int(base["pool"]["k_max"]))
    keep = vis - 1

    def forward(payload: dict) -> tuple[dict, Any, Any]:
        # An exact fixed law on the common model. Merely passing a modified payload to
        # Fit.from_payload would silently reinsert training-held AM (and rebox PM).
        fit.model.ped = FV.pedestal_lag(fit.model.grid, payload["params"]["pedestal"])
        readout, power, freqs = LF._heldout_readouts(fit, ch, "mean")
        return readout, 10.0 * np.log10(power), freqs

    def v4(r: dict) -> float | None:
        p, e = np.asarray(r["order_obs"]), np.asarray(r["order_exp"])
        return (
            float(np.sqrt(np.mean((10.0 * np.log10(p[keep] / e[keep])) ** 2)))
            if keep.size
            else None
        )

    # Fail before any counterfactual scoring if current supports/decoded baseline do not replay.
    replay, base_db, freqs = forward(base)
    if replay["n_cells"] != ro["n_cells"] or replay["nyquist_ok"] != ro["nyquist_ok"]:
        raise ValueError(f"{case}: archived held-out cell count / Nyquist check differs")
    for key in ("order_obs", "order_exp", "order_floor"):
        np.testing.assert_allclose(replay[key], ro[key], rtol=REPLAY_REL, atol=0, err_msg=key)
    for key in ("v3", "third_octave_err_db"):
        np.testing.assert_allclose(replay[key], ro[key], rtol=0, atol=REPLAY_DB, err_msg=key)
    octave_axis_diff = _check_geometric_axis(
        replay["third_octave_hz"], ro["third_octave_hz"], "third-octave centres"
    )
    with np.load(source["spectra"]) as z:
        np.testing.assert_array_equal(freqs, z["freqs_hz"])
        archived_db = z["heldout_db"]
    np.testing.assert_allclose(
        base_db, archived_db, rtol=0, atol=REPLAY_DB, err_msg="archived heldout_db"
    )
    base_v3, base_v4 = replay["v3"], v4(replay)
    archive_v4 = v4(ro)
    if base_v4 is not None and archive_v4 is not None:
        np.testing.assert_allclose(
            base_v4, archive_v4, rtol=0, atol=REPLAY_DB, err_msg="archived V4"
        )
    baseline_ped = base["params"]["pedestal"]

    def update(candidate: dict, mask: tuple[bool, ...]) -> tuple[dict, Any]:
        ped = candidate["params"]["pedestal"]
        changes = [np.asarray(ped[k]) != np.asarray(baseline_ped[k]) for k in MM.PED_KEYS]
        assert not changes[1].any() and not changes[3].any()  # native rate arrays held
        changed = np.flatnonzero(np.any(changes, axis=0)) + 1
        n_changed = sum(bool(np.any((changed >= lo) & (changed <= hi))) for lo, hi in MM.CLASSES)
        readout, db = forward(candidate)[:2] if n_changed else (replay, base_db)
        new_v3, new_v4 = readout["v3"], v4(readout)
        dv3 = new_v3 - base_v3
        dv4 = None if base_v4 is None or new_v4 is None else new_v4 - base_v4
        return dict(
            pedestal={key: ped[key] for key in MM.PED_KEYS},
            selected_classes=mask,
            n_changed_classes=n_changed,
            changed_orders=changed.tolist(),
            v3_db=new_v3,
            v4_db=new_v4,
            delta_v3_db=dv3,
            delta_v4_db=dv4,
            margin_pass=None if not n_changed or dv4 is None else max(dv3, dv4) <= LF.A2_MARGIN_DB,
        ), db

    raw, raw_db = update(raw_pay, covered)
    main, main_db = (raw, raw_db) if adopted == covered else update(main_pay, adopted)
    predictive, arrays = _predictive(
        out, prep, case, ch.meta["members"], base, main_pay if main["n_changed_classes"] else None
    )
    _npz(
        out / "heldout.npz",
        freqs_hz=freqs,
        baseline_db=base_db,
        raw_map_db=raw_db,
        deployable_db=main_db,
        observed_db=LF._band_db(ch.batch.power.mean(dim=0), fit.groups.band_idx),
        **arrays,
    )
    return dict(
        conditional_on="one stock training-only O0p Adam r0 nuisance fit; no real truth",
        convention="mean",
        main="deployable",
        margin_db=LF.A2_MARGIN_DB,
        v4_orders=vis.tolist(),
        baseline=dict(
            v3_db=base_v3, v4_db=base_v4, pedestal={k: baseline_ped[k] for k in MM.PED_KEYS}
        ),
        baseline_replay=dict(
            archive_v3_db=ro["v3"],
            archive_v4_db=archive_v4,
            max_abs_spectrum_db=float(np.max(np.abs(base_db - archived_db))),
            spectrum_tolerance_db=REPLAY_DB,
            order_power_rtol=REPLAY_REL,
            geometric_axis_max_ulp=GEOMETRIC_AXIS_MAX_ULP,
            floor_control_max_difference_hz=floor_axis_diff,
            third_octave_max_difference_hz=octave_axis_diff,
            nonmodulation_verified=True,
        ),
        raw_map=raw,
        deployable=main,
        heldout_windows=ch.meta["members"],
        array="heldout.npz",
        physical_support=physical,
        posterior_predictive=predictive,
    )


def _summary_md(result: dict) -> str:
    from experiments.likelihood_revision.matched_modulation import CLASSES

    def show(x: Any) -> str:
        return "—" if x is None else f"{x:.4g}" if isinstance(x, float) else str(x)

    def row(*xs: Any) -> str:
        return "| " + " | ".join(show(x) for x in xs) + " |"

    lines = [
        f"# Joint modulation — {result['case']}, {result['mode']}",
        "",
        "One record per nonoverlapping window; conditional generalized summary posterior, not a full waveform posterior.",
        f"Source: `{result['prepare']['signature']['reference']['uid']}`. Full diagnostics in `summary.json`.",
        "",
    ]
    if result["mode"] == "matched":
        lines += [
            "| Fit | Orders | Defined | Median absolute f error | Correct side / 8 | Median absolute log total error | Informed | Start-compatible | Both | Point pass |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for name, classes in result["fit"]["primary"].items():
            for (lo, hi), c in zip(CLASSES, classes):
                lines.append(
                    row(
                        name,
                        f"{lo}–{hi}",
                        c["n_defined"],
                        c["median_absolute_fraction_error"],
                        c["correct_side"],
                        c["median_absolute_log_total_error"],
                        c["n_informed"] if name == "full" else None,
                        c["n_start_compatible"] if name == "full" else None,
                        c["n_deployable"] if name == "full" else None,
                        c["point_pass"],
                    )
                )
        lines += [
            "",
            "Mixed totals (seed 8; not a coverage test):",
            "",
            "| Fit | Orders | Absolute f error | Absolute log total error | Same side |",
            "|---|---|---:|---:|---|",
        ]
        mixed = result["fit"]["mixed_total_out_of_design"]
        for name in ("full", "radial_only"):
            for (lo, hi), s in zip(CLASSES, mixed[name]["scores"]):
                lines.append(
                    row(
                        name,
                        f"{lo}–{hi}",
                        s["absolute_fraction_error"],
                        s["absolute_log_total_error"],
                        s["correct_side"],
                    )
                )
    else:
        d = result["fit"]["default"]
        held = result["heldout"]
        lines += [
            "Conditional on one training-only Adam nuisance fit, with no planted truth.",
            "",
            "| Orders | AM variance | PM variance | f | Total | Windows | Informed | Start-compatible | V4-admissible | Odd/even compatible |",
            "|---|---:|---:|---:|---:|---:|---|---|---|---|",
        ]
        for j, (lo, hi) in enumerate(CLASSES):
            physical = held["physical_support"]["classes"][j]
            lines.append(
                row(
                    f"{lo}–{hi}",
                    *(
                        d[k][j]
                        for k in (
                            "a",
                            "p",
                            "fraction",
                            "total",
                            "n_windows",
                            "informed",
                            "start_compatible",
                        )
                    ),
                    None if physical is None else physical["admissible"],
                    result["training_half_reproducibility"]["compatible"][j],
                )
            )
        lines += [
            "",
            "Odd/even training-half reproducibility: |Δf| ≤ 0.20 and both components within a factor of 2. This is not an adoption gate or a truth check.",
            "",
            "Held-out V4 uses the baseline's fixed visible orders. Deployable (main) changes only physically admissible, informed, start-compatible classes; the raw MAP is not clipped.",
            "",
            "| Forward | V3 dB | V4 dB | ΔV3 dB | ΔV4 dB | Changed classes | +0.30 dB gate |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for name in ("baseline", "raw_map", "deployable"):
            h = held[name]
            lines.append(
                row(
                    name,
                    h["v3_db"],
                    h["v4_db"],
                    h.get("delta_v3_db"),
                    h.get("delta_v4_db"),
                    h.get("n_changed_classes"),
                    h.get("margin_pass"),
                )
            )
        lines += [
            "",
            "Held-out polar predictive check (fixed endpoints, two windows; not a coverage test): "
            f"`{held['posterior_predictive']['status']}`. See per-window means, SDs, finite counts, "
            "and standardized residuals in `summary.json`.",
        ]
        lines += [
            "",
            "A fitted pair is shared by the whole class; invisible orders are not separately measured.",
        ]
        if not held["deployable"]["n_changed_classes"]:
            lines += ["", "No deployable change; no noninferiority pass is claimed."]
    return "\n".join(lines) + "\n"


def _reduce(
    out: Path, prep: dict, row: dict, base: dict, units: list[Unit], reduction_driver_sha256: str
) -> None:
    import numpy as np

    from experiments.likelihood_revision.polar_posterior import design_points, fit_windows

    mode, case = prep["mode"], prep["case"]
    cal, obs, window_rows = _collect(out, prep, units)
    matched = mode == "matched"
    tests = _test_design() if matched else []
    _npz(
        out / "calibration.npz",
        calibration=cal,
        observations=obs,
        design=design_points(),
        features=np.asarray(FEATURES),
        calibration_seeds=np.asarray(CAL_SEEDS),
        windows=np.asarray([x["name"] for x in prep["windows"]]),
        observation_conditions=np.asarray([c for c, _, _ in tests] if matched else ["real"]),
        observation_seeds=np.asarray([s for _, s, _ in tests], dtype=int),
    )
    result = dict(
        mode=mode,
        case=case,
        prepare=prep,
        reduction_driver_sha256=reduction_driver_sha256,
        windows=window_rows,
        array="calibration.npz",
        calibration_shape=list(cal.shape),
        observation_shape=list(obs.shape),
        features=list(FEATURES),
        calibration_axes=["window", "design", "calibration_seed", "class", "feature"],
        observation_axes=["window", *(["test"] if matched else []), "class", "feature"],
        observation_available_windows=np.isfinite(obs).sum(axis=0).tolist(),
    )
    if matched:
        result["fit"] = _matched(cal, obs)
    else:
        fit = fit_windows(cal, obs)
        result["fit"] = fit
        result["training_half_reproducibility"] = _half_reproducibility(fit["halves"])
        result["heldout"] = _real_readouts(out, prep, row, base, fit)
    _json(out / "summary.json", result)
    md = _summary_md(result)
    (out / "summary.md").write_text(md)
    print(md, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("command", choices=("run", "reduce"))
    ap.add_argument("--mode", choices=("both", "matched", "real"), default="both")
    ap.add_argument(
        "--case", action="append", choices=REAL_CASES, help="repeat to select multiple cases"
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fits", type=Path, default=FITS)
    ap.add_argument("--nov22-fits", type=Path, default=OUT / "nuisance")
    ap.add_argument("--jobs", type=int, default=4, help="CPU workers allocated to this job")
    ap.add_argument(
        "--no-resume", action="store_true", help="replace preparation and rerender window units"
    )
    ap.add_argument(
        "--generation-driver-sha256", help="explicitly reuse a compatible archived driver in reduce"
    )
    args = ap.parse_args()
    if args.jobs <= 0:
        ap.error("--jobs must be positive")
    if args.mode == "matched" and "nov22" in (args.case or []):
        ap.error("nov22 is real-only")
    if args.command == "reduce" and args.no_resume:
        ap.error("--no-resume is for run")
    if args.command == "run" and args.generation_driver_sha256 is not None:
        ap.error("--generation-driver-sha256 is for reduce")
    for key in THREAD_VARS:
        os.environ[key] = "1"
    selections = [
        (mode, case, args.nov22_fits if case == "nov22" else args.fits)
        for mode, cases in (("matched", MATCHED_CASES), ("real", REAL_CASES))
        if args.mode in ("both", mode)
        for case in cases
        if not args.case or case in args.case
    ]
    missing = [str(p) for m, c, f in selections for p in _source_files(m, c, f) if not p.is_file()]
    if missing:
        ap.error(
            "missing fixed prerequisite(s); stage the archived source(s) first:\n  "
            + "\n  ".join(missing)
        )
    _threads()
    sources = _production_sources()
    for mode, case, fits in selections:
        out = args.out / mode / case
        row, base, ref = _reference(mode, case, fits)
        signature = dict(reference=ref, source_sha256=sources)
        units = [
            Unit(
                f"window{i:02d}", dict(index=i, case=case, mode=mode, fits=str(fits), out=str(out))
            )
            for i in range(N_WINDOWS)
        ]
        if args.command == "run":
            prep = _prepare(out, mode, case, row, base, signature, resume=not args.no_resume)
            run_grid(
                units,
                _window_unit,
                out,
                jobs=min(args.jobs, N_WINDOWS),
                resume=not args.no_resume,
                mp_context="spawn",
                summary_name="grid.json",
            )
        else:
            prep = json.loads((out / "prepare.json").read_text())
            saved = prep["signature"]
            generated_by = args.generation_driver_sha256 or sources[DRIVER_SOURCE]
            allowed_drivers = COMPATIBLE_GENERATION_DRIVERS | {sources[DRIVER_SOURCE]}
            expected = dict(reference=ref, source_sha256={**sources, DRIVER_SOURCE: generated_by})
            if (
                generated_by not in allowed_drivers
                or saved != expected
                or prep["gain_sha256"] != _file_sha(out / "gain.npz")
            ):
                raise ValueError(f"{out}: reduction inputs do not match authenticated preparation")
        _reduce(out, prep, row, base, units, sources[DRIVER_SOURCE])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
