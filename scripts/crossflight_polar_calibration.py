"""Train-only conditional AM/PM fit on the native cross-flight generator.

The visibility pilot and posterior calibration use the selected unified payload
as-is (except the intervention on line profiles or AM/PM, respectively). Neither
pass loads data: callers supply only the sixteen staged training windows.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from resource import RUSAGE_CHILDREN, getrusage

import numpy as np
from lr_joint_modulation import CAL_SEEDS, _bench_support, _replace_modulation, _root
from threadpoolctl import threadpool_limits

from data_processing.noise_model.params import array_response_db
from data_processing.noise_model.render import render_noise
from experiments.likelihood_revision import groups
from experiments.likelihood_revision import matched_modulation as MM
from experiments.likelihood_revision import polar_moments as PM
from experiments.likelihood_revision import structure as ST
from experiments.likelihood_revision.data import Window

WINDOWS, SAMPLES = 16, 64_000
STEPS = range(5, 601, 5)
LINE_OFF_DB = 300.0


def _render(window: Window, payload: dict, root: int) -> np.ndarray:
    audio = render_noise(payload, window.rps, sr=window.sr, n_mics=window.audio.shape[0], seed=root)
    if audio.shape != window.audio.shape or not np.isfinite(audio).all():
        raise ValueError(f"{window.name}: invalid native render at seed {root}")
    return audio


def _floor_payload(base: dict) -> dict:
    # Keep the native train-supported rows/tapers and all RNG requests. Only
    # attenuate the two line families, identically in dB on every rotor/order.
    params = base["params"]
    return {
        **base,
        "params": {
            **params,
            **{
                key: (np.asarray(params[key]) - LINE_OFF_DB).tolist()
                for key in ("profile_aero_db", "profile_motor_db")
            },
        },
    }


def _visibility_window(
    window: Window, base: dict, floor: dict, roots: tuple[int, ...], gain: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    cpu = time.process_time()
    with threadpool_limits(limits=1):
        plan = PM.make_plan(window, band_hz=tuple(base["band_hz"]), visible_orders=(), gain=gain)
        n_frames = plan.frame_window.size
        select = (plan.kind == groups.LINE) & (plan.index <= MM.K_AFFECTED)
        order = plan.index[select]

        def order_power(x: np.ndarray) -> np.ndarray:
            frames = x[:, : n_frames * ST.N_FFT].reshape(x.shape[0], n_frames, ST.N_FFT)
            bins = np.fft.rfft(frames * plan.hann, axis=-1)[..., plan.band]
            power = ((bins.real**2 + bins.imag**2) / plan.hann_energy).astype(np.float32)
            mean = (power * plan.gain[:, None, :]).mean(axis=0)
            return np.bincount(order, weights=mean[select], minlength=MM.K_AFFECTED + 1)[1:]

        lines = np.zeros(MM.K_AFFECTED)
        broad = np.zeros_like(lines)
        for root in roots:
            full = _render(window, base, root)
            baseline = _render(window, floor, root)
            # Floor and wind have independent v4 streams and are identical in
            # the pair. Subtract in waveform space before estimating power, so
            # the estimated line power has no random line/floor cross term.
            full -= baseline
            lines += order_power(full)
            broad += order_power(baseline)
    return lines, broad, time.process_time() - cpu


def calibrate_window(
    window: Window, base: dict, visible_orders: np.ndarray, roots: tuple[int, ...], gain: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """One full training-window panel and measured summary, plus CPU seconds."""
    from experiments.likelihood_revision.polar_posterior import design_points

    cpu = time.process_time()
    design = design_points()
    cal = np.full((len(design), len(roots), len(MM.CLASSES), 4), np.nan)
    with threadpool_limits(limits=1):
        plan = PM.make_plan(
            window, band_hz=tuple(base["band_hz"]), visible_orders=visible_orders, gain=gain
        )
        obs = PM.observe(plan, window.audio)
        if visible_orders.size:
            for row, pairs in enumerate(design):
                payload = _replace_modulation(base, pairs, (True,) * len(MM.CLASSES))
                for draw, root in enumerate(roots):
                    cal[row, draw] = PM.observe(plan, _render(window, payload, root))
    return cal, obs, time.process_time() - cpu


def _base_sizes(base: dict) -> dict:
    sizes = base["crossflight"]["sizes"]
    if (
        sizes["k_max"] != 128
        or sizes["n_motor_orders"] != 6
        or sizes["n_rotors"] != 4
        or sizes["parameter_counts"]["nominal"] != 953
        or np.shape(base["params"]["line_band"]["supported_aero"]) != (4, 128)
    ):
        raise ValueError("expected the unified 128-order, six-motor, 953-coordinate base")
    return sizes


def calibrate(train: dict, base: dict, workers: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Freeze training-visible orders, then simulate the 34 × 3 design per clip."""
    started = time.perf_counter()
    sizes = _base_sizes(base)
    audio, rps, starts = (np.asarray(train[key]) for key in ("audio", "rps", "start_s"))
    recording = str(np.asarray(train["recording"]).item())
    sr = int(np.asarray(train["sample_rate"]).item())
    n_mics = sizes["n_mics"]
    if (
        sr != ST.SR
        or audio.shape != (WINDOWS, n_mics, SAMPLES)
        or rps.shape != (WINDOWS, 4, SAMPLES)
        or starts.shape != (WINDOWS,)
        or recording != base["crossflight"]["recording"]
        or not (np.isfinite(starts).all() and np.all(np.diff(np.sort(starts)) >= SAMPLES / sr))
    ):
        raise ValueError("expected sixteen disjoint 4 s training clips on the base recording/grid")
    if workers < 1:
        raise ValueError("workers must be positive")

    workers = min(workers, WINDOWS)
    windows = [
        Window(base["rig"], "fit", recording, float(t0), SAMPLES / sr, sr, x, t, f"train[{i}]")
        for i, (t0, x, t) in enumerate(zip(starts, audio, rps, strict=True))
    ]
    roots = [tuple(_root(seed, i) for seed in CAL_SEEDS) for i in range(WINDOWS)]
    response = base["params"]["mic_response"].get("array_response")
    freqs = ST.freqs_hz(sr)
    gain = (
        np.ones((n_mics, freqs.size))
        if response is None
        else 10.0 ** (-array_response_db(response, freqs) / 10.0)
    )
    floor = _floor_payload(base)
    child_start = getrusage(RUSAGE_CHILDREN)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        pilot_jobs = [
            pool.submit(_visibility_window, w, base, floor, seeds, gain)
            for w, seeds in zip(windows, roots, strict=True)
        ]
        line_rows, floor_rows, pilot_cpu = zip(*(job.result() for job in pilot_jobs), strict=True)
        line_power = np.sum(line_rows, axis=0)
        floor_power = np.sum(floor_rows, axis=0)
        visible = MM.visible_orders(line_power + floor_power, floor_power, sizes["k_max"])
        supported = np.asarray(np.any(base["params"]["line_band"]["supported_aero"], axis=0))
        visible = visible[supported[visible - 1]]
        fit_jobs = [
            pool.submit(calibrate_window, w, base, visible, seeds, gain)
            for w, seeds in zip(windows, roots, strict=True)
        ]
        panel_rows, obs_rows, calibration_cpu = zip(
            *(job.result() for job in fit_jobs), strict=True
        )
    child_end = getrusage(RUSAGE_CHILDREN)
    child_cpu = (child_end.ru_utime - child_start.ru_utime) + (
        child_end.ru_stime - child_start.ru_stime
    )
    cal, obs = np.stack(panel_rows), np.stack(obs_rows)
    n_pilot = 2 * WINDOWS * len(CAL_SEEDS)
    n_cal = int(np.prod(cal.shape[:3])) if visible.size else 0
    metadata = dict(
        calibration_shape=list(cal.shape),
        observation_shape=list(obs.shape),
        render_audio_shape=[n_mics, SAMPLES],
        render_label_shape=[4, SAMPLES],
        render_sample_rate_hz=sr,
        render_count=n_pilot + n_cal,
        calibration_render_count=n_cal,
        visibility_render_count=n_pilot,
        visibility_paired_shape=[WINDOWS, len(CAL_SEEDS), 2, n_mics, SAMPLES],
        visibility_order_power_shape=[WINDOWS, MM.K_AFFECTED],
        visible_orders=visible.tolist(),
        visibility_db=MM.VISIBLE_DB,
        visibility_rule=(
            "Native base and -300 dB line-profile renders, same three roots per training clip. "
            "Native v4 floor/wind streams are independent and identical within each pair. "
            "Signal waveform = full minus attenuated; floor waveform = attenuated. Sum "
            "their separate matched, transfer-corrected mic-mean periodograms over the stock "
            "polar order-group line cells (disjoint 2048-sample Hann frames), clips and seeds. "
            "Keep train-supported orders 1–20 with signal/floor >= 3 dB. No waveform "
            "transfer is added beyond render_noise."
        ),
        visibility_line_power_sum=line_power.tolist(),
        visibility_floor_power_sum=floor_power.tolist(),
        band_hz=base["band_hz"],
        channel_response=None if response is None else response.get("source"),
        launch_seeds=list(CAL_SEEDS),
        train_window_start_s=starts.tolist(),
        roots=roots,
        workers=workers,
        threads_per_worker=1,
        wall_s=time.perf_counter() - started,
        worker_cpu_s=sum(pilot_cpu) + sum(calibration_cpu),
        spawned_process_cpu_s=child_cpu,
        visibility_worker_cpu_s=sum(pilot_cpu),
        calibration_worker_cpu_s=sum(calibration_cpu),
    )
    return cal, obs, metadata


def candidates(cal: np.ndarray, obs: np.ndarray, base: dict) -> tuple[dict, dict[int, dict]]:
    """Response-gated payloads at the same Adam step as each training estimate."""
    from experiments.likelihood_revision.polar_posterior import fit_windows

    sizes = _base_sizes(base)
    nominal, supported = (sizes["parameter_counts"][k] for k in ("nominal", "supported"))
    active_orders = np.asarray(np.any(base["params"]["line_band"]["supported_aero"], axis=0))
    order_counts = [hi - lo + 1 for lo, hi in MM.CLASSES]
    active_counts = [int(active_orders[lo - 1 : hi].sum()) for lo, hi in MM.CLASSES]
    rows: dict[int, dict] = {}
    terminal_physical: dict = {}

    def finite_objective(value: float | None) -> float | None:
        return value if value is not None and math.isfinite(value) else None

    def save(step: int, state: dict) -> None:
        default = state["default"]
        pairs = list(zip(default["a"], default["p"], strict=True))
        covered = tuple(a is not None and p is not None for a, p in pairs)
        raw = _replace_modulation(base, pairs, covered) if any(covered) else base
        physical = _bench_support(raw["params"]["pedestal"], covered)
        admissible = [
            None if check is None else check["admissible"] for check in physical["classes"]
        ]
        selected = tuple(
            i is True and s is True and a is True
            for i, s, a in zip(
                default["informed"], default["start_compatible"], admissible, strict=True
            )
        )
        payload = base
        if any(selected):
            payload = raw if selected == covered else _replace_modulation(base, pairs, selected)
            # Reference both frozen rate vectors and all other unchanged data,
            # rather than retaining a full payload copy for each candidate.
            for key in ("gamma_amp_hz", "gamma_phase_hz"):
                payload["params"]["pedestal"][key] = base["params"]["pedestal"][key]
        new = 2 * sum(selected)
        replaced = sum(n for n, yes in zip(order_counts, selected, strict=True) if yes)
        replaced_active = sum(n for n, yes in zip(active_counts, selected, strict=True) if yes)
        rows[step] = dict(
            payload=payload,
            selected_classes=list(selected),
            status=(
                "baseline_no_training_support"
                if state["status"] == "no_data"
                else "adopted"
                if any(selected)
                else "baseline_no_admissible_update"
            ),
            estimates={key: default[key] for key in ("a", "p")},
            Jdata=finite_objective(default["Jdata"]),
            Jprior=finite_objective(default["Jprior"]),
            informed=default["informed"],
            start_compatible=default["start_compatible"],
            admissible=admissible,
            log_ratio_contraction=(
                None
                if state["information"] is None
                else state["information"]["log_ratio_contraction"]
            ),
            prior_fraction_spread=(
                None
                if state["prior_sensitivity"] is None
                else state["prior_sensitivity"]["max_fraction_shift"]
            ),
            parameter_counts=dict(
                base_nominal=nominal,
                base_supported=supported,
                frozen_during_adam=nominal,
                new_fit_coordinates=0 if state["status"] == "no_data" else 2 * len(MM.CLASSES),
                effective_new_coordinates=new,
                replaced_base_coordinates=replaced,
                deployed_nominal=nominal - replaced + new,
                deployed_supported=supported - replaced_active + new,
            ),
        )
        if step == STEPS[-1]:
            terminal_physical.update(physical)

    cpu, wall = time.process_time(), time.perf_counter()
    with threadpool_limits(limits=1):
        terminal = fit_windows(
            cal, obs, quadrature=False, on_snapshot=save, snapshot_every=STEPS.step
        )
    if terminal["status"] == "no_data":
        save(STEPS[-1], terminal)
        rows = {step: rows[STEPS[-1]] for step in STEPS}
    final = rows[STEPS[-1]]
    terminal["default"]["admissible"] = final["admissible"]
    terminal.update(
        physical_support=terminal_physical,
        selected_classes=final["selected_classes"],
        parameter_counts=final["parameter_counts"],
        parameter_count_rule=(
            "All base coordinates are frozen during conditional Adam. Each adopted "
            "class introduces one AM and one PM variance, replacing its per-order "
            "PM variances. The inherited per-order phase rates still count in place "
            "of the old widths, now derived. Supported counts exclude orders muted "
            "by the native training mask."
        ),
    )
    half_fits = sum(
        terminal["halves"][key] is not None and terminal["halves"][key]["Jdata"] is not None
        for key in ("even", "odd")
    )
    full_fits = int(terminal["status"] == "fit")
    terminal["adam"] = dict(
        steps_per_fit=STEPS[-1],
        full_batch_fits=full_fits,
        half_batch_fits=half_fits,
        trajectory_steps=STEPS[-1] * (5 * full_fits + half_fits),
        worker_cpu_s=time.process_time() - cpu,
        wall_s=time.perf_counter() - wall,
    )
    return terminal, rows
