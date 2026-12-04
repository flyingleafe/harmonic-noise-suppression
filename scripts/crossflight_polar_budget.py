"""Validation-only checkpoint and finite-compute receipt for the polar comparison.

A portable checkpoint saves wall time, not fitting FLOPs. The old selection
checks are charged as monitoring, separately from the combined fit ceiling.
All FLOPs are estimates in the historical crossflight_compute convention, not
hardware instructions, wall time, or formal bounds on numerical libraries.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from crossflight_compute import fft_conv_flops, rfft_flops, stft_power_flops, welch_flops
from crossflight_geometry import positions, relative_gain_db

TRAIN_CLIPS = 16
VAL_CLIPS = 4
CLIP_SAMPLES = 64_000
DESIGN_STATES = 34
DESIGN_SEEDS = 3
VISIBILITY_SEEDS = 3
CONDITIONAL_PARAMS = 6
VAL_EVERY = 5
PATIENCE_CHECKS = 30
MIN_DELTA_DB = 0.001
_SUPPORT = dict(k_max=128, n_motor_orders=6, nominal_params=953)
_MOTOR_ORDERS = tuple(range(21, 129, 21))
_N_MICS = {"md2": 8, "november": 2, "d3set": 1}


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _close(x: float, y: float) -> bool:
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-10)


def _same_matrix(actual: list, expected: Any) -> bool:
    return len(actual) == len(expected) and all(
        len(row) == len(reference)
        and all(_close(a, b) for a, b in zip(row, reference, strict=True))
        for row, reference in zip(actual, expected, strict=True)
    )


def _support(config: dict, accounting: dict, payload: dict) -> tuple[int, int, str]:
    rig = config["rig"]
    source = payload["crossflight"]
    sizes, params = accounting["sizes"], payload["params"]
    mics, hubs, geometry = positions(rig)
    n_mics, n_rotors = _N_MICS[rig], 4
    band = sizes["line_band"]
    rotor_order = band["rotor_order"]
    response = params["mic_response"]
    _require(
        payload["schema"] == "noise-v4-fit/3"
        and payload["mode"] == "flight_v4"
        and payload["kind"] == "flight"
        and source["rig"] == payload["rig"] == rig
        and source["recording"] == config["calibration_recording"]
        and source["geometry"] == geometry
        and _same_matrix(source["mic_xyz_m"], mics)
        and _same_matrix(source["rotor_xyz_m"], hubs)
        and response["kind"] == "array_geometry"
        and _same_matrix(response["geometry_db"], relative_gain_db(mics, hubs))
        and source["sizes"] == sizes
        and payload["rotor_order"] == rotor_order
        and len(set(rotor_order)) == n_rotors
        and payload["n_rotors"] == sizes["n_rotors"] == n_rotors
        and payload["n_mics"] == sizes["n_mics"] == n_mics
        and payload["mics"] == list(range(n_mics))
        and payload["sr"] == 16_000
        and payload["band_hz"] == [31.25, 7898.4375]
        and (sizes["n_fft"], sizes["hop"], sizes["n_bins"]) == (2048, 512, 1025)
        and payload["front_end"]["sr_work"] == sizes["sr_work"] == 32_000
        and payload["blades"] == 2
        and payload["pole_pairs"] == 7
        and payload["pool"]["members"] == payload["pool"]["specs"] == band["train_clips"]
        and len(set(band["train_clips"])) == TRAIN_CLIPS,
        "Portable checkpoint does not match the pilot geometry/train support",
    )
    k, n_motor, nominal = (_SUPPORT[key] for key in ("k_max", "n_motor_orders", "nominal_params"))
    mask = band["supported_aero"]
    _require(
        sizes["k_max"] == payload["pool"]["k_max"] == k
        and sizes["n_motor_orders"] == n_motor
        and sizes["parameter_counts"]["nominal"] == nominal
        and tuple(params["motor_orders"]) == tuple(band["motor_orders"]) == _MOTOR_ORDERS
        and (band["rule"], band["pass_hz"], band["stop_hz"])
        == ("instantaneous_shaft_order_smoothstep/1", 7900, 8000)
        and params["line_band"]
        == {key: band[key] for key in ("rule", "pass_hz", "stop_hz", "supported_aero")}
        and len(mask) == n_rotors
        and all(len(row) == k and all(type(x) is bool for x in row) for row in mask)
        and len(params["profile_aero_db"]) == len(params["profile_motor_db"]) == n_rotors
        and all(len(row) == k for row in params["profile_aero_db"])
        and all(len(row) == n_motor for row in params["profile_motor_db"])
        and all(
            len(params["pedestal"][key]) == k
            for key in (
                "sigma2_amp",
                "sigma2_phase",
                "gamma_amp_hz",
                "gamma_phase_hz",
                "width_phase_hz",
            )
        ),
        "Portable checkpoint is not the 953-coordinate 128/6 generator",
    )
    aero_counts = [sum(row) for row in mask]
    motor_counts = [sum(row[i - 1] for i in _MOTOR_ORDERS) for row in mask]
    seen = tuple(map(any, zip(*mask, strict=True)))
    seen_aero, seen_motor = sum(seen), sum(seen[i - 1] for i in _MOTOR_ORDERS)
    lines = sum(aero_counts) + sum(motor_counts)
    omitted = n_rotors * (k + n_motor) - lines + 3 * (k - seen_aero) + (n_motor - seen_motor)
    supported = nominal - omitted
    _require(
        band["supported_aero_by_rotor"] == aero_counts
        and band["supported_motor_by_rotor"] == motor_counts
        and band["supported_aero_orders_any_rotor"] == seen_aero
        and band["supported_motor_orders_any_rotor"] == seen_motor
        and sizes["parameter_counts"]["supported"] == supported,
        "Training support counts do not match the line mask",
    )
    signature = dict(
        geometry=geometry,
        mic_xyz_m=source["mic_xyz_m"],
        rotor_xyz_m=source["rotor_xyz_m"],
        rotor_order=rotor_order,
        geometry_db=response["geometry_db"],
        orders_rule=source["orders_rule"],
        band_hz=payload["band_hz"],
        front_end=payload["front_end"],
        source_support=_SUPPORT,
        sizes=sizes,
    )
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode())
    return supported, lines, digest.hexdigest()


def _select_prefix(
    history: bytes,
    affordable: int,
    startup: float,
    per_epoch: float,
    val_setup: float,
    per_check: float,
) -> tuple[dict, dict]:
    """Strict minimum LSD (earliest on ties); min_delta only controls patience."""
    best = last = None
    anchor, stale = math.inf, 0
    for check, raw in enumerate(history.splitlines(), start=1):
        epoch = (check - 1) * VAL_EVERY
        row = json.loads(raw)
        lsd, clips = row["val/lsd_db"], row["val_clip_lsd_db"]
        _require(
            type(row["epoch"]) is int
            and row["epoch"] == epoch
            and len(clips) == VAL_CLIPS
            and all(math.isfinite(n) for n in (lsd, row["train/loss"], row["val/loss"], *clips))
            and _close(sum(clips) / VAL_CLIPS, lsd),
            f"Invalid validation history at epoch {epoch}",
        )
        if best is None or lsd < best["val/lsd_db"]:
            best = row
        if lsd < anchor - MIN_DELTA_DB:
            anchor, stale = lsd, 0
        else:
            stale += 1
        _require(
            row["val/best_epoch"] == best["epoch"]
            and _close(row["val/best_lsd_db"], best["val/lsd_db"])
            and row["val/checks_since_improvement"] == stale
            and row["compute/train_seconds_seen"] == 64 * epoch
            and _close(row["compute/estimated_fit_flops"], startup + epoch * per_epoch)
            and _close(row["compute/estimated_monitor_flops"], val_setup + check * per_check),
            f"Validation history selection/accounting mismatch at epoch {epoch}",
        )
        last = row
        if epoch == affordable or stale == PATIENCE_CHECKS:
            break
    _require(
        last is not None and (last["epoch"] == affordable or stale == PATIENCE_CHECKS),
        "Validation history does not cover the affordable prefix or its patience stop",
    )
    assert best is not None and last is not None
    return best, last


def _refinement_cost(accounting: dict, lines: int) -> tuple[dict, int]:
    """Upper allowances in the pilot's FLOP model, at full 4 s padded shapes."""
    m = accounting["sizes"]["n_mics"]
    r, k, n, w = 4, 20, CLIP_SAMPLES, 2048  # affected orders, not 128 native orders
    frames, bins = n // w, w // 2 + 1
    n_hop = 1 + (n - w) // 512
    calls = accounting["metered_calls"]["render"]
    _require(calls == VAL_CLIPS, "Pilot must meter one render per validation clip")
    pilot_per_render = accounting["flops/render"] / calls
    # The measured same-geometry average can understate costs on slower training
    # clips. Add the entire admitted train mask at 32 kHz (not just the excess
    # over the average): taper 8, kernel 16, and mix 4*M per line/work sample,
    # plus the high branch's convolution and resampling. Charge floors as full.
    work_allowance = (8 + 16 + 4 * m) * lines * (2 * n)
    work_allowance += fft_conv_flops(2 * n, 64 * 32, m) + 2 * 21 * m * n
    per_render = math.ceil(pilot_per_render + work_allowance)

    # All-20-order dense plan/observe bounds, even with no visibility omissions.
    # Plan: label classification, integration/exponentials and carrier steps.
    plan = 16 * frames * bins + 16 * r * k * n
    # Observe: periodogram, power/gain and all order-bucket scans; recurrence
    # (6 FLOPs complex multiply), complex dot (allow 8 per mic/sample), and
    # unit-normalisation, lag pairs (1,4), closure and reductions (128 per cell).
    moments = m * stft_power_flops(frames, w) + (8 * m + 8 * k) * frames * bins
    moments += (6 + 8 * m) * r * k * n + 128 * r * k * m * frames
    # Each visibility pair can extract two overlapping periodograms and scan
    # every native order over every bin, no assumptions about which lines pass.
    visibility = 2 * (m * stft_power_flops(n_hop, w) + 16 * 128 * n_hop * bins)
    # Allow the merged forward transfer's padded rFFT/iFFT if used on draws.
    padded = n + 2 * 4096
    transfer = 2 * m * rfft_flops(padded) + (2 * m + 128) * (padded // 2 + 1)

    draws = TRAIN_CLIPS * DESIGN_STATES * DESIGN_SEEDS
    pairs = TRAIN_CLIPS * VISIBILITY_SEEDS
    renders = draws + 2 * pairs
    # Three classes x four features, six logits. A 4096-FLOP trajectory step
    # allows forward/backward interpolation, prior and Adam (~12 outputs and
    # 6 inputs), including the five central/tilted and two half trajectories.
    # Jacobian/SVD allowance per diagnostic, plus full pair of Sobol scrambles
    # with per-draw response/score/quantiles (including sorts at 2^16 draws).
    adam_updates = 7 * 600
    information_checks = 120
    sobol_draws = 2 * 2**15
    panels = 16 * draws * (3 * 4)  # covariance/whitening and small summary bookkeeping
    terms = dict(
        pilot_render_flops_per_call=pilot_per_render,
        renderer_flops_per_call_upper=per_render,
        calibration_render_calls=draws,
        visibility_pairs=pairs,
        fit_render_calls=renders,
        adam_vector_updates=adam_updates,
        information_checks=information_checks,
        sobol_draw_allowance=sobol_draws,
        plan_flops=math.ceil(TRAIN_CLIPS * plan),
        moments_flops=math.ceil((draws + TRAIN_CLIPS) * moments),
        visibility_readout_flops=math.ceil(pairs * visibility),
        render_flops=renders * per_render,
        forward_transfer_flops=math.ceil(renders * transfer),
        posterior_adam_flops=4096 * (adam_updates + 7),  # include final evaluations
        information_flops=100_000 * information_checks,
        posterior_integration_flops=2048 * sobol_draws,
        panel_flops=panels,
    )
    # Monitoring of the conditional candidate is distinct from fitting and from
    # the historical monitor (whose receipt excludes NumPy score arithmetic).
    score = welch_flops(n, 4096, 1024, m) + 128 * m * (4096 // 2 + 1)
    return terms, math.ceil(VAL_CLIPS * (per_render + 2 * score))


def budget(unified: Path, pilot: Path) -> dict:
    """Authenticate the reusable validation winner and price the full prefix.

    The runner separately authenticates staged data and science source bytes
    before applying the receipt. Device, GPU and wall times are not identity.
    """
    blobs = {
        "config": (unified / "config.json").read_bytes(),
        "history": (unified / "history.jsonl").read_bytes(),
        "portable": (unified / "best.ckpt.fit.json").read_bytes(),
        "pilot": pilot.read_bytes(),
    }
    config, payload, measured = (json.loads(blobs[key]) for key in ("config", "portable", "pilot"))
    identity = dict(
        arm="proposed",
        seed=0,
        epoch_audio_seconds=64,
        validation_seconds=16,
        validation_every=VAL_EVERY,
        patience_checks=PATIENCE_CHECKS,
        min_delta_db=MIN_DELTA_DB,
        score_band_hz=[125, 3600],
        val_draws=1,
        source_support=_SUPPORT,
    )
    digest_fields = ("source_revision", "manifest_sha256")
    _require(
        all(config[key] == measured[key] == value for key, value in identity.items())
        and all(
            config[key] == measured[key] for key in ("rig", "calibration_recording", *digest_fields)
        )
        and config["rig"] in _N_MICS
        and all(re.fullmatch(r"[0-9a-f]{64}", config[key]) for key in digest_fields),
        "Historical config and pilot differ on source, split or validation protocol",
    )
    accounting = measured["accounting"]
    startup, per_epoch, val_setup, per_check = (
        measured[f"estimated_{key}_flops"] for key in ("startup", "epoch", "val_setup", "check")
    )
    ceiling = config["fit_flop_ceiling"]
    _require(
        accounting["arm"] == "proposed"
        and accounting["rig"] == config["rig"]
        and all(
            math.isfinite(x) and x > 0
            for x in (startup, per_epoch, val_setup, per_check, ceiling, accounting["flops/render"])
        )
        and _close(startup, config["estimated_startup_flops"])
        and _close(per_epoch, config["estimated_epoch_flops"])
        and _close(startup, accounting["flops/preprocess_train"])
        and _close(per_epoch, accounting["flops/train_epoch"])
        and _close(val_setup, accounting["flops/preprocess_val"])
        and _close(
            per_check, sum(accounting[f"flops/{key}"] for key in ("monitor", "val", "render"))
        ),
        "Historical FLOP receipt does not match the pilot meters",
    )
    # Express 80% as 4/5, then compute directly in whole validation intervals.
    intervals = min(
        config["max_epochs"] // VAL_EVERY,
        math.floor((4 * ceiling - 5 * startup) / (5 * VAL_EVERY * per_epoch)),
    )
    affordable = intervals * VAL_EVERY
    _require(affordable >= VAL_EVERY, "80% fit allowance cannot pay for five base epochs")
    supported, lines, support_sha = _support(config, accounting, payload)
    terms, score_check = _refinement_cost(accounting, lines)
    refinement = sum(value for key, value in terms.items() if key.endswith("_flops"))
    _require(
        5 * refinement <= ceiling,
        f"Refinement estimate {refinement:.0f} FLOPs exceeds the reserved 20% ({0.2 * ceiling:.0f})",
    )
    best, last = _select_prefix(
        blobs["history"], affordable, startup, per_epoch, val_setup, per_check
    )
    epoch = best["epoch"]
    optimiser = payload["optimiser"]
    steps = math.ceil(accounting["sizes"]["train_frames_retained"] / optimiser["minibatch"])
    _require(
        type(optimiser["epochs_done"]) is int
        and optimiser["epochs_done"] == epoch == len(optimiser["history"])
        and optimiser["seed"] == config["seed"]
        and optimiser["optimiser"] == "Adam only (no L-BFGS anywhere)"
        and optimiser["free_phase_pedestal"] is True
        and optimiser["minibatch"] == accounting["sizes"]["minibatch"]
        and optimiser["steps"] == epoch * steps
        and all(
            row["epoch"] == i
            and row["steps"] == steps
            and math.isfinite(row["minibatch_total_per_cell"])
            and math.isfinite(row["lr"])
            and row["lr"] > 0
            for i, row in enumerate(optimiser["history"], start=1)
        )
        and _close(payload["objective"]["total_per_weighted_cell"], best["train/loss"]),
        f"Portable checkpoint does not match the affordable validation minimum at epoch {epoch}",
    )
    return dict(
        rig=config["rig"],
        calibration_recording=config["calibration_recording"],
        base_epoch=epoch,
        affordable_last_epoch=affordable,
        prefix_last_epoch=last["epoch"],
        base_fit_flops=last["compute/estimated_fit_flops"],
        base_monitor_flops=last["compute/estimated_monitor_flops"],
        refine_fit_flops_upper=refinement,
        refine_score_flops_per_check_upper=score_check,
        fit_flop_ceiling=ceiling,
        refine_fit_flops_reserved=0.2 * ceiling,
        refinement_accounting=terms,
        history_val_lsd_db=best["val/lsd_db"],
        history_val_clip_lsd_db=best["val_clip_lsd_db"],
        nominal_params=_SUPPORT["nominal_params"],
        supported_params=supported,
        conditional_params=CONDITIONAL_PARAMS,
        conditional_parameter_rule="tied within native renderer capacity",
        source_revision=config["source_revision"],
        manifest_sha256=config["manifest_sha256"],
        geometry_support_sha256=support_sha,
        **{f"{key}_sha256": hashlib.sha256(blob).hexdigest() for key, blob in blobs.items()},
    )
