#!/usr/bin/env python3
"""Stationary acoustic rigs: v4 fits, train-only calibrations, held-out audits and the rig bank.

Subcommands (former script in parentheses):
  fit             pooled native v4 fit from a manifest's fit supports (stationary_v4_fit.py)
  fit-local       per-setting local response experts on the pooled anchor (stationary_v4_fit_local.py)
  channel-gain    one shared gain per microphone (stationary_all_channel_gain.py)
  regime-power    shared tonal power exponent from received power (stationary_all_regime_power.py)
  geared          linked drive comb of a geared rig (stationary_all_geared.py)
  evaluate        held-out evaluation of a saved rig (stationary_all_evaluate.py)
  evaluate-avq    frozen AVQ long/short/local held-out comparison (stationary_v4_evaluate.py)
  line-audit      secondary carrier-demodulated line diagnostic (stationary_v4_line_audit.py)
  dregon-control  frozen DREGON single-rotor rig on the all-four take (stationary_v4_dregon_control.py)
  catalog         assemble the constant-speed rig bank (stationary_all_catalog.py)

Module-level imports are stdlib and numpy only: `fit` runs on uni-cpu from an older
snapshot plus a source overlay, so every subcommand imports its project, scipy and
audio dependencies inside its own functions.
"""

from __future__ import annotations

import argparse
import copy
import csv
import functools
import gzip
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from experiments.noise_model.stationary_v4 import Take

REPO = Path(__file__).resolve().parents[1]
SR = 16000


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# ----------------------------------------------------------------------------
# fit, fit-local

AVQ_LABELS = {
    "S1_seq1": "50 %",
    "S1_seq2": "100 %",
    "S1_seq3": "150 % (publisher unit; meaning not stated)",
}


_REPLAY = """
import hashlib
import json
import sys

import numpy as np

from data_processing.noise_model.render import render_noise
from data_processing.noise_model.v4 import V4Params

with open('rig.json') as f:
    rig = json.load(f)
p = V4Params.from_payload(rig)
rates = np.asarray(json.loads(sys.argv[1]), dtype=np.float64)
if rates.shape != (p.n_rotors,):
    raise ValueError('bare payload rerender requires exactly one carrier per fitted rotor row')
n = p.sr // 2
rps = np.repeat(rates[:, None], n, axis=1)
x = render_noise(rig, rps, sr=p.sr, n_mics=p.n_mics, seed=0)
if x.shape != (p.n_mics, n) or not np.all(np.isfinite(x)) or np.any(np.std(x, axis=1) <= 0):
    raise RuntimeError('bare payload rerender did not produce finite nonzero multichannel PCM')
phase_records = len(rig['params']['mic_response'].get('line_phase', []))
phase_delta = None
if phase_records:
    rig['params']['mic_response'].pop('line_phase')
    legacy = render_noise(rig, rps, sr=p.sr, n_mics=p.n_mics, seed=0)
    phase_delta = float(np.sqrt(np.mean((x-legacy)**2)))
    if phase_delta <= 0.0:
        raise RuntimeError('native renderer ignored the fitted line_phase records')
print(json.dumps(dict(schema=rig['schema'], seed=0, sr=p.sr, shape=list(x.shape),
    rms=np.sqrt(np.mean(x*x, axis=1)).tolist(), carrier_rev_s=rates.tolist(),
    float_array_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
    phase_records=phase_records, versus_random_phase_rms_delta=phase_delta,
    working_directory_had_only=['rig.json'], dependencies='canonical V4Params and render_noise')))
"""


def read_fit_takes(path: Path, rig: str | None) -> tuple[list[Take], dict[str, np.ndarray]]:
    from experiments.noise_model import stationary_v4 as fit4

    all_rows = read_json(path)
    fit_rows = [row for row in all_rows if row["split"] == "fit"]
    if rig is not None:
        fit_rows = [row for row in fit_rows if row["rig"] == rig]
    if not fit_rows or len({row["rig"] for row in fit_rows}) != 1:
        raise ValueError("manifest must select one rig with fit supports (use --rig if necessary)")
    takes, tracks = [], {}
    for row in fit_rows:
        with np.load(path.parent / row["file"], allow_pickle=False) as data:
            sr = int(data["sr"])
            audio = data["audio"]
            rates = data["rates"]
            times = np.asarray(data["times_s"], dtype=np.float64)
        n_mics, n_rotors = int(row["n_channels"]), int(row["n_rotors"])
        if (
            sr <= 0
            or sr != int(row.get("sr", sr))
            or audio.ndim != 2
            or n_mics < 1
            or audio.shape[0] != n_mics
            or audio.dtype.kind != "f"
        ):
            raise ValueError(
                f"fit PCM must be float (mic, sample) at its declared rate: {row['file']}"
            )
        if audio.shape[-1] < round(fit4.MIN_SUPPORT_S * sr) or not np.all(
            np.ptp(audio, axis=1) > 0
        ):
            raise ValueError(
                f"fit support shorter than {fit4.MIN_SUPPORT_S:g} s or non-varying channel: {row['file']}"
            )
        if (
            n_rotors not in (1, 4)
            or times.ndim != 1
            or rates.shape != (n_rotors, times.size)
            or times.size < 1
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError(f"bad fit trajectory shape/grid: {row['file']}")
        if not (
            np.isfinite(audio).all()
            and np.isfinite(times).all()
            and np.isfinite(rates).all()
            and np.all(rates > 0)
        ):
            raise ValueError(f"non-finite audio or nonpositive track: {row['file']}")
        hashes = {}
        for name, values in (("pcm", audio), ("rates", rates)):
            field = f"{name}_sha256"
            actual = hashlib.sha256(np.ascontiguousarray(values)).hexdigest()
            if row.get(field) not in (None, actual):
                raise ValueError(f"{name} checksum mismatch: {row['file']}")
            hashes[field] = actual
        t = np.arange(audio.shape[-1]) / sr
        carrier = np.stack([np.interp(t, times, r) for r in rates])
        real_source = dict(
            row,
            **hashes,
            sr=sr,
            n_samples=int(audio.shape[-1]),
            interpolation_edge="endpoint hold",
            trajectory_representation=(
                "constant support-level acoustic observation"
                if times.size == 1
                else "piecewise linear on staged acoustic observations"
            ),
        )
        takes.append(fit4.Take(real_source, audio, carrier))
        tracks[f"{row['id']}_times_s"] = times
        tracks[f"{row['id']}_rates_as_staged_rev_s"] = rates
    return takes, tracks


def rig_metadata(takes: list[Take], source_sha: str) -> tuple[str, int, dict[str, Any]]:
    """Read physical descriptors from the selected fit entries, not test metadata."""
    rows = [t.source for t in takes]
    rig = str(rows[0]["rig"])
    blades = {int(row["blades"]) for row in rows}
    if len(blades) != 1 or min(blades) < 1:
        raise ValueError("manifest fit entries must specify one common positive blade count")
    native_rates = {row.get("native_sr") for row in rows}
    n_rotors = takes[0].rates.shape[0]
    counts = set()
    for row in rows:
        physical = int(row.get("n_physical_rotors", 4 if n_rotors == 1 else n_rotors))
        active = int(row.get("n_active_rotors", physical))
        counts.add((physical, active))
    if len(counts) != 1:
        raise ValueError("fit entries disagree on physical or active rotor count")
    ((physical, active),) = counts
    if not n_rotors <= active <= physical:
        raise ValueError("require fitted track count <= active rotor count <= physical rotor count")
    isolated = n_rotors == active == 1
    aggregate = n_rotors == 1 and not isolated
    labels = {row.get("active_rotor_label") for row in rows}
    if isolated and len(labels) != 1:
        raise ValueError("fit entries disagree on the identity of the sole active rotor")
    blade_sources = sorted({row["blades_source"] for row in rows if "blades_source" in row})
    metadata = dict(
        sha_source="scoped overlay",
        source_overlay_sha256=source_sha,
        input_sr_native=next(iter(native_rates)) if len(native_rates) == 1 else None,
        blades_source="; ".join(blade_sources) or "blades field of the fit manifest",
        shaft_input=(
            "effective aggregate carrier, not physical rotor speeds; "
            if aggregate
            else "one isolated physical shaft observed acoustically, not tachometer telemetry; "
            if isolated
            else ""
        )
        + "staged rates; hold a single support-level observation constant, otherwise piecewise-linear interpolation "
        "with endpoint hold; no latent rate fit",
        rotor_track_role=(
            "effective aggregate"
            if aggregate
            else "single physical rotor"
            if isolated
            else "four rotor-family tracks"
        ),
        n_physical_rotors=physical,
        n_active_rotors=active,
    )
    if isolated:
        metadata["active_rotor_label"] = labels.pop() or "sole_active_rotor"
    if rig == "AVQ" and all(t.key in AVQ_LABELS and t.source["dataset"] == "AVQ" for t in takes):
        rig = "AVQ-S1"
        metadata["throttle_labels"] = {
            t.key: t.source.get("setting_label", AVQ_LABELS[t.key]) for t in takes
        }
        if not blade_sources and blades == {2}:
            metadata["blades_source"] = (
                "two-blade propellers visible on publisher platform.jpg "
                "(https://webspace.eecs.qmul.ac.uk/lin.wang/demo/avq_files/platform.jpg)"
            )
        metadata["shaft_input"] = (
            "staged October-family acoustically reconstructed shaft-rate tracks; "
            "piecewise-linear interpolation with endpoint hold; no latent rate fit or tachometer"
        )
    return rig, blades.pop(), metadata


def verify_bare_rerender(rig: Path, rates: list[float]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="stationary_v4_bare_") as tmp:
        path = Path(tmp)
        (path / "rig.json").write_bytes(rig.read_bytes())
        stdout = subprocess.check_output(
            [sys.executable, "-c", _REPLAY, json.dumps(rates)], cwd=path, text=True
        )
    return json.loads(stdout.strip().splitlines()[-1])


def fit(args: argparse.Namespace) -> None:
    """Fit a native stationary v4 rig using only the manifest's fit supports.

    Runs on uni-cpu (`stcmp.sh stationary-fit`) from a frozen snapshot plus a
    source overlay of this script and experiments/noise_model/stationary_v4.py.
    """
    from experiments.noise_model import stationary_v4 as fit4

    takes, tracks = read_fit_takes(args.manifest, args.rig)
    rig_id, blades, metadata = rig_metadata(takes, args.source_sha)
    payload, metrics, response = fit4.fit(
        takes, args.arm, rig=rig_id, blades=blades, source_metadata=metadata
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{args.arm}_", dir=args.out.parent) as tmp:
        work = Path(tmp)
        rig = work / "rig.json"
        np.savez_compressed(work / "responses.npz", **cast(dict[str, Any], response))
        rows = payload["source"]["rotor_rows_by_key"]
        for t in takes:
            ident = t.source["id"]
            tracks[f"{ident}_rates_rig_order_rev_s"] = tracks[f"{ident}_rates_as_staged_rev_s"][
                rows[t.key]
            ]
        np.savez_compressed(work / "fit_rate_inputs.npz", **cast(dict[str, Any], tracks))
        setting_rates = {
            setting: np.median(
                np.stack(
                    [np.median(t.rates[rows[t.key]], axis=1) for t in takes if t.setting == setting]
                ),
                axis=0,
            )
            for setting in payload["source"]["settings"]
        }
        payload["source"]["setting_median_rates_canonical_rev_s"] = {
            setting: rates.tolist() for setting, rates in setting_rates.items()
        }
        write_json(rig, payload)
        middle = np.median(np.stack(list(setting_rates.values())), axis=0)
        reference = min(
            setting_rates, key=lambda s: np.linalg.norm(np.log(setting_rates[s] / middle))
        )
        rate_vector = setting_rates[reference].tolist()
        metrics["bare_canonical_rerender"] = dict(
            verify_bare_rerender(rig, rate_vector), fit_setting=reference
        )
        write_json(
            work / "fit_manifest.json",
            dict(
                schema="stationary-v4-fit-receipt/1",
                rig=rig_id,
                arm=args.arm,
                source_overlay_sha256=args.source_sha,
                selected_split="fit",
                rotor_track_role=metadata["rotor_track_role"],
                n_active_rotors=metadata["n_active_rotors"],
                n_physical_rotors=metadata["n_physical_rotors"],
                fit_supports=payload["source"]["fit_supports"],
                rotor_rows_by_key=rows,
                setting_median_rates_canonical_rev_s=payload["source"][
                    "setting_median_rates_canonical_rev_s"
                ],
                rig_sha256=digest(rig),
            ),
        )
        write_json(work / "fit_metrics.json", metrics)
        args.out.mkdir(parents=True, exist_ok=True)
        # The published payload is the readiness marker: other artifacts arrive first.
        for name in (
            "fit_metrics.json",
            "fit_manifest.json",
            "fit_rate_inputs.npz",
            "responses.npz",
            "rig.json",
        ):
            os.replace(work / name, args.out / name)
    print(f"{args.arm}: bare v4 rerender verified; exported {args.out}", flush=True)


def fit_local(args: argparse.Namespace) -> None:
    """Fit local stationary response experts from exactly the original pooled-fit PCM."""
    from experiments.noise_model.stationary_v4 import fit_setting

    anchor_bytes = args.anchor.read_bytes()
    anchor_sha = hashlib.sha256(anchor_bytes).hexdigest()
    if anchor_sha != args.anchor_sha:
        raise ValueError("pooled anchor SHA-256 does not match the frozen anchor")
    anchor = json.loads(anchor_bytes)
    if anchor["mode"] != "stationary_v4_long":
        raise ValueError("expected the pooled long stationary v4 anchor")
    original = anchor["source"]["fit_supports"]
    takes, _ = read_fit_takes(args.manifest, None)
    fields = (
        "id",
        "key",
        "rig",
        "parent_version",
        "start_s",
        "end_s",
        "pcm_sha256",
        "rates_sha256",
    )

    def identity(rows):
        return sorted(tuple(row[k] for k in fields) for row in rows)

    if identity(original) != identity(t.source for t in takes):
        raise ValueError("local fit must use exactly the pooled arm's prior training PCM and rates")
    keys = list(dict.fromkeys(t.key for t in takes))
    if any(Path(k).name != k or k in {".", ".."} for k in keys):
        raise ValueError("setting keys must be safe single-component paths")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)

    with tempfile.TemporaryDirectory(prefix=".local_fits_", dir=args.out.parent) as tmp:
        bundle_root = Path(tmp) / "bundle"
        bundle_root.mkdir()
        settings = {}
        summary = {}
        for key in keys:
            print(
                f"{key}: fitting local Hann power, off-line floor and split-half phase", flush=True
            )
            local, selector, report, diagnostics = fit_setting(
                anchor,
                [t for t in takes if t.key == key],
                source_sha=args.source_sha,
                anchor_sha=anchor_sha,
            )
            local["source"]["renderer_overlay_sha256"] = args.renderer_overlay_sha
            subdir = bundle_root / key
            subdir.mkdir()
            rig = subdir / "rig.json"
            write_json(rig, local)
            np.savez_compressed(subdir / "responses.npz", **cast(dict[str, Any], diagnostics))
            report["bare_canonical_rerender"] = verify_bare_rerender(rig, selector["reference_rps"])
            write_json(subdir / "fit_metrics.json", report)
            settings[key] = selector
            settings[key]["sha256"] = digest(rig)
            summary[key] = {
                k: report[k]
                for k in (
                    "repeated_order_mic_cells",
                    "repeatedly_observed_orders_by_rotor",
                    "median_absolute_order_correction_db",
                    "median_absolute_mic_correction_db",
                    "bare_canonical_rerender",
                )
            }
            summary[key]["supported_line_phases"] = report["line_phase"]["supported_count"]
            summary[key]["median_train_nll_delta_local_minus_anchor"] = float(
                np.median([b["local_nll"] - b["anchor_nll"] for b in report["train_blocks"]])
            )
            print(
                f"{key}: {summary[key]['supported_line_phases']} fitted phase rows; bare canonical rerender verified",
                flush=True,
            )
        bundle = dict(
            schema="stationary-v4-local-bundle/1",
            rig=anchor["rig"],
            seed=0,
            anchor_sha256=anchor_sha,
            source_overlay_sha256=args.source_sha,
            renderer_overlay_sha256=args.renderer_overlay_sha,
            selection="exact settings mapping by recording key; apply rotor_rows to the supplied rates, report per-rotor support coverage, do not choose by recording audio or interpolate between payloads",
            support="speed_min/max are train-only range extrema in canonical row order, not a demonstrated extrapolation guarantee; block mean ranges additionally delimit the local frequency-based amplitude response",
            scope="three local acoustic operating-point calibrations of the same stationary rig, not three physical rigs; cannot independently establish motor identity, motor poles, spatial delays, or broadband coherence",
            settings=settings,
        )
        write_json(bundle_root / "summary.json", summary)
        write_json(bundle_root / "bundle.json", bundle)
        bundle_root.rename(args.out)
    print(f"published local bundle at {args.out}", flush=True)


# ----------------------------------------------------------------------------
# channel-gain


def channel_gain(args: argparse.Namespace) -> None:
    """Fit one shared gain per microphone from in-band training power residuals.

    Used when an array includes two physically different populations of microphones.
    The correction must transfer across withheld training settings before export;
    the function never reads held-out audio or modifies any speed coefficient.
    """
    rig, metrics, out = args.rig, args.metrics, args.out
    payload = read_json(rig)
    rows = read_json(metrics)["train_blocks"]
    expected = {r["id"] for r in payload["source"]["fit_supports"]}
    if {r["id"] for r in rows} != expected:
        raise ValueError("training block membership differs from fitted payload")
    groups = {}
    for row in rows:
        y = np.asarray(row["measured_total_variance"])
        mu = np.asarray(row["modeled_total_variance"])
        if y.shape != (payload["n_mics"],) or np.any(y <= 0) or np.any(mu <= 0):
            raise ValueError("invalid per-mic train band powers")
        groups.setdefault(row["setting"], []).append(10 * np.log10(y / mu))
    errors = np.stack([np.median(blocks, axis=0) for blocks in groups.values()])
    if len(errors) < 3:
        raise ValueError("need independent operating settings to test fixed microphone response")
    loo = np.stack([np.median(np.delete(errors, i, axis=0), axis=0) for i in range(len(errors))])
    before, after = np.median(abs(errors)), np.median(abs(errors - loo))
    if after >= before:
        raise ValueError("setting-held-out level residual does not support a fixed mic correction")
    gain = np.median(errors, axis=0)
    pe = payload["params"]["mic_response"]["pair_eq"]
    pe["db"] = (np.asarray(pe["db"]) + gain[None, :, None]).tolist()
    payload["channel_calibration"] = {
        "method": "single frequency-independent gain per capsule, common to all shaft responses and speeds. Median log observed/expected in-band power within setting then equally across settings; no evaluation data or replay gain.",
        "gain_db": gain.tolist(),
        "settings": list(groups),
        "train_per_setting_level_residual_db": errors.tolist(),
        "loo_training_meaning": "Predict each base-fit training setting level residual using only the other settings; not independent validation of the full rig.",
        "loo_median_abs_before_db": float(before),
        "loo_median_abs_after_db": float(after),
        "parent_model_sha256": digest(rig),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, payload)
    print("train setting-held-out mic residual:", before, after, "dB; mic gains:", gain, flush=True)


# ----------------------------------------------------------------------------
# regime-power


def regime_power(args: argparse.Namespace) -> None:
    """Calibrate a shared tonal power exponent from received rig power, not per-line tracking.

    Requires multiple distinct original files at each fixed-geometry speed. The
    floor law, relative line profiles and mic responses stay fixed. One global
    line intercept and exponent compete against a fitted intercept-only model in
    leave-one-original-out training validation. The output is explicitly a received
    aggregate response attributed to the tonal family conditional on the fitted floor.
    """
    from scipy.optimize import least_squares

    from data_processing.noise_model.v4 import V4Params, broadband_psd

    src, report, out = args.rig, args.metrics, args.out
    m = read_json(src)
    par = V4Params.from_payload(m)
    blocks = read_json(report)["train_blocks"]
    mapping = {(s["key"], s["id"]) for s in m["source"]["fit_supports"]}
    if {(q["key"], q["id"]) for q in blocks} != mapping:
        raise ValueError("training receipt mismatch")
    labels = np.array([b["key"] for b in blocks])
    groups = np.array([b["setting"] for b in blocks])
    originals = sorted(set(labels))
    settings = sorted(set(groups))
    if len(settings) < 2 or any(len(set(labels[groups == s])) < 2 for s in settings):
        raise ValueError("replicated whole originals per setting required")
    rates = np.array([b["mean_speed_rps"] for b in blocks])
    anchor = np.exp(
        np.mean(
            [
                np.mean(
                    [
                        np.median(np.log(rates[labels == key]), axis=0)
                        for key in set(labels[groups == setting])
                    ],
                    axis=0,
                )
                for setting in settings
            ],
            axis=0,
        )
    )
    observ = []
    floors = []
    source_lines = []
    order = np.arange(1, par.k_max + 1)
    lo, hi = par.band_hz
    freq = np.linspace(lo, hi, 1024)
    for v, q in zip(rates, blocks, strict=True):
        powers, _ = par.line_power(par.speed(v))
        line_powers = []
        for r, speed in enumerate(v):
            hz = speed * order
            sel = (hz >= lo) & (hz <= hi)
            line_powers.append(np.sum(powers[r, sel] * 10 ** (par.mic.db(hz[sel])[r] / 10), axis=1))
        line_powers = np.stack(line_powers)
        b = np.trapezoid(broadband_psd(par, freq, par.speed(v)), freq, axis=1) * 2 / par.sr
        # Use the actual optimized finite-Hann forward model for total power;
        # analytic line/floor integrals assign its fractions to individual rotors.
        factor = np.array(q["modeled_total_variance"]) / np.maximum(
            line_powers.sum(axis=0) + b, 1e-30
        )
        floors.append(b * factor)
        source_lines.append(line_powers * factor)
        observ.append(q["measured_total_variance"])
    floor = np.asarray(floors)
    lines = np.asarray(source_lines)
    obs = np.asarray(observ)

    def errors(param, ids):
        gain_db, alpha = param
        weight = (rates[ids] / anchor) ** (alpha - par.alpha_aero)
        model = floor[ids] + 10 ** (gain_db / 10) * np.sum(lines[ids] * weight[:, :, None], axis=1)
        return 10 * np.log10(np.maximum(model, 1e-30) / np.maximum(obs[ids], 1e-30))

    def solve(ids, slope):
        # One vector per original keeps repeated windows from multiplying its weight.
        keys = labels[ids]

        def fun(z):
            e = errors((z[0], z[1] if slope else par.alpha_aero), ids)
            return np.concatenate([np.median(e[keys == key], axis=0) for key in sorted(set(keys))])

        z = least_squares(
            fun,
            [0.0, 4.0] if slope else [0.0],
            bounds=([-15.0, 0.0], [15.0, 12.0]) if slope else ([-15.0], [15.0]),
            loss="soft_l1",
            f_scale=1.0,
        ).x
        return (float(z[0]), float(z[1]) if slope else par.alpha_aero)

    loo = []
    for key in originals:
        train = labels != key
        test = ~train
        a = solve(train, True)
        flat = solve(train, False)
        loo.append(
            dict(
                key=str(key),
                setting=str(groups[test][0]),
                exponent=a[1],
                tone_law_median_abs_db=float(np.median(abs(errors(a, test)))),
                intercept_only_median_abs_db=float(np.median(abs(errors(flat, test)))),
            )
        )
    fitpars = solve(np.ones(len(groups), bool), True)
    gain_db, alpha = fitpars
    loo_gain = np.array(
        [q["intercept_only_median_abs_db"] - q["tone_law_median_abs_db"] for q in loo]
    )
    accepted = (
        np.median(loo_gain) > 0.75
        and np.mean(loo_gain > 0) >= 0.75
        and min(q["exponent"] for q in loo) > 0.5
    )
    # Also report the direct measured received level slope; no attribution to
    # individual rotors or independence from the recorder transfer is implied.
    xy = np.stack(
        [
            [
                np.median(np.log10(rates[labels == key].mean(axis=1))),
                np.median(np.log10(obs[labels == key].mean(axis=1))),
            ]
            for key in originals
        ]
    )
    direct = float(np.polyfit(xy[:, 0], xy[:, 1], 1)[0])
    audit = dict(
        accepted=bool(accepted),
        method="Repeated fixed-geometry whole originals; conditional effective common tonal exponent from measured total power, holding the independently fitted broadband law and all relative order profiles fixed; not an individually identified per-order or physical source law.",
        anchor_rev_s=anchor.tolist(),
        candidate_alpha=alpha,
        candidate_intercept_db=gain_db,
        alpha_at_bound=bool(np.isclose(alpha, [0, 12]).any()),
        bounds=[0, 12],
        direct_total_received_power_exponent=direct,
        leave_one_original_out=loo,
        median_loo_improvement_over_fitted_intercept_db=float(np.median(loo_gain)),
        training_model_sha256=digest(src),
    )
    if accepted:
        p = m["params"]
        profiles = np.array(p["profile_aero_db"])
        profiles += gain_db + (par.alpha_aero - alpha) * 10 * np.log10(
            anchor[:, None] / par.f_ref_rev_s
        )
        p["profile_aero_db"] = profiles.tolist()
        p["alpha_aero"] = alpha
        m["estimation"]["alpha_aero"] = (
            "fitted: effective aggregate received tone-power response across independently repeated throttle settings; no per-order identification"
        )
    m["regime_power_calibration"] = audit
    out.parent.mkdir(exist_ok=True, parents=True)
    write_json(out, m)
    print(
        "candidate:",
        fitpars,
        "accepted:",
        accepted,
        "direct received:",
        direct,
        "LOO improvements",
        loo_gain,
        flush=True,
    )


# ----------------------------------------------------------------------------
# geared


def blocks(model, manifest):
    from scipy.ndimage import gaussian_filter1d, percentile_filter
    from scipy.signal.windows import hann

    from data_processing.noise_model.v4 import V4Params

    par = V4Params.from_payload(model)
    out = []
    for r in read_json(manifest):
        if r["split"] != "fit":
            continue
        with np.load(manifest.parent / r["file"]) as z:
            x = z["audio"]
            sr = int(z["sr"])
            rates = z["rates"][model["source"]["rotor_rows_by_key"][r["key"]]]
            t = z["times_s"]
        # One common grid per support. Keep narrow spacing where enough signal is present.
        n = min(x.shape[1], 2 * sr)
        for a in range(0, x.shape[1] - n + 1, max(n // 2, 1)):
            w = hann(n, sym=False)
            tracks = np.stack([np.interp((np.arange(n) + a) / sr, t, row) for row in rates])
            spec = np.abs(np.fft.rfft(x[:, a : a + n] * w, axis=-1)) ** 2
            spec *= 2 / (n * np.dot(w, w))  # integrated one-sided bin powers
            fs = np.fft.rfftfreq(n, 1 / sr)
            hi = min(4000.0, par.band_hz[1])
            sel = fs <= hi
            y = spec[:, sel]
            df = sr / n
            floor = percentile_filter(
                y, percentile=35, size=(1, max(9, round(36 / df) // 2 * 2 + 1)), mode="nearest"
            ) / -np.log(0.65)
            floor = gaussian_filter1d(floor, max(1.0, 6 / df), axis=-1)
            out.append((r["id"], fs[sel], y, floor, tracks.mean(axis=1), tracks.std(axis=1), df))
    return out


def measure_ratio(data, hint):
    # Profile the fundamental on actual train bins only; use relative line
    # contrast, not absolute level, so a single loud microphone cannot dominate.
    grid = np.linspace(hint - 0.09, hint + 0.09, 181)
    scores = []
    for ratio in grid:
        score = 0.0
        for _, f, y, base, means, _, _ in data:
            for hz in ratio * means:
                score += float(
                    np.median(
                        [
                            np.interp(
                                hz, f, 10 * np.log10(np.maximum(a, 1e-30) / np.maximum(b, 1e-30))
                            )
                            for a, b in zip(y, base, strict=True)
                        ]
                    )
                )
        scores.append(score)
    return float(grid[np.argmax(scores)]), dict(
        hint=hint,
        search_interval=[float(grid[0]), float(grid[-1])],
        training_contrast_grid_db=scores,
        grid=grid.tolist(),
    )


def model_lines(f, means, drift, df, kmax, ratio, verified):
    from scipy import sparse

    n = len(means)
    labels = []
    rr = []
    cc = []
    vv = []
    info = []
    for rotor in range(n):
        for family, scale, limit in [
            ("shaft", 1.0, kmax),
            ("drive", ratio, min(12, int(f[-1] / (ratio * means[rotor])))),
        ]:
            for k in range(1, limit + 1):
                order = k * scale
                hz = means[rotor] * order
                if family == "drive" and (rotor, k) in verified:
                    hz = float(np.median(list(verified[rotor, k].values())))
                if hz < 25 or hz > f[-1] - 10:
                    continue
                sd = np.sqrt((0.75 * df) ** 2 + (order * max(0.055, drift[rotor])) ** 2)
                left, right = np.searchsorted(f, [hz - 4 * sd, hz + 4 * sd])
                ix = np.arange(left, right)
                v = np.exp(-0.5 * ((f[ix] - hz) / sd) ** 2)
                v /= v.sum()
                rr.extend(ix)
                cc.extend(np.full(len(ix), len(labels)))
                vv.extend(v)
                labels.append((family, rotor, k))
                info.append((hz, sd))
    return sparse.csc_matrix((vv, (rr, cc)), shape=(len(f), len(labels))), labels, np.array(info)


def geared(args: argparse.Namespace) -> None:
    """Fit the linked drive comb of a geared rig, conditional on its staged shaft tracks.

    Compare all train spectra jointly in digital power units. Integer shaft lines
    and separate drive lines compete in each measured spectrum. Keep the pooled
    v4 continuum/OU law, and only update the shaft lines with fitted drive lines
    nearby. This is an acoustic ratio, not evidence of a particular tooth count.
    """
    from scipy import sparse
    from scipy.ndimage import gaussian_filter1d
    from scipy.optimize import lsq_linear

    from data_processing.noise_model import FIT_SCHEMA_V4_GEARED
    from data_processing.noise_model.v4 import V4Params

    path, manifest, out = args.rig, args.manifest, args.out
    m = read_json(path)
    p = m["params"]
    par = V4Params.from_payload(m)
    data = blocks(m, manifest)
    fit_supports = m["source"]["fit_supports"]
    hints = [
        float(s["aux_carrier_ratio"])
        for s in fit_supports
        if isinstance(s.get("aux_carrier_ratio"), (int, float))
    ]
    # 7.111 was independently proposed by native low/upper-family cross-validation;
    # the fitted value still comes from train audio, not a held-out peak.
    ratio, ratio_record = measure_ratio(data, float(np.median(hints)) if hints else 7.111)
    samples = {}
    per_mic = {}
    verified = {}
    for s in fit_supports:
        points = {}
        families = s["track_evidence"]["propeller_motor_crosscheck"]
        for r, source_row in enumerate(m["source"]["rotor_rows_by_key"][s["key"]]):
            for effective_order, hits in families[source_row]["fractional_order_peaks"]:
                points[r, round(effective_order / ratio)] = {int(h[0]): h[1] for h in hits}
        verified[s["id"]] = points
    nearby = set()
    byid = []
    for ident, f, y, base, means, drift, df in data:
        points = verified[ident]
        mat, labels, info = model_lines(f, means, drift, df, par.k_max, ratio, points)
        hz, sd = info.T
        central = mat.T @ (y.T / np.maximum(base.T, 1e-30))
        amps = np.empty((len(labels), par.n_mics))
        gain = np.empty_like(amps)
        for mic in range(par.n_mics):
            # Smooth, positive local weighting approximates a Whittle curvature;
            # templates normalize to unit integrated line power.
            norm = 1 / np.maximum(
                gaussian_filter1d(y[mic], max(2, round(2 / df))) + base[mic], 1e-24
            )
            design = mat.multiply(norm[:, None]).tocsc()
            sc = np.maximum(np.sqrt(np.asarray(design.power(2).sum(axis=0)).ravel()), 1e-15)
            u = lsq_linear(
                design @ sparse.diags(1 / sc),
                np.maximum(y[mic] - base[mic], 0) * norm,
                bounds=(0.0, np.inf),
                lsmr_tol=1e-4,
                tol=1e-5,
                max_iter=80,
            )
            amps[:, mic] = u.x / sc
        all_eq = par.mic.db(hz)
        for i, (kind, r, k) in enumerate(labels):
            gain[i] = 10 ** (all_eq[r, :, i] / 10)
            # Separate by more than a joint 1σ width from every competing
            # family; otherwise its integrated power cannot be attributed.
            close = abs(hz - hz[i]) / np.sqrt(sd**2 + sd[i] ** 2)
            close[i] = np.inf
            if kind == "drive":
                # Native order/time audit is independent of this amplitude
                # solver, and may see the line on only one unsynchronized mic.
                if (r, k) not in points:
                    continue
                for mic, peak in points[r, k].items():
                    distance = np.abs(hz - peak)
                    distance[i] = np.inf
                    width = min(0.44 * distance.min(), max(1.25 * df, 2 * sd[i]))
                    select = abs(f - peak) <= width
                    if select.any():
                        amps[i, mic] = max(np.sum(y[mic, select] - base[mic, select]), amps[i, mic])
                per_mic.setdefault((r, k), []).append(np.maximum(amps[i] / gain[i], 1e-20))
            elif np.min(close) < 1.15 or np.median(central[i]) < 3.0:
                continue
            if kind == "shaft" and any(
                label[0] == "drive" and abs(hz[j] - hz[i]) < max(18.0, 6 * sd[i])
                for j, label in enumerate(labels)
            ):
                nearby.add((r, k))
            exp = p["alpha_aero"] if kind == "shaft" else 0.0
            est = np.median(amps[i] / gain[i]) * (means[r] / par.f_ref_rev_s) ** (-exp)
            if est > 0:
                samples.setdefault((kind, r, k), []).append(float(est))
        byid.append(dict(id=ident, shaft_rps=means.tolist(), df_hz=df))
    keys = [
        key
        for key, v in samples.items()
        if key[0] == "drive" and len(v) >= max(1, min(2, len(data)))
    ]
    ords = sorted({k for _, _, k in keys})
    if not ords:
        raise ValueError("no observable ratio-locked drive orders in training")
    db = np.full((par.n_rotors, len(ords)), -200.0)
    residual = np.zeros((par.n_rotors, par.n_mics, len(ords)))
    profiles = np.asarray(p["profile_aero_db"])
    updated = 0
    for _, r, k in keys:
        levels = 10 * np.log10(np.median(per_mic[r, k], axis=0))
        db[r, ords.index(k)] = np.mean(levels)
        residual[r, :, ords.index(k)] = levels - np.mean(levels)
    for r, k in nearby:
        v = samples.get(("shaft", r, k), [])
        if len(v) >= 2:
            # Limit unplanned movement of legacy shaft powers; only reduction
            # where overlapping drive energy had inflated the shaft-only anchor.
            old = profiles[r, k - 1]
            profiles[r, k - 1] = min(old, max(old - 12.0, 10 * np.log10(np.median(v))))
            updated += int(profiles[r, k - 1] < old)
    m["schema"] = FIT_SCHEMA_V4_GEARED
    p.update(
        profile_aero_db=profiles.tolist(),
        motor_orders=ords,
        motor_ratio=ratio,
        alpha_motor=0.0,
        profile_motor_db=db.tolist(),
        motor_mic_gain_db=residual.tolist(),
    )
    m["estimation"]["electric_family"] = (
        "observed secondary noninteger ratio-locked comb; mechanical versus electrical origin not independently known"
    )
    m["estimation"]["alpha_motor"] = (
        "held at zero (single operating point); not a measured speed law"
    )
    m["estimation"]["pole_pairs"] = "not determined from gear acoustics"
    m["drive_calibration"] = dict(
        ratio=ratio,
        supported_rotor_order_cells=len(keys),
        drive_orders=ords,
        counts={f"{r}:{k}": len(samples["drive", r, k]) for _, r, k in keys},
        shaft_cells_decreased=updated,
        training_blocks=byid,
        ratio_fit=ratio_record,
        shaft_only_sha256=digest(path),
        limitations="Acoustic transfer ratio only; motor poles, actual tooth count, drive level speed law, sideband causes and inter-USB phase not identified. Unsupported drive orders have no fitted power.",
    )
    V4Params.from_payload(m)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, m)
    print("Maverick", ratio, ords, len(keys), "supported rotor-order cells", flush=True)


# ----------------------------------------------------------------------------
# evaluate


def powers(x, sr, band, nfft):
    from scipy.signal import welch

    f, p = welch(
        x, fs=sr, window="hann", nperseg=nfft, noverlap=nfft // 2, scaling="density", axis=-1
    )
    lo, hi = band
    edges = 1000 * 2 ** ((np.arange(-21, 12) + 0.5) / 3)
    edges = np.r_[lo, edges[(edges > lo) & (edges < hi)], hi]
    bands = [
        p[:, (f >= a) & (f < b)].sum(axis=1) * sr / nfft
        for a, b in zip(edges[:-1], edges[1:], strict=True)
        if np.any((f >= a) & (f < b))
    ]
    return p[:, (f >= lo) & (f < hi)], np.stack(bands, axis=1)


def metrics(ref, pred, sr, band):
    # Match the AVQ 1.024 s LTAS wherever possible; use the longest actual
    # power-of-two window that fits a shorter take. Never pad just for resolution.
    nfft = min(16384, 1 << (int(ref.shape[1]).bit_length() - 1))
    p, b = powers(ref, sr, band, nfft)
    q, c = powers(pred, sr, band, nfft)
    epsilon = max(float(p.mean()) * 1e-10, 1e-30)
    d = 10 * np.log10(np.maximum(q, epsilon) / np.maximum(p, epsilon))
    db = 10 * np.log10(np.maximum(c, 1e-30) / np.maximum(b, 1e-30))
    level = 10 * np.log10(max(float(q.sum()), 1e-30) / max(float(p.sum()), 1e-30))
    return dict(
        n_fft=nfft,
        bin_hz=sr / nfft,
        n_welch_frames=1 + (ref.shape[1] - nfft) // (nfft // 2),
        third_octave_median_abs_db=float(np.median(abs(db))),
        third_octave_rms_db=float(np.sqrt(np.mean(db**2))),
        median_per_mic_ltas_lsd_db=float(np.median(np.sqrt(np.mean(d * d, axis=1)))),
        band_level_signed_db=float(level),
        per_mic_band_bias_db=(10 * np.log10(q.sum(axis=1) / p.sum(axis=1))).tolist(),
    )


def rate_grid(path, nr, sr):
    with np.load(path, allow_pickle=False) as z:
        ts = np.asarray(z["times_s"], float)
        raw = np.asarray(z["rates"], float)
        audio = z["audio"]
        if (
            int(z["sr"]) != sr
            or raw.shape != (nr, len(ts))
            or not len(ts)
            or not np.all(np.isfinite(ts))
            or np.any(np.diff(ts) <= 0)
            or not np.all(np.isfinite(raw))
            or np.any(raw <= 0)
        ):
            raise ValueError(f"invalid carrier support in {path}")
    grid = np.arange(audio.shape[1]) / sr
    return np.stack([np.interp(grid, ts, v) for v in raw]), audio, ts, raw


def choose_rows(model, e, rates, train):
    nr = rates.shape[0]
    mapping = model["source"]["rotor_rows_by_key"]
    key = e["key"]
    if key in mapping:
        perm = mapping[key]
        why = "same exact source key; fixed calibration row gauge"
    else:
        # Holdout from an entirely different original: match by rate RANK to the
        # calibration setting, without searching permutations on the held-out audio.
        refs = [v for s, v in train if s == e["setting"]]
        if not refs:
            refs = [v for s, v in train]
        anchor = np.argsort(np.median(refs, axis=0), kind="stable")
        perm = np.empty(nr, int)
        perm[anchor] = np.argsort(np.median(rates, axis=1), kind="stable")
        perm = perm.tolist()
        why = "unseen source: sorted shaft rate matched to training median ranks; not physical identity"
    if sorted(perm) != list(range(nr)):
        raise ValueError(f"invalid row assignment: {perm}")
    return perm, why


def frozen_laws(rig, anchors):
    """Counterfactual: hold mean line & broadband level laws at train reference.

    Keep shaft fundamental trajectories, OU motion, mic response, and RNG seed;
    freeze levels at the geometric-mean training speed, never at a test speed.
    """
    alt = copy.deepcopy(rig)
    p = alt["params"]
    s = anchors / rig["f_ref_rev_s"]
    for profile, alpha in [("profile_aero_db", "alpha_aero"), ("profile_motor_db", "alpha_motor")]:
        p[profile] = (np.asarray(p[profile], float) + 10 * np.log10(s[:, None]) * p[alpha]).tolist()
        p[alpha] = 0.0
    # Per-rotor floor gain algebra is not a scalar change if row speeds differ.
    # Freeze the common broadband law at the training array's geometric mean.
    from data_processing.noise_model.spectrum import floor_shape_chol

    floor = p["floor"]
    ctrl = np.array(floor["ctrl_hz"])
    beta = floor["b0"] + floor["b1"] * np.log2(np.maximum(ctrl, rig["band_hz"][0]) / 2000)
    A = floor_shape_chol(ctrl)
    shape = (
        floor["mean_db"]
        + floor["shape_sd_db"] * (A @ np.asarray(floor["shape_z"]))
        + 10 * np.log10(np.exp(np.log(s).mean())) * beta
    )
    floor["mean_db"] = float(shape.mean())
    floor["shape_z"] = np.linalg.solve(A, (shape - shape.mean()) / floor["shape_sd_db"]).tolist()
    floor["ctrl_db"] = (shape - shape.mean()).tolist()
    floor["b0"] = floor["b1"] = 0.0
    return alt


def drive_error(ref, pred, rates, ratio, sr):
    """Power error around the four predicted drive fundamentals; shared bins
    may include neighboring integer orders, so this is not source separation."""
    from scipy.signal import welch

    n = min(sr * 2, ref.shape[1])
    f, p = welch(ref, sr, nperseg=n, noverlap=n // 2, axis=-1)
    _, q = welch(pred, sr, nperseg=n, noverlap=n // 2, axis=-1)
    errors = []
    for r in rates:
        lo, hi = np.quantile(r * ratio, [0.05, 0.95])
        mask = (f >= lo - max(1.0, 2 * sr / n)) & (f <= hi + max(1.0, 2 * sr / n))
        errors.extend(
            (
                10
                * np.log10(
                    np.maximum(q[:, mask].sum(axis=1), 1e-30)
                    / np.maximum(p[:, mask].sum(axis=1), 1e-30)
                )
            ).tolist()
        )
    return float(np.median(np.abs(errors)))


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate a saved stationary rig on untouched audio at supplied shaft speeds.

    No microphone matching, level adjustment, test-time frequency sharpening or
    best-of-seed selection. Publishes metrics, short comparators and the actual
    sample-grid conditioning needed to repeat each stochastic draw.
    """
    import soundfile as sf
    from scipy.signal import resample_poly

    from data_processing.noise_model.render import render_noise
    from data_processing.noise_model.v4 import V4Params

    manifest, rigpath, out, shaft_only = args.manifest, args.rig, args.out, args.shaft_only
    model = read_json(rigpath)
    par = V4Params.from_payload(model)
    rows = read_json(manifest)
    fit = [r for r in rows if r["split"] == "fit"]
    test = [r for r in rows if r["split"] == "test"]
    assert fit and test
    nr, nm, sr = par.n_rotors, par.n_mics, par.sr
    mappings = model["source"]["rotor_rows_by_key"]
    train = []
    folder = manifest.parent
    for row in fit:
        with np.load(folder / row["file"], allow_pickle=False) as z:
            rates = np.asarray(z["rates"])[mappings[row["key"]]]
        train.append((row.get("setting", row["key"]), np.median(rates, axis=1)))
    settings = sorted(set(s for s, _ in train))
    bysetting = [np.median([v for s, v in train if s == group], axis=0) for group in settings]
    anchor = np.exp(np.log(bysetting).mean(axis=0))
    counts = {}
    summaries = []
    out.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(test):
        e = {**row, "setting": row.get("setting", row["key"])}
        a, b = e["start_s"], e["end_s"]
        for tr in fit:
            if (e["dataset"], e["parent_version"], e["key"], e.get("role")) == (
                tr["dataset"],
                tr["parent_version"],
                tr["key"],
                tr.get("role"),
            ) and min(b, tr["end_s"]) - max(a, tr["start_s"]) > 1e-5:
                raise ValueError(f"fit/test overlap {e['id']}, {tr['id']}")
        n = round((b - a) * sr)
        raw_rates, ref, ts, coarse = rate_grid(folder / e["file"], nr, sr)
        nactual = ref.shape[1]
        if abs(nactual - n) > 2:
            raise ValueError(f"clock/sample length mismatch {nactual}/{n}")
        if (
            ref.shape != (nm, nactual)
            or not np.all(np.isfinite(ref))
            or not np.all(np.std(ref, axis=1) > 0)
        ):
            raise ValueError(f"invalid reference PCM: {e['id']}")
        perm, why = choose_rows(model, e, raw_rates, train)
        rates = raw_rates[perm]
        band = list(par.band_hz)
        if e.get("native_sr"):
            band[1] = min(band[1], 0.45 * float(e["native_sr"]))
        arms = {"fitted": model}
        if len(settings) > 1:
            arms["flat_amplitude_laws"] = frozen_laws(model, anchor)
        if shaft_only:
            arms["shaft_only"] = read_json(shaft_only)
        met = {}
        clip = min(2 * sr, nactual)
        with np.load(folder / e["file"], allow_pickle=False) as z:
            raw_with_speech = z["raw_audio"] if "raw_audio" in z.files else None
        speech_evidence = None
        preview = None
        for arm, p in arms.items():
            y = render_noise(p, rates, sr=sr, n_mics=nm, seed=0)
            if y.shape != ref.shape or not np.all(np.isfinite(y)) or np.any(np.std(y, axis=1) <= 0):
                raise ValueError(f"invalid {arm} render")
            met[arm] = metrics(ref, y, sr, band)
            if shaft_only:
                met[arm]["drive_band_abs_db"] = drive_error(ref, y, rates, par.motor_ratio, sr)
            if arm == "fitted":
                preview = y[:, :clip].copy()
                if raw_with_speech is not None:
                    if raw_with_speech.shape != ref.shape:
                        raise ValueError("speech reference processing changed sample alignment")
                    removed = raw_with_speech.astype(float) - ref
                    speech_evidence = {
                        "reference": "scored against train-only speech subtraction or a quiet interval",
                        "raw_vs_fitted": metrics(raw_with_speech, y, sr, band),
                        "subtracted_to_raw_power_ratio": float(
                            np.sum(removed**2) / np.sum(raw_with_speech**2)
                        ),
                    }
        h = nactual // 2
        if h >= 1024:
            met["real_halves"] = metrics(ref[:, :h], ref[:, -h:], sr, band)
        prefix = f"{i:02d}"
        np.savez_compressed(
            out / (prefix + "-conditioning.npz"),
            rates=coarse[perm],
            times_s=ts,
            sr=sr,
            n_samples=nactual,
        )
        # One short, untouched comparison per represented setting; float WAV so
        # even an overshooting model is never clipped or independently normalized.
        listen = None
        if e["setting"] not in counts:
            listen = {}
            for name, x in [("original", ref[:, :clip]), ("fitted", preview)]:
                if raw_with_speech is not None and name == "original":
                    continue  # no recorded speech-containing or speech-suppressed PCM in the export
                wav = prefix + "-" + name + ".wav"
                preview_sr = min(sr, int(e.get("native_sr") or sr))
                if preview_sr < sr:
                    gcd = np.gcd(preview_sr, sr)
                    x = resample_poly(x, preview_sr // gcd, sr // gcd, axis=-1)
                sf.write(out / wav, x.T, preview_sr, subtype="FLOAT")
                listen[name] = wav
        counts[e["setting"]] = counts.get(e["setting"], 0) + 1
        summaries.append(
            dict(
                id=e["id"],
                dataset=e["dataset"],
                parent_version=e["parent_version"],
                key=e["key"],
                role=e.get("role"),
                setting=e["setting"],
                start_s=a,
                end_s=b,
                duration_s=nactual / sr,
                band_hz=band,
                source_pcm_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
                rates_rps=np.median(rates, axis=1).tolist(),
                row_mapping=perm,
                mapping_basis=why,
                conditioning=prefix + "-conditioning.npz",
                metrics=met,
                speech_reference_check=speech_evidence,
                listen=listen,
            )
        )

    def arm_medians(name):
        groups = {
            s: [v["metrics"][name] for v in summaries if v["setting"] == s and name in v["metrics"]]
            for s in counts
        }
        return {
            s: {
                k: float(np.median([r[k] for r in group]))
                for k in (
                    "third_octave_median_abs_db",
                    "median_per_mic_ltas_lsd_db",
                    "band_level_signed_db",
                )
            }
            for s, group in groups.items()
            if group
        }

    result = dict(
        schema="stationary-rig-heldout/1",
        rig=model["rig"],
        model_sha256=digest(rigpath),
        manifest_sha256=digest(manifest),
        fitted_band_hz=par.band_hz,
        n_rotors=nr,
        n_channels=nm,
        sr=sr,
        seed=0,
        reference_train_rps=anchor.tolist(),
        settings=settings,
        setting_train_median_rps=dict(zip(settings, np.asarray(bysetting).tolist(), strict=True)),
        settings_test=counts,
        arms={arm: arm_medians(arm) for arm in summaries[0]["metrics"]},
        cases=summaries,
        scope="Conditional draw on measured or acoustically estimated tracks. Source-level digital FS, no gain adjustment. Compare within actual band. Third octave median over mics/bands; Welch narrowband RMS over frequency, median over microphones. No waveform alignment. Nonidentifiable laws stay priors, not measurements.",
    )
    write_json(out / "heldout.json", result)
    print(model["rig"], json.dumps(result["arms"]), flush=True)


# ----------------------------------------------------------------------------
# evaluate-avq

MICS, ROTORS = 8, 4
BAND = (30.0, 7200.0)
NFFT, HOP = 16384, 8192
DF = SR / NFFT
FREQ = np.fft.rfftfreq(NFFT, 1 / SR)
THIRD = np.r_[BAND[0], (1000.0 * 2.0 ** (np.arange(-15, 10) / 3 + 1 / 6)), BAND[1]]
THIRD = THIRD[np.r_[True, (THIRD[1:-1] > BAND[0]) & (THIRD[1:-1] < BAND[1]), True]]
IN_BAND = (BAND[0] <= FREQ) & (BAND[1] >= FREQ)
PAIRS = np.triu_indices(MICS, k=1)
SEED = 0
LISTEN_S = 2
FLOOR_GUARD = 7.0
OTHER_GUARD = 3.0
CORE_HZ = 3.0
STRONG_DB = 6.0
EPS = 1e-20  # numerical power floor, not estimated from or added to playback
GATE_DB = 3.0
MIN_STRONG_ORDERS_PER_ROTOR, MIN_STRONG_MICS_PER_ORDER = 3, 4


def protocol() -> dict:
    from experiments.noise_model import similarity as sim

    return dict(
        schema="stationary-avq-v4-heldout/1",
        design="Long vs short fit of the same rig, tested on the same three held-out same-setting AVQ takes. Not a test of cross-speed generalization.",
        sample_rate_hz=SR,
        microphones=MICS,
        rotors=ROTORS,
        band_hz=BAND,
        seed=SEED,
        draws_per_test_support_per_arm=1,
        render="Fresh production render_noise from saved noise-v4-fit/3 and only held-out tracks; piecewise-linear interpolation with constant ends, fit source row permutation only. No gain matching, clipping, lag/phase alignment, or augmentation. Same seed for all arms; streams are nominally matched, not necessarily identical if arm profile dimensions differ.",
        level="Raw recorded-FS sample RMS (pooled and by mic); also 30–7200 Hz Welch-power RMS. No SPL claims. All spectra compared in fixed recorded-FS units.",
        ltas=dict(
            nfft=NFFT,
            hop=HOP,
            window="periodic Hann",
            resolution_hz=DF,
            distance="RMS dB-LTAS residual per mic over 30–7200 Hz; report median across microphones",
            third_octave_edges_hz=THIRD,
            third_octave="Exact base-2 edges around the 1 kHz centre; include edge bands truncated by 30 and 7200 Hz, integrate one-sided PSD times bin width. Statistic is median absolute difference over mic × band levels.",
        ),
        exclusive_lines=dict(
            measurement="All positive integer shaft orders in band, independent of fit support; sum line-window PSD after local floor subtraction. Physical/electrical contributors at the same shaft order are not separated.",
            line_halfwidth="min(16 Hz, 0.22 order) about Hann-weighted mean speed × order. The target's entire labelled sweep plus 3 Hz must fit inside; the line window must be at least 3 Hz from every other rotor's possible integer line over the whole frame.",
            local_floor="Median clean shoulder PSD / log(2), 0.25–0.45 order on both sides with at least 2 bins each (8 jointly); clean means 7 Hz beyond the full labelled sweep of every possible integer line.",
            support="At least max(2, ceil(0.25 × complete frames)) qualified frames per order. Strong cell = reference floor-subtracted linear line power / integrated local floor >= 6 dB. The same geometry and reference-defined strong mask are used for both arms.",
            linewidth="Median framewise 80%-positive-excess-power halfwidth about tracked centre; also sideband (>3 Hz) / core (<=3 Hz) excess-power ratio. Those are finite FFT/track-relative apparent linewidth measures, not intrinsic OU widths. Label sweep reported separately; no time-domain phase target.",
            numerical_floor_fs2=EPS,
            censoring="Nonpositive mean net powers are flagged and floored only to take the log; do not interpret the resulting very large errors as measured depths below the floor.",
        ),
        off_line_floor=dict(
            guard_hz=FLOOR_GUARD,
            min_frame_fraction=0.25,
            metric="Median absolute and signed PSD-bin residual on jointly available off-line cells; per-mic octave detail.",
        ),
        spatial=dict(
            octave_edges_hz=octave_layout()[0],
            metric="In-band mic-by-band levels after removing the array-mean dB of each band, all pairwise octave-band magnitude-squared coherence and broadband-bandlimited zero-lag mic correlation from the complex Welch CSD. Equal-length comparisons; finite-frame MSC bias. V4 has fixed random line phases and no fitted spatial phase/noise coherence law.",
        ),
        temporal=dict(
            nfft=sim.LEVEL_NFFT,
            hop=sim.LEVEL_HOP,
            modulation_octave_edges_hz=sim.MOD_EDGES,
            metric="Shared similarity modulation Welch estimator on 30–7200 Hz octave band-power envelopes, mean-centred with and without division by each mean (modulation-depth diagnostic only, not audio normalization); also W1 of raw octave frame dB levels.",
        ),
        real_repeat="Chronological, disjoint first and second halves of each held-out support, equal length. Compare real first half to real second half and to the second half of each already-rendered arm; this matches the latter-half conditioning and estimator duration. Baseline is context, not literal lower bound or additional fit data.",
        pass_bar=dict(
            each_support_max_db=GATE_DB,
            metrics=[
                "median_third_octave_abs_db",
                "abs_raw_rms_delta_db",
                "median_strong_exclusive_power_abs_db",
            ],
            minimum_strong_orders_per_rotor=MIN_STRONG_ORDERS_PER_ROTOR,
            minimum_strong_mics_per_order=MIN_STRONG_MICS_PER_ORDER,
            interpretation="All three amplitude gates and minimum per-rotor coverage on every support. Fail is reported if any observed gate fails; insufficient coverage is otherwise inconclusive. Passing is not spatial/temporal fidelity or cross-setting evidence.",
        ),
        listening=dict(
            seconds=LISTEN_S,
            start="first sample of each held-out support",
            encoding="WAV PCM_24",
            channels="original 1–8 mic order",
            gain="One shared gain across all listening files: unity unless necessary to avoid overflow, then reduce globally to 0.99 maximum peak. Never changes scoring. No fade or normalization.",
        ),
    )


def db(x):
    return 10.0 * np.log10(np.maximum(x, EPS))


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return jsonable(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, jsonable(value))


def finite_median(x) -> float:
    x = np.asarray(x)
    return float(np.median(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")


def finite_mean(x) -> float:
    x = np.asarray(x)
    return float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")


def band_masks(freq, edges):
    return [
        (freq >= lo) & ((freq <= hi) if hi == BAND[1] else (freq < hi))
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]


def band_power(psd, masks, df):
    return np.stack([psd[..., m].sum(axis=-1) * df for m in masks], axis=-1)


THIRD_MASKS = band_masks(FREQ, THIRD)


@functools.cache
def octave_layout() -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """Octave edges and masks, the periodic-Hann LTAS window and its power weights.

    Built on first use so that only evaluate-avq imports similarity and scipy.
    """
    from scipy.signal.windows import hann

    from experiments.noise_model import similarity as sim

    edges = np.r_[BAND[0], sim.OCTAVE_EDGES[1:-1], BAND[1]]
    window = hann(NFFT, sym=False)
    return edges, band_masks(FREQ, edges), window, window**2 / np.sum(window**2)


def harmonic_mask(lo, hi, guard):
    """A cell within guard of any positive integer sweep [k*lo, k*hi]."""
    near_low_order = np.maximum(1, np.ceil((FREQ - guard) / hi))
    near_high_order = np.floor((FREQ + guard) / lo)
    return near_high_order >= near_low_order


def line_geometry(rates):
    frames = np.lib.stride_tricks.sliding_window_view(rates, NFFT, axis=-1)[:, ::HOP]
    low, high = frames.min(axis=-1), frames.max(axis=-1)
    centre = np.einsum("rnt,t->rn", frames, octave_layout()[3])
    k_max = int(np.floor(BAND[1] / low.min()))
    orders = np.arange(1, k_max + 1)
    shape = (ROTORS, k_max)
    coverage = np.zeros((4, *shape), dtype=int)
    floor = np.empty((frames.shape[1], FREQ.size), dtype=bool)
    observations = []
    for f in range(floor.shape[0]):
        other = np.stack(
            [harmonic_mask(low[r, f], high[r, f], OTHER_GUARD + DF / 2) for r in range(ROTORS)]
        )
        floor[f] = IN_BAND & ~np.any(
            [harmonic_mask(low[r, f], high[r, f], FLOOR_GUARD) for r in range(ROTORS)], axis=0
        )
        for r in range(ROTORS):
            speed = centre[r, f]
            radius = min(16.0, 0.22 * speed)
            contaminant = np.any(other[np.arange(ROTORS) != r], axis=0)
            drift = orders * np.maximum(speed - low[r, f], high[r, f] - speed)
            nominal = orders * speed
            in_band = (nominal - radius >= BAND[0]) & (nominal + radius <= BAND[1])
            contained = in_band & (drift + CORE_HZ + DF / 2 <= radius)
            coverage[0, r] += in_band
            coverage[1, r] += contained
            for k in np.flatnonzero(contained):
                fc = nominal[k]
                a, b = np.searchsorted(FREQ, [fc - radius, fc + radius])
                if contaminant[a:b].any():
                    continue
                coverage[2, r, k] += 1
                left = np.searchsorted(FREQ, [fc - 0.45 * speed, fc - 0.25 * speed])
                right = np.searchsorted(FREQ, [fc + 0.25 * speed, fc + 0.45 * speed])
                il = np.flatnonzero(floor[f, left[0] : left[1]]) + left[0]
                ir = np.flatnonzero(floor[f, right[0] : right[1]]) + right[0]
                if il.size < 2 or ir.size < 2 or il.size + ir.size < 8:
                    continue
                coverage[3, r, k] += 1
                radii = np.abs(FREQ[a:b] - fc)
                by_radius = np.argsort(radii)
                observations.append(
                    (
                        r,
                        f,
                        k,
                        a,
                        b,
                        np.r_[il, ir],
                        by_radius,
                        radii[by_radius],
                        (high[r, f] - low[r, f]) * orders[k],
                    )
                )
    return floor, orders, coverage, observations


def line_stats(power, orders, coverage, observations):
    shape = (MICS, ROTORS, orders.size)
    gross = np.zeros(shape)
    noise = np.zeros(shape)
    side, core = np.zeros(shape), np.zeros(shape)
    widths = np.full((*shape, power.shape[1]), np.nan)
    sweep = np.zeros(shape[1:])
    for r, f, k, a, b, shoulder, by_radius, radii, frame_sweep in observations:
        bg = np.median(power[:, f, :][:, shoulder], axis=-1) / np.log(2.0)
        raw = power[:, f, a:b][:, by_radius] * DF
        excess = raw - bg[:, None] * DF
        gross[:, r, k] += raw.sum(axis=1)
        noise[:, r, k] += bg * DF * radii.size
        sweep[r, k] += frame_sweep
        is_core = radii <= CORE_HZ
        core[:, r, k] += excess[:, is_core].sum(axis=1)
        side[:, r, k] += excess[:, ~is_core].sum(axis=1)
        cumulative = np.cumsum(np.maximum(excess, 0.0), axis=-1)
        total = cumulative[:, -1]
        widths[:, r, k, f] = np.where(
            total > 0.0, radii[np.argmax(cumulative >= 0.8 * total[:, None], axis=1)], np.nan
        )
    count = coverage[3]
    valid = count >= max(2, int(np.ceil(0.25 * power.shape[1])))
    divisor = np.maximum(1, count)
    net = (gross - noise) / divisor
    noise /= divisor
    occupied_width = np.full(shape, np.nan)
    for m, r, k in np.argwhere(np.isfinite(widths).any(axis=-1)):
        occupied_width[m, r, k] = finite_median(widths[m, r, k])
    return dict(
        orders=orders,
        n_frames=power.shape[1],
        opportunities=coverage[0],
        track_contained_frames=coverage[1],
        isolated_frames=coverage[2],
        usable_frames=count,
        support_ok=valid,
        net_censored=(net <= 0.0) & valid,
        power_dbfs=np.where(valid, db(net), np.nan),
        local_floor_dbfs=np.where(valid, db(noise), np.nan),
        snr_db=np.where(valid, db(net) - db(noise), np.nan),
        halfwidth80_hz=np.where(valid, occupied_width, np.nan),
        sideband_to_core_db=np.where(
            valid & (core > 0.0) & (side > 0.0), db(side / divisor) - db(core / divisor), np.nan
        ),
        mean_label_sweep_hz=np.where(valid, sweep / divisor, np.nan),
    )


def summarize(audio, geom):
    from scipy.signal.windows import hann

    from experiments.noise_model import similarity as sim

    octave_edges, octave_masks, window, _ = octave_layout()
    floor_mask, orders, coverage, observations = geom
    z = sim._stft(audio, NFFT, HOP)
    z *= np.sqrt(2.0 / (SR * (window @ window) * z.shape[1]))
    z[..., (0, -1)] /= np.sqrt(2.0)
    power = (z.real**2 + z.imag**2) * z.shape[1]
    psd = power.mean(axis=1)
    floor_count = floor_mask.sum(axis=0)
    floor = np.einsum("mnf,nf->mf", power, floor_mask, optimize=True) / np.maximum(1, floor_count)
    floor[:, floor_mask.mean(axis=0) < 0.25] = np.nan
    line = line_stats(power, orders, coverage, observations)
    del power
    coherence = np.empty((PAIRS[0].size, len(octave_masks)))
    correlation = np.empty(PAIRS[0].size)
    p_inband = psd[:, IN_BAND].sum(axis=1)
    for p, (i, j) in enumerate(zip(*PAIRS, strict=True)):
        csd = np.einsum("nf,nf->f", z[i], z[j].conj())
        msc = np.abs(csd) ** 2 / np.maximum(psd[i] * psd[j], 1.0e-40)
        coherence[p] = [np.mean(msc[b]) for b in octave_masks]
        correlation[p] = np.sum(csd[IN_BAND].real) / np.sqrt(
            max(p_inband[i] * p_inband[j], 1.0e-40)
        )
    del z
    n, h = sim.LEVEL_NFFT, sim.LEVEL_HOP
    f = np.fft.rfftfreq(n, 1 / SR)
    frame_psd = np.abs(sim._stft(audio, n, h)) ** 2 * (2.0 / (SR * np.sum(hann(n, sym=False) ** 2)))
    env = band_power(frame_psd, band_masks(f, octave_edges), SR / n)
    avg = env.mean(axis=1, keepdims=True)
    d_bands = db(band_power(psd, octave_masks, DF))
    raw_power = np.einsum("mt,mt->m", audio, audio) / audio.shape[1]
    return dict(
        psd=psd,
        floor_dbfs_hz=db(floor),
        line=line,
        third_dbfs=db(band_power(psd, THIRD_MASKS, DF)),
        raw_rms_dbfs=db(raw_power),
        raw_pooled_dbfs=db(raw_power.mean()).item(),
        inband_rms_dbfs=db(p_inband * DF),
        inband_pooled_dbfs=db(p_inband.mean() * DF).item(),
        octave_dbfs=d_bands,
        octave_relative_db=d_bands - d_bands.mean(axis=0),
        coherence=coherence,
        correlation=correlation,
        sorted_frame_dbfs=np.sort(db(env), axis=1),
        mod_abs_db=db(sim._mod_spectrum(env - avg, SR / h)),
        mod_norm_db=db(sim._mod_spectrum(env / np.maximum(avg, EPS) - 1.0, SR / h)),
    )


def compare(ref, arm):
    octave_masks = octave_layout()[1]
    third_delta = arm["third_dbfs"] - ref["third_dbfs"]
    ltas_delta = db(arm["psd"][:, IN_BAND]) - db(ref["psd"][:, IN_BAND])
    lsd = np.sqrt(np.mean(ltas_delta**2, axis=1))
    raw_delta = arm["raw_pooled_dbfs"] - ref["raw_pooled_dbfs"]
    ref_l, arm_l = ref["line"], arm["line"]
    k = min(ref_l["orders"].size, arm_l["orders"].size)
    strong = (ref_l["snr_db"][..., :k] >= STRONG_DB) & arm_l["support_ok"][:, :k]
    line_delta = {
        name: arm_l[name][..., :k] - ref_l[name][..., :k]
        for name in ("power_dbfs", "snr_db", "halfwidth80_hz", "sideband_to_core_db")
    }
    strong_errors = np.abs(line_delta["power_dbfs"])[strong]
    rotor_strong_orders = (strong.sum(axis=0) >= MIN_STRONG_MICS_PER_ORDER).sum(axis=-1)
    min_frames = max(2, int(np.ceil(0.25 * ref_l["n_frames"])))
    overlap_loss = (
        (ref_l["track_contained_frames"] >= min_frames) & (ref_l["isolated_frames"] < min_frames)
    ).sum(axis=-1)
    floor_delta = arm["floor_dbfs_hz"] - ref["floor_dbfs_hz"]
    mic_delta = arm["octave_relative_db"] - ref["octave_relative_db"]
    msc_delta = arm["coherence"] - ref["coherence"]
    corr_delta = arm["correlation"] - ref["correlation"]
    mod_abs_delta = arm["mod_abs_db"] - ref["mod_abs_db"]
    mod_norm_delta = arm["mod_norm_db"] - ref["mod_norm_db"]
    w1 = np.abs(arm["sorted_frame_dbfs"] - ref["sorted_frame_dbfs"]).mean(axis=1)
    summary = dict(
        median_third_octave_abs_db=finite_median(np.abs(third_delta)),
        abs_raw_rms_delta_db=abs(raw_delta),
        raw_rms_delta_db=raw_delta,
        inband_rms_delta_db=arm["inband_pooled_dbfs"] - ref["inband_pooled_dbfs"],
        median_narrowband_ltas_lsd_db=finite_median(lsd),
        median_strong_exclusive_power_abs_db=finite_median(strong_errors),
        strong_exclusive_mic_order_cells=int(strong.sum()),
        strong_exclusive_orders_by_original_track_row=rotor_strong_orders,
        reference_orders_lost_to_overlap_by_original_track_row=overlap_loss,
        strong_cells_censored_in_arm=int((strong & arm_l["net_censored"][..., :k]).sum()),
        median_strong_exclusive_snr_abs_db=finite_median(np.abs(line_delta["snr_db"])[strong]),
        median_strong_halfwidth80_abs_hz=finite_median(
            np.abs(line_delta["halfwidth80_hz"])[strong]
        ),
        median_strong_sideband_to_core_abs_db=finite_median(
            np.abs(line_delta["sideband_to_core_db"])[strong]
        ),
        n_strong_halfwidth80_cells=int(np.isfinite(line_delta["halfwidth80_hz"][strong]).sum()),
        n_strong_sideband_to_core_cells=int(
            np.isfinite(line_delta["sideband_to_core_db"][strong]).sum()
        ),
        median_offline_floor_abs_db=finite_median(np.abs(floor_delta)),
        median_offline_floor_signed_db=finite_median(floor_delta),
        median_mic_relative_level_abs_db=finite_median(np.abs(mic_delta)),
        mean_pair_octave_msc_abs_diff=finite_mean(np.abs(msc_delta)),
        mean_pair_octave_msc_signed_diff=finite_mean(msc_delta),
        mean_pair_inband_correlation_abs_diff=finite_mean(np.abs(corr_delta)),
        mean_frame_level_w1_db=finite_mean(w1),
        median_abs_modulation_psd_delta_db=finite_median(np.abs(mod_abs_delta)),
        median_norm_modulation_psd_delta_db=finite_median(np.abs(mod_norm_delta)),
    )
    details = dict(
        summary=summary,
        raw_rms_levels_dbfs_by_mic=dict(
            reference=ref["raw_rms_dbfs"],
            candidate=arm["raw_rms_dbfs"],
            signed_delta=arm["raw_rms_dbfs"] - ref["raw_rms_dbfs"],
        ),
        raw_rms_levels_dbfs_pooled=dict(
            reference=ref["raw_pooled_dbfs"], candidate=arm["raw_pooled_dbfs"]
        ),
        inband_rms_delta_db_by_mic=arm["inband_rms_dbfs"] - ref["inband_rms_dbfs"],
        third_octave_levels_dbfs=dict(
            reference=ref["third_dbfs"], candidate=arm["third_dbfs"], signed_delta=third_delta
        ),
        narrowband_ltas_lsd_db_by_mic=lsd,
        order_comparison=dict(
            strong_selection=strong,
            signed_delta=line_delta,
            qualified_common_orders=ref_l["support_ok"][:, :k] & arm_l["support_ok"][:, :k],
            median_strong_power_abs_db_by_track_row=[
                finite_median(np.abs(line_delta["power_dbfs"][:, r])[strong[:, r]])
                for r in range(ROTORS)
            ],
        ),
        offline_floor=dict(
            n_joint_frequency_bins=np.isfinite(floor_delta).all(axis=0).sum(),
            signed_median_db_by_mic_octave=[
                [finite_median(row[b]) for b in octave_masks] for row in floor_delta
            ],
            absolute_median_db_by_mic_octave=[
                [finite_median(np.abs(row[b])) for b in octave_masks] for row in floor_delta
            ],
        ),
        spatial=dict(
            original_mic_pairs_1_based=np.column_stack(PAIRS) + 1,
            reference_mic_octave_dbfs=ref["octave_dbfs"],
            candidate_mic_octave_dbfs=arm["octave_dbfs"],
            mic_relative_octave_delta_db=mic_delta,
            reference_octave_msc=ref["coherence"],
            candidate_octave_msc=arm["coherence"],
            reference_inband_mic_corr=ref["correlation"],
            candidate_inband_mic_corr=arm["correlation"],
        ),
        temporal=dict(
            octave_frame_level_w1_db=w1,
            absolute_modulation_psd_delta_db=mod_abs_delta,
            normalised_modulation_psd_delta_db=mod_norm_delta,
        ),
    )
    return details


def gate(summary):
    metrics = protocol()["pass_bar"]["metrics"]
    failed = [key for key in metrics if summary[key] > GATE_DB]
    lacking = [
        r + 1
        for r, count in enumerate(summary["strong_exclusive_orders_by_original_track_row"])
        if count < MIN_STRONG_ORDERS_PER_ROTOR
    ]
    missing = [key for key in metrics if not np.isfinite(summary[key])]
    status = "fail" if failed else ("inconclusive" if lacking or missing else "pass")
    return dict(
        status=status,
        failed_metrics=failed,
        missing_metrics=missing,
        original_track_rows_lacking_strong_coverage_1_based=lacking,
    )


def load_support(path, entry):
    from experiments.noise_model import similarity as sim

    with np.load(path, allow_pickle=False) as data:
        audio = data["audio"].astype(np.float64)
        rates = data["rates"]
        ts = data["times_s"]
        sr = int(data["sr"].item())
    expected_samples = round((entry["end_s"] - entry["start_s"]) * SR)
    if sr != SR or audio.shape != (MICS, expected_samples) or audio.shape[1] < NFFT + HOP:
        raise ValueError(
            f"{path}: expected 8-channel 16 kHz complete support, got {audio.shape} at {sr}"
        )
    if not (
        ts.ndim == 1
        and ts.size >= 2
        and np.all(np.isfinite(ts))
        and np.all(np.diff(ts) > 0)
        and rates.shape == (ROTORS, ts.size)
        and np.all(np.isfinite(rates))
        and np.all(rates >= sim.MIN_RPS)
        and np.all(np.isfinite(audio))
    ):
        raise ValueError(
            f"{path}: invalid stationary four-rotor conditioning or nonfinite waveform"
        )
    grid = np.arange(audio.shape[1]) / SR
    sample_rates = np.stack([np.interp(grid, ts, r) for r in rates])
    support = dict(
        grid_first_s=ts[0],
        grid_last_s=ts[-1],
        grid_points=int(ts.size),
        samples_with_left_hold=int((grid < ts[0]).sum()),
        samples_with_right_hold=int((grid > ts[-1]).sum()),
        rate_quantile_levels=[0.0, 0.05, 0.5, 0.95, 1.0],
        rate_quantiles_rev_s_by_original_row=np.quantile(
            sample_rates, [0.0, 0.05, 0.5, 0.95, 1.0], axis=1
        ).T,
    )
    return audio, sample_rates, support


def render(arm, entry, rates):
    from data_processing.noise_model.render import render_noise

    payload = arm["payload"]
    rows = payload["source"]["rotor_rows_by_key"][entry["key"]]
    if sorted(rows) != list(range(ROTORS)):
        raise ValueError(f"{entry['key']}: invalid fit rotor row permutation: {rows!r}")
    wave, diag = render_noise(
        payload, rates[rows], sr=SR, n_mics=MICS, seed=SEED, return_diagnostics=True
    )
    if wave.shape != (MICS, rates.shape[1]) or not np.isfinite(wave).all():
        raise ValueError(
            f"{entry['key']}: render produced invalid PCM shape {wave.shape} or nonfinite audio"
        )
    phase_entries = payload["params"]["mic_response"].get("line_phase", [])
    phase = dict(
        supported=len(phase_entries),
        within_render_order_cap=sum(e["order"] <= diag["n_orders"] for e in phase_entries),
    )
    return wave, dict(
        payload_sha256=arm["sha256"],
        canonical_to_input_rotor_rows_0_based=rows,
        renderer=diag,
        render_seed=SEED,
        payload_kind=payload["kind"],
        payload_band_hz=payload["band_hz"],
        motor_orders=payload["params"].get("motor_orders", []),
        training_line_phase_entry_counts=phase,
    )


def slug(s):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", s):
        raise ValueError(f"unsafe case or arm identifier: {s!r}")
    return s


def speed_range_coverage(spec, rates):
    lo = np.asarray(spec["speed_min_rps"])
    hi = np.asarray(spec["speed_max_rps"])
    if (
        lo.shape != (ROTORS,)
        or hi.shape != (ROTORS,)
        or not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(hi >= lo))
    ):
        raise ValueError("local bundle has invalid canonical training rotor speed ranges")
    ordered = rates[spec["rotor_rows"]]
    below, above = ordered < lo[:, None], ordered > hi[:, None]
    inside = ~(below | above)
    return dict(
        canonical_train_min_rps=lo,
        canonical_train_max_rps=hi,
        canonical_held_min_rps=ordered.min(axis=1),
        canonical_held_max_rps=ordered.max(axis=1),
        canonical_held_fraction_inside_by_rotor=inside.mean(axis=1),
        canonical_held_fraction_below_by_rotor=below.mean(axis=1),
        canonical_held_fraction_above_by_rotor=above.mean(axis=1),
        canonical_held_fraction_all_rotors_inside=inside.all(axis=0).mean(),
    )


def avq_evaluate(
    manifest, arms, out, snapshot, *, local_bundle=None, fresh_against=None, renderer_overlay=None
):
    import scipy

    from data_processing.noise_model.render import render_noise

    entries = [row for row in read_json(manifest) if row["split"] == "test"]
    if not entries:
        raise ValueError(f"no held-out supports in {manifest}")
    case_names = [slug(entry["case"]) for entry in entries]
    if len(set(case_names)) != len(entries):
        raise ValueError(f"expected distinct held-out case identifiers, got {case_names}")
    diagnostic = local_bundle is not None
    if diagnostic:
        # main() requires --local-bundle and --fresh-against together.
        assert fresh_against is not None
        prior_entries = read_json(fresh_against)
        for row in entries:
            for prior in prior_entries:
                same_recording = (row["dataset"], row["key"]) == (prior["dataset"], prior["key"])
                if same_recording and max(row["start_s"], prior["start_s"]) < min(
                    row["end_s"], prior["end_s"]
                ):
                    raise ValueError(
                        f"fresh support {row['id']} overlaps prior support {prior['id']}"
                    )
        if set(arms["local"]) != {row["key"] for row in entries}:
            raise ValueError(
                "local bundle must supply one payload for every exact staged setting, with no extras"
            )
        save_json(
            out / "diagnostic_design.json",
            dict(
                status="secondary, triggered by the primary comparison; does not replace that verdict",
                design="Test unchanged original long fit against a train-only, per-operating-point response fit on newly staged supports. Match seeds, held-out trajectory conditioning, and original full-support and repeat-estimator rules.",
                phase="The frozen protocol describes the original long renderer's phase law. The local-response payload may additionally supply TRAIN-fitted intermic line phases through the optional v4 extension; this is not a fitted broadband coherence law.",
                fit_bundle=str(local_bundle),
                fit_bundle_sha256=digest(local_bundle),
                prior_manifest_sha256=digest(fresh_against),
                pooling="None: report every case separately, including the four-second case. Two-frame repeat coherence and other few-frame diagnostics have high sampling variability; unqualified exclusive orders remain missing.",
                listen="Per case, the first two seconds of real and local only; unchanged long is scored but not exported.",
                scope="Same three AVQ settings with new excerpts; not cross-speed generalization.",
            ),
        )
    save_json(out / "protocol.json", protocol())
    stats_by_case, listen = {}, []
    for case, entry in zip(case_names, entries, strict=True):
        path = manifest.parent / entry["file"]
        raw, rates, track_info = load_support(path, entry)
        print(f"{case}: {raw.shape[1] / SR:g} s, {len(arms)} production renders", flush=True)
        inp_receipt = dict(
            manifest_entry=entry, staged_support_sha256=digest(path), conditioning=track_info
        )
        waveforms, receipts = {"real": raw}, {}
        for arm_name, arm in arms.items():
            chosen = arm[entry["key"]] if diagnostic and arm_name == "local" else arm
            waveforms[arm_name], receipts[arm_name] = render(chosen, entry, rates)
        if diagnostic:
            chosen = arms["local"][entry["key"]]
            rows = receipts["local"]["canonical_to_input_rotor_rows_0_based"]
            if (
                rows != chosen["rotor_rows"]
                or rows != receipts["long"]["canonical_to_input_rotor_rows_0_based"]
            ):
                raise ValueError(
                    f"{case}: local payload or bundle changed the original long rotor row mapping"
                )
            receipts["local"]["conditioning_range_coverage"] = speed_range_coverage(chosen, rates)
        geom = line_geometry(rates)
        full = {name: summarize(wave, geom) for name, wave in waveforms.items()}
        full_cmp = {name: compare(full["real"], full[name]) for name in arms}
        n_half = raw.shape[1] // 2
        repeat: dict[str, Any] = dict(
            status="unavailable",
            reason="each equal-length half needs at least two complete LTAS frames",
        )
        if n_half >= NFFT + HOP:
            half_first = summarize(raw[:, :n_half], line_geometry(rates[:, :n_half]))
            geom_second = line_geometry(rates[:, -n_half:])
            second = {
                name: summarize(wave[:, -n_half:], geom_second) for name, wave in waveforms.items()
            }
            repeat = dict(
                status="available",
                samples_per_half=n_half,
                complete_ltas_frames_per_half=second["real"]["line"]["n_frames"],
                early_median_rev_s=np.median(rates[:, :n_half], axis=1),
                late_median_rev_s=np.median(rates[:, -n_half:], axis=1),
                real_repeat=compare(half_first, second["real"]),
                arms={name: compare(half_first, second[name]) for name in arms},
                exclusive_evidence=dict(
                    first_real=half_first["line"],
                    second={name: s["line"] for name, s in second.items()},
                ),
            )
        if not arms:
            stats_by_case[case] = dict(
                test_input=inp_receipt,
                real_exclusive_evidence=full["real"]["line"],
                matched_length_repeat=repeat,
            )
            continue
        for name, wave in waveforms.items():
            if diagnostic and name == "long":
                continue
            clip = wave[:, : LISTEN_S * SR].copy()
            listen.append((case, name, entry, clip))
        print(
            f"{case}: "
            + ", ".join(
                f"{name}={gate(cmp['summary'])['status']}" for name, cmp in full_cmp.items()
            ),
            flush=True,
        )
        evidence_path = Path("cases") / f"{case}.npz"
        save_json(
            out / "cases" / f"{case}.json",
            dict(
                test_input=inp_receipt,
                render_receipts=receipts,
                spectral_evidence=str(evidence_path),
                exclusive_evidence={name: spec["line"] for name, spec in full.items()},
                comparisons={
                    name: dict(**cmp, practical_amplitude_gate=gate(cmp["summary"]))
                    for name, cmp in full_cmp.items()
                },
                matched_length_repeat=repeat,
            ),
        )
        np.savez_compressed(
            out / evidence_path,
            frequency_hz=FREQ[IN_BAND],
            **{
                f"{name}__ltas_dbfs_hz": db(spec["psd"][:, IN_BAND]).astype(np.float32)
                for name, spec in full.items()
            },
            **{
                f"{name}__isolated_floor_dbfs_hz": spec["floor_dbfs_hz"][:, IN_BAND].astype(
                    np.float32
                )
                for name, spec in full.items()
            },
        )
        repeat_cmp = None
        if repeat["status"] == "available":
            baseline = repeat["real_repeat"]["summary"]
            repeat_cmp = dict(
                real_repeat=baseline,
                samples_per_half=n_half,
                complete_ltas_frames_per_half=repeat["complete_ltas_frames_per_half"],
            )
            for name in arms:
                summary = repeat["arms"][name]["summary"]
                repeat_cmp[name] = dict(
                    summary=summary,
                    selected_excess_over_repeat={
                        key: summary[key] - baseline[key]
                        for key in protocol()["pass_bar"]["metrics"]
                        + ["median_narrowband_ltas_lsd_db", "mean_pair_octave_msc_abs_diff"]
                    },
                )
        stats_by_case[case] = dict(
            case_report=f"cases/{case}.json",
            staged_key=entry["key"],
            source_interval_s=[entry["start_s"], entry["end_s"]],
            duration_s=raw.shape[1] / SR,
            complete_ltas_frames=full["real"]["line"]["n_frames"],
            track_provenance={
                key: entry[key]
                for key in ("guide_kind", "all_measured_centers", "total_centers")
                if key in entry
            },
            comparisons={
                name: dict(summary=cmp["summary"], practical_amplitude_gate=gate(cmp["summary"]))
                for name, cmp in full_cmp.items()
            },
            matched_length_repeat=repeat_cmp,
        )
        if diagnostic:
            stats_by_case[case]["conditioning_range_coverage"] = receipts["local"][
                "conditioning_range_coverage"
            ]
            stats_by_case[case]["training_line_phase_entry_counts"] = {
                name: r["training_line_phase_entry_counts"] for name, r in receipts.items()
            }
    if not arms:
        save_json(
            out / "real_repeat.json",
            dict(
                schema=protocol()["schema"],
                protocol="protocol.json",
                staged_manifest_sha256=digest(manifest),
                cases=stats_by_case,
            ),
        )
        print(f"Wrote pre-fit real repeat ({len(entries)} cases, no audio exported)", flush=True)
        return
    result_dir = "eval-local" if diagnostic else "eval"
    wav_entries = write_listening(out, listen, result_dir)
    aggregate = {}
    for name in () if diagnostic else arms:
        rows = [s["comparisons"][name] for s in stats_by_case.values()]
        gates = [r["practical_amplitude_gate"]["status"] for r in rows]
        scalars = [key for key, value in rows[0]["summary"].items() if np.isscalar(value)]
        aggregate[name] = dict(
            by_case_medians={
                key: finite_median([r["summary"][key] for r in rows]) for key in scalars
            },
            amplitude_status="fail"
            if "fail" in gates
            else ("inconclusive" if "inconclusive" in gates else "pass"),
            case_status_counts={
                status: gates.count(status) for status in ("pass", "inconclusive", "fail")
            },
        )
    report = dict(
        schema=protocol()["schema"],
        protocol="protocol.json",
        listen_manifest="listen_manifest.json",
        inputs=dict(
            staged_manifest_sha256=digest(manifest),
            base_snapshot_sha256=snapshot,
            script_sha256=digest(Path(__file__)),
            numpy=np.__version__,
            scipy=scipy.__version__,
            render_module=render_noise.__module__,
            render_file_sha256=digest(Path(render_noise.__code__.co_filename)),
            phase_renderer_overlay_sha256=renderer_overlay,
            arms={
                name: (
                    {case: payload_receipt(spec) for case, spec in arm.items()}
                    if diagnostic and name == "local"
                    else payload_receipt(arm)
                )
                for name, arm in arms.items()
            },
        ),
        cases=stats_by_case,
        aggregate=aggregate,
        n_listening_wavs=len(wav_entries),
        scope="Same-setting stationary pilot only; no phase, spatial fidelity, or cross-speed claim. The practical gate covers levels and exclusive-line amplitudes only.",
    )
    if diagnostic:
        report.update(diagnostic_design="diagnostic_design.json")
        del report["aggregate"]
        for row in stats_by_case.values():
            original = row["comparisons"]["long"]["summary"]
            local = row["comparisons"]["local"]["summary"]
            row["local_minus_original_long"] = {
                k: local[k] - v
                for k, v in original.items()
                if np.isscalar(v) and not isinstance(v, int)
            }
    save_json(out / "report.json", report)
    print(
        f"Wrote {out / 'report.json'} ({len(entries)} cases, {len(wav_entries)} listening WAVs)",
        flush=True,
    )


def write_listening(out, listen, result_dir):
    import soundfile as sf

    peak = max(float(np.abs(clip).max()) for _, _, _, clip in listen)
    gain = 0.99 / peak if peak >= 1.0 else 1.0
    entries = []
    for case, role, entry, clip in listen:
        rel = Path("wav") / case / f"{role}.wav"
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, (gain * clip).T, SR, subtype="PCM_24")
        entries.append(
            dict(
                case=case,
                role=role,
                path=str(rel),
                sha256=digest(path),
                source_dataset=entry["dataset"],
                source_key=entry["key"],
                source_start_s=entry["start_s"],
                source_end_s=entry["start_s"] + clip.shape[1] / SR,
                samples=clip.shape[1],
                raw_peak_fs=float(np.abs(clip).max()),
                raw_pooled_rms_dbfs=db(np.mean(clip**2)).item(),
            )
        )
    save_json(
        out / "listen_manifest.json",
        dict(
            sample_rate_hz=SR,
            channels=MICS,
            encoding="WAV PCM_24",
            mic_order_1_based=list(range(1, MICS + 1)),
            shared_gain_linear=gain,
            shared_gain_db=db(gain**2).item(),
            relative_to=f"results/stationary_rig_pilot/{result_dir}",
            same_gain_for_all_wavs=True,
            used_for_scoring=False,
            r2_prefix=f"r2://ml-data/artifacts/stationary_rig_pilot/{result_dir}/",
            files=entries,
        ),
    )
    return entries


def load_payload(name, path):
    payload = read_json(path)
    if payload["schema"] != "noise-v4-fit/3" or (payload["n_mics"], payload["n_rotors"]) != (
        MICS,
        ROTORS,
    ):
        raise ValueError(f"{name}: expected noise-v4-fit/3 for eight microphones and four rotors")
    return dict(payload=payload, sha256=digest(path), path=str(path))


def payload_receipt(spec):
    return {k: v for k, v in spec.items() if k != "payload"}


def evaluate_avq(args: argparse.Namespace) -> None:
    """Frozen held-out comparison of the stationary AVQ four-rotor v4 fits.

    Only a saved v4 payload and the staged rotor trajectories go into synthesis.
    Run on uni-cpu; publish only the report and the authorized listening excerpts.
    """
    sys.path.insert(0, str(REPO / "src"))
    ap = args.parser
    if args.protocol_only:
        save_json(args.protocol_only, protocol())
        return
    if args.manifest is None or bool(args.arm) == args.baseline_only:
        ap.error("--manifest and either --baseline-only or at least one --arm are required")
    if bool(args.local_bundle) != bool(args.fresh_against):
        ap.error("--local-bundle and --fresh-against must be supplied together")
    arms = {}
    for spec in args.arm or ():
        name, _, path = spec.partition("=")
        if not path or name in arms or name == "real":
            ap.error(f"arm must have a unique non-real NAME=JSON: {spec!r}")
        arms[slug(name)] = load_payload(name, Path(path))
    if args.local_bundle:
        if set(arms) != {"long"}:
            ap.error("the local-response diagnostic requires unchanged --arm long=JSON")
        bundle = read_json(args.local_bundle)
        arms["local"] = {
            slug(key): dict(
                **load_payload(key, args.local_bundle.parent / setting["payload"]),
                **{
                    field: setting[field]
                    for field in ("rotor_rows", "speed_min_rps", "speed_max_rps")
                },
            )
            for key, setting in bundle["settings"].items()
        }
    avq_evaluate(
        args.manifest,
        arms,
        args.out,
        args.snapshot_sha256,
        local_bundle=args.local_bundle,
        fresh_against=args.fresh_against,
        renderer_overlay=args.phase_renderer_overlay_sha256,
    )


# ----------------------------------------------------------------------------
# line-audit

N = 2 * SR
AUDIT_DF = SR / (2 * N)
AUDIT_BAND = (40, 3200)  # below the anti-alias/interpolation shoulder
MIN_SNR_DB = 8


def spectrum(y, query, w):
    i = query.astype(int)
    a = query - i
    z = y[:, i] * (1 - a) + y[:, np.minimum(i + 1, N - 1)] * a
    return np.fft.rfft(z * w, n=2 * N, axis=-1)[:, : int(3300 / AUDIT_DF)]


def audit_db(x):
    return 10 * np.log10(np.maximum(x, 1e-25))


def rival_distance(f, other_rates):
    return np.min(abs(f - np.maximum(1, np.rint(f / other_rates)) * other_rates))


def case_audit(audio, draws, rates):
    from scipy.signal.windows import hann

    w = hann(N, sym=False)
    t = np.arange(N)
    obs = {}
    for block, start in enumerate(range(0, audio.shape[1] - N + 1, N)):
        sel = slice(start, start + N)
        trajectories = rates[:, sel]
        for r, speed in enumerate(trajectories):
            cycles = np.cumsum(speed) / SR
            query = np.interp(np.linspace(cycles[0], cycles[-1], N), cycles, t)
            hz = (cycles[-1] - cycles[0]) * SR / (N - 1)
            # Rival carriers as frequencies *on this rotor's order grid*.
            others = hz * np.delete(trajectories[:, ::160], r, axis=0) / speed[::160]
            specs = {
                name: spectrum(y[:, sel], query, w) for name, y in {"real": audio, **draws}.items()
            }
            for k in range(1, int(AUDIT_BAND[1] // hz) + 1):
                fc = k * hz
                if fc < AUDIT_BAND[0]:
                    continue
                radius = max(1.75, 0.065 * k)

                if rival_distance(fc, others) < 2 * radius + 1:
                    continue
                lb, ub = (
                    int(np.ceil((fc - radius) / AUDIT_DF)),
                    int(np.floor((fc + radius) / AUDIT_DF)) + 1,
                )
                shoulder = [
                    i
                    for i in range(int((fc - 13) / AUDIT_DF), int((fc + 13) / AUDIT_DF) + 1, 2)
                    if radius + 2.5 <= abs(i * AUDIT_DF - fc) <= 13
                    and rival_distance(i * AUDIT_DF, others) > 2.5
                ]
                left, right = (
                    sum(i * AUDIT_DF < fc for i in shoulder),
                    sum(i * AUDIT_DF > fc for i in shoulder),
                )
                if min(left, right) < 2 or len(shoulder) < 10:
                    continue
                measures = {}
                for name, z in specs.items():
                    line = z[:, lb:ub]
                    gross = np.mean(abs(line) ** 2, axis=-1)
                    bg = np.median(abs(z[:, shoulder]) ** 2, axis=-1) / np.log(2)
                    # Use gross line power for error; never log negative background-subtracted power.
                    cs = line @ line.conj().T
                    _, vec = np.linalg.eigh(cs)
                    u = vec[:, -1]
                    measures[name] = (audit_db(gross), audit_db(gross) - audit_db(bg), u)
                if np.sum(measures["real"][1] >= MIN_SNR_DB) < 3:
                    continue
                obs.setdefault((r, k), []).append((block, measures))
    output = []
    for (r, k), windows in sorted(obs.items()):
        if len(windows) < 3:
            continue  # at least three disjoint 2 s blocks, real-only selection
        cells = {a: [] for a in draws}
        spatial = {a: [] for a in draws}
        real_repeat = []
        for _, m in windows:
            p, s, u = m["real"]
            mask = s >= MIN_SNR_DB
            for arm in draws:
                pp, _, uu = m[arm]
                cells[arm].extend((pp[mask] - p[mask]).tolist())
                spatial[arm].append(float(abs(np.vdot(u, uu))))
        for (_, m1), (_, m2) in zip(windows, windows[1:]):
            real_repeat.append(float(abs(np.vdot(m1["real"][2], m2["real"][2]))))
        output.append(
            dict(
                row=r + 1,
                order=k,
                blocks=[b for b, m in windows],
                delta_db_by_arm=cells,
                steering_similarity_by_arm=spatial,
                real_steering_repeatability=real_repeat,
            )
        )
    return output


def line_audit(args: argparse.Namespace) -> None:
    """Secondary (not the acceptance gate) stationary reconstruction diagnostic.

    A 2 s Hann is evaluated on an equal-shaft-angle grid. This removes labelled
    intra-window drift without choosing a different peak or an alignment for each
    render. Use only repeatedly visible, unblended orders selected from real audio.
    """
    from data_processing.noise_model.render import render_noise

    manifest, models, out = args.manifest, args.models, args.out
    paths = {x.split("=", 1)[0]: Path(x.split("=", 1)[1]) for x in models}
    manifests = {k: read_json(v) for k, v in paths.items()}
    all_rows = []
    for e in read_json(manifest):
        if e["split"] != "test":
            continue
        with np.load(manifest.parent / e["file"]) as data:
            y = data["audio"]
            t = data["times_s"]
            rates = np.stack([np.interp(np.arange(y.shape[1]) / SR, t, z) for z in data["rates"]])
        exact = {
            k: paths[k].parent / desc["settings"][e["key"]]["payload"]
            if "settings" in desc and "params" not in desc
            else paths[k]
            for k, desc in manifests.items()
        }
        rigs = {k: read_json(v) for k, v in exact.items()}
        draws = {
            k: render_noise(
                p,
                rates[p["source"]["rotor_rows_by_key"][e["key"]]],
                sr=SR,
                n_mics=y.shape[0],
                seed=0,
            )
            for k, p in rigs.items()
        }
        rows = case_audit(y, draws, rates)
        summary = []
        for r in range(1, 5):
            rr = [d for d in rows if d["row"] == r]
            a = {}
            for k in rigs:
                if rr:
                    a[k] = {
                        "median_abs_line_db": float(
                            np.median(np.abs(np.concatenate([d["delta_db_by_arm"][k] for d in rr])))
                        ),
                        "median_steering_similarity": float(
                            np.median(
                                np.concatenate([d["steering_similarity_by_arm"][k] for d in rr])
                            )
                        ),
                    }
            summary.append(
                dict(
                    row=r,
                    qualifying_orders=[d["order"] for d in rr],
                    arms=a,
                    median_real_steering_repeatability=float(
                        np.median(np.concatenate([d["real_steering_repeatability"] for d in rr]))
                    )
                    if rr
                    else None,
                )
            )
        all_rows.append(
            dict(
                key=e["key"],
                start_s=e["start_s"],
                end_s=e["end_s"],
                summary=summary,
                orders=rows,
                model_sha256={k: digest(v) for k, v in exact.items()},
            )
        )
        print(e["key"], summary, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "report.json",
        dict(
            protocol="secondary carrier-demodulated probe, not a revision of the prespecified primary gate; common 2s disjoint Hann, 40-3200 Hz, >=3 mics at +8dB, >=3 time blocks per rotor/order. Same track warp/line-band for both compared spectra; no fit to held-out audio.",
            models={k: digest(v) for k, v in paths.items()},
            cases=all_rows,
        ),
    )


# ----------------------------------------------------------------------------
# dregon-control

DREGON_RELEASE = "497ea2c5828a6cac19dc23ceabe3e1c4340725265ad99c06bc0218108797cd10"
DREGON_KEY = "motor_allMotors_70"


def mic_assignment(track):
    """Assign families using only first-block, same-order single-motor references."""
    a = np.asarray(track["early_reference_coherence"])
    if a.shape != (2, 4, 4) or not np.all(np.isfinite(a)):
        raise ValueError("expected two disjoint folds × four families × four physical templates")
    mean = a.mean(axis=0)
    scores = sorted(
        (
            (float(np.mean(mean[list(p), np.arange(4)])), p)
            for p in itertools.permutations(range(4))
        ),
        reverse=True,
    )
    return scores[0][1], dict(
        best_mean_coherence=scores[0][0],
        second_mean_coherence=scores[1][0],
        second_permutation=scores[1][1],
        fold_coherences=a.tolist(),
    )


def score(real, gen):
    from scipy.signal import welch

    f, p = welch(real, SR, nperseg=16384, noverlap=8192, axis=-1)
    _, q = welch(gen, SR, nperseg=16384, noverlap=8192, axis=-1)
    band = (f >= 30) & (f <= 7200)
    tiny = max(np.mean(p[:, band]) * 1e-10, 1e-30)

    def db(x):
        return 10 * np.log10(np.maximum(x, tiny))

    d = db(q[:, band]) - db(p[:, band])
    signed = []
    for k in range(-14, 9):
        hz = 1000 * 2 ** (k / 3)
        b = (f >= hz * 2 ** (-1 / 6)) & (f < hz * 2 ** (1 / 6))
        signed.append(db(q[:, b].sum(axis=1)) - db(p[:, b].sum(axis=1)))
    return dict(
        third_octave_rms_db=float(np.mean(np.square(signed)) ** 0.5),
        ltas_lsd_db=float(np.mean(d * d) ** 0.5),
        band_level_bias_db=float(db(q[:, band].sum()) - db(p[:, band].sum())),
        per_band_mean_signed_db=np.mean(signed, axis=1).tolist(),
    )


def calibrate_combined(bench, audio, rates):
    """Learn 8 fixed channel gains and 8 downwash levels; freeze rotor physics."""
    from scipy.signal import welch

    from data_processing.noise_model.v3 import wind_shape
    from data_processing.noise_model.v4 import expected_periodogram

    fit = copy.deepcopy(bench)
    n = 32768
    freq, observed = welch(audio, SR, nperseg=n, noverlap=n // 2, axis=-1)
    observed *= SR / 2  # one-sided density to the v4 two-sided bin-power convention
    speed = np.median(rates, axis=1)
    expected = expected_periodogram(fit, speed, n_fft=n, sr=SR)
    bands = [(f, f * 2 ** (1 / 3)) for f in 500 * 2 ** (np.arange(11) / 3)]
    offsets = []
    for low, high in bands:
        keep = (freq >= low) & (freq < high)
        offsets.append(10 * np.log10(observed[:, keep].sum(axis=1) / expected[:, keep].sum(axis=1)))
    gain_db = np.median(offsets, axis=0)
    pe = fit["params"]["mic_response"]["pair_eq"]
    pe["db"] = (np.asarray(pe["db"]) + gain_db[None, :, None]).tolist()
    expected = expected_periodogram(fit, speed, n_fft=n, sr=SR)
    shape = wind_shape(freq)
    keep = (freq >= 35) & (freq <= 380)
    for trajectory in rates:
        for k in range(1, 8):
            keep &= (freq < k * trajectory.min() - 4) | (freq > k * trajectory.max() + 4)
    excess = (observed[:, keep] - expected[:, keep]) / shape[keep]
    wind_db = 10 * np.log10(np.maximum(np.median(excess, axis=1), 1.0e-20))
    # `flight` is the native v4 serialization for a renderable per-mic wind block;
    # this fit is a bench recording, not a flight.
    fit["kind"] = "flight"
    fit["params"]["wind"] = {"kind": "static_per_mic", "wind_db": wind_db.tolist()}
    fit["combined_bench_calibration"] = {
        "recording": DREGON_KEY,
        "span_s": [7, 17],
        "per_mic_gain_db": gain_db.tolist(),
        "off_line_wind_bins": int(keep.sum()),
        "protocol": "Measured 2.048s Welch / native expected periodogram. One gain per mic from median third-octave power ratio above 500 Hz; one static downwash level from the off-line 35–380 Hz residual. No other parameters fitted.",
    }
    return fit


def dregon_control(args: argparse.Namespace) -> None:
    """Test the *frozen* 20-single-rotor v4 rig on the separate all-four take.

    No tuning on test audio. A unique mapping from acoustic families to Motor1..4
    can be chosen by mic level patterns on an earlier interval; report the runner-up
    rather than treating the result as physical motor telemetry.
    """
    import soundfile as sf
    from scipy.signal import resample_poly

    from data_processing import recording_annotations as ra
    from data_processing.noise_model.render import render_noise
    from data_processing.streams import open_repository

    payload_path, trajectory_path, out, calibrate = (
        args.payload,
        args.track,
        args.out,
        args.calibrate_combined,
    )
    payload = read_json(payload_path)
    track = read_json(trajectory_path)
    rel = ra.open_release(version=DREGON_RELEASE, repo=open_repository())
    idx = rel.index("DREGON-frames")
    record = next(rel.frames(idx, [DREGON_KEY]))[1]
    audio = record["audio"]
    fs = int(audio.tindex.sr)
    if fs != audio.tindex.sr:
        raise ValueError("DREGON source is expected to have an integral native rate")
    assert (
        payload["kind"] == "bench"
        and len(payload["recordings"]) == 20
        and all(q["key"] != DREGON_KEY for q in payload["recordings"])
    )
    assert (
        track["parent_version"] == idx.version
        and track["key"] == DREGON_KEY
        and len(track["times_s"]) >= 3
    )
    t = np.array(track["times_s"])
    r = np.asarray(track["rates_rps"], float)
    assert r.shape == (len(t), 4) and np.all(np.diff(r, axis=1) > 0) and np.all(np.diff(t) > 0)

    def clip(a, b):
        begin = round((a - audio.t_start) * fs)
        end = round((b - audio.t_start) * fs)
        assert 0 <= begin < end <= audio.data.shape[1]
        g = np.gcd(SR, fs)
        return resample_poly(audio.data[:, begin:end], SR // g, fs // g, axis=-1).astype("f4")

    def rates(ts):
        return np.stack([np.interp(ts, t, shaft) for shaft in r.T])

    a, b = track["early_reference_bounds_s"]
    lo, hi = (18.0, 26.0) if calibrate else (28.0, 35.0)
    if b >= lo:
        raise ValueError("assignment data overlap evaluation interval")
    perm, cost = mic_assignment(track)
    real = clip(lo, hi)
    times = lo + np.arange(real.shape[1]) / SR
    rates_in = rates(times)[list(perm)]
    gen = render_noise(payload, rates_in, sr=SR, n_mics=8, seed=0)
    assert gen.shape == real.shape and np.all(np.isfinite(gen))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "conditioning.npz",
        times_s=t,
        rates_rps=r[:, perm].T,
        source_role="anonymous acoustic families remapped to motor templates",
    )
    (out / "trajectory_input.json").write_text(trajectory_path.read_text())
    for name, y in [("real", real), ("c7", gen)]:
        sf.write(out / (name + ".wav"), y[:, : 2 * SR].T, SR, subtype="FLOAT")
    result: dict[str, Any] = dict(
        dataset=idx.dataset,
        key=DREGON_KEY,
        parent_version=idx.version,
        train_single_keys=[v["key"] for v in payload["recordings"]],
        model_path=payload_path.name,
        model_sha256=digest(payload_path),
        fitted_on_target_audio=False,
        permutation_calibration_s=[a, b],
        held_out_s=[lo, hi],
        strictly_unseen_rig=False,
        method="Frozen DREGON single-rotor c7. First-block complex microphone signatures vs independent single-motor templates choose one anonymous-to-physical permutation, not a motor label. No gain or wind refit. Speed conditioning is acoustic, including on the held-out audio, not tachometry.",
        perm_motor_to_rank=perm,
        assignment=cost,
        seed=0,
        common_band_hz=[30, 7200],
        real_vs_c7=score(real, gen),
        real_vs_real_halves=score(real[:, : real.shape[1] // 2], real[:, -(real.shape[1] // 2) :]),
        real_peak=float(np.max(abs(real))),
        generated_peak=float(np.max(abs(gen))),
    )
    if calibrate:
        train_audio = clip(a, b)
        train_rates = rates(a + np.arange(train_audio.shape[1]) / SR)[list(perm)]
        fitted = calibrate_combined(payload, train_audio, train_rates)
        rig_path = out / "joint-rig.json"
        rig_path.write_text(json.dumps(fitted, allow_nan=False) + "\n")
        recovered = render_noise(read_json(rig_path), rates_in, sr=SR, n_mics=8, seed=0)
        sf.write(out / "joint.wav", recovered[:, : 2 * SR].T, SR, subtype="FLOAT")
        result["combined_adaptation"] = {
            **fitted["combined_bench_calibration"],
            "fit_source": str(rig_path.name),
            "wind_db": fitted["params"]["wind"]["wind_db"],
            "held_out_s": [lo, hi],
            "sha256": digest(rig_path),
            "metrics": score(real, recovered),
        }
    write_json(out / "report.json", result)
    print(json.dumps(result), flush=True)


# ----------------------------------------------------------------------------
# catalog

PILOT = "stationary_rig_pilot"
CAMPAIGN = "stationary_all"
CENSUS_IDS = {"as": "3dr_iris"}


def tabulate(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def catalog(args: argparse.Namespace) -> None:
    """Assemble the constant-speed acoustic rig bank; consume only real verified fit/evaluation artifacts.

    The archive ships scripts/stationary_bank_render.py as render.py together with
    the production data_processing.noise_model renderer modules.
    """
    from data_processing.noise_model.v4 import V4Params

    results, out = args.results, args.out
    with (results / "rig_four_panel/rigs.tsv").open(newline="") as src:
        census = list(csv.DictReader(src, delimiter="\t"))
    if len(census) != 10 or sum(int(r["eligible_four_motor_originals"]) for r in census) != 580:
        raise ValueError("unexpected constant-speed four-rotor census")
    rigs = {}
    configurations = {}
    table = []
    scores = []
    members = []
    (out / "rigs").mkdir(parents=True, exist_ok=True)
    motor4 = {
        "rig_id": "agh_motor4",
        "airframe": "AGH quad: motor 4 alone, external AKG C451 B",
        "eligible_four_motor_originals": 0,
    }
    for row in [*census, motor4]:
        rig_id: str = row["rig_id"]
        rid = CENSUS_IDS.get(rig_id, rig_id)
        new = rid not in ("avq", "dregon")
        base = results / CAMPAIGN / rid
        if rid == "avq":
            parent = results / PILOT / "fit/long/rig.json"
        elif rid == "dregon":
            parent = results / PILOT / "dregon-joint/joint-rig.json"
        elif rid in ("maverick", "kuleuven", "f330"):
            sub = {
                "maverick": "drive-witness",
                "kuleuven": "channel-response",
                "f330": "received-power",
            }[rid]
            parent = base / sub / "rig.json"
        else:
            parent = base / "rig.json"
        model = read_json(parent)
        par = V4Params.from_payload(model)
        rel = Path("rigs") / (rid + ".json")
        target = out / rel
        params = model["params"]
        src = model.get("source", {})
        audit = {}
        ids = []
        if rid != "dregon":
            evfile = (base if rid == "avq" else parent.parent) / "evaluation/heldout.json"
            ev = read_json(evfile)
            settings = ev["setting_train_median_rps"]
            observations = src["fit_supports"]
            fitmetrics = read_json((parent.parent if rid == "avq" else base) / "fit_metrics.json")
            audit = fitmetrics["joint"]
            if not ev["cases"] or ev["model_sha256"] != digest(parent):
                raise ValueError(f"{rid} evaluation did not reload the actual final payload")
            if (ev["n_rotors"], ev["n_channels"]) != (par.n_rotors, par.n_mics):
                raise ValueError(rid + " evaluation shape")
            ids = sorted({s["key"] for s in observations})
            ranges = np.array(list(settings.values()))
            for case in ev["cases"]:
                mm = case["metrics"]
                z = mm["fitted"]
                ab = mm.get("flat_amplitude_laws", {})
                rr = mm.get("real_halves", {})
                scores.append(
                    dict(
                        rig=rid,
                        source_key=case["key"],
                        setting=case["setting"],
                        start_s=case["start_s"],
                        end_s=case["end_s"],
                        statistic="median absolute third-octave dB",
                        generated_db=z["third_octave_median_abs_db"],
                        flat_law_db=ab.get("third_octave_median_abs_db", ""),
                        real_repeat_db=rr.get("third_octave_median_abs_db", ""),
                        spectral_lsd_db=z["median_per_mic_ltas_lsd_db"],
                        level_bias_db=z["band_level_signed_db"],
                    )
                )
            reference = ev["reference_train_rps"]
            receipt = fitmetrics["bare_canonical_rerender"]
            if not (
                receipt["shape"][0] == par.n_mics and all(float(v) > 0 for v in receipt["rms"])
            ):
                raise ValueError(rid + " bare replay receipt invalid")
            status = [
                audit[key] for key in ("aero_exponent_status", "floor_b0_status", "floor_b1_status")
            ]
            if model.get("regime_power_calibration", {}).get("accepted"):
                status[0] = model["estimation"]["alpha_aero"]
            limits = sorted(
                {
                    str(s.get("speed_law_limit") or s.get("speed_law_scope") or "")
                    for s in observations
                }
                - {""}
            )
            testkeys = sorted({c["key"] for c in ev["cases"]})
            condition = src.get("canonical_row_gauge", "anonymous")
            bounds = audit.get("coefficients_at_optimizer_bounds", {})
        else:
            evfile = results / PILOT / "dregon-joint/report.json"
            ev = read_json(evfile)
            facts = ev["combined_adaptation"]
            z = facts["metrics"]
            rr = ev["real_vs_real_halves"]
            if digest(parent) != facts["sha256"]:
                raise ValueError("DREGON adaptation hash mismatch")
            observations = model["recordings"]
            ids = sorted({s["key"] for s in observations})
            settings = {}
            for step in sorted({r["throttle"] for r in observations}):
                v = sorted(
                    (r for r in observations if r["throttle"] == step), key=lambda r: r["rotor"]
                )
                assert len(v) == par.n_rotors
                settings[str(step)] = [r["carrier_rev_s"] for r in v]
            ranges = np.array(list(settings.values()))
            reference = np.median(ranges, axis=0).tolist()
            testkeys = [ev["key"]]
            condition = "motor 1–4 from individual motor runs; all-motor assignment by training complex acoustic templates"
            status = ["fitted: five-setting single-motor ladders"] * 3
            bounds = {}
            limits = [
                "Combined-rig microphone gains and static downwash calibrated at one all-on speed only."
            ]
            score = dict(
                rig=rid,
                source_key=ev["key"],
                setting="combined-70",
                start_s=ev["held_out_s"][0],
                end_s=ev["held_out_s"][1],
                statistic="RMS third-octave dB",
                generated_db=z["third_octave_rms_db"],
                flat_law_db="",
                real_repeat_db=rr["third_octave_rms_db"],
                spectral_lsd_db=z["ltas_lsd_db"],
                level_bias_db=z["band_level_bias_db"],
            )
            scores.append(score)
        measured = [s.startswith("fitted") for s in status]
        numeric = [par.alpha_aero, par.floor.b0, par.floor.b1]
        physical = int(observations[0].get("n_physical_rotors", 4))
        if rid == "f330":
            limits.append(
                "Low-throttle held-out rates are test-only: one family lacks independent odd-order scale confirmation."
            )
        if not new and rid == "avq":
            limits.append(
                "Anonymous motor-rank correspondence; cross-speed extrapolation not established."
            )
        if rid == "nss":
            limits.append(
                "One aggregate BPF/3 trajectory on a physical quad. Four independent motor responses and speeds are not identified."
            )
        if rid == "maverick":
            limits.append(
                "Three unsynchronized microphone views. Fractional drive ratio is acoustic, not a verified tooth count. No calibrated inter-mic phase."
            )
        if rid == "kuleuven":
            limits.append(
                "Live speech; the primary acoustic target is reference-cleaned/selected audio, not a separate anechoic drone-only recording."
            )
        if rid == "salford":
            limits.append(
                "Far-field loaded hover at observed geometry; not a geometry-invariant onboard source model."
            )
        if rid == "3dr_iris":
            limits.append(
                "Native audio is 8 kHz. Only the stated frequency band is calibrated; resample for a native-band listening comparison."
            )
        for key in ("profile_aero_db", "profile_motor_db"):
            if not np.isfinite(np.asarray(params[key])).all():
                raise ValueError(f"{rid} non-finite {key}")
        shutil.copyfile(parent, target)
        members.append(rel)
        rigs[rid] = dict(
            airframe=row["airframe"],
            census_id=row["rig_id"],
            prior_or_new="new" if new else "reused",
            payload=rel.as_posix(),
            schema=model["schema"],
            sha256=digest(target),
            source_payload=parent.relative_to(results).as_posix(),
            validation_receipt=evfile.relative_to(results).as_posix(),
            physical_rotors=physical,
            modeled_sources=par.n_rotors,
            microphones=par.n_mics,
            eligible_four_motor_originals=int(row["eligible_four_motor_originals"]),
            installed_rotors=4,
            active_physical_rotors=1 if rid == "agh_motor4" else 4,
            blades=par.blades,
            synthesis_sr=par.sr,
            playback_sr=8000 if rid == "3dr_iris" else par.sr,
            band_hz=list(par.band_hz),
            fit_keys=ids,
            test_keys=testkeys,
            calibration_setting_median_rev_s=settings,
            example_rps_rev_s=list(reference),
            effective_power_check=model.get("regime_power_calibration"),
            rotor_correspondence=condition,
            speed_laws={
                k: {"value": float(v), "status": s, "estimated": m}
                for k, v, s, m in zip(
                    ["alpha_aero", "floor_b0", "floor_b1"], numeric, status, measured, strict=True
                )
            },
            optimizer_bounds=bounds,
            optimizer_converged=audit.get("success"),
            motor_ratio=par.motor_ratio,
            limitations=limits,
            model_qualification=model.get("qualification"),
            mics=model.get("mics"),
            release_sidecars={
                "response_and_fit_metrics": (base if new else parent.parent)
                .relative_to(results)
                .as_posix()
            },
            additional_artifacts=(
                {"per_setting_bundle": PILOT + "/fit-local/bundle.json"}
                if rid == "avq"
                else {"frozen_bench_rig": PILOT + "/dregon/dregon__kappa0__r5__s2__c7.json"}
                if rid == "dregon"
                else {}
            ),
        )
        if rid == "agh_motor4":
            configurations[rid] = rigs.pop(rid)
            configurations[rid]["parent_rig"] = "agh"
            configurations[rid]["received_ladder_evidence"] = (
                "stationary_all/agh/isolated_ladder_evidence.json"
            )
        table.append(
            dict(
                rig=rid,
                airframe=row["airframe"],
                new_fit=new,
                physical_rotors=physical,
                modeled_sources=par.n_rotors,
                mics=par.n_mics,
                n_fit_keys=len(ids),
                n_test_keys=len(testkeys),
                n_settings=len(settings),
                rig_mean_min_rps=f"{ranges.mean(axis=1).min():.3f}",
                rig_mean_max_rps=f"{ranges.mean(axis=1).max():.3f}",
                alpha_aero=f"{numeric[0]:.4f}" if measured[0] else "unmeasured",
                floor_b0=f"{numeric[1]:.4f}" if measured[1] else "unmeasured",
                floor_b1=f"{numeric[2]:.4f}" if measured[2] else "unmeasured",
                fitted_upper_hz=par.band_hz[1],
                payload=rel.as_posix(),
                sha256=digest(target),
            )
        )
    catalog = {
        "schema": "constant-speed-acoustic-rig-bank/1",
        "rig_count": len(rigs),
        "new_fits": sum(x["prior_or_new"] == "new" for x in rigs.values()),
        "payload_count": len(rigs) + len(configurations),
        "standalone_replay": {
            "command": "python render.py . f450 example.wav --seconds 2 --seed 0",
            "python_packages": ["numpy", "scipy", "torch", "numba", "soundfile"],
            "data_access": "none; the archive contains the production renderer and parameter payloads",
        },
        "census": "608 original acquisitions; 580 four-rotor + 28 single-rotor, 10 distinct rig identities",
        "units": "revolutions/s; acoustic power in original digital amplitude units; no SPL calibration implied",
        "geared_compatibility": "Maverick requires noise-v4-fit/4 support; older readers must reject this rig rather than silently synthesize its drive at the propeller rate.",
        "speed_law": "Power scales as (rev_s/f_ref)^alpha_aero for aerodynamic orders. Floor power exponent at f Hz is b0+b1*log2(max(f,band_lo)/2000). Held coefficients are numerical priors, not measured properties. Do not extrapolate beyond measured settings.",
        "rigs": rigs,
        "additional_configurations": configurations,
    }
    write_json(out / "catalog.json", catalog)
    tabulate(out / "fits.tsv", table)
    tabulate(out / "heldout.tsv", scores)
    for name in ["catalog.json", "fits.tsv", "heldout.tsv"]:
        members.append(Path(name))
    files = {str(n): out / n for n in members}
    files["render.py"] = REPO / "scripts/stationary_bank_render.py"
    modules = [
        "__init__",
        "constants",
        "floor",
        "line_phase",
        "ou",
        "params",
        "render",
        "resample",
        "spectrum",
        "v3",
        "v4",
        "wind_sc",
    ]
    for name in (
        "data_processing/__init__.py",
        "data_processing/rps_gating.py",
        *(f"data_processing/noise_model/{m}.py" for m in modules),
    ):
        files[name] = REPO / "src" / name
    files["evidence/agh_motor4_ladder.json"] = (
        results / CAMPAIGN / "agh/isolated_ladder_evidence.json"
    )
    with (
        (out / "rig-parameters.tar.gz").open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tf,
    ):
        for name, path in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            with path.open("rb") as input_file:
                tf.addfile(info, input_file)
    with tarfile.open(out / "rig-parameters.tar.gz", "r:gz") as tf:
        assert set(tf.getnames()) == set(files)
        for r in (*rigs.values(), *configurations.values()):
            f = tf.extractfile(r["payload"])
            if f is None or hashlib.sha256(f.read()).hexdigest() != r["sha256"]:
                raise ValueError(f"archived parameter digest mismatch: {r['payload']}")
    print(
        "Verified",
        len(rigs),
        "serialized rigs;",
        len(scores),
        "held-out cases;",
        digest(out / "rig-parameters.tar.gz"),
        flush=True,
    )


# ----------------------------------------------------------------------------
# command line


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="cmd", required=True)

    def command(name: str, handler: Any) -> argparse.ArgumentParser:
        sub = commands.add_parser(
            name, help=handler.__doc__.splitlines()[0], description=handler.__doc__
        )
        sub.set_defaults(handler=handler, parser=sub)
        return sub

    p = command("fit", fit)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--rig", help="select one rig from a multi-rig manifest")
    p.add_argument("--arm", choices=("long", "short"), required=True)
    p.add_argument("--out", type=Path, required=True, help="one arm directory")
    p.add_argument("--source-sha", required=True, help="SHA-256 of the scoped source overlay")

    p = command("fit-local", fit_local)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--anchor", type=Path, required=True)
    p.add_argument("--anchor-sha", required=True)
    p.add_argument("--source-sha", required=True)
    p.add_argument("--renderer-overlay-sha", required=True)
    p.add_argument("--out", type=Path, required=True)

    p = command("channel-gain", channel_gain)
    p.add_argument("rig", type=Path)
    p.add_argument("metrics", type=Path)
    p.add_argument("out", type=Path)

    p = command("regime-power", regime_power)
    p.add_argument("rig", type=Path)
    p.add_argument("metrics", type=Path)
    p.add_argument("out", type=Path)

    p = command("geared", geared)
    p.add_argument("rig", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)

    p = command("evaluate", evaluate)
    p.add_argument("manifest", type=Path)
    p.add_argument("rig", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shaft-only", type=Path)

    p = command("evaluate-avq", evaluate_avq)
    p.add_argument(
        "--protocol-only", type=Path, help="write fixed protocol without reading any fits or audio"
    )
    p.add_argument(
        "--baseline-only",
        action="store_true",
        help="Measure real repeat without any fit or WAV export",
    )
    p.add_argument("--manifest", type=Path)
    p.add_argument("--arm", action="append", metavar="NAME=JSON")
    p.add_argument(
        "--local-bundle", type=Path, help="diagnostic exact-setting relative payload mapping"
    )
    p.add_argument(
        "--fresh-against", type=Path, help="require new supports not to overlap any prior support"
    )
    p.add_argument("--out", type=Path, default=Path("results/stationary_rig_pilot/eval"))
    p.add_argument("--snapshot-sha256")
    p.add_argument(
        "--phase-renderer-overlay-sha256", help="digest of the verified optional renderer overlay"
    )

    p = command("line-audit", line_audit)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("models", nargs="+", metavar="ARM=RIG_JSON")

    p = command("dregon-control", dregon_control)
    p.add_argument("payload", type=Path)
    p.add_argument("track", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--calibrate-combined", action="store_true")

    p = command("catalog", catalog)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/stationary_all/bank"))

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
