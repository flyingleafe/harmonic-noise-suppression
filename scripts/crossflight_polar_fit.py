"""Conditional AM/PM Adam on main's frozen cross-recording benchmark.

`fit` takes the affordable, validation-selected unified source fit, estimates
six modulation variances on training audio, and seals a portable checkpoint
using the original validation scorer. Only `test` opens second-flight audio.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from crossflight_fit import RIGS, load_split, score
from stcmp_score import spectrum, write_json

from data_processing.noise_model.render import render_noise

GROUP = "crossflight-polar-128"
UNIFIED = "crossflight-unified-128"
REPLAY_DB = 1e-4  # main's real pilot checkpoint replay tolerance, also checked per clip here


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_support(folder: Path, reference: Path, manifest_sha: str) -> dict:
    """Check the staged split against the actual GH200 input receipt, without opening PCM."""
    new_manifest, old_manifest = (_json(d / "manifest.json") for d in (folder, reference))
    local, published = (_json(d / "arrays.json") for d in (folder, reference))
    if (
        _sha(reference / "manifest.json") != manifest_sha
        or published["manifest_sha256"] != manifest_sha
    ):
        raise ValueError("Archived split is not the unified fit's input manifest")
    if local["manifest_sha256"] != _sha(folder / "manifest.json"):
        raise ValueError("Local staging receipts disagree")
    # Historical stagings differ in the script digest. Compare all remaining metadata
    # and the actual audio, RPS, starts, channel order and recording arrays, not just IDs.
    for m in (old_manifest, new_manifest):
        m.pop("code")
    if old_manifest != new_manifest or set(local["splits"]) != {"train", "val", "test"}:
        raise ValueError("Cross-recording window selection or source identity differs")
    for name, row in local["splits"].items():
        saved = published["splits"][name]
        if row["sha256"] != saved["sha256"] or row["arrays"] != saved["arrays"]:
            raise ValueError(f"{name} samples or speed tracks differ from the published split")
    if (
        not new_manifest["checks"]["test_recording_held_out"]
        or new_manifest["checks"]["min_gap_train_val_s"] < 2 - 1e-7
    ):
        raise ValueError("Recording holdout or train/validation guard violated")
    return new_manifest


def _score(payload: dict, split: dict, refs: list, seed: int, draws: int):
    mics = split["audio"].shape[1]

    def render(rps, draw_seed):
        return np.ascontiguousarray(
            render_noise(payload, rps, sr=16_000, n_mics=mics, seed=draw_seed), dtype=np.float32
        )

    return score(render, split, refs, seed, draws)


def _pedestal_key(payload: dict) -> bytes:
    return hashlib.sha256(
        json.dumps(payload["params"]["pedestal"], sort_keys=True, allow_nan=False).encode()
    ).digest()


def fit(args, folder: Path, reference: Path, out: Path) -> None:
    from crossflight_polar_budget import budget
    from crossflight_polar_calibration import calibrate, candidates

    import wandb

    source = args.results_root / UNIFIED / args.rig / "proposed"
    pilot = args.results_root / UNIFIED / "pilots" / args.rig / "proposed" / "pilot.json"
    b = budget(source, pilot)
    manifest = check_support(folder, reference, b["manifest_sha256"])
    train, val = (load_split(folder, k) for k in ("train", "val"))
    base = _json(source / "best.ckpt.fit.json")
    if (
        str(train["recording"]) != str(val["recording"])
        or str(train["recording"]) != manifest["source"]["train_recording"]
    ):
        raise ValueError("Calibration and selection did not use the registered training recording")
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        group=GROUP,
        rig=args.rig,
        arm="proposed",
        optimiser="Adam only",
        seed=0,
        epoch_audio_seconds=64,
        validation_seconds=16,
        test_seconds=64,
        calibration_recording=str(train["recording"]),
        validation_every=5,
        patience_checks=30,
        min_delta_db=0.001,
        val_draws=1,
        test_draws=4,
        score_band_hz=[125, 3600],
        manifest_sha256=b["manifest_sha256"],
        source_revision=args.revision,
        nominal_params=b["nominal_params"],
        supported_params=b["supported_params"],
        fit_flop_ceiling=b["fit_flop_ceiling"],
        budget=b,
    )
    write_json(out / "config.json", config)
    refs = [spectrum(x) for x in val["audio"]]
    baseline = _score(base, val, refs, 1100, 1)
    np.testing.assert_allclose(
        baseline[1],
        b["history_val_clip_lsd_db"],
        rtol=0,
        atol=REPLAY_DB,
        err_msg="validation replay of the affordable main checkpoint",
    )
    print(
        f"{args.rig}: main validation replay {baseline[0]:.6f} dB, epoch {b['base_epoch']}; building train-only summaries",
        flush=True,
    )
    start = time.monotonic()
    cal, obs, metadata = calibrate(train, base, args.workers)
    np.savez_compressed(out / "train_summaries.npz", calibration=cal, observations=obs)
    write_json(out / "calibration.json", metadata)
    terminal, path = candidates(cal, obs, base)
    train_s = time.monotonic() - start
    write_json(out / "terminal_posterior.json", terminal)
    if set(path) != set(range(5, 601, 5)):
        raise ValueError("Incomplete Adam monitoring trajectory")
    # A class can be withheld at many consecutive checks. Repeated identical renderer
    # inputs with the same four fixed seeds have exactly the same validation readout.
    cache = {_pedestal_key(base): baseline}
    best = anchor = baseline[0]
    best_step = stale = 0
    selected: dict[str, Any] = dict(
        payload=base,
        selected_classes=[False] * 3,
        parameter_counts=base["crossflight"]["sizes"]["parameter_counts"],
    )
    reason = "600_steps"
    start = time.monotonic()
    with wandb.init(
        project=os.getenv("WANDB_PROJECT", "harmonic-noise-suppression"),
        group=GROUP,
        name=f"{args.rig}-proposed",
        job_type="calibration",
        config=config,
        dir=str(out.resolve()),
        mode="online",
    ) as wb:
        if not wb.url:
            raise RuntimeError("No W&B URL for the comparison")
        with (out / "history.jsonl").open("x", buffering=1) as history:
            for step in range(0, 601, 5):
                row = path[step] if step else selected
                key = _pedestal_key(row["payload"])
                if key not in cache:
                    cache[key] = _score(row["payload"], val, refs, 1100, 1)
                metric, clips = cache[key]
                if not math.isfinite(metric):
                    raise ValueError(f"Non-finite validation LSD at {step}")
                if metric < best:
                    best, best_step, selected = metric, step, row
                if step:
                    if metric < anchor - 0.001:
                        anchor, stale = metric, 0
                    else:
                        stale += 1
                log = {
                    "refine_step": step,
                    "val/lsd_db": metric,
                    "val/best_lsd_db": best,
                    "val/best_step": best_step,
                    "val/checks_since_improvement": stale,
                    "eligible_classes": sum(row["selected_classes"]),
                    "train/summary_nll": row.get("Jdata"),
                    "train/negative_log_prior": row.get("Jprior"),
                }
                wb.log(log, step=step)
                history.write(
                    json.dumps(
                        dict(log, val_clip_lsd_db=clips, selected_classes=row["selected_classes"]),
                        allow_nan=False,
                    )
                    + "\n"
                )
                if stale >= 30:
                    reason = "validation_patience"
                    break
        # Terminal validation is diagnostic only; it cannot replace the selected checkpoint.
        end = path[600]
        end_key = _pedestal_key(end["payload"])
        if end_key not in cache:
            cache[end_key] = _score(end["payload"], val, refs, 1100, 1)
        checkpoint = out / "best.ckpt.fit.json"
        portable = selected["payload"]
        if any(selected["selected_classes"]):
            # The old descriptions are still true on the untouched orders, not
            # on those replaced by this fit. Do not change the numerical fields.
            ped = portable["params"]["pedestal"]
            provenance = dict(
                base_payload_sha256=b["portable_sha256"],
                refinement_step=best_step,
                variance_groups=[[1, 3], [4, 8], [9, 20]],
                replaced_variances=selected["selected_classes"],
                rates="training reference",
                method="window-summary MAP, Adam only",
                recording=str(train["recording"]),
            )
            source_info = dict(ped["source"], conditional_override=provenance)
            portable = dict(
                portable, params=dict(portable["params"], pedestal=dict(ped, source=source_info))
            )
        write_json(checkpoint, portable)
        replay = _score(_json(checkpoint), val, refs, 1100, 1)
        np.testing.assert_allclose(
            replay[1], cache[_pedestal_key(selected["payload"])][1], rtol=0, atol=REPLAY_DB
        )
        selection = dict(
            best_epoch=best_step,
            base_epoch=b["base_epoch"],
            final_epoch=step,
            stop=reason,
            val_lsd_db=best,
            val_clip_lsd_db=replay[1],
            baseline_val_lsd_db=baseline[0],
            selected_classes=selected["selected_classes"],
            terminal_selected_classes=end["selected_classes"],
            terminal_val_lsd_db=cache[end_key][0],
            selected_estimates=selected.get("estimates"),
            selected_parameter_counts=selected.get("parameter_counts"),
            train_s=train_s,
            distinct_validation_panels=len(cache) + 1,
            estimated_monitor_flops_upper=b["base_monitor_flops"]
            + (len(cache) + 1) * b["refine_score_flops_per_check_upper"],
            selection_wall_s=time.monotonic() - start,
            checkpoint_sha256=_sha(checkpoint),
            checkpoint_uri=f"r2://ml-data/artifacts/{GROUP}/{args.rig}/proposed/{checkpoint.name}",
            wandb_url=wb.url,
            wandb_run_id=wb.id,
        )
        write_json(out / "selection.json", selection)
        wb.summary.update(
            {
                "val/selected_lsd_db": best,
                "val/selected_step": best_step,
                "base_epoch": b["base_epoch"],
                "val/terminal_lsd_db": cache[end_key][0],
            }
        )
    print(f"{args.rig}: sealed checkpoint at refinement {best_step}, val {best:.6f} dB", flush=True)


def test(args, folder: Path, reference: Path, out: Path) -> None:
    cfg = _json(out / "config.json")
    selection = _json(out / "selection.json")
    checkpoint = out / "best.ckpt.fit.json"
    if (out / "result.json").exists() or selection["checkpoint_sha256"] != _sha(checkpoint):
        raise ValueError("Test already scored or selected checkpoint changed")
    if cfg["source_revision"] != args.revision or cfg["rig"] != args.rig:
        raise ValueError("Test scorer and selected fit differ")
    manifest = check_support(folder, reference, cfg["manifest_sha256"])
    split = load_split(folder, "test")
    rec = str(split["recording"])
    if rec == cfg["calibration_recording"] or rec != manifest["source"]["test_recording"]:
        raise ValueError("Test is not the registered second recording")
    elapsed = time.monotonic()
    metric, clips = _score(_json(checkpoint), split, [spectrum(x) for x in split["audio"]], 2200, 4)
    if not np.isfinite(clips).all():
        raise ValueError("Nonfinite test score")
    result = dict(
        selection,
        test_lsd_db=metric,
        test_clip_lsd_db=clips,
        test_recording=rec,
        test_start_s=split["start_s"].tolist(),
        seed=0,
        test_seed=2200,
        test_draws=4,
        test_wall_s=time.monotonic() - elapsed,
        manifest_sha256=cfg["manifest_sha256"],
        fit_flop_ceiling=cfg["fit_flop_ceiling"],
        estimated_fit_flops_upper=cfg["budget"]["base_fit_flops"]
        + cfg["budget"]["refine_fit_flops_upper"],
    )
    write_json(out / "result.json", result)
    print(f"{args.rig}: {rec}, 16 clips × 4 draws, test {metric:.6f} dB", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fit", "test"))
    p.add_argument("--rig", choices=RIGS, required=True)
    p.add_argument(
        "--data", type=Path, required=True, help="same staged root as crossflight_fit.py"
    )
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--revision", required=True)
    args = p.parse_args()
    reference = args.results_root / "crossflight-adam-64s" / "splits/gracehopper" / args.rig
    out = args.results_root / GROUP / args.rig / "proposed"
    (fit if args.phase == "fit" else test)(args, args.data / args.rig, reference, out)


if __name__ == "__main__":
    main()
