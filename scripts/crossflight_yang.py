"""Fit the integer-period Yang baseline on the frozen 64 s cruise splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from crossflight_fit import RIGS, load_split, score
from stcmp_score import spectrum, write_json

from experiments.generator_paper.baselines import YangFit, fit_yang, render_yang
from experiments.generator_paper.cases import FlightClip


def run(data: Path, references: Path, out: Path, rig: str) -> None:
    folder = data / rig
    reference = json.loads((references / f"{rig}.json").read_text())
    manifest_sha = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
    if (
        manifest_sha != reference["manifest_sha256"]
        or manifest_sha != json.loads((folder / "arrays.json").read_text())["manifest_sha256"]
    ):
        raise ValueError(f"{rig}: not the split used to fit the reference model")
    train = load_split(folder, "train")
    recording = str(train["recording"])
    clips = [
        FlightClip(
            key=f"{recording}@{start:g}",
            rig=rig,
            recording_id=recording,
            start_s=float(start),
            sr=16000,
            audio=audio,
            rps=rates,
            native_sr=16000,
            native_audio=audio,
            regime="cruise",
            provenance={"split": "calibration"},
        )
        for start, audio, rates in zip(train["start_s"], train["audio"], train["rps"], strict=True)
    ]
    t = time.monotonic()
    fitted = fit_yang(clips, seed=0, phase_carry=False, blades=2)
    elapsed = time.monotonic() - t
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "fit.json", fitted.report)
    # Reload the calibrated gains and settings before either evaluation split is opened.
    report = json.loads((out / "fit.json").read_text())
    fit = YangFit(
        report["reference_rps"],
        np.asarray(report["offset_db"]),
        np.asarray(report["slope_db_per_rpm"]),
        report["phase_carry"],
        report["modulation_range_hz"],
        report["white_ratio"],
        report,
    )

    def render(rates, seed):
        return render_yang(fit, rates, sr=16000, rng=np.random.default_rng(seed))

    val = load_split(folder, "val")
    test = load_split(folder, "test")
    if str(val["recording"]) != recording or str(test["recording"]) == recording:
        raise ValueError("Validation and test recordings do not match the protocol")
    val_lsd, _ = score(render, val, [spectrum(a) for a in val["audio"]], 1100, 1)
    lsd, per_clip = score(render, test, [spectrum(a) for a in test["audio"]], 2200, 4)
    if not all(map(math.isfinite, [val_lsd, lsd, *per_clip])):
        raise ValueError(f"{rig}: invalid spectral distance")
    result = dict(
        rig=rig,
        arm="yang",
        seed=0,
        calibration_recording=recording,
        manifest_sha256=manifest_sha,
        calibration_clips=len(clips),
        fit_wall_s=elapsed,
        eq_bands=len(report["eq_centres_hz"]),
        eq_coefficients=fit.offset_db.size + fit.slope_db_per_rpm.size,
        selected_grid_parameters=2,
        val_lsd_db=val_lsd,
        test_lsd_db=lsd,
        test_clip_lsd_db=per_clip,
        test_start_s=test["start_s"].tolist(),
        test_recording=str(test["recording"]),
        draws=4,
    )
    write_json(out / "result.json", result)
    print(json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rig", choices=RIGS, required=True)
    args = parser.parse_args()
    run(args.data, args.reference, args.out, args.rig)


if __name__ == "__main__":
    main()
