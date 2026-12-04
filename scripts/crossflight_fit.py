"""Adam-only free-flight comparison. Fit one arm on one recording; open the test split only after selection."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from stcmp_score import measure, spectrum, write_json

ARMS = ("proposed", "gp", "eone")
RIGS = ("md2", "november", "d3set")
SAMPLES = 64_000
CLIPS = {"train": 16, "val": 4, "test": 16}
GROUP = "crossflight-adam-64s"


def load_split(folder, split):
    receipt = json.loads((folder / "arrays.json").read_text())
    npz_path = folder / f"{split}.npz"
    with npz_path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        if h.hexdigest() != receipt["splits"][split]["sha256"]:
            raise ValueError(f"Staged samples changed: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    audio, rps = data["audio"], data["rps"]
    if (
        int(data["sample_rate"]) != 16_000
        or audio.ndim != 3
        or audio.shape[::2] != (CLIPS[split], SAMPLES)
        or rps.shape != (CLIPS[split], 4, SAMPLES)
        or not (np.isfinite(audio).all() and np.isfinite(rps).all())
        or np.min(rps) <= 0
    ):
        raise ValueError(f"Invalid {folder}/{split} support: {audio.shape}, {rps.shape}")
    return data


def score(render, split, reference, seed, draws):
    clip_scores = []
    for i, (rps, (_, real)) in enumerate(zip(split["rps"], reference, strict=True)):
        distances = []
        for d in range(draws):
            draw_seed = int(np.random.SeedSequence([seed, i, d]).generate_state(1)[0])
            wave = np.asarray(render(rps, draw_seed))
            if wave.shape != split["audio"][i].shape or not np.isfinite(wave).all():
                raise ValueError(f"Invalid render for clip {i}: {wave.shape}")
            freq, gen = spectrum(wave)
            distances.append(measure(freq, real, gen, 3600)["lsd_db"])
        clip_scores.append(float(np.mean(distances)))
    return float(np.mean(clip_scores)), clip_scores


def run(args):
    import torch
    from crossflight_compute import Cost, ceiling

    import wandb
    from training.artifacts import ArtifactStore

    folder = args.data / args.rig
    manifest_sha = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
    if json.loads((folder / "arrays.json").read_text())["manifest_sha256"] != manifest_sha:
        raise ValueError("Data manifest does not match the staged audio receipt")
    train, val = (load_split(folder, name) for name in ("train", "val"))
    if str(train["recording"]) != str(val["recording"]):
        raise ValueError("Selection validation must come from the training recording")
    if np.min(np.abs(train["start_s"][:, None] - val["start_s"])) < 6 - 1e-7:
        raise ValueError("Missing two-second guard between training and validation clips")
    val_psds = [spectrum(x) for x in val["audio"]]
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    adapter = importlib.import_module(f"crossflight_{args.arm}")
    cost = Cost(args.arm, args.rig) if args.pilot else None
    fit_args = (train, val, args.rig, args.device, args.seed, args.out)
    fit = cost.build(adapter.Fit, *fit_args) if cost is not None else adapter.Fit(*fit_args)
    prep_s = time.monotonic() - start
    config: dict[str, Any] = dict(
        arm=args.arm,
        rig=args.rig,
        seed=args.seed,
        device=args.device,
        calibration_recording=str(train["recording"]),
        manifest_sha256=manifest_sha,
        epoch_audio_seconds=64,
        validation_seconds=16,
        test_seconds=64,
        max_epochs=args.max_epochs,
        validation_every=args.validation_every,
        patience_checks=args.patience,
        min_delta_db=args.min_delta,
        score_band_hz=[125, 3600],
        val_draws=1,
        test_draws=4,
        gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
        source_revision=os.getenv("CROSSFLIGHT_REVISION"),
    )
    if args.arm in ("gp", "proposed"):
        sizes = fit.sizes
        config["source_support"] = {
            key: sizes[key]
            for key in (
                "k_max",
                "n_motor_orders",
                "n_harmonics",
                "n_tasks",
                "n_inputs",
                "nominal_params",
                "optimized_params",
                "n_supported_tasks",
            )
            if key in sizes
        }
        if args.arm == "proposed":
            config["source_support"]["nominal_params"] = sum(
                p.numel() for p in fit.model.params.values()
            )
    if cost is not None:
        cost.train_epoch(fit, 1)
        train_loss, val_loss = cost.loss(fit, "train"), cost.loss(fit, "val")
        dist, _ = score(lambda r, s: cost.render(fit, r, s), val, val_psds, 1100 + args.seed, 1)
        path = args.out / "pilot-best.ckpt"
        fit.save(path)
        fit.restore(path)
        restored, _ = score(fit.render, val, val_psds, 1100 + args.seed, 1)
        if not all(map(math.isfinite, (train_loss, val_loss, dist))) or abs(restored - dist) > 1e-4:
            raise ValueError(
                f"Pilot metric/checkpoint failure: {train_loss=} {val_loss=} {dist=} {restored=}"
            )
        path.unlink()
        write_json(
            args.out / "pilot.json",
            dict(
                config,
                prep_s=prep_s,
                val_lsd_db=dist,
                train_loss=float(train_loss),
                val_loss=float(val_loss),
                accounting=cost.record(),
                estimated_startup_flops=cost.preprocess_train_flops,
                estimated_epoch_flops=cost.train_epoch_flops,
                estimated_val_setup_flops=cost.preprocess_val_flops,
                estimated_check_flops=cost.monitor_flops + cost.val_flops + cost.render_flops,
            ),
        )
        print(
            f"{args.rig}/{args.arm}: real train/val checkpoint replay passed: {dist:.4f} dB",
            flush=True,
        )
        return

    arms = (args.arm,) if args.budget_reference else ARMS
    pilots = [json.loads((args.pilots / args.rig / arm / "pilot.json").read_text()) for arm in arms]
    if not all(
        p["manifest_sha256"] == manifest_sha and p["device"] == args.device and p["arm"] == arm
        for arm, p in zip(arms, pilots, strict=True)
    ):
        raise ValueError("Budget pilots do not match the production split/device/arms")
    if args.budget_reference:
        reference = json.loads(args.budget_reference.read_text())
        if (
            reference["rig"] != args.rig
            or reference["manifest_sha256"] != manifest_sha
            or reference["seed"] != args.seed
            or pilots[0]["source_revision"] != config["source_revision"]
        ):
            raise ValueError("Published budget or new pilot does not match this replay")
        cap = reference["fit_flop_ceiling"]
        config["budget_reference_sha256"] = hashlib.sha256(
            args.budget_reference.read_bytes()
        ).hexdigest()
    else:
        cap = ceiling({p["arm"]: p["accounting"] for p in pilots})["cap_flops"]
    pilot = next(p for p in pilots if p["arm"] == args.arm)
    startup, per_epoch = pilot["estimated_startup_flops"], pilot["estimated_epoch_flops"]
    config.update(
        fit_flop_ceiling=cap, estimated_startup_flops=startup, estimated_epoch_flops=per_epoch
    )
    write_json(args.out / "config.json", config)
    best = anchor = math.inf
    stale = best_epoch = 0
    best_path = args.out / "best.ckpt"
    train_s, eval_s = 0.0, 0.0
    stop = "max_epochs"
    max_affordable = int((cap - startup) // per_epoch)
    if max_affordable < 1:
        raise ValueError("Compute envelope cannot accommodate one epoch")
    last_epoch = min(args.max_epochs, max_affordable)
    with wandb.init(
        project=args.project,
        group=args.group,
        name=f"{args.rig}-{args.arm}",
        job_type="calibration",
        config=config,
        dir=str(args.out.resolve()),
        mode="online",
    ) as wb:
        wb.define_metric("epoch")
        wb.define_metric("*", step_metric="epoch")
        if not wb.url:
            raise RuntimeError("No online W&B run URL was assigned")
        (args.out / "wandb_url.txt").write_text(wb.url + "\n")
        with (args.out / "history.jsonl").open("x", buffering=1) as history:
            checks = 0
            for epoch in range(last_epoch + 1):
                if epoch:
                    t = time.monotonic()
                    fit.train_epoch(epoch)
                    if args.device.startswith("cuda"):
                        torch.cuda.synchronize()
                    train_s += time.monotonic() - t
                if epoch % args.validation_every and epoch != last_epoch:
                    continue
                t = time.monotonic()
                train_loss, val_loss = float(fit.loss("train")), float(fit.loss("val"))
                lsd, clips = score(fit.render, val, val_psds, 1100 + args.seed, 1)
                checks += 1
                if not all(map(math.isfinite, (train_loss, val_loss, lsd))):
                    raise ValueError(
                        f"Nonfinite {args.arm} epoch {epoch}: {train_loss}, {val_loss}, {lsd}"
                    )
                eval_s += time.monotonic() - t
                if lsd < best:
                    fit.save(best_path)
                    best, best_epoch = lsd, epoch
                if lsd < anchor - args.min_delta:
                    anchor, stale = lsd, 0
                else:
                    stale += 1
                row = {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "val/lsd_db": lsd,
                    "val/best_lsd_db": best,
                    "val/best_epoch": best_epoch,
                    "val/checks_since_improvement": stale,
                    "compute/train_seconds_seen": epoch * 64,
                    "compute/estimated_fit_flops": startup + epoch * per_epoch,
                    "compute/estimated_monitor_flops": pilot["estimated_val_setup_flops"]
                    + checks * pilot["estimated_check_flops"],
                    "compute/train_wall_s": train_s,
                    "compute/prepare_wall_s": prep_s,
                    "compute/eval_wall_s": eval_s,
                }
                wb.log(row, step=epoch)
                history.write(json.dumps(dict(row, val_clip_lsd_db=clips), allow_nan=False) + "\n")
                print(
                    f"epoch {epoch}: train {train_loss:.6g} val {val_loss:.6g} LSD {lsd:.4f} best {best:.4f}",
                    flush=True,
                )
                if stale >= args.patience:
                    stop = "validation_patience"
                    break
            else:
                if last_epoch == max_affordable:
                    stop = "compute_ceiling"
        fit.restore(best_path)
        test = load_split(folder, "test")
        if str(test["recording"]) == str(train["recording"]):
            raise ValueError("Test must be on another recording")
        lsd, clips = score(
            fit.render, test, [spectrum(x) for x in test["audio"]], 2200 + args.seed, 4
        )
        if not math.isfinite(lsd):
            raise ValueError("Nonfinite test result")
        store = ArtifactStore(experiment_name=f"{args.group}/{args.rig}/{args.arm}")
        checkpoint = store.upload_checkpoint(best_path)
        if not checkpoint:
            raise RuntimeError(f"Could not publish selected checkpoint {best_path}")
        result = dict(
            stop=stop,
            best_epoch=best_epoch,
            final_epoch=epoch,
            val_lsd_db=best,
            test_lsd_db=lsd,
            test_clip_lsd_db=clips,
            test_recording=str(test["recording"]),
            test_start_s=test["start_s"].tolist(),
            fit_flop_ceiling=cap,
            estimated_fit_flops=startup + epoch * per_epoch,
            wandb_url=wb.url,
            checkpoint_uri=checkpoint,
        )
        wb.summary.update({k: v for k, v in result.items() if not isinstance(v, list)})
        write_json(args.out / "result.json", result)
        print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--rig", choices=RIGS, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--pilot",
        action="store_true",
        help="one real training epoch and validation/reload only; never read test",
    )
    p.add_argument("--pilots", type=Path, help="root of all three calibration-only pilot receipts")
    p.add_argument(
        "--budget-reference",
        type=Path,
        help="reuse a prior config.json's per-rig ceiling with a fresh same-source pilot for this arm",
    )
    p.add_argument("--validation-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=30, help="validation checks, not epochs")
    p.add_argument(
        "--min-delta",
        type=float,
        default=0.001,
        help="minimum cumulative improvement in dB to reset patience",
    )
    p.add_argument("--max-epochs", type=int, default=2000)
    p.add_argument("--project", default=os.getenv("WANDB_PROJECT", "harmonic-noise-suppression"))
    p.add_argument("--group", default=GROUP)
    a = p.parse_args()
    if not a.pilot and a.pilots is None:
        p.error("--pilots is required to enforce a common per-rig fit budget")
    if min(a.validation_every, a.patience, a.max_epochs) < 1 or a.min_delta < 0:
        p.error("Invalid validation interval, patience, epoch cap or min-delta")
    run(a)


if __name__ == "__main__":
    main()
