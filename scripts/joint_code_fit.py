"""One joint optimization of shared weights and rig IDs; a mono render is scored at every mic.

The two adapters have incompatible native GPU runtimes. The `log` command
runs in the project Python and forwards the native worker's JSON events to W&B.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from crossflight_fit import RIGS, load_split, score
from stcmp_score import spectrum, write_json

GROUP = "crossflight-joint-code-no-response"
EVENT = "@JOINTCODE "


def emit(kind, data):
    print(EVENT + json.dumps([kind, data], allow_nan=False), flush=True)


def log_stream(out):
    import wandb
    from training.artifacts import ArtifactStore

    final = False
    run = None
    try:
        for line in sys.stdin:
            if not line.startswith(EVENT):
                print(line, end="", flush=True)
                continue
            kind, d = json.loads(line[len(EVENT) :])
            if kind == "config":
                run = wandb.init(
                    project="harmonic-noise-suppression",
                    group=GROUP,
                    name=d["arm"],
                    mode="online",
                    config=d,
                    dir=str(out.resolve()),
                )
                if not run.url:
                    raise RuntimeError("W&B did not allocate an online run")
                (out / "wandb_url.txt").write_text(run.url + "\n")
            elif kind == "metrics" and run is not None:
                run.log(d, step=d["epoch"])
                print("epoch", d["epoch"], "macro val LSD", d["macro/val_lsd_db"], flush=True)
            elif kind == "result" and run is not None:
                ckpt = ArtifactStore(experiment_name=f"{GROUP}/{d['arm']}").upload_checkpoint(
                    out / "best.ckpt"
                )
                if not ckpt:
                    raise RuntimeError("Selected checkpoint not published")
                d.update(checkpoint_uri=ckpt, wandb_url=run.url)
                run.summary.update(
                    {
                        "test/macro_lsd_db": d["macro_test_lsd_db"],
                        "best_epoch": d["best_epoch"],
                        "stop": d["stop"],
                        "checkpoint_uri": ckpt,
                        **{f"{r}/test_lsd_db": v["lsd_db"] for r, v in d["test"].items()},
                    }
                )
                write_json(out / "result.json", d)
                final = True
        if not final:
            raise RuntimeError("Worker stopped without a completed fit")
    finally:
        if run is not None:
            run.finish(exit_code=0 if final else 1)


def distance(model, rig, split, spectra, seed, draws):
    m = split["audio"].shape[1]

    def channels(rates, draw_seed):
        y = np.asarray(model.render(rig, rates, draw_seed))
        if y.shape != (1, rates.shape[1]):
            raise ValueError(f"Expected a single source mixture for {rig}, got {y.shape}")
        return np.broadcast_to(y, (m, y.shape[1]))

    return score(channels, split, spectra, seed, draws)


def evaluate(model, train, val, references):
    row = {}
    for rig in RIGS:
        for s in ["train", "val"]:
            row[f"{rig}/{s}_loss"] = float(model.loss(rig, s))
        row[f"{rig}/val_lsd_db"], _ = distance(model, rig, val[rig], references[rig], 1100, 1)
    for metric in ["train_loss", "val_loss", "val_lsd_db"]:
        row[f"macro/{metric}"] = float(np.mean([row[f"{r}/{metric}"] for r in train]))
    if not all(math.isfinite(v) for v in row.values()):
        raise ValueError(f"Nonfinite loss or metric: {row}")
    return row


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    train, val, digests = {}, {}, {}
    for r in RIGS:
        folder = args.data / r
        digest = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
        if digest != json.loads((folder / "arrays.json").read_text())["manifest_sha256"]:
            raise ValueError(f"Published split changed for {r}")
        train[r], val[r] = (load_split(folder, s) for s in ("train", "val"))
        if (
            str(train[r]["recording"]) != str(val[r]["recording"])
            or np.abs(train[r]["start_s"][:, None] - val[r]["start_s"]).min() < 6 - 1e-7
        ):
            raise ValueError(f"{r}: invalid selection split")
        digests[r] = digest
    refs = {r: [spectrum(x) for x in v["audio"]] for r, v in val.items()}
    start = time.monotonic()
    model = importlib.import_module(f"joint_code_{args.arm}").Fit(
        train, val, args.device, 0, args.out
    )
    cfg = dict(
        arm=args.arm,
        model=model.config,
        manifests=digests,
        seed=0,
        max_epochs=args.epochs,
        min_delta_db=0.001,
        eval_every=5,
        patience_checks=30,
        train_seconds_per_rig=64,
        val_seconds_per_rig=16,
        all_target_mics={r: int(t["audio"].shape[1]) for r, t in train.items()},
        geometry=False,
        channel_eq=False,
        latent_finetune=False,
        source=os.getenv("CROSSFLIGHT_REVISION"),
    )
    prep_s = time.monotonic() - start
    write_json(args.out / "config.json", cfg)
    emit("config", cfg)
    initial_codes = {r: np.array(z, copy=True) for r, z in model.codes().items()}
    if set(initial_codes) != set(RIGS):
        raise ValueError("Expected exactly three rig codes")
    best = anchor = math.inf
    best_epoch = stale = 0
    fit_s = check_s = 0.0
    ckpt = args.out / "best.ckpt"
    stop = "epoch_budget"
    last = 1 if args.smoke else args.epochs
    with (args.out / "history.jsonl").open("x", buffering=1) as log:
        for epoch in range(last + 1):
            if epoch:
                t = time.monotonic()
                model.train_epoch(epoch)
                fit_s += time.monotonic() - t
                if epoch == 1:
                    moves = {
                        r: float(np.linalg.norm(np.asarray(z) - initial_codes[r]))
                        for r, z in model.codes().items()
                    }
                    if not all(np.isfinite(d) and d > 0 for d in moves.values()):
                        raise ValueError(f"Joint code update failed: {moves}")
                    write_json(args.out / "first_epoch_code_change.json", moves)
            if epoch % 5 and epoch != last:
                continue
            t = time.monotonic()
            row = evaluate(model, train, val, refs)
            check_s += time.monotonic() - t
            lsd = row["macro/val_lsd_db"]
            if lsd < best:
                best, best_epoch = lsd, epoch
                model.save(ckpt)
            if lsd < anchor - 0.001:
                anchor, stale = lsd, 0
            else:
                stale += 1
            row.update(
                epoch=epoch, best_epoch=best_epoch, train_wall_s=fit_s, monitor_wall_s=check_s
            )
            log.write(json.dumps(row, allow_nan=False) + "\n")
            emit("metrics", row)
            if stale >= 30:
                stop = "validation_patience"
                break
    model.restore(ckpt)
    replay = np.mean([distance(model, r, val[r], refs[r], 1100, 1)[0] for r in RIGS])
    if not np.isclose(replay, best, rtol=0, atol=2e-4):
        raise ValueError(f"Checkpoint replay {replay} != {best}")
    result: dict[str, Any] = dict(
        arm=args.arm,
        best_epoch=best_epoch,
        final_epoch=epoch,
        best_macro_val_lsd_db=best,
        stop=stop,
        setup_s=prep_s,
        fit_s=fit_s,
        monitor_s=check_s,
        codes=model.codes(),
        test={},
    )
    if not args.smoke:
        for r in RIGS:
            test = load_split(args.data / r, "test")
            if str(test["recording"]) == str(train[r]["recording"]):
                raise ValueError("Test recording reused")
            db, clip_db = distance(model, r, test, [spectrum(x) for x in test["audio"]], 2200, 4)
            if not np.isfinite(db):
                raise ValueError("Nonfinite held-out result")
            result["test"][r] = dict(recording=str(test["recording"]), lsd_db=db, clips_db=clip_db)
        result["macro_test_lsd_db"] = float(np.mean([v["lsd_db"] for v in result["test"].values()]))
    write_json(args.out / "result.json", result)
    emit("result", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "log"))
    p.add_argument("--arm", choices=("eone", "piano"))
    p.add_argument("--data", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.mode == "log":
        log_stream(args.out)
    elif args.arm and args.data and args.epochs >= 1:
        run(args)
    else:
        p.error("fit requires --arm, --data and positive --epochs")
