"""Time the published 64 s flight workloads on one four-core CPU allocation.

Run one process per arm/rig, serially on the same node. Data staging, imports,
checkpoint selection/I/O, W&B and test scoring are not timed. Setup includes
loading train/validation, building native inputs and calibration. Time first
and three subsequent full updates/checks; extrapolate to the reference epoch
counts, not to a claimed CPU convergence time. Never open test.npz.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import platform
import statistics
import time
from functools import partial
from pathlib import Path

import torch
from crossflight_fit import RIGS, load_split, score
from stcmp_score import spectrum, write_json
from threadpoolctl import threadpool_info, threadpool_limits


def timed(fn):
    t = time.perf_counter()
    result = fn()
    return time.perf_counter() - t, result


def phase(train, evaluate, epochs):
    first_check, vals = timed(evaluate)
    seconds, checks = [], []
    for i in range(1, 5):
        elapsed, _ = timed(partial(train, i))
        seconds.append(elapsed)
        elapsed, vals = timed(evaluate)
        checks.append(elapsed)
    if not all(math.isfinite(v) for v in vals.values()):
        raise ValueError(f"Non-finite validation: {vals}")
    epoch_s, check_s = statistics.median(seconds[1:]), statistics.median(checks[1:])
    return dict(
        gpu_reference_epochs=epochs,
        measured_epoch_s=seconds,
        measured_initial_check_s=first_check,
        measured_check_s=checks,
        steady_epoch_s=epoch_s,
        steady_check_s=check_s,
        projected_update_s=seconds[0] + (epochs - 1) * epoch_s,
        projected_monitor_s=first_check + math.ceil(epochs / 5) * check_s,
        last_metrics=vals,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["gp", "proposed", "shared-eone"])
    p.add_argument("rig", choices=[*RIGS, "pooled"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Published result.json defining the epoch budget",
    )
    args = p.parse_args()
    if (args.arm == "shared-eone") != (args.rig == "pooled"):
        p.error("shared EONE is one pooled fit; other fits take a single rig")
    ref = json.loads(args.reference.read_text())
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    cpu = next(
        s.split(":", 1)[1].strip()
        for s in Path("/proc/cpuinfo").read_text().splitlines()
        if s.startswith("model name")
    )
    phases = {}
    with threadpool_limits(limits=4):
        if args.rig == "pooled":
            from eone_shared_fit import Experiment

            setup_s, exp = timed(lambda: Experiment(args.data, "cpu"))
            phases["joint"] = phase(exp.train_epoch, exp.evaluate, ref["phases"]["joint"]["epochs"])
            transition_s, _ = timed(exp.begin_refinement)
            phases["latent"] = phase(
                exp.train_epoch, exp.evaluate, ref["phases"]["latent"]["epochs"]
            )
        else:
            model = importlib.import_module(f"crossflight_{args.arm}")

            def setup():
                tr, va = (load_split(args.data / args.rig, s) for s in ("train", "val"))
                psd = [spectrum(x) for x in va["audio"]]
                fit = model.Fit(tr, va, args.rig, "cpu", 0, args.out)
                return fit, va, psd

            setup_s, (fit, va, psd) = timed(setup)

            def evaluate():
                tr_loss, val_loss = fit.loss("train"), fit.loss("val")
                lsd, _ = score(fit.render, va, psd, 1100, 1)
                return {"train_loss": tr_loss, "val_loss": val_loss, "val_lsd_db": lsd}

            transition_s = 0.0
            phases["fit"] = phase(fit.train_epoch, evaluate, ref["final_epoch"])
        libs = [
            {k: lib[k] for k in ("internal_api", "prefix", "num_threads")}
            for lib in threadpool_info()
        ]
    fit_s = setup_s + transition_s + sum(s["projected_update_s"] for s in phases.values())
    result = dict(
        arm=args.arm,
        rig=args.rig,
        cpu=cpu,
        hostname=platform.node(),
        affinity=sorted(os.sched_getaffinity(0)),
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        torch_version=str(torch.__version__),
        libraries=libs,
        phases=phases,
        setup_s=setup_s,
        transition_s=transition_s,
        projected_fit_s=fit_s,
        projected_fit_monitor_s=fit_s + sum(s["projected_monitor_s"] for s in phases.values()),
    )
    write_json(args.out / "timing.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
