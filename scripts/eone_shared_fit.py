"""Pooled three-rig EONE fit: one audio encoder/curve decoder, one 32-D source code per rig.

One epoch visits each 4 s target once (64 s per rig). All shared gradients use
one clip from each rig per update; the same train-only support determines the
code irrespective of the target or microphone. Validation chooses the shared
network by macro LSD, then independently selects each frozen-network code.
The second recording is opened only after both stages. See crossflight_fit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from crossflight_compute import Cost
from crossflight_fit import RIGS, load_split, score
from eone_shared_observation import RigData, render_record
from eone_shared_timbre import TimbreNet, training_features
from stcmp_score import spectrum, write_json

import wandb
from experiments.generator_paper.eone_baseline import EoneSettings
from training.artifacts import ArtifactStore

NAME = "crossflight-eone-shared-z32"
# Sum of the three published ceilings. Excludes monitoring; approximate, not device instructions.
BUDGET = 176.43e12
EVERY = 5
PATIENCE = 30


def seed_for(*indices):
    return int(np.random.SeedSequence(indices).generate_state(1)[0])


class Experiment:
    def __init__(self, data, device, *, response=True):
        self.device = torch.device(device)
        self.train = {r: load_split(data / r, "train") for r in RIGS}
        self.val = {r: load_split(data / r, "val") for r in RIGS}
        self.manifests = {}
        for r in RIGS:
            meta = json.loads((data / r / "arrays.json").read_text())
            sha = hashlib.sha256((data / r / "manifest.json").read_bytes()).hexdigest()
            if sha != meta["manifest_sha256"]:
                raise ValueError(f"Changed staged manifest for {r}")
            self.manifests[r] = sha
            tr, va = self.train[r], self.val[r]
            if (
                str(tr["recording"]) != str(va["recording"])
                or np.min(np.abs(tr["start_s"][:, None] - va["start_s"])) < 6 - 1e-7
            ):
                raise ValueError(f"Training/validation recording or guard mismatch for {r}")
        max_rpm = max(float(t["rps"].max()) * 60 for t in self.train.values())
        self.cfg = EoneSettings(rpm_max=max(10000, 1000 * math.ceil(max_rpm / 1000)))
        self.obs = {
            r: RigData(r, self.train[r], self.val[r], self.cfg, self.device, response=response)
            for r in RIGS
        }
        self.features = {r: training_features(t["audio"]).to(device) for r, t in self.train.items()}
        self.psds = {r: [spectrum(a) for a in v["audio"]] for r, v in self.val.items()}
        self.net = TimbreNet().to(device)
        self.codes = None
        self.opt = torch.optim.Adam(self.net.parameters(), lr=0.001)
        self.phase = "joint"

    def code(self, rig):
        return self.net.encode(self.features[rig]) if self.codes is None else self.codes[rig]

    def begin_refinement(self):
        self.net.eval().requires_grad_(False)
        self.codes = torch.nn.ParameterDict(
            {r: torch.nn.Parameter(self.code(r).detach().clone()) for r in RIGS}
        )
        self.opt = torch.optim.Adam(self.codes.parameters(), lr=0.01)
        self.phase = "latent"

    def train_epoch(self, epoch):
        self.net.train(self.phase == "joint")
        rng = np.random.default_rng([0, epoch, int(self.phase == "latent")])
        perms = {r: rng.permutation(len(self.train[r]["audio"])) for r in RIGS}
        for i in range(len(perms[RIGS[0]])):
            self.opt.zero_grad(set_to_none=True)
            for j, r in enumerate(RIGS):
                k = int(perms[r][i])
                bank = self.net.decode(self.code(r))
                loss = self.obs[r].loss(
                    bank, "train", k, seed_for(0, epoch, i, j, int(self.phase == "latent"))
                )
                (loss / len(RIGS)).backward()
            params = self.net.parameters() if self.codes is None else self.codes.parameters()
            torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
            self.opt.step()

    @torch.no_grad()
    def evaluate(self):
        self.net.eval()
        row = {}
        for j, r in enumerate(RIGS):
            bank = self.net.decode(self.code(r))
            obs = self.obs[r]
            for s, data in (("train", self.train[r]), ("val", self.val[r])):
                losses = [
                    obs.loss(bank, s, k, seed_for(71, j, k, int(s == "val")))
                    for k in range(len(data["audio"]))
                ]
                row[f"{r}/{s}_loss"] = float(torch.stack(losses).mean())
            row[f"{r}/val_lsd_db"], _ = score(
                partial(obs.render, bank), self.val[r], self.psds[r], 1100, 1
            )
        for k in ("train_loss", "val_loss", "val_lsd_db"):
            row[f"macro/{k}"] = float(np.mean([row[f"{r}/{k}"] for r in RIGS]))
        if not all(map(math.isfinite, row.values())):
            raise ValueError(f"Non-finite metric: {row}")
        return row


def run(args):
    torch.manual_seed(0)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    exp = Experiment(args.data, args.device, response=not args.no_response)
    group = f"{NAME}-no-response" if args.no_response else NAME
    params = sum(v.numel() for v in exp.net.parameters())
    prep_s = time.monotonic() - start
    cfg = dict(
        rigs=list(RIGS),
        seed=0,
        response=not args.no_response,
        epochs_joint=args.joint_epochs,
        epochs_refine=args.refine_epochs,
        n_shared_params=params,
        code_dim=32,
        fixed_observation={r: o.geometry_record for r, o in exp.obs.items()},
        rpm_max=exp.cfg.rpm_max,
        split_manifest_sha256=exp.manifests,
        evaluation_interval=EVERY,
        patience_checks=PATIENCE,
        min_delta_db=0.001,
        total_training_flop_budget=BUDGET,
        joint_budget_share=0.75,
        setup_wall_s=prep_s,
        source=os.getenv("CROSSFLIGHT_REVISION"),
        device=args.device,
    )
    write_json(out / "config.json", cfg)
    best_json = {}
    stats = {}
    updates = 0
    flops = train_s = monitor_s = 0.0
    with (
        wandb.init(
            project="harmonic-noise-suppression",
            group=group,
            name="pooled-seed0",
            mode="disabled" if args.smoke else "online",
            config=cfg,
            dir=str(out.resolve()),
        ) as wb,
        (out / "history.jsonl").open("x", buffering=1) as log,
    ):
        for phase, limit in [("joint", args.joint_epochs), ("latent", args.refine_epochs)]:
            if limit == 0:
                break
            if phase == "latent":
                exp.begin_refinement()
            best = {r: math.inf for r in RIGS}
            selected = {}
            epochs = {}
            encoded_vals = {}
            anchor = best_macro = math.inf
            stale = 0
            best_net = None
            local_cap = BUDGET * 0.75 if phase == "joint" else BUDGET
            per_epoch = 0.0
            epoch = 0
            stop = "epoch_limit"
            meter = Cost("shared_eone", "pooled")
            while True:
                last = epoch >= limit or (epoch > 0 and flops + per_epoch > local_cap)
                if epoch % EVERY == 0 or last:
                    t = time.monotonic()
                    row = exp.evaluate()
                    monitor_s += time.monotonic() - t
                    macro = row["macro/val_lsd_db"]
                    if macro < best_macro:
                        best_macro = macro
                        if phase == "joint":
                            best_net = copy.deepcopy(exp.net.state_dict())
                            epochs = {"joint": epoch}
                    if phase == "latent":
                        for r in RIGS:
                            v = row[f"{r}/val_lsd_db"]
                            if not epoch:
                                encoded_vals[r] = v
                            if v < best[r]:
                                best[r] = v
                                selected[r] = exp.code(r).detach().clone()
                                epochs[r] = epoch
                    if macro < anchor - 0.001:
                        anchor, stale = macro, 0
                    else:
                        stale += 1
                    row.update(
                        phase=phase,
                        epoch=epoch,
                        pooled_epochs=updates,
                        estimated_update_flops=flops,
                        train_wall_s=train_s,
                        monitor_wall_s=monitor_s,
                    )
                    wb.log(row)
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    print(phase, epoch, macro, flops, flush=True)
                    if stale >= PATIENCE:
                        stop = "val_patience"
                        break
                if last:
                    if epoch < limit:
                        stop = "compute_cap"
                    break
                epoch += 1
                updates += 1
                t = time.monotonic()
                if epoch == 1:
                    per_epoch = meter.train_epoch(exp, epoch)
                else:
                    exp.train_epoch(epoch)
                if exp.device.type == "cuda":
                    torch.cuda.synchronize()
                train_s += time.monotonic() - t
                flops += per_epoch
            stats[phase] = dict(
                epochs=epoch,
                selection=epochs,
                stop=stop,
                estimated_update_flops_per_epoch=per_epoch,
                best_macro_val=best_macro,
            )
            if phase == "joint":
                assert best_net is not None
                exp.net.load_state_dict(best_net)
            else:
                best_json = {
                    r: dict(
                        encoded_val_lsd_db=encoded_vals[r],
                        selected_val_lsd_db=best[r],
                        latent_epoch=epochs[r],
                    )
                    for r in RIGS
                }
                assert exp.codes is not None
                with torch.no_grad():
                    for r in RIGS:
                        exp.codes[r].copy_(selected[r])
        if not args.refine_epochs:
            row = exp.evaluate()
            best_json = {
                r: {
                    "encoded_val_lsd_db": row[f"{r}/val_lsd_db"],
                    "selected_val_lsd_db": row[f"{r}/val_lsd_db"],
                    "latent_epoch": 0,
                }
                for r in RIGS
            }
        exp.net.eval()
        path = out / "shared.ckpt"
        artifact: dict[str, Any] = dict(
            schema="shared-eone-z/1",
            net=exp.net.state_dict(),
            settings=asdict(exp.cfg),
            geometry=cfg["fixed_observation"],
            encoded_z={r: exp.net.encode(exp.features[r]).detach().cpu() for r in RIGS},
            z={r: exp.code(r).detach().cpu() for r in RIGS},
        )
        torch.save(artifact, path)
        loaded = torch.load(path, map_location=exp.device, weights_only=True)
        model = TimbreNet().to(exp.device)
        model.load_state_dict(loaded["net"])
        model.eval()
        results = {}
        swap = {}
        with torch.no_grad():
            for r in RIGS:
                obs = exp.obs[r]
                z = loaded["z"][r]
                c = model.decode(z)
                geometry = loaded["geometry"][r]
                rates = exp.val[r]["rps"][0]
                replay = render_record(c, rates, 7, exp.cfg, geometry, exp.device)
                np.testing.assert_allclose(
                    replay, obs.render(exp.net.decode(exp.code(r)), rates, 7), atol=1e-6, rtol=1e-5
                )
                swap[r] = {}
                for other in RIGS:
                    other_bank = model.decode(loaded["z"][other])
                    swap[r][other], _ = score(
                        partial(obs.render, other_bank), exp.val[r], exp.psds[r], 1100, 1
                    )
                if abs(swap[r][r] - best_json[r]["selected_val_lsd_db"]) > 1e-4:
                    raise ValueError("Selected code failed replay")
            # Check an intermediate embedding renders using the frozen model, without input audio.
            mid = model.decode((loaded["z"]["md2"] + loaded["z"]["november"]) / 2)
            w = render_record(
                mid, exp.val["md2"]["rps"][0], 7, exp.cfg, loaded["geometry"]["md2"], exp.device
            )
            if w.shape != exp.val["md2"]["audio"][0].shape or not np.isfinite(w).all():
                raise ValueError("Invalid latent interpolation")
            if not args.smoke:
                for r in RIGS:
                    test = load_split(args.data / r, "test")
                    if str(test["recording"]) == str(exp.train[r]["recording"]):
                        raise ValueError("Test recording overlap")
                    c = model.decode(loaded["z"][r])
                    obs = exp.obs[r]
                    mean, clips = score(
                        partial(obs.render, c), test, [spectrum(x) for x in test["audio"]], 2200, 4
                    )
                    results[r] = dict(
                        **best_json[r],
                        test_recording=str(test["recording"]),
                        test_lsd_db=mean,
                        test_clip_lsd_db=clips,
                    )
                    wb.summary[f"{r}/test_lsd_db"] = mean
        result = dict(
            selection=best_json,
            phases=stats,
            rigs=results,
            swap_val_lsd_db=swap,
            estimated_update_flops=flops,
            train_wall_s=train_s,
            monitor_wall_s=monitor_s,
            setup_wall_s=prep_s,
            n_shared_params=params,
            z={r: v.tolist() for r, v in artifact["z"].items()},
            wandb_url=wb.url,
        )
        if not args.smoke:
            uri = ArtifactStore(experiment_name=group).upload_checkpoint(path)
            if not uri:
                raise RuntimeError("Checkpoint not published")
            result["checkpoint_uri"] = uri
        write_json(out / "result.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--joint-epochs", type=int, default=300)
    parser.add_argument("--refine-epochs", type=int, default=180)
    parser.add_argument("--no-response", action="store_true", help="no distance gains or EQ")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="verify both stages and portable render, never open test or publish",
    )
    args = parser.parse_args()
    if args.smoke:
        args.joint_epochs = 1
        args.refine_epochs = min(1, args.refine_epochs)
    if args.joint_epochs < 1 or args.refine_epochs < 0:
        parser.error("Joint epochs must be positive and refinement epochs nonnegative")
    run(args)
