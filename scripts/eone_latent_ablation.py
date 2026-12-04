"""Replay only latent refinement to recover positive-epoch codes; never select on test."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from crossflight_fit import RIGS, load_split, score
from eone_shared_fit import Experiment
from stcmp_score import spectrum, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(0)
    history = [
        json.loads(line) for line in (args.reference / "history.jsonl").read_text().splitlines()
    ]
    positive = [row for row in history if row["phase"] == "latent" and row["epoch"] > 0]
    selected = {r: min(positive, key=lambda x: x[f"{r}/val_lsd_db"]) for r in RIGS}
    ref = json.loads((args.reference / "result.json").read_text())
    exp = Experiment(args.data, "cuda")
    state = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    exp.net.load_state_dict(state["net"])
    exp.begin_refinement()
    config = json.loads((args.reference / "config.json").read_text())
    assert exp.manifests == config["split_manifest_sha256"]
    for r in RIGS:
        torch.testing.assert_close(exp.code(r), state["encoded_z"][r])
    codes = {}
    for epoch in range(1, max(s["epoch"] for s in selected.values()) + 1):
        exp.train_epoch(epoch)
        for r in RIGS:
            if epoch == selected[r]["epoch"]:
                codes[r] = exp.code(r).detach().clone()
    report = {}
    with torch.no_grad():
        for r in RIGS:
            obs = exp.obs[r]
            curves = {
                name: exp.net.decode(z)
                for name, z in [
                    ("encoded", state["encoded_z"][r]),
                    ("positive", codes[r]),
                    ("published", state["z"][r]),
                ]
            }
            val_db, _ = score(
                partial(obs.render, curves["positive"]), exp.val[r], exp.psds[r], 1100, 1
            )
            expected = selected[r][f"{r}/val_lsd_db"]
            # GPU reductions may differ very slightly between otherwise identical runs.
            if abs(val_db - expected) > 0.01:
                raise ValueError(f"Positive-epoch replay mismatch {r}: {val_db} vs {expected}")
            test = load_split(args.data / r, "test")
            psds = [spectrum(x) for x in test["audio"]]
            scores = {}
            for name, bank in curves.items():
                db, clips = score(partial(obs.render, bank), test, psds, 2200, 4)
                scores[name] = {"test_lsd_db": db, "test_clip_lsd_db": clips}
            np.testing.assert_allclose(
                scores["published"]["test_clip_lsd_db"],
                ref["rigs"][r]["test_clip_lsd_db"],
                atol=1e-4,
                rtol=0,
            )
            report[r] = dict(
                positive_epoch=selected[r]["epoch"],
                selected_epoch=ref["selection"][r]["latent_epoch"],
                positive_validation_lsd=val_db,
                archived_validation_lsd=expected,
                **scores,
            )
            print(r, [(k, v["test_lsd_db"]) for k, v in scores.items()], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
