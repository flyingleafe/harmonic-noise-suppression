"""Refit frozen joint-modulation summaries at half and twice their data precision.

    python scripts/lr_joint_balance.py results/likelihood_revision/joint-modulation/real/md2

The registered unit-power fit remains the main result. This readout does not
render audio, estimate a new covariance, or select a power using test truth.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiments.likelihood_revision import polar_posterior as P  # noqa: E402


def sensitivity(cal: np.ndarray, obs: np.ndarray, default: dict[str, Any]) -> dict[str, Any]:
    panel = P._panel(cal, obs, (0, 1, 2, 3))
    if panel is None:
        return {"status": "no usable observation"}
    keys = ("a", "p", "fraction", "total")
    fits = {"1": {k: default[k] for k in keys}}
    for power in (0.5, 2.0):
        # Changing the data precision by t multiplies its whitened residual by sqrt(t).
        scale = math.sqrt(power)
        powered = replace(
            panel,
            target_white=panel.target_white * scale,
            mean_surface_white=panel.mean_surface_white * scale,
        )
        logs, jd, jp = P._adam(powered, (P._NEUTRAL,), (P._NEUTRAL,))
        result = P._summary(logs[0], jd[0], jp[0], default["usable_features"], len(obs))
        fits[f"{power:g}"] = {k: result[k] for k in keys}
    return {
        "status": "fit",
        "by_likelihood_power": fits,
        "spread": P._comparison(*fits.values()),
    }


def reduce_case(directory: Path) -> Path:
    with (directory / "summary.json").open() as f:
        original = json.load(f)
    mode, case = original["mode"], original["case"]
    with np.load(directory / original["array"], allow_pickle=False) as z:
        np.testing.assert_array_equal(z["design"], P.design_points())
        cal, obs = z["calibration"], z["observations"]
        if mode == "real":
            records = {"real": sensitivity(cal, obs, original["fit"]["default"])}
        elif mode == "matched":
            trials = [
                *original["fit"]["test_records"],
                original["fit"]["mixed_total_out_of_design"],
            ]
            if [(t["condition"], t["seed"]) for t in trials] != list(
                zip(
                    z["observation_conditions"].tolist(),
                    z["observation_seeds"].tolist(),
                    strict=True,
                )
            ):
                raise ValueError("observation order does not match the saved fits")
            records = {
                f"{t['condition']}/s{t['seed']}": sensitivity(
                    cal, obs[:, i], t["full"]["fit"]["default"]
                )
                for i, t in enumerate(trials)
            }
        else:
            raise ValueError(f"unknown mode {mode!r}")
    evidence = {
        "mode": mode,
        "case": case,
        "source": str(directory),
        "nuisance_payload_sha256": original["prepare"]["signature"]["reference"]["payload_sha256"],
        "rule": "t * Jdata + Jprior, t=0.5/1/2, same neutral start, covariance and 600 Adam steps; no selection",
        "records": records,
    }
    dest = directory.parent.parent / "balance" / mode / f"{case}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(evidence, indent=1, allow_nan=False) + "\n")
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directories", type=Path, nargs="+")
    for directory in ap.parse_args().directories:
        print(reduce_case(directory))
