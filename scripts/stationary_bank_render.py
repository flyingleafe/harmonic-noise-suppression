"""Render from a downloaded stationary acoustic-rig bank, without source PCM.

    python scripts/stationary_bank_render.py results/stationary_all/bank f450 out.wav
    python scripts/stationary_bank_render.py bank kuleuven out.wav --rps 55 61 51 73

Playback defaults to the fit's output rate, except for the genuinely 8 kHz
3DR recording. --conditioning consumes a published evaluation/*-conditioning.npz
in the model's rotor-row order. WAVs are floating point, at fitted digital level.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from data_processing.noise_model.render import render_noise
from data_processing.noise_model.v4 import V4Params


def replay(bank, entry, output, seed=0, seconds=2.0, rps=None, conditioning=None):
    path = bank / entry["payload"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"parameter digest mismatch: {path}")
    model = json.loads(data)
    par = V4Params.from_payload(model)
    if conditioning is not None:
        with np.load(conditioning, allow_pickle=False) as z:
            knots = np.asarray(z["rates"], float)
            times = np.asarray(z["times_s"], float)
            n = int(z["n_samples"])
            sr = int(z["sr"])
        if (
            sr != par.sr
            or knots.shape != (par.n_rotors, len(times))
            or not len(times)
            or not np.all(np.diff(times) > 0)
        ):
            raise ValueError("invalid conditioning axes, shape or rate for this rig")
        grid = np.arange(n) / sr
        speeds = np.stack([np.interp(grid, times, row) for row in knots])
    else:
        rates = np.asarray(entry["example_rps_rev_s"] if rps is None else rps, float)
        n = round(seconds * par.sr)
        if rates.shape != (par.n_rotors,) or n < 1:
            raise ValueError(f"expected {par.n_rotors} shaft rates and a positive duration")
        speeds = np.broadcast_to(rates[:, None], (par.n_rotors, n))
    if not np.isfinite(speeds).all() or np.any(speeds <= 0):
        raise ValueError("shaft rates must be finite and positive in rev/s")
    y = render_noise(model, speeds, sr=par.sr, n_mics=par.n_mics, seed=seed)
    if y.shape != (par.n_mics, n) or not np.isfinite(y).all() or np.any(np.std(y, axis=1) == 0):
        raise ValueError("invalid stochastic output")
    sr = par.sr
    if entry.get("playback_sr", sr) < sr:
        rate = entry["playback_sr"]
        g = np.gcd(rate, sr)
        y = resample_poly(y, rate // g, sr // g, axis=-1)
        sr = rate
    if output is not None:
        sf.write(output, y.T, sr, subtype="FLOAT")
    return {
        "rig": entry["airframe"],
        "payload_sha256": entry["sha256"],
        "seed": seed,
        "rows": par.n_rotors,
        "sr": sr,
        "shape": list(y.shape),
        "rms": np.sqrt(np.mean(y * y, axis=1)).tolist(),
        "float64_sha256": hashlib.sha256(
            np.ascontiguousarray(y, dtype="<f8").tobytes()
        ).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument(
        "rig", help="catalog rig ID, or ALL to verify every payload in a clean process"
    )
    parser.add_argument("output", type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--rps", nargs="+", type=float)
    g.add_argument("--conditioning", type=Path)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    catalog = json.loads((a.bank / "catalog.json").read_text())
    rigs = dict(catalog["rigs"])
    rigs.update(catalog.get("additional_configurations", {}))
    if a.rig == "ALL":
        if a.rps or a.conditioning:
            parser.error("ALL verifies on each rig’s own calibration condition")
        results = {k: replay(a.bank, r, None, a.seed, a.seconds) for k, r in rigs.items()}
        a.output.write_text(
            json.dumps(
                {
                    "catalog_sha256": hashlib.sha256(
                        (a.bank / "catalog.json").read_bytes()
                    ).hexdigest(),
                    "renders": results,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        print("Verified", len(results), "native renders", flush=True)
    else:
        if a.rig not in rigs:
            parser.error("choose " + ", ".join(rigs))
        print(
            json.dumps(
                replay(a.bank, rigs[a.rig], a.output, a.seed, a.seconds, a.rps, a.conditioning)
            ),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
