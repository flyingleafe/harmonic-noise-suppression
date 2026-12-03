#!/usr/bin/env python
"""Reproduce the "July F1 runs" statements of the dataset browser.

The browser page (``docs/explainers/harmonic-noise-datasets.qmd``) says, per
dataset, what the speech-enhancement runs of July 2026 (batch F1) drew as
noise. Those sentences come from this script; its output is ``audit.json``.

Part 1, noise pools. ``conf/online_mix/se_drone_only.yaml`` and
``se_all_harmonic.yaml`` read every open dataset as an ``audio_pool`` with
``holdout: {split: train, valid_shards: 2}`` and ``max_shards: 24``; the
validation sets (``derivations.SE_CATEGORY_NOISE``) take the ``split: valid``
side. ``data_processing.online_mixing._holdout_shards`` implements that split:
the validation side is the last two shards, the training side the remaining
shards capped at the first 24; a dataset with at most two shards is split
inside each shard instead (last 10 % of the key list = validation). This part
replays that rule on the shard key lists and counts samples per content group
on each side. No audio is read.

Part 2, validation clips. Every clip of ``SE-valid-drone`` and of the ``drone``
category of ``SE-valid-harmonic`` stores ``mixture`` and ``target``; the
generator adds unscaled noise to scaled speech, so the noise is their
difference. Three sources feed that category, and each leaves an exact trace:

* ``drone_audio`` clips are about 1 s long and are tiled to 2 s, so the noise
  repeats exactly at a lag equal to the clip length;
* ``DroneAudioSet`` is stored at 16 kHz, so the noise is an exact sub-sequence
  of one channel of one of its validation-side files;
* the two real flights are resampled from 44.1 kHz and match neither test.

Run from the repository root (about 2 minutes, below 1 GB)::

    systemd-run --user --scope --quiet --collect -p MemoryMax=1500M -p MemorySwapMax=0 -- \\
        .venv/bin/python docs/explainers/harmonic-noise-datasets/audit.py
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import re
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import server  # noqa: E402  (the browser backend: dload store, shard indexes, ranged reads)

VALID_SHARDS = 2  # holdout.valid_shards in the two policies and in SE_CATEGORY_NOISE
MAX_SHARDS = 24  # max_shards of every audio_pool source in the two policies
INDEX_FRACTION = 0.1  # _holdout_shards default when a dataset cannot be split by shard


# ─── content groups, from the sample key ──────────────────────────────────────


def g_drone_audio(key: str) -> str:
    cls = key.split("/")[1] if "/" in key else key
    return "not a drone (class `unknown`)" if cls == "unknown" else f"drone (class `{cls}`)"


def g_droneaudioset(key: str) -> str:
    parts = re.sub(r"^\d+_", "", key).split("__")
    if parts[0] == "drone-only-recordings":
        return f"drone only: {parts[1].replace('-only', '')}, {parts[3]}"
    if parts[0] == "drone-with-source-recordings":
        return "drone with loudspeaker speech"
    if parts[0] == "source-only-recordings":
        return "loudspeaker speech, no drone"
    return parts[0]


def g_mimii(key: str) -> str:
    m = re.match(r"(\w+?)_snr(-?\d+)_id_(\d+)_", key)
    return f"{m.group(1)}, unit {m.group(3)}, {int(m.group(2)):+d} dB tier" if m else key


def g_mimii_dg(key: str) -> str:
    return key.split("_")[0]


def g_aerosonicdb(key: str) -> str:
    return "no aircraft" if key.startswith("000000_") else "aircraft"


def g_hornbase(key: str) -> str:
    parts = key.replace("Dataset__Dataset__", "").replace(".wav", "").strip("_").split("_")
    return f"{'no horn' if parts[3].startswith('N') else 'horn'}, device {parts[0]}"


def g_first(key: str) -> str:
    return key.split("__")[0]


def g_key(key: str) -> str:
    return key


POOLS: list[tuple[str, Callable[[str], str]]] = [
    ("drone_audio", g_drone_audio),
    ("DroneAudioSet", g_droneaudioset),
    ("SPCUP19-egonoise", g_first),
    ("new-drone-noises", g_key),
    ("MIMII", g_mimii),
    ("MIMII-DG", g_mimii_dg),
    ("AeroSonicDB", g_aerosonicdb),
    ("HornBase", g_hornbase),
    ("HUSTmotor", g_key),
    ("KAIST-rotating-acoustic", g_key),
]


# ─── part 1: the shard split ─────────────────────────────────────────────────


def sides(idx: server.DatasetIndex) -> tuple[list[int], list[int], str]:
    """Sample indices of the training and the validation side, and the rule used."""
    n = len(idx.shards)
    by_shard: list[list[int]] = [[] for _ in range(n)]
    for i, s in enumerate(idx.shard):
        by_shard[int(s)].append(i)
    if n > VALID_SHARDS:
        train_shards = list(range(n - VALID_SHARDS))[:MAX_SHARDS]
        train = [i for s in train_shards for i in by_shard[s]]
        valid = [i for s in range(n - VALID_SHARDS, n) for i in by_shard[s]]
        rule = (
            f"validation = last {VALID_SHARDS} of {n} shards; "
            f"training = first {len(train_shards)} of the other {n - VALID_SHARDS}"
        )
    else:
        train, valid = [], []
        for ks in by_shard:
            m = len(ks)
            cut = min(max(1, int(np.floor(m * (1.0 - INDEX_FRACTION)))), m - 1) if m > 1 else 0
            train += ks[:cut] if m > 1 else ks
            valid += ks[cut:]
        rule = f"{n} shard(s): validation = last 10 % of each shard's key list"

    def audio(i: int) -> bool:
        return idx.has(i, "audio") or idx.has(i, "wav")

    return [i for i in train if audio(i)], [i for i in valid if audio(i)], rule


def audit_pools(store: server.Store) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, group in POOLS:
        idx = store.index(name)
        train, valid, rule = sides(idx)
        rec: dict[str, Any] = {"version": idx.version, "shards": len(idx.shards), "rule": rule}
        print(f"\n## {name}@{idx.version[:12]}: {rule}")
        for side, members in (("training", train), ("validation", valid)):
            counts = collections.Counter(group(idx.keys[i]) for i in members)
            rec[side] = {"samples": len(members), "groups": dict(counts.most_common())}
            print(f"   {side}: {len(members)} samples with audio")
            for g, v in counts.most_common(8):
                print(f"      {v:6d}  {100 * v / max(1, len(members)):5.1f} %  {g}")
            if len(counts) > 8:
                print(f"      … {len(counts) - 8} more groups")
        out[name] = rec
    return out


# ─── part 2: where the noise of each `drone` validation clip comes from ───────


def exact_period(x: np.ndarray) -> int:
    """The lag in samples at which ``x`` repeats exactly, or 0."""
    n = x.size
    f = np.fft.rfft(x.astype(np.float64), 2 * n)
    r = np.fft.irfft(f * np.conj(f))[:n]
    lag = int(np.argmax(r[2000 : n - 2000])) + 2000
    tol = 2e-6 * max(1e-3, float(np.abs(x).max()))
    for cand in (lag, lag - 1, lag + 1):
        if 0 < cand < n and float(np.abs(x[cand:] - x[:-cand]).max()) <= tol:
            return cand
    return 0


def found_in(x: np.ndarray, files: list[tuple[str, np.ndarray]]) -> str | None:
    """Key of the file one of whose channels contains ``x`` exactly, or None."""
    j = int(np.argmax(np.abs(x[: x.size - 300])))
    tol = 2e-6 * max(1e-3, float(np.abs(x).max()))
    for key, arr in files:
        for ch in arr:
            for h in np.flatnonzero(np.abs(ch - x[j]) <= tol):
                s = int(h) - j
                if s < 0 or s + x.size > ch.size:
                    continue
                if float(np.abs(ch[s : s + x.size] - x).max()) <= tol:
                    return key
    return None


REAL = "real flight (DREGON room 1 or FLY124)"
SPEECH = "DroneAudioSet loudspeaker speech, no drone"
TILED = "drone_audio clip of class `unknown`, tiled"


def audit_validation(store: server.Store) -> dict[str, Any]:
    das = store.index("DroneAudioSet")
    _train, valid, _rule = sides(das)
    files = []
    for i in valid:
        arr = server._full_npy(store, das, i, "audio")
        files.append((das.keys[i], arr[None] if arr.ndim == 1 else arr))
    print("\nDroneAudioSet validation-side files:")
    for key, arr in files:
        print(f"   {key}  {arr.shape}")

    out: dict[str, Any] = {"droneaudioset_validation_files": [k for k, _ in files]}
    for name in ("SE-valid-drone", "SE-valid-harmonic"):
        idx = store.index(name)
        members = [i for i, k in enumerate(idx.keys) if k.startswith("drone_")]

        def noise(i: int, idx: server.DatasetIndex = idx) -> np.ndarray:
            mix = server._full_npy(store, idx, i, "mixture").astype(np.float64)
            tgt = server._full_npy(store, idx, i, "target").astype(np.float64)
            return (mix - tgt).astype(np.float32).reshape(-1)

        with ThreadPoolExecutor(16) as ex:
            noises = list(ex.map(noise, members))
        classes: collections.Counter[str] = collections.Counter()
        by_snr: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        per_clip: dict[str, str] = {}
        for i, x in zip(members, noises, strict=True):
            key = idx.keys[i]
            snr = re.search(r"snr([+-]\d+)", key)
            cls = TILED if exact_period(x) else (SPEECH if found_in(x, files) else REAL)
            classes[cls] += 1
            by_snr[snr.group(1) if snr else "?"][cls] += 1
            per_clip[key] = cls
        n = len(members)
        print(f"\n## {name}@{idx.version[:12]}: {n} clips of the `drone` category")
        for cls, v in classes.most_common():
            print(f"   {v:4d}  {100 * v / n:5.1f} %  {cls}")
        for snr in sorted(by_snr, key=int):
            print(
                f"   SNR {snr} dB: " + "; ".join(f"{v} {c}" for c, v in by_snr[snr].most_common())
            )
        out[name] = {
            "version": idx.version,
            "clips": n,
            "classes": dict(classes.most_common()),
            "by_snr": {s: dict(c) for s, c in sorted(by_snr.items(), key=lambda kv: int(kv[0]))},
            "per_clip": per_clip,
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description='Reproduce the "July F1 runs" statements of the dataset browser.'
    )
    ap.add_argument("--out", type=Path, default=HERE / "audit.json")
    ap.add_argument("--pools-only", action="store_true", help="skip the waveform attribution")
    args = ap.parse_args(argv)
    store = server.Store()
    result: dict[str, Any] = {
        "generated": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "rule": {
            "valid_shards": VALID_SHARDS,
            "max_shards": MAX_SHARDS,
            "index_fraction": INDEX_FRACTION,
        },
        "pools": audit_pools(store),
    }
    if not args.pools_only:
        result["validation"] = audit_validation(store)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
        fh.write("\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
