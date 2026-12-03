#!/usr/bin/env python3
"""Four-shaft rig panel: native-PCM evidence per rig family and its assembly.

Subcommands (former script in parentheses):
  avq             AVQ four-shaft excerpts (rig_four_avq.py)
  bench           KU Leuven, AGH and DREGON bench arrays (rig_four_bench.py)
  bench-records   assemble the bench panel from diagnostics (rig_four_bench_records.py)
  das-prepare     DroneAudioSet screen items (rig_four_das.py prepare)
  das-fit         DroneAudioSet native-PCM four-shaft screen (rig_four_das.py fit)
  das-reduce      DroneAudioSet panel records/summary (rig_four_das.py reduce)
  dregon-plateau  DREGON room-1 four-ESC plateaus (rig_four_dregon_plateau.py)
  panel           assemble all slices against the census (rig_four_panel.py)
  rare            native-PCM diagnostics for the one-take rigs (rig_four_rare.py)

Module-level imports are stdlib and numpy only. scipy, data_processing and the
multiscale_* sibling scripts are imported inside the functions that need them,
so no subcommand loads more than its former script did.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path
from typing import Any, cast

import numpy as np

# Pinned native annotation release read by every slice.
RELEASE = "497ea2c5828a6cac19dc23ceabe3e1c4340725265ad99c06bc0218108797cd10"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


# AVQ ----------------------------------------------------------------------
GUIDES = {"S1_seq1": "archival", "S1_seq2": "archival", "S1_seq3": "vk", "S2_seq1": "vk"}


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2], strict=True))


def witnesses(x, fs, tc, hints, width=2.0):
    from multiscale_avq_replay import peaks, read_family

    n = int(round(width * fs))
    a = int(round((tc - width / 2) * fs))
    y = x[:, a : a + n]
    sp = peaks(y, fs)
    # read_family requires the best observations from both held-apart order/mic sets to agree.
    points = [p for j in range(4) if (p := read_family(sp, hints, j, 1 / width)) is not None]
    if len(points) != 4:
        return None
    values = np.asarray([p[0] for p in points])
    unc = np.asarray([p[1] for p in points])
    orders = [p[2] for p in points]
    if np.min(np.diff(np.sort(values))) < max(0.30, 2 * max(unc)):
        return None
    return values, unc, orders


def spatial(x, fs, centers, points):
    """Held-time spatial signature: cross-mic phase/magnitude repeatability.

    The same order of one shaft has a free common phase across blocks. Score
    only self coherence across microphones after removing that phase. Also
    report coherence for the other shafts on the same harmonic (hard negative).
    """
    from multiscale_avq_replay import CHECK, TRAIN

    vectors = {}
    scores = [[] for _ in range(4)]
    other = [[] for _ in range(4)]
    odd = [set() for _ in range(4)]
    for tc, (rates, _, orders) in zip(centers, points, strict=True):
        n = round(1.0 * fs)
        a = round((tc - 0.5) * fs)
        y = x[:, a : a + n]
        w = np.hanning(n)
        tt = (np.arange(n) - n / 2) / fs
        for j, rate in enumerate(rates):
            for k in orders[j]:
                fr = k * rate
                rivals = np.delete(rates, j)
                if (
                    fr > min(0.42 * fs, 5000)
                    or min(abs(fr - np.maximum(1, np.rint(fr / rivals)) * rivals)) < 2.0
                ):
                    continue
                b = np.exp((-2j * np.pi * fr) * tt) * w
                v = y @ b
                v /= max(np.linalg.norm(v), 1e-30)
                vectors[tc, j, k] = v
                if k % 2:
                    odd[j].add(k)
    for t0, t1 in zip(centers, centers[1:]):
        for j in range(4):
            for k in (*TRAIN, *CHECK):
                v0, v1 = vectors.get((t0, j, k)), vectors.get((t1, j, k))
                if v0 is None or v1 is None:
                    continue
                scores[j].append(float(abs(np.vdot(v0, v1))))
                for r in range(4):
                    vv = vectors.get((t1, r, k))
                    if r != j and vv is not None:
                        other[j].append(float(abs(np.vdot(v0, vv))))
    return [
        {
            "repeated_mic_order_pairs": len(s),
            "median_self": float(np.median(s)) if s else None,
            "median_other": float(np.median(o)) if o else None,
            "odd_orders_observed": sorted(h),
        }
        for s, o, h in zip(scores, other, odd, strict=True)
    ]


def select(key, x, fs, guide):
    tr = guide["track"]
    t = np.asarray(tr["times_s"])
    s = np.asarray(tr["rates_rps"], float)
    lab = np.asarray(tr["provenance"])
    good = (lab == "measured").all(axis=1)
    # Select the longest contiguous interval supported on the previously published
    # guide, not the best outcome of searching the present validation data.
    spans = sorted(longest(good), key=lambda ab: (ab[0] - ab[1], ab[0]))
    a, b = spans[0]
    assert b - a >= 6
    use = np.arange(a, b)
    use = use[(t[use] >= 2) & (t[use] < x.shape[-1] / fs - 2)]
    n = min(12, len(use))
    use = use[(len(use) - n) // 2 : (len(use) - n) // 2 + n]
    rows = []
    for i in use:
        w = witnesses(x, fs, float(t[i]), s[i])
        rows.append(w)
    runs = longest([w is not None for w in rows])
    if not runs:
        return {
            "key": key,
            "dataset": "AVQ",
            "parent_version": guide["parent_version"],
            "recording": key,
            "rig": "AVQ",
            "role": "audio",
            "evidence_class": "unresolved",
            "rates_rps": [],
            "uncertainty_rps": [],
            "start_s": None,
            "time_s": None,
            "end_s": None,
            "evidence": "No fully corroborated center in the selected interval.",
        }
    low, high = max(runs, key=lambda ab: ab[1] - ab[0])
    cent = t[use[low:high]].tolist()
    sel = [w for w in rows[low:high] if w is not None]
    sp = spatial(x, fs, cent, sel)
    mid = len(cent) // 2
    v, u, order = sel[mid]
    sort = np.argsort(v)
    enough = len(cent) >= 3 and all(
        q["repeated_mic_order_pairs"] >= 2 and q["median_self"] >= 0.70 for q in sp
    )
    return {
        "rig": "AVQ",
        "dataset": "AVQ",
        "parent_version": guide["parent_version"],
        "key": key,
        "recording": key,
        "role": "audio",
        "start_s": cent[0] - 0.5,
        "end_s": cent[-1] + 0.5,
        "time_s": cent[mid],
        "rates_rps": v[sort].tolist(),
        "uncertainty_rps": u[sort].tolist(),
        "evidence_class": "corroborated" if enough else "provisional",
        "evidence": f"{len(cent)} consecutive 1-s centers, 2-s Hann spectra; interleaved 4-mic subarrays, disjoint order fits agree within 0.22 rev/s, collision-masked. Median cross-time spatial coherence by family {[round(q['median_self'], 3) if q['median_self'] is not None else None for q in sp]}. Shaft scale from October acoustic families + known 2 blades, not independent RPM.",
        "discovery_window_s": [float(t[use[0]] - 1), float(t[use[-1]] + 1)],
        "native_channels": list(range(8)),
        "spatial": [sp[j] for j in sort],
        "orders": [order[j] for j in sort],
        "uncertainty_kind": "cross-order/cross-microphone tolerance; not a confidence interval",
        "tracks": [
            {
                "time_s": tc,
                "rates_rps": v0[sort].tolist(),
                "uncertainty_rps": e[sort].tolist(),
                "order_support": [o0[j] for j in sort],
                "provenance": "archive_guided_local_acoustic_measurement",
            }
            for tc, (v0, e, o0) in zip(cent, sel, strict=True)
        ],
        "reference_sha256": guide["reference_sha256"],
        "contextual_track": f"results/multiscale_avq_{GUIDES[key]}/{key}-assisted.json",
    }


def cmd_avq(args):
    """Select AVQ four-shaft excerpts and test harmonic/order and spatial evidence.

    October tracks guide discovery; independently read even/odd microphone sets and
    nonoverlapping order sets on original PCM. The signature check estimates each
    order's complex microphone vector on separate time blocks, not pooled powers.
    No acoustic comparison here is an independent physical tachometer.
    """
    from scipy.signal import resample_poly

    from data_processing import recording_annotations as ra
    from data_processing.streams import open_repository

    args.out.mkdir(parents=True, exist_ok=True)
    r = ra.open_release(version=RELEASE, repo=open_repository())
    idx = r.index("AVQ")
    records = []
    bank = []
    for k, source in GUIDES.items():
        g = json.loads(
            (args.guides / f"multiscale_avq_{source}" / f"{k}-assisted.json").read_text()
        )
        assert idx.version == g["parent_version"]
        fr = next(r.frames(idx, [k]))[1]
        audio = fr["audio"]
        fs = audio.tindex.sr
        a = np.asarray(audio.data)
        assert fs == 44100 and a.shape[0] == 8
        # All tested harmonics are <5.3 kHz; identical anti-alias decimation of every channel.
        x = resample_poly(a, 1, 3, axis=-1).astype(np.float32)
        rec = select(k, x, fs / 3, g)
        records.append(rec)
        print(k, rec.get("evidence_class"), rec.get("rates_rps"), flush=True)
        if rec["rates_rps"]:
            bank.append(rec["rates_rps"])
    # Blind-to-control proposals: ask if the *same* four neighborhoods can be
    # confirmed on motors-muted speech + ambient from the same AVQ platform.
    controls = []
    for k in ("S1_seq4", "S2_seq3", "S2_seq4"):
        f = next(r.frames(idx, [k]))[1]
        x = resample_poly(f["audio"].data, 1, 3, axis=-1).astype(np.float32)
        fs = f["audio"].tindex.sr / 3
        for tc in np.linspace(2, x.shape[1] / fs - 2, 6):
            ys = [witnesses(x, fs, tc, np.asarray(b)) for b in bank]
            controls.append(
                dict(
                    key=k,
                    time_s=tc,
                    four_set_matches=sum(y is not None for y in ys),
                    trials=len(bank),
                )
            )
    if any(c["four_set_matches"] for c in controls):
        for row in records:
            if not row["rates_rps"]:
                continue
            row["evidence_class"] = "provisional"
            row["evidence"] += " Muted control also accepted a four-rate set."
    write_json(args.out / "records.json", records)
    write_json(args.out / "controls.json", controls)
    print(
        "controls",
        sum(q["four_set_matches"] for q in controls),
        "/",
        sum(q["trials"] for q in controls),
        flush=True,
    )


# Bench arrays (KU Leuven, AGH, DREGON) -------------------------------------
@dataclass(frozen=True)
class Spectrum:
    df: float
    db: np.ndarray
    z: np.ndarray


def spectrum(pcm, fs, start, end, fmax=14500):
    from scipy.fft import next_fast_len, rfft
    from scipy.ndimage import gaussian_filter1d

    samples = pcm[:, round(start * fs) : round(end * fs)]
    n = samples.shape[-1]
    nfft = next_fast_len(2 * n, real=True)
    df = fs / nfft
    window = np.hanning(n).astype(np.float32)
    z = cast(np.ndarray, rfft(samples * window, nfft, axis=-1))[..., : round(fmax / df) + 1]
    power = np.abs(z) ** 2
    # Geometric floor, with enough smoothing to avoid discounting line clusters.
    db = 10 * np.log10(np.maximum(power, 1e-18))
    floor = (
        gaussian_filter1d(db, max(2, 18 / df), radius=max(2, round(54 / df)), axis=-1)
        if df >= 0.3
        else None
    )
    if floor is None:
        step = max(1, round(4 / df))
        pad = (-db.shape[-1]) % step
        nodes = np.pad(db, ((0, 0), (0, pad)), mode="edge").reshape(len(db), -1, step).mean(-1)
        nodes = gaussian_filter1d(nodes, 4.5, axis=-1)
        floor = np.array(
            [
                np.interp(
                    np.arange(db.shape[-1]), np.arange(nodes.shape[-1]) * step + (step - 1) / 2, v
                )
                for v in nodes
            ],
            dtype=np.float32,
        )
    return Spectrum(df, db - floor, z / np.power(np.float32(10), floor / 20))


def target_kind(row):
    key = row["key"]
    if row["dataset"] == "KULeuven-UAV-egonoise-frames" and "/RPM" in key:
        return "ku"
    if row["dataset"] == "DREGON-frames":
        if key == "motor_allMotors_70":
            return "dregon"
        if re.fullmatch(r"motor_Motor[1-4]_(70|80)", key):
            return "dregon_single"
    if row["dataset"] == "SPCUP19-frames":
        if re.fullmatch(r"AGH__ego-noise__mic_array__[0-4]|AGH__static_corrupted__1", key):
            return "agh"
        if re.fullmatch(r"AGH__ego-noise__single_rotors__[0-7]", key):
            return "agh_single"
    return None


def bench_load_pcm(row, parent, roots):
    from multiscale_corpus import native_pcm

    from data_processing.recording_annotations.scan import RemoteRanges, ShardOpener, scan_sample
    from data_processing.streams import open_repository

    opener = ShardOpener(roots, remote=RemoteRanges.from_repository(open_repository()))
    shard = opener.open(row["shard_sha256"], row["shard_bytes"])
    try:
        view = scan_sample(
            shard,
            row["shard"],
            row["key"],
            row["fields"],
            dataset=row["dataset"],
            version=row["parent_version"],
            layout=row["layout"],
            fields_map=parent["fields_map"],
        )
        ref = view.audio_refs()[row["role"]]
        channels = row["channels"] or list(range(ref.n_channels))
        if target_kind(row) == "ku" and channels != list(range(16)):
            raise ValueError(f"Unexpected KU Leuven channel map: {channels}")
        pcm = native_pcm(shard, ref, channels)
        if pcm.shape != (len(channels), ref.n_time):
            raise ValueError(f"Incomplete native PCM: {pcm.shape} vs {ref.n_time}")
        assert ref.rate_hz is not None and ref.t_start_s is not None
        return pcm, float(ref.rate_hz), float(ref.t_start_s), channels
    finally:
        shard.close()


def cache_pcm(row, parent, roots, cache):
    path = cache / (row["key"].replace("/", "-") + ".npz")
    if path.exists():
        with np.load(path) as data:
            if data["parent_version"].item() != row["parent_version"]:
                raise ValueError(f"Foreign PCM cache at {path}")
            return data["pcm"], float(data["fs"]), float(data["t0"]), data["channels"].tolist()
    pcm, fs, t0, channels = bench_load_pcm(row, parent, roots)
    with path.with_suffix(".tmp").open("wb") as fh:
        np.savez(fh, pcm=pcm, fs=fs, t0=t0, channels=channels, parent_version=row["parent_version"])
    path.with_suffix(".tmp").replace(path)
    return pcm, fs, t0, channels


def top_lines(spec, ch, lo, hi, n=18):
    from scipy.signal import find_peaks

    y = spec.db[ch]
    peaks, _ = find_peaks(y, distance=max(1, round(1.2 / spec.df)))
    peaks = peaks[(peaks * spec.df >= lo) & (peaks * spec.df <= hi)]
    peaks = peaks[np.argsort(y[peaks])[-n:][::-1]]
    return [[round(float(p * spec.df), 3), round(float(y[p]), 1)] for p in peaks]


def inventory(item):
    row, parent, roots, cache = item
    pcm, fs, t0, channels = cache_pcm(row, parent, roots, cache)
    duration = pcm.shape[-1] / fs
    kind = target_kind(row)
    windows = [(max(0, duration / 2 - 4), min(duration, duration / 2 + 4))]
    if kind == "ku":
        windows = [(t - 0.5, t + 0.5) for t in (3.0, 9.0, 15.0, 21.0, 27.0)]
    if kind in ("agh", "dregon"):
        windows += [(t - 1.0, t + 1.0) for t in (3.0, 9.0) if duration > t + 1.0]
    lines = []
    for left, right in windows:
        spec = spectrum(pcm, fs, left, right)
        lines.append(
            [
                left,
                right,
                [
                    [
                        top_lines(spec, c, lo, hi)
                        for lo, hi in ((45, 750), (750, 2400), (2400, 7500), (7500, 14000))
                    ]
                    for c in range(len(channels))
                ],
            ]
        )
    print(
        f"{row['key']}: {kind} {len(channels)} x {duration:.3f} s / {fs:g}, role start {t0}",
        flush=True,
    )
    return dict(
        key=row["key"], kind=kind, t0=t0, duration=duration, fs=fs, channels=channels, lines=lines
    )


def phase_similarity(a, b):
    num = abs(np.vdot(a, b)) ** 2
    denom = a.real @ a.real + a.imag @ a.imag
    denom *= b.real @ b.real + b.imag @ b.imag
    return float(num / denom) if denom > 0 else 0.0


def peak_at(spec, ch, prediction, radius_hz):
    i = round(prediction / spec.df)
    dr = max(1, round(radius_hz / spec.df))
    lo = max(1, i - dr)
    hi = min(spec.db.shape[-1] - 1, i + dr + 1)
    if hi <= lo:
        return np.nan, -np.inf, None
    db = spec.db[np.asarray(ch), lo - 1 : hi + 1].mean(axis=0)
    local = np.flatnonzero((db[1:-1] >= db[:-2]) & (db[1:-1] > db[2:])) + 1
    if not len(local):
        return np.nan, -np.inf, None
    k = local[np.argmax(db[local])]
    curv = db[k - 1] - 2 * db[k] + db[k + 1]
    shift = 0.5 * (db[k - 1] - db[k + 1]) / curv if curv < 0 else 0.0
    i = lo + k - 1
    return (i + shift) * spec.df, float(db[k]), spec.z[:, i]


def line_set(spec, rate, ch, orders, tolerance, rivals=(), *, minimum=8.0, ignore=()):
    """Read only local maxima, rejecting teeth shared with competing families."""
    hits = {}
    for k in sorted(orders):
        f = rate * k
        if f >= spec.df * (spec.db.shape[-1] - 1):
            break
        rad = max(1.10 * spec.df, tolerance * k)
        if any(
            abs(f - other * max(1, round(f / other))) < 1.7 * rad
            for other in rivals
            if abs(rate - other) > 1e-4
        ):
            continue
        if any(abs(f - frequency) < gap + rad for frequency, gap in ignore):
            continue
        found, snr, steer = peak_at(spec, ch, f, rad)
        if snr >= minimum and abs(found - f) < rad + spec.df * 0.55:
            hits[int(k)] = (found / k, snr, steer)
    return hits


def robust_rate(hits, default):
    if not hits:
        return default
    values = sorted((r, min(15.0, db - 6) * np.sqrt(k)) for k, (r, db, _) in hits.items())
    speeds, weights = np.array(values).T
    return float(speeds[np.searchsorted(np.cumsum(weights), weights.sum() / 2)])


def describe(hits):
    return [[k, round(r, 5), round(db, 2)] for k, (r, db, _) in hits.items()]


def db_shape(vector):
    db = 20 * np.log10(np.maximum(abs(vector), 1e-12))
    return db - np.mean(db)


def template_score(template, hits, channels):
    """Relative dB shape RMS. Other-source predictions use the same held-out lines."""
    if template is None or not hits:
        return None
    return float(
        np.median(
            [np.sqrt(np.mean((db_shape(z[channels]) - template) ** 2)) for _, _, z in hits.values()]
        )
    )


def alias_exclusive(spec, rate, ch, orders, blades, minimum=10.0, *, ignore=()):
    """Tests half/third and double/triple on new teeth, never on shared peaks."""
    out = {}
    orders = np.array(list(orders))
    for factor in (0.5, 1 / 3, 2.0, 3.0, 1.5, 2 / 3):

        def unshared(frequencies, period):
            return (
                abs(frequencies - period * np.maximum(1, np.rint(frequencies / period)))
                > 1.9 * spec.df
            )

        base = orders[unshared(rate * orders, rate * factor)]
        alt = orders[unshared(rate * factor * orders, rate)]
        # Compare the same physical band.
        fmax = max(orders) * rate * min(factor, 1.0)
        base = base[base * rate <= fmax]
        alt = alt[alt * rate * factor <= fmax]
        base_hits = line_set(spec, rate, ch, base, 0.035, minimum=minimum, ignore=ignore)
        alt_hits = line_set(spec, rate * factor, ch, alt, 0.035, minimum=minimum, ignore=ignore)
        out[str(round(factor, 4))] = dict(base=describe(base_hits), alternative=describe(alt_hits))
    return out


def comb_scan(spec, limits, ch, orders, width=0.03, lead=None):
    from scipy.signal import find_peaks

    rates = np.arange(limits[0], limits[1] + width * 0.5, width)
    orders = np.asarray(orders)
    f = rates[:, None] * orders
    idx = np.minimum(np.rint(f / spec.df).astype(int), spec.db.shape[-1] - 1)
    db = spec.db[np.asarray(ch)].mean(axis=0)
    y = db[idx]
    # A shoulder near a louder rotor can have large SNR but low local contrast.
    flank = np.maximum(3, np.rint(np.maximum(1.6, 0.28 * orders) / spec.df).astype(int))
    contrast = y - 0.5 * (db[np.maximum(0, idx - flank)] + db[np.minimum(len(db) - 1, idx + flank)])
    tooth = np.minimum(np.maximum(y - 3, 0.0), np.maximum(0.0, contrast))
    if lead is not None:
        tooth *= np.asarray(lead)
    score = np.clip(tooth, 0.0, 15.0).sum(axis=1) / np.sqrt(orders.size)
    peaks, _ = find_peaks(score, distance=max(1, round(0.19 / width)))
    return [(float(rates[i]), float(score[i])) for i in peaks[np.argsort(score[peaks])[-20:][::-1]]]


def comb_orders(blades, maximum, fold):
    k = np.arange(1, maximum + 1)
    # Non-BPF orders participate in both folds; split BPF orders by quotient parity.
    slot = np.where(k % blades == 0, k // blades, k + k // blades)
    return k[slot % 2 == fold]


def diagnostic_scans(spec, kind, key):
    if kind == "ku":
        center = int(key[-4:]) / 60
        limits = (0.70 * center, 1.25 * center)

        def lead(o):
            return np.where(o % 2 == 0, 1.4, 1.0)

        masks = [[m] for m in range(12, 16)] + [list(range(i, 12, 3)) for i in range(3)]
        blades, maximum, width = 2, 25, 0.04
    elif kind.startswith("agh"):
        limits = (38, 245)

        def lead(o):
            return np.where(o % 3 == 0, 1.55, 1.0)

        masks = [list(range(m, spec.db.shape[0], 2)) for m in range(min(2, spec.db.shape[0]))]
        blades, maximum, width = 3, 66, 0.03
    else:
        limits = (58, 84)

        def lead(o):
            return np.where(o % 2 == 0, 1.4, 1.0)

        masks = [list(range(m, spec.db.shape[0], 2)) for m in range(2)]
        blades, maximum, width = 2, 56, 0.012
    out = []
    for mask in masks:
        scores = []
        for fold in range(2):
            orders = comb_orders(blades, maximum, fold)
            scores.append(comb_scan(spec, limits, mask, orders, width, lead(orders)))
        out.append(dict(mics=mask, folds=scores))
    return out


def survey(item):
    row, parent, roots, cache = item
    pcm, fs, t0, channels = cache_pcm(row, parent, roots, cache)
    duration = pcm.shape[-1] / fs
    kind = target_kind(row)
    assert kind is not None  # survey items are pre-filtered on target_kind
    if kind == "ku":
        windows = [
            (t - w / 2, t + w / 2)
            for t in np.arange(1.5, duration - 0.8, 1.0)
            for w in (0.64, 1.15)
        ]
    else:
        w = min(5.0, (duration - 2) / 3)
        windows = [(t - w / 2, t + w / 2) for t in np.linspace(1 + w / 2, duration - 1 - w / 2, 5)]
        if kind in ("agh", "dregon"):
            windows += [(max(1.0, duration / 2 - 6), min(duration - 1, duration / 2 + 6))]
    outputs = []
    for left, right in windows:
        spec = spectrum(pcm, fs, left, right, fmax=13000 if kind.startswith("agh") else 6000)
        item = dict(
            center_s=(left + right) / 2,
            width_s=right - left,
            scans=diagnostic_scans(spec, kind, row["key"]),
        )
        outputs.append(item)
    print(f"{row['key']}: {len(outputs)} multiscale windows", flush=True)
    return dict(
        key=row["key"],
        kind=kind,
        t0=t0,
        duration=duration,
        fs=fs,
        channels=channels,
        windows=outputs,
    )


KU_TRAIN = (2, 4, 8, 12)
KU_TEST = (1, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
KU_LOCALIZATIONS = {
    # Early/late neighbourhoods from reference-mic waveform diagnostics. Each
    # local value must still be read at its own FFT peaks; no copied endpoint.
    4000: ((60.8, 52.4), (57.0, 65.5), (60.0, 45.0), (66.9, 74.5)),
    5000: ((73.4, 66.0), (79.0, 86.4), (53.0, 44.0), (81.3, 86.9)),
    6000: ((76.5, 65.3), (98.9, 106.7), (70.5, 60.3), (90.7, 99.4)),
}
DREGON_RATES = (67.66, 68.44, 68.75, 69.57)
AGH_RATES = {
    "0": (64.16, 64.22, 64.40, 64.52, 64.70, 64.97, 75.80, 128.87, 192.65, 194.91, 227.39),
    "1": (
        52.25,
        52.37,
        52.50,
        52.60,
        52.99,
        53.87,
        61.11,
        61.37,
        61.82,
        105.20,
        157.79,
        158.96,
        183.35,
        184.10,
        185.45,
    ),
    "2": (
        40.30,
        40.53,
        40.73,
        40.97,
        47.28,
        47.50,
        47.81,
        80.56,
        81.05,
        81.44,
        81.96,
        82.49,
        83.63,
        94.57,
        95.62,
        120.92,
        121.58,
        122.95,
        140.97,
        141.86,
        142.53,
        143.42,
        162.11,
        162.92,
        189.14,
        191.21,
        195.15,
    ),
    "3": (
        57.10,
        65.955,
        66.32,
        66.53,
        66.63,
        84.80,
        85.67,
        98.925,
        99.47,
        99.80,
        99.95,
        170.58,
        171.34,
        197.85,
        199.0,
        199.60,
        199.90,
    ),
    "4": (44.90, 61.73, 62.12, 69.83, 71.47, 72.01, 72.48, 104.74, 107.21, 108.01, 108.73),
    "corrupted": (44.48, 47.66, 59.27, 64.20, 66.66, 68.45, 95.32, 107.67, 111.20, 138.44, 222.40),
}
AGH_REFINED = {
    # Evaluate incompatible lattices separately: don't fill slots with aliases.
    "0": {"near64": (64.22, 64.40, 64.97)},
    "1": {"near52": (52.37, 52.50, 52.60, 52.98)},
    "2": {"lower": (40.31, 40.53, 40.73, 40.98), "double": (80.62, 81.06, 81.46, 81.96)},
    "3": {"lower": (65.95, 66.33, 66.53, 66.63), "triple": (197.85, 199.0, 199.60, 199.90)},
    "4": {"bpf3": (69.84, 71.47, 72.01, 72.48), "bpf2": (104.76, 107.21, 108.01, 108.73)},
    "corrupted": {"principal": (64.20, 95.32, 111.20, 138.44)},
}
AGH_SPURS = ((50, 0.75), (100, 0.75), (150, 0.75), (5856, 11), (11714, 16), (13136, 3))
AGH_POS = np.array(
    [
        [0.1033, -0.0522, -0.0505],
        [0.1043, 0.0502, 0.0505],
        [0.0522, 0.1033, -0.0505],
        [-0.0502, 0.1043, 0.0505],
        [-0.1033, 0.0522, -0.0505],
        [-0.1043, -0.0502, 0.0505],
        [-0.0522, -0.1033, -0.0505],
        [0.0502, -0.1043, 0.0505],
    ]
)


def ku_seed(spec, ch, limits, orders):
    rates = np.arange(*cast("tuple[float, float]", limits), 0.025)
    orders = np.asarray(orders)
    idx = np.rint(rates[:, None] * orders / spec.df).astype(int)
    v = spec.db[ch]
    flank = np.maximum(3, np.round(np.maximum(1.8, 0.35 * orders) / spec.df)).astype(int)
    y = v[idx]
    contrast = y - 0.5 * (v[idx - flank] + v[idx + flank])
    power = np.minimum(np.maximum(y - 5, 0), 1.7 * np.maximum(contrast, 0))
    weights = (
        np.array([2.6, 1.55, 0.75, 0.40]) if tuple(orders) == KU_TRAIN else 1 / np.sqrt(orders)
    )
    return float(rates[np.argmax(power @ weights)])


def ku_example(pcm, fs, center, rpm, complement=False):
    orders_train = (6, 8, 10, 12, 14) if complement else KU_TRAIN
    orders_test = tuple(k for k in range(1, 23) if k not in orders_train) if complement else KU_TEST
    left = spectrum(pcm, fs, center - 0.98, center - 0.32, 3000)
    right = spectrum(pcm, fs, center + 0.32, center + 0.98, 3000)
    test = spectrum(pcm, fs, center - 0.32, center + 0.32, 3000)
    refs = list(range(12, 16))
    onboard = [list(range(i, 12, 2)) for i in range(2)]
    preds, templates, fits = [], [], []
    duration = pcm.shape[-1] / fs
    for ch, (start, end) in zip(refs, KU_LOCALIZATIONS[rpm]):
        rates, shapes = [], []
        for t, spec in ((center - 0.65, left), (center + 0.65, right)):
            guide = start + (end - start) * t / duration
            # Broad enough not to duplicate the demo's rough rate trajectories.
            seed = ku_seed(spec, ch, (guide - 2.6, guide + 2.6), orders_train)
            hits = line_set(spec, seed, [ch], orders_train, 0.14, minimum=11)
            rates.append(robust_rate(hits, seed))
            shapes.extend(db_shape(z[refs]) for _, _, z in hits.values())
        preds.append(float(np.mean(rates)))
        templates.append(np.median(shapes, axis=0) if shapes else None)
        fits.append(rates)
    report = []
    for i, (ch, rate, onefit) in enumerate(zip(refs, preds, fits)):
        gap = min(abs(rate - p) for j, p in enumerate(preds) if j != i)
        tol = min(0.28, 0.31 * gap)
        # Off-body levels can be very different across mics, so examine
        # individual spectra before dividing into the two independent mic views.
        view_hits = []
        for mics in onboard:
            per_mic = [
                line_set(test, rate, [c], orders_test, max(0.045, tol), preds, minimum=12)
                for c in mics
            ]
            by_order = {}
            for order in orders_test:
                observed = [p[order] for p in per_mic if order in p]
                if len(observed) >= 2:
                    by_order[order] = max(observed, key=lambda x: x[1])
            view_hits.append(by_order)
        stationarity = abs(onefit[0] - onefit[1]) / 1.30
        test_rps = [robust_rate(h, rate) if h else None for h in view_hits]
        ref_hits = line_set(test, rate, [ch], orders_test, max(0.045, tol), preds, minimum=12)
        ref_rate = robust_rate(ref_hits, rate) if ref_hits else None
        test_ranks = [abs(x - rate) for x in [*test_rps, ref_rate] if x is not None]
        errors = max(test_ranks, default=1e9)
        shape = [template_score(template, ref_hits, refs) for template in templates]
        own, alternatives = shape[i], [x for j, x in enumerate(shape) if j != i and x is not None]
        spatial = own is not None and alternatives and own + 0.35 < min(alternatives)
        scale_hits = {k: hit for k, hit in ref_hits.items() if k % 2 and hit[1] >= 15.0}
        alias = alias_exclusive(test, ref_rate or rate, [ch], range(1, 16), 2, minimum=14)
        passed = (
            gap > 0.47
            and stationarity < 0.93
            and errors <= tol
            and min(map(len, view_hits)) >= 1
            and len(ref_hits) >= 3
            and bool(spatial)
            and bool(scale_hits)
            and max(x[1] for x in ref_hits.values()) >= 21
        )
        report.append(
            dict(
                predicted=rate,
                fit_sides=onefit,
                test_rps=test_rps,
                ref_rps=ref_rate,
                gap=gap,
                max_error=errors if test_ranks else None,
                tolerance=tol,
                under_mic=ch + 1,
                test_lines=list(map(describe, view_hits)),
                ref_lines=describe(ref_hits),
                scale_lines=describe(scale_hits),
                template_rmse_db=shape,
                alternative_orders=alias,
                passed=passed,
            )
        )
    return dict(center_s=center, span_s=[center - 0.32, center + 0.32], families=report)


def same_order_transfer(ref_pcm, fs, nav, expected):
    duration = ref_pcm.shape[-1] / fs
    windows = [(duration / 2 - 3.6, duration / 2 - 0.2), (duration / 2 + 0.2, duration / 2 + 3.6)]
    signatures, speeds = [], []
    for left, right in windows:
        spec = spectrum(ref_pcm, fs, left, right, 6800)
        candidates = comb_scan(spec, (expected - 0.75, expected + 0.75), nav, range(1, 23), 0.005)
        seed = candidates[0][0] if candidates else expected
        hits = line_set(spec, seed, nav, range(1, 71), 0.065, minimum=10)
        speeds.append(robust_rate(hits, seed))
        signatures.append(hits)
    return speeds, signatures


def spatial_reference_scores(hits, refs, channels, fold):
    v = [
        [
            phase_similarity(z[channels], ref[fold][k][2][channels])
            for k, (_, _, z) in hits.items()
            if k in ref[fold]
        ]
        for ref in refs
    ]
    return [dict(count=len(x), median_coherence=float(np.median(x)) if x else None) for x in v]


def empirical_steering(test, early_sets, channels):
    # Same-order transfer is a time-only validation. Comparing source templates
    # at different rates is restricted to close frequencies to avoid propagation
    # phase shifts accounting for the apparent source difference.
    output = []
    for early in early_sets:
        scores = []
        for k, (rate, db, z) in test.items():
            if k not in early or db < 11:
                continue
            other_rate, other_db, other_z = early[k]
            if abs(k * (rate - other_rate)) <= 45.0 and other_db >= 11:
                scores.append(phase_similarity(z[channels], other_z[channels]))
        output.append([len(scores), float(np.median(scores)) if scores else None])
    return output


def false_split_control(pcm, fs, primary, blades):
    """Apply the exclusive two-fold line screen to actual one-motor PCM."""
    duration = pcm.shape[-1] / fs
    a = spectrum(pcm, fs, 0.27 * duration, 0.47 * duration, 5500)
    b = spectrum(pcm, fs, 0.55 * duration, 0.75 * duration, 5500)
    channels = pcm.shape[0]
    mics_a = list(range(0, channels, 2))
    mics_b = list(range(1, channels, 2)) or mics_a
    ord_a, ord_b = (comb_orders(blades, 42, fold) for fold in range(2))
    refs = []
    for spec, mics in ((a, mics_a), (b, mics_b)):
        rate, _ = family_grid(spec, primary, mics, range(1, 23), 0.65, 0.08, [], 9)
        refs.append(rate)
    modes = comb_scan(a, (0.9 * refs[0], 1.1 * refs[0]), mics_a, ord_a, 0.019)
    modes += [(refs[0] * r, 0.0) for r in (0.5, 1 / 3, 2 / 3, 1.5, 2.0, 3.0)]
    screened = []
    for seed, _ in modes:
        if abs(seed - refs[0]) < 0.23:
            continue
        train_rate, train = family_grid(a, seed, mics_a, ord_a, 0.075, 0.05, [refs[0]], 12)
        test = line_set(b, train_rate, mics_b, ord_b, 0.05, [refs[1]], minimum=12)
        train_strong = sum(db >= 15 for _, db, _ in train.values())
        test_strong = sum(db >= 15 for _, db, _ in test.values())
        err = abs(robust_rate(test, train_rate) - train_rate) if test else None
        screened.append(
            dict(
                seed=seed,
                train_rps=train_rate,
                heldout_error_rps=err,
                train_strong=train_strong,
                test_strong=test_strong,
                false_split=(
                    train_strong >= 3 and test_strong >= 3 and err is not None and err <= 0.075
                ),
            )
        )
    return dict(single_fit_rps=refs, screened=screened)


def point_grid():
    az, el, radius = np.meshgrid(
        np.arange(0, 360, 4), np.arange(34, 87, 4), (0.18, 0.28, 0.42, 0.65, 0.95), indexing="ij"
    )
    a, e = np.deg2rad(az), np.deg2rad(el)
    positions = np.stack(
        [radius * np.cos(e) * np.cos(a), radius * np.cos(e) * np.sin(a), radius * np.sin(e)],
        axis=-1,
    ).reshape(-1, 3)
    delays = np.linalg.norm(positions[:, None, :] - AGH_POS, axis=-1) / 343.2
    return positions, delays


def directional_score(hits, channels, delay):
    rows = []
    for order, (rate, db, vector) in hits.items():
        f = order * rate
        if not 125 <= f <= 2700 or db < 11:
            continue
        z = vector[channels]
        # Compress amplitude mismatch: measured phase carries most spatial information.
        z = z / np.maximum(np.abs(z), 0.01) ** 0.65
        z /= np.sum(abs(z))
        rows.append(abs(np.exp(2j * np.pi * f * delay[:, channels]) @ z) ** 2)
    return np.asarray(rows)


def directional_transfer(hits_train, hits_test, m_train, m_test, grid):
    pos, delay = grid
    a = directional_score(hits_train, m_train, delay)
    if len(a) < 3:
        return None
    src = int(np.argmax(np.mean(a, axis=0)))
    b = directional_score(hits_test, m_test, delay)
    if len(b) < 3:
        return None
    return dict(
        position_m=pos[src].tolist(),
        train_orders=len(a),
        test_orders=len(b),
        train_coherence=float(np.mean(a[:, src])),
        test_coherence=float(np.mean(b[:, src])),
        test_random_location_median=float(np.median(np.mean(b, axis=0))),
    )


def family_grid(spec, seed, mics, orders, width, tolerance, rivals, minimum, ignore=()):
    candidates = comb_scan(
        spec, (seed - width, seed + width), mics, orders, min(0.015, 0.10 * width)
    )
    if candidates:
        seed = candidates[0][0]
    hits = line_set(spec, seed, mics, orders, tolerance, rivals, minimum=minimum, ignore=ignore)
    return robust_rate(hits, seed), hits


def resolved_pair(spec, mics, orders, low, high, ignore):
    seen = []
    for k in orders:
        gap = k * (high - low)
        if gap < 3.3 * spec.df or k * high > 3600:
            continue
        if any(abs(s * k - f) < clear + gap * 0.3 for s in (low, high) for f, clear in ignore):
            continue
        f1, db1, z1 = peak_at(spec, mics, low * k, min(0.29 * gap, 0.09 * k))
        f2, db2, z2 = peak_at(spec, mics, high * k, min(0.29 * gap, 0.09 * k))
        if min(db1, db2) < 10 or f2 - f1 < 2.3 * spec.df:
            continue
        lo, hi = round(f1 / spec.df), round(f2 / spec.df)
        valley = np.min(spec.db[np.asarray(mics), lo : hi + 1].mean(axis=0))
        if min(db1, db2) - valley < 2.5:
            continue
        assert z1 is not None and z2 is not None  # peak_at returns None only with db=-inf
        seen.append(
            [
                int(k),
                float(f1),
                float(f2),
                db1,
                db2,
                float(min(db1, db2) - valley),
                phase_similarity(z1[mics], z2[mics]),
            ]
        )
    return seen


def competing_pair(spec_a, spec_b, a_mics, b_mics, low, high, blades, ignore):
    train, test = (
        resolved_pair(spec, mics, comb_orders(blades, 52, fold), low, high, ignore)
        for spec, mics, fold in ((spec_a, a_mics, 0), (spec_b, b_mics, 1))
    )
    report: dict[str, Any] = dict(rates=[low, high], train_pairs=train, test_pairs=test)
    if len(train) >= 3 and len(test) >= 3:
        x_a, f1, f2 = np.array(train)[:, :3].T
        train_gaps = f2 - f1
        x_b, f1, f2 = np.array(test)[:, :3].T
        test_gaps = f2 - f1
        slope = float(np.median(train_gaps / x_a))
        offset = float(np.median(train_gaps))
        report.update(
            slope_rps=slope,
            offset_hz=offset,
            slope_test_mae_hz=float(np.mean(abs(test_gaps - x_b * slope))),
            offset_test_mae_hz=float(np.mean(abs(test_gaps - offset))),
        )
    return report


def stationary_example(pcm, fs, bounds, proposals, kind, ref, refine=False):
    a, b = bounds
    mid = (a + b) / 2
    blades, maximum = (2, 62) if kind == "dregon" else (3, 42)
    ignore = AGH_SPURS if kind == "agh" else ()
    a_mics, b_mics = [0, 1, 4, 5], [2, 3, 6, 7]
    a_ord, b_ord = (comb_orders(blades, maximum, f) for f in range(2))
    spec_a = spectrum(pcm, fs, a, mid, 9200)
    spec_b = spectrum(pcm, fs, mid, b, 9200)
    grid = point_grid() if kind == "agh" else None
    report = []
    empirical_order_a, empirical_order_b, test_sets, train_sets = [], [], [], []
    for rate in proposals:
        tol = 0.061 if kind == "dregon" else 0.036 if refine else 0.049
        # For AGH, aliases are assessed separately on exclusive k, not masked
        # in the basic line count; true frequency neighbors are masked here.
        rivals = [r for r in proposals if 1e-4 < abs(r - rate) < max(2.0, 0.04 * rate)]
        gap = min((abs(rate - r) for r in rivals), default=1.0)
        width = min(0.11, 0.40 * gap) if refine else 0.11
        low, train = family_grid(spec_a, rate, a_mics, a_ord, width, tol, rivals, 9, ignore)
        valid = line_set(spec_b, low, b_mics, b_ord, tol, rivals, minimum=9, ignore=ignore)
        other = line_set(spec_a, low, a_mics, b_ord, tol, rivals, minimum=9, ignore=ignore)
        high = robust_rate(valid, low)
        reverse, train_rev = family_grid(spec_b, rate, b_mics, a_ord, width, tol, rivals, 9, ignore)
        back = line_set(spec_a, reverse, a_mics, b_ord, tol, rivals, minimum=9, ignore=ignore)
        result = dict(
            seed=rate,
            train_rps=low,
            test_rps=high if valid else None,
            strong_counts=[
                sum(db >= 15 for _, db, _ in hits.values())
                for hits in (train, valid, train_rev, back)
            ],
            reverse_rps=reverse,
            reverse_test_rps=robust_rate(back, reverse) if back else None,
            train_lines=describe(train),
            test_lines=describe(valid),
            reverse_train_lines=describe(train_rev),
            reverse_test_lines=describe(back),
            same_order_first_half=describe(other),
            alternative_orders=alias_exclusive(
                spec_b, low, b_mics, range(1, min(maximum, 27)), blades, ignore=ignore
            ),
        )
        if grid is not None:
            result["spatial"] = directional_transfer(train, valid, a_mics, b_mics, grid)
        if ref is not None:
            result["single_ref_test"] = spatial_reference_scores(valid, ref, b_mics, 0)
            result["single_ref_reverse"] = spatial_reference_scores(back, ref, a_mics, 1)
        report.append(result)
        empirical_order_a.append(other)
        empirical_order_b.append(
            line_set(spec_b, reverse, b_mics, b_ord, tol, rivals, minimum=9, ignore=ignore)
        )
        test_sets.append(valid)
        train_sets.append(back)
    for i, result in enumerate(report):
        result["array_time_transfer"] = empirical_steering(test_sets[i], empirical_order_a, b_mics)
        result["array_reverse_transfer"] = empirical_steering(
            train_sets[i], empirical_order_b, a_mics
        )
    pairs = [
        (r1, r2)
        for i, r1 in enumerate(proposals)
        for r2 in proposals[i + 1 :]
        if 0.075 <= r2 - r1 < 0.9
    ]
    pair_tests = [
        competing_pair(spec_a, spec_b, a_mics, b_mics, lo, hi, blades, ignore) for lo, hi in pairs
    ]
    return dict(bounds_s=bounds, families=report, pair_competition=pair_tests)


def run_evidence(item):
    row, parent, roots, cache = item
    pcm, fs, t0, channels = cache_pcm(row, parent, roots, cache)
    duration = pcm.shape[-1] / fs
    kind, key = target_kind(row), row["key"]
    if kind == "ku":
        setting = int(key[-4:])
        centers = sorted({21.0, *np.arange(1.5, duration - 1.0, 0.5)})
        scans = [ku_example(pcm, fs, float(t), setting) for t in centers]
    elif kind == "dregon_single":
        expected = (0.976 * int(key[-2:]) + 0.37) + [0.0, -1.0, 0.11, 0.78][int(key[11]) - 1]
        speeds, sigs = same_order_transfer(pcm, fs, list(range(len(channels))), expected)
        np.savez(
            cache / (key + "-steering.npz"),
            speeds=speeds,
            **{f"{i}_{k}": z for i, trace in enumerate(sigs) for k, (_, _, z) in trace.items()},
        )
        scans = dict(
            speeds=speeds,
            fold_lines=list(map(describe, sigs)),
            false_splits=false_split_control(pcm, fs, float(np.mean(speeds)), 2),
        )
    elif kind == "agh_single":
        rate = (159.6, 132.63, 113.79, 97.41, 77.73, 97.79, 96.62, 96.81)[int(key[-1])]
        speeds, sigs = same_order_transfer(pcm, fs, [0], rate)
        spec = spectrum(pcm, fs, 0.30 * duration, 0.54 * duration, 7500)
        scans = dict(
            speeds=speeds,
            fold_lines=list(map(describe, sigs)),
            aliases=alias_exclusive(spec, speeds[0], [0], range(1, 25), 3),
            false_splits=false_split_control(pcm, fs, float(np.mean(speeds)), 3),
        )
    else:
        ref = None
        if kind == "dregon":
            ref = []
            for motor in (1, 2, 3, 4):
                with np.load(cache / f"motor_Motor{motor}_70-steering.npz") as z:
                    ref.append(
                        [
                            {int(k[2:]): (0.0, 0.0, z[k]) for k in z.files if k.startswith(f"{i}_")}
                            for i in range(2)
                        ]
                    )
            rates = DREGON_RATES
            bounds = [(7.0, 17.0), (17.0, 27.0), (27.0, 36.0)]
        else:
            rates = AGH_RATES[key[-1] if "mic_array" in key else "corrupted"]
            bounds = [(1.2, 0.48 * duration), (0.49 * duration, duration - 1.2)]
        scans = [stationary_example(pcm, fs, interval, rates, kind, ref) for interval in bounds]
    print(f"{key}: completed {kind} source-specific evidence", flush=True)
    return dict(
        key=key,
        kind=kind,
        dataset=row["dataset"],
        parent_version=row["parent_version"],
        group_id=row["group_id"],
        recording=row["recording"],
        role=row["role"],
        t0=t0,
        duration=duration,
        fs=fs,
        channels=channels,
        scans=scans,
    )


def run_agh_refined(item):
    row, parent, roots, cache = item
    pcm, fs, t0, channels = cache_pcm(row, parent, roots, cache)
    key = row["key"]
    duration = pcm.shape[-1] / fs
    name = key[-1] if "mic_array" in key else "corrupted"
    if duration >= 24:
        intervals = [(2.0, 13.0), (13.0, 24.0), (24.0, duration - 1.0)]
    else:
        intervals = [(1.2, duration - 1.2)]
    alternatives = {
        k: [stationary_example(pcm, fs, bounds, rates, "agh", None, True) for bounds in intervals]
        for k, rates in AGH_REFINED[name].items()
    }
    print(
        f"{key}: targeted independent phase/scale audit over {len(intervals)} intervals", flush=True
    )
    return dict(
        key=key,
        kind="agh",
        dataset=row["dataset"],
        parent_version=row["parent_version"],
        group_id=row["group_id"],
        recording=row["recording"],
        role=row["role"],
        t0=t0,
        duration=duration,
        fs=fs,
        channels=channels,
        alternatives=alternatives,
    )


def run_ku_complement(item):
    row, parent, roots, cache = item
    pcm, fs, t0, channels = cache_pcm(row, parent, roots, cache)
    key = row["key"]
    duration = pcm.shape[-1] / fs
    centers = np.arange(1.25, duration - 1.0, 0.5)
    scans = [ku_example(pcm, fs, float(t), int(key[-4:]), True) for t in centers]
    print(f"{key}: complementary PCM/order holdout", flush=True)
    return dict(
        key=key,
        kind="ku",
        dataset=row["dataset"],
        parent_version=row["parent_version"],
        group_id=row["group_id"],
        recording=row["recording"],
        role=row["role"],
        t0=t0,
        duration=duration,
        fs=fs,
        channels=channels,
        scans=scans,
    )


def nearby_vector_score(vector, f, family, mics, band_hz):
    choices = sorted(
        (abs(f - k * r), k) for k, (r, _, _) in family.items() if abs(f - k * r) <= band_hz
    )
    if not choices:
        return None
    # Near-frequency comparison cannot transfer a spatial pattern across a
    # frequency-dependent directivity null, so keep the two local predictions.
    return max(phase_similarity(vector[mics], family[k][2][mics]) for _, k in choices[:2])


def scale_transfer(pcm, fs, span, rates, factor):
    a, b = span
    mid = 0.5 * (a + b)
    early, late = spectrum(pcm, fs, a, mid, 9500), spectrum(pcm, fs, mid, b, 9500)
    train_mics, sample_mics = [0, 1, 4, 5], [2, 3, 6, 7]
    ratios = np.array((1.0, factor))
    shared = [k for k in range(1, 53) if abs(k / factor - round(k / factor)) < 1e-8]
    parent = [
        line_set(early, speed, train_mics, shared, 0.05, rates, minimum=11, ignore=AGH_SPURS)
        for speed in rates
    ]
    out = []
    for i, rate in enumerate(rates):
        family = []
        for scale in ratios:
            s = rate * scale
            rs = [rung * scale for rung in rates]
            competitor = rates[i] * (factor if scale == 1 else 1.0)
            k = [
                o
                for o in range(1, min(102, round(3400 / s) + 1))
                if abs(o * s - competitor * max(1, round(o * s / competitor))) > 1.7 * late.df
            ]
            hits = line_set(late, s, sample_mics, k, 0.043, rs, minimum=12, ignore=AGH_SPURS)
            transferred = []
            for order, (r, db, z) in hits.items():
                f = order * r
                scores = [
                    nearby_vector_score(z, f, t, sample_mics, min(175.0, 2.3 * rate))
                    for t in parent
                ]
                transferred.append(
                    dict(order=order, measured_rps=r, frequency_hz=f, snr_db=db, coherence=scores)
                )
            family.append(dict(scale=float(scale), exclusive=transferred))
        out.append(dict(seed=rate, branches=family))
    return dict(bounds_s=span, proposal_factor=factor, families=out)


def run_agh_scale(item):
    row, parent, roots, cache = item
    pcm, fs, t0, channels = cache_pcm(row, parent, roots, cache)
    key = row["key"]
    duration = pcm.shape[-1] / fs
    target = {
        "1": ("near52", (0.5, 2.0, 3.0)),
        "2": ("lower", (0.5, 2.0, 3.0)),
        "3": ("lower", (0.5, 1 / 3, 2.0, 3.0)),
        "4": ("bpf3", (0.5, 1 / 3, 1.5, 2.0)),
    }
    label, alternatives = target[key[-1]]
    rates = AGH_REFINED[key[-1]][label]
    report = [
        scale_transfer(pcm, fs, span, rates, factor)
        for span in ((2.0, 13.0), (13.0, 24.0), (24.0, duration - 1.0))
        for factor in alternatives
    ]
    return dict(key=key, kind="agh", t0=t0, rates=rates, scales=report)


def drift_test_record(item):
    """Compare held-out line drift to an independently tracked source pilot."""
    row, parent, roots, cache = item
    pcm, fs, t0, channels = cache_pcm(row, parent, roots, cache)
    key = row["key"]
    n = int(key[-1])
    duration = pcm.shape[-1] / fs
    label, anchors, exclusive = {
        3: (
            "lower",
            (9, 18, 21, 27, 36, 39, 42, 45),
            ((16, 47), (7, 13, 22, 26, 31, 46), (14, 31, 41), (25, 41)),
        ),
        4: (
            "bpf3",
            (3, 6, 9, 12, 15, 18, 21, 24, 27, 39),
            ((16, 17, 22, 40), (5, 8, 35), (4, 22, 37, 43), (20, 23, 25)),
        ),
    }[n]
    rates = AGH_REFINED[str(n)][label]
    train_mics, test_mics = [0, 1, 4, 5], [2, 3, 6, 7]
    series = []
    for left in np.arange(1.4, duration - 2.8, 2.4):
        spec = spectrum(pcm, fs, left, left + 2.4, 7500)
        families = []
        for i, rate in enumerate(rates):
            # Independent microphones and orders; rate-neighbour mask, no smoothing.
            rivals = rates[:i] + rates[i + 1 :]
            width = min(0.088, 0.38 * min(abs(rate - r) for r in rivals))
            fit = line_set(
                spec, rate, train_mics, anchors, width, rates, minimum=11, ignore=AGH_SPURS
            )
            test = line_set(
                spec, rate, test_mics, exclusive[i], width, rates, minimum=12, ignore=AGH_SPURS
            )
            families.append(
                dict(
                    pilot=robust_rate(fit, rate) if len(fit) >= 2 else None,
                    pilot_lines=describe(fit),
                    test=describe(test),
                )
            )
        series.append(dict(center_s=float(left + 1.2), families=families))
    predictions = []
    midpoint = len(series) // 2
    for i, selected_orders in enumerate(exclusive):
        for order in selected_orders:
            measurements = [
                [
                    next((r for k, r, _ in w["families"][i]["test"] if k == order), None),
                    *[f["pilot"] for f in w["families"]],
                ]
                for w in series
            ]
            train = [m for m in measurements[:midpoint] if all(x is not None for x in m)]
            test = [m for m in measurements[midpoint:] if all(x is not None for x in m)]
            predictions_one = []
            for j in range(5):
                train_pair = [(m[0], m[j] if j else 0.0) for m in train]
                test_pair = [(m[0], m[j] if j else 0.0) for m in test]
                mae = None
                if len(train_pair) >= 3 and len(test_pair) >= 3:
                    offset = float(np.median([t - s for t, s in train_pair]))
                    mae = float(np.mean([abs(t - s - offset) for t, s in test_pair]))
                predictions_one.append(
                    dict(train_n=len(train_pair), test_n=len(test_pair), mae_shaft_rps=mae)
                )
            predictions.append(dict(family=i, order=order, drift_models=predictions_one))
    return dict(key=key, kind="agh", t0=t0, rates=rates, windows=series, drift_tests=predictions)


def cmd_bench(args):
    """Read the original KU Leuven, AGH and DREGON bench arrays on their native clocks."""
    from multiscale_corpus import open_plan, plan_part

    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = open_plan(args.plan)
    items = [
        (r, plan["parents"][r["dataset"]], args.local_root, args.cache)
        for part in plan["parts"]
        for r in plan_part(args.plan, part)
        if target_kind(r)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.mode == "ku-holdout":
            report = list(pool.map(run_evidence, [i for i in items if target_kind(i[0]) == "ku"]))
        elif args.mode == "ku-complement":
            report = list(
                pool.map(run_ku_complement, [i for i in items if target_kind(i[0]) == "ku"])
            )
        elif args.mode == "agh-refined":
            report = list(
                pool.map(run_agh_refined, [i for i in items if target_kind(i[0]) == "agh"])
            )
        elif args.mode == "agh-scale":
            agh = re.compile(r"AGH__ego-noise__mic_array__[1-4]")
            report = list(pool.map(run_agh_scale, [i for i in items if agh.fullmatch(i[0]["key"])]))
        elif args.mode == "agh-drift":
            agh = re.compile(r"AGH__ego-noise__mic_array__[34]")
            report = list(
                pool.map(drift_test_record, [i for i in items if agh.fullmatch(i[0]["key"])])
            )
        elif args.mode == "replication":
            # items are pre-filtered on a non-None target_kind
            calibration = [i for i in items if cast(str, target_kind(i[0])).endswith("_single")]
            target = [i for i in items if not cast(str, target_kind(i[0])).endswith("_single")]
            report = list(pool.map(run_evidence, calibration))
            report += list(pool.map(run_evidence, target))
        else:
            report = list(pool.map({"inventory": inventory, "survey": survey}[args.mode], items))
    (args.out / (args.mode + ".json")).write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False, default=lambda v: v.item())
        + "\n"
    )


# Bench panel records -------------------------------------------------------
BENCH_RIGS = {
    "ku": ("MikroKopter MK EASY Quadro V3 (KU Leuven)", 3),
    "dregon": ("DREGON MikroKopter quad", 1),
    "agh": ("SPCUP19 AGH quad", 6),
}
DIAG = Path("results/rig_four_panel/bench-diagnostics")
BASELINE = Path("results/multiscale_reviewed_order_c7f73e94")
OUT = Path("results/rig_four_panel/bench")
SOURCE_SHA = {
    "replication": "927fbf435a8f598a42c968bddab949a045c8ca9db99a94efd0e75b5d264abbda",
    "ku-holdout": "4da06173e70c5f9660d54ada9faadca86a7808b6b786023eda2f92b87034b119",
    "ku-complement": "06b4f8546bf8810ac53d9607ffbbcd752f8bd08df1d9075aea0c634416f7c87b",
    "agh-refined": "3f34be12ca4a47b59644186ee2938334034bedb6c4f400cb9a7fd70629660669",
    "agh-scale": "432322bfab75669060290ea9fb548db704e5d5c0c07082941b8923f1d0b4d6b5",
    "agh-drift": "7a07dbab6a366323d1115ac80301368edb8af258405469b071407c98da642eef",
}


def read_rows(root, name):
    return {row["key"]: row for row in json.loads((root / f"{name}.json").read_text())}


def baseline_rows(root, keys):
    review = csv.DictReader((root / "review/all.tsv").open(), delimiter="\t")
    rows = {r["source_key"]: r for r in review if r["source_key"] in keys}
    result = {}
    for shard in {r["shard"] for r in rows.values()}:
        with gzip.open(root / "tracks" / shard, "rt") as data:
            for r in map(json.loads, data):
                if r["key"] in rows and rows[r["key"]]["shard"] == shard:
                    result[r["key"]] = (rows[r["key"]], r["track"])
    return result


def baseline_at(entry, center, rates):
    from scipy.optimize import linear_sum_assignment

    row, track = entry
    i = min(range(len(track["times_s"])), key=lambda j: abs(track["times_s"][j] - center))
    original = [q for q in track["rates_rps"][i] if q is not None]
    matched, errors, limits = 0, [], []
    if rates and original:
        target = np.asarray(rates)
        gaps = np.abs(target[:, None] - target[None, :])
        np.fill_diagonal(gaps, np.inf)
        tol = np.minimum(0.65, 0.30 * np.min(gaps, axis=1))
        distance = np.abs(target[:, None] - original)
        ix, jx = linear_sum_assignment(distance / tol[:, None])
        errors = distance[ix, jx].tolist()
        limits = tol[ix].tolist()
        matched = int(np.count_nonzero(distance[ix, jx] <= tol[ix]))
    return dict(
        candidate_pin="5c90fd52418a",
        relative_center_s=track["times_s"][i],
        rates_rps=track["rates_rps"][i],
        provenance=track["provenance"][i],
        matched_to_this_acoustic_example=matched,
        assignment_abs_errors_rps=errors,
        matching_tolerance_rps=limits,
        four_measured_s=float(row["all_measured_s"]),
        complete_withheld_anchors=int(row["complete_reference_times"]),
    )


def artifact(row, name):
    return dict(
        path=str(DIAG / f"{name}.json"),
        key=row["key"],
        r2=f"r2://ml-data/artifacts/rig_four_panel/bench-diagnostics/{name}.json",
        source_r2=f"r2://ml-data/artifacts/rig_four_panel/bench-source/{SOURCE_SHA[name]}/snapshot.tgz",
    )


def base_record(row, span, rates, uncertainty, status, evidence, tracks, sources, baseline):
    rig, eligible = BENCH_RIGS[row["kind"]]
    clock = row["t0"]
    center = (span[0] + span[1]) / 2
    if rates:
        assert len(rates) == 4 and len(uncertainty) == 4 and len(set(rates)) == 4
        order = sorted(range(4), key=rates.__getitem__)
        rates, uncertainty = (
            [round(rates[i], 5) for i in order],
            [round(uncertainty[i], 5) for i in order],
        )
    return dict(
        rig=rig,
        dataset=row["dataset"],
        parent_version=row["parent_version"],
        key=row["key"],
        recording=row["recording"],
        role=row["role"],
        start_s=clock + span[0],
        end_s=clock + span[1],
        time_s=clock + center,
        native_role_start_s=clock,
        eligible_original_count=eligible,
        rates_rps=rates,
        uncertainty_rps=uncertainty,
        evidence_class=status,
        evidence=evidence,
        track_samples=tracks,
        evidence_artifacts=sources,
        baseline=baseline_at(baseline[row["key"]], center, rates),
    )


def ku_local(f, i):
    own = f["template_rmse_db"][i]
    rival = [v for j, v in enumerate(f["template_rmse_db"]) if j != i and v is not None]
    return (
        f["ref_rps"] is not None
        and len(f["ref_lines"]) >= 3
        and f["gap"] > 0.47
        and abs(f["ref_rps"] - f["predicted"]) <= f["tolerance"]
        and bool(f["scale_lines"])
        and own is not None
        and bool(rival)
        and own + 0.35 < min(rival)
    )


def ku_track(window, fold, clock):
    family = window["families"]
    partial = [f["ref_rps"] if ku_local(f, i) else None for i, f in enumerate(family)]
    return dict(
        time_s=clock + window["center_s"],
        bounds_s=[clock + p for p in window["span_s"]],
        rates_rps=sorted(cast("list[float]", partial))
        if all(r is not None for r in partial)
        else [],
        rates_by_under_rotor_mic=partial,
        under_rotor_mics=[13, 14, 15, 16],
        provenance=(
            "cross_mic_order_time_measured"
            if all(f["passed"] for f in family)
            else "localized_order_time_measured_not_all_array_confirmed"
        ),
        fold=fold,
    )


def contiguous_window_union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + 1e-8:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return merged


def ku_record(row, alternative, baseline):
    rpm = int(row["key"][-4:])
    folds = [(row["scans"], "ku-holdout"), (alternative["scans"], "ku-complement")]
    preferred_time = {4000: 22.0, 5000: 23.5, 6000: 2.5}[rpm]
    all_windows = [(w, name) for scans, name in folds for w in scans]
    strict = [(w, name) for w, name in all_windows if all(f["passed"] for f in w["families"])]
    chosen, chosen_fold = min(
        strict or all_windows,
        key=lambda p: (abs(p[0]["center_s"] - preferred_time), p[1] != "ku-holdout"),
    )
    families = chosen["families"]
    tracks = [
        ku_track(w, name, row["t0"])
        for w, name in sorted(all_windows, key=lambda q: q[0]["center_s"])
    ]
    errors = [max(0.025, f["max_error"]) for f in families]
    counts = [len(f["ref_lines"]) for f in families]
    views = [list(map(len, f["test_lines"])) for f in families]
    localized = all(ku_local(f, i) for i, f in enumerate(families))
    status = "corroborated" if strict else "provisional" if localized else "unresolved"
    rates = [f["ref_rps"] for f in families] if localized else []
    text = (
        f"{chosen_fold}: separate left/right PCM, even training orders on under-rotor "
        f"ch13–16 (ch17 excluded); non-overlapping center and test orders with {counts} "
        f"localized teeth and {views} independent main-array mic-fold tooth counts in ch13–16 mapping. "
        f"Worst withheld rate error {max(errors):.3f} rev/s. Own localized amplitude templates beat "
        f"all three rivals, and observed odd shaft orders reject doubled rate. The {rpm}-rpm laser run "
        "mean concerns one rotor only; no four-rate telemetry. Co-recorded speech; not a noise-only adaptation source."
    )
    if status == "provisional":
        text += " One family did not pass the strict 21-dB main evidence rule on reserved teeth."
    record = base_record(
        row,
        chosen["span_s"],
        rates,
        errors if rates else [],
        status,
        text,
        tracks,
        [artifact(row, n) for _, n in folds],
        baseline,
    )
    record.update(
        audio_content="rotor+co_recorded_speech",
        uncertainty_basis="Maximum absolute centre-to-train error across observed ref and held-out onboard mic folds (floor .025 rev/s); not telemetry CI",
        detailed_rates_under_rotor_mics=[f["ref_rps"] for f in families],
        strict_track_centers=len(strict),
        reference_localization="ch13, ch14, ch15, ch16",
        strict_evidence_bounds_s=contiguous_window_union(
            [
                t["bounds_s"]
                for t in tracks
                if t["rates_rps"] and t["provenance"] == "cross_mic_order_time_measured"
            ]
        ),
        source_local_evidence_bounds_s=contiguous_window_union(
            [t["bounds_s"] for t in tracks if t["rates_rps"]]
        ),
    )
    return record


def stationary_track(window, clock, provenance):
    values = [f["test_rps"] for f in window["families"]]
    a, b = window["bounds_s"]
    return dict(
        time_s=clock + (a + b) / 2,
        bounds_s=[clock + a, clock + b],
        rates_rps=sorted(values) if len(values) == 4 and all(x is not None for x in values) else [],
        proposed_ordered_family_rates=values,
        heldout_line_counts=[len(f["test_lines"]) for f in window["families"]],
        provenance=provenance,
    )


def stationary_example_values(window):
    rates = [f["test_rps"] for f in window["families"]]
    if len(rates) != 4 or any(x is None for x in rates):
        return [], []
    uncertainty = [
        max(
            0.015,
            *(
                abs(f[k] - r)
                for k in ("train_rps", "reverse_rps", "reverse_test_rps")
                if f[k] is not None
            ),
        )
        for r, f in zip(rates, window["families"])
    ]
    return rates, uncertainty


def dregon_record(row, baseline):
    notes = []
    scan = row["scans"]

    def getpair(w):
        return next(q for q in w["pair_competition"] if q["rates"] == [68.44, 68.75])

    a = np.asarray(getpair(scan[0])["train_pairs"])
    d = a[:, 2] - a[:, 1]
    slope, offset = np.median(d / a[:, 0]), np.median(d)
    for w in scan:
        b = np.asarray(getpair(w)["test_pairs"])
        d = b[:, 2] - b[:, 1]
        notes.append(
            dict(
                test_pairs=len(b),
                proportional_gap_mae_hz=float(np.mean(abs(d - b[:, 0] * slope))),
                fixed_offset_mae_hz=float(np.mean(abs(d - offset))),
                order2_pair_coherence=float(b[b[:, 0] == 2, -1][0]),
            )
        )
    rates, uncertainty = stationary_example_values(scan[0])
    tracks = [
        stationary_track(
            w,
            row["t0"],
            "cross_heldout_block_mean" if i == 0 else "forward_heldout_block_mean_weaker_reverse",
        )
        for i, w in enumerate(scan)
    ]
    evidence = (
        "Original four-powered array; first 10 s block 10/8/12/7 exclusive forward and 7/6/11/6 "
        "reverse held-out lines (different time, harmonic orders and four-channel subsets). "
        "Closest candidates separated by 0.274 rev/s in representative block; gap-vs-order train/test "
        "MAE beats constant-Hz sideband in three blocks. At k=2 their complex coherence ≤.091; "
        "first block same-family time-transfer .960/.922 vs .625/.488 against 68.75 rival. "
        "Odd orders and 2-blade isolated controls establish scale. Compatible single-motor "
        "steering favours M2/M1/M3/M4 in rate order, but M1 reverse assignment becomes ambiguous "
        "later. Separate exclusive-tooth control: 0/8 single-motor splits (≥3 15-dB teeth "
        "per fold, ≤.075 rev/s). Block averages only, not framewise labels."
    )
    record = base_record(
        row,
        scan[0]["bounds_s"],
        rates,
        uncertainty,
        "corroborated",
        evidence,
        tracks,
        [artifact(row, "replication")],
        baseline,
    )
    record.update(
        audio_content="rotor_only",
        sideband_competition=notes,
        motor_assignment_by_increasing_rate={
            "motor": [2, 1, 3, 4],
            "basis": "single-reference steering; tentative motor identities",
        },
        uncertainty_basis="Max absolute crossed-mic/time/order block-read discrepancy, with .015 rev/s floor; not telemetry CI",
    )
    return record


def agh_fold_summary(window):
    out = []
    for i, f in enumerate(window["families"]):
        own = f["array_time_transfer"][i]
        rival = [
            score
            for j, (_, score) in enumerate(f["array_time_transfer"])
            if j != i and score is not None
        ]
        out.append(
            dict(
                seed_rps=f["seed"],
                heldout_rps=f["test_rps"],
                exclusive_order_count=len(f["test_lines"]),
                reverse_exclusive_order_count=len(f["reverse_test_lines"]),
                transfer_count=own[0],
                transfer_coherence=own[1],
                best_rival_coherence=max(rival, default=None),
                odd_non_blade_teeth=[
                    k for k, _, db in f["test_lines"] if k % 2 and k % 3 and db >= 13
                ],
            )
        )
    return out


def summarize_scale(audit):
    results = []
    for block in audit["scales"]:
        crosses = []
        for i, family in enumerate(block["families"]):
            evidence = []
            for branch in family["branches"]:
                own_orders = []
                for tooth in branch["exclusive"]:
                    coherences = tooth["coherence"]
                    own = coherences[i]
                    rival = max(
                        (x for j, x in enumerate(coherences) if j != i and x is not None),
                        default=0.0,
                    )
                    if (
                        own is not None
                        and own >= 0.82
                        and own - rival >= 0.10
                        and tooth["snr_db"] >= 14
                    ):
                        own_orders.append(tooth["order"])
                evidence.append(own_orders)
            crosses.append(evidence)
        results.append(
            dict(
                bounds_s=block["bounds_s"],
                tested_factor=block["proposal_factor"],
                favored_exclusive_teeth_for_selected_and_rival_scale=crosses,
            )
        )
    return results


def summarize_drift(audit):
    result = []
    for row in audit["drift_tests"]:
        scores = [x["mae_shaft_rps"] for x in row["drift_models"]]
        if scores[row["family"] + 1] is not None:
            result.append(
                dict(
                    family=row["family"],
                    order=row["order"],
                    heldout_count=row["drift_models"][0]["test_n"],
                    mae_rps_no_drift_then_four_motor_pilots=scores,
                )
            )
    return result


def agh_record(row, broad, scale, drift, baseline):
    is_corrupted = "static_corrupted" in row["key"]
    take = "corrupted" if is_corrupted else row["key"][-1]
    modes = row["alternatives"]
    selected, index, status, reason = {
        "0": (
            "near64",
            1,
            "unresolved",
            "Three diagnostic acoustic families near 64.20, 64.43 and 64.96 rev/s; no stable fourth. "
            "Close rival coherence and cross-fold misses make the proposed 64.5 and 75.8 rev/s alternatives insufficient.",
        ),
        "1": (
            "near52",
            0,
            "corroborated",
            "Four separable width-constrained families including the weak ~52.50, not present at the frozen "
            "baseline comparison center. Three independent blocks; odd non-multiple-of-3 teeth (notably 25 and 37) "
            "rule out doubled and tripled branches. Own late complex patterns match calibrated "
            "early same-order array patterns better than other observed families.",
        ),
        "2": (
            "lower",
            2,
            "corroborated",
            "Four independent ~40–41 rev/s families. Strong odd k13/25/37 and other teeth reject "
            "the ~81 rev/s octave; all six pairwise line gaps scale with harmonic order "
            "better than a constant-Hz AM artifact. Time-transferred four-channel complex signatures stay "
            "closer to their own than to all three alternative sources.",
        ),
        "3": (
            "lower",
            0,
            "provisional",
            "Four distinct spectral families and narrow gaps: tight search recovers the ~66.55 family. "
            "Odd/non-3 teeth and same-rig 3-blade references favor ~66 rev/s. Independent pilot drift "
            "binds k26 and k46 to the second source and k31 to the third, but does not bind a "
            "non-3 order to every source; the ~198–200 rev/s lattice still explains many strong teeth.",
        ),
        "4": (
            "bpf3",
            0,
            "provisional",
            "Four separated lines around 209.5–217.5 Hz on the 3-blade array, with four distinct "
            "held-out source patterns. Some putatively scale-discriminating lines (k16/22 of the "
            "lowest branch, k8 of the next) follow a different source pilot better. "
            "The BPF3 interpretation remains provisional against 3:2 and subharmonic alternatives.",
        ),
        "corrupted": (
            "principal",
            0,
            "unresolved",
            "95.31 and ~111.20 rev/s are diagnostic candidates only. The latter has three strong "
            "training-map teeth, but none with cross-order array transfer under the added white noise. "
            "64.2 and 138.44 do not transfer; mixing or rational ghosts can explain the remaining lines.",
        ),
    }[take]
    windows = modes[selected]
    best = windows[index]
    rates, uncertainty = stationary_example_values(best) if status != "unresolved" else ([], [])
    own_counts = [len(f["test_lines"]) for f in best["families"]]
    back_counts = [len(f["reverse_test_lines"]) for f in best["families"]]
    errors = [
        abs(f["train_rps"] - f["test_rps"]) for f in best["families"] if f["test_rps"] is not None
    ]
    reason += (
        f" Best tested block uses time/mic/order-disjoint splits; forward and reverse exclusive order "
        f"counts {own_counts} / {back_counts}, worst forward fit difference {max(errors, default=0):.3f} rev/s. "
        "8-channel AGH array steering fit to earlier array PCM; mono same-rig single motors anchor order structure, "
        "not spatial layout. Point-source phase model not used for shaft decisions. The separate "
        "one-motor exclusive-tooth screen had 0/8 splits (≥3 15-dB teeth per fold, ≤.075 rev/s). "
        "Rates are block means, not framewise labels."
    )
    provenance = {
        "corroborated": "cross_heldout_block_mean",
        "provisional": "scale_ambiguous_block_mean",
        "unresolved": "diagnostic_incomplete",
    }[status]
    tracks = [stationary_track(w, row["t0"], provenance) for w in windows]
    if status == "unresolved":
        for t in tracks:
            t["rates_rps"] = []
    rec = base_record(
        row,
        best["bounds_s"],
        rates,
        uncertainty,
        status,
        reason,
        tracks,
        [artifact(row, "agh-refined"), artifact(broad, "replication")],
        baseline,
    )
    rec.update(
        audio_content="rotor+co_recorded_white_noise" if is_corrupted else "rotor_only",
        heldout_source_separation=agh_fold_summary(best),
        uncertainty_basis="Maximum absolute forward/reverse crossed-mic/time/order error (.015 rev/s minimum); conditional on selected scale, not a telemetry CI",
    )
    if scale is not None:
        rec["evidence_artifacts"].append(artifact(scale, "agh-scale"))
        rec["shared_order_scale_competition"] = summarize_scale(scale)
    if drift is not None:
        rec["evidence_artifacts"].append(artifact(drift, "agh-drift"))
        rec["drift_competition"] = summarize_drift(drift)
    if status == "unresolved":
        rec["diagnostic_candidates_rps"] = (
            [95.3116, 111.20] if is_corrupted else [64.2004, 64.4261, 64.9592]
        )
    if len(modes) > 1:
        rec["alternative_scale_block_diagnostics"] = {
            k: [stationary_track(w, row["t0"], "competing_order_hypothesis") for w in ws]
            for k, ws in modes.items()
            if k != selected
        }
    return rec


def cmd_bench_records(args):
    """Assemble the benchmark panel from synced uni-cpu native PCM diagnostics."""
    ku = read_rows(args.diagnostics, "ku-holdout")
    ku_complement = read_rows(args.diagnostics, "ku-complement")
    rep = read_rows(args.diagnostics, "replication")
    agh = read_rows(args.diagnostics, "agh-refined")
    scale = read_rows(args.diagnostics, "agh-scale")
    drift = read_rows(args.diagnostics, "agh-drift")
    dregon = next(r for r in rep.values() if r["kind"] == "dregon")
    baseline = baseline_rows(args.baseline, {*ku, *agh, dregon["key"]})
    records = [ku_record(r, ku_complement[k], baseline) for k, r in ku.items()]
    records.append(dregon_record(dregon, baseline))
    records += [
        agh_record(row, rep[key], scale.get(key), drift.get(key), baseline)
        for key, row in agh.items()
    ]
    records.sort(key=lambda r: (r["rig"], r["key"]))
    write_json(args.out / "records.json", records)


# DroneAudioSet --------------------------------------------------------------

DAS_DOC = """Native-PCM four-shaft screen for the fixed-throttle DroneAudioSet recordings.

Prepare uses previous products as hypotheses and the September survey only to
choose the physical harmonic-order band. Fit uses independent waveforms from
clock-screened upper/lower views (otherwise disjoint halves of the upper array).
No algorithmic prior can turn a missing tooth into a detection.
"""

PAIR = "mic2_8array-down/mic3_8array-up"
LOWER, UPPER = PAIR.split("/")
DAS_RIGS = {"drone1": "DJI F450", "drone2": "DJI F330"}
WIDTHS = (2.5,)
TOL = 0.65
MIN_TEETH = 4
# The Fig. 7 BPF agrees with the September survey except for F330 low.
# Use the population measured in other recordings for that setting, not the
# reported 156 Hz in the figure (see noise-model-v2.md and the source survey).
BPF_DOC_HZ = {("drone1", "low"): 168, ("drone1", "high"): 235, ("drone2", "high"): 259}


def rows(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def cell(scene):
    parts = scene.split("__")
    drone = next(x.split("-")[0] for x in parts if x.startswith(("drone1", "drone2")))
    throttle = next(x.split("-")[1] for x in parts if x.startswith("throttle-"))
    return drone, throttle


def clock_fit(clock):
    pair = clock["pairs"][PAIR]
    t = np.asarray(clock["times_s"])
    lags = np.asarray(pair["band_lag_samples_and_peak_ratio"])[:, :, 0].mean(1)
    slope, intercept = np.polyfit(t[::2], lags[::2], 1)
    return [float(slope), float(intercept), pair["max_holdout_err_samples"]]


def das_prepare(args):
    from multiscale_das_condition import load_cells

    clock = read_json(args.results / "close_pair_clocks/clock.json")
    all_clocks = {c["scene"]: c for c in clock["rows"]}
    good = {k: clock_fit(c) for k, c in all_clocks.items() if c["pairs"][PAIR]["screen_pass"]}
    assert len(good) == 23 and len(all_clocks) == 56
    p = read_json(args.plan / "plan.json")
    assert p["release"] == clock["release"]
    groups = defaultdict(dict)
    n_all = Counter()
    for f in sorted(args.plan.glob("part-*.jsonl.gz")):
        for r in rows(f):
            if r["dataset"] == "DroneAudioSet":
                n_all[DAS_RIGS[cell(r["recording"])[0]]] += 1
                if r["recording"] in all_clocks:
                    groups[r["recording"]][r["source_view_label"]] = {
                        k: v for k, v in r.items() if k not in ("baseline", "status")
                    }
            elif r["expected"] == 1 and r["dataset"] == "DREGON-frames":
                groups[r["group_id"]]["single"] = {
                    k: v for k, v in r.items() if k not in ("baseline", "status")
                }
    prior = load_cells(args.september)
    hist = defaultdict(lambda: defaultdict(dict))
    artifacts = {
        "c7": "multiscale_reviewed_order_c7f73e94",
        "44ec": "multiscale_reviewed_order_44ec3b18",
        "44ec_rig_conditioned": "multiscale_das_rig_prior",
    }
    for arm, name in artifacts.items():
        root = args.results / name
        assert read_json(root / "summary.json")["release"] == p["release"]
        for f in sorted((root / "tracks").glob("part-*.jsonl.gz")):
            for r in rows(f):
                if r["recording"] not in all_clocks:
                    continue
                view = r["source_view"]["view_label"]
                tr = r["track"]
                hist[r["recording"]][arm][view] = [
                    [
                        t,
                        sorted(
                            v
                            for v, e in zip(rs, es, strict=True)
                            if v is not None and e in {"measured", "track_supported"}
                        ),
                    ]
                    for t, rs, es in zip(
                        tr["times_s"], tr["rates_rps"], tr["provenance"], strict=True
                    )
                ]
    payload = []
    for scene in sorted(all_clocks, key=lambda s: (s not in good, s)):
        key = cell(scene)
        pool = {k: float(np.median(v)) for k, v in prior[key].items() if k != scene}
        assert len(pool) >= 3 and len(groups[scene]) == 3
        med = float(np.median(list(pool.values())))
        # Broader than the condition prior; restrict the order, not the spacing
        # or the number of shafts. Some takes are far from the median.
        radius = max(0.22 * med, 15)
        payload.append(
            dict(
                scene=scene,
                rig=DAS_RIGS[key[0]],
                upper=groups[scene][UPPER],
                lower=groups[scene][LOWER] if scene in good else None,
                clock=good.get(scene),
                bounds=[med - radius, med + radius],
                september_center_rps=med,
                september_other_recordings=pool,
                bpf_doc_hz=BPF_DOC_HZ.get(key),
                history=hist[scene],
            )
        )
    for scene, g in sorted(groups.items()):
        if "single" not in g:
            continue
        r = g["single"]
        payload.append(
            dict(
                scene=scene,
                rig="single",
                upper=r,
                lower=None,
                clock=None,
                bounds=[28, 165],
                history={},
            )
        )
    write_json(
        args.output,
        {
            "release": p["release"],
            "parents": p["parents"],
            "full_fixed_throttle_upper_bound": {r: n // 3 for r, n in n_all.items()},
            "items": payload,
        },
    )


def load_pcm(row, parents, opener):
    from multiscale_corpus import native_pcm

    from data_processing.recording_annotations.scan import scan_sample

    shard = opener.open(row["shard_sha256"], row["shard_bytes"])
    try:
        scan = scan_sample(
            shard,
            row["shard"],
            row["key"],
            row["fields"],
            dataset=row["dataset"],
            version=row["parent_version"],
            layout=row["layout"],
            fields_map=parents[row["dataset"]]["fields_map"],
        )
        audio = scan.audio_refs()[row["role"]]
        x = native_pcm(shard, audio, list(range(audio.n_channels)))
        assert audio.rate_hz is not None and audio.t_start_s is not None
        return x, float(audio.rate_hz), float(audio.t_start_s)
    finally:
        shard.close()


def peak_table(x, fs, fmax=5600):
    """Capped mic-median dB above a coarse local power floor; retain line width."""
    from scipy.fft import next_fast_len, rfft
    from scipy.signal import find_peaks, windows

    n = next_fast_len(3 * x.shape[-1])
    df = fs / n
    z = cast(np.ndarray, rfft(x * windows.hann(x.shape[-1], sym=False).astype(np.float32), n=n))
    p = abs(z)
    p = 20 * np.log10(np.maximum(p[:, : int(fmax / df) + 1], 1e-12))
    block = int(32 / df)
    length = p.shape[1] // block * block
    coarse = np.median(p[:, :length].reshape(len(x), -1, block), axis=-1)
    hz = np.arange(p.shape[1]) * df
    for row, floor in zip(p, coarse, strict=True):
        row -= np.interp(hz, (np.arange(len(floor)) + 0.5) * block * df, floor)
    spec = np.median(p, axis=0)
    ix, props = find_peaks(
        spec, height=7.0, prominence=5.0, distance=max(1, round(0.48 / df)), width=(1.5, None)
    )
    mask = hz[ix] > 22
    ix = ix[mask]
    span = np.clip(props["widths"][mask] * df, 0.40, 4.0)
    y0, y1, y2 = spec[ix - 1], spec[ix], spec[ix + 1]
    off = 0.5 * (y0 - y2) / np.minimum(y0 + y2 - 2 * y1, -1e-6)
    return (ix + np.clip(off, -0.5, 0.5)) * df, y1, span


def nearest(f, target):
    j = np.clip(np.searchsorted(f, target), 1, len(f) - 1)
    return j - (abs(f[j - 1] - target) < abs(f[j] - target))


def teeth(peaks, rate, orders):
    f, y, span = peaks
    j = nearest(f, rate * orders)
    err = f[j] - rate * orders
    # Tight center agreement, with a small allowance for rate drift in a window.
    tol = np.minimum(1.4, 0.34 + 0.025 * orders + 0.24 * span[j])
    mask = (abs(err) <= tol) & (y[j] >= 8)
    return j, err, tol, mask


def fit_one(peaks, grid, orders, min_teeth=MIN_TEETH):
    f, y, span = peaks
    if len(f) < 2:
        return None
    j, err, tol, ok = teeth(peaks, grid[:, None], orders)
    scores = np.where(ok, (np.clip(y[j], 8, 25) - 5) * (1 - 0.47 * (err / tol) ** 2), 0)
    # Favor several strong teeth but allow weak/missing individual orders.
    scores = np.partition(scores, -min(9, scores.shape[1]), axis=1)[:, -9:].sum(1)
    anchor = grid[int(np.argmax(scores))]
    if not scores.max():
        return None
    rate = float(anchor)
    for _ in range(2):
        j, _, _, use = teeth(peaks, rate, orders)
        if not use.any():
            return None
        k = orders[use]
        weight = np.minimum(y[j[use]], 22) / np.maximum(span[j[use]], 0.65)
        rate = float(np.sum(weight * k * f[j[use]]) / np.sum(weight * k * k))
    j, err, _, use = teeth(peaks, rate, orders)
    if use.sum() < min_teeth:
        return None
    k, j = orders[use], j[use]
    return dict(
        rate=rate,
        orders=k.tolist(),
        hz=f[j].tolist(),
        snr_db=y[j].round(2).tolist(),
        widths_hz=span[j].round(3).tolist(),
        rms_hz=float(np.sqrt(np.mean(err[use] ** 2))),
        score=float(scores.max()),
    )


def remove_family(peaks, rate):
    f, _, span = peaks
    # Remove an exclusion zone around all shaft orders, not just the BPF teeth.
    dist = abs(f - np.maximum(1, np.rint(f / rate)) * rate)
    keep = dist > np.maximum(1.25, 0.8 * span)
    return tuple(a[keep] for a in peaks)


def search(peaks, bounds):
    grid = np.arange(*cast("tuple[float, float]", bounds), 0.026)
    results = []
    # Search up to six families; choose exclusivity, not "first four".
    remaining = peaks
    k = 2 * np.arange(1, min(32, int(5500 / (2 * bounds[0]))) + 1)
    for _ in range(6):
        row = fit_one(remaining, grid, k)
        if row is None:
            break
        results.append(row)
        remaining = remove_family(remaining, row["rate"])
    return results


def diagnostic_family(peaks, rate, rivals):
    f, y, span = peaks
    if len(f) < 2:
        return None
    kmax = min(58, int(5500 / rate))
    if kmax <= 5:
        return None
    k = np.arange(1, kmax + 1)
    j, err, _, seen = teeth(peaks, rate, k)
    # All candidates compete for the same measured line. No frequency evidence
    # is counted as exclusive if another family predicts it within line width.
    for rival in rivals:
        dist = abs(f[j] - np.maximum(1, np.rint(f[j] / rival)) * rival)
        seen &= dist > np.maximum(1.2, span[j] * 0.85)
    even = seen & (k % 2 == 0)
    odd = seen & ~even
    if even.sum() < 2:
        return None
    fe, ke, ye = f[j[even]], k[even], y[j[even]]
    # Test constant-offset sidebands about other combs on the same measured
    # teeth, including sidebands around every tooth of the competitor.
    am_rms = []
    for rival in rivals:
        for spacing in [rival, 2 * rival]:
            offsets = (fe - spacing / 2) % spacing + spacing / 2
            angle = 2 * np.pi * offsets / spacing
            dc = np.angle(np.exp(1j * angle).mean()) * spacing / (2 * np.pi)
            am_rms.append(
                float(np.sqrt(np.mean(((offsets - dc + spacing / 2) % spacing - spacing / 2) ** 2)))
            )
    odd_orders = k[odd].tolist()
    return dict(
        even_orders=ke.tolist(),
        odd_orders=odd_orders,
        even_hz=fe.round(5).tolist(),
        even_snr_db=ye.round(2).tolist(),
        odd_hz=f[j[odd]].round(5).tolist(),
        odd_snr_db=y[j[odd]].round(2).tolist(),
        median_width_hz=float(np.median(span[j[even]])),
        rms_hz=float(np.sqrt(np.mean(err[even] ** 2))),
        best_fixed_sideband_rms_hz=min(am_rms, default=None),
        primitive_bpf=gcd(*map(int, ke // 2)) == 1,
    )


def has_support(ev, min_teeth=MIN_TEETH):
    return (
        ev is not None
        and len(ev["even_orders"]) >= min_teeth
        and ev["primitive_bpf"]
        and ev["even_orders"][-1] - ev["even_orders"][0] >= 2 * min_teeth
        and ev["best_fixed_sideband_rms_hz"] > max(1.0, 2.5 * ev["rms_hz"])
    )


def rival_mixing_distance(rate, rivals):
    # Low-order intermodulation (including two-source beat and doubled/halved
    # speeds). A fortuitous near equality is sufficient to withhold a claim.
    residuals = [
        abs(rate - p / q * a)
        for a in rivals
        for p, q in [(1, 2), (2, 1), (2, 3), (3, 2), (3, 4), (4, 3)]
    ]
    for i, a in enumerate(rivals):
        for b in rivals[i + 1 :]:
            residuals.extend(
                abs(rate - abs(p * a + q * b) / d)
                for p, q, d in (
                    (1, -1, 1),
                    (1, 1, 2),
                    (2, -1, 1),
                    (-1, 2, 1),
                    (3, -2, 1),
                    (-2, 3, 1),
                )
            )
    return min(residuals, default=abs(rate))


def hypothesis_matches(hist, times, rates, relevant_views):
    ans = {}
    for arm, views in hist.items():
        arm_data = {}
        for view in relevant_views:
            ts = views.get(view)
            if not ts:
                continue
            at, guess = min(ts, key=lambda e: abs(e[0] - times[view]))
            err = np.abs(np.asarray(guess) - rates) if len(guess) == len(rates) == 4 else None
            arm_data[view] = [at, guess, float(err.max()) if err is not None else None]
        ans[arm] = arm_data
    return ans


def guided_search(peaks, guide, search_radius):
    """Remeasure each rate locally; a guide alone cannot produce a return."""
    out = []
    for g in guide:
        sep = min(abs(x - g) for x in guide if x != g)
        radius = min(search_radius, 0.47 * sep)
        k = 2 * np.arange(1, min(29, int(5500 / (2 * (g + radius)))) + 1)
        r = fit_one(
            peaks, np.linspace(g - radius, g + radius, int(2 * radius / 0.018) + 3), k, min_teeth=3
        )
        if r is not None:
            out.append(r)
    return out


def assess_window(pa, pb, bounds, guide=None, search_radius=0.62):
    if guide is None:
        a, b = search(pa, bounds), search(pb, bounds)
        min_teeth = MIN_TEETH
    else:
        a, b = [guided_search(p, guide, search_radius) for p in (pa, pb)]
        min_teeth = 3
    matches = []
    for i, r1 in enumerate(a):
        for j, r2 in enumerate(b):
            d = abs(r1["rate"] - r2["rate"])
            if d <= min(TOL, 0.24):
                matches.append((d, i, j))
    used_a, used_b, paired = set(), set(), []
    for d, i, j in sorted(matches):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        paired.append((a[i]["rate"], b[j]["rate"], d, a[i]["score"] + b[j]["score"]))
    paired.sort(key=lambda p: p[-1], reverse=True)
    chosen = sorted(paired[:4])
    info: dict[str, Any] = dict(
        a=[r["rate"] for r in a],
        b=[r["rate"] for r in b],
        n_paired=len(paired),
        candidate_pairs=[list(r) for r in chosen],
    )
    if len(chosen) != 4:
        return info
    ar, br, dif, _ = np.asarray(chosen).T
    rates = (ar + br) / 2
    min_sep = float(np.diff(rates).min())
    info.update(rates=rates.tolist(), err=dif.tolist(), min_sep=min_sep)
    if dif.max() > min(0.24, 0.35 * min_sep) or not np.all(np.diff(br) > 0):
        return info
    support = []
    for i, (ra, rb) in enumerate(zip(ar, br, strict=True)):
        ra_rivals, rb_rivals = np.delete(ar, i), np.delete(br, i)
        e1, e2 = diagnostic_family(pa, ra, ra_rivals), diagnostic_family(pb, rb, rb_rivals)
        # An overlapping rational/AM source cannot be hidden by choosing four.
        mix = rival_mixing_distance(rates[i], np.delete(rates, i))
        support.append(
            dict(
                a=e1,
                b=e2,
                mixing_distance_rps=mix,
                pass_family=bool(
                    has_support(e1, min_teeth) and has_support(e2, min_teeth) and mix >= 0.17
                ),
            )
        )
    info["support"] = support
    info["pass_four"] = all(s["pass_family"] for s in support)
    return info


def ridge_search(spectra, offsets, guide):
    """Fit the rate and local slope from multiple shorter PCM spectra per view."""
    out = []
    for g in guide:
        gap = min(abs(x - g) for x in guide if x != g)
        radius = min(0.84, 0.47 * gap)
        mid = np.linspace(g - radius, g + radius, max(7, int(2 * radius / 0.035) + 1))
        slopes = np.arange(-1.6, 1.61, 0.16)
        axes = 2 * np.arange(1, min(20, int(5300 / (2 * (g + radius + 1.6)))) + 1)
        score = np.zeros((len(mid), len(slopes)))
        for t, peaks in zip(offsets, spectra, strict=True):
            f, y, span = peaks
            if len(f) < 2:
                continue
            centers = axes * (mid[:, None, None] + t * slopes[None, :, None])
            ix = nearest(f, centers)
            err = abs(f[ix] - centers)
            width = np.minimum(2.1, 0.59 + 0.033 * axes + 0.13 * span[ix])
            s = np.maximum(0, 1 - (err / width) ** 2) * np.clip(y[ix] - 7, 0, 19)
            score += np.partition(s, -min(6, len(axes)), axis=-1)[..., -6:].sum(-1)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        rate, slope = float(mid[i]), float(slopes[j])
        ks, ts, freqs = [], [], []
        for t, peaks in zip(offsets, spectra, strict=True):
            if len(peaks[0]) < 2:
                continue
            ji, _, _, valid = teeth(peaks, rate + t * slope, axes)
            ks.extend(axes[valid])
            ts.extend([t] * valid.sum())
            freqs.extend(peaks[0][ji[valid]])
        if len(set(ts)) < 3:
            out.append(None)
            continue
        ks, ts = np.asarray(ks), np.asarray(ts)
        est, ds = np.linalg.lstsq(np.column_stack([ks, ks * ts]), freqs, rcond=None)[0]
        out.append(dict(rate=float(est), slope=float(ds), score=float(score[i, j])))
    return out


def ridge_evidence(spectra, offsets, fits):
    ev = []
    for i, fit in enumerate(fits):
        local = []
        for t, peaks in zip(offsets, spectra, strict=True):
            rates = [x["rate"] + t * x["slope"] for x in fits]
            local.append(diagnostic_family(peaks, rates[i], np.delete(rates, i)))
        valid = np.asarray([has_support(a, 3) for a in local])
        usable = [a for a, v in zip(local, valid, strict=True) if v]
        if not usable:
            ev.append((None, valid))
            continue
        e = max(usable, key=lambda x: (len(x["even_orders"]), -x["rms_hz"])).copy()
        odd = Counter(k for x in usable for k in x["odd_orders"])
        e["odd_orders"] = sorted(k for k, n in odd.items() if n >= 2)
        e.pop("odd_hz")
        e.pop("odd_snr_db")
        e["short_fft_evidence"] = local
        e["short_fft_offsets_s"] = offsets.tolist()
        e["local_slope_rps_per_s"] = fit["slope"]
        ev.append((e, valid))
    return ev


def assess_ridge(x, y, fs_a, fs_b, guide):
    offsets = np.linspace(-1, 1, 5)
    ps = []
    for data, fs in ((x, fs_a), (y, fs_b)):
        ps.append([peak_table(sub, fs) for sub in np.array_split(data, 5, axis=-1)])
    a, b = [ridge_search(p, offsets, guide) for p in ps]
    pairs = [
        [ra["rate"], rb["rate"], abs(ra["rate"] - rb["rate"]), ra["score"] + rb["score"]]
        for ra, rb in zip(a, b, strict=True)
        if ra is not None and rb is not None and abs(ra["rate"] - rb["rate"]) <= 0.20
    ]
    info: dict[str, Any] = dict(
        a=[r["rate"] for r in a if r is not None],
        b=[r["rate"] for r in b if r is not None],
        n_paired=len(pairs),
        candidate_pairs=pairs,
    )
    if len(pairs) < 4:
        return info
    ar, br, dif, _ = np.asarray(pairs).T
    rs = (ar + br) / 2
    sep = float(np.diff(rs).min())
    info.update(rates=rs.tolist(), err=dif.tolist(), min_sep=sep)
    if sep <= 0.22 or dif.max() > min(0.20, 0.35 * sep):
        return info
    if any(
        np.min(np.diff([f["rate"] + t * f["slope"] for f in ab])) <= 0.15
        for t in offsets
        for ab in (a, b)
    ):
        return info
    evs = [ridge_evidence(peaks, offsets, fit) for peaks, fit in zip(ps, (a, b), strict=True)]
    common = np.ones(len(offsets), bool)
    support = []
    for i, ((ea, va), (eb, vb)) in enumerate(zip(*evs, strict=True)):
        both = va & vb
        common &= both
        mix = rival_mixing_distance(rs[i], np.delete(rs, i))
        support.append(
            dict(
                a=ea,
                b=eb,
                mixing_distance_rps=mix,
                pass_family=bool(
                    both.sum() >= 3 and mix >= 0.17 and abs(a[i]["slope"] - b[i]["slope"]) <= 0.48
                ),
            )
        )
    info["support"] = support
    info["common_valid_subframes"] = common.tolist()
    info["pass_four"] = all(s["pass_family"] for s in support) and bool(
        common[2] and common.sum() >= 3
    )
    return info


def analysis_job(job):
    item, parents, roots, n_max, first, chirp, remeasure = job
    from data_processing.recording_annotations.scan import RemoteRanges, ShardOpener
    from data_processing.streams import open_repository

    opener = ShardOpener(roots, remote=RemoteRanges.from_repository(open_repository()))
    ru, rl = item["upper"], item["lower"]
    x, fs, t0 = load_pcm(ru, parents, opener)
    if rl:
        y, fsl, l0 = load_pcm(rl, parents, opener)
        if fsl != fs:
            raise ValueError("paired nominal sample rates differ")
        slope, intercept, _ = item["clock"]
        alpha, beta = 1 + slope / fs, intercept / fs
        left, right = (
            max(0.0, -beta / alpha),
            min(y.shape[1] / fs, (x.shape[1] / fs - beta) / alpha),
        )
        av, bv = LOWER, UPPER
        channels_a, channels_b = list(range(y.shape[0])), list(range(x.shape[0]))
    else:
        alpha, beta = 1.0, 0.0
        y = x
        l0 = t0
        left, right = 0.0, x.shape[1] / fs
        av = bv = UPPER
        if x.shape[0] < 2:
            raise ValueError(
                f"single-channel control lacks independent mic halves: {item['scene']}"
            )
        channels_a, channels_b = list(range(0, x.shape[0], 2)), list(range(1, x.shape[0], 2))

    def observe(tl, width, guide=None, search_radius=0.62):
        tu = alpha * tl + beta
        a0, a1 = round(tl * fs), round((tl + width) * fs)
        b0, b1 = round(tu * fs), round((tu + alpha * width) * fs)
        pcm_a, pcm_b = y[channels_a, a0:a1], x[channels_b, b0:b1]
        if chirp and guide is not None:
            case = assess_ridge(pcm_a, pcm_b, fs, fs * alpha, guide)
        else:
            case = assess_window(
                peak_table(pcm_a, fs),
                peak_table(pcm_b, fs * alpha),
                item["bounds"],
                guide,
                search_radius,
            )
        return dict(
            start_s=tl + l0,
            end_s=tl + width + l0,
            upper_start_s=tu + t0,
            upper_end_s=tu + alpha * width + t0,
            **case,
        )

    if first is None:
        obs = []
        for width in WIDTHS:
            n_windows = int((right - left) / width)
            idx = sorted(set(np.linspace(0, n_windows - 1, min(n_windows, n_max), dtype=int)))
            obs.extend(observe(left + width * j, width) for j in idx)
    elif remeasure:
        obs = remeasure_gaps(first["windows"], observe, l0, left, right, item["rig"] == "single")
    else:
        obs = follow(first["windows"], observe, l0, left, right, item["rig"] == "single", chirp)
    n_pass = sum(o.get("pass_four", False) for o in obs)
    hist_counts = Counter()
    if rl:
        for o in obs:
            ta, tb = (
                0.5 * (o["start_s"] + o["end_s"]) - l0,
                0.5 * (o["upper_start_s"] + o["upper_end_s"]) - t0,
            )
            h = hypothesis_matches(
                item["history"],
                {LOWER: ta, UPPER: tb},
                np.asarray(o.get("rates", [])),
                (LOWER, UPPER),
            )
            o["history"] = h
            for arm, vs in h.items():
                if LOWER in vs and UPPER in vs and len(vs[LOWER][1]) == len(vs[UPPER][1]) == 4:
                    a, b = np.asarray(vs[LOWER][1]), np.asarray(vs[UPPER][1])
                    hist_counts[f"{arm}_both_four"] += 1
                    if abs(a - b).max() <= TOL:
                        hist_counts[f"{arm}_both_match"] += 1
                    if o.get("pass_four") and all(
                        v[2] is not None and v[2] <= TOL for v in vs.values()
                    ):
                        hist_counts[f"{arm}_match_pcm_set"] += 1
    print(
        f"{item['scene']} n={len(obs)} joint4={sum(len(o['candidate_pairs']) == 4 for o in obs)} pass={n_pass}",
        flush=True,
    )
    info = {k: v for k, v in item.items() if k not in {"history", "upper", "lower"}}
    info.update(
        dataset=ru["dataset"],
        parent_version=ru["parent_version"],
        key=(rl or ru)["key"],
        upper_key=ru["key"],
        view_a=av,
        view_b=bv,
        channels_a=channels_a,
        channels_b=channels_b,
        view_a_t_start_s=l0,
        view_b_t_start_s=t0,
        sample_rate_hz=fs,
        estimator=(
            "direct_even_order_pcm_screen"
            if first is None
            else "local_short_fft_ridge_pcm_refit"
            if chirp
            else "bracket_guided_direct_pcm_refit"
            if remeasure
            else "local_guide_direct_even_order_pcm_refit"
        ),
        n_pass=n_pass,
        n_windows=len(obs),
        history_counts=dict(hist_counts),
        windows=obs,
    )
    return info


def follow(first, observe, t0, left, right, is_control, chirp=False):
    candidates = [
        w
        for w in first
        if "rates" in w
        and w["min_sep"] >= 0.19
        and (is_control or sum(s["pass_family"] for s in w.get("support", [])) >= 3)
    ]
    candidates.sort(key=lambda w: (w.get("pass_four", False), strength(w)), reverse=True)
    starts = []
    for w in candidates:
        j = round(time_of(w) - t0)
        if all(abs(j - old) > 12 for old, _ in starts):
            starts.append((j, w["rates"]))
        if len(starts) == 7:
            break
    observed = {}
    for mid, guide in starts:
        for direction in (1, -1):
            last = guide
            failures = 0
            for d in range(26):
                if direction == -1 and d == 0:
                    continue
                j = mid + d * direction
                if j - 1.25 < left or j + 1.25 > right:
                    break
                w = observe(j - 1.25, 2.5, last)
                if not w.get("pass_four") and not chirp:
                    alt = observe(j - 0.75, 1.5, last)
                    if alt.get("pass_four") or alt["n_paired"] > w["n_paired"]:
                        w = alt
                w["fft_interval_s"] = [w["start_s"], w["end_s"]]
                w["start_s"], w["end_s"] = j - 0.5 + t0, j + 0.5 + t0
                # Treat conflicts on an overlapping search path as unresolved
                # if two supported but different four-rate assignments survive.
                prev = observed.get(j)
                if prev is None or (not prev.get("pass_four") and w.get("pass_four")):
                    observed[j] = w
                elif prev.get("pass_four") and w.get("pass_four"):
                    if np.max(abs(np.asarray(prev["rates"]) - w["rates"])) > 0.24:
                        prev["path_conflict"] = True
                    elif strength(w) > strength(prev):
                        w["path_conflict"] = prev.get("path_conflict", False)
                        observed[j] = w
                if w.get("pass_four"):
                    last = w["rates"]
                    failures = 0
                else:
                    failures += 1
                    if failures >= 3:
                        break
    for w in observed.values():
        if w.get("path_conflict"):
            w["pass_four"] = False
    return [observed[j] for j in sorted(observed)]


def remeasure_gaps(first, observe, t0, left, right, is_control):
    """Try the bracket's prediction in PCM; never output an interpolated rate."""
    by_time = {round(time_of(w) - t0): w for w in first}
    anchors = sorted(
        j
        for j, w in by_time.items()
        if w.get("pass_four") or (is_control and "rates" in w and w["min_sep"] >= 0.22)
    )
    for a, b in zip(anchors[:-1], anchors[1:], strict=True):
        if not (1 < b - a <= 3):
            continue
        ar, br = np.asarray(by_time[a]["rates"]), np.asarray(by_time[b]["rates"])
        if np.max(abs(ar - br)) > 0.65 * (b - a) or np.min(np.diff([ar, br], axis=-1)) < 0.22:
            continue
        for j in range(a + 1, b):
            if by_time.get(j, {}).get("path_conflict"):
                continue
            g = ar + ((j - a) / (b - a)) * (br - ar)
            attempts = [
                observe(j - width / 2, width, g, 0.25)
                for width in (1.25, 1.75, 2.50)
                if j - width / 2 >= left and j + width / 2 <= right
            ]
            passing = [w for w in attempts if w.get("pass_four")]
            if not passing:
                continue
            estimates = np.array([w["rates"] for w in passing])
            if np.ptp(estimates, axis=0).max() > 0.24:
                continue
            w = max(passing, key=strength)
            w["refit_boundaries_s"] = [a + t0, b + t0]
            w["fft_interval_s"] = [w["start_s"], w["end_s"]]
            w["start_s"], w["end_s"] = j - 0.5 + t0, j + 0.5 + t0
            by_time[j] = w
    return [by_time[j] for j in sorted(by_time)]


def das_fit(args):
    job = read_json(args.input)
    todo = [
        i
        for i in job["items"]
        if args.mode == "all"
        or (args.mode == "synced" and i["clock"])
        or (args.mode == "unsynced" and not i["clock"] and i["rig"] != "single")
        or (args.mode == "control" and i["rig"] == "single")
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.cpus) as pool:
        futures = {}
        for i in todo:
            path = f"{i['scene'].replace('/', '_')}.json"
            prev = None
            if args.follow_root:
                mode = "control" if i["rig"] == "single" else "synced" if i["clock"] else "unsynced"
                prev = read_json(
                    args.follow_root / (f"{mode}-follow" if args.remeasure_gaps else mode) / path
                )
            futures[
                pool.submit(
                    analysis_job,
                    (
                        i,
                        job["parents"],
                        args.local_root,
                        args.max_windows,
                        prev,
                        args.chirp,
                        args.remeasure_gaps,
                    ),
                )
            ] = i
        from concurrent.futures import as_completed

        for fut in as_completed(futures):
            i = futures[fut]
            result = fut.result()
            write_json(args.output / f"{i['scene'].replace('/', '_')}.json", result)


def shared_odd_orders(family):
    a, b = family["a"], family["b"]
    if a is None or b is None:
        return []
    # These orders never enter the even-only search, and the line must survive
    # the exclusive-ownership test in both independently acquired spectra.
    return sorted(set(a["odd_orders"]) & set(b["odd_orders"]))


def strength(w):
    ev = w.get("support", [])
    shared = [shared_odd_orders(f) for f in ev]
    min_support = min(
        (len(f[v]["even_orders"]) for f in ev for v in ("a", "b") if f[v] is not None), default=0
    )
    return sum(bool(k) for k in shared), min_support, w.get("min_sep", 0), -max(w.get("err", [0]))


def consecutive_windows(windows):
    out = []
    for w in windows:
        if not out or abs(out[-1][-1]["end_s"] - w["start_s"]) > 1e-6:
            out.append([w])
        else:
            prev = out[-1][-1]
            # Don't present sorted-set continuity as physical rotor identity.
            if np.max(np.abs(np.asarray(prev["rates"]) - w["rates"])) > TOL:
                out.append([w])
            else:
                out[-1].append(w)
    return out


def time_of(w):
    return 0.5 * (w["start_s"] + w["end_s"])


def interval(segment):
    return [segment[0]["start_s"], segment[-1]["end_s"]]


def length(segment):
    lo, hi = interval(segment)
    return hi - lo


def scale_confirmed(seg, source):
    all_odd = [{k for w in seg for k in shared_odd_orders(w["support"][slot])} for slot in range(4)]
    if source["bpf_doc_hz"] is not None:
        return sum(bool(odd) for odd in all_odd) >= 2
    # The published F330-low BPF is disputed. Every slot needs an out-of-fit
    # odd-order confirmation in this interval beyond the other-take prior.
    return all(odd and (min(odd) <= 11 or len(odd) >= 2) for odd in all_odd)


def record_for(src, segments, root):
    segment = segments[0]
    w = max(segment, key=strength)
    r = src["row"]
    if r["clock"]:
        msg = (
            f"Clock-corrected native lower/upper eight-channel arrays "
            f"(lag model held-out error {r['clock'][2]:.3f} samples)"
        )
    else:
        msg = f"Independent upper-array mic halves {r['channels_a']} and {r['channels_b']}"
    details = w["support"]
    even = [[len(f[v]["even_orders"]) for f in details] for v in ("a", "b")]
    odd = [shared_odd_orders(f) for f in details]
    am = min(f[v]["best_fixed_sideband_rms_hz"] for f in details for v in ("a", "b"))
    mix = min(f["mixing_distance_rps"] for f in details)
    if r["bpf_doc_hz"] is not None:
        basis = f"Fig. 7 two-blade BPF anchor {r['bpf_doc_hz']} Hz"
    else:
        basis = "Fig. 7 F330-low BPF discrepant; use independently measured September low BPF plus observed odd shaft orders"
    basis += (
        f"; leave-this-take-out September centre "
        f"{r['september_center_rps']:.2f} rev/s ({len(r['september_other_recordings'])} other originals)"
    )
    u = [
        max(
            0.015,
            d,
            f["a"]["rms_hz"] / np.median(f["a"]["even_orders"]),
            f["b"]["rms_hz"] / np.median(f["b"]["even_orders"]),
        )
        for d, f in zip(w["err"], details, strict=True)
    ]
    spans = sorted(segments, key=lambda s: s[0]["start_s"])
    return dict(
        rig=r["rig"],
        dataset=r["dataset"],
        parent_version=r["parent_version"],
        key=r["key"],
        recording=r["scene"],
        start_s=w["start_s"],
        end_s=w["end_s"],
        time_s=time_of(w),
        rates_rps=np.round(w["rates"], 5).tolist(),
        uncertainty_rps=np.round(u, 5).tolist(),
        uncertainty_kind="empirical inter-view and harmonic regression disagreement (not tachometer accuracy or CI)",
        evidence_class="corroborated",
        evidence=(
            f"{msg}; independently fit even-order exclusive teeth {even}; "
            f"shared out-of-fit odd shaft orders {odd}; max sorted-set disagreement "
            f"{max(w['err']):.4f} rev/s, min shaft separation {w['min_sep']:.4f} rev/s. "
            f"Nearest constant-Hz sideband model RMS {am:.2f} Hz, "
            f"nearest low-order rational/mixing alternative {mix:.3f} rev/s. "
            f"{basis}. {length(segment):.2f} s contiguous four-rate coverage "
            f"from {len(segment)} adjacent direct estimates; "
            f"{len(spans)} separate supported span(s) retained without filling gaps; "
            f"{r['n_pass']}/{r['n_windows']} PCM windows pass before scale cross-check."
        ),
        representative_fft_interval_s=w.get("fft_interval_s", [w["start_s"], w["end_s"]]),
        matched_set_max_err_rps=max(w["err"]),
        exclusive_even_order_counts=even,
        held_out_odd_shaft_orders=odd,
        historical_hypotheses_at_center=w.get("history", {}),
        supported_intervals_s=[interval(s) for s in spans],
        longest_supported_s=length(segment),
        estimator=(
            "bracket_guided_direct_pcm_refit"
            if any("refit_boundaries_s" in v for s in spans for v in s)
            else r.get("estimator", "direct_even_order_pcm_screen")
        ),
        validation_key=r["upper_key"],
        upper_clock_from_lower_samples=r["clock"],
        track=[
            dict(
                time_s=time_of(v),
                start_s=v["start_s"],
                end_s=v["end_s"],
                fft_interval_s=v.get("fft_interval_s", [v["start_s"], v["end_s"]]),
                refit_boundaries_s=v.get("refit_boundaries_s"),
                span_id=i,
                rates_rps=np.round(v["rates"], 5).tolist(),
                view_a_rps=np.round([p[0] for p in v["candidate_pairs"]], 5).tolist(),
                view_b_rps=np.round([p[1] for p in v["candidate_pairs"]], 5).tolist(),
                provenance=["measured"] * 4,
            )
            for i, s in enumerate(spans)
            for v in s
        ],
        track_scope="Time-local matched four-shaft sets on the key's native clock, confined to listed supported spans; all cells are direct overlapping/non-overlapping FFT estimates, no extrapolation, interpolation, or claimed motor identities.",
        pcm_diagnostics=str(src["path"].relative_to(root)),
    )


def das_reduce(args):
    sources = defaultdict(list)
    controls = defaultdict(list)
    totals = Counter()
    matched = Counter()
    modes = args.modes
    for mode in modes:
        files = sorted((args.output / mode).glob("*.json"))
        if not files:
            raise ValueError(f"missing synced outputs: {mode}")
        for path in files:
            r = read_json(path)
            src = dict(row=r, path=path)
            if r["rig"] == "single":
                controls[mode].append(r)
                continue
            sources[r["rig"]].append(src)
            if r["clock"] and mode == "synced":
                totals["clock_aligned_takes"] += 1
                totals["clock_aligned_windows"] += r["n_windows"]
                matched.update(r["history_counts"])
    known = read_json(args.input)
    output = []
    summary = {}
    for rig, cases in sources.items():
        by_take = defaultdict(list)
        for src in cases:
            r = src["row"]
            allowed = [w for w in r["windows"] if w.get("pass_four", False)]
            clusters = [s for s in consecutive_windows(allowed) if scale_confirmed(s, r)]
            if clusters:
                clusters.sort(key=lambda s: (length(s), max(strength(w) for w in s)), reverse=True)
                by_take[r["scene"]].append((src, clusters))
        rig_records = []
        for _, choices in sorted(by_take.items()):
            src, spans = max(
                choices,
                key=lambda p: (
                    length(p[1][0]),
                    bool(p[0]["row"]["clock"]),
                    max(strength(w) for w in p[1][0]),
                ),
            )
            rig_records.append(record_for(src, spans, args.output))
        output.extend(rig_records)
        n_known = known["full_fixed_throttle_upper_bound"][rig]
        best = {}
        tested = {c["row"]["scene"] for c in cases}
        if len(by_take) < 3:
            for src in cases:
                r = src["row"]
                if r["scene"] in by_take or not r["windows"]:
                    continue
                w = max(r["windows"], key=lambda x: (x["n_paired"], strength(x)))
                score = w["n_paired"], strength(w)
                if r["scene"] not in best or score > best[r["scene"]][0]:
                    best[r["scene"]] = score, src, w
            for _, src, w in sorted(best.values(), key=lambda x: x[0], reverse=True)[:3]:
                r = src["row"]
                diagnostic = [(a + b) * 0.5 for a, b, _, _ in w["candidate_pairs"]]
                output.append(
                    dict(
                        rig=rig,
                        dataset=r["dataset"],
                        parent_version=r["parent_version"],
                        key=r["key"],
                        recording=r["scene"],
                        start_s=w["start_s"],
                        end_s=w["end_s"],
                        time_s=time_of(w),
                        rates_rps=[],
                        uncertainty_rps=[],
                        evidence_class="unresolved",
                        evidence=f"Best diagnostic candidates only (not shaft labels): "
                        f"{np.round(sorted(diagnostic), 4).tolist()} rev/s; at most "
                        f"{w['n_paired']} paired rates in this window and the four-shaft "
                        f"exclusivity/sideband/scale conjunction did not pass. "
                        f"Examined {len(tested)} drone-only takes; frozen-panel upper bound "
                        f"{n_known} eligible originals (including playback scenes).",
                        track=[],
                        pcm_diagnostics=str(src["path"].relative_to(args.output)),
                    )
                )
        summary[rig] = dict(
            corroborated_takes=len(by_take),
            tested_takes=len(tested),
            longest_direct_s=max((r["longest_supported_s"] for r in rig_records), default=0),
            with_at_least_8s=sum(r["longest_supported_s"] >= 8 for r in rig_records),
            with_at_least_12s=sum(r["longest_supported_s"] >= 12 for r in rig_records),
            fixed_throttle_originals_upper_bound=n_known,
        )
        summary[rig]["clock_aligned_tested_takes"] = len(
            {c["row"]["scene"] for c in cases if c["row"]["clock"]}
        )
        summary[rig]["without_corroboration"] = sorted(tested - by_take.keys())
    output.sort(key=lambda r: (r["rig"], r["evidence_class"], r["recording"]))
    write_json(args.output / "records.json", output)
    write_json(
        args.output / "summary.json",
        dict(
            release=known["release"],
            rigs=summary,
            modes=modes,
            history_screen={
                **totals,
                **{
                    f"{model}_{metric}": matched[f"{model}_{metric}"]
                    for model in ("c7", "44ec", "44ec_rig_conditioned")
                    for metric in ("both_four", "both_match", "match_pcm_set")
                },
                "comparison_tol_rps": TOL,
                "interpolation_included": False,
            },
            single_rotor_controls={
                m: dict(
                    takes=len(recs),
                    windows=sum(r["n_windows"] for r in recs),
                    with_two_or_more_raw_paired_hypotheses=sum(
                        w["n_paired"] >= 2 for r in recs for w in r["windows"]
                    ),
                    with_four_passing_families=sum(r["n_pass"] for r in recs),
                )
                for m, recs in controls.items()
            },
        ),
    )
    print(summary)


# DREGON flight plateaus -----------------------------------------------------
KEYS = (
    "free-flight_nosource_room1",
    "free-flight_speech-low_room1",
    "free-flight_whitenoise-low_room1",
)


def pick(t, rates, audio_lo, audio_hi):
    """Choose longest passing interval first, then least varying; no audio selection."""
    for seconds in (12, 8, 4, 2):
        best = None
        for lo in np.arange(np.ceil(max(t[0], audio_lo)), min(audio_hi, t[-1]) - seconds, 0.5):
            i, j = np.searchsorted(t, np.asarray([lo, lo + seconds]))
            v = rates[:, i:j]
            ts = t[i:j]
            if (
                len(ts) < 5 * seconds
                or max(np.diff(np.r_[lo, ts, lo + seconds])) > 0.2
                or not np.all(np.isfinite(v))
                or np.min(v) < 35
            ):
                continue
            centers = np.median(v, axis=1)
            low, high = np.quantile(v, [0.1, 0.9], axis=1)
            width = high - low
            tol = np.maximum(1.0, 0.02 * centers)
            # Guard against short transients hidden in the central 80%.
            if np.any(width > tol) or np.any(np.ptp(v, axis=1) > 3 * tol):
                continue
            loss = np.max(width / tol)
            if best is None or loss < best[0]:
                best = (loss, lo, seconds, ts, v, centers, width)
        if best is not None:
            return best[1:]
    return None


def cmd_dregon_plateau(args):
    """Screen room-1 flights for optional four-ESC quasi-steady reference spans.

    These are not constant-throttle recordings and never enter its denominator.
    Use the original time-aligned feedback, not commands or refined acoustic labels.
    """
    from data_processing import recording_annotations as ra
    from data_processing.streams import open_repository

    r = ra.open_release(version=RELEASE, repo=open_repository())
    idx = r.index("DREGON-frames")
    rows = []
    for key, fr in r.frames(idx, list(KEYS)):
        a = fr["audio"]
        esc = fr["motors_measured"]
        t = np.asarray(esc.tindex.timestamps)
        v = np.asarray(esc.data)
        assert v.shape == (4, len(t)) and np.all(np.diff(t) > 0)
        row: dict = dict(
            dataset="DREGON-frames",
            rig="DREGON",
            parent_version=idx.version,
            recording=key,
            key=key,
            role="audio",
            source_role="motors_measured",
            eligibility="supplemental_steady_span",
            rates_rps=[],
            uncertainty_rps=[],
            evidence_class="unresolved",
            evidence="No >=2 s all-four plateau passed the 2%/1 rev/s spread criterion.",
            start_s=None,
            end_s=None,
            time_s=None,
        )
        p = pick(t, v, a.t_start, a.t_start + a.data.shape[-1] / a.tindex.sr)
        if p is not None:
            lo, seconds, ts, vs, _, spread = p
            tc = lo + seconds / 2
            mid = np.argmin(abs(ts - tc))
            point = vs[:, mid]
            s = np.argsort(point)
            row.update(
                start_s=float(lo),
                end_s=float(lo + seconds),
                time_s=float(ts[mid]),
                rates_rps=point[s].tolist(),
                uncertainty_rps=(spread[s] / 2).tolist(),
                evidence_class="measured_telemetry",
                evidence="Four independent original aligned ESC feedback channels; not four independent acoustic peaks. Half P90–P10 reported as temporal spread, not instrument uncertainty.",
                source_channel_order=s.tolist(),
                tracks=[
                    dict(time_s=float(time), rates_rps=list(map(float, y[s])))
                    for time, y in zip(ts, vs.T, strict=True)
                ],
            )
        print(key, row["start_s"], row["rates_rps"], flush=True)
        rows.append(row)
    if len(rows) != len(KEYS):
        raise RuntimeError("Incomplete DREGON flight selection")
    write_json(args.out / "records.json", rows)


# Panel assembly ---------------------------------------------------------------
C7 = "multiscale_reviewed_order_c7f73e94"
SLICES = ("avq", "das", "bench", "rare")
RIGS = {
    "avq": "AVQ tripod quad (model unstated)",
    "f450": "DJI F450 (DroneAudioSet)",
    "f330": "DJI F330 (DroneAudioSet)",
    "agh": "AGH racing quad (model unstated)",
    "kuleuven": "KU Leuven MikroKopter MK EASY Quadro V3",
    "dregon": "DREGON MikroKopter quad",
    "maverick": "Maverick YH-19HW",
    "nss": "NSS Chellamma RS2205 quad",
    "salford": "Salford DJI Matrice 300 RTK",
    "as": "AS 3DR IRIS",
}


def rig_for(dataset: str, recording: str) -> str:
    if dataset == "DroneAudioSet":
        names = [
            tag for token, tag in (("drone1", "f450"), ("drone2", "f330")) if token in recording
        ]
        if len(names) != 1:
            raise ValueError(f"unidentified airframe: {recording}")
        return names[0]
    if dataset == "SPCUP19-frames":
        return {"AGH": "agh", "Maverick": "maverick", "NSS_Chellamma": "nss"}[
            recording.split("__", 1)[0]
        ]
    return {
        "AVQ": "avq",
        "DREGON-frames": "dregon",
        "KULeuven-UAV-egonoise-frames": "kuleuven",
        "Salford-DroneNoise-frames": "salford",
        "zenodo_drone_noises": "as",
    }[dataset]


def write_table(path, rows, fields):
    with path.open("w", newline="") as out:
        w = csv.DictWriter(
            out, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)


def cmd_panel(args):
    """Assemble independent per-rig acoustic results against the original-source census.

    No waveform analysis. A point denotes four simultaneous rates; an interval
    denotes the support claimed by that slice, not the duration of the original.
    Keep provisional rates apart from corroborated excerpts. Never turn four
    separate single-motor takes or several microphone views into four-rotor takes.
    """
    root, old = args.root, args.baseline
    src = json.loads((old / "review/source_shards.json").read_text())
    cohort = {}
    originals = []
    eligible = Counter()
    table = old / "review/all.tsv"
    with table.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            originals.append(row)
            if int(row["active_rotors"]) != 4:
                continue
            ds, k = row["dataset"], row["recording"]
            rig = rig_for(ds, k)
            eligible[rig] += 1
            cohort[ds, k] = row
    if sum(eligible.values()) != 580 or set(eligible) != RIGS.keys():
        raise ValueError("unexpected fixed-throttle rig census")
    details = []
    supplements = []
    parent_versions = {ds: row["source_parent_version"] for (ds, _), row in cohort.items()}
    sources = defaultdict(set)
    shard_requests = defaultdict(list)
    for slice_name in (*SLICES, "dregon-supplement"):
        for r in json.loads((root / slice_name / "records.json").read_text()):
            ds, rec, key = r["dataset"], r["recording"], r["key"]
            if r.get("eligibility") == "supplemental_steady_span":
                if (ds, rec) in cohort or parent_versions.get(ds) != r["parent_version"]:
                    raise ValueError(
                        f"wrong source release or supplemental eligibility: {ds}/{rec}"
                    )
                rr = r["rates_rps"]
                if rr and (
                    len(rr) != 4
                    or not np.all(np.isfinite(rr))
                    or min(rr) <= 0
                    or not r["start_s"] <= r["time_s"] <= r["end_s"]
                ):
                    raise ValueError(f"invalid supplemental rates: {ds}/{rec}")
                rig = rig_for(ds, rec)
                supplements.append(
                    {
                        **r,
                        "rig_id": rig,
                        "airframe": RIGS[rig],
                        "evidence_uri": f"{slice_name}/records.json",
                    }
                )
                continue
            hist = cohort[ds, rec]
            rig = rig_for(ds, rec)
            name = r["evidence_class"]
            rates = r["rates_rps"]
            unc = r.get("uncertainty_rps")
            group = (ds, rec)
            if (
                name not in ("corroborated", "provisional", "unresolved")
                or r["parent_version"] != hist["source_parent_version"]
                or key not in src["sources"][ds]
            ):
                raise ValueError((slice_name, ds, rec, key))
            if name == "corroborated" and (
                len(rates) != 4 or len(set(rates)) < 4 or unc is None or len(unc) != 4
            ):
                raise ValueError(f"unsupported four-rate row: {ds}/{key}")
            if rates and (len(rates) != 4 or not np.all(np.isfinite(rates)) or min(rates) <= 0):
                raise ValueError(f"invalid candidate rates: {ds}/{key}")
            if len(rates) and not float(r["start_s"]) <= float(r["time_s"]) <= float(r["end_s"]):
                raise ValueError(f"bad source time: {ds}/{key}")
            if (
                any(
                    x.get("evidence_class") == "corroborated"
                    and group == (x["dataset"], x["recording"])
                    for x in details
                )
                and name == "corroborated"
            ):
                raise ValueError("same original counted twice")
            sources[rig].add(group)
            z = {
                **r,
                "rig_id": rig,
                "airframe": RIGS[rig],
                "slice": slice_name,
                "evidence_uri": f"{slice_name}/records.json",
            }
            details.append(z)
            shard_requests[src["sources"][ds][key]].append(z)
    for part, rs in shard_requests.items():
        bykey = defaultdict(list)
        for r in rs:
            bykey[r["dataset"], r["key"]].append(r)
        with gzip.open(old / "tracks" / part, "rt") as stream:
            for q in map(json.loads, stream):
                for r in bykey.get((q["dataset"], q["key"]), ()):
                    if q["group_id"] != f"{r['dataset']}/{r['recording']}":
                        raise ValueError("wrong microphone/recording binding")
                    if not r["rates_rps"]:
                        continue
                    t = float(r["time_s"]) - q["audio_t_start_s"]
                    v = q["track"]
                    i = int(np.argmin(abs(np.array(v["times_s"]) - t)))
                    y = np.asarray(v["rates_rps"][i], float)
                    y = np.sort(y[np.isfinite(y)])
                    r["c7_comparison"] = {
                        "time_s": float(q["audio_t_start_s"] + v["times_s"][i]),
                        "rates_rps": y.tolist(),
                        "all_four_agree_0p65": bool(
                            len(y) == 4 and np.max(abs(y - np.sort(r["rates_rps"]))) <= 0.65
                        ),
                        "note": "context only; not independent if used to propose the interval or rates",
                    }
    if set(sources) != RIGS.keys():
        raise ValueError(f"missing rig: {RIGS.keys() - set(sources)}")
    entries = []
    covered = {k: set() for k in RIGS}
    candidates = {k: set() for k in RIGS}
    for q in details:
        r = q["rig_id"]
        s = (q["dataset"], q["recording"])
        v = q["rates_rps"]
        u = q.get("uncertainty_rps") or []
        pairs = sorted(zip(v, u if len(u) == 4 else [None] * len(v), strict=True))
        e = q["evidence_class"]
        if v:
            candidates[r].add(s)
        if e == "corroborated":
            covered[r].add(s)
        entries.append(
            {
                **q,
                "supported_span_s": float(q["end_s"]) - float(q["start_s"]) if v else "",
                **{f"rank_{n + 1}_rev_s": a for n, (a, b) in enumerate(pairs)},
                **{f"rank_{n + 1}_tol_rev_s": b for n, (a, b) in enumerate(pairs)},
                "c7_ref_all4_within_0p65": q.get("c7_comparison", {}).get(
                    "all_four_agree_0p65", ""
                ),
            }
        )
    entries.sort(key=lambda r: (r["rig_id"], r["recording"], r.get("time_s") or 0))
    fields = [
        "rig_id",
        "airframe",
        "dataset",
        "recording",
        "key",
        "parent_version",
        "start_s",
        "end_s",
        "time_s",
        "supported_span_s",
        "evidence_class",
        *[f"rank_{n}_rev_s" for n in range(1, 5)],
        *[f"rank_{n}_tol_rev_s" for n in range(1, 5)],
        "c7_ref_all4_within_0p65",
        "evidence",
        "evidence_uri",
    ]
    write_table(root / "all_evidence.tsv", entries, fields)
    write_table(
        root / "supplemental.tsv",
        [
            {**r, **{f"rank_{i}_rev_s": v for i, v in enumerate(sorted(r["rates_rps"]), 1)}}
            for r in supplements
        ],
        fields,
    )
    write_table(
        root / "corroborated.tsv",
        [r for r in entries if r["evidence_class"] == "corroborated"],
        fields,
    )
    tested = {r: groups.copy() for r, groups in sources.items()}
    das_failed = set()
    das_summary = json.loads((root / "das/summary.json").read_text())["rigs"]
    for rig, model in (("f330", "DJI F330"), ("f450", "DJI F450")):
        groups = {("DroneAudioSet", key) for key in das_summary[model]["without_corroboration"]}
        if not groups.isdisjoint(covered[rig]) or not groups.issubset(cohort):
            raise ValueError(f"invalid DAS noncorroborated group: {model}")
        tested[rig].update(groups)
        das_failed.update(groups)
        if len(tested[rig]) != das_summary[model]["tested_takes"]:
            raise ValueError(f"DAS tested count mismatch: {model}")
    summary = [
        {
            "rig_id": r,
            "airframe": RIGS[r],
            "eligible_four_motor_originals": eligible[r],
            "target": min(3, eligible[r]),
            "tested_originals": len(tested[r]),
            "originals_with_detailed_rows": len(sources[r]),
            "with_four_candidates": len(candidates[r]),
            "corroborated_originals": len(covered[r]),
            "attainable_target_met": len(covered[r]) >= min(3, eligible[r]),
        }
        for r in RIGS
    ]
    write_table(root / "rigs.tsv", summary, summary[0].keys())
    by_recording = {(r["dataset"], r["recording"]): r for r in entries}
    full = []
    for original in originals:
        group = (original["dataset"], original["recording"])
        r = by_recording.get(group, {})
        full.append(
            {
                **{
                    k: original[k]
                    for k in (
                        "dataset",
                        "recording",
                        "source_key",
                        "source_parent_version",
                        "active_rotors",
                        "native_s",
                        "active_s",
                        "coverage_status",
                        "all_measured_s",
                        "all_supported_s",
                        "all_including_interpolation_s",
                        "anchor_agreement",
                    )
                },
                "panel_interval_evidence": r.get(
                    "evidence_class", "tested_no_four" if group in das_failed else "not_listed"
                ),
                "panel_start_s": r.get("start_s", ""),
                "panel_end_s": r.get("end_s", ""),
                "panel_evidence_uri": r.get(
                    "evidence_uri", "das/summary.json" if group in das_failed else ""
                ),
            }
        )
    write_table(root / "originals.tsv", full, full[0].keys())
    write_table(
        root / "partial_originals.tsv",
        [r for r in full if r["coverage_status"] == "partial"],
        full[0].keys(),
    )
    write_json(
        root / "panel.json",
        {
            "units": "rev/s",
            "counting_unit": "separate original recording per rig; interval support, not whole-record validation",
            "baseline": src["release"],
            "rigs": summary,
            "records": details,
            "supplemental_variable_or_unclassified_recordings": supplements,
        },
    )
    print(json.dumps(summary, indent=2))


# Rare one-take rigs ---------------------------------------------------------
# Bands are for discovery, in acoustic blade passages/s; not speed priors.
SOURCES: dict[str, tuple[str, int | None, tuple[int, int], int]] = {
    "Maverick__4": ("SPCUP Maverick YH-19HW", 33, (40, 520), 4500),
    "NSS_Chellamma__task_audio": ("NSS Chellamma", 17, (180, 1250), 6800),
    "external/flight/m3_hover/Ed_M3_10_H00_Y_C_nw/ev1": (
        "Salford DJI Matrice 300 RTK",
        11,
        (55, 350),
        5200,
    ),
    "raw/noises-test-drones/n121": ("3DR IRIS", 33, (100, 460), 3500),
    "motor_Motor1_50": ("DREGON single-rotor control", 29, (40, 600), 5200),
    "motor_Motor2_50": ("DREGON single-rotor control", 24, (40, 600), 5200),
    "AGH__ego-noise__single_rotors__1": ("AGH single-rotor control", 13, (120, 650), 6600),
}
SUPPLEMENTAL = {
    **{f"Maverick__{i}": "SPCUP19-frames" for i in (2, 3, 5, 6)},
    "external/flight/m3_hover/Ed_M3_10_H00_N_C_nw/ev1": "Salford-DroneNoise-frames",
    **{
        f"external/flight/m3_flyover/Ed_M3_10_F15_N_E_dw/ev{i}": "Salford-DroneNoise-frames"
        for i in (1, 2, 3)
    },
    "raw/noises-test-drones/n122": "zenodo_drone_noises",
}
for k in SUPPLEMENTAL:
    reference = next(
        x for x in SOURCES if k.split("/")[0].split("__")[0] == x.split("/")[0].split("__")[0]
    )
    rig, _, band, cap = SOURCES[reference]
    SOURCES[k] = (rig, None, band, cap)
ACTIVITY = {
    "NSS_Chellamma__task_audio": (4, 164),
    "motor_Motor1_50": (5, 29),
    "motor_Motor2_50": (3, 13),
}


def load_source(plan_path, key):
    from multiscale_corpus import native_pcm, open_plan, plan_part

    from data_processing.recording_annotations.scan import RemoteRanges, ShardOpener, scan_sample
    from data_processing.streams import open_repository

    plan = open_plan(plan_path)
    repo = open_repository()
    if key in SUPPLEMENTAL:
        from data_processing.recording_annotations.storage import open_release

        dataset = SUPPLEMENTAL[key]
        parent = plan["parents"][dataset]
        version = parent["version"]
        idx = open_release(version=RELEASE, repo=repo).index(dataset, version)
        loc, info = idx.locate(key)
        rec = idx.record(key, windows=False)
        if loc is None or rec is None or rec["provenance_kind"] != "recording":
            raise ValueError(f"no supplemental original row for {dataset}/{key}")
        digest, size, _ = idx.parent_shards()[loc.shard]
        row = {
            "dataset": dataset,
            "key": key,
            "recording": key,
            "parent_version": version,
            "layout": info["layout"],
            "shard": loc.shard,
            "shard_sha256": digest,
            "shard_bytes": size,
            "fields": {name: [loc.offset + off, n] for name, off, n in loc.fields},
            "channels": None,
            "role": "wav" if dataset == "zenodo_drone_noises" else "audio",
            "blades": 2,
            "blade_count_basis": rec.get("blade_count_basis") or "acquisition_figure",
            "speed_regime": rec["speed_regime"],
            "eligibility": "supplemental_steady_span",
            "baseline": {"accepted_points": []},
        }
    else:
        (row,) = [
            r for r in plan_part(plan_path, plan["parts"][SOURCES[key][1]]) if r["key"] == key
        ]
        parent = plan["parents"][row["dataset"]]
        row.update(speed_regime="constant", eligibility="fixed_acquisition_panel")
    opener = ShardOpener(
        [
            "/gpfs/scratch/acw592/hns-uni-publish-20261126/dload-cache",
            "/gpfs/scratch/acw592/hns-uni-publish-20261126/releaseops/r2-mirror",
        ],
        remote=RemoteRanges.from_repository(repo),
    )
    shard = opener.open(row["shard_sha256"], row["shard_bytes"])
    try:
        scan = scan_sample(
            shard,
            row["shard"],
            key,
            row["fields"],
            dataset=row["dataset"],
            version=row["parent_version"],
            layout=row["layout"],
            fields_map=parent["fields_map"],
        )
        ref = scan.audio_refs()[row["role"]]
        assert ref.rate_hz is not None
        fs = int(ref.rate_hz)
        channels = row["channels"] or list(range(ref.n_channels))
        pcm = native_pcm(shard, ref, channels)
    finally:
        shard.close()
    if pcm.shape != (len(channels), ref.n_time):
        raise ValueError(f"incomplete native PCM {pcm.shape} vs {ref.n_time} samples")
    print(f"{key}: {fs} Hz, {pcm.shape}, {row['blades']} blades; packed {shard.source}", flush=True)
    metadata = {
        k: row[k]
        for k in (
            "dataset",
            "parent_version",
            "key",
            "recording",
            "blades",
            "role",
            "blade_count_basis",
            "shard_sha256",
            "eligibility",
            "speed_regime",
        )
    }
    metadata.update(
        native_t0_s=ref.t_start_s,
        fs_hz=fs,
        channels=channels,
        prior_points=row["baseline"]["accepted_points"],
        packed_read=shard.source,
    )
    return pcm, fs, metadata


@lru_cache(maxsize=12)
def taper(n):
    from scipy.signal import windows

    return windows.hann(n, sym=False).astype("float32")


def fft_prominence(x, fs, cap):
    from scipy import fft

    n = x.shape[-1]
    n_fft = cast(int, fft.next_fast_len(4 * n, real=True))
    df = fs / n_fft
    size = min(int(cap / df) + 1, n_fft // 2 + 1)
    power = abs(cast(np.ndarray, fft.rfft(x * taper(n), n_fft, axis=-1))[..., :size]) ** 2
    db = 10 * np.log10(np.maximum(power, np.finfo("float32").tiny))
    # Estimate continuum in 14 Hz cells; 20th percentile avoids tones that
    # occupy a number of bins. Interpolate between cells, not the line power.
    block = max(5, round(14 / df))
    nblock = size // block
    floor = np.quantile(db[:, : nblock * block].reshape(len(x), nblock, block), 0.35, axis=-1)
    centers = np.arange(nblock) * block + (block - 1) / 2
    ix = np.arange(size)
    return df, db - np.stack([np.interp(ix, centers, z) for z in floor]).astype("float32")


def peaks(df, db, seconds, cap_db=46):
    from scipy import signal

    # Peak width is recorded separately. Fourier oversampling interpolates
    # peak locations but does not create independent observations.
    ix, pr = signal.find_peaks(
        db, distance=max(2, int(0.85 / (seconds * df))), prominence=5, height=11
    )
    keep = ix * df >= 19
    ix = ix[keep]
    if not len(ix):
        return np.empty((0, 4))
    a, b, c = db[ix - 1], db[ix], db[ix + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.clip(np.nan_to_num(0.5 * (a - c) / (a + c - 2 * b)), -0.5, 0.5)
    with np.errstate(invalid="ignore"):
        width = signal.peak_widths(db, ix, rel_height=0.5)[0] * df
    return np.stack(
        ((ix + delta) * df, np.minimum(b, cap_db), pr["prominences"][keep], width), axis=-1
    )


def order_lines(rate, channel_peaks, blade_count, seconds, cap, others=(), near=0.38, order_max=24):
    """Return nearest isolated observations and acoustic score by shaft order."""
    orders = np.arange(1, min(order_max, int(cap / rate)) + 1)
    hz = orders * rate
    tolerance = np.maximum(0.8 / seconds, near * orders)
    if len(others):
        for other in others:
            other_hz = np.round(hz / other) * other
            distance = abs(hz - other_hz)
            tolerance = np.minimum(tolerance, np.maximum(0, 0.5 * distance - 0.4 / seconds))
    records = []
    for i, pk in enumerate(channel_peaks):
        if not len(pk):
            continue
        j = np.searchsorted(pk[:, 0], hz).clip(0, len(pk) - 1)
        prev = (j - 1).clip(0)
        j = np.where(abs(pk[prev, 0] - hz) < abs(pk[j, 0] - hz), prev, j)
        hit = (
            (abs(pk[j, 0] - hz) <= tolerance)
            & (pk[j, 1] >= 12)
            & (pk[j, 3] <= np.maximum(3 / seconds, 1.2 * orders))
        )
        for k, q in zip(orders[hit], pk[j[hit]], strict=True):
            f, db, prom, width = map(float, q)
            records.append(
                [int(k), i, round(f, 5), round(db, 2), round(f / k - rate, 5), round(width, 3)]
            )
    return records


def ranked_bpf(df, db, seconds, band, cap, orders=None, count=16):
    """BPF periodogram sieve, tolerant of dead orders and unsynced mics."""
    from scipy import ndimage, signal

    grid = np.arange(*cast("tuple[float, float]", band), 0.10)
    perp = min(16, int(cap / band[0]))
    j = np.arange(1, perp + 1) if orders is None else np.array(orders)
    ix = np.rint(j[:, None] * grid / df).astype(int)
    inside = ix < db.shape[-1]
    # Order-independent FFT resolution plus a narrow speed tolerance.
    scores = []
    for k, idx, ok in zip(j, ix, inside, strict=True):
        radius = int(round(max(0.65 / seconds, 0.13 * k) / df))
        evidence = ndimage.maximum_filter1d(db, size=2 * radius + 1, axis=-1)
        channels = np.where(ok, evidence[:, np.minimum(idx, db.shape[-1] - 1)], 0)
        power = 0.55 * channels.max(axis=0) + 0.45 * channels.mean(axis=0)
        scores.append(np.clip(power - 9, 0, 31) / (1 + 0.015 * (k - 1) ** 2))
    ranked = np.sort(np.array(scores), axis=0)
    acc = ranked[-6:].sum(axis=0) + ranked[-1] * 0.1
    ids, _ = signal.find_peaks(acc, distance=6)
    ids = ids[np.argsort(acc[ids])[-count:][::-1]]
    return [(float(grid[i]), float(acc[i])) for i in ids]


def round_peaks(pk, count):
    ids = np.argsort(pk[:, 1])[-count:][::-1]
    return pk[ids].round(3).tolist()


def scan_window(pcm, fs, lo, hi, band, cap, blades, channels="all"):
    ia, ib = round(fs * lo), round(fs * hi)
    x = pcm[:, ia:ib]
    seconds = (ib - ia) / fs
    df, prominence = fft_prominence(x, fs, cap)
    pks = [peaks(df, d, seconds) for d in prominence]
    ranked = ranked_bpf(df, prominence, seconds, band, cap)
    cand = []
    for bpf, score in ranked:
        rate = bpf / blades
        lines = order_lines(rate, pks, blades, seconds, cap)
        distinct = {k for k, *_ in lines}
        cand.append(
            {
                "rate": round(rate, 4),
                "score": round(score, 2),
                "bpf_orders": sorted(k // blades for k in distinct if not k % blades),
                "other_orders": sorted(k for k in distinct if k % blades),
                "first_mic_per_order": [
                    max((row for row in lines if row[0] == k), key=lambda row: row[3])
                    for k in sorted(distinct)
                ],
            }
        )
    row = dict(
        lo=lo,
        hi=hi,
        seconds=seconds,
        df_hz=df,
        candidates=cand,
        peaks_per_mic=[round_peaks(pk, 35 if channels == "all" else 16) for pk in pks],
    )
    return row


def classic(pcm, fs, lo, hi, cap, expected):
    from experiments.static_rig.spectra import Params, rotor_speeds, spectrum

    p = Params(f_max_hz=min(cap, 3000), kde_step=0.005, hi_rev_s=450)
    a = pcm[:, round(lo * fs) : round(hi * fs)]
    ans = rotor_speeds(spectrum(a - a.mean(axis=-1, keepdims=True), fs, p), expected, p)
    weak = sorted(ans["weak_candidates"], key=lambda w: -w["h_db"])[:16]
    return {
        "lo": lo,
        "hi": hi,
        "comb": ans["comb"],
        "rotors": ans["rotors"],
        "weak_candidates": weak,
    }


def independent_order_folds(blades):
    # Split blade-pass series across folds, including non-blade orders in
    # both. In particular, parity on shaft order would starve the odd fold
    # of all blade orders on a two-bladed airframe.
    return [{k for k in range(1, 33) if (k - 1) // blades % 2 == fold} for fold in (0, 1)]


def fold_lines(rate, pks, blades, seconds, cap, others, orders, near):
    lines = order_lines(rate, pks, blades, seconds, cap, others, near=near, order_max=32)
    best = {}
    for line in lines:
        if line[0] in orders and (line[0] not in best or line[3] > best[line[0]][3]):
            best[line[0]] = line
    return list(best.values())


def fit_fold(seed, pks, blades, seconds, cap, others, orders, radius):
    # One nearest independent frequency per order, regardless of mic count.
    # Seeds delimit search neighborhoods; observed orders fit their locations.
    grid = np.linspace(seed - radius, seed + radius, max(5, int(radius / 0.025) * 2 + 1))
    best_score, rate = -np.inf, seed
    for r in grid:
        lines = fold_lines(r, pks, blades, seconds, cap, others, orders, 0.19)
        if not lines:
            continue
        weights = np.array([min(20, d - 10) for _, _, _, d, _, _ in lines])
        errors = np.array([e for _, _, _, _, e, _ in lines])
        score = (weights * np.exp(-0.5 * (errors / 0.17) ** 2)).sum()
        if score > best_score:
            best_score, rate = score, r + np.average(errors, weights=weights)
    return float(rate), fold_lines(rate, pks, blades, seconds, cap, others, orders, 0.25)


def rival_models(train, held, carriers, blade_count):
    # Test 1 carrier + integer BPF harmonics OR one common fixed sideband
    # offset (h*f_c + delta). Fit delta on training lines, predict different
    # orders on held PCM. Arbitrary order-scaled offsets are not AM.
    a = np.array([x[2] for x in train])
    b = np.array([x[2] for x in held])
    if not len(a) or not len(b):
        return []
    out = []
    for r in carriers:
        for spacing in (r, blade_count * r):
            residual = (a + spacing / 2) % spacing - spacing / 2
            for delta in (0.0, float(np.median(residual))):
                error = (b - delta + spacing / 2) % spacing - spacing / 2
                out.append([r, spacing, delta, float(np.sqrt(np.mean(error**2)))])
    return sorted(out, key=lambda x: x[-1])[:3]


def verify_case(pcm, fs, meta, specification):
    cap = SOURCES[meta["key"]][3]
    blades = meta["blades"]
    lo, hi = specification["span"]
    seeds = np.sort(specification["seeds"])
    radius = specification.get("radius", 0.65)
    if not (0 <= lo < hi <= pcm.shape[-1] / fs):
        raise ValueError(f"verification span outside native PCM: {lo}, {hi}")
    # Contiguous non-overlapping time halves; independent microphone views if
    # available. In a one-channel take, both temporal & harmonic separation
    # apply to the raw observations; no trajectories are filled between them.
    dt = (hi - lo) / 2
    mics = list(range(len(pcm)))
    chan_views = [mics[::2], mics[1::2] or mics[:1]]
    views = []
    for j in (0, 1):
        a, b = lo + j * dt, lo + (j + 1) * dt
        df, db = fft_prominence(pcm[chan_views[j], round(a * fs) : round(b * fs)], fs, cap)
        views.append([peaks(df, row, dt) for row in db])
    orders = independent_order_folds(blades)
    # Two repeats on the *same* time/mic split, exchanging harmonic bands.
    # The resulting fits are diagnostics, not independent ground truth.
    folds = []
    for q in (0, 1):
        fitted = []
        for i, seed in enumerate(seeds):
            other = np.delete(seeds, i)
            obs = []
            for j in (0, 1):
                fitted_rate, lines = fit_fold(
                    seed, views[j], blades, dt, cap, other, orders[q ^ j], radius
                )
                for line in lines:
                    line[1] = chan_views[j][line[1]]
                obs.append((fitted_rate, lines))
            fitted.append(obs)
        report = []
        for i, obs in enumerate(fitted):
            r0, lines0 = obs[0]
            r1, lines1 = obs[1]
            locked = fold_lines(
                r0, views[1], blades, dt, cap, np.delete(seeds, i), orders[q ^ 1], 0.38
            )
            for line in locked:
                line[1] = chan_views[1][line[1]]
            fixed_error = [line[2] / line[0] - r0 for line in lines1]
            rivals = set(s for s in seeds if abs(s - r0) > radius)
            rivals.update(specification.get("other_carriers", ()))
            comparisons = rival_models(lines0, lines1, sorted(rivals), blades)
            report.append(
                dict(
                    train_rate=r0,
                    held_rate=r1,
                    rate_delta=r1 - r0,
                    discovery_lines=lines0,
                    held_lines=lines1,
                    held_error_rps=fixed_error,
                    held_locked_lines=locked,
                    single_carrier_am_best=comparisons,
                    algebraic_subdivision=np.gcd.reduce(
                        [line[0] for _, ls in obs for line in ls]
                    ).item()
                    if lines0 or lines1
                    else None,
                )
            )
        folds.append(report)
    return dict(
        lo=lo,
        hi=hi,
        label=specification.get("label"),
        seeds=seeds.tolist(),
        folds=folds,
        view_channels=chan_views,
        max_refine_rps=radius,
    )


def fractional_orders(rate, multipliers, pks, seconds, min_db=13, strongest=False):
    """One independently interpolated peak per order, with all mic votes."""
    out = []
    for order in multipliers:
        hits = []
        for ch, pk in enumerate(pks):
            if not len(pk):
                continue
            width = max(0.70 / seconds, 0.29 * order)
            if strongest:
                a, b = np.searchsorted(pk[:, 0], [rate * order - width, rate * order + width])
                if a == b:
                    continue
                j = a + int(np.argmax(pk[a:b, 1]))
            else:
                i = int(np.searchsorted(pk[:, 0], rate * order))
                j = min(
                    range(max(0, i - 2), min(len(pk), i + 2)),
                    key=lambda k: abs(pk[k, 0] - rate * order),
                )
            f, d, _, w = pk[j]
            if abs(f - rate * order) <= width and d >= min_db:
                hits.append([ch, float(f), float(d), float(f / order - rate), float(w)])
        if hits:
            out.append([float(order), hits])
    return out


def strong_low_lines(rate, ks, peaks_per_channel, mic_ids, rivals, *, min_db, radius):
    strongest = []
    for k in ks:
        f = k * rate
        width = k * radius
        for other in rivals:
            nearest = max(1, round(f / other)) * other
            width = min(width, max(0.0, 0.5 * abs(nearest - f) - 0.27))
        hits = []
        for i, pk in zip(mic_ids, peaks_per_channel, strict=True):
            a, b = np.searchsorted(pk[:, 0], [f - width, f + width])
            if a < b:
                hz, db, prominence, bw = pk[a + int(np.argmax(pk[a:b, 1]))]
                if db >= min_db:
                    hits.append(
                        [
                            int(k),
                            i,
                            float(hz),
                            float(db),
                            float(hz / k - rate),
                            float(bw),
                            float(prominence),
                        ]
                    )
        if hits:
            strongest.append(max(hits, key=lambda h: h[3]))
    return strongest


def low_physical_case(pcm, fs, meta, spec):
    """Use low shaft orders even when they have broadened from speed drift."""
    seeds = np.sort(spec["seeds"])
    lo, hi = spec["span"]
    dt = 0.5 * (hi - lo)
    ids = [list(range(q, len(pcm), 2)) or [0] for q in (0, 1)]
    views = []
    all_peaks = []
    for j in (0, 1):
        a, b = lo + j * dt, lo + (j + 1) * dt
        df, db = fft_prominence(pcm[:, round(a * fs) : round(b * fs)], fs, 1850)
        all_peaks.append([peaks(df, d, dt) for d in db])
        views.append([all_peaks[j][c] for c in ids[j]])
    # For 2-blade rigs use odd versus even, physically identifying k=1.
    # For the AGH control use the same disjoint orders, not any expected pitch.
    ka = (1, 3, 5, 7, 9)
    kb = (2, 4, 6, 8, 10)
    min_db = 17 if meta["dataset"] in ("zenodo_drone_noises", "DREGON-frames") else 14
    out = []
    for kf in (0, 1):
        result = []
        for i, s in enumerate(seeds):
            other = np.delete(seeds, i)
            min_sep = np.min(abs(other - s), initial=10.0)
            rad = min(0.65, 0.46 * min_sep)
            orders0, orders1 = (ka, kb) if kf == 0 else (kb, ka)
            train = strong_low_lines(s, orders0, views[0], ids[0], other, min_db=min_db, radius=rad)
            r0 = float(s + np.median([line[4] for line in train])) if train else None
            held = (
                strong_low_lines(r0, orders1, views[1], ids[1], other, min_db=min_db, radius=rad)
                if r0 is not None
                else []
            )
            r1 = (
                float(r0 + np.median([line[4] for line in held]))
                if held and r0 is not None
                else None
            )
            # Check odd orders which a genuine half-rate shaft would add.
            sub = strong_low_lines(
                s / 2,
                (1, 3, 5, 7),
                all_peaks[1],
                list(range(len(pcm))),
                seeds,
                min_db=min_db,
                radius=0.45,
            )
            result.append(
                dict(
                    seed_rps=float(s),
                    train_rate=r0,
                    held_rate=r1,
                    train_lines=train,
                    held_lines=held,
                    half_rate_added_lines=sub,
                    rivals=rival_models(train, held, other, meta["blades"]),
                )
            )
        out.append(result)
    return dict(lo=lo, hi=hi, seeds=seeds.tolist(), label=spec.get("label"), views=ids, folds=out)


def gear_search(pcm, fs, meta, specifications: list[dict[str, Any]] | None):
    """Test the observed 7.11 motor-side/propeller frequency mapping.

    The ratio is an acoustic hypothesis, not an externally verified
    tooth count. Fit only low propeller orders; validate on disjoint high
    frequencies and independent neighboring PCM (each direction).
    """
    from scipy import ndimage, signal

    g = 7.111  # discovery from Maverick__4, adjacent validation elsewhere
    rates = np.arange(26.0, 61.0, 0.04)
    n = pcm.shape[-1]
    cap = min(1650, SOURCES[meta["key"]][3])
    if specifications is None:
        specifications = [
            dict(span=(lo, lo + 1.6), seeds=None) for lo in np.arange(0, n / fs - 1.6, 0.8)
        ]
    out = []
    for spec in specifications:
        lo, hi = spec["span"]
        dt = (hi - lo) / 2
        chirps = []
        pks = []
        for j in (0, 1):
            samples = pcm[:, round((lo + j * dt) * fs) : round((lo + (j + 1) * dt) * fs)]
            df, db = fft_prominence(samples, fs, cap)
            pks.append([peaks(df, row, dt) for row in db])
            chirps.append((df, db))
        folds = []
        for j in (0, 1):
            df, db = chirps[j]
            seeds = spec["seeds"]
            low_orders = (1, 2, 3, 4, 6)
            if seeds is None:
                ix = np.round(np.array(low_orders)[:, None] * rates / df).astype(int)
                energy = ndimage.maximum_filter1d(db, 3, axis=-1)[:, ix]
                scores = np.clip(energy.max(axis=0) - 10, 0, 20)
                salience = scores.sum(axis=0) + scores[1]
                peaks_i, _ = signal.find_peaks(salience, distance=14)
                seeds = rates[peaks_i[np.argsort(salience[peaks_i])[-16:][::-1]]]
            estimates = []
            for seed in seeds:
                other = [p for p in seeds if abs(p - seed) >= 0.62]
                low = strong_low_lines(
                    seed, low_orders, pks[j], list(range(len(pcm))), other, min_db=13, radius=0.34
                )
                if not low:
                    continue
                # Low-order spectrum can have unrelated sources at high
                # multiples. Give the physical shaft and BPF priority.
                direct = [x[2] / x[0] for x in low if x[0] <= 2]
                r = float(np.median(direct or [x[2] / x[0] for x in low]))
                mult = (g, 2 * g, 3 * g, g + 1, g - 1, 2 * g + 1, 2 * g - 1)
                held = fractional_orders(r, mult, pks[j ^ 1], dt, strongest=True)
                present = [max(hits, key=lambda h: h[2]) for order, hits in held if order == g]
                estimates.append(
                    dict(
                        propeller_rate_rps=r,
                        seed_rps=float(seed),
                        discovery_low=low,
                        held_gear_lines=held,
                        primary_gear_hz=present[0][1] if present else None,
                        primary_gear_error_rps=present[0][3] if present else None,
                        held_integer_order_alternatives=fractional_orders(
                            r, (6, 7, 8, 14, 21), pks[j ^ 1], dt, strongest=True
                        ),
                    )
                )
            folds.append(estimates)
        out.append(dict(lo=lo, hi=hi, gear_ratio_hypothesis=g, folds=folds))
    return out


def low_nss_search(pcm, fs, meta):
    """The racing take concentrates power in shaft orders 1–3, not high
    BPF multiples. Find k1/k2 or k3 in real subwindows, predict the other."""
    windows = []
    for seconds in (0.55, 0.9, 1.4):
        dt = seconds / 2
        for lo in np.arange(0.1, pcm.shape[-1] / fs - seconds - 0.1, dt):
            views = []
            for j in (0, 1):
                a, b = lo + j * dt, lo + (j + 1) * dt
                df, db = fft_prominence(pcm[:, round(a * fs) : round(b * fs)], fs, 1850)
                views.append([peaks(df, x, dt) for x in db])
            folds = []
            for j in (0, 1):
                p = views[j][0]
                learn, test = (3,), (1, 2, 4, 6)
                if j:
                    learn, test = (1, 2), (3, 4, 6)
                seeds = np.unique(
                    np.concatenate(
                        [
                            p[(p[:, 0] / k >= 146) & (p[:, 0] / k <= 205) & (p[:, 1] >= 14), 0] / k
                            for k in learn
                        ]
                    )
                )
                candidates = []
                for r in seeds:
                    train = fractional_orders(r, learn, views[j], dt, min_db=14)
                    held = fractional_orders(r, test, views[j ^ 1], dt, min_db=13)
                    if j and len(train) < 2:
                        continue
                    if not held:
                        continue
                    candidates.append(
                        dict(
                            rate_rps=float(r),
                            train=train,
                            held=held,
                            held_max_error_rps=max(abs(h[3]) for _, hits in held for h in hits),
                        )
                    )
                folds.append(candidates)
            windows.append(dict(lo=float(lo), hi=float(lo + seconds), folds=folds))
    return windows


def bpf_path(score):
    """First-order ridge in a 1-Hz grid; never interpreted as observations."""
    width = 12
    shifts = np.arange(-width, width + 1)
    cost = 0.14 * abs(shifts) + 0.026 * shifts**2
    trace = np.zeros(score.shape, dtype=np.int8)
    state = score[0].copy()
    for j in range(1, len(score)):
        beam = (
            np.lib.stride_tricks.sliding_window_view(
                np.pad(state, width, constant_values=-np.inf), 2 * width + 1
            )
            - cost
        )
        k = beam.argmax(axis=1)
        trace[j] = shifts[k]
        state = score[j] + beam[np.arange(len(state)), k]
    at = state.argmax()
    path = np.empty(len(score), dtype=np.int16)
    for j in range(len(score) - 1, -1, -1):
        path[j] = at
        at += trace[j, at]
    return path


def measure_bpf_orders(pk_rows, paths, q):
    """Extract exclusive strong peaks near k*BPF and same-width shifted controls."""
    held = []
    for i, f0 in enumerate(paths):
        real = []
        null = []
        for j, pk in enumerate(pk_rows):
            center = q * f0[j]
            w = q * 1.95  # .65 rev/s shaft with 3 blades
            width = max(w, 1.8)
            if len(paths) > 1:
                other = np.delete(paths[:, j], i)
                width = min(width, max(0.0, 0.5 * q * abs(other - f0[j]).min() - 1.05))
            matches = pk[(abs(pk[:, 0] - center) < width) & (pk[:, 1] >= 14)]
            if len(matches):
                obs = matches[matches[:, 1].argmax()]
                real.append(
                    [
                        j,
                        round(float(obs[0]), 4),
                        round(float(obs[1]), 2),
                        round(float((obs[0] - center) / (q * 3)), 4),
                    ]
                )
            null.append(
                [
                    bool(np.any((abs(pk[:, 0] - q * (f0[j] + off)) < w) & (pk[:, 1] >= 14)))
                    for off in (-22.0, -15.0, 15.0, 22.0)
                ]
            )
        n = len(pk_rows)
        halved = [
            sum((row[0] >= n // 2) == second for row in real) / (n - n // 2 if second else n // 2)
            for second in (False, True)
        ]
        held.append(
            dict(
                order_bpf=q,
                peak_fraction=len(real) / n,
                half_peak_fractions=halved,
                shifted_null_fraction=float(np.mean(null)),
                detections=real,
            )
        )
    return held


def coherent_bpf_check(x, fs, times, trajectory, start, stop):
    """Without fitting held orders, phase-deskew their predicted frequencies."""
    from scipy import fft

    a, b = round(start * fs), round(stop * fs)
    freq = np.interp(np.arange(a, b) / fs, times, trajectory)
    phase = (np.cumsum(freq) / fs * 2j * np.pi).astype(np.complex64)
    n = b - a
    checks = []
    for q in (2, 3, 4, 5):
        result = []
        z = x[a:b] * np.exp(-q * phase)
        for block in (z[: n // 2], z[n // 2 :]):
            nf = fft.next_fast_len(2 * len(block))
            zf = abs(cast(np.ndarray, fft.fft(block * taper(len(block)), n=nf))) ** 2
            f = fft.fftfreq(nf, 1 / fs)
            mask = abs(f) <= 1.95 * q
            ix = np.flatnonzero(mask)
            k = ix[zf[mask].argmax()]
            floor = float(np.median(zf[(abs(f) > max(19.0, 3 * q)) & (abs(f) < 65)]))
            result.append(
                [
                    round(float(f[k] / (q * 3)), 5),
                    round(10 * np.log10((float(zf[k]) + 1e-30) / (floor + 1e-30)), 3),
                ]
            )
        checks.append([q, result])
    return checks


def long_nss_bpf(pcm, fs):
    """Test four competing drifting BPF families on 4–12 s runs, mono only."""
    from scipy import ndimage

    if len(pcm) != 1:
        raise ValueError("NSS original is a single PCM channel")
    sec, hop = 0.32, 0.12
    times = np.arange(sec / 2, pcm.shape[-1] / fs - sec / 2, hop)
    grid = np.arange(430.0, 621.0)
    pk_rows, emission, dominant = [], [], []
    for t in times:
        a, b = round((t - sec / 2) * fs), round((t + sec / 2) * fs)
        df, db = fft_prominence(pcm[:, a:b], fs, 4100)
        pk = peaks(df, db[0], sec)
        pk_rows.append(pk)
        f0 = pk[(pk[:, 0] >= grid[0]) & (pk[:, 0] <= grid[-1])]
        dominant.append(float(f0[f0[:, 1].argmax(), 0]) if len(f0) else None)
        rows = []
        for q in range(1, 7):
            tol = max(2, int(round(q * 1.6 / df)))
            widened = ndimage.maximum_filter1d(db[0], size=2 * tol + 1)
            rows.append(np.clip(widened[np.rint(q * grid / df).astype(int)] - 10.0, 0.0, 25.0))
        emission.append(rows)
    e = np.asarray(emission, dtype=np.float32)
    cases = []
    for duration in (4.0, 6.0, 8.0, 10.0, 12.0):
        for lo in np.arange(4.0, 164 - duration + 0.01, 2.0):
            a, b = np.searchsorted(times, np.asarray([lo + sec / 2, lo + duration - sec / 2]))
            als = []
            # Either fit the strong BPF carrier and predict all upper
            # orders, or fit 2* and 3*BPF without looking at the carrier.
            for order in ((1,), (2, 3)):
                train = e[a:b, np.array(order) - 1].mean(axis=1)
                paths = []
                for _ in range(4):
                    pp = bpf_path(train)
                    paths.append(pp)
                    mask = abs(np.arange(len(grid))[None, :] - pp[:, None]) < 6
                    train[mask] = -22
                paths = grid[np.stack(paths)]
                observed = {q: measure_bpf_orders(pk_rows[a:b], paths, q) for q in range(1, 7)}
                families = []
                for i, v in enumerate(paths):
                    rows = [observed[q][i] for q in range(1, 7)]
                    independently_repeated = [
                        r["order_bpf"]
                        for r in rows
                        if r["order_bpf"] not in order
                        and min(r["half_peak_fractions"]) >= 0.25
                        and r["peak_fraction"] - r["shifted_null_fraction"] >= 0.20
                    ]
                    seen_train = min(observed[q][i]["peak_fraction"] for q in order)
                    spread = float(np.quantile(v, 0.9) - np.quantile(v, 0.1)) / 3
                    strong = (
                        spread <= 8
                        and seen_train >= 0.45
                        and len([q for q in independently_repeated if q > 1]) >= 2
                    )
                    families.append(
                        dict(
                            bpf_hz=v.tolist(),
                            median_rps=float(np.median(v)) / 3.0,
                            p90_p10_rps=spread,
                            train_order_fraction=seen_train,
                            held_orders=independently_repeated,
                            corroborated=bool(strong),
                            measured=rows,
                        )
                    )
                als.append(dict(train_bpf_orders=order, families=families))
            cases.append(
                dict(
                    start_s=float(lo),
                    end_s=float(lo + duration),
                    frame_times_s=times[a:b].tolist(),
                    folds=als,
                )
            )

    def rank(c):
        return max(sum(len(r["held_orders"]) for r in f["families"]) for f in c["folds"])

    for c in sorted(cases, key=rank, reverse=True)[:12]:
        for r in c["folds"][0]["families"]:
            r["coherent_held_snr"] = coherent_bpf_check(
                pcm[0], fs, c["frame_times_s"], r["bpf_hz"], c["start_s"], c["end_s"]
            )
    return dict(
        channels=1, frame_times_s=times.tolist(), frame_strongest_carrier_hz=dominant, cases=cases
    )


def rare_ridge_search(pcm, fs, meta):
    """Linear rate patches, fit on three short FFTs and validate on the other
    three, testing a disjoint set of orders. No gap filling or phase mixing."""
    from scipy import ndimage, signal

    key = meta["key"]
    blades = meta["blades"]
    _rig, _, band, cap = SOURCES[key]
    lo, hi = ACTIVITY.get(key, (0, pcm.shape[-1] / fs))
    if key == "NSS_Chellamma__task_audio":
        band = (390, 760)  # original report's strong ~540 Hz plus wide margins
    if key in ("raw/noises-test-drones/n121", "raw/noises-test-drones/n122"):
        band = (125, 250)
    shots = 6
    dt = 0.26
    rel = (np.arange(shots) - (shots - 1) / 2) * dt
    grid = np.arange(band[0] / blades, band[1] / blades, 0.12)
    slopes = np.arange(-21, 22, 1.5)
    kmax = min(32, int(cap / (band[1] / blades)))
    ks = np.arange(blades, kmax + 1, blades)
    rates = grid[None, None, :] + slopes[None, :, None] * rel[:, None, None]
    folds = independent_order_folds(blades)
    # Cache each independent spectral frame once for adjacent patch overlap.
    cache = {}
    rows = []
    for tick in range(int((hi - lo) / dt) - shots + 1):
        if tick % 3:
            continue
        center = lo + (tick + shots / 2) * dt
        for j in list(cache):
            if j < tick:
                del cache[j]
        for j in range(tick, tick + shots):
            if j not in cache:
                iup = [round((lo + v * dt) * fs) for v in (j, j + 1)]
                x = pcm[:, iup[0] : iup[1]]
                df, db = fft_prominence(x, fs, cap)
                w = ndimage.maximum_filter1d(db, 3, axis=-1)
                pks = [peaks(df, d, dt) for d in db]
                cache[j] = df, w, pks
        values = []
        for j in range(shots):
            df, db, _ = cache[tick + j]
            ix = np.rint(rates[j][None, ...] * ks[:, None, None] / df).astype(int)
            valid = (ix > 0) & (ix < db.shape[-1])
            e = db[:, ix.clip(0, db.shape[-1] - 1)]
            e = 0.65 * e.max(axis=0) + 0.35 * e.mean(axis=0)
            values.append(np.where(valid, np.clip(e - 10, 0, 25), 0))
        values = np.stack(values)
        patches = []
        for j in (0, 1):
            train_orders = [i for i, k in enumerate(ks) if k in folds[j]]
            score = values[j::2][:, train_orders].sum(axis=(0, 1))
            best = score.max(axis=0)
            ix, _ = signal.find_peaks(best, distance=8)
            ix = ix[np.argsort(best[ix])[-14:][::-1]]
            fitted = [(grid[k], slopes[score[:, k].argmax()], best[k]) for k in ix]
            group = []
            for rate, slope, score_db in fitted:
                observations = []
                for u, shift in enumerate(rel):
                    other = [
                        r + v * shift
                        for r, v, _ in fitted
                        if min(abs(r - rate), abs((r - rate) + (v - slope) * shift)) > 1.2
                        and abs(r - rate) < 25
                    ]
                    pks = cache[tick + u][2]
                    split = u % 2  # opposite time+order sets for even/odd branches
                    if len(pks) > 1:
                        mics = list(range(split, len(pks), 2))
                        pks = [pks[m] for m in mics]
                    else:
                        mics = [0]
                    lines = fold_lines(
                        rate + shift * slope, pks, blades, dt, cap, other, folds[split], 0.38
                    )
                    for line in lines:
                        line[1] = mics[line[1]]
                    observations.append(lines)
                group.append(
                    dict(
                        rate=round(cast(float, rate), 4),
                        slope=float(slope),
                        train_score=float(score_db),
                        observed_orders=observations,
                    )
                )
            patches.append(group)
        rows.append(dict(time_s=center, dt_s=dt, slice_offsets_s=rel.tolist(), candidates=patches))
    return rows


def spectrogram(pcm, fs, cap, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), constrained_layout=True)
    for ax, (sec, fmin, fmax, ch) in zip(
        axes,
        [
            (0.5, 20, min(1100, cap), 0),
            (0.75, 24, min(600, cap), len(pcm) - 1),
            (0.5, 650, min(2500, cap), 0),
            (0.5, 2400, cap, 0),
        ],
        strict=True,
    ):
        df = None
        xt = []
        hop = max(0.14, pcm.shape[-1] / fs / 900)
        times = np.arange(sec / 2, pcm.shape[-1] / fs - sec / 2, hop)
        for t in times:
            df, d = fft_prominence(
                pcm[ch : ch + 1, round((t - sec / 2) * fs) : round((t + sec / 2) * fs)], fs, cap
            )
            ix = np.arange(int(fmin / df), int(fmax / df), max(1, int(1 / df)))
            xt.append(d[0, ix])
        z = np.stack(xt).T
        assert df is not None
        ax.pcolormesh(
            times,
            ix * df,
            z,
            cmap="inferno",
            vmin=7,
            vmax=max(25, float(np.quantile(z, 0.995))),
            shading="nearest",
            rasterized=True,
        )
        ax.set_ylabel(f"ch {ch}, Hz")
    axes[-1].set_xlabel("Seconds on native role clock")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def explore(pcm, fs, meta, out):
    from multiscale_corpus import write_json  # compact canonical JSON, unlike the module helper

    key, blades = meta["key"], meta["blades"]
    rig, _, band, cap = SOURCES[key]
    duration = pcm.shape[-1] / fs
    lo, hi = ACTIVITY.get(key, (0, duration))
    hi = min(hi, duration)
    mid = 0.5 * (lo + hi)
    long_spans = [(lo, hi), (lo, mid), (mid, hi)]
    diagnostic: dict[str, Any] = dict(
        meta, rig=rig, active_estimate_s=[lo, hi], duration_s=duration
    )
    diagnostic["classical"] = [classic(pcm, fs, a, b, cap, 4) for a, b in long_spans]
    # Bound long-periodogram frequency-bin storage while retaining genuinely
    # long views; whole/half recording Welch above all use the full data.
    grids = [(a, b) for a, b in long_spans if b - a <= 44]
    scan_ranges = sorted(
        set(
            grids
            + [
                (a, a + width)
                for width, step in ((0.8, 0.8), (2, 1), (4, 2), (8, 4))
                for a in np.arange(lo, hi - width + 1e-7, step)
            ]
        )
    )
    diagnostic["windows"] = [scan_window(pcm, fs, a, b, band, cap, blades) for a, b in scan_ranges]
    if key == "NSS_Chellamma__task_audio":
        diagnostic["motor_muted"] = [
            scan_window(pcm, fs, a, b, band, cap, blades) for a, b in [(0, 3.7), (165.2, 167)]
        ]
    file = key.replace("/", "__") if key.startswith("external/") else key.split("/")[-1]
    write_json(out / f"{file}.json", diagnostic)
    spectrogram(pcm, fs, cap, out / f"{file}.png")


def cmd_rare(args):
    """Native-PCM diagnostics for the four one-take rigs in the shaft panel.

    Treat an acoustic blade-rate comb as a candidate, not a shaft count. The two
    order folds are disjoint and use separate FFT data for temporal validation.
    All microphone spectra are computed separately, with no phase alignment.
    """
    from multiscale_corpus import write_json  # compact canonical JSON, unlike the module helper

    args.out.mkdir(parents=True, exist_ok=True)
    specifications = json.loads(args.verification.read_text()) if args.verification else None
    for key in args.keys:
        pcm, fs, meta = load_source(args.plan, key)
        rig = SOURCES[key][0]
        file = key.replace("/", "__") if key.startswith("external/") else key.split("/")[-1]
        lineage = dict(meta, rig=rig, duration_s=pcm.shape[-1] / fs)
        if args.ridge_search:
            write_json(
                args.out / f"{file}.json", dict(lineage, patches=rare_ridge_search(pcm, fs, meta))
            )
        elif args.gear_search:
            spans = specifications.get(key) if specifications else None
            write_json(
                args.out / f"{file}.json", dict(lineage, windows=gear_search(pcm, fs, meta, spans))
            )
        elif args.nss_low_orders:
            write_json(
                args.out / f"{file}.json", dict(lineage, windows=low_nss_search(pcm, fs, meta))
            )
        elif args.nss_long_bpf:
            write_json(args.out / f"{file}.json", dict(lineage, long_bpf=long_nss_bpf(pcm, fs)))
        elif args.physical_low_orders:
            assert specifications is not None
            cases = [low_physical_case(pcm, fs, meta, row) for row in specifications[key]]
            write_json(args.out / f"{file}.json", dict(lineage, cases=cases))
        elif specifications is None:
            explore(pcm, fs, meta, args.out)
        else:
            ans = dict(
                lineage, cases=[verify_case(pcm, fs, meta, row) for row in specifications[key]]
            )
            write_json(args.out / f"{file}.json", ans)
        print(f"{key}: published diagnostics to {args.out}", flush=True)


# CLI ------------------------------------------------------------------------


def screens_arg(p):
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subs = parser.add_subparsers(dest="cmd", required=True)

    def command(name, func, doc=None, help=None):
        doc = doc or func.__doc__
        sub = subs.add_parser(name, help=help or doc.splitlines()[0], description=doc)
        sub.set_defaults(func=func)
        return sub

    p = command("avq", cmd_avq)
    p.add_argument("guides", type=Path)
    p.add_argument("out", type=Path)
    p = command("bench", cmd_bench)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--local-root", type=Path, action="append", default=[])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--mode",
        choices=(
            "inventory",
            "survey",
            "replication",
            "ku-holdout",
            "ku-complement",
            "agh-refined",
            "agh-scale",
            "agh-drift",
        ),
        default="inventory",
    )
    p = command("bench-records", cmd_bench_records)
    p.add_argument("--diagnostics", type=Path, default=DIAG)
    p.add_argument("--baseline", type=Path, default=BASELINE)
    p.add_argument("--out", type=Path, default=OUT)
    pr = command(
        "das-prepare", das_prepare, DAS_DOC, "DroneAudioSet: screen items from earlier products"
    )
    pr.add_argument("--plan", type=Path, required=True)
    pr.add_argument("--results", type=Path, default=Path("results"))
    pr.add_argument(
        "--september", type=Path, default=Path("src/data_processing/noise_v2_bench_points.json")
    )
    pr.add_argument("--output", type=Path, required=True)
    ft = command("das-fit", das_fit, DAS_DOC, "DroneAudioSet: native-PCM four-shaft screen")
    screens_arg(ft)
    ft.add_argument("--local-root", action="append", default=[])
    ft.add_argument("--follow-root", type=Path)
    ft.add_argument("--chirp", action="store_true")
    ft.add_argument("--remeasure-gaps", action="store_true")
    ft.add_argument("--mode", choices=["all", "synced", "unsynced", "control"], default="all")
    ft.add_argument("--cpus", type=int, default=8)
    ft.add_argument("--max-windows", type=int, default=1000)
    rd = command(
        "das-reduce", das_reduce, DAS_DOC, "DroneAudioSet: reduce screens to panel records"
    )
    screens_arg(rd)
    rd.add_argument("--modes", nargs="+", default=["synced", "unsynced", "control"])
    p = command("dregon-plateau", cmd_dregon_plateau)
    p.add_argument("out", type=Path)
    p = command("panel", cmd_panel)
    p.add_argument("--root", type=Path, default=Path("results/rig_four_panel"))
    p.add_argument("--baseline", type=Path, default=Path("results") / C7)
    ap = command("rare", cmd_rare)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--verification", type=Path, help="candidate intervals and seeds from discovery JSON"
    )
    ap.add_argument(
        "--ridge-search",
        action="store_true",
        help="chirp families with interleaved time and order holds",
    )
    ap.add_argument("--gear-search", action="store_true")
    ap.add_argument("--nss-low-orders", action="store_true")
    ap.add_argument("--nss-long-bpf", action="store_true")
    ap.add_argument("--physical-low-orders", action="store_true")
    ap.add_argument("keys", nargs="+", choices=list(SOURCES))
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
