#!/usr/bin/env python3
"""Drone-recording survey: PCM readers that run on uni-cpu; plots and metrics leave, never PCM.

Jobs run from a repo snapshot plus an overlay with PYTHONPATH=$J/src:$WT/src. The overlay
must carry scripts/stcmp_survey.py beside this file: it supplies the shared release pin and
dataset names (this module imports it, never the reverse). Each subcommand imports only what
its former standalone script imported; scipy, PIL, matplotlib, dload and project modules are
imported inside the subcommand that needs them.

Subcommands:
  scene-pcm            per-role spectrogram mosaics and novelty candidates for one scene family
  scene-detail         zoom quiet and high-novelty spans of scene-pcm scans
  scene-motion         IDMT static-run GPS holds and relocations
  scene-sonar          SDU ultrasonic pinger lags as an acoustic fiducial
  speed-extract        time-resolved per-channel spectra for the survey speed review
  speed-infer          conservative acoustic speed regimes from speed-extract spectra
  speed-inspect        contact sheets for every speed abstention
  speed-other          diagnostic spectra for the other unknown-speed parents
  wind-pcm             spectral wind evidence for a `stcmp_survey.py wind-evidence --pcm-plan`
  wind-remaining-plan  metadata-only scan plan for still-unknown wind groups (runs locally)
  wind-remaining-scan  conservative recorded-band LF null over one plan partition
  anu-probe            ANU current-specific spectra from verified Zenodo MAT files
"""

import argparse
import hashlib
import io
import json
import math
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
from stcmp_survey import AUDROK, DREGON, EXACT, RELEASE, UAVIR

CACHE = Path("/gpfs/scratch/acw592/hns-uni-publish-20261126/dload-cache")


# scene-pcm (was writing/slides/2026-11-28_generator-week/audit_scene_pcm.py)
FAMILIES = {
    "das": ("DroneAudioSet",),
    "audrok": ("AuDroK-frames",),
    "d3set": ("D3SET-frames",),
    "idmt": ("IDMT-Berne-frames",),
    "bio": (
        "QMUL-bird-drone-frames",
        "QMUL-insitu-aerial-frames",
        "SDU-DroneBatArray-frames",
        "michaels-test-frames",
    ),
}


def recordings(index):
    for key in index.keys({"has_audio": True, "provenance_kind": "recording"}):
        if index.dataset == "DroneAudioSet" and "soundskrit-silence.wav" not in key:
            continue
        if index.dataset == "AuDroK-frames" and "/outdoor_" not in key:
            continue
        if (
            index.dataset == "D3SET-frames"
            and "/early_flight_unsynced/" not in key
            and "/distance_test_hover/" not in key
        ):
            continue
        yield key
    if index.dataset == "DroneAudioSet":
        for key in index.keys({"has_audio": True, "provenance_kind": "control"}):
            if ("source-only-recordings" in key and "soundskrit-silence.wav" in key) or (
                "ground-truth-audio" in key and "silence.wav" in key
            ):
                yield key


def channel(source, field_bytes):
    header = io.BytesIO(source.read(0, min(512, field_bytes)))
    assert np.lib.format.read_magic(header) == (1, 0)
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(header)
    assert len(shape) in (1, 2) and dtype.kind == "f"
    assert header.tell() + math.prod(shape) * dtype.itemsize == field_bytes
    count = shape[-1]
    # Current TD encoders write planar C or interleaved Fortran order.
    lanes = shape[0] if len(shape) == 2 and fortran else 1
    per_sample = lanes * dtype.itemsize
    start = header.tell()
    for i in range(0, count, max(1, (12 << 20) // per_sample)):
        n = min(count - i, (12 << 20) // per_sample)
        assert n > 0
        data = source.read(start + i * per_sample, start + (i + n) * per_sample)
        yield np.frombuffer(data, dtype=dtype)[::lanes].astype(np.float32, copy=False)


def scene_spectrogram(parts, sr, target):
    from scipy import signal

    step = math.gcd(sr, target)
    audio = np.concatenate(list(parts))
    # This is a recording/role read, not the whole project dataset.
    if sr != target:
        audio = signal.resample_poly(audio, target // step, sr // step)
    nfft = 512 if target < 100000 else 1024
    hop = nfft // 4
    blocks = []
    for start in range(0, len(audio) - nfft + 1, hop * 1024):
        f, t, a = signal.stft(
            audio[start : start + hop * 1023 + nfft],
            target,
            nperseg=nfft,
            noverlap=nfft - hop,
            boundary=cast(Any, None),
            padded=False,
        )
        blocks.append(20 * np.log10(np.maximum(np.abs(a), 1e-10)))
    duration = len(audio) / target
    return (
        f,
        np.concatenate(blocks, axis=1),
        hop / target,
        duration,
        float(np.max(np.abs(audio))),
        float(np.sqrt(np.mean(audio**2))),
    )


def render(db, f, hop, duration, path):
    from matplotlib import colormaps
    from PIL import Image, ImageDraw
    from scipy import ndimage, signal

    ultra = f[-1] > 10000
    band = (f >= (1000 if ultra else 160)) & (f <= (90000 if ultra else 7800))
    db0 = db[band]
    hi = np.percentile(db0, 95)
    # Low audible band and upper band on the same linear-frequency rows, with
    # lower high-contrast views selected from the candidate-time manifest.
    stride = 2 if ultra else 3
    view = db0[::stride]
    floor = ndimage.median_filter(db0, size=(1, 101 if ultra else 51))
    excess = np.maximum(0, db0 - floor - 7)
    score = np.mean(
        np.partition(excess, -max(1, len(excess) // 20), axis=0)[-max(1, len(excess) // 20) :],
        axis=0,
    )
    score = ndimage.uniform_filter1d(score, size=max(1, round(0.08 / hop)))
    candidates, _ = signal.find_peaks(score, distance=max(1, round((0.4 if ultra else 2) / hop)))
    candidates = candidates[np.argsort(score[candidates])[-14:][::-1]]
    tall = 70 if ultra else 85
    span = 2 if ultra else (16 if duration <= 200 else 24)
    ncol, width = 3, 320
    by_span = []
    for t in np.arange(0, duration, span):
        i0, i1 = int(t / hop), min(view.shape[1], int((t + span) / hop))
        if i0 >= i1:
            continue
        grey = np.clip((view[::-1, i0:i1] - hi + 54) / 56, 0, 1)
        rgb = colormaps["magma"](grey, bytes=True)[:, :, :3]
        img = Image.fromarray(rgb).resize((width, tall), Image.Resampling.BOX)
        by_span.append((t, img))
    for i in range(0, len(by_span), 21):
        subset = by_span[i : i + 21]
        mosaic = Image.new(
            "RGB", (width * ncol, (tall + 20) * math.ceil(len(subset) / ncol)), (20, 20, 20)
        )
        draw = ImageDraw.Draw(mosaic)
        for j, (t, tile) in enumerate(subset):
            x, y = (j % ncol) * width, (j // ncol) * (tall + 20)
            mosaic.paste(tile, (x, y + 16))
            draw.text(
                (x + 4, y + 1),
                f"{t:g}–{min(t + span, duration):.1f}s | {f[band][0]:g}–{f[band][-1]:.0f} Hz",
                fill="white",
            )
        mosaic.save(path.parent / f"{path.name}-{i // 21}.jpg", quality=87)
    return dict(
        db95=round(float(hi), 2),
        spectra_time_step_s=hop,
        candidate_s=[round(float(j * hop), 3) for j in candidates],
        peak_excess_db=[round(float(score[j]), 2) for j in candidates],
        lfrms_p90_db=round(float(np.percentile(db[(f >= 50) & (f <= 250)], 90)), 2)
        if f[1] <= 250
        else None,
    )


def descriptor(series):
    return next(d for d in series["indexes"].values() if d["type"] == "grid")


def inspect(index, repo, shards, key, out, serial):
    from data_processing.recording_annotations.storage import media_input

    loc, _ = index.locate(key)
    assert index.layout == "tdframe-v1" and loc is not None
    shard = shards[loc.shard]
    fields = {name: (loc.offset + off, size) for name, off, size in loc.fields}

    def read_field(name):
        return media_input(repo, shard, *fields[name])

    with read_field("_frame") as s:
        header = json.loads(s.read(0, s.length))
    assert header["format"] == index.layout
    info = header["frame"]["entries"]
    observations = []
    for role in ("audio", "array_audio", "ground_audio"):
        if role not in fields:
            continue
        d = descriptor(info[role])
        sr = d["sr_num"] // d["sr_den"]
        assert d["sr_num"] % d["sr_den"] == 0
        target = 187500 if sr == 375000 else 16000
        prefix = f"{serial:03d}-{role}"
        with read_field(role) as s:
            f, spec, hop, duration, peak, rms = scene_spectrogram(channel(s, s.length), sr, target)
        result = render(spec, f, hop, duration, out / prefix)
        if target == 187500:
            pulse_spec = spec[(f >= 39500) & (f <= 40500)].max(axis=0)
            result["sonar_40khz_db_delta_p99_median"] = float(
                np.percentile(pulse_spec, 99) - np.median(pulse_spec)
            )
        observations.append(
            dict(
                role=role,
                channel=0,
                prefix=prefix,
                sr=sr,
                t_start_ticks=d["t_start_ticks"],
                duration=duration,
                peak=peak,
                rms=rms,
                **result,
            )
        )
    assert observations
    return dict(dataset=index.dataset, parent_version=index.version, key=key, roles=observations)


def scene_pcm(a):
    """Ranged read of one native channel per role; retain plots and metrics, never PCM.

    Run from the project via uni-cpu: stcmp_survey_pcm.py scene-pcm FAMILY OUT.
    Plot RGB is magma with per-record limits (95th percentile in-band − 54 to +2 dB).
    An event needs expert/source corroboration: novelty only ranks review windows.
    """
    from dload.manifest import ShardInfo

    from data_processing.recording_annotations import open_release

    release = open_release(version=RELEASE)
    parents = {p.dataset: p.version for p in release.parents()}
    for dataset in FAMILIES[a.family]:
        index = release.index(dataset, parents[dataset])
        out = a.output / dataset
        out.mkdir(parents=True, exist_ok=True)
        shards = [ShardInfo(*s) for s in index.parent_shards()]
        keys = sorted(recordings(index))
        with (out / "scan.jsonl").open("w") as fp, ThreadPoolExecutor(max_workers=3) as pool:
            for row in pool.map(
                lambda job, index=index, shards=shards, out=out: inspect(
                    index, release._repo, shards, job[1], out, job[0]
                ),
                enumerate(keys),
            ):
                print(json.dumps(row, allow_nan=False), file=fp, flush=True)
                print(dataset, row["key"], flush=True)


# scene-detail (was writing/slides/2026-11-28_generator-week/audit_scene_detail.py)
def zoom(repo, shard, loc, role, info, times):
    from scipy import ndimage, signal

    from data_processing.recording_annotations.storage import media_input

    ((offset, length),) = [
        (loc.offset + off, size) for name, off, size in loc.fields if name == role
    ]
    src = []
    sr = info["sr"]
    target_sr = 16000
    div = math.gcd(sr, target_sr)
    with media_input(repo, shard, offset, length) as s:
        h = io.BytesIO(s.read(0, min(512, length)))
        assert np.lib.format.read_magic(h) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(h)
        lanes = shape[0] if len(shape) == 2 and fortran else 1
        for start, end in times:
            a, b = round(start * sr), min(shape[-1], round(end * sr))
            if b - a < sr // 3:
                continue
            pcm = np.frombuffer(
                s.read(
                    h.tell() + a * lanes * dtype.itemsize, h.tell() + b * lanes * dtype.itemsize
                ),
                dtype=dtype,
            )[::lanes]
            if sr != target_sr:
                pcm = signal.resample_poly(pcm, target_sr // div, sr // div)
            freq, t, z = signal.stft(
                pcm,
                target_sr,
                nperseg=512,
                noverlap=448,
                boundary=cast(Any, None),
                padded=False,
            )
            db = 20 * np.log10(np.maximum(np.abs(z), 1e-10))
            drm = ndimage.median_filter(db, size=(1, 101))
            src.append((start, end, freq, db, db - drm))
    return src


def times_for(info, key):
    dur = info["duration"]
    order = info["candidate_s"]
    if "early_flight_unsynced" in key:
        # Independent speech/handling candidates tend to be outside motor-on.
        starts = list(np.arange(0, min(27, dur - 1), 5)) + [max(0, dur - 12), max(0, dur - 6)]
    elif "outdoor_" in key:
        starts = [0, 5, 10, 0.32 * dur, 0.48 * dur, 0.64 * dur, max(0, dur - 6)]
    else:
        starts = [0, 5, max(0, dur - 6), 0.5 * dur]
    starts = [float(t) for t in starts]
    for t in order:
        c = max(0.0, min(dur - 5, t - 2.5))
        if all(abs(c - i) >= 3.5 for i in starts):
            starts.append(c)
        if len(starts) >= 12:
            break
    return [(a, min(dur, a + 5.0)) for a in sorted(starts)]


def chart(data, path):
    from matplotlib import colormaps
    from PIL import Image, ImageDraw

    out = Image.new("RGB", (900, 142 * math.ceil(len(data) / 2)), (16, 16, 16))
    ink = ImageDraw.Draw(out)
    for i, (a, b, f, db, resid) in enumerate(data):
        x, y = i % 2 * 450, i // 2 * 142
        ink.text((x + 5, y + 2), f"{a:.2f} – {b:.2f} s", fill="white")
        for j, (ss, lo, hi, span) in enumerate([(db, 120, 3500, 57), (resid, 850, 7200, 22)]):
            bnd = (f >= lo) & (f <= hi)
            sel = ss[bnd][::-1]
            last = min(2, np.percentile(sel, 98) + 2) if j == 0 else 18
            u = np.clip((sel - last + span) / span, 0, 1)
            img = Image.fromarray(colormaps["magma"](u, bytes=True)[:, :, :3]).resize(
                (443, 61), Image.Resampling.BOX
            )
            out.paste(img, (x + 4, y + 17 + 61 * j))
    out.save(path, quality=92)


def scene_detail(a):
    """Zoom quiet and high-novelty source spans from exact pinned PCM on uni-cpu."""
    from dload.manifest import ShardInfo

    from data_processing.recording_annotations import open_release

    release = open_release(version=RELEASE)
    ps = {p.dataset: p.version for p in release.parents()}
    a.out.mkdir(parents=True, exist_ok=True)
    for ds in FAMILIES[a.family]:
        ix = release.index(ds, ps[ds])
        shards = [ShardInfo(*s) for s in ix.parent_shards()]
        rows = [json.loads(t) for t in (a.scans / ds / "scan.jsonl").read_text().splitlines()]
        if a.family == "d3set":
            rows = [r for r in rows if "/early_flight_unsynced/" in r["key"]]

        def one(row, ix=ix, shards=shards):
            k = row["key"]
            loc, _ = ix.locate(k)
            assert loc is not None  # scanned keys have parent locations
            sr = next(o for o in row["roles"] if o["role"] == "audio")
            windows = times_for(sr, k)
            data = zoom(release._repo, shards[loc.shard], loc, "audio", sr, windows)
            path = a.out / f"{sr['prefix']}.jpg"
            chart(data, path)
            return {"key": k, "parent_version": ix.version, "plot": path.name, "windows_s": windows}

        with ThreadPoolExecutor(max_workers=5) as pool, (a.out / "details.jsonl").open("w") as fp:
            for row in pool.map(one, rows):
                print(json.dumps(row), file=fp, flush=True)
                print(row["key"], flush=True)


# scene-motion (was writing/slides/2026-11-28_generator-week/audit_scene_motion.py)
MOTION_DATASET = "IDMT-Berne-frames"
# Visually reviewed approach/exit and hover windows on each exact run clock.
PHANTOM_SPANS = {
    ("2022-08-03T11-42-49", "0_0-0_19"): ((1, 7), (30, 40)),
    ("2022-08-03T11-42-49", "1_0-1_7"): ((221, 227), (151, 161)),
    ("2022-08-03T12-22-27", "0_0-0_13"): ((3, 9), (45, 55)),
}


def one_second_medians(xy):
    return np.median(xy[:2, : xy.shape[1] // 100 * 100].reshape(2, -1, 100), axis=2).T


def measure_phantom(xy, travel, hold):
    s, e = travel
    u, v = hold
    p = one_second_medians(xy)
    delta = p[e] - p[s]
    displacement = np.linalg.norm(delta)
    projected_steps = np.diff(p[s : e + 1], axis=0) @ delta / displacement
    radius = np.linalg.norm(p[u:v] - np.median(p[u:v], axis=0), axis=1).max()
    assert displacement > 10 and np.all(projected_steps > 0) and radius < 2.5
    assert s // 30 == e // 30
    return dict(
        travel_s=travel,
        displacement_m=round(float(displacement), 2),
        projection_m_per_1s=np.round(projected_steps, 2).tolist(),
        hold_s=hold,
        radius_m=round(float(radius), 2),
    )


def motion_measure(xy):
    # The publisher interpolates native 10 Hz fixes to 100 Hz; use 1 s medians.
    # Cruise excursions must link two 10 s holds, separated by >10 m (twice the
    # conservative ±2.5 m two-receiver position uncertainty). Disallow any single
    # one-second jump from explaining most of the displacement, particularly at a
    # 30 s seam. Report only short transition gaps between holds.
    xyz = one_second_medians(xy)
    windows = np.lib.stride_tricks.sliding_window_view(xyz, 10, axis=0)
    centres = np.median(windows, axis=2)
    radii = np.linalg.norm(windows - centres[:, :, None], axis=1).max(axis=1)
    holds = np.flatnonzero(radii <= 2.5)
    if not len(holds):
        return None
    support = []
    for _i, a in enumerate(holds):
        c = holds[np.searchsorted(holds, a + 10) : np.searchsorted(holds, a + 30, side="right")]
        dist = np.linalg.norm(centres[c] - centres[a], axis=1)
        for b, d in zip(c[dist > 10], dist[dist > 10], strict=True):
            travel = xyz[a + 7 : b + 3]
            jumps = np.linalg.norm(np.diff(travel, axis=0), axis=1)
            proj = (travel - centres[a]) @ ((centres[b] - centres[a]) / d)
            d_largest = jumps.max(initial=0)
            # Ensure actual sustained positions in between, not just an edge jump.
            middle = np.flatnonzero((proj >= 0.23 * d) & (proj <= 0.77 * d))
            if (
                d_largest > 0.40 * d
                or len(middle) < 2
                or np.max(np.diff(middle), initial=0) > 2
                or np.min(np.diff(proj), initial=0) < -0.16 * d
            ):
                continue
            first = int(np.flatnonzero(proj >= 0.15 * d)[0]) + int(a) + 7
            last = int(np.flatnonzero(proj >= 0.85 * d)[0]) + int(a) + 7
            if last - first < 2:
                continue
            support.append(
                dict(
                    holds_s=[[int(a), int(a + 10)], [int(b), int(b + 10)]],
                    travel_center_span_s=[first, last],
                    displacement_m=round(float(d), 2),
                    largest_1s_jump_m=round(float(d_largest), 2),
                    intermediate_points=len(middle),
                    hold_radii_m=[round(float(radii[z]), 2) for z in (a, b)],
                    crosses_30s_boundary=first // 30 != last // 30,
                )
            )
    return max(
        support,
        key=lambda row: (not row["crosses_30s_boundary"], row["displacement_m"]),
        default=None,
    )


def scene_motion(args):
    """Report native IDMT static-run holds and relocations, reading GPS fields only."""
    from dload.manifest import ShardInfo

    from data_processing.recording_annotations import open_release
    from data_processing.recording_annotations.storage import read_spans

    release = open_release(version=RELEASE)
    version = next(p.version for p in release.parents() if p.dataset == MOTION_DATASET)
    ix = release.index(MOTION_DATASET, version)
    shards = [ShardInfo(*s) for s in ix.parent_shards()]
    for key in ix.keys({"has_audio": True, "provenance_kind": "recording"}):
        if "_static/" not in key:
            continue
        loc, _ = ix.locate(key)
        assert loc is not None  # indexed recordings have parent locations
        (field,) = [
            (loc.offset + off, size) for name, off, size in loc.fields if name == "drone_pos"
        ]
        raw = next(read_spans(release._repo, shards[loc.shard], [field]))
        xy = np.load(io.BytesIO(raw), allow_pickle=False)
        spans = next(
            (
                span
                for (stamp, run), span in PHANTOM_SPANS.items()
                if stamp in key and key.endswith("/" + run)
            ),
            None,
        )
        evidence = measure_phantom(xy, *spans) if spans else motion_measure(xy)
        print(
            json.dumps(
                dict(dataset=MOTION_DATASET, parent_version=version, key=key, evidence=evidence)
            ),
            flush=True,
        )


# scene-sonar (was writing/slides/2026-11-28_generator-week/audit_scene_sonar.py)
SONAR_DATASET = "SDU-DroneBatArray-frames"
SONAR_KEY = (
    "suspended/flight/noise_test_tether_10m_sonar_unshielded/DroneNoise10meter_includingPinger"
)
SONAR_SR = 375000


def sonar_measure(x):
    from scipy import ndimage, signal

    # Pulse envelope for the coarse cycle-ambiguity resolution. Then an
    # independent waveform lag check with the raw 40 kHz band. Neither lag
    # estimates absolute distance (fixed electronics/channel delay unknown).
    sos = signal.butter(4, [35000, 45000], btype="bandpass", fs=SONAR_SR, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=-1)
    env = ndimage.gaussian_filter1d(
        np.abs(cast(np.ndarray, signal.hilbert(y, axis=-1))), sigma=18, axis=-1
    )
    peaks, _ = signal.find_peaks(
        env[0], height=8 * np.median(env[0]), distance=int(0.040 * SONAR_SR)
    )
    peaks = peaks[(peaks > 0.03 * SONAR_SR) & (peaks < x.shape[1] - 0.04 * SONAR_SR)]
    # The publisher nominally quotes uniform 1.30 m, but the pinned source's
    # broadband lag audit reports 4.46–4.48 ms over the middle gap.
    half = round(0.0015 * SONAR_SR)
    reach = round(0.0052 * SONAR_SR)
    rows = []
    for peak in peaks:
        pairs = []
        i = peak
        for a in range(3):
            env_ref = env[a, i - half : i + half]
            ref = y[a, i - half : i + half]
            lo = i - half - reach
            hi = i + half + reach
            ev = env[a + 1, lo:hi]
            em = signal.correlate(ev, env_ref, mode="valid", method="fft")
            ec = np.sqrt(
                np.sum(env_ref**2)
                * signal.correlate(ev**2, np.ones(len(env_ref)), mode="valid", method="fft")
            )
            em /= np.maximum(ec, 1e-12)
            p = int(np.argmax(em))
            nearest = max(0, p - 20)
            furthest = min(len(em), p + 21)
            yc = signal.correlate(y[a + 1, lo:hi], ref, mode="valid", method="fft")
            q = int(np.argmax(yc[nearest:furthest])) + nearest
            delay = q - reach
            right = i + delay
            other = y[a + 1, right - half : right + half]
            coherence = yc[q] / max(1e-12, np.linalg.norm(ref) * np.linalg.norm(other))
            pairs.append(
                dict(
                    envelope_lag_us=round((p - reach) * 1e6 / SONAR_SR, 3),
                    waveform_lag_us=round(delay * 1e6 / SONAR_SR, 3),
                    envelope_corr=round(float(em[p]), 4),
                    waveform_corr=round(float(coherence), 4),
                )
            )
            i = right
        rows.append(dict(time_s=round(int(peak) / SONAR_SR, 6), pairs=pairs))
    return rows


def scene_sonar(args):
    """Use the airframe's ultrasonic pinger as an acoustic fiducial (uni-cpu)."""
    from dload.manifest import ShardInfo

    from data_processing.recording_annotations import open_release
    from data_processing.recording_annotations.storage import media_input

    rel = open_release(version=RELEASE)
    ver = next(p.version for p in rel.parents() if p.dataset == SONAR_DATASET)
    ix = rel.index(SONAR_DATASET, ver)
    loc, info = ix.locate(SONAR_KEY)
    assert loc is not None
    assert info["sample_rate"] == SONAR_SR and info["n_channels"] == 4
    ((_, offset, length),) = (f for f in loc.fields if f[0] == "audio")
    with media_input(
        rel._repo, ShardInfo(*ix.parent_shards()[loc.shard]), loc.offset + offset, length
    ) as src:
        x = np.load(io.BytesIO(src.read(0, src.length)), allow_pickle=False)
    rows = sonar_measure(x)
    assert len(rows) > 30
    data = dict(
        dataset=SONAR_DATASET, key=SONAR_KEY, parent_version=ver, adjacent_spacing_m=1.3, trace=rows
    )
    args.output.write_text(json.dumps(data, allow_nan=False) + "\n")


# speed-extract (was writing/slides/2026-11-28_generator-week/prepare_speed_major.py)
MIRROR = Path("/gpfs/scratch/acw592/hns-uni-publish-20261126/releaseops/r2-mirror")


def series(shard, off, size):
    from data_processing.recording_annotations.scan import _npy_header

    dtype, shape, f_order, head = _npy_header(shard.read(off, min(1024, size)))
    if len(shape) not in (1, 2) or dtype.kind != "f":
        raise ValueError(f"unexpected PCM NPY: {dtype}, {shape}, Fortran={f_order}")
    if head + dtype.itemsize * int(np.prod(shape)) != size:
        raise ValueError("PCM span does not match header")
    n = shape[-1]
    count = shape[0] if len(shape) == 2 else 1
    # Use all available microphone rows. Contiguous NPY audio fields take one
    # range GET, not a pack download or dozens of small-window requests.
    buf = shard.read(off + head, n * count * dtype.itemsize)
    return np.frombuffer(buf, dtype=dtype).reshape(count, n, order="F" if f_order else "C")


def spectral(x, sr, step):
    from scipy import fft, ndimage, signal
    from scipy.signal.windows import hann

    # Independent channels, band-limited to 4.9 kHz (one integer decimator per
    # native rate); magnitudes never mixed in the time domain.
    down = sr // 9600
    y = signal.resample_poly(
        np.nan_to_num(np.array(x, dtype=np.float32, order="C"), copy=False, nan=0.0), 1, down
    )
    fs = sr / down
    length = min(round(0.192 * fs), len(y))
    hop = max(1, int(round(step * fs)))
    starts = np.arange(0, len(y) - length + 1, hop)
    if starts[-1] != len(y) - length:
        starts = np.append(starts, len(y) - length)
    nfft = fft.next_fast_len(int(fs / 1.5), real=True)
    fspec = fft.rfftfreq(nfft, 1 / fs)
    keep = np.searchsorted(fspec, 2700.0)
    win = hann(length, sym=False).astype(np.float32)
    xw = np.lib.stride_tricks.sliding_window_view(y, length)[starts]
    spec = cast(np.ndarray, fft.rfft(xw * win, n=nfft))
    mag = np.maximum(np.abs(spec[:, :keep]) / (length / 2), 1e-10)
    level = 20 * np.log10(np.maximum(np.sqrt(np.mean(xw**2, axis=1)), 1e-10))
    z = 20 * np.log10(mag)
    # Robust local background, per frame and mic, to avoid gain and broad-band
    # source amplitude being mistaken for speed changes.
    stride = 6
    bands = ndimage.median_filter(z[:, ::stride], size=(1, 11), mode="nearest")
    baseline = np.stack(
        [np.interp(np.arange(keep), np.arange(0, keep, stride), row) for row in bands]
    )
    z = z - baseline
    # Avoid using analysis frames spanning a publisher-padded channel edge.
    finite = np.isfinite(x)
    if not finite.all():
        where = np.flatnonzero(finite)
        valid = (
            (starts * down >= where[0]) & ((starts + length - 1) * down <= where[-1])
            if len(where)
            else np.zeros(len(starts), bool)
        )
        z[~valid] = np.nan
        level[~valid] = np.nan
    # The 24-bit rail is 1 - 2^-23 (positive) or -1 (negative).
    prefix = np.r_[0, np.cumsum(np.abs(x) >= (1 - 2**-23), dtype=np.int32)]
    i0, i1 = starts * down, np.minimum((starts + length) * down, len(x))
    rails = (prefix[i1] - prefix[i0]) / (i1 - i0)
    return (
        (starts + length / 2) / fs,
        fspec[:keep],
        np.round(np.clip(z, -31, 31), 2).astype(np.float16),
        level.astype(np.float16),
        rails.astype(np.float16),
    )


def task(item):
    dataset, version, key, prior, duration, sr, shard_info, loc, out = item
    tag = key.split("/")[-1]
    target = out / dataset / f"{tag}.npz"
    if target.exists():
        return target.name, "existing"
    step = 0.192 if duration > 60 else 0.096
    shard = OPENER.open(*shard_info[:2])
    names, spec, level, rails = [], [], [], []
    try:
        for name, off, size in loc.fields:
            if name not in ("audio", "array_sum_audio"):
                continue
            x = series(shard, loc.offset + off, size)
            for j, row in enumerate(x):
                t, f, z, lev, clip = spectral(row, sr, step)
                spec.append(z)
                level.append(lev)
                rails.append(clip)
                names.append(f"{name}:{j + 1}")
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            dataset=dataset,
            version=version,
            key=key,
            prior=prior,
            duration=duration,
            dt=step,
            t=t,
            f=f,
            spec=spec,
            level=level,
            rails=rails,
            names=names,
            shard=shard.digest,
        )
        tmp.replace(target)
        return target.name, shard.source
    finally:
        shard.close()


def init_worker(roots, endpoint, bucket, prefix):
    from data_processing.recording_annotations.scan import RemoteRanges, ShardOpener

    global OPENER
    OPENER = ShardOpener(roots, RemoteRanges(endpoint, bucket, prefix))


def stored(record: dict[str, Any] | None) -> dict[str, Any]:
    """An Index.record() of a key taken from that index (None only for absent keys)."""
    assert record is not None
    return record


def speed_extract(args):
    """Extract time-resolved per-channel spectra for the survey speed review (uni-cpu).

    No waveform leaves the worker. Input identity is the annotation-release byte
    location and exact native parent pin. Long takes are scanned on a regular grid
    from first to last audio frame, never chosen by signal strength.
    """
    from data_processing.recording_annotations import open_release
    from data_processing.recording_annotations.scan import RemoteRanges

    release = open_release(version=RELEASE)
    (parent,) = [x for x in release.parents() if x.dataset == args.dataset]
    idx = release.index(parent.dataset, parent.version)
    unknown = sorted(idx.keys({"speed_regime": "unknown"}))
    if args.dataset in EXACT and len(unknown) != EXACT[args.dataset]:
        raise ValueError((args.dataset, len(unknown)))
    if args.dataset == AUDROK:
        controls = sorted(idx.keys({"speed_regime": "variable"}))
        keys = unknown + [k for k in controls if k[-5:-3] in ("04", "16", "28", "45", "61", "78")]
    elif args.dataset == UAVIR:
        keys = unknown + [
            k
            for k in idx.keys({"speed_regime": "off"})
            if stored(idx.record(k, windows=False))["info"]["duration_s"] < 61
        ]
    else:
        keys = [
            "motor_Motor1_50",
            "motor_Motor1_70",
            "motor_Motor1_90",
            "free-flight_nosource_room1",
            "free-flight_nosource_room2",
            "clean_chirps_45_-15_1.2",
        ]
    directory = args.out / args.dataset
    directory.mkdir(parents=True, exist_ok=True)
    shards = idx.parent_shards()
    locations = idx.locations(keys)
    remote = RemoteRanges.from_repository(release._repo)
    items = []
    for key in keys:
        loc, info = locations[key]
        speed_regime = stored(idx.record(key, windows=False))["speed_regime"]
        assert loc is not None  # recordings to extract have parent locations
        items.append(
            (
                args.dataset,
                idx.version,
                key,
                speed_regime,
                info["duration_s"],
                int(info["sample_rate"]),
                shards[loc.shard],
                loc,
                args.out,
            )
        )
    print(f"{args.dataset} {idx.version} n={len(items)} (unknown={len(unknown)})", flush=True)
    context = (args.roots, remote.endpoint_url, remote.bucket, remote.prefix)
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=context) as pool:
        for n, (take, src) in enumerate(pool.map(task, items), 1):
            print(n, take, src, flush=True)


# speed-infer (was writing/slides/2026-11-28_generator-week/infer_speed_major.py)
ALGORITHM = "survey-speed-ridge/2"
PERIOD = np.exp(np.arange(np.log(42.0), np.log(680.0), 0.004))
ORDERS = np.arange(1, 9)
PEAK_DB = 6.0
SOURCE = {
    "chamber_hover": "https://doi.org/10.61782/fa.2023.0049 §3.1.1 / Fig. 4 (position hold; no shaft telemetry)",
    "chamber_transit": "https://doi.org/10.61782/fa.2023.0049 §3.1.1 / Fig. 4 (~1–2 or 4–5 m/s translational, estimated)",
    "dresden": "https://doi.org/10.61782/fa.2023.0049 §3.1.2 / Fig. 5 (route; no shaft or motion telemetry)",
    "mast_hover": "https://doi.org/10.3390/app15105378 §§2.3,3.1 (nominal static hover; no shaft telemetry)",
    "onboard": "https://doi.org/10.1109/IROS.2018.8593581 §II (onboard array)",
    "chamber_boundary": "https://doi.org/10.61782/fa.2023.0049 §3.1.1 / Fig. 4 (boundary phase)",
}
THRESHOLD = {
    "chamber_hover": 0.04,
    "mast_hover": 0.04,
    "chamber_transit": 0.055,
    "dresden": 0.07,
    "onboard": 0.055,
    "chamber_boundary": 0.055,
}
CHAMBER_INTERFERENCE_HZ = 50.89


def capture_type(dataset, key):
    if dataset == UAVIR:
        return "mast_hover"
    if "/anechoic_hover/" in key:
        return "chamber_hover"
    if "/anechoic_transit/" in key:
        return "chamber_transit"
    if dataset == AUDROK and ("/anechoic_takeoff/" in key or "/anechoic_landing/" in key):
        return "chamber_boundary"
    if dataset == DREGON:
        return "onboard"
    if dataset == AUDROK:
        return "dresden"
    raise ValueError((dataset, key))


def groups(dataset, kind, n):
    if dataset == AUDROK and n == 6:
        return [[0, 1], [2], [3], [4, 5]]
    if kind == "dresden":
        return [[0, 3], [1], [2]]  # Mic1/Arr3 appear near one another; others separate
    return [[j] for j in range(n)]


def prep(spec, rails, f, dataset, kind):
    z = np.nan_to_num(spec.astype(np.float32), nan=-31)
    if dataset == UAVIR:
        z[rails > 0.05] = -31
    # Suppress exact stationary mains harmonics, and narrow FFT bins at known
    # shared-ADC periodicity in AuDroK. This also removes real energy that falls
    # here: such a line cannot contribute affirmative evidence.
    z[:, :, f < 42] = -31
    for fundamental in (50, 60, 44100 / 256) if dataset == AUDROK else (50, 60):
        mask = np.abs(f - np.rint(f / fundamental) * fundamental) < (
            1.6 if fundamental < 100 else 3.1
        )
        z[:, :, mask] = np.minimum(z[:, :, mask], 5.0)
    if dataset == AUDROK and kind != "dresden":
        # Same flat comb in invalid, launch and landing takes; do not use a
        # shared interferer or leakage beside it to establish rotor speed.
        n = np.rint(f / CHAMBER_INTERFERENCE_HZ)
        mask = (n >= 1) & (np.abs(f - n * CHAMBER_INTERFERENCE_HZ) <= 5.5)
        z[:, :, mask] = -31
    # Corroboration is across transducer groups, never just the top mic. A
    # neighboring sideband by itself cannot pull the shared score to the ridge.
    separated = np.stack([z[g].max(axis=0) for g in groups(dataset, kind, len(z))])
    common = np.partition(separated, -2, axis=0)[-2]
    return z, separated, common


def emission(common, f):
    from scipy import ndimage

    df = f[1]
    hz = ORDERS[:, None] * PERIOD[None, :]
    i = np.clip(np.rint(hz / df).astype(int), 1, len(f) - 2)
    # All orders can use a +/-1 FFT-bin tolerance. The strict peak check
    # below independently verifies the actual positions of the ridges.
    local = ndimage.maximum_filter1d(common, 3, axis=-1)
    h = local[:, i]
    h[:, hz >= f[-1] - 2 * df] = -31
    ordered = np.partition(h, -3, axis=1)[:, -3:]
    third = ordered.min(axis=1)
    score = 0.65 * third + 0.35 * np.mean(ordered, axis=1) + 0.10 * np.maximum(h[:, 0], h[:, 1])
    return score.astype(np.float32), third >= PEAK_DB


def follow(score):
    # Log-frequency Viterbi, no assumed constant/variable regime. Paths may
    # re-enter after weak stretches; discontinuities never count as events.
    n, width = score.shape
    dp = score[0].copy()
    origins = np.empty((n, width), np.int16)
    grid = np.arange(width, dtype=np.int16)
    offsets = np.arange(-10, 11)
    take = grid[None, :] + offsets[:, None]
    pad = (take < 0) | (take >= width)
    take = np.clip(take, 0, width - 1)
    penalty = np.abs(offsets[:, None]).astype(np.float32) * 0.80 + (offsets[:, None] != 0) * 0.25
    for j in range(1, n):
        edge = dp[take] - penalty
        edge[pad] = -1e7
        best = edge.argmax(axis=0)
        column = edge[best, grid]
        restart = dp.argmax()
        jump = column < dp[restart] - 16
        origins[j] = np.where(jump, restart, take[best, grid])
        dp = np.maximum(column, dp[restart] - 16) + score[j]
        dp -= np.max(dp)
    path = np.empty(n, np.int16)
    path[-1] = dp.argmax()
    for j in range(n - 1, 0, -1):
        path[j - 1] = origins[j, path[j]]
    return path


def trace(path, support, score, common, separated, f):
    ind = np.arange(len(path))
    center = PERIOD[path]
    harmonics = center[:, None] * ORDERS[None, :]
    df = f[1]
    bins = np.rint(harmonics / df).astype(int)
    offsets = np.arange(-4, 5)
    probes = np.clip(bins[:, :, None] + offsets, 2, len(f) - 3)
    tested = common[ind[:, None, None], probes] - 0.25 * np.abs(offsets)
    hit = np.take_along_axis(probes, tested.argmax(axis=2, keepdims=True), axis=2)[..., 0]
    heights = common[ind[:, None], hit]
    left, right = common[ind[:, None], hit - 1], common[ind[:, None], hit + 1]
    # Peak's sub-bin location (at a clamped bin for flat/asymmetric shoulders).
    delta = np.clip(0.5 * (left - right) / np.minimum(left + right - 2 * heights, -1e-5), -0.5, 0.5)
    freq = (hit + delta) * df
    clear = (heights >= PEAK_DB) & (harmonics < f[-1] - 9 * df)
    norms = freq / ORDERS[None, :]
    near = np.abs(norms - center[:, None]) <= np.maximum(
        center[:, None] * 0.006, 5 / ORDERS[None, :]
    )
    clear &= near
    ratio = np.where(clear, norms, np.nan)
    confirmed = support[ind, path] & (clear.sum(axis=1) >= 3)
    # Fit the local peak independently in each spatial group; not simply
    # any high bins around a path found on the pooled spectrum.
    all_z = separated[:, ind[:, None, None], probes]
    target = np.broadcast_to(probes, all_z.shape)
    near_idx = (all_z - 0.25 * np.abs(offsets)).argmax(axis=-1)
    their_hit = np.take_along_axis(target, near_idx[..., None], axis=-1)[..., 0]
    height = separated[np.arange(len(separated))[:, None, None], ind[:, None], their_hit]
    a = separated[np.arange(len(separated))[:, None, None], ind[:, None], their_hit - 1]
    b = separated[np.arange(len(separated))[:, None, None], ind[:, None], their_hit + 1]
    d = np.clip(0.5 * (a - b) / np.minimum(a + b - 2 * height, -1e-5), -0.5, 0.5)
    their_freq = (their_hit + d) * df
    their_norm = their_freq / ORDERS[None, :]
    their_near = np.abs(their_norm - center[:, None]) <= np.maximum(
        center[:, None] * 0.006, 5 / ORDERS[None, :]
    )
    measured = np.where((height >= PEAK_DB) & their_near & clear[None, ...], their_norm, np.nan)
    return {
        "center": center,
        "period": ratio,
        "good": confirmed,
        "view_periods": measured,
        "score": score[ind, path],
    }


def max_run(mask):
    changes = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return max((b - a for a, b in zip(changes[::2], changes[1::2], strict=True)), default=0)


def relative_width(x) -> float:
    """Relative p90-p10 spread of a non-empty sample."""
    lo, mid, hi = np.percentile(x, [10, 50, 90])
    return float((hi - lo) / mid)


def robust_width(x):
    if not len(x):
        return None
    return relative_width(x)


def event(t, ridge, begin, end, threshold):
    center, orders, good = ridge["center"], ridge["period"], ridge["good"]
    s = slice(begin, end)
    if good[s].mean() < 0.83 or max_run(~good[s]) > 2:
        return None
    steps = np.diff(np.log(center[s]))
    dt = np.median(np.diff(t[s]))
    if (
        abs(steps).max() > min(0.029, max(0.015, dt * 0.16))
        or np.count_nonzero(abs(steps) > 0.002) < 4
    ):
        return None
    edge = max(2, round(0.24 / dt))
    a, b = np.median(center[begin : begin + edge]), np.median(center[end - edge : end])
    excursion = (b - a) / ((b + a) / 2)
    if abs(excursion) < threshold:
        return None
    # No handoff between fixed lines: the observed frequency, independently
    # divided by at least three harmonic orders, must follow the same shape
    # with support in the endpoint spans and intervening observations.
    weights = []
    for k, current in enumerate(orders[s].T, 1):
        witness = order_motion(current, good[s], center[s], edge, excursion, threshold)
        if witness is not None:
            weights.append([k, *witness])
    if len(weights) < 3:
        return None
    views = {}
    for group, values in enumerate(ridge["view_periods"][:, s], 1):
        confirmed = [
            w[0]
            for w in weights
            if order_motion(values[:, w[0] - 1], good[s], center[s], edge, excursion, threshold)
            is not None
        ]
        if len(confirmed) >= 3:
            views[group] = confirmed
    # At least two groups must independently verify *the same* three moving
    # orders, not merely each contain three unrelated peaks.
    pairs = [(a, b, set(views[a]) & set(views[b])) for a in views for b in views if a < b]
    peers = {i for a, b, shared in pairs if len(shared) >= 3 for i in (a, b)}
    if not peers:
        return None
    return {
        "start_s": round(float(t[begin]), 3),
        "end_s": round(float(t[end - 1]), 3),
        "fractional_change": round(float(excursion), 4),
        "harmonic_orders": weights,
        "common_spatial_group_orders": {str(j): views[j] for j in sorted(peers)},
        "middle_ridge_fraction": round(float(good[s].mean()), 3),
    }


def order_motion(current, good, center, edge, excursion, threshold):
    valid = np.isfinite(current) & good
    if valid.mean() < 0.66 or valid[:edge].sum() < 2 or valid[-edge:].sum() < 2:
        return None
    early, late = np.median(current[:edge][valid[:edge]]), np.median(current[-edge:][valid[-edge:]])
    diff = (late - early) / ((late + early) / 2)
    if np.sign(diff) != np.sign(excursion) or abs(diff) < threshold * 0.85:
        return None
    rho = np.corrcoef(current[valid], center[valid])[0, 1]
    if rho >= 0.86:
        return round(float(early), 2), round(float(late), 2), round(float(rho), 3)
    return None


def differential_witness(t, event, ridge, reference):
    """One spatial group, two simultaneous combs, ratio removes common Doppler."""
    j = np.searchsorted(t, event["start_s"] - 0.0006)
    end = np.searchsorted(t, event["end_s"] + 0.0006, side="right")
    s = slice(j, end)
    cand, ref = ridge["center"][s], reference["center"][s]
    spacing_ratio = cand / ref
    if (ridge["good"][s] & reference["good"][s]).mean() < 0.85:
        return None
    if np.any(np.abs(np.diff(np.log(ref))) > 0.018):
        return None
    for alias in {a / b for a in range(1, 5) for b in range(1, 5)}:
        if np.min(abs(spacing_ratio / alias - 1)) < 0.028:
            return None
    edge = max(2, round(0.30 / np.median(np.diff(t[s]))))
    witnesses = []
    for group, orders in event["common_spatial_group_orders"].items():
        i = int(group) - 1
        a = ridge["view_periods"][i, s][:, np.array(orders) - 1]
        b = reference["view_periods"][i, s]
        # Distinct lines only, even if the two spacings are close.
        f = a * np.array(orders)
        ref_hz = ref[:, None] * ORDERS
        shared_line = np.any(abs(f[:, :, None] - ref_hz[:, None, :]) < 9, axis=1)
        b = np.where(shared_line, np.nan, b)
        kept = np.isfinite(b).mean(axis=0) >= 0.70
        if kept.sum() < 3:
            continue
        b = b[:, kept]
        simultaneous = (np.isfinite(a).sum(axis=1) >= 3) & (np.isfinite(b).sum(axis=1) >= 3)
        if (
            simultaneous.mean() < 0.75
            or simultaneous[:edge].sum() < 2
            or simultaneous[-edge:].sum() < 2
        ):
            continue
        ratios = np.full(len(a), np.nan)
        ratios[simultaneous] = np.nanmedian(a[simultaneous], axis=1) / np.nanmedian(
            b[simultaneous], axis=1
        )
        early, late = np.nanmedian(ratios[:edge]), np.nanmedian(ratios[-edge:])
        change = (late - early) / ((late + early) / 2)
        if abs(change) < 0.055:
            continue
        witnesses.append(
            {
                "spatial_group": int(group),
                "moving_orders": orders,
                "distinct_reference_orders": ORDERS[kept].tolist(),
                "reference_spacing_hz": [
                    round(float(np.median(ref[:edge])), 2),
                    round(float(np.median(ref[-edge:])), 2),
                ],
                "ratio_start": round(float(early), 4),
                "ratio_end": round(float(late), 4),
                "ratio_change": round(float(change), 4),
            }
        )
    if len(witnesses) >= 2 and np.all(
        np.sign([x["ratio_change"] for x in witnesses]) == np.sign(witnesses[0]["ratio_change"])
    ):
        return witnesses
    return None


def changes(t, ridge, threshold, *, slow=False):
    if len(t) < 8:
        return []
    dt = np.median(np.diff(t))
    durations = (0.85, 1.4, 2.3, 3.8, 6.1)
    windows = [round(sec / dt) for sec in (durations + (10, 16, 25) if slow else durations)]
    # Start points are each ~0.2 s, including terminal windows; no RMS-based gating.
    events = []
    main = ridge["center"]
    for n in windows:
        if n < 6 or n > len(t):
            continue
        for j in sorted(set(range(0, len(t) - n + 1, max(1, round(0.2 / dt)))) | {len(t) - n}):
            if abs(np.log(main[j + n - 1] / main[j])) < threshold * 0.80:
                continue
            found = event(t, ridge, j, j + n, threshold)
            if found is not None:
                events.append(found)
    events.sort(key=lambda e: abs(e["fractional_change"]), reverse=True)
    disjoint = []
    for e in events:
        if all(e["end_s"] < p["start_s"] or e["start_s"] > p["end_s"] for p in disjoint):
            disjoint.append(e)
    return sorted(disjoint, key=lambda e: e["start_s"])


def steady_segments(t, ridge, minimum):
    if len(t) < 8:
        return []
    dt = np.median(np.diff(t))
    nmin = max(5, round(minimum / dt))
    good, center = ridge["good"], ridge["center"]
    found = []
    for i in range(0, len(t) - nmin + 1, max(1, round(0.25 / dt))):
        j = i + nmin
        if (
            good[i:j].mean() >= 0.88
            and max_run(~good[i:j]) <= 2
            and relative_width(center[i:j][good[i:j]]) <= 0.015
        ):
            found.append((i, j - 1))
    merged = []
    for a, b in found:
        if merged and a <= merged[-1][1] and relative_width(center[merged[-1][0] : b + 1]) <= 0.020:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [
        {
            "start_s": round(float(t[a]), 3),
            "end_s": round(float(t[b]), 3),
            "median_hz": round(float(np.median(center[a : b + 1])), 2),
            "relative_p90_p10": round(relative_width(center[a : b + 1]), 4),
        }
        for a, b in merged
    ]


def analyse(path, plot=None, *, mast_band=False):
    with np.load(path, allow_pickle=False) as n:
        dataset, version, key, prior, shard = (
            str(n[k]) for k in ("dataset", "version", "key", "prior", "shard")
        )
        duration = float(n["duration"])
        t, f, spec, rails, names = (n[k] for k in ("t", "f", "spec", "rails", "names"))
    kind = capture_type(dataset, key)
    z, separated, common = prep(spec, rails, f, dataset, kind)
    s, good = emission(common, f)
    if mast_band:
        # One Mavic 3 Cine, same pose-hold protocol. Peak trains visible in
        # the broad search typically trace a 140–180 Hz fundamental with 1/2
        # and 2x aliases; this secondary view allows guard space on both sides.
        # The score and three independently measured orders are unchanged.
        allowed = (PERIOD >= 130) & (PERIOD <= 205)
        good[:, ~allowed] = False
        s[:, ~allowed] = -1e5
    path = follow(s)
    primary = trace(path, good, s, common, separated, f)
    threshold = THRESHOLD[kind]
    main_events = changes(t, primary, threshold, slow=mast_band)
    mask = np.zeros(s.shape, bool)
    # The secondary path excludes common harmonics/subharmonics of the primary.
    for ratio in np.unique([a / b for a in range(1, 6) for b in range(1, 6)]):
        mask |= np.abs(np.log(PERIOD[None, :] / (ratio * primary["center"][:, None]))) < 0.026
    secondary_score = np.where(mask, -25, s)
    secondary = trace(follow(secondary_score), good & ~mask, secondary_score, common, separated, f)
    other_events = changes(t, secondary, threshold, slow=mast_band)
    for e in main_events:
        e["track"] = "primary"
    for e in other_events:
        e["track"] = "secondary (excluding aliases of primary)"
    events = sorted(main_events + other_events, key=lambda x: x["start_s"])
    good = primary["good"]
    modes = dict(
        primary_relative_p90_p10=robust_width(primary["center"][good]),
        primary_median_hz=float(np.median(primary["center"][good])) if good.any() else None,
        secondary_relative_p90_p10=robust_width(secondary["center"][secondary["good"]]),
    )
    thirds = [
        float(good[chunk].mean()) if len(chunk) else 0
        for chunk in np.array_split(np.arange(len(t)), 3)
    ]
    plateaus = steady_segments(t, primary, max(1.5, 0.17 * duration))
    spectra_seen = len(t)
    total_events = len(events)
    stable = modes["primary_relative_p90_p10"]
    secondary_width = modes["secondary_relative_p90_p10"]
    credible_secondary_change = (
        secondary["good"].mean() >= 0.35 and secondary_width is not None and secondary_width > 0.032
    )
    if kind == "dresden":
        for e in events:
            left, right = (primary, secondary) if e["track"] == "primary" else (secondary, primary)
            witness = differential_witness(t, e, left, right)
            if witness is not None:
                e["doppler_independent_ratio"] = witness
        enough_variable = any("doppler_independent_ratio" in e for e in events)
    else:
        enough_variable = bool(events)
    mixed = (
        enough_variable
        and kind != "dresden"
        and any(
            e["end_s"] - e["start_s"] >= max(0.55, 0.10 * duration)
            and (p["end_s"] < e["start_s"] - 0.15 or p["start_s"] > e["end_s"] + 0.15)
            for e in main_events
            for p in plateaus
        )
    )
    if mixed:
        decision, why = (
            "mixed",
            "separate sustained plateau and coherent moving harmonics on the primary track",
        )
    elif enough_variable:
        decision = "variable"
        why = (
            "same-view ratio changed between two simultaneously observed non-alias harmonic families"
            if kind == "dresden"
            else "corroborated multi-order frequency motion above the protocol-specific Doppler margin"
        )
    elif (
        kind != "dresden"
        and stable is not None
        and stable <= 0.02
        and not credible_secondary_change
        and min(thirds) >= 0.88
        and np.percentile(primary["score"][good], 10) >= 8.0
        and not events
        and duration >= 1.5
    ):
        decision, why = (
            "constant",
            "dominant audible rotor period quasi-steady; not a measurement of every shaft",
        )
    else:
        decision = "unknown"
        if duration < 0.70:
            why = "too short for motion/plateau discrimination"
        elif good.mean() < 0.38:
            why = "insufficient corroborated harmonic ridge coverage (faint/noisy/occluded/clipped views possible)"
        elif kind == "dresden":
            why = "no corroborated change between simultaneous distinct harmonic-family ratios; same-family shifts do not rule out Doppler"
        elif kind == "chamber_transit":
            why = "tone motion not demonstrably beyond the Doppler margin on a connected multi-order path"
        else:
            why = "ambiguous ridge identity, moderate drift, or quasi-steady coverage incomplete"
    report = {
        "dataset": dataset,
        "key": key,
        "version": version,
        "shard_sha256": shard,
        "existing_speed_regime": prior,
        "estimate": decision,
        "reason": why,
        "protocol": kind,
        "source_context": SOURCE[kind],
        "duration_s": round(duration, 5),
        "frame_count": spectra_seen,
        "stft_centres_s": [round(float(t[0]), 5), round(float(t[-1]), 5)],
        "view_channels": names.tolist(),
        "transducer_groups": [
            [str(names[j]) for j in g] for g in groups(dataset, kind, len(names))
        ],
        "pct_rail_windows_by_view": [round(float(100 * np.mean(clip > 0.05)), 2) for clip in rails],
        "primary_with_3_orders_fraction": round(float(primary["good"].mean()), 4),
        "secondary_with_3_orders_fraction": round(float(secondary["good"].mean()), 4),
        "primary_quality_fractions_for_time_thirds": [round(x, 3) for x in thirds],
        "change_threshold_relative": threshold,
        "n_events": total_events,
        "verified_events": sorted(
            sorted(
                events,
                key=lambda e: ("doppler_independent_ratio" in e, abs(e["fractional_change"])),
                reverse=True,
            )[:8],
            key=lambda e: e["start_s"],
        ),
        "stable_segments": plateaus[:8],
        **{k: round(v, 4) if v is not None else None for k, v in modes.items()},
    }
    if plot is not None:
        panel(plot, t, f, z, common, primary, secondary, s, report)
    return report


def panel(out, t, f, z, common, primary, secondary, s, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout="constrained")
    c = int(
        np.argmax(
            np.mean(
                np.partition(z[:, :, (f > 70) & (f < 1600)], -30, axis=2)[:, :, -30:], axis=(1, 2)
            )
        )
    )
    im = ax[0].imshow(
        z[c].T,
        extent=(t[0], t[-1], f[0], f[-1]),
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=0,
        vmax=23,
    )
    fig.colorbar(im, ax=ax[0], label="dB above local floor")
    ax[0].set(
        title=f"Raw spectral ridges relative to local background, {report['view_channels'][c]}",
        ylim=(58, 1450),
        ylabel="Hz",
    )
    ax[1].imshow(
        common.T,
        extent=(t[0], t[-1], f[0], f[-1]),
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=0,
        vmax=20,
    )
    ax[1].set(
        title="Second-strongest spatial view per frequency, clipping/artifact masks applied",
        ylim=(58, 1450),
        ylabel="Hz",
    )
    for ridge, style, colour in ((primary, "-", "#5eeaf0"), (secondary, ":", "#87cd57")):
        for k in range(1, 7):
            ax[1].plot(
                t,
                np.where(ridge["good"], ridge["center"] * k, np.nan),
                style,
                color=colour,
                lw=0.65,
                alpha=0.7,
            )
    ax[2].pcolormesh(t, PERIOD, s.T, shading="nearest", cmap="magma", vmin=1, vmax=18)
    ax[2].plot(t, np.where(primary["good"], primary["center"], np.nan), color="#5eeaf0", lw=0.95)
    ax[2].plot(
        t,
        np.where(secondary["good"], secondary["center"], np.nan),
        color="#87cd57",
        ls=":",
        lw=0.95,
    )
    for e in report["verified_events"]:
        ax[2].axvspan(e["start_s"], e["end_s"], color="white", alpha=0.16)
    ax[2].set(
        title="Apparent fundamental/spacing candidates (not assigned motors)",
        ylabel="Spacing (Hz)",
        xlabel="Take time (s)",
        yscale="log",
        xlim=(0, report["duration_s"]),
    )
    fig.suptitle(f"{report['key']}  ·  {report['existing_speed_regime']} → {report['estimate']}")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def speed_infer(args):
    """Conservative acoustic speed regimes from the pinned per-channel spectra.

    Tracks apparent periodicity, not individual shaft identities or absolute RPM.
    All thresholds apply to frequency, not sound level. Evidence is withheld if a
    path jumps between peaks, too few harmonics corroborate it, or the change is
    not appreciably larger than plausible radar-free Doppler during the protocol.
    """
    if args.mast_band and args.dataset != UAVIR:
        args.error("--mast-band only applies to UaVirBASE")
    measure = partial(analyse, mast_band=args.mast_band)
    files = sorted((args.cache / args.dataset).glob("*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    if args.takes:
        files = [(args.cache / args.dataset / f"{take}.npz") for take in args.takes]
        for f in files:
            measure(f, args.out / f"targeted-{f.stem}.png")
        return
    if args.preview:
        files = [
            files[i]
            for i in np.linspace(0, len(files) - 1, min(len(files), args.preview)).astype(int)
        ]
    if not files:
        raise ValueError(f"no spectra for {args.dataset}")
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(measure, files))
    unknowns = [r for r in reports if r["existing_speed_regime"] == "unknown"]
    if not args.preview and args.dataset in EXACT and len(unknowns) != EXACT[args.dataset]:
        raise ValueError((args.dataset, len(unknowns), EXACT[args.dataset]))
    summary = Counter(
        f"{r['protocol']}/{r['existing_speed_regime']}/{r['estimate']}" for r in reports
    )
    recipe = f"{ALGORITHM}+mast-band" if args.mast_band else ALGORITHM
    (args.out / "metrics.json").write_text(
        json.dumps(
            {
                "recipe": recipe,
                "release": RELEASE,
                "controls_and_unknowns": dict(sorted(summary.items())),
                "cases": reports,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(dict(sorted(summary.items())), indent=2), flush=True)
    if args.no_plots:
        return
    # Visual review sample includes each class and protocol, deliberately not
    # just the best cases: strongest, weakest and median signal/threshold cases.
    for protocol, regime in sorted({(r["protocol"], r["estimate"]) for r in reports}):
        a = [
            (r, f)
            for r, f in zip(reports, files, strict=True)
            if (r["protocol"], r["estimate"]) == (protocol, regime)
        ]
        a.sort(
            key=lambda pair: max(
                (abs(e["fractional_change"]) for e in pair[0]["verified_events"]),
                default=pair[0]["primary_with_3_orders_fraction"],
            )
        )
        for i in sorted({0, len(a) // 2, len(a) - 1}):
            r, f = a[i]
            measure(f, args.out / f"{protocol}-{regime}-{f.stem}.png")


# speed-inspect (was writing/slides/2026-11-28_generator-week/inspect_speed_abstentions.py)
BPF = np.arange(135.0, 200.01, 0.25)
INSPECT_ORDERS = np.arange(2, 10)


def fixed_combs(z, sep, f):
    """Multiple persistent orders on each candidate, without winner selection."""
    df = f[1]
    p = BPF[:, None] * INSPECT_ORDERS[None, :]
    center_bin = np.rint(p / df).astype(int)
    # Retain strong independently corroborated lines near each proposed fixed
    # frequency. High orders tolerate narrow-band microvariation (about 1%).
    off = np.arange(-12, 13)
    bins = center_bin[..., None] + off
    ok = np.abs(bins * df - p[..., None]) <= np.maximum(3.7, p[..., None] * 0.011)
    common = np.partition(sep, -2, axis=0)[-2]
    third = np.tile(np.arange(len(common))[:, None], (1, 3))
    chunks = np.array_split(third[:, 0], 3)
    candidates = []
    for j, f0 in enumerate(BPF):
        cols = bins[j]
        a = common[:, cols]
        tested = np.where(ok[j], a, -31)
        k = tested.argmax(axis=-1)
        t = np.arange(len(common))[:, None]
        line = cols[np.arange(len(INSPECT_ORDERS))[None, :], k]
        h = np.take_along_axis(tested, k[..., None], axis=-1)[..., 0]
        center = h
        left, right = common[t, line - 1], common[t, line + 1]
        delta = np.clip(
            0.5 * (left - right) / np.minimum(left + right - 2 * center, -1e-4), -0.5, 0.5
        )
        measured = (line + delta) * df / INSPECT_ORDERS
        in_band = abs(measured - f0) / f0 <= 0.014
        visible = (h >= 6) & in_band
        counts = np.asarray([visible[s].mean(axis=0) for s in chunks])
        observed = []
        for k, order in enumerate(INSPECT_ORDERS):
            use = visible[:, k]
            if counts[:, k].min() < 0.72:
                continue
            lo, mid, hi = np.percentile(measured[use, k], [10, 50, 90])
            prominence = np.median(h[use, k])
            spread = (hi - lo) / mid
            if spread > 0.024 or prominence < 8.0:
                continue
            observed.append((k, int(order), mid, spread, prominence))
        if len(observed) < 3:
            continue
        use = np.array([x[0] for x in observed])
        votes = (sep[:, t, line][:, :, use] >= 6) & visible[None, :, use]
        joint = (votes.sum(axis=2) >= 3).sum(axis=0) >= 2
        coverage = [float(joint[s].mean()) for s in chunks]
        median_line = float(np.median([x[2] for x in observed]))
        if np.min(coverage) < 0.66 or any(
            abs(x[2] - median_line) / median_line > 0.012 for x in observed
        ):
            continue
        strength = float(
            np.min(coverage) + 0.025 * len(observed) + 0.006 * np.median([x[4] for x in observed])
        )
        candidates.append(
            {
                "period_hz": round(median_line, 2),
                "orders": [x[1] for x in observed],
                "max_per_order_p90_p10": round(float(max(x[3] for x in observed)), 4),
                "joint_time_thirds": [round(x, 3) for x in coverage],
                "strength": round(strength, 4),
                "_joint": joint,
            }
        )
    selected = []
    for q in sorted(candidates, key=lambda q: -q["strength"]):
        if all(abs(x["period_hz"] - q["period_hz"]) > 2.9 for x in selected):
            concurrent = [round(float((x["_joint"] & q["_joint"]).mean()), 3) for x in selected]
            if concurrent:
                q["concurrent_with_previous_fraction"] = concurrent
            selected.append(q)
        if len(selected) == 3:
            break
    for q in selected:
        q.pop("_joint")
    return selected


def analyze(e):
    path, r = e
    with np.load(path, allow_pickle=False) as n:
        key = str(n["key"])
        ds = str(n["dataset"])
        prior = str(n["prior"])
        t, f, spec, rails = (n[x] for x in ("t", "f", "spec", "rails"))
        duration = float(n["duration"])
    assert r["key"] == key and r["dataset"] == ds
    kind = capture_type(ds, key)
    z, sep, common = prep(spec, rails, f, ds, kind)
    score, _ = emission(common, f)
    combs = fixed_combs(z, sep, f) if ds == UAVIR else []
    # FFT pixels at the actual time centers; decimate long display arrays only,
    # after computing the fixed-frequency evidence from all frames.
    stride = max(1, len(t) // 650)
    bound = (PERIOD >= 125) & (PERIOD <= 212) if ds == UAVIR else (PERIOD >= 60) & (PERIOD <= 500)
    lim = (f >= 80) & (f < 1550)
    return {
        "dataset": ds,
        "key": key,
        "duration_s": duration,
        "prior": prior,
        "combs": combs,
        "t": t[::stride],
        "f": f[lim],
        "multiple_view": common[::stride][:, lim].astype(np.float16),
        "p": PERIOD[bound],
        "spacing": score[::stride][:, bound].astype(np.float16),
        "kind": kind,
    }


def control_index(cache):
    for dataset, identifiers in (
        (UAVIR, ("20241115_093128", "20241115_103931", "20241115_124759", "20241115_114905")),
    ):
        for ident in identifiers:
            path = cache / dataset / (ident + ".npz")
            with np.load(path, allow_pickle=False) as n:
                yield (path, {"dataset": dataset, "key": str(n["key"])})


def sheets(rows, out, ident, page_size, ncols):
    import matplotlib.pyplot as plt

    for page, beg in enumerate(range(0, len(rows), page_size), 1):
        block = rows[beg : beg + page_size]
        nrows = (len(block) + ncols - 1) // ncols
        fig = plt.figure(figsize=(10.7 if ncols == 2 else 13.2, 2.3 * nrows), layout="constrained")
        outer = fig.add_gridspec(nrows, ncols)
        for j, r in enumerate(block):
            sub = outer[j // ncols, j % ncols].subgridspec(
                2, 1, height_ratios=(1.6, 1.0), hspace=0.025
            )
            ax = fig.add_subplot(sub[0, 0])
            bx = fig.add_subplot(sub[1, 0], sharex=ax)
            duration, t, f, p = r["duration_s"], r["t"], r["f"], r["p"]
            title = r["key"].split("/")[-1]
            a = r["multiple_view"].T
            b = r["spacing"].T
            ax.imshow(
                a,
                origin="lower",
                aspect="auto",
                extent=(t[0], t[-1], f[0], f[-1]),
                cmap="magma",
                vmin=1,
                vmax=19,
            )
            bx.pcolormesh(t, p, b, shading="nearest", cmap="magma", vmin=4, vmax=20)
            for q in r["combs"]:
                bx.axhline(q["period_hz"], color="#71efe0", lw=0.5, alpha=0.8)
            desc = "; ".join(
                f"{q['period_hz']:.1f} Hz ({len(q['orders'])} ord., {min(q['joint_time_thirds']):.0%})"
                for q in r["combs"][:2]
            )
            ax.set_title(title + (f" · {desc}" if desc else ""), fontsize=8)
            ax.set_yticks([400, 800, 1200])
            ax.tick_params(labelsize=6, labelbottom=False)
            bx.set(xlim=(0, duration))
            bx.tick_params(labelsize=6)
            if ident.startswith("outdoor"):
                bx.set_yscale("log")
                bx.set_yticks([100, 200, 400], labels=["100", "200", "400"])
            else:
                bx.set_yticks([140, 160, 180, 200])
            r["contact_sheet"] = f"{ident}-{page:02d}.jpg"
        fig.savefig(out / f"{ident}-{page:02d}.jpg", dpi=145, pil_kwargs={"quality": 91})
        plt.close(fig)


def speed_inspect(args):
    """Render every speed abstention from the GPFS per-channel spectrum cache.

    Mast evidence scores fixed-frequency combs, independent of which family is
    strongest at a given time. A horizontal comb is evidence of quasi-steady
    rotor-like tones, not proof of four constant shafts. The contact sheets retain
    the full time axis and are used to distinguish actual bends from rank swaps.
    """
    import matplotlib

    matplotlib.use("Agg")
    inp = json.loads(args.abstentions.read_text())
    if args.new_mast_only:
        inp = [
            r
            for r in inp["cases"].values()
            if r["dataset"] == UAVIR
            and r.get("survey_regime") == "unknown"
            and "manual_spectrum_review" not in r
        ]
        if len(inp) != 32:
            raise ValueError(f"expected 32 newly unresolved mast takes, found {len(inp)}")
    jobs = []
    for r in sorted(inp, key=lambda x: (x["dataset"], x["key"].split("/")[-1])):
        jobs.append((args.cache / r["dataset"] / (r["key"].split("/")[-1] + ".npz"), r))
    with ProcessPoolExecutor(6) as pool:
        reports = list(pool.map(analyze, jobs))
        controls = [] if args.new_mast_only else list(pool.map(analyze, control_index(args.cache)))
    for ident, data in (
        ("mast", [r for r in reports if r["kind"] == "mast_hover"]),
        ("outdoor", [r for r in reports if r["kind"] == "dresden"]),
        ("invalid", [r for r in reports if r["kind"] == "chamber_transit"]),
        ("controls", controls),
    ):
        compact = ident == "mast" and not args.new_mast_only
        sheets(data, args.out, ident, 12 if compact else 8, 3 if compact else 2)
    keep = {"dataset", "key", "duration_s", "prior", "combs", "kind", "contact_sheet"}
    rows = [{k: v for k, v in r.items() if k in keep} for r in reports + controls]
    (args.out / "fixed-lines.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Rendered {len(reports)} abstentions + {len(controls)} controls", flush=True)


# speed-other (was writing/slides/2026-11-28_generator-week/prepare_speed_other.py)
SHORT = {
    "AIRA-UAS-frames",
    "ANU-drone-motor-current-frames",
    "DREGON-frames",
    "Salford-DroneNoise-frames",
    "SDU-DroneBatArray-frames",
    "SPCUP19-frames",
}
LONG = {"D3SET-frames", "IDMT-Berne-frames", "QMUL-bird-drone-frames", "QMUL-insitu-aerial-frames"}
CONTROLS = {
    "AIRA-UAS-frames": {"onboard/flight/flight_vertical/Protocol1/Recording5"},
    "ANU-drone-motor-current-frames": {"onboard/rotors_off/room-noise_control/Room_noise"},
    "DREGON-frames": {"motor_allMotors_70"},
    "SDU-DroneBatArray-frames": {"other/rotors_off/system_noise_floor/Noisefloor"},
    "Salford-DroneNoise-frames": {"external/flight/m3_hover/Ed_M3_10_H00_Y_C_nw/ev1"},
    "SPCUP19-frames": {"Maverick__4", "Idea_ssu__up_down_1"},
}


def primary(dataset, key, nch):
    if key.startswith("ChuMS__"):
        return 7  # team's center microphone, Fig. 2 and Table 2, greatest OASPL
    if dataset == "Salford-DroneNoise-frames" and nch == 9:
        return 4  # M5, the ground-array center
    return 0


def windows(dataset, duration):
    if dataset == "IDMT-Berne-frames":
        return [
            (float(start + lag), float(min(start + lag + 7, duration)))
            for start in range(0, math.ceil(duration), 30)
            for lag in (3, 17)
            if start + lag + 2 <= duration
        ]
    if "QMUL" in dataset:
        return [
            (float(t), min(t + 10.0, duration))
            for t in range(0, math.ceil(duration), 24)
            if t + 2 <= duration
        ]
    if dataset == "D3SET-frames":
        return [
            (float(t), min(t + 24.0, duration))
            for t in range(0, math.ceil(duration), 24)
            if t + 0.5 <= duration
        ]
    return [(0.0, duration)]


def frame_spectra(x, native_rate, ultrasonic):
    from scipy import fft, signal
    from scipy.signal.windows import hann

    rate = 48000 if ultrasonic else 8000
    gcd = math.gcd(rate, native_rate)
    if rate != native_rate:
        x = signal.resample_poly(x, rate // gcd, native_rate // gcd)
    # 0.34-s Hann, 0.12-s spacing, zero-padded to at most 1-Hz bins.
    n, hop = round(0.34 * rate), round(0.12 * rate)
    g = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    nfft = cast(int, fft.next_fast_len(rate))
    raw = cast(np.ndarray, fft.rfft(g * hann(n, sym=False).astype("f4"), n=nfft))
    fq = np.fft.rfftfreq(nfft, 1 / rate)
    hi = int(np.searchsorted(fq, 19500 if ultrasonic else 2500))
    db = 20 * np.log10(np.maximum(np.abs(raw[:, :hi]), 1e-20)).astype("f4")
    t = (np.arange(len(g)) * hop + n / 2) / rate
    return db, fq[:hi], t


def diagnostics(db, fq):
    from scipy import ndimage

    bin_hz = fq[1] - fq[0]
    # Low percentile removes broad wind/room coloration, preserving tonal ridges.
    floor = ndimage.percentile_filter(db, 40, size=(1, round(41 / bin_hz)), mode="nearest")
    prom = db - floor
    # Test up to 9 consecutive orders. Keep scores and raw maps; do not confuse a
    # score maximum with an identified single shaft (an alias or crossing is possible).
    candidate = np.arange(40, 552, 0.5)
    orders = np.arange(1, 10)
    bins = np.rint(candidate[:, None] * orders[None, :] / bin_hz).astype(int)
    usable = (bins < len(fq) - 3) & (bins >= 40)
    peak = ndimage.maximum_filter1d(prom, size=5, axis=1)
    values = peak[:, bins.clip(0, len(fq) - 1)]
    # Searching adjacent bins is useful under FM, but one high resonance cannot win.
    values = np.where(usable[None], np.clip(values, 0, 32), 0)
    best = np.sort(values, axis=-1)[..., -4:]
    # Include fourth harmonic's prominence as an explicit anti-single-line gate.
    score = 0.5 * best.mean(axis=-1) + 0.5 * best[..., 0]
    return prom, candidate, score


def as_hz_quantiles(values):
    return np.round(np.quantile(values, [0.1, 0.5, 0.9], axis=-1), 3).tolist()


def extra_tracks(sc, shard, dataset):
    fields = {
        "D3SET-frames": ("telemetry/bpf_label", "telemetry/is_flying", "telemetry/position_gps"),
        "DREGON-frames": ("motors_measured", "motors_command", "rps_refined"),
        "IDMT-Berne-frames": ("drone_pos",),
    }.get(dataset, ())
    out = {}
    for k in fields:
        ref = sc.series.get(k)
        if ref is None:
            continue
        a = np.frombuffer(
            shard.read(ref.data_offset, math.prod(ref.shape) * np.dtype(ref.dtype).itemsize),
            ref.dtype,
        )
        a = a.reshape(ref.shape, order="F" if ref.fortran else "C")
        stamps = sc.fields.get(ref.field + "#time.stamps")
        if stamps is None:
            continue
        from io import BytesIO

        stamp = (
            np.load(BytesIO(shard.read(*stamps)), allow_pickle=False) + ref.index_start_ticks
        ) / 1e9
        assert ref.time_axis is not None
        a = np.moveaxis(a, ref.time_axis, -1)
        out[k + "_times"] = stamp - sc.series["audio"].t_start_s
        out[k] = a.squeeze()
    return out


def other_analyse(idx, opener, key, stage, where, evidence):
    from data_processing.recording_annotations.scan import read_view, scan_sample

    loc, _ = where
    digest, size, _ = idx.parent_shards()[loc.shard]
    shard = opener.open(digest, size)
    try:
        fields = {name: (loc.offset + off, n) for name, off, n in loc.fields}
        sc = scan_sample(
            shard,
            loc.shard,
            key,
            fields,
            dataset=idx.dataset,
            version=idx.version,
            layout=idx.layout,
        )
        role = "audio"
        ref = sc.series[role]
        assert ref.rate_hz is not None and ref.n_time is not None  # a uniformly sampled Series
        nch = ref.n_channels
        mic = primary(idx.dataset, key, nch)
        ultrasonic = idx.dataset == "SDU-DroneBatArray-frames"
        sr = round(ref.rate_hz)
        length = ref.n_time / ref.rate_hz
        spans = windows(idx.dataset, length)
        start = ref.t_start_s
        times, dbs = [], []
        for a, b in spans:
            assert start is not None  # read_view needs a sample-clock origin
            pcm, t0 = read_view(shard, ref, start + a, start + b, [mic])
            db, fq, centers = frame_spectra(pcm[0], sr, ultrasonic)
            times.append(centers + (t0 - start))
            dbs.append(db)
        ts = np.concatenate(times)
        db = np.concatenate(dbs)
        prom, cand, score = diagnostics(db[:, :2500], fq[:2500])
        scores = score.max(axis=1)
        high = scores >= 10
        q = as_hz_quantiles(cand[score.argmax(axis=1)][high]) if high.any() else None
        # Prevent whole-record disjoint windows from being confused with continuous coverage.
        summary = dict(
            key=key,
            dataset=idx.dataset,
            version=idx.version,
            shard=digest,
            offset=ref.data_offset,
            role=role,
            channel=mic,
            native_rate=sr,
            duration_s=length,
            spans_s=spans,
            spectrum_frames=len(ts),
            candidates_ge10=int(high.sum()),
            top_candidate_p10_p50_p90_hz=q,
            top_score_p10_p50_p90_db=as_hz_quantiles(scores),
            source_speed_note=evidence["evidence"]["speed_regime"],
            release_speed=evidence["speed_regime"],
            motion=evidence["relative_motion"],
            record_detail=evidence.get("source_detail"),
            source_telemetry=sorted(
                k
                for k in sc.series
                if k.startswith("telemetry/") or k.startswith("motors_") or k == "rps_refined"
            ),
        )
        time_arrays = extra_tracks(sc, shard, idx.dataset)
        use = 2500 if not ultrasonic else len(fq)
        np.savez_compressed(
            stage / "spectra.npz",
            ts=ts.astype("f4"),
            fq=fq[:use].astype("f4"),
            # 0.5 dB quantization saves space, preserves spectrogram contrast.
            db=np.clip(np.rint((db[:, :use] - db.max()) * 2), -240, 0).astype("i2"),
            prominence=np.clip(np.rint(prom * 2), -60, 100).astype("i1"),
            comb=np.clip(np.rint(score * 2), 0, 100).astype("u1"),
            candidate=cand.astype("f4"),
            **time_arrays,
        )
        (stage / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
        print(
            json.dumps(
                {
                    k: summary[k]
                    for k in (
                        "dataset",
                        "key",
                        "candidates_ge10",
                        "spectrum_frames",
                        "top_candidate_p10_p50_p90_hz",
                    )
                }
            ),
            flush=True,
        )
    finally:
        shard.close()


def speed_other(opt):
    """Read the survey's pinned original primary audio and save diagnostic spectra on uni-cpu.

    The harmonic map is a candidate-generation aid, not an automatic speed label.
    In particular a dominant-comb switch, speech, electrical whine and external
    Doppler all need adjudication against the spectrum and acquisition protocol.
    """
    from data_processing.recording_annotations import open_release
    from data_processing.recording_annotations.scan import RemoteRanges, ShardOpener

    release = open_release(version=RELEASE)
    repo = release._repo
    remote = RemoteRanges.from_repository(repo)
    opener = ShardOpener([repo.cache.root, *opt.local_root], remote)
    for p in release.parents():
        if p.dataset not in (SHORT if opt.part == "short" else LONG):
            continue
        idx = release.index(p.dataset, p.version)
        with sqlite3.connect(release._db_path(p)) as conn:
            keys = {
                k
                for (k,) in conn.execute("""
                SELECT key FROM v_row WHERE has_audio=1 AND provenance_kind='recording'
                AND speed_regime='unknown' ORDER BY key
            """)
            } | CONTROLS.get(p.dataset, set())
        locations = idx.locations(sorted(keys))
        for i, key in enumerate(sorted(keys), 1):
            stage = opt.out / p.dataset / f"{i:03d}"
            stage.mkdir(parents=True, exist_ok=True)
            other_analyse(idx, opener, key, stage, locations[key], idx.record(key, windows=False))
    print(f"R2 GETs {remote.n_requests}; bytes {remote.n_bytes}", flush=True)


# wind-pcm (was writing/slides/2026-11-28_generator-week/prepare_wind_pcm.py)
def plain(value):
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 5) if np.isfinite(value) else None
    return value


def wind_measure(x, sr, start):
    from scipy.signal import spectrogram

    from data_processing.recording_annotations import wind

    y = wind._to_4k(x, sr)
    f, t, psd = spectrogram(y, fs=wind.FS, nperseg=400, noverlap=320, axis=-1)
    df = f[1] - f[0]
    power = [
        psd[:, (f >= lo) & (f < hi), :].sum(axis=1) * df
        for lo, hi in ((0, 20), (20, 50), (50, 100), (100, 190), (500, 1500))
    ]
    bands = wind._db(np.stack(power, axis=1))
    q = np.percentile(bands, [10, 50, 90], axis=-1).transpose(1, 2, 0)
    med = np.median(psd, axis=-1)
    peaks = [f[(p[(f >= 20) & (f < 500)]).argmax() + np.searchsorted(f, 20)] for p in med]
    return {"bands_dbfs_p10_p50_p90": q, "peak_20_500_hz": peaks}, (f, t + start, psd, bands)


def null_bands(x, sr):
    """Whole PCM diagnostic; worst microphone and burst duration, never an SPL claim."""
    from scipy.signal import spectrogram

    from data_processing.recording_annotations import wind

    y = wind._to_4k(x, sr)
    f, _, psd = spectrogram(
        y, fs=wind.FS, window="hann", nperseg=wind.NFFT, noverlap=wind.NFFT - wind.HOP, axis=-1
    )
    audible = (f >= 20) & (f < 2_000)
    lf = (f >= 20) & (f < 190)
    frames = psd.shape[-1]
    # Keep the unmasked ratio: it is an upper bound on non-harmonic LF energy.
    # Removing lines (next calculation) must not create a negative by masking bursts.
    total = psd[:, audible].sum(axis=1)
    unmasked = wind._db(psd[:, lf].sum(axis=1)) - wind._db(total)
    residual = np.empty_like(total)
    for a in range(0, frames, 31):
        b = min(a + 31, frames)
        spectrum = psd[:, :, a:b]
        mask = wind._line_mask(spectrum.mean(axis=-1))
        residual[:, a:b] = (spectrum[:, lf] * ~mask[:, lf, None]).sum(axis=1)
    ratio = wind._db(residual) - wind._db(total)
    p = np.percentile(ratio, [95, 99.5, 100], axis=-1).T
    uv = np.percentile(unmasked, [95, 99.5, 100], axis=-1).T
    full_scale = wind._db(total * (f[1] - f[0]))
    quiet_cut = np.percentile(full_scale, 10, axis=-1, keepdims=True)
    quiet_max = np.max(np.where(full_scale <= quiet_cut, ratio, -np.inf), axis=-1)
    max_burst_s = []
    for ch in ratio:
        edges = np.flatnonzero(np.diff(np.r_[False, ch > -8, False]))
        max_burst_s.append(float((edges[1::2] - edges[::2]).max(initial=0) * wind.HOP_S))
    return {
        "nonharmonic_lf_pct_db": p,
        "unmasked_lf_pct_db": uv,
        "quiet_lf_resid_max_db": quiet_max,
        "max_burst_s": max_burst_s,
        "n_frames": frames,
    }


def show_panel(path, panels, title):
    import matplotlib

    from data_processing.recording_annotations import wind

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(
        len(panels), 2, figsize=(9, 2.4 * len(panels)), squeeze=False, layout="constrained"
    )
    fig.suptitle(title, fontsize=9)
    for (label, (freq, time, psd, bands)), (ax, ax_t) in zip(panels, axes, strict=True):
        lf = freq <= 500
        levels = wind._db(psd[lf])
        hi = np.percentile(levels, 98.0)
        ax.pcolormesh(time, freq[lf], levels, shading="auto", cmap="magma", vmin=hi - 50, vmax=hi)
        ax.set(ylabel="Frequency (Hz)", xlabel="Role time (s)", title=label, ylim=(0, 500))
        ax_t.plot(time, np.max(bands[1:4], axis=0), label="max 20–190 Hz octave", lw=0.9)
        ax_t.plot(time, bands[4], label="500–1500 Hz", lw=0.9)
        lo = min(-95, np.percentile(bands[[1, 2, 3, 4]], 2))
        ax_t.set(xlabel="Role time (s)", ylabel="Band power (dBFS)", ylim=(lo, 0))
        ax_t.legend(fontsize=7, loc="upper right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze_row(row, shard, out):
    from data_processing.recording_annotations import wind
    from data_processing.recording_annotations.scan import finite_runs, read_view, scan_sample

    sample = scan_sample(
        shard,
        row["shard"],
        row["key"],
        row["fields"],
        dataset=row["dataset"],
        version=row["version"],
        layout=row["layout"],
    )
    notes, panels = {}, []
    for role, selection in row["roles"].items():
        ref = sample.audio_refs()[role]
        ids = selection["channels"]
        pos = sample.series.get("mic_pos")
        positions = None
        if role == "audio" and pos and pos.length <= 65536:
            arr = np.load(io.BytesIO(shard.read(pos.offset, pos.length)), allow_pickle=False)
            if arr.shape == (ref.n_channels, 3):
                positions = arr[ids]
        for start, stop in selection["windows"]:
            # The annotation windows are on the Series clock, not relative to its first sample.
            x, t = read_view(shard, ref, start, stop, ids)
            assert ref.rate_hz is not None  # read_view raises for unsampled Series
            for a, b in finite_runs(x, int(np.ceil(ref.rate_hz))):
                pcm = x[:, a:b]
                t0 = t + a / ref.rate_hz
                feat = wind.block_features(pcm, ref.rate_hz, {"mic_positions": positions})
                if isinstance(feat, str):
                    continue
                spec_notes, (freq, time, psd, bands) = wind_measure(pcm, ref.rate_hz, t0)
                notes.setdefault(role, []).append(
                    {
                        "start_s": t0,
                        "end_s": t + b / ref.rate_hz,
                        "channels": ids,
                        "spectral": spec_notes,
                        "blocks": feat["blocks"],
                    }
                )
                if row.get("null_cohort"):
                    notes[role][-1]["null_bands"] = null_bands(pcm, ref.rate_hz)
                    notes[role][-1]["lf_attenuated"] = feat["lf_attenuated"]
                if row["plot"] and len(notes[role]) == 1:
                    for ch in selection["plot_channels"]:
                        i = ids.index(ch)
                        panels.append(
                            (f"{role} · zero-based ch {ch}", (freq, time, psd[i], bands[i]))
                        )
    image = None
    if panels:
        image = row["id"] + ".png"
        show_panel(out / image, panels, f"{row['dataset']} · {row['key']}")
    return {
        "dataset": row["dataset"],
        "key": row["key"],
        "version": row["version"],
        "image": image,
        "roles": notes,
    }


def wind_pcm(args):
    """Read only listed PCM ranges on uni-cpu, and export spectral evidence, never PCM.

    Input (`stcmp_survey.py wind-evidence --pcm-plan`) binds each sample to the annotation
    release's source version and dload shard. The plot contrast is common within each
    role, never compared across separately calibrated recorders. The original wind/1
    block diagnostics and secondary 10-Hz-bin spectrogram/PSD are both retained.
    """
    from data_processing.recording_annotations.scan import RemoteRanges, ShardOpener
    from data_processing.streams import open_repository

    args.out.mkdir(parents=True, exist_ok=True)
    repository = open_repository()
    remote = RemoteRanges.from_repository(repository)
    opener = ShardOpener([repository.cache.root], remote)
    with (args.out / "pcm.jsonl").open("w") as fout:
        for row in json.loads(args.plan.read_text()):
            if args.datasets and row["dataset"] not in args.datasets:
                continue
            with_closed = opener.open(row["digest"], row["shard_bytes"])
            try:
                answer = analyze_row(row, with_closed, args.out)
                print(json.dumps(plain(answer), allow_nan=False), file=fout, flush=True)
                print(
                    row["dataset"],
                    row["key"],
                    list(answer["roles"]),
                    remote.n_bytes,
                    "ranged bytes",
                    flush=True,
                )
            finally:
                with_closed.close()


# wind-remaining-plan / wind-remaining-scan (was writing/slides/2026-11-28_generator-week/prepare_wind_remaining.py)
# 31 hops per approximately 2-s tonal-mask block. Use six blocks per range,
# and 128 ms of each neighbouring range (wind.FRAME_S) to cover boundary frames and resampling.
N_BLOCK = 31
MIN_DURATION = 1.0
PEAK_LIMIT = -9.0


def plan(path, overlay_path):
    from stcmp_survey import live_channels, roles, source_groups

    from data_processing.streams import open_repository

    overlay = {(r["dataset"], r["key"]): r["value"] for r in json.loads(overlay_path.read_text())}
    repo = open_repository()
    manifests, groups = {}, []
    for dataset, key, records, idx in source_groups():
        if dataset in {"AIRA-UAS-frames", "SDU-DroneBatArray-frames"}:
            continue  # separately scanned whole on uni-cpu
        records = [stored(r) for r in records]
        states = {r["wind"] for r in records}
        base = next(iter(states)) if len(states) == 1 else "discordant"
        if overlay.get((dataset, key), base) != "unknown":
            continue
        observations = []
        for record in records:
            ds, version, source_key = (record[k] for k in ("dataset", "version", "key"))
            if (ds, version) not in manifests:
                manifests[ds, version] = repo.manifest(ds, version)
            manifest = manifests[ds, version]
            loc, info = idx.locate(source_key)
            if loc is None:
                raise ValueError(f"Missing source locator for {ds}@{version} {source_key}")
            shard = manifest.shards[loc.shard]
            role_hints = {}
            for _, role, _, result in roles([record]):
                cs = sorted(
                    live_channels(result),
                    key=lambda c: (c.get("tilt_p90_db") or -100),
                    reverse=True,
                )
                role_hints[role] = {
                    "channels": [c["channel"] for c in cs],
                    "level": max((c.get("tilt_p90_db") or -100 for c in cs), default=-100),
                    "attenuated": [c["channel"] for c in cs if c["lf_attenuated"]],
                    "valid_spans": (record.get("role_valid_spans_s") or {}).get(role)
                    or (
                        record.get("valid_spans_s")
                        if role == (record.get("tach_role") or "audio")
                        else None
                    ),
                }
            observations.append(
                {
                    "dataset": ds,
                    "version": version,
                    "key": source_key,
                    "layout": info.get("layout"),
                    "shard": loc.shard,
                    "digest": shard.digest,
                    "shard_bytes": shard.size,
                    "fields": {f: [loc.offset + o, n] for f, o, n in loc.fields},
                    "hints": role_hints,
                }
            )
        observations.sort(
            key=lambda rec: max((v["level"] for v in rec["hints"].values()), default=-100),
            reverse=True,
        )
        groups.append({"dataset": dataset, "key": key, "records": observations})
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in groups))
    print(
        f"Prepared {len(groups)} groups / {sum(len(g['records']) for g in groups)} original recorders"
    )


def spectra(x, sr, origin, lo, hi, span_start, span_end):
    from scipy.signal import spectrogram

    from data_processing.recording_annotations import wind

    y = wind._to_4k(x, sr)
    if y.shape[-1] < wind.NFFT:
        return None
    f, t, psd = spectrogram(
        y, fs=wind.FS, window="hann", nperseg=wind.NFFT, noverlap=wind.NFFT - wind.HOP, axis=-1
    )
    t += origin
    keep = (t >= lo - 1e-6) & (t < hi - 1e-6) & (t >= span_start) & (t <= span_end)
    t, psd = t[keep], psd[:, :, keep]
    if not len(t):
        return None
    audible = (f >= 20) & (f < 2_000)
    lf = (f >= 20) & (f < 190)
    total = psd[:, audible].sum(axis=1)
    # Use the 2-s block tonal mask, stable across the incoming chunk's viewing order.
    residual = np.empty_like(total)
    for a in range(0, len(t), N_BLOCK):
        b = min(a + N_BLOCK, len(t))
        chunk = psd[:, :, a:b]
        mask = wind._line_mask(chunk.mean(axis=-1))
        residual[:, a:b] = np.sum(chunk[:, lf] * ~mask[:, lf, None], axis=1)
    df = f[1] - f[0]
    db = wind._db(total * df)
    ratio = wind._db(residual) - wind._db(total)
    # Only exclude PCM zeros / numerical silence; quiet nonzero frames stay.
    valid = total * df > wind.SILENT_POWER
    return t, ratio, db, valid


def role_spans(ref, hint):
    a, b = ref.t_start_s, ref.t_end_s
    return [
        (max(a, x), min(b, y))
        for x, y in (hint.get("valid_spans") or [(a, b)])
        if min(b, y) > max(a, x)
    ]


def scan_role(shard, ref, hint):
    from data_processing.recording_annotations import wind
    from data_processing.recording_annotations.scan import read_view

    hop, pad = wind.HOP_S, wind.FRAME_S
    chunk = hop * N_BLOCK * 6
    channels = list(range(ref.n_channels))
    if not channels or ref.rate_hz < 3100:
        return {"status": "unsupported_band_or_channels"}
    spans = role_spans(ref, hint)
    declared = sum(y - x for x, y in spans)
    if declared < MIN_DURATION:
        return {"status": "too_short", "duration_s": declared}
    # Start with the loudest measured LF channel and a central chunk. If that
    # rejects the negative, no other channel or sample range is needed.
    first = [c for c in hint.get("channels", ()) if c in channels][:1] or [channels[0]]
    other = [c for c in channels if c not in first]
    segments = [
        (a, b, float(lo), min(b, float(lo + chunk)))
        for a, b in spans
        for lo in np.arange(a, b, chunk)
    ]
    order = sorted(range(len(segments)), key=lambda i: abs(i - len(segments) // 2))
    pieces = {}
    processed = 0.0
    for j in order:
        a, b, lo, hi = segments[j]
        for ids in (first, other) if j == order[0] and other else (channels,):
            x, t = read_view(shard, ref, max(a, lo - pad), min(b, hi + pad), ids)
            processed += (hi - lo) * len(ids)
            if not np.isfinite(x).all():
                finite = np.asarray(np.isfinite(x).all(axis=0))
                # A documented/cropped boundary is allowed to cost at most 0.5%
                # of a take; neither long gaps nor invalid internal spans can pass.
                if not finite.any():
                    return {"status": "incomplete_pcm", "channel_seconds": processed}
                nz = np.flatnonzero(finite)
                begin, end = int(nz[0]), int(nz[-1] + 1)
                if (
                    not finite[begin:end].all()
                    or (len(finite) - (end - begin)) / ref.rate_hz > 0.005 * declared
                ):
                    return {"status": "incomplete_pcm", "channel_seconds": processed}
                x, t = x[:, begin:end], t + begin / ref.rate_hz
            result = spectra(x, ref.rate_hz, t, lo, hi, a, b)
            if result is None:
                continue
            time, ratio, db, valid = result
            i, k = np.unravel_index(np.argmax(np.where(valid, ratio, -np.inf)), ratio.shape)
            if valid[i, k] and ratio[i, k] > PEAK_LIMIT:
                return {
                    "status": "non_negligible_lf",
                    "channel": ids[i],
                    "frame_s": time[k],
                    "residual_relative_db": ratio[i, k],
                    "observed_power_dbfs": db[i, k],
                    "channel_seconds": processed,
                }
            for i, c in enumerate(ids):
                pieces.setdefault(c, []).append((j, ratio[i, valid[i]], db[i, valid[i]]))
    # An incomplete read (short/empty/silent/gapped channel) does not count as
    # evidence of clean audio, and known LF attenuation is never a negative.
    if hint.get("attenuated"):
        return {
            "status": "known_lf_attenuation",
            "channels": hint["attenuated"],
            "channel_seconds": processed,
        }
    maxima = np.full(4, -np.inf)
    cov = declared
    for c in channels:
        data = sorted(pieces.get(c, []), key=lambda v: v[0])
        if not data:
            return {"status": "incomplete_pcm", "channel": c, "channel_seconds": processed}
        ratio = np.concatenate([p[1] for p in data])
        power = np.concatenate([p[2] for p in data])
        covered = len(ratio) * hop + pad
        if covered < 0.995 * declared - pad or len(ratio) < MIN_DURATION / hop:
            return {
                "status": "incomplete_pcm",
                "channel": c,
                "coverage_s": covered,
                "channel_seconds": processed,
            }
        cov = min(cov, covered)
        p95, p995, peak = np.percentile(ratio, [95, 99.5, 100])
        quiet = ratio[power <= np.percentile(power, 10)].max()
        maxima = np.maximum(maxima, (p95, p995, peak, quiet))
    p95, p995, peak, quiet = maxima
    if p95 > -18 or p995 > -12 or peak > PEAK_LIMIT or quiet > -11:
        return {
            "status": "non_negligible_lf",
            "residual_p95_db": p95,
            "residual_p995_db": p995,
            "residual_relative_db": peak,
            "quiet_peak_db": quiet,
            "channel_seconds": processed,
        }
    return {
        "status": "no_audible_buffeting",
        "duration_s": cov,
        "n_channels": len(channels),
        "residual_p95_db": p95,
        "residual_p995_db": p995,
        "residual_peak_db": peak,
        "quiet_peak_db": quiet,
        "channel_seconds": processed,
        "support": "source-declared valid spans"
        if hint.get("valid_spans")
        else "whole released role",
    }


def scan_group(group, opener):
    from data_processing.recording_annotations.scan import scan_sample

    measurements = []
    for row in group["records"]:
        with closing(opener.open(row["digest"], row["shard_bytes"])) as shard:
            sample = scan_sample(
                shard,
                row["shard"],
                row["key"],
                row["fields"],
                dataset=row["dataset"],
                version=row["version"],
                layout=row["layout"],
            )
            available = sample.audio_refs()
            if not available:
                measurements.append({"status": "no_original_audio", "recording": row["key"]})
                continue
            for role, ref in sorted(
                available.items(),
                key=lambda kv: row["hints"].get(kv[0], {}).get("level", -100),
                reverse=True,
            ):
                result = scan_role(shard, ref, row["hints"].get(role, {}))
                measurements.append(
                    {
                        "recorder_dataset": row["dataset"],
                        "recorder_version": row["version"],
                        "recording": row["key"],
                        "role": role,
                        **result,
                    }
                )
                if result["status"] == "non_negligible_lf":
                    return {
                        "dataset": group["dataset"],
                        "key": group["key"],
                        "state": "non_negligible_lf",
                        "measures": measurements,
                        "all_roles_exhausted": False,
                    }
    states = {r["status"] for r in measurements}
    state = (
        "no_audible_buffeting"
        if states == {"no_audible_buffeting"}
        else ",".join(sorted(states - {"no_audible_buffeting"})) or "no_original_audio"
    )
    return {
        "dataset": group["dataset"],
        "key": group["key"],
        "state": state,
        "measures": measurements,
        "all_roles_exhausted": True,
    }


def scan(path, output, partition, workers):
    from data_processing.recording_annotations.scan import RemoteRanges, ShardOpener
    from data_processing.streams import open_repository

    idx, parts = map(int, partition.split("/"))
    if not 0 <= idx < parts:
        raise ValueError(f"expected 0 <= partition < count: {partition}")
    groups = [
        json.loads(line) for j, line in enumerate(path.read_text().splitlines()) if j % parts == idx
    ]
    repo = open_repository()
    remote = RemoteRanges.from_repository(repo)
    opener = ShardOpener([repo.cache.root, CACHE], remote)
    counters = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool, output.open("w") as f:
        for j, r in enumerate(pool.map(lambda group: scan_group(group, opener), groups), 1):
            f.write(json.dumps(plain(r), allow_nan=False) + "\n")
            f.flush()
            counters[r["state"]] = counters.get(r["state"], 0) + 1
            if j % 10 == 0 or j == len(groups):
                print(f"{j}/{len(groups)} {counters}; {remote.n_bytes} ranged bytes", flush=True)


def wind_remaining_plan(args):
    """Write the metadata-only scan plan of still-unknown wind groups (deck checkout, no PCM).

    Send the plan to uni-cpu and run `wind-remaining-scan --partition i/n` on it.
    """
    plan(args.path, args.overlay)


def wind_remaining_scan(args):
    """Stream original unknown groups on uni-cpu; fail the acoustic null conservatively.

    Input is a `wind-remaining-plan` file. All mics/roles are required for a
    negative. One measured above-threshold frame is enough to reject the negative;
    this never certifies wind or moves a take from unknown to a positive category.
    """
    scan(args.path, args.output, args.partition, args.workers)


# anu-probe (was writing/slides/2026-11-28_generator-week/probe-survey-anu-hardware.py)
ANU_FILES = {
    0: "27bed1a3c74936f451f789fba5d67683",
    110: "8ed829bd14d338e3ba7a5f4357eda1ff",
    200: "54e7178db36799f9eff1b94d51f5b782",
    320: "7b50121ccb0fbefb07a397e06ef6d719",
    410: "edd43db61b28a2abfcfa73906bd2e839",
    500: "e191096d612e8771cb298f82fd5e9ff1",
    600: "465c13fe332355ae4a27dc71bc967202",
    720: "d5f5a3efa321d6b6b6c4ca061d275918",
    810: "fe96bcc417ffcfdb6e12153d25126e2b",
    900: "65e8430ba6227e7ac4c6ab18fd60e679",
    990: "b3f161d49e15fa57ed93b512278aea73",
    1020: "79ccc05b251a38cbfdc5601477758ce1",
}
ARM_MICS = {"BB": [0, 1], "FB": [8, 9], "BA": [14, 15], "FA": [20, 21]}
ANU_SR = 48_000


def anu_spectra(root, current, md5):
    from scipy.io import loadmat
    from scipy.signal import welch

    path = root / (f"Recording_{current}mA.mat" if current else "Room_noise.mat")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "md5").hexdigest()
    if actual != md5:
        raise ValueError(f"{path}: MD5 {actual} does not match Zenodo {md5}")
    x = loadmat(path, variable_names=["Recording"])["Recording"]
    if x.ndim != 2 or x.shape[1] != 32:
        raise ValueError(f"{path}: unexpected shape {x.shape}")
    # Declared 48 kHz is a corpus inference. Comparison is on the native sample grid.
    mid = x.shape[0] // 2
    spectra = {}
    for arm, mics in ARM_MICS.items():
        f, power = welch(
            x[mid - 2 * ANU_SR : mid + 2 * ANU_SR, mics],
            fs=ANU_SR,
            nperseg=ANU_SR,
            noverlap=ANU_SR // 2,
            axis=0,
        )
        spectra[arm] = power.mean(axis=1)
    return f, spectra


def anu_probe(args):
    """Measure current-specific ANU spectra and arm-level sound from verified Zenodo matrices.

    Usage on uni-cpu: stcmp_survey_pcm.py anu-probe SOURCE_ROOT OUTPUT_DIR
    SOURCE_ROOT holds the original Zenodo 16196947 MAT files (not the impulse-response deposit).
    No assumption that an acoustic comb measures blade count, shaft identity, or silent propellers.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import find_peaks

    root, out = args.source_root, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    f, room = anu_spectra(root, 0, ANU_FILES[0])
    bands = [(40, 1800), (1800, 6000)]
    fig, axes = plt.subplots(4, 3, figsize=(12, 9), sharex=True, layout="constrained")
    summary = {}
    for ax, (current, checksum) in zip(axes.flat, ANU_FILES.items(), strict=True):
        _, psds = anu_spectra(root, current, checksum) if current else (f, room)
        for arm, p in psds.items():
            ax.plot(f, 10 * np.log10(np.maximum(p, 1e-30)), label=arm, lw=0.75)
        ax.set(xlim=(30, 1200), title=f"{current} mA" if current else "Motor-off control")
        row = {"md5": checksum, "bands": []}
        for low, high in bands:
            keep = (f >= low) & (f < high)
            signal = {arm: p[keep].sum() for arm, p in psds.items()}
            row["bands"].append(
                {
                    "hz": [low, high],
                    "dBFS": {a: round(float(10 * np.log10(p)), 2) for a, p in signal.items()},
                    "dB_over_room": {
                        a: round(float(10 * np.log10(p / room[a][keep].sum())), 2)
                        for a, p in signal.items()
                    },
                }
            )
        dom = max(psds, key=lambda a: psds[a][40:1800].sum())
        p = psds[dom]
        peaks, props = find_peaks(
            10 * np.log10(np.maximum(p[30:1200], 1e-30)), prominence=10, distance=6
        )
        order = np.argsort(props["prominences"])[-12:][::-1]
        row["strong_peaks_hz"] = f[30 + peaks[order]].tolist()
        row["strongest_low_band_arm"] = dom
        summary[current] = row
    axes.flat[0].legend(loc="upper right", fontsize="small")
    fig.supxlabel("Frequency (Hz; inferred 48 kHz sampling rate)")
    fig.supylabel("Welch PSD (dBFS / Hz), means of each under-motor mic pair")
    fig.savefig(out / "spectra.png", dpi=140)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "dataset": "https://zenodo.org/records/16196947",
                "units": "raw dBFS",
                "sampling_rate_hz_inferred": ANU_SR,
                "welch_nperseg": ANU_SR,
                "middle_seconds": 4,
                "arm_mics_one_based": {a: [m + 1 for m in pair] for a, pair in ARM_MICS.items()},
                "recordings": summary,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def command(name, func):
        doc = func.__doc__
        cmd = sub.add_parser(
            name,
            help=doc.splitlines()[0],
            description=doc,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        cmd.set_defaults(func=func, error=cmd.error)
        return cmd

    p = command("scene-pcm", scene_pcm)
    p.add_argument("family", choices=FAMILIES)
    p.add_argument("output", type=Path)
    p = command("scene-detail", scene_detail)
    p.add_argument("family", choices=["audrok", "idmt", "d3set"])
    p.add_argument("scans", type=Path)
    p.add_argument("out", type=Path)
    command("scene-motion", scene_motion)
    p = command("scene-sonar", scene_sonar)
    p.add_argument("output", type=Path)
    p = command("speed-extract", speed_extract)
    p.add_argument("dataset", choices=(AUDROK, UAVIR, DREGON))
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--roots", type=Path, nargs="*", default=[MIRROR, CACHE])
    p = command("speed-infer", speed_infer)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("dataset")
    p.add_argument("--preview", type=int)
    p.add_argument("--mast-band", action="store_true")
    p.add_argument("--takes", nargs="+")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p = command("speed-inspect", speed_inspect)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("abstentions", type=Path)
    p.add_argument("--new-mast-only", action="store_true")
    p = command("speed-other", speed_other)
    p.add_argument("part", choices=["short", "long"])
    p.add_argument("out", type=Path)
    p.add_argument("--local-root", type=Path, action="append", default=[])
    p = command("wind-pcm", wind_pcm)
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--datasets", nargs="+")
    p = command("wind-remaining-plan", wind_remaining_plan)
    p.add_argument("path", type=Path)
    p.add_argument("overlay", type=Path)
    p = command("wind-remaining-scan", wind_remaining_scan)
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--partition", required=True)
    p.add_argument("--workers", type=int, default=2)
    p = command("anu-probe", anu_probe)
    p.add_argument(
        "source_root",
        type=Path,
        help="original Zenodo 16196947 MAT files (not the impulse-response deposit)",
    )
    p.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
