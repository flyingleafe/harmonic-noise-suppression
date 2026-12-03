#!/usr/bin/env python3
"""Stage original native-role PCM supports and rate tracks for stationary-v4 fits.

Subcommands (former script in parentheses):
  avq         AVQ PCM and supported per-shaft trajectories (rig_stationary_stage.py)
  bench       AGH and KU Leuven bench supports (stationary_all_bench.py)
  das         DroneAudioSet same-distance supports (stationary_all_das.py)
  rare        Maverick, NSS, Salford and 3DR IRIS supports or survey (stationary_all_rare.py)
  agh-ladder  isolated AGH rotor-4 ladder analysis or staging (stationary_all_agh_ladder.py)
  dregon      DREGON all-motor take (stcmp_dregon.py)

Module-level imports are stdlib, numpy and scipy, which every former script
loaded (stationary_all_das through rig_four_das). data_processing,
multiscale_corpus and rig_four are imported inside the functions that use them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np
from scipy import signal
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import fftconvolve, find_peaks, istft, resample_poly, stft

# Pinned native annotation release read by every slice.
RELEASE = "497ea2c5828a6cac19dc23ceabe3e1c4340725265ad99c06bc0218108797cd10"
SR = 16000


def sha(values):
    return hashlib.sha256(values).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# AVQ ----------------------------------------------------------------------
AVQ_VERSION = "a37840cace1ef87cabcb6c1a3432c67ca942db12611bcca8bd9a782c88622caf"
SPANS = {
    "S1_seq1": ("archival", [(65, 77), (80, 90)], [(99, 111)]),
    "S1_seq2": ("archival", [(6, 22), (26, 42)], [(60, 72)]),
    "S1_seq3": ("vk", [(8, 18)], [(23, 35)]),
}
SECOND_TEST = {"S1_seq1": [(4, 16)], "S1_seq2": [(45, 53)], "S1_seq3": [(2, 6)]}


def stage_avq(guides: Path, out: Path, second_test: bool = False):
    from data_processing import recording_annotations as ra
    from data_processing.streams import open_repository

    r = ra.open_release(version=RELEASE, repo=open_repository())
    idx = r.index("AVQ", AVQ_VERSION)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, (kind, train, test) in SPANS.items():
        path = guides / f"multiscale_avq_{kind}" / f"{key}-assisted.json"
        guide = json.loads(path.read_text())
        tr = guide["track"]
        tg = np.array(tr["times_s"])
        rg = np.asarray(tr["rates_rps"], float)
        pg = np.array(tr["provenance"])
        ug = np.array(tr["uncertainty_rps"], float)
        assert guide["parent_version"] == AVQ_VERSION
        # Assign a reproducible anonymous operating-rank identity across settings.
        # Within each file retain the source guide's trajectories, including crossings.
        perm = np.argsort(np.nanmedian(rg[(tg >= train[0][0]) & (tg < train[-1][1])], axis=0))
        rg, ug, pg = (d[:, perm] for d in (rg, ug, pg))
        frame = next(r.frames(idx, [key]))[1]
        a = frame["audio"]
        x = np.asarray(a.data)
        fs = a.tindex.sr
        assert fs == 44100 and x.shape[0] == 8 and a.t_start == 0.0
        splits = [("test", SECOND_TEST[key])] if second_test else [("fit", train), ("test", test)]
        for split, spans in splits:
            for n, (start, end) in enumerate(spans):
                name = f"{key}-{'second' if second_test else split}-{n}"
                clip = x[:, int(start * fs) : int(end * fs)]
                audio = resample_poly(clip, 160, 441, axis=-1).astype("f4")
                expected_n = 16000 * (end - start)
                assert audio.shape == (8, expected_n)
                sel = (tg >= start) & (tg < end)
                ts = tg[sel] - start
                tracks = rg[sel].T.copy()
                assert np.isfinite(tracks).all() and ts[0] == 0.5 and ts[-1] == end - start - 0.5
                target = out / f"{name}.npz"
                np.savez(
                    target,
                    audio=audio,
                    rates=tracks,
                    times_s=ts,
                    sr=np.int32(16000),
                    uncertainty_rps=ug[sel].T,
                    provenance=pg[sel].T.astype("U20"),
                )
                rows.append(
                    dict(
                        case=key,
                        rig="AVQ",
                        id=name,
                        split=split,
                        file=target.name,
                        dataset="AVQ",
                        parent_version=AVQ_VERSION,
                        key=key,
                        start_s=start,
                        end_s=end,
                        sr=16000,
                        n_channels=8,
                        n_rotors=4,
                        blades=2,
                        native_sr=44100,
                        channel_indices=list(range(8)),
                        role="audio",
                        anonymous_track_order="source guide trajectories permuted once by train median shaft rate; no physical motor IDs",
                        permutation=perm.tolist(),
                        guide_kind=kind,
                        guide_sha256=sha(path.read_bytes()),
                        all_measured_centers=int(np.all(pg[sel] == "measured", axis=1).sum()),
                        total_centers=int(sel.sum()),
                        pcm_sha256=sha(audio.tobytes(order="C")),
                        rates_sha256=sha(tracks.tobytes(order="C")),
                        seed_edge_convention="interpolate shared supplied 1 Hz center rates; hold first/last 0.5 s only",
                        level_convention="source digital full scale unchanged",
                    )
                )
                print(name, audio.shape, np.median(tracks, axis=1).round(3), flush=True)
    (out / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("READY", out / "manifest.json", len(rows), flush=True)


def cmd_avq(args):
    """Freeze original AVQ PCM and supported per-shaft trajectories for stationary v4 fits.

    The flat supports in SPANS were selected on acoustic track availability, before
    seeing any rendering or fidelity score. Test PCM must not be used for fitting.
    """
    stage_avq(args.guides, args.out, args.second_test)


# Bench (AGH array, KU Leuven) ---------------------------------------------
PANEL = Path("results/rig_four_panel/bench/records.json")
REPLICATION = Path("results/rig_four_panel/bench-diagnostics/replication.json")
BENCH_ROOT = Path("/gpfs/scratch/acw592/hns-uni-publish-20261126")
MULTISCALE = BENCH_ROOT / "multiscale-20261127"
PLAN = MULTISCALE / "plans/f07a8422e9a816e7b1b30491dee9931a5f7fff956945582affa66745386fa305"
PCM = MULTISCALE / "rig-four-bench/pcm"
LOCAL_ROOTS = [
    BENCH_ROOT / "dload-cache",
    BENCH_ROOT / "releaseops/r2-mirror",
    Path("/gpfs/scratch/acw592/dload-cache"),
]
AGH_ARRAY = "AGH__ego-noise__mic_array__"
AGH_SINGLE = "AGH__ego-noise__single_rotors__"
AGH_SETTINGS = {"1": 80, "2": 60}
AGH_SINGLE_SETTINGS = (275, 225, 190, 160, 125, 160, 160, 160)
AGH_SINGLE_ROTORS = (4, 4, 4, 4, 4, 3, 2, 1)
KU_RPMS = (4000, 5000, 6000)
# The guard exceeds the span of the adjacent acoustic windows that predicted
# each center and is fixed before testing the external-reference gate.
KU_SPLIT = {4000: (24.0, 26.0), 5000: (18.8, 21.0), 6000: (18.1, 22.0)}
KU_REF_BANDS = ((125, 500), (500, 1500), (1500, 4000), (4000, 7600))
KU_REF_LAG_S = 0.0071
KU_GATE_DB = 3.0
KU_SUPPORT_S = 0.52
KU_MIN_GAP_S = 0.10
KU_FFT = 2048
KU_RESIDUAL_DB = -18.0
KU_DISAGREEMENT_DB = -17.0
KU_SPEECH_BANDS = (
    (65, 200),
    (200, 400),
    (400, 800),
    (800, 1600),
    (1600, 3200),
    (3200, 5400),
    (5400, 7350),
)


class Sources:
    def __init__(self, args):
        from multiscale_corpus import open_plan, plan_part

        self.cache = args.pcm_cache
        self.full_cache = args.data / "cache/ku_full17"
        self.full_cache.mkdir(parents=True, exist_ok=True)
        plan = open_plan(args.plan)
        self.parents = plan["parents"]
        self.rows = {
            r["key"]: r
            for part in plan["parts"]
            for r in plan_part(args.plan, part)
            if r["key"].startswith((AGH_ARRAY, AGH_SINGLE)) or "/RPM" in r["key"]
        }

    def audio(self, record, n_channels):
        from rig_four import cache_pcm

        row = self.rows[record["key"]]
        identity = ("dataset", "parent_version", "key", "role")
        if any(row[field] != record[field] for field in identity):
            raise ValueError(f"Panel and frozen plan disagree for {row['key']}")
        parent = self.parents[row["dataset"]]
        if n_channels == 17:
            # Historical KU PCM cache explicitly omitted ch17. Read the same
            # pinned parent sample from the raw shard with all source channels.
            # Keep the full frame in an independent cache and check that the
            # 16 onboard channels are bit-identical to the panel-analysis PCM.
            full_row = {**row, "channels": None}
            file = self.full_cache / (row["key"].replace("/", "-") + ".npz")
            if file.exists():
                with np.load(file, allow_pickle=False) as cached:
                    if cached["parent_version"].item() != row["parent_version"]:
                        raise ValueError(f"Foreign frame: {file}")
                    pcm, fs, t0 = cached["pcm"], float(cached["fs"]), float(cached["t0"])
                    channels = cached["channels"].tolist()
            else:
                # The legacy loader guards against accidentally widening KU;
                # use the native range reader below for the full frame.
                pcm, fs, t0, channels = full_leuven(full_row, parent)
                prior, prior_fs, prior_t0, prior_ch = cache_pcm(
                    row, parent, LOCAL_ROOTS, self.cache
                )
                if (prior_fs, prior_t0, prior_ch) != (fs, t0, list(range(16))):
                    raise ValueError(f"Unexpected KU historical cache metadata for {row['key']}")
                if not np.array_equal(prior, pcm[:16]):
                    raise ValueError(
                        f"KU full frame disagrees with historical cache for {row['key']}"
                    )
                with file.with_suffix(".tmp").open("wb") as stream:
                    np.savez(
                        stream,
                        pcm=pcm,
                        fs=fs,
                        t0=t0,
                        channels=channels,
                        parent_version=row["parent_version"],
                    )
                file.with_suffix(".tmp").replace(file)
        else:
            pcm, fs, t0, channels = cache_pcm(row, parent, LOCAL_ROOTS, self.cache)
        if (fs, t0, channels) != (44100, record["native_role_start_s"], list(range(n_channels))):
            raise ValueError(
                f"{row['key']}: wrong clock or channel ordering ({fs}, {t0}, {channels})"
            )
        return pcm, int(fs), t0


def full_leuven(row, parent):
    from multiscale_corpus import native_pcm

    from data_processing.recording_annotations.scan import RemoteRanges, ShardOpener, scan_sample
    from data_processing.streams import open_repository

    opener = ShardOpener(LOCAL_ROOTS, remote=RemoteRanges.from_repository(open_repository()))
    shard = opener.open(row["shard_sha256"], row["shard_bytes"])
    try:
        sample = scan_sample(
            shard,
            row["shard"],
            row["key"],
            row["fields"],
            dataset=row["dataset"],
            version=row["parent_version"],
            layout=row["layout"],
            fields_map=parent["fields_map"],
        )
        ref = sample.audio_refs()[row["role"]]
        # Native PCM refs always carry rate and start time; float(None) would fail anyway.
        assert ref.rate_hz is not None and ref.t_start_s is not None
        channels = list(range(ref.n_channels))
        return native_pcm(shard, ref, channels), float(ref.rate_hz), float(ref.t_start_s), channels
    finally:
        shard.close()


def resample(audio, fs):
    d = gcd(SR, fs)
    return resample_poly(audio, SR // d, fs // d, axis=-1).astype(np.float32, copy=False)


def levels_db(audio):
    return (10 * np.log10(np.maximum(np.mean(audio**2, axis=-1), 1e-20))).tolist()


@dataclass(frozen=True)
class Support:
    split: str
    start: float
    end: float
    track: dict
    rates: list


def stage(
    out, rig, record, pcm, fs, t0, mics, blades, setting, support, number, extra, ku_audio=None
):
    start = round((support.start - t0) * fs)
    end = round((support.end - t0) * fs)
    if not 0 <= start < end <= pcm.shape[-1]:
        raise ValueError(f"{record['key']}: support exceeds native samples")
    audio = resample(pcm[: len(mics), start:end], fs)
    comparison: dict[str, Any] = {}
    if ku_audio is not None:
        if ku_audio.cleaned.shape != audio.shape:
            raise ValueError("KU native/reference windows disagree after resampling")
        audio = ku_audio.cleaned
        if support.split == "test":
            comparison = dict(
                raw_audio=ku_audio.raw,
                predicted_speech=ku_audio.prediction,
                speech_reference=ku_audio.reference,
                reference_gate=ku_audio.gate,
                reference_hop_samples=KU_FFT // 4,
                reference_first_frame_s=ku_audio.first_frame_s,
            )
    if (
        not np.all(np.isfinite(audio))
        or len(mics) != len(audio)
        or np.any(np.ptp(audio, axis=-1) == 0)
    ):
        raise ValueError(f"{record['key']}: nonfinite or silent native channel")
    rates = np.asarray(support.rates, dtype=np.float32)
    if rates.shape != (4,) or not np.all(np.isfinite(rates)) or np.any(rates <= 0):
        raise ValueError(f"{record['key']}: invalid four-shaft acoustic rates")
    name = f"{rig}-{setting}-{support.split}-{number:03d}"
    file = out / f"{name}.npz"
    duration = audio.shape[-1] / SR
    rate_origin = support.track["provenance"]
    # The source evidence identifies a local block mean, not a framewise
    # observation. The zero-order hold merely supplies the generator clock.
    with file.with_suffix(".tmp").open("wb") as stream:
        np.savez(
            stream,
            audio=audio,
            sr=SR,
            rates=rates[:, None].repeat(2, axis=1),
            times_s=np.array([0.0, duration]),
            provenance=rate_origin,
            **comparison,
        )
    file.with_suffix(".tmp").replace(file)
    row = dict(
        id=name,
        rig=rig,
        key=record["key"],
        recording=record["recording"],
        split=support.split,
        setting=setting,
        file=file.name,
        dataset=record["dataset"],
        parent_version=record["parent_version"],
        role=record["role"],
        start_s=t0 + start / fs,
        end_s=t0 + end / fs,
        native_sample_range=[start, end],
        sr=SR,
        native_sr=fs,
        n_channels=len(mics),
        n_rotors=4,
        blades=blades,
        mics=mics,
        speed_setting_comparable=True,
        rates_rps=rates.tolist(),
        rate_observation=rate_origin,
        rate_evidence_span_s=support.track["bounds_s"],
        rate_time_model="local acoustic block mean held constant; no framewise telemetry",
        rms_dbfs_by_mic=levels_db(audio),
        npz_sha256=sha_file(file),
        **extra,
    )
    print(f"{name}: {row['start_s']:.3f}-{row['end_s']:.3f}s; {rates.round(3)}", flush=True)
    return row


def checked_manifest(out, rows, settings):
    for setting in settings:
        subset = [r for r in rows if r["setting"] == setting]
        if {r["split"] for r in subset} != {"fit", "test"}:
            raise ValueError(f"{setting}: needs fit and test samples")
        intervals = sorted(subset, key=lambda r: r["start_s"])
        for a, b in zip(intervals, intervals[1:]):
            if a["native_sample_range"][1] > b["native_sample_range"][0]:
                raise ValueError(f"Overlapping supports {a['id']} and {b['id']}")
            if a["split"] != b["split"] and b["start_s"] - a["end_s"] < KU_MIN_GAP_S:
                raise ValueError(f"Insufficient guard between {a['id']} and {b['id']}")
    write_json(out / "manifest.json", rows)
    print("READY", out / "manifest.json", len(rows), flush=True)


def agh_mono_constraints(replication):
    controls = []
    for source in sorted(read_json(replication), key=lambda row: row["key"]):
        key = source["key"]
        if not key.startswith(AGH_SINGLE):
            continue
        take = int(key[-1])
        scans = source["scans"]
        positive = {
            factor: [int(k) for k, _, db in scans["aliases"][factor]["base"] if db >= 14]
            for factor in ("2.0", "3.0")
        }
        false_split = any(
            candidate["false_split"] for candidate in scans["false_splits"]["screened"]
        )
        control = dict(
            key=key,
            dataset=source["dataset"],
            parent_version=source["parent_version"],
            recorder="separate external AKG C451 B mono; not the eight-electret array",
            original_setting=AGH_SINGLE_SETTINGS[take],
            documented_rotor=AGH_SINGLE_ROTORS[take],
            acoustic_fold_rps=scans["speeds"],
            scale_exclusive_orders_at_least_14_db=positive,
            false_split=false_split,
        )
        controls.append(control)
    if len(controls) != 8 or any(c["false_split"] for c in controls):
        raise ValueError("Incomplete or invalid AGH single-shaft negative split controls")
    return controls


def stage_agh(args, records, sources):
    out = args.data / "agh"
    out.mkdir(parents=True, exist_ok=True)
    rows, used, excluded = [], [], []
    controls = agh_mono_constraints(args.replication)
    for record in records:
        if record["dataset"] != "SPCUP19-frames":
            continue
        take = record["key"][-1] if record["key"].startswith(AGH_ARRAY) else None
        if take not in AGH_SETTINGS:
            excluded.append({k: record[k] for k in ("key", "evidence_class", "evidence")})
            continue
        tracks = record["track_samples"]
        if len(tracks) != 3 or any(
            t["provenance"] != "cross_heldout_block_mean" or len(t["rates_rps"]) != 4
            for t in tracks
        ):
            raise ValueError(f"{record['key']}: missing a corroborated block")
        pcm, fs, t0 = sources.audio(record, 8)
        for number, track in enumerate(tracks):
            start, end = track["bounds_s"]
            split = "test" if number == 2 else "fit"
            support = Support(split, start + 0.25, end - 0.25, track, track["rates_rps"])
            rows.append(
                stage(
                    out,
                    "agh",
                    record,
                    pcm,
                    fs,
                    t0,
                    list(range(8)),
                    3,
                    AGH_SETTINGS[take],
                    support,
                    number,
                    dict(
                        setting_basis="same stand and eight-mic array; source command units unspecified",
                        rotor_identity="anonymous within-take shaft order; no cross-take physical assignment",
                        heldout_order_counts=track["heldout_line_counts"],
                        audio_preparation="native PCM resampled, no gain",
                    ),
                )
            )
        used.append({k: record[k] for k in ("key", "evidence", "evidence_artifacts")})
    write_json(
        out / "prep_evidence.json",
        dict(
            panel_sha256=sha_file(args.panel),
            replication_sha256=sha_file(args.replication),
            provenance="native four-rotor array; acoustic rates are separate from annotation release",
            splitting="first two annotated blocks fit; third blind audio holdout; 0.5 s native sample guard",
            selected=used,
            excluded=excluded,
            isolated_mono_controls=controls,
            mono_use="positive shaft-order / blade-structure controls and negative false-split controls only; "
            "never array steering, dBFS targets, gain or learned speed-law samples. "
            "Mono controls are largely above the measured 40–53 rev/s four-rotor array range.",
        ),
    )
    checked_manifest(out, rows, AGH_SETTINGS.values())


def ku_reference_features(reference, fs):
    # Independent native-rate 32-ms monitor for the external microphone.
    win, hop = round(0.032 * fs), round(0.010 * fs)
    frames = np.lib.stride_tricks.sliding_window_view(reference, win)[::hop]
    p = abs(cast(np.ndarray, rfft(frames * np.hanning(win), axis=-1))) ** 2
    frequencies = rfftfreq(win, 1 / fs)
    bands = np.column_stack(
        [np.sum(p[:, (frequencies >= lo) & (frequencies < hi)], axis=1) for lo, hi in KU_REF_BANDS]
    )
    times = (np.arange(len(p)) * hop + win / 2) / fs
    db = 10 * np.log10(np.maximum(bands, 1e-20))
    baseline = np.quantile(db[(times >= 0.2) & (times <= 1.65)], 0.95, axis=0)
    return times + KU_REF_LAG_S, db - baseline, baseline


def ku_candidates(record, rpms, times, ref_delta):
    fit_end, test_start = KU_SPLIT[rpms]
    candidates = []
    for track in record["track_samples"]:
        if not track["rates_rps"]:
            continue
        a, b = track["bounds_s"]
        center = track["time_s"]
        # The track's nearest fit-side waveform reaches center +/- .98 s.
        # Neither a training support nor its acoustic rate evidence can look
        # into selected test audio, and vice versa.
        split = (
            "fit" if center + 0.98 <= fit_end else "test" if center - 0.98 >= test_start else None
        )
        if split is None:
            continue
        best = None
        for start in np.linspace(a, b - KU_SUPPORT_S, 7):
            end = start + KU_SUPPORT_S
            # At least the 16-ms analysis half width plus the channel-clock
            # variation is excluded on both edges when declaring silence.
            keep = (times >= start - 0.024) & (times <= end + 0.024)
            margins = np.max(ref_delta[keep], axis=0)
            key = float(max(margins)), abs(start + KU_SUPPORT_S / 2 - center)
            if best is None or key < best[0]:
                best = key, float(start), float(end), margins, int(np.sum(keep))
        assert best is not None  # linspace yields 7 starts, so best is always set
        score, start, end, margins, n = best
        diagnostics = dict(
            reference_silence_band_max_delta_db=margins.tolist(),
            reference_bands_hz=KU_REF_BANDS,
            reference_analysis_frames=n,
            reference_gate_db=KU_GATE_DB,
            reference_above_gate_frames=int(
                np.sum(
                    np.max(ref_delta[(times >= start - 0.024) & (times <= end + 0.024)], axis=1)
                    > KU_GATE_DB
                )
            ),
        )
        support = Support(split, start, end, track, track["rates_by_under_rotor_mic"])
        candidates.append((support, diagnostics))
    return candidates


def speech_stft(audio):
    return stft(
        audio, fs=SR, nperseg=KU_FFT, noverlap=KU_FFT * 3 // 4, boundary="zeros", padded=True
    )


def speech_db(power):
    return 10 * np.log10(np.maximum(power, 1e-20))


def reference_training(pcm, fs, fit_end):
    # The source authors report the first ~2 s as noise-only. This short
    # prefix is used for the self-noise floor, not a speech transfer target.
    px = resample(pcm[-1, round(0.2 * fs) : round(1.65 * fs)], fs)
    freqs, tx, z = speech_stft(px)
    floor = np.quantile(abs(z[:, (tx >= 0.075) & (tx <= 1.36)]) ** 2, 0.95, axis=1)
    bounds = np.linspace(2.7, fit_end - 0.04, 4)
    cross, energy, active = [], [], []
    for start, end in zip(bounds[:-1], bounds[1:]):
        _, times, z = speech_stft(resample(pcm[:, round(start * fs) : round(end * fs)], fs))
        ref = z[-1]
        p = abs(ref) ** 2
        # Only loud voiced/speech-dominant bins can teach the transfer. The
        # absolute floor prevents extreme weight in empty spectral regions.
        bright = np.maximum(floor, 1e-12)[:, None]
        weight = np.clip(1 - 16 * bright / np.maximum(p, 1e-20), 0, 1)
        weight[:, (times < 0.075) | (times > end - start - 0.075)] = 0
        cross.append(np.sum(z[:-1] * (ref.conj() * weight)[None], axis=-1))
        energy.append(np.sum(p * weight, axis=-1))
        active.append(int(np.sum((weight > 0.5).sum(axis=0) >= 20)))
    if min(active) < 15:
        raise ValueError(f"insufficient voiced transfer calibration, active frame counts: {active}")
    lags = np.arange(KU_FFT) / SR
    causal = np.clip((lags - 0.0035) / 0.0015, 0, 1) * np.clip((0.052 - lags) / 0.012, 0, 1)
    passband = np.clip((freqs - 55) / 35, 0, 1) * np.clip((7500 - freqs) / 300, 0, 1)

    def kernel(folds):
        power = np.sum(np.array(energy)[list(folds)], axis=0)
        numerator = np.sum(np.array(cross)[list(folds)], axis=0)
        h = cast(
            np.ndarray,
            irfft(numerator * passband / (power + 0.0004 * max(power)), n=KU_FFT, axis=-1),
        )
        return np.ascontiguousarray((h * causal)[..., : round(0.052 * SR)], dtype=np.float32)

    singleton = [kernel([i]) for i in range(3)]
    leave_one = [kernel([j for j in range(3) if j != i]) for i in range(3)]
    return floor, bounds, singleton, leave_one, kernel(range(3)), active


@dataclass(frozen=True)
class LeuvenAudio:
    raw: np.ndarray
    cleaned: np.ndarray
    prediction: np.ndarray
    reference: np.ndarray
    gate: np.ndarray
    first_frame_s: float


def coherent_projection(signal, expected):
    # Phase-sensitive per-band paired projection; not an oracle leakage
    # bound. The ±2-sample check allows the known small clock mismatch.
    y = cast(np.ndarray, rfft(signal, axis=-1))
    s = cast(np.ndarray, rfft(expected, axis=-1))
    frequencies = rfftfreq(signal.shape[-1], 1 / SR)
    pooled = np.zeros(signal.shape[0])
    for low, high in KU_SPEECH_BANDS:
        bins = (frequencies >= low) & (frequencies < high)
        cross = y[:, bins] * s[:, bins].conj()
        denom = np.sum(abs(s[:, bins]) ** 2, axis=-1)
        shifted = np.max(
            [
                abs(np.sum(cross * np.exp(2j * np.pi * frequencies[bins] * lag / SR), axis=-1))
                for lag in (-2, -1, 0, 1, 2)
            ],
            axis=0,
        )
        pooled += shifted**2 / np.maximum(denom, 1e-15)
    return speech_db(pooled / np.maximum(np.sum(abs(y) ** 2, axis=-1), 1e-15))


def ku_audio(pcm, fs, times, delta, support, quiet, training):
    floor, bounds, singleton, leave_one, all_fit, _ = training
    start, end = (round(s * fs) for s in (support.start, support.end))
    raw = resample(pcm[:-1, start:end], fs)
    reference = resample(pcm[-1, start:end], fs)
    if quiet:
        z = np.zeros_like(raw)
        return (
            LeuvenAudio(
                raw, raw, z, reference, np.zeros((KU_FFT // 2 + 1, 0), np.float32), start / fs
            ),
            {},
            True,
        )

    if support.split == "fit":
        # A support cannot teach its own subtraction: exclude the entire
        # training fold it lies in, plus the prediction/filter context.
        i = min(2, max(0, int(np.searchsorted(bounds, support.start, side="right") - 1)))
        if (i > 0 and support.start - 0.16 < bounds[i]) or (
            i < 2 and support.end + 0.16 > bounds[i + 1]
        ):
            return None, dict(rejection="straddles cross-fit calibration-fold guard"), False
        model = leave_one[i]
        alternatives = [singleton[j] for j in range(3) if j != i]
    else:
        model, alternatives = all_fit, leave_one
    # Independent prediction context, never borrowing test into fit. The
    # mask uses only ch17 at inference and fixed train-derived thresholds.
    left = max(0, start - round(0.14 * fs))
    right = min(pcm.shape[-1], end + round(0.09 * fs))
    ref = resample(pcm[-1, left:right], fs)
    _, grid, z = speech_stft(ref)
    broad = np.max(delta, axis=1)
    voice = np.interp(grid + left / fs + KU_REF_LAG_S, times, broad)
    p = abs(z) ** 2
    mask = np.clip(1 - 4 * np.maximum(floor, 1e-12)[:, None] / np.maximum(p, 1e-20), 0, 1)
    mask *= np.clip((voice - KU_GATE_DB) / 8, 0, 1)[None]
    _, driver = istft(z * mask, fs=SR, nperseg=KU_FFT, noverlap=KU_FFT * 3 // 4)
    begin = round((start - left) * SR / fs)
    crop = slice(begin, begin + raw.shape[-1])

    def predict(h):
        return fftconvolve(driver.astype(np.float32, copy=False)[None], h, axes=-1)[:, crop]

    prediction = predict(model)
    clean = raw - prediction
    raw_power = np.maximum(np.mean(raw**2, axis=-1), 1e-20)
    clean_power = np.maximum(np.mean(clean**2, axis=-1), 1e-20)
    raw_projected = coherent_projection(raw, prediction)
    clean_projected = coherent_projection(clean, prediction)
    disagreement = speech_db(
        np.max([np.mean((predict(h) - prediction) ** 2, axis=-1) for h in alternatives], axis=0)
        / clean_power
    )
    # Reject concerning estimates channel-by-channel; a clean under-rotor
    # channel must not conceal speech still present in the main array.
    passed = max(clean_projected) <= KU_RESIDUAL_DB and max(disagreement) <= KU_DISAGREEMENT_DB
    details = dict(
        raw_reference_projection_db_by_mic=raw_projected.tolist(),
        cleaned_residual_projection_db_by_mic=clean_projected.tolist(),
        transfer_cv_disagreement_db_by_mic=disagreement.tolist(),
        subtracted_prediction_db_rel_raw_by_mic=speech_db(
            np.mean(prediction**2, axis=-1) / raw_power
        ).tolist(),
        clean_minus_raw_db_by_mic=speech_db(clean_power / raw_power).tolist(),
        masked_reference_fraction=float(np.mean(mask > 0)),
    )
    return (
        LeuvenAudio(raw, clean, prediction, reference, mask.astype(np.float32), left / fs),
        details,
        passed,
    )


def ku_select(candidates, pcm, fs, times, delta, training):
    accepted, rejected = [], []
    for support, diagnostics in candidates:
        quiet = diagnostics["reference_above_gate_frames"] == 0
        audio, speech, passed = ku_audio(pcm, fs, times, delta, support, quiet, training)
        diagnostics.update(speech)
        diagnostics["audio_preparation"] = (
            "reference-quiet native PCM resampled, no speech subtraction"
            if quiet
            else "ch17 spectral gate and voiced-trained, cross-fitted causal speech subtraction"
        )
        if passed:
            accepted.append((support, diagnostics, audio))
        else:
            rejected.append(
                dict(
                    split=support.split,
                    source_center_s=support.track["time_s"],
                    best_support_s=[support.start, support.end],
                    **diagnostics,
                )
            )
    # Quiet PCM first, then corroborated rotor evidence, then the least
    # residual speech projection. Never oversample overlapping waveform.
    accepted.sort(
        key=lambda row: (
            row[1]["reference_above_gate_frames"] > 0,
            row[0].track["provenance"] != "cross_mic_order_time_measured",
            max(row[1].get("cleaned_residual_projection_db_by_mic", [-200.0])),
            row[0].start,
        )
    )
    selected = []
    for item in accepted:
        support = item[0]
        if all(
            support.start - other.end >= KU_MIN_GAP_S or other.start - support.end >= KU_MIN_GAP_S
            for other, _, _ in selected
        ):
            selected.append(item)
    return sorted(selected, key=lambda row: row[0].start), rejected


def stage_ku(args, records, sources):
    out = args.data / "kuleuven"
    out.mkdir(parents=True, exist_ok=True)
    if not args.probe:
        rows = []
    audit = {}
    for record in records:
        if record["dataset"] != "KULeuven-UAV-egonoise-frames":
            continue
        rpms = int(record["key"][-4:])
        pcm, fs, t0 = sources.audio(record, 17)
        times, delta, baseline = ku_reference_features(pcm[-1], fs)
        training = reference_training(pcm, fs, KU_SPLIT[rpms][0])
        times += t0
        candidates, rejected = ku_select(
            ku_candidates(record, rpms, times, delta), pcm, fs, times, delta, training
        )
        audit[rpms] = dict(
            key=record["key"],
            evidence_artifacts=record["evidence_artifacts"],
            native_source_channel_count=pcm.shape[0],
            silence_floor_db=baseline.tolist(),
            fit_limit_s=KU_SPLIT[rpms][0],
            holdout_start_s=KU_SPLIT[rpms][1],
            transfer_train_fold_edges_s=training[1].tolist(),
            transfer_train_bright_frames_by_fold=training[-1],
            accepted=[
                dict(
                    split=s.split,
                    bounds_s=[s.start, s.end],
                    rates_rps=s.rates,
                    source_center_s=s.track["time_s"],
                    **diag,
                )
                for s, diag, _ in candidates
            ],
            rejected=rejected,
        )
        print(
            f"KU {rpms}: {sum(s.split == 'fit' for s, _, _ in candidates)} fit supports, "
            f"{sum(s.split == 'test' for s, _, _ in candidates)} test supports; "
            f"{len(rejected)} contamination/fold-guard rejections",
            flush=True,
        )
        if args.probe:
            continue
        for number, (support, diag, audio) in enumerate(candidates):
            rows.append(
                stage(
                    out,
                    "kuleuven",
                    record,
                    pcm,
                    fs,
                    t0,
                    list(range(16)),
                    2,
                    rpms,
                    support,
                    number,
                    dict(
                        setting_basis="one fixed stand, same 16 on-body electrets/sound card and file scale; "
                        "consistent recorder gain assumed, not independently calibrated; "
                        "nominal laser speed is a mean from one rotor only",
                        blades_source="KU Leuven acquisition figure and parent metadata: two blades",
                        rotor_rows=[0, 1, 2, 3],
                        rate_localization_mics_one_based=[13, 14, 15, 16],
                        rate_fold=support.track["fold"],
                        reference_channel_one_based=17,
                        test_comparison=(
                            [
                                "raw_audio",
                                "audio",
                                "predicted_speech",
                                "speech_reference",
                                "reference_gate",
                            ]
                            if support.split == "test"
                            else None
                        ),
                        **diag,
                    ),
                    ku_audio=audio,
                )
            )
    evidence = dict(
        panel_sha256=sha_file(args.panel),
        channel_layout="ch1-12 under-body, ch13-16 under-rotor, ch17 excluded",
        doi="10.48804/PZAVUC",
        fit_audio="untouched reference-quiet or under-residual-limit ch17-subtracted candidate supports",
        test_audio="identical support-specific spectral gate with frozen fit-only FIR; "
        "GPFS NPZ retains raw resampled onboard, cleaned, predicted speech, "
        "same-crop ch17 and STFT mask on the padded reference context",
        silence_calibration="ch17 95th-percentile band and spectral power in source-documented "
        "noise-only 0.2–1.65 s prefix, per run",
        gate="quiet retains native PCM when every padded frame and band is within 3 dB of reference floor; "
        "otherwise cross-fitted on two disjoint train folds or frozen whole-fit transfer for test; "
        "reject unless every mic passes both residual and transfer-disagreement controls",
        transfer="causal 3.5–52 ms voiced-trained FIR; passed only on ch17 spectral bins "
        "bright above the source noise-only floor; no test transfer, fit gain, or statistics",
        residual_projected_db_limit=KU_RESIDUAL_DB,
        transfer_disagreement_db_limit=KU_DISAGREEMENT_DB,
        limitation="proxy for detectable ch17-related speech, not oracle dry noise or formal leakage bound",
        reference_lag_s=KU_REF_LAG_S,
        reference_gate_db=KU_GATE_DB,
        settings=audit,
    )
    write_json(out / ("probe_evidence.json" if args.probe else "prep_evidence.json"), evidence)
    if not args.probe:
        checked_manifest(out, rows, KU_RPMS)


def cmd_bench(args):
    """Stage original AGH and Leuven bench supports for native stationary-v4 calibration."""
    records = read_json(args.panel)
    sources = Sources(args)
    if args.rig in ("agh", "both"):
        stage_agh(args, records, sources)
    if args.rig in ("kuleuven", "both"):
        stage_ku(args, records, sources)


# DroneAudioSet --------------------------------------------------------------
FROZEN_INPUT = "8f4a42816e69aa4480a7e3db8dcabfaf7337ed1b60dffde3bb8f8ff5a2202958"
PUBLISHER = "https://arxiv.org/abs/2510.15383"
BLADES_SOURCE = (
    f"Two-blade props in DroneAudioSet Fig. 1(b); airframes/propellers in Table 4, {PUBLISHER}"
)
# The fit and test lists contain distinct full publisher File IDs WITHIN each
# throttle/distance cell. Each speed uses the same collector, nominal distance,
# channel order and array side. The fallback is evaluation-only, never fit data.
CELLS = {
    "f450": (
        "drone1",
        25,
        {
            "low": ([5], [6], [1, 2, 3, 4]),
            "high": ([5], [1], []),
        },
    ),
    "f330": (
        "drone2",
        50,
        {
            "low": ([6], [4], [1, 2, 3, 5]),
            "high": ([2, 3, 5], [1], []),
        },
    ),
}


def scene_of(drone, distance, setting, take):
    return f"drone-only-recordings__{drone}-only__mic-dist-{distance}cm__throttle-{setting}__File{take}"


def direct_window(w, fs, source, evidence, klass) -> dict[str, Any]:
    import rig_four as das

    pairs = np.asarray(w["candidate_pairs"])
    alpha = 1 + source["clock"][0] / fs if source.get("clock") else 1.0
    # The old fit used fs*alpha in B's FFT because upper seconds advance
    # alpha per A second. Divide by alpha to report cycles per upper second.
    if not np.all(np.diff(pairs[:, 1]) > 0):
        raise ValueError("upper-recorder rate ranks cross in a direct estimate")
    families = w["support"]
    fft = w.get("fft_interval_s", [w["start_s"], w["end_s"]])
    # Follow/refit crops only the displayed A support; stored upper bounds
    # still describe the FFT, not the cropped support.
    upper_fft = [w["upper_start_s"], w["upper_end_s"]]
    start, end = (upper_fft[0] + (w[k] - fft[0]) * alpha for k in ("start_s", "end_s"))
    disagreement = [
        max(0.015, p[2], *(f[v]["rms_hz"] / np.median(f[v]["even_orders"]) for v in ("a", "b")))
        / alpha
        for p, f in zip(pairs, families, strict=True)
    ]
    odd = [das.shared_odd_orders(f) for f in families]
    # A missing odd-order check is a discrete scale ambiguity, not a CI.
    return dict(
        start_s=start,
        end_s=end,
        fft_interval_s=upper_fft,
        est_time_s=sum(upper_fft) / 2,
        rates_rps=(pairs[:, 1] / alpha).tolist(),
        alternative_half_scale_slots=[i for i, orders in enumerate(odd) if not orders],
        uncertainty_rps=disagreement,
        shared_odd_orders=odd,
        exclusive_even_orders=[[f[v]["even_orders"] for f in families] for v in ("a", "b")],
        evidence_class=klass,
        evidence_file=evidence,
    )


def reuse(record, root, fs, key):
    evidence = record["pcm_diagnostics"]
    d = read_json(root / evidence)
    if d["upper_key"] != key or d["sample_rate_hz"] != fs:
        raise ValueError(f"prior evidence not bound to staged upper PCM: {key}")
    # Track times refer to A even when the representative record's key is
    # lower. Join the unrounded diagnostics for the explicit upper times.
    by_bounds = {(w["start_s"], w["end_s"]): w for w in d["windows"] if w.get("pass_four")}
    return [
        direct_window(by_bounds[w["start_s"], w["end_s"]], fs, d, evidence, "prior_four_acoustic")
        for w in record["track"]
    ]


def supplemental(x, fs, t0, item, excluded, starts, cap):
    """Four independent local BPF families with odd-order scale checks.

    The bank fixes only the speed search range, not line membership, the
    number of detections, or fallback carriers. No use of test-take priors.
    """
    import rig_four as das

    pool = {k: v for k, v in item["september_other_recordings"].items() if k not in excluded}
    if len(pool) < 3:
        raise ValueError("insufficient non-test originals for the speed-band prior")
    med = float(np.median(list(pool.values())))
    radius = max(0.22 * med, 15.0)
    bounds = [med - radius, med + radius]
    candidates = []
    for start in starts:
        for width in (2.5, 1.5):
            lo, hi = round(start * fs), round((start + width) * fs)
            if lo < 0 or hi > x.shape[1]:
                continue
            case = das.assess_window(
                das.peak_table(x[::2, lo:hi], fs), das.peak_table(x[1::2, lo:hi], fs), bounds
            )
            if not case.get("pass_four") or not das.scale_confirmed([case], item):
                continue
            case.update(
                start_s=t0 + lo / fs,
                end_s=t0 + hi / fs,
                upper_start_s=t0 + lo / fs,
                upper_end_s=t0 + hi / fs,
            )
            ev = direct_window(case, fs, {}, None, "local_four_acoustic")
            ev["search_prior"] = dict(
                center_rps=med, bounds_rps=bounds, n_other_originals=len(pool)
            )
            candidates.append((das.strength(case), width, ev))
    selected = []
    for _, _, ev in sorted(candidates, key=lambda k: k[:2], reverse=True):
        if all(
            ev["start_s"] - 0.5 >= w["end_s"] or ev["end_s"] + 0.5 <= w["start_s"] for w in selected
        ):
            selected.append(ev)
            if len(selected) == cap:
                break
    return sorted(selected, key=lambda w: w["start_s"])


def f330_test(x, fs, t0, item, evidence_root, held):
    import rig_four as das

    path = Path("unsynced-remeasure") / f"{item['scene']}.json"
    d = read_json(evidence_root / path)
    if (
        d["upper_key"] != item["upper"]["key"]
        or d["view_b_t_start_s"] != t0
        or d["sample_rate_hz"] != fs
    ):
        raise ValueError("holdout diagnostics not bound to source")
    # This whole file was assigned test before the new search. Its acoustic
    # rate estimates are evaluation covariates only; never used for training,
    # amplitude calibration, validating the speed law, or supplying fit guides.
    starts = np.unique(np.r_[np.arange(0, x.shape[1] / fs - 1.5, 2.5), np.arange(15, 26, 0.5)])
    best = supplemental(x, fs, t0, item, held, starts, 2)
    if best:
        return best
    out = []
    for w in d["windows"]:
        odd = [das.shared_odd_orders(f) for f in w.get("support", [])]
        if w.get("pass_four") and sum(bool(o) for o in odd) >= 3:
            out.append(direct_window(w, fs, d, str(path), "test_only_bpf_scale_prior"))
    return out


def stage_support(root, rig, distance, setting, split, item, x, fs, t0, source_sha, ev):
    import rig_four as das

    start, end = (round((ev[p] - t0) * fs) for p in ("start_s", "end_s"))
    if not 0 <= start < end <= x.shape[-1] or not 0.5 <= (end - start) / fs <= 3.001:
        raise ValueError(f"invalid native support {item['scene']} [{start}, {end})")
    upper = item["upper"]
    audio = np.ascontiguousarray(x[:, start:end], dtype=np.float32)
    # One local spectrum gives one stationary estimate, not a trajectory. Two
    # equal carrier endpoints tell the generic fitter that support is constant;
    # only est_time_s is the center of a measured spectrum.
    rates = np.repeat(np.asarray(ev["rates_rps"], dtype=np.float64)[:, None], 2, axis=1)
    times = np.array([0.0, (end - start - 1) / fs])
    ident = f"{rig}_{setting}_{upper['key'][:6]}_{start:08d}_{end:08d}"
    name = f"{ident}.npz"
    audio_sha, rates_sha = sha(audio.tobytes()), sha(rates.tobytes())
    np.savez_compressed(root / name, audio=audio, sr=SR, rates=rates, times_s=times)
    model = "DJI F450" if rig == "f450" else "DJI F330"
    return dict(
        id=ident,
        key=upper["key"],
        source_key=upper["key"],
        source_recording=item["scene"],
        rig=rig,
        rig_display_name=model,
        split=split,
        setting=setting,
        file=name,
        dataset=upper["dataset"],
        parent_version=upper["parent_version"],
        role=upper["role"],
        start_s=t0 + start / fs,
        end_s=t0 + end / fs,
        native_start_sample=start,
        native_stop_sample_exclusive=end,
        native_sr=fs,
        sr=SR,
        n_channels=8,
        n_rotors=4,
        mics=[f"{das.UPPER}:{i}" for i in range(8)],
        blades=2,
        blades_source=BLADES_SOURCE,
        fit_band_hz=[60, 7900],
        publisher_mic_distance_cm=distance,
        publisher_ring_diameter_cm=50 if rig == "f450" else 30,
        speed_independent_geometry=True,
        speed_setting_comparable=True,
        speed_geometry_basis="Same published M_up transducer/recorder layout and nominal distance across throttle; gain assumed unchanged, not independently calibrated",
        family_alignment="sorted acoustic frequency rank; no physical rotor identity",
        rate_model="constant over one direct local measurement support; two carrier endpoints not observations",
        provenance=ev["evidence_class"],
        acoustic_evidence=ev,
        untrusted_acoustic_rates=True,
        original_pcm_sha256=source_sha,
        pcm_sha256=audio_sha,
        rates_sha256=rates_sha,
        npz_sha256=sha((root / name).read_bytes()),
        source_shard_sha256=upper["shard_sha256"],
        source_view_label=das.UPPER,
        native_release=RELEASE,
    )


def validate(rows):
    for field in ("id", "file", "pcm_sha256"):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError(f"duplicated {field}")
    by_key = defaultdict(list)
    by_original = {}
    for r in rows:
        by_key[r["key"]].append(r)
        old_key = by_original.setdefault(r["original_pcm_sha256"], r["key"])
        if old_key != r["key"]:
            raise ValueError(f"same original PCM under {r['key']} and {old_key}")
    for key, rs in by_key.items():
        if len({r["split"] for r in rs}) != 1:
            raise ValueError(f"publisher key crosses train/test: {key}")
        ordered = sorted(rs, key=lambda r: r["native_start_sample"])
        if any(
            a["native_stop_sample_exclusive"] > b["native_start_sample"]
            for a, b in zip(ordered, ordered[1:])
        ):
            raise ValueError(f"overlapping supports for {key}")
    settings = {
        s: [r for r in rows if r["setting"] == s and r["split"] == "fit"] for s in ("low", "high")
    }
    for s, rs in settings.items():
        if not rs or not any(r["setting"] == s and r["split"] == "test" for r in rows):
            raise ValueError(f"missing fit or test {s}")

    def centers(rs):
        return np.array([np.median(r["acoustic_evidence"]["rates_rps"]) for r in rs])

    if centers(settings["low"]).max() >= centers(settings["high"]).min():
        raise ValueError(
            "fit support median shaft rates do not separate the publisher speed settings"
        )


def cmd_das(args):
    """Stage same-distance, whole-file-disjoint DroneAudioSet supports for v4.

    The split is fixed in CELLS before any supplemental native-PCM refit. Only the
    upper recorder is staged; the lower recorder in old evidence is validation,
    not an extra channel. The shaft row gauge is frequency rank, not motor ID.
    """
    import rig_four as das

    from data_processing.recording_annotations.scan import RemoteRanges, ShardOpener
    from data_processing.streams import open_repository

    if sha(args.input.read_bytes()) != FROZEN_INPUT:
        raise ValueError("frozen DAS item plan mismatch")
    known = read_json(args.input)
    panel = read_json(args.evidence / "summary.json")
    if known["release"] != RELEASE or panel["release"] != RELEASE:
        raise ValueError("native release pin mismatch")
    records_path = args.evidence / "records.json"
    records = {
        r["recording"]: r for r in read_json(records_path) if r["evidence_class"] == "corroborated"
    }
    items = {i["scene"]: i for i in known["items"]}
    opener = ShardOpener(args.local_root, remote=RemoteRanges.from_repository(open_repository()))
    rig = args.rig
    drone, distance, groups = CELLS[rig]
    held = {scene_of(drone, distance, s, t) for s, (_, test, _) in groups.items() for t in test}
    args.data.mkdir(parents=True, exist_ok=True)
    out = args.data / rig
    with TemporaryDirectory(prefix=f".{rig}-", dir=args.data) as tmp:
        root = Path(tmp)
        rows, searched = [], []
        for setting, (train, test, extra) in groups.items():
            for take in (*train, *test, *extra):
                scene = scene_of(drone, distance, setting, take)
                item = items[scene]
                upper = item["upper"]
                if (
                    upper["source_view_label"] != das.UPPER
                    or upper["blades"] != 2
                    or upper["expected"] != 4
                ):
                    raise ValueError(f"nonmatching source geometry: {scene}")
                x, fs, t0 = das.load_pcm(upper, known["parents"], opener)
                if (
                    fs != SR
                    or x.shape[0] != 8
                    or not np.isfinite(x).all()
                    or np.any(np.ptp(x, axis=1) == 0)
                ):
                    raise ValueError(f"expected eight physical native 16 kHz PCM channels: {scene}")
                if any(np.array_equal(x[i], x[j]) for i in range(8) for j in range(i)):
                    raise ValueError(f"identical native PCM channels: {scene}")
                split = "test" if take in test else "fit"
                if scene in records:
                    evs = reuse(records[scene], args.evidence, fs, upper["key"])
                elif take in extra:
                    # Supplemental fit retains only full, independently supported
                    # local four-rate sets; silence, unlabelled and mixture files stay out.
                    evs = supplemental(
                        x, fs, t0, item, held, np.arange(1, x.shape[1] / fs - 1.5, 2.0), 2
                    )
                    searched.append(dict(key=upper["key"], n_retained=len(evs)))
                elif rig == "f330" and setting == "low" and split == "test":
                    evs = f330_test(x, fs, t0, item, args.evidence, held)
                else:
                    raise ValueError(f"no direct PCM evidence for fixed split: {scene}")
                full_sha = sha(np.ascontiguousarray(x).tobytes())
                rows.extend(
                    stage_support(
                        root, rig, distance, setting, split, item, x, fs, t0, full_sha, ev
                    )
                    for ev in evs
                )
                print(f"{rig} {setting} {split} {upper['key'][:6]} supports={len(evs)}", flush=True)
        validate(rows)
        write_json(root / "manifest.json", rows)
        manifest_sha = sha((root / "manifest.json").read_bytes())
        # The manifest is a readiness marker; publish it last. A changed
        # manifest cannot replace the frozen GPFS inputs of a running fit.
        out.mkdir(exist_ok=True)
        if (out / "manifest.json").exists() and sha(
            (out / "manifest.json").read_bytes()
        ) != manifest_sha:
            raise ValueError(f"refusing to replace immutable inputs at {out}")
        for r in rows:
            os.replace(root / r["file"], out / r["file"])
        os.replace(root / "manifest.json", out / "manifest.json")
    publication = args.receipts / rig / manifest_sha
    publication.mkdir(parents=True, exist_ok=True)
    (publication / "manifest.json").write_bytes((out / "manifest.json").read_bytes())
    counts = {
        f"{s}_{q}": dict(
            n_supports=len(rs),
            n_originals=len({r["key"] for r in rs}),
            duration_s=sum(r["end_s"] - r["start_s"] for r in rs),
            median_support_rps=float(np.median([r["acoustic_evidence"]["rates_rps"] for r in rs])),
            support_median_range_rps=[
                float(f([np.median(r["acoustic_evidence"]["rates_rps"]) for r in rs]))
                for f in (min, max)
            ],
            source_keys=sorted({r["key"] for r in rs}),
            evidence_classes=dict(Counter(r["provenance"] for r in rs)),
        )
        for s in groups
        for q in ("fit", "test")
        if (rs := [r for r in rows if r["setting"] == s and r["split"] == q])
    }
    receipt = dict(
        rig=rig,
        manifest_sha256=manifest_sha,
        native_release=RELEASE,
        native_plan_items_sha256=FROZEN_INPUT,
        source_overlay_sha256=args.source_sha256,
        prior_records_sha256=sha(records_path.read_bytes()),
        gpfs_manifest=str(out / "manifest.json"),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        publisher=PUBLISHER,
        mic_geometry=f"Publisher §3.1–3.3/Table 2: fixed frame at 1.5 m, circular ICS-43434 M_up, {distance} cm nominal above drone, {rows[0]['publisher_ring_diameter_cm']} cm ring diameter, eight native channels; publisher also records at {75 - distance} cm, excluded here.",
        nominal_geometry_limits="Setup matched within each rig; no per-mic coordinates, per-take pose, hardware gain calibration, or ESC speed telemetry claimed.",
        assignment="Whole unique publisher File keys within each rig/distance/throttle; no test PCM used for v4 fitting or gain; historical screens did inspect these files. Publisher does not identify independent sessions for the drone-only keys.",
        origin="Original drone-only 16 kHz PCM; no speech, lower-array channels, gain normalization, replay, synthetic noise or padding.",
        rpm_gauge="Two-blade blade-pass lines; shared odd shaft orders corroborate scale where available; 168/235/259 Hz are publisher F450 low/high and F330 high Fig. 7 lines. The F330-low 156 Hz disagrees with approximately 212 Hz from September acoustics. All rows acoustic, not ground truth.",
        rate_limits="Frequency-ranked rows are a family gauge, not motor IDs. Only observed short supports; no bridges over gaps. Disagreement excludes discrete scale ambiguity and is not a CI or tachometer precision.",
        sparse_low="F330 low has one prior strict 50 cm fit file. The whole File4 is an untouched v4 test file; if native strict refit fails, the even-order pass with three shared-odd families is a test-only scale-prior covariate, not four corroborated motor labels.",
        coverage=counts,
        supplemental_fit_search=searched,
        prior_panel=panel["rigs"][rows[0]["rig_display_name"]],
    )
    write_json(publication / "receipt.json", receipt)
    print(f"ready {out / 'manifest.json'} sha256={manifest_sha}", flush=True)


# Rare rigs (Maverick, NSS, Salford, 3DR IRIS) -------------------------------
ROLE_BANDS = {
    "maverick": (30, 7200),
    "nss": (30, 6800),
    "salford": (30, 7200),
    "3dr_iris": (30, 3600),
}
MAVERICK = "Maverick__4"
NSS = "NSS_Chellamma__task_audio"
SALFORD = "external/flight/m3_hover/Ed_M3_10_H00_Y_C_nw/ev1"
SALFORD_UNLOADED = "external/flight/m3_hover/Ed_M3_10_H00_N_C_nw/ev1"
IRIS = "raw/noises-test-drones/n121"
IRIS_VARIABLE = "raw/noises-test-drones/n122"
GEAR_RATIO = 7.111
NSS_SETTING = "single_original_attempted_fixed_angular_speed_in_flight"

# These windows are chosen before fitting individual powers, floors, or dynamics.
# All times are relative to the first sample in the exact publisher role.
# Four-rate seeds only delimit local, native-PCM searches.
BASE = {
    "maverick": (
        MAVERICK,
        "stationary_grounded_constant_speed",
        (
            (9.30, 11.90, "fit", (33.61, 34.85, 36.37, 37.56)),
            (12.30, 14.70, "test", (33.63, 34.87, 36.33, 37.59)),
        ),
    ),
    "nss": (
        NSS,
        NSS_SETTING,
        (
            (20, 28, "fit", None),
            (29.5, 35.5, "test", None),
            (40, 46, "fit", None),
            (62, 68, "fit", None),
            (94, 98, "fit", None),
            (140, 144, "fit", None),
            (148, 154, "test", None),
        ),
    ),
    "salford": (
        SALFORD,
        "10m_hover_payload_930g",
        (
            (3, 5, "fit", (39.75, 44.8, 46.25, 49.55)),
            (5, 7, "fit", (39.56, 44.63, 46.3, 49.64)),
            (7.8, 9.8, "test", (39.27, 44.65, 46.22, 49.97)),
        ),
    ),
    "3dr_iris": (
        IRIS,
        "stand_100pct_hover_power",
        (
            (53, 55, "test", (72.803, 96.697, 105.355, 111.189)),
            (57, 59, "fit", (72.290, 95.970, 106.161, 111.924)),
            (59, 61, "fit", (71.943, 95.433, 106.039, 111.303)),
            (61, 63, "fit", (72.171, 95.411, 106.338, 111.356)),
            (63, 65, "fit", (72.695, 95.038, 106.546, 110.888)),
        ),
    ),
}

# Separate survey only: no result is allowed to silently enter the primary
# loaded-hover/grounded/stand acoustic fit.
SUPPLEMENTAL = {
    "maverick": tuple(f"Maverick__{i}" for i in range(1, 7)),
    "salford": (SALFORD_UNLOADED,),
    "3dr_iris": (IRIS, IRIS_VARIABLE),  # n121 is a positive control for the same screen.
}

LAW_LIMITS = {
    "maverick": "only grounded constant-speed recording has four supported shaft families; airborne and carried runs have changed mechanical/flight condition and lack four validated tracks",
    "nss": "one original and one identifiable aggregate acoustic BPF mode, not four separate rotor responses; speed drift within one attempted speed setting is not independent condition support",
    "salford": "loaded and unloaded events change payload and source position as well as speed, so their contrast cannot identify a speed-only power law; moving flyovers further change range and Doppler",
    "3dr_iris": "n121 is the only reported constant-power original (100% of hover power); same-airframe n122 is variable power and needs independent four-rate support, quasi-steadiness, geometry and channel binding before any use for speed-law inference",
}


def cropped(pcm, fs, lo, hi):
    return pcm[:, round(lo * fs) : round(hi * fs)]


def local_peaks(pcm, fs, cap):
    import rig_four as rare

    sec = pcm.shape[-1] / fs
    df, db = rare.fft_prominence(pcm, fs, cap)
    return [rare.peaks(df, d, sec) for d in db]


def physical_rates(pcm, fs, meta, lo, hi, seeds):
    import rig_four as rare

    ledger = rare.low_physical_case(pcm, fs, meta, {"span": (lo, hi), "seeds": seeds})
    each_half = []
    for half, prefix in enumerate(("train", "held")):
        centres = []
        for r in range(4):
            folds = [ledger["folds"][j][r] for j in range(2)]
            lines = [line for row in folds for line in row[f"{prefix}_lines"]]
            if not all(row[f"{prefix}_lines"] for row in folds):
                raise ValueError(
                    f"missing odd/even native evidence: {meta['key']} {lo}-{hi}, row {r}, half {half}"
                )
            # Each order votes once; its line width is evidence, not free fitted drift.
            centres.append(np.median([q[2] / q[0] for q in lines]))
        each_half.append(centres)
    rates = np.asarray(each_half).T
    step = (hi - lo) / 4
    return (
        np.array([step, 3 * step]),
        rates,
        {
            "odd_even_native_fold_check": ledger,
            "max_half_delta_rps": float(np.max(np.abs(np.diff(rates)))),
        },
    )


def salford_rates(pcm, fs, meta, lo, hi, seeds):
    import rig_four as rare

    # Some channels put only even power on the two weak families. Moving
    # blade orders into both folds avoids treating absence of k=1 on one
    # microphone group as absence of the family in that half.
    ledger = rare.verify_case(
        pcm, fs, meta, {"span": (lo, hi), "seeds": seeds, "other_carriers": (29.8, 33.1)}
    )
    first, second = [], []
    for i in range(4):
        rows = [fold[i] for fold in ledger["folds"]]
        if any(
            not row["discovery_lines"]
            or not row["held_locked_lines"]
            or abs(row["rate_delta"]) > 0.55
            for row in rows
        ):
            raise ValueError(f"missing disjoint Salford native evidence in {lo}–{hi}s, family {i}")
        first.append(np.median([row["train_rate"] for row in rows]))
        second.append(np.median([row["held_rate"] for row in rows]))
    rates = np.array([first, second]).T
    step = (hi - lo) / 4
    return (
        np.array([step, 3 * step]),
        rates,
        {
            "blade_order_fold_check": ledger,
            "max_half_delta_rps": float(np.max(np.abs(np.diff(rates)))),
        },
    )


def maverick_rates(pcm, fs, meta, lo, hi, seeds):
    import rig_four as rare

    # Each support is remeasured without samples from the other split. Combine
    # integer low orders with the observed gear-mapped carrier as a cross-check;
    # conditioning remains on the propeller scale.
    x = cropped(pcm, fs, lo, hi)
    pks = local_peaks(x, fs, 1700)
    means, witnesses = [], []
    for i, seed in enumerate(seeds):
        rivals = np.delete(seeds, i)
        low = rare.strong_low_lines(
            seed, (1, 2, 3, 4, 6), pks, list(range(len(x))), rivals, min_db=13, radius=0.45
        )
        gear = rare.fractional_orders(
            seed, (GEAR_RATIO, 2 * GEAR_RATIO, 3 * GEAR_RATIO), pks, hi - lo, strongest=True
        )
        primary = [p for order, ps in gear if order == GEAR_RATIO for p in ps]
        if not low or not primary:
            raise ValueError(
                f"missing native propeller or motor-side witness in {lo}–{hi}s at {seed} rev/s"
            )
        gear_hz = max(primary, key=lambda p: p[2])[1]
        gear_equiv = gear_hz / GEAR_RATIO
        rate = float(
            np.median([p[2] / p[0] for p in low if p[0] <= 2] or [p[2] / p[0] for p in low])
        )
        if abs(rate - gear_equiv) > 0.45:
            raise ValueError(f"low-order and carrier mismatch in {lo}–{hi}s for {rate:.3f} rev/s")
        means.append(rate)
        witnesses.append(
            {
                "low_order_peaks": low,
                "fractional_order_peaks": gear,
                "primary_carrier_hz": gear_hz,
                "propeller_rate_rps": rate,
                "carrier_rate_difference_rps": gear_equiv - rate,
                "peak_ratio_observed": gear_hz / rate,
            }
        )
    return (
        np.array([(hi - lo) / 2]),
        np.array(means)[:, None],
        {"propeller_motor_crosscheck": witnesses},
    )


def weighted_quantile(f, power, q):
    return float(np.interp(q * power.sum(), np.cumsum(power), f))


def nss_rates(x, fs):
    # Centre the broad fundamental BPF cluster as a whole, rather than choosing
    # and following whichever of several overlapping peaks wins a short FFT.
    # Broadening/drift within the support remains in the audio for the fit.
    f, p = signal.welch(x[0], fs, nperseg=fs, noverlap=fs // 2, detrend="constant")
    p = p.astype(np.float64, copy=False)
    centre = None
    evidence = []
    for order in range(1, 6):
        band = (
            (430 * order, 620 * order)
            if centre is None
            else (max(430, centre - 46) * order, min(620, centre + 46) * order)
        )
        mid = (f >= band[0]) & (f <= band[1])
        skirt = ((f >= band[0] - 120) & (f <= band[0] - 20)) | (
            (f >= band[1] + 20) & (f <= band[1] + 120)
        )
        floor = np.median(p[skirt])
        excess = np.maximum(p[mid] - floor, 0)
        if not excess.sum() or (order == 1 and np.sum(p[mid]) < 3 * len(excess) * floor):
            if order == 1:
                raise ValueError("NSS active support lacks an excess-power BPF cluster")
            continue
        hz10, hz50, hz90 = [weighted_quantile(f[mid], excess, q) for q in (0.1, 0.5, 0.9)]
        if order == 1:
            centre = hz50
        evidence.append(
            {
                "bpf_order": order,
                "excess_power_dbfs": 10 * np.log10(excess.sum() * (f[1] - f[0])),
                "cluster_p10_p50_p90_hz": [hz10, hz50, hz90],
                "bpf_equivalent_hz": hz50 / order,
                "mean_to_skirt_db": 10 * np.log10(p[mid].mean() / floor),
            }
        )
    assert centre is not None  # order 1 either sets centre or raises
    return (
        np.array([x.shape[-1] / fs / 2]),
        np.array([[centre / 3]]),
        {
            "cluster_evidence": evidence,
            "uncertainty_kind": "weighted excess-power p10/p90 envelope; describes aggregate line spread, not a rotor-rate confidence interval",
            "effective_rate_p10_p90_rps": [
                evidence[0]["cluster_p10_p50_p90_hz"][i] / 3 for i in (0, 2)
            ],
            "physical_four_response_identifiability": "not identified: one mono mixture and no independent first-four shaft or response observations; four-ridge search negative in 385 spans",
        },
    )


def geometry(rig, key):
    if rig == "salford":
        from data_processing.sources import salford

        event = key.split("/", 3)[-1]
        lags = salford.SYNC_EVIDENCE[event]["lag_vs_M5_ms"]
        return {
            "mics": list(salford.MIC_NAMES),
            "mic_pos_m": salford.MIC_POS.tolist(),
            "mic_frame": "external ground plate line, +x M5 toward M9, z above ground",
            "geometry_basis": salford.GEOMETRY["mic_pos_status"],
            "source_pos_m_nominal": [0, 0, 10],
            "measured_arrival_offsets_ms_relative_to_M5": lags,
            "arrival_offset_handling": "common recorder clock retained, no shift; offsets are propagation, not alignment errors; no coherent microphone average",
            "payload_g": 0 if key == SALFORD_UNLOADED else 930,
            "amplitude_reference": "native PCM float scale retained; publisher 94 dB calibrations measured at about 1 Pa RMS (physical units inferred), no per-mic AGC or normalisation",
        }
    if rig == "maverick":
        return {
            "mics": ["file_ch0", "file_ch1", "file_ch2"],
            "mic_pos_m": [
                [-0.0256, 0.0422, -0.0052],
                [0.0256, 0.0422, -0.0052],
                [0, -0.0422, -0.0112],
            ],
            "mic_frame": "drone-body coordinates from Maverick acquisition report Fig. 3",
            "geometry_basis": "reported three positions, assumed channel map; separate unsynchronised USB interfaces, noncoherent spectral roles",
        }
    if rig == "3dr_iris":
        return {
            "mics": ["published_mono"],
            "geometry_basis": "Wang & Cavallaro stand-mounted 3DR IRIS with body-mounted top array; which array element maps to survey mono WAV is not deposited",
        }
    return {
        "mics": ["embedded_mono"],
        "geometry_basis": "single onboard ADC/embedded microphone; its body position is unpublished",
    }


def resample_audio(x, fs):
    if fs == SR:
        return x.astype(np.float32, copy=False)
    ratio = Fraction(SR, fs)
    if fs == 8000:
        # Unity-gain 8 → 16 kHz conversion: transition 3.6–4.4 kHz;
        # native Nyquist and interpolated image band are not calibration data.
        taps = signal.firwin(161, 4000, fs=SR, window=cast(Any, ("kaiser", 8.6)))
        return signal.resample_poly(
            x, ratio.numerator, ratio.denominator, axis=-1, window=taps, padtype="line"
        ).astype(np.float32, copy=False)
    return signal.resample_poly(
        x, ratio.numerator, ratio.denominator, axis=-1, window=("kaiser", 8.6), padtype="line"
    ).astype(np.float32, copy=False)


def stage_rare(out, evidence_out, plan, rig):
    import rig_four as rare
    from multiscale_corpus import write_json  # compact canonical JSON, unlike the module helper

    key, setting, spans = BASE[rig]
    pcm, fs, meta = rare.load_source(plan, key)
    out, evidence_out = out / rig, evidence_out / rig
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for lo, hi, split, seeds in spans:
        x = cropped(pcm, fs, lo, hi)
        if rig == "nss":
            times, rates, evidence = nss_rates(x, fs)
        elif rig == "maverick":
            times, rates, evidence = maverick_rates(pcm, fs, meta, lo, hi, seeds)
        elif rig == "salford":
            times, rates, evidence = salford_rates(pcm, fs, meta, lo, hi, seeds)
        else:
            times, rates, evidence = physical_rates(pcm, fs, meta, lo, hi, seeds)
        file = f"{key.split('/')[-1]}-{round(1000 * lo):06d}-{round(1000 * hi):06d}.npz"
        audio = resample_audio(x, fs)
        if audio.shape != (len(x), round(SR * (hi - lo))) or not np.isfinite(audio).all():
            raise ValueError(f"invalid staged audio for {key}: {audio.shape}")
        if not np.all(rates > 0) or not np.isfinite(rates).all():
            raise ValueError(f"invalid conditioning rate for {key}")
        start, stop = round(fs * lo), round(fs * hi)
        np.savez(
            out / file,
            audio=audio,
            sr=SR,
            rates=rates,
            times_s=times,
            native_sr=fs,
            source_sample_bounds=np.array([start, stop]),
            source_key=key,
        )
        row = {
            k: meta[k]
            for k in (
                "key",
                "recording",
                "dataset",
                "parent_version",
                "role",
                "blades",
                "blade_count_basis",
                "shard_sha256",
                "packed_read",
            )
        }
        row.update(
            id=Path(file).stem,
            file=file,
            rig=rig,
            setting=setting,
            split=split,
            sr=SR,
            native_sr=fs,
            fit_band_hz=ROLE_BANDS[rig],
            band_hz=ROLE_BANDS[rig],
            start_s=lo,
            end_s=hi,
            native_t0_s=meta["native_t0_s"],
            release=RELEASE,
            first_native_sample=start,
            past_last_native_sample=stop,
            n_channels=len(audio),
            n_rotors=len(rates),
            n_physical_rotors=4,
            original_channels=meta["channels"],
            speed_setting_comparable=False,
            speed_law_limit=LAW_LIMITS[rig],
            rates_reference="effective aggregate BPF/3, not individual motor speed"
            if rig == "nss"
            else "acoustic propeller shaft families in ascending order; not identified motors or telemetry",
            rates_rps=rates.tolist(),
            times_s=times.tolist(),
            track_evidence=evidence,
            audio_sha256=sha_file(out / file),
            ac_rms=[float(y) for y in np.std(audio, axis=-1, dtype=np.float64)],
            ac_detrending="none in staged PCM; remove constant DC per fit window",
            **geometry(rig, key),
        )
        if rig == "maverick":
            row.update(
                aux_carrier_ratio=GEAR_RATIO,
                aux_carrier_ratio_basis="empirical common ratio, not verified gearing; low-order fits on disjoint adjacent PCM predict four 239/248/258/267-Hz lines, worst 0.101 rev/s in 10.6–14.6 s prior audit",
            )
        if rig == "3dr_iris":
            f, h = signal.freqz(
                signal.firwin(161, 4000, fs=SR, window=cast(Any, ("kaiser", 8.6))),
                fs=SR,
                worN=16384,
            )
            row.update(
                resample_passband_abs_error=float(np.max(np.abs(np.abs(h[f <= 3600]) - 1))),
                resample_image_stopband_max_db=float(20 * np.log10(np.max(np.abs(h[f >= 4400])))),
                native_band_note="native 8 kHz mono, no power/validation extrapolation above 3.6 kHz",
            )
        rows.append(row)
    for a in rows:
        for b in rows:
            if a["split"] == "fit" and b["split"] == "test" and a["key"] == b["key"]:
                gap = max(
                    a["first_native_sample"] - b["past_last_native_sample"],
                    b["first_native_sample"] - a["past_last_native_sample"],
                )
                if gap < 0.20 * fs:
                    raise ValueError(
                        f"insufficient same-original fit/test gap: {a['id']} vs {b['id']}"
                    )
    write_json(out / "manifest.json", rows)
    write_json(evidence_out / "input_manifest.json", rows)
    print(f"{rig}: {len(rows)} verified native-time supports → {out / 'manifest.json'}", flush=True)


def load_supplement(plan, rig, key):
    import rig_four as rare

    if key not in rare.SOURCES:
        ref = BASE[rig][0]
        rare.SOURCES[key] = rare.SOURCES[ref]
        rare.SUPPLEMENTAL[key] = {
            "maverick": "SPCUP19-frames",
            "salford": "Salford-DroneNoise-frames",
        }[rig]
    return rare.load_source(plan, key)


def screened_family(peaks, seed, floor):
    """Discover/confirm a candidate on one half using a short physical comb."""
    import rig_four as rare

    result = rare.strong_low_lines(
        seed, tuple(range(1, 11)), peaks, list(range(len(peaks))), (), min_db=floor, radius=0.40
    )
    orders = {p[0] for p in result}
    if len(orders) < 3 or 2 not in orders or not any(k % 2 for k in orders):
        return None
    rate = float(np.median([p[2] / p[0] for p in result]))
    return rate, result


def four_physical_search(pcm, fs, key):
    # Two separate 1-s views, alternating microphones where multiple valid
    # views exist. An observed k=2 chooses the seed, so k=1/3/5 and higher
    # teeth and the second view are validation, not additional seed votes.
    salford = key.startswith("external/")
    low, high = (24, 72) if salford else (45, 145)
    threshold = 14 if salford else 17
    cache = {}
    windows = []
    for lo in np.arange(0, pcm.shape[-1] / fs - 2 + 1e-6, 0.5):
        left, right = [], []
        for start, offset in ((lo, 0), (lo + 1, 1)):
            ckey = (start, offset)
            if ckey not in cache:
                channels = pcm[offset::2] if salford else pcm
                cache[ckey] = local_peaks(cropped(channels, fs, start, start + 1), fs, 1600)
            (right if offset else left).extend(cache[ckey])
        # Keep only peaks with evidence at the blade-passage scale.
        seeds = sorted(
            {
                round(p[0] / 2, 2)
                for pk in left
                for p in pk
                if low <= p[0] / 2 <= high and p[1] >= threshold
            }
        )
        ranked = []
        for seed in seeds:
            a = screened_family(left, seed, threshold)
            b = screened_family(right, a[0], threshold) if a else None
            if not a or not b or abs(a[0] - b[0]) > 0.45 or not any(p[0] == 1 for p in a[1] + b[1]):
                continue
            score = len(a[1]) + len(b[1]) + sum(p[3] for p in a[1] + b[1]) / 200
            ranked.append((score, a, b))
        chosen = []
        for _, a, b in sorted(ranked, key=lambda row: row[0], reverse=True):
            rate = (a[0] + b[0]) / 2
            if any(abs(rate - old["rate_rps"]) < 0.85 for old in chosen):
                continue
            # Return to physical evidence after accounting for candidate
            # collisions, especially subharmonics of strong neighbouring rotors.
            if any(
                abs(rate / old["rate_rps"] - n) < 0.012 or abs(old["rate_rps"] / rate - n) < 0.012
                for old in chosen
                for n in (2, 3)
            ):
                continue
            a_orders = [p[0] for p in a[1]]
            b_orders = [p[0] for p in b[1]]
            chosen.append(
                {
                    "rate_rps": rate,
                    "half_rates_rps": [a[0], b[0]],
                    "orders_a": a_orders,
                    "orders_b": b_orders,
                    "lines_a": a[1],
                    "lines_b": b[1],
                }
            )
        validated = []
        for row in chosen:
            others = [other["rate_rps"] for other in chosen if other is not row]
            if all(
                any(
                    p[0] % 2 and all(abs(p[2] - q * max(1, round(p[2] / q))) > 0.7 for q in others)
                    for p in row[side]
                )
                for side in ("lines_a", "lines_b")
            ):
                validated.append(row)
        windows.append(
            {
                "start_s": lo,
                "end_s": lo + 2,
                "independent_count": len(validated),
                "families": sorted(validated, key=lambda x: x["rate_rps"])[:8],
            }
        )
    return windows


def gear_candidate_search(pcm, fs):
    """Low-order discovery and separate carrier validation in both directions."""
    import rig_four as rare

    n_mics = len(pcm)
    spans = [
        (float(lo), float(lo) + dt)
        for dt in (2.0, 4.0)
        for lo in np.arange(0, pcm.shape[-1] / fs - dt + 0.001, dt / 2)
    ]
    windows = []
    for lo, hi in spans:
        mid = (lo + hi) / 2
        pks = [
            local_peaks(cropped(pcm, fs, start, end), fs, 1700)
            for start, end in ((lo, mid), (mid, hi))
        ]
        qualified = []
        for j, discovery in enumerate(pks):
            candidates = []
            seeds = sorted(
                {
                    round(p[0] / k, 2)
                    for pk in discovery
                    for p in pk
                    for k in (1, 2)
                    if 25 <= p[0] / k <= 75 and p[1] >= 14
                }
            )
            for seed in seeds:
                low = rare.strong_low_lines(
                    seed,
                    (1, 2, 3, 4, 6),
                    discovery,
                    list(range(n_mics)),
                    (),
                    min_db=13,
                    radius=0.30,
                )
                first_orders = [p[2] / p[0] for p in low if p[0] <= 2]
                if not first_orders:
                    continue
                rate = float(np.median(first_orders))
                held = rare.fractional_orders(
                    rate,
                    (GEAR_RATIO, 2 * GEAR_RATIO, 3 * GEAR_RATIO),
                    pks[j ^ 1],
                    (hi - lo) / 2,
                    strongest=True,
                )
                carrier = [p for m, ps in held if m == GEAR_RATIO for p in ps if abs(p[3]) <= 0.23]
                if not carrier:
                    continue
                strongest = max(carrier, key=lambda p: p[2])
                strength = len(low) + len(held) + strongest[2] / 20
                candidates.append((strength, rate, low, strongest, held))
            qualified.append(candidates)
        pairs = []
        for a in qualified[0]:
            for b in qualified[1]:
                if abs(a[1] - b[1]) > 0.37 or len(a[2]) + len(b[2]) < 4:
                    continue
                if len({p[0] for row in (a, b) for p in row[2]}) < 2:
                    continue
                pairs.append((a[0] + b[0], a, b))
        families = []
        for _, a, b in sorted(pairs, key=lambda p: p[0], reverse=True):
            rate = (a[1] + b[1]) / 2
            witnesses = [
                {"low_peaks": row[2], "held_carrier_peak": row[3], "held_fractional_peaks": row[4]}
                for row in (a, b)
            ]
            if any(
                abs(rate - old["rate_rps"]) < 0.62
                or any(
                    abs(w["held_carrier_peak"][1] - v["held_carrier_peak"][1]) <= 1.5
                    for w, v in zip(witnesses, old["witnesses"], strict=True)
                )
                for old in families
            ):
                continue
            families.append(
                {"rate_rps": rate, "half_rates_rps": [a[1], b[1]], "witnesses": witnesses}
            )
        windows.append(
            {
                "start_s": lo,
                "end_s": hi,
                "independent_count": len(families),
                "families": sorted(families, key=lambda x: x["rate_rps"]),
            }
        )
    return windows


def survey(plan, evidence_out, rig):
    import rig_four as rare
    from multiscale_corpus import write_json  # compact canonical JSON, unlike the module helper

    for key in SUPPLEMENTAL[rig]:
        pcm, fs, meta = load_supplement(plan, rig, key)
        if rig == "maverick":
            windows = gear_candidate_search(pcm, fs)
            condition = (
                "grounded constant speed (positive control)"
                if key == MAVERICK
                else "hand-carried motors-on (not grounded)"
                if key.endswith(("__1", "__5"))
                else "tele-operated flight"
            )
        else:
            windows = four_physical_search(pcm, fs, key)
            if key == IRIS:
                condition = (
                    "fixed 100% of hover power (positive control for native four-family screen)"
                )
            elif key == IRIS_VARIABLE:
                condition = "variable power on the stand, channel binding between mono recordings undocumented"
            else:
                condition = "10 m unloaded nominal hover, distinct event; compare acoustics only, not speed-only power"
        counts = Counter(row["independent_count"] for row in windows)
        best = [r for r in windows if r["independent_count"] == max(counts, default=0)]
        summary = {
            k: meta[k]
            for k in (
                "key",
                "parent_version",
                "dataset",
                "role",
                "channels",
                "native_t0_s",
                "shard_sha256",
            )
        }
        summary.update(
            duration_s=pcm.shape[-1] / fs,
            native_sr=fs,
            condition=condition,
            windows_tested=len(windows),
            count_histogram=dict(counts),
            best_matches=best[:20],
            fit_eligible=False,
            law_limit=LAW_LIMITS[rig],
        )
        if key == SALFORD_UNLOADED:
            summary.update(**geometry(rig, key))
            summary["predeclared_18_20_s_order_check"] = rare.low_physical_case(
                pcm, fs, meta, {"span": (18, 20), "seeds": (39.89, 40.988, 44.138, 45.91)}
            )
        write_json(evidence_out / rig / (key.replace("/", "__") + ".json"), summary)
        print(
            f"{key}: {condition}; {len(windows)} windows, {dict(sorted(counts.items()))}",
            flush=True,
        )


def cmd_rare(args):
    """Stage rare stationary acoustic rigs from original native-role PCM.

    The rate tracks are conditioning observations from acoustic peaks, not rotor
    telemetry, physical motor IDs, or a revised annotation release. Running the
    survey is separate from staging so rejected records cannot enter the fit.
    """
    parser = args.parser
    if not args.survey and args.out is None:
        parser.error("--out is required for staging")
    for rig in args.rigs:
        if args.survey:
            if rig not in SUPPLEMENTAL:
                parser.error(f"no supplemental independent original for {rig}")
            survey(args.plan, args.evidence_out, rig)
        else:
            stage_rare(args.out, args.evidence_out, args.plan, rig)


# AGH isolated rotor-4 ladder ------------------------------------------------
ORDERS = np.arange(1, 46)
WIDTHS = (0.004, 0.006, 0.010)
LADDER_TIMESTAMPS = ("13:58:56", "14:01:42", "14:02:32", "14:03:26", "14:04:12")
LADDER_SOURCE_CRC32 = ("00c80aac", "7042f8e3", "52b545ea", "b303a235", "53726b53")
SOURCE_PDF = "https://dregon.inria.fr/SPCup2019_egonoise/SPCUP19_AGH_documentation.pdf"
SOURCE_ZIP = "https://dregon.inria.fr/SPCup2019_egonoise/SPCUP19_AGH_data.zip"
LADDER_RIG = "agh_motor4"
SETUP_BASIS = (
    "same documented rotor 4 and nominal AKG C451 B external mic on the fixed anechoic stand; "
    "same position, preamp gain, switches and file scaling assumed unchanged, not logged; "
    "no per-take level normalization"
)


def db(values):
    return 10 * np.log10(np.maximum(values, 1e-30))


def extract(seg, fs, seed):
    from rig_four import AGH_SPURS

    window = np.hanning(seg.size)
    f = rfftfreq(seg.size, 1 / fs)
    df = f[1]
    # One-sided density, integrated using df below; no relative take gain.
    p = (
        2
        * abs(cast(np.ndarray, rfft((seg - np.mean(seg)) * window))) ** 2
        / (fs * (window @ window))
    )
    peaks = find_peaks(p)[0]
    centers = []
    for k in (3, 6, 9, 12, 15):
        near = peaks[abs(f[peaks] - k * seed) <= 0.006 * k * seed + 2]
        if near.size == 0:
            continue
        i = near[np.argmax(p[near])]
        a, b, c = np.log(np.maximum(p[i - 1 : i + 2], 1e-30))
        shift = np.clip((a - c) / (2 * (a - 2 * b + c)), -0.5, 0.5) if a - 2 * b + c < 0 else 0
        centers.append((i + shift) * df / k)
    if len(centers) < 3:
        raise ValueError("Fewer than three supporting BPF harmonics")
    speed = float(np.median(centers))
    if abs(speed - seed) > 1.25:
        raise ValueError(f"shaft-rate read {speed:.3f} outside corroborated seed {seed:.3f}")
    # Estimate the local broadband continuum from separate side intervals.
    # Median divided by log(2) converts an exponentially distributed periodogram
    # ordinate to mean density. Known narrow fixed electrical spurs are excluded.
    ignored = np.logical_or.reduce([abs(f - hz) <= rad + 2 for hz, rad in AGH_SPURS])
    cells = []
    for frac in WIDTHS:
        power, noise, usable = [], [], []
        for k in ORDERS:
            center = k * speed
            half = max(3.0, frac * center)
            distance = abs(f - center)
            line = distance <= half
            ring = (distance > min(half + 4, 0.36 * speed)) & (distance < 0.46 * speed) & ~ignored
            valid = (not np.any(line & ignored)) and ring.sum() >= 20 and half < 0.34 * speed
            # At high k adjacent intervals cannot overlap. Truncate at .29
            # shaft order, including nearly the entire fitted line bandwidth.
            if not valid and half >= 0.34 * speed:
                half = 0.29 * speed
                line = distance <= half
                ring = (distance > 0.36 * speed) & (distance < 0.46 * speed) & ~ignored
                valid = (not np.any(line & ignored)) and ring.sum() >= 20
            floor = np.median(p[ring]) / np.log(2) if valid else 0
            expected = floor * line.sum() * df
            power.append(float(max(p[line].sum() * df - expected, 0)) if valid else 0.0)
            noise.append(float(expected))
            usable.append(bool(valid))
        cells.append((power, noise, usable))
    fixed = (f >= 70) & (f <= 7200)
    mains = abs(f - 50) <= 1.5
    return speed, cells, float(p[fixed].sum() * df), float(p[mains].sum() * df)


def regress(speed, power):
    x = 10 * np.log10(speed)
    y = db(power)

    def fit(x, y):
        return np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0]

    c = fit(x, y)
    residual = y - np.polyval(c, x)
    n = len(x)
    se = np.sqrt(np.sum(residual**2) / ((n - 2) * np.sum((x - x.mean()) ** 2)))
    loo, errors = [], []
    for i in range(n):
        keep = np.arange(n) != i
        alt = fit(x[keep], y[keep])
        loo.append(float(alt[0]))
        errors.append(float(y[i] - np.polyval(alt, x[i])))
    return dict(
        alpha=float(c[0]),
        ols_se=float(se),
        residual_rms_db=float(np.sqrt(np.mean(residual**2))),
        power_dbfs=y.tolist(),
        loo_alpha=loo,
        loo_measured_minus_predicted_db=errors,
        loo_rmse_db=float(np.sqrt(np.mean(np.square(errors)))),
    )


def summarize(speeds, line, noise, usable, broadband):
    # First axis denotes the two disjoint recording halves. There is one
    # physical take per setting, so split-half repeatability is not replication.
    common_usable = np.all(usable, axis=(0, 1))
    visible_half = db(line / np.maximum(noise, 1e-30)) >= 6.0
    common_strong = common_usable & np.all(visible_half, axis=(0, 1))
    speed = np.mean(speeds, axis=0)

    def fit(power):
        return dict(
            **regress(speed, np.mean(power, axis=0)),
            split_half_alpha=[regress(s, p)["alpha"] for s, p in zip(speeds, power)],
            high_four_only_alpha=regress(speed[1:], np.mean(power, axis=0)[1:])["alpha"],
        )

    per_order = []
    for i, k in enumerate(ORDERS):
        per_order.append(
            dict(
                order=int(k),
                family="blade-pass" if k % 3 == 0 else "other-shaft",
                clean_at_all_settings=bool(common_usable[i]),
                visible_in_all_halves=bool(common_strong[i]),
                excess_over_local_floor_db=db(
                    line[..., i] / np.maximum(noise[..., i], 1e-30)
                ).tolist(),
                **(fit(line[..., i]) if common_strong[i] else {}),
            )
        )
    groups = {}
    for group, filt in [("blade-pass", ORDERS % 3 == 0), ("other-shaft", ORDERS % 3 != 0)]:
        selected = common_strong & filt
        alphas = np.array([r["alpha"] for r in per_order if r["family"] == group and "alpha" in r])
        groups[group] = dict(
            orders=ORDERS[selected].tolist(),
            individual_alpha_quantiles=np.quantile(alphas, [0, 0.25, 0.5, 0.75, 1]).tolist()
            if alphas.size
            else [],
            aggregate=fit(line[..., selected].sum(axis=-1)) if alphas.size else None,
        )
    return dict(
        common_usable_orders=ORDERS[common_usable].tolist(),
        repeated_strong_orders=ORDERS[common_strong].tolist(),
        bands_by_family=groups,
        common_usable_tonal_sum=fit(line[..., common_usable].sum(axis=-1)),
        repeated_strong_tonal_sum=fit(line[..., common_strong].sum(axis=-1)),
        fixed_band_sound_total=fit(broadband),
        per_order=per_order,
    )


def ladder_analysis(args):
    sources = Sources(args)
    controls = agh_mono_constraints(args.replication)
    ladder = sorted(
        (r for r in controls if r["documented_rotor"] == 4), key=lambda r: r["original_setting"]
    )
    if [r["original_setting"] for r in ladder] != [125, 160, 190, 225, 275]:
        raise ValueError("Original rotor-4 ladder not identified")
    measurements, takes = [], []
    for row in ladder:
        audio, fs, _ = sources.audio(dict(row, role="audio", native_role_start_s=0.0), 1)
        x = audio[0]
        seed = float(np.median(row["acoustic_fold_rps"]))
        duration = len(x) / fs
        halves = [(1.0, duration / 2 - 0.4), (duration / 2 + 0.4, duration - 1.0)]
        # Three fixed 2-s windows per half; do not pool across a speed setting.
        takes.append(
            dict(
                **row,
                native_sample_count=len(x),
                native_sr=fs,
                model="AKG C451 B",
                absolute_peak_dbfs=float(db(np.max(abs(x)) ** 2)),
                samples_at_pcm16_clip=int(np.sum(np.abs(x) >= 32767 / 32768)),
                half_bounds_s=halves,
                source_zip_wav_crc32=LADDER_SOURCE_CRC32[int(row["key"][-1])],
                source_zip_wav_mtime="2019-02-21 " + LADDER_TIMESTAMPS[int(row["key"][-1])],
            )
        )
        measurements.append(
            [
                [
                    extract(x[round(start * fs) : round(start * fs) + 2 * fs], fs, seed)
                    for start in np.linspace(low, high - 2, 3)
                ]
                for low, high in halves
            ]
        )
    speeds, cells, broadband, mains = (
        np.array(v).transpose(1, 0, 2, *range(3, np.ndim(v)))
        for v in (
            [[[m[j] for m in half] for half in setting] for setting in measurements]
            for j in range(4)
        )
    )
    half_speed = np.mean(speeds, axis=2)
    results = {}
    for i, width in enumerate(WIDTHS):
        profiles = np.mean(cells[..., i, :2, :], axis=2)
        valid = np.all(cells[..., i, 2, :], axis=2)
        results[str(width)] = summarize(
            half_speed, profiles[..., 0, :], profiles[..., 1, :], valid, np.mean(broadband, axis=2)
        )
    write_json(
        args.out,
        dict(
            schema="AGH external isolated-rotor tone ladder v1",
            source_report=SOURCE_PDF,
            source_zip=SOURCE_ZIP,
            workbook="ego-noise/single rotors/info.xlsx, A1:H9",
            workbook_sha256="75a70da5e4c18ba5052d581751405af9cdbf7328d8900301506981af685a942a",
            provenance="Report p.1 and Fig.2–3 document one additional AKG C451 B condenser and fixed drone stand; "
            "workbook rows 2–6 label one rotor at five command values, and archived WAV modification "
            "times span 5 min 16 s. Workbook coordinates, azimuth and elevation are all blank/dash; "
            "there are no preamp gain, normalization, filter switch, or position logs per take. "
            "Same physical rotor/prop and pickup chain are the intended setup, not verified unchanged.",
            scope="Observed external-mono receiver slope only, conditional on pickup; array/test PCM unused. "
            "Does not identify an intrinsic/source-power law, an operating point below 77 rev/s, "
            "motor-by-motor identity, a cross-array gain, or phase/steering transfer. "
            "Fixed-order frequencies move through mic/directivity/room response; "
            "unknown take-level gain is inseparable from a common exponent.",
            method="Hann native 44.1kHz 2s periodograms; three windows in each disjoint half; shaft from median "
            "subbin interpolated BPF spacing; positive local-floor-subtracted order energy. "
            "Order bands ± max(3Hz,fraction*frequency) capped at 0.29 shaft order if needed; "
            "fixed spurs excluded; common order intersection; repeated strong means >=6dB "
            "line excess/floor in every half at every setting. Alpha means P proportional to rev/s**alpha.",
            uncertainty="OLS standard errors and leave-one-setting-out across the five physical takes. "
            "Split-half fits assess measurement repeatability, not independent gain/geometry or new takes. "
            "50Hz power is an uncalibrated diagnostic, not a correction or proof of fixed gain.",
            settings_in_array_order=[r["original_setting"] for r in ladder],
            takes=takes,
            shaft_rev_s_by_half_setting_window=speeds.tolist(),
            mains_50hz_dbfs_by_half_setting=db(np.mean(mains, axis=2)).tolist(),
            main_width_fraction=0.006,
            sensitivity_by_width_fraction=results,
        ),
    )
    print(f"Published estimate for {len(ladder)} native ladder takes: {args.out}", flush=True)


def stage_ladder(args):
    """Stage one fit and one time-disjoint test excerpt per motor-4 file."""
    sources = Sources(args)
    controls = agh_mono_constraints(args.replication)
    ladder = sorted(
        (r for r in controls if r["documented_rotor"] == 4), key=lambda r: r["original_setting"]
    )
    if [r["original_setting"] for r in ladder] != [125, 160, 190, 225, 275]:
        raise ValueError("Original rotor-4 ladder not identified")
    out = args.data / LADDER_RIG
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in ladder:
        audio, fs, t0 = sources.audio(dict(source, role="audio", native_role_start_s=0.0), 1)
        n = audio.shape[-1]
        midpoint = n // 2
        edge, half_guard = fs, round(0.4 * fs)
        spans = [(edge, midpoint - half_guard), (midpoint + half_guard, n - edge)]
        seed = float(np.median(source["acoustic_fold_rps"]))
        setting = source["original_setting"]
        for split, (lo, hi) in zip(("fit", "test"), spans, strict=True):
            # Estimate each split's input on its own waveform. Do not use
            # the previously reported both-half rate means as fit inputs.
            starts = np.rint(np.linspace(lo, hi - 2 * fs, 3)).astype(int)
            local_rates = np.array([extract(audio[0, a : a + 2 * fs], fs, seed)[0] for a in starts])
            times = (starts + fs - lo) / fs
            # 2 s FFT => 0.5 Hz natural spacing. Half a k=3 bin is
            # 1/12 rev/s; the observed within-excerpt spread also captures drift.
            resolution = 1 / 12
            uncertainty = max(resolution, float(np.max(abs(local_rates - np.median(local_rates)))))
            x = resample(audio[:, lo:hi], fs)
            if (
                x.shape != (1, int(np.ceil((hi - lo) * SR / fs)))
                or not np.all(np.isfinite(x))
                or np.ptp(x) == 0
            ):
                raise ValueError(f"Bad isolated PCM after resampling: {source['key']}")
            tag = f"{LADDER_RIG}-{setting}-{split}"
            path = out / f"{tag}.npz"
            provenance = (
                "three 2 s acoustic BPF harmonic spacing reads inside this excerpt, not telemetry"
            )
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez(
                    stream,
                    audio=x,
                    sr=SR,
                    rates=local_rates[None, :].astype(np.float32),
                    times_s=times,
                    provenance=provenance,
                )
            path.with_suffix(".tmp").replace(path)
            row = dict(
                id=tag,
                rig=LADDER_RIG,
                key=source["key"],
                recording=source["key"],
                setting=setting,
                split=split,
                file=path.name,
                dataset=source["dataset"],
                parent_version=source["parent_version"],
                role="audio",
                sr=SR,
                native_sr=fs,
                start_s=t0 + lo / fs,
                end_s=t0 + hi / fs,
                native_sample_range=[lo, hi],
                n_channels=1,
                mics=[0],
                mic_label="external AKG C451 B, not AGH onboard array",
                n_rotors=1,
                n_physical_rotors=4,
                n_active_rotors=1,
                active_rotor_label="motor_4",
                rotor_rows=[0],
                rotor_track_role="single physical rotor",
                blades=3,
                blades_source="AGH acquisition report Fig. 2 and exclusive shaft/BPF order evidence",
                setting_label=f"workbook command {setting}, units unspecified",
                speed_setting_comparable=True,
                setting_basis=SETUP_BASIS,
                rates_rps=[float(np.median(local_rates))],
                uncertainty_rps=[uncertainty],
                rate_uncertainty_basis="max of 2 s k=3 half-bin resolution and within-excerpt "
                "max absolute deviation of three local observed speeds; not a telemetry CI",
                rate_observation=provenance,
                rate_read_times_s=(t0 + (starts + fs) / fs).tolist(),
                rate_local_observations_rps=local_rates.tolist(),
                rate_time_model="three measured centers with endpoint hold and linear interpolation at rendering only",
                audio_preparation="native PCM resampled to 16 kHz; no gain or normalization",
                rms_dbfs_by_mic=levels_db(x),
                n_samples=x.shape[-1],
                npz_sha256=sha_file(path),
            )
            rows.append(row)
            print(
                f"{tag}: [{lo / fs:.3f}, {hi / fs:.3f}) s, {row['rates_rps'][0]:.3f} ± {uncertainty:.3f} rev/s",
                flush=True,
            )
    write_json(
        out / "prep_evidence.json",
        dict(
            source_report=SOURCE_PDF,
            source_zip=SOURCE_ZIP,
            workbook="ego-noise/single rotors/info.xlsx!A2:H6",
            research_config="AGH airframe, only designated motor 4 active; additional configuration, not a distinct UAV",
            comparable_condition=SETUP_BASIS,
            absolute_gain_policy="not transferable to onboard setup",
            splitting="one contemporaneous recording per setting; first half fit, second half held out, "
            "0.8 s between them and first/last 1 s excluded; not independent repeats or unseen speeds",
            earlier_analysis="r2://ml-data/artifacts/stationary_all/agh/isolated_ladder_evidence.json; "
            "separate descriptive analysis of both halves, not input to native rig calibration",
            other_motors=dict(
                usage="same-command distinct-identity controls only; excluded from both fit and motor-4 holdout",
                recordings=[
                    dict(
                        key=r["key"],
                        documented_rotor=r["documented_rotor"],
                        setting=r["original_setting"],
                        acoustic_fold_rps=r["acoustic_fold_rps"],
                    )
                    for r in controls
                    if r["documented_rotor"] != 4
                ],
            ),
        ),
    )
    checked_manifest(out, rows, [r["original_setting"] for r in ladder])


def cmd_agh_ladder(args):
    """Estimate received tonal power slopes from the isolated AGH rotor-4 ladder.

    --out writes the pooled descriptive analysis; --stage stages one fit and one
    time-disjoint test excerpt per motor-4 file for the isolated native rig.
    """
    (stage_ladder if args.stage else ladder_analysis)(args)


# DREGON -------------------------------------------------------------------


def stage_dregon(trackfile, out):
    from data_processing import recording_annotations as ra
    from data_processing.streams import open_repository

    tr = json.loads(trackfile.read_text())
    rel = ra.open_release(version=RELEASE, repo=open_repository())
    idx = rel.index("DREGON-frames", tr["parent_version"])
    key = tr["key"]
    audio = next(rel.frames(idx, [key]))[1]["audio"]
    sr = int(audio.tindex.sr)
    ts = np.array(tr["times_s"])
    rates = np.array(tr["rates_rps"]).T
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for split, start, end in [("fit", 7, 17), ("test", 18, 26)]:
        # The two fit rate witnesses use only the two halves of 7–17 s.
        # Never interpolate a training endpoint from a held-out acoustic witness.
        x = np.asarray(
            audio.data[:, round((start - audio.t_start) * sr) : round((end - audio.t_start) * sr)]
        )
        g = np.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g, axis=-1).astype("f4")
        inside = (ts > start) & (ts < end)
        knot = np.r_[start, ts[inside], end]
        if split == "fit":
            v = np.stack([np.interp(knot, ts[inside], r[inside]) for r in rates])
        else:
            # Preserve precisely the historical validation speed conditioning.
            v = np.stack([np.interp(knot, ts, r) for r in rates])
        ident = f"dregon-combined-{split}"
        np.savez(out / (ident + ".npz"), audio=x, rates=v, times_s=knot - start, sr=16000)
        rows.append(
            dict(
                id=ident,
                key=key,
                recording=key,
                file=ident + ".npz",
                role="audio",
                rig="dregon",
                setting="70",
                dataset=idx.dataset,
                parent_version=idx.version,
                split=split,
                start_s=start,
                end_s=end,
                sr=16000,
                native_sr=sr,
                n_channels=8,
                n_rotors=4,
                blades=2,
                mics=list(range(8)),
                pcm_sha256=sha(x.tobytes()),
                rates_sha256=sha(v.tobytes()),
                rates_reference="anonymous acoustic ranks; training and evaluation use the same four-row gauge",
                training_edge="interval-internal witnesses only; constant extension at endpoints",
                source_track_sha256=sha(trackfile.read_bytes()),
            )
        )
    (out / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")


def cmd_dregon(args):
    """Stage the original DREGON all-motor take only. No isolated runs go into the matched fit."""
    stage_dregon(args.track, args.out)


# CLI ------------------------------------------------------------------------


def main():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subs = cli.add_subparsers(dest="cmd", required=True)

    def command(name, func):
        sub = subs.add_parser(name, help=func.__doc__.splitlines()[0], description=func.__doc__)
        sub.set_defaults(func=func)
        return sub

    p = command("avq", cmd_avq)
    p.add_argument("guides", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--second-test",
        action="store_true",
        help="Stage only separately reserved time blocks, using the same training row gauge",
    )
    parser = command("bench", cmd_bench)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--replication", type=Path, default=REPLICATION)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--pcm-cache", type=Path, default=PCM)
    parser.add_argument("--rig", choices=("agh", "kuleuven", "both"), default="both")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="audit KU contamination and split coverage without staging",
    )
    p = command("das", cmd_das)
    p.add_argument("--rig", choices=CELLS, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--receipts", type=Path, required=True)
    p.add_argument("--source-sha256", required=True)
    p.add_argument("--local-root", action="append", default=[])
    parser = command("rare", cmd_rare)
    parser.set_defaults(parser=parser)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evidence-out", type=Path, required=True)
    parser.add_argument("--survey", action="store_true")
    parser.add_argument("rigs", choices=list(BASE), nargs="+")
    p = command("agh-ladder", cmd_agh_ladder)
    p.add_argument("--data", required=True, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="write the pooled descriptive ladder analysis")
    mode.add_argument(
        "--stage", action="store_true", help="stage fit/test excerpts for the isolated native rig"
    )
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--pcm-cache", type=Path, default=PCM)
    p.add_argument("--replication", type=Path, default=REPLICATION)
    p = command("dregon", cmd_dregon)
    p.add_argument("track", type=Path)
    p.add_argument("out", type=Path)
    args = cli.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
