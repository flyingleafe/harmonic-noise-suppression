"""Real cross-flight train/val/test splits for the three-arm crossflight campaign.

One rig per call; every split is 4 s clips at 16 kHz, all channels, four rotor-speed rows
(rev/s) on the audio clock:

  md2       train FLY125 -> test FLY124 (michaels-frames, ``rps_refined``; 8 mics, 44.1 kHz)
            train: the accepted FLY125 cruise fit's eight 8 s supports cut into sixteen 4 s
            halves; val: four extra FLY125 cruise windows >= 2 s from every train window;
            test: the frozen FLY124 cruise windows of the generator-paper evaluation grid.
  november  train FLY018 -> test FLY022 (new_motor_data-frames; ZOOM stereo, 48 kHz;
            measured DJI motor packets on the calibrated WAV clock); every window airborne
            (DAT ``aircraft_condition.flight_state == 2``) with positive speeds.
  d3set     train Flights/Training/31 oct vol 1 -> test Flights/Validation/23_oct_vol2
            (introlab/d3set pinned LFS bytes; onboard ``drone.wav``, 16 kHz); every window
            airborne (``isflying``) with a positive, gap-free BPF label; rps = BPF / 2.

Selection (november, d3set; md2 val): candidates on a 0.5 s grid that pass the rig's
validity test; ``spread`` takes, for each of n equal time bins over the candidate span, the
candidate nearest the bin centre that keeps the required gap. Val is chosen first (2 s apart
from each other), train from the candidates >= 2 s away from every val window, test (other
recording) the same way without a guard. Nothing is shifted or padded: a slot without a
feasible candidate is an error.

Output, OUT/RIG/ (written to a temporary sibling and renamed; never overwritten):
  {train,val,test}.npz  audio float32 [N,M,64000], rps float32 [N,4,64000],
                        start_s float64 [N] (s on the recording's audio clock),
                        recording str scalar, sample_rate int64 scalar 16000
  manifest.json         ``crossflight-data/1``: pins, raw-file hashes, rule, windows, label
                        extrema. Host-, path-, time- and architecture-independent: two
                        stagings from the same pins have the same manifest SHA-256.
  arrays.json           ``crossflight-arrays/1``: the local npz and per-array SHA-256s, audio
                        level checks and runtime versions; it names the manifest SHA-256 and
                        ``selection_sha256`` (the manifest minus ``code``: identical on every
                        cluster and across non-selection script edits).
                        Resampled rigs (md2, november) may differ in the last float bit
                        across CPU architectures; d3set is a verbatim PCM copy.

Raw sources: md2 and november are read from the pinned dload versions (``DLOAD_CACHE_DIR``);
d3set's four files per capture are fetched from GitHub's LFS media endpoint at the pinned
commit into ``--raw`` (``$D3SET_RAW_DIR``, outside the artifact tree) and verified against
``d3set_files.tsv``. No PCM is republished: only OUT/RIG/ leaves the node.

Fits and preprocessing must derive every statistic (levels, normalisers, priors) from train
only; val is for model selection; test is for the final score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "crossflight-data/1"
ARRAYS_SCHEMA = "crossflight-arrays/1"
SR = 16_000
CLIP_S = 4
CLIP = CLIP_S * SR
SPLITS = ("train", "val", "test")
N_CLIPS = {"train": 16, "val": 4, "test": 16}
GUARD_S = 2.0
STRIDE_S = 0.5
EPS = 1e-9
#: Longest run of one exact sample value tolerated in a clip channel (10 ms): a dropout.
MAX_FLAT = SR // 100

MD2_DATASET = "michaels-frames"
MD2_VERSION = "8e9d149560dd5d5fa8aaa87e7ea537d7e4d96e829e874dab7d9c92621cca6e46"
MD2_TRAIN, MD2_TEST = "FLY125", "FLY124"
MD2_ROTORS = ("RFront", "LFront", "LBack", "RBack")
#: Accepted md2 cruise fit (regime_round7_protocol.json supports.cruise): 8 x 8 s supports.
MD2_CRUISE_FIT = {
    "path": "results/noise_generator_paper/inputs/md2_fly125_cruise_fpb__flight_v4__s0__r6c3.json",
    "sha256": "d38512752e162caccdc0cb85024dd0b3e51ac64514a0a44099472799c7307689",
}
MD2_SUPPORTS = (16.0, 32.0, 48.0, 64.0, 96.0, 112.0, 128.0, 144.0)
#: The 16 cruise windows of the 26-window FLY124 4 s evaluation grid (regime_round7_protocol:
#: 4 s windows anchored at the first rps_refined stamp with every rotor >= 20 rev/s; the grid's
#: 37.17 and 49.17 s windows are not cruise).
MD2_TEST_STARTS = (
    33.17,
    41.17,
    45.17,
    53.17,
    57.17,
    61.17,
    65.17,
    69.17,
    73.17,
    77.17,
    81.17,
    85.17,
    89.17,
    93.17,
    97.17,
    101.17,
)

NOV_DATASET = "new_motor_data-frames"
NOV_VERSION = "e766b6a9306b6687ebcc8e3a08fcb54a225b488eba962e6a9cbac15174ab4e0b"
NOV_TRAIN, NOV_TEST = "FLY018", "FLY022"
#: Shard of each recording in the pinned version (one recording per shard, sorted ids).
NOV_SHARDS = {"FLY018": 1, "FLY022": 2}
NOV_ROTORS = ("RFront", "LFront", "LBack", "RBack")
NOV_NATIVE_SR = 48_000
NOV_AIRBORNE = 2
NOV_MAX_PACKET_GAP_S = 0.2
#: Native samples read beyond each window so the polyphase filter sees real audio.
NOV_PAD = 3 * 960

D3_COMMIT = "b7f80cfbb1393ed490a8677cb1550ed95b076718"
D3_MEDIA = f"https://media.githubusercontent.com/media/introlab/d3set/{D3_COMMIT}/"
D3_TSV = ROOT / "src" / "data_processing" / "sources" / "d3set_files.tsv"
D3_TRAIN, D3_TEST = "Flights/Training/31 oct vol 1", "Flights/Validation/23_oct_vol2"
D3_FILES = ("drone.wav", "actuator.csv", "isflying.csv", "StartTimestamp.csv")
D3_ROTORS = ("MOTOR_1", "MOTOR_2", "MOTOR_3", "MOTOR_4")
D3_MAX_LABEL_GAP_S = 0.05
D3_MAX_FLAG_GAP_S = 0.2
#: actuator.csv carries BPF (Hz) rather than PWM (us) below this value.
D3_BPF_CEILING_HZ = 900.0
D3_BLADES = 2


@dataclass
class Clip:
    start_s: float
    audio: np.ndarray  # [M, CLIP] float32
    rps: np.ndarray  # [4, CLIP] float32


@dataclass
class Split:
    recording: str
    clips: list[Clip]


# ---- helpers ----


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_array(x: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(x).tobytes())


def canonical(value: Any) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def grid(lo: float, hi: float) -> list[float]:
    """Starts ``k * STRIDE_S`` with the whole clip inside ``[lo, hi]``."""
    k0 = int(np.ceil(lo / STRIDE_S - EPS))
    k1 = int(np.floor((hi - CLIP_S) / STRIDE_S + EPS))
    return [k * STRIDE_S for k in range(k0, k1 + 1)]


def apart(a: float, b: float, gap: float) -> bool:
    return a + CLIP_S + gap <= b + EPS or b + CLIP_S + gap <= a + EPS


def spread(
    cands: Sequence[float],
    n: int,
    *,
    guard: float,
    what: str,
    taken: Sequence[tuple[float, float]] = (),
) -> list[float]:
    """``n`` starts, one per equal time bin of the candidate span, nearest its centre.

    A pick keeps ``guard`` s from every earlier pick and ``gap`` s from each ``(start, gap)``
    of ``taken``. Ties go to the earlier start.
    """
    cands = sorted(cands)
    if len(cands) < n:
        raise ValueError(f"{what}: {len(cands)} valid candidates for {n} windows")
    lo, hi = cands[0], cands[-1]
    picks: list[float] = []
    for i in range(n):
        centre = lo + (i + 0.5) * (hi - lo) / n
        for s in sorted(cands, key=lambda s: (abs(s - centre), s)):
            if all(apart(s, p, guard) for p in picks) and all(apart(s, p, g) for p, g in taken):
                picks.append(s)
                break
        else:
            raise ValueError(f"{what}: no feasible window for slot {i} near {centre:.2f} s")
    return sorted(picks)


def min_gap(a: Sequence[float], b: Sequence[float] | None = None) -> float | None:
    """Smallest gap (s) between clip windows of ``a`` and ``b`` (within ``a`` if None)."""
    if b is None:
        s = sorted(a)
        gaps = [y - x - CLIP_S for x, y in zip(s, s[1:], strict=False)]
    else:
        gaps = [max(x, y) - min(x, y) - CLIP_S for x in a for y in b]
    return round(min(gaps), 6) if gaps else None


def label_min(t: np.ndarray, x: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Exact per-row minimum of the linearly interpolated label over ``[t0, t1]``."""
    i = int(np.searchsorted(t, t0, side="right"))
    j = int(np.searchsorted(t, t1, side="left"))
    ends = np.stack([np.interp([t0, t1], t, r) for r in x]).min(axis=1)
    return np.minimum(x[:, i:j].min(axis=1), ends) if j > i else ends


def flat_run(x: np.ndarray) -> int:
    """Longest run of one exact sample value over the channels of ``x`` [M, T]."""
    longest = 0
    for ch in x:
        steps = np.flatnonzero(np.diff(ch) != 0)
        runs = np.diff(np.concatenate(([-1], steps, [ch.size - 1])))
        longest = max(longest, int(runs.max()))
    return longest


def check_audio(x: np.ndarray, what: str) -> None:
    """Refuse non-finite, silent or dropout (>= 10 ms of one exact value) channels."""
    if not np.isfinite(x).all():
        raise ValueError(f"{what}: non-finite audio")
    if any(not np.any(ch != ch[0]) for ch in x):
        raise ValueError(f"{what}: a channel is constant")
    run = flat_run(x)
    if run >= MAX_FLAT:
        raise ValueError(f"{what}: a channel holds one value for {run} samples")


def check_clip(c: Clip, n_channels: int, what: str) -> None:
    if c.audio.shape != (n_channels, CLIP) or c.audio.dtype != np.float32:
        raise ValueError(f"{what}: audio {c.audio.shape} {c.audio.dtype}")
    if c.rps.shape != (4, CLIP) or c.rps.dtype != np.float32:
        raise ValueError(f"{what}: rps {c.rps.shape} {c.rps.dtype}")
    if not (np.isfinite(c.rps).all() and c.rps.min() > 0):
        raise ValueError(f"{what}: rotor speeds not finite and positive")
    check_audio(c.audio, what)


# ---- md2 ----


def stage_md2() -> tuple[dict[str, Split], dict[str, Any]]:
    from experiments.generator_paper import cases
    from experiments.stochastic_fit import clips as C

    train = [s + h for s in MD2_SUPPORTS for h in (0.0, float(CLIP_S))]
    rec = C.load_recording(MD2_DATASET, MD2_TRAIN, MD2_VERSION, cases.LABEL_KEY)
    rps, rps_t = rec.rps, rec.rps_t
    if rps is None or rps_t is None:
        raise ValueError(f"{MD2_DATASET}:{MD2_TRAIN}: no {cases.LABEL_KEY} track")
    native, native_sr = rec.audio, int(round(rec.sr))
    cov0, cov1 = rec.coverage
    t_rel = rps_t - rec.t_start
    native_flat = native_sr // 100

    def cruise(a: float, tracks: np.ndarray = rps, audio: np.ndarray = native) -> bool:
        if float(label_min(t_rel, tracks, a, a + CLIP_S).min()) < cases.CRUISE_MIN_RPS:
            return False
        i = round(a * native_sr)
        return flat_run(audio[:, i : i + round(CLIP_S * native_sr)]) < native_flat

    for a in train:
        if not cruise(a):
            raise ValueError(f"md2 train window {a} is not cruise")
    valid = [a for a in grid(cov0 - rec.t_start, cov1 - rec.t_start) if cruise(a)]
    cands = [a for a in valid if all(apart(a, b, GUARD_S) for b in train)]
    val = spread(cands, N_CLIPS["val"], guard=GUARD_S, what="md2 val")
    del cruise, native, rps, rps_t, rec
    C.load_recording.cache_clear()

    def to_clip(c: Any) -> Clip:
        if c.regime != "cruise" or c.sr != SR:
            raise ValueError(f"{c.key}: regime {c.regime} at {c.sr} Hz")
        return Clip(
            float(c.start_s),
            np.ascontiguousarray(c.audio, dtype=np.float32),
            np.ascontiguousarray(c.rps, dtype=np.float32),
        )

    windows = [(MD2_TRAIN, a, float(CLIP_S)) for a in (*train, *val)]
    fly125 = [to_clip(c) for c in cases.load_support_clips("md2", "calibration", windows)]
    grid124 = cases.load_flight_clips("md2", "evaluation", duration_s=float(CLIP_S))
    test = [to_clip(c) for c in grid124 if c.regime == "cruise"]
    starts = [c.start_s for c in test]
    if len(grid124) != 26 or not np.allclose(starts, MD2_TEST_STARTS, rtol=0, atol=1e-6):
        raise ValueError(f"FLY124 grid changed: {len(grid124)} windows, cruise {starts}")
    splits = {
        "train": Split(MD2_TRAIN, fly125[: len(train)]),
        "val": Split(MD2_TRAIN, fly125[len(train) :]),
        "test": Split(MD2_TEST, test),
    }
    source = {
        "dataset": MD2_DATASET,
        "version": MD2_VERSION,
        "train_recording": MD2_TRAIN,
        "test_recording": MD2_TEST,
        "native_sr": 44_100,
        "channels": [f"mic{m}" for m in range(8)],
        "channel_basis": "published mic order = data_processing.sources.michaels.get_geometry",
        "rotor_order": list(MD2_ROTORS),
        "rps_basis": f"published {cases.LABEL_KEY} (calibrated, regime-gated), linear in its "
        "stamps, no extrapolation",
        "resampling": "whole-recording scipy.signal.resample_poly 44100 -> 16000 "
        "(data_processing.noise_model.resample.decimate_audio), then sliced "
        "(experiments.generator_paper.cases)",
        "train_rule": "the accepted md2 cruise fit's eight 8 s FLY125 supports "
        f"{list(MD2_SUPPORTS)} (rps_refined), each cut into two 4 s halves",
        "accepted_cruise_fit": MD2_CRUISE_FIT,
        "val_rule": f"FLY125 0.5 s grid windows with every rotor >= {cases.CRUISE_MIN_RPS} rev/s "
        f"over the window, >= {GUARD_S} s from every train window, spread",
        "test_rule": "cruise windows (every rotor >= 65 rev/s) of the frozen generator-paper "
        "FLY124 evaluation grid: 4 s windows anchored at the first rps_refined stamp with every "
        "rotor >= 20 rev/s (cases.load_flight_clips('md2', 'evaluation', duration_s=4)); "
        "16 of its 26 windows",
        "test_status": "FLY124 was used in historical model development: recording-held-out "
        "transfer, not a blind test",
    }
    return splits, source


# ---- november ----


def nov_frame(rid: str) -> Any:
    from data_processing.streams import iter_published_shard

    for key, frame in iter_published_shard(NOV_DATASET, NOV_SHARDS[rid], NOV_VERSION):
        if key != rid:
            raise ValueError(f"{NOV_DATASET}@{NOV_VERSION} shard {NOV_SHARDS[rid]} holds {key}")
        return frame
    raise KeyError(f"{NOV_DATASET}@{NOV_VERSION}: no {rid}")


def nov_split(rid: str, n: int, *, with_val: bool) -> tuple[Split, Split | None]:
    from data_processing.noise_model.resample import decimate_audio

    frame = nov_frame(rid)
    au = frame["audio"]
    if int(au.tindex.sr) != NOV_NATIVE_SR or au.t_start != 0 or au.shape[0] != 2:
        raise ValueError(f"{rid}: unexpected ZOOM audio {au.shape} at {au.tindex.sr} Hz")
    audio = np.asarray(au.data)
    rps = np.asarray(frame["rps"].data, dtype=np.float64)
    t = np.asarray(frame["rps"].timestamps, dtype=np.float64)
    rows = frame["dat"]["aircraft_condition"]["rows"]
    st = np.asarray(rows.timestamps, dtype=np.float64)
    state = np.asarray(rows.data["flight_state"])
    if rps.shape[0] != 4 or not (np.all(np.diff(t) >= 0) and np.all(np.diff(st) >= 0)):
        raise ValueError(f"{rid}: motor packets or state rows out of order")
    del frame
    span = audio.shape[1]

    def valid(a: float) -> bool:
        b = a + CLIP_S
        i, j = round(a * NOV_NATIVE_SR), round(b * NOV_NATIVE_SR)
        if i - NOV_PAD < 0 or j + NOV_PAD > span:
            return False
        lo = int(np.searchsorted(t, a, side="right")) - 1
        hi = int(np.searchsorted(t, b, side="left")) + 1
        if lo < 0 or hi > t.size or np.diff(t[lo:hi]).max() > NOV_MAX_PACKET_GAP_S:
            return False
        if not np.all(np.isfinite(rps[:, lo:hi])) or rps[:, lo:hi].min() <= 0:
            return False
        k0 = int(np.searchsorted(st, a, side="right")) - 1
        k1 = int(np.searchsorted(st, b, side="left"))
        if not (k0 >= 0 and k1 - k0 >= 2 and bool(np.all(state[k0:k1] == NOV_AIRBORNE))):
            return False
        return flat_run(audio[:, i:j]) < NOV_NATIVE_SR // 100

    cands = [a for a in grid(0.0, span / NOV_NATIVE_SR) if valid(a)]
    val: list[float] = []
    if with_val:
        val = spread(cands, N_CLIPS["val"], guard=GUARD_S, what=f"{rid} val")
        cands = [a for a in cands if all(apart(a, v, GUARD_S) for v in val)]
    starts = spread(cands, n, guard=0.0, what=f"{rid} {'train' if with_val else 'test'}")

    def cut(a: float) -> Clip:
        i, j = round(a * NOV_NATIVE_SR), round((a + CLIP_S) * NOV_NATIVE_SR)
        pcm = decimate_audio(audio[:, i - NOV_PAD : j + NOV_PAD], NOV_NATIVE_SR, SR)
        crop = NOV_PAD * SR // NOV_NATIVE_SR
        times = a + np.arange(CLIP) / SR
        speeds = np.stack([np.interp(times, t, r) for r in rps])
        return Clip(
            a,
            np.ascontiguousarray(pcm[:, crop:-crop], dtype=np.float32),
            speeds.astype(np.float32),
        )

    main = Split(rid, [cut(a) for a in starts])
    return main, (Split(rid, [cut(a) for a in val]) if with_val else None)


def stage_november() -> tuple[dict[str, Split], dict[str, Any]]:
    train, val = nov_split(NOV_TRAIN, N_CLIPS["train"], with_val=True)
    assert val is not None
    test, _ = nov_split(NOV_TEST, N_CLIPS["test"], with_val=False)
    source = {
        "dataset": NOV_DATASET,
        "version": NOV_VERSION,
        "train_recording": NOV_TRAIN,
        "test_recording": NOV_TEST,
        "shards": NOV_SHARDS,
        "native_sr": NOV_NATIVE_SR,
        "channels": ["zoom_ch0", "zoom_ch1"],
        "rotor_order": list(NOV_ROTORS),
        "rps_basis": "published rps: every DJI Motor packet speed (RPM / 60) on the calibrated "
        "WAV clock, linear between packets",
        "resampling": f"per window scipy.signal.resample_poly 48000 -> 16000 "
        f"(decimate_audio) over the window plus {NOV_PAD} real native samples each side, "
        "then cropped",
        "validity": f"audio covers window and padding; DAT aircraft_condition.flight_state == "
        f"{NOV_AIRBORNE} (airborne) held at the start and on every row inside (>= 1 row); "
        f"motor packets bracket the window, gap <= {NOV_MAX_PACKET_GAP_S} s, all speeds > 0",
    }
    return {"train": train, "val": val, "test": test}, source


# ---- d3set ----


def d3_pins() -> dict[str, tuple[int, str]]:
    lines = D3_TSV.read_text().splitlines()
    if lines[0].split("\t") != ["path", "bytes", "sha256"]:
        raise ValueError(f"{D3_TSV}: unexpected header {lines[0]!r}")
    return {p: (int(n), h) for p, n, h in (line.split("\t") for line in lines[1:])}


def d3_fetch(raw: Path, key: str, size: int, digest: str) -> Path:
    """Pinned LFS object at the commit, streamed to ``.part`` and renamed once verified."""
    path = raw / key
    if path.is_file() and path.stat().st_size == size and sha256_file(path) == digest:
        return path
    import requests  # deferred: only the d3set rig fetches over HTTP

    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique part name: two stageings may share the cache.
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    h = hashlib.sha256()
    got = 0
    with requests.get(D3_MEDIA + quote(key), stream=True, timeout=120) as response:
        response.raise_for_status()
        with part.open("wb") as f:
            for block in response.iter_content(chunk_size=1 << 20):
                f.write(block)
                h.update(block)
                got += len(block)
    if got != size or h.hexdigest() != digest:
        part.unlink(missing_ok=True)
        raise OSError(f"D3SET {key}: got {got} B {h.hexdigest()}, pinned {size} B {digest}")
    part.replace(path)
    return path


def d3_table(path: Path, header: list[str]) -> np.ndarray:
    first = path.read_text().partition("\n")[0]
    cells = [c.strip().strip('"') for c in first.strip().split(";")]
    if cells != header:
        raise ValueError(f"{path.name}: header {cells}, expected {header}")
    return np.loadtxt(path, delimiter=";", skiprows=1, ndmin=2)


def d3_split(
    raw: Path, capture: str, n: int, *, with_val: bool, pins: dict[str, tuple[int, str]]
) -> tuple[Split, Split | None, dict[str, Any]]:
    import soundfile as sf

    files = {
        name: d3_fetch(raw, f"{capture}/{name}", *pins[f"{capture}/{name}"]) for name in D3_FILES
    }
    audio, sr = sf.read(files["drone.wav"], dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{capture}/drone.wav is {sr} Hz, expected native {SR}")
    audio = np.ascontiguousarray(audio.T)
    start_rows = [r for r in files["StartTimestamp.csv"].read_text().splitlines() if r.strip()]
    if len(start_rows) != 2 or start_rows[0].strip().strip('"') != "Start Time":
        raise ValueError(f"{capture}/StartTimestamp.csv: {start_rows!r}")
    start_ms = int(start_rows[1].strip())
    act = d3_table(files["actuator.csv"], [*D3_ROTORS, "TIMESTAMP"])
    fly = d3_table(files["isflying.csv"], ["IsFlying", "TIMESTAMP"])
    if not np.isfinite(act).all() or act[:, 4].max() > 1e12:
        raise ValueError(f"{capture}/actuator.csv: not a finite relative-ms BPF label")
    t, bpf = act[:, 4] / 1000.0, act[:, :4].T
    if bpf.max() >= D3_BPF_CEILING_HZ:
        raise ValueError(f"{capture}/actuator.csv: values up to {bpf.max()} look like PWM")
    ft, flag = (fly[:, 1] - start_ms) / 1000.0, fly[:, 0]
    if not (np.all(np.diff(t) > 0) and np.all(np.diff(ft) > 0)):
        raise ValueError(f"{capture}: label or in-air clock not strictly increasing")

    def valid(a: float) -> bool:
        b = a + CLIP_S
        lo = int(np.searchsorted(t, a, side="right")) - 1
        hi = int(np.searchsorted(t, b, side="left")) + 1
        if lo < 0 or hi > t.size or np.diff(t[lo:hi]).max() > D3_MAX_LABEL_GAP_S:
            return False
        if bpf[:, lo:hi].min() <= 0:
            return False
        k0 = int(np.searchsorted(ft, a, side="right")) - 1
        k1 = int(np.searchsorted(ft, b, side="left"))
        if k0 < 0 or k1 >= ft.size or np.diff(ft[k0 : k1 + 1]).max() > D3_MAX_FLAG_GAP_S:
            return False
        if not bool(np.all(flag[k0:k1] == 1)):
            return False
        i = round(a * SR)
        return flat_run(audio[:, i : i + CLIP]) < MAX_FLAT

    cands = [a for a in grid(0.0, audio.shape[1] / SR) if valid(a)]
    val: list[float] = []
    if with_val:
        val = spread(cands, N_CLIPS["val"], guard=GUARD_S, what=f"{capture} val")
        cands = [a for a in cands if all(apart(a, v, GUARD_S) for v in val)]
    starts = spread(cands, n, guard=0.0, what=f"{capture} {'train' if with_val else 'test'}")

    def cut(a: float) -> Clip:
        i = round(a * SR)
        rates = np.stack([np.interp(a + np.arange(CLIP) / SR, t, r) for r in bpf]) / D3_BLADES
        return Clip(a, np.ascontiguousarray(audio[:, i : i + CLIP]), rates.astype(np.float32))

    hashes = {
        name: {"bytes": pins[f"{capture}/{name}"][0], "sha256": pins[f"{capture}/{name}"][1]}
        for name in D3_FILES
    }
    main = Split(capture, [cut(a) for a in starts])
    return main, (Split(capture, [cut(a) for a in val]) if with_val else None), hashes


def stage_d3set(raw: Path) -> tuple[dict[str, Split], dict[str, Any]]:
    pins = d3_pins()
    train, val, train_files = d3_split(raw, D3_TRAIN, N_CLIPS["train"], with_val=True, pins=pins)
    assert val is not None
    test, _, test_files = d3_split(raw, D3_TEST, N_CLIPS["test"], with_val=False, pins=pins)
    channels = train.clips[0].audio.shape[0]
    source = {
        "dataset": "introlab/d3set",
        "licence": "GPL-3.0",
        "commit": D3_COMMIT,
        "media_url": D3_MEDIA,
        "files_manifest": "src/data_processing/sources/d3set_files.tsv",
        "files_manifest_sha256": sha256_file(D3_TSV),
        "train_recording": D3_TRAIN,
        "test_recording": D3_TEST,
        "raw_files": {D3_TRAIN: train_files, D3_TEST: test_files},
        "native_sr": SR,
        "channels": [f"drone.wav ch{m}" for m in range(channels)],
        "channel_basis": "every channel of the onboard drone.wav; the ground matrix.wav is "
        "off-board and not used",
        "rotor_order": list(D3_ROTORS),
        "rps_basis": f"actuator.csv per-motor BPF label (released PWM-to-BPF calibration with "
        f"manual acoustic correction; not measured on board) / {D3_BLADES} blades, linear "
        "between rows on the relative-ms clock",
        "resampling": "none: native 16 kHz PCM16 / 32768, copied verbatim",
        "validity": f"in-air flag (isflying, Unix ms - StartTimestamp) == 1 held at the start "
        f"and on every row inside, flag gaps <= {D3_MAX_FLAG_GAP_S} s; BPF rows bracket the "
        f"window, gap <= {D3_MAX_LABEL_GAP_S} s, all four > 0",
    }
    return {"train": train, "val": val, "test": test}, source


# ---- output ----


def stats(c: Clip) -> dict[str, Any]:
    return {
        "start_s": round(c.start_s, 6),
        "end_s": round(c.start_s + CLIP_S, 6),
        "rps_min": [round(float(v), 4) for v in c.rps.min(axis=1)],
        "rps_mean": [round(float(v), 4) for v in c.rps.mean(axis=1, dtype=np.float64)],
        "rps_max": [round(float(v), 4) for v in c.rps.max(axis=1)],
    }


def write_npz(path: Path, split: Split) -> dict[str, Any]:
    arrays = {
        "audio": np.stack([c.audio for c in split.clips]),
        "rps": np.stack([c.rps for c in split.clips]),
        "start_s": np.array([c.start_s for c in split.clips], dtype=np.float64),
        "recording": np.array(split.recording),
        "sample_rate": np.array(SR, dtype=np.int64),
    }
    np.savez(path, **arrays)
    audio = arrays["audio"].astype(np.float64)
    rms = np.sqrt(np.mean(audio**2, axis=(0, 2)))
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "arrays": {
            k: {"shape": list(v.shape), "dtype": str(v.dtype), "sha256": sha256_array(v)}
            for k, v in arrays.items()
        },
        "audio_rms_dbfs_per_channel": [round(float(20 * np.log10(r)), 3) for r in rms],
        "audio_peak": float(np.abs(audio).max()),
        "audio_full_scale_fraction": float(np.mean(np.abs(audio) >= 32767 / 32768)),
    }


def stage(out: Path, rig: str, raw: Path) -> Path:
    dest = out / rig
    if dest.exists():
        raise FileExistsError(f"{dest} exists; staged splits are never overwritten")
    stagers: dict[str, Callable[[], tuple[dict[str, Split], dict[str, Any]]]] = {
        "md2": stage_md2,
        "november": stage_november,
        "d3set": lambda: stage_d3set(raw),
    }
    splits, source = stagers[rig]()
    n_channels = len(source["channels"])
    for name in SPLITS:
        s = splits[name]
        if len(s.clips) != N_CLIPS[name]:
            raise ValueError(f"{rig} {name}: {len(s.clips)} clips, expected {N_CLIPS[name]}")
        for c in s.clips:
            check_clip(c, n_channels, f"{rig} {name} {s.recording}@{c.start_s}")
    if splits["train"].recording != splits["val"].recording or (
        splits["test"].recording == splits["train"].recording
    ):
        raise ValueError(f"{rig}: train/val must share a recording and test must not")
    starts = {k: [c.start_s for c in splits[k].clips] for k in SPLITS}
    checks = {
        "min_gap_train_train_s": min_gap(starts["train"]),
        "min_gap_val_val_s": min_gap(starts["val"]),
        "min_gap_train_val_s": min_gap(starts["train"], starts["val"]),
        "min_gap_test_test_s": min_gap(starts["test"]),
        "test_recording_held_out": True,
    }
    if (
        checks["min_gap_train_train_s"] < -EPS
        or checks["min_gap_val_val_s"] < GUARD_S - EPS
        or checks["min_gap_train_val_s"] < GUARD_S - EPS
        or checks["min_gap_test_test_s"] < -EPS
    ):
        raise ValueError(f"{rig}: window separation violated {checks}")
    manifest = {
        "schema": SCHEMA,
        "rig": rig,
        "sample_rate": SR,
        "clip_seconds": CLIP_S,
        "clip_samples": CLIP,
        "n_clips": N_CLIPS,
        "code": {"script": "scripts/crossflight_data.py", "sha256": sha256_file(Path(__file__))},
        "npz_keys": {
            "audio": "float32 [N, M, 64000]",
            "rps": "float32 [N, 4, 64000] rev/s, rotor_order",
            "start_s": "float64 [N] s on the recording's audio clock",
            "recording": "str scalar",
            "sample_rate": "int64 scalar 16000",
        },
        "source": source,
        "selection": {
            "grid_step_s": STRIDE_S,
            "guard_s": GUARD_S,
            "rule": "candidates pass the validity test; spread picks, for each of n equal time "
            "bins over the candidate span, the candidate nearest the bin centre that keeps the "
            "gap (ties to the earlier start). val first (>= guard apart), then train from "
            "candidates >= guard from every val window, test from its own recording; md2 train "
            "and test are frozen (source)",
            "use": "derive every statistic (levels, normalisers, priors) from train only; val "
            "for model selection; test for the final score only",
        },
        "splits": {
            k: {
                "file": f"{k}.npz",
                "recording": splits[k].recording,
                "windows": [stats(c) for c in splits[k].clips],
            }
            for k in SPLITS
        },
        "checks": checks,
    }
    body = canonical(manifest)
    # Revision-stable identity of the DATA selection: the manifest without `code`, so a
    # non-selection script edit does not change it and all cluster runs compare equal.
    selection = sha256_bytes(canonical({k: v for k, v in manifest.items() if k != "code"}))
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{rig}.", dir=out))
    try:
        records = {k: write_npz(tmp / f"{k}.npz", splits[k]) for k in SPLITS}
        import scipy

        arrays = {
            "schema": ARRAYS_SCHEMA,
            "rig": rig,
            "manifest_sha256": sha256_bytes(body),
            "selection_sha256": selection,
            "runtime": {
                "python": platform.python_version(),
                "machine": platform.machine(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
            "splits": records,
        }
        (tmp / "arrays.json").write_bytes(canonical(arrays))
        (tmp / "manifest.json").write_bytes(body)
        os.replace(tmp, dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"{rig}: staged {dest} manifest sha256 {sha256_bytes(body)}", flush=True)
    for k in SPLITS:
        r = records[k]
        print(f"  {k}: {splits[k].recording} {r['arrays']['audio']['shape']} sha256 {r['sha256']}")
    print(f"  selection sha256 {selection} (compare across clusters and script revisions)")
    return dest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="writes OUT/RIG/")
    parser.add_argument("--rig", choices=("md2", "november", "d3set"), required=True)
    parser.add_argument(
        "--raw",
        type=Path,
        help="d3set raw-file cache (default $D3SET_RAW_DIR or <tmp>/crossflight-d3set-raw); "
        "md2 and november read the dload cache (DLOAD_CACHE_DIR)",
    )
    args = parser.parse_args(argv)
    raw = args.raw or Path(
        os.environ.get("D3SET_RAW_DIR") or Path(tempfile.gettempdir()) / "crossflight-d3set-raw"
    )
    stage(args.out, args.rig, raw)


if __name__ == "__main__":
    sys.exit(main())
