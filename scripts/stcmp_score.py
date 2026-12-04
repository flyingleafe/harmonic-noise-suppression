"""Stationary generator comparison: held-out scoring, identity audits and spectrogram rasters.

Subcommands (``python scripts/stcmp_score.py SUB --help`` for each):
  score                 score source-aligned validation excerpts (university worker)
  audit                 cold audit of native fit/prediction ledgers against the staged split
  spectrograms          magnitude-only PNG rasters of the exact source and render files
  engine-family-audit   bind the stationarity audit and cold replays to one engine family receipt
  engine-storage-audit  compare canonical R2 engine state bytes with GPFS and fit markers

Also imported as a library (campaign roots, rig/method sets, Welch spectrum and
distance measures). Remote jobs run it from an old snapshot plus overlay, so the
module-level imports are exactly those of the original scorer; spectrograms and the
storage audit import their extra dependencies inside the subcommand.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import io
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, welch

B = Path("/gpfs/scratch/acw592/hns-stationary-comparison")
A = Path("/gpfs/scratch/acw592/hns-stationary-all")
P = Path("/gpfs/scratch/acw592/hns-stationary-rig-20261128")
RIGS = (
    "avq",
    "f450",
    "f330",
    "agh",
    "kuleuven",
    "dregon",
    "maverick",
    "nss",
    "salford",
    "3dr_iris",
    "agh_motor4",
)
NATIVE_METHODS = (
    "yang2025",
    "yang2025_phase",
    "lee2026_gp",
    "lee2026_gp_colored",
    "doerfler2026_eone",
    "doerfler2026_ptr",
    "doerfler2026_hpn",
    "renault2023_piano",
)
SCORING_METHODS = ("ours_matched", "ours_coherent", *NATIVE_METHODS, "ours_deployed")


def add_selection_arguments(parser, methods, *, required=False):
    parser.add_argument("--methods", nargs="+", choices=methods, default=methods, required=required)
    parser.add_argument("--rigs", nargs="+", choices=RIGS, default=RIGS)


def read_json(p):
    return json.loads(p.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def data_dir(rig):
    return (
        P / "data" if rig == "avq" else B / "data/dregon" if rig == "dregon" else A / "data" / rig
    )


def spectrum(x):
    if x.shape[1] < 4096:
        raise ValueError("native study Welch window is 4096; do not invent samples")
    return welch(
        x.astype(np.float64, copy=False),
        fs=16000,
        window="hann",
        nperseg=4096,
        noverlap=3072,
        nfft=4096,
        detrend=False,  # pyright: ignore[reportArgumentType] -- SciPy explicitly accepts False
        axis=-1,
        scaling="density",
    )


def measure(f, original, generated, hi):
    mask = (f >= 125) & (f <= hi)
    small = original[:, mask].mean() * 1.0e-10
    if not small > 0:
        raise ValueError("zero reference power")
    delta = 10 * np.log10((generated + small) / (original + small))
    lsd_m = np.sqrt(np.mean(delta[:, mask] ** 2, axis=1))
    third = []
    centers = []
    for fc in 1000 * 2.0 ** (np.arange(-9, 9) / 3):
        lo, up = fc * 2 ** (-1 / 6), fc * 2 ** (1 / 6)
        if up > hi:
            continue
        choose = (f >= lo) & (f < up)
        third.append(
            10
            * np.log10(
                (generated[:, choose] + small).sum(axis=1)
                / (original[:, choose] + small).sum(axis=1)
            )
        )
        centers.append(fc)
    third = np.stack(third, axis=1)
    return dict(
        lsd_db=float(lsd_m.mean()),
        lsd_per_mic_db=lsd_m.tolist(),
        third_octave_mae_db=float(np.abs(third).mean()),
        signed_level_db=float(
            np.mean(
                10
                * np.log10(
                    (generated[:, mask] + small).sum(axis=1)
                    / (original[:, mask] + small).sum(axis=1)
                )
            )
        ),
        band_hz=[125.0, float(hi)],
        third_centers_hz=centers,
        third_delta_db=third.mean(axis=0).tolist(),
    )


def support_membership(entries):
    columns = (
        "id",
        "key",
        "parent_version",
        "role",
        "start_s",
        "end_s",
        "pcm_sha256",
        "rates_sha256",
    )
    return sorted(tuple(z[k] for k in columns) for z in entries)


def baseline_receipt(method, rig, ident, target, pred):
    """Require the independently published native renderer's fit/target/file binding."""
    rp = B / "pred_receipts" / method / rig / (ident + ".json")
    data = read_json(rp)
    original = data.get("target", data)
    fields = ("id", "key", "role", "dataset", "start_s", "end_s", "pcm_sha256", "rates_sha256")
    if any(original.get(k) != target[k] for k in fields):
        raise ValueError(f"{rp}: target differs from source manifest")
    if (original.get("parent_version") or original.get("source_version")) != target[
        "parent_version"
    ]:
        raise ValueError(f"{rp}: wrong source revision")
    manhash = data.get("manifest_sha256") or data.get("staged_manifest_sha256")
    if (
        manhash != target["manifest_sha256"]
        or data.get("method") != method
        or data.get("rig") != rig
    ):
        raise ValueError(f"{rp}: method, rig or manifest mismatch")
    state = data.get("fit_sha256") or data.get("state_sha256")
    predicted = (
        data.get("npy_sha256") or data.get("prediction_sha256") or data.get("pred_file_sha256")
    )
    if not state or predicted != digest(pred):
        raise ValueError(f"{rp}: output file or state identity mismatch")
    return state, digest(rp), data.get("geometry_eligibility")


def outline(f, p, hi):
    edges = np.geomspace(125, hi, 121)
    idx = np.searchsorted(f, edges)
    vals = []
    freq = []
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        if a == b:
            continue
        vals.append(float(10 * np.log10(max(p[:, a:b].mean(), 1e-30))))
        freq.append(float(f[a:b].mean()))
    return dict(f_hz=freq, mic_mean_psd_dbfs_hz=vals)


def ours(model, rates, n_mics, method):
    from data_processing.noise_model.render import render_noise

    if method == "ours_coherent":
        model = copy.deepcopy(model)
        p = model["params"]
        p["shaft"]["eps"] = 0.0
        for k in ("sigma2_amp", "sigma2_phase"):
            p["pedestal"][k] = [0.0] * len(p["pedestal"][k])
    return render_noise(model, rates, sr=16000, n_mics=n_mics, seed=0)


def run(assets, out, methods, rigs, allow_missing):
    unsupported = set(methods).difference(SCORING_METHODS)
    if unsupported:
        raise ValueError(f"unsupported stationary score methods: {sorted(unsupported)}")
    bank = assets / "stationary_all/bank"
    catalog = read_json(bank / "catalog.json")
    entries = catalog["rigs"] | catalog["additional_configurations"]
    receipts = {
        "schema": "stationary-generator-spectral/1",
        "methods": methods,
        "rigs": rigs,
        "cells": [],
        "missing": [],
    }
    out.mkdir(parents=True, exist_ok=True)
    for rig in rigs:
        spec = entries[rig]
        model_path = bank / spec["payload"]
        model = read_json(model_path)
        assert digest(model_path) == spec["sha256"]
        ref_report = read_json(assets / spec["validation_receipt"])
        cases = {r["id"]: r for r in ref_report.get("cases", [])}
        man = data_dir(rig) / "manifest.json"
        rows = read_json(man)
        fit = [e for e in rows if e["split"] == "fit"]
        tests = [e for e in rows if e["split"] == "test"]
        assert fit and tests
        for i, e in enumerate(tests):
            ident = e["id"]
            source = data_dir(rig) / e["file"]
            start = e["start_s"]
            end = e["end_s"]
            nm = e["n_channels"]
            nr = e["n_rotors"]
            hi = min(7200.0, spec["band_hz"][1], 0.45 * (e.get("native_sr", 16000)))
            for t in fit:
                if (t["dataset"], t["parent_version"], t["key"], t.get("role")) == (
                    e["dataset"],
                    e["parent_version"],
                    e["key"],
                    e.get("role"),
                ) and min(t["end_s"], end) - max(t["start_s"], start) > 1.0e-5:
                    raise ValueError("fit/test overlap " + ident)
            with np.load(source, allow_pickle=False) as data:
                x = data["audio"]
                knots = data["rates"]
                times = data["times_s"]
                sr = int(data["sr"])
                assert sr == 16000
            nm0, n = x.shape
            assert nm == nm0 and knots.shape == (nr, len(times))
            assert abs(round((end - start) * sr) - n) <= 2
            sha = hashlib.sha256(x.tobytes()).hexdigest()
            rates_sha = hashlib.sha256(knots.tobytes()).hexdigest()
            if rig != "dregon" and sha != cases[ident]["source_pcm_sha256"]:
                raise ValueError("reference audio changed: " + ident)
            if rig == "dregon" and sha != e["pcm_sha256"]:
                raise ValueError("wrong DREGON excerpt hash")
            rates = np.stack([np.interp(np.arange(n) / sr, times, rate) for rate in knots])
            f, px = spectrum(x)
            meta = dict(
                rig=rig,
                id=ident,
                key=e["key"],
                setting=str(e.get("setting", e["key"])),
                dataset=e["dataset"],
                parent_version=e["parent_version"],
                role=e.get("role"),
                start_s=start,
                end_s=end,
                sr=sr,
                n_samples=n,
                n_mics=nm,
                n_sources=nr,
                pcm_sha256=sha,
                rates_sha256=rates_sha,
                manifest_sha256=digest(man),
            )
            for method in methods:
                if method == "ours_deployed" and rig != "dregon":
                    continue
                pp = B / "pred" / method / rig / (ident + ".npy")
                native_receipt = geometry_tier = None
                if method in ("ours_matched", "ours_coherent", "ours_deployed"):
                    if rig == "dregon" and method != "ours_deployed":
                        path = B / "fits/ours_matched/dregon/rig.json"
                        m = read_json(path)
                        if support_membership(fit) != support_membership(
                            m["source"]["fit_supports"]
                        ):
                            raise ValueError(
                                "DREGON matched fit comes from different training samples or rates"
                            )
                        perm = m["source"]["rotor_rows_by_key"][e["key"]]
                    else:
                        path = model_path
                        m = model
                        perm = (
                            cases[ident]["row_mapping"]
                            if rig != "dregon"
                            else ref_report["perm_motor_to_rank"]
                        )
                    y = ours(m, rates[perm], nm, method)
                    pp.parent.mkdir(parents=True, exist_ok=True)
                    np.save(pp, y)
                    modelsha = digest(path)
                elif pp.is_file():
                    y = np.load(pp, allow_pickle=False, mmap_mode="r")
                    modelsha, native_receipt, geometry_tier = baseline_receipt(
                        method, rig, ident, meta, pp
                    )
                elif allow_missing:
                    receipts["missing"].append(
                        dict(
                            **meta,
                            method=method,
                            reason="no published exact-excerpt prediction; see eligibility ledger",
                        )
                    )
                    continue
                else:
                    raise FileNotFoundError(pp)
                if y.shape != x.shape or not np.isfinite(y).all() or not np.any(y):
                    raise ValueError(
                        f"{method}/{rig}/{ident}: nonfinite, silent, or incorrect shape {y.shape} for {x.shape}"
                    )
                fy, py = spectrum(y)
                assert np.array_equal(f, fy)
                metrics = measure(f, px, py, hi)
                common = measure(f, px, py, 3600.0)
                receipt = dict(
                    **meta,
                    method=method,
                    pred_sha256=digest(pp),
                    fit_sha256=modelsha,
                    native_pred_receipt_sha256=native_receipt,
                    geometry_tier=geometry_tier,
                    metrics=metrics,
                    common3600=common,
                    ref_curve=outline(f, px, hi),
                    gen_curve=outline(f, py, hi),
                )
                if i == 0:
                    folder = out / "listen" / rig
                    folder.mkdir(parents=True, exist_ok=True)
                    # No recorded KU speech; all synthetic and allowed reference clips private. One mic, no gain correction.
                    for arm, v in [("real", x), (method, y)]:
                        if arm == "real" and rig == "kuleuven":
                            continue
                        play_sr = min(int(spec.get("playback_sr", sr)), sr)
                        audio = v[0, : min(n, sr)]
                        if play_sr != sr:
                            gcd = np.gcd(play_sr, sr)
                            audio = resample_poly(audio, play_sr // gcd, sr // gcd)
                        sf.write(
                            folder / (arm + ".wav"),
                            audio.astype("f4"),
                            play_sr,
                            subtype="FLOAT",
                        )
                receipts["cells"].append(receipt)
    (out / "scores.json").write_text(
        json.dumps(receipts, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print("SCORED", len(receipts["cells"]), "missing", len(receipts["missing"]), flush=True)


# Audit: native fit and prediction identity ledgers.
def smallsha(z):
    return hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()


def verify(method, rig, partial=False):
    if method not in NATIVE_METHODS:
        raise ValueError(f"unsupported stationary native audit method: {method}")
    folder = data_dir(rig)
    manifest = folder / "manifest.json"
    rows = read_json(manifest)
    sha = digest(manifest)
    if (
        rig == "dregon"
        and sha != "4c164fd03a863cf99d596bf3126d41cd11a4d739f6e661635b2519e42daadb83"
    ):
        raise ValueError("stale DREGON split")
    fits = B / "fits" / method / rig
    fitpath = next(
        (fits / name for name in ("fit_receipt.json", "fit.json") if (fits / name).is_file()), None
    )
    if fitpath is None:
        if partial:
            return None
        raise FileNotFoundError(fits)
    fit = read_json(fitpath)
    msha = fit.get("manifest_sha256") or fit.get("staged_manifest_sha256")
    if sha != msha:
        raise ValueError(f"{fitpath}: wrong training manifest")
    if fit.get("smoke") or fit.get("method") != method or fit.get("rig") != rig:
        raise ValueError(f"{fitpath}: smoke/wrong method or rig")
    state = fit.get("state_sha256") or fit.get("fit_sha256") or fit.get("fit_state_sha256")
    trained = fit.get("status") in ("completed", "trained")
    if not trained and fit.get("status") != "inapplicable":
        raise ValueError(f"{fitpath}: invalid fit status")
    if trained:
        if fit.get("state_sha256"):
            state_path = fits / "state.tgz"
        elif fit.get("fit_state_gpfs"):
            state_path = Path(fit["fit_state_gpfs"])
        else:
            state_path = fits / (fit.get("state") or "state.json")
        if not state or digest(state_path) != state:
            raise ValueError(f"{method}/{rig}: state checksum mismatch")
    fitrows = fit.get("train_supports") or fit.get("training_supports") or fit.get("supports")
    if not isinstance(fitrows, list):
        raise ValueError(f"{fitpath}: missing training inventory")
    expected = {r["id"]: r for r in rows if r["split"] == "fit"}
    got = {r["id"]: r for r in fitrows}
    if set(expected) != set(got):
        raise ValueError(f"{fitpath}: trained on different excerpt IDs")

    def check(r, target):
        with np.load(folder / r["file"], allow_pickle=False) as z:
            clock = z["times_s"]
            pcm, rt, ts = map(smallsha, (z["audio"], z["rates"], clock))
        if rig == "avq":
            known = np.arange(0.5, r["end_s"] - r["start_s"], 1.0)
            if not np.array_equal(clock, known):
                raise ValueError(
                    f"{r['id']}: AVQ acoustic rate centres differ from the native 1-Hz guide"
                )
        if rig == "dregon":
            known = [0, 2.5, 7.5, 10] if r["split"] == "fit" else [0, 1.5, 6.5, 8]
            if not np.array_equal(clock, known):
                raise ValueError(f"{r['id']}: times differ from the frozen DREGON witness clock")
        assert (
            target["id"] == r["id"]
            and target["split"] == r["split"]
            and target["key"] == r["key"]
            and target["role"] == r["role"]
        )
        if (
            pcm != target["pcm_sha256"]
            or rt != target["rates_sha256"]
            or ts != (target.get("times_sha256") or target.get("times_s_sha256"))
        ):
            raise ValueError(f"{r['id']}: PCM/rates/times checksum mismatch")
        return pcm, rt, ts

    for ident, r in expected.items():
        check(r, got[ident])
    outcomes = []
    for r in [e for e in rows if e["split"] == "test"]:
        ident = r["id"]
        p = B / "pred_receipts" / method / rig / (ident + ".json")
        pred = B / "pred" / method / rig / (ident + ".npy")
        j = read_json(p)
        check(r, j.get("target", j))
        status = j["status"]
        reason = j.get("reason")
        if (j.get("manifest_sha256") or j.get("staged_manifest_sha256") or msha) != sha:
            raise ValueError(f"{p}: wrong split")
        if status == "inapplicable":
            if pred.is_file() or not reason:
                raise ValueError(f"{p}: orphan output or missing eligibility reason")
            h = None
        else:
            if not trained or status not in ("rendered", "trained", "completed"):
                raise ValueError(f"{p}: no completed native fit")
            if (j.get("fit_sha256") or j.get("state_sha256")) != state:
                raise ValueError(f"{p}: state mismatch")
            h = digest(pred)
            if h != (
                j.get("pred_file_sha256") or j.get("prediction_sha256") or j.get("npy_sha256")
            ):
                raise ValueError(f"{p}: prediction file mismatch")
        outcomes.append(
            dict(
                id=ident,
                status=status,
                reason=reason,
                pred_sha256=h,
                pred_receipt_sha256=digest(p),
                evidence=f"pred_receipts/{method}/{rig}/{ident}.json",
            )
        )
    # Number of discrete training frames is not the number of independent takes.
    return dict(
        rig=rig,
        method=method,
        manifest_sha256=sha,
        fit_sha256=state,
        fit_receipt_sha256=digest(fitpath),
        status=fit["status"],
        source_overlay_sha256=fit.get("source_overlay_sha256"),
        fit_reason=fit.get("reason"),
        geometry_tier=fit.get("geometry_eligibility"),
        source_method_version=fit.get("method_version") or fit.get("schema"),
        native_windows=fit.get("native_windows"),
        optimizer_updates=fit.get("optimizer_updates"),
        epochs=fit.get("epochs"),
        fit_ids=list(expected),
        targets=outcomes,
    )


# Spectrograms: magnitude-only display rasters.
SR = 16_000
N_FFT = 2048
HOP = 128
F_MIN = 4 * SR / N_FFT
F_LINEAR_TO = 500.0
LINEAR_ROWS = int((F_LINEAR_TO - F_MIN) / (SR / N_FFT))
RANGE_DB = 70.0
HEADROOM_DB = 6.0
REFERENCE_PERCENTILE = 99
N_CLIPS = 28
N_PREDICTIONS = 271
METHOD_SET = frozenset(SCORING_METHODS)
N_COLORS = 64
# Independently reviewed 29 November display-raster release (not a PCM archive).
REVIEWED_RASTERS_SHA256 = "0965c938f0b908baf736b67ae883f4a26d1ddf42c3194ebeff5d583b6ea16758"


def load_reviewed(by_clip):
    clips = defaultdict(lambda: defaultdict(dict))
    # Historical published tables may also contain methods outside the current comparison.
    with by_clip.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            method = row["method"]
            if method not in METHOD_SET:
                continue
            rig, ident = row["rig"], row["id"]
            if rig not in RIGS or (method == "ours_deployed" and rig != "dregon"):
                raise ValueError(f"unexpected scored key: {rig}/{ident}/{method}")
            by_method = clips[rig][ident]
            if method in by_method:
                raise ValueError(f"duplicate scored key: {rig}/{ident}/{method}")
            by_method[method] = row
    counts = Counter()
    for rig, by_id in clips.items():
        for ident, by_method in by_id.items():
            ref = by_method["ours_matched"]
            for method, row in by_method.items():
                for field in (
                    "key",
                    "setting",
                    "start_s",
                    "end_s",
                    "n_samples",
                    "pcm_sha256",
                    "rates_sha256",
                ):
                    if row[field] != ref[field]:
                        raise ValueError(f"unpaired scored source: {rig}/{ident}/{method}, {field}")
                counts[method] += 1
    if (
        set(clips) != set(RIGS)
        or sum(map(len, clips.values())) != N_CLIPS
        or set(counts) != METHOD_SET
        or counts.total() != N_PREDICTIONS
    ):
        raise ValueError(f"incomplete reviewed inventory: {counts}")
    return clips, counts


def source_audio(folder, entry, ref):
    if (
        entry["key"] != ref["key"]
        or str(entry.get("setting", entry["key"])) != ref["setting"]
        or entry["start_s"] != float(ref["start_s"])
        or entry["end_s"] != float(ref["end_s"])
    ):
        raise ValueError("source manifest clock or recording identity differs from reviewed score")
    with np.load(folder / entry["file"], allow_pickle=False) as data:
        audio = data["audio"]
        if int(data["sr"]) != SR or audio.shape != (entry["n_channels"], int(ref["n_samples"])):
            raise ValueError(f"source sample rate or shape changed: {audio.shape}")
    if abs(round((entry["end_s"] - entry["start_s"]) * SR) - audio.shape[1]) > 2:
        raise ValueError("source sample count differs from manifest clock")
    actual = hashlib.sha256(audio.tobytes()).hexdigest()
    if actual != ref["pcm_sha256"]:
        raise ValueError(f"source pcm_sha256 {actual} != reviewed {ref['pcm_sha256']}")
    return audio


def frequency_projection(f_max):
    """Mean density per display band using the overlap with native FFT bin cells."""
    from scipy.sparse import csr_matrix

    df = SR / N_FFT
    # Even the narrowest (lowest-frequency) log row spans at least one FFT bin.
    n_log = math.floor(math.log(f_max / F_LINEAR_TO) / math.log1p(df / F_LINEAR_TO))
    linear_edges = np.linspace(F_MIN, F_LINEAR_TO, LINEAR_ROWS + 1)
    log_edges = np.geomspace(F_LINEAR_TO, f_max, n_log + 1)
    edges = np.concatenate((linear_edges[:-1], log_edges))
    centers = np.concatenate(
        ((linear_edges[:-1] + linear_edges[1:]) / 2, np.sqrt(log_edges[:-1] * log_edges[1:]))
    )
    half_edges = df * (np.arange(N_FFT // 2 + 2) - 0.5)
    overlaps = np.minimum(edges[1:, None], half_edges[None, 1:]) - np.maximum(
        edges[:-1, None], half_edges[None, :-1]
    )
    weights = np.maximum(overlaps, 0) / np.diff(edges)[:, None]
    return centers, csr_matrix(weights, dtype=np.float32)


def spectrogram(audio, projection, window):
    """One-sided Hann periodogram density: FS²/Hz before the final logarithm."""
    from scipy.fft import rfft

    if not np.isfinite(audio).all() or not np.any(audio) or audio.shape[1] < N_FFT:
        raise ValueError("nonfinite, silent or too-short audio")
    n_mics, n_samples = audio.shape
    n_frames = 1 + (n_samples - N_FFT) // HOP
    summed = np.zeros((projection.shape[0], n_frames), dtype=np.float32)
    for mic in audio:
        frames = np.lib.stride_tricks.sliding_window_view(mic, N_FFT)[::HOP]
        for lo in range(0, n_frames, 128):
            hi = min(lo + 128, n_frames)
            block = np.multiply(frames[lo:hi], window, dtype=np.float32)
            power = np.abs(cast(np.ndarray, rfft(block, axis=-1)))
            np.square(power, out=power)
            power[:, 1:-1] *= 2
            summed[:, lo:hi] += projection @ power.T
    summed /= n_mics * SR * np.square(window, dtype=np.float64).sum()
    np.maximum(summed, np.float32(1e-30), out=summed)
    np.log10(summed, out=summed)
    summed *= 10
    return summed


def raster(db, db_min, db_max, colors):
    from PIL import Image

    # Indexed PNG contains only clipped/quantized display colors, highest log row on top.
    scaled = np.clip((db[::-1] - db_min) / (db_max - db_min), 0, 1)
    pixels = np.rint(scaled * (N_COLORS - 1)).astype(np.uint8)
    image = Image.fromarray(pixels)
    image.putpalette(colors)
    with io.BytesIO() as f:
        image.save(f, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode("ascii")


def project_rasters(by_clip, catalog, out, raster_source, source_by_clip):
    """Reuse the already-verified display raster bytes without accessing audio."""
    clips, counts = load_reviewed(by_clip)
    source_clips, _ = load_reviewed(source_by_clip)
    if source_clips != clips:
        raise ValueError("reuse requires exactly the same scored rows for every active prediction")
    payload = raster_source.read_bytes()
    source_sha256 = hashlib.sha256(payload).hexdigest()
    if source_sha256 != REVIEWED_RASTERS_SHA256:
        raise ValueError(
            f"unrecognized source raster SHA-256 {source_sha256}; expected {REVIEWED_RASTERS_SHA256}"
        )
    result = json.loads(payload)
    del payload
    if (
        result["schema"] != "stcmp-spectrograms/1"
        or result["by_clip_sha256"] != digest(source_by_clip)
        or result["catalog_sha256"] != digest(catalog)
    ):
        raise ValueError("source spectrograms do not match the frozen score table and catalog")
    previous = result["clips"]
    if set(previous) != set(clips) or any(set(previous[rig]) != set(clips[rig]) for rig in clips):
        raise ValueError("source spectrogram inventory does not match the frozen score table")
    for rig, by_id in clips.items():
        for ident, by_method in by_id.items():
            clip = previous[rig][ident]
            ref = by_method["ours_matched"]
            if any(clip[k] != float(ref[k]) for k in ("start_s", "end_s")):
                raise ValueError(f"source spectrogram clock changed: {rig}/{ident}")
            clip["images"] = {m: clip["images"][m] for m in ("real", *by_method)}
    result["by_clip_sha256"] = digest(by_clip)
    result["source_spectrograms_sha256"] = source_sha256
    publish(out, result, counts)


def spectrograms_run(by_clip, catalog, out):
    from matplotlib import colormaps
    from scipy.signal import get_window

    clips, counts = load_reviewed(by_clip)
    spec = read_json(catalog)
    rigs = spec["rigs"] | spec["additional_configurations"]
    window = get_window("hann", N_FFT, fftbins=True).astype(np.float32)
    colors = colormaps["inferno"](np.linspace(0, 1, N_COLORS), bytes=True)[:, :3]
    result = {
        "schema": "stcmp-spectrograms/1",
        "by_clip_sha256": digest(by_clip),
        "catalog_sha256": digest(catalog),
        "n_fft": N_FFT,
        "hop": HOP,
        "sr": SR,
        "frequency_linear_to_hz": F_LINEAR_TO,
        "palette": ["#" + rgb.tobytes().hex() for rgb in colors],
        "processing": {
            "window": "periodic Hann",
            "padding": False,
            "detrend": False,
            "window_s": N_FFT / SR,
            "hop_s": HOP / SR,
            "fft_bin_hz": SR / N_FFT,
            "unit": "dBFS/Hz (1 FS²/Hz reference; full-scale sample amplitude = 1)",
            "normalization": "Squared FFT magnitude divided by sr * sum(window**2); interior positive-frequency bins doubled",
            "microphones": "Equal mean of per-channel periodogram densities in linear power, not waveform averaging",
            "frequency_projection": "FFT-bin densities averaged by overlap with linear FFT-width cells below 500 Hz, then equal log-Hz cells; f_min and f_max are cell edges",
            "time_projection": "One column per unpadded STFT frame, center (FFT/2 + index * hop) / sr relative to clip start; column edges half a hop from centers",
            "db_min_floor": -300,
            "color_scale": f"inferno, {N_COLORS} colors; common to every panel within a clip; saturates outside the display range",
            "color_reference_percentile": REFERENCE_PERCENTILE,
            "color_headroom_db": HEADROOM_DB,
            "color_range_db": RANGE_DB,
        },
        "clips": {},
    }
    palette = colors.tobytes()
    projections = {}
    failures = []
    for rig, by_id in clips.items():
        folder = data_dir(rig)
        manifest = folder / "manifest.json"
        entries = {e["id"]: e for e in read_json(manifest) if e["split"] == "test"}
        if set(entries) != set(by_id):
            raise ValueError(f"{rig}: reviewed clip IDs differ from test manifest")
        rendered = result["clips"][rig] = {}
        for ident, by_method in by_id.items():
            entry = entries[ident]
            f_max = min(7200.0, rigs[rig]["band_hz"][1], 0.45 * entry.get("native_sr", SR))
            if f_max not in projections:
                projections[f_max] = frequency_projection(f_max)
            freqs, projection = projections[f_max]
            try:
                audio = source_audio(folder, entry, by_method["ours_matched"])
                db = spectrogram(audio, projection, window)
            except (OSError, ValueError) as exc:
                failures.append(f"{rig}/{ident}/real: {exc}")
                continue
            upper = float(np.percentile(db, REFERENCE_PERCENTILE)) + HEADROOM_DB
            lower = upper - RANGE_DB
            images = {"real": raster(db, lower, upper, palette)}
            for method, reviewed in by_method.items():
                path = B / "pred" / method / rig / (ident + ".npy")
                try:
                    actual = digest(path)
                    if actual != reviewed["pred_sha256"]:
                        raise ValueError(
                            f"prediction file SHA-256 {actual} != reviewed {reviewed['pred_sha256']}"
                        )
                    pred = np.load(path, allow_pickle=False, mmap_mode="r")
                    if pred.shape != audio.shape:
                        raise ValueError(f"prediction shape {pred.shape} != source {audio.shape}")
                    images[method] = raster(
                        spectrogram(pred, projection, window), lower, upper, palette
                    )
                except (OSError, ValueError) as exc:
                    failures.append(f"{rig}/{ident}/{method}: {exc}")
            rendered[ident] = {
                "start_s": float(entry["start_s"]),
                "end_s": float(entry["end_s"]),
                "n_mics": audio.shape[0],
                "f_min": F_MIN,
                "linear_rows": LINEAR_ROWS,
                "f_max": f_max,
                "times_s": ((N_FFT // 2 + HOP * np.arange(db.shape[1])) / SR).tolist(),
                "freqs_hz": freqs.tolist(),
                "db_min": lower,
                "db_max": upper,
                "images": images,
            }
            print(
                f"{rig}/{ident}: {len(images)} panels, {db.shape[1]} frames × {db.shape[0]} bands",
                flush=True,
            )
    if failures:
        raise SystemExit(
            f"{len(failures)} frozen input(s) unavailable or changed:\n" + "\n".join(failures)
        )
    publish(out, result, counts)


def publish(out, result, counts):
    payload = (json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n").encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_bytes(payload)
    tmp.replace(out)
    finished = [clip for by_id in result["clips"].values() for clip in by_id.values()]
    print(f"{hashlib.sha256(payload).hexdigest()}  {out} ({len(payload):,} bytes)")
    print(f"Panels per method: {dict(sorted(counts.items())) | {'real': len(finished)}}")
    print("Clips per rig:", {rig: len(by_id) for rig, by_id in result["clips"].items()})
    print("Frequency caps (Hz):", dict(sorted(Counter(c["f_max"] for c in finished).items())))
    for label, values in (
        ("Clip durations (s)", [c["end_s"] - c["start_s"] for c in finished]),
        ("Frame counts", [len(c["times_s"]) for c in finished]),
        ("Frequency rows", [len(c["freqs_hz"]) for c in finished]),
        ("Upper color limits (dBFS/Hz)", [c["db_max"] for c in finished]),
    ):
        print(f"{label} min/median/max: {np.percentile(values, [0, 50, 100]).round(4).tolist()}")


# Engine family closure.
def cold_ledgers():
    for path in sorted((B / "verification").glob("engine-*.json")):
        body = read_json(path)
        for identity, replay in body.get("restored", {}).items():
            yield identity, replay, path


def engine_family(method):
    prefix = f"doerfler2026_{method}"
    candidates = list(cold_ledgers())
    arms = []
    for rig in RIGS:
        record = verify(prefix, rig)
        folder = B / "fits" / prefix / rig
        fit = read_json(folder / "fit_receipt.json")
        outcome = dict(record)
        if rig == "kuleuven":
            if (
                fit["status"] != "inapplicable"
                or len(record["targets"]) != 5
                or any(t["status"] != "inapplicable" for t in record["targets"])
            ):
                raise ValueError(f"{prefix}/kuleuven: expected the five native-framing exclusions")
        else:
            if (
                fit["status"] != "trained"
                or fit["epochs"] != 100
                or fit["seed"] != 0
                or not fit["restored_fit_check"]["rms"] > 0
            ):
                raise ValueError(f"{prefix}/{rig}: incomplete or non-native fit")
            geom = fit["geometry_sha256"]
            for name in ("geometry.json", "geometry.npz"):
                if digest(folder / name) != geom[name]:
                    raise ValueError(f"{prefix}/{rig}: geometry hash mismatch")
            meta = read_json(folder / "geometry.json")
            if any(meta[k] != fit[k] for k in ("method", "rig", "state_sha256", "manifest_sha256")):
                raise ValueError(f"{prefix}/{rig}: geometry fit mismatch")
            wanted = {}
            for target in record["targets"]:
                pred_receipt = read_json(B / target["evidence"])
                wanted[target["id"]] = pred_receipt["pred_pcm_sha256"]
            cpu = fit.get("render_device", fit.get("device")) == "cpu"
            matches = []
            for identity, replay, path in candidates:
                if (
                    identity != f"{method}/{rig}"
                    or replay.get("state_sha256") != fit["state_sha256"]
                ):
                    continue
                if {x["id"]: x["saved_draw_sha256"] for x in replay["checks"]} != wanted:
                    continue
                if (
                    cpu
                    and replay["policy"] != "same-device PTR CPU equality, native replay tolerance"
                ):
                    continue
                matches.append((path, replay))
            if not matches:
                raise ValueError(
                    f"{prefix}/{rig}: no independent replay covers all frozen draws of this state"
                )
            selected, replay = matches[-1]
            outcome.update(
                geometry_sha256=geom,
                cold_replay=str(selected.relative_to(B)),
                cold_replay_sha256=digest(selected),
                cold_comparison=replay["policy"],
                cold_checks=replay["checks"],
            )
        arms.append(outcome)
    n_trained = sum(x["status"] == "trained" for x in arms)
    n_draws = sum(len(x["targets"]) for x in arms if x["status"] == "trained")
    if (len(arms), n_trained, n_draws) != (11, 10, 23):
        raise ValueError(f"{prefix}: expected 11 configurations, 10 fits and 23 actual draws")
    return {
        "schema": "stcmp-native-engine-family-closure/1",
        "method": prefix,
        "fits": arms,
        "n_fits": n_trained,
        "n_draws": n_draws,
        "n_inapplicable": 5,
    }


# Engine storage: canonical R2 versus GPFS state bytes.
def storage_check(store, r2, prefix, method, rig):
    base = B / "fits" / method / rig
    marker = base / "fit_receipt.json"
    row = read_json(marker)
    if row["rig"] != rig or row["method"] != method:
        raise ValueError(f"{base}: wrong canonical marker")
    key_root = f"{prefix}/{rig}"
    obj = r2.get_object(Bucket=store.bucket, Key=f"{key_root}/fit_receipt.json")
    with obj["Body"] as body:
        marker_r2_hash = hashlib.sha256(body.read()).hexdigest()
    if marker_r2_hash != digest(marker):
        raise ValueError(f"{base}: R2 and GPFS fit markers differ")
    key = f"{key_root}/state.tgz"
    state_path = base / "state.tgz"
    if rig == "kuleuven":
        listing = r2.list_objects_v2(Bucket=store.bucket, Prefix=key, MaxKeys=1)
        if (
            row["status"] != "inapplicable"
            or state_path.exists()
            or listing.get("KeyCount", 0) != 0
        ):
            raise ValueError(f"{base}: KU must not have a fitted state")
        return {"rig": rig, "status": "inapplicable", "marker_sha256": marker_r2_hash}
    if row["status"] != "trained":
        raise ValueError(f"{base}: missing trained state")
    expected = row["state_sha256"]
    gpfs_sha = digest(state_path)
    obj = r2.get_object(Bucket=store.bucket, Key=key)
    with obj["Body"] as body:
        r2_sha = hashlib.file_digest(body, "sha256").hexdigest()
    size = state_path.stat().st_size
    if gpfs_sha != expected or r2_sha != expected or size != obj["ContentLength"]:
        raise ValueError(
            f"{base}: GPFS={gpfs_sha}, R2={r2_sha}, receipt={expected}, size={size}/{obj['ContentLength']}"
        )
    print(f"Verified {method}/{rig}: {size} bytes, SHA256 {expected}", flush=True)
    return {
        "rig": rig,
        "status": "trained",
        "gpfs_sha256": gpfs_sha,
        "r2_get_sha256": r2_sha,
        "marker_state_sha256": expected,
        "marker_sha256": marker_r2_hash,
        "size_bytes": size,
        "r2_key": key,
        "r2_etag": obj.get("ETag"),
    }


# Subcommands.
def score(v):
    """Score full, source-aligned stationary validation excerpts on the university worker.

    Reference clip identifiers and clocks come only from the frozen input manifests.
    Weights: mean across microphones per excerpt; average excerpts within the
    original recording, then original recordings within a setting, then settings
    within each drone. No fitting, loudness normalization, test alignment or trim.
    """
    run(v.assets, v.out, v.methods, v.rigs, v.allow_missing)


def audit(s):
    """Cold audit of published native fit/prediction ledgers against the staged split.

    Store only small identity records; leave PCM and large native checkpoints on
    university storage.
    """
    ledger = []
    for method in s.methods:
        for rig in s.rigs:
            entry = verify(method, rig, s.partial)
            if entry is not None:
                ledger.append(entry)
    s.out.mkdir(parents=True, exist_ok=True)
    (s.out / "audit.json").write_text(
        json.dumps(
            {"schema": "stcmp-native-identity-audit/1", "fits": ledger}, indent=2, allow_nan=False
        )
        + "\n"
    )
    print(
        "validated",
        len(ledger),
        "native fit outcomes and",
        sum(len(r["targets"]) for r in ledger),
        "prediction receipts",
        flush=True,
    )


def spectrograms(args):
    """Build magnitude-only PNGs of the exact stationary validation source and render files.

    Generate from frozen audio on uni-cpu with ``scripts/stcmp.sh spectrograms``, or
    reuse validated raster bytes locally with --reuse. No phase or PCM is exported.
    """
    if args.reuse:
        project_rasters(args.by_clip, args.catalog, args.out, *args.reuse)
    else:
        spectrograms_run(args.by_clip, args.catalog, args.out)


def engine_family_audit(args):
    """Bind the common stationarity audit and per-case cold replays to one final native family receipt."""
    payload = engine_family(args.method)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    args.out.write_bytes(raw)
    print(
        f"{payload['method']}: 10 actual native fits, 23 verified draws, 5 inapplicable KU excerpts; "
        f"receipt sha256={hashlib.sha256(raw).hexdigest()}",
        flush=True,
    )


def engine_storage_audit(args):
    """Compare the actual canonical R2 state object bytes with GPFS and native fit markers."""
    from training.artifacts import mirror_store

    method = f"doerfler2026_{args.method}"
    store, subkey = mirror_store(f"stationary_generator_comparison/fits/{method}")
    r2 = store._get_client()
    prefix = f"{store._key_root()}/{subkey}"
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda rig: storage_check(store, r2, prefix, method, rig), RIGS))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.out,
        {
            "schema": "stcmp-native-engine-storage/1",
            "method": method,
            "records": rows,
            "policy": "Raw R2 GET streaming SHA256 on university compute; compare actual GPFS file bytes and exact GPFS/R2 marker bytes. No artifacts downloaded to workstation.",
        },
    )
    print(f"{args.out.name} SHA256 {digest(args.out)}", flush=True)


def main():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = cli.add_subparsers(dest="cmd", required=True)

    def command(name, func):
        doc = func.__doc__
        cmd_parser = sub.add_parser(name, help=doc.splitlines()[0], description=doc)
        cmd_parser.set_defaults(func=func)
        return cmd_parser

    a = command("score", score)
    a.add_argument("assets", type=Path)
    a.add_argument("out", type=Path)
    add_selection_arguments(a, SCORING_METHODS, required=True)
    a.add_argument("--allow-missing", action="store_true")
    a = command("audit", audit)
    a.add_argument("out", type=Path)
    add_selection_arguments(a, NATIVE_METHODS)
    a.add_argument("--partial", action="store_true")
    parser = command("spectrograms", spectrograms)
    parser.add_argument("by_clip", type=Path, help="reviewed by_clip.tsv")
    parser.add_argument("catalog", type=Path, help="stationary bank catalog with scoring band caps")
    parser.add_argument("out", type=Path, help="path for spectrograms.json")
    parser.add_argument(
        "--reuse",
        type=Path,
        nargs=2,
        metavar=("RASTER_JSON", "SOURCE_BY_CLIP_TSV"),
        help="reuse validated raster bytes from a historical comparison snapshot",
    )
    p = command("engine-family-audit", engine_family_audit)
    p.add_argument("method", choices=("ptr", "hpn"))
    p.add_argument("out", type=Path)
    p = command("engine-storage-audit", engine_storage_audit)
    p.add_argument("method", choices=("ptr", "hpn"))
    p.add_argument("out", type=Path)
    args = cli.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
