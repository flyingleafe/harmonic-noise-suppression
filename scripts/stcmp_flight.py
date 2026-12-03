"""Free-flight generator comparison and flight rescoring for the 2026-11-28 generator-week deck.

GPFS jobs stage exact disjoint flight supports, fit D3SET's proposed generator, and export
private, short flight comparisons plus unscaled, common-band metric rows. Remote exports use
the exact staged target and recorded prediction receipt, never real PCM in the result bundle;
the local export rebuilds references from frozen inputs and packages the deck's flight
galleries. Two uni-cpu workers rescore MD2 and the accepted DREGON flight fit on the
stationary common band.

Subcommands:
  stage           stage exact disjoint flight supports on GPFS
  proposed        fit D3SET's proposed generator on the staged fit windows, then render
  render          render the D3SET proposed fit on the staged held-out controls
  export-remote   verify one family's receipts; export previews and common-band metrics
  export-local    rebuild references locally and package the deck's flight galleries
  md2-common      rescore one MD2 replay arm on the common band (uni-cpu worker)
  replay-dregon   rescore the accepted DREGON flight fit on five frozen windows (uni-cpu)

Jobs run this file from an older repo snapshot plus overlay: module scope imports only the
standard library and numpy; each subcommand imports what it needs.
"""

from __future__ import annotations

import csv
import inspect
import io
import json
import os
from argparse import ArgumentParser, Namespace, RawDescriptionHelpFormatter
from dataclasses import replace
from functools import partial
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from shutil import copyfile
from statistics import mean
from typing import Any, cast
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "writing" / "slides" / "2026-11-28_generator-week"
ASSET = DECK / "assets" / ".cache" / "flights"
RESULTS = ROOT / "results" / "freeflight_generator_comparison"
NOVEMBER = ROOT / "results" / "november_cruise_generator"
MD2 = ROOT / "writing" / "reports" / "2026-11-15_generator-baselines-explainer"
NOV_RIGS = ("november_m100_fly018", "november_m100_fly022")
SR = 16000
PREVIEW_S = 4
DISPLAY_RANGE_DB = 65
METHODS = {
    "ours_matched": "Proposed generator",
    "stochastic": "Proposed generator",
    "stochastic_coherent": "Proposed, no added tone variation",
    "yang2025": "Yang pulses · integer clock",
    "yang2025_phase": "Yang pulses · phase carry",
    "lee2026_gp": "Coefficient GP · white residual",
    "lee2026_gp_colored": "Coefficient GP · coloured residual",
    "doerfler2026_eone": "EONE-RPS · fitted curve bank",
    "doerfler2026_ptr": "PTR",
    "doerfler2026_hpn": "HPN",
    "renault2023_piano": "DDSP-Piano",
}
FLIGHT_METHODS = METHODS.keys() - {"stochastic", "stochastic_coherent"}
MD2_METHODS = METHODS.keys() - {"ours_matched"}
D3_COMMIT = "b7f80cfbb1393ed490a8677cb1550ed95b076718"
D3_PIN = "2f9a85db202c58ea3f61375301874ded6f8b060e582e689da320abee49953402"
D3_KEY = "Flights/Training/25 oct"
D3_RIG = "d3set_25_oct"
D3_RATE = "Released PWM-to-BPF calibration with manual acoustic correction; divided by two blades; not measured on board."
NOV_RATE = "Measured DJI motor packets on the calibrated WAV clock."
D3_FIT = (26, 32, 38, 43, 58, 63, 83, 90)
D3_TEST = (48, 72)


def sha_array(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def support(
    root, *, rig, dataset, pin, key, role, native_sr, split, i, start, audio, rps, rate_source
):
    ident = f"{split}_{i:02d}"
    name = ident + ".npz"
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    rates = np.ascontiguousarray(rps)
    n = audio.shape[1]
    end = start + n / SR
    assert rates.shape == (4, n) and np.isfinite(rates).all() and rates.min() > 0
    assert np.isfinite(audio).all() and np.any(audio)
    fmax = 3600 if native_sr == 8000 else 7900
    np.savez(root / name, audio=audio, rates=rates, times_s=np.arange(n) / SR, sr=SR)
    return dict(
        id=ident,
        file=name,
        rig=rig,
        dataset=dataset,
        parent_version=pin,
        key=key,
        role=role,
        recording=key,
        start_s=start,
        end_s=end,
        split=split,
        sr=SR,
        native_sr=native_sr,
        blades=2,
        mics=list(range(len(audio))),
        n_samples=n,
        n_channels=len(audio),
        n_rotors=4,
        n_physical_rotors=4,
        rates_reference=rate_source,
        band_hz=[30, fmax],
        fit_band_hz=[30, fmax],
        pcm_sha256=sha_array(audio),
        rates_sha256=sha_array(rates),
        npz_sha256=digest(root / name),
    )


def stage_november(root, rig, source):
    import november_cruise_inputs as nov_inputs

    key = rig.removeprefix("november_m100_").upper()
    entries = []
    for part, split in [("fit", "fit"), ("holdout", "test")]:
        with np.load(source / "inputs" / key / f"{part}.npz", allow_pickle=False) as archive:
            assert int(archive["sr"]) == SR
            for i, (a, r, start) in enumerate(
                zip(archive["audio"], archive["rps"], archive["start_s"], strict=True)
            ):
                entries.append(
                    support(
                        root,
                        rig=rig,
                        dataset=nov_inputs.DATASET,
                        pin=nov_inputs.VERSION,
                        key=key,
                        role="audio",
                        native_sr=48000,
                        split=split,
                        i=i + 1,
                        start=float(start),
                        audio=a,
                        rps=r,
                        rate_source=NOV_RATE,
                    )
                )
    return entries


def d3_data(root):
    import soundfile as sf

    files = ("drone.wav", "actuator.csv", "isflying.csv", "StartTimestamp.csv")
    tsv = Path("src/data_processing/sources/d3set_files.tsv")
    pinned = dict(
        (k, (int(size), h))
        for k, size, h in (line.split("\t") for line in tsv.read_text().splitlines()[1:])
    )
    src = root / "source"
    src.mkdir(exist_ok=True)
    source_hashes = {}
    for name in files:
        key = f"{D3_KEY}/{name}"
        size, expected = pinned[key]
        p = src / name
        if not p.exists():
            base = f"https://media.githubusercontent.com/media/introlab/d3set/{D3_COMMIT}/"
            with urlopen(base + quote(key), timeout=90) as response:
                p.write_bytes(response.read(size + 1))
        if p.stat().st_size != size or digest(p) != expected:
            raise ValueError(f"pinned D3SET file bytes do not match {key}")
        source_hashes[name] = expected
    audio, sr = sf.read(src / "drone.wav", dtype="float32", always_2d=True)
    assert sr == 8000 and audio.shape == (1_096_000, 1)
    table = np.loadtxt(src / "actuator.csv", delimiter=";", skiprows=1)
    flying = np.loadtxt(src / "isflying.csv", delimiter=";", skiprows=1)
    t0 = int((src / "StartTimestamp.csv").read_text().splitlines()[1])
    flying_t = (flying[:, 1] - t0) / 1000
    t = table[:, -1] / 1000
    assert np.all(np.diff(t) > 0) and np.all(np.diff(flying_t) > 0)
    dump(
        root / "source.json",
        dict(
            source="https://github.com/introlab/d3set",
            licence="GPL-3.0",
            commit=D3_COMMIT,
            capture=D3_KEY,
            native_sr=sr,
            hashes=source_hashes,
            label_basis=D3_RATE,
            fit_starts_s=D3_FIT,
            test_starts_s=D3_TEST,
        ),
    )
    return audio.T, sr, t, table[:, :4].T / 2, flying_t, flying[:, 0]


def stage_d3(root):
    from scipy.signal import resample_poly

    audio, sr, t, tracks, flying_t, flying = d3_data(root)
    entries = []
    for split, starts, length in [("fit", D3_FIT, 4), ("test", D3_TEST, 8)]:
        for i, start in enumerate(starts, 1):
            a, b = start * sr, (start + length) * sr
            # Preserve real samples on both sides for the polyphase filter.
            pad = 64
            pcm = resample_poly(audio[:, a - pad : b + pad], 2, 1, axis=1)[:, 2 * pad : -2 * pad]
            grid = start + np.arange(length * SR) / SR
            if flying[np.searchsorted(flying_t, grid, side="right") - 1].min() != 1:
                raise ValueError(f"D3SET interval is not entirely airborne: {start}+{length}s")
            lo, hi = np.searchsorted(t, [start, start + length])
            if not (0 < lo < hi < len(t)) or np.diff(t[lo - 1 : hi + 1]).max() > 0.05:
                raise ValueError(
                    f"D3SET interval lacks a continuous label clock: {start}+{length}s"
                )
            rates = np.stack([np.interp(grid, t, track) for track in tracks])
            entries.append(
                support(
                    root,
                    rig=D3_RIG,
                    dataset="D3SET-frames",
                    pin=D3_PIN,
                    key=D3_KEY,
                    role="audio",
                    native_sr=sr,
                    split=split,
                    i=i,
                    start=start,
                    audio=pcm,
                    rps=rates,
                    rate_source=D3_RATE,
                )
            )
    return entries


def stage(args):
    """Stage exact disjoint flight fit/test supports on GPFS under WORK/data/RIG.

    D3SET: pinned LFS bytes of Flights/Training/25 oct, 4 s fit windows at D3_FIT and 8 s test
    windows at D3_TEST, all airborne. November M100: the november_cruise_inputs fit/holdout
    archives under --november.
    """
    root = args.work / "data" / args.rig
    root.mkdir(parents=True, exist_ok=True)
    rows = stage_d3(root) if args.rig == D3_RIG else stage_november(root, args.rig, args.november)
    for a in rows:
        for b in rows:
            if a["split"] == "fit" and b["split"] == "test":
                assert a["end_s"] + 1 <= b["start_s"] or b["end_s"] + 1 <= a["start_s"]
    dump(root / "manifest.json", rows)
    print(args.rig, "staged", len(rows), "verified supports", flush=True)


def proposed_d3(args):
    """Fit D3SET's proposed generator on GPFS from the staged fit windows only, then render.

    The prior calibration campaign is mono (no channel or rotor geometry); the electromagnetic
    line family is left out because the motor pole count is unverified.
    """
    import november_cruise_fit as nov_fit
    import torch
    from stcmp_classic import read_support

    from experiments.noise_model import flight_v4 as fv
    from experiments.noise_model import model as md

    torch.set_num_threads(args.threads)
    out = args.work / "fits" / "ours_matched" / D3_RIG
    out.mkdir(parents=True, exist_ok=True)
    manifest = args.work / "data" / D3_RIG / "manifest.json"
    rows = json.loads(manifest.read_text())
    train = [read_support(manifest, r, D3_RIG).clip for r in rows if r["split"] == "fit"]
    win = dict(
        audio=np.stack([c.audio for c in train]),
        rps=np.stack([c.rps for c in train]),
        start_s=np.array([c.start_s for c in train]),
        duration_s=np.array([c.duration_s for c in train]),
    )
    sups = nov_fit.supports(win, D3_RIG, "fit")
    # Prior calibration campaign is mono; no relative channel or rotor geometry.
    # Leave the separate electromagnetic family out: motor pole count unverified.
    nov_fit.RIGS[D3_RIG] = dict(blades=2, motor_orders=())
    # Restrict empirical wander estimates as well as the likelihood to the native band.
    low_sups = [
        replace(s, power=s.power[..., s.freqs_hz <= 3600], freqs_hz=s.freqs_hz[s.freqs_hz <= 3600])
        for s in sups
    ]
    wander = nov_fit.measure_wander(low_sups)
    data = nov_fit.build(
        Namespace(k_cap=130, device=args.device, chunk_frames=16), D3_RIG, sups, None, wander
    )
    batch = data.batch
    batch.band, batch.band_lo, batch.band_hi = md._band_masks(
        batch.grid.freqs_hz, batch.grid.band & (batch.grid.freqs_hz <= 3600), args.device
    )
    data = replace(data, pole_pairs=0, wander_path="measured on D3SET fit windows only")
    measured = fv.measure(data)
    model, record = fv.fit_flight(
        data,
        measured,
        kappa=0,
        optim=fv.OptimV4(seed=nov_fit.SEED),
        progress=100,
        deadline_s=args.deadline * 60,
        max_restart_passes=20,
        free_phase_pedestal=True,
    )
    payload = fv.payload(model, record, channel_gains=None)
    payload.update(
        rig=D3_RIG,
        rotor_order=["MOTOR_1", "MOTOR_2", "MOTOR_3", "MOTOR_4"],
        motor_poles="unknown; no separate electromagnetic line family",
        source=json.loads((manifest.parent / "source.json").read_text()),
        train_supports=[
            {k: v for k, v in r.items() if k != "file"} for r in rows if r["split"] == "fit"
        ],
    )
    out.joinpath("fit.json").write_text(
        json.dumps(nov_fit._finite_json(payload), indent=2, allow_nan=False) + "\n"
    )
    render_d3(args)


def render_d3(args):
    """Render the D3SET proposed fit on the staged held-out controls; reads no test audio."""
    from data_processing.noise_model.render import render_noise

    manifest = args.work / "data" / D3_RIG / "manifest.json"
    rows = json.loads(manifest.read_text())
    fit = args.work / "fits" / "ours_matched" / D3_RIG / "fit.json"
    payload = json.loads(fit.read_text())
    if payload["pole_pairs"] is None:
        # Older export used null for the disabled branch; the renderer expects an integer.
        assert not payload["params"]["motor_orders"]
        payload["pole_pairs"] = 0
        payload["motor_poles"] = "unknown; no separate electromagnetic line family"
        payload["source_fit_sha256"] = digest(fit)
        dump(fit, payload)
    expected = [r["pcm_sha256"] for r in rows if r["split"] == "fit"]
    assert expected == [r["pcm_sha256"] for r in payload["train_supports"]]
    # Fits read no test audio: only export test controls here; score/playback loads references later.
    pred = args.work / "pred" / "ours_matched" / D3_RIG
    pred.mkdir(parents=True, exist_ok=True)
    receipts = args.work / "pred_receipts" / "ours_matched" / D3_RIG
    receipts.mkdir(parents=True, exist_ok=True)
    manifest_sha, fit_sha = digest(manifest), digest(fit)
    for r in rows:
        if r["split"] != "test":
            continue
        with np.load(manifest.parent / r["file"], allow_pickle=False) as z:
            rates = z["rates"]
        gen = render_noise(payload, rates, sr=SR, n_mics=1, seed=0)
        assert gen.shape == (1, r["n_samples"]) and np.isfinite(gen).all()
        waveform = np.ascontiguousarray(gen, dtype=np.float32)
        path = pred / f"{r['id']}.npy"
        np.save(path, waveform, allow_pickle=False)
        dump(
            receipts / f"{r['id']}.json",
            dict(
                method="ours_matched",
                rig=D3_RIG,
                manifest_sha256=manifest_sha,
                fit_sha256=fit_sha,
                status="rendered",
                target=r,
                prediction_sha256=digest(path),
                prediction_pcm_sha256=sha_array(waveform),
            ),
        )


def spec(x):
    from scipy import signal

    f, t, p = signal.spectrogram(
        x,
        fs=SR,
        nperseg=2048,
        noverlap=1920,
        window="hann",
        detrend=cast(Any, False),  # stubs type detrend as str; False disables detrending
        scaling="density",
    )
    keep = (f >= 50) & (f <= 3600)
    return f[keep], t, 10 * np.log10(np.maximum(p[keep], 1e-30))


def plate(path, s, top, duration):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    f, t, db = s
    fig, ax = plt.subplots(figsize=(5.4, 2.8), dpi=160)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.23, top=0.97)
    ax.pcolormesh(
        t,
        f,
        db,
        cmap="inferno",
        vmin=top - DISPLAY_RANGE_DB,
        vmax=top,
        shading="nearest",
        rasterized=True,
    )
    ax.set(
        xlim=(0, duration),
        ylim=(f[0], f[-1]),
        xlabel="Time (s)",
        ylabel="Frequency (Hz)",
        yscale="log",
    )
    ticks = [60, 120, 250, 500, 1000, 2000, 3500]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(["60", "120", "250", "500", "1k", "2k", "3.5k"]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", labelsize=8)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def reference_style(reference):
    return float(np.percentile(spec(reference[0])[2], 99) + 6)


def write_ref(out, ident, reference):
    import matplotlib
    import matplotlib.colors

    base = out / f"{ident}__reference"
    data = spec(reference[0])
    top = float(np.percentile(data[2], 99) + 6)
    plate(base.with_suffix(".png"), data, top, reference.shape[1] / SR)
    # Write playback only after all methods' levels are known.
    colors = matplotlib.colormaps["inferno"](np.linspace(0, 1, 12))
    return dict(
        min=top - DISPLAY_RANGE_DB, max=top, colors=[matplotlib.colors.to_hex(c) for c in colors]
    )


def scores(row, method, ref, gen, state_sha):
    from stcmp_score import measure, spectrum

    f, pr = spectrum(ref)
    _, pg = spectrum(gen)
    return dict(
        rig=row["rig"],
        id=row["id"],
        key=row["key"],
        start_s=row["start_s"],
        end_s=row["end_s"],
        n_channels=row["n_channels"],
        n_samples=row["n_samples"],
        method=method,
        source_pcm_sha256=row["pcm_sha256"],
        rates_sha256=row["rates_sha256"],
        generated_pcm_sha256=sha_array(gen),
        fit_sha256=state_sha,
        **measure(f, pr, pg, 3600.0),
    )


def limited_preview(x, native_sr, *, already_filtered=False):
    """Apply the common D3SET playback band once (classical renders did so upstream)."""
    if native_sr != 8000 or already_filtered:
        return x
    from data_processing.noise_model.resample import antialias

    return antialias(x, SR, pass_hz=3600, stop_hz=4000).astype(np.float32)


def native_evidence(work, manifest_sha, fitdir, fit_file, fit, rig, method, digest):
    if (fit["rig"], fit["method"]) != (rig, method):
        raise ValueError(f"Wrong rig/method in {fit_file}")
    recorded_manifest = fit.get("manifest_sha256") or fit.get("staged_manifest_sha256")
    if recorded_manifest != manifest_sha:
        raise ValueError(f"Wrong staged manifest in {fit_file}")
    if fit["status"] == "inapplicable":
        if not fit.get("reason"):
            raise ValueError(f"Missing inapplicability reason in {fit_file}")
        return None
    if fit["status"] not in ("trained", "completed"):
        raise ValueError(f"Unexpected fit state in {fit_file}")
    if "fit_state_sha256" in fit:
        state_path = Path(fit["fit_state_gpfs"])
        if not state_path.is_relative_to(work / "fits"):
            raise ValueError(f"Classical state lies outside fit root: {state_path}")
        state_sha = fit["fit_state_sha256"]
    elif "state_sha256" in fit:
        state_path = fitdir / "state.tgz"
        state_sha = fit["state_sha256"]
    else:
        state_path = fitdir / Path(fit["state"]).name
        state_sha = fit["fit_sha256"]
    if digest(state_path) != state_sha:
        raise ValueError(f"Fitted state hash mismatch: {state_path}")
    for filename, expected in fit.get("native_artifacts", {}).items():
        if digest(fitdir / Path(filename).name) != expected:
            raise ValueError(f"Native fit component hash mismatch: {filename}")
    return state_sha


def d3_legacy_proof(path, fit_file, manifest_rows, digest):
    """The completed v4 export predates native receipts; verify its immutable published rows."""
    if path is None:
        raise FileNotFoundError("D3SET v4 requires its archived original metric rows")
    rows = load(path)
    if {r["id"] for r in rows} != set(manifest_rows["test"]) or len(rows) != len(
        manifest_rows["test"]
    ):
        raise ValueError("Original D3SET v4 rows do not cover every staged holdout exactly once")
    fitted = load(fit_file)

    def identity(row):
        return tuple(row[k] for k in ("id", "pcm_sha256", "rates_sha256", "start_s", "end_s"))

    if fitted["rig"] != D3_RIG or list(map(identity, fitted["train_supports"])) != list(
        map(identity, manifest_rows["fit"])
    ):
        raise ValueError("Original D3SET v4 fit has a different train support")
    fit_sha = digest(fit_file)
    for r in rows:
        target = manifest_rows["test"][r["id"]]
        if (r["method"], r["rig"], r["fit_sha256"]) != ("ours_matched", D3_RIG, fit_sha) or (
            r["source_pcm_sha256"],
            r["rates_sha256"],
            r["start_s"],
            r["end_s"],
        ) != (target["pcm_sha256"], target["rates_sha256"], target["start_s"], target["end_s"]):
            raise ValueError(
                "Original D3SET v4 metric row did not bind to the frozen fit and target"
            )
    return {r["id"]: r for r in rows}


def remote(args):
    """Verify one family's fit and prediction receipts; export previews and common-band metrics.

    Runs on GPFS. Uses the exact staged target and recorded prediction receipt, never real PCM
    in the result bundle (OUT gets fit/geometry copies, spectrogram PNGs, float32 previews,
    metrics.json and validation.json).
    """
    import soundfile as sf

    work, rig, out = args.work, args.rig, args.out
    manifest = work / "data" / rig / "manifest.json"
    manifest_sha = digest(manifest)
    supports = load(manifest)
    rows = [r for r in supports if r["split"] == "test"]
    if len(rows) != 2 or len({r["id"] for r in rows}) != 2:
        raise ValueError(f"Expected two unique test targets in {manifest}")
    all_rows, proofs = [], []
    for method in args.methods:
        port = work / "portable" / "fits" / method / rig
        fitdir = port if port.is_dir() else work / "fits" / method / rig
        dest = out / method
        dest.mkdir(exist_ok=True)
        fit_file = fitdir / "fit.json"
        if not fit_file.exists():
            fit_file = fitdir / "fit_receipt.json"
        fit = load(fit_file)
        fit_sha = digest(fit_file)
        v4_prior = None
        if method == "ours_matched":
            if rig != D3_RIG:
                raise ValueError(
                    "November proposed renders are verified from saved stereo WAVs locally"
                )
            state_sha = fit_sha
            if getattr(args, "prior_v4", None) is not None:
                v4_prior = d3_legacy_proof(
                    args.prior_v4,
                    fit_file,
                    dict(
                        fit=[r for r in supports if r["split"] == "fit"],
                        test={r["id"]: r for r in rows},
                    ),
                    digest,
                )
        else:
            state_sha = native_evidence(
                work, manifest_sha, fitdir, fit_file, fit, rig, method, digest
            )
        copyfile(fit_file, dest / "fit.json")
        for filename in ("geometry.json", "geometry.npz"):
            if (p := fitdir / filename).exists():
                expected = fit.get("geometry_sha256", {}).get(filename)
                if expected is not None and digest(p) != expected:
                    raise ValueError(f"Geometry file differs from fit receipt: {p}")
                copyfile(p, dest / filename)
        for row in rows:
            ident = row["id"]
            input_file = manifest.parent / row["file"]
            if digest(input_file) != row["npz_sha256"]:
                raise ValueError(f"Staged target archive changed: {input_file}")
            with np.load(input_file, allow_pickle=False) as z:
                ref = z["audio"]
                if (sha_array(ref), sha_array(z["rates"]), int(z["sr"])) != (
                    row["pcm_sha256"],
                    row["rates_sha256"],
                    row["sr"],
                ):
                    raise ValueError(f"Staged target arrays do not match: {input_file}")
            receipt = work / "pred_receipts" / method / rig / f"{ident}.json"
            pred_file = work / "pred" / method / rig / f"{ident}.npy"
            proof = dict(
                rig=rig,
                method=method,
                id=ident,
                fit_receipt_sha256=fit_sha,
                state_sha256=state_sha,
                manifest_sha256=manifest_sha,
                target_archive_sha256=row["npz_sha256"],
                target_pcm_sha256=row["pcm_sha256"],
                target_rates_sha256=row["rates_sha256"],
            )
            if v4_prior is not None:
                original = v4_prior[ident]
                proof["previous_published_scores_sha256"] = digest(args.prior_v4)
                expected_pcm_sha = original["generated_pcm_sha256"]
                expected_file_sha = None
            else:
                saved = load(receipt)
                target = saved.get("target", saved)
                for field in (
                    "pcm_sha256",
                    "rates_sha256",
                    "start_s",
                    "end_s",
                    "id",
                    "key",
                    "role",
                    "dataset",
                    "sr",
                ):
                    if target[field] != row[field]:
                        raise ValueError(f"Target {field} differs from manifest: {receipt}")
                if (target.get("parent_version") or target.get("source_version")) != row[
                    "parent_version"
                ]:
                    raise ValueError(f"Target source release differs from manifest: {receipt}")
                bind = saved.get("manifest_sha256") or saved.get("staged_manifest_sha256")
                saved_state = saved.get("fit_sha256") or saved.get("state_sha256")
                if (saved["method"], saved["rig"], bind, saved_state) != (
                    method,
                    rig,
                    manifest_sha,
                    state_sha,
                ):
                    raise ValueError(f"Receipt method/rig/manifest/fit does not match: {receipt}")
                if saved.get("fit_receipt_sha256", fit_sha) != fit_sha:
                    raise ValueError(f"Receipt does not reference the exported fit: {receipt}")
                proof["prediction_receipt_sha256"] = digest(receipt)
                if saved["status"] == "inapplicable":
                    reason = saved["reason"]
                    if not reason or (state_sha is None and reason != fit["reason"]):
                        raise ValueError(f"Invalid inapplicability receipt: {receipt}")
                    all_rows.append(dict(rig=rig, id=ident, method=method, reason=reason))
                    proofs.append(dict(proof, status="inapplicable", reason=reason))
                    continue
                if state_sha is None or saved["status"] not in ("rendered", "trained", "completed"):
                    raise ValueError(f"Receipt does not describe a valid prediction: {receipt}")
                expected_file_sha = (
                    saved.get("npy_sha256")
                    or saved.get("prediction_sha256")
                    or saved.get("pred_file_sha256")
                )
                # Piano's flat receipt has *both* the target pcm_sha256 and
                # the distinct prediction_pcm_sha256: do not bind to the target.
                expected_pcm_sha = (
                    saved.get("prediction_pcm_sha256")
                    or saved.get("pred_pcm_sha256")
                    or (saved.get("pcm_sha256") if "target" in saved else None)
                )
                if not expected_file_sha or not expected_pcm_sha:
                    raise ValueError(f"Incomplete prediction digests: {receipt}")
            file_sha = digest(pred_file)
            gen = np.load(pred_file, allow_pickle=False)
            if (
                gen.shape != ref.shape
                or not np.isfinite(gen).all()
                or sha_array(gen) != expected_pcm_sha
                or (expected_file_sha is not None and expected_file_sha != file_sha)
            ):
                raise ValueError(f"Prediction differs from the frozen receipt: {pred_file}")
            row_score = scores(row, method, ref, gen, state_sha)
            all_rows.append(row_score)
            image = dest / f"{ident}.png"
            plate(image, spec(gen[0]), reference_style(ref), gen.shape[1] / SR)
            proof.update(
                status="rendered",
                prediction_file_sha256=file_sha,
                prediction_pcm_sha256=expected_pcm_sha,
                spectrogram_sha256=digest(image),
            )
            classical_filtered = row["native_sr"] == 8000 and "fit_state_sha256" in fit
            audio = dest / f"{ident}.wav"
            preview = limited_preview(gen[0], row["native_sr"], already_filtered=classical_filtered)
            sf.write(audio, preview[: PREVIEW_S * SR], SR, subtype="FLOAT")
            row_score["preview_encoding"] = "float32-original-level"
            proof.update(
                playback_sha256=digest(audio),
                preview_encoding=row_score["preview_encoding"],
                playback_band_hz=[3600, 4000] if row["native_sr"] == 8000 else None,
                playback_filter_location="native renderer"
                if classical_filtered
                else ("preview export" if row["native_sr"] == 8000 else None),
            )
            proofs.append(proof)
    result_path = out / "metrics.json"
    dump(result_path, all_rows)
    dump(
        out / "validation.json",
        dict(
            schema="flight-preview-proof/1",
            manifest_sha256=manifest_sha,
            metrics_sha256=digest(result_path),
            evidence=proofs,
        ),
    )


def src_path(path):
    return path.relative_to(DECK).as_posix()


def compact_plate(img, out):
    from PIL import Image

    pic = out / (img.stem + ".webp")
    with Image.open(img) as source:
        image = source.convert("RGB")
        image.thumbnail((820, 400), Image.Resampling.LANCZOS)
        image.save(pic, quality=86, method=4)
    return src_path(pic)


def export_audio(previews):
    """One playback gain per excerpt. Do not let a single loud draw mute the recording."""
    import soundfile as sf

    ref_peak = float(np.max(np.abs(previews[0][1])))
    if ref_peak <= 0 or not np.isfinite(ref_peak):
        raise ValueError("Invalid recording peak")
    peaks = np.array([np.max(np.abs(samples)) for _, samples in previews], dtype=float)
    if not np.isfinite(peaks).all():
        raise ValueError("Invalid generated preview peak")
    # Limit the loss of reference level to 18 dB relative to playing it alone.
    # Louder outliers keep their own safe playback level and get an explicit warning.
    ceiling = ref_peak * 10 ** (18 / 20)
    common_gain = 0.8 / peaks[peaks <= ceiling].max()
    for (card, samples), peak in zip(previews, peaks, strict=True):
        gain = common_gain if peak <= ceiling else 0.8 / peak
        path = DECK / card["audio"]
        sf.write(path, samples * gain, SR, subtype="PCM_16")
        extra = 20 * np.log10(common_gain / gain)
        card.update(
            playbackGainDb=float(20 * np.log10(gain)),
            extraAttenuationDb=float(extra),
            playbackNote=f"Not level-comparable: playback reduced by {extra:.1f} dB."
            if extra > 1e-6
            else "",
        )


def checked_november_examples(rig_dir, rows):
    """The separate November report pins the original files; its timeline binds them to the score rows."""
    media = ROOT / "writing/reports/2026-11-25_november-cruise-generator/assets/media.json"
    hashes = load(media)[rig_dir.name]["source_sha256"]

    def checked(name):
        path = rig_dir / name
        if digest(path) != hashes[name]:
            raise ValueError(f"November report hash mismatch: {path}")
        return path

    report = load(checked("report.json"))
    checked("fit.json")
    files = []
    for row, example in zip(rows, report["examples"], strict=True):
        if (
            row["key"] != report["recording"]
            or row["sr"] != report["sr"]
            or row["start_s"] != example["start_s"]
            or row["end_s"] != example["start_s"] + example["duration_s"]
            or row["id"] != "test_{index:02d}".format_map(example)
        ):
            raise ValueError("November excerpt mismatch: {} / {}".format(rig_dir.name, row["id"]))
        files.append((checked(example["reference"]), checked(example["generated"])))
    return files


def stage_md2():
    out = ASSET / "md2"
    out.mkdir(parents=True, exist_ok=True)
    base = MD2 / "assets" / "listening"
    cases = load(base / "media.json")
    clips = []
    for key in ("cruise", "standby", "transition"):
        case = cases[key]
        selected = [m for m in case["methods"] if m.removesuffix("_regimes") in MD2_METHODS]
        order = [
            "reference",
            "stochastic",
            *[m for m in selected if m.endswith("_regimes")],
            *[m for m in selected if m != "stochastic" and not m.endswith("_regimes")],
        ]
        cards = []
        for m in order:
            details = case["methods"][m]
            title = "Recorded" if m == "reference" else METHODS[m.removesuffix("_regimes")]
            if m.endswith("_regimes"):
                title += " · two fits"
            elif m not in ("reference", "stochastic", "stochastic_coherent"):
                title += " · pooled fit"
            a = MD2 / details["audio"]
            assert digest(a) == details["audio_sha256"]
            image = compact_plate(MD2 / details["spectrogram_image"], out)
            audio = out / a.name
            copyfile(a, audio)
            extra = details["additional_attenuation_db"]
            note = (
                ""
                if details["level_comparable"]
                else f"Not level-comparable: playback reduced by {extra:.1f} dB."
            )
            cards.append(dict(label=title, image=image, audio=src_path(audio), playbackNote=note))
        start = case["start_s"]
        clips.append(
            dict(
                label=key.capitalize(),
                detail=f"FLY124 · {start:.2f}–{start + case['duration_s']:.2f} s · microphone 1",
                methods=cards,
            )
        )
    dump(out / "gallery.json", dict(clips=clips))


def checked_family(path, rig, manifest_sha, targets):
    """Verify the same worker export that supplies the scores, plots and audio."""
    metrics = [row for row in load(path) if row["method"] in FLIGHT_METHODS]
    if not metrics:
        return []
    certificate = load(path.parent / "validation.json")

    def require(ok, what):
        if not ok:
            raise ValueError(f"{path}: {what}")

    require(
        certificate["schema"] == "flight-preview-proof/1"
        and certificate["manifest_sha256"] == manifest_sha
        and certificate["metrics_sha256"] == digest(path),
        "export does not match manifest or scores",
    )
    proofs = [p for p in certificate["evidence"] if p["method"] in FLIGHT_METHODS]
    evidence = {(p["id"], p["method"]): p for p in proofs}
    require(len(evidence) == len(proofs), "duplicate proof")
    for score in metrics:
        ident, method = score["id"], score["method"]
        require(ident in targets, "unknown target")
        proof = evidence.pop((ident, method))
        target = targets[ident]
        folder = path.parent / method
        require(
            proof["rig"] == score["rig"] == rig
            and proof["manifest_sha256"] == manifest_sha
            and proof["target_archive_sha256"] == target["npz_sha256"]
            and proof["target_pcm_sha256"] == target["pcm_sha256"]
            and proof["target_rates_sha256"] == target["rates_sha256"]
            and proof["fit_receipt_sha256"] == digest(folder / "fit.json"),
            "fit or target mismatch",
        )
        if "reason" in score:
            require(
                proof["status"] == "inapplicable" and proof["reason"] == score["reason"],
                "outcome mismatch",
            )
            continue
        require(
            proof["status"] == "rendered"
            and proof["state_sha256"] == score["fit_sha256"]
            and proof["prediction_pcm_sha256"] == score["generated_pcm_sha256"]
            and proof["spectrogram_sha256"] == digest(folder / f"{ident}.png"),
            "draw or spectrogram mismatch",
        )
        require(
            proof["playback_sha256"] == digest(folder / f"{ident}.wav")
            and score["preview_encoding"] == proof["preview_encoding"] == "float32-original-level",
            "playback mismatch",
        )
    require(not evidence, "unmatched export proof")
    return metrics


def stage_current(result_root, d3_source=None, require_full=False):
    import soundfile as sf

    for rig in (*NOV_RIGS, D3_RIG):
        folder = result_root / rig
        manifest = folder / "stage" / "manifest.json"
        entries = load(manifest) if manifest.exists() else None
        rig_dir = NOVEMBER / rig.removeprefix("november_m100_").upper()
        out = ASSET / rig
        out.mkdir(parents=True, exist_ok=True)
        if rig == D3_RIG:
            if d3_source is None and entries is None:
                if require_full:
                    raise FileNotFoundError(manifest)
                continue
            stage_root = result_root / "local-reference" / rig
            (stage_root / "source").mkdir(parents=True, exist_ok=True)
            if d3_source is not None:
                for name in ("drone.wav", "actuator.csv", "isflying.csv", "StartTimestamp.csv"):
                    p = stage_root / "source" / name
                    if not p.exists():
                        p.symlink_to((d3_source / name).resolve())
            # Use the same pinned decoder and support builder, not a guessed clip clock.
            local_entries = stage_d3(stage_root)
            if entries:
                for local, remote in zip(local_entries, entries, strict=True):
                    assert (local["id"], local["pcm_sha256"], local["rates_sha256"]) == (
                        remote["id"],
                        remote["pcm_sha256"],
                        remote["rates_sha256"],
                    )
            else:
                entries = local_entries
        elif not entries:
            local = result_root / "local-reference" / rig
            local.mkdir(parents=True, exist_ok=True)
            entries = stage_november(local, rig, NOVEMBER)
        rows = [row for row in entries if row["split"] == "test"]
        november = checked_november_examples(rig_dir, rows) if rig != D3_RIG else None
        targets = {r["id"]: r for r in rows}
        manifest_sha = digest(manifest) if manifest.is_file() else None
        metric_rows = [
            r
            for p in folder.glob("*/metrics.json")
            for r in checked_family(p, rig, manifest_sha, targets)
        ]
        methods = {(r["id"], r["method"]): r for r in metric_rows}
        if len(methods) != len(metric_rows):
            raise ValueError(f"{rig}: duplicate exported outcome")
        clips = []
        for i, row in enumerate(rows, 1):
            ident = row["id"]
            if rig == D3_RIG:
                with np.load(stage_root / row["file"], allow_pickle=False) as z:
                    ref = z["audio"]
            else:
                assert november is not None
                x, rate = sf.read(november[i - 1][0], dtype="float32", always_2d=True)
                assert rate == SR
                ref = x.T
            assert sha_array(ref) == row["pcm_sha256"], (rig, ident)
            scale = write_ref(out, ident, ref)
            cards = [
                dict(
                    label="Recorded",
                    image=src_path(out / f"{ident}__reference.png"),
                    audio=src_path(out / f"{ident}__reference.wav"),
                )
            ]
            previews = [(cards[0], limited_preview(ref[0], row["native_sr"])[: PREVIEW_S * SR])]
            if rig != D3_RIG:
                assert november is not None
                x, rate = sf.read(november[i - 1][1], dtype="float32", always_2d=True)
                gen = x.T
                assert rate == SR and gen.shape == ref.shape
                proposed = scores(row, "ours_matched", ref, gen, digest(rig_dir / "fit.json"))
                methods[ident, "ours_matched"] = proposed
                metric_rows.append(proposed)
                im, aud = out / f"{ident}__ours_matched.png", out / f"{ident}__ours_matched.wav"
                plate(im, spec(gen[0]), scale["max"], gen.shape[1] / SR)
                cards.append(
                    dict(label=METHODS["ours_matched"], image=src_path(im), audio=src_path(aud))
                )
                previews.append((cards[-1], gen[0, : PREVIEW_S * SR]))
            if require_full:
                missing = sorted(
                    m for m in FLIGHT_METHODS if "lsd_db" not in methods.get((ident, m), {})
                )
                if missing:
                    raise ValueError(
                        f"{rig}/{ident} has no applicable output for {', '.join(missing)}"
                    )
            for method, title in METHODS.items():
                match = methods.get((ident, method))
                if not match or "reason" in match or (method == "ours_matched" and rig != D3_RIG):
                    continue
                assert match["source_pcm_sha256"] == row["pcm_sha256"]
                assert match["rates_sha256"] == row["rates_sha256"]
                (source,) = folder.glob(f"*/{method}/{ident}.png")
                im, aud = out / f"{ident}__{method}.png", out / f"{ident}__{method}.wav"
                copyfile(source, im)
                raw_preview = source.with_suffix(".wav")
                if (
                    match.get("preview_encoding") != "float32-original-level"
                    or sf.info(raw_preview).subtype != "FLOAT"
                ):
                    raise ValueError(f"Expected original-level preview: {raw_preview}")
                snippet, rate = sf.read(raw_preview, dtype="float32")
                if rate != SR or snippet.shape != (PREVIEW_S * SR,):
                    raise ValueError(f"Invalid preview clock: {raw_preview}")
                cards.append(dict(label=title, image=src_path(im), audio=src_path(aud)))
                previews.append((cards[-1], snippet))
            if len(cards) > 1:
                rec = "Onboard microphone" if rig == D3_RIG else f"{row['key']} · microphone 1"
                label = f"{row['start_s']:g}–{row['end_s']:g} s"
                export_audio(previews)
                reasons = []
                for (clip, method), outcome in methods.items():
                    if clip == ident and "reason" in outcome:
                        reasons.append(f"{METHODS[method]}: {outcome['reason']}.")
                note = " ".join(reasons)
                clips.append(
                    dict(
                        label=label if rig == D3_RIG else f"{row['key']} · {label}",
                        detail=f"{rec} · listen to the first {PREVIEW_S} seconds",
                        scale=scale,
                        note=note,
                        methods=cards,
                    )
                )
        if clips:
            dump(out / "gallery.json", dict(clips=clips))
        metrics = [r for r in metric_rows if "lsd_db" in r]
        if metrics:
            metric_dir = result_root / "analysis"
            metric_dir.mkdir(exist_ok=True)
            dump(metric_dir / f"{rig}.json", metric_rows)
            keys = list(
                dict.fromkeys(
                    k for row in metrics for k, v in row.items() if not isinstance(v, list)
                )
            )
            with (metric_dir / f"{rig}.tsv").open("w", newline="") as stream:
                w = csv.DictWriter(stream, keys, delimiter="\t", extrasaction="ignore")
                w.writeheader()
                w.writerows(metrics)
    clips = [c for rig in NOV_RIGS for c in load(ASSET / rig / "gallery.json")["clips"]]
    dump(ASSET / "november.json", dict(clips=clips))


def export_local(args):
    """Rebuild references from frozen inputs locally and package the deck's flight galleries.

    Writes the deck's assets/.cache/flights/ galleries and previews (MD2 from the 2026-11-15
    explainer unless --skip-md2) and RESULTS_ROOT/analysis/RIG.{json,tsv} metric tables.
    """
    if not args.skip_md2:
        stage_md2()
    stage_current(args.results_root, args.d3_source, args.require_full)


MD2_EVIDENCE = Path("results/noise_generator_paper/neural_extension_evidence.json")
MD2_MANIFESTS = Path("results/noise_generator_paper/regime_round7_analysis.json")
MD2_RUN = PurePosixPath("results/noise_generator_paper/neural_extension/runs")
MD2_OWNER = "genpaper-r8-ptr-b77374"
MD2_BUCKET = "omnirun-artifacts"
MD2_NEURAL = {"doerfler2026_ptr_regimes", "doerfler2026_hpn_regimes", "renault2023_piano_regimes"}
MD2_ARMS = MD2_NEURAL | {
    "stochastic",
    "stochastic_coherent",
    "yang2025_regimes",
    "yang2025_phase_regimes",
    "lee2026_gp_regimes",
    "lee2026_gp_colored_regimes",
    "doerfler2026_eone_regimes",
}


def md2_blob(s3, key, digest=None):
    # The old object-store export kept manifests but not every neural render.
    # On the original worker, use the retained run tree; check the same hashes.
    tree = os.environ.get("MD2_ARCHIVED_TREE")
    rel = PurePosixPath(key).parts
    local = Path(tree).joinpath(*rel[2:]) if tree and rel[1] == "outputs" else None
    raw = (
        local.read_bytes()
        if local and local.is_file()
        else s3.get_object(Bucket=MD2_BUCKET, Key=str(key))["Body"].read()
    )
    if digest and sha256(raw).hexdigest() != digest:
        raise ValueError(f"Changed archive object: {key}")
    return raw


def md2_key(p):
    _, job, rel = p.split("/", 2)
    return PurePosixPath(job, "outputs", rel)


def md2_common(args):
    """Worker: score FLY124 on the same frequency band as the stationary recordings.

    Replay the original seeds with frozen FLY125 fits, or read the original neural
    renders. Check the original wide-band score on every draw before reducing it.
    Run via `scripts/stcmp.sh md2-common`; only scalar scores leave university scratch.
    """
    import boto3
    from stcmp_score import measure, spectrum

    from experiments.generator_paper.run import _input_models, _render_stochastic, regime_render

    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        region_name="auto",
    )
    blob = partial(md2_blob, s3)
    method = args.arm
    if method not in MD2_ARMS:
        raise ValueError(f"Unknown MD2 replay arm: {method}")
    src = json.loads(MD2_EVIDENCE.read_text())["method_sources"][method]
    report = json.loads(blob(md2_key(src["raw_path"]), src["sha256"]))
    old = {(r["key"], r["draw"]): r["summary"]["lsd_db"] for r in report["pairs"]}
    neural = method in MD2_NEURAL
    job = src["job"]
    if neural:
        renders = PurePosixPath(job, "outputs", MD2_RUN, job, "rendered")
        records = {
            r["id"]: r for r in json.loads(blob(renders / "render_manifest.json"))["records"]
        }
    elif method.startswith("stochastic"):
        fits, _ = _input_models(
            Path("results/noise_generator_paper/inputs"), "md2", method.endswith("_coherent")
        )
        render = partial(_render_stochastic, fits, rig="md2", n_mics=8)
    else:
        cert = json.loads(MD2_MANIFESTS.read_text())["manifest_sources"][method]
        mankey = md2_key(cert["path"])
        raw = blob(mankey, cert["sha256"])
        folder = Path("scratch-fits") / method
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder / mankey.name
        manifest.write_bytes(raw)
        for family in json.loads(raw)["families"].values():
            if method not in family["methods"]:
                continue
            for expert in family["experts"].values():
                for record in expert.values():
                    name = record["path"]
                    target = folder / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(blob(mankey.parent / name, record["sha256"]))
        render, _ = regime_render(method, manifest)
    data = PurePosixPath(MD2_OWNER, "outputs", MD2_RUN, MD2_OWNER, "data")
    protocol = json.loads(blob(data / "evaluation.json"))
    assert len(protocol["cases"]) == 26 and protocol["draws"] == 4 and len(old) == 104
    rows = []
    for c in protocol["cases"]:
        i, key = c["index"], c["key"]
        with np.load(io.BytesIO(blob(data / c["file"], c["sha256"]))) as ref:
            assert str(ref["key"]) == key and int(ref["sr"]) == 16000
            real, rps = ref["real"], ref["rps"]
        f, pr = spectrum(real)
        ds, wide_errors = [], []
        for draw in range(4):
            if neural:
                rec = records[f"evaluation__{i:03d}__draw{draw}"]
                with np.load(io.BytesIO(blob(renders / rec["file"], rec["sha256"]))) as gen:
                    assert str(gen["request_id"]) == rec["id"] and int(gen["sr"]) == 16000
                    y = gen["generated"]
            else:
                y = render(
                    rps, sr=16000, rng=np.random.default_rng(np.random.SeedSequence([0, i, draw]))
                )
            assert y.shape == real.shape and np.isfinite(y).all()
            _, pg = spectrum(np.asarray(y, dtype=np.float32))
            wide = measure(f, pr, pg, 7200)["lsd_db"]
            err = abs(wide - old[(key, draw)])
            if err > 0.001:
                raise ValueError(
                    f"{method} {key} draw {draw}: wide-band result differs by {err:g} dB"
                )
            ds.append(measure(f, pr, pg, 3600)["lsd_db"])
            wide_errors.append(err)
        rows.append([method, key, np.mean(ds), 4, max(wide_errors)])
    out = Path("results/supervisor_md2_common")
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{method}.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["method", "id", "common3600_lsd_db", "draws", "max_wide_error_db"])
        w.writerows(rows)
    print(method, "26 windows, 104 archived full-band scores reproduced", flush=True)


DREGON_FIT = Path("results/noise_v4/flight/benchwind/dregon__c7__benchwind_gust.json")
DREGON_FIT_SHA256 = "cde71aeaf12e8e98a60ce470106f2a474ed53f6ad34a71bc1fea56f78b0e54e2"
DREGON_PIN = "261b09971c8ace16e3434f4a89406c6043403f8ac89a3f1202566cb8c712ba89"
DREGON_SEEDS = (2001, 2002, 2003, 2004)
DREGON_OUT = Path("results/generator_week_dregon_lsd")


def dregon_welch(audio):
    from scipy.signal import welch

    return welch(
        np.asarray(audio, dtype=np.float64),
        fs=16000,
        window="hann",
        nperseg=4096,
        noverlap=3072,
        nfft=4096,
        detrend=cast(Any, False),  # stubs type detrend as str; False disables detrending
        axis=-1,
        scaling="density",
    )


def replay_dregon(args):
    """Rescore the accepted DREGON flight fit on five frozen windows; no fitting.

    Run on uni-cpu from the pinned repository, not on the presentation host:
      PYTHONPATH=src python /path/to/stcmp_flight.py replay-dregon
      python scripts/r2sync.py push results/generator_week_dregon_lsd
    """
    from data_processing.noise_model.render import render_noise
    from experiments.noise_model import gates
    from experiments.stochastic_fit import revised_eval

    raw = DREGON_FIT.read_bytes()
    if sha256(raw).hexdigest() != DREGON_FIT_SHA256:
        raise ValueError("Accepted DREGON fit changed")
    fit = json.loads(raw)
    rows = []
    for s in gates.DREGON_CRUISE_SUPPORTS:
        clip = revised_eval.load_window(
            s.window,
            dataset="DREGON-frames",
            version=DREGON_PIN,
            channels=None,
            rps_key="motors_command",
            target_sr=16000,
        )
        x, rps = np.asarray(clip.audio, dtype=np.float64), np.asarray(clip.rps, dtype=np.float64)
        if x.shape != (8, 64000) or rps.ndim != 2 or rps.shape[0] != 4:
            raise ValueError(f"Unexpected DREGON audio or commands: {s.key}")
        f, px = dregon_welch(x)
        mask = (f >= 125) & (f <= 3600)
        ref = px[:, mask]
        eps = ref.mean() * 1e-10
        if not eps > 0:
            raise ValueError(f"No reference power: {s.key}")
        scores = []
        pcm = []
        for seed in DREGON_SEEDS:
            y = render_noise(fit, rps, n_mics=8, seed=seed)[:, : x.shape[-1]]
            if y.shape != x.shape:
                raise ValueError(f"Unexpected render length: {s.key}, {seed}")
            _, py = dregon_welch(y)
            delta = 10 * np.log10((py[:, mask] + eps) / (ref + eps))
            scores.append(float(np.sqrt(np.mean(delta**2, axis=1)).mean()))
            pcm.append(sha_array(y))
        rows.append(
            dict(
                method="ours_matched",
                id=s.key,
                common3600_lsd_db=mean(scores),
                start_s=s.start_s,
                end_s=s.start_s + s.duration_s,
                draws=len(DREGON_SEEDS),
                draw_lsd_db=json.dumps(scores),
                source_pcm_sha256=sha_array(x),
                rates_sha256=sha_array(rps),
                generated_pcm_sha256=json.dumps(pcm),
                fit_sha256=DREGON_FIT_SHA256,
                dataset_pin=DREGON_PIN,
            )
        )
    DREGON_OUT.mkdir(exist_ok=True, parents=True)
    with (DREGON_OUT / "dregon-common-lsd.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="cmd", required=True)

    def command(name, run):
        doc = inspect.getdoc(run)
        assert doc is not None
        sub = commands.add_parser(
            name,
            help=doc.splitlines()[0],
            description=doc,
            formatter_class=RawDescriptionHelpFormatter,
        )
        sub.set_defaults(run=run)
        return sub

    for name, run in (("stage", stage), ("proposed", proposed_d3), ("render", render_d3)):
        gpfs = command(name, run)
        gpfs.add_argument(
            "--rig", choices=(D3_RIG, "november_m100_fly018", "november_m100_fly022"), required=True
        )
        gpfs.add_argument("--work", type=Path, required=True)
        gpfs.add_argument("--november", type=Path)
        gpfs.add_argument("--device", default="cuda")
        gpfs.add_argument("--threads", default=4, type=int)
        gpfs.add_argument("--deadline", default=45, type=float)
    rem = command("export-remote", remote)
    rem.add_argument("--rig", required=True)
    rem.add_argument("--work", type=Path, required=True)
    rem.add_argument("--out", type=Path, required=True)
    rem.add_argument(
        "--prior-v4", type=Path, help="original published D3SET proposed score receipts"
    )
    rem.add_argument("methods", nargs="+", choices=sorted(FLIGHT_METHODS))
    loc = command("export-local", export_local)
    loc.add_argument("--skip-md2", action="store_true", help="keep the staged MD2 media unchanged")
    loc.add_argument(
        "--require-full", action="store_true", help="require an applicable output from every method"
    )
    loc.add_argument("--results-root", type=Path, default=RESULTS)
    loc.add_argument("--d3-source", type=Path)
    command("md2-common", md2_common).add_argument(
        "arm", metavar="ARM", help="MD2 replay arm: " + ", ".join(sorted(MD2_ARMS))
    )
    command("replay-dregon", replay_dregon)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
