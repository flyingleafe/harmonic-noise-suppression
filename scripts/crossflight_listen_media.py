#!/usr/bin/env python3
"""Replay the selected cross-flight generators, then build a private validation gallery.

The native render subcommand runs inside each training source archive/runtime and
publishes only generated audio and receipts. Run the gallery subcommand locally;
its output contains private reference PCM and must never be uploaded.
"""

from __future__ import annotations

import argparse
import importlib
import json
from functools import partial
from pathlib import Path

import numpy as np

RIGS = {"md2": ("MD2", 8), "november": ("MD3", 2), "d3set": ("D3SET", 1)}
METHODS = {
    "proposed": ("Proposed", "Unified 128-order stochastic generator with rotor–mic response."),
    "gp": ("Coloured GP", "Unified coloured coefficient GP with position and rotor-speed inputs."),
    "yang": (
        "Yang (integer period)",
        "Matched train-only integer-period pulse generator with channel EQ.",
    ),
    "eone_joint": (
        "EONE · joint code",
        "One learned lookup code per rig; one source for all mics.",
    ),
    "piano_joint": (
        "DDSP-Piano · joint code",
        "Native four-voice DDSP-Piano with a learned rig lookup and shared reverb.",
    ),
    "eone_encoder_response": (
        "EONE · encoder + response",
        "Train-audio encoder code, fixed distance gains and channel EQ; no code refinement.",
    ),
    "eone_encoder_no_response": (
        "EONE · encoder, no response",
        "Train-audio encoder code; no distance gains, channel EQ or code refinement.",
    ),
}
UNIFIED = "crossflight-unified-128"
JOINT = "crossflight-joint-code-no-response"
ENCODER = "crossflight-eone-shared-z32"
YANG = "crossflight-yang-64s"
SR, CLIPS, SAMPLES, SCORE_HI = 16_000, 4, 64_000, 3600
PSD_NFFT = 1024
REPLAY_TOL_DB = 0.01  # GPU FFT/reductions may differ from training; report the actual difference.


def read_json(path):
    return json.loads(path.read_text())


def seed_for(clip):
    return int(np.random.SeedSequence([1100, clip, 0]).generate_state(1)[0])


def digest(path):
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_data(data, splits):
    from crossflight_fit import load_split

    values, pins = {s: {} for s in splits}, {}
    for rig, (_, mics) in RIGS.items():
        root = data / rig
        meta = read_json(root / "arrays.json")
        manifest = digest(root / "manifest.json")
        if manifest != meta["manifest_sha256"]:
            raise ValueError(f"{rig}: manifest and arrays receipt disagree")
        pins[rig] = {"manifest_sha256": manifest}
        for split in splits:
            v = load_split(root, split)
            if v["audio"].shape[1] != mics:
                raise ValueError(f"{rig}/{split}: unexpected mic count")
            values[split][rig] = v
            pins[rig][f"{split}_sha256"] = meta["splits"][split]["sha256"]
        if "train" in splits:
            train, val = values["train"][rig], values["val"][rig]
            if (
                str(train["recording"]) != str(val["recording"])
                or np.abs(train["start_s"][:, None] - val["start_s"]).min() < 6 - 1e-7
            ):
                raise ValueError(f"{rig}: train/val recording or guard changed")
    return values, pins


def expect_equal(got, expected, what):
    if got != expected:
        raise ValueError(f"{what}: {got!r} != {expected!r}")


def expect_close(got, expected, what, atol=REPLAY_TOL_DB):
    if not np.isclose(got, expected, rtol=0, atol=atol):
        raise ValueError(f"{what}: {got:.8f} != {expected:.8f} (tolerance {atol} dB)")


def checkpoint(root, result):
    uri = result["checkpoint_uri"]
    prefix = "r2://ml-data/artifacts/"
    if not uri.startswith(prefix):
        raise ValueError(f"Unexpected checkpoint URI {uri!r}")
    path = root / uri.removeprefix(prefix)
    return path, {"uri": uri, "sha256": digest(path)}


def score_wave(raw, ref):
    from stcmp_score import measure, spectrum

    if raw.ndim != 2 or raw.shape[1] != SAMPLES or raw.shape[0] not in (1, ref.shape[0]):
        raise ValueError(f"Bad generated shape {raw.shape} for reference {ref.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite generated audio")
    x = np.broadcast_to(raw, ref.shape)
    _, real = spectrum(ref)
    freq, synthesized = spectrum(x)
    return measure(freq, real, synthesized, SCORE_HI)["lsd_per_mic_db"]


def render_rig(rig, renderer, val, pins, out, receipts, *, mono=False):
    from scipy.io.wavfile import write as write_wav

    waves, scores = {}, []
    for i, (rps, real) in enumerate(zip(val["rps"], val["audio"], strict=True)):
        raw = np.asarray(renderer(rps, seed_for(i)))
        expect_equal(raw.shape, (1, SAMPLES) if mono else real.shape, f"{rig}/{i} shape")
        scores.append(score_wave(raw, real))
        file = out / f"{rig}-c{i + 1:02d}.wav"
        write_wav(file, SR, raw.T)
        waves[file.name] = digest(file)
    db = float(np.mean(scores))
    receipts[rig] = {
        **pins,
        "recording": str(val["recording"]),
        "start_s": val["start_s"].tolist(),
        "seeds": [seed_for(i) for i in range(CLIPS)],
        "val_lsd_db": db,
        "lsd_per_clip_mic_db": scores,
        "generated_wav_sha256": waves,
    }
    print(
        f"{rig}: validation {db:.5f} dB ({len(waves)} clips × {val['audio'].shape[1]} mic targets)",
        flush=True,
    )
    return db


def encoder_renders(args, train, pins):
    import torch
    from eone_shared_observation import _FixedObservation
    from eone_shared_timbre import TimbreNet, training_features

    from experiments.generator_paper.eone_baseline import EoneSettings

    run = args.inputs / (args.encoder_run or f"{ENCODER}/fit")
    config, result = (read_json(run / f"{key}.json") for key in ("config", "result"))
    expect_equal(config["source"], args.source_sha, "encoder source")
    manifests = {r: p["manifest_sha256"] for r, p in pins.items()}
    expect_equal(config["split_manifest_sha256"], manifests, "encoder manifests")
    path, source = checkpoint(args.inputs, result)
    state = torch.load(path, map_location=args.device, weights_only=True)
    cfg = EoneSettings(**state["settings"])
    device = torch.device(args.device)
    net = TimbreNet().to(device).eval()
    net.load_state_dict(state["net"])
    expect_equal(state["geometry"], config["fixed_observation"], "encoder fixed observation")
    renderers = {}
    expected = {}
    with torch.no_grad():
        for rig in RIGS:
            code = state["encoded_z"][rig]
            check = net.encode(training_features(train[rig]["audio"]).to(device))
            # The saved code is authoritative. Re-encoding cross-GPU only checks
            # that we recovered the same training support, architecture and weights.
            torch.testing.assert_close(check, code, rtol=0, atol=1e-4)
            bank = net.decode(code)
            observation = _FixedObservation(cfg, state["geometry"][rig], device)
            renderers[rig] = partial(observation.render, bank)
            no_response = args.method == "eone_encoder_no_response"
            if no_response:
                band_hz = state["geometry"][rig]["eq"]["band_hz"]
                gains = np.asarray(state["geometry"][rig]["relative_gain_db"])
                expect_equal(not band_hz and not np.any(gains), True, f"{rig} identity response")
                torch.testing.assert_close(code, state["z"][rig], rtol=0, atol=0)
            expected[rig] = result["rigs" if no_response else "selection"][rig][
                "encoded_val_lsd_db"
            ]
    return renderers, expected, source


def render(args):
    from stcmp_score import write_json

    args.out.mkdir(parents=True, exist_ok=False)
    data, pins = load_data(args.data, ("train", "val"))
    train, val = data["train"], data["val"]
    method = args.method
    mono = method in ("eone_joint", "piano_joint")
    scores, sources, receipts = {}, {}, {}
    expected_macro = None
    if mono:
        arm = method.removesuffix("_joint")
        run = args.inputs / JOINT / "fit" / arm
        config, result = (read_json(run / f"{key}.json") for key in ("config", "result"))
        expect_equal(config["source"], args.source_sha, "joint source")
        expect_equal(
            config["manifests"],
            {r: p["manifest_sha256"] for r, p in pins.items()},
            "joint manifests",
        )
        expect_equal(config["seed"], 0, "joint training seed")
        model = importlib.import_module(f"joint_code_{arm}").Fit(
            train, val, args.device, 0, args.work
        )
        expect_equal(model.config, config["model"], "joint architecture/runtime")
        path, source = checkpoint(args.inputs, result)
        model.restore(path)
        renderers = {r: partial(model.render, r) for r in RIGS}
        history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
        (best,) = (row for row in history if row["epoch"] == result["best_epoch"])
        expected = {r: best[f"{r}/val_lsd_db"] for r in RIGS}
        expected_macro = result["best_macro_val_lsd_db"]
        sources = dict.fromkeys(RIGS, source)
    elif method.startswith("eone_encoder_"):
        renderers, expected, source = encoder_renders(args, train, pins)
        sources = dict.fromkeys(RIGS, source)
    else:
        renderers, expected = {}, {}
        for rig in RIGS:
            run = (
                args.inputs / YANG / rig
                if method == "yang"
                else args.inputs / UNIFIED / rig / method
            )
            result = read_json(run / "result.json")
            if method == "yang":
                from experiments.generator_paper.baselines import YangFit, render_yang

                expect_equal(
                    result["manifest_sha256"], pins[rig]["manifest_sha256"], f"{rig} Yang manifest"
                )
                path = run / "fit.json"
                report = read_json(path)
                expect_equal(report["phase_carry"], False, "integer-period Yang")
                model = YangFit(
                    report["reference_rps"],
                    np.asarray(report["offset_db"]),
                    np.asarray(report["slope_db_per_rpm"]),
                    report["phase_carry"],
                    report["modulation_range_hz"],
                    report["white_ratio"],
                    report,
                )

                def renderer(rates: np.ndarray, seed: int, model: YangFit = model) -> np.ndarray:
                    return render_yang(model, rates, sr=SR, rng=np.random.default_rng(seed))

                source = {
                    "uri": f"r2://ml-data/artifacts/{YANG}/{rig}/fit.json",
                    "sha256": digest(path),
                }
            else:
                config = read_json(run / "config.json")
                expect_equal(
                    config["manifest_sha256"],
                    pins[rig]["manifest_sha256"],
                    f"{rig} unified manifest",
                )
                expect_equal(config["source_revision"], args.source_sha, "unified source")
                expect_equal(config["seed"], 0, "unified training seed")
                model = importlib.import_module(f"crossflight_{method}").Fit(
                    train[rig], val[rig], rig, args.device, 0, args.work / rig
                )
                path, source = checkpoint(args.inputs, result)
                model.restore(path)
                renderer = model.render
            renderers[rig], expected[rig], sources[rig] = renderer, result["val_lsd_db"], source
    for rig in RIGS:
        scores[rig] = render_rig(
            rig, renderers.pop(rig), val[rig], pins[rig], args.out, receipts, mono=mono
        )
        expect_close(scores[rig], expected[rig], f"{method}/{rig} archived validation")
        receipts[rig].update(checkpoint=sources[rig], archived_val_lsd_db=expected[rig])
    macro = float(np.mean(list(scores.values())))
    if expected_macro is not None:
        expect_close(macro, expected_macro, "archived macro validation")
    write_json(
        args.out / "receipt.json",
        {
            "method": method,
            "source_sha256": args.source_sha,
            "overlay_sha256": args.overlay_sha,
            "device": args.device,
            "split": "val",
            "mono": mono,
            "sample_rate": SR,
            "score_hz": [125, SCORE_HI],
            "archived_macro_val_lsd_db": expected_macro,
            "macro_val_lsd_db": macro,
            "rigs": receipts,
        },
    )


def psd_db(raw):
    from scipy.signal import spectrogram

    f, t, p = spectrogram(
        raw,
        fs=SR,
        window="hann",
        nperseg=PSD_NFFT,
        noverlap=896,
        detrend=False,  # pyright: ignore[reportArgumentType] -- SciPy accepts False.
        scaling="density",
        mode="psd",
    )
    return f, t, 10 * np.log10(np.maximum(p, 1.0e-30))


def gallery(args):
    import os

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from scipy.io.wavfile import read as read_wav
    from scipy.io.wavfile import write as write_wav
    from stcmp_score import write_json

    # Keep all artifacts with reference PCM local and private by default.
    os.umask(0o077)
    out = args.report / "assets"
    out.mkdir(parents=True, exist_ok=True)
    methods = tuple(dict.fromkeys(args.methods))
    data, pins = load_data(args.data, ("val",))
    replays = {m: read_json(args.inputs / m / "receipt.json") for m in methods}
    fig = Figure(figsize=(8, 4.25), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.105, 0.135, 0.872, 0.835))
    ax.set(xlabel="Time within clip (s)", ylabel="Frequency (Hz)")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.tick_params(labelsize=10)
    # Use the nearest original Fourier bin at each log-spaced display row.
    # Rescale coordinates only; never sum or renormalize the power density.
    log_hz = np.geomspace(62.5, SR / 2, 8)
    log_ticks = np.log2(log_hz)
    rows = round(fig.bbox.height * ax.get_position().height)
    log_edges = np.linspace(log_ticks[0], log_ticks[-1], rows + 1)
    log_bins = np.rint(np.exp2((log_edges[:-1] + log_edges[1:]) / 2) * PSD_NFFT / SR).astype(
        np.intp
    )

    def plot(path, z, time_edges, bin_edges, ticks, labels, limits, bounds):
        im = ax.imshow(
            z,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="magma",
            vmin=bounds[0],
            vmax=bounds[1],
            extent=(*time_edges, *bin_edges),
        )
        ax.set_yticks(ticks, labels)
        ax.set(xlim=(0, SAMPLES / SR), ylim=limits)
        fig.savefig(path)
        im.remove()

    def media(stem, raw, psd, gain, bounds):
        wav = out / f"{stem}.wav"
        linear = out / f"{stem}-linear.png"
        log = out / f"{stem}-log.png"
        if float(np.abs(raw).max()) * gain > 0.9800001:
            raise ValueError(f"Playback clipping: {stem}")
        write_wav(wav, SR, np.rint(raw * (gain * 32_767)).astype(np.int16))
        f, t, z = psd
        half = (t[1] - t[0]) * 0.5
        time_edges = (t[0] - half, t[-1] + half)
        bin_edges = (-f[1] / 2, f[-1] + f[1] / 2)
        ticks = [0, 2000, 4000, 6000, 8000]
        plot(
            linear, z, time_edges, bin_edges, ticks, [f"{hz:g}" for hz in ticks], (0, f[-1]), bounds
        )
        log_limits = (log_ticks[0], log_ticks[-1])
        plot(
            log,
            z[log_bins],
            time_edges,
            log_limits,
            log_ticks,
            [f"{hz:g}" for hz in log_hz],
            log_limits,
            bounds,
        )
        return {
            "wav": wav.relative_to(args.report).as_posix(),
            "spectrogram": {
                "linear": linear.relative_to(args.report).as_posix(),
                "log": log.relative_to(args.report).as_posix(),
            },
        }

    rigs = []
    for rig, (label, n_mics) in RIGS.items():
        val = data["val"][rig]
        recording, starts = str(val["recording"]), val["start_s"].tolist()
        local_manifest = read_json(args.data / rig / "manifest.json")
        local_arrays = read_json(args.data / rig / "arrays.json")
        pins[rig]["train_sha256"] = local_arrays["splits"]["train"]["sha256"]
        mics = local_manifest["source"]["channels"]
        expect_equal(len(mics), n_mics, f"{rig} channel labels")
        generated, lsd = {}, {}
        for method, replay in replays.items():
            expect_equal(replay["method"], method, "receipt method")
            expect_equal(replay["split"], "val", "receipt split")
            expect_equal(replay["sample_rate"], SR, "receipt sample rate")
            expect_equal(replay["score_hz"], [125, SCORE_HI], "receipt score band")
            rec = replay["rigs"][rig]
            for key, expected in (
                ("recording", recording),
                ("start_s", starts),
                ("seeds", [seed_for(i) for i in range(CLIPS)]),
                ("train_sha256", pins[rig]["train_sha256"]),
                ("val_sha256", pins[rig]["val_sha256"]),
            ):
                expect_equal(rec[key], expected, f"{method}/{rig}/{key}")
            waves = []
            for i in range(CLIPS):
                file = args.inputs / method / f"{rig}-c{i + 1:02d}.wav"
                expect_equal(
                    digest(file), rec["generated_wav_sha256"][file.name], f"{file.name} SHA-256"
                )
                sr, wave = read_wav(file)
                expect_equal(sr, SR, f"{file.name} sample rate")
                if not np.issubdtype(wave.dtype, np.floating):
                    raise ValueError(f"{file.name}: native generated audio must be floating point")
                waves.append(np.atleast_2d(wave.T))
            raw = np.stack(waves)
            expect_equal(
                raw.shape,
                (CLIPS, 1 if replay["mono"] else n_mics, SAMPLES),
                f"{method}/{rig} shape",
            )
            scores = [score_wave(x, y) for x, y in zip(raw, val["audio"], strict=True)]
            np.testing.assert_allclose(scores, rec["lsd_per_clip_mic_db"], rtol=0, atol=1e-6)
            expect_close(
                float(np.mean(scores)),
                rec["archived_val_lsd_db"],
                f"{method}/{rig} archived validation",
            )
            lsd[method] = scores
            generated[method] = np.broadcast_to(raw, val["audio"].shape)
        clips = []
        for i, start in enumerate(starts):
            channels = []
            for mic, mic_label in enumerate(mics):
                name = f"{rig}-c{i + 1:02d}-m{mic + 1:02d}"
                real = val["audio"][i, mic]
                samples = {m: v[i, mic] for m, v in generated.items()}
                larger_peak = max(float(np.abs(v).max()) for v in (real, *samples.values()))
                gain = min(1.0, 0.98 / larger_peak)
                real_psd = psd_db(real)
                upper = float(np.percentile(real_psd[-1], 99.8))
                bounds = [upper - 70, upper]
                channels.append(
                    {
                        "label": str(mic_label),
                        "playback_gain": gain,
                        "psd_db_range": bounds,
                        "reference": media(f"{name}-reference", real, real_psd, gain, bounds),
                        "generated": {
                            m: {
                                **media(f"{name}-{m}", v, psd_db(v), gain, bounds),
                                "lsd_db": lsd[m][i][mic],
                            }
                            for m, v in samples.items()
                        },
                    }
                )
            clips.append({"start_s": start, "seed": seed_for(i), "channels": channels})
        rigs.append({"id": rig, "label": label, "recording": recording, "clips": clips})
        print(
            f"{label}: rendered {len(clips)} clips × {n_mics} mics × {len(methods) + 1} entries",
            flush=True,
        )
    write_json(
        out / "replay-receipts.json",
        {
            "local_validation": pins,
            "replays": replays,
            "score": {"band_hz": [125, SCORE_HI], "seed_sequence": "[1100, clip_index, 0]"},
        },
    )
    write_json(
        out / "gallery.json",
        {
            "rigs": rigs,
            "methods": [
                {"id": m, "label": METHODS[m][0], "description": METHODS[m][1]} for m in methods
            ],
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    native = sub.add_parser(
        "render", help="native train/val checkpoint replay; emits only generated audio"
    )
    native.add_argument("method", choices=METHODS)
    native.add_argument("--data", type=Path, required=True)
    native.add_argument("--inputs", type=Path, required=True)
    native.add_argument("--out", type=Path, required=True)
    native.add_argument("--work", type=Path, required=True)
    native.add_argument("--source-sha", required=True)
    native.add_argument("--overlay-sha")
    native.add_argument("--encoder-run")
    native.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    native.set_defaults(run=render)
    pack = sub.add_parser("gallery", help="build private A/B assets locally from completed renders")
    pack.add_argument("--data", type=Path, required=True)
    pack.add_argument("--inputs", type=Path, required=True)
    pack.add_argument("--report", type=Path, required=True)
    pack.add_argument("--methods", nargs="+", choices=METHODS, default=tuple(METHODS))
    pack.set_defaults(run=gallery)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
