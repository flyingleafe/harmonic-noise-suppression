#!/usr/bin/env python3
"""Stationary classical baselines (Yang pulse, Lee GP) on frozen GPFS supports.

Subcommands (each one is a former standalone script; arguments unchanged):
  fit          pooled, train-only native classical fits and frozen-support renders (stcmp_classic.py)
  atlas-probe  evaluate an existing Lee GP at a native training-frame mean (stcmp_classic_atlas.py)
  verify       verify every fit/render receipt without scoring or uploading PCM (stcmp_classic_verify.py)

Project modules (torch GP, baselines) are imported inside `fit`/`atlas-probe` only, so `verify` and
importers of `read_support` load no more than the old scripts did.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from experiments.generator_paper.cases import FlightClip


SEED = 0
VERSION = "stcmp-classic/1"
YANG = ("yang2025", "yang2025_phase")
METHODS = (*YANG, "lee2026_gp", "lee2026_gp_colored")
RIGS = (
    "f450",
    "f330",
    "agh",
    "kuleuven",
    "maverick",
    "salford",
    "3dr_iris",
    "nss",
    "avq",
    "dregon",
    "agh_motor4",
)
DREGON_MANIFEST_SHA = "4c164fd03a863cf99d596bf3126d41cd11a4d739f6e661635b2519e42daadb83"
FAMILIES = {"yang": YANG, "lee": METHODS[2:]}  # METHODS[2:] == gp_baseline.METHOD_IDS
GAPS = (
    "Adjacent fit-only support files concatenate only with identical pinned source, role, setting, "
    "microphone/track rows and abutting source sample bounds on both grids. "
    "No gaps bridged, no cross-parent joins. Track stamps linearly interpolate with endpoint hold "
    "within each support; concatenate the resulting sample tracks without cross-boundary re-estimation."
)
ORDERS = np.array([1, 2, 4])
F_MIN, F_MAX = 125.0, 3200.0


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def dump(path: Path, data) -> None:
    from experiments.generator_paper.metrics import _jsonable

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(data), sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def chan(row):
    return list(
        next(
            (row[k] for k in ("mics", "channel_indices", "original_channels") if k in row),
            range(row["n_channels"]),
        )
    )


def source_bounds(row, native_sr) -> tuple[int, int]:
    for a, b in (
        ("native_start_sample", "native_stop_sample_exclusive"),
        ("first_native_sample", "past_last_native_sample"),
    ):
        if a in row and b in row:
            return int(row[a]), int(row[b])
    if "native_sample_range" in row:
        return cast(tuple[int, int], tuple(map(int, row["native_sample_range"])))
    return cast(tuple[int, int], tuple(round(row[k] * native_sr) for k in ("start_s", "end_s")))


@dataclass
class Support:
    row: dict
    clip: FlightClip
    receipt: dict
    source_group: tuple
    bounds: tuple[int, int]


def read_support(manifest: Path, row: dict, rig: str) -> Support:
    from experiments.generator_paper.cases import FlightClip, regime_of

    path = manifest.parent / row["file"]
    with np.load(path, allow_pickle=False) as z:
        audio, rates, times = z["audio"], z["rates"], z["times_s"]
        sr = int(z["sr"])
    n = audio.shape[-1]
    c = chan(row)
    if (
        sr != int(row["sr"])
        or audio.shape != (len(c), n)
        or audio.dtype.kind != "f"
        or not n
        or len(c) != row["n_channels"]
        or len(set(c)) != len(c)
        or times.ndim != 1
        or not times.size
        or np.any(np.diff(times) <= 0)
        or rates.shape != (row["n_rotors"], times.size)
        or np.any(rates <= 0)
        or not all(np.isfinite(a).all() for a in (audio, rates, times))
    ):
        raise ValueError(f"invalid staged support: {path}")
    pcm_sha, rates_sha = digest(audio), digest(rates)
    for field, actual in (("pcm_sha256", pcm_sha), ("rates_sha256", rates_sha)):
        if row.get(field) not in (None, actual):
            raise ValueError(f"{path}: {field} differs from staged manifest")
    rps = np.stack([np.interp(np.arange(n, dtype=np.float64) / sr, times, r) for r in rates])
    lo, hi = rps.min(axis=1), rps.max(axis=1)
    ds, key, role = row["dataset"], row["key"], row["role"]
    pin = row.get("parent_version")
    recording = row.get("recording", row.get("source_recording", key))
    source_sr = int(row.get("native_sr", sr))
    start_s = float(row["start_s"])
    key_id = row["id"]
    group = (
        ds,
        pin,
        key,
        role,
        recording,
        tuple(c),
        row.get("setting"),
        source_sr,
        tuple(row.get("rotor_rows", range(rps.shape[0]))),
        int(row["blades"]),
    )
    bounds = source_bounds(row, source_sr)
    evidence = dict(
        id=key_id,
        source=ds,
        dataset=ds,
        key=key,
        role=role,
        file=row["file"],
        recording=recording,
        source_version=pin,
        split=row["split"],
        start_s=start_s,
        end_s=float(row["end_s"]),
        sr=sr,
        native_sr=source_sr,
        source_sample_bounds=bounds,
        shape=audio.shape,
        duration_s=n / sr,
        channels=c,
        n_tracks=rps.shape[0],
        blades=int(row["blades"]),
        pcm_sha256=pcm_sha,
        rates_sha256=rates_sha,
        times_sha256=digest(times),
        staged_file_sha256=sha(path),
        min_rpm=60 * lo,
        mean_rpm=60 * rps.mean(axis=1),
        max_rpm=60 * hi,
        track_role=row.get(
            "rotor_track_role", row.get("rates_reference", row.get("anonymous_track_order"))
        ),
    )
    clip = FlightClip(
        key_id,
        rig,
        recording,
        start_s,
        sr,
        audio,
        rps,
        sr,
        audio,
        regime_of(lo, hi),
        {"split": "calibration" if row["split"] == "fit" else "evaluation"},
    )
    return Support(row, clip, evidence, group, bounds)


def contiguous(supports: list[Support], work_sr: int) -> list[FlightClip]:
    from data_processing.noise_model.resample import decimate_audio
    from experiments.generator_paper.cases import regime_of

    parents = defaultdict(list)
    for s in supports:
        parents[s.source_group].append(s)
    runs = []
    for same_parent in parents.values():
        current = []
        for s in sorted(same_parent, key=lambda s: s.bounds):
            if current:
                prev = current[-1]
                a, b = prev.clip, s.clip
                delta = (b.start_s - a.start_s) * a.sr - a.audio.shape[-1]
                if s.bounds[0] < prev.bounds[1]:
                    raise ValueError(f"overlapping fit supports {a.key} and {b.key}")
                if s.bounds[0] != prev.bounds[1] or abs(delta) > 1e-5:
                    runs.append(current)
                    current = []
            current.append(s)
        runs.append(current)
    order = {s.clip.key: i for i, s in enumerate(supports)}
    clips = []
    for run in sorted(runs, key=lambda xs: min(order[x.clip.key] for x in xs)):
        cs = [s.clip for s in run]
        a = cs[0]
        audio = a.audio if len(cs) == 1 else np.concatenate([c.audio for c in cs], axis=-1)
        rps = a.rps if len(cs) == 1 else np.concatenate([c.rps for c in cs], axis=-1)
        native = audio if work_sr == a.sr else decimate_audio(audio, a.sr, work_sr)
        clips.append(
            replace(
                a,
                key="+".join(c.key for c in cs),
                audio=audio,
                rps=rps,
                native_sr=work_sr,
                native_audio=native,
                regime=regime_of(rps.min(axis=-1), rps.max(axis=-1)),
                provenance={**a.provenance, "ids": [c.key for c in cs]},
            )
        )
    return clips


def unanimous(items, name):
    value = items[0]
    if any(x != value for x in items[1:]):
        raise ValueError(f"train support metadata disagree on {name}: {items}")
    return value


def pinned_mic_geometry(fits):
    """Read the geometry member only, never the train parent waveform or its test excerpt."""
    from dload.manifest import ShardInfo

    from data_processing.recording_annotations import open_release, read_spans
    from data_processing.streams import open_repository

    pin = "497ea2c5828a6cac19dc23ceabe3e1c4340725265ad99c06bc0218108797cd10"
    repo = open_repository()
    release = open_release(version=pin, repo=repo)
    first = fits[0].row
    keys = sorted({s.row["key"] for s in fits})
    arrays = []
    try:
        index = release.index(first["dataset"], first["parent_version"])
        shards = index.parent_shards()
        for k, (loc, _) in index.locations(keys).items():
            if loc is None:
                raise ValueError(f"no indexed source location for geometry on train parent {k}")
            field = next(((o, n) for name, o, n in loc.fields if name == "mic_pos"), None)
            if field is None:
                raise ValueError(f"no mic_pos member on indexed train parent {k}")
            offset, count = field
            (payload,) = read_spans(
                repo, ShardInfo(*shards[loc.shard]), [(loc.offset + offset, count)]
            )
            import io

            arrays.append(np.load(io.BytesIO(payload), allow_pickle=False))
    finally:
        release.close()
    pos = arrays[0]
    if any(not np.array_equal(pos, other) for other in arrays[1:]):
        raise ValueError("train parents do not share a pinned microphone geometry")
    return pos, f"{first['dataset']}@{first['parent_version']} mic_pos: {', '.join(keys)}"


def mic_features(fits):
    from experiments.generator_paper import gp_baseline as G

    n = fits[0].row["n_channels"]
    names = fits[0].receipt["channels"]
    rig = fits[0].clip.rig
    synced = rig != "maverick"
    if n == 1:
        return np.empty((1, 0)), (), "mono: omit spatial inputs", "mono_no_spatial_claim", synced
    pos = [s.row.get("mic_pos_m") for s in fits]
    if pos[0] is not None and all(p == pos[0] for p in pos):
        basis = fits[0].row.get("geometry_basis", "manifest metric positions")
        eligibility = (
            "metric_nominal" if synced else "sensitivity_assumed_channel_map_unsynchronised"
        )
        return np.asarray(pos[0]), G.INPUT_NAMES[:3], basis, eligibility, synced
    if rig in ("agh", "avq", "dregon"):
        metric, pin = pinned_mic_geometry(fits)
        basis, eligibility = {
            "agh": (
                "channel-bound array geometry derived from separate rotors-off calibration",
                "metric_derived",
            ),
            "avq": (
                "published S1 array coordinates; WAV channel ordering assumed by the source loader",
                "metric_published_channel_order_assumed",
            ),
            "dregon": ("published channel-bound array coordinates", "metric_published"),
        }[rig]
        return metric, G.INPUT_NAMES[:3], f"{basis}; {pin}", eligibility, synced
    # Categorical encoding is a fixed representation of observed row IDs, not invented metric geometry.
    # The existing Matern-5/2 regression and its optimisation are unchanged.
    return (
        np.eye(n),
        tuple(f"observed_mic_{k}" for k in names),
        "fixed one-hot of observed manifest microphone IDs; no physical distances supplied",
        "sensitivity_categorical_not_geometry_specific",
        synced,
    )


def link(source: Path, target: Path) -> None:
    """Publish a second path to the same frozen bytes on GPFS."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".link")
    tmp.unlink(missing_ok=True)
    tmp.hardlink_to(source)
    tmp.replace(target)


def emit_geometry(out, data, dims, context):
    arrays = {k: np.asarray(v) for k, v in data.items()}
    np.savez_compressed(out / "geometry.npz", **cast(dict[str, Any], arrays))
    dump(
        out / "geometry.json",
        {
            **context,
            "arrays": {
                k: {
                    "shape": v.shape,
                    "dtype": str(v.dtype),
                    "axes": dims[k][0],
                    "units": dims[k][1],
                }
                for k, v in arrays.items()
            },
            "geometry_npz_sha256": sha(out / "geometry.npz"),
        },
    )


def gp_geometry(fit, state):
    import torch

    p = torch.load(state, map_location="cpu", weights_only=True)
    labels = {
        "x_mean": (["feature"], "native feature units; refer to feature names"),
        "x_std": (["feature"], "native feature units; refer to feature names"),
        "y_mean": (["coefficient_task"], "FS"),
        "y_std": (["coefficient_task"], "FS"),
        "train_x": (["train_point", "feature"], "standardized"),
        "train_y": (["train_point", "coefficient_task"], "standardized"),
        "probe_x": (["mic", "feature"], "unstandardized inputs at the first selected train frame"),
        "probe_coeffs": (["mic", "coefficient_task"], "FS posterior mean"),
        "bb_rps_grid": (["residual_operating_point"], "rev/s; mean over observed tracks"),
        "bb_sigma": (["mic", "residual_operating_point"], "FS"),
        "psd_freqs": (["welch_bin"], "Hz"),
        "psd_shape": (["mic", "welch_bin"], "FS^2/Hz"),
        "mic_features": (
            ["mic", "mic_feature"],
            "from feature names; metres or categorical indicator",
        ),
        "lengthscale": (["coefficient_task", "feature"], "standardized input"),
        "outputscale": (["coefficient_task"], "standardized coefficient variance"),
        "noise": (["coefficient_task"], "standardized coefficient variance"),
        "mean_constant": (["coefficient_task"], "standardized coefficient"),
        "harmonic_orders": (["BPF_order"], "order"),
        "projection_rank": (["selected_frame"], "rank"),
    }
    data = {k: p[k].numpy() for k in labels if k in p}
    data.update(
        mic_features=fit.mic_positions,
        harmonic_orders=np.arange(1, fit.settings.n_harmonics + 1),
        projection_rank=[f["rank"] for f in fit.report["extraction"]["frames"]],
        lengthscale=np.concatenate(
            [m.covar_module.base_kernel.lengthscale.detach().numpy()[:, 0, :] for m in fit._models]
        ),
        outputscale=np.concatenate(
            [m.covar_module.outputscale.detach().numpy() for m in fit._models]
        ),
        noise=np.concatenate([m.likelihood.noise.detach().numpy().ravel() for m in fit._models]),
        mean_constant=np.concatenate(
            [m.mean_module.constant.detach().numpy() for m in fit._models]
        ),
    )
    return data, labels


def render_and_post(render, clip, max_native_hz):
    from data_processing.noise_model.resample import antialias

    pcm = render(clip.rps, sr=clip.sr, rng=np.random.default_rng(SEED))
    if max_native_hz is not None:
        pcm = antialias(pcm, clip.sr, pass_hz=max_native_hz, stop_hz=4000.0).astype(np.float32)
    if pcm.shape != clip.audio.shape or pcm.dtype != np.float32 or not np.isfinite(pcm).all():
        raise RuntimeError(
            f"renderer changed shape/scale type or emitted non-finite samples for {clip.key}"
        )
    return pcm


def fit(args):
    """Pooled, train-only native classical fits and frozen-support renders on GPFS."""
    from experiments.generator_paper import baselines as B
    from experiments.generator_paper import gp_baseline as G
    from experiments.generator_paper import regime_baselines as S
    from experiments.generator_paper.metrics import _jsonable

    gpfs, portable = args.gpfs, args.publish_root
    rows = json.loads(args.manifest.read_bytes())
    train = [read_support(args.manifest, r, args.rig) for r in rows if r["split"] == "fit"]
    test_rows = [r for r in rows if r["split"] == "test"]
    if not train or not test_rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("staged manifest requires unique IDs and nonempty fit/test splits")

    def one(k):
        return unanimous([s.receipt[k] for s in train], k)

    sr, native_sr, blades = one("sr"), one("native_sr"), one("blades")
    channels, n_tracks = one("channels"), one("n_tracks")
    work_sr = min(sr, native_sr)
    band = [
        max(float(s.row.get("fit_band_hz", [30, work_sr / 2 - 100])[0]) for s in train),
        min(float(s.row.get("fit_band_hz", [30, work_sr / 2 - 100])[1]) for s in train),
    ]
    limited_hz = band[1] if native_sr < sr else None
    clips = contiguous(train, work_sr)
    fit_supports = [s.receipt for s in train]
    train_sha = hashlib.sha256(
        json.dumps(_jsonable(fit_supports), sort_keys=True).encode()
    ).hexdigest()
    fit_common: dict[str, Any] = dict(
        schema=VERSION,
        rig=args.rig,
        seed=SEED,
        source_overlay_sha256=args.source_sha,
        staged_manifest=str(args.manifest),
        staged_manifest_sha256=sha(args.manifest),
        train_support_sha256=train_sha,
        train_supports=fit_supports,
        gap_policy=GAPS,
        channels=channels,
        n_tracks=n_tracks,
        blades=blades,
        source_native_sr=native_sr,
        fit_pcm_work_sr=work_sr,
        render_sr=sr,
        analysis_band_hz=band,
        observation_bandpass_hz=([limited_hz, 4000] if limited_hz else None),
        audio_basis="exact supplied calibration PCM, 8 kHz low-band rig regridded to 8 kHz only for the native projector",
        fit_spans=[
            dict(
                key=c.key,
                ids=c.provenance["ids"],
                n_samples=c.audio.shape[-1],
                duration_s=c.duration_s,
            )
            for c in clips
        ],
    )
    eq_dims = {
        "eq_centres_hz": (["EQ_band"], "Hz"),
        "offset_db": (["mic", "EQ_band"], "dB amplitude"),
        "slope_db_per_rpm": (["mic", "EQ_band"], "dB/rpm"),
        "reference_rps": ([], "rev/s"),
        "modulation_range_hz": ([], "Hz peak-to-peak"),
        "white_ratio": ([], "linear amplitude ratio"),
        "phase_carry": ([], "Boolean"),
    }
    base_geometry = {
        f"train_{stat}_rpm": [s.receipt[f"{stat}_rpm"] for s in train]
        for stat in ("min", "mean", "max")
    }
    base_dims = {k: (["support", "track"], "rev/min") for k in base_geometry}
    lee_state = None
    for method in FAMILIES[args.family]:
        out = gpfs / "fits" / method / args.rig
        pub = portable / "fits" / method / args.rig
        pdir = gpfs / "pred" / method / args.rig
        rpdir = portable / "pred_receipts" / method / args.rig
        installed_receipts = gpfs / "pred_receipts" / method / args.rig
        for d in (out, pub, pdir, rpdir):
            d.mkdir(parents=True, exist_ok=True)
        fit_meta = dict(fit_common, method=method)
        state = out / "state.npz"
        state_sha = reason = native_report = render = None
        geometry, dims = {}, {}
        if args.family == "yang":
            carry = method == "yang2025_phase"
            use_short = any(c.duration_s < B._PREVIEW_S for c in clips)
            fit = B.fit_yang(
                clips,
                seed=SEED,
                phase_carry=carry,
                blades=blades,
                short_supports=use_short,
                band_max_hz=limited_hz,
            )
            native_report = fit.report
            S.save_yang(fit, state)
            S.save_yang(fit, pub / state.name)
            render = partial(B.render_yang, S.load_yang(state, native_report))
            geometry = {k: native_report[k] for k in eq_dims if k in native_report}
            dims = eq_dims
            fit_meta["calibration_segments"] = segment_ledger(clips, short=use_short)
            fit_meta["frame_policy"] = (
                "4-s complete spans, or one real shorter span if it contains a complete native 256-ms Welch subwindow; long-span tails discarded"
            )
        elif args.family == "lee":
            if lee_state is None:
                state = out / "state.pt"
                longest = max(c.native_audio.shape[-1] for c in clips)
                standard = G.LeeSettings()
                frame_n = (
                    work_sr if longest >= work_sr else min(c.native_audio.shape[-1] for c in clips)
                )
                top_rps = max(float(c.rps.max()) for c in clips)
                max_h = min(
                    standard.n_harmonics,
                    int(np.floor(np.nextafter(band[1], 0) / (blades * top_rps))),
                )
                if frame_n < standard.welch_nperseg or max_h < 1:
                    reason = f"native Welch needs {standard.welch_nperseg} samples (have {frame_n}); {max_h} positive orders fit the training band"
                    lee_state = (None, None, {}, {}, {}, reason)
                else:
                    x, names, src, eligibility, sync = mic_features(train)
                    cfg = replace(
                        standard, n_blades=blades, n_harmonics=max_h, frame_s=frame_n / work_sr
                    )
                    fit = G.fit_lee(
                        clips,
                        seed=SEED,
                        checkpoint=state,
                        settings=cfg,
                        mic_features=x,
                        mic_feature_names=names,
                        geometry_source=src,
                        shared_phase=sync,
                    )
                    arrays, axes = gp_geometry(fit, state)
                    mods = dict(
                        geometry_eligibility=eligibility,
                        selected_frame_s=cfg.frame_s,
                        n_harmonics_max=standard.n_harmonics,
                        n_harmonics=max_h,
                        train_track_max_rps=top_rps,
                        probe_frame=next(
                            f for f in fit.report["frame_manifest"]["frames"] if f["selected"]
                        ),
                        harmonic_cap_rule="all observed training tracks, highest order strictly below declared analysis band edge; cap at 60",
                        feature_names=fit.report["adapter_choices"]["gp_inputs"],
                        shared_phase=sync,
                    )
                    lee_state = (fit, state, arrays, axes, mods, None)
            fit, state, geometry, dims, mods, reason = lee_state
            fit_meta.update(mods)
            if fit is not None:
                assert state is not None  # lee_state carries a checkpoint whenever fit exists
                native_report = fit.report
                colored = method == "lee2026_gp_colored"
                fit_meta["residual_variant"] = "coloured" if colored else "white"
                fit_meta["shared_fit_method"] = G.METHOD_IDS[0]
                native_sha = sha(state)
                archive = state.parent / f"state-{native_sha}.tgz"
                if not archive.exists():
                    with tarfile.open(archive, "w:gz") as tf:
                        tf.add(state, arcname="state.pt")
                link(archive, pub / archive.name)
                fit_meta["portable_archive"] = {"file": archive.name, "sha256": sha(archive)}
                render = partial(G.render_lee, fit, colored=colored)
        if render is not None:
            assert state is not None  # render is only set alongside a saved state
            state_sha = sha(state)
        fit_meta.update(
            status="trained" if render else "inapplicable",
            reason=reason,
            native_report=native_report,
            fit_state_sha256=state_sha,
            fit_state_gpfs=str(state) if render else None,
        )
        if render is not None:
            emit_geometry(
                pub,
                {**geometry, **base_geometry},
                {**dims, **base_dims},
                {k: v for k, v in fit_meta.items() if k != "native_report"},
            )
        dump(pub / "fit.json", fit_meta)
        for f in pub.iterdir():
            if f.name.startswith("state-") or f.name == "state.npz":
                continue
            link(f, out / f.name)
        fit_receipt_sha = sha(pub / "fit.json")
        for row in test_rows:
            test = read_support(args.manifest, row, args.rig)
            if (
                test.receipt["channels"],
                test.receipt["n_tracks"],
                test.receipt["sr"],
                test.receipt["blades"],
            ) != (channels, n_tracks, sr, blades):
                raise ValueError(f"held-out channel/track/rate/blade schema differs: {row['id']}")
            clip = test.clip
            why = reason
            receipt = dict(
                schema=VERSION,
                method=method,
                rig=args.rig,
                id=row["id"],
                seed=SEED,
                source_overlay_sha256=args.source_sha,
                train_support_sha256=train_sha,
                staged_manifest_sha256=fit_common["staged_manifest_sha256"],
                target=test.receipt,
                fit_sha256=state_sha,
                fit_receipt_sha256=fit_receipt_sha,
                fit_status=fit_meta["status"],
                status="inapplicable" if why else "rendered",
                reason=why,
                channels=channels,
                sr=sr,
                geometry_eligibility=fit_meta.get("geometry_eligibility"),
            )
            if why is None:
                pcm = render_and_post(render, clip, limited_hz)
                path = pdir / f"{row['id']}.npy"
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, pcm, allow_pickle=False)
                tmp.replace(path)
                receipt.update(
                    path=str(path), shape=pcm.shape, pcm_sha256=digest(pcm), npy_sha256=sha(path)
                )
            rfile = rpdir / f"{row['id']}.json"
            dump(rfile, receipt)
            link(rfile, installed_receipts / rfile.name)
            print(method, args.rig, row["id"], receipt["status"], why or "", flush=True)


def segment_ledger(clips, *, short):
    from experiments.generator_paper import baselines as B

    return [
        dict(
            clip=c.key,
            start_sample=start,
            n_samples=audio.shape[-1],
            sr=c.sr,
            duration_s=audio.shape[-1] / c.sr,
            mean_rpm=60 * rps.mean(axis=1),
        )
        for c, start, audio, rps in B._segments(clips, short_supports=short)
    ]


def atlas_probe(root, portable, rigs):
    """Evaluate an existing Lee GP at an eligible native training-frame mean; no fit or render."""
    from experiments.generator_paper.gp_baseline import METHOD_IDS, LeeFit

    for rig in rigs:
        bases = [root / "fits" / m / rig for m in METHOD_IDS]
        records = [json.loads((b / "fit.json").read_bytes()) for b in bases]
        white, coloured = records
        state = Path(white["fit_state_gpfs"])
        expected = white["fit_state_sha256"]
        if expected != coloured["fit_state_sha256"]:
            raise ValueError(f"{rig} white and coloured GP checkpoints differ")
        fit = LeeFit.load(state)
        if fit.checkpoint_sha256 != expected:
            raise ValueError(f"{rig} state does not match frozen receipt")
        n_tasks = fit.report["n_tasks"]
        by_index = {f["frame"]: f for f in fit.report["frame_manifest"]["frames"] if f["selected"]}
        checks = []
        chosen = None
        for result in fit.report["extraction"]["frames"]:
            frame = by_index[result["frame"]]
            rates = np.asarray(frame["mean_rps"], dtype=np.float64)
            carriers = fit.settings.n_blades * rates[:, None] * ORDERS
            full_rank = result["rank"] == n_tasks
            in_band = bool(np.all((carriers >= F_MIN) & (carriers <= F_MAX)))
            check = dict(
                frame,
                n_design_columns=n_tasks,
                projection_rank=result["rank"],
                full_rank=full_rank,
                bpf_query_hz=carriers.tolist(),
                in_band=in_band,
            )
            checks.append(check)
            if chosen is None and full_rank and in_band and fit.settings.n_harmonics >= ORDERS[-1]:
                x = np.concatenate(
                    [fit.mic_positions, np.broadcast_to(rates, (fit.n_mics, rates.size))], axis=1
                )
                chosen = check, x, fit.predict_coeffs(rates)
        shared: dict[str, Any] = dict(
            schema="stcmp-lee-atlas-probe/1",
            rig=rig,
            fit_state_sha256=expected,
            train_support_sha256=white["train_support_sha256"],
            staged_manifest_sha256=white["staged_manifest_sha256"],
            native_source_overlay_sha256=white["source_overlay_sha256"],
            geometry_tier=white["geometry_eligibility"],
            orders=ORDERS.tolist(),
            common_band_hz=[F_MIN, F_MAX],
            status="supported" if chosen else "unsupported",
            selection="first native selected train frame in manifest order with full Hann design rank; "
            "order 1, 2 and 4 query frequencies at every observed row's own frame-mean RPS must be in band",
            checks=checks,
        )
        for method, base in zip(METHOD_IDS, bases, strict=True):
            out = portable / "fits" / method / rig
            out.mkdir(parents=True, exist_ok=True)
            meta = dict(shared, method=method, fit_receipt_sha256=sha(base / "fit.json"))
            if chosen:
                frame, x, coeffs = chosen
                payload = out / "atlas_probe.npz"
                np.savez_compressed(payload, atlas_probe_x=x, atlas_probe_coeffs=coeffs)
                meta.update(
                    atlas_probe_frame=frame,
                    atlas_probe_npz_sha256=sha(payload),
                    feature_names=white["feature_names"],
                    dimensions={
                        "atlas_probe_x": ["microphone", "native GP feature"],
                        "atlas_probe_coeffs": [
                            "microphone",
                            "DC + per-track sin/cos FS coefficient",
                        ],
                    },
                )
                (base / payload.name).unlink(missing_ok=True)
                (base / payload.name).hardlink_to(payload)
            else:
                meta["reason"] = (
                    "no actual selected training frame passed both common-band and full-rank criteria"
                )
            receipt = out / "atlas_probe.json"
            receipt.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
            (base / receipt.name).unlink(missing_ok=True)
            (base / receipt.name).hardlink_to(receipt)
        print(
            rig, shared["status"], "frame " + str(chosen[0]["frame"]) if chosen else "", flush=True
        )


def rjson(path):
    return json.loads(path.read_bytes())


def require(check, context):
    if not check:
        raise ValueError(context)


def interpretation(fit):
    """Bind a receipt wording correction without rewriting the native report or state."""
    method, rig = fit["method"], fit["rig"]
    track_identity = {
        "nss": "one effective aggregate BPF/3 trajectory, not per-rotor telemetry",
        "agh_motor4": "one acoustic trajectory of the isolated physical motor 4",
        "dregon": "four staged anonymous acoustic-rank trajectories, not tachometer telemetry",
    }.get(
        rig,
        "manifest-supplied observed trajectory rows, with identities and rate provenance in the frozen supports",
    )
    out = {"track_identity": track_identity, "observed_track_count": fit["n_tracks"]}
    if method in YANG:
        out["input_control"] = "one pulse exciter per supplied trajectory row"
    else:
        out["native_deviations"] = (
            "Canonical deviation text sometimes describes the historical md2 implementation. "
            "For this fit use exact stationary rig, channel/phase policy, basis and frame/band from the receipt."
        )
    if fit.get("calibration_segments") is not None:
        secs = sum(s["n_samples"] for s in fit["calibration_segments"]) / fit["render_sr"]
        out.update(calibration_segment_rate_hz=fit["render_sr"], calibration_exposure_s=secs)
    return out


def pulse_fit_bands(root, rig):
    """Add band distinctions to the bound quick-arm interpretation, without rerendering it."""
    fields = []
    for method in YANG:
        path = root / "fits" / method / rig / "fit.json"
        fit = rjson(path)
        native = fit["native_report"] or {}
        centres = native.get("eq_centres_hz")
        bands = dict(
            rig=rig,
            method=method,
            fit_receipt_sha256=sha(path),
            train_support_sha256=fit["train_support_sha256"],
            fit_status=fit["status"],
            staged_receipt_declared_band_hz=fit["analysis_band_hz"],
            actual_welch_lsd_band_hz=native.get("lsd_band_hz"),
            actual_eq_centres_hz=centres,
            eq_band_rule=(
                "Each centre integrates the available Welch bins within its one-third-octave "
                "band; outer band bounded by the PCM Nyquist or explicitly limited native band. "
                "The top gain knot can affect lower in-band bins through interpolation."
            ),
            common_score_band_hz=[125, 3600],
        )
        if rig == "nss":
            bands.update(
                native_score_band_hz=[125, 6800],
                interpretation="NSS supplied full 16 kHz PCM retains native spectral objectives. "
                "Yang optimizes 125–7200 Hz Welch LSD and fits the full native EQ grid; "
                "it is not constrained to the narrower scoring band.",
            )
        if rig == "3dr_iris":
            bands["native_score_band_hz"] = [125, 3600]
        fields.append(bands)
    return fields


def verify(root, rigs, methods):
    """Verify all stationary classical fit/render receipts without scoring or uploading PCM."""
    unsupported = set(methods).difference(METHODS)
    if unsupported:
        raise ValueError(f"unsupported stationary classical audit methods: {sorted(unsupported)}")
    summary = []
    pulse_bands = []
    for rig in rigs:
        if rig == "dregon":
            manifest = root / "data/dregon/manifest.json"
            require(sha(manifest) == DREGON_MANIFEST_SHA, "uncorrected DREGON manifest")
        elif rig == "avq":
            manifest = root.parent / "hns-stationary-rig-20261128/data/manifest.json"
        else:
            manifest = root.parent / "hns-stationary-all" / "data" / rig / "manifest.json"
        manifest_sha = sha(manifest)
        rows = rjson(manifest)
        train = [r["id"] for r in rows if r["split"] == "fit"]
        test = [r for r in rows if r["split"] == "test"]
        pulse = pulse_fit_bands(root, rig)
        pulse_bands.extend(pulse)
        train_sha = pulse[0]["train_support_sha256"]
        require(
            all(p["train_support_sha256"] == train_sha for p in pulse),
            f"pulse support mismatch: {rig}",
        )
        gp_sha = gp_arc_sha = None
        for m in methods:
            d = root / "fits" / m / rig
            fitfile = d / "fit.json"
            fit = rjson(fitfile)
            fit_receipt_sha = sha(fitfile)
            require(
                fit["staged_manifest_sha256"] == manifest_sha
                and fit["rig"] == rig
                and fit["method"] == m
                and [r["id"] for r in fit["train_supports"]] == train
                and fit["seed"] == 0,
                fitfile,
            )
            train_sha = train_sha or fit["train_support_sha256"]
            require(
                fit["train_support_sha256"] == train_sha,
                f"unequal train support digests: {rig}/{m}",
            )
            fitted = fit["status"] == "trained"
            require(fitted or fit["status"] == "inapplicable" and bool(fit["reason"]), fitfile)
            if fitted:
                state = Path(fit["fit_state_gpfs"])
                require(sha(state) == fit["fit_state_sha256"], state)
                geometry = rjson(d / "geometry.json")
                geom_npz = d / "geometry.npz"
                require(sha(geom_npz) == geometry["geometry_npz_sha256"], geom_npz)
                with np.load(geom_npz, allow_pickle=False) as z:
                    require(set(z) == set(geometry["arrays"]), geom_npz)
                    for key, desc in geometry["arrays"].items():
                        require(
                            list(z[key].shape) == desc["shape"] and np.isfinite(z[key]).all(),
                            (geom_npz, key),
                        )
                if m.startswith("lee2026_gp"):
                    gp_sha = gp_sha or fit["fit_state_sha256"]
                    require(fit["fit_state_sha256"] == gp_sha, f"unshared Lee model: {fitfile}")
                    archive = state.with_name(fit["portable_archive"]["file"])
                    gp_arc_sha = gp_arc_sha or fit["portable_archive"]["sha256"]
                    require(
                        sha(archive) == gp_arc_sha == fit["portable_archive"]["sha256"], archive
                    )
                    with tarfile.open(archive, "r:gz") as tf:
                        require(tf.getnames() == ["state.pt"], archive)
                        require(
                            hashlib.file_digest(
                                cast(tarfile.ExFileObject, tf.extractfile("state.pt")), "sha256"
                            ).hexdigest()
                            == gp_sha,
                            archive,
                        )
            else:
                require(fit["fit_state_sha256"] is None, fitfile)
            pred, unavailable = [], []
            for row in test:
                i = row["id"]
                rp = root / "pred_receipts" / m / rig / f"{i}.json"
                r = rjson(rp)
                target = r["target"]
                require(
                    r["id"] == i
                    and target["id"] == i
                    and r["method"] == m
                    and r["rig"] == rig
                    and r["staged_manifest_sha256"] == manifest_sha
                    and r["train_support_sha256"] == train_sha
                    and r["fit_sha256"] == fit["fit_state_sha256"]
                    and r["fit_receipt_sha256"] == fit_receipt_sha,
                    rp,
                )
                require(
                    (
                        target["dataset"],
                        target["role"],
                        target["key"],
                        target["sr"],
                        target["split"],
                    )
                    == (row["dataset"], row["role"], row["key"], row["sr"], "test"),
                    rp,
                )
                src = manifest.parent / row["file"]
                require(sha(src) == target["staged_file_sha256"], src)
                with np.load(src, allow_pickle=False) as z:
                    a = np.ascontiguousarray(z["audio"])
                    require(
                        list(a.shape) == target["shape"]
                        and hashlib.sha256(a).hexdigest() == target["pcm_sha256"],
                        src,
                    )
                    require(
                        hashlib.sha256(np.ascontiguousarray(z["rates"])).hexdigest()
                        == target["rates_sha256"],
                        src,
                    )
                pp = root / "pred" / m / rig / f"{i}.npy"
                if r["status"] == "rendered":
                    require(fitted and str(pp) == r["path"] and sha(pp) == r["npy_sha256"], pp)
                    y = np.load(pp, allow_pickle=False, mmap_mode="r")
                    require(
                        y.dtype == np.float32 and y.shape == a.shape and np.isfinite(y).all(), pp
                    )
                    require(hashlib.sha256(y).hexdigest() == r["pcm_sha256"], pp)
                    pred.append(i)
                else:
                    require(
                        r["status"] == "inapplicable" and bool(r["reason"]) and not pp.exists(), rp
                    )
                    unavailable.append({"id": i, "reason": r["reason"]})
            summary.append(
                dict(
                    rig=rig,
                    method=m,
                    fit_status=fit["status"],
                    fit_sha256=fit["fit_state_sha256"],
                    fit_receipt_sha256=fit_receipt_sha,
                    interpretation=interpretation(fit),
                    source_overlay_sha256=fit["source_overlay_sha256"],
                    manifest_sha256=manifest_sha,
                    train_supports=train,
                    train_support_sha256=train_sha,
                    rendered=pred,
                    unavailable=unavailable,
                    geometry_tier=fit.get("geometry_eligibility"),
                    source_native_sr=fit["source_native_sr"],
                    fit_pcm_work_sr=fit["fit_pcm_work_sr"],
                    analysis_band_hz=fit["analysis_band_hz"],
                    blades=fit["blades"],
                    compute_device=fit.get("fit_device", "cpu") if fitted else None,
                    lee_frame_s=fit.get("selected_frame_s"),
                    lee_harmonic_orders=fit.get("n_harmonics"),
                )
            )
    counts = Counter()
    for row in summary:
        m = row["method"]
        counts[m, "trained_rigs"] += row["fit_status"] == "trained"
        counts[m, "predicted"] += len(row["rendered"])
        counts[m, "inapplicable"] += len(row["unavailable"])
    return dict(
        schema="stcmp-classic-verify/1",
        synthetic_predictions_unpublished=True,
        totals={m: {s: n for (k, s), n in counts.items() if k == m} for m in methods},
        pulse_fit_band_interpretation=pulse_bands,
        cells=summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    ap = sub.add_parser("fit", help=fit.__doc__, description=fit.__doc__)
    ap.add_argument("--rig", required=True)
    ap.add_argument("--family", choices=FAMILIES, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--gpfs", type=Path, required=True)
    ap.add_argument("--publish-root", type=Path, required=True)
    ap.add_argument("--source-sha", required=True)
    ap = sub.add_parser("atlas-probe", help=atlas_probe.__doc__, description=atlas_probe.__doc__)
    ap.add_argument("--gpfs", type=Path, required=True)
    ap.add_argument("--publish-root", type=Path, required=True)
    ap.add_argument("rigs", nargs="+")
    ap = sub.add_parser("verify", help=verify.__doc__, description=verify.__doc__)
    ap.add_argument("--gpfs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rigs", choices=RIGS, nargs="+", default=RIGS)
    ap.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    a = parser.parse_args()
    if a.cmd == "fit":
        fit(a)
    elif a.cmd == "atlas-probe":
        atlas_probe(a.gpfs, a.publish_root, a.rigs)
    else:
        x = verify(a.gpfs, a.rigs, a.methods)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")
        print(json.dumps(x["totals"], indent=2), flush=True)


if __name__ == "__main__":
    main()
