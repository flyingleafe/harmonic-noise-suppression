#!/usr/bin/env python3
"""One native DDSP-Piano checkpoint per stationary rig, with speed-only test replay.

Subcommands: fit, requests, render, package (the job-node pipeline; runs in the TF 2.14 venv) and
verify (former stcmp_piano_verify.py: check every published fit bundle and prediction receipt in R2
against GPFS; positional rigs, default all). The Isambard FIT-only relay path is retired.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import re
import tarfile
import time
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
from typing import IO, cast

import numpy as np

from experiments.generator_paper.neural_run import load_json, sha256, write_json
from experiments.generator_paper.piano_baseline import (
    DDSP_VERSION,
    UPSTREAM_COMMIT,
    PianoSettings,
    fit_piano,
    load_piano,
)

METHOD = "renault2023_piano"
VERSION = f"stationary/1;ddsp-piano/{UPSTREAM_COMMIT};ddsp/{DDSP_VERSION}"
SR = 16_000
FRAME_RATE = 250
HOP = SR // FRAME_RATE
DEFAULT_FRAMES = 3 * FRAME_RATE
SEED = 0

# verify: published GPFS roots; per rig (staged data dir, native segment frames, voices, held-outs).
B = Path("/gpfs/scratch/acw592/hns-stationary-comparison")
C = Path("/gpfs/scratch/acw592/hns-stationary-all/data")
EXPECTED_SOURCE = "1a4aecffc43f30de5c94728eb366b0bff2ca7bb086062220982068cfba01608d"
RIGS = {
    "f450": (C / "f450", 624, 4, 4),
    "f330": (C / "f330", 250, 4, 3),
    "agh": (C / "agh", 750, 4, 2),
    "kuleuven": (C / "kuleuven", 130, 4, 5),
    "maverick": (C / "maverick", 650, 4, 1),
    "salford": (C / "salford", 500, 4, 1),
    "3dr_iris": (C / "3dr_iris", 500, 4, 1),
    "nss": (C / "nss", 750, 1, 2),
    "avq": (Path("/gpfs/scratch/acw592/hns-stationary-rig-20261128/data"), 750, 4, 3),
    "dregon": (B / "data/dregon", 750, 4, 1),
    "agh_motor4": (C / "agh_motor4", 750, 1, 5),
}


def digest_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def manifest_rows(path: Path, rig: str) -> list[dict]:
    rows = cast(list[dict], load_json(path))  # manifest JSON is a list; load_json is typed dict
    ids, files = set(), set()
    spans = {}
    for row in rows:
        ident, file = row["id"], row["file"]
        if (
            row["rig"].lower() != rig
            or row["split"] not in {"fit", "test"}
            or not re.fullmatch(r"[\w.-]+", ident)
            or ident in {".", ".."}
            or ident in ids
            or Path(file).name != file
            or not file.endswith(".npz")
            or file in files
        ):
            raise ValueError(f"Invalid or duplicate {rig} support: {ident!r}, {file!r}")
        ids.add(ident)
        files.add(file)
        label = (row["dataset"], row.get("parent_version"), row["key"], row["role"])
        start, end = row["start_s"], row["end_s"]
        if not np.isfinite([start, end]).all() or start >= end:
            raise ValueError(f"Invalid source span: {ident}")
        spans.setdefault(label, []).append((start, end, ident))
    for records in spans.values():
        for left, right in zip(sorted(records), sorted(records)[1:]):
            if right[0] < left[1] - 1e-9:
                raise ValueError(f"Overlapping frozen supports: {left[2]} / {right[2]}")
    expected = {"fit", "test"}
    if {r["split"] for r in rows} != expected:
        raise ValueError(f"Expected exactly {sorted(expected)} splits in {path}")
    return rows


def support(root: Path, row: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    path = root / row["file"]
    archive_sha = sha256(path)
    # Rare-rig manifests use audio_sha256 for the archive; pcm_sha256 is the array digest.
    expected_archive = row.get("npz_sha256", row.get("audio_sha256"))
    if expected_archive is not None and archive_sha != expected_archive:
        raise ValueError(f"Archive checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        audio, rates, times, sr = data["audio"], data["rates"], data["times_s"], int(data["sr"])
    mics = next(
        (
            row[key]
            for key in ("mics", "channel_indices", "original_channels", "mic_ids")
            if key in row
        ),
        None,
    )
    n_mics, n_voices = row["n_channels"], row["n_rotors"]
    if (
        sr != SR
        or row.get("sr", sr) != sr
        or audio.ndim != 2
        or audio.shape[0] != n_mics
        or audio.dtype.kind != "f"
        or not np.isfinite(audio).all()
        or audio.shape[-1] == 0
        or mics is None
        or len(mics) != n_mics
        or len(set(mics)) != n_mics
    ):
        raise ValueError(f"Invalid native audio or channel identity: {path}, {mics!r}")
    n_samples = audio.shape[-1]
    if (
        row.get("n_samples", n_samples) != n_samples
        or abs(round((row["end_s"] - row["start_s"]) * sr) - n_samples) > 1
    ):
        raise ValueError(f"Staged sample count disagrees with declared support: {path}")
    if (
        times.ndim != 1
        or times.size < 1
        or rates.shape != (n_voices, times.size)
        or not np.isfinite(rates).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(f"Invalid shaft-rate clock: {path}")
    # These two archived manifests digest PCM and rates separately rather than
    # hashing the whole NPZ. Check their immutable clocks as well.
    if row["rig"] == "AVQ":
        expected_times = np.arange(row["total_centers"], dtype=np.float64) + 0.5
        if row["end_s"] - row["start_s"] != len(expected_times) or not np.array_equal(
            times, expected_times
        ):
            raise ValueError(f"Unexpected frozen AVQ center grid: {path}")
    if row["rig"] == "dregon":
        expected_times = {"fit": [0, 2.5, 7.5, 10], "test": [0, 1.5, 6.5, 8]}[row["split"]]
        if not np.array_equal(times, expected_times):
            raise ValueError(f"Unexpected corrected DREGON knot grid: {path}")
    pcm_sha = digest_array(audio)
    rates_sha = digest_array(rates)
    if row.get("pcm_sha256", pcm_sha) != pcm_sha or row.get("rates_sha256", rates_sha) != rates_sha:
        raise ValueError(f"Staged array checksum mismatch: {path}")
    t = np.arange(n_samples, dtype=np.float64) / sr
    tracks = np.stack([np.interp(t, times, values) for values in rates])
    receipt = {
        **{key: row[key] for key in ("id", "key", "role", "split", "dataset", "start_s", "end_s")},
        "source": row["dataset"],
        "parent_version": row.get("parent_version"),
        "source_archive": row["file"],
        "source_archive_sha256": archive_sha,
        "sample_rate": sr,
        "sr": sr,
        "n_samples": n_samples,
        "mics": mics,
        "n_mics": n_mics,
        "n_observed_voices": n_voices,
        "pcm_sha256": pcm_sha,
        "rates_sha256": rates_sha,
        "times_s_sha256": digest_array(times),
        "trajectory_sha256": digest_array(tracks),
        "rate_range_rev_s": [float(rates.min()), float(rates.max())],
        "rate_observations": times.size,
        "rate_time_bounds_s": [float(times[0]), float(times[-1])],
        "rate_provenance": next(
            (
                row[key]
                for key in (
                    "rate_time_model",
                    "rates_reference",
                    "rate_model",
                    "anonymous_track_order",
                    "rate_observation",
                )
                if key in row
            ),
            None,
        ),
    }
    return audio, tracks, receipt


def metadata(rig: str) -> dict:
    return {"method": METHOD, "method_version": VERSION, "rig": rig, "seed": SEED}


def fit(args: argparse.Namespace) -> None:
    manifest = args.manifest
    manifest_sha = sha256(manifest)
    rows = [row for row in manifest_rows(manifest, args.rig) if row["split"] == "fit"]
    clips, receipts = [], []
    mics, n_voices = None, None
    not_fit = None
    for row in rows:
        audio, tracks, receipt = support(manifest.parent, row)
        receipts.append(receipt)
        if mics is None:
            mics, n_voices = receipt["mics"], tracks.shape[0]
        if set(receipt["mics"]) != set(mics) or tracks.shape[0] != n_voices:
            not_fit = "fit cohorts differ in environment IDs or observed voice count"
        elif np.any(tracks <= 0):
            not_fit = "staged shaft observations are not all positive under the native sustained-pitch adapter"
        else:
            if receipt["mics"] != mics:
                audio = audio[[receipt["mics"].index(mic) for mic in mics]]
            clips.append(
                SimpleNamespace(
                    key=row["id"],
                    audio=audio,
                    rps=tracks,
                    sr=SR,
                    start_s=row["start_s"],
                    recording_id=row["key"],
                    regime="pooled",
                    provenance={
                        "fit_regime": "pooled",
                        "split": "fit",
                        "dataset_pin": row.get("parent_version"),
                        "label_key": receipt["rate_provenance"],
                    },
                )
            )
    # Use one native fixed batch shape per rig; pick the longest aligned duration
    # up to the paper's 3 s for which *every* actual fit support contributes.
    # Even frames keep 50%-overlap starts aligned on the audio and control grids.
    segment_frames = min(DEFAULT_FRAMES, min(r["n_samples"] for r in receipts) // HOP) // 2 * 2
    if segment_frames < 2:
        not_fit = (
            "at least one immutable fit support cannot hold a two-frame native half-overlap crop"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "stationary-generator-piano-fit/1",
        **metadata(args.rig),
        "source_overlay_sha256": args.source_sha,
        "manifest_sha256": manifest_sha,
        "supports": receipts,
        "mic_environment_order": mics,
        "n_observed_voices": n_voices,
        "conditioning": "unchanged staged row order; no rotor identity, phase, or target-audio alignment inferred",
        "audio_target": "staged digital full scale only, as supplied; nothing read from test archives",
        "interpolation": "piecewise linear supplied rev/s at audio clock with endpoint hold; native 4 ms stride",
        "segmentation": "largest even-frame duration <= 3 s fitting every immutable support, native full crops at 50% overlap; no joins/padding",
        "observation_basis": {
            "nss": "one aggregate BPF/3 effective track, not separate shafts",
            "agh_motor4": "one observed active motor-4 shaft only",
        }.get(args.rig, "all staged observed shaft tracks, in supplied order"),
        "smoke": args.smoke,
    }
    if not_fit is not None:
        if args.smoke:
            raise ValueError(f"Smoke fixture cannot fit: {not_fit}")
        result.update(status="inapplicable", reason=not_fit, fit_sha256=None)
        for receipt in receipts:
            receipt.update(
                status="inapplicable", reason=not_fit, fit_sha256=None, **metadata(args.rig)
            )
    else:
        assert mics is not None and n_voices is not None  # rows nonempty: min() above succeeded
        state = args.out / "state.json"
        settings = (
            PianoSettings(epochs=(1, 1, 1), steps_per_epoch=1) if args.smoke else PianoSettings()
        )
        started = time.monotonic()
        report = fit_piano(
            clips,
            state,
            seed=SEED,
            device=args.device,
            upstream=args.upstream,
            settings=settings,
            n_voices=n_voices,
            segment_frames=segment_frames,
        )
        expected_updates = [n * settings.steps_per_epoch for n in settings.epochs]
        if (
            report["status"] != "completed"
            or report["production_settings"] == args.smoke
            or [p["updates"] for p in report["phases"]] != expected_updates
        ):
            raise ValueError("Native Piano fit did not complete the requested phase budgets")
        state_sha = sha256(state)
        result.update(
            status="completed",
            reason=None,
            fit_sha256=state_sha,
            state=state.name,
            native_artifacts=report["artifacts"],
            pipeline=report["pipeline"],
            optimizer_updates=expected_updates,
            seconds=time.monotonic() - started,
        )
        for receipt, cal in zip(receipts, report["calibration"], strict=True):
            segment_count = cal["segments_per_mic"]
            receipt.update(
                status="trained",
                reason=None,
                **metadata(args.rig),
                fit_sha256=state_sha,
                segments_per_mic=segment_count,
                mono_segments=segment_count * len(mics),
                native_tail_samples=receipt["n_samples"]
                - report["pipeline"]["segment_samples"]
                - (segment_count - 1) * report["pipeline"]["segment_hop_samples"],
            )
    write_json(args.out / "fit.json", result)
    print(
        f"{args.rig}: {result['status']}; voices={n_voices}; native crop={segment_frames} frames",
        flush=True,
    )


def frozen_fit(args: argparse.Namespace) -> dict:
    record = load_json(args.fit / "fit.json")
    if (
        record["method_version"] != VERSION
        or record["rig"] != args.rig
        or record["smoke"] != args.smoke
        or record["source_overlay_sha256"] != args.source_sha
        or (hasattr(args, "manifest") and record["manifest_sha256"] != sha256(args.manifest))
    ):
        raise ValueError("Stationary request, source and cached fit protocol differ")
    return record


def requests(args: argparse.Namespace) -> None:
    manifest = args.manifest
    record = frozen_fit(args)
    rows = [row for row in manifest_rows(manifest, args.rig) if row["split"] == "test"]
    args.out.mkdir(parents=True, exist_ok=True)
    receipts = []
    for row in rows:
        _, tracks, receipt = support(manifest.parent, row)
        trained_mics = record["mic_environment_order"]
        reason = record["reason"]
        if record["status"] == "completed":
            if tracks.shape[0] != record["n_observed_voices"]:
                reason = "test observation polyphony differs from native checkpoint"
            elif set(receipt["mics"]) != set(trained_mics):
                reason = "test microphone IDs differ from trained environments"
            elif np.any(tracks <= 0):
                reason = "test shaft observations are not all positive under the native sustained-pitch adapter"
        if reason is None:
            path = args.out / f"{row['id']}.npy"
            np.save(path, tracks, allow_pickle=False)
            receipt.update(
                trajectory_file=path.name,
                trajectory_file_sha256=sha256(path),
                environment_order=[trained_mics.index(mic) for mic in receipt["mics"]],
            )
        receipts.append(
            {
                **receipt,
                **metadata(args.rig),
                "fit_sha256": record["fit_sha256"],
                "source_overlay_sha256": record["source_overlay_sha256"],
                "manifest_sha256": record["manifest_sha256"],
                "status": "ready" if reason is None else "inapplicable",
                "reason": reason,
            }
        )
    write_json(args.out / "requests.json", receipts)


def render(args: argparse.Namespace) -> None:
    record = frozen_fit(args)
    tasks = load_json(args.requests / "requests.json")
    model = None
    if record["status"] == "completed":
        state = args.fit / record["state"]
        if sha256(state) != record["fit_sha256"]:
            raise ValueError(f"Frozen native state hash mismatch: {state}")
        # Restores native TF shards with assert_consumed(), after relo to the
        # portable fit directory. The replay process receives no reference PCM.
        model = load_piano(state, device=args.device, upstream=args.upstream)
        args.out.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        if task["split"] != "test" or any(
            task[k] != record[k]
            for k in (
                "method_version",
                "rig",
                "fit_sha256",
                "manifest_sha256",
                "source_overlay_sha256",
            )
        ):
            raise ValueError("Request does not match loaded state")
        receipt = {
            k: v for k, v in task.items() if k not in ("trajectory_file", "trajectory_file_sha256")
        }
        if task["status"] == "ready":
            path = args.requests / task["trajectory_file"]
            if sha256(path) != task["trajectory_file_sha256"]:
                raise ValueError(f"Frozen test trajectory hash mismatch: {path}")
            rps = np.load(path, allow_pickle=False)
            draw = hashlib.sha256(f"{SEED}/{args.rig}/{task['id']}".encode()).digest()
            entropy = int.from_bytes(draw[:8], "little")
            assert model is not None  # ready tasks match a completed, loaded state
            pcm = model.render(rps, sr=task["sr"], rng=np.random.default_rng(entropy))
            order = task["environment_order"]
            if order != list(range(len(order))):
                pcm = pcm[order]
            if (
                pcm.shape != (task["n_mics"], task["n_samples"])
                or pcm.dtype != np.float32
                or not np.isfinite(pcm).all()
                or not np.any(pcm)
            ):
                raise ValueError(
                    f"Invalid native Piano replay shape/dtype/content for {task['id']}"
                )
            path = args.out / f"{task['id']}.npy"
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.save(stream, pcm, allow_pickle=False)
            tmp.replace(path)
            receipt.update(
                status="completed",
                prediction_file=path.name,
                prediction_sha256=sha256(path),
                prediction_pcm_sha256=digest_array(pcm),
                render_seed=entropy,
                render_source_overlay_sha256=args.source_sha,
                level_adjustment=False,
                test_audio_access=False,
                loaded_native_checkpoint=True,
            )
        write_json(args.receipts / f"{task['id']}.json", receipt)
        print(f"{args.rig}/{task['id']}: {receipt['status']}", flush=True)


def package(args: argparse.Namespace) -> None:
    record = frozen_fit(args)
    rig = args.rig
    fit_dir = args.out / "fits" / METHOD / rig
    receipt_dir = args.out / "pred_receipts" / METHOD / rig
    fit_dir.mkdir(parents=True, exist_ok=True)
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt_hashes = {}
    for row in manifest_rows(args.manifest, rig):
        if row["split"] != "test":
            continue
        name = f"{row['id']}.json"
        src = args.receipts / name
        receipt = load_json(src)
        if (
            receipt["id"] != row["id"]
            or receipt["split"] != "test"
            or any(
                receipt[k] != record[k]
                for k in (
                    "method_version",
                    "rig",
                    "fit_sha256",
                    "manifest_sha256",
                    "source_overlay_sha256",
                )
            )
        ):
            raise ValueError(f"Receipt does not belong to this evaluation: {src}")
        if receipt["status"] == "completed":
            pred = args.pred / f"{row['id']}.npy"
            if receipt["prediction_sha256"] != sha256(pred):
                raise ValueError(f"Native prediction checksum mismatch: {pred}")
        elif args.smoke or receipt["status"] != "inapplicable" or not receipt["reason"]:
            raise ValueError(f"Incomplete evaluation receipt: {src}")
        copyfile(src, receipt_dir / name)
        receipt_hashes[name] = sha256(src)
    record["prediction_receipts_sha256"] = receipt_hashes
    if record["status"] == "completed":
        members = {record["state"]: record["fit_sha256"], **record["native_artifacts"]}
        archive = fit_dir / "state.tgz"
        with (
            archive.open("wb") as stream,
            gzip.GzipFile(fileobj=stream, mtime=0) as compressed,
            tarfile.open(fileobj=compressed, mode="w|") as tar,
        ):
            for name, expected in sorted(members.items()):
                src = args.fit / name
                if sha256(src) != expected:
                    raise ValueError(f"Native state checksum mismatch: {src}")
                tar.add(src, arcname=name)
        archive_sha = sha256(archive)
        archive_name = f"state-{archive_sha}.tgz"
        archive.rename(fit_dir / archive_name)
        record["portable_state_archive"] = {
            "file": archive_name,
            "sha256": archive_sha,
            "members_sha256": members,
        }
    packages = fit_dir / "runtime-packages.txt"
    copyfile(args.fit / packages.name, packages)
    record["runtime_packages_sha256"] = sha256(packages)
    write_json(fit_dir / "fit.json", record)


def sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def check(condition: bool, case: str, aspect: str) -> None:
    if not condition:
        raise ValueError(f"{case}: invalid {aspect}")


def verify(selected: list[str]) -> None:
    """Verify all published Piano fit bundles and prediction receipts against GPFS."""
    import io
    import json

    from training.artifacts import mirror_store

    store, _ = mirror_store("stationary_generator_comparison")
    client = store._get_client()
    if client is None:
        raise RuntimeError("Private artifact store unavailable")

    def get(key: str) -> bytes:
        return client.get_object(Bucket=store.bucket, Key=f"{store._key_root()}/{key}")[
            "Body"
        ].read()

    n = 0
    for rig in selected:
        root, frames, voices, n_test = RIGS[rig]
        manifest = root / "manifest.json"
        rows = manifest_rows(manifest, rig)
        case = f"{METHOD}/{rig}"
        local_root = B / "fits" / case
        local = load_json(local_root / "fit.json")
        pub = json.loads(get(f"fits/{case}/fit.json"))
        check(all(pub[k] == v for k, v in local.items()), case, "R2/GPFS fit equivalence")
        check(local["source_overlay_sha256"] == EXPECTED_SOURCE, case, "fit source SHA")
        check(local["manifest_sha256"] == sha256(manifest), case, "manifest SHA")
        check(
            local["status"] == "completed" and not local["smoke"] and local["seed"] == 0,
            case,
            "production fit",
        )
        check(
            local["optimizer_updates"] == [2000, 1000, 3000]
            and local["pipeline"]["consumed_examples"] == 33000,
            case,
            "native optimization budget",
        )
        check(
            local["pipeline"]["segment_frames"] == frames and local["n_observed_voices"] == voices,
            case,
            "native framing/voice count",
        )
        check(
            [r["id"] for r in local["supports"]] == [r["id"] for r in rows if r["split"] == "fit"],
            case,
            "actual fit support identities",
        )
        arc = pub["portable_state_archive"]
        archive = get(f"fits/{case}/{arc['file']}")
        check(sha(archive) == arc["sha256"], case, "portable archive SHA")
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            members = {
                m.name: sha(cast(IO[bytes], tar.extractfile(m)).read()) for m in tar.getmembers()
            }
        check(
            members
            == arc["members_sha256"]
            == {"state.json": local["fit_sha256"], **local["native_artifacts"]},
            case,
            "portable state member SHAs",
        )
        check(
            all(sha256(local_root / name) == digest for name, digest in members.items()),
            case,
            "GPFS state member SHAs",
        )
        tests = [r for r in rows if r["split"] == "test"]
        check(len(tests) == n_test, case, "number of frozen held-outs")
        check(
            set(pub["prediction_receipts_sha256"]) == {f"{r['id']}.json" for r in tests},
            case,
            "exact portable receipt set",
        )
        for row in tests:
            ident = row["id"]
            file = f"{ident}.json"
            blob = get(f"pred_receipts/{case}/{file}")
            check(
                sha(blob) == pub["prediction_receipts_sha256"][file]
                and blob == (B / "pred_receipts" / case / file).read_bytes(),
                ident,
                "receipt SHA",
            )
            receipt = json.loads(blob)
            _, _, target = support(root, row)
            check(
                all(receipt[k] == v for k, v in target.items()),
                ident,
                "immutable target/clock binding",
            )
            path = B / "pred" / case / f"{ident}.npy"
            pcm = np.load(path, mmap_mode="r", allow_pickle=False)
            check(
                receipt["status"] == "completed"
                and receipt["fit_sha256"] == local["fit_sha256"]
                and sha256(path) == receipt["prediction_sha256"],
                ident,
                "native prediction SHA",
            )
            check(
                bool(
                    pcm.shape == (target["n_mics"], target["n_samples"])
                    and pcm.dtype == np.float32
                    and np.isfinite(pcm).all()
                    and np.any(pcm)
                ),
                ident,
                "private prediction shape/values",
            )
        n += len(tests)
        print(rig, frames, voices, len(tests), local["fit_sha256"], flush=True)
    print(
        f"Verified {len(selected)} native fit bundles and {n} GPFS predictions with portable receipts",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for command in (fit, requests, render, package):
        p = sub.add_parser(command.__name__)
        p.add_argument("--rig", required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--source-sha", required=True)
        p.add_argument("--smoke", action="store_true")
        if command is not render:
            p.add_argument("--manifest", type=Path, required=True)
        if command in (fit, render):
            p.add_argument("--upstream", type=Path, required=True)
            p.add_argument("--device", default="cuda")
        if command is not fit:
            p.add_argument("--fit", type=Path, required=True)
        if command is render:
            p.add_argument("--requests", type=Path, required=True)
            p.add_argument("--receipts", type=Path, required=True)
        elif command is package:
            p.add_argument("--pred", type=Path, required=True)
            p.add_argument("--receipts", type=Path, required=True)
        p.set_defaults(run=command)
    p = sub.add_parser("verify", help=verify.__doc__, description=verify.__doc__)
    p.add_argument("rigs", nargs="*", help="default: every rig in RIGS")
    p.set_defaults(run=lambda a: verify(a.rigs or list(RIGS)))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
