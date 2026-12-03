"""Prepare the generator-week deck's private slide assets from frozen inputs.

Usage: python prepare.py SUBCOMMAND [ARGS]. Outputs go to this deck's assets/ (private
media under assets/.cache/). Each subcommand's --help states its inputs, provenance rules,
working directory and host.

Subcommands:
  stationary            stationary-comparison spectrogram gallery (no PCM)
  listening             loudness-matched private listening copies of approved previews
  joint-metrics         common-band distance tables and SVGs from frozen scores
  joint-maps            classical MDS maps of fitted features
  predictor-clip        held-out rotor-speed example from published evaluator dumps
  d3set                 D3SET slide media (paper figure, flight excerpt, BPF plot)
  constant-setups       cropped recording-setup figures
  constant-avq-extract  AVQ full-run spectra from the PCM (uni-cpu)
  constant-avq-witness  AVQ local second-harmonic evidence from the PCM (uni-cpu)
  constant-avq-plot     AVQ evidence figure (local)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import inspect
import json
import math
import os
import re
import subprocess
import sys
import wave
from collections import Counter
from hashlib import file_digest
from html import escape
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ASSETS = HERE / "assets"
CACHE = ASSETS / ".cache"


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


STATIONARY = ROOT / "results/stationary_generator_comparison/analysis"
FLIGHT_ANALYSIS = ROOT / "results/freeflight_generator_comparison/analysis"
MD2 = ROOT / "results/noise_generator_paper/active/neural_extension_evidence.json"
# Code that produced the frozen R2 DREGON replay TSV (now `scripts/stcmp_flight.py replay-dregon`).
DREGON_REPLAY_SOURCE = dict(
    path="writing/slides/2026-11-28_generator-week/replay_joint_dregon.py",
    sha256="fd706532a52042aba38fa91e93a66386f61a6cf241dd2076312b0422d88d6b0a",
)

METHOD = {
    "ours_matched": "Proposed",
    "yang2025": "Yang",
    "yang2025_phase": "Yang carry",
    "lee2026_gp": "GP white",
    "lee2026_gp_colored": "GP colour",
    "doerfler2026_eone": "EONE",
    "doerfler2026_ptr": "PTR",
    "doerfler2026_hpn": "HPN",
    "renault2023_piano": "Piano",
}
ORDER = tuple(METHOD)
MD2_METHOD = {f"{m}_regimes": m for m in ORDER if m != "ours_matched"} | {
    "stochastic": "ours_matched"
}
MD2_REPLAY_ARMS = {*MD2_METHOD, "stochastic_coherent"}
MD2_HISTORICAL_ARMS = MD2_REPLAY_ARMS | (METHOD.keys() - {"ours_matched"})
STILL = {
    "avq": ("AVQ · IRIS", "AVQ"),
    "f450": ("DroneAudioSet · F450", "DroneAudioSet"),
    "f330": ("DroneAudioSet · F330", "DroneAudioSet"),
    "agh": ("SP Cup · AGH", "Signal Processing Cup"),
    "agh_motor4": ("SP Cup · AGH motor 4", "Signal Processing Cup"),
    "maverick": ("SP Cup · Maverick", "Signal Processing Cup"),
    "nss": ("SP Cup · NSS", "Signal Processing Cup"),
    "kuleuven": ("KU Leuven", "KU Leuven"),
    "dregon": ("DREGON · stand", "DREGON"),
    "salford": ("Salford · steady hover", "Salford"),
    "3dr_iris": ("Acoustic Sensing · IRIS", "Acoustic Sensing"),
}
FLIGHT = {
    "md2": ("MD2 · held-out flight", "MD2"),
    "m100_nov": ("M100 · 2 stereo flights", "November M100"),
    "dregon_flight": ("DREGON · flight", "DREGON"),
    "d3set": ("D3SET · flight", "D3SET"),
}
SETUP = STILL | FLIGHT
SETUP_ROWS = tuple((label, (rig,), rig in FLIGHT) for rig, (label, _) in SETUP.items())
DATASET_ROWS = (
    ("AVQ", ("avq",), False),
    ("DroneAudioSet", ("f450", "f330"), False),
    ("Signal Processing Cup", ("agh", "agh_motor4", "maverick", "nss"), False),
    ("KU Leuven", ("kuleuven",), False),
    ("DREGON · stand + flight", ("dregon", "dregon_flight"), False),
    ("Salford", ("salford",), False),
    ("Acoustic Sensing", ("3dr_iris",), False),
    ("MD2 · flight", ("md2",), True),
    ("November M100 · flight", ("m100_nov",), True),
    ("D3SET · flight", ("d3set",), True),
)


def tab(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def origin(path):
    return dict(
        path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        sha256=checksum(path),
    )


def sensitive(coverage):
    return coverage["sensitivity_only"].lower() == "true"


def add(
    rows,
    rig,
    method,
    clip,
    value,
    source,
    *,
    native_method=None,
    geometry="",
    sensitivity_only=False,
    start="",
    end="",
):
    if rig not in SETUP or method not in METHOD:
        raise ValueError((rig, method))
    if not 0 <= value < float("inf"):
        raise ValueError((rig, method, clip, value))
    d = rows.setdefault((rig, method), {})
    if clip in d:
        raise ValueError(f"Duplicate clip {(rig, method, clip)}")
    d[clip] = dict(
        lsd_db=value,
        source=source,
        native_method=native_method or method,
        geometry=geometry,
        sensitivity_only=sensitivity_only,
        start_s=start,
        end_s=end,
    )


def collect(flight_paths):
    rows, sources = {}, {}
    path = STATIONARY / "by_clip.tsv"
    sources["stationary"] = origin(path)
    coverage_path = STATIONARY / "coverage.tsv"
    sources["stationary_coverage"] = origin(coverage_path)
    ledger = {
        (r["rig"], r["method"]): r
        for r in tab(coverage_path)
        if r["rig"] in STILL and r["method"] in METHOD
    }
    for r in tab(path):
        rig, m = r["rig"], r["method"]
        if rig in STILL and m in METHOD:
            coverage = ledger[rig, m]
            add(
                rows,
                rig,
                m,
                r["id"],
                float(r["common3600_lsd_db"]),
                "stationary",
                geometry=coverage["geometry_tier"],
                sensitivity_only=sensitive(coverage),
                start=r["start_s"],
                end=r["end_s"],
            )
    md2 = {}
    for rig, paths in flight_paths.items():
        for i, path in enumerate(paths):
            source = f"{rig}[{i}]"
            allowed = MD2_REPLAY_ARMS if rig == "md2" else METHOD
            records = [r for r in tab(path) if r["method"] in allowed]
            if not records:
                continue
            sources[source] = origin(path)
            for r in records:
                native = r["method"]
                if rig == "md2":
                    values = md2.setdefault(native, {})
                    key = r["id"]
                    if key in values:
                        raise ValueError(f"Duplicate MD2 replay clip: {native}/{key}")
                    values[key] = r
                    method = MD2_METHOD.get(native)
                else:
                    method = native
                if method in ORDER:
                    add(
                        rows,
                        rig,
                        method,
                        r["id"],
                        float(r["common3600_lsd_db"]),
                        source,
                        native_method=native,
                        start=r.get("start_s", ""),
                        end=r.get("end_s", ""),
                    )
    if "md2" in flight_paths:
        if md2.keys() != MD2_REPLAY_ARMS:
            raise ValueError(
                f"MD2 replay arms differ: missing={MD2_REPLAY_ARMS - md2.keys()}, extra={md2.keys() - MD2_REPLAY_ARMS}"
            )
        clips = {frozenset(v) for v in md2.values()}
        if len(clips) != 1 or len(next(iter(clips))) != 26:
            raise ValueError("MD2 input must contain the same 26 windows for all ten replay arms")
    return rows, sources, ledger, md2


def add_local_flight(rows, sources, exclusions, rig, archive, *, prefix=""):
    # The spreadsheet may lag a just-published per-method score receipt.
    identity, score_ids = {}, {}
    archive_dir = FLIGHT_ANALYSIS.parent / archive
    geometry = {}
    for p in sorted(archive_dir.rglob("fit.json")):
        fit = json.loads(p.read_text())
        method = fit.get("method", p.parent.name)
        tier = fit.get("geometry_eligibility") or fit.get("geometry_tier") or ""
        flagged = str(fit.get("sensitivity_only", False)).lower() == "true" or tier.startswith(
            "sensitivity_"
        )
        if method not in ORDER or not (tier or flagged):
            continue
        source = p.relative_to(FLIGHT_ANALYSIS.parent).as_posix()
        sources[source] = meta = origin(p)
        digest = fit.get("fit_state_sha256") or fit.get("state_sha256") or meta["sha256"]
        key = (method, digest)
        if geometry.setdefault(key, (tier, flagged)) != (tier, flagged):
            raise ValueError(f"Flight fit geometry receipts disagree: {archive}/{method}")
    methods_with_geometry = {m for m, _ in geometry}
    snapshot = FLIGHT_ANALYSIS / f"{archive}.tsv"
    receipts = tuple(sorted(archive_dir.rglob("metrics.json")))
    inputs = [(p, json.loads(p.read_text())) for p in receipts]
    if snapshot.is_file():
        inputs.append((snapshot, tab(snapshot)))
    for path, records in inputs:
        records = [r for r in records if r["method"] in METHOD]
        if not records:
            continue
        source = path.relative_to(FLIGHT_ANALYSIS.parent).as_posix()
        sources[source] = origin(path)
        for r in records:
            method, clip = r["method"], prefix + r["id"]
            if r.get("reason") and not r.get("lsd_db"):
                exclusions[f"{archive}/{method}/{clip}"] = dict(reason=r["reason"], source=source)
                continue
            if "band_hz" in r and r["band_hz"] != [125, 3600]:
                raise ValueError(f"Expected the common score band: {archive}/{method}/{clip}")
            start, end = float(r["start_s"]), float(r["end_s"])
            binding = (r["source_pcm_sha256"], r["rates_sha256"], start, end)
            if not all(binding[:2]) or identity.setdefault(clip, binding) != binding:
                raise ValueError(
                    f"Flight reference or speed data differ across methods: {archive}/{clip}"
                )
            value = float(r["lsd_db"])
            score = (value, r["fit_sha256"], r["generated_pcm_sha256"])
            key = (method, clip)
            if key in score_ids:
                if score_ids[key] != score:
                    raise ValueError(f"Flight score receipts disagree: {archive}/{method}/{clip}")
                continue
            score_ids[key] = score
            geom_key = (method, r["fit_sha256"])
            if method in methods_with_geometry and geom_key not in geometry:
                raise ValueError(
                    f"Flight score has no matching geometry receipt: {archive}/{method}/{clip}"
                )
            tier, flagged = geometry.get(geom_key, ("", False))
            add(
                rows,
                rig,
                method,
                clip,
                value,
                source,
                geometry=tier,
                sensitivity_only=flagged,
                start=start,
                end=end,
            )


def summarize(rows, support, method):
    by_ds = {}
    for rig, ids in support.items():
        values = [rows[rig, method][clip]["lsd_db"] for clip in ids]
        if values:
            by_ds.setdefault(SETUP[rig][1], []).extend(values)
    pool = [v for values in by_ds.values() for v in values]
    return dict(
        micro=mean(pool) if pool else None,
        macro=mean(map(mean, by_ds.values())) if pool else None,
        n_clips=len(pool),
        n_datasets=len(by_ds),
        n_setups=sum(bool(v) for v in support.values()),
    )


def svg_doc(width, height, parts):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">\n'
        f'<rect width="{width}" height="{height}" fill="white"/>\n'
        f'<g font-family="DejaVu Sans, Arial, sans-serif" fill="#162940">\n'
        + "\n".join(parts)
        + "\n</g></svg>\n"
    )


def txt(x, y, text, *, size=21, weight=400, anchor="start", colour="#162940"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{colour}" '
        f'text-anchor="{anchor}">{escape(text)}</text>'
    )


def rect(x, y, w, h, colour):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{colour}"/>'


def shade(value):
    if value < 3:
        return "#d4eae6"
    if value < 5:
        return "#e7f2ee"
    if value < 8:
        return "#faf3e3"
    return "#f8e5d4"


def matrix(rows, groups, *, summaries=()):
    parts = [
        txt(12, 25, "Dataset" if summaries else "Recording setup", weight=700, size=20),
        txt(303, 25, "Clips", size=18, anchor="end"),
    ]
    for i, m in enumerate(ORDER):
        label = METHOD[m].split(" ", maxsplit=1)
        x = 354 + 95 * i
        parts += [
            txt(x, 22 if len(label) > 1 else 32, label[0], size=17, weight=700, anchor="middle")
        ]
        if len(label) > 1:
            parts += [txt(x, 42, label[1], size=17, weight=700, anchor="middle")]
    for i, (label, rigs, flight) in enumerate(groups):
        y = 72 + 31 * i + (12 if flight else 0)
        if flight and not groups[i - 1][2]:
            parts += [rect(8, y - 35, 1154, 2, "#8199a5")]
        n = sum(
            len({clip for m in ORDER for clip in rows.get((r, m), {})})
            or {"md2": 26, "dregon_flight": 5, "d3set": 2}.get(r, 0)
            for r in rigs
        )
        parts += [
            txt(12, y, label, weight=700 if flight else 400, size=19),
            txt(303, y, str(n) if n else "—", size=17, anchor="end", colour="#455974"),
        ]
        for k, m in enumerate(ORDER):
            x = 354 + 95 * k
            rr = [a for r in rigs for a in rows.get((r, m), {}).values()]
            if rr:
                value = mean(v["lsd_db"] for v in rr)
                cell = f"{value:.2f}" + ("*" if len(rr) < n else "")
                if any(v["sensitivity_only"] for v in rr):
                    cell += "†"
                parts += [
                    rect(x - 45, y - 21, 90, 29, shade(value)),
                    txt(x, y, cell, size=18, anchor="middle"),
                ]
            else:
                parts += [
                    rect(x - 45, y - 21, 90, 29, "#f0f2f5"),
                    txt(x, y, "—", size=18, anchor="middle", colour="#526276"),
                ]
    for i, (label, stats) in enumerate(summaries):
        y = 98 + 31 * (len(groups) + i)
        fill = "#e5f1ef" if i else "#edf1f5"
        parts += [rect(8, y - 21, 1154, 29, fill), txt(12, y, label, size=18, weight=700)]
        n = {a["n_clips"] for a in stats.values()}
        if len(n) == 1:
            parts += [txt(303, y, str(n.pop()), size=17, anchor="end", colour="#455974")]
        for k, m in enumerate(ORDER):
            a = stats.get(m)
            val = f"{a['micro']:.2f}/{a['macro']:.2f}" if a and a["n_clips"] else "—"
            parts += [txt(354 + 95 * k, y, val, size=13, weight=600, anchor="middle")]
    return svg_doc(1182, max(503, 72 + 31 * (len(groups) - 1) + 27), parts)


def comparisons(rows, strict_rigs):
    available = {
        m: (
            summarize(rows, {r: rows.get((r, m), {}) for r in STILL}, m),
            summarize(rows, {r: rows.get((r, m), {}) for r in FLIGHT}, m),
            summarize(rows, {r: rows.get((r, m), {}) for r in SETUP}, m),
        )
        for m in ORDER
    }
    # Compare all nine methods, even when a flight has fewer arms.
    exact = {}
    for r in (*strict_rigs, *FLIGHT):
        ids = [
            {clip for clip, row in rows.get((r, m), {}).items() if not row["sensitivity_only"]}
            for m in ORDER
        ]
        shared = set.intersection(*ids)
        if shared:
            exact[r] = sorted(shared)
    matched = {m: summarize(rows, exact, m) for m in ORDER}
    return available, matched, exact


def summary_chart(available, matched):
    headings = ("Constant-speed recordings", "Flight recordings", "All available", "Same clips")
    sub = ("Micro / macro", "Micro / macro", "Micro / macro", "Micro / macro")
    parts = [txt(12, 30, "Method", weight=700, size=23)]
    for i, (h, s) in enumerate(zip(headings, sub, strict=True)):
        x = 334 + 232 * i
        parts += [
            txt(x, 30, h, size=18 if i < 2 else 24, weight=700, anchor="middle"),
            txt(x, 56, s, size=17, anchor="middle", colour="#455974"),
        ]
    for i, (method, label) in enumerate(METHOD.items()):
        y = 87 + 37 * i
        parts += [txt(12, y, label, size=20, weight=700 if i == 0 else 400)]
        for j, a in enumerate((*available[method], matched.get(method))):
            x = 334 + 232 * j
            fill = "#e5f1ef" if j == 3 else ("#f1f4f8" if i % 2 == 0 else "#fafbfd")
            parts += [rect(x - 106, y - 23, 212, 35, fill)]
            if a and a["n_clips"]:
                value = f"{a['micro']:.2f} / {a['macro']:.2f}"
                n = f"{a['n_clips']}c / {a['n_datasets']}d"
                parts += [
                    txt(x, y - 4, value, size=18, anchor="middle"),
                    txt(x, y + 10, n, size=12, anchor="middle", colour="#455974"),
                ]
            else:
                parts += [txt(x, y, "—", size=18, anchor="middle", colour="#455974")]
    return svg_doc(1156, 450, parts)


def export_md2(path, replay):
    with path.open("w", encoding="utf-8", newline="") as f:
        fields = ("method", "id", "common3600_lsd_db", "draws", "max_wide_error_db")
        w = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(r for records in replay.values() for r in records.values())


def joint_metrics(args, parser):
    """Reduce frozen scores, not audio fits. Run from the repo with Python 3.11+.

    MD2: use the ten local replay shards when available, otherwise assets/md2-common-lsd.tsv.
    Repeat --flight RIG=TSV to supply other frozen inputs; all ten MD2 replay arms are required together.
    New flight scores use the verified common-band reductions in the flight comparison.
    """
    flight_paths = {}
    for item in args.flight:
        rig, sep, filename = item.partition("=")
        if not sep or not filename or rig not in ("md2", "dregon_flight"):
            parser.error(
                "--flight takes md2=TSV or dregon_flight=TSV; other flights use their score receipts"
            )
        flight_paths.setdefault(rig, []).append(Path(filename).resolve())
    md2_export = ASSETS / "md2-common-lsd.tsv"
    shards = [ROOT / "results/supervisor_md2_common" / f"{m}.tsv" for m in sorted(MD2_REPLAY_ARMS)]
    if all(p.is_file() for p in shards):
        flight_paths.setdefault("md2", shards)
    dregon_replay = ROOT / "results/generator_week_dregon_lsd/dregon-common-lsd.tsv"
    for rig, paths in (
        ("md2", (md2_export,)),
        ("dregon_flight", (ASSETS / "dregon-common-lsd.tsv", dregon_replay)),
    ):
        for path in paths:
            if path.is_file():
                flight_paths.setdefault(rig, [path])
                break
    rows, sources, ledger, md2 = collect(flight_paths)
    if md2 and md2_export not in flight_paths["md2"]:
        export_md2(md2_export, md2)
    for i, path in enumerate(flight_paths.get("dregon_flight", ())):
        if path == dregon_replay:
            sources[f"dregon_flight[{i}]"]["result_uri"] = (
                "r2://ml-data/artifacts/generator_week_dregon_lsd/dregon-common-lsd.tsv"
            )
            sources[f"dregon_flight[{i}]"]["replay_source"] = dict(DREGON_REPLAY_SOURCE)
    exclusions = {}
    add_local_flight(rows, sources, exclusions, "d3set", "d3set_25_oct", prefix="D3SET:")
    for session in ("FLY018", "FLY022"):
        add_local_flight(
            rows,
            sources,
            exclusions,
            "m100_nov",
            f"november_m100_{session.lower()}",
            prefix=f"{session}:",
        )
    # A second calibration of AGH adds eligible clips, not another dataset.
    strict = tuple(
        r
        for r in STILL
        if all(ledger[r, m]["status"] == "complete" and not sensitive(ledger[r, m]) for m in ORDER)
    )
    available, matched, exact = comparisons(rows, strict)
    (ASSETS / "joint-distance-matrix.svg").write_text(matrix(rows, SETUP_ROWS), encoding="utf-8")
    summaries = (
        ("All available · micro / macro", {m: v[2] for m, v in available.items()}),
        ("Same clips · micro / macro", matched),
    )
    (ASSETS / "joint-distance-datasets.svg").write_text(
        matrix(rows, DATASET_ROWS, summaries=summaries), encoding="utf-8"
    )
    (ASSETS / "joint-distance-means.svg").write_text(
        summary_chart(available, matched), encoding="utf-8"
    )
    per_clip = ASSETS / "joint-distance-clips.tsv"
    with per_clip.open("w", encoding="utf-8", newline="") as f:
        fields = (
            "setup",
            "dataset",
            "regime",
            "method",
            "native_method",
            "display_label",
            "id",
            "lsd_db",
            "geometry",
            "sensitivity_only",
            "start_s",
            "end_s",
            "source",
        )
        w = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in SETUP:
            for m in ORDER:
                for clip, v in rows.get((r, m), {}).items():
                    w.writerow(
                        dict(
                            setup=r,
                            dataset=SETUP[r][1],
                            regime="constant-speed" if r in STILL else "flight",
                            method=m,
                            display_label=METHOD[m],
                            id=clip,
                            **v,
                        )
                    )
    md2_published = json.loads(MD2.read_text())
    sources["md2_historical_native_band"] = origin(MD2)

    def display(raw):
        if raw == "stochastic_coherent":
            return "Proposed, no added tone variation"
        return METHOD[MD2_METHOD.get(raw, raw)]

    separate = {
        raw: dict(
            display_label=display(raw),
            replayed=raw in md2,
            groups={group: row["metrics"]["lsd_db"] for group, row in stats.items()},
        )
        for raw, stats in md2_published["statistics"].items()
        if raw in MD2_HISTORICAL_ARMS
    }
    metadata = dict(
        band_hz=[125, 3600],
        sample_rate_hz=16000,
        window="Hann",
        nfft=4096,
        hop_samples=1024,
        detrend=False,
        eps_relative_to_mean_in_band_reference_psd=1e-10,
        micro="Mean of clip scores; average draws and microphones within clip.",
        macro="Mean of per-dataset clip means; a shared source dataset counts once across setups and regimes.",
        methods=METHOD,
        setups=SETUP,
        source_inputs=sources,
        available=available,
        matched=matched,
        same_clip_ids=exact,
        stationary_coverage=list(ledger.values()),
        flight_inapplicable=exclusions,
        md2_common_replay={
            raw: dict(
                display_label=display(raw),
                scores_db={k: float(r["common3600_lsd_db"]) for k, r in records.items()},
                in_score_table=raw in MD2_METHOD,
            )
            for raw, records in md2.items()
        },
        md2_historical_125_7200_hz_not_aggregated=separate,
    )
    (ASSETS / "joint-distance-data.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


ATLAS = ROOT / "results/stationary_generator_comparison/atlas"
FLIGHT_FITS = ROOT / "results/freeflight_generator_comparison"
NOV_SESSIONS = ("FLY018", "FLY022")
EDGES = np.array([125, 250, 500, 1000, 2000, 3200])
EQ = np.array([125, 250, 500, 1000, 2000, 3150])
LABELS = {
    "avq": "AVQ · IRIS",
    "f450": "F450",
    "f330": "F330",
    "agh": "AGH",
    "kuleuven": "KU Leuven",
    "dregon": "DREGON",
    "maverick": "Maverick",
    "nss": "NSS",
    "salford": "Salford",
    "3dr_iris": "Acoustic Sensing · IRIS",
    "md2": "MD2",
    "m100_nov": "M100 stereo",
    "d3set": "D3SET",
}
MAP_FLIGHT = {"md2", "m100_nov", "d3set"}
COLOURS = {"stationary": "#087267", "flight": "#2565a9", "both": "#905422"}
REMOTE = "r2://omnirun-artifacts/"
CPU = (
    "genpaper-r7-regimes-cpu-170b8a/outputs/results/noise_generator_paper/"
    "regime_round7_cpu/eval/fits/regime_baselines/"
)
EONE = (
    "genpaper-r7-regimes-eone-3881e2/outputs/results/noise_generator_paper/"
    "regime_round7_eone/eval/fits/regime_baselines/"
)
GP_POOLED = (
    "genpaper-round5-gp-f64-aad5d5/outputs/results/noise_generator_paper/round5_gp/eval/fits/"
)


def read_json(path):
    return json.loads(path.read_text())


def raw_block(path, key):
    return next(b for b in read_json(path)["blocks"] if b["key"] == key)


def saved(family, suffix):
    p = ATLAS / "families" / f"{family}.json"
    block = raw_block(p, f"{family}_{suffix}")
    return (
        {r: v for r, v in block["native_rows"].items() if r in LABELS},
        {r: v for r, v in block["omitted"].items() if r in LABELS},
        [origin(p)],
    )


def knot_contrasts(path):
    from stcmp_atlas import helmert

    from data_processing.noise_model.v4 import V4Params

    p = V4Params.from_payload(read_json(path))
    if not (
        max(p.band_hz[0], p.floor.ctrl_hz[0]) <= EDGES[0]
        and EDGES[-1] <= min(p.band_hz[1], p.floor.ctrl_hz[-1])
    ):
        raise ValueError(f"No common spline support: {path}")
    return helmert(len(EDGES)) @ (10 * np.log10(p.floor.psd(EDGES.astype(float))))


def checked_state(path, receipt, uri):
    source = origin(path)
    if source["sha256"] != receipt:
        raise ValueError(f"Frozen state digest mismatch: {uri}")
    import torch

    values = torch.load(path, map_location="cpu", weights_only=True)
    return values, dict(path=REMOTE + uri, sha256=source["sha256"])


def add_md2_classical(cache, result):
    from stcmp_atlas import band_grid, contrast, helmert

    cpu = cache / "cpu/regime_baselines"
    for family in ("yang2025", "yang2025_phase"):
        rows, _, sources = result[family]
        f = f"{family}__cruise"
        receipt = cpu / f"{f}.json"
        r = read_json(receipt)
        offsets = np.asarray(r["fit"]["offset_db"])
        hz = np.asarray(r["fit"]["eq_centres_hz"])
        idx = np.searchsorted(hz, EQ)
        if not np.array_equal(EQ, hz[idx]):
            raise ValueError("Different fitted EQ knots")
        rows["md2"] = np.median(offsets[:, idx] @ helmert(len(EQ)).T, axis=0)
        sources.append(
            dict(
                path=REMOTE + CPU + receipt.name,
                sha256=origin(receipt)["sha256"],
                fit_state_sha256=r["state"]["sha256"],
            )
        )
    rows, _, sources = result["lee2026_gp_colored"]
    p = cache / "cpu/lee2026_gp__cruise.pt"
    r = read_json(cpu / "lee2026_gp__cruise.json")
    a, source = checked_state(p, r["state"]["sha256"], CPU + p.name)
    hz, psd = a["psd_freqs"].numpy(), a["psd_shape"].numpy()
    if not hz[0] <= EDGES[0] < EDGES[-1] <= hz[-1]:
        raise ValueError("Measured filter lacks common frequency support")
    power = np.stack([np.interp(band_grid(tuple(EDGES)), hz, v) for v in psd])
    rows["md2"] = contrast(10 * np.log10(power), tuple(EDGES))
    sources.append(source)
    rows, missing, sources = result["lee2026_gp"]
    p = cache / "cpu/lee2026_gp_pooled.pt"
    receipt = cache / "cpu/lee2026_gp_pooled.json"
    r = read_json(receipt)
    a, source = checked_state(p, r["checkpoint_sha256"], GP_POOLED + "lee2026_gp.pt")
    hz, sig = a["bb_rps_grid"].numpy(), a["bb_sigma"].numpy()
    if hz[-1] / hz[0] < 1.10 or np.min(sig[:, [0, -1]]) <= 0:
        missing["md2"] = (
            "Pooled flight fit lacks independent residual gain slopes on the observed speed interval."
        )
    else:
        rows["md2"] = [np.median(20 * np.log10(sig[:, -1] / sig[:, 0]) / np.log2(hz[-1] / hz[0]))]
        sources.append(
            source
            | {
                "report": REMOTE + GP_POOLED + "lee2026_gp_fit_report.json",
                "report_sha256": origin(receipt)["sha256"],
            }
        )


def eone_mean_gain(curves, weights):
    from stcmp_atlas import helmert

    # Linear interpolation means these fit-time first moments reproduce the
    # average gain exactly. Square after taking the average, then sum sources.
    weights = np.asarray(weights, dtype=float)
    if np.any(weights < 0) or np.any(weights.sum(axis=-1) <= 0):
        raise ValueError("Malformed training occupancy")
    gain = np.einsum(
        "mrbk,rk->mrb",
        np.asarray(curves, dtype=float),
        weights / weights.sum(axis=-1, keepdims=True),
    )
    level = 10 * np.log10((gain**2).sum(axis=1))
    return np.median(level @ helmert(level.shape[-1]).T, axis=0)


def eone(cache):
    from experiments.generator_paper.eone_baseline import EoneSettings, noise_band_layout

    p = ATLAS / "families/doerfler2026_eone.json"
    family = read_json(p)
    rows, sources, common = {}, [origin(p)], None
    for rig in LABELS:
        evidence = family["evidence"].get(rig, {})
        if evidence.get("status") != "available":
            continue
        geo = ROOT / evidence["geometry"]
        gp = origin(geo)
        if gp["sha256"] != evidence["geometry_sha256"]:
            raise ValueError(f"EONE stationary geometry digest mismatch: {rig}")
        with np.load(geo, allow_pickle=False) as a:
            f = a["band_center_hz"]
            keep = (f >= EDGES[0]) & (f <= EDGES[-1])
            if common is None:
                common = f[keep]
            if not np.array_equal(common, f[keep]):
                raise ValueError(f"EONE fitted band axes differ: {rig}")
            rows[rig] = eone_mean_gain(a["noise_band_rms"][:, :, keep], a["knot_training_weight"])
        sources.append(gp)
    p = cache / "eone/doerfler2026_eone__cruise.pt"
    receipt = read_json(cache / f"eone/regime_baselines/{p.stem}.json")
    a, source = checked_state(p, receipt["state"]["sha256"], EONE + p.name)
    cfg = EoneSettings(**a["settings"])
    freq = noise_band_layout(cfg)["centre_hz"]
    keep = (freq >= EDGES[0]) & (freq <= EDGES[-1])
    if freq[keep].shape != common.shape or not np.allclose(freq[keep], common, rtol=0, atol=1e-9):
        raise ValueError("EONE flight native noise-band axes differ")
    w = receipt["fit"]["knot_coverage_frames"]["per_rotor_knot"]
    rows["md2"] = eone_mean_gain(a["curves_rpm"].numpy()[:, :, cfg.n_orders :][:, :, keep], w)
    sources.append(source | {"training_occupancy": REMOTE + EONE + p.with_suffix(".json").name})
    return rows, {}, sources, common.tolist()


def flight_geometry(archive, group, method):
    directory = archive / group / method
    path = directory / "geometry.npz"
    if not path.is_file():
        return None, None
    meta_path = directory / "geometry.json"
    meta = read_json(meta_path)
    audit = origin(meta_path)
    receipt_path = directory / "fit.json"
    receipt = read_json(receipt_path)
    source = origin(path)
    if "geometry_npz_sha256" in meta:
        verified = (
            meta["geometry_npz_sha256"] == source["sha256"]
            and meta["fit_state_sha256"] == receipt["fit_state_sha256"]
            and meta["staged_manifest_sha256"] == receipt["staged_manifest_sha256"]
        )
        band = meta["analysis_band_hz"]
    else:
        verified = (
            meta["state_sha256"] == receipt["state_sha256"]
            and meta["manifest_sha256"] == receipt["manifest_sha256"]
        )
        if group == "hpn":
            # The flight restore records the state binding, not geometry digests.
            # These probes provide omission diagnostics, never map coordinates.
            verified &= (
                meta["kind"] == receipt["geometry_eligibility"] == "conditional_output_head_only"
            )
        else:
            verified &= receipt["geometry_sha256"] == {
                "geometry.json": audit["sha256"],
                "geometry.npz": source["sha256"],
            }
        bands = meta["band_hz_by_support"].values()
        band = (max(b[0] for b in bands), min(b[1] for b in bands))
    if not (verified and meta["method"] == method and band[0] <= EDGES[0] < EDGES[-1] <= band[1]):
        raise ValueError(f"Flight fit-geometry binding or band failed: {archive.name}/{method}")
    source["geometry_metadata"] = audit
    source["fit_receipt"] = origin(receipt_path)
    with np.load(path, allow_pickle=False) as values:
        return {k: values[k] for k in values.files if k not in ("train_x", "train_y")}, source


def local_flight_features(archive, eone_centres):
    from stcmp_atlas import _hpn_harmonic, band_grid, contrast, helmert

    features, missing, sources = {}, {}, {}

    def record(method, feature, source):
        features[method] = np.asarray(feature)
        sources[method] = source

    for family in ("yang2025", "yang2025_phase"):
        a, source = flight_geometry(archive, "yang", family)
        if a is not None:
            hz = a["eq_centres_hz"]
            idx = np.searchsorted(hz, EQ)
            if not np.array_equal(EQ, hz[idx]):
                raise ValueError(f"Flight equalizer knots differ: {archive.name}/{family}")
            record(family, np.median(a["offset_db"][:, idx] @ helmert(len(EQ)).T, axis=0), source)
    a, source = flight_geometry(archive, "lee", "lee2026_gp")
    if a is not None:
        hz, psd = a["psd_freqs"], a["psd_shape"]
        if not hz[0] <= EDGES[0] < EDGES[-1] <= hz[-1]:
            raise ValueError(f"Flight GP filter lacks common support: {archive.name}")
        power = np.stack([np.interp(band_grid(tuple(EDGES)), hz, p) for p in psd])
        record("lee2026_gp_colored", contrast(10 * np.log10(power), tuple(EDGES)), source)
        hz, sig = a["bb_rps_grid"], a["bb_sigma"]
        if len(hz) >= 2 and hz[-1] / hz[0] >= 1.10 and np.min(sig[:, [0, -1]]) > 0:
            record(
                "lee2026_gp",
                [np.median(20 * np.log10(sig[:, -1] / sig[:, 0]) / np.log2(hz[-1] / hz[0]))],
                source,
            )
        else:
            missing["lee2026_gp"] = (
                "The fitted residual gain table does not span at least 10% in training speeds."
            )
            sources["lee2026_gp"] = source
    a, source = flight_geometry(archive, "eone", "doerfler2026_eone")
    if a is not None:
        hz = a["band_center_hz"]
        keep = (hz >= EDGES[0]) & (hz <= EDGES[-1])
        centres = np.asarray(eone_centres)
        if hz[keep].shape != centres.shape or not np.allclose(hz[keep], centres, rtol=0, atol=1e-9):
            raise ValueError(f"Flight EONE noise-band axes differ: {archive.name}")
        record(
            "doerfler2026_eone",
            eone_mean_gain(a["noise_band_rms"][:, :, keep], a["knot_training_weight"]),
            source,
        )
    family = "doerfler2026_hpn"
    a, source = flight_geometry(archive, "hpn", family)
    if a is not None:
        metadata = read_json(archive / "hpn" / family / "geometry.json")
        _, reason, details = _hpn_harmonic(a, {"blade_count": metadata["blades"]})
        missing[family] = (
            reason
            or "The occupied training probes pass, but no independent training line evidence covers all selected blade-pass slots."
        )
        sources[family] = source | {"probe_eligibility": details}
    return features, missing, sources


def add_flight_features(result, eone_centres):
    d3 = local_flight_features(FLIGHT_FITS / "d3set_25_oct", eone_centres)
    november = {
        take: local_flight_features(FLIGHT_FITS / f"november_m100_{take.lower()}", eone_centres)
        for take in NOV_SESSIONS
    }
    per_take = {}
    for family, (rows, missing, sources) in result.items():
        if family == "proposed":
            continue
        values, gaps, provenance = d3
        if family in values:
            rows["d3set"] = values[family]
        if family in gaps:
            missing["d3set"] = gaps[family]
        if family in provenance:
            sources.append(provenance[family] | {"setup": "d3set"})
        take_rows, gaps = {}, []
        for take, (values, exclusions, provenance) in november.items():
            if family in values:
                take_rows[take] = values[family].tolist()
            else:
                gaps.append(
                    f"{take}: {exclusions.get(family, 'no comparable fitted features archived')}"
                )
            if family in provenance:
                sources.append(provenance[family] | {"setup": "m100_nov", "take": take})
        if len(take_rows) == len(NOV_SESSIONS):
            rows["m100_nov"] = np.mean(list(take_rows.values()), axis=0)
        else:
            missing["m100_nov"] = "; ".join(gaps)
        if take_rows:
            per_take[family] = take_rows
    return per_take


def fit(cache, d3_path):
    p = ATLAS / "v4_atlas.json"
    a = read_json(p)
    # The accepted flight configuration reuses DREGON's stationary contrast.
    sources = [origin(p)]
    rows = {}
    for r, evidence in a["evidence"]["rigs"].items():
        if r not in LABELS:
            continue
        path = ROOT / evidence["fit_payload"]
        source = origin(path)
        if source["sha256"] != evidence["fit_sha256"]:
            raise ValueError(f"Stationary spline state digest mismatch: {r}")
        rows[r] = knot_contrasts(path)
        sources.append(source)
    accepted = (
        ROOT / "results/noise_generator_paper/inputs/dregon_accepted_from_published_bank.json"
    )
    md2 = next((ROOT / "results/noise_generator_paper/inputs").glob("md2_fly125_cruise_fpb*.json"))
    m100 = [
        ROOT / "results/november_cruise_generator" / s / "fit.json" for s in ("FLY018", "FLY022")
    ]
    if not np.allclose(rows["dregon"], knot_contrasts(accepted), rtol=0, atol=1e-10):
        raise ValueError("DREGON bench and accepted flight contrasts disagree")
    rows["md2"] = knot_contrasts(md2)
    individual_nov = [knot_contrasts(q) for q in m100]
    rows["m100_nov"] = np.mean(individual_nov, axis=0)
    sources.extend([origin(accepted), origin(md2), *(origin(q) for q in m100)])
    if d3_path.is_file():
        rows["d3set"] = knot_contrasts(d3_path)
        sources.append(origin(d3_path))
    missing = {"d3set": "No archived comparable fitted spline"} if "d3set" not in rows else {}
    result = {
        "proposed": (rows, missing, sources),
        "yang2025": saved("yang2025", "eq"),
        "yang2025_phase": saved("yang2025_phase", "eq"),
        "lee2026_gp_colored": saved("lee2026_gp_colored", "filter"),
        "lee2026_gp": saved("lee2026_gp", "residual_speed"),
        "doerfler2026_hpn": saved("doerfler2026_hpn", "excitation"),
    }
    add_md2_classical(cache, result)
    v, v_missing, v_sources, freqs = eone(cache)
    result["doerfler2026_eone"] = (v, v_missing, v_sources)
    per_take = add_flight_features(result, freqs)
    result["doerfler2026_hpn"][1]["md2"] = (
        "Frozen flight weights exist, but comparable identified training excitation probes are not archived."
    )
    for _family, (observed, omitted, _) in result.items():
        for rig in LABELS:
            if rig not in observed:
                omitted.setdefault(rig, "No eligible comparable fit or fitted coordinates")
    per_take["proposed"] = dict(
        zip(NOV_SESSIONS, (v.tolist() for v in individual_nov), strict=True)
    )
    return result, freqs, per_take


def classical(rows):
    from stcmp_atlas import paired_dist

    ids = [r for r in LABELS if r in rows]
    x = np.asarray([rows[r] for r in ids], dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite complete rows")
    s = x.std(axis=0)
    keep = s > 1e-10 * np.maximum(1, np.abs(x).max(axis=0))
    z = (x[:, keep] - x[:, keep].mean(axis=0)) / s[keep]
    _, eigen, axes = np.linalg.svd(z, full_matrices=False)
    rank = int(np.linalg.matrix_rank(z))
    load = np.zeros((z.shape[1], 2))
    for j, a in enumerate(axes[: min(2, rank)]):
        load[:, j] = a * np.sign(a[np.argmax(abs(a))])
    xy = z @ load
    dist, embedded = paired_dist(z), paired_dist(xy)
    return dict(
        ids=ids,
        rank=rank,
        kept_columns=np.flatnonzero(keep).tolist(),
        xy=xy.tolist(),
        full_distance=dist.tolist(),
        projected_distance=embedded.tolist(),
        retained=float((eigen[:2] ** 2).sum() / (eigen**2).sum()),
        relative_rms_error=float(np.linalg.norm(embedded - dist) / np.linalg.norm(dist)),
    )


def fill_for(rig, family):
    return COLOURS[
        "both"
        if rig == "dregon" and family == "proposed"
        else "flight"
        if rig in MAP_FLIGHT
        else "stationary"
    ]


def note_placements(points, labels, width, height):
    # Reserve marker footprints and existing labels. Prefer short leader lines.
    from matplotlib import get_data_path
    from PIL import ImageFont

    font = ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), 18)
    occupied = [(x - 10, y - 11, x + 10, y + 10) for x, y in points]
    result = {}
    for i in sorted(range(len(points)), key=lambda n: -len(labels[n])):
        x, y = points[i]
        w = max(29, font.getlength(labels[i]) + 4)
        for radius in (1, 1.5, 2, 3, 4, 6, 8):
            offsets = (
                (14, -12),
                (14, 19),
                (-w - 14, -12),
                (-w - 14, 19),
                (-w / 2, -25),
                (-w / 2, 32),
            )
            for dx, dy in offsets:
                a, b = x + (dx + w / 2) * radius - w / 2, y + dy * radius
                box = (a - 2, b - 15, a + w + 2, b + 4)
                if not (
                    box[0] >= 4 and box[2] <= width - 4 and box[1] >= 62 and box[3] <= height - 20
                ):
                    continue
                if any(
                    box[0] < q[2] and q[0] < box[2] and box[1] < q[3] and q[1] < box[3]
                    for q in occupied
                ):
                    continue
                occupied.append(box)
                result[i] = (a, b, w)
                break
            if i in result:
                break
        if i not in result:
            raise ValueError(f"Could not place label: {labels[i]}")
    return result


def panel(family, title, report, width, height):
    xy = np.asarray(report["xy"])
    span = np.ptp(xy, axis=0)
    visible = span > 0
    scale_x, scale_y = (
        (width - 170) / span[0] if visible[0] else np.inf,
        (height - 166) / span[1] if visible[1] else np.inf,
    )
    scale = min(scale_x, scale_y)  # Equal x/y scale within a map.
    center = (xy.max(axis=0) + xy.min(axis=0)) / 2
    pos = (xy - center) * [scale, -scale] + [width / 2, (height + 55) / 2]
    parts = [rect(0, 0, width, height, "#f7f9fb"), txt(19, 29, title, weight=700, size=23)]
    description = (
        f"{len(xy)} setups · 1 fitted axis"
        if report["rank"] == 1
        else f"{len(xy)} setups · {report['retained']:.0%} retained · {report['relative_rms_error']:.0%} distance error"
    )
    parts.append(txt(19, 53, description, size=16, colour="#455974"))
    x0, y0 = -center * [scale, -scale] + [width / 2, (height + 55) / 2]
    parts.append(rect(22, y0, width - 44, 1, "#d4dce5"))
    if report["rank"] > 1:
        parts.append(rect(x0, 75, 1, height - 102, "#d4dce5"))
    labels = [LABELS[r] for r in report["ids"]]
    loc = note_placements(pos, labels, width, height)
    for i, (_rig, (x, y)) in enumerate(zip(report["ids"], pos, strict=True)):
        lx, ly, w = loc[i]
        line = (min(max(x, lx), lx + w), ly - 5)
        parts.append(
            f'<path d="M{x:.1f} {y:.1f} L{line[0]:.1f} {line[1]:.1f}" fill="none" stroke="#8c9aaa" stroke-width="1.2"/>'
        )
    for i, (rig, (x, y)) in enumerate(zip(report["ids"], pos, strict=True)):
        c = fill_for(rig, family)
        if rig in MAP_FLIGHT:
            parts.append(
                f'<path d="M{x:.1f} {y - 7:.1f} L{x + 7:.1f} {y:.1f} L{x:.1f} {y + 7:.1f} L{x - 7:.1f} {y:.1f} Z" fill="{c}"/>'
            )
        else:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{c}"/>')
        lx, ly, _ = loc[i]
        parts.append(txt(round(lx, 1), round(ly, 1), labels[i], size=18, colour=c, weight=600))
    return "\n".join(parts)


TITLES = {
    "proposed": "Proposed generator",
    "yang2025": "Yang · equalizer",
    "yang2025_phase": "Yang carry · equalizer",
    "lee2026_gp_colored": "GP colour · residual filter",
    "lee2026_gp": "GP white · residual gain slope",
    "doerfler2026_eone": "EONE · noise-band gains",
    "doerfler2026_hpn": "HPN · harmonic gains",
}


def joint_maps(args):
    """Draw independent classical MDS maps from frozen calibration data.

    Usage: python prepare.py joint-maps --flight-fits /path/to/fit-cache
    The small archives supplying --flight-fits are recorded by URI in joint-map-data.json.
    No audio, fit optimizer or synthesized output is used by this reduction.
    """
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    raw, eone_centres, nov = fit(args.flight_fits, args.d3_fit)
    maps = {m: classical(vals[0]) for m, vals in raw.items()}
    plates = [
        ("proposed", "lee2026_gp_colored"),
        ("yang2025", "yang2025_phase"),
        ("doerfler2026_eone", "doerfler2026_hpn"),
        ("lee2026_gp",),
    ]
    for j, methods in enumerate(plates, 1):
        width = 1176 if len(methods) == 1 else 576
        contents = [
            f'<g transform="translate({600 * i},0)">'
            + panel(m, TITLES[m], maps[m], width, 452)
            + "</g>"
            for i, m in enumerate(methods)
        ]
        (ASSETS / f"joint-maps-{j}.svg").write_text(svg_doc(1176, 452, contents), encoding="utf-8")
    maps = {
        m: maps[m]
        | dict(
            features={r: np.asarray(v).tolist() for r, v in rows.items()},
            omitted=missing,
            sources=sources,
        )
        for m, (rows, missing, sources) in raw.items()
    }
    feature_rules = {
        "proposed": "Helmert contrasts of fitted log-power spline at six shared in-support frequencies; scalar gain cancels. No wind, microphone response, speed law or harmonic weights.",
        "yang2025": "Microphone median of Helmert contrasts of EQ intercepts at the six shared frequencies.",
        "yang2025_phase": "Same EQ transform as integer Yang, applied to its independently fitted carry variant.",
        "lee2026_gp_colored": "Common-band, equal-log-frequency fitted residual filter log-power contrasts.",
        "lee2026_gp": "Microphone median dB per speed doubling of fitted residual power across observed speed support.",
        "doerfler2026_eone": "Average gains over occupied training interpolation weights, square and sum sources, then form microphone-median shared-band log-power contrasts.",
        "doerfler2026_hpn": "Relative supported harmonic head gains, from archived probes on occupied training conditions.",
    }
    data = dict(
        method="Classical metric MDS on standardized Euclidean feature distances; fit independently for every panel.",
        labels=LABELS,
        spline_hz=EDGES.tolist(),
        eq_hz=EQ.tolist(),
        eone_band_hz=eone_centres,
        november_per_take_features=nov,
        maps=maps,
        feature_rules=feature_rules,
        not_mapped={
            label: {"reason": read_json(path)["reason"], "source": origin(path)}
            for label, family in [("PTR", "doerfler2026_ptr"), ("Piano", "renault2023_piano")]
            for path in [ATLAS / "families" / f"{family}.json"]
        },
    )
    (ASSETS / "joint-map-data.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


STUDY = ROOT / "results/stationary_generator_comparison"
REPORT = ROOT / "writing/reports/2026-11-28_stationary-generator-comparison"
RIGS = (
    "dregon",
    "avq",
    "f450",
    "f330",
    "agh",
    "kuleuven",
    "maverick",
    "nss",
    "salford",
    "3dr_iris",
)
METHODS = {
    "real": "Recorded",
    "ours_matched": "Proposed generator",
    "yang2025": "Yang · integer periods",
    "yang2025_phase": "Yang · phase carry",
    "lee2026_gp_colored": "Lee GP · coloured residual",
    "lee2026_gp": "Lee GP · white residual",
    "doerfler2026_eone": "EONE-RPS · fitted curve bank",
    "doerfler2026_ptr": "Dörfler · PTR",
    "doerfler2026_hpn": "Dörfler · HPN",
    "renault2023_piano": "Renault · DDSP-Piano",
    "ours_coherent": "Proposed · coherent variant",
    "ours_deployed": "Proposed · earlier DREGON fit",
}


def span(value):
    return f"{value:.3f}".rstrip("0").rstrip(".")


def frequency(value):
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def axes(data, clip):
    duration = clip["end_s"] - clip["start_s"]
    # Unpadded STFT samples occupy cells no wider than one hop. The image does
    # not extend into the unmatched margins at the start and end of the clip.
    half_hop = data["hop"] / data["sr"] / 2
    left = (clip["times_s"][0] - half_hop) / duration
    right = (clip["times_s"][-1] + half_hop) / duration
    base = 10 ** math.floor(math.log10(duration / 4))
    step = next(base * n for n in (1, 2, 2.5, 5, 10) if base * n >= duration / 4)
    seconds = [0, *(i * step for i in range(1, 4) if i * step < duration * 0.88), duration]
    low, knee, high = clip["f_min"], data["frequency_linear_to_hz"], clip["f_max"]
    linear = clip["linear_rows"] / len(clip["freqs_hz"])

    def at(hz):
        if hz <= knee:
            return linear * (hz - low) / (knee - low)
        return linear + (1 - linear) * math.log(hz / knee) / math.log(high / knee)

    hz_ticks = [low, 125, 250, knee, *(f for f in (1000, 2000, 4000) if f < high / 1.16), high]
    return {
        "left": left,
        "right": right,
        "description": f"Frequency {frequency(low)}–{frequency(high)} Hz; linear to {frequency(knee)} Hz, logarithmic above.",
        "x": [[s / duration, span(s)] for s in seconds],
        "y": [[at(hz), frequency(hz)] for hz in hz_ticks],
    }


def gallery_clip(data, approved, rig, label):
    preview = approved[rig]
    key = preview["id"]
    reviewed = data["clips"][rig]
    clip = reviewed[key]
    images = {method: image for method, image in clip["images"].items() if method in METHODS}
    omitted = (
        set().union(*(c["images"] for c in reviewed.values())) & METHODS.keys()
    ) - images.keys()
    approved_methods = set(preview["methods"]) & METHODS.keys()
    if omitted or approved_methods - images.keys() or not {"real", "ours_matched"} <= images.keys():
        raise ValueError(f"Method coverage or approved excerpt changed for {rig}: {omitted=}")

    methods = []
    for method, name in METHODS.items():
        if method not in images:
            continue
        item = {"label": name, "image": images[method]}
        if rig == "kuleuven" and method == "real":
            item["audioNote"] = "Reference was screened for speech; playback withheld."
        elif method in approved_methods:
            item["preview"] = {"rig": rig, "id": key, "method": method}
        methods.append(item)

    unavailable = []
    if rig == "kuleuven":
        unavailable.append("PTR and HPN: calibration excerpts too short to fit.")
    mics = clip["n_mics"]
    power = "1 microphone" if mics == 1 else f"power averaged across {mics} microphones"
    return {
        "label": label,
        "detail": f"Held-out excerpt: {span(clip['start_s'])}–{span(clip['end_s'])} s · {power}",
        "note": " ".join(unavailable),
        "methods": methods,
        "axes": axes(data, clip),
        "scale": {"min": clip["db_min"], "max": clip["db_max"], "colors": data["palette"]},
    }


def stationary(args):
    """Stage the stationary comparison's reviewed images; never read or copy PCM.

    From the deck directory, run `python3 prepare.py stationary` before rendering.
    Private preview keys refer to the stationary report's same-origin service;
    see writing/reports/2026-11-28_stationary-generator-comparison/serve.py.
    """
    data = json.loads((STUDY / "spectrograms/spectrograms.json").read_bytes())
    table_digest = checksum(STUDY / "analysis/by_clip.tsv")
    if data["schema"] != "stcmp-spectrograms/1" or data["by_clip_sha256"] != table_digest:
        raise ValueError("Spectrograms do not describe the reviewed stationary score release")
    approved = json.loads((REPORT / "assets/private-listen.json").read_bytes())
    galleries = {
        rig: {
            "clips": [
                gallery_clip(
                    data, approved, rig, "Four rotors" if rig == "agh" else "Held-out excerpt"
                )
            ]
        }
        for rig in RIGS
    }
    galleries["agh"]["clipControl"] = "Configuration"
    galleries["agh"]["clips"].append(gallery_clip(data, approved, "agh_motor4", "Motor 4 only"))
    payload = json.dumps(
        galleries, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    output = HERE / "assets/stationary-gallery.inc"
    output.write_text(
        f'<script id="stationary-gallery-data" type="application/json">{payload}</script>\n',
        encoding="utf-8",
    )


TARGET = -14.0  # Integrated LUFS; peak limiting takes priority.


def ffmpeg(source, *options):
    return subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
            str(source),
            *options,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stderr


def measure(source):
    log = ffmpeg(source, "-af", "ebur128=peak=true:framelog=verbose", "-f", "null", "-")
    summary = log.rsplit("Summary:", 1)[1]
    integrated = re.search(r"\bI:\s+([-\d.inf]+)", summary)
    peak = re.search(r"\bPeak:\s+([-\d.inf]+)", summary)
    if integrated is None or peak is None:
        raise ValueError(f"Cannot read loudness and true peak for {source}")
    return float(integrated[1]), float(peak[1])


def sources(previews):
    allowed, _ = previews()
    yield from allowed.values()
    yield CACHE / "d3set-flight.wav"
    flights = CACHE / "flights"
    for manifest in (
        flights / "md2/gallery.json",
        flights / "november.json",
        flights / "d3set_25_oct/gallery.json",
    ):
        for clip in json.loads(manifest.read_bytes())["clips"]:
            for card in clip["methods"]:
                if "audio" in card:
                    path = (HERE / card["audio"]).resolve(strict=True)
                    if not path.is_relative_to(flights) or path.suffix != ".wav":
                        raise ValueError(f"Not a staged flight preview: {path}")
                    yield path


def listening(args):
    """Prepare private listening copies; never overwrite source or scored waveforms."""
    import soundfile as sf

    sys.path.insert(
        0, str(HERE.parent.parent / "reports/2026-11-28_stationary-generator-comparison")
    )
    from serve import LOUD_CACHE, listening_copy, previews

    LOUD_CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    report = LOUD_CACHE / "levels.json"
    saved = json.loads(report.read_bytes()) if report.exists() else {}
    floor = TARGET - 3  # allow peak-limited material 3 LU of headroom; avoid over-compression
    levels = {}
    for source in sources(previews):
        dest = listening_copy(source)
        if dest.name in levels:
            continue
        if (
            dest.name in saved
            and dest.is_file()
            and saved[dest.name]["after_lufs"] >= floor
            and saved[dest.name].get("wav_sha256") == checksum(dest)
        ):
            levels[dest.name] = saved[dest.name]
            continue
        info = sf.info(source)
        if info.channels != 1 or not 0.4 <= info.duration <= 8.0:
            raise ValueError(f"Unexpected preview duration or channel count: {source}")
        before, peak = measure(source)
        sr = info.samplerate
        # Apply a single gain to the whole clip, then catch peaks at 4x the sample rate.
        # latency=1 compensates the lookahead so time zero and the clip length are unchanged.
        gain = TARGET - before
        tmp = dest.with_suffix(f".{os.getpid()}.wav")
        try:
            # A brief near-full-scale transient can dominate the meter before
            # limiting. Measure the encoded result, not the requested gain.
            for _ in range(8):
                chain = (
                    f"aresample={4 * sr},volume={gain:.3f}dB,"
                    f"alimiter=limit=0.79:level=0:attack=2:release=35:latency=1,aresample={sr}"
                )
                ffmpeg(source, "-af", chain, "-c:a", "pcm_s16le", "-y", str(tmp))
                after, final_peak = measure(tmp)
                if after >= floor:
                    break
                gain += TARGET - after
            else:
                raise ValueError(f"Cannot reach listening loudness for {source}: {after} LUFS")
            final = sf.info(tmp)
            if (final.frames, final.samplerate) != (info.frames, sr) or final_peak > -1:
                raise ValueError(
                    f"Listening copy failed timing or true-peak check: {source} ({final_peak} dBTP)"
                )
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        levels[dest.name] = dict(
            before_lufs=before,
            after_lufs=after,
            before_dbtp=peak,
            after_dbtp=final_peak,
            wav_sha256=checksum(dest),
        )
    report.write_text(json.dumps(levels, indent=2) + "\n")
    print(
        f"{len(levels)} listening copies, {TARGET:g} LUFS target, max {max(r['after_dbtp'] for r in levels.values()):g} dBTP"
    )


CHECKPOINTS = {
    "HRSPNet": "rp_pyrseplstm_k64_priorv4_ft_lr5e4:best_real_macro_median",
    "Conv+BiGRU": "rp_scv2_priorv4_ft_lr5e4:best_real_macro_raw",
    "BPF-CRNN": "rp_marcoux_grondin_priorv4_ft_lr5e4:best_real_source_median",
}
EXPECTED_TEST_MACRO = {"HRSPNet": 2.46, "Conv+BiGRU": 4.27, "BPF-CRNN": 11.38}
COLORS = {"HRSPNet": "#008575", "Conv+BiGRU": "#b54804", "BPF-CRNN": "#7452a2"}


def predictor_clip(args):
    """Plot one illustrative example from the final paper's held-out evaluation.

    Run the existing evaluator with --validation rp_real_test --dump OUT --out OUT/test.json on
    all three CHECKPOINTS below using the new-rpm-tracker-baseline worktree. Its
    outputs are already aligned to the reference by minimum whole-clip MAE. Reuse
    its published dumps (python scripts/r2sync.py pull deck_20261128_heldout_rotors)
    and run this subcommand with that local directory. No training or new inference.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = json.loads((args.dump_dir / "test.json").read_text())
    predictions = {}
    checksums = {}
    references = metadata = frame_rate = None
    for name, checkpoint in CHECKPOINTS.items():
        score = scores[checkpoint]["real_macro"]
        if abs(score - EXPECTED_TEST_MACRO[name]) > 0.04:
            raise ValueError(f"{name} test score {score:.4f} does not match the paper")
        path = args.dump_dir / f"{checkpoint.replace(':', '__')}.npz"
        checksums[name] = checksum(path)
        with np.load(path, allow_pickle=False) as data:
            target = data["target"]
            meta = json.loads(str(data["meta"]))
            rate = float(data["frame_rate"])
            if references is None:
                references, metadata, frame_rate = target, meta, rate
            elif not np.array_equal(references, target) or metadata != meta or frame_rate != rate:
                raise ValueError(f"{name} was not scored on the same items and time grid")
            pred = data["pred"]
            if pred.shape != target.shape or not np.isfinite(pred).all():
                raise ValueError(f"invalid {name} predictions")
            predictions[name] = pred
    if references.shape[:2] != (129, 4) or not np.isfinite(references).all():
        raise ValueError("expected the paper's test panel of 129 four-rotor clip–microphone pairs")

    errors = {
        name: np.abs(pred - references).mean(axis=(1, 2), dtype=np.float64)
        for name, pred in predictions.items()
    }
    margin = np.minimum(errors["Conv+BiGRU"], errors["BPF-CRNN"]) - errors["HRSPNet"]
    index = int(margin.argmax())
    clip = metadata[index]
    provenance = {
        "dataset": "rp-real-test-v1@63df3585",
        "source": "r2://ml-data/artifacts/deck_20261128_heldout_rotors/",
        "checkpoints": CHECKPOINTS,
        "dump_sha256": checksums,
        "panel_mae_rev_s": {name: scores[key]["real_macro"] for name, key in CHECKPOINTS.items()},
        "selection": "Largest gap to the better baseline across the 129 test clip–microphone pairs; one whole-clip minimum-MAE assignment per model.",
        "panel_index": index,
        "clip": {
            key: clip[key]
            for key in (
                "dataset",
                "recording_id",
                "source_type",
                "t_start_s",
                "duration_s",
                "channels",
                "channel",
            )
        },
        "clip_mae_rev_s": {name: float(err[index]) for name, err in errors.items()},
        "lead_over_better_baseline_rev_s": float(margin[index]),
    }
    time = np.arange(references.shape[-1]) / frame_rate
    target = references[index]
    traces = {name: pred[index] for name, pred in predictions.items()}
    low = min(0.0, min(np.min(rates) for rates in (target, *traces.values())))
    high = max(np.max(rates) for rates in (target, *traces.values()))
    padding = (high - low) * 0.05

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#40546e",
            "text.color": "#162940",
            "xtick.color": "#40546e",
            "ytick.color": "#40546e",
            "axes.edgecolor": "#a7b5c5",
            "svg.fonttype": "none",
            "svg.hashsalt": "20261128-predictor-clip",
        }
    )
    fig, panels = plt.subplots(2, 2, figsize=(11.5, 4.53), sharex=True, sharey=True)
    for i, ax in enumerate(panels.flat):
        for name in ("BPF-CRNN", "Conv+BiGRU", "HRSPNet"):
            ax.plot(time, traces[name][i], color=COLORS[name], lw=1.75, label=name, alpha=0.9)
        ax.plot(time, target[i], color="#19283c", ls=(0, (4, 2.5)), lw=1.9, label="Reference")
        ax.set_title(f"Rotor {i + 1}", loc="left", pad=5)
        ax.set_xlim(0, 8)
        ax.set_ylim(low - padding, high + padding)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.grid(True, color="#e5ebf1", lw=0.9)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supylabel("Rotor speed (rev/s)", x=0.008, fontsize=13, color="#40546e")
    fig.supxlabel("Time into clip (s)", y=0.015, fontsize=13, color="#40546e")
    handles, labels = panels[0, 0].get_legend_handles_labels()
    lines = dict(zip(labels, handles))
    order = ["Reference", *CHECKPOINTS]
    fig.legend(
        [lines[name] for name in order],
        order,
        loc="upper center",
        ncols=4,
        frameon=False,
        bbox_to_anchor=(0.53, 1.0),
        handlelength=2.7,
    )
    fig.subplots_adjust(left=0.081, right=0.989, bottom=0.13, top=0.83, hspace=0.31, wspace=0.08)
    fig.savefig(ASSETS / "predictor-heldout-clip.svg", metadata={"Date": None})
    (ASSETS / "predictor-heldout-provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(json.dumps(provenance, indent=2))


AUDIO_SHA = "eaed4ec662673a312ff97cfd6c21ea54bb5fc2b21622d5cde9672978c8c0ac98"
BPF_SHA = "349bee09db93ef8ee9a50015358c66e687ea6271eb093e7225e935519caa0235"
FIGURE_SHA = "7955cd6df2180c042ed59920d4525aaf72a7dddd696c1100bb7891c536ce0104"
START_S, STOP_S = 48, 56
INK, TICK, GRID = "#162940", "#40546e", "#dbe4ee"
D3_COLORS = ("#215f9c", "#b83c28", "#087467", "#734491")


def reviewed(path: Path, sha256: str) -> Path:
    if checksum(path) != sha256:
        raise ValueError(f"Not the reviewed source: {path}")
    return path


def extract_setup(pdf: Path) -> None:
    from PIL import Image

    # Fig. 4 is the single embedded JPEG on PDF page 4 of arXiv v1.
    with TemporaryDirectory() as scratch:
        prefix = Path(scratch) / "figure"
        subprocess.run(["pdfimages", "-f", "4", "-l", "4", "-j", pdf, prefix], check=True)
        with Image.open(reviewed(prefix.with_name("figure-000.jpg"), FIGURE_SHA)) as figure:
            figure.crop((0, 0, 912, 655)).save(CACHE / "d3set-drone.jpg", quality=91)
            figure.crop((943, 0, 1463, 655)).save(CACHE / "d3set-array.jpg", quality=91)


def audio_excerpt(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(reviewed(path, AUDIO_SHA)), "rb") as src:
        fs = src.getframerate()
        if (src.getnchannels(), src.getsampwidth(), fs) != (1, 2, 8_000):
            raise ValueError(f"Expected the native 8 kHz mono PCM16 D3SET file: {path}")
        src.setpos(START_S * fs)
        clip = src.readframes((STOP_S - START_S) * fs)
    with wave.open(str(CACHE / "d3set-flight.wav"), "wb") as out:
        out.setparams((1, 2, fs, 0, "NONE", "not compressed"))
        out.writeframes(clip)
    return np.frombuffer(clip, dtype="<i2").astype(float) / 32768.0, fs


def plot_excerpt(x: np.ndarray, fs: int, bpf_file: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import stft

    motors = np.loadtxt(reviewed(bpf_file, BPF_SHA), delimiter=";", skiprows=1)
    # This release file has relative milliseconds, not Unix logger timestamps.
    t = motors[:, 4] / 1000 - START_S
    span = STOP_S - START_S
    clip_rows = (t >= 0) & (t <= span)

    # 128 ms Hann, 16 ms hop. Double single-sided interior bins so a full-scale
    # sinusoid on a bin has 0 dBFS. Only plot windows fully inside the excerpt.
    f, t_stft, z = stft(x, fs, nperseg=1024, noverlap=896, boundary=None, padded=False)
    freq = (f > 0) & (f <= 1_600)
    db = 20 * np.log10(np.maximum(2 * np.abs(z[freq]), 1e-6))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": TICK,
            "xtick.color": TICK,
            "ytick.color": TICK,
            "figure.dpi": 150,
        }
    )
    fig = plt.figure(figsize=(7.3, 4.72), facecolor="white")
    ax = fig.add_axes((0.106, 0.548, 0.766, 0.370))
    bx = fig.add_axes((0.106, 0.127, 0.766, 0.302), sharex=ax)
    cax = fig.add_axes((0.888, 0.548, 0.018, 0.370))
    im = ax.pcolormesh(t_stft, f[freq] / 1000, db, cmap="inferno", vmin=-56, vmax=-14)
    cb = fig.colorbar(im, cax=cax, ticks=(-56, -42, -28, -14))
    cb.set_label("dBFS", labelpad=5)
    cb.ax.tick_params(length=2.5, pad=2)
    ax.set(ylabel="Frequency (kHz)", ylim=(0, 1.6), yticks=(0, 0.4, 0.8, 1.2, 1.6))
    ax.tick_params(axis="x", labelbottom=False)

    for i, color in enumerate(D3_COLORS):
        bx.plot(t[clip_rows], motors[clip_rows, i], color=color, lw=1.25, label=f"Motor {i + 1}")
    bx.set(
        xlim=(0, span),
        xticks=range(0, span + 1),
        xlabel="Time in clip (s)",
        ylim=(90, 280),
        yticks=(100, 150, 200, 250),
        ylabel="BPF (Hz)",
    )
    bx.set_title("Blade-passing estimates", loc="left", pad=10)
    ax.set_title("Onboard microphone", loc="left", pad=8)
    bx.grid(color=GRID, lw=0.7)
    bx.set_axisbelow(True)
    bx.legend(
        ncol=4,
        loc="lower right",
        bbox_to_anchor=(1.01, 1.015),
        borderaxespad=0,
        framealpha=1,
        facecolor="white",
        edgecolor="none",
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.75,
        fontsize=8.5,
    )
    for panel in (ax, bx):
        panel.tick_params(length=3)
    fig.savefig(CACHE / "d3set-flight.png")
    plt.close(fig)


def d3set(args):
    """Build Slide 3 media for private local viewing.

    Run with the project venv: python prepare.py d3set PAPER_PDF FLIGHT_DIRECTORY
    The paper is arXiv:2602.09991v1 (bibliography ID 59640381-7b18-550c-aaa3-560f930af4bf).
    FLIGHT_DIRECTORY contains the two raw files from Flights/Training/25 oct at
    https://github.com/introlab/d3set/tree/b7f80cfbb1393ed490a8677cb1550ed95b076718
    (use the Git LFS media endpoint, not the Git pointer files).
    The figure is not licensed by the dataset; keep the output local.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    extract_setup(args.paper_pdf)
    audio, fs = audio_excerpt(args.flight_directory / "drone.wav")
    plot_excerpt(audio, fs, args.flight_directory / "actuator.csv")


# Figure panels, cropped in reference pixels from 85 dpi versions of the PDFs.
# HAL prepends a cover page to the DREGON paper (paper p. 1 = PDF p. 2).
FIGURES = {
    "avq": (
        "280f8a9940437971da291ce7a5d4ac435d0d494b52475780ed4ca493056147cc",
        2,
        (74, 73, 254, 142),
    ),  # Wang et al., Fig. 1(a), drone views only
    "dregon": (
        "e8cc6dc95977e66e0850cc6c9dca560bdea8bfde8586f5e987aff1f1a0164cb6",
        2,
        (369, 186, 659, 402),
    ),  # Strauss et al., Fig. 1
    "das": (
        "0193da97f1339437c2917b2119d5b06fc9c46b7e92b80389681f01920a7b98b1",
        20,
        (153, 347, 284, 532),
    ),  # Gupta et al., Fig. 6(a)
    "agh": (
        "5bf06415b2f9b0fea00cefcfc315709f2057b98f613f7cd091335c312d3e3529",
        1,
        (84, 386, 342, 735),
    ),  # team report, Fig. 2
    "maverick": (
        "4b80a8c1e599e5bac724d8d4fdf2af852c0834934e56fc3b415f08200d6a6b41",
        4,
        (153, 126, 571, 406),
    ),  # team report, Fig. 2, underside
    "ku": (
        "ba21fb7e94c58357ceab1de1073e89c9de2b70c9bddf3c7b5d9359bb4bf48c5e",
        6,
        (160, 142, 572, 440),
    ),  # Tengan et al., Fig. 2
    "as": (
        "18773df13eadccb48d4091d2e782fed1c375f53cd33d5908bbbb07ac8ed12b93",
        3,
        (385, 224, 647, 298),
    ),  # Wang and Cavallaro, Fig. 1(c–d)
    "salford": (
        "ce5a93a1ffd671b0ed4dd25ad47d86eb0c658b62aa008310c371488665d7e665",
        2,
        (68, 335, 340, 693),
    ),  # Ramos-Romero et al., Fig. 1
}
NSS_PHOTO = (
    "https://dregon.inria.fr/wp-content/uploads/2019/09/SPCUP19_NSS_Chellamma_drone-300x241.jpg"
)


def save(image, assets, key):
    from PIL import Image

    image.thumbnail((360, 260), Image.Resampling.LANCZOS)
    image.convert("RGB").save(assets / f"constant-setup-{key}.jpg", quality=88, optimize=True)


def constant_setups(args):
    """Crop original setup figures for the private slide (not for redistribution)."""
    from PIL import Image

    with TemporaryDirectory() as tmp:
        stem = Path(tmp) / "page"
        for key, (sha, page, bounds) in FIGURES.items():
            pdf = args.library / sha[:2] / f"{sha}.pdf"
            subprocess.run(
                [
                    "pdftoppm",
                    "-f",
                    str(page),
                    "-l",
                    str(page),
                    "-r",
                    "170",
                    "-png",
                    "-singlefile",
                    str(pdf),
                    str(stem),
                ],
                check=True,
            )
            with Image.open(stem.with_suffix(".png")) as image:
                save(image.crop(tuple(c * 2 for c in bounds)), ASSETS, key)
        photo = Path(tmp) / "nss.jpg"
        subprocess.run(
            ["curl", "-fLsS", "--max-time", "15", "-o", str(photo), NSS_PHOTO], check=True
        )
        with Image.open(photo) as image:
            save(image.crop((0, 0, 133, 113)), ASSETS, "nss")


AVQ_DOC = """Build the AVQ slide; no waveform is written or redistributed.

Run `constant-avq-extract OUTPUT.npz` on uni-cpu with the project environment. Then run
`constant-avq-plot OUTPUT.npz PART-000.jsonl.gz` locally; use the reviewed `tracks/part-000.jsonl.gz`
from R2 `artifacts/multiscale_reviewed_order_c7f73e94/`.
Extract the separate local evidence with `constant-avq-witness WITNESS.npz` from the
repo root on uni-cpu; pass `--witness WITNESS.npz` to `constant-avq-plot`.
"""
KEY = "S1_seq2"
RELEASE = "497ea2c5828a6cac19dc23ceabe3e1c4340725265ad99c06bc0218108797cd10"
PARENT = "a37840cace1ef87cabcb6c1a3432c67ca942db12611bcca8bd9a782c88622caf"
WITNESS = Path("results/rig_four_panel/avq/records.json")


def read_pcm():
    from data_processing import recording_annotations as ra

    release = ra.open_release(version=RELEASE)
    assert release.index("AVQ").version == PARENT
    audio = ra.load_frame("AVQ", KEY, release=release)["audio"]
    fs, pcm = audio.tindex.sr, np.asarray(audio.data)
    assert pcm.shape == (8, 5_292_000) and fs == 44_100
    return pcm, fs


def extract_witness(out, records):
    """Record the second-harmonic peaks near corroborated acoustic rates."""
    from scipy import fft, signal

    row = next(r for r in json.loads(records.read_text()) if r["key"] == KEY)
    assert row["parent_version"] == PARENT and row["evidence_class"] == "corroborated"
    assert len(row["rates_rps"]) == 4 and all(2 in orders for orders in row["orders"])
    x, fs = read_pcm()
    t = row["time_s"]
    local = signal.resample_poly(x[:, round((t - 1) * fs) : round((t + 1) * fs)], 1, 3, axis=-1)
    sr = fs / 3
    n = local.shape[-1]
    nfft = fft.next_fast_len(8 * n, real=True)
    hz = fft.rfftfreq(nfft, d=1 / sr)
    z = fft.rfft(local * np.hanning(n).astype(np.float32), nfft, axis=-1)
    p = np.mean(np.abs(z) ** 2, axis=0)
    band = (hz >= 154) & (hz <= 201)
    f, db = hz[band], 10 * np.log10(np.maximum(p[band] / p[band].max(), 1e-10))
    peaks, _ = signal.find_peaks(db, prominence=3)
    rates = np.asarray(row["rates_rps"])
    matched = []
    for predicted in 2 * rates:
        i = peaks[np.argmin(abs(f[peaks] - predicted))]
        assert abs(f[i] - predicted) < 0.7
        matched.append(i)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        time=t,
        support=[row["start_s"], row["end_s"]],
        rates=rates,
        hz=f,
        db=db,
        peak_hz=f[matched],
        peak_db=db[matched],
    )
    print(f"{t:g} s, rates {rates}, measured second harmonics {f[matched]}")


def extract(out):
    from scipy import fft, signal

    from experiments.static_rig import multiscale as ms

    x, fs = read_pcm()
    duration = x.shape[1] / fs
    x, factor = ms._resample(x, fs, duration, [])
    fs /= factor
    lines = ms._lines(x, fs)
    roots = ms._joint(lines, 4, 2, [])
    selected = sorted(
        (float(lines.hz[cell]), i) for i, root in enumerate(roots) for cell in root.cells
    )

    # Power-mean raw spectrum, not the picker's whitened/prominence score.
    n = x.shape[1]
    nfft = fft.next_fast_len(2 * n, real=True)
    df = fs / nfft
    bins = round(1600 / df) + 1
    window = signal.windows.hann(n, sym=False).astype(np.float32)
    power = np.zeros(bins, dtype=np.float32)
    for mic in x:
        power += np.abs(fft.rfft(window * mic, nfft)[:bins]) ** 2
    db = 10 * np.log10(np.maximum(power / power.max(), 1e-10))
    # Keep the actual raw level at each picked frequency. Store a compact
    # envelope for drawing the same spectrum at slide resolution.
    hz = np.arange(bins) * df
    pick_hz, pick_root = np.asarray([(f, i) for f, i in selected if f <= hz[-1]]).T
    pick_db = np.interp(pick_hz, hz, db)
    step = 16
    bins = bins // step * step
    env_hz = hz[:bins].reshape(-1, step).mean(axis=1)
    env_db = db[:bins].reshape(-1, step).max(axis=1)

    # Same recording and original clock, power averaged over the eight mics.
    win = round(2 * fs)
    tf = None
    for mic in x:
        f, t, z = signal.stft(
            mic,
            fs,
            window="hann",
            nperseg=win,
            noverlap=win - round(fs / 4),
            nfft=65536,
            boundary=None,
            padded=False,
        )
        band = (f >= 74) & (f <= 103)
        power = np.abs(z[band]) ** 2
        tf = power if tf is None else tf + power
    tf = 10 * np.log10(np.maximum(tf / tf.max(), 1e-10))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        t=t,
        f=f[band],
        tf=tf.astype(np.float32),
        hz=env_hz,
        db=env_db,
        peak_hz=pick_hz,
        peak_db=pick_db,
        peak_root=pick_root.astype(int),
        roots=[p.rate for p in roots],
        duration=duration,
    )
    print(
        f"{KEY}: {duration:g} s; full-run rates {[p.rate for p in roots]}; picked peaks {selected}"
    )


def plot(derived, part, witness, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with gzip.open(part, "rt") as f:
        row = next(r for r in map(json.loads, f) if r["dataset"] == "AVQ" and r["key"] == KEY)
    with np.load(derived) as data:
        v = dict(data)
    with np.load(witness) as data:
        local = dict(data)
    assert row["parent_version"] == PARENT
    assert row["duration_s"] == v["duration"]
    root = row["track"]["diagnostics"]["full_span_fft"]["spectra"][0]
    np.testing.assert_allclose(v["roots"], root["rates_rps"], rtol=0, atol=1e-5)

    ink, quiet, grid = "#162940", "#526881", "#dae2eb"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": quiet,
            "ytick.color": quiet,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9aaebd",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )
    fig = plt.figure(figsize=(12, 5.22), dpi=160, facecolor="white")
    time = fig.add_axes([0.070, 0.533, 0.514, 0.380])
    tracks = fig.add_axes([0.070, 0.157, 0.514, 0.269], sharex=time)
    local_fft = fig.add_axes([0.677, 0.582, 0.306, 0.331])
    full_fft = fig.add_axes([0.677, 0.150, 0.306, 0.295])

    time.pcolormesh(
        v["t"],
        v["f"],
        v["tf"],
        shading="nearest",
        cmap="inferno",
        vmin=-44,
        vmax=-4,
        rasterized=True,
    )
    time.set_facecolor("#110918")
    time.set(
        xlim=(0, 120),
        ylim=(76, 101),
        ylabel="Frequency (Hz)",
        yticks=[80, 85, 90, 95, 100],
        title="Recorded spectrogram · shaft-frequency band",
    )
    time.tick_params(axis="x", labelbottom=False, bottom=False)
    time.axvspan(*local["support"], facecolor="white", alpha=0.18)
    time.axvline(float(local["time"]), color="white", alpha=0.8, lw=1, ls="--")

    tr = row["track"]
    t = np.asarray(tr["times_s"])
    speed = np.asarray(tr["rates_rps"], dtype=float)
    ids = np.asarray(tr["track_id"], dtype=object)
    state = np.asarray(tr["provenance"])
    palette = ["#286da8", "#a2440c", "#67459b", "#087467", "#487681", "#8c365e"]
    counts = Counter(track for track in ids.flat if track is not None)
    colors = {
        track: palette[k] if k < len(palette) else quiet
        for k, (track, _) in enumerate(counts.most_common())
    }
    (i_focus,) = np.flatnonzero(t == float(local["time"]))
    slots = np.argsort(speed[i_focus])
    np.testing.assert_allclose(speed[i_focus, slots], local["rates"], rtol=0, atol=0.05)
    focus = [colors[tid] for tid in ids[i_focus, slots]]
    for track, color in colors.items():
        ix, jx = np.where(ids == track)
        breaks = np.flatnonzero(np.diff(ix) > 1) + 1
        for subset in np.split(np.arange(len(ix)), breaks):
            i, j = ix[subset], jx[subset]
            tracks.plot(t[i], speed[i, j], color=color, lw=1.05, alpha=0.64, zorder=2)
        for mode, mark, size, opts in [
            ("measured", "o", 8.0, {"facecolors": color, "edgecolors": "none"}),
            (
                "track_supported",
                "o",
                10.5,
                {"facecolors": "white", "edgecolors": color, "linewidths": 0.65},
            ),
            ("interpolated", "x", 20, {"color": color, "linewidths": 1.0}),
        ]:
            mask = state[ix, jx] == mode
            tracks.scatter(
                t[ix[mask]], speed[ix[mask], jx[mask]], s=size, marker=mark, zorder=3, **opts
            )
    tracks.axvspan(*local["support"], color="#e3f3ef", zorder=0)
    tracks.axvline(float(local["time"]), color="#087467", lw=1, ls="--", zorder=2)
    tracks.scatter(
        np.full(4, float(local["time"])),
        local["rates"],
        c=focus,
        marker="D",
        s=22,
        edgecolors="white",
        linewidths=0.4,
        zorder=4,
    )
    tracks.set(
        xlabel="Time into recording (s)",
        ylabel="Speed (rev/s)",
        ylim=(76, 101),
        yticks=[80, 85, 90, 95, 100],
        xticks=[0, 20, 40, 60, 80, 100, 120],
        title="Acoustic rotor estimates",
    )
    tracks.grid(color=grid, linewidth=0.7)
    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=m,
            markersize=5.5,
            color=quiet,
            markerfacecolor=fc,
            label=label,
        )
        for label, m, fc in [
            ("Local evidence", "o", quiet),
            ("Harmonic order inferred", "o", "white"),
            ("Interpolated", "x", "none"),
        ]
    ]
    tracks.legend(
        handles=handles,
        ncol=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.29),
        fontsize=9,
        columnspacing=1.1,
    )

    local_fft.plot(local["hz"], local["db"], color="#62778d", lw=0.95)
    local_fft.scatter(
        local["peak_hz"],
        local["peak_db"],
        c=focus,
        marker="D",
        s=31,
        edgecolors="white",
        linewidths=0.45,
        zorder=4,
    )
    for i, (f, db, rate) in enumerate(
        zip(local["peak_hz"], local["peak_db"], local["rates"], strict=True)
    ):
        lx, ly = ((0.11, 0.81), (0.31, 0.68), (0.52, 0.81), (0.88, 0.58))[i]
        local_fft.annotate(
            f"{rate:.2f}",
            (f, db),
            xytext=(lx, ly),
            textcoords="axes fraction",
            ha="center",
            va="center",
            color=focus[i],
            fontsize=10,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": focus[i], "lw": 0.75},
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
        )
    local_fft.set(
        xlim=(156, 201),
        ylim=(-38, 8),
        ylabel="dB re peak",
        yticks=[-30, -20, -10, 0],
        xticks=[160, 170, 180, 190, 200],
        title=f"2 s FFT at {float(local['time']):g} s · shaft labels in rev/s",
        xlabel="Second-harmonic frequency (Hz)",
    )

    full_fft.plot(v["hz"], v["db"], color="#8495a8", lw=0.8)
    for k, color in enumerate(("#087467", "#b0501d")):
        pk = v["peak_root"] == k
        full_fft.scatter(
            v["peak_hz"][pk],
            v["peak_db"][pk],
            c=color,
            s=22,
            marker=("o", "D")[k],
            edgecolors="white",
            linewidths=0.35,
            zorder=3,
        )
    for ax in (local_fft, full_fft):
        ax.grid(color=grid, linewidth=0.7)
        ax.set_axisbelow(True)
    full_fft.set(
        xlim=(60, 1450),
        ylim=(-56, 2),
        ylabel="dB re peak",
        yticks=[-45, -30, -15, 0],
        xticks=[100, 400, 700, 1000, 1300],
        title="Full 120 s FFT · two spacings picked",
        xlabel="Frequency (Hz)",
    )
    full_fft.legend(
        handles=[
            Line2D([], [], linestyle="none", marker=m, color=c, label=f"{v['roots'][k]:.1f} Hz")
            for k, (m, c) in enumerate((("o", "#087467"), ("D", "#b0501d")))
        ],
        loc="upper right",
        fontsize=8.8,
        framealpha=0.94,
    )
    fig.savefig(out, dpi=160, pil_kwargs={"optimize": True})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="cmd", required=True)

    def command(name, run, doc=None):
        doc = doc or inspect.getdoc(run)
        sub = commands.add_parser(
            name,
            help=doc.splitlines()[0],
            description=doc,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        sub.set_defaults(run=run)
        return sub

    command("stationary", stationary)
    command("listening", listening)
    metrics = command(
        "joint-metrics", lambda args: joint_metrics(args, metrics), inspect.getdoc(joint_metrics)
    )
    metrics.add_argument("--flight", action="append", default=[], metavar="RIG=TSV")
    maps = command("joint-maps", joint_maps)
    maps.add_argument("--flight-fits", required=True, type=Path)
    maps.add_argument(
        "--d3-fit", type=Path, default=FLIGHT_FITS / "d3set_25_oct/proposed/ours_matched/fit.json"
    )
    command("predictor-clip", predictor_clip).add_argument("dump_dir", type=Path)
    d3 = command("d3set", d3set)
    d3.add_argument("paper_pdf", type=Path)
    d3.add_argument("flight_directory", type=Path)
    setups = command("constant-setups", constant_setups)
    setups.add_argument("--library", type=Path, default=Path.home() / "shared/bibliography/pdfs")
    ext = command(
        "constant-avq-extract",
        lambda args: extract(args.output),
        "AVQ slide, uni-cpu: full-run spectra and picked peaks from the PCM.\n\n" + AVQ_DOC,
    )
    ext.add_argument("output", type=Path)
    wit = command(
        "constant-avq-witness",
        lambda args: extract_witness(args.output, args.records),
        f"AVQ slide, uni-cpu: {inspect.getdoc(extract_witness)}\n\n{AVQ_DOC}",
    )
    wit.add_argument("output", type=Path)
    wit.add_argument("--records", type=Path, default=WITNESS)
    plot_cmd = command(
        "constant-avq-plot",
        lambda args: plot(args.derived, args.part, args.witness, args.output),
        "AVQ slide, local: draw the evidence figure from both extracts and the reviewed tracks.\n\n"
        + AVQ_DOC,
    )
    plot_cmd.add_argument("derived", type=Path)
    plot_cmd.add_argument("part", type=Path)
    plot_cmd.add_argument("--witness", type=Path, required=True)
    plot_cmd.add_argument("--output", type=Path, default=ASSETS / "constant-avq-evidence.png")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
