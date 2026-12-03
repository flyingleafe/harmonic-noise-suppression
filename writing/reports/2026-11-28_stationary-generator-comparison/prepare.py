"""Join the reviewed stationary ledgers, score receipts and parameter atlases for Quarto."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
import struct
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CAMPAIGN = REPO / "results/stationary_generator_comparison"
BANK = REPO / "results/stationary_all/bank"
ASSETS = HERE / "assets"
PRIVATE_RIGS = {
    "3dr_iris",
    "agh",
    "agh_motor4",
    "avq",
    "dregon",
    "f330",
    "f450",
    "kuleuven",
    "maverick",
    "nss",
    "salford",
}
PRIVATE_SYNTHS = {
    "ours_matched",
    "ours_coherent",
    "ours_deployed",
    "yang2025",
    "yang2025_phase",
    "lee2026_gp",
    "lee2026_gp_colored",
    "doerfler2026_eone",
    "doerfler2026_ptr",
    "doerfler2026_hpn",
    "renault2023_piano",
}
PATH_KEY = re.compile(r"[a-zA-Z0-9_.-]+\Z")


def load(path):
    return json.loads(path.read_bytes())


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Published digest disagrees with {rel(path)}")
    return data


def tsv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def rel(path):
    return str(path.relative_to(REPO))


def write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    )


def write_embed(path, report):
    # Escaping literal '<' keeps dataset names out of the HTML parser.
    payload = json.dumps(
        report, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    path.write_text(f'<script id="stationary-data" type="application/json">{payload}</script>\n')


def assert_table(path, rows):
    if tsv(path) != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError(f"TSV and final analysis JSON disagree: {rel(path)}")


def exposure(rows, sr=None):
    return dict(
        windows=len(rows),
        originals=len({r["key"] for r in rows}),
        settings=len({str(r.get("setting", r["key"])) for r in rows}),
        seconds=sum(r["n_samples"] / sr if sr else r["end_s"] - r["start_s"] for r in rows),
    )


def staged_support(rig, spec):
    if rig == "dregon":
        path = CAMPAIGN / "input/dregon/manifest.json"
        rows = [r for r in load(path) if r["split"] == "fit"]
    elif rig == "avq":
        path = REPO / "results/stationary_all/avq/evaluation/source-manifest.json"
        rows = [r for r in load(path) if r["split"] == "fit"]
    else:
        path = BANK.parent / rig / "fit_manifest.json"
        rows = load(path)["fit_supports"]
    exp = exposure(rows)
    if not rows or exp["originals"] != (1 if rig == "dregon" else len(spec["fit_keys"])):
        raise ValueError(f"Fit support and catalog disagree: {rig}")
    return exp | {
        "path": rel(path),
        "shared_originals": sorted({r["key"] for r in rows} & set(spec["test_keys"])),
    }


def details(rig, method, scored, spec):
    if method in {"ours_matched", "ours_coherent"}:
        path = (
            CAMPAIGN / "fits/ours_matched/dregon/fit_metrics.json"
            if rig == "dregon"
            else REPO / "results" / spec["source_payload"]
        )
        return {
            "path": rel(path),
            "description": "v4 calibration uses the staged fit supports; the coherence toggle does not refit.",
        }
    if method == "ours_deployed":
        return {
            "path": rel(BANK / spec["payload"]),
            "description": "Historical DREGON bank fit: 20 isolated-motor originals over five settings; combined-rig response/downwash calibrated at one all-on speed. Not the matched exposure.",
        }
    folder = CAMPAIGN / "fits" / method / rig
    path = folder / ("fit_receipt.json" if method.startswith("doerfler") else "fit.json")
    if not path.is_file() and not scored:
        return None
    fit = load(path)
    out = {"path": rel(path), "status": fit["status"], "reason": fit.get("reason")}
    if method.startswith("doerfler"):
        inv, frame = fit["training_supports"], fit["framing"]
        sr = fit["sample_rate"]
        out |= dict(
            staged_windows=len(inv),
            used_windows=sum(s["used_samples"] > 0 for s in inv),
            used_s=sum(s["used_samples"] for s in inv) / sr,
            exposure_s=sum(s["exposure_samples"] for s in inv) / sr,
            windows=fit.get("native_windows", 0),
            shortest_s=frame["minimum_samples"] / sr,
            piece_s=frame["used_piece_samples"] / sr if frame["used_piece_samples"] else None,
            updates=fit.get("optimizer_updates"),
            update_unit=fit.get("optimizer_update_unit"),
            description="Unique covered source seconds and window exposure before optimizer repeats; overlap can increase exposure.",
        )
    elif method == "renault2023_piano":
        inv = fit["supports"]
        out["staged_windows"] = len(inv)
        if fit["status"] == "completed":
            sr, pipe = inv[0]["sample_rate"], fit["pipeline"]
            out |= dict(
                used_windows=len(inv),
                used_s=sum(s["n_samples"] - s["native_tail_samples"] for s in inv) / sr,
                exposure_s=sum(s["segments_per_mic"] for s in inv) * pipe["segment_samples"] / sr,
                windows=sum(s["segments_per_mic"] for s in inv),
                piece_s=pipe["segment_samples"] / sr,
                updates=fit["optimizer_updates"],
                update_unit="by phase",
                description="50%-overlap source crops per microphone; exposure does not multiply by microphones or optimizer repeats.",
            )
    elif method.startswith("lee"):
        out |= dict(
            staged_windows=len(fit["train_supports"]),
            geometry=fit.get("geometry_eligibility"),
            piece_s=fit.get("selected_frame_s"),
            description=fit.get("harmonic_cap_rule"),
        )
        if fit.get("native_report"):
            frames = fit["native_report"]["frame_manifest"]
            out |= dict(
                windows=frames["selected_frames"],
                candidate_windows=frames["eligible_frames"],
                exposure_s=sum(f["duration_s"] for f in frames["frames"] if f["selected"]),
            )
    else:
        out |= dict(staged_windows=len(fit["train_supports"]), description=fit["frame_policy"])
        if fit.get("native_report"):
            segments = fit["calibration_segments"]
            out.update(
                windows=len(segments),
                exposure_s=sum(s["n_samples"] for s in segments) / fit["render_sr"],
            )
    return out


def trim_atlas(block):
    # Preserve native covariances, distances and diagnoses; omit intermediate duplicates.
    fields = (
        "key",
        "title",
        "description",
        "status",
        "included",
        "omitted",
        "columns",
        "native_columns",
        "constant_columns",
        "native_rows",
        "sensitivity",
    )
    b = {k: block[k] for k in fields if k in block}
    if block["status"] == "fit":
        b["gaussian"] = block["gaussian"]
        b["mds"] = {
            k: v for k, v in block["mds"].items() if k not in {"standardized_rows", "loadings"}
        }
    return b


def read_atlas(methods):
    root = CAMPAIGN / "atlas"
    ledger = {
        name: digest
        for digest, name in (
            r.split(maxsplit=1) for r in (root / "SHA256SUMS").read_text().splitlines()
        )
    }

    def atlas_json(name):
        return json.loads(checked_bytes(root / name, ledger[name]))

    v4 = atlas_json("v4_atlas.json")
    comp = atlas_json("comparison_atlas.json")
    families = {
        "v4": {
            "title": "v4 · frozen calibration bank",
            "blocks": [trim_atlas(b) for b in v4["blocks"]],
            "path": rel(root / "v4_atlas.json"),
        }
    }
    for method in methods:
        if method.startswith("ours_"):
            continue
        path = root / "families" / f"{method}.json"
        fam = atlas_json(f"families/{method}.json")
        families[method] = {k: fam[k] for k in ("title", "status", "reason")} | {
            "path": rel(path),
            "blocks": [trim_atlas(b) for b in fam["blocks"]],
        }
    known = {b["key"] for f in families.values() for b in f["blocks"]}
    pairs = comp["homologous_bpf_distance_agreement"]
    if any(p[k] not in known for p in pairs for k in ("block_a", "block_b")):
        raise ValueError("A cross-family diagnostic refers to an absent atlas block")
    sens = v4["sensitivities"]
    return {
        "airframes": v4["airframes"],
        "notes": v4["notes"],
        "families": families,
        "pairs": pairs,
        "published_plot": rel(root / "comparison_parameter_atlas.svg"),
        "definitions": {
            k: v4["evidence"][k]
            for k in ("common_band_hz", "floor_edges_hz", "native_floor_knots_hz", "bpf_multiples")
        },
        "sensitivities": {
            "Include confounded absolute level": {
                "v4_native_floor": sens["native_floor_with_confounded_absolute_level"][
                    "distance_change"
                ]
            },
            "Use narrower 250–3,000 Hz support": sens["floor_band_250_to_3000_hz"][
                "distance_changes"
            ],
            "Replace historical DREGON with matched refit": sens[
                "replace_historical_dregon_with_matched"
            ]["distance_changes"],
        },
    }


def series(curve):
    return [[round(v, 2) for v in curve[k]] for k in ("f_hz", "mic_mean_psd_dbfs_hz")]


def preview_files(rigs, path, predictions, refs, allowed_rigs, allowed_methods, out):
    # The scorer writes previews only for the first manifest test, not the first
    # method/rig success. Bind each candidate to the first matched score ID.
    for rig in rigs:
        if rig not in allowed_rigs or re.fullmatch(PATH_KEY, rig) is None:
            continue
        first = refs[rig][0]
        if "audrok" in first["dataset"].casefold() or "audrok" in first["key"].casefold():
            continue
        present = {(r["method"], r["id"]) for r in predictions if r["rig"] == rig}
        for method in allowed_methods | ({"real"} if rig != "kuleuven" and present else set()):
            if re.fullmatch(PATH_KEY, method) is None or (
                method != "real" and (method, first["id"]) not in present
            ):
                continue
            file = path.parent / "listen" / rig / f"{method}.wav"
            if file.is_file():
                out.setdefault(rig, {"id": first["id"], "methods": {}})["methods"].setdefault(
                    method, rel(file)
                )


def read_spectrograms(clips, table):
    """Bind the render-time image set to exactly the compared source clips and draws."""
    path = CAMPAIGN / "spectrograms/spectrograms.json"
    if not path.is_file():
        raise FileNotFoundError(
            "Fetch the reviewed clip spectrograms with "
            "`python scripts/r2sync.py pull stationary_generator_comparison/spectrograms`"
        )
    spec = load(path)
    if (
        spec["schema"] != "stcmp-spectrograms/1"
        or spec["by_clip_sha256"] != hashlib.sha256(table.read_bytes()).hexdigest()
        or spec["clips"].keys() != clips.keys()
    ):
        raise ValueError("Spectrograms do not describe this score release")
    for rig, group in clips.items():
        pictures = spec["clips"][rig]
        if pictures.keys() != group.keys():
            raise ValueError(f"{rig}: spectrogram and validation clip sets differ")
        for ident, clip in group.items():
            s = pictures[ident]
            expected = {"real", *clip["methods"]}
            if (
                s["images"].keys() != expected
                or s["start_s"] != clip["start_s"]
                or s["end_s"] != clip["end_s"]
                or not s["db_min"] < s["db_max"]
            ):
                raise ValueError(f"{rig}/{ident}: unmatched methods, time interval or colour scale")
            width, height = len(s["times_s"]), len(s["freqs_hz"])
            if (
                width < 1
                or height < 2
                or not all(a < b for a, b in zip(s["freqs_hz"], s["freqs_hz"][1:]))
                or not all(a < b for a, b in zip(s["times_s"], s["times_s"][1:]))
                or not (0 <= s["times_s"][0] <= s["times_s"][-1] <= clip["end_s"] - clip["start_s"])
            ):
                raise ValueError(f"{rig}/{ident}: invalid spectrogram coordinates")
            for method, uri in s["images"].items():
                head, _, data = uri.partition(",")
                header = base64.b64decode(data[:32], validate=True)
                if (
                    head != "data:image/png;base64"
                    or header[:8] != b"\x89PNG\r\n\x1a\n"
                    or header[12:16] != b"IHDR"
                    or struct.unpack(">II", header[16:24]) != (width, height)
                ):
                    raise ValueError(f"{rig}/{ident}/{method}: PNG and axes disagree")
    return spec


def assemble(root, canonical):
    catalog = load(BANK / "catalog.json")
    specs = catalog["rigs"] | catalog["additional_configurations"]
    for name, digest in canonical["audit_files"].items():
        checked_bytes(CAMPAIGN / name, digest)
    if canonical["schema"] != "stationary-generator-comparison/1" or (
        canonical["n_reference"],
        canonical["n_scored"],
    ) != (28, 271):
        raise ValueError("Expected the reviewed 28-excerpt, 271-score stationary release")
    if set(canonical["configurations"]) != set(specs) or set(canonical["rigs"]) != set(
        catalog["rigs"]
    ):
        raise ValueError("Final analysis cohort and frozen bank differ")
    for name, key in (
        ("by_drone", "by_drone"),
        ("paired", "paired_full_rig_macro"),
        ("coverage", "coverage"),
        ("missing", "exclusions"),
    ):
        assert_table(root / f"{name}.tsv", canonical[key])
    if canonical["common_complete_primary_macro"]:
        assert_table(root / "common_complete.tsv", canonical["common_complete_primary_macro"])
    by_clip = tsv(root / "by_clip.tsv")
    indexed = {(r["rig"], r["id"], r["method"]): r for r in by_clip}
    seen = {}
    if len(indexed) != len(by_clip):
        raise ValueError("Duplicate clip in final by_clip.tsv")
    methods = canonical["primary"] + canonical["secondary"]
    published = set(methods)
    counts = {(c["rig"], c["method"]): c for c in canonical["coverage"]}
    required = {(r, m) for r in specs for m in methods if m != "ours_deployed" or r == "dregon"}
    if (
        set(counts) != required
        or sum(c["n_scored"] for c in counts.values()) != canonical["n_scored"]
    ):
        raise ValueError("Final method coverage is incomplete")
    refs, clips, private = defaultdict(list), defaultdict(dict), {}
    inputs = []
    for name, expected in canonical["score_files"].items():
        path = CAMPAIGN / name
        data = checked_bytes(path, expected)
        receipt = json.loads(data)
        if receipt["schema"] != "stationary-generator-spectral/1":
            raise ValueError(f"Unknown score receipt: {name}")
        # Receipt batches are immutable; only the reviewed release's methods enter the report.
        predictions = [r for r in receipt["cells"] if r["method"] in published]
        inputs.append((path, receipt["rigs"], predictions))
        for r in predictions:
            if r["method"] == "ours_matched" and r["id"] not in clips[r["rig"]]:
                refs[r["rig"]].append(r)
                keys = (
                    "rig",
                    "id",
                    "dataset",
                    "key",
                    "role",
                    "parent_version",
                    "setting",
                    "start_s",
                    "end_s",
                    "sr",
                    "n_samples",
                    "n_mics",
                    "n_sources",
                    "pcm_sha256",
                    "rates_sha256",
                    "manifest_sha256",
                )
                clips[r["rig"]][r["id"]] = {k: r[k] for k in keys} | {
                    "band_hz": r["metrics"]["band_hz"],
                    "recorded": series(r["ref_curve"]),
                    "methods": {},
                }
    for path, rigs, predictions in inputs:
        for r in predictions:
            k = (r["rig"], r["id"], r["method"])
            if k not in indexed:
                raise ValueError(f"Score absent from final by_clip.tsv: {k}")
            expected = indexed[k]
            metrics = {
                x: r["metrics"][x] for x in ("lsd_db", "third_octave_mae_db", "signed_level_db")
            }
            metrics["common3600_lsd_db"] = r["common3600"]["lsd_db"]
            if any(
                str(r[x]) != expected[x]
                for x in (
                    "key",
                    "setting",
                    "start_s",
                    "end_s",
                    "pcm_sha256",
                    "rates_sha256",
                    "pred_sha256",
                    "n_samples",
                )
            ) or any(float(expected[x]) != v for x, v in metrics.items()):
                raise ValueError(f"Canonical clip score disagrees with receipt: {k}")
            c = clips[r["rig"]][r["id"]]
            if (
                c["recorded"] != series(r["ref_curve"])
                or c["recorded"][0] != series(r["gen_curve"])[0]
            ):
                raise ValueError(f"Spectrum not on the shared native axes: {k}")
            if k in seen:
                if seen[k] != r:
                    raise ValueError(f"Conflicting duplicate score receipt: {k}")
                continue
            seen[k] = r
            c["methods"][r["method"]] = metrics | {
                "psd": series(r["gen_curve"])[1],
                "third_centres": r["metrics"]["third_centers_hz"],
                "third_delta": [round(x, 3) for x in r["metrics"]["third_delta_db"]],
                "receipt": rel(path),
                "fit_sha256": r["fit_sha256"],
                "pred_sha256": r["pred_sha256"],
                "pred_receipt_sha256": r.get("native_pred_receipt_sha256"),
                "geometry": r.get("geometry_tier"),
            }
        preview_files(rigs, path, predictions, refs, PRIVATE_RIGS, PRIVATE_SYNTHS, private)
    if (
        seen.keys() != indexed.keys()
        or len(seen) != canonical["n_scored"]
        or sum(len(c) for c in clips.values()) != canonical["n_reference"]
    ):
        raise ValueError("Canonical reducer contains unmatched score/clip rows")
    inventory = {}
    for rig, spec in specs.items():
        train = staged_support(rig, spec)
        rs = {m: details(rig, m, counts[rig, m]["n_scored"], spec) for g, m in required if g == rig}
        inventory[rig] = {
            k: spec[k]
            for k in (
                "airframe",
                "active_physical_rotors",
                "modeled_sources",
                "microphones",
                "limitations",
                "model_qualification",
                "rotor_correspondence",
                "speed_laws",
                "payload",
                "validation_receipt",
            )
        } | {
            "train": train,
            "test": exposure([dict(c, setting=c["setting"]) for c in clips[rig].values()], 16000),
            "method_fit": rs,
        }
    report = {
        k: canonical[k]
        for k in (
            "rigs",
            "configurations",
            "primary",
            "secondary",
            "n_scored",
            "n_reference",
            "coverage",
            "exclusions",
            "by_drone",
            "paired_full_rig_macro",
            "common_complete_primary_macro",
            "verified_native_fits",
            "verified_native_outcomes",
            "trained_method_configurations",
        )
    }
    report |= dict(
        rig=inventory,
        clips={k: list(v.values()) for k, v in clips.items()},
        atlas=read_atlas(methods),
    )
    report["spectrograms"] = read_spectrograms(clips, root / "by_clip.tsv")
    return report, private


def main():
    root = CAMPAIGN / "analysis"
    canonical = load(root / "analysis.json")
    if any(r["reason"] == "not delivered" or not r["evidence"] for r in canonical["exclusions"]):
        raise ValueError("Refusing to publish an incomplete reducer run")
    report, private = assemble(root, canonical)
    # Audio paths are intentionally separate from the self-contained HTML payload.
    # Never write preview payloads unless the reviewed ledgers and atlas were read successfully.
    ASSETS.mkdir(exist_ok=True)
    write(ASSETS / "private-listen.json", private)
    write_embed(ASSETS / "comparison.inc", report)
    print(
        f"Prepared {canonical['n_scored']} reviewed scores across {canonical['n_reference']} excerpts"
    )


if __name__ == "__main__":
    main()
