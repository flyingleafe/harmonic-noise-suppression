"""Reduce the frozen cross-flight Welch LSD panel from score receipts, without audio.

Sync the named JSON/TSV receipts from R2 before reducing; missing inputs are
errors, not dropped baselines. Use --baseline-only to freeze the standings
before seeing the candidate. comparison.json records every input path and SHA.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

RIGS = ("md2", "november", "d3set")
REFERENCE = "unified_proposed"
CANDIDATE = "conditional_am_pm"
UNIFIED = "crossflight-unified-128"
ADAPTIVE = "crossflight-adam-64s"
SHARED = "crossflight-eone-shared-z32"
JOINT = "crossflight-joint-code-no-response"
HISTORICAL = "supervisor_md2_common"
PAPER = "noise_generator_paper/active/neural_extension_evidence.json"
EXPECTED_RECORDINGS = ("FLY124", "FLY022", "Flights/Validation/23_oct_vol2")
NCLIPS = 16
CLIP_SECONDS = 4
AGG_TOL = 1e-9
# A replay of the same frozen renderer is accepted within 1e-4 dB per clip.
# Don't count floating-point differences below that resolution as acoustic wins.
TIE_TOL = 1e-4
HISTORICAL_ARMS = (
    "stochastic",
    "stochastic_coherent",
    "heutschi2020_regimes",
    "yang2025_regimes",
    "yang2025_phase_regimes",
    "lee2026_gp_regimes",
    "lee2026_gp_colored_regimes",
    "doerfler2026_eone_regimes",
    "doerfler2026_ptr_regimes",
    "doerfler2026_hpn_regimes",
    "renault2023_piano_regimes",
)


class Receipts:
    def __init__(self, root: Path):
        self.root = root
        self.inputs = {}
        self.raw = {}

    def read(self, path: str) -> bytes:
        if path not in self.raw:
            try:
                raw = (self.root / path).read_bytes()
            except FileNotFoundError as exc:
                raise ValueError(f"Missing {path}; sync the exact receipt from R2 first") from exc
            self.inputs[path] = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "r2_uri": f"r2://ml-data/artifacts/{path}",
            }
            self.raw[path] = raw
        return self.raw[path]

    def json(self, path: str) -> dict:
        return json.loads(self.read(path))


@dataclass(frozen=True)
class Panel:
    recording: str
    starts: tuple[float, ...]
    manifest_path: str
    manifest_sha256: str


def numbers(items, label: str) -> tuple[float, ...]:
    values = tuple(float(v) for v in items)
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError(f"{label}: expected finite nonnegative numbers")
    return values


def check_mean(actual: float, values, label: str) -> None:
    if not values or not math.isclose(float(actual), fmean(values), rel_tol=0, abs_tol=AGG_TOL):
        raise ValueError(f"{label}: persisted aggregate does not equal the mean of its scores")


def read_panel(files: Receipts, rig: str, recording: str) -> Panel:
    path = f"{ADAPTIVE}/splits/gracehopper/{rig}/manifest.json"
    data = files.json(path)
    train, val, test = (data["splits"][name] for name in ("train", "val", "test"))
    starts = numbers((clip["start_s"] for clip in test["windows"]), path)
    if (
        data["rig"] != rig
        or data["sample_rate"] != 16000
        or data["clip_seconds"] != CLIP_SECONDS
        or [len(s["windows"]) for s in (train, val, test)] != [16, 4, NCLIPS]
        or train["recording"] != val["recording"]
        or train["recording"] == test["recording"]
        or test["recording"] != recording
        or any(b - a < CLIP_SECONDS - 1e-8 for a, b in zip(starts, starts[1:]))
        or any(
            not math.isclose(clip["end_s"] - clip["start_s"], CLIP_SECONDS, abs_tol=1e-8)
            for clip in test["windows"]
        )
        or data["checks"]["min_gap_train_val_s"] < 2
    ):
        raise ValueError(f"{path}: invalid frozen cross-flight manifest")
    return Panel(recording, starts, path, files.inputs[path]["sha256"])


def field(name, *values):
    present = [v for v in values if v is not None]
    if present and any(v != present[0] for v in present[1:]):
        raise ValueError(f"Conflicting {name}: {present}")
    return present[0] if present else None


def receipt(
    raw: dict,
    config: dict,
    panel: Panel,
    path: str,
    *,
    config_path: str | None = None,
    split_sha: str | None = None,
    inherited: dict | None = None,
    common_scorer: bool = False,
) -> dict:
    """Recover omitted starts only from an artifact-linked matching manifest."""
    inherited = inherited or {}
    digest = field(
        "manifest digest", raw.get("manifest_sha256"), config.get("manifest_sha256"), split_sha
    )
    seed = field("fit seed", raw.get("seed"), config.get("seed"))
    draws = field(
        "draw count",
        raw.get("test_draws"),
        raw.get("draws"),
        config.get("test_draws"),
        config.get("draws"),
        4 if common_scorer else None,
    )
    test_seed = field(
        "test seed",
        raw.get("test_seed"),
        config.get("test_seed"),
        2200 + seed if common_scorer and seed is not None else None,
    )
    band = field("score band", raw.get("score_band_hz"), config.get("score_band_hz"))
    recording = raw.get("test_recording")
    supplied = raw.get("test_start_s")
    from_manifest = supplied is None and digest == panel.manifest_sha256
    starts = panel.starts if from_manifest else numbers(supplied or (), path)
    clips = numbers(raw["test_clip_lsd_db"], path)
    check_mean(raw["test_lsd_db"], clips, path)
    if (supplied is not None or from_manifest) and (
        len(starts) != len(clips) or len(set(starts)) != len(starts)
    ):
        raise ValueError(f"{path}: invalid clip starts or count")

    overlap = set(starts).intersection(panel.starts) if recording == panel.recording else set()
    reasons = []
    if recording != panel.recording:
        reasons.append("different or missing recording")
    if digest != panel.manifest_sha256:
        reasons.append("different or missing split manifest digest")
    if seed != 0 or draws != 4 or test_seed not in (None, 2200):
        reasons.append("unmatched or unknown fit seed / test draws / test seed")
    if band is not None and band != [125, 3600]:
        reasons.append("different score band")
    if set(starts) != set(panel.starts):
        reasons.append("different or missing clip starts")

    return {
        "status": "exact" if not reasons else "partial_or_unverified" if overlap else "unmatched",
        "reasons": reasons,
        "n_test_panel_clips": len(overlap),
        "test_recording": recording,
        "test_start_s": starts,
        "test_clip_lsd_db": clips,
        "test_lsd_db": fmean(clips),
        "test_start_source": panel.manifest_path
        if from_manifest
        else path
        if supplied is not None
        else None,
        "manifest_sha256": digest,
        "result_path": path,
        "config_path": config_path,
        "fit_seed": seed,
        "draws_per_clip": draws,
        "test_seed": test_seed,
        "draw_protocol_source": "published scorer" if common_scorer else "result/config",
        "source_revision": raw.get("source_revision")
        or config.get("source_revision")
        or config.get("source"),
        "source_support": config.get("source_support"),
        "wandb_url": raw.get("wandb_url") or inherited.get("wandb_url"),
        "checkpoint_uri": raw.get("checkpoint_uri") or inherited.get("checkpoint_uri"),
        "selected_epoch": raw.get(
            "best_epoch", raw.get("latent_epoch", inherited.get("best_epoch"))
        ),
    }


def ordinary(files: Receipts, folder: str, panel: Panel, *, candidate: bool = False) -> dict:
    path = f"{folder}/result.json"
    config_path: str | None = f"{folder}/config.json"
    if candidate and not (files.root / config_path).is_file():
        config_path = None
    config = files.json(config_path) if config_path else {}
    return receipt(
        files.json(path), config, panel, path, config_path=config_path, common_scorer=not candidate
    )


def pooled(files: Receipts, folder: str, panels: dict, *, joint=False) -> dict:
    path = f"{folder}/result.json"
    config_path = f"{folder}/config.json"
    result, config = files.json(path), files.json(config_path)
    rows = {}
    for rig, panel in panels.items():
        if joint:
            old = result["test"][rig]
            raw = dict(
                test_recording=old["recording"],
                test_clip_lsd_db=old["clips_db"],
                test_lsd_db=old["lsd_db"],
            )
        else:
            raw = result["rigs"][rig]
        digest = config["manifests" if joint else "split_manifest_sha256"].get(rig)
        rows[rig] = receipt(
            raw,
            config,
            panel,
            path,
            config_path=config_path,
            split_sha=digest,
            inherited=result,
            common_scorer=True,
        )
    if joint:
        check_mean(result["macro_test_lsd_db"], [row["test_lsd_db"] for row in rows.values()], path)
    return rows


def ablations(files: Receipts, panels: dict, shared: dict) -> tuple[dict, dict]:
    path = f"{SHARED}/latent-ablation/result.json"
    config_path = f"{SHARED}/fit/config.json"
    result, config = files.json(path), files.json(config_path)
    encoded, positive = {}, {}
    for rig, panel in panels.items():
        ablation = result[rig]
        published = ablation["published"]
        selected = shared[rig]
        published_scores = numbers(published["test_clip_lsd_db"], f"{path}/{rig}/published")
        check_mean(published["test_lsd_db"], published_scores, f"{path}/{rig}/published")
        # The ablation workflow checked the source config's split hashes, encoded state
        # and published scores before writing. Require the latter link here as well.
        if (
            ablation["positive_epoch"] <= 0
            or ablation["selected_epoch"] != selected["selected_epoch"]
            or len(published_scores) != len(selected["test_clip_lsd_db"])
            or any(
                abs(a - b) > 1e-4 for a, b in zip(published_scores, selected["test_clip_lsd_db"])
            )
        ):
            raise ValueError(f"{path}/{rig}: ablation does not replay the published fit")
        variants = (("encoded", 0, encoded), ("positive", ablation["positive_epoch"], positive))
        for kind, epoch, dest in variants:
            raw = dict(
                ablation[kind], test_recording=selected["test_recording"], latent_epoch=epoch
            )
            dest[rig] = receipt(
                raw,
                config,
                panel,
                path,
                config_path=config_path,
                split_sha=selected["manifest_sha256"],
                inherited=selected,
                common_scorer=True,
            )
            dest[rig]["replayed_result_path"] = selected["result_path"]
    return encoded, positive


def pair(row: dict, reference: dict) -> dict:
    # Always align by recording and timestamp, not array index.
    if row["test_recording"] != reference["test_recording"]:
        raise ValueError("Cannot pair two recordings")
    ref = dict(zip(reference["test_start_s"], reference["test_clip_lsd_db"]))
    delta = {
        t: value - ref[t]
        for t, value in sorted(zip(row["test_start_s"], row["test_clip_lsd_db"]))
        if t in ref
    }
    if not delta:
        raise ValueError("No matching timestamps")
    best, worst = min(delta, key=delta.__getitem__), max(delta, key=delta.__getitem__)
    return {
        "delta_db": fmean(delta.values()),
        "wins": sum(d < -TIE_TOL for d in delta.values()),
        "ties": sum(abs(d) <= TIE_TOL for d in delta.values()),
        "losses": sum(d > TIE_TOL for d in delta.values()),
        "per_clip_delta_db": [{"start_s": t, "delta_db": d} for t, d in delta.items()],
        "best_delta_clip": {"start_s": best, "delta_db": delta[best]},
        "worst_delta_clip": {"start_s": worst, "delta_db": delta[worst]},
    }


def pooled_pairs(pairs: dict) -> dict:
    return {
        "delta_db": fmean(p["delta_db"] for p in pairs.values()),
        **{k: sum(p[k] for p in pairs.values()) for k in ("wins", "ties", "losses")},
    }


def historical(files: Receipts, panel: Panel, reference: dict) -> dict:
    """Separate MD2-only common-band replays from the matched three-rig fits."""
    paper = files.json(PAPER)
    out = {}
    for arm in HISTORICAL_ARMS:
        path = f"{HISTORICAL}/{arm}.tsv"
        source = list(csv.DictReader(io.StringIO(files.read(path).decode()), delimiter="\t"))
        by_id = {row["id"]: row for row in source}
        if len(by_id) != len(source) or any(
            row["method"] != arm or int(row["draws"]) != 4 for row in source
        ):
            raise ValueError(f"{path}: duplicate clip or incompatible method/draws")
        keys = [f"md2:{panel.recording}@{t:.3f}+{CLIP_SECONDS}" for t in panel.starts]
        if not by_id.keys() >= set(keys):
            raise ValueError(f"{path}: missing expected FLY124 test windows")
        clips = numbers((by_id[k]["common3600_lsd_db"] for k in keys), path)
        row: dict = dict(
            rig="md2",
            status="test_clips_only_different_fit_protocol",
            test_recording=panel.recording,
            test_start_s=panel.starts,
            test_clip_lsd_db=clips,
            test_lsd_db=fmean(clips),
            draws_per_clip=4,
            result_path=path,
            n_test_panel_clips=len(clips),
            original_n_clips=len(source),
        )
        row["vs_unified_adam"] = pair(row, reference)
        # Preserve the original wide-band receipt separately, never compare it to common-band LSD.
        old = paper["method_sources"].get(arm)
        if old:
            _, job, rel = old["raw_path"].split("/", 2)
            row["archived_wide_band"] = {
                "r2_uri": f"r2://omnirun-artifacts/{job}/outputs/{rel}",
                "reported_raw_sha256": old["sha256"],
                "reported_cruise_lsd": paper["statistics"][arm]["cruise"]["metrics"]["lsd_db"],
            }
        out[arm] = row
    return out


def summarize(arms: dict, candidate: str | None) -> dict:
    reference = arms[REFERENCE]
    if not all(reference[r]["status"] == "exact" for r in RIGS):
        raise ValueError("The unified proposed reference does not match the frozen panel")
    methods = {}
    for arm, rows in arms.items():
        exact = [r for r in RIGS if rows[r]["status"] == "exact"]
        complete = len(exact) == len(RIGS)
        pairs = {r: pair(rows[r], reference[r]) for r in exact}
        methods[arm] = {
            "rigs": rows,
            "exact_rigs": exact,
            "vs_unified_adam_by_rig": pairs,
            "macro_test_lsd_db": fmean(rows[r]["test_lsd_db"] for r in RIGS) if complete else None,
            "macro_vs_unified_adam": pooled_pairs(pairs) if complete else None,
        }
    rank = sorted(
        (a for a in arms if a != candidate and methods[a]["macro_test_lsd_db"] is not None),
        key=lambda a: (methods[a]["macro_test_lsd_db"], a),
    )
    envelope = {}
    for r in RIGS:
        eligible = {
            a: rows[r]
            for a, rows in arms.items()
            if a != candidate and rows[r]["status"] == "exact"
        }
        score = min(v["test_lsd_db"] for v in eligible.values())
        envelope[r] = {
            "test_lsd_db": score,
            "methods": sorted(
                a for a, v in eligible.items() if abs(v["test_lsd_db"] - score) <= TIE_TOL
            ),
        }
    report = {
        "paired_tie_tolerance_db": TIE_TOL,
        "methods": methods,
        "ranked_complete_baselines": rank,
        "strongest_single_baseline": {
            "method": rank[0],
            "macro_test_lsd_db": methods[rank[0]]["macro_test_lsd_db"],
        },
        "per_rig_baseline_envelope": envelope,
        "envelope_macro_test_lsd_db": fmean(row["test_lsd_db"] for row in envelope.values()),
    }
    if candidate:
        by_baseline = {}
        for arm, rows in arms.items():
            if arm == candidate:
                continue
            pairs = {
                r: pair(arms[candidate][r], rows[r])
                for r in RIGS
                if arms[candidate][r]["status"] == rows[r]["status"] == "exact"
            }
            by_baseline[arm] = dict(
                by_rig=pairs, macro=pooled_pairs(pairs) if len(pairs) == len(RIGS) else None
            )
        report["candidate_vs_baselines"] = by_baseline
        differences = {
            r: arms[candidate][r]["test_lsd_db"] - envelope[r]["test_lsd_db"]
            for r in RIGS
            if arms[candidate][r]["status"] == "exact"
        }
        report["candidate_vs_envelope"] = dict(
            by_rig_delta_db=differences,
            macro_delta_db=fmean(differences.values()) if len(differences) == len(RIGS) else None,
        )
    return report


def reduce(root: Path, group: str, *, baseline_only=False) -> dict:
    files = Receipts(root)
    panels = {r: read_panel(files, r, recording) for r, recording in zip(RIGS, EXPECTED_RECORDINGS)}
    arms = {
        method: {r: ordinary(files, f"{campaign}/{r}/{arm}", panel) for r, panel in panels.items()}
        for method, campaign, arm in (
            (REFERENCE, UNIFIED, "proposed"),
            ("unified_coloured_gp", UNIFIED, "gp"),
            ("adaptive_proposed", ADAPTIVE, "proposed"),
            ("adaptive_coloured_gp", ADAPTIVE, "gp"),
            ("independent_eone", ADAPTIVE, "eone"),
        )
    }
    for rig, row in arms[REFERENCE].items():
        support = row["source_support"] or {}
        if (support.get("k_max"), support.get("nominal_params")) != (128, 953):
            raise ValueError(f"{rig}: expected the 128-order, 953-coordinate unified reference")
    arms["yang_integer"] = {
        r: receipt(
            files.json(f"crossflight-yang-64s/{r}/result.json"),
            {},
            panel,
            f"crossflight-yang-64s/{r}/result.json",
            common_scorer=True,
        )
        for r, panel in panels.items()
    }
    selected = pooled(files, f"{SHARED}/fit", panels)
    arms["shared_eone_selected"] = selected
    encoded, positive = ablations(files, panels, selected)
    arms["shared_eone_encoder_response"] = encoded
    arms["shared_eone_positive_refinement"] = positive
    arms["shared_eone_encoder_no_response"] = pooled(files, f"{SHARED}-no-response/fit", panels)
    arms["joint_code_eone"] = pooled(files, f"{JOINT}/fit/eone", panels, joint=True)
    arms["joint_code_ddsp_piano"] = pooled(files, f"{JOINT}/fit/piano", panels, joint=True)
    if not baseline_only:
        arms[CANDIDATE] = {
            r: ordinary(files, f"{group}/{r}/proposed", panel, candidate=True)
            for r, panel in panels.items()
        }
    return {
        "schema": "crossflight-polar-compare/1",
        "group": group,
        "candidate": None if baseline_only else CANDIDATE,
        "reference": REFERENCE,
        "metric": "Welch LSD 125–3600 Hz, dB, mean of microphone/draw scores per clip; lower is better",
        "delta_definition": "method minus comparator on the same clip; negative is better",
        "pairing_note": "Paired by clip, not stochastic draw; one fit seed and one test flight per rig.",
        "macro_definition": "equal-rig mean; complete exact panel only, not a population estimate",
        "panel": {
            r: dict(
                test_recording=p.recording,
                test_start_s=p.starts,
                clip_seconds=CLIP_SECONDS,
                manifest_path=p.manifest_path,
                manifest_sha256=p.manifest_sha256,
            )
            for r, p in panels.items()
        },
        **summarize(arms, None if baseline_only else CANDIDATE),
        "md2_only_historical_replays": historical(files, panels["md2"], arms[REFERENCE]["md2"]),
        "excluded_paper_protocols": {
            "md2_native_125_to_7200_hz": "Different Welch band; neither the 26-clip score nor its cruise aggregate is ranked.",
            "november_paper": "Within-recording evaluation on FLY018/FLY022, not FLY018 to frozen FLY022 windows.",
            "d3set_paper": "Within-recording 25 Oct at 8 kHz, not the 31 Oct to 23 Oct 16-kHz panel.",
            "stationary_and_other_flights": "Different recordings (including DREGON) and/or windows.",
            "crossflight_listening": "Replays the training recording's four selection-validation clips, not test scores.",
        },
        "inputs": files.inputs,
    }


def table(report: dict) -> str:
    output = io.StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(
        (
            "method",
            "rig",
            "coverage",
            "test_lsd_db",
            "delta_vs_unified_db",
            "clip_wins",
            "clip_ties",
            "clip_losses",
            "best_delta_start_s",
            "best_delta_db",
            "worst_delta_start_s",
            "worst_delta_db",
        )
    )

    def line(arm, rig, row, paired):
        best = paired.get("best_delta_clip", {})
        worst = paired.get("worst_delta_clip", {})
        writer.writerow(
            (
                arm,
                rig,
                row["status"],
                row["test_lsd_db"],
                paired.get("delta_db"),
                paired.get("wins"),
                paired.get("ties"),
                paired.get("losses"),
                best.get("start_s"),
                best.get("delta_db"),
                worst.get("start_s"),
                worst.get("delta_db"),
            )
        )

    order = report["ranked_complete_baselines"]
    for arm in [*order, *(a for a in report["methods"] if a not in order)]:
        scores = report["methods"][arm]
        for rig, row in scores["rigs"].items():
            line(arm, rig, row, scores["vs_unified_adam_by_rig"].get(rig, {}))
        macro = scores["macro_test_lsd_db"]
        row = {"test_lsd_db": macro, "status": "exact" if macro is not None else "unranked"}
        line(arm, "macro", row, scores["macro_vs_unified_adam"] or {})
    for arm, row in report["md2_only_historical_replays"].items():
        line(arm, "md2", row, row["vs_unified_adam"])
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--group", default="crossflight-polar-128")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Freeze baselines before candidate receipts exist",
    )
    args = parser.parse_args()
    if args.group in ("", ".", "..", UNIFIED, ADAPTIVE) or Path(args.group).name != args.group:
        parser.error("--group must be a separate results directory name")
    try:
        report = reduce(args.results_root, args.group, baseline_only=args.baseline_only)
    except (ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Invalid comparison input: {exc}\n")
    out = args.results_root / args.group
    out.mkdir(parents=True, exist_ok=True)
    stem = "frozen_baselines" if args.baseline_only else "comparison"
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = table(report)
    (out / f"{stem}.tsv").write_text(summary)
    print(summary, end="")
    best = report["strongest_single_baseline"]
    print(f"Strongest single baseline: {best['method']} ({best['macro_test_lsd_db']:.6f} dB macro)")
    print(
        f"Per-rig envelope: {report['envelope_macro_test_lsd_db']:.6f} dB macro (not a single method)"
    )
    for rig, item in report["per_rig_baseline_envelope"].items():
        print(f"  {rig}: {item['test_lsd_db']:.6f} dB ({', '.join(item['methods'])})")
    if report["candidate"]:
        delta = report["candidate_vs_baselines"][best["method"]]["macro"]
        if delta is not None:
            print(f"Candidate minus strongest single baseline: {delta['delta_db']:+.6f} dB macro")
        envelope_delta = report["candidate_vs_envelope"]["macro_delta_db"]
        if envelope_delta is not None:
            print(f"Candidate minus per-rig envelope: {envelope_delta:+.6f} dB macro")
    print(f"Wrote {out / stem}.{{json,tsv}}")


if __name__ == "__main__":
    main()
