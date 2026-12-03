"""Stationary generator comparison: paired reduction, held-out fidelity figure and handoff package.

Subcommands (``python scripts/stcmp_reduce.py SUB --help`` for each):
  reduce   join scored held-out clips by immutable reference identity (analysis/*.tsv, analysis.json)
  figure   plot the paired held-out fidelity matrix from analysis.json
  package  package the reviewed, waveform-free supervisor handoff under results/

Only numpy is imported at module level; ``figure`` imports matplotlib itself.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

PRIMARY = (
    "ours_matched",
    "yang2025",
    "yang2025_phase",
    "lee2026_gp",
    "lee2026_gp_colored",
    "doerfler2026_eone",
    "doerfler2026_ptr",
    "doerfler2026_hpn",
    "renault2023_piano",
)
SECONDARY = ("ours_coherent", "ours_deployed")
METRICS = ("lsd_db", "third_octave_mae_db", "signed_level_db")


def avg(rows, source="metrics"):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["setting"]][r["key"]].append([r[source][k] for k in METRICS])
    if not by:
        raise ValueError("no matched excerpts to average")
    values = np.mean(
        [np.mean([np.mean(v, axis=0) for v in keys.values()], axis=0) for keys in by.values()],
        axis=0,
    )
    return dict(zip(METRICS, values.tolist(), strict=True))


def tsv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def project_fit_index(source, output, fits):
    """Keep verified active baseline locations from the frozen inventory."""
    active = set(PRIMARY[1:])
    filtered = {}
    with source.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            method = row["method"]
            if method not in active:
                continue
            key = (row["rig"], method)
            if key in filtered:
                raise ValueError(f"duplicate fit-index key: {key}")
            filtered[key] = row
    expected = {key: audit for key, audit in fits.items() if key[1] in active}
    if not filtered or filtered.keys() != expected.keys():
        raise ValueError("fit index and active audit inventories differ")
    for key, row in filtered.items():
        audit = expected[key]
        if row["status"] != audit["status"] or (row["state_sha256"] or None) != audit["fit_sha256"]:
            raise ValueError(f"fit index and verified audit disagree for {key}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tsv(output, list(filtered.values()))


def reduce(root, bank, out, allow_incomplete=False, fit_index: tuple[Path, Path] | None = None):
    catalog = json.loads(bank.read_text())
    rigs = tuple(catalog["rigs"])
    configs = (*rigs, *catalog["additional_configurations"])
    all_methods = (*PRIMARY, *SECONDARY)
    cells = {}
    filehash = {}
    for p in sorted((root / "scores").glob("*/scores.json")):
        j = json.loads(p.read_text())
        if j["schema"] != "stationary-generator-spectral/1":
            raise ValueError(f"unrecognized spectral score schema in {p}")
        filehash[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
        for r in j["cells"]:
            if r["method"] not in all_methods:
                continue
            if "native_pred_receipt_sha256" not in r:
                raise ValueError(f"{p}: pre-review pooled-microphone level protocol; rescore")
            key = (r["rig"], r["method"], r["id"])
            prior = cells.get(key)
            if prior is not None and prior != r:
                raise ValueError(f"conflicting score {key}")
            cells[key] = r
    reference = {(g, c): r for (g, m, c), r in cells.items() if m == "ours_matched"}
    if len(reference) != 28 or set(g for g, c in reference) != set(configs):
        raise ValueError("expected all 28 reference excerpts across 11 configurations")
    identity = (
        "key",
        "dataset",
        "parent_version",
        "role",
        "start_s",
        "end_s",
        "sr",
        "n_samples",
        "n_mics",
        "n_sources",
        "pcm_sha256",
        "rates_sha256",
        "manifest_sha256",
        "setting",
    )
    for (g, m, c), r in cells.items():
        if (g, c) not in reference or any(r[k] != reference[g, c][k] for k in identity):
            raise ValueError(f"unpaired source {g} {m} {c}")
    # Status manifests are small human-auditable native-fit reports, not fitted data.
    reasons = {}
    outcomes = {}
    fits = {}
    audithash = {}
    for path in sorted((root / "audits").glob("*/audit.json")):
        audithash[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        for a in json.loads(path.read_text())["fits"]:
            g, m = a["rig"], a["method"]
            if m not in all_methods:
                continue
            if (g, m) in fits:
                # A subsequent cold check can add geometry provenance to a
                # receipt without changing a single fit or prediction byte.
                required = (
                    "manifest_sha256",
                    "fit_sha256",
                    "status",
                    "source_overlay_sha256",
                    "fit_reason",
                    "geometry_tier",
                    "fit_ids",
                    "targets",
                )
                if any(fits[g, m].get(k) != a.get(k) for k in required):
                    raise ValueError(f"conflicting native fit audits for {g}/{m}")
            fits[g, m] = a
            for t in a["targets"]:
                k = (g, m, t["id"])
                outcomes[k] = t
                if t["status"] == "inapplicable":
                    if k in cells or not t["reason"]:
                        raise ValueError(f"conflicting or unexplained inapplicability: {k}")
                    reasons[k] = t
                elif k in cells and (
                    t["pred_sha256"] != cells[k]["pred_sha256"]
                    or t["pred_receipt_sha256"] != cells[k]["native_pred_receipt_sha256"]
                    or a["fit_sha256"] != cells[k]["fit_sha256"]
                ):
                    raise ValueError(f"mismatched score/fit/prediction audit: {k}")
    if not allow_incomplete:
        for k in cells:
            if not k[1].startswith("ours_") and k not in outcomes:
                raise ValueError(f"no verified native fit for scored prediction: {k}")
    if fit_index is not None:
        project_fit_index(*fit_index, fits)
    coverage = []
    summary = []
    pair = []
    clips = []
    missing = []
    for rig in configs:
        ids = [i for g, i in reference if g == rig]
        group = [m for m in all_methods if m != "ours_deployed" or rig == "dregon"]
        for m in group:
            ok = [c for c in ids if (rig, m, c) in cells]
            no = [c for c in ids if c not in ok]
            score = [cells[rig, m, c] for c in ok]
            orig = [reference[rig, c] for c in ok]
            geo = (fits.get((rig, m)) or {}).get("geometry_tier")
            sensitivity = bool(
                geo
                and (geo.startswith("sensitivity_") or "assumed" in geo or geo == "metric_nominal")
            )
            for c in no:
                detail = reasons.get((rig, m, c))
                miss = dict(
                    rig=rig,
                    method=m,
                    id=c,
                    reason=detail["reason"] if detail else "not delivered",
                    evidence=detail["evidence"] if detail else "",
                )
                if detail is None and not allow_incomplete:
                    raise ValueError(f"missing native outcome {rig} {m} {c}")
                missing.append(miss)
            status = "complete" if not no else "partial" if ok else "unavailable"
            coverage.append(
                dict(
                    rig=rig,
                    method=m,
                    status=status,
                    geometry_tier=geo or "",
                    sensitivity_only=sensitivity,
                    n_scored=len(ok),
                    n_expected=len(ids),
                    missing_ids=";".join(no),
                    reasons="; ".join(
                        sorted(
                            {q["reason"] for q in missing if q["rig"] == rig and q["method"] == m}
                        )
                    ),
                )
            )
            if not ok:
                continue
            a, ac, ar = avg(score), avg(score, "common3600"), avg(orig)
            summary.append(
                dict(
                    rig=rig,
                    method=m,
                    status=status,
                    geometry_tier=geo or "",
                    sensitivity_only=sensitivity,
                    n_clips=len(ok),
                    n_expected=len(ids),
                    n_settings=len({r["setting"] for r in score}),
                    n_recordings=len({r["key"] for r in score}),
                    **a,
                    common3600_lsd_db=ac["lsd_db"],
                    paired_ours_lsd_db=ar["lsd_db"],
                    excess_lsd_db=a["lsd_db"] - ar["lsd_db"],
                )
            )
            for r in score:
                clips.append(
                    {
                        k: r[k]
                        for k in (
                            "rig",
                            "method",
                            "id",
                            "key",
                            "setting",
                            "start_s",
                            "end_s",
                            "n_samples",
                            "pcm_sha256",
                            "rates_sha256",
                            "pred_sha256",
                        )
                    }
                    | {k: r["metrics"][k] for k in METRICS}
                    | {"common3600_lsd_db": r["common3600"]["lsd_db"]}
                )
    for m in all_methods:
        # A complete-rig macro never gives e.g. a lone 0.52s clip a full rig vote.
        rs = [
            s
            for s in summary
            if s["method"] == m and s["rig"] in rigs and s["status"] == "complete"
        ]
        if rs:
            pair.append(
                dict(
                    method=m,
                    n_full_rigs=len(rs),
                    full_rigs=",".join(sorted(s["rig"] for s in rs)),
                    mean_lsd_db=float(np.mean([s["lsd_db"] for s in rs])),
                    paired_ours_db=float(np.mean([s["paired_ours_lsd_db"] for s in rs])),
                    mean_excess_lsd_db=float(np.mean([s["excess_lsd_db"] for s in rs])),
                    mean_common3600_lsd_db=float(np.mean([s["common3600_lsd_db"] for s in rs])),
                )
            )
    # Unlike method-specific coverage, this table supports a cross-method
    # ranking: every primary method on exactly the same independent airframes.
    common = set(rigs)
    for m in PRIMARY:
        common &= {
            r["rig"]
            for r in summary
            if r["method"] == m and r["status"] == "complete" and not r["sensitivity_only"]
        }
    shared = []
    if common:
        for m in PRIMARY:
            rows_m = [r for r in summary if r["method"] == m and r["rig"] in common]
            shared.append(
                dict(
                    method=m,
                    rigs=",".join(sorted(common)),
                    n_rigs=len(common),
                    lsd_db=float(np.mean([r["lsd_db"] for r in rows_m])),
                    common3600_lsd_db=float(np.mean([r["common3600_lsd_db"] for r in rows_m])),
                    third_octave_mae_db=float(np.mean([r["third_octave_mae_db"] for r in rows_m])),
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    tsv(out / "by_drone.tsv", summary)
    tsv(out / "coverage.tsv", coverage)
    tsv(out / "by_clip.tsv", clips)
    tsv(out / "paired.tsv", pair)
    if shared:
        tsv(out / "common_complete.tsv", shared)
    if missing:
        tsv(out / "missing.tsv", missing)
    result = dict(
        schema="stationary-generator-comparison/1",
        score_files=filehash,
        audit_files=audithash,
        rigs=rigs,
        configurations=configs,
        primary=PRIMARY,
        secondary=SECONDARY,
        n_scored=len(cells),
        n_reference=len(reference),
        coverage=coverage,
        exclusions=missing,
        by_drone=summary,
        paired_full_rig_macro=pair,
        common_complete_primary_macro=shared,
        verified_native_outcomes=len(fits),
        trained_method_configurations=sum(bool(a["fit_sha256"]) for a in fits.values()),
        verified_native_fits=len({a["fit_sha256"] for a in fits.values() if a["fit_sha256"]}),
        measurement_protocol="paper-Welch4096-1024/native+3600/equal-mic-v2",
        weighting="average microphones inside clip, then equal clips within each original/setting, equal originals within setting, equal settings within rig; paired macro gives equal weight to fully evaluated distinct drones; additional motor4 excluded",
        scope="Within-rig conditional reconstruction on fixed held-out supports, not new-geometry generalization or subjective quality.",
    )
    (out / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "joined",
        len(cells),
        "scores;",
        len(missing),
        "unsupported; complete rig-methods",
        sum(r["status"] == "complete" for r in coverage),
        flush=True,
    )


# Figure: held-out fidelity matrix.
LABELS = {
    "avq": "AVQ",
    "f450": "DJI F450",
    "f330": "DJI F330",
    "agh": "AGH array",
    "kuleuven": "KU Leuven",
    "dregon": "DREGON",
    "maverick": "Maverick",
    "nss": "NSS¹",
    "salford": "Salford M300",
    "3dr_iris": "3DR IRIS",
    "agh_motor4": "AGH motor 4",
}
MODELS = {
    "ours_matched": "Ours",
    "yang2025": "Yang\ninteger",
    "yang2025_phase": "Yang\ncarry",
    "lee2026_gp": "GP\nwhite",
    "lee2026_gp_colored": "GP\ncoloured",
    "doerfler2026_eone": "EONE",
    "doerfler2026_ptr": "PTR",
    "doerfler2026_hpn": "HPN",
    "renault2023_piano": "DDSP\nPiano",
}


def draw(data, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle

    j = json.loads(data.read_text())
    rigs = [*j["rigs"], *j["configurations"][len(j["rigs"]) :]]
    methods = list(MODELS)
    rows = {(r["rig"], r["method"]): r for r in j["by_drone"]}
    coverage = {(r["rig"], r["method"]): r for r in j["coverage"]}
    fig, ax = plt.subplots(figsize=(11, 6.3))
    fig.subplots_adjust(left=0.15, bottom=0.2, top=0.8, right=0.98)
    norm = TwoSlopeNorm(0, vmin=-5, vmax=5)
    cmap = plt.get_cmap("RdBu_r")
    for i, g in enumerate(rigs):
        for n, m in enumerate(methods):
            d = rows.get((g, m))
            c = coverage[g, m]
            val = None if d is None else d["lsd_db"]
            base = m == "ours_matched"
            gap = float(d["excess_lsd_db"]) if d else 0.0
            color = (
                "#e2e8ef" if base else "#f4f4f4" if d is None else cmap(norm(np.clip(gap, -5, 5)))
            )
            ax.add_patch(
                Rectangle(
                    (n - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=1.2
                )
            )
            label = "—" if val is None else f"{val:.1f}"
            mark = ("†" if c["status"] == "partial" else "") + (
                "‡" if c.get("sensitivity_only") else ""
            )
            txt = "white" if d is not None and not base and abs(gap) > 3.2 else "#192533"
            ax.text(
                n,
                i,
                label + mark,
                ha="center",
                va="center",
                fontsize=11,
                color=txt,
                weight="bold" if base else "regular",
            )
    ax.axhline(len(j["rigs"]) - 0.5, color="#536675", lw=1.1)
    ax.set(
        xlim=(-0.52, len(methods) - 0.49),
        ylim=(len(rigs) - 0.49, -0.52),
        xticks=range(len(methods)),
        yticks=range(len(rigs)),
    )
    ax.set_xticklabels([MODELS[m] for m in methods], fontsize=10)
    ax.set_yticklabels([LABELS[r] for r in rigs], fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(
        0.03,
        0.965,
        "Stationary reconstruction on held-out audio",
        fontsize=18,
        weight="bold",
        ha="left",
    )
    fig.text(
        0.03,
        0.92,
        "Numbers: log-spectral distance in dB (lower is better). Colour: difference from ours on exactly the same clips.",
        fontsize=11,
    )
    cb = fig.add_axes((0.16, 0.115, 0.31, 0.015))
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cb,
        orientation="horizontal",
        ticks=[-5, 0, 5],
        extend="both",
    )
    cb.tick_params(labelsize=8)
    fig.text(0.50, 0.114, "blue: lower distance than ours      red: higher distance", fontsize=9)
    fig.text(
        0.03,
        0.052,
        "— not available     † incomplete clip coverage     ‡ geometry sensitivity     ¹ one aggregate shaft mode",
        fontsize=9,
    )
    fig.text(
        0.03,
        0.022,
        "AGH motor 4 is supplemental and excluded from cross-airframe averages. Colour limits ±5 dB; numbers are not clipped.",
        fontsize=9,
    )
    out.mkdir(exist_ok=True, parents=True)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(out / f"heldout-fidelity-matrix.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


# Package: supervisor handoff.
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stationary_generator_comparison"
DECK = ROOT / "writing/slides/2026-11-28_generator-week"
EXPLAINER = ROOT / "writing/reports/2026-11-28_stationary-generator-comparison"
PAPER = ROOT / "writing/papers/2026-08_wrapup"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_zip(output, base, files):
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for name in files:
            z.write(base / name, name)


def pack():
    dst = OUT / "delivery"
    review = OUT / "review-ledger.md"
    # Only numerical data, our own plots and handout text enter this release.
    # Never glob the private deck: its cache includes listening clips and photos.
    public_data = (
        "assets/joint-distance-clips.tsv",
        "assets/joint-distance-data.json",
        "assets/joint-map-data.json",
        "assets/survey-classifications.json",
        "assets/speed-other-review.json",
        "assets/survey-evidence/speed-major-metrics.json",
        "assets/survey-wind-audit.json",
        "assets/survey-evidence/scene-summary.json",
        "assets/survey-evidence/hardware-summary.json",
    )
    handout_files = (
        "handout.qmd",
        "_survey.qmd",
        "_predictor.qmd",
        "_distances.qmd",
        "_maps.qmd",
        "styles.scss",
        "assets/survey-data.inc",
        "assets/constant-avq-evidence.png",
        "assets/predictor-heldout-clip.svg",
        "assets/predictor-heldout-provenance.json",
        "assets/joint-distance-datasets.svg",
        "assets/joint-distance-matrix.svg",
        "assets/joint-distance-means.svg",
        *public_data,
        *(f"assets/joint-maps-{i}.svg" for i in range(1, 5)),
    )
    source_zip(OUT / "reproduction/supervisor-slides-source.zip", DECK, handout_files)
    source_zip(
        OUT / "reproduction/explainer-source.zip",
        EXPLAINER,
        (
            "index.qmd",
            "styles.css",
            "prepare.py",
            "Makefile",
            "ui.js",
            "serve.py",
            "assets/comparison.inc",
        ),
    )
    copies = {
        "supervisor-slides.html": DECK / "handout.html",
        "supervisor-slides.pdf": DECK / "handout.pdf",
        "supervisor-slides-source.zip": OUT / "reproduction/supervisor-slides-source.zip",
        "explainer-source.zip": OUT / "reproduction/explainer-source.zip",
        "generator-paper-source.zip": OUT / "reproduction/generator-paper-source.zip",
        "explainer.html": EXPLAINER / "index.html",
        "generator-paper.pdf": PAPER / "build/generator/generator.pdf",
        "dataset-survey.html": OUT / "survey/index.html",
        "by-drone.tsv": OUT / "analysis/by_drone.tsv",
        "common-primary.tsv": OUT / "analysis/common_complete.tsv",
        "by-clip.tsv": OUT / "analysis/by_clip.tsv",
        "coverage.tsv": OUT / "analysis/coverage.tsv",
        "fit-index.tsv": OUT / "reproduction/fit-index.tsv",
        "heldout-fidelity.pdf": OUT / "analysis/heldout-fidelity-matrix.pdf",
        "analysis.json": OUT / "analysis/analysis.json",
        "parameter-atlas.pdf": OUT / "atlas/comparison_parameter_atlas.pdf",
        "parameter-atlas.json": OUT / "atlas/comparison_atlas.json",
        "v4-gaussian-mds.json": OUT / "atlas/v4_atlas.json",
        "baseline-gaussian-mds.json": OUT / "atlas/baseline_atlas.json",
        "review-ledger.md": review,
        **{name: DECK / name for name in public_data},
    }
    dst.mkdir(exist_ok=True, parents=True)
    for name, src in copies.items():
        if not src.is_file():
            raise FileNotFoundError(src)
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst / name)
    ledger = {n: sha(dst / n) for n in copies}
    models = json.loads((dst / "analysis.json").read_text())
    assert (models["n_scored"], models["n_reference"], len(models["exclusions"])) == (271, 28, 10)
    (dst / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sorted(ledger.items())))
    zfile = dst / "supervisor-handoff.zip"
    with ZipFile(zfile, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for name in sorted([*copies, "SHA256SUMS"]):
            z.write(dst / name, name)
    with ZipFile(zfile) as z:
        assert z.testzip() is None and all(
            hashlib.sha256(z.read(k)).hexdigest() == v for k, v in ledger.items()
        )
    print(
        f"{zfile}: {zfile.stat().st_size:,} bytes, {len(ledger)} verified reviewed artifacts, SHA256={sha(zfile)}"
    )


def reduce_command(a):
    """Join scored held-out clips by immutable reference identity; no missing-cell imputation."""
    reduce(a.root, a.bank, a.out, a.allow_incomplete, a.fit_index)


def figure_command(a):
    """Plot paired stationary spectral distances; encode coverage independently of value."""
    draw(a.analysis, a.out)


def package_command(a):
    """Package the reviewed portable, waveform-free supervisor handoff; never include the private server cache.

    Reads the analysis, atlas, survey and reproduction files under
    results/stationary_generator_comparison plus the generator-week deck, the
    stationary explainer and the generator paper build; writes the source zips to
    reproduction/ and the handoff to delivery/.
    """
    pack()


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

    p = command("reduce", reduce_command)
    p.add_argument("root", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument(
        "--fit-index",
        type=Path,
        nargs=2,
        metavar=("SOURCE_TSV", "OUTPUT_TSV"),
        help="project the archived fit index and verify its active rows against the audits",
    )
    p = command("figure", figure_command)
    p.add_argument("analysis", type=Path)
    p.add_argument("out", type=Path)
    command("package", package_command)
    a = cli.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
