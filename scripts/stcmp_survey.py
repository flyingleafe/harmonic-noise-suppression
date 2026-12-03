#!/usr/bin/env python3
"""Drone-recording survey: metadata-only subcommands that run locally.

Nothing here reads PCM or modifies the frozen annotation release. The PCM readers
that run on uni-cpu live in stcmp_survey_pcm.py, which imports the shared constants
and grouping helpers from this module (never the reverse). Deck defaults resolve to
writing/slides/2026-11-28_generator-week (DECK). Run from the repo root with
PYTHONPATH=src:scripts.

Subcommands:
  census         metadata-only counts from the exact published annotation release
  figures        survey opening panel and exact dataset-linked intersection figures
  build          reduce the reviewed release to the deck's grouped-original slide data
  hardware       expand cited hardware decisions against the grouped originals
  audrok-ledger  read the Mobilithek AuDroK SQL-table XML without executing its SQL
  wind-evidence  wind overlay from source facts, wind/1 channels and block evidence; PCM plans
  speed-compile  survey speed overlay and per-take audit from the uni-cpu measurements
"""

import argparse
import base64
import csv
import hashlib
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DECK = REPO / "writing/slides/2026-11-28_generator-week"
ASSETS = DECK / "assets"
EVIDENCE = ASSETS / "survey-evidence"
RELEASE = "497ea2c5828a6cac19dc23ceabe3e1c4340725265ad99c06bc0218108797cd10"
GROUPS = REPO / "results/static_rig/constant_recording_annotations_497ea2c5828a.tsv"
AUDROK = "AuDroK-frames"
UAVIR = "UaVirBASE-frames"
DREGON = "DREGON-frames"
EXACT = {AUDROK: 446, UAVIR: 128}


def open_survey_release():
    """The frozen annotation release and its parents keyed by dataset."""
    from data_processing.recording_annotations import open_release

    release = open_release(version=RELEASE)
    return release, {p.dataset: p for p in release.parents()}


def connect_ro(release, parent):
    db = release._db_path(parent)
    return sqlite3.connect(f"{db.as_uri()}?mode=ro&immutable=1", uri=True)


def das_groups():
    """DroneAudioSet's recorder-view groups from the constant-regime group table."""
    with GROUPS.open(newline="") as f:
        return [
            json.loads(r["source_key_status_json"])
            for r in csv.DictReader(f, delimiter="\t")
            if r["dataset"] == "DroneAudioSet"
        ]


def m100_by_flight(release, parents):
    """Full-record M100 rows keyed by the FLYnnn stem used by michaels-frames."""
    return {
        "FLY" + row["key"].rsplit("/", 1)[1]: row
        for row in read_audio(release, parents["recording_with_motor_speed"])
    }


# census (was scripts/stcmp_survey_scan.py)
SPEED = "5c90fd52418a"


@cache
def census_profile():
    """Release facets plus the census profile columns (FACET_NAMES needs src/ on PYTHONPATH)."""
    from data_processing.recording_annotations.index import FACET_NAMES

    return (*FACET_NAMES, "provenance_kind", "supplied_kind", "n_rotors", "n_active")


def read_groups(path):
    groups = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            groups[row["dataset"]][row["recording"]] = json.loads(row["source_key_status_json"])
    assert sum(map(len, groups.values())) == 608
    assert sum(len(keys) for parent in groups.values() for keys in parent.values()) == 1728
    return groups


def scan(db, groups):
    db.row_factory = sqlite3.Row
    profile = {
        row["pid"]: ({f: row[f] for f in census_profile()}, json.loads(row["json"]))
        for row in db.execute("SELECT p.*, b.json FROM profile p JOIN blob b ON p.extra_bid=b.bid")
    }
    roles = defaultdict(lambda: defaultdict(dict))
    for p, kind, role, value in db.execute("SELECT pid, kind, role, value FROM profile_role"):
        roles[p][role][kind] = value
    query = """
        SELECT r.pid, r.has_audio, COALESCE(t.status,'none'), COALESCE(t.n_accepted,0)>0, COUNT(*),
               SUM(CASE WHEN r.duration_s IS NOT NULL THEN 1 ELSE 0 END), SUM(r.duration_s),
               SUM(CASE WHEN r.n_channels IS NOT NULL THEN 1 ELSE 0 END), SUM(r.n_channels)
        FROM recording r LEFT JOIN tach t USING (rid)
        GROUP BY 1,2,3,4
    """
    cube, role_cube = Counter(), Counter()
    duration_n = duration_s = channel_n = channel_sum = 0
    for pid, audio, tach, accepted, n, dn, ds, cn, cs in db.execute(query):
        p, extra = profile[pid]
        pcm = "yes" if audio == 1 else "no" if audio == 0 else "unknown"
        cube[tuple(p.values()) + (pcm, tach, bool(accepted))] += n
        duration_n += dn
        duration_s += ds or 0
        channel_n += cn
        channel_sum += cs or 0
        if pcm == "yes":
            descriptions = extra.get("roles", {})
            refs = sorted(set(roles[pid]) | set(descriptions))
            if not refs:
                refs = ["(no role annotation)"]
            for role in refs:
                r = roles[pid].get(role, {})
                role_cube[
                    (
                        p["provenance_kind"],
                        role,
                        descriptions.get(role),
                        r.get("motion"),
                        r.get("wind"),
                    )
                ] += n

    seen = set()
    constants: dict[str, tuple[str, str, bool]] = {}
    for key, pid, status, accepted in db.execute("""
        SELECT v.key, v.pid, v.tach_status, COALESCE(t.n_accepted,0)
        FROM v_row v LEFT JOIN tach t USING (rid)
        WHERE v.has_audio=1 AND v.provenance_kind='recording' AND v.speed_regime='constant'
    """):
        constants[key] = (pid, status, accepted > 0)
    grouped = Counter()
    for group, key_status in groups.items():
        records = []
        for key, expected_status in key_status.items():
            assert key not in seen, (group, key)
            seen.add(key)
            pid, status, any_accepted = constants[key]
            assert status == expected_status, (key, status, expected_status)
            records.append((profile[pid][0], status, any_accepted))
        # Require unanimous classifications across the representations. A microphone-
        # dependent disagreement is not evidence that the original is in either class.
        fields = tuple(
            next(iter(values))
            if len(values := {p[f] for p, _, _ in records}) == 1
            else "discordant"
            for f in census_profile()
        )
        statuses = {status for _, status, _ in records}
        tach = next(
            s
            for s in ("resolved", "partial", "unresolved", "too_short", "not_applicable", "none")
            if s in statuses
        )
        grouped[
            fields
            + (
                "yes",
                tach,
                any(acc for _, _, acc in records),
            )
        ] += 1
    assert seen == set(constants), (len(seen), len(constants))

    return {
        "profiles": [[*k, n] for k, n in cube.items()],
        "constant_groups": [[*k, n] for k, n in grouped.items()],
        "role_profiles": [[*k, n] for k, n in role_cube.items()],
        "duration_known_keys": duration_n,
        "duration_s_sum": round(duration_s, 6),
        "primary_channels_known_keys": channel_n,
        "primary_channel_instances": channel_sum,
    }


def census(args):
    """Return metadata-only counts from the exact published recording annotation release."""
    import tomllib

    groups = read_groups(args.groups)
    release, _ = open_survey_release()
    expected = json.loads(args.pins.read_text())
    parents = release.parents()
    assert {p.dataset: p.version for p in parents} == expected["parents"]
    assert len(parents) == 65 and sum(p.n_rows for p in parents) == 583989
    from data_processing import streams

    repo = streams.open_repository()
    # Manifest metadata only, no PCM. Inspect actual published state for annotation
    # exclusions and opt-in trajectory sidecar; never mark a discovery as acquired.
    lock = tomllib.loads(args.lock.read_text())
    pinned = lock["datasets"]
    outside = {}
    for reason, names in expected["excluded_at_inventory"].items():
        for name in names:
            if name in pinned:
                m = repo.manifest(name, pinned[name])
                outside[name] = {
                    "reason": reason,
                    "version": m.version,
                    "manifest_keys": sum(s.num_samples for s in m.shards),
                }
            else:
                outside[name] = {"reason": reason, "version": None, "manifest_keys": None}
    m = repo.manifest("drone-rotor-track-candidates", SPEED)
    derived = {
        "version": m.version,
        "manifest_keys": sum(s.num_samples for s in m.shards),
        "shards": len(m.shards),
    }
    result = {
        "release": release.version,
        "profile_fields": [
            *census_profile(),
            "has_audio",
            "tach_status",
            "has_accepted_estimate",
            "count",
        ],
        "role_fields": [
            "provenance_kind",
            "role",
            "description",
            "relative_motion",
            "wind",
            "count",
        ],
        "outside_index": outside,
        "rotor_track_candidates": derived,
        "parents": {},
    }
    for parent in parents:
        with connect_ro(release, parent) as conn:
            observed = scan(conn, groups.get(parent.dataset, {}))
        assert sum(r[-1] for r in observed["profiles"]) == parent.n_rows
        result["parents"][parent.dataset] = asdict(parent) | observed
        print(f"{parent.dataset}\t{parent.n_rows}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


# figures (was scripts/stcmp_survey_figures.py)
INK = "#14233C"
SECONDARY = "#455774"
TEAL = "#096C63"
GRAY = "#C6D1DF"
GOLD = "#A7530A"

# These are preferred representations, not an assertion of global de-duplication.
CANONICAL = {
    "AVQ": "AVQ",
    "AIRA-UAS-frames": "AIRA-UAS",
    "ANU-drone-motor-current-frames": "ANU current",
    "AuDroK-frames": "AuDroK",
    "Chirocopter-frames": "Chirocopter",
    "D3SET-frames": "D3SET",
    "DREGON-frames": "DREGON",
    "DroneAudioSet": "DroneAudioSet",
    "IDMT-Berne-frames": "IDMT-Berne",
    "KULeuven-UAV-egonoise-frames": "KU Leuven",
    "QMUL-bird-drone-frames": "QMUL bird",
    "QMUL-insitu-aerial-frames": "QMUL in situ",
    "SDU-DroneBatArray-frames": "SDU bat array",
    "SPCUP19-frames": "SPCup19",
    "Salford-DroneNoise-frames": "Salford",
    "UaVirBASE-frames": "UaVirBASE",
    "michaels-frames": "M100 FLY124/125",
    "michaels-test-frames": "M100 FLY103/108",
    "new_motor_data-frames": "M100 November",
    "zenodo_drone_noises": "Acoustic Sensing",
    "drone_audio": "Al-Emadi",
}
PREDICATES = (
    ("Fixed stand", "rig_mount", {"fixed_stand"}),
    ("Free flight", "rig_mount", {"free_flight"}),
    ("Tethered", "rig_mount", {"tethered"}),
    ("Constant setting / steady", "speed_regime", {"constant"}),
    ("Variable or mixed speed", "speed_regime", {"variable", "mixed"}),
    ("Propellers fitted", "propulsion", {"propellers"}),
    ("Bare motor", "propulsion", {"motor_only"}),
    ("All rotors", "rotor_activity", {"all"}),
    ("Single rotor", "rotor_activity", {"single"}),
    ("Fixed relative to mic", "relative_motion", {"fixed"}),
    ("Source speed supplied", "speed_supplied", {"yes"}),
    ("Accepted acoustic rate¹", "has_accepted_estimate", {True}),
    ("Drone-only audio", "sound_content", {"drone_only"}),
    ("Physically co-recorded", "sound_content", {"co_recorded", "both"}),
    ("Outdoors", "environment", {"outdoors"}),
    ("Anechoic / semi-anechoic", "environment", {"anechoic", "semi_anechoic"}),
    ("2 blades per shaft", "blade_count", {"2"}),
    ("Significant / mixed wind", "wind", {"significant", "mixed"}),
)
FIXED_PREDICATES = tuple(p for p in PREDICATES if p[1] not in {"speed_regime"})
STATES = {
    None: "unknown",
    "unknown": "unknown",
    "not_applicable": "n/a",
    "discordant": "discordant",
}


def text(ax, x, y, s, size: float = 13, color=INK, weight="normal", **kwargs):
    return ax.text(x, y, s, fontsize=size, color=color, weight=weight, va="center", **kwargs)


def start(height: float = 9, width: float = 16):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def save(fig, out, stem):
    import matplotlib.pyplot as plt

    fig.savefig(out / f"{stem}.png", dpi=150, facecolor="white")
    fig.savefig(out / f"{stem}.svg", facecolor="white")
    plt.close(fig)


def opening(out):
    from matplotlib.patches import Rectangle

    fig, ax = start()
    text(ax, 0.055, 0.94, "WEEK OF 23–28 NOV 2026  /  DATASET SURVEY", 13, TEAL, "bold")
    text(ax, 0.055, 0.865, "From an audio inventory to stationary calibration", 31, weight="bold")
    text(
        ax,
        0.055,
        0.795,
        "Storage entries, grouped source observations, and airframes are three different denominators.",
        16,
        SECONDARY,
    )
    cards = [
        (
            "583,989",
            "indexed storage keys",
            "65 exact parent versions\n583,708 audio-bearing keys\nIncludes clips, remixes and aliases",
        ),
        (
            "608",
            "constant-regime groups",
            "1,728 source keys before recorder grouping\n560 DroneAudioSet segments + 48 other takes\n98 explicitly drone-only",
        ),
        (
            "10",
            "distinct bank airframes",
            "9 with a corroborated four-rate interval\nAGH motor 4 is a separate configuration\nNSS contributes one equivalent mode",
        ),
    ]
    for i, (n, label, description) in enumerate(cards):
        x = 0.055 + i * 0.302
        ax.add_patch(Rectangle((x, 0.342), 0.281, 0.366, fc="#EDF4F7", ec="none"))
        ax.add_patch(Rectangle((x, 0.698), 0.281, 0.010, fc=TEAL, ec="none"))
        text(ax, x + 0.016, 0.608, n, 44, TEAL, "bold")
        text(ax, x + 0.016, 0.521, label, 19, weight="bold")
        for j, line in enumerate(description.splitlines()):
            text(ax, x + 0.016, 0.463 - j * 0.042, line, 11.2, SECONDARY)
    text(ax, 0.055, 0.251, "What was added or verified this week?", 20, weight="bold")
    text(
        ax,
        0.055,
        0.187,
        "3 stereo November M100 recordings: 2 propeller flights + 1 bare-motor bench; aligned native DAT packet clocks.",
        14,
    )
    text(
        ax,
        0.055,
        0.133,
        "15 acoustic Frame pins audited: 327,691 Frames including 326,663 KAIST/challenge remix clips and 14 log-only Frames.",
        14,
    )
    text(
        ax,
        0.055,
        0.057,
        "Source: pinned recording-annotations 497ea2c5828a, data catalog and frozen stationary rig-bank evidence. Counts are not additive.",
        11,
        SECONDARY,
    )
    save(fig, out, "stcmp-survey-opening")


def records(census, parent, selection):
    return (
        dict(zip(census["profile_fields"], row, strict=True))
        for row in census["parents"][parent][selection]
    )


def signatures(census, selection, predicates):
    result = defaultdict(Counter)
    for parent in CANONICAL:
        for row in records(census, parent, selection):
            if row["has_audio"] != "yes" or row["provenance_kind"] != "recording":
                continue
            key = tuple(
                "yes"
                if (value := row[facet]) in yes
                else "mixed"
                if value == "mixed"
                else STATES.get(value, "no")
                for _, facet, yes in predicates
            )
            result[key][parent] += row["count"]
    return sorted(result.items(), key=lambda r: (-sum(r[1].values()), r[0]))


def upset(census, out, *, fixed):
    from matplotlib.patches import Rectangle

    predicates = FIXED_PREDICATES if fixed else PREDICATES
    selection = "constant_groups" if fixed else "profiles"
    rows = signatures(census, selection, predicates)
    all_n = sum(sum(n.values()) for _, n in rows)
    stem = "stcmp-survey-fixed-intersections" if fixed else "stcmp-survey-acoustic-intersections"
    with (out / f"{stem}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "intersection",
                *(p[0].replace("¹", "") for p in predicates),
                "parent",
                "exact_count",
                "exact_count_all_parents",
            ]
        )
        for i, (signature, counts) in enumerate(rows, 1):
            w.writerows(
                (i, *signature, parent, n, counts.total()) for parent, n in sorted(counts.items())
            )
    # Reserve columns for the question's under-represented conditions.
    if fixed:
        active = set().union(*(counts for _, counts in rows))
        selected = {next(i for i, (_, c) in enumerate(rows) if p in c) for p in active}
    else:
        targets = ("Bare motor", "Single rotor", "Source speed supplied")
        selected = set()
        for target in targets:
            j = next(j for j, p in enumerate(predicates) if p[0] == target)
            selected.add(next(i for i, (s, _) in enumerate(rows) if s[j] == "yes"))
        selected.add(
            next(
                i for i, (_, c) in enumerate(rows) if "new_motor_data-frames" in c and c.total() > 1
            )
        )
    for i in range(len(rows)):
        if len(selected) >= 10:
            break
        selected.add(i)
    indices = sorted(selected)
    columns = [rows[i] for i in indices]
    plotted = sum(sum(c.values()) for _, c in columns)
    parents = sorted(
        {p for _, c in columns for p in c},
        key=lambda p: (-sum(c[p] for _, c in columns), p.lower()),
    )
    if fixed:
        assert all_n == 608 and sum(c["DroneAudioSet"] for _, c in rows) == 560
    fig, ax = start(height=10.6 if len(parents) > 8 else 9)
    text(
        ax,
        0.055,
        0.946,
        "Constant-regime recording groups"
        if fixed
        else "Recorded drone audio: exact intersections",
        30,
        weight="bold",
    )
    subtitle = (
        f"{all_n:,} groups, not microphones; {plotted:,} groups in {len(columns)} shown signatures ({len(rows)} total)."
        if fixed
        else f"{all_n:,} recording-tagged keys across {len(CANONICAL)} preferred parents; {plotted:,} keys shown (common + selected rare signatures)."
    )
    text(ax, 0.055, 0.889, subtitle, 14, SECONDARY)
    text(
        ax,
        0.055,
        0.848,
        "Read down: each column is one exact combination; cell numbers below identify its contributing parents.",
        12,
        SECONDARY,
    )
    label_x, x0, x1 = 0.055, 0.305, 0.944
    x = [x0 + (i + 0.5) * (x1 - x0) / len(columns) for i in range(len(columns))]
    w = 0.65 * (x1 - x0) / len(columns)
    totals = [c.total() for _, c in columns]
    max_n = max(totals)
    text(ax, label_x, 0.776, "EXACT COUNT", 11.5, TEAL, "bold")
    ax.hlines(0.759, x0, x1, color=GRAY, lw=1)
    for xp, n, i in zip(x, totals, indices, strict=True):
        ax.add_patch(Rectangle((xp - w / 2, 0.759), w, 0.056 * n / max_n, fc=TEAL, ec="none"))
        text(ax, xp, 0.759 + 0.056 * n / max_n + 0.014, f"{n:,}", 11.3, TEAL, "bold", ha="center")
        text(ax, xp, 0.741, f"I{i + 1:02d}", 10, SECONDARY, ha="center")
    dy = min(0.022, 0.525 / (len(predicates) + len(parents) + 2))
    y = [0.700 - dy * i for i in range(len(predicates))]
    for i, (yp, (label, _, _)) in enumerate(zip(y, predicates, strict=True)):
        if i % 2 == 0:
            ax.add_patch(Rectangle((0.045, yp - dy / 2), 0.899, dy, fc="#F0F5F9", ec="none"))
        text(ax, label_x, yp, label, 10.8)
    for xp, (sig, _) in zip(x, columns, strict=True):
        yes = [yp for yp, s in zip(y, sig, strict=True) if s == "yes"]
        if yes:
            ax.vlines(xp, min(yes), max(yes), color=TEAL, alpha=0.55, lw=1.1, zorder=2)
        for yp, s in zip(y, sig, strict=True):
            if s == "yes":
                ax.plot(xp, yp, marker="o", ms=5.9, color=TEAL, zorder=3)
            elif s == "no":
                ax.plot(xp, yp, marker="o", ms=3, color=GRAY, zorder=3)
            else:
                text(
                    ax,
                    xp,
                    yp,
                    {"unknown": "?", "n/a": "–", "mixed": "≈", "discordant": "≠"}[s],
                    9.5,
                    GOLD,
                    "bold",
                    ha="center",
                    bbox={"fc": "white", "ec": "none", "pad": 0.4},
                )
    yp = y[-1] - 1.48 * dy
    ax.hlines(yp + 0.61 * dy, 0.045, 0.944, color=TEAL, lw=1.3)
    text(ax, label_x, yp, "PARENT CONTRIBUTIONS", 11, TEAL, "bold")
    for i, parent in enumerate(parents):
        yp -= dy
        if i % 2 == 0:
            ax.add_patch(Rectangle((0.045, yp - dy / 2), 0.899, dy, fc="#F0F5F9", ec="none"))
        text(ax, label_x, yp, CANONICAL[parent], 10.8, weight="bold")
        for xp, (_, c) in zip(x, columns, strict=True):
            if count := c[parent]:
                text(ax, xp, yp, f"{count:,}", 11.1, INK, "bold", ha="center")
    text(
        ax,
        0.055,
        0.097,
        "● member   · not a member   ? unknown   – not applicable   ≈ mixed   ≠ views disagree   |   blank parent cell = 0",
        11.2,
        SECONDARY,
    )
    note = "¹ At least one accepted release estimate (not verified shaft truth); any microphone view for grouped observations."
    text(ax, 0.055, 0.062, note, 10.8, SECONDARY)
    note = (
        "The 560 DroneAudioSet segments each have three recorder files; physical throttle sessions are undocumented."
        if fixed
        else "These are not unique acquisitions: DroneAudioSet retains multiple recorder views and clips can share sessions. Full signatures in companion CSV."
    )
    text(ax, 0.055, 0.031, note, 10.8, SECONDARY)
    save(fig, out, stem)


def margins(census, out):
    from matplotlib.patches import Rectangle

    examples = (
        "DREGON-frames",
        "AVQ",
        "DroneAudioSet",
        "SPCUP19-frames",
        "KULeuven-UAV-egonoise-frames",
        "ANU-drone-motor-current-frames",
        "AuDroK-frames",
        "D3SET-frames",
        "QMUL-insitu-aerial-frames",
        "Salford-DroneNoise-frames",
        "UaVirBASE-frames",
        "new_motor_data-frames",
    )
    remixes = {
        "KAIST-drone-fault-frames": "KAIST fault clips",
        "ICSV31-drone-anomaly-frames": "ICSV31 challenge",
    }
    columns = (
        ("Constant\nregime", "speed_regime", {"constant"}),
        ("Free\nflight", "rig_mount", {"free_flight"}),
        ("Bare\nmotors", "propulsion", {"motor_only"}),
        ("Mixed mic\nmotion", "relative_motion", {"mixed"}),
        ("Supplied\nshaft speed", "speed_supplied", {"yes"}),
        ("Physical\nco-recording", "sound_content", {"co_recorded", "both"}),
        ("Digital\nmix", "sound_content", {"digital_mix", "both"}),
    )
    fig, ax = start()
    text(ax, 0.055, 0.940, "Dataset × condition: counts and known denominators", 28, weight="bold")
    text(
        ax,
        0.055,
        0.888,
        "Each cell is the matching count / known count for that condition. These are marginal counts, not intersections.",
        14,
        SECONDARY,
    )
    x = [0.335 + 0.087 * i for i in range(len(columns))]
    text(ax, 0.055, 0.814, "PARENT DATASET", 11.5, TEAL, "bold")
    text(ax, 0.245, 0.814, "Audio keys\nin row", 11, TEAL, "bold", ha="center")
    for xp, (label, _, _) in zip(x, columns, strict=True):
        text(ax, xp, 0.814, label, 11, TEAL, "bold", ha="center")
    y, dy = 0.750, 0.037
    for provenance, parents in (
        ("recording", {p: CANONICAL[p] for p in examples}),
        ("derivative", remixes),
    ):
        ax.hlines(y + 0.018, 0.045, 0.945, lw=1.2, color=TEAL)
        text(
            ax,
            0.055,
            y,
            "RECORDING-TAGGED KEYS"
            if provenance == "recording"
            else "DERIVATIVE KEYS (NOT SOURCE TAKES)",
            10.8,
            TEAL,
            "bold",
        )
        for i, (parent, label) in enumerate(parents.items()):
            y -= dy
            if i % 2 == 0:
                ax.add_patch(Rectangle((0.045, y - dy / 2), 0.900, dy, fc="#F0F5F9", ec="none"))
            rows = [
                r
                for r in records(census, parent, "profiles")
                if r["has_audio"] == "yes" and r["provenance_kind"] == provenance
            ]
            text(ax, 0.055, y, label, 12.3, weight="bold")
            text(ax, 0.245, y, f"{sum(r['count'] for r in rows):,}", 11.5, ha="center")
            for xp, (_, facet, target) in zip(x, columns, strict=True):
                n = sum(r["count"] for r in rows if r[facet] in target)
                known = sum(r["count"] for r in rows if r[facet] not in STATES)
                label = f"{n:,}/{known:,}" if known else "—"
                text(
                    ax,
                    xp,
                    y,
                    label,
                    10.25,
                    TEAL if n else SECONDARY,
                    "bold" if n else "normal",
                    ha="center",
                )
        y -= 1.27 * dy
    text(
        ax,
        0.055,
        0.097,
        "Known excludes unknown and not applicable; — means no known labels. Other categories and all 65 parents are in the selector.",
        11.3,
        SECONDARY,
    )
    text(
        ax,
        0.055,
        0.062,
        "Supplied speed includes measurements, commands, run means and BPF labels; these are different sources of evidence.",
        11.3,
        SECONDARY,
    )
    text(
        ax,
        0.055,
        0.029,
        "D3SET / QMUL mixed motion combines different roles. A recording-tagged key may be a mic view or a segment, not an independent flight.",
        11.3,
        SECONDARY,
    )
    save(fig, out, "stcmp-survey-parent-margins")


def facets(census, out):
    fields = census["profile_fields"]
    parents = census["parents"]
    long_fields = [f for f in fields if f != "count"]
    with (out / "parent-category-counts.csv").open("w", newline="") as dest:
        w = csv.writer(dest)
        w.writerow(
            [
                "parent",
                "version",
                "population",
                "facet",
                "value",
                "count",
                "denominator",
                "known_denominator",
            ]
        )
        for name, parent in parents.items():
            all_rows = list(records(census, name, "profiles"))
            subsets = {
                "indexed_keys": all_rows,
                "audio_keys": [r for r in all_rows if r["has_audio"] == "yes"],
                "recording_tagged_audio_keys": [
                    r
                    for r in all_rows
                    if r["has_audio"] == "yes" and r["provenance_kind"] == "recording"
                ],
                "fixed_throttle_groups": list(records(census, name, "constant_groups")),
            }
            for population, rows in subsets.items():
                for field in long_fields:
                    if not rows:
                        w.writerow(
                            [
                                name,
                                parent["version"],
                                population,
                                field,
                                "(empty population)",
                                0,
                                0,
                                0,
                            ]
                        )
                        continue
                    count = Counter()
                    for row in rows:
                        value = row[field]
                        count["null" if value is None else str(value).lower()] += row["count"]
                    total = sum(count.values())
                    missing = {"unknown", "not_applicable", "discordant", "null"}
                    if field == "tach_status":
                        missing.add("none")
                    known = total - sum(count[k] for k in missing)
                    w.writerows(
                        [name, parent["version"], population, field, value, n, total, known]
                        for value, n in sorted(count.items())
                    )
    with (out / "parent-denominators.csv").open("w", newline="") as dest:
        w = csv.writer(dest)
        columns = [
            "parent",
            "version",
            "n_rows",
            "audio_keys",
            "recording_tagged_audio_keys",
            "fixed_throttle_groups",
            "primary_channels_known_keys",
            "primary_channel_instances",
            "duration_known_keys",
            "sum_key_durations_s",
            "annotation_db_sha256",
        ]
        w.writerow(columns)
        for name, parent in parents.items():
            rows = [r for r in records(census, name, "profiles") if r["has_audio"] == "yes"]
            groups = parent["constant_groups"]
            w.writerow(
                [
                    name,
                    parent["version"],
                    parent["n_rows"],
                    sum(r["count"] for r in rows),
                    sum(r["count"] for r in rows if r["provenance_kind"] == "recording"),
                    sum(r[-1] for r in groups),
                    parent["primary_channels_known_keys"],
                    parent["primary_channel_instances"],
                    parent["duration_known_keys"],
                    parent["duration_s_sum"],
                    parent["db_sha256"],
                ]
            )
    with (out / "parent-role-counts.csv").open("w", newline="") as dest:
        w = csv.writer(dest)
        w.writerow(["parent", "version", *census["role_fields"]])
        for name, parent in parents.items():
            w.writerows([name, parent["version"], *role] for role in parent["role_profiles"])
    with (out / "outside-annotation-index.csv").open("w", newline="") as dest:
        w = csv.writer(dest)
        w.writerow(["dataset", "reason_excluded", "version", "manifest_keys_including_metadata"])
        w.writerows(
            [name, r["reason"], r["version"], r["manifest_keys"]]
            for name, r in census["outside_index"].items()
        )


def all_audio_signatures(census, out):
    counts = defaultdict(Counter)
    fields = census["profile_fields"][:-1]
    audio = fields.index("has_audio")
    for name, parent in census["parents"].items():
        for *signature, count in parent["profiles"]:
            if signature[audio] == "yes":
                counts[tuple(signature)][name] += count
    with (out / "audio-key-exact-intersections.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "intersection",
                "parent",
                "version",
                *(f for f in fields if f != "has_audio"),
                "exact_count",
                "exact_count_all_parents",
            ]
        )
        for i, (signature, parents) in enumerate(
            sorted(counts.items(), key=lambda x: (-x[1].total(), repr(x[0]))), 1
        ):
            labels = [
                "null" if v is None else str(v).lower()
                for k, v in enumerate(signature)
                if k != audio
            ]
            for name, count in sorted(parents.items()):
                w.writerow(
                    [i, name, census["parents"][name]["version"], *labels, count, parents.total()]
                )


def figures(args):
    """Render the survey's opening panel and exact dataset-linked intersection figures."""
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans"})
    args.out.mkdir(parents=True, exist_ok=True)
    opening(args.out)
    if not args.opening_only:
        census = json.loads((args.out / "census.json").read_text())
        facets(census, args.out)
        upset(census, args.out, fixed=True)
        upset(census, args.out, fixed=False)
        margins(census, args.out)
        all_audio_signatures(census, args.out)


# build (was writing/slides/2026-11-28_generator-week/build-survey.py)
PARENTS = (
    "AIRA-UAS-frames",
    "ANU-drone-motor-current-frames",
    "AVQ",
    "AuDroK-frames",
    "Chirocopter-frames",
    "D3SET-frames",
    "DREGON-frames",
    "DroneAudioSet",
    "IDMT-Berne-frames",
    "KULeuven-UAV-egonoise-frames",
    "michaels-frames",
    "michaels-test-frames",
    "new_motor_data-frames",
    "QMUL-bird-drone-frames",
    "QMUL-insitu-aerial-frames",
    "SDU-DroneBatArray-frames",
    "SPCUP19-frames",
    "Salford-DroneNoise-frames",
    "UaVirBASE-frames",
    "zenodo_drone_noises",
)


@cache
def survey_fields():
    """Grouped-original categories: release facets plus the survey's derived fields."""
    from data_processing.recording_annotations.index import FACET_NAMES

    return (
        *FACET_NAMES,
        "supplied_kind",
        "n_active",
        "n_rotors",
        "acoustic_rate",
        "estimated_rotors",
    )


RATE_STATES = ("resolved", "partial", "unresolved", "too_short", "unassessed", "not_applicable")

# The native IDMT runs have disjoint publisher segment lists; each run, not flight,
# is one group. For AuDroK we count the published chamber phases, not motor starts.
# Other native single-key groups use their primary audio grid, not channel-seconds.
# Specifically, only the suspended mic is timed for QMUL's paired observations.


def grouped(parent, rows, drone_audio_groups):
    by_key = {r["key"]: r for r in rows}
    if parent == "DroneAudioSet":
        assert len(drone_audio_groups) == 560
        assert set(by_key) == {k for keys in drone_audio_groups for k in keys}
        for keys in drone_audio_groups:
            trio = [by_key[k] for k in keys]
            (center,) = [r for r in trio if "__mic1_soundskrit-" in r["key"]]
            yield trio, center["duration_s"], None
        return
    if parent == "D3SET-frames":
        (array,) = [r for r in rows if r["key"].endswith("/matrix.wav")]
        take = "onboard/" + array["key"].removeprefix("external/").removesuffix("/matrix.wav")
        onboard = by_key[take]
        yield [onboard, array], onboard["duration_s"], onboard
        rows = [r for r in rows if r["key"] not in {array["key"], take}]
    for row in rows:
        # Chirocopter's eight short baffle noise tests do not establish motor sound.
        if parent == "Chirocopter-frames" and not row["key"].startswith("onboard/flight/"):
            continue
        yield [row], row["duration_s"], None


def rate_state(status, accepted):
    if accepted:
        return "resolved" if status == "resolved" else "partial"
    if status in {"partial", "unresolved", "resolved"}:
        return "unresolved"
    return "unassessed" if status == "none" else status


def label(row, field):
    if field == "acoustic_rate":
        return rate_state(row["tach_status"], row["has_accepted_estimate"])
    if field == "estimated_rotors":
        if row["peak_rates"] is not None:
            return str(row["peak_rates"])
        if row["tach_status"] in {"resolved", "partial", "unresolved"}:
            return "0"
        if row["rotor_activity"] == "not_applicable":
            return "not_applicable"
        return rate_state(row["tach_status"], False)
    value = row[field]
    if field == "supplied_kind" and value is None and row["speed_supplied"] == "no":
        return "not_supplied"
    if (
        field in {"n_active", "n_rotors"}
        and value is None
        and row["rotor_activity"] == "not_applicable"
    ):
        return "not_applicable"
    return "unknown" if value is None else str(value)


def traits(rows, primary):
    for field in survey_fields():
        if field == "acoustic_rate":
            yield min((label(r, field) for r in rows), key=RATE_STATES.index)
            continue
        # The linked D3SET array has no valid clock mapping to the onboard
        # rate labels. The flight still has a source speed on the primary recorder.
        if primary is not None and field in {"supplied_kind", "speed_supplied"}:
            yield label(primary, field)
            continue
        values = {label(r, field) for r in rows}
        if field == "estimated_rotors" and any(v.isdigit() for v in values):
            # Independent recorder views are not additional shafts.
            yield str(max(int(v) for v in values if v.isdigit()))
            continue
        if len(values) == 1:
            yield values.pop()
        elif field == "relative_motion" and values <= {"fixed", "moving", "mixed"}:
            yield "mixed"
        else:
            yield "discordant"


def window_peak(accepted, rates, slots):
    import numpy as np

    mask = np.frombuffer(accepted, dtype=np.uint8).astype(bool)
    values = np.frombuffer(rates, dtype="<f4").reshape(len(mask), slots)
    return int(np.isfinite(values[mask]).sum(axis=1).max())


def read_audio(release, parent, recording_only=False):
    with connect_ro(release, parent) as conn:
        conn.row_factory = sqlite3.Row
        conn.create_function("window_peak", 3, window_peak)
        yield from conn.execute(
            """
            SELECT v.*, coalesce(t.n_accepted,0)>0 AS has_accepted_estimate,
                   CASE WHEN t.n_accepted > 0 THEN window_peak(t.win_accepted,t.win_rates,t.n_slots) END AS peak_rates
            FROM v_row v LEFT JOIN tach t USING (rid)
            WHERE v.has_audio=1 AND (NOT ? OR v.provenance_kind='recording')
            ORDER BY v.key
        """,
            (recording_only,),
        )


def aggregate(records):
    values = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for signature, n, duration, aligned in records:
        totals = values[signature]
        totals[0] += n
        if duration is not None:
            totals[1] += n
            totals[2] += duration
        totals[3] += aligned
    return [
        [*signature, n, timed, round(seconds, 6), round(aligned, 6)]
        for signature, (n, timed, seconds, aligned) in sorted(values.items())
    ]


def review_index(base_only):
    result = defaultdict(list)
    if not base_only:
        for source in ("speed-major", "speed-other", "wind", "hardware", "scene"):
            path = EVIDENCE / f"{source}.json"
            for entry in json.loads(path.read_text()):
                if entry["dataset"] not in PARENTS or entry["field"] not in survey_fields():
                    raise ValueError(f"Unexpected dataset or field in {path}: {entry}")
                if (
                    entry["basis"] not in {"acoustic", "source", "telemetry", "cross-view"}
                    or not entry["evidence"]
                    or not entry["source"]
                ):
                    raise ValueError(f"Missing review provenance: {entry}")
                result[entry["dataset"], entry["key"]].append(entry)
    return result


def speed_abstentions(base_only):
    if base_only:
        return {}
    major = json.loads((EVIDENCE / "speed-major-abstentions.json").read_text())
    other = json.loads((ASSETS / "speed-other-review.json").read_text())["records"]
    rows = [(r["dataset"], r["key"], r["reason"], r["source"]) for r in major]
    rows.extend(
        (r["dataset"], r["key"], r["evidence"], r["source"])
        for r in other
        if r["decision"] == "unknown"
    )
    return {(d, k): {"reason": reason, "source": source} for d, k, reason, source in rows}


def apply_review(parent, keys, traits, pending):
    evidence = {}
    for key in keys:
        for entry in pending.pop((parent, key), []):
            field = entry["field"]
            value = str(entry["value"])
            old = traits[field]
            correction = "previous" in entry and entry["previous"] == old
            if (
                ("previous" in entry and not correction)
                or field in evidence
                or (
                    old not in {"unknown", "discordant", "not_applicable", value} and not correction
                )
            ):
                raise ValueError(
                    f"Conflicting evidence for {parent}/{key}/{field}: {old} -> {value}"
                )
            evidence[field] = {**entry, "previous": old}
            traits[field] = value
    running, installed = traits["n_active"], traits["n_rotors"]
    if (running.isdigit() and installed.isdigit()) and (
        int(running) > int(installed)
        or (traits["rotor_activity"] == "all" and running != installed)
    ):
        raise ValueError(f"Active rotor count conflicts with the airframe: {parent}, {keys}")
    if traits["rotor_activity"] == "single" and running.isdigit() and running != "1":
        raise ValueError(f"Single-rotor recording with {running} active rotors: {parent}, {keys}")
    return evidence


def build(args):
    """Reduce the reviewed annotation release to source-level slide data (metadata only).

    From the repo root, with read access to the project store:
      PYTHONPATH=src:scripts .venv/bin/python scripts/stcmp_survey.py build
    Writes DECK/assets/survey-classifications.json, survey-data.json and survey-data.inc.
    """
    base_only = args.base_only
    fields = survey_fields()
    pending = review_index(base_only)
    unclear_speed = speed_abstentions(base_only)
    groups = das_groups()
    release, by_parent = open_survey_release()
    raw_by_flight = m100_by_flight(release, by_parent)
    originals, reviews, provenance = {}, [], {}
    for parent in PARENTS:
        rows = list(read_audio(release, by_parent[parent], recording_only=True))
        group_rows = []
        counts = defaultdict(lambda: defaultdict(int))
        for views, seconds, primary in grouped(parent, rows, groups):
            aligned = 0
            keys = sorted(v["key"] for v in views)
            if parent == "michaels-frames":
                # Classify the full recording with its own full-record labels.
                aligned = seconds
                views = [raw_by_flight[views[0]["key"]]]
                seconds = views[0]["duration_s"]
            labels = dict(zip(fields, traits(views, primary), strict=True))
            evidence = apply_review(parent, keys, labels, pending)
            for field, entry in evidence.items():
                basis = entry.get("inference", entry["basis"])
                counts[field][basis] += 1
            reviews.append(
                dict(
                    dataset=parent,
                    keys=keys,
                    duration_s=seconds,
                    categories=labels,
                    review=evidence,
                )
            )
            unresolved = [
                unclear_speed.pop((parent, k)) for k in keys if (parent, k) in unclear_speed
            ]
            if not base_only and (labels["speed_regime"] == "unknown") != bool(unresolved):
                raise ValueError(f"Missing or inconsistent speed review: {parent}, {keys}")
            if unresolved:
                reviews[-1]["speed_uncertainty"] = unresolved
            group_rows.append((tuple(labels[f] for f in fields), 1, seconds, aligned))
        originals[parent] = aggregate(group_rows)
        provenance[parent] = counts
    if pending or unclear_speed:
        raise ValueError(
            f"Evidence did not match a grouped original: {next(iter(pending or unclear_speed))}"
        )
    audit = {
        "annotation_release": RELEASE,
        "parent_versions": {p: by_parent[p].version for p in PARENTS},
        "raw_array_duration_parent": by_parent["recording_with_motor_speed"].version,
        "recordings": reviews,
    }
    (ASSETS / "survey-classifications.json").write_text(
        json.dumps(audit, separators=(",", ":"), allow_nan=False) + "\n"
    )
    payload = {"fields": fields, "originals": originals, "provenance": provenance}
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (ASSETS / "survey-data.json").write_text(text + "\n")
    safe = text.replace("<", "\\u003c")
    (ASSETS / "survey-data.inc").write_text(
        f'<script type="application/json" id="survey-profiles">{safe}</script>\n'
    )


# hardware (was writing/slides/2026-11-28_generator-week/prepare-survey-hardware.py)
HARDWARE_FIELDS = (
    "propulsion",
    "rotor_activity",
    "n_active",
    "n_rotors",
    "blade_count",
    "environment",
)
REPORT = "https://ketmarket.eu/wp-content/uploads/2025/09/TIBKAT_1923886762-1.pdf"
AUDROK_PAPER = "https://doi.org/10.61782/fa.2023.0049"
AUDROK_TABLE_3 = (
    "https://dael.euracoustics.org/confs/fa2023/data/articles/000049.pdf#page=5 Table 3"
)
CHAMBER = (
    f"{AUDROK_PAPER} §3.1.1 and Fig. 4; {REPORT}#page=56 Appendix IV Table 2; "
    "Cartronic/Firefly/E58 geometry: report Fig. II-5, Eachine E58 and Potensic A20 manuals; "
    "Mavic Air 2 aircraft diagram: https://www.dji.com/mavic-air-2/downloads"
)
# The dump column is named MeasuredWeight_kg but stores gram-scale numbers here.
CHAMBER_MASS_MATCH = {
    29: (15, "Cartronic"),
    30: (25, "Potensic Firefly A20"),
    31: (93, "Eachine E58 (Emotion)"),
    32: (566, "DJI Mavic Air 2"),
}
DRESDEN = {
    # Filename type code, take IDs in Appendix VI Table 2, airframe, shaft count, geometry evidence.
    36: (
        "01 02 03 04 05 06 07 08 09 10",
        "HP-X4 2020",
        4,
        "Appendix IV Table 2 identifies HP-X4 as the custom type flown in both campaigns; Fig. 2-1 lower left shows four hubs on the custom aircraft",
    ),
    43: (
        "12 13 14 15 16 27 28 29 31 32 33",
        "HP-E616P-1",
        6,
        "https://effort-tech.com/en/e6, manufacturer E616P hexacopter frame",
    ),
    35: (
        "17 18 19 20 21",
        "DJI Mavic 3E",
        4,
        "Appendix II Fig. II-5 (DJI Mavic 3e); https://enterprise.dji.com/mavic-3-enterprise/downloads user manual, aircraft diagram",
    ),
    16: (
        "22 23 24 25 26",
        "DJI Phantom 4 RTK",
        4,
        "Appendix II Fig. II-4, type 16 (NRotors=4) and Fig. II-5",
    ),
    44: (
        "34 35 36 37 38",
        "DJI Matrice 30T",
        4,
        "Appendix II Fig. II-4 (M30T, NRotors=4) and Fig. II-5",
    ),
    7: (
        "39 40 41 42 43 44 45 46 47 48",
        "DJI M300",
        4,
        "Appendix II Fig. II-4, type 7 (NRotors=4) and Fig. II-5",
    ),
    23: (
        "49 50 51 52 53 56 57 58 59 60",
        "DJI Inspire 2",
        4,
        "Appendix II Fig. II-5 (DJI Inspire-2), four hubs; https://www.dji.com/inspire-2/info",
    ),
}
# Only these identified platforms have evidence for a single nominal blade
# count; a documented as-installed swap takes precedence over stock.
STOCK_PROPS = {
    7: (
        "DJI Matrice 300",
        "2110",
        "https://dl.djicdn.com/downloads/matrice-300/20230518UM/M300_RTK_User_Manual_EN_v4.0.pdf#page=28 (2110, pp.27–28); https://www.maverickdrone.com/products/matrice-300-series-part15-2195-high-altitude-low-noise-propeller (2195)",
    ),
    10: (
        "DJI Mini 3 Pro",
        "6030F",
        "https://dl.djicdn.com/downloads/DJI_Mini_3_Pro/UM/20221026/DJI_Mini_3_Pro_User_Manual_v1.4_en.pdf#page=30 (two blades per motor in the mounting diagram and replacement text)",
    ),
    23: (
        "DJI Inspire 2",
        "1550T",
        "https://dl.djicdn.com/downloads/inspire_2/20220614/INSPIRE_2_SERIES_User_Manual_EN_220614.pdf#page=9 (1550T attaching diagram)",
    ),
    35: (
        "DJI Mavic 3E",
        "9453F/8658F",
        "https://dl.djicdn.com/downloads/DJI_Mavic_3_Enterprise/20230920/DJI_Mavic_3E_3T_User_Manual_EN.pdf#page=37; https://djioemparts.com/products/original-9453f and https://www.airclip.de/DJI-Mavic-3-Enterprise-Series-8658F-Propeller-pair-for-C2 (both spare propeller photos)",
    ),
    44: (
        "DJI Matrice 30T",
        "1671",
        "https://dl.djicdn.com/downloads/matrice-30-series/20220426/Matrice30_Series_User_Manual_V1.0_EN.pdf#page=36 (1671, pp.35–36); https://dji-retail.co.uk/products/matrice-30-series-1676-high-altitude-propellers (1676)",
    ),
}
PHASES = dict(
    TO="takeoff",
    H1="first hover",
    FF="outbound transit",
    H2="far hover",
    FB="return transit",
    HF="final hover",
    LD="landing",
)
SPCUP_PHOTOS = {
    "KU_Leuven": (
        "MK EASY Quadro V3 acquisition photo has two opposing blades on each of its four hubs.",
        "https://dregon.inria.fr/wp-content/uploads/2019/09/SPCUP19_KU-Leuven_drone.jpg",
    ),
    "Maverick": (
        "Top/bottom photos of the instrumented YH-19HW show two folding blades on each hub.",
        "https://dregon.inria.fr/SPCup2019_egonoise/SPCUP19_Maverick_documentation.pdf#page=4 Fig. 2",
    ),
    "Shout_COOEE": (
        "The actual Intel Aero rig with tracking markers and array shows two blades per hub.",
        "https://dregon.inria.fr/wp-content/uploads/2019/10/SPCUP19_Shout-COOEE_drone.jpg",
    ),
}
AS = "https://doi.org/10.1109/ACCESS.2023.3253719 Table 2 and §VI; https://doi.org/10.1109/JSEN.2018.2825879 §III Fig. 1(a,c,d), §VI-B"
IDMT = "https://zenodo.org/records/17525811; https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0000256.pdf §IV-A.2"
ANU_THESIS = "https://hdl.handle.net/1885/316539 Manamperi (2024), §§4.4.1, 5.4.3 and Fig. 5.4"
ANU_SOURCE = (
    "https://zenodo.org/records/16196947; "
    f"{ANU_THESIS}; "
    "https://raw.githubusercontent.com/wnilmini/DroneAcousticDataset/main/Readme.pdf Fig. 4; "
    "results/survey-anu-hardware-c97701dfda0d/summary.json"
)
ANU_SUMMARY_SHA256 = "2c68a172b2278a8db2a009cd9d3989d894c9b83ef013a72fb468435fb9e752e2"
RESIDUALS = {
    "ANU-drone-motor-current-frames": {
        "blade_count": "A related one-motor rig photo shows two blades. The all-four-motor acquisition protocol does not specify which blades were fitted to these takes; acoustic order strength does not identify blade count.",
    },
    "AuDroK-frames": {
        "blade_count": "No verified fitted propeller for custom HP-X4/HP-E616P-1 or unmatched type IDs 29–32. Chamber Phantom runs 33–44 explicitly name Propeller 1/2 without blade counts, and field Phantom 4 RTK has no fit-to-take link after the documented swap. Avata supports different blade counts (stock 2925S and 3-/4-blade upgrades; no fitted configuration evidence).",
        "n_active": "48-FF and 57-FF explicitly invalid in all six publisher file rows. Pinned spectral scan reports the same 50.8902 Hz family in 46 and 8 frames respectively, not independent shafts or proof of flight.",
        "rotor_activity": "48-FF and 57-FF explicitly invalid. A comb shared by these different type IDs cannot verify standard quad operation; no all/off assignment.",
    },
    "IDMT-Berne-frames": {
        "n_rotors": "Two runs lack an Align model; the vendor sells both helicopters and 4-/6-rotor multicopters, so brand is insufficient.",
        "n_active": "Two normal Align flight runs have no count. Channel-0 spectrograms contain repeated flight tones, but crossing/spreading ridges and no independent RPM prevent shaft enumeration.",
        "blade_count": "Two Align and three Mavic runs lack subtype/installed propeller evidence.",
    },
    "SPCUP19-frames": {
        "blade_count": "KumamoTech data1/data2 exact model enRoute Zion PG560 is known, but report Figs. 4–5 show rotor disks or partly occluded hubs. No build BOM or installed propeller SKU.",
    },
    "Salford-DroneNoise-frames": {
        "blade_count": "Three Fp flyovers: deposited workbook has four rotors and 795 g, consistent with DJI FPV but not named or photographed in the campaign deposit. DJI stock propeller is three-blade; actual installation is not bound. No count inferred from BPF.",
    },
}


def decisions(dataset, key, ledger, anu):
    if dataset == "AuDroK-frames":
        take = key.rsplit("/", 1)[1]
        remark = ""
        sequence, phase = take.split("-", 2)[:2]
        if phase in PHASES:
            mics = ledger["phase_mics"][take]
            first = mics["1"]
            type_id = first["DroneType"]
            remark = first["Remarks_Meta"]
            agreed = (
                "DroneType",
                "Origin",
                "NRotors",
                "model",
                "Remarks_Meta",
                "Uniformity_Rotation",
                "MeasuredWeight_kg",
            )
            if (
                set(mics) != set("123456")
                or first["Origin"] != 52
                or any(any(m[field] != first[field] for field in agreed) for m in mics.values())
            ):
                raise ValueError(f"{take}: chamber mic ledger rows disagree")
            ids = ",".join(str(m["File-ID"]) for m in mics.values())
            sound_rows = (
                f"{ledger['source']} {ledger['sound_table']} File-IDs {ids} (DroneType={type_id})"
            )
            if (rotor_count := first["NRotors"]) is not None:
                evidence = f"All six chamber files link to type {type_id}, {first['model']} (NRotors={rotor_count})."
                source = f"{sound_rows} → {ledger['type_table']} D-ID {type_id}"
            elif type_id in {35, 36}:
                _, model, rotor_count, geometry = DRESDEN[type_id]
                evidence = (
                    f"Chamber sound-file code {type_id} matches Dresden filename code {type_id}, "
                    f"whose flight IDs identify {model}. The type row is absent from this SQL export."
                )
                source = f"{sound_rows}; {REPORT}#page=87 Appendix VI Table 2 and Dresden filename type codes; {geometry}"
            elif type_id in CHAMBER_MASS_MATCH:
                mass_g, model = CHAMBER_MASS_MATCH[type_id]
                if first["MeasuredWeight_kg"] != mass_g:
                    raise ValueError(
                        f"{take}: chamber mass no longer matches the acquisition table"
                    )
                rotor_count = 4
                evidence = (
                    f"Sound-file code {type_id} has MeasuredWeight_kg={mass_g} (gram-scale); "
                    f"Table 3 lists {model} at {mass_g} g. Inferred four shafts from that match "
                    "and airframe geometry; the type row is absent from this SQL export."
                )
                source = f"{sound_rows}; {AUDROK_TABLE_3}; {CHAMBER}"
            else:
                raise ValueError(f"{take}: unexpected chamber type {type_id}")
            yield "n_rotors", rotor_count, "source", evidence, source
            if "invalid" in remark.lower():
                return  # the acquisition team flagged this exact phase; its powered configuration is not established by protocol
            description = (
                f"{phase} is the standard {PHASES[phase]} phase (publisher remark: {remark!r})"
            )
            source = f"{source}; {AUDROK_PAPER} §3.1.1 and Fig. 4"
        else:
            type_id = int(phase)
            flight_ids, model, rotor_count, geometry = DRESDEN[type_id]
            if sequence not in flight_ids.split():
                raise ValueError(f"{take}: type code disagrees with the report flight-ID roster")
            source = f"{REPORT}#page=87 Appendix VI Table 2, flight ID {sequence}; {geometry}"
            yield (
                "n_rotors",
                rotor_count,
                "source",
                f"Flight {sequence}, type code {phase}, used the {model}. Count is the airframe geometry, not prop variant.",
                source,
            )
            description = f"Flight {sequence} is the normal field sortie of the {model}"
        if (stock := STOCK_PROPS.get(type_id)) and "propeller" not in remark.lower():
            model, sku, spec = stock
            yield (
                "blade_count",
                2,
                "source",
                (
                    f"Stock inference, not observed: the identified {model} has nominal {sku} two-blade propellers. "
                    "No replacement is specified for this recording."
                ),
                f"{source}; {spec}",
                "stock_configuration",
            )
        yield (
            "rotor_activity",
            "all",
            "source",
            f"{description}; standard operation during powered flight, not a per-sample count.",
            source,
            "flight_protocol",
        )
        yield (
            "n_active",
            rotor_count,
            "source",
            f"{description}; inferred {rotor_count} active in the rotor-on portion, not the disarmed edges.",
            source,
            "flight_protocol",
        )
    elif dataset == "ANU-drone-motor-current-frames":
        current = key.rsplit("/Recording_", 1)[1].removesuffix("mA")
        recording = f"Recording_{current}mA.mat"
        deposit = f"https://zenodo.org/records/16196947/files/{recording}"
        match = (
            "Fig. 5.4 explicitly uses the 1020 mA recording."
            if current == "1020"
            else f"The deposit identifies {recording} as part of this current-specific recording series; the filename preserves the deposited current value rather than the nominal protocol step."
        )
        operation = f"The thesis current-specific noise procedure operated all four motors. {match}"
        source = f"{deposit}; {ANU_THESIS}"
        yield "rotor_activity", "all", "source", operation, source
        yield "n_active", 4, "source", operation, source
        levels = anu[current]["bands"][0]["dB_over_room"].values()
        yield (
            "propulsion",
            "propellers",
            "cross-view",
            (
                f"Propeller operation is supported by the documented four-motor hover-equivalent protocol and photos of the array rig. "
                f"40–1800 Hz arm-pair levels rise {min(levels):.1f}–{max(levels):.1f} dB over the motor-off control at {current} mA."
            ),
            f"{deposit}; {ANU_SOURCE}",
        )
    elif dataset == "IDMT-Berne-frames" and "/align_random/" in key:
        yield (
            "rotor_activity",
            "all",
            "source",
            "Publisher identifies this Align run as normal random flight, not isolated bench operation; count and airframe subtype are unknown.",
            IDMT,
        )
    elif dataset == "SPCUP19-frames" and (photo := SPCUP_PHOTOS.get(key.split("__")[0])):
        yield "blade_count", 2, "source", *photo
    elif dataset == "zenodo_drone_noises" and key in {
        "raw/noises-test-drones/n121",
        "raw/noises-test-drones/n122",
    }:
        yield (
            "blade_count",
            2,
            "source",
            "Survey Table 2 identifies the two AS recordings. The matching 3DR IRIS microphone-rig photos show opposite paired blades.",
            AS,
        )
        yield (
            "environment",
            "indoors",
            "source",
            "AS recordings are documented separately from speech on the 1.8 m tripod in a 6 × 5 × 3 m room (~200 ms reverberation).",
            AS,
        )


def hardware(args):
    """Expand cited hardware decisions against the grouped-original inventory only.

    Run with the same PYTHONPATH and frozen annotation release as `build`.
    The overlay annotates the configured rotor-on portion, not every sample (for
    example, disarmed edges of takeoff/landing). It does not estimate shaft count
    or installed blades from the number of visible acoustic ridges.
    """
    probe = args.anu_spectral_summary.read_bytes()
    if hashlib.sha256(probe).hexdigest() != ANU_SUMMARY_SHA256:
        raise ValueError("Unexpected ANU evidence payload")
    anu = json.loads(probe)["recordings"]
    ledger = extract(args.audrok_xml)
    chamber_seen = set()
    groups = das_groups()
    release, parents = open_survey_release()
    raw = m100_by_flight(release, parents)
    fields = survey_fields()
    overlay, counts = [], {}
    for dataset in PARENTS:
        before, after, changed = Counter(), Counter(), Counter()
        number = 0
        rows = list(read_audio(release, parents[dataset], recording_only=True))
        for views, _, primary in grouped(dataset, rows, groups):
            number += 1
            key = views[0]["key"]
            visible = [raw[key]] if dataset == "michaels-frames" else views
            labels = dict(zip(fields, traits(visible, primary), strict=True))
            before.update(f for f in HARDWARE_FIELDS if labels[f] in {"unknown", "discordant"})
            if dataset == "AuDroK-frames" and labels["environment"] == "anechoic":
                chamber_seen.add(key.rsplit("/", 1)[1])
            for field, value, basis, evidence, source, *inference in decisions(
                dataset, key, ledger, anu
            ):
                if labels[field] == str(value):
                    continue
                if labels[field] not in {"unknown", "discordant"}:
                    raise ValueError(f"{dataset}/{key}/{field}: {labels[field]} is not uncertain")
                row = dict(
                    dataset=dataset,
                    key=key,
                    field=field,
                    value=value,
                    basis=basis,
                    evidence=evidence,
                    source=source,
                )
                if inference:
                    (row["inference"],) = inference
                overlay.append(row)
                labels[field] = str(value)
                changed[field] += 1
            after.update(f for f in HARDWARE_FIELDS if labels[f] in {"unknown", "discordant"})
        counts[dataset] = dict(
            groups=number,
            unknown_before=dict(before),
            changed=dict(changed),
            unknown_after=dict(after),
        )
    assert sum(c["groups"] for c in counts.values()) == 1518
    if chamber_seen != set(ledger["phase_mics"]):
        raise ValueError("Grouped chamber recordings do not match the published SQL inventory")
    overlay.sort(key=lambda r: (r["dataset"], r["key"], r["field"]))
    # One object per line lets reviewers inspect the individual recording evidence in Git.
    (EVIDENCE / "hardware.json").write_text(
        "[\n" + ",\n".join("  " + json.dumps(row, ensure_ascii=False) for row in overlay) + "\n]\n"
    )
    total = Counter()
    for c in counts.values():
        total.update(c["unknown_after"])
    report = {
        "annotation_release": RELEASE,
        "scope": "1518 grouped original observations; no raw-data or release mutation",
        "n_overlay_rows": len(overlay),
        "inferences": dict(Counter(row["inference"] for row in overlay if "inference" in row)),
        "by_dataset": counts,
        "residual_by_field": {f: total[f] for f in HARDWARE_FIELDS},
        "residual_reasons": RESIDUALS,
        "source_map": {
            "chamber": {
                "url": ledger["source"],
                "sha256": ledger["sha256"],
                "join_for_present_type_rows": ledger["join"],
                "absent_type_codes": [29, 30, 31, 32, 35, 36],
                "matched_phases": 546,
                "matching_mic_files": 3276,
                "rotor_count_basis": {
                    "SQL type rows": 308,
                    "Dresden filename type codes and Appendix VI": 133,
                    "recording mass and acquisition Table 3": 105,
                },
                "mass_crosswalk": {
                    str(code): {"model": model, "recording_mass_g": mass}
                    for code, (mass, model) in CHAMBER_MASS_MATCH.items()
                },
                "stock_prop_models_both_campaigns": {
                    model: {"nominal_part": part, "blades_per_rotor": 2, "source": spec}
                    for model, part, spec in STOCK_PROPS.values()
                },
                "stock_prop_exclusions": "Phantom 4 RTK and Pro: tagged Propeller 1/2 and swap described in Appendix IV Fig. 7. Avata: separately marketed 3-/4-blade swaps for the original airframe, https://www.masterairscrew.com/products/dji-avata-3-blade-upgrade-propeller-set-x4-orange.",
                "phase_and_speed_notes": "Origin 52, raw files. I for TO, D for LD, C for the five other phases; qualitative Uniformity_Rotation only, not RPM.",
                "anomalous_spectrum_source": "results/survey-speed-major/AuDroK-frames/metrics.json cases 48-FF and 57-FF",
            },
            "dresden": {
                "source": f"{REPORT} Appendix VI Table 2, PDF pages 87–89; file prefix flight ID and type code",
                "flight_counts": {"four_rotors": 45, "six_rotors": 11},
                "note": "Appendix VI lists the E616P-1 and named take IDs; use filename 03-36-S-30m for the key despite 15 m in the report. No type/shaft conflict.",
                "type_codes": {
                    str(code): {
                        "airframe": model,
                        "rotors": n,
                        "ids": ids.split(),
                        "geometry": geom,
                    }
                    for code, (ids, model, n, geom) in DRESDEN.items()
                },
            },
            "anu": {
                "source": ANU_SOURCE,
                "summary_sha256": ANU_SUMMARY_SHA256,
                "configuration_evidence": "All four motors operating in the current-specific acquisition (thesis §4.4.1, reused in §5.4.3). Fig. 5.4 names the 1020 mA recording also present in Zenodo 16196947; the filename currents are preserved separately from the nominal experimental settings. The preliminary single-motor transfer-function experiment is separate.",
                "artifact": "r2://ml-data/artifacts/survey-anu-hardware-c97701dfda0d/",
                "spectra_sha256": "da4e681722e0d297564acb2881cdd9262a9e4e023db6c389e1deaa7962cca1ed",
                "omnirun_job": "survey-anu-hardware-c977-9cf2d4",
                "coverage": "11 powered MAT files plus Room_noise, all verified against Zenodo MD5; Welch spectra fitted to central four seconds of eight under-motor channels. Visually inspected spectra, did not listen.",
            },
            "idmt": {
                "source": IDMT,
                "spectra": "results/survey-scene-20261130/idmt/IDMT-Berne-frames/{000,001}-audio-0.jpg",
                "models": "https://www.align.com.tw/index.php/manuals-en/multicopter",
            },
            "spcup": {
                team: {"evidence": ev, "source": src} for team, (ev, src) in SPCUP_PHOTOS.items()
            },
            "salford": "https://ndownloader.figshare.com/files/41805060 sheet flyovers (Fp, duplicate platform rows omit exact take binding); https://doi.org/10.61782/fa.2023.0249 Table 1 (other installed rigs); https://store.dji.com/product/dji-fpv-propellers",
            "as_test": AS,
        },
        "count_semantics": "n_rotors counts aircraft shafts; n_active counts configured operating shafts during the rotor-on interval. Stacked blades on the same shaft do not increase either count. All is inferred from controlled standard flight when not explicitly logged.",
    }
    (EVIDENCE / "hardware-summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"rows": len(overlay), "unknown": report["residual_by_field"]}))


# audrok-ledger (was writing/slides/2026-11-28_generator-week/extract-survey-audrok-ledger.py)
LEDGER_URL = (
    "https://mobilithek.info/mdp-api/files/aux/607921792037576704/SQL_tables_AuDroK_20230620.xml"
)
LEDGER_SHA256 = "ff98519aa808130941301e9877af5024902247e9e974cb0c152a1ac60ae72fbc"
RECORD = re.compile(r"\(((?:'(?:\\.|[^'\\])*'|[^'()])*)\)(?:,|$)")
PHASE = re.compile(r"(\d{2}-(?:TO|H1|FF|H2|FB|HF|LD))-Mi([1-6])")
SOUND_TABLE = "tb_single_dr_freefield_data"
TYPE_TABLE = "tb_dronetypes"


def rows(sql, table):
    match = re.search(rf"^CREATE TABLE `{table}` \(\n(.*?)^\)", sql, re.M | re.S)
    if match is None:
        raise ValueError(f"No CREATE TABLE `{table}` in the ledger SQL")
    cols = match[1]
    names = re.findall(r"^  `([^`]+)`", cols, re.M)
    for block in re.findall(rf"^INSERT INTO `{table}` VALUES (.*);$", sql, re.M):
        for item in RECORD.finditer(block):
            fields = next(csv.reader([item[1]], quotechar="'", escapechar="\\"))
            yield dict(zip(names, map(str.strip, fields), strict=True))


def extract(path):
    xml = path.read_bytes()
    if hashlib.sha256(xml).hexdigest() != LEDGER_SHA256:
        raise ValueError(f"{path}: unexpected source XML payload")
    binary = ET.fromstring(xml).find(".//{*}binary")
    if binary is None or binary.text is None:
        raise ValueError(f"{path}: no binary payload in source XML")
    payload = binary.text
    sql = base64.b64decode(payload, validate=True).decode("utf-8").replace("\r\n", "\n")
    aircraft = {r["D-ID"]: r for r in rows(sql, TYPE_TABLE)}
    phases = defaultdict(dict)
    for r in rows(sql, SOUND_TABLE):
        if not (match := PHASE.fullmatch(r["FileName"])):
            continue
        stem, mic = match.groups()
        if mic in phases[stem]:
            raise ValueError(f"duplicate file {stem}-Mi{mic}")
        a = aircraft.get(r["DroneType"])
        model = " ".join(filter(None, [a["DroneType_Name"], a["DroneType_SubSpec"]])) if a else None
        phases[stem][mic] = {
            "File-ID": int(r["File-ID"]),
            "Origin": int(r["Origin"]),
            "DroneType": int(r["DroneType"]),
            "NRotors": int(a["NRotors"]) if a else None,
            "model": model,
            "Data_Descriptor": r["Data_Descriptor"],
            "Proc_Status": r["Proc_Status"],
            "ReplayTime_Sek": float(r["ReplayTime_Sek"]),
            "MeasuredWeight_kg": float(r["MeasuredWeight_kg"]),
            "Uniformity_Rotation": r["Uniformity_Rotation"],
            "Remarks_Meta": r["Remarks_Meta"],
        }
    return {
        "source": LEDGER_URL,
        "sha256": LEDGER_SHA256,
        "sound_table": SOUND_TABLE,
        "type_table": TYPE_TABLE,
        "join": "tb_single_dr_freefield_data.DroneType = tb_dronetypes.`D-ID`",
        "phase_mics": dict(sorted(phases.items())),
    }


def audrok_ledger(args):
    """Read the separate Mobilithek AuDroK metadata offer without executing its SQL.

    Input: SQL_tables_AuDroK_20230620.xml from offer 607921792037576704.
    Output (stdout): selected source facts keyed by the public session/phase stem.
    The audio release is unchanged and never opened here.
    """
    print(json.dumps(extract(args.xml), sort_keys=True, ensure_ascii=False))


# wind-evidence (was writing/slides/2026-11-28_generator-week/prepare_wind_evidence.py)
DAS_PAPER = "https://arxiv.org/html/2510.15383v1#A1.F8 (larger drone; geometry and LF contrast, not a universal per-take call)"
AUDROK_PROBE = "src/data_processing/sources/audrok.py GEOMETRY_ANECHOIC (uni Slurm 37560802 Mi4 probe; pressure vs velocity unresolved)"
VIRTUAL_AUDIO = {"array_sum_audio"}
POSITIVE = {"significant", "mixed"}
DAS_ROLES = {"mic1_soundskrit": "M_center", "mic2_8array-down": "M_down", "mic3_8array-up": "M_up"}


def source_groups():
    groups = das_groups()
    release, parents = open_survey_release()
    raw = "recording_with_motor_speed"
    raw_keys = {flight: r["key"] for flight, r in m100_by_flight(release, parents).items()}
    for name in PARENTS:
        if name == "drone_audio":  # Al-Emadi clips are not original observations.
            continue
        rows = list(read_audio(release, parents[name], recording_only=True))
        idx = release.index(
            raw if name == "michaels-frames" else name,
            parents[raw if name == "michaels-frames" else name].version,
        )
        for views, _, _ in grouped(name, rows, groups):
            keys = [r["key"] for r in views]
            anchor = next((key for key in keys if "__mic1_soundskrit-" in key), keys[0])
            records = [
                idx.record(raw_keys[k] if name == "michaels-frames" else k, windows=False)
                for k in keys
            ]
            yield name, anchor, records, idx


def roles(records):
    for record in records:
        named = DAS_ROLES.get(record.get("source_detail", {}).get("mic"))
        for role, result in sorted((record["wind_detail"] or {}).get("roles", {}).items()):
            yield record, role, named or role, result


def live_channels(result):
    return [c for c in result.get("channels", []) if not c["dead"] and c["covered_s"] > 0]


def fraction(c, field):
    return (c.get(field) or 0) / c["covered_s"]


def strong_buffeting(c):
    # Do not rename the don't-know bin: require persistent, clearly elevated broadband LF,
    # with temporal modulation unlike the reference band, on this individual channel.
    return (
        not c.get("lf_attenuated")
        and fraction(c, "buffeting_like_s") >= 0.60
        and (c.get("tilt_db") or 0) >= 25
        and (c.get("rho") or 0) >= 0.22
        and c.get("rho_ref") is not None
        and c["rho"] - c["rho_ref"] >= 0.12
        and (c.get("gust_db") or 0) - (c.get("gust_ref_db") or 0) >= 1.0
        and c.get("level_dbfs") is not None
        and c["level_dbfs"] >= -50
        and (c.get("clip_fraction") or 0) <= 0.005
    )


def referenced_positive(c):
    return c["wind"] in POSITIVE and (c.get("wind_acoustic_reference_s") or 0) >= 0.8 * c["wind_s"]


def chamber_passby(key, c):
    # Published pressure/velocity assignment is unknown. Mark only a large, channel-specific
    # transient with positive wind/1 broadband evidence, not wind from the anechoic setting.
    return (
        "anechoic_transit/" in key
        and c["channel"] == 3
        and c["buffeting_like_s"] >= 1.95
        and (c.get("tilt_p90_db") or 0) >= 30
        and (c.get("disparity_p90_db") or 0) >= 20
        and (c.get("rho_p90") or 0) >= 0.20
        and c.get("level_dbfs") is not None
        and c["level_dbfs"] >= -50
    )


def calm(c):
    return c["wind"] == "not_significant" and not c.get("lf_attenuated")


def recorded_signal(c, what):
    duration = c["covered_s"]
    secs = c[what]
    return f"ch {c['channel']}: {secs:.1f}/{duration:.1f} s"


def ref_trace(record, role):
    return f"drone-recording-annotations@{RELEASE[:12]} {record['dataset']}@{record['version'][:12]} {record['key']} wind_detail.roles.{role}"


def block_archive(root):
    cache = {}
    for variant in ("wind-val-a", "wind-val-b", "wind-val-c", "wind-final", "wind-exact"):
        for path in sorted((root / variant).glob("*.jsonl")):
            with path.open() as fh:
                for lineno, line in enumerate(fh, 1):
                    row = json.loads(line)
                    if not all(k in row for k in ("dataset", "version", "key", "entries")):
                        continue
                    for role, data in row["entries"].items():
                        if not any(v.get("blocks") for v in data.get("views", [])):
                            continue
                        ident = row["dataset"], row["version"], row["key"], role
                        cache[ident] = (
                            f"results/wind_validation/{variant}/{path.name}:{lineno}",
                            data,
                        )
    return cache


def block_witness(record, role, c, archive, *, want, comparator=None):
    import numpy as np

    from data_processing.recording_annotations import wind

    hit = archive.get((record["dataset"], record["version"], record["key"], role))
    if not hit:
        return None
    src, data = hit
    best = None
    for view in data["views"]:
        if c["channel"] not in view.get("channels", []):
            continue
        i = view["channels"].index(c["channel"])
        j = None
        if comparator is not None:
            if comparator["channel"] not in view["channels"]:
                continue
            j = view["channels"].index(comparator["channel"])
        for block in view.get("blocks", []):
            blk = {
                k: np.asarray(v, dtype=float) if isinstance(v, list) and k != "valid" else v
                for k, v in block.items()
            }
            blk["pair_geometry"] = view["pair_geometry"]
            # Reclassify the archived features with the frozen thresholds, not preliminary labels.
            states, modes, flags = wind.classify_block(
                blk, np.array(view["dead"]), np.array(view["lf_attenuated"])
            )
            if not (
                (want == "buffeting_like" and flags[i])
                or (want == "wind" and states[i] == "wind" and modes[i] == "acoustic_reference")
            ):
                continue
            if j is not None and states[j] != "clean":
                continue
            rank = (block["rho"][i] or 0) - (block["rho_ref"][i] or 0)
            if best is None or rank > best[0]:
                best = (
                    rank,
                    view["start_s"] + block["start_s"],
                    block["span_s"],
                    block["tilt_db"][i],
                )
    if best is None:
        return None
    rho_delta, start, span, tilt = best
    matched = f"; ch {comparator['channel']} clean in the same block" if comparator else ""
    return f"{src}, {start:.2f}–{start + span:.2f} s (LF tilt {tilt:.1f} dB, Δρ {rho_delta:+.2f}{matched})"


def paired_witness(record, role, pos, neg, result, archive, pcm):
    witness = block_witness(record, role, pos, archive, want="wind", comparator=neg)
    if witness:
        return witness
    ident = record["dataset"], record["version"], record["key"]
    independent = pcm.get(ident)
    if independent is not None:
        hp = {c["channel"]: c["lf_attenuated"] for c in live_channels(result)}
        views = [
            {
                **v,
                "pair_geometry": bool(v["blocks"][0]["pair_geometry"]),
                "dead": [False] * len(v["channels"]),
                "lf_attenuated": v.get(
                    "lf_attenuated", [hp.get(ch, False) for ch in v["channels"]]
                ),
            }
            for v in independent["roles"].get(role, [])
            if v["blocks"]
        ]
        witness = block_witness(
            record,
            role,
            pos,
            {(*ident, role): (independent["trace"], {"views": views})},
            want="wind",
            comparator=neg,
        )
        if witness:
            return witness
    # Within one PCM role the same call read a single common support for all
    # channels. Inclusion-exclusion gives a lower bound on simultaneous support.
    seconds = result.get("measure", {}).get("seconds_analysed")
    if seconds:
        overlap = pos["wind_acoustic_reference_s"] + neg["clean_s"] - seconds
        if overlap >= 1.0:
            return f"shared PCM clock; at least {overlap:.1f} s overlap by inclusion–exclusion"
    return None


def intermittent_channels(physical):
    for r, role, label, res in physical:
        for c in live_channels(res):
            if c["wind"] == "mixed" and c["clean_s"] >= 1.0:
                yield r, role, label, c


def repeated_broadband(record, role, c, archive):
    hit = archive.get((record["dataset"], record["version"], record["key"], role))
    # Repeated, unambiguously high excursions in wide/mono roles may not persist
    # for most of the recording. Demand two elevated octaves and reject global
    # transients via the reference band's modulation, rather than using weather.
    if not hit or fraction(c, "buffeting_like_s") < 0.25 or c.get("level_dbfs", -100) < -50:
        return None
    if c.get("lf_attenuated") or (c.get("clip_fraction") or 0) > 0.005:
        return None
    src, data = hit
    blocks = []
    for view in data["views"]:
        if c["channel"] not in view.get("channels", []):
            continue
        i = view["channels"].index(c["channel"])
        for b in view["blocks"]:
            rho, ref, gust, gust_ref, tilt = (
                b[k][i] for k in ("rho", "rho_ref", "gust_db", "gust_ref_db", "tilt_db")
            )
            if not b["valid"][i] or None in (rho, ref, gust, gust_ref, tilt):
                continue
            sub = [s[i] for s in b["sub_excess_db"] if s[i] is not None and s[i] >= 18]
            if (
                len(sub) >= 2
                and tilt >= 25
                and rho >= 0.18
                and rho - ref >= 0.15
                and gust - gust_ref >= 1.5
            ):
                blocks.append((view["start_s"] + b["start_s"], b["span_s"], tilt, rho - ref))
    seconds = sum(b[1] for b in blocks)
    coverage = data["merged"].get("coverage_s", 0)
    if coverage and len(blocks) >= 3 and seconds / coverage >= 0.1:
        start, span, tilt, rho = max(blocks, key=lambda b: b[3])
        return (
            seconds,
            coverage,
            (
                f"{src}, {len(blocks)} blocks; e.g. {start:.2f}–{start + span:.2f} s, "
                f"LF tilt {tilt:.1f} dB and Δρ {rho:+.2f}"
            ),
        )
    return None


def assess_group(dataset, records, archive, pcm):
    measured = list(roles(records))
    physical = [x for x in measured if x[1] not in VIRTUAL_AUDIO]
    trace = ref_trace
    for r, role, label, res in physical:
        ch = live_channels(res)
        p = [c for c in ch if referenced_positive(c)]
        n = [c for c in ch if calm(c)]
        if dataset == "AuDroK-frames":
            continue
        for pos in sorted(p, key=lambda c: fraction(c, "wind_acoustic_reference_s"), reverse=True):
            for neg in sorted(n, key=lambda c: fraction(c, "clean_s"), reverse=True):
                if min(pos["covered_s"], neg["covered_s"]) < 0.8 * max(
                    pos["covered_s"], neg["covered_s"]
                ):
                    continue
                w = paired_witness(r, role, pos, neg, res, archive, pcm)
                if not w:
                    continue
                evidence = (
                    f"{label} has both spatially referenced broadband LF buffeting ({recorded_signal(pos, 'wind_acoustic_reference_s')}) "
                    f"and a low-buffeting channel ({recorded_signal(neg, 'clean_s')} clean); other channels may be unresolved."
                )
                return (
                    "varies_by_mic",
                    "cross-view",
                    evidence,
                    "; ".join(x for x in (trace(r, role), w) if x),
                )
    if dataset == "D3SET-frames":
        # The final validation pass independently tiled the array recorder. A few
        # sustained positive/negative channel splits were missed by the release's
        # other fixed windows. Require both verdicts in the same exact-pin archive
        # and a time-aligned positive/negative witness; do not upgrade onboard mono.
        for r, role, _, res in physical:
            if role != "array_audio" or res["wind"] != "not_significant":
                continue
            hit = archive.get((r["dataset"], r["version"], r["key"], role))
            if hit is None or "/wind-final/" not in hit[0]:
                continue
            cs = live_channels(hit[1]["merged"])
            pp = sorted(
                (c for c in cs if referenced_positive(c)), key=lambda c: c["wind_s"], reverse=True
            )
            nn = sorted((c for c in cs if calm(c)), key=lambda c: c["clean_s"], reverse=True)
            for pos in pp:
                for neg in nn:
                    witness = block_witness(r, role, pos, archive, want="wind", comparator=neg)
                    if witness:
                        evidence = (
                            f"Alternate ground-array windows show LF buffeting ({recorded_signal(pos, 'wind_acoustic_reference_s')}) "
                            f"and a distinct clear channel ({recorded_signal(neg, 'clean_s')} clean); "
                            "the release used different windows, and onboard remains unclear."
                        )
                        return (
                            "varies_by_mic",
                            "cross-view",
                            evidence,
                            f"{trace(r, role)}; {witness}",
                        )
    if len(physical) > 1:
        # A previously positive mic did not become a negative merely because the
        # other recorders were inconclusive. Retain the positive, not a spatial split.
        positives = [
            (r, role, label, c)
            for r, role, label, res in physical
            for c in live_channels(res)
            if referenced_positive(c)
        ]
        if positives:
            r, role, label, c = max(
                positives, key=lambda v: fraction(v[3], "wind_acoustic_reference_s")
            )
            evidence = (
                f"{label} has spatially referenced LF buffeting "
                f"({recorded_signal(c, 'wind_acoustic_reference_s')}); "
                "the other views lack a proven simultaneous clear comparator."
            )
            return "wind_on_some_mics", "cross-view", evidence, trace(r, role)
    if dataset == "AuDroK-frames" and len(records) == 1 and records[0]["wind"] == "unknown":
        for r, role, _, res in physical:
            for c in live_channels(res):
                if not chamber_passby(r["key"], c):
                    continue
                evidence = (
                    f"Mi4 ({recorded_signal(c, 'buffeting_like_s')}) shows transient broadband LF; "
                    f"90th-percentile LF tilt {c['tilt_p90_db']:.0f} dB, LF excess over array floor "
                    f"{c['disparity_p90_db']:.0f} dB. Probe type and cause unresolved."
                )
                w = block_witness(r, role, c, archive, want="buffeting_like")
                return (
                    "buffeting_like",
                    "acoustic",
                    evidence,
                    "; ".join(
                        x for x in (trace(r, role), w, pcm_panel(r, pcm, c), AUDROK_PROBE) if x
                    ),
                )
    if any(r["wind"] == "mixed" for r in records):
        if list(intermittent_channels(physical)):
            # Two observed states *on the same channel* are required for a
            # temporal mixture. Clear time on a different mic is not a substitute.
            return None
        candidates = [
            (r, role, label, c)
            for r, role, label, res in physical
            for c in live_channels(res)
            if c["wind"] in POSITIVE
        ]
        if candidates:
            r, role, label, c = max(candidates, key=lambda v: fraction(v[3], "wind_s"))
            caveat = (
                " AuDroK probe types are not mapped to channels."
                if dataset == "AuDroK-frames"
                else ""
            )
            evidence = (
                f"{label} has recorded buffeting ({recorded_signal(c, 'wind_s')}); no channel "
                "establishes both clear and buffeting intervals, and there is no proved simultaneous contrast."
                f"{caveat}"
            )
            return "wind_on_some_mics", "cross-view", evidence, trace(r, role)
        return None
    if dataset in {"Salford-DroneNoise-frames", "QMUL-insitu-aerial-frames"}:
        candidates = []
        for r, role, label, res in physical:
            for c in live_channels(res):
                if c["wind"] != "unknown":
                    continue
                w = repeated_broadband(r, role, c, archive)
                if w:
                    candidates.append((w, r, role, label, c))
        if candidates:
            (secs, cov, w), r, role, label, c = max(candidates, key=lambda v: v[0][0] / v[0][1])
            evidence = (
                f"{label} ch {c['channel']}: {secs:.1f}/{cov:.1f} s in repeated LF bursts, "
                "with at least two LF octaves 18 dB above the reference band and distinct modulation. Cause unverified."
            )
            return (
                "buffeting_like",
                "acoustic",
                evidence,
                "; ".join(x for x in (trace(r, role), w, pcm_panel(r, pcm, c)) if x),
            )
    candidates = []
    for r, role, label, res in physical:
        for c in live_channels(res):
            if strong_buffeting(c) and c["wind"] not in POSITIVE:
                candidates.append((r, role, label, c))
    if candidates:
        r, role, label, c = max(
            candidates,
            key=lambda v: (fraction(v[3], "buffeting_like_s"), v[3]["tilt_db"], v[3]["rho"]),
        )
        evidence = (
            f"{label}, {recorded_signal(c, 'buffeting_like_s')} with unsteady broadband 23–188 Hz; "
            f"line-free tilt {c['tilt_db']:.0f} dB, LF/reference comodulation {c['rho']:.2f}/{c['rho_ref']:.2f}. Cause unverified."
        )
        publisher = DAS_PAPER if label == "M_down" and "__drone1" in r["key"] else None
        w = block_witness(r, role, c, archive, want="buffeting_like")
        panel = pcm_panel(r, pcm, c)
        return (
            "buffeting_like",
            "acoustic",
            evidence,
            "; ".join(x for x in (trace(r, role), w, panel, publisher) if x),
        )
    return None


def negligible_recorded_lf(record, role, pcm, archive):
    import numpy as np

    entry = pcm.get((record["dataset"], record["version"], record["key"])) or {}
    windows = entry.get("roles", {}).get(role, [])
    if len(windows) != 1 or "null_bands" not in windows[0]:
        return None
    w = windows[0]
    s = w["null_bands"]
    cov = w["end_s"] - w["start_s"]
    if not record["info"].get("duration_s") or cov < 0.995 * record["info"]["duration_s"]:
        return None
    nch = len(w["channels"])
    if nch != record["info"].get("n_channels") or any(w["lf_attenuated"]):
        return None
    p95, p995, peak = np.max(s["nonharmonic_lf_pct_db"], axis=0)
    quiet = max(s["quiet_lf_resid_max_db"])
    if p95 > -18 or p995 > -12 or peak > -9 or quiet > -11 or max(s["max_burst_s"]) > 0:
        return None
    evidence = (
        f"All {nch} microphones, {cov:.1f} s: line-excluded 20–190 Hz was ≤{p995:.1f} dB "
        f"relative to total 20–2000 Hz power in 99.5% of frames on each mic; "
        f"quiet-decile worst {quiet:.1f} dB; maximum residual {peak:.1f} dB. Not a listening or wind-cause claim."
    )
    ident = record["dataset"], record["version"], record["key"], role
    archive_trace = archive[ident][0] if ident in archive else None
    return (
        "low_residual_lf",
        "acoustic",
        evidence,
        "; ".join(x for x in (entry["trace"], entry.get("panel"), archive_trace) if x),
    )


def control_checks():
    release, _ = open_survey_release()
    summary = {}
    for dataset in ("DREGON-frames", "DroneAudioSet", "UaVirBASE-frames"):
        idx = release.index(dataset)
        by_role = defaultdict(Counter)
        for key in idx.keys({"provenance_kind": "control", "has_audio": True}):
            record = idx.record(key, windows=False)
            for _, _, label, result in roles([record]):
                ch = live_channels(result)
                if ch:
                    by_role[label]["measured"] += 1
                    by_role[label]["strong_buffeting_like"] += any(strong_buffeting(c) for c in ch)
                    by_role[label]["acoustic_reference_positive"] += any(
                        referenced_positive(c) for c in ch
                    )
        summary[dataset] = by_role
    return summary


VISUALLY_REVIEWED = {
    "pcm-das/DroneAudioSet-070.png": "F450 high throttle upper array; stable harmonics near 220 and 440 Hz with modest LF.",
    "pcm-das/DroneAudioSet-071.png": "Same condition's lower array, ch 7; broadband surges at ~7 s and ~9.5 s not just a rotor line; the upper array does not establish all mics are clear.",
    "pcm-das/DroneAudioSet-066.png": "F330 low throttle lower array: LF-heavy but substantially more stationary; this file does not pass the per-channel persistent modulation screen.",
    "pcm-large/AuDroK-frames-018.png": "40-FF: Mi4 rises from roughly -90 to -25 dBFS (max LF octave) at 7 s while Mi6 mostly retains rotor lines; no validated Mi4 pressure/velocity mapping.",
    "pcm-large/UaVirBASE-frames-179.png": "Strong broad LF with distinct time levels by mast channel; the best channel shows clipping in the release, so this take is not promoted. Geometry does not support cross-channel pressure attribution.",
    "pcm-large/Salford-DroneNoise-frames-177.png": "Yn ev1: broad, time-varying LF exceeds the higher reference, not only the fly-past rotor ridge. Widely spaced microphones cannot certify cause.",
    "pcm-other/QMUL-insitu-aerial-frames-160.png": "Independent aerial and ground clips plotted on their own clocks; archival aerial windows include LF bursts that the plotted quiet window does not.",
    "pcm-other/new_motor_data-frames-187.png": "FLY022 stereo: both microphones' 140/280/420-Hz lines dominate these windows; do not decide from LF-to-high ratio alone.",
    "pcm-large/D3SET-frames-031.png": "Ground- and onboard-role signals include separate LF and rotor structure; same-window spatial witnesses come from exact archived blocks, not this plot's unaligned comparison.",
    "pcm-null-control/null-AIRA-UAS-frames-008.png": "Recording6's all-eight scan covers 33.408 s (21 ms lost to the shorter channels); strong 95/190 Hz lines remain before masking, but the line-excluded test passes.",
    "pcm-null-control/null-DREGON-frames-000.png": "Documented Motor2 downwash on ch 0 separates from the mainly tonal ch 3; the exposed channel fails the residual threshold by >7 dB over the selected 10.2 s.",
    "pcm-null/null-AIRA-UAS-frames-000.png": "Bench Recording4 does not pass the negative screen: worst residual p95 −2.1 dB and 2.37 s above −8 dB.",
    "pcm-null/null-SDU-DroneBatArray-frames-016.png": "1 m mono take does not pass the negative screen, with broadband LF underneath prominent periodic lines; capsule cause still unknown.",
}


def pcm_panel(record, pcm, c):
    entry = pcm.get((record["dataset"], record["version"], record["key"])) or {}
    # These particular panels were visually inspected, including the noted channel.
    panels: dict[str | None, set[int]] = {
        "AuDroK-frames-018.png": {3},
        "DroneAudioSet-071.png": {3, 7},
        "Salford-DroneNoise-frames-177.png": {2, 7},
    }
    if c["channel"] in panels.get(entry.get("image"), ()):
        return entry["panel"]
    return None


def reason_for(dataset, records):
    measured = list(roles(records))
    rs = [res["reason"] for _, _, _, res in measured]
    labels = {r["wind"] for r in records}
    if not rs:
        return "no original PCM measure"
    if set(rs) == {"too_short"}:
        return "less than one second of valid PCM"
    if any(role in VIRTUAL_AUDIO for _, role, _, _ in measured):
        return "individual microphones unavailable in published array sums; Mic1 inconclusive"
    if len(records) > 1 or len(measured) > 1:
        reason = "recorder views do not establish a positive/negative split"
        if "lf_attenuated" in rs:
            reason += "; LF attenuated in at least one view"
        return reason
    if "lf_attenuated" in rs:
        return "LF attenuation limits a negative call"
    if "buffeting_like_unverified" in rs:
        return "unverified LF: intermittent, weak, or not separable from tonal/acoustic rumble"
    if dataset == "AuDroK-frames":
        return "no decisive transient LF/decorrelation; mixed probe types and common-mode coupling"
    if dataset == "UaVirBASE-frames":
        return "no decisive broadband LF; widely spaced mast cannot certify capsule pressure"
    if "unknown" in labels:
        return "LF dominance lacks decisive temporal/spatial evidence"
    return "no supported reclassification"


def pcm_review_plan(groups, path, *, null_cohort=False):
    """Stratified by dataset, raw evidence class, and sensor/campaign family."""
    buckets = defaultdict(list)
    for dataset, key, records, idx, baseline in groups:
        if null_cohort:
            if dataset in {"AIRA-UAS-frames", "SDU-DroneBatArray-frames"} or (
                dataset == "DREGON-frames" and key == "motor_Motor2_70"
            ):
                buckets["null", key, ""].append((0, key, records, idx))
            continue
        if baseline not in {"unknown", "discordant", "mixed"}:
            continue
        if dataset == "DroneAudioSet":
            family = (
                key.split("__", 1)[0].split("_", 1)[1],
                "F450" if "__drone1" in key else "F330",
                "high" if "throttle-high" in key else "low",
            )
        elif dataset == "AuDroK-frames":
            family = key.split("/")[2]
        elif dataset == "SPCUP19-frames":
            family = key.split("__", 1)[0]
        elif dataset == "D3SET-frames":
            family = key.split("/")[2]
        else:
            family = ""
        evidence_class = "gray"
        strength = -1.0
        for _, role, label, result in roles(records):
            if role in VIRTUAL_AUDIO:
                continue
            for c in live_channels(result):
                if c["wind"] in POSITIVE:
                    evidence_class = "positive"
                elif evidence_class == "gray" and strong_buffeting(c):
                    evidence_class = "broadband"
                if label not in {"M_center", "M_up"}:
                    strength = max(strength, fraction(c, "buffeting_like_s"))
        buckets[dataset, family, evidence_class].append((strength, key, records, idx))
    rows, manifests = [], {}
    from data_processing.streams import open_repository

    repo = open_repository()
    for (_dataset, _family, _), cases in sorted(buckets.items()):
        cases.sort(key=lambda c: (c[0], c[1]))
        for i in sorted({0, len(cases) - 1}):
            _, _, records, idx = cases[i]
            for rec in records:
                target = {}
                for _, role, label, result in roles([rec]):
                    if role in VIRTUAL_AUDIO:
                        continue
                    cs = live_channels(result)
                    if not cs:
                        continue
                    c = max(
                        cs,
                        key=lambda c: (
                            c["wind"] in POSITIVE,
                            fraction(c, "buffeting_like_s"),
                            c.get("tilt_db") or 0,
                        ),
                    )
                    n = min(
                        cs,
                        key=lambda c: (
                            not calm(c),
                            fraction(c, "buffeting_like_s"),
                            c.get("tilt_db") or 0,
                        ),
                    )
                    spans = result.get("measure", {}).get("views_s", [])
                    if not spans:
                        continue
                    # The null cohort is whole-record; other views are bounded independent excerpts.
                    ids = sorted({x["channel"] for x in cs})
                    if null_cohort:
                        if len(spans) != 1 or spans[0][1] - spans[0][0] > 60:
                            continue
                        windows = spans
                        if rec["info"].get("n_channels") is not None:
                            ids = list(range(rec["info"]["n_channels"]))
                    else:
                        windows = []
                        if len(spans) == 1 and spans[0][1] - spans[0][0] > 12:
                            a, b = spans[0]
                            spans = [(a, a + (b - a) / 2), (a + (b - a) / 2, b)]
                        for a, b in spans if len(spans) <= 2 else [spans[0], spans[-1]]:
                            mid = (a + b) / 2
                            windows.append([max(a, mid - 3), min(b, mid + 3)])
                    target[role] = {
                        "channels": ids,
                        "plot_channels": sorted({c["channel"], n["channel"]}),
                        "windows": windows,
                        "label": label,
                    }
                if not target:
                    continue
                ident = rec["dataset"], rec["version"]
                if ident not in manifests:
                    manifests[ident] = repo.manifest(*ident)
                manifest = manifests[ident]
                key = rec["key"]
                loc, sample = idx.locate(key)
                shard = manifest.shards[loc.shard]
                prefix = "null-" if null_cohort else ""
                rows.append(
                    {
                        "dataset": ident[0],
                        "version": ident[1],
                        "key": key,
                        "id": f"{prefix}{ident[0]}-{len(rows):03}",
                        "shard": loc.shard,
                        "digest": shard.digest,
                        "shard_bytes": shard.size,
                        "layout": sample.get("layout"),
                        "fields": {f: [loc.offset + o, n] for f, o, n in loc.fields},
                        "roles": target,
                        "plot": i == len(cases) - 1,
                        "null_cohort": null_cohort,
                    }
                )
    path.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    print(f"PCM plan: {len(rows)} original recorder views")


def load_remaining(paths):
    results = {}
    for path in paths:
        source = path.resolve().relative_to(REPO)
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            row = json.loads(line)
            ident = row["dataset"], row["key"]
            if ident in results:
                raise ValueError(f"Duplicate whole-group scan result {ident}")
            results[ident] = {**row, "trace": f"{source}:{lineno}"}
    return results


def low_residual_recorded_band(review):
    # The original r1 packet uses this state name; it contains no human audibility result.
    if review["state"] != "no_audible_buffeting":
        return None
    measures = review["measures"]
    assert review["all_roles_exhausted"] and all(
        m["status"] == "no_audible_buffeting" for m in measures
    )
    n = sum(m["n_channels"] for m in measures)
    p995 = max(m["residual_p995_db"] for m in measures)
    quiet = max(m["quiet_peak_db"] for m in measures)
    duration = min(m["duration_s"] for m in measures)
    evidence = (
        f"All {len(measures)} released audio roles ({n} channels, shortest assessed span {duration:.1f} s): "
        f"line-excluded 20–190 Hz was ≤{p995:.1f} dB relative to 20–2000 Hz in 99.5% of frames on every channel; "
        f"quiet-decile worst {quiet:.1f} dB. In-band residual only; audibility and cause not established."
    )
    return "low_residual_lf", "acoustic", evidence, review["trace"]


def wind_evidence(args):
    """Review grouped originals against source facts, wind/1 channel and block evidence.

    Run with PYTHONPATH=src:scripts. The PCM plan (optional) is a metadata-only export of
    precisely located windows for independent spectral review on uni-cpu. This
    command does not read any audio or modify the frozen annotation release.
    """
    groups = []
    for dataset, key, records, idx in source_groups():
        labels = set()
        for r in records:
            assert r is not None, (dataset, key)
            labels.add(r["wind"])
        baseline = next(iter(labels)) if len(labels) == 1 else "discordant"
        groups.append((dataset, key, records, idx, baseline))
    baseline_counts = Counter(g[-1] for g in groups)
    assert (
        len(groups) == 1518
        and baseline_counts["unknown"] == 858
        and baseline_counts["discordant"] == 381
    ), baseline_counts
    if args.pcm_plan:
        pcm_review_plan(groups, args.pcm_plan, null_cohort=args.null_cohort)
        return
    pcm = {}
    runs = []
    for path in args.pcm_review:
        source = path.resolve().relative_to(REPO)
        rows_this_run = []
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            r = json.loads(line)
            if r["roles"]:
                r["trace"] = f"{source}:{lineno}"
                r["panel"] = (source.parent / r["image"]).as_posix() if r["image"] else None
                ident = r["dataset"], r["version"], r["key"]
                # Whole-record results carry a stricter measure than excerpt-only checks.
                if ident not in pcm or any(
                    "null_bands" in w for ws in r["roles"].values() for w in ws
                ):
                    pcm[ident] = r
                rows_this_run.append(r)
        runs.append(
            dict(
                source=source.as_posix(),
                recorders=len(rows_this_run),
                role_windows=sum(len(v) for r in rows_this_run for v in r["roles"].values()),
            )
        )
    remaining = load_remaining(args.remaining_results)
    archive = block_archive(REPO / "results/wind_validation")
    rows = []
    by_source = defaultdict(
        lambda: {
            "baseline": Counter(),
            "final": Counter(),
            "basis": Counter(),
            "target_transition": Counter(),
            "unknown_reason": Counter(),
            "block_archive_groups": 0,
            "pcm_review_groups": 0,
            "measured_index_groups": 0,
            "recorded_band_scan": Counter(),
        }
    )
    channel_seconds = 0.0
    for dataset, key, records, _, baseline in groups:
        tally: dict[str, Any] = by_source[dataset]
        tally["baseline"][baseline] += 1
        role_list = list(roles(records))
        identifiers = [(r["dataset"], r["version"], r["key"], role) for r, role, _, _ in role_list]
        tally["block_archive_groups"] += any(id_ in archive for id_ in identifiers)
        tally["pcm_review_groups"] += any(
            (pcm.get(id_[:3]) or {}).get("roles", {}).get(id_[3]) for id_ in identifiers
        )
        tally["measured_index_groups"] += any(
            live_channels(result) for _, _, _, result in role_list
        )
        result = None
        if baseline in {"unknown", "discordant", "mixed"}:
            result = assess_group(dataset, records, archive, pcm)
        if result is None and baseline == "unknown" and len(role_list) == 1:
            record, role, _, _ = role_list[0]
            result = negligible_recorded_lf(record, role, pcm, archive)
        if result is None and baseline == "discordant":
            reason = reason_for(dataset, records)
            declarations = "; ".join(
                f"{label} {res['wind']} ({res['reason']})" for _, _, label, res in role_list
            )
            source = "; ".join(ref_trace(r, role) for r, role, _, _ in role_list)
            result = "unknown", "cross-view", f"{declarations}. {reason.capitalize()}.", source
        if result is None and baseline == "mixed" and len(role_list) > 1:
            unknown = any(res["wind"] == "unknown" for _, _, _, res in role_list)
            if unknown:
                reason = reason_for(dataset, records)
                declarations = "; ".join(
                    f"{label} {res['wind']} ({res['reason']})" for _, _, label, res in role_list
                )
                source = "; ".join(ref_trace(r, role) for r, role, _, _ in role_list)
                result = "unknown", "cross-view", f"{declarations}. {reason.capitalize()}.", source
        if (
            args.remaining_results
            and dataset not in {"AIRA-UAS-frames", "SDU-DroneBatArray-frames"}
            and ((result[0] if result else baseline) == "unknown")
        ):
            reviewed = remaining.pop((dataset, key), None)
            if reviewed is None:
                raise ValueError(f"Unscanned original group {dataset}/{key}")
            scan_state = {"no_audible_buffeting": "low_residual_lf"}.get(
                reviewed["state"], reviewed["state"]
            )
            tally["recorded_band_scan"][scan_state] += 1
            channel_seconds += sum(m.get("channel_seconds", 0) for m in reviewed["measures"])
            result = low_residual_recorded_band(reviewed) or result
        if result:
            value, basis, evidence, source = result
            rows.append(
                dict(
                    dataset=dataset,
                    key=key,
                    field="wind",
                    previous=baseline,
                    value=value,
                    basis=basis,
                    evidence=evidence,
                    source=source,
                )
            )
            tally["basis"][f"{basis}: {value}"] += 1
        else:
            value = baseline
        tally["final"][value] += 1
        if baseline in {"unknown", "discordant"}:
            tally["target_transition"][f"{baseline} -> {value}"] += 1
        if value == "unknown":
            tally["unknown_reason"][reason_for(dataset, records)] += 1
    if remaining:
        raise ValueError(f"Unexpected whole-group scan result {next(iter(remaining))}")
    overlay = EVIDENCE / "wind.json"
    overlay.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    result = overlay.parent.parent / "survey-wind-audit.json"
    result.write_text(
        json.dumps(
            {
                "annotation_release": RELEASE,
                "n_original_groups": len(groups),
                "scope": "858 original unknowns, 381 recorder disagreements, plus inherited spatial/temporal mixed aggregation corrections",
                "n_pcm_review_recorders": len(pcm),
                "pcm_review_runs": runs,
                "scope_of_pcm_review": "Spectrogram and band-power inspection, not human listening. All still-unclear grouped originals received a recorded-band residual screen; a low-residual result requires all relevant PCM, but one failing frame can rule it out without resolving wind. Clips shorter than one second stay unclear.",
                "full_residual_scan_sources": [
                    p.resolve().relative_to(REPO).as_posix() for p in args.remaining_results
                ],
                "full_residual_scan_channel_seconds": round(channel_seconds, 2),
                "visually_reviewed": {
                    f"results/survey-wind/{p}": note
                    for p, note in VISUALLY_REVIEWED.items()
                    if (REPO / "results/survey-wind" / p).is_file()
                },
                "controls": control_checks(),
                "by_source": by_source,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(f"Wrote {len(rows)} grouped overlays: {dict(Counter(r['value'] for r in rows))}")


# speed-compile (was writing/slides/2026-11-28_generator-week/compile_speed_major.py)
REF = "assets/survey-evidence/speed-major-metrics.json"
ABSTENTION_ARTIFACTS = "r2://ml-data/artifacts/survey-speed-major/abstention-review"
DRESDEN_ABSTENTION = "No radial-speed bound or corroborated change in the ratio of simultaneous distinct harmonic families; same-family bends, even when repeated, do not rule out Doppler."


def distinct_chamber_spacing(period):
    if period is None:
        return False
    # Near aliases remain possible after masking the interference lines.
    return all(abs(period / (50.89 * a / b) - 1) > 0.03 for a in range(1, 7) for b in (1, 2))


def with_publisher_labels(cases, ledger):
    if ledger["sha256"] != LEDGER_SHA256 or ledger["sound_table"] != SOUND_TABLE:
        raise ValueError("unexpected Mobilithek source ledger")
    groups = ledger["phase_mics"]
    if len(groups) != 546:
        raise ValueError("publisher ledger does not cover the original chamber takes")
    for r in cases:
        if r["dataset"] != AUDROK or "/anechoic_" not in r["key"]:
            continue
        take = r["key"].split("/")[-1]
        views = groups[take]
        if set(views) != {str(i) for i in range(1, 7)}:
            raise ValueError(f"chamber take does not have six publisher rows: {take}")
        (code,) = {v["Uniformity_Rotation"] for v in views.values()}
        regime = {"C": "constant", "I": "variable", "D": "variable"}[code]
        r["publisher_rotation"] = {
            "code": code,
            "qualitative_regime": regime,
            "table": SOUND_TABLE,
            "url": ledger["source"],
            "xml_sha256": LEDGER_SHA256,
            "file_ids_mi1_to_mi6": [views[str(i)]["File-ID"] for i in range(1, 7)],
            "unique_remarks": sorted(
                {v["Remarks_Meta"] for v in views.values() if v["Remarks_Meta"]}
            ),
        }


def choose(r, manual):
    acoustic = r["estimate"]
    if r["protocol"] == "dresden" and acoustic != "variable":
        if manual:
            r["manual_spectrum_review"] = {**manual, "value": "unknown"}
        return "unknown", DRESDEN_ABSTENTION
    if r["protocol"] == "dresden" and manual:
        r["manual_spectrum_review"] = {**manual, "value": "variable"}
        return acoustic, r["reason"]
    publisher = r.get("publisher_rotation")
    if manual:
        r["manual_spectrum_review"] = manual
        if manual.get("basis") == "source":
            if not publisher or manual["value"] != publisher["qualitative_regime"]:
                raise ValueError(f"source adjudication contradicts publisher: {r['key']}")
            return manual["value"], "publisher qualitative pre-classification"
        return manual["value"], manual["evidence"]
    if publisher and acoustic not in {"mixed", "variable"}:
        if any("invalid" in note.lower() for note in publisher["unique_remarks"]):
            return (
                "unknown",
                "publisher flags the recording invalid and the independent ridge check does not resolve changes",
            )
        return publisher["qualitative_regime"], "publisher qualitative pre-classification"
    return acoustic, r["reason"]


def mast_merge(cases, alternate, recipe):
    revised = {r["key"]: r for r in alternate["cases"]}
    base = {r["key"] for r in cases if r["dataset"] == UAVIR}
    if (
        set(revised) != base
        or alternate["release"] != RELEASE
        or alternate["recipe"] != f"{recipe}+mast-band"
    ):
        raise ValueError("restricted Mavic repeat does not match exact broad-search inputs")
    # Confirm independent evidence rather than discarding a measured motion
    # because another analysis selected a better-visible steady branch.
    for j, r in enumerate(cases):
        if r["dataset"] != UAVIR:
            continue
        b = revised[r["key"]]
        if (r["version"], r["shard_sha256"], r["frame_count"]) != (
            b["version"],
            b["shard_sha256"],
            b["frame_count"],
        ):
            raise ValueError(f"restricted Mavic fit has different input: {r['key']}")
        a_value, b_value = r["estimate"], b["estimate"]
        accept = (
            (a_value == "unknown" and b_value != "unknown")
            or (a_value == "constant" and b_value in {"mixed", "variable"})
            or (a_value == "variable" and b_value == "mixed")
        )
        if accept:
            b["acoustic_broad_check"] = {
                k: r[k]
                for k in (
                    "estimate",
                    "reason",
                    "primary_relative_p90_p10",
                    "primary_median_hz",
                    "verified_events",
                )
            }
            b["spectral_recipe"] = alternate["recipe"]
            cases[j] = b
        else:
            r["acoustic_mast_band_check"] = {
                k: b[k]
                for k in (
                    "estimate",
                    "reason",
                    "primary_relative_p90_p10",
                    "primary_median_hz",
                    "verified_events",
                )
            }


def event_text(event):
    counts = Counter(
        order for orders in event["common_spatial_group_orders"].values() for order in orders
    )
    orders = ", ".join(str(order) for order, n in sorted(counts.items()) if n >= 2)
    return (
        f"{event['fractional_change']:+.1%} pooled spacing change at "
        f"{event['start_s']:.2f}–{event['end_s']:.2f} s "
        f"(orders verified separately in ≥2 spatial groups: {orders})"
    )


def overlay(r):
    decision = r["survey_regime"]
    publisher = r.get("publisher_rotation")
    sql_ref = ""
    if publisher:
        ids = publisher["file_ids_mi1_to_mi6"]
        sql_ref = (
            f"; {publisher['url']} {SOUND_TABLE}.Uniformity_Rotation={publisher['code']!r}"
            f" (File-ID {','.join(map(str, ids))}); https://doi.org/10.61782/fa.2023.0049 §2.3"
        )
    manual = r.get("manual_spectrum_review")
    if manual and r["protocol"] != "dresden":
        evidence = manual["evidence"]
    elif r["survey_reason"] == "publisher qualitative pre-classification":
        if r["estimate"] == "constant" and distinct_chamber_spacing(r["primary_median_hz"]):
            check = (
                f"With the chamber interference masked, distinct supported spacing "
                f"had p90–p10 spread {r['primary_relative_p90_p10']:.1%}."
            )
        else:
            check = "Acoustic check inconclusive after quarantining the recurring 50.89 Hz comb."
        notes = ""
        if any(
            any(word in s.lower() for word in ("instable", "plus flying", "fast | slow"))
            for s in publisher["unique_remarks"]
        ):
            notes = f" Publisher remark: {'; '.join(publisher['unique_remarks'])}."
        evidence = f"Publisher rotation code C on all six source mics (qualitative, not tachometry). {check}{notes}"
    elif decision == "constant":
        width = r["primary_relative_p90_p10"]
        span = [f"{p:.0%}" for p in r["primary_quality_fractions_for_time_thirds"]]
        evidence = (
            f"Acoustically quasi-steady dominant rotor tones: approximately "
            f"{r['primary_median_hz']:.1f} Hz spacing, p90–p10 = {width:.1%}; "
            f"three-order support across first/middle/last thirds: {' / '.join(span)}. "
            "Not individual-shaft proof."
        )
    else:
        events = r["verified_events"]
        if decision == "mixed":
            e, p = max(
                (
                    (e, p)
                    for e in events
                    for p in r["stable_segments"]
                    if e["track"] == "primary"
                    and e["end_s"] - e["start_s"] >= max(0.55, 0.10 * r["duration_s"]) - 0.002
                    and (p["end_s"] < e["start_s"] - 0.15 or p["start_s"] > e["end_s"] + 0.15)
                ),
                key=lambda pair: abs(pair[0]["fractional_change"]),
            )
            evidence = (
                f"{event_text(e)}; separate quasi-steady span "
                f"{p['start_s']:.2f}–{p['end_s']:.2f} s "
                f"(spacing p90–p10 {p['relative_p90_p10']:.1%})."
            )
        elif r["protocol"] == "dresden":
            e = max(
                (e for e in events if "doppler_independent_ratio" in e),
                key=lambda e: min(abs(w["ratio_change"]) for w in e["doppler_independent_ratio"]),
            )
            shifts = ", ".join(f"{w['ratio_change']:+.1%}" for w in e["doppler_independent_ratio"])
            evidence = (
                f"Ratio of two simultaneous non-alias harmonic spacings changed ({shifts} in independent spatial groups) "
                f"at {e['start_s']:.2f}–{e['end_s']:.2f} s. Shared radial Doppler multiplies both frequencies and does not explain this ratio shift."
            )
        else:
            e = max(events, key=lambda e: abs(e["fractional_change"]))
            evidence = f"{event_text(e)}, above the {r['change_threshold_relative']:.1%} Doppler margin used here."
    if publisher and decision != publisher["qualitative_regime"]:
        evidence += f" Conflicts with publisher's nominal {publisher['qualitative_regime']} code {publisher['code']}."
    if manual:
        sql_ref += f"; {manual['artifact']}"
    return {
        "dataset": r["dataset"],
        "key": r["key"],
        "field": "speed_regime",
        "value": decision,
        "basis": "source"
        if r["survey_reason"] == "publisher qualitative pre-classification"
        else "acoustic",
        "evidence": evidence,
        "source": f"{REF}#{r['key']}; dload:{r['dataset']}@{r['version']}; {r['source_context']}{sql_ref}",
    }


def adjudicate_abstentions(targets, spectral_path, visual_path, *, mast_final=False):
    known = {r["key"]: r for r in targets}
    metrics = json.loads(spectral_path.read_text())
    if mast_final:
        keys = {
            k
            for k, r in known.items()
            if r["dataset"] == UAVIR
            and r["survey_regime"] == "unknown"
            and "manual_spectrum_review" not in r
        }
        rows = {r["key"]: r for r in metrics}
        if set(rows) != keys or len(rows) != 32:
            raise ValueError("final mast sheets do not match the 32 newly unresolved source keys")
        controls = []
        artifact_root = "r2://ml-data/artifacts/survey-speed-major/final-mast-review"
    else:
        rows = {
            r["key"]: r
            for r in metrics
            if r["prior"] == "unknown" and r["contact_sheet"] != "controls-01.jpg"
        }
        controls = [r for r in metrics if r["key"] not in rows]
        if not set(rows) <= set(known) or len(controls) != 4:
            raise ValueError("contact sheets contain unknown source keys or invalid controls")
        artifact_root = ABSTENTION_ARTIFACTS
    exact = {key.split("/")[-1]: key for key in rows}
    if len(exact) != len(rows):
        raise ValueError("contact sheet titles are not unique")
    with visual_path.open(newline="") as f:
        evaluations = list(csv.DictReader(f, delimiter="\t"))
    if {r["take"] for r in evaluations} != set(exact) or len(evaluations) != len(exact):
        raise ValueError("each initial abstention needs exactly one visual decision")
    outcome = Counter()
    for row in evaluations:
        k = exact[row["take"]]
        r = known[k]
        f = rows[k]
        value, evidence = row["value"], row["reason"]
        if (
            f["dataset"] != r["dataset"]
            or value not in {"near_steady", "constant", "mixed", "variable", "unknown"}
            or not evidence
        ):
            raise ValueError(f"invalid visual decision: {row}")
        manual = {
            "value": value,
            "evidence": evidence,
            "artifact": f"{artifact_root}/{f['contact_sheet']}",
            "fixed_comb_candidates": f["combs"],
        }
        r["survey_regime"], r["survey_reason"] = choose(r, manual)
        outcome[f"{r['dataset']}/{r['survey_regime']}"] += 1
    return {
        "description": "Each initial abstention inspected on a full-take two-spatial-view spectrogram and comb-score image; mast fixed-comb evidence measures concurrent orders independently of which family dominates. Near-steady means sustained narrow families (modest drift allowed), not governed shafts.",
        "n_inspected": len(evaluations),
        "results_by_dataset": dict(outcome),
        "controls": controls,
    }


def speed_compile(args):
    """Write the survey speed overlay and per-take audit from the uni-cpu measurements."""
    if bool(args.abstention_metrics) != bool(args.abstention_review):
        args.error("a final abstention review needs both metrics and visual decisions")
    if bool(args.final_mast_metrics) != bool(args.final_mast_review):
        args.error("the additional mast review needs both metrics and visual decisions")
    reviews = json.loads(args.review.read_text())
    cases, versions, recipes = [], {}, set()
    for dataset in (AUDROK, UAVIR, DREGON):
        job = json.loads(
            (args.results / f"{dataset}{args.result_suffix}" / "metrics.json").read_text()
        )
        if job["release"] != RELEASE or any(r["dataset"] != dataset for r in job["cases"]):
            raise ValueError("metrics do not match the pinned dataset/annotation release")
        items = job["cases"]
        (version,) = {r["version"] for r in items}
        recipes.add(job["recipe"])
        versions[dataset] = version
        cases.extend(items)
    (recipe,) = recipes
    if args.mast_band_results:
        mast_merge(cases, json.loads(args.mast_band_results.read_text()), recipe)
    ledger = json.loads(args.publisher_ledger.read_text())
    with_publisher_labels(cases, ledger)
    targets = [r for r in cases if r["existing_speed_regime"] == "unknown"]
    controls = [r for r in cases if r["existing_speed_regime"] != "unknown"]
    if Counter(r["dataset"] for r in targets) != EXACT:
        raise ValueError("target inventory does not match the expected exact keys")
    by_key = {r["key"]: r for r in cases}
    if len(by_key) != len(cases):
        raise ValueError("duplicate recording key in evidence")
    manual = reviews.get("individual_decisions", {})
    if not set(manual) <= {r["key"] for r in targets}:
        raise ValueError("visual decision not in target inventory")
    for r in targets:
        r["survey_regime"], r["survey_reason"] = choose(r, manual.get(r["key"]))
    pass2 = (
        adjudicate_abstentions(targets, args.abstention_metrics, args.abstention_review)
        if args.abstention_metrics
        else None
    )
    mast_final = (
        adjudicate_abstentions(
            targets, args.final_mast_metrics, args.final_mast_review, mast_final=True
        )
        if args.final_mast_metrics
        else None
    )
    ordered = sorted(targets, key=lambda r: (r["dataset"], r["key"]))
    outputs = [overlay(r) for r in ordered if r["survey_regime"] != "unknown"]
    abstentions = [
        {
            "dataset": r["dataset"],
            "key": r["key"],
            "field": "speed_regime",
            "reason": r["survey_reason"],
            "source": f"{REF}#{r['key']}",
            **(
                {
                    "artifact": r["manual_spectrum_review"]["artifact"],
                    "visual_observation": r["manual_spectrum_review"]["evidence"],
                }
                if "manual_spectrum_review" in r
                else {}
            ),
        }
        for r in ordered
        if r["survey_regime"] == "unknown"
    ]
    # Keep every target, including abstentions, searchable by exact original key.
    audit = {
        "recipe": recipe,
        "annotation_release": RELEASE,
        "parent_pins": versions,
        "description": "Acoustic speed behaviour, not individual rotor RPM. Frequency evidence only, not waveform gain. No audio listening claim.",
        "coverage": "Whole take: overlapping 192-ms Hann STFT at 96-ms hop for takes <=60 s, 192-ms hop for >60 s, final window anchored at tail. Shorter takes get one shorter window. No trimming or selection by loudness.",
        "validations": {
            "label_by_acoustic_estimate": dict(
                Counter(
                    f"{r['dataset']}/{r['existing_speed_regime']}/{r['estimate']}" for r in controls
                )
            ),
            "visual_reviews": reviews,
            "publisher_chamber_check": {
                "table": SOUND_TABLE,
                "url": ledger["source"],
                "code_counts_across_all_chamber_takes": dict(
                    Counter(v["1"]["Uniformity_Rotation"] for v in ledger["phase_mics"].values())
                ),
                "meaning": "Author qualitative file pre-classifications (FA paper §2.3); C constant, I increasing/takeoff, D decreasing/landing. No numerical RPM or constant-throttle command; no Dresden keys in this table.",
            },
        },
        "counts_by_dataset_and_protocol": dict(
            Counter(f"{r['dataset']}/{r['protocol']}/{r['survey_regime']}" for r in targets)
        ),
        "unresolved_by_dataset_and_reason": dict(
            Counter(
                f"{r['dataset']}: {r['survey_reason']}"
                for r in targets
                if r["survey_regime"] == "unknown"
            )
        ),
    }
    audit["validations"]["control_routing"] = (
        "The same acoustic gate applies to native acquisition setups selected by dataset/key. Ground-truth labels are read for reporting only; off controls score a false positive if any positive regime is returned, not if the gate abstains."
    )
    audit["validations"]["observed_controls"] = {
        regime: {
            "cases": len(rows),
            "positive": sum(r["estimate"] != "unknown" for r in rows),
            "matching": sum(r["estimate"] == regime for r in rows),
        }
        for regime in ("constant", "variable", "off")
        if (rows := [r for r in controls if r["existing_speed_regime"] == regime])
    }
    audit["validations"]["chamber_interference"] = (
        "Recurring ~50.89 Hz family also seen in invalid and I/D controls; excluded from spectral evidence by masking ±5.5 Hz at every order before scoring. Publisher classifications remain independent of this mask."
    )
    if pass2 is not None:
        audit["validations"]["full_abstention_review"] = pass2
    if mast_final is not None:
        audit["validations"]["final_mast_review"] = mast_final
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "speed-major.json").write_text(
        json.dumps(outputs, ensure_ascii=False, indent=2) + "\n"
    )
    (args.output / "speed-major-abstentions.json").write_text(
        json.dumps(abstentions, ensure_ascii=False, indent=2) + "\n"
    )
    header = json.dumps(audit, ensure_ascii=False, indent=2)
    data = ",\n".join(
        f"    {json.dumps(key)}: {json.dumps(r, ensure_ascii=False, separators=(',', ':'))}"
        for key, r in sorted(by_key.items())
    )
    (args.output / "speed-major-metrics.json").write_text(
        header[:-2] + ',\n  "cases": {\n' + data + "\n  }\n}\n"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def command(name, func):
        doc = func.__doc__
        cmd = sub.add_parser(
            name,
            help=doc.splitlines()[0],
            description=doc,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        cmd.set_defaults(func=func, error=cmd.error)
        return cmd

    p = command("census", census)
    p.add_argument("--groups", type=Path, required=True)
    p.add_argument("--pins", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = command("figures", figures)
    p.add_argument("out", type=Path)
    p.add_argument("--opening-only", action="store_true")
    p = command("build", build)
    p.add_argument(
        "--base-only",
        action="store_true",
        help="Show the pinned labels before the recording review",
    )
    p = command("hardware", hardware)
    p.add_argument(
        "audrok_xml",
        type=Path,
        help="original Mobilithek SQL-table XML from offer 607921792037576704",
    )
    p.add_argument(
        "anu_spectral_summary",
        type=Path,
        help="stcmp_survey_pcm.py anu-probe summary.json from uni-cpu",
    )
    p = command("audrok-ledger", audrok_ledger)
    p.add_argument("xml", type=Path)
    p = command("wind-evidence", wind_evidence)
    p.add_argument("--pcm-plan", type=Path)
    p.add_argument(
        "--null-cohort",
        action="store_true",
        help="Use whole short recordings for LF audibility assessment",
    )
    p.add_argument("--pcm-review", type=Path, nargs="*", default=[])
    p.add_argument("--remaining-results", type=Path, nargs="*", default=[])
    p = command("speed-compile", speed_compile)
    p.add_argument("results", type=Path)
    p.add_argument("--result-suffix", default="")
    p.add_argument(
        "review", type=Path, help="Representative image inspection notes, keyed by PNG basename"
    )
    p.add_argument("--publisher-ledger", type=Path, required=True)
    p.add_argument("--mast-band-results", type=Path)
    p.add_argument("--abstention-metrics", type=Path)
    p.add_argument("--abstention-review", type=Path)
    p.add_argument("--final-mast-metrics", type=Path)
    p.add_argument("--final-mast-review", type=Path)
    p.add_argument("--output", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
