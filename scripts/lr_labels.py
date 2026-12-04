#!/usr/bin/env python
"""Likelihood revision — label validity (``experiments.likelihood_revision.labels``)::

    python scripts/lr_labels.py gate --case nov18      # nov18 | nov22 | d3set
    python scripts/lr_labels.py refine                 # the D3SET hover labels

``gate`` runs the harmonic-comb gate on the case's fit and held-out windows
(:func:`experiments.likelihood_revision.data.load_windows`; 2 blades, band
3600 Hz for d3set and 7200 Hz otherwise) and writes
``results/likelihood_revision/labels/gate_<case>.{json,md}``. Rotors whose
window-mean labels lie within 1 % of each other cannot be told apart by a comb
and are read as one pooled scan. MD2 is not offered: its audio streams from
dload and is not cached locally.

``refine`` builds the steady D3SET support ``d3hover`` (``Flights/Distance test
flights/24 avril vol 2``: fit 8 x 4 s, held-out 2 x 8 s), refines every
window's four tracks (:func:`experiments.likelihood_revision.labels.refine_window`),
gates the commands (before) and the refined tracks (after), and writes the
committed asset ``assets/d3hover_labels.npz`` + ``d3hover_labels.report.json``
and ``results/likelihood_revision/labels/d3hover.{json,md}``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiments.likelihood_revision import labels as L  # noqa: E402
from experiments.likelihood_revision.data import load_windows  # noqa: E402

OUT = Path("results/likelihood_revision/labels")
GATE_CASES = ("nov18", "nov22", "d3set")
BAND_HZ = {"d3set": 3600.0, "nov18": 7200.0, "nov22": 7200.0}
#: Rotors within this relative distance of each other are pooled in the gate table.
POOL_TOL = 0.01
#: Acceptance of the refined labels (on visible rotors).
TARGET_DS = 0.001
TARGET_DC = 0.1


def _git() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _fmt(v: float | None, nd: int) -> str:
    return "–" if v is None else f"{v:.{nd}f}"


def _group_rows(g: L.GateResult) -> list[dict[str, Any]]:
    """One reading per close group: the rotor's own scan, or the pooled scan.
    ``neighbour`` flags a group with another rotor's label inside the scan
    range (``|f'/f - 1| <= max_dev``): its ``s_hat`` may sit on that comb."""
    dev = float(np.max(np.abs(g.scales - 1.0)))
    rows = []
    for grp in L.close_groups(g.f_mean, POOL_TOL):
        if len(grp) == 1:
            r = grp[0]
            c1, sh, ch = float(g.c_one()[r]), float(g.s_hat()[r]), float(g.c_hat()[r])
        else:
            p = g.pooled(grp)
            c1, sh, ch = p["c1"], p["s_hat"], p["c_hat"]
        f = float(np.mean(g.f_mean[grp]))
        others = [i for i in range(len(g.f_mean)) if i not in grp]
        rows.append(
            {
                "rotors": grp,
                "f_mean": round(f, 3),
                "c1": None if not np.isfinite(c1) else round(c1, 4),
                "s_hat": None if not np.isfinite(sh) else round(sh, 5),
                "c_hat": None if not np.isfinite(ch) else round(ch, 4),
                "neighbour": bool(any(abs(g.f_mean[i] / f - 1.0) <= dev for i in others)),
            }
        )
    return rows


def cmd_gate(args: argparse.Namespace) -> int:
    case = args.case
    band = BAND_HZ[case]
    out: dict[str, Any] = {
        "case": case,
        "git": _git(),
        "blades": L.BLADES,
        "band_hz": band,
        "pool_tol": POOL_TOL,
        "gate": {"frame_s": 1.0, "hop_s": 0.5, "df_max_hz": 0.1, "max_dev": 0.02, "step": 0.0002},
        "windows": [],
    }
    md = [
        f"# Comb gate — {case} (blades {L.BLADES}, band {band:g} Hz)",
        "",
        "Rotors within 1 % of each other are one pooled scan (`a+b`); `nb` = another",
        "rotor's label lies inside the ±2 % scan, so ŝ may sit on that rotor's comb.",
        "",
        "| window | rotors | f̄ rev/s | C(1) | ŝ | C(ŝ) | nb |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for split in ("fit", "heldout"):
        for w in load_windows(case, split):
            g = L.comb_gate(w.audio, w.sr, w.rps, blades=L.BLADES, band_hz=band)
            groups = L.close_groups(g.f_mean, POOL_TOL)
            rows = _group_rows(g)
            out["windows"].append(
                {
                    "name": w.name,
                    "split": split,
                    "t0": w.t0,
                    "dur": w.dur,
                    "gate": g.summary(groups),
                    "table": rows,
                }
            )
            for row in rows:
                md.append(
                    f"| {w.name} | {'+'.join(str(r) for r in row['rotors'])} | {row['f_mean']:.1f} "
                    f"| {_fmt(row['c1'], 2)} | {_fmt(row['s_hat'], 4)} | {_fmt(row['c_hat'], 2)} "
                    f"| {'nb' if row['neighbour'] else ''} |"
                )
    vis = [
        row
        for w in out["windows"]
        for row in w["table"]
        if row["c_hat"] is not None and row["c_hat"] >= L.VISIBLE_C
    ]
    if vis:
        ds = np.array([abs(row["s_hat"] - 1.0) for row in vis])
        dc = np.array([row["c_hat"] - row["c1"] for row in vis])
        out["visible_summary"] = {
            "n_visible": len(vis),
            "n_rows": sum(len(w["table"]) for w in out["windows"]),
            "median_abs_ds": round(float(np.median(ds)), 5),
            "frac_abs_ds_le_0.1pct": round(float(np.mean(ds <= TARGET_DS)), 3),
            "median_c_gain": round(float(np.median(dc)), 4),
        }
        md += [
            "",
            f"Visible rows (C(ŝ) ≥ {L.VISIBLE_C}): {len(vis)} of {out['visible_summary']['n_rows']}; "
            f"median |ŝ−1| {100 * np.median(ds):.2f} %, |ŝ−1| ≤ 0.1 % in "
            f"{100 * np.mean(ds <= TARGET_DS):.0f} %, median C(ŝ)−C(1) {np.median(dc):.2f}.",
        ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"gate_{case}.json").write_text(json.dumps(out, indent=1) + "\n")
    (OUT / f"gate_{case}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def _target(before: dict[str, Any], after: dict[str, Any], r: int) -> dict[str, Any]:
    visible = before["c_hat"][r] is not None and before["c_hat"][r] >= L.VISIBLE_C
    if not visible:
        return {"visible": False, "pass": None}
    ok_s = after["s_hat"][r] is not None and abs(after["s_hat"][r] - 1.0) <= TARGET_DS
    ok_c = after["c1"][r] is not None and after["c1"][r] >= before["c_hat"][r] - TARGET_DC
    return {"visible": True, "pass": bool(ok_s and ok_c), "s_ok": bool(ok_s), "c_ok": bool(ok_c)}


def cmd_refine(args: argparse.Namespace) -> int:
    from tracking.decompose import frame_grid
    from tracking.fitness_vk import to_audio_grid
    from tracking.telemetry_refit import presmooth

    band = L.D3HOVER_BAND_HZ
    wins = L.d3hover_windows("fit") + L.d3hover_windows("heldout")
    grids = [frame_grid(w.audio.shape[1], w.sr, L.HOP_S) for w in wins]
    cmds = [w.rps[:, np.rint(ft * w.sr).astype(int)] for w, ft in zip(wins, grids)]
    seeds = [
        L.seed_gate(w.audio, w.sr, c, ft, band_hz=band)[1] for w, c, ft in zip(wins, cmds, grids)
    ]
    flight, flight_c = L.flight_scales(seeds)
    report: dict[str, Any] = {
        "recording": L.D3HOVER_RECORDING,
        "git": _git(),
        "blades": L.BLADES,
        "band_hz": band,
        "rate_hz": 1.0 / L.HOP_S,
        "target": {"visible_c": L.VISIBLE_C, "max_abs_ds": TARGET_DS, "max_dc_drop": TARGET_DC},
        "method": {
            "presmooth_hz": L.PRESMOOTH_HZ,
            "flight_max_dev": L.FLIGHT_MAX_DEV,
            "flight_visible_c": L.FLIGHT_VISIBLE_C,
            "seed_half": L.SEED_HALF,
            "close_rev_s": L.CLOSE_REV_S,
            "min_seed_sep_rev_s": L.MIN_SEED_SEP_REV_S,
            "k_ladder": list(L.K_LADDER),
            "knot_s": L.KNOT_S,
            "smooth_lambda": "auto",
            "max_move_rev_s": L.MAX_MOVE_REV_S,
            "polish_max_dev": L.POLISH_MAX_DEV,
            "cross_cmd_rev_s": L.CROSS_CMD_REV_S,
            "merge_rev_s": L.MERGE_REV_S,
        },
        "flight_scale": [None if not np.isfinite(s) else round(float(s), 5) for s in flight],
        "flight_pooled_c": [None if not np.isfinite(c) else round(float(c), 4) for c in flight_c],
        "windows": [],
    }
    rows = []
    fs = ", ".join(
        f"r{r} {'none' if not np.isfinite(s) else f'{s:.4f}'} (C {c:.2f})"
        for r, (s, c) in enumerate(zip(flight, flight_c))
    )
    md = [
        f"# D3SET hover labels — {L.D3HOVER_RECORDING} (blades {L.BLADES}, band {band:g} Hz)",
        "",
        f"Flight scales (gate pooled over the 10 windows, ±5 %): {fs}.",
        "",
        "Gate before = commands, F_VK = the refiner's raw tracks, after = the stored labels.",
        "Target (visible rotors, C(ŝ) ≥ 0.5 before): |ŝ−1| ≤ 0.1 % and C(1) after ≥ C(ŝ) before − 0.1.",
        "† the before maximum lies outside the rotor's flight range (flight scale ±1.5 %): another rotor's comb.",
        "`beyond ±2 %`: the rotor's comb lies outside the ±2 % gate, so the target does not apply.",
        "",
        "| window | r | f̄ cmd | before C(1) | ŝ | C(ŝ) | F_VK C(1) | ŝ | after C(1) | ŝ | C(ŝ) | method | target |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for w, ft, cmd in zip(wins, grids, cmds):
        n_t = w.audio.shape[1]
        tic = time.perf_counter()
        ref = L.refine_window(w.audio, w.sr, cmd, ft, flight, band_hz=band)
        wall = time.perf_counter() - tic
        g0 = L.comb_gate(w.audio, w.sr, w.rps, blades=L.BLADES, band_hz=band)
        g_trk = L.comb_gate(w.audio, w.sr, to_audio_grid(ref.tracker, ft, n_t, w.sr), band_hz=band)
        g1 = L.comb_gate(w.audio, w.sr, to_audio_grid(ref.rps, ft, n_t, w.sr), band_hz=band)
        before, trk, after = g0.summary(), g_trk.summary(), g1.summary()
        targets = [_target(before, after, r) for r in range(4)]
        # ordering against the expected tracks: the smoothed commands (the raw ones
        # jitter by +-2 rev/s) at the rotors' flight scales
        expected = presmooth(cmd, ft, L.PRESMOOTH_HZ) * np.nan_to_num(flight, nan=1.0)[:, None]
        pairs = L.pair_report(ref.rps, expected)
        report["windows"].append(
            {
                "name": w.name,
                "split": w.split,
                "t0": w.t0,
                "dur": w.dur,
                "wall_s": round(wall, 1),
                "method": list(ref.method),
                "seed_scale": [round(float(s), 5) for s in ref.seed_scale],
                "polish_scale": [round(float(s), 5) for s in ref.polish_scale],
                "gate_before": before,
                "gate_fvk": trk,
                "gate_after": after,
                "target": targets,
                "pairs": pairs,
                "refiner": ref.diag,
            }
        )
        rows.append(
            {
                "name": w.name,
                "split": w.split,
                "t0": w.t0,
                "dur": w.dur,
                "rate_hz": 1.0 / L.HOP_S,
                "rps": ref.rps,
                "command": cmd,
                "method": ref.method,
            }
        )
        for r in range(4):
            tg = targets[r]
            if tg["visible"]:
                # a before-maximum outside the rotor's seed range sits on another comb
                off = np.isnan(flight[r]) or abs(before["s_hat"][r] - flight[r]) > L.SEED_HALF
                tg["before_s_off_flight_range"] = bool(off)
                verdict = "pass" if tg["pass"] else ("MISS†" if off else "MISS")
            else:
                refined = ref.method[r] != "median-scale"
                verdict = "beyond ±2 %" if refined else "invisible"
            md.append(
                f"| {w.name.split('_')[-1]} | {r} | {before['f_mean'][r]:.1f} "
                f"| {_fmt(before['c1'][r], 2)} | {_fmt(before['s_hat'][r], 4)} | {_fmt(before['c_hat'][r], 2)} "
                f"| {_fmt(trk['c1'][r], 2)} | {_fmt(trk['s_hat'][r], 4)} "
                f"| {_fmt(after['c1'][r], 2)} | {_fmt(after['s_hat'][r], 4)} | {_fmt(after['c_hat'][r], 2)} "
                f"| {ref.method[r]} | {verdict} |"
            )
        print(
            f"{w.name}: {wall:.0f} s, methods {ref.method}, seed {np.round(ref.seed_scale, 4)}, "
            f"pairs min sep {pairs['min_sep']} order kept {pairs['order_kept']}",
            flush=True,
        )
    md += [
        "",
        "| window | wall s | pair 0/1 min sep (expected) | order kept | flag | pair 2/3 min sep (expected) | order kept | flag |",
        "|---|---:|---:|---|---|---:|---|---|",
    ]
    for e in report["windows"]:
        p = e["pairs"]
        fl = [f["flag"] for f in e["refiner"]["pair_flags"]]
        md.append(
            f"| {e['name'].split('_')[-1]} | {e['wall_s']:.0f} | {p['min_sep'][0]:.2f} ({p['command_min_sep'][0]:.2f}) "
            f"| {p['order_kept'][0]} | {fl[0]} | {p['min_sep'][1]:.2f} ({p['command_min_sep'][1]:.2f}) "
            f"| {p['order_kept'][1]} | {fl[1]} |"
        )
    L.save_hover_labels(rows)
    text = json.dumps(report, indent=1) + "\n"
    L.LABELS_ASSET.with_suffix(".report.json").write_text(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "d3hover.json").write_text(text)
    (OUT / "d3hover.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    gate = sub.add_parser("gate")
    gate.add_argument("--case", required=True, choices=GATE_CASES)
    sub.add_parser("refine")
    args = ap.parse_args(argv)
    return cmd_gate(args) if args.cmd == "gate" else cmd_refine(args)


if __name__ == "__main__":
    raise SystemExit(main())
