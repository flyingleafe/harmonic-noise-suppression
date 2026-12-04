#!/usr/bin/env python
"""Status table of the generator idea-tree explainer.

    # refresh the versioned snapshot from a frozen copy of the R2 ledger + fit summary
    python prepare.py --frozen /path/to/frozen-ledger
    # (re)build assets/status.md from snapshot.json only
    python prepare.py

The frozen directory holds ``progress.json`` (ledger count, per-support width caps
and floor movement of the pinned O0p L-BFGS starts) and ``summary.json`` (the
``scripts/lr_fit.py summarize`` readouts at the same time). Only the handful of
numbers the page shows are copied into ``snapshot.json``; nothing is recomputed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "snapshot.json"
ASSETS = HERE / "assets"

# Support order and display names. d3set (agile, commanded labels) is the negative
# control and has no pinned O0p fits; it is described in the text, not the table.
SUPPORTS = {
    "d3hover": "D3SET hover (steady flight, audio-referenced speeds)",
    "md2": "MD2 · FLY125 cruise",
    "nov18": "November M100 · FLY018 cruise",
    "nov22": "November M100 · FLY022 cruise",
}
PINNED = ("O0p", "lbfgs")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(frozen: Path) -> dict:
    progress = json.loads((frozen / "progress.json").read_text())
    summary = json.loads((frozen / "summary.json").read_text())
    rows = {}
    for case in SUPPORTS:
        grp = summary["cases"][case]["arms"][PINNED[0]][PINNED[1]]
        prog = progress["cases"][case]
        rows[case] = {
            "starts": grp["n_fits"],
            "converged": grp["n_converged"],
            "terminations": grp["terminations"],
            "max_d_fn_db": grp["compact"]["max_d_fn_db"],
            "a1c": grp["a1c_restarts"],
            "a1c_fails": grp["a1c_fail_counts"],
            "width_caps_range": prog["caps"],
            "floor_move_r0_db": prog["floor_r0"],
        }
    # every (case, arm, optimiser) with at least one corrected-A1c restart
    a1c_any = []
    for case, cv in summary["cases"].items():
        for arm, av in cv["arms"].items():
            for opt, ov in av.items():
                if isinstance(ov, dict) and ov.get("a1c_restarts", 0) > 0:
                    a1c_any.append([case, arm, opt, ov["a1c_restarts"], ov["n_fits"]])
    return {
        "utc": progress["utc"],
        "completed_units": progress["n"],
        "converged_units": progress["converged"],
        "units_sha256": progress["units_sha256"],
        "pinned_arm": "/".join(PINNED),
        "supports": rows,
        "a1c_restart_passes": a1c_any,
        "source": {
            "progress.json": _sha256(frozen / "progress.json"),
            "summary.json": _sha256(frozen / "summary.json"),
        },
    }


def status_md(snap: dict) -> str:
    lines = [
        "| Support | Starts converged | Held-out spectrum spread across starts | Phase widths at the 24 Hz cap, per start | Floor still moving (start 0, last 200 iterations) | Corrected A1c |",
        "|---|:-:|--:|--:|--:|:-:|",
    ]
    for case, name in SUPPORTS.items():
        r = snap["supports"][case]
        lo, hi = r["width_caps_range"]
        lines.append(
            f"| {name} | {r['converged']}/{r['starts']} | {r['max_d_fn_db']:.2f} dB "
            f"| {lo}–{hi} | {r['floor_move_r0_db']:.2f} dB | {r['a1c']}/{r['starts']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frozen", type=Path, help="directory with progress.json and summary.json")
    args = ap.parse_args()
    if args.frozen is not None:
        SNAPSHOT.write_text(json.dumps(extract(args.frozen), indent=1) + "\n")
    snap = json.loads(SNAPSHOT.read_text())
    ASSETS.mkdir(exist_ok=True)
    (ASSETS / "status.md").write_text(status_md(snap))
    print(f"wrote {ASSETS / 'status.md'} from {SNAPSHOT.name} ({snap['utc']})")


if __name__ == "__main__":
    main()
