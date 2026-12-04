"""Likelihood revision — coverage gate of a twin P stage directory before
``lr_twin.py summarize``::

    python scripts/lr_twinp_coverage.py --out results/likelihood_revision/twinsP \\
        --truth nov18__SL2p__lbfgs__r0=<sha256> ... --arms O0p SL2p QSLp

Checks, per expected truth (``<unit>=<payload sha256>``, its case the unit's
first field): ``manifest/<case>.json`` names that unit and hash, and no other
manifest exists; per case x arm the ``fit`` units (seeds ``--seeds`` from the
truth, restarts ``--restarts`` on seed 0), the ``hess`` records and arrays of
``--hess-seeds`` and one ``polish`` unit per fit unit exist, with no other P
unit and no ``.err``, every unit naming its case's truth (unit and hash).
Polish units with ``ok`` false (no polish step; summarize keeps the lbfgs
endpoint) are listed, not counted as gaps. Writes ``<out>/coverage.json``;
exit 1 on any gap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lr_twin import _uid  # noqa: E402


def _twin_ok(rec: dict[str, Any], unit: str, sha: str) -> bool:
    tw = rec.get("twin") or {}
    return (
        tw.get("variant") == "P" and tw.get("truth_unit") == unit and tw.get("truth_sha256") == sha
    )


def coverage(out: Path, truths: dict[str, tuple[str, str]], arms: list[str], seeds: int,
             restarts: list[int], hess_seeds: list[int]) -> dict[str, Any]:  # fmt: skip
    """``truths``: ``{case: (unit, sha256)}``. The gaps and the unpolished units."""
    gaps: list[str] = []
    unpolished: list[str] = []
    counts = dict(manifests=0, fit=0, hess_json=0, hess_npz=0, polish=0)
    found = {p.stem for p in (out / "manifest").glob("*.json")}
    gaps += [f"unexpected manifest {c}" for c in sorted(found - set(truths))]
    for stage in ("fit", "hess", "polish"):
        gaps += [f"{stage}: {p.name}" for p in sorted((out / stage / "raw").glob("*.err"))]
    expected_fit: set[str] = set()
    expected_hess: set[str] = set()
    for case, (unit, sha) in truths.items():
        mp = out / "manifest" / f"{case}.json"
        if not mp.exists():
            gaps.append(f"{case}: no manifest")
        else:
            m = json.loads(mp.read_text())
            if (m.get("unit"), m.get("sha256")) != (unit, sha):
                gaps.append(f"{case}: manifest names {m.get('unit')} {str(m.get('sha256'))[:12]}")
            else:
                counts["manifests"] += 1
        for arm in arms:
            starts = [(s, 0) for s in range(seeds)] + [(0, r) for r in restarts]
            for s, r in starts:
                uid = _uid(case, arm, s, r, "P")
                expected_fit.add(uid)
                for stage in ("fit", "polish"):
                    p = out / stage / "raw" / f"{uid}.json"
                    if not p.exists():
                        gaps.append(f"{stage}: missing {uid}")
                        continue
                    rec = json.loads(p.read_text())
                    if not _twin_ok(rec, unit, sha):
                        gaps.append(f"{stage}: {uid} names another truth")
                        continue
                    counts[stage] += 1
                    if stage == "polish" and not rec.get("ok"):
                        unpolished.append(uid)
            for s in hess_seeds:
                uid = _uid(case, arm, s, 0, "P")
                expected_hess.add(uid)
                p = out / "hess" / "raw" / f"{uid}.json"
                if not p.exists():
                    gaps.append(f"hess: missing {uid}")
                elif not _twin_ok(json.loads(p.read_text()), unit, sha):
                    gaps.append(f"hess: {uid} names another truth")
                else:
                    counts["hess_json"] += 1
                if (out / "hess" / "arrays" / f"{uid}.npz").exists():
                    counts["hess_npz"] += 1
                else:
                    gaps.append(f"hess: missing arrays {uid}.npz")
    for stage, want in (("fit", expected_fit), ("polish", expected_fit), ("hess", expected_hess)):
        extra = {p.stem for p in (out / stage / "raw").glob("*__vP.json")} - want
        gaps += [f"{stage}: unexpected {u}" for u in sorted(extra)]
    return dict(complete=not gaps, counts=counts, gaps=gaps, unpolished=sorted(unpolished),
                expected=dict(manifests=len(truths), fit=len(expected_fit),
                              hess=len(expected_hess), polish=len(expected_fit)))  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--truth", nargs="+", required=True, metavar="UNIT=SHA256")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--restarts", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--hess-seeds", nargs="+", type=int, default=[0, 1])
    a = ap.parse_args()
    truths = {}
    for t in a.truth:
        unit, _, sha = t.partition("=")
        truths[unit.split("__", 1)[0]] = (unit, sha)
    res = coverage(a.out, truths, a.arms, a.seeds, a.restarts, a.hess_seeds)
    (a.out / "coverage.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "gaps"}, indent=1))
    for g in res["gaps"]:
        print(f"!! {g}")
    print(
        "coverage COMPLETE" if res["complete"] else f"coverage INCOMPLETE: {len(res['gaps'])} gaps"
    )
    return 0 if res["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
