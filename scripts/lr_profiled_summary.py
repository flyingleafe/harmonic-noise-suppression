#!/usr/bin/env python
"""Likelihood revision -- reduce the bounded-solver (L-BFGS-B, ``lr_profiled.py``)
units of ``QSLpw`` against the campaign's original fits. Reads only; writes its
own ``summary.json`` / ``summary.md``.

    python scripts/lr_profiled_summary.py \\
        --bounded results/likelihood_revision/profiled \\
        --fits results/likelihood_revision/fits \\
        --out results/likelihood_revision/profiled-verdict

Per case with bounded units (and every expected case/start, reported missing
when absent; nothing passes on absent data):

* the reference: the lowest-objective original ``O0`` unit over its optimisers;
  V4 on its held-out visible orders (>= 3 dB over the floor), as ``lr_fit``;
* the fixed QSL pilot ``<case>__O0p__lbfgs__r0``: the recorded
  ``qsl.pilot_payload_sha256`` against the pilot unit's actual payload sha256
  (exact pilot identity). Per start, kept apart from it: the QSL class list and
  ``phi`` shape, and the maximal relative ``phi`` difference against the matched
  original ``QSLpw`` unit (bitwise identical, or close but not bitwise within
  :data:`PHI_CLOSE_RTOL` with the number reported -- float64 on another
  accelerator is not assumed bitwise equal -- or differs), and the start
  objective's relative difference to the original unit's. Each bounded unit's
  own target is its recorded ``payload.qsl.phi``: its convergence refers to that;
* per bounded start (unchanged unit records): termination, the strict-window
  objective change and movement test, the natural and scaled projected and the
  raw gradient norms, ``D_fn`` to the group's best, the original (S1-S5) and
  amended (A1c, amendment 8) physical flags, V3/V4; cost kept apart: pilot fit
  evaluations, metric evaluations, fit evaluations;
* per group (one bounded metric): objective spread, maximal ``D_fn``, A1/A1c
  counts over the bounded starts present (not the pre-registered 4-start,
  two-optimiser A1, nor A3), the lowest-objective endpoint's V3/V4 against the
  reference and its held-out ``D_fn`` to it;
* with both November cases: the original A4 visible mean profile
  (``lr_fit._a4_profile``) at the named bounded endpoints; the A4 law gate is
  missing (no time-block sandwich at these endpoints).

Stationarity is read only from the units' own convergence records; nothing here
re-evaluates the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lr_fit as LF  # noqa: E402

ROOT = LF.ROOT
ARM = "QSLpw"
PILOT = "{case}__O0p__lbfgs__r0"
ORIGINAL_UNIT = "{case}__QSLpw__lbfgs__r{restart}"
#: Largest relative ``phi`` difference labelled "close" (reported, never "identical").
PHI_CLOSE_RTOL = 1e-6
EXPECT_CASES = ("md2", "nov18", "d3hover")
EXPECT_RESTARTS = (0, 1)


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _rows(raw: Path, pattern: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(raw.glob(pattern))]


def _spectra(root: Path, uids: list[str]) -> dict[str, dict[str, Any]]:
    import numpy as np

    out = {}
    for uid in uids:
        p = root / "spectra" / f"{uid}.npz"
        if p.is_file():
            with np.load(p) as z:
                out[uid] = {
                    k: np.asarray(z[f"{k}_db"], dtype=np.float64)
                    for k in ("heldout", "fit")
                    if f"{k}_db" in z.files
                }
    return out


def _phi_check(b: dict[str, Any], orig: dict[str, Any] | None) -> dict[str, Any]:
    """The bounded start's QSL dispersion (its own target) against the matched
    original unit's: same pilot sha (exact pilot identity) and phi closeness apart."""
    import numpy as np

    start_rel = (b.get("start") or {}).get("original_unit_start_rel_diff")
    if orig is None:
        return dict(check="missing (no matched original QSLpw unit)", start_rel_diff=start_rel)
    qb, qo = b["payload"].get("qsl") or {}, orig["payload"].get("qsl") or {}
    if not qb or not qo:
        return dict(check="missing (no qsl block)", original=orig["uid"], start_rel_diff=start_rel)
    same_pilot = qb.get("pilot_payload_sha256") == qo.get("pilot_payload_sha256")
    pb, po = np.asarray(qb["phi"], dtype=np.float64), np.asarray(qo["phi"], dtype=np.float64)
    same_classes = list(qb["classes"]) == list(qo["classes"])
    if not same_classes or pb.shape != po.shape:
        return dict(check="differs (class list or shape)", original=orig["uid"], same_pilot_sha=same_pilot,
                    same_classes=same_classes, shapes=[list(pb.shape), list(po.shape)],
                    start_rel_diff=start_rel)  # fmt: skip
    rel = float(np.max(np.abs(pb - po) / np.maximum(np.abs(po), np.finfo(float).tiny)))
    phi = (
        "phi bitwise identical"
        if rel == 0.0
        else f"phi close, not bitwise (max rel {rel:.3g})"
        if rel <= PHI_CLOSE_RTOL
        else f"phi differs (max rel {rel:.3g})"
    )
    pilot = "same pilot sha" if same_pilot else "other pilot sha"
    start = "" if start_rel is None else f"; start J rel {start_rel:.3g}"
    return dict(check=f"{pilot}; {phi}{start}", original=orig["uid"], max_rel=rel,
                same_classes=True, shape=list(pb.shape), same_pilot_sha=same_pilot,
                start_rel_diff=start_rel, target="this unit's own payload.qsl.phi")  # fmt: skip


def _pilot(case: str, fits: list[dict[str, Any]], bounded: list[dict[str, Any]]) -> dict[str, Any]:
    from experiments.likelihood_revision.twin import payload_sha256

    uid = PILOT.format(case=case)
    pilot = next((r for r in fits if r["uid"] == uid), None)
    shas = [(r["payload"].get("qsl") or {}).get("pilot_payload_sha256") for r in bounded]
    recorded = sorted({str(s) for s in shas if s is not None})
    if pilot is None:
        return dict(uid=uid, check="missing (no pilot unit)", recorded_sha256=recorded)
    actual = payload_sha256(pilot["payload"])
    return dict(
        uid=uid,
        actual_sha256=actual,
        recorded_sha256=recorded,
        check="match" if recorded == [actual] else "mismatch",
        evaluations=pilot.get("evaluations"),
        iterations=pilot.get("iterations"),
        final_objective=pilot["final_objective"],
    )


def _case(
    case: str, bounded_dir: Path, fits_dir: Path, restarts: tuple[int, ...]
) -> dict[str, Any]:
    bounded = _rows(bounded_dir / "raw", f"{case}__{ARM}__lbfgsb*__r*.json")
    fits = _rows(fits_dir / "raw", f"{case}__*.json")
    res: dict[str, Any] = dict(case=case, n_bounded=len(bounded))
    o0 = [r for r in fits if r["arm"] == "O0"]
    if not bounded or not o0:
        why = [
            w
            for w, miss in (("no bounded unit", not bounded), ("no original O0 unit", not o0))
            if miss
        ]
        res.update(status="missing (" + ", ".join(why) + ")",
                   missing_starts=[f"r{k}" for k in restarts])  # fmt: skip
        return res
    ref = min(o0, key=lambda r: r["final_objective"])
    rh = ref["readouts"]["heldout"]
    vis_o0 = LF._visible(rh["order_exp"], rh["order_floor"], int(ref["payload"]["pool"]["k_max"]))
    f_op, f_src = LF._f_op(case, LF._design(case), fits)
    ref_rows = [r for r in o0 if r["optimiser"] == ref["optimiser"]]
    spectra = _spectra(fits_dir, [r["uid"] for r in ref_rows])
    spectra.update(_spectra(bounded_dir, [r["uid"] for r in bounded]))
    gref = LF._summarize_group(ref_rows, spectra, vis_o0, f_op)
    refx = next(x for x in gref["restarts"] if x["uid"] == ref["uid"])
    res.update(
        status="present",
        f_op_rev_s=f_op,
        f_op_source=f_src,
        reference=dict(
            uid=ref["uid"],
            objective=ref["final_objective"],
            v3=refx["v3"],
            v4=refx["v4"],
            v4_orders=vis_o0.tolist(),
        ),  # fmt: skip
        pilot=_pilot(case, fits, bounded),
        groups={},
    )
    by_uid = {r["uid"]: r for r in bounded}
    originals = {r["uid"]: r for r in fits if r["arm"] == ARM}
    for opt in sorted({r["optimiser"] for r in bounded}):
        rows = [r for r in bounded if r["optimiser"] == opt]
        g = LF._summarize_group(rows, spectra, vis_o0, f_op)
        best = next(x for x in g["restarts"] if x["uid"] == g["best_uid"])
        starts = []
        for x in g["restarts"]:
            r = by_uid[x["uid"]]
            cv = r.get("convergence") or {}
            ok = cv.get("movement_ok") or {}
            starts.append(
                dict(
                    uid=x["uid"],
                    restart=x["restart"],
                    file_sha256=_sha(bounded_dir / "raw" / f"{x['uid']}.json"),
                    spectra_sha256=_sha(bounded_dir / "spectra" / f"{x['uid']}.npz"),
                    git=r.get("git"),
                    termination=r["termination"],
                    solver_message=r.get("solver_message"),
                    converged=bool(cv.get("converged")),
                    window_objective_rel_change=cv.get("objective_rel_change"),
                    window=[cv.get("from_iteration"), cv.get("to_iteration")],
                    movement_ok=bool(ok) and all(ok.values()),
                    pg_inf_natural=r.get("final_pg_inf_natural"),
                    pg_inf_scaled=r.get("final_pg_inf_scaled"),
                    grad_inf_natural=r.get("final_grad_inf_natural"),
                    start_objective=r["start_objective"],
                    final_objective=r["final_objective"],
                    d_fn_to_best_db=x["d_fn_db"],
                    a1_flags=LF._fails(x),
                    a1_pass=bool(x["sense"]["all"])
                    and x["d_fn_db"] is not None
                    and x["d_fn_db"] <= LF.D_FN_TOL_DB,
                    a1c_failures=x["a1c_fail"],
                    v3=x["v3"],
                    v4=x["v4"],
                    cost=dict(
                        fit_evaluations=r.get("evaluations"),
                        metric_evaluations=(r.get("metric") or {}).get("evaluations"),
                        metric_reused=(r.get("metric") or {}).get("reused"),
                    ),  # fmt: skip
                    phi=_phi_check(
                        r, originals.get(ORIGINAL_UNIT.format(case=case, restart=x["restart"]))
                    ),
                )
            )
        present = {s["restart"] for s in starts}
        res["groups"][opt] = dict(
            n=len(starts),
            missing_starts=[f"r{k}" for k in restarts if k not in present],
            best_uid=g["best_uid"],
            objective_range_nats=g["compact"]["objective_range_nats"],
            max_d_fn_db=g["compact"]["max_d_fn_db"],
            n_converged=sum(s["converged"] for s in starts),
            a1_count=sum(s["a1_pass"] for s in starts),
            a1c_count=g["a1c_restarts"],
            selected=dict(
                uid=best["uid"],
                d_v3_db=None
                if best["v3"] is None or refx["v3"] is None
                else best["v3"] - refx["v3"],
                d_v4_db=None
                if best["v4"] is None or refx["v4"] is None
                else best["v4"] - refx["v4"],
                d_fn_vs_reference_db=LF._dfn(spectra, best["uid"], ref["uid"], "heldout"),
            ),
            starts=starts,
        )
    return res


def _a4(cases: dict[str, Any], bounded_dir: Path) -> list[dict[str, Any]]:
    if not all(cases.get(c, {}).get("status") == "present" for c in ("nov18", "nov22")):
        return []
    res = []
    for opt in sorted(set(cases["nov18"]["groups"]) & set(cases["nov22"]["groups"])):
        ends = {c: cases[c]["groups"][opt]["selected"]["uid"] for c in ("nov18", "nov22")}
        rows = {
            c: json.loads((bounded_dir / "raw" / f"{u}.json").read_text()) for c, u in ends.items()
        }
        res.append(dict(optimiser=opt, endpoints=ends, visible_profile=LF._a4_profile(rows["nov18"], rows["nov22"]),
                        laws="missing (no time-block sandwich at these bounded endpoints)"))  # fmt: skip
    return res


def _md(v: dict[str, Any]) -> str:
    f = LF._f
    lines = [
        "# Bounded solver (L-BFGS-B, QSLpw): reduction against the original fits",
        "",
        f"Bounded units `{v['bounded']}`, original fits `{v['fits']}`. A1/A1c here count the "
        "bounded starts present only (not the pre-registered 4-start, two-optimiser A1; no A3). "
        "Stationarity is the units' own strict-window record. Missing data is reported missing.",
        "",
        "| case | status | reference O0 | pilot sha | group | starts | missing | conv | max D_fn dB | "
        "obj range nats | A1 | A1c | selected | dV3 dB | dV4 dB | D_fn vs O0 dB |",
        "|---|---|---|---|---|--:|---|--:|--:|--:|--:|--:|---|--:|--:|--:|",
    ]
    for case, c in v["cases"].items():
        if c["status"] != "present":
            lines.append(
                f"| {case} | {c['status']} | | | | 0 | {', '.join(c['missing_starts'])} | | | | | | | | | |"
            )
            continue
        for opt, g in c["groups"].items():
            s = g["selected"]
            lines.append(
                f"| {case} | present | {LF._short(c['reference']['uid'])} | {c['pilot']['check']} | {opt} | "
                f"{g['n']} | {', '.join(g['missing_starts']) or '-'} | {g['n_converged']}/{g['n']} | "
                f"{f(g['max_d_fn_db'], '.3g')} | {f(g['objective_range_nats'], '.3g')} | "
                f"{g['a1_count']}/{g['n']} | {g['a1c_count']}/{g['n']} | {LF._short(s['uid'])} | "
                f"{f(s['d_v3_db'], '+.5f')} | {f(s['d_v4_db'], '+.5f')} | {f(s['d_fn_vs_reference_db'], '.3f')} |"
            )
    lines += [
        "",
        "Per start: strict window objective change and movement test, projected gradient "
        "(natural / scaled) and raw gradient (inf norms), original flags (S1-S5) and amended "
        "(A1c) failures, QSL phi against the matched original unit, cost (pilot / metric / fit "
        "evaluations).",
        "",
        "| uid | termination | conv | window df | movement | pg nat / scaled | grad | D_fn best dB | "
        "original flags | A1c | V3 | V4 | phi vs original | cost pilot/metric/fit |",
        "|---|---|--:|--:|---|---|--:|--:|---|---|--:|--:|---|---|",
    ]
    for c in v["cases"].values():
        for g in (c.get("groups") or {}).values():
            for s in g["starts"]:
                pe = c["pilot"].get("evaluations")
                lines.append(
                    f"| {s['uid']} | {s['termination']} | {'yes' if s['converged'] else 'no'} | "
                    f"{f(s['window_objective_rel_change'], '.3g')} | {'ok' if s['movement_ok'] else 'moved'} | "
                    f"{f(s['pg_inf_natural'], '.3g')} / {f(s['pg_inf_scaled'], '.3g')} | "
                    f"{f(s['grad_inf_natural'], '.3g')} | {f(s['d_fn_to_best_db'], '.3g')} | {s['a1_flags']} | "
                    f"{', '.join(s['a1c_failures']) or 'pass'} | {f(s['v3'], '.4f')} | {f(s['v4'], '.4f')} | "
                    f"{s['phi']['check']} | {f(pe, 'd')} / {f(s['cost']['metric_evaluations'], 'd')} / "
                    f"{f(s['cost']['fit_evaluations'], 'd')} |"
                )
    if v["a4"]:
        lines += ["", "A4 visible mean profile at the bounded endpoints (law gate missing):", ""]
        for x in v["a4"]:
            p = x["visible_profile"]
            lines.append(
                f"- {x['optimiser']}: {x['endpoints']['nov18']} vs {x['endpoints']['nov22']}: rms "
                f"{f(p['rms_db'], '.2f')} dB over {p['n_orders']} orders, {p['check']}; laws {x['laws']}"
            )
    pilots = [(k, c["pilot"]) for k, c in v["cases"].items() if c["status"] == "present"]
    lines += ["", "Pilots (fixed O0p L-BFGS r0):", ""]
    lines += [f"- {k}: {p['uid']} actual {p.get('actual_sha256')} recorded {p['recorded_sha256']} -> {p['check']}"
              for k, p in pilots]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bounded", default=str(ROOT / "profiled"))
    ap.add_argument("--fits", default=str(ROOT / "fits"))
    ap.add_argument("--out", default=str(ROOT / "profiled-verdict"))
    ap.add_argument("--expect", nargs="*", default=list(EXPECT_CASES), help="cases expected")
    ap.add_argument("--restarts", nargs="*", type=int, default=list(EXPECT_RESTARTS))
    args = ap.parse_args(argv)
    bounded, fits, out = Path(args.bounded), Path(args.fits), Path(args.out)
    present = sorted({p.name.split("__")[0] for p in (bounded / "raw").glob(f"*__{ARM}__*.json")})
    cases = {
        c: _case(c, bounded, fits, tuple(args.restarts))
        for c in sorted(set(present) | set(args.expect))
    }
    v = dict(bounded=str(bounded), fits=str(fits), expected=dict(cases=args.expect, restarts=args.restarts),
             cases=cases, a4=_a4(cases, bounded))  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(LF._finite(v), indent=1))
    (out / "summary.md").write_text(_md(v))
    print(
        f"wrote {out}/summary.json and summary.md ({', '.join(f'{k}: {c["status"]}' for k, c in cases.items())})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
