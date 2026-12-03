#!/usr/bin/env python
"""Likelihood revision -- amendment 31 screen: within-group SHAPE dispersion of
the QSL frame-level groups (forward only, training frames only)::

    python scripts/lr_shape_dispersion.py run --case d3hover md2 nov18 nov22 --device cuda
    python scripts/lr_shape_dispersion.py summarize

``run`` (one unit per case, ``<out>/raw/<case>.json``, :mod:`utils.gridrun`) builds
the case's FIT split only and evaluates two physical states, one forward each:

* ``start``: the unfitted O0p natural start, ``Fit(case, "O0p")`` -- the state
  ``objective.start_relative_qsl`` measures QSLrelpw's level weights at;
* ``endpoint``: the recorded QSLrelpw restart 0
  (``--fits-relative/raw/<case>__QSLrelpw__lbfgsb__r0.json``), rebuilt in the
  profiled natural coordinates (``profiled.Profiled`` with the unit's own frozen
  ``qsl``, ``set_x`` of its natural values, hierarchy re-profiled) and replayed:
  its objective against the recorded ``final_objective``, its hierarchy against
  the payload's.

Provenance per case: the unit file and payload sha256, the unit's identity
(row uid = the named unit, case, arm, restart 0, solver ``lbfgsb`` and
converged, ``normalized_start`` weights, no fitted pilot), and a fresh
``start_relative_qsl`` on this build compared with the unit's record. The
endpoint always uses the unit's STORED normalized weights. The case is usable
(``ok``) only when the identity holds, the recomputed data and start digests
EQUAL the recorded ones (the same periodograms and start, so run on the device
class the unit was fitted on), the recomputed weights agree to :data:`PHI_RTOL`,
the objective replays to :data:`REPLAY_RTOL`, the re-profiled hierarchy matches
the payload's to :data:`HIER_ATOL_DB` and the natural shapes match. Weights
digest equality is reported separately and does not gate (a sub-tolerance
accumulation difference on identical data stays visible).

Then per state :mod:`.shape_dispersion` (exact per-microphone ``I / L``, the
cells' ``kappa``; groups, classes and partitions as the QSL frame-level groups).
``summarize``: ``summary.{json,md}`` with the gate (:func:`.shape_dispersion.gate`,
primaries d3hover, md2, nov18; all four cases required). No held-out frame is
read and nothing is fitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.gridrun import Unit, add_gridrun_args, gridrun_from_args  # noqa: E402

ROOT = Path("results/likelihood_revision")
OUT = ROOT / "shape-dispersion"
FITS_RELATIVE = ROOT / "profiled-relative"
UNIT = "{case}__QSLrelpw__lbfgsb__r0"
CASES = ("d3hover", "md2", "nov18", "nov22")
PRIMARIES = ("d3hover", "md2", "nov18")
#: Relative agreement of the recomputed start weights with the unit's frozen record.
PHI_RTOL = 1e-6
#: Relative agreement of the replayed endpoint objective with the recorded one.
REPLAY_RTOL = 1e-8
#: Max absolute difference of the re-profiled hierarchy from the payload's (dB).
HIER_ATOL_DB = 1e-6
MATERIAL_PHI = 2.0


def _git() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def _measure(fit: Any, fg: Any) -> dict[str, Any]:
    """One forward of ``fit`` on its case: per-group totals, ``z`` and the record."""
    import numpy as np

    from experiments.likelihood_revision import groups as GR
    from experiments.likelihood_revision import shape_dispersion as SD

    b = fit.case.batch
    m = int(b.n_mics)
    kap = GR.kappa(np.asarray(b.weights.detach().cpu(), dtype=np.float64), m)  # (n_c, 1)
    tot = SD.new_totals(int(fg["kind"].size))
    t0 = time.time()
    for sl, r in fit.iter_ratios():
        SD.accumulate(tot, fg, sl, r.detach().cpu().numpy(), kap[sl][None])
    forward_s = time.time() - t0
    t1 = time.time()
    z, reason = {}, {}
    for c in SD.CONTRASTS:
        z[c], reason[c] = SD.shape_z(tot, fg["n_bins"], c)
    rec = SD.shape_dispersion(z, reason, fg)
    rec["timing"] = dict(forward_s=forward_s, aggregate_s=time.time() - t1)
    rec["summary"] = _state_summary(rec)
    return rec


def _state_summary(rec: dict[str, Any]) -> dict[str, Any]:
    from experiments.likelihood_revision import groups as GR

    n_line = len(GR.ORDER_GROUPS)
    out: dict[str, Any] = {}
    for kind, sel in (("line", range(n_line)), ("gap", range(n_line, len(GR.CLASS_NAMES)))):
        meas = [j for j in sel if rec["measured"][j]]
        j = max(meas, key=lambda i: rec["phi"][i]) if meas else None
        out[f"max_{kind}"] = None if j is None else dict(
            cls=GR.CLASS_NAMES[j], phi=rec["phi"][j], direct=rec["direct"][j],
            scale=rec["scale"][j],
        )  # fmt: skip
    out["material"] = [
        dict(cls=GR.CLASS_NAMES[j], phi=rec["phi"][j], direct=rec["direct"][j],
             scale=rec["scale"][j])
        for j in range(len(GR.CLASS_NAMES))
        if rec["measured"][j] and rec["phi"][j] >= MATERIAL_PHI
    ]  # fmt: skip
    return out


def _worker(unit: Unit) -> dict[str, Any]:
    import numpy as np
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import objective as OB
    from experiments.likelihood_revision import profiled as PR
    from experiments.likelihood_revision import shape_dispersion as SD
    from experiments.likelihood_revision.twin import payload_sha256

    p = unit.params
    case, device = str(p["case"]), str(p["device"])
    torch.set_num_threads(int(p["threads"]))
    t0 = time.time()
    cc = D.build_case(case, "fit", device=device)
    build_s = time.time() - t0
    assert cc.split == "fit"
    uid = UNIT.format(case=case)
    path = Path(p["fits_relative"]) / "raw" / f"{uid}.json"
    blob = path.read_bytes()
    row = json.loads(blob)
    pay = row["payload"]
    q = pay["qsl"]
    identity = dict(
        uid=row.get("uid") == uid,
        case=row.get("case") == case,
        arm=row.get("arm") == "QSLrelpw" and pay.get("arm") == "QSLrelpw",
        restart=row.get("restart") == 0,
        solver=row.get("optimiser") == "lbfgsb",
        converged=row.get("converged") is True,
        weight_source=q.get("weight_source") == "normalized_start"
        and q.get("estimator") == "normalized",
        pilot_free=q.get("pilot_optimizer_evaluations") == 0
        and not {"pilot_unit", "pilot_payload_sha256"} & q.keys(),
        fit_split=q.get("fit_split") == "fit" and q.get("fit_case") == case,
    )
    t1 = time.time()
    fresh = OB.start_relative_qsl(cc)
    start_record_s = time.time() - t1
    phi_rel = max(abs(a - b) / abs(b) for a, b in zip(fresh["phi"], q["phi"], strict=True))
    weights = dict(
        phi_max_rel_diff=phi_rel,
        phi_within_rtol=phi_rel <= PHI_RTOL,
        weights_sha256_equal=fresh["weights_sha256"] == q["weights_sha256"],
        fit_data_sha256_equal=fresh["fit_data_sha256"] == q["fit_data_sha256"],
        start_sha256_equal=fresh["start_sha256"] == q["start_sha256"],
        recorded=dict(weights_sha256=q["weights_sha256"], fit_data_sha256=q["fit_data_sha256"],
                      start_sha256=q["start_sha256"]),
        recomputed=dict(weights_sha256=fresh["weights_sha256"],
                        fit_data_sha256=fresh["fit_data_sha256"],
                        start_sha256=fresh["start_sha256"]),
    )  # fmt: skip

    start = OB.Fit(cc, "O0p")
    gm = start.groups
    fb = np.asarray(cc.batch.grid.freqs_hz)[gm.band_idx]
    fg = SD.frame_groups(gm.group_kind[gm.cell_group], gm.group_index[gm.cell_group], fb,
                         cc.frame_window, gm.frame_block)  # fmt: skip
    rec_start = _measure(start, fg)
    del start

    t1 = time.time()
    prof = PR.Profiled(cc, q, init=None, check_start=False, arm="QSLrelpw")
    nat = pay["profiled"]["natural"]
    sizes = dict(prof.names())
    x = np.concatenate(
        [np.asarray(nat[name], dtype=np.float64).ravel() for name, _, _ in PR.REDUCED]
    )
    shapes_ok = all(np.asarray(nat[n]).size == k for n, k in sizes.items())
    prof.set_x(x)
    replay = prof.value()
    rec_obj = float(row["final_objective"])
    nat_now = prof.natural()
    hier = pay["hierarchy"]
    hier_diff = max(
        float(np.max(np.abs(np.asarray(nat_now[k]) - np.asarray(hier[h])), initial=0.0))
        for k, h in (("pbar_a", "pbar_aero_db"), ("c_a_full", "c_aero_db"),
                     ("pbar_m", "pbar_motor_db"), ("c_m_full", "c_motor_db"))
    )  # fmt: skip
    replay_rel = abs(replay - rec_obj) / abs(rec_obj)
    endpoint_rebuild_s = time.time() - t1
    rec_end = _measure(prof.fit, fg)
    replay_rec = dict(
        recorded_final_objective=rec_obj,
        replayed_objective=replay,
        rel_diff=replay_rel,
        within_rtol=replay_rel <= REPLAY_RTOL,
        hierarchy_max_abs_diff_db=hier_diff,
        hierarchy_within_atol=hier_diff <= HIER_ATOL_DB,
        natural_shapes_match=shapes_ok,
    )
    ok = (
        all(identity.values())
        and weights["fit_data_sha256_equal"]
        and weights["start_sha256_equal"]
        and weights["phi_within_rtol"]
        and replay_rec["within_rtol"]
        and replay_rec["hierarchy_within_atol"]
        and shapes_ok
    )
    return dict(
        case=case,
        split="fit",
        ok=bool(ok),
        source=dict(
            unit=uid,
            path=str(path),
            file_sha256=hashlib.sha256(blob).hexdigest(),
            payload_sha256=payload_sha256(pay),
            identity=identity,
            weights=weights,
            replay=replay_rec,
            start_state="Fit(case, 'O0p'): the unfitted natural start of start_relative_qsl",
            endpoint_state=f"{uid}: profiled natural values, hierarchy re-profiled",
        ),
        groups=dict(
            n_groups=int(fg["kind"].size),
            n_frames=int(cc.batch.power.shape[1]),
            n_mics=int(cc.batch.n_mics),
            n_bins_band=int(fb.size),
        ),
        start=rec_start,
        endpoint=rec_end,
        timing=dict(
            build_s=build_s,
            start_record_s=start_record_s,
            start_forward_s=rec_start["timing"]["forward_s"],
            endpoint_rebuild_s=endpoint_rebuild_s,
            endpoint_forward_s=rec_end["timing"]["forward_s"],
            wall_s=time.time() - t0,
        ),
        device=device,
        git=_git(),
    )


def cmd_run(args: argparse.Namespace) -> int:
    units = [
        Unit(
            uid=c,
            params=dict(
                case=c,
                device=args.device,
                threads=args.threads,
                fits_relative=str(args.fits_relative),
            ),
        )  # fmt: skip
        for c in args.case
    ]
    res = gridrun_from_args(args, units, _worker, args.out, mp_context="spawn",
                            summarize=lambda rows: dict(n_units=len(rows)))  # fmt: skip
    return res.exit_code


# ── summary ─────────────────────────────────────────────────────────────────


def _f(v: Any, fmt: str = ".3g") -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(v, fmt)


def summarize(out: Path) -> dict[str, Any]:
    from experiments.likelihood_revision import shape_dispersion as SD

    rows = {
        r["case"]: r
        for r in (json.loads(p.read_text()) for p in sorted((out / "raw").glob("*.json")))
    }
    g = SD.gate(rows, primaries=PRIMARIES, required=CASES)
    return dict(
        gate=g,
        cases={
            c: dict(
                ok=r["ok"],
                source=r["source"],
                timing=r["timing"],
                start=r["start"]["summary"],
                endpoint=r["endpoint"]["summary"],
            )
            for c, r in rows.items()
        },
        rows=rows,
    )


def _cell(rec: dict[str, Any], j: int) -> str:
    if not rec["measured"][j]:
        return "1 (unmeasured)"
    tag = "direct" if rec["direct"][j] else ("pooled" if rec["scale"][j] else "≤1")
    return f"{_f(rec['phi'][j])} ({tag}{', ' + rec['scale'][j] if rec['scale'][j] else ''})"


def summary_md(s: dict[str, Any]) -> str:
    from experiments.likelihood_revision import groups as GR

    g = s["gate"]
    L = [
        "# Amendment 31: within-group shape dispersion (forward only, training frames)",
        "",
        "Standardised share z of a predetermined frequency subset of each QSL frame-level "
        "group (lower half; central half) at the unfitted O0p start and the recorded "
        "QSLrelpw r0 endpoint. Diagnostic only: nothing fitted, no held-out frame read.",
        "",
        f"**Gate: {g['verdict']}.** Excess (A) on primaries: {g['excess_cases'] or 'none'} "
        f"({'pass' if g['excess_pass'] else 'fail'}); unstable (B): "
        f"{g['unstable_cases'] or 'none'}; unscored: {g['unscored_cases'] or 'none'}. "
        f"Rule: {g['rule']}.",
        "",
    ]
    for case, c in s["cases"].items():
        r = s["rows"][case]
        src, t = c["source"], c["timing"]
        rp, w = src["replay"], src["weights"]
        gc = g["cases"].get(case, {})
        L += [
            f"## {case}",
            "",
            f"Input ok: {c['ok']} (identity {all(src['identity'].values())}; start weights max "
            f"rel diff {_f(w['phi_max_rel_diff'])}; weights/data/start sha256 equal "
            f"{w['weights_sha256_equal']}/{w['fit_data_sha256_equal']}/{w['start_sha256_equal']}; "
            f"objective replay rel diff {_f(rp['rel_diff'])}, hierarchy max |diff| "
            f"{_f(rp['hierarchy_max_abs_diff_db'])} dB). Unit {src['unit']} file sha256 "
            f"{src['file_sha256'][:16]}, payload {src['payload_sha256'][:16]}.",
            "",
            f"Cost: build {t['build_s']:.0f} s, start record {t['start_record_s']:.1f} s, "
            f"forwards start / endpoint {t['start_forward_s']:.1f} / {t['endpoint_forward_s']:.1f} "
            f"s, endpoint rebuild {t['endpoint_rebuild_s']:.1f} s, wall {t['wall_s']:.0f} s. "
            f"Stability max factor {_f(gc.get('max_factor'))}; direct material lines "
            f"{gc.get('direct_material_lines') or 'none'}.",
            "",
        ]
        for state in ("start", "endpoint"):
            sm = c[state]
            mx = [f"{k}: {v['cls']} {_f(v['phi'])}{' direct' if v['direct'] else ''}"
                  for k, v in (("line", sm["max_line"]), ("gap", sm["max_gap"])) if v]  # fmt: skip
            L.append(f"- {state}: max {'; '.join(mx) or 'none'}; material (phi >= "
                     f"{MATERIAL_PHI:g}) {', '.join(x['cls'] for x in sm['material']) or 'none'}")  # fmt: skip
        L += [
            "",
            "| class | start phi_blk / phi_win (source) | end phi_blk / phi_win (source) | "
            "start phi | end phi | start / end | frames lower / central (start) | skipped "
            "bins, zero S, degenerate (lower; central) |",
            "|---|---|---|---|---|--:|---|---|",
        ]
        st, en = r["start"], r["endpoint"]
        for j, name in enumerate(GR.CLASS_NAMES):
            ratio = st["phi"][j] / en["phi"][j] if st["measured"][j] and en["measured"][j] else None
            lo, ce = st["contrasts"]["lower"], st["contrasts"]["central"]
            sk = "; ".join(
                ", ".join(str(st["contrasts"][cn]["skipped"][k][j]) for k in ("bins", "zero_s",
                                                                              "degenerate"))
                for cn in ("lower", "central")
            )  # fmt: skip
            L.append(
                f"| {name} | {_f(st['phi_blk'][j])} / {_f(st['phi_win'][j])} "
                f"({st['source_blk'][j]}/{st['source_win'][j]}) | {_f(en['phi_blk'][j])} / "
                f"{_f(en['phi_win'][j])} ({en['source_blk'][j]}/{en['source_win'][j]}) | "
                f"{_cell(st, j)} | {_cell(en, j)} | {_f(ratio, '.3f')} | "
                f"{lo['n_frames'][j]} / {ce['n_frames'][j]} | {sk} |"
            )
        L.append("")
    return "\n".join(L) + "\n"


def cmd_summarize(args: argparse.Namespace) -> int:
    s = summarize(args.out)
    (args.out / "summary.json").write_text(json.dumps(s, indent=1))
    (args.out / "summary.md").write_text(summary_md(s))
    print(f"gate: {s['gate']['verdict']}; wrote {args.out / 'summary.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run", help="shape dispersion at the start and the QSLrelpw r0 endpoint")
    rp.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    rp.add_argument("--device", default="cuda")
    rp.add_argument("--threads", type=int, default=8)
    rp.add_argument("--fits-relative", type=Path, default=FITS_RELATIVE)
    rp.add_argument("--out", type=Path, default=OUT)
    add_gridrun_args(rp, jobs=1)
    sp = sub.add_parser("summarize", help="gate and tables")
    sp.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    return dict(run=cmd_run, summarize=cmd_summarize)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
