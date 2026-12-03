#!/usr/bin/env python
"""Likelihood revision -- forward-only audit of the QSL pilot dependence: how much
the FIXED training dispersion weights (``objective.measure_qsl``) depend on the
O0p L-BFGS endpoint they are measured at. No fit, no held-out data, no new
estimator::

    python scripts/lr_pilot_sensitivity.py run --case d3hover md2 nov18 nov22 --device cpu
    python scripts/lr_pilot_sensitivity.py summarize

``run``: one unit per case (``<out>/raw/<case>.json``, :mod:`utils.gridrun`). On
the case's fit frames, ``measure_qsl`` at five endpoints:

* ``start``: the O0p restart-0 data-driven start, ``Fit(case, "O0p")``
  (``natural_start`` + the pinned laws), NO optimiser step -- not a fit; its
  digest is that of the payload this start exports;
* ``r0`` .. ``r3``: the archived ``fits/raw/<case>__O0p__lbfgs__r<k>.json``
  payloads, rebuilt exactly as the QSL fits did (``lr_fit._qsl_record``:
  ``Fit.from_payload(case, pilot_arm(payload), payload)``), with the pilot
  fit's termination, iterations, evaluations, convergence flag and wall time.

Each unit also compares ``r0`` with the published reference record (the
``payload.qsl`` of ``--reference <case>=<unit>`` under ``--fits/raw``): pilot
unit, pilot payload sha256 and the raw numeric differences of ``phi_blk``,
``phi_win``, ``phi``, ``eta`` (no tolerance verdict).

``summarize`` (``<out>/summary.{json,md}``): every class's ``phi_blk``,
``phi_win``, ``phi``, ``eta``, degrees of freedom and fallback source per
endpoint, and per endpoint against ``r0`` the max ``|log ratio|`` and the
max / min factor over DISTINCT estimates, line and gap apart. Distinct: a class
with its own estimate counts once; classes reading their kind's pooled value
(``phi_source`` ``kind``) count once per kind; ``none`` (no degree of freedom in
the kind, ``phi = 1``) is left out. For ``phi``/``eta`` the identity is the pair
(block identity, window identity). The degrees of freedom and fallbacks depend
on the frames only, so they are the same at every endpoint (checked).

Amendment 26 (forward-only screen, output root ``pilot-relative``)::

    python scripts/lr_pilot_sensitivity.py relative --case d3hover md2 nov18 nov22 --device cpu
    python scripts/lr_pilot_sensitivity.py relative-summarize

``relative``: at the no-step ``start`` and the fitted ``r0`` only, one forward
each (``Fit.frame_totals(kappa=True)``: per-microphone ``I / L``, O1's
``kappa``, the QSL classes and grouping), then BOTH estimators of
:func:`.groups.quasi_dispersion` on the same totals: ``legacy`` (what the QSL
fits use; at ``r0`` checked against the published ``pilot-sensitivity`` record
with relative tolerance :data:`LEGACY_RTOL`, raw differences kept) and
``normalized`` (scale-invariant per reference set, zero-mean sets reported and
left out). ``relative-summarize``: per class both estimators' values, degrees of
freedom, fallbacks and reference counts, the exact ``start / r0`` ratios and
``min(ratio, 1/ratio)``, and the GATE: every supported distinct final ``phi``
of the normalised estimator (fallback identities as above) within a factor 2
between ``start`` and ``r0``, line and gap on all four cases; a kind with no
supported estimate, a fallback structure that differs between the endpoints,
or a missing case is ``unavailable``, never a pass. Diagnostic only: no fit is
run with the normalised weights.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.gridrun import Unit, add_gridrun_args, gridrun_from_args  # noqa: E402

ROOT = Path("results/likelihood_revision")
OUT = ROOT / "pilot-sensitivity"
OUT_RELATIVE = ROOT / "pilot-relative"
#: Relative tolerance of the legacy r0 values against the published record.
LEGACY_RTOL = 1e-9
GATE_FACTOR = 2.0
CASES = ("d3hover", "md2", "nov18", "nov22")
PILOT = "{case}__O0p__lbfgs__r{k}"
RESTARTS = (0, 1, 2, 3)
#: The published QSL reference unit of each case (QSLpw where it was fitted).
REFERENCES = dict(
    d3hover="d3hover__QSLpw__lbfgs__r0",
    md2="md2__QSLpw__lbfgs__r0",
    nov18="nov18__QSLpw__lbfgs__r0",
    nov22="nov22__QSLp__lbfgs__r0",
)
QTY = ("phi_blk", "phi_win", "phi", "eta")
FIT_META = ("termination", "iterations", "evaluations", "converged", "wall_s",
            "final_objective", "git")  # fmt: skip


def _git() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def _record(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: rec[k] for k in (*QTY, "dof", "phi_source", "classes")}


def _worker(unit: Unit) -> dict[str, Any]:
    import lr_fit as LF
    import torch

    from experiments.likelihood_revision.objective import Fit, measure_qsl
    from experiments.likelihood_revision.twin import payload_sha256

    p = unit.params
    case, device, fits = str(p["case"]), str(p["device"]), str(p["fits"])
    torch.set_num_threads(int(p["threads"]))
    t0 = time.time()
    cc = LF._case(case, "fit", device)
    out: dict[str, Any] = dict(case=case, device=device, build_s=time.time() - t0)
    ends: dict[str, Any] = {}
    t1 = time.time()
    start = Fit(cc, "O0p")
    rec = measure_qsl(start)
    ends["start"] = dict(
        kind="O0p restart-0 data-driven start (natural_start + pinned laws), no optimiser "
        "step: NOT a fit",
        pilot_unit=None,
        pilot_arm="O0p",
        payload_sha256=payload_sha256(start.payload()),
        measure_s=time.time() - t1,
        **_record(rec),
    )
    del start
    for k in RESTARTS:
        uid = PILOT.format(case=case, k=k)
        path = Path(fits) / "raw" / f"{uid}.json"
        blob = path.read_bytes()
        row = json.loads(blob)
        t1 = time.time()
        rec = LF._qsl_record(case, device, uid, fits)  # the QSL fits' rebuild path
        ends[f"r{k}"] = dict(
            kind="archived O0p L-BFGS fit endpoint",
            pilot_unit=uid,
            pilot_arm=rec["pilot_arm"],
            payload_sha256=rec["pilot_payload_sha256"],
            payload_sha256_recomputed=payload_sha256(row["payload"]),
            file_sha256=hashlib.sha256(blob).hexdigest(),
            fit={m: row.get(m) for m in FIT_META},
            measure_s=time.time() - t1,
            **_record(rec),
        )
    out["endpoints"] = ends
    ref_uid = str(p["reference"])
    ref_path = Path(fits) / "raw" / f"{ref_uid}.json"
    ref_blob = ref_path.read_bytes()
    ref = json.loads(ref_blob)["payload"]["qsl"]
    r0 = ends["r0"]
    out["reference"] = dict(
        unit=ref_uid,
        file_sha256=hashlib.sha256(ref_blob).hexdigest(),
        pilot_unit=ref["pilot_unit"],
        pilot_payload_sha256=ref["pilot_payload_sha256"],
        pilot_unit_matches_r0=ref["pilot_unit"] == r0["pilot_unit"],
        pilot_sha_matches_r0=ref["pilot_payload_sha256"] == r0["payload_sha256"],
        dof_matches_r0=ref.get("dof") == r0["dof"],
        phi_source_matches_r0=ref.get("phi_source") == r0["phi_source"],
        diff={q: _diff(r0[q], ref.get(q)) for q in QTY},
    )
    out["git"] = _git()
    out["wall_s"] = time.time() - t0
    return out


def _diff(a: list[Any], b: list[Any] | None) -> dict[str, Any]:
    """Raw differences ``a - b`` per class (``None`` where either is missing)."""
    if b is None:
        return dict(max_abs=None, max_rel=None, per_class=None)
    d = [None if x is None or y is None else float(x) - float(y) for x, y in zip(a, b, strict=True)]
    r = [None if x is None or y is None or y == 0 else (float(x) - float(y)) / float(y)
         for x, y in zip(a, b, strict=True)]  # fmt: skip
    have = [abs(v) for v in d if v is not None]
    rel = [abs(v) for v in r if v is not None]
    return dict(max_abs=max(have, default=None), max_rel=max(rel, default=None), per_class=d)


def cmd_run(args: argparse.Namespace) -> int:
    units = [
        Unit(
            uid=c,
            params=dict(
                case=c,
                device=args.device,
                threads=args.threads,
                fits=str(args.fits),
                reference=REFERENCES[c],
            ),  # fmt: skip
        )
        for c in args.case
    ]
    res = gridrun_from_args(args, units, _worker, args.out, mp_context="spawn",
                            summarize=lambda rows: dict(n_units=len(rows)))  # fmt: skip
    return res.exit_code


# ── summary ─────────────────────────────────────────────────────────────────


def _identity(src: list[str], c: int) -> str:
    from experiments.likelihood_revision import groups as GR

    kind = "line" if c < len(GR.ORDER_GROUPS) else "gap"
    s = src[c]
    return GR.CLASS_NAMES[c] if s == "class" else (f"{kind}-pooled" if s == "kind" else "none")


def _distinct(e: dict[str, Any], qty: str) -> dict[str, dict[str, int]]:
    """``{line|gap: {identity: representative class}}`` of ``qty``'s distinct estimates."""
    from experiments.likelihood_revision import groups as GR

    src = e["phi_source"]
    out: dict[str, dict[str, int]] = dict(line={}, gap={})
    for c in range(len(GR.CLASS_NAMES)):
        b, w = _identity(src["blk"], c), _identity(src["win"], c)
        ident = {"phi_blk": b, "phi_win": w}.get(qty, f"{b} | {w}")
        if ident in ("none", "none | none"):
            continue
        out["line" if c < len(GR.ORDER_GROUPS) else "gap"].setdefault(ident, c)
    return out


def _vs_r0(e: dict[str, Any], r0: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for q in QTY:
        res[q] = {}
        for kind, ids in _distinct(r0, q).items():
            ratios = [float(e[q][c]) / float(r0[q][c]) for c in ids.values()
                      if e[q][c] is not None and r0[q][c] is not None]  # fmt: skip
            res[q][kind] = dict(
                n=len(ratios),
                estimates=list(ids),
                max_abs_log_ratio=max((abs(math.log(x)) for x in ratios), default=None),
                max_factor=max(ratios, default=None),
                min_factor=min(ratios, default=None),
            )
    return res


def summarize(out: Path) -> dict[str, Any]:
    rows = [json.loads(p.read_text()) for p in sorted((out / "raw").glob("*.json"))]
    cases: dict[str, Any] = {}
    for r in rows:
        ends = r["endpoints"]
        r0 = ends["r0"]
        same = all(e["dof"] == r0["dof"] and e["phi_source"] == r0["phi_source"]
                   for e in ends.values())  # fmt: skip
        cases[r["case"]] = dict(
            dof_and_fallbacks_identical_across_endpoints=same,
            vs_r0={k: _vs_r0(e, r0) for k, e in ends.items() if k != "r0"},
            reference=r["reference"],
            device=r["device"],
            git=r["git"],
        )
    return dict(cases=cases, rows={r["case"]: r for r in rows})


def _f(v: Any, fmt: str = ".4g") -> str:
    return "-" if v is None else format(v, fmt)


def summary_md(s: dict[str, Any]) -> str:
    from experiments.likelihood_revision import groups as GR

    L = [
        "# Pilot sensitivity of the QSL dispersion weights (forward only)",
        "",
        "`objective.measure_qsl` on each case's fit frames at five O0p endpoints: `start` "
        "(the restart-0 data-driven start, no optimiser step, NOT a fit) and the archived "
        "L-BFGS fits r0-r3, rebuilt as the QSL fits did (`lr_fit._qsl_record`). A "
        "diagnostic of the fixed weights only: no fit was run with the r1-r3 or start "
        "weights. Distinct estimates: own-class estimates once each, a kind's pooled "
        "fallback once per kind, `none` left out; phi/eta identity = (block, window).",
        "",
    ]
    for case, c in s["cases"].items():
        row = s["rows"][case]
        ends = row["endpoints"]
        names = list(ends)
        L += [f"## {case}", "", "| endpoint | kind | pilot unit | payload sha256 | termination | "
              "it | ev | converged | wall s | final objective |", "|---|---|---|---|---|--:|--:|---|--:|--:|"]  # fmt: skip
        for k, e in ends.items():
            fm = e.get("fit") or {}
            L.append(
                f"| {k} | {e['kind']} | {e['pilot_unit'] or '-'} | {e['payload_sha256'][:16]} | "
                f"{fm.get('termination', '-')} | {_f(fm.get('iterations'), 'd')} | "
                f"{_f(fm.get('evaluations'), 'd')} | {fm.get('converged', '-')} | "
                f"{_f(fm.get('wall_s'), '.0f')} | {_f(fm.get('final_objective'), '.10g')} |"
            )
        L += ["", "| class | dof blk / win | source blk / win | "
              + " | ".join(f"{k} phi_blk / phi_win / phi" for k in names) + " |",
              "|---|---|---|" + "---|" * len(names)]  # fmt: skip
        r0 = ends["r0"]
        for i, n in enumerate(GR.CLASS_NAMES):
            cells = " | ".join(
                f"{_f(e['phi_blk'][i])} / {_f(e['phi_win'][i])} / {_f(e['phi'][i])}"
                for e in ends.values()
            )
            L.append(f"| {n} | {r0['dof']['blk'][i]} / {r0['dof']['win'][i]} | "
                     f"{r0['phi_source']['blk'][i]} / {r0['phi_source']['win'][i]} | {cells} |")  # fmt: skip
        L += ["", "Against r0 (max |ln ratio|, max / min factor, n distinct estimates):", "",
              "| endpoint | quantity | line | gap |", "|---|---|---|---|"]  # fmt: skip
        for k, v in c["vs_r0"].items():
            for q in QTY:
                cell = [
                    f"{_f(v[q][kd]['max_abs_log_ratio'], '.3g')}, {_f(v[q][kd]['max_factor'], '.3g')}"
                    f" / {_f(v[q][kd]['min_factor'], '.3g')}, n={v[q][kd]['n']}"
                    for kd in ("line", "gap")
                ]
                L.append(f"| {k} | {q} | {cell[0]} | {cell[1]} |")
        ref = c["reference"]
        L += [
            "",
            f"Reference {ref['unit']}: pilot {ref['pilot_unit']} (sha256 "
            f"{ref['pilot_payload_sha256'][:16]}); pilot unit = r0: {ref['pilot_unit_matches_r0']}, "
            f"pilot sha = r0: {ref['pilot_sha_matches_r0']}, dof = r0: {ref['dof_matches_r0']}, "
            f"fallbacks = r0: {ref['phi_source_matches_r0']}; recomputed r0 - reference: "
            + "; ".join(
                f"{q} max abs {_f(ref['diff'][q]['max_abs'], '.3g')}, max rel "
                f"{_f(ref['diff'][q]['max_rel'], '.3g')}"
                for q in QTY
            )  # fmt: skip
            + f". dof and fallbacks identical across endpoints: "
            f"{c['dof_and_fallbacks_identical_across_endpoints']}. Device {c['device']}, git "
            f"{(c['git'] or '-')[:12]}.",
            "",
        ]
    return "\n".join(L) + "\n"


def cmd_summarize(args: argparse.Namespace) -> int:
    s = summarize(args.out)
    (args.out / "summary.json").write_text(json.dumps(s, indent=1))
    (args.out / "summary.md").write_text(summary_md(s))
    print(f"wrote {args.out / 'summary.md'} ({len(s['cases'])} cases)")
    return 0


# ── amendment 26: legacy vs normalised at the no-step start and r0 ──────────


def _both(fit: Any) -> dict[str, Any]:
    from experiments.likelihood_revision import groups as GR

    t = fit.frame_totals(kappa=True)
    cols = [t[k] for k in ("S", "K", "kind", "index", "cls", "window", "block")]
    return dict(
        legacy=GR.quasi_dispersion(*cols),
        normalized=GR.quasi_dispersion(*cols, estimator="normalized"),
    )


def _relative_worker(unit: Unit) -> dict[str, Any]:
    import lr_fit as LF
    import torch

    from experiments.likelihood_revision.objective import Fit, pilot_arm
    from experiments.likelihood_revision.twin import payload_sha256

    p = unit.params
    case, device, fits = str(p["case"]), str(p["device"]), Path(p["fits"])
    torch.set_num_threads(int(p["threads"]))
    t0 = time.time()
    cc = LF._case(case, "fit", device)
    out: dict[str, Any] = dict(case=case, device=device, build_s=time.time() - t0)
    t1 = time.time()
    start = Fit(cc, "O0p")
    ends: dict[str, Any] = dict(
        start=dict(
            kind="O0p restart-0 data-driven start (natural_start + pinned laws), no optimiser "
            "step: NOT a fit",
            pilot_unit=None,
            pilot_arm="O0p",
            payload_sha256=payload_sha256(start.payload()),
            **_both(start),
            measure_s=time.time() - t1,
        )
    )
    del start
    uid = PILOT.format(case=case, k=0)
    blob = (fits / "raw" / f"{uid}.json").read_bytes()
    row = json.loads(blob)
    pay = row["payload"]
    t1 = time.time()
    fit = Fit.from_payload(cc, pilot_arm(pay), pay)  # lr_fit._qsl_record's rebuild
    ends["r0"] = dict(
        kind="archived O0p L-BFGS fit endpoint",
        pilot_unit=uid,
        pilot_arm=fit.arm,
        payload_sha256=payload_sha256(pay),
        file_sha256=hashlib.sha256(blob).hexdigest(),
        fit={m: row.get(m) for m in FIT_META},
        **_both(fit),
        measure_s=time.time() - t1,
    )
    del fit
    out["endpoints"] = ends
    pub_path = Path(p["published"]) / "raw" / f"{case}.json"
    pub = json.loads(pub_path.read_text())["endpoints"]
    pl: dict[str, Any] = dict(path=str(pub_path), rtol=LEGACY_RTOL)
    for k in ("start", "r0"):
        diff = {q: _diff(ends[k]["legacy"][q], pub[k][q]) for q in QTY}
        pl[k] = dict(
            payload_sha256_published=pub[k]["payload_sha256"],
            payload_sha256_matches=pub[k]["payload_sha256"] == ends[k]["payload_sha256"],
            dof_matches=pub[k]["dof"] == ends[k]["legacy"]["dof"],
            phi_source_matches=pub[k]["phi_source"] == ends[k]["legacy"]["phi_source"],
            diff=diff,
            within_rtol=all(
                d["max_rel"] is not None and d["max_rel"] <= LEGACY_RTOL for d in diff.values()
            ),
        )
    out["published_legacy"] = pl
    out["git"] = _git()
    out["wall_s"] = time.time() - t0
    return out


def cmd_relative(args: argparse.Namespace) -> int:
    units = [
        Unit(
            uid=c,
            params=dict(
                case=c,
                device=args.device,
                threads=args.threads,
                fits=str(args.fits),
                published=str(args.published),
            ),  # fmt: skip
        )
        for c in args.case
    ]
    res = gridrun_from_args(args, units, _relative_worker, args.out, mp_context="spawn",
                            summarize=lambda rows: dict(n_units=len(rows)))  # fmt: skip
    return res.exit_code


def _ratios(a: list[Any], b: list[Any]) -> list[float | None]:
    return [
        None if x is None or y is None else float(x) / float(y) for x, y in zip(a, b, strict=True)
    ]


def _close(r: float | None) -> float | None:
    return None if r is None or r <= 0 else min(r, 1.0 / r)


def _gate(start: dict[str, Any], r0: dict[str, Any]) -> dict[str, Any]:
    """Factor-2 gate on the distinct supported final ``phi`` of one estimator."""
    ids0, ids_s = _distinct(r0, "phi"), _distinct(start, "phi")
    out: dict[str, Any] = {}
    for kind in ("line", "gap"):
        est = ids0[kind]
        if not est:
            out[kind] = dict(verdict="unavailable", reason="no supported estimate", estimates={})
            continue
        if ids_s[kind] != est:
            out[kind] = dict(verdict="unavailable", reason="fallback structure differs "
                             "between start and r0", estimates={})  # fmt: skip
            continue
        rows = {}
        for ident, c in est.items():
            r = float(start["phi"][c]) / float(r0["phi"][c])
            rows[ident] = dict(cls=c, ratio=r, closeness=_close(r), factor=max(r, 1.0 / r))
        worst = max(x["factor"] for x in rows.values())
        out[kind] = dict(verdict="pass" if worst <= GATE_FACTOR else "fail", max_factor=worst,
                         min_closeness=1.0 / worst, estimates=rows)  # fmt: skip
    return out


def _combine(verdicts: list[str]) -> str:
    if "fail" in verdicts:
        return "fail"
    return "pass" if verdicts and all(v == "pass" for v in verdicts) else "unavailable"


def relative_summary(out: Path, cases: tuple[str, ...] = CASES) -> dict[str, Any]:
    rows = {
        r["case"]: r
        for r in (json.loads(p.read_text()) for p in sorted((out / "raw").glob("*.json")))
    }
    res: dict[str, Any] = {}
    for case, r in rows.items():
        s, z = r["endpoints"]["start"], r["endpoints"]["r0"]
        res[case] = dict(
            ratios={
                est: {q: _ratios(s[est][q], z[est][q]) for q in QTY}
                for est in ("legacy", "normalized")
            },
            gate={est: _gate(s[est], z[est]) for est in ("legacy", "normalized")},
            published_legacy=r["published_legacy"],
        )
        for est in ("legacy", "normalized"):
            g = res[case]["gate"][est]
            g["case"] = _combine([g["line"]["verdict"], g["gap"]["verdict"]])
    overall = {}
    for est in ("legacy", "normalized"):
        v = [res[c]["gate"][est]["case"] if c in res else "unavailable" for c in cases]
        overall[est] = dict(verdict=_combine(v), cases=dict(zip(cases, v, strict=True)))
    return dict(gate_rule=f"every supported distinct final phi within factor {GATE_FACTOR:g} "
                "of r0, line and gap, all four cases (normalised estimator decides; legacy "
                "shown for comparison)", overall=overall, cases=res, rows=rows)  # fmt: skip


def relative_md(s: dict[str, Any]) -> str:
    from experiments.likelihood_revision import groups as GR

    ov = s["overall"]
    L = [
        "# Amendment 26: level-invariant dispersion screen (forward only)",
        "",
        "Legacy and normalised `quasi_dispersion` on the same per-microphone `kappa I/L` "
        "frame totals at the no-step O0p start (NOT a fit) and the fitted O0p L-BFGS r0. "
        "Diagnostic only: no fit has been run with the normalised weights. Gate: "
        f"{s['gate_rule']}.",
        "",
        f"**Gate (normalised): {ov['normalized']['verdict']}** "
        f"({', '.join(f'{c} {v}' for c, v in ov['normalized']['cases'].items())}); legacy for "
        f"comparison: {ov['legacy']['verdict']} "
        f"({', '.join(f'{c} {v}' for c, v in ov['legacy']['cases'].items())}).",
        "",
    ]
    for case, c in s["cases"].items():
        row = s["rows"][case]
        st, z = row["endpoints"]["start"], row["endpoints"]["r0"]
        fm = z["fit"]
        n, lg = z["normalized"], z["legacy"]
        L += [
            f"## {case}",
            "",
            f"start payload sha256 {st['payload_sha256'][:16]} (not a fit); r0 "
            f"{z['pilot_unit']} payload sha256 {z['payload_sha256'][:16]}, file "
            f"{z['file_sha256'][:16]}: {fm.get('termination')} after {fm.get('iterations')} "
            f"it / {fm.get('evaluations')} ev, converged {fm.get('converged')}, "
            f"{_f(fm.get('wall_s'), '.0f')} s. Normalised dof per kind: block "
            f"{n['dof_kind']['blk']}, window {n['dof_kind']['win']}.",
            "",
            "| class | norm source blk/win | norm dof blk/win | sets blk (single, zero-mean) | "
            "sets win (single, zero-mean) | legacy phi start / r0 | norm phi_blk start / r0 | "
            "norm phi_win start / r0 | norm phi start / r0 | norm eta start / r0 | "
            "norm phi ratio | min(r, 1/r) |",
            "|---|---|---|---|---|---|---|---|---|---|--:|--:|",
        ]
        rb, rw = n["references"]["blk"], n["references"]["win"]
        ratio = c["ratios"]["normalized"]["phi"]
        for i, name in enumerate(GR.CLASS_NAMES):
            L.append(
                f"| {name} | {n['phi_source']['blk'][i]}/{n['phi_source']['win'][i]} | "
                f"{n['dof']['blk'][i]}/{n['dof']['win'][i]} | "
                f"{rb['refs'][i]} ({rb['single'][i]}, {rb['zero_mean'][i]}) | "
                f"{rw['refs'][i]} ({rw['single'][i]}, {rw['zero_mean'][i]}) | "
                f"{_f(st['legacy']['phi'][i])} / {_f(lg['phi'][i])} | "
                + " | ".join(
                    f"{_f(st['normalized'][q][i])} / {_f(n[q][i])}"
                    for q in ("phi_blk", "phi_win", "phi", "eta")
                )  # fmt: skip
                + f" | {_f(ratio[i], '.6g')} | {_f(_close(ratio[i]), '.4g')} |"
            )
        L += ["", "| estimator | kind | verdict | max factor | distinct estimates (ratio start/r0) |",
              "|---|---|---|--:|---|"]  # fmt: skip
        for est in ("normalized", "legacy"):
            for kind in ("line", "gap"):
                g = c["gate"][est][kind]
                ests = "; ".join(f"{k.replace(' | ', ' + ')} {v['ratio']:.4g}"
                                 for k, v in g["estimates"].items())  # fmt: skip
                L.append(f"| {est} | {kind} | {g['verdict']}{' (' + g['reason'] + ')' if 'reason' in g else ''} | "
                         f"{_f(g.get('max_factor'), '.4g')} | {ests or '-'} |")  # fmt: skip
        pl = c["published_legacy"]
        L += (
            [""]
            + [
                f"Legacy {k} vs published `pilot-sensitivity`: sha match {pl[k]['payload_sha256_matches']}, "
                f"dof {pl[k]['dof_matches']}, fallbacks {pl[k]['phi_source_matches']}, within rtol "
                f"{pl['rtol']:g}: {pl[k]['within_rtol']}; raw "
                + "; ".join(
                    f"{q} max abs {_f(pl[k]['diff'][q]['max_abs'], '.3g')} rel "
                    f"{_f(pl[k]['diff'][q]['max_rel'], '.3g')}"
                    for q in QTY
                )  # fmt: skip
                + "."
                for k in ("start", "r0")
            ]
            + [f"Device {row['device']}, git {(row['git'] or '-')[:12]}.", ""]
        )
    return "\n".join(L) + "\n"


def cmd_relative_summarize(args: argparse.Namespace) -> int:
    s = relative_summary(args.out)
    (args.out / "summary.json").write_text(json.dumps(s, indent=1))
    (args.out / "summary.md").write_text(relative_md(s))
    print(
        f"gate (normalised): {s['overall']['normalized']['verdict']}; wrote {args.out / 'summary.md'}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run", help="measure_qsl at the five O0p endpoints of each case")
    rp.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    rp.add_argument("--device", default="cpu")
    rp.add_argument("--threads", type=int, default=8)
    rp.add_argument("--fits", type=Path, default=ROOT / "fits")
    rp.add_argument("--out", type=Path, default=OUT)
    add_gridrun_args(rp, jobs=1)
    sp = sub.add_parser("summarize", help="tables against r0")
    sp.add_argument("--out", type=Path, default=OUT)
    ap_rel = sub.add_parser("relative", help="amendment 26: legacy and normalised at start, r0")
    ap_rel.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    ap_rel.add_argument("--device", default="cpu")
    ap_rel.add_argument("--threads", type=int, default=8)
    ap_rel.add_argument("--fits", type=Path, default=ROOT / "fits")
    ap_rel.add_argument("--published", type=Path, default=OUT)
    ap_rel.add_argument("--out", type=Path, default=OUT_RELATIVE)
    add_gridrun_args(ap_rel, jobs=1)
    ap_rs = sub.add_parser("relative-summarize", help="amendment 26 tables and gate")
    ap_rs.add_argument("--out", type=Path, default=OUT_RELATIVE)
    args = ap.parse_args(argv)
    return dict(run=cmd_run, summarize=cmd_summarize, relative=cmd_relative,
                **{"relative-summarize": cmd_relative_summarize})[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
