#!/usr/bin/env python
"""Likelihood revision -- reduce the bounded-solver (L-BFGS-B, ``lr_profiled.py``)
units of one target against the campaign's original fits. Reads only; writes its
own ``summary.json`` / ``summary.md`` for one target per run: ``QSLpw`` uses
the fixed O0p r0 pilot (``profiled``); ``O1pw`` uses unit level weights
(``profiled-o1pw``); ``QSLrelpw`` uses normalized relative dispersions from
one training forward at the unfitted O0p start (``profiled-relative``).
``QSLrelpwParity`` keeps those weights and tests a separate held non-blade width
against the original ``QSLrelpw`` r0 endpoints (``profiled-relative-parity``).

    python scripts/lr_profiled_summary.py --arm QSLpw \\
        --bounded results/likelihood_revision/profiled \\
        --fits results/likelihood_revision/fits \\
        --curvature results/likelihood_revision/profiled-curvature \\
        --out results/likelihood_revision/profiled-verdict
    python scripts/lr_profiled_summary.py --arm O1pw
    python scripts/lr_profiled_summary.py --arm QSLrelpw
    python scripts/lr_profiled_summary.py --arm QSLrelpwParity

Per case with bounded units (and every expected case/start, reported missing
when absent; nothing passes on absent data):

* the reference: the lowest-objective original ``O0`` unit over its optimisers;
  V4 on its held-out visible orders (>= 3 dB over the floor), as ``lr_fit``;
* the fixed QSL pilot ``<case>__O0p__lbfgs__r0`` (``QSLpw`` only; ``O1pw``
  has no pilot, pilot cost 0, no ``phi`` comparison): the recorded
  ``qsl.pilot_payload_sha256`` against the pilot unit's actual payload sha256
  (exact pilot identity). Per start, kept apart from it: the QSL class list and
  ``phi`` shape, and the maximal relative ``phi`` difference against the matched
  original ``QSLpw`` unit (bitwise identical, or close but not bitwise within
  :data:`PHI_CLOSE_RTOL` with the number reported -- float64 on another
  accelerator is not assumed bitwise equal -- or differs), and the start
  objective's relative difference to the original unit's. Each bounded unit's
  own target is its recorded ``payload.qsl.phi``: its convergence refers to that;
* ``QSLrelpw``: no fitted pilot, zero pilot optimiser evaluations, and a
  separate receipt for the training forward and its normalized weights hash;
* per bounded start (unchanged unit records): termination, the strict-window
  objective change and movement test, the natural and scaled projected and the
  raw gradient norms, ``D_fn`` to the group's best, the original (S1-S5) and
  amended (A1c, amendment 8) physical flags, V3/V4; cost kept apart: pilot fit
  evaluations, metric evaluations, fit evaluations;
* per group (one bounded metric): objective spread, maximal ``D_fn``, A1/A1c
  counts over the bounded starts present (not the pre-registered 4-start,
  two-optimiser A1, nor A3), the lowest-objective endpoint's V3/V4 against the
  reference and its held-out ``D_fn`` to it;
* with both November cases, A4 at one named endpoint pair for both gates: the
  prespecified r0 pair when both r0 units have an amendment-20 curvature unit
  (``--curvature``) matching EXACTLY (``source.raw_sha256`` = the bounded unit
  file's sha256, ``endpoint.x_sha256`` = sha256 of its reduced natural vector),
  else the lowest-objective endpoints with the law gate missing. Visible mean
  profile: ``lr_fit._a4_profile``. Shared laws (:data:`SHARED_LAWS`): ``|d| /
  hypot(se_sandwich)`` <= 3 only where both are certified, finite, positive and
  not at a bound (an active bound has no two-sided se); otherwise missing.

Stationarity is read only from the units' own convergence records; nothing here
re-evaluates the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lr_fit as LF  # noqa: E402

ROOT = LF.ROOT
#: Bounded targets: default unit directory and objective.
PARITY_ARM = "QSLrelpwParity"
INCUMBENT_ARM = "QSLrelpw"
TARGETS = {
    "QSLpw": ("profiled", "QSL: level weights from the fixed O0p r0 pilot dispersion"),
    "O1pw": (
        "profiled-o1pw",
        "counted Whittle (O1 kappa weights): every level weight 1; no pilot",
    ),
    INCUMBENT_ARM: (
        "profiled-relative",
        "empirical shape–level: normalized relative dispersions from one training forward "
        "at the unfitted O0p start; zero pilot optimiser evaluations",
    ),
    PARITY_ARM: (
        "profiled-relative-parity",
        "QSL: normalized dispersions from the unfitted O0p start, holding different "
        "widths for blade and non-blade orders; zero pilot optimiser evaluations",
    ),
}
RELATIVE_ARMS = (INCUMBENT_ARM, PARITY_ARM)
PILOT = "{case}__O0p__lbfgs__r0"
ORIGINAL_UNIT = "{case}__QSLpw__lbfgs__r{restart}"
#: Shared (non-held) laws of the pinned bounded targets with an amendment-20 SE.
SHARED_LAWS = ("log_sigma_nu",)
#: Largest relative ``phi`` difference labelled "close" (reported, never "identical").
PHI_CLOSE_RTOL = 1e-6
EXPECT_CASES = ("md2", "nov18", "d3hover")
EXPECT_RESTARTS = (0, 1)
SCREEN_CASES = (*EXPECT_CASES, "nov22")


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _rows(raw: Path, pattern: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(raw.glob(pattern))]


def _bounded_pattern(case: str, arm: str) -> str:
    """Every L-BFGS-B variant of ``arm`` (``lbfgsb``, ``lbfgsb-matched``, ``lbfgsb-h128``);
    each optimiser label is reduced as its own group, never as extra starts."""
    return f"{case}__{arm}__lbfgsb*__r*.json"


def _bounded_rows(raw: Path, case: str, arm: str) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(raw.glob(_bounded_pattern(case, arm))):
        row = json.loads(p.read_text())
        uid = f"{row['case']}__{row['arm']}__{row['optimiser']}__r{row['restart']}"
        if (row["case"], row["arm"], row["uid"]) != (case, arm, p.stem) or uid != p.stem:
            raise ValueError(f"{p}: bounded receipt does not match its case, target and UID")
        rows.append(row)
    return rows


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


def _relative_weights(row: dict[str, Any]) -> dict[str, Any]:
    """Report one cached start-forward receipt, not a fitted-pilot comparison."""

    qsl = (row.get("payload") or {}).get("qsl") or {}
    source = row.get("qsl_source") or {}
    metric = row.get("metric") or {}
    fields = (
        "weights_sha256",
        "training_forward_s",
        "weight_source",
        "pilot_optimizer_evaluations",
    )
    digest = qsl.get("weights_sha256")
    seconds = qsl.get("training_forward_s")
    metric_digest = metric.get("weights_sha256")
    if metric_digest is None or any(p.get(k) is None for p in (qsl, source) for k in fields):
        check = "missing weight receipt fields"
    elif (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or metric_digest != digest
        or any(qsl[k] != source[k] for k in fields)
        or qsl["weight_source"] != "normalized_start"
        or qsl["pilot_optimizer_evaluations"] != 0
        or qsl.get("fit_split") != "fit"
        or qsl.get("fit_case") != row["case"]
        or any(
            p.get(k) is not None
            for p in (qsl, source)
            for k in ("pilot_unit", "pilot_payload_sha256")
        )
        or not isinstance(seconds, int | float)
        or not math.isfinite(seconds)
        or seconds < 0
    ):
        check = "inconsistent normalized-start receipt"
    else:
        check = "recorded (matching receipt hashes)"
    return dict(
        check=check,
        weight_source=qsl.get("weight_source"),
        weights_sha256=digest,
        source_weights_sha256=source.get("weights_sha256"),
        metric_weights_sha256=metric_digest,
        training_forward_s=seconds,
        training_record_reused=source.get("training_record_reused"),
        pilot_optimizer_evaluations=qsl.get("pilot_optimizer_evaluations"),
        fit_split=qsl.get("fit_split"),
        fit_data_sha256=qsl.get("fit_data_sha256"),
        start_sha256=qsl.get("start_sha256"),
    )


def _case(
    case: str, arm: str, bounded_dir: Path, fits_dir: Path, restarts: tuple[int, ...]
) -> dict[str, Any]:
    bounded = _bounded_rows(bounded_dir / "raw", case, arm)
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
        pilot=_pilot(case, fits, bounded)
        if arm == "QSLpw"
        else dict(uid=None, check="n/a (no fitted pilot)", evaluations=0),
        groups={},
    )
    by_uid = {r["uid"]: r for r in bounded}
    originals = {r["uid"]: r for r in fits if r["arm"] == "QSLpw"}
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
                    arm=r["arm"],
                    score=r.get("score"),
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
                    )
                    if arm == "QSLpw"
                    else dict(check="n/a (no fitted-pilot comparison)"),
                    **({"relative_weights": _relative_weights(r)} if arm in RELATIVE_ARMS else {}),
                    **(
                        dict(
                            convergence=cv,
                            held_width=r.get("held_width"),
                            has_heldout_spectrum="heldout" in spectra.get(x["uid"], {}),
                        )
                        if arm == PARITY_ARM
                        else {}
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


def _x_sha256(row: dict[str, Any], order: list[Any]) -> str:
    """sha256 of the float64 bytes of the unit's reduced natural vector in ``order``."""
    import numpy as np

    nat = row["payload"]["profiled"]["natural"]
    names = [o if isinstance(o, str) else o[0] for o in order]
    x = np.concatenate([np.asarray(nat[n], dtype=np.float64).ravel() for n in names])
    return hashlib.sha256(x.tobytes()).hexdigest()


def _curvature(curv: Path | None, bounded_dir: Path, uid: str) -> tuple[dict[str, Any] | None, str]:
    """The amendment-20 curvature unit of ``uid`` if it matches the A4 input exactly."""
    if curv is None:
        return None, "no curvature input"
    p = curv / "raw" / f"{uid}.json"
    if not p.is_file():
        return None, f"no curvature unit for {uid}"
    rec = json.loads(p.read_text())
    src = bounded_dir / "raw" / f"{uid}.json"
    if (rec.get("source") or {}).get("raw_sha256") != _sha(src):
        return None, f"{uid}: curvature source.raw_sha256 differs from the A4 input"
    ep = rec.get("endpoint") or {}
    order = ep.get("reduced_order") or []
    if not order or ep.get("x_sha256") != _x_sha256(json.loads(src.read_text()), order):
        return None, f"{uid}: curvature endpoint.x_sha256 differs from the A4 input"
    return rec, "exact match"


def _curv_laws(c18: dict[str, Any], c22: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Shared laws from two exactly matched curvature units (certified, finite,
    positive sandwich SEs off the bounds) or missing with the reason."""
    import math

    res = {}
    for law in SHARED_LAWS:
        why, vals = [], {}
        for c, cv in (("nov18", c18), ("nov22", c22)):
            d = cv.get(law) or {}
            se = d.get("se_sandwich")
            bound = d.get("bound")
            if not d:
                why.append(f"{c}: no {law}")
            elif not (d.get("certified") and (cv.get("sandwich") or {}).get("certified")):
                why.append(f"{c}: sandwich not certified")
            elif bound in ("lower", "upper"):
                why.append(f"{c}: at bound {bound} (no two-sided se)")
            elif bound != "free":
                why.append(f"{c}: unknown or missing bound status {bound!r}")
            elif se is None or not math.isfinite(se) or se <= 0:
                why.append(f"{c}: no finite sandwich se")
            else:
                vals[c] = (float(d["estimate"]), float(se))
        if why:
            res[law] = dict(check="missing (" + "; ".join(why) + ")")
            continue
        (a, sa), (b, sb) = vals["nov18"], vals["nov22"]
        z = abs(b - a) / math.hypot(sa, sb)
        res[law] = dict(nov18=a, nov22=b, se18=sa, se22=sb, z=z,
                        check="pass" if z <= LF.A4_LAW_Z else "fail")  # fmt: skip
    return res


def _a4(cases: dict[str, Any], bounded_dir: Path, curv: Path | None) -> list[dict[str, Any]]:
    if not all(cases.get(c, {}).get("status") == "present" for c in ("nov18", "nov22")):
        return []
    res = []
    for opt in sorted(set(cases["nov18"]["groups"]) & set(cases["nov22"]["groups"])):
        groups = {c: cases[c]["groups"][opt] for c in ("nov18", "nov22")}
        r0 = {
            c: next((s["uid"] for s in g["starts"] if s["restart"] == 0), None)
            for c, g in groups.items()
        }
        recs, reasons = {}, []
        for c, uid in r0.items():
            if uid is None:
                reasons.append(f"{c}: no r0 start")
                continue
            rec, why = _curvature(curv, bounded_dir, uid)
            if rec is None:
                reasons.append(why)
            else:
                recs[c] = rec
        if len(recs) == 2:
            ends = {c: u for c, u in r0.items() if u is not None}
            policy = "prespecified r0 pair (exactly matched amendment-20 curvature)"
            laws = _curv_laws(recs["nov18"], recs["nov22"])
        else:
            ends = {c: g["selected"]["uid"] for c, g in groups.items()}
            policy = "lowest-objective endpoints (" + "; ".join(reasons) + ")"
            laws = {k: dict(check="missing (no exactly matched curvature at both r0 endpoints)")
                    for k in SHARED_LAWS}  # fmt: skip
        rows = {
            c: json.loads((bounded_dir / "raw" / f"{u}.json").read_text()) for c, u in ends.items()
        }
        prof = LF._a4_profile(rows["nov18"], rows["nov22"])
        checks = [prof["check"]] + [d["check"] for d in laws.values()]
        overall = (
            "fail"
            if "fail" in checks
            else "incomplete"
            if any(ch.startswith("missing") for ch in checks)
            else "pass"
        )
        res.append(dict(optimiser=opt, endpoints=ends, policy=policy, visible_profile=prof,
                        laws=laws, overall=overall))  # fmt: skip
    return res


def _parity_r0(root: Path, case: str, arm: str) -> tuple[dict[str, Any] | None, str]:
    uid = f"{case}__{arm}__lbfgsb__r0"
    path = root / "raw" / f"{uid}.json"
    if not path.is_file():
        return None, f"missing {path}"
    try:
        row = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return None, f"cannot read {path}: {exc}"
    if not isinstance(row, dict) or tuple(
        row.get(k) for k in ("uid", "case", "arm", "optimiser", "restart")
    ) != (uid, case, arm, "lbfgsb", 0):
        return None, f"mismatched identity in {path}"
    return row, ""


def _parity_pair(
    new: dict[str, Any], old: dict[str, Any], bounded: Path, incumbent: Path
) -> dict[str, Any]:
    """Identity-certified r0 diagnostics, without comparing objectives or solver scaling."""
    import numpy as np

    from experiments.noise_model import v4_priors as V4

    qa, qb = _relative_weights(new), _relative_weights(old)
    keys = ("weights_sha256", "fit_data_sha256", "start_sha256")
    bad = [
        k
        for k in keys
        if not isinstance(qa[k], str)
        or len(qa[k]) != 64
        or qa[k] != qb[k]
        or any(c not in "0123456789abcdef" for c in qa[k])
    ]
    if any(q["check"] != "recorded (matching receipt hashes)" for q in (qa, qb)):
        bad.append("normalized-start receipt")
    out: dict[str, Any] = dict(
        candidate=new["uid"], incumbent=old["uid"],
        digests={k: dict(candidate=qa[k], incumbent=qb[k]) for k in keys},
        check=f"unscored (missing or mismatched {', '.join(bad)})" if bad else "match",
        d_fn_heldout_db=None,
    )  # fmt: skip
    if bad:
        return out
    try:
        a, b = new["payload"], old["payload"]
        blades, n = a["blades"], a["pool"]["k_max"]
        if blades != b["blades"] or n != b["pool"]["k_max"] or blades < 1:
            raise ValueError("paired blade count or order support differs")
        params = []
        for p in (a, b):
            ped = p["params"]["pedestal"]
            if ped["width_phase_hz"] != p["held_width"]["width_phase_hz"]:
                raise ValueError("held width receipt and actual width differ")
            params.append(np.asarray([
                p["hierarchy"]["pbar_aero_db"], p["profiled"]["natural"]["ln_sigma2_phase"],
                ped["sigma2_phase"], ped["width_phase_hz"],
            ], dtype=np.float64))  # fmt: skip
        if any(x.shape != (4, n) or not np.isfinite(x).all() for x in params):
            raise ValueError("incomplete or nonfinite per-order values")
        orders = np.arange(1, n + 1)
        mask = orders % blades == 0
        pa, la, sa, wa = params[0]
        pb, lb, sb, wb = params[1]
        out["blades"] = blades
        out["order_changes"] = {
            group: dict(
                orders=orders[keep].tolist(),
                delta_pbar_a_db=(pa - pb)[keep].tolist(),
                delta_ln_sigma2_phase=(la - lb)[keep].tolist(),
                candidate_widths_hz=np.unique(wa[keep]).tolist(),
                incumbent_widths_hz=np.unique(wb[keep]).tolist(),
                sigma2_phi_cap_hits=dict(
                    candidate=int(np.sum(sa[keep] >= 0.99 * V4.PHASE_SIGMA2_MAX)),
                    incumbent=int(np.sum(sb[keep] >= 0.99 * V4.PHASE_SIGMA2_MAX)),
                ),
                W_phi_cap_hits=dict(
                    candidate=int(np.sum(wa[keep] >= 0.99 * V4.W_MAX_HZ)),
                    incumbent=int(np.sum(wb[keep] >= 0.99 * V4.W_MAX_HZ)),
                ),
            )
            for group, keep in (("blade", mask), ("nonblade", ~mask))
        }
    except (KeyError, ValueError) as exc:
        out["order_changes_check"] = f"unscored ({exc})"
    paths = [root / "spectra" / f"{r['uid']}.npz" for root, r in ((bounded, new), (incumbent, old))]
    try:
        with np.load(paths[0]) as a, np.load(paths[1]) as b:
            sa, sb = a["heldout_db"], b["heldout_db"]
            if (
                not sa.size
                or sa.shape != sb.shape
                or not np.array_equal(a["freqs_hz"], b["freqs_hz"])
                or not (np.isfinite(sa).all() and np.isfinite(sb).all())
            ):
                raise ValueError("paired held-out spectra differ in support or are nonfinite")
            out["d_fn_heldout_db"] = float(np.sqrt(np.mean((sa.astype(np.float64) - sb) ** 2)))
    except (OSError, KeyError, ValueError) as exc:
        out["spectra_check"] = f"unscored ({exc})"
    return out


def _parity_screen(cases: dict[str, Any], bounded: Path, incumbent: Path) -> dict[str, Any]:
    import numpy as np

    pairs, ends, baselines = {}, {}, {}
    unavailable, failures = [], []
    for case in SCREEN_CASES:
        new, why_new = _parity_r0(bounded, case, PARITY_ARM)
        old, why_old = _parity_r0(incumbent, case, INCUMBENT_ARM)
        if new is not None:
            ends[case] = new
        pair: dict[str, Any] = (
            _parity_pair(new, old, bounded, incumbent)
            if new is not None and old is not None
            else dict(check=f"unscored ({why_new or why_old})", d_fn_heldout_db=None)
        )
        pairs[case] = pair
        if pair["check"] == "match":
            baselines[case] = old
        if (
            pair["check"] != "match"
            or pair["d_fn_heldout_db"] is None
            or "order_changes" not in pair
        ):
            unavailable.append(f"{case}: paired r0 diagnostics")
        c = cases.get(case, {})
        starts = c.get("groups", {}).get("lbfgsb", {}).get("starts", [])
        s = next((s for s in starts if new is not None and s["uid"] == new["uid"]), None)
        if s is None or new is None:
            unavailable.append(f"{case}: r0 or best O0 missing")
            continue
        # A1c for the single-start screen, not agreement with a later perturbation.
        fo = new["readouts"]["fit_orders"]
        vis = LF._visible(fo["exp"], fo["floor"], new["payload"]["pool"]["k_max"])
        self_dfn = 0.0 if s["has_heldout_spectrum"] else None
        senses = dict(sense=LF._sense(new, vis), d_fn_db=self_dfn)
        pair["screen"] = gate = dict(
            uid=new["uid"],
            strict=(new.get("convergence") or {}).get("converged"),
            d_fn_to_r0_db=self_dfn,
            a1c_failures=LF._a1c_failures(senses),
            o0_reference=c["reference"]["uid"],
        )
        if gate["strict"] is None:
            unavailable.append(f"{case}: strict stationarity record missing")
        elif gate["strict"] is not True:
            failures.append(f"{case}: strict stationarity")
        if gate["a1c_failures"]:
            failures.append(f"{case}: A1c")
        for v in ("v3", "v4"):
            ref = c["reference"][v]
            d = None if s[v] is None or ref is None else s[v] - ref
            gate[f"d_{v}_db"] = d
            gate[f"a2_{v}"] = (
                "unscored"
                if d is None or not math.isfinite(d)
                else ("pass" if d <= LF.A2_MARGIN_DB else "fail")
            )
            if gate[f"a2_{v}"] != "pass":
                (failures if gate[f"a2_{v}"] == "fail" else unavailable).append(f"{case}: A2 {v}")

    nov = ("nov18", "nov22")
    missing: dict[str, Any] = dict(
        check="unscored (missing or mismatched November r0 pair)",
        n_orders=0,
        orders=[],
        rms_db=None,
    )
    native = LF._a4_profile(*(ends[c] for c in nov)) if all(c in ends for c in nov) else missing
    fixed = missing
    if all(c in baselines and "order_changes" in pairs[c] for c in nov):
        base = LF._a4_profile(*(baselines[c] for c in nov))
        ks = np.asarray(base["orders"], dtype=int)
        ps = [np.asarray(ends[c]["payload"]["hierarchy"]["pbar_aero_db"]) for c in nov]
        fixed = dict(base, incumbent_rms_db=base["rms_db"], rms_db=None,
                     check="unscored (empty or unavailable incumbent order scope)")  # fmt: skip
        if ks.size and min(p.size for p in ps) >= ks[-1]:
            d = ps[1][ks - 1] - ps[0][ks - 1]
            if np.isfinite(d).all():
                rms = float(np.sqrt(np.mean(d**2)))
                fixed.update(rms_db=rms, nov22_minus_nov18_db=d.tolist(),
                             check="pass" if rms <= LF.A4_PROFILE_DB else "fail")  # fmt: skip
    for label, result in (("native", native), ("incumbent common orders", fixed)):
        if (
            not result["n_orders"]
            or result["rms_db"] is None
            or not math.isfinite(result["rms_db"])
        ):
            unavailable.append(f"A4 profile: {label}")
        elif result["check"] != "pass":
            failures.append(f"A4 profile: {label}")
    return dict(
        incumbent=str(incumbent), pairs=pairs, a2_margin_db=LF.A2_MARGIN_DB,
        a4_threshold_db=LF.A4_PROFILE_DB, native_profile=native, fixed_profile=fixed,
        a4_endpoints={c: ends[c]["uid"] for c in nov if c in ends},
        a4_incumbent_endpoints={c: baselines[c]["uid"] for c in nov if c in baselines},
        promotion="unscored" if unavailable else "do not promote" if failures else "promote",
        unavailable=unavailable, failures=failures,
    )  # fmt: skip


def _md(v: dict[str, Any]) -> str:
    f = LF._f
    lines = [
        f"# Bounded solver (L-BFGS-B, {v['arm']}): reduction against the original fits",
        "",
        f"Target `{v['arm']}`: {v['objective']}. Bounded units `{v['bounded']}`, original fits "
        f"`{v['fits']}`. A1/A1c here count the bounded starts present only (not the "
        "pre-registered 4-start, two-optimiser A1; no A3). Stationarity is the units' own "
        "strict-window record. Missing data is reported missing.",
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
        "(A1c) failures, fitted-pilot phi comparison (QSLpw only), and pilot optimiser / "
        "metric / fit evaluations.",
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
    if v["arm"] in RELATIVE_ARMS:
        lines += [
            "",
            "Normalized weights: one training forward at the unfitted O0p start per weight "
            "record, zero pilot optimiser evaluations. Reused records do not repeat the forward. "
            "The fingerprint identifies the frozen class weights, not cross-device equality.",
            "",
            "| uid | weights sha256 | training forward (s) | reused | receipt |",
            "|---|---|--:|---|---|",
        ]
        for c in v["cases"].values():
            for g in c.get("groups", {}).values():
                for s in g["starts"]:
                    w = s["relative_weights"]
                    reused = w["training_record_reused"]
                    lines.append(
                        f"| {s['uid']} | {w['weights_sha256'] or '-'} | "
                        f"{w['training_forward_s'] if w['training_forward_s'] is not None else '-'} | "
                        f"{'unknown' if reused is None else 'yes' if reused else 'no'} | {w['check']} |"
                    )
    if (screen := v.get("parity_screen")) is not None:
        lines += [
            "",
            f"### Amendment 33 r0 screen: {screen['promotion']}",
            "",
            "Pairing requires identical normalized-start weight, O0p-start and training-data "
            "digests to the original QSLrelpw r0. The candidate has its own diagonal metric.",
            "",
            "| Case | Pair | Held-out D_fn vs incumbent (dB) | A2 V3 / V4 |",
            "|---|---|--:|---|",
        ]
        for case, p in screen["pairs"].items():
            gate = p.get("screen", {})
            notes = "; ".join(
                p[k] for k in ("check", "spectra_check", "order_changes_check") if k in p
            )
            lines.append(
                f"| {case} | {notes} | {f(p['d_fn_heldout_db'], '.4f')} | "
                f"{gate.get('a2_v3', 'unscored')} / {gate.get('a2_v4', 'unscored')} |"
            )
        for label, k in (
            ("native", "native_profile"),
            ("incumbent common orders", "fixed_profile"),
        ):
            p = screen[k]
            ref = (
                f"; original r0 RMS {f(p['incumbent_rms_db'], '.3f')} dB"
                if "incumbent_rms_db" in p
                else ""
            )
            lines.append(f"- November A4 profile ({label}): {f(p['rms_db'], '.3f')} dB over "
                         f"{p['n_orders']} orders, {p['check']}{ref}.")  # fmt: skip
        lines += [
            f"A2 requires each held-out loss delta ≤ {screen['a2_margin_db']:.2f} dB; "
            f"both nonempty November scopes must have RMS ≤ {screen['a4_threshold_db']:g} dB.",
            "",
            "Order IDs, per-order changes in pbar and ln phase variance, and cap counts by "
            "blade group are in JSON. This is a profile screen, not a shaft-law certificate.",
        ]
        for k in ("failures", "unavailable"):
            if screen[k]:
                lines.append(f"- {k.capitalize()}: {', '.join(screen[k])}")
    if v["a4"]:
        lines += ["", "A4 (nov22 vs nov18), one endpoint pair for the profile and law gates:", ""]
        for x in v["a4"]:
            p = x["visible_profile"]
            laws = ", ".join(
                f"{k} z {f(d['z'], '.2f')} {d['check']}" if "z" in d else f"{k} {d['check']}"
                for k, d in x["laws"].items()
            )
            lines.append(
                f"- {x['optimiser']}: {x['endpoints']['nov18']} vs {x['endpoints']['nov22']} "
                f"[{x['policy']}]: visible profile rms {f(p['rms_db'], '.2f')} dB over "
                f"{p['n_orders']} orders, {p['check']}; laws {laws}; A4 {x['overall']}"
            )
    pilots = [(k, c["pilot"]) for k, c in v["cases"].items() if c["status"] == "present"]
    if v["arm"] == "QSLpw" and pilots:
        lines += ["", "Pilots (fixed O0p L-BFGS r0):", ""]
        lines += [f"- {k}: {p['uid']} actual {p.get('actual_sha256')} recorded {p.get('recorded_sha256')} -> {p['check']}"
                  for k, p in pilots]  # fmt: skip
    elif pilots:
        lines += ["", f"No pilot: {v['arm']} reads no pilot (pilot cost 0, no phi comparison)."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--arm", choices=sorted(TARGETS), default="QSLpw", help="bounded target")
    ap.add_argument("--bounded", default=None, help="default: the target's directory")
    ap.add_argument("--fits", default=str(ROOT / "fits"))
    ap.add_argument("--out", default=None, help="default: the target's verdict directory")
    ap.add_argument(
        "--curvature", default=None, help="amendment-20 curvature units (raw/<uid>.json)"
    )
    ap.add_argument("--expect", nargs="*", help="cases expected (default: target's screening grid)")
    ap.add_argument(
        "--restarts", nargs="*", type=int, help="expected starts (default: target's screening grid)"
    )
    args = ap.parse_args(argv)
    prefix, objective = TARGETS[args.arm]
    bounded = Path(args.bounded) if args.bounded else ROOT / prefix
    out = Path(args.out) if args.out else ROOT / f"{prefix}-verdict"
    parity = args.arm == PARITY_ARM
    relative = args.arm in RELATIVE_ARMS
    expected = args.expect
    if expected is None:
        expected = SCREEN_CASES if relative else EXPECT_CASES
    restarts = args.restarts
    if restarts is None:
        restarts = (0,) if relative else EXPECT_RESTARTS
    if parity and (set(expected) != set(SCREEN_CASES) or tuple(restarts) != (0,)):
        ap.error(f"--arm {PARITY_ARM} screens exactly {', '.join(SCREEN_CASES)} at r0")
    fits = Path(args.fits)
    curv = Path(args.curvature) if args.curvature else None
    present = {
        p.name.split("__")[0] for p in (bounded / "raw").glob(_bounded_pattern("*", args.arm))
    }
    cases = {
        c: _case(c, args.arm, bounded, fits, tuple(restarts))
        for c in sorted(present | set(expected))
    }
    v = dict(arm=args.arm, objective=objective, bounded=str(bounded), fits=str(fits),
             curvature=str(curv) if curv else None,
             expected=dict(cases=expected, restarts=restarts),
             cases=cases, a4=[] if parity else _a4(cases, bounded, curv))  # fmt: skip
    if parity:
        v["parity_screen"] = _parity_screen(cases, bounded, ROOT / TARGETS[INCUMBENT_ARM][0])
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(LF._finite(v), indent=1))
    (out / "summary.md").write_text(_md(v))
    print(
        f"wrote {out}/summary.json and summary.md ({', '.join(f'{k}: {c["status"]}' for k, c in cases.items())})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
