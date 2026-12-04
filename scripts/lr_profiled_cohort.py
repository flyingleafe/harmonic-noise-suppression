#!/usr/bin/env python
"""Likelihood revision -- one isolated bounded ``QSLpw`` cohort of a case in ONE
Python process (``lr_profiled.py fit``, diagonal metric, unchanged).

The md2 restart-0 reference start is not bitwise reproducible across jobs (a
separate r1 job refused the cached metric on ``x_ref_sha256``), so a cohort keeps
the physical case (``lr_fit._case``, cached) and its metric in one process: r0 and
r1 first; r2 and r3 only through the promotion gate below, in the same process.

    python scripts/lr_profiled_cohort.py --case md2 \\
        --out results/likelihood_revision/profiled-cohort-md2 \\
        --pilot-sha 54c13887bd33b25ebdcdaa3eff7c398e97e3ed38e46ba408cf9a44de0068d167 \\
        --reference md2__O0__lbfgs__r2 --previous results/likelihood_revision/profiled \\
        --device cuda --deadline-min 75 --push

Before any fit: ``--out`` holds no unit or metric (never overwritten); the pilot
``<case>__O0p__lbfgs__r0`` under ``--fits`` has exactly ``--pilot-sha``
(``twin.payload_sha256``); the reference ``--reference`` (an ``O0`` unit) and its
spectra exist (file sha256 recorded). Promotion gate after r0/r1 (both starts):
stored ``converged``; per-start A1c (amendment 8, incl. ``D_fn`` to the pair's
best) empty; held-out V3 and V4 each within ``lr_fit.A2_MARGIN_DB`` of the
reference -- read with ``lr_profiled_summary._case`` against ``--fits``, whose only
``O0`` unit must be the reference. Failing: the cohort ends at r0/r1 and records
which check failed. ``--previous``: the earlier r0 unit of another process is
compared with the new r0 (receipts, ``phi``, natural values, floor controls,
array response, spectra, objectives) and never pooled with it. Writes
``<out>/cohort.json``; ``--push`` publishes it and each unit's own files.

``--arm QSLrelpw`` (amendment 26) instead runs only r0 first. r1 is promoted
only if r0 satisfies the same numerical and physical checks and both A2
margins. The physical checks exclude self-``D_fn``, which is not evidence of
restart agreement. The ``--fits`` reference is used only to assess r0, not to
fit or compute weights. No pilot file or previous endpoint is used. Outputs
default to ``profiled-relative`` with a per-case ``cohort/<case>.json`` gate
receipt, so jobs for different cases do not share unit or metric paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lr_profiled as LP  # noqa: E402
import lr_profiled_summary as PS  # noqa: E402

LF = LP.LF
FIRST, PROMOTED = (0, 1), (2, 3)
#: The cohort's target: diagonal bounded QSLpw (``lr_profiled.py`` defaults).
ARM, OPTIMISER = "QSLpw", "lbfgsb"
RELATIVE_ARM = "QSLrelpw"


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _leaves(v: Any) -> list[float]:
    """Every numeric leaf of a JSON value, depth first (``None`` as NaN)."""
    if isinstance(v, dict):
        return [x for k in sorted(v) for x in _leaves(v[k])]
    if isinstance(v, list):
        return [x for e in v for x in _leaves(e)]
    if isinstance(v, bool | str):
        return []
    return [float("nan") if v is None else float(v)]


def _max_abs(a: Any, b: Any) -> dict[str, Any]:
    import numpy as np

    x, y = np.asarray(_leaves(a)), np.asarray(_leaves(b))
    if x.shape != y.shape:
        return dict(check="shape differs", shapes=[list(x.shape), list(y.shape)])
    finite = np.isfinite(x) & np.isfinite(y)
    d = float(np.max(np.abs(x[finite] - y[finite]))) if finite.any() else None
    return dict(check="equal" if a == b else "differs", max_abs=d, n=int(x.size))


def compare_r0(new: Path, old: Path, uid: str) -> dict[str, Any]:
    """The new r0 unit against the earlier one (another process): receipts and
    targets, natural values, controls, gains, spectra, objectives."""
    import numpy as np

    pn, po = new / "raw" / f"{uid}.json", old / "raw" / f"{uid}.json"
    if not pn.is_file() or not po.is_file():
        return dict(check="missing", new=pn.is_file(), previous=po.is_file())
    a, b = json.loads(pn.read_text()), json.loads(po.read_text())
    pa, pb = a["payload"], b["payload"]
    phi_a, phi_b = np.asarray(pa["qsl"]["phi"]), np.asarray(pb["qsl"]["phi"])
    out: dict[str, Any] = dict(
        new=dict(file_sha256=_sha(pn), git=a.get("git"), device=a.get("device_name")),
        previous=dict(file_sha256=_sha(po), git=b.get("git"), device=b.get("device_name")),
        pooled=False,
        receipts={
            k: dict(new=f(a), previous=f(b), same=f(a) == f(b))
            for k, f in (
                ("raw_start_sha256", lambda r: r["start"]["raw_start_sha256"]),
                ("metric_x_ref_sha256", lambda r: r["metric"]["x_ref_sha256"]),
                ("metric_fingerprint", lambda r: r["metric"].get("fingerprint")),
                ("pilot_payload_sha256", lambda r: r["qsl_source"]["pilot_payload_sha256"]),
                ("termination", lambda r: r["termination"]),
                ("iterations", lambda r: r["iterations"]),
                ("converged", lambda r: r["converged"]),
            )
        },
        phi_max_rel=float(np.max(np.abs(phi_a - phi_b) / np.abs(phi_b)))
        if phi_a.shape == phi_b.shape
        else None,
        start_objective=dict(
            new=a["start_objective"],
            previous=b["start_objective"],
            rel_diff=abs(a["start_objective"] - b["start_objective"]) / abs(b["start_objective"]),
        ),  # fmt: skip
        final_objective=dict(
            new=a["final_objective"],
            previous=b["final_objective"],
            delta_nats=a["final_objective"] - b["final_objective"],
        ),  # fmt: skip
        natural={
            k: _max_abs(pa["profiled"]["natural"][k], pb["profiled"]["natural"][k])
            for k in pa["profiled"]["natural"]
        },
        floor_ctrl_db=_max_abs(pa["params"]["floor"]["ctrl_db"], pb["params"]["floor"]["ctrl_db"]),
        array_response=_max_abs(
            pa["params"]["mic_response"]["array_response"],
            pb["params"]["mic_response"]["array_response"],
        ),  # fmt: skip
        geometry_gain_db=_max_abs(
            pa["params"]["mic_response"]["geometry_db"], pb["params"]["mic_response"]["geometry_db"]
        ),  # fmt: skip
    )
    spec = {}
    sa, sb = new / "spectra" / f"{uid}.npz", old / "spectra" / f"{uid}.npz"
    if sa.is_file() and sb.is_file():
        with np.load(sa) as za, np.load(sb) as zb:
            for k in ("heldout_db", "fit_db"):
                x, y = np.asarray(za[k], np.float64), np.asarray(zb[k], np.float64)
                spec[k] = (dict(max_abs_db=float(np.max(np.abs(x - y))),
                                bitwise=bool(np.array_equal(x, y)))
                           if x.shape == y.shape else dict(check="shape differs"))  # fmt: skip
    out["spectra_drift"] = spec or dict(check="missing")
    same = (
        all(v["same"] for v in out["receipts"].values())
        and out["final_objective"]["delta_nats"] == 0.0
        and out["phi_max_rel"] == 0.0
        and all(v["check"] == "equal" for v in out["natural"].values())
        and all(
            out[k]["check"] == "equal"
            for k in ("floor_ctrl_db", "array_response", "geometry_gain_db")
        )
        and bool(spec)
        and all(v.get("bitwise") for v in spec.values())
    )
    out["verdict"] = (
        "compared receipts, values and spectra agree exactly"
        if same
        else "compared receipts, values or spectra differ or are unavailable"
    )
    return out


def gate(case: str, out: Path, fits: Path, reference: str, *, arm: str = ARM) -> dict[str, Any]:
    """The promotion gate for this arm (module notes)."""
    relative = arm == RELATIVE_ARM
    first = (0,) if relative else FIRST
    c = PS._case(case, arm, out, fits, first)
    if c.get("status") != "present":
        return dict(passed=False, failed=[f"reduction: {c.get('status')}"])
    ref = c["reference"]
    if ref["uid"] != reference:
        return dict(passed=False, failed=[f"reference: lowest O0 in --fits is {ref['uid']}, "
                                          f"not {reference}"])  # fmt: skip
    g = c["groups"].get(OPTIMISER)
    starts = {s["restart"]: s for s in (g or {}).get("starts", [])}
    failed, per = [], {}
    for r in first:
        s = starts.get(r)
        if s is None:
            failed.append(f"r{r}: missing unit")
            continue
        bad_physics = s["a1c_failures"]
        if relative:
            bad_physics = [f for f in bad_physics if f not in ("D_fn", "D_fn n/a")]
        chk: dict[str, Any] = dict(
            converged=bool(s["converged"]),
            **({"physical_failures": bad_physics} if relative
               else dict(a1c_failures=bad_physics, d_fn_to_best_db=s["d_fn_to_best_db"])),
        )  # fmt: skip
        for v in ("v3", "v4"):
            d = None if s[v] is None or ref[v] is None else s[v] - ref[v]
            chk[f"d_{v}_db"] = d
            chk[f"a2_{v}"] = d is not None and d <= LF.A2_MARGIN_DB
        per[f"r{r}"] = chk
        failed += [f"r{r}: not converged"] * (not chk["converged"])
        if bad_physics:
            label = "physical flags" if relative else "A1c"
            failed.append(f"r{r}: {label} {', '.join(bad_physics)}")
        failed += [f"r{r}: A2 {v}" for v in ("v3", "v4") if not chk[f"a2_{v}"]]
    return dict(
        passed=not failed,
        failed=failed,
        starts=per,
        reference=ref,
        a2_margin_db=LF.A2_MARGIN_DB,
        d_fn_tol_db=None if relative else LF.D_FN_TOL_DB,
        rule=(
            "r0: strict convergence and per-start physical flags (no self-D_fn gate), "
            "held-out V3 and V4 each within A2_MARGIN_DB of the reference"
            if relative
            else "both r0 and r1: stored converged, per-start A1c empty (D_fn to the pair's best "
            "included), held-out V3 and V4 each within A2_MARGIN_DB of the reference"
        ),
    )


def _push(paths: list[Path]) -> None:
    for path in paths:
        if path.is_file():
            r = subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(path)])
            if r.returncode:
                print(f"!! push {path} failed ({r.returncode})", flush=True)


def _fit(args: argparse.Namespace, restarts: tuple[int, ...]) -> int:
    argv = ["fit", "--arm", args.arm, "--metric", "diagonal", "--case", args.case,
            "--restarts", *map(str, restarts), "--out", args.out,
            "--device", args.device, "--threads", str(args.threads),
            "--deadline-min", str(args.deadline_min), "--jobs", "1"]  # fmt: skip
    if args.arm == ARM:
        argv.extend(("--fits", args.fits))
    return LP.main(argv + (["--push"] if args.push else []))


def main(argv: list[str] | None = None) -> int:
    from experiments.likelihood_revision.data import CASES
    from experiments.likelihood_revision.twin import payload_sha256

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--arm", choices=(ARM, RELATIVE_ARM), default=ARM)
    ap.add_argument("--case", choices=CASES, required=True)
    ap.add_argument("--out", help="fresh cohort root (default: profiled-relative for QSLrelpw)")
    ap.add_argument("--fits", default=str(LF.ROOT / "fits"), help="read-only assessment reference")
    ap.add_argument("--pilot-sha", help="required for QSLpw, not used by QSLrelpw")
    ap.add_argument("--reference", required=True, help="the case's best O0 unit id")
    ap.add_argument("--previous", default=None, help="earlier bounded root: r0 comparison")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--deadline-min", type=float, default=LP.DEADLINE_MIN)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args(argv)
    relative = args.arm == RELATIVE_ARM
    if relative:
        if args.pilot_sha is not None or args.previous is not None:
            ap.error("QSLrelpw takes neither --pilot-sha nor --previous")
        args.out = args.out or str(LP.OUTS[(RELATIVE_ARM, "diagonal")])
    elif args.out is None or args.pilot_sha is None:
        ap.error("QSLpw requires --out and --pilot-sha")
    out, fits = Path(args.out), Path(args.fits)
    dest = out / "cohort" / f"{args.case}.json" if relative else out / "cohort.json"
    protected = [fits, *(p for (a, _), p in LP.OUTS.items() if a != args.arm or not relative)]
    if args.previous:
        protected.append(Path(args.previous))
    if any(out.resolve().is_relative_to(p.resolve()) for p in protected):
        raise SystemExit(f"{out}: cohort must be separate from production fits and previous roots")
    prefix = f"{args.case}__{args.arm}__{OPTIMISER}__"
    if relative:
        if (dest.exists() or (out / "metric" / f"{args.case}.json").exists()
                or any((out / "raw").glob(f"{prefix}*"))
                or any((out / "spectra").glob(f"{prefix}*"))):  # fmt: skip
            raise SystemExit(f"{out}: not a fresh cohort for {args.case}")
    elif out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: not a fresh cohort root")
    first, promoted = ((0,), (1,)) if relative else (FIRST, PROMOTED)
    rec: dict[str, Any] = dict(
        case=args.case, arm=args.arm, out=str(out), git=LF._git(), started=time.time(),
        restarts_first=list(first), restarts_promoted=list(promoted),
    )  # fmt: skip

    def write(**kw: Any) -> None:
        rec.update(kw)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(LF._finite(rec), indent=1))
        if args.push:
            _push([dest])

    ref_json = fits / "raw" / f"{args.reference}.json"
    ref_npz = fits / "spectra" / f"{args.reference}.npz"
    pre = dict(
        reference=dict(
            unit=args.reference, file_sha256=_sha(ref_json), spectra_sha256=_sha(ref_npz)
        ),  # fmt: skip
    )
    bad = [m for m, ok in (("reference unit", ref_json.is_file()),
                           ("reference spectra", ref_npz.is_file())) if not ok]  # fmt: skip
    if not relative:
        pilot = fits / "raw" / f"{LP.PILOT.format(case=args.case)}.json"
        actual = (
            payload_sha256(json.loads(pilot.read_text())["payload"]) if pilot.is_file() else None
        )
        pre["pilot"] = dict(unit=pilot.stem, expected_sha256=args.pilot_sha, actual_sha256=actual)
        if actual != args.pilot_sha:
            bad.append("pilot sha")
    if ref_json.is_file():
        r = json.loads(ref_json.read_text())
        if (r["uid"], r["case"], r["arm"]) != (args.reference, args.case, "O0"):
            bad.append("reference unit identity (uid, case, arm) differs")
    if bad:
        write(preflight=dict(pre, failed=bad), status="aborted before any fit")
        return 2
    write(preflight=dict(pre, failed=[]), status="fitting r0" if relative else "fitting r0 r1")
    code = _fit(args, first)
    uid0 = LP.UIDS[(args.arm, "diagonal")].format(case=args.case, restart=0)
    try:
        comp = compare_r0(out, Path(args.previous), uid0) if args.previous else None
    except Exception as exc:  # noqa: BLE001 -- reported, the gate does not read it
        comp = dict(check=f"comparison error: {type(exc).__name__}: {exc}")
    try:
        g = gate(args.case, out, fits, args.reference, arm=args.arm)
    except Exception as exc:  # noqa: BLE001 -- the gate fails closed and says why
        g = dict(passed=False, failed=[f"gate error: {type(exc).__name__}: {exc}"])
    first_label = "r0" if relative else "r0/r1"
    next_label = "r1" if relative else "r2 r3"
    write(first_exit_code=code, r0_vs_previous=comp, gate=g,
          status=f"fitting {next_label} (gate passed)" if g["passed"]
          else f"ended at {first_label} (gate failed)")  # fmt: skip
    if g["passed"]:
        code = max(code, _fit(args, promoted))
    complete = "done (r0/r1)" if relative else "done (r0-r3)"
    write(exit_code=code, finished=time.time(), case_cache=str(LF._case.cache_info()),
          units=sorted(p.stem for p in (out / "raw").glob(f"{prefix}*.json")),
          errors=sorted(p.stem for p in (out / "raw").glob(f"{prefix}*.err")),
          status="fit errors" if code else complete if g["passed"]
          else f"done ({first_label}; gate failed)")  # fmt: skip
    return code


if __name__ == "__main__":
    raise SystemExit(main())
