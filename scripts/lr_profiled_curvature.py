"""Amendment 20: observed curvature and time-block sandwich at a passing bounded
``QSLpw`` endpoint (``docs/experiments/likelihood-revision.md``)::

    python scripts/lr_profiled_curvature.py --cases d3hover md2 --device cuda --push

Per case the selected source is ``<profiled>/raw/<case>__QSLpw__lbfgsb__r0.json``
(``scripts/lr_profiled.py``); it is replayed only when stored ``converged``:

* the case's training frames (``data.build_case(case, "fit")``), the STORED
  ``payload.qsl`` (its ``phi`` as stored; no pilot recalculation), the reduced
  natural vector of ``payload.profiled.natural`` in :data:`profiled.REDUCED`
  order, the hierarchy profiled as in the fit (``Profiled.set_x``);
* checks against the receipt: objective, gradient, ``sigma2_phase``, profiled
  ``pbar``/``c``, active ``ln sigma2`` caps exactly at the cap, bound-hit
  counts, the pilot payload digest; the source file's sha256 is recorded;
* :mod:`.profiled_curvature`: box-respecting FD Hessian of the observed
  objective at ``h`` and ``h/2``, KKT signs/strength of the active bounds, the
  free spectrum with per-mode resolution, per-time-block data scores (sum
  check against prior + full gradient) and the free-coordinate sandwich;
  ``log_sigma_nu`` estimate with claimed and sandwich se when free.

Out (``--out``, default ``results/likelihood_revision/profiled-curvature``):
``raw/<source uid>.json`` and ``arrays/<source uid>.npz`` (``x, g, g_prior,
H, H_half, scores, free, J, Hinv, V``).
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

from utils.gridrun import Unit, add_gridrun_args, run_grid  # noqa: E402

OUT = Path("results/likelihood_revision/profiled-curvature")
SOURCE = Path("results/likelihood_revision/profiled")
CASES = ("d3hover", "md2")
#: Replay tolerance of the stored objective (relative) and gradient (absolute, natural).
OBJ_RTOL = 1e-9
REL_STEP = 1e-3


def _git() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _block_scores(prof: Any) -> tuple[Any, Any]:
    """``(B, p)`` per-time-block gradients of the QSLpw data term and ``(p,)`` the
    prior's, in the reduced coordinates (partial at the profiled hierarchy)."""
    import numpy as np
    import torch

    def flat() -> np.ndarray:
        return torch.cat(
            [(t.grad if t.grad is not None else torch.zeros_like(t)).reshape(-1)
             for t in prof.leaves]
        ).cpu().numpy()  # fmt: skip

    rows = []
    for sl in prof.fit.blocks:
        for t in prof.leaves:
            t.grad = None
        with torch.enable_grad():
            prof.fit.data_term(sl).backward()
        rows.append(flat())
    for t in prof.leaves:
        t.grad = None
    with torch.enable_grad():
        prof.fit.neg_log_prior().backward()
    gp = flat()
    for t in prof.leaves:
        t.grad = None
    return np.stack(rows), gp


def _max_abs(a: Any, b: Any) -> float:
    """Max ``|a - b|`` of two arrays of the SAME shape (no broadcasting); two
    matching empty arrays (a case without motor lines) differ by 0."""
    import numpy as np

    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"replay shape mismatch: {x.shape} vs {y.shape}")
    return float(np.abs(x - y).max()) if x.size else 0.0


def _worker(unit: Unit) -> dict[str, Any]:
    import numpy as np
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import profiled as PR
    from experiments.likelihood_revision import profiled_curvature as PC
    from experiments.likelihood_revision.calibration import group_slices
    from experiments.likelihood_revision.twin import payload_sha256
    from experiments.noise_model import v4_priors as V4

    p = unit.params
    torch.set_num_threads(int(p["threads"]))
    src = Path(p["source"])
    blob = src.read_bytes()
    row = json.loads(blob)
    if not (row.get("converged") is True and row["arm"] == PR.ARM and row["optimiser"] == PR.OPTIMISER
            and int(row["restart"]) == 0):  # fmt: skip
        raise RuntimeError(f"{src}: not a converged QSLpw L-BFGS-B r0 receipt")
    pay = row["payload"]
    qsl = pay["qsl"]
    if qsl["pilot_payload_sha256"] != row["qsl_source"]["pilot_payload_sha256"]:
        raise RuntimeError(f"{src}: qsl pilot digest differs from the receipt's qsl_source")
    t0 = time.time()
    cc = D.build_case(str(row["case"]), "fit", device=str(p["device"]))
    prof = PR.Profiled(cc, qsl, init=None, check_start=False)
    if prof.fit.qsl is None or prof.fit.qsl["phi"] != [float(v) for v in qsl["phi"]]:
        raise RuntimeError("the replayed fit does not carry the stored qsl phi")
    names = prof.names()
    nat = pay["profiled"]["natural"]
    x = np.concatenate([np.ravel(np.asarray(nat[n], dtype=np.float64)) for n, _, _ in PR.REDUCED])
    if x.size != sum(n for _, n in names):
        raise RuntimeError(f"natural vector of {x.size} for {names}")
    lo, hi = prof.bounds()
    f, g = prof.value_and_grad(x)
    build_s = time.time() - t0
    status = PC.bound_status(x, lo, hi)
    sl = group_slices(names)
    with torch.no_grad():
        s2 = prof.model.s2P().cpu().numpy()
    cap_idx = np.flatnonzero(status[sl["ln_sigma2_phase"]] == "upper")
    hits = {
        name: {"lower": int((status[sl[name]] == "lower").sum()),
               "upper": int((status[sl[name]] == "upper").sum())}
        for name in ("log_sigma_nu", "ln_sigma2_phase")
    }  # fmt: skip
    nat_now = prof.natural()
    f_stored = float(row["final_objective"])
    obj_rel = abs(f - f_stored) / abs(f_stored)
    caps_exact = bool(np.all(s2[cap_idx] == V4.PHASE_SIGMA2_MAX))
    hits_match = hits == row["bound_hits"]
    replay = dict(
        objective=f,
        objective_stored=f_stored,
        objective_rel_diff=obj_rel,
        grad_max_abs_diff=_max_abs(g, pay["profiled"]["grad_natural"]),
        sigma2_phase_max_abs_diff=_max_abs(s2, nat["sigma2_phase"]),
        hierarchy_max_abs_diff={
            k: _max_abs(nat_now[k], nat[k]) for k in ("pbar_a", "c_a_full", "pbar_m", "c_m_full")
        },  # fmt: skip
        active_caps_exact=caps_exact,
        n_active_caps=int(cap_idx.size),
        bound_hits=hits,
        bound_hits_stored=row["bound_hits"],
        bound_hits_match=hits_match,
        qsl_phi_stored_exact=True,
    )
    if not (obj_rel <= OBJ_RTOL and caps_exact and hits_match):
        raise RuntimeError(f"{unit.uid}: replay does not match the receipt: {replay}")

    def grad(xx: np.ndarray) -> np.ndarray:
        return prof.value_and_grad(xx)[1]

    def value(xx: np.ndarray) -> float:
        return prof.value(xx)

    rel = float(p["rel_step"])
    steps = PC.fd_steps_box(x, rel)
    t1 = time.time()
    H, rec_h = PC.fd_hessian_box(grad, x, lo, hi, steps, g0=g)
    H2, rec_h2 = PC.fd_hessian_box(grad, x, lo, hi, 0.5 * steps, g0=g)
    hess_s = time.time() - t1
    kkt = PC.kkt_report(value, x, lo, hi, g, steps, status, names)
    prof.set_x(x)
    scores, g_prior = _block_scores(prof)
    sum_check = PC.score_sum_check(scores, g_prior, g)
    free = status == "free"
    Hs = 0.5 * (H + H.T)
    spec = PC.free_spectrum(H, H2, free)
    sw = PC.free_sandwich(Hs, scores, free, spec)
    fidx = np.flatnonzero(free)
    pos = {int(i): k for k, i in enumerate(fidx)}
    i_nu = sl["log_sigma_nu"].start
    nu = dict(
        estimate=float(x[i_nu]),
        bound=str(status[i_nu]),
        se_claimed=float(sw["se_claimed"][pos[i_nu]]) if i_nu in pos else None,
        se_sandwich=float(sw["se_sandwich"][pos[i_nu]]) if i_nu in pos else None,
        certified=bool(sw["certified"]) and i_nu in pos,
        unit="ln rad/s",
    )
    per_group = {}
    for name, s in sl.items():
        k = [pos[i] for i in range(s.start, s.stop) if i in pos]
        r = np.asarray(sw["ratio"])[k] if k else np.array([])
        per_group[name] = dict(
            n=s.stop - s.start,
            n_free=len(k),
            n_active=int((status[s] != "free").sum()),
            sandwich_ratio_median=float(np.nanmedian(r)) if np.isfinite(r).any() else None,
            se_claimed_median=float(np.median(np.asarray(sw["se_claimed"])[k])) if k else None,
            se_sandwich_median=float(np.median(np.asarray(sw["se_sandwich"])[k])) if k else None,
        )
    endpoint_sha = _sha_bytes(np.ascontiguousarray(x, dtype=np.float64).tobytes())
    out = Path(p["out"])
    arr = out / "arrays" / f"{unit.uid}.npz"
    arr.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arr, x=x, g=g, g_prior=g_prior, H=H, H_half=H2, scores=scores, free=free,
                        J=sw["J"], Hinv=sw["Hinv"], V=sw["V"], lo=lo, hi=hi)  # fmt: skip
    spec_json = {k: v for k, v in spec.items() if not k.startswith("_")}
    return dict(
        uid=unit.uid,
        case=row["case"],
        source=dict(
            uid=row["uid"],
            path=str(src),
            raw_sha256=_sha_bytes(blob),
            payload_sha256=payload_sha256(pay),
            git=row.get("git"),
            converged=True,
        ),
        endpoint=dict(
            reduced_order=[n for n, _, _ in PR.REDUCED],
            names=names,
            x_sha256=endpoint_sha,
            rule="sha256 of the reduced natural vector (float64, REDUCED order) set with "
            "Profiled.set_x; the hierarchy is profiled from it",
        ),
        qsl=dict(
            phi=qsl["phi"],
            pilot_unit=qsl["pilot_unit"],
            pilot_payload_sha256=qsl["pilot_payload_sha256"],
            source="stored payload.qsl",
        ),  # fmt: skip
        replay=replay,
        hessian=dict(
            method="differences of the analytic reduced gradient inside the box: central, or "
            "second-order one-sided inward where x +- h leaves the box; no symmetrisation "
            "before the asymmetry report",
            rel_step=rel,
            step_rule="h_i = rel_step * max(1, |x_i|); repeated at h/2",
            at_h=rec_h,
            at_half_h=rec_h2,
            seconds=hess_s,
        ),
        kkt=kkt,
        free_spectrum=spec_json,
        scores=dict(
            n_blocks=int(scores.shape[0]),
            sum_check=sum_check,
            rule="per-time-block gradient of the QSLpw data term (Fit.blocks), "
            "reduced coordinates, partial at the profiled hierarchy",
        ),  # fmt: skip
        sandwich=dict(
            certified=sw["certified"],
            n_retained=sw["n_retained"],
            dropped_modes=sw["dropped_modes"],
            free_index=fidx.tolist(),
            se_claimed=np.asarray(sw["se_claimed"]).tolist(),
            se_sandwich=np.asarray(sw["se_sandwich"]).tolist(),
            ratio=[None if not math.isfinite(v) else float(v) for v in np.asarray(sw["ratio"])],
            per_group=per_group,
            rule="J = B/(B-1) sum_b (s_b - mean)(s_b - mean)^T over time blocks, free "
            "coordinates only; V = Hinv J Hinv, Hinv = H_FF^-1 when certified, else the "
            "inverse on the resolved positive modes",
        ),
        log_sigma_nu=nu,
        limitations=[
            s
            for s in (
                kkt["limitation"],
                None
                if sw["certified"]
                else "free Hessian not resolved positive definite: "
                "inverse curvature and sandwich se are NOT numerically certified",
                "active bounds and held speed laws carry no two-sided standard errors",
                "a positive free Hessian is a local, not a global, optimality statement",
            )
            if s
        ],
        arrays=str(arr),
        timings=dict(build_s=build_s, hessian_s=hess_s, wall_s=time.time() - t0),
        device=str(p["device"]),
        git=p["git"],
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rel-step", type=float, default=REL_STEP)
    ap.add_argument("--push", action="store_true", help="r2sync push after every unit")
    add_gridrun_args(ap, jobs=1)
    args = ap.parse_args(argv)
    git = _git()
    code = 0
    for case in args.cases:
        uid = f"{case}__QSLpw__lbfgsb__r0"
        unit = Unit(uid=uid, params=dict(source=str(args.source / "raw" / f"{uid}.json"),
                                         out=str(args.out), device=args.device,
                                         threads=args.threads, rel_step=args.rel_step, git=git))  # fmt: skip
        res = run_grid([unit], _worker, args.out, jobs=1, resume=not args.no_resume,
                       mp_context="spawn", summary_name="grid_summary.json")  # fmt: skip
        code |= res.exit_code
        if args.push and (res.n_ok or res.n_failed):
            subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(args.out)])
    return code


if __name__ == "__main__":
    raise SystemExit(main())
