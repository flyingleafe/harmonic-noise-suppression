"""Likelihood revision — twin calibration and the real-data sandwich
(``docs/experiments/likelihood-revision.md`` § Twins, Readouts → Calibration,
P1c, P1d, A3)::

    python scripts/lr_twin.py probe --cases d3set nov18 md2 --device cuda --push
    python scripts/lr_twin.py fit  --cases d3set --arms O0 CW SL SL2 --device cuda --push
    python scripts/lr_twin.py hess --cases d3set --arms O0 CW SL SL2 --device cuda --push
    python scripts/lr_twin.py summarize
    python scripts/lr_twin.py real --cases md2 d3set nov18 nov22 --device cuda --push

Stages (outputs under ``--out``, default ``results/likelihood_revision/twins``):

* ``probe`` — seconds per gradient, per ``block_grads`` and per prior gradient
  at the truth of twin seed 0, ``p`` and the estimated seconds per Hessian:
  ``probe/raw/<case>__<arm>.json``.
* ``fit`` — twin A of each case, seeds 0-7 started at the truth (the incumbent
  payload) plus restarts 1-3 on seed 0; plain ``lbfgs``. Unit
  ``fit/raw/<case>__<arm>__s<seed>__r<restart>.json``: final flat vector and
  its natural-unit image, the truth's, payload, trace, termination, objective,
  timings.
* ``hess`` — at each seed-0..7 optimum (restart 0): the FD Hessian of the full
  objective (:func:`calibration.hessian_fd`) and the time-block sandwich.
  ``hess/raw/<uid>.json`` + ``hess/arrays/<uid>.npz`` (``H``, ``J``, ``Hinv``).
* ``summarize`` — ``summary.{json,md}``: per case x arm x parameter group the
  variance ratio with its bootstrap interval, the sandwich ratios, recovery
  from the truth start and from restarts 1-3, the common-gain variances of
  ``SL2``, the prior-dominance shifts between ``CW`` and ``O0``, the P1c / A3 /
  P1e verdicts and the twin half of P1d. ``SL`` also fits twin B on seed 0
  (P1e: ``sigma2_A``, ``gamma_A`` from the line classes' ``v``, ``rho``).
* ``real`` — at the best real-data fit of each case x arm
  (``results/likelihood_revision/fits/raw``, lowest objective among converged
  restarts): FD Hessian, sandwich, sandwich standard errors of the shared laws;
  ``real/raw/<case>__<arm>.json`` and ``real_sandwich.{json,md}`` with P1d.

``--push`` publishes the stage directory after every unit
(``scripts/r2sync.py push``), so a killed job loses at most the running unit.
Each unit JSON is written by :mod:`utils.gridrun` (skip-if-exists resume).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.gridrun import Unit, add_gridrun_args, run_grid  # noqa: E402

OUT = Path("results/likelihood_revision/twins")
FITS = Path("results/likelihood_revision/fits")
TWIN_CASES = ("d3set", "nov18", "md2")  # submission order: smallest first
REAL_CASES = ("md2", "d3set", "nov18", "nov22")
TWIN_ARMS = ("O0", "CW", "SL", "SL2")
REAL_ARMS = ("O0", "CW", "SL", "SL2")
SEEDS = tuple(range(8))
RESTARTS = (1, 2, 3)
#: Arms that also fit restarts 1-3 on seed 0 (recovery from a perturbed start).
RESTART_ARMS = ("O0", "SL2")
#: Arms that also fit twin B on seed 0 (P1e: the amplitude process from SL).
VARIANT_B_ARMS = ("SL",)
#: Per-fit deadline of a twin fit on an A100-class GPU.
TWIN_DEADLINE_S = dict(d3set=30 * 60.0, nov18=60 * 60.0, md2=120 * 60.0)
#: "SL2 equals SL" (P1d twin half): per group the median over seeds of
#: |theta_SL2 - theta_SL| / se_SL at most this.
SL2_EQ_SE = 0.5
#: SL2's common gains "vanish" (P1d twin half): every kind's common variance
#: v_c under the 16th percentile of its prior, exp(log 0.02 - 2).
COMMON_V_LOW = 0.02 * math.exp(-2.0)
#: A twin fit "left the truth's basin" when, for some group, the median over
#: its identified coordinates of |theta_hat - theta_ref| / se_sandwich exceeds
#: BASIN_SE (truth start: theta_ref = the truth; restart r: theta_ref = seed 0's
#: truth-start optimum), or a restart ends more than BASIN_NATS above that
#: optimum. The sandwich se, not the claimed one: an overconfident objective
#: would flag every truth start otherwise.
BASIN_SE = 5.0
BASIN_NATS = 1.0


def _git() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def _uid(case: str, arm: str, seed: int, restart: int, variant: str = "A") -> str:
    """``<case>__<arm>__s<seed>__r<restart>``; twin variants other than A add ``__v<V>``."""
    return f"{case}__{arm}__s{seed}__r{restart}" + ("" if variant == "A" else f"__v{variant}")


def _device(name: str) -> Any:
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _push(path: Path) -> None:
    r = subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(path)])
    if r.returncode:
        print(f"!! push {path} failed ({r.returncode})", flush=True)


def _run(units: list[Unit], worker: Any, out: Path, args: argparse.Namespace) -> int:
    """One gridrun per unit with a push after each when ``--push`` (serial on
    the job's one GPU), else one gridrun over all units."""
    if args.list:
        for u in units:
            print(u.uid)
        return 0
    resume = not args.no_resume
    if not args.push:
        res = run_grid(
            units,
            worker,
            out,
            jobs=args.jobs,
            resume=resume,
            mp_context="spawn",
            summary_name="grid_summary.json",
        )
        return res.exit_code
    code = 0
    for u in units:
        res = run_grid(
            [u],
            worker,
            out,
            jobs=1,
            resume=resume,
            mp_context="spawn",
            summary_name="grid_summary.json",
            verbose=False,
        )
        print((u.uid, "failed" if res.n_failed else "skip" if res.n_skipped else "ok"), flush=True)
        code |= res.exit_code
        if res.n_ok or res.n_failed:
            _push(out)
    return code


def _only(units: list[Unit], only: list[str] | None) -> list[Unit]:
    return units if not only else [u for u in units if u.uid in set(only)]


def _np(x: Any) -> list[float]:
    from utils.arrays import to_numpy

    return to_numpy(x).astype(float).ravel().tolist()


def _lbfgs_midpoint(OP: Any, fit: Any, deadline_s: float) -> tuple[dict[str, Any], Any, int]:
    """``OP.run_lbfgs`` plus the iterate at half its iterations.

    ``optim._Run.log`` calls ``optim.snapshot(fit)`` right after each accepted
    iterate, at every iteration below 100 and every 10th after (and ``finish``
    once more); wrapping that module global records the flat vector at those
    calls without touching the optimiser. Call ``c`` is iteration ``c`` for
    ``c < 100`` and ``100 + 10 (c - 100)`` after."""
    flats: list[Any] = []
    orig = OP.snapshot

    def snap(f: Any) -> Any:
        flats.append(f.get_flat())
        return orig(f)

    OP.snapshot = snap
    try:
        rec = OP.run_lbfgs(fit, deadline_s=deadline_s)
    finally:
        OP.snapshot = orig
    logged = flats[:-1]  # the last call is finish()'s
    its = [c if c < 100 else 100 + 10 * (c - 100) for c in range(len(logged))]
    target = int(rec["iterations"]) // 2
    k = min(range(len(its)), key=lambda i: abs(its[i] - target))
    return rec, logged[k], its[k]


def _spectrum_rms_db(fit: Any, xa: Any, xb: Any) -> float:
    """rms over the fit frames and band bins of ``10 log10`` of the mic-mean
    expected spectrum at ``xa`` over that at ``xb``; the fit is left at ``xb``."""
    import torch

    fit.set_flat(xa)
    la = fit.expected_mic_mean().index_select(-1, fit.band_idx)
    fit.set_flat(xb)
    lb = fit.expected_mic_mean().index_select(-1, fit.band_idx)
    return float(torch.sqrt(torch.mean((10.0 * torch.log10(la / lb)) ** 2)))


# ── fit ──────────────────────────────────────────────────────────────────────


def _fit_worker(unit: Unit) -> dict[str, Any]:
    import torch

    from experiments.likelihood_revision import calibration as C
    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import objective as O
    from experiments.likelihood_revision import optim as OP
    from experiments.likelihood_revision import twin as T

    prm = unit.params
    torch.set_num_threads(int(prm["threads"]))
    case, arm, seed, restart = prm["case"], prm["arm"], int(prm["seed"]), int(prm["restart"])
    variant = str(prm.get("variant", "A"))
    dev = _device(prm["device"])
    t0 = time.perf_counter()
    cc = D.build_case(case, "fit", device=dev, twin=T.TwinSpec(variant, seed))
    t_build = time.perf_counter() - t0
    planted = T.variant_payload(T.incumbent_payload(case), variant)
    truth = O.Fit.from_payload(cc, arm, planted)
    names = [(str(n), int(s)) for n, s in truth.names()]
    x_truth = truth.get_flat()
    obj_truth = float(truth.value_and_grad()[0])
    nat_truth, units = C.natural_vector(truth.payload(), names, x_truth)
    fit = truth if restart == 0 else O.Fit(cc, arm, init=OP.restart_init(cc, arm, restart))
    t1 = time.perf_counter()
    rec, x_mid, it_mid = _lbfgs_midpoint(OP, fit, TWIN_DEADLINE_S[case])
    fit.record = {k: v for k, v in rec.items() if k != "trace"}
    t_fit = time.perf_counter() - t1
    pay = fit.payload()
    x = fit.get_flat()
    nat, _ = C.natural_vector(pay, names, x)
    mid = dict(
        iteration=it_mid,
        flat=_np(x_mid),
        spectrum_rms_db=_spectrum_rms_db(fit, x_mid, x),
        group_max_abs_change={
            g: float((x[sl] - x_mid[sl]).abs().max()) for g, sl in C.group_slices(names).items()
        },
    )
    return dict(
        uid=unit.uid,
        case=case,
        arm=arm,
        seed=seed,
        restart=restart,
        twin=dict(variant=variant, seed=seed),
        planted_pedestal=planted["params"]["pedestal"],
        names=names,
        units=units,
        flat=_np(x),
        flat_truth=_np(x_truth),
        natural=nat.tolist(),
        natural_truth=nat_truth.tolist(),
        objective=float(rec["final_objective"]),
        objective_truth=obj_truth,
        converged=bool(rec["converged"]),
        termination=rec["termination"],
        optimiser={k: v for k, v in rec.items() if k != "trace"},
        trace=rec["trace"],
        midpoint=mid,
        payload=pay,
        timings=dict(build_s=t_build, fit_s=t_fit, wall_s=time.perf_counter() - t0),
        device=str(dev),
        git=prm["git"],
    )


def cmd_fit(args: argparse.Namespace) -> int:
    git = _git()
    units = []
    for case in args.cases:
        for arm in args.arms:
            starts = [(s, 0, "A") for s in args.seeds]
            if arm in RESTART_ARMS:
                starts += [(0, r, "A") for r in args.restarts]
            if arm in VARIANT_B_ARMS:
                starts.append((0, 0, "B"))
            for seed, restart, variant in starts:
                units.append(
                    Unit(
                        uid=_uid(case, arm, seed, restart, variant),
                        params=dict(
                            case=case,
                            arm=arm,
                            seed=seed,
                            restart=restart,
                            variant=variant,
                            device=args.device,
                            threads=args.threads,
                            git=git,
                        ),
                    )
                )
    return _run(_only(units, args.only), _fit_worker, args.out / "fit", args)


# ── Hessian + sandwich at an optimum ─────────────────────────────────────────


def _curvature(fit: Any, rel_step: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """FD Hessian of the full objective and of the prior alone (``fit.prior_grad``),
    the sandwich against ``H_data = H - H_prior``, at ``fit``'s current point:
    the JSON record and the arrays. Shrinkage uses
    :func:`calibration.effective_prior_var`."""
    from experiments.likelihood_revision import calibration as C

    info: dict[str, Any] = {}
    H = C.hessian_fd(fit, rel_step=rel_step, info=info)
    t0 = time.perf_counter()
    Hp = C.hessian_fd(fit, rel_step=rel_step, n_check=0, grad=fit.prior_grad)
    info["prior_seconds"] = time.perf_counter() - t0
    pv = C.effective_prior_var(_np(fit.prior_var()), Hp)
    t0 = time.perf_counter()
    sw = C.sandwich(fit, H, H_data=H - Hp, prior_var=pv)
    info["sandwich_seconds"] = time.perf_counter() - t0
    names = [(str(n), int(s)) for n, s in fit.names()]
    hinv = sw["Hinv"]
    rec = dict(
        names=names,
        flat=_np(fit.get_flat()),
        prior_var=[float(v) if math.isfinite(v) else None for v in pv],
        se2=[float(v) for v in hinv.diagonal()],
        se2_sandwich=[float(v) for v in sw["V"].diagonal()],
        hessian=info,
        n_blocks=sw["n_blocks"],
        n_dropped=sw["n_dropped"],
        min_eigenvalue=sw["min_eigenvalue"],
        trace_ratio=sw["trace_ratio"],
        groups=sw["groups"],
    )
    return rec, dict(H=H, H_prior=Hp, J=sw["J"], Hinv=hinv)


def _save_arrays(out: Path, uid: str, arrays: dict[str, Any]) -> str:
    import numpy as np

    path = out / "arrays" / f"{uid}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return str(path)


def _hess_worker(unit: Unit) -> dict[str, Any]:
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import objective as O
    from experiments.likelihood_revision import twin as T

    prm = unit.params
    torch.set_num_threads(int(prm["threads"]))
    row = json.loads(Path(prm["fit_json"]).read_text())
    dev = _device(prm["device"])
    t0 = time.perf_counter()
    cc = D.build_case(row["case"], "fit", device=dev, twin=T.TwinSpec("A", int(row["seed"])))
    fit = O.Fit.from_payload(cc, row["arm"], row["payload"])
    if [list(n) for n in fit.names()] != [list(n) for n in row["names"]]:
        raise RuntimeError(f"{unit.uid}: parameter layout differs from the fit unit")
    fit.set_flat(torch.tensor(row["flat"], dtype=torch.float64, device=dev))
    t_build = time.perf_counter() - t0
    rec, arrays = _curvature(fit, float(prm["rel_step"]))
    rec.update(
        uid=unit.uid,
        case=row["case"],
        arm=row["arm"],
        seed=int(row["seed"]),
        restart=int(row["restart"]),
        arrays=_save_arrays(Path(prm["out"]), unit.uid, arrays),
        timings=dict(build_s=t_build, wall_s=time.perf_counter() - t0),
        device=str(dev),
        git=prm["git"],
    )
    return rec


def cmd_hess(args: argparse.Namespace) -> int:
    git = _git()
    out = args.out / "hess"
    units = []
    for case in args.cases:
        for arm in args.arms:
            for seed in args.seeds:
                uid = _uid(case, arm, seed, 0)
                src = args.out / "fit" / "raw" / f"{uid}.json"
                if not src.exists():
                    print(f"!! {uid}: no fit unit at {src}; skipped", flush=True)
                    continue
                units.append(
                    Unit(
                        uid=uid,
                        params=dict(
                            fit_json=str(src),
                            out=str(out),
                            rel_step=args.rel_step,
                            device=args.device,
                            threads=args.threads,
                            git=git,
                        ),
                    )
                )
    return _run(_only(units, args.only), _hess_worker, out, args)


# ── probe: the cost of one Hessian ───────────────────────────────────────────


def _probe_worker(unit: Unit) -> dict[str, Any]:
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import objective as O
    from experiments.likelihood_revision import twin as T

    prm = unit.params
    torch.set_num_threads(int(prm["threads"]))
    dev = _device(prm["device"])
    t0 = time.perf_counter()
    cc = D.build_case(prm["case"], "fit", device=dev, twin=T.TwinSpec("A", 0))
    t_build = time.perf_counter() - t0
    fit = O.Fit.from_payload(cc, prm["arm"], T.incumbent_payload(prm["case"]))
    fit.value_and_grad()  # warm-up
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    def timed(fn: Any, n: int) -> float:
        sync()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        return (time.perf_counter() - t) / n

    t_grad = timed(fit.value_and_grad, 3)
    t_block = timed(fit.block_grads, 1)
    t_prior = timed(fit.prior_grad, 3)
    p = int(fit.get_flat().numel())
    return dict(
        uid=unit.uid,
        case=prm["case"],
        arm=prm["arm"],
        p=p,
        names=[(str(n), int(s)) for n, s in fit.names()],
        n_blocks=int(len(fit.blocks)),
        n_cells=int(cc.batch.n_cells),
        build_s=t_build,
        grad_s=t_grad,
        block_grads_s=t_block,
        prior_grad_s=t_prior,
        hessian_s_est=(2 * p + 16) * t_grad + 2 * p * t_prior + t_block,
        peak_mem_gb=(torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None),
        device=str(dev),
        gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        git=prm["git"],
    )


def cmd_probe(args: argparse.Namespace) -> int:
    git = _git()
    units = [
        Unit(
            uid=f"{case}__{arm}",
            params=dict(case=case, arm=arm, device=args.device, threads=args.threads, git=git),
        )
        for case in args.cases
        for arm in args.arms
    ]
    return _run(_only(units, args.only), _probe_worker, args.out / "probe", args)


# ── summarize (twins) ────────────────────────────────────────────────────────


def _load(dir_: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((dir_ / "raw").glob("*.json"))]


def _median(vals: list[float]) -> float:
    import numpy as np

    v = [x for x in vals if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


#: Families of the objective's own parameters (dispersions, SL level chains,
#: common gains): the twin plants no value for them, so they have no recovery
#: error and no truth-start basin test.
NO_TRUTH_FAMILIES = ("dispersion", "level_process", "common_gain")


def _basin(
    x: Any, ref: Any, se2: Any, names: Any, shrink_ok: Any, *, truth: bool
) -> dict[str, float]:
    """Per group: median over identified coordinates of |x - ref| / se
    (``truth``: ``ref`` is the planted truth, groups without one skipped)."""
    import numpy as np

    from experiments.likelihood_revision import calibration as C

    d = np.abs(np.asarray(x) - np.asarray(ref)) / np.sqrt(np.asarray(se2))
    out = {}
    for g, sl in C.group_slices(names).items():
        if truth and C.FAMILY.get(g) in NO_TRUTH_FAMILIES:
            continue
        m = shrink_ok[sl]
        if m.any():
            out[g] = float(np.median(d[sl][m]))
    return out


def summarize(out: Path) -> dict[str, Any]:
    import numpy as np

    from experiments.likelihood_revision import calibration as C
    from experiments.likelihood_revision import groups as GR

    fits = {r["uid"]: r for r in _load(out / "fit")}
    hess = {r["uid"]: r for r in _load(out / "hess")}
    pairs = sorted({(r["case"], r["arm"]) for r in fits.values()})
    cells: dict[str, dict[str, Any]] = defaultdict(dict)
    vr_by_arm: dict[str, dict[str, Any]] = defaultdict(dict)
    basin_left: list[dict[str, Any]] = []
    for case, arm in pairs:
        seeds = [
            s for s in SEEDS if _uid(case, arm, s, 0) in fits and _uid(case, arm, s, 0) in hess
        ]
        if not seeds:
            continue
        f0 = [fits[_uid(case, arm, s, 0)] for s in seeds]
        h0 = [hess[_uid(case, arm, s, 0)] for s in seeds]
        names = [tuple(n) for n in f0[0]["names"]]
        est = np.array([r["flat"] for r in f0])
        se2 = np.array([r["se2"] for r in h0])
        pv = np.array([np.inf if v is None else v for v in h0[0]["prior_var"]])
        cell: dict[str, Any] = dict(seeds=seeds, n_seeds=len(seeds))
        if len(seeds) >= 3:
            vr = C.variance_ratio(est, se2, names, pv)
            vr_by_arm[arm][case] = vr
        else:
            vr = {}
        shrink = se2.mean(axis=0) / pv
        ident = shrink < C.SHRINK_MAX
        groups: dict[str, Any] = {}
        rec_truth = [C.recovery(r["natural"], r["natural_truth"], names) for r in f0]
        restarts = {
            r: fits[_uid(case, arm, 0, r)] for r in RESTARTS if _uid(case, arm, 0, r) in fits
        }
        rec_rs = {
            r: C.recovery(row["natural"], row["natural_truth"], names)
            for r, row in restarts.items()
        }
        for g, sl in C.group_slices(names).items():
            row: dict[str, Any] = dict(
                family=C.FAMILY.get(g, "other"),
                unit=f0[0]["units"].get(g, "coord"),
                n_coords=sl.stop - sl.start,
                shrinkage_median=float(np.median(shrink[sl])),
            )
            if g in vr:
                row.update(
                    n_identified=vr[g]["n_identified"],
                    variance_ratio=vr[g]["ratio"],
                    vr_lo=vr[g]["lo"],
                    vr_hi=vr[g]["hi"],
                )
            row["sandwich_median_ratio"] = _median([h["groups"][g]["median_ratio"] for h in h0])
            row["sandwich_median_ratio_identified"] = _median(
                [h["groups"][g]["median_ratio_identified"] for h in h0]
            )
            row["sandwich_trace_ratio"] = _median([h["groups"][g]["trace_ratio"] for h in h0])
            if row["family"] not in NO_TRUTH_FAMILIES:
                row["recovery_truth_median"] = _median([r[g]["median"] for r in rec_truth])
                row["recovery_truth_p90"] = _median([r[g]["p90"] for r in rec_truth])
                if rec_rs:
                    row["recovery_restarts_median"] = {
                        str(r): v[g]["median"] for r, v in rec_rs.items()
                    }
                    row["recovery_restarts_p90"] = {str(r): v[g]["p90"] for r, v in rec_rs.items()}
            groups[g] = row
        cell["groups"] = groups
        cell["sandwich_trace_ratio"] = _median([h["trace_ratio"] for h in h0])
        cell["hessian"] = dict(
            seconds_median=_median([h["hessian"]["seconds"] for h in h0]),
            n_grad=h0[0]["hessian"]["n_grad"],
            check_disagreement_max=max(h["hessian"]["check_disagreement_max"] for h in h0),
            asymmetry_max=max(h["hessian"]["asymmetry"] for h in h0),
            n_dropped_max=max(h["n_dropped"] for h in h0),
            p=int(se2.shape[1]),
        )
        cell["converged"] = {r["uid"]: r["converged"] for r in f0 + list(restarts.values())}
        cell["termination"] = {r["uid"]: r["termination"] for r in f0 + list(restarts.values())}
        # basin: truth starts against the truth, restarts against seed 0's optimum
        for r, h in zip(f0, h0):
            dist = _basin(r["flat"], r["flat_truth"], h["se2_sandwich"], names, ident, truth=True)
            worst = max(dist.values()) if dist else 0.0
            if worst > BASIN_SE:
                basin_left.append(
                    dict(
                        uid=r["uid"],
                        kind="truth start",
                        max_group_se=worst,
                        groups={g: v for g, v in dist.items() if v > BASIN_SE},
                    )
                )
        if _uid(case, arm, 0, 0) in fits and _uid(case, arm, 0, 0) in hess:
            r0 = fits[_uid(case, arm, 0, 0)]
            s2 = hess[_uid(case, arm, 0, 0)]["se2_sandwich"]
            for row in restarts.values():
                gap = float(row["objective"]) - float(r0["objective"])
                dist = _basin(row["flat"], r0["flat"], s2, names, ident, truth=False)
                worst = max(dist.values()) if dist else 0.0
                if gap > BASIN_NATS or worst > BASIN_SE:
                    basin_left.append(
                        dict(
                            uid=row["uid"],
                            kind="restart",
                            objective_gap=gap,
                            max_group_se=worst,
                            groups={g: v for g, v in dist.items() if v > BASIN_SE},
                        )
                    )
        if arm in ("SL2", "SL2u"):
            sl = C.group_slices(names).get("sl_common")
            if sl is not None:
                # level.py order: [log v_c line, logit rho_c line, log v_c gap, logit rho_c gap]
                vc = np.exp(np.array([r["natural"] for r in f0])[:, sl][:, [0, 2]])
                cell["common_v"] = dict(
                    per_kind_median=np.median(vc, axis=0).tolist(),
                    per_kind_min=vc.min(axis=0).tolist(),
                    per_kind_max=vc.max(axis=0).tolist(),
                    kinds=["line", "gap"],
                )
        cells[case][arm] = cell
    # prior-dominated under CW, data-dominated under O0
    shifts = []
    for case, arms in cells.items():
        if "CW" in arms and "O0" in arms:
            for g, row in arms["CW"]["groups"].items():
                o = arms["O0"]["groups"].get(g)
                if o and row["shrinkage_median"] >= C.SHRINK_MAX > o["shrinkage_median"]:
                    shifts.append(
                        dict(
                            case=case,
                            group=g,
                            shrinkage_cw=row["shrinkage_median"],
                            shrinkage_o0=o["shrinkage_median"],
                        )
                    )
    # P1d, twin half: the common gains vanish and SL2 equals SL
    p1d_twin = {}
    for case, arms in cells.items():
        if "SL2" not in arms or "SL" not in arms:
            continue
        vc = arms["SL2"].get("common_v", {}).get("per_kind_median", [])
        diffs = {}
        seeds = [
            s for s in SEEDS if _uid(case, "SL", s, 0) in hess and _uid(case, "SL2", s, 0) in fits
        ]
        for g in arms["SL"]["groups"]:
            d = []
            for s in seeds:
                a_row, b_row = fits[_uid(case, "SL", s, 0)], fits[_uid(case, "SL2", s, 0)]
                sa, sb = C.group_slices(a_row["names"]), C.group_slices(b_row["names"])
                if g not in sb:
                    continue
                se = np.sqrt(np.asarray(hess[_uid(case, "SL", s, 0)]["se2"])[sa[g]])
                a = np.asarray(a_row["flat"])[sa[g]]
                b = np.asarray(b_row["flat"])[sb[g]]
                d.append(float(np.median(np.abs(a - b) / se)))
            if d:
                diffs[g] = float(np.median(d))
        low = bool(vc) and all(v <= COMMON_V_LOW for v in vc)
        eq = bool(diffs) and all(v <= SL2_EQ_SE for v in diffs.values())
        p1d_twin[case] = {
            "pass": low and eq,
            "common_v_low": low,
            "sl2_equals_sl": eq,
            "common_v": vc,
            "median_abs_diff_se": diffs,
        }
    # P1e: SL calibrated on every group, and the amplitude process from twins A and B
    p1e = {}
    for case in sorted({c for c, _ in pairs}):
        amp = {}
        for variant in ("A", "B"):
            frow = fits.get(_uid(case, "SL", 0, 0, variant))
            if frow is None or not frow["payload"].get("sl"):
                continue
            sl = frow["payload"]["sl"]
            n_line = len(GR.ORDER_GROUPS)
            # level.derived_amplitude keys -> the planted pedestal's keys
            fitted = {
                "sigma2_amp": [np.nan if v is None else v for v in sl["sigma2_A"][:n_line]],
                "gamma_amp_hz": [np.nan if v is None else v for v in sl["gamma_A_hz"][:n_line]],
            }
            planted = C.planted_by_class(
                frow["planted_pedestal"], int(frow["payload"]["pool"]["k_max"])
            )
            ok = [
                i
                for i in range(n_line)
                if np.isfinite(planted["sigma2_amp"][i]) and np.isfinite(fitted["sigma2_amp"][i])
            ]
            amp[variant] = C.p1e_amplitude(fitted, planted, classes=ok) | {"classes": ok}
        p1e[case] = {
            "pass": bool(amp) and len(amp) == 2 and all(a["pass"] for a in amp.values()),
            "amplitude": amp,
        }
    sl_vr = C.a3_verdict(vr_by_arm.get("SL", {}))
    verdicts = dict(
        P1c=C.p1c_verdict(vr_by_arm.get("O0", {}), vr_by_arm.get("CW", {})),
        A3={arm: C.a3_verdict(v) for arm, v in vr_by_arm.items()},
        P1d_twin={
            "pass": bool(p1d_twin) and all(v["pass"] for v in p1d_twin.values()),
            "cases": p1d_twin,
        },
        P1e={
            "pass": sl_vr["pass"] and bool(p1e) and all(v["pass"] for v in p1e.values()),
            "variance_ratio": sl_vr,
            "amplitude": p1e,
        },
    )
    return dict(
        cells=cells,
        verdicts=verdicts,
        prior_dominated_cw_data_o0=shifts,
        basin_left=basin_left,
        rules=dict(
            identified="mean_seeds(se^2)/prior_var < 0.5",
            variance_ratio="median over identified coords of var_seeds(theta)/mean_seeds(se^2), "
            "90% seed bootstrap",
            band=list(C.BAND),
            common_v_low=COMMON_V_LOW,
            sl2_equals_sl_se=SL2_EQ_SE,
            p1e_factors=C.P1E_FACTORS,
            basin=f"median |theta-theta_ref|/se_sandwich over identified coords of a group > "
            f"{BASIN_SE} (ref: truth for truth starts, seed-0 optimum for restarts), or restart "
            f"objective > seed-0 truth-start optimum + {BASIN_NATS} nats",
        ),
    )


def _f(v: Any, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}g}" if abs(v) < 1e-2 or abs(v) >= 1e3 else f"{v:.{nd}f}"
    return str(v)


def _pf(v: dict[str, Any]) -> str:
    return "PASS" if v["pass"] else "FAIL"


def summary_md(s: dict[str, Any]) -> str:
    L = ["# Likelihood revision — twin calibration", ""]
    v = s["verdicts"]
    L += ["## Verdicts", ""]
    L.append(
        f"- **P1c** {_pf(v['P1c'])} (O0 >= 5 on line levels and shared laws: "
        f"{_pf(v['P1c']['o0'])}; CW within [1/3, 3]: {_pf(v['P1c']['cw'])})"
    )
    for case, c in v["P1c"]["o0"]["cases"].items():
        L.append(f"  - O0 {case}: {_pf(c)}" + (f", failing {c['failing']}" if c["failing"] else ""))
    for arm, a in v["A3"].items():
        L.append(f"- **A3** {arm}: {_pf(a)}")
        for case, c in a["cases"].items():
            L.append(
                f"  - {case}: {_pf(c)}" + (f", failing {c['failing']}" if c["failing"] else "")
            )
    L.append(f"- **P1d (twin half)** {_pf(v['P1d_twin'])}")
    for case, c in v["P1d_twin"]["cases"].items():
        L.append(
            f"  - {case}: SL2 common v (line, gap) {[round(x, 5) for x in c['common_v']]} "
            f"(vanished: {c['common_v_low']}); SL2 = SL: {c['sl2_equals_sl']}"
        )
    p1e = v["P1e"]
    L.append(
        f"- **P1e** {_pf(p1e)} (SL variance ratio within [1/3, 3]: {_pf(p1e['variance_ratio'])})"
    )
    for case, c in p1e["variance_ratio"]["cases"].items():
        L.append(f"  - SL {case}: {_pf(c)}" + (f", failing {c['failing']}" if c["failing"] else ""))
    for case, c in p1e["amplitude"].items():
        for variant, a in c["amplitude"].items():
            L.append(
                f"  - {case} twin {variant}: {_pf(a)}; line classes {a['classes']}; "
                f"sigma2_A fitted/planted {[_f(x) for x in a['sigma2_amp']['ratio']]}, "
                f"gamma_A fitted/planted {[_f(x) for x in a['gamma_amp_hz']['ratio']]}"
            )
    L += ["", "## Prior-dominated under CW, data-dominated under O0", ""]
    if s["prior_dominated_cw_data_o0"]:
        L += ["| case | group | shrinkage CW | shrinkage O0 |", "|---|---|--:|--:|"]
        L += [
            f"| {r['case']} | {r['group']} | {_f(r['shrinkage_cw'])} | {_f(r['shrinkage_o0'])} |"
            for r in s["prior_dominated_cw_data_o0"]
        ]
    else:
        L.append("none")
    L += ["", "## Fits that left the truth's basin", ""]
    L += [f"- {b}" for b in s["basin_left"]] or ["none"]
    for case, arms in s["cells"].items():
        for arm, c in arms.items():
            h = c["hessian"]
            L += [
                "",
                f"## {case} · {arm}",
                "",
                f"{c['n_seeds']} seeds; p = {h['p']}; Hessian {_f(h['seconds_median'])} s "
                f"({h['n_grad']} gradients, FD check disagreement max {_f(h['check_disagreement_max'])}, "
                f"dropped directions max {h['n_dropped_max']}); sandwich trace ratio "
                f"{_f(c['sandwich_trace_ratio'])}"
                + (
                    f"; SL2 common v (line, gap) median "
                    f"{[round(x, 5) for x in c['common_v']['per_kind_median']]}"
                    if "common_v" in c
                    else ""
                ),
                "",
                "| group | unit | coords | identified | shrinkage | var ratio [90%] | sandwich median | "
                "sandwich trace | rec. truth med / p90 | rec. restarts 1-3 med |",
                "|---|---|--:|--:|--:|---|--:|--:|---|---|",
            ]
            for g, r in c["groups"].items():
                rs = r.get("recovery_restarts_median", {})
                L.append(
                    f"| {g} | {r['unit']} | {r['n_coords']} | {r.get('n_identified', '–')} | "
                    f"{_f(r['shrinkage_median'])} | {_f(r.get('variance_ratio'))} "
                    f"[{_f(r.get('vr_lo'))}, {_f(r.get('vr_hi'))}] | {_f(r['sandwich_median_ratio'])} | "
                    f"{_f(r['sandwich_trace_ratio'])} | {_f(r.get('recovery_truth_median'))} / "
                    f"{_f(r.get('recovery_truth_p90'))} | {' / '.join(_f(x) for x in rs.values()) or '–'} |"
                )
    return "\n".join(L) + "\n"


def _write(out: Path, stem: str, s: dict[str, Any], md: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(s, indent=1, default=float))
    (out / f"{stem}.md").write_text(md)
    print(md)


def cmd_summarize(args: argparse.Namespace) -> int:
    s = summarize(args.out)
    _write(args.out, "summary", s, summary_md(s))
    if args.push:
        for f in ("summary.json", "summary.md"):
            _push(args.out / f)
    return 0


# ── real: the sandwich at the best real-data fit ─────────────────────────────


def _real_worker(unit: Unit) -> dict[str, Any]:
    import torch

    from experiments.likelihood_revision import calibration as C
    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import objective as O

    prm = unit.params
    torch.set_num_threads(int(prm["threads"]))
    row = json.loads(Path(prm["fit_json"]).read_text())
    dev = _device(prm["device"])
    t0 = time.perf_counter()
    cc = D.build_case(prm["case"], "fit", device=dev)
    fit = O.Fit.from_payload(cc, prm["arm"], row["payload"])
    if "flat" in row:
        fit.set_flat(torch.tensor(row["flat"], dtype=torch.float64, device=dev))
    t_build = time.perf_counter() - t0
    rec, arrays = _curvature(fit, float(prm["rel_step"]))
    laws = C.law_se(
        rec["flat"], rec["names"], arrays["Hinv"] @ arrays["J"] @ arrays["Hinv"], arrays["Hinv"]
    )
    rec.update(
        uid=unit.uid,
        case=prm["case"],
        arm=prm["arm"],
        source=dict(
            path=prm["fit_json"],
            converged=bool(prm["converged"]),
            objective=float(prm["objective"]),
        ),
        laws=laws,
        arrays=_save_arrays(Path(prm["out"]), unit.uid, arrays),
        timings=dict(build_s=t_build, wall_s=time.perf_counter() - t0),
        device=str(dev),
        git=prm["git"],
    )
    return rec


def _fit_rows(fits_dir: Path) -> list[dict[str, Any]]:
    """``{case, arm, objective, converged, _path}`` of every real-data fit unit
    (a unit with a payload; ``objective`` or ``final_objective``)."""
    out = []
    for p in sorted((fits_dir / "raw").glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if "payload" not in r:
            continue
        obj = r.get("objective", r.get("final_objective"))
        if isinstance(obj, dict):  # a payload-style objective record
            obj = obj.get("total_nats")
        out.append(dict(case=r.get("case"), arm=r.get("arm"), objective=obj,
                        converged=r.get("converged"), _path=str(p)))  # fmt: skip
    return out


def cmd_real(args: argparse.Namespace) -> int:
    from experiments.likelihood_revision import calibration as C

    git = _git()
    out = args.out / "real"
    rows = _fit_rows(args.fits)
    units = []
    for case in args.cases:
        for arm in args.arms:
            cand = [r for r in rows if r["case"] == case and r["arm"] == arm]
            best, conv = C.best_fit(cand)
            if best is None:
                print(f"!! {case} {arm}: no real-data fit under {args.fits}/raw", flush=True)
                continue
            units.append(
                Unit(
                    uid=f"{case}__{arm}",
                    params=dict(
                        case=case,
                        arm=arm,
                        fit_json=best["_path"],
                        converged=conv,
                        objective=float(best["objective"]),
                        out=str(out),
                        rel_step=args.rel_step,
                        device=args.device,
                        threads=args.threads,
                        git=git,
                    ),
                )
            )
    code = _run(_only(units, args.only), _real_worker, out, args)
    if not args.list:
        s = real_summary(out)
        _write(args.out, "real_sandwich", s, real_md(s))
        if args.push:
            for f in ("real_sandwich.json", "real_sandwich.md"):
                _push(args.out / f)
    return code


def real_summary(out: Path) -> dict[str, Any]:
    from experiments.likelihood_revision import calibration as C

    recs = _load(out)
    laws: dict[str, dict[str, Any]] = defaultdict(dict)
    cells: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in recs:
        laws[r["case"]][r["arm"]] = r["laws"]
        cells[r["case"]][r["arm"]] = dict(
            source=r["source"],
            trace_ratio=r["trace_ratio"],
            n_blocks=r["n_blocks"],
            n_dropped=r["n_dropped"],
            hessian=r["hessian"],
            groups={
                g: dict(
                    median_ratio=v["median_ratio"],
                    median_ratio_identified=v["median_ratio_identified"],
                    trace_ratio=v["trace_ratio"],
                    n_identified=v["n_identified"],
                    n_coords=v["n_coords"],
                )
                for g, v in r["groups"].items()
            },
            laws=r["laws"],
        )
    return dict(cells=cells, P1d_real=C.p1d_verdict(laws), p1d_laws=list(C.P1D_LAWS))


def real_md(s: dict[str, Any]) -> str:
    L = ["# Likelihood revision — time-block sandwich at the best real-data fits", ""]
    v = s["P1d_real"]
    L.append(
        f"**P1d (real half)** {_pf(v)}: median sandwich ratio over {', '.join(s['p1d_laws'])} "
        "> 3 under CW and SL and within [1/3, 3] under SL2."
    )
    L += [f"- {case}: {_pf(c)} {c['median_ratio']}" for case, c in v["cases"].items()]
    for case, arms in s["cells"].items():
        for arm, c in arms.items():
            src = c["source"]
            L += [
                "",
                f"## {case} · {arm}",
                "",
                f"fit {Path(src['path']).name} (objective {src['objective']:.6g}, converged "
                f"{src['converged']}); {c['n_blocks']} blocks; trace ratio {_f(c['trace_ratio'])}; "
                f"Hessian {_f(c['hessian']['seconds'])} s, FD check disagreement max "
                f"{_f(c['hessian']['check_disagreement_max'])}; dropped {c['n_dropped']}",
                "",
                "| group | coords | identified | sandwich median | median (identified) | trace |",
                "|---|--:|--:|--:|--:|--:|",
            ]
            L += [
                f"| {g} | {r['n_coords']} | {r['n_identified']} | {_f(r['median_ratio'])} | "
                f"{_f(r['median_ratio_identified'])} | {_f(r['trace_ratio'])} |"
                for g, r in c["groups"].items()
            ]
            L += ["", "| law | value | se claimed | se sandwich | ratio |", "|---|--:|--:|--:|--:|"]
            L += [
                f"| {k} | {_f(w['value'], 4)} | {_f(w['se_claimed'], 3)} | {_f(w['se_sandwich'], 3)} | "
                f"{_f(w['ratio'])} |"
                for k, w in c["laws"].items()
            ]
    return "\n".join(L) + "\n"


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, cases, arms in (
        ("probe", TWIN_CASES, TWIN_ARMS),
        ("fit", TWIN_CASES, TWIN_ARMS),
        ("hess", TWIN_CASES, TWIN_ARMS),
        ("summarize", TWIN_CASES, TWIN_ARMS),
        ("real", REAL_CASES, REAL_ARMS),
    ):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, default=OUT)
        p.add_argument("--cases", nargs="+", default=list(cases))
        p.add_argument("--arms", nargs="+", default=list(arms))
        p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
        p.add_argument("--restarts", nargs="*", type=int, default=list(RESTARTS))
        p.add_argument("--only", nargs="*", help="unit ids to run (default: all)")
        p.add_argument("--device", default="auto")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--rel-step", type=float, default=1e-3)
        p.add_argument("--fits", type=Path, default=FITS)
        p.add_argument("--push", action="store_true", help="r2sync push after every unit")
        p.add_argument("--list", action="store_true", help="print the unit ids and exit")
        add_gridrun_args(p, jobs=1)
    args = ap.parse_args()
    return dict(
        probe=cmd_probe, fit=cmd_fit, hess=cmd_hess, summarize=cmd_summarize, real=cmd_real
    )[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
