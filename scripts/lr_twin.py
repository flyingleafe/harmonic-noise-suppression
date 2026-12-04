"""Likelihood revision — twin calibration and the real-data sandwich
(``docs/experiments/likelihood-revision.md`` § Twins, Readouts → Calibration,
P1c, P1d, A3)::

    python scripts/lr_twin.py probe --cases d3set nov18 md2 --device cuda --push
    python scripts/lr_twin.py fit  --cases d3set --arms O0 CW SL SL2 --device cuda --push
    python scripts/lr_twin.py hess --cases d3set --arms O0 CW SL SL2 --device cuda --push
    python scripts/lr_twin.py polish --cases d3set --arms O0 CW SL SL2 --device cuda --push
    python scripts/lr_twin.py summarize
    python scripts/lr_twin.py real --cases md2 d3set nov18 nov22 --device cuda --push

Stages (outputs under ``--out``, default ``results/likelihood_revision/twins``):

* ``probe`` — seconds per gradient, per ``block_grads`` and per prior gradient
  at the truth of twin seed 0, ``p`` and the estimated seconds per Hessian:
  ``probe/raw/<case>__<arm>.json``.
* ``fit`` — twin A of each case, seeds 0-7 started at the truth (the incumbent
  payload in the twin's measured floor coordinates, ``twin.planted_payload``;
  dispersion and SL hyperparameters, which the truth lacks, at their prior
  centres) plus restarts 1-3 on seed 0 for :data:`RESTART_ARMS`; twin B on seed
  0 for :data:`VARIANT_B_ARMS`; plain ``lbfgs``. Unit
  ``fit/raw/<case>__<arm>__s<seed>__r<restart>[__vB].json``: final flat vector
  and its natural-unit image, the truth's, payload, trace, termination,
  objective, the 50 % iterate (``midpoint``) with the spectral movement from it
  to the end, timings, the twin (variant, seed, truth).

  TWIN P (``--truth-unit <case>__<arm>__<opt>__r<k>``, repeatable, or
  ``<case>=<unit>``): the parametric bootstrap of that real fit unit
  (``--fits``/raw/<unit>.json, ``twin.fit_truth``) for its case; every arm,
  seeds 0-7 from the truth and restarts 1-3 on seed 0, units ``...__vP``. The
  truth (unit, path, payload sha256, arm) is written to
  ``<out>/manifest/<case>.json`` (pushed with ``--push``); a stage refuses to
  run when that manifest names another truth, and ``hess``/``polish``/
  ``summarize`` read the case's variant from it. Check the twin against the
  forward at the truth first: ``scripts/lr_twincheck.py check --variants P
  --truth-unit <unit>``.

  QSL arms (``QSL``/``QSLp``, any variant): their dispersion ``phi`` per
  class is measured on the twin's OWN fit frames at the twin's pilot = the
  truth as the forward reads it (``twin.planted_payload``, rebuilt with
  ``objective.pilot_arm``), never the real-data ``phi``; the record (pilot
  ``twin-truth:<truth unit or variant>``, sha256 of the planted payload) is in
  each unit's payload ``qsl``, which ``hess``/``polish`` rebuild from.
* ``hess`` — at the seed-0 and seed-1 lbfgs endpoints (restart 0): the FD
  Hessian of the full objective (:func:`calibration.hessian_fd`), the time-block
  sandwich and :func:`calibration.spectrum_report` of ``H`` and of the data-only
  ``H - H_prior``. ``hess/raw/<uid>.json`` + ``hess/arrays/<uid>.npz``.
* ``polish`` — every fit unit's endpoint polished by
  :func:`calibration.chord_newton` with seed 0's Hessian, and the sandwich at
  the polished point: ``polish/raw/<uid>.json``.
* ``summarize`` — ``summary.{json,md}`` on the polished estimates: per case x
  arm x parameter group the variance ratio (``se^2`` from seed 0's Hessian) with
  its bootstrap interval, the sandwich ratios, recovery; Hessian spectra and
  the groups of the softest directions; lbfgs trace diagnostics (incl. the
  spectral movement from the 50 % iterate) and the polish gains; the SL level
  hyperparameters with ``sigma2_A``/``gamma_A`` against the planted values on
  twins A and B; the P1c / A3 / P1e verdicts and the twin half of P1d.
* ``real`` — at the best real-data fit of each case x arm
  (``results/likelihood_revision/fits/raw``, lowest objective among converged
  restarts): FD Hessian, sandwich, sandwich standard errors of the shared laws;
  ``real/raw/<case>__<arm>.json`` and ``real_sandwich.{json,md}`` with P1d.

``--push`` publishes the stage directory after every unit
(``scripts/r2sync.py push``), so a killed job loses at most the running unit.
Each unit JSON is written by :mod:`utils.gridrun` (skip-if-exists resume).
``summarize`` on twin P cases: the variance ratio leaves out coordinates at a
cap or edge at any seed's estimate or the truth (``calibration.capped_coords``)
and A3 lists those groups apart from the conservative (< 1/3) and
overconfident (> 3) failures.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.gridrun import Unit, add_gridrun_args, run_grid, unit_path  # noqa: E402

OUT = Path("results/likelihood_revision/twins")
FITS = Path("results/likelihood_revision/fits")
TWIN_CASES = ("d3set", "nov18", "md2")  # submission order: smallest first
REAL_CASES = ("md2", "d3set", "nov18", "nov22")
TWIN_ARMS = ("O0", "CW", "SL", "SL2")
REAL_ARMS = ("O0", "CW", "SL", "SL2")
SEEDS = tuple(range(8))
#: Seeds whose lbfgs endpoint gets a full FD Hessian (seed 0's serves every seed).
HESS_SEEDS = (0, 1)
RESTARTS = (1, 2, 3)
#: Arms that also fit restarts 1-3 on seed 0 (recovery from a perturbed start).
RESTART_ARMS = ("O0", "SL2")
#: Arms that also fit twin B on seed 0 (P1e: the amplitude process from SL).
VARIANT_B_ARMS = ("SL",)
#: Per-fit deadline of a twin fit on an A100-class GPU.
TWIN_DEADLINE_S = dict(d3set=30 * 60.0, d3hover=30 * 60.0, nov18=60 * 60.0, md2=120 * 60.0)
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
#: ``recover`` (added 2026-12-03): twin S (sanitized truth), seed 0, every
#: optimiser from the real fits' data-driven start (restart 0) and the spec's
#: perturbed starts 1-3; per-fit deadlines on an A100-class GPU.
RECOVER_VARIANT = "S"
RECOVER_ARMS = ("O0", "SL2")
RECOVER_OPTIMISERS = ("lbfgs", "adam")
RECOVER_RESTARTS = (0, 1, 2, 3)
RECOVER_DEADLINE_S = dict(d3set=45 * 60.0, nov18=60 * 60.0, md2=120 * 60.0)
#: (key, column label) of the recovery table.
RECOVERY_METRICS = (
    ("d_objective", "Δobj"),
    ("d_fn_db", "D_fn dB"),
    ("b0", "b0"),
    ("b1", "b1"),
    ("log_static", "ln s"),
    ("alpha_a", "α_a"),
    ("log_sigma_nu80", "ln σν(80)"),
    ("a_sigma", "a_σ"),
    ("floor_med_db", "floor med"),
    ("floor_max_db", "floor max"),
    ("lines_med_db", "lines"),
    ("log_s2p_med", "ln σ²φ"),
    ("log_w_med", "ln Wφ"),
    ("n_capped", "caps"),
)
_STOP_SHORT = dict(rtol="R", max_iter="M", deadline="D", steps="S", line_search_failed="L",
                   nonfinite="N", step_tolerance="T")  # fmt: skip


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


#: Seconds between the publishing checks of a ``--push`` run.
PUSH_EVERY_S = 60.0


def _state(out: Path) -> tuple[int, float]:
    files = [p for p in out.rglob("*") if p.is_file()] if out.exists() else []
    return len(files), max((p.stat().st_mtime for p in files), default=0.0)


def _prefetch(cases: list[str]) -> None:
    """Download and verify each case's inputs once in the parent: parallel workers
    fetching the same file race (D3SET ``drone.wav`` failed its byte check)."""
    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import twin as T

    for case in cases:
        if f"incumbents/{case}.json" in D.inputs_manifest()["r2_files"]:
            T.incumbent_payload(case)
        for split in ("fit", "heldout"):
            D.load_windows(case, split)


def _manifest(out: Path, case: str) -> Path:
    return out / "manifest" / f"{case}.json"


def _truths(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """``{case: truth record}`` of the twin P cases among ``args.cases``: the
    ``--truth-unit`` ones (written to their manifest, refused when the manifest
    names another truth) and those whose manifest exists in ``--out``."""
    from experiments.likelihood_revision import twin as T

    given = T.parse_truth_units(args.truth_unit or [])
    if set(given) - set(args.cases):
        raise SystemExit(
            f"--truth-unit for cases not in --cases: {sorted(set(given) - set(args.cases))}"
        )
    out: dict[str, dict[str, Any]] = {}
    for case in args.cases:
        path = _manifest(args.out, case)
        have = json.loads(path.read_text()) if path.exists() else None
        if case not in given:
            if have is not None:
                out[case] = have
            continue
        rec = T.fit_truth(case, given[case], args.fits)
        if have is not None and (have["unit"], have["sha256"]) != (rec["unit"], rec["sha256"]):
            raise SystemExit(
                f"{path} names truth {have['unit']} (sha256 {have['sha256'][:12]}) for {case}, "
                f"not {rec['unit']} (sha256 {rec['sha256'][:12]}): use another --out"
            )
        if have is None and not args.list:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rec, indent=1))
            if args.push:
                _push(path)
        out[case] = rec
    return out


def _twin_params(rec: dict[str, Any] | None) -> dict[str, Any]:
    """Unit params naming a case's twin P truth (``{}`` for the incumbent twins)."""
    if rec is None:
        return {}
    return dict(truth=rec["path"], truth_sha256=rec["sha256"], truth_unit=rec["unit"])


def _twin_spec(variant: str, seed: int, tw: Mapping[str, Any]) -> Any:
    from experiments.likelihood_revision import twin as T

    return T.TwinSpec(variant, seed, truth=str(tw.get("truth") or ""),
                      truth_sha256=str(tw.get("truth_sha256") or ""))  # fmt: skip


def _twin_qsl(cc: Any, arm: str, planted: dict[str, Any], label: str) -> dict[str, Any] | None:
    """A QSL arm's dispersion record on a twin: measured on the twin case ``cc``
    at its truth ``planted`` (the twin's pilot); ``None`` for other arms."""
    from experiments.likelihood_revision import objective as O
    from experiments.likelihood_revision import twin as T

    if not O.ARM_SPEC[arm]["qsl"]:
        return None
    pilot = O.Fit.from_payload(cc, O.pilot_arm(planted), planted)
    return dict(pilot_unit=f"twin-truth:{label}", pilot_payload_sha256=T.payload_sha256(planted),
                pilot_arm=pilot.arm, **O.measure_qsl(pilot))  # fmt: skip


def _run(units: list[Unit], worker: Any, out: Path, args: argparse.Namespace) -> int:
    """One gridrun over all units (``--jobs`` spawned workers sharing the job's
    GPU; the inputs prefetched first). With ``--push`` a thread publishes the
    stage directory whenever a unit has landed (checked every
    :data:`PUSH_EVERY_S`) and once at the end, so a killed job loses at most the
    running units."""
    if args.list:
        for u in units:
            print(u.uid)
        return 0
    if args.jobs > 1 and units:
        _prefetch(sorted({str(u.params.get("case", u.uid.split("__")[0])) for u in units}))
    stop = threading.Event()

    def pusher() -> None:
        seen = _state(out)
        while not stop.wait(PUSH_EVERY_S):
            now = _state(out)
            if now != seen:
                _push(out)
                seen = _state(out)

    thread = threading.Thread(target=pusher, daemon=True) if args.push else None
    if thread is not None:
        thread.start()
    try:
        res = run_grid(
            units,
            worker,
            out,
            jobs=args.jobs,
            resume=not args.no_resume,
            mp_context="spawn",
            summary_name="grid_summary.json",
        )
    finally:
        if thread is not None:
            stop.set()
            thread.join()
            _push(out)
    return res.exit_code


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
    spec = _twin_spec(variant, seed, prm)
    dev = _device(prm["device"])
    t0 = time.perf_counter()
    cc = D.build_case(case, "fit", device=dev, twin=spec)
    t_build = time.perf_counter() - t0
    # the truth as the forward reads it: its floor in the twin case's measured coordinates
    planted = T.planted_payload(T.truth_payload(case, spec), cc)
    truth_label = str(prm.get("truth_unit") or f"{variant}{seed}")
    qsl = _twin_qsl(cc, arm, planted, truth_label)
    truth = O.Fit.from_payload(cc, arm, planted, qsl=qsl)
    names = [(str(n), int(s)) for n, s in truth.names()]
    x_truth = truth.get_flat()
    obj_truth = float(truth.value_and_grad()[0])
    nat_truth, units = C.natural_vector(truth.payload(), names, x_truth)
    fit = truth if restart == 0 else O.Fit(cc, arm, init=OP.restart_init(cc, arm, restart), qsl=qsl)
    t1 = time.perf_counter()
    deadline = TWIN_DEADLINE_S[case] * float(prm.get("deadline_scale", 1.0))
    rec, x_mid, it_mid = _lbfgs_midpoint(OP, fit, deadline)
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
        twin=dict(variant=variant, seed=seed, **_twin_params_of(prm)),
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


def _twin_params_of(prm: Mapping[str, Any]) -> dict[str, Any]:
    return {k: prm[k] for k in ("truth", "truth_sha256", "truth_unit") if k in prm}


def cmd_fit(args: argparse.Namespace) -> int:
    git = _git()
    truths = _truths(args)
    units = []
    for case in args.cases:
        rec = truths.get(case)
        for arm in args.arms:
            if rec is not None:  # twin P: seeds from the truth, restarts on seed 0, every arm
                starts = [(s, 0, "P") for s in args.seeds] + [(0, r, "P") for r in args.restarts]
            else:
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
                            deadline_scale=args.deadline_scale,
                            threads=args.threads,
                            git=git,
                            **_twin_params(rec),
                        ),
                    )
                )
    units = _only(units, args.only)
    if args.redo_without_midpoint and not args.list:
        # units fitted before the 50 % checkpoint existed run again (resume skips the rest)
        for u in units:
            p = unit_path(args.out / "fit", u.uid)
            if p.exists() and "midpoint" not in json.loads(p.read_text()):
                print(f"{u.uid}: no midpoint record; refitting", flush=True)
                p.unlink()
    return _run(units, _fit_worker, args.out / "fit", args)


# ── Hessian + sandwich at an optimum ─────────────────────────────────────────


def _curvature(fit: Any, rel_step: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """FD Hessian of the full objective and of the prior alone (``fit.prior_grad``),
    the sandwich against ``H_data = H - H_prior``, at ``fit``'s current point:
    the JSON record (with :func:`calibration.spectrum_report` of ``H`` and of
    ``H_data``) and the arrays. Shrinkage uses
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
        spectrum=C.spectrum_report(H, names),
        spectrum_data=C.spectrum_report(H - Hp, names),
    )
    return rec, dict(H=H, H_prior=Hp, J=sw["J"], Hinv=hinv)


def _save_arrays(out: Path, uid: str, arrays: dict[str, Any]) -> str:
    import numpy as np

    path = out / "arrays" / f"{uid}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return str(path)


def _rebuild(row: dict[str, Any], dev: Any) -> Any:
    """The fit of a twin fit unit at its endpoint, on its twin's audio."""
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import objective as O

    tw = row.get("twin") or dict(variant="A", seed=row["seed"])
    cc = D.build_case(
        row["case"], "fit", device=dev, twin=_twin_spec(str(tw["variant"]), int(tw["seed"]), tw)
    )
    fit = O.Fit.from_payload(cc, row["arm"], row["payload"])
    if [list(n) for n in fit.names()] != [list(n) for n in row["names"]]:
        raise RuntimeError(f"{row['uid']}: parameter layout differs from the fit unit")
    fit.set_flat(torch.tensor(row["flat"], dtype=torch.float64, device=dev))
    return fit


def _hess_worker(unit: Unit) -> dict[str, Any]:
    import torch

    prm = unit.params
    torch.set_num_threads(int(prm["threads"]))
    row = json.loads(Path(prm["fit_json"]).read_text())
    dev = _device(prm["device"])
    t0 = time.perf_counter()
    fit = _rebuild(row, dev)
    t_build = time.perf_counter() - t0
    rec, arrays = _curvature(fit, float(prm["rel_step"]))
    rec.update(
        uid=unit.uid,
        case=row["case"],
        arm=row["arm"],
        seed=int(row["seed"]),
        restart=int(row["restart"]),
        twin=row.get("twin"),
        arrays=_save_arrays(Path(prm["out"]), unit.uid, arrays),
        timings=dict(build_s=t_build, wall_s=time.perf_counter() - t0),
        device=str(dev),
        git=prm["git"],
    )
    return rec


def cmd_hess(args: argparse.Namespace) -> int:
    git = _git()
    truths = _truths(args)
    out = args.out / "hess"
    units = []
    for case in args.cases:
        variant = "P" if case in truths else "A"
        for arm in args.arms:
            for seed in args.seeds:
                uid = _uid(case, arm, seed, 0, variant)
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


# ── polish: chord Newton from the lbfgs endpoint ─────────────────────────────


def _polish_worker(unit: Unit) -> dict[str, Any]:
    """:func:`calibration.chord_newton` with seed 0's Hessian (``hess`` arrays)
    from a fit unit's lbfgs endpoint, then the time-block sandwich at the
    polished point against the same Hessian."""
    import numpy as np
    import torch

    from experiments.likelihood_revision import calibration as C

    prm = unit.params
    torch.set_num_threads(int(prm["threads"]))
    row = json.loads(Path(prm["fit_json"]).read_text())
    hrec = json.loads(Path(prm["hess_json"]).read_text())
    arr = np.load(Path(prm["out"]).parent / "hess" / "arrays" / f"{hrec['uid']}.npz")
    H, Hp = arr["H"], arr["H_prior"]
    dev = _device(prm["device"])
    t0 = time.perf_counter()
    fit = _rebuild(row, dev)
    names = [(str(n), int(s)) for n, s in fit.names()]
    t_build = time.perf_counter() - t0

    def natural(f: Any) -> Any:
        return C.natural_vector(f.payload(), names, f.get_flat())[0]

    t1 = time.perf_counter()
    pol = C.chord_newton(fit, H, natural=natural)
    t_pol = time.perf_counter() - t1
    pv = C.effective_prior_var(_np(fit.prior_var()), Hp)
    sw = C.sandwich(fit, H, H_data=H - Hp, prior_var=pv)
    pay = fit.payload()
    x = fit.get_flat()
    nat, _ = C.natural_vector(pay, names, x)
    return dict(
        uid=unit.uid,
        case=row["case"],
        arm=row["arm"],
        seed=int(row["seed"]),
        restart=int(row["restart"]),
        twin=row.get("twin"),
        hessian_uid=hrec["uid"],
        names=names,
        ok=bool(pol["n_steps"] > 0 and math.isfinite(pol["objective_after"])),
        polish=pol,
        flat=_np(x),
        natural=nat.tolist(),
        objective=float(pol["objective_after"]),
        objective_lbfgs=float(row["objective"]),
        se2_claimed=[float(v) for v in sw["Hinv"].diagonal()],
        se2_sandwich=[float(v) for v in sw["V"].diagonal()],
        sandwich=dict(
            n_blocks=sw["n_blocks"],
            n_dropped=sw["n_dropped"],
            trace_ratio=sw["trace_ratio"],
            groups=sw["groups"],
        ),
        sl=pay.get("sl"),
        timings=dict(build_s=t_build, polish_s=t_pol, wall_s=time.perf_counter() - t0),
        device=str(dev),
        git=prm["git"],
    )


def cmd_polish(args: argparse.Namespace) -> int:
    """One unit per fit unit of the requested cases and arms (every seed, restart
    and twin variant) whose (case, arm) has a seed-0 ``hess`` record."""
    git = _git()
    truths = _truths(args)
    out = args.out / "polish"
    units = []
    for src in sorted((args.out / "fit" / "raw").glob("*.json")):
        case, arm = src.stem.split("__")[:2]
        if case not in args.cases or arm not in args.arms:
            continue
        variant = "P" if case in truths else "A"
        hj = args.out / "hess" / "raw" / f"{_uid(case, arm, 0, 0, variant)}.json"
        if not hj.exists():
            print(f"!! {src.stem}: no seed-0 Hessian at {hj}; skipped", flush=True)
            continue
        units.append(
            Unit(
                uid=src.stem,
                params=dict(
                    fit_json=str(src),
                    hess_json=str(hj),
                    out=str(out),
                    device=args.device,
                    threads=args.threads,
                    git=git,
                ),
            )
        )
    return _run(_only(units, args.only), _polish_worker, out, args)


# ── recover: a sensible truth (twin S) from the real-fit starts ─────────────


def _recovery_readout(fit: Any, pay: dict[str, Any], truth: Any, pay_t: dict[str, Any]) -> dict:
    """Errors of the fit against the twin's truth (both :class:`.objective.Fit`
    on the same case, so their floor means coincide): shared laws (signed),
    in-band floor controls, visible aero line levels and phase pedestal of the
    visible orders (visible at the truth: line over floor >= 3 dB on the fit
    frames, ``lr_fit._visible``), and the S1 cap count (``lr_fit._sense``)."""
    import lr_fit as LF
    import numpy as np

    cc = fit.case
    pr, pt = pay["params"], pay_t["params"]
    exp_k, fl_k = LF._order_sums(truth, truth.expected_mic_mean(), truth.floor_mic_mean())
    vis = LF._visible(exp_k, fl_k, int(pay_t["pool"]["k_max"]))
    vi = np.asarray(vis, dtype=np.int64) - 1
    lo, hi = (float(v) for v in cc.meta["band_hz"])
    f_ctrl = np.asarray(pr["floor"]["ctrl_hz"], dtype=np.float64)
    in_band = (f_ctrl >= lo) & (f_ctrl <= hi)
    d_floor = np.abs(
        np.asarray(pr["floor"]["ctrl_db"], dtype=np.float64)
        - np.asarray(pt["floor"]["ctrl_db"], dtype=np.float64)
    )[in_band]

    def arr(p: dict[str, Any], *keys: str) -> Any:
        v: Any = p
        for k in keys:
            v = v[k]
        return np.asarray(v, dtype=np.float64)

    d_lines = np.abs(arr(pr, "profile_aero_db") - arr(pt, "profile_aero_db"))[..., vi]
    d_s2 = np.abs(np.log(arr(pr, "pedestal", "sigma2_phase") / arr(pt, "pedestal", "sigma2_phase")))
    d_w = np.abs(
        np.log(arr(pr, "pedestal", "width_phase_hz") / arr(pt, "pedestal", "width_phase_hz"))
    )
    row = dict(payload=pay, readouts=dict(band_hz=cc.meta["band_hz"],
                                          floor_check=dict(model_minus_gap_db=[]),
                                          min_rotor_rps=float(np.min(cc.frame_rps))))  # fmt: skip
    sense = LF._sense(row, vis)

    def med(x: Any) -> float | None:
        return float(np.median(x)) if np.size(x) else None

    sh, sht = pr["shaft"], pt["shaft"]
    return dict(
        b0=float(pr["floor"]["b0"]) - float(pt["floor"]["b0"]),
        b1=float(pr["floor"]["b1"]) - float(pt["floor"]["b1"]),
        log_static=math.log(pr["floor"]["static_rel"] / pt["floor"]["static_rel"]),
        alpha_a=float(pr["alpha_aero"]) - float(pt["alpha_aero"]),
        # sigma_nu is stated at f_ref = 80 rev/s (payload shaft.f_ref_rev_s)
        log_sigma_nu80=math.log(sh["sigma_nu_rad_s"] / sht["sigma_nu_rad_s"])
        + float(sh["a_sigma"]) * math.log(80.0 / float(sh["f_ref_rev_s"]))
        - float(sht["a_sigma"]) * math.log(80.0 / float(sht["f_ref_rev_s"])),
        a_sigma=float(sh["a_sigma"]) - float(sht["a_sigma"]),
        floor_med_db=med(d_floor),
        floor_max_db=float(d_floor.max()) if d_floor.size else None,
        lines_med_db=med(d_lines),
        log_s2p_med=med(d_s2[vi]),
        log_w_med=med(d_w[vi]),
        n_capped=int(sense["n_capped"]),
        cap_hits=sense["s1_hits"],
        n_visible=int(vi.size),
        visible_orders=[int(k) for k in vis],
    )


def _recover_worker(unit: Unit) -> dict[str, Any]:
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import objective as O
    from experiments.likelihood_revision import optim as OP
    from experiments.likelihood_revision import twin as T

    prm = unit.params
    torch.set_num_threads(int(prm["threads"]))
    case, arm, opt, restart = prm["case"], prm["arm"], prm["optimiser"], int(prm["restart"])
    dev = _device(prm["device"])
    t0 = time.perf_counter()
    cc = D.build_case(case, "fit", device=dev, twin=T.TwinSpec(RECOVER_VARIANT, 0))
    planted = T.planted_payload(T.variant_payload(T.incumbent_payload(case), RECOVER_VARIANT), cc)
    qsl = _twin_qsl(cc, arm, planted, f"{RECOVER_VARIANT}0")
    truth = O.Fit.from_payload(cc, arm, planted, qsl=qsl)
    x_truth = truth.get_flat()
    obj_truth = float(truth.value_and_grad()[0])
    pay_truth = truth.payload()
    t_build = time.perf_counter() - t0
    # restart 0: the data-driven start of the real fits; 1-3: the spec's perturbed starts
    fit = O.Fit(cc, arm, init=OP.restart_init(cc, arm, restart), qsl=qsl)
    t1 = time.perf_counter()
    deadline = RECOVER_DEADLINE_S[case] * float(prm["deadline_scale"])
    rec = OP.run(fit, opt, deadline_s=deadline)
    fit.record = {k: v for k, v in rec.items() if k != "trace"}
    t_fit = time.perf_counter() - t1
    pay = fit.payload()
    x = fit.get_flat()
    d_fn = _spectrum_rms_db(fit, x_truth, x)
    return dict(
        uid=unit.uid,
        case=case,
        arm=arm,
        optimiser=opt,
        restart=restart,
        twin=dict(variant=RECOVER_VARIANT, seed=0),
        objective=float(rec["final_objective"]),
        objective_truth=obj_truth,
        d_objective=float(rec["final_objective"]) - obj_truth,
        d_fn_db=d_fn,
        termination=rec["termination"],
        converged=bool(rec["converged"]),
        record={k: v for k, v in rec.items() if k != "trace"},
        trace=rec["trace"],
        errors=_recovery_readout(fit, pay, truth, pay_truth),
        names=[(str(n), int(s)) for n, s in fit.names()],
        flat=_np(x),
        flat_truth=_np(x_truth),
        payload=pay,
        payload_truth=pay_truth,
        planted_payload=planted,
        timings=dict(build_s=t_build, fit_s=t_fit, wall_s=time.perf_counter() - t0),
        device=str(dev),
        git=prm["git"],
    )


def cmd_recover(args: argparse.Namespace) -> int:
    git = _git()
    units = [
        Unit(
            uid=f"{case}__{arm}__{opt}__v{RECOVER_VARIANT}__r{r}",
            params=dict(
                case=case,
                arm=arm,
                optimiser=opt,
                restart=r,
                device=args.device,
                deadline_scale=args.deadline_scale,
                threads=args.threads,
                git=git,
            ),
        )  # fmt: skip
        for case in args.cases
        for arm in args.arms
        for opt in RECOVER_OPTIMISERS
        for r in RECOVER_RESTARTS
    ]
    return _run(_only(units, args.only), _recover_worker, args.out / "recover", args)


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
    inc = T.incumbent_payload(prm["case"])
    fit = O.Fit.from_payload(cc, prm["arm"], inc, qsl=_twin_qsl(cc, prm["arm"], inc, "A0"))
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


def _recovery_summary(out: Path) -> dict[str, Any]:
    """``{case: {arm: {optimiser: {restarts: {r: metrics}, spread: {metric: max - min}}}}}``
    of the ``recover`` units (:data:`RECOVERY_METRICS`)."""
    if not (out / "recover").exists():
        return {}
    order = {c: i for i, c in enumerate(TWIN_CASES)}
    res: dict[str, Any] = {}
    rows = sorted(_load(out / "recover"), key=lambda r: (order.get(r["case"], 99), r["arm"]))
    for r in rows:
        m = dict(r["errors"], d_objective=r["d_objective"], d_fn_db=r["d_fn_db"],
                 termination=r["termination"], iterations=r["record"]["iterations"])  # fmt: skip
        cell = res.setdefault(r["case"], {}).setdefault(r["arm"], {})
        cell.setdefault(r["optimiser"], dict(restarts={}, spread={}))["restarts"][
            str(r["restart"])
        ] = m
    for arms in res.values():
        for opts in arms.values():
            for c in opts.values():
                c["restarts"] = dict(sorted(c["restarts"].items()))
                for key, _ in RECOVERY_METRICS:
                    v = [x[key] for x in c["restarts"].values() if x.get(key) is not None]
                    c["spread"][key] = float(max(v) - min(v)) if len(v) > 1 else None
    return res


def _top(d: dict[str, float], n: int = 3) -> dict[str, float]:
    """The ``n`` largest finite entries of ``d``."""
    items = [(k, v) for k, v in d.items() if v is not None and math.isfinite(v)]
    return dict(sorted(items, key=lambda kv: -kv[1])[:n])


def _trace_diag(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """lbfgs trace diagnostics over the truth-start fits of one (case, arm):
    iterations, termination counts, ``max|g|`` at stop, the median per movement
    group of the last-10 % movement (natural units, :mod:`.optim`), and the
    midpoint record (rms dB of the mic-mean expected spectrum between the 50 %
    iterate and the end, and the largest flat-coordinate change per group)."""
    from collections import Counter

    mv: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for k, v in r["optimiser"].get("convergence", {}).get("movement", {}).items():
            mv[k].append(v)
    mids = [r for r in rows if r.get("midpoint")]
    s0 = next((r for r in rows if int(r["seed"]) == 0), None)
    return dict(
        n=len(rows),
        iterations_median=_median([float(r["optimiser"]["iterations"]) for r in rows]),
        terminations=dict(Counter(r["termination"] for r in rows)),
        n_converged=sum(bool(r["converged"]) for r in rows),
        gmax_stop_median=_median([float(r["optimiser"]["final_gmax"]) for r in rows]),
        s_per_eval_median=_median([float(r["optimiser"]["s_per_eval"]) for r in rows]),
        movement_last10_median={k: _median(v) for k, v in mv.items()},
        n_midpoint=len(mids),
        mid_spectrum_rms_db_median=_median([r["midpoint"]["spectrum_rms_db"] for r in mids]),
        mid_spectrum_rms_db_max=max((r["midpoint"]["spectrum_rms_db"] for r in mids), default=None),
        mid_flat_change_median={
            g: _median([r["midpoint"]["group_max_abs_change"][g] for r in mids])
            for g in (mids[0]["midpoint"]["group_max_abs_change"] if mids else {})
        },
        seed0_midpoint=(s0 or {}).get("midpoint", {}).get("spectrum_rms_db"),
    )


def _polish_diag(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Chord-Newton polish over the truth-start fits of one (case, arm)."""
    from collections import Counter

    ok = [p for p in recs if p["ok"]]
    groups = list(ok[0]["polish"]["change"]) if ok else []
    return dict(
        n=len(recs),
        n_ok=len(ok),
        terminations=dict(Counter(p["polish"]["termination"] for p in recs)),
        gain_median=_median([p["polish"]["gain"] for p in recs]),
        gain_max=max((p["polish"]["gain"] for p in recs), default=None),
        gmax_before_median=_median([p["polish"]["gmax_before"] for p in recs]),
        gmax_after_median=_median([p["polish"]["gmax_after"] for p in recs]),
        gmax_drop_median=_median([p["polish"]["gmax_drop"] for p in recs]),
        change_max_abs_median={
            g: _median([p["polish"]["change"][g]["max_abs"] for p in ok]) for g in groups
        },
        change_median_abs_median={
            g: _median([p["polish"]["change"][g]["median_abs"] for p in ok]) for g in groups
        },
    )


def _group_se_agreement(se2_a: Any, se2_b: Any, names: Any, ident: Any) -> dict[str, float]:
    """Per group the median over identified coordinates of ``se_b / se_a``."""
    import numpy as np

    from experiments.likelihood_revision import calibration as C

    r = np.sqrt(np.asarray(se2_b, dtype=float) / np.asarray(se2_a, dtype=float))
    return {
        g: float(np.median(r[sl][ident[sl]]))
        for g, sl in C.group_slices(names).items()
        if ident[sl].any()
    }


def _sl_table(frow: dict[str, Any], sl: dict[str, Any]) -> dict[str, Any]:
    """Line-class level hyperparameters, the derived ``sigma2_A``/``gamma_A`` and
    the planted ones of one SL fit (P1e)."""
    import numpy as np

    from experiments.likelihood_revision import calibration as C
    from experiments.likelihood_revision import groups as GR

    n_line = len(GR.ORDER_GROUPS)
    fitted = {
        "sigma2_amp": [np.nan if v is None else v for v in sl["sigma2_A"][:n_line]],
        "gamma_amp_hz": [np.nan if v is None else v for v in sl["gamma_A_hz"][:n_line]],
    }
    planted = C.planted_by_class(frow["planted_pedestal"], int(frow["payload"]["pool"]["k_max"]))
    ok = [
        i
        for i in range(n_line)
        if np.isfinite(planted["sigma2_amp"][i]) and np.isfinite(fitted["sigma2_amp"][i])
    ]
    amp = C.p1e_amplitude(fitted, planted, classes=ok)
    return amp | dict(
        classes=ok,
        class_names=list(GR.CLASS_NAMES[:n_line]),
        v=sl["v_all"][:n_line],
        rho=sl["rho_all"][:n_line],
        phi=sl["phi"][:n_line],
    )


def summarize(out: Path) -> dict[str, Any]:
    """Twin summary on the POLISHED estimates (``polish`` records); a seed whose
    polish is missing or took no step keeps its lbfgs endpoint and is listed in
    ``caveats``. ``se^2 = diag(H^-1)`` of seed 0 for every seed (seed 1's
    Hessian reported as agreement); sandwich ratios at the polished points
    against seed 0's Hessian; recovery of the polished natural vectors."""
    import numpy as np

    from experiments.likelihood_revision import calibration as C

    fits = {r["uid"]: r for r in _load(out / "fit")}
    hess = {r["uid"]: r for r in _load(out / "hess")} if (out / "hess").exists() else {}
    pol = {r["uid"]: r for r in _load(out / "polish")} if (out / "polish").exists() else {}
    # twin P cases (their truth manifests); every other case is twin A
    mdir = out / "manifest"
    truths = {p.stem: json.loads(p.read_text()) for p in sorted(mdir.glob("*.json"))}

    def uid(case: str, arm: str, seed: int, restart: int) -> str:
        return _uid(case, arm, seed, restart, "P" if case in truths else "A")

    order = {c: i for i, c in enumerate(TWIN_CASES)} | {a: i for i, a in enumerate(TWIN_ARMS)}
    pairs = sorted(
        {(r["case"], r["arm"]) for r in fits.values()},
        key=lambda ca: (order.get(ca[0], 99), order.get(ca[1], 99), ca),
    )
    cells: dict[str, dict[str, Any]] = defaultdict(dict)
    vr_by_arm: dict[str, dict[str, Any]] = defaultdict(dict)
    basin_left: list[dict[str, Any]] = []
    caveats: list[str] = []
    est_by: dict[tuple[str, str], dict[int, Any]] = {}

    def polished(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        p = pol.get(row["uid"])
        return (p, True) if p is not None and p["ok"] else (row, False)

    for case, arm in pairs:
        seeds = [s for s in SEEDS if uid(case, arm, s, 0) in fits]
        f0 = [fits[uid(case, arm, s, 0)] for s in seeds]
        cell: dict[str, Any] = dict(seeds=seeds, n_seeds=len(seeds), trace=_trace_diag(f0))
        cells[case][arm] = cell
        p0 = [pol[r["uid"]] for r in f0 if r["uid"] in pol]
        if p0:
            cell["polish"] = _polish_diag(p0)
        h0, h1 = hess.get(uid(case, arm, 0, 0)), hess.get(uid(case, arm, 1, 0))
        if h0 is None:
            cell["missing"] = "no seed-0 Hessian"
            continue
        names = [tuple(n) for n in f0[0]["names"]]
        src = [polished(r) for r in f0]
        unpol = [r["uid"] for r, (_, ok) in zip(f0, src, strict=True) if not ok]
        cell["unpolished"] = unpol
        if unpol:
            caveats.append(f"{case} {arm}: lbfgs endpoint kept (polish failed/missing) for {unpol}")
        est = np.array([p["flat"] for p, _ in src])
        est_by[(case, arm)] = {s: est[i] for i, s in enumerate(seeds)}
        se2_0 = np.asarray(h0["se2"], dtype=float)
        pv = np.array([np.inf if v is None else v for v in h0["prior_var"]])
        shrink = se2_0 / pv
        ident = shrink < C.SHRINK_MAX
        capped = np.zeros(se2_0.size, dtype=bool)
        if case in truths:  # twin P: coordinates at a cap or edge at any estimate or the truth
            unc = bool(f0[0]["payload"].get("uncapped"))
            for nat in [p["natural"] for p, _ in src] + [f0[0]["natural_truth"]]:
                capped |= C.capped_coords(nat, names, uncapped=unc)
        # z: every seed's floor shape in seed 0's coordinates (each seed measures its own
        # mu_i, sigma_i; the control grid and its basis L are the same on every seed)
        floors = [r["payload"]["params"]["floor"] for r in f0]
        if any(f["ctrl_hz"] != floors[0]["ctrl_hz"] for f in floors):
            raise ValueError(f"{case} {arm}: the floor control grid differs between seeds")
        zsl = C.group_slices(names).get("z")
        sd_b = np.array([float(f["shape_sd_db"]) for f in floors])
        est_a3 = est
        if zsl is not None:
            zt = np.array([r["flat_truth"] for r in f0])[:, zsl]
            est_a3 = C.transport_floor_z(est, zt, sd_b, names)
        cell["floor_shape_sd_db"] = sd_b.tolist()
        vr = {}
        vr_raw_z = None
        if len(seeds) >= 3:
            vr = C.variance_ratio(est_a3, np.tile(se2_0, (len(seeds), 1)), names, pv,
                                  exclude=capped)  # fmt: skip
            vr_by_arm[arm][case] = vr
            if zsl is not None:  # diagnostic: the raw seed-coordinate z, not an A3 input
                nz = zsl.stop - zsl.start
                vr_raw_z = C.variance_ratio(est[:, zsl], np.tile(se2_0[zsl], (len(seeds), 1)),
                                            [("z", nz)], pv[zsl], exclude=capped[zsl])["z"]  # fmt: skip
        # diagnostic beside A3: empirical variance against diag(H+ H_data H+) at seed 0
        arr_path = out / "hess" / "arrays" / f"{uid(case, arm, 0, 0)}.npz"
        if len(seeds) >= 3 and arr_path.exists():
            arr = np.load(arr_path)
            ref = C.local_reference(arr["Hinv"], arr["H_prior"])
            cell["local_reference"] = dict(
                cap_mask="evaluated" if case in truths else "not evaluated (twin A)",
                groups=C.local_reference_ratio(est_a3, se2_0, ref, names, ident & ~capped),
            )
        else:
            cell["local_reference"] = dict(missing=f"no {arr_path.name} or < 3 seeds")
        # sandwich at every polished seed (seed 0/1 fall back to the hess record)
        sws = []
        for r, (p, ok) in zip(f0, src, strict=True):
            if ok:
                sws.append(dict(groups=p["sandwich"]["groups"], trace=p["sandwich"]["trace_ratio"],
                                se2=p["se2_sandwich"], polished=True))  # fmt: skip
            elif r["uid"] in hess:
                h = hess[r["uid"]]
                sws.append(dict(groups=h["groups"], trace=h["trace_ratio"],
                                se2=h["se2_sandwich"], polished=False))  # fmt: skip
            else:
                sws.append(None)
        n_sw = sum(s is not None for s in sws)
        if n_sw < len(seeds):
            caveats.append(f"{case} {arm}: sandwich at {n_sw}/{len(seeds)} seeds")
        rec_truth = [
            C.recovery(p["natural"], r["natural_truth"], names)
            for r, (p, _) in zip(f0, src, strict=True)
        ]
        restarts = {k: fits[uid(case, arm, 0, k)] for k in RESTARTS if uid(case, arm, 0, k) in fits}
        rs_src = {k: polished(row) for k, row in restarts.items()}
        rec_rs = {
            k: C.recovery(p["natural"], restarts[k]["natural_truth"], names)
            for k, (p, _) in rs_src.items()
        }
        agree = _group_se_agreement(se2_0, h1["se2"], names, ident) if h1 else {}
        groups: dict[str, Any] = {}
        for g, sl in C.group_slices(names).items():
            row: dict[str, Any] = dict(
                family=C.FAMILY.get(g, "other"),
                unit=f0[0]["units"].get(g, "coord"),
                n_coords=sl.stop - sl.start,
                n_identified=int(ident[sl].sum()),
                n_capped=int((ident & capped)[sl].sum()),
                shrinkage_median=float(np.median(shrink[sl])),
                se_seed1_over_seed0=agree.get(g),
            )
            if g in vr:
                row.update(variance_ratio=vr[g]["ratio"], vr_lo=vr[g]["lo"], vr_hi=vr[g]["hi"])
            if g == "z" and vr_raw_z is not None:
                row["variance_ratio_raw_z"] = vr_raw_z["ratio"]
            live = [s for s in sws if s is not None]
            row["sandwich_median_ratio"] = _median([s["groups"][g]["median_ratio"] for s in live])
            row["sandwich_median_ratio_identified"] = _median(
                [s["groups"][g]["median_ratio_identified"] for s in live]
            )
            row["sandwich_trace_ratio"] = _median([s["groups"][g]["trace_ratio"] for s in live])
            if row["family"] not in NO_TRUTH_FAMILIES:
                row["recovery_truth_median"] = _median([r[g]["median"] for r in rec_truth])
                row["recovery_truth_p90"] = _median([r[g]["p90"] for r in rec_truth])
                if rec_rs:
                    row["recovery_restarts_median"] = {
                        str(k): v[g]["median"] for k, v in rec_rs.items()
                    }
            groups[g] = row
        cell["groups"] = groups
        cell["sandwich_trace_ratio"] = _median([s["trace"] for s in sws if s is not None])
        cell["se_seed1_over_seed0_median"] = _median(list(agree.values()))
        cell["hessian"] = dict(
            seconds_median=_median([h["hessian"]["seconds"] for h in (h0, h1) if h]),
            n_grad=h0["hessian"]["n_grad"],
            check_disagreement_max=max(h["hessian"]["check_disagreement_max"] for h in (h0, h1) if h),
            asymmetry_max=max(h["hessian"]["asymmetry"] for h in (h0, h1) if h),
            n_dropped=h0["n_dropped"],
            p=int(se2_0.size),
        )  # fmt: skip
        cell["spectrum"] = {
            f"s{s}": dict(H=h.get("spectrum"), H_data=h.get("spectrum_data"))
            for s, h in ((0, h0), (1, h1))
            if h is not None
        }
        # basin: truth starts against the truth, restarts against seed 0's endpoint
        for r, (p, _), sw in zip(f0, src, sws, strict=True):
            if sw is None:
                continue
            dist = _basin(p["flat"], r["flat_truth"], sw["se2"], names, ident, truth=True)
            worst = max(dist.values()) if dist else 0.0
            if worst > BASIN_SE:
                basin_left.append(dict(uid=r["uid"], kind="truth start", max_group_se=worst,
                                       groups={g: v for g, v in dist.items() if v > BASIN_SE}))  # fmt: skip
        if seeds and seeds[0] == 0 and sws[0] is not None:
            p_ref = src[0][0]
            for k, (p, ok) in rs_src.items():
                gap = float(p["objective"]) - float(p_ref["objective"])
                dist = _basin(p["flat"], p_ref["flat"], sws[0]["se2"], names, ident, truth=False)
                worst = max(dist.values()) if dist else 0.0
                cell.setdefault("restarts", {})[str(k)] = dict(
                    objective_gap=gap, max_group_se=worst, polished=ok,
                    termination=restarts[k]["termination"],
                )  # fmt: skip
                if gap > BASIN_NATS or worst > BASIN_SE:
                    basin_left.append(dict(uid=restarts[k]["uid"], kind="restart",
                                           objective_gap=gap, max_group_se=worst,
                                           groups={g: v for g, v in dist.items() if v > BASIN_SE}))  # fmt: skip
        sl = C.group_slices(names).get("sl_common")  # the arms with common gains (SL2*)
        if sl is not None:
            # level.py order: [log v_c line, logit rho_c line, log v_c gap, logit rho_c gap]
            vc = np.exp(np.array([p["natural"] for p, _ in src])[:, sl][:, [0, 2]])
            cell["common_v"] = dict(
                per_kind_median=np.median(vc, axis=0).tolist(),
                per_kind_min=vc.min(axis=0).tolist(),
                per_kind_max=vc.max(axis=0).tolist(),
                kinds=["line", "gap"],
            )
    # prior-dominated under CW, data-dominated under O0
    shifts = []
    for case, arms in cells.items():
        if "groups" in arms.get("CW", {}) and "groups" in arms.get("O0", {}):
            for g, row in arms["CW"]["groups"].items():
                o = arms["O0"]["groups"].get(g)
                if o and row["shrinkage_median"] >= C.SHRINK_MAX > o["shrinkage_median"]:
                    shifts.append(dict(case=case, group=g, shrinkage_cw=row["shrinkage_median"],
                                       shrinkage_o0=o["shrinkage_median"]))  # fmt: skip
    # P1d, twin half: the common gains vanish and SL2 equals SL (polished, seed-0 se of SL)
    p1d_twin = {}
    for case, arms in cells.items():
        if case in truths:
            continue
        have = [a for a in ("SL", "SL2") if "groups" in arms.get(a, {})]
        if len(have) == 1:  # one side measured, the other not run: unscored
            p1d_twin[case] = {"status": "unscored", "pass": False, "measured_arms": have}
        if len(have) < 2:
            continue
        vc = arms["SL2"].get("common_v", {}).get("per_kind_median", [])
        se_sl = np.sqrt(np.asarray(hess[_uid(case, "SL", 0, 0)]["se2"], dtype=float))
        a_est, b_est = est_by[(case, "SL")], est_by[(case, "SL2")]
        sa = C.group_slices(fits[_uid(case, "SL", 0, 0)]["names"])
        sb = C.group_slices(fits[_uid(case, "SL2", 0, 0)]["names"])
        diffs = {}
        for g in arms["SL"]["groups"]:
            if g not in sb:
                continue
            d = [
                float(np.median(np.abs(a_est[s][sa[g]] - b_est[s][sb[g]]) / se_sl[sa[g]]))
                for s in sorted(set(a_est) & set(b_est))
            ]
            if d:
                diffs[g] = float(np.median(d))
        low = bool(vc) and all(v <= COMMON_V_LOW for v in vc)
        eq = bool(diffs) and all(v <= SL2_EQ_SE for v in diffs.values())
        p1d_twin[case] = {"status": "pass" if low and eq else "fail", "pass": low and eq,
                          "common_v_low": low, "sl2_equals_sl": eq,
                          "common_v": vc, "median_abs_diff_se": diffs}  # fmt: skip
    # P1e: SL calibrated on every group, and the amplitude process from twins A and B
    p1e = {}
    for case in sorted({c for c, _ in pairs if c not in truths}, key=lambda c: order.get(c, 99)):
        amp = {}
        for variant in ("A", "B"):
            frow = fits.get(_uid(case, "SL", 0, 0, variant))
            if frow is None:
                continue
            p, ok = polished(frow)
            sl = p.get("sl") if ok else frow["payload"].get("sl")
            if not sl:
                continue
            amp[variant] = _sl_table(frow, sl) | {"polished": ok}
            if not ok:
                caveats.append(f"{frow['uid']}: SL hyperparameters from the lbfgs endpoint")
        # a variant not fitted is unmeasured; a measured miss fails the case regardless
        st = C.combine_status(*(("pass" if amp[v]["pass"] else "fail") if v in amp else "unscored"
                                for v in ("A", "B")))  # fmt: skip
        p1e[case] = {"status": st, "pass": st == "pass", "amplitude": amp}
    sl_vr = C.a3_verdict(vr_by_arm.get("SL", {}))
    p1e_st = C.combine_status(sl_vr["status"], C.verdict_of(p1e)["status"])
    verdicts: dict[str, Any] = dict(
        P1c=C.p1c_verdict(vr_by_arm.get("O0", {}), vr_by_arm.get("CW", {})),
        A3={arm: C.a3_verdict(v) for arm, v in vr_by_arm.items()},
        P1d_twin=C.verdict_of(p1d_twin),
        P1e={"status": p1e_st, "pass": p1e_st == "pass", "variance_ratio": sl_vr, "amplitude": p1e},
    )
    if truths and all(c in truths for c in cells):  # a twin-P-only tree: A3 only
        for k in ("P1c", "P1d_twin", "P1e"):
            verdicts[k]["applicable"] = False
    return dict(
        cells=cells,
        truths=truths,
        recovery=_recovery_summary(out),
        verdicts=verdicts,
        prior_dominated_cw_data_o0=shifts,
        basin_left=basin_left,
        caveats=caveats,
        rules=dict(
            estimates="chord-Newton polished lbfgs endpoints (seed-0 Hessian); lbfgs endpoint "
            "where polish failed (caveats)",
            identified="se^2/prior_var < 0.5, se^2 = diag(H^-1) of seed 0",
            variance_ratio="median over identified coords of var_seeds(theta)/se^2_seed0, "
            "90% seed bootstrap; z columns in seed 0's floor coordinates "
            "(z*_0 + (zhat_i - z*_i) sigma_i/sigma_0, calibration.transport_floor_z), the raw "
            "seed-coordinate z ratio kept as variance_ratio_raw_z (diagnostic)",
            local_reference="diagnostic, not a gate: median over identified non-cap coords with "
            "diag(H+) > 0 and r > 1e-10 diag(H+) of var_seeds(theta)/r and of r/diag(H+), "
            "r = diag(H+ H_data H+) at seed 0 (calibration.local_reference); H_data may be "
            "indefinite, so r is no interval",
            sandwich="H^-1 J H^-1 at each polished seed against seed 0's H",
            band=list(C.BAND),
            common_v_low=COMMON_V_LOW,
            sl2_equals_sl_se=SL2_EQ_SE,
            p1e_factors=C.P1E_FACTORS,
            basin=f"median |theta-theta_ref|/se_sandwich over identified coords of a group > "
            f"{BASIN_SE} (ref: truth for truth starts, seed-0 endpoint for restarts), or restart "
            f"objective > seed-0 endpoint + {BASIN_NATS} nats",
        ),
    )


def _f(v: Any, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}g}" if abs(v) < 1e-2 or abs(v) >= 1e3 else f"{v:.{nd}f}"
    return str(v)


def _pf(v: dict[str, Any]) -> str:
    """PASS / FAIL / UNSCORED of a verdict (``status``; bare ``pass`` records are measured)."""
    return str(v.get("status", "pass" if v["pass"] else "fail")).upper()


def _fail(c: dict[str, Any]) -> str:
    return (
        ", failing " + ", ".join(f"{g} {_f(x)}" for g, x in c["failing"].items())
        if c["failing"]
        else ""
    )


def _shares(d: dict[str, float] | None, n: int = 3) -> str:
    return " ".join(f"{g} {v:.2f}" for g, v in _top(d or {}, n).items()) or "–"


_MOVE_SHORT = dict(levels_db="lev", floor_ctrl_db="floor", exponents="exp",
                   log_width_phase="lnW", log_sigma2_phase="lns2P", log_sigma_nu="lnσν",
                   log_s="lns", log_nu="lnν")  # fmt: skip


def _a3_split(c: dict[str, Any]) -> str:
    """A3 of one twin P case: failures by side, and the groups at a cap or edge."""

    def ratios(d: dict[str, float]) -> str:
        return ", ".join(f"{g} {_f(x)}" for g, x in d.items()) or "none"

    cap = ", ".join(f"{g} {k}/{n}" for g, (k, n) in c.get("at_cap", {}).items()) or "none"
    return (
        f" (conservative < 1/3: {ratios(c.get('conservative', {}))}; overconfident > 3: "
        f"{ratios(c.get('overconfident', {}))}; at a cap or edge, identified coords: {cap})"
    )


def summary_md(s: dict[str, Any]) -> str:
    v = s["verdicts"]
    L = ["# Likelihood revision — twin calibration", ""]
    L.append(
        "Estimates: lbfgs endpoints polished by chord Newton (seed-0 Hessian); se² = diag(H⁻¹) "
        "of seed 0; sandwich at the polished points. Cell = `identified/coords · variance ratio "
        "[90%] · sandwich median (identified) / trace · recovery median (natural units)`. The "
        "floor shape `z` is compared in seed 0's floor coordinates (every seed measures its own "
        "floor mean and scale); its raw seed-coordinate ratio is shown in brackets after `raw z`."
    )
    truths = s.get("truths") or {}
    if truths:
        L += ["", "Twin P (parametric bootstrap of a real fit) truths: " + "; ".join(
            f"{case} `{t['unit']}` (sha256 {t['sha256'][:12]})" for case, t in truths.items()
        ) + ". Their variance ratios leave out coordinates at a cap or edge at any seed's "
            "estimate or the truth (`n capped` in the cells)."]  # fmt: skip
    L += ["", "## Verdicts", ""]
    p_only = v["P1c"].get("applicable") is False
    if p_only:
        L.append("- **P1c, P1d (twin half), P1e**: not applicable on a twin-P-only tree (no "
                 "free-law O0/CW, twin A SL/SL2 or twin B cells); A3 only.")  # fmt: skip
    else:
        L.append(f"- **P1c** {_pf(v['P1c'])} (O0 ≥ 5 on line levels and laws: "
                 f"{_pf(v['P1c']['o0'])}; CW in [1/3, 3]: {_pf(v['P1c']['cw'])})")  # fmt: skip
        for case, c in v["P1c"]["o0"]["cases"].items():
            L.append(f"  - O0 {case}: {_pf(c)}{_fail(c)}")
    for arm, a in v["A3"].items():
        label = "A3 (identified groups not at a cap)" if truths else "A3"
        L.append(f"- **{label}** {arm}: {_pf(a)}; " + "; ".join(
            f"{case} {_pf(c)}" + (_a3_split(c) if case in truths else _fail(c))
            for case, c in a["cases"].items()))  # fmt: skip
    if not p_only:
        L.append(f"- **P1d (twin half)** {_pf(v['P1d_twin'])}; " + "; ".join(
            f"{case}: SL2 v_c (line, gap) {[_f(x, 3) for x in c['common_v']]} vanished "
            f"{c['common_v_low']}, SL2 = SL {c['sl2_equals_sl']}" if "common_v" in c
            else f"{case}: UNSCORED (only {', '.join(c['measured_arms'])} run)"
            for case, c in v["P1d_twin"]["cases"].items()))  # fmt: skip
        p1e = v["P1e"]
        L.append(f"- **P1e** {_pf(p1e)} (SL variance ratio: {_pf(p1e['variance_ratio'])}; "
                 + "; ".join(f"{case} {_pf(c)}{_fail(c)}"
                             for case, c in p1e["variance_ratio"]["cases"].items()) + "; "
                 + "; ".join(f"{case} amplitude {_pf(c)} ({', '.join(c['amplitude']) or 'none'} "
                             "fitted)" for case, c in p1e["amplitude"].items()) + ")")  # fmt: skip
    L.append("")
    L.append("UNSCORED: a required side was not measured and no measured side fails; a "
             "measured failure of any side is FAIL.")  # fmt: skip
    if s["caveats"]:
        L += ["", "**Caveats.** " + " · ".join(s["caveats"])]
    for case, arms in s["cells"].items():
        live = [a for a, c in arms.items() if "groups" in c]
        if not live:
            continue
        gnames: list[str] = []
        for a in live:
            gnames += [g for g in arms[a]["groups"] if g not in gnames]
        L += ["", f"## {case}", "", "| group | unit | " + " | ".join(live) + " |",
              "|---|---|" + "---|" * len(live)]  # fmt: skip
        for g in gnames:
            cells = []
            unit = "–"
            for a in live:
                r = arms[a]["groups"].get(g)
                if r is None:
                    cells.append("")
                    continue
                unit = r["unit"]
                cells.append(
                    f"{r['n_identified']}/{r['n_coords']}"
                    + (f" ({r['n_capped']} capped)" if r.get("n_capped") else "")
                    + f" · {_f(r.get('variance_ratio'))} "
                    f"[{_f(r.get('vr_lo'))}–{_f(r.get('vr_hi'))}] · "
                    f"{_f(r['sandwich_median_ratio_identified'])}/{_f(r['sandwich_trace_ratio'])}"
                    f" · {_f(r.get('recovery_truth_median'))}"
                    + (
                        f" (raw z {_f(r['variance_ratio_raw_z'])})"
                        if "variance_ratio_raw_z" in r
                        else ""
                    )
                )
            L.append(f"| {g} | {unit} | " + " | ".join(cells) + " |")
    L += ["", "## Local reference (diagnostic, not the A3 gate)", "",
          "Empirical variance over seeds of the polished estimates against "
          "r = diag(H⁺ H_data H⁺) = diag(H⁺) − diag(H⁺ H_prior H⁺) at seed 0 (the local sampling "
          "variance of the penalised estimator at a fixed truth), beside r / diag(H⁺) (how much "
          "of the claimed variance the prior contributes). Retained = identified, not at a cap, "
          "diag(H⁺) > 0 and r > 1e-10 diag(H⁺); H_data may be indefinite, so r is no interval.",
          "", "| case · arm | caps | group | retained/eligible | var/r | r/claimed | dropped (r ≤ 0 or tiny; indices in summary.json) |",
          "|---|---|---|--:|--:|--:|---|"]  # fmt: skip
    for case, arms in s["cells"].items():
        for arm, c in arms.items():
            lr = c.get("local_reference")
            if not lr or "groups" not in lr:
                continue
            caps = "evaluated" if lr["cap_mask"] == "evaluated" else "not evaluated"
            for g, r in lr["groups"].items():
                if r["n_eligible"]:
                    L.append(f"| {case} · {arm} | {caps} | {g} | {r['n_retained']}/{r['n_eligible']} | "
                             f"{_f(r['empirical_over_reference'])} | {_f(r['reference_over_claimed'])} | "
                             f"{len(r['dropped'])} |")  # fmt: skip
    L += ["", "## Hessian spectra (seed 0) and softest directions", "",
          "Group shares: mean squared loading over the 10 softest positive directions. "
          "se s1/s0: median over identified coordinates of seed 1's se over seed 0's.", "",
          "| case · arm | λmax | λmin+ | cond | n<1e-8·max / n<0 | soft groups (H) | "
          "cond, n<1e-8 / n<0 (H_data) | soft groups (H_data) | se s1/s0 |",
          "|---|--:|--:|--:|--:|---|--:|---|--:|"]  # fmt: skip
    for case, arms in s["cells"].items():
        for arm, c in arms.items():
            sp = c.get("spectrum", {}).get("s0")
            if not sp or not sp["H"]:
                continue
            h, d = sp["H"], sp["H_data"]
            L.append(
                f"| {case} · {arm} | {_f(h['max_eigenvalue'], 3)} | "
                f"{_f(h['min_positive_eigenvalue'], 3)} | {_f(h['condition'], 3)} | "
                f"{h['n_below_rel']} / {h['n_negative']} | {_shares(h['soft_share'])} | "
                f"{_f(d['condition'], 3)}, {d['n_below_rel']} / {d['n_negative']} | "
                f"{_shares(d['soft_share'])} | {_f(c.get('se_seed1_over_seed0_median'))} |"
            )
    L += ["", "## lbfgs traces and polish", "",
          "Truth-start seeds. Last-10 % movement: median over seeds (natural units, optim groups). "
          "Mid→end: rms dB of the mic-mean expected spectrum between the 50 % iterate and the "
          "end (median over seeds with a midpoint, n) and the largest flat change (median). "
          "Polish: gain in nats (median/max), median max|g| before → after, median per-group "
          "max shift (natural units).", "",
          "| case · arm | its | stop | max\\|g\\| | last-10 % movement | mid→end spectrum dB "
          "(n) | mid→end flat change | polish gain | max\\|g\\| polished | polish shift |",
          "|---|--:|---|--:|---|--:|---|--:|---|---|"]  # fmt: skip
    for case, arms in s["cells"].items():
        for arm, c in arms.items():
            t, p = c["trace"], c.get("polish")
            mv = " ".join(f"{_MOVE_SHORT.get(k, k)} {_f(x)}"
                          for k, x in _top(t["movement_last10_median"], 4).items())  # fmt: skip
            stop = " ".join(f"{k}×{n}" for k, n in t["terminations"].items())
            pol = (
                (f"{_f(p['gain_median'])} / {_f(p['gain_max'])}",
                 f"{_f(p['gmax_before_median'])} → {_f(p['gmax_after_median'])}",
                 _shares(p["change_max_abs_median"]))
                if p else ("–", "–", "–")
            )  # fmt: skip
            L.append(
                f"| {case} · {arm} | {_f(t['iterations_median'], 4)} | {stop} | "
                f"{_f(t['gmax_stop_median'])} | {mv} | {_f(t['mid_spectrum_rms_db_median'], 3)} "
                f"({t['n_midpoint']}) | {_shares(t['mid_flat_change_median'])} | {pol[0]} | "
                f"{pol[1]} | {pol[2]} |"
            )
    if not p_only:
        L += ["", "## SL level hyperparameters, seed 0, twins A and B (line classes)", "",
              "| case · twin | classes | v | ρ | φ | σ²_A fitted / planted | γ_A Hz fitted / planted"
              " | P1e |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for case, c in p1e["amplitude"].items():
            for variant, a in c["amplitude"].items():
                idx = a["classes"]

                def col(xs: list[Any], ix: list[int] = idx) -> str:
                    return " ".join(_f(float(xs[i]), 2) for i in ix)

                fp = " ".join(
                    f"{_f(a['sigma2_amp']['fitted'][i], 2)}/{_f(a['sigma2_amp']['planted'][i], 2)}"
                    for i in idx
                )
                fg = " ".join(
                    f"{_f(a['gamma_amp_hz']['fitted'][i], 2)}/{_f(a['gamma_amp_hz']['planted'][i], 2)}"
                    for i in idx
                )
                L.append(
                    f"| {case} · {variant}{'' if a['polished'] else ' (unpolished)'} | "
                    f"{' '.join(a['class_names'][i].removeprefix('line_') for i in idx)} | "
                    f"{col(a['v'])} | {col(a['rho'])} | {col(a['phi'])} | {fp} | {fg} | {_pf(a)} |"
                )
    if s.get("recovery"):
        L += ["", "## Recovery of a sensible truth (twin S, seed 0)", "",
              "Per restart r0/r1/r2/r3 (r0 = the real fits' data-driven start), then (spread "
              "max − min). Δobj = final − truth objective (nats); D_fn = rms dB of the expected "
              "spectrum against the truth's on the fit frames; signed errors of b0, b1, ln s, α_a,"
              " ln σ_ν(80), a_σ; median / max |dB| of in-band floor controls; median |dB| of "
              "visible aero line levels; median |ln ratio| of σ²_φ, W_φ of visible orders; "
              "coordinates at a cap/edge. Stop: R rtol, M max_iter, D deadline, S steps, "
              "L line search, N nonfinite, T step tol.", "",
              "| case · arm · opt | stop | " + " | ".join(lab for _, lab in RECOVERY_METRICS)
              + " |", "|---|---|" + "--:|" * len(RECOVERY_METRICS)]  # fmt: skip
        for case, arms in s["recovery"].items():
            for arm, opts in arms.items():
                for opt, c in opts.items():
                    rs = c["restarts"]
                    stop = "".join(
                        _STOP_SHORT.get(rs[k]["termination"], "?") if k in rs else "·"
                        for k in map(str, RECOVER_RESTARTS)
                    )
                    cells = []
                    for key, _ in RECOVERY_METRICS:
                        vals = "/".join(
                            _f(rs[k][key]) if k in rs else "·" for k in map(str, RECOVER_RESTARTS)
                        )
                        cells.append(f"{vals} ({_f(c['spread'].get(key))})")
                    L.append(f"| {case} · {arm} · {opt} | {stop} | " + " | ".join(cells) + " |")
    L += ["", "## Restarts and basin", ""]
    for case, arms in s["cells"].items():
        for arm, c in arms.items():
            if c.get("restarts"):
                L.append(f"- {case} {arm} restarts (Δobjective nats, max group distance in "
                         "sandwich se): " + "; ".join(
                             f"r{k} {_f(r['objective_gap'])}, {_f(r['max_group_se'])}"
                             for k, r in c["restarts"].items()))  # fmt: skip
    left = [f"{b['uid']} ({b['kind']}: {_f(b['max_group_se'])} se, "
            f"{', '.join(b['groups']) or 'objective'})" for b in s["basin_left"]]  # fmt: skip
    L.append("- left the basin: " + ("; ".join(left) if left else "none"))
    if s["prior_dominated_cw_data_o0"]:
        L.append("- prior-dominated under CW, data-dominated under O0: " + "; ".join(
            f"{r['case']} {r['group']}" for r in s["prior_dominated_cw_data_o0"]))  # fmt: skip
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
    # the arrays (the expensive FD Hessian) land on disk before any readout
    saved = _save_arrays(Path(prm["out"]), unit.uid, arrays)
    held = C.held_laws(O.PINNED_LAWS) if fit.pinned else None
    laws = C.law_se(
        rec["flat"],
        rec["names"],
        arrays["Hinv"] @ arrays["J"] @ arrays["Hinv"],
        arrays["Hinv"],
        held=held,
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
        arrays=saved,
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
                f"| {k}{' (held)' if w.get('held') else ''} | {_f(w['value'], 4)} | "
                f"{_f(w['se_claimed'], 3)} | {_f(w['se_sandwich'], 3)} | "
                f"{_f(w['ratio'])} |"
                for k, w in c["laws"].items()
            ]
    return "\n".join(L) + "\n"


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, cases, arms, seeds in (
        ("probe", TWIN_CASES, TWIN_ARMS, SEEDS),
        ("fit", TWIN_CASES, TWIN_ARMS, SEEDS),
        ("hess", TWIN_CASES, TWIN_ARMS, HESS_SEEDS),
        ("polish", TWIN_CASES, TWIN_ARMS, SEEDS),
        ("summarize", TWIN_CASES, TWIN_ARMS, SEEDS),
        ("recover", TWIN_CASES, RECOVER_ARMS, SEEDS),
        ("real", REAL_CASES, REAL_ARMS, SEEDS),
    ):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, default=OUT)
        p.add_argument("--cases", nargs="+", default=list(cases))
        p.add_argument("--arms", nargs="+", default=list(arms))
        p.add_argument("--seeds", nargs="+", type=int, default=list(seeds))
        p.add_argument("--restarts", nargs="*", type=int, default=list(RESTARTS))
        p.add_argument("--only", nargs="*", help="unit ids to run (default: all)")
        p.add_argument("--device", default="auto")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--rel-step", type=float, default=1e-3)
        p.add_argument(
            "--deadline-scale",
            type=float,
            default=1.0,
            help="fit: multiply the per-fit deadline (packed jobs share one GPU)",
        )
        p.add_argument("--fits", type=Path, default=FITS)
        p.add_argument(
            "--truth-unit",
            action="append",
            metavar="[CASE=]UNIT",
            help="twin P: the real fit unit (--fits/raw/<UNIT>.json) whose payload is the "
            "truth of its case (repeat per case)",
        )
        p.add_argument("--push", action="store_true", help="r2sync push after every unit")
        p.add_argument(
            "--redo-without-midpoint",
            action="store_true",
            help="fit: refit units whose JSON has no 50 %% midpoint record",
        )
        p.add_argument("--list", action="store_true", help="print the unit ids and exit")
        add_gridrun_args(p, jobs=1)
    args = ap.parse_args()
    return dict(
        probe=cmd_probe,
        fit=cmd_fit,
        hess=cmd_hess,
        polish=cmd_polish,
        recover=cmd_recover,
        summarize=cmd_summarize,
        real=cmd_real,
    )[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
