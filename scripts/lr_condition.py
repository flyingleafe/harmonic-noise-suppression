"""Likelihood revision — numerical-conditioning diagnostic of the ``O0p`` L-BFGS
endpoints (one case, one arm; not a fitter, no new likelihood arm)::

    python scripts/r2sync.py pull likelihood_revision/twins2/real/raw/nov18__O0p.json \\
        likelihood_revision/twins2/real/arrays/nov18__O0p.npz \\
        likelihood_revision/fits/raw/nov18__O0p__lbfgs__r0.json \\
        likelihood_revision/fits/raw/nov18__O0p__lbfgs__r1.json \\
        likelihood_revision/fits/spectra/nov18__O0p__lbfgs__r0.npz \\
        likelihood_revision/fits/spectra/nov18__O0p__lbfgs__r1.npz
    python scripts/lr_condition.py --device cuda --push

Question: do the ``O0p`` L-BFGS fits stall (every endpoint at ``max_iter``,
floor controls still moving dB over the last 10 %) because of conditioning?
The objective, priors, bounds and data are exactly the fits'; only the
optimiser's initial inverse metric changes.

* Pilot curvature (not recomputed): the FD data-plus-prior Hessian ``H`` of
  ``lr_twin.py real`` at the case x arm's best fit unit,
  ``<pilot>/raw/nov18__O0p.json`` + ``<pilot>/arrays/nov18__O0p.npz``. Its
  parameter names, order and size must equal the rebuilt fit's.
* Metric (:func:`build_metric`), fixed before any continuation: ``H``
  symmetrised; ``d_i = sqrt(max(|H_ii|, 0.01))``; ``C = D^-1 H D^-1 = U diag(l)
  U'``; ``M = D^-1 U diag(1 / max(|l|, 0.01)) U' D^-1`` (SPD).
* Units ``<case>__<arm>__r<k>__{identity,metric}``: from the stored L-BFGS
  endpoint of restart ``k`` (0, 1), :func:`optim.run_lbfgs` with fresh history,
  at most ``--max-iter`` iterations; ``metric`` passes ``M`` as the initial
  inverse metric (``H0 = (s'y / y'My) M``), ``identity`` is the plain
  optimiser. Fit units carry no flat vector, so both arms of a restart start
  from the same payload reconstruction (:meth:`Fit.from_payload`; a saved
  ``flat`` would be used); its objective minus the stored final objective and
  its gradient are logged, so no unit claims to start at the exact stored
  endpoint. The plain ``f_{k-20} - f_k < 1e-10 |f_k|`` stop fires only when the
  spec's convergence test (10 %-window movement in natural units and relative
  objective change) also passes at that iterate (termination
  ``rtol+converged``); the step tolerance stays as in the fits.
* Per unit (``raw/<uid>.json``): termination, objective, ``max |g|``,
  ``|g|_2`` and ``sqrt(g'Mg)`` in the flat coordinates of the fits (start and
  end), evaluations, wall time, the convergence record, the 10 %-window and
  whole-run movement in natural units (every floor control in dB with the
  worst S3c-clean and worst overall, every order's ``ln W_phi``), the final
  payload and flat vector, the readouts of ``lr_fit.py`` (held-out V1-V4,
  floor check) and the spectra file ``spectra/<uid>.npz``.
* ``prep.json``: the pilot (source unit, FD record, dropped directions, cost),
  the metric's spectrum and construction time. ``summary.json``: per unit the
  key numbers and ``D_fn`` (rms dB, held-out and fit frames) between all final
  endpoints and against each unit's source endpoint.

Outputs under ``results/likelihood_revision/conditioning`` (``--push``: to R2
after every unit). A lower objective alone is not convergence.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path("results/likelihood_revision")
CASE, ARM = "nov18", "O0p"
RESTARTS = (0, 1)
METRICS = ("identity", "metric")
#: Floors of the metric construction (``|H_ii|`` and ``|l|``).
DIAG_FLOOR = EIG_FLOOR = 0.01


def build_metric(H: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """``M`` from a pilot Hessian (module docstring) and its record."""
    t0 = time.perf_counter()
    H = np.asarray(H, dtype=np.float64)
    asym = float(np.linalg.norm(H - H.T) / max(float(np.linalg.norm(H)), 1e-300))
    H = 0.5 * (H + H.T)
    hd = np.abs(np.diag(H))
    d = np.sqrt(np.maximum(hd, DIAG_FLOOR))
    C = H / np.outer(d, d)
    lam, U = np.linalg.eigh(0.5 * (C + C.T))
    w = 1.0 / np.maximum(np.abs(lam), EIG_FLOOR)
    Ud = U / d[:, None]
    M = (Ud * w) @ Ud.T
    M = 0.5 * (M + M.T)
    return M, dict(
        p=int(H.shape[0]),
        input_asymmetry=asym,
        diag_floor=DIAG_FLOOR,
        eig_floor=EIG_FLOOR,
        n_diag_floored=int(np.sum(hd < DIAG_FLOOR)),
        n_diag_negative=int(np.sum(np.diag(H) < 0.0)),
        n_eig_negative=int(np.sum(lam < 0.0)),
        n_eig_floored=int(np.sum(np.abs(lam) < EIG_FLOOR)),
        eig_C_min=float(lam.min()),
        eig_C_max=float(lam.max()),
        eig_C_abs_min=float(np.abs(lam).min()),
        eig_C_negative=[float(v) for v in lam[lam < 0.0]],
        cond_abs_C=float(np.abs(lam).max() / max(float(np.abs(lam).min()), 1e-300)),
        cond_metric_C=float(np.abs(lam).max() / max(float(np.abs(lam).min()), EIG_FLOOR)),
        seconds=time.perf_counter() - t0,
    )


def _lr_fit() -> Any:
    path = Path(__file__).resolve().parent / "lr_fit.py"
    spec = importlib.util.spec_from_file_location("lr_fit", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def _push(path: Path) -> None:
    r = subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(path)])
    if r.returncode:
        print(f"!! push {path} failed ({r.returncode})", flush=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _src_uid(restart: int) -> str:
    return f"{CASE}__{ARM}__lbfgs__r{restart}"


def _pilot(pilot_dir: Path) -> tuple[dict[str, Any], np.ndarray, Path]:
    rec_path = pilot_dir / "raw" / f"{CASE}__{ARM}.json"
    arr_path = pilot_dir / "arrays" / f"{CASE}__{ARM}.npz"
    if not rec_path.is_file() or not arr_path.is_file():
        raise SystemExit(
            f"no pilot Hessian {rec_path} + {arr_path} (lr_twin.py real for {CASE} {ARM}): "
            "this diagnostic never recomputes it"
        )
    rec = json.loads(rec_path.read_text())
    with np.load(arr_path) as z:
        H = np.asarray(z["H"], dtype=np.float64)
    return rec, H, arr_path


def _prep(args: argparse.Namespace, out: Path) -> tuple[dict[str, Any], np.ndarray]:
    """The pilot record and ``M`` (``prep.json``, written once and reused)."""
    rec, H, arr_path = _pilot(args.pilot)
    names = [(str(n), int(s)) for n, s in rec["names"]]
    p = sum(s for _, s in names)
    if H.shape != (p, p):
        raise SystemExit(f"pilot H {H.shape} does not match its {p} named coordinates")
    M, minfo = build_metric(H)
    hess = rec["hessian"]
    src = rec.get("source") or {}
    sha = _sha256(arr_path)
    prep: dict[str, Any] = dict(
        case=CASE,
        arm=ARM,
        pilot=dict(
            json=str(args.pilot / "raw" / f"{CASE}__{ARM}.json"),
            arrays=str(arr_path),
            arrays_sha256=sha,
            uid=rec.get("uid"),
            git=rec.get("git"),
            device=rec.get("device"),
            source=src,
            source_unit=Path(str(src.get("path", ""))).stem or None,
            names=names,
            p=p,
            flat=rec["flat"],
            fd=dict(
                rel_step=hess.get("rel_step"),
                n_grad=hess.get("n_grad"),
                check_coords=hess.get("check_coords"),
                check_disagreement_max=hess.get("check_disagreement_max"),
                check_disagreement_median=hess.get("check_disagreement_median"),
                asymmetry=hess.get("asymmetry"),
            ),
            cost=dict(
                hessian_s=hess.get("seconds"),
                prior_hessian_s=hess.get("prior_seconds"),
                sandwich_s=hess.get("sandwich_seconds"),
                n_grad=hess.get("n_grad"),
                wall_s=(rec.get("timings") or {}).get("wall_s"),
                build_s=(rec.get("timings") or {}).get("build_s"),
            ),
            sandwich_dropped_directions=rec.get("n_dropped"),
            min_eigenvalue=rec.get("min_eigenvalue"),
            spectrum=rec.get("spectrum"),
        ),
        metric=minfo,
        git=_git(),
    )
    path = out / "prep.json"
    if path.is_file():
        have = json.loads(path.read_text())
        if have["pilot"]["arrays_sha256"] != sha:
            raise SystemExit(f"{path} was built from another pilot H: use another --out")
    else:
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(prep, indent=1))
    return prep, M


def _move(a: dict[str, np.ndarray], b: dict[str, np.ndarray], clean: Any) -> dict[str, Any]:
    """Movement ``a -> b`` in natural units: the groups of ``optim``, every floor
    control (dB) with the worst clean and worst overall, every order's ``ln W``."""
    from experiments.likelihood_revision import optim as OP

    fl = np.abs(b["floor_ctrl_db"] - a["floor_ctrl_db"])
    out: dict[str, Any] = dict(
        groups=OP._movement(a, b),
        floor_ctrl_db=fl.tolist(),
        floor_all_max_db=float(fl.max()),
        floor_clean_max_db=None,
    )
    if clean is not None and len(clean) == fl.size and any(clean):
        out["floor_clean_max_db"] = float(fl[np.asarray(clean, dtype=bool)].max())
    for key in ("log_width_phase", "log_sigma2_phase"):
        if key in a and key in b:
            v = np.abs(b[key] - a[key])
            out[key] = v.tolist()
            out[f"{key}_max"] = float(v.max())
    return out


def _gnorms(g: Any, M: Any) -> dict[str, float]:
    return dict(
        gmax=float(g.abs().max()),
        g2=float(g.norm()),
        g_metric=math.sqrt(max(float(g @ (M @ g)), 0.0)),
    )


def _unit(args: argparse.Namespace, LF: Any, prep: dict[str, Any], M_np: np.ndarray,
          restart: int, kind: str, out: Path) -> dict[str, Any]:  # fmt: skip
    import torch

    from experiments.likelihood_revision import optim as OP
    from experiments.likelihood_revision.objective import Fit

    uid = f"{CASE}__{ARM}__r{restart}__{kind}"
    src_path = args.fits / "raw" / f"{_src_uid(restart)}.json"
    row = json.loads(src_path.read_text())
    if (row["case"], row["arm"], row["optimiser"], int(row["restart"])) != (
        CASE, ARM, "lbfgs", restart
    ):  # fmt: skip
        raise SystemExit(f"{src_path} is not the {CASE} {ARM} lbfgs r{restart} unit")
    t0 = time.time()
    cc = LF._case(CASE, "fit", args.device)
    fit = Fit.from_payload(cc, ARM, row["payload"])
    dev = fit.device
    names = [(str(n), int(s)) for n, s in fit.names()]
    if names != [tuple(n) for n in prep["pilot"]["names"]]:
        raise SystemExit(f"{uid}: parameter names/order/sizes differ from the pilot Hessian's")
    start_from = "saved flat" if "flat" in row else "payload reconstruction"
    if "flat" in row:
        fit.set_flat(torch.tensor(row["flat"], dtype=torch.float64, device=dev))
    build_s = time.time() - t0
    x0 = fit.get_flat()
    M = torch.as_tensor(M_np, dtype=torch.float64, device=dev)
    f0, g0 = fit.value_and_grad()
    pilot_flat = np.asarray(prep["pilot"]["flat"], dtype=np.float64)
    start = dict(
        start_from=start_from,
        source=str(src_path),
        objective=float(f0),
        stored_final_objective=float(row["final_objective"]),
        objective_minus_stored=float(f0) - float(row["final_objective"]),
        stored_final_gmax=float(row["final_gmax"]),
        stored_termination=row["termination"],
        stored_iterations=row["iterations"],
        stored_convergence=row["convergence"],
        **_gnorms(g0, M),
        flat=x0.cpu().numpy().tolist(),
        max_abs_diff_from_pilot_flat=float(np.max(np.abs(x0.cpu().numpy() - pilot_flat))),
    )
    snap0 = OP.snapshot(fit)
    f_hist: list[float] = [float(f0)]
    snaps: list[tuple[int, dict[str, np.ndarray]]] = [(0, snap0)]
    last_g = [g0]

    def callback(it: int, x: Any, f: float, g: Any) -> str | None:
        f_hist.append(float(f))
        last_g[0] = g
        if it < 100 or it % OP.TRACE_EVERY == 0:
            snaps.append((it, OP.snapshot(fit)))
        w = OP.LBFGS_WINDOW
        if (
            it >= w
            and f_hist[-1 - w] - f < OP.LBFGS_RTOL * abs(f)
            and OP.converged(f_hist, snaps, OP.snapshot(fit))["converged"]
        ):
            return "rtol+converged"
        return None

    LF._reset_peak(args.device)
    rec = OP.run_lbfgs(
        fit,
        max_iter=args.max_iter,
        rtol=0.0,
        deadline_s=args.deadline_min * 60.0,
        metric=None if kind == "identity" else M,
        callback=callback,
    )
    peak = LF._peak_gib(args.device)
    final_snap = OP.snapshot(fit)
    x1 = fit.get_flat()
    fit.record = dict({k: v for k, v in rec.items() if k != "trace"}, restart=restart,
                      continuation_of=_src_uid(restart), metric=kind)  # fmt: skip
    pay = fit.payload()
    t1 = time.time()
    readouts = LF._readouts(fit, pay, dict(device=args.device, out=str(out)), uid)
    vis = LF._visible(readouts["fit_orders"]["exp"], readouts["fit_orders"]["floor"],
                      int(pay["pool"]["k_max"]))  # fmt: skip
    sense = LF._sense(dict(payload=pay, readouts=readouts), vis)
    clean = sense["s3c_clean"]
    conv = rec["convergence"]
    w_it = int(conv.get("from_iteration", 0))
    ref = max((s for s in snaps if s[0] <= w_it), key=lambda s: s[0])[1]
    res = dict(
        uid=uid,
        case=CASE,
        arm=ARM,
        restart=restart,
        metric=kind,
        start=start,
        termination=rec["termination"],
        iterations=rec["iterations"],
        evaluations=rec["evaluations"],
        wall_s=rec["wall_s"],
        s_per_eval=rec["s_per_eval"],
        final_objective=rec["final_objective"],
        objective_drop=float(f0) - rec["final_objective"],
        final=_gnorms(last_g[0], M),
        converged=rec["converged"],
        convergence=conv,
        stop_rule=(
            f"f_(k-{OP.LBFGS_WINDOW}) - f_k < {OP.LBFGS_RTOL:g} |f_k| AND the convergence test; "
            "step tolerance 1e-12 as in the fits (run_lbfgs rtol=0 + callback)"
        ),
        movement_window=dict(from_iteration=w_it, **_move(ref, final_snap, clean)),
        movement_run=_move(snap0, final_snap, clean),
        floor_ctrl_hz=readouts["floor_check"]["ctrl_hz"],
        floor_clean=clean,
        sense=sense,
        trace=rec["trace"],
        settings=rec["settings"],
        flat=x1.cpu().numpy().tolist(),
        names=names,
        payload=pay,
        readouts=readouts,
        readout_s=time.time() - t1,
        build_s=build_s,
        peak_gib=peak,
        **LF._device_info(args.device),
        git=_git(),
    )
    return LF._finite(res)


def _spectra(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    with np.load(path) as z:
        return {k: np.asarray(z[k], dtype=np.float64) for k in ("heldout_db", "fit_db") if k in z}


def _dfn(a: dict[str, np.ndarray], b: dict[str, np.ndarray], key: str) -> float | None:
    if key not in a or key not in b or a[key].shape != b[key].shape:
        return None
    return float(np.sqrt(np.mean((a[key] - b[key]) ** 2)))


def summarize(out: Path, fits: Path) -> dict[str, Any]:
    rows = {p.stem: json.loads(p.read_text()) for p in sorted((out / "raw").glob("*.json"))}
    spec = {u: _spectra(out / "spectra" / f"{u}.npz") for u in rows}
    units = []
    for u, r in rows.items():
        src = _spectra(fits / "spectra" / f"{_src_uid(int(r['restart']))}.npz")
        mw, mr = r["movement_window"], r["movement_run"]
        units.append(dict(
            uid=u, restart=r["restart"], metric=r["metric"], termination=r["termination"],
            iterations=r["iterations"], evaluations=r["evaluations"], wall_s=r["wall_s"],
            start_objective=r["start"]["objective"],
            start_minus_stored=r["start"]["objective_minus_stored"],
            start_gmax=r["start"]["gmax"], final_objective=r["final_objective"],
            objective_drop=r["objective_drop"], final_gmax=r["final"]["gmax"],
            final_g_metric=r["final"]["g_metric"], converged=r["converged"],
            window_rel_f=r["convergence"].get("objective_rel_change"),
            window_movement=mw["groups"], window_floor_all_max_db=mw["floor_all_max_db"],
            window_floor_clean_max_db=mw["floor_clean_max_db"],
            window_log_width_max=mw.get("log_width_phase_max"),
            run_floor_all_max_db=mr["floor_all_max_db"],
            run_floor_clean_max_db=mr["floor_clean_max_db"],
            heldout_v3=r["readouts"]["heldout"]["v3"],
            d_fn_vs_source_heldout_db=_dfn(spec[u], src, "heldout_db"),
            d_fn_vs_source_fit_db=_dfn(spec[u], src, "fit_db"),
        ))  # fmt: skip
    pairs = []
    keys = sorted(rows)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            pairs.append(dict(a=a, b=b, heldout_db=_dfn(spec[a], spec[b], "heldout_db"),
                              fit_db=_dfn(spec[a], spec[b], "fit_db")))  # fmt: skip
    return dict(units=units, d_fn_final_pairs=pairs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fits", type=Path, default=ROOT / "fits")
    ap.add_argument("--pilot", type=Path, default=ROOT / "twins2" / "real",
                    help="lr_twin.py real stage directory holding the pilot H")  # fmt: skip
    ap.add_argument("--out", type=Path, default=ROOT / "conditioning")
    ap.add_argument("--max-iter", type=int, default=600)
    ap.add_argument("--deadline-min", type=float, default=12.0, help="per unit")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)
    LF = _lr_fit()
    out: Path = args.out
    prep, M = _prep(args, out)
    if args.push:
        _push(out)
    mi = prep["metric"]
    print(f"pilot {prep['pilot']['source_unit']}: p {mi['p']}, eig(C) [{mi['eig_C_min']:.3g}, "
          f"{mi['eig_C_max']:.3g}], {mi['n_eig_negative']} negative, {mi['n_eig_floored']} floored",
          flush=True)  # fmt: skip
    code = 0
    for restart in RESTARTS:
        for kind in METRICS:
            uid = f"{CASE}__{ARM}__r{restart}__{kind}"
            path = out / "raw" / f"{uid}.json"
            if path.is_file():
                print(f"{uid}: exists, skipped", flush=True)
                continue
            try:
                res = _unit(args, LF, prep, M, restart, kind, out)
            except Exception as exc:  # noqa: BLE001 — one unit's failure is recorded, the rest run
                import traceback

                path.parent.mkdir(parents=True, exist_ok=True)
                path.with_suffix(".err").write_text(traceback.format_exc())
                print(f"!! {uid}: {exc!r}", flush=True)
                code = 1
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(res, indent=1))
                print(f"{uid}: {res['termination']} after {res['iterations']} it, f "
                      f"{res['final_objective']:.10g} (start {res['start']['objective']:.10g}), "
                      f"gmax {res['final']['gmax']:.3g}, converged {res['converged']}, "
                      f"{res['wall_s']:.0f} s", flush=True)  # fmt: skip
            if args.push:
                _push(out)
    s = summarize(out, args.fits)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    if args.push:
        _push(out)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
