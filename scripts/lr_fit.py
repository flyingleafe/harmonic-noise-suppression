#!/usr/bin/env python
"""Likelihood revision (``docs/experiments/likelihood-revision.md``): probe, fit,
dispersion and summary on :mod:`experiments.likelihood_revision`.

    # seconds per objective+gradient and peak GPU memory per case and arm, plus the
    # check that O0 at the incumbent payload reproduces the incumbent's objective
    python scripts/lr_fit.py probe --case md2 d3set nov18 nov22 --device cuda
    # fits: units = case x arm x optimiser x restart (restartable, one JSON each)
    python scripts/lr_fit.py fit --case d3set --arms O0 O0u O1 CW CWu CW2 \\
        --optimisers adam lbfgs --restarts 0 1 --device cuda
    # QSL arms: phi per class from the pilot (lowest-objective <case>__O0p__lbfgs__r*
    # unit under <out>/raw, or --pilot-unit case=unit), measured once per worker
    python scripts/lr_fit.py fit --case nov18 --arms QSL QSLp --optimisers lbfgs --device cuda
    # spec M-b at the incumbent payload, per dispersion class (real data or a twin)
    python scripts/lr_fit.py dispersion --case md2 d3set nov18 --device cuda
    python scripts/lr_fit.py dispersion --case d3set --twin A --twin-seed 0 --device cuda
    # fit-frame spectra (fit_db) for fit units written before fit saved them
    python scripts/lr_fit.py spectra --device cuda
    # every twin-free readout of the spec over the fit units
    python scripts/lr_fit.py summarize

Writes ``results/likelihood_revision/<stage>/raw/<uid>.json`` (``utils.gridrun``),
``<stage>/summary.json`` and ``<stage>/summary.md`` (``fits`` also
``summary_detail.md``, the per-restart tables); ``fit`` also writes the
held-out and fit-frame mic-mean expected spectra of each unit to
``fits/spectra/<uid>.npz`` (``heldout_db``, ``fit_db``: ``D_fn`` on either frame
set). A fit unit JSON: the final parameters as a ``noise-v4-fit/3``
payload with ``nu`` / ``sigma_c``, the trace (objective, max |grad|, wall time
every 10 iterations), termination, convergence, device, timings, git SHA and
the readouts (held-out V1-V3 and the per-order sums V4 needs, fit-frame order
visibility, the floor check of S3).

Readout choices where the spec is silent: V1 is the unweighted cell Whittle per
(mic, frame, bin) cell; V2 the arm's own CW/CW2 data term per cell (CW arms
only); V3 the mean absolute third-octave error of the mic- and frame-mean
spectra; V4 the rms dB error of the line-cell sums per order over the orders
visible (line over floor >= 3 dB on held-out frames) at the case's best O0
fit. D_fn compares restarts of one (arm, optimiser). Visible orders for the
spreads and S4 are those of the (arm, optimiser)'s best fit on the fit frames.
S1 counts as bounds: the alpha_m tanh bound, the sigma2_phi and W_phi caps of
the arm, the log s / log sigma_nu / log nu / log sigma_c boxes, and b >= 0 at the floor's two edges
(b < 0.01). S3 compares the model floor with the per-frame gap minimum x run
length (between all rotors' lines, +-1 bin), median per spline control cell.

Added after the first real-data fits (reporting only): S3c is S3 restricted to
the clean control frequencies (below 0.75 x the lowest blade-pass line or above
the top visible order); bound hits split into law caps and edges (alpha_m cap,
b edges, the log s / log sigma_nu / dispersion boxes) and pedestal caps
(sigma2_phi, W_phi); A1c counts restarts within 0.5 dB D_fn of the best with no
law cap or edge, S2 and S5; the prior distance z = (value - centre) / sd of the
shared laws; the rotor-speed design of the fit windows; nov18 vs nov22. The
laws are referenced to 80 rev/s through the speed exponents, so restart,
cross-arm and cross-flight agreement is also read at each case's operating speed
f_op (sigma_nu, order-sum aerodynamic line levels, floor at the control points).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.gridrun import Unit, add_gridrun_args, gridrun_from_args  # noqa: E402

ROOT = Path("results/likelihood_revision")
PILOT_ARMS = ("O0", "O0u", "O1", "CW", "CWu", "CW2", "SL", "SL2", "SL2u")
VISIBLE_DB = 3.0
#: The QSL pilot units of a case: ``<case>__O0p__lbfgs__r*`` (lowest final objective).
QSL_PILOT_GLOB = "{case}__O0p__lbfgs__r*.json"
D_FN_TOL_DB = 0.5
S3_TOL_DB = 6.0
Z99 = 2.5758293035489004


def _git() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _device_info(device: str) -> dict[str, Any]:
    import torch

    dev = torch.device(device)
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    return dict(device=str(dev), device_name=name, torch=torch.__version__)


@lru_cache(maxsize=4)
def _case(case: str, split: str, device: str, twin: tuple[str, int] | None = None) -> Any:
    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision.twin import TwinSpec

    spec = None if twin is None else TwinSpec(twin[0], int(twin[1]))
    return D.build_case(case, split, device=device, twin=spec)


def _sync(device: str) -> None:
    import torch

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _reset_peak(device: str) -> None:
    import torch

    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak_gib(device: str) -> float | None:
    import torch

    if torch.device(device).type != "cuda":
        return None
    return float(torch.cuda.max_memory_allocated()) / 2**30


def _finite(o: Any) -> Any:
    import numpy as np

    if isinstance(o, dict):
        return {str(k): _finite(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_finite(v) for v in o]
    if isinstance(o, np.ndarray):
        return _finite(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, float | np.floating):
        return float(o) if math.isfinite(float(o)) else None
    return o


# ── probe ───────────────────────────────────────────────────────────────────


def _probe_worker(unit: Unit) -> dict[str, Any]:
    import numpy as np
    import torch

    from experiments.likelihood_revision.objective import ARM_SPEC, Fit
    from experiments.likelihood_revision.twin import incumbent_payload

    p = unit.params
    case, device = str(p["case"]), str(p["device"])
    torch.set_num_threads(int(p["threads"]))
    t0 = time.time()
    cc = _case(case, "fit", device)
    build_s = time.time() - t0
    t0 = time.time()
    ch = _case(case, "heldout", device)
    heldout_s = time.time() - t0
    inc = incumbent_payload(case)
    t0 = time.time()
    f_inc = Fit.from_payload(cc, "O0", inc).value()
    rec_inc = float(inc["objective"]["total_nats"])
    arms = []
    for arm in p["arms"]:
        _reset_peak(device)
        if ARM_SPEC[arm]["start_relative"]:
            qsl = _start_qsl_record(case, device)
        elif ARM_SPEC[arm]["qsl"]:
            qsl = _qsl_record(case, device, p["pilots"][case], p["fits"])
        else:
            qsl = None
        fit = Fit(cc, arm, qsl=qsl)
        fit.value_and_grad()  # warm-up
        _sync(device)
        times = []
        f, g = math.nan, None
        for _ in range(int(p["n_eval"])):
            t1 = time.time()
            f, g = fit.value_and_grad()
            _sync(device)
            times.append(time.time() - t1)
        assert g is not None
        arms.append(
            dict(
                arm=arm,
                s_per_eval=float(np.median(times)),
                s_per_eval_all=times,
                peak_gib=_peak_gib(device),
                objective=f,
                max_abs_grad=float(g.abs().max()),
                n_params=int(g.numel()),
                n_groups=int(fit.groups.n_groups),
                n_blocks=int(fit.groups.n_blocks),
            )
        )
        print(f"{case} {arm}: {arms[-1]['s_per_eval']:.3f} s/eval, {arms[-1]['peak_gib']} GiB")
        del fit
    meta = {k: v for k, v in cc.meta.items() if k != "wander"}
    return _finite(
        dict(
            case=case,
            **_device_info(device),
            build_s=build_s,
            heldout_build_s=heldout_s,
            meta=meta,
            heldout=dict(
                n_frames=int(ch.batch.power.shape[1]),
                n_cells=int(ch.batch.n_cells),
                nyquist_ok=ch.meta["nyquist_ok"],
            ),
            incumbent_check=dict(
                recomputed_total_nats=f_inc,
                recorded_total_nats=rec_inc,
                rel_diff=abs(f_inc - rec_inc) / abs(rec_inc),
                s=time.time() - t0,
            ),
            arms=arms,
            git=_git(),
        )
    )


def _probe_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return dict(
        cases={
            r["case"]: dict(
                device=r["device_name"],
                incumbent_rel_diff=r["incumbent_check"]["rel_diff"],
                arms={a["arm"]: [a["s_per_eval"], a["peak_gib"]] for a in r["arms"]},
            )
            for r in rows
        }
    )


def _write_probe_md(out: Path) -> None:
    rows = [json.loads(p.read_text()) for p in sorted((out / "raw").glob("*.json"))]
    lines = [
        "# Probe: seconds per objective + gradient, peak GPU memory",
        "",
        "| case | device | frames x mics x bins | K | O0 @ incumbent vs recorded (rel) | arm | s/eval | peak GiB |",
        "|---|---|---|--:|--:|---|--:|--:|",
    ]
    for r in rows:
        m = r["meta"]
        for i, a in enumerate(r["arms"]):
            head = (
                f"{r['case']} | {r['device_name']} | {m['n_frames']} x {m['n_mics']} | "
                f"{m['k_max']} | {r['incumbent_check']['rel_diff']:.2e}"
                if i == 0
                else " | | | | "
            )
            lines.append(
                f"| {head} | {a['arm']} | {a['s_per_eval']:.3f} | "
                f"{'' if a['peak_gib'] is None else f'{a["peak_gib"]:.2f}'} |"
            )
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def cmd_probe(args: argparse.Namespace) -> int:
    out = Path(args.out or ROOT / "probe")
    pilots = _qsl_pilots(args.case, args.arms, ROOT / "fits", args.pilot_unit)
    units = [
        Unit(
            uid=c,
            params=dict(
                case=c,
                arms=list(args.arms),
                device=args.device,
                threads=args.threads,
                n_eval=args.n_eval,
                pilots=pilots,
                fits=str(ROOT / "fits"),
            ),
        )  # fmt: skip
        for c in args.case
    ]
    res = gridrun_from_args(
        args, units, _probe_worker, out, summarize=_probe_summary, mp_context="spawn"
    )
    _write_probe_md(out)
    return res.exit_code


# ── readouts shared by fit / summarize ──────────────────────────────────────


def _order_sums(fit: Any, *arrays: Any) -> list[Any]:
    """Per order k = 1..Kmax, the sum of each ``(n_c, F)`` array over the
    order's line cells (band bins)."""
    import numpy as np

    gm = fit.groups
    kind = gm.group_kind[gm.cell_group]
    index = gm.group_index[gm.cell_group]
    line = kind == 0
    idx = index[line]
    kmax = int(idx.max()) if idx.size else 0
    out = []
    for a in arrays:
        a = np.asarray(a.detach().cpu() if hasattr(a, "detach") else a)[:, gm.band_idx]
        out.append(np.bincount(idx, weights=a[line], minlength=kmax + 1)[1:])
    return out


def _floor_check(cc: Any, floor_mm: Any) -> dict[str, Any]:
    """S3: the model floor against the per-frame gap minimum x run length."""
    import numpy as np

    from data_processing.noise_model.floor import floor_geometry

    grid = cc.batch.grid
    f = np.asarray(grid.freqs_hz, dtype=np.float64)
    df = float(f[1] - f[0])
    band = np.asarray(cc.batch.band.cpu())
    f_top = float(f[band].max())
    obs = cc.batch.power.detach().cpu().numpy()
    fl = np.asarray(floor_mm.detach().cpu())
    rps = np.asarray(cc.frame_rps)
    n_bins = f.size
    est, mod, cnt = np.zeros(n_bins), np.zeros(n_bins), np.zeros(n_bins)
    for q in range(obs.shape[1]):
        kk = np.arange(1, int(f_top / max(rps[:, q].min(), 1.0)) + 2)
        lf = np.outer(rps[:, q], kk).ravel()
        lf = lf[lf <= f_top + df]
        excl = np.zeros(n_bins, dtype=bool)
        idx = np.rint(lf / df).astype(np.int64)
        for d in (-1, 0, 1):
            excl[np.clip(idx + d, 0, n_bins - 1)] = True
        allowed = np.flatnonzero(band & ~excl)
        if allowed.size == 0:
            continue
        starts = np.flatnonzero(np.diff(allowed, prepend=-10) != 1)
        lengths = np.diff(np.append(starts, allowed.size))
        minima = np.minimum.reduceat(obs[:, q, allowed], starts, axis=1)  # (M, runs)
        centre = allowed[starts + lengths // 2]
        np.add.at(est, centre, (minima * lengths[None, :]).mean(axis=0))
        np.add.at(mod, centre, fl[q, centre])
        np.add.at(cnt, centre, 1.0)
    have = cnt > 0
    ctrl_hz = np.asarray(grid.floor.ctrl_hz)
    nearest = np.argmax(floor_geometry(f[have], ctrl_hz)[0], axis=1)
    err = 10.0 * np.log10(mod[have] / est[have])
    est_db = 10.0 * np.log10(est[have] / cnt[have])
    errs, ests = [], []
    for j in range(ctrl_hz.size):
        sel = nearest == j
        errs.append(float(np.median(err[sel])) if np.any(sel) else None)
        ests.append(float(np.median(est_db[sel])) if np.any(sel) else None)
    return dict(ctrl_hz=ctrl_hz.tolist(), model_minus_gap_db=errs, gap_floor_db=ests)


def _third_octave_err(f_band: Any, obs: Any, exp: Any) -> tuple[list[float], list[float]]:
    import numpy as np

    from experiments.noise_model import wander as W

    edges = W.third_octave_edges()
    centres, errs = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (f_band >= lo) & (f_band < hi)
        if np.any(sel):
            centres.append(math.sqrt(lo * hi))
            errs.append(float(10.0 * np.log10(obs[:, sel].sum() / exp[:, sel].sum())))
    return centres, errs


def _heldout_readouts(fh: Any, ch: Any, convention: str) -> tuple[dict[str, Any], Any, Any]:
    """V1-V4 inputs on the held-out frames in ``convention``; also the band
    expectation and frequencies (for the spectra file)."""
    import numpy as np

    from experiments.likelihood_revision.objective import ARM_SPEC

    w_sum, n_cells = fh.whittle_cells(convention=convention)
    e_h = fh.expected_mic_mean(convention=convention)
    fl_h = fh.floor_mic_mean(convention=convention)
    o_h = ch.batch.power.mean(dim=0)
    band = fh.groups.band_idx
    f_band = np.asarray(ch.batch.grid.freqs_hz)[band]
    obs_b = o_h.detach().cpu().numpy()[:, band]
    exp_b = e_h.detach().cpu().numpy()[:, band]
    centres, errs = _third_octave_err(f_band, obs_b, exp_b)
    ok, ek, fk = _order_sums(fh, o_h, e_h, fl_h)
    spec = ARM_SPEC[fh.arm]
    out = dict(
        convention=convention,
        n_cells=n_cells,
        nyquist_ok=ch.meta["nyquist_ok"],
        v1=w_sum / n_cells,
        v2=fh.data_value() / n_cells if spec["cw"] or spec["sl"] or spec["qsl"] else None,
        v3=float(np.mean(np.abs(errs))),
        third_octave_hz=centres,
        third_octave_err_db=errs,
        order_obs=ok,
        order_exp=ek,
        order_floor=fk,
    )
    return out, exp_b, f_band


def _readouts(fit: Any, pay: dict[str, Any], args: dict[str, Any], uid: str) -> dict[str, Any]:
    """Readouts of a fit: everything compared with observed power or with another
    arm (``fit_orders``, S3 floor check, ``heldout`` V1-V4, the spectra file for
    ``D_fn``) in the mean-power convention; a median-centred arm also keeps its
    forward's (median) held-out readouts under ``heldout_median``."""
    import numpy as np

    from experiments.likelihood_revision.objective import Fit

    cc = fit.case
    e_fit, fl_fit = fit.expected_mic_mean(), fit.floor_mic_mean()
    exp_k, fl_k = _order_sums(fit, e_fit, fl_fit)
    median = fit.spec["centre"] == "median"
    n_off = int(cc.batch.power.shape[1]) * (
        int(cc.batch.power.shape[-1]) - int(fit.groups.band_idx.size)
    )
    out: dict[str, Any] = dict(
        convention="mean",
        factor_one_cells=n_off if median else None,
        fit_orders=dict(exp=exp_k, floor=fl_k),
        floor_check=_floor_check(cc, fl_fit),
        min_rotor_rps=float(np.min(cc.frame_rps)),
        band_hz=cc.meta["band_hz"],
    )
    ch = _case(cc.case, "heldout", args["device"])
    fh = Fit.from_payload(ch, fit.arm, pay)
    out["heldout"], exp_b, f_band = _heldout_readouts(fh, ch, "mean")
    if median:
        out["heldout_median"] = _heldout_readouts(fh, ch, "median")[0]
    spec_dir = Path(args["out"]) / "spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        spec_dir / f"{uid}.npz",
        heldout_db=(10.0 * np.log10(exp_b)).astype(np.float32),
        fit_db=_band_db(e_fit, fit.groups.band_idx),
        freqs_hz=f_band,
    )
    return out


def _band_db(e: Any, band_idx: Any) -> Any:
    """A mic-mean expected spectrum ``(frames, bins)`` on the band, dB, float32."""
    import numpy as np

    return (10.0 * np.log10(e.detach().cpu().numpy()[:, band_idx])).astype(np.float32)


def cmd_spectra(args: argparse.Namespace) -> int:
    """Add ``fit_db`` to the spectra of fit units written before ``_readouts`` saved it."""
    import numpy as np

    from experiments.likelihood_revision.objective import Fit

    fits = Path(args.fits)
    n = 0
    for p in sorted((fits / "raw").glob("*.json")):
        sp = fits / "spectra" / f"{p.stem}.npz"
        with np.load(sp) as z:
            have = dict(z)
        if "fit_db" in have:
            continue
        row = json.loads(p.read_text())
        if args.case and row["case"] not in args.case:
            continue
        fit = Fit.from_payload(_case(row["case"], "fit", args.device), row["arm"], row["payload"])
        e = fit.expected_mic_mean()
        np.savez_compressed(sp, **have, fit_db=_band_db(e, fit.groups.band_idx))
        n += 1
        print(f"{p.stem}: fit_db added", flush=True)
    print(f"added fit_db to {n} spectra")
    return 0


def cmd_readout(args: argparse.Namespace) -> int:
    """Recompute the readouts of existing fit units from their stored payloads (one
    forward on the fit and held-out frames, no optimisation) and rewrite each
    unit's ``readouts`` in place, the previous ones kept as ``readouts_v1``;
    median-centred units also gain ``payload.sl.mean_power_offsets_db``."""
    from experiments.likelihood_revision.objective import Fit

    fits = Path(args.fits)
    n = 0
    for p in sorted((fits / "raw").glob("*.json")):
        if args.only and p.stem not in args.only:
            continue
        row = json.loads(p.read_text())
        if (args.case and row["case"] not in args.case) or (
            args.arms and row["arm"] not in args.arms
        ):
            continue
        t0 = time.time()
        fit = Fit.from_payload(_case(row["case"], "fit", args.device), row["arm"], row["payload"])
        new = _readouts(fit, row["payload"], dict(device=args.device, out=str(fits)), row["uid"])
        row.setdefault("readouts_v1", row["readouts"])
        row["readouts"] = new
        if fit.spec["sl"] and fit.spec["centre"] == "median":
            row["payload"]["sl"]["mean_power_offsets_db"] = fit.mean_power_offsets_db()
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(_finite(row)))
        tmp.replace(p)
        n += 1
        print(f"{p.stem}: readouts rewritten ({time.time() - t0:.0f} s)", flush=True)
        if args.push:
            for path in (p, fits / "spectra" / f"{p.stem}.npz"):
                r = subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(path)])
                if r.returncode:
                    print(f"!! push {path} failed ({r.returncode})", flush=True)
    print(f"rewrote the readouts of {n} units")
    return 0


#: |J_replayed - J_stored| / |J_stored| above which the replay is flagged.
STAGED_REL_TOL = 1e-6


def cmd_staged(args: argparse.Namespace) -> int:
    """Replay (no refit) each case's stored incumbent payload, the paper's staged
    fit, under ``O0`` on the case's exact fit and held-out supports (as
    ``_probe_worker``): the replayed against the stored objective, the source
    hashes, :func:`_readouts`, and V3/V4/``D_fn`` against the case's best plain
    ``O0`` unit (V4 on that unit's held-out visible-order mask). Context for A2,
    not an A2 row; no convergence claim. Writes ``<out>/raw/<case>.json`` and
    ``<out>/spectra/<case>__staged.npz`` only, never ``fits/``; a case already
    written is skipped."""
    import numpy as np

    from experiments.likelihood_revision.data import inputs_manifest
    from experiments.likelihood_revision.objective import Fit
    from experiments.likelihood_revision.twin import incumbent_payload, payload_sha256

    out, fits = Path(args.out), Path(args.fits)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    for case in args.case:
        dst = out / "raw" / f"{case}.json"
        if dst.is_file():
            print(f"{case}: {dst} exists; skipped", flush=True)
            continue
        t0 = time.time()
        rel = f"incumbents/{case}.json"
        inc = incumbent_payload(case)
        fit = Fit.from_payload(_case(case, "fit", args.device), "O0", inc)
        j, stored = fit.value(), float(inc["objective"]["total_nats"])
        uid = f"{case}__staged"
        ro = _readouts(fit, inc, dict(device=args.device, out=str(out)), uid)
        o0 = [json.loads(p.read_text()) for p in sorted((fits / "raw").glob(f"{case}__O0__*.json"))]
        if not o0:
            raise SystemExit(f"{case}: no plain O0 unit under {fits / 'raw'}")
        ref = min(o0, key=lambda r: r["final_objective"])
        rh = ref["readouts"]["heldout"]
        vis = _visible(rh["order_exp"], rh["order_floor"], int(ref["payload"]["pool"]["k_max"]))

        def v4(h: dict[str, Any], vis: Any = vis) -> float | None:
            o, e = np.asarray(h["order_obs"]), np.asarray(h["order_exp"])
            kk = np.asarray([k for k in vis if k <= o.size], dtype=np.int64) - 1
            return (
                float(np.sqrt(np.mean((10.0 * np.log10(o[kk] / e[kk])) ** 2))) if kk.size else None
            )

        spectra: dict[str, dict[str, Any]] = {}
        for name, path in (
            (uid, out / "spectra" / f"{uid}.npz"),
            (ref["uid"], fits / "spectra" / f"{ref['uid']}.npz"),
        ):
            if path.is_file():
                with np.load(path) as z:
                    spectra[name] = {
                        k: np.asarray(z[f"{k}_db"], dtype=np.float64)
                        for k in ("heldout", "fit")
                        if f"{k}_db" in z.files
                    }
        flags, d_fn = [], {}
        rel_diff = abs(j - stored) / abs(stored)
        if rel_diff > STAGED_REL_TOL:
            flags.append(f"objective mismatch (rel {rel_diff:.2e})")
        for key in ("heldout", "fit"):
            a, b = spectra.get(uid, {}).get(key), spectra.get(ref["uid"], {}).get(key)
            if a is None or b is None or a.shape != b.shape:
                flags.append(f"{key} spectra missing or of another shape")
                d_fn[key] = None
            else:
                d_fn[key] = _dfn(spectra, uid, ref["uid"], key)
        h = ro["heldout"]
        v3_s, v4_s, v4_r = h["v3"], v4(h), v4(rh)
        rec = dict(
            case=case,
            uid=uid,
            arm_replayed="O0",
            source=dict(
                file=rel,
                file_sha256=inputs_manifest()["r2_files"][rel]["sha256"],
                payload_sha256=payload_sha256(inc),
            ),
            objective=dict(replayed=j, stored=stored, abs_diff=abs(j - stored), rel_diff=rel_diff),
            heldout=dict(
                n_frames=int(_case(case, "heldout", args.device).batch.power.shape[1]),
                n_cells=h["n_cells"],
                v1=h["v1"],
                v3=v3_s,
                v4=v4_s,
            ),
            reference=dict(
                uid=ref["uid"],
                objective=ref["final_objective"],
                v3=rh["v3"],
                v4=v4_r,
                v4_orders=vis.tolist(),
                d_v3_db=v3_s - rh["v3"],
                d_v4_db=None if v4_s is None or v4_r is None else v4_s - v4_r,
            ),  # fmt: skip
            d_fn_vs_reference_db=d_fn,
            flags=flags,
            readouts=ro,
            seconds=time.time() - t0,
            git=_git(),
        )
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_text(json.dumps(_finite(rec)))
        tmp.replace(dst)
        print(
            f"{case}: J {j:.10g} vs stored {stored:.10g} (rel {rel_diff:.1e}); V3 {v3_s:.3f} "
            f"vs {ref['uid']} {rh['v3']:.3f}; D_fn held {_f(d_fn['heldout'], '.2f')} dB; "
            f"flags {flags or 'none'}",
            flush=True,
        )
        if args.push:
            for path in (dst, out / "spectra" / f"{uid}.npz"):
                r = subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(path)])
                if r.returncode:
                    raise SystemExit(f"push {path} failed ({r.returncode})")
    return 0


# ── fit ─────────────────────────────────────────────────────────────────────


def _fit_worker(unit: Unit) -> dict[str, Any]:
    import torch

    from experiments.likelihood_revision import optim as OP
    from experiments.likelihood_revision.objective import ARM_SPEC, Fit

    p = unit.params
    case, arm, opt, restart, device = (
        p["case"],
        p["arm"],
        p["optimiser"],
        int(p["restart"]),
        p["device"],
    )
    torch.set_num_threads(int(p["threads"]))
    t0 = time.time()
    cc = _case(case, "fit", device)
    build_s = time.time() - t0
    _reset_peak(device)
    if ARM_SPEC[arm]["start_relative"]:
        qsl = _start_qsl_record(case, device)
        source = qsl["weight_source"]
    elif p.get("pilot_unit"):
        qsl = _qsl_record(case, device, p["pilot_unit"], p["fits"])
        source = f"pilot {p['pilot_unit']}"
    else:
        qsl, source = None, None
    if qsl is not None:
        print(f"{unit.uid}: QSL phi {_vec(qsl['phi'], '.3g')} ({source})", flush=True)
    fit = Fit(cc, arm, init=OP.restart_init(cc, arm, restart), qsl=qsl)
    start = fit.value()
    deadline = float(p["deadline_s"]) if p["deadline_s"] else OP.DEADLINE_S[case]
    rec = OP.run(fit, opt, deadline_s=deadline)
    peak = _peak_gib(device)
    fit.record = dict(
        {k: v for k, v in rec.items() if k != "trace"},
        restart=restart, start_objective=start, deadline_s=deadline,
    )  # fmt: skip
    pay = fit.payload()
    t1 = time.time()
    readouts = _readouts(fit, pay, dict(p), unit.uid)
    print(
        f"{unit.uid}: {rec['termination']} after {rec['iterations']} it, f {rec['final_objective']:.6g}"
        f" (start {start:.6g}), converged {rec['converged']}, {rec['wall_s']:.0f} s",
        flush=True,
    )
    return _finite(
        dict(
            uid=unit.uid,
            case=case,
            arm=arm,
            optimiser=opt,
            restart=restart,
            start_objective=start,
            **{k: v for k, v in rec.items() if k != "optimiser"},
            payload=pay,
            readouts=readouts,
            readout_s=time.time() - t1,
            build_s=build_s,
            peak_gib=peak,
            **_device_info(device),
            git=_git(),
        )
    )


def _qsl_pilots(
    cases: list[str], arms: list[str], fits: Path, given: list[str] | None
) -> dict[str, str]:
    """``{case: pilot unit}`` when ``arms`` hold a legacy QSL arm: ``--pilot-unit
    case=unit`` or the lowest-final-objective :data:`QSL_PILOT_GLOB` unit under
    ``fits/raw``; exits naming the fix when a case has none."""
    from experiments.likelihood_revision.objective import ARM_SPEC

    if given and any(ARM_SPEC[a]["start_relative"] for a in arms):
        raise SystemExit("QSLrelpw uses normalized_start weights; --pilot-unit is not permitted")

    over: dict[str, str] = {}
    for item in given or []:
        case, sep, unit = item.partition("=")
        if not sep or not unit.startswith(f"{case}__"):
            raise SystemExit(f"--pilot-unit {item!r}: expected <case>=<case>__<arm>__<opt>__r<k>")
        over[case] = unit
    if not any(ARM_SPEC[a]["qsl"] and not ARM_SPEC[a]["start_relative"] for a in arms):
        return {}
    out: dict[str, str] = {}
    for case in cases:
        if case in over:
            if not (fits / "raw" / f"{over[case]}.json").is_file():
                raise SystemExit(f"--pilot-unit {over[case]}: no {fits}/raw/{over[case]}.json")
            out[case] = over[case]
            continue
        cands = sorted((fits / "raw").glob(QSL_PILOT_GLOB.format(case=case)))
        if not cands:
            raise SystemExit(
                f"QSL arms on {case}: no pilot {fits}/raw/{QSL_PILOT_GLOB.format(case=case)} "
                f"(python scripts/r2sync.py pull likelihood_revision/fits, or --pilot-unit "
                f"{case}=<unit>)"
            )
        out[case] = min(cands, key=lambda p: json.loads(p.read_text())["final_objective"]).stem
    return out


@lru_cache(maxsize=4)
def _qsl_record(case: str, device: str, unit: str, fits: str) -> dict[str, Any]:
    """The QSL dispersion of ``case`` at pilot fit unit ``unit`` (``fits/raw``):
    the pilot rebuilt with :func:`objective.pilot_arm` of its payload (``O0p`` for
    the default pilots) on the case's fit frames, :func:`objective.measure_qsl`."""
    from experiments.likelihood_revision.objective import Fit, measure_qsl, pilot_arm
    from experiments.likelihood_revision.twin import payload_sha256

    row = json.loads((Path(fits) / "raw" / f"{unit}.json").read_text())
    if row.get("case") != case:
        raise ValueError(f"pilot {unit} is a fit of {row.get('case')!r}, not {case!r}")
    pay = row["payload"]
    pilot = Fit.from_payload(_case(case, "fit", device), pilot_arm(pay), pay)
    rec = measure_qsl(pilot)
    return dict(pilot_unit=unit, pilot_payload_sha256=payload_sha256(pay), pilot_arm=pilot.arm,
                **rec)  # fmt: skip


@lru_cache(maxsize=4)
def _start_qsl_record(case: str, device: str) -> dict[str, Any]:
    """Share one training-only weight record among this case's units in a worker."""
    from experiments.likelihood_revision.objective import start_relative_qsl

    return start_relative_qsl(_case(case, "fit", device))


def cmd_fit(args: argparse.Namespace) -> int:
    from experiments.likelihood_revision.objective import ARM_SPEC

    out = Path(args.out or ROOT / "fits")
    deadline_min: dict[str, float] = {}
    for item in args.deadline_min or []:
        opt, _, val = item.rpartition("=")
        deadline_min[opt or "*"] = float(val)
    pilots = _qsl_pilots(args.case, args.arms, out, args.pilot_unit)
    units = [
        Unit(
            uid=f"{c}__{a}__{o}__r{r}",
            params=dict(
                case=c,
                arm=a,
                optimiser=o,
                restart=r,
                device=args.device,
                threads=args.threads,
                deadline_s=60.0 * dl
                if (dl := deadline_min.get(o, deadline_min.get("*")))
                else None,
                out=str(out),
                **(
                    dict(pilot_unit=pilots[c], fits=str(out))
                    if ARM_SPEC[a]["qsl"] and not ARM_SPEC[a]["start_relative"]
                    else {}
                ),
            ),
        )  # fmt: skip
        for c in args.case
        for a in args.arms
        for o in args.optimisers
        for r in args.restarts
    ]
    if args.only:
        unknown = set(args.only) - {u.uid for u in units}
        if unknown:
            raise SystemExit(f"--only: not in the grid: {sorted(unknown)}")
        units = [u for u in units if u.uid in set(args.only)]
    res = gridrun_from_args(
        args, units, _fit_worker, out, mp_context="spawn",
        summarize=lambda rows: dict(n_units=len(rows)),
    )  # fmt: skip
    return res.exit_code


# ── dispersion (M-b) ────────────────────────────────────────────────────────


def _dispersion_worker(unit: Unit) -> dict[str, Any]:
    import numpy as np
    import torch

    from experiments.likelihood_revision import groups as GR
    from experiments.likelihood_revision.objective import Fit
    from experiments.likelihood_revision.twin import incumbent_payload

    p = unit.params
    case, device = p["case"], p["device"]
    torch.set_num_threads(int(p["threads"]))
    twin = None if not p["twin"] else (p["twin"], int(p["twin_seed"]))
    cc = _case(case, "fit", device, twin)
    fit = Fit.from_payload(cc, "O1", incumbent_payload(case))
    gm = fit.groups
    m = int(cc.batch.n_mics)
    n_g = gm.n_groups
    a = cc.batch.weights.detach().cpu().numpy()
    kap = GR.kappa(a, m)[:, 0]
    s_u, s_a, s_k = (np.zeros(n_g) for _ in range(3))
    kind = gm.group_kind[gm.cell_group]
    index = gm.group_index[gm.cell_group]
    kid_u, kid = np.unique(kind * 10**6 + index, return_inverse=True)
    kid = kid.reshape(kind.shape)
    n_c = kind.shape[0]
    fr_s = np.zeros((n_c, kid_u.size))
    fr_n = np.zeros((n_c, kid_u.size))
    fsum_k = np.zeros(kid_u.size)
    fb = np.asarray(cc.batch.grid.freqs_hz)[gm.band_idx]
    for sl, r in fit.iter_ratios():
        rs = r.sum(dim=0).detach().cpu().numpy()  # (n, Fb), summed over mics
        g = gm.cell_group[sl]
        s_u += np.bincount(g.ravel(), weights=rs.ravel(), minlength=n_g)
        s_a += np.bincount(g.ravel(), weights=(a[sl, None] * rs).ravel(), minlength=n_g)
        s_k += np.bincount(g.ravel(), weights=(kap[sl, None] * rs).ravel(), minlength=n_g)
        q = np.arange(sl.start, sl.stop)[:, None] * kid_u.size + kid[sl]
        fr_s.ravel()[:] += np.bincount(q.ravel(), weights=rs.ravel(), minlength=fr_s.size)
        fr_n.ravel()[:] += np.bincount(q.ravel(), minlength=fr_n.size) * m
        fsum_k += np.bincount(kid[sl].ravel(), weights=np.broadcast_to(fb, rs.shape).ravel(),
                              minlength=kid_u.size)  # fmt: skip
    cells = gm.group_cells.astype(np.float64)  # (q, f) cells per group
    n_u = cells * m
    blk_a = np.bincount(gm.cell_group.ravel(), weights=np.broadcast_to(a[:, None], kind.shape).ravel(),
                        minlength=n_g) * m  # fmt: skip
    k_k = np.bincount(gm.cell_group.ravel(), weights=np.broadcast_to(kap[:, None], kind.shape).ravel(),
                      minlength=n_g) * m  # fmt: skip
    # frame-level log totals per (kind, index) series, lag-1 within windows
    kid_kind = kid_u // 10**6
    kid_idx = kid_u % 10**6
    kid_f = fsum_k / np.maximum(np.bincount(kid.ravel(), minlength=kid_u.size), 1)
    kid_class = np.where(
        kid_kind == 0, GR._line_class(kid_idx), GR._gap_class(kid_f)
    )  # fmt: skip
    with np.errstate(divide="ignore", invalid="ignore"):
        lt = np.where(fr_n > 0, np.log(fr_s / fr_n), np.nan)
    fw = cc.frame_window
    classes = []
    for c, name in enumerate(GR.CLASS_NAMES):
        sel = gm.group_class == c
        row: dict[str, Any] = dict(cls=name, n_groups=int(sel.sum()))
        if sel.sum() >= 2:
            for tag, s, k in (("unit", s_u, n_u), ("a", s_a, blk_a), ("kappa", s_k, k_k)):
                t = s[sel] / k[sel]
                tbar = float(np.sum(k[sel] * t) / np.sum(k[sel]))
                row[f"factor_{tag}"] = float(np.mean(k[sel] * (t - tbar) ** 2))
                row[f"factor_{tag}_about1"] = float(np.mean(k[sel] * (t - 1.0) ** 2))
                row[f"mean_T_{tag}"] = tbar
            row["median_K_unit"] = float(np.median(n_u[sel]))
        xs, ys = [], []
        for j in np.flatnonzero(kid_class == c):
            for w in np.unique(fw):
                v = lt[fw == w, j]
                ok = np.isfinite(v)
                if ok.sum() < 3:
                    continue
                v = np.where(ok, v - np.nanmean(v), np.nan)
                pair = np.isfinite(v[:-1]) & np.isfinite(v[1:])
                xs.append(v[:-1][pair])
                ys.append(v[1:][pair])
        if xs:
            x, y = np.concatenate(xs), np.concatenate(ys)
            row["lag1_corr"] = float(np.sum(x * y) / math.sqrt(np.sum(x * x) * np.sum(y * y)))
            row["lag1_pairs"] = int(x.size)
        k_hi = name.startswith("line_k") and c <= 2
        thr = 10.0 if k_hi else (3.0 if name.startswith("gap") else None)
        row["p1b_threshold"] = thr
        row["p1b_pass"] = (
            None if thr is None or "factor_unit" not in row else bool(row["factor_unit"] >= thr)
        )
        classes.append(row)
    return _finite(
        dict(
            case=case,
            twin=None if twin is None else dict(variant=twin[0], seed=twin[1]),
            arm_weights="unit: plain Whittle (each (m, q, f) cell one exponential look); a: O0's "
            "exposure weights; kappa: O1's structural weights",
            rule="factor = mean_g K_g (T_g - Tbar_class)^2, T_g = S_g / K_g, S_g = sum_c w_c I/L "
            "at the incumbent payload; about1 uses T = 1; lag-1: frame-level log totals per "
            "(kind, index) series, demeaned per window, consecutive pool frames",
            n_groups=int(n_g),
            n_blocks=int(gm.n_blocks),
            classes=classes,
            structure=_structure(fit.frame_totals()),
            **_device_info(device),
            git=_git(),
        )
    )


def _write_dispersion_md(out: Path) -> None:
    rows = [json.loads(p.read_text()) for p in sorted((out / "raw").glob("*.json"))]
    lines = [
        "# M-b: over-dispersion of the block-level group totals at the incumbent payload",
        "",
        "factor = Var(S_g/K_g) / (1/K_g) per class (unit cells: plain Whittle); "
        "P1b: >= 10 (line k <= 20), >= 3 (gap).",
        "",
        "| case | class | groups | factor (unit) | factor (a_q) | factor (kappa) | mean T | lag-1 corr | P1b |",
        "|---|---|--:|--:|--:|--:|--:|--:|---|",
    ]

    def f(v: Any, fmt: str = ".3g") -> str:
        return "" if v is None else format(v, fmt)

    for r in rows:
        tag = r["case"] + (
            "" if not r["twin"] else f" twin {r['twin']['variant']}/{r['twin']['seed']}"
        )
        for c in r["classes"]:
            if not c["n_groups"]:
                continue
            p1b = c.get("p1b_pass")
            lines.append(
                f"| {tag} | {c['cls']} | {c['n_groups']} | {f(c.get('factor_unit'))} | "
                f"{f(c.get('factor_a'))} | {f(c.get('factor_kappa'))} | {f(c.get('mean_T_unit'))} | "
                f"{f(c.get('lag1_corr'), '.2f')} | {'' if p1b is None else ('pass' if p1b else 'FAIL')} |"
            )
    lines += [
        "",
        "## y = log(S_g/K_g): excess variance over the gamma prediction psi'(K) and frame autocorrelation",
        "",
        "Var about each (kind, index, window) chain mean over mean psi'(K): K = cell count (unit) "
        "or sum kappa. Lags in pool frames (128 ms).",
        "",
        "| case | class | frame groups | frame var/psi' unit | frame var/psi' kappa | block var/psi' unit | "
        "block var/psi' kappa | acf 1 | acf 2 | acf 4 | acf 8 |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for r in rows:
        st = r.get("structure")
        if not st:
            continue
        tag = r["case"] + (
            "" if not r["twin"] else f" twin {r['twin']['variant']}/{r['twin']['seed']}"
        )
        blk = {c["cls"]: c for c in st["block"]["classes"]}
        for c in st["frame"]["classes"]:
            b = blk.get(c["cls"], {})
            acf = c.get("acf") or [None] * 8
            lines.append(
                f"| {tag} | {c['cls']} | {c['n']} | {f(c.get('ratio_unit'))} | {f(c.get('ratio_kappa'))} | "
                f"{f(b.get('ratio_unit'))} | {f(b.get('ratio_kappa'))} | {f(acf[0], '.2f')} | "
                f"{f(acf[1], '.2f')} | {f(acf[3], '.2f')} | {f(acf[7], '.2f')} |"
            )
    lines += [
        "",
        "## Cross-index correlation of y at the same frame / block (chains mean-removed)",
        "",
        "| case | level | line-line | gap-gap | line-gap | PC1 share all (cols) | PC1 lines | PC1 gaps |",
        "|---|---|--:|--:|--:|--:|--:|--:|",
    ]
    for r in rows:
        st = r.get("structure")
        if not st:
            continue
        tag = r["case"] + (
            "" if not r["twin"] else f" twin {r['twin']['variant']}/{r['twin']['seed']}"
        )
        for lvl in ("frame", "block"):
            x = st[lvl]["cross"]
            lines.append(
                f"| {tag} | {lvl} | {f(x['mean_corr']['line_line'], '.3f')} | "
                f"{f(x['mean_corr']['gap_gap'], '.3f')} | {f(x['mean_corr']['line_gap'], '.3f')} | "
                f"{f(x['pc1_share']['all'], '.2f')} ({x['pc1_columns']['all']}) | "
                f"{f(x['pc1_share']['line'], '.2f')} | {f(x['pc1_share']['gap'], '.2f')} |"
            )
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def _aggregate_blocks(t: dict[str, Any]) -> dict[str, Any]:
    """Frame-level totals summed to (block, kind, index) groups."""
    import numpy as np

    from experiments.likelihood_revision import groups as GR

    key = (t["block"] * 2 + t["kind"]) * 1_000_000 + t["index"]
    u, inv = np.unique(key, return_inverse=True)
    s = np.bincount(inv, weights=t["S"])
    k = np.bincount(inv, weights=t["K"])
    cells = np.bincount(inv, weights=t["cells"])
    fmean = np.bincount(inv, weights=t["freq"] * t["cells"]) / cells
    blk = u // 2_000_000
    kind = (u // 1_000_000) % 2
    index = u % 1_000_000
    win = np.zeros(u.size, dtype=np.int64)
    win[inv] = t["window"]
    cls = np.where(kind == GR.LINE, GR._line_class(index), GR._gap_class(fmean))
    return dict(S=s, K=k, cells=cells, kind=kind, index=index, time=blk, window=win, cls=cls)


def _level_stats(t: dict[str, Any], lags: int) -> dict[str, Any]:
    """Excess variance, autocorrelation and cross-index correlation of
    ``y = log(S/K)`` on one level (``t['time']`` the frame or block)."""
    import numpy as np
    from scipy.special import polygamma

    from experiments.likelihood_revision import groups as GR

    y = np.log(t["S"] / t["K"])
    chain_key = (t["window"] * 2 + t["kind"]) * 1_000_000 + t["index"]
    cu, ci = np.unique(chain_key, return_inverse=True)
    n_ch = np.bincount(ci)
    x = y - (np.bincount(ci, weights=y) / n_ch)[ci]
    psi_u = polygamma(1, t["cells"].astype(np.float64))
    psi_k = polygamma(1, t["K"])
    classes = []
    for c, name in enumerate(GR.CLASS_NAMES):
        sel = t["cls"] == c
        n = int(sel.sum())
        row: dict[str, Any] = dict(cls=name, n=n)
        dof = n - np.unique(ci[sel]).size
        if dof >= 2:
            var_chain = float(np.sum(x[sel] ** 2) / dof)
            var_class = float(np.var(y[sel], ddof=1))
            pu, pk = float(np.mean(psi_u[sel])), float(np.mean(psi_k[sel]))
            row.update(
                var_chain=var_chain, var_class=var_class, psi1_unit=pu, psi1_kappa=pk,
                ratio_unit=var_chain / pu, ratio_kappa=var_chain / pk,
                excess_unit=var_chain - pu, excess_kappa=var_chain - pk,
                ratio_class_unit=var_class / pu,
            )  # fmt: skip
        if lags and n:
            acf = []
            idx = {
                (int(ch), int(tt)): v
                for ch, tt, v in zip(ci[sel], t["time"][sel], x[sel], strict=True)
            }
            for lag in range(1, lags + 1):
                a = [
                    (v, idx[(ch, tt + lag)]) for (ch, tt), v in idx.items() if (ch, tt + lag) in idx
                ]
                if len(a) < 10:
                    acf.append(None)
                    continue
                p = np.asarray(a)
                acf.append(
                    float(
                        np.sum(p[:, 0] * p[:, 1])
                        / math.sqrt(np.sum(p[:, 0] ** 2) * np.sum(p[:, 1] ** 2))
                    )
                )
            row["acf"] = acf
        classes.append(row)
    # cross-index: rows = (window, time) points, columns = (kind, index)
    col_key = t["kind"] * 1_000_000 + t["index"]
    cols, cj = np.unique(col_key, return_inverse=True)
    pts, pi = np.unique(t["window"] * 10_000_000 + t["time"], return_inverse=True)
    mat = np.full((pts.size, cols.size), np.nan)
    mat[pi, cj] = x
    have = np.isfinite(mat)
    z = np.where(have, mat, 0.0)
    h = have.astype(np.float64)
    n_pair = h.T @ h
    sxy = z.T @ z
    sxx = (z**2).T @ h
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = sxy / np.sqrt(sxx * sxx.T)
    col_kind = cols // 1_000_000
    iu = np.triu_indices(cols.size, 1)
    ok = n_pair[iu] >= 8
    ki, kj = col_kind[iu[0]], col_kind[iu[1]]
    cv = corr[iu]

    def mean_corr(mask: Any) -> float | None:
        m = mask & ok & np.isfinite(cv)
        return float(np.mean(cv[m])) if np.any(m) else None

    def pc1(sel_cols: Any) -> tuple[float | None, int]:
        full = np.all(have[:, sel_cols], axis=0)
        use = np.flatnonzero(sel_cols)[full]
        rows_ok = np.all(have[:, use], axis=1) if use.size else np.zeros(0, dtype=bool)
        if use.size < 2 or rows_ok.sum() < 3:
            return None, int(use.size)
        ev = np.linalg.eigvalsh(np.cov(mat[np.ix_(rows_ok, use)], rowvar=False))
        return float(ev[-1] / np.sum(ev)), int(use.size)

    shares = {name: pc1(sel) for name, sel in (
        ("all", np.ones(cols.size, dtype=bool)), ("line", col_kind == GR.LINE), ("gap", col_kind == GR.GAP))}  # fmt: skip
    return dict(
        n_groups=int(y.size),
        n_chains=int(cu.size),
        classes=classes,
        cross=dict(
            mean_corr=dict(
                line_line=mean_corr((ki == GR.LINE) & (kj == GR.LINE)),
                gap_gap=mean_corr((ki == GR.GAP) & (kj == GR.GAP)),
                line_gap=mean_corr(ki != kj),
            ),
            min_overlap=8,
            pc1_share={k: v[0] for k, v in shares.items()},
            pc1_columns={k: v[1] for k, v in shares.items()},
            pc1_rule="covariance of the chain-mean-removed y over the (kind, index) columns present at "
            "every time point",
        ),
    )


def _structure(tot: dict[str, Any]) -> dict[str, Any]:
    """Frame-level (kind, index, frame) and block-level (kind, index, block) statistics."""
    frame = dict(tot, time=tot["frame"])
    return dict(
        y="log(S_g / K_g), S_g = sum kappa I / L, K_g = sum kappa at the incumbent payload",
        frame=_level_stats(frame, lags=8),
        block=_level_stats(_aggregate_blocks(tot), lags=0),
    )


def cmd_dispersion(args: argparse.Namespace) -> int:
    out = Path(args.out or ROOT / "dispersion")
    tw = f"__twin{args.twin}_s{args.twin_seed}" if args.twin else ""
    units = [
        Unit(
            uid=f"{c}{tw}",
            params=dict(
                case=c,
                device=args.device,
                threads=args.threads,
                twin=args.twin,
                twin_seed=args.twin_seed,
            ),
        )  # fmt: skip
        for c in args.case
    ]
    res = gridrun_from_args(
        args, units, _dispersion_worker, out, mp_context="spawn",
        summarize=lambda rows: dict(n_units=len(rows)),
    )  # fmt: skip
    _write_dispersion_md(out)
    return res.exit_code


# ── summarize ───────────────────────────────────────────────────────────────


def _visible(exp: Any, floor: Any, k_max: int) -> Any:
    import numpy as np

    e, fl = np.asarray(exp, dtype=np.float64), np.asarray(floor, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(np.maximum(e - fl, 0.0) / fl)
    k = np.arange(1, e.size + 1)
    return k[(db >= VISIBLE_DB) & (k <= k_max)]


#: The shared laws whose prior distance is read, in table order.
LAW_KEYS = ("alpha_a", "alpha_m", "b0", "b1", "a_sigma", "ln_sigma_ref", "ln_s")
#: S3c reads the control frequencies below this share of the lowest blade-pass line.
S3C_LOW_FRAC = 0.75


def _law_priors() -> dict[str, tuple[float, float]]:
    """``(centre, sd)`` of each law's prior as ``FlightV4Model.log_prior`` reads it;
    ``sigma_ref`` and the static share are log-normal, so their logs are normal."""
    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import v4_priors as V4

    return dict(
        alpha_a=V4.ALPHA_AERO,
        alpha_m=V4.ALPHA_MOTOR,
        b0=V4.B0,
        b1=V4.B1,
        a_sigma=V4.FLIGHT_A_SIGMA,
        ln_sigma_ref=V4.FLIGHT_SIGMA_NU_LN,
        ln_s=FV.STATIC_SHARE_LN,
    )


def _laws(pr: dict[str, Any]) -> dict[str, float]:
    sh, fl = pr["shaft"], pr["floor"]
    return dict(
        alpha_a=float(pr["alpha_aero"]),
        alpha_m=float(pr["alpha_motor"]),
        b0=float(fl["b0"]),
        b1=float(fl["b1"]),
        a_sigma=float(sh["a_sigma"]),
        ln_sigma_ref=math.log(float(sh["sigma_nu_rad_s"])),
        ln_s=math.log(float(fl["static_rel"])),
    )


def _prior_z(pr: dict[str, Any]) -> dict[str, float]:
    """``(value - prior centre) / prior sd`` of every law of :data:`LAW_KEYS`."""
    pri = _law_priors()
    return {k: (v - pri[k][0]) / pri[k][1] for k, v in _laws(pr).items()}


def _pinned_laws(pay: dict[str, Any]) -> set[str]:
    """The :data:`LAW_KEYS` the unit's arm pins (``payload.pinned.laws``; ``s`` is ``ln_s``)."""
    laws = (pay.get("pinned") or {}).get("laws") or {}
    return {"ln_s" if k == "s" else k for k in laws} & set(LAW_KEYS)


def _sense(row: dict[str, Any], vis: Any) -> dict[str, Any]:
    """S1-S5 and S3c of one fit unit (``vis``: its visible orders on the fit frames).

    Bound hits split into law caps and edges (``alpha_m`` cap, ``b`` edges, the
    ``log s`` / ``log sigma_nu`` boxes, the dispersion boxes) and pedestal caps
    (``sigma2_phi``, ``W_phi`` per order); S1 counts both."""
    import numpy as np

    from experiments.likelihood_revision import objective as OB
    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import v4_priors as V4

    pay = row["payload"]
    pr = pay["params"]
    unc = bool(pay.get("uncapped"))
    am = float(pr["alpha_motor"])
    s2 = np.asarray(pr["pedestal"]["sigma2_phase"], dtype=np.float64)
    w = np.asarray(pr["pedestal"]["width_phase_hz"], dtype=np.float64)
    b0, b1 = float(pr["floor"]["b0"]), float(pr["floor"]["b1"])
    pinned = _pinned_laws(pay)
    law: dict[str, int] = {}
    if "alpha_m" not in pinned:
        law["alpha_m"] = int(not unc and abs(am) >= 0.99 * V4.ALPHA_MOTOR_MAX)
    if not {"b0", "b1"} <= pinned:
        edges = [b0 + b1 * math.log2(f / V4.B_F_REF_HZ) for f in V4.B_EDGES_HZ]
        law["b_edge"] = sum(e < 0.01 for e in edges)
    for key, val in (
        ("log_s", math.log(float(pr["floor"]["static_rel"]))),
        ("log_sigma_nu", math.log(float(pr["shaft"]["sigma_nu_rad_s"]))),
    ):
        if not (key == "log_s" and "ln_s" in pinned):
            law[key] = int(abs(val) >= 0.99 * FV.LOG_BOX)
    for key, box, block in (
        ("log_nu", OB.LOG_NU_BOX, "nu"),
        ("log_sigma_c", OB.LOG_SIGMA_C_BOX, "sigma_c"),
    ):
        if pay.get(block):
            x = (np.asarray(pay[block][key]) - box[0]) / (box[1] - box[0])
            law[key] = int(np.sum((x < 0.01) | (x > 0.99)))
    cap = OB.UNCAPPED_S2P_MAX if unc else V4.PHASE_SIGMA2_MAX
    ped = dict(
        sigma2_phi=int(np.sum(s2 >= 0.99 * cap)),
        W_phi=0 if unc else int(np.sum(w >= 0.99 * V4.W_MAX_HZ)),
    )
    law = {k: v for k, v in law.items() if v}
    hits = [n if k == 1 else f"{n} x{k}" for n, k in (*law.items(), *ped.items()) if k]
    band = row["readouts"]["band_hz"]
    b_band = [b0 + b1 * math.log2(max(f, 30.0) / V4.B_F_REF_HZ) for f in band]
    s2_ok = (
        2.0 <= float(pr["alpha_aero"]) <= 8.0
        and abs(am) <= 4.0
        and all(0.0 <= b <= 8.0 for b in b_band)
    )
    fc = row["readouts"]["floor_check"]
    errs = [e for e in fc["model_minus_gap_db"] if e is not None]
    s3 = bool(errs) and max(abs(e) for e in errs) <= S3_TOL_DB
    vi = np.asarray(vis, dtype=np.int64) - 1
    min_rps = float(row["readouts"]["min_rotor_rps"])
    f_lo = S3C_LOW_FRAC * int(pay["blades"]) * min_rps
    f_top = (
        float(pay["pool"]["batch"]["carrier_max_rev_s"]) * (int(vi.max()) + 1) if vi.size else None
    )
    clean = [f < f_lo or (f_top is not None and f > f_top) for f in fc["ctrl_hz"]]
    errs_c = [
        e for e, c in zip(fc["model_minus_gap_db"], clean, strict=True) if c and e is not None
    ]
    s3c = max((abs(e) for e in errs_c), default=None)
    s4 = bool(np.all(w[vi] <= 0.5 * min_rps) and np.all(s2[vi] <= 3.0)) if vi.size else True
    ls = math.log(float(pr["shaft"]["sigma_nu_rad_s"]))
    s5 = abs(ls - V4.FLIGHT_SIGMA_NU_LN[0]) <= Z99 * V4.FLIGHT_SIGMA_NU_LN[1]
    flags = dict(S1=not hits, S2=bool(s2_ok), S3=bool(s3), S4=bool(s4), S5=bool(s5))
    return dict(
        flags,
        all=all(flags.values()),
        S3c=s3c is not None and s3c <= S3_TOL_DB,
        law_ok=not law,
        pinned_laws=sorted(pinned),
        held_width=bool(pay.get("held_width")),
        s1_hits=hits,
        law_hits=law,
        n_law_caps=sum(law.values()),
        pedestal_caps=ped,
        n_pedestal_caps=sum(ped.values()),
        n_capped=sum(law.values()) + sum(ped.values()),
        s3_max_abs_db=max((abs(e) for e in errs), default=None),
        s3c_max_abs_db=s3c,
        s3c_clean_below_hz=f_lo,
        s3c_clean_above_hz=f_top,
        s3c_clean=clean,
        n_visible=int(vi.size),
    )


def _spread(values: list[Any]) -> Any:
    import numpy as np

    a = np.asarray(values, dtype=np.float64)
    if a.ndim == 1:
        return float(a.max() - a.min())
    if a.size == 0 or a.shape[-1] == 0:
        return None
    r = (a.max(axis=0) - a.min(axis=0)).ravel()
    return dict(median=float(np.median(r)), max=float(np.max(r)))


def _dfn(spectra: dict[str, Any], a: str, b: str, key: str) -> float | None:
    """``D_fn`` (rms dB over frames and band bins) of unit ``a`` against ``b`` on
    the ``heldout`` or ``fit`` frames; ``None`` when either spectrum is missing."""
    import numpy as np

    sa, sb = spectra.get(a, {}).get(key), spectra.get(b, {}).get(key)
    if sa is None or sb is None:
        return None
    return float(np.sqrt(np.mean((sa - sb) ** 2)))


def _first_with(rows: list[dict[str, Any]], spectra: dict[str, Any], key: str) -> Any:
    """The lowest-numbered restart whose unit carries the ``key`` spectrum."""
    have = [r for r in rows if key in spectra.get(r["uid"], {})]
    return min(have, key=lambda r: r["restart"]) if have else None


def _med_spread(values: list[Any]) -> dict[str, float] | None:
    import numpy as np

    a = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if a.size == 0:
        return None
    return dict(median=float(np.median(a)), spread=float(a.max() - a.min()))


def _median(values: list[Any]) -> float | None:
    import numpy as np

    a = [v for v in values if v is not None]
    return float(np.median(a)) if a else None


#: Operating-point order set: orders 1..OP_K_MAX within OP_RANGE_DB of the strongest.
OP_K_MAX = 40
OP_RANGE_DB = 30.0
#: A static share below this is left out of the floor at the operating point.
STATIC_OP_MIN = 1e-2


def _mean_offsets_db(pay: dict[str, Any]) -> Any:
    """Per class (:data:`.groups.CLASS_NAMES`) the dB a median-centred arm's level
    adds to become the mean power, ``10 log10(exp((v_class + v_c(kind))/2))`` (=
    2.1715 (v_class + v_c) dB), plus the line kind's ``10 log10(exp(v_c/2))`` as the
    last entry; ``None`` for mean-centred arms.
    From ``payload.sl.mean_power_offsets_db`` or, for older units, ``payload.sl``."""
    import numpy as np

    from experiments.likelihood_revision import groups as GR

    sl = pay.get("sl") or {}
    if sl.get("centre") != "median":
        return None
    vc = np.asarray((sl.get("common") or {}).get("v_c") or [0.0, 0.0], dtype=np.float64)
    if "mean_power_offsets_db" in sl:
        db = np.asarray(sl["mean_power_offsets_db"]["db"], dtype=np.float64)
    else:
        v = np.asarray(sl["v_all"], dtype=np.float64)
        kinds = np.asarray([GR.LINE if c.startswith("line") else GR.GAP for c in GR.CLASS_NAMES])
        db = 10.0 / math.log(10.0) * 0.5 * (v + vc[kinds])
    return np.append(db, 10.0 / math.log(10.0) * 0.5 * vc[GR.LINE])


def _op_point(pay: dict[str, Any], f_op: float) -> dict[str, Any]:
    """The fit at rotor speed ``f_op``: ``sigma_nu(f_op)``, the order-sum aerodynamic
    line level ``L_k`` (dB) and the floor at each control frequency (dB), in the
    mean-power convention (median-centred arms: :func:`_mean_offsets_db` added,
    ``L_k`` with its line class, the floor with the gap class whose octave holds
    the control frequency or, outside the gap octaves, the line kind's ``v_c``)."""
    import numpy as np

    from experiments.likelihood_revision import groups as GR

    pr = pay["params"]
    sh, fl = pr["shaft"], pr["floor"]
    lx = math.log10(f_op / float(sh.get("f_ref_rev_s", 80.0)))
    p = np.asarray(pr["profile_aero_db"], dtype=np.float64) + 10.0 * float(pr["alpha_aero"]) * lx
    level = 10.0 * np.log10(np.sum(10.0 ** (p / 10.0), axis=0))
    ctrl = np.asarray(fl["ctrl_hz"], dtype=np.float64)
    f = np.maximum(ctrl, float(fl.get("b_f_lo_hz", 30.0)))
    b = float(fl["b0"]) + float(fl["b1"]) * np.log2(f / float(fl.get("b_f_ref_hz", 2000.0)))
    s = float(fl["static_rel"])
    gain = 10.0 * np.log10(10.0 ** (b * lx) + s) if s >= STATIC_OP_MIN else 10.0 * b * lx
    floor = np.asarray(fl["ctrl_db"], dtype=np.float64) + gain
    off = _mean_offsets_db(pay)
    if off is not None:
        level = level + off[GR._line_class(np.arange(1, level.size + 1))]
        octave = np.floor(np.log2(ctrl / GR.OCTAVE_BASE_HZ)).astype(np.int64)
        inside = (octave >= 0) & (octave < GR.N_OCTAVES)
        floor = floor + np.where(
            inside, off[len(GR.ORDER_GROUPS) + np.clip(octave, 0, GR.N_OCTAVES - 1)], off[-1]
        )
    return dict(
        sigma_nu=float(sh["sigma_nu_rad_s"]) * 10.0 ** (float(sh["a_sigma"]) * lx),
        level_db=level.tolist(),
        floor_db=floor.tolist(),
        median_offsets_added=off is not None,
    )


def _op_orders(level_db: Any) -> Any:
    """0-based indices of the orders ``1..OP_K_MAX`` within ``OP_RANGE_DB`` of the strongest."""
    import numpy as np

    lv = np.asarray(level_db, dtype=np.float64)[:OP_K_MAX]
    return np.flatnonzero(lv >= lv.max() - OP_RANGE_DB)


def _op_consistency(per: list[dict[str, Any]], best: dict[str, Any]) -> dict[str, Any]:
    """Pairwise restart differences at the operating point: ``|dL_k|`` over the best
    restart's operating-point orders, the floor over its S3c-clean control
    frequencies and over all, and the spread of ``sigma_nu(f_op)``."""
    from itertools import combinations

    import numpy as np

    ks = _op_orders(best["op"]["level_db"])
    clean = np.asarray(best["sense"]["s3c_clean"], dtype=bool)
    dl, dfc, dfa = [], [], []
    for a, b in combinations(per, 2):
        la, lb = np.asarray(a["op"]["level_db"]), np.asarray(b["op"]["level_db"])
        df = np.abs(np.asarray(a["op"]["floor_db"]) - np.asarray(b["op"]["floor_db"]))
        dl.append(np.abs(la[ks] - lb[ks]))
        dfa.append(df)
        dfc.append(df[clean])
    sig = [x["op"]["sigma_nu"] for x in per]
    out: dict[str, Any] = dict(
        orders=(ks + 1).tolist(), sigma_nu_spread=max(sig) - min(sig), n_pairs=len(dl)
    )
    lv, fc, fa = (np.concatenate(p) if p else np.zeros(0) for p in (dl, dfc, dfa))
    if lv.size:
        out.update(level_median_db=float(np.median(lv)), level_p90_db=float(np.percentile(lv, 90)))
    for key, v in (("floor_clean", fc), ("floor_all", fa)):
        out[f"{key}_median_db"] = float(np.median(v)) if v.size else None
        out[f"{key}_max_db"] = float(v.max()) if v.size else None
    out.setdefault("level_median_db", None)
    out.setdefault("level_p90_db", None)
    return out


def _summarize_group(
    rows: list[dict[str, Any]], spectra: dict[str, Any], vis_o0: Any, f_op: float
) -> dict:
    from collections import Counter

    import numpy as np

    best = min(rows, key=lambda r: r["final_objective"])
    ref = {key: _first_with(rows, spectra, key) for key in ("heldout", "fit")}
    k_max = int(best["payload"]["pool"]["k_max"])
    vis = _visible(
        best["readouts"]["fit_orders"]["exp"], best["readouts"]["fit_orders"]["floor"], k_max
    )
    vi = vis - 1
    priors = _law_priors()
    per = []
    for r in sorted(rows, key=lambda r: r["restart"]):
        pr = r["payload"]["params"]
        sh = pr["shaft"]
        ho = r["readouts"]["heldout"]
        o, e = np.asarray(ho["order_obs"]), np.asarray(ho["order_exp"])
        kk = np.asarray([k for k in vis_o0 if k <= o.size], dtype=np.int64) - 1
        v4 = float(np.sqrt(np.mean((10.0 * np.log10(o[kk] / e[kk])) ** 2))) if kk.size else None
        own_vis = _visible(
            r["readouts"]["fit_orders"]["exp"], r["readouts"]["fit_orders"]["floor"], k_max
        )
        nu = r["payload"].get("nu") or {}
        sc = r["payload"].get("sigma_c") or {}
        f_ref = float(sh.get("f_ref_rev_s", 80.0))
        fc = r["readouts"]["floor_check"]
        per.append(
            dict(
                restart=r["restart"],
                uid=r["uid"],
                final_objective=r["final_objective"],
                start_objective=r["start_objective"],
                termination=r["termination"],
                iterations=r["iterations"],
                evaluations=r.get("evaluations"),
                converged=r["converged"],
                has_fit_spectrum="fit" in spectra.get(r["uid"], {}),
                d_fn_db=_dfn(spectra, r["uid"], best["uid"], "heldout"),
                d_fn_fit_db=_dfn(spectra, r["uid"], best["uid"], "fit"),
                d_fn_vs_first_heldout_db=_dfn(spectra, r["uid"], ref["heldout"]["uid"], "heldout")
                if ref["heldout"]
                else None,
                d_fn_vs_first_fit_db=_dfn(spectra, r["uid"], ref["fit"]["uid"], "fit")
                if ref["fit"]
                else None,
                sense=_sense(r, own_vis),
                floor_ctrl_hz=fc["ctrl_hz"],
                floor_model_minus_gap_db=fc["model_minus_gap_db"],
                v1=ho["v1"],
                v2=ho["v2"],
                v3=ho["v3"],
                v4=v4,
                s_per_eval=r["s_per_eval"],
                wall_s=r["wall_s"],
                device=r["device_name"],
                alpha_aero=pr["alpha_aero"],
                alpha_motor=pr["alpha_motor"],
                b0=pr["floor"]["b0"],
                b1=pr["floor"]["b1"],
                sigma_nu=sh["sigma_nu_rad_s"],
                sigma_nu_80=sh["sigma_nu_rad_s"] * (80.0 / f_ref) ** sh["a_sigma"],
                a_sigma=sh["a_sigma"],
                log_s=math.log(pr["floor"]["static_rel"]),
                laws=_laws(pr),
                prior_z=_prior_z(pr),
                op=_op_point(r["payload"], f_op),
                median_readouts=(r["payload"].get("sl") or {}).get("centre") == "median"
                and r["readouts"].get("convention") != "mean",
                nu_classes=nu.get("classes"),
                nu=nu.get("nu"),
                sigma_c=[math.exp(x) for x in sc["log_sigma_c"]] if sc else None,
                sl=r["payload"].get("sl"),
            )
        )
    prs = [r["payload"]["params"] for r in rows]
    spreads = dict(
        alpha_aero=_spread([p["alpha_aero"] for p in prs]),
        alpha_motor=_spread([p["alpha_motor"] for p in prs]),
        b0=_spread([p["floor"]["b0"] for p in prs]),
        b1=_spread([p["floor"]["b1"] for p in prs]),
        log_sigma_nu=_spread([math.log(p["shaft"]["sigma_nu_rad_s"]) for p in prs]),
        a_sigma=_spread([p["shaft"]["a_sigma"] for p in prs]),
        floor_ctrl_db=_spread([p["floor"]["ctrl_db"] for p in prs]),
        visible_line_db=_spread([np.asarray(p["profile_aero_db"])[:, vi] for p in prs]),
        visible_sigma2_phi=_spread([np.asarray(p["pedestal"]["sigma2_phase"])[vi] for p in prs]),
        visible_w_phi_hz=_spread([np.asarray(p["pedestal"]["width_phase_hz"])[vi] for p in prs]),
    )
    for x in per:
        x["a1c_fail"] = _a1c_failures(x)
    near = [x for x in per if x["d_fn_db"] is not None and x["d_fn_db"] <= D_FN_TOL_DB]
    ok_restarts = sum(1 for x in near if x["sense"]["all"])
    ok_c = sum(1 for x in per if not x["a1c_fail"])
    law_only = sum(1 for x in near if all(x["sense"][k] for k in ("law_ok", "S2", "S5")))
    fail_kinds: Counter[str] = Counter()
    for x in per:
        fail_kinds.update({f.split(" x")[0] for f in x["a1c_fail"]})
    evals = [x["evaluations"] for x in per if x["evaluations"] is not None]
    objs = [x["final_objective"] for x in per]
    law_kinds: Counter[str] = Counter()
    for x in per:
        law_kinds.update(x["sense"]["law_hits"])
    compact = dict(
        objective_range_nats=max(objs) - min(objs),
        max_d_fn_db=max((x["d_fn_db"] for x in per if x["d_fn_db"] is not None), default=None),
        laws={
            k: _med_spread([x[k] for x in per])
            for k in ("alpha_aero", "alpha_motor", "b0", "a_sigma", "sigma_nu_80")
        },
        max_abs_z_median=_median([max(abs(z) for z in x["prior_z"].values()) for x in per]),
        law_caps=sum(law_kinds.values()),
        law_cap_kinds=dict(law_kinds),
        pedestal_caps_median=_median([x["sense"]["n_pedestal_caps"] for x in per]),
        v1_median=_median([x["v1"] for x in per]),
        v3_median=_median([x["v3"] for x in per]),
        v4_median=_median([x["v4"] for x in per]),
        sigma_nu_op=_med_spread([x["op"]["sigma_nu"] for x in per]),
    )
    best_x = next(x for x in per if x["uid"] == best["uid"])
    op_cons = _op_consistency(per, best_x)
    compact["op_level_spread_median_db"] = op_cons["level_median_db"]
    prior_spread_sd = {
        k: (max(x["laws"][k] for x in per) - min(x["laws"][k] for x in per)) / priors[k][1]
        for k in LAW_KEYS
    }
    return dict(
        n_fits=len(per),
        best_uid=best["uid"],
        first_restart_with=dict(
            heldout=ref["heldout"]["restart"] if ref["heldout"] else None,
            fit=ref["fit"]["restart"] if ref["fit"] else None,
        ),
        visible_orders=vis.tolist(),
        n_converged=sum(bool(x["converged"]) for x in per),
        terminations=[x["termination"] for x in per],
        iterations_median=float(np.median([x["iterations"] for x in per])),
        evaluations_median=float(np.median(evals)) if evals else None,
        restarts_within_0p5db_and_sensible=ok_restarts,
        a1c_restarts=ok_c,
        a1c_fail_counts=dict(fail_kinds),
        law_only_restarts=law_only,
        spreads=spreads,
        prior_spread_sd=prior_spread_sd,
        compact=compact,
        op_consistency=op_cons,
        restarts=per,
    )


def _design(case: str) -> dict[str, Any] | None:
    """Rotor-speed design of the case's fit windows from the locally staged inputs;
    ``None`` when they are not cached (this never downloads); ``md2`` is skipped
    (its audio streams from ``michaels-frames``); ``d3hover`` reads its committed
    refined labels (no audio needed)."""
    import numpy as np

    from experiments.likelihood_revision import data as D

    if case == "md2":
        return dict(
            skipped="md2 not loaded: its fit audio streams from michaels-frames (large download)"
        )
    if case == "d3hover":
        speeds = [(t0, rps) for _, t0, _, rps in D.d3hover_speeds("fit")]
        source = "refined labels of the fit windows (assets/d3hover_labels.npz)"
    else:
        if case == "d3set":
            names = ("drone.wav", "actuator.csv", "isflying.csv", "StartTimestamp.csv")
            need = [D.INPUTS_ROOT / "d3set" / "source" / n for n in names]
        else:
            need = [D.INPUTS_ROOT / "november" / D.CASE_SPECS[case].recording / "fit.npz"]
        if not all(p.is_file() for p in need):
            return None
        speeds = [(w.t0, w.rps) for w in D.load_windows(case, "fit")]
        source = "fit windows of the staged inputs"
    logs = [np.log(np.maximum(rps, 1.0)) for _, rps in speeds]
    within = [float(np.sqrt(np.mean(np.var(lg, axis=1)))) for lg in logs]
    means = [float(lg.mean()) for lg in logs]
    return dict(
        t0_s=[t0 for t0, _ in speeds],
        mean_rps=[float(rps.mean()) for _, rps in speeds],
        sd_log_within=within,
        sd_log_within_pooled=float(np.sqrt(np.mean(np.square(within)))),
        sd_log_between=float(np.std(means, ddof=1)) if len(means) > 1 else None,
        speed_source=source,
    )


def _f_op(
    case: str, design: dict[str, Any] | None, rows: list[dict[str, Any]]
) -> tuple[float, str]:
    """The case's operating rotor speed (mean over rotors and fit frames) and its source."""
    import numpy as np

    if design and "mean_rps" in design:
        return float(np.mean(design["mean_rps"])), design["speed_source"]
    import data_processing
    from experiments.likelihood_revision.data import CASE_SPECS

    cs = CASE_SPECS[case]
    side = Path(data_processing.__file__).parent / "refined_labels" / f"{cs.recording}.npz"
    if case == "md2" and side.is_file():
        with np.load(side) as z:
            ft, r = np.asarray(z["ft"]), np.asarray(z["r_refined"])
        sel = np.zeros(ft.size, dtype=bool)
        for s in cs.fit_starts:
            sel |= (ft >= s) & (ft < s + cs.fit_dur)
        return float(r[:, sel].mean()), (
            f"rps_refined of the fit windows from the committed sidecar refined_labels/"
            f"{cs.recording}.npz (the units store no per-frame speeds, only their range)"
        )
    b = rows[0]["payload"]["pool"]["batch"]
    return math.sqrt(b["carrier_min_rev_s"] * b["carrier_max_rev_s"]), (
        "geometric mean of the units' carrier speed range (fit windows not cached)"
    )


def _lbfgs_best(by_opt: dict[str, Any]) -> dict[str, Any] | None:
    rs: list[dict[str, Any]] = by_opt.get("lbfgs", {}).get("restarts", [])
    return min(rs, key=lambda x: x["final_objective"]) if rs else None


def _op_diff(x: dict[str, Any], ref: dict[str, Any], ks: Any, clean: Any) -> dict[str, Any]:
    """``x`` minus ``ref`` at the operating point over orders ``ks`` and the clean
    control frequencies ``clean``."""
    import numpy as np

    lx, lr = np.asarray(x["op"]["level_db"]), np.asarray(ref["op"]["level_db"])
    ks = ks[ks < min(lx.size, lr.size)]
    d = lx[ks] - lr[ks]
    df = (np.asarray(x["op"]["floor_db"]) - np.asarray(ref["op"]["floor_db"]))[clean]
    return dict(
        uid=x["uid"],
        n_orders=int(ks.size),
        level_rms_db=float(np.sqrt(np.mean(d**2))) if d.size else None,
        level_max_abs_db=float(np.max(np.abs(d))) if d.size else None,
        sigma_nu_diff=x["op"]["sigma_nu"] - ref["op"]["sigma_nu"],
        floor_clean_mean_db=float(np.mean(df)) if df.size else None,
        floor_clean_max_abs_db=float(np.max(np.abs(df))) if df.size else None,
    )


def _cross_arm_op(groups: dict[str, Any], ref_uid: str) -> list[dict[str, Any]]:
    """Every arm's best L-BFGS restart against the case's best ``O0`` fit at the
    operating point (that fit's orders and clean control frequencies)."""
    import numpy as np

    ref = next(
        x
        for by in groups.values()
        for g in by.values()
        for x in g["restarts"]
        if x["uid"] == ref_uid
    )
    ks = _op_orders(ref["op"]["level_db"])
    clean = np.asarray(ref["sense"]["s3c_clean"], dtype=bool)
    res = []
    for arm, by_opt in groups.items():
        x = _lbfgs_best(by_opt)
        if x is not None:
            res.append(dict(arm=arm, **_op_diff(x, ref, ks, clean)))
    return res


def _cross_flight(out: dict[str, Any]) -> list[dict[str, Any]]:
    """``nov22`` minus ``nov18`` at each shared arm's best L-BFGS restart, each at its
    own operating speed: ``L_k`` over the orders of both, ``sigma_nu(f_op)``, the floor
    over the control frequencies clean on both, and the laws side by side."""
    import numpy as np

    if "nov18" not in out or "nov22" not in out:
        return []
    res = []
    for arm in out["nov18"]["arms"]:
        a = _lbfgs_best(out["nov18"]["arms"][arm])
        b = _lbfgs_best(out["nov22"]["arms"].get(arm, {}))
        if a is None or b is None:
            continue
        ks = np.intersect1d(_op_orders(a["op"]["level_db"]), _op_orders(b["op"]["level_db"]))
        clean = np.asarray(a["sense"]["s3c_clean"]) & np.asarray(b["sense"]["s3c_clean"])
        res.append(
            dict(
                arm=arm,
                best=dict(nov18=a["uid"], nov22=b["uid"]),
                f_op=dict(nov18=out["nov18"]["f_op_rev_s"], nov22=out["nov22"]["f_op_rev_s"]),
                sigma_nu_op=dict(nov18=a["op"]["sigma_nu"], nov22=b["op"]["sigma_nu"]),
                laws=dict(nov18=a["laws"], nov22=b["laws"]),
                **{k: v for k, v in _op_diff(b, a, ks, clean).items() if k != "uid"},
            )
        )
    return res


def cmd_summarize(args: argparse.Namespace) -> int:
    import numpy as np

    fits = Path(args.fits)
    rows = [json.loads(p.read_text()) for p in sorted((fits / "raw").glob("*.json"))]
    spectra: dict[str, dict[str, Any]] = {}
    for p in sorted((fits / "spectra").glob("*.npz")):
        with np.load(p) as z:
            spectra[p.stem] = {
                key: np.asarray(z[f"{key}_db"], dtype=np.float64)
                for key in ("heldout", "fit")
                if f"{key}_db" in z.files
            }
    overlay = (
        _mean_overlay(rows, spectra, Path(args.mean_readouts))
        if args.mean_readouts
        else dict(replaced=[], pending=[])
    )
    dest = Path(args.summary_out or fits)
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    for case in sorted({r["case"] for r in rows}):
        cr = [r for r in rows if r["case"] == case]
        o0 = [r for r in cr if r["arm"] == "O0"] or cr
        ref = min(o0, key=lambda r: r["final_objective"])
        with_fit = [r for r in o0 if "fit" in spectra.get(r["uid"], {})]
        ref_fit = min(with_fit, key=lambda r: r["final_objective"]) if with_fit else None
        ho = ref["readouts"]["heldout"]
        vis_o0 = _visible(ho["order_exp"], ho["order_floor"], int(ref["payload"]["pool"]["k_max"]))
        design = _design(case) or {}
        f_op, f_src = _f_op(case, design, cr)
        design.update(f_op_rev_s=f_op, f_op_source=f_src)
        groups: dict[str, Any] = {}
        cross = []
        for arm in sorted({r["arm"] for r in cr}, key=_arm_order):
            groups[arm] = {}
            for opt in sorted({r["optimiser"] for r in cr if r["arm"] == arm}):
                g = [r for r in cr if r["arm"] == arm and r["optimiser"] == opt]
                groups[arm][opt] = _summarize_group(g, spectra, vis_o0, f_op)
            b = min((r for r in cr if r["arm"] == arm), key=lambda r: r["final_objective"])
            bx = next(
                x for g in groups[arm].values() for x in g["restarts"] if x["uid"] == b["uid"]
            )
            bests = [g["best_uid"] for g in groups[arm].values()]
            cross.append(
                dict(
                    arm=arm,
                    best_uid=b["uid"],
                    d_fn_vs_o0_heldout_db=_dfn(spectra, b["uid"], ref["uid"], "heldout"),
                    d_fn_vs_o0_fit_db=_dfn(spectra, b["uid"], ref_fit["uid"], "fit")
                    if ref_fit
                    else None,
                    optimisers_best_d_fn_db=_dfn(spectra, bests[0], bests[1], "heldout")
                    if len(bests) == 2
                    else None,
                    v3=bx["v3"],
                    v4=bx["v4"],
                )
            )
            cross[-1].update(_acceptance(groups[arm], cross[-1]["optimisers_best_d_fn_db"]))
        out[case] = dict(
            v4_visible_orders_from=ref["uid"],
            v4_visible_orders=vis_o0.tolist(),
            fit_frame_o0_ref=ref_fit["uid"] if ref_fit else None,
            f_op_rev_s=f_op,
            design=design,
            arms=groups,
            cross_arm=cross,
            cross_arm_op=_cross_arm_op(groups, ref["uid"]),
            qsl=_qsl_summary(cr),
            held_width=_held_width_summary(cr),
        )
        if relative_qsl := _qsl_summary(cr, relative=True):
            out[case]["qsl_relative"] = relative_qsl
    cross_flight = _cross_flight(out)
    summary = dict(cases=out, cross_flight=cross_flight, law_priors=_law_priors())
    (dest / "summary.json").write_text(json.dumps(_finite(summary), indent=1))
    n_lines = _write_fits_md(dest, out, cross_flight)
    sandwich = Path(args.real_sandwich) if args.real_sandwich else None
    verdict = dict(
        stationarity=dict(
            n_units=len(rows), n_converged=sum(bool(r.get("converged")) for r in rows)
        ),
        mean_overlay=dict(source=args.mean_readouts, **overlay),
        a2=_a2(out),
        a4=_a4(out, {r["uid"]: r for r in rows}, sandwich, cross_flight),
    )
    (dest / "verdict.json").write_text(json.dumps(_finite(verdict), indent=1))
    n_verdict = _write_verdict_md(dest, verdict)
    print(
        f"wrote {dest}/summary.json, summary.md ({n_lines} lines), summary_detail.md, "
        f"verdict.json and verdict.md ({n_verdict} lines) ({len(rows)} units; mean overlay: "
        f"{len(overlay['replaced'])} replaced, {len(overlay['pending'])} pending)"
    )
    return 0


def _arm_order(arm: str) -> tuple[int, str]:
    return (PILOT_ARMS.index(arm) if arm in PILOT_ARMS else len(PILOT_ARMS), arm)


def _f(v: Any, fmt: str = ".3g", none: str = "-") -> str:
    return none if v is None else format(v, fmt)


def _vec(v: Any, fmt: str = ".2g") -> str:
    return "-" if v is None else " ".join(_f(x, fmt) for x in v)


def _counts(items: Any) -> str:
    from collections import Counter

    return ", ".join(k if n == 1 else f"{k} x{n}" for k, n in Counter(items).items())


def _best_restart(by_opt: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """``(optimiser, restart record)`` of the lowest objective over an arm's groups."""
    return min(
        ((o, x) for o, g in by_opt.items() for x in g["restarts"]),
        key=lambda t: t[1]["final_objective"],
    )


def _short(uid: str) -> str:
    return uid.split("__", 2)[-1]


def _dag(g: dict[str, Any]) -> str:
    """``†`` when a restart's readouts are still in the median convention."""
    return "†" if any(x["median_readouts"] for x in g["restarts"]) else ""


def _a1(g: dict[str, Any]) -> str:
    n = f"{g['restarts_within_0p5db_and_sensible']}/{g['n_fits']}"
    return f"unscored† ({n})" if _dag(g) else n


def _a1c(g: dict[str, Any]) -> str:
    n = f"{g['a1c_restarts']}/{g['n_fits']}"
    return f"unscored† ({n})" if _dag(g) else n


def _a1c_failures(x: dict[str, Any]) -> list[str]:
    """Why one restart fails A1c (amendment 8; empty: it passes): ``D_fn <= 0.5 dB``
    to the group's best, no fitted-law bound hit (pinned laws never count), no
    ``W_phi`` at its cap, S2, S3c (no clean control frequency with a gap
    reference is ``S3c n/a``, unavailable, not a pass), S4 (the physical limit on
    the visible orders, every arm) and S5. ``sigma2_phi`` at its cap is not counted."""
    s = x["sense"]
    bad = []
    if x["d_fn_db"] is None:
        bad.append("D_fn n/a")
    elif x["d_fn_db"] > D_FN_TOL_DB:
        bad.append("D_fn")
    bad += [k if n == 1 else f"{k} x{n}" for k, n in s["law_hits"].items()]
    w = s["pedestal_caps"]["W_phi"]
    if w:
        bad.append("W_phi" if w == 1 else f"W_phi x{w}")
    if not s["S2"]:
        bad.append("S2")
    if s["s3c_max_abs_db"] is None:
        bad.append("S3c n/a")
    elif not s["S3c"]:
        bad.append("S3c")
    bad += [k for k in ("S4", "S5") if not s[k]]
    return bad


def _acceptance(by_opt: dict[str, Any], d_opt: float | None) -> dict[str, str]:
    """Overall A1 / A1c of one arm on one case: Adam and L-BFGS each with 4
    restarts, at least 3 passing each, and the two optimisers' best fits within
    0.5 dB ``D_fn``; ``incomplete`` when an optimiser has fewer than 4 restarts."""
    need = ("adam", "lbfgs")
    short = [f"{o} n={by_opt[o]['n_fits'] if o in by_opt else 0}" for o in need
             if o not in by_opt or by_opt[o]["n_fits"] < 4]  # fmt: skip
    pending = any(x["median_readouts"] for g in by_opt.values() for x in g.get("restarts", []))
    out = {}
    for key, cnt in (("A1", "restarts_within_0p5db_and_sensible"), ("A1c", "a1c_restarts")):
        if pending:
            out[f"overall_{key}"] = "unscored (median readouts pending)"
            continue
        if short:
            out[f"overall_{key}"] = "incomplete (" + ", ".join(short) + ")"
            continue
        why = [f"{o} {by_opt[o][cnt]}/{by_opt[o]['n_fits']}" for o in need if by_opt[o][cnt] < 3]
        if d_opt is None or d_opt > D_FN_TOL_DB:
            why.append(f"adam-lbfgs D_fn {_f(d_opt, '.2f')}")
        out[f"overall_{key}"] = "pass" if not why else "fail (" + ", ".join(why) + ")"
    return out


def _qsl_summary(rows: list[dict[str, Any]], *, relative: bool = False) -> dict[str, Any] | None:
    """Report legacy and normalized-start weights separately; never conflate them."""
    q = [
        rec for r in sorted(rows, key=lambda r: r["uid"])
        if (rec := r["payload"].get("qsl"))
        and (rec.get("weight_source") == "normalized_start") == relative
    ]  # fmt: skip
    if not q:
        return None
    rec = dict(q[0])
    if relative:
        rec["weight_records"] = sorted({x["weights_sha256"] for x in q})
    else:
        rec["pilots"] = sorted({x["pilot_unit"] for x in q})
    return rec


def _held_width_summary(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The held ``W_phi`` of a case's ``held_width`` units (``payload.held_width``):
    the arms, the distinct held values and their provenance; ``None`` without any."""
    h = [r for r in rows if r["payload"].get("held_width")]
    if not h:
        return None
    rec = h[0]["payload"]["held_width"]
    return dict(
        arms=sorted({r["arm"] for r in h}),
        width_phase_hz=sorted({round(float(w), 6) for r in h
                               for w in r["payload"]["held_width"]["width_phase_hz"]}),
        rule=rec["rule"],
        measured=False,
    )  # fmt: skip


def _held_width_lines(c: dict[str, Any]) -> list[str]:
    h = c.get("held_width")
    if not h:
        return []
    ws = ", ".join(f"{w:.3f}" for w in h["width_phase_hz"])
    return [
        f"Held phase widths ({', '.join(h['arms'])}): W_phi = {ws} Hz for every order, "
        f"{h['rule']}. Their W_phi spreads are zero by construction, their W_phi caps "
        "cannot be hit, and S4 reads the held value, not a measured width.",
        "",
    ]


def _qsl_lines(c: dict[str, Any], *, relative: bool = False) -> list[str]:
    q = c.get("qsl_relative" if relative else "qsl")
    if not q:
        return []
    src = q.get("phi_source") or {}

    def cell(key: str, i: int) -> str:
        mark = "†" if (src.get(key) or [None] * (i + 1))[i] == "kind" else ""
        return _f(q[f"phi_{key}"][i]) + mark

    source = (
        f"QSLrelpw normalized_start (weight SHA-256: {', '.join(q['weight_records'])}; "
        if relative
        else f"QSL dispersion (pilot {', '.join(q['pilots'])}; "
    )

    lines = [
        f"{source}phi = max(1, phi_blk, phi_win), "
        "eta = 1/phi; dof of the block / window estimates; † the kind's pooled value, "
        "class under 8 dof):",
        "",
        "| class | phi_blk | phi_win | phi | dof blk / win |",
        "|---|--:|--:|--:|---|",
    ]
    for i, name in enumerate(q["classes"]):
        lines.append(
            f"| {name} | {cell('blk', i)} | {cell('win', i)} | {_f(q['phi'][i])} | "
            f"{q['dof']['blk'][i]} / {q['dof']['win'][i]} |"
        )
    return lines + [""]


# ── final readout: mean-power overlay, A2, A4 ────────────────────────────────

#: The laws of the time-block sandwich (``lr_twin.py real``), in its coordinates.
SANDWICH_LAWS = ("alpha_a", "alpha_m", "b0", "b1", "log_sigma_nu", "a_sigma", "log_s")
A2_MARGIN_DB = 0.30
A4_PROFILE_DB = 2.0
A4_LAW_Z = 3.0


def _overlay_key(row: dict[str, Any]) -> str:
    """What a mean-power replacement must share with the original unit: uid,
    optimiser, restart, objective, acoustic params and the SL fitted hyperparameters
    (not the added ``sl.mean_power_offsets_db``)."""
    pay = row["payload"]
    return json.dumps(
        dict(
            uid=row["uid"],
            optimiser=row["optimiser"],
            restart=row["restart"],
            objective=row["final_objective"],
            params=pay["params"],
            hyper=(pay.get("sl") or {}).get("hyper"),
        ),
        sort_keys=True,
    )


def _mean_overlay(rows: list[dict[str, Any]], spectra: dict[str, Any], root: Path) -> dict:
    """Read-only overlay of mean-power readouts (``<root>/{raw,spectra}``, written by
    ``readout``) over median-centred units still in the median convention; nothing
    is copied. A replacement is taken only whole (unit and spectra) and only if
    :func:`_overlay_key` matches, its readouts are in the mean convention and its
    spectra exist with the original shapes; any mismatch aborts with the reasons.
    Units without a replacement stay as they are (``pending``: † and unscored)."""
    import numpy as np

    res: dict[str, list[str]] = dict(replaced=[], pending=[])
    errors = []
    for i, r in enumerate(rows):
        sl = r["payload"].get("sl") or {}
        if sl.get("centre") != "median" or r["readouts"].get("convention") == "mean":
            continue
        p, sp = root / "raw" / f"{r['uid']}.json", root / "spectra" / f"{r['uid']}.npz"
        if not p.is_file():
            res["pending"].append(r["uid"])
            continue
        m = json.loads(p.read_text())
        why = []
        if _overlay_key(m) != _overlay_key(r):
            why.append("uid/optimiser/restart/objective/params/SL hyperparameters differ")
        ro = m.get("readouts") or {}
        if ro.get("convention") != "mean" or (ro.get("heldout") or {}).get("convention") != "mean":
            why.append("readouts not in the mean convention")
        new: dict[str, Any] = {}
        if not sp.is_file():
            why.append("corrected spectra missing")
        else:
            with np.load(sp) as z:
                new = {
                    k: np.asarray(z[f"{k}_db"], dtype=np.float64)
                    for k in ("heldout", "fit")
                    if f"{k}_db" in z.files
                }
            old = spectra.get(r["uid"], {})
            for k in ("heldout", "fit"):
                if k in old and (k not in new or new[k].shape != old[k].shape):
                    why.append(f"{k} spectrum missing or of another shape")
            if "heldout" not in new:
                why.append("heldout spectrum missing")
        if why:
            errors.append(f"{r['uid']}: " + "; ".join(why))
            continue
        rows[i] = m
        spectra[r["uid"]] = new
        res["replaced"].append(r["uid"])
    if errors:
        raise SystemExit("mean-readout overlay mismatch (nothing mixed):\n  " + "\n  ".join(errors))
    return res


def _restart_of(c: dict[str, Any], uid: str) -> dict[str, Any]:
    return next(
        x
        for by in c["arms"].values()
        for g in by.values()
        for x in g["restarts"]
        if x["uid"] == uid
    )


def _a2(out: dict[str, Any]) -> list[dict[str, Any]]:
    """A2 per case and arm: the arm's lowest-objective endpoint against the case's
    best O0 fit, held-out V3 and V4 (V4 on that O0 fit's visible orders), each
    within :data:`A2_MARGIN_DB`; unscored while either readout is median-convention."""
    res = []
    for case, c in out.items():
        ref = _restart_of(c, c["v4_visible_orders_from"])
        for x in c["cross_arm"]:
            b = _restart_of(c, x["best_uid"])
            pending = b["median_readouts"] or ref["median_readouts"]
            row: dict[str, Any] = dict(
                case=case,
                arm=x["arm"],
                endpoint=b["uid"],
                o0_reference=ref["uid"],
                completeness=", ".join(
                    f"{o} n={g['n_fits']}" for o, g in c["arms"][x["arm"]].items()
                ),
            )
            for v in ("v3", "v4"):
                d = None if b[v] is None or ref[v] is None else b[v] - ref[v]
                row[f"d_{v}_db"] = d
                row[f"{v}_check"] = (
                    "unscored (median readouts pending)"
                    if pending
                    else "missing"
                    if d is None
                    else "pass"
                    if d <= A2_MARGIN_DB
                    else "fail"
                )
            res.append(row)
    return res


def _a4_profile(r18: dict[str, Any], r22: dict[str, Any]) -> dict[str, Any]:
    """The visible mean profile ``hierarchy.pbar_aero_db`` (at the reference speed;
    median-centred arms with their line-class mean-power offsets) over the orders
    visible (line over floor >= 3 dB on the fit frames) at both endpoints: rms of
    nov22 - nov18 and the 2 dB test."""
    import numpy as np

    from experiments.likelihood_revision import groups as GR

    vis, pbar = [], []
    for r in (r18, r22):
        pay = r["payload"]
        fo = r["readouts"]["fit_orders"]
        vis.append(set(_visible(fo["exp"], fo["floor"], int(pay["pool"]["k_max"])).tolist()))
        hier = pay.get("hierarchy") or {}
        p = np.asarray(
            hier["pbar_aero_db"]
            if "pbar_aero_db" in hier
            else np.mean(pay["params"]["profile_aero_db"], axis=0),
            dtype=np.float64,
        )
        off = _mean_offsets_db(pay)
        if off is not None:
            p = p + off[GR._line_class(np.arange(1, p.size + 1))]
        pbar.append(p)
    n = min(p.size for p in pbar)
    ks = np.asarray(sorted(k for k in vis[0] & vis[1] if k <= n), dtype=np.int64)
    d = pbar[1][ks - 1] - pbar[0][ks - 1]
    rms = float(np.sqrt(np.mean(d**2))) if ks.size else None
    return dict(
        orders=ks.tolist(),
        n_orders=int(ks.size),
        rms_db=rms,
        check="missing (no common visible order)"
        if rms is None
        else "pass"
        if rms <= A4_PROFILE_DB
        else "fail",
    )


def _a4_laws(
    sw18: dict[str, Any] | None, sw22: dict[str, Any] | None, held: set[str]
) -> dict[str, dict[str, Any]]:
    """Per sandwich law: ``held`` (pinned by the arm, not measured), ``missing`` (no
    sandwich on a flight, or no valid SE), else ``|d| / hypot(se18, se22)`` and the
    3-SE test."""
    res = {}
    for law in SANDWICH_LAWS:
        if law in held:
            res[law] = dict(check="held")
            continue
        a = (sw18 or {}).get("laws", {}).get(law)
        b = (sw22 or {}).get("laws", {}).get(law)
        if a is None or b is None:
            res[law] = dict(check="missing (no sandwich)")
            continue
        se = [x.get("se_sandwich") for x in (a, b)]
        if not all(s is not None and math.isfinite(s) and s > 0 for s in se):
            res[law] = dict(check="missing (no valid SE)")
            continue
        z = abs(b["value"] - a["value"]) / math.hypot(*se)
        res[law] = dict(
            nov18=a["value"], nov22=b["value"], se18=se[0], se22=se[1], z=z,
            check="pass" if z <= A4_LAW_Z else "fail",
        )  # fmt: skip
    return res


def _a4(
    out: dict[str, Any],
    rows_by_uid: dict[str, dict[str, Any]],
    sandwich: Path | None,
    cross_flight: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """A4 per arm on nov18 vs nov22 at the time-block sandwich's endpoints (the
    arm's lowest-objective endpoint where a flight has no sandwich; its law gate
    is then missing). The amendment-10 strong-order profile at f_op (best L-BFGS
    endpoints, other orders) is carried beside it, not mixed in."""
    if "nov18" not in out or "nov22" not in out:
        return []
    strong = {x["arm"]: x for x in cross_flight}
    res = []
    for arm in sorted(set(out["nov18"]["arms"]) & set(out["nov22"]["arms"]), key=_arm_order):
        ends, sws, notes = {}, {}, []
        for c in ("nov18", "nov22"):
            path = sandwich / f"{c}__{arm}.json" if sandwich else None
            rec = json.loads(path.read_text()) if path is not None and path.is_file() else None
            sw_uid = Path(rec["source"]["path"]).stem if rec else None
            row = rows_by_uid.get(sw_uid) if sw_uid else None
            if rec is not None and (
                row is None or row["final_objective"] != rec["source"]["objective"]
            ):
                notes.append(f"{c}: sandwich endpoint {sw_uid} does not match the fit units")
                rec, row = None, None
            elif rec is None:
                err = path is not None and path.with_suffix(".err").is_file()
                notes.append(f"{c}: no time-block sandwich" + (" (job failed)" if err else ""))
            if row is None:
                cand = [r for r in rows_by_uid.values() if r["case"] == c and r["arm"] == arm]
                row = min(cand, key=lambda r: r["final_objective"])
            ends[c], sws[c] = row, rec
        held = {"log_s" if k == "ln_s" else k for k in _pinned_laws(ends["nov18"]["payload"])}
        laws = _a4_laws(sws["nov18"], sws["nov22"], held)
        prof = _a4_profile(ends["nov18"], ends["nov22"])
        checks = [prof["check"]] + [v["check"] for v in laws.values() if v["check"] != "held"]
        pending = any(
            (r["payload"].get("sl") or {}).get("centre") == "median"
            and r["readouts"].get("convention") != "mean"
            for r in ends.values()
        )
        overall = (
            "fail"
            if "fail" in checks
            else "incomplete"
            if any(ch.startswith("missing") for ch in checks)
            else "pass"
        )
        s = strong.get(arm) or {}
        res.append(
            dict(
                arm=arm,
                endpoints={c: r["uid"] for c, r in ends.items()},
                sandwich={c: sws[c] is not None for c in ends},
                converged={c: bool(r.get("converged")) for c, r in ends.items()},
                notes=notes,
                visible_profile=prof,
                laws=laws,
                overall=overall,
                median_readouts_pending=pending,
                strong_profile_f_op=dict(
                    rms_db=s.get("level_rms_db"),
                    n_orders=s.get("n_orders"),
                    endpoints=s.get("best"),
                ),
            )
        )
    return res


def _write_verdict_md(dest: Path, v: dict[str, Any]) -> int:
    st, ov = v["stationarity"], v["mean_overlay"]
    lines = [
        "# Likelihood revision: final A2 / A4 readout",
        "",
        f"Stationarity: {st['n_converged']} of {st['n_units']} fit units converged "
        "(spec convergence rule)." + (" No fit has passed it." if st["n_converged"] == 0 else ""),
        f"Mean-power overlay ({ov['source'] or 'not given'}): {len(ov['replaced'])} median-centred "
        f"units replaced, {len(ov['pending'])} pending (their A1/A1c/A2 unscored, † in summary.md).",
        "",
        f"**A2**: each arm's lowest-objective endpoint minus the case's best O0 fit, held-out V3 "
        f"and V4 (V4 on that O0 fit's visible orders), each <= {A2_MARGIN_DB:.2f} dB.",
        "",
        "| case | arm | endpoint | O0 reference | dV3 dB | V3 | dV4 dB | V4 | restarts |",
        "|---|---|---|---|--:|---|--:|---|---|",
    ]
    for x in v["a2"]:
        lines.append(
            f"| {x['case']} | {x['arm']} | {_short(x['endpoint'])} | {_short(x['o0_reference'])} | "
            f"{_f(x['d_v3_db'], '+.2f')} | {x['v3_check']} | {_f(x['d_v4_db'], '+.2f')} | "
            f"{x['v4_check']} | {x['completeness']} |"
        )
    lines += [
        "",
        f"**A4** (nov22 vs nov18) at the time-block sandwich's endpoints (else the lowest-"
        f"objective endpoint, law gate missing): visible mean profile = hierarchy.pbar_aero_db at "
        f"the reference speed over the orders visible (>= {VISIBLE_DB:g} dB over the floor) on "
        f"both, rms <= {A4_PROFILE_DB:g} dB; laws |d| / hypot(se_sandwich) <= {A4_LAW_Z:g} "
        "(held = pinned, not measured). 'strong f_op' is the amendment-10 order-summed profile at "
        "each flight's f_op (orders within 30 dB of the strongest, best L-BFGS endpoints): a "
        "different order set, shown for contrast only.",
        "",
        "| arm | endpoints nov18 / nov22 | sandwich | profile rms dB (orders) | profile | laws z | "
        "strong f_op rms dB (orders) | A4 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for x in v["a4"]:
        e, sw, p, s = x["endpoints"], x["sandwich"], x["visible_profile"], x["strong_profile_f_op"]
        laws = ", ".join(
            f"{k} {_f(d['z'], '.1f')}{'' if d['check'] == 'pass' else '!'}"
            if "z" in d
            else f"{k} {d['check']}"
            for k, d in x["laws"].items()
        )
        lines.append(
            f"| {x['arm']} | {_short(e['nov18'])} / {_short(e['nov22'])} | "
            f"{'yes' if sw['nov18'] else 'no'} / {'yes' if sw['nov22'] else 'no'} | "
            f"{_f(p['rms_db'], '.2f')} ({p['n_orders']}) | {p['check']} | {laws} | "
            f"{_f(s['rms_db'], '.2f')} ({_f(s['n_orders'], 'd')}) | {x['overall']}"
            + (" †" if x["median_readouts_pending"] else "")
            + " |"
        )
    notes = [f"- {x['arm']}: {n}" for x in v["a4"] for n in x["notes"]]
    if notes:
        lines += ["", "A4 endpoint notes:", "", *notes]
    (dest / "verdict.md").write_text("\n".join(lines) + "\n")
    return len(lines)


def _compact_lines(c: dict[str, Any]) -> list[str]:
    def ms(d: dict[str, float] | None) -> str:
        return "-" if d is None else f"{d['median']:.3g} [{d['spread']:.2g}]"

    lines = [
        "| arm | opt | n | termination | obj range nats | max D_fn dB | alpha_a | alpha_m | b0 | "
        "a_sigma | sigma_nu(80) | sigma_nu(f_op) | op-level spread dB | max abs z | law caps | "
        "ped caps | V1 | V3 | V4 | A1 | A1c | A1c fails | law-only |",
        "|---|---|--:|---|--:|--:|---|---|---|---|---|---|--:|--:|---|--:|--:|--:|--:|--:|--:|---|--:|",
    ]
    for arm, by_opt in c["arms"].items():
        for opt, g in by_opt.items():
            cp, lw = g["compact"], g["compact"]["laws"]
            kinds = ", ".join(f"{k} {n}" for k, n in cp["law_cap_kinds"].items())
            lines.append(
                f"| {arm} | {opt} | {g['n_fits']} | {_counts(g['terminations'])} | "
                f"{_f(cp['objective_range_nats'], '.0f')} | {_f(cp['max_d_fn_db'], '.2f')} | "
                f"{ms(lw['alpha_aero'])} | {ms(lw['alpha_motor'])} | {ms(lw['b0'])} | "
                f"{ms(lw['a_sigma'])} | {ms(lw['sigma_nu_80'])} | {ms(cp['sigma_nu_op'])} | "
                f"{_f(cp['op_level_spread_median_db'], '.2f')} | "
                f"{_f(cp['max_abs_z_median'], '.1f')} | "
                f"{cp['law_caps']}{f' ({kinds})' if kinds else ''} | "
                f"{_f(cp['pedestal_caps_median'], '.1f')} | {_f(cp['v1_median'], '.4f')}{_dag(g)} | "
                f"{_f(cp['v3_median'], '.2f')}{_dag(g)} | {_f(cp['v4_median'], '.2f')}{_dag(g)} | "
                f"{_a1(g)} | {_a1c(g)} | "
                f"{', '.join(f'{k} {n}' for k, n in g['a1c_fail_counts'].items()) or '-'} | "
                f"{g['law_only_restarts']}/{g['n_fits']} |"
            )
    return lines


def _op_lines(c: dict[str, Any]) -> list[str]:
    lines = [
        "| arm | opt | orders | dL median dB | dL p90 dB | floor clean med / max dB | "
        "floor all med / max dB | sigma_nu(f_op) spread |",
        "|---|---|--:|--:|--:|---|---|--:|",
    ]
    for arm, by_opt in c["arms"].items():
        for opt, g in by_opt.items():
            o = g["op_consistency"]
            lines.append(
                f"| {arm} | {opt} | {len(o['orders'])} | {_f(o['level_median_db'], '.2f')} | "
                f"{_f(o['level_p90_db'], '.2f')} | {_f(o['floor_clean_median_db'], '.2f')} / "
                f"{_f(o['floor_clean_max_db'], '.2f')} | {_f(o['floor_all_median_db'], '.2f')} / "
                f"{_f(o['floor_all_max_db'], '.2f')} | {_f(o['sigma_nu_spread'], '.2g')} |"
            )
    return lines


def _cross_arm_op_lines(c: dict[str, Any]) -> list[str]:
    lines = [
        "| arm | best L-BFGS | orders | dL rms dB | dL max dB | d sigma_nu(f_op) | "
        "d floor clean mean / max dB |",
        "|---|---|--:|--:|--:|--:|---|",
    ]
    for x in c["cross_arm_op"]:
        lines.append(
            f"| {x['arm']} | {_short(x['uid'])} | {x['n_orders']} | "
            f"{_f(x['level_rms_db'], '.2f')} | {_f(x['level_max_abs_db'], '.2f')} | "
            f"{_f(x['sigma_nu_diff'], '.2g')} | {_f(x['floor_clean_mean_db'], '.2f')} / "
            f"{_f(x['floor_clean_max_abs_db'], '.2f')} |"
        )
    return lines


def _prior_lines(c: dict[str, Any]) -> list[str]:
    lines = [
        "| arm | opt | " + " | ".join(LAW_KEYS) + " |",
        "|---|---|" + "---|" * len(LAW_KEYS),
    ]
    for arm, by_opt in c["arms"].items():
        for opt, g in by_opt.items():
            rs = g["restarts"]
            pinned = set(rs[0]["sense"]["pinned_laws"])
            cells = [
                "pinned"
                if k in pinned
                else "/".join(_f(x["laws"][k]) for x in rs)
                + " (z "
                + "/".join(_f(x["prior_z"][k], ".1f") for x in rs)
                + f") Δ{_f(g['prior_spread_sd'][k], '.2g')}"
                for k in LAW_KEYS
            ]
            lines.append(f"| {arm} | {opt} | " + " | ".join(cells) + " |")
    return lines


def _floor_lines(c: dict[str, Any]) -> list[str]:
    best = [(arm, *_best_restart(by_opt)) for arm, by_opt in c["arms"].items()]
    ctrl = best[0][2]["floor_ctrl_hz"]
    lines = [
        "| arm | best fit | S3 dB | S3c dB | clean < Hz | clean > Hz | "
        + " | ".join(f"{h:.0f}" for h in ctrl)
        + " |",
        "|---|---|--:|--:|--:|--:|" + "--:|" * len(ctrl),
    ]
    for arm, _, x in best:
        s = x["sense"]
        cells = [
            _f(e, ".1f") + ("*" if ok and e is not None else "")
            for e, ok in zip(x["floor_model_minus_gap_db"], s["s3c_clean"], strict=True)
        ]
        lines.append(
            f"| {arm} | {_short(x['uid'])} | {_f(s['s3_max_abs_db'], '.1f')} | "
            f"{_f(s['s3c_max_abs_db'], '.1f')} | {_f(s['s3c_clean_below_hz'], '.0f')} | "
            f"{_f(s['s3c_clean_above_hz'], '.0f')} | " + " | ".join(cells) + " |"
        )
    return lines


def _design_lines(d: dict[str, Any]) -> list[str]:
    op = f"Operating speed f_op = {d['f_op_rev_s']:.2f} rev/s ({d['f_op_source']})."
    if "t0_s" not in d:
        return [op + (f" Design: {d['skipped']}." if "skipped" in d else ""), ""]
    return [
        op,
        f"Design (fit windows): between-window sd of ln f {_f(d['sd_log_between'], '.3f')}, "
        f"pooled within-window sd {_f(d['sd_log_within_pooled'], '.3f')}.",
        "",
        "| window t0 s | " + " | ".join(f"{t:g}" for t in d["t0_s"]) + " |",
        "|---|" + "--:|" * len(d["t0_s"]),
        "| mean f rev/s | " + " | ".join(f"{v:.1f}" for v in d["mean_rps"]) + " |",
        "| sd ln f within | " + " | ".join(f"{v:.3f}" for v in d["sd_log_within"]) + " |",
        "",
    ]


def _cross_arm_lines(c: dict[str, Any]) -> list[str]:
    lines = [
        "| arm | best fit | D_fn vs O0 held dB | D_fn vs O0 fit dB | adam vs lbfgs dB | "
        "V3 dB | V4 dB | A1 overall | A1c overall |",
        "|---|---|--:|--:|--:|--:|--:|---|---|",
    ]
    for x in c["cross_arm"]:
        lines.append(
            f"| {x['arm']} | {_short(x['best_uid'])} | "
            f"{_f(x['d_fn_vs_o0_heldout_db'], '.2f')} | {_f(x['d_fn_vs_o0_fit_db'], '.2f')} | "
            f"{_f(x['optimisers_best_d_fn_db'], '.2f')} | {_f(x['v3'], '.2f')} | "
            f"{_f(x['v4'], '.2f')} | {x['overall_A1']} | {x['overall_A1c']} |"
        )
    return lines


def _cross_case_lines(out: dict[str, Any]) -> list[str]:
    first = next(iter(out.values()))["arms"]
    arms = [a for a in first if all(a in c["arms"] for c in out.values())]
    if not arms:
        return []
    lines = [
        "| arm | case | best fit | alpha_a | b0 | sigma_nu(80) | max abs z | V3 | V4 | "
        "max D_fn dB | A1 | A1c |",
        "|---|---|---|--:|--:|--:|--:|--:|--:|---|---|---|",
    ]
    for arm in arms:
        for case, c in out.items():
            by_opt = c["arms"][arm]
            _, x = _best_restart(by_opt)
            dfn = ", ".join(
                f"{o} {_f(g['compact']['max_d_fn_db'], '.2f')}" for o, g in by_opt.items()
            )
            lines.append(
                f"| {arm} | {case} | {_short(x['uid'])} | {_f(x['alpha_aero'])} | "
                f"{_f(x['b0'])} | {_f(x['sigma_nu_80'])} | "
                f"{max(abs(z) for z in x['prior_z'].values()):.1f} | {_f(x['v3'], '.2f')} | "
                f"{_f(x['v4'], '.2f')} | {dfn} | "
                + ", ".join(f"{o} {_a1(g)}" for o, g in by_opt.items())
                + " | "
                + ", ".join(f"{o} {_a1c(g)}" for o, g in by_opt.items())
                + " |"
            )
    return lines


def _write_fits_md(fits: Path, out: dict[str, Any], cross_flight: list[dict[str, Any]]) -> int:
    """``summary.md`` (compact, prior-distance, floor-check, design and cross tables)
    and ``summary_detail.md`` (the per-restart tables); returns the summary's line count."""
    pri = _law_priors()
    prior_txt = "; ".join(f"{k} N({c:.4g}, {s:.4g})" for k, (c, s) in pri.items())
    lines = [
        "# Fits: compact readouts (spec § Readouts; per-restart tables in summary_detail.md)",
        "",
        "**Verdict table**: one row per (arm, optimiser). obj range = max - min final "
        "objective over restarts (nats); max D_fn = largest held-out D_fn of a restart against "
        "the group's best restart; law cells = median [max - min] over restarts (sigma_nu(80) "
        "in rad/s); max abs z = median over restarts of the largest |z| over the seven laws of "
        "the prior table; law caps = hits of the alpha_m cap, the b edges (b < 0.01 at 30 Hz or "
        "7.9 kHz), the log s / log sigma_nu boxes (+-flight_v4.LOG_BOX) and the log nu / log "
        "sigma_c boxes, summed over restarts (the SL level hyperparameters live on log / logit "
        "coordinates without a box); ped caps = median per restart of the orders with sigma2_phi "
        "or W_phi at its cap; V1/V3/V4 = medians over restarts; A1 = restarts within 0.5 dB "
        "D_fn of the best and passing S1-S5 (pre-registered); A1c (amendment 8) = restarts "
        "within 0.5 dB D_fn of the best with no fitted-law cap or edge (pinned laws never "
        "count), no W_phi at its cap, S2, S3c, S4 and S5 (sigma2_phi at its cap is not counted; "
        "a restart without a clean S3c reference fails as 'S3c n/a'); A1c fails = restarts "
        "failing each A1c condition; law-only = the earlier descriptive count (D_fn, law caps, "
        "S2, S5 only), not A1c. Per-optimiser counts here; the overall A1/A1c (both optimisers "
        "with n = 4, >= 3 passing each, best Adam vs best L-BFGS D_fn <= 0.5 dB; incomplete "
        "when an optimiser is missing or short) is in each case's cross-arm table.",
        "",
        "**Prior distance**: values per restart r0/r1/..., then z = (value - prior centre) / "
        "prior sd per restart, then Δ = (max - min over restarts) / prior sd. Priors as "
        f"FlightV4Model.log_prior reads them: {prior_txt} (v4_priors.ALPHA_AERO, ALPHA_MOTOR, "
        "B0, B1, FLIGHT_A_SIGMA, FLIGHT_SIGMA_NU_LN on ln sigma_ref in rad/s at f_ref = 80 "
        "rev/s, flight_v4.STATIC_SHARE_LN on ln static_rel).",
        "",
        "**Floor check** at each arm's best restart: model floor minus the robust gap-minimum "
        "estimate per spline control frequency (dB, columns in Hz; - = no gap cell). * marks the "
        "clean control frequencies S3c reads: below 0.75 x blades x the minimum frame rotor "
        "speed (under the lowest blade-pass line) or above the top visible order x the maximum "
        "carrier speed. S3 = max |error| over all control frequencies (pre-registered), S3c over "
        "the clean ones; each passes at <= 6 dB.",
        "",
        "**Design**: per fit window the mean rotor speed (over rotors and time) and the sd of ln "
        "f within the window (rms over rotors of the sd over time); between = sd over windows of "
        "the window-mean ln f. Read from the staged fit inputs; cases whose inputs are not cached "
        "locally are left out.",
        "",
        "**Operating point**: the laws are referenced to f_ref = 80 rev/s through the speed "
        "exponents; at the case's operating speed f_op (mean rotor speed over rotors and fit "
        "frames) sigma_nu(f_op) = sigma_ref (f_op/80)^a_sigma, the order-sum aerodynamic line "
        "level L_k = 10 log10 sum_r 10^((p_rk + 10 alpha_a log10(f_op/80))/10) dB, and the floor "
        "ctrl_db + 10 log10((f_op/80)^b(f) + s) at each control frequency, with the static share "
        f"s left out when below {STATIC_OP_MIN:g} (then ctrl_db + 10 b(f) log10(f_op/80)). "
        f"Orders: 1-{OP_K_MAX} with L_k within {OP_RANGE_DB:g} dB of the strongest (at the group's "
        "best restart, the O0 reference, or both flights). Verdict columns: sigma_nu(f_op) "
        "median [max - min]; op-level spread = median pairwise |dL_k| between restarts. Pairwise "
        "restart tables in summary_detail.md. Cross-arm and cross-flight tables: clean = the "
        "S3c-clean control frequencies of the reference (both flights). Median-centred arms "
        "(SL2zp) fit the median spectrum; their L_k and floor here are in the mean-power "
        "convention: L_k + 10 log10(exp((v + v_c)/2)) (= 2.1715 (v + v_c) dB) of the order's "
        "line class and kind, the floor at a "
        "control frequency + that of the gap class whose octave (31.25 Hz x 2^o, o = 0..7) "
        "holds it, or + 10 log10(exp(v_c(line)/2)) where no gap octave covers it (30 Hz, 8 kHz). "
        "† on V1-V4: some restart's readouts are still in the median convention (rerun "
        "`lr_fit.py readout`).",
        "",
    ]
    detail = ["# Fits: per-restart readouts (spec § Readouts)", ""]
    for case, c in out.items():
        units = [(arm, opt, g) for arm, by_opt in c["arms"].items() for opt, g in by_opt.items()]
        lines += [f"## {case}", "", *_design_lines(c["design"]), *_compact_lines(c), ""]
        lines += _qsl_lines(c)
        lines += _qsl_lines(c, relative=True)
        lines += _held_width_lines(c)
        lines += [*_prior_lines(c), "", *_floor_lines(c), ""]
        lines += [
            "Operating point, each arm's best L-BFGS restart minus the best O0 fit "
            f"({_short(c['v4_visible_orders_from'])}):",
            "",
            *_cross_arm_op_lines(c),
            "",
        ]
        lines += [
            f"Cross-arm: best fit of each arm against the best O0 fit "
            f"({c['v4_visible_orders_from']}; fit frames: "
            f"{c['fit_frame_o0_ref'] or 'none with fit spectra'}); adam vs lbfgs = held-out "
            "D_fn between the two optimisers' best fits.",
            "",
            *_cross_arm_lines(c),
            "",
        ]
        detail += [
            f"## {case}",
            "",
            f"Restart consistency at f_op = {c['f_op_rev_s']:.2f} rev/s: pairwise |dL_k| over "
            "the group best's operating-point orders (median, 90th percentile), pairwise floor "
            "differences over the S3c-clean and over all control frequencies (median / max), "
            "sigma_nu(f_op) max - min (rad/s).",
            "",
            *_op_lines(c),
            "",
            f"V4 orders: visible at {c['v4_visible_orders_from']} ({len(c['v4_visible_orders'])} "
            "orders). Per-restart values are r0/r1/...; D_fn r-r0 is each later restart against "
            "the first restart carrying that spectrum (held-out / fit frames; 'vs rN' when that "
            "is not the group's first restart). n/a: the unit has no fit-frame spectrum (units "
            "written before fit saved fit_db; `lr_fit.py spectra` adds it), so the row compares "
            "held-out frames only. lines = median |diff| of the visible line levels, ctrl = floor "
            "control values (median/max |diff|; max-min beyond two restarts); caps = coordinates "
            "within 1 % of a cap or box; A1 = restarts within 0.5 dB of the best and passing "
            "S1-S5.",
            "",
            "| arm | opt | n | conv | termination | it med | ev med | final objective | "
            "D_fn r-r0 held / fit dB | lines dB | ctrl dB | caps | failed flags | A1 |",
            "|---|---|--:|--:|---|--:|--:|---|---|--:|---|---|---|--:|",
        ]
        for arm, opt, g in units:
            rs, sp = g["restarts"], g["spreads"]
            ctrl = sp["floor_ctrl_db"] or {}
            detail.append(
                f"| {arm} | {opt} | {g['n_fits']} | {g['n_converged']} | "
                f"{'/'.join(g['terminations'])} | {_f(g['iterations_median'], '.0f')} | "
                f"{_f(g['evaluations_median'], '.0f')} | "
                f"{'/'.join(_f(x['final_objective'], '.7g') for x in rs)} | "
                f"{_dfn_vs_first(g, 'heldout')} / {_dfn_vs_first(g, 'fit')} | "
                f"{_f((sp['visible_line_db'] or {}).get('median'), '.2f')} | "
                f"{_f(ctrl.get('median'), '.2f')}/{_f(ctrl.get('max'), '.2f')} | "
                f"{'/'.join(str(x['sense']['n_capped']) for x in rs)} | "
                f"{'; '.join(_fails(x) for x in rs)} | {g['restarts_within_0p5db_and_sensible']} |"
            )
        detail += _detail_tables(units)
    cc = _cross_case_lines(out) if len(out) > 1 else []
    if cc:
        lines += [
            "## Across cases",
            "",
            "Arms fitted on every case, at each (arm, case)'s best fit; max D_fn, A1 and A1c "
            "per optimiser.",
            "",
            *cc,
            "",
        ]
    if cross_flight:
        lines += [
            "## Cross-flight (nov22 - nov18, best L-BFGS restart of each, each at its own f_op)",
            "",
            "Laws as nov18 / nov22.",
            "",
            "| arm | f_op | orders | dL rms dB | dL max dB | sigma_nu(f_op) | d floor clean mean / "
            "max dB | " + " | ".join(LAW_KEYS) + " |",
            "|---|---|--:|--:|--:|---|---|" + "---|" * len(LAW_KEYS),
        ]
        for x in cross_flight:
            two = [x["laws"]["nov18"], x["laws"]["nov22"]]
            lines.append(
                f"| {x['arm']} | {x['f_op']['nov18']:.1f} / {x['f_op']['nov22']:.1f} | "
                f"{x['n_orders']} | {_f(x['level_rms_db'], '.2f')} | "
                f"{_f(x['level_max_abs_db'], '.2f')} | {x['sigma_nu_op']['nov18']:.3g} / "
                f"{x['sigma_nu_op']['nov22']:.3g} | {_f(x['floor_clean_mean_db'], '.2f')} / "
                f"{_f(x['floor_clean_max_abs_db'], '.2f')} | "
                + " | ".join(f"{two[0][k]:.3g} / {two[1][k]:.3g}" for k in LAW_KEYS)
                + " |"
            )
        lines.append("")
    (fits / "summary.md").write_text("\n".join(lines) + "\n")
    (fits / "summary_detail.md").write_text("\n".join(detail) + "\n")
    return len(lines)


def _dfn_vs_first(g: dict[str, Any], key: str) -> str:
    r0 = g["first_restart_with"][key]
    if r0 is None:
        return "n/a"
    rs = [x for x in g["restarts"] if x["restart"] != r0]
    if not rs:
        return "1 restart"
    vals = "/".join(_f(x[f"d_fn_vs_first_{key}_db"], ".2f", "n/a") for x in rs)
    return vals if r0 == g["restarts"][0]["restart"] else f"vs r{r0}: {vals}"


def _fails(x: dict[str, Any]) -> str:
    s = x["sense"]
    bad = [
        k
        + (f"[{', '.join(s['s1_hits'])}]" if k == "S1" else "")
        + (f"[{s['s3_max_abs_db']:.1f} dB]" if k == "S3" and s["s3_max_abs_db"] else "")
        for k in ("S1", "S2", "S3", "S4", "S5")
        if not s[k]
    ]
    return ",".join(bad) or "ok"


def _detail_tables(units: list[tuple[str, str, dict[str, Any]]]) -> list[str]:
    def per(rs: list[dict[str, Any]], key: str, fmt: str = ".3g") -> str:
        return "/".join(_f(x[key], fmt) for x in rs) or "-"

    lines = [
        "",
        "Laws and held-out validity per restart (r0/r1/...): sigma_nu at 80 rev/s (rad/s), "
        "log s = log static_rel; V1 cell Whittle, V2 the arm's grouped data term (per cell), "
        "V3 third-octave |error| dB, V4 visible-order rms dB.",
        "",
        "| arm | opt | alpha_a | alpha_m | b0 | b1 | sigma_nu(80) | a_sigma | log s | "
        "V1 | V2 | V3 | V4 | s/eval |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, opt, g in units:
        rs = g["restarts"]
        lines.append(
            f"| {arm} | {opt} | {per(rs, 'alpha_aero')} | {per(rs, 'alpha_motor')} | "
            f"{per(rs, 'b0')} | {per(rs, 'b1')} | {per(rs, 'sigma_nu_80')} | "
            f"{per(rs, 'a_sigma')} | {per(rs, 'log_s')} | {per(rs, 'v1', '.5g')}{_dag(g)} | "
            f"{per(rs, 'v2', '.5g')} | {per(rs, 'v3', '.2f')}{_dag(g)} | "
            f"{per(rs, 'v4', '.2f')}{_dag(g)} | "
            f"{per(rs, 's_per_eval', '.2f')} |"
        )
    lines += [
        "",
        "Caps split and floor checks per restart: law caps and edges (kind count), pedestal "
        "caps (orders at the sigma2_phi / W_phi cap), S3 / S3c max |error| dB, held-out / fit "
        "D_fn against the group's best restart (n/a: no fit-frame spectrum).",
        "",
        "| arm | opt | r | law caps | sigma2_phi caps | W_phi caps | S3 dB | S3c dB | "
        "D_fn best held / fit dB | A1c |",
        "|---|---|--:|---|--:|--:|--:|--:|---|---|",
    ]
    for arm, opt, g in units:
        for x in g["restarts"]:
            s = x["sense"]
            law = ", ".join(f"{k} {n}" for k, n in s["law_hits"].items()) or "-"
            lines.append(
                f"| {arm} | {opt} | {x['restart']} | {law} | "
                f"{s['pedestal_caps']['sigma2_phi']} | {s['pedestal_caps']['W_phi']} | "
                f"{_f(s['s3_max_abs_db'], '.1f')} | {_f(s['s3c_max_abs_db'], '.1f', 'n/a')} | "
                f"{_f(x['d_fn_db'], '.2f', 'n/a')} / {_f(x['d_fn_fit_db'], '.2f', 'n/a')} | "
                f"{', '.join(x['a1c_fail']) or 'pass'} |"
            )
    lines.append("")
    cw = [(a, o, x) for a, o, g in units for x in g["restarts"] if x["nu"] is not None]
    if cw:
        lines += [
            f"Dispersions nu per class ({', '.join(cw[0][2]['nu_classes'])}); "
            "sigma_c (line, gap) for CW2.",
            "",
            "| arm | opt | r | nu per class | sigma_c |",
            "|---|---|--:|---|---|",
        ]
        for a, o, x in cw:
            lines.append(f"| {a} | {o} | {x['restart']} | {_vec(x['nu'])} | {_vec(x['sigma_c'])} |")
        lines.append("")
    sl = [(a, o, x) for a, o, g in units for x in g["restarts"] if x["sl"]]
    if sl:
        s0 = sl[0][2]["sl"]
        lines += [
            f"SL level hyperparameters per class ({', '.join(s0['all_classes'])}); "
            "v_c, rho_c per kind (line, gap) for SL2/SL2u.",
            "",
            "| arm | opt | r | v | rho | phi | v_c | rho_c |",
            "|---|---|--:|---|---|---|---|---|",
        ]
        for a, o, x in sl:
            s, cm = x["sl"], x["sl"].get("common") or {}
            lines.append(
                f"| {a} | {o} | {x['restart']} | {_vec(s['v_all'])} | {_vec(s['rho_all'])} | "
                f"{_vec(s['phi'])} | {_vec(cm.get('v_c'))} | {_vec(cm.get('rho_c'))} |"
            )
        held = s0["wander_held"]
        lines += [
            "",
            f"SL amplitude process per line class ({', '.join(s0['classes'])}): "
            "sigma2_A = v / (4 sum_r w_r^2), gamma_A = -ln rho / (2 pi hop); last row the "
            "wander-held pedestal.",
            "",
            "| arm | opt | r | sum w^2 | sigma2_A | gamma_A Hz |",
            "|---|---|--:|---|---|---|",
        ]
        for a, o, x in sl:
            s = x["sl"]
            lines.append(
                f"| {a} | {o} | {x['restart']} | {_vec(s['sum_w2'])} | {_vec(s['sigma2_A'])} | "
                f"{_vec(s['gamma_A_hz'])} |"
            )
        lines += [
            f"| wander-held | | | | {_vec(held['sigma2_amp'])} | {_vec(held['gamma_amp_hz'])} |",
            "",
        ]
    return lines


# ── CLI ─────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    from experiments.likelihood_revision.data import CASES
    from experiments.likelihood_revision.objective import ARM_SPEC, ARMS
    from experiments.likelihood_revision.optim import OPTIMISERS

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, jobs: int = 1) -> None:
        p.add_argument("--case", nargs="+", choices=CASES, required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--out", default=None)
        add_gridrun_args(p, jobs=jobs)

    def pilot(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--pilot-unit",
            nargs="+",
            default=None,
            metavar="CASE=UNIT",
            help="Legacy QSL arms: the pilot fit unit of a case (default: its lowest-objective "
            "<case>__O0p__lbfgs__r* unit). Not permitted with QSLrelpw.",
        )

    pp = sub.add_parser("probe", help="seconds per evaluation and peak memory per case and arm")
    common(pp)
    pilot(pp)
    pp.add_argument(  # O1pw (amendment 22) is run by lr_profiled.py only
        "--arms", nargs="+", choices=ARMS,
        default=[a for a in ARMS if not ARM_SPEC[a]["qsl"] and a != "O1pw"],
    )  # fmt: skip
    pp.add_argument("--n-eval", type=int, default=3)
    fp = sub.add_parser("fit", help="units = case x arm x optimiser x restart")
    common(fp)
    pilot(fp)
    fp.add_argument("--arms", nargs="+", choices=ARMS, default=list(PILOT_ARMS))
    fp.add_argument("--optimisers", nargs="+", choices=OPTIMISERS, default=list(OPTIMISERS))
    fp.add_argument("--restarts", nargs="+", type=int, default=[0, 1, 2, 3])
    fp.add_argument(
        "--deadline-min",
        nargs="+",
        default=None,
        help="minutes per fit, all optimisers (N) or per optimiser (adam=45); "
        "default: the spec's per case",
    )
    fp.add_argument("--only", nargs="*", help="unit ids to run (default: all)")
    dp = sub.add_parser("dispersion", help="spec M-b at the incumbent payload")
    common(dp)
    dp.add_argument("--twin", choices=("A", "B", "C"), default=None)
    dp.add_argument("--twin-seed", type=int, default=0)
    sp = sub.add_parser("summarize", help="twin-free readouts of the fit units")
    sp.add_argument("--fits", default=str(ROOT / "fits"))
    sp.add_argument(
        "--mean-readouts",
        default=None,
        help="read-only overlay of mean-power readouts for median-centred units, e.g. "
        "results/likelihood_revision/fits-mean (raw/ + spectra/)",
    )
    sp.add_argument(
        "--summary-out",
        default=None,
        help="directory for summary.* and verdict.* (default: --fits)",
    )
    sp.add_argument(
        "--real-sandwich",
        default=str(ROOT / "twins2" / "real" / "raw"),
        help="time-block sandwich units <case>__<arm>.json for the A4 law gate",
    )
    xp = sub.add_parser("spectra", help="add the fit-frame spectra (fit_db) to older fit units")
    xp.add_argument("--fits", default=str(ROOT / "fits"))
    xp.add_argument("--case", nargs="+", choices=CASES, default=None)
    xp.add_argument("--device", default="cuda")
    rp = sub.add_parser("readout", help="recompute the readouts of existing fit units in place")
    rp.add_argument("--fits", default=str(ROOT / "fits"))
    rp.add_argument("--case", nargs="+", choices=CASES, default=None)
    rp.add_argument("--arms", nargs="+", default=None)
    rp.add_argument("--only", nargs="*", default=None, help="unit ids")
    rp.add_argument("--device", default="cuda")
    rp.add_argument("--push", action="store_true", help="push each rewritten unit to R2")
    gp = sub.add_parser("staged", help="replay the stored incumbent (staged) fits under O0")
    gp.add_argument("--case", nargs="+", choices=CASES, required=True)
    gp.add_argument("--fits", default=str(ROOT / "fits"))
    gp.add_argument("--out", default=str(ROOT / "staged-reference"))
    gp.add_argument("--device", default="cpu")
    gp.add_argument("--push", action="store_true", help="push each case's JSON and spectra to R2")
    args = ap.parse_args(argv)
    return dict(
        probe=cmd_probe,
        fit=cmd_fit,
        dispersion=cmd_dispersion,
        spectra=cmd_spectra,
        readout=cmd_readout,
        staged=cmd_staged,
        summarize=cmd_summarize,
    )[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
