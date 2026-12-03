#!/usr/bin/env python
"""Likelihood revision (``docs/experiments/likelihood-revision.md``): probe, fit,
dispersion and summary on :mod:`experiments.likelihood_revision`.

    # seconds per objective+gradient and peak GPU memory per case and arm, plus the
    # check that O0 at the incumbent payload reproduces the incumbent's objective
    python scripts/lr_fit.py probe --case md2 d3set nov18 nov22 --device cuda
    # fits: units = case x arm x optimiser x restart (restartable, one JSON each)
    python scripts/lr_fit.py fit --case d3set --arms O0 O0u O1 CW CWu CW2 \\
        --optimisers adam lbfgs --restarts 0 1 --device cuda
    # spec M-b at the incumbent payload, per dispersion class (real data or a twin)
    python scripts/lr_fit.py dispersion --case md2 d3set nov18 --device cuda
    python scripts/lr_fit.py dispersion --case d3set --twin A --twin-seed 0 --device cuda
    # fit-frame spectra (fit_db) for fit units written before fit saved them
    python scripts/lr_fit.py spectra --device cuda
    # every twin-free readout of the spec over the fit units
    python scripts/lr_fit.py summarize

Writes ``results/likelihood_revision/<stage>/raw/<uid>.json`` (``utils.gridrun``),
``<stage>/summary.json`` and ``<stage>/summary.md``; ``fit`` also writes the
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
the arm, the log nu / log sigma_c boxes, and b >= 0 at the floor's two edges
(b < 0.01). S3 compares the model floor with the per-frame gap minimum x run
length (between all rotors' lines, +-1 bin), median per spline control cell.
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

    from experiments.likelihood_revision.objective import Fit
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
        fit = Fit(cc, arm)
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
    units = [
        Unit(
            uid=c,
            params=dict(
                case=c,
                arms=list(args.arms),
                device=args.device,
                threads=args.threads,
                n_eval=args.n_eval,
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


def _readouts(fit: Any, pay: dict[str, Any], args: dict[str, Any], uid: str) -> dict[str, Any]:
    import numpy as np

    from experiments.likelihood_revision.objective import ARM_SPEC, Fit

    cc = fit.case
    e_fit, fl_fit = fit.expected_mic_mean(), fit.floor_mic_mean()
    exp_k, fl_k = _order_sums(fit, e_fit, fl_fit)
    out: dict[str, Any] = dict(
        fit_orders=dict(exp=exp_k, floor=fl_k),
        floor_check=_floor_check(cc, fl_fit),
        min_rotor_rps=float(np.min(cc.frame_rps)),
        band_hz=cc.meta["band_hz"],
    )
    ch = _case(cc.case, "heldout", args["device"])
    fh = Fit.from_payload(ch, fit.arm, pay)
    w_sum, n_cells = fh.whittle_cells()
    e_h, fl_h = fh.expected_mic_mean(), fh.floor_mic_mean()
    o_h = ch.batch.power.mean(dim=0)
    band = fh.groups.band_idx
    f_band = np.asarray(ch.batch.grid.freqs_hz)[band]
    obs_b = o_h.detach().cpu().numpy()[:, band]
    exp_b = e_h.detach().cpu().numpy()[:, band]
    centres, errs = _third_octave_err(f_band, obs_b, exp_b)
    ok, ek, fk = _order_sums(fh, o_h, e_h, fl_h)
    out["heldout"] = dict(
        n_cells=n_cells,
        nyquist_ok=ch.meta["nyquist_ok"],
        v1=w_sum / n_cells,
        v2=fh.data_value() / n_cells
        if ARM_SPEC[fit.arm]["cw"] or ARM_SPEC[fit.arm]["sl"]
        else None,
        v3=float(np.mean(np.abs(errs))),
        third_octave_hz=centres,
        third_octave_err_db=errs,
        order_obs=ok,
        order_exp=ek,
        order_floor=fk,
    )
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


# ── fit ─────────────────────────────────────────────────────────────────────


def _fit_worker(unit: Unit) -> dict[str, Any]:
    import torch

    from experiments.likelihood_revision import optim as OP
    from experiments.likelihood_revision.objective import Fit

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
    fit = Fit(cc, arm, init=OP.restart_init(cc, arm, restart))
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


def cmd_fit(args: argparse.Namespace) -> int:
    out = Path(args.out or ROOT / "fits")
    deadline_min: dict[str, float] = {}
    for item in args.deadline_min or []:
        opt, _, val = item.rpartition("=")
        deadline_min[opt or "*"] = float(val)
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


def _sense(row: dict[str, Any], vis: Any) -> dict[str, Any]:
    """S1-S5 of one fit unit (``vis``: its visible orders on the fit frames)."""
    import numpy as np

    from experiments.likelihood_revision import objective as OB
    from experiments.noise_model import v4_priors as V4

    pay = row["payload"]
    pr = pay["params"]
    unc = bool(pay.get("uncapped"))
    am = float(pr["alpha_motor"])
    s2 = np.asarray(pr["pedestal"]["sigma2_phase"], dtype=np.float64)
    w = np.asarray(pr["pedestal"]["width_phase_hz"], dtype=np.float64)
    b0, b1 = float(pr["floor"]["b0"]), float(pr["floor"]["b1"])
    hits: list[str] = []
    n_cap = 0

    def hit(name: str, k: int) -> None:
        nonlocal n_cap
        if k:
            hits.append(name if k == 1 else f"{name} x{k}")
            n_cap += k

    hit("alpha_m", int(not unc and abs(am) >= 0.99 * V4.ALPHA_MOTOR_MAX))
    cap = OB.UNCAPPED_S2P_MAX if unc else V4.PHASE_SIGMA2_MAX
    hit("sigma2_phi", int(np.sum(s2 >= 0.99 * cap)))
    hit("W_phi", 0 if unc else int(np.sum(w >= 0.99 * V4.W_MAX_HZ)))
    for key, box, block in (
        ("log_nu", OB.LOG_NU_BOX, "nu"),
        ("log_sigma_c", OB.LOG_SIGMA_C_BOX, "sigma_c"),
    ):
        if pay.get(block):
            x = (np.asarray(pay[block][key]) - box[0]) / (box[1] - box[0])
            hit(key, int(np.sum((x < 0.01) | (x > 0.99))))
    edges = [b0 + b1 * math.log2(f / V4.B_F_REF_HZ) for f in V4.B_EDGES_HZ]
    hit("b_edge", sum(e < 0.01 for e in edges))
    band = row["readouts"]["band_hz"]
    b_band = [b0 + b1 * math.log2(max(f, 30.0) / V4.B_F_REF_HZ) for f in band]
    s2_ok = (
        2.0 <= float(pr["alpha_aero"]) <= 8.0
        and abs(am) <= 4.0
        and all(0.0 <= b <= 8.0 for b in b_band)
    )
    errs = [e for e in row["readouts"]["floor_check"]["model_minus_gap_db"] if e is not None]
    s3 = bool(errs) and max(abs(e) for e in errs) <= S3_TOL_DB
    vi = np.asarray(vis, dtype=np.int64) - 1
    min_rps = float(row["readouts"]["min_rotor_rps"])
    s4 = bool(np.all(w[vi] <= 0.5 * min_rps) and np.all(s2[vi] <= 3.0)) if vi.size else True
    ls = math.log(float(pr["shaft"]["sigma_nu_rad_s"]))
    s5 = abs(ls - V4.FLIGHT_SIGMA_NU_LN[0]) <= Z99 * V4.FLIGHT_SIGMA_NU_LN[1]
    flags = dict(S1=not hits, S2=bool(s2_ok), S3=bool(s3), S4=bool(s4), S5=bool(s5))
    return dict(
        flags,
        all=all(flags.values()),
        s1_hits=hits,
        n_capped=n_cap,
        s3_max_abs_db=max((abs(e) for e in errs), default=None),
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


def _summarize_group(rows: list[dict[str, Any]], spectra: dict[str, Any], vis_o0: Any) -> dict:
    import numpy as np

    best = min(rows, key=lambda r: r["final_objective"])
    first = min(rows, key=lambda r: r["restart"])
    k_max = int(best["payload"]["pool"]["k_max"])
    vis = _visible(
        best["readouts"]["fit_orders"]["exp"], best["readouts"]["fit_orders"]["floor"], k_max
    )
    vi = vis - 1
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
                d_fn_db=_dfn(spectra, r["uid"], best["uid"], "heldout"),
                d_fn_vs_first_heldout_db=_dfn(spectra, r["uid"], first["uid"], "heldout"),
                d_fn_vs_first_fit_db=_dfn(spectra, r["uid"], first["uid"], "fit"),
                sense=_sense(r, own_vis),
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
    ok_restarts = sum(
        1
        for x in per
        if x["sense"]["all"] and x["d_fn_db"] is not None and x["d_fn_db"] <= D_FN_TOL_DB
    )
    evals = [x["evaluations"] for x in per if x["evaluations"] is not None]
    return dict(
        n_fits=len(per),
        best_uid=best["uid"],
        visible_orders=vis.tolist(),
        n_converged=sum(bool(x["converged"]) for x in per),
        terminations=[x["termination"] for x in per],
        iterations_median=float(np.median([x["iterations"] for x in per])),
        evaluations_median=float(np.median(evals)) if evals else None,
        restarts_within_0p5db_and_sensible=ok_restarts,
        spreads=spreads,
        restarts=per,
    )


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
    out: dict[str, Any] = {}
    for case in sorted({r["case"] for r in rows}):
        cr = [r for r in rows if r["case"] == case]
        o0 = [r for r in cr if r["arm"] == "O0"]
        ref = min(o0 or cr, key=lambda r: r["final_objective"])
        ho = ref["readouts"]["heldout"]
        vis_o0 = _visible(ho["order_exp"], ho["order_floor"], int(ref["payload"]["pool"]["k_max"]))
        groups: dict[str, Any] = {}
        cross = []
        for arm in sorted({r["arm"] for r in cr}, key=_arm_order):
            groups[arm] = {}
            for opt in sorted({r["optimiser"] for r in cr if r["arm"] == arm}):
                g = [r for r in cr if r["arm"] == arm and r["optimiser"] == opt]
                groups[arm][opt] = _summarize_group(g, spectra, vis_o0)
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
                    d_fn_vs_o0_fit_db=_dfn(spectra, b["uid"], ref["uid"], "fit"),
                    optimisers_best_d_fn_db=_dfn(spectra, bests[0], bests[1], "heldout")
                    if len(bests) == 2
                    else None,
                    v3=bx["v3"],
                    v4=bx["v4"],
                )
            )
        out[case] = dict(
            v4_visible_orders_from=ref["uid"],
            v4_visible_orders=vis_o0.tolist(),
            arms=groups,
            cross_arm=cross,
        )
    (fits / "summary.json").write_text(json.dumps(_finite(out), indent=1))
    _write_fits_md(fits, out)
    print(f"wrote {fits / 'summary.json'} and summary.md ({len(rows)} units)")
    return 0


def _arm_order(arm: str) -> tuple[int, str]:
    return (PILOT_ARMS.index(arm) if arm in PILOT_ARMS else len(PILOT_ARMS), arm)


def _write_fits_md(fits: Path, out: dict[str, Any]) -> None:
    def f(v: Any, fmt: str = ".3g") -> str:
        return "-" if v is None else format(v, fmt)

    def per(rs: list[dict[str, Any]], key: str, fmt: str = ".3g") -> str:
        return "/".join(f(x[key], fmt) for x in rs) or "-"

    def vec(v: Any, fmt: str = ".2g") -> str:
        return "-" if v is None else " ".join(f(x, fmt) for x in v)

    def fails(x: dict[str, Any]) -> str:
        s = x["sense"]
        bad = [
            k
            + (f"[{', '.join(s['s1_hits'])}]" if k == "S1" else "")
            + (f"[{s['s3_max_abs_db']:.1f} dB]" if k == "S3" and s["s3_max_abs_db"] else "")
            for k in ("S1", "S2", "S3", "S4", "S5")
            if not s[k]
        ]
        return ",".join(bad) or "ok"

    lines = ["# Fits: twin-free readouts (spec § Readouts)", ""]
    for case, c in out.items():
        units = [(arm, opt, g) for arm, by_opt in c["arms"].items() for opt, g in by_opt.items()]
        lines += [
            f"## {case}",
            "",
            f"V4 orders: visible at {c['v4_visible_orders_from']} ({len(c['v4_visible_orders'])} "
            "orders). Per-restart values are r0/r1/...; D_fn r-r0 is each later restart against "
            "the first (held-out / fit frames); lines = median |diff| of the visible line levels, "
            "ctrl = floor control values (median/max |diff|; max-min beyond two restarts); "
            "caps = coordinates within 1 % of a cap or box; A1 = restarts within 0.5 dB of the "
            "best and passing S1-S5.",
            "",
            "| arm | opt | n | conv | termination | it med | ev med | final objective | "
            "D_fn r-r0 held / fit dB | lines dB | ctrl dB | caps | failed flags | A1 |",
            "|---|---|--:|--:|---|--:|--:|---|---|--:|---|---|---|--:|",
        ]
        for arm, opt, g in units:
            rs, sp = g["restarts"], g["spreads"]
            later = rs[1:]
            ctrl = sp["floor_ctrl_db"] or {}
            lines.append(
                f"| {arm} | {opt} | {g['n_fits']} | {g['n_converged']} | "
                f"{'/'.join(g['terminations'])} | {f(g['iterations_median'], '.0f')} | "
                f"{f(g['evaluations_median'], '.0f')} | {per(rs, 'final_objective', '.7g')} | "
                f"{per(later, 'd_fn_vs_first_heldout_db', '.2f')} / "
                f"{per(later, 'd_fn_vs_first_fit_db', '.2f')} | "
                f"{f((sp['visible_line_db'] or {}).get('median'), '.2f')} | "
                f"{f(ctrl.get('median'), '.2f')}/{f(ctrl.get('max'), '.2f')} | "
                f"{'/'.join(str(x['sense']['n_capped']) for x in rs)} | "
                f"{'; '.join(fails(x) for x in rs)} | {g['restarts_within_0p5db_and_sensible']} |"
            )
        lines += [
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
                f"{per(rs, 'a_sigma')} | {per(rs, 'log_s')} | {per(rs, 'v1', '.5g')} | "
                f"{per(rs, 'v2', '.5g')} | {per(rs, 'v3', '.2f')} | {per(rs, 'v4', '.2f')} | "
                f"{per(rs, 's_per_eval', '.2f')} |"
            )
        lines += [
            "",
            f"Cross-arm: best fit of each arm (lowest objective over optimisers and restarts) "
            f"against the best O0 fit ({c['v4_visible_orders_from']}); adam vs lbfgs = D_fn "
            "(held-out) between the two optimisers' best fits.",
            "",
            "| arm | best fit | D_fn vs O0 held dB | D_fn vs O0 fit dB | adam vs lbfgs dB | "
            "V3 dB | V4 dB |",
            "|---|---|--:|--:|--:|--:|--:|",
        ]
        for x in c["cross_arm"]:
            lines.append(
                f"| {x['arm']} | {x['best_uid'].split('__', 2)[-1]} | "
                f"{f(x['d_fn_vs_o0_heldout_db'], '.2f')} | {f(x['d_fn_vs_o0_fit_db'], '.2f')} | "
                f"{f(x['optimisers_best_d_fn_db'], '.2f')} | {f(x['v3'], '.2f')} | "
                f"{f(x['v4'], '.2f')} |"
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
                lines.append(
                    f"| {a} | {o} | {x['restart']} | {vec(x['nu'])} | {vec(x['sigma_c'])} |"
                )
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
                    f"| {a} | {o} | {x['restart']} | {vec(s['v_all'])} | {vec(s['rho_all'])} | "
                    f"{vec(s['phi'])} | {vec(cm.get('v_c'))} | {vec(cm.get('rho_c'))} |"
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
                    f"| {a} | {o} | {x['restart']} | {vec(s['sum_w2'])} | {vec(s['sigma2_A'])} | "
                    f"{vec(s['gamma_A_hz'])} |"
                )
            lines += [
                f"| wander-held | | | | {vec(held['sigma2_amp'])} | {vec(held['gamma_amp_hz'])} |",
                "",
            ]
    (fits / "summary.md").write_text("\n".join(lines) + "\n")


# ── CLI ─────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    from experiments.likelihood_revision.data import CASES
    from experiments.likelihood_revision.objective import ARMS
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

    pp = sub.add_parser("probe", help="seconds per evaluation and peak memory per case and arm")
    common(pp)
    pp.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    pp.add_argument("--n-eval", type=int, default=3)
    fp = sub.add_parser("fit", help="units = case x arm x optimiser x restart")
    common(fp)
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
    xp = sub.add_parser("spectra", help="add the fit-frame spectra (fit_db) to older fit units")
    xp.add_argument("--fits", default=str(ROOT / "fits"))
    xp.add_argument("--case", nargs="+", choices=CASES, default=None)
    xp.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    return dict(
        probe=cmd_probe,
        fit=cmd_fit,
        dispersion=cmd_dispersion,
        spectra=cmd_spectra,
        summarize=cmd_summarize,
    )[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
