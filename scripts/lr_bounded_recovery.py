#!/usr/bin/env python
"""Likelihood revision -- known-truth recovery of the bounded ``QSLpw`` procedure
(amendment 23; :mod:`experiments.likelihood_revision.recovery`)::

    python scripts/lr_bounded_recovery.py derive --case d3hover md2 nov18
    python scripts/lr_bounded_recovery.py run --case md2 --seed 0 --restarts 0 1 \\
        --device cuda --push

Per case (``--profiled``/raw/<case>__QSLpw__lbfgsb__r0.json, read only):

1. the source unit: pinned payload sha256, raw-file sha256, strict gate
   (:func:`recovery.source_record`);
2. the derived truth (``min(sigma2_phi, 2)``, ``gamma_phi`` compensating, every
   other renderer field bitwise; fit metadata dropped), archived as canonical
   JSON ``<out>/<case>/truth/<case>__QSLpw__lbfgsb__r0__s2phi-min2.json``
   (re-runs check the bytes);
3. twin P of that record (:class:`.twin.TwinSpec`, ``render_windows`` with the
   forward-transfer compensation) on the original fit and held-out
   trajectories, render seed ``SeedSequence([seed, split, window])``; the
   cases re-measure every auxiliary from the synthetic fit audio
   (:func:`.data.build_case`);
4. the PILOT: generic ``O0p`` from the case's data-driven start
   (:func:`.optim.run_lbfgs`, the original 2,000-iteration budget, no
   deadline), exported as a unit JSON and rebuilt from it as
   ``lr_fit._qsl_record`` rebuilds a real pilot (``objective.pilot_arm``,
   ``objective.measure_qsl`` on the synthetic FIT frames) -- the truth never
   enters the weights;
5. the case's diagonal metric at the restart-0 start (``lr_profiled._metric``,
   shared by every restart), then per restart the original start
   (:func:`.optim.restart_init`, no endpoint initialisation) and stock
   L-BFGS-B with the source unit's settings and deadline
   (:func:`.profiled.run_lbfgsb`); the held-out model rebuilt from the exact
   natural values and hierarchy (checked); ``lr_profiled._readouts``;
6. the ORACLE (generating pedestal, geometry and channel response; floor at
   the renderer's absolute controls) and the plug-in reading through the
   training-estimated nuisances, on fit and held-out frames (computed right
   after step 3, before the pilot);
7. ``summary.json``: strict convergence and restart agreement, held-out
   ``D_fn`` against the oracle, visible per-rotor level, motor level, log
   phase-variance and false-cap, in-band absolute floor and log shaft errors,
   generating against held amplitude pedestal, the original A1 (S1-S5) and
   amended A1c per-start checks (``lr_fit._summarize_group``; the fitted floor
   against the synthetic gaps), costs of pilot, metric and fits apart;
   ``receipt.json``: inputs and every output file's sha256.

Outputs below ``<out>/<case>/`` (``truth/``, ``s<seed>/{pilot,metric,raw,spectra,
oracle}/``, ``s<seed>/summary.json``, ``s<seed>/receipt.json``); ``--push``
publishes exactly those files. One draw per case is a failure-mode screen,
not a calibration (no A3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lr_profiled as LP  # noqa: E402

LF = LP.LF
ROOT = LF.ROOT
OUT = ROOT / "bounded-recovery"
PROFILED = ROOT / "profiled"
CASES = ("d3hover", "md2", "nov18")
UNIT = "{case}__QSLpw__lbfgsb__s{seed}__r{restart}"
PILOT_UNIT = "{case}__O0p__lbfgs__s{seed}__r0"
PILOT_ARM = "O0p"
#: The original pilot's budget (``lr_fit.py fit`` O0p L-BFGS: ``optim.LBFGS_MAX_ITER``).
PILOT_MAX_ITER = 2000


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_dir(out: Path, case: str, seed: int) -> Path:
    return out / case / f"s{seed}"


def _truth_path(out: Path, case: str) -> Path:
    from experiments.likelihood_revision import recovery as R

    return out / case / "truth" / f"{R.derived_uid(case)}.json"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(LF._finite(obj), indent=1))


def _source(case: str, profiled: Path) -> dict[str, Any]:
    from experiments.likelihood_revision import recovery as R

    path = profiled / "raw" / f"{R.SOURCE_UNIT.format(case=case)}.json"
    return R.source_record(path, case, R.SOURCE_PAYLOAD_SHA256[case])


def _truth(case: str, src: dict[str, Any], out: Path) -> dict[str, Any]:
    """Write (or check) the canonical derived-truth file of ``case``."""
    from experiments.likelihood_revision import recovery as R

    rec = R.derive_truth(src)
    chk = R.check_derived(src["row"]["payload"], rec["payload"], R.PHASE_S2_TRUE_MAX)
    if not (chk["fields_unchanged"] and chk["variance_is_min"] and chk["gamma_compensates"]):
        raise RuntimeError(f"{case}: derived truth fails its invariants: {chk}")
    data = R.canonical_bytes(rec)
    path = _truth_path(out, case)
    if path.is_file():
        if path.read_bytes() != data:
            raise SystemExit(f"{path} exists with other bytes: a different derivation; use --out")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return dict(path=str(path), file_sha256=hashlib.sha256(data).hexdigest(),
                payload_sha256=rec["payload_sha256"], uid=rec["uid"], check=chk,
                changed_orders=rec["derivation"]["changed_orders"],
                dropped_keys=rec["derivation"]["dropped_keys"], payload=rec["payload"])  # fmt: skip


def _twin_meta(spec: Any) -> dict[str, Any]:
    return dict(variant=spec.variant, seed=int(spec.seed), truth=spec.truth,
                truth_sha256=spec.truth_sha256)  # fmt: skip


def _pilot(case: str, seed: int, cc: Any, sd: Path, device: str) -> tuple[Path, dict[str, Any]]:
    """The generic O0p L-BFGS pilot on the synthetic fit frames (data-driven start,
    :data:`PILOT_MAX_ITER`, no deadline), its unit JSON written (or read back)."""
    from experiments.likelihood_revision import objective as OB
    from experiments.likelihood_revision import optim as OP

    uid = PILOT_UNIT.format(case=case, seed=seed)
    path = sd / "pilot" / f"{uid}.json"
    if path.is_file():
        row = json.loads(path.read_text())
        if row["twin"] != cc.meta["twin"]:
            raise SystemExit(f"{path}: a pilot of another twin ({row['twin']})")
        return path, row
    LF._reset_peak(device)
    fit = OB.Fit(cc, PILOT_ARM)
    start = fit.value()
    rec = OP.run_lbfgs(fit, max_iter=PILOT_MAX_ITER, deadline_s=None)
    fit.record = dict({k: v for k, v in rec.items() if k != "trace"}, restart=0,
                      start_objective=start, deadline_s=None)  # fmt: skip
    row = dict(
        uid=uid,
        case=case,
        arm=PILOT_ARM,
        optimiser="lbfgs",
        restart=0,
        seed=seed,
        twin=cc.meta["twin"],
        synthetic=True,
        rule="generic O0p L-BFGS from the case's data-driven start (optim.run_lbfgs, "
        f"max_iter {PILOT_MAX_ITER}, no deadline) on the SYNTHETIC fit frames",
        start_objective=start,
        **{k: v for k, v in rec.items() if k != "optimiser"},
        payload=fit.payload(),
        peak_gib=LF._peak_gib(device),
        **LF._device_info(device),
        git=LF._git(),
    )
    _write_json(path, row)
    print(f"{uid}: {rec['termination']} after {rec['iterations']} it / {rec['evaluations']} ev, "
          f"f {rec['final_objective']:.10g}, {rec['wall_s']:.0f} s", flush=True)  # fmt: skip
    return path, json.loads(path.read_text())


def _qsl(cc: Any, path: Path) -> dict[str, Any]:
    """``lr_fit._qsl_record`` on the synthetic case: the pilot rebuilt from its
    exported payload with :func:`objective.pilot_arm`, :func:`objective.measure_qsl`."""
    from experiments.likelihood_revision.objective import Fit, measure_qsl, pilot_arm
    from experiments.likelihood_revision.twin import payload_sha256

    row = json.loads(path.read_text())
    if row.get("case") != cc.case or row.get("twin") != cc.meta["twin"]:
        raise ValueError(f"pilot {row.get('uid')} is not a pilot of this synthetic case")
    pay = row["payload"]
    pilot = Fit.from_payload(cc, pilot_arm(pay), pay)
    rec = measure_qsl(pilot)
    return dict(pilot_unit=row["uid"], pilot_payload_sha256=payload_sha256(pay),
                pilot_arm=pilot.arm, **rec)  # fmt: skip


def _oracle(case: str, seed: int, cc: Any, ch: Any, truth: dict[str, Any], sd: Path) -> dict:
    """Oracle and plug-in expectations on fit and held-out frames; their records,
    the observed-vs-oracle agreement of the draw and the spectra file."""
    import numpy as np

    from experiments.likelihood_revision import recovery as R

    t0 = time.time()
    pay = truth["payload"]
    rec: dict[str, Any] = dict(case=case, seed=seed, truth_payload_sha256=truth["payload_sha256"])
    arrays: dict[str, Any] = {}
    for split, c in (("fit", cc), ("heldout", ch)):
        fit, frec = R.oracle_fit(c, pay)
        ratio, rrec = R.response_ratio(c, pay)
        e, fl = R.oracle_expectations(fit, ratio)
        e_p, _ = R.oracle_expectations(R.plugin_fit(c, pay), None)
        band = np.asarray(fit.groups.band_idx)
        k_max = int(c.data.k_max)
        exp_k, fl_k = LF._order_sums(fit, e, fl)
        vis = LF._visible(exp_k, fl_k, k_max)
        obs = c.batch.power.mean(dim=0).detach().cpu().numpy()
        (obs_k,) = LF._order_sums(fit, obs)
        f_band = np.asarray(c.batch.grid.freqs_hz)[band]
        centres, errs = LF._third_octave_err(f_band, obs[:, band], e[:, band])
        _, errs_p = LF._third_octave_err(f_band, obs[:, band], e_p[:, band])
        vi = vis - 1
        db = (10.0 * np.log10(e[:, band])).astype(np.float32)
        db_p = (10.0 * np.log10(e_p[:, band])).astype(np.float32)
        arrays.update({f"{split}_db": db, f"{split}_plugin_db": db_p,
                       f"{split}_floor_db": (10.0 * np.log10(fl[:, band])).astype(np.float32)})  # fmt: skip
        rec[split] = dict(
            oracle=frec,
            response=rrec,
            twin=c.meta["twin"],
            k_max=k_max,
            n_frames=int(e.shape[0]),
            visible_orders=vis.tolist(),
            order_exp=exp_k,
            order_floor=fl_k,
            order_obs=obs_k,
            observed_vs_oracle=dict(
                third_octave_hz=centres,
                err_db=errs,
                mean_abs_db=float(np.mean(np.abs(errs))),
                plugin_err_db=errs_p,
                plugin_mean_abs_db=float(np.mean(np.abs(errs_p))),
                visible_order_rms_db=float(
                    np.sqrt(np.mean((10 * np.log10(obs_k[vi] / exp_k[vi])) ** 2))
                )
                if vi.size
                else None,
                rule="10 log10(observed / expected), mic-mean, per third octave (lr_fit V3) and "
                "on the oracle's visible orders: the draw against its own generator",
            ),  # fmt: skip
            d_fn_oracle_vs_plugin_db=R.d_fn_db(db, db_p),
        )
    arrays["freqs_hz"] = f_band
    rec["measured_equal_fit_heldout"] = dict(
        floor_mean_db=float(cc.measured.floor_mean_db) == float(ch.measured.floor_mean_db),
        floor_shape_sd_db=float(cc.measured.floor_shape_sd_db)
        == float(ch.measured.floor_shape_sd_db),
        pedestal=all(np.array_equal(cc.data.pedestal[k], ch.data.pedestal[k])
                     for k in ("sigma2_amp", "gamma_amp_hz")),
    )  # fmt: skip
    rec["am"] = R.am_comparison(cc, pay)
    rec["seconds"] = time.time() - t0
    stem = sd / "oracle" / f"{case}__s{seed}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    _write_json(stem.with_suffix(".json"), rec)
    return rec


def _fit_unit(p: dict[str, Any], cc: Any, ch: Any, qsl: dict[str, Any], coords: Any,
              metric: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """``lr_profiled._fit_worker`` on the synthetic cases (same start checks,
    solver, payload, held-out rebuild and readouts)."""
    import numpy as np
    import torch

    from experiments.likelihood_revision import optim as OP
    from experiments.likelihood_revision import profiled as PR

    case, restart, device, uid = p["case"], int(p["restart"]), p["device"], p["uid"]
    sd = Path(p["sd"])
    arm = PR.ARM
    LF._reset_peak(device)
    prof = PR.Profiled(cc, qsl, init=OP.restart_init(cc, arm, restart), arm=arm)
    assert prof.start_original is not None
    x_start = prof.get_x()
    prof.set_x(x_start, hierarchy=prof.raw_hierarchy)
    same = prof.value()
    rel = abs(same - prof.start_original) / abs(prof.start_original)
    if not rel <= LP.START_RTOL:
        raise RuntimeError(f"{uid}: reduced {same!r} vs original {prof.start_original!r} "
                           f"at the raw start (rel {rel:.3g})")  # fmt: skip
    resid_raw = prof.elimination_residual()
    prof.set_x(x_start)
    start_profiled = prof.value()
    resid_start = prof.elimination_residual()
    prof.set_x(x_start)
    deadline = float(src["gate"]["deadline_s"])
    rec = PR.run_lbfgsb(prof, coords, deadline_s=deadline)
    x_rt = coords.to_x(coords.to_y(x_start))
    start_coords = dict(
        kind=coords.kind,
        roundtrip_max_abs_dx=float(np.max(np.abs(x_rt - x_start))),
        objective_rel_diff=abs(rec["start_objective_profiled"] - start_profiled)
        / abs(start_profiled),
        rule="solver start x(y(x_start)) vs x_start; its objective vs the profiled start's",
    )
    peak = LF._peak_gib(device)
    x, g = rec.pop("x"), rec.pop("grad_natural")
    resid_final = prof.elimination_residual()
    prof.fit.record = dict(
        {k: v for k, v in rec.items() if k != "trace"},
        restart=restart, start_objective=prof.start_original, deadline_s=deadline,
    )  # fmt: skip
    pay = prof.fit.payload()
    nat = prof.natural()
    lo, hi = prof.bounds()
    pay["profiled"] = dict(
        module="experiments.likelihood_revision.profiled",
        reduced=[
            dict(name=n, model_key=k, unit=u, n=int(t.numel()))
            for (n, k, u), t in zip(PR.REDUCED, prof.leaves, strict=True)
        ],  # fmt: skip
        not_original_flat_coordinates=True,
        natural={k: np.asarray(v).tolist() for k, v in nat.items()},
        grad_natural=g.tolist(),
        bounds=dict(lower=lo.tolist(), upper=hi.tolist(), rule=dict(PR.BOUNDS)),
        hierarchy_source=PR.HIERARCHY_SOURCE,
    )
    fh = PR.Profiled(ch, qsl, init=None, check_start=False, arm=arm)
    fh.set_x(x, hierarchy=prof.hierarchy())
    with torch.no_grad():
        exact = bool(torch.equal(fh.model.s2P(), prof.model.s2P())) and all(
            torch.equal(fh.model.params[k], prof.model.params[k])
            for k in ("p_a", "pbar_a", "c_a", "p_m", "pbar_m", "c_m", "z", "log_sigma_nu")
        )
    if not exact:
        raise RuntimeError(f"{uid}: held-out model is not at the fit's natural values")
    t2 = time.time()
    readouts = LP._readouts(prof, ch, fh, uid, sd)
    print(f"{uid}: {rec['termination']} after {rec['iterations']} it / {rec['evaluations']} ev, "
          f"f {rec['final_objective']:.10g}, pg_inf natural {rec['final_pg_inf_natural']:.3g}, "
          f"converged {rec['converged']}, {rec['wall_s']:.0f} s", flush=True)  # fmt: skip
    return LF._finite(
        dict(
            uid=uid,
            case=case,
            arm=arm,
            optimiser=PR.OPTIMISER,
            metric_kind=coords.kind,
            restart=restart,
            seed=int(p["seed"]),
            synthetic=True,
            twin=cc.meta["twin"],
            start_objective=prof.start_original,
            **{k: v for k, v in rec.items() if k != "optimiser"},
            start=dict(
                raw_start_sha256=prof.raw_start_sha256,
                rule=f"optim.restart_init(case, {arm!r}, restart) on the synthetic case: the "
                "original arm's start; no truth, no endpoint",
                original_arm_objective=prof.start_original,
                reduced_same_values_objective=same,
                reduced_same_values_rel_diff=rel,
                profiled_objective=start_profiled,
                solver_coordinates=start_coords,
            ),
            elimination=dict(
                raw_start=resid_raw,
                profiled_start=resid_start,
                final=resid_final,
                source=PR.HIERARCHY_SOURCE,
            ),  # fmt: skip
            metric=dict(
                {k: metric[k] for k in LP.RECEIPT_KEYS["diagonal"]},
                file=str(Path("metric") / f"{case}.json"),
            ),  # fmt: skip
            score=LP.SCORES[arm].replace(
                "fixed O0p L-BFGS r0 pilot", "synthetic draw's own O0p L-BFGS pilot"
            ),
            qsl_source=dict(
                pilot_unit=qsl["pilot_unit"],
                pilot_arm=qsl["pilot_arm"],
                pilot_payload_sha256=qsl["pilot_payload_sha256"],
                rule="the draw's own O0p L-BFGS pilot from its data-driven start",
            ),  # fmt: skip
            held_width=dict(
                width_phase_hz=pay["held_width"]["width_phase_hz"],
                unit="Hz",
                rule=pay["held_width"]["rule"],
                measured=False,
            ),  # fmt: skip
            heldout_rebuild="exact natural values (profiled.Profiled.set_x with the fit's "
            "hierarchy), checked equal",
            payload=pay,
            readouts=readouts,
            readout_s=time.time() - t2,
            peak_gib=peak,
            **LF._device_info(device),
            git=LF._git(),
        )
    )


def _spectra(sd: Path, uids: list[str]) -> dict[str, dict[str, Any]]:
    import numpy as np

    out = {}
    for uid in uids:
        with np.load(sd / "spectra" / f"{uid}.npz") as z:
            out[uid] = {k: np.asarray(z[f"{k}_db"], dtype=np.float64) for k in ("heldout", "fit")}
    return out


def _strict(row: dict[str, Any]) -> dict[str, Any]:
    cv = row.get("convergence") or {}
    mv = cv.get("movement_ok") or {}
    return dict(
        termination=row["termination"],
        iterations=row["iterations"],
        converged=bool(row["converged"]),
        window=[cv.get("from_iteration"), cv.get("to_iteration")],
        window_objective_rel_change=cv.get("objective_rel_change"),
        movement_ok=bool(mv) and all(mv.values()),
        movement_failed=sorted(k for k, ok in mv.items() if not ok),
        pg_inf_natural=row.get("final_pg_inf_natural"),
        pg_inf_scaled=row.get("final_pg_inf_scaled"),
        bound_hits=row.get("bound_hits"),
        stopping_test=row["termination"] in ("ftol", "gtol"),
    )


def _summary(case: str, seed: int, sd: Path, truth: dict[str, Any], rows: list[dict[str, Any]],
             orc: dict[str, Any], costs: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """Readouts of every present restart against the truth and each other."""
    from itertools import combinations

    import numpy as np

    from experiments.likelihood_revision import recovery as R

    rows = sorted(rows, key=lambda r: r["restart"])
    spectra = _spectra(sd, [r["uid"] for r in rows])
    with np.load(sd / "oracle" / f"{case}__s{seed}.npz") as z:
        o = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    vis_fit = np.asarray(orc["fit"]["visible_orders"], dtype=np.int64)
    vis_ho = np.asarray(orc["heldout"]["visible_orders"], dtype=np.int64)
    f_op, f_src = LF._f_op(case, LF._design(case), rows)
    g = LF._summarize_group(rows, spectra, vis_ho, f_op)
    by_uid = {r["uid"]: r for r in rows}
    starts = []
    for x in g["restarts"]:
        r = by_uid[x["uid"]]
        s = spectra[x["uid"]]
        nat = ((r["payload"].get("profiled") or {}).get("natural") or {}).get("ln_sigma2_phase")
        starts.append(dict(
            uid=x["uid"],
            restart=x["restart"],
            strict=_strict(r),
            start_objective=r["start_objective"],
            final_objective=r["final_objective"],
            truth=dict(
                d_fn_heldout_db=R.d_fn_db(s["heldout"], o["heldout_db"]),
                d_fn_fit_db=R.d_fn_db(s["fit"], o["fit_db"]),
                d_fn_heldout_vs_plugin_db=R.d_fn_db(s["heldout"], o["heldout_plugin_db"]),
                rule="rms dB over frames and band bins, the fit's mean-convention mic-mean "
                "expectation against the oracle (generating nuisances, working scale); the "
                "plug-in line uses the training-estimated nuisances instead",
            ),
            recovery=R.recovery_errors(r["payload"], truth["payload"], vis_fit,
                                       r["readouts"]["band_hz"], ln_s2_natural=nat),  # fmt: skip
            a1=dict(passed=bool(x["sense"]["all"]) and x["d_fn_db"] is not None
                    and x["d_fn_db"] <= LF.D_FN_TOL_DB,
                    flags=LF._fails(x), d_fn_to_best_db=x["d_fn_db"]),  # fmt: skip
            a1c_failures=x["a1c_fail"],
            sense={k: x["sense"][k] for k in ("S1", "S2", "S3", "S3c", "S4", "S5", "s1_hits",
                                              "law_hits", "pedestal_caps", "s3_max_abs_db",
                                              "s3c_max_abs_db", "n_visible")},  # fmt: skip
            floor_model_minus_gap_db=x["floor_model_minus_gap_db"],
            v3_vs_draw_db=x["v3"],
            v4_vs_draw_db=x["v4"],
            cost=dict(fit_evaluations=r["evaluations"], fit_wall_s=r["wall_s"],
                      s_per_eval=r["s_per_eval"], readout_s=r.get("readout_s")),  # fmt: skip
        ))  # fmt: skip
    pairs = [
        dict(a=a["uid"], b=b["uid"],
             d_fn_heldout_db=R.d_fn_db(spectra[a["uid"]]["heldout"], spectra[b["uid"]]["heldout"]),
             d_fn_fit_db=R.d_fn_db(spectra[a["uid"]]["fit"], spectra[b["uid"]]["fit"]),
             objective_diff_nats=b["final_objective"] - a["final_objective"])
        for a, b in combinations(rows, 2)
    ]  # fmt: skip
    objs = [r["final_objective"] for r in rows]
    return LF._finite(dict(
        case=case,
        seed=seed,
        scope="amendment 23: one synthetic draw, paired starts; a failure-mode screen, not an "
        "A3 calibration; widths and speed laws held, not recovered",
        truth=dict(uid=truth["uid"], path=truth["path"], file_sha256=truth["file_sha256"],
                   payload_sha256=truth["payload_sha256"], changed_orders=truth["changed_orders"],
                   true_sigma2_phase_max=float(max(truth["payload"]["params"]["pedestal"]
                                                   ["sigma2_phase"]))),  # fmt: skip
        visible_orders=dict(fit=vis_fit.tolist(), heldout=vis_ho.tolist(),
                            rule="the oracle's order sum >= 3 dB over its floor (lr_fit._visible)"),  # fmt: skip
        f_op_rev_s=f_op,
        f_op_source=f_src,
        oracle=dict(
            fit=dict(checks=orc["fit"]["oracle"]["checks"], response=orc["fit"]["response"],
                     observed_vs_oracle_mean_abs_db=orc["fit"]["observed_vs_oracle"]["mean_abs_db"],
                     d_fn_oracle_vs_plugin_db=orc["fit"]["d_fn_oracle_vs_plugin_db"]),
            heldout=dict(checks=orc["heldout"]["oracle"]["checks"],
                         response=orc["heldout"]["response"],
                         observed_vs_oracle=orc["heldout"]["observed_vs_oracle"],
                         d_fn_oracle_vs_plugin_db=orc["heldout"]["d_fn_oracle_vs_plugin_db"]),
            measured_equal_fit_heldout=orc["measured_equal_fit_heldout"],
        ),  # fmt: skip
        am=orc["am"],
        starts=starts,
        agreement=dict(
            n_starts=len(rows),
            objective_range_nats=max(objs) - min(objs),
            pairs=pairs,
            all_strict=all(s["strict"]["converged"] and s["strict"]["stopping_test"]
                           for s in starts),
        ),  # fmt: skip
        group=dict(a1_count=sum(s["a1"]["passed"] for s in starts), a1c_count=g["a1c_restarts"],
                   a1c_fail_counts=g["a1c_fail_counts"], best_uid=g["best_uid"],
                   op_consistency=g["op_consistency"]),  # fmt: skip
        costs=costs,
    ))  # fmt: skip


def _receipt(case: str, seed: int, out: Path, sd: Path, src: dict[str, Any],
             truth: dict[str, Any], args: argparse.Namespace) -> Path:  # fmt: skip
    files = sorted(p for d in (out / case / "truth", sd) for p in d.rglob("*")
                   if p.is_file() and p.name != "receipt.json")  # fmt: skip
    rec = dict(
        case=case,
        seed=seed,
        git=LF._git(),
        argv=list(sys.argv),
        restarts=list(args.restarts),
        inputs=dict(
            source_path=src["path"],
            source_raw_sha256=src["raw_sha256"],
            source_payload_sha256=src["payload_sha256"],
            source_gate=src["gate"],
            derived_truth_path=truth["path"],
            derived_truth_file_sha256=truth["file_sha256"],
            derived_truth_payload_sha256=truth["payload_sha256"],
        ),  # fmt: skip
        outputs={str(p.relative_to(out)): _sha_file(p) for p in files},
        **LF._device_info(args.device),
    )
    path = sd / "receipt.json"
    _write_json(path, rec)
    return path


def _guard(out: Path, profiled: Path) -> None:
    o, p = out.resolve(), profiled.resolve()
    if o == p or p in o.parents or o in p.parents:
        raise SystemExit(f"--out {out} overlaps the source directory {profiled}")
    for name in ("fits", "profiled", "profiled-o1pw", "profiled-matched", "twins2", "twinsP"):
        if o == (ROOT / name).resolve():
            raise SystemExit(f"--out {out} is the campaign's {name} directory")


def cmd_derive(args: argparse.Namespace) -> int:
    out, profiled = Path(args.out), Path(args.profiled)
    _guard(out, profiled)
    for case in args.case:
        src = _source(case, profiled)
        t = _truth(case, src, out)
        print(f"{case}: source raw {src['raw_sha256'][:12]} payload {src['payload_sha256'][:12]}; "
              f"truth file {t['file_sha256'][:12]} payload {t['payload_sha256'][:12]}, changed "
              f"orders {t['changed_orders']}", flush=True)  # fmt: skip
        if args.push:
            LP._push([Path(t["path"])])
    return 0


def _run_case(case: str, args: argparse.Namespace) -> None:
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import twin as TW

    out, profiled, seed, device = Path(args.out), Path(args.profiled), int(args.seed), args.device
    torch.set_num_threads(int(args.threads))
    sd = _seed_dir(out, case, seed)
    src = _source(case, profiled)
    truth = _truth(case, src, out)
    if args.push:
        LP._push([Path(truth["path"])])
    spec = TW.TwinSpec("P", seed, truth=truth["path"], truth_sha256=truth["payload_sha256"])
    t0 = time.time()
    cc = D.build_case(case, "fit", device=device, twin=spec)
    t1 = time.time()
    ch = D.build_case(case, "heldout", device=device, twin=spec)
    t2 = time.time()
    for c in (cc, ch):
        if c.meta["twin"] != _twin_meta(spec):
            raise RuntimeError(f"{case}/{c.split}: case twin {c.meta['twin']} is not {spec}")
    # the oracle first (cheap): a defect in it surfaces before the pilot's hour
    orc = _oracle(case, seed, cc, ch, truth, sd)
    if args.push:
        LP._push([sd / "oracle" / f"{case}__s{seed}.npz", sd / "oracle" / f"{case}__s{seed}.json"])
    pilot_path, pilot = _pilot(case, seed, cc, sd, device)
    if args.push:
        LP._push([pilot_path])
    t3 = time.time()
    qsl = _qsl(cc, pilot_path)
    qsl_s = time.time() - t3
    coords, metric = LP._metric(case, cc, qsl, sd, "diagonal", "QSLpw")
    if args.push:
        LP._push([LP._metric_files(case, "diagonal", sd)[0]])
    rows = []
    for restart in args.restarts:
        uid = UNIT.format(case=case, seed=seed, restart=restart)
        path = sd / "raw" / f"{uid}.json"
        if path.is_file():
            rows.append(json.loads(path.read_text()))
            continue
        p = dict(case=case, seed=seed, restart=restart, device=device, uid=uid, sd=str(sd))
        row = _fit_unit(p, cc, ch, qsl, coords, metric, src)
        _write_json(path, row)
        rows.append(row)
        if args.push:
            LP._push([path, sd / "spectra" / f"{uid}.npz"])
    costs = dict(
        build_fit_s=t1 - t0,
        build_heldout_s=t2 - t1,
        pilot=dict(
            uid=pilot["uid"],
            iterations=pilot["iterations"],
            evaluations=pilot["evaluations"],
            wall_s=pilot["wall_s"],
            termination=pilot["termination"],
            converged=pilot["converged"],
            final_objective=pilot["final_objective"],
            s_per_eval=pilot["s_per_eval"],
        ),  # fmt: skip
        qsl_s=qsl_s,
        qsl=dict(
            phi=qsl["phi"],
            classes=qsl.get("classes"),
            pilot_payload_sha256=qsl["pilot_payload_sha256"],
        ),  # fmt: skip
        metric=dict(
            evaluations=metric["evaluations"],
            seconds=metric["seconds"],
            reused=metric["reused"],
            rule="charged once per case and seed",
        ),  # fmt: skip
        fits={r["uid"]: dict(evaluations=r["evaluations"], wall_s=r["wall_s"]) for r in rows},
        oracle_s=orc["seconds"],
        rule="pilot, metric and final-fit evaluations kept apart; no evaluation is shared",
    )
    summ = _summary(case, seed, sd, truth, rows, orc, costs)
    _write_json(sd / "summary.json", summ)
    receipt = _receipt(case, seed, out, sd, src, truth, args)
    if args.push:
        LP._push([sd / "summary.json", receipt])
    for s in summ["starts"]:
        t, rc = s["truth"], s["recovery"]
        print(f"{s['uid']}: strict {s['strict']['converged']} ({s['strict']['termination']}), "
              f"D_fn truth held-out {t['d_fn_heldout_db']:.3f} dB, levels visible median "
              f"{rc['levels']['visible']['median_abs']}, false caps {rc['phase']['false_caps']['orders']}, "
              f"A1 {s['a1']['flags']}, A1c {s['a1c_failures'] or 'ok'}", flush=True)  # fmt: skip


def cmd_run(args: argparse.Namespace) -> int:
    _guard(Path(args.out), Path(args.profiled))
    for case in args.case:
        _run_case(case, args)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("derive", "write/check the derived truth files only (no fit)"),
                      ("run", "twin, pilot, metric, bounded fits, oracle, summary")):  # fmt: skip
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("--case", nargs="+", choices=CASES, required=True)
        sp.add_argument("--profiled", default=str(PROFILED),
                        help="source units (read only): <profiled>/raw/<case>__QSLpw__lbfgsb__r0.json")  # fmt: skip
        sp.add_argument("--out", default=str(OUT))
        sp.add_argument("--push", action="store_true", help="r2sync push each written file")
        if name == "run":
            sp.add_argument("--seed", type=int, default=0, help="twin render seed")
            sp.add_argument("--restarts", nargs="+", type=int, default=[0, 1])
            sp.add_argument("--device", default="cuda")
            sp.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    return dict(derive=cmd_derive, run=cmd_run)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
