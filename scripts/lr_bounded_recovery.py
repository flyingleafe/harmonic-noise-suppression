#!/usr/bin/env python
"""Likelihood revision -- known-truth recovery of the bounded ``QSLpw`` procedure
(amendment 23; :mod:`experiments.likelihood_revision.recovery`)::

    python scripts/lr_bounded_recovery.py derive --case d3hover md2 nov18
    python scripts/lr_bounded_recovery.py run --case md2 --seed 0 --restarts 0 1 \\
        --device cuda --push
    python scripts/lr_bounded_recovery.py matched --device cuda --push
    python scripts/lr_bounded_recovery.py relative --case d3hover md2 nov18 --device cuda --push

``matched`` is the metric-only follow-up to the archived diagonal FLY018
seed-0 r0/r1 failure. It authenticates the original draw, pilot and units,
checks the regenerated draw and starts against those artifacts, and uses
the stored r0 dispersion, never refitting the pilot. Amendment 19 makes its
matched observation only for preconditioning at the data-driven start,
not for fitting or calibration. Outputs are isolated from the diagonal run.

``relative`` fits the promoted ``QSLrelpw`` (amendment 26) on the same frozen
seed-0 worlds: the archived diagonal receipt pins the truth, oracle, units and
spectra it is compared with; the draw is regenerated and checked against the
archived oracle; the weights come from ONE training forward
(:func:`objective.start_relative_qsl`) at the synthetic fit draw's no-step
natural start, frozen across r0/r1 and the held-out rebuild. No pilot file is
read and no pilot optimizer runs. Stock diagonal L-BFGS-B from the same
physical starts (checked by hash against the archived units). Objectives under
different weights are never compared; predictions and truth recovery are.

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
MATCHED_OUT = ROOT / "bounded-recovery-matched"
MATCHED_CASE = "nov18"
#: sha256 of each case's archived seed-0 diagonal receipt (amendment 23 jobs, git 4198f76f).
DIAGONAL_RECEIPT_SHA256 = dict(
    d3hover="fafd20350cffbdc240c51055579d22dac14ad6d47f40f56ee29533038bea5359",
    md2="49ddaa3a195f7f5a28cfe470cc108905619165120bf41ae751ba989c940228c5",
    nov18="f23b05903f8a70ed80f7c6082c27a3a6aae73fdd7901df99e8509202d4b1740b",
)
RELATIVE_OUT = ROOT / "bounded-recovery-relative"
RELATIVE_ARM = "QSLrelpw"
RELATIVE_UNIT = "{case}__QSLrelpw__lbfgsb__s{seed}__r{restart}"
# Numerical reproduction checks; these are not convergence or recovery tolerances.
REPLAY_RTOL = 1e-8
REPLAY_DB_ATOL = 1e-4
PHI_RTOL = 1e-6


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


def _truth(case: str, src: dict[str, Any], out: Path, *, read_only: bool = False) -> dict[str, Any]:
    """Write (or verify the existing bytes of) the canonical derived truth."""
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
    elif read_only:
        raise FileNotFoundError(path)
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


def _diagonal_inputs(
    diagonal: Path, case: str, src: dict[str, Any], *, read_pilot: bool
) -> dict[str, Any]:
    """Read the pinned seed-0 diagonal run of ``case``; authenticate every consumed
    file against its receipt. ``read_pilot`` (the matched FLY018 replay) also reads
    and checks the O0p pilot and requires the stalled units; otherwise the pilot
    file is never opened."""
    from experiments.likelihood_revision import profiled as PR
    from experiments.likelihood_revision.twin import payload_sha256

    sd = _seed_dir(diagonal, case, 0)
    receipt_path = sd / "receipt.json"
    receipt_bytes = receipt_path.read_bytes()
    if hashlib.sha256(receipt_bytes).hexdigest() != DIAGONAL_RECEIPT_SHA256[case]:
        raise ValueError(f"{receipt_path}: expected the frozen diagonal receipt")
    receipt = json.loads(receipt_bytes)
    if receipt["inputs"]["source_raw_sha256"] != src["raw_sha256"]:
        raise ValueError(f"{receipt_path}: real source SHA differs")
    truth = _truth(case, src, diagonal, read_only=True)
    twin = dict(variant="P", seed=0, truth=truth["path"], truth_sha256=truth["payload_sha256"])
    hashes = {str(receipt_path): DIAGONAL_RECEIPT_SHA256[case]}

    def checked(path: Path) -> Path:
        sha = _sha_file(path)
        if sha != receipt["outputs"][str(path.relative_to(diagonal))]:
            raise ValueError(f"{path}: bytes differ from diagonal receipt")
        hashes[str(path)] = sha
        return path

    checked(Path(truth["path"]))
    pilot_uid = PILOT_UNIT.format(case=case, seed=0)
    out: dict[str, Any] = dict(truth=truth)
    if read_pilot:
        pilot_path = checked(sd / "pilot" / f"{pilot_uid}.json")
        pilot = json.loads(pilot_path.read_bytes())
        if (
            pilot["uid"] != pilot_uid
            or pilot["arm"] != PILOT_ARM
            or pilot["twin"] != twin
            or pilot["settings"]["max_iter"] != PILOT_MAX_ITER
            or not pilot["synthetic"]
        ):
            raise ValueError(f"{pilot_path}: not the original synthetic O0p pilot")
        out.update(pilot_path=pilot_path, pilot=pilot, pilot_sha=payload_sha256(pilot["payload"]))
    rows, spectra = {}, {}
    for restart in (0, 1):
        uid = UNIT.format(case=case, seed=0, restart=restart)
        path = checked(sd / "raw" / f"{uid}.json")
        row = json.loads(path.read_bytes())
        if (
            row["uid"] != uid
            or row["restart"] != restart
            or row["twin"] != twin
            or row["arm"] != PR.ARM
            or row["optimiser"] != PR.OPTIMISER
            or row["metric_kind"] != "diagonal"
            or any(row["settings"][k] != v for k, v in PR.LBFGSB.items())
            or row["settings"]["deadline_s"] != src["gate"]["deadline_s"]
        ):
            raise ValueError(f"{path}: not the archived diagonal QSLpw unit")
        if read_pilot:
            if (
                row["termination"] != "max_iter"
                or row["converged"]
                or row["iterations"] != PR.LBFGSB["maxiter"]
            ):
                raise ValueError(f"{path}: not the expected stalled diagonal unit")
            qsl = row["payload"]["qsl"]
            if qsl["pilot_unit"] != pilot_uid or qsl["pilot_payload_sha256"] != out["pilot_sha"]:
                raise ValueError(f"{path}: pilot identity differs from the authenticated pilot")
        rows[restart] = row
        spectra[restart] = checked(sd / "spectra" / f"{uid}.npz")
    if read_pilot:
        if rows[0]["payload"]["qsl"] != rows[1]["payload"]["qsl"]:
            raise ValueError("diagonal restarts used different dispersion records")
        out["qsl"] = rows[0]["payload"]["qsl"]
    oracle = sd / "oracle" / f"{case}__s0"
    out.update(
        rows=rows,
        spectra=spectra,
        summary=json.loads(checked(sd / "summary.json").read_bytes()),
        oracle=json.loads(checked(oracle.with_suffix(".json")).read_bytes()),
        oracle_npz=checked(oracle.with_suffix(".npz")),
        files=hashes,
    )
    return out


def _check_phi(frozen: dict[str, Any], rebuilt: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    for key in ("pilot_unit", "pilot_arm", "pilot_payload_sha256", "classes"):
        if rebuilt[key] != frozen[key]:
            raise ValueError(f"rebuilt dispersion differs from diagonal in {key}")
    old = np.asarray(frozen["phi"], dtype=np.float64)
    new = np.asarray(rebuilt["phi"], dtype=np.float64)
    if old.shape != new.shape or np.any(~np.isfinite(old) | (old < 1)):
        raise ValueError("invalid shape or values of the stored dispersion")
    rel = float(np.max(np.abs(new - old) / old))
    if not rel <= PHI_RTOL:
        raise ValueError(f"rebuilt phi max relative difference {rel:.3g} > {PHI_RTOL:g}")
    return dict(
        stored_phi=old.tolist(),
        rebuilt_phi=new.tolist(),
        difference=(new - old).tolist(),
        max_relative_difference=rel,
        rtol=PHI_RTOL,
        bitwise_equal=bool(np.array_equal(old, new)),
        rule="rebuild to verify; use the authenticated diagonal r0 record unchanged for both fits",
    )


def _check_draw(orc: dict[str, Any], npz: Path, baseline: dict[str, Any]) -> dict[str, Any]:
    """Compare the regenerated receiver-scale oracle, plug-in and draw to the archive."""
    import numpy as np

    old = baseline["oracle"]
    checks: dict[str, Any] = {}
    with np.load(npz) as new_z, np.load(baseline["oracle_npz"]) as old_z:
        if not np.array_equal(new_z["freqs_hz"], old_z["freqs_hz"]):
            raise ValueError("replayed oracle and archived oracle have different frequency grids")
        for split in ("fit", "heldout"):
            a, b = orc[split], old[split]
            for key in ("twin", "n_frames", "k_max", "visible_orders"):
                if a[key] != b[key]:
                    raise ValueError(f"{split}: replayed oracle differs from the archive in {key}")
            differences = {}
            for suffix in ("db", "floor_db", "plugin_db"):
                key = f"{split}_{suffix}"
                x, y = new_z[key].astype(np.float64), old_z[key].astype(np.float64)
                if x.shape != y.shape:
                    raise ValueError(f"{key}: replayed oracle shape differs")
                differences[f"{suffix}_max_abs_diff_db"] = float(np.max(np.abs(x - y)))
            for key in ("floor_mean_db_case", "floor_shape_sd_db_case"):
                differences[f"{key}_abs_diff"] = abs(a["oracle"][key] - b["oracle"][key])
            for key in ("band_max_abs_db_per_mic", "band_mean_db_per_mic"):
                differences[f"response_{key}_max_abs_diff"] = float(
                    np.max(np.abs(np.asarray(a["response"][key]) - b["response"][key]))
                )
            differences["observed_third_octave_error_max_abs_diff_db"] = float(
                np.max(
                    np.abs(
                        np.asarray(a["observed_vs_oracle"]["err_db"])
                        - b["observed_vs_oracle"]["err_db"]
                    )
                )
            )
            for key, diff in differences.items():
                if not diff <= REPLAY_DB_ATOL:
                    raise ValueError(f"{split}/{key}: replay differs by {diff:.3g}")
            checks[split] = differences
    for key in ("sigma2_amp", "gamma_amp_hz"):
        x = np.asarray(orc["am"][key]["case"], dtype=np.float64)
        y = np.asarray(old["am"][key]["case"], dtype=np.float64)
        if not np.allclose(x, y, rtol=REPLAY_RTOL, atol=0):
            raise ValueError(f"{key}: fit-derived AM nuisance differs from the archive")
        checks[f"{key}_max_abs_diff"] = float(np.max(np.abs(x - y)))
    return dict(checks, db_atol=REPLAY_DB_ATOL, am_rtol=REPLAY_RTOL)


def _check_start(
    prof: Any, value: float, baseline: dict[str, Any], *, same_score: bool = True
) -> dict[str, Any]:
    """The replayed start against the archived diagonal unit's: the raw physical
    start hash and, for the same score (``same_score``), both start objectives.
    Another arm's weights give another objective, so only the hash is checked."""
    ref_start = baseline["start"]
    out = dict(
        uid=baseline["uid"],
        raw_start_sha256_matches=prof.raw_start_sha256 == ref_start["raw_start_sha256"],
        rtol=REPLAY_RTOL,
    )
    if not same_score:
        if not out["raw_start_sha256_matches"]:
            raise ValueError(f"{baseline['uid']}: the physical start differs from the archive")
        out["objectives"] = "not compared: different level weights define a different objective"
        return out
    pairs = {
        "original": (prof.start_original, baseline["start_objective"]),
        "profiled": (value, ref_start["profiled_objective"]),
    }
    for key, (got, want) in pairs.items():
        diff = got - want
        rel = abs(diff) / max(abs(want), 1e-300)
        out[key] = dict(replayed=got, diagonal=want, difference_nats=diff, relative_difference=rel)
        if not rel <= REPLAY_RTOL:
            raise ValueError(f"{baseline['uid']}: {key} start objective ΔJ={diff:.9g} nat "
                             f"(relative {rel:.3g})")  # fmt: skip
    return out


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
              metric: dict[str, Any], src: dict[str, Any],
              baseline: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """``lr_profiled._fit_worker`` on the synthetic cases (same start checks,
    solver, payload, held-out rebuild and readouts)."""
    import numpy as np
    import torch

    from experiments.likelihood_revision import optim as OP
    from experiments.likelihood_revision import profiled as PR

    case, restart, device, uid = p["case"], int(p["restart"]), p["device"], p["uid"]
    sd = Path(p["sd"])
    arm = str(p.get("arm", PR.ARM))
    relative = arm == RELATIVE_ARM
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
    replay = (
        None
        if baseline is None
        else _check_start(prof, start_profiled, baseline, same_score=not relative)
    )
    if replay is not None:
        print(f"{uid}: checked diagonal start: {replay}", flush=True)
    # The affine coordinate map must not change the physical start.
    x_rt = coords.to_x(coords.to_y(x_start))
    dx = float(np.max(np.abs(x_rt - x_start)))
    if not dx <= 1e-8:
        raise RuntimeError(f"{uid}: coordinate round-trip shifts the start by {dx:.3g}")
    deadline = float(src["gate"]["deadline_s"])
    rec = PR.run_lbfgsb(prof, coords, deadline_s=deadline)
    solved_rel = abs(rec["start_objective_profiled"] - start_profiled) / abs(start_profiled)
    if not solved_rel <= LP.START_RTOL:
        raise RuntimeError(
            f"{uid}: solver changed the profiled start objective (rel {solved_rel:.3g})"
        )
    start_coords = dict(
        kind=coords.kind,
        roundtrip_max_abs_dx=dx,
        objective_rel_diff=solved_rel,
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
    if relative:
        assert prof.fit.qsl is not None and fh.fit.qsl is not None
        if any(
            fh.fit.qsl[k] != prof.fit.qsl[k] for k in ("weights_sha256", "classes", "phi", "eta")
        ):
            raise RuntimeError(f"{uid}: held-out weights differ from the frozen training weights")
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
                diagonal_replay=replay,
            ),
            elimination=dict(
                raw_start=resid_raw,
                profiled_start=resid_start,
                final=resid_final,
                source=PR.HIERARCHY_SOURCE,
            ),  # fmt: skip
            metric=dict(
                {k: metric[k] for k in LP.RECEIPT_KEYS[coords.kind]},
                **({"weights_sha256": metric["weights_sha256"]} if relative else {}),
                file=str(LP._metric_files(case, coords.kind, sd)[0].relative_to(sd)),
            ),  # fmt: skip
            score=LP.SCORES[arm]
            if relative
            else LP.SCORES[arm].replace(
                "fixed O0p L-BFGS r0 pilot", "synthetic draw's own O0p L-BFGS pilot"
            ),
            qsl_source=dict(
                {k: qsl[k] for k in LP.RELATIVE_SOURCE_KEYS},
                rule="one no-step training forward of the synthetic fit draw "
                "(objective.start_relative_qsl), frozen across restarts and held-out; no pilot",
            )
            if relative
            else dict(
                pilot_unit=qsl["pilot_unit"],
                pilot_arm=qsl["pilot_arm"],
                pilot_payload_sha256=qsl["pilot_payload_sha256"],
                rule="authenticated diagonal r0 weights from the original synthetic O0p pilot"
                if baseline is not None
                else "the draw's own O0p L-BFGS pilot from its data-driven start",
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


def _relative_comparison(
    summ: dict[str, Any], rows: list[dict[str, Any]], baseline: dict[str, Any], sd: Path
) -> dict[str, Any]:
    """Per restart, the QSLrelpw unit against the archived diagonal QSLpw unit of
    the same start and draw: their held-out and fit PREDICTIONS against each other,
    each one's strict status, truth recovery and A1/A1c side by side. Objectives
    are each arm's own (different weights): listed, never differenced."""
    import numpy as np

    from experiments.likelihood_revision import recovery as R

    old = {s["restart"]: s for s in baseline["summary"]["starts"]}
    new = {s["restart"]: s for s in summ["starts"]}

    def side(s: dict[str, Any]) -> dict[str, Any]:
        rc = s["recovery"]
        return dict(
            uid=s["uid"],
            strict=s["strict"],
            objective_own_weights=dict(start=s["start_objective"], final=s["final_objective"]),
            d_fn_truth_heldout_db=s["truth"]["d_fn_heldout_db"],
            d_fn_truth_fit_db=s["truth"]["d_fn_fit_db"],
            v3_vs_draw_db=s["v3_vs_draw_db"],
            v4_vs_draw_db=s["v4_vs_draw_db"],
            levels_visible=rc["levels"]["visible"],
            motor=None if rc["motor"] is None else rc["motor"]["all"],
            phase_visible_ln=rc["phase"]["visible"],
            false_cap_orders=rc["phase"]["false_caps"]["orders"],
            floor_in_band=rc["floor"]["in_band_stats"],
            shaft_log_err=rc["shaft"]["log_err"],
            a1=s["a1"],
            a1c_failures=s["a1c_failures"],
        )

    starts = []
    for r in rows:
        k = r["restart"]
        with (
            np.load(sd / "spectra" / f"{r['uid']}.npz") as a,
            np.load(baseline["spectra"][k]) as b,
        ):
            pred = {
                f"d_fn_{x}_db": R.d_fn_db(a[f"{x}_db"].astype(np.float64),
                                          b[f"{x}_db"].astype(np.float64))
                for x in ("heldout", "fit")
            }  # fmt: skip
        starts.append(dict(restart=k, prediction_relative_vs_diagonal=pred,
                           relative=side(new[k]), diagonal=side(old[k])))  # fmt: skip
    return dict(
        starts=starts,
        agreement=dict(relative=summ["agreement"], diagonal=baseline["summary"]["agreement"]),
        rule="same draw, physical starts, solver and settings; only the frozen level weights "
        "differ (QSLrelpw one training forward vs the diagonal run's fitted O0p pilot); "
        "objectives under different weights are not compared",
    )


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
        movement=cv.get("movement"),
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
             truth: dict[str, Any], args: argparse.Namespace,
             baseline: dict[str, Any] | None) -> Path:  # fmt: skip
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
            diagonal_files=None if baseline is None else baseline["files"],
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
    mode = args.cmd
    baseline = (
        _diagonal_inputs(Path(args.diagonal), case, src, read_pilot=mode == "matched")
        if mode in ("matched", "relative")
        else None
    )
    truth = _truth(case, src, out) if baseline is None else baseline["truth"]
    if args.push and baseline is None:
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
    arm, kind, unit = "QSLpw", "diagonal", UNIT
    pilot = None
    if mode == "run":
        pilot_path, pilot = _pilot(case, seed, cc, sd, device)
        if args.push:
            LP._push([pilot_path])
    elif mode == "matched":
        assert baseline is not None
        kind, unit = (
            "matched",
            LP.UIDS[("QSLpw", "matched")].replace("__r{restart}", "__s{seed}__r{restart}"),
        )
        pilot_path, pilot = baseline["pilot_path"], baseline["pilot"]
    else:
        arm, unit = RELATIVE_ARM, RELATIVE_UNIT
    t3 = time.time()
    if mode == "relative":
        from experiments.likelihood_revision.objective import start_relative_qsl

        qsl = start_relative_qsl(cc)
        LF._sync(device)
        qsl = dict(qsl, training_forward_s=time.time() - t3)
        rebuilt = None
    else:
        rebuilt = _qsl(cc, pilot_path)
        qsl = rebuilt if baseline is None else baseline["qsl"]
    qsl_s = time.time() - t3
    if baseline is not None:
        comparison: dict[str, Any] = dict(
            draw=_check_draw(orc, sd / "oracle" / f"{case}__s{seed}.npz", baseline)
        )
        if rebuilt is not None:
            comparison["phi"] = _check_phi(qsl, rebuilt)
        _write_json(sd / "replay.json", comparison)
        if args.push:
            LP._push([sd / "replay.json"])
    coords, metric = LP._metric(case, cc, qsl, sd, kind, arm)
    if args.push:
        LP._push([p for p in LP._metric_files(case, kind, sd) if p is not None])
    rows = []
    for restart in args.restarts:
        uid = unit.format(case=case, seed=seed, restart=restart)
        path = sd / "raw" / f"{uid}.json"
        if path.is_file():
            rows.append(json.loads(path.read_text()))
            continue
        p = dict(case=case, seed=seed, restart=restart, device=device, uid=uid, sd=str(sd), arm=arm)
        ref = None if baseline is None else baseline["rows"][restart]
        row = _fit_unit(p, cc, ch, qsl, coords, metric, src, baseline=ref)
        _write_json(path, row)
        rows.append(row)
        if args.push:
            LP._push([path, sd / "spectra" / f"{uid}.npz"])
    if pilot is None:
        weights: dict[str, Any] = dict(
            weight_source=qsl["weight_source"],
            weights_sha256=qsl["weights_sha256"],
            fit_data_sha256=qsl["fit_data_sha256"],
            pilot_optimizer_evaluations=qsl["pilot_optimizer_evaluations"],
            forward_evaluations=1,
            training_forward_s=qsl["training_forward_s"],
            phi=qsl["phi"],
            classes=qsl.get("classes"),
            weight_rule="one no-step training forward; no pilot optimizer, no pilot file read",
        )
        baseline_pilot = (
            dict(
                evaluations=baseline["summary"]["costs"]["pilot"]["evaluations"],
                wall_s=baseline["summary"]["costs"]["pilot"]["wall_s"],
                label="BASELINE ONLY (archived diagonal QSLpw run): not charged to QSLrelpw",
            )
            if baseline is not None
            else None
        )
    else:
        weights = dict(
            pilot=dict(
                uid=pilot["uid"],
                iterations=pilot["iterations"],
                evaluations=pilot["evaluations"],
                wall_s=pilot["wall_s"],
                termination=pilot["termination"],
                converged=pilot["converged"],
                final_objective=pilot["final_objective"],
                s_per_eval=pilot["s_per_eval"],
                reused=mode == "matched",
                evaluations_this_run=0 if mode == "matched" else pilot["evaluations"],
            ),
            qsl=dict(
                phi=qsl["phi"],
                classes=qsl.get("classes"),
                pilot_payload_sha256=qsl["pilot_payload_sha256"],
            ),
        )  # fmt: skip
        baseline_pilot = None
    costs = dict(
        build_fit_s=t1 - t0,
        build_heldout_s=t2 - t1,
        **weights,
        qsl_s=qsl_s,
        metric=dict(
            evaluations=metric["evaluations"],
            seconds=metric["seconds"],
            reused=metric["reused"],
            rule="charged once per case and seed",
        ),  # fmt: skip
        fits={r["uid"]: dict(evaluations=r["evaluations"], wall_s=r["wall_s"]) for r in rows},
        oracle_s=orc["seconds"],
        baseline_pilot=baseline_pilot,
        rule="weights (pilot or training forward), metric and final-fit evaluations kept apart",
    )
    summ = _summary(case, seed, sd, truth, rows, orc, costs)
    if mode == "relative":
        assert baseline is not None
        summ["relative_comparison"] = _relative_comparison(summ, rows, baseline, sd)
    elif mode == "matched":
        assert baseline is not None
        summ["matched_comparison"] = dict(
            starts=[
                dict(
                    replay=r["start"]["diagonal_replay"],
                    diagonal=_strict(baseline["rows"][r["restart"]]),
                    final_objective_difference_nats=r["final_objective"]
                    - baseline["rows"][r["restart"]]["final_objective"],
                )
                for r in rows
            ],
            rule="only the numerical coordinates changed; not a covariance estimate",
            numerical_result="both strict"
            if summ["agreement"]["all_strict"]
            else "not both strict",
        )
        print(f"{case} seed 0 matched vs diagonal: "
              f"{summ['matched_comparison']['numerical_result']}; see summary.json for "
              "restart agreement and the separate physical/recovery checks", flush=True)  # fmt: skip
    _write_json(sd / "summary.json", summ)
    receipt = _receipt(case, seed, out, sd, src, truth, args, baseline)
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


def cmd_matched(args: argparse.Namespace) -> int:
    _guard(Path(args.out), Path(args.profiled))
    _guard(Path(args.out), Path(args.diagonal))
    _guard(Path(args.out), OUT)
    _run_case(MATCHED_CASE, args)
    return 0


def cmd_relative(args: argparse.Namespace) -> int:
    _guard(Path(args.out), Path(args.profiled))
    _guard(Path(args.out), Path(args.diagonal))
    _guard(Path(args.out), OUT)
    for case in args.case:
        _run_case(case, args)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("derive", "write/check the derived truth files only (no fit)"),
                      ("run", "twin, pilot, metric, bounded fits, oracle, summary"),
                      ("matched", "FLY018 seed 0 r0/r1: replay with only the metric changed"),
                      ("relative", "QSLrelpw on the frozen seed-0 worlds, r0/r1")):  # fmt: skip
        sp = sub.add_parser(name, help=hlp)
        if name != "matched":
            sp.add_argument("--case", nargs="+", choices=CASES, required=True)
        if name in ("matched", "relative"):
            sp.add_argument(
                "--diagonal", default=str(OUT), help="authenticated read-only reference"
            )
            sp.set_defaults(seed=0, restarts=[0, 1])
        sp.add_argument("--profiled", default=str(PROFILED),
                        help="source units (read only): <profiled>/raw/<case>__QSLpw__lbfgsb__r0.json")  # fmt: skip
        default_out = dict(matched=MATCHED_OUT, relative=RELATIVE_OUT).get(name, OUT)
        sp.add_argument("--out", default=str(default_out))
        sp.add_argument("--push", action="store_true", help="r2sync push each written file")
        if name == "run":
            sp.add_argument("--seed", type=int, default=0, help="twin render seed")
            sp.add_argument("--restarts", nargs="+", type=int, default=[0, 1])
        if name != "derive":
            sp.add_argument("--device", default="cuda")
            sp.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    cmds = dict(derive=cmd_derive, run=cmd_run, matched=cmd_matched, relative=cmd_relative)
    return cmds[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
