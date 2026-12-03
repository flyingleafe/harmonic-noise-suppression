#!/usr/bin/env python
"""Likelihood revision -- amendment 30: the bounded ``QSLrelpw`` solve on the
noiseless expected observation of each frozen seed-0 world::

    python scripts/lr_expected_recovery.py --case md2 --device cuda --push

A conditional control, not a calibration: it asks whether the ordinary solve
reaches the known working truth when the training observation IS its
expectation, with every fit input held at the values of the authenticated
``bounded-recovery-relative`` run. It is not a new draw, not a matched
initialisation metric and not a frequency-calibration result (no A2/A3).

Per case (seed 0 only):

1. authenticate the relative run (pinned receipt sha256, every consumed file
   against it), the real source unit (pinned payload, strict gate) and the
   derived truth (re-derived bytes, receipt digests); no unit runs on a failure;
2. rebuild the same twin-P fit and held-out cases; one training forward
   (:func:`objective.start_relative_qsl`) must reproduce the stored training
   data digest, start digest (measured floor, pedestal, geometry, start
   coordinates) and normalized class weights EXACTLY; the stored record is used;
3. the stored r0 start: raw start digest and both start objectives
   (``lr_bounded_recovery._check_start``), the stored diagonal scale by its
   reference digest and fingerprint. No dispersion is re-estimated, no pilot,
   no metric is recomputed;
4. ``x_*``: the derived truth in the reduced coordinates on the WORKING
   nuisances of the case (``recovery.plugin_fit``: the absolute planted floor
   transported to the case's measured ``(mu, sigma_B)`` as ``z``; re-measured
   amplitude pedestal, case geometry, the case's channel normalisation),
   ``ln sigma2_phi`` the truth's own; decoded shaft, levels, phase variance,
   width, floor and laws checked (``recovery.ORACLE_TOL``), interior to every
   bound; its mic-mean expectation must reproduce the archived plug-in
   spectra. This is neither the generating-nuisance oracle (reported apart)
   nor a mic-mean observation;
5. the matched case (``coupled_metric.matched_observation``): a NEW case whose
   training power is ``Lambda(x_*)`` in every microphone, frame and bin; the
   live case is not written. At ``x_*`` the data gradient must vanish in the
   scaled coordinates (``|g_data * scale|_inf <= DATA_GRAD_TOL``);
6. stock :func:`profiled.run_lbfgsb` (same scale, ``LBFGSB``, deadline) from
   the measured r0 start and, as a diagnostic control, from ``x_*`` itself.
   Per start: strict record, total/data/prior objectives against ``x_*``
   (the data contrast must not go below ``x_*`` beyond float tolerance),
   held-constant identity, ``D_fn`` against the true working expectation on
   fit and held-out frames, ``recovery.recovery_errors`` on the truth-defined
   visible orders; between-start ``D_fn``.

Outputs ``<out>/<case>/s0/{sources.json, truth/expected.npz, raw/, spectra/,
summary.json, receipt.json}``; ``--push`` publishes exactly those files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lr_bounded_recovery as BR  # noqa: E402

LP, LF = BR.LP, BR.LF
OUT = BR.ROOT / "bounded-recovery-expected"
SEED = 0
ARM = BR.RELATIVE_ARM
UNIT = "{case}__QSLrelpw__lbfgsb-expected__s0__{start}"
STARTS = ("r0", "xtrue")
#: sha256 of each case's seed-0 ``bounded-recovery-relative`` receipt (git 20056ffd jobs).
RELATIVE_RECEIPT_SHA256 = dict(
    d3hover="eae24238db69616ff396cb643f9138801f469a3d3b48256bc8f22d2801279e2a",
    md2="9cf58c3bd27d12b5db9b856400a67a48b8a4fc9c6f25652ec6f26e4389f87e31",
    nov18="d014d784af698399ffdbae20f8ea4403c4bfdfbb64010b17592519dd65a70ac2",
)
#: Max ``|g_data * scale|_inf`` at ``x_*`` on the matched case (analytically zero).
DATA_GRAD_TOL = 1e-6
#: Float tolerance of the endpoint data contrast below ``x_*`` (times ``max(1, |J_data*|)``).
DATA_DELTA_RTOL = 1e-10
#: Model parameters a fit may move; every other one is a held constant.
FREE = ("p_a", "p_m", "z", "log_sigma_nu", "u_s2P", "pbar_a", "c_a", "pbar_m", "c_m")
#: Natural values the held-out rebuild must carry exactly (``lr_bounded_recovery._fit_unit``).
REBUILT = ("p_a", "pbar_a", "c_a", "p_m", "pbar_m", "c_m", "z", "log_sigma_nu")
QSL_IDENTITY = ("fit_case", "fit_split", "weight_source", "estimator", "classes", "phi", "eta",
                "start_sha256", "fit_data_sha256", "weights_sha256")  # fmt: skip


def _relative_inputs(case: str, src: dict[str, Any], rel: Path, diagonal: Path) -> dict[str, Any]:
    """The pinned relative run of ``case``: every consumed file checked against its
    receipt, the truth re-derived from the source and checked against the receipt."""
    from experiments.likelihood_revision import profiled as PR

    sd = BR._seed_dir(rel, case, SEED)
    receipt_path = sd / "receipt.json"
    raw = receipt_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RELATIVE_RECEIPT_SHA256[case]:
        raise ValueError(f"{receipt_path}: expected the pinned relative receipt")
    receipt = json.loads(raw)
    truth = BR._truth(case, src, diagonal, read_only=True)
    inp = receipt["inputs"]
    pairs = dict(
        source_raw_sha256=(inp["source_raw_sha256"], src["raw_sha256"]),
        source_payload_sha256=(inp["source_payload_sha256"], src["payload_sha256"]),
        derived_truth_file_sha256=(inp["derived_truth_file_sha256"], truth["file_sha256"]),
        derived_truth_payload_sha256=(inp["derived_truth_payload_sha256"],
                                      truth["payload_sha256"]),
    )  # fmt: skip
    bad = [k for k, (a, b) in pairs.items() if a != b]
    if bad:
        raise ValueError(f"{receipt_path}: input digests differ: {bad}")
    files = {str(receipt_path): RELATIVE_RECEIPT_SHA256[case], src["path"]: src["raw_sha256"],
             truth["path"]: truth["file_sha256"]}  # fmt: skip

    def checked(path: Path) -> Path:
        sha = BR._sha_file(path)
        if sha != receipt["outputs"][str(path.relative_to(rel))]:
            raise ValueError(f"{path}: bytes differ from the relative receipt")
        files[str(path)] = sha
        return path

    uid = BR.RELATIVE_UNIT.format(case=case, seed=SEED, restart=0)
    row = json.loads(checked(sd / "raw" / f"{uid}.json").read_bytes())
    metric = json.loads(checked(sd / "metric" / f"{case}.json").read_bytes())
    summary = json.loads(checked(sd / "summary.json").read_bytes())
    oracle_npz = checked(sd / "oracle" / f"{case}__s{SEED}.npz")
    twin = dict(variant="P", seed=SEED, truth=truth["path"], truth_sha256=truth["payload_sha256"])
    qsl = row["payload"]["qsl"]
    checks = dict(
        uid=row["uid"] == uid,
        restart=row["restart"] == 0,
        arm=row["arm"] == ARM and metric["arm"] == ARM and metric["case"] == case,
        optimiser=row["optimiser"] == PR.OPTIMISER and row["metric_kind"] == "diagonal",
        twin=row["twin"] == twin,
        solver=all(row["settings"][k] == v for k, v in PR.LBFGSB.items()),
        deadline=row["settings"]["deadline_s"] == src["gate"]["deadline_s"],
        weights=qsl["weight_source"] == "normalized_start"
        and qsl["weights_sha256"] == metric["weights_sha256"],
        fit_data=qsl["fit_data_sha256"] == metric["fit_data_sha256"],
        metric=row["metric"]["fingerprint"] == metric["fingerprint"]
        and row["metric"]["x_ref_sha256"] == metric["x_ref_sha256"],
        summary_truth=summary["truth"]["payload_sha256"] == truth["payload_sha256"],
    )
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"{sd}: not the relative seed-0 r0 unit and metric: {bad}")
    return dict(truth=truth, twin=twin, row=row, qsl=qsl, metric=metric, summary=summary,
                oracle_npz=oracle_npz, files=files, receipt_sha256=RELATIVE_RECEIPT_SHA256[case])  # fmt: skip


def _check_training(cc: Any, qsl: dict[str, Any]) -> dict[str, Any]:
    """One training forward on the rebuilt fit case must reproduce the stored
    record's data, start and weight identities exactly; the stored record is used."""
    from experiments.likelihood_revision.objective import start_relative_qsl

    new = start_relative_qsl(cc)
    bad = [k for k in QSL_IDENTITY if new.get(k) != qsl.get(k)]
    if bad:
        raise ValueError(f"{cc.case}: the rebuilt training measurement differs in {bad}")
    return dict({k: qsl[k] for k in ("fit_data_sha256", "start_sha256", "weights_sha256")},
                checked=list(QSL_IDENTITY), equal=True,
                rule="start_relative_qsl on the rebuilt fit case equals the stored record; "
                "the stored record is used")  # fmt: skip


def _metric(ref: Any, metric: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """The stored diagonal scale, authenticated by the rebuilt r0 reference and its
    fingerprint (``profiled.diag_metric``); nothing is recomputed."""
    import numpy as np

    from experiments.likelihood_revision import profiled as PR

    x_ref = ref.get_x()
    scale = np.asarray(metric["scale"], dtype=np.float64)
    row = np.asarray(metric["row_norm"], dtype=np.float64)
    pairs = dict(x_ref_sha256=(metric["x_ref_sha256"], PR._sha(dict(x=x_ref))),
                 fingerprint=(metric["fingerprint"], PR._sha(dict(x=x_ref, scale=scale, row=row))),
                 names=([tuple(v) for v in metric["names"]], ref.names()))  # fmt: skip
    bad = [k for k, (a, b) in pairs.items() if a != b]
    if bad or scale.shape != x_ref.shape:
        raise ValueError(f"stored diagonal metric does not authenticate: {bad}")
    return PR.DiagonalCoordinates(scale), dict(
        x_ref_sha256=metric["x_ref_sha256"], fingerprint=metric["fingerprint"],
        scale_sha256=PR._sha(dict(scale=scale)), evaluations_this_run=0,
        rule="stored scale of the relative run, checked against the rebuilt r0 reference",
    )  # fmt: skip


def true_working_x(prof: Any, pay: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """``x_*``: the truth ``pay`` in ``prof``'s reduced coordinates on its case's
    working nuisances (``recovery.plugin_fit``, the floor transported to the
    measured coordinates); ``ln sigma2_phi`` from the truth. ``prof`` is left at
    ``x_*`` (hierarchy profiled). Raises unless every decoded value matches."""
    import numpy as np

    from experiments.likelihood_revision import profiled as PR
    from experiments.likelihood_revision import recovery as R

    params = R.plugin_fit(prof.case, pay).model.params
    s2 = np.asarray(pay["params"]["pedestal"]["sigma2_phase"], dtype=np.float64)
    x = np.concatenate([
        np.log(s2) if key is None else params[key].detach().cpu().numpy().reshape(-1)
        for _, key, _ in PR.REDUCED
    ])  # fmt: skip
    prof.set_x(x)
    chk = R._decoded_checks(prof.fit, pay, R._forward_payload(pay, prof.case))
    lo, hi = prof.bounds()
    interior = bool(np.all((x > lo) & (x < hi)))
    bad = [k for k, tol in R.ORACLE_TOL.items() if not chk[k] <= tol]
    if bad or not interior:
        raise ValueError(f"x_* misses the truth: {bad}, interior {interior} ({chk})")
    return x, dict(checks=chk, tolerances=dict(R.ORACLE_TOL), interior=interior,
                   x_sha256=PR._sha(dict(x=x)),
                   rule="recovery.plugin_fit's p_a, p_m, z (planted floor transported to the "
                   "case's measured mu, sigma_B), log_sigma_nu; ln sigma2_phi of the truth")  # fmt: skip


def objective_parts(prof: Any, coords: Any) -> dict[str, Any]:
    """Total, data and prior objectives and their gradients at ``prof``'s state,
    natural and scaled (``coords``); projected gradients of the total."""
    import numpy as np
    import torch

    from experiments.likelihood_revision import coupled_metric as CM
    from experiments.likelihood_revision import profiled as PR

    total, g = prof.value_and_grad()
    with torch.no_grad():
        prior = float(prof.fit.neg_log_prior())
    data = prof.fit.data_value()
    gp = CM._prior_grad(prof)
    gd = g - gp
    x = prof.get_x()
    lo, hi = prof.bounds()
    y_lo, y_hi = coords.bounds_y(lo, hi)

    def inf(a: Any) -> float:
        return float(np.max(np.abs(a)))

    return dict(
        total=total, data=data, prior=prior, total_minus_parts=total - (data + prior),
        grad=dict(
            data_inf_natural=inf(gd), data_inf_scaled=inf(coords.grad_y(gd)),
            prior_inf_natural=inf(gp), prior_inf_scaled=inf(coords.grad_y(gp)),
            total_inf_natural=inf(g), total_inf_scaled=inf(coords.grad_y(g)),
            total_pg_inf_natural=inf(PR.projected_grad(x, g, lo, hi)),
            total_pg_inf_scaled=inf(PR.projected_grad(coords.to_y(x), coords.grad_y(g), y_lo,
                                                      y_hi)),
        ),
    )  # fmt: skip


def _db(fit: Any) -> Any:
    """Mic-mean expected spectrum on the band, dB, float64."""
    import numpy as np

    band = np.asarray(fit.groups.band_idx)
    return 10.0 * np.log10(fit.expected_mic_mean().detach().cpu().numpy()[:, band])


def _held(prof: Any) -> dict[str, Any]:
    return {k: t.detach().clone() for k, t in prof.model.params.items() if k not in FREE}


def _same_held(prof: Any, held: dict[str, Any]) -> bool:
    import torch

    now = _held(prof)
    return now.keys() == held.keys() and all(torch.equal(now[k], held[k]) for k in held)


def _per_mic(case: Any, band: Any) -> dict[str, Any]:
    """How far the matched field is from a mic-mean field (dB over band cells)."""
    import torch

    p = case.batch.power[..., torch.as_tensor(band, device=case.batch.power.device)]
    d = 10.0 * torch.log10(p / p.mean(dim=0, keepdim=True))
    return dict(max_abs_db=float(d.abs().max()), rms_db=float(d.pow(2).mean().sqrt()),
                rule="10 log10(Lambda_m / mean_m Lambda) over mics, frames and band bins")  # fmt: skip


def _recovery_short(rc: dict[str, Any]) -> dict[str, Any]:
    return dict(levels_visible=rc["levels"]["visible"],
                levels_per_rotor_rms_db=rc["levels"]["per_rotor_rms_db"],
                motor=None if rc["motor"] is None else rc["motor"]["all"],
                phase_visible_ln=rc["phase"]["visible"], false_caps=rc["phase"]["false_caps"],
                floor_in_band=rc["floor"]["in_band_stats"], shaft_log_err=rc["shaft"]["log_err"])  # fmt: skip


def _run_case(case: str, args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from experiments.likelihood_revision import coupled_metric as CM
    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import optim as OP
    from experiments.likelihood_revision import profiled as PR
    from experiments.likelihood_revision import recovery as R
    from experiments.likelihood_revision import twin as TW
    from experiments.likelihood_revision.objective import _relative_data_sha256

    out, device = Path(args.out), args.device
    torch.set_num_threads(int(args.threads))
    sd = BR._seed_dir(out, case, SEED)
    if sd.exists() and any(p.is_file() for p in sd.rglob("*")):
        raise SystemExit(f"{sd} already holds files; nothing is overwritten (use --out)")
    stamp = datetime.now(UTC).isoformat()
    src = BR._source(case, Path(args.profiled))
    rel = _relative_inputs(case, src, Path(args.relative), Path(args.diagonal))
    truth, row0, qsl = rel["truth"], rel["row"], rel["qsl"]
    pay = truth["payload"]
    written: list[Path] = []

    def write(path: Path, obj: Any) -> None:
        BR._write_json(path, obj)
        written.append(path)

    def save(path: Path, **arrays: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        written.append(path)

    spec = TW.TwinSpec("P", SEED, truth=truth["path"], truth_sha256=truth["payload_sha256"])
    t0 = time.time()
    cc = D.build_case(case, "fit", device=device, twin=spec)
    ch = D.build_case(case, "heldout", device=device, twin=spec)
    for c in (cc, ch):
        if c.meta["twin"] != rel["twin"]:
            raise RuntimeError(f"{case}/{c.split}: case twin {c.meta['twin']} is not {rel['twin']}")
    build_s = time.time() - t0
    training = _check_training(cc, qsl)
    ref = PR.Profiled(cc, qsl, init=OP.restart_init(cc, ARM, 0), arm=ARM)
    x0 = ref.get_x()
    ref.set_x(x0)
    start = BR._check_start(ref, ref.value(), row0, same_score=True)
    coords, metric = _metric(ref, rel["metric"])
    deadline = float(row0["settings"]["deadline_s"])

    # the true working expectation on fit and held-out frames
    x_star, xrec = true_working_x(ref, pay)
    band = np.asarray(ref.fit.groups.band_idx)
    hp = PR.Profiled(ch, qsl, init=None, check_start=False, arm=ARM)
    hp.set_x(x_star)
    truth_db = dict(fit=_db(ref.fit), heldout=_db(hp.fit))
    freqs = np.asarray(cc.batch.grid.freqs_hz)[band]
    with np.load(rel["oracle_npz"]) as z:
        if not np.array_equal(z["freqs_hz"], freqs):
            raise ValueError("archived oracle has another frequency grid")
        plugin = {s: float(np.max(np.abs(truth_db[s] - z[f"{s}_plugin_db"]))) for s in truth_db}
        generating = {s: R.d_fn_db(truth_db[s], z[f"{s}_db"].astype(np.float64)) for s in truth_db}
    if not max(plugin.values()) <= BR.REPLAY_DB_ATOL:
        raise ValueError(f"x_* expectation misses the archived plug-in spectra: {plugin}")
    vis = np.asarray(rel["summary"]["visible_orders"]["fit"], dtype=np.int64)
    band_hz = cc.meta["band_hz"]
    ref.fit.record = {}
    rc_star = R.recovery_errors(ref.fit.payload(), pay, vis, band_hz,
                                ln_s2_natural=ref.natural()["ln_sigma2_phase"].tolist())  # fmt: skip

    # the matched case: training power replaced by Lambda(x_*), per mic/frame/bin
    mc, obs = CM.matched_observation(ref)
    per_mic = _per_mic(mc, band)
    tp = PR.Profiled(mc, qsl, init=None, check_start=False, arm=ARM)
    tp.set_x(x_star)
    if not CM._same_constants(ref, tp):
        raise RuntimeError("the matched case's model differs from the reference at x_*")
    held = _held(tp)
    star = objective_parts(tp, coords)
    if not star["grad"]["data_inf_scaled"] <= DATA_GRAD_TOL:
        raise RuntimeError(f"data gradient at x_* {star['grad']['data_inf_scaled']:.3g} > "
                           f"{DATA_GRAD_TOL} (scaled): the matched field is not matched")  # fmt: skip
    tol = DATA_DELTA_RTOL * max(1.0, abs(star["data"]))
    # every gate passed: the first file of this run
    write(sd / "sources.json", dict(
        case=case, seed=SEED, timestamp_utc=stamp, git=LF._git(), argv=list(sys.argv),
        files=rel["files"], relative_receipt_sha256=rel["receipt_sha256"],
        source_payload_sha256=src["payload_sha256"], truth_payload_sha256=truth["payload_sha256"],
        **LF._device_info(device),
    ))  # fmt: skip
    save(
        sd / "truth" / "expected.npz",
        x_star=x_star,
        x_r0=x0,
        scale=coords.scale,
        fit_db=truth_db["fit"],
        heldout_db=truth_db["heldout"],
        freqs_hz=freqs,
    )

    starts, spectra = [], {}
    for name in STARTS:
        uid = UNIT.format(case=case, start=name)
        if name == "r0":
            prof = PR.Profiled(mc, qsl, init=OP.restart_init(mc, ARM, 0), check_start=False,
                               arm=ARM)  # fmt: skip
            if prof.raw_start_sha256 != row0["start"]["raw_start_sha256"] or not np.array_equal(
                prof.get_x(), x0
            ):
                raise RuntimeError(f"{uid}: not the stored relative r0 start")
            rule = "optim.restart_init(case, 'QSLrelpw', 0): the measured sampled-draw start"
        else:
            prof = tp
            rule = "x_* (known truth): a diagnostic control, not a deployable start"
        x_start = prof.get_x()
        dx = float(np.max(np.abs(coords.to_x(coords.to_y(x_start)) - x_start)))
        LF._reset_peak(device)
        rec = PR.run_lbfgsb(prof, coords, deadline_s=deadline)
        x, _ = rec.pop("x"), rec.pop("grad_natural")
        end = objective_parts(prof, coords)
        delta = {k: end[k] - star[k] for k in ("total", "data", "prior")}
        same_held = _same_held(prof, held)
        same_qsl = prof.fit.qsl == qsl
        if not (same_held and same_qsl):
            raise RuntimeError(f"{uid}: held constants {same_held}, weights {same_qsl}")
        prof.fit.record = dict({k: v for k, v in rec.items() if k != "trace"}, restart=name,
                               deadline_s=deadline)  # fmt: skip
        payload = prof.fit.payload()
        nat = prof.natural()
        hp.set_x(x, hierarchy=prof.hierarchy())
        with torch.no_grad():
            exact = bool(torch.equal(hp.model.s2P(), prof.model.s2P())) and all(
                torch.equal(hp.model.params[k], prof.model.params[k]) for k in REBUILT
            )
        if not exact:
            raise RuntimeError(f"{uid}: held-out model is not at the fit's natural values")
        spectra[name] = dict(fit=_db(prof.fit), heldout=_db(hp.fit))
        save(sd / "spectra" / f"{uid}.npz", x=x, **spectra[name])
        rc = R.recovery_errors(payload, pay, vis, band_hz,
                               ln_s2_natural=np.asarray(nat["ln_sigma2_phase"]).tolist())  # fmt: skip
        strict = BR._strict(rec)
        distance = {s: R.d_fn_db(spectra[name][s], truth_db[s]) for s in ("fit", "heldout")}
        unit = dict(
            uid=uid, case=case, arm=ARM, start=name, start_rule=rule, seed=SEED, twin=rel["twin"],
            observation="matched: I = Lambda(x_*) every mic/frame/bin (working nuisances)",
            raw_start_sha256=prof.raw_start_sha256, start_roundtrip_max_abs_dx=dx,
            **{k: v for k, v in rec.items() if k != "optimiser"},
            strict=strict,
            objectives=dict(x_star={k: star[k] for k in ("total", "data", "prior")},
                            end={k: end[k] for k in ("total", "data", "prior")},
                            delta_vs_x_star=delta, end_grad=end["grad"],
                            data_not_below_x_star=delta["data"] >= -tol, data_tolerance=tol),
            held_constants_identical=same_held, qsl_identical=same_qsl,
            digests=dict(source_payload_sha256=src["payload_sha256"],
                         truth_payload_sha256=truth["payload_sha256"],
                         scale_sha256=metric["scale_sha256"], weights_sha256=qsl["weights_sha256"],
                         x_star_sha256=xrec["x_sha256"], x_end_sha256=PR._sha(dict(x=x))),
            d_fn_vs_true_working_db=distance,
            recovery=rc,
            natural={k: np.asarray(v).tolist() for k, v in nat.items()},
            payload=payload, peak_gib=LF._peak_gib(device), **LF._device_info(device),
            git=LF._git(),
        )  # fmt: skip
        write(sd / "raw" / f"{uid}.json", LF._finite(unit))
        starts.append(dict(
            uid=uid, start=name, strict=strict, objectives=unit["objectives"],
            d_fn_vs_true_working_db=distance,
            recovery=_recovery_short(rc), cost=dict(evaluations=rec["evaluations"],
                                                    wall_s=rec["wall_s"]),
        ))  # fmt: skip
        print(f"{uid}: {rec['termination']} after {rec['iterations']} it, strict "
              f"{strict['converged']}, dJ total/data/prior {delta['total']:.4g}/"
              f"{delta['data']:.4g}/{delta['prior']:.4g}, D_fn held-out "
              f"{distance['heldout']:.4g} dB, false caps "
              f"{rc['phase']['false_caps']['orders']}", flush=True)  # fmt: skip

    unchanged = _relative_data_sha256(cc) == qsl["fit_data_sha256"]
    if not unchanged:
        raise RuntimeError("the live training observation changed during the run")
    a, b = STARTS
    relative_ref = [
        dict(uid=s["uid"], strict=s["strict"], truth=s["truth"],
             recovery=_recovery_short(s["recovery"]))
        for s in rel["summary"]["starts"]
    ]  # fmt: skip
    summ = dict(
        case=case, seed=SEED,
        scope="amendment 30: conditional control on the noiseless working expectation of the "
        "frozen seed-0 relative world; not a draw, not a calibration (no A2/A3)",
        inputs=dict(sources="sources.json", relative_receipt_sha256=rel["receipt_sha256"],
                    truth_uid=truth["uid"], truth_payload_sha256=truth["payload_sha256"]),
        training=training, start_replay=start, metric=metric,
        x_star=dict(xrec, recovery=_recovery_short(rc_star)),
        expectation=dict(
            plugin_archive_max_abs_db=plugin, plugin_atol_db=BR.REPLAY_DB_ATOL,
            d_fn_vs_generating_oracle_db=generating,
            per_mic=per_mic, observation=obs,
            rule="working: truth through the case's measured nuisances (the fitted model's "
            "scale); generating: the oracle's generating pedestal, geometry and channel "
            "response; the matched field is per microphone, not the mic mean",
        ),
        at_x_star=dict(star, data_grad_tol_scaled=DATA_GRAD_TOL, data_delta_rtol=DATA_DELTA_RTOL),
        visible_orders=dict(fit=vis.tolist(), source="relative summary (truth oracle, fit frames)"),
        starts=starts,
        between_starts=dict(
            a=UNIT.format(case=case, start=a), b=UNIT.format(case=case, start=b),
            d_fn_db={s: R.d_fn_db(spectra[a][s], spectra[b][s]) for s in ("fit", "heldout")},
            objective_diff={k: starts[1]["objectives"]["end"][k] - starts[0]["objectives"]["end"][k]
                            for k in ("total", "data", "prior")},
        ),
        relative_noisy_draw=relative_ref,
        live_observation_unchanged=unchanged,
        costs=dict(build_s=build_s, metric_evaluations=0, pilot_evaluations=0,
                   fits={s["uid"]: s["cost"] for s in starts}),
    )  # fmt: skip
    write(sd / "summary.json", LF._finite(summ))
    files = sorted(p for p in sd.rglob("*") if p.is_file())
    write(sd / "receipt.json", dict(
        case=case, seed=SEED, git=LF._git(), argv=list(sys.argv),
        outputs={str(p.relative_to(out)): BR._sha_file(p) for p in files},
        **LF._device_info(device),
    ))  # fmt: skip
    if args.push:
        LP._push(written)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--case", nargs="+", choices=BR.CASES, required=True)
    ap.add_argument("--relative", default=str(BR.RELATIVE_OUT), help="pinned relative run (read)")
    ap.add_argument("--diagonal", default=str(BR.OUT), help="derived truth files (read)")
    ap.add_argument("--profiled", default=str(BR.PROFILED), help="real source units (read)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--push", action="store_true", help="r2sync push each written file")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    out = Path(args.out)
    for other in (args.profiled, args.relative, args.diagonal, BR.OUT, BR.RELATIVE_OUT,
                  BR.MATCHED_OUT):  # fmt: skip
        BR._guard(out, Path(other))
    for case in args.case:
        _run_case(case, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
