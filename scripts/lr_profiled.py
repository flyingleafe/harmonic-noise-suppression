#!/usr/bin/env python
"""Likelihood revision -- ``QSLpw`` by stock L-BFGS-B in the profiled, natural
representation (:mod:`experiments.likelihood_revision.profiled`): does a
standard bounded quasi-Newton solver reach the minimum of the SAME objective
from the ORIGINAL starts?

    python scripts/lr_profiled.py fit --case md2 nov18 d3hover --restarts 0 1 \\
        --device cuda --push

Per unit ``<case>__QSLpw__lbfgsb__r<k>``: the original arm's start
(:func:`optim.restart_init`, checked against the original arm's objective there
and, when present, the campaign unit's recorded ``start_objective``), the QSL
dispersion of the FIXED pilot ``<case>__O0p__lbfgs__r0`` (``--fits``), the
case's diagonal metric (once per case at the restart-0 start, cached in
``<out>/metric/<case>.json`` and reused by every restart), L-BFGS-B, the
payload and the readouts of ``lr_fit.py fit`` (held-out V1-V4 and the spectra
file for ``D_fn``; the held-out model is rebuilt from the exact natural values,
not by ``Fit.from_payload``, whose decoder moves a capped ``sigma2_phi`` to
0.99 cap). Writes ``<out>/raw/<uid>.json``, ``<out>/spectra/<uid>.npz``,
``<out>/metric/<case>.json``; ``--push`` publishes those files after every unit.
Never writes under the campaign's ``fits``.

``--metric matched`` (amendment 19, optional; the default is ``diagonal``):
the same target, starts and L-BFGS-B in the coupled, box-preserving
coordinates of :mod:`experiments.likelihood_revision.coupled_metric`, one
metric per case at the restart-0 start (``<out>/metric/<case>__matched.json``
record + ``.npz`` arrays, checked on reuse), units
``<case>__QSLpw__lbfgsb-matched__r<k>``, default ``--out`` ``profiled-matched``:

    python scripts/lr_profiled.py fit --metric matched --case CASE --restarts 0 1 \\
        --device cuda --push

``--arm O1pw`` (amendment 22; the default is ``QSLpw``): the same reduced
representation, starts, priors, held widths, diagonal metric rule and
L-BFGS-B under ``O1``'s counted Whittle score (every QSL level weight
``eta = 1``): no pilot is read (``--fits`` is unused), the metric is the
O1pw objective's own (``<out>/metric/<case>.json``), units
``<case>__O1pw__lbfgsb__r<k>``, default ``--out`` ``profiled-o1pw``; diagonal
metric only:

    python scripts/lr_profiled.py fit --arm O1pw --case CASE --restarts 0 \\
        --device cuda --push

``--arm QSLrelpw`` (amendment 26; diagonal metric only): QSL level weights
from one normalized training-start measurement, cached across starts in this
process and passed unchanged to held-out readouts. No fitted pilot is read or
optimized. Units ``<case>__QSLrelpw__lbfgsb__r<k>``, default output
``profiled-relative``. To screen r0 and conditionally promote r1 in one process,
use ``lr_profiled_cohort.py --arm QSLrelpw``.

``--arm QSLrelpwParity`` (amendment 33): the same normalized-start weights
with a separately held non-blade width and an independently built diagonal
metric. The r0 screen writes to ``profiled-relative-parity``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lr_fit as LF  # noqa: E402

from utils.gridrun import Unit, add_gridrun_args, gridrun_from_args  # noqa: E402

ROOT = LF.ROOT
RELATIVE_ARMS = ("QSLrelpw", "QSLrelpwParity")
ARMS = ("QSLpw", "O1pw", *RELATIVE_ARMS)
METRICS = ("diagonal", "matched")
#: The supported ``(arm, metric)`` targets: output directory and unit id.
OUTS = {
    ("QSLpw", "diagonal"): ROOT / "profiled",
    ("QSLpw", "matched"): ROOT / "profiled-matched",
    ("O1pw", "diagonal"): ROOT / "profiled-o1pw",
    ("QSLrelpw", "diagonal"): ROOT / "profiled-relative",
    ("QSLrelpwParity", "diagonal"): ROOT / "profiled-relative-parity",
}
UIDS = {
    ("QSLpw", "diagonal"): "{case}__QSLpw__lbfgsb__r{restart}",
    ("QSLpw", "matched"): "{case}__QSLpw__lbfgsb-matched__r{restart}",
    ("O1pw", "diagonal"): "{case}__O1pw__lbfgsb__r{restart}",
    ("QSLrelpw", "diagonal"): "{case}__QSLrelpw__lbfgsb__r{restart}",
    ("QSLrelpwParity", "diagonal"): "{case}__QSLrelpwParity__lbfgsb__r{restart}",
}
SCORES = dict(
    QSLpw="QSL: level weights eta = 1/phi per class from the fixed O0p L-BFGS r0 pilot",
    O1pw="counted Whittle (O1 kappa weights): every level weight eta = 1 structurally; no pilot",
    QSLrelpw="QSL: level weights from the normalized training-start measurement; no fitted pilot",
    QSLrelpwParity="QSL: same normalized-start level weights; blade/non-blade held widths",
)
#: Receipt keys of the per-case metric record (any matrix stays in the case's files).
RECEIPT_KEYS = dict(
    diagonal=("rule", "probes", "eps", "seed", "row_norm_clip", "evaluations", "seconds",
              "fingerprint", "x_ref_sha256", "interiorised", "n_clipped_low", "n_clipped_high",
              "per_name", "reused"),
    matched=("method", "rule", "eps", "evaluations", "seconds", "x_ref_sha256",
             "x_centre_sha256", "interiorised", "interiorised_max_shift", "free_names",
             "bounded_names", "check_max_normalised", "score_max_normalised", "h_raw_sha256",
             "arrays_sha256", "factor", "observation", "reused"),
)  # fmt: skip
PILOT = "{case}__O0p__lbfgs__r0"
ORIGINAL_UNIT = "{case}__QSLpw__lbfgs__r{restart}"
DEADLINE_MIN = 180.0
#: Relative tolerance of the start equivalence (reduced vs original arm, same values).
START_RTOL = 1e-10
RELATIVE_SOURCE_KEYS = (
    "weight_source", "weights_sha256", "training_forward_s", "pilot_optimizer_evaluations",
)  # fmt: skip
#: The solver memory of every default target (``profiled.LBFGSB["maxcor"]``); another
#: value is an optimizer-history control (amendment 27) on these targets only.
HISTORY_DEFAULT = 20
HISTORY_TARGETS = {("O1pw", "diagonal")}


@lru_cache(maxsize=4)
def _relative_qsl(case: str, device: str) -> dict[str, Any]:
    """Freeze the training-only record for this case and device in this process."""
    from experiments.likelihood_revision.objective import start_relative_qsl

    cc = LF._case(case, "fit", device)
    t0 = time.perf_counter()
    qsl = start_relative_qsl(cc)
    LF._sync(device)
    return dict(qsl, training_forward_s=time.perf_counter() - t0)


class MetricCacheMismatch(RuntimeError):
    """A cached per-case metric does not match this unit's restart-0 reference,
    pilot, arm or coordinates exactly (the unit fails; nothing is substituted)."""


class BaselineMismatch(RuntimeError):
    """A history-control unit's start or metric differs from its default-memory baseline."""


def _baseline(
    p: Mapping[str, Any], prof: Any, metric: dict[str, Any], arm: str, kind: str
) -> dict[str, Any] | None:
    """The default-memory unit of the same target, case and restart under
    ``baseline_root``: raw start, start objective, metric reference and
    fingerprint must match (else :class:`BaselineMismatch`); ``None`` without a root."""
    root = p.get("baseline_root")
    if not root:
        return None
    uid = UIDS[(arm, kind)].format(case=p["case"], restart=p["restart"])
    path = Path(root) / "raw" / f"{uid}.json"
    if not path.is_file():
        raise BaselineMismatch(f"no baseline unit {path}")
    row = json.loads(path.read_text())
    base_hist = row["settings"]["maxcor"]
    pairs = dict(
        identity=((row["case"], row["arm"], row["restart"], base_hist),
                  (p["case"], arm, p["restart"], HISTORY_DEFAULT)),
        raw_start_sha256=(row["start"]["raw_start_sha256"], prof.raw_start_sha256),
        metric_x_ref_sha256=(row["metric"]["x_ref_sha256"], metric["x_ref_sha256"]),
        metric_fingerprint=(row["metric"]["fingerprint"], metric["fingerprint"]),
    )  # fmt: skip
    bad = [f"{k}: baseline {a}, this {b}" for k, (a, b) in pairs.items() if a != b]
    rel = abs(prof.start_original - row["start_objective"]) / abs(row["start_objective"])
    if not rel <= START_RTOL:
        bad.append(f"start_objective: baseline {row['start_objective']!r}, "
                   f"this {prof.start_original!r} (rel {rel:.3g})")  # fmt: skip
    if bad:
        raise BaselineMismatch(f"{path}: " + "; ".join(bad))
    return dict(
        uid=uid,
        file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        history=base_hist,
        start_objective=row["start_objective"],
        start_objective_rel_diff=rel,
        final_objective=row["final_objective"],
        checked=sorted(pairs) + ["start_objective"],
        rule="same raw start, start objective (<= START_RTOL) and metric identity; "
        "only the solver memory differs",
    )


def _metric_files(case: str, kind: str, out: Path) -> tuple[Path, Path | None]:
    if kind == "diagonal":
        return out / "metric" / f"{case}.json", None
    return out / "metric" / f"{case}__matched.json", out / "metric" / f"{case}__matched.npz"


def _metric(
    case: str, cc: Any, qsl: dict[str, Any] | None, out: Path, kind: str, arm: str
) -> tuple[Any, dict[str, Any]]:
    """The case's solver coordinates (``kind`` diagonal or matched) for ``arm``:
    computed at the restart-0 (data-driven) start or read back from
    ``<out>/metric/`` after checking its arm, reference and pilot (QSLpw) or
    exact frozen weight and training data identities (normalized-start arms). Matched
    metrics also check case, coordinate names, array hashes and the factor.
    """
    import numpy as np

    from experiments.likelihood_revision import coupled_metric as CM
    from experiments.likelihood_revision import profiled as PR

    ref = PR.Profiled(cc, qsl, init=None, check_start=False, arm=arm)
    x_ref = ref.get_x()
    sha = PR._sha(dict(x=x_ref))
    provenance: dict[str, Any] = {}
    if arm in RELATIVE_ARMS:
        assert qsl is not None
        identity = {k: qsl[k] for k in ("weights_sha256", "fit_data_sha256")}
        provenance.update(identity, weight_source=qsl["weight_source"])
    else:
        identity = dict(pilot_payload_sha256=None if qsl is None else qsl["pilot_payload_sha256"])
        provenance.update(identity, pilot_unit=None if qsl is None else qsl["pilot_unit"])
    path, npz = _metric_files(case, kind, out)
    if path.is_file():
        # a cached metric is reused only on an exact match; a mismatch fails THIS unit
        # (gridrun's per-unit .err) naming the digest and both values, never a fallback
        rec = json.loads(path.read_text())
        # records written before amendment 22 carry no arm: QSLpw by construction
        if rec.get("arm", "QSLpw") != arm:
            raise MetricCacheMismatch(f"{path}: arm: cached {rec.get('arm')!r}, this {arm!r}")
        bad = [
            f"{key}: cached {rec.get(key)}, this {now}"
            for key, now in {"x_ref_sha256": sha, **identity}.items()
            if key not in rec or rec[key] != now
        ]
        if bad:
            raise MetricCacheMismatch(f"{path}: restart-0 reference differs: " + "; ".join(bad))
        if npz is None:
            scale = np.asarray(rec["scale"], dtype=np.float64)
            return PR.DiagonalCoordinates(scale), dict(rec, reused=True)
        if rec["case"] != case or [tuple(v) for v in rec["names"]] != ref.names():
            raise MetricCacheMismatch(f"{path}: case or coordinate names: cached {rec['case']} "
                                      f"{rec['names']}, this {case} {ref.names()}")  # fmt: skip
        lo, hi = ref.bounds()
        coords, rec, _ = CM.load_metric(path, npz, lo, hi)
        return coords, dict(rec, reused=True)
    prov = dict(case=case, arm=arm, reference=f"restart-0 data-driven {arm} start, profiled",
                git=LF._git(), **provenance)  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    if npz is None:
        scale, rec = PR.diag_metric(ref, x_ref)
        rec.update(prov)
        path.write_text(json.dumps(LF._finite(rec), indent=1))
        return PR.DiagonalCoordinates(scale), dict(rec, reused=False)
    assert qsl is not None
    coords, rec, arrays = CM.matched_metric(ref, x_ref, qsl)
    rec = CM.save_metric(path, npz, LF._finite(dict(rec, **prov)), arrays)
    return coords, dict(rec, reused=False)


def _original_unit(case: str, restart: int, fits: Path) -> dict[str, Any] | None:
    p = fits / "raw" / f"{ORIGINAL_UNIT.format(case=case, restart=restart)}.json"
    if not p.is_file():
        return None
    row = json.loads(p.read_text())
    return dict(uid=row["uid"], start_objective=row["start_objective"],
                final_objective=row["final_objective"], qsl_phi=row["payload"]["qsl"]["phi"])  # fmt: skip


def _readouts(prof: Any, ch: Any, fh: Any, uid: str, out: Path) -> dict[str, Any]:
    """``lr_fit._readouts`` with the held-out fit ``fh`` given (exact natural values)."""
    import numpy as np

    fit, cc = prof.fit, prof.case
    e_fit, fl_fit = fit.expected_mic_mean(), fit.floor_mic_mean()
    exp_k, fl_k = LF._order_sums(fit, e_fit, fl_fit)
    res: dict[str, Any] = dict(
        convention="mean",
        factor_one_cells=None,
        fit_orders=dict(exp=exp_k, floor=fl_k),
        floor_check=LF._floor_check(cc, fl_fit),
        min_rotor_rps=float(np.min(cc.frame_rps)),
        band_hz=cc.meta["band_hz"],
    )
    res["heldout"], exp_b, f_band = LF._heldout_readouts(fh.fit, ch, "mean")
    spec_dir = out / "spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        spec_dir / f"{uid}.npz",
        heldout_db=(10.0 * np.log10(exp_b)).astype(np.float32),
        fit_db=LF._band_db(e_fit, fit.groups.band_idx),
        freqs_hz=f_band,
    )
    return res


def _fit_worker(unit: Unit) -> dict[str, Any]:
    import numpy as np
    import torch

    from experiments.likelihood_revision import optim as OP
    from experiments.likelihood_revision import profiled as PR

    p = unit.params
    case, restart, device = str(p["case"]), int(p["restart"]), str(p["device"])
    kind, arm = str(p["metric"]), str(p["arm"])
    out = Path(p["out"])
    torch.set_num_threads(int(p["threads"]))
    t0 = time.time()
    cc = LF._case(case, "fit", device)
    build_s = time.time() - t0
    LF._reset_peak(device)
    qsl, qsl_source = None, None
    if arm == "QSLpw":
        qsl = LF._qsl_record(case, device, PILOT.format(case=case), str(p["fits"]))
        qsl_source = dict(
            pilot_unit=qsl["pilot_unit"],
            pilot_arm=qsl["pilot_arm"],
            pilot_payload_sha256=qsl["pilot_payload_sha256"],
            rule="fixed training O0p L-BFGS r0 of the case",
        )
    elif arm in RELATIVE_ARMS:
        qsl = _relative_qsl(case, device)
        qsl_source = {k: qsl[k] for k in RELATIVE_SOURCE_KEYS}
    init = OP.restart_init(cc, arm, restart)
    prof = PR.Profiled(cc, qsl, init=init, arm=arm)
    assert prof.start_original is not None
    x_start = prof.get_x()
    # the same natural values with the raw (unprofiled) hierarchy: the original objective
    prof.set_x(x_start, hierarchy=prof.raw_hierarchy)
    same = prof.value()
    rel = abs(same - prof.start_original) / abs(prof.start_original)
    if not rel <= START_RTOL:
        raise RuntimeError(f"{unit.uid}: reduced {same!r} vs original {prof.start_original!r} "
                           f"at the raw start (rel {rel:.3g})")  # fmt: skip
    resid_raw = prof.elimination_residual()
    prof.set_x(x_start)
    start_profiled = prof.value()
    resid_start = prof.elimination_residual()
    orig = _original_unit(case, restart, Path(p["fits"])) if arm == "QSLpw" else None
    t1 = time.time()
    coords, metric = _metric(case, cc, qsl, out, kind, arm)
    metric_s = time.time() - t1
    history = int(p["history"])
    if PR.LBFGSB["maxcor"] != HISTORY_DEFAULT:
        raise RuntimeError(f"solver default maxcor {PR.LBFGSB['maxcor']} != {HISTORY_DEFAULT}")
    baseline = _baseline(p, prof, metric, arm, kind)
    prof.set_x(x_start)
    deadline = 60.0 * float(p["deadline_min"])
    rec = PR.run_lbfgsb(prof, coords, deadline_s=deadline, maxcor=history)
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
        phase_variance="sigma2_phi = cap exp(ell - ln cap), ell bounded above at ln cap; "
        "prior ln sigma2 ~ N(PHASE_SIGMA2_LN) as the original (no Jacobian)",
        u_s2P="unused (NaN in the model); rebuild with profiled.Profiled.set_x, not "
        "Fit.from_payload",
    )
    ch = LF._case(case, "heldout", device)
    fh = PR.Profiled(ch, qsl, init=None, check_start=False, arm=arm)
    fh.set_x(x, hierarchy=prof.hierarchy())
    with torch.no_grad():
        exact = bool(torch.equal(fh.model.s2P(), prof.model.s2P())) and all(
            torch.equal(fh.model.params[k], prof.model.params[k])
            for k in ("p_a", "pbar_a", "c_a", "p_m", "pbar_m", "c_m", "z", "log_sigma_nu")
        )
    if not exact:
        raise RuntimeError(f"{unit.uid}: held-out model is not at the fit's natural values")
    if arm in RELATIVE_ARMS:
        assert prof.fit.qsl is not None and fh.fit.qsl is not None
        if any(fh.fit.qsl[k] != prof.fit.qsl[k]
               for k in ("weights_sha256", "classes", "phi", "eta")):  # fmt: skip
            raise RuntimeError(
                f"{unit.uid}: held-out weights differ from the frozen training weights"
            )
    t2 = time.time()
    readouts = _readouts(prof, ch, fh, unit.uid, out)
    hw = pay["held_width"]
    print(
        f"{unit.uid}: {rec['termination']} after {rec['iterations']} it / {rec['evaluations']} ev, "
        f"f {rec['final_objective']:.10g} (orig start {prof.start_original:.10g}), pg_inf "
        f"scaled {rec['final_pg_inf_scaled']:.3g} natural {rec['final_pg_inf_natural']:.3g}, "
        f"converged {rec['converged']}, {rec['wall_s']:.0f} s",
        flush=True,
    )
    return LF._finite(
        dict(
            uid=unit.uid,
            case=case,
            arm=arm,
            optimiser=_optimiser(history),
            metric_kind=kind,
            restart=restart,
            start_objective=prof.start_original,
            **{k: v for k, v in rec.items() if k != "optimiser"},
            start=dict(
                baseline=baseline,
                raw_start_sha256=prof.raw_start_sha256,
                rule=f"optim.restart_init(case, {arm!r}, restart): the original arm's start",
                original_arm_objective=prof.start_original,
                reduced_same_values_objective=same,
                reduced_same_values_rel_diff=rel,
                profiled_objective=start_profiled,
                original_unit=orig,
                original_unit_start_rel_diff=None
                if orig is None
                else abs(orig["start_objective"] - prof.start_original) / abs(prof.start_original),
                original_unit_same_phi=None
                if orig is None or qsl is None
                else orig["qsl_phi"] == qsl["phi"],
                solver_coordinates=start_coords,
            ),  # fmt: skip
            elimination=dict(
                raw_start=resid_raw,
                profiled_start=resid_start,
                final=resid_final,
                source=PR.HIERARCHY_SOURCE,
            ),  # fmt: skip
            metric=dict(
                {k: metric[k] for k in RECEIPT_KEYS[kind]},
                **({"weights_sha256": metric["weights_sha256"]} if arm in RELATIVE_ARMS else {}),
                file=str(_metric_files(case, kind, out)[0].relative_to(out)),
                wall_s_this_unit=metric_s,
            ),
            score=SCORES[arm],
            qsl_source=qsl_source,
            held_width=dict(
                width_phase_hz=hw["width_phase_hz"],
                n_orders=len(hw["width_phase_hz"]),
                unit="Hz",
                rule=hw["rule"],
                measured=False,
                **(
                    {k: hw[k] for k in ("template", "blades", "provenance")}
                    if arm == "QSLrelpwParity"
                    else {}
                ),
            ),  # fmt: skip
            heldout_rebuild="exact natural values (profiled.Profiled.set_x with the fit's "
            "hierarchy), checked equal",
            payload=pay,
            readouts=readouts,
            readout_s=time.time() - t2,
            build_s=build_s,
            peak_gib=peak,
            **LF._device_info(device),
            git=LF._git(),
        )
    )


def _push(paths: list[Path]) -> None:
    for path in paths:
        if path.is_file():
            r = subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(path)])
            if r.returncode:
                print(f"!! push {path} failed ({r.returncode})", flush=True)


def _target(args: argparse.Namespace) -> tuple[str, str]:
    key = (args.arm, args.metric)
    if key not in OUTS:
        raise SystemExit(f"--arm {args.arm} --metric {args.metric}: not a supported target "
                         f"({sorted(OUTS)})")  # fmt: skip
    history = args.history
    if history != HISTORY_DEFAULT:
        if key not in HISTORY_TARGETS:
            raise SystemExit(f"--history {history}: only {sorted(HISTORY_TARGETS)} "
                             f"(default {HISTORY_DEFAULT} elsewhere)")  # fmt: skip
        if not args.baseline_root:
            raise SystemExit("--history other than the default needs --baseline-root")
    return key


def _optimiser(history: int) -> str:
    """``lbfgsb`` at the default memory, ``lbfgsb-h<m>`` otherwise."""
    return "lbfgsb" if history == HISTORY_DEFAULT else f"lbfgsb-h{history}"


def _out(args: argparse.Namespace) -> Path:
    key, history = _target(args), args.history
    if args.out:
        return Path(args.out)
    d = OUTS[key]
    return d if history == HISTORY_DEFAULT else d.with_name(f"{d.name}-h{history}")


def _uid(args: argparse.Namespace, case: str, restart: int) -> str:
    uid = UIDS[_target(args)].format(case=case, restart=restart)
    return uid.replace("__lbfgsb__", f"__{_optimiser(args.history)}__")


def _units(args: argparse.Namespace) -> list[Unit]:
    out, fits = _out(args), Path(args.fits)
    history, baseline = args.history, args.baseline_root
    return [
        Unit(
            uid=_uid(args, c, r),
            params=dict(
                case=c,
                restart=r,
                arm=args.arm,
                metric=args.metric,
                device=args.device,
                threads=args.threads,
                deadline_min=args.deadline_min,
                out=str(out),
                fits=str(fits),
                history=history,
                baseline_root=baseline,
            ),
        )  # fmt: skip
        for c in args.case
        for r in args.restarts
    ]


def cmd_fit(args: argparse.Namespace) -> int:
    key = _target(args)
    out, fits = _out(args), Path(args.fits)
    if out.resolve() == fits.resolve():
        raise SystemExit("--out must not be the campaign fits directory")
    for other, d in OUTS.items():
        if (other != key or args.history != HISTORY_DEFAULT) and out.resolve() == d.resolve():
            raise SystemExit(f"--out is the {other[0]} {other[1]} metric's directory")
    if args.arm == "QSLpw":
        for c in args.case:
            if not (fits / "raw" / f"{PILOT.format(case=c)}.json").is_file():
                raise SystemExit(f"no pilot {fits}/raw/{PILOT.format(case=c)}.json")
    elif args.arm in RELATIVE_ARMS and args.jobs != 1:
        raise SystemExit(f"{args.arm} requires --jobs 1 to freeze one weight record per case")
    code = 0
    for u in _units(args):
        summary = (
            f"summary-{u.params['case']}.json" if args.arm in RELATIVE_ARMS else "summary.json"
        )
        res = gridrun_from_args(args, [u], _fit_worker, out, summary_name=summary,
                                summarize=lambda rows: dict(n_units=len(rows)))  # fmt: skip
        code = max(code, res.exit_code)
        if args.push:
            files = _metric_files(u.params["case"], args.metric, out)
            _push([out / "raw" / f"{u.uid}.json", out / "raw" / f"{u.uid}.err",
                   out / "spectra" / f"{u.uid}.npz", *(f for f in files if f is not None)])  # fmt: skip
    return code


def main(argv: list[str] | None = None) -> int:
    from experiments.likelihood_revision.data import CASES

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    fp = sub.add_parser("fit", help="units = case x restart (profiled L-BFGS-B)")
    fp.add_argument("--arm", choices=ARMS, default="QSLpw",
                    help="target: QSLpw (default, fitted pilot), O1pw (counted Whittle), "
                    "QSLrelpw (normalized training start), or QSLrelpwParity "
                    "(normalized training start, blade/non-blade widths)")  # fmt: skip
    fp.add_argument("--metric", choices=METRICS, default="diagonal",
                    help="solver coordinates: diagonal scale (default) or matched (amendment 19)")  # fmt: skip
    fp.add_argument("--case", nargs="+", choices=CASES, required=True)
    fp.add_argument("--restarts", nargs="+", type=int,
                    help="restart indices (default: 0 for the parity screen, otherwise 0 1)")  # fmt: skip
    fp.add_argument("--device", default="cuda")
    fp.add_argument("--threads", type=int, default=4)
    fp.add_argument("--deadline-min", type=float, default=DEADLINE_MIN)
    fp.add_argument("--history", type=int, default=HISTORY_DEFAULT,
                    help="L-BFGS-B memory (maxcor); a non-default value is an optimizer-history "
                    "control with its own uid/out (O1pw diagonal only)")  # fmt: skip
    fp.add_argument("--baseline-root", default=None,
                    help="with --history: root of the default-memory units whose raw start, "
                    "start objective and metric must match exactly")  # fmt: skip
    fp.add_argument("--fits", default=str(ROOT / "fits"),
                    help="QSLpw only: pilot / original units (read)")  # fmt: skip
    fp.add_argument("--out", default=None, help="target-specific directory below " + str(ROOT))
    fp.add_argument("--push", action="store_true", help="r2sync push each unit's files")
    add_gridrun_args(fp, jobs=1)
    args = ap.parse_args(argv)
    if args.restarts is None:
        args.restarts = [0] if args.arm == "QSLrelpwParity" else [0, 1]
    return dict(fit=cmd_fit)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
