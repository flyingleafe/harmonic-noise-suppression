"""Known-truth recovery of the bounded ``QSLpw`` procedure (amendment 23).

The SOURCE of a case is its real-data bounded ``QSLpw`` r0 unit
(``profiled/raw/<case>__QSLpw__lbfgsb__r0.json``, :data:`SOURCE_UNIT`): its
payload digest is pinned (:data:`SOURCE_PAYLOAD_SHA256`) and its own record
must pass the strict numerical gate (:func:`source_record`). The source is
only read.

The DERIVED TRUTH (:func:`derive_truth`) is a renderer payload, not a fit: the
source payload's renderer keys (:data:`RENDER_KEYS`) with every per-order phase
variance replaced by ``min(sigma2_phi,k, 2)`` and, on the changed orders,
``gamma_phi,k = W_phi,k (1 - e^-sigma2) / sigma2`` recomputed from the
UNCHANGED width. Line profiles, the absolute floor (``mean_db``, ``shape_z``,
``shape_sd_db``, exponents, static share), shaft, amplitude pedestal, rotor
metadata and channel response are copied bitwise. Every other top-level key
of the source payload (objective, optimiser record, profiled/flat coordinates,
QSL weights, hierarchy, priors, measurements, pool, ...) is dropped and listed
in ``derivation.dropped_keys``. A fitted variance at the cap ``3`` is
therefore a FALSE cap hit on this challenge (every true variance is <= 2).

The ORACLE (:func:`oracle_fit`, :func:`oracle_expectations`) is the expected
periodogram of the synthetic draw on the working scale of the benchmark:

* the forward (:class:`.objective.Fit` ``O1pw``: the same pinned laws and held
  widths as ``QSLpw``, no dispersion weights; the expectation does not depend
  on the score) at the derived truth with its floor transported to the case's
  measured coordinates (:func:`.twin.planted_payload`: the same absolute
  control values as the renderer);
* the GENERATING amplitude pedestal and rotor-microphone geometry of the truth
  (not the auxiliaries the case re-measured on its synthetic fit audio);
* per microphone the generating array response over the one the case divided
  its periodogram by: ``10^{(A_m(f) - A_hat_m(f))/10}`` (:func:`response_ratio`).
  The renderer applies ``A_m(f)`` to the whole channel; the case normalises by
  the training estimate ``A_hat_m(f)`` (re-measured on November supports, the
  committed asset on MD2, none on D3SET hover), so this ratio converts the
  truth to the scale of ``batch.power``.

The PLUG-IN reading (:func:`plugin_fit`) is the same truth through the case's
training-estimated nuisances (re-measured pedestal, geometry and channel
normalisation): it is what ``Fit.from_payload`` on the case would give and is
reported only to size the nuisance gap; it is not the truth.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.noise_model import v4_priors as V4

from . import objective as OB
from . import optim as OP
from . import profiled as PR
from . import twin as TW

__all__ = [
    "DERIVED_SCHEMA",
    "PHASE_S2_TRUE_MAX",
    "RENDER_KEYS",
    "SOURCE_PAYLOAD_SHA256",
    "SOURCE_UNIT",
    "am_comparison",
    "canonical_bytes",
    "check_derived",
    "d_fn_db",
    "derive_truth",
    "derived_uid",
    "oracle_expectations",
    "oracle_fit",
    "plugin_fit",
    "recovery_errors",
    "response_ratio",
    "source_record",
    "truth_ctrl_db",
]

SOURCE_UNIT = "{case}__QSLpw__lbfgsb__r0"
#: Pinned canonical-JSON sha256 of each source unit's ``payload`` (:func:`.twin.payload_sha256`).
SOURCE_PAYLOAD_SHA256 = dict(
    d3hover="c6b12b2ef38e335fbe8357a69a0a410bb4f8fb99cc3c4ed510962ea32c253283",
    md2="8795b6c631ba2b79403f3fcdbf32374cd75df56cc22d58a629aa71af06fd6f73",
    nov18="d1f378b10bd00c3a69621d882f5a7107559e9870219f318dc774f5355d57bb0a",
)
#: Largest true phase variance of the derived truth (amendment 23).
PHASE_S2_TRUE_MAX = 2.0
#: A fitted phase variance at or above this share of the cap counts as a cap hit
#: (``lr_fit._sense``'s S1 rule).
CAP_FRAC = 0.99
#: Terminations of the source fit accepted by the strict gate (stock L-BFGS-B
#: stopping tests; not an iteration, evaluation or time limit).
STRICT_TERMINATIONS = ("ftol", "gtol")
#: Source payload keys the renderer and the forward read; everything else is dropped.
RENDER_KEYS = ("schema", "kind", "rig", "mode", "n_rotors", "n_mics", "mics", "rotor_order",
               "blades", "pole_pairs", "motor_poles", "f_ref_rev_s", "sr", "band_hz",
               "front_end", "params")  # fmt: skip
DERIVED_SCHEMA = "likelihood-revision-derived-truth/1"
#: The forward arm the oracle is evaluated with: ``QSLpw``'s laws and widths, no weights.
ORACLE_ARM = "O1pw"
#: Unchanged-order consistency of the source's ``gamma_phi`` with its width (relative).
GAMMA_RTOL = 1e-9


def canonical_bytes(obj: Any) -> bytes:
    """Sorted-key, whitespace-free JSON (the :func:`.twin.payload_sha256` encoding)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def derived_uid(case: str) -> str:
    return f"{SOURCE_UNIT.format(case=case)}__s2phi-min2"


# ── source ──────────────────────────────────────────────────────────────────


def source_record(path: Path | str, case: str, expected_payload_sha256: str) -> dict[str, Any]:
    """The source unit at ``path`` with its raw-file and payload sha256 and the
    strict-gate record; raises listing every failed check (identity, pinned
    payload digest, termination, window convergence, movement, solver settings)."""
    path = Path(path)
    raw = path.read_bytes()
    row = json.loads(raw)
    uid = SOURCE_UNIT.format(case=case)
    pay_sha = TW.payload_sha256(row["payload"])
    cv = row.get("convergence") or {}
    mv = cv.get("movement_ok") or {}
    settings = row.get("settings") or {}
    solver = {k: settings.get(k) for k in PR.LBFGSB}
    checks = dict(
        uid=row.get("uid") == uid,
        case=row.get("case") == case,
        arm=row.get("arm") == PR.ARM and (row["payload"].get("arm") == PR.ARM),
        optimiser=row.get("optimiser") == PR.OPTIMISER,
        restart=row.get("restart") == 0,
        metric_kind=row.get("metric_kind", "diagonal") == "diagonal",
        payload_sha256=pay_sha == expected_payload_sha256,
        termination=row.get("termination") in STRICT_TERMINATIONS,
        converged=bool(row.get("converged")) and bool(cv.get("converged")),
        window_objective=cv.get("objective_rel_change") is not None
        and float(cv["objective_rel_change"]) < OP.CONV_RTOL,
        movement=bool(mv) and all(bool(v) for v in mv.values()),
        solver_settings=solver == dict(PR.LBFGSB),
    )
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"{path}: source checks failed: {bad} (payload sha256 {pay_sha[:12]}, "
                         f"termination {row.get('termination')!r})")  # fmt: skip
    return dict(
        row=row,
        path=str(path),
        raw_sha256=_sha(raw),
        payload_sha256=pay_sha,
        gate=dict(
            checks=checks,
            termination=row["termination"],
            iterations=row.get("iterations"),
            window=[cv.get("from_iteration"), cv.get("to_iteration")],
            objective_rel_change=cv.get("objective_rel_change"),
            pg_inf_natural=row.get("final_pg_inf_natural"),
            deadline_s=settings.get("deadline_s"),
            rule=f"termination in {STRICT_TERMINATIONS}, window converged with objective change "
            f"< {OP.CONV_RTOL} and every movement group within tolerance, stock L-BFGS-B "
            "settings (profiled.LBFGSB)",
        ),
    )


# ── derived truth ───────────────────────────────────────────────────────────


def derive_truth(src: dict[str, Any], cap: float = PHASE_S2_TRUE_MAX) -> dict[str, Any]:
    """The derived-truth record of :func:`source_record` ``src`` (module notes).
    ``src`` is not modified."""
    pay = src["row"]["payload"]
    missing = [k for k in RENDER_KEYS if k not in pay and k != "motor_poles"]
    if missing:
        raise ValueError(f"source payload lacks renderer keys {missing}")
    out = {k: copy.deepcopy(pay[k]) for k in RENDER_KEYS if k in pay}
    ped = out["params"]["pedestal"]
    s2 = np.asarray(ped["sigma2_phase"], dtype=np.float64)
    w = np.asarray(ped["width_phase_hz"], dtype=np.float64)
    g = np.asarray(ped["gamma_phase_hz"], dtype=np.float64)
    if not (s2.shape == w.shape == g.shape) or np.any(s2 <= 0.0):
        raise ValueError("source phase pedestal: unequal shapes or a non-positive variance")
    keep = s2 <= cap
    g_src_formula = w * (-np.expm1(-s2)) / s2
    rel = np.abs(g - g_src_formula) / np.maximum(np.abs(g_src_formula), 1e-300)
    if np.any(rel[keep] > GAMMA_RTOL):
        raise ValueError("source gamma_phase_hz is not W (1 - e^-s2) / s2 on unchanged orders")
    s2_new = np.where(keep, s2, cap)
    g_new = np.where(keep, g, w * (-np.expm1(-s2_new)) / s2_new)
    ped["sigma2_phase"] = [float(v) for v in s2_new]
    ped["gamma_phase_hz"] = [float(v) for v in g_new]
    src_desc = dict(ped.get("source") or {})
    src_desc["phase"] = (
        f"DERIVED TRUTH (amendment 23), not a fitted value: sigma2_phi,k = min(source "
        f"sigma2_phi,k, {cap:g}); gamma_phi,k = W_phi,k (1 - e^-sigma2) / sigma2 recomputed on "
        "the changed orders; W_phi,k unchanged (held bench median of the source arm)"
    )
    ped["source"] = src_desc
    changed = np.flatnonzero(~keep) + 1
    dropped = sorted(k for k in pay if k not in RENDER_KEYS)
    rec = dict(
        schema=DERIVED_SCHEMA,
        case=src["row"]["case"],
        uid=derived_uid(src["row"]["case"]),
        kind="derived renderer truth: NOT an observed fit",
        payload=out,
        payload_sha256=TW.payload_sha256(out),
        derivation=dict(
            source_unit=src["row"]["uid"],
            source_path=src["path"],
            source_raw_sha256=src["raw_sha256"],
            source_payload_sha256=src["payload_sha256"],
            source_gate=src["gate"],
            rule=f"sigma2_phi,k -> min(sigma2_phi,k, {cap:g}); gamma_phi,k = W (1 - e^-s2) / s2 "
            "on the changed orders; every other renderer field copied bitwise",
            cap=cap,
            changed_orders=changed.tolist(),
            source_sigma2_phase=s2.tolist(),
            source_gamma_phase_hz=g.tolist(),
            unchanged=[
                "params.profile_aero_db",
                "params.profile_motor_db",
                "params.motor_orders",
                "params.alpha_aero",
                "params.alpha_motor",
                "params.floor",
                "params.shaft",
                "params.pedestal.sigma2_amp",
                "params.pedestal.gamma_amp_hz",
                "params.pedestal.width_phase_hz",
                "params.mic_response",
                "params.wind",
                "rotor metadata (n_rotors, rotor_order, blades, pole_pairs, f_ref_rev_s)",
            ],
            dropped_keys=dropped,
            dropped_rule="fit-only metadata (objective, optimiser record, profiled/flat "
            "coordinates, QSL weights, hierarchy, priors, measurements, pool, git) is not part "
            "of the generating truth; the source is identified by its sha256",
        ),  # fmt: skip
    )
    return rec


def check_derived(src_pay: dict[str, Any], pay: dict[str, Any], cap: float) -> dict[str, Any]:
    """Invariants of a derived truth against its source payload: every renderer
    field except the phase variance/rate bitwise equal, ``W`` unchanged, variance
    ``min(source, cap)``, ``gamma`` compensating. Returns the per-check booleans."""
    sp, dp = src_pay["params"], pay["params"]
    sped, dped = sp["pedestal"], dp["pedestal"]
    s2s = np.asarray(sped["sigma2_phase"], dtype=np.float64)
    s2 = np.asarray(dped["sigma2_phase"], dtype=np.float64)
    w = np.asarray(dped["width_phase_hz"], dtype=np.float64)
    g = np.asarray(dped["gamma_phase_hz"], dtype=np.float64)
    same = {k: sp[k] == dp[k] for k in sp if k != "pedestal"}
    same.update({f"pedestal.{k}": sped[k] == dped[k]
                 for k in ("sigma2_amp", "gamma_amp_hz", "width_phase_hz")})  # fmt: skip
    same.update({k: src_pay[k] == pay[k] for k in RENDER_KEYS if k in src_pay and k != "params"})
    return dict(
        fields_unchanged=all(same.values()),
        changed_fields=sorted(k for k, ok in same.items() if not ok),
        variance_is_min=bool(np.array_equal(s2, np.minimum(s2s, cap))),
        variance_max=float(s2.max()),
        gamma_compensates=bool(
            np.allclose(g, w * (-np.expm1(-s2)) / s2, rtol=GAMMA_RTOL, atol=0.0)
        ),
    )


def truth_ctrl_db(pay: dict[str, Any]) -> np.ndarray:
    """The renderer's absolute floor control values ``mean_db + sigma_B (L z)``."""
    from data_processing.noise_model.v4 import FloorLaw

    law = FloorLaw.from_mapping(pay["params"]["floor"], band_lo_hz=float(pay["band_hz"][0]))
    return law.mean_db + law.ctrl_db()


# ── oracle ──────────────────────────────────────────────────────────────────


def _generating_response_db(pay: dict[str, Any], freqs: np.ndarray) -> np.ndarray:
    """``(M, F)`` the renderer's array response ``A_m(f)`` (zero without one)."""
    from data_processing.noise_model.params import array_response_db

    block = pay["params"]["mic_response"].get("array_response")
    m = int(pay["n_mics"])
    return np.zeros((m, freqs.size)) if block is None else array_response_db(block, freqs)


def _working_response_db(gains: Any, freqs: np.ndarray, m: int) -> np.ndarray:
    """``(M, F)`` what the case divided each channel's periodogram by (dB):
    :meth:`experiments.noise_model.model.ChannelGains.normalise`'s curve."""
    from data_processing.noise_model.params import array_response_db

    if gains is None:
        return np.zeros((m, freqs.size))
    block = gains.array_response()
    if block is not None:
        return array_response_db(block, freqs)
    g = np.asarray(gains.gains_db, dtype=np.float64).reshape(-1)
    return np.broadcast_to(g[:, None], (m, freqs.size)).copy()


def response_ratio(case: Any, pay: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """``(M, F)`` linear power ratio generating / working channel response on the
    case's bins, and its record (dB summaries per mic over the band)."""
    freqs = np.asarray(case.batch.grid.freqs_hz, dtype=np.float64)
    m = int(case.batch.n_mics)
    a = _generating_response_db(pay, freqs)
    a_hat = _working_response_db(case.gains, freqs, m)
    if a.shape != a_hat.shape:
        raise ValueError(f"generating response {a.shape} vs working {a_hat.shape}")
    d = a - a_hat
    band = np.asarray(case.batch.band.cpu())
    db = d[:, band]
    return 10.0 ** (d / 10.0), dict(
        generating="params.mic_response.array_response of the derived truth"
        if pay["params"]["mic_response"].get("array_response") is not None
        else "none (unit channels)",
        working="none" if case.gains is None else str(case.gains.source),
        band_max_abs_db_per_mic=np.abs(db).max(axis=1).tolist(),
        band_mean_db_per_mic=db.mean(axis=1).tolist(),
        rule="10^((A_m(f) - A_hat_m(f))/10): the renderer applies A_m, the case divides by A_hat_m",
    )


def _oracle_case(case: Any, pay: dict[str, Any]) -> Any:
    """``case`` with the generating amplitude pedestal and geometry (the model's
    held constants); frames, grid, floor measurement unchanged."""
    pr = pay["params"]
    ped = dict(case.data.pedestal)
    k = int(case.data.k_max)
    s2a = np.asarray(pr["pedestal"]["sigma2_amp"], dtype=np.float64)
    ga = np.asarray(pr["pedestal"]["gamma_amp_hz"], dtype=np.float64)
    if s2a.size != k or ga.size != k:
        raise ValueError(f"truth pedestal has {s2a.size} orders, the case {k}")
    ped.update(sigma2_amp=s2a, gamma_amp_hz=ga)
    geo = np.asarray(pr["mic_response"]["geometry_db"], dtype=np.float64)
    if geo.shape != np.shape(case.data.geometry_db):
        raise ValueError(f"truth geometry {geo.shape} vs case {np.shape(case.data.geometry_db)}")
    return replace(case, data=replace(case.data, pedestal=ped, geometry_db=geo))


def _forward_payload(pay: dict[str, Any], case: Any) -> dict[str, Any]:
    """The truth as the forward reads it on ``case``: the floor transported to the
    case's measured coordinates (:func:`.twin.planted_payload`, same absolute
    controls) plus a zero ``hierarchy`` (``pbar``/``c`` enter only the prior, never
    the expectation; :func:`experiments.noise_model.flight_v4.init_from_payload`
    requires the block)."""
    out = TW.planted_payload(pay, case)
    pr = out["params"]
    r = int(out["n_rotors"])
    out["hierarchy"] = dict(
        pbar_aero_db=[0.0] * len(pr["profile_aero_db"][0]),
        c_aero_db=[0.0] * r,
        pbar_motor_db=[0.0] * len(pr["motor_orders"]),
        c_motor_db=[0.0] * r,
    )
    return out


def _decoded_checks(fit: OB.Fit, pay: dict[str, Any], planted: dict[str, Any]) -> dict[str, Any]:
    pr = pay["params"]
    m = fit.model
    with torch.no_grad():
        v = m.values()
        got = dict(
            p_a=v["p_a"].cpu().numpy(),
            p_m=v["p_m"].cpu().numpy(),
            s2P=m.s2P().cpu().numpy(),
            W=m.width_phase().cpu().numpy(),
            log_sigma_nu=float(v["log_sigma_nu"]),
            ctrl_db=m.ctrl_db().cpu().numpy(),
        )
        laws = dict(alpha_a=float(v["alpha_a"]), alpha_m=float(v["alpha_m"]), b0=float(v["b0"]),
                    b1=float(v["b1"]), a_sigma=float(v["a_sigma"]), s=float(v["s"]))  # fmt: skip
    truth_laws = dict(alpha_a=float(pr["alpha_aero"]), alpha_m=float(pr["alpha_motor"]),
                      b0=float(pr["floor"]["b0"]), b1=float(pr["floor"]["b1"]),
                      a_sigma=float(pr["shaft"]["a_sigma"]),
                      s=float(pr["floor"]["static_rel"]))  # fmt: skip
    s2 = np.asarray(pr["pedestal"]["sigma2_phase"], dtype=np.float64)

    def mad(a: Any, b: Any) -> float:
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        return float(np.max(np.abs(a - b))) if a.size else 0.0

    return dict(
        p_a_max_abs_db=mad(got["p_a"], pr["profile_aero_db"]),
        p_m_max_abs_db=mad(got["p_m"], pr["profile_motor_db"]),
        s2p_max_rel=float(np.max(np.abs(got["s2P"] - s2) / s2)),
        width_max_abs_hz=mad(got["W"], pr["pedestal"]["width_phase_hz"]),
        log_sigma_nu_abs=abs(got["log_sigma_nu"] - math.log(float(pr["shaft"]["sigma_nu_rad_s"]))),
        ctrl_vs_renderer_max_abs_db=mad(got["ctrl_db"], truth_ctrl_db(pay)),
        ctrl_vs_planted_max_abs_db=mad(got["ctrl_db"], planted["params"]["floor"]["ctrl_db"]),
        laws_max_abs=max(abs(laws[k] - truth_laws[k]) for k in laws),
        laws=laws,
    )


#: Tolerances of the oracle's decoded values against the truth.
ORACLE_TOL = dict(p_a_max_abs_db=1e-9, p_m_max_abs_db=1e-9, s2p_max_rel=1e-6,
                  width_max_abs_hz=1e-9, log_sigma_nu_abs=1e-12, ctrl_vs_renderer_max_abs_db=1e-8,
                  laws_max_abs=1e-9)  # fmt: skip


def oracle_fit(case: Any, pay: dict[str, Any]) -> tuple[OB.Fit, dict[str, Any]]:
    """The forward at the derived truth ``pay`` on ``case`` with the generating
    pedestal and geometry (module notes); raises when a decoded value misses
    the truth (:data:`ORACLE_TOL`)."""
    oc = _oracle_case(case, pay)
    planted = _forward_payload(pay, oc)
    fit = OB.Fit.from_payload(oc, ORACLE_ARM, planted)
    chk = _decoded_checks(fit, pay, planted)
    bad = [k for k, tol in ORACLE_TOL.items() if not chk[k] <= tol]
    if bad:
        raise ValueError(f"oracle forward misses the truth: {bad} ({chk})")
    return fit, dict(arm=ORACLE_ARM, checks=chk, tolerances=dict(ORACLE_TOL),
                     floor_mean_db_case=float(case.measured.floor_mean_db),
                     floor_shape_sd_db_case=float(case.measured.floor_shape_sd_db))  # fmt: skip


def plugin_fit(case: Any, pay: dict[str, Any]) -> OB.Fit:
    """The truth through the case's TRAINING-ESTIMATED nuisances (re-measured
    pedestal, case geometry; no response ratio): a nuisance-gap readout, not the truth."""
    return OB.Fit.from_payload(case, ORACLE_ARM, _forward_payload(pay, case))


def oracle_expectations(fit: OB.Fit, ratio: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """``(expected, floor)`` mic-mean ``(n_c, F)`` of ``fit``'s forward with each
    microphone scaled by ``ratio (M, F)`` (``None``: no scaling)."""
    r = None if ratio is None else torch.as_tensor(ratio, dtype=torch.float64, device=fit.device)
    model = fit.model
    exp, flo = [], []
    with torch.no_grad():
        for sl in fit._chunks():
            sub = fit._sub(sl)
            assert sub.rate_work is not None
            lam = model.forward(sub)  # (M, n, F)
            parts = model.components(sub.rate_work)
            fl = ((parts["floor"] + parts["floor_s"]) * model.grid.transfer_power)[None]
            if r is not None:
                lam, fl = lam * r[:, None, :], fl * r[:, None, :]
            else:
                fl = fl.expand(lam.shape)
            exp.append(lam.mean(dim=0))
            flo.append(fl.mean(dim=0))
    return torch.cat(exp).cpu().numpy(), torch.cat(flo).cpu().numpy()


def d_fn_db(a_db: np.ndarray, b_db: np.ndarray) -> float:
    """rms over frames and band bins of the dB difference (``lr_fit._dfn``)."""
    a, b = np.asarray(a_db, dtype=np.float64), np.asarray(b_db, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"spectra shapes differ: {a.shape} vs {b.shape}")
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ── readouts against the truth ──────────────────────────────────────────────


def am_comparison(case: Any, pay: dict[str, Any]) -> dict[str, Any]:
    """The amplitude pedestal the case holds (re-measured on its synthetic fit
    audio, or the builder's committed asset) against the generating one."""
    ped = pay["params"]["pedestal"]
    out: dict[str, Any] = dict(source=str(case.data.wander_path))
    for key in ("sigma2_amp", "gamma_amp_hz"):
        gen = np.asarray(ped[key], dtype=np.float64)
        held = np.asarray(case.data.pedestal[key], dtype=np.float64)
        lr = np.log(held / gen)
        out[key] = dict(generating=gen.tolist(), case=held.tolist(),
                        identical=bool(np.array_equal(gen, held)),
                        log_ratio_median_abs=float(np.median(np.abs(lr))),
                        log_ratio_max_abs=float(np.max(np.abs(lr))))  # fmt: skip
    return out


def _stats(err: np.ndarray) -> dict[str, Any]:
    e = np.asarray(err, dtype=np.float64).ravel()
    if not e.size:
        return dict(n=0, median_abs=None, max_abs=None, rms=None, mean=None)
    return dict(n=int(e.size), median_abs=float(np.median(np.abs(e))),
                max_abs=float(np.max(np.abs(e))), rms=float(np.sqrt(np.mean(e**2))),
                mean=float(np.mean(e)))  # fmt: skip


def recovery_errors(
    fit_pay: dict[str, Any],
    truth: dict[str, Any],
    visible: np.ndarray,
    band_hz: list[float],
    *,
    ln_s2_natural: list[float] | None = None,
) -> dict[str, Any]:
    """Fitted payload against the derived truth: per-rotor aerodynamic line levels
    on the ``visible`` orders (1-based), motor levels, log phase variance and
    false cap hits, absolute floor controls in the band, log shaft size."""
    fp, tp = fit_pay["params"], truth["params"]
    vi = np.asarray(visible, dtype=np.int64) - 1
    pa_f = np.asarray(fp["profile_aero_db"], dtype=np.float64)
    pa_t = np.asarray(tp["profile_aero_db"], dtype=np.float64)
    dl = pa_f - pa_t
    levels = dict(
        orders=(vi + 1).tolist(),
        err_db=dl[:, vi].tolist(),
        visible=_stats(dl[:, vi]),
        per_rotor_rms_db=[float(np.sqrt(np.mean(r**2))) if r.size else None for r in dl[:, vi]],
        all_orders=_stats(dl),
        rule="fitted minus true p_a,rk (dB at f_ref; alpha_a held at 5.5 in both)",
    )
    mo = np.asarray(tp["motor_orders"], dtype=np.int64)
    motor = None
    if mo.size:
        pm_f = np.asarray(fp["profile_motor_db"], dtype=np.float64)
        pm_t = np.asarray(tp["profile_motor_db"], dtype=np.float64)
        motor = dict(orders=mo.tolist(), truth_db=pm_t.tolist(), err_db=(pm_f - pm_t).tolist(),
                     all=_stats(pm_f - pm_t))  # fmt: skip
    s2f = np.asarray(fp["pedestal"]["sigma2_phase"], dtype=np.float64)
    s2t = np.asarray(tp["pedestal"]["sigma2_phase"], dtype=np.float64)
    cap = float(V4.PHASE_SIGMA2_MAX)
    dln = np.log(s2f) - np.log(s2t)
    near = s2f >= CAP_FRAC * cap
    at_bound = (
        np.asarray(ln_s2_natural, dtype=np.float64) >= PR.LN_S2P_CAP
        if ln_s2_natural is not None
        else None
    )
    vis_set = set((vi + 1).tolist())
    phase = dict(
        truth_max=float(s2t.max()),
        visible=_stats(dln[vi]),
        err_ln_visible=dln[vi].tolist(),
        all_orders=_stats(dln),
        false_caps=dict(
            rule=f"fitted sigma2_phi >= {CAP_FRAC} x {cap:g} while every true value <= "
            f"{s2t.max():.3g}",
            orders=(np.flatnonzero(near) + 1).tolist(),
            n=int(near.sum()),
            visible_orders=[int(k) for k in np.flatnonzero(near) + 1 if int(k) in vis_set],
            at_bound_orders=None if at_bound is None else (np.flatnonzero(at_bound) + 1).tolist(),
            truth_at_those=s2t[near].tolist(),
        ),
    )
    ctrl_hz = np.asarray(tp["floor"]["ctrl_hz"], dtype=np.float64)
    ft = truth_ctrl_db(truth)
    ff = np.asarray(fp["floor"]["ctrl_db"], dtype=np.float64)
    inband = (ctrl_hz >= float(band_hz[0])) & (ctrl_hz <= float(band_hz[1]))
    floor = dict(
        ctrl_hz=ctrl_hz.tolist(),
        truth_db=ft.tolist(),
        err_db=(ff - ft).tolist(),
        in_band=inband.tolist(),
        in_band_stats=_stats((ff - ft)[inband]),
        rule="fitted absolute controls (mu_hat + sigma_B,hat L z_hat) minus the renderer's "
        "(mean_db + sigma_B L z); b-law and static share held equal, so speed-independent",
    )
    sf, st = float(fp["shaft"]["sigma_nu_rad_s"]), float(tp["shaft"]["sigma_nu_rad_s"])
    return dict(
        levels=levels,
        motor=motor,
        phase=phase,
        floor=floor,
        shaft=dict(
            truth_rad_s=st,
            fit_rad_s=sf,
            log_err=math.log(sf / st),
            a_sigma_fit=float(fp["shaft"]["a_sigma"]),
            a_sigma_truth=float(tp["shaft"]["a_sigma"]),
        ),  # fmt: skip
        held=dict(
            width="W_phi held at the bench median in the fit and equal in the truth: not recovered",
            laws="speed laws pinned in the fit at the truth's values: not recovered",
        ),  # fmt: skip
    )
