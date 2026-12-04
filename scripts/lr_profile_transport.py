#!/usr/bin/env python
"""Amendment 24 (``docs/experiments/likelihood-revision.md``): do the disagreeing
November profile coordinates drive the measured sound? Two forward readouts on
the authenticated bounded ``QSLpw`` r0 pair; no optimisation, no gate redefined::

    python scripts/lr_profile_transport.py --device cpu --threads 8

Sources (both checked by file sha256 before anything else):
``<profiled>/raw/{nov18,nov22}__QSLpw__lbfgsb__r0.json`` and their
``<profiled>/spectra`` files; the targets' original held-out ``O0`` references
``<fits>/raw/<ref>.json`` / ``<fits>/spectra/<ref>.npz``.

* **A4 as registered.** ``lr_fit._a4_profile`` on the two stored units (original
  ``_visible`` over the fitted training order sums of each r0) must give the
  registered 91 orders, rms and ``fail``; that result is reported unchanged.
* **Replay.** Each endpoint is rebuilt on its fit and held-out frames from the
  stored reduced natural vector (:data:`profiled.REDUCED` order) with
  ``Profiled.set_x`` (phase variances through ``ell``: an active cap stays
  exactly at the cap, never re-encoded), the stored ``payload.qsl`` (frozen
  ``phi``) and the case's measured constants. Checked against the receipt:
  objective, ``sigma2_phi``, profiled hierarchy, bound hits, measured constants
  / floor / widths / pedestal / receiver, fit order sums, fit and held-out
  spectra, held-out V3 and order sums.
* **Own-order removal (check 1).** On the fit frames, for every aerodynamic
  order ``k`` its line power is set to zero across all rotors in the forward
  (linear power; the prior is not evaluated). Motor lines (also those at the
  same frequency), every other order, floor, static share, taper, shaft and
  receiver stay as fitted. Factorized: per frame chunk the native unclamped
  mic expectation ``U`` minus the order's own contribution (the native kernels
  on that order alone), clamped at ``MODEL_FLOOR`` as the forward does, mic
  mean, summed over the order's training line mask ``G_k``:
  ``drop_k = 10 log10(sum_total(G_k) / sum_minus_own(G_k))``. Direct check:
  the full forward with ``p_a[:, k-1] = -inf`` (exactly zero power) on a few
  orders. Clamped cells are counted before and after removal. On the 91 A4
  orders: orders with ``drop >= 3 dB`` on each flight and on both, the
  reference-speed ``pbar`` difference and its rms on that common subset
  (``unscored`` when empty) beside the original 91-order rms. Never an A4.
* **Level transfer (check 2).** Target ``T``, donor ``D``: ``p_rk(T) +=
  pbar_k(D) - pbar_k(T)`` (stored ``hierarchy.pbar_aero_db``) on the 91 A4
  orders and the aerodynamic family only; within-order contrasts, all other
  orders, motor lines, floor, shaft, phase pedestal, receiver and the target's
  speeds are the target's. The forward depends on ``p``, not on the hierarchy
  (kept at the target's). On the target's held-out frames: native vs
  counterfactual V3, V4 on the target's original ``O0`` visible orders, V4 on
  the common strong subset of check 1, ``D_fn`` between the two predictions and
  against the ``O0`` reference. Both directions.

Out (``--out``, default ``results/likelihood_revision/profile-transport``):
``summary.json``, ``summary.md`` and ``spectra/<target>__{native,from_<donor>}.npz``.

Use ``--partition-from results/likelihood_revision/profile-transport`` to
replay the authenticated analysis and swap the disjoint training-defined
groups separately. Writes ``profile-transport-partition`` by default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lr_fit as LF  # noqa: E402

ROOT = LF.ROOT
OUT = ROOT / "profile-transport"
SOURCE = ROOT / "profiled"
FITS = ROOT / "fits"
CASES = ("nov18", "nov22")
UID = "{case}__QSLpw__lbfgsb__r0"
#: The authenticated source files (sha256 of the raw unit JSON).
SOURCE_SHA256 = dict(
    nov18="41f7f226e59d17065859450a35a86ea1ffb0523bcb0ed22bd4c37f2abf161e1e",
    nov22="95f71e1891acf396577a30c71fd3c0712f129a5d9b7e3cb30a81d2d563874afd",
)
#: The targets' original held-out references (lowest-objective O0 over optimisers).
REFS = dict(nov18="nov18__O0__adam__r0", nov22="nov22__O0__lbfgs__r0")
#: The registered A4 visible-profile result on this pair.
A4_RMS_DB, A4_N_ORDERS, A4_RTOL = 6.686436626346282, 91, 1e-12
STRONG_DB = 3.0
#: Replay tolerances: objective / order sums (relative), measured constants
#: (|a - b| <= tol * max(1, |b|)), float32 dB spectra (absolute dB).
OBJ_RTOL = 1e-9
SUM_RTOL = 1e-9
CONST_TOL = 1e-8
SPEC_ATOL_DB = 1e-3


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    return _sha_bytes(p.read_bytes())


def _x(nat: dict[str, Any]) -> Any:
    """The reduced natural vector (float64, :data:`profiled.REDUCED` order)."""
    import numpy as np

    from experiments.likelihood_revision import profiled as PR

    return np.concatenate(
        [np.ravel(np.asarray(nat[n], dtype=np.float64)) for n, _, _ in PR.REDUCED]
    )


def _rel(a: Any, b: Any) -> float:
    import numpy as np

    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {y.shape}")
    if not x.size:
        return 0.0
    return float(np.max(np.abs(x - y) / np.maximum(np.abs(y), np.finfo(float).tiny)))


def compare_tree(a: Any, b: Any, path: str = "") -> dict[str, Any]:
    """Numeric leaves of ``a`` (replay) against ``b`` (stored): the largest
    ``|a - b| / max(1, |b|)``, string/bool leaves that differ, structural
    mismatches (missing keys, lengths)."""
    out: dict[str, Any] = dict(max_scaled=0.0, worst=None, strings=[], structure=[])

    def walk(x: Any, y: Any, p: str) -> None:
        if isinstance(y, dict):
            if not isinstance(x, dict) or set(x) != set(y):
                out["structure"].append(p)
                return
            for k in y:
                walk(x[k], y[k], f"{p}.{k}")
        elif isinstance(y, (list, tuple)):
            if not isinstance(x, (list, tuple)) or len(x) != len(y):
                out["structure"].append(p)
                return
            for i, (u, v) in enumerate(zip(x, y, strict=True)):
                walk(u, v, f"{p}[{i}]")
        elif isinstance(y, bool) or y is None or isinstance(y, str):
            if x != y:
                out["strings"].append(p)
        elif isinstance(y, (int, float)):
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                out["structure"].append(p)
                return
            if math.isnan(y) and math.isnan(x):
                return
            d = abs(float(x) - float(y)) / max(1.0, abs(float(y)))
            if not d <= out["max_scaled"]:
                out["max_scaled"], out["worst"] = d, p
        else:
            out["structure"].append(p)

    walk(a, b, path)
    return out


# ── check 1: own-order removal ───────────────────────────────────────────────


def own_order_removal(fit: Any, orders: Any = None) -> dict[str, Any]:
    """Per aerodynamic order ``k`` (default ``1..k_max``) on ``fit``'s frames:
    sums over its line mask ``G_k`` (frames x band bins; mic mean) of the native
    expectation (``total``), of the expectation with order ``k``'s line power
    zeroed across all rotors (``minus_own``), of that order's own contribution
    (``own``, before clamping) and of the floor part (``floor``); mask cells and
    cells at ``MODEL_FLOOR`` before/after removal (per microphone)."""
    import numpy as np
    import torch

    from experiments.likelihood_revision import groups as GR
    from experiments.likelihood_revision import objective as OB
    from experiments.noise_model import flight_v4 as FV
    from experiments.stochastic_fit.revised_phase import MODEL_FLOOR

    model, gm = fit.model, fit.groups
    k_max = int(model.data.k_max)
    ks = np.arange(1, k_max + 1) if orders is None else np.asarray(sorted(int(k) for k in orders))
    if ks.size and (ks.min() < 1 or ks.max() > k_max):
        raise ValueError(f"orders outside 1..{k_max}")
    kind = gm.group_kind[gm.cell_group]
    index = gm.group_index[gm.cell_group]
    dev = fit.device
    bt = torch.as_tensor(gm.band_idx, device=dev)
    keys = ("total", "minus_own", "own", "floor")
    acc = {k: np.zeros(ks.size) for k in keys}
    cnt = {k: np.zeros(ks.size, dtype=np.int64) for k in ("n_cells", "n_mic_cells", "clamped_native", "clamped_removed")}  # fmt: skip
    b = fit.case.batch
    n = int(b.power.shape[1])
    step = OB.CHUNK_BLOCKS * GR.BLOCK_FRAMES
    grid = model.grid
    tr = grid.transfer_power
    with torch.no_grad():
        v = model.values()
        pw = 2.0 * 10.0 ** (v["p_a"] / 10.0)
        ped = model.pedestal()
        for i in range(0, n, step):
            sl = slice(i, min(i + step, n))
            sub = fit._sub(sl)
            parts = model.components(sub.rate_work)
            lines = torch.einsum("mr,rnf->mnf", model.gain, parts["lines_r"])
            u = ((lines + parts["floor"] + parts["floor_s"]) * tr).index_select(-1, bt)
            fl = ((parts["floor"] + parts["floor_s"]) * tr).index_select(-1, bt)
            e = u.clamp_min(MODEL_FLOOR).mean(dim=0)
            rate = sub.rate_work.to(dtype=model.ref.dtype, device=model.ref.device)
            phase, speed = FV._phase_speed(grid, rate)
            sigma2 = FV._sigma2_frames(grid, speed, v["log_sigma_nu"], v["a_sigma"])
            kc, ic = kind[sl], index[sl]
            for j, k in enumerate(ks):
                m_np = (kc == GR.LINE) & (ic == k)
                if not m_np.any():
                    continue
                m = torch.as_tensor(m_np, device=dev)
                lag = FV._family_lag_sum(grid, phase, speed, model.k_a[k - 1 : k], pw[:, k - 1 : k],
                                         sigma2, model.v_unit, ped[k - 1 : k], v["alpha_a"],
                                         model.harmonic_chunk)  # fmt: skip
                own = torch.einsum("mr,rnf->mnf", model.gain, FV._lag_to_bins(grid, lag)) * tr
                own = own.index_select(-1, bt)
                rem = u - own
                acc["total"][j] += float(e[m].sum())
                acc["minus_own"][j] += float(rem.clamp_min(MODEL_FLOOR).mean(dim=0)[m].sum())
                acc["own"][j] += float(own.mean(dim=0)[m].sum())
                acc["floor"][j] += float(fl[m].sum())
                cnt["n_cells"][j] += int(m_np.sum())
                cnt["n_mic_cells"][j] += int(m_np.sum()) * int(u.shape[0])
                cnt["clamped_native"][j] += int((u < MODEL_FLOOR)[:, m].sum())
                cnt["clamped_removed"][j] += int((rem < MODEL_FLOOR)[:, m].sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        drop = np.where(
            cnt["n_cells"] > 0, 10.0 * np.log10(acc["total"] / acc["minus_own"]), np.nan
        )
    motor = set(np.asarray(model.data.motor_orders).tolist())
    return dict(orders=ks, drop_db=drop, motor_overlap=np.asarray([int(k) in motor for k in ks]),
                **acc, **cnt)  # fmt: skip


def direct_removal(fit: Any, k: int) -> dict[str, Any]:
    """Order ``k``'s training-mask sum of the FULL forward with ``p_a[:, k-1] =
    -inf`` (line power exactly zero for every rotor); the model is restored."""
    import torch

    p = fit.model.params["p_a"]
    keep = p.detach().clone()
    try:
        with torch.no_grad():
            p[:, k - 1] = -math.inf
            e = fit.expected_mic_mean()
        minus = float(LF._order_sums(fit, e)[0][k - 1])
    finally:
        with torch.no_grad():
            p.copy_(keep)
    if not torch.equal(p.detach(), keep):
        raise RuntimeError("p_a not restored after the direct removal")
    return dict(order=int(k), minus_own=minus)


# ── check 2: level transfer ──────────────────────────────────────────────────


def translate_levels(
    p_a_db: Any, pbar_target: Any, pbar_donor: Any, orders: Any
) -> tuple[Any, Any]:
    """``(p', shift)``: every rotor's level of order ``k`` in ``orders`` moved by
    ``shift_k = pbar_donor,k - pbar_target,k`` (dB); other orders untouched."""
    import numpy as np

    p = np.asarray(p_a_db, dtype=np.float64)
    pt, pd = np.asarray(pbar_target, dtype=np.float64), np.asarray(pbar_donor, dtype=np.float64)
    if pt.shape != (p.shape[1],) or pd.shape != pt.shape:
        raise ValueError(f"pbar shapes {pt.shape}/{pd.shape} for levels {p.shape}")
    idx = np.asarray(sorted(int(k) for k in orders), dtype=np.int64) - 1
    shift = np.zeros(p.shape[1])
    shift[idx] = pd[idx] - pt[idx]
    return p + shift[None, :], shift


def _with_levels(x: Any, nat: dict[str, Any], p_a: Any) -> Any:
    """``x`` with its ``p_a_db`` block replaced (everything else bitwise kept)."""
    import numpy as np

    from experiments.likelihood_revision import profiled as PR

    out, i = np.array(x, dtype=np.float64, copy=True), 0
    for name, _, _ in PR.REDUCED:
        size = int(np.asarray(nat[name]).size)
        if name == "p_a_db":
            out[i : i + size] = np.asarray(p_a, dtype=np.float64).ravel()
        i += size
    return out


def _v4(order_obs: Any, order_exp: Any, ks: Any) -> float | None:
    import numpy as np

    o, e = np.asarray(order_obs, dtype=np.float64), np.asarray(order_exp, dtype=np.float64)
    kk = np.asarray([k for k in ks if k <= o.size], dtype=np.int64) - 1
    return float(np.sqrt(np.mean((10.0 * np.log10(o[kk] / e[kk])) ** 2))) if kk.size else None


def _dfn(a: Any, b: Any) -> float:
    import numpy as np

    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"spectra shape mismatch {x.shape} vs {y.shape}")
    return float(np.sqrt(np.mean((x - y) ** 2)))


def _heldout_side(
    h: dict[str, Any], db: Any, ref: dict[str, Any], strong: Any, orders: Any
) -> dict[str, Any]:
    """One prediction's held-out readouts against the target's O0 reference."""
    import numpy as np

    o, e = np.asarray(h["order_obs"]), np.asarray(h["order_exp"])
    o0 = set(int(k) for k in ref["v4_orders"])
    v4 = _v4(o, e, ref["v4_orders"])
    return dict(
        v3=h["v3"],
        v4_o0_orders=v4,
        v4_strong_orders=_v4(o, e, [int(k) for k in strong if int(k) in o0]),
        d_v3_vs_o0=h["v3"] - ref["v3"],
        d_v4_vs_o0=None if v4 is None or ref["v4"] is None else v4 - ref["v4"],
        d_fn_vs_o0_db=_dfn(np.asarray(db).astype(np.float32), ref["heldout_db"]),
        order_err_db_a4=(10.0 * np.log10(o[orders - 1] / e[orders - 1])).tolist(),
        v1=h["v1"],
        v2=h["v2"],
    )


# ── replay ───────────────────────────────────────────────────────────────────


def _load_source(src: Path, case: str, expect_sha: str) -> tuple[dict[str, Any], dict[str, Any]]:
    from experiments.likelihood_revision import profiled as PR
    from experiments.likelihood_revision.twin import payload_sha256

    p = src / "raw" / f"{UID.format(case=case)}.json"
    blob = p.read_bytes()
    sha = _sha_bytes(blob)
    if sha != expect_sha:
        raise RuntimeError(f"{p}: sha256 {sha} is not the authenticated {expect_sha}")
    row = json.loads(blob)
    if not (row.get("converged") is True and row["arm"] == PR.ARM and row["optimiser"] == PR.OPTIMISER
            and int(row["restart"]) == 0 and row["case"] == case):  # fmt: skip
        raise RuntimeError(f"{p}: not a converged {case} QSLpw L-BFGS-B r0 receipt")
    sp = src / "spectra" / f"{row['uid']}.npz"
    x = _x(row["payload"]["profiled"]["natural"])
    return row, dict(
        uid=row["uid"],
        path=str(p),
        raw_sha256=sha,
        expected_sha256=expect_sha,
        payload_sha256=payload_sha256(row["payload"]),
        x_sha256=_sha_bytes(x.tobytes()),
        spectra_path=str(sp),
        spectra_sha256=_sha_file(sp),
        git=row.get("git"),
        device=row.get("device_name"),
        final_objective=row["final_objective"],
    )


def replay(row: dict[str, Any], src: Path, device: str) -> dict[str, Any]:
    """Rebuild one endpoint on its fit and held-out frames; check it against the
    receipt (raises on a mismatch). Returns the fits and the replay record."""
    import numpy as np
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import profiled as PR
    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import v4_priors as V4

    case, pay = str(row["case"]), row["payload"]
    nat, qsl = pay["profiled"]["natural"], pay["qsl"]
    x = _x(nat)
    t0 = time.time()
    cc = D.build_case(case, "fit", device=device)
    prof = PR.Profiled(cc, qsl, init=None, check_start=False)
    if prof.fit.qsl is None or prof.fit.qsl["phi"] != [float(v) for v in qsl["phi"]]:
        raise RuntimeError(f"{case}: the replayed fit does not carry the stored qsl phi")
    if prof.fit._factor(None, "mean") is not None:
        raise RuntimeError(f"{case}: a mean-power factor on a mean-centred arm")
    f = prof.value(x)
    nat_now = prof.natural()
    lo, hi = prof.bounds()
    names = prof.names()
    i, hits = 0, {}
    for name, size in names:
        if name in ("log_sigma_nu", "ln_sigma2_phase"):
            seg = x[i : i + size]
            hits[name] = dict(lower=int((seg <= lo[i : i + size]).sum()),
                              upper=int((seg >= hi[i : i + size]).sum()))  # fmt: skip
        i += size
    with torch.no_grad():
        s2 = prof.model.s2P().cpu().numpy()
        width = prof.model.width_phase().cpu().numpy()
    cap_idx = np.flatnonzero(np.asarray(nat["ln_sigma2_phase"]) >= PR.LN_S2P_CAP)
    # the replayed model's payload (no objective evaluation) against the stored one
    rp = FV.payload(prof.model, dict(objective=None, optimiser=None),
                    channel_gains=cc.gains, git=pay.get("git"))  # fmt: skip
    consts = {
        key: compare_tree(rp[key], pay[key], key)
        for key in ("params", "hierarchy", "measured", "priors")
    }
    consts["pool"] = compare_tree(
        {k: rp["pool"][k] for k in ("members", "k_max", "batch")},
        {k: pay["pool"][k] for k in ("members", "k_max", "batch")},
        "pool",
    )
    e_fit, fl_fit = prof.fit.expected_mic_mean(), prof.fit.floor_mic_mean()
    exp_k, fl_k = LF._order_sums(prof.fit, e_fit, fl_fit)
    fo = row["readouts"]["fit_orders"]
    with np.load(src / "spectra" / f"{row['uid']}.npz") as z:
        fit_db_stored, held_db_stored = np.asarray(z["fit_db"]), np.asarray(z["heldout_db"])
        freqs_stored = np.asarray(z["freqs_hz"])
    fit_db = LF._band_db(e_fit, prof.fit.groups.band_idx)
    build_fit_s = time.time() - t0
    t1 = time.time()
    ch = D.build_case(case, "heldout", device=device)
    fh = PR.Profiled(ch, qsl, init=None, check_start=False)
    fh.set_x(x, hierarchy=prof.hierarchy())
    with torch.no_grad():
        held_exact = bool(torch.equal(fh.model.s2P(), prof.model.s2P())) and all(
            torch.equal(fh.model.params[k], prof.model.params[k])
            for k in ("p_a", "pbar_a", "c_a", "p_m", "pbar_m", "c_m", "z", "log_sigma_nu")
        )
    ho, exp_b, f_band = LF._heldout_readouts(fh.fit, ch, "mean")
    held_db = 10.0 * np.log10(exp_b)
    hs = row["readouts"]["heldout"]
    rec: dict[str, Any] = dict(
        objective=f,
        objective_stored=float(row["final_objective"]),
        objective_rel_diff=abs(f - float(row["final_objective"]))
        / abs(float(row["final_objective"])),
        sigma2_phase_max_abs_diff=float(np.abs(s2 - np.asarray(nat["sigma2_phase"])).max()),
        hierarchy_max_abs_diff={
            k: float(np.abs(np.asarray(nat_now[k]) - np.asarray(nat[k], dtype=np.float64)).max())
            if np.asarray(nat[k]).size
            else 0.0
            for k in ("pbar_a", "c_a_full", "pbar_m", "c_m_full")
        },  # fmt: skip
        n_active_caps=int(cap_idx.size),
        active_caps_exact=bool(np.all(s2[cap_idx] == V4.PHASE_SIGMA2_MAX)),
        bound_hits=hits,
        bound_hits_stored=row["bound_hits"],
        held_width_max_abs_diff_hz=float(
            np.abs(width - np.asarray(pay["held_width"]["width_phase_hz"])).max()
        ),
        constants={
            k: dict(v, ok=v["max_scaled"] <= CONST_TOL and not v["structure"])
            for k, v in consts.items()
        },  # fmt: skip
        fit_order_exp_rel_diff=_rel(exp_k, fo["exp"]),
        fit_order_floor_rel_diff=_rel(fl_k, fo["floor"]),
        fit_db_max_abs_diff=float(np.abs(fit_db.astype(np.float64) - fit_db_stored).max()),
        heldout_rebuild_exact=held_exact,
        heldout_v3=ho["v3"],
        heldout_v3_stored=hs["v3"],
        heldout_order_exp_rel_diff=_rel(ho["order_exp"], hs["order_exp"]),
        heldout_order_obs_rel_diff=_rel(ho["order_obs"], hs["order_obs"]),
        heldout_db_max_abs_diff=float(np.abs(held_db - held_db_stored).max()),
        freqs_equal=bool(np.array_equal(f_band, freqs_stored)),
        tolerances=dict(
            objective_rel=OBJ_RTOL,
            sums_rel=SUM_RTOL,
            constants_scaled=CONST_TOL,
            spectra_db=SPEC_ATOL_DB,
        ),  # fmt: skip
        rule="Profiled.set_x(stored reduced natural vector) with the stored payload.qsl; "
        "held-out: a Profiled on the held-out case at the same x and the fit's hierarchy",
        timings=dict(build_fit_s=build_fit_s, heldout_s=time.time() - t1),
    )
    bad = [
        name
        for name, ok in (
            ("objective", rec["objective_rel_diff"] <= OBJ_RTOL),
            ("caps", rec["active_caps_exact"] and cap_idx.size == row["bound_hits"]["ln_sigma2_phase"]["upper"]),
            ("bound_hits", hits == row["bound_hits"]),
            ("sigma2", rec["sigma2_phase_max_abs_diff"] <= 1e-12),
            ("hierarchy", max(rec["hierarchy_max_abs_diff"].values()) <= 1e-9),
            ("width", rec["held_width_max_abs_diff_hz"] <= 1e-12),
            ("constants", all(v["ok"] for v in rec["constants"].values())),
            ("fit_orders", max(rec["fit_order_exp_rel_diff"], rec["fit_order_floor_rel_diff"]) <= SUM_RTOL),
            ("fit_db", rec["fit_db_max_abs_diff"] <= SPEC_ATOL_DB),
            ("heldout_exact", held_exact),
            ("heldout_v3", abs(ho["v3"] - hs["v3"]) <= 1e-9),
            ("heldout_orders", max(rec["heldout_order_exp_rel_diff"], rec["heldout_order_obs_rel_diff"]) <= SUM_RTOL),
            ("heldout_db", rec["heldout_db_max_abs_diff"] <= SPEC_ATOL_DB),
            ("freqs", rec["freqs_equal"]),
        )
        if not ok
    ]  # fmt: skip
    rec["failed"] = bad
    if bad:
        raise RuntimeError(f"{case}: replay does not match the receipt ({bad}): {LF._finite(rec)}")
    return dict(prof=prof, fh=fh, ch=ch, x=x, exp_k=exp_k, heldout=ho, held_db=held_db,
                held_power=exp_b, f_band=f_band, record=rec)  # fmt: skip


def _inputs(case: str) -> dict[str, Any]:
    from experiments.likelihood_revision import data as D

    files = D.inputs_manifest()["r2_files"]
    rec = D.CASE_SPECS[case].recording
    return {part: dict(rel=f"november/{rec}/{part}.npz", sha256=files[f"november/{rec}/{part}.npz"]["sha256"])
            for part in ("fit", "holdout")}  # fmt: skip


def _direct_orders(orders: Any, motor: Any) -> list[int]:
    """Lowest and highest A4 order and the first A4 order shared with a motor line."""
    ks = sorted(int(k) for k in orders)
    over = [k for k in ks if k in set(int(m) for m in motor)]
    return sorted({ks[0], ks[-1], *over[:1]})


PARTITION_OUT = ROOT / "profile-transport-partition"
PARTITION_RECEIPT_SHA = "1fcc4dbd0aa15a7ff2b1ad7f1650a23e503fb0538089fb63c279709b38cba134"
PARTITION_SPECTRA_SHA = {
    "nov18__native": "9e9f36cbf1618596678fe1b1e79beed1cd022024af23e0c6a5df4c50e684f48f",
    "nov18__from_nov22": "fa7229908d4733ca756ecdfe7b85fc9597b8239b426908ab35f44f21b32dde9f",
    "nov22__native": "df5b2c1a3566f8e6633ffb41fdda8a104390a0f43d55bdd221f76eb64044c51a",
    "nov22__from_nov18": "e8d23994de929d169506f9b04119720c97d81e3f47dc6c4ca4dcbcd03f1cf9b8",
}


def _partition(orders: list[int], drops: dict[str, Any]) -> dict[str, list[int]]:
    """Freeze the disjoint groups using only the original training removal drops."""
    import numpy as np

    ks = np.asarray(orders)
    db = np.asarray([drops[c] for c in CASES], dtype=np.float64)
    if db.shape != (len(CASES), ks.size) or not np.isfinite(db).all():
        raise RuntimeError("missing training drops for the A4 orders")
    weak = (db < STRONG_DB).all(axis=0)
    return dict(double_weak=ks[weak].tolist(), other=ks[~weak].tolist(), all=orders)


def _partition_power(
    heldout: Any,
    x: Any,
    hierarchy: dict[str, Any],
    nat: dict[str, Any],
    target_pbar: Any,
    donor_pbar: Any,
    sets: dict[str, list[int]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run each disjoint subset and their union through the same native model."""
    power, shifts = {}, {}
    try:
        for label, orders in sets.items():
            p, shifts[label] = translate_levels(nat["p_a_db"], target_pbar, donor_pbar, orders)
            heldout.set_x(_with_levels(x, nat, p), hierarchy=hierarchy)
            fit = heldout.fit
            power[label] = fit.expected_mic_mean().cpu().numpy()[:, fit.groups.band_idx]
    finally:
        heldout.set_x(x, hierarchy=hierarchy)
    return power, shifts


def _run_partition(
    args: argparse.Namespace,
    rows: dict[str, Any],
    sources: dict[str, Any],
    refs: dict[str, Any],
    a4: dict[str, Any],
    t_start: float,
) -> int:
    import numpy as np

    from experiments.likelihood_revision.groups import LINE

    archive = args.partition_from
    blob = (archive / "summary.json").read_bytes()
    sha = _sha_bytes(blob)
    if sha != PARTITION_RECEIPT_SHA:
        raise RuntimeError(f"{archive}: not the authenticated original transport receipt ({sha})")
    receipt = json.loads(blob)
    removal = receipt["removal"]["a4_orders"]
    if removal["orders"] != a4["orders"] or removal["threshold_db"] != STRONG_DB:
        raise RuntimeError("the archived training removal is not on the registered A4 orders")
    for c in CASES:
        for seen, archived, keys in (
            (sources[c], receipt["sources"][c], ("raw_sha256", "spectra_sha256", "x_sha256")),
            (
                refs[c],
                receipt["references"][c],
                ("uid", "raw_sha256", "spectra_sha256", "v4_orders"),
            ),
        ):
            if any(seen[k] != archived[k] for k in keys):
                raise RuntimeError(
                    f"{c}: source or O0 reference differs from the original transport"
                )
    sets = _partition(a4["orders"], removal["drop_db"])
    counts = {k: len(v) for k, v in sets.items()}
    d2 = np.square(removal["d_pbar_db"])
    weak_fraction = float(d2[np.isin(a4["orders"], sets["double_weak"])].sum() / d2.sum())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    note = (
        "The frozen training groups do not replace A4. Individually weak orders can still "
        "affect held-out sound indirectly through other frequency masks or collectively. "
        "Additivity refers to expected linear power, not dB or errors."
    )
    md = [
        "# November profile transport: training-defined partition",
        "",
        f"A4 unchanged: {a4['n_orders']} orders, {a4['rms_db']:.5f} dB RMS, {a4['check']}.",
        f"Double-weak accounts for {100 * weak_fraction:.4f}% of squared profile discrepancy.",
        "",
    ]
    for label, ks in sets.items():
        md.append(f"- {label} ({len(ks)}): {', '.join(map(str, ks))}")
    md += [
        "",
        "| Target ← donor | Shift | V3 | V4 (target O0) | ΔV3 | ΔV4 | D_fn vs native |",
        "|---|---|--:|--:|--:|--:|--:|",
    ]
    for tgt, don in (("nov18", "nov22"), ("nov22", "nov18")):
        r = replay(rows[tgt], args.source, args.device)
        p, shifts = _partition_power(
            r["fh"],
            r["x"],
            r["prof"].hierarchy(),
            rows[tgt]["payload"]["profiled"]["natural"],
            rows[tgt]["payload"]["hierarchy"]["pbar_aero_db"],
            rows[don]["payload"]["hierarchy"]["pbar_aero_db"],
            sets,
        )
        p = {"native": r["held_power"], **p}
        residual = p["double_weak"] + p["other"] - p["native"] - p["all"]
        additivity = dict(
            max_abs=float(np.abs(residual).max()),
            max_rel_to_all=float(np.max(np.abs(residual) / p["all"])),
            n_cells=int(residual.size),
            tolerance_rel=SUM_RTOL,
        )
        if not (
            all(e.dtype == np.float64 for e in p.values())
            and additivity["max_rel_to_all"] <= SUM_RTOL
        ):
            raise RuntimeError(f"{tgt}: pointwise linear-power additivity failed: {additivity}")
        fit = r["fh"].fit
        obs = r["ch"].batch.power.mean(dim=0).cpu().numpy()[:, fit.groups.band_idx]
        obs_orders = r["heldout"]["order_obs"]
        gm = fit.groups
        line = gm.group_kind[gm.cell_group] == LINE
        idx = gm.group_index[gm.cell_group[line]]
        original = receipt["transfer"][tgt]
        if not np.array_equal(shifts["all"], original["shift_db"]):
            raise RuntimeError(f"{tgt}: all-order shift differs from original transport")
        readouts: dict[str, dict[str, Any]] = {}
        for label, e in p.items():
            _, err = LF._third_octave_err(r["f_band"], obs, e)
            exp_orders = np.bincount(idx, weights=e[line], minlength=len(obs_orders) + 1)[1:]
            v3 = float(np.mean(np.abs(err)))
            v4 = _v4(obs_orders, exp_orders, refs[tgt]["v4_orders"])
            if v4 is None:
                raise RuntimeError(f"{tgt}: no held-out O0 orders to score")
            replay_db = 10.0 * np.log10(e)
            readouts[label] = dict(
                v3=v3, v4_o0_orders=v4, d_fn_vs_native_db=_dfn(replay_db, r["held_db"])
            )
            readouts[label].update(
                delta_v3_db=v3 - readouts["native"]["v3"],
                delta_v4_db=v4 - readouts["native"]["v4_o0_orders"],
            )
            if label in ("native", "all"):
                side = "native" if label == "native" else "counterfactual"
                path = archive / "spectra" / Path(original["spectra"][side]).name
                sp_sha = _sha_file(path)
                if sp_sha != PARTITION_SPECTRA_SHA[path.stem]:
                    raise RuntimeError(f"{path}: spectrum is not the original published artifact")
                with np.load(path) as z:
                    if not np.array_equal(z["freqs_hz"], r["f_band"]):
                        raise RuntimeError(f"{path}: frequency grid differs")
                    spec_error = (
                        float(np.abs(replay_db - z["heldout_db"]).max())
                        if replay_db.shape == z["heldout_db"].shape
                        else math.inf
                    )
                prior = original[side]
                checks: dict[str, Any] = dict(
                    spectra_sha256=sp_sha,
                    max_abs_spectra_db=spec_error,
                    v3_diff_db=v3 - prior["v3"],
                    v4_diff_db=v4 - prior["v4_o0_orders"],
                )
                if not (
                    spec_error <= SPEC_ATOL_DB
                    and max(abs(checks["v3_diff_db"]), abs(checks["v4_diff_db"])) <= SUM_RTOL
                ):
                    raise RuntimeError(f"{tgt}/{label}: original transport mismatch: {checks}")
                readouts[label]["original_transport_replay"] = checks
            m = readouts[label]
            md.append(
                f"| {tgt} ← {don} | {label} | {v3:.6f} | {v4:.6f} | "
                f"{m['delta_v3_db']:+.6f} | {m['delta_v4_db']:+.6f} | "
                f"{m['d_fn_vs_native_db']:.6f} |"
            )
        np.savez_compressed(out / f"{tgt}_power.npz", freqs_hz=r["f_band"], **p)
        results[tgt] = dict(
            target_uid=rows[tgt]["uid"],
            donor_uid=rows[don]["uid"],
            v4_orders=refs[tgt]["v4_orders"],
            replay=r["record"],
            shift_db={k: v.tolist() for k, v in shifts.items()},
            linear_power_additivity=additivity,
            readouts=readouts,
        )
        print(f"{tgt}: partition and original transport replay verified", flush=True)
    md += ["", note, "", "Full-precision power arrays and replay checks accompany this table."]
    summary = dict(
        git=LF._git(),
        device=args.device,
        original_receipt_sha256=sha,
        sources=sources,
        inputs={c: _inputs(c) for c in CASES},
        a4=a4,
        training_masks=receipt["masks"],
        order_sets=sets,
        counts=counts,
        threshold_db=STRONG_DB,
        fraction_squared_discrepancy_double_weak=weak_fraction,
        targets=results,
        note=note,
        wall_s=time.time() - t_start,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    return 0


def run(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from experiments.likelihood_revision import groups as GR

    torch.set_num_threads(int(args.threads))
    t_start = time.time()
    src, fits, out = Path(args.source), Path(args.fits), Path(args.out)
    expect = SOURCE_SHA256
    rows, sources = {}, {}
    for c in CASES:
        rows[c], sources[c] = _load_source(src, c, expect[c])
    a4 = LF._a4_profile(rows["nov18"], rows["nov22"])
    a4_ok = (a4["n_orders"] == args.a4_n and a4["check"] == "fail"
             and abs(a4["rms_db"] - args.a4_rms) <= A4_RTOL * args.a4_rms)  # fmt: skip
    if not a4_ok:
        raise RuntimeError(f"A4 on the sources is not the registered result: {a4}")
    orders = np.asarray(a4["orders"], dtype=np.int64)
    refs = {}
    for c in CASES:
        uid = args.refs[c]
        rp, sp = fits / "raw" / f"{uid}.json", fits / "spectra" / f"{uid}.npz"
        ref = json.loads(rp.read_text())
        if ref["case"] != c or ref["arm"] != "O0":
            raise RuntimeError(f"{rp}: not an O0 unit of {c}")
        rh = ref["readouts"]["heldout"]
        vis_o0 = LF._visible(
            rh["order_exp"], rh["order_floor"], int(ref["payload"]["pool"]["k_max"])
        )
        with np.load(sp) as z:
            ref_db = np.asarray(z["heldout_db"], dtype=np.float64)
        refs[c] = dict(uid=uid, raw_sha256=_sha_file(rp), spectra_sha256=_sha_file(sp),
                       v3=rh["v3"], v4=_v4(rh["order_obs"], rh["order_exp"], vis_o0),
                       v4_orders=vis_o0.tolist(), heldout_db=ref_db)  # fmt: skip

    if args.partition_from is not None:
        return _run_partition(args, rows, sources, refs, a4, t_start)

    # replay, visibility on the stored and replayed training sums, removal
    rep, removal, direct, masks = {}, {}, {}, {}
    for c in CASES:
        t0 = time.time()
        rep[c] = r = replay(rows[c], src, args.device)
        pay = rows[c]["payload"]
        k_max = int(pay["pool"]["k_max"])
        fo = rows[c]["readouts"]["fit_orders"]
        vis_stored = LF._visible(fo["exp"], fo["floor"], k_max)
        vis_replay = LF._visible(r["exp_k"], fo["floor"], k_max)
        fit = r["prof"].fit
        res = own_order_removal(fit)
        tot_rel = _rel(
            res["total"][res["n_cells"] > 0],
            np.asarray(r["exp_k"])[res["orders"][res["n_cells"] > 0] - 1],
        )
        if tot_rel > SUM_RTOL:
            raise RuntimeError(
                f"{c}: factorized totals differ from the native order sums (rel {tot_rel:.3g})"
            )
        dk = (
            _direct_orders(orders, pay["params"]["motor_orders"])
            if args.direct is None
            else args.direct
        )
        checks = []
        for k in dk:
            d = direct_removal(fit, k)
            j = int(np.flatnonzero(res["orders"] == k)[0])
            d.update(factorized=float(res["minus_own"][j]),
                     rel_diff=abs(d["minus_own"] - res["minus_own"][j]) / abs(d["minus_own"]),
                     motor_overlap=bool(res["motor_overlap"][j]))  # fmt: skip
            checks.append(d)
        if any(d["rel_diff"] > SUM_RTOL for d in checks):
            raise RuntimeError(f"{c}: direct removal differs from the factorized path: {checks}")
        gm = fit.groups
        kind = gm.group_kind[gm.cell_group].astype(np.int64)
        index = gm.group_index[gm.cell_group].astype(np.int64)
        masks[c] = dict(
            sha256=_sha_bytes(np.ascontiguousarray(kind).tobytes() + np.ascontiguousarray(index).tobytes()),
            shape=list(kind.shape),
            rule="sha256 of the int64 bytes of (kind, index) per training (frame, band bin) cell "
            "(groups.cell_kinds; LINE kind 0, index = order)",
        )  # fmt: skip
        removal[c] = res
        direct[c] = dict(orders=dk, checks=checks, tol_rel=SUM_RTOL, totals_vs_native_rel=tot_rel,
                         rule="full forward with p_a[:, k-1] = -inf (exactly zero line power), "
                         "lr_fit._order_sums on its mic-mean expectation")  # fmt: skip
        r["record"]["visible"] = dict(stored=vis_stored.tolist(), replay=vis_replay.tolist(),
                                      same=bool(np.array_equal(vis_stored, vis_replay)))  # fmt: skip
        r["record"]["timings"]["removal_s"] = time.time() - t0
        print(f"{c}: replay ok, removal of {res['orders'].size} orders, direct {dk}", flush=True)

    # check 1 on the registered 91 orders
    def at(c: str, key: str) -> Any:
        res = removal[c]
        pos = {int(k): j for j, k in enumerate(res["orders"])}
        return np.asarray([res[key][pos[int(k)]] for k in orders])

    pbar = {
        c: np.asarray(rows[c]["payload"]["hierarchy"]["pbar_aero_db"], dtype=np.float64)
        for c in CASES
    }
    d_pbar = pbar["nov22"][orders - 1] - pbar["nov18"][orders - 1]
    drops = {c: at(c, "drop_db") for c in CASES}
    ge3 = {c: drops[c] >= STRONG_DB for c in CASES}
    both = ge3["nov18"] & ge3["nov22"]
    strong = orders[both]
    rms91 = float(np.sqrt(np.mean(d_pbar**2)))
    if abs(rms91 - a4["rms_db"]) > A4_RTOL * a4["rms_db"]:
        raise RuntimeError(f"pbar difference rms {rms91} is not the A4 rms {a4['rms_db']}")
    clamped = {c: dict(native=int(at(c, "clamped_native").sum()), removed=int(at(c, "clamped_removed").sum()),
                       mic_cells=int(at(c, "n_mic_cells").sum())) for c in CASES}  # fmt: skip
    check1 = dict(
        orders=orders.tolist(),
        n_orders=int(orders.size),
        drop_db={c: drops[c].tolist() for c in CASES},
        own_share={c: (at(c, "own") / at(c, "total")).tolist() for c in CASES},
        floor_share={c: (at(c, "floor") / at(c, "total")).tolist() for c in CASES},
        motor_overlap=at("nov18", "motor_overlap").astype(bool).tolist(),
        pbar_db={c: pbar[c][orders - 1].tolist() for c in CASES},
        d_pbar_db=d_pbar.tolist(),
        n_ge3={c: int(ge3[c].sum()) for c in CASES},
        strong_orders=strong.tolist(),
        n_strong=int(strong.size),
        strong_rms_db=float(np.sqrt(np.mean(d_pbar[both] ** 2))) if strong.size else None,
        strong_status="scored"
        if strong.size
        else "unscored (no order drops >= 3 dB on both flights)",
        original_rms_db=rms91,
        clamped=clamped,
        threshold_db=STRONG_DB,
        note="diagnostic only: the registered 91-order A4 result is unchanged; this subset "
        "neither passes nor replaces A4",
    )

    # check 2: level transfer, both directions
    transfer = {}
    spec_dir = out / "spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)
    for tgt, don in (("nov18", "nov22"), ("nov22", "nov18")):
        t0 = time.time()
        r = rep[tgt]
        nat = rows[tgt]["payload"]["profiled"]["natural"]
        p_t = np.asarray(nat["p_a_db"], dtype=np.float64)
        p_cf, shift = translate_levels(p_t, pbar[tgt], pbar[don], orders)
        x_cf = _with_levels(r["x"], nat, p_cf)
        fh, ch = r["fh"], r["ch"]
        hier = r["prof"].hierarchy()
        fh.set_x(x_cf, hierarchy=hier)
        ho_cf, exp_cf, _ = LF._heldout_readouts(fh.fit, ch, "mean")
        fh.set_x(r["x"], hierarchy=hier)
        db_cf = 10.0 * np.log10(exp_cf)
        ho = r["heldout"]
        ref = refs[tgt]
        not_p = np.ones(r["x"].size, dtype=bool)
        not_p[: p_t.size] = False
        contrast = (p_cf - p_cf.mean(axis=0)) - (p_t - p_t.mean(axis=0))
        outside = np.setdiff1d(np.arange(1, p_t.shape[1] + 1), orders) - 1
        np.savez_compressed(spec_dir / f"{tgt}__native.npz", heldout_db=r["held_db"].astype(np.float32),
                            freqs_hz=r["f_band"])  # fmt: skip
        np.savez_compressed(spec_dir / f"{tgt}__from_{don}.npz", heldout_db=db_cf.astype(np.float32),
                            freqs_hz=r["f_band"])  # fmt: skip
        transfer[tgt] = dict(
            target_uid=sources[tgt]["uid"],
            donor_uid=sources[don]["uid"],
            target_x_sha256=sources[tgt]["x_sha256"],
            counterfactual_x_sha256=_sha_bytes(x_cf.tobytes()),
            shift_db=shift.tolist(),
            shift_orders=orders.tolist(),
            shift_rule="p_rk(target) += pbar_k(donor) - pbar_k(target) (stored hierarchy.pbar_aero_db, "
            "reference speed; the A4 orders only, aerodynamic family only)",
            receiver_gains_db=rows[tgt]["payload"]["pool"]["batch"]["channel_gains"]["gains_db"],
            checks=dict(
                contrast_max_abs_db=float(np.abs(contrast).max()),
                mean_shift_max_abs_err_db=float(np.abs((p_cf - p_t).mean(axis=0) - shift).max()),
                outside_orders_bitwise=bool(np.array_equal(p_cf[:, outside], p_t[:, outside])),
                other_coordinates_bitwise=bool(np.array_equal(x_cf[not_p], r["x"][not_p])),
                hierarchy="the target's (prior only; the forward reads p)",
            ),  # fmt: skip
            native=dict(
                _heldout_side(ho, r["held_db"], ref, strong, orders),
                label="native target endpoint (replayed)",
            ),
            counterfactual=dict(
                _heldout_side(ho_cf, db_cf, ref, strong, orders),
                label=f"counterfactual: {tgt} with {don}'s pbar on the A4 orders",
            ),
            d_fn_native_vs_counterfactual_db=_dfn(r["held_db"], db_cf),
            reference=dict({k: v for k, v in ref.items() if k != "heldout_db"}),
            spectra=dict(
                native=str(spec_dir / f"{tgt}__native.npz"),
                counterfactual=str(spec_dir / f"{tgt}__from_{don}.npz"),
            ),
            seconds=time.time() - t0,
        )
        print(f"transfer {don} -> {tgt}: V3 {ho['v3']:.4f} -> {ho_cf['v3']:.4f}", flush=True)

    summary = dict(
        amendment=24,
        script="scripts/lr_profile_transport.py",
        git=LF._git(),
        device=args.device,
        torch=torch.__version__,
        sources=sources,
        inputs={c: _inputs(c) for c in CASES},
        references={c: {k: v for k, v in refs[c].items() if k != "heldout_db"} for c in CASES},
        a4=dict(
            a4,
            expected_rms_db=args.a4_rms,
            expected_n_orders=args.a4_n,
            matches_registered=True,
            note="registered 91-order A4 result, unchanged",
        ),  # fmt: skip
        replay={c: rep[c]["record"] for c in CASES},
        masks=masks,
        removal=dict(
            rule="training frames, order k's line mask G_k (groups.cell_kinds), mic-mean expectation; "
            "minus_own: the forward with order k's aerodynamic line power zero on every rotor, "
            "motor lines and every other order, floor, static share, shaft, pedestal and receiver "
            "as fitted; clamp at MODEL_FLOOR per microphone as the forward",
            per_flight={
                c: {k: np.asarray(v).tolist() for k, v in removal[c].items()} for c in CASES
            },
            direct=direct,
            a4_orders=check1,
            group_kind_line=int(GR.LINE),
        ),
        transfer=transfer,
        limitations=[
            "forward readouts of two fixed endpoints; no optimisation or refit",
            "the >= 3 dB own-order subset is a diagnostic, not an A4 and not a replacement",
            "the transfer exchanges pbar levels only; it is not a jointly fitted rig model",
        ],
        wall_s=time.time() - t_start,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(LF._finite(summary), indent=1))
    (out / "summary.md").write_text(_md(summary))
    print(f"wrote {out}/summary.json and summary.md", flush=True)
    return 0


def _md(s: dict[str, Any]) -> str:
    f = LF._f
    c1 = s["removal"]["a4_orders"]
    a4 = s["a4"]
    lines = [
        "# Amendment 24: own-order removal and level transfer (bounded QSLpw r0, November)",
        "",
        f"Sources: {', '.join(f'`{v["uid"]}` ({v["raw_sha256"][:12]})' for v in s['sources'].values())}; "
        f"git `{s['git']}`, device {s['device']}. Replays match the receipts "
        f"(objective rel {', '.join(f(r['objective_rel_diff'], '.2g') for r in s['replay'].values())}).",
        "",
        f"A4 as registered (unchanged): {a4['n_orders']} orders, rms {a4['rms_db']:.5f} dB, {a4['check']}.",
        "",
        f"Own-order removal on the {c1['n_orders']} A4 orders (training masks): drop >= "
        f"{c1['threshold_db']:g} dB on nov18 {c1['n_ge3']['nov18']}, nov22 {c1['n_ge3']['nov22']}, "
        f"both {c1['n_strong']}. pbar difference rms on that subset: "
        f"{f(c1['strong_rms_db'], '.3f')} dB ({c1['strong_status']}); on all {c1['n_orders']}: "
        f"{c1['original_rms_db']:.3f} dB. Clamped mic cells native/removed: "
        + ", ".join(
            f"{c} {v['native']}/{v['removed']} of {v['mic_cells']}"
            for c, v in c1["clamped"].items()
        )
        + ".",
        "",
        "| order | motor | drop nov18 dB | drop nov22 dB | pbar22 - pbar18 dB |",
        "|--:|:-:|--:|--:|--:|",
    ]
    for i, k in enumerate(c1["orders"]):
        lines.append(
            f"| {k} | {'m' if c1['motor_overlap'][i] else ''} | {c1['drop_db']['nov18'][i]:.2f} | "
            f"{c1['drop_db']['nov22'][i]:.2f} | {c1['d_pbar_db'][i]:+.2f} |"
        )
    lines += [
        "",
        "Level transfer on the target's held-out frames (native = replayed endpoint; "
        "counterfactual = the donor's pbar on the A4 orders, everything else the target's):",
        "",
        "| target | donor | side | V3 dB | V4 O0 orders dB | V4 strong dB | dV3 vs O0 | dV4 vs O0 | D_fn vs O0 dB |",
        "|---|---|---|--:|--:|--:|--:|--:|--:|",
    ]
    for tgt, t in s["transfer"].items():
        don = t["donor_uid"].split("__")[0]
        for side in ("native", "counterfactual"):
            x = t[side]
            lines.append(
                f"| {tgt} | {don} | {side} | {f(x['v3'], '.4f')} | {f(x['v4_o0_orders'], '.4f')} | "
                f"{f(x['v4_strong_orders'], '.4f')} | {f(x['d_v3_vs_o0'], '+.4f')} | "
                f"{f(x['d_v4_vs_o0'], '+.4f')} | {f(x['d_fn_vs_o0_db'], '.4f')} |"
            )
        lines.append(
            f"| {tgt} | {don} | D_fn native vs counterfactual | {t['d_fn_native_vs_counterfactual_db']:.4f} | | | | | |"
        )
    lines += ["", "Limitations: " + "; ".join(s["limitations"]) + "."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--source", type=Path, default=SOURCE, help="bounded units (raw/, spectra/)")
    ap.add_argument("--fits", type=Path, default=FITS, help="original fits (raw/, spectra/)")
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--partition-from",
        type=Path,
        help="use the authenticated original profile-transport directory to freeze "
        "the training groups, then run the partitioned transfer",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--refs", type=json.loads, default=dict(REFS), help="JSON {case: O0 uid}")
    ap.add_argument("--a4-rms", type=float, default=A4_RMS_DB)
    ap.add_argument("--a4-n", type=int, default=A4_N_ORDERS)
    ap.add_argument("--direct", type=int, nargs="*", default=None, help="direct-removal orders")
    args = ap.parse_args(argv)
    args.out = args.out or (PARTITION_OUT if args.partition_from is not None else OUT)
    if args.partition_from is not None and args.out.resolve() in {
        OUT.resolve(),
        args.partition_from.resolve(),
    }:
        ap.error("partition output must not overwrite the original analysis")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
