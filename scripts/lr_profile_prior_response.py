#!/usr/bin/env python
"""Amendment 29 (``docs/experiments/likelihood-revision.md``): is the November A4
profile mismatch inherited from each flight's measured profile centre? Analytic
reducer on archived arrays; no forward, no fit, no held-out data::

    python scripts/lr_profile_prior_response.py

Inputs: the authenticated ``QSLpw`` r0 pair (:func:`lr_profile_transport._load_source`),
their amendment-25 fine curvature (``<curvature>/{raw,arrays}/<uid>``) and the
pinned amendment-24 receipt (91 A4 order ids, training removal drops).

Per flight, ``R`` rotors, centre sd ``a``, line sd ``l``, ``E`` one at every
rotor's ``p_a[r, k]`` coordinate, ``_F`` the free face of the curvature::

    D = l^2 + R a^2,  w = l^2 / D,  L = (a^2 / D) E^T
    pbar = w mu + L x                       (checked against the stored pbar)
    S = dpbar/dmu = w I + L_F Hinv E_F / D  (nuisance, face, weights held)
    C = L_F V L_F^T                         (covariance given mu; V = Hinv J Hinv)

On all common orders, ``d = pbar_22 - pbar_18``, ``dmu = mu_22 - mu_18``,
``d_mid = d - (S_18 + S_22) dmu / 2`` (both centres at their midpoint), ``se =
sqrt(diag(C_18 + C_22))`` (independent flights); then the 91 A4 ids and the
amendment-24 groups. ``C_18 + C_22`` has rank at most ``B_18 + B_22 - 2``: no
joint test, 3 SE descriptive. Registered trigger for an exact midpoint-centre
refit: ``sum d_mid^2 <= 0.5 sum d^2`` on the 91 orders (not an acceptance rule).

Out: ``results/likelihood_revision/profile-prior-response/summary.{json,md}``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lr_fit as LF  # noqa: E402
import lr_profile_transport as LPT  # noqa: E402

OUT = LF.ROOT / "profile-prior-response"
CURVATURE = LF.ROOT / "profiled-curvature-fine"
PBAR_TOL = 1e-9  # |w mu + L x - pbar_stored| / max(1, |pbar|)
V_RTOL = 1e-10  # stored V against Hinv J Hinv, relative to max |V|
SE_MULT = 3.0
TRIGGER_FRACTION = 0.5
GROUPS = ("both_strong", "one_sided", "double_weak")


def replicator(n: int, rotors: int, orders: int) -> np.ndarray:
    """``E`` ``(n, K)`` for a leading ``(R, K)`` level block raveled in C order."""
    e = np.zeros((n, orders))
    e[np.arange(rotors * orders), np.tile(np.arange(orders), rotors)] = 1.0
    return e


def local_profile(
    mu: np.ndarray,
    x: np.ndarray,
    e: np.ndarray,
    free: np.ndarray,
    hinv: np.ndarray,
    v: np.ndarray,
    sd_centre: float,
    sd_line: float,
) -> dict[str, Any]:
    """Profiled ``pbar``, ``S[out, in] = dpbar/dmu``, ``C = L_F V L_F^T`` and the
    free step per unit centre change ``Hinv E_F / D`` (columns per order)."""
    rotors = int(e[:, 0].sum())
    denom = sd_line**2 + rotors * sd_centre**2
    w = sd_line**2 / denom
    lift = (sd_centre**2 / denom) * e.T
    lift_f, step = lift[:, free], hinv @ e[free] / denom
    return dict(
        pbar=w * mu + lift @ x,
        s=w * np.eye(e.shape[1]) + lift_f @ step,
        cov=lift_f @ v @ lift_f.T,
        step=step,
        w=w,
        denom=denom,
    )


def midpoint(d: np.ndarray, s18: np.ndarray, s22: np.ndarray, dmu: np.ndarray) -> np.ndarray:
    return d - (s18 + s22) @ dmu / 2.0


def face_check(arr: dict[str, np.ndarray], dx: np.ndarray, owner: np.ndarray) -> dict[str, Any]:
    """The LOCAL step ``dx`` (free coordinates) against its face: free coordinates
    leaving ``[lo, hi]``, active bounds whose multiplier ``g + H_AF dx`` flips
    sign (``E_A = 0``: no level coordinate is active)."""
    x, lo, hi, g, free = arr["x"], arr["lo"], arr["hi"], arr["g"], arr["free"]
    act = ~free
    leaving = (x[free] + dx < lo[free]) | (x[free] + dx > hi[free])
    lower = x[act] == lo[act]
    g_new = g[act] + 0.5 * (arr["H"] + arr["H"].T)[np.ix_(act, free)] @ dx
    lam, lam_new = np.where(lower, g[act], -g[act]), np.where(lower, g_new, -g_new)
    flips = (lam >= 0) & (lam_new < 0)
    per_group = {
        str(name): dict(
            n_free=int((owner[free] == name).sum()),
            max_abs_step=float(np.abs(dx[owner[free] == name]).max(initial=0.0)),
            n_leaving_box=int(leaving[owner[free] == name].sum()),
            n_active=int((owner[act] == name).sum()),
            n_multiplier_flips=int(flips[owner[act] == name].sum()),
        )
        for name in dict.fromkeys(owner)
    }
    return dict(n_leaving_box=int(leaving.sum()), n_active=int(act.sum()),
                n_multiplier_flips=int(flips.sum()),
                n_multiplier_negative_before=int((lam < 0).sum()), per_group=per_group)  # fmt: skip


def group_stats(
    m: np.ndarray, d: np.ndarray, d_mid: np.ndarray, dmu: np.ndarray, shift: np.ndarray,
    se: np.ndarray, s18: np.ndarray, s22: np.ndarray,
) -> dict[str, Any]:  # fmt: skip
    """Counts, RMS and descriptive 3 SE exceedances of one order subset ``m``."""
    ok = m & np.isfinite(se)
    above = ok & (np.abs(d) > SE_MULT * np.where(ok, se, np.inf))
    sq = float(np.sum(d[m] ** 2))

    def rms(a: np.ndarray) -> float | None:
        return float(np.sqrt(np.mean(a[m] ** 2))) if m.any() else None

    def med(a: np.ndarray, k: np.ndarray) -> float | None:
        return float(np.median(a[k])) if k.any() else None

    return dict(
        n=int(m.sum()), rms_native_db=rms(d), rms_dmu_db=rms(dmu), rms_local_shift_db=rms(shift),
        rms_local_midpoint_db=rms(d_mid),
        squared_ratio_midpoint_to_native=float(np.sum(d_mid[m] ** 2)) / sq if sq else None,
        n_finite_se=int(ok.sum()), n_above_3se=int(above.sum()),
        share_squared_above_3se=float(np.sum(d[above] ** 2)) / sq if sq else None,
        median_se_db=med(se, ok), median_s_kk=dict(nov18=med(s18, m), nov22=med(s22, m)),
    )  # fmt: skip


def load_flight(case: str, source: Path, curvature: Path) -> dict[str, Any]:
    """Authenticated endpoint + its certified curvature; raises on any mismatch."""
    row, src = LPT._load_source(source, case, LPT.SOURCE_SHA256[case])
    pay = row["payload"]
    nat = pay["profiled"]["natural"]
    x = LPT._x(nat)
    raw_p = curvature / "raw" / f"{src['uid']}.json"
    arr_p = curvature / "arrays" / f"{src['uid']}.npz"
    raw_blob = raw_p.read_bytes()
    cur = json.loads(raw_blob)
    with np.load(arr_p) as z:
        arr = {k: np.asarray(z[k]) for k in z.files}
    free = arr["free"].astype(bool)
    arr["free"] = free
    centre = pay["priors"]["profile_aero_centre"]
    mu = np.asarray(centre["centre_db"], dtype=np.float64)
    sd_centre, sd_line = float(centre["sd_db"]), float(pay["priors"]["profile_line_sd_db"])
    rotors, orders = np.asarray(nat["p_a_db"]).shape
    names = [(str(n), int(s)) for n, s in cur["endpoint"]["names"]]
    e = replicator(x.size, rotors, orders)
    hinv, j_cov, v = arr["Hinv"], arr["J"], arr["V"]
    prof = local_profile(mu, x, e, free, hinv, v, sd_centre, sd_line)
    stored = np.asarray(pay["hierarchy"]["pbar_aero_db"], dtype=np.float64)
    pbar_err = float(np.max(np.abs(prof["pbar"] - stored) / np.maximum(1.0, np.abs(stored))))
    natural_err = float(np.abs(stored - np.asarray(nat["pbar_a"], dtype=np.float64)).max())
    v_err = float(np.abs(hinv @ j_cov @ hinv - v).max() / np.abs(v).max())
    fidx = np.flatnonzero(free)
    inv_err = float(np.abs(hinv @ (0.5 * (arr["H"] + arr["H"].T))[np.ix_(fidx, fidx)] - np.eye(fidx.size)).max())  # fmt: skip
    sw, fs, kkt = cur["sandwich"], cur["free_spectrum"], cur["kkt"]
    checks = {
        "source": cur["source"]["raw_sha256"] == src["raw_sha256"],
        "endpoint": cur["endpoint"]["x_sha256"] == src["x_sha256"] and np.array_equal(arr["x"], x),
        "order": names[0] == ("p_a_db", rotors * orders) and sum(s for _, s in names) == x.size
        and mu.size == orders == int(pay["pool"]["k_max"]) and rotors == int(pay["n_rotors"]),
        "free_mask": fidx.tolist() == sw["free_index"] and bool(free[: rotors * orders].all()),
        "curvature": bool(sw["certified"] and fs["positive_definite_resolved"])
        and sw["n_retained"] == fidx.size == hinv.shape[0],
        "kkt": kkt["n_wrong_sign"] == 0,
        "projected_v": v_err <= V_RTOL,
        "affine_pbar": pbar_err <= PBAR_TOL and natural_err <= PBAR_TOL,
    }  # fmt: skip
    if bad := [k for k, ok in checks.items() if not ok]:
        raise RuntimeError(f"{case}: amendment-29 source checks failed: {bad}")
    owner = np.repeat([n for n, _ in names], [s for _, s in names])
    record = dict(
        uid=src["uid"],
        source=src,
        curvature=dict(raw_path=str(raw_p), raw_sha256=hashlib.sha256(raw_blob).hexdigest(),
                       arrays_path=str(arr_p), arrays_sha256=LPT._sha_file(arr_p),
                       git=cur.get("git"), rel_step=cur["hessian"]["rel_step"]),
        x_sha256=src["x_sha256"], n_coordinates=int(x.size), n_free=int(fidx.size),
        n_blocks=int(arr["scores"].shape[0]),
        certification=dict(certified=True, min_eigenvalue=fs["min_eigenvalue"],
                           condition=fs["condition"], n_unresolved=fs["n_unresolved"],
                           n_negative=fs["n_negative"], antisymmetric_norm=fs["antisymmetric_norm"],
                           kkt_n_active=kkt["n_active"], kkt_n_wrong_sign=kkt["n_wrong_sign"],
                           kkt_n_weak=kkt["n_weak"], limitations=cur["limitations"]),
        checks=dict(v_is_hinv_j_hinv_rel=v_err, hinv_times_h_ff_minus_i_max_abs=inv_err,
                    affine_pbar_scaled=pbar_err, natural_vs_hierarchy_pbar_max_abs=natural_err,
                    tolerance=PBAR_TOL),
        prior=dict(centre_sd_db=sd_centre, line_sd_db=sd_line, rotors=rotors, orders=orders,
                   D=prof["denom"], w=prof["w"], rule=centre["rule"]),
    )  # fmt: skip
    return dict(prof, mu=mu, pbar=stored, arr=arr, owner=owner, record=record)


def run(args: argparse.Namespace) -> int:
    blob = (args.transport / "summary.json").read_bytes()
    if (receipt_sha := hashlib.sha256(blob).hexdigest()) != LPT.PARTITION_RECEIPT_SHA:
        raise RuntimeError(f"{args.transport}: not the pinned amendment-24 receipt")
    receipt = json.loads(blob)
    rem = receipt["removal"]["a4_orders"]
    c18, c22 = LPT.CASES
    fl = {c: load_flight(c, args.source, args.curvature) for c in LPT.CASES}
    if any(receipt["sources"][c]["x_sha256"] != fl[c]["record"]["x_sha256"] for c in LPT.CASES):
        raise RuntimeError("the amendment-24 receipt was built on different endpoints")

    # every common order first, then the registered 91 A4 ids (native k, 1-based)
    dmu = fl[c22]["mu"] - fl[c18]["mu"]
    d_all = fl[c22]["pbar"] - fl[c18]["pbar"]
    dmid_all = midpoint(d_all, fl[c18]["s"], fl[c22]["s"], dmu)
    shift_all = -(fl[c18]["s"] + fl[c22]["s"]) @ dmu / 2.0
    var_all = np.diag(fl[c18]["cov"] + fl[c22]["cov"])
    orders = np.asarray(rem["orders"], dtype=np.int64)
    idx = orders - 1
    d, dm, shift = d_all[idx], dmid_all[idx], shift_all[idx]
    rms91 = float(np.sqrt(np.mean(d**2)))
    if not (orders.size == LPT.A4_N_ORDERS and np.array_equal(d, rem["d_pbar_db"])
            and abs(rms91 - LPT.A4_RMS_DB) <= LPT.A4_RTOL * LPT.A4_RMS_DB
            and all(np.isfinite(rem["drop_db"][c]).all() for c in LPT.CASES)):  # fmt: skip
        raise RuntimeError("the pair is not the registered 91-order A4 discrepancy")
    v91 = var_all[idx]
    se = np.sqrt(np.where(np.isfinite(v91) & (v91 > 0), v91, np.nan))
    z = d / se
    drop18, drop22 = (np.asarray(rem["drop_db"][c], dtype=np.float64) >= LPT.STRONG_DB for c in LPT.CASES)  # fmt: skip
    label = np.select(
        [drop18 & drop22, drop18 ^ drop22], ["both_strong", "one_sided"], "double_weak"
    )
    skk = {c: np.diag(fl[c]["s"]) for c in LPT.CASES}
    stats = {
        g: dict(group_stats(m, d, dm, dmu[idx], shift, se, skk[c18][idx], skk[c22][idx]),
                orders=orders[m].tolist())
        for g, m in (("all", np.ones(idx.size, bool)), *((g, label == g) for g in GROUPS))
    }  # fmt: skip
    sq_native, sq_mid = float(np.sum(d**2)), float(np.sum(dm**2))
    rank_bound = sum(fl[c]["record"]["n_blocks"] for c in LPT.CASES) - 2
    rank = int(np.linalg.matrix_rank((fl[c18]["cov"] + fl[c22]["cov"])[np.ix_(idx, idx)], hermitian=True))  # fmt: skip
    faces = {}
    for c, sign in ((c18, 0.5), (c22, -0.5)):
        faces[c] = dict(face_check(fl[c]["arr"], fl[c]["step"] @ (sign * dmu), fl[c]["owner"]),
                        centre_change="+dmu/2" if sign > 0 else "-dmu/2")  # fmt: skip
    rows = [
        dict(order=int(k), group=str(label[i]), motor_overlap=bool(rem["motor_overlap"][i]),
             drop_db={c: rem["drop_db"][c][i] for c in LPT.CASES},
             mu_db={c: float(fl[c]["mu"][k - 1]) for c in LPT.CASES}, dmu_db=float(dmu[k - 1]),
             pbar_db={c: float(fl[c]["pbar"][k - 1]) for c in LPT.CASES}, d_db=float(d[i]),
             s_kk={c: float(skk[c][k - 1]) for c in LPT.CASES},
             s_data_kk={c: float(skk[c][k - 1] - fl[c]["w"]) for c in LPT.CASES},
             local_shift_db=float(shift[i]), d_mid_db=float(dm[i]), se_db=float(se[i]),
             z=float(z[i]), above_3se=bool(abs(d[i]) > SE_MULT * se[i]))
        for i, k in enumerate(orders)
    ]  # fmt: skip
    summary = dict(
        amendment=29,
        script="scripts/lr_profile_prior_response.py",
        git=LF._git(),
        transport_receipt=dict(path=str(args.transport / "summary.json"), sha256=receipt_sha),
        flights={c: fl[c]["record"] for c in LPT.CASES},
        a4=dict(n_orders=int(orders.size), rms_db=rms91, registered_rms_db=LPT.A4_RMS_DB,
                check=receipt["a4"]["check"], note="registered 91-order A4 result, unchanged"),
        n_common_orders=int(d_all.size),
        rule=dict(
            response="S = w I + L_F Hinv E_F / D, D = l^2 + R a^2, w = l^2/D, L = (a^2/D) E^T; "
            "S[out, in] on every common order; Hinv = H_FF^-1 of the reduced objective; "
            "nuisance, active face, QSL weights and labels held",
            midpoint="d_mid = d - (S_18 + S_22)(mu_22 - mu_18)/2, d = pbar_22 - pbar_18 (stored)",
            covariance="C = L_F V L_F^T per flight, V = Hinv J Hinv (time-block sandwich), "
            "given the measured mu/weights; independent flights: se = sqrt(diag(C_18 + C_22))",
            groups="amendment-24 training removal drops >= 3 dB on both flights, exactly one, neither",
            se_multiple=SE_MULT,
        ),
        groups=stats,
        squared=dict(native=sq_native, local_midpoint=sq_mid, ratio=sq_mid / sq_native),
        trigger=dict(
            exact_midpoint_refit_considered=sq_mid <= TRIGGER_FRACTION * sq_native,
            rule=f"sum d_mid^2 <= {TRIGGER_FRACTION} sum d^2 on the 91 A4 orders (registered "
            "before the outcome); a trigger for further work, not acceptance",
        ),
        rank=dict(bound=rank_bound, numerical_rank_91=rank, n_orders=int(orders.size),
                  warning=f"C_18 + C_22 has rank <= B_18 + B_22 - 2 = {rank_bound} < {orders.size}: "
                  "no joint 91-dof test; 3 SE exceedances are descriptive"
                  if rank_bound < orders.size else None),
        local_step_faces=faces,
        orders=rows,
        limitations=[
            "local first-order derivative at each fixed endpoint, not a finite exchange or refit: "
            "training nuisance, QSL weights, labels and the active face are held",
            "an exact midpoint-centre refit is nonlinear and may change the active set "
            "(phase-variance caps, log_sigma_nu box); the face diagnostics only flag where the "
            "linear step leaves the box or flips an active multiplier",
            "SEs are conditional on the measured centres and weights; rank-limited sandwich, "
            "no posterior or calibration claim",
            "no held-out data, no pooling, no new A4 and no new acceptance criterion",
        ],
    )  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(LF._finite(summary), indent=1) + "\n")
    (args.out / "summary.md").write_text(_md(summary))
    print(f"wrote {args.out}/summary.json and summary.md", flush=True)
    return 0


def _md(s: dict[str, Any]) -> str:
    f = LF._f
    lines = [
        "# Amendment 29: local response of the November profile to its measured centre",
        "",
        "Certified sources: " + ", ".join(
            f"`{v['uid']}` (raw {v['source']['raw_sha256'][:12]}, x {v['x_sha256'][:12]}, "
            f"{v['n_free']}/{v['n_coordinates']} free, {v['n_blocks']} blocks, "
            f"KKT weak {v['certification']['kkt_n_weak']}, w {v['prior']['w']:.4f})"
            for v in s["flights"].values()
        ) + f"; amendment-24 receipt {s['transport_receipt']['sha256'][:12]}; git `{s['git']}`.",
        "",
        f"A4 as registered (unchanged): {s['a4']['n_orders']} orders, rms "
        f"{s['a4']['rms_db']:.7f} dB, {s['a4']['check']}. Response and midpoint use all "
        f"{s['n_common_orders']} common orders.",
        "",
        "| group | n | RMS d | RMS dmu | RMS local shift | RMS d_mid | sum d_mid² / sum d² | "
        "n > 3 SE (finite SE) | share d² > 3 SE | median SE | median S_kk 18 / 22 |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]  # fmt: skip
    for g, v in s["groups"].items():
        lines.append(
            f"| {g} | {v['n']} | {f(v['rms_native_db'], '.3f')} | {f(v['rms_dmu_db'], '.3f')} | "
            f"{f(v['rms_local_shift_db'], '.3f')} | {f(v['rms_local_midpoint_db'], '.3f')} | "
            f"{f(v['squared_ratio_midpoint_to_native'], '.3f')} | {v['n_above_3se']} "
            f"({v['n_finite_se']}) | {f(v['share_squared_above_3se'], '.3f')} | "
            f"{f(v['median_se_db'], '.3f')} | {f(v['median_s_kk']['nov18'], '.3f')} / "
            f"{f(v['median_s_kk']['nov22'], '.3f')} |"
        )
    tr, rk = s["trigger"], s["rank"]
    faces = "; ".join(
        f"{c} ({v['centre_change']}): {v['n_leaving_box']} free coordinates leave the box, "
        f"{v['n_multiplier_flips']} of {v['n_active']} active multipliers flip"
        for c, v in s["local_step_faces"].items()
    )
    lines += [
        "",
        f"Exact midpoint-centre refit considered: **{tr['exact_midpoint_refit_considered']}** "
        f"({tr['rule']}).",
        "",
        f"Rank: {rk['warning'] or 'bound ' + str(rk['bound'])} (numerical rank on the 91 orders "
        f"{rk['numerical_rank_91']}). Local midpoint step: {faces}.",
        "",
        "Limitations: " + "; ".join(s["limitations"]) + ".",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument(
        "--source", type=Path, default=LPT.SOURCE, help="bounded units (raw/, spectra/)"
    )
    ap.add_argument(
        "--curvature", type=Path, default=CURVATURE, help="fine curvature (raw/, arrays/)"
    )
    ap.add_argument(
        "--transport", type=Path, default=LPT.OUT, help="amendment-24 receipt directory"
    )
    ap.add_argument("--out", type=Path, default=OUT)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
