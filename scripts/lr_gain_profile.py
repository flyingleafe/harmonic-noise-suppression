"""Likelihood revision — profile ONE global dB level of the fitted SL2/SL2p
endpoints on their own training objective (a diagnostic of the old Adam
restart spread, not a new arm and not an acceptance rule)::

    python scripts/lr_gain_profile.py run --jobs 4 --threads 4 --push
    python scripts/lr_gain_profile.py reduce
    python scripts/lr_gain_profile.py run --list

Inputs: the full-batch, mean-centred fit units ``<case>__<arm>__<opt>__r<k>``
(``results/likelihood_revision/fits/raw``) with their stored spectra
(``fits/spectra``), arms complete in 4 Adam + 4 L-BFGS restarts:
``nov18`` (FLY018) ``SL2`` and ``SL2p``, ``md2`` ``SL2``; ``md2`` ``SL2p`` only
if all eight of its units and spectra are on R2 when ``run`` fetches,
otherwise skipped (recorded). ``run`` downloads every unit, spectrum and the
case's ``O0`` units once, then loads the fit and held-out windows once in one
process.

The level move (one coordinate ``c`` dB, everything else held): ``+c`` on every
entry of the non-empty ``p_a``, ``pbar_a``, ``p_m``, ``pbar_m``; rotor offsets
``c_a``/``c_m`` fixed; ``z += solve(shape_chol, 1) c / sigma_B``, so every floor
control moves by ``c`` (``floor.mean_db`` and the static share untouched).
The interpolation rows sum to one, so the whole forward ``Lambda`` is
multiplied by ``10^(c/10)`` (up to the ``MODEL_FLOOR`` clamp). The SL shape part
is invariant, every level observation ``y_g`` moves by ``-c ln10/10`` (a
Gaussian chain), the profile and floor priors are Gaussian in ``c``:
``J(c) = J(0) + b c + h c^2 / 2``. ``b``, ``h`` come from the ACTUAL training
objective (``Fit.value``) at ``c = -1, 0, +1``; ``c* = -b/h``,
``sd = sqrt(1/h)`` dB. The identity is checked with the actual objective at
:data:`C_CHECK` and at ``c*``: ``|J - quadratic| <= ID_TOL_REL |J - J(0)| +
ID_TOL_J |J(0)|``. The profile reads only the fit-split ``Fit`` (it refuses
any other split); no held-out observation enters ``c*``.

Per endpoint: the reconstruction ``J(0) - final_objective`` (the payload ->
coordinates round trip, e.g. ``_under`` moving a capped value to 0.99 cap) and
the recomputed held-out mic-mean spectrum against the stored one; the
source-pair check (stored spectra against the same unit's stored order sums;
mismatch = wrong pair, unit rejected); clamped cells and the in-band scaling
``10 log10(E(c*)/E(0)) - c*`` of the mic-mean expectation on fit and held-out
frames. Scores are reported only where both checks pass: held-out V3 from
the stored third-octave residuals (observed - predicted, so ``- c*``), V4 from
the stored order sums on the case's original ``O0`` visible orders (best
``O0`` unit; orders missing or with non-positive sums skipped), both also
recomputed directly from the shifted forward as a check. ``reduce``: within
each (arm, optimiser) ``D_fn`` of every restart against the best, before (best
by stored objective, stored spectra) and after the move (best by ``J(c*)``,
stored spectra + ``c*``), the same for best Adam vs best L-BFGS, and a
DIAGNOSTIC shape-only ``D_fn`` with the across-cell mean difference removed
(not an acceptance threshold).

Writes ``results/likelihood_revision/gain-profile-v2``: ``raw/<case>__<arm>__<opt>.json``
(one :mod:`utils.gridrun` unit per (case, arm, optimiser), four endpoints,
cases built once per unit), ``summary.json``, ``summary.md``. (The first run,
``gain-profile``, rejected every unit without a recorded ``payload.sl.centre``.)

Mean-one convention (:func:`centre_provenance`, recorded per endpoint): a unit is
read only if its payload records ``sl.centre == "mean"``, or if it predates that
field and its recorded producer commit is a known mean-only SL producer whose own
source is re-read here (:data:`LEGACY_MEAN_PRODUCERS`). Median, disagreeing or
unknown-origin units raise; the reconstruction and source-pair checks still apply.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.gridrun import Unit, run_grid  # noqa: E402

OUT = Path("results/likelihood_revision/gain-profile-v2")
FITS = Path("results/likelihood_revision/fits")
R2_FITS = "likelihood_revision/fits"
#: Arms complete in 4 + 4 restarts; ``OPTIONAL`` only when all its units exist on R2.
REQUIRED = {"md2": ("SL2",), "nov18": ("SL2", "SL2p")}
OPTIONAL = {"md2": ("SL2p",)}
OPTIMISERS = ("adam", "lbfgs")
RESTARTS = (0, 1, 2, 3)
LEVEL_KEYS = ("p_a", "pbar_a", "p_m", "pbar_m")
C_POINTS = (-1.0, 0.0, 1.0)
C_CHECK = -2.5
ID_TOL_REL = 1e-6
ID_TOL_J = 1e-9
RECON_TOL_NATS = 1.0
RECON_TOL_DB = dict(rms=0.01, max=0.05)
PAIR_TOL_REL = 1e-4
SCALE_TOL_DB = 1e-6
VISIBLE_DB = 3.0
THREAD_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)  # fmt: skip
PUSH_EVERY_S = 120.0
DIAG = "diagnostic only (across-cell mean shift removed), NOT an acceptance threshold"


def uid_of(case: str, arm: str, opt: str, restart: int) -> str:
    return f"{case}__{arm}__{opt}__r{restart}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finite(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


# ── the level move and the profile (training Fit only) ──────────────────────


def level_direction(fit: Any) -> Any:
    """Flat direction (``Fit.get_flat`` order) of ``+1 dB`` on every line level and
    every floor control, rotor offsets and everything else held."""
    import torch

    model = fit.model
    parts = []
    for name, n in fit.names():
        d = torch.zeros(n, dtype=torch.float64, device=fit.device)
        if name in LEVEL_KEYS:
            d += 1.0
        elif name == "z":
            chol = model.grid.floor.shape_chol.to(torch.float64)
            ones = torch.ones(chol.shape[0], 1, dtype=torch.float64, device=chol.device)
            d = torch.linalg.solve_triangular(chol, ones, upper=False).reshape(-1)
            d = (d / model.sigma_b).to(fit.device)
        parts.append(d)
    return torch.cat(parts)


def _at(fit: Any, x0: Any, d: Any, c: float) -> None:
    fit.set_flat(x0 + float(c) * d)


def profile(fit: Any, *, c_check: float = C_CHECK) -> dict[str, Any]:
    """``J(c)`` of the training ``Fit`` along :func:`level_direction`: ``b``, ``h``
    from ``c = -1, 0, 1``, ``c* = -b/h``, and the quadratic identity at
    ``c_check`` and ``c*`` with the actual objective. Leaves ``fit`` at ``c = 0``."""
    if fit.case.split != "fit":
        raise ValueError(f"the profile reads the training split only, got {fit.case.split!r}")
    x0, d = fit.get_flat(), level_direction(fit)
    js = {}
    try:
        for c in C_POINTS:
            _at(fit, x0, d, c)
            js[c] = fit.value()
        j0 = js[0.0]
        b = 0.5 * (js[1.0] - js[-1.0])
        h = js[1.0] - 2.0 * j0 + js[-1.0]

        def check(c: float) -> dict[str, Any]:
            _at(fit, x0, d, c)
            j = fit.value()
            q = j0 + b * c + 0.5 * h * c * c
            tol = ID_TOL_REL * abs(j - j0) + ID_TOL_J * abs(j0)
            return dict(c_db=c, j=j, quadratic=q, err=j - q, change=j - j0, tol=tol,
                        ok=bool(abs(j - q) <= tol))  # fmt: skip

        out: dict[str, Any] = dict(
            j_m1=js[-1.0], j0=j0, j_p1=js[1.0], b=b, h=h, curvature_ok=bool(h > 0.0),
            check=check(c_check),
        )  # fmt: skip
        if h > 0.0:
            c_star = -b / h
            star = check(c_star)
            out.update(
                c_star_db=c_star,
                sd_db=1.0 / math.sqrt(h),
                dj_pred=-0.5 * b * b / h,
                dj=star["change"],
                j_star=star["j"],
                star=star,
                star_is_min=bool(star["j"] <= min(js.values())),
            )
        star_ok = bool(out.get("star", {}).get("ok", False))
        out["identity_ok"] = bool(out["curvature_ok"] and out["check"]["ok"] and star_ok)
        return out
    finally:
        fit.set_flat(x0)


# ── readouts ────────────────────────────────────────────────────────────────


def band_mean(fit: Any) -> tuple[Any, int]:
    """``(E (n_c, Fb), clamped cells)``: the mic-mean forward on the band and the
    count of (mic, frame, band bin) cells at ``MODEL_FLOOR``."""
    import numpy as np
    import torch

    from experiments.stochastic_fit.revised_phase import MODEL_FLOOR

    rows, n_clamp = [], 0
    with torch.no_grad():
        for sl in fit._chunks():
            lam = fit.model.forward(fit._sub(sl)).index_select(-1, fit.band_idx)
            n_clamp += int((lam <= MODEL_FLOOR).sum())
            rows.append(lam.mean(dim=0).cpu().numpy())
    return np.concatenate(rows).astype(np.float64), n_clamp


def order_sums(fit: Any, band: Any) -> Any:
    """Per order ``1..k_max`` the sum of a band array ``(n_c, Fb)`` over the line cells."""
    import numpy as np

    gm = fit.groups
    kind = gm.group_kind[gm.cell_group]
    idx = gm.group_index[gm.cell_group][kind == 0]
    kmax = int(idx.max()) if idx.size else 0
    return np.bincount(idx, weights=np.asarray(band)[kind == 0], minlength=kmax + 1)[1:]


def third_octave_err(f_band: Any, obs: Any, exp: Any) -> list[float]:
    """Observed minus expected dB per third octave (``lr_fit`` V3 bands)."""
    import numpy as np

    from experiments.noise_model import wander as W

    edges = W.third_octave_edges()
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (f_band >= lo) & (f_band < hi)
        if np.any(sel):
            out.append(float(10.0 * np.log10(obs[:, sel].sum() / exp[:, sel].sum())))
    return out


def v3(errs: Any, c: float = 0.0) -> float:
    """Mean absolute third-octave residual after the predicted level moves by ``c``."""
    import numpy as np

    return float(np.mean(np.abs(np.asarray(errs, dtype=np.float64) - c)))


def v4(obs: Any, exp: Any, visible: Any, c: float = 0.0) -> float | None:
    """rms dB of ``obs/exp`` per order over ``visible`` (1-based), ``exp`` moved by
    ``c``; orders beyond either array or with a non-positive sum skipped."""
    import numpy as np

    o, e = np.asarray(obs, dtype=np.float64), np.asarray(exp, dtype=np.float64)
    kk = np.asarray([k - 1 for k in visible if k <= min(o.size, e.size)], dtype=np.int64)
    kk = kk[(o[kk] > 0) & (e[kk] > 0)] if kk.size else kk
    if kk.size == 0:
        return None
    return float(np.sqrt(np.mean((10.0 * np.log10(o[kk] / e[kk]) - c) ** 2)))


def visible(exp: Any, floor: Any, k_max: int) -> Any:
    """``lr_fit._visible``: orders with line over floor at least 3 dB."""
    import numpy as np

    e, fl = np.asarray(exp, dtype=np.float64), np.asarray(floor, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(np.maximum(e - fl, 0.0) / fl)
    k = np.arange(1, e.size + 1)
    return k[(db >= VISIBLE_DB) & (k <= k_max)]


def dfn(a: Any, b: Any, *, shape_only: bool = False) -> float:
    """rms dB of ``a - b`` (``D_fn``); ``shape_only`` removes the across-cell mean."""
    import numpy as np

    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if shape_only:
        d = d - d.mean()
    return float(np.sqrt(np.mean(d * d)))


def _pair(fit: Any, db: Any, order_exp: Any) -> dict[str, Any]:
    """Stored spectrum against the same unit's stored order sums."""
    import numpy as np

    mine = order_sums(fit, 10.0 ** (np.asarray(db, dtype=np.float64) / 10.0))
    ref = np.asarray(order_exp, dtype=np.float64)
    if mine.size != ref.size:
        return dict(ok=False, max_rel=None, reason=f"{mine.size} orders vs {ref.size} stored")
    rel = np.abs(mine - ref) / np.maximum(np.abs(ref), 1e-300)
    m = float(rel.max()) if rel.size else 0.0
    return dict(ok=bool(m <= PAIR_TOL_REL), max_rel=m)


def _scale(e0: Any, e1: Any, c: float) -> float:
    import numpy as np

    return float(np.max(np.abs(10.0 * np.log10(e1 / e0) - c)))


# ── the worker ──────────────────────────────────────────────────────────────


def _endpoint(uid: str, cc: Any, ch: Any, fits: Path, vis_o0: list[int]) -> dict[str, Any]:
    import numpy as np

    from experiments.likelihood_revision.objective import Fit
    from experiments.likelihood_revision.twin import payload_sha256

    t0 = time.time()
    raw_p, spec_p = fits / "raw" / f"{uid}.json", fits / "spectra" / f"{uid}.npz"
    row = json.loads(raw_p.read_text())
    case, arm, opt, rs = uid.split("__")
    if (row["uid"], row["case"], row["arm"], row["optimiser"], f"r{row['restart']}") != (
        uid, case, arm, opt, rs,
    ):  # fmt: skip
        raise ValueError(f"{raw_p}: unit fields do not match {uid}")
    pay = row["payload"]
    if pay["arm"] != arm:
        raise ValueError(f"{uid}: payload arm {pay['arm']!r}, unit arm {arm!r}")
    centre = centre_provenance(row, arm)
    with np.load(spec_p) as z:
        h_db = np.asarray(z["heldout_db"], dtype=np.float64)
        f_db = np.asarray(z["fit_db"], dtype=np.float64) if "fit_db" in z.files else None
        f_hz = np.asarray(z["freqs_hz"], dtype=np.float64)
    ro = row["readouts"]
    ho = ro["heldout"]
    fit = Fit.from_payload(cc, arm, pay)
    fh = Fit.from_payload(ch, arm, pay)
    band_hz = np.asarray(ch.batch.grid.freqs_hz)[fh.groups.band_idx]
    pair_h = _pair(fh, h_db, ho["order_exp"])
    pair_f = _pair(fit, f_db, ro["fit_orders"]["exp"]) if f_db is not None else None
    freqs_ok = bool(f_hz.shape == band_hz.shape and np.allclose(f_hz, band_hz))
    pair = dict(
        freqs=freqs_ok,
        heldout=pair_h,
        fit=pair_f,
        ok=bool(freqs_ok and pair_h["ok"] and (pair_f is None or pair_f["ok"])),
    )
    prof = profile(fit)
    c_star = prof.get("c_star_db")
    e0, n0 = band_mean(fh)
    with np.errstate(divide="ignore"):
        d_db = 10.0 * np.log10(e0) - h_db
    recon = dict(
        dj_nats=prof["j0"] - float(row["final_objective"]),
        dj_payload_nats=prof["j0"] - float(pay["objective"]["total_nats"]),
        heldout_rms_db=float(np.sqrt(np.mean(d_db**2))),
        heldout_max_db=float(np.max(np.abs(d_db))),
    )
    recon["ok"] = bool(
        abs(recon["dj_nats"]) <= RECON_TOL_NATS
        and recon["heldout_rms_db"] <= RECON_TOL_DB["rms"]
        and recon["heldout_max_db"] <= RECON_TOL_DB["max"]
    )
    o_h = ch.batch.power.mean(dim=0).detach().cpu().numpy()[:, fh.groups.band_idx]
    rec: dict[str, Any] = dict(
        uid=uid, case=case, arm=arm, optimiser=opt, restart=int(row["restart"]),
        raw_sha256=_sha256(raw_p), spectra_sha256=_sha256(spec_p),
        payload_sha256=payload_sha256(pay), final_objective=float(row["final_objective"]),
        termination=row.get("termination"), converged=row.get("converged"),
        source_pair=pair, reconstruction=recon, profile=prof, centre=centre,
        clamped=dict(heldout_c0=n0), stored=dict(v3=float(ho["v3"]),
        v3_from_errs=v3(ho["third_octave_err_db"]),
        v4=v4(ho["order_obs"], ho["order_exp"], vis_o0)),
    )  # fmt: skip
    if c_star is not None:
        x0h, dh = fh.get_flat(), level_direction(fh)
        _at(fh, x0h, dh, c_star)
        e1, n1 = band_mean(fh)
        fh.set_flat(x0h)
        x0, d = fit.get_flat(), level_direction(fit)
        ef0, nf0 = band_mean(fit)
        _at(fit, x0, d, c_star)
        ef1, nf1 = band_mean(fit)
        fit.set_flat(x0)
        rec["clamped"].update(heldout_star=n1, fit_c0=nf0, fit_star=nf1)
        rec["scaling"] = dict(
            heldout_max_db=_scale(e0, e1, c_star), fit_max_db=_scale(ef0, ef1, c_star),
        )  # fmt: skip
        rec["scaling"]["ok"] = bool(max(rec["scaling"].values()) <= SCALE_TOL_DB)
        rec["direct"] = dict(
            v3_c0=v3(third_octave_err(band_hz, o_h, e0)),
            v3_star=v3(third_octave_err(band_hz, o_h, e1)),
            v4_c0=v4(order_sums(fh, o_h), order_sums(fh, e0), vis_o0),
            v4_star=v4(order_sums(fh, o_h), order_sums(fh, e1), vis_o0),
        )
    ok = bool(pair["ok"] and recon["ok"] and c_star is not None)
    rec["score_ok"] = ok
    rec["score_fail"] = [
        k for k, bad in (("source_pair", not pair["ok"]), ("reconstruction", not recon["ok"]),
                         ("curvature", c_star is None)) if bad
    ]  # fmt: skip
    rec["adjusted"] = (
        dict(
            v3=v3(ho["third_octave_err_db"], c_star),
            v4=v4(ho["order_obs"], ho["order_exp"], vis_o0, c_star),
        )
        if ok and c_star is not None
        else None
    )
    rec["wall_s"] = time.time() - t0
    return rec


def _group_worker(unit: Unit) -> dict[str, Any]:
    """One (case, arm, optimiser): the fit and held-out cases built once, four endpoints."""
    import torch

    from experiments.likelihood_revision import data as D

    p = unit.params
    torch.set_num_threads(int(p["threads"]))
    t0 = time.time()
    cc = D.build_case(p["case"], "fit", device="cpu")
    ch = D.build_case(p["case"], "heldout", device="cpu")
    build_s = time.time() - t0
    eps = []
    for r in RESTARTS:
        uid = uid_of(p["case"], p["arm"], p["optimiser"], r)
        eps.append(_endpoint(uid, cc, ch, Path(p["fits"]), list(p["vis_o0"])))
        pr = eps[-1]["profile"]
        print(f"{uid}: c* {pr.get('c_star_db')} dB, dJ {pr.get('dj')}, identity "
              f"{pr['identity_ok']}, score_ok {eps[-1]['score_ok']}", flush=True)  # fmt: skip
    return _finite(
        dict(
            case=p["case"],
            arm=p["arm"],
            optimiser=p["optimiser"],
            vis_o0=p["vis_o0"],
            vis_o0_from=p["vis_o0_from"],
            build_s=build_s,
            threads=int(p["threads"]),
            git=_git(),
            endpoints=eps,
        )  # fmt: skip
    )


def _git() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


# ── the mean-one convention of a stored SL payload ──────────────────────────

#: Producers of SL payloads written BEFORE ``payload.sl.centre`` existed (``a23b6d68``,
#: "SL2zp: level log gains centred at zero", added the option and the only median arm):
#: at each, ``level.level_nll`` takes no centre argument and hard-codes the chain mean
#: ``-v/2`` (``y_g + 0.5 v``, ``+ 0.5 v_c``), and ``objective`` has no centre setting
#: and no median arm (read from the commits' own source, re-read at run time).
#: Value: the SL arms of that commit whose units are read here.
LEGACY_MEAN_PRODUCERS = {
    "b057d7dea95599d56dc26119e3ac5688424c402c": ("SL2",),
    "46645525af286a2afe6247e5e90a5d434b221255": ("SL2", "SL2p"),
}
_LEVEL = "src/experiments/likelihood_revision/level.py"
_OBJECTIVE = "src/experiments/likelihood_revision/objective.py"


def _git_show(sha: str, path: str) -> str:
    r = subprocess.run(["git", "show", f"{sha}:{path}"], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"cannot read {path} at producer {sha}: {r.stderr.strip()}")
    return r.stdout


def producer_is_mean_only(sha: str) -> dict[str, Any]:
    """Read the producer's own source: its level NLL must hard-code the mean ``-v/2``
    with no centre option and its arms must include no median arm; else raise."""
    level, objective = _git_show(sha, _LEVEL), _git_show(sha, _OBJECTIVE)
    arms = next((ln for ln in objective.splitlines() if ln.startswith("ARMS = ")), "")
    # the centre OPTION, not the words "centred"/"prior centres" of the old docstrings
    option = ("centre:", "centre=", "centre ==", '"centre"', '"median"')
    ok = (
        "y = y_g[safe] + (0.5 * v)[..., None]" in level
        and "y = y + (0.5 * vc)[:, None, None]" in level
        and not any(t in level or t in objective for t in option)
        and "SL2zp" not in objective
        and bool(arms)
    )
    if not ok:
        raise ValueError(f"producer {sha}: source does not prove a mean-only SL level")
    blob = subprocess.run(["git", "rev-parse", f"{sha}:{_LEVEL}"], capture_output=True, text=True)
    return dict(level_blob=blob.stdout.strip(), arms=arms)


def centre_provenance(row: dict[str, Any], arm: str, *, verify: Any = None) -> dict[str, Any]:
    """Evidence that the unit's level gains are mean-one, or ``ValueError``.

    Accepted: a recorded ``payload.sl.centre == "mean"`` agreeing with the arm, or a
    legacy unit (no recorded centre) of a known SL arm whose recorded producer commit
    (unit and payload ``git`` agreeing) is in :data:`LEGACY_MEAN_PRODUCERS` and whose
    source still proves the convention (``verify``, default
    :func:`producer_is_mean_only`). Rejected: a median arm or recorded median, any
    disagreement (arm vs pinned flag, unit vs payload producer, a median-only field
    on an unlabelled payload) and an unknown producer. Nothing is relabelled."""
    from experiments.likelihood_revision.objective import ARM_SPEC

    uid, pay = row.get("uid"), row["payload"]
    sl = pay.get("sl") or {}
    if arm not in ARM_SPEC or not ARM_SPEC[arm]["sl"] or ARM_SPEC[arm]["centre"] != "mean":
        raise ValueError(f"{uid}: arm {arm!r} is not a mean-centred SL arm")
    if bool(pay.get("pinned")) != bool(ARM_SPEC[arm]["pinned"]):
        raise ValueError(f"{uid}: pinned record {pay.get('pinned')!r} disagrees with {arm}")
    if "centre" in sl:
        if sl["centre"] != "mean":
            raise ValueError(f"{uid}: recorded centre {sl['centre']!r}, arm {arm} is mean")
        return dict(centre="mean", source="payload.sl.centre")
    if "mean_power_offsets_db" in sl:
        raise ValueError(f"{uid}: median-only field on a payload without a recorded centre")
    sha = row.get("git")
    if not sha or sha != pay.get("git"):
        raise ValueError(f"{uid}: unit producer {sha!r} != payload producer {pay.get('git')!r}")
    if arm not in LEGACY_MEAN_PRODUCERS.get(sha, ()):
        raise ValueError(
            f"{uid}: no recorded centre and producer {sha} not a known mean-only {arm}"
        )
    evidence = (verify or producer_is_mean_only)(sha)
    return dict(centre="mean", source="legacy producer source", producer=sha, **evidence)


# ── fetch ───────────────────────────────────────────────────────────────────


def _pull(rel: str, dest: Path) -> bool:
    """One R2 object ``artifacts/<R2_FITS>/<rel>`` -> ``dest``; False when absent."""
    from training.artifacts import mirror_store

    store, subkey = mirror_store(f"{R2_FITS}/{rel}")
    try:
        store.download_tree(subkey, dest)
    except FileNotFoundError:
        return False
    return dest.is_file()


def fetch(fits: Path) -> dict[str, list[str]]:
    """Download every input once; ``{case: arms}`` to run (optional arms only if
    all their units and spectra exist); required inputs missing -> error."""
    arms: dict[str, list[str]] = {}
    for case in REQUIRED:
        arms[case] = []
        for arm in REQUIRED[case] + OPTIONAL.get(case, ()):
            need = [uid_of(case, arm, o, r) for o in OPTIMISERS for r in RESTARTS]
            got = all(
                _pull(f"raw/{u}.json", fits / "raw" / f"{u}.json")
                and _pull(f"spectra/{u}.npz", fits / "spectra" / f"{u}.npz")
                for u in need
            )
            if got:
                arms[case].append(arm)
            elif arm in REQUIRED[case]:
                raise FileNotFoundError(f"{case} {arm}: not all of {need} on R2")
            else:
                print(f"skip {case} {arm}: incomplete on R2", flush=True)
        for o in OPTIMISERS:
            for r in RESTARTS:
                u = uid_of(case, "O0", o, r)
                if not _pull(f"raw/{u}.json", fits / "raw" / f"{u}.json"):
                    raise FileNotFoundError(f"{u}: O0 unit missing on R2")
    return arms


def vis_o0(fits: Path, case: str) -> tuple[list[int], str]:
    """The case's original V4 orders: visible on held-out frames at its best ``O0`` unit."""
    rows = [json.loads(p.read_text()) for p in sorted((fits / "raw").glob(f"{case}__O0__*.json"))]
    if not rows:
        raise FileNotFoundError(f"no {case} O0 units under {fits}/raw")
    ref = min(rows, key=lambda r: r["final_objective"])
    ho = ref["readouts"]["heldout"]
    k = visible(ho["order_exp"], ho["order_floor"], int(ref["payload"]["pool"]["k_max"]))
    return [int(x) for x in k], ref["uid"]


# ── reduce ──────────────────────────────────────────────────────────────────


def _spectra(fits: Path, uid: str) -> Any:
    import numpy as np

    with np.load(fits / "spectra" / f"{uid}.npz") as z:
        return np.asarray(z["heldout_db"], dtype=np.float64)


def _dfn_set(spec: dict[str, Any], ep: dict[str, Any], best: dict[str, Any], adj: bool) -> dict:
    a, b = spec[ep["uid"]], spec[best["uid"]]
    if adj:
        a, b = a + ep["profile"]["c_star_db"], b + best["profile"]["c_star_db"]
    return dict(vs=best["uid"], d_fn_db=dfn(a, b), shape_only_d_fn_db=dfn(a, b, shape_only=True))


def reduce(out: Path, fits: Path) -> dict[str, Any]:
    groups = [json.loads(p.read_text()) for p in sorted((out / "raw").glob("*.json"))]
    res: dict[str, Any] = dict(shape_only_label=DIAG, cases={})
    by: dict[tuple[str, str], dict[str, Any]] = {}
    for g in groups:
        by.setdefault((g["case"], g["arm"]), {})[g["optimiser"]] = g
    for (case, arm), opts in sorted(by.items()):
        eps_all = [e for g in opts.values() for e in g["endpoints"]]
        spec = {e["uid"]: _spectra(fits, e["uid"]) for e in eps_all}
        best: dict[str, Any] = {}
        cell: dict[str, Any] = dict(vis_o0_from=next(iter(opts.values()))["vis_o0_from"])
        for opt, g in sorted(opts.items()):
            eps = sorted(g["endpoints"], key=lambda e: e["restart"])
            ok = [e for e in eps if e["score_ok"]]
            b0 = min(eps, key=lambda e: e["final_objective"])
            b1 = min(ok, key=lambda e: e["profile"]["j_star"]) if ok else None
            best[opt] = (b0, b1)
            rows = []
            for e in eps:
                pr = e["profile"]
                rows.append(dict(
                    uid=e["uid"], restart=e["restart"], final_objective=e["final_objective"],
                    j_star=pr.get("j_star"), c_star_db=pr.get("c_star_db"), sd_db=pr.get("sd_db"),
                    dj=pr.get("dj"), dj_pred=pr.get("dj_pred"), h=pr["h"],
                    identity_ok=pr["identity_ok"], check_err=pr["check"]["err"],
                    star_err=(pr.get("star") or {}).get("err"), recon=e["reconstruction"],
                    source_pair_ok=e["source_pair"]["ok"], scaling=e.get("scaling"),
                    clamped=e["clamped"], score_ok=e["score_ok"], score_fail=e["score_fail"],
                    v3=e["stored"]["v3"], v4=e["stored"]["v4"],
                    v3_adj=(e["adjusted"] or {}).get("v3"), v4_adj=(e["adjusted"] or {}).get("v4"),
                    direct=e.get("direct"),
                    orig=_dfn_set(spec, e, b0, adj=False),
                    adj=_dfn_set(spec, e, b1, adj=True) if b1 is not None and e["score_ok"] else None,
                ))  # fmt: skip
            orig_d = [r["orig"]["d_fn_db"] for r in rows]
            adj_d = [r["adj"]["d_fn_db"] for r in rows if r["adj"]]
            cell[opt] = dict(
                best_orig=b0["uid"], best_adj=b1["uid"] if b1 else None,
                max_d_fn_orig_db=max(orig_d), max_d_fn_adj_db=max(adj_d) if adj_d else None,
                n_score_ok=len(ok), restarts=rows,
            )  # fmt: skip
        if set(best) == set(OPTIMISERS):
            (a0, a1), (l0, l1) = best["adam"], best["lbfgs"]
            cell["adam_vs_lbfgs"] = dict(
                orig=_dfn_set(spec, a0, l0, adj=False),
                adj=_dfn_set(spec, a1, l1, adj=True) if a1 and l1 else None,
            )
        res["cases"].setdefault(case, {})[arm] = cell
    return _finite(res)


def summary_md(s: dict[str, Any]) -> str:
    def f(v: Any, fmt: str = ".3f") -> str:
        return "-" if v is None else format(v, fmt)

    lines = [
        "# Global-level profile of the SL2/SL2p endpoints (diagnostic)",
        "",
        "`c*` = -b/h on each endpoint's own training objective along one global dB level "
        "(lines and floor controls; rotor offsets held). `sd` = sqrt(1/h) dB. "
        "Adjusted scores: stored held-out residuals moved by `c*`; best restart re-picked by "
        f"J(c*). Shape-only D_fn: {s['shape_only_label']}.",
        "",
    ]
    for case, arms in s["cases"].items():
        for arm, cell in arms.items():
            lines += [f"## {case} {arm} (V4 orders from {cell['vis_o0_from']})", ""]
            lines += [
                "| unit | dJ(c=0) recon nats | c* dB | sd dB | dJ nats | identity | V3 → adj | "
                "V4 → adj | D_fn → adj dB | shape-only D_fn → adj (diag) | fails |",
                "|---|---:|---:|---:|---:|:-:|---|---|---|---|---|",
            ]
            for opt in OPTIMISERS:
                if opt not in cell:
                    continue
                for r in cell[opt]["restarts"]:
                    a = r["adj"] or {}
                    lines.append(
                        f"| {r['uid']} | {f(r['recon']['dj_nats'], '.3g')} | {f(r['c_star_db'])} "
                        f"| {f(r['sd_db'], '.2g')} | {f(r['dj'], '.4g')} | "
                        f"{'ok' if r['identity_ok'] else 'FAIL'} | {f(r['v3'], '.2f')} → "
                        f"{f(r['v3_adj'], '.2f')} | {f(r['v4'], '.2f')} → {f(r['v4_adj'], '.2f')} "
                        f"| {f(r['orig']['d_fn_db'], '.2f')} → {f(a.get('d_fn_db'), '.2f')} | "
                        f"{f(r['orig']['shape_only_d_fn_db'], '.2f')} → "
                        f"{f(a.get('shape_only_d_fn_db'), '.2f')} | "
                        f"{', '.join(r['score_fail']) or '-'} |"
                    )
            lines.append("")
            for opt in OPTIMISERS:
                if opt in cell:
                    c = cell[opt]
                    lines.append(
                        f"- {opt}: best {c['best_orig']} → {c['best_adj']}; max D_fn "
                        f"{f(c['max_d_fn_orig_db'], '.2f')} → {f(c['max_d_fn_adj_db'], '.2f')} dB; "
                        f"{c['n_score_ok']}/4 scored"
                    )
            av = cell.get("adam_vs_lbfgs")
            if av:
                a = av["adj"] or {}
                lines.append(
                    f"- best Adam vs best L-BFGS D_fn {f(av['orig']['d_fn_db'], '.2f')} → "
                    f"{f(a.get('d_fn_db'), '.2f')} dB (shape-only, diagnostic: "
                    f"{f(av['orig']['shape_only_d_fn_db'], '.2f')} → "
                    f"{f(a.get('shape_only_d_fn_db'), '.2f')})"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def write_summary(out: Path, fits: Path) -> dict[str, Any]:
    s = reduce(out, fits)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "summary.md").write_text(summary_md(s))
    return s


# ── run ─────────────────────────────────────────────────────────────────────


def _push(path: Path) -> None:
    r = subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(path)])
    if r.returncode:
        print(f"!! push {path} failed ({r.returncode})", flush=True)


def _state(out: Path) -> tuple[int, float]:
    files = [p for p in out.rglob("*") if p.is_file()] if out.exists() else []
    return len(files), max((p.stat().st_mtime for p in files), default=0.0)


def _units(arms: dict[str, list[str]], common: dict[str, Any], vis: dict[str, Any]) -> list[Unit]:
    # md2 first: its pool is ~8x larger, so it starts on the first workers
    cases = sorted(arms, key=lambda c: (c != "md2", c))
    return [
        Unit(
            uid=f"{c}__{a}__{o}",
            params=dict(
                case=c, arm=a, optimiser=o, vis_o0=vis[c][0], vis_o0_from=vis[c][1], **common
            ),
        )  # fmt: skip
        for c in cases
        for a in arms[c]
        for o in OPTIMISERS
    ]


def cmd_run(args: argparse.Namespace) -> int:
    for var in THREAD_VARS:
        os.environ[var] = str(args.threads)
    out, fits = Path(args.out), Path(args.fits)
    if args.list:
        for c in REQUIRED:
            for a in REQUIRED[c] + OPTIONAL.get(c, ()):
                for o in OPTIMISERS:
                    print(f"{c}__{a}__{o}")
        return 0
    arms = fetch(fits)  # 1. every input once
    vis = {c: vis_o0(fits, c) for c in arms}
    out.mkdir(parents=True, exist_ok=True)
    (out / "inputs.json").write_text(json.dumps(dict(arms=arms, vis_o0=vis, git=_git()), indent=1))
    from experiments.likelihood_revision import data as D

    for c in arms:  # 2. one-process window prefetch
        for split in ("fit", "heldout"):
            D.load_windows(c, split)
    units = _units(arms, dict(fits=str(fits), threads=args.threads), vis)
    stop = threading.Event()

    def pusher() -> None:
        seen = _state(out)
        while not stop.wait(PUSH_EVERY_S):
            now = _state(out)
            if now != seen:
                _push(out)
                seen = _state(out)

    thread = threading.Thread(target=pusher, daemon=True) if args.push else None
    if thread is not None:
        thread.start()
    try:
        res = run_grid(units, _group_worker, out, jobs=args.jobs, resume=not args.no_resume,
                       blas_threads=args.threads, mp_context="spawn",
                       summary_name="grid_summary.json")  # fmt: skip
        if res.exit_code:
            print(f"!! {res.n_failed} unit(s) failed; no summary", flush=True)
            return res.exit_code
        print(summary_md(write_summary(out, fits)), flush=True)
        return 0
    finally:
        if thread is not None:
            stop.set()
            thread.join()
            _push(out)


def cmd_reduce(args: argparse.Namespace) -> int:
    print(summary_md(write_summary(Path(args.out), Path(args.fits))), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "reduce"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, default=OUT)
        p.add_argument("--fits", type=Path, default=FITS)
        if name == "run":
            p.add_argument("--jobs", type=int, default=4, help="parallel unit processes")
            p.add_argument("--threads", type=int, default=4, help="torch/BLAS threads per process")
            p.add_argument("--no-resume", action="store_true")
            p.add_argument("--list", action="store_true", help="print the unit ids and exit")
            p.add_argument("--push", action="store_true", help="r2sync push as units land")
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_reduce(args)


if __name__ == "__main__":
    raise SystemExit(main())
