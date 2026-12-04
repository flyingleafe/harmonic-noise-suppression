"""Likelihood revision — matched-mean-spectrum amplitude/phase identification
(conditional test; :mod:`experiments.likelihood_revision.matched_modulation`)::

    python scripts/lr_matched_modulation.py run --jobs 6 --threads 2 --push
    python scripts/lr_matched_modulation.py reduce
    python scripts/lr_matched_modulation.py run --list

Cases ``d3hover``, ``md2`` and ``nov18`` use the fit windows of the real
campaign. Each case has ONE fixed physical payload: ``<case>__SL2p__lbfgs__r0``
(``results/likelihood_revision/fits/raw``). The sha256 of each payload is
frozen in :data:`TRUTH_SHA256` and checked on every read. For each condition,
the payload's pedestal for orders 1-20 is replaced by the matched family
(``sigma2_A + sigma2_phi = 0.06``, ``gamma_A = gamma_phi = 0.18 Hz``). Class AM
fractions come from ``matched_modulation.CONDITIONS``. Everything else is
untouched. The renders use the campaign's renderer
(``render_noise``, native rates, the payload's own microphones) on each real
window's label track. Window ``i`` of seed ``s`` has render seed
``SeedSequence([s, 0, i])``, the twin convention. This root does not depend on
the condition. Every render then passes through ``twin.forward_transfer``.
The windows are rendered directly from the modified payload. No
``Fit.from_payload`` is used: on a twin case it measures the AM part again.

Stages of ``run`` (fail-fast; one JSON per unit through :mod:`utils.gridrun`,
skip-if-exists resume):

1. truths: each case's truth JSON must exist and carry the frozen payload
   hash (``r2sync pull`` them first);
2. prefetch: every case's real fit windows are loaded once, in one process;
3. ``prep/raw/prep__<case>.json`` + ``prep/<case>.npz`` are built once per
   case on the REAL fit pool (``data.build_case``). Each prep records the
   campaign's line clusters (``groups.cell_kinds``), the channel
   normalisation, the frame-window map and the visible orders. The visible
   orders come from the fixed pilot record: the truth unit's
   ``readouts.fit_orders``, with line at least 3 dB over the floor and
   ``k <= 20``. Prep also asserts that the
   unit path reproduces the pool's own mic-mean power on the real audio
   (frame alignment). It validates the lag law of every condition on the
   pool's work-grid lags through ``flight_v4._pedestal_lag_t``. The maximum
   normalised difference must be below 1e-10. The law of orders above 20 must
   be bit-identical. Prep records the hashes of unchanged powers and
   nuisance parameters;
4. canary: the seed-0 ``cal02`` unit of every case;
5. all units ``<case>__<cond>__s<seed>``: ``cal02``/``cal98`` on seeds 0-3
   (anchors), ``testA`` ``[.2, .8, .2]`` and ``testB`` ``[.8, .2, .8]`` on
   seeds 4-7. Each unit stores the per-(window, order) lag-one covariances,
   the class means over visible orders and the render seed roots. ``arrays/<uid>.npz``
   holds the small ``Y`` series;
6. ``reduce``: anchors, estimates, the primary criterion -> ``summary.{json,md}``.

``--push`` publishes ``results/likelihood_revision/matched-modulation`` after
every landed unit (checked each minute) and at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.gridrun import Unit, run_grid, unit_path  # noqa: E402

OUT = Path("results/likelihood_revision/matched-modulation")
FITS = Path("results/likelihood_revision/fits")
CASES = ("d3hover", "md2", "nov18")
TRUTH_ARM = "SL2p__lbfgs__r0"
#: Payload sha256 (``twin.payload_sha256``) of each case's fixed truth unit.
TRUTH_SHA256 = {
    "d3hover": "70d3b508a6d1da42ca75a3b6321fa43c45870fb7b5586bbcffbeea75617f4669",
    "md2": "b6685dc36ead3876fbb9daf050ebf53d9a79907b5d9e3e2b2690a0d7aff26015",
    "nov18": "f2948a1f5df735f7eb29cae524b016e259704deace2abb50c08a0421f3df2d43",
}
CAL_SEEDS = (0, 1, 2, 3)
TEST_SEEDS = (4, 5, 6, 7)
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
PUSH_EVERY_S = 60.0


def truth_unit(case: str) -> str:
    return f"{case}__{TRUTH_ARM}"


def seeds_of(cond: str) -> tuple[int, ...]:
    return CAL_SEEDS if cond.startswith("cal") else TEST_SEEDS


def units(cases: list[str]) -> list[Unit]:
    from experiments.likelihood_revision.matched_modulation import CONDITIONS

    return [
        Unit(uid=f"{case}__{cond}__s{seed}", params=dict(case=case, cond=cond, seed=seed))
        for case in cases
        for cond in CONDITIONS
        for seed in seeds_of(cond)
    ]


def _git() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def _threads() -> int:
    n = int(os.environ.get("OMP_NUM_THREADS", "1"))
    import torch

    torch.set_num_threads(n)
    return n


def _truth(case: str, fits: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(record, payload)``: the fixed truth of ``case``, hash-checked, as the
    campaign's twin P reads it (``twin.truth_payload``)."""
    from experiments.likelihood_revision import twin as T

    rec = T.fit_truth(case, truth_unit(case), fits)
    if rec["sha256"] != TRUTH_SHA256[case]:
        raise ValueError(
            f"{rec['path']}: payload sha256 {rec['sha256']}, frozen {TRUTH_SHA256[case]}"
        )
    spec = T.TwinSpec("P", 0, truth=rec["path"], truth_sha256=TRUTH_SHA256[case])
    return rec, T.truth_payload(case, spec)


def _pool_power(wins: list[Any], gain: Any, band_idx: Any) -> tuple[Any, Any]:
    """``(P (n_c, Fb), frame_window (n_c,))``: the mic-mean, channel-normalised
    periodogram of the pool frames (stride ``data.FRAME_STRIDE``: disjoint
    128 ms Hann frames) on the band bins, as ``model.flight_batch`` pools them."""
    import numpy as np

    from experiments.likelihood_revision import data as D

    ps, fws = [], []
    for i, s in enumerate(D._supports(wins)):
        p = np.asarray(s.power, dtype=np.float64)
        sel = np.arange(0, p.shape[1], D.FRAME_STRIDE)
        p = p[:, sel, :] * gain[:, None, :]
        ps.append(p[:, :, band_idx].mean(axis=0))
        fws.append(np.full(sel.size, i, dtype=np.int64))
    return np.concatenate(ps, axis=0), np.concatenate(fws)


def _prep_paths(out: Path, case: str) -> tuple[Path, Path]:
    return unit_path(out / "prep", f"prep__{case}"), out / "prep" / f"{case}.npz"


def _prep_worker(unit: Unit) -> dict[str, Any]:
    t0 = time.time()
    threads = _threads()
    import numpy as np
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import groups as G
    from experiments.likelihood_revision import matched_modulation as MM
    from experiments.likelihood_revision import twin as T
    from experiments.noise_model import flight_v4 as FV
    from experiments.noise_model import spectrum as SP
    from utils.arrays import to_numpy

    case, out = str(unit.params["case"]), Path(unit.params["out"])
    rec, base = _truth(case, Path(unit.params["fits"]))
    row = json.loads(Path(rec["path"]).read_text())
    cc = D.build_case(case, "fit")
    grid = cc.batch.grid
    assert isinstance(grid, SP.FlightGrid)
    freqs = to_numpy(grid.freqs_hz).astype(np.float64)
    band_idx = np.flatnonzero(to_numpy(cc.batch.band).astype(bool))
    kind, index = G.cell_kinds(freqs[band_idx], cc.frame_rps, float(freqs[1] - freqs[0]))
    n_mics = int(cc.batch.n_mics)
    ones = np.ones((n_mics, 1, freqs.size))
    gain = ones[:, 0, :] if cc.gains is None else cc.gains.normalise(ones, freqs)[:, 0, :]

    # frame alignment: the unit path on the REAL audio reproduces the pool
    p_unit, fw = _pool_power(D.load_windows(case, "fit"), gain, band_idx)
    p_pool = to_numpy(cc.batch.power)[:, :, band_idx].mean(axis=0)
    if p_unit.shape != p_pool.shape or not np.array_equal(fw, cc.frame_window):
        raise AssertionError(f"{case}: pool frames {p_pool.shape} vs unit path {p_unit.shape}")
    align_rel = float(np.max(np.abs(p_unit / p_pool - 1.0)))
    if not align_rel < 1e-9:
        raise AssertionError(f"{case}: unit-path power differs from the pool by {align_rel:.3g}")

    k_max = int(base["pool"]["k_max"])
    fo = row["readouts"]["fit_orders"]
    vis = MM.visible_orders(fo["exp"], fo["floor"], k_max)

    # the lag law of every condition on the pool's work-grid lags
    def kern(pay: dict[str, Any]) -> np.ndarray:
        ped = pay["params"]["pedestal"]
        ts = [torch.as_tensor(np.asarray(ped[k], dtype=np.float64)) for k in MM.PED_KEYS[:4]]
        return FV._pedestal_lag_t(grid, *ts).detach().cpu().numpy()

    tau = to_numpy(grid.tau_s_work).astype(np.float64)
    k0 = kern(base)
    analytic = np.exp(MM.TOTAL_S2 * np.expm1(-2.0 * np.pi * MM.GAMMA_HZ * tau))
    conds: dict[str, Any] = {}
    ref = None
    for cond, fr in MM.CONDITIONS.items():
        pay = MM.matched_payload(base, MM.order_fractions(fr))
        kc = kern(pay)
        ref = kc if ref is None else ref
        ped = pay["params"]["pedestal"]
        conds[cond] = dict(
            class_am_fraction=list(fr),
            sigma2_amp=ped["sigma2_amp"][: MM.K_AFFECTED],
            sigma2_phase=ped["sigma2_phase"][: MM.K_AFFECTED],
            width_phase_hz=ped["width_phase_hz"][: MM.K_AFFECTED],
            payload_sha256=T.payload_sha256(pay),
            nuisance_sha256=MM.nuisance_sha256(pay),
            power_sha256=MM.power_sha256(pay),
            kernel_max_norm_diff_vs_cal02=float(np.max(np.abs(kc - ref)) / np.max(np.abs(ref))),
            kernel_max_abs_diff_vs_analytic_k1_20=float(
                np.max(np.abs(kc[: MM.K_AFFECTED] - analytic[None, :]))
            ),
            kernel_above_20_bit_identical=bool(
                np.array_equal(kc[MM.K_AFFECTED :], k0[MM.K_AFFECTED :])
            ),
        )
    nuis, powr = MM.nuisance_sha256(base), MM.power_sha256(base)
    for cond, c in conds.items():
        bad = []
        if not c["kernel_max_norm_diff_vs_cal02"] < MM.KERNEL_TOL:
            bad.append("kernel vs cal02")
        if not c["kernel_max_abs_diff_vs_analytic_k1_20"] < MM.KERNEL_TOL:
            bad.append("kernel vs analytic")
        if not c["kernel_above_20_bit_identical"]:
            bad.append("orders above 20")
        if c["nuisance_sha256"] != nuis or c["power_sha256"] != powr:
            bad.append("nuisance/power identity")
        if bad:
            raise AssertionError(f"{case} {cond}: {', '.join(bad)}")

    _, npz = _prep_paths(out, case)
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, band_idx=band_idx, kind=kind.astype(np.int8),
                        index=index.astype(np.int32), frame_window=fw, gain=gain,
                        freqs=freqs)  # fmt: skip
    return dict(
        uid=unit.uid,
        case=case,
        truth=dict(rec, frozen_sha256=TRUTH_SHA256[case]),
        payload_sha256_truth=TRUTH_SHA256[case],
        nuisance_sha256=nuis,
        power_sha256=powr,
        conditions=conds,
        kernel_tol=MM.KERNEL_TOL,
        n_lags=int(tau.size),
        tau_max_s=float(tau.max()),
        sr_work=int(grid.sr_work),
        k_max=k_max,
        n_mics=n_mics,
        n_frames=int(fw.size),
        n_windows=int(np.unique(fw).size),
        n_band_bins=int(band_idx.size),
        frame_hop_s=float(int(grid.hop) * D.FRAME_STRIDE / D.SR),
        frame_len_s=float(int(grid.n_fft) / D.SR),
        channel_gains=None if cc.gains is None else cc.gains.source,
        alignment_max_rel=align_rel,
        visible_orders=vis.tolist(),
        pilot="truth unit readouts.fit_orders (exp, floor) on the real fit frames",
        threads=threads,
        wall_s=time.time() - t0,
        git=_git(),
    )


def _unit_worker(unit: Unit) -> dict[str, Any]:
    t0 = time.time()
    threads = _threads()
    from dataclasses import replace

    import numpy as np

    from data_processing.noise_model.render import render_noise
    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import matched_modulation as MM
    from experiments.likelihood_revision import twin as T

    case, cond, seed = str(unit.params["case"]), str(unit.params["cond"]), int(unit.params["seed"])
    out = Path(unit.params["out"])
    pj, npz = _prep_paths(out, case)
    prep = json.loads(pj.read_text())
    arr = np.load(npz)
    rec, base = _truth(case, Path(unit.params["fits"]))
    fr = MM.CONDITIONS[cond]
    pay = MM.matched_payload(base, MM.order_fractions(fr))
    sha = T.payload_sha256(pay)
    if sha != prep["conditions"][cond]["payload_sha256"]:
        raise AssertionError(f"{unit.uid}: payload {sha[:12]} differs from prep's")
    if MM.nuisance_sha256(pay) != prep["nuisance_sha256"]:
        raise AssertionError(f"{unit.uid}: nuisance parameters differ from the truth's")
    n_mics = int(pay["n_mics"])
    wins, roots, t_render = [], [], 0.0
    for i, w in enumerate(D.load_windows(case, "fit")):
        root = int(np.random.SeedSequence([seed, 0, i]).generate_state(1)[0])
        tr = time.time()
        audio = render_noise(pay, np.asarray(w.rps, dtype=np.float64), sr=int(w.sr),
                             n_mics=n_mics, seed=root)  # fmt: skip
        audio = T.forward_transfer(np.asarray(audio, dtype=np.float64), int(w.sr))
        t_render += time.time() - tr
        if audio.shape != w.audio.shape or not np.all(np.isfinite(audio)):
            raise ValueError(f"render of {w.name}: {audio.shape} vs {w.audio.shape}")
        wins.append(replace(w, audio=audio))
        roots.append(root)
    p, fw = _pool_power(wins, arr["gain"], arr["band_idx"])
    if not np.array_equal(fw, arr["frame_window"]):
        raise AssertionError(f"{unit.uid}: frame map differs from prep's")
    orders = list(range(1, MM.K_AFFECTED + 1))
    y, kc = MM.cluster_log_power(p, arr["kind"], arr["index"], orders)
    c1, n_pairs, n_valid = MM.chain_lag1(y, fw)
    cls = MM.class_means(c1, orders, prep["visible_orders"])
    a_dir = out / "arrays"
    a_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a_dir / f"{unit.uid}.npz", y=y.astype(np.float32),
                        cluster_bins=kc.astype(np.int16), frame_window=fw)  # fmt: skip
    return dict(
        uid=unit.uid,
        case=case,
        cond=cond,
        seed=seed,
        class_am_fraction=list(fr),
        truth_unit=rec["unit"],
        truth_sha256=rec["sha256"],
        payload_sha256=sha,
        render_seed_roots=roots,
        reference="cluster bin count K_qk; chain mean over valid frames subtracted",
        classes=cls,
        c1=np.where(np.isfinite(c1), c1, np.nan).tolist(),
        n_pairs=n_pairs.tolist(),
        n_valid=n_valid.tolist(),
        render_s=t_render,
        wall_s=time.time() - t0,
        maxrss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        threads=threads,
        git=_git(),
    )


# ── reduce ───────────────────────────────────────────────────────────────────


def _load(dir_: Path) -> dict[str, dict[str, Any]]:
    raw = dir_ / "raw"
    return {p.stem: json.loads(p.read_text()) for p in sorted(raw.glob("*.json"))}


def _sd(x: list[float]) -> float | None:
    import numpy as np

    return float(np.std(x, ddof=1)) if len(x) > 1 else None


def reduce(out: Path, cases: list[str]) -> dict[str, Any]:
    import numpy as np

    from experiments.likelihood_revision import matched_modulation as MM

    rows = _load(out)
    preps = _load(out / "prep")
    expected = [u.uid for u in units(cases)]
    missing = [uid for uid in expected if uid not in rows]
    errors = sorted(p.stem for p in (out / "raw").glob("*.err")) if (out / "raw").is_dir() else []
    res: dict[str, Any] = dict(
        test=(
            "matched mean spectrum: orders 1-20 at sigma2_A + sigma2_phi = 0.06, "
            "gamma_A = gamma_phi = 0.18 Hz; observable = lag-one covariance of the "
            "log cluster power, 128 ms disjoint frames; two-anchor bounded LS"
        ),
        scope=(
            "conditional identification on renders with every other parameter "
            "known; not A1-A4, not recovery on real audio"
        ),
        units_expected=len(expected),
        units_missing=missing,
        unit_errors=errors,
        waived=[],
        cases={},
    )
    wall = [r["wall_s"] for r in rows.values()] + [p["wall_s"] for p in preps.values()]
    res["cpu_wall_s_total"] = float(sum(wall))
    res["max_unit_rss_gib"] = max((r.get("maxrss_gib", 0.0) for r in rows.values()), default=None)
    for case in cases:
        prep = preps.get(f"prep__{case}")
        cr: dict[str, Any] = dict(prep=None if prep is None else dict(
            truth_unit=prep["truth"]["unit"], truth_sha256=prep["payload_sha256_truth"],
            nuisance_sha256=prep["nuisance_sha256"], power_sha256=prep["power_sha256"],
            visible_orders=prep["visible_orders"], alignment_max_rel=prep["alignment_max_rel"],
            n_windows=prep["n_windows"], n_frames=prep["n_frames"], n_lags=prep["n_lags"],
            kernel={c: dict(norm_diff=v["kernel_max_norm_diff_vs_cal02"],
                            analytic_diff=v["kernel_max_abs_diff_vs_analytic_k1_20"],
                            above20_identical=v["kernel_above_20_bit_identical"],
                            nuisance_identical=v["nuisance_sha256"] == prep["nuisance_sha256"],
                            powers_identical=v["power_sha256"] == prep["power_sha256"])
                    for c, v in prep["conditions"].items()},
        ))  # fmt: skip
        have = {(r["cond"], r["seed"]): r for r in rows.values() if r["case"] == case}
        roots = {s: {tuple(r["render_seed_roots"]) for (c, s2), r in have.items() if s2 == s}
                 for s in CAL_SEEDS + TEST_SEEDS}  # fmt: skip
        cr["seed_roots_shared_across_conditions"] = all(len(v) <= 1 for v in roots.values())
        chains = {(c, s): tuple(x["n_chains"] for x in r["classes"]) for (c, s), r in have.items()}
        cr["chain_sets_identical"] = len(set(chains.values())) <= 1
        classes = []
        for ci, (lo, hi) in enumerate(MM.CLASSES):
            name = f"{lo}-{hi}"

            def m_of(cond: str, seed: int, ci: int = ci, have: dict = have) -> float | None:
                r = have.get((cond, seed))
                return None if r is None else r["classes"][ci]["m"]

            m0s = [m_of("cal02", s) for s in CAL_SEEDS]
            m1s = [m_of("cal98", s) for s in CAL_SEEDS]
            any_row = next(iter(have.values()), None)
            info = any_row["classes"][ci] if any_row else dict(n_chains=0, orders=[])
            c = dict(cls=name, retained_orders=info["orders"], retained_chains=info["n_chains"])
            if any(m is None for m in m0s + m1s):
                c.update(status="unidentifiable" if any_row and info["n_chains"] == 0
                         else "missing", reason="no visible order / missing anchor units")  # fmt: skip
                classes.append(c)
                continue
            a0 = [float(m) for m in m0s if m is not None]
            a1 = [float(m) for m in m1s if m is not None]
            d = [b - a for a, b in zip(a0, a1, strict=True)]
            m0, m1 = float(np.mean(a0)), float(np.mean(a1))
            sd_d = _sd(d)
            c.update(m0_seeds=a0, m1_seeds=a1, m0=m0, m1=m1, contrast=m1 - m0,
                     contrast_seed_sd=sd_d, contrast_se=None if sd_d is None else sd_d / 2.0,
                     m0_seed_sd=_sd(a0), m1_seed_sd=_sd(a1))  # fmt: skip
            if not m1 - m0 > 0.0:
                c.update(status="unidentifiable", reason="nonpositive AM-minus-PM contrast")
                classes.append(c)
                continue
            est, fh, ft = [], [], []
            for cond in ("testA", "testB"):
                for s in TEST_SEEDS:
                    m = m_of(cond, s)
                    if m is None:
                        continue
                    f = MM.CONDITIONS[cond][ci]
                    e = MM.estimate(m, m0, m1)
                    est.append(dict(cond=cond, seed=s, f_true=f, m_obs=m, **e))
                    fh.append(e["f_hat"])
                    ft.append(f)
            pr = MM.primary(fh, ft) if fh else None
            hi_c = "testA" if MM.CONDITIONS["testA"][ci] > 0.5 else "testB"
            lo_c = "testB" if hi_c == "testA" else "testA"
            by = {(e["cond"], e["seed"]): e["f_hat"] for e in est}
            paired = [by[(hi_c, s)] - by[(lo_c, s)] for s in TEST_SEEDS
                      if (hi_c, s) in by and (lo_c, s) in by]  # fmt: skip
            c.update(
                status="estimated" if len(fh) == 2 * len(TEST_SEEDS) else "incomplete",
                estimates=est,
                n_estimates=len(fh),
                n_clipped=sum(1 for e in est if e["clipped"]),
                primary=pr,
                paired_seed_diff=dict(
                    truth=0.6,
                    values=paired,
                    mean=float(np.mean(paired)) if paired else None,
                    sd=_sd(paired),
                ),  # fmt: skip
                f_hat_seed_sd={
                    cond: _sd([by[(cond, s)] for s in TEST_SEEDS if (cond, s) in by])
                    for cond in ("testA", "testB")
                },  # fmt: skip
            )
            classes.append(c)
        cr["classes"] = classes
        res["cases"][case] = cr
    flags = [
        c.get("primary", {}) and c["primary"]["pass_"]
        for cr in res["cases"].values()
        for c in cr["classes"]
    ]
    res["primary_pass_count"] = f"{sum(bool(x) for x in flags)}/{len(flags)}"
    return res


def summary_md(s: dict[str, Any]) -> str:
    def f(v: Any, nd: int = 3) -> str:
        return "—" if v is None else f"{v:.{nd}f}" if isinstance(v, float) else str(v)

    lines = [
        "# Matched-modulation identification (conditional)",
        "",
        s["test"] + ".",
        f"Scope: {s['scope']}.",
        "",
        f"Units missing: {len(s['units_missing'])}; unit errors: {len(s['unit_errors'])}; "
        f"waived: none. Primary passes: {s['primary_pass_count']} (constant f = 0.5: MAE 0.3).",
        f"CPU wall total {s['cpu_wall_s_total'] / 3600:.2f} unit-hours; max unit RSS "
        f"{f(s['max_unit_rss_gib'], 2)} GiB.",
        "",
        "| case | class | orders (chains) | m0 ± sd | m1 ± sd | contrast (se) | median abs err | "
        "correct side | clipped | paired diff (0.6) mean ± sd | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for case, cr in s["cases"].items():
        for c in cr["classes"]:
            pr = c.get("primary") or {}
            pd = c.get("paired_seed_diff") or {}
            verdict = ("pass" if pr.get("pass_") else "fail") if pr else c.get("status", "missing")
            lines.append(
                f"| {case} | {c['cls']} | {c['retained_orders']} ({c['retained_chains']}) | "
                f"{f(c.get('m0'), 4)} ± {f(c.get('m0_seed_sd'), 4)} | "
                f"{f(c.get('m1'), 4)} ± {f(c.get('m1_seed_sd'), 4)} | "
                f"{f(c.get('contrast'), 4)} ({f(c.get('contrast_se'), 4)}) | "
                f"{f(pr.get('median_abs_err'))} | {pr.get('correct_side', '—')}/"
                f"{pr.get('n', '—')} | {c.get('n_clipped', '—')} | "
                f"{f(pd.get('mean'))} ± {f(pd.get('sd'))} | {verdict} |"
            )
    lines += ["", "## Matching checks", ""]
    for case, cr in s["cases"].items():
        p = cr["prep"]
        if p is None:
            lines.append(f"- {case}: prep missing")
            continue
        worst = max(v["norm_diff"] for v in p["kernel"].values())
        ident = all(v["nuisance_identical"] and v["powers_identical"] and v["above20_identical"]
                    for v in p["kernel"].values())  # fmt: skip
        lines.append(
            f"- {case}: truth {p['truth_unit']} sha256 {p['truth_sha256'][:12]}; max normalised "
            f"kernel difference {worst:.2e} over {p['n_lags']} work-grid lags; powers, nuisance "
            f"and orders > 20 identical: {ident}; seed roots shared across conditions: "
            f"{cr['seed_roots_shared_across_conditions']}; chain sets identical: "
            f"{cr['chain_sets_identical']}; frame alignment {p['alignment_max_rel']:.1e}; "
            f"visible orders <= 20: {p['visible_orders']}"
        )
    lines += ["", "## Estimates (f_true: f_hat [unclipped])", ""]
    for case, cr in s["cases"].items():
        for c in cr["classes"]:
            if "estimates" not in c:
                continue
            est = ", ".join(
                f"{e['f_true']:.1f}: {f(e['f_hat'], 2)} [{f(e['f_unclipped'], 2)}]"
                for e in c["estimates"]
            )
            lines.append(f"- {case} {c['cls']}: {est}")
    return "\n".join(lines) + "\n"


def write_summary(out: Path, cases: list[str]) -> dict[str, Any]:
    s = reduce(out, cases)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "summary.md").write_text(summary_md(s))
    return s


# ── run ──────────────────────────────────────────────────────────────────────


def _push(path: Path) -> None:
    r = subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(path)])
    if r.returncode:
        print(f"!! push {path} failed ({r.returncode})", flush=True)


def _state(out: Path) -> tuple[int, float]:
    files = [p for p in out.rglob("*") if p.is_file()] if out.exists() else []
    return len(files), max((p.stat().st_mtime for p in files), default=0.0)


def cmd_run(args: argparse.Namespace) -> int:
    for var in THREAD_VARS:
        os.environ[var] = str(args.threads)
    out, cases = Path(args.out), list(args.cases)
    common = dict(out=str(out), fits=str(args.fits))
    prep_units = [Unit(uid=f"prep__{c}", params=dict(case=c, **common)) for c in cases]
    all_units = [Unit(u.uid, dict(u.params, **common)) for u in units(cases)]
    if args.list:
        for u in prep_units + all_units:
            print(u.uid)
        return 0
    for case in cases:  # 1. truths, before any compute
        rec, _ = _truth(case, Path(args.fits))
        print(f"truth {case}: {rec['unit']} sha256 {rec['sha256']}", flush=True)
    from experiments.likelihood_revision import data as D

    for case in cases:  # 2. one-process prefetch
        D.load_windows(case, "fit")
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
    resume = not args.no_resume
    code = 0
    try:
        stages = [
            ("prep", prep_units, _prep_worker, out / "prep", min(len(cases), args.jobs)),
            ("canary", [u for u in all_units if u.uid.endswith("__cal02__s0")], _unit_worker,
             out, min(len(cases), args.jobs)),
            ("units", all_units, _unit_worker, out, args.jobs),
        ]  # fmt: skip
        for name, us, worker, dir_, jobs in stages:
            res = run_grid(us, worker, dir_, jobs=jobs, resume=resume, blas_threads=args.threads,
                           mp_context="spawn", summary_name="grid_summary.json")  # fmt: skip
            if res.exit_code:
                print(f"!! stage {name}: {res.n_failed} unit(s) failed; stopping", flush=True)
                code = res.exit_code
                break
        s = write_summary(out, cases)
        print(summary_md(s), flush=True)
    finally:
        if thread is not None:
            stop.set()
            thread.join()
            _push(out)
    return code


def cmd_reduce(args: argparse.Namespace) -> int:
    s = write_summary(Path(args.out), list(args.cases))
    print(summary_md(s), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "reduce"):
        p = sub.add_parser(name)
        p.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
        p.add_argument("--out", type=Path, default=OUT)
        p.add_argument("--fits", type=Path, default=FITS)
        if name == "run":
            p.add_argument("--jobs", type=int, default=6, help="parallel unit processes")
            p.add_argument("--threads", type=int, default=2, help="BLAS/torch threads per process")
            p.add_argument("--no-resume", action="store_true")
            p.add_argument("--list", action="store_true", help="print the unit ids and exit")
            p.add_argument("--push", action="store_true", help="r2sync push as units land")
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_reduce(args)


if __name__ == "__main__":
    raise SystemExit(main())
