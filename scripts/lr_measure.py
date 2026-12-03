#!/usr/bin/env python
"""Likelihood revision — structure measurements and the amplitude module
(``docs/experiments/likelihood-revision.md`` § Structure measurements, P1a, P3a-c)::

    python scripts/lr_measure.py run --cases md2 d3set nov18 --jobs 8
    python scripts/lr_measure.py summarize

Units (:mod:`utils.gridrun`, one JSON each under ``<out>/raw/``): case x source
(``real`` fit windows, twins ``A``/``B``/``C`` at ``--seed``) x measurement
(``ma`` M-a microphones, ``mc`` M-c mirror cells, ``md`` M-d order factor,
``e1``/``e2``/``e3`` the amplitude estimators). A first ``prep`` grid loads or
renders each (case, source)'s windows once into ``--cache`` (not published).
``summarize`` writes ``<out>/summary.{json,md}``: the P1a, P3a, P3b, P3c verdict
tables (value, threshold, pass/fail, per case), the E1/E2/E3 comparison per
case, source and order group (truth beside the twins), gate usage and the
measured ``M_eff/M`` per octave. The job publishes ``<out>`` with
``scripts/r2sync.py push``.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.gridrun import Unit, add_gridrun_args, run_grid  # noqa: E402

OUT = Path("results/likelihood_revision/structure")
CACHE = Path("results/likelihood_revision/structure_cache")
CASES = ("md2", "d3set", "nov18")
SOURCES = ("real", "A", "B", "C")
MEASUREMENTS = ("ma", "mc", "md", "e1", "e2", "e3")
GROUPS = ("1-3", "4-8", "9-20", "21-40", ">=41")
#: Prediction thresholds (spec § Predictions).
P1A_RANK1 = 0.8
P1A_MEFF = 0.3
P3A_S2_FACTOR = 1.5
P3A_GAMMA_FACTOR = 2.0
P3A_C_MAX = 0.01
P3C_SHARE = 0.7
#: P3b reads a sign; it passes when the sign is right by at least this many SEs.
P3B_Z = 2.0


def _git() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _finite(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _finite(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_finite(v) for v in o]
    if isinstance(o, np.ndarray):
        return _finite(o.tolist())
    if isinstance(o, bool | np.bool_):
        return bool(o)
    if isinstance(o, int | np.integer):
        return int(o)
    if isinstance(o, float | np.floating):
        return float(o) if math.isfinite(float(o)) else None
    return o


# ── windows ─────────────────────────────────────────────────────────────────


def _cache_path(cache: Path, case: str, source: str, seed: int) -> Path:
    tag = "real" if source == "real" else f"twin{source}_s{seed}"
    return cache / f"{case}__{tag}.npz"


def _load(cache: Path, case: str, source: str, seed: int) -> list[Any]:
    from experiments.likelihood_revision.data import Window

    with np.load(_cache_path(cache, case, source, seed)) as z:
        return [
            Window(
                case,
                "fit",
                str(z["recording"]),
                float(t0),
                float(z["dur"][i]),
                int(z["sr"]),
                z["audio"][i],
                z["rps"][i],
                str(z["names"][i]),
            )  # fmt: skip
            for i, t0 in enumerate(z["t0"])
        ]


def _prep_worker(unit: Unit) -> dict[str, Any]:
    from experiments.likelihood_revision.data import load_windows
    from experiments.likelihood_revision.twin import TwinSpec

    p = unit.params
    case, source, seed = p["case"], p["source"], int(p["seed"])
    path = _cache_path(Path(p["cache"]), case, source, seed)
    t0 = time.time()
    if source == "real":
        # fetch the incumbent payload here, once per case, before the twin preps
        # read it concurrently (data.fetch_input downloads without a lock)
        from experiments.likelihood_revision.twin import incumbent_payload

        incumbent_payload(case)
    if not path.is_file():
        twin = None if source == "real" else TwinSpec(source, seed)
        wins = load_windows(case, "fit", twin=twin)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            audio=np.stack([w.audio for w in wins]),
            rps=np.stack([w.rps for w in wins]),
            t0=np.array([w.t0 for w in wins]),
            dur=np.array([w.dur for w in wins]),
            sr=np.int64(wins[0].sr),
            recording=np.str_(wins[0].recording),
            names=np.array([w.name for w in wins]),
        )
        tmp.replace(path)
    return dict(case=case, source=source, seed=seed, path=str(path), wall_s=time.time() - t0)


# ── measurements ────────────────────────────────────────────────────────────


def _truth(
    case: str, source: str, seed: int, groups: list[dict[str, Any]], k_top: int
) -> tuple[list[dict[str, Any]], str]:
    """Per group: the rendered twin payload's (:func:`twin.truth_payload`, the
    payload :func:`twin.render_windows` draws before :func:`twin.forward_transfer`)
    median ``sigma2_amp`` / ``gamma_amp_hz`` over the orders the estimator used
    (all of the group's orders <= ``k_top`` when it reports none); and that
    payload's sha256."""
    from experiments.likelihood_revision import structure as ST
    from experiments.likelihood_revision import twin as TW

    pay = TW.truth_payload(case, TW.TwinSpec(source, seed))
    ped = pay["params"]["pedestal"]
    s2 = np.asarray(ped["sigma2_amp"], dtype=np.float64)
    ga = np.asarray(ped["gamma_amp_hz"], dtype=np.float64)
    out = []
    for gi, g in enumerate(groups):
        lo, hi = ST.ORDER_GROUPS[gi]
        ks = g.get("orders") or list(range(lo, min(hi or 10**9, k_top, s2.size) + 1))
        ks = [k for k in ks if 1 <= k <= s2.size]
        out.append(
            dict(
                group=g["group"],
                sigma2_A=float(np.median(s2[np.asarray(ks) - 1])) if ks else None,
                gamma_A_hz=float(np.median(ga[np.asarray(ks) - 1])) if ks else None,
                orders=ks,
            )
        )
    return out, TW.payload_sha256(pay)


def _measure_worker(unit: Unit) -> dict[str, Any]:
    from experiments.likelihood_revision import am_module as AM
    from experiments.likelihood_revision import structure as ST

    p = unit.params
    case, source, meas, seed = p["case"], p["source"], p["measurement"], int(p["seed"])
    wins = _load(Path(p["cache"]), case, source, seed)
    band = ST.CASE_BAND_HZ[case]
    t0 = time.time()
    fn = {
        "ma": ST.spatial_structure,
        "mc": ST.mirror_cells,
        "md": ST.order_factor,
        "e1": AM.estimate_e1,
        "e2": AM.estimate_e2,
        "e3": AM.e3_estimate,
    }[meas]
    res = fn(wins, band)
    rec: dict[str, Any] = dict(
        case=case,
        source=source,
        seed=seed if source != "real" else None,
        measurement=meas,
        n_windows=len(wins),
        n_mics=int(np.atleast_2d(wins[0].audio).shape[0]),
        sr=int(wins[0].sr),
        band_hz=list(band),
        result=res,
        git=p["git"],
    )
    if source != "real":
        # the gates read the analysed audio's own local floor (no planted reference)
        rec["twin_audio"] = "twin.render_windows: truth_payload rendered, then forward_transfer"
    if meas in ("e1", "e2", "e3") and source != "real":
        k_top = min(ST.k_max_for(ST.frame_rps(w.rps, w.audio.shape[-1]), band) for w in wins)
        rec["truth"], rec["truth_payload_sha256"] = _truth(case, source, seed, res["groups"], k_top)
    rec["wall_s"] = time.time() - t0
    return _finite(rec)


# ── summary ─────────────────────────────────────────────────────────────────


def _index(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(r["case"], r["source"], r["measurement"]): r for r in rows if "measurement" in r}


def _f(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 10 ** (-nd) or abs(v) >= 1e4):
            return f"{v:.2e}"
        return f"{v:.{nd}f}"
    return str(v)


def _pm(v: Any, se: Any, nd: int = 3) -> str:
    return _f(v, nd) if se is None else f"{_f(v, nd)} ± {_f(se, nd)}"


def _ma_row(r: dict[str, Any] | None, kind: str, key: str) -> dict[str, Any] | None:
    if r is None or not r["result"].get("interpretable"):
        return None
    return next((x for x in r["result"]["rows"] if x["kind"] == kind and x["key"] == key), None)


def _p1a(ix: dict, cases: list[str]) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        r = ix.get((case, "real", "ma"))
        if r is None:
            continue
        if not r["result"].get("interpretable"):
            out.append(
                dict(
                    case=case,
                    item="all",
                    value=None,
                    threshold=None,
                    verdict="not interpretable: " + r["result"]["reason"],
                )
            )
            continue
        line = _ma_row(r, "line", "k<=20")
        v = line["rank1_share"] if line else None
        in_pred = case in ("md2", "nov18")
        out.append(dict(case=case, item="line k<=20 rank-one share", value=v, threshold=f">= {P1A_RANK1}",
                        verdict=("pass" if v is not None and v >= P1A_RANK1 else "fail") if in_pred else "(not in P1a)"))  # fmt: skip
        gap = _ma_row(r, "gap", "f>=1000")
        v = gap["m_eff_over_m"] if gap else None
        if case != "md2":
            verdict = "(not in P1a)"
        elif gap is None:
            verdict = "no data: no gap cells >= 1 kHz under the group rule"
        else:
            verdict = "pass" if v is not None and v >= P1A_MEFF else "fail"
        out.append(
            dict(
                case=case,
                item="gap >= 1 kHz M_eff/M",
                value=v,
                threshold=f">= {P1A_MEFF}",
                verdict=verdict,
            )
        )
    return out


def _group_pass(source: str, est: dict[str, Any], tru: dict[str, Any]) -> bool | None:
    s2 = est.get("sigma2_A")
    if s2 is None:
        return None
    if source == "C":
        return s2 <= P3A_C_MAX
    if (
        tru.get("sigma2_A") in (None, 0)
        or tru.get("gamma_A_hz") in (None, 0)
        or est.get("gamma_A_hz") is None
    ):
        return None
    rs = s2 / tru["sigma2_A"]
    rg = est["gamma_A_hz"] / tru["gamma_A_hz"]
    return (1 / P3A_S2_FACTOR <= rs <= P3A_S2_FACTOR) and (
        1 / P3A_GAMMA_FACTOR <= rg <= P3A_GAMMA_FACTOR
    )


def _p3a(ix: dict, cases: list[str]) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        for src in ("A", "B", "C"):
            for meas in ("e1", "e2"):
                r = ix.get((case, src, meas))
                if r is None:
                    continue
                passes = []
                for g, t in zip(r["result"]["groups"], r["truth"], strict=True):
                    if g.get("n_series"):
                        passes.append(_group_pass(src, g, t))
                ok = [p for p in passes if p is not None]
                thr = (
                    f"sigma2_A <= {P3A_C_MAX}"
                    if src == "C"
                    else f"sigma2_A x{P3A_S2_FACTOR}, gamma_A x{P3A_GAMMA_FACTOR}"
                )
                out.append(dict(case=case, twin=src, estimator=meas.upper(), groups_pass=sum(ok), groups=len(ok),
                                threshold=thr, verdict="no data" if not ok else ("pass" if all(ok) else "fail")))  # fmt: skip
    return out


def _mc_pooled(r: dict[str, Any] | None, subset: str) -> dict[str, Any] | None:
    if r is None:
        return None
    return next((x for x in r["result"]["pooled"] if x["subset"] == subset and x.get("n")), None)


def _p3b(ix: dict, cases: list[str]) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        for src, subset, sign, want in (
            ("B", "k<=12", 1.0, "I > Q"),
            ("C", "k<=12", -1.0, "I < Q"),
            ("real", "k>=8", -1.0, "Q > I"),
        ):
            p = _mc_pooled(ix.get((case, src, "mc")), subset)
            if p is None:
                out.append(
                    dict(
                        case=case,
                        source=src,
                        subset=subset,
                        value=None,
                        se=None,
                        threshold=want,
                        verdict="no data",
                    )
                )
                continue
            d, se = p["i_minus_q"], p["i_minus_q_se"]
            z = sign * d / se if se else None
            verdict = (
                "pass"
                if z is not None and z >= P3B_Z
                else ("sign right, < 2 SE" if (d or 0) * sign > 0 else "fail")
            )
            out.append(dict(case=case, source=src, subset=subset, value=d, se=se, n=p["n"],
                            inphase=p["inphase_excess"], quadrature=p["quadrature_excess"], threshold=want, verdict=verdict))  # fmt: skip
    return out


def _p3c(ix: dict, cases: list[str]) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        r = ix.get((case, "real", "md"))
        if r is None:
            continue
        res = r["result"]
        if not res.get("interpretable"):
            out.append(
                dict(
                    case=case,
                    value=None,
                    threshold=f">= {P3C_SHARE}",
                    verdict="not interpretable: " + res["reason"],
                    gates=res["gates"],
                )
            )
            continue
        v = res["share_k"]
        out.append(dict(case=case, value=v, se=res["share_k_se"], free=res["share_free"], raw=res["share_k_raw"],
                        threshold=f">= {P3C_SHARE}", verdict="pass" if v >= P3C_SHARE else "fail", gates=res["gates"]))  # fmt: skip
    return out


def _comparison(ix: dict, cases: list[str]) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        for src in SOURCES:
            per = {m: ix.get((case, src, m)) for m in ("e1", "e2", "e3")}
            if not any(per.values()):
                continue
            truth = next((r["truth"] for r in per.values() if r and r.get("truth")), None)
            for gi, lab in enumerate(GROUPS):
                row: dict[str, Any] = dict(case=case, source=src, group=lab)
                if truth:
                    row["truth"] = dict(
                        sigma2_A=truth[gi]["sigma2_A"], gamma_A_hz=truth[gi]["gamma_A_hz"]
                    )
                for m, r in per.items():
                    g = r["result"]["groups"][gi] if r else {}
                    n = g.get("n_series", g.get("n_tracks", 0))
                    if not n:
                        row[m] = None
                        continue
                    if m == "e3":
                        flag = bool(g.get("clipped") or g.get("edge"))
                    else:
                        ab = g.get("at_bound") or {}
                        flag = bool(ab.get("sigma2") or ab.get("gamma"))
                    row[m] = {
                        k: g.get(k)
                        for k in ("sigma2_A", "sigma2_A_se", "gamma_A_hz", "gamma_A_hz_se")
                    } | dict(n=n, flag=flag)
                out.append(row)
    return out


def _gates(ix: dict, cases: list[str]) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        for src in SOURCES:
            row: dict[str, Any] = dict(case=case, source=src)
            r = ix.get((case, src, "mc"))
            if r:
                g = r["result"]["gates"]
                row["mc"] = dict(passed=g["triples_pass"], in_band=g["triples_in_band"], isolated=g["triples_isolated"],
                                 strong=g["triples_strong"], fraction=g["usable_fraction"])  # fmt: skip
            r = ix.get((case, src, "md"))
            if r:
                g = r["result"]["gates"]
                row["md"] = dict(
                    used=g["used"],
                    candidates=g["candidates"],
                    isolated=g["isolated"],
                    units=g["units"],
                )
            for m, a, b in (
                ("e1", "passed", "candidates"),
                ("e2", "passed", "candidates"),
                ("e3", "used_tracks", "candidate_tracks"),
            ):
                r = ix.get((case, src, m))
                if r:
                    row[m] = dict(
                        passed=r["result"]["gates"][a], candidates=r["result"]["gates"][b]
                    )
            if len(row) > 2:
                out.append(row)
    return out


def _meff_octaves(ix: dict, cases: list[str]) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        r = ix.get((case, "real", "ma"))
        if r is None or not r["result"].get("interpretable"):
            continue
        for kind in ("line", "gap"):
            vals = {
                x["key"]: (x["m_eff_over_m"], x["rank1_share"])
                for x in r["result"]["rows"]
                if x["kind"] == kind and x["key"].startswith("oct")
            }
            out.append(dict(case=case, kind=kind, n_mics=r["result"]["n_mics"], octaves=vals))
    return out


def carried_rows(carry: Path | None, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The REAL-data units of an earlier output ``carry`` (``<carry>/raw``) that
    ``rows`` lacks, unchanged, each tagged ``carried_from`` (twins are never carried)."""
    if carry is None:
        return []
    have = set(_index(rows))
    out = []
    for p in sorted((Path(carry) / "raw").glob("*.json")):
        r = json.loads(p.read_text())
        key = (r.get("case"), r.get("source"), r.get("measurement"))
        if r.get("source") == "real" and "measurement" in r and key not in have:
            out.append(r | dict(carried_from=str(carry)))
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ix = _index(rows)
    cases = [c for c in CASES if any(k[0] == c for k in ix)] + sorted(
        {k[0] for k in ix} - set(CASES)
    )
    carried = [r for r in rows if r.get("carried_from")]
    return _finite(
        dict(
            n_units=len(ix),
            cases=cases,
            git=sorted({str(r["git"]) for r in rows if r.get("git") and not r.get("carried_from")}),
            carried=sorted(f"{r['case']}/{r['source']}/{r['measurement']}" for r in carried),
            carried_from=sorted({str(r["carried_from"]) for r in carried}),
            carried_git=sorted({str(r["git"]) for r in carried if r.get("git")}),
            P1a=_p1a(ix, cases),
            P3a=_p3a(ix, cases),
            P3b=_p3b(ix, cases),
            P3c=_p3c(ix, cases),
            comparison=_comparison(ix, cases),
            gates=_gates(ix, cases),
            meff_octaves=_meff_octaves(ix, cases),
            missing=[
                f"{c}/{s}/{m}"
                for c in cases
                for s in SOURCES
                for m in MEASUREMENTS
                if (c, s, m) not in ix
            ],
        )
    )


def _est_cell(e: dict[str, Any] | None, key: str) -> str:
    if not e:
        return "—"
    return _pm(e.get(key), e.get(key + "_se")) + (" †" if e.get("flag") else "")


def render_md(s: dict[str, Any]) -> str:
    cset = set(s.get("carried") or [])

    def cm(case: str, src: str, *meas: str) -> str:
        """`` ‡`` when any of ``meas`` of (case, src) is a carried unit."""
        return " ‡" if any(f"{case}/{src}/{m}" in cset for m in meas) else ""

    L = ["# Likelihood revision — structure measurements", ""]
    L.append(f"Units {s['n_units']} · cases {', '.join(s['cases'])} · git {', '.join(x[:12] for x in s['git'])}"
             + (f" · missing {', '.join(s['missing'])}" if s["missing"] else ""))  # fmt: skip
    if cset:
        L += ["", f"‡ = real-data unit carried unchanged from {', '.join(s['carried_from'])} "
              f"(git {', '.join(x[:12] for x in s['carried_git'])}), not re-measured in this run."]  # fmt: skip
    L += [
        "",
        "## P1a — microphones (real fit windows, M-a)",
        "",
        "| case | item | value | threshold | verdict |",
        "|---|---|--:|---|---|",
    ]
    for r in s["P1a"]:
        L.append(
            f"| {r['case']}{cm(r['case'], 'real', 'ma')} | {r['item']} | {_f(r['value'])} | {r['threshold'] or '—'} | {r['verdict']} |"
        )
    L += [
        "",
        "## P3a — amplitude recovery on twins (E1, E2)",
        "",
        "| case | twin | est | groups passing | threshold | verdict |",
        "|---|---|---|--:|---|---|",
    ]
    for r in s["P3a"]:
        L.append(
            f"| {r['case']} | {r['twin']} | {r['estimator']} | {r['groups_pass']}/{r['groups']} | {r['threshold']} | {r['verdict']} |"
        )
    L += ["", "## P3b — mirror cells (I − Q relative to the centre cell, offsets 1–3 pooled)", "",
          "Offset j bins probes modulation at j × 7.8 Hz: an amplitude OU of γ_A ≪ 7.8 Hz keeps its "
          "sidebands in the centre cell, so the in-phase part sees only fast amplitude modulation. "
          "Pass = right sign by ≥ 2 SE.", "",
          "| case | source | orders | I − Q | in-phase excess | quadrature excess | n | expected | verdict |", "|---|---|---|--:|--:|--:|--:|---|---|"]  # fmt: skip
    for r in s["P3b"]:
        L.append(f"| {r['case']} | {r['source']}{cm(r['case'], r['source'], 'mc')} | {r['subset']} | {_pm(r['value'], r['se'], 5)} | {_f(r.get('inphase'), 5)} | "
                 f"{_f(r.get('quadrature'), 5)} | {r.get('n', '—')} | {r['threshold']} | {r['verdict']} |")  # fmt: skip
    L += ["", "## P3c — order factor ∝ k (real, M-d)", "", "| case | share ∝ k | free factor | raw ∝ k | orders used / candidates | units | threshold | verdict |",
          "|---|--:|--:|--:|--:|--:|---|---|"]  # fmt: skip
    for r in s["P3c"]:
        g = r.get("gates") or {}
        L.append(f"| {r['case']}{cm(r['case'], 'real', 'md')} | {_pm(r['value'], r.get('se'))} | {_f(r.get('free'))} | {_f(r.get('raw'))} | "
                 f"{g.get('used', '—')}/{g.get('candidates', '—')} | {g.get('units', '—')} | {r['threshold']} | {r['verdict']} |")  # fmt: skip
    L += ["", "## Amplitude module — E1 / E2 / E3 per order group", "",
          "`σ²_A` (natural-log amplitude variance) and `γ_A` (Hz) ± SE; truth = the twin payload's median over the orders used; "
          "† = at a box bound (E1/E2: σ² 1e-6–4, γ 0.02–2 Hz) or clipped / τ on the grid edge (E3).", "",
          "| case | src | group | truth σ²_A | E1 σ²_A | E2 σ²_A | E3 σ²_A | truth γ_A | E1 γ_A | E2 γ_A | E3 γ_A |",
          "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|"]  # fmt: skip
    for r in s["comparison"]:
        if not any(r.get(m) for m in ("e1", "e2", "e3")):
            continue
        t = r.get("truth") or {}
        L.append(f"| {r['case']} | {r['source']}{cm(r['case'], r['source'], 'e1', 'e2', 'e3')} | {r['group']} | {_f(t.get('sigma2_A'), 4)} | "
                 + " | ".join(_est_cell(r.get(m), "sigma2_A") for m in ("e1", "e2", "e3"))
                 + f" | {_f(t.get('gamma_A_hz'))} | "
                 + " | ".join(_est_cell(r.get(m), "gamma_A_hz") for m in ("e1", "e2", "e3")) + " |")  # fmt: skip
    L += ["", "## Gates — usable share", "",
          "M-c: (rotor, order, frame) triples passing ≥ 15 dB and > 4 bins isolation / in band. M-d: low even orders used / candidates. "
          "E1/E2: series passing / candidate (order cluster | line) per window. E3: tracks used / candidate tracks.", "",
          "| case | src | M-c pass / in band (frac) | M-d used / cand | E1 | E2 | E3 |", "|---|---|--:|--:|--:|--:|--:|"]  # fmt: skip
    for r in s["gates"]:
        mc = r.get("mc")
        md = r.get("md")
        cell = lambda d: f"{d['passed']}/{d['candidates']}" if d else "—"  # noqa: E731
        L.append(f"| {r['case']} | {r['source']}{cm(r['case'], r['source'], 'mc', 'md', 'e1', 'e2', 'e3')} | "
                 + (f"{mc['passed']}/{mc['in_band']} ({_f(mc['fraction'])})" if mc else "—") + " | "
                 + (f"{md['used']}/{md['candidates']}" if md else "—")
                 + f" | {cell(r.get('e1'))} | {cell(r.get('e2'))} | {cell(r.get('e3'))} |")  # fmt: skip
    if s["meff_octaves"]:
        octs = sorted({int(k[3:]) for r in s["meff_octaves"] for k in r["octaves"]})
        L += ["", "## M-a — M_eff/M (rank-one share) per octave, real fit windows", "",
              "| case | kind | " + " | ".join(f"{o} Hz" for o in octs) + " |", "|---|---|" + "--:|" * len(octs)]  # fmt: skip
        for r in s["meff_octaves"]:
            cells = []
            for o in octs:
                v = r["octaves"].get(f"oct{o}")
                cells.append("—" if v is None else f"{_f(v[0], 2)} ({_f(v[1], 2)})")
            L.append(
                f"| {r['case']}{cm(r['case'], 'real', 'ma')} | {r['kind']} | "
                + " | ".join(cells)
                + " |"
            )
    return "\n".join(L) + "\n"


def _write_summary(out: Path, summary: dict[str, Any]) -> None:
    (out / "summary.md").write_text(render_md(summary))


def cmd_run(args: argparse.Namespace) -> int:
    git = _git()
    srcs = list(args.sources)
    # phase 1: the real windows of every case (their source downloads and the
    # incumbent payload land once); phase 2: the twins, which then only read them
    phases = [["real"], [s for s in srcs if s != "real"]]
    pres = None
    for phase in phases:
        prep = [
            Unit(
                uid=f"{c}__{s}",
                params=dict(case=c, source=s, seed=args.seed, cache=str(args.cache)),
            )
            for c in args.cases
            for s in phase
        ]
        if not prep:
            continue
        r = run_grid(prep, _prep_worker, str(args.out / "prep"), jobs=args.jobs, mp_context="spawn",
                     resume=not args.no_resume)  # fmt: skip
        pres = r if pres is None or r.exit_code else pres
    assert pres is not None
    ok_prep = {
        (r["case"], r["source"])
        for r in (json.loads(p.read_text()) for p in (args.out / "prep" / "raw").glob("*.json"))
    }
    units = [
        Unit(
            uid=f"{c}__{s}__{m}",
            params=dict(
                case=c, source=s, measurement=m, seed=args.seed, cache=str(args.cache), git=git
            ),
        )
        for c in args.cases
        for s in srcs
        for m in args.measurements
        if (c, s) in ok_prep
    ]
    carry = args.carry
    res = run_grid(units, _measure_worker, str(args.out), jobs=args.jobs, mp_context="spawn",
                   resume=not args.no_resume,
                   summarize=lambda rows: summarize(rows + carried_rows(carry, rows)))  # fmt: skip
    _write_summary(args.out, res.summary)
    return max(pres.exit_code, res.exit_code)


def cmd_summarize(args: argparse.Namespace) -> int:
    rows = [json.loads(p.read_text()) for p in sorted((args.out / "raw").glob("*.json"))]
    s = summarize(rows + carried_rows(args.carry, rows))
    (args.out / "summary.json").write_text(json.dumps(s, indent=1, allow_nan=False) + "\n")
    _write_summary(args.out, s)
    print(render_md(s))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--cases", nargs="+", default=list(CASES))
    run.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    run.add_argument("--measurements", nargs="+", default=list(MEASUREMENTS), choices=MEASUREMENTS)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", type=Path, default=OUT)
    run.add_argument("--cache", type=Path, default=CACHE)
    carry_help = "an earlier output dir whose REAL units fill the summary, marked as carried"
    run.add_argument("--carry", type=Path, default=None, help=carry_help)
    add_gridrun_args(run, jobs=4)
    sm = sub.add_parser("summarize")
    sm.add_argument("--out", type=Path, default=OUT)
    sm.add_argument("--carry", type=Path, default=None, help=carry_help)
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summarize(args)


if __name__ == "__main__":
    raise SystemExit(main())
