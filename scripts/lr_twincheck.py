"""Likelihood revision — does a rendered twin match the forward at its own truth?

For a case and twin variant, over several twin seeds::

    python scripts/lr_twincheck.py check --cases d3set --variants S A --seeds 8
    python scripts/lr_twincheck.py summarize

builds the fit split (``data.build_case(case, 'fit', twin=TwinSpec(v, s))``),
the O0 fit at the truth (``Fit.from_payload(case, 'O0', truth)``) under two
readings of the truth (:data:`TRUTHS`): ``as_built`` the variant payload of
:mod:`experiments.likelihood_revision.twin` as the twin stages pass it (the
forward re-anchors its floor at the twin's measured ``mu``, ``sigma_B``), and
``planted`` :func:`.twin.planted_payload` (the same absolute floor as the
render), and reads

* ``R = mean over seeds, frames, mics and cells of I / Lambda_truth`` per
  octave band (:data:`groups.OCTAVE_BASE_HZ` upward) and cell kind (line / gap
  cells of :func:`groups.build_groups`), with the standard error of the
  seed-to-seed scatter of the per-seed means;
* the O0 data term at the truth minus its expectation under the model
  (``sum_c w_c (I/Lambda - 1)``, total and per (mic, cell));
* the forward's floor share ``(floor + floor_s) T / Lambda`` per band;
* the floor's control values as the forward reads them (``mu_case +
  sigma_B,case (L z)``, measured on the twin's own audio) against the
  payload's (``mean_db + shape_sd_db (L z)``, what the renderer synthesises).

``--components`` adds renders of the truth with its lines removed (``nolines``:
every line level -300 dB) or its floor removed (``nofloor``: floor mean -300
dB), each against the forward of the same edited truth. Output under
``results/likelihood_revision/twincheck/``:
``raw/<case>__<variant>__<component>__<truth>.json`` and ``summary.{json,md}``.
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

OUT = Path("results/likelihood_revision/twincheck")
#: |10 log10 R| above this is a mismatch worth a cause (the campaign's tolerance).
TOL_DB = 0.5
TRUTHS = ("as_built", "planted")


def _git() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def payload_ctrl_db(pay: dict[str, Any]) -> np.ndarray:
    """The renderer's absolute floor control values ``mean_db + sigma_B (L z)``."""
    from data_processing.noise_model.v4 import FloorLaw

    law = FloorLaw.from_mapping(pay["params"]["floor"], band_lo_hz=float(pay["band_hz"][0]))
    return law.mean_db + law.ctrl_db()


def _octave(f: np.ndarray) -> np.ndarray:
    from experiments.likelihood_revision import groups as GR

    o = np.floor(np.log2(np.maximum(f, 1e-9) / GR.OCTAVE_BASE_HZ)).astype(np.int64)
    return np.clip(o, 0, GR.N_OCTAVES - 1)


def seed_stats(fit: Any) -> dict[str, Any]:
    """Per (kind, octave) the mean of the mic-mean ``I / Lambda`` and of the
    forward's floor share; the O0 excess ``sum w (I/Lambda - 1)``."""
    import torch

    from experiments.likelihood_revision import groups as GR

    gm = fit.groups
    kind = gm.group_kind[gm.cell_group]  # (n_c, Fb)
    fb = np.asarray(fit.case.batch.grid.freqs_hz)[gm.band_idx]
    octv = np.broadcast_to(_octave(fb)[None, :], kind.shape)
    key = (kind * GR.N_OCTAVES + octv).ravel()
    nk = 2 * GR.N_OCTAVES
    ratio_sum = np.zeros(nk)
    share_sum = np.zeros(nk)
    cnt = np.bincount(key, minlength=nk).astype(np.float64)
    excess_w = 0.0
    excess_cells = 0.0
    n_cells = 0
    model = fit.model
    with torch.no_grad():
        for sl in fit._chunks():
            sub = fit._sub(sl)
            lam = model.forward(sub).index_select(-1, fit.band_idx)  # (M, n, Fb)
            obs = sub.power.index_select(-1, fit.band_idx)
            r = obs / lam
            parts = model.components(sub.rate_work)
            fl = ((parts["floor"] + parts["floor_s"]) * model.grid.transfer_power).index_select(
                -1, fit.band_idx
            )
            share = (fl[None] / lam).mean(dim=0)
            rm = r.mean(dim=0).cpu().numpy()
            idx = np.arange(sl.start, sl.stop)
            k = (kind[idx] * GR.N_OCTAVES + octv[idx]).ravel()
            ratio_sum += np.bincount(k, weights=rm.ravel(), minlength=nk)
            share_sum += np.bincount(k, weights=share.cpu().numpy().ravel(), minlength=nk)
            excess_w += float((fit.w_cell[sl][None] * (r - 1.0)).sum())
            excess_cells += float((r - 1.0).sum())
            n_cells += int(r.numel())
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(
            ratio=(ratio_sum / cnt).reshape(2, GR.N_OCTAVES).tolist(),
            floor_share=(share_sum / cnt).reshape(2, GR.N_OCTAVES).tolist(),
            cells=cnt.reshape(2, GR.N_OCTAVES).astype(int).tolist(),
            excess_nats_weighted=excess_w,
            excess_per_cell=excess_cells / max(n_cells, 1),
            n_mic_cells=n_cells,
        )


def check_one(
    case: str,
    variant: str,
    component: str,
    seeds: list[int],
    device: Any,
    truth: dict[str, Any] | None = None,
) -> dict[str, dict]:
    """Per truth reading (:data:`TRUTHS`) the result of one (case, variant,
    component) over ``seeds``; each seed's case is built (rendered) once. Twin
    P: ``truth`` is its :func:`.twin.fit_truth` record and the forward is the
    truth fit's own arm (a pinned arm holds its laws), else ``O0``."""
    import torch

    from experiments.likelihood_revision import data as D
    from experiments.likelihood_revision import objective as O
    from experiments.likelihood_revision import twin as TW

    tw = dict(truth=truth["path"], truth_sha256=truth["sha256"]) if truth else {}
    arm = str(truth["arm"]) if truth else "O0"
    truth_pay = TW.truth_payload(case, TW.TwinSpec(variant, 0, component, **tw))
    rows: dict[str, list[dict]] = {t: [] for t in TRUTHS}
    for s in seeds:
        t0 = time.time()
        spec = TW.TwinSpec(variant, s, component, **tw)
        cc = D.build_case(case, "fit", device=device, twin=spec)
        t_build = time.time() - t0
        for mode in TRUTHS:
            pay = truth_pay if mode == "as_built" else TW.planted_payload(truth_pay, cc)
            fit = O.Fit.from_payload(cc, arm, pay)
            st = seed_stats(fit)
            st.update(
                seed=int(s),
                mu_case=float(cc.measured.floor_mean_db),
                sigma_b_case=float(cc.measured.floor_shape_sd_db),
                forward_ctrl_db=fit.model.ctrl_db().detach().cpu().numpy().tolist(),
                seconds_build=t_build,
            )
            rows[mode].append(st)
            print(f"{case} {variant} {component} seed {s} {mode}: build {t_build:.0f} s, "
                  f"excess/cell {st['excess_per_cell']:+.4f}", flush=True)  # fmt: skip
            del fit
        del cc
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pay_ctrl = payload_ctrl_db(truth_pay)
    out = {}
    for mode, rr in rows.items():
        rat = np.asarray([r["ratio"] for r in rr])  # (S, 2, O)
        m = rat.mean(axis=0)
        se = (
            rat.std(axis=0, ddof=1) / math.sqrt(len(rr))
            if len(rr) > 1
            else np.full(m.shape, np.nan)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            db = 10.0 * np.log10(m)
            db_se = 10.0 / math.log(10.0) * se / m
        out[mode] = dict(
            case=case,
            variant=variant,
            component=component,
            truth=mode,
            truth_unit=truth["unit"] if truth else None,
            truth_sha256=truth["sha256"] if truth else None,
            forward_arm=arm,
            seeds=list(seeds),
            git=_git(),
            ratio_db=db.tolist(),
            ratio_db_se=db_se.tolist(),
            floor_share=np.asarray([r["floor_share"] for r in rr]).mean(axis=0).tolist(),
            cells=rr[0]["cells"],
            excess_nats_weighted=float(np.mean([r["excess_nats_weighted"] for r in rr])),
            excess_per_cell=float(np.mean([r["excess_per_cell"] for r in rr])),
            payload_ctrl_db=pay_ctrl.tolist(),
            payload_mean_db=float(truth_pay["params"]["floor"]["mean_db"]),
            payload_shape_sd_db=float(truth_pay["params"]["floor"]["shape_sd_db"]),
            forward_minus_payload_ctrl_db=float(
                np.mean([np.mean(np.asarray(r["forward_ctrl_db"]) - pay_ctrl) for r in rr])
            ),
            rows=rr,
        )
    return out


def _table(res: list[dict]) -> str:
    from experiments.likelihood_revision import groups as GR

    edges = [GR.OCTAVE_BASE_HZ * 2**o for o in range(GR.N_OCTAVES)]
    head = "| case | twin | comp | truth | kind | " + " | ".join(f"{e:g}" for e in edges) + " |"
    lines = [
        "10 log10 R (dB, R = mean I / Lambda_truth, mic mean) per octave from the "
        "lower edge (Hz); ± seed-to-seed se; `·` no cells; **bold** |R| > "
        f"{TOL_DB} dB; [floor share of Lambda].",
        "",
        head,
        "|" + "---|" * (5 + GR.N_OCTAVES),
    ]
    for r in res:
        for kk, name in enumerate(("line", "gap")):
            cells = []
            for o in range(GR.N_OCTAVES):
                v, e = r["ratio_db"][kk][o], r["ratio_db_se"][kk][o]
                if r["cells"][kk][o] == 0 or not np.isfinite(v):
                    cells.append("·")
                    continue
                txt = f"{v:+.2f}±{e:.2f}"
                txt = f"**{txt}**" if abs(v) > TOL_DB else txt
                cells.append(f"{txt} [{r['floor_share'][kk][o]:.2f}]")
            lines.append(f"| {r['case']} | {r['variant']} | {r['component']} | {r['truth']} | "
                         f"{name} | " + " | ".join(cells) + " |")  # fmt: skip
    lines += [
        "",
        "| case | twin | comp | truth | seeds | O0 excess (nats, weighted) | per mic-cell | "
        "forward − payload floor ctrl (dB) | mu_case − mean_db (dB) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res:
        mu = float(np.mean([x["mu_case"] for x in r["rows"]]))
        lines.append(
            f"| {r['case']} | {r['variant']} | {r['component']} | {r['truth']} | {len(r['seeds'])} | "
            f"{r['excess_nats_weighted']:+.1f} | {r['excess_per_cell']:+.4f} | "
            f"{r['forward_minus_payload_ctrl_db']:+.2f} | {mu - r['payload_mean_db']:+.2f} |"
        )
    return "\n".join(lines) + "\n"


def summarize(out: Path) -> None:
    res = [json.loads(p.read_text()) for p in sorted((out / "raw").glob("*.json"))]
    from experiments.likelihood_revision.twin import COMPONENTS

    order = {c: i for i, c in enumerate(COMPONENTS)}
    res.sort(
        key=lambda r: (r["case"], r["variant"], order[r["component"]], TRUTHS.index(r["truth"]))
    )
    (out / "summary.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k != "rows"} for r in res], indent=1))  # fmt: skip
    (out / "summary.md").write_text(_table(res))
    print(_table(res))


def main() -> None:
    from experiments.likelihood_revision.twin import (
        COMPONENTS,
        FITS,
        VARIANTS,
        fit_truth,
        parse_truth_units,
    )

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    ck = sub.add_parser("check")
    ck.add_argument("--cases", nargs="+", default=["d3set"])
    ck.add_argument("--variants", nargs="+", default=["S", "A"], choices=VARIANTS)
    ck.add_argument("--components", nargs="+", default=["full"], choices=COMPONENTS)
    ck.add_argument("--seeds", type=int, default=8)
    ck.add_argument("--device", default="cpu")
    ck.add_argument("--out", type=Path, default=OUT)
    ck.add_argument("--truth-unit", action="append", metavar="[CASE=]UNIT",
                    help="twin P: the real fit unit whose payload is its case's truth")  # fmt: skip
    ck.add_argument("--fits", type=Path, default=FITS)
    ck.add_argument("--push", action="store_true", help="r2sync push the output after each unit")
    sm = sub.add_parser("summarize")
    sm.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.stage == "summarize":
        summarize(a.out)
        return
    import torch

    dev = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available()
                       else ("cpu" if a.device == "auto" else a.device))  # fmt: skip
    (a.out / "raw").mkdir(parents=True, exist_ok=True)
    units = parse_truth_units(a.truth_unit or [])
    for case in a.cases:
        for v in a.variants:
            if v == "P" and case not in units:
                raise SystemExit(f"twin P of {case} needs --truth-unit")
            truth = fit_truth(case, units[case], a.fits) if v == "P" else None
            for comp in a.components:
                checks = check_one(case, v, comp, list(range(a.seeds)), dev, truth)
                for mode, res in checks.items():
                    path = a.out / "raw" / f"{case}__{v}__{comp}__{mode}.json"
                    path.write_text(json.dumps(res, indent=1))
                if a.push:
                    subprocess.run([sys.executable, "scripts/r2sync.py", "push", str(a.out)],
                                   check=False)  # fmt: skip
    summarize(a.out)


if __name__ == "__main__":
    main()
