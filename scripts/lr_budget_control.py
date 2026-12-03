#!/usr/bin/env python
"""Amendment 34: one FLY018 seed-0 QSLrelpw iteration-budget doubling.

Replay sampled and expected r0 from scratch with their authenticated starts,
weights and scale. Trigger sampled r1 only after two normal, strict r0 stops.
Only maxiter changes; compare objectives within each target, never across them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lr_expected_recovery as EX
import numpy as np
import torch

from experiments.likelihood_revision import coupled_metric as CM
from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import optim as OP
from experiments.likelihood_revision import profiled as PR
from experiments.likelihood_revision import recovery as R
from experiments.likelihood_revision import twin as TW

BR = EX.BR
CASE, SEED, ARM = "nov18", EX.SEED, EX.ARM
OLD_BUDGET, BUDGET = 2000, 4000
EXPECTED_RECEIPT = "62c734b528d24ffd2d103eda5833bdd49168e3deeb08a52ebc8d022c0afc0dcd"
OUT = BR._seed_dir(BR.ROOT / "bounded-recovery-budget", CASE, SEED)


def _inputs() -> tuple[dict[str, Any], list[dict[str, Any]], list[Path | None], Path]:
    src = BR._source(CASE, BR.PROFILED)
    rel = EX._relative_inputs(CASE, src, BR.RELATIVE_OUT, BR.OUT)
    files = rel["files"]

    def archive(root: Path, pin: str):
        sd = BR._seed_dir(root, CASE, SEED)
        path = sd / "receipt.json"
        if BR._sha_file(path) != pin:
            raise ValueError(f"{path}: not the pinned receipt")
        files[str(path)] = pin
        receipt = json.loads(path.read_bytes())

        def checked(name: str, *, optional: bool = False) -> Path | None:
            p = sd / name
            if optional and not p.is_file():
                return None
            sha = BR._sha_file(p)
            if sha != receipt["outputs"][p.relative_to(root).as_posix()]:
                raise ValueError(f"{p}: does not match the pinned receipt")
            files[str(p)] = sha
            return p

        return checked

    sampled = archive(BR.RELATIVE_OUT, rel["receipt_sha256"])
    matched = archive(EX.OUT, EXPECTED_RECEIPT)
    r0 = rel["row"]
    uid1 = BR.RELATIVE_UNIT.format(case=CASE, seed=SEED, restart=1)
    uidm = EX.UNIT.format(case=CASE, start="r0")
    p1, pm = sampled(f"raw/{uid1}.json"), matched(f"raw/{uidm}.json")
    truth_npz = matched("truth/expected.npz")
    assert p1 is not None and pm is not None and truth_npz is not None
    r1, rm = json.loads(p1.read_bytes()), json.loads(pm.read_bytes())
    for row, uid in ((r1, uid1), (rm, uidm)):
        if (
            (row["uid"], row["case"], row["seed"], row["arm"]) != (uid, CASE, SEED, ARM)
            or row["twin"] != rel["twin"]
            or row["settings"] != r0["settings"]
            or row["payload"]["qsl"] != rel["qsl"]
        ):
            raise ValueError(f"{uid}: archived target, weights or solver differs")
    if (
        r1["restart"] != 1
        or rm["start"] != "r0"
        or r1["metric"]["fingerprint"] != rel["metric"]["fingerprint"]
        or rm["raw_start_sha256"] != r0["start"]["raw_start_sha256"]
    ):
        raise ValueError("archived starts or metric reference differ")
    rows = [r0, rm, r1]
    spectra = [load(f"spectra/{row['uid']}.npz", optional=True)
               for row, load in zip(rows, (sampled, matched, sampled), strict=True)]  # fmt: skip
    return rel, rows, spectra, truth_npz


def _step_2000(row: dict[str, Any]) -> dict[str, Any] | None:
    return next((p for p in row["trace"] if p["it"] == OLD_BUDGET), None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(args.threads)
    rel, (r0, rm, r1), archives, truth_npz = _inputs()
    truth, qsl = rel["truth"], rel["qsl"]
    cc, ch = (D.build_case(CASE, split, device=args.device, twin=TW.TwinSpec(**rel["twin"]))
              for split in ("fit", "heldout"))  # fmt: skip
    if cc.meta["twin"] != rel["twin"] or ch.meta["twin"] != rel["twin"]:
        raise ValueError("rebuilt twin differs from archived units")
    training = EX._check_training(cc, qsl)
    ref = PR.Profiled(cc, qsl, init=OP.restart_init(cc, ARM, 0), arm=ARM)
    x0 = ref.get_x()
    start0 = ref.value()
    replay = {"sampled_r0": BR._check_start(ref, start0, r0)}
    coords, metric = EX._metric(ref, rel["metric"])
    deadline = float(r0["settings"]["deadline_s"])
    settings = dict(PR.LBFGSB, coordinates=coords.kind, gtol_coordinates=coords.gtol_coordinates,
                    bounds={k: list(v) for k, v in PR.BOUNDS.items()},
                    deadline_s=deadline)  # fmt: skip
    if settings["maxiter"] != OLD_BUDGET or settings != r0["settings"]:
        raise ValueError("stock solver settings differ from the archived 2,000-iteration controls")
    pay = truth["payload"]
    x_star, xrec = EX.true_working_x(ref, pay)
    hp = PR.Profiled(ch, qsl, check_start=False, arm=ARM)
    hp.set_x(x_star)
    working_db = EX._db(hp.fit)
    freqs = np.asarray(ch.batch.grid.freqs_hz)[hp.fit.groups.band_idx]
    with np.load(truth_npz) as z:
        if not all(np.array_equal(v, z[k]) for k, v in
                   dict(x_r0=x0, x_star=x_star, scale=coords.scale).items()):  # fmt: skip
            raise ValueError("rebuilt r0, x_* or scale differs from the archived expected arrays")
        if not np.array_equal(freqs, z["freqs_hz"]):
            raise ValueError("held-out frequency grid differs from expected archive")
        if not float(np.max(np.abs(working_db - z["heldout_db"]))) <= BR.REPLAY_DB_ATOL:
            raise ValueError("rebuilt held-out expectation differs from the archived working truth")
    want = dict(source_payload_sha256=R.SOURCE_PAYLOAD_SHA256[CASE],
                truth_payload_sha256=truth["payload_sha256"], scale_sha256=metric["scale_sha256"],
                weights_sha256=qsl["weights_sha256"], x_star_sha256=xrec["x_sha256"])  # fmt: skip
    if any(rm["digests"][k] != v for k, v in want.items()):
        raise ValueError("archived expected unit has different source, metric or truth digests")
    mc, observation = CM.matched_observation(ref)
    mf = PR.Profiled(mc, qsl, init=OP.restart_init(mc, ARM, 0), check_start=False, arm=ARM)
    if mf.raw_start_sha256 != rm["raw_start_sha256"] or not np.array_equal(mf.get_x(), x0):
        raise ValueError("matched start differs from sampled or archived r0")
    mf.set_x(x_star)
    if not CM._same_constants(ref, mf):
        raise ValueError("matched training model differs from sampled model at x_*")
    mf.set_x(x0)
    ref.set_x(x0)
    with np.load(rel["oracle_npz"]) as z:
        oracle_db = z["heldout_db"]
    visible = np.asarray(rel["summary"]["visible_orders"]["fit"], dtype=np.int64)
    band = cc.meta["band_hz"]
    spectra: dict[str, np.ndarray] = {}
    units = []

    def check_solver_start(name: str, prof: PR.Profiled, old: dict[str, Any], start: float) -> None:
        old_start = old["start_objective_profiled"]
        if not abs(start - old_start) <= BR.REPLAY_RTOL * max(1.0, abs(old_start)):
            raise ValueError(f"{name}: profiled start {start} differs from {old_start}")
        replay.setdefault(name, {}).update(raw_start_sha256=prof.raw_start_sha256,
                                           profiled_start=start, archived_solver_start=old_start)  # fmt: skip

    def recovery(payload: dict[str, Any]) -> dict[str, Any]:
        r = R.recovery_errors(payload, pay, visible, band)
        return dict(floor_max_abs_db=r["floor"]["in_band_stats"]["max_abs"],
                    false_caps=r["phase"]["false_caps"])  # fmt: skip

    def comparison(
        row: dict[str, Any], spectrum: np.ndarray | None, sampled: bool
    ) -> dict[str, Any]:
        return dict(strict=BR._strict(row), final_j=row["final_objective"],
                    movement=row["movement_start_to_final"], evaluations=row["evaluations"],
                    wall_s=row["wall_s"], recovery=recovery(row["payload"]),
                    d_fn_working_heldout_db=None if spectrum is None
                    else R.d_fn_db(spectrum, working_db),
                    d_fn_generating_heldout_db=None if spectrum is None or not sampled
                    else R.d_fn_db(spectrum, oracle_db))  # fmt: skip

    def run(name: str, prof: PR.Profiled, old: dict[str, Any], archive: Path | None) -> bool:
        rec = PR.run_lbfgsb(prof, coords, maxiter=BUDGET, deadline_s=deadline)
        check_solver_start(name, prof, old, rec["start_objective_profiled"])
        if rec["settings"] != dict(settings, maxiter=BUDGET):
            raise RuntimeError(f"{name}: solver changed settings besides maxiter")
        x = rec.pop("x")
        rec.pop("grad_natural")
        hp.set_x(x, hierarchy=prof.hierarchy())
        new_db = EX._db(hp.fit)
        spectra[name] = new_db
        sampled = name != "matched_r0"
        old_db = None
        if archive is not None:
            with np.load(archive) as z:
                old_db = z["heldout_db" if sampled else "heldout"]
        before, after = _step_2000(old), _step_2000(rec)
        delta = {k: None if before is None or after is None or before[k] is None or after[k] is None
                 else after[k] - before[k] for k in ("f", "pg_scaled", "pg_natural")}  # fmt: skip
        new = comparison(dict(rec, payload=prof.fit.payload()), new_db, sampled)
        prior = comparison(old, old_db, sampled)
        if old_db is None:
            if sampled:
                readout = rel["summary"]["starts"][old["restart"]]["truth"]
                prior["d_fn_working_heldout_db"] = readout["d_fn_heldout_vs_plugin_db"]
                prior["d_fn_generating_heldout_db"] = readout["d_fn_heldout_db"]
            else:
                prior["d_fn_working_heldout_db"] = old["d_fn_vs_true_working_db"]["heldout"]
        units.append(dict(
            uid=f"{CASE}__{ARM}__lbfgsb-budget4000__s{SEED}__{name}", baseline_uid=old["uid"],
            old=prior, extended=new, trace=rec["trace"], settings=rec["settings"], x_end=x.tolist(),
            accepted_step_2000=dict(old=before, extended=after, delta=delta),
            stopped_before_step_2000=rec["iterations"] < OLD_BUDGET,
            delta_final_j=rec["final_objective"] - old["final_objective"],
            d_fn_vs_old_heldout_db=None if old_db is None else R.d_fn_db(new_db, old_db),
        ))  # fmt: skip
        strict = new["strict"]
        passed = strict["stopping_test"] and strict["converged"]
        print(
            f"{name}: {rec['iterations']} it, {rec['termination']}, strict stop {passed}",
            flush=True,
        )
        return bool(passed)

    check_solver_start("sampled_r0", ref, r0, start0)
    check_solver_start("matched_r0", mf, rm, mf.value())
    a = run("sampled_r0", ref, r0, archives[0])
    b = run("matched_r0", mf, rm, archives[1])
    if a and b:
        perturbed = PR.Profiled(cc, qsl, init=OP.restart_init(cc, ARM, 1), arm=ARM)
        if perturbed.raw_start_sha256 != r1["start"]["raw_start_sha256"]:
            raise ValueError("sampled r1 start differs from its archived raw-start digest")
        start1 = perturbed.value()
        replay["sampled_r1"] = BR._check_start(perturbed, start1, r1)
        check_solver_start("sampled_r1", perturbed, r1, start1)
        run("sampled_r1", perturbed, r1, archives[2])
    summary = dict(
        case=CASE, seed=SEED, git=EX.LF._git(), inputs=rel["files"], training=training,
        metric=metric, x_star=xrec, observation=observation, starts=replay, units=units,
        sampled_r1_triggered=a and b, **EX.LF._device_info(args.device),
        d_fn_between_r0_endpoints_heldout_db=R.d_fn_db(spectra["sampled_r0"], spectra["matched_r0"]),
        comparison_rule="objectives/PG only within each target; trace agreement at accepted step "
        "2,000 is not proof of bitwise iterate identity; null means unavailable",
    )  # fmt: skip
    BR._write_json(OUT / "summary.json", summary)
    # endpoint_names[i] identifies arr_i; an unrun endpoint has no entry.
    np.savez_compressed(
        OUT / "heldout.npz",
        *spectra.values(),
        endpoint_names=np.asarray(tuple(spectra)),
        freqs_hz=freqs,
        working_truth_db=working_db,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
