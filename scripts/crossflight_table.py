"""Reduce completed crossflight_fit runs at a common observed fit budget, without re-opening test audio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from crossflight_fit import ARMS, RIGS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="root containing <rig>/<arm>/{history.jsonl,result.json}"
    )
    args = parser.parse_args()
    print(
        "rig\tarm\tcommon_fit_flops\tmatched_epoch\tmatched_val_lsd_db\tselected_epoch\tselected_test_lsd_db\tstop\twandb"
    )
    for rig in RIGS:
        histories, results = {}, {}
        for arm in ARMS:
            run = args.root / rig / arm
            results[arm] = json.loads((run / "result.json").read_text())
            histories[arm] = [
                json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()
            ]
        common = min(rows[-1]["compute/estimated_fit_flops"] for rows in histories.values())
        for arm, rows in histories.items():
            # No curve extrapolation or test-based selection. If set-up alone exceeds
            # the common spend there is no observed matched-budget comparison.
            observed = [r for r in rows if r["compute/estimated_fit_flops"] <= common]
            match = min(observed, key=lambda r: r["val/lsd_db"]) if observed else None
            result = results[arm]
            print(
                rig,
                arm,
                common,
                match["epoch"] if match else "NA",
                f"{match['val/lsd_db']:.4f}" if match else "NA",
                result["best_epoch"],
                f"{result['test_lsd_db']:.4f}",
                result["stop"],
                result["wandb_url"],
                sep="\t",
            )


if __name__ == "__main__":
    main()
