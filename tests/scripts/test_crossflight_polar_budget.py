from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
from crossflight_polar_budget import _select_prefix, budget

_ROOT = Path(__file__).resolve().parents[2] / "results" / "crossflight-unified-128"
_ARTIFACTS = ("config.json", "history.jsonl", "best.ckpt.fit.json")


def _receipts(rig: str, tmp_path: Path) -> Path:
    source = _ROOT / rig / "proposed"
    pilot = _ROOT / "pilots" / rig / "proposed" / "pilot.json"
    missing = [p for p in (pilot, *(source / name for name in _ARTIFACTS)) if not p.is_file()]
    if missing:
        pytest.skip(f"Stage the historical validation-only receipts first: {missing}")
    for name in _ARTIFACTS:
        (tmp_path / name).write_bytes((source / name).read_bytes())
    return pilot


@pytest.mark.parametrize(
    ("rig", "affordable", "prefix", "selected", "supported"),
    [("md2", 170, 160, 10, 859), ("november", 105, 105, 60, 932), ("d3set", 75, 75, 60, 872)],
)
def test_unified_receipt(
    tmp_path: Path, rig: str, affordable: int, prefix: int, selected: int, supported: int
) -> None:
    pilot = _receipts(rig, tmp_path)
    # tmp_path contains only validation sources (no result.json or binary checkpoint).
    row = budget(tmp_path, pilot)
    config = json.loads((tmp_path / "config.json").read_bytes())
    costs = json.loads(pilot.read_bytes())
    assert row["rig"] == rig
    assert (row["affordable_last_epoch"], row["prefix_last_epoch"], row["base_epoch"]) == (
        affordable,
        prefix,
        selected,
    )
    assert row["manifest_sha256"] == config["manifest_sha256"]
    assert row["nominal_params"] == 953
    assert row["supported_params"] == supported
    assert row["conditional_params"] == 6
    assert row["base_fit_flops"] == (
        config["estimated_startup_flops"] + prefix * config["estimated_epoch_flops"]
    )
    assert row["base_monitor_flops"] == (
        costs["estimated_val_setup_flops"] + (1 + prefix // 5) * costs["estimated_check_flops"]
    )
    assert row["base_fit_flops"] <= 0.8 * row["fit_flop_ceiling"]
    assert 0 < row["refine_fit_flops_upper"] <= 0.2 * row["fit_flop_ceiling"]
    assert row["refinement_accounting"]["calibration_render_calls"] == 1632
    assert row["refinement_accounting"]["visibility_pairs"] == 48
    assert row["refinement_accounting"]["fit_render_calls"] == 1728
    assert row["history_val_lsd_db"] == pytest.approx(sum(row["history_val_clip_lsd_db"]) / 4)
    paths = dict(zip(("config", "history", "portable"), _ARTIFACTS, strict=True))
    for key, path in {**{k: tmp_path / v for k, v in paths.items()}, "pilot": pilot}.items():
        assert row[f"{key}_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("file", "field", "value", "message"),
    [
        ("config.json", ("fit_flop_ceiling",), 1e13, "exceeds the reserved 20%"),
        ("best.ckpt.fit.json", ("optimiser", "epochs_done"), 55, "affordable validation minimum"),
        (
            "best.ckpt.fit.json",
            ("crossflight", "mic_xyz_m"),
            [[0, 0, 0]],
            "pilot geometry/train support",
        ),
        (
            "best.ckpt.fit.json",
            ("params", "mic_response", "geometry_db"),
            [[0], [0], [0], [0]],
            "pilot geometry/train support",
        ),
        (
            "best.ckpt.fit.json",
            ("crossflight", "sizes", "n_motor_orders"),
            5,
            "pilot geometry/train support",
        ),
        (
            "config.json",
            ("manifest_sha256",),
            "9" * 64,
            "Historical config and pilot differ",
        ),
    ],
)
def test_rejects_ineligible_real_receipt(
    tmp_path: Path, file: str, field: tuple[str, ...], value, message: str
) -> None:
    pilot = _receipts("d3set", tmp_path)
    path = tmp_path / file
    document = json.loads(path.read_bytes())
    target = document
    for key in field[:-1]:
        target = target[key]
    target[field[-1]] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        budget(tmp_path, pilot)


def _ledger(scores: list[float]) -> bytes:
    anchor, best, best_epoch, stale = math.inf, math.inf, 0, 0
    rows = []
    for i, score in enumerate(scores):
        if score < best:
            best, best_epoch = score, 5 * i
        if score < anchor - 0.001:
            anchor, stale = score, 0
        else:
            stale += 1
        rows.append(
            {
                "epoch": 5 * i,
                "train/loss": -1.0,
                "val/loss": -1.0,
                "val/lsd_db": score,
                "val_clip_lsd_db": [score] * 4,
                "val/best_lsd_db": best,
                "val/best_epoch": best_epoch,
                "val/checks_since_improvement": stale,
                "compute/train_seconds_seen": 64 * 5 * i,
                "compute/estimated_fit_flops": 20 + 100 * 5 * i,
                "compute/estimated_monitor_flops": 5 + 50 * (i + 1),
            }
        )
    return "\n".join(map(json.dumps, rows)).encode()


def test_validation_check_minimum_is_distinct_from_meaningful_improvement() -> None:
    # A sub-delta improvement wins selection without resetting the patience
    # counter. Later (even better) checks cannot get past the historical stop.
    history = _ledger([4.0, 3.5, 3.4999, *[3.6] * 29, 3.0])
    best, last = _select_prefix(history, 180, 20, 100, 5, 50)
    assert best["epoch"] == 10
    assert last["epoch"] == 155


def test_validation_prefix_ignores_later_checks_and_requires_coverage() -> None:
    history = _ledger([4.0, 3.5, 3.0, 2.0])
    best, last = _select_prefix(history, 10, 20, 100, 5, 50)
    assert best["epoch"] == last["epoch"] == 10
    with pytest.raises(ValueError, match="does not cover the affordable prefix"):
        _select_prefix(history, 20, 20, 100, 5, 50)
