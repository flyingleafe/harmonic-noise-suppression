from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest
from crossflight_polar_compare import (
    ADAPTIVE,
    CANDIDATE,
    REFERENCE,
    RIGS,
    Panel,
    Receipts,
    pair,
    pooled,
    read_panel,
    receipt,
    summarize,
)


@pytest.fixture
def panel():
    return Panel("FLY124", tuple(4.0 * i for i in range(16)), "split/manifest.json", "split-digest")


def raw_for(panel, clips):
    return {
        "test_recording": panel.recording,
        "test_start_s": panel.starts,
        "test_clip_lsd_db": clips,
        "test_lsd_db": sum(clips) / len(clips),
        "manifest_sha256": panel.manifest_sha256,
        "seed": 0,
        "test_draws": 4,
        "test_seed": 2200,
    }


def test_manifest_derived_order_requires_matching_digest(panel):
    raw = raw_for(panel, [3.0] * 16)
    del raw["test_start_s"], raw["manifest_sha256"], raw["test_draws"]
    matched = receipt(
        raw, {}, panel, "pooled/result.json", split_sha=panel.manifest_sha256, common_scorer=True
    )
    assert matched["status"] == "exact"
    assert matched["test_start_source"] == panel.manifest_path
    assert matched["test_start_s"] == panel.starts

    bad = receipt(raw, {}, panel, "pooled/result.json", split_sha="wrong", common_scorer=True)
    assert bad["status"] == "unmatched"
    assert bad["n_test_panel_clips"] == 0
    assert not bad["test_start_s"]


def test_reordered_candidate_pairs_by_clip_key(panel):
    reference_raw = raw_for(panel, [1.0 + i for i in range(16)])
    reference = receipt(reference_raw, {}, panel, "reference.json")
    clips = [0.0, 2.00005, 5.0, *reference_raw["test_clip_lsd_db"][3:]]
    candidate_raw = raw_for(panel, clips[::-1])
    candidate_raw["test_start_s"] = panel.starts[::-1]
    candidate = receipt(candidate_raw, {}, panel, "candidate.json")
    assert candidate["status"] == "exact"
    paired = pair(candidate, reference)
    assert (paired["wins"], paired["ties"], paired["losses"]) == (1, 14, 1)
    assert paired["delta_db"] == pytest.approx(1.00005 / 16)
    assert paired["best_delta_clip"] == {"start_s": 0.0, "delta_db": -1.0}
    assert paired["worst_delta_clip"] == {"start_s": 8.0, "delta_db": 2.0}
    with pytest.raises(ValueError, match="Cannot pair two recordings"):
        pair({**candidate, "test_recording": "FLY012"}, reference)


@pytest.mark.parametrize(
    "field,value",
    [
        ("test_lsd_db", 0.1),
        ("test_clip_lsd_db", [float("nan")] * 16),
        ("test_start_s", [0.0] * 16),
        ("test_start_s", []),
    ],
)
def test_bad_score_receipts_raise(panel, field, value):
    raw = raw_for(panel, [3.0] * 16)
    raw[field] = value
    with pytest.raises(ValueError, match="candidate.json"):
        receipt(raw, {}, panel, "candidate.json")


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("manifest_sha256", "wrong", "partial_or_unverified"),
        ("seed", 1, "partial_or_unverified"),
        ("test_draws", 3, "partial_or_unverified"),
        ("test_seed", 42, "partial_or_unverified"),
        ("score_band_hz", [125, 7200], "partial_or_unverified"),
        ("test_start_s", tuple(1.0 + 4 * i for i in range(16)), "unmatched"),
        ("test_recording", "FLY125", "unmatched"),
    ],
)
def test_protocol_mismatch_cannot_rank_even_with_same_clip_count(panel, field, value, expected):
    raw = raw_for(panel, [3.0] * 16)
    raw[field] = value
    assert receipt(raw, {}, panel, "candidate.json")["status"] == expected


def test_ranking_distinguishes_best_method_from_per_rig_envelope(panel):
    def arm(values):
        return {
            rig: receipt(raw_for(panel, [v] * 16), {}, panel, f"{rig}/result.json")
            for rig, v in zip(RIGS, values)
        }

    rows = {
        REFERENCE: arm([4, 4, 4]),
        "strongest": arm([1, 3, 2]),
        "complement": arm([1, 2, 5]),
        CANDIDATE: arm([1, 2, 1]),
    }
    reduced = summarize(rows, CANDIDATE)
    assert reduced["strongest_single_baseline"] == {"method": "strongest", "macro_test_lsd_db": 2.0}
    assert reduced["per_rig_baseline_envelope"]["md2"] == {
        "methods": ["complement", "strongest"],
        "test_lsd_db": 1.0,
    }
    assert reduced["envelope_macro_test_lsd_db"] == pytest.approx(5 / 3)
    assert reduced["methods"][CANDIDATE]["macro_vs_unified_adam"] == {
        "delta_db": pytest.approx(-8 / 3),
        "wins": 48,
        "ties": 0,
        "losses": 0,
    }
    assert reduced["candidate_vs_baselines"]["strongest"]["macro"]["wins"] == 32
    assert reduced["candidate_vs_envelope"]["macro_delta_db"] == pytest.approx(-1 / 3)

    rows[CANDIDATE]["d3set"]["status"] = "partial_or_unverified"
    reduced = summarize(rows, CANDIDATE)
    assert reduced["methods"][CANDIDATE]["exact_rigs"] == ["md2", "november"]
    assert reduced["methods"][CANDIDATE]["macro_test_lsd_db"] is None
    assert reduced["candidate_vs_envelope"]["macro_delta_db"] is None


def test_receipt_provenance_hashes_the_raw_bytes(tmp_path, panel):
    canonical = replace(panel, manifest_path=f"{ADAPTIVE}/splits/gracehopper/md2/manifest.json")
    dst = tmp_path / canonical.manifest_path
    dst.parent.mkdir(parents=True)
    windows = [dict(start_s=t, end_s=t + 4) for t in panel.starts]
    raw = json.dumps(
        {
            "rig": "md2",
            "sample_rate": 16000,
            "clip_seconds": 4,
            "splits": {
                "train": {"recording": "FLY125", "windows": windows},
                "val": {
                    "recording": "FLY125",
                    "windows": [dict(start_s=66 + t, end_s=70 + t) for t in panel.starts[:4]],
                },
                "test": {"recording": panel.recording, "windows": windows},
            },
            "checks": {"min_gap_train_val_s": 2.0},
        },
        indent=1,
    ).encode()
    dst.write_bytes(raw)
    files = Receipts(tmp_path)
    result = read_panel(files, "md2", panel.recording)
    assert result == replace(canonical, manifest_sha256=hashlib.sha256(raw).hexdigest())
    assert files.inputs[result.manifest_path] == {
        "sha256": result.manifest_sha256,
        "r2_uri": f"r2://ml-data/artifacts/{result.manifest_path}",
    }


def test_joint_reducer_checks_persisted_macro(tmp_path, panel):
    folder = tmp_path / "joint"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(
            {
                "manifests": {rig: panel.manifest_sha256 for rig in RIGS},
                "seed": 0,
            }
        )
    )
    result = {
        "test": {
            rig: {"recording": panel.recording, "lsd_db": v, "clips_db": [v] * 16}
            for rig, v in zip(RIGS, (1.0, 2.0, 3.0))
        },
        "macro_test_lsd_db": 2.0,
    }
    result_path = folder / "result.json"
    result_path.write_text(json.dumps(result))
    panels = dict.fromkeys(RIGS, panel)
    rows = pooled(Receipts(tmp_path), "joint", panels, joint=True)
    assert [rows[r]["test_lsd_db"] for r in RIGS] == [1.0, 2.0, 3.0]
    assert all(rows[r]["test_start_source"] == panel.manifest_path for r in RIGS)

    result["macro_test_lsd_db"] = 2.5
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="persisted aggregate"):
        pooled(Receipts(tmp_path), "joint", panels, joint=True)
