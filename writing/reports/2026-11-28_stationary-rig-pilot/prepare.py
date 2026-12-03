"""Prepare compact mic-1 listening excerpts from completed private R2 artifacts."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results/stationary_rig_pilot"
NAMES = {
    "real": "Recorded",
    "long": "Joint long-window fit",
    "short": "Joint short-window fit",
    "local": "Operating-point fit",
    "c7": "Single-rotor calibration",
    "joint": "Combined-rig calibration",
}


def player(path, role):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape != (32000, 8) or sr != 16000:
        raise ValueError(f"not the expected 2-second eight-channel excerpt: {path}")
    buf = io.BytesIO()
    sf.write(buf, x[:, 0], sr, format="WAV", subtype="PCM_24")
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        f"<div><strong>{NAMES[role]}</strong><br>"
        f'<audio controls preload="metadata" aria-label="{NAMES[role]}" '
        f'src="data:audio/wav;base64,{data}"></audio></div>'
    )


def avq(root):
    manifest = json.loads((root / "listen_manifest.json").read_text())
    entries = manifest["files"]
    blocks = []
    for case in sorted({e["case"] for e in entries}):
        rows = [e for e in entries if e["case"] == case]
        a, b = rows[0]["source_start_s"], rows[0]["source_end_s"]
        blocks.append(f"### {case} · {a:g}–{b:g} s\n")
        blocks += [player(root / r["path"], r["role"]) + "\n" for r in rows]
    return blocks


def dregon(root, roles):
    result = json.loads((root / "report.json").read_text())
    a = result["held_out_s"][0]
    return [
        f"### DREGON `motor_allMotors_70` · {a:g}–{a + 2:g} s\n",
        *(player(root / (r + ".wav"), r) + "\n" for r in roles),
    ]


def main():
    parts = [
        "## AVQ · pooled fit across three settings\n",
        "The first two seconds of each reserved 12-second excerpt. Both arms use the same training supports, trajectories and renderer seed. The only fit-protocol difference is the spectral window.\n",
        *avq(RESULTS / "eval"),
        "## AVQ · separate operating-point check\n",
        "Separate times, excluded from the original calibration and first listening test. The local rig is selected by the recorded operating condition, not by matching the test audio. See the linked score files for interval lengths, rate provenance and coverage.\n",
        *avq(RESULTS / "eval-local"),
        "## DREGON · single-rotor to all-motor transfer\n",
        "The first comparison freezes the rig learned from 20 isolated-motor runs. The second compares that rig with one calibrated additionally on the first all-motor interval; the audio here is from a different interval. Both are conditioned on four acoustically estimated shaft rates.\n",
        *dregon(RESULTS / "dregon", ["real", "c7"]),
        *dregon(RESULTS / "dregon-joint", ["real", "c7", "joint"]),
    ]
    assets = HERE / "assets"
    assets.mkdir(exist_ok=True)
    (assets / "pairs.md").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
