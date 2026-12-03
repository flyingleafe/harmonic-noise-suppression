"""Stationary generator-paper engine baselines (PTR, HPN, EONE) on frozen stationary supports.

Subcommands (each one is a former standalone script; arguments unchanged):
  fit     fit and restore pooled native baselines (stcmp_engine.py); the Isambard-only
          --import-fit restore of cross-campus PTR archives is retired
  verify  verify frozen NPZ inputs and cold-load completed states (stcmp_engine_verify.py)

Module API (stcmp.sh via `python -c`): staged_test_metadata, publication_artifacts.
Runs inside the pinned PTR runtime: stdlib + numpy at module level only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from experiments.generator_paper.eone_baseline import EoneFit

SR = 16000
SEED = 0
METHODS = {name: f"doerfler2026_{name}" for name in ("ptr", "hpn", "eone")}
SCHEMA = "stationary-generator-comparison-engine/1"
DREGON_MANIFEST_SHA256 = "4c164fd03a863cf99d596bf3126d41cd11a4d739f6e661635b2519e42daadb83"


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def mic_ids(row):
    return row.get("mics", row.get("channel_indices"))


def read_manifest(path):
    contents = path.read_bytes()
    rows = json.loads(contents)
    digest = hashlib.sha256(contents).hexdigest()
    if any(row["rig"].casefold() == "dregon" for row in rows) and digest != DREGON_MANIFEST_SHA256:
        raise ValueError(f"DREGON manifest is not the canonical interval-internal v2: {path}")
    return rows, digest


@dataclass(frozen=True)
class Support:
    source: dict
    audio: np.ndarray
    tracks: np.ndarray


def load_support(row, manifest):
    path = manifest.parent / row["file"]
    # Rare rigs call the entire staged NPZ digest audio_sha256; it is not the
    # digest of just the PCM ndarray. Match both independent forms if supplied.
    npz_sha256 = sha_file(path)
    for field in ("npz_sha256", "audio_sha256"):
        if field in row and npz_sha256 != row[field]:
            raise ValueError(f"{field} differs from frozen manifest at {path}")
    with np.load(path, allow_pickle=False) as z:
        audio, rates, times, sr = z["audio"], z["rates"], z["times_s"], int(z["sr"])
    m, r = row["n_channels"], row["n_rotors"]
    if (
        sr != SR
        or row["sr"] != SR
        or audio.ndim != 2
        or audio.shape[0] != m
        or audio.dtype.kind != "f"
        or not audio.shape[1]
        or not np.isfinite(audio).all()
        or times.ndim != 1
        or not times.size
        or rates.shape != (r, times.size)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(rates).all()
        or np.any(rates < 0)
    ):
        raise ValueError(f"Invalid staged PCM or RPS arrays at {path}")
    if row["rig"].casefold() == "avq":
        # Frozen AVQ guides are sampled on the published 1 Hz center clock.
        expected = np.arange(0.5, row["end_s"] - row["start_s"], 1)
        if not np.array_equal(times, expected):
            raise ValueError(f"Changed frozen AVQ knot clock at {path}")
    if row["rig"].casefold() == "dregon":
        # Canonical v2 all-motor supports preserve the interior guide centres
        # (9.5, 14.5, 19.5, 24.5 s) alongside the exact support endpoints.
        expected = [0.0, 2.5, 7.5, 10.0] if row["split"] == "fit" else [0.0, 1.5, 6.5, 8.0]
        if not np.array_equal(times, expected):
            raise ValueError(f"Changed frozen DREGON knot clock at {path}")
    fields = (
        "id",
        "key",
        "role",
        "dataset",
        "parent_version",
        "file",
        "split",
        "rig",
        "recording",
        "setting",
        "start_s",
        "end_s",
        "blades",
        "native_sr",
        "band_hz",
        "fit_band_hz",
        "n_physical_rotors",
        "rotor_track_role",
        "active_rotor_label",
        "anonymous_track_order",
        "rates_reference",
        "rotor_identity",
        "rate_time_model",
    )
    info = {name: row[name] for name in fields if name in row}
    info.update(
        sr=sr,
        n_samples=audio.shape[1],
        n_channels=m,
        n_rotors=r,
        mics=mic_ids(row),
        npz_sha256=npz_sha256,
        pcm_sha256=sha_array(audio),
        rates_sha256=sha_array(rates),
        times_sha256=sha_array(times),
    )
    for field in ("pcm_sha256", "rates_sha256", "times_sha256"):
        if field in row and info[field] != row[field]:
            raise ValueError(f"{field} differs from frozen manifest at {path}")
    grid = np.arange(audio.shape[1]) / sr
    tracks = np.stack([np.interp(grid, times, rate) for rate in rates])
    return Support(info, audio, tracks)


def staged_test_metadata(manifest, destination):
    """Separate PCM provenance step; write metadata only, not test audio to the fitter."""
    rows, digest = read_manifest(manifest)
    targets = [load_support(row, manifest).source for row in rows if row["split"] == "test"]
    write_json(destination, {"manifest_sha256": digest, "targets": targets})


def test_controls(target, manifest):
    with np.load(manifest.parent / target["file"], allow_pickle=False) as archive:
        rates, times = archive["rates"], archive["times_s"]
    if sha_array(rates) != target["rates_sha256"] or sha_array(times) != target["times_sha256"]:
        raise ValueError(f"Test controls changed since provenance staging: {target['id']}")
    grid = np.arange(target["n_samples"]) / target["sr"]
    return np.stack([np.interp(grid, times, rate) for rate in rates])


def publication_artifacts(fits, receipts, metadata):
    """Identities must agree with the final local fit marker before R2 publication."""
    fit = json.loads((fits / "fit_receipt.json").read_text())
    targets = json.loads(metadata.read_text())["targets"]
    artifacts = []
    if fit["status"] == "trained":
        state = fits / "state.tgz"
        if sha_file(state) != fit["state_sha256"]:
            raise ValueError(f"Fit archive changed after readiness: {state}")
        artifacts.append(state)
        for name in ("geometry.json", "geometry.npz"):
            path = fits / name
            if sha_file(path) != fit["geometry_sha256"][name]:
                raise ValueError(f"Geometry changed after readiness: {path}")
            artifacts.append(path)
    elif fit["status"] != "inapplicable":
        raise ValueError(f"Unexpected fit status {fit['status']!r}")
    for target in targets:
        path = receipts / f"{target['id']}.json"
        rec = json.loads(path.read_text())
        if rec["target"] != target or any(
            rec.get(k) != fit.get(k)
            for k in ("method", "rig", "state_sha256", "status", "manifest_sha256")
        ):
            raise ValueError(f"Fit and prediction receipt disagree: {path}")
        artifacts.append(path)
    return artifacts


def source_identity(support):
    row = support.source
    return tuple(
        row.get(key) for key in ("dataset", "parent_version", "key", "role", "setting", "mics")
    )


def contiguous_groups(supports):
    """Concatenate only observed, sample-adjacent PCM of the same staged parent/view."""
    groups = []
    ordered = sorted(supports, key=lambda s: (str(source_identity(s)), s.source["start_s"]))
    for support in ordered:
        if groups:
            prev = groups[-1][-1]
            a, b = prev.source, support.source
            if (
                source_identity(prev) == source_identity(support)
                and abs((b["start_s"] - a["end_s"]) * SR) < 1e-4
                and abs((b["start_s"] - a["start_s"]) * SR - a["n_samples"]) < 1e-4
            ):
                groups[-1].append(support)
                continue
        groups.append([support])
    return groups


def train_clips(rig, groups, length):
    from experiments.generator_paper.cases import FlightClip

    clips = []
    group_by_key = {}
    for group in groups:
        if sum(s.audio.shape[1] for s in group) < length:
            continue
        first = group[0].source
        key = first["id"]
        audio = (
            group[0].audio if len(group) == 1 else np.concatenate([s.audio for s in group], axis=-1)
        )
        tracks = (
            group[0].tracks
            if len(group) == 1
            else np.concatenate([s.tracks for s in group], axis=-1)
        )
        # The FlightClip's regime field permits only old paper labels, but neither fitter
        # selects/bins by it. 'transition' is only an interface tag, never a threshold.
        clips.append(
            FlightClip(
                key,
                rig,
                first.get("recording", first["key"]),
                first["start_s"],
                SR,
                audio,
                tracks,
                SR,
                audio,
                "transition",
                {
                    "split": "calibration",
                    "label_key": "frozen staged shaft RPS",
                    "dataset_pin": f"{first['dataset']}@{first.get('parent_version')}",
                },
            )
        )
        group_by_key[key] = group
    return clips, group_by_key


def framing(method):
    if method == "eone":
        from experiments.generator_paper import eone_baseline as native

        settings = native.EoneSettings()
        # Its STFT uses its own centered zero padding and the rate mean excludes
        # padding. Keep at least two center positions; do not pad staged PCM.
        return settings.harmonic_hop, 1, settings.piece_samples
    from experiments.generator_paper import engine_neural as native

    api = native._runtime(None)
    settings = native.EngineSettings()
    cfg = native._config(api, method, settings)
    extractor = api.data.create_extractor(cfg)
    loss = cfg["loss"]
    harm = loss["harm_loss_params"]
    minimum = max(
        2 * extractor.shift + 1,
        max(loss["stft_loss_params"]["fft_sizes"]) // 2 + 1,
        harm["win_size"] + harm["hop_size"],
    )
    return (
        (minimum + extractor.frame_size - 1) // extractor.frame_size * extractor.frame_size,
        extractor.frame_size,
        settings.chunk_size,
    )


def intervals_used(method, report, length):
    if method == "eone":
        return [
            (p["clip_key"], p["start_sample_in_clip"], p["n_samples"])
            for p in report["pieces"]["manifest"]
        ]
    return [
        (c["key"], start, length)
        for c in report["calibration"]
        for start in c["chunk_starts_samples"]
    ]


def train_inventory(supports, groups, intervals):
    """Map native windows back onto frozen supports; retain both exposure and coverage."""
    masks = {s.source["id"]: np.zeros(s.audio.shape[1], dtype=bool) for s in supports}
    exposures = dict.fromkeys(masks, 0)
    obs = []
    for key, start, n in intervals:
        offset = 0
        for part in groups[key]:
            ident = part.source["id"]
            lo, hi = max(0, start - offset), min(part.audio.shape[1], start + n - offset)
            if hi > lo:
                masks[ident][lo:hi] = True
                exposures[ident] += hi - lo
                obs.append(part.tracks[:, lo:hi])
            offset += part.audio.shape[1]
    inventory = []
    for support in supports:
        src = support.source
        ident = src["id"]
        used = int(masks[ident].sum())
        inventory.append(
            dict(
                src,
                used_samples=used,
                exposure_samples=exposures[ident],
                status="used" if used else "not_used",
                reason=(None if used else "no complete native training frame"),
            )
        )
    return inventory, np.concatenate(obs, axis=-1) if obs else None


@contextmanager
def engine_cardinality(native, rotors):
    prior = native._N_ROTORS
    native._N_ROTORS = rotors
    try:
        yield
    finally:
        native._N_ROTORS = prior


def fit_native(method, rig, clips, checkpoint, length, device, rotors, blades):
    if method == "eone":
        from experiments.generator_paper import eone_baseline as native

        native.SUPPORTED_RIGS = (
            rig,
        )  # The original allow-list applied only to its flight campaign.
        settings = replace(native.EoneSettings(), piece_s=length / SR)
        native.fit_eone(clips, seed=SEED, checkpoint=checkpoint, settings=settings, device=device)
        payload = native.torch.load(checkpoint, map_location="cpu", weights_only=True)
        report = json.loads(payload["report_json"])
        report["historical_flight_adapter_deviations"] = report["deviations"].copy()
        report["deviations"][2:4] = [
            f"{rotors} supplied independent source rows, integer shaft orders 1..{settings.n_orders}. "
            "An aggregate observation remains one row; no unobserved shafts are synthesized.",
            f"{report['n_mics']} native channels use per-mic curves and shared source excitations.",
        ]
        report["deviations"][7] = (
            f"Stationary fit uses {report['pieces']['n']} nonoverlapping train-only pieces of "
            f"{length} samples each and one joint microphone set; no FLY125 component."
        )
        report["adapter_choices"]["harmonic_orders"] = (
            f"shaft orders k = 1..{settings.n_orders}; blade-pass multipliers k/{blades}"
        )
        report["blades"] = blades
        payload["report_json"] = json.dumps(report, allow_nan=False, sort_keys=True)
        native.torch.save(payload, checkpoint)
        return native, report
    from experiments.generator_paper import engine_neural as native

    # Upstream models are single-source; the adapter's number of copies is the
    # staged real track count, not an extra/resampled auxiliary observation.
    settings = replace(native.EngineSettings(), chunk_size=length)
    with engine_cardinality(native, rotors):
        report = native.fit_engine(
            clips, checkpoint, method=method, seed=SEED, device=device, settings=settings
        )
    report["native_pipeline_deviations"][0] = (
        f"{rotors} supplied RPS rows, each driving one intact source per mono target. Native spectral term once "
        "per real mixture; native harmonic term reduced across mixture/track pairs. No invented shafts or isolation."
    )
    report["native_pipeline_deviations"][2] = (
        f"Stationary chunk length {length} samples, selected from train support lengths only. Native 50% overlap."
    )
    write_json(checkpoint, report)
    return native, report


def load_model(native, method, checkpoint, device):
    if method == "eone":
        fit = native.EoneFit.load(checkpoint)  # Includes native fit-time probe validation.
        return fit, lambda rates: native.render_eone(
            fit, rates, sr=SR, rng=np.random.default_rng(SEED)
        )
    rotors = json.loads(checkpoint.read_text())["n_rotors"]
    with engine_cardinality(native, rotors):
        fit = native.load_engine(checkpoint, device=device)

    def render(rates):
        with engine_cardinality(native, rotors):
            return fit.render(rates, sr=SR, rng=np.random.default_rng(SEED))

    return fit, render


def head_summaries(native, method, fit, hull, obs):
    """Read transformed physical controls with hooks on the pinned source's native heads."""
    torch = fit._api.torch
    settings = native.EngineSettings(**fit.report["settings"])
    cfg = native._config(fit._api, method, settings)
    half_second = SR // 2
    models = fit._models_for(cfg, half_second)
    extractor = fit._api.data.create_extractor(cfg)
    device = fit._device
    grid = np.arange(20.0, 221.0, 5.0)
    supported = (grid >= hull[:, :1]) & (grid <= hull[:, 1:])
    # Include one in-hull point for a constant-speed or narrow-hull support.
    probes = np.broadcast_to(grid, supported.shape).copy()
    probes = np.concatenate((hull.mean(axis=1, keepdims=True), probes), axis=1)
    supported = np.concatenate((np.ones((hull.shape[0], 1), dtype=bool), supported), axis=1)
    frame_counts = np.zeros_like(probes, dtype=np.int64)
    if method == "hpn":
        observed = obs.reshape(obs.shape[0], -1, extractor.frame_size).mean(axis=-1)
        extra_points = np.full((obs.shape[0], 5), np.nan)
        extra_counts = np.zeros(extra_points.shape, dtype=np.int64)
        for r, track in enumerate(observed):
            bands = np.floor(track).astype(np.int64)
            distinct, counts = np.unique(bands, return_counts=True)
            for j, i in enumerate(np.argsort(-counts, kind="stable")[:5]):
                values = track[bands == distinct[i]]
                extra_points[r, j] = np.partition(values, len(values) // 2)[len(values) // 2]
                extra_counts[r, j] = counts[i]
        probes = np.concatenate((probes, extra_points), axis=1)
        supported = np.concatenate((supported, extra_counts > 0), axis=1)
        frame_counts = np.concatenate((frame_counts, extra_counts), axis=1)
    out = {}
    for m, sources in enumerate(models):
        for r, source in enumerate(sources):
            hooks = {}
            a = source.cylinder_head if method == "ptr" else source.harmonic_head
            handles = [
                a.register_forward_hook(lambda _m, _x, y, hooks=hooks: hooks.update(h=y)),
                source.noise_head.register_forward_hook(
                    lambda _m, _x, y, hooks=hooks: hooks.update(n=y)
                ),
            ]
            try:
                with torch.inference_mode(), native._seeded(torch, SEED, device):
                    for j in np.flatnonzero(supported[r]):
                        speed = torch.full((1, half_second), float(probes[r, j]), device=device)
                        x, u = native._native_features(
                            torch, extractor, speed, cfg["dataset"]["rpm_range"][-1]
                        )
                        metadata = fit.report["controls"]
                        x = (x - x.new_tensor(metadata["feature_mean_by_rotor"][r])) / x.new_tensor(
                            metadata["feature_std_by_rotor"][r]
                        )
                        source(x, u)
                        # Final native controller frame at a held speed, before synthesis gates.
                        h = [v[0, -1].cpu().numpy() for v in hooks["h"]]
                        noise = hooks["n"][0, -1].cpu().numpy()
                        fields = (
                            {
                                "excitation_harmonic_gain": h[0].reshape(source.num_cylinders, -1),
                                "cylinder_fm_ratio": h[1],
                                "cylinder_pulse_shape_rad": h[2],
                                "noise_shape_rad": noise[source.num_noisebands : -2],
                            }
                            if method == "ptr"
                            else {
                                "excitation_harmonic_gain": h[1],
                                "harmonic_shaft_order": 2 * h[0],
                                "noise_mod_exponents": noise[
                                    source.num_noisebands : source.num_noisebands
                                    + source.num_modulators
                                ],
                                "noise_mod_weights": noise[-2 - source.num_modulators : -2],
                            }
                        )
                        fields.update(
                            noise_bank_gain=noise[: source.num_noisebands],
                            pulse_flow_gain=noise[-2:],
                        )
                        for name, value in fields.items():
                            if name not in out:
                                out[name] = np.full(
                                    (len(models), len(sources), probes.shape[1], *value.shape),
                                    np.nan,
                                    dtype=np.float32,
                                )
                            out[name][m, r, j] = value
            finally:
                for handle in handles:
                    handle.remove()
    return dict(
        out, probe_rps=probes, probe_supported=supported, probe_native_frame_count=frame_counts
    )


def eone_knot_moments(native, fit, obs, blades):
    """Exact geometry quadrature over the frames of the original native fit pieces."""
    cfg = fit.settings
    piece_array = obs.reshape(obs.shape[0], -1, cfg.piece_samples)
    if piece_array.shape[1] != fit.report["pieces"]["n"]:
        raise ValueError("Native fitted EONE piece count did not reproduce")
    masks, common = [], []
    for piece in piece_array.transpose(1, 0, 2):
        ctl = native._controls(piece, cfg, native.torch.device("cpu"))
        masks.append(ctl.mask.numpy().astype(np.float64))
        bpf = blades * ctl.frame_rps
        common.append((bpf >= 125.0) & (4.0 * bpf <= 3200.0))
    mask = np.concatenate(masks, axis=1)
    valid = np.concatenate(common, axis=1)
    weights = np.asarray(fit.report["knot_coverage_frames"]["per_rotor_knot"])
    np.testing.assert_allclose(mask.sum(axis=1), weights, rtol=1e-5, atol=1e-4)
    subset = np.where(valid[..., None], mask, 0)
    return {
        "knot_training_weight": weights,
        "knot_training_second_moment": np.einsum("rfp,rfq->rpq", mask, mask),
        "knot_training_frame_count": np.full(obs.shape[0], mask.shape[1]),
        "knot_bpf125_3200_second_moment": np.einsum("rfp,rfq->rpq", subset, subset),
        "knot_bpf125_3200_frame_count": valid.sum(axis=1),
    }


def save_geometry(out, method, native, fit, obs, supports, provenance, state_sha):
    hull = np.stack((obs.min(1), obs.max(1)), axis=1)
    hist_edges = np.arange(np.floor(obs.min()), np.ceil(obs.max()) + 2)
    hist = np.stack([np.histogram(track, bins=hist_edges)[0] for track in obs])
    arrays = dict(train_rps_hull=hull, train_rps_hist_edges=hist_edges, train_rps_hist_samples=hist)
    meta = {
        "method": METHODS[method],
        "blades": supports[0].source["blades"],
        "mic_rows": supports[0].source["mics"],
        "n_tracks": obs.shape[0],
        "sample_rate": SR,
        "rig": provenance["rig"],
        "manifest_sha256": provenance["manifest_sha256"],
        "state_sha256": state_sha,
        "band_hz_by_support": {
            s.source["id"]: s.source.get(
                "band_hz",
                s.source.get("fit_band_hz", [0, min(SR, s.source.get("native_sr") or SR) / 2]),
            )
            for s in supports
        },
        "band_definition": "staged observation/fit band if recorded, otherwise nominal digitized Nyquist, not a claim about transducers",
        "rps_exposure": "samples in the native fit-window inventory, each eligible window once, including overlap; not the per-epoch batch draw count",
    }
    if method == "eone":
        arrays.update(
            knot_rps=fit.knot_rpm / 60,
            harmonic_peak=fit.harmonic_curves,
            noise_band_rms=fit.noise_curves,
            shaft_order=np.arange(1, fit.settings.n_orders + 1),
            **eone_knot_moments(native, fit, obs, meta["blades"]),
            band_center_hz=native.noise_band_layout(fit.settings)["centre_hz"],
        )
        meta.update(
            kind="direct_fit_positive_amplitude_curves",
            amplitude_units="staged PCM; cosine peak / noise band RMS",
            harmonic_alias_gate_hz=[fit.settings.pass_hz, SR / 2],
            dimensions="(mic, track, component, knot)",
            gain_grid_edge_policy="hold nearest fitted end knot; supplied RPS still governs phase",
            knot_second_moments="Sum of outer products of native float32 two-knot masks across the original complete optimization pieces, one weight per native control frame; common subset requires all BPF orders 1, 2, 4 in [125, 3200] Hz.",
            training_fraction_above_gain_grid=np.mean(obs > fit.knot_rpm[-1] / 60, axis=1).tolist(),
        )
    else:
        arrays.update(head_summaries(native, method, fit, hull, obs))
        meta.update(
            kind="conditional_output_head_only",
            dimensions="(mic, track, probe, component...) where applicable",
            probe="0.5 s held shaft RPS, final native frame, zero torque; in-hull midpoint, common 5 RPS grid, then for HPN one actual frame rate per five most occupied 1-RPS bins (native fit-window inventory).",
            amplitude_units="native internal excitation gains, not acoustic PCM amplitudes nor comparable with EONE curves",
            caveat="Head controls before subsequent conditioning, anti-aliasing, interference and filtering; oscillator/cylinder slots are non-identifiable. Ignore PTR jitter/offset output (unused natively). NaN only at unsupported probes.",
        )
    write_json(out / "geometry.json", meta)
    np.savez_compressed(out / "geometry.npz", **cast(dict[str, Any], arrays))


def fit(args):
    """Fit and restore pooled native generator-paper baselines on frozen stationary supports."""
    rows, manifest_digest = read_manifest(args.manifest)
    train_rows = [r for r in rows if r["split"] == "fit"]
    test_rows = [r for r in rows if r["split"] == "test"]
    if not train_rows or not test_rows or any(Path(r["id"]).name != r["id"] for r in rows):
        raise ValueError("Manifest must contain frozen fit/test supports with atomic IDs")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated support IDs")
    if any(r["rig"].casefold() != args.rig.casefold() for r in rows):
        raise ValueError(f"The manifest does not belong to {args.rig}")
    identity = ("dataset", "parent_version", "key", "role")
    for train in train_rows:
        for test in test_rows:
            if all(train.get(k) == test.get(k) for k in identity):
                common = min(train["end_s"], test["end_s"]) - max(train["start_s"], test["start_s"])
                if common > 1e-5:  # Match the common scorer's sub-sample tolerance.
                    raise ValueError(
                        f"Overlapping held-out and training source spans: {train['id']}, {test['id']}"
                    )
    mics = mic_ids(train_rows[0])
    r = train_rows[0]["n_rotors"]
    blades = train_rows[0]["blades"]
    if mics is None or any(
        (x["n_channels"], mic_ids(x), x["n_rotors"], x["blades"]) != (len(mics), mics, r, blades)
        for x in train_rows + test_rows
    ):
        raise ValueError("Frozen train/test mic or RPS layout is inconsistent")
    method, rig = args.method, args.rig
    method_id = METHODS[method]
    fits = args.root / "fits" / method_id / rig
    preds = args.root / "pred" / method_id / rig
    receipts = args.root / "pred_receipts" / method_id / rig
    for path in (fits, preds, receipts):
        path.mkdir(parents=True, exist_ok=True)
    if (fits / "fit_receipt.json").exists():
        raise FileExistsError(
            f"{fits} already has a finished fit; use archived-state replay, not another fit"
        )
    native_source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "experiments"
        / "generator_paper"
        / ("eone_baseline.py" if method == "eone" else "engine_neural.py")
    )
    provenance = dict(
        schema=SCHEMA,
        method=method_id,
        rig=rig,
        seed=SEED,
        source_overlay_sha256=args.source_sha,
        native_source_sha256=sha_file(native_source),
        manifest_path=str(args.manifest),
        manifest_sha256=manifest_digest,
        sample_rate=SR,
        mics=mics,
        blades=blades,
        rotor_rows=r,
        operating_mode="one pooled fit; original staged row order and native scale",
    )
    provenance["geometry_eligibility"] = (
        "direct_fitted_curve_bank" if method == "eone" else "conditional_output_head_only"
    )
    staged = json.loads(args.targets.read_text())
    targets = staged["targets"]
    if staged["manifest_sha256"] != provenance["manifest_sha256"] or [x["id"] for x in targets] != [
        r["id"] for r in test_rows
    ]:
        raise ValueError("Test metadata does not cover exactly the frozen test supports")
    train = [load_support(row, args.manifest) for row in train_rows]
    groups = contiguous_groups(train)
    lengths = [sum(s.audio.shape[1] for s in group) for group in groups]
    minimum, step, default = framing(method)
    admissible = [n for n in lengths if n >= minimum]
    length = min(default, min(admissible) // step * step) if admissible else None
    framing_info = dict(
        minimum_samples=minimum,
        frame_multiple=step,
        native_piece_samples=default,
        used_piece_samples=length,
        groups=[
            dict(ids=[s.source["id"] for s in group], samples=n)
            for group, n in zip(groups, lengths, strict=True)
        ],
    )
    if length is None:
        reason = f"No contiguous staged fit support reaches the native {minimum}-sample minimum; longest {max(lengths)} samples. No padded or synthetic targets."
        inventory, _ = train_inventory(train, {}, [])
        receipt = dict(
            provenance,
            status="inapplicable",
            reason=reason,
            framing=framing_info,
            training_supports=inventory,
        )
        for target in targets:
            write_json(
                receipts / f"{target['id']}.json",
                dict(provenance, status="inapplicable", reason=reason, target=target),
            )
        write_json(fits / "fit_receipt.json", receipt)
        return

    if args.require_inapplicable:
        raise ValueError(f"{method_id}/{rig} has admissible training frames; this job cannot train")

    clips, group_by_key = train_clips(rig, groups, length)
    with tempfile.TemporaryDirectory(prefix=".native-", dir=fits) as scratch:
        temp = Path(scratch)
        checkpoint = temp / ("native.pt" if method == "eone" else "native.json")
        native, report = fit_native(method, rig, clips, checkpoint, length, args.device, r, blades)
        intervals = intervals_used(method, report, length)
        inventory, obs = train_inventory(train, group_by_key, intervals)
        state = temp / "state.tgz"
        members = (
            [checkpoint] if method == "eone" else [checkpoint, temp / report["weights"]["file"]]
        )
        with tarfile.open(state, "w:gz") as tar:
            for member in members:
                tar.add(member, arcname=member.name)
        state_sha = sha_file(state)
        checkpoint_sha = sha_file(checkpoint)
        fit, render = load_model(native, method, checkpoint, args.device)
        probe = clips[0].rps[:, : min(length, SR)]
        original = render(probe)
        del fit, render
        moved = temp / "restored"
        moved.mkdir()
        with tarfile.open(state, "r:gz") as tar:
            tar.extractall(moved, filter="data")
        fit, render = load_model(native, method, moved / checkpoint.name, args.device)
        replay = render(probe)
        rms = float(np.sqrt(np.mean(original.astype(np.float64) ** 2)))
        if rms == 0 or not np.isfinite(rms):
            raise ValueError("Restored real-control probe must have finite nonzero RMS")
        atol = max(1e-8, rms * 1e-4)
        np.testing.assert_allclose(replay, original, rtol=5e-4, atol=atol)
        replay_info = {
            "max_abs_error": float(np.max(np.abs(replay - original))),
            "rms": rms,
            "rtol": 5e-4,
            "atol": atol,
            "samples": probe.shape[1],
            "pcm_sha256": sha_array(replay),
        }
        native_runtime = (
            "repository EONE RPS curve bank; original private encoder/decoder or pretrained checkpoint not available"
            if method == "eone"
            else "intact official PTR/HPN sources, public checkout at pinned file hashes"
        )
        receipt = dict(
            provenance,
            status="trained",
            framing=framing_info,
            training_supports=inventory,
            state_sha256=state_sha,
            native_checkpoint_sha256=checkpoint_sha,
            restored_fit_check=replay_info,
            native_runtime=native_runtime,
            epochs=report["training"]["completed_epochs"] if method == "eone" else report["epochs"],
            native_windows=len(intervals),
            optimizer_updates=report["training"]["completed_steps"]
            if method == "eone"
            else report["optimizer_steps_per_mic"],
            optimizer_update_unit="joint" if method == "eone" else "per_mic",
            device=args.device,
        )
        if method == "eone":
            receipt["gain_grid"] = {
                "upper_shaft_rps": fit.knot_rpm[-1] / 60,
                "train_fraction_above": np.mean(obs > fit.knot_rpm[-1] / 60, axis=1).tolist(),
                "policy": "terminal gain knot held; actual RPS remains the frequency and phase control",
            }
        os.replace(state, fits / state.name)
        for target in targets:
            draw = render(test_controls(target, args.manifest))
            expected_shape = (target["n_channels"], target["n_samples"])
            if (
                draw.shape != expected_shape
                or draw.dtype.kind != "f"
                or not np.isfinite(draw).all()
            ):
                raise RuntimeError(f"{method_id}/{rig}/{target['id']}: invalid native draw")
            ident = target["id"]
            pred = preds / f"{ident}.npy"
            temporary = preds / f".{ident}.{os.getpid()}.npy"
            np.save(temporary, draw, allow_pickle=False)
            os.replace(temporary, pred)
            write_json(
                receipts / f"{ident}.json",
                dict(
                    provenance,
                    status="trained",
                    target=target,
                    state_sha256=state_sha,
                    native_checkpoint_sha256=checkpoint_sha,
                    pred_file=str(pred),
                    shape=list(draw.shape),
                    dtype=str(draw.dtype),
                    pred_pcm_sha256=sha_array(draw),
                    pred_file_sha256=sha_file(pred),
                    interpolation="piecewise linear, endpoint hold on staged knots",
                    phase_alignment="none; native source phase/initialization with seed 0",
                    normalization="none",
                ),
            )
        save_geometry(fits, method, native, fit, obs, train, provenance, state_sha)
        receipt["geometry_sha256"] = {
            name: sha_file(fits / name) for name in ("geometry.json", "geometry.npz")
        }
        write_json(fits / "fit_receipt.json", receipt)
        print(
            f"complete {method_id}/{rig}: {len(test_rows)} frozen validation draws, {len(intervals)} training windows",
            flush=True,
        )


def manifests(root):
    gpfs = root.parent
    paths = {
        p.parent.name: p for p in (gpfs / "hns-stationary-all" / "data").glob("*/manifest.json")
    }
    paths["avq"] = gpfs / "hns-stationary-rig-20261128" / "data" / "manifest.json"
    paths["dregon"] = root / "data" / "dregon" / "manifest.json"
    if set(paths) != {
        "3dr_iris",
        "agh",
        "agh_motor4",
        "avq",
        "dregon",
        "f330",
        "f450",
        "kuleuven",
        "maverick",
        "nss",
        "salford",
    }:
        raise ValueError(f"Unexpected stationary manifest set: {paths}")
    return paths


def cold_load(root, manifest, method, rig, sources, bind_geometry):
    method_id = METHODS[method]
    fit_dir = root / "fits" / method_id / rig
    fit_receipt = json.loads((fit_dir / "fit_receipt.json").read_text())
    if (fit_receipt["status"], fit_receipt["method"], fit_receipt["rig"]) != (
        "trained",
        method_id,
        rig,
    ):
        raise ValueError(f"Wrong ready fit for {method_id}/{rig}")
    artifact = fit_dir / "state.tgz"
    rows, digest = read_manifest(manifest)
    if (
        sha_file(artifact) != fit_receipt["state_sha256"]
        or digest != fit_receipt["manifest_sha256"]
    ):
        raise ValueError(f"Fit archive or source manifest mismatch for {method_id}/{rig}")
    if method == "eone":
        from experiments.generator_paper import eone_baseline as native
    else:
        from experiments.generator_paper import engine_neural as native

    with tempfile.TemporaryDirectory(prefix="stcmp-portability-") as scratch:
        with tarfile.open(artifact, "r:gz") as tar:
            tar.extractall(scratch, filter="data")
        checkpoint = Path(scratch) / ("native.pt" if method == "eone" else "native.json")
        if sha_file(checkpoint) != fit_receipt["native_checkpoint_sha256"]:
            raise ValueError(f"Restored native SHA does not match receipt for {method_id}/{rig}")
        fit, render = load_model(native, method, checkpoint, "cpu")
        receipt_dir = root / "pred_receipts" / method_id / rig
        expected = {item["id"]: item for item in sources if item["split"] == "test"}
        targets = sorted(receipt_dir.glob("*.json"))
        if {path.stem for path in targets} != set(expected):
            raise ValueError(
                f"Prediction receipts do not cover exactly frozen test IDs for {method_id}/{rig}"
            )
        checks = []
        saved_on_cpu = fit_receipt.get("render_device", fit_receipt.get("device")) == "cpu"
        comparison = (
            "bitwise EONE CPU equality"
            if method == "eone"
            else "same-device PTR CPU equality, native replay tolerance"
            if saved_on_cpu
            else "CPU portability only; saved neural draw used CUDA"
        )
        for target in targets:
            receipt = json.loads(target.read_text())
            source = expected[target.stem]
            if any(
                receipt.get(k) != fit_receipt.get(k)
                for k in ("status", "method", "rig", "manifest_sha256", "state_sha256")
            ) or any(receipt["target"].get(k) != v for k, v in source.items() if k != "npz_sha256"):
                raise ValueError(f"Stale or wrong-source prediction receipt: {target}")
            rates = test_controls(receipt["target"], manifest)
            draw = render(rates)
            saved_path = root / "pred" / method_id / rig / f"{receipt['target']['id']}.npy"
            genuine = np.load(saved_path, allow_pickle=False)
            if (
                list(draw.shape) != receipt["shape"]
                or genuine.shape != draw.shape
                or not np.isfinite(draw).all()
                or not np.any(draw != 0)
                or sha_array(genuine) != receipt["pred_pcm_sha256"]
                or sha_file(saved_path) != receipt["pred_file_sha256"]
            ):
                raise ValueError(f"Failed real-control restored draw check: {target}")
            if method == "eone":
                np.testing.assert_array_equal(genuine, draw)
            elif saved_on_cpu:
                rms = float(np.sqrt(np.mean(genuine.astype(np.float64) ** 2)))
                np.testing.assert_allclose(draw, genuine, rtol=5e-4, atol=max(1e-8, rms * 1e-4))
            checks.append(
                {
                    "id": receipt["target"]["id"],
                    "shape": list(draw.shape),
                    "cold_draw_sha256": sha_array(draw),
                    "saved_draw_sha256": sha_array(genuine),
                    "bitwise_equal": bool(np.array_equal(draw, genuine)),
                    "max_abs_error": float(np.max(np.abs(draw.astype(np.float64) - genuine))),
                }
            )
        if bind_geometry:
            train = [load_support(row, manifest) for row in rows if row["split"] == "fit"]
            length = fit_receipt["framing"]["used_piece_samples"]
            _, groups = train_clips(rig, contiguous_groups(train), length)
            inventory, obs = train_inventory(
                train, groups, intervals_used(method, fit.report, length)
            )
            fields = (
                "id",
                "used_samples",
                "exposure_samples",
                "pcm_sha256",
                "rates_sha256",
                "times_sha256",
            )

            def exposure(rows):
                return [tuple(row[k] for k in fields) for row in rows]

            if exposure(inventory) != exposure(fit_receipt["training_supports"]):
                raise ValueError(f"Training evidence failed to reproduce {method_id}/{rig}")
            fit_receipt["training_supports"] = inventory
            save_geometry(
                fit_dir, method, native, fit, obs, train, fit_receipt, fit_receipt["state_sha256"]
            )
            fit_receipt["geometry_sha256"] = {
                name: sha_file(fit_dir / name) for name in ("geometry.json", "geometry.npz")
            }
            fit_receipt["geometry_binding"] = (
                "re-exported without refitting from checked archived state and reproduced actual train exposure"
            )
            if method == "eone":
                fit = cast("EoneFit", fit)  # load_model returns an EoneFit for eone
                fit_receipt["gain_grid"] = {
                    "upper_shaft_rps": fit.knot_rpm[-1] / 60,
                    "train_fraction_above": np.mean(obs > fit.knot_rpm[-1] / 60, axis=1).tolist(),
                    "policy": "terminal gain knot held; actual RPS remains the frequency and phase control",
                }
            write_json(fit_dir / "fit_receipt.json", fit_receipt)
        return {
            "state_sha256": fit_receipt["state_sha256"],
            "device": "cpu",
            "checks": checks,
            "policy": comparison,
        }


def verify(args):
    """Verify frozen NPZ inputs and independently cold-load representative completed states on GPFS."""
    paths = manifests(args.root)
    archive_checks = {}
    for rig, path in sorted(paths.items()):
        rows, digest = read_manifest(path)
        checked = [load_support(row, path).source for row in rows]
        archive_checks[rig] = {"manifest_sha256": digest, "supports": checked}
        print(f"Verified {rig}: {len(checked)} frozen archives", flush=True)
    restored = {}
    for key in args.replay:
        method, rig = key.split("/", 1)
        restored[key] = cold_load(
            args.root, paths[rig], method, rig, archive_checks[rig]["supports"], args.bind_geometry
        )
        print(f"Cold-replayed {key}", flush=True)
    write_json(args.out, {"archive_checks": archive_checks, "restored": restored})


def main() -> None:
    top = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = top.add_subparsers(dest="cmd", required=True)
    parser = sub.add_parser("fit", help=fit.__doc__, description=fit.__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("rig")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--require-inapplicable", action="store_true")
    p = sub.add_parser("verify", help=verify.__doc__, description=verify.__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", nargs="*", default=())
    p.add_argument(
        "--bind-geometry",
        action="store_true",
        help="re-export geometry from verified frozen state, never retrain",
    )
    args = top.parse_args()
    (fit if args.cmd == "fit" else verify)(args)


if __name__ == "__main__":
    main()
