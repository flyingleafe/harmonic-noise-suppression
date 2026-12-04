"""Coloured Lee et al. coefficient GP, opt-in to the crossflight harmonic ceiling.

Each 16 kHz calibration frame is projected on the same 64 blade-pass orders
per rotor, with a samplewise 7.9–8 kHz taper in the design. Only identifiable
aligned pairs from that frame are observed. The seven inputs are nominal
mic XYZ and four mean shaft rates; the fixed 513 outputs are DC and paired
sin/cos coefficients. Only training-supported outputs get a GP.

Each epoch takes a full-batch Adam step on each task's exact marginal
likelihood using only its observed training rows. Validation scores the
exact joint conditional density of the observed, training-supported
coefficients, including likelihood noise. The renderer uses the live GP
posterior mean with the training support mask and the same carrier taper.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import gpytorch
import numpy as np
import torch
from crossflight_compute import charge_as
from crossflight_geometry import positions
from linear_operator.operators import DenseLinearOperator

from data_processing.egonoise_gp import _make_gp
from data_processing.noise_model.resample import AA_PASS_HZ, AA_STOP_HZ
from experiments.generator_paper import gp_baseline as G
from experiments.generator_paper.metrics import _jsonable

SCHEMA = "crossflight-gp/3"
SR = 16_000
BLADES = 2  # M100 (md2, November) and X500 V2 (d3set, 1045 props) are 2-blade
N_ROTORS = 4
N_HARMONICS = 64
CARRIER_BAND = (AA_PASS_HZ, AA_STOP_HZ)
FRAME_S = 1.0
#: Exact Cholesky for every kernel size (gpytorch switches to stochastic CG above 800).
EXACT = 1 << 30


def mic_features(rig: str, n_mics: int) -> tuple[np.ndarray, tuple[str, ...], str]:
    """Three metric microphone coordinates on every rig, in recording-channel order."""
    pos, _, source = positions(rig)
    if pos.shape != (n_mics, 3):
        raise ValueError(f"{rig}: geometry {pos.shape} does not match {n_mics} channels")
    return pos, G.INPUT_NAMES[:3], source


def extract(
    split: dict[str, np.ndarray], cfg: G.LeeSettings, mic_pos: np.ndarray
) -> dict[str, Any]:
    """Project full 1-s frames; masks are per frame and shared by its microphones."""
    audio, rps = split["audio"], split["rps"]
    n_frame = int(round(cfg.frame_s * SR))
    n_mics, n_rot = audio.shape[1], rps.shape[1]
    xs, ws, levels, sds, ranks, widths, fracs = [], [], [], [], [], [], []
    masks: list[np.ndarray] = []
    psd_sum = freqs = None
    for i in range(audio.shape[0]):
        for j in range(audio.shape[-1] // n_frame):
            a0 = j * n_frame
            r = np.asarray(rps[i, :, a0 : a0 + n_frame], dtype=np.float64)
            y = np.asarray(audio[i, :, a0 : a0 + n_frame], dtype=np.float64).T
            proj = G._project_frame(y, r, SR, cfg, True, carrier_band=CARRIER_BAND)
            frame_rps = r.mean(axis=1)
            xs.append(
                np.concatenate([mic_pos, np.broadcast_to(frame_rps, (n_mics, n_rot))], axis=1)
            )
            ws.append(proj["aligned"])
            masks.append(proj["observed_tasks"])
            levels.append(float(frame_rps.mean()))
            sds.append(proj["residual_sd"])
            widths.append(proj["design_width"])
            ranks.append(proj["rank"])
            fracs.append(proj["residual_energy_fraction"])
            freqs = proj["freqs"]
            psd_sum = proj["psd"] if psd_sum is None else psd_sum + proj["psd"]
    if psd_sum is None or freqs is None:
        raise ValueError("the split has no full GP frames")
    return {
        "x": np.concatenate(xs, axis=0),
        "w": np.concatenate(ws, axis=0),
        "masks": np.stack(masks),
        "levels": np.asarray(levels),
        "sds": np.stack(sds, axis=1),
        "freqs": np.asarray(freqs, dtype=np.float64),
        "psd_mean": psd_sum / len(ws),
        "frames": len(ws),
        "ranks": ranks,
        "design_widths": widths,
        "residual_energy_fraction": np.stack(fracs),
    }


def _frame_groups(mask: np.ndarray):
    """Yield task and frame IDs for equal, nonempty frame patterns."""
    unique, group_ids = np.unique(mask.T, axis=0, return_inverse=True)
    for i, pattern in enumerate(unique):
        if pattern.any():
            yield np.flatnonzero(group_ids == i), np.flatnonzero(pattern)


def _mic_rows(frames: np.ndarray, n_mics: int) -> np.ndarray:
    return (frames[:, None] * n_mics + np.arange(n_mics)).ravel()


class _Chunk:
    """Independent, batched exact GPs sharing an identical training set."""

    # gpytorch's ExactGP/__call__ typing does not describe the batched
    # distribution it returns, so the modules are kept as Any.
    model: Any
    likelihood: Any
    tx: torch.Tensor
    ty: torch.Tensor
    mll: Any

    def __init__(
        self, tasks: np.ndarray, train_x: torch.Tensor, train_y: torch.Tensor, lr: float
    ) -> None:
        self.tasks = tasks
        self.model, self.likelihood, self.tx, self.ty = cast(Any, _make_gp(train_x, train_y))
        self.model.to(device=train_x.device, dtype=torch.float64)
        self.mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train_mode(self) -> None:
        self.model.train()  # gpytorch drops stale eval-mode prediction caches on entering train
        self.likelihood.train()


class _ValChunk:
    """Queries for one training chunk; score only observed principal submatrices."""

    def __init__(
        self,
        chunk: _Chunk,
        x: np.ndarray,
        y: np.ndarray,
        frame_mask: np.ndarray,
        n_mics: int,
    ) -> None:
        self.chunk = chunk
        dev = chunk.tx.device
        mask = frame_mask[:, chunk.tasks]
        union = np.flatnonzero(mask.any(axis=1))
        x_rows = x[_mic_rows(union, n_mics)]
        self.x = torch.as_tensor(x_rows, device=dev).expand(chunk.tasks.size, -1, -1)
        self.groups = [
            (
                torch.as_tensor(tasks, device=dev),
                torch.as_tensor(_mic_rows(frames, n_mics), device=dev),
                torch.as_tensor(
                    y[np.ix_(_mic_rows(union[frames], n_mics), chunk.tasks[tasks])].T,
                    device=dev,
                ).contiguous(),
            )
            for tasks, frames in _frame_groups(mask[union])
        ]

    def log_prob(self) -> torch.Tensor:
        c = self.chunk
        c.model.eval()
        c.likelihood.eval()
        pred = c.likelihood(c.model(self.x))
        if len(self.groups) == 1 and self.groups[0][0].numel() == c.tasks.size:
            return pred.log_prob(self.groups[0][2]).sum()
        mean, cov = pred.mean, pred.covariance_matrix
        total = mean.new_zeros(())
        for tasks, rows, y in self.groups:
            mu = mean[tasks[:, None], rows]
            k = cov[tasks[:, None, None], rows[None, :, None], rows[None, None, :]]
            sub = gpytorch.distributions.MultivariateNormal(mu, DenseLinearOperator(k))
            total += sub.log_prob(y).sum()
        return total


class Fit:
    native_sr = SR
    shared_phase = True

    def __init__(
        self,
        train: dict[str, np.ndarray],
        val: dict[str, np.ndarray],
        rig: str,
        device: str,
        seed: int,
        work: Path,
    ) -> None:
        started = time.monotonic()
        if int(train["sample_rate"]) != SR or int(val["sample_rate"]) != SR:
            raise ValueError(f"crossflight GP expects {SR} Hz supports")
        self.rig, self.seed, self.work = rig, int(seed), Path(work)
        self.device = torch.device(device)
        n_mics, n_rot = train["audio"].shape[1], train["rps"].shape[1]
        if n_rot != N_ROTORS or val["rps"].shape[1] != N_ROTORS:
            raise ValueError(f"unified crossflight GP expects {N_ROTORS} rotors")
        if val["audio"].shape[1] != n_mics:
            raise ValueError("train and validation microphone layouts differ")
        for name, split in (("train", train), ("val", val)):
            r = split["rps"]
            if not (np.isfinite(r).all() and r.min() > 0.0 and r.max() <= 600.0):
                raise ValueError(
                    f"{name}: rps must be finite rotor rev/s with 0 < rps <= 600, "
                    f"got [{r.min()}, {r.max()}]"
                )
        mic_pos, mic_names, geometry_source = mic_features(rig, n_mics)
        self.n_mics, self.n_rotors = n_mics, n_rot
        self.mic_positions = mic_pos
        n_frame = int(round(FRAME_S * SR))
        all_frames = train["audio"].shape[0] * (train["audio"].shape[-1] // n_frame)
        cfg = self.settings = G.LeeSettings(
            n_harmonics=N_HARMONICS, n_blades=BLADES, frame_s=FRAME_S, max_frames=all_frames
        )
        n_tasks = self.n_tasks = 1 + 2 * n_rot * N_HARMONICS

        t0 = time.monotonic()
        tr = extract(train, cfg, mic_pos)
        train_extract_s = time.monotonic() - t0

        train_mask = tr["masks"]
        supported = train_mask.any(axis=0)
        self.train_observed = int(train_mask.sum()) * n_mics
        if self.train_observed == 0:
            raise ValueError("no identifiable GP training coefficients")
        self.supported_orders = supported[1::2].reshape(n_rot, N_HARMONICS)
        # The shared input scaler uses training rows with any observation.
        # Each target scaler uses only that task's identifiable training cells.
        x_samples = tr["x"][_mic_rows(np.flatnonzero(train_mask.any(axis=1)), n_mics)]
        self.x_mean = x_samples.mean(axis=0)
        self.x_std = np.where(np.ptp(x_samples, axis=0) > 0, x_samples.std(axis=0), 1.0)
        targets = tr["w"][:, supported]
        self.y_mean = np.zeros(n_tasks)
        self.y_std = np.ones(n_tasks)
        self.y_mean[supported] = np.nanmean(targets, axis=0)
        y_sd = np.nanstd(targets, axis=0)
        self.y_std[supported] = np.where(y_sd > 0, y_sd, 1.0)
        train_x = (tr["x"] - self.x_mean) / self.x_std
        train_y = (tr["w"] - self.y_mean) / self.y_std
        self.bb_rps_grid, self.bb_sigma = G._broadband_table(tr["levels"], tr["sds"])
        self.psd_freqs, self.psd_shape = tr["freqs"], tr["psd_mean"]

        torch.manual_seed(self.seed)
        self._chunks: list[_Chunk] = []
        for tasks, frames in _frame_groups(train_mask):
            rows = _mic_rows(frames, n_mics)
            x = torch.as_tensor(train_x[rows], device=self.device)
            for start in range(0, tasks.size, cfg.gp_task_chunk):
                ids = tasks[start : start + cfg.gp_task_chunk]
                y = torch.as_tensor(train_y[np.ix_(rows, ids)], device=self.device)
                self._chunks.append(_Chunk(ids, x, y, cfg.gp_lr))
        self.epoch = 0

        with charge_as("preprocess_val"):
            t0 = time.monotonic()
            va = extract(val, cfg, mic_pos)
            val_extract_s = time.monotonic() - t0
            val_mask = va["masks"] & supported[None, :]
            self.val_observed = int(val_mask.sum()) * n_mics
            if self.val_observed == 0:
                raise ValueError("no identifiable, training-supported GP validation coefficients")
            val_x = (va["x"] - self.x_mean) / self.x_std
            val_y = (va["w"] - self.y_mean) / self.y_std
            self._val_chunks = [
                _ValChunk(c, val_x, val_y, val_mask, n_mics)
                for c in self._chunks
                if val_mask[:, c.tasks].any()
            ]
        digest = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode())
        for arr in (
            tr["x"],
            tr["w"],
            train_mask,
            va["x"],
            va["w"],
            val_mask,
            self.bb_rps_grid,
            self.bb_sigma,
            self.psd_freqs,
            self.psd_shape,
        ):
            digest.update(np.ascontiguousarray(arr).tobytes())
        self.extraction_sha256 = digest.hexdigest()

        hop = cfg.welch_nperseg - cfg.welch_nperseg // 2
        n_inputs = train_x.shape[1]
        n_supported = int(supported.sum())
        optimized_params = sum(
            p.numel() for chunk in self._chunks for p in chunk.model.parameters()
        )
        self.sizes = {
            "rig": rig,
            "n_mics": n_mics,
            "n_rotors": n_rot,
            "n_harmonics": N_HARMONICS,
            "shaft_order_ceiling": BLADES * N_HARMONICS,
            "n_tasks": n_tasks,
            "n_supported_tasks": n_supported,
            "nominal_order_pairs": n_rot * N_HARMONICS,
            "supported_order_pairs": int(self.supported_orders.sum()),
            "nominal_params": n_tasks * (n_inputs + 3),
            "optimized_params": optimized_params,
            "n_inputs": n_inputs,
            "frame_samples": n_frame,
            "train_frames": tr["frames"],
            "val_frames": va["frames"],
            "train_design_widths": tr["design_widths"],
            "val_design_widths": va["design_widths"],
            "train_ranks": tr["ranks"],
            "val_ranks": va["ranks"],
            "train_points": train_x.shape[0],
            "val_points": val_x.shape[0],
            "gp_train_chunks": [
                {"tasks": c.tasks.size, "points": c.tx.shape[-2]} for c in self._chunks
            ],
            "gp_val_chunks": [
                {"tasks": y.shape[0], "points": y.shape[1]}
                for c in self._val_chunks
                for _, _, y in c.groups
            ],
            "welch_nperseg": cfg.welch_nperseg,
            "welch_hop": hop,
            "welch_segments_per_frame": 1 + (n_frame - cfg.welch_nperseg) // hop,
            "task_chunk": cfg.gp_task_chunk,
            "sample_rate": SR,
            "render_work_sr": cfg.min_work_sr,
            "carrier_taper_hz": CARRIER_BAND,
            "train_observed_cells": self.train_observed,
            "val_observed_cells": self.val_observed,
        }
        nominal_val_cells = val_mask.size * n_mics
        dropped = nominal_val_cells - self.val_observed
        self.report = {
            "schema": SCHEMA,
            "method": "lee2026_gp_colored crossflight adapter (Adam-per-epoch coefficient GP)",
            "seed": self.seed,
            "device": str(self.device),
            "settings": asdict(cfg),
            "sizes": self.sizes,
            "blades": BLADES,
            "carrier_taper_hz": CARRIER_BAND,
            "speed_units": "rotor revolutions per second, onboard track; BPF = blades * rps",
            "train_max_rps": float(np.max(train["rps"])),
            "val_max_rps": float(np.max(val["rps"])),
            "order_layout": "DC, then per rotor (sin, cos) for 64 blade-pass orders "
            "(even shaft orders 2–128); nominal width is identical for all rigs",
            "mic_feature_names": list(mic_names),
            "geometry_source": geometry_source,
            "gp_inputs": [*mic_names, *(f"rotor{i}_rps" for i in range(n_rot))],
            "epoch": "one full-batch Adam step per supported task on its observed training rows",
            "train_loss": "-ExactMarginalLogLikelihood per coefficient observation (train-standardised)",
            "val_loss": "-joint conditional predictive log density per observed held-out coefficient "
            "(train standardisation, likelihood noise included), restricted to identifiable "
            "validation coefficients of training-supported tasks",
            "standardisation": {
                "x_mean": self.x_mean,
                "x_std": self.x_std,
                "y_mean": self.y_mean,
                "y_std": self.y_std,
            },
            "observability": {
                "carrier_gate": "samplewise smoothstep of (8000-f)/100, clipped to [0,1]",
                "rank_rule": "Hann-weighted gated design; discard singular values at or below "
                "rcond times the largest. Both columns of a pair need squared projection onto "
                "the discarded subspace <= rcond^2, as do both fundamental columns for alignment.",
                "deployment_rule": "train-only support (at least one observed frame); "
                "no GP for unsupported tasks, which render at exactly zero",
                "train_supported_task_mask": supported,
                "train_observed_frame_counts_per_task": train_mask.sum(axis=0),
                "val_identifiable_frame_counts_per_task": va["masks"].sum(axis=0),
                "val_scored_frame_counts_per_task": val_mask.sum(axis=0),
            },
            "extraction": {
                "train_rank_min": min(tr["ranks"]),
                "val_rank_min": min(va["ranks"]),
                "rank_note": "ranks count retained singular directions, not identifiable tasks",
                "train_residual_energy_fraction": G._quantiles(tr["residual_energy_fraction"]),
                "val_residual_energy_fraction": G._quantiles(va["residual_energy_fraction"]),
                "train_wall_seconds": train_extract_s,
                "val_wall_seconds": val_extract_s,
                "sha256": self.extraction_sha256,
            },
            "validation_targets": {
                "frames": va["frames"],
                "observed_cells": self.val_observed,
                "excluded_cells": dropped,
                "excluded_fraction": dropped / nominal_val_cells,
                "excluded_not_identifiable_cells": int((~va["masks"]).sum()) * n_mics,
                "excluded_never_train_observed_cells": int((va["masks"] & ~supported).sum())
                * n_mics,
            },
            "broadband": {"rps_grid": self.bb_rps_grid, "sigma_per_mic": self.bb_sigma},
            "init_wall_seconds": time.monotonic() - started,
        }
        self.work.mkdir(parents=True, exist_ok=True)
        (self.work / "gp_fit.json").write_text(
            json.dumps(_jsonable(self.report), indent=2, allow_nan=False, sort_keys=True) + "\n"
        )

    def train_epoch(self, epoch: int) -> None:
        with gpytorch.settings.max_cholesky_size(EXACT):
            for c in self._chunks:
                c.train_mode()
                c.opt.zero_grad(set_to_none=True)
                loss = -c.mll(c.model(c.tx), c.ty).sum()
                loss.backward()
                c.opt.step()
        self.epoch = int(epoch)

    def loss(self, split: str) -> float:
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(EXACT):
            if split == "train":
                total = 0.0
                for c in self._chunks:
                    c.train_mode()
                    total -= c.ty.shape[-1] * float(c.mll(c.model(c.tx), c.ty).sum())
                return total / self.train_observed
            if split == "val":
                return -sum(float(c.log_prob()) for c in self._val_chunks) / self.val_observed
        raise ValueError(f"unknown split {split!r}")

    def predict_coeffs(self, rotor_rps: np.ndarray) -> np.ndarray:
        """Finite posterior-mean coefficients, with unsupported task slots exactly zero."""
        x = np.column_stack(
            (self.mic_positions, np.broadcast_to(rotor_rps, (self.n_mics, self.n_rotors)))
        )
        xs = torch.as_tensor((x - self.x_mean) / self.x_std, device=self.device)
        out = np.zeros((self.n_mics, self.n_tasks))
        with (
            torch.no_grad(),
            gpytorch.settings.max_cholesky_size(EXACT),
            gpytorch.settings.skip_posterior_variances(True),
        ):
            for c in self._chunks:
                c.model.eval()
                mean = c.model(xs.expand(c.tasks.size, -1, -1)).mean.cpu().numpy().T
                out[:, c.tasks] = mean * self.y_std[c.tasks] + self.y_mean[c.tasks]
        if not np.isfinite(out).all():
            raise RuntimeError("GP posterior mean contains non-finite coefficients")
        return out

    def broadband_sigma(self, mean_rps: float) -> np.ndarray:
        return np.array([np.interp(mean_rps, self.bb_rps_grid, row) for row in self.bb_sigma])

    def render(self, rps: np.ndarray, seed: int) -> np.ndarray:
        return G.render_lee(
            self,
            rps,
            sr=SR,
            rng=np.random.default_rng(seed),
            colored=True,
            carrier_band=CARRIER_BAND,
            supported_orders=self.supported_orders,
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        state = {
            "schema": SCHEMA,
            "epoch": self.epoch,
            "extraction_sha256": self.extraction_sha256,
            "gp_states": [c.model.state_dict() for c in self._chunks],
            "adam_states": [c.opt.state_dict() for c in self._chunks],
        }
        tmp = path.with_name(path.name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)

    def restore(self, path: Path) -> None:
        # Model/Adam load_state_dict copy onto the live device; Adam's step stays on CPU.
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        if state["schema"] != SCHEMA or state["extraction_sha256"] != self.extraction_sha256:
            raise ValueError(f"{path}: checkpoint does not belong to this extraction")
        if len(state["gp_states"]) != len(self._chunks):
            raise ValueError(f"{path}: task chunking differs")
        for c, gp, adam in zip(self._chunks, state["gp_states"], state["adam_states"], strict=True):
            c.model.load_state_dict(gp)  # also clears gpytorch's cached prediction strategy
            c.opt.load_state_dict(adam)
            c.train_mode()
        self.epoch = int(state["epoch"])
