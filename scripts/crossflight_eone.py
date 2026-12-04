"""Cross-flight EONE-RPS curve-bank adapter (``Fit`` for ``scripts/crossflight_fit.py``).

Wraps the generator-paper EONE adaptation
(:mod:`experiments.generator_paper.eone_baseline`: curve bank, control
projection, synthesis, MRSTFT + harmonic + curvature objective, CPU renderer)
for adaptive, open-ended fitting driven epoch by epoch by the parent. The
parent owns logging, checkpoint policy, early stopping, the compute cap and
scoring; this module only trains, evaluates, renders and (de)serialises.

Data contract (per split dict): ``audio`` float32 ``[N, M, T]``, ``rps``
float32 ``[N, 4, T]``, ``start_s``, ``recording``, ``sample_rate`` = 16000;
every clip is exactly one ``piece_s`` = 4 s piece (``T`` = 64000).

Fitting, exactly:

* Settings: :class:`EoneSettings` defaults except ``rpm_max``, which is the
  smallest multiple of 1000 RPM covering ``60 * max(train RPS)`` but never
  below the default 10000 (MD2 keeps 10000; faster rigs keep knot coverage
  instead of end-knot clamping). Derived from the train split only.
* Initialisation (train only): ``s_m`` = per-microphone RMS over all train
  clips; flat curves, half of each microphone's power to the harmonics and
  half to the noise bands, as :func:`fit_eone`.
* ``train_epoch(epoch)``: exactly one shuffled traversal of the train clips,
  batch = one 4-s clip with all microphones jointly, one AdamW step per clip
  (``weight_decay`` 0, betas 0.9/0.999, eps 1e-8). Permutation and the
  per-step random draws (``phi0``, loop phases, offsets) come from a device
  generator seeded ``SeedSequence([seed, 1, epoch])``.
* LR strategy (replaces the fixed 50-epoch one-cycle of :func:`fit_eone`,
  whose schedule is tied to a planned length and would leave the LR near its
  peak whenever early stopping ends a long run before the planned end):
  linear warm-up over the first epoch's steps from ``max_lr / 25`` (0.0004,
  the one-cycle start) to ``max_lr`` (0.01), then ``ReduceLROnPlateau`` on
  the deterministic fixed-draw TRAIN objective after every epoch: factor 0.5,
  patience 5 epochs, relative threshold 1e-3, floor ``max_lr / 100``. The
  schedule needs no planned epoch count, is train-only, and anneals as long
  as the parent keeps calling ``train_epoch``.
* ``loss(split)``: no-grad mean of the native total objective over ALL clips
  of ``split`` with fixed draws, clip ``i`` seeded
  ``SeedSequence([2, split_code, i])`` (train 0, val 1; independent of the
  fit seed, so values compare across epochs and seeds). It mutates neither
  the parameters, the optimiser, nor any training random stream; values are
  cached per parameter state, so the plateau scheduler's train evaluation
  and the parent's ``loss("train")`` after the same epoch cost one pass.
* ``render(rps, seed)``: :func:`render_eone` (CPU) with the current curves
  ``s_m * softplus(theta)`` and ``numpy.default_rng(seed)``; no target.
* ``save``/``restore``: parameters, train scale, optimiser and scheduler
  state, step count (atomic write; restore refuses other settings/data).

Compute per epoch (16 train clips, M microphones): 16 forward+backward
passes, each a 4-s synthesis of ``4 x (128 + 64)`` components for M mics,
an 11-scale MRSTFT (32768..32) and a 65536-point harmonic STFT, plus one
16-clip forward pass for the plateau signal (shared with ``loss("train")``).
Constructor work that only the val split needs (its controls and harmonic
targets) runs under ``charge_as("preprocess_val")`` of
``scripts/crossflight_compute.py``; everything else falls in that meter's
default buckets.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from crossflight_compute import charge_as

from experiments.generator_paper import eone_baseline as E

SCHEMA = "crossflight-eone/1"
N_ROTORS = 4
WARMUP_START_DIV = 25.0
PLATEAU = {"factor": 0.5, "patience": 5, "threshold": 1e-3, "min_lr_div": 100.0}
_SPLIT_CODE = {"train": 0, "val": 1}


def _check_split(name: str, data: dict[str, np.ndarray], n_samples: int) -> tuple[int, int]:
    audio, rps = np.asarray(data["audio"]), np.asarray(data["rps"])
    if int(data["sample_rate"]) != 16000:
        raise ValueError(f"{name}: sample_rate {int(data['sample_rate'])} is not 16000")
    if audio.ndim != 3 or rps.ndim != 3:
        raise ValueError(f"{name}: audio {audio.shape} / rps {rps.shape} must be [N, M|4, T]")
    n, m, t = audio.shape
    if n < 1 or rps.shape != (n, N_ROTORS, t):
        raise ValueError(f"{name}: rps {rps.shape} does not match audio {audio.shape}")
    if t != n_samples:
        raise ValueError(f"{name}: clips have {t} samples, EONE pieces have {n_samples}")
    if not np.isfinite(audio).all():
        raise ValueError(f"{name}: non-finite audio")
    if not (np.isfinite(rps).all() and (rps >= 0).all()):
        raise ValueError(f"{name}: non-finite or negative RPS")
    return n, m


class Fit:
    """One EONE-RPS curve bank fitted on ``train`` and scored on ``train``/``val``."""

    def __init__(
        self,
        train: dict[str, np.ndarray],
        val: dict[str, np.ndarray],
        rig: str,
        device: str,
        seed: int,
        work: Path,
    ) -> None:
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
        base = E.EoneSettings()
        n_tr, n_mics = _check_split("train", train, base.piece_samples)
        _, n_mics_val = _check_split("val", val, base.piece_samples)
        if n_mics_val != n_mics:
            raise ValueError(f"val has {n_mics_val} microphones, train {n_mics}")
        max_rpm = 60.0 * float(np.max(train["rps"]))
        rpm_max = max(base.rpm_max, 1000.0 * math.ceil(max_rpm / 1000.0))
        self.cfg = cfg = E.EoneSettings(rpm_max=rpm_max)
        self.rig, self.seed, self.work = rig, int(seed), Path(work)
        self.dev, self.n_mics = dev, n_mics
        self.st = E._statics(cfg, dev)
        self.pieces = {"train": self._pieces(train)}
        with charge_as("preprocess_val"):
            self.pieces["val"] = self._pieces(val)

        audio = np.asarray(train["audio"], dtype=np.float64)
        rms = np.sqrt(np.mean(audio**2, axis=(0, 2)))
        if not np.all(rms > 0):
            raise ValueError(f"silent train microphone(s): {np.flatnonzero(~(rms > 0)).tolist()}")
        self.scale = torch.as_tensor(rms, dtype=torch.float32, device=dev)
        n_h, n_b = cfg.n_orders, cfg.n_bands
        raw0 = torch.empty(n_mics, N_ROTORS, n_h + n_b, cfg.n_knots, dtype=torch.float32)
        raw0[:, :, :n_h] = E._softplus_inv(1.0 / math.sqrt(N_ROTORS * n_h))
        raw0[:, :, n_h:] = E._softplus_inv(1.0 / math.sqrt(2.0 * N_ROTORS * n_b))
        self.raw = torch.nn.Parameter(raw0.to(dev))

        self.n_warmup = n_tr
        self.opt = torch.optim.AdamW(
            [self.raw], lr=cfg.max_lr / WARMUP_START_DIV, weight_decay=cfg.weight_decay
        )
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt,
            mode="min",
            factor=PLATEAU["factor"],
            patience=int(PLATEAU["patience"]),
            threshold=PLATEAU["threshold"],
            threshold_mode="rel",
            min_lr=cfg.max_lr / PLATEAU["min_lr_div"],
        )
        self.steps = 0
        self._version = 0
        self._loss_cache: dict[tuple[str, int], dict[str, float]] = {}
        #: Mean training-step objective parts and LRs of the latest epoch.
        self.last_epoch: dict[str, Any] = {}

    def _pieces(self, data: dict[str, np.ndarray]) -> list[E._Piece]:
        out = []
        for audio, rps in zip(data["audio"], data["rps"], strict=True):
            r = np.asarray(rps, dtype=np.float64)
            a = torch.as_tensor(np.asarray(audio, dtype=np.float32), device=self.dev)
            out.append(
                E._Piece(
                    audio=a,
                    ctl=E._controls(r, self.cfg, self.dev),
                    harm=E._harm_target(a, r, self.st, self.cfg),
                )
            )
        return out

    def _lr(self) -> float:
        return float(self.opt.param_groups[0]["lr"])

    def train_epoch(self, epoch: int) -> None:
        cfg, pieces = self.cfg, self.pieces["train"]
        gen = torch.Generator(device=self.dev)
        gen.manual_seed(E._seed_int(self.seed, E._TRAIN_DOMAIN, int(epoch)))
        order = torch.randperm(len(pieces), generator=gen, device=self.dev).tolist()
        acc = torch.zeros(len(E._PART_NAMES), dtype=torch.float64, device=self.dev)
        lr_start = None
        for i in order:
            if self.steps < self.n_warmup:
                lo = cfg.max_lr / WARMUP_START_DIV
                frac = self.steps / max(1, self.n_warmup - 1)
                self.opt.param_groups[0]["lr"] = lo + (cfg.max_lr - lo) * frac
            if lr_start is None:
                lr_start = self._lr()
            total, parts = E._objective(self.raw, self.scale, pieces[i], self.st, cfg, gen)
            if not torch.isfinite(total):
                raise RuntimeError(f"non-finite EONE training loss at epoch {epoch}, clip {i}")
            self.opt.zero_grad(set_to_none=True)
            total.backward()
            self.opt.step()
            self.steps += 1
            self._version += 1
            acc += parts.double()
        lr_end = self._lr()
        signal = self.loss("train")
        self.plateau.step(signal)
        self.last_epoch = {
            "epoch": int(epoch),
            "train_step_mean": E._parts(acc / len(pieces)),
            "lr_start": lr_start,
            "lr_end": lr_end,
            "plateau_signal_train": signal,
            "lr_next": self._lr(),
            "steps": self.steps,
        }

    def loss_parts(self, split: str) -> dict[str, float]:
        """Fixed-draw mean native objective parts over every clip of ``split``."""
        key = (split, self._version)
        if key not in self._loss_cache:
            pieces = self.pieces[split]
            acc = torch.zeros(len(E._PART_NAMES), dtype=torch.float64, device=self.dev)
            with torch.no_grad():
                for i, piece in enumerate(pieces):
                    gen = torch.Generator(device=self.dev)
                    gen.manual_seed(E._seed_int(E._EVAL_DOMAIN, _SPLIT_CODE[split], i))
                    _, parts = E._objective(self.raw, self.scale, piece, self.st, self.cfg, gen)
                    acc += parts.double()
            out = E._parts(acc / len(pieces))
            if not all(math.isfinite(v) for v in out.values()):
                raise RuntimeError(f"non-finite EONE {split} objective: {out}")
            self._loss_cache = {k: v for k, v in self._loss_cache.items() if k[1] == self._version}
            self._loss_cache[key] = out
        return dict(self._loss_cache[key])

    def loss(self, split: str) -> float:
        return self.loss_parts(split)["total"]

    def curves(self) -> np.ndarray:
        """``(M, 4, K_h + K_b, P)`` float32 exported positive RPM gain curves."""
        with torch.no_grad():
            c = F.softplus(self.raw.detach()) * self.scale.view(-1, 1, 1, 1)
        return c.cpu().numpy().astype(np.float32)

    def render(self, rps: np.ndarray, seed: int) -> np.ndarray:
        fit = E.EoneFit(settings=self.cfg, curves=self.curves(), report={})
        return E.render_eone(
            fit,
            np.asarray(rps, dtype=np.float64),
            sr=self.cfg.sample_rate,
            rng=np.random.default_rng(int(seed)),
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        payload = {
            "schema": SCHEMA,
            "method_id": E.EONE_METHOD_ID,
            "rig": self.rig,
            "seed": self.seed,
            "settings": asdict(self.cfg),
            "theta": self.raw.detach().cpu().clone(),
            "scale": self.scale.cpu(),
            "curves_rpm": torch.from_numpy(self.curves()),
            "knot_rpm": torch.from_numpy(E.knot_rpm(self.cfg)),
            "optimizer": self.opt.state_dict(),
            "plateau": self.plateau.state_dict(),
            "steps": self.steps,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def restore(self, path: Path) -> None:
        payload = torch.load(Path(path), map_location=self.dev, weights_only=True)
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"{path}: schema {payload.get('schema')!r} is not {SCHEMA!r}")
        if payload["settings"] != asdict(self.cfg):
            raise ValueError(f"{path}: settings differ from this fit's train-derived settings")
        theta = payload["theta"]
        if tuple(theta.shape) != tuple(self.raw.shape):
            raise ValueError(f"{path}: theta {tuple(theta.shape)} != {tuple(self.raw.shape)}")
        if not torch.allclose(payload["scale"], self.scale, rtol=1e-6, atol=0.0):
            raise ValueError(f"{path}: train RMS scale differs; checkpoint is from other data")
        with torch.no_grad():
            self.raw.copy_(theta)
        self.opt.load_state_dict(payload["optimizer"])
        self.plateau.load_state_dict(payload["plateau"])
        self.steps = int(payload["steps"])
        self._version += 1
        self._loss_cache.clear()
