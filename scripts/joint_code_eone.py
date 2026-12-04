"""Pooled EONE-RPS with jointly learned rig codes and no observation model.

Relative to crossflight-eone-shared-z32, the RPM curve decoder, native
synthesis, and loss terms stay the same. The VQT/encoder and latent-only
refinement are replaced by a jointly fitted 32-vector lookup, and rotor-to-mic
gains/EQ are removed. This compares complete fits, not an isolated encoder or
geometry ablation. The input is raw telemetry in staged row order (D3SET rows
1 and 2 are interchanged to match the decoder slots) plus a rig code. No
microphone or recording ID enters the decoder.

Each clip renders once. Every recorded channel contributes its own normalized
MRSTFT and masked harmonic-energy error against that identical prediction;
only the resulting losses are averaged, never the target PCM. Each optimizer
step combines one clip per rig with equal weights before jointly updating the
decoder and codes. Validation selection, held-out scoring and publication
belong to the caller.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from crossflight_eone import _check_split
from eone_shared_timbre import N_ROTORS, Z_DIM, CurveDecoder
from torch import nn

from experiments.generator_paper import eone_baseline as E

_SCHEMA = "joint-code-eone/1"
_LR = 1e-3
_GRAD_CLIP = 5.0
_CODE_STD = 0.01
_D3_SLOT_ORDER = (0, 2, 1, 3)
_SPLIT_INDEX = {"train": 0, "val": 1}


def _canonical_rps(rig: str, rps: np.ndarray) -> np.ndarray:
    return rps[_D3_SLOT_ORDER, :] if rig == "d3set" else rps


class Fit:
    """Train and render the same 4 s native EONE model in smoke and full runs."""

    def __init__(self, train: dict, val: dict, device: str, seed: int, work: Path) -> None:
        self.device = torch.device(device)
        self.seed = seed
        self.rigs = tuple(sorted(train))
        if not self.rigs or train.keys() != val.keys():
            raise ValueError("EONE needs matching nonempty train and validation rig sets")
        max_rpm = 60.0 * max(float(train[r]["rps"].max()) for r in self.rigs)
        self.cfg = E.EoneSettings(rpm_max=max(10_000, 1000 * math.ceil(max_rpm / 1000)))
        self._st = E._statics(self.cfg, self.device)
        self._pieces = {
            split: {r: self._prepare(r, split, data[r]) for r in self.rigs}
            for split, data in (("train", train), ("val", val))
        }
        steps, *other_steps = (len(self._pieces["train"][r]) for r in self.rigs)
        if any(n != steps for n in other_steps):
            raise ValueError("EONE joint updates require the same number of train clips per rig")

        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(E._seed_int(seed, 0)).get_state())
            self.decoder = CurveDecoder().to(self.device)
        rng = torch.Generator().manual_seed(E._seed_int(seed, 1))
        self._codes = nn.ParameterDict(
            {r: nn.Parameter(torch.randn(Z_DIM, generator=rng) * _CODE_STD) for r in self.rigs}
        ).to(self.device)
        self._params = (*self.decoder.parameters(), *self._codes.parameters())
        self._opt = torch.optim.Adam(self._params, lr=_LR)
        self.first_update_grad_norms: dict[str, float] = {}
        n_shared = sum(p.numel() for p in self.decoder.parameters())
        n_codes = len(self.rigs) * Z_DIM
        pieces = [p for r in self.rigs for p in self._pieces["train"][r]]
        self.config = dict(
            n_shared_params=n_shared,
            n_code_params=n_codes,
            n_total_params=n_shared + n_codes,
            code_dim=Z_DIM,
            code_init_std=_CODE_STD,
            rpm_max=self.cfg.rpm_max,
            piece_samples=self.cfg.piece_samples,
            optimizer=dict(name="Adam", lr=_LR, schedule="constant", grad_clip_norm=_GRAD_CLIP),
            update_steps_per_epoch=steps,
            cost_proxy=dict(
                clips_per_epoch=len(pieces),
                generated_pcm_samples_per_epoch=sum(p.ctl.n for p in pieces),
                target_pcm_samples_per_epoch=sum(p.audio.numel() for p in pieces),
                carrier_samples_per_epoch=sum(p.ctl.n_blocks for p in pieces)
                * self.cfg.hop
                * N_ROTORS
                * self.cfg.n_components,
            ),
        )

    def _prepare(self, rig: str, split: str, data: dict) -> list[E._Piece]:
        _check_split(f"{rig}/{split}", data, self.cfg.piece_samples)
        pieces = []
        for pcm, rps in zip(data["audio"], data["rps"], strict=True):
            audio = torch.as_tensor(pcm, dtype=torch.float32, device=self.device)
            track = _canonical_rps(rig, rps)
            pieces.append(
                E._Piece(
                    audio=audio,
                    ctl=E._controls(track, self.cfg, self.device),
                    harm=E._harm_target(audio, track, self._st, self.cfg),
                )
            )
        return pieces

    def _synthesize(self, curves: torch.Tensor, ctl: E._Controls, seed: int) -> torch.Tensor:
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        phi, theta, offsets = E._torch_draws(rng, N_ROTORS, self.cfg, self.device)
        loops = E._noise_loops(self._st.band_mag, theta, self.cfg.noise_loop)
        del theta
        return E._synthesize(curves.unsqueeze(0), ctl, phi, loops, offsets, self._st)

    def _clip_loss(self, curves: torch.Tensor, piece: E._Piece, seed: int) -> torch.Tensor:
        y = self._synthesize(curves, piece.ctl, seed)
        # Broadcast the singleton prediction *after* its STFT rather than
        # computing identical transforms M times. MRSTFT already averages
        # target channels; native harmonic loss normalizes by gen.shape[0]
        # (= 1 here), so divide by the actual number of targets as well.
        mr = E._mrstft_terms(y, piece.audio, self._st, self.cfg).mean()
        harm = E._harmonic_loss(y, piece.harm, self._st, self.cfg) / piece.audio.shape[0]
        return (
            mr + self.cfg.harmonic_weight * harm + self.cfg.curvature_weight * E._curvature(curves)
        )

    def _check_joint_gradients(self) -> None:
        norms = {}
        for prefix, module in (("decoder", self.decoder), ("code", self._codes)):
            for name, p in module.named_parameters(prefix=prefix):
                if p.grad is None:
                    raise RuntimeError(f"No gradient on EONE parameter {name}")
                norm = float(p.grad.norm())
                if not math.isfinite(norm) or norm <= 0:
                    raise RuntimeError(f"Invalid joint EONE gradient norm for {name}: {norm}")
                norms[name] = norm
        self.first_update_grad_norms = norms

    def train_epoch(self, epoch: int) -> None:
        pieces = self._pieces["train"]
        rng = np.random.default_rng([self.seed, E._TRAIN_DOMAIN, epoch])
        perms = [rng.permutation(len(pieces[r])) for r in self.rigs]
        for indices in zip(*perms, strict=True):
            self._opt.zero_grad(set_to_none=True)
            for j, (rig, index) in enumerate(zip(self.rigs, indices, strict=True)):
                curves = self.decoder.decode(self._codes[rig])
                draw = E._seed_int(self.seed, E._TRAIN_DOMAIN, epoch, j, int(index))
                (self._clip_loss(curves, pieces[rig][index], draw) / len(self.rigs)).backward()
            if not self.first_update_grad_norms:
                self._check_joint_gradients()
            torch.nn.utils.clip_grad_norm_(self._params, _GRAD_CLIP, error_if_nonfinite=True)
            self._opt.step()

    @torch.no_grad()
    def loss(self, rig: str, split: str) -> float:
        """Mean native loss across all clips, with fixed draws independent of the fit seed."""
        j = self.rigs.index(rig)
        curves = self.decoder.decode(self._codes[rig])
        losses = [
            self._clip_loss(curves, p, E._seed_int(E._EVAL_DOMAIN, _SPLIT_INDEX[split], j, i))
            for i, p in enumerate(self._pieces[split][rig])
        ]
        return float(torch.stack(losses).mean())

    @torch.no_grad()
    def render(self, rig: str, rps: np.ndarray, seed: int) -> np.ndarray:
        """Render mono [1, T] float32 from raw telemetry and an explicit seed."""
        track = np.asarray(rps)
        if track.ndim != 2 or track.shape[0] != N_ROTORS or track.shape[1] < 1:
            raise ValueError(f"rps must be [{N_ROTORS}, T>0], got {track.shape}")
        if not (np.isfinite(track).all() and (track >= 0).all()):
            raise ValueError("rps must be finite and non-negative")
        ctl = E._controls(_canonical_rps(rig, track), self.cfg, self.device)
        y = self._synthesize(self.decoder.decode(self._codes[rig]), ctl, seed)
        return np.ascontiguousarray(y.cpu().numpy())

    def codes(self) -> dict[str, list[float]]:
        return {r: self._codes[r].detach().tolist() for r in self.rigs}

    def save(self, path: Path) -> None:
        """Write a single inference checkpoint to the exact requested path."""
        torch.save(
            dict(
                schema=_SCHEMA,
                settings=asdict(self.cfg),
                decoder=self.decoder.state_dict(),
                codes=self._codes.state_dict(),
            ),
            path,
        )

    def restore(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["schema"] != _SCHEMA or state["settings"] != asdict(self.cfg):
            raise ValueError("Incompatible joint EONE checkpoint")
        self.decoder.load_state_dict(state["decoder"])
        self._codes.load_state_dict(state["codes"])
