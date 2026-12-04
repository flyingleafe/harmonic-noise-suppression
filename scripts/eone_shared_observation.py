"""Fixed rig observation around the shared EONE source curve bank.

Source curves are linear sample amplitudes, in RF, LF, LB, RB order. Inputs
from staged telemetry and microphone outputs retain their original row order.
Only train audio determines the relative channel EQ; the val audio is used
solely as an objective target. Neither loss nor rendering matches clip RMS.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from crossflight_compute import charge_as
from crossflight_eone import _check_split
from crossflight_geometry import positions, relative_gain_db

from data_processing.noise_model.spectrum import FLIGHT_HOP, FLIGHT_N_FFT
from data_processing.sources.michaels import ROTOR_ORDER
from experiments.generator_paper import eone_baseline as E
from experiments.noise_model.wander import third_octave_edges
from experiments.stochastic_fit.data import Clip, periodogram

N_ROTORS = len(ROTOR_ORDER)


def _channel_eq(train: dict, sr: int, n_mics: int) -> tuple[list[float], list[list[float]]]:
    """NCF's per-window third-octave band power deviations, averaged in dB.

    Use the same periodic-Hann periodogram as the v4 support path, but reduce
    each window immediately rather than retaining all train spectrograms.
    """
    if n_mics == 1:
        return [], [[]]  # mono identity, no analysis needed
    freq = np.fft.rfftfreq(FLIGHT_N_FFT, d=1.0 / sr)
    edges = third_octave_edges()
    cuts = np.searchsorted(freq, edges)
    nonempty = cuts[:-1] < cuts[1:]
    bands = [slice(i, j) for i, j in zip(cuts[:-1][nonempty], cuts[1:][nonempty], strict=True)]
    centres = np.sqrt(edges[:-1][nonempty] * edges[1:][nonempty])
    levels = []
    for audio, rps in zip(train["audio"], train["rps"], strict=True):
        pg = periodogram(Clip("", "train", audio, rps, sr), n_fft=FLIGHT_N_FFT, hop=FLIGHT_HOP)
        band_power = np.stack(
            [pg.power[:, :, band].mean(axis=(1, 2), dtype=np.float64) for band in bands], axis=1
        )
        if not np.all(band_power > 0.0):
            raise ValueError("train channel EQ needs positive power in every retained band")
        db = 10.0 * np.log10(band_power)
        levels.append(db - db.mean(axis=0, keepdims=True))
    return centres.tolist(), np.mean(levels, axis=0).tolist()


class _FixedObservation:
    """Bind portable observation coefficients and native synthesis to a device."""

    def __init__(self, cfg: E.EoneSettings, record: dict[str, Any], device: torch.device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.st = E._statics(cfg, self.device)
        perm = tuple(record["telemetry_to_canonical"])
        self._perm = None if perm == tuple(range(N_ROTORS)) else np.array(perm)
        # Geometry helper/record use [R, M]; native EONE curves use [M, R, K, P].
        gain = 10.0 ** (np.asarray(record["relative_gain_db"]).T / 20.0)
        self._gain = torch.as_tensor(
            gain[:, :, None, None], dtype=torch.float32, device=self.device
        )
        eq = record["eq"]
        self._band_hz = np.asarray(eq["band_hz"], dtype=np.float64)
        self._transfer_db = np.asarray(eq["transfer_db"], dtype=np.float64)
        self._piece_eq = self._eq_gain(cfg.piece_samples)

    def _eq_gain(self, n: int) -> torch.Tensor | None:
        if not self._band_hz.size:
            return None
        freq = np.fft.rfftfreq(n, d=1.0 / self.cfg.sample_rate)
        band = np.log(self._band_hz)
        # Clamp here to include DC without log(0), and hold flat at both edges.
        grid = np.log(np.maximum(freq, self._band_hz[0]))
        db = np.stack([np.interp(grid, band, row) for row in self._transfer_db])
        return torch.as_tensor(10.0 ** (db / 20.0), dtype=torch.float32, device=self.device)

    def canonical_rps(self, rps: np.ndarray) -> np.ndarray:
        if self._perm is None:
            return np.asarray(rps, dtype=np.float64)
        return np.asarray(rps[self._perm], dtype=np.float64)

    def synthesize(self, curves: torch.Tensor, ctl: E._Controls, seed: int) -> torch.Tensor:
        cfg = self.cfg
        shape = (N_ROTORS, cfg.n_components, cfg.n_knots)
        if curves.shape != shape:
            raise ValueError(f"EONE source curves must be {shape}, got {tuple(curves.shape)}")
        amp = self._gain * curves.to(device=self.device, dtype=torch.float32)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        phi0, theta, offsets = E._torch_draws(gen, N_ROTORS, cfg, self.device)
        loops = E._noise_loops(self.st.band_mag, theta, cfg.noise_loop)
        del theta
        audio = E._synthesize(amp, ctl, phi0, loops, offsets, self.st)
        eq = self._piece_eq if ctl.n == cfg.piece_samples else self._eq_gain(ctl.n)
        if eq is None:
            return audio
        return torch.fft.irfft(torch.fft.rfft(audio, dim=-1) * eq, n=ctl.n, dim=-1)

    @torch.no_grad()
    def render(self, curves: torch.Tensor, rps: np.ndarray, seed: int) -> np.ndarray:
        track = np.asarray(rps)
        if track.ndim != 2 or track.shape[0] != N_ROTORS or track.shape[1] < 1:
            raise ValueError(f"rps must be [{N_ROTORS}, T>0], got {track.shape}")
        if not (np.isfinite(track).all() and (track >= 0).all()):
            raise ValueError("rps must be finite and non-negative")
        ctl = E._controls(self.canonical_rps(track), self.cfg, self.device)
        return np.ascontiguousarray(self.synthesize(curves, ctl, seed).cpu().numpy())


def render_record(
    curves: torch.Tensor,
    rps: np.ndarray,
    seed: int,
    cfg: E.EoneSettings,
    geometry_record: dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    """Render from checkpoint geometry/EQ alone, without loading any target split."""
    return _FixedObservation(cfg, geometry_record, device).render(curves, rps, seed)


class RigData:
    """Native train/val pieces and the same fixed renderer used at deployment.

    Each seed is passed directly to a local device generator. Reuse seeds for
    comparable losses or renders on the same device; choose split/clip/epoch
    seed domains in the caller. Backpropagate each clip before constructing the
    next clip's graph: native synthesis retains all its carriers for backward.
    """

    def __init__(
        self,
        rig: str,
        train: dict,
        val: dict,
        cfg: E.EoneSettings,
        device: torch.device,
        *,
        response: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        _, n_mics = _check_split("train", train, cfg.piece_samples)
        self.n_mics = n_mics
        with charge_as("preprocess_val"):
            _, val_mics = _check_split("val", val, cfg.piece_samples)
        if val_mics != n_mics:
            raise ValueError(f"{rig}: train {n_mics} / val {val_mics} mics")
        if cfg.sample_rate != int(train["sample_rate"]):
            raise ValueError(f"{rig}: EONE and staged audio sample rates must match")

        # D3SET geometry and raw telemetry are nominally RF, LB, LF, RB.
        perm = [0, 2, 1, 3] if rig == "d3set" else list(range(N_ROTORS))
        if response:
            mic_xyz, hub_xyz, source = positions(rig)
            if len(mic_xyz) != n_mics:
                raise ValueError(f"{rig}: geometry has {len(mic_xyz)} mics, data have {n_mics}")
            hub_xyz = hub_xyz[perm]
            gain_db = relative_gain_db(mic_xyz, hub_xyz)
            band_hz, transfer_db = _channel_eq(train, cfg.sample_rate, n_mics)
        else:
            mic_xyz, hub_xyz = np.empty((0, 3)), np.empty((0, 3))
            source = "no distance gains or channel EQ; same source at every microphone"
            gain_db = np.zeros((N_ROTORS, n_mics))
            band_hz, transfer_db = [], [[] for _ in range(n_mics)]
        self.geometry_record = {
            "rig": rig,
            "source": source,
            "mic_xyz_m": mic_xyz.tolist(),
            "hub_xyz_m": hub_xyz.tolist(),
            "rotor_order": list(ROTOR_ORDER),
            "telemetry_to_canonical": perm,
            "relative_gain_db": gain_db.tolist(),
            "eq": {
                "source": "train only",
                "method": "zero-phase rFFT, log-frequency dB interpolation, flat end bands"
                if band_hz
                else "identity",
                "band_hz": band_hz,
                "transfer_db": transfer_db,
            },
        }
        self._observation = _FixedObservation(cfg, self.geometry_record, self.device)
        self.pieces = {"train": self._pieces(train)}
        with charge_as("preprocess_val"):
            self.pieces["val"] = self._pieces(val)

    def _pieces(self, data: dict) -> list[E._Piece]:
        out = []
        for audio, rps in zip(data["audio"], data["rps"], strict=True):
            target = torch.as_tensor(audio, dtype=torch.float32, device=self.device)
            track = self._observation.canonical_rps(rps)
            out.append(
                E._Piece(
                    audio=target,
                    ctl=E._controls(track, self.cfg, self.device),
                    harm=E._harm_target(target, track, self._observation.st, self.cfg),
                )
            )
        return out

    def loss(self, curves: torch.Tensor, split: str, clip_index: int, seed: int) -> torch.Tensor:
        """Native MRSTFT, harmonic and source-bank curvature loss for one clip."""
        piece = self.pieces[split][clip_index]
        cfg, st = self.cfg, self._observation.st
        audio = self._observation.synthesize(curves, piece.ctl, seed)
        mr = E._mrstft_terms(audio, piece.audio, st, cfg).mean()
        h = E._harmonic_loss(audio, piece.harm, st, cfg)
        c = E._curvature(curves)
        return mr + cfg.harmonic_weight * h + cfg.curvature_weight * c

    def render(self, curves: torch.Tensor, rps: np.ndarray, seed: int) -> np.ndarray:
        """Render [M, T] from canonical curves and the raw telemetry-order track."""
        return self._observation.render(curves, rps, seed)
