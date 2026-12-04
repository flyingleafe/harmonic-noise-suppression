"""Train-only acoustic conditioning for the shared EONE-RPS source bank.

Doerfler, Kuntz & Zimmer, *Gradient-Based Learning of Parametric Engine Sound
Representations for Real-Time Resynthesis and Tuning on Embedded Systems*
(AES Automotive Audio 2026, paper 27; arXiv:2606.21521), Sec. II-B1 and II-D:
a frame projection and bidirectional GRU encode a VQT sequence; mean pooling
and a bottleneck MLP give a 32-D timbre code. Four linear heads with Softplus
decode separate RPM and torque curves for harmonics and noise. The original
uses these heads in corpus pretraining; for a target engine, it initializes a
bank from averaged decoded curves and directly fits that bank instead.

Here the encoder and decoder stay trainable together. A single code pools
all frames of the 16 non-overlapping training clips of an airframe, without
joining their sequences in the GRU. The decoder produces the 40-knot RPM bank
only (torque is fixed to one), as in the prior EONE-RPS source adaptation. Its
input is just z, not a rig ID, measured speed, or microphone geometry.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SAMPLE_RATE = 16_000
CLIP_SAMPLES = 64_000
VQT_HOP = 256
VQT_BINS = 192
_VQT_BINS_PER_OCTAVE = 24
_VQT_FMIN = 30.0
_VQT_GAMMA = 4.0
_LOG_POWER_FLOOR = 1e-10

Z_DIM = 32
N_ROTORS = 4
N_ORDERS = 128
N_BANDS = 64
N_KNOTS = 40
N_COMPONENTS = N_ORDERS + N_BANDS
_CURVE_RANK = 8
_REFERENCE_RMS = 0.1  # Shared nominal initialization, -20 dBFS; not measured from any rig.
_RELATIVE_CURVE_FLOOR = 1e-7  # Keeps saturated outputs positive, at -160 dBFS in PCM units.


def training_features(audio: np.ndarray) -> torch.Tensor:
    """Map normalized 16-kHz PCM [clips, mics, 64000] to CPU float32 [clips, 251, 192].

    Fixed Hann VQT, with zero tuning shift, a 4 Hz additive bandwidth term,
    and 24 bins/octave from 30 Hz to about 7.5 kHz. Its centered 256-sample
    hop is 16 ms at 16 kHz (the paper's parenthetical 64 ms is inconsistent).
    The VQT settings, log scaling and 4 s pieces are choices for this
    adaptation, not a recovery of the authors' exact front end.

    Average squared magnitudes over microphones *before* the natural log,
    so out-of-phase channels do not cancel. Use a fixed power floor and no
    clip/rig normalization: multiplying the PCM by g shifts log-power by
    2*log(g) above the floor. Compute once per rig from its training split.
    """
    import librosa

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 3 or audio.shape[-1] != CLIP_SAMPLES or min(audio.shape[:2]) < 1:
        raise ValueError(f"expected nonempty [clips, mics, {CLIP_SAMPLES}] PCM, got {audio.shape}")
    coeff = librosa.vqt(
        audio,
        sr=SAMPLE_RATE,
        hop_length=VQT_HOP,
        fmin=_VQT_FMIN,
        n_bins=VQT_BINS,
        bins_per_octave=_VQT_BINS_PER_OCTAVE,
        gamma=_VQT_GAMMA,
        tuning=0.0,
        scale=False,
    )
    power = librosa.util.abs2(coeff).mean(axis=1)
    np.maximum(power, _LOG_POWER_FLOOR, out=power)
    np.log(power, out=power)
    return torch.from_numpy(np.ascontiguousarray(power.swapaxes(-2, -1)))


def _decoder_layers() -> tuple[nn.Linear, nn.Linear]:
    projection = nn.Linear(Z_DIM, N_ROTORS * _CURVE_RANK, bias=False)
    head = nn.Linear(_CURVE_RANK, N_COMPONENTS * N_KNOTS)
    with torch.no_grad():
        # Small initial profile differences, but an active path to z even
        # on the first step. One basis vector starts as a common gain shift.
        nn.init.normal_(head.weight, std=0.1)
        head.weight[:, 0].fill_(1.0)
        # Ignoring the alias gate, split nominal power equally between the
        # unit-peak cosine carriers and unit-RMS noise carriers at z = 0.
        bias = head.bias.view(N_COMPONENTS, N_KNOTS)
        bias[:N_ORDERS].fill_(math.log(math.expm1(1.0 / math.sqrt(N_ROTORS * N_ORDERS))))
        bias[N_ORDERS:].fill_(math.log(math.expm1(1.0 / math.sqrt(2.0 * N_ROTORS * N_BANDS))))
    return projection, head


def _decode_curves(z: torch.Tensor, projection: nn.Linear, head: nn.Linear) -> torch.Tensor:
    mix = projection(z).view(N_ROTORS, _CURVE_RANK)
    raw = head(mix).view(N_ROTORS, N_COMPONENTS, N_KNOTS)
    return (F.softplus(raw) + _RELATIVE_CURVE_FLOOR) * _REFERENCE_RMS


class CurveDecoder(nn.Module):
    """Shared low-rank EONE decoder without any encoder parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.rotor_projection, self.curve_head = _decoder_layers()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode [32] to positive PCM gains [4, 192, 40] in canonical rotor order."""
        return _decode_curves(z, self.rotor_projection, self.curve_head)


class TimbreNet(nn.Module):
    """88,592 shared weights and biases; no trainable recording-specific state.

    The rotor-specific linear projection gives each canonical slot eight
    coefficients from z. The four slots share one eight-vector basis on the
    full component-by-knot grid (plus a common learned bias). This ties the
    possible profiles across rotors, but does not pool adjacent orders or
    knots: even one basis vector can vary on the finest grid. A dense 32-D
    head for the 30,720 outputs would alone have over one million parameters.
    """

    def __init__(self) -> None:
        super().__init__()
        self.frame_projection = nn.Linear(VQT_BINS, 32)
        self.context = nn.GRU(32, 24, batch_first=True, bidirectional=True)
        self.bottleneck = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, Z_DIM))
        self.rotor_projection, self.curve_head = _decoder_layers()

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """Encode [clips, frames, 192] into a single differentiable [32] code."""
        # A fixed log-power offset/scale keeps the GRU inputs near unit scale
        # without subtracting out the absolute level of any example.
        x = (features - math.log(1e-4)).mul_(0.125)
        context, _ = self.context(F.silu(self.frame_projection(x)))
        return self.bottleneck(context.mean(dim=(0, 1)))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode [32] into positive linear PCM gains [4, 192, 40].

        Rows are RF, LF, LB, RB, with shaft orders 1..128 followed by the 64
        ERB bands in increasing frequency. No reference audio or extra gain
        is needed to decode sampled or interpolated codes.
        """
        return _decode_curves(z, self.rotor_projection, self.curve_head)
