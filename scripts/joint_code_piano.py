"""Pooled native DDSP-Piano (Renault, Mignot & Roebel, JAES 2023).

Use the x86 ``PIANO_RUNTIME/venv/bin/python`` staged by ``scripts/stcmp.sh``
(TF/Keras 2.14.1/2.14, DDSP 3.7.0, pinned DDSP-Piano). Set ``PYTHONPATH``
to the project's ``src`` and ``HNS_PIANO_UPSTREAM`` to ``PIANO_UPSTREAM``;
GPU workers need ``piano_cuda`` (CUDA 11.8, cuDNN 8.9, XLA libdevice).
No PyTorch, W&B or project data-loader imports are needed in this runtime.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from experiments.generator_paper.piano_baseline import (
    _FRAME_RATE,
    _GIN_LOCK,
    _HOP,
    _SR,
    _VELOCITY,
    DDSP_VERSION,
    UPSTREAM_COMMIT,
    _conditioning,
    _device,
    _native,
)

_VOICES = 4
_Z_DIM = 16
_SAMPLES = 4 * _SR
_FRAMES = _SAMPLES // _HOP
_TF_VERSIONS = {"2.14.0", "2.14.1"}  # verified NVIDIA ARM container and x86 worker runtimes
_LR = 1e-4
_LR_DECAY_STEPS = 10_000
_LR_DECAY_RATE = 0.98
_CLIP_NORM = 3.0
_TRAIN_ORDER, _TRAIN_NOISE, _EVAL_NOISE = 0, 1, 2
_SCHEMA = "joint-code-ddsp-piano/1"
_MEMBERS = ("piano.index", "piano.data-00000-of-00001")
_METADATA = "metadata.json"


def _control(rig: str, rps: np.ndarray) -> np.ndarray:
    controls = _conditioning(rps, _VOICES)
    if rig == "d3set":
        # D3's raw staged tracks are RF, LB, LF, RB; this is indexing only.
        controls = controls[:, [0, 2, 1, 3], :]
    return controls[None, ...]


def _model(native):
    gin = native.gin
    with _GIN_LOCK:
        gin.clear_config()
        try:
            gin.parse_config_file(str(native.config))
            gin.bind_parameter("%n_synths", _VOICES)
            gin.bind_parameter("%n_instruments", 1)  # One shared native reverb IR.
            # Supply only z plus shared tuning features; do not instantiate the
            # upstream encoder's per-environment inharmonicity/detune tables.
            gin.bind_parameter("piano_model.PianoModel.z_encoder", None)
            return native.models.get_model()
        finally:
            gin.clear_config()


class Fit:
    def __init__(self, train: dict, val: dict, device: str, seed: int, work: Path) -> None:
        if not train or set(train) != set(val):
            raise ValueError("Piano requires matching nonempty train and val rig sets")
        self._rigs = sorted(train)
        self._rows = {rig: i for i, rig in enumerate(self._rigs)}
        self._seed = int(seed)
        self._work = Path(work)
        self._work.mkdir(parents=True, exist_ok=True)
        native = _native(None)
        self._tf = tf = native.tf
        if tf.__version__ not in _TF_VERSIONS:
            raise RuntimeError(f"Piano requires the pinned TF 2.14 runtime, found {tf.__version__}")
        self._device = _device(tf, device)
        tf.keras.utils.set_random_seed(self._seed)

        with tf.device(self._device):
            self._data = {
                split: {rig: self._prepare(rig, splits[rig]) for rig in self._rigs}
                for split, splits in (("train", train), ("val", val))
            }
            counts = {len(pieces) for pieces in self._data["train"].values()}
            if len(counts) != 1:
                raise ValueError("Piano requires equal train clip counts to weight rigs equally")
            self._clips = counts.pop()
            self._model = model = _model(native)
            self._z = tf.Variable(
                tf.random.uniform((len(self._rigs), _Z_DIM), -0.05, 0.05), name="rig_codes"
            )
            self._detuning = tf.Variable(0.0, name="shared_detuning")
            self._noise = rng = tf.random.Generator.from_seed(0, alg="philox")
            frequency_filter = native.ddsp.core.frequency_filter
            noise = model.processor_group.noise
            upsampling, window = noise.upsampling, noise.window_size

            def seeded_signal(magnitudes):
                # The native DynamicSizeFilteredNoise, with only its white
                # source changed to an isolated stream (four draws per render).
                batch, frames, _ = magnitudes.shape
                white = rng.uniform((batch, upsampling * frames), minval=-1.0, maxval=1.0)
                return frequency_filter(white, magnitudes, window_size=window)

            noise.get_signal = seeded_signal
            self._spectral, self._reverb_reg = model.loss_objs
            # Build before tracing/reading checkpoints. Native Parallelizer
            # remembers the batch axis (one clip, never the microphone axis).
            self._synthesize(
                tf.constant([[[[45.0, _VELOCITY]] * _VOICES]], tf.float32),
                tf.constant(0, tf.int32),
                tf.constant(0, tf.int64),
            )
            self._parameters = (*model.trainable_variables, self._detuning, self._z)
            schedule = tf.keras.optimizers.schedules.ExponentialDecay(
                _LR, _LR_DECAY_STEPS, _LR_DECAY_RATE
            )
            self._optimizer = tf.keras.optimizers.Adam(schedule)
            self._optimizer.build(self._parameters)
            self._checkpoint = tf.train.Checkpoint(
                model=model, rig_codes=self._z, shared_detuning=self._detuning
            )

        loss_signature = [
            tf.TensorSpec((1, _FRAMES, _VOICES, 2), tf.float32),
            tf.TensorSpec((None, _SAMPLES), tf.float32),
            tf.TensorSpec((), tf.int32),
            tf.TensorSpec((), tf.int64),
        ]
        self._train_graph = tf.function(self._step, input_signature=loss_signature)
        self._loss_graph = tf.function(self._objective, input_signature=loss_signature)
        self._render_graph = None
        self._render_frames = None
        self.last_epoch: dict = {}

        n_mics = {rig: int(self._data["train"][rig][0][1].shape[0]) for rig in self._rigs}
        self.config = {
            "upstream_commit": UPSTREAM_COMMIT,
            "tensorflow": tf.__version__,
            "ddsp": DDSP_VERSION,
            "shared_parameter_count": sum(v.shape.num_elements() for v in self._parameters[:-1]),
            "code_parameter_count": len(self._rigs) * _Z_DIM,
            "z_dim": _Z_DIM,
            "rotor_order": "staged; D3 row permutation [0, 2, 1, 3]",
            "controls": "4 sustained unrounded RPS-as-MIDI pitches, first-frame velocity 64/127, zero pedals",
            "sample_rate": _SR,
            "control_rate": _FRAME_RATE,
            "clip_samples": _SAMPLES,
            "shared_tuning": "native inharmonicity modifiers and one scalar detuning; native fixed tuning bases",
            "shared_reverb": "one native 24000-sample IR, no rig or microphone indexing",
            "optimizer": {
                "type": "TensorFlow Adam",
                "schedule": "joint throughout, exponential decay per update",
                "initial_lr": _LR,
                "lr_decay_steps": _LR_DECAY_STEPS,
                "lr_decay_rate": _LR_DECAY_RATE,
                "grad_clip_norm": _CLIP_NORM,
            },
            "clip_batch_size": 1,
            "updates_per_epoch": len(self._rigs) * self._clips,
            "loss": {
                "fft_sizes": list(self._spectral.fft_sizes),
                "magnitude_l1_weight": self._spectral.mag_weight,
                "log_magnitude_l1_weight": self._spectral.logmag_weight,
                "reverb_ir_l1_weight": self._reverb_reg.weight,
                "inharmonicity_modifier_l1_weight": 0.1,
                "reduction": "mean of every mic's spectral loss, shared regularizers once per clip",
            },
            "compute_proxy": {
                "partial_samples_per_forward": _VOICES * 2 * 96 * _SAMPLES,
                "native_synth_forwards_per_update": 1,
                "target_mics_per_update_by_rig": n_mics,
                "reason_no_exact_flops": "fused GRUs, FFTs and control-flow gradients in TensorFlow",
            },
        }

    def _prepare(self, rig, split):
        tf = self._tf
        audio, rps = np.asarray(split["audio"]), np.asarray(split["rps"])
        if (
            int(split["sample_rate"]) != _SR
            or audio.ndim != 3
            or min(audio.shape[:2]) < 1
            or audio.shape[2] != _SAMPLES
            or rps.shape != (len(audio), _VOICES, _SAMPLES)
        ):
            raise ValueError(
                f"{rig}: expected nonempty 4s, 16 kHz audio and four aligned RPS tracks"
            )
        if not np.isfinite(audio).all():
            raise ValueError(f"{rig}: target audio must be finite")
        return [
            (
                tf.convert_to_tensor(_control(rig, r), tf.float32),
                tf.convert_to_tensor(a, tf.float32),
            )
            for a, r in zip(audio, rps, strict=True)
        ]

    def _synthesize(self, conditioning, row, seed):
        tf = self._tf
        frames = conditioning.shape[1]
        self._noise.reset_from_seed(seed)
        code = tf.gather(self._z, row)
        return self._model(
            {
                "conditioning": conditioning,
                "pedal": tf.zeros((1, frames, 4), tf.float32),
                "z": tf.broadcast_to(code, (1, frames, _Z_DIM)),
                # A constant feature activates the native trainable bass
                # modifier with a shared value; it does not encode the rig.
                "global_inharm": tf.ones((1, frames, 1), tf.float32),
                "global_detuning": tf.broadcast_to(self._detuning, (1, frames, 1)),
                "piano_model": tf.zeros((1, 1), tf.int32),  # Same IR for all rigs.
            },
            training=False,
        )

    def _objective(self, conditioning, targets, row, seed):
        outputs = self._synthesize(conditioning, row, seed)
        # Native SpectralLoss analyzes [mic,time] vs [1,time]. Its nonlinear
        # magnitude/log-magnitude L1 errors broadcast per mic *before* its mean
        # reduction. With common support this equals averaging separate mic
        # losses, but computes the synthesis STFT only once at each resolution.
        spectral = self._spectral({"audio": targets, "audio_synth": outputs["audio_synth"]})
        reverb = self._reverb_reg(outputs)
        return spectral + reverb + self._tf.add_n(self._model.losses)

    def _step(self, conditioning, targets, row, seed):
        tf = self._tf
        with tf.GradientTape() as tape:
            loss = tf.debugging.check_numerics(
                self._objective(conditioning, targets, row, seed), "Piano objective"
            )
        gradients = tape.gradient(loss, self._parameters)
        disconnected = [
            v.name for v, g in zip(self._parameters, gradients, strict=True) if g is None
        ]
        if disconnected:
            raise RuntimeError(f"Piano trainable variables disconnected from loss: {disconnected}")
        clipped, norm = tf.clip_by_global_norm(gradients, _CLIP_NORM)
        with tf.control_dependencies([tf.debugging.check_numerics(norm, "Piano gradient norm")]):
            self._optimizer.apply_gradients(zip(clipped, self._parameters, strict=True))
        return loss

    def _noise_seed(self, *labels: int) -> int:
        return int(
            np.random.SeedSequence([self._seed, *labels]).generate_state(1, dtype=np.uint64)[0]
        )

    def train_epoch(self, epoch: int) -> None:
        tf = self._tf
        epoch = int(epoch)
        started = perf_counter()
        pieces = self._data["train"]
        rng = np.random.default_rng([self._seed, _TRAIN_ORDER, epoch])
        orders = {rig: rng.permutation(self._clips) for rig in self._rigs}
        total = 0.0
        with tf.device(self._device):
            for k in range(self._clips):
                for row_index in rng.permutation(len(self._rigs)):
                    row = int(row_index)
                    rig = self._rigs[row]
                    i = int(orders[rig][k])
                    seed = self._noise_seed(_TRAIN_NOISE, epoch, row, i)
                    args = (*pieces[rig][i], tf.constant(row, tf.int32), self._seed_tensor(seed))
                    total += float(self._train_graph(*args).numpy())
        updates = self.config["updates_per_epoch"]
        self.last_epoch = {
            "epoch": epoch,
            "seconds": perf_counter() - started,
            "updates": updates,
            "mean_update_loss": total / updates,
        }

    def _seed_tensor(self, seed):
        # The runner may use a uint64 seed; preserve all bits in TF's int64 key.
        return self._tf.constant(
            np.uint64(int(seed) & ((1 << 64) - 1)).view(np.int64), self._tf.int64
        )

    def loss(self, rig: str, split: str) -> float:
        tf = self._tf
        row = self._rows[rig]
        with tf.device(self._device):
            row_t = tf.constant(row, tf.int32)
            pieces = self._data[split][rig]
            stream = int(split == "val")
            values = []
            for i, piece in enumerate(pieces):
                seed = self._seed_tensor(self._noise_seed(_EVAL_NOISE, stream, row, i))
                values.append(float(self._loss_graph(*piece, row_t, seed).numpy()))
        if not all(map(math.isfinite, values)):
            raise FloatingPointError(f"Nonfinite DDSP-Piano loss for {rig}/{split}")
        return math.fsum(values) / len(values)

    def _inference_graph(self, frames):
        tf = self._tf
        model = self._model
        additive, reverb = model.processor_group.additive, model.reverb_model

        @tf.function(
            input_signature=[
                tf.TensorSpec((1, frames, _VOICES, 2), tf.float32),
                tf.TensorSpec((), tf.int32),
                tf.TensorSpec((), tf.int64),
            ]
        )
        def inference(conditioning, row, seed):
            return self._synthesize(conditioning, row, seed)["audio_synth"]

        # These native switches are Python constants captured while tracing:
        # the concrete render uses angular cumsum + the IR decay mask, and
        # the separate loss/update graphs always use the native training modes.
        additive.inference = reverb.inference = True
        try:
            return inference.get_concrete_function()
        finally:
            additive.inference = reverb.inference = False

    def render(self, rig: str, rps: np.ndarray, seed: int) -> np.ndarray:
        tf = self._tf
        control = _control(rig, rps)
        frames = control.shape[1]
        with tf.device(self._device):
            if self._render_frames != frames:
                self._render_graph = self._inference_graph(frames)
                self._render_frames = frames
            assert self._render_graph is not None
            audio = self._render_graph(
                tf.convert_to_tensor(control),
                tf.constant(self._rows[rig], tf.int32),
                self._seed_tensor(seed),
            )[:, : rps.shape[1]].numpy()
        if audio.shape != (1, rps.shape[1]) or not np.isfinite(audio).all():
            raise FloatingPointError(f"Invalid DDSP-Piano audio for {rig}: {audio.shape}")
        return audio

    def codes(self) -> dict[str, list[float]]:
        return dict(zip(self._rigs, self._z.numpy().tolist(), strict=True))

    def _metadata(self):
        return {"schema": _SCHEMA, "upstream": UPSTREAM_COMMIT, "rig_order": self._rigs}

    def save(self, path: Path) -> None:
        """Archive the native inference weights and lookup; no optimizer or RNG state."""
        with (
            TemporaryDirectory(dir=self._work) as temp,
            ZipFile(path, "w", ZIP_DEFLATED) as archive,
        ):
            root = Path(temp)
            self._checkpoint.write(str(root / "piano"))
            archive.writestr(_METADATA, json.dumps(self._metadata()))
            for member in _MEMBERS:
                archive.write(root / member, member)

    def restore(self, path: Path) -> None:
        with TemporaryDirectory(dir=self._work) as temp, ZipFile(path) as archive:
            if sorted(archive.namelist()) != sorted((*_MEMBERS, _METADATA)):
                raise ValueError(f"Unexpected native Piano checkpoint files in {path}")
            if json.loads(archive.read(_METADATA)) != self._metadata():
                raise ValueError(f"Piano checkpoint does not match this model/rig order: {path}")
            archive.extractall(temp, members=_MEMBERS)
            # Native Trackable matches variable object paths, checks shapes on
            # assignment, and rejects both missing and extra checkpoint state.
            self._checkpoint.read(str(Path(temp) / "piano")).assert_consumed()
