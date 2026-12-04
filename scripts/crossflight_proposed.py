"""Cross-flight campaign adapter: the proposed generator (noise model v4,
flight procedure B) fitted by Adam alone, epoch by epoch, for the parent
``scripts/crossflight_fit.py``.

THE MODEL IS THE NATIVE v4 ONE, REUSED NOT COPIED. The expected periodogram,
the priors and their bounds/capped coordinates, the box, the phase pedestal free
per order and the ``noise-v4-fit/3`` payload are
:mod:`experiments.noise_model.flight_v4` (``FlightV4Model``, ``measure``,
``restart_init``, ``payload``); the front end (16 kHz, 2048/512 periodic Hann,
every 4th frame retained with the exposure correction, 30-7900 Hz band,
32 kHz work rate) is :func:`experiments.noise_model.model.flight_batch`; the
supports, the per-band channel response, the block-wander measurement and the
held amplitude pedestal are ``scripts/november_cruise_fit.py``'s. The render is
:func:`data_processing.noise_model.render.render_noise` on the payload read back
from JSON (what ships is what renders).

WHAT DIFFERS FROM THE PRODUCTION FIT:

* NO L-BFGS. ``fit_flight``'s subset / polish / restart passes are not run.
  One epoch is ONE pass over the retained train frames WITHOUT replacement:
  a fresh permutation per epoch (``default_rng([seed, epoch])``) cut into
  ``ceil(N / MINIBATCH)`` near-equal minibatches of ~8 frames; one Adam step
  each on ``Whittle(minibatch) - log p``. :func:`.model.batch_slice` rescales
  the minibatch's exposure weights to the full pool's sum, so the minibatch
  Whittle estimates the FULL-pool likelihood and the whole log prior is added
  once per step: every step's gradient is an estimate of the full MAP gradient.
* A LONGER ADAM SCHEDULE. The production 1500 steps at lr 0.02 handed over to
  L-BFGS; here Adam must also do the polish: lr :data:`LR_PEAK` for the first
  :data:`CONST_EPOCHS` epochs (~ the production Adam budget at ~62 steps per
  epoch), then cosine to :data:`LR_FLOOR` at :data:`SCHEDULE_EPOCHS`, held after.
* EVERYTHING MEASURED ON THE TRAIN CLIPS ONLY: the channel response (M > 1),
  the block wander behind the held amplitude pedestal, the floor level/shape,
  the profile prior centres and the start (``flight_v4.measure``), and the
  train-supported rotor/order mask. Validation uses the same mask and channel
  response without remeasuring either.
* A COMMON 128 SHAFT-ORDER CEILING at a fixed 32 kHz work rate. Each order's
  amplitude is smoothly tapered from 7.9 to 8 kHz as the rotor speed moves,
  including in the expected spectrum and initializer. An order never below
  8 kHz in the retained train windows is silent for that rotor even on a
  slower validation or deployment carrier.

``save`` writes the raw state only (parameters, Adam state, counters, history:
restorable with ``torch.load(..., weights_only=True)``) and the portable native
payload beside it as ``<path>.fit.json``.

All three rigs use fixed rotor-to-microphone distance corrections (MD2 disk;
photo estimates and declared assignments for November and D3SET), two blades,
and the motor family at k = 3 p n, with seven pole pairs assumed for D3SET.
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import november_cruise_fit as NCF  # noqa: E402
from crossflight_geometry import positions, relative_gain_db  # noqa: E402

from data_processing.noise_model.render import render_noise  # noqa: E402
from data_processing.noise_model.resample import AA_STOP_HZ  # noqa: E402
from data_processing.sources.michaels import ROTOR_ORDER as MD2_ROTOR_ORDER  # noqa: E402
from experiments.noise_model import flight_v4 as FV  # noqa: E402
from experiments.noise_model import model as MD  # noqa: E402
from experiments.noise_model import spectrum as SP  # noqa: E402

SR = 16000
K_MAX = 128
POLE_PAIRS = 7
WORK_RATE = 32000
FRAME_STRIDE = NCF.FRAME_STRIDE
CHUNK_FRAMES = 16
HARMONIC_CHUNK = 16
MINIBATCH = FV.OptimV4().adam_batch
LR_PEAK = FV.OptimV4().adam_lr
LR_FLOOR = 0.01 * LR_PEAK
CONST_EPOCHS = 24
SCHEDULE_EPOCHS = 120
CHECKPOINT_SCHEMA = "crossflight-proposed/3"
RIGS: dict[str, dict[str, Any]] = {
    "md2": dict(
        blades=FV.MD2_BLADES,
        n_mics=8,
        rotor_order=list(MD2_ROTOR_ORDER),
        orders_rule="MD2 production: 2-blade props, aerodynamic line at every k, motor at k = 3 p n",
    ),
    "november": dict(
        blades=2,
        n_mics=2,
        rotor_order=list(NCF.ROTOR_ORDER),
        orders_rule="MD2 production: 2-blade props, aerodynamic line at every k, motor at k = 3 p n",
    ),
    "d3set": dict(
        blades=2,
        n_mics=1,
        rotor_order=["MOTOR_1", "MOTOR_2", "MOTOR_3", "MOTOR_4"],
        orders_rule=(
            "2-blade props, aerodynamic line at every k; motor at k = 3 p n with p = 7 "
            "assumed for cross-rig uniformity, not measured on the D3SET motors"
        ),
    ),
}


def lr_at(done: int) -> float:
    """The Adam rate of the epoch after ``done`` completed epochs."""
    if done < CONST_EPOCHS:
        return LR_PEAK
    x = min(1.0, (done - CONST_EPOCHS) / float(SCHEDULE_EPOCHS - CONST_EPOCHS))
    return LR_FLOOR + 0.5 * (LR_PEAK - LR_FLOOR) * (1.0 + math.cos(math.pi * x))


def _val_bucket() -> Any:
    """``crossflight_compute.charge_as("preprocess_val")`` when the campaign's
    meter is present (it routes the constructor's validation-only torch work to
    its own bucket); a no-op context otherwise."""
    try:
        from crossflight_compute import charge_as
    except ImportError:
        return contextlib.nullcontext()
    return charge_as("preprocess_val")


def _scalar_str(v: Any) -> str:
    return str(np.asarray(v).reshape(()).item())


def _windows(split: dict[str, np.ndarray], name: str) -> dict[str, Any]:
    """One split in ``november_cruise_fit.supports``'s window dict, contract checked."""
    if int(np.asarray(split["sample_rate"])) != SR:
        raise ValueError(f"{name}: sample_rate {split['sample_rate']}, the v4 front end needs {SR}")
    audio = np.asarray(split["audio"], dtype=np.float32)
    rps = np.asarray(split["rps"], dtype=np.float64)
    start = np.asarray(split["start_s"], dtype=np.float64).reshape(-1)
    if audio.ndim != 3 or rps.shape != (audio.shape[0], 4, audio.shape[2]):
        raise ValueError(f"{name}: audio {audio.shape} / rps {rps.shape} break [N,M,T] / [N,4,T]")
    if start.size != audio.shape[0]:
        raise ValueError(f"{name}: {start.size} start_s for {audio.shape[0]} clips")
    if not (np.all(np.isfinite(audio)) and np.all(np.isfinite(rps)) and np.all(rps > 0.0)):
        raise ValueError(f"{name}: non-finite audio or non-positive rps")
    return dict(
        audio=audio,
        rps=rps,
        start_s=start,
        duration_s=np.full(start.size, audio.shape[2] / float(SR)),
        recording=_scalar_str(split["recording"]),
    )


def channel_response(sups: list[Any], rig: str, recording: str) -> tuple[MD.ChannelGains, Any]:
    """``november_cruise_fit.channel_response`` (each channel's third-octave
    deviation from the all-channel mean, averaged over the train clips; the
    construction of MD2's ``band="transfer"`` record) labelled for this rig."""
    gains, sd = NCF.channel_response(sups, recording)
    m = int(np.asarray(gains.transfer_db).shape[0])
    return replace(
        gains,
        source=f"{rig} {recording} train clips ({len(sups)})",
        rig=rig,
        rule=(
            f"per-channel transfer: each channel's deviation from the {m}-channel mean on the "
            "third-octave bands 30-7900 Hz (mean periodogram per clip, dB), mean over the train "
            "clips only, interpolated in log f and held flat beyond the outer bands"
        ),
    ), sd


class Fit:
    """The proposed v4 generator, Adam only. Contract: ``scripts/crossflight_fit.py``."""

    def __init__(
        self,
        train: dict[str, np.ndarray],
        val: dict[str, np.ndarray],
        rig: str,
        device: str,
        seed: int,
        work: Path,
    ) -> None:
        if rig not in RIGS:
            raise ValueError(f"rig {rig!r} is not one of {sorted(RIGS)}")
        cfg = RIGS[rig]
        self.rig, self.cfg, self.seed = rig, cfg, int(seed)
        self.device = torch.device(device)
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(self.seed)
        self.rotor_order = list(cfg["rotor_order"])
        for name, split in (("train", train), ("val", val)):
            got = [str(x) for x in np.asarray(split.get("rotor_order", self.rotor_order)).ravel()]
            if got != self.rotor_order:
                raise ValueError(f"{name}: rotor_order {got}, expected {cfg['rotor_order']}")
        tr, va = _windows(train, "train"), _windows(val, "val")
        if tr["recording"] == va["recording"]:
            NCF.check_disjoint(tr, va)
        m = int(tr["audio"].shape[1])
        if va["audio"].shape[1] != m or (cfg["n_mics"] is not None and m != cfg["n_mics"]):
            raise ValueError(f"{rig}: train {m} / val {va['audio'].shape[1]} channels")
        self.n_mics = m
        self.mic_xyz, self.hub_xyz, self.geometry_source = positions(rig)
        self.recording = tr["recording"]

        # ── train-only preprocessing, frozen for val ──
        train_sups = NCF.supports(tr, tr["recording"], "train")
        val_sups = NCF.supports(va, va["recording"], "val")
        if m > 1:
            self.gains, gains_sd = channel_response(train_sups, rig, tr["recording"])
        else:
            self.gains, gains_sd = None, None
        self.wander = NCF.measure_wander(train_sups)
        data, self.val_batch, train_min = self._build(train_sups, val_sups)
        self.data = data
        measured = FV.measure(data, chunk_orders=HARMONIC_CHUNK)
        self.model = FV.FlightV4Model(
            data,
            measured,
            kappa=0.0,
            harmonic_chunk=HARMONIC_CHUNK,
            init=FV.restart_init(measured, self.seed),
            free_phase_pedestal=True,
        )
        self.adam = torch.optim.Adam(list(self.model.params.values()), lr=LR_PEAK)
        self.cells = dict(
            train=NCF.weighted_cells(data.batch), val=NCF.weighted_cells(self.val_batch)
        )
        self.train_names = [s.name for s in train_sups]
        self.epochs_done = 0
        self.steps = 0
        self.history: list[dict[str, Any]] = []
        self._version = 0
        self._loss_cache: dict[str, tuple[int, dict[str, float]]] = {}
        self._payload_cache: tuple[int, dict[str, Any]] | None = None
        self.git = FV._git_sha()

        b, vb = data.batch, self.val_batch
        grid = b.grid
        assert isinstance(grid, SP.FlightGrid) and data.line_band is not None
        band = data.line_band
        aero, motor = band.supported_aero, band.supported_motor(data.motor_orders)
        aero_orders, motor_orders = int(aero.any(axis=0).sum()), int(motor.any(axis=0).sum())
        nominal_params = sum(p.numel() for p in self.model.params.values())
        omitted = int(aero.size + motor.size - aero.sum() - motor.sum())
        omitted += 3 * (data.k_max - aero_orders) + (data.motor_orders.size - motor_orders)
        line_band = dict(
            **band.as_dict(),
            provenance=(
                "Train only: nonzero periodic-Hann samples on retained train frames, "
                "at the interpolated 32 kHz work rate. Supported iff k × min(rps) < 8000."
            ),
            train_clips=self.train_names,
            rotor_order=self.rotor_order,
            train_min_rev_s_by_rotor=train_min.tolist(),
            motor_orders=data.motor_orders.tolist(),
            nominal_aero_per_rotor=int(data.k_max),
            nominal_motor_per_rotor=int(data.motor_orders.size),
            supported_aero_by_rotor=aero.sum(axis=1).tolist(),
            supported_motor_by_rotor=motor.sum(axis=1).tolist(),
            supported_aero_orders_any_rotor=aero_orders,
            supported_motor_orders_any_rotor=motor_orders,
        )
        n_bins = int(b.power.shape[2])
        train_total = sum(int(s.power.shape[1]) for s in train_sups)
        self.sizes: dict[str, Any] = dict(
            n_mics=m,
            n_rotors=int(b.n_rotors),
            k_max=int(data.k_max),
            n_motor_orders=int(data.motor_orders.size),
            line_band=line_band,
            parameter_counts=dict(
                nominal=nominal_params,
                supported=int(nominal_params - omitted),
                rule=(
                    "Adam coordinates; exclude unsupported rotor/order levels, "
                    "unseen shared-order levels and unseen order-wise phase variance/width. "
                    "All rig-wide coordinates and constrained rotor offsets count."
                ),
            ),
            n_fft=int(SP.FLIGHT_N_FFT),
            hop=int(SP.FLIGHT_HOP),
            n_bins=n_bins,
            sr_work=int(grid.sr_work),
            train_frames_total=train_total,
            train_frames_retained=int(b.power.shape[1]),
            val_frames_total=sum(int(s.power.shape[1]) for s in val_sups),
            val_frames_retained=int(vb.power.shape[1]),
            minibatch=int(MINIBATCH),
            harmonic_chunk=HARMONIC_CHUNK,
            periodogram_numpy=True,
            channel_numpy_cells=m * train_total * n_bins if m > 1 else 0,
            wander_numpy_cells=m * train_total * n_bins,
            measure_numpy_cells=m * int(b.power.shape[1]) * n_bins,
        )
        self.grid_note = dict(
            work_rate_hz=int(grid.sr_work),
            rule="fixed 32 kHz: instantaneous carrier contributions stop at 8 kHz",
            line_stop_hz=AA_STOP_HZ,
            work_nyquist_hz=0.5 * grid.sr_work,
            nominal_all_orders_peak_hz={
                split: float(pool.diagnostics["carrier_max_rev_s"]) * data.k_max
                for split, pool in (("train", b), ("val", vb))
            },
        )
        self.setup = dict(
            rig=rig,
            recording=tr["recording"],
            seed=self.seed,
            orders_rule=cfg["orders_rule"],
            blades=int(data.blades),
            pole_pairs=int(data.pole_pairs),
            motor_orders=data.motor_orders.tolist(),
            geometry=self.geometry_source,
            mic_xyz_m=self.mic_xyz.tolist(),
            rotor_xyz_m=self.hub_xyz.tolist(),
            channel_response=None if self.gains is None else self.gains.as_dict(),
            channel_response_clip_sd_db=None if gains_sd is None else np.asarray(gains_sd),
            wander=self.wander,
            measured=measured.record,
            sizes=self.sizes,
            work_grid=self.grid_note,
            schedule=self._schedule(),
            train_clips=self.train_names,
            val_clips=[s.name for s in val_sups],
        )
        (self.work / "proposed_setup.json").write_text(
            json.dumps(NCF._finite_json(self.setup), indent=1)
        )

    # ── set-up ──
    def _build(
        self, train_sups: list[Any], val_sups: list[Any]
    ) -> tuple[FV.FlightData, MD.SupportBatch, np.ndarray]:
        """One fixed work grid; only the retained train frames choose the mask."""
        cfg = self.cfg

        def pool(sups: list[Any], tag: str) -> MD.SupportBatch:
            return MD.flight_batch(
                name=f"crossflight_{self.rig}_{tag}",
                members=NCF._members(sups),
                sr=SR,
                n_fft=SP.FLIGHT_N_FFT,
                hop=SP.FLIGHT_HOP,
                k_cap=K_MAX,
                frame_stride=FRAME_STRIDE,
                channel_gains=self.gains,
                device=self.device,
                chunk_frames=CHUNK_FRAMES,
                sr_work=WORK_RATE,
            )

        batch = pool(train_sups, "train")
        band, train_min = FV.train_line_band(batch, K_MAX)
        with _val_bucket():
            vb = pool(val_sups, "val")
        motor = np.arange(3 * POLE_PAIRS, K_MAX + 1, 3 * POLE_PAIRS, dtype=np.int64)
        geometry = relative_gain_db(self.mic_xyz, self.hub_xyz)
        data = FV.FlightData(
            batch=replace(batch, k_max=K_MAX),
            k_max=K_MAX,
            motor_orders=motor,
            geometry_db=geometry,
            pedestal=NCF.amplitude_pedestal(K_MAX, self.wander),
            wander_path="measured on the train clips only (payload crossflight.wander)",
            mics=list(range(self.n_mics)),
            blades=int(cfg["blades"]),
            pole_pairs=POLE_PAIRS,
            line_band=band,
        )
        return data, replace(vb, k_max=K_MAX), train_min

    @staticmethod
    def _schedule() -> dict[str, Any]:
        return dict(
            optimiser="Adam only (no L-BFGS anywhere)",
            epoch=(
                "one pass over the retained train frames without replacement: permutation "
                "default_rng([seed, epoch]), ceil(N / minibatch) near-equal minibatches, one Adam "
                "step each on Whittle(minibatch, weights rescaled to the pool) - log p(full prior)"
            ),
            minibatch=int(MINIBATCH),
            lr_peak=LR_PEAK,
            lr_floor=LR_FLOOR,
            const_epochs=CONST_EPOCHS,
            schedule_epochs=SCHEDULE_EPOCHS,
            lr_rule="lr_peak for const_epochs, cosine to lr_floor at schedule_epochs, held after",
            box="flight_v4.FlightV4Model.box after every step",
        )

    # ── the contract ──
    def train_epoch(self, epoch: int) -> None:
        batch = self.data.batch
        n = int(batch.power.shape[1])
        lr = lr_at(self.epochs_done)
        for g in self.adam.param_groups:
            g["lr"] = lr
        perm = np.random.default_rng([self.seed, int(epoch)]).permutation(n)
        losses = []
        for idx in np.array_split(perm, math.ceil(n / MINIBATCH)):
            sub = MD.batch_slice(batch, np.sort(idx))
            self.adam.zero_grad(set_to_none=False)
            losses.append(float(self.model.objective(sub, grad=True)))
            self.adam.step()
            self.model.box()
        self.steps += len(losses)
        self.epochs_done += 1
        self._version += 1
        self.history.append(
            dict(
                epoch=int(epoch),
                lr=lr,
                steps=len(losses),
                minibatch_total_per_cell=float(np.mean(losses)) / self.cells["train"],
            )
        )

    def _loss_parts(self, split: str) -> dict[str, float]:
        hit = self._loss_cache.get(split)
        if hit is not None and hit[0] == self._version:
            return hit[1]
        batch = {"train": self.data.batch, "val": self.val_batch}[split]
        with torch.no_grad():
            lp, lp_parts = self.model.log_prior()
            whittle = self.model.whittle(batch)
        parts = dict(
            whittle_nats=whittle,
            neg_log_prior_nats=-float(lp),
            weighted_cells=self.cells[split],
            loss=whittle / self.cells[split] - float(lp) / self.cells["train"],
            **{f"log_prior_{k}": v for k, v in lp_parts.items()},
        )
        self._loss_cache[split] = (self._version, parts)
        return parts

    def loss(self, split: str) -> float:
        """Deterministic MAP objective per exposure-weighted cell: the split's
        Whittle nats over its weighted cells, plus ``-log p`` amortised over the
        TRAIN weighted cells (on train: exactly the fitted objective / cells)."""
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        return float(self._loss_parts(split)["loss"])

    def loss_parts(self, split: str) -> dict[str, float]:
        """``loss``'s components (Whittle nats, ``-log p`` nats, weighted cells,
        the log prior's blocks) for the caller's record."""
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        return dict(self._loss_parts(split))

    def _payload(self) -> dict[str, Any]:
        if self._payload_cache is not None and self._payload_cache[0] == self._version:
            return self._payload_cache[1]
        tp = self._loss_parts("train")
        record = dict(
            objective=dict(
                total_nats=tp["whittle_nats"] + tp["neg_log_prior_nats"],
                whittle_nats=tp["whittle_nats"],
                neg_log_prior_nats=tp["neg_log_prior_nats"],
                n_cells=self.model.n_cells,
                weighted_cells=self.cells["train"],
                total_per_weighted_cell=tp["loss"],
                exposure_scale=self.data.batch.exposure_scale,
            ),
            optimiser=dict(
                **self._schedule(),
                seed=self.seed,
                epochs_done=self.epochs_done,
                steps=self.steps,
                device=str(self.device),
                chunk_frames=CHUNK_FRAMES,
                free_phase_pedestal=True,
                history=self.history,
                convergence=dict(
                    test="none: Adam only; the caller keeps the best validation checkpoint",
                    converged=None,
                    stop="caller",
                ),
            ),
        )
        pay = FV.payload(self.model, record, channel_gains=self.gains, git=self.git)
        pay["rig"] = self.rig
        pay["rotor_order"] = list(self.rotor_order)
        pay["params"]["mic_response"]["geometry_rule"] = (
            "-20 log10(distance), centred over rotors at each mic; " + self.geometry_source
        )
        pay["params"]["pedestal"]["source"]["amplitude"] = (
            "block wander measured on the train clips (crossflight.wander): sigma2 = "
            "(sigma_v ln10/20)^2 capped at v4_priors.amp_cap, gamma = 1/(2 pi tau_v), per order group"
            if self.wander["source"] == "measured"
            else "v4 bench prior medians (v4_priors.AMP_GROUPS, gamma_amp_log_median), capped: "
            "nothing measurable in the train clips"
        )
        pay["pool"]["specs"] = self.train_names
        pay["crossflight"] = dict(
            rig=self.rig,
            recording=self.recording,
            geometry=self.geometry_source,
            mic_xyz_m=self.mic_xyz.tolist(),
            rotor_xyz_m=self.hub_xyz.tolist(),
            orders_rule=self.cfg["orders_rule"],
            wander=self.wander,
            sizes=self.sizes,
            work_grid=self.grid_note,
        )
        portable = json.loads(json.dumps(NCF._finite_json(pay), allow_nan=False))
        self._payload_cache = (self._version, portable)
        return portable

    def render(self, rps: np.ndarray, seed: int) -> np.ndarray:
        rates = np.asarray(rps, dtype=np.float64)
        if rates.ndim != 2 or rates.shape[0] != 4:
            raise ValueError(f"rps must be [4, T], got {rates.shape}")
        out = render_noise(self._payload(), rates, sr=SR, n_mics=self.n_mics, seed=int(seed))
        return np.ascontiguousarray(out, dtype=np.float32)

    def save(self, path: Path) -> None:
        """Raw state only (tensors and Python scalars/lists: parameters, Adam state,
        counters, history; restorable with ``weights_only=True``), and the portable
        native payload beside it as ``<path>.fit.json`` (the deployable fit)."""
        path = Path(path)
        torch.save(
            dict(
                schema=CHECKPOINT_SCHEMA,
                rig=self.rig,
                seed=self.seed,
                supported_aero=self.sizes["line_band"]["supported_aero"],
                params={k: v.detach().cpu() for k, v in self.model.params.items()},
                adam=self.adam.state_dict(),
                epochs_done=self.epochs_done,
                steps=self.steps,
                history=self.history,
            ),
            path,
        )
        path.with_name(path.name + ".fit.json").write_text(
            json.dumps(self._payload(), indent=1, allow_nan=False)
        )

    def restore(self, path: Path) -> None:
        st = torch.load(Path(path), map_location=self.device, weights_only=True)
        if st["schema"] != CHECKPOINT_SCHEMA or st["rig"] != self.rig:
            raise ValueError(f"{path}: {st['schema']} / rig {st['rig']} is not this {self.rig} fit")
        if st["supported_aero"] != self.sizes["line_band"]["supported_aero"]:
            raise ValueError(
                f"{path}: train-supported line mask does not match this {self.rig} fit"
            )
        with torch.no_grad():
            for k, v in st["params"].items():
                self.model.params[k].copy_(v.to(self.model.params[k].device))
        self.adam.load_state_dict(st["adam"])
        self.epochs_done = int(st["epochs_done"])
        self.steps = int(st["steps"])
        self.history = list(st["history"])
        self._version += 1
