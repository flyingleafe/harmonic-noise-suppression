"""Comparable FLOP accounting for the cross-flight campaign's three arms.

One cost model for the proposed v4 Adam-only fit, the coloured GP and EONE, so
the campaign's common per-rig compute ceiling and the W&B FLOP axis compare
like with like. Used by ``crossflight_fit.py --pilot`` only: a calibration
pilot builds a fit, runs one epoch, one train and one val loss and the val
renders under :class:`Cost`; production runs read the pilot receipt
(:meth:`Cost.record`) and extrapolate, because every arm's epoch has fixed
shapes.

ALL NUMBERS ARE ESTIMATES. Units: FLOP, one fused multiply-add = 2 FLOP.

Torch work is INSTRUMENTED, not profiled: a ``TorchDispatchMode`` sees every
aten op that actually executes (forward, autograd backward, optimizer step,
``no_grad`` work; any device) and costs it by the table below.
``torch.profiler``'s ``with_flops`` is not used: it counts matmul/conv only and
misses FFTs, factorizations, solves and all tensor arithmetic.

=================  ==========================================================
op family          FLOP charged
=================  ==========================================================
mm/bmm/addmm/conv  ``torch.utils.flop_counter`` formulas (2 per MAC), x4 if
                   complex; mv/addmv/dot: 2 per MAC, x4 complex
FFT                c2c ``5 N log2 N``; r2c and c2r ``2.5 N log2 N`` per
                   transform, at the executed length (radix-2 estimate;
                   mixed-radix or Bluestein work can differ).
Cholesky           ``n^3 / 3`` per matrix
triangular solve   ``n^2`` per right-hand side (= ``n * numel(solution)``)
cholesky_solve     ``2 n^2`` per right-hand side
LU / det / slogdet ``2 n^3 / 3``; LU solve ``2 n^2`` per rhs; inverse ``2 n^3``
cdist              forward ``3 m n d``, backward ``4 m n d``
elementwise        1 per output element (complex: mul 6, div 11, others 2);
                   addcmul/addcdiv/lerp 3; fused Adam(W) 16 per parameter
transcendental     1 per scalar function evaluation, not a claim about
                   hardware instruction cost; polar 4 (sin, cos, two products)
reduction          1 per INPUT element (var/std 3, norm 2, softmax/logsumexp 3,
                   sort ``log2 n`` per element)
rng                1 per generated element
data movement      0 (views, copies, cat, index, pad, casts, factories)
=================  ==========================================================

Ops outside the table fall back to elementwise FLOPs and are listed under
``fallback_ops`` in the record.

NumPy/SciPy/numba work is invisible to the dispatch mode. It is charged
ANALYTICALLY from adapter sizes and array shapes (leading terms, same
conventions) and listed by label. Excludes memory traffic, Python/launch
overhead, copies, scoring, data loading, W&B/IO and small NumPy bookkeeping
such as metadata, support masks and scalar parameter transforms.

Buckets: ``preprocess_train`` (fixed fitting cost: constructor work on the
training data), ``preprocess_val`` (constructor work only validation needs,
e.g. GP val-frame extraction, v4 val periodograms), ``epoch`` (one
``train_epoch``), ``monitor`` (``loss("train")``), ``val`` (``loss("val")``),
``render``. Fitting cost = preprocess_train + epochs; checking cost = the rest.
Adapters route validation-only Torch preprocessing with
``with charge_as("preprocess_val"):``.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.flop_counter import flop_registry as _TORCH_FLOP_REGISTRY

ACCOUNTING = (
    "estimate: instrumented aten dispatch counts (fwd+bwd, FFT, linalg, elementwise) + analytic "
    "NumPy/SciPy leading-order counts; FLOP, FMA = 2; transcendentals 1/element, data movement 0"
)
BUCKETS = ("preprocess_train", "preprocess_val", "epoch", "monitor", "val", "render")
#: epochs each arm is budgeted for when the per-rig ceiling is set from pilots
HORIZONS = {"gp": 300, "eone": 150, "proposed": 150}

# ── the op table ────────────────────────────────────────────────────────────


def _ops(names: str) -> frozenset[str]:
    return frozenset(names.split())


_ZERO = _ops(
    """
    alias as_strided as_strided_scatter cat clone constant_pad_nd contiguous copy copy_ detach
    diagonal diagonal_scatter empty empty_like empty_strided expand expand_as fill fill_ flip
    full full_like gather index index_put index_select item lift_fresh lift_fresh_copy
    masked_select narrow new_empty new_empty_strided new_full new_ones new_zeros nonzero ones
    ones_like permute reflection_pad1d reflection_pad2d repeat replication_pad1d reshape
    resolve_conj resolve_neg roll scalar_tensor select select_scatter slice slice_scatter split
    split_with_sizes squeeze stack t take tile transpose unbind unfold unsqueeze view view_as
    view_as_complex view_as_real zero zero_ zeros zeros_like _to_copy to _unsafe_view
    _local_scalar_dense _conj _neg_view _reshape_alias arange linspace logspace eye
    set_ resize resize_ _resize_output detach_ is_nonzero equal _assert_async scatter
    scatter_ tril_indices triu_indices tril triu sym_size sym_stride sym_numel _pin_memory
    record_stream unsafe_split unsafe_split_with_sizes hstack vstack movedim moveaxis
    _efficientzerotensor masked_scatter embedding index_copy put_ chunk
    """
)
_TRANSCENDENTAL = _ops(
    """
    exp exp2 expm1 log log2 log10 log1p sin cos tan asin acos atan atan2 sinh cosh tanh asinh
    acosh atanh sigmoid sqrt rsqrt pow float_power erf erfc erfinv lgamma digamma polygamma
    angle softplus logit sinc xlogy special_xlog1py special_i0e special_i1e i0 logaddexp
    logaddexp2 log_sigmoid_forward gelu silu mish elu selu celu hypot reciprocal
    """
)
_REDUCTION_WEIGHT = {
    **dict.fromkeys(
        _ops(
            "sum nansum mean nanmean prod amax amin aminmax argmax argmin all any cumsum cumprod "
            "cummax cummin count_nonzero trace median nanmedian mode logcumsumexp"
        ),
        1.0,
    ),
    **dict.fromkeys(_ops("var std"), 3.0),
    **dict.fromkeys(_ops("var_mean std_mean"), 4.0),
    **dict.fromkeys(_ops("norm linalg_vector_norm frobenius_norm"), 2.0),
    **dict.fromkeys(
        _ops("logsumexp _softmax _log_softmax _softmax_backward_data _log_softmax_backward_data"),
        3.0,
    ),
}
_RNG = _ops(
    """
    normal normal_ uniform uniform_ rand rand_like randn randn_like randint randint_like
    randperm bernoulli bernoulli_ random random_ exponential exponential_ multinomial
    cauchy_ log_normal_ geometric_
    """
)
_COMPLEX_WEIGHT = {"mul": 6.0, "div": 11.0, "reciprocal": 11.0, "abs": 4.0}
_TRIPLE = _ops("addcmul addcdiv lerp")


def _numel(x: Any) -> int:
    return sum(t.numel() for t in tree_leaves(x) if isinstance(t, torch.Tensor))


def _tensors(x: Any) -> list[torch.Tensor]:
    return [t for t in tree_leaves(x) if isinstance(t, torch.Tensor)]


def _is_complex(*xs: Any) -> bool:
    return any(t.is_complex() for x in xs for t in _tensors(x))


def _n_batch(a: torch.Tensor) -> tuple[int, int]:
    """``(n, batch)`` of a ``(..., n, n)`` matrix stack."""
    n = int(a.shape[-1])
    return n, max(1, a.numel() // max(1, n * n))


def _first(out: Any) -> torch.Tensor:
    return _tensors(out)[0]


def _fft_n(shape: torch.Size, dims: Any) -> int:
    return math.prod(int(shape[d]) for d in dims)


def _op_cost(func: Any, args: tuple, kwargs: dict, out: Any) -> tuple[str, float, bool]:
    """``(category, flops, modelled)`` of one executed aten op."""
    packet = func._overloadpacket
    name = packet.__name__
    base = name[:-1] if name.endswith("_") and not name.endswith("__") else name

    if packet in _TORCH_FLOP_REGISTRY:
        flops = float(_TORCH_FLOP_REGISTRY[packet](*args, **kwargs, out_val=out))
        cat = "conv" if "conv" in name else ("attention" if "attention" in name else "matmul")
        return cat, flops * (4.0 if _is_complex(args) else 1.0), True
    if base in ("mv", "addmv", "dot", "vdot"):
        mat = args[1] if base == "addmv" else args[0]
        return "matmul", 2.0 * mat.numel() * (4.0 if _is_complex(args) else 1.0), True

    if base in ("_fft_c2c", "_fft_r2c", "_fft_c2r"):
        ref = _first(out) if base == "_fft_c2r" else args[0]
        n = _fft_n(ref.shape, args[1])
        batch = ref.numel() / max(1, n)
        estimate = fft_flops if base == "_fft_c2c" else rfft_flops
        return "fft", estimate(n, batch), True

    if base in ("linalg_cholesky_ex", "cholesky"):
        n, b = _n_batch(args[0])
        return "linalg", b * n**3 / 3.0, True
    if base in ("linalg_solve_triangular", "triangular_solve"):
        a = args[0] if base == "linalg_solve_triangular" else args[1]
        return "linalg", float(int(a.shape[-1]) * _first(out).numel()), True
    if base in ("cholesky_solve", "_cholesky_solve_helper"):
        return "linalg", 2.0 * int(args[1].shape[-1]) * _first(out).numel(), True
    if base == "cholesky_inverse":
        n, b = _n_batch(args[0])
        return "linalg", b * 2.0 * n**3 / 3.0, True
    if base in (
        "linalg_lu_factor_ex",
        "linalg_lu",
        "lu_unpack",
        "_linalg_det",
        "linalg_det",
        "_linalg_slogdet",
        "linalg_slogdet",
        "logdet",
        "det",
    ):
        if base == "lu_unpack":
            return "linalg", 0.0, True
        n, b = _n_batch(args[0])
        return "linalg", b * 2.0 * n**3 / 3.0, True
    if base == "linalg_lu_solve":
        return "linalg", 2.0 * int(args[0].shape[-1]) * _first(out).numel(), True
    if base in ("_linalg_solve_ex", "linalg_solve_ex", "linalg_solve"):
        n, b = _n_batch(args[0])
        return "linalg", b * 2.0 * n**3 / 3.0 + 2.0 * n * _first(out).numel(), True
    if base in ("linalg_inv_ex", "inverse", "linalg_inv"):
        n, b = _n_batch(args[0])
        return "linalg", b * 2.0 * n**3, True
    if base == "_cdist_forward":
        x1, x2 = args[0], args[1]
        return "matmul", 3.0 * x1.numel() * int(x2.shape[-2]), True
    if base == "_cdist_backward":
        return "matmul", 4.0 * args[1].numel() * int(args[2].shape[-2]), True

    if base.startswith("_fused_adam"):
        return "elementwise", 16.0 * _numel(args[0]), True
    if base.startswith("_foreach_"):
        op = base[len("_foreach_") :]
        op = op[:-1] if op.endswith("_") else op
        n = float(_numel(args[0]))
        if op in ("copy", "zero"):
            return "move", 0.0, True
        if op in _TRANSCENDENTAL:
            return "transcendental", n, True
        if op in ("norm",):
            return "reduction", 2.0 * n, True
        return "elementwise", (3.0 if op in _TRIPLE else 1.0) * n, True

    if base in _ZERO:
        return "move", 0.0, True
    if base in _RNG:
        return "rng", float(_numel(out)), True
    if base in _REDUCTION_WEIGHT:
        src = _tensors(args)[0] if _tensors(args) else _first(out)
        return "reduction", _REDUCTION_WEIGHT[base] * src.numel(), True
    if base in ("max", "min"):
        if len(_tensors(args)) > 1:
            return "elementwise", float(_first(out).numel()), True
        return "reduction", float(_tensors(args)[0].numel()), True
    if base in ("sort", "topk", "argsort", "kthvalue"):
        src = _tensors(args)[0]
        n = int(src.shape[-1]) if src.dim() else 1
        return "reduction", src.numel() * math.log2(max(n, 2)), True
    if base == "polar":
        n = float(_first(out).numel())
        return "transcendental", 4.0 * n, True
    if base == "max_pool2d_with_indices":
        shape = args[1]
        window = math.prod(shape) if isinstance(shape, (tuple, list)) else int(shape) ** 2
        return "reduction", float((window - 1) * _first(out).numel()), True
    if base in ("index_add", "scatter_add"):
        return "elementwise", float(args[3].numel()), True
    if base == "unfold_backward":
        return "elementwise", float(args[0].numel()), True
    if base in ("complex", "select_backward", "slice_backward"):
        return "move", 0.0, True
    if base == "hann_window":
        return "elementwise", 5.0 * _first(out).numel(), True

    outs = _tensors(out)
    n = float(max((t.numel() for t in outs), default=0))
    if base in _TRANSCENDENTAL:
        return "transcendental", n * (2.0 if _is_complex(out) else 1.0), True
    if _is_complex(args, out):
        both_complex = sum(t.is_complex() for t in _tensors(args)) >= 2
        weight = (
            2.0 if base in ("mul", "div") and not both_complex else _COMPLEX_WEIGHT.get(base, 2.0)
        )
        return "elementwise", n * weight, base in _ELEMENTWISE
    if base in _TRIPLE:
        return "elementwise", 3.0 * n, True
    modelled = base in _ELEMENTWISE
    return "elementwise", n, modelled


_ELEMENTWISE = _ops(
    """
    add sub rsub mul div neg abs where clamp clamp_min clamp_max clip maximum minimum
    remainder fmod floor ceil round trunc sign sgn eq ne lt le gt ge logical_and logical_or
    logical_not logical_xor bitwise_and bitwise_or bitwise_not bitwise_xor square relu
    leaky_relu hardtanh threshold threshold_backward masked_fill frac copysign heaviside
    nan_to_num isnan isinf isfinite signbit conj_physical mse_loss l1_loss
    sigmoid_backward tanh_backward softplus_backward gelu_backward silu_backward
    elu_backward leaky_relu_backward hardtanh_backward mul_scalar div_scalar
    fmax fmin isclose floor_divide bitwise_left_shift bitwise_right_shift
    __and__ __or__ __xor__ __lshift__ __rshift__ __ilshift__ __irshift__
    """
)


class _Counter(TorchDispatchMode):
    def __init__(self, cost: Cost) -> None:
        super().__init__()
        self.cost = cost

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: Any = None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        try:
            cat, flops, modelled = _op_cost(func, args, kwargs, out)
        except Exception as exc:  # a costing bug must never break a fit; it is disclosed
            self.cost._errors[f"{func._overloadpacket.__name__}: {type(exc).__name__}"] += 1
            cat, flops, modelled = "elementwise", float(_numel(out)), False
        self.cost._add(cat, flops, func._overloadpacket.__name__, modelled)
        return out


# ── the meter ───────────────────────────────────────────────────────────────

_ACTIVE: Cost | None = None


@contextlib.contextmanager
def charge_as(bucket: str) -> Iterator[None]:
    """Route everything counted inside to ``bucket`` (e.g. ``"preprocess_val"``
    around a constructor's validation-only work); a no-op when nothing meters."""
    if _ACTIVE is None:
        yield
        return
    if bucket not in BUCKETS:
        raise ValueError(f"unknown bucket {bucket!r}; one of {BUCKETS}")
    cost, prev = _ACTIVE, _ACTIVE._bucket
    cost._bucket = bucket
    try:
        yield
    finally:
        cost._bucket = prev


class Cost:
    """FLOP meter of one arm on one rig (see the module doc for the cost model).

    ``preprocess_train_flops``, ``preprocess_val_flops``, ``monitor_flops``,
    ``val_flops``, ``render_flops``: bucket totals over every metered call (a
    calibration pilot makes one check, so they are per-check costs, renders
    summed over the val clips). ``train_epoch_flops``: the LAST metered epoch.
    """

    def __init__(self, arm: str, rig: str) -> None:
        self.arm, self.rig = str(arm), str(rig)
        self._flops: dict[str, dict[str, float]] = {b: defaultdict(float) for b in BUCKETS}
        self._ops: dict[str, dict[str, float]] = {b: defaultdict(float) for b in BUCKETS}
        self._analytic: dict[str, dict[str, float]] = {b: defaultdict(float) for b in BUCKETS}
        self._fallback: dict[str, float] = defaultdict(float)
        self._errors: dict[str, int] = defaultdict(int)
        self._bucket = "preprocess_train"
        self._epochs: list[float] = []
        self._calls: dict[str, int] = defaultdict(int)
        self._wall: dict[str, float] = defaultdict(float)
        self.sizes: dict[str, Any] = {}

    # ── counting ──
    def _add(self, cat: str, flops: float, op: str, modelled: bool) -> None:
        if flops:
            self._flops[self._bucket][cat] += flops
            self._ops[self._bucket][op] += flops
            if not modelled:
                self._fallback[op] += flops

    def _charge(self, flops: float, cat: str, label: str, bucket: str) -> None:
        self._flops[bucket][cat] += flops
        self._analytic[bucket][label] += flops

    @contextlib.contextmanager
    def _meter(self, bucket: str) -> Iterator[None]:
        global _ACTIVE
        if _ACTIVE is not None:
            raise RuntimeError("nested Cost metering")
        _ACTIVE, self._bucket = self, bucket
        _sync()
        t0 = time.perf_counter()
        try:
            with _Counter(self):
                yield
            _sync()
        finally:
            self._wall[bucket] += time.perf_counter() - t0
            self._calls[bucket] += 1
            _ACTIVE = None

    def total(self, bucket: str) -> float:
        return float(sum(self._flops[bucket].values()))

    # ── the adapter calls ──
    def build(
        self,
        fit_cls: Any,
        train: Mapping[str, np.ndarray],
        val: Mapping[str, np.ndarray],
        *rest: Any,
    ) -> Any:
        """``fit_cls(train, val, *rest)`` metered as ``preprocess_train`` (constructor
        work the adapter routes with :func:`charge_as` goes elsewhere), plus the
        arm's analytic NumPy preprocessing from ``fit.sizes``."""
        with self._meter("preprocess_train"):
            fit = fit_cls(train, val, *rest)
        self.sizes = dict(getattr(fit, "sizes", {}) or {})
        _ANALYTIC_PREP[self.arm](self, train, val)
        return fit

    def train_epoch(self, fit: Any, epoch: int) -> float:
        before = self.total("epoch")
        with self._meter("epoch"):
            fit.train_epoch(epoch)
        self._epochs.append(self.total("epoch") - before)
        return self._epochs[-1]

    def loss(self, fit: Any, split: str) -> float:
        with self._meter("val" if split == "val" else "monitor"):
            return float(fit.loss(split))

    def render(self, fit: Any, rps: np.ndarray, seed: int) -> np.ndarray:
        with self._meter("render"):
            out = fit.render(rps, seed)
        _ANALYTIC_RENDER[self.arm](self, rps)
        return out

    # ── what the parent reads ──
    @property
    def preprocess_train_flops(self) -> float:
        return self.total("preprocess_train")

    @property
    def preprocess_val_flops(self) -> float:
        return self.total("preprocess_val")

    @property
    def train_epoch_flops(self) -> float:
        return self._epochs[-1] if self._epochs else 0.0

    @property
    def monitor_flops(self) -> float:
        return self.total("monitor")

    @property
    def val_flops(self) -> float:
        return self.total("val")

    @property
    def render_flops(self) -> float:
        return self.total("render")

    @property
    def fit_flops(self) -> float:
        """Fitting cost so far: preprocess_train + every metered epoch."""
        return self.preprocess_train_flops + float(sum(self._epochs))

    def record(self) -> dict[str, Any]:
        """JSON-able receipt: totals, per-bucket category breakdowns, top ops,
        analytic labels, fallback ops and the accounting label."""
        top = {
            b: dict(sorted(ops.items(), key=lambda kv: -kv[1])[:12])
            for b, ops in self._ops.items()
            if ops
        }
        return {
            "accounting": ACCOUNTING,
            "arm": self.arm,
            "rig": self.rig,
            "flops/preprocess_train": self.preprocess_train_flops,
            "flops/preprocess_val": self.preprocess_val_flops,
            "flops/train_epoch": self.train_epoch_flops,
            "flops/fit": self.fit_flops,
            "flops/monitor": self.monitor_flops,
            "flops/val": self.val_flops,
            "flops/render": self.render_flops,
            "flops/epochs_metered": list(self._epochs),
            "by_category": {b: dict(c) for b, c in self._flops.items() if c},
            "top_ops": top,
            "analytic": {b: dict(a) for b, a in self._analytic.items() if a},
            "fallback_ops": dict(sorted(self._fallback.items(), key=lambda kv: -kv[1])),
            "costing_errors": dict(self._errors),
            "metered_wall_s": dict(self._wall),
            "metered_calls": dict(self._calls),
            "sizes": _jsonable(self.sizes),
        }


def _sync() -> None:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def _jsonable(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ── analytic NumPy / SciPy counts (leading order, FMA = 2) ──────────────────


def fft_flops(n: int, batch: float = 1.0) -> float:
    """Complex ``n``-point FFT: ``5 n log2 n``."""
    return 5.0 * n * math.log2(max(n, 2)) * batch


def rfft_flops(n: int, batch: float = 1.0) -> float:
    """Real ``n``-point FFT (forward or inverse): ``2.5 n log2 n``."""
    return 2.5 * n * math.log2(max(n, 2)) * batch


def lstsq_flops(m: int, n: int, nrhs: int) -> float:
    """``numpy.linalg.lstsq`` (LAPACK gelsd, SVD) of an ``m x n`` system, ``m >= n``:
    Golub-Van Loan R-SVD least squares ``2 m n^2 + 11 n^3`` plus ``4 m n`` per rhs."""
    m, n = max(m, n), min(m, n)
    return 2.0 * m * n**2 + 11.0 * n**3 + 4.0 * m * n * nrhs


def stft_power_flops(n_frames: float, n_fft: int) -> float:
    """One windowed real periodogram frame: window, rFFT, ``|X|^2``."""
    return n_frames * (n_fft + rfft_flops(n_fft) + 3.0 * (n_fft // 2 + 1))


def welch_flops(n: int, nperseg: int, hop: int, rows: int) -> float:
    """``scipy.signal.welch`` of ``rows`` signals of ``n`` samples: per segment
    mean detrend (2 per sample), window, rFFT, ``|X|^2`` and the average."""
    seg = 1 + max(0, (n - nperseg) // hop)
    per = 3.0 * nperseg + rfft_flops(nperseg) + 5.0 * (nperseg // 2 + 1)
    return rows * seg * per


def fft_conv_flops(n: int, taps: int, rows: int) -> float:
    """Real FFT convolution proxy, using a single padded block for SciPy OA."""
    nfft = 1 << (n + taps - 2).bit_length()
    return (2 * rows + 1) * rfft_flops(nfft) + 6.0 * rows * (nfft // 2 + 1)


# 100 dB Kaiser FIR, 100 Hz transition: scipy.signal.kaiserord leading term.
AA_TAPS_PER_KHZ = 64
SR = 16000


def _s(cost: Cost, key: str, default: Any = None) -> Any:
    if key in cost.sizes:
        return cost.sizes[key]
    if default is None:
        raise KeyError(f"{cost.arm} fit.sizes lacks {key!r} (sizes: {sorted(cost.sizes)})")
    return default


def _gp_prep(cost: Cost, _train: Mapping[str, np.ndarray], _val: Mapping[str, np.ndarray]) -> None:
    m, r, h = (int(_s(cost, key)) for key in ("n_mics", "n_rotors", "n_harmonics"))
    p, n, d = (int(_s(cost, key)) for key in ("n_tasks", "frame_samples", "n_inputs"))
    nperseg, hop = (int(_s(cost, key)) for key in ("welch_nperseg", "welch_hop"))
    if "train_design_widths" in cost.sizes:
        # Unified projection: reduced design at each frame, real symmetric Gram
        # via DSYRK and eigendecomposition. EVD is a leading-work estimate.
        for split, bucket in (("train", "preprocess_train"), ("val", "preprocess_val")):
            widths = np.asarray(cost.sizes[f"{split}_design_widths"], dtype=np.float64)
            if len(widths) != cost.sizes[f"{split}_frames"] or np.any((widths < 1) | (widths > p)):
                raise ValueError(f"Invalid {split} GP design sizes")
            cost._charge(
                float(sum(n * widths * (widths + 1))), "matmul", "reduced SYRK A' A", bucket
            )
            cost._charge(
                float(sum(4 * n * widths * m + 4 * widths**2 * m)),
                "matmul",
                "A' y, eigenspace solve, A @ c",
                bucket,
            )
            cost._charge(
                float(sum(9 * widths**3)),
                "linalg",
                "symmetric EVD with eigenvectors (estimate)",
                bucket,
            )
            cost._charge(
                float(sum(n * (3 * r + 5 * widths + m))),
                "elementwise",
                "gated oscillator design (estimate)",
                bucket,
            )
            cost._charge(
                len(widths) * welch_flops(n, nperseg, hop, m),
                "fft",
                "Welch PSD of residual",
                bucket,
            )
            cost._charge(
                len(widths) * m * (p + d) * (7 if split == "train" else 2),
                "elementwise",
                "standardisation",
                bucket,
            )
        return
    per_frame = (
        (
            "elementwise",
            "phase integral, design arguments and Hann weights",
            (3 * r + r * h + p + m) * n,
        ),
        ("transcendental", "design sin/cos", 2.0 * r * h * n),
        ("linalg", "lstsq gelsd (LAPACK, GVL estimate)", lstsq_flops(n, p, m)),
        ("matmul", "residual A@c", 2.0 * n * p * m),
        ("elementwise", "residual energy and rotor alignment", 6.0 * n * m + 10.0 * m * p),
        ("fft", "Welch PSD of residual", welch_flops(n, nperseg, hop, m)),
    )
    for bucket, key in (("preprocess_train", "train_frames"), ("preprocess_val", "val_frames")):
        frames = int(_s(cost, key))
        # Validation uses reduced in-band designs. Full width is an upper
        # estimate for that one-time validation cost, never charged to fitting.
        label = (
            "gp extraction (full-width upper estimate)" if key == "val_frames" else "gp extraction"
        )
        for cat, op, count in per_frame:
            cost._charge(frames * count, cat, f"{label}: {op}", bucket)
        # Train mean and standard deviation, then subtract/divide in either split.
        cost._charge(
            frames * m * (p + d) * (7 if key == "train_frames" else 2),
            "elementwise",
            "gp extraction: feature/target standardisation",
            bucket,
        )


def _gp_render(cost: Cost, rps: np.ndarray) -> None:
    m, h = int(_s(cost, "n_mics")), int(_s(cost, "n_harmonics"))
    p = int(_s(cost, "n_tasks"))
    r, t = rps.shape
    sr = int(_s(cost, "sample_rate"))
    t += 2 * math.ceil(0.1 * sr)  # LeeSettings.edge_pad_s
    min_mult = math.ceil(int(_s(cost, "render_work_sr")) / sr)
    mult = max(min_mult, 1 + math.floor((h * 2 * float(rps.max()) + sr / 2) / sr))
    tw = t * mult
    cost._charge(2.0 * r * h * tw, "transcendental", "gp render: comb sin/cos", "render")
    cost._charge(
        (r * h + 7 * r) * tw, "elementwise", "gp render: phase integral and design", "render"
    )
    cost._charge(2.0 * m * p * tw, "matmul", "gp render: comb coeffs@design", "render")
    cost._charge(m * (2.0 * rfft_flops(t) + 5.0 * t), "fft", "gp render: coloured noise", "render")
    cost._charge(float(m * t), "rng", "gp render: white noise", "render")
    taps = AA_TAPS_PER_KHZ * sr // 1000
    filt = fft_conv_flops(tw, taps * mult, m) + fft_conv_flops(t, taps, m)
    cost._charge(filt, "fft", "gp render: anti-alias FFT convolution estimate", "render")
    cost._charge(2.0 * 21 * m * t, "matmul", "gp render: resample_poly", "render")


def _proposed_prep(
    cost: Cost, _train: Mapping[str, np.ndarray], _val: Mapping[str, np.ndarray]
) -> None:
    m, nfft = int(_s(cost, "n_mics")), int(_s(cost, "n_fft"))
    numpy_stft = bool(_s(cost, "periodogram_numpy", True))
    for bucket, key in (
        ("preprocess_train", "train_frames_total"),
        ("preprocess_val", "val_frames_total"),
    ):
        if numpy_stft:
            cost._charge(
                stft_power_flops(m * int(_s(cost, key)), nfft),
                "fft",
                f"proposed: {bucket.split('_')[1]} periodograms (numpy rfft)",
                bucket,
            )
    per_cell = {
        "channel_numpy_cells": (3.0, "proposed: channel transfer / third-octave means (numpy)"),
        "wander_numpy_cells": (10.0, "proposed: wander line tracking (numpy, ~10/cell estimate)"),
        "measure_numpy_cells": (10.0, "proposed: measure() gap minima (numpy, ~10/cell estimate)"),
    }
    for key, (w, label) in per_cell.items():
        cells = int(_s(cost, key, 0))
        if cells:
            cost._charge(w * cells, "elementwise", label, "preprocess_train")


def _proposed_render(cost: Cost, rps: np.ndarray) -> None:
    """Leading terms in the v4 renderer (shaft OU, line kernel, floor, filters)."""
    m = int(_s(cost, "n_mics"))
    r, t = rps.shape
    work = int(_s(cost, "sr_work"))
    tw = t * (work // SR)
    max_rps = max(1e-6, float(rps.max()))  # SPEED_FLOOR_RPS in the renderer
    k = min(int(_s(cost, "k_max")), max(1, math.floor(0.5 * work / max_rps - 1e-9)))
    lo = min(k, max(1, math.floor(7900.0 / max_rps - 1e-9)))
    motors = int(_s(cost, "n_motor_orders"))
    # Each line sample costs 4 ops for envelope interpolation and 6 for
    # complex multiplication; the angle recurrence costs 6 per *order*.
    # Motor line samples are estimated at output rate.
    band = cost.sizes.get("line_band")
    if band:
        support = np.asarray(band["supported_aero"], dtype=bool)
        k = support.shape[1]
        motor_orders = np.asarray(band["motor_orders"], dtype=int)
        orders = np.r_[np.arange(1, k + 1), motor_orders][None, :]
        keep = np.c_[support, support[:, motor_orders - 1]]
        keep &= orders * rps.min(axis=1, keepdims=True) < band["stop_hz"]
        low = np.count_nonzero(keep & (orders * rps.max(axis=1, keepdims=True) <= band["pass_hz"]))
        high = np.count_nonzero(keep) - low
        line_samples = low * t + high * tw
        charge_high = high > 0
        cost._charge(8.0 * high * tw, "elementwise", "proposed: carrier taper estimate", "render")
    else:
        line_samples = r * ((lo + motors) * t + (k - lo) * tw)
        charge_high = lo < k
    cost._charge(
        16.0 * (line_samples + r * tw),
        "elementwise",
        "proposed render: line kernel and shaft OU",
        "render",
    )
    cost._charge(4.0 * m * line_samples, "matmul", "proposed render: line mix", "render")
    env = t // (SR // 1000) + 2
    cost._charge(16.0 * r * k * env, "elementwise", "proposed render: pedestal envelopes", "render")
    cost._charge(
        float(m * t + 2 * r * tw + 2 * r * k * env), "rng", "proposed render: draws", "render"
    )

    w = 1024  # V4_FLOOR_WOLA_FRAME, half overlap
    blocks = 1 + math.ceil((t + w) / (w // 2))
    floor = m * (2 * rfft_flops(t) + blocks * (2 * rfft_flops(w) + 6 * w))
    if m > 1:  # measured array response
        floor += m * (2 * rfft_flops(t) + 4 * t)
    cost._charge(floor, "fft", "proposed render: floor shaping, WOLA and array response", "render")
    taps = AA_TAPS_PER_KHZ * SR // 1000
    filt = fft_conv_flops(t, taps, m)
    if charge_high:
        filt += fft_conv_flops(tw, AA_TAPS_PER_KHZ * work // 1000, m)
        cost._charge(2.0 * 21 * m * t, "matmul", "proposed render: resample_poly", "render")
    cost._charge(filt, "fft", "proposed render: anti-alias FFT convolution estimate", "render")


def _eone_prep(cost: Cost, train: Mapping[str, np.ndarray], val: Mapping[str, np.ndarray]) -> None:
    for bucket, d in (("preprocess_train", train), ("preprocess_val", val)):
        n, r, t = (int(x) for x in np.asarray(d["rps"]).shape)
        cost._charge(
            n * (3.0 * r * t + r * math.ceil(t / 256) * 40 * 5.0),
            "elementwise",
            "eone: controls cumsum/frame means/knot masks (numpy)",
            bucket,
        )
    a = np.asarray(train["audio"])
    cost._charge(2.0 * a.size, "reduction", "eone: train RMS (numpy)", "preprocess_train")


def _eone_render(cost: Cost, rps: np.ndarray) -> None:
    r, t = rps.shape
    cost._charge(
        3.0 * r * t + r * math.ceil(t / 256) * 40 * 5.0,
        "elementwise",
        "eone render: controls (numpy)",
        "render",
    )
    cost._charge(float(r * (64 * 32769 + 2)), "rng", "eone render: draws (numpy)", "render")


_ANALYTIC_PREP = {"gp": _gp_prep, "proposed": _proposed_prep, "eone": _eone_prep}
_ANALYTIC_RENDER = {"gp": _gp_render, "proposed": _proposed_render, "eone": _eone_render}


# ── the per-rig ceiling ─────────────────────────────────────────────────────


def ceiling(
    receipts: Mapping[str, Mapping[str, Any] | Cost], horizons: Mapping[str, int] = HORIZONS
) -> dict[str, Any]:
    """One rig's common fitting-FLOP cap: ``max_arm(preprocess_train + horizon *
    train_epoch)``, from :class:`Cost` objects or their :meth:`Cost.record`
    receipts keyed by arm. Returns the cap, per-arm estimates and the epochs each
    arm could run under it."""
    est: dict[str, dict[str, float]] = {}
    for arm, rec in receipts.items():
        r = rec.record() if isinstance(rec, Cost) else rec
        prep, ep = float(r["flops/preprocess_train"]), float(r["flops/train_epoch"])
        est[arm] = {
            "preprocess_train": prep,
            "train_epoch": ep,
            "horizon": int(horizons[arm]),
            "estimate": prep + int(horizons[arm]) * ep,
        }
    cap = max(e["estimate"] for e in est.values())
    for e in est.values():
        e["epochs_under_cap"] = (
            math.floor((cap - e["preprocess_train"]) / e["train_epoch"])
            if e["train_epoch"] > 0
            else math.inf
        )
    return {
        "accounting": ACCOUNTING,
        "cap_flops": cap,
        "binding_arm": max(est, key=lambda a: est[a]["estimate"]),
        "arms": est,
    }
