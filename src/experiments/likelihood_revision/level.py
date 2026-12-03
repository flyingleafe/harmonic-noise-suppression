"""The level part of the SL / SL2 arms (spec § Objectives, "SL, shape-level").

With frame-level groups ``g = (kind, index, frame)`` the gamma cell model
splits into the SHAPE part ``sum_{c in g} kappa_c log Lambda_c + K_g log S_g``
(:func:`shape_part`, unchanged when ``Lambda`` of the group is rescaled) and the
LEVEL part, the density of ``y_g = log(S_g/K_g) - psi(K_g) + log K_g = log u_g +
eps_g``, ``eps_g ~ N(0, phi psi'(K_g))`` (:func:`level_nll`).

Chains: per support window every ``(kind, index)`` with a group in at least
one frame of the window; a frame without the chain's group is a missing
observation. Without the common factor each chain is a stationary AR(1) log
gain (variance ``v``, lag-one correlation ``rho``, mean ``-v/2``, or 0 with
``centre="median"``; ``v``, ``rho`` from the chain's class, ``phi`` from each
group's class). SL2 (``common=True``) adds one AR(1) log gain ``c`` per
(window, kind), ``y_i = g_i + c_kind(i) + eps``, centred the same way.

Choices:

* A chain's class (for ``v``, ``rho``) is the most frequent class of its
  groups in the window (ties: lowest id); gap classes follow the group's mean
  frequency and can change along a chain.
* SL2 is computed exactly but not with a dense (G+2)-state filter: the two
  kinds share no latent, so each (window, kind) is independent; given the path
  ``c_{1:t}`` the chains are independent scalar Kalman filters whose
  innovations are affine in the path, so ``log p(y_{1:t})`` is the scalar
  filters' Gaussian terms plus a closed-form Gaussian integral over
  ``c_{1:t}`` (a ``t x t`` Cholesky of the AR(1) precision plus the summed
  outer products, positive definite by construction). The per-frame terms
  are the prediction-error decomposition ``-log p(y_t | y_{1:t-1})``, the same
  numbers a dense filter gives, at ``O(G t^2)`` per step instead of
  ``O(G^3)``.
* Priors are the quadratic terms only (as :meth:`.objective.Fit.neg_log_prior`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor

from . import groups as GR

__all__ = [
    "SL_COMMON_PRIOR",
    "SL_PRIOR",
    "LevelLayout",
    "build_layout",
    "derived_amplitude",
    "group_mean_log_offset",
    "hyper_init",
    "hyper_neg_log_prior",
    "level_nll",
    "shape_part",
]

_LOG2PI = math.log(2.0 * math.pi)

#: ``(mean, sd)`` of the per-class level hyperparameters.
SL_PRIOR = {
    "sl_log_v": (math.log(0.3), 1.5),
    "sl_logit_rho": (0.0, 1.5),
    "sl_log_phi": (0.0, 1.5),
}
#: ``(mean, sd)`` of ``sl_common = [log v_c line, logit rho_c line, log v_c gap,
#: logit rho_c gap]``.
SL_COMMON_PRIOR = (
    np.array([math.log(0.02), 1.0, math.log(0.02), 1.0]),
    np.array([2.0, 1.5, 2.0, 1.5]),
)


@dataclass
class LevelLayout:
    """Chains of the frame-level groups, padded into batch entries ``b = 2 w +
    kind`` (``w`` the window ordinal) of ``n_chain`` chains and ``n_step``
    frames."""

    n_frames: int
    n_class: int
    obs_group: np.ndarray  # (B, n_chain, n_step) group index, -1 missing
    chain_cls: np.ndarray  # (B, n_chain) class of the chain (0 on padding)
    chain_index: np.ndarray  # (B, n_chain) order / gap index, -1 on padding
    group_cls: np.ndarray  # (N_groups,)
    step_frame: np.ndarray  # (B, n_step) frame id, n_frames on padding
    _dev: dict[str, dict[str, Tensor]] = field(default_factory=dict, repr=False)

    @property
    def n_groups(self) -> int:
        return int(self.group_cls.size)

    def on(self, device: torch.device) -> dict[str, Tensor]:
        key = str(device)
        if key not in self._dev:
            og = torch.as_tensor(self.obs_group, device=device)
            self._dev[key] = dict(
                obs=og >= 0,
                safe=og.clamp_min(0),
                chain_cls=torch.as_tensor(self.chain_cls, device=device),
                group_cls=torch.as_tensor(self.group_cls, device=device),
                step_frame=torch.as_tensor(self.step_frame, device=device).reshape(-1),
                kind=torch.arange(self.obs_group.shape[0], device=device) % 2,
            )
        return self._dev[key]


def build_layout(
    kind: Any, index: Any, frame: Any, cls: Any, frame_window: Any, n_class: int
) -> LevelLayout:
    """Layout of the frame-level groups ``(kind, index, frame)`` with class
    ``cls``; ``frame_window`` the window id of every frame, frames in time order
    inside a window."""
    kind, index, frame, cls = (
        np.asarray(a, dtype=np.int64).ravel() for a in (kind, index, frame, cls)
    )
    fw = np.asarray(frame_window, dtype=np.int64).ravel()
    n, n_frames = kind.size, fw.size
    if not (index.size == frame.size == cls.size == n):
        raise ValueError("kind, index, frame, cls must have one entry per group")
    if n and (kind.min() < 0 or kind.max() > 1):
        raise ValueError("kind must be 0 (line) or 1 (gap)")
    if n and (cls.min() < 0 or cls.max() >= n_class):
        raise ValueError(f"cls outside [0, {n_class})")
    if n and (frame.min() < 0 or frame.max() >= n_frames):
        raise ValueError(f"frame outside [0, {n_frames})")

    _, fwin = np.unique(fw, return_inverse=True)
    n_win = int(fwin.max()) + 1 if n_frames else 0
    counts = np.bincount(fwin, minlength=n_win)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    order = np.argsort(fwin, kind="stable")
    step = np.empty(n_frames, dtype=np.int64)
    step[order] = np.arange(n_frames) - np.repeat(starts, counts)
    n_step = int(counts.max()) if n_win else 0
    n_batch = 2 * n_win
    step_frame = np.full((n_batch, n_step), n_frames, dtype=np.int64)
    for w in range(n_win):
        fr = order[starts[w] : starts[w] + counts[w]]
        step_frame[2 * w, : counts[w]] = fr
        step_frame[2 * w + 1, : counts[w]] = fr

    gb = 2 * fwin[frame] + kind
    uniq, chain_of = np.unique(np.stack([gb, index]), axis=1, return_inverse=True)
    chain_of = chain_of.ravel()
    cb, n_chains = uniq[0], uniq.shape[1]
    per_b = np.bincount(cb, minlength=n_batch)
    n_chain = max(int(per_b.max()) if n_batch else 0, 1)
    pos = np.arange(n_chains) - np.repeat(np.concatenate([[0], np.cumsum(per_b)[:-1]]), per_b)

    obs = np.full((n_batch, n_chain, n_step), -1, dtype=np.int64)
    flat = (cb[chain_of] * n_chain + pos[chain_of]) * n_step + step[frame]
    if np.unique(flat).size != n:
        raise ValueError("a (kind, index) has two groups in one frame")
    obs.reshape(-1)[flat] = np.arange(n)

    votes = np.bincount(chain_of * n_class + cls, minlength=n_chains * n_class)
    mode = votes.reshape(n_chains, n_class).argmax(1)
    chain_cls = np.zeros((n_batch, n_chain), dtype=np.int64)
    chain_index = np.full((n_batch, n_chain), -1, dtype=np.int64)
    chain_cls[cb, pos] = mode
    chain_index[cb, pos] = uniq[1]
    return LevelLayout(
        n_frames=n_frames,
        n_class=int(n_class),
        obs_group=obs,
        chain_cls=chain_cls,
        chain_index=chain_index,
        group_cls=cls,
        step_frame=step_frame,
    )


def shape_part(sum_kappa_loglam: Tensor, S: Tensor, K: Tensor) -> Tensor:
    """``sum_g [sum_{c in g} kappa_c log Lambda_c + K_g log S_g]``."""
    return (sum_kappa_loglam + K * torch.log(S)).sum()


def _ar1_precision(v: Tensor, rho: Tensor, n: int) -> Tensor:
    """``(B, n, n)`` inverse covariance of ``n`` steps of a stationary AR(1)."""
    if n == 1:
        return (1.0 / v)[:, None, None]
    q = 1.0 / (v * (1.0 - rho**2))
    interior = torch.ones(n, dtype=v.dtype, device=v.device)
    interior[0] = interior[-1] = 0.0
    d = q[:, None] * (1.0 + rho[:, None] ** 2 * interior)
    off = (-rho * q)[:, None].expand(-1, n - 1)
    return torch.diag_embed(d) + torch.diag_embed(off, offset=1) + torch.diag_embed(off, offset=-1)


def level_nll(
    S: Tensor,
    K: Tensor,
    layout: LevelLayout,
    hyper: dict[str, Tensor],
    *,
    common: bool,
    centre: str = "mean",
) -> tuple[Tensor, Tensor]:
    """Gaussian NLL of the log group totals under the AR(1) chains (plus the
    per-(window, kind) common gain if ``common``): ``(total, per-frame terms
    (n_frames,))``, the per-frame terms ``-log p(y_q | earlier frames of the
    window)`` summing to the total. ``centre``: ``"mean"`` gives every AR(1)
    log gain mean ``-v/2`` (gains of mean one); ``"median"`` mean 0 (gains of
    median one)."""
    if centre not in ("mean", "median"):
        raise ValueError(f"centre must be 'mean' or 'median', got {centre!r}")
    shift = 0.5 if centre == "mean" else 0.0
    dev, dt = S.device, S.dtype
    L = layout.on(dev)
    obs, safe = L["obs"], L["safe"]
    K = K.to(device=dev, dtype=dt)
    y_g = torch.log(S / K) - torch.digamma(K) + torch.log(K)
    r_g = torch.exp(hyper["sl_log_phi"])[L["group_cls"]] * torch.polygamma(1, K)
    v = torch.exp(hyper["sl_log_v"])[L["chain_cls"]]  # (B, G)
    rho = torch.sigmoid(hyper["sl_logit_rho"])[L["chain_cls"]]
    y = y_g[safe] + (shift * v)[..., None]  # centred on the chain mean
    r = torch.where(obs, r_g[safe], torch.ones((), dtype=dt, device=dev))
    n_batch, n_chain, n_step = obs.shape
    if common:
        sc = hyper["sl_common"]
        vc = torch.exp(sc[0::2])[L["kind"]]  # (B,)
        rc = torch.sigmoid(sc[1::2])[L["kind"]]
        y = y + (shift * vc)[:, None, None]
        log_vc, log_qc = torch.log(vc), torch.log(vc * (1.0 - rc**2))
        b = y.new_zeros(n_batch, n_chain, 0)  # path coefficients of the predicted mean
        A = y.new_zeros(n_batch, 0, 0)
        h = y.new_zeros(n_batch, 0)
        c_prev = y.new_zeros(n_batch)
        ones = y.new_ones(n_batch, n_chain, 1)
    a = torch.zeros_like(v)
    P = v
    zero = torch.zeros((), dtype=dt, device=dev)
    steps = []
    for t in range(n_step):
        m, rt = obs[:, :, t], r[:, :, t]
        Sv = P + rt
        kg = torch.where(m, P / Sv, zero)
        al = torch.where(m, y[:, :, t] - a, zero)
        term = torch.where(m, 0.5 * (_LOG2PI + torch.log(Sv) + al**2 / Sv), zero).sum(1)
        if common:
            beta = torch.cat([b, ones], 2)
            ws = torch.where(m, 1.0 / Sv, zero)
            A = (
                torch.nn.functional.pad(A, (0, 1, 0, 1))
                + (beta * ws[..., None]).transpose(1, 2) @ beta
            )
            h = torch.nn.functional.pad(h, (0, 1)) + ((ws * al)[..., None] * beta).sum(1)
            Lc = torch.linalg.cholesky(_ar1_precision(vc, rc, t + 1) + A)
            z = torch.linalg.solve_triangular(Lc, h[..., None], upper=False)
            c_part = (
                -0.5 * (log_vc + t * log_qc)
                - torch.log(torch.diagonal(Lc, dim1=1, dim2=2)).sum(1)
                + 0.5 * (z**2).sum((1, 2))
            )
            term = term - (c_part - c_prev)
            c_prev = c_part
            b = rho[..., None] * torch.cat([b * (1.0 - kg)[..., None], -kg[..., None]], 2)
        steps.append(term)
        a = rho * (a + kg * al)
        P = rho**2 * torch.where(m, P * rt / Sv, P) + v * (1.0 - rho**2)
    per_step = torch.stack(steps, 1) if steps else y.new_zeros(n_batch, 0)
    per_frame = y.new_zeros(layout.n_frames + 1).index_add(0, L["step_frame"], per_step.reshape(-1))
    per_frame = per_frame[: layout.n_frames]
    return per_frame.sum(), per_frame


def group_mean_log_offset(layout: LevelLayout, hyper: dict[str, Tensor], *, common: bool) -> Tensor:
    """``(N_groups,)`` ``(v + v_c)/2`` per frame-level group, ``v`` of its chain's
    class and ``v_c`` of its (window, kind) common gain (``common`` only): the log
    of the mean of a median-one log-normal gain, so a ``centre="median"`` fit's
    expected group power times ``exp`` of it is the mean power, and
    ``level_nll(S exp(-offset), centre="mean")`` equals ``level_nll(S,
    centre="median")``. Uses exactly :func:`level_nll`'s chains and classes."""
    dev = hyper["sl_log_v"].device
    L = layout.on(dev)
    v = torch.exp(hyper["sl_log_v"])[L["chain_cls"]]  # (B, n_chain)
    if common:
        v = v + torch.exp(hyper["sl_common"][0::2])[L["kind"]][:, None]
    obs = L["obs"]
    out = v.new_zeros(layout.n_groups)
    out[L["safe"][obs]] = (0.5 * v)[..., None].expand_as(obs)[obs]
    return out


def hyper_neg_log_prior(hyper: dict[str, Tensor], *, common: bool) -> Tensor:
    """Quadratic prior terms of the level hyperparameters."""
    out = torch.stack(
        [0.5 * (((hyper[k] - mu) / sd) ** 2).sum() for k, (mu, sd) in SL_PRIOR.items()]
    ).sum()
    if common:
        x = hyper["sl_common"]
        mu, sd = (torch.as_tensor(a, dtype=x.dtype, device=x.device) for a in SL_COMMON_PRIOR)
        out = out + 0.5 * (((x - mu) / sd) ** 2).sum()
    return out


def hyper_init(
    n_class: int, rng: np.random.Generator, *, common: bool, from_prior: bool
) -> dict[str, np.ndarray]:
    """Start values: the prior means, or one draw from the priors."""
    items: dict[str, tuple[np.ndarray, np.ndarray]] = {
        k: (np.full(n_class, mu), np.full(n_class, sd)) for k, (mu, sd) in SL_PRIOR.items()
    }
    if common:
        items["sl_common"] = SL_COMMON_PRIOR
    return {
        k: (rng.normal(mu, sd) if from_prior else np.array(mu, dtype=np.float64)).astype(np.float64)
        for k, (mu, sd) in items.items()
    }


def _np(x: Any) -> np.ndarray:
    if isinstance(x, Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def derived_amplitude(hyper: dict[str, Any], shares_sq_sum: Any, hop_s: float) -> dict[str, Any]:
    """The amplitude process of every line class (:data:`.groups.ORDER_GROUPS`):
    ``sigma2_A = v / (4 sum_r w_r^2)``, ``gamma_A_hz = -ln rho / (2 pi hop)``."""
    n_line = len(GR.ORDER_GROUPS)
    v = np.exp(_np(hyper["sl_log_v"])[:n_line])
    rho = 1.0 / (1.0 + np.exp(-_np(hyper["sl_logit_rho"])[:n_line]))
    return dict(
        classes=list(GR.CLASS_NAMES[:n_line]),
        v=v,
        rho=rho,
        sigma2_A=v / (4.0 * _np(shares_sq_sum)),
        gamma_A_hz=-np.log(rho) / (2.0 * math.pi * float(hop_s)),
    )
