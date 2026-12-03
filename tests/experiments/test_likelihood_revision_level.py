"""The SL level part of :mod:`experiments.likelihood_revision.level`: Kalman
NLL against the dense multivariate normal, gradients, the shape part's scale
invariance and recovery of planted AR(1) gains."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.special import digamma, polygamma

from experiments.likelihood_revision import level as LV

COMMON = (np.log(0.05), 0.4, np.log(0.08), -0.3)


def _tiny():
    """Two windows (4 and 3 frames, window ids out of order), two classes,
    line and gap chains, a chain present in one window only and missing
    observations."""
    frame_window = np.array([7, 7, 7, 7, 2, 2, 2])
    chains = [(0, 1, 0), (0, 4, 1), (1, 0, 0), (1, 2, 1)]  # kind, index, cls
    rows = []
    for q, w in enumerate(frame_window):
        for kd, ix, c in chains:
            if (kd, ix, q) in {(0, 4, 1), (1, 2, 5), (1, 2, 6), (0, 1, 4)}:
                continue  # missing observations
            if w == 2 and (kd, ix) == (1, 0):
                continue  # chain absent from window 2
            rows.append((kd, ix, q, c))
    rows.append((0, 9, 3, 1))  # a chain with one group
    kind, index, frame, cls = (np.array(a) for a in zip(*rows, strict=True))
    rng = np.random.default_rng(3)
    K = rng.uniform(2.0, 30.0, kind.size)
    S = K * np.exp(rng.normal(0.0, 0.5, kind.size))
    return kind, index, frame, cls, frame_window, K, S


def _hyper(common: bool) -> dict[str, torch.Tensor]:
    h = dict(
        sl_log_v=np.log([0.3, 0.7]),
        sl_logit_rho=np.array([1.2, -0.4]),
        sl_log_phi=np.array([0.2, -0.3]),
    )
    if common:
        h["sl_common"] = np.array(COMMON)
    return {k: torch.tensor(v, dtype=torch.float64) for k, v in h.items()}


def _dense(kind, index, frame, cls, frame_window, K, S, hyper, common, centre="mean"):
    """Per-frame ``-log p(y_q | earlier frames)`` from explicit covariances."""
    half = 0.5 if centre == "mean" else 0.0
    hp = {k: v.numpy() for k, v in hyper.items()}
    v = np.exp(hp["sl_log_v"])
    rho = 1.0 / (1.0 + np.exp(-hp["sl_logit_rho"]))
    phi = np.exp(hp["sl_log_phi"])
    y = np.log(S / K) - digamma(K) + np.log(K)
    r = phi[cls] * polygamma(1, K)
    step = np.zeros(frame_window.size, dtype=int)
    for w in np.unique(frame_window):
        idx = np.flatnonzero(frame_window == w)
        step[idx] = np.arange(idx.size)
    out = np.zeros(frame_window.size)
    for w in np.unique(frame_window):
        for kd in (0, 1):
            g = np.flatnonzero((frame_window[frame] == w) & (kind == kd))
            g = g[np.argsort(step[frame[g]], kind="stable")]
            t = step[frame[g]]
            lag = np.abs(t[:, None] - t[None, :])
            same = index[g][:, None] == index[g][None, :]
            vg, rg = v[cls[g]], rho[cls[g]]
            C = same * vg[:, None] * rg[:, None] ** lag + np.diag(r[g])
            mu = -half * vg
            if common:
                vc, rc = np.exp(COMMON[2 * kd]), 1.0 / (1.0 + np.exp(-COMMON[2 * kd + 1]))
                C = C + vc * rc**lag
                mu = mu - half * vc
            e = y[g] - mu
            prev = 0.0
            for s in range(int(t.max()) + 1 if t.size else 0):
                sel = t <= s
                n = int(sel.sum())
                if n == 0:
                    continue
                Cs = C[np.ix_(sel, sel)]
                nll = 0.5 * (
                    n * math.log(2 * math.pi)
                    + np.linalg.slogdet(Cs)[1]
                    + e[sel] @ np.linalg.solve(Cs, e[sel])
                )
                q = np.flatnonzero((frame_window == w) & (step == s))[0]
                out[q] += nll - prev
                prev = nll
    return out


@pytest.mark.parametrize("common", [False, True])
def test_kalman_matches_dense_mvn(common: bool) -> None:
    kind, index, frame, cls, fw, K, S = _tiny()
    lay = LV.build_layout(kind, index, frame, cls, fw, 2)
    hyper = _hyper(common)
    tot, per = LV.level_nll(torch.tensor(S), torch.tensor(K), lay, hyper, common=common)
    ref = _dense(kind, index, frame, cls, fw, K, S, hyper, common)
    assert per.shape == (fw.size,)
    np.testing.assert_allclose(float(tot), ref.sum(), rtol=1e-9)
    np.testing.assert_allclose(per.numpy(), ref, rtol=1e-9, atol=1e-9 * abs(ref.sum()))
    assert float(tot) == pytest.approx(float(per.sum()), rel=1e-14)


@pytest.mark.parametrize("common", [False, True])
def test_median_centre(common: bool) -> None:
    """``centre="median"``: the dense MVN with zero mean, and the mean-centred
    NLL of ``y`` shifted by each group's mean ``-v/2 (- v_c/2)``."""
    kind, index, frame, cls, fw, K, S = _tiny()
    lay = LV.build_layout(kind, index, frame, cls, fw, 2)
    hyper = _hyper(common)
    tot, per = LV.level_nll(
        torch.tensor(S), torch.tensor(K), lay, hyper, common=common, centre="median"
    )
    ref = _dense(kind, index, frame, cls, fw, K, S, hyper, common, centre="median")
    np.testing.assert_allclose(per.numpy(), ref, rtol=1e-9, atol=1e-9 * abs(ref.sum()))
    mean = -0.5 * np.exp(hyper["sl_log_v"].numpy())[cls]
    if common:
        mean = mean - 0.5 * np.exp(np.array(COMMON)[0::2])[kind]
    tot_m, per_m = LV.level_nll(
        torch.tensor(S * np.exp(mean)), torch.tensor(K), lay, hyper, common=common
    )
    assert float(tot) == pytest.approx(float(tot_m), rel=1e-12)
    np.testing.assert_allclose(per.numpy(), per_m.numpy(), rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError):
        LV.level_nll(torch.tensor(S), torch.tensor(K), lay, hyper, common=common, centre="x")


@pytest.mark.parametrize("common", [False, True])
def test_gradcheck(common: bool) -> None:
    kind, index, frame, cls, fw, K, S = _tiny()
    lay = LV.build_layout(kind, index, frame, cls, fw, 2)
    names = list(_hyper(common))
    leaves = [torch.tensor(S, requires_grad=True)] + [
        x.requires_grad_() for x in _hyper(common).values()
    ]
    Kt = torch.tensor(K)

    def f(S_, *hs):
        return LV.level_nll(S_, Kt, lay, dict(zip(names, hs, strict=True)), common=common)[1]

    assert torch.autograd.gradcheck(f, leaves, eps=1e-6, atol=1e-6, rtol=1e-5)


def test_shape_part_scale_invariance() -> None:
    rng = np.random.default_rng(0)
    skl = torch.tensor(rng.normal(size=5))
    S = torch.tensor(rng.uniform(1.0, 9.0, 5))
    K = torch.tensor(rng.uniform(2.0, 20.0, 5))
    c = 3.7
    skl2, S2 = skl.clone(), S.clone()
    skl2[2] += K[2] * math.log(c)
    S2[2] /= c
    assert float(LV.shape_part(skl2, S2, K)) == pytest.approx(
        float(LV.shape_part(skl, S, K)), rel=1e-13
    )


def _simulate(rng, n_chain, n_win, n_step, v, rho, common):
    """Gamma group totals around AR(1) log-normal gains; half the chains line
    (class 0), half gap (class 1), 5 % of the groups missing."""
    cls_of = np.repeat([0, 1], n_chain // 2)
    rows, logu = [], []
    for w in range(n_win):
        cpath = {}
        for kd in (0, 1):
            vc, rc = common[kd] if common else (0.0, 0.0)
            c = np.empty(n_step)
            c[0] = rng.normal(0.0, math.sqrt(vc))
            for t in range(1, n_step):
                c[t] = rc * c[t - 1] + rng.normal(0.0, math.sqrt(vc * (1 - rc**2)))
            cpath[kd] = c - 0.5 * vc
        for i in range(n_chain):
            k = cls_of[i]
            x = np.empty(n_step)
            x[0] = rng.normal(0.0, math.sqrt(v[k]))
            for t in range(1, n_step):
                x[t] = rho[k] * x[t - 1] + rng.normal(0.0, math.sqrt(v[k] * (1 - rho[k] ** 2)))
            x += -0.5 * v[k] + cpath[k]
            for t in range(n_step):
                if rng.uniform() < 0.05:
                    continue
                rows.append((k, i, w * n_step + t, k))
                logu.append(x[t])
    kind, index, frame, cls = (np.array(a) for a in zip(*rows, strict=True))
    K = rng.uniform(2.0, 40.0, kind.size)
    S = np.exp(np.array(logu)) * rng.gamma(K)
    fw = np.repeat(np.arange(n_win), n_step)
    return kind, index, frame, cls, fw, K, S


def _fit(kind, index, frame, cls, fw, K, S, common):
    lay = LV.build_layout(kind, index, frame, cls, fw, 2)
    init = LV.hyper_init(2, np.random.default_rng(0), common=common, from_prior=False)
    hyper = {k: torch.tensor(v, requires_grad=True) for k, v in init.items()}
    St, Kt = torch.tensor(S), torch.tensor(K)
    opt = torch.optim.LBFGS(
        list(hyper.values()), max_iter=200, line_search_fn="strong_wolfe", tolerance_grad=1e-9
    )

    def closure():
        opt.zero_grad()
        loss = LV.level_nll(St, Kt, lay, hyper, common=common)[0] + LV.hyper_neg_log_prior(
            hyper, common=common
        )
        loss.backward()
        return loss

    opt.step(closure)
    return {k: x.detach() for k, x in hyper.items()}


@pytest.mark.parametrize("common", [False, True])
def test_recovery(common: bool) -> None:
    v, rho = (0.3, 0.6), (0.7, 0.4)
    planted_c = ((0.1, 0.5), (0.15, 0.3)) if common else None
    n_win = 32 if common else 8  # v_c sees one path per (window, kind)
    rng = np.random.default_rng(11 if common else 5)
    data = _simulate(rng, 100, n_win, 32, v, rho, planted_c)
    h = _fit(*data, common)
    v_hat = torch.exp(h["sl_log_v"]).numpy()
    rho_hat = torch.sigmoid(h["sl_logit_rho"]).numpy()
    print(f"common={common}: v {v_hat}, rho {rho_hat}, phi {torch.exp(h['sl_log_phi']).numpy()}")
    np.testing.assert_allclose(v_hat, v, rtol=0.15)
    np.testing.assert_allclose(rho_hat, rho, rtol=0.15)
    if planted_c is not None:
        vc_hat = torch.exp(h["sl_common"][0::2]).numpy()
        rc_hat = torch.sigmoid(h["sl_common"][1::2]).numpy()
        print(f"  v_c {vc_hat}, rho_c {rc_hat}")
        np.testing.assert_allclose(vc_hat, [p[0] for p in planted_c], rtol=0.15)
