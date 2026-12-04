"""The objectives of :mod:`experiments.likelihood_revision.objective`: closed forms
against brute-force integrals, limits, and gradients on a tiny synthetic pool."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import integrate
from scipy.special import gammaln
from torch import Tensor

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import objective as OB

T = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64))  # noqa: E731


def _cw_closed(kap, lam, obs, nu):
    s, k = float(np.sum(kap * obs / lam)), float(np.sum(kap))
    term = float(OB.cw_group_term(T([s]), T([k]), T([math.log(nu)]))[0])
    return float(np.sum(kap * np.log(lam))) + term


def test_cw_matches_numeric_integral() -> None:
    rng = np.random.default_rng(0)
    kap = np.array([0.7, 1.3, 0.4, 2.0])
    lam = rng.uniform(0.5, 2.0, 4)
    obs = lam * rng.gamma(kap, 1.0 / kap) * 1.4  # a group gain of ~1.4
    nu = 3.0

    def integrand(y: float) -> float:  # y = log u
        u = math.exp(y)
        cells = np.sum(
            kap * np.log(kap) - kap * np.log(u * lam) + (kap - 1) * np.log(obs)
            - kap * obs / (u * lam) - gammaln(kap)
        )  # fmt: skip
        prior = nu * math.log(nu) - gammaln(nu) - (nu + 1) * y - nu / u
        return math.exp(cells + prior + y)  # du = u dy

    val, _ = integrate.quad(integrand, -12, 12, limit=400, epsabs=0, epsrel=1e-12)
    const = np.sum(kap * np.log(kap) + (kap - 1) * np.log(obs) - gammaln(kap))
    assert -math.log(val) == pytest.approx(_cw_closed(kap, lam, obs, nu) - const, rel=1e-9)


def test_cw_nu_to_infinity_is_o1() -> None:
    kap = np.array([0.5, 1.5, 0.25])
    lam = np.array([1.0, 2.0, 0.5])
    obs = np.array([1.3, 0.7, 0.2])
    o1 = float(np.sum(kap * (obs / lam + np.log(lam))))
    errs = [abs(_cw_closed(kap, lam, obs, nu) - o1) for nu in (1e4, 1e6, 1e8)]
    assert errs[2] < 1e-7 and errs[1] < errs[0]


def _t_g(s, k, nu, log_c):
    return k * log_c + k * math.log(nu) + (nu + k) * math.log1p(s / (math.exp(log_c) * nu))


def test_cw2_matches_quadrature() -> None:
    s = np.array([3.5, 1.2, 6.0])
    k = np.array([3.0, 2.0, 4.5])
    nu = np.array([4.0, 4.0, 20.0])
    sig = 0.3
    bk = torch.tensor([0, 0, 0])
    got = float(OB.cw2_block_term(T(s), T(k), T(np.log(nu)), bk, 1, T([math.log(sig)]))[0])

    def integrand(y: float) -> float:
        dens = math.exp(-0.5 * ((y + 0.5 * sig**2) / sig) ** 2) / (sig * math.sqrt(2 * math.pi))
        return dens * math.exp(-sum(_t_g(a, b, c, y) for a, b, c in zip(s, k, nu, strict=True)))

    val, _ = integrate.quad(integrand, -3, 3, limit=400, epsabs=0, epsrel=1e-12)
    assert got == pytest.approx(-math.log(val), rel=1e-6)


def test_cw2_small_sigma_is_cw() -> None:
    rng = np.random.default_rng(1)
    k = rng.uniform(5, 500, 40)
    s = k * rng.uniform(0.7, 1.4, 40)
    log_nu = np.log(rng.uniform(2, 300, 40))
    bk = torch.as_tensor(rng.integers(0, 3, 40))
    cw = float(OB.cw_group_term(T(s), T(k), T(log_nu)).sum())
    cw2 = float(OB.cw2_block_term(T(s), T(k), T(log_nu), bk, 3, T([math.log(1e-3)] * 3)).sum())
    lg = float((torch.lgamma(torch.exp(T(log_nu)) + T(k)) - torch.lgamma(torch.exp(T(log_nu))))
               .sum())  # fmt: skip
    # cw2_block_term leaves out -[lgamma(nu+K) - lgamma(nu)], which cw_group_term carries
    assert cw2 - lg == pytest.approx(cw, rel=1e-6)


# ── a tiny real pool (stub windows, 4 orders) ──


def _stub_windows(case: str, split: str) -> list[D.Window]:
    rng = np.random.default_rng(0 if split == "fit" else 1)
    n = D.SR
    starts = (10.0, 20.0) if split == "fit" else (30.0,)
    out = []
    for i, s in enumerate(starts):
        rps = np.stack([np.full(n, f) for f in (70.0, 71.0, 72.5, 69.0)])
        lines = sum(
            0.1 / k * np.sin(2 * np.pi * k * np.cumsum(rps[r]) / D.SR + r)
            for r in range(4)
            for k in range(1, 5)
        )
        audio = np.stack([lines + 0.01 * rng.standard_normal(n) for _ in range(2)])
        tag = "fit" if split == "fit" else "holdout"
        name = f"FLY018_{tag}{i + 1}@{s:.3f}+1"
        out.append(D.Window(case, split, "FLY018", s, 1.0, D.SR, audio, rps, name))
    return out


@pytest.fixture(scope="module")
def tiny_case():
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "_nov_windows", _stub_windows)
    mp.setattr(D, "K_CAP", 4)
    try:
        yield D.build_case("nov18", "fit", device="cpu")
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def relative_qsl(tiny_case):
    return OB.start_relative_qsl(tiny_case)


#: A QSL dispersion record with every class's phi distinct.
_QSL = dict(phi=np.linspace(1.0, 25.0, 13).tolist())


@pytest.mark.parametrize("arm", OB.ARMS)
def test_gradient_matches_finite_differences(tiny_case, relative_qsl, arm: str) -> None:
    """Every arm, with frozen dispersions for the QSL arms."""
    spec = OB.ARM_SPEC[arm]
    qsl = relative_qsl if spec["start_relative"] else (_QSL if spec["qsl"] else None)
    fit = OB.Fit(tiny_case, arm, qsl=qsl)
    names = [n for n, _ in fit.names()]
    assert ("log_nu" in names) == OB.ARM_SPEC[arm]["cw"]
    assert ("log_sigma_c" in names) == (arm == "CW2")
    if "log_sigma_c" in names:
        assert names[-2:] == ["log_nu", "log_sigma_c"]
    x0 = fit.get_flat()
    x0 = x0 + 0.05 * torch.randn(
        x0.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(2)
    )
    fit.set_flat(x0)
    f0, g = fit.value_and_grad()
    assert f0 == pytest.approx(fit.value(), rel=1e-12)
    rng = torch.Generator().manual_seed(3)
    for _ in range(2):
        d = torch.randn(x0.shape, dtype=torch.float64, generator=rng)
        d = d / d.norm()
        h = 1e-5
        fit.set_flat(x0 + h * d)
        fp = fit.value()
        fit.set_flat(x0 - h * d)
        fm = fit.value()
        fd = (fp - fm) / (2 * h)
        assert fd == pytest.approx(float(g @ d), rel=2e-4, abs=1e-6 * abs(f0))
    fit.set_flat(x0)
    bg = fit.block_grads()
    assert bg.shape == (fit.groups.n_blocks, x0.numel())
    assert torch.allclose(
        bg.sum(0) + fit.prior_grad(), g, rtol=1e-9, atol=1e-9 * float(g.abs().max())
    )
    assert fit.block_ids().shape == (tiny_case.batch.power.shape[1],)
    assert fit.prior_var().shape == x0.shape


def test_o0_is_the_incumbent_objective(tiny_case) -> None:
    from experiments.noise_model import flight_v4 as FV

    fit = OB.Fit(tiny_case, "O0")
    ref = FV.FlightV4Model(tiny_case.data, tiny_case.measured, free_phase_pedestal=True)
    assert fit.value() == pytest.approx(
        float(ref.objective(tiny_case.batch, grad=False)), rel=1e-10
    )


def test_payload_roundtrip(tiny_case) -> None:
    for arm in ("CW2", "CWu", "SL2"):
        fit = OB.Fit(tiny_case, arm)
        x = fit.get_flat() + 0.1
        fit.set_flat(x)
        pay = fit.payload()
        assert pay["schema"] == "noise-v4-fit/3" and pay["arm"] == arm
        assert bool(pay["nu"]) == (arm != "SL2") and bool(pay["sl"]) == (arm == "SL2")
        back = OB.Fit.from_payload(tiny_case, arm, pay)
        assert back.value() == pytest.approx(fit.value(), rel=1e-8)
        mm = fit.expected_mic_mean()
        assert mm.shape == tiny_case.batch.power.shape[1:]
    sl = OB.Fit(tiny_case, "SL").sl_amplitude()
    assert {"sigma2_A", "gamma_A_hz", "hop_s", "sum_w2", "wander_held", "hyper"} <= set(sl)
    assert sl["hop_s"] == pytest.approx(4 * 512 / 16000)


# ── pinned speed laws ──

_PRIOR_CENTRES = dict(alpha_a=5.5, alpha_m=0.0, b0=3.0, b1=0.5, a_sigma=1.0, s=2.5e-3)


def _laws(fit) -> dict[str, float]:
    v = fit.model.values()
    return {k: float(v[k]) for k in _PRIOR_CENTRES}


@pytest.mark.parametrize("arm", ["O0p", "SL2p", "SL2up"])
def test_pinned_laws_survive_an_optimiser_step(tiny_case, arm: str) -> None:
    from experiments.likelihood_revision import optim as OP

    assert pytest.approx(_PRIOR_CENTRES, rel=1e-15) == OB.PINNED_LAWS
    base = OB.Fit(tiny_case, arm[:-1])
    fit = OB.Fit(tiny_case, arm, init=OP.restart_init(tiny_case, arm, 1))
    assert fit.names() == [n for n in base.names() if n[0] not in OB.PINNED_KEYS]
    x0 = fit.get_flat()
    assert fit.prior_var().shape == x0.shape
    assert fit.block_grads().shape == (fit.groups.n_blocks, x0.numel())
    _, g = fit.value_and_grad()
    opt = torch.optim.SGD([x := x0.clone().requires_grad_(True)], lr=1e-2 / float(g.norm()))
    x.grad = g.clone()
    opt.step()
    fit.set_flat(x.detach())
    assert not torch.equal(fit.get_flat(), x0)
    assert _laws(fit) == pytest.approx(_PRIOR_CENTRES, rel=1e-12, abs=1e-15)


def test_sl2p_is_sl2_restricted_to_the_free_coordinates(tiny_case, monkeypatch) -> None:
    """SL2 cannot decode b0 = 3, b1 = 0.5 exactly (the low-edge exponent is
    negative), so SL2's floor exponents are held there by patching the decoder."""
    pin = OB.Fit(tiny_case, "SL2p")
    x = pin.get_flat()
    x = x + 0.05 * torch.randn(
        x.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(4)
    )
    pin.set_flat(x)
    monkeypatch.setattr(
        OB.V4,
        "floor_exponents",
        lambda u_lo, u_hi: (u_lo * 0.0 + OB.PINNED_LAWS["b0"], u_hi * 0.0 + OB.PINNED_LAWS["b1"]),
    )
    ref = OB.Fit(tiny_case, "SL2")
    free_x, i = {}, 0
    for k, n in pin.names():
        free_x[k], i = x[i : i + n], i + n
    pc = OB.pinned_coords("SL2")
    ref.set_flat(
        torch.cat([free_x[k] if k in free_x else T(pc[k]).reshape(-1) for k, _ in ref.names()])
    )
    assert _laws(ref) == pytest.approx(_laws(pin), rel=1e-12, abs=1e-15)
    free = torch.cat(
        [torch.full((n,), k not in OB.PINNED_KEYS, dtype=torch.bool) for k, n in ref.names()]
    )
    f_pin, g_pin = pin.value_and_grad()
    f_ref, g_ref = ref.value_and_grad()
    assert f_pin == pytest.approx(f_ref, rel=1e-12)
    assert torch.allclose(g_pin, g_ref[free], rtol=1e-10, atol=1e-12 * float(g_ref.abs().max()))
    b_ref = ref.block_grads()[:, free]
    assert torch.allclose(
        pin.block_grads(), b_ref, rtol=1e-10, atol=1e-12 * float(b_ref.abs().max())
    )


def test_pinned_payload_carries_the_pinned_laws(tiny_case) -> None:
    for arm in ("O0p", "SL2up", "SL2zp"):
        fit = OB.Fit(tiny_case, arm)
        fit.set_flat(fit.get_flat() + 0.1)
        pay = fit.payload()
        pr = pay["params"]
        got = dict(
            alpha_a=pr["alpha_aero"], alpha_m=pr["alpha_motor"], b0=pr["floor"]["b0"],
            b1=pr["floor"]["b1"], a_sigma=pr["shaft"]["a_sigma"], s=pr["floor"]["static_rel"],
        )  # fmt: skip
        got = {k: float(np.asarray(v)) for k, v in got.items()}
        assert got == pytest.approx(_PRIOR_CENTRES, rel=1e-12, abs=1e-15)
        assert pay["arm"] == arm and pay["pinned"]["coords"] == list(OB.PINNED_KEYS)
        assert pay["pinned"]["laws"] == pytest.approx(_PRIOR_CENTRES, rel=1e-15)
        assert (pay["sl"] or {}).get("centre") == {"SL2up": "mean", "SL2zp": "median"}.get(arm)
        back = OB.Fit.from_payload(tiny_case, arm, pay)
        assert back.value() == pytest.approx(fit.value(), rel=1e-8)


def test_sl_level_gradient_matches_o1() -> None:
    """With v -> 1e-8 and phi = 1 the SL level part's gradient in a common level
    shift of the model equals O1's (the gamma level score) within 10 % for
    K_g >= 5, in expectation over gamma group totals."""
    from experiments.likelihood_revision import level as LV

    rng = np.random.default_rng(4)
    n = 4000
    k = rng.uniform(5.0, 40.0, n)
    s_true = rng.gamma(k, 1.0)  # S_g / u ~ Gamma(K, 1) at the true level
    layout = LV.build_layout(np.zeros(n), np.arange(n), np.zeros(n), np.zeros(n), [0], 13)
    hyper = {
        "sl_log_v": torch.full((13,), math.log(1e-8), dtype=torch.float64),
        "sl_logit_rho": torch.zeros(13, dtype=torch.float64),
        "sl_log_phi": torch.zeros(13, dtype=torch.float64),
    }
    for delta in (0.1, -0.1):  # the model is e^delta too high
        d = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
        s = T(s_true) * torch.exp(-d)
        nll, _ = LV.level_nll(s, T(k), layout, hyper, common=False)
        (g_sl,) = torch.autograd.grad(nll, d)
        g_o1 = float(np.sum(k - s_true * math.exp(-delta)))  # d/dd [K d + S e^-d]
        assert float(g_sl) == pytest.approx(g_o1, rel=0.1)


# ── QSL ──


def _perturbed(fit, seed: int = 5):
    x = fit.get_flat()
    return x + 0.05 * torch.randn(
        x.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)
    )


@pytest.mark.parametrize("pair", [("QSL", "O1"), ("QSLp", "O1")])
def test_qsl_with_eta_one_is_o1(tiny_case, pair, monkeypatch) -> None:
    """eta = 1: objective, gradient and block gradients equal O1's (QSLp against
    O1 restricted to its free coordinates, the floor exponents held at the pins)."""
    arm, base = pair
    q = OB.Fit(tiny_case, arm, qsl=dict(phi=[1.0] * 13))
    x = _perturbed(q)
    q.set_flat(x)
    if arm == "QSLp":
        monkeypatch.setattr(
            OB.V4,
            "floor_exponents",
            lambda u_lo, u_hi: (
                u_lo * 0.0 + OB.PINNED_LAWS["b0"], u_hi * 0.0 + OB.PINNED_LAWS["b1"]
            ),
        )  # fmt: skip
    ref = OB.Fit(tiny_case, base)
    free_x, i = {}, 0
    for k, n in q.names():
        free_x[k], i = x[i : i + n], i + n
    pc = OB.pinned_coords(base)
    ref.set_flat(
        torch.cat([free_x[k] if k in free_x else T(pc[k]).reshape(-1) for k, _ in ref.names()])
    )
    free = torch.cat([torch.full((n,), k in free_x, dtype=torch.bool) for k, n in ref.names()])
    f_q, g_q = q.value_and_grad()
    f_r, g_r = ref.value_and_grad()
    assert f_q == pytest.approx(f_r, rel=1e-9)
    assert torch.allclose(g_q, g_r[free], rtol=1e-9, atol=1e-9 * float(g_r.abs().max()))
    b_r = ref.block_grads()[:, free]
    assert torch.allclose(q.block_grads(), b_r, rtol=1e-9, atol=1e-9 * float(b_r.abs().max()))


def test_qsl_record_payload_and_pilot(tiny_case) -> None:
    with pytest.raises(ValueError, match="needs qsl"):
        OB.Fit(tiny_case, "QSLp")
    with pytest.raises(ValueError, match=">= 1"):
        OB.Fit(tiny_case, "QSL", qsl=dict(phi=[0.5] * 13))
    with pytest.raises(ValueError, match="takes no qsl"):
        OB.Fit(tiny_case, "O1", qsl=_QSL)
    pilot = OB.Fit(tiny_case, "O0p")
    assert OB.pilot_arm(pilot.payload()) == "O0p"
    rec = OB.measure_qsl(pilot)
    assert len(rec["phi"]) == 13 and min(rec["phi"]) >= 1.0
    fit = OB.Fit(tiny_case, "QSLp", qsl=dict(rec, pilot_unit="u"))
    fit.set_flat(_perturbed(fit))
    pay = fit.payload()
    assert pay["qsl"]["pilot_unit"] == "u"
    assert pay["qsl"]["eta"] == pytest.approx([1.0 / p for p in rec["phi"]], rel=1e-15)
    back = OB.Fit.from_payload(tiny_case, "QSLp", pay)
    assert back.value() == pytest.approx(fit.value(), rel=1e-10)


def test_qslpw_is_qslp_at_the_held_widths(tiny_case) -> None:
    """QSLpw equals QSLp at common natural values (QSLp's ``u_W`` at the held
    widths): objective, and gradient / block gradients restricted to QSLpw's
    free coordinates (``u_W`` and the pinned laws out)."""
    q = OB.Fit(tiny_case, "QSLpw", qsl=_QSL)
    x = _perturbed(q)
    q.set_flat(x)
    ref = OB.Fit(tiny_case, "QSLp", qsl=_QSL)
    names_q = [k for k, _ in q.names()]
    assert "u_W" not in names_q and "u_s2P" in names_q and "log_sigma_nu" in names_q
    assert names_q == [k for k, _ in ref.names() if k != "u_W"]
    free_x, i = {}, 0
    for k, n in q.names():
        free_x[k], i = x[i : i + n], i + n
    u_w = q.model.params["u_W"].detach().reshape(-1)
    ref.set_flat(torch.cat([free_x.get(k, u_w) for k, _ in ref.names()]))
    k_max = int(tiny_case.data.k_max)
    assert torch.allclose(ref.model.width_phase(), T(OB.held_width(k_max)), rtol=1e-13)
    free = torch.cat([torch.full((n,), k != "u_W", dtype=torch.bool) for k, n in ref.names()])
    f_q, g_q = q.value_and_grad()
    f_r, g_r = ref.value_and_grad()
    assert f_q == pytest.approx(f_r, rel=1e-10)
    assert torch.allclose(g_q, g_r[free], rtol=1e-8, atol=1e-9 * float(g_r.abs().max()))
    b_r = ref.block_grads()[:, free]
    assert torch.allclose(q.block_grads(), b_r, rtol=1e-8, atol=1e-9 * float(b_r.abs().max()))


def test_qslpw_held_width_invariant(tiny_case) -> None:
    """The actual ``W_phi`` stays at the held values through a step, the payload
    round trip and the restarts (whose variances are QSLp's draws)."""
    from experiments.likelihood_revision import optim as OP

    k_max = int(tiny_case.data.k_max)
    held = OB.held_width(k_max)
    assert held == pytest.approx(np.full(k_max, 6.94 * 0.6744897501960817), rel=1e-15)
    fit = OB.Fit(tiny_case, "QSLpw", qsl=_QSL)
    np.testing.assert_array_equal(fit.model.width_phase().detach().numpy(), held)
    fit.set_flat(_perturbed(fit))
    fit.value_and_grad()
    np.testing.assert_array_equal(fit.model.width_phase().detach().numpy(), held)
    pay = fit.payload()
    np.testing.assert_array_equal(pay["params"]["pedestal"]["width_phase_hz"], held)
    hw = pay["held_width"]
    assert hw["width_phase_hz"] == held.tolist() and hw["measured"] is False
    assert hw["rule"] == OB.HELD_WIDTH_RULE and "u_W" in pay["pinned"]["coords"]
    assert OB.Fit(tiny_case, "QSLp", qsl=_QSL).payload()["held_width"] is None
    back = OB.Fit.from_payload(tiny_case, "QSLpw", pay)
    np.testing.assert_array_equal(back.model.width_phase().detach().numpy(), held)
    assert back.value() == pytest.approx(fit.value(), rel=1e-12)
    for r in (1, 2):
        init = OP.restart_init(tiny_case, "QSLpw", r)
        f_r = OB.Fit(tiny_case, "QSLpw", init=init, qsl=_QSL)
        np.testing.assert_array_equal(f_r.model.width_phase().detach().numpy(), held)
        base = OP.restart_init(tiny_case, "QSLp", r)
        assert base is not None and init is not None
        np.testing.assert_array_equal(init["u_s2P"], base["u_s2P"])
        assert not np.allclose(base["u_W"], init["u_W"])


@pytest.mark.parametrize("blades,nonblade", [(2, [0, 2]), (3, [0, 1, 3])])
def test_parity_width_changes_the_mean_through_nonblade_pedestals(
    tiny_case, blades, nonblade
) -> None:
    from dataclasses import replace

    from experiments.likelihood_revision import optim as OP

    case = replace(tiny_case, data=replace(tiny_case.data, blades=blades))
    qsl = OB.start_relative_qsl(case)
    natural = OB.natural_start(case)
    width = OB.held_width(int(case.data.k_max))
    width[nonblade] = 19.910885360030825
    natural.update(W=width, s2P=np.array([0.65, 0.34, 1.3, 1.1]))
    init = OB.coords_from_natural(natural, "QSLp")
    parent = OB.Fit(case, "QSLrelpw", init=init, qsl=qsl)
    trial = OB.Fit(case, "QSLrelpwParity", init=init, qsl=qsl)
    explicit = OB.Fit(case, "QSLp", init=init, qsl=qsl)
    torch.testing.assert_close(trial.get_flat(), parent.get_flat(), rtol=0, atol=0)
    np.testing.assert_array_equal(trial.model.width_phase().numpy(), width)
    got, original = trial.expected_mic_mean(), parent.expected_mic_mean()
    assert float((got - original).abs().max()) > 1e-4 * float(original.max())
    torch.testing.assert_close(
        got, explicit.expected_mic_mean(), rtol=1e-11, atol=1e-12 * float(got.max())
    )
    blade = np.arange(1, width.size + 1) % blades == 0
    with torch.no_grad():
        assert torch.equal(trial.model.pedestal()[blade], parent.model.pedestal()[blade])
    a, b = (OP.restart_init(case, arm, 1) for arm in (parent.arm, trial.arm))
    assert a is not None and b is not None
    np.testing.assert_array_equal(a["u_s2P"], b["u_s2P"])
    restarted = OB.Fit(case, "QSLp", init=b, qsl=qsl)
    torch.testing.assert_close(restarted.model.width_phase(), T(width), rtol=1e-14, atol=0)


def test_relative_qsl_is_train_only_and_takes_no_step(tiny_case, relative_qsl, monkeypatch) -> None:
    from dataclasses import replace

    from experiments.likelihood_revision import optim as OP

    ref = OB.Fit(tiny_case, "O0p").get_flat()
    totals = OB.Fit.frame_totals
    observed = []

    def forbid(*args, **kwargs):
        raise AssertionError("the weight estimator must not take optimizer steps")

    def observe(fit, *, kappa=False):
        assert fit.case is tiny_case and fit.arm == "O0p" and kappa
        torch.testing.assert_close(fit.get_flat(), ref, rtol=0, atol=0)
        t = totals(fit, kappa=kappa)
        observed.append(t)
        return t

    monkeypatch.setattr(OP, "run", forbid)
    monkeypatch.setattr(OB.Fit, "set_flat", forbid)
    monkeypatch.setattr(OB.Fit, "value_and_grad", forbid)
    monkeypatch.setattr(OB.Fit, "value", forbid)
    monkeypatch.setattr(OB.Fit, "frame_totals", observe)
    with pytest.raises(ValueError, match="fit split"):
        OB.start_relative_qsl(replace(tiny_case, split="heldout"))
    rec = OB.start_relative_qsl(tiny_case)
    assert len(observed) == 1
    assert rec == relative_qsl
    t = observed[0]
    cols = tuple(t[k] for k in ("S", "K", "kind", "index", "cls", "window", "block"))
    norm = OB.GR.quasi_dispersion(*cols, estimator="normalized")
    assert all(rec[k] == v for k, v in norm.items())
    assert rec["legacy"] == OB.GR.quasi_dispersion(*cols)
    assert rec["pilot_optimizer_evaluations"] == 0
    assert not {"pilot_unit", "pilot_payload_sha256"} & rec.keys()


def test_relative_qsl_preserves_frozen_target(tiny_case, relative_qsl, monkeypatch) -> None:
    from dataclasses import replace

    from experiments.likelihood_revision import optim as OP

    ref = OB.Fit(tiny_case, "QSLpw", qsl=dict(phi=relative_qsl["phi"]))
    fit = OB.Fit(tiny_case, "QSLrelpw", qsl=relative_qsl)
    assert fit.names() == ref.names()
    assert fit.pinned == ref.pinned
    torch.testing.assert_close(fit.get_flat(), ref.get_flat(), rtol=0, atol=0)
    assert _laws(fit) == _laws(ref)
    torch.testing.assert_close(fit.model.width_phase(), ref.model.width_phase(), rtol=0, atol=0)
    a = OP.restart_init(tiny_case, "QSLpw", 1)
    b = OP.restart_init(tiny_case, "QSLrelpw", 1)
    assert a is not None and b is not None and a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    x = _perturbed(fit)
    ref.set_flat(x)
    fit.set_flat(x)
    f, g = fit.value_and_grad()
    f_ref, g_ref = ref.value_and_grad()
    assert f == f_ref
    torch.testing.assert_close(g, g_ref, rtol=0, atol=0)
    pay = fit.payload()
    assert pay["qsl"] == relative_qsl
    assert pay["qsl"] is not fit.qsl and pay["qsl"]["legacy"] is not relative_qsl["legacy"]

    def forbid(*args, **kwargs):
        raise AssertionError("replaying fitted weights must not measure frame totals")

    monkeypatch.setattr(OB.Fit, "frame_totals", forbid)
    heldout = D.build_case("nov18", "heldout", device="cpu")
    replay = OB.Fit.from_payload(heldout, "QSLrelpw", pay)
    assert replay.qsl == relative_qsl and replay.mean_power_factor() is None
    assert math.isfinite(replay.data_value())
    with pytest.raises(ValueError, match="normalized_start"):
        OB.Fit.from_payload(heldout, "QSLrelpw", ref.payload())
    with pytest.raises(ValueError, match="normalized_start"):
        OB.Fit(replace(tiny_case, case="nov22"), "QSLrelpw", qsl=relative_qsl)
    bad = dict(relative_qsl, phi=[p * 2 for p in relative_qsl["phi"]])
    with pytest.raises(ValueError, match="fingerprint"):
        OB.Fit(tiny_case, "QSLrelpw", qsl=bad)
    with pytest.raises(ValueError, match="frozen weights"):
        OB.Fit.from_payload(heldout, "QSLrelpw", pay, qsl=bad)


@pytest.mark.parametrize("eta", [1.0, 0.1, 0.01])
def test_qsl_free_scale_is_stationary_at_whittle_level(eta: float) -> None:
    """One group, one free scale u (L -> u L): the QSL objective is stationary
    (and minimal) where S_g = K_g, for any eta."""
    from scipy.optimize import minimize_scalar

    rng = np.random.default_rng(6)
    kap = T(rng.uniform(0.2, 1.5, 12))
    lam = T(rng.uniform(0.5, 2.0, 12))
    obs = lam * T(rng.gamma(kap.numpy(), 1.0 / kap.numpy())) * 1.7
    k = kap.sum()
    e = torch.tensor(eta, dtype=torch.float64)

    def j(log_u: Tensor) -> Tensor:
        lu = lam * torch.exp(log_u)
        s = (kap * obs / lu).sum()
        return (kap * torch.log(lu)).sum() + OB.qsl_group_term(s, k, e)

    def s_of(log_u: float) -> float:
        return float((kap * obs / (lam * math.exp(log_u))).sum())

    res = minimize_scalar(lambda v: float(j(torch.tensor(v, dtype=torch.float64))),
                          bracket=(-3.0, 3.0), tol=1e-12)  # fmt: skip
    assert s_of(res.x) == pytest.approx(float(k), rel=1e-6)
    u_star = torch.tensor(math.log(s_of(0.0) / float(k)), dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad(j(u_star), u_star)
    assert abs(float(g)) < 1e-12 * float(k)
    assert s_of(float(u_star)) == pytest.approx(float(k), rel=1e-12)
