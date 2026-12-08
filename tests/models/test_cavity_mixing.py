"""Tests for the cavity PaSR mixing models (issue #129, Stage 3).

A passive scalar is carried in the enthalpy slot (the mixing models treat ``[h,
Y]`` identically, so enthalpy is a convenient tracer).  These tests check:

* mixing alone decays scalar variance as ``exp(-t/tau_mix)`` for IEM and the
  variance-convention modified Curl, and at ``(2/3)/tau_mix`` for Bonanni's
  convention (independent confirmation of the derived factor);
* mixing + recycling gives the steady variance of Bonanni Eq. (6);
* mixing conserves the mean scalar;
* mixing keeps every scalar within the range of the initial values;
* the fractional pair-count accumulator is unbiased.
"""

from __future__ import annotations

import numpy as np
import pytest

from stanshock.models.cavity.mixing import IEM, MixingModel, ModifiedCurl
from stanshock.models.cavity.pasr import (
    InflowStream,
    ParticleEnsemble,
    Recycler,
    increment_age,
)
from stanshock.models.cavity.rtd import ExponentialRTD


def _two_delta_scalar(n: int, rng: np.random.Generator) -> np.ndarray:
    """A mean-0.5 field: half the particles at 0, half at 1 (variance 0.25)."""
    x = np.zeros(n, dtype=np.float64)
    x[rng.permutation(n)[: n // 2]] = 1.0
    return x


def _fitted_decay_rate(
    model: MixingModel,
    *,
    tau_mix: float,
    dt: float,
    n: int = 20000,
    seed: int = 1,
    n_efold: float = 2.5,
) -> float:
    """Fit the scalar-variance decay rate (per unit tau_mix) for mixing alone."""
    rng = np.random.default_rng(seed)
    enthalpy = _two_delta_scalar(n, rng)
    mass_fractions = np.zeros((n, 1), dtype=np.float64)
    mass = np.ones(n, dtype=np.float64)

    times = []
    log_var = []
    n_steps = int(n_efold * tau_mix / dt)
    for step in range(n_steps):
        model.mix(enthalpy, mass_fractions, mass, dt, tau_mix, rng)
        times.append((step + 1) * dt)
        log_var.append(np.log(np.var(enthalpy)))

    slope = np.polyfit(times, log_var, 1)[0]
    return float(-slope * tau_mix)  # rate in units of 1/tau_mix


def test_iem_decays_variance_at_one_over_tau_mix() -> None:
    rate = _fitted_decay_rate(IEM(), tau_mix=1.0e-3, dt=1.0e-3 / 400)
    assert rate == pytest.approx(1.0, rel=0.03)


def test_modified_curl_variance_convention_decays_at_one_over_tau_mix() -> None:
    rate = _fitted_decay_rate(
        ModifiedCurl(convention="variance"), tau_mix=1.0e-3, dt=1.0e-3 / 200
    )
    assert rate == pytest.approx(1.0, rel=0.05)


def test_modified_curl_bonanni_convention_decays_at_two_thirds() -> None:
    # Independent confirmation of the derived (2/3)/tau_mix rate for Bonanni's
    # N*dt/tau_mix pair rule.
    rate = _fitted_decay_rate(
        ModifiedCurl(convention="bonanni"), tau_mix=1.0e-3, dt=1.0e-3 / 200
    )
    assert rate == pytest.approx(2.0 / 3.0, rel=0.05)


@pytest.mark.parametrize("model_factory", [IEM, lambda: ModifiedCurl("variance")])
def test_mixing_conserves_mean(model_factory) -> None:
    model = model_factory()
    rng = np.random.default_rng(2)
    n = 5000
    enthalpy = rng.random(n)
    mass_fractions = np.abs(rng.random((n, 3)))
    mass = rng.random(n) + 0.5
    mean_h_before = np.average(enthalpy, weights=mass)
    mean_Y_before = np.average(mass_fractions, axis=0, weights=mass)
    for _ in range(50):
        model.mix(enthalpy, mass_fractions, mass, 1.0e-4, 1.0e-3, rng)
    assert np.average(enthalpy, weights=mass) == pytest.approx(mean_h_before)
    assert np.average(mass_fractions, axis=0, weights=mass) == pytest.approx(
        mean_Y_before
    )


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.0, 4.0])
def test_mixing_plus_recycling_steady_variance_eq6(ratio: float) -> None:
    # Bonanni Eq. (6): steady scalar variance = zeta(1-zeta)/(1 + tau_res/tau_mix)
    # for a bimodal (0/1) inflow of mean zeta, exponential residence time.
    n = 20000
    zeta = 0.3
    tau_mix = 1.0e-3
    tau_res = ratio * tau_mix
    dt = tau_mix / 50

    rng = np.random.default_rng(100)
    ensemble = ParticleEnsemble(n, 1)
    ensemble.enthalpy[:] = (rng.random(n) < zeta).astype(np.float64)
    recycler = Recycler(ExponentialRTD(mean=tau_res))
    recycler.initialize(ensemble, rng)
    mixing = IEM()
    streams = [
        InflowStream(enthalpy=1.0, mass_fractions=np.zeros(1), flow=zeta, name="hot"),
        InflowStream(
            enthalpy=0.0, mass_fractions=np.zeros(1), flow=1.0 - zeta, name="cold"
        ),
    ]

    variances: list[float] = []
    n_steps = 6000
    for step in range(n_steps):
        recycler.step(ensemble, streams, rng)
        mixing.mix(
            ensemble.enthalpy, ensemble.mass_fractions, ensemble.mass, dt, tau_mix, rng
        )
        increment_age(ensemble, dt)
        if step > n_steps // 2:
            variances.append(float(np.var(ensemble.enthalpy)))

    steady = float(np.mean(variances))
    expected = zeta * (1.0 - zeta) / (1.0 + tau_res / tau_mix)
    assert steady == pytest.approx(expected, rel=0.06)


def test_modified_curl_pair_accumulator_is_unbiased() -> None:
    # A rate giving a fractional number of pairs per call must average correctly
    # over many calls thanks to the carried remainder.
    n = 1000
    tau_mix = 1.0
    dt = 0.0007  # n*dt/tau_mix = 0.7 pairs per call (variance conv -> 1.05)
    model = ModifiedCurl(convention="bonanni")
    rng = np.random.default_rng(0)
    enthalpy = rng.random(n)
    mass_fractions = np.zeros((n, 1))
    mass = np.ones(n)

    total_pairs = 0
    n_calls = 5000
    for _ in range(n_calls):
        before = model._pair_remainder
        model.mix(enthalpy, mass_fractions, mass, dt, tau_mix, rng)
        after = model._pair_remainder
        total_pairs += round(before + n * dt / tau_mix - after)
    expected = n_calls * n * dt / tau_mix
    assert total_pairs == pytest.approx(expected, rel=0.01)


def test_modified_curl_reset_and_state_roundtrip() -> None:
    model = ModifiedCurl(convention="variance")
    rng = np.random.default_rng(0)
    enthalpy = rng.random(1000)
    mass_fractions = np.zeros((1000, 1))
    mass = np.ones(1000)
    model.mix(enthalpy, mass_fractions, mass, 3.0e-4, 1.0e-3, rng)
    state = model.get_state()
    model.reset()
    assert model.get_state()["pair_remainder"] == 0.0
    model.set_state(state)
    assert model.get_state() == state


@pytest.mark.parametrize(
    "model",
    [IEM(), ModifiedCurl(convention="variance"), ModifiedCurl(convention="bonanni")],
    ids=["iem", "curl-variance", "curl-bonanni"],
)
def test_mixing_stays_bounded(model: MixingModel) -> None:
    """Mixing never moves a scalar outside the range of the initial values.

    The sub-step is large (``dt = tau_mix / 2``) so that many particles are
    drawn into more than one modified-Curl pair per call.  Each pair move must
    act on current values; summing moves computed from the same starting values
    would let such a particle overshoot (e.g. a negative mass fraction).
    """
    rng = np.random.default_rng(3)
    n = 2000
    tau_mix = 1.0e-3
    mass = np.ones(n)
    for _ in range(50):
        y0 = rng.random(n)
        enthalpy = np.zeros(n)
        mass_fractions = np.column_stack([y0, 1.0 - y0])
        lower = mass_fractions.min(axis=0)
        upper = mass_fractions.max(axis=0)
        model.mix(enthalpy, mass_fractions, mass, 0.5 * tau_mix, tau_mix, rng)
        assert np.all(mass_fractions.min(axis=0) >= lower - 1.0e-12)
        assert np.all(mass_fractions.max(axis=0) <= upper + 1.0e-12)
        np.testing.assert_allclose(mass_fractions.sum(axis=1), 1.0, atol=1.0e-12)


def test_invalid_convention_raises() -> None:
    with pytest.raises(ValueError, match="convention"):
        ModifiedCurl(convention="nonsense")
