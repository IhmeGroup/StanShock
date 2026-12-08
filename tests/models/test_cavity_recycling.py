"""Tests for the cavity PaSR particle container and recycling (issue #129, Stage 2).

No mixing or chemistry here: these exercise the particle ensemble, the
lifetime-based inflow/outflow, mass conservation of recycling, the equivalence of
exponential lifetimes to random replacement, and exact save/restore.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from cantera import Solution

from stanshock.models.cavity.pasr import (
    InflowStream,
    ParticleEnsemble,
    Recycler,
    increment_age,
)
from stanshock.models.cavity.rtd import ExponentialRTD, InverseGaussianRTD
from stanshock.physics.cantera_interface import CanteraInterface
from stanshock.system.backend import Array

data_dir = Path(__file__).resolve().parent / ".." / ".." / "data"
MECH = data_dir / "mechanisms" / "h2_boivin_9sp_12r_mod.yaml"

FUEL_DEF = {"H2": 1.0, "N2": 1.0}
OX_DEF = {"O2": 0.21, "N2": 0.79}


def _physics() -> CanteraInterface:
    gas = Solution(MECH)
    return CanteraInterface(gas, ox_def=OX_DEF, fuel_def=FUEL_DEF)


def _stream_mass_fractions(
    gas: Solution, comp: dict[str, float], temperature: float
) -> Array:
    gas.TPX = temperature, 101325.0, comp
    return gas.Y.copy()


def _nonpremixed_streams(
    physics: CanteraInterface, phi_global: float
) -> tuple[list[InflowStream], float]:
    """Fuel/oxidizer streams whose flow-weighted mean mixture fraction is Zeq."""
    gas = physics.gas
    y_fuel = _stream_mass_fractions(gas, FUEL_DEF, 300.0)
    y_ox = _stream_mass_fractions(gas, OX_DEF, 300.0)
    gas.set_equivalence_ratio(phi_global, FUEL_DEF, OX_DEF)
    z_eq = float(physics.get_bilger_mixture_fraction(gas.Y[None, :])[0])
    streams = [
        InflowStream(enthalpy=0.0, mass_fractions=y_fuel, flow=z_eq, name="fuel"),
        InflowStream(
            enthalpy=0.0, mass_fractions=y_ox, flow=1.0 - z_eq, name="oxidizer"
        ),
    ]
    return streams, z_eq


def _seed_composition(ensemble: ParticleEnsemble, y: Array) -> None:
    ensemble.mass_fractions[:] = y[None, :]


def test_increment_age() -> None:
    ensemble = ParticleEnsemble(10, 3)
    increment_age(ensemble, 1.5)
    increment_age(ensemble, 0.5)
    assert np.allclose(ensemble.age, 2.0)


def test_no_recycle_when_particles_are_young() -> None:
    physics = _physics()
    ensemble = ParticleEnsemble(1000, physics.gas.n_species)
    rtd = ExponentialRTD(mean=2.0e-3)
    recycler = Recycler(rtd)
    rng = np.random.default_rng(1)
    recycler.initialize(ensemble, rng)
    streams, _ = _nonpremixed_streams(physics, 1.0)
    # First step with a tiny dt: ages are still ~0, so essentially nothing exits.
    increment_age(ensemble, 1.0e-9)
    result = recycler.step(ensemble, streams, rng)
    assert result.n_recycled == 0
    assert result.mass_out == 0.0


def test_mass_leaving_equals_mass_entering() -> None:
    physics = _physics()
    n = 2000
    ensemble = ParticleEnsemble(n, physics.gas.n_species)
    _seed_composition(ensemble, _stream_mass_fractions(physics.gas, OX_DEF, 300.0))
    rtd = ExponentialRTD(mean=2.0e-3)
    recycler = Recycler(rtd)
    rng = np.random.default_rng(7)
    recycler.initialize(ensemble, rng)
    streams, _ = _nonpremixed_streams(physics, 1.0)

    dt = 2.0e-3 / 100
    total_before = ensemble.total_mass
    for _ in range(500):
        result = recycler.step(ensemble, streams, rng)
        # Equal masses: departed mass is exactly n_recycled * particle_mass.
        assert result.mass_out == pytest.approx(result.n_recycled * 1.0)
        # Total reactor mass is unchanged (recycling replaces mass one-for-one).
        assert ensemble.total_mass == pytest.approx(total_before)
        increment_age(ensemble, dt)


def test_exponential_recycle_rate_matches_random_replacement() -> None:
    # Bonanni's random-replacement rule recycles ~ n*dt/tau particles per step.
    # Lifetime-based recycling with an exponential RTD must match that rate,
    # demonstrating the equivalence.
    physics = _physics()
    n = 20000
    tau = 2.0e-3
    dt = tau / 200
    ensemble = ParticleEnsemble(n, physics.gas.n_species)
    recycler = Recycler(ExponentialRTD(mean=tau))
    rng = np.random.default_rng(3)
    recycler.initialize(ensemble, rng)
    streams, _ = _nonpremixed_streams(physics, 1.0)

    # Discard a burn-in so the age distribution reaches steady state.
    n_burn, n_measure = 400, 600
    for _ in range(n_burn):
        recycler.step(ensemble, streams, rng)
        increment_age(ensemble, dt)
    recycled = 0
    for _ in range(n_measure):
        recycled += recycler.step(ensemble, streams, rng).n_recycled
        increment_age(ensemble, dt)

    mean_per_step = recycled / n_measure
    expected = n * dt / tau
    assert mean_per_step == pytest.approx(expected, rel=0.05)


def test_realized_residence_time_matches_rtd_mean() -> None:
    physics = _physics()
    n = 20000
    rtd = InverseGaussianRTD(mean=1.5e-3, skewness=1.0)
    dt = rtd.mean / 400  # small, so the quantization bias (~dt/2) is tiny
    ensemble = ParticleEnsemble(n, physics.gas.n_species)
    recycler = Recycler(rtd)
    rng = np.random.default_rng(11)
    recycler.initialize(ensemble, rng)
    streams, _ = _nonpremixed_streams(physics, 1.0)

    residence_times: list[float] = []
    for step in range(3000):
        exiting = ensemble.age >= ensemble.lifetime
        if step > 500:  # record realized residence after burn-in
            residence_times.extend(ensemble.age[exiting].tolist())
        recycler.step(ensemble, streams, rng)
        increment_age(ensemble, dt)

    mean_residence = float(np.mean(residence_times))
    # Realized residence is in [lifetime, lifetime+dt); mean ~ rtd.mean + dt/2.
    assert mean_residence == pytest.approx(rtd.mean, rel=0.03)


def test_steady_mean_mixture_fraction_equals_inflow() -> None:
    physics = _physics()
    n = 8000
    ensemble = ParticleEnsemble(n, physics.gas.n_species)
    _seed_composition(ensemble, _stream_mass_fractions(physics.gas, OX_DEF, 300.0))
    tau = 2.0e-3
    recycler = Recycler(ExponentialRTD(mean=tau))
    rng = np.random.default_rng(5)
    recycler.initialize(ensemble, rng)
    streams, z_eq = _nonpremixed_streams(physics, 1.0)

    dt = tau / 100
    z_means: list[float] = []
    for step in range(3000):
        recycler.step(ensemble, streams, rng)
        increment_age(ensemble, dt)
        if step > 1500:  # after many residence times, time-average the mean Z
            z = physics.get_bilger_mixture_fraction(ensemble.mass_fractions)
            z_means.append(float(np.mean(z)))

    assert float(np.mean(z_means)) == pytest.approx(z_eq, abs=0.003)


def test_injector_selection_proportional_to_flow() -> None:
    physics = _physics()
    n = 40000
    ensemble = ParticleEnsemble(n, physics.gas.n_species)
    y_a = _stream_mass_fractions(physics.gas, FUEL_DEF, 300.0)
    y_b = _stream_mass_fractions(physics.gas, OX_DEF, 300.0)
    y_c = _stream_mass_fractions(physics.gas, {"N2": 1.0}, 300.0)
    flows = np.array([0.2, 0.3, 0.5])
    streams = [
        InflowStream(enthalpy=0.0, mass_fractions=y_a, flow=flows[0]),
        InflowStream(enthalpy=0.0, mass_fractions=y_b, flow=flows[1]),
        InflowStream(enthalpy=0.0, mass_fractions=y_c, flow=flows[2]),
    ]
    recycler = Recycler(ExponentialRTD(mean=2.0e-3))
    rng = np.random.default_rng(9)
    recycler.initialize(ensemble, rng)

    dt = 2.0e-3 / 50
    for _ in range(2000):  # long enough that every particle has been recycled
        recycler.step(ensemble, streams, rng)
        increment_age(ensemble, dt)

    assert np.all(ensemble.inj_id >= 0)
    frac = np.array([np.mean(ensemble.inj_id == i) for i in range(3)])
    assert np.allclose(frac, flows, atol=0.01)


def test_variable_mass_outflow_is_mass_weighted() -> None:
    # Two particles with unequal mass exit on the same step; the reported
    # outflow composition must be mass-weighted.
    ns = 3
    ensemble = ParticleEnsemble(2, ns)
    ensemble.mass[:] = [1.0, 3.0]
    ensemble.mass_fractions[0] = [1.0, 0.0, 0.0]
    ensemble.mass_fractions[1] = [0.0, 1.0, 0.0]
    ensemble.enthalpy[:] = [100.0, 300.0]
    ensemble.age[:] = 1.0
    ensemble.lifetime[:] = 0.5  # both exit

    recycler = Recycler(ExponentialRTD(mean=1.0))
    stream = InflowStream(
        enthalpy=0.0, mass_fractions=np.array([0.0, 0.0, 1.0]), flow=1.0
    )
    result = recycler.step(ensemble, [stream], np.random.default_rng(0))

    assert result.n_recycled == 2
    assert result.mass_out == pytest.approx(4.0)
    assert result.mean_composition_out == pytest.approx([0.25, 0.75, 0.0])
    assert result.mean_enthalpy_out == pytest.approx((1 * 100 + 3 * 300) / 4)


def test_ensemble_save_restore_roundtrip(tmp_path: Path) -> None:
    ensemble = ParticleEnsemble(50, 4)
    rng = np.random.default_rng(0)
    ensemble.enthalpy[:] = rng.random(50)
    ensemble.mass_fractions[:] = rng.random((50, 4))
    ensemble.mass[:] = rng.random(50) + 0.5
    ensemble.age[:] = rng.random(50)
    ensemble.lifetime[:] = rng.random(50)
    ensemble.lifetime[0] = np.inf  # exercise inf round-trip
    ensemble.inj_id[:] = rng.integers(-1, 3, size=50)
    ensemble.n_recycles[:] = rng.integers(0, 10, size=50)

    path = tmp_path / "ensemble.npz"
    ensemble.save(path)
    restored = ParticleEnsemble.restore(path)

    for name in ParticleEnsemble._ARRAY_FIELDS:
        assert np.array_equal(getattr(ensemble, name), getattr(restored, name))
        assert getattr(ensemble, name).dtype == getattr(restored, name).dtype


def test_recycling_is_reproducible_with_seed() -> None:
    physics = _physics()
    streams, _ = _nonpremixed_streams(physics, 1.0)

    def run() -> ParticleEnsemble:
        ensemble = ParticleEnsemble(1000, physics.gas.n_species)
        recycler = Recycler(ExponentialRTD(mean=2.0e-3))
        rng = np.random.default_rng(1234)
        recycler.initialize(ensemble, rng)
        for _ in range(300):
            recycler.step(ensemble, streams, rng)
            increment_age(ensemble, 2.0e-3 / 50)
        return ensemble

    a = run()
    b = run()
    assert np.array_equal(a.inj_id, b.inj_id)
    assert np.array_equal(a.n_recycles, b.n_recycles)
    assert np.array_equal(a.age, b.age)
    assert np.array_equal(a.lifetime, b.lifetime)
