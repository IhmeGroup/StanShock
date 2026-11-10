"""Tests for the full cavity PaSR (issue #129, Stage 4).

Covers the ``advance`` contract, conservation (elements and enthalpy per
reaction; mass in == mass out; conserved mean mixture fraction), the
perfectly-stirred-reactor limit, Favre statistics, and exact save/restore with
fixed-seed reproducibility.  Sizes are kept small because each particle requires
a stiff constant-pressure integration per reaction sub-step.
"""

from __future__ import annotations

from pathlib import Path

import cantera as ct
import numpy as np
import pytest
from cantera import Solution

from stanshock.models.cavity.mixing import IEM, ModifiedCurl
from stanshock.models.cavity.pasr import InflowStream, PartiallyStirredReactor
from stanshock.models.cavity.rtd import ExponentialRTD
from stanshock.physics.cantera_interface import CanteraInterface
from stanshock.system.backend import Array

data_dir = Path(__file__).resolve().parent / ".." / ".." / "data"
MECH = str(data_dir / "mechanisms" / "h2_boivin_9sp_12r_mod.yaml")

FUEL = {"H2": 1.0, "N2": 1.0}
OX = {"O2": 0.21, "N2": 0.79}
P_ATM = 101325.0


def _physics() -> CanteraInterface:
    return CanteraInterface(Solution(MECH), ox_def=OX, fuel_def=FUEL)


def _premixed_stream(
    physics: CanteraInterface, phi: float, temperature: float
) -> InflowStream:
    gas = physics.gas
    gas.set_equivalence_ratio(phi, FUEL, OX)
    gas.TP = temperature, P_ATM
    return InflowStream(
        enthalpy=float(gas.enthalpy_mass), mass_fractions=gas.Y.copy(), flow=1.0
    )


def _nonpremixed_streams(
    physics: CanteraInterface, phi: float
) -> tuple[list[InflowStream], float]:
    gas = physics.gas
    gas.TPX = 300.0, P_ATM, FUEL
    fuel = InflowStream(
        enthalpy=float(gas.enthalpy_mass), mass_fractions=gas.Y.copy(), flow=0.0
    )
    gas.TPX = 300.0, P_ATM, OX
    ox = InflowStream(
        enthalpy=float(gas.enthalpy_mass), mass_fractions=gas.Y.copy(), flow=0.0
    )
    gas.set_equivalence_ratio(phi, FUEL, OX)
    z_eq = float(physics.get_bilger_mixture_fraction(gas.Y[None, :])[0])
    fuel.flow = z_eq
    ox.flow = 1.0 - z_eq
    return [fuel, ox], z_eq


def test_advance_before_init_raises() -> None:
    physics = _physics()
    reactor = PartiallyStirredReactor(
        physics,
        ExponentialRTD(2.0e-3),
        IEM(),
        pressure=P_ATM,
        tau_mix=0.7e-3,
        n_particles=10,
    )
    with pytest.raises(RuntimeError, match="initialized"):
        reactor.advance(1.0e-5, P_ATM, [_premixed_stream(physics, 1.0, 300.0)])


def test_advance_returns_sensible_result() -> None:
    physics = _physics()
    reactor = PartiallyStirredReactor(
        physics,
        ExponentialRTD(2.0e-3),
        ModifiedCurl("variance"),
        pressure=P_ATM,
        tau_mix=0.7e-3,
        n_particles=40,
        seed=0,
    )
    reactor.initialize_bonanni(phi_global=1.0)
    streams, _ = _nonpremixed_streams(physics, 1.0)
    dt = 2.0e-3 / 40
    total_recycled = 0
    for _ in range(30):
        result = reactor.advance(dt, P_ATM, streams)
        assert result.n_recycled >= 0
        assert result.mass_out == pytest.approx(result.n_recycled * 1.0)
        assert result.mean_composition_out.shape == (physics.gas.n_species,)
        total_recycled += result.n_recycled
    assert total_recycled > 0  # recycling did happen over 30 steps


def test_reaction_conserves_elements_and_enthalpy() -> None:
    physics = _physics()
    reactor = PartiallyStirredReactor(
        physics,
        ExponentialRTD(2.0e-3),
        IEM(),
        pressure=P_ATM,
        tau_mix=0.7e-3,
        n_particles=30,
        seed=1,
    )
    reactor.initialize_bonanni(phi_global=1.0)

    gas = physics.gas
    elements = gas.element_names

    def elemental_fractions(mass_fractions: Array) -> Array:
        out = np.zeros((mass_fractions.shape[0], len(elements)))
        for ip in range(mass_fractions.shape[0]):
            gas.TPY = 1000.0, P_ATM, mass_fractions[ip]
            out[ip] = [gas.elemental_mass_fraction(e) for e in elements]
        return out

    h_before = reactor.ensemble.enthalpy.copy()
    elem_before = elemental_fractions(reactor.ensemble.mass_fractions)
    z_before = reactor.mixture_fractions().copy()
    reactor._react(1.0e-5)
    elem_after = elemental_fractions(reactor.ensemble.mass_fractions)
    z_after = reactor.mixture_fractions()

    # Enthalpy is held fixed by construction (adiabatic constant-pressure).
    assert np.array_equal(reactor.ensemble.enthalpy, h_before)
    # Reaction conserves each element's mass fraction per particle.
    assert np.allclose(elem_after, elem_before, atol=1.0e-10)
    # The Bilger mixture fraction is a conserved scalar under reaction.
    assert np.allclose(z_after, z_before, atol=1.0e-10)
    # Mass fractions still sum to one.
    assert np.allclose(reactor.ensemble.mass_fractions.sum(axis=1), 1.0, atol=1.0e-8)


def test_mass_conservation_over_run() -> None:
    # Mass leaving equals mass entering: the reactor's total mass is unchanged
    # over a full run with mixing and chemistry active.  (The steady mean
    # mixture fraction equal to the inflow value is covered, at large particle
    # count, in the recycling tests; here Z-conservation is checked exactly,
    # per particle, under reaction in test_reaction_conserves_*.)
    physics = _physics()
    reactor = PartiallyStirredReactor(
        physics,
        ExponentialRTD(2.0e-3),
        ModifiedCurl("variance"),
        pressure=P_ATM,
        tau_mix=0.7e-3,
        n_particles=80,
        seed=4,
    )
    streams, _ = _nonpremixed_streams(physics, 1.0)
    reactor.initialize_equilibrium(phi_global=1.0)

    total_mass = reactor.ensemble.total_mass
    dt = 2.0e-3 / 50
    for _ in range(40):
        result = reactor.advance(dt, P_ATM, streams)
        assert reactor.ensemble.total_mass == pytest.approx(total_mass)
        assert result.mass_out == pytest.approx(result.n_recycled * 1.0)


def _cantera_psr_temperature(phi: float, t_in: float, tau_res: float) -> float:
    """Steady temperature of a constant-pressure perfectly stirred reactor."""
    gas = Solution(MECH)
    gas.set_equivalence_ratio(phi, FUEL, OX)
    gas.TP = t_in, P_ATM
    inlet = ct.Reservoir(gas, clone=False)
    gas.equilibrate("HP")
    combustor = ct.IdealGasConstPressureReactor(gas, clone=False)
    exhaust = ct.Reservoir(gas, clone=False)
    mfc = ct.MassFlowController(
        inlet, combustor, mdot=lambda _t: combustor.mass / tau_res
    )
    ct.PressureController(combustor, exhaust, primary=mfc)
    net = ct.ReactorNet([combustor])
    net.advance_to_steady_state()
    return float(combustor.T)


def test_perfectly_stirred_limit() -> None:
    # With an exponential RTD and very fast mixing, the PaSR mean temperature
    # approaches a Cantera perfectly stirred reactor at the same residence time.
    # Tolerance is 5%: finite particle count, finite mixing rate and discrete
    # time stepping all introduce small departures from the ideal limit.
    phi, t_in, tau_res = 1.0, 600.0, 2.0e-3
    reference = _cantera_psr_temperature(phi, t_in, tau_res)

    physics = _physics()
    reactor = PartiallyStirredReactor(
        physics,
        ExponentialRTD(tau_res),
        IEM(),
        pressure=P_ATM,
        tau_mix=tau_res / 40,  # very fast mixing
        n_particles=40,
        seed=2,
        dt_sub_target=1.0e9,  # one mixing+reaction sub-step per macro step
    )
    reactor.initialize_equilibrium(phi_global=phi)
    stream = _premixed_stream(physics, phi, t_in)

    dt = tau_res / 25
    temps = []
    for step in range(220):
        reactor.advance(dt, P_ATM, [stream])
        if step > 150:
            temps.append(reactor.favre_mean("T"))

    assert float(np.mean(temps)) == pytest.approx(reference, rel=0.05)


def test_favre_statistics_and_snapshot() -> None:
    physics = _physics()
    reactor = PartiallyStirredReactor(
        physics,
        ExponentialRTD(2.0e-3),
        IEM(),
        pressure=P_ATM,
        tau_mix=0.7e-3,
        n_particles=30,
        seed=3,
    )
    reactor.initialize_bonanni(phi_global=1.0)

    assert reactor.favre_variance("T") >= 0.0
    assert 0.0 <= reactor.favre_mean("Z") <= 1.0
    with pytest.raises(ValueError, match="Unknown field"):
        reactor.favre_mean("bogus")

    snap = reactor.snapshot()
    for key in (
        "temperature",
        "density",
        "mixture_fraction",
        "enthalpy",
        "mass_fractions",
        "age",
    ):
        assert key in snap
    assert snap["temperature"].shape == (30,)
    assert snap["mass_fractions"].shape == (30, physics.gas.n_species)


def _run_reactor(seed: int, n_steps: int) -> PartiallyStirredReactor:
    physics = _physics()
    reactor = PartiallyStirredReactor(
        physics,
        ExponentialRTD(2.0e-3),
        ModifiedCurl("variance"),
        pressure=P_ATM,
        tau_mix=0.7e-3,
        n_particles=30,
        seed=seed,
    )
    reactor.initialize_bonanni(phi_global=1.0)
    streams, _ = _nonpremixed_streams(physics, 1.0)
    for _ in range(n_steps):
        reactor.advance(2.0e-3 / 40, P_ATM, streams)
    return reactor


def test_fixed_seed_is_reproducible() -> None:
    a = _run_reactor(seed=123, n_steps=25)
    b = _run_reactor(seed=123, n_steps=25)
    assert np.allclose(a.ensemble.enthalpy, b.ensemble.enthalpy, rtol=0, atol=0)
    assert np.allclose(
        a.ensemble.mass_fractions, b.ensemble.mass_fractions, rtol=0, atol=0
    )
    assert np.array_equal(a.ensemble.inj_id, b.ensemble.inj_id)
    assert a.favre_mean("T") == b.favre_mean("T")


def test_save_restore_roundtrips_exactly(tmp_path: Path) -> None:
    physics = _physics()
    reactor = PartiallyStirredReactor(
        physics,
        ExponentialRTD(2.0e-3),
        ModifiedCurl("variance"),
        pressure=P_ATM,
        tau_mix=0.7e-3,
        n_particles=30,
        seed=7,
    )
    reactor.initialize_bonanni(phi_global=1.0)
    streams, _ = _nonpremixed_streams(physics, 1.0)
    dt = 2.0e-3 / 40
    for _ in range(20):
        reactor.advance(dt, P_ATM, streams)

    path = tmp_path / "reactor.npz"
    reactor.save(path)

    # The restored state must equal the saved state exactly (bit for bit).
    restored = PartiallyStirredReactor.restore(
        path, _physics(), ExponentialRTD(2.0e-3), ModifiedCurl("variance")
    )
    for name in (
        "enthalpy",
        "mass_fractions",
        "mass",
        "age",
        "lifetime",
        "inj_id",
        "n_recycles",
    ):
        assert np.array_equal(
            getattr(restored.ensemble, name), getattr(reactor.ensemble, name)
        )
    assert restored.rng.bit_generator.state == reactor.rng.bit_generator.state
    assert restored.mixing.get_state() == reactor.mixing.get_state()

    # Continuing from the restored state reproduces the original.  Enthalpy and
    # bookkeeping are driven only by the (restored) RNG and so match exactly;
    # composition carries ULP-level noise from the stiff chemistry integrator, so
    # it is compared with a tight relative tolerance.
    for _ in range(15):
        reactor.advance(dt, P_ATM, streams)
        restored.advance(dt, P_ATM, streams)

    assert np.array_equal(restored.ensemble.enthalpy, reactor.ensemble.enthalpy)
    assert np.array_equal(restored.ensemble.inj_id, reactor.ensemble.inj_id)
    assert np.array_equal(restored.ensemble.age, reactor.ensemble.age)
    assert np.array_equal(restored.ensemble.n_recycles, reactor.ensemble.n_recycles)
    assert np.allclose(
        restored.ensemble.mass_fractions,
        reactor.ensemble.mass_fractions,
        rtol=1.0e-8,
        atol=1.0e-10,
    )
    assert restored.favre_mean("T") == pytest.approx(
        reactor.favre_mean("T"), rel=1.0e-6
    )


class _BrokenNet:
    """Stands in for a reused ReactorNet left unusable by an earlier failure."""

    initial_time = 0.0

    def reinitialize(self) -> None:
        pass

    def advance(self, _time: float) -> None:
        msg = "integrator left in a bad state"
        raise ct.CanteraError(msg)


def _reacting_reactor(n: int) -> PartiallyStirredReactor:
    """A reactor whose parcels are hot unburnt mixture, so chemistry visibly acts."""
    physics = _physics()
    reactor = PartiallyStirredReactor(
        physics,
        ExponentialRTD(2.0e-3),
        IEM(),
        pressure=P_ATM,
        tau_mix=0.7e-3,
        n_particles=n,
        seed=1,
    )
    gas = physics.gas
    gas.set_equivalence_ratio(1.0, FUEL, OX)
    gas.TP = 1500.0, P_ATM
    reactor.initialize_from_state(np.full(n, gas.enthalpy_mass), np.tile(gas.Y, (n, 1)))
    return reactor


def test_reaction_recovers_from_a_broken_reactor() -> None:
    # A failure must not silently disable chemistry for the parcels after it:
    # the reactor is rebuilt, the parcel retried, and results match a clean run.
    n = 8
    reference = _reacting_reactor(n)
    broken = _reacting_reactor(n)
    y_initial = broken.ensemble.mass_fractions.copy()
    broken._net = _BrokenNet()

    reference._react(1.0e-5)
    broken._react(1.0e-5)

    assert broken.reaction_recoveries == 1
    assert broken.reaction_failures == 0
    assert not np.allclose(broken.ensemble.mass_fractions, y_initial)  # chemistry acted
    assert np.allclose(
        broken.ensemble.mass_fractions,
        reference.ensemble.mass_fractions,
        rtol=1.0e-6,
        atol=1.0e-10,
    )


def test_reaction_skips_a_parcel_that_fails_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 5
    reactor = _reacting_reactor(n)
    y_initial = reactor.ensemble.mass_fractions.copy()
    rebuild = reactor._build_chemistry

    def rebuild_still_broken() -> None:
        rebuild()
        reactor._net = _BrokenNet()

    monkeypatch.setattr(reactor, "_build_chemistry", rebuild_still_broken)
    reactor._net = _BrokenNet()
    reactor._react(1.0e-5)

    assert reactor.reaction_failures == n
    assert reactor.reaction_recoveries == 0
    assert np.array_equal(reactor.ensemble.mass_fractions, y_initial)
