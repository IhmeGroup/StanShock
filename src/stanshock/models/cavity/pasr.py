"""Partially-stirred reactor: particles, inflow/outflow, mixing, reaction.

A Python port of Matthew Bonanni's C++ PaSR (``IhmeGroup/PaSR``, MIT, Copyright
(c) 2023 Laboratory of Fluids in Complex Environments), following M. Bonanni, A.
Norris, M. Ihme, Proc. Combust. Inst. 40 (2024) 105690
(doi:10.1016/j.proci.2024.105690; code archived on Zenodo,
doi:10.5281/zenodo.15226175).

This module provides:

* :class:`ParticleEnsemble` - the column-oriented particle container;
* :class:`InflowStream` - one inflow stream (composition, enthalpy, relative
  mass flow);
* :class:`AdvanceResult` - what left the reactor during a step;
* :class:`Recycler` - lifetime-based inflow/outflow;
* :class:`PartiallyStirredReactor` - the reactor, driven one step at a time by a
  caller via :meth:`PartiallyStirredReactor.advance`.

**Recycling.**  Only one recycling rule is implemented: each particle carries a
lifetime sampled from the residence-time distribution, and is recycled once its
age reaches that lifetime (Bonanni's ``DISTRIBUTION`` mode, generalized to any
RTD).  Bonanni's separate ``EXP_MEAN`` random-replacement rule is *not* a
separate code path: it is the special case of this rule with an exponential RTD,
which the tests demonstrate is statistically equivalent.

**Thermochemistry.**  Species ordering, thermodynamics and the Bilger mixture
fraction come from StanShock's physics layer (``FluidPhysics`` /
``CanteraInterface``) so they are identical to the core flow.  Because
``CanteraInterface.set_state`` has no enthalpy-pressure path and no zero-D
reactor, the reactor evaluates ``(h, P, Y) -> (T, rho)`` with its own
``SolutionArray`` and integrates constant-pressure finite-rate chemistry with its
own Cantera reactor, both built on ``physics.gas``.  An adiabatic
constant-pressure reactor conserves specific enthalpy, so particle enthalpy is
held fixed across a reaction step (only composition changes).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cantera as ct
import numpy as np

from stanshock.models.cavity.rtd import ResidenceTimeDistribution
from stanshock.system.backend import Array

if TYPE_CHECKING:
    from stanshock.models.cavity.mixing import MixingModel
    from stanshock.physics.fluid_base import FluidPhysics


@dataclass
class InflowStream:
    """One inflow stream feeding the reactor.

    Attributes
    ----------
    enthalpy:
        Mass-specific enthalpy of the stream (J/kg).
    mass_fractions:
        Species mass fractions, ordered as the physics layer's ``scalar_names``.
    flow:
        Relative mass flow (a non-negative weight).  Streams are selected for
        each recycled particle in proportion to ``flow``; only the ratios
        matter, so the weights need not sum to one.
    name:
        Optional label (e.g. ``"fuel"``, ``"oxidizer"``, ``"pilot"``).
    """

    enthalpy: float
    mass_fractions: Array
    flow: float
    name: str = ""


@dataclass
class AdvanceResult:
    """What left the reactor during one step.

    Attributes
    ----------
    mass_out:
        Total mass of particles that departed (were recycled) during the step.
    mean_composition_out:
        Mass-weighted mean species mass fractions of the departed particles
        (zeros if none departed).
    mean_enthalpy_out:
        Mass-weighted mean enthalpy of the departed particles (J/kg; zero if
        none departed).
    n_recycled:
        Number of particles recycled during the step.
    """

    mass_out: float
    mean_composition_out: Array
    mean_enthalpy_out: float
    n_recycled: int


class ParticleEnsemble:
    """Column-oriented container for the reactor's notional particles.

    Each particle is defined thermochemically by its mass-specific enthalpy and
    species mass fractions (the quantities mixing and reaction act on), at the
    reactor pressure.  It also carries an explicit ``mass`` (all equal for now,
    but variable cavity mass can be added in #131 without restructuring), an
    ``age``, a sampled ``lifetime``, the id of the injector that last filled it,
    and a recycle counter.

    Arrays
    ------
    enthalpy : (n,)           mass-specific enthalpy (J/kg)
    mass_fractions : (n, ns)  species mass fractions
    mass : (n,)               particle mass (arbitrary units; ratios matter)
    age : (n,)                time since last recycled (s)
    lifetime : (n,)           sampled residence time before recycling (s)
    inj_id : (n,)             index of last injector (-1 if never recycled)
    n_recycles : (n,)         number of times recycled
    """

    def __init__(self, n_particles: int, n_species: int) -> None:
        if n_particles <= 0:
            msg = "ParticleEnsemble needs a positive particle count."
            raise ValueError(msg)
        if n_species <= 0:
            msg = "ParticleEnsemble needs a positive species count."
            raise ValueError(msg)
        self.enthalpy: Array = np.zeros(n_particles, dtype=np.float64)
        self.mass_fractions: Array = np.zeros(
            (n_particles, n_species), dtype=np.float64
        )
        self.mass: Array = np.ones(n_particles, dtype=np.float64)
        self.age: Array = np.zeros(n_particles, dtype=np.float64)
        self.lifetime: Array = np.full(n_particles, np.inf, dtype=np.float64)
        self.inj_id: Array = np.full(n_particles, -1, dtype=np.int64)
        self.n_recycles: Array = np.zeros(n_particles, dtype=np.int64)

    @property
    def n_particles(self) -> int:
        """Number of particles."""
        return int(self.enthalpy.size)

    @property
    def n_species(self) -> int:
        """Number of species."""
        return int(self.mass_fractions.shape[1])

    @property
    def total_mass(self) -> float:
        """Total particle mass in the reactor."""
        return float(np.sum(self.mass))

    def copy(self) -> ParticleEnsemble:
        """Return a deep copy of the ensemble."""
        other = ParticleEnsemble(self.n_particles, self.n_species)
        other.enthalpy = self.enthalpy.copy()
        other.mass_fractions = self.mass_fractions.copy()
        other.mass = self.mass.copy()
        other.age = self.age.copy()
        other.lifetime = self.lifetime.copy()
        other.inj_id = self.inj_id.copy()
        other.n_recycles = self.n_recycles.copy()
        return other

    _ARRAY_FIELDS = (
        "enthalpy",
        "mass_fractions",
        "mass",
        "age",
        "lifetime",
        "inj_id",
        "n_recycles",
    )

    def to_dict(self) -> dict[str, Array]:
        """Return the ensemble arrays as a dict (for save/restore)."""
        return {name: getattr(self, name) for name in self._ARRAY_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Array]) -> ParticleEnsemble:
        """Rebuild an ensemble from :meth:`to_dict` output."""
        mass_fractions = np.asarray(data["mass_fractions"], dtype=np.float64)
        n_particles, n_species = mass_fractions.shape
        ensemble = cls(n_particles, n_species)
        for name in cls._ARRAY_FIELDS:
            setattr(ensemble, name, np.asarray(data[name]))
        return ensemble

    def save(self, path: str | Path) -> None:
        """Save the ensemble to an ``.npz`` file."""
        np.savez(Path(path), **self.to_dict())

    @classmethod
    def restore(cls, path: str | Path) -> ParticleEnsemble:
        """Restore an ensemble from an ``.npz`` file written by :meth:`save`."""
        with np.load(Path(path)) as handle:
            return cls.from_dict({name: handle[name] for name in cls._ARRAY_FIELDS})


class Recycler:
    """Lifetime-based inflow/outflow for the particle ensemble.

    A particle is recycled when its age reaches its sampled lifetime.  On
    recycling it is reset to a randomly chosen inflow stream (selected in
    proportion to stream flow), its age is reset to zero, and a fresh lifetime is
    drawn from the residence-time distribution.  The particle keeps its mass, so
    the mass leaving the reactor equals the mass entering it.

    The pre-reset state of a recycled particle is what physically leaves the
    reactor; :meth:`step` accumulates the departed mass, mass-weighted mean
    composition and mean enthalpy into an :class:`AdvanceResult`.
    """

    def __init__(self, rtd: ResidenceTimeDistribution) -> None:
        self.rtd = rtd

    def initialize(self, ensemble: ParticleEnsemble, rng: np.random.Generator) -> None:
        """Seed particle ages at zero and draw initial lifetimes."""
        ensemble.age[:] = 0.0
        ensemble.lifetime[:] = self.rtd.sample(ensemble.n_particles, rng)

    def step(
        self,
        ensemble: ParticleEnsemble,
        inflow_streams: list[InflowStream],
        rng: np.random.Generator,
    ) -> AdvanceResult:
        """Recycle all too-old particles; return what departed.

        Parameters
        ----------
        ensemble:
            The particle ensemble (modified in place).
        inflow_streams:
            Streams available this step; selected in proportion to ``flow``.
            Dropping the pilot stream from this list switches the pilot off.
        rng:
            Random generator for injector selection and lifetime resampling.
        """
        if not inflow_streams:
            msg = "Recycler.step requires at least one inflow stream."
            raise ValueError(msg)

        exiting = ensemble.age >= ensemble.lifetime
        idx = np.nonzero(exiting)[0]
        n_out = int(idx.size)
        if n_out == 0:
            return AdvanceResult(
                mass_out=0.0,
                mean_composition_out=np.zeros(ensemble.n_species, dtype=np.float64),
                mean_enthalpy_out=0.0,
                n_recycled=0,
            )

        # Outflow accounting: mass-weighted over the departed particles.
        m_out = ensemble.mass[idx]
        mass_out = float(np.sum(m_out))
        mean_Y_out = (
            np.sum(m_out[:, None] * ensemble.mass_fractions[idx], axis=0) / mass_out
        )
        mean_h_out = float(np.sum(m_out * ensemble.enthalpy[idx]) / mass_out)

        # Select an inflow stream per departed particle, proportional to flow.
        flows = np.array([s.flow for s in inflow_streams], dtype=np.float64)
        if np.any(flows < 0.0) or not np.any(flows > 0.0):
            msg = "Inflow stream flows must be non-negative with positive total."
            raise ValueError(msg)
        cdf = np.cumsum(flows / np.sum(flows))
        u = rng.random(n_out)
        choice = np.clip(
            np.searchsorted(cdf, u, side="right"), 0, len(inflow_streams) - 1
        )

        # Reset the recycled particles to their chosen inflow stream.
        stream_h = np.array([s.enthalpy for s in inflow_streams], dtype=np.float64)
        stream_Y = np.array(
            [s.mass_fractions for s in inflow_streams], dtype=np.float64
        )
        ensemble.enthalpy[idx] = stream_h[choice]
        ensemble.mass_fractions[idx] = stream_Y[choice]
        ensemble.age[idx] = 0.0
        ensemble.lifetime[idx] = self.rtd.sample(n_out, rng)
        ensemble.inj_id[idx] = choice
        ensemble.n_recycles[idx] += 1

        return AdvanceResult(
            mass_out=mass_out,
            mean_composition_out=mean_Y_out,
            mean_enthalpy_out=mean_h_out,
            n_recycled=n_out,
        )


def increment_age(ensemble: ParticleEnsemble, dt: float) -> None:
    """Advance every particle's age by one macro step ``dt`` (seconds).

    Age is incremented once per macro step (after inflow/outflow and the
    mixing/reaction sub-steps), matching Bonanni's ``incrementAge``.
    """
    ensemble.age += dt


_DEFAULT_DT_SUB_FRACTION = 0.04  # dt_sub target as a fraction of tau_mix (Bonanni)


class PartiallyStirredReactor:
    """Grid-independent partially-stirred reactor.

    The reactor holds an ensemble of notional particles and advances them one
    macro step at a time.  It knows nothing about cells or the surrounding flow:
    the caller drives time, pressure and the inflow streams, so the reactor can
    later be sub-cycled inside a StanShock step (#131) or sampled offline (#132).

    Within one :meth:`advance` call the structure follows Bonanni: inflow/outflow
    once, then ``n_sub`` alternating mixing and reaction sub-steps, then a single
    age increment, where ``n_sub = 1 + round(dt / dt_sub_target)``.

    Parameters
    ----------
    physics:
        A ``FluidPhysics`` (e.g. ``CanteraInterface``) with ``fuel_def`` and
        ``ox_def`` set, providing species order, thermodynamics and the Bilger
        mixture fraction.
    rtd:
        The residence-time distribution used to sample particle lifetimes.
    mixing:
        The micromixing model.
    pressure:
        Initial reactor pressure (Pa); each :meth:`advance` call may override it.
    tau_mix:
        Mixing time (s), the scalar-variance e-folding time (see
        :mod:`stanshock.models.cavity.mixing`).
    n_particles:
        Number of particles.
    seed:
        Seed for the reactor's single random generator (recycling and mixing).
    dt_sub_target:
        Target sub-step size (s); defaults to ``0.04 * tau_mix`` (Bonanni).
    mechanism:
        Optional mechanism file for the internal chemistry ``Solution``;
        defaults to ``physics.gas.source``.
    """

    def __init__(
        self,
        physics: FluidPhysics,
        rtd: ResidenceTimeDistribution,
        mixing: MixingModel,
        *,
        pressure: float,
        tau_mix: float,
        n_particles: int,
        seed: int | None = None,
        dt_sub_target: float | None = None,
        mechanism: str | None = None,
    ) -> None:
        self.physics = physics
        self.rtd = rtd
        self.mixing = mixing
        self.pressure = float(pressure)
        self.tau_mix = float(tau_mix)
        self.dt_sub_target = (
            float(dt_sub_target)
            if dt_sub_target is not None
            else _DEFAULT_DT_SUB_FRACTION * self.tau_mix
        )
        self.rng = np.random.default_rng(seed)

        n_species = physics.gas.n_species
        self.ensemble = ParticleEnsemble(n_particles, n_species)
        self.recycler = Recycler(rtd)
        self._initialized = False
        self.reaction_failures = 0  # parcels left unreacted after a retry also failed
        self.reaction_recoveries = (
            0  # failures fixed by rebuilding the reactor and retrying
        )

        # Batched (h, P, Y) -> (T, rho) evaluation for statistics.
        self._sol = ct.SolutionArray(physics.gas, shape=(n_particles,))

        # Dedicated constant-pressure reactor for finite-rate chemistry.
        self._mechanism = mechanism if mechanism is not None else physics.gas.source
        self._build_chemistry()

    # -- initialization -----------------------------------------------------

    def _stream_states(
        self,
        fuel: dict[str, float],
        oxidizer: dict[str, float],
        t_fuel: float,
        t_ox: float,
    ) -> tuple[float, Array, float, Array]:
        """Enthalpies and mass fractions of the pure fuel and oxidizer streams."""
        gas = self.physics.gas
        gas.TPX = t_fuel, self.pressure, fuel
        h_fuel = float(gas.enthalpy_mass)
        y_fuel = gas.Y.copy()
        gas.TPX = t_ox, self.pressure, oxidizer
        h_ox = float(gas.enthalpy_mass)
        y_ox = gas.Y.copy()
        return h_fuel, y_fuel, h_ox, y_ox

    def _equilibrate_at_mixture_fraction(
        self,
        z: float,
        h: float,
        fuel: dict[str, float],
        oxidizer: dict[str, float],
    ) -> tuple[float, Array]:
        """Equilibrium (h, Y) at mixture fraction ``z`` and enthalpy ``h``."""
        gas = self.physics.gas
        gas.set_mixture_fraction(z, fuel, oxidizer)
        gas.HPY = h, self.pressure, gas.Y
        gas.equilibrate("HP")
        return float(gas.enthalpy_mass), gas.Y.copy()

    def initialize_equilibrium(
        self,
        phi_global: float,
        *,
        fuel: dict[str, float] | None = None,
        oxidizer: dict[str, float] | None = None,
        t_fuel: float = 300.0,
        t_ox: float = 300.0,
    ) -> None:
        """Initialize every particle at the global-mixture equilibrium state."""
        fuel = fuel if fuel is not None else self.physics.fuel_def
        oxidizer = oxidizer if oxidizer is not None else self.physics.ox_def
        if fuel is None or oxidizer is None:
            msg = "initialize_equilibrium needs fuel and oxidizer definitions."
            raise ValueError(msg)

        h_fuel, _, h_ox, _ = self._stream_states(fuel, oxidizer, t_fuel, t_ox)
        gas = self.physics.gas
        gas.set_equivalence_ratio(phi_global, fuel, oxidizer)
        z_eq = float(self.physics.get_bilger_mixture_fraction(gas.Y[None, :])[0])
        h_mix = h_fuel * z_eq + h_ox * (1.0 - z_eq)
        h_eq, y_eq = self._equilibrate_at_mixture_fraction(z_eq, h_mix, fuel, oxidizer)

        self.ensemble.enthalpy[:] = h_eq
        self.ensemble.mass_fractions[:] = y_eq[None, :]
        self.ensemble.mass[:] = 1.0
        self.recycler.initialize(self.ensemble, self.rng)
        self._initialized = True

    def initialize_bonanni(
        self,
        phi_global: float,
        *,
        fuel: dict[str, float] | None = None,
        oxidizer: dict[str, float] | None = None,
        t_fuel: float = 300.0,
        t_ox: float = 300.0,
        p_phi_equil: float = 0.6,
    ) -> None:
        """Bonanni's initialization procedure.

        A fraction ``p_phi_equil`` of the particles are set to the global-mixture
        equilibrium; the remainder are spread uniformly in mixture fraction over
        ``[0, 1]`` and each equilibrated at its own mixture fraction.  (Bonanni's
        code equilibrates the first fraction at the *global* equivalence ratio,
        not at stoichiometric; this follows the code.)
        """
        fuel = fuel if fuel is not None else self.physics.fuel_def
        oxidizer = oxidizer if oxidizer is not None else self.physics.ox_def
        if fuel is None or oxidizer is None:
            msg = "initialize_bonanni needs fuel and oxidizer definitions."
            raise ValueError(msg)

        h_fuel, _, h_ox, _ = self._stream_states(fuel, oxidizer, t_fuel, t_ox)
        gas = self.physics.gas
        gas.set_equivalence_ratio(phi_global, fuel, oxidizer)
        z_eq = float(self.physics.get_bilger_mixture_fraction(gas.Y[None, :])[0])
        h_mix = h_fuel * z_eq + h_ox * (1.0 - z_eq)
        h_eq, y_eq = self._equilibrate_at_mixture_fraction(z_eq, h_mix, fuel, oxidizer)

        n = self.ensemble.n_particles
        n_equil = round(p_phi_equil * n)
        self.ensemble.enthalpy[:n_equil] = h_eq
        self.ensemble.mass_fractions[:n_equil] = y_eq[None, :]
        for ip in range(n_equil, n):
            z = (ip - n_equil) / (n - n_equil) if n > n_equil else 0.0
            h_z = h_fuel * z + h_ox * (1.0 - z)
            h_out, y_out = self._equilibrate_at_mixture_fraction(z, h_z, fuel, oxidizer)
            self.ensemble.enthalpy[ip] = h_out
            self.ensemble.mass_fractions[ip] = y_out

        self.ensemble.mass[:] = 1.0
        self.recycler.initialize(self.ensemble, self.rng)
        self._initialized = True

    def initialize_from_state(
        self, enthalpy: Array, mass_fractions: Array, mass: Array | None = None
    ) -> None:
        """Initialize particles directly from given per-particle states."""
        self.ensemble.enthalpy[:] = enthalpy
        self.ensemble.mass_fractions[:] = mass_fractions
        if mass is not None:
            self.ensemble.mass[:] = mass
        self.recycler.initialize(self.ensemble, self.rng)
        self._initialized = True

    # -- stepping -----------------------------------------------------------

    def _build_chemistry(self) -> None:
        """(Re)create the Solution, reactor and network used for chemistry."""
        self._react_gas = ct.Solution(self._mechanism)
        self._reactor = ct.IdealGasConstPressureReactor(self._react_gas, clone=False)
        self._net = ct.ReactorNet([self._reactor])

    def _integrate_parcel(
        self, enthalpy: float, mass_fractions: Array, dt: float
    ) -> Array | None:
        """Integrate one parcel at constant pressure; ``None`` if it fails."""
        gas = self._react_gas
        try:
            gas.HPY = enthalpy, self.pressure, mass_fractions
            self._reactor.syncState()
            self._net.initial_time = 0.0
            self._net.reinitialize()
            self._net.advance(dt)
        except ct.CanteraError:
            return None
        result = gas.Y
        return result if np.all(np.isfinite(result)) else None

    def _react(self, dt: float) -> None:
        """Advance each particle's composition by constant-pressure chemistry.

        Enthalpy is held fixed (an adiabatic constant-pressure reactor conserves
        specific enthalpy); only the composition changes.

        The reactor and network are reused across parcels for speed. If a
        parcel's integration fails, the reused objects may be left in a bad
        state, so they are rebuilt and the parcel is retried once (counted in
        ``reaction_recoveries`` when that succeeds). A parcel that fails twice is
        left unchanged and counted in ``reaction_failures``, mirroring
        Bonanni's warn-and-skip so one bad parcel cannot abort a run - and,
        because of the rebuild, cannot silently disable chemistry for the
        parcels after it.
        """
        enthalpy = self.ensemble.enthalpy
        mass_fractions = self.ensemble.mass_fractions
        for ip in range(self.ensemble.n_particles):
            result = self._integrate_parcel(enthalpy[ip], mass_fractions[ip], dt)
            if result is None:
                self._build_chemistry()
                result = self._integrate_parcel(enthalpy[ip], mass_fractions[ip], dt)
                if result is None:
                    self.reaction_failures += 1
                    continue
                self.reaction_recoveries += 1
            mass_fractions[ip] = result

    def advance(
        self, dt: float, pressure: float, inflow_streams: list[InflowStream]
    ) -> AdvanceResult:
        """Advance the reactor by one macro step and return what departed.

        Parameters
        ----------
        dt:
            Macro time step (s), chosen by the caller.
        pressure:
            Reactor pressure (Pa) for this step.
        inflow_streams:
            Inflow streams available this step, selected in proportion to flow;
            drop the pilot stream to switch it off.
        """
        if not self._initialized:
            msg = "Reactor must be initialized before calling advance()."
            raise RuntimeError(msg)

        self.pressure = float(pressure)
        result = self.recycler.step(self.ensemble, inflow_streams, self.rng)

        n_sub = 1 + round(dt / self.dt_sub_target)
        dt_sub = dt / n_sub
        for _ in range(n_sub):
            self.mixing.mix(
                self.ensemble.enthalpy,
                self.ensemble.mass_fractions,
                self.ensemble.mass,
                dt_sub,
                self.tau_mix,
                self.rng,
            )
            self._react(dt_sub)

        increment_age(self.ensemble, dt)
        return result

    # -- statistics ---------------------------------------------------------

    def _refresh_thermo(self) -> None:
        self._sol.HPY = (
            self.ensemble.enthalpy,
            self.pressure,
            self.ensemble.mass_fractions,
        )

    def temperatures(self) -> Array:
        """Per-particle temperature (K)."""
        self._refresh_thermo()
        return np.asarray(self._sol.T, dtype=np.float64)

    def densities(self) -> Array:
        """Per-particle mass density (kg/m**3)."""
        self._refresh_thermo()
        return np.asarray(self._sol.density_mass, dtype=np.float64)

    def mixture_fractions(self) -> Array:
        """Per-particle Bilger mixture fraction."""
        return self.physics.get_bilger_mixture_fraction(self.ensemble.mass_fractions)

    def _field(self, field: str) -> Array:
        if field == "T":
            return self.temperatures()
        if field == "Z":
            return self.mixture_fractions()
        msg = f"Unknown field {field!r}; expected 'T' or 'Z'."
        raise ValueError(msg)

    def favre_mean(self, field: str) -> float:
        """Favre (density-weighted) mean of ``'T'`` or ``'Z'``."""
        rho = self.densities()
        x = self._field(field)
        return float(np.sum(rho * x) / np.sum(rho))

    def favre_variance(self, field: str) -> float:
        """Favre (density-weighted) variance of ``'T'`` or ``'Z'``."""
        rho = self.densities()
        x = self._field(field)
        mean = np.sum(rho * x) / np.sum(rho)
        return float(np.sum(rho * (x - mean) ** 2) / np.sum(rho))

    def snapshot(self) -> dict[str, Array]:
        """Per-particle state for conditional statistics.

        Returns temperature, density, mixture fraction, enthalpy, mass
        fractions, age and injector id (all copies).
        """
        self._refresh_thermo()
        return {
            "temperature": np.asarray(self._sol.T, dtype=np.float64),
            "density": np.asarray(self._sol.density_mass, dtype=np.float64),
            "mixture_fraction": self.mixture_fractions(),
            "enthalpy": self.ensemble.enthalpy.copy(),
            "mass_fractions": self.ensemble.mass_fractions.copy(),
            "age": self.ensemble.age.copy(),
            "inj_id": self.ensemble.inj_id.copy(),
        }

    # -- persistence --------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save the full reactor state (particles, RNG, mixing, scalars)."""
        data: dict[str, Array] = {
            f"ens_{name}": value for name, value in self.ensemble.to_dict().items()
        }
        scalars = {
            "pressure": self.pressure,
            "tau_mix": self.tau_mix,
            "dt_sub_target": self.dt_sub_target,
        }
        data["scalars"] = np.array(json.dumps(scalars))
        data["rng"] = np.array(json.dumps(self.rng.bit_generator.state))
        data["mixing"] = np.array(json.dumps(self.mixing.get_state()))
        np.savez(Path(path), **data)

    @classmethod
    def restore(
        cls,
        path: str | Path,
        physics: FluidPhysics,
        rtd: ResidenceTimeDistribution,
        mixing: MixingModel,
        *,
        mechanism: str | None = None,
    ) -> PartiallyStirredReactor:
        """Restore a reactor saved by :meth:`save`.

        The caller supplies the same physics, RTD and mixing objects; the stored
        particle state, RNG state, mixing state and scalars are loaded so that
        subsequent stepping reproduces the original run exactly.
        """
        with np.load(Path(path), allow_pickle=False) as handle:
            ensemble = ParticleEnsemble.from_dict(
                {name: handle[f"ens_{name}"] for name in ParticleEnsemble._ARRAY_FIELDS}
            )
            scalars = json.loads(str(handle["scalars"]))
            rng_state = json.loads(str(handle["rng"]))
            mixing_state = json.loads(str(handle["mixing"]))

        reactor = cls(
            physics,
            rtd,
            mixing,
            pressure=scalars["pressure"],
            tau_mix=scalars["tau_mix"],
            n_particles=ensemble.n_particles,
            dt_sub_target=scalars["dt_sub_target"],
            mechanism=mechanism,
        )
        reactor.ensemble = ensemble
        reactor.rng.bit_generator.state = rng_state
        reactor.mixing.set_state(mixing_state)
        reactor._initialized = True
        return reactor
