"""Partially-stirred reactor: particle container, inflow streams and recycling.

This module builds up the PaSR in the stages of issue #129.  Stage 2 provides the
grid-independent pieces that do not need mixing or chemistry:

* :class:`ParticleEnsemble` - the column-oriented particle container, with exact
  save/restore;
* :class:`InflowStream` - one inflow stream (composition, enthalpy, relative
  mass flow);
* :class:`AdvanceResult` - what left the reactor during a step;
* :class:`Recycler` - lifetime-based inflow/outflow.

A Python port of Matthew Bonanni's C++ PaSR (``IhmeGroup/PaSR``, MIT, Copyright
(c) 2023 Laboratory of Fluids in Complex Environments), following M. Bonanni, B.
Norris, M. Ihme, Proc. Combust. Inst. 40 (2024) 105690
(doi:10.5281/zenodo.15226175).

**Recycling.**  Only one recycling rule is implemented: each particle carries a
lifetime sampled from the residence-time distribution, and is recycled once its
age reaches that lifetime (Bonanni's ``DISTRIBUTION`` mode, generalized to any
RTD).  Bonanni's separate ``EXP_MEAN`` random-replacement rule is *not* a
separate code path: it is the special case of this rule with an exponential RTD,
which the tests demonstrate is statistically equivalent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stanshock.models.cavity.rtd import ResidenceTimeDistribution
from stanshock.system.backend import Array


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
