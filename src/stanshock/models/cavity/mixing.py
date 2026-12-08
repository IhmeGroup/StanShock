r"""Micromixing models for the partially-stirred reactor.

**Definition of the mixing time.**  Throughout this module the mixing time
``tau_mix`` is defined, in one place, as the e-folding time of the scalar
variance:

.. math:: \frac{d\langle\phi'^2\rangle}{dt} = -\frac{\langle\phi'^2\rangle}{\tau_\mathrm{mix}} .

This is the IEM definition and the one used for Eq. (6) of

    M. Bonanni, A. Norris, M. Ihme, "Analysis of residence time distribution in
    a cavity-stabilized scramjet combustor," Proc. Combust. Inst. 40 (2024)
    105690, doi:10.1016/j.proci.2024.105690.  Code archived on Zenodo,
    doi:10.5281/zenodo.15226175.

Each model mixes the particle *scalar vector* :math:`[h, Y_0, \dots, Y_{ns-1}]`
(mass-specific enthalpy and species mass fractions) in place, mass-weighted so the
mass-weighted mean scalar is conserved (for equal particle masses this reduces to
the arithmetic mean).

**Modified Curl and the (2/3) factor.**  Bonanni's ``MOD_CURL`` mixes
:math:`N\,dt/\tau_\mathrm{mix}` particle pairs per sub-step (pairs drawn with
replacement; each pair moved toward its mass-weighted mean by a uniform fraction
:math:`a\in[0,1]`).  For an equal-mass pair with difference :math:`d`, after the
move :math:`d' = (1-a)d`, and the pair's contribution to :math:`\sum x^2` changes
by :math:`[(1-a)^2-1]\,d^2/2`.  With :math:`E[(1-a)^2]=1/3` and, for a random
pair, :math:`E[d^2]=2\sigma^2`, each event changes the variance by
:math:`-\tfrac{2}{3}\sigma^2/N`.  Hence

.. math:: \frac{d\sigma^2}{dt} = -\frac{2}{3}\,\frac{\sigma^2}{\tau_\mathrm{mix}}

at Bonanni's pair rate: the *effective* mixing is 3/2 times slower than the
nominal ``tau_mix``.  To decay the variance at the definition above, the pair
rate must be :math:`\tfrac{3}{2} N\,dt/\tau_\mathrm{mix}`.  This is confirmed
numerically in the tests.

:class:`ModifiedCurl` therefore offers two conventions:

* ``"variance"`` (default) - pair rate :math:`\tfrac{3}{2} N\,dt/\tau_\mathrm{mix}`,
  so the scalar variance decays at :math:`1/\tau_\mathrm{mix}` (consistent with
  IEM and Eq. 6);
* ``"bonanni"`` - pair rate :math:`N\,dt/\tau_\mathrm{mix}`, reproducing the C++
  code exactly (variance decays at :math:`(2/3)/\tau_\mathrm{mix}`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from stanshock.system.backend import Array

# Pair-rate multiplier relative to Bonanni's N*dt/tau_mix rule.
_MODIFIED_CURL_RATE_FACTORS = {
    "bonanni": 1.0,
    "variance": 1.5,
}


def _stack(enthalpy: Array, mass_fractions: Array) -> Array:
    """Pack ``[h, Y]`` into one ``(n, 1 + ns)`` scalar array."""
    scalars = np.empty((enthalpy.size, mass_fractions.shape[1] + 1), dtype=np.float64)
    scalars[:, 0] = enthalpy
    scalars[:, 1:] = mass_fractions
    return scalars


def _unstack(scalars: Array, enthalpy: Array, mass_fractions: Array) -> None:
    """Write a packed scalar array back into ``enthalpy`` and ``mass_fractions``."""
    enthalpy[:] = scalars[:, 0]
    mass_fractions[:] = scalars[:, 1:]


class MixingModel(ABC):
    """Abstract micromixing model.

    A model mixes the particle scalar vector ``[h, Y]`` in place over a sub-step
    ``dt`` with mixing time ``tau_mix``.  Models that carry stochastic state (a
    fractional pair count) implement :meth:`reset`.
    """

    @abstractmethod
    def mix(
        self,
        enthalpy: Array,
        mass_fractions: Array,
        mass: Array,
        dt: float,
        tau_mix: float,
        rng: np.random.Generator,
    ) -> None:
        """Mix the ensemble's scalars in place over ``dt`` (seconds)."""

    def reset(self) -> None:  # noqa: B027  (intentional optional no-op hook)
        """Reset any internal stochastic state (default: nothing to reset)."""

    def get_state(self) -> dict[str, float]:
        """Return internal state for save/restore (default: empty)."""
        return {}

    def set_state(self, state: dict[str, float]) -> None:
        """Restore internal state from :meth:`get_state` (default: no-op)."""
        _ = state


class IEM(MixingModel):
    r"""Interaction-by-exchange-with-the-mean (IEM / LMSE) mixing.

    Each particle relaxes toward the mass-weighted mean scalar:

    .. math:: \frac{d\phi_i}{dt} = -\frac{1}{2\,\tau_\mathrm{mix}}(\phi_i - \bar\phi),

    integrated exactly over the sub-step (the mean is constant under IEM), so
    :math:`\phi_i - \bar\phi` decays by :math:`e^{-dt/(2\tau_\mathrm{mix})}`.
    The factor 1/2 is exactly what makes the scalar variance decay at
    :math:`1/\tau_\mathrm{mix}` (:math:`\sigma^2 \to \sigma^2
    e^{-dt/\tau_\mathrm{mix}}`), for any sub-step size.  IEM is deterministic
    and carries no internal state.
    """

    def mix(
        self,
        enthalpy: Array,
        mass_fractions: Array,
        mass: Array,
        dt: float,
        tau_mix: float,
        rng: np.random.Generator,
    ) -> None:
        _ = rng  # IEM is deterministic
        scalars = _stack(enthalpy, mass_fractions)
        total_mass = float(np.sum(mass))
        mean = np.sum(mass[:, None] * scalars, axis=0) / total_mass
        decay = np.exp(-0.5 * dt / tau_mix)
        scalars = mean[None, :] + decay * (scalars - mean[None, :])
        _unstack(scalars, enthalpy, mass_fractions)


class ModifiedCurl(MixingModel):
    r"""Modified Curl pair-mixing.

    Each sub-step mixes a number of randomly chosen particle pairs (drawn with
    replacement).  Each pair is moved toward its mass-weighted mean by a uniform
    random fraction :math:`a \in [0, 1]`:

    .. math::

        \phi_p &\mathrel{+}= a\,(\bar\phi_\mathrm{pair} - \phi_p), \\
        \phi_q &\mathrel{+}= a\,(\bar\phi_\mathrm{pair} - \phi_q).

    The number of pairs is accumulated across calls with a fractional remainder
    (as in Bonanni's code), so non-integer pair counts are handled without bias.
    See the module docstring for the pair-rate conventions and the (2/3) factor.

    Parameters
    ----------
    convention:
        ``"variance"`` (default) decays the scalar variance at
        :math:`1/\tau_\mathrm{mix}`; ``"bonanni"`` reproduces the C++ pair rate
        exactly (variance decays at :math:`(2/3)/\tau_\mathrm{mix}`).
    """

    def __init__(self, convention: str = "variance") -> None:
        if convention not in _MODIFIED_CURL_RATE_FACTORS:
            msg = (
                f"Unknown modified-Curl convention {convention!r}; "
                f"expected one of {sorted(_MODIFIED_CURL_RATE_FACTORS)}."
            )
            raise ValueError(msg)
        self.convention = convention
        self._rate_factor = _MODIFIED_CURL_RATE_FACTORS[convention]
        self._pair_remainder = 0.0

    def reset(self) -> None:
        self._pair_remainder = 0.0

    def get_state(self) -> dict[str, float]:
        return {"pair_remainder": self._pair_remainder}

    def set_state(self, state: dict[str, float]) -> None:
        self._pair_remainder = float(state["pair_remainder"])

    def mix(
        self,
        enthalpy: Array,
        mass_fractions: Array,
        mass: Array,
        dt: float,
        tau_mix: float,
        rng: np.random.Generator,
    ) -> None:
        n = enthalpy.size
        self._pair_remainder += self._rate_factor * n * dt / tau_mix
        n_pairs = round(self._pair_remainder)
        self._pair_remainder -= n_pairs
        if n_pairs <= 0:
            return

        scalars = _stack(enthalpy, mass_fractions)
        i1 = rng.integers(0, n, size=n_pairs)
        i2 = rng.integers(0, n, size=n_pairs)
        a = rng.random(n_pairs)

        distinct = i1 != i2
        i1, i2, a = i1[distinct], i2[distinct], a[distinct]

        while i1.size > 0:
            slots = np.empty(2 * i1.size, dtype=np.int64)
            slots[0::2] = i1
            slots[1::2] = i2
            first = np.zeros(slots.size, dtype=bool)
            first[np.unique(slots, return_index=True)[1]] = True
            ready = first[0::2] & first[1::2]

            p, q, f = i1[ready], i2[ready], a[ready, None]
            wp = mass[p][:, None]
            wq = mass[q][:, None]
            pair_mean = (wp * scalars[p] + wq * scalars[q]) / (wp + wq)
            scalars[p] += f * (pair_mean - scalars[p])
            scalars[q] += f * (pair_mean - scalars[q])

            i1, i2, a = i1[~ready], i2[~ready], a[~ready]

        _unstack(scalars, enthalpy, mass_fractions)
