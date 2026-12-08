"""Residence-time distributions (RTDs) for the partially-stirred reactor.

A residence-time distribution describes how long a notional particle stays in the
reactor before it is recycled.  Each distribution exposes a single interface:
draw ``n`` lifetimes from a random generator, and report its analytical mean,
variance and skewness.

This is a Python port of the residence-time sampling in Matthew Bonanni's C++
PaSR code (``IhmeGroup/PaSR``, MIT, Copyright (c) 2023 Laboratory of Fluids in
Complex Environments), described in

    M. Bonanni, A. Norris, M. Ihme, "Analysis of residence time distribution in
    a cavity-stabilized scramjet combustor," Proc. Combust. Inst. 40 (2024)
    105690, doi:10.1016/j.proci.2024.105690.  Code archived on Zenodo,
    doi:10.5281/zenodo.15226175.

The empirical distribution reproduces the inverse-CDF sampling of
``Histogram::rand`` in that code exactly, including its input-file format.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from stanshock.system.backend import Array


class ResidenceTimeDistribution(ABC):
    """Abstract residence-time distribution.

    Concrete subclasses sample particle lifetimes and report the analytical
    moments of the distribution they represent.  Moments are reported (not
    estimated from samples) so that tests can check the sampler against exact
    values.
    """

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator) -> Array:
        """Draw ``n`` lifetimes (seconds) from ``rng``."""

    @property
    @abstractmethod
    def mean(self) -> float:
        """Analytical mean lifetime (s)."""

    @property
    @abstractmethod
    def variance(self) -> float:
        """Analytical variance of the lifetime (s**2)."""

    @property
    @abstractmethod
    def skewness(self) -> float:
        """Analytical (standardized) skewness of the lifetime."""

    @property
    def std(self) -> float:
        """Analytical standard deviation of the lifetime (s)."""
        return float(np.sqrt(self.variance))


class ExponentialRTD(ResidenceTimeDistribution):
    r"""Exponential residence-time distribution.

    The exponential law is the memoryless distribution of a perfectly stirred
    reactor in which each particle has a constant per-unit-time probability of
    leaving.  Its probability density is

    .. math:: f(t) = \frac{1}{\mu} e^{-t/\mu}, \qquad t \ge 0,

    with mean :math:`\mu`, variance :math:`\mu^2` and skewness :math:`2`.  This
    is the distribution to which Bonanni's ``EXP_MEAN`` random-replacement
    recycling rule is equivalent.
    """

    def __init__(self, mean: float) -> None:
        if mean <= 0.0:
            msg = "ExponentialRTD mean must be positive."
            raise ValueError(msg)
        self._mean = float(mean)

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        return rng.exponential(self._mean, size=n)

    @property
    def mean(self) -> float:
        return self._mean

    @property
    def variance(self) -> float:
        return self._mean**2

    @property
    def skewness(self) -> float:
        return 2.0


class InverseGaussianRTD(ResidenceTimeDistribution):
    r"""Two-parameter inverse-Gaussian residence-time distribution.

    Parameterized by mean :math:`\mu` and (standardized) skewness :math:`s`.
    The inverse-Gaussian (Wald) distribution with mean :math:`\mu` and shape
    :math:`\lambda` has

    .. math::

        \mathrm{Var} = \frac{\mu^3}{\lambda}, \qquad
        \mathrm{skew} = 3\sqrt{\frac{\mu}{\lambda}} .

    Inverting the skewness relation gives the shape

    .. math:: \lambda = \frac{\mu}{(s/3)^2} .

    This is the family used for the reduced Fig. 7 sweep of the paper, where
    mean residence time and skewness are varied independently.
    """

    def __init__(self, mean: float, skewness: float) -> None:
        if mean <= 0.0:
            msg = "InverseGaussianRTD mean must be positive."
            raise ValueError(msg)
        if skewness <= 0.0:
            msg = "InverseGaussianRTD skewness must be positive."
            raise ValueError(msg)
        self._mean = float(mean)
        self._skewness = float(skewness)
        # shape parameter lambda from the skewness relation
        self._shape = self._mean / (self._skewness / 3.0) ** 2

    @property
    def shape(self) -> float:
        """Inverse-Gaussian shape parameter :math:`\\lambda`."""
        return self._shape

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        # numpy's Wald generator uses (mean, scale=shape lambda)
        return rng.wald(self._mean, self._shape, size=n)

    @property
    def mean(self) -> float:
        return self._mean

    @property
    def variance(self) -> float:
        return self._mean**3 / self._shape

    @property
    def skewness(self) -> float:
        return self._skewness


class GammaRTD(ResidenceTimeDistribution):
    r"""Gamma residence-time distribution.

    Parameterized by mean :math:`\mu` and (standardized) skewness :math:`s`.
    A gamma distribution with shape :math:`k` and scale :math:`\theta` has

    .. math::

        \mu = k\theta, \qquad \mathrm{Var} = k\theta^2, \qquad
        \mathrm{skew} = \frac{2}{\sqrt{k}} .

    so that :math:`k = (2/s)^2` and :math:`\theta = \mu/k`.  Small skewness gives
    a narrow, near-plug-flow distribution (:math:`k \to \infty`).
    """

    def __init__(self, mean: float, skewness: float) -> None:
        if mean <= 0.0:
            msg = "GammaRTD mean must be positive."
            raise ValueError(msg)
        if skewness <= 0.0:
            msg = "GammaRTD skewness must be positive."
            raise ValueError(msg)
        self._mean = float(mean)
        self._skewness = float(skewness)
        self._k = (2.0 / self._skewness) ** 2
        self._theta = self._mean / self._k

    @property
    def shape(self) -> float:
        """Gamma shape parameter :math:`k`."""
        return self._k

    @property
    def scale(self) -> float:
        """Gamma scale parameter :math:`\\theta`."""
        return self._theta

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        return rng.gamma(self._k, self._theta, size=n)

    @property
    def mean(self) -> float:
        return self._mean

    @property
    def variance(self) -> float:
        return self._k * self._theta**2

    @property
    def skewness(self) -> float:
        return self._skewness


class RecirculationRTD(ResidenceTimeDistribution):
    r"""Bonanni's recirculation residence-time model.

    A particle recirculates a random number of times :math:`N` before exiting,
    where :math:`N \sim \mathrm{Geometric}(p_\mathrm{exit})` on
    :math:`\{1, 2, \dots\}` (so :math:`E[N] = 1/p_\mathrm{exit}`).  Each
    recirculation contributes an inverse-Gaussian transit time
    :math:`\mathrm{IG}(\mu, \lambda)`; by the additive property of the
    inverse-Gaussian family the lifetime conditioned on :math:`N` is

    .. math:: t \mid N \sim \mathrm{IG}(N\mu,\, N^2\lambda),

    equivalent to a sum of :math:`N` i.i.d. :math:`\mathrm{IG}(\mu,\lambda)`
    draws.  An optional ``shift`` adds a minimum transit time.

    **Moments.**  Writing the lifetime as a random sum
    :math:`S = \sum_{i=1}^{N} Y_i` with :math:`Y_i \sim \mathrm{IG}(\mu,\lambda)`
    and :math:`N` independent of the :math:`Y_i`, the standard random-sum moment
    formulas give

    .. math::

        E[S] &= E[N]\, m_1, \\
        \mathrm{Var}[S] &= E[N]\, m_2 + \mathrm{Var}[N]\, m_1^2, \\
        \mu_3[S] &= E[N]\, m_3 + 3\,\mathrm{Var}[N]\, m_1 m_2
                    + \mu_3[N]\, m_1^3,

    where the inverse-Gaussian moments are
    :math:`m_1=\mu,\; m_2=\mu^3/\lambda,\; m_3=3\mu^5/\lambda^2` and the
    geometric moments are
    :math:`E[N]=1/p,\; \mathrm{Var}[N]=(1-p)/p^2,\;
    \mu_3[N]=(1-p)(2-p)/p^3`.  The ``shift`` adds to the mean only.  In
    particular the mean lifetime is :math:`\mu/p_\mathrm{exit} + \text{shift}`.
    """

    def __init__(
        self, mu: float, lam: float, p_exit: float, shift: float = 0.0
    ) -> None:
        if mu <= 0.0:
            msg = "RecirculationRTD mu must be positive."
            raise ValueError(msg)
        if lam <= 0.0:
            msg = "RecirculationRTD lam must be positive."
            raise ValueError(msg)
        if not 0.0 < p_exit <= 1.0:
            msg = "RecirculationRTD p_exit must be in (0, 1]."
            raise ValueError(msg)
        if shift < 0.0:
            msg = "RecirculationRTD shift must be non-negative."
            raise ValueError(msg)
        self._mu = float(mu)
        self._lam = float(lam)
        self._p = float(p_exit)
        self._shift = float(shift)

        # Inverse-Gaussian central moments of a single recirculation.
        self._m1 = self._mu
        self._m2 = self._mu**3 / self._lam
        self._m3 = 3.0 * self._mu**5 / self._lam**2
        # Geometric(p) on {1, 2, ...}: mean, variance, third central moment.
        p = self._p
        self._EN = 1.0 / p
        self._VarN = (1.0 - p) / p**2
        self._mu3N = (1.0 - p) * (2.0 - p) / p**3

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        # Number of recirculations per particle (>= 1).
        n_recirc = rng.geometric(self._p, size=n).astype(np.float64)
        cond_mean = n_recirc * self._mu
        cond_shape = n_recirc**2 * self._lam
        return self._shift + rng.wald(cond_mean, cond_shape)

    @property
    def mean(self) -> float:
        return self._EN * self._m1 + self._shift

    @property
    def variance(self) -> float:
        return self._EN * self._m2 + self._VarN * self._m1**2

    @property
    def skewness(self) -> float:
        mu3 = (
            self._EN * self._m3
            + 3.0 * self._VarN * self._m1 * self._m2
            + self._mu3N * self._m1**3
        )
        return mu3 / self.variance**1.5


class EmpiricalRTD(ResidenceTimeDistribution):
    r"""Empirical residence-time distribution read from a histogram.

    Reproduces the sampling of ``Histogram`` in Bonanni's code.  The histogram
    is a piecewise-constant probability density over ``n_bins`` bins defined by
    ``n_bins + 1`` edges; sampling is by inverse-CDF with linear interpolation
    inside the chosen bin (so the sampled density is exactly piecewise constant).

    **File format** (as written by the paper's ``tools/build_hists.py`` and read
    by ``Histogram::readHist``): one ``edge,density`` pair per line, with one
    extra final line giving the right edge of the last bin (its density field is
    unused and may be ``nan``).  The density column need not be normalized; it is
    renormalized to integrate to one.

    Moments are computed analytically from the piecewise-constant density:

    .. math::

        E[t^k] = \sum_i f_i \,\frac{e_{i+1}^{k+1} - e_i^{k+1}}{k+1},

    where :math:`f_i` is the normalized density of bin :math:`i` and
    :math:`[e_i, e_{i+1}]` its edges.
    """

    def __init__(self, bin_edges: Array, density: Array) -> None:
        edges = np.asarray(bin_edges, dtype=np.float64)
        dens = np.asarray(density, dtype=np.float64)
        if edges.ndim != 1 or edges.size < 2:
            msg = "EmpiricalRTD needs at least two bin edges."
            raise ValueError(msg)
        if np.any(np.diff(edges) <= 0.0):
            msg = "EmpiricalRTD bin edges must be strictly increasing."
            raise ValueError(msg)
        if dens.size not in (edges.size, edges.size - 1):
            msg = (
                "EmpiricalRTD density must have one value per bin "
                "(len edges - 1), optionally with a trailing ignored value."
            )
            raise ValueError(msg)

        # Keep one density per bin; drop any trailing (edge-aligned) value.
        dens = dens[: edges.size - 1]
        if np.any(dens < 0.0) or not np.any(dens > 0.0):
            msg = "EmpiricalRTD density must be non-negative with positive mass."
            raise ValueError(msg)

        widths = np.diff(edges)
        total = float(np.sum(dens * widths))
        self._edges = edges
        self._pdf = dens / total  # normalized so sum(pdf * width) == 1
        self._widths = widths

        # Cumulative distribution at the edges: cdf[0] = 0, cdf[-1] = 1.
        self._cdf = np.concatenate(([0.0], np.cumsum(self._pdf * self._widths)))
        self._cdf[-1] = 1.0

    @classmethod
    def from_file(cls, path: str | Path) -> EmpiricalRTD:
        """Reads a histogram in Bonanni's ``edge,density`` CSV format."""
        rows = np.genfromtxt(Path(path), delimiter=",")
        if rows.ndim != 2 or rows.shape[1] < 2:
            msg = f"EmpiricalRTD could not parse two columns from {path}."
            raise ValueError(msg)
        return cls(rows[:, 0], rows[:, 1])

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        u = rng.random(n)
        # Bin index i such that cdf[i] <= u < cdf[i+1].
        idx = np.clip(
            np.searchsorted(self._cdf, u, side="right") - 1, 0, self._pdf.size - 1
        )
        e_lo = self._edges[idx]
        e_hi = self._edges[idx + 1]
        c_lo = self._cdf[idx]
        c_hi = self._cdf[idx + 1]
        # Linear interpolation within the bin (matches Histogram::rand).
        frac = (u - c_lo) / (c_hi - c_lo)
        return e_lo + frac * (e_hi - e_lo)

    def _raw_moment(self, k: int) -> float:
        """Analytical ``E[t**k]`` of the piecewise-constant density."""
        e = self._edges
        contrib = self._pdf * (e[1:] ** (k + 1) - e[:-1] ** (k + 1)) / (k + 1)
        return float(np.sum(contrib))

    @property
    def mean(self) -> float:
        return self._raw_moment(1)

    @property
    def variance(self) -> float:
        return self._raw_moment(2) - self.mean**2

    @property
    def skewness(self) -> float:
        m1 = self.mean
        m2 = self._raw_moment(2)
        m3 = self._raw_moment(3)
        central3 = m3 - 3.0 * m1 * m2 + 2.0 * m1**3
        return central3 / self.variance**1.5
