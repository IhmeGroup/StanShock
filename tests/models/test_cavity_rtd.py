"""Tests for the cavity PaSR residence-time distributions (issue #129, Stage 1).

Each distribution's sampled mean, variance and skewness are checked against the
analytical values the class reports, within stated tolerances.  Tolerances are
set by the Monte-Carlo sampling error at the sample size used (standard error of
the mean ~ std/sqrt(N); higher moments are noisier, so their tolerances are
looser).
"""

from __future__ import annotations

import numpy as np
import pytest

from stanshock.models.cavity.rtd import (
    EmpiricalRTD,
    ExponentialRTD,
    GammaRTD,
    InverseGaussianRTD,
    RecirculationRTD,
    ResidenceTimeDistribution,
)

# Large sample so higher-moment sampling error is small; fast to generate.
N_SAMPLE = 2_000_000
SEED = 20240129


def _sample_moments(
    dist: ResidenceTimeDistribution, n: int, seed: int
) -> tuple[float, float, float]:
    """Return (mean, variance, skewness) estimated from ``n`` samples."""
    rng = np.random.default_rng(seed)
    x = dist.sample(n, rng)
    m = float(np.mean(x))
    var = float(np.var(x))
    std = float(np.sqrt(var))
    skew = float(np.mean(((x - m) / std) ** 3))
    return m, var, skew


def _check_against_analytic(
    dist: ResidenceTimeDistribution,
    *,
    rtol_mean: float,
    rtol_var: float,
    atol_skew: float,
) -> None:
    m, var, skew = _sample_moments(dist, N_SAMPLE, SEED)
    assert m == pytest.approx(dist.mean, rel=rtol_mean)
    assert var == pytest.approx(dist.variance, rel=rtol_var)
    assert skew == pytest.approx(dist.skewness, abs=atol_skew)
    # std is just sqrt(variance)
    assert dist.std == pytest.approx(np.sqrt(dist.variance), rel=1e-12)


def test_exponential_moments() -> None:
    dist = ExponentialRTD(mean=2.0e-3)
    # Exact analytical values.
    assert dist.mean == pytest.approx(2.0e-3)
    assert dist.variance == pytest.approx(2.0e-3**2)
    assert dist.skewness == pytest.approx(2.0)
    _check_against_analytic(dist, rtol_mean=0.01, rtol_var=0.02, atol_skew=0.05)


@pytest.mark.parametrize("skewness", [0.5, 1.0, 1.5])
def test_inverse_gaussian_moments(skewness: float) -> None:
    mean = 1.0e-3
    dist = InverseGaussianRTD(mean=mean, skewness=skewness)
    # Shape recovered from the skewness relation lambda = mean / (skew/3)**2.
    assert dist.shape == pytest.approx(mean / (skewness / 3.0) ** 2)
    # Variance/skewness consistent with (mean, shape).
    assert dist.variance == pytest.approx(mean**3 / dist.shape)
    assert dist.skewness == pytest.approx(skewness)
    _check_against_analytic(dist, rtol_mean=0.01, rtol_var=0.04, atol_skew=0.08)


@pytest.mark.parametrize("skewness", [0.3, 1.0, 2.0])
def test_gamma_moments(skewness: float) -> None:
    mean = 1.0e-3
    dist = GammaRTD(mean=mean, skewness=skewness)
    assert dist.shape == pytest.approx((2.0 / skewness) ** 2)
    assert dist.mean == pytest.approx(mean)
    assert dist.skewness == pytest.approx(skewness)
    _check_against_analytic(dist, rtol_mean=0.01, rtol_var=0.03, atol_skew=0.06)


def test_gamma_narrow_is_near_plug_flow() -> None:
    # Small skewness -> large shape -> small coefficient of variation (plug flow).
    dist = GammaRTD(mean=1.0e-3, skewness=0.05)
    cov = dist.std / dist.mean
    assert cov < 0.03


def test_recirculation_mean_is_mu_over_pexit_plus_shift() -> None:
    mu, lam, p_exit, shift = 1.117e-3, 2.328e-3, 0.748, 2.0e-4
    dist = RecirculationRTD(mu=mu, lam=lam, p_exit=p_exit, shift=shift)
    assert dist.mean == pytest.approx(mu / p_exit + shift)


@pytest.mark.parametrize(
    ("mu", "lam", "p_exit", "shift"),
    [
        (1.117e-3, 2.328e-3, 0.748, 0.0),
        (1.117e-3, 2.328e-3, 0.748, 2.277e-4),
        (1.0e-3, 5.0e-3, 0.5, 0.0),
    ],
)
def test_recirculation_moments(
    mu: float, lam: float, p_exit: float, shift: float
) -> None:
    dist = RecirculationRTD(mu=mu, lam=lam, p_exit=p_exit, shift=shift)
    # Compound (geometric sum of inverse-Gaussians) moments vs. sampling.
    _check_against_analytic(dist, rtol_mean=0.01, rtol_var=0.05, atol_skew=0.15)


def test_recirculation_samples_respect_shift() -> None:
    shift = 5.0e-4
    dist = RecirculationRTD(mu=1.0e-3, lam=3.0e-3, p_exit=0.6, shift=shift)
    rng = np.random.default_rng(SEED)
    x = dist.sample(100_000, rng)
    assert float(np.min(x)) >= shift


def _inverse_gaussian_histogram(
    mean: float, skewness: float, n_bins: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Build an inverse-Gaussian density histogram in Bonanni's file layout."""
    from scipy import stats

    shape = mean / (skewness / 3.0) ** 2
    edges = np.linspace(1.0e-6, 6.0 * mean, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    density = stats.invgauss.pdf(centers, mean / shape, scale=shape)
    return edges, density


def test_empirical_matches_piecewise_constant_moments() -> None:
    mean, skewness = 1.0e-3, 1.0
    edges, density = _inverse_gaussian_histogram(mean, skewness)
    dist = EmpiricalRTD(edges, density)
    # The empirical distribution's own (piecewise-constant) analytic moments
    # should approximate the inverse-Gaussian it was built from.
    assert dist.mean == pytest.approx(mean, rel=0.02)
    assert np.sqrt(dist.variance) / dist.mean == pytest.approx(skewness / 3.0, rel=0.1)
    # Sampling reproduces those analytic moments.
    _check_against_analytic(dist, rtol_mean=0.01, rtol_var=0.04, atol_skew=0.1)


def test_empirical_uniform_density_samples_uniform() -> None:
    # A single flat bin on [a, b] must sample uniformly.
    a, b = 2.0e-4, 1.2e-3
    dist = EmpiricalRTD(np.array([a, b]), np.array([1.0]))
    assert dist.mean == pytest.approx(0.5 * (a + b))
    assert dist.variance == pytest.approx((b - a) ** 2 / 12.0)
    _check_against_analytic(dist, rtol_mean=0.01, rtol_var=0.02, atol_skew=0.02)


def test_empirical_from_file_bonanni_format(tmp_path) -> None:
    # Bonanni's readHist format: `edge,density` rows with a trailing edge row
    # whose density is nan.
    edges, density = _inverse_gaussian_histogram(1.0e-3, 1.0, n_bins=500)
    rows = np.column_stack([edges, np.append(density, np.nan)])
    path = tmp_path / "hist_test.csv"
    np.savetxt(path, rows, delimiter=",")

    dist = EmpiricalRTD.from_file(path)
    ref = EmpiricalRTD(edges, density)
    assert dist.mean == pytest.approx(ref.mean, rel=1e-9)
    assert dist.variance == pytest.approx(ref.variance, rel=1e-9)


def test_sampling_is_reproducible_with_fixed_seed() -> None:
    dist = InverseGaussianRTD(mean=1.0e-3, skewness=1.2)
    x1 = dist.sample(1000, np.random.default_rng(42))
    x2 = dist.sample(1000, np.random.default_rng(42))
    assert np.array_equal(x1, x2)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ExponentialRTD(mean=-1.0),
        lambda: InverseGaussianRTD(mean=1.0e-3, skewness=-0.5),
        lambda: GammaRTD(mean=0.0, skewness=1.0),
        lambda: RecirculationRTD(mu=1.0e-3, lam=1.0e-3, p_exit=1.5),
    ],
)
def test_invalid_parameters_raise(factory) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        factory()
