from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from stanshock.models.shock_train import ShockTrain


def test_corrective_source_reshapes_density_without_mass_or_species() -> None:
    ct = pytest.importorskip("cantera")
    from stanshock.physics.cantera_interface import CanteraInterface
    from stanshock.physics.fluid_base import FluidState

    mech = Path(__file__).resolve().parents[2] / "data" / "mechanisms" / "N2O2HeAr.yaml"
    gas = ct.Solution(mech)
    physics = CanteraInterface(gas)
    names = gas.species_names
    n = 6
    y = np.zeros((n, len(names)))
    y[:, names.index("O2")] = np.linspace(0.1, 0.3, n)  # cells differ from each other
    y[:, names.index("N2")] = 1.0 - y[:, names.index("O2")]
    state = FluidState(
        shape=(n,),
        density=np.linspace(1.0, 1.3, n),
        pressure=np.full(n, 1.0e5),
        velocity=np.full(n, 500.0),
        composition=y,
    )
    state.temperature = physics.get_temperature(state)
    U = physics.primitive_to_conservative(state)

    # train from x_sf = 0.05 over cells 1..4; cell 5 is the outlet and is never written
    x = np.linspace(0.0, 0.5, n)
    area = lambda _t, x_q: 1.0 + np.asarray(x_q)  # noqa: E731
    x_ps = np.linspace(0.0, 0.40, 9)
    rho_ps = np.linspace(1.2, 2.4, 9)
    p_ps = np.linspace(1.0e5, 3.0e5, 9)
    us, j0, a0 = -5.0, 600.0, area(0.0, 0.05)

    model = ShockTrain.__new__(ShockTrain)
    model.physics = physics
    model.geometry = SimpleNamespace(
        area=area, hydraulic_diameter=lambda _t, x_q: np.full(np.shape(x_q), 0.1)
    )
    model.boundary_layer = SimpleNamespace(
        source_implementation=lambda *_a: np.zeros(2 * n)
    )
    model.shape_input = model.shape_output = U.shape
    model.x, model.dx = x, np.full(n, 0.1)
    model.dx_min, model.track_only, model.c_converge, model.density_clip = (
        0.1,
        False,
        0.1,
        0.1,
    )
    tau = (
        2.0
        * model.dx_min
        / np.max(np.abs(state.velocity) + physics.get_sound_speed(state))
    )
    model.t_sf, model.x_sf, model.us, model.l_s, model.p2p1, model.p_res = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    model.p1, model.acting, model.theta_rho = [], [], []
    model.get_shock_foot = lambda *_a: ((0.05, us, 3.0e5), (x_ps, rho_ps, p_ps, j0, a0))

    rhs = model.source_implementation(0.0, U.ravel(), state, None, None, None).reshape(
        U.shape
    )
    assert model.acting == [True]
    idx = np.arange(1, 5)
    assert np.all(rhs[[0, 5]] == 0.0)

    # density reshaped with no net mass, species in each cell's own y_k
    s_rho = rhs[:, 2:].sum(axis=1)
    v = area(0.0, x) * 0.1
    assert abs(np.sum(v * s_rho)) < 1e-12 * np.sum(v * np.abs(s_rho))
    assert np.allclose(rhs[idx, 2:], y[idx] * s_rho[idx, None])
    U_new = U + rhs * tau  # one full relaxation reaches the target
    target = physics.conservative_to_primitive(U_new)
    assert np.allclose(target.composition, y)
    rho_q = np.interp(x[idx] - 0.05, x_ps, rho_ps)
    assert np.allclose(target.velocity[idx], us + j0 * a0 / (rho_q * area(0.0, x[idx])))
    assert np.allclose(
        target.pressure[idx], np.interp(x[idx] - 0.05, x_ps, p_ps), rtol=1e-6
    )

    # a converging duct (dh dlna/dx = -0.1 * 3/(2 - 3x) < -0.1) only tracks: foot recorded, no source
    model.geometry.area = lambda _t, x_q: 2.0 - 3.0 * np.asarray(x_q)
    rhs = model.source_implementation(1.0, U.ravel(), state, None, None, None)
    assert model.acting == [True, False]
    assert len(model.x_sf) == 2
    assert np.all(rhs == 0.0)

    # density_clip: a profile far denser than the flow upstream and lighter at the tail drives the
    # volume-mean correction below zero in the last cell; one theta holds rho_t >= density_clip rho
    # there with no net mass and each cell's own y_k
    model.geometry.area = area
    model.density_clip = 0.5
    rho_ps_clip = np.where(x_ps < 0.3, 5.0, 0.2)
    model.get_shock_foot = lambda *_a: (
        (0.05, us, 3.0e5),
        (x_ps, rho_ps_clip, p_ps, j0, a0),
    )
    drho = np.interp(x[idx] - 0.05, x_ps, rho_ps_clip) - state.density[idx]
    d = drho - np.sum(v[idx] * drho) / np.sum(v[idx])
    assert np.min(state.density[idx] + d) < 0.0
    rhs = model.source_implementation(2.0, U.ravel(), state, None, None, None).reshape(
        U.shape
    )
    assert model.acting[-1]
    assert 0.0 < model.theta_rho[-1] < 1.0
    s_rho = rhs[:, 2:].sum(axis=1)
    rho_t = state.density[idx] + s_rho[idx] * tau
    assert np.isclose(np.min(rho_t / state.density[idx]), 0.5)
    assert np.allclose(rho_t - state.density[idx], model.theta_rho[-1] * d)
    assert abs(np.sum(v * s_rho)) < 1e-12 * np.sum(v * np.abs(s_rho))
    assert np.allclose(rhs[idx, 2:], y[idx] * s_rho[idx, None])
