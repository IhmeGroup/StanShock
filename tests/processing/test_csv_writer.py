from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from stanshock.physics.fluid_base import FluidState
from stanshock.processing.csv_writer import CSVWriter
from stanshock.processing.plot import VariableInfo
from stanshock.system.geometry import Geometry


def test_csv_writer_accepts_combustor_and_domain_aware_variables(tmp_path) -> None:
    geometry = Geometry(xf=np.linspace(0.0, 1.0, 5))
    state = FluidState(shape=(4,), density=np.arange(1.0, 5.0))
    combustor = SimpleNamespace(geometry=geometry, physics=None, state=state)

    shock_foot = VariableInfo(
        short_name="x_sf",
        plot_label=r"$x_{sf}$",
        fun=lambda state: np.full(state.shape, np.nan),
    )
    shock_foot.domain_fun = lambda _domain, state: np.full(state.shape, 0.25)
    variable_info_map = {
        "rho": VariableInfo(
            short_name="rho",
            plot_label=r"$\rho$",
            fun=lambda state: state.density,
        ),
        "x_sf": shock_foot,
    }

    writer = CSVWriter(
        combustor=combustor,
        filename=tmp_path / "state.csv",
        interval=1,
        variables=["x", "rho", "x_sf"],
        variable_info_map=variable_info_map,
    )
    writer.write_current_state()

    output = np.loadtxt(tmp_path / "state_00000.csv", delimiter=",", skiprows=1)
    assert writer.combustor is combustor
    assert writer.domain is combustor
    assert output[:, 0] == pytest.approx(geometry.xc)
    assert output[:, 1] == pytest.approx(state.density)
    assert output[:, 2] == pytest.approx(0.25)


def test_csv_writer_retains_domain_keyword_alias(tmp_path) -> None:
    geometry = Geometry(xf=np.linspace(0.0, 1.0, 3))
    combustor = SimpleNamespace(geometry=geometry, physics=None)
    variable_info_map = {
        "rho": VariableInfo(
            short_name="rho",
            plot_label=r"$\rho$",
            fun=lambda state: state.density,
        )
    }

    writer = CSVWriter(
        domain=combustor,
        filename=tmp_path / "legacy.csv",
        variables=["x", "rho"],
        variable_info_map=variable_info_map,
    )

    assert writer.combustor is combustor
