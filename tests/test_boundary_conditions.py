from __future__ import annotations

import numpy as np

from stanshock.numerics.boundary_conditions import SpecifiedFace
from stanshock.physics.fluid_base import FluidState


def test_specified_face_evaluates_time_dependent_pressure() -> None:
    pressure_times: list[float] = []

    def pressure(time: float) -> float:
        pressure_times.append(time)
        return 10.0 + 2.0 * time

    state = FluidState(
        shape=(2, 3),
        density=np.ones((2, 3)),
        velocity=np.ones((2, 3)),
        pressure=np.ones((2, 3)),
        composition=np.ones((2, 3, 1)),
    )
    boundary = SpecifiedFace(
        location="right", reference_state=(None, None, pressure, None)
    )

    result = boundary.update(0.25, state)

    assert pressure_times == [0.25]
    assert result.pressure is not None
    assert result.pressure[1, -1] == 10.5
    assert result.pressure[0, -1] == 1.0

    result = boundary.update(1.25, state)

    assert pressure_times == [0.25, 1.25]
    assert result.pressure is not None
    assert result.pressure[1, -1] == 12.5
