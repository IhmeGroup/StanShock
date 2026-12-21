from __future__ import annotations

import numpy as np

from stanshock.physics.fluid_base import FluidState
from stanshock.system.backend import Array, Index, Unpack
from stanshock.system.base import FastSlowSource, PrecomputeSteps


class AreaChange(FastSlowSource):
    REQUIRED_PRECOMPUTE_STEPS = ("geometry", "physics")

    def __init__(self, **precompute_steps: Unpack[PrecomputeSteps]) -> None:
        super().__init__(**precompute_steps)
        assert self.geometry is not None
        self.shape_input = (-1, 3)
        self.shape_output = (-1, 3)
        self.jac = self.source_fast_jacobian_banded
        self.x: Array = self.geometry.xc

        # For geometries with no area change, replace the source term with a no-op
        self.no_area_change: bool = (
            self.geometry.dlnA_dt is None and self.geometry.dlnA_dx is None
        )

    def update_indices(self, time: float, state: FluidState | None) -> None:
        """Divide domain between explicit and implicit source terms."""
        assert self.geometry is not None
        _ = state
        idx_update_implicit: Index = np.array([], dtype=np.int64)
        self.shape_input_implicit = (0, 3)
        idx_update_explicit: Index = self.geometry.idx_cells
        self.shape_input_explicit = (self.geometry.n_cells_interior, 3)

        if self.geometry.dlnA_dt is not None:
            dlnA_dt: Array | float = self.geometry.dlnA_dt(time, self.x)
            assert isinstance(dlnA_dt, np.ndarray)
            # Interior cells only: ghost cells get no flux update, so an explicit source there grows unbounded.
            cells = np.arange(self.x.size)[self.geometry.idx_cells]
            idx = cells[dlnA_dt[cells] != 0.0]
            idx_update_implicit = idx
            self.shape_input_implicit = (len(idx), self.shape_input_implicit[1])

            idx = cells[dlnA_dt[cells] == 0.0]
            idx_update_explicit = idx
            self.shape_input_explicit = (len(idx), self.shape_input_explicit[1])

        self.idx_input_implicit = idx_update_implicit
        self.idx_input_explicit = idx_update_explicit

    def before_time_integration(
        self,
        time: float,
        state_array: Array,
        gamma_star: Array | None,
        e0_star: Array | None,
    ) -> tuple[Array, Array | None, Array | None]:
        """Replace species transport equations with mass continuity."""
        assert self.physics is not None
        state_array_local, gamma_star, e0_star = super().before_time_integration(
            time, state_array, gamma_star, e0_star
        )

        state_array_local = np.reshape(state_array_local, self.shape_full)
        state_compact = state_array_local[:, :3].copy()
        n = self.physics.n_scalars_rho_sum
        if n > 1:
            state_compact[:, 2] = np.sum(state_array_local[:, 2 : 2 + n], axis=1)

        # Store the frozen composition
        self.composition_frozen = state_array_local[:, 2:] / state_compact[:, 2:3]

        return np.ravel(state_compact), gamma_star, e0_star

    def after_time_integration(
        self,
        time: float,
        state_array_local: Array,
        gamma_star_local: Array | None,
        e0_star_local: Array | None,
        state_array: Array,
        gamma_star: Array | None,
        e0_star: Array | None,
    ) -> tuple[Array, Array | None, Array | None]:
        """Apply density update to all scalars."""
        assert self.physics is not None
        state_array_local = np.reshape(state_array_local, shape=self.shape_output)
        state_array_local = np.pad(
            state_array_local, ((0, 0), (0, self.physics.n_scalars - 1)), mode="edge"
        )
        state_array_local[:, 2:] *= self.composition_frozen

        return super().after_time_integration(
            time=time,
            state_array_local=state_array_local,
            gamma_star_local=gamma_star_local,
            e0_star_local=e0_star_local,
            state_array=state_array,
            gamma_star=gamma_star,
            e0_star=e0_star,
        )

    def precompute_for_source(
        self,
        time: float,
        state_array_local: Array,
        gamma_star: Array | None = None,
        e0_star: Array | None = None,
    ) -> tuple[
        Array,
        FluidState | None,
        FluidState | None,
        FluidState | None,
        FluidState | None,
    ]:
        assert self.physics is not None
        _ = time
        state_array_local = np.reshape(state_array_local, shape=self.shape_output)
        ru = state_array_local[:, 0]
        re_t = state_array_local[:, 1]
        r = state_array_local[:, 2]

        u = ru / r
        e_int = (re_t / r) - 0.5 * u**2.0

        state = FluidState(
            shape=(state_array_local.shape[0],),
            density=r,
            velocity=u,
            internal_energy=e_int,
            composition=self.composition_frozen,
            gamma_star=gamma_star,
            e0_star=e0_star,
        )
        if gamma_star is not None:
            # Compute pressure using double-flux method, then temperature from pressure
            assert e0_star is not None
            state.pressure = (gamma_star - 1.0) * r * (e_int - e0_star)
            state.temperature = self.physics.get_temperature(state)
        else:
            # Temperature from internal energy, pressure from temperature
            state.temperature = self.physics.get_temperature(state)
            state.pressure = self.physics.get_pressure(state)

        return np.ravel(state_array_local), state, None, None, None

    def source_local(
        self,
        time: float,
        state_array_local: Array,
        gamma_star: Array | None = None,
        e0_star: Array | None = None,
    ) -> Array:
        if self.no_area_change:
            return np.zeros_like(state_array_local)
        return super().source(time, state_array_local, gamma_star, e0_star)

    def source_full(
        self,
        time: float,
        state_array: Array,
        gamma_star: Array | None = None,
        e0_star: Array | None = None,
    ) -> Array:
        """Project the mass source back onto species sources."""
        if self.no_area_change:
            return np.zeros_like(state_array)
        assert self.physics is not None

        state_array_local, gamma_star, e0_star = self.before_time_integration(
            time, state_array, gamma_star, e0_star
        )
        rhs = self.source(time, state_array_local, gamma_star, e0_star)
        rhs = np.reshape(rhs, self.shape_output)
        rhs = np.pad(rhs, ((0, 0), (0, self.physics.n_scalars - 1)), mode="edge")
        rhs[:, 2:] *= self.composition_frozen

        rhs_full = np.reshape(np.zeros_like(state_array), self.shape_full)
        rhs_full[self.idx_input, :] = rhs
        return np.ravel(rhs_full)

    def source_slow(
        self,
        time: float,
        state_array_local: Array | None,
        state: FluidState | None,
        face_states: FluidState | None,
        avg_face_states: FluidState | None,
        face_gradients: FluidState | None,
    ) -> Array:
        """Area change contributions to RHS."""
        assert self.geometry is not None
        assert state_array_local is not None
        _ = face_states, avg_face_states, face_gradients
        state_array_local = np.reshape(state_array_local, shape=self.shape_output)
        rhs_compact: Array = np.zeros_like(state_array_local)

        if self.geometry.dlnA_dx is not None:
            assert state is not None
            assert state.velocity is not None
            assert state.pressure is not None
            ru: Array = state_array_local[:, 0]
            rE: Array = state_array_local[:, 1]
            u: Array = state.velocity
            p: Array = state.pressure

            x: Array = self.geometry.xc[self.idx_input]
            dlnA_dx: Array | float = self.geometry.dlnA_dx(time, x)

            rhs_compact[:, 0] -= u * ru * dlnA_dx
            rhs_compact[:, 1] -= u * (rE + p) * dlnA_dx
            rhs_compact[:, 2] -= ru * dlnA_dx

        return np.ravel(rhs_compact)

    def source_fast(
        self,
        time: float,
        state_array_local: Array | None,
        state: FluidState | None,
        face_states: FluidState | None,
        avg_face_states: FluidState | None,
        face_gradients: FluidState | None,
    ) -> Array:
        """Fast source terms for quasi-1D geometry."""
        assert self.geometry is not None
        assert state_array_local is not None
        _ = face_states, avg_face_states, face_gradients
        x: Array = self.geometry.xc[self.idx_input]
        state_array_local = np.reshape(state_array_local, shape=self.shape_output)
        rhs_compact: Array = np.zeros_like(state_array_local)

        # create quasi-1D right hand side
        if self.geometry.dlnA_dt is not None:
            dlnA_dt: Array | float = self.geometry.dlnA_dt(time, x)
            if isinstance(dlnA_dt, np.ndarray):
                dlnA_dt = dlnA_dt[:, None]
            rhs_compact -= state_array_local * dlnA_dt

        if self.geometry.dlnA_dx is not None:
            assert state is not None
            assert state.velocity is not None
            assert state.pressure is not None
            ru: Array = state_array_local[:, 0]
            rE: Array = state_array_local[:, 1]
            u: Array = state.velocity
            p: Array = state.pressure
            dlnA_dx: Array | float = self.geometry.dlnA_dx(time, x)

            rhs_compact[:, 0] -= u * ru * dlnA_dx
            rhs_compact[:, 1] -= u * (rE + p) * dlnA_dx
            rhs_compact[:, 2] -= ru * dlnA_dx

        return np.ravel(rhs_compact)

    def source_fast_jacobian_banded(
        self,
        time: float,
        state_array_local: Array,
        gamma_star: Array | None,
        e0_star: Array | None,
    ) -> Array:
        assert self.geometry is not None
        assert gamma_star is not None
        _ = e0_star
        x: Array = self.geometry.xc[self.idx_input]
        n: int = len(x)
        state_array_local = np.reshape(state_array_local, shape=self.shape_output)
        ru: Array = state_array_local[:, 0]
        r: Array = state_array_local[:, 2]
        # rE: Array = y[2 * n : 3 * n]
        # p = (gamma_star - 1) * (rE - r*e0_star - 0.5 * ru**2 / r)

        dlnAdt: Array | float = (
            self.geometry.dlnA_dt(time, x) if self.geometry.dlnA_dt is not None else 0.0
        )
        dlnAdx: Array | float = (
            self.geometry.dlnA_dx(time, x) if self.geometry.dlnA_dx is not None else 0.0
        )

        J_diag: Array = np.zeros((n, 3))

        # Diagonal entries per variable
        J_diag[:, 0] = -dlnAdt  # ∂R/∂(ρu)  # noqa: RUF003
        J_diag[:, 1] = -dlnAdt - (ru / r) * gamma_star * dlnAdx  # ∂R/∂E
        J_diag[:, 2] = -dlnAdt  # ∂R/∂ρ  # noqa: RUF003
        return J_diag.reshape(
            1, 3 * n
        )  # shape (1, 3n): banded with 0 lower and upper bandwidth
