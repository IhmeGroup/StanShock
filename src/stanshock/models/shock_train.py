from __future__ import annotations

from scipy.optimize import brentq

from stanshock.models.boundary_layer import BoundaryLayer
from stanshock.models.shock_train_quadrature import ShockTrainQuadrature
from stanshock.physics.fluid_base import FluidState
from stanshock.system.backend import Array, Unpack, np
from stanshock.system.base import PrecomputeSteps, RightHandSide


def get_M1_rel(p2p1: float, gamma: float) -> float:
    # normal-shock upstream mach for the jump p2/p1 = p_ratio
    return np.sqrt(p2p1 * (gamma + 1.0) / (2.0 * gamma) + (gamma - 1.0) / (2.0 * gamma))


class ShockTrain(RightHandSide):
    def __init__(
        self,
        boundary_layer: BoundaryLayer,
        parameters: dict[str, float] | None = None,
        track_only: bool = False,
        **precompute_steps: Unpack[PrecomputeSteps],
    ):
        super().__init__(**precompute_steps)
        geometry = self.geometry
        physics = self.physics
        assert geometry is not None
        assert physics is not None
        parameters = {} if parameters is None else parameters
        self.boundary_layer = boundary_layer

        self.x = geometry.xc[geometry.idx_cells]
        self.dx = np.broadcast_to(geometry.dx, geometry.xc.shape)[geometry.idx_cells]
        self.dx_min = np.min(self.dx)

        self.sigma_rec = parameters.get(
            "sigma_rec", 0.76
        )  # endpoint recovery, p2/p1 = sigma_rec p2p1_ns
        self.M1_rel_min = parameters.get("M1_rel_min", 1.3)
        self.foot_theta = parameters.get(
            "foot_theta", 0.0
        )  # 0 explicit 1 backward euler
        self.c_converge = parameters.get("c_converge", 0.1)
        self.density_clip = parameters.get(
            "density_clip", 0.1
        )  # rho_t >= density_clip rho, 0 off
        self.track_only = track_only  # inactive (watch normal shock but do nothing)
        self.quadrature = ShockTrainQuadrature(
            physics, parameters, int(parameters.get("n_quadrature_nodes", 10))
        )

        self.t_sf: list[float] = []
        self.x_sf: list[float] = []
        self.us: list[float] = []
        self.l_s: list[float] = []
        self.p2p1: list[float] = []
        self.p_res: list[float] = []
        self.p1: list[float] = []
        self.acting = []
        self.theta_rho: list[float] = []
        self.t_unstart: float | None = None

    def get_upstream_state(
        self, U: Array, x_q: float, i: int | None = None
    ) -> tuple[float, float, float, float, float, float, Array]:
        assert self.physics is not None
        x = self.x  # linear extrap in cons. vars from i-1 to i (x(i) <= x_q)
        i = int(np.searchsorted(x, x_q, side="right")) - 1 if i is None else i
        U_q = (
            U[0:1].copy()
            if i == 0
            else (U[i] + (x_q - x[i]) / (x[i] - x[i - 1]) * (U[i] - U[i - 1]))[None, :]
        )
        s = self.physics.conservative_to_primitive(U_q)
        return (
            self.physics.get_pressure(s)[0],
            self.physics.get_density(s)[0],
            self.physics.get_temperature(s)[0],
            self.physics.get_velocity(s)[0],
            self.physics.get_sound_speed(s)[0],
            self.physics.get_gamma(s)[0],
            self.physics.get_composition(s)[0],
        )

    def get_kappa(self, p1: float, T1: float, u1: float, j0: float, y1: Array) -> float:
        # momentum sink: k*dpdx
        if self.sigma_rec == 1.0:
            return p1
        q = self.quadrature
        q.set_thermo_table(y1, p1)
        r = q.R

        def get_h(T: float, q: ShockTrainQuadrature = q) -> float:
            return np.interp(T, q.T_tab, q.h_tab)

        h0 = get_h(T1) + 0.5 * u1**2

        u = np.linspace(0.1, 0.98, 45) * u1
        g = get_h((p1 + j0 * (u1 - u)) * u / (j0 * r)) + 0.5 * u**2 - h0
        i = np.flatnonzero((g[:-1] < 0.0) & (g[1:] >= 0.0))
        if i.size == 0:
            return np.nan
        u_ns = brentq(
            lambda v: get_h((p1 + j0 * (u1 - v)) * v / (j0 * r)) + 0.5 * v**2 - h0,
            u[i[0]],
            u[i[0] + 1],
            xtol=1e-10 * u1,
        )
        p_e = self.sigma_rec * (p1 + j0 * (u1 - u_ns))

        # endpoint on the fanno line at p_e, bracket kept above 60 k
        u_lo = max(0.1 * u1, 60.0 * j0 * r / p_e)
        g = (
            get_h(p_e * np.array([u_lo, u1]) / (j0 * r))
            + 0.5 * np.array([u_lo, u1]) ** 2
            - h0
        )
        if g[0] >= 0.0 or g[1] <= 0.0:
            return np.nan
        u_e = brentq(
            lambda v: get_h(p_e * v / (j0 * r)) + 0.5 * v**2 - h0,
            u_lo,
            u1,
            xtol=1e-10 * u1,
        )
        return j0 * (u1 - u_e) / (p_e - p1) - 1.0

    def get_planar_foot(
        self, p: Array, u: Array, a: Array
    ) -> tuple[float, float, int] | None:
        shock = (p[1:] / p[:-1] >= 1.03) & (u[:-1] - a[:-1] > u[1:] - a[1:])
        max_half = 6
        pi_crit = 1.5  # 3d pressure ratio incipient for sep
        if not shock.any():
            return None
        f = np.argmax(shock)
        weak = np.flatnonzero(p[1:] / p[:-1] < 1.005)  # edge tol
        lo = max(weak[weak < f].max(initial=-1) + 1, f - max_half)
        hi = min(weak[weak > f].min(initial=len(p) - 1), f + max_half)
        p_ratio = p[hi] / p[lo]
        if p_ratio < pi_crit:
            return None
        x_sf = np.interp(
            np.log(pi_crit * p[lo]), np.log(p[lo : hi + 1]), self.x[lo : hi + 1]
        )
        return x_sf, p_ratio, lo

    def get_backpressure(self, p: Array, m: Array, x_tail: float) -> float | None:
        idx = np.nonzero((m < 1.0) & (self.x > x_tail))[0]
        if idx.size == 0 and m[-1] < 1.0:
            idx = np.array([len(self.x) - 1])
        if idx.size == 0:
            return None
        return float(np.max(p[idx]))

    def solve_foot_position(
        self, time: float, U: Array, p_b: float | None, dt: float
    ) -> float | None:
        # theta scheme for dx_sf/dt = u_s(x_sf), the root of
        #   r(x) = x - x^n - dt [(1 - theta) u_s^n + theta u_s(x)]
        # u_s(x) from the flow and p_b of time n (implicit in the foot only); theta = 0 is
        # explicit. a foot leaving the first cell is the unstart
        x_n, us_n, theta = self.x_sf[-1], self.us[-1], self.foot_theta
        if theta == 0.0:
            x_sf = x_n + us_n * dt
            if x_sf < self.x[0] and self.t_unstart is None:
                self.t_unstart = time
            return x_sf if self.x[0] <= x_sf <= self.x[-2] else None
        if p_b is None:
            return None

        def get_r(x_q: float, U: Array = U) -> float:
            p1, _, _, u1, a1, gamma1, _ = self.get_upstream_state(U, x_q)
            us_q = u1 - a1 * get_M1_rel(p_b / (self.sigma_rec * p1), gamma1)
            return x_q - x_n - dt * ((1.0 - theta) * us_n + theta * us_q)

        r_n = get_r(x_n)
        if r_n == 0.0:
            return x_n
        h = max(abs(us_n) * dt, abs(r_n), 1e-9)
        for _ in range(60):
            x_b = np.clip(x_n - np.sign(r_n) * h, self.x[0], self.x[-2])
            if np.sign(get_r(x_b)) != np.sign(r_n):
                return brentq(get_r, min(x_n, x_b), max(x_n, x_b), xtol=1e-9)
            if x_b == self.x[0] and self.t_unstart is None:
                self.t_unstart = time
            if x_b in (self.x[0], self.x[-2]):
                return None
            h *= 2.0
        return None

    def solve_train(
        self,
        time: float,
        x_sf: float,
        upstream: tuple[float, float, float, float, float, float, Array],
        p_ratio: float,
        p_b: float,
    ) -> (
        tuple[tuple[float, float, float], tuple[Array, Array, Array, float, float]]
        | None
    ):
        assert self.geometry is not None
        # normal shock of jump p_ratio at the foot, then the constant-area profile; None if
        # the shock is too weak or the profile has no endpoint
        p1, rho1, T1, u1, a1, gamma1, y1 = upstream
        M1_rel = get_M1_rel(p_ratio, gamma1)
        if not M1_rel >= self.M1_rel_min:
            return None
        u1_rel, j0 = a1 * M1_rel, rho1 * a1 * M1_rel  # shock frame
        kappa = self.get_kappa(p1, T1, u1_rel, j0, y1)
        x = np.concatenate(([0.0], self.x[self.x > x_sf] - x_sf))
        if np.isnan(kappa) or x.size < 2:
            return None
        A0 = self.geometry.area(time, x_sf)
        assert isinstance(A0, float)
        Dh0 = self.geometry.hydraulic_diameter(time, x_sf)
        x_ps, y, _ = self.quadrature.profile(x, p1, T1, u1_rel, j0, y1, A0, Dh0, kappa)
        rho_ps = j0 / (y[:, 2] * np.sqrt(y[:, 1]))  # rho = j0/(AcA u_rel)
        return (x_sf, u1 - u1_rel, p_b), (x_ps, rho_ps, y[:, 0], j0, A0)

    def get_shock_foot(
        self, time: float, U: Array, p: Array, u: Array, a: Array
    ) -> (
        tuple[tuple[float, float, float], tuple[Array, Array, Array, float, float]]
        | None
    ):
        if self.x_sf:  # predictor: foot advanced, jump p_b/(sigma_rec p1)
            p_b = self.get_backpressure(p, u / a, self.x_sf[-1] + self.l_s[-1])
            x_sf = self.solve_foot_position(time, U, p_b, time - self.t_sf[-1])
            if p_b is not None and x_sf is not None:
                upstream = self.get_upstream_state(U, x_sf)
                p1 = upstream[0]
                train = self.solve_train(
                    time, x_sf, upstream, p_b / (self.sigma_rec * p1), p_b
                )
                if train is not None:
                    return train
        planar = self.get_planar_foot(
            p, u, a
        )  # seed: first foot, or the predictor failed
        if planar is None:
            return None
        x_sf, p_ratio, lo = planar
        return self.solve_train(
            time, x_sf, self.get_upstream_state(U, x_sf, lo), p_ratio, np.nan
        )

    def source_implementation(
        self,
        time: float,
        state_array_local: Array | None,
        state: FluidState | None,
        face_states: FluidState | None,
        avg_face_states: FluidState | None,
        face_gradients: FluidState | None,
    ) -> Array:
        assert self.geometry is not None
        assert self.physics is not None
        assert state is not None
        assert state_array_local is not None
        rhs = np.zeros(self.shape_output)
        rhs[:, :2] = self.boundary_layer.source_implementation(
            time, state_array_local, state, face_states, avg_face_states, face_gradients
        ).reshape(-1, 2)

        U = state_array_local.reshape(self.shape_input)
        p = self.physics.get_pressure(state)
        u = self.physics.get_velocity(state)
        a = self.physics.get_sound_speed(state)
        found = self.get_shock_foot(time, U, p, u, a)
        if found is None:
            return np.ravel(rhs)
        (x_sf, us, p_b), (x_ps, rho_ps, p_ps, j0, A0) = found
        self.t_sf.append(time)
        self.x_sf.append(x_sf)
        self.us.append(us)
        self.l_s.append(x_ps[-1])
        self.p1.append(p_ps[0])
        self.p2p1.append(p_ps[-1] / p_ps[0])
        self.p_res.append(p_ps[-1] / p_b - 1.0)

        i = int(np.searchsorted(self.x, x_sf, side="left"))
        x_cells = self.x[i:] - x_sf
        idx_ps = i + np.nonzero(x_cells <= x_ps[-1])[0]
        x_cells = x_cells[idx_ps - i]
        on = idx_ps < len(self.x) - 1
        idx_ps, x_cells = idx_ps[on], x_cells[on]

        # cell-averaged area gradient over each train cell, dlnA/dx = ln(A_e/A_w)/dx
        x_c, h = self.x[idx_ps], 0.5 * self.dx[idx_ps]
        dlnA_dx = np.log(
            self.geometry.area(time, x_c + h) / self.geometry.area(time, x_c - h)
        ) / (2.0 * h)
        Dh_dlnA_dx = self.geometry.hydraulic_diameter(time, x_c) * dlnA_dx
        converging = np.min(Dh_dlnA_dx, initial=0.0) < -self.c_converge
        self.acting.append(idx_ps.size >= 2 and not (self.track_only or converging))
        if not self.acting[-1]:
            self.theta_rho.append(np.nan)
            return np.ravel(rhs)

        rho_q = np.interp(x_cells, x_ps, rho_ps)
        p_q = np.interp(x_cells, x_ps, p_ps)
        A_q = self.geometry.area(time, x_sf + x_cells)
        u_q = us + j0 * A0 / (rho_q * A_q)
        rho = self.physics.get_density(state)[idx_ps]
        y = self.physics.get_composition(state)[idx_ps]
        v = A_q * self.dx[idx_ps]
        drho = rho_q - rho
        d = drho - np.sum(v * drho) / np.sum(v)
        theta = 1.0
        if self.density_clip > 0.0:
            neg = d < 0.0
            theta = min(
                1.0, np.min((1.0 - self.density_clip) * rho[neg] / -d[neg], initial=1.0)
            )
        self.theta_rho.append(theta)
        rho_t = rho + theta * d
        target = FluidState(
            shape=(idx_ps.size,),
            density=rho_t,
            velocity=u_q,
            pressure=p_q,
            composition=y,
        )
        target.temperature = self.physics.get_temperature(target)
        rhoE_t = rho_t * (self.physics.get_internal_energy(target) + 0.5 * u_q**2)

        tau_s = 2.0 * self.dx_min / np.max(np.abs(u) + a)
        rhs[idx_ps, 0] = (rho_t * u_q - U[idx_ps, 0]) / tau_s
        rhs[idx_ps, 1] = (rhoE_t - U[idx_ps, 1]) / tau_s
        rhs[idx_ps, 2:] = y * ((rho_t - rho) / tau_s)[:, None]
        return np.ravel(rhs)
