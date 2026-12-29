from __future__ import annotations

from collections.abc import Callable

from numpy.polynomial import legendre as Lg

from stanshock.physics.fluid_base import FluidPhysics, FluidState
from stanshock.system.backend import Array, np


def secant_root(f: Callable[[float], float], s0: float, s1: float) -> float:
    f0, f1 = f(s0), f(s1)
    for _ in range(40):
        s0, f0, s1 = s1, f1, s1 - f1 * (s1 - s0) / (f1 - f0)
        f1 = f(s1)
        if abs(s1 - s0) < 1e-13:
            break
    return s1


class ShockTrainQuadrature:
    """Adiabatic, frictionless, constant-area shock train as a quadrature in s = ln(p/p1).

    u_rel = u1 - (1 + kappa)(p - p1)/j0,  h(T) = h01 - u_rel^2/2,  dx/ds = Dh/Gbar(s),
    with kappa the endpoint-recovery momentum sink (0: Rankine-Hugoniot endpoint).
    Panels [0, s*] (M = 1) and [s*, s_e] (A_c/A = 1), Legendre-Gauss-Lobatto nodes.
    """

    def __init__(
        self,
        physics: FluidPhysics,
        parameters: dict[str, float] | None = None,
        n_nodes: int = 10,
        n_fine: int = 257,
        T_table: tuple[float, float] = (50.0, 2500.0),
        dT_table: float = 5.0,
        dY_table: float = 1e-4,
    ) -> None:
        self.physics = physics

        if parameters is None:
            parameters = {}

        self.beta_p = parameters.get("beta_p", 0.11)
        self.Gamma_p = parameters.get("gamma_p", 0.0575)
        self.Omega_p = parameters.get("omega_p", 0.75)
        self.S_p = parameters.get("S_p", parameters.get("S", 0.90))
        self.sigma_p = parameters.get("sigma_p", parameters.get("sigma", 0.76))
        self.Lambda_p = self.beta_p * self.S_p * self.sigma_p

        # LGL nodes tau_k, Legendre Vandermonde V, cumulative integration Q V = I_cum, solved as
        # V^T Q^T = I_cum^T with no explicit inverse. I_cum_T[j, i] = int_-1^tau_i P_j; Q is kept
        # row-major (accelerate's matmul raises spurious fp flags on transposed operands)
        m = n_nodes
        P_m = np.zeros(m)
        P_m[-1] = 1.0
        self.tau = np.concatenate(([-1.0], Lg.legroots(Lg.legder(P_m)).real, [1.0]))
        self.V = Lg.legvander(self.tau, m - 1)
        I_cum_T = Lg.legval(self.tau, Lg.legint(np.eye(m), lbnd=-1))
        self.Q = np.ascontiguousarray(np.linalg.solve(self.V.T, I_cum_T).T)

        # Dense evaluation of the panel polynomial X(tau) from its node values, E_fine V = L_fine
        self.tau_fine = np.linspace(-1.0, 1.0, n_fine)
        L_fine = Lg.legvander(self.tau_fine, m - 1)
        self.E_fine = np.ascontiguousarray(np.linalg.solve(self.V.T, L_fine.T).T)

        self.T_tab = np.arange(T_table[0], T_table[1] + dT_table, dT_table)
        self.Y_tab: Array | None = None
        self.dY_table = dY_table

    def set_thermo_table(self, composition: Array, p: float) -> None:
        if (
            self.Y_tab is not None
            and np.max(np.abs(composition - self.Y_tab)) < self.dY_table
        ):
            return
        n = self.T_tab.size
        state = FluidState(
            shape=(n,),
            temperature=self.T_tab.copy(),
            pressure=np.full(n, p),
            composition=np.tile(composition, (n, 1)),
        )
        e = self.physics.get_internal_energy(state)
        rho = self.physics.get_density(state)
        self.h_tab = e + p / rho
        self.gamma_tab = self.physics.get_gamma(state).copy()
        self.mu_tab = self.physics.get_mu(state).copy()
        self.R = p / (rho[0] * self.T_tab[0])
        self.Y_tab = composition.copy()

    def core_state(self, s: Array) -> tuple[Array, Array, Array, Array, Array]:
        p = self.p1 * np.exp(s)
        u = self.u1 - (1.0 + self.kappa) * (p - self.p1) / self.j0
        T = np.interp(self.h01 - 0.5 * u**2, self.h_tab, self.T_tab)
        gamma = np.interp(T, self.T_tab, self.gamma_tab)
        mu = np.interp(T, self.T_tab, self.mu_tab)

        rho = p / (self.R * T)
        AcA = self.j0 / (rho * u)
        M2 = u**2 / (gamma * self.R * T)
        D_c = np.sqrt(4.0 * AcA * self.A0 / np.pi)
        Re_Dc = rho * u * D_c / mu

        Gbar = self.Lambda_p * (2.0 * gamma / (gamma + 1.0)) * np.maximum(
            M2 - 1.0, 0.0
        ) + (self.S_p / self.Gamma_p) ** 4 * gamma * M2 * Re_Dc ** (
            -4.0 * (1.0 - self.Omega_p)
        )
        return p, u**2, AcA, M2, Gbar

    def solve(
        self,
        p1: float,
        T1: float,
        u1: float,
        j0: float,
        y1: Array,
        A0: float,
        Dh0: float,
        kappa: float = 0.0,
    ) -> tuple[Array, Array, Array, Array]:
        # approach state ahead of the foot: shock-frame u1, j0 = rho1 u1, composition y1
        self.kappa = kappa
        self.p1, self.u1, self.j0 = p1, u1, j0
        self.A0 = A0
        self.set_thermo_table(y1, p1)

        self.h01 = np.interp(T1, self.T_tab, self.h_tab) + 0.5 * self.u1**2

        gamma1 = np.interp(T1, self.T_tab, self.gamma_tab)
        M1_2 = self.u1**2 / (gamma1 * self.R * T1)

        # Calorically perfect seeds: ub*^2 = ub_e = 2 theta / ((gamma+1) M1^2), and
        # p/p1 = 1 + gamma M1^2 (1 - ub)/(1 + kappa) from the momentum balance
        theta = 1.0 + 0.5 * (gamma1 - 1.0) * M1_2
        ub_e = 2.0 * theta / ((gamma1 + 1.0) * M1_2)
        s_star0 = np.log(1.0 + gamma1 * M1_2 * (1.0 - np.sqrt(ub_e)) / (1.0 + kappa))
        s_e0 = np.log(1.0 + gamma1 * M1_2 * (1.0 - ub_e) / (1.0 + kappa))
        s_star = secant_root(
            lambda s: self.core_state(s)[3] - 1.0, s_star0, 1.001 * s_star0
        )
        s_e = secant_root(lambda s: self.core_state(s)[2] - 1.0, s_e0, 1.001 * s_e0)

        # Supersonic sinh map: s* - s = eps sinh(mu (1 - tau)/2), Gbar ~ A (s* - s) + B
        G0 = self.core_state(0.0)[4]
        G_star = self.core_state(s_star)[4]
        eps = G_star * s_star / (G0 - G_star)
        mu = np.arcsinh(s_star / eps)
        s_sup = s_star - eps * np.sinh(0.5 * mu * (1.0 - self.tau))
        ds_sup = 0.5 * mu * eps * np.cosh(0.5 * mu * (1.0 - self.tau))

        s_sub = 0.5 * (s_e - s_star) * self.tau + 0.5 * (s_e + s_star)
        ds_sub = np.full_like(self.tau, 0.5 * (s_e - s_star))

        self.s_star, self.s_e, self.eps, self.mu_map = s_star, s_e, eps, mu

        x_sup = Dh0 * (self.Q @ (ds_sup / self.core_state(s_sup)[4]))
        x_sub = x_sup[-1] + Dh0 * (self.Q @ (ds_sub / self.core_state(s_sub)[4]))
        self.x_sup, self.x_sub = x_sup, x_sub

        s = np.concatenate((s_sup, s_sub[1:]))
        x = np.concatenate((x_sup, x_sub[1:]))
        p, u2, AcA, _, _ = self.core_state(s)
        return x, p, u2, AcA

    def invert(self, x_q: Array, x_k: Array) -> Array:
        # np.dot, not @: accelerate's tall gemv sets spurious fp flags that matmul reports
        return np.interp(x_q, np.dot(self.E_fine, x_k), self.tau_fine)

    def evaluate(self, x_q: Array) -> tuple[Array, Array, Array]:
        sup = x_q <= self.x_sup[-1]
        s_q = np.empty_like(x_q)
        tau_sup = self.invert(x_q[sup], self.x_sup)
        s_q[sup] = self.s_star - self.eps * np.sinh(0.5 * self.mu_map * (1.0 - tau_sup))
        tau_sub = self.invert(x_q[~sup], self.x_sub)
        s_q[~sup] = 0.5 * (self.s_e - self.s_star) * tau_sub + 0.5 * (
            self.s_e + self.s_star
        )
        p, u2, AcA, _, _ = self.core_state(s_q)
        return p, u2, AcA

    def profile(
        self,
        x: Array,
        p1: float,
        T1: float,
        u1: float,
        j0: float,
        y1: Array,
        A0: float,
        Dh0: float,
        kappa: float = 0.0,
    ) -> tuple[Array, Array, bool]:
        L_ps = self.solve(p1, T1, u1, j0, y1, A0, Dh0, kappa)[0][-1]
        reattached = L_ps <= x[-1]
        x_out = x[x < L_ps]
        if reattached:
            x_out = np.append(x_out, L_ps)
        p, u2, AcA = self.evaluate(x_out)
        if reattached:
            AcA[-1] = 1.0
        return x_out, np.column_stack((p, u2, AcA)), reattached
