"""Shock-train profiles: the ShockTrain quadrature versus this ln(p) quadrature.

Constant-area, adiabatic, frictionless (alpha_p = 0) train in the shock frame
(u_s = 0), UMDCI geometry and inflow thermodynamics, for several M1.

ShockTrain: ShockTrain.quadrature (ShockTrainQuadrature, 10 nodes per panel, kappa = 0);
            the error reference is a 40-node ShockTrainQuadrature.
Quadrature: s = ln(p/p1) on two panels [0, s*] and [s*, s_e] split at M = 1,
            Legendre-Gauss-Lobatto nodes (m per panel), cumulative integral of
                dx/ds = Dh / Gbar(s),
            with the state algebraic in s:
                u = u1 - (p - p1)/j0,  h(T) = h01 - u^2/2,
                rho = p/(R T),  AcA = j0/(rho u),  M^2 = u^2/(gamma R T).
            On the supersonic panel Gbar ~ A (s* - s) + B, so dx/ds has a spike of
            width eps = B/A at s*. The sinh map
                s* - s = eps sinh(mu (1 - tau)/2),  mu = asinh(s*/eps),
            with eps = Gbar(s*) s* / (Gbar(0) - Gbar(s*)), makes the integrand
            (ds/dtau)/Gbar smooth in tau. The subsonic panel is mapped linearly.
            Cell values come from Newton inversion of the panel polynomial x(tau).
"""

from __future__ import annotations

from pathlib import Path

import cantera as ct
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import legendre as Lg

from stanshock.models.boundary_layer import BoundaryLayer
from stanshock.models.shock_train import ShockTrain
from stanshock.models.shock_train_quadrature import ShockTrainQuadrature
from stanshock.models.wall_models import (
    CompressibleHeatFlux,
    CompressibleInertSkinFriction,
)
from stanshock.physics.cantera_interface import CanteraInterface
from stanshock.system.geometry import Box

case_dir = Path(__file__).resolve().parent
figdir = case_dir.parents[3] / "resources" / "stanshock_info" / "figures"
mech = case_dir.parents[2] / "data" / "mechanisms" / "N2O2HeAr.yaml"

MACH_NUMBERS = (1.5, 2.0, 2.5, 3.0, 3.5)
N_LOBATTO = (5, 7, 9, 11)
DX_DH = 0.08  # UMDCI cell size: (0.609 m / 119 cells) / Dh
N_FINE = 40  # nodes per panel of the error reference
XBAR_MAX = 150.0
QUAD_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # categorical slots 1-4

### UMDCI geometry and inflow ###
L, H, W = 0.609, 0.0698, 0.0572
T1, p1 = 174.0, 13.7e3
geometry = Box(xf=np.linspace(0.0, L, 120), h=H, w=W)
gas = ct.Solution(mech)
physics = CanteraInterface(gas)
boundary_layer = BoundaryLayer(
    wall_models=(CompressibleInertSkinFriction(), CompressibleHeatFlux()),
    wall_temperature=None,
    geometry=geometry,
    physics=physics,
)
shock_train = ShockTrain(boundary_layer, geometry=geometry, physics=physics)
fine_quadrature = ShockTrainQuadrature(physics, n_nodes=N_FINE)

gas.TPX = T1, p1, {"N2": 0.79, "O2": 0.21}
Y1 = gas.Y.copy()
rho1, a1, gamma1 = gas.density, gas.sound_speed, gas.cp / gas.cv
R_gas = ct.gas_constant / gas.mean_molecular_weight

A0 = geometry.area(0.0, 0.3)
Dh0 = geometry.hydraulic_diameter(0.0, 0.3)

### Thermo table at the frozen composition: h(T), gamma(T), mu(T) ###
T_tab = np.linspace(120.0, 1500.0, 277)
h_tab, gamma_tab, mu_tab = (np.empty_like(T_tab) for _ in range(3))
for i, T in enumerate(T_tab):
    gas.TPY = T, p1, Y1
    h_tab[i], gamma_tab[i], mu_tab[i] = (
        gas.enthalpy_mass,
        gas.cp / gas.cv,
        gas.viscosity,
    )
h1 = np.interp(T1, T_tab, h_tab)

Lambda_p = shock_train.quadrature.Lambda_p
C_turb = (shock_train.quadrature.S_p / shock_train.quadrature.Gamma_p) ** 4
e_Re = 4.0 * (1.0 - shock_train.quadrature.Omega_p)


def lobatto_cumulative(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LGL nodes tau_k, Legendre Vandermonde V, cumulative matrix Q = I V^-1."""
    P = np.zeros(m)
    P[-1] = 1.0
    tau = np.concatenate(([-1.0], Lg.legroots(Lg.legder(P)), [1.0]))
    V = Lg.legvander(tau, m - 1)
    I = np.column_stack(  # noqa: E741
        [Lg.legval(tau, Lg.legint(np.eye(m)[k], lbnd=-1)) for k in range(m)]
    )
    return tau, V, I @ np.linalg.inv(V)


def quadrature_profile(M1: float, m: int, xbar: np.ndarray):
    u1 = M1 * a1
    j0 = rho1 * u1
    h01 = h1 + 0.5 * u1**2

    def state(s):
        p = p1 * np.exp(s)
        u = u1 - (p - p1) / j0
        T = np.interp(h01 - 0.5 * u**2, h_tab, T_tab)
        gamma = np.interp(T, T_tab, gamma_tab)
        mu = np.interp(T, T_tab, mu_tab)
        rho = p / (R_gas * T)
        AcA = j0 / (rho * u)
        M2 = u**2 / (gamma * R_gas * T)
        D_c = np.sqrt(4.0 * AcA * A0 / np.pi)
        Re_Dc = rho * u * D_c / mu
        Gbar = Lambda_p * (2.0 * gamma / (gamma + 1.0)) * np.maximum(
            M2 - 1.0, 0.0
        ) + C_turb * gamma * M2 * Re_Dc ** (-e_Re)
        return p, AcA, M2, Gbar

    def secant(f, s0, s1):
        f0, f1 = f(s0), f(s1)
        for _ in range(30):
            s0, f0, s1 = s1, f1, s1 - f1 * (s1 - s0) / (f1 - f0)
            f1 = f(s1)
            if abs(s1 - s0) < 1e-13:
                break
        return s1

    # Calorically perfect seeds: ub*^2 = ub_e = 2 theta / ((g+1) M1^2)
    theta = 1.0 + 0.5 * (gamma1 - 1.0) * M1**2
    ub_e = 2.0 * theta / ((gamma1 + 1.0) * M1**2)
    s_star0 = np.log(1.0 + gamma1 * M1**2 * (1.0 - np.sqrt(ub_e)))
    s_e0 = np.log(1.0 + gamma1 * M1**2 * (1.0 - ub_e))
    s_star = secant(lambda s: state(s)[2] - 1.0, s_star0, 1.001 * s_star0)
    s_e = secant(lambda s: state(s)[1] - 1.0, s_e0, 1.001 * s_e0)

    # Supersonic panel: sinh map clustered at s*, width eps from the end values of Gbar
    eps = state(s_star)[3] * s_star / (state(0.0)[3] - state(s_star)[3])
    mu = np.arcsinh(s_star / eps)

    def s_supersonic(t):
        return s_star - eps * np.sinh(0.5 * mu * (1.0 - t))

    def ds_dtau_supersonic(t):
        return 0.5 * mu * eps * np.cosh(0.5 * mu * (1.0 - t))

    # Subsonic panel: linear map onto [s*, s_e]
    def s_subsonic(t):
        return 0.5 * (s_e - s_star) * t + 0.5 * (s_e + s_star)

    def ds_dtau_subsonic(t):
        return np.full_like(t, 0.5 * (s_e - s_star))

    tau, V, Q = lobatto_cumulative(m)
    s_q = np.full(xbar.shape, np.nan)
    x_a = 0.0
    for s_of, ds_dtau in (
        (s_supersonic, ds_dtau_supersonic),
        (s_subsonic, ds_dtau_subsonic),
    ):
        s_k = s_of(tau)
        x_k = x_a + Q @ (ds_dtau(tau) / state(s_k)[3])  # xbar at nodes
        c = np.linalg.solve(V, x_k)  # X(tau) = sum c_l P_l(tau)
        dc = Lg.legder(c)
        on_panel = (xbar >= x_k[0]) & (xbar <= x_k[-1])
        t = np.interp(xbar[on_panel], x_k, tau)
        for _ in range(5):
            t = np.clip(
                t - (Lg.legval(t, c) - xbar[on_panel]) / Lg.legval(t, dc), -1, 1
            )
        s_q[on_panel] = s_of(t)
        x_a = x_k[-1]

    keep = np.isfinite(s_q)
    xbar_out = np.append(xbar[keep], x_a)  # close the curve at reattachment
    s_out = np.append(s_q[keep], s_e)
    _p, AcA, M2, _ = state(s_out)
    return xbar_out, s_out, np.sqrt(M2), AcA


def get_train_profile(quadrature, M1: float, dxbar: float):
    # shock frame u_s = 0, rankine-hugoniot endpoint (kappa = 0)
    u1 = M1 * a1
    x = np.arange(0.0, XBAR_MAX, dxbar) * Dh0
    x_ps, y, reattached = quadrature.profile(x, p1, T1, u1, rho1 * u1, Y1, A0, Dh0)
    if not reattached:
        print(f"  ShockTrain did not reattach by x/Dh = {XBAR_MAX} at M1 = {M1}")
    s = np.log(y[:, 0] / p1)
    return x_ps / Dh0, s, np.sqrt(quadrature.core_state(s)[3]), y[:, 2]


figdir.mkdir(parents=True, exist_ok=True)
YLIMS = ((0.0, 1.0), (0.0, 3.5), (0.5, 1.0))  # s/s_e, M, AcA
for M1 in MACH_NUMBERS:
    train = get_train_profile(shock_train.quadrature, M1, DX_DH)
    ref = get_train_profile(fine_quadrature, M1, DX_DH)
    s_e = train[1][-1]
    print(
        f"M1 = {M1}: L/Dh  ShockTrain({N_FINE}) {ref[0][-1]:.4f}  ShockTrain(10) {train[0][-1]:.4f}"
    )

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 7))
    for m, color in zip(N_LOBATTO, QUAD_COLORS, strict=True):
        quad = quadrature_profile(M1, m, train[0])
        rows = (quad[1] / quad[1][-1], quad[2], quad[3])
        for ax, y in zip(axes, rows, strict=True):
            ax.plot(
                quad[0],
                y,
                color=color,
                linewidth=0.7,
                label=rf"LGL, $m = {m}$ per panel",
            )
        dp = np.max(
            np.abs(np.exp(quad[1]) - np.interp(quad[0], ref[0], np.exp(ref[1])))
        )
        print(
            f"  LGL m={m:2d}: L/Dh {quad[0][-1]:.4f}  max|d(p/p1)| vs ShockTrain({N_FINE}) {dp:.1e}"
        )
    rows = (train[1] / s_e, train[2], train[3])
    for ax, y in zip(axes, rows, strict=True):
        ax.plot(
            train[0],
            y,
            color="k",
            linewidth=0.5,
            linestyle="--",
            zorder=3,
            label=r"ShockTrain, 10 nodes",
        )
    dp = np.max(np.abs(np.exp(train[1]) - np.interp(train[0], ref[0], np.exp(ref[1]))))
    print(f"  ShockTrain(10): max|d(p/p1)| vs ShockTrain({N_FINE}) {dp:.1e}")

    axes[0].set_ylabel(r"$s/s_e = \ln(p/p_1)/\ln(p_e/p_1)$")
    axes[0].secondary_yaxis(
        "right",
        functions=(
            lambda y, s_e=s_e: np.exp(y * s_e),
            lambda q, s_e=s_e: np.log(q) / s_e,
        ),
    ).set_ylabel(r"$p/p_1$")
    axes[1].set_ylabel(r"$M$")
    axes[1].axhline(1.0, color="0.4", linestyle=":", linewidth=0.7)
    axes[2].set_ylabel(r"$A_c/A$")
    axes[2].axhline(1.0, color="0.4", linestyle=":", linewidth=0.7)
    axes[2].set_xlabel(r"$x/D_h$")
    for ax, ylims in zip(axes, YLIMS, strict=True):
        ax.set_ylim(ylims)
        ax.tick_params(axis="y", labelsize=8)
    axes[0].legend(loc="lower right", fontsize=10)
    fig.suptitle(rf"$M_1 = {M1}$")
    fig.tight_layout()
    fig.savefig(
        figdir / f"shock_train_quadrature_M{M1:.1f}.png", bbox_inches="tight", dpi=300
    )
    plt.close(fig)

### Overlay of all M1 at m = 10 per panel ###
M_RANGE_COLORS = ("k", "r", "g", "b", "gray")
xbar = np.arange(0.0, XBAR_MAX, 0.01)
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 7))
L_max = 0.0
for M1, color in zip(MACH_NUMBERS, M_RANGE_COLORS, strict=True):
    xbar_q, s_q, M_q, AcA_q = quadrature_profile(M1, 10, xbar)
    for ax, y in zip(axes, (np.exp(s_q), M_q, AcA_q), strict=True):
        ax.plot(xbar_q, y, color=color, linewidth=0.8, label=rf"$M_1 = {M1}$")
    L_max = max(L_max, xbar_q[-1])
    print(f"M1 = {M1}: L/Dh {xbar_q[-1]:.4f}  p_e/p1 {np.exp(s_q[-1]):.3f}")

axes[0].set_ylabel(r"$p/p_1$")
axes[1].set_ylabel(r"$M$")
axes[1].axhline(1.0, color="0.4", linestyle=":", linewidth=0.7)
axes[2].set_ylabel(r"$A_c/A$")
axes[2].set_xlabel(r"$x/D_h$")
for ax, ylims in zip(axes, ((0.0, 15.0), (0.0, 3.5), (0.5, 1.0)), strict=True):
    ax.set_ylim(ylims)
    ax.set_xlim(0.0, L_max)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.tick_params(axis="y", labelsize=8)
axes[0].legend(loc="upper left", fontsize=10)
fig.tight_layout()
fig.savefig(figdir / "shock_train_quadrature_M_range.png", bbox_inches="tight", dpi=300)
plt.close(fig)
