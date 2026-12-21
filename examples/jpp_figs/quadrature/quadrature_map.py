"""Shock-train length L_s and pressure rise over (M1, Re_DA) from the ln(p) quadrature.

Constant-area, adiabatic, frictionless train in the shock frame (u_s = 0), UMDCI
inflow thermodynamics. The duct enters only through
    Re_DA = rho1 u1 D_A / mu1,  D_A = sqrt(4 A1 / pi),
since Re_Dc = Re_DA (mu1/mu) / sqrt(AcA) and x scales with Dh. Each (M1, Re_DA)
point uses the UMDCI cross section scaled geometrically to that Reynolds number.
"""

from __future__ import annotations

from pathlib import Path

import cantera as ct
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

from stanshock.models.shock_train_quadrature import ShockTrainQuadrature
from stanshock.physics.cantera_interface import CanteraInterface

case_dir = Path(__file__).resolve().parent
figdir = case_dir.parents[3] / "resources" / "stanshock_info" / "figures"
mech = case_dir.parents[2] / "data" / "mechanisms" / "N2O2HeAr.yaml"

M1_RANGE = np.linspace(1.3, 3.5, 111)
RE_RANGE = np.logspace(5.0, 7.0, 61)  # Re_DA

### UMDCI inflow and reference cross section ###
T1, p1 = 174.0, 13.7e3
H, W = 0.0698, 0.0572
A_ref = H * W
Dh_ref = 2.0 * H * W / (H + W)

gas = ct.Solution(mech)
physics = CanteraInterface(gas)
gas.TPX = T1, p1, {"N2": 0.79, "O2": 0.21}
rho1, a1, mu1 = gas.density, gas.sound_speed, gas.viscosity
D_A_ref = np.sqrt(4.0 * A_ref / np.pi)

quad = ShockTrainQuadrature(physics, n_nodes=10)


def train(M1: float, Re_DA: float) -> tuple[float, float]:
    """(L_s/Dh, p_e/p1) of the stationary train at M1 in the duct scaled to Re_DA."""
    scale = Re_DA * mu1 / (rho1 * M1 * a1 * D_A_ref)  # D_A / D_A_ref
    A0, Dh0 = scale**2 * A_ref, scale * Dh_ref
    x, p, _, _ = quad.solve(p1, T1, M1 * a1, rho1 * M1 * a1, gas.Y, A0, Dh0)
    return x[-1] / Dh0, p[-1] / p1


maps_LP = np.array([[train(M1, Re_DA) for M1 in M1_RANGE] for Re_DA in RE_RANGE])
L_Dh, p_e_p1 = maps_LP[..., 0], maps_LP[..., 1]

### Figure ###
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "axes.xmargin": 0.0,
        "axes.ymargin": 0.0,
        "font.size": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "figure.figsize": (4, 4),
        "lines.linewidth": 1.0,
        "axes.prop_cycle": cycler(color=["black", "red", "blue", "green"]),
    }
)

fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=0.08)
maps = (
    (
        L_Dh,
        r"$L_{s}/D_h$",
        LogNorm(vmin=L_Dh.min(), vmax=L_Dh.max()),
        [1, 2, 3, 5, 8, 12, 20, 30, 50],
    ),
    (p_e_p1, r"$p_e/p_1$", None, [2, 4, 6, 8, 10, 12]),
)
for ax, (field, label, norm, levels) in zip(axes, maps, strict=True):
    mesh = ax.pcolormesh(
        M1_RANGE,
        RE_RANGE,
        field,
        cmap="viridis",
        norm=norm,
        shading="gouraud",
        rasterized=True,
    )
    cs = ax.contour(
        M1_RANGE, RE_RANGE, field, levels=levels, colors="white", linewidths=0.6
    )
    ax.clabel(cs, fmt="%g", fontsize=8)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(label)
    if norm is not None:
        cbar.ax.yaxis.set_major_locator(FixedLocator(levels))
        cbar.ax.yaxis.set_minor_locator(NullLocator())
        cbar.ax.yaxis.set_major_formatter(ScalarFormatter())
    cbar.ax.tick_params(which="both", direction="in")
    for name, M_case, Re_case in (("UMDCI", 1.86, 8.09e5), ("M4BDF", 2.40, 2.88e6)):
        ax.plot(
            M_case, Re_case, marker="o", color="red", markersize=4, linestyle="none"
        )
        ax.annotate(
            name,
            (M_case, Re_case),
            xytext=(4, 4),
            textcoords="offset points",
            color="white",
            fontsize=9,
        )
    ax.set_yscale("log")
    ax.set_xlabel(r"$M_1$")
    ax.tick_params(which="both", direction="in", top=True, right=True)
axes[0].set_ylabel(r"$\mathrm{Re}_{D_A}$")

figdir.mkdir(parents=True, exist_ok=True)
fig.savefig(figdir / "shock_train_quadrature_map.pdf", dpi=600)

### Lines: L_s/Dh against the imposed backpressure, p_b/p1 = p_e/p1 = RH(M1) ###
RE_LINES = (1e5, 3e5, 1e6, 3e6, 1e7)
LINE_STYLES = (
    ("black", "-"),
    ("red", "-"),
    ("blue", "-"),
    ("green", "-"),
    ("black", "--"),
)
cases = (("UMDCI", 1.86, 8.09e5), ("M4BDF", 2.40, 2.88e6))

fig, ax = plt.subplots(figsize=(5.6, 4), layout="constrained")
for Re_DA, (color, ls) in zip(RE_LINES, LINE_STYLES, strict=True):
    L_line, p_line = np.array([train(M1, Re_DA) for M1 in M1_RANGE]).T
    exponent = int(np.floor(np.log10(Re_DA)))
    mantissa = Re_DA / 10**exponent
    label = (
        rf"$\mathrm{{Re}}_{{D_A}} = {mantissa:g}\times 10^{{{exponent}}}$"
        if mantissa != 1
        else rf"$\mathrm{{Re}}_{{D_A}} = 10^{{{exponent}}}$"
    )
    ax.plot(p_line, L_line, color=color, linestyle=ls, linewidth=0.8, label=label)
for name, M_case, Re_case in cases:
    L_case, p_case = train(M_case, Re_case)
    ax.plot(p_case, L_case, marker="o", color="red", markersize=4, linestyle="none")
    ax.annotate(
        name, (p_case, L_case), xytext=(4, -10), textcoords="offset points", fontsize=9
    )

p_axis = p_e_p1[0]  # p_e/p1 is independent of Re_DA
top = ax.secondary_xaxis(
    "top",
    functions=(
        lambda p: np.interp(p, p_axis, M1_RANGE),
        lambda M: np.interp(M, M1_RANGE, p_axis),
    ),
)
top.set_xlabel(r"$M_{1,rel}$")
top.set_xticks([1.5, 2.0, 2.5, 3.0, 3.5])
top.tick_params(which="both", direction="in")
ax.set_yscale("log")
ax.set_xlabel(r"$p_b/p_1$")
ax.set_ylabel(r"$L_{s}/D_h$")
ax.tick_params(which="both", direction="in", top=False, right=True)
ax.minorticks_on()
ax.grid(True, which="major", color="0.88", linewidth=0.6)
ax.grid(True, which="minor", color="0.93", linewidth=0.4)
ax.set_axisbelow(True)
ax.set_ylim(0.5, 100.0)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
fig.savefig(figdir / "shock_train_quadrature_lines.pdf", dpi=600)
