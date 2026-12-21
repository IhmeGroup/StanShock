from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from stanshock.models.wall_models import (
    CompressibleHeatFlux,
    CompressibleReactingSkinFriction,
    IncompressibleHeatFlux,
    IncompressibleInertSkinFriction,
    WallState,
    f_dechant,
    get_dechant_constants,
)

# For jpp paper
root_dir = Path(__file__).resolve().parents[1]
plt.style.use(root_dir / "data" / "stylelib" / "publication.mplstyle")
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "lines.linewidth": 1.25,
    }
)

figdir = root_dir / "figures"
datadir = figdir / "csv"
figdir.mkdir(exist_ok=True)
datadir.mkdir(exist_ok=True)

M = np.arange(0.0, 10.0 + 0.05, 0.05)
M_wall = np.maximum(M, 1e-6)

Re_cases = {
    "Re_1e5": {"value": 1e5, "color": "k", "label": r"$Re_D=10^5$"},
}
T = 300.0
Pr = 0.72
gamma = 1.4

compressible_reacting_skin_friction = CompressibleReactingSkinFriction()
compressible_reacting_heat_flux = CompressibleHeatFlux()
incompressible_inert_skin_friction = IncompressibleInertSkinFriction()
incompressible_heat_flux = IncompressibleHeatFlux()


def compressible_skin_friction(wall_state: WallState) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        cf = compressible_reacting_skin_friction(wall_state)

    failed = ~np.isfinite(cf)
    if np.any(failed):
        recovery = wall_state.Pr ** (1.0 / 3.0)
        T_Tw = wall_state.T / wall_state.Tw
        F, G = get_dechant_constants(wall_state.M, T_Tw, wall_state.gamma, recovery)
        for i in np.flatnonzero(failed):
            Re_i = np.array([wall_state.Re[i]])
            F_i = np.array([F[i]])
            G_i = np.array([G[i]])
            cf[i] = (
                brentq(
                    lambda x, Re=Re_i, F_=F_i, G_=G_i: f_dechant(
                        np.array([x]), Re, F_, G_
                    )[0],
                    1e-8,
                    1.0,
                )
                ** 2
            )
    return cf


def solve_case(Re_D: float, T_Tw: float | None) -> dict[str, np.ndarray]:
    T_arr = T * np.ones_like(M)
    T_aw = compressible_reacting_heat_flux.recovery_temperature(
        T_arr, M_wall, Pr * np.ones_like(M), gamma * np.ones_like(M)
    )
    Tw = T_aw if T_Tw is None else T_arr / T_Tw

    wall_state = WallState(
        Re=Re_D * np.ones_like(M),
        M=M_wall,
        T=T_arr,
        Tw=Tw,
        Pr=Pr * np.ones_like(M),
        gamma=gamma * np.ones_like(M),
        h_St=np.ones_like(M),
        q=np.ones_like(M),
    )
    cf_c = compressible_skin_friction(wall_state)
    cf_i = incompressible_inert_skin_friction(wall_state)
    st_c = compressible_reacting_heat_flux.get_stanton_number(wall_state.Pr, cf_c)
    st_i = incompressible_heat_flux.get_stanton_number(wall_state.Pr, cf_i)
    q_w_c = st_c * (T_aw - wall_state.Tw)
    q_w_i = st_i * (wall_state.T - wall_state.Tw)
    q_w_ratio = np.divide(
        q_w_c,
        q_w_i,
        out=np.zeros_like(q_w_c),
        where=np.abs(q_w_i) > np.finfo(float).eps,
    )
    return {
        "T_Tw": wall_state.T / wall_state.Tw,
        "T_aw": T_aw,
        "cf_c": cf_c,
        "cf_i": cf_i,
        "st_c": st_c,
        "st_i": st_i,
        "q_w_c": q_w_c,
        "q_w_i": q_w_i,
        "q_w_ratio": q_w_ratio,
        "cf_ratio": cf_c / cf_i,
        "st_ratio": st_c / st_i,
    }


cases = {
    "adiabatic": {
        "label": r"$T_w=T_{aw}$",
        "linestyle": "-",
        "T_Tw": None,
    },
    "T_Tw_2p0": {
        "label": r"$T/T_w=2.0$",
        "linestyle": "--",
        "T_Tw": 2.0,
    },
    "T_Tw_0p5": {
        "label": r"$T/T_w=0.5$",
        "linestyle": ":",
        "T_Tw": 0.5,
    },
}

results = {
    Re_name: {
        case_name: solve_case(Re_case["value"], case["T_Tw"])
        for case_name, case in cases.items()
    }
    for Re_name, Re_case in Re_cases.items()
}

fig, ax = plt.subplots(figsize=(3.25, 2.4), dpi=600)
for Re_name, Re_case in Re_cases.items():
    for case_name, case in cases.items():
        ax.plot(
            M,
            results[Re_name][case_name]["cf_ratio"],
            color=Re_case["color"],
            linestyle=case["linestyle"],
            label=case["label"],
        )
ax.set_xlabel(r"$M$")
ax.set_ylabel(r"$C_{f,c}/C_{f,i}$")
ax.set_xlim(0.0, 10.0)
ax.set_ylim(0.0, 1.2)
ax.legend(loc="best", frameon=False)
fig.savefig(figdir / "bl_model_test.png", bbox_inches="tight", dpi=600)
fig.savefig(figdir / "bl_cf_comp5.pdf", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.25, 2.4), dpi=600)
for Re_name, Re_case in Re_cases.items():
    for case_name, case in cases.items():
        if case_name == "adiabatic":
            continue
        ax.plot(
            M,
            results[Re_name][case_name]["q_w_ratio"],
            color=Re_case["color"],
            linestyle=case["linestyle"],
            label=case["label"],
        )
ax.set_xlabel(r"$M$")
ax.set_ylabel(r"$q_{w,c}/q_{w,i}$")
ax.set_xlim(0.0, 10.0)
ax.legend(loc="best", frameon=False)
fig.savefig(figdir / "bl_model_test_heat_flux.png", bbox_inches="tight", dpi=600)
fig.savefig(figdir / "bl_qw_comp5.pdf", bbox_inches="tight")
plt.close(fig)

with h5py.File(datadir / "bl_model_test.hdf5", "w") as h5:
    h5.create_dataset("M", data=M)
    for Re_name, Re_case in Re_cases.items():
        Re_group = h5.create_group(Re_name)
        Re_group.attrs["Re_D"] = Re_case["value"]
        for case_name, data in results[Re_name].items():
            case_group = Re_group.create_group(case_name)
            for dataset_name, values in data.items():
                case_group.create_dataset(dataset_name, data=values)
    h5.attrs["Pr"] = Pr
    h5.attrs["gamma"] = gamma
