from __future__ import annotations

import pathlib
import sys
import time
import traceback

import cantera as ct
import numpy as np

from stanshock.components.combustor import Combustor
from stanshock.models.wall_models import (
    CompressibleHeatFlux,
    CompressibleInertSkinFriction,
)
from stanshock.numerics.boundary_conditions import SpecifiedFace
from stanshock.physics.cantera_interface import CanteraInterface
from stanshock.processing.csv_writer import CSVWriter
from stanshock.processing.initialize import InitializeConstant
from stanshock.processing.plot import get_variable_info_map
from stanshock.processing.probe import Probe
from stanshock.system.geometry import AsymmetricBox

args = dict(arg.split("=", 1) for arg in sys.argv[1:])
include_flap = args.pop("include_flap", "1") == "1"
name = args.pop("name", "flap" if include_flap else "no_flap")
t_end = args.pop("t_end", None)  # the rest set ShockTrain attributes

# nasa tp 3502 (emami 1995), fig. 19e
l_iso_hth = 12.7  # deng et al modified iso length
l_rp = 2.4816e-01  # ramp tip to isolator entrance
h_th = 1.0160e-02
h_rp = 4.8260e-02
h_tot = 6.9850e-02
l_cf = 5.0165e-01
l_bd = 1.2903e-01
w = 5.08e-02

p_inf, T_inf = 8729.0, 70.69
x_air = "O2:0.21,N2:0.79"
rho1, u1, p1 = 1.8746, 566.468, 73540.226  # moc isolator inflow

AR_i, AR_f = 4.15, 0.800  # flap open, closed
t_f = 50e-3
t_hold = 20e-3
n_out = 50
N_x = 150

l_iso = l_iso_hth * h_th
l_cf_real = l_cf - 1.24 * l_bd
l_bf_real = l_cf - l_bd
dh_c = h_tot - (h_rp + h_th)
x_c = np.array([0.0, l_iso, l_iso + l_bd, l_iso + 1.24 * l_bd])  # upper wall
x_c = np.append(x_c, x_c[3] + np.array([0.63, 0.82, 1.0]) * l_cf_real)
y_c = h_th + np.array([0.0, 0.0, 0.0, dh_c, dh_c, -0.1 * dh_c, -0.1 * dh_c])
x_b = np.array(
    [0.0, l_iso, l_iso + l_bd, l_iso + l_bd + 0.6 * l_bf_real, x_c[6]]
)  # lower wall
dx = x_b[3] / N_x

data_dir = pathlib.Path(__file__).resolve().parents[2] / "data"
mech = data_dir / "mechanisms" / "N2O2HeAr.yaml"
csv_dir = (
    pathlib.Path() / "figures" / "csv" / "m4bdf_nasa" / name
)  # under the run directory
csv_dir.mkdir(parents=True, exist_ok=True)


def build_duct(l, get_AR, get_dAR_dt):  # noqa: E741
    x = np.linspace(0.0, l, round(l / dx) + 1) + l_rp
    y_up = np.interp(x - l_rp, x_c, y_c)

    def get_lower(t, x_q):
        return np.interp(
            x_q - l_rp, x_b[1:], [0.0, -h_rp, -h_rp, y_c[6] - get_AR(t) * h_th]
        )

    def get_h(t, x_q):
        return np.interp(x_q, x, y_up) - get_lower(t, x_q)

    def get_dlnA_dx(t, x_q):
        return (
            np.gradient(get_h(t, x_q), x_q) / get_h(t, x_q)
            if np.size(x_q) > 1
            else np.zeros_like(x_q)
        )

    def get_dlnA_dt(t, x_q):
        s = (np.asarray(x_q) - l_rp - x_b[3]) / (
            x_b[4] - x_b[3]
        )  # flap follows its tail
        return (
            np.where((s > 0.0) & (s <= 1.0), s, 0.0)
            * h_th
            * get_dAR_dt(t)
            / get_h(t, x_q)
        )

    moving = get_dAR_dt is not None  # else geometry differences dlnA/dx
    geometry = AsymmetricBox(
        xf=x,
        upper_wall=(x, y_up),
        lower_wall=get_lower,
        w=w,
        dlnA_dx=get_dlnA_dx if moving else None,
        dlnA_dt=get_dlnA_dt if moving else None,
    )
    return geometry, x


gas = ct.Solution(mech)
gas.DPX = rho1, p1, x_air
physics = CanteraInterface(ct.Solution(mech))

l = x_c[6] if include_flap else x_b[3]  # noqa: E741
t_open = 2.0 * l / u1  # two ftt to establish steady
t_end = t_open + t_f + t_hold if t_end is None else float(t_end)

study = np.genfromtxt(
    data_dir / "validation" / "m4bdf_history.csv", delimiter=",", names=True
)
study = study[np.isfinite(study["tSec"])]
i_pk = np.argmax(study["pb_p1"])


t_tab = np.array([t_open, t_open + t_f])
AR_tab = np.array([AR_i, AR_f if include_flap else AR_i])
dAR_dt = (AR_tab[1] - AR_tab[0]) / t_f
geometry, x = build_duct(
    l,
    lambda t: np.interp(t, t_tab, AR_tab),
    (lambda t: np.where((t >= t_tab[0]) & (t < t_tab[1]), dAR_dt, 0.0))
    if include_flap
    else None,
)
if include_flap:
    p_out = gas.P  # flap throat sets p_b
else:
    t_pk = t_open + study["tSec"][i_pk] * t_f

    def p_out(t):
        return np.interp(t, [t_open, t_pk], study["pb_p1"][[0, i_pk]]) * p_inf


print(
    f"{'flap' if include_flap else 'no flap'}: nx = {x.size}, dx = {dx * 1e3:.3f} mm, "
    f"t_open = {t_open * 1e3:.2f} ms, t_end = {t_end * 1e3:.2f} ms"
)

boundary_conditions = {
    "left": [
        SpecifiedFace(location="left", reference_state=(gas.density, u1, gas.P, None))
    ],
    "right": [
        SpecifiedFace(location="right", reference_state=(None, None, p_out, None))
    ],
}

x_cells = geometry.xc[geometry.idx_cells]
probe_x = {
    "iso_in": x[0] + 0.1 * geometry.hydraulic_diameter(0.0, x[0]),
    "iso_out": x[0] + l_iso - 0.5 * h_th,  # isolator end
    "exit": x[0] + 0.5 * (x_c[3] + x_c[4])
    if include_flap
    else x_cells[-1],  # p_b station
}
if include_flap:
    probe_x["outlet"] = x_cells[-1]
variable_info_map = get_variable_info_map(physics)
probes = [
    Probe(
        geometry,
        physics,
        x_p,
        skip_steps=n_out - 1,
        name=probe_name,
        plot_variables=["p"],
        variable_info_map=variable_info_map,
    )
    for probe_name, x_p in probe_x.items()
]

ss = Combustor(
    geometry=geometry,
    wall_models=(CompressibleInertSkinFriction(), CompressibleHeatFlux()),
    include_shock_train=True,
    initialization=InitializeConstant(geometry, physics, gas, u1),
    boundary_conditions=boundary_conditions,
    physics=physics,
    output_every=n_out,
    use_double_flux=False,
    probes=probes,
)
for k, v in args.items():  # e.g. track_only=1, sigma_rec=1
    assert hasattr(ss.shock_train, k), f"ShockTrain has no attribute {k}"
    setattr(ss.shock_train, k, float(v))
ss.csv_writers = [
    CSVWriter(
        combustor=ss,
        filename=csv_dir / "state.csv",
        interval=n_out,
        variables=["x", "rho", "u", "mach", "p", "T"],
        variable_info_map=variable_info_map,
    )
]

try:
    t0 = time.perf_counter()
    ss.advance_simulation(t_end)
    print(f"the case took {time.perf_counter() - t0:.1f} s")
except Exception:
    traceback.print_exc()
finally:
    ps = ss.shock_train
    np.savez(
        csv_dir / "shock_history.npz",
        t_sf=ps.t_sf,
        x_sf=np.asarray(ps.x_sf) - x[0],
        us=ps.us,
        L_ps=ps.l_s,
        p2p1=ps.p2p1,
        p_res=ps.p_res,
        acting=ps.acting,
        theta_rho=ps.theta_rho,
        density_clip=ps.density_clip,
        include_flap=include_flap,
        t_open=t_open,
        t_f=t_f,
        t_tab=t_tab,
        AR_tab=AR_tab,
        sigma_rec=ps.sigma_rec,
        foot_theta=ps.foot_theta,
        t_unstart=np.nan if ps.t_unstart is None else ps.t_unstart,
        t_end=ss.t,
    )
    np.savez(
        csv_dir / "probes.npz",
        p_amb=p_inf,
        AR=np.interp(probes[0].t, t_tab, AR_tab),
        **{f"x_{probe.name}": probe.probe_location for probe in probes},
        **{f"t_{probe.name}": probe.t for probe in probes},
        **{f"p_{probe.name}": probe.p for probe in probes},
    )
    t_probe = np.asarray(probes[0].t)  # walls at the probe samples
    np.savez(
        csv_dir / "geometry.npz",
        h_th=h_th,
        l_rp=l_rp,
        h_rp=h_rp,
        l_iso=l_iso,
        p_inf=p_inf,
        T_inf=T_inf,
        t=t_probe,
        x=x,
        y_up=np.interp(x - l_rp, x_c, y_c),
        y_low=np.array([geometry.lower_wall(t, x) for t in t_probe]),
    )
