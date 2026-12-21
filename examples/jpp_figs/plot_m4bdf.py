# nathan laing
from __future__ import annotations

import pathlib
import subprocess
import sys
from multiprocessing import get_context

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inlet_moc.moc_solution import MOCSolution
from inlet_moc.planar_inlet import PlanarInlet
from inlet_moc.processing import process_solution

# key=value: name=<run> (default flap), movie=1, playback=<s>
args = dict(arg.split("=", 1) for arg in sys.argv[1:])
name = args.get("name", "flap")
movie = args.get("movie", "0") == "1"
playback = float(args.get("playback", 8.0))
n_proc = 6
p_rise = 10.0  # p_b/p_inf marking the rise onset on both records

lc_hth = 6.25  # cowl/throat ratio
theta_c = np.radians(2.2)  # cowl angle
m_inf = 4.03

case_dir = pathlib.Path(__file__).resolve().parent
study_csv = case_dir.parents[1] / "data" / "validation" / "m4bdf_history.csv"
run_dir = (
    pathlib.Path() / "figures" / "csv" / "m4bdf_nasa" / name
)  # where m4bdf_nasa.py ran
anim_dir = pathlib.Path() / "figures" / "anim" / "m4bdf_nasa"
frame_dir = anim_dir / name


def solve_inlet(figdir):
    # ramp/cowl moc to the isolator entrance
    l_c = lc_hth * h_th
    x_cle = l_rp - l_c * np.cos(theta_c)
    y_cle = h_rp + h_th - l_c * np.sin(theta_c)
    centerbody = np.column_stack(([0.0, l_rp, l_rp + l_iso], [0.0, h_rp, h_rp]))
    cowl = np.column_stack(
        ([x_cle, l_rp, l_rp + l_iso], [y_cle, h_rp + h_th, h_rp + h_th])
    )
    moc = MOCSolution(
        inlet=PlanarInlet(centerbody, cowl),
        Mach=m_inf,
        theta=0.0,
        T_amb=T_inf,
        p_amb=p_inf,
        N_idl=100,
        x_stop=l_rp,
        verbose=False,
        plot_during_solve=False,
        figdir=figdir,
    )
    moc.solve_inlet()
    return moc, centerbody, cowl


def plot_axes(ax, xlabel, ylabel):
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.minorticks_on()
    ax.grid(True, which="major", color="0.88", linewidth=0.6)
    ax.grid(True, which="minor", color="0.93", linewidth=0.4)


def plot_frame(n):
    # snapshot n is probe sample n + 1
    s = snapshots[n]
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 9))
    for ax, (key, ylabel, ylim) in zip(axs, panels, strict=True):
        ax.plot(s["x"], s[key], c="maroon")
        ax.plot(moc[key][0], moc[key][1], c="b")
        ax.axvline(l_rp / h_th, c="k", ls=(0, (6, 3)), lw=2.0, zorder=5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(ylim)
        wall_ax = ax.twinx()  # walls as a sketch
        wall_ax.set_zorder(-1)
        ax.set_zorder(1)
        ax.patch.set_visible(False)
        for x_q, y_q in (
            (g["x"], g["y_up"]),
            (g["x"], g["y_low"][n + 1]),
            (x_w, y_centerbody),
            (x_w, y_cowl),
        ):
            wall_ax.plot(x_q / h_th, y_q / h_th, color="0.5", linewidth=1.0)
        wall_ax.set_aspect("equal", adjustable="datalim")
        wall_ax.set_yticks([])
    axs[0].axhline(1.0, color="r", linestyle="--")
    label_transform = axs[0].get_xaxis_transform()
    for x_text, label, color in (
        (0.5 * l_rp / h_th, "MOC", "b"),
        (0.5 * (l_rp / h_th + s["x"][-1]), "StanShock", "maroon"),
    ):
        axs[0].text(
            x_text,
            1.03,
            label,
            color=color,
            ha="center",
            va="bottom",
            transform=label_transform,
            clip_on=False,
        )
    axs[-1].set_xlabel(r"$x/H_{th}$")
    axs[-1].set_xlim(0.0, s["x"][-1])
    fig.suptitle(rf"$t = {t_snap[n] * 1e3:.2f}$ ms")
    fig.tight_layout()
    fig.savefig(frame_dir / f"frame_{n:05d}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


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
    }
)

# eager loads: forked workers cannot share an npz
with np.load(run_dir / "geometry.npz") as f:
    g = dict(f)
with np.load(run_dir / "shock_history.npz") as f:
    history = dict(f)
with np.load(run_dir / "probes.npz") as f:
    probes = dict(f)
h_th, l_rp, h_rp, l_iso, p_inf, T_inf = (
    g[k] for k in ("h_th", "l_rp", "h_rp", "l_iso", "p_inf", "T_inf")
)
include_flap = bool(history["include_flap"])

# probe pressures and AR against the cfd
study = np.genfromtxt(study_csv, delimiter=",", names=True)
study = study[np.isfinite(study["tSec"])]
t_cfd = history["t_open"] + study["tSec"] * history["t_f"]
cfd_label = "CFD"
if include_flap:
    # quasi-1d stays started until the throat chokes (AR < 0.885), the cfd pressurizes from AR ~ 3.3:
    # align the p_b rise onsets in time and keep our real AR(t)
    on = probes["t_exit"] >= history["t_open"]
    rise = probes["p_exit"][on] / p_inf > p_rise
    if rise.any() and np.any(study["pb_p1"] > p_rise):
        dt_rise = (
            probes["t_exit"][on][np.argmax(rise)]
            - t_cfd[np.argmax(study["pb_p1"] > p_rise)]
        )
        t_cfd = t_cfd + dt_rise
        cfd_label = rf"CFD, $+{dt_rise * 1e3:.1f}$ ms"
        print(
            f"cfd shifted by {dt_rise * 1e3:.2f} ms to align the p_b > {p_rise:.0f} p_inf onsets"
        )
t_end = max(history["t_end"], t_cfd[-1])
fig, axs = plt.subplots(
    2 if include_flap else 1,
    1,
    sharex=True,
    layout="constrained",
    figsize=(4, 6) if include_flap else (4, 4),
    squeeze=False,
)
ax = axs[0, 0]
for probe_name, column, color, label in (
    ("exit", "pb_p1", "black", r"$p_b$"),
    ("iso_out", "pOut_p1", "red", "isolator outlet"),
    ("iso_in", "pIn_p1", "blue", "isolator inlet"),
):
    ax.plot(
        probes[f"t_{probe_name}"] * 1e3,
        probes[f"p_{probe_name}"] / p_inf,
        color=color,
        linewidth=0.8,
        label=label,
    )
    ax.plot(t_cfd * 1e3, study[column], color=color, ls="--", linewidth=0.8)
ax.plot([], [], color="black", ls="--", linewidth=0.8, label=cfd_label)
plot_axes(ax, "" if include_flap else r"$t$ [ms]", r"$p/p_{\infty}$")
ax.legend(loc="center left")
if include_flap:
    ax = axs[1, 0]
    ax.plot(probes["t_exit"] * 1e3, probes["AR"], color="black")
    plot_axes(ax, r"$t$ [ms]", r"$AR$")
ax.set_xlim(0.0, t_end * 1e3)
out = case_dir / f"m4bdf_probe_history_{name}.pdf"
fig.savefig(out, dpi=600)
plt.close(fig)
print(f"wrote {out}")

if movie:
    anim_dir.mkdir(parents=True, exist_ok=True)
    moc_solution, centerbody, cowl = solve_inlet(anim_dir)
    avg = np.asarray(
        process_solution(
            moc_solution, mode="analytical", nx=100, figdir=anim_dir
        ).average_profile
    )
    moc = {
        "M": (avg[:, 0] / h_th, avg[:, 6]),
        "p": (avg[:, 0] / h_th, avg[:, 3] / p_inf),
        "T": (avg[:, 0] / h_th, avg[:, 5] / T_inf),
    }
    x_w = np.unique(np.concatenate((centerbody[:, 0], cowl[:, 0])))
    x_w = x_w[x_w <= l_rp]
    y_centerbody = (
        np.interp(x_w, centerbody[:, 0], centerbody[:, 1]) - h_rp
    )  # isolator floor at 0
    y_cowl = (
        np.where(x_w >= cowl[0, 0], np.interp(x_w, cowl[:, 0], cowl[:, 1]), np.nan)
        - h_rp
    )

    plt.rcParams.update(
        dict.fromkeys(
            (
                "font.size",
                "axes.titlesize",
                "axes.labelsize",
                "xtick.labelsize",
                "ytick.labelsize",
                "figure.titlesize",
            ),
            18,
        )
    )
    csv_files = sorted(run_dir.glob("state_*.csv"))
    t_snap = g["t"][1 : len(csv_files) + 1]
    snapshots = []
    for path in csv_files:
        d = np.genfromtxt(path, delimiter=",", names=True)
        snapshots.append(
            {
                "x": d["x"] / h_th,
                "M": d["mach"],
                "p": d["p"] / p_inf,
                "T": d["T"] / T_inf,
            }
        )
    panels = (  # y-limits fixed over the run
        ("M", r"$M$", (0.0, max(4.0, np.ceil(max(s["M"].max() for s in snapshots))))),
        (
            "p",
            r"$p/p_{\infty}$",
            (0.0, 10.0 * np.ceil(max(s["p"].max() for s in snapshots) / 10.0)),
        ),
        ("T", r"$T/T_{\infty}$", (0.5, np.ceil(max(s["T"].max() for s in snapshots)))),
    )
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old in frame_dir.glob("frame_*.png"):
        old.unlink()
    with get_context("fork").Pool(n_proc) as pool:  # workers inherit the snapshots
        pool.map(plot_frame, range(len(snapshots)))
    fps = len(snapshots) / playback
    out = case_dir / f"m4bdf_movie_{name}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            f"{fps:.6f}",
            "-i",
            str(frame_dir / "frame_%05d.png"),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
    )
    print(
        f"{len(snapshots)} frames, t = {t_snap[0] * 1e3:.2f} to {t_snap[-1] * 1e3:.2f} ms -> {out} "
        f"({playback:.1f} s at {fps:.2f} fps)"
    )
