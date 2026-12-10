"""Draw the full M4BDF inlet schematic and save it as a PDF.

The plotted coordinates and every dimensional annotation are in centimetres.
Matplotlib's filled triangular arrowheads are used as the equivalent of TikZ's
``Stealth`` arrow tip. Run this file directly to regenerate the figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyArrowPatch


# Geometry (cm and radians).
L_RP = 24.816
H_RP = 4.826
H_TH = 1.016
L_ISO = 12.7 * H_TH
L_BD = 12.903
L_CF = 50.165
L_COWL = 6.25 * H_TH

# Original upper-wall peak height from the M4BDF geometry.
H_TOT = 6.985
H_RT = H_RP + H_TH

THETA_C = np.deg2rad(2.2)

L_C_AFT = 1.24 * L_BD
L_CF_REAL = L_CF - L_C_AFT
L_BF_REAL = L_CF - L_BD
DH_C = H_TOT - H_RT

# Upper wall, expressed locally from the ramp trailing edge.
XC = np.array(
    [
        0.0,
        L_ISO,
        L_ISO + L_BD,
        L_ISO + 1.24 * L_BD,
        L_ISO + 1.24 * L_BD + 0.63 * L_CF_REAL,
        L_ISO + 1.24 * L_BD + 0.82 * L_CF_REAL,
        L_ISO + 1.24 * L_BD + L_CF_REAL,
    ]
)
YC_LOCAL = np.array(
    [
        H_TH,
        H_TH,
        H_TH,
        H_TH + DH_C,
        H_TH + DH_C,
        H_TH - 0.1 * DH_C,
        H_TH - 0.1 * DH_C,
    ]
)

# Lower wall: isolator, curved shoulder, and combustor floor. The aft flap is
# intentionally omitted from this schematic variant.
XB1 = L_ISO
XB2 = XB1 + L_BD
XB3 = XB2 + 0.6 * L_BF_REAL
XB4 = XC[-1]
SHOULDER_HALF_WIDTH = 0.5 * H_TH
XB1_L = XB1 - SHOULDER_HALF_WIDTH
XB1_R = XB1 + SHOULDER_HALF_WIDTH
LOWER_SLOPE = -H_RP / (XB2 - XB1)


def _shoulder_y(x_local: np.ndarray) -> np.ndarray:
    """Cubic Hermite transition from the isolator to the combustor ramp."""
    s = (x_local - XB1_L) / (XB1_R - XB1_L)
    h = XB1_R - XB1_L
    y_right = LOWER_SLOPE * (XB1_R - XB1)
    return (
        (-2.0 * s**3 + 3.0 * s**2) * y_right
        + (s**3 - s**2) * h * LOWER_SLOPE
    )


def lower_wall_local(x_local: np.ndarray) -> np.ndarray:
    """Return the lower wall relative to the ramp trailing-edge height."""
    x_local = np.asarray(x_local, dtype=float)
    y = np.zeros_like(x_local)

    shoulder = (x_local > XB1_L) & (x_local < XB1_R)
    y[shoulder] = _shoulder_y(x_local[shoulder])

    combustor_ramp = (x_local >= XB1_R) & (x_local <= XB2)
    y[combustor_ramp] = LOWER_SLOPE * (x_local[combustor_ramp] - XB1)
    y[x_local > XB2] = -H_RP

    return y


# Annotation helpers.
WALL_LW = 1.5
DIM_LW = 0.75
STEALTH = "<|-|>"
FONT_SIZE = 18

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "text.usetex": True,
    }
)


def _double_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    mutation_scale: float = 8.0,
) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": STEALTH,
            "facecolor": "black",
            "edgecolor": "black",
            "lw": DIM_LW,
            "mutation_scale": mutation_scale,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        annotation_clip=False,
    )


def horizontal_dimension(
    ax: Axes,
    x0: float,
    x1: float,
    y: float,
    wall_y0: float,
    wall_y1: float,
    label: str,
    *,
    label_above: bool = True,
    label_centered: bool = False,
) -> None:
    ax.plot([x0, x0], [wall_y0, y], color="black", lw=DIM_LW, clip_on=False)
    ax.plot([x1, x1], [wall_y1, y], color="black", lw=DIM_LW, clip_on=False)
    _double_arrow(ax, (x0, y), (x1, y))
    dy = 0.0 if label_centered else (0.28 if label_above else -0.32)
    va = "center" if label_centered else ("bottom" if label_above else "top")
    bbox = (
        {"facecolor": "white", "edgecolor": "none", "pad": 1.2}
        if label_centered
        else None
    )
    ax.text(
        (x0 + x1) / 2.0,
        y + dy,
        label,
        ha="center",
        va=va,
        fontsize=FONT_SIZE,
        bbox=bbox,
        zorder=20,
    )


def vertical_dimension(
    ax: Axes,
    x: float,
    y0: float,
    y1: float,
    wall_x: float,
    label: str,
    *,
    label_side: str = "right",
    label_position: tuple[float, float] | None = None,
) -> None:
    ax.plot([wall_x, x], [y0, y0], color="black", lw=DIM_LW, clip_on=False)
    ax.plot([wall_x, x], [y1, y1], color="black", lw=DIM_LW, clip_on=False)
    _double_arrow(ax, (x, y0), (x, y1), mutation_scale=7.0)
    dx = 0.34 if label_side == "right" else -0.34
    ha = "left" if label_side == "right" else "right"
    if label_position is None:
        label_position = (x + dx, (y0 + y1) / 2.0)
    else:
        ha = "center"
    ax.text(*label_position, label, ha=ha, va="center", fontsize=FONT_SIZE)


def angled_dimension(
    ax: Axes,
    start: np.ndarray,
    end: np.ndarray,
    label: str,
    *,
    offset: float,
) -> None:
    tangent = end - start
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    q0 = start + offset * normal
    q1 = end + offset * normal
    ax.plot([start[0], q0[0]], [start[1], q0[1]], color="black", lw=DIM_LW)
    ax.plot([end[0], q1[0]], [end[1], q1[1]], color="black", lw=DIM_LW)
    _double_arrow(ax, tuple(q0), tuple(q1))
    mid = 0.5 * (q0 + q1) + 0.25 * normal
    rotation = np.rad2deg(np.arctan2(tangent[1], tangent[0]))
    ax.text(
        mid[0],
        mid[1],
        label,
        ha="center",
        va="bottom",
        fontsize=FONT_SIZE,
        rotation=rotation,
        rotation_mode="anchor",
    )


def angle_arrow(
    ax: Axes,
    center: tuple[float, float],
    radius: float,
    theta0: float,
    theta1: float,
    label: str,
    *,
    label_radius: float | None = None,
    label_position: tuple[float, float] | None = None,
) -> None:
    """Draw a circular, single-ended Stealth-style angle arrow."""
    angles = np.linspace(theta0, theta1, 32)
    vertices = np.column_stack(
        (
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles),
        )
    )
    codes = np.full(len(vertices), MplPath.LINETO, dtype=np.uint8)
    codes[0] = MplPath.MOVETO
    path = MplPath(vertices, codes)
    arrow = FancyArrowPatch(
        path=path,
        arrowstyle="-|>",
        mutation_scale=7.0,
        facecolor="black",
        edgecolor="black",
        lw=DIM_LW,
        fill=True,
        clip_on=False,
    )
    ax.add_patch(arrow)

    theta_mid = 0.5 * (theta0 + theta1)
    r_label = label_radius if label_radius is not None else radius + 0.6
    if label_position is None:
        label_position = (
            center[0] + r_label * np.cos(theta_mid),
            center[1] + r_label * np.sin(theta_mid),
        )
    ax.text(
        label_position[0],
        label_position[1],
        label,
        ha="center",
        va="center",
        fontsize=FONT_SIZE,
    )


def build_figure(*, show_annotations: bool = True) -> tuple[plt.Figure, Axes]:
    """Build the ramp-isolator-combustor schematic without the aft flap."""
    x_local = np.linspace(0.0, XB3, 600)
    x_internal = L_RP + x_local
    y_lower_internal = H_RP + lower_wall_local(x_local)
    x_lower = np.concatenate(([0.0], x_internal))
    y_lower = np.concatenate(([0.0], y_lower_internal))

    x_upper_internal = L_RP + XC
    y_upper_internal = H_RP + YC_LOCAL
    cowl_le = np.array(
        [
            L_RP - L_COWL * np.cos(THETA_C),
            H_RT - L_COWL * np.sin(THETA_C),
        ]
    )
    throat_upper = np.array([L_RP, H_RT])
    x_upper = np.concatenate(([cowl_le[0]], x_upper_internal))
    y_upper = np.concatenate(([cowl_le[1]], y_upper_internal))

    figure_height = 3.1 if show_annotations else 1.2
    fig, ax = plt.subplots(figsize=(7.0, figure_height))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.055, top=0.965)

    # Hatch only the solid side of the lower wall, matching PlanarInlet.plot_inlet.
    hatch_depth = 0.62
    ax.fill_between(
        x_lower,
        y_lower,
        y_lower - hatch_depth,
        facecolor="none",
        edgecolor="0.55",
        hatch="///",
        linewidth=0.0,
        zorder=1,
    )
    ax.fill_between(
        x_upper,
        y_upper,
        y_upper + hatch_depth,
        facecolor="none",
        edgecolor="0.55",
        hatch="///",
        linewidth=0.0,
        zorder=1,
    )

    # All physical inlet boundaries are black with lw=1.5.
    ax.plot(x_lower, y_lower, color="black", lw=WALL_LW, zorder=5)
    ax.plot(x_upper, y_upper, color="black", lw=WALL_LW, zorder=5)

    if not show_annotations:
        ax.set_xlim(-1.0, x_upper_internal[-1] + 1.0)
        ax.set_ylim(-1.0, H_TOT + hatch_depth + 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        return fig, ax

    # Linear dimensions.
    horizontal_dimension(
        ax,
        0.0,
        L_RP,
        0.0,
        0.0,
        H_RP,
        r"$L_{\mathrm{rp}}$",
        label_centered=True,
    )
    horizontal_dimension(
        ax,
        L_RP,
        L_RP + L_ISO,
        0.0,
        H_RP,
        H_RP,
        r"$L_{\mathrm{iso}}$",
        label_centered=True,
    )
    vertical_dimension(
        ax,
        L_RP + L_ISO,
        H_RP,
        H_RT,
        L_RP + L_ISO,
        r"$H_{\mathrm{th}}$",
        label_side="right",
        label_position=(L_RP + L_ISO + 3.3, 7.15),
    )
    angled_dimension(
        ax,
        cowl_le,
        throat_upper,
        r"$L_c$",
        offset=2.45,
    )

    # Angular dimensions. Dashed construction lines define each x-axis datum.
    theta_ramp = np.arctan2(H_RP, L_RP)
    beta_center = np.array([0.5 * L_RP - 2.4, 3.45])
    construction_length = 5.2
    for theta in (THETA_C, theta_ramp):
        ax.plot(
            [beta_center[0], beta_center[0] + construction_length * np.cos(theta)],
            [beta_center[1], beta_center[1] + construction_length * np.sin(theta)],
            color="black",
            lw=0.55,
            ls=(0, (3, 2)),
        )
    angle_arrow(
        ax,
        tuple(beta_center),
        3.2,
        THETA_C,
        theta_ramp,
        r"$\theta_{\beta}$",
        label_position=(0.5 * L_RP, 4.35),
    )

    ax.plot(
        [cowl_le[0], cowl_le[0] + 6.0],
        [cowl_le[1], cowl_le[1]],
        color="black",
        lw=0.55,
        ls=(0, (3, 2)),
    )
    angle_arrow(
        ax,
        tuple(cowl_le),
        4.2,
        0.0,
        THETA_C,
        r"$\theta_c$",
        label_radius=5.3,
        label_position=(21.5, 6.8),
    )

    # Draw the coordinate diad last so both axes visibly share the exact inlet
    # tip at (0, 0), with positive x pointing downstream.
    diad_origin = (0.0, 0.0)
    diad_arrow = {
        "arrowstyle": "-|>",
        "mutation_scale": 9,
        "lw": 0.9,
        "facecolor": "black",
        "edgecolor": "black",
        "shrinkA": 0,
        "shrinkB": 0,
    }
    ax.annotate(
        "",
        xy=(3.8, 0.0),
        xytext=diad_origin,
        arrowprops=diad_arrow,
        annotation_clip=False,
        zorder=50,
    )
    ax.annotate(
        "",
        xy=(0.0, 2.45),
        xytext=diad_origin,
        arrowprops=diad_arrow,
        annotation_clip=False,
        zorder=50,
    )
    ax.text(2.1, -0.55, r"$x$", ha="center", va="top", fontsize=FONT_SIZE)
    ax.text(0.42, 1.95, r"$y$", ha="left", va="center", fontsize=FONT_SIZE)

    assert np.isclose(np.max(y_upper), H_TOT)
    ax.set_xlim(-2.0, x_upper_internal[-1] + 2.0)
    ax.set_ylim(-3.0, 10.5)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    return fig, ax


def main() -> None:
    output_dir = Path(__file__).resolve().parents[1] / "output" / "pdf"
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = (
        ("m4bdf_schematic.pdf", True),
        ("m4bdf_simplified_no_flap.pdf", False),
    )
    for filename, show_annotations in variants:
        output = output_dir / filename
        fig, _ = build_figure(show_annotations=show_annotations)
        fig.savefig(
            output,
            format="pdf",
            dpi=600,
            metadata={"Creator": "Matplotlib"},
        )
        plt.close(fig)
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
