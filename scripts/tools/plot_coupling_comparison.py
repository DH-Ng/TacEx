"""Figures for the coupling comparison (``docs/reports/coupling_comparison_report.md``).

Reads ``docs/reports/coupling_comparison_data/runs.csv`` and writes PDF and PNG figures to ``docs/reports/figures/``.

Each row of the CSV is one ``[R]`` line of a measurement run (every 30 physics steps = 0.5 s). To rebuild the CSV from raw run logs:

    python scripts/tools/plot_coupling_comparison.py --parse A_4mm=run_a.log B_8it=run_b.log ...

Usage (plain matplotlib, no Isaac Sim needed):

    python scripts/tools/plot_coupling_comparison.py
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "docs/reports/coupling_comparison_data/runs.csv"
OUT = REPO / "docs/reports/figures"

LINE = re.compile(
    r"^\[R\]\s+(?P<step>\d+)\s+(?P<phase>\S+)\s+cube_z=\s*(?P<z>-?[\d.]+)\s+gel_err=\s*(?P<gel>[\d.]+)\s+"
    r"back_err=\s*(?P<back>[\d.]+)\s+fingers=\s*(?P<fing>[\d.]+)\s+\|\|\s+drive F\s+(?P<fl>[+-][\d.]+)/(?P<fr>[+-][\d.]+) N\s+"
    r"arm\|qd\|max\s+(?P<qd>[\d.]+)\s+\|\s+grip est \+y/-y pad:\s+(?P<gp>[\d.]+)/\s*(?P<gm>[\d.]+) N, contacts\s+(?P<n>\d+)"
)
FIELDS = [
    "run", "step", "time_s", "phase", "cube_z_mm", "gel_err_mm", "back_err_mm", "finger_mm",
    "drive_force_left_N", "drive_force_right_N", "arm_speed_max", "grip_plus_y_N", "grip_minus_y_N", "contacts",
]


def parse_log(name: str, path: Path) -> list[dict]:
    rows = []
    for text in path.read_text(errors="ignore").splitlines():
        m = LINE.match(text)
        if m:
            g = m.groupdict()
            rows.append(
                dict(
                    run=name, step=int(g["step"]), time_s=int(g["step"]) / 60, phase=g["phase"], cube_z_mm=g["z"],
                    gel_err_mm=g["gel"], back_err_mm=g["back"], finger_mm=g["fing"], drive_force_left_N=g["fl"],
                    drive_force_right_N=g["fr"], arm_speed_max=g["qd"], grip_plus_y_N=g["gp"], grip_minus_y_N=g["gm"],
                    contacts=g["n"],
                )
            )
    return rows


def load() -> dict[str, dict[str, list[float]]]:
    runs: dict[str, dict[str, list[float]]] = {}
    with DATA.open() as f:
        for row in csv.DictReader(f):
            r = runs.setdefault(row["run"], {k: [] for k in FIELDS if k not in ("run", "phase")})
            for k in r:
                r[k].append(float(row[k]))
    for r in runs.values():  # derived: mean force per finger / per pad
        r["drive"] = [(abs(a) + abs(b)) / 2 for a, b in zip(r["drive_force_left_N"], r["drive_force_right_N"])]
        r["grip"] = [(a + b) / 2 for a, b in zip(r["grip_plus_y_N"], r["grip_minus_y_N"])]
    return runs


# Reference palette (light surface), categorical slots in fixed order.
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"

# run key -> (label, colour, line style)
STYLE = {
    "A_4mm": ("A: ours (pinning + feedback)", BLUE, "-"),
    "B_8it": ("B: ADMM, 8 iterations", ORANGE, "-"),
    "B_4it": ("B: ADMM, 4 iterations", AQUA, "--"),
    "B_2it": ("B: ADMM, 2 iterations", YELLOW, "-."),
    "B_old": ("B: ADMM, old settings", MAGENTA, ":"),
}


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8, length=3)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT / name}.pdf/.png")


def end_label(ax, t, y, text, colour, dy=0.0):
    ax.annotate(text, (t[-1], y[-1]), xytext=(4, dy), textcoords="offset points", fontsize=7, color=INK,
                va="center", annotation_clip=False)


def fig_height(runs, plt):
    """Cube height over time: who holds how long."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for key, (label, colour, ls) in STYLE.items():
        if key in runs:
            r = runs[key]
            ax.plot(r["time_s"], r["cube_z_mm"], color=colour, ls=ls, lw=2, label=label)
    ax.set_xlabel("time [s]", fontsize=9, color=INK)
    ax.set_ylabel("cube height [mm]", fontsize=9, color=INK)
    ax.set_xlim(0, 20)
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=1)
    style_axes(ax)
    save(fig, "fig_cube_height")


def fig_forces(runs, plt):
    """Finger drive force against the contact force estimate: how much force reaches the finger.

    Colour = run (as in the other figures), solid grey = contact force estimate, dashed colour = finger drive force.
    """
    from matplotlib.lines import Line2D

    keys = [k for k in STYLE if k in runs]
    short = {"A_4mm": "A: ours", "B_8it": "B: 8 it.", "B_4it": "B: 4 it.", "B_2it": "B: 2 it.", "B_old": "B: old\nsettings"}
    fig, axes = plt.subplots(1, len(keys), figsize=(7.2, 2.3), sharey=True)
    for ax, key in zip(axes, keys):
        r = runs[key]
        colour = STYLE[key][1]
        ax.plot(r["time_s"], r["grip"], color=MUTED, lw=2.4)
        ax.plot(r["time_s"], r["drive"], color=colour, lw=2, ls="--")
        ax.set_title(short[key], fontsize=8, color=INK)
        ax.set_xlabel("time [s]", fontsize=8, color=INK)
        ax.set_xlim(0, 20)
        style_axes(ax)
    axes[0].text(0.5, 0.45, "equal by\nconstruction\n(feedback)", transform=axes[0].transAxes, fontsize=6, color=MUTED)
    axes[0].set_ylabel("force per pad / finger [N]", fontsize=8, color=INK)
    handles = [
        Line2D([0], [0], color=MUTED, lw=2.4, label="contact force (VBD estimate)"),
        Line2D([0], [0], color=INK, lw=2, ls="--", label="finger drive force (colour = run)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig_forces")


def fig_fraction(runs, plt):
    """Share of the contact force that arrives at the finger drive, for the ADMM settings."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.axhline(1.0, color=MUTED, lw=0.8)
    for key in ("B_old", "B_2it", "B_4it", "B_8it"):
        if key in runs:
            r = runs[key]
            t = [a for a, g in zip(r["time_s"], r["grip"]) if g > 0.5]
            y = [d / g for d, g in zip(r["drive"], r["grip"]) if g > 0.5]
            label, colour, ls = STYLE[key]
            ax.plot(t, y, color=colour, ls=ls, lw=2, label=label)
    ax.set_ylim(0, 1.4)
    ax.set_xlim(0, 20)
    ax.set_xlabel("time [s]", fontsize=9, color=INK)
    ax.set_ylabel("finger drive force / contact force", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    style_axes(ax)
    save(fig, "fig_force_fraction")


def fig_drift(runs, plt):
    """Pad back nodes off the link pose (pinning: 0 by construction)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for key, (label, colour, ls) in STYLE.items():
        if key in runs:
            r = runs[key]
            ax.plot(r["time_s"], r["back_err_mm"], color=colour, ls=ls, lw=2, label=label)
    ax.set_xlabel("time [s]", fontsize=9, color=INK)
    ax.set_ylabel("pad back nodes off link pose [mm]", fontsize=9, color=INK)
    ax.set_xlim(0, 20)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    style_axes(ax)
    save(fig, "fig_back_drift")


def fig_method(plt):
    """How the forces in the figures were obtained."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, 4)
    ax.axis("off")

    def box(x, y, w, h, text, colour):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=colour, lw=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=INK, wrap=True)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))

    box(0.1, 2.6, 2.1, 1.0, "VBD gel contacts\n(penalty $k\\cdot$penetration\nper particle)", MUTED)
    box(2.9, 2.6, 2.1, 1.0, "contact force estimate\n$F$ per pad\n(reference in all plots)", MUTED)
    box(5.7, 2.6, 2.1, 1.0, "A: spring in finger drive\n$q^*=\\frac{k_p q_{cmd}+F+k_c q}{k_p+k_c}$", BLUE)
    box(8.2, 2.6, 1.7, 1.0, "finger drive force\n$k_p(q_{cmd}-q)-k_d\\dot q$", BLUE)
    arrow(2.2, 3.1, 2.9, 3.1)
    arrow(5.0, 3.1, 5.7, 3.1)
    arrow(7.8, 3.1, 8.2, 3.1)
    box(0.1, 0.4, 2.1, 1.0, "B: ADMM attachments\n(back nodes to link)", ORANGE)
    box(2.9, 0.4, 2.1, 1.0, "ADMM iterations\n$\\gamma$, $\\beta$, rho", ORANGE)
    box(5.7, 0.4, 2.1, 1.0, "force through the\nattachments to the link", ORANGE)
    arrow(2.2, 0.9, 2.9, 0.9)
    arrow(5.0, 0.9, 5.7, 0.9)
    ax.annotate("", (8.9, 2.6), (7.8, 0.9), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))
    ax.text(5.0, -0.25, "same readout for A and B: finger drive force, compared with the contact force estimate",
            ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_method")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parse", nargs="+", metavar="NAME=LOG", help="Build runs.csv from raw run logs, then plot.")
    args = parser.parse_args()
    if args.parse:
        rows = []
        for item in args.parse:
            name, _, path = item.partition("=")
            rows += parse_log(name, Path(path))
        DATA.parent.mkdir(parents=True, exist_ok=True)
        with DATA.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {DATA}: {len(rows)} rows")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = load()
    fig_height(runs, plt)
    fig_forces(runs, plt)
    fig_fraction(runs, plt)
    fig_drift(runs, plt)
    fig_method(plt)


if __name__ == "__main__":
    main()
