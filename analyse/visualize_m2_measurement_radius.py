"""Visualize the measurement radii and radius dependence in an M2 CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    required = {
        "group", "wavelength_nm", "window_outer_radius_px", "M2_mean",
        "M2_min", "M2_max", "mean_energy_fraction",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    radii = np.sort(data["window_outer_radius_px"].unique())
    wavelengths = np.sort(data["wavelength_nm"].unique())
    groups = np.sort(data["group"].unique())
    colors = dict(zip(wavelengths, ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]))
    markers = dict(zip(groups, ["o", "s", "^", "D", "P", "X"]))

    fig = plt.figure(figsize=(12.2, 4.2), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=(0.85, 1.25, 1.25))
    ax_radius = fig.add_subplot(grid[0, 0])
    ax_m2 = fig.add_subplot(grid[0, 1])
    ax_energy = fig.add_subplot(grid[0, 2])

    # Concentric-window schematic, drawn to scale in pixels.
    max_radius = float(radii.max())
    circle_colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(radii)))
    for radius, color in reversed(list(zip(radii, circle_colors))):
        ax_radius.add_patch(
            Circle((0, 0), radius, facecolor="none", edgecolor=color, linewidth=2.2)
        )
    angle = np.deg2rad(35)
    for radius, color in zip(radii, circle_colors):
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        ax_radius.plot([0, x], [0, y], color=color, linewidth=1.1, alpha=0.8)
        ax_radius.text(x + 2, y + 1, f"r = {radius:g} px", color=color, fontsize=9)
    ax_radius.scatter([0], [0], color="black", s=18, zorder=5)
    pad = max_radius * 1.2
    ax_radius.set(xlim=(-pad, pad), ylim=(-pad, pad), aspect="equal",
                  xlabel="x offset (px)", ylabel="y offset (px)",
                  title="Measurement windows")

    for group in groups:
        for wavelength in wavelengths:
            subset = data[
                (data["group"] == group) & (data["wavelength_nm"] == wavelength)
            ].sort_values("window_outer_radius_px")
            label = f"Group {group}, {wavelength:g} nm"
            x = subset["window_outer_radius_px"].to_numpy()
            y = subset["M2_mean"].to_numpy()
            lower = y - subset["M2_min"].to_numpy()
            upper = subset["M2_max"].to_numpy() - y
            ax_m2.errorbar(
                x, y, yerr=np.vstack((lower, upper)), color=colors[wavelength],
                marker=markers[group], linewidth=1.7, markersize=5.5, capsize=3,
                label=label,
            )
            ax_energy.plot(
                x, 100 * subset["mean_energy_fraction"].to_numpy(),
                color=colors[wavelength], marker=markers[group], linewidth=1.7,
                markersize=5.5, label=label,
            )

    for axis in (ax_m2, ax_energy):
        axis.set_xticks(radii)
        axis.grid(True, alpha=0.25)
        axis.set_xlabel("Measurement radius (px)")
    ax_m2.set_ylabel(r"Mean $M^2$")
    ax_m2.set_title(r"$M^2$ versus measurement radius")
    ax_energy.set_ylabel("Energy inside window (%)")
    ax_energy.set_title("Captured energy versus measurement radius")
    ax_energy.legend(loc="best", fontsize=8, frameon=False)

    output = args.output or args.csv.with_name(args.csv.stem + "_radius_visualization.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    print(output)
    print(output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
