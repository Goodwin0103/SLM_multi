"""Overlay M2 measurement windows on simulated output-plane intensity slices."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from scipy.io import loadmat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, help="M2 target-spots windowed CSV")
    parser.add_argument("mat_dir", type=Path, help="Directory containing propagation MAT files")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--crop-radius", type=int, default=70)
    parser.add_argument("--floor-db", type=float, default=-40.0)
    args = parser.parse_args()

    table = pd.read_csv(args.csv)
    radii = np.sort(table["window_outer_radius_px"].unique())
    modes = np.sort(table["mode"].unique()).astype(int)
    wavelengths = np.sort(table["wavelength_nm"].unique())
    radius_colors = plt.cm.viridis(np.linspace(0.12, 0.92, len(radii)))

    fig, axes = plt.subplots(
        len(modes), len(wavelengths),
        figsize=(4.1 * len(wavelengths), 3.35 * len(modes)),
        squeeze=False, constrained_layout=True,
    )
    image_handle = None

    for row, mode in enumerate(modes):
        matches = sorted(args.mat_dir.glob(f"propagation_multiwl_mode{mode}_*.mat"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one MAT file for mode {mode}, found {matches}")
        mat = loadmat(matches[0])
        intensity_all = np.asarray(mat["output_intensity"], dtype=np.float64)
        mat_wavelengths = np.asarray(mat["wavelengths_m"]).ravel() * 1e9

        for col, wavelength in enumerate(wavelengths):
            ax = axes[row, col]
            wl_index = int(np.argmin(np.abs(mat_wavelengths - wavelength)))
            intensity = intensity_all[wl_index]
            center_row = table[
                (table["mode"] == mode) &
                (table["wavelength_nm"] == wavelength)
            ].iloc[0]
            cy = int(center_row["center_y_px"])
            cx = int(center_row["center_x_px"])
            crop = args.crop_radius
            y0, y1 = max(0, cy - crop), min(intensity.shape[0], cy + crop + 1)
            x0, x1 = max(0, cx - crop), min(intensity.shape[1], cx + crop + 1)
            patch = intensity[y0:y1, x0:x1]
            patch_db = 10 * np.log10(patch / (patch.max() + 1e-30) + 1e-12)

            image_handle = ax.imshow(
                patch_db, origin="lower", cmap="inferno",
                vmin=args.floor_db, vmax=0,
                extent=(x0 - cx, x1 - 1 - cx, y0 - cy, y1 - 1 - cy),
            )
            for radius, color in zip(radii, radius_colors):
                ax.add_patch(Circle((0, 0), radius, fill=False, color=color, linewidth=1.5))
            ax.axhline(0, color="white", alpha=0.25, linewidth=0.6)
            ax.axvline(0, color="white", alpha=0.25, linewidth=0.6)
            ax.set_aspect("equal")
            ax.set_title(f"Mode {mode}, {wavelength:g} nm")
            if row == len(modes) - 1:
                ax.set_xlabel("x from target center (px)")
            if col == 0:
                ax.set_ylabel("y from target center (px)")

    legend = [
        Line2D([0], [0], color=color, linewidth=2, label=f"r = {radius:g} px")
        for radius, color in zip(radii, radius_colors)
    ]
    fig.legend(
        handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.998),
        ncol=len(radii), frameon=False,
    )
    if image_handle is not None:
        cbar = fig.colorbar(image_handle, ax=axes, location="right", shrink=0.55, pad=0.02)
        cbar.set_label("Normalized output intensity (dB)")

    output = args.output or args.csv.with_name(args.csv.stem + "_field_windows.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    print(output)
    print(output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
