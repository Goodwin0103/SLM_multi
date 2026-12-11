"""Plot summed mode-group output fields with physical M2 window radii."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from scipy.io import loadmat


MODE_GROUPS = {1: [1], 2: [2, 3], 3: [4, 5, 6]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("mat_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--crop-radius-px", type=int, default=70)
    parser.add_argument("--floor-db", type=float, default=-40.0)
    args = parser.parse_args()

    table = pd.read_csv(args.csv)
    radii_px = np.sort(table["window_outer_radius_px"].unique())
    wavelengths_nm = np.sort(table["wavelength_nm"].unique())

    mode_data: dict[int, dict] = {}
    for mode in sorted({mode for modes in MODE_GROUPS.values() for mode in modes}):
        matches = sorted(args.mat_dir.glob(f"propagation_multiwl_mode{mode}_*.mat"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one MAT file for mode {mode}, found {matches}")
        mode_data[mode] = loadmat(matches[0])

    reference = mode_data[1]
    pixel_size_m = float(np.asarray(reference["pixel_size"]).ravel()[0])
    pixel_size_mm = pixel_size_m * 1e3
    wavelengths_mat_nm = np.asarray(reference["wavelengths_m"]).ravel() * 1e9
    z_prop_mm = float(np.asarray(reference["z_prop"]).ravel()[0]) * 1e3
    z_layers_mm = float(np.asarray(reference["z_layers"]).ravel()[0]) * 1e3
    z_input_mm = float(np.asarray(reference["z_input_to_first"]).ravel()[0]) * 1e3
    num_layers = 2
    total_distance_mm = z_input_mm + num_layers * z_layers_mm + z_prop_mm

    colors = plt.cm.viridis(np.linspace(0.12, 0.92, len(radii_px)))
    fig, axes = plt.subplots(
        len(MODE_GROUPS), len(wavelengths_nm), figsize=(11.0, 12.0),
        squeeze=False, constrained_layout=True,
    )
    image_handle = None

    for row, (group, modes) in enumerate(MODE_GROUPS.items()):
        for col, wavelength_nm in enumerate(wavelengths_nm):
            wl_idx = int(np.argmin(np.abs(wavelengths_mat_nm - wavelength_nm)))
            summed = np.sum(
                [np.asarray(mode_data[m]["output_intensity"], dtype=np.float64)[wl_idx] for m in modes],
                axis=0,
            )
            center = table[
                (table["mode"] == modes[0]) &
                (table["wavelength_nm"] == wavelength_nm)
            ].iloc[0]
            cy, cx = int(center["center_y_px"]), int(center["center_x_px"])
            crop = args.crop_radius_px
            y0, y1 = max(0, cy - crop), min(summed.shape[0], cy + crop + 1)
            x0, x1 = max(0, cx - crop), min(summed.shape[1], cx + crop + 1)
            patch = summed[y0:y1, x0:x1]
            patch_db = 10 * np.log10(patch / (patch.max() + 1e-30) + 1e-12)
            extent = np.array([x0 - cx, x1 - 1 - cx, y0 - cy, y1 - 1 - cy]) * pixel_size_mm

            ax = axes[row, col]
            image_handle = ax.imshow(
                patch_db, origin="lower", cmap="inferno", extent=extent,
                vmin=args.floor_db, vmax=0,
            )
            for radius_px, color in zip(radii_px, colors):
                ax.add_patch(Circle(
                    (0, 0), radius_px * pixel_size_mm,
                    fill=False, edgecolor=color, linewidth=1.7,
                ))
            ax.axhline(0, color="white", alpha=0.25, linewidth=0.6)
            ax.axvline(0, color="white", alpha=0.25, linewidth=0.6)
            mode_text = ", ".join(str(m) for m in modes)
            ax.set_title(f"Group {group} (Modes {mode_text}), {wavelength_nm:g} nm")
            ax.set_aspect("equal")
            if row == len(MODE_GROUPS) - 1:
                ax.set_xlabel("x from target center (mm)")
            if col == 0:
                ax.set_ylabel("y from target center (mm)")

    legend = [
        Line2D(
            [0], [0], color=color, linewidth=2,
            label=f"r={radius:g} px = {radius * pixel_size_mm:.3f} mm",
        )
        for radius, color in zip(radii_px, colors)
    ]
    fig.legend(
        handles=legend, loc="outside right upper", ncol=1, frameon=False,
        title=(f"Output: {z_prop_mm:.3f} mm after last layer\n"
               f"Input→output: {total_distance_mm:.3f} mm"),
    )
    if image_handle is not None:
        cbar = fig.colorbar(image_handle, ax=axes, location="right", shrink=0.62, pad=0.02)
        cbar.set_label("Normalized summed intensity (dB)")
    output = args.output or args.csv.with_name(args.csv.stem + "_mode_group_field_windows.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    print(f"pixel_size_um={pixel_size_m * 1e6:.6f}")
    print(f"z_prop_mm={z_prop_mm:.6f}")
    print(f"total_distance_mm={total_distance_mm:.6f}")
    print(output)
    print(output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
