"""Recompute target-spot M² from the saved complex-field model.

Each eigenmode is propagated separately.  Mode-group irradiance is the
incoherent sum of its constituent eigenmode irradiances.  A circular aperture
with a cosine edge selects the target spot at the trained output plane.  The
selected complex fields are propagated to several z planes, and their D4σ
widths are fit to the second-moment propagation parabola.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle
from scipy.io import loadmat

from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_model import D2NNModelMultiWL, PropagationMultiWL, complex_pad
from odnn_processing import pad_field_to_layer


GROUPS = {1: (1,), 2: (2, 3), 3: (4, 5, 6)}
OFFSETS_M = np.arange(-100, 101, 25, dtype=float) * 1e-3


def second_moments(intensity: np.ndarray, dx: float) -> tuple[float, float, float]:
    power = float(intensity.sum(dtype=np.float64))
    if power <= 0:
        raise ValueError("Zero beam power")
    h, w = intensity.shape
    x = (np.arange(w, dtype=float) - (w - 1) / 2) * dx
    y = (np.arange(h, dtype=float) - (h - 1) / 2) * dx
    px = intensity.sum(axis=0, dtype=np.float64)
    py = intensity.sum(axis=1, dtype=np.float64)
    mx = float(px @ x / power)
    my = float(py @ y / power)
    sx2 = float(px @ ((x - mx) ** 2) / power)
    sy2 = float(py @ ((y - my) ** 2) / power)
    return sx2, sy2, power


def fit_m2(z: np.ndarray, variance: np.ndarray, wavelength: float) -> dict[str, float]:
    # σ²(z) = a z² + b z + c.  Beam phase-space determinant is ac - b²/4.
    a, b, c = np.polyfit(z, variance, 2)
    determinant = a * c - (b / 2) ** 2
    if a <= 0 or determinant <= 0:
        raise ValueError(f"Invalid beam fit: a={a:g}, determinant={determinant:g}")
    fitted = a * z**2 + b * z + c
    ss_res = float(np.sum((variance - fitted) ** 2))
    ss_tot = float(np.sum((variance - variance.mean()) ** 2))
    z_waist = -b / (2 * a)
    waist_sigma = np.sqrt(determinant / a)
    return {
        "M2": float(4 * np.pi * np.sqrt(determinant) / wavelength),
        "D4sigma_waist_um": float(4 * waist_sigma * 1e6),
        "waist_z_from_output_mm": float(z_waist * 1e3),
        "fit_r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else 1.0,
        "a": float(a), "b": float(b), "c": float(c),
    }


def soft_aperture(shape: tuple[int, int], cx: float, cy: float,
                  radius: float, edge: float) -> np.ndarray:
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    rr = np.hypot(xx - cx, yy - cy)
    inner = radius - edge / 2
    outer = radius + edge / 2
    weight = np.ones(shape, dtype=np.float32)
    weight[rr >= outer] = 0
    transition = (rr > inner) & (rr < outer)
    weight[transition] = 0.5 * (1 + np.cos(np.pi * (rr[transition] - inner) / edge))
    return weight


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--input-mat", type=Path, default=Path("data/mmf_6modes_GRIN_141_PD1.20.mat"))
    p.add_argument("--radii-px", type=int, nargs="+", default=[20, 30, 40, 60])
    p.add_argument("--edge-px", type=float, default=10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--save-group1-slices", action="store_true",
                   help="Save Group 1 intensity at every fit z and aperture radius")
    p.add_argument("--slice-crop-px", type=int, default=180)
    args = p.parse_args()

    checkpoint = next((args.run_dir / "checkpoints").glob("multiwl_2L_*.pth"))
    spot_csv = args.run_dir / "M2_L2_target_spots_windowed.csv"
    reference_mat = next((args.run_dir / "propagation_slices").glob("L2_*/propagation_multiwl_mode1_*.mat"))
    ref = loadmat(reference_mat)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    meta = state["meta"]
    dx = float(np.asarray(ref["pixel_size"]).ravel()[0])
    z_layers = float(np.asarray(ref["z_layers"]).ravel()[0])
    z_prop = float(np.asarray(ref["z_prop"]).ravel()[0])
    z_input = float(np.asarray(ref["z_input_to_first"]).ravel()[0])
    wavelengths = np.asarray(ref["wavelengths_m"]).ravel().astype(np.float32)
    size = int(meta["layer_size"])
    out_size = int(meta["out_size"])
    pad_out = int(round(out_size * float(meta["padding_ratio_out"])))
    device = torch.device(args.device)

    model = D2NNModelMultiWL(
        num_layers=int(meta["num_layers"]), layer_size=size,
        z_layers=z_layers, z_prop=z_prop, pixel_size=dx,
        wavelengths=wavelengths, device=device,
        padding_ratio=0.5, z_input_to_first=z_input,
        base_wavelength_idx=0, out_size=out_size,
        padding_ratio_out=float(meta["padding_ratio_out"]),
    ).to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()

    raw_modes, _ = load_complex_modes_from_mat(args.input_mat, key="modes_field")
    modes = raw_modes[:, :, :int(meta["num_modes"])].transpose(2, 0, 1)
    amplitude = np.abs(modes)
    modes = ((amplitude - amplitude.min()) / (amplitude.max() - amplitude.min() + 1e-12)
             * np.exp(1j * np.angle(modes))).astype(np.complex64)
    spots = list(csv.DictReader(spot_csv.open(newline="")))
    centers = {}
    for row in spots:
        centers[(int(row["mode"]), int(row["wavelength_nm"]))] = (
            int(row["center_x_px"]), int(row["center_y_px"])
        )

    # FFT propagation from the actual complex output plane.  The model's output
    # propagation uses this same padded canvas before cropping to out_size.
    n = out_size + 2 * pad_out
    freq = np.fft.fftfreq(n, d=dx)
    fy, fx = np.meshgrid(freq, freq, indexing="ij")
    transfer = np.empty((len(wavelengths), len(OFFSETS_M), n, n), dtype=np.complex64)
    for wi, wl in enumerate(wavelengths):
        kz = 2 * np.pi * np.sqrt((1 / float(wl)) ** 2 - fx**2 - fy**2 + 0j)
        for zi, z in enumerate(OFFSETS_M):
            transfer[wi, zi] = np.exp(1j * kz * z).astype(np.complex64)

    fields = {}
    max_relative_reconstruction_error = 0.0
    with torch.no_grad():
        for mi, mode in enumerate(modes, start=1):
            prepared = pad_field_to_layer(torch.from_numpy(mode), size)
            batch = prepared[None, None].repeat(1, len(wavelengths), 1, 1).to(device)
            field = model.pre_propagation(batch)
            for layer in model.layers:
                field = layer(field)
            field = model._embed_to_out_canvas(field)
            field_padded = complex_pad(field, pad_out, pad_out)
            output_padded = model.propagation._propagate(
                field_padded, model.propagation.kz_pad, z_prop
            )[0].cpu().numpy()
            fields[mi] = output_padded
            original_mat = next((args.run_dir / "propagation_slices").glob(
                f"L2_*/propagation_multiwl_mode{mi}_*.mat"))
            saved = loadmat(original_mat)["output_intensity"]
            reconstructed = np.abs(output_padded[:, pad_out:pad_out+out_size,
                                                  pad_out:pad_out+out_size]) ** 2
            error = np.max(np.abs(reconstructed - saved)) / max(float(saved.max()), 1e-30)
            max_relative_reconstruction_error = max(max_relative_reconstruction_error, float(error))
    print(f"Max reconstruction error / peak intensity: {max_relative_reconstruction_error:.3e}")
    if max_relative_reconstruction_error > 1e-4:
        raise RuntimeError("Reconstructed output field does not match saved simulation")

    result_rows = []
    width_rows = []
    group1_slices = {}
    fig, axes = plt.subplots(len(GROUPS), len(wavelengths), figsize=(10, 10),
                             squeeze=False, constrained_layout=True)
    for gi, (group, members) in enumerate(GROUPS.items()):
        for wi, wl in enumerate(wavelengths):
            wavelength_nm = int(round(float(wl) * 1e9))
            cx, cy = centers[(members[0], wavelength_nm)]
            cx += pad_out
            cy += pad_out
            ax = axes[gi, wi]
            for radius in args.radii_px:
                aperture = soft_aperture((n, n), cx, cy, radius, args.edge_px)
                variance_x = np.zeros(len(OFFSETS_M))
                variance_y = np.zeros(len(OFFSETS_M))
                powers = np.zeros(len(OFFSETS_M))
                reference_power = 0.0
                spectra = []
                for mode in members:
                    e0 = fields[mode][wi]
                    reference_power += float(np.sum(np.abs(e0) ** 2))
                    spectra.append(np.fft.fft2(e0 * aperture))
                for zi in range(len(OFFSETS_M)):
                    summed = None
                    for spectrum in spectra:
                        propagated = np.fft.ifft2(spectrum * transfer[wi, zi])
                        intensity = np.abs(propagated) ** 2
                        summed = intensity if summed is None else summed + intensity
                    sx2, sy2, power = second_moments(summed, dx)
                    variance_x[zi] = sx2
                    variance_y[zi] = sy2
                    powers[zi] = power
                    if args.save_group1_slices and group == 1:
                        crop = args.slice_crop_px
                        group1_slices.setdefault((wavelength_nm, radius), []).append(
                            summed[cy-crop:cy+crop+1, cx-crop:cx+crop+1].astype(np.float32)
                        )
                fit_x = fit_m2(OFFSETS_M, variance_x, float(wl))
                fit_y = fit_m2(OFFSETS_M, variance_y, float(wl))
                m2_geo = np.sqrt(fit_x["M2"] * fit_y["M2"])
                power_at_reference = powers[len(OFFSETS_M) // 2]
                result_rows.append({
                    "group": group, "modes": "+".join(map(str, members)),
                    "wavelength_nm": wavelength_nm, "aperture_radius_px": radius,
                    "aperture_edge_px": args.edge_px,
                    "aperture_radius_mm": radius * dx * 1e3,
                    "M2_x": fit_x["M2"], "M2_y": fit_y["M2"],
                    "M2_xy_geomean_descriptive": m2_geo,
                    "D4sigma_waist_x_um": fit_x["D4sigma_waist_um"],
                    "D4sigma_waist_y_um": fit_y["D4sigma_waist_um"],
                    "waist_z_x_from_output_mm": fit_x["waist_z_from_output_mm"],
                    "waist_z_y_from_output_mm": fit_y["waist_z_from_output_mm"],
                    "fit_r2_x": fit_x["fit_r2"], "fit_r2_y": fit_y["fit_r2"],
                    "captured_power_fraction": power_at_reference / reference_power,
                    "power_variation_fraction": (powers.max()-powers.min())/powers.mean(),
                    "max_reconstruction_error_fraction": max_relative_reconstruction_error,
                })
                for zi, z in enumerate(OFFSETS_M):
                    width_rows.append({
                        "group": group, "wavelength_nm": wavelength_nm,
                        "aperture_radius_px": radius, "z_from_output_mm": z * 1e3,
                        "D4sigma_x_um": 4*np.sqrt(variance_x[zi])*1e6,
                        "D4sigma_y_um": 4*np.sqrt(variance_y[zi])*1e6,
                        "relative_power": powers[zi] / power_at_reference,
                    })
                ax.plot(OFFSETS_M*1e3, 4*np.sqrt(variance_x)*1e3,
                        "o-", label=f"r={radius}px, M²x={fit_x['M2']:.2f}")
            ax.set_title(f"Group {group}, {wavelength_nm} nm")
            ax.set(xlabel="z from output plane (mm)", ylabel="D4σ x (mm)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)

    output_dir = args.run_dir / "m2_recomputed"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = output_dir / "M2_L2_mode_groups_multiplane.csv"
    widths = output_dir / "D4sigma_L2_mode_groups_by_z.csv"
    for path, rows in ((summary, result_rows), (widths, width_rows)):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    plot_path = output_dir / "D4sigma_L2_mode_groups_by_z.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    if args.save_group1_slices:
        for wi, wl in enumerate(wavelengths):
            wavelength_nm = int(round(float(wl) * 1e9))
            rows = [np.stack(group1_slices[(wavelength_nm, radius)])
                    for radius in args.radii_px]
            peak = max(float(row.max()) for row in rows)
            crop = args.slice_crop_px
            half_width_mm = crop * dx * 1e3
            fig_slices, axs = plt.subplots(
                len(args.radii_px), len(OFFSETS_M),
                figsize=(2.35 * len(OFFSETS_M), 2.55 * len(args.radii_px)),
                sharex=True, sharey=True, squeeze=False, constrained_layout=True,
            )
            for ri, radius in enumerate(args.radii_px):
                for zi, z in enumerate(OFFSETS_M):
                    ax = axs[ri, zi]
                    intensity_db = 10*np.log10(rows[ri][zi]/(peak+1e-30)+1e-12)
                    image = ax.imshow(
                        intensity_db, origin="lower", cmap="inferno", vmin=-40, vmax=0,
                        extent=[-half_width_mm, half_width_mm,
                                -half_width_mm, half_width_mm],
                    )
                    if zi == len(OFFSETS_M)//2:
                        ax.add_patch(Circle((0, 0), radius*dx*1e3,
                                            fill=False, color="cyan", linewidth=1.2))
                    if ri == 0:
                        ax.set_title(f"Δz={z*1e3:+.0f} mm\n"
                                     f"z={((z_prop+z)*1e3):.0f} mm")
                    if zi == 0:
                        ax.set_ylabel(f"r={radius} px\n({radius*dx*1e3:.3f} mm)\n"
                                      "y (mm)")
                    if ri == len(args.radii_px)-1:
                        ax.set_xlabel("x (mm)")
            colorbar = fig_slices.colorbar(image, ax=axs, location="right", shrink=0.7,
                                            pad=0.01)
            colorbar.set_label("Intensity relative to figure peak (dB)")
            png = output_dir / f"group1_{wavelength_nm}nm_M2_z_slices.png"
            pdf = png.with_suffix(".pdf")
            fig_slices.savefig(png, dpi=180)
            fig_slices.savefig(pdf)
            plt.close(fig_slices)
            print(png)
            print(pdf)
    print(summary)
    print(widths)
    print(plot_path)


if __name__ == "__main__":
    main()
