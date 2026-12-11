"""Simulate Group 1 M² at the experimental z positions and thresholds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import loadmat
from scipy.optimize import curve_fit

from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_model import D2NNModelMultiWL, complex_pad
from odnn_processing import pad_field_to_layer
from analyse.recompute_mode_group_m2 import second_moments


Z_MM = np.arange(20.0, 125.0 + 0.1, 5.0)
THRESHOLDS = np.arange(0.10, 0.20 + 0.001, 0.01)
EXPERIMENT_OUTPUT_REFERENCE_MM = 75.0
EXPERIMENT_PIXEL_SIZE_UM = 2.2
EXPERIMENT_ROI_SIZE_PX = 300
SIMULATION_PIXEL_SIZE_UM = 12.5
# Preserve the physical 0.66 mm field of view of the experimental 300 px ROI.
SIMULATION_ROI_SIZE_PX = round(
    EXPERIMENT_ROI_SIZE_PX / (SIMULATION_PIXEL_SIZE_UM / EXPERIMENT_PIXEL_SIZE_UM)
)


def quadratic_circular_fit(z_mm: np.ndarray, radius_mm: np.ndarray,
                           wavelength_nm: float) -> tuple[dict, np.ndarray]:
    """Match beam1_threshold_sensitivity.fit: quadratic fit to radius²."""
    coef = np.polyfit(z_mm, radius_mm**2, 2)
    a, b, c = map(float, coef)
    z0 = -b/(2*a)
    waist2 = c-b*b/(4*a)
    if a <= 0 or waist2 <= 0:
        predicted = np.sqrt(np.maximum(np.polyval(coef, z_mm), 0))
        residual = float(np.sum((radius_mm-predicted)**2))
        total = float(np.sum((radius_mm-radius_mm.mean())**2))
        return ({
            "valid_physical_m2": False, "m2": None,
            "waist_z_mm": None, "waist_radius_mm": None,
            "divergence_mrad": None,
            "fit_r2": float(1-residual/total) if total > 0 else 1.0,
            "invalid_reason": "quadratic coefficient or fitted waist squared is non-positive",
            "quadratic_coefficients": [a, b, c],
        }, coef)
    waist_mm = np.sqrt(waist2)
    divergence = np.sqrt(a)
    m2 = np.pi*waist_mm*divergence/(wavelength_nm*1e-6)
    predicted = np.sqrt(np.maximum(np.polyval(coef, z_mm), 0))
    residual = float(np.sum((radius_mm-predicted)**2))
    total = float(np.sum((radius_mm-radius_mm.mean())**2))
    return ({
        "valid_physical_m2": True,
        "m2": float(m2), "waist_z_mm": float(z0),
        "waist_radius_mm": float(waist_mm),
        "divergence_mrad": float(divergence*1e3),
        "fit_r2": float(1-residual/total) if total > 0 else 1.0,
    }, coef)


def fit_radius_m2(z_m: np.ndarray, radius_m: np.ndarray,
                  wavelength_m: float) -> dict[str, float]:
    """Constrained ISO propagation fit: w²=w0²+theta²(z-z0)²."""
    def model(z, w0, theta, z0):
        return np.sqrt(w0**2 + theta**2*(z-z0)**2)

    minimum = int(np.argmin(radius_m))
    w0_guess = max(float(radius_m[minimum]), 1e-9)
    span = max(float(z_m[-1]-z_m[0]), 1e-9)
    theta_guess = max(float(radius_m.max()-radius_m.min())/span, 1e-6)
    params, _ = curve_fit(
        model, z_m, radius_m,
        p0=(w0_guess, theta_guess, float(z_m[minimum])),
        bounds=([1e-9, 1e-9, z_m.min()-span],
                [np.inf, np.inf, z_m.max()+span]),
        maxfev=50000,
    )
    w0, theta, z0 = map(float, params)
    fitted = model(z_m, *params)
    residual = float(np.sum((radius_m-fitted)**2))
    total = float(np.sum((radius_m-radius_m.mean())**2))
    # Store coefficients for sigma²=(radius/2)², compatible with plot code.
    a = theta**2/4
    b = -theta**2*z0/2
    c = (w0**2+theta**2*z0**2)/4
    return {
        "M2": float(np.pi*w0*theta/wavelength_m),
        "D4sigma_waist_um": float(2*w0*1e6),
        "waist_z_from_output_mm": float(z0*1e3),
        "fit_r2": float(1-residual/total) if total > 0 else 1.0,
        "a": a, "b": b, "c": c,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--input-mat", type=Path,
                        default=Path("data/mmf_6modes_GRIN_141_PD1.20.mat"))
    parser.add_argument("--crop-radius-px", type=int, default=180)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-centered", action="store_true",
                        help="Scan -100 to +100 mm relative to the output plane")
    parser.add_argument("--scan-half-range-mm", type=float, default=100.0)
    parser.add_argument("--scan-points", type=int, default=22)
    parser.add_argument("--full-roi", action="store_true",
                        help="Use the entire propagation canvas instead of the 53 px ROI")
    parser.add_argument("--roi-size-px", type=int, default=SIMULATION_ROI_SIZE_PX)
    parser.add_argument("--compact-output", action="store_true",
                        help="Save PNG only and skip the extra 10-20 percent threshold sweep")
    parser.add_argument(
        "--output-tag", default=None,
        help="Optional timestamp/tag appended to the experimental-distances output directory",
    )
    args = parser.parse_args()
    global Z_MM, EXPERIMENT_OUTPUT_REFERENCE_MM
    if args.output_centered:
        Z_MM = np.linspace(-args.scan_half_range_mm, args.scan_half_range_mm,
                           args.scan_points)
        EXPERIMENT_OUTPUT_REFERENCE_MM = 0.0

    checkpoint = next((args.run_dir / "checkpoints").glob("multiwl_2L_*.pth"))
    reference_mat = next((args.run_dir / "propagation_slices").glob(
        "L2_*/propagation_multiwl_mode1_*.mat"))
    ref = loadmat(reference_mat)
    saved_intensity = np.asarray(ref["output_intensity"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    meta = state["meta"]
    dx = float(np.asarray(ref["pixel_size"]).ravel()[0])
    z_layers = float(np.asarray(ref["z_layers"]).ravel()[0])
    z_prop = float(np.asarray(ref["z_prop"]).ravel()[0])
    z_input = float(np.asarray(ref["z_input_to_first"]).ravel()[0])
    wavelengths = np.asarray(ref["wavelengths_m"]).ravel().astype(np.float32)
    layer_size = int(meta["layer_size"])
    out_size = int(meta["out_size"])
    pad_out = int(round(out_size * float(meta["padding_ratio_out"])))
    device = torch.device(args.device)

    model = D2NNModelMultiWL(
        num_layers=int(meta["num_layers"]), layer_size=layer_size,
        z_layers=z_layers, z_prop=z_prop, pixel_size=dx,
        wavelengths=wavelengths, device=device, padding_ratio=0.5,
        z_input_to_first=z_input, base_wavelength_idx=0,
        out_size=out_size, padding_ratio_out=float(meta["padding_ratio_out"]),
    ).to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()

    raw_modes, _ = load_complex_modes_from_mat(args.input_mat, key="modes_field")
    modes = raw_modes[:, :, :int(meta["num_modes"])].transpose(2, 0, 1)
    amplitudes = np.abs(modes)
    modes = ((amplitudes-amplitudes.min())/(amplitudes.max()-amplitudes.min()+1e-12)
             * np.exp(1j*np.angle(modes))).astype(np.complex64)

    with torch.no_grad():
        prepared = pad_field_to_layer(torch.from_numpy(modes[0]), layer_size)
        batch = prepared[None, None].repeat(1, len(wavelengths), 1, 1).to(device)
        field = model.pre_propagation(batch)
        for layer in model.layers:
            field = layer(field)
        field = model._embed_to_out_canvas(field)
        padded = complex_pad(field, pad_out, pad_out)
        output_field = model.propagation._propagate(
            padded, model.propagation.kz_pad, z_prop
        )[0].cpu().numpy()

    reconstructed = np.abs(output_field[:, pad_out:pad_out+out_size,
                                        pad_out:pad_out+out_size])**2
    reconstruction_error = float(np.max(np.abs(reconstructed-saved_intensity))
                                 / max(float(saved_intensity.max()), 1e-30))
    if reconstruction_error > 1e-4:
        raise RuntimeError(f"Output reconstruction error is {reconstruction_error:g}")

    n = output_field.shape[-1]
    freq = np.fft.fftfreq(n, d=dx)
    fy, fx = np.meshgrid(freq, freq, indexing="ij")
    propagated = {}
    for wi, wl in enumerate(wavelengths):
        spectrum = np.fft.fft2(output_field[wi])
        kz = 2*np.pi*np.sqrt((1/float(wl))**2-fx**2-fy**2+0j)
        stack = []
        for z_mm in Z_MM:
            # The trained simulation output plane (delta_z=0) corresponds to
            # z=75 mm on the experimental translation-stage coordinate.
            delta_z = (z_mm-EXPERIMENT_OUTPUT_REFERENCE_MM)*1e-3
            stack.append(np.abs(np.fft.ifft2(
                spectrum*np.exp(1j*kz*delta_z)
            ))**2)
        propagated[wi] = np.asarray(stack)

    # Fixed large crop around the trained target; it includes the beam motion
    # across all experimental planes while excluding the other wavelength spot.
    centers = {654: (399+pad_out, 100+pad_out), 852: (100+pad_out, 100+pad_out)}
    output_name = "experimental_distances"
    if args.output_tag:
        output_name += f"_{args.output_tag}"
    output_dir = args.run_dir / "m2_recomputed" / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.output_centered:
        full_results = []
        fig_full, axes_full = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for wi, wl in enumerate(wavelengths):
            variances = np.array([second_moments(i, dx)[:2] for i in propagated[wi]])
            radii = 2*np.sqrt(variances)*1e3
            record = {"wavelength_nm": int(round(float(wl)*1e9)), "method": "entire padded output field, no threshold, no aperture, no background subtraction", "z_reference": "trained output plane", "z_mm": Z_MM.tolist(), "axes": {}}
            for ai, label in enumerate(("x", "y")):
                result, coef = quadratic_circular_fit(Z_MM, radii[:, ai], float(wl)*1e9)
                record["axes"][label] = result
                axes_full[wi].plot(Z_MM, radii[:, ai], "o", label=f"{label} samples")
                grid = np.linspace(Z_MM.min(), Z_MM.max(), 400)
                axes_full[wi].plot(grid, np.sqrt(np.maximum(np.polyval(coef, grid), 0)), label=f"{label}: M2={result['m2']}, R2={result['fit_r2']:.4f}")
            circular = np.sqrt(np.mean(radii**2, axis=1))
            record["circular_fit"], _ = quadratic_circular_fit(Z_MM, circular, float(wl)*1e9)
            edge_fractions = []
            for intensity in propagated[wi]:
                interior = intensity[20:-20, 20:-20].sum()
                edge_fractions.append(float(1-interior/intensity.sum()))
            record["max_outer_20px_power_fraction"] = max(edge_fractions)
            axes_full[wi].set(xlabel="z from output plane (mm)", ylabel="D4sigma radius (mm)", title=f"Group 1 | {record['wavelength_nm']} nm | full field")
            axes_full[wi].grid(alpha=.25)
            axes_full[wi].legend(fontsize=7)
            full_results.append(record)
        fig_full.savefig(output_dir/"group1_full_field_m2.png", dpi=180)
        plt.close(fig_full)
        (output_dir/"group1_full_field_m2.json").write_text(json.dumps(full_results, indent=2))
        print("Full-field results:", json.dumps(full_results, indent=2))

    # Reproduce the supplied original-circular workflow with a 10% threshold.
    roi_size = n if args.full_roi else args.roi_size_px
    equivalent_roi = roi_size == SIMULATION_ROI_SIZE_PX and not args.full_roi
    circular_dir = output_dir / ("relative_threshold_10pct_full_canvas" if args.full_roi else f"relative_threshold_10pct_roi{roi_size}" + ("_equiv_exp300" if equivalent_roi else ""))
    circular_dir.mkdir(parents=True, exist_ok=True)
    circular_summaries = []
    for wi, wl in enumerate(wavelengths):
        wavelength_nm = int(round(float(wl)*1e9))
        base_cx, base_cy = centers[wavelength_nm]
        measurements = []
        visualization_rois = []
        for zi, z_mm in enumerate(Z_MM):
            intensity = propagated[wi][zi]
            search_radius = 180
            search = intensity[base_cy-search_radius:base_cy+search_radius+1,
                               base_cx-search_radius:base_cx+search_radius+1]
            initial = np.where(search >= 0.10*search.max(), search, 0.0)
            syy, sxx = np.indices(initial.shape, dtype=float)
            initial_total = float(initial.sum())
            local_x = float((initial*sxx).sum()/initial_total)
            local_y = float((initial*syy).sum()/initial_total)
            cx = int(round(base_cx-search_radius+local_x))
            cy = int(round(base_cy-search_radius+local_y))
            y0 = cy-roi_size//2
            x0 = cx-roi_size//2
            data = intensity[y0:y0+roi_size, x0:x0+roi_size].copy()
            if args.full_roi:
                data = intensity.copy()
            if data.shape != (roi_size, roi_size):
                raise RuntimeError(
                    f"Expected {roi_size}x{roi_size} ROI, got {data.shape}"
                )
            visualization_rois.append(data)
            h, w = data.shape
            border = max(2, round(min(h, w)*0.08))
            border_pixels = np.concatenate([
                data[:border].ravel(), data[-border:].ravel(),
                data[border:-border, :border].ravel(),
                data[border:-border, -border:].ravel(),
            ])
            background = float(np.median(border_pixels))
            q = np.maximum(data-background, 0)
            q[q < 0.10*q.max()] = 0
            yy, xx = np.indices(q.shape, dtype=float)
            total = float(q.sum())
            centroid_x = float((q*xx).sum()/total)
            centroid_y = float((q*yy).sum()/total)
            sigma_x = float(np.sqrt((q*(xx-centroid_x)**2).sum()/total))
            sigma_y = float(np.sqrt((q*(yy-centroid_y)**2).sum()/total))
            radius_x = 2*sigma_x*dx*1e3
            radius_y = 2*sigma_y*dx*1e3
            radius_circle = float(np.sqrt((radius_x**2+radius_y**2)/2))
            measurements.append({
                "experimental_z_mm": float(z_mm),
                "z_from_simulation_output_mm": float(z_mm-EXPERIMENT_OUTPUT_REFERENCE_MM),
                "background_intensity": background,
                "crop_center_x_px": cx, "crop_center_y_px": cy,
                "centroid_x_px_in_crop": centroid_x,
                "centroid_y_px_in_crop": centroid_y,
                "sigma_x_px": sigma_x, "sigma_y_px": sigma_y,
                "radius_x_mm": radius_x, "radius_y_mm": radius_y,
                "radius_circle_mm": radius_circle,
                "roi_height_px": h, "roi_width_px": w,
                "retained_power_fraction": total/float(np.maximum(data-background, 0).sum()),
            })
        circular_radius = np.asarray([m["radius_circle_mm"] for m in measurements])
        fit_result, coef = quadratic_circular_fit(Z_MM, circular_radius, wavelength_nm)
        grid = np.linspace(Z_MM.min(), Z_MM.max(), 400)
        fig_c, ax_c = plt.subplots(figsize=(8, 5), layout="constrained")
        ax_c.plot(Z_MM, circular_radius, "o", label="Simulation: circular D4σ radius")
        m2_label = (f"M²={fit_result['m2']:.4f}" if fit_result["m2"] is not None
                    else "non-physical M² fit")
        ax_c.plot(grid, np.sqrt(np.maximum(np.polyval(coef, grid), 0)),
                  label=f"Quadratic fit: {m2_label}")
        if fit_result["waist_z_mm"] is not None:
            ax_c.axvline(fit_result["waist_z_mm"], ls="--", color="green",
                         label=f"Waist z={fit_result['waist_z_mm']:.1f} mm")
        ax_c.axvline(EXPERIMENT_OUTPUT_REFERENCE_MM, ls=":", color="black",
                     label=f"Simulation output = z={EXPERIMENT_OUTPUT_REFERENCE_MM:g} mm")
        ax_c.set(xlabel="z relative to output (mm)" if args.output_centered else "experimental z (mm)", ylabel="Circular equivalent radius (mm)",
                 title=f"Group 1, {wavelength_nm} nm | background subtraction | 10% threshold")
        ax_c.grid(alpha=.25)
        ax_c.legend()
        figure = circular_dir/f"group1_{wavelength_nm}nm_circular_fit_roi{roi_size}_threshold10.png"
        fig_c.savefig(figure, dpi=180)
        if not args.compact_output:
            fig_c.savefig(figure.with_suffix(".svg"))
        plt.close(fig_c)
        measurement_path = circular_dir/f"group1_{wavelength_nm}nm_measurements.csv"
        with measurement_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=measurements[0].keys())
            writer.writeheader()
            writer.writerows(measurements)
        summary = {
            "method": f"simulated intensity -> {roi_size}x{roi_size} {'full canvas' if args.full_roi else 'centroid crop'} -> border median background subtraction -> 10% relative threshold -> D4sigma x/y radius -> circular radius",
            "roi_shape_px": [roi_size, roi_size],
            "experimental_equivalent_roi_shape_px": [300, 300] if equivalent_roi else None,
            "experimental_pixel_size_um": EXPERIMENT_PIXEL_SIZE_UM,
            "requested_simulation_roi_size_px_unrounded": EXPERIMENT_ROI_SIZE_PX / (SIMULATION_PIXEL_SIZE_UM / EXPERIMENT_PIXEL_SIZE_UM),
            "simulation_pixel_size_um": dx*1e6,
            "relative_threshold_percent": 10,
            "wavelength_nm": wavelength_nm,
            "simulation_output_at_experimental_z_mm": EXPERIMENT_OUTPUT_REFERENCE_MM,
            "experimental_z_mm": Z_MM.tolist(),
            "fit": fit_result,
        }
        (circular_dir/f"group1_{wavelength_nm}nm_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        circular_summaries.append(summary)
        print(json.dumps(summary, indent=2))

        # Match the supplied 4x6 field visualization.  Simulation values are
        # scaled once per wavelength to 8-bit counts, preserving relative
        # intensity between all z planes.
        global_peak = max(float(roi.max()) for roi in visualization_rois)
        panel_rows = int(np.ceil(len(Z_MM)/6))
        fig_fields, axes_fields = plt.subplots(
            panel_rows, 6, figsize=(18, panel_rows*3.25), layout="constrained",
            squeeze=False,
        )
        plot = None
        for index, (roi, measurement) in enumerate(zip(visualization_rois, measurements)):
            display_counts = np.clip(255*roi/(global_peak+1e-30), 0, 255)
            ax = axes_fields.flat[index]
            plot = ax.imshow(display_counts, cmap="inferno", vmin=0, vmax=255)
            centroid_x = float(measurement["centroid_x_px_in_crop"])
            centroid_y = float(measurement["centroid_y_px_in_crop"])
            radius_px = float(measurement["radius_circle_mm"])/(dx*1e3)
            ax.add_patch(plt.Circle(
                (centroid_x, centroid_y), radius_px,
                fill=False, edgecolor="cyan", linewidth=1,
            ))
            ax.plot(centroid_x, centroid_y, "+", color="lime", markersize=5)
            ax.set_title(
                f"{index+1:02d} | z={measurement['experimental_z_mm']:g} mm",
                fontsize=10,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in list(axes_fields.flat)[len(visualization_rois):]:
            ax.set_visible(False)
        fig_fields.colorbar(
            plot, ax=list(axes_fields.flat)[:len(visualization_rois)],
            shrink=.65, label="Simulated intensity (global normalized counts)",
        )
        fig_fields.suptitle(
            f"Group 1, {wavelength_nm} nm | {roi_size}x{roi_size} simulated ROI "
            f"({'full canvas' if args.full_roi else 'centroid crop'}) | uniform 10% threshold | "
            "cyan: circular equivalent D4sigma radius"
        )
        field_output = circular_dir/f"group1_{wavelength_nm}nm_fields_with_d4sigma_circles.png"
        fig_fields.savefig(field_output, dpi=180)
        plt.close(fig_fields)
        print(field_output)

    if args.compact_output:
        return
    rows = []
    point_rows = []

    for wi, wl in enumerate(wavelengths):
        wavelength_nm = int(round(float(wl)*1e9))
        cx, cy = centers[wavelength_nm]
        crop = args.crop_radius_px
        stack = propagated[wi][:, cy-crop:cy+crop+1, cx-crop:cx+crop+1]
        fig, axes = plt.subplots(3, 4, figsize=(15, 10), sharex=True, sharey=True,
                                 constrained_layout=True)
        for ti, threshold in enumerate(THRESHOLDS):
            variance_x, variance_y = [], []
            radii_x_mm, radii_y_mm = [], []
            kept = []
            for zi, intensity in enumerate(stack):
                filtered = np.where(intensity >= threshold*intensity.max(), intensity, 0.0)
                sx2, sy2, power = second_moments(filtered, dx)
                variance_x.append(sx2)
                variance_y.append(sy2)
                radii_x_mm.append(2*np.sqrt(sx2)*1e3)
                radii_y_mm.append(2*np.sqrt(sy2)*1e3)
                kept.append(power/float(intensity.sum()))
                point_rows.append({
                    "wavelength_nm": wavelength_nm,
                    "relative_threshold_percent": int(round(threshold*100)),
                    "experimental_z_mm": Z_MM[zi],
                    "z_from_simulation_output_mm": Z_MM[zi]-EXPERIMENT_OUTPUT_REFERENCE_MM,
                    "D4sigma_radius_x_mm": radii_x_mm[-1],
                    "D4sigma_radius_y_mm": radii_y_mm[-1],
                    "retained_power_fraction": kept[-1],
                })
            variance_x = np.asarray(variance_x)
            variance_y = np.asarray(variance_y)
            fit_x = fit_radius_m2(Z_MM*1e-3, np.asarray(radii_x_mm)*1e-3, float(wl))
            fit_y = fit_radius_m2(Z_MM*1e-3, np.asarray(radii_y_mm)*1e-3, float(wl))
            rows.append({
                "group": 1, "mode": 1, "wavelength_nm": wavelength_nm,
                "relative_threshold_percent": int(round(threshold*100)),
                "M2_x": fit_x["M2"], "M2_y": fit_y["M2"],
                "waist_experimental_z_x_mm": fit_x["waist_z_from_output_mm"],
                "waist_experimental_z_y_mm": fit_y["waist_z_from_output_mm"],
                "D4sigma_waist_x_um": fit_x["D4sigma_waist_um"],
                "D4sigma_waist_y_um": fit_y["D4sigma_waist_um"],
                "fit_r2_x": fit_x["fit_r2"], "fit_r2_y": fit_y["fit_r2"],
                "mean_retained_power_fraction": float(np.mean(kept)),
                "reconstruction_error_fraction": reconstruction_error,
            })
            ax = axes.flat[ti]
            ax.scatter(Z_MM, radii_x_mm, s=18, color="tab:blue")
            ax.scatter(Z_MM, radii_y_mm, s=18, color="tab:orange")
            dense_z = np.linspace(Z_MM.min(), Z_MM.max(), 400)*1e-3
            for fit, color, label in ((fit_x, "tab:blue", "X"),
                                      (fit_y, "tab:orange", "Y")):
                sigma2 = fit["a"]*dense_z**2+fit["b"]*dense_z+fit["c"]
                ax.plot(dense_z*1e3, 2*np.sqrt(sigma2)*1e3, color=color,
                        label=f"{label}: M²={fit['M2']:.3f}, z₀={fit['waist_z_from_output_mm']:.1f}")
            ax.set_title(f"{int(round(threshold*100))}% relative threshold")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            if ti//4 == 2:
                ax.set_xlabel("experimental z (mm)")
            if ti%4 == 0:
                ax.set_ylabel("D4σ radius (mm)")
        axes.flat[-1].axis("off")
        figure_path = output_dir/f"group1_{wavelength_nm}nm_experimental_z_M2_thresholds.png"
        fig.savefig(figure_path, dpi=180)
        fig.savefig(figure_path.with_suffix(".pdf"))
        plt.close(fig)

    for filename, data in (("group1_experimental_z_M2_summary.csv", rows),
                           ("group1_experimental_z_D4sigma_points.csv", point_rows)):
        path = output_dir/filename
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
        print(path)
    print(output_dir)


if __name__ == "__main__":
    main()
