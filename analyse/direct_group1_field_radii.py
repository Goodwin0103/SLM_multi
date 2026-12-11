"""Direct raw-intensity second moments, without profile or propagation fitting."""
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
from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_model import D2NNModelMultiWL, complex_pad
from odnn_processing import pad_field_to_layer
from analyse.recompute_mode_group_m2 import second_moments


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run_dir",type=Path)
    args=parser.parse_args()
    args.device="cpu"
    args.input_mat=Path("data/mmf_6modes_GRIN_141_PD1.20.mat")
    out=args.run_dir/"m2_recomputed/interval_m2_scan_roi100/direct_field_second_moments_no_fit"
    out.mkdir(parents=True,exist_ok=True)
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

    source=args.run_dir/"m2_recomputed/experimental_distances_output_centered_pm150mm_step5mm_roi100/relative_threshold_10pct_roi100"
    previous=out.parent/"elliptical_gaussian_refit_no_threshold"
    n=output_field.shape[-1]
    freq=np.fft.fftfreq(n,d=dx)
    fy,fx=np.meshgrid(freq,freq,indexing="ij")
    records=[]
    for wi,wl in enumerate(wavelengths):
        nm=int(round(float(wl)*1e9))
        entries=list(csv.DictReader((source/f"group1_{nm}nm_measurements.csv").open()))
        spectrum=np.fft.fft2(output_field[wi])
        kz=2*np.pi*np.sqrt((1/float(wl))**2-fx**2-fy**2+0j)
        rows=[]; thumbnails={100:[],200:[],n:[]}; roi100=[]
        z=np.array([float(e["z_from_simulation_output_mm"]) for e in entries])
        for entry,zmm in zip(entries,z):
            intensity=np.abs(np.fft.ifft2(spectrum*np.exp(1j*kz*zmm*1e-3)))**2
            cx,cy=int(entry["crop_center_x_px"]),int(entry["crop_center_y_px"])
            total=float(intensity.sum())
            for size in (100,200,n):
                if size==n:
                    data=intensity
                    x0=y0=0
                else:
                    x0,y0=cx-size//2,cy-size//2
                    data=intensity[y0:y0+size,x0:x0+size]
                if data.shape != (size,size): raise ValueError("Incomplete ROI")
                sx2,sy2,power=second_moments(data,dx)
                px=data.sum(axis=0); py=data.sum(axis=1)
                mx=float(px@np.arange(size)/power); my=float(py@np.arange(size)/power)
                rx,ry=2*np.sqrt(sx2)*1e3,2*np.sqrt(sy2)*1e3
                rows.append(dict(wavelength_nm=nm,z_mm=float(zmm),window="full_canvas" if size==n else f"roi{size}",width_px=size,centroid_x_global_px=mx+x0,centroid_y_global_px=my+y0,radius_x_mm=float(rx),radius_y_mm=float(ry),radius_circle_mm=float(np.sqrt((rx*rx+ry*ry)/2)),power_fraction_of_canvas=power/total,border_5px_power_fraction=float(1-data[5:-5,5:-5].sum()/power)))
                if size==100: roi100.append(data)
                if zmm in (-150,-60,-30,0,40,100,150): thumbnails[size].append((zmm,data.copy(),mx,my,rx,ry))
        write_csv(out/f"group1_{nm}nm_measurements.csv",rows)
        np.savez_compressed(out/f"group1_{nm}nm_raw_roi100.npz",intensity=roi100,z_mm=z,pixel_size_mm=dx*1e3)
        fig,axes=plt.subplots(3,1,figsize=(10,12),layout="constrained")
        for ax,axis in zip(axes,("x","y","circle")):
            for size in (100,200,n):
                name="full_canvas" if size==n else f"roi{size}"
                rr=[r for r in rows if r["window"]==name]
                ax.plot(z,[r[f"radius_{axis}_mm"] for r in rr],"o-",ms=3,label=name)
            ax.set(xlabel="z relative to output (mm)",ylabel=f"2 sigma {axis} radius (mm)"); ax.grid(alpha=.25); ax.legend()
        fig.suptitle(f"Group 1 | {nm} nm | raw intensity second moments\nNo Gaussian fit, no threshold, no background subtraction, no propagation fit")
        fig.savefig(out/f"group1_{nm}nm_direct_radii.png",dpi=160); plt.close(fig)
        fig,axes=plt.subplots(3,1,figsize=(10,12),layout="constrained")
        gauss=list(csv.DictReader((previous/f"group1_{nm}nm_measurements.csv").open()))
        rr=[r for r in rows if r["window"]=="roi100"]
        for ax,axis in zip(axes,("x","y","circle")):
            ax.plot(z,[r[f"radius_{axis}_mm"] for r in rr],"o-",ms=3,label="Raw ROI100: direct second moments")
            ax.plot(z,[float(r[f"radius_{axis}_mm"]) for r in gauss],"o--",ms=3,alpha=.65,label="Previous Gaussian envelope widths (reference)")
            ax.set(xlabel="z relative to output (mm)",ylabel=f"{axis} radius (mm)"); ax.grid(alpha=.25); ax.legend()
        fig.suptitle(f"Group 1 | {nm} nm | same ROI100 pixels\nRaw widths versus previous Gaussian widths; no propagation fit")
        fig.savefig(out/f"group1_{nm}nm_roi100_comparison.png",dpi=160); plt.close(fig)
        fig,axes=plt.subplots(3,7,figsize=(21,10),layout="constrained")
        for axs,size in zip(axes,(100,200,n)):
            for ax,(zmm,data,mx,my,rx,ry) in zip(axs,thumbnails[size]):
                # Per-panel scaling is for display only; moments use raw floating point intensity.
                ax.imshow(data,cmap="inferno",vmin=0,vmax=data.max(),extent=[0,size*dx*1e3,size*dx*1e3,0])
                from matplotlib.patches import Ellipse
                ax.add_patch(Ellipse((mx*dx*1e3,my*dx*1e3),2*rx,2*ry,fill=False,color="cyan",lw=1))
                ax.set_title(f"{'Full canvas' if size==n else f'ROI{size}'} | z={zmm:g} mm",fontsize=9)
                ax.set(xlabel="x (mm)",ylabel="y (mm)")
        fig.suptitle(f"Group 1 | {nm} nm | directly selected raw fields\nCyan: axis-aligned 2 sigma widths (not a fitted contour); each panel scaled to own peak")
        fig.savefig(out/f"group1_{nm}nm_raw_fields.png",dpi=140); plt.close(fig)
        window_summary={}
        for size in (100,200,n):
            name="full_canvas" if size==n else f"roi{size}"
            rr=[r for r in rows if r["window"]==name]
            window_summary[name]=dict(min_power_fraction=min(r["power_fraction_of_canvas"] for r in rr),max_power_fraction=max(r["power_fraction_of_canvas"] for r in rr),max_border_5px_power_fraction=max(r["border_5px_power_fraction"] for r in rr),circle_radius_at_minus30_0_plus40_mm={str(v):next(r["radius_circle_mm"] for r in rr if r["z_mm"]==v) for v in (-30,0,40)})
        records.append(dict(wavelength_nm=nm,windows=window_summary))
        print(json.dumps(records[-1],indent=2),flush=True)
    (out/"summary.json").write_text(json.dumps(dict(method="Direct raw intensity central second moments; radius=2 sigma",gaussian_fit=False,propagation_fit=False,intensity_threshold=None,background_subtraction=None,pixel_size_um=dx*1e6,reconstruction_error_fraction=reconstruction_error,crop_centers="Same centers as original ROI100 measurements; localization originally used a threshold, but no pixels thresholded here",full_canvas_note="Includes all light in mode1 for this wavelength, including residual unwanted spots and background; not an isolated target beam",results=records),indent=2))


if __name__=="__main__": main()
