"""Unthresholded rotated elliptical Gaussian + plane refit of simulated ROI100.

Gaussian envelope estimates are descriptive, not full-field second-moment M².
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import loadmat
from scipy.optimize import least_squares
from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_model import D2NNModelMultiWL, complex_pad
from odnn_processing import pad_field_to_layer
from analyse.simulate_group1_experimental_m2 import quadratic_circular_fit


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def estimate(data, pixel_mm, stride=3):
    scale = float(data.max())
    values = data / scale
    yy, xx = np.indices(data.shape, dtype=float)
    # Positive precision matrix expressed by sigmas and correlation: allows rotation.
    def model(p, x, y):
        amp, cx, cy, sx, sy, rho, bg, bx, by = p
        u, v = (x-cx)/sx, (y-cy)/sy
        return amp*np.exp(-.5*(u*u-2*rho*u*v+v*v)/(1-rho*rho)) + bg + bx*(x-49.5)/100 + by*(y-49.5)/100
    peak = np.unravel_index(np.argmax(values), values.shape)
    initial = [1, peak[1], peak[0], 8, 8, 0, np.median(values), 0, 0]
    lo = [0, 0, 0, .5, .5, -.98, -np.inf, -np.inf, -np.inf]
    hi = [np.inf, 99, 99, 100, 100, .98, np.inf, np.inf, np.inf]
    sample = np.s_[::stride, ::stride]
    fit = least_squares(lambda p: (model(p, xx[sample], yy[sample])-values[sample]).ravel(), initial, bounds=(lo,hi), max_nfev=2000, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    if not fit.success:
        raise RuntimeError(fit.message)
    p = fit.x
    predicted = model(p, xx, yy)*scale
    residual = data-predicted
    r2 = 1-float(np.sum(residual**2)/np.sum((data-data.mean())**2))
    rx, ry = 2*p[3]*pixel_mm, 2*p[4]*pixel_mm
    return dict(centroid_x_px=float(p[1]), centroid_y_px=float(p[2]), radius_x_mm=float(rx), radius_y_mm=float(ry), radius_circle_mm=float(np.sqrt((rx*rx+ry*ry)/2)), correlation=float(p[5]), gaussian_r_squared=r2, fit_nfev=int(fit.nfev), background_center=float(p[6]*scale), background_slope_x=float(p[7]*scale/100), background_slope_y=float(p[8]*scale/100), amplitude=float(p[0]*scale)), predicted, residual


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args=parser.parse_args()
    args.device="cpu"
    args.input_mat=Path("data/mmf_6modes_GRIN_141_PD1.20.mat")
    out=args.run_dir/"m2_recomputed/interval_m2_scan_roi100/elliptical_gaussian_refit_no_threshold"
    out.mkdir(parents=True, exist_ok=True)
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
    original=json.loads((out.parent/"selected_intervals.json").read_text())
    n=output_field.shape[-1]
    freq=np.fft.fftfreq(n,d=dx)
    fy,fx=np.meshgrid(freq,freq,indexing="ij")
    summaries=[]
    all_intervals=[]
    for wi,wl in enumerate(wavelengths):
        nm=int(round(float(wl)*1e9))
        old=list(csv.DictReader((source/f"group1_{nm}nm_measurements.csv").open()))
        spectrum=np.fft.fft2(output_field[wi])
        kz=2*np.pi*np.sqrt((1/float(wl))**2-fx**2-fy**2+0j)
        rows=[]; rois=[]; models=[]; residuals=[]
        for entry in old:
            z=float(entry["z_from_simulation_output_mm"])
            intensity=np.abs(np.fft.ifft2(spectrum*np.exp(1j*kz*z*1e-3)))**2
            cx,cy=int(entry["crop_center_x_px"]),int(entry["crop_center_y_px"])
            data=intensity[cy-50:cy+50,cx-50:cx+50]
            if data.shape != (100,100): raise ValueError("Incomplete ROI")
            row,model,residual=estimate(data,dx*1e3)
            rows.append(dict(z_from_simulation_output_mm=z, crop_center_x_px=cx,crop_center_y_px=cy,**row))
            rois.append(data); models.append(model); residuals.append(residual)
        write_csv(out/f"group1_{nm}nm_measurements.csv",rows)
        np.savez_compressed(out/f"group1_{nm}nm_fit_arrays.npz", measured=rois,model=models,residual=residuals,z_mm=[r["z_from_simulation_output_mm"] for r in rows])
        z=np.array([r["z_from_simulation_output_mm"] for r in rows])
        w=np.array([r["radius_circle_mm"] for r in rows])
        def interval(i,j):
            fit,coef=quadratic_circular_fit(z[i:j+1],w[i:j+1],nm)
            if not fit["valid_physical_m2"]: return None
            return dict(wavelength_nm=nm,z_start_mm=float(z[i]),z_end_mm=float(z[j]),points=j-i+1,m2=fit["m2"],r2=fit["fit_r2"],waist_z_mm=fit["waist_z_mm"],waist_inside=bool(z[i]<=fit["waist_z_mm"]<=z[j]))
        candidates=[]
        for i in range(len(z)):
            for j in range(i+9,len(z)):
                if z[i]<-130: continue
                r=interval(i,j)
                if r is None: continue
                neighbors=[interval(ii,jj) for ii in (i-1,i,i+1) for jj in (j-1,j,j+1) if 0<=ii<jj<len(z) and z[ii]>=-130]
                vals=[t["m2"] for t in neighbors if t]
                r.update(neighbor_m2_min=min(vals),neighbor_m2_max=max(vals),neighbor_fraction_at_least_one=sum(v>=1 for v in vals)/len(neighbors))
                all_intervals.append(r)
                if r["m2"]>=1 and r["waist_inside"] and r["points"]>=13: candidates.append(r)
        selected=max(candidates,key=lambda r:r["r2"]) if candidates else None
        prev=next(r for r in original if r["wavelength_nm"]==nm)
        mask=(z>=prev["z_start_mm"])&(z<=prev["z_end_mm"])
        old_fit,_=quadratic_circular_fit(z[mask],w[mask],nm)
        fig,axes=plt.subplots(3,1,figsize=(9,13),layout="constrained")
        fits={}
        grid=np.linspace(z.min(),z.max(),400)
        for ax,axis in zip(axes,("x","y","circle")):
            radius=np.array([r[f"radius_{axis}_mm"] for r in rows])
            fit,coef=quadratic_circular_fit(z,radius,nm); fits[axis]=fit
            ax.plot(z,radius,"o",ms=3,label="Gaussian envelope radius")
            ax.plot(grid,np.sqrt(np.maximum(np.polyval(coef,grid),0)),label=f"Full range M2*={fit['m2']}, R2={fit['fit_r2']:.4f}")
            if axis=="circle" and selected:
                m=(z>=selected["z_start_mm"])&(z<=selected["z_end_mm"])
                _,c=quadratic_circular_fit(z[m],radius[m],nm)
                g=np.linspace(z[m].min(),z[m].max(),200)
                ax.plot(g,np.sqrt(np.polyval(c,g)),lw=2,label=f"Selected M2*={selected['m2']:.4f}, R2={selected['r2']:.5f}")
            ax.set(xlabel="z relative to output (mm)",ylabel=f"{axis} radius (mm)"); ax.legend(fontsize=8); ax.grid(alpha=.25)
        fig.suptitle(f"Group 1 | {nm} nm | Gaussian + plane | no threshold | ROI100\nEnvelope estimate, not full-field M2")
        fig.savefig(out/f"group1_{nm}nm_propagation_elliptical.png",dpi=150); plt.close(fig)
        fig,axes=plt.subplots(11,6,figsize=(18,28),layout="constrained")
        peak=max(d.max() for d in rois)
        for ax,data,row in zip(axes.flat,rois,rows):
            ax.imshow(data,cmap="inferno",vmin=0,vmax=peak)
            ax.add_patch(plt.Circle((row["centroid_x_px"],row["centroid_y_px"]),row["radius_circle_mm"]/(dx*1e3),fill=False,color="cyan",lw=.8))
            ax.set_title(f"z={row['z_from_simulation_output_mm']:g} | R2={row['gaussian_r_squared']:.3f}",fontsize=8); ax.set_axis_off()
        for ax in list(axes.flat)[len(rows):]: ax.set_visible(False)
        fig.savefig(out/f"group1_{nm}nm_fields_elliptical.png",dpi=120); plt.close(fig)
        indices=sorted(set([0,int(np.argmin(w)),len(z)//2,len(z)-1]))
        fig,axes=plt.subplots(len(indices),3,figsize=(10,3*len(indices)),layout="constrained",squeeze=False)
        for axs,k in zip(axes,indices):
            for ax,data,label in zip(axs,(rois[k],models[k],residuals[k]),("Measured","Gaussian + plane","Residual")):
                limit=max(abs(residuals[k].min()),abs(residuals[k].max()))
                ax.imshow(data,cmap="coolwarm" if label=="Residual" else "inferno",vmin=-limit if label=="Residual" else 0,vmax=limit if label=="Residual" else rois[k].max())
                ax.set_title(f"z={z[k]:g} | {label}"); ax.set_axis_off()
        fig.savefig(out/f"group1_{nm}nm_diagnostics_elliptical.png",dpi=140); plt.close(fig)
        summary=dict(wavelength_nm=nm,full_range=fits,selected_interval=selected,original_interval_refit=dict(z_start_mm=prev["z_start_mm"],z_end_mm=prev["z_end_mm"],fit=old_fit),gaussian_r_squared_min=min(r["gaussian_r_squared"] for r in rows),gaussian_r_squared_median=float(np.median([r["gaussian_r_squared"] for r in rows])))
        summaries.append(summary)
        print(json.dumps(summary,indent=2),flush=True)
    write_csv(out/"all_interval_fits.csv",all_intervals)
    (out/"selected_intervals.json").write_text(json.dumps([s["selected_interval"] for s in summaries],indent=2))
    (out/"summary.json").write_text(json.dumps(dict(method="Unweighted rotated elliptical Gaussian plus planar background",intensity_threshold=None,fit_stride_px=3,roi_px=[100,100],pixel_size_um=dx*1e6,saturated_pixel_rule="None: floating point simulated intensity",crop_centers="Reused original ROI100 centers (original localization used 10% threshold); no threshold in Gaussian fit",radius_definition="2 sigma along image x/y; circle=sqrt((radius_x^2+radius_y^2)/2)",interval_selection="Same exploratory rule: start >= -130 mm, >=13 points, waist inside, M2>=1; maximize radius R2; all valid intervals >=10 points saved",caveat="Model envelope estimate, not full-field M2; interval selection is exploratory",reconstruction_error_fraction=reconstruction_error,results=summaries),indent=2))


if __name__=="__main__": main()
