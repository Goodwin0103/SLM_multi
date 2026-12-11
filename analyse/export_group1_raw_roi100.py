"""Reconstruct original simulated ROI100 raw intensities."""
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


def export(run_dir, out, bright_center=False, no_phase_mask=False):
    args=argparse.Namespace(run_dir=Path(run_dir),device="cpu",input_mat=Path("data/mmf_6modes_GRIN_141_PD1.20.mat"))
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
    if no_phase_mask:
        with torch.no_grad():
            for layer in model.layers:
                layer.phase.zero_()
        assert all(torch.count_nonzero(layer.phase).item()==0 for layer in model.layers)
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
    if not no_phase_mask and reconstruction_error > 1e-4:
        raise RuntimeError(f"Output reconstruction error is {reconstruction_error:g}")

    source=args.run_dir/'m2_recomputed/experimental_distances_output_centered_pm150mm_step5mm_roi100/relative_threshold_10pct_roi100'
    n=output_field.shape[-1]
    f=np.fft.fftfreq(n,d=dx);fy,fx=np.meshgrid(f,f,indexing='ij')
    out.mkdir(parents=True,exist_ok=True)
    spots=list(csv.DictReader((args.run_dir/'M2_L2_target_spots_windowed.csv').open()))
    localization=[]
    full_moments=[]
    for wi,wl in enumerate(wavelengths):
        nm=int(round(float(wl)*1e9))
        old=source/f'group1_{nm}nm_measurements.csv'
        entries=(list(csv.DictReader(old.open())) if old.exists() else
                 [{'z_from_simulation_output_mm':float(v)} for v in np.arange(-150,151,5)])
        target=next(r for r in spots if int(r['mode'])==1 and int(r['wavelength_nm'])==nm)
        base_cx=int(target['center_x_px'])+pad_out
        base_cy=int(target['center_y_px'])+pad_out
        if no_phase_mask:
            base_cx=base_cy=n//2
        spectrum=np.fft.fft2(output_field[wi]);kz=2*np.pi*np.sqrt((1/float(wl))**2-fx*fx-fy*fy+0j)
        stack=[];z=[]
        for entry in entries:
            plane=float(entry['z_from_simulation_output_mm']);z.append(plane)
            intensity=np.abs(np.fft.ifft2(spectrum*np.exp(1j*kz*plane*1e-3)))**2
            if no_phase_mask:
                vx,vy,power=second_moments(intensity,dx)
                full_moments.append(dict(wavelength_nm=nm,z_mm=plane,
                    radius_x_mm=float(2*np.sqrt(vx)*1e3),radius_y_mm=float(2*np.sqrt(vy)*1e3),
                    radius_circle_mm=float(np.sqrt(2*(vx+vy))*1e3),power=power,
                    outer_10px_power_fraction=float(1-intensity[10:-10,10:-10].sum()/power)))
            if bright_center:
                from scipy.ndimage import gaussian_filter
                search=intensity[base_cy-180:base_cy+181,base_cx-180:base_cx+181]
                if search.shape!=(361,361): raise ValueError('Incomplete localization window')
                py,px=np.unravel_index(np.argmax(gaussian_filter(search,2)),search.shape)
                cx,cy=base_cx-180+int(px),base_cy-180+int(py)
            elif 'crop_center_x_px' in entry:
                cx,cy=int(entry['crop_center_x_px']),int(entry['crop_center_y_px'])
            else:
                search=intensity[base_cy-180:base_cy+181,base_cx-180:base_cx+181]
                if search.shape!=(361,361): raise ValueError('Incomplete localization window')
                weights=np.where(search>=.10*search.max(),search,0.)
                yy,xx=np.indices(weights.shape)
                cx=round(base_cx-180+float((weights*xx).sum()/weights.sum()))
                cy=round(base_cy-180+float((weights*yy).sum()/weights.sum()))
            localization.append(dict(wavelength_nm=nm,z_mm=plane,crop_center_x_px=cx,crop_center_y_px=cy))
            data=intensity[cy-50:cy+50,cx-50:cx+50]
            assert data.shape==(100,100)
            stack.append(data)
        np.savez_compressed(out/f'group1_{nm}nm_raw_roi100.npz',intensity=stack,z_mm=z,pixel_size_mm=dx*1e3)
        print(f'Reconstructed {nm} nm ROI100',flush=True)
    (out/'export_metadata.json').write_text(json.dumps(dict(run_dir=str(args.run_dir),
        reconstruction_error_fraction=None if no_phase_mask else reconstruction_error,pixel_size_mm=dx*1e3,
        no_phase_mask=no_phase_mask,mode=1,total_free_propagation_to_output_mm=(z_input+int(meta['num_layers'])*z_layers+z_prop)*1e3,
        localization=('Peak of sigma=2px Gaussian-smoothed intensity in target-centered 361px search window; raw data not smoothed for moments' if bright_center else 'Original ROI100 centers when available; otherwise 10%-peak centroid in target-centered 361px search window'),
        centers=localization),indent=2))
    if full_moments:
        with (out/'full_field_measurements.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=full_moments[0].keys())
            writer.writeheader();writer.writerows(full_moments)
