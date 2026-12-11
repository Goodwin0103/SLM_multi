"""Adaptive caustic sampling of mode1 with trained phase masks restored."""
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


from datetime import datetime
from zoneinfo import ZoneInfo
from analyse.fit_direct_field_m2 import propagation
from scipy.ndimage import gaussian_filter, label
from matplotlib.patches import Ellipse


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_dir',type=Path);args=parser.parse_args()
    args.device='cpu';args.input_mat=Path('data/mmf_6modes_GRIN_141_PD1.20.mat')
    no_phase_mask=False
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y%m%d_%H%M%S')
    out=args.run_dir/'m2_recomputed'/f'mode1_target_threshold_sensitivity_{stamp}'
    out.mkdir(parents=True,exist_ok=False)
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

    reconstructed=np.abs(output_field[:,pad_out:pad_out+out_size,pad_out:pad_out+out_size])**2
    reconstruction_error=float(np.max(np.abs(reconstructed-saved_intensity))/float(saved_intensity.max()))
    if reconstruction_error>1e-4:raise RuntimeError(f'Reconstruction mismatch {reconstruction_error}')
    assert any(torch.count_nonzero(layer.phase).item()>0 for layer in model.layers)
    print(f'Trained masks restored; reconstruction error={reconstruction_error:.3e}',flush=True)
    original_canvas_px=output_field.shape[-1]
    n=output_field.shape[-1]
    freq=np.fft.fftfreq(n,d=dx);fy,fx=np.meshgrid(freq,freq,indexing='ij')
    spots=list(csv.DictReader((args.run_dir/'M2_L2_target_spots_windowed.csv').open()))
    all_fits=[];all_diagnostic=[]
    thresholds=(.05,.10,.15,.20)
    for wi,wl in enumerate(wavelengths):
        nm=int(round(float(wl)*1e9));spectrum=np.fft.fft2(output_field[wi].astype(np.complex128))
        krel=-2*np.pi*(fx*fx+fy*fy)/(np.sqrt((1/float(wl))**2-fx*fx-fy*fy)+1/float(wl))
        target=next(r for r in spots if int(r['mode'])==1 and int(r['wavelength_nm'])==nm)
        bx=int(target['center_x_px'])+pad_out;by=int(target['center_y_px'])+pad_out
        cache={};measurement_cache={}
        yy,xx=np.indices((100,100),dtype=float)
        def roi(z):
            z=float(z)
            if z not in cache:
                intensity=np.abs(np.fft.ifft2(spectrum*np.exp(1j*krel*z*1e-3)))**2
                search=intensity[by-180:by+181,bx-180:bx+181]
                py,px=np.unravel_index(np.argmax(gaussian_filter(search,2)),search.shape)
                cx,cy=bx-180+int(px),by-180+int(py)
                data=intensity[cy-50:cy+50,cx-50:cx+50].copy()
                assert data.shape==(100,100)
                cache[z]=(data,cx,cy)
            return cache[z]
        def width(data):
            power=float(data.sum());cx=float((data*xx).sum()/power);cy=float((data*yy).sum()/power)
            rx=float(2*np.sqrt((data*(xx-cx)**2).sum()/power)*dx*1e3)
            ry=float(2*np.sqrt((data*(yy-cy)**2).sum()/power)*dx*1e3)
            return cx,cy,rx,ry,float(np.hypot(rx,ry)/np.sqrt(2))
        def measure(z,t):
            key=(float(z),t)
            if key in measurement_cache:return measurement_cache[key]
            data,cropx,cropy=roi(z)
            active=data>=t*data.max();labels,count=label(active,structure=np.ones((3,3)))
            sy,sx=np.unravel_index(np.argmax(gaussian_filter(data,2)),data.shape)
            ay,ax=np.nonzero(active);nearest=np.argmin((ay-sy)**2+(ax-sx)**2)
            selected=labels==labels[ay[nearest],ax[nearest]]
            used=np.where(selected,data,0.)
            cx,cy,rx,ry,rc=width(used)
            _,_,_,_,allrc=width(np.where(active,data,0.))
            _,_,_,_,rawrc=width(data)
            row=dict(wavelength_nm=nm,threshold_percent=t*100,z_mm=float(z),radius_x_mm=rx,radius_y_mm=ry,radius_circle_mm=rc,centroid_x_px=cx,centroid_y_px=cy,crop_center_x_global_px=cropx,crop_center_y_global_px=cropy,centroid_x_global_px=cropx-50+cx,centroid_y_global_px=cropy-50+cy,retained_pixels=int(selected.sum()),above_threshold_components=int(count),retained_power_fraction=float(used.sum()/data.sum()),all_above_threshold_circle_radius_mm=allrc,raw_circle_radius_mm=rawrc,peak_intensity=float(data.max()),component_border5_power_fraction=float(1-used[5:-5,5:-5].sum()/used.sum()))
            measurement_cache[key]=row
            return row
        dense_z=np.unique(np.concatenate([np.arange(-150,151,5),np.arange(0,51,1)]))
        for t in thresholds:
            diagnostic=[measure(z,t) for z in dense_z];all_diagnostic.extend(diagnostic)
            coarse=[measure(z,t) for z in np.arange(-150,151,5)]
            current={a:propagation(np.arange(-150,151,5),np.array([r[f'radius_{a}_mm'] for r in coarse]),nm) for a in ('x','y')}
            history=[];final_rows=coarse;final_z=np.arange(-150,151,5,dtype=float);balanced=False
            for it in range(4):
                if not all(f['valid_positive_propagation'] for f in current.values()):break
                generated=[]
                for f in current.values():
                    zr=f['waist_radius_mm']/(f['divergence_mrad']/1000)
                    generated.extend((f['waist_z_mm']+zr*np.array([-.85,-.65,-.45,-.25,-.05,.05,.25,.45,.65,.85,-3,-2.8,-2.6,-2.4,-2.2,2.2,2.4,2.6,2.8,3])).tolist())
                final_z=np.array(sorted(set(generated)));final_rows=[measure(z,t) for z in final_z]
                current={a:propagation(final_z,np.array([r[f'radius_{a}_mm'] for r in final_rows]),nm) for a in ('x','y')}
                counts={}
                for a,f in current.items():
                    if f['valid_positive_propagation']:
                        zr=f['waist_radius_mm']/(f['divergence_mrad']/1000);norm=np.abs(final_z-f['waist_z_mm'])/zr
                        counts[a]=dict(near_points=int((norm<=1).sum()),far_points=int((norm>2).sum()))
                balanced=len(counts)==2 and all(c['near_points']>=.35*len(final_z) and c['far_points']>=.35*len(final_z) for c in counts.values())
                history.append(dict(iteration=it,counts=counts,fits=current))
                if balanced:break
            write_csv(out/f'mode1_{nm}nm_threshold{t*100:g}pct_selected.csv',final_rows)
            fig,axes=plt.subplots(2,1,figsize=(9,8),layout='constrained')
            for ax,a in zip(axes,('x','y')):
                f=current[a];all_fits.append(dict(wavelength_nm=nm,threshold_percent=t*100,axis=a,near_far_balanced=balanced,points=len(final_z),**f))
                radii=np.array([r[f'radius_{a}_mm'] for r in final_rows])
                ax.plot(final_z,radii,'o',ms=3,label='Selected main-component widths')
                grid=np.linspace(final_z.min(),final_z.max(),400)
                ax.plot(grid,np.sqrt(np.maximum(np.polyval([f['quadratic_a'],f['quadratic_b'],f['quadratic_c']],grid-f['z_origin_mm']),0)),label=f"M2={f['m2']}; R2(w2)={f['r_squared_radius_squared']:.4f}")
                ax.set(xlabel='z relative to output (mm)',ylabel=f'{a} radius (mm)');ax.legend(fontsize=8);ax.grid(alpha=.25)
            fig.suptitle(f'Mode1 | {nm} nm | ROI100 | threshold {t*100:g}% | adaptive sampling\nNear/far balance achieved: {balanced}; thresholded-width estimate')
            fig.savefig(out/f'mode1_{nm}nm_threshold{t*100:g}pct_m2.png',dpi=150);plt.close(fig)
            (out/f'mode1_{nm}nm_threshold{t*100:g}pct_history.json').write_text(json.dumps(history,indent=2))
        write_csv(out/f'mode1_{nm}nm_dense_measurements.csv',[r for r in all_diagnostic if r['wavelength_nm']==nm])
        fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
        for t in thresholds:
            rows=[measure(z,t) for z in dense_z];local=[r for r in rows if 0<=r['z_mm']<=50]
            axes[0,0].plot(dense_z,[r['radius_circle_mm'] for r in rows],'.-',label=f'{t*100:g}%')
            axes[0,1].plot([r['z_mm'] for r in local],[r['radius_circle_mm'] for r in local],'.-',label=f'{t*100:g}% main component')
            axes[1,0].plot([r['z_mm'] for r in local],[r['retained_pixels'] for r in local],'.-',label=f'{t*100:g}%')
            axes[1,1].plot([r['z_mm'] for r in local],[r['retained_power_fraction'] for r in local],'.-',label=f'{t*100:g}%')
        axes[0,0].set(ylabel='Circular radius (mm)',title='Same z planes: threshold sensitivity')
        axes[0,1].set(ylabel='Circular radius (mm)',title='0 to 50 mm: dense 1 mm sampling')
        axes[1,0].set(ylabel='Retained pixels',title='Size of selected bright component')
        axes[1,1].set(ylabel='Retained power / raw ROI power',title='Energy retained after threshold and component selection')
        for ax in axes.flat:ax.set_xlabel('z (mm)');ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.suptitle(f'Mode1 | {nm} nm | trained masks | ROI100 threshold diagnostics')
        fig.savefig(out/f'mode1_{nm}nm_threshold_diagnostics.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(4,6,figsize=(20,13),layout='constrained')
        for axs,t in zip(axes,thresholds):
            for ax,z in zip(axs,(0,10,20,30,40,50)):
                data,_,_=roi(z);r=measure(z,t);active=data>=t*data.max();labels,_=label(active,structure=np.ones((3,3)))
                sy,sx=np.unravel_index(np.argmax(gaussian_filter(data,2)),data.shape);ay,axp=np.nonzero(active);idx=np.argmin((ay-sy)**2+(axp-sx)**2);mask=labels==labels[ay[idx],axp[idx]]
                coords=(np.arange(100)+.5)*dx*1e3
                ax.imshow(data,cmap='inferno',vmin=0,vmax=data.max(),extent=[0,100*dx*1e3,100*dx*1e3,0])
                ax.contour(coords,coords,mask.astype(float),levels=[.5],colors='white',linewidths=.7)
                cx=(r['centroid_x_px']+.5)*dx*1e3;cy=(r['centroid_y_px']+.5)*dx*1e3
                ax.add_patch(Ellipse((cx,cy),2*r['radius_x_mm'],2*r['radius_y_mm'],fill=False,color='cyan',lw=1));ax.plot(cx,cy,'+',color='lime',ms=5)
                ax.set_title(f"{t*100:g}% | z={z} | r={r['radius_circle_mm']:.3f}mm",fontsize=8);ax.set_axis_off()
        fig.suptitle(f'Mode1 | {nm} nm | raw ROI100 at z=0..50 mm\nWhite: selected component; cyan: 2 sigma width; green: component centroid; per-plane peak scaling')
        fig.savefig(out/f'mode1_{nm}nm_0to50_threshold_fields.png',dpi=150);plt.close(fig)
        np.savez_compressed(out/f'mode1_{nm}nm_dense_raw_roi100.npz',z_mm=dense_z,raw=[roi(z)[0] for z in dense_z],pixel_size_mm=dx*1e3)
        print('Finished wavelength',nm,flush=True)
    write_csv(out/'m2_threshold_summary.csv',all_fits)
    write_csv(out/'all_dense_measurements.csv',all_diagnostic)
    (out/'summary.json').write_text(json.dumps(dict(thresholds=thresholds,method='ROI100; sigma2-smoothed peak crop; 8-connected component; raw intensity weighted centroid and 2sigma; adaptive near/far sampling; no M2 lower bound',results=all_fits),indent=2))
    print(out,flush=True)


if __name__=='__main__':main()
