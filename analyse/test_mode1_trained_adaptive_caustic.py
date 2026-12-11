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


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_dir',type=Path);args=parser.parse_args()
    args.device='cpu';args.input_mat=Path('data/mmf_6modes_GRIN_141_PD1.20.mat')
    no_phase_mask=False
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y%m%d_%H%M%S')
    out=args.run_dir/'m2_recomputed'/f'mode1_trained_masks_adaptive_caustic_{stamp}'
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
    # Larger zero-padded free-space canvas to retain the divergent leakage field.
    original_canvas_px=output_field.shape[-1]
    output_field=np.pad(output_field,((0,0),(original_canvas_px,original_canvas_px),(original_canvas_px,original_canvas_px)))
    n=output_field.shape[-1]
    freq=np.fft.fftfreq(n,d=dx);fy,fx=np.meshgrid(freq,freq,indexing='ij')
    records=[]
    for wi,wl in enumerate(wavelengths):
        wavelength=float(wl);nm=int(round(wavelength*1e9))
        spectrum=np.fft.fft2(output_field[wi].astype(np.complex128))
        # Remove global carrier; double precision avoids avoidable phase rounding.
        k=2*np.pi/wavelength
        k_relative=-2*np.pi*(fx*fx+fy*fy)/(np.sqrt((1/wavelength)**2-fx*fx-fy*fy)+1/wavelength)
        cache={}
        def measure(zmm):
            key=float(zmm)
            if key in cache:return cache[key]
            field=np.fft.ifft2(spectrum*np.exp(1j*k_relative*zmm*1e-3))
            intensity=np.abs(field)**2
            vx,vy,power=second_moments(intensity,dx)
            row=dict(z_mm=key,radius_x_mm=float(2*np.sqrt(vx)*1e3),radius_y_mm=float(2*np.sqrt(vy)*1e3),edge20_power_fraction=float(1-intensity[20:-20,20:-20].sum()/power),power=power)
            cache[key]=row
            return row
        coarse_z=np.linspace(-150,150,31)
        coarse=[measure(v) for v in coarse_z]
        write_csv(out/f'mode1_{nm}nm_coarse_scan.csv',coarse)
        sampling_fits={}
        for axis in ('x','y'):
            fit=propagation(coarse_z,np.array([r[f'radius_{axis}_mm'] for r in coarse]),nm)
            if not fit['valid_positive_propagation']:raise ValueError(f'Coarse {nm} {axis} fit invalid')
            sampling_fits[axis]=fit
        # Use common planes covering near/far sets for both axes.
        chosen=[]
        for axis,fit in sampling_fits.items():
            z0=fit['waist_z_mm'];zr=fit['waist_radius_mm']/(fit['divergence_mrad']/1000)
            near=z0+zr*np.array([-.85,-.65,-.45,-.25,-.05,.05,.25,.45,.65,.85])
            far=z0+zr*np.array([-3.0,-2.8,-2.6,-2.4,-2.2,2.2,2.4,2.6,2.8,3.0])
            chosen.extend(near.tolist()+far.tolist())
        tolerance=.001*min(f['waist_radius_mm']/(f['divergence_mrad']/1000) for f in sampling_fits.values())
        groups=[]
        for value in sorted(chosen):
            if groups and value-groups[-1][-1]<tolerance: groups[-1].append(value)
            else: groups.append([value])
        z=np.array([np.mean(g) for g in groups])
        rows=[measure(v) for v in z]
        fits={}
        fig,axes=plt.subplots(2,1,figsize=(10,9),layout='constrained')
        for ax,axis in zip(axes,('x','y')):
            radii=np.array([r[f'radius_{axis}_mm'] for r in rows])
            fit=propagation(z,radii,nm)
            if not fit['valid_positive_propagation']: raise RuntimeError(f'Final {nm} {axis} invalid; inspect saved coarse data')
            zr=fit['waist_radius_mm']/(fit['divergence_mrad']/1000)
            normalized=np.abs(z-fit['waist_z_mm'])/zr
            fit.update(effective_rayleigh_length_mm=zr,near_points=int(np.sum(normalized<=1)),far_points=int(np.sum(normalized>2)),intermediate_points=int(np.sum((normalized>1)&(normalized<=2))))
            fits[axis]=fit
            near=normalized<=1;far=normalized>2
            ax.plot(z[near],radii[near],'o',label=f'Near waist: {near.sum()} planes')
            ax.plot(z[far],radii[far],'s',label=f'Beyond 2 zR: {far.sum()} planes')
            mid=~(near|far)
            if mid.any():ax.plot(z[mid],radii[mid],'.',label='Intermediate')
            grid=np.linspace(z.min(),z.max(),600)
            ax.plot(grid,np.sqrt(np.maximum(np.polyval([fit['quadratic_a'],fit['quadratic_b'],fit['quadratic_c']],grid-fit['z_origin_mm']),0)),label=f"M2={fit['m2']:.6f}, R2(w2)={fit['r_squared_radius_squared']:.8f}")
            ax.axvline(fit['waist_z_mm'],ls='--',color='.5')
            ax.set(xlabel='Free-space back/forward propagation from output (mm)',ylabel=f'{axis}: 2 sigma radius (mm)');ax.legend(fontsize=8);ax.grid(alpha=.25)
        fig.suptitle(f'Mode1 | {nm} nm | trained phase masks | adaptive near/far sampling\nFull field, no threshold; virtual free-space caustic from output field')
        fig.savefig(out/f'mode1_{nm}nm_adaptive_m2.png',dpi=160);plt.close(fig)
        write_csv(out/f'mode1_{nm}nm_selected_measurements.csv',rows)
        # Representative full-field plots at normalized x-axis distances.
        fit=fits['x'];zr=fit['effective_rayleigh_length_mm'];z0=fit['waist_z_mm']
        fig,axes=plt.subplots(2,3,figsize=(13,9),layout='constrained')
        for ax,t in zip(axes.flat,(-3,-1,0,1,2.2,3)):
            zz=z0+t*zr
            intensity=np.abs(np.fft.ifft2(spectrum*np.exp(1j*k_relative*zz*1e-3)))**2
            row=measure(zz)
            py,px=np.indices(intensity.shape);power=intensity.sum();cx=float((intensity*px).sum()/power);cy=float((intensity*py).sum()/power)
            extent=[-n*dx*500,n*dx*500,n*dx*500,-n*dx*500]
            ax.imshow(intensity/intensity.max(),extent=extent,cmap='inferno',vmin=0,vmax=1)
            from matplotlib.patches import Ellipse
            ax.add_patch(Ellipse(((cx+.5-n/2)*dx*1e3,(cy+.5-n/2)*dx*1e3),2*row['radius_x_mm'],2*row['radius_y_mm'],fill=False,color='cyan',lw=1))
            ax.set_title(f'(z-z0)/zR={t:g} | z={zz:.1f} mm',fontsize=9);ax.set(xlabel='x (mm)',ylabel='y (mm)')
        fig.suptitle(f'Mode1 | {nm} nm | trained masks | full intensity, cyan: 2 sigma radii')
        fig.savefig(out/f'mode1_{nm}nm_selected_fields.png',dpi=150);plt.close(fig)
        record=dict(wavelength_nm=nm,axes=fits,coarse_sampling_fit=sampling_fits,max_selected_edge20_power_fraction=max(r['edge20_power_fraction'] for r in rows),selected_power_relative_variation=float(np.ptp([r['power'] for r in rows])/np.mean([r['power'] for r in rows])))
        records.append(record)
        print(json.dumps(record,indent=2),flush=True)
    summary=dict(mode=1,phase_masks='Original trained phase masks restored',reconstruction_error_fraction=reconstruction_error,original_canvas_px=original_canvas_px,propagation='Original model propagation and layer crops up to output, then double-precision angular-spectrum virtual free-space caustic',threshold=None,roi='Entire padded output canvas',pixel_size_um=dx*1e6,canvas_px=n,sampling='31 coarse points from -150 to +150 mm; union of 10 near and 10 far planes per axis based on coarse fits',standards_note='Near/far distribution follows ISO-style sampling principle; not a claim of full ISO measurement compliance',results=records)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    flattened=[dict(wavelength_nm=r['wavelength_nm'],axis=a,**fit) for r in records for a,fit in r['axes'].items()]
    write_csv(out/'m2_summary.csv',flattened)
    (out/'README.md').write_text('模式1，恢复原模型训练好的phase mask，保留原模型输入预处理、传播、padding和层间裁剪。对输出复振幅做双精度角谱自由空间正反传播；负z表示输出场的虚拟回传，不代表穿过原系统各裁剪平面的实际光场。完整画布二阶矩，无强度阈值、不拟合高斯。\n\n先−150至+150mm粗扫31点，根据各轴拟合束腰及有效瑞利长度选点：每轴10点在±0.85zR以内，10点在±2.2至3zR，使用两轴选点的并集。报告最终近场、远场点数、边缘能量和功率变化。此处遵循近/远采样分布原则，未声明完整符合ISO标准。\n\n图像、粗扫数据、最终选点数据、M²汇总均在本目录；光场图青色椭圆表示实际2σ半径。结果仍包含原模型有限采样和层间裁剪的影响。\n')
    print(out,flush=True)


if __name__=='__main__':main()
