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
    out=args.run_dir/'m2_recomputed'/f'mode1_target_roi100_threshold10pct_adaptive_{stamp}'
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
    records=[]
    for wi,wl in enumerate(wavelengths):
        wavelength=float(wl);nm=int(round(wavelength*1e9))
        spectrum=np.fft.fft2(output_field[wi].astype(np.complex128))
        # Remove global carrier; double precision avoids avoidable phase rounding.
        k=2*np.pi/wavelength
        k_relative=-2*np.pi*(fx*fx+fy*fy)/(np.sqrt((1/wavelength)**2-fx*fx-fy*fy)+1/wavelength)
        target=next(r for r in spots if int(r['mode'])==1 and int(r['wavelength_nm'])==nm)
        base_x=int(target['center_x_px'])+pad_out;base_y=int(target['center_y_px'])+pad_out
        cache={};images={}
        def measure(zmm):
            key=float(zmm)
            if key in cache:return cache[key]
            field=np.fft.ifft2(spectrum*np.exp(1j*k_relative*zmm*1e-3))
            intensity=np.abs(field)**2
            search=intensity[base_y-180:base_y+181,base_x-180:base_x+181]
            py,px=np.unravel_index(np.argmax(gaussian_filter(search,2)),search.shape)
            crop_x,crop_y=base_x-180+int(px),base_y-180+int(py)
            data=intensity[crop_y-50:crop_y+50,crop_x-50:crop_x+50]
            if data.shape!=(100,100):raise ValueError('Incomplete ROI')
            active=data>=.1*data.max()
            labels,_=label(active,structure=np.ones((3,3)))
            sy,sx=np.unravel_index(np.argmax(gaussian_filter(data,2)),data.shape)
            ay,ax=np.nonzero(active);nearest=np.argmin((ax-sx)**2+(ay-sy)**2)
            used=np.where(labels==labels[ay[nearest],ax[nearest]],data,0.)
            yy,xx=np.indices(data.shape);power=used.sum()
            cx=float((used*xx).sum()/power);cy=float((used*yy).sum()/power)
            rx=2*np.sqrt((used*(xx-cx)**2).sum()/power)*dx*1e3
            ry=2*np.sqrt((used*(yy-cy)**2).sum()/power)*dx*1e3
            row=dict(z_mm=key,radius_x_mm=float(rx),radius_y_mm=float(ry),centroid_x_px=cx,centroid_y_px=cy,crop_center_x_global_px=crop_x,crop_center_y_global_px=crop_y,retained_power_fraction_of_roi=float(power/data.sum()),retained_pixels=int((used>0).sum()),roi_power_fraction_of_canvas=float(data.sum()/intensity.sum()),power=float(power),edge20_power_fraction=float(1-used[5:-5,5:-5].sum()/power))
            cache[key]=row;images[key]=(data,used)
            return row
        coarse_z=np.linspace(-150,150,61)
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
        refinement_history=[]
        for iteration in range(5):
            updated={};classification={}
            for axis in ('x','y'):
                candidate=propagation(z,np.array([r[f'radius_{axis}_mm'] for r in rows]),nm)
                updated[axis]=candidate
                if candidate['valid_positive_propagation']:
                    zr=candidate['waist_radius_mm']/(candidate['divergence_mrad']/1000)
                    t=np.abs(z-candidate['waist_z_mm'])/zr
                    classification[axis]=dict(near=int((t<=1).sum()),far=int((t>2).sum()))
            refinement_history.append(dict(iteration=iteration,classification=classification,fits=updated))
            balanced=(len(classification)==2 and all(v['near']>=.35*len(z) and v['far']>=.35*len(z) for v in classification.values()))
            if balanced or iteration==4 or any(not f['valid_positive_propagation'] for f in updated.values()):break
            new=[]
            for f in updated.values():
                zr=f['waist_radius_mm']/(f['divergence_mrad']/1000);z0=f['waist_z_mm']
                new.extend((z0+zr*np.array([-.85,-.65,-.45,-.25,-.05,.05,.25,.45,.65,.85,-3,-2.8,-2.6,-2.4,-2.2,2.2,2.4,2.6,2.8,3])).tolist())
            z=np.array(sorted(set(new)));rows=[measure(v) for v in z]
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
            ax.plot(z[near],radii[near],'o',label=f'Within fitted zR: {near.sum()} planes')
            ax.plot(z[far],radii[far],'s',label=f'Beyond fitted 2 zR: {far.sum()} planes')
            mid=~(near|far)
            if mid.any():ax.plot(z[mid],radii[mid],'.',label='Intermediate')
            grid=np.linspace(z.min(),z.max(),600)
            ax.plot(grid,np.sqrt(np.maximum(np.polyval([fit['quadratic_a'],fit['quadratic_b'],fit['quadratic_c']],grid-fit['z_origin_mm']),0)),label=f"M2={fit['m2']:.6f}, R2(w2)={fit['r_squared_radius_squared']:.8f}")
            ax.axvline(fit['waist_z_mm'],ls='--',color='.5')
            ax.set(xlabel='Free-space back/forward propagation from output (mm)',ylabel=f'{axis}: 2 sigma radius (mm)');ax.legend(fontsize=8);ax.grid(alpha=.25)
        fig.suptitle(f'Mode1 | {nm} nm | trained phase masks | adaptive near/far sampling\nROI100 | 10% peak threshold | main bright component; adaptive sampling')
        fig.savefig(out/f'mode1_{nm}nm_adaptive_m2.png',dpi=160);plt.close(fig)
        write_csv(out/f'mode1_{nm}nm_selected_measurements.csv',rows)
        # All selected planes, retaining both measured intensity and actual calculation mask.
        for filtered in (False,True):
            panels=int(np.ceil(len(z)/5))
            fig,axes=plt.subplots(panels,5,figsize=(17,panels*3.3),layout='constrained',squeeze=False)
            raw_stack=[];used_stack=[]
            for ax,zz,row in zip(axes.flat,z,rows):
                raw,used=images[float(zz)];raw_stack.append(raw);used_stack.append(used)
                ax.imshow(used if filtered else raw,cmap='inferno',vmin=0,vmax=raw.max(),extent=[0,100*dx*1e3,100*dx*1e3,0])
                coords=(np.arange(100)+.5)*dx*1e3
                if not filtered:ax.contour(coords,coords,(used>0).astype(float),levels=[.5],colors='white',linewidths=.6,linestyles='--')
                cx=(row['centroid_x_px']+.5)*dx*1e3;cy=(row['centroid_y_px']+.5)*dx*1e3
                ax.add_patch(Ellipse((cx,cy),2*row['radius_x_mm'],2*row['radius_y_mm'],fill=False,color='cyan',lw=1))
                ax.plot(cx,cy,'+',color='lime',ms=5)
                ax.set_title(f"z={zz:.2f} mm\nwx={row['radius_x_mm']:.3f}, wy={row['radius_y_mm']:.3f} mm",fontsize=8)
                ax.set(xlabel='x (mm)',ylabel='y (mm)')
            for ax in list(axes.flat)[len(z):]:ax.set_visible(False)
            title='Thresholded component used for moments' if filtered else 'Raw ROI100; white dashed: selected component boundary'
            fig.suptitle(f'Mode1 | {nm} nm | trained masks | {title}\nCyan: measured 2 sigma radii; green: bright-component centroid; each panel scaled to own peak')
            suffix='thresholded' if filtered else 'raw_with_radii'
            fig.savefig(out/f'mode1_{nm}nm_selected_fields_{suffix}.png',dpi=140);plt.close(fig)
        np.savez_compressed(out/f'mode1_{nm}nm_selected_intensity.npz',z_mm=z,raw=raw_stack,thresholded=used_stack,pixel_size_mm=dx*1e3)
        record=dict(wavelength_nm=nm,refinement_history=refinement_history,near_far_balanced=balanced,axes=fits,coarse_sampling_fit=sampling_fits,max_retained_border5_power_fraction=max(r['edge20_power_fraction'] for r in rows),selected_z_mm=z.tolist())
        records.append(record)
        print(json.dumps(record,indent=2),flush=True)
    summary=dict(mode=1,phase_masks='Original trained phase masks restored',reconstruction_error_fraction=reconstruction_error,original_canvas_px=original_canvas_px,propagation='Original model propagation and layer crops up to output, then double-precision angular-spectrum virtual free-space caustic',threshold=.10,roi='Bright-peak centered ROI100; 8-connected threshold component nearest smoothed bright peak; centroid from retained intensity',pixel_size_um=dx*1e6,canvas_px=n,sampling='61 coarse points from -150 to +150 mm; union of 10 near and 10 far planes per axis based on coarse fits',standards_note='Near/far distribution follows ISO-style sampling principle; not a claim of full ISO measurement compliance',results=records)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    flattened=[dict(wavelength_nm=r['wavelength_nm'],axis=a,**fit) for r in records for a,fit in r['axes'].items()]
    write_csv(out/'m2_summary.csv',flattened)
    (out/'README.md').write_text('模式1，训练好的phase mask。保持原先ROI100+10%峰值阈值+主亮斑连通区域的宽度算法，仅修改z选点方式。\n\n每面在目标附近寻找sigma=2像素平滑亮斑峰值，居中裁剪100×100原始光强。低于本面ROI峰值10%的像素剔除；只保留靠近亮斑的8连通区域，按原强度计算质心和2σx/y半径。\n\n先−150至+150mm粗扫61点，二次拟合半径平方，估计各轴束腰和有效瑞利长度。每轴生成10个近束腰点和10个超过2zR的远场点，合并近重复点后使用两轴并集。最终JSON报告按最终拟合重新分类的点数。选点依据粗扫估计，若最终近/远比例偏离，说明截断主瓣宽度不服从稳定的传播模型。\n\n这些是阈值主瓣宽度的描述性M²估计，不是完整光场二阶矩M²；即使分布符合近/远场原则，也不能消除阈值造成的模型偏差。没有施加M²≥1约束或挑选使结果更好看的局部区间。\n')
    print(out,flush=True)


if __name__=='__main__':main()
