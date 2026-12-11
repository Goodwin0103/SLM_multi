"""Recompute ROI100 moments from raw saved intensities and fit full-scan M2."""
import argparse
import csv
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.ndimage import label, gaussian_filter
from analyse.fit_direct_field_m2 import propagation


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run_dir',type=Path);ap.add_argument('--threshold',type=float,default=.10);ap.add_argument('--raw-source',type=Path);ap.add_argument('--no-phase-mask',action='store_true');args=ap.parse_args()
    if not 0 < args.threshold < 1: ap.error('threshold must be between 0 and 1')
    parent=args.run_dir/'m2_recomputed/interval_m2_scan_roi100'
    source=args.raw_source or parent/'direct_field_second_moments_no_fit'
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y%m%d_%H%M%S')
    out=parent/(('mode1_no_phase_mask_' if args.no_phase_mask else '')+f'roi100_bright_center_threshold{args.threshold*100:g}pct_m2_{stamp}')
    out.mkdir(parents=True,exist_ok=False)
    from analyse.export_group1_raw_roi100 import export
    source=out/'raw_input'
    export(args.run_dir,source,bright_center=True,no_phase_mask=args.no_phase_mask)
    results=[]
    for nm in (654,852):
        raw=np.load(source/f'group1_{nm}nm_raw_roi100.npz')
        intensities=raw['intensity'];z=raw['z_mm'];dx=float(raw['pixel_size_mm'])
        assert intensities.shape==(len(z),100,100)
        yy,xx=np.indices((100,100),dtype=float)
        measurements=[];filtered=[]
        for plane,original in zip(z,intensities):
            cutoff=args.threshold*float(original.max())
            active=original>=cutoff
            labels,_=label(active,structure=np.ones((3,3)))
            smooth=gaussian_filter(original,2)
            sy,sx=np.unravel_index(np.argmax(smooth),smooth.shape)
            ay,ax=np.nonzero(active)
            nearest=np.argmin((ax-sx)**2+(ay-sy)**2)
            component=labels[ay[nearest],ax[nearest]]
            data=np.where(labels==component,original,0.0)
            filtered.append(data)
            power=float(data.sum())
            cx=float((data*xx).sum()/power);cy=float((data*yy).sum()/power)
            rx=2*np.sqrt((data*(xx-cx)**2).sum()/power)*dx
            ry=2*np.sqrt((data*(yy-cy)**2).sum()/power)*dx
            measurements.append(dict(z_mm=float(plane),threshold_intensity=cutoff,retained_power_fraction=power/float(original.sum()),retained_pixels=int(np.count_nonzero(data)),centroid_x_px=cx,centroid_y_px=cy,radius_x_mm=float(rx),radius_y_mm=float(ry),radius_circle_mm=float(np.sqrt((rx*rx+ry*ry)/2))))
        write_csv(out/f'group1_{nm}nm_roi100_measurements.csv',measurements)
        np.savez_compressed(out/f'group1_{nm}nm_raw_roi100.npz',intensity=intensities,thresholded_intensity=filtered,z_mm=z,pixel_size_mm=dx)
        fig,axes=plt.subplots(3,1,figsize=(9,12),layout='constrained')
        for ax,axis in zip(axes,('x','y','circle')):
            radius=np.array([r[f'radius_{axis}_mm'] for r in measurements])
            fit=propagation(z,radius,nm)
            m2_label=f"M2={fit['m2']:.4f}" if fit['m2'] is not None else 'Invalid propagation fit: M2 undefined'
            results.append(dict(wavelength_nm=nm,axis=axis,points=len(z),z_start_mm=float(z.min()),z_end_mm=float(z.max()),**fit))
            grid=np.linspace(z.min(),z.max(),500)
            curve=np.sqrt(np.maximum(np.polyval([fit['quadratic_a'],fit['quadratic_b'],fit['quadratic_c']],grid-fit['z_origin_mm']),0))
            ax.plot(z,radius,'o',ms=4,label=f'ROI100 second moments: threshold {args.threshold*100:g}%' )
            ax.plot(grid,curve,label=f"{m2_label}; R2(radius squared)={fit['r_squared_radius_squared']:.5f}")
            ax.set(xlabel='z relative to output (mm)',ylabel=f'{axis}: 2 sigma radius (mm)')
            ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.suptitle(f'Group 1 | {nm} nm | ROI100 | {"no phase masks" if args.no_phase_mask else "trained masks"}\nThreshold {args.threshold*100:g}% second moments + full-scan quadratic propagation fit')
        fig.savefig(out/f'group1_{nm}nm_roi100_m2_fit.png',dpi=170);plt.close(fig)
        for show_filtered in (False,True):
            fig,axes=plt.subplots(11,6,figsize=(18,29),layout='constrained')
            for ax,original,used,plane,row in zip(axes.flat,intensities,filtered,z,measurements):
                shown=used if show_filtered else original
                ax.imshow(shown,cmap='inferno',vmin=0,vmax=float(original.max()),extent=[0,100*dx,100*dx,0])
                cx=(row['centroid_x_px']+.5)*dx;cy=(row['centroid_y_px']+.5)*dx
                rx=row['radius_x_mm'];ry=row['radius_y_mm']
                coords=(np.arange(100)+.5)*dx
                if not show_filtered:
                    ax.contour(coords,coords,(used>0).astype(float),levels=[.5],colors='white',linewidths=.5,linestyles='--')
                ax.add_patch(Ellipse((cx,cy),2*rx,2*ry,fill=False,color='cyan',lw=.9))
                ax.plot(cx,cy,'+',color='lime',ms=4)
                ax.plot([cx,cx+rx],[cy,cy],color='cyan',lw=.6)
                ax.plot([cx,cx],[cy,cy+ry],color='cyan',lw=.6)
                ax.set_title(f'z={plane:+g} | wx={rx:.3f}, wy={ry:.3f} mm',fontsize=8)
                ax.set_xlim(0,100*dx);ax.set_ylim(100*dx,0)
                ax.set_xticks([0,.625,1.25]);ax.set_yticks([0,.625,1.25]);ax.tick_params(labelsize=7)
            for ax in list(axes.flat)[len(z):]:ax.set_visible(False)
            display='Thresholded intensity used for calculation' if show_filtered else 'Raw intensity; white dashed line: selected bright-component boundary'
            fig.suptitle(f'Group 1 | {nm} nm | ROI100 | threshold {args.threshold*100:g}% of each plane peak\n{display}\nCyan: measured 2 sigma radii; green: bright-component centroid; per-plane display scaling; coordinates in mm',fontsize=13)
            suffix='thresholded_fields' if show_filtered else 'raw_fields_with_measured_radii'
            fig.savefig(out/f'group1_{nm}nm_{suffix}.png',dpi=150);plt.close(fig)
    if args.no_phase_mask:
        full=list(csv.DictReader((source/'full_field_measurements.csv').open()))
        baseline=[]
        for nm in (654,852):
            selected=[r for r in full if int(r['wavelength_nm'])==nm]
            z_full=np.array([float(r['z_mm']) for r in selected])
            fig,axes=plt.subplots(2,1,figsize=(9,8),layout='constrained')
            for ax,axis in zip(axes,('x','y')):
                radii=np.array([float(r[f'radius_{axis}_mm']) for r in selected])
                fitted=propagation(z_full,radii,nm)
                baseline.append(dict(wavelength_nm=nm,axis=axis,**fitted))
                ax.plot(z_full,radii,'o',ms=3,label='Full field: no threshold')
                curve=np.sqrt(np.maximum(np.polyval([fitted['quadratic_a'],fitted['quadratic_b'],fitted['quadratic_c']],z_full-fitted['z_origin_mm']),0))
                ax.plot(z_full,curve,label=f"M2={fitted['m2']}; R2(w2)={fitted['r_squared_radius_squared']:.5f}")
                ax.set(xlabel='z relative to output (mm)',ylabel=f'{axis} radius (mm)');ax.legend();ax.grid(alpha=.25)
            fig.suptitle(f'Mode 1 | {nm} nm | all phase masks zero | full-field second moments')
            fig.savefig(out/f'mode1_{nm}nm_no_mask_full_field_m2.png',dpi=150);plt.close(fig)
        write_csv(out/'full_field_m2_summary.csv',baseline)
        write_csv(out/'full_field_measurements.csv',full)
        print('Full-field baseline:',json.dumps(baseline),flush=True)
    write_csv(out/'m2_summary.csv',results)
    (out/'summary.json').write_text(json.dumps(dict(no_phase_mask=args.no_phase_mask,mode=1,source=str(source),input='Newly reconstructed ROI100 centered on smoothed target bright peak; component centroid for central moments',roi_px=[100,100],pixel_size_mm=dx,intensity_threshold=dict(relative_to_each_plane_peak=args.threshold,rule='Retain only 8-connected above-threshold component nearest smoothed bright peak; retained intensities unchanged'),background_subtraction=None,gaussian_profile_fit=False,propagation_fit='Unweighted quadratic fit to radius squared, all 61 planes, -150 to +150 mm',caveat='Threshold-dependent truncated-intensity M2 estimate, not full-field M2. Circular M2 is descriptive.',results=results),indent=2))
    (out/'README.md').write_text(f'ROI100 阈值重算：每个z平面以sigma=2像素平滑光强的目标亮斑峰值重新居中裁剪ROI100，平滑仅用于定位。低于原始ROI峰值{args.threshold*100:g}%的像素置零；只保留靠近亮斑峰值的8连通区域，区域外像素不参与计算，保留像素保持原强度。对阈值后的强度重新计算质心和二阶矩半径（wx=2σx、wy=2σy）。不扣背景、不拟合高斯、不挑选局部区间。全范围−150至+150 mm共61点做半径平方二次拟合计算M²。\n\n光场图：原始光强上叠加白色虚线所选亮斑连通区域边界、青色测量半径椭圆、绿色质心；另一张显示真正参与计算的阈值后光强。各面板按本面原始峰值显示。原始与阈值后强度均保存于NPZ，CSV含每面保留能量比例。\n\n这是依赖阈值的截断光强M²估计，不是完整光束二阶矩M²；圆等效值仅作描述。\n')
    print(out)
    for r in results: print(r['wavelength_nm'],r['axis'],r['m2'])


if __name__=='__main__':main()
