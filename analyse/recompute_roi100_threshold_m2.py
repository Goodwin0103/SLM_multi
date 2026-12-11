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
from analyse.fit_direct_field_m2 import propagation


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run_dir',type=Path);ap.add_argument('--threshold',type=float,default=.10);ap.add_argument('--raw-source',type=Path);args=ap.parse_args()
    if not 0 < args.threshold < 1: ap.error('threshold must be between 0 and 1')
    parent=args.run_dir/'m2_recomputed/interval_m2_scan_roi100'
    source=args.raw_source or parent/'direct_field_second_moments_no_fit'
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y%m%d_%H%M%S')
    out=parent/f'roi100_threshold{args.threshold*100:g}pct_m2_{stamp}'
    out.mkdir(parents=True,exist_ok=False)
    if not source.exists():
        from analyse.export_group1_raw_roi100 import export
        source=out/"raw_input"
        export(args.run_dir,source)
    results=[]
    for nm in (654,852):
        raw=np.load(source/f'group1_{nm}nm_raw_roi100.npz')
        intensities=raw['intensity'];z=raw['z_mm'];dx=float(raw['pixel_size_mm'])
        assert intensities.shape==(len(z),100,100)
        yy,xx=np.indices((100,100),dtype=float)
        measurements=[];filtered=[]
        for plane,original in zip(z,intensities):
            cutoff=args.threshold*float(original.max())
            data=np.where(original>=cutoff,original,0.0)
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
        fig.suptitle(f'Group 1 | {nm} nm | ROI100 only\nThreshold {args.threshold*100:g}% second moments + full-scan quadratic propagation fit')
        fig.savefig(out/f'group1_{nm}nm_roi100_m2_fit.png',dpi=170);plt.close(fig)
        for show_filtered in (False,True):
            fig,axes=plt.subplots(11,6,figsize=(18,29),layout='constrained')
            for ax,original,used,plane,row in zip(axes.flat,intensities,filtered,z,measurements):
                shown=used if show_filtered else original
                ax.imshow(shown,cmap='inferno',vmin=0,vmax=float(original.max()),extent=[0,100*dx,100*dx,0])
                cx=row['centroid_x_px']*dx;cy=row['centroid_y_px']*dx
                rx=row['radius_x_mm'];ry=row['radius_y_mm']
                coords=(np.arange(100)+.5)*dx
                if not show_filtered:
                    ax.contour(coords,coords,original,levels=[row['threshold_intensity']],colors='white',linewidths=.5,linestyles='--')
                ax.add_patch(Ellipse((cx,cy),2*rx,2*ry,fill=False,color='cyan',lw=.9))
                ax.plot(cx,cy,'+',color='lime',ms=4)
                ax.plot([cx,cx+rx],[cy,cy],color='cyan',lw=.6)
                ax.plot([cx,cx],[cy,cy+ry],color='cyan',lw=.6)
                ax.set_title(f'z={plane:+g} | wx={rx:.3f}, wy={ry:.3f} mm',fontsize=8)
                ax.set_xlim(0,100*dx);ax.set_ylim(100*dx,0)
                ax.set_xticks([0,.625,1.25]);ax.set_yticks([0,.625,1.25]);ax.tick_params(labelsize=7)
            for ax in list(axes.flat)[len(z):]:ax.set_visible(False)
            display='Thresholded intensity used for calculation' if show_filtered else 'Raw intensity; white dashed line: threshold boundary'
            fig.suptitle(f'Group 1 | {nm} nm | ROI100 | threshold {args.threshold*100:g}% of each plane peak\n{display}\nCyan: measured 2 sigma radii; green: centroid; per-plane display scaling; coordinates in mm',fontsize=13)
            suffix='thresholded_fields' if show_filtered else 'raw_fields_with_measured_radii'
            fig.savefig(out/f'group1_{nm}nm_{suffix}.png',dpi=150);plt.close(fig)
    write_csv(out/'m2_summary.csv',results)
    (out/'summary.json').write_text(json.dumps(dict(source=str(source),input='Saved raw floating point intensity ROI100 stacks; moments freshly recomputed, no reuse of measured radii',roi_px=[100,100],pixel_size_mm=dx,intensity_threshold=dict(relative_to_each_plane_peak=args.threshold,rule='Pixels below threshold set to zero; retained intensities unchanged'),background_subtraction=None,gaussian_profile_fit=False,propagation_fit='Unweighted quadratic fit to radius squared, all 61 planes, -150 to +150 mm',caveat='Threshold-dependent truncated-intensity M2 estimate, not full-field M2. Circular M2 is descriptive.',results=results),indent=2))
    (out/'README.md').write_text(f'ROI100 阈值重算：每个z平面低于其自身峰值{args.threshold*100:g}%的像素置零，保留像素保持原强度。对阈值后的强度重新计算质心和二阶矩半径（wx=2σx、wy=2σy）。不扣背景、不拟合高斯、不挑选局部区间。全范围−150至+150 mm共61点做半径平方二次拟合计算M²。\n\n光场图：原始光强上叠加白色虚线阈值边界、青色测量半径椭圆、绿色质心；另一张显示真正参与计算的阈值后光强。各面板按本面原始峰值显示。原始与阈值后强度均保存于NPZ，CSV含每面保留能量比例。\n\n这是依赖阈值的截断光强M²估计，不是完整光束二阶矩M²；圆等效值仅作描述。\n')
    print(out)
    for r in results: print(r['wavelength_nm'],r['axis'],r['m2'])


if __name__=='__main__':main()
