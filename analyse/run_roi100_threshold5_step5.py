"""Fresh 5%-threshold moments on saved raw ROI100 fields at 5 mm intervals."""
from __future__ import annotations
import argparse
import csv
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import shutil
import numpy as np
from scipy.ndimage import gaussian_filter,label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from analyse.fit_direct_field_m2 import propagation


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run_dir',type=Path);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--threshold',type=float,default=.05);ap.add_argument('--z-min',type=float,default=-150);ap.add_argument('--z-max',type=float,default=150);ap.add_argument('--wavelengths',type=int,nargs='+',default=[654,852]);args=ap.parse_args()
    if not 0<args.threshold<1:ap.error('threshold must be between 0 and 1')
    if args.z_max<=args.z_min:ap.error('z-max must exceed z-min')
    wanted=np.arange(args.z_min,args.z_max+.001,5.)
    pct=args.threshold*100
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y%m%d_%H%M%S')
    out=args.run_dir/'m2_recomputed'/f'mode1_roi100_threshold{pct:g}pct_z{args.z_min:g}to{args.z_max:g}mm_step5mm_{stamp}'
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    for nm in args.wavelengths:
        saved=np.load(args.source/f'mode1_{nm}nm_dense_raw_roi100.npz')
        dx=float(saved['pixel_size_mm'])
        indices=[int(np.flatnonzero(np.isclose(saved['z_mm'],v,atol=1e-9,rtol=0))[0]) for v in wanted]
        raw=saved['raw'][indices]
        assert raw.shape==(len(wanted),100,100)
        yy,xx=np.indices((100,100),dtype=float)
        filtered=[];rows=[]
        for z,data in zip(wanted,raw):
            active=data>=args.threshold*float(data.max());labels,_=label(active,structure=np.ones((3,3)))
            sy,sx=np.unravel_index(np.argmax(gaussian_filter(data,2)),data.shape)
            ay,ax=np.nonzero(active);nearest=np.argmin((ay-sy)**2+(ax-sx)**2)
            used=np.where(labels==labels[ay[nearest],ax[nearest]],data,0.)
            power=float(used.sum());cx=float((used*xx).sum()/power);cy=float((used*yy).sum()/power)
            rx=float(2*np.sqrt((used*(xx-cx)**2).sum()/power)*dx)
            ry=float(2*np.sqrt((used*(yy-cy)**2).sum()/power)*dx)
            rows.append(dict(z_mm=float(z),centroid_x_px=cx,centroid_y_px=cy,radius_x_mm=rx,radius_y_mm=ry,radius_circle_mm=float(np.hypot(rx,ry)/np.sqrt(2)),retained_pixels=int(np.count_nonzero(used)),retained_power_fraction=power/float(data.sum()),threshold_intensity=args.threshold*float(data.max())))
            filtered.append(used)
        write_csv(out/f'mode1_{nm}nm_measurements.csv',rows)
        np.savez_compressed(out/f'mode1_{nm}nm_roi100_fields.npz',z_mm=wanted,raw=raw,thresholded=filtered,pixel_size_mm=dx)
        fig,axes=plt.subplots(3,1,figsize=(10,12),layout='constrained')
        for ax,axis in zip(axes,('x','y','circle')):
            radii=np.array([r[f'radius_{axis}_mm'] for r in rows]);fit=propagation(wanted,radii,nm)
            results.append(dict(wavelength_nm=nm,axis=axis,points=len(wanted),z_start_mm=args.z_min,z_end_mm=args.z_max,step_mm=5.,**fit))
            ax.plot(wanted,radii,'o',ms=4,label=f'ROI100: {pct:g}% threshold main component')
            grid=np.linspace(args.z_min,args.z_max,500)
            curve=np.sqrt(np.maximum(np.polyval([fit['quadratic_a'],fit['quadratic_b'],fit['quadratic_c']],grid-fit['z_origin_mm']),0))
            m2=f"M2={fit['m2']:.4f}" if fit['m2'] is not None else 'No positive physical propagation fit'
            ax.plot(grid,curve,label=f"{m2}; R2(w2)={fit['r_squared_radius_squared']:.4f}")
            ax.set(xlabel='z relative to trained output (mm)',ylabel=f'{axis} 2 sigma radius (mm)');ax.legend(fontsize=8);ax.grid(alpha=.25)
        fig.suptitle(f'Mode1 | {nm} nm | trained phase masks | ROI100 | threshold {pct:g}%\nFixed 5 mm sampling: {args.z_min:g} to {args.z_max:g} mm, {len(wanted)} planes; thresholded-width M2 estimate')
        fig.savefig(out/f'mode1_{nm}nm_m2_fit.png',dpi=160);plt.close(fig)
        for show_used in (False,True):
            fig,axes=plt.subplots(int(np.ceil(len(wanted)/6)),6,figsize=(19,int(np.ceil(len(wanted)/6))*2.8),layout='constrained',squeeze=False)
            coords=(np.arange(100)+.5)*dx
            for ax,z,data,used,row in zip(axes.flat,wanted,raw,filtered,rows):
                ax.imshow(used if show_used else data,cmap='inferno',vmin=0,vmax=data.max(),extent=[0,100*dx,100*dx,0])
                if not show_used:ax.contour(coords,coords,(used>0).astype(float),levels=[.5],colors='white',linewidths=.55,linestyles='--')
                cx=(row['centroid_x_px']+.5)*dx;cy=(row['centroid_y_px']+.5)*dx
                rx,ry=row['radius_x_mm'],row['radius_y_mm']
                ax.add_patch(Ellipse((cx,cy),2*rx,2*ry,fill=False,color='cyan',lw=.9));ax.plot(cx,cy,'+',color='lime',ms=4)
                ax.plot([cx,cx+rx],[cy,cy],color='cyan',lw=.6);ax.plot([cx,cx],[cy,cy+ry],color='cyan',lw=.6)
                ax.set_xlim(0,100*dx);ax.set_ylim(100*dx,0)
                ax.set_xticks([0,.625,1.25]);ax.set_yticks([0,.625,1.25]);ax.tick_params(labelsize=7)
                ax.set_title(f'z={z:+g} mm | wx={rx:.3f}, wy={ry:.3f} mm',fontsize=7.5)
            for ax in list(axes.flat)[len(wanted):]:ax.set_visible(False)
            description='Only pixels used in calculation' if show_used else 'Raw intensity; white dashed: selected bright-component boundary'
            fig.suptitle(f'Mode1 | {nm} nm | ROI100 | threshold {pct:g}% | 5 mm sampling\n{description}\nCyan: measured 2 sigma radii; green: centroid; per-plane peak display scaling; coordinates in mm',fontsize=13)
            suffix='thresholded_fields' if show_used else 'raw_fields_with_measured_radii'
            fig.savefig(out/f'mode1_{nm}nm_{suffix}.png',dpi=150);plt.close(fig)
        print('Completed',nm,flush=True)
    write_csv(out/'m2_summary.csv',results)
    (out/'summary.json').write_text(json.dumps(dict(mode=1,trained_phase_masks=True,roi_px=[100,100],threshold_relative_to_each_plane_peak=args.threshold,component_rule='8-connected component nearest sigma2-smoothed bright peak',centroid='Intensity centroid of retained raw intensity',z_start_mm=args.z_min,z_end_mm=args.z_max,step_mm=5,planes=len(wanted),source=str(args.source),source_usage='Raw saved simulated ROI100 intensities reused; all threshold masks, moments and fits recomputed',sampling='Fixed 5 mm spacing as requested; not adaptive Rayleigh selection',caveat='Threshold-dependent main-component width propagation estimate, not full-field M2; circular M2 descriptive',results=results),indent=2))
    (out/'README.md').write_text(f'模式1，训练phase mask，ROI100，{pct:g}%峰值阈值；{args.z_min:g}至{args.z_max:g}mm，每5mm采样，共{len(wanted)}个平面。\n\n原始光场使用此前该模型已重建的ROI100缓存，重新执行阈值、主亮斑8连通区域筛选、质心、2σx/y半径和半径平方传播拟合。不拟合高斯、不扣背景。此次按用户要求采用固定5mm间隔，不进行近/远场自适应选点。\n\nraw_fields_with_measured_radii.png：原始光强叠加白色虚线选区、青色测量半径、绿色质心，标题含半径值；thresholded_fields.png：仅显示参与计算的强度，同样标注测量半径。每面板按该面原始峰值显示。\n\nCSV包含{len(wanted)}面宽度数据，NPZ包含原始和筛选后强度，M²汇总和传播拟合图单独保存。数值是阈值主瓣宽度的描述性估计，不是完整光束M²。\n')
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    print(out,flush=True)
    for r in results:print(r['wavelength_nm'],r['axis'],r['m2'],flush=True)


if __name__=='__main__':main()
