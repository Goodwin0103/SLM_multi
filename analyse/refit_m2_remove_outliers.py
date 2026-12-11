"""Auditable one-pass robust residual rejection for thresholded-width M2 fits."""
import argparse
import csv
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import shutil
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from analyse.fit_direct_field_m2 import propagation


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def robust_flags(z,radius):
    center=float(z.mean());scale=max(float(np.ptp(z))/2,1.)
    x=(z-center)/scale;y=radius**2
    design=np.column_stack([x*x,x,np.ones_like(x)])
    coef=np.linalg.lstsq(design,y,rcond=None)[0]
    residual=y-design@coef
    mad=1.4826*np.median(np.abs(residual-np.median(residual)))
    floor=max(float(np.ptp(y))*1e-6,1e-12)
    fscale=max(float(mad),floor)
    # Fixed two scale updates, then a single rejection pass (no repeated clipping).
    for _ in range(2):
        fit=least_squares(lambda p:design@p-y,coef,loss='soft_l1',f_scale=fscale,gtol=1e-12,ftol=1e-12,xtol=1e-12,max_nfev=2000)
        coef=fit.x;residual=y-design@coef
        median=float(np.median(residual))
        fscale=max(float(1.4826*np.median(np.abs(residual-median))),floor)
    scores=np.abs(residual-median)/fscale
    return scores>3.5,scores,residual,dict(coefficients_normalized_z=coef.tolist(),z_center_mm=center,z_scale_mm=scale,residual_median_mm2=median,residual_robust_sigma_mm2=fscale,cutoff_sigma=3.5)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);args=ap.parse_args()
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y%m%d_%H%M%S')
    out=args.source.parent/f'{args.source.name}_outlier_refit_{stamp}';out.mkdir(exist_ok=False)
    summaries=[];audit=[];metadata=[]
    for nm in (654,852):
        filename=f'mode1_{nm}nm_measurements.csv'
        rows=list(csv.DictReader((args.source/filename).open()))
        z=np.array([float(r['z_mm']) for r in rows])
        rad={a:np.array([float(r[f'radius_{a}_mm']) for r in rows]) for a in ('x','y','circle')}
        fx,sx,ex,mx=robust_flags(z,rad['x']);fy,sy,ey,my=robust_flags(z,rad['y'])
        excluded=fx|fy;keep=~excluded
        if keep.sum()<10:raise RuntimeError('Too few retained points')
        metadata.append(dict(wavelength_nm=nm,x=mx,y=my,excluded_z_mm=z[excluded].tolist(),retained_points=int(keep.sum()),exclusion_fraction=float(excluded.mean())))
        for i,r in enumerate(rows):
            audit.append(dict(wavelength_nm=nm,**r,excluded=bool(excluded[i]),reason='; '.join(a for a,f in (('x residual > 3.5 robust sigma',fx),('y residual > 3.5 robust sigma',fy)) if f[i]),x_robust_residual_score=float(sx[i]),y_robust_residual_score=float(sy[i]),x_radius_squared_residual_mm2=float(ex[i]),y_radius_squared_residual_mm2=float(ey[i])))
        fig,axes=plt.subplots(3,1,figsize=(10,13),layout='constrained')
        grid=np.linspace(z.min(),z.max(),500)
        for ax,axis in zip(axes,('x','y','circle')):
            before=propagation(z,rad[axis],nm);after=propagation(z[keep],rad[axis][keep],nm)
            summaries.append(dict(wavelength_nm=nm,axis=axis,original_points=len(z),retained_points=int(keep.sum()),excluded_points=int(excluded.sum()),m2_before=before['m2'],**after))
            ax.plot(z[keep],rad[axis][keep],'o',ms=4,label=f'Retained: {keep.sum()} planes')
            if excluded.any():ax.plot(z[excluded],rad[axis][excluded],'x',color='red',ms=7,label=f'Excluded by x/y residual union: {excluded.sum()}')
            for f,color,style,title in ((before,'.6','--','All points'),(after,'tab:orange','-','After rejection')):
                pred=np.sqrt(np.maximum(np.polyval([f['quadratic_a'],f['quadratic_b'],f['quadratic_c']],grid-f['z_origin_mm']),0))
                m2='undefined' if f['m2'] is None else f"{f['m2']:.4f}"
                ax.plot(grid,pred,style,color=color,label=f"{title}: M2={m2}; R2(w2)={f['r_squared_radius_squared']:.4f}")
            ax.set(xlabel='z relative to output (mm)',ylabel=f'{axis}: 2 sigma radius (mm)');ax.legend(fontsize=8);ax.grid(alpha=.25)
        fig.suptitle(f'Mode1 | {nm} nm | ROI100 | threshold 3% | 5 mm original sampling\nOne-pass 3.5 MAD-scaled robust residual rejection; same retained planes for x/y/circle')
        fig.savefig(out/f'mode1_{nm}nm_outlier_refit.png',dpi=160);plt.close(fig)
        data=np.load(args.source/f'mode1_{nm}nm_roi100_fields.npz')
        # Display every excluded field to check whether residual flags reflect actual segmentation problems.
        if excluded.any():
            indices=np.flatnonzero(excluded);panel_rows=int(np.ceil(len(indices)/4))
            fig,axes=plt.subplots(panel_rows,4,figsize=(14,panel_rows*3.5),layout='constrained',squeeze=False)
            dx=float(data['pixel_size_mm']);coords=(np.arange(100)+.5)*dx
            for ax,i in zip(axes.flat,indices):
                raw=data['raw'][i];used=data['thresholded'][i];r=rows[i]
                ax.imshow(raw,cmap='inferno',vmin=0,vmax=raw.max(),extent=[0,100*dx,100*dx,0])
                ax.contour(coords,coords,(used>0).astype(float),levels=[.5],colors='white',linewidths=.6)
                cx=(float(r['centroid_x_px'])+.5)*dx;cy=(float(r['centroid_y_px'])+.5)*dx
                ax.add_patch(Ellipse((cx,cy),2*rad['x'][i],2*rad['y'][i],fill=False,color='cyan',lw=1));ax.plot(cx,cy,'+',color='lime')
                ax.set_title(f'z={z[i]:g} mm | score x={sx[i]:.1f}, y={sy[i]:.1f}',fontsize=8)
            for ax in list(axes.flat)[len(indices):]:ax.set_visible(False)
            fig.suptitle(f'{nm} nm | excluded planes for visual inspection (model residual flag, not confirmed bad measurements)')
            fig.savefig(out/f'mode1_{nm}nm_excluded_fields.png',dpi=150);plt.close(fig)
        write_csv(out/f'mode1_{nm}nm_retained_measurements.csv',[r for i,r in enumerate(rows) if keep[i]])
        shutil.copy2(args.source/filename,out/filename)
    write_csv(out/'m2_summary.csv',summaries);write_csv(out/'point_audit.csv',audit)
    write_csv(out/'excluded_points.csv',[r for r in audit if r['excluded']])
    (out/'summary.json').write_text(json.dumps(dict(source=str(args.source),rule='Soft-L1 quadratic fit to radius squared for x/y; 2 MAD scale updates; one-pass rejection if centered residual exceeds 3.5*1.4826*MAD; union across axes; final ordinary quadratic fit on identical retained planes',m2_constraint=None,method_note='Residual flags indicate disagreement with quadratic model; not proof of measurement error. Threshold-dependent main-lobe widths may violate this model.',selection=metadata,results=summaries),indent=2))
    (out/'README.md').write_text('3%阈值、ROI100、原始5mm采样的异常点重拟合。\n\n固定规则：对x/y半径平方做soft-L1稳健二次拟合，两次MAD尺度更新；残差相对其中位数超过3.5×1.4826×MAD时标记。只筛选一次，不反复删除。x或y任一轴标记的z均排除，x/y/圆等效使用同一组保留平面，最后做普通最小二乘传播拟合。没有按M²接近1、R²最大或局部区间选点。\n\npoint_audit.csv记录全部点的残差分数和原因；excluded_points.csv列出排除点；excluded_fields.png展示排除点原始强度、选区、半径。拟合图红叉表示排除点，灰虚线为原始61点拟合。\n\n这些只是偏离二次模型的点，可能是分割问题，也可能是真实的非高斯主瓣变化，不能仅凭残差认定为坏数据；结果仍是阈值主瓣宽度估计，非完整光束M²。\n')
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    print(out)
    print(json.dumps(metadata,indent=2))
    for r in summaries:print(r['wavelength_nm'],r['axis'],r['m2_before'],r['m2'],r['retained_points'],r['r_squared_radius_squared'])


if __name__=='__main__':main()
