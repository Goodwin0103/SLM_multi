"""Fit propagation of raw-intensity second-moment radii; no Gaussian profile fit."""
from __future__ import annotations
import argparse
import csv
import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def propagation(z, radius, wavelength_nm):
    origin = float(z.mean())
    a, b, c = np.polyfit(z-origin, radius**2, 2)
    determinant = a*c-b*b/4
    predicted2 = np.polyval([a,b,c],z-origin)
    predicted = np.sqrt(np.maximum(predicted2,0))
    def r_squared(actual, fitted):
        total = float(np.sum((actual-actual.mean())**2))
        return float(1-np.sum((actual-fitted)**2)/total) if total else None
    valid = bool(a>0 and determinant>0)
    return dict(valid_positive_propagation=valid,
        m2=float(np.pi*np.sqrt(determinant)/(wavelength_nm*1e-6)) if valid else None,
        waist_z_mm=float(origin-b/(2*a)) if valid else None,
        waist_radius_mm=float(np.sqrt(determinant/a)) if valid else None,
        divergence_mrad=float(np.sqrt(a)*1000) if valid else None,
        r_squared_radius=r_squared(radius,predicted),
        r_squared_radius_squared=r_squared(radius**2,predicted2),
        quadratic_a=float(a),quadratic_b=float(b),quadratic_c=float(c),z_origin_mm=origin,
        min_predicted_radius_squared_mm2=float(predicted2.min()))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('run_dir',type=Path)
    args=ap.parse_args()
    parent=args.run_dir/'m2_recomputed/interval_m2_scan_roi100'
    source=parent/'direct_field_second_moments_no_fit'
    out=parent/'direct_field_second_moments_m2_fit'
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    for nm in (654,852):
        filename=f'group1_{nm}nm_measurements.csv'
        rows=list(csv.DictReader((source/filename).open()))
        shutil.copy2(source/filename,out/filename)
        for suffix in ('raw_fields.png','raw_roi100.npz'):
            shutil.copy2(source/f'group1_{nm}nm_{suffix}',out/f'group1_{nm}nm_{suffix}')
        for window in ('roi100','roi200','full_canvas'):
            selected=sorted((r for r in rows if r['window']==window),key=lambda r:float(r['z_mm']))
            z=np.array([float(r['z_mm']) for r in selected])
            fig,axes=plt.subplots(3,1,figsize=(9,12),layout='constrained')
            for ax,axis in zip(axes,('x','y','circle')):
                radius=np.array([float(r[f'radius_{axis}_mm']) for r in selected])
                fit=propagation(z,radius,nm)
                results.append(dict(wavelength_nm=nm,window=window,axis=axis,
                    z_start_mm=float(z.min()),z_end_mm=float(z.max()),points=len(z),**fit))
                ax.plot(z,radius,'o',ms=4,label='Raw intensity: 2 sigma radius')
                grid=np.linspace(z.min(),z.max(),500)
                r2=np.polyval([fit['quadratic_a'],fit['quadratic_b'],fit['quadratic_c']],grid-fit['z_origin_mm'])
                positive=r2>=0
                label=(f"M2{' (circular descriptive)' if axis=='circle' else ''}={fit['m2']:.4f}" if fit['m2'] is not None else 'Invalid propagation fit: no physical M2')
                ax.plot(grid,np.where(positive,np.sqrt(np.maximum(r2,0)),np.nan),label=f"{label}; R2(radius)={fit['r_squared_radius']:.5f}")
                if fit['waist_z_mm'] is not None:
                    ax.axvline(fit['waist_z_mm'],ls='--',color='green',alpha=.7,label=f"Fitted waist z={fit['waist_z_mm']:.2f} mm")
                ax.set(xlabel='z relative to output (mm)',ylabel=f'{axis} radius (mm)')
                ax.grid(alpha=.25);ax.legend(fontsize=8)
            fig.suptitle(f'Group 1 | {nm} nm | {window} | full scan propagation fit\nRaw second moments; no Gaussian profile fit, no threshold or background subtraction')
            fig.savefig(out/f'group1_{nm}nm_{window}_m2_fit.png',dpi=170)
            plt.close(fig)
    with (out/'m2_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0].keys());writer.writeheader();writer.writerows(results)
    metadata=dict(method='Unweighted quadratic fit to raw second-moment radius squared versus z over the entire saved scan',radius_definition='w_x=2 sigma_x; w_y=2 sigma_y; circular=sqrt((w_x^2+w_y^2)/2)',formula='w^2=a*(z-origin)^2+b*(z-origin)+c; M2=pi*sqrt(a*c-b*b/4)/lambda; all distances in mm',gaussian_profile_fit=False,intensity_threshold=None,background_subtraction=None,interval_selection=None,m2_lower_bound=None,source=str(source),source_metadata=json.loads((source/'summary.json').read_text()),results=results)
    (out/'summary.json').write_text(json.dumps(metadata,indent=2))
    (out/'README.md').write_text('''# 原始光强二阶矩半径的 M² 传播拟合

使用上一轮直接选取的原始光场及半径，不拟合光斑为高斯、不扣背景、不设强度阈值。唯一拟合是全扫描区间 −150 至 +150 mm（61点）的半径平方对z的二次拟合，用于计算M²；没有选取局部区间或强制M²≥1。

wx=2σx，wy=2σy；w²=a(z−origin)²+b(z−origin)+c；M²=π√(ac−b²/4)/λ。各量使用mm。圆等效半径为 sqrt((wx²+wy²)/2)，其M²仅作描述；主要报告x/y方向的M²。

每个波长分别保存ROI100、ROI200、完整画布的传播拟合图，CSV/JSON包含系数、束腰位置、束腰半径、发散角及半径和半径平方两种R²。原始强度NPZ、光场图、测量CSV已复制到本目录。

ROI100和ROI200都是随原先中心移动的有限测量窗口，能量进出会改变二阶矩，所得M²为窗口内的估计。完整画布还包含泄漏光、其他位置光斑，且有限FFT画布存在边界效应，不能将其M²直接解释为目标光斑M²。请结合不同窗口的结果判断，不以高R²单独证明测量可靠。

复现：`python -m analyse.fit_direct_field_m2 <run_dir>`。
''')
    print(json.dumps([r for r in results if r['window']=='roi100'],indent=2))
    print(out)


if __name__=='__main__':
    main()
