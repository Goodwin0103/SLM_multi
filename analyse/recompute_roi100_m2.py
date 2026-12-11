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
from analyse.fit_direct_field_m2 import propagation


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run_dir',type=Path);args=ap.parse_args()
    parent=args.run_dir/'m2_recomputed/interval_m2_scan_roi100'
    source=parent/'direct_field_second_moments_no_fit'
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y%m%d_%H%M%S')
    out=parent/f'roi100_m2_rerun_{stamp}'
    out.mkdir(exist_ok=False)
    results=[]
    for nm in (654,852):
        raw=np.load(source/f'group1_{nm}nm_raw_roi100.npz')
        intensities=raw['intensity'];z=raw['z_mm'];dx=float(raw['pixel_size_mm'])
        assert intensities.shape==(len(z),100,100)
        yy,xx=np.indices((100,100),dtype=float)
        measurements=[]
        for plane,data in zip(z,intensities):
            power=float(data.sum())
            cx=float((data*xx).sum()/power);cy=float((data*yy).sum()/power)
            rx=2*np.sqrt((data*(xx-cx)**2).sum()/power)*dx
            ry=2*np.sqrt((data*(yy-cy)**2).sum()/power)*dx
            measurements.append(dict(z_mm=float(plane),centroid_x_px=cx,centroid_y_px=cy,radius_x_mm=float(rx),radius_y_mm=float(ry),radius_circle_mm=float(np.sqrt((rx*rx+ry*ry)/2))))
        write_csv(out/f'group1_{nm}nm_roi100_measurements.csv',measurements)
        np.savez_compressed(out/f'group1_{nm}nm_raw_roi100.npz',intensity=intensities,z_mm=z,pixel_size_mm=dx)
        fig,axes=plt.subplots(3,1,figsize=(9,12),layout='constrained')
        for ax,axis in zip(axes,('x','y','circle')):
            radius=np.array([r[f'radius_{axis}_mm'] for r in measurements])
            fit=propagation(z,radius,nm)
            assert fit['valid_positive_propagation']
            results.append(dict(wavelength_nm=nm,axis=axis,points=len(z),z_start_mm=float(z.min()),z_end_mm=float(z.max()),**fit))
            grid=np.linspace(z.min(),z.max(),500)
            curve=np.sqrt(np.maximum(np.polyval([fit['quadratic_a'],fit['quadratic_b'],fit['quadratic_c']],grid-fit['z_origin_mm']),0))
            ax.plot(z,radius,'o',ms=4,label='ROI100 raw second-moment radius')
            ax.plot(grid,curve,label=f"M2={fit['m2']:.4f}; R2(radius squared)={fit['r_squared_radius_squared']:.5f}")
            ax.set(xlabel='z relative to output (mm)',ylabel=f'{axis}: 2 sigma radius (mm)')
            ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.suptitle(f'Group 1 | {nm} nm | ROI100 only\nRaw intensity second moments + full-scan quadratic propagation fit')
        fig.savefig(out/f'group1_{nm}nm_roi100_m2_fit.png',dpi=170);plt.close(fig)
    write_csv(out/'m2_summary.csv',results)
    (out/'summary.json').write_text(json.dumps(dict(source=str(source),input='Saved raw floating point intensity ROI100 stacks; moments freshly recomputed, no reuse of measured radii',roi_px=[100,100],pixel_size_mm=dx,intensity_threshold=None,background_subtraction=None,gaussian_profile_fit=False,propagation_fit='Unweighted quadratic fit to radius squared, all 61 planes, -150 to +150 mm',caveat='Finite moving ROI estimate; includes weak light inside ROI100. Circular M2 is descriptive.',results=results),indent=2))
    (out/'README.md').write_text('本目录仅保存ROI100重新计算的结果，无其他窗口或旧方法对比图。\n\n从已保存的原始浮点光强重新计算质心和二阶矩半径，不扣背景、不设强度阈值、不做高斯光斑拟合。对−150至+150 mm共61点的半径平方做二次传播拟合，M²=π√(ac−b²/4)/λ（长度均为mm）。圆等效M²为描述值；ROI内弱光全部参与，结果为有限移动窗口内的估计。原始光强、逐面半径、拟合图、CSV和JSON均保存在本目录。\n')
    print(out)
    for r in results: print(r['wavelength_nm'],r['axis'],r['m2'])


if __name__=='__main__':main()
