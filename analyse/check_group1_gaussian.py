"""Compare radius fits and test Gaussian intensity in a fixed 100 px output ROI."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    source = args.run_dir/'m2_recomputed/experimental_distances_output_centered_pm150mm_step5mm_roi100/relative_threshold_10pct_roi100'
    out = args.run_dir/'m2_recomputed/gaussian_and_nonlinear_check'
    out.mkdir(exist_ok=True)
    mat = loadmat(next((args.run_dir/'propagation_slices').glob('L2*/propagation_multiwl_mode1*.mat')))
    results = []
    for wi, wl in enumerate((654, 852)):
        with (source/f'group1_{wl}nm_measurements.csv').open() as f:
            rows = list(csv.DictReader(f))
        z = np.array([float(r['z_from_simulation_output_mm']) for r in rows])
        w = np.array([float(r['radius_circle_mm']) for r in rows])
        def radius(p, zz):
            return np.sqrt(p[0]**2+p[1]**2*(zz-p[2])**2)
        fit = least_squares(lambda p: radius(p,z)-w,
                            [w.min(), .002, z[w.argmin()]],
                            bounds=([1e-8,1e-8,-np.inf],[np.inf,np.inf,np.inf]),
                            x_scale='jac', max_nfev=10000)
        p = fit.x
        coef = np.polyfit(z,w*w,2)
        grid = np.linspace(z.min(),z.max(),600)
        m2 = float(np.pi*p[0]*p[1]/(wl*1e-6))
        r2 = float(1-np.sum((radius(p,z)-w)**2)/np.sum((w-w.mean())**2))
        fig, ax = plt.subplots(figsize=(9,5),layout='constrained')
        ax.plot(z,w,'o',ms=4,label='Measured circular radius')
        ax.plot(grid,np.sqrt(np.maximum(np.polyval(coef,grid),0)),label='Least squares on radius squared')
        ax.plot(grid,radius(p,grid),label=f'Least squares on radius: M2={m2:.4f}, R2={r2:.4f}')
        ax.axvline(p[2],ls='--',color='green',label=f'Free waist z={p[2]:.2f} mm')
        ax.set(xlabel='z from output (mm)',ylabel='Radius (mm)',title=f'Group 1 | {wl} nm | 100x100 ROI, 10% threshold')
        ax.grid(alpha=.25); ax.legend(fontsize=8)
        fig.savefig(out/f'group1_{wl}nm_radius_fit_comparison.png',dpi=180); plt.close(fig)
        row = rows[int(np.argmin(abs(z)))]
        cx,cy = int(row['crop_center_x_px']),int(row['crop_center_y_px'])
        raw = mat['output_intensity'][wi,cy-250-50:cy-250+50,cx-250-50:cx-250+50].astype(float)
        yy,xx=np.indices(raw.shape,dtype=float)
        peak=float(raw.max()); data=raw/peak
        def gaussian(p):
            amp,x0,y0,sx,sy,angle,bg=p
            x=(xx-x0)*np.cos(angle)+(yy-y0)*np.sin(angle)
            y=-(xx-x0)*np.sin(angle)+(yy-y0)*np.cos(angle)
            return bg+amp*np.exp(-.5*((x/sx)**2+(y/sy)**2))
        py,px=np.unravel_index(np.argmax(data),data.shape)
        g=least_squares(lambda p:(gaussian(p)-data).ravel(),
                        [1,px,py,4,4,0,0],
                        bounds=([0,0,0,.3,.3,-np.pi/2,0],[2,99,99,100,100,np.pi/2,1]),
                        max_nfev=3000)
        pred=gaussian(g.x); residual=data-pred
        gr2=float(1-np.sum(residual**2)/np.sum((data-data.mean())**2))
        fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
        for ax,img,title in zip(axes,[data,pred,residual],['Original intensity / peak','Rotated Gaussian + constant','Residual / peak']):
            lim=float(abs(residual).max())
            im=ax.imshow(img,cmap='coolwarm' if 'Residual' in title else 'inferno',
                         vmin=-lim if 'Residual' in title else 0,
                         vmax=lim if 'Residual' in title else 1)
            ax.set_title(title); fig.colorbar(im,ax=ax,shrink=.7)
        fig.suptitle(f'Group 1 | {wl} nm | output plane | raw 100x100 ROI | Gaussian R2={gr2:.5f}')
        fig.savefig(out/f'group1_{wl}nm_output_gaussian.png',dpi=180); plt.close(fig)
        results.append({'wavelength_nm':wl,'radius_nonlinear_fit':{'m2':m2,'r2':r2,'waist_z_mm':float(p[2]),'waist_radius_mm':float(p[0]),'m2_at_least_one':bool(m2>=1)},'gaussian_intensity_fit':{'r2':gr2,'parameters_amplitude_x_y_sigma_x_sigma_y_angle_background':g.x.tolist(),'relative_residual_l2':float(np.linalg.norm(residual)/np.linalg.norm(data)),'scope':'Raw output-plane intensity in 100x100 ROI; Gaussian phase not tested'}})
    (out/'summary.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2)); print(out)


if __name__=='__main__':
    main()
