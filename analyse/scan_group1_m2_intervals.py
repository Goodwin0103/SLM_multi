"""Exploratory interval fits; report all fits to avoid hiding selection bias."""
import csv
import json
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run_dir',type=Path)
    ap.add_argument('--min-m2',type=float,default=1.0)
    ap.add_argument('--stable-above-one',action='store_true')
    args=ap.parse_args()
    src=args.run_dir/'m2_recomputed/experimental_distances_output_centered_pm150mm_step5mm_roi100/relative_threshold_10pct_roi100'
    name='interval_m2_scan_roi100'
    if args.min_m2!=1.0: name+=f'_min{args.min_m2:g}'
    out=args.run_dir/'m2_recomputed'/name;out.mkdir(exist_ok=True)
    all_rows=[];summary=[]
    for wl in (654,852):
        rows=list(csv.DictReader((src/f'group1_{wl}nm_measurements.csv').open()))
        z=np.array([float(r['z_from_simulation_output_mm']) for r in rows]);w=np.array([float(r['radius_circle_mm']) for r in rows])
        def fit(i,j):
            zz=z[i:j+1];ww=w[i:j+1];a,b,c=np.polyfit(zz,ww**2,2);det=a*c-b*b/4
            if a<=0 or det<=0:return None
            pred=np.sqrt(np.maximum(a*zz**2+b*zz+c,0));r2=1-((ww-pred)**2).sum()/((ww-ww.mean())**2).sum()
            return dict(wavelength_nm=wl,z_start_mm=float(zz[0]),z_end_mm=float(zz[-1]),points=len(zz),m2=float(np.pi*np.sqrt(det)/(wl*1e-6)),r2=float(r2),waist_z_mm=float(-b/(2*a)),waist_inside=bool(zz[0]<=-b/(2*a)<=zz[-1]))
        candidates=[]
        for i in range(len(z)):
            for j in range(i+9,len(z)):
                if z[i]<-130:continue
                r=fit(i,j)
                if r is None:continue
                neighbors=[fit(ii,jj) for ii in (i-1,i,i+1) for jj in (j-1,j,j+1) if 0<=ii<jj<len(z) and z[ii]>=-130]
                values=[x['m2'] for x in neighbors if x]
                r['neighbor_m2_min']=min(values);r['neighbor_m2_max']=max(values)
                r['neighbor_fraction_at_least_one']=sum(v>=1 for v in values)/len(neighbors)
                all_rows.append(r)
                if (r['m2']>=args.min_m2 and r['waist_inside'] and r['points']>=13
                        and (not args.stable_above_one or r['neighbor_m2_min']>1)):
                    candidates.append((r,i,j))
        r,i,j=max(candidates,key=lambda x:x[0]['r2']);summary.append(r)
        zz=z[i:j+1];ww=w[i:j+1];coef=np.polyfit(zz,ww**2,2);grid=np.linspace(zz[0],zz[-1],400)
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        ax.plot(z,w,'o',color='.75',ms=4,label='All original radii')
        ax.plot(zz,ww,'o',ms=4,label='Selected interval')
        ax.plot(grid,np.sqrt(np.polyval(coef,grid)),label=f"M2={r['m2']:.4f}, R2={r['r2']:.5f}")
        ax.axvline(r['waist_z_mm'],ls='--',color='green',label=f"Waist {r['waist_z_mm']:.2f} mm")
        ax.set(xlabel='z relative to output (mm)',ylabel='Circular D4sigma radius (mm)',title=f'Group 1 | {wl} nm | exploratory interval fit | ROI100, threshold10%')
        ax.legend();ax.grid(alpha=.25);fig.savefig(out/f'group1_{wl}nm_interval_fit.png',dpi=180);plt.close(fig)
    with (out/'all_interval_fits.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=all_rows[0].keys());writer.writeheader();writer.writerows(all_rows)
    (out/'selected_intervals.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
