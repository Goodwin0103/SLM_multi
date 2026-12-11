"""Five fields per side; experimental fitted-waist coordinate translated to zero."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json,shutil
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def main():
    base=Path('/home/sychen/code/SLM_multi/results/0deployment/2wl_654.0nm_sp198.0nm_base0_ls285_out_500_zp130mm_z44.8mm_zin0.0mm_pr0.5_c15_20260814_163840/m2_recomputed')
    source=base/'simulation_experiment_four_panel_measured_20261106_154619'
    metadata=json.loads((source/'summary.json').read_text())
    sim=Path(metadata['simulation_source'])
    exp=list(csv.DictReader((source/'experimental_circular_radius_measurements.csv').open()))
    data=np.load(sim/'mode1_654nm_roi100_fields.npz')
    rows=list(csv.DictReader((sim/'mode1_654nm_measurements.csv').open()))
    sf=metadata['simulation_fit'];ef=metadata['experimental_fit']
    ez=np.array([float(r['z_mm']) for r in exp]);er=np.array([float(r['radius_mm']) for r in exp])
    sz=data['z_mm'];sr=np.array([float(r['radius_circle_mm']) for r in rows]);dx=float(data['pixel_size_mm'])
    shift=float(ef['waist_z_mm']);ez_shifted=ez-shift
    sim_z=[-100,-50,0,50,100];exp_z=[20,50,80,100,125]
    si=[int(np.flatnonzero(sz==v)[0]) for v in sim_z];ei=[int(np.flatnonzero(ez==v)[0]) for v in exp_z]
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y%m%d_%H%M%S')
    out=base/f'simulation_experiment_5fields_exp_waist0_{stamp}';out.mkdir(exist_ok=False)
    fig=plt.figure(figsize=(18,8.8))
    grid=fig.add_gridspec(2,2,left=.06,right=.985,bottom=.09,top=.90,wspace=.17,hspace=.26,height_ratios=[.8,1.65])
    for slot,kind,selected,title in [(grid[0,0],'sim',si,'(a) Simulation'),(grid[0,1],'exp',ei,'(b) Experiment')]:
        sub=slot.subgridspec(1,5,wspace=.06)
        for j,i in enumerate(selected):
            ax=fig.add_subplot(sub[0,j])
            if kind=='sim':
                raw=data['raw'][i];r=rows[i];half=.625
                ax.imshow(raw,cmap='inferno',vmin=0,vmax=raw.max(),extent=[-half,half,half,-half])
                x=(float(r['centroid_x_px'])+.5)*dx-half;y=(float(r['centroid_y_px'])+.5)*dx-half
                radius=sr[i];z=float(sz[i])
            else:
                raw=np.asarray(Image.open(source/'experimental_display_crops'/f'z_{i+1:03d}_display_background.png'))
                r=exp[i];half=.33
                ax.imshow(raw,extent=[-half,half,half,-half])
                x=(float(r['centroid_x_roi_px'])+.5)*.0022-half;y=(float(r['centroid_y_roi_px'])+.5)*.0022-half
                radius=er[i];z=float(ez_shifted[i])
            ax.add_patch(Circle((x,y),radius,fill=False,color='cyan',lw=1.05));ax.plot(x,y,'+',color='lime',ms=3)
            ax.set_xlim(-half,half);ax.set_ylim(half,-half);ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
            zlabel=f'{z:+.1f}' if kind=='exp' else f'{z:+g}'
            ax.set_title(f'z={zlabel} mm\nr={radius*1000:.0f} µm',fontsize=8)
        box=slot.get_position(fig);fig.text(box.x0,box.y1+.045,title,fontsize=14,fontweight='bold')
    for slot,z,r,fit,offset,title,xlabel in [(grid[1,0],sz,sr,sf,0.,'(c) Simulation: radius propagation','z relative to simulation output (mm)'),(grid[1,1],ez_shifted,er,ef,shift,'(d) Experiment: radius propagation','z relative to fitted experimental waist (mm)')]:
        ax=fig.add_subplot(slot)
        g=np.linspace(z.min(),z.max(),800)
        if kind=='exp':pass
        # Coefficients remain in original coordinate; offset maps display z back to stage z.
        coeff=[float(fit[f'quadratic_{key}']) for key in ('a','b','c')]
        curve=np.sqrt(np.maximum(np.polyval(coeff,g+offset-float(fit['z_origin_mm'])),0))
        ax.plot(z,r,'o',ms=4.7,color='#2477ad',label='Measured radius')
        ax.plot(g,curve,lw=1.8,color='#e88a26',label=f"M²* = {float(fit['m2']):.3f}")
        ax.set(xlabel=xlabel,ylabel='Beam radius (mm)',xlim=(z.min(),z.max()))
        ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=12)
        ax.grid(alpha=.23);ax.legend(fontsize=11)
    fig.suptitle('Mode 1 | 654 nm | Simulation and experiment',fontsize=18,y=.985)
    fig.savefig(out/'simulation_experiment_5fields_waist0.png',dpi=300)
    fig.savefig(out/'simulation_experiment_5fields_waist0.pdf')
    plt.close(fig)
    with (out/'experimental_shifted_measurements.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['image','original_stage_z_mm','z_relative_to_fitted_waist_mm','radius_mm'])
        for i,r in enumerate(exp):w.writerow([r['image'],ez[i],ez_shifted[i],er[i]])
    metadata.update(plot_source=str(source),experimental_coordinate_shift_mm=shift,experimental_zero_definition='Minimum of fitted propagation curve, not the lowest measured sample',selected_simulation_z_mm=sim_z,selected_experiment_stage_z_mm=exp_z,selected_experiment_shifted_z_mm=ez_shifted[ei].tolist(),fit_recomputed=False,simulation_threshold_fraction=.02,simulation_fit_points=41)
    (out/'summary.json').write_text(json.dumps(metadata,indent=2))
    (out/'README.md').write_text(f'沿用最近2%阈值、−100至100mm内41点重新拟合的仿真结果，M²圆等效={float(sf["m2"]):.6f}；实验假设wx=wy，M²={float(ef["m2"]):.6f}。本次只修改绘图，不重新拟合。\n\n每侧显示5个光场。仿真z：{sim_z}mm。实验原始z：{exp_z}mm；实验所有横坐标减去拟合曲线束腰{shift:.9f}mm，使拟合曲线谷底位于0，不改变任何半径和M²。最低实测半径点的原始z为{ez[np.argmin(er)]:g}mm，与拟合谷底不是同一位置。\n\n实验光场沿用上次从实测拼图裁剪、仅移除旧标记的展示图；插值只用于旧标记遮挡区域的显示，未用于拟合。仿真和实验光场视场尺寸不同，圆圈各自按真实物理半径缩放。\n')
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    print(out)
    print('Experimental shift:',shift,'mm; selected shifted positions:',ez_shifted[ei])
    # Check translated minimum analytically: derivative at new z=0 is zero.
    aa,bb=[float(ef[f'quadratic_{k}']) for k in ('a','b')]
    assert abs(2*aa*(shift-float(ef['z_origin_mm']))+bb)<1e-12


if __name__=='__main__':main()
