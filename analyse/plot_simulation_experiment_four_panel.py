"""Compare saved simulated intensity with experimental montage and measured radii.

Only old annotation pixels are interpolated for display; radius fits use supplied CSV.
"""
from __future__ import annotations
import argparse,csv,json,shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from analyse.fit_direct_field_m2 import propagation


def runs(mask):
    change=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(change==1),np.flatnonzero(change==-1)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('experiment_folder',type=Path);ap.add_argument('--simulation-folder',type=Path);args=ap.parse_args()
    exp_source=args.experiment_folder;parent=exp_source.parent
    sim=args.simulation_folder or parent/'mode1_654nm_plot_pm100mm_20261106_152816'
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).strftime('%Y%m%d_%H%M%S')
    out=parent/f'simulation_experiment_four_panel_measured_{stamp}';out.mkdir(exist_ok=False)
    crops=out/'experimental_display_crops';crops.mkdir()
    source=exp_source/'image.png';image=np.asarray(Image.open(source).convert('RGB'))
    h,w=image.shape[:2];limit=int(w*.91)
    bands=[(y0,y1) for y0,y1 in runs(np.mean(np.any(image[:,:limit]<240,axis=2),axis=1)>.4) if y1-y0>100]
    rectangles=[]
    for y0,y1 in bands:
        for x0,x1 in runs(np.mean(np.any(image[y0:y1,:limit]<240,axis=2),axis=0)>.9):
            if x1-x0>100:rectangles.append((int(x0),int(y0),int(x1),int(y1)))
    exp=list(csv.DictReader((exp_source/'experimental_circular_radius_measurements.csv').open()))
    assert len(rectangles)==len(exp)==22
    cleaned=[];audit=[]
    for i,(rect,row) in enumerate(zip(rectangles,exp)):
        x0,y0,x1,y1=rect;raw=image[y0:y1,x0:x1].copy();v=raw.astype(float)
        # Inferno intensity has red >= green/blue; cyan/green marks are distinct.
        cyan=(v[:,:,1]>v[:,:,0]+18)&(v[:,:,2]>v[:,:,0]+18)&(v[:,:,1]>45)&(v[:,:,2]>45)
        green=(v[:,:,1]>1.35*v[:,:,0])&(v[:,:,1]>1.35*v[:,:,2])&(v[:,:,1]>65)
        mask=(cyan|green).astype(np.uint8)*255
        mask=cv2.dilate(mask,np.ones((3,3),np.uint8),iterations=1)
        clean=cv2.inpaint(raw,mask,3,cv2.INPAINT_TELEA)
        assert np.array_equal(clean[mask==0],raw[mask==0])
        Image.fromarray(raw).save(crops/f'z_{i+1:03d}_source_crop.png')
        Image.fromarray(clean).save(crops/f'z_{i+1:03d}_display_background.png')
        Image.fromarray(mask).save(crops/f'z_{i+1:03d}_annotation_mask.png')
        cleaned.append(clean)
        audit.append(dict(image=row['image'],crop_bbox_xyxy=rect,annotation_pixels_interpolated=int((mask>0).sum()),changed_fraction=float((mask>0).mean())))
    ez=np.array([float(r['z_mm']) for r in exp]);er=np.array([float(r['radius_mm']) for r in exp]);efit=propagation(ez,er,654)
    if (sim/'mode1_654nm_field_data_pm100mm.npz').exists():
        sd=np.load(sim/'mode1_654nm_field_data_pm100mm.npz');sz=sd['z_mm'];dx=float(sd['pixel_size_mm'])
        sr=list(csv.DictReader((sim/'mode1_654nm_field_measurements_pm100mm.csv').open()))
        sf=next(f for f in json.loads((sim/'plot_metadata.json').read_text())['fits'] if f['axis']=='circle')
    else:
        loaded=np.load(sim/'mode1_654nm_roi100_fields.npz')
        sd=dict(raw_intensity=loaded['raw'],z_mm=loaded['z_mm'],pixel_size_mm=loaded['pixel_size_mm'])
        sz=sd['z_mm'];dx=float(sd['pixel_size_mm'])
        sr=list(csv.DictReader((sim/'mode1_654nm_measurements.csv').open()))
        sf=next(f for f in json.loads((sim/'summary.json').read_text())['results'] if f['axis']=='circle' and f['wavelength_nm']==654)
    def field(ax,kind,i):
        if kind=='sim':
            raw=sd['raw_intensity'][i];row=sr[i];half=.625
            ax.imshow(raw,cmap='inferno',vmin=0,vmax=raw.max(),extent=[-half,half,half,-half])
            cx=(float(row['centroid_x_px'])+.5)*dx-half;cy=(float(row['centroid_y_px'])+.5)*dx-half
            radius=float(row['radius_circle_mm']);z=sz[i]
        else:
            row=exp[i];half=.33
            ax.imshow(cleaned[i],extent=[-half,half,half,-half])
            cx=(float(row['centroid_x_roi_px'])+.5)*.0022-half;cy=(float(row['centroid_y_roi_px'])+.5)*.0022-half
            radius=float(row['radius_mm']);z=ez[i]
        ax.add_patch(Circle((cx,cy),radius,fill=False,color='cyan',lw=1.1))
        ax.plot(cx,cy,'+',color='lime',ms=3)
        ax.set_xlim(-half,half);ax.set_ylim(half,-half);ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(f'z={z:+g} mm | r={radius*1000:.0f} µm',fontsize=8)
    def curve(ax,kind):
        if kind=='sim':z=sz;r=np.array([float(r['radius_circle_mm']) for r in sr]);fit=sf;xlabel='z relative to simulation output (mm)'
        else:z=ez;r=er;fit=efit;xlabel='Experimental stage z (mm)'
        grid=np.linspace(z.min(),z.max(),600);coeff=[float(fit[f'quadratic_{key}']) for key in ('a','b','c')]
        ax.plot(z,r,'o',ms=4.5,color='#2477ad',label='Measured radius')
        ax.plot(grid,np.sqrt(np.maximum(np.polyval(coeff,grid-float(fit['z_origin_mm'])),0)),color='#e88a26',lw=1.8,label=f"M²* = {float(fit['m2']):.3f}")
        ax.set(xlabel=xlabel,ylabel='Beam radius (mm)',xlim=(z.min(),z.max()));ax.grid(alpha=.22);ax.legend(fontsize=10)
    # Publication-size compact four panels; six representative actual fields each.
    fig=plt.figure(figsize=(16,11))
    gs=fig.add_gridspec(2,2,left=.06,right=.98,bottom=.07,top=.92,wspace=.19,hspace=.22,height_ratios=[1.1,1])
    for slot,kind,indices,title in [(gs[0,0],'sim',[int(np.flatnonzero(sz==v)[0]) for v in (-100,-60,-20,0,50,100)],'(a) Simulation'),(gs[0,1],'exp',[0,4,8,12,16,21],'(b) Experiment')]:
        sub=slot.subgridspec(2,3,hspace=.22,wspace=.04)
        for j,i in enumerate(indices):field(fig.add_subplot(sub[j//3,j%3]),kind,i)
        box=slot.get_position(fig);fig.text(box.x0,box.y1+.025,title,fontsize=14,fontweight='bold')
    for slot,kind,title in [(gs[1,0],'sim','(c) Simulation: radius propagation'),(gs[1,1],'exp','(d) Experiment: radius propagation')]:
        ax=fig.add_subplot(slot);curve(ax,kind);ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=12)
    fig.suptitle('Mode 1 | 654 nm | Simulation and experiment',fontsize=18,y=.985)
    fig.savefig(out/'simulation_experiment_four_panel.png',dpi=300)
    fig.savefig(out/'simulation_experiment_four_panel.pdf')
    plt.close(fig)
    # Full experimental montage, all 22 planes, with circle markers.
    fig,axes=plt.subplots(4,6,figsize=(18,12),layout='constrained')
    for i,ax in enumerate(axes.flat):
        if i<len(exp):field(ax,'exp',i)
        else:ax.set_visible(False)
    fig.suptitle('Experimental fields | 654 nm | circular radius markers\nCyan: measured radius; green: fitted center',fontsize=15)
    fig.savefig(out/'experiment_all22_fields_with_circles.png',dpi=220);plt.close(fig)
    # Full four-panel version: all measured simulation and experimental fields.
    fig=plt.figure(figsize=(22,22))
    grid=fig.add_gridspec(2,2,left=.035,right=.985,bottom=.045,top=.95,wspace=.12,hspace=.14,height_ratios=[2.1,1])
    for slot,kind,count,cols,title in [(grid[0,0],'sim',41,6,'(a) Simulation: all 41 fields'),(grid[0,1],'exp',22,4,'(b) Experiment: all 22 fields')]:
        rows=int(np.ceil(count/cols));sub=slot.subgridspec(rows,cols,hspace=.25,wspace=.07)
        for i in range(rows*cols):
            ax=fig.add_subplot(sub[i//cols,i%cols])
            if i<count:field(ax,kind,i)
            else:ax.set_visible(False)
        box=slot.get_position(fig);fig.text(box.x0,box.y1+.015,title,fontsize=15,fontweight='bold')
    for slot,kind,title in [(grid[1,0],'sim','(c) Simulation: radius propagation'),(grid[1,1],'exp','(d) Experiment: radius propagation')]:
        ax=fig.add_subplot(slot);curve(ax,kind);ax.set_title(title,loc='left',fontsize=14,fontweight='bold')
    fig.suptitle('Mode 1 | 654 nm | Simulation and experiment',fontsize=20,y=.985)
    fig.savefig(out/'simulation_experiment_four_panel_all_planes.png',dpi=220)
    fig.savefig(out/'simulation_experiment_four_panel_all_planes.pdf');plt.close(fig)
    shutil.copy2(source,out/'experimental_montage_source.png')
    shutil.copy2(exp_source/'experimental_circular_radius_measurements.csv',out/'experimental_circular_radius_measurements.csv')
    (out/'summary.json').write_text(json.dumps(dict(experimental_image_source=str(source),experimental_radius_assumption='User instructed equal transverse radii; circle radius equals supplied measured radius',experimental_fit=efit,simulation_fit=sf,simulation_source=str(sim),annotation_processing='Only detected cyan/green old annotation pixels plus 1px margin are interpolated using OpenCV Telea for visualization; all other montage pixels unchanged; original crops and masks preserved. No pixel-derived measurement or fit uses these display crops.',crop_audit=audit),indent=2))
    (out/'README.md').write_text('四联图已使用用户提供的真实实验拼图，不再使用空白圆示意。simulation_experiment_four_panel.png/pdf为紧凑版（每侧6个代表截面）；all_planes版含全部41个仿真截面和22个实验截面。experiment_all22_fields_with_circles.png单独保存22面实验图。\n\n实验按用户要求wx=wy，圆半径等于提供的测量值；去掉方向标题，全部使用圆圈。实验M²*由提供的22点数据拟合；仿真M²*及来源见summary.json，图中显示对应数值。两者z坐标各自独立，不作未经校准的对齐。宽度测量方法不同，均作描述性对照。\n\n实验图来自已经叠加水平线的拼图：仅对旧青色线和绿色中心标记像素及1px边缘进行局部插值以移除旧标注，圆圈由CSV的实际半径和质心重新绘制。其余像素保持不变，不生成或重建整个光斑。插值图仅供展示，不用于计算强度、半径或M²。原始拼图、各面原始裁剪、标注掩膜和展示背景均保存，可审计。\n')
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    print(out,flush=True)
    print('Experiment M2',efit['m2'],'simulation M2',sf['m2'],flush=True)
    print('Annotation mask fractions',[round(r['changed_fraction'],4) for r in audit],flush=True)


if __name__=='__main__':main()
