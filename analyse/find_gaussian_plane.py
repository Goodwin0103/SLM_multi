"""Search raw Group 1 target intensity for Gaussian-like propagation planes."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from scipy.io import loadmat
from scipy.optimize import least_squares
from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_model import D2NNModelMultiWL, complex_pad
from odnn_processing import pad_field_to_layer


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('run_dir',type=Path); args=ap.parse_args()
    root=args.run_dir; out=root/'m2_recomputed/gaussian_region_search'; out.mkdir(exist_ok=True)
    ref=loadmat(next((root/'propagation_slices').glob('L2*/propagation_multiwl_mode1*.mat')))
    state=torch.load(next((root/'checkpoints').glob('*2L*.pth')),map_location='cpu',weights_only=False)
    meta=state['meta']; scalar=lambda k: float(ref[k].ravel()[0])
    dx=scalar('pixel_size'); wls=ref['wavelengths_m'].ravel().astype(np.float32)
    model=D2NNModelMultiWL(num_layers=2,layer_size=285,z_layers=scalar('z_layers'),z_prop=scalar('z_prop'),pixel_size=dx,wavelengths=wls,device=torch.device('cpu'),padding_ratio=.5,z_input_to_first=scalar('z_input_to_first'),out_size=500,padding_ratio_out=.5)
    model.load_state_dict(state['state_dict']); model.eval()
    raw,_=load_complex_modes_from_mat('data/mmf_6modes_GRIN_141_PD1.20.mat',key='modes_field')
    modes=raw[:,:,:6].transpose(2,0,1); amp=abs(modes)
    modes=((amp-amp.min())/(amp.max()-amp.min()+1e-12)*np.exp(1j*np.angle(modes))).astype(np.complex64)
    with torch.no_grad():
        field=model.pre_propagation(pad_field_to_layer(torch.from_numpy(modes[0]),285)[None,None].repeat(1,2,1,1))
        for layer in model.layers: field=layer(field)
        field=complex_pad(model._embed_to_out_canvas(field),250,250)
        field=model.propagation._propagate(field,model.propagation.kz_pad,scalar('z_prop'))[0].numpy()
    n=field.shape[-1]; fy,fx=np.meshgrid(np.fft.fftfreq(n,dx),np.fft.fftfreq(n,dx),indexing='ij')
    all_rows=[]; summaries=[]
    for wi,wl in enumerate(wls):
        nm=round(float(wl)*1e9); spectrum=np.fft.fft2(field[wi]); kz=2*np.pi*np.sqrt((1/float(wl))**2-fx*fx-fy*fy+0j)
        best=None
        # Restrict to actual free space downstream of the final mask.
        for z in np.arange(-120.,151.,5.):
            intensity=abs(np.fft.ifft2(spectrum*np.exp(1j*kz*z*.001)))**2
            bx,by=((649,350) if nm==654 else (350,350))
            search=intensity[by-100:by+101,bx-100:bx+101]
            py,px=np.unravel_index(search.argmax(),search.shape); cx=int(bx-100+px); cy=int(by-100+py)
            outer=intensity[cy-75:cy+75,cx-75:cx+75]; outer_power=outer.sum()
            for size in (40,60,100):
                h=size//2; data=intensity[cy-h:cy+h,cx-h:cx+h].copy(); peak=data.max(); data/=peak
                yy,xx=np.indices(data.shape,dtype=float)
                def gaussian(p):
                    a,x,y,sx,sy,t=p
                    u=(xx-x)*np.cos(t)+(yy-y)*np.sin(t); v=-(xx-x)*np.sin(t)+(yy-y)*np.cos(t)
                    return a*np.exp(-.5*((u/sx)**2+(v/sy)**2))
                fit=least_squares(lambda p:(gaussian(p)-data).ravel(),[1,h,h,6,6,0],bounds=([0,0,0,.5,.5,-np.pi/2],[3,size-1,size-1,size,size,np.pi/2]),max_nfev=150)
                pred=gaussian(fit.x); rel=float(np.linalg.norm(pred-data)/np.linalg.norm(data)); r2=float(1-((pred-data)**2).sum()/((data-data.mean())**2).sum())
                fraction=float(data.sum()*peak/outer_power)
                # Require a resolved spot whose Gaussian tails fit inside the ROI.
                contained=bool(min(fit.x[1],size-1-fit.x[1],fit.x[2],size-1-fit.x[2])>=3*max(fit.x[3:5]))
                row=dict(wavelength_nm=nm,z_from_output_mm=float(z),roi_size_px=size,center_x_px=cx,center_y_px=cy,r2=r2,relative_l2_error=rel,power_fraction_of_local_150px=fraction,three_sigma_inside=contained)
                all_rows.append(row)
                if fraction>=.9 and contained and (best is None or rel<best[0]): best=(rel,row,data.copy(),pred.copy(),intensity.copy(),fit.x.copy())
        if best is None: summaries.append({'wavelength_nm':nm,'status':'No candidate passed containment and local power checks'}); continue
        _,row,data,pred,intensity,params=best; summaries.append(dict(row,gaussian_parameters=params.tolist(),note='Intensity-only Gaussian likeness; does not establish Gaussian phase or M2. Power reference is local 150x150 ROI, not total field.'))
        fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
        for ax,img,title in zip(axes,[data,pred,data-pred],['Raw intensity / peak','Gaussian fit (no background)','Residual / peak']):
            im=ax.imshow(img,cmap='coolwarm' if title.startswith('Residual') else 'inferno'); ax.set_title(title); fig.colorbar(im,ax=ax,shrink=.7)
        fig.suptitle(f'Group 1 | {nm} nm | z={row["z_from_output_mm"]:g} mm | ROI {row["roi_size_px"]} px | R2={row["r2"]:.4f}')
        fig.savefig(out/f'group1_{nm}nm_best_gaussian.png',dpi=180); plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
        for size in (40,60,100):
            rr=[r for r in all_rows if r['wavelength_nm']==nm and r['roi_size_px']==size]
            ax.plot([r['z_from_output_mm'] for r in rr],[r['r2'] for r in rr],label=f'{size}x{size} px')
        ax.set(xlabel='z from output plane (mm)',ylabel='Intensity Gaussian fit R2',title=f'Group 1 | {nm} nm'); ax.legend(); ax.grid(alpha=.25)
        fig.savefig(out/f'group1_{nm}nm_gaussian_scan.png',dpi=180); plt.close(fig)
        print(json.dumps(summaries[-1]),flush=True)
    with (out/'scan.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=all_rows[0].keys());w.writeheader();w.writerows(all_rows)
    (out/'summary.json').write_text(json.dumps(summaries,indent=2))


if __name__=='__main__': main()
