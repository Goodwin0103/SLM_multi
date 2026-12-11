# error_analysis_roughness.py
# ------------------------------------------------------------
# 扫描 voxel 高度粗糙度 (0-100 nm) 对已训练 D2NN 的影响
# 指标: MI (dB) / Amplitude Error / Insertion Loss (dB) / Optical Efficiency (%)
# ------------------------------------------------------------
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import savemat

from odnn_multiwl_model import D2NNModelMultiWL
from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_metrices import evaluate_multiwl_comprehensive_metrics
from odnn_processing import pad_field_to_layer


# ============================================================
# ★★★ 参数区（直接改这里）★★★
# ============================================================
CKPT_PATH = "results/6modes/1wl_1550.0nm_sp0.5nm_base0_ls110_out_110_zp120um_z40um_pr0.5_c5_mr0.20_20260724_160122/checkpoints/multiwl_3L_m6_1wl_1550nm_sp0.5nm.pth"
MAT_FILE  = "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"
OUT_DIR   = "results_roughness_analysis/3L"

# ---- 粗糙度扫描 ----
ROUGH_MAX_NM = 200.0     # 最大粗糙度 (nm)
N_LEVELS     = 30        # 0..ROUGH_MAX_NM 的点数 (含端点)
N_TRIALS     = 15        # 每个粗糙度水平的 Monte-Carlo 次数

# ---- 相位调制器物理模型 ----
# reflection  : σφ = 4π/λ · σh
# transmission: σφ = 2π(n-1)/λ · σh
MODULATION_MODE = "transmission"
N_MATERIAL      = 1.5    # 透射式介质折射率 (reflection 时忽略)

# ---- 其他 ----
DEVICE = "cuda:1"
SEED   = 20260802
# ============================================================


device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
rng    = np.random.default_rng(SEED)
torch.manual_seed(SEED)

out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1) 加载 checkpoint & 重建模型
# ============================================================
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
meta = ckpt["meta"]
print("Loaded checkpoint meta:")
for k, v in meta.items():
    if k != "label_config":
        print(f"  {k}: {v}")

num_layers    = int(meta["num_layers"])
layer_size    = int(meta["layer_size"])
num_modes     = int(meta["num_modes"])
L             = int(meta["num_wavelengths"])
wavelengths   = np.asarray(meta["wavelengths"], dtype=np.float32).reshape(-1)
base_wl_idx   = int(meta["base_wavelength_idx"])
z_layers      = float(meta["z_layers"])
z_prop        = float(meta["z_prop"])
z_in          = float(meta["z_input_to_first"])
pixel_size    = float(meta["pixel_size"])
pad_ratio     = float(meta["padding_ratio"])
out_size      = int(meta["out_size"])
pad_ratio_out = float(meta["padding_ratio_out"])
r_focus       = int(meta["circle_focus_radius"])
r_detect      = int(meta["circle_detectsize"]) // 2
margin_ratio  = float(meta["margin_ratio"])

model = D2NNModelMultiWL(
    num_layers=num_layers, layer_size=layer_size,
    z_layers=z_layers, z_prop=z_prop, pixel_size=pixel_size,
    wavelengths=wavelengths, device=device,
    padding_ratio=pad_ratio, z_input_to_first=z_in,
    base_wavelength_idx=base_wl_idx,
    out_size=out_size, padding_ratio_out=pad_ratio_out,
).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()

clean_phases = [layer.phase.detach().clone() for layer in model.layers]
print(f"✔ Model reloaded: {num_layers} layers, {layer_size}x{layer_size}, "
      f"{L} λ, {num_modes} modes")


# ============================================================
# 2) 粗糙度 -> 相位噪声系数
# ============================================================
lam_base = float(wavelengths[base_wl_idx])
if MODULATION_MODE == "transmission":
    coeff_base = 2 * np.pi * (N_MATERIAL - 1.0) / lam_base
    mode_desc  = f"transmission (n={N_MATERIAL})"
elif MODULATION_MODE == "reflection":
    coeff_base = 4 * np.pi / lam_base
    mode_desc  = "reflection (double-pass)"
else:
    raise ValueError(f"Unknown MODULATION_MODE: {MODULATION_MODE}")
print(f"✔ Modulator: {mode_desc}, coeff = {coeff_base*1e-9:.4f} rad/nm @ λ={lam_base*1e9:.1f}nm")


# ============================================================
# 3) 本征模 + ROI (与 mainfor6_wl.py 保持一致)
# ============================================================
eigenmodes, _mi = load_complex_modes_from_mat(MAT_FILE, key="modes_field")
mmf = eigenmodes[:, :, :num_modes].transpose(2, 0, 1)
mmf_amp = np.abs(mmf)
mmf = (mmf_amp - mmf_amp.min()) / (mmf_amp.max() - mmf_amp.min() + 1e-12) \
      * np.exp(1j * np.angle(mmf))
MMF_data_ts = torch.from_numpy(mmf.astype(np.complex64))

# 复刻 generate_detector_patterns_multiwl 中的 ROI 布局
H = W = out_size
margin_x = max(int(W * margin_ratio), r_focus + 5)
margin_y = max(int(H * margin_ratio), r_focus + 5)
inner_margin = r_focus + 3
avail_y = H - 2 * margin_y
band_h  = avail_y / max(L, 1)
band_w  = W - 2 * margin_x
ncols = max(1, min(num_modes,
                   int(np.ceil(np.sqrt(num_modes * band_w / max(band_h, 1))))))
nrows = int(np.ceil(num_modes / ncols))

evaluation_regions = []
for m_idx in range(num_modes):
    for wl_idx in range(L):
        band_y0 = margin_y + wl_idx * band_h
        band_y1 = margin_y + (wl_idx + 1) * band_h
        row, col = m_idx // ncols, m_idx % ncols
        xs = np.linspace(margin_x, W - 1 - margin_x, ncols)
        ys = np.linspace(band_y0 + inner_margin, band_y1 - inner_margin, nrows)
        cx, cy = int(round(xs[col])), int(round(ys[row]))
        x0 = max(0, cx - r_focus); x1 = min(W, cx + r_focus)
        y0 = max(0, cy - r_focus); y1 = min(H, cy + r_focus)
        evaluation_regions.append((x0, x1, y0, y1))
print(f"✔ Built {len(evaluation_regions)} evaluation regions")


# ============================================================
# 4) Amplitude Error + Optical Efficiency
# ============================================================
def _circle_mask(h, w, r, dev):
    yy, xx = torch.meshgrid(torch.arange(h, device=dev),
                            torch.arange(w, device=dev), indexing="ij")
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2).float()


@torch.no_grad()
def eval_amp_err_and_efficiency(model, wl_index=None):
    """
    对每个本征模输入:
      amp_err : |target_onehot - normalized_pred_amp| 均值
      opt_eff : Σ(E in all target ROIs) / Σ(E on whole detector plane)
    """
    if wl_index is None:
        wl_index = base_wl_idx
    target_eye = np.eye(num_modes, dtype=np.float32)
    amp_errs, effs = [], []

    for m_idx in range(num_modes):
        fld = MMF_data_ts[m_idx].to(device=device, dtype=torch.complex64)
        padded = pad_field_to_layer(fld, layer_size)
        x = padded[None, None].repeat(1, L, 1, 1).contiguous()
        I = model(x)[0, wl_index]

        total_energy = I.sum().item() + 1e-12

        amps = np.zeros(num_modes, dtype=np.float32)
        roi_energy = 0.0
        for k in range(num_modes):
            x0, x1, y0, y1 = evaluation_regions[k * L + wl_index]
            patch = I[y0:y1, x0:x1]
            hh, ww = patch.shape
            cm = _circle_mask(hh, ww, float(r_detect), device)
            e_k = (patch * cm).sum().item()
            roi_energy += e_k
            amps[k] = np.sqrt(max(e_k, 0.0))

        amps = amps / (np.linalg.norm(amps) + 1e-12)
        amp_errs.append(float(np.mean(np.abs(target_eye[m_idx] - amps))))
        effs.append(float(roi_energy / total_energy))

    return float(np.mean(amp_errs)), float(np.mean(effs))


# ============================================================
# 5) 注入高度粗糙度 (nm) -> 相位噪声
# ============================================================
def inject_roughness(model, sigma_h_nm: float, generator: np.random.Generator):
    if sigma_h_nm <= 0:
        for layer, clean in zip(model.layers, clean_phases):
            layer.phase.data.copy_(clean)
        return
    sigma_h_m = sigma_h_nm * 1e-9
    for layer, clean in zip(model.layers, clean_phases):
        h_noise = generator.standard_normal(size=tuple(clean.shape)).astype(np.float32)
        phase_noise = coeff_base * sigma_h_m * h_noise
        layer.phase.data.copy_(clean + torch.from_numpy(phase_noise).to(clean.device))


def restore_clean(model):
    for layer, clean in zip(model.layers, clean_phases):
        layer.phase.data.copy_(clean)


# ============================================================
# 6) 扫描
# ============================================================
rough_list = np.linspace(0.0, ROUGH_MAX_NM, N_LEVELS, dtype=np.float32)
sigma_phi  = coeff_base * (rough_list * 1e-9)
print(f"\nRoughness sweep (nm): {rough_list}")
print(f"Equivalent σφ  (rad): {np.round(sigma_phi, 4)}")

MI  = np.zeros((N_LEVELS, 2))
AMP = np.zeros((N_LEVELS, 2))
IL  = np.zeros((N_LEVELS, 2))
EFF = np.zeros((N_LEVELS, 2))

for i, sh in enumerate(rough_list):
    n_tr = 1 if sh == 0 else N_TRIALS
    mi_r, amp_r, il_r, eff_r = [], [], [], []
    for _ in range(n_tr):
        inject_roughness(model, float(sh), rng)

        m = evaluate_multiwl_comprehensive_metrics(
            model, evaluation_regions,
            detect_radius=r_detect, device=device,
            num_modes=num_modes, num_wavelengths=L,
            wavelengths_m=wavelengths, mmf_modes=MMF_data_ts,
            layer_size=layer_size,
        )
        mi_r.append(float(m["mode_isolation_db_mean"]))
        il_r.append(float(m["insertion_loss_db_mean"]))

        amp, eff = eval_amp_err_and_efficiency(model)
        amp_r.append(amp); eff_r.append(eff)

    MI[i]  = [np.mean(mi_r),  np.std(mi_r)]
    AMP[i] = [np.mean(amp_r), np.std(amp_r)]
    IL[i]  = [np.mean(il_r),  np.std(il_r)]
    EFF[i] = [np.mean(eff_r), np.std(eff_r)]

    print(f"σh={sh:6.2f} nm (σφ={sigma_phi[i]:.3f} rad) | "
          f"MI={MI[i,0]:+6.2f}±{MI[i,1]:.2f} dB | "
          f"AmpErr={AMP[i,0]:.4f}±{AMP[i,1]:.4f} | "
          f"IL={IL[i,0]:.2f}±{IL[i,1]:.2f} dB | "
          f"η={EFF[i,0]*100:.2f}±{EFF[i,1]*100:.2f} %")

restore_clean(model)


# ============================================================
# 7) 绘图 (2x2)
# ============================================================
def _add_twin_sigma_phi(ax, coeff):
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ticks = ax.get_xticks()
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{coeff*(v*1e-9):.2f}" for v in ticks], fontsize=8)
    ax2.set_xlabel("Equivalent σ$_\\varphi$ @ base λ (rad)", fontsize=9)


fig, axes = plt.subplots(2, 2, figsize=(12, 9))

def _plot(ax, y, s, ylabel, title, color, scale=1.0):
    ax.errorbar(rough_list, y*scale, yerr=s*scale, marker="o", capsize=3,
                color=color, linewidth=2, markersize=6)
    ax.set_xlabel("Voxel roughness σ$_h$ (nm)")
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=0.3)
    _add_twin_sigma_phi(ax, coeff_base)

_plot(axes[0,0], MI[:,0],       MI[:,1],       "Mode Isolation (dB)",    "MI vs. Roughness",              "tab:green")
_plot(axes[0,1], AMP[:,0],      AMP[:,1],      "Amplitude Error",         "Amp Error vs. Roughness",       "tab:red")
_plot(axes[1,0], IL[:,0],       IL[:,1],       "Insertion Loss (dB)",     "IL vs. Roughness",              "tab:cyan")
_plot(axes[1,1], EFF[:,0]*100,  EFF[:,1]*100,  "Optical Efficiency (%)",  "η vs. Roughness",               "tab:purple")

fig.suptitle(f"Roughness sweep — {num_layers}-layer D2NN, {mode_desc}, "
             f"{N_TRIALS} MC trials/level", fontweight="bold")
fig.tight_layout()
png = out_dir / "roughness_sweep.png"
fig.savefig(png, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n✔ Plot saved -> {png}")


# ============================================================
# 8) 保存 .mat
# ============================================================
mat = out_dir / "roughness_sweep.mat"
savemat(str(mat), {
    "roughness_nm":       rough_list.astype(np.float64),
    "sigma_phi_rad_base": sigma_phi.astype(np.float64),
    "MI_db":              MI,      # (N, 2): [mean, std]
    "amp_err":            AMP,
    "IL_db":              IL,
    "optical_eff":        EFF,
    "num_layers":         np.array([num_layers]),
    "mode":               np.array([MODULATION_MODE], dtype=object),
    "n_material":         np.array([N_MATERIAL]),
    "wavelength_base_m":  np.array([lam_base]),
    "n_trials":           np.array([N_TRIALS]),
})
print(f"✔ Data saved -> {mat}")
